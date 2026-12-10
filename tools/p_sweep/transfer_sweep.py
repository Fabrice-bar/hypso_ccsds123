#!/usr/bin/env python3
"""
Stages C and D of the HYPSO quantization study plan (revision 2): freeze, then transfer.

Stage C  Five profiles are frozen from the development results (Stages A and B, Lisbon,
         Bangladesh, Santarem): LL, A3, one relative-only, one combined uniform and one
         wavelength profile. They run UNCHANGED on the full native cubes of Doha and Finnmark
         (10 encodes). Nothing is retuned on these captures.
Stage D  The same five profiles on Adelaide (HYPSO-2), scored separately: tables are mapped
         to its wavelengths, the corrupted lines are cropped away, saturated pixels masked.

Stages (--stages)
  freeze   writes frozen_profiles.json from the Stage A and Stage B folders and your choice of
           the relative, combined and wavelength profile: predictor settings, every limit and
           table (tables stored per wavelength, never per band index), the band map, and the
           development results of those profiles for the comparison.
  run      encodes each capture with each frozen profile. Band tables are mapped to the
           capture's own wavelengths (nearest band); the map is written to mapping.csv.
           Masks: --masks from make_regions.py where labels exist; saturated pixels are found
           as a plateau at the cube's maximum and give the masks 'valid' and 'saturated'.
           Every run also saves statistics per --block x --block spatial block.
  report   transfer_summary.md and figures: each profile against A3 on the held-out captures,
           with 95 % block-bootstrap intervals (blocks, not pixels, are the units), next to the
           same comparison on the development captures; rank changes between scenes and regions;
           the pass checks (lossless exact, no bound violation).

Examples (from the repository root)
    python tools/p_sweep/transfer_sweep.py --stages freeze --stage-a results/quant --stage-b results/quant_b --relative R32 --combined A3_R128 --wavelength W1 --frozen results/frozen_profiles.json
    python tools/p_sweep/transfer_sweep.py --model-dir . --images data --frozen results/frozen_profiles.json --captures doha finnmark --masks results/regions/masks --windows results/regions/windows.json --verify --out results/transfer_c --workers 12
    python tools/p_sweep/transfer_sweep.py --model-dir . --images data --frozen results/frozen_profiles.json --captures adelaide --crop 0:500,: --out results/transfer_d --workers 12

Outputs in --out: results.csv, regions.csv, bands/, blocks/, masks/, mapping.csv, settings.json,
verify.json, transfer_summary.md, transfer_B.png, ranks.csv.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
import quant_sweep as qs  # noqa: E402

DEV_FIELDS = ["image", "profile", "A", "R", "bps", "rmse", "rrmse_pct", "sam_median_deg", "sam_mean_deg", "max_abs_err",
              "bound_violations", "ratio_rms_pct", "ratio_p95_pct", "rmse_protected"]
CLASSES = ("protected", "ordinary", "weak")
FIELDS = qs.FIELDS + ["role", "kind", "ratio_n", "ratio_bias_pct", "ratio_rms_pct", "ratio_p95_pct", "ratio_max_pct",
                      "rmse_protected", "rmse_ordinary", "rmse_weak", "max_nm_shift"]
METRICS = [("bps", "rate", "pct"), ("rmse", "RMSE", "ratio"), ("rrmse_pct", "relative RMSE", "ratio"),
           ("sam_mean_deg", "spectral angle", "ratio"), ("ratio_rms_pct", "490/560 ratio", "ratio")]


# ----------------------------------------------------------------------------
# Frozen profiles
# ----------------------------------------------------------------------------

def load_frozen(path):
    F = json.loads(Path(path).read_text())
    if F.get("format") != "frozen-profiles-1":
        raise SystemExit(f"{path} is not a frozen_profiles.json written by transfer_sweep.py")
    return F


def _nearest(src_wl, wl):
    src = np.asarray(src_wl, dtype=float)
    idx = np.array([int(np.argmin(np.abs(src - w))) for w in wl])
    return idx, np.abs(src[idx] - np.asarray(wl, dtype=float))


def profiles_for(F, wl, nz):
    """The frozen profiles with their tables mapped onto a capture's bands (nearest wavelength).
    Without wavelengths a table only transfers when the band count matches."""
    out = []
    src_wl = [w for w, _ in F["band_map"]]
    for p in F["profiles"]:
        q = {"name": p["name"], "kind": p["kind"], "A": int(p["A"]), "R": int(p["R"]), "a_table": None, "r_table": None,
             "max_nm_shift": ""}
        for key in ("a_table", "r_table"):
            tab = p.get(key + "_by_band")
            if tab is None:
                continue
            if wl is not None and src_wl[0] is not None:
                idx, sh = _nearest(src_wl, wl)
                q[key] = [int(tab[i]) for i in idx]
                q["max_nm_shift"] = round(float(sh.max()), 3)
            elif len(tab) == nz:
                q[key] = [int(v) for v in tab]
                q["max_nm_shift"] = "no wavelengths: band index"
            else:
                raise SystemExit(f"{p['name']}: the capture has {nz} bands and no wavelengths; the table has {len(tab)}")
            if key == "a_table":
                q["A"] = max(q[key])
            else:
                q["R"] = max(q[key])
        out.append(q)
    return out


def classes_for(F, wl, nz):
    if wl is None or F["band_map"][0][0] is None:
        return [c for _, c in F["band_map"]] if len(F["band_map"]) == nz else ["ordinary"] * nz
    idx, _ = _nearest([w for w, _ in F["band_map"]], wl)
    return [F["band_map"][i][1] for i in idx]


def freeze(a):
    sa, sb = Path(a.stage_a), Path(a.stage_b)
    SA = json.loads((sa / "settings.json").read_text())
    SB = json.loads((sb / "settings.json").read_text())
    if SA["profile"] != SB["profile"]:
        diff = {k: (SA["profile"].get(k), SB["profile"].get(k)) for k in SA["profile"] if SA["profile"].get(k) != SB["profile"].get(k)}
        raise SystemExit(f"Stage A and Stage B used different predictor settings {diff}: their results cannot be combined")
    ra = list(qs.read_csv(sa / "results.csv", qs.KEY).values())
    rb = list(qs.read_csv(sb / "results.csv", qs.KEY).values()) if (sb / "results.csv").exists() else []
    bmap = list(csv.DictReader(open(sb / "band_map.csv", newline="")))
    bprof = {p["name"]: p for p in SB["profiles"]}
    names_a = {r["profile"] for r in ra}
    chosen = [("LL", "lossless"), ("A3", "uniform absolute (benchmark)"), (a.relative, "relative only"),
              (a.combined, "combined uniform"), (a.wavelength, "wavelength table")]
    profiles = []
    for nm, role in chosen:
        if nm in bprof and bprof[nm]["kind"] != "reference":
            p = bprof[nm]
            profiles.append({"name": nm, "role": role, "kind": p["kind"], "A": p["A"], "R": p["R"],
                             "a_table_by_band": p["a_table"], "r_table_by_band": p["r_table"], "source": "stage B",
                             "table_id": p.get("table_id", "")})
        elif nm in names_a or nm in {r["profile"] for r in rb}:
            A, R = qs.parse_profile(nm)
            profiles.append({"name": nm, "role": role, "kind": "uniform", "A": A, "R": R, "a_table_by_band": None,
                             "r_table_by_band": None, "source": "stage A" if nm in names_a else "stage B"})
        else:
            raise SystemExit(f"{nm} is in neither results folder (Stage A has {sorted(names_a)}; Stage B tables "
                             f"{sorted(k for k, v in bprof.items() if v['kind'] != 'reference')})")
        if role == "relative only" and (profiles[-1]["A"] != 0 or profiles[-1]["R"] == 0):
            raise SystemExit(f"--relative {nm} is not a relative-only profile")
        if role == "combined uniform" and (profiles[-1]["A"] == 0 or profiles[-1]["R"] == 0 or profiles[-1]["kind"] != "uniform"):
            raise SystemExit(f"--combined {nm} is not a uniform absolute + relative profile")
    # development results of the frozen profiles (+ the A1..A15 curve for equal-rate reading)
    want = {p["name"] for p in profiles} | {"A1", "A3", "A7", "A15", "LL"}
    dev = {}
    for src, rows in (("A", ra), ("B", rb)):
        for r in rows:
            if r["profile"] in want:
                k = (r["image"], r["profile"])
                if src == "B" or k not in dev:  # Stage B rows carry the ratio and class metrics
                    dev[k] = {f: r.get(f, "") for f in DEV_FIELDS}
    F = {"format": "frozen-profiles-1", "frozen_on": str(date.today()), "predictor": SA["profile"],
         "sources": {"stage_a": str(sa.resolve()), "stage_b": str(sb.resolve()), "stage_b_map_id": SB.get("map_id")},
         "ratio_nm": SB.get("ratio_nm"), "profiles": profiles,
         "band_map": [[float(r["wavelength_nm"]) if r["wavelength_nm"] else None, r["class"]] for r in bmap],
         "dev_results": list(dev.values())}
    Path(a.frozen).parent.mkdir(parents=True, exist_ok=True)
    Path(a.frozen).write_text(json.dumps(F, indent=1))
    print(f"Frozen: {', '.join(p['name'] + ' (' + p['role'] + ')' for p in profiles)}")
    print(f"Development results kept for {len({r['image'] for r in dev.values()})} captures. Written {a.frozen}")


# ----------------------------------------------------------------------------
# Masks for captures without labels
# ----------------------------------------------------------------------------

def saturation_masks(path, crop, D, sat_dn=None):
    cube, _ = ps.load_cube(path, crop, native=True)
    top = int(cube.max())
    if sat_dn:
        lvl = int(sat_dn)
    elif np.count_nonzero(cube == top) >= 1e-4 * cube.size:
        lvl = top
    else:
        lvl = None
    sat = (cube >= lvl).any(axis=2) if lvl is not None else np.zeros(cube.shape[:2], dtype=bool)
    return {"valid": ~sat, "saturated": sat}, lvl


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _agg(b, metric, sel):
    if metric == "rmse":
        return math.sqrt(b["sse"][sel].sum() / b["n"][sel].sum())
    if metric == "rrmse_pct":
        return 100 * math.sqrt(b["rel2"][sel].sum() / max(b["nrel"][sel].sum(), 1))
    if metric == "sam_mean_deg":
        return b["sam"][sel].sum() / max(b["nsam"][sel].sum(), 1)
    if metric == "ratio_rms_pct":
        if "r2" not in b or b["nr"][sel].sum() == 0:
            return float("nan")
        return math.sqrt(b["r2"][sel].sum() / b["nr"][sel].sum())
    raise ValueError(metric)


def bootstrap_ratio(bp, b0, metric, nboot=2000, seed=1):
    """95 % interval of metric(profile) / metric(A3) over spatial blocks, resampled in pairs."""
    keep = (bp["n"] > 0).ravel()
    if metric == "ratio_rms_pct":
        if "nr" not in bp or "nr" not in b0:
            return float("nan"), float("nan"), float("nan")
        keep &= ((bp["nr"] > 0) & (b0["nr"] > 0)).ravel()
    idx = np.flatnonzero(keep)
    if idx.size < 10:
        return float("nan"), float("nan"), float("nan")
    flat_p = {k: v.ravel() for k, v in bp.items() if k != "B"}
    flat_0 = {k: v.ravel() for k, v in b0.items() if k != "B"}
    est = _agg(flat_p, metric, idx) / _agg(flat_0, metric, idx)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(nboot):
        s = rng.choice(idx, idx.size)
        d = _agg(flat_0, metric, s)
        if d > 0:
            vals.append(_agg(flat_p, metric, s) / d)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return est, float(lo), float(hi)


def report(out, pdf=False):
    S = json.loads((out / "settings.json").read_text())
    F = load_frozen(S["frozen"])
    rows = list(qs.read_csv(out / "results.csv", qs.KEY).values()) if (out / "results.csv").exists() else []
    plt = qs._style()
    names = [p["name"] for p in F["profiles"]]
    roles = {p["name"]: p["role"] for p in F["profiles"]}
    caps = S["captures"]
    dev = F["dev_results"]
    devcaps = sorted({r["image"] for r in dev})
    figs = []

    def dev_ratio(img, nm, k):
        r = next((x for x in dev if x["image"] == img and x["profile"] == nm), None)
        r0 = next((x for x in dev if x["image"] == img and x["profile"] == "A3"), None)
        if not r or not r0:
            return float("nan")
        v, v0 = _f(r.get(k)), _f(r0.get(k))
        if k == "bps":
            return 100 * (v / v0 - 1)
        return v / v0 if v0 > 0 else float("nan")

    # bootstrap per held-out capture
    boot = {}
    for n in caps:
        r0 = next((r for r in rows if r["image"] == n and r["profile"] == "A3"), None)
        if not r0 or not (out / "blocks" / f"{qs.run_id(n, r0['crop'], 'A3')}.npz").exists():
            continue
        b0 = dict(np.load(out / "blocks" / f"{qs.run_id(n, r0['crop'], 'A3')}.npz"))
        for nm in names:
            r = next((r for r in rows if r["image"] == n and r["profile"] == nm), None)
            if not r or nm in ("A3", "LL"):
                continue
            bp = dict(np.load(out / "blocks" / f"{qs.run_id(n, r['crop'], nm)}.npz"))
            for k, _, kind in METRICS:
                if kind == "ratio":
                    boot[(n, nm, k)] = bootstrap_ratio(bp, b0, k)
    with open(out / "bootstrap.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "profile", "metric", "ratio_vs_A3", "ci_lo", "ci_hi"])
        for (n, nm, k), (e, lo, hi) in boot.items():
            w.writerow([n, nm, k, round(e, 5), round(lo, 5), round(hi, 5)])

    # figure: development spread vs held-out, per metric
    show = [nm for nm in names if nm not in ("A3",)]
    if rows:
        fig, axs = plt.subplots(1, len(METRICS), figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.55})
        cols = {n: qs.CAPTURE_COLORS[(i + 3) % len(qs.CAPTURE_COLORS)] for i, n in enumerate(caps)}
        for ax, (k, lab, kind) in zip(axs, METRICS):
            for i, nm in enumerate(show):
                if kind == "ratio" and nm == "LL":
                    continue
                dv = [dev_ratio(c, nm, k) for c in devcaps]
                dv = [v for v in dv if v == v]
                if dv:
                    ax.plot([i] * len(dv), dv, "o", ms=3.5, color="#b0b0b0", zorder=2)
                    ax.plot([i - 0.25, i + 0.25], [np.mean(dv)] * 2, color="#808080", lw=1)
                for j, n in enumerate(caps):
                    r = next((r for r in rows if r["image"] == n and r["profile"] == nm), None)
                    r0 = next((r for r in rows if r["image"] == n and r["profile"] == "A3"), None)
                    if not r or not r0:
                        continue
                    x = i + 0.12 + 0.1 * j
                    if kind == "pct":
                        ax.plot([x], [100 * (_f(r[k]) / _f(r0[k]) - 1)], "D", ms=4, color=cols[n], zorder=3)
                    elif (n, nm, k) in boot:
                        e, lo, hi = boot[(n, nm, k)]
                        if e == e:
                            ax.errorbar([x], [e], yerr=[[e - lo], [hi - e]], fmt="D", ms=4, color=cols[n], lw=1, capsize=2, zorder=3)
            ax.axhline(0 if kind == "pct" else 1, color=qs.INK2, lw=0.7, zorder=1)
            ax.set_xticks(range(len(show)))
            ax.set_xticklabels(show, rotation=60, fontsize=7)
            ax.set_title(lab, fontsize=8)
            ax.set_ylabel("vs A3 (%)" if kind == "pct" else "÷ A3")
            ax.margins(x=0.15)
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker="o", ls="", color="#b0b0b0", ms=4)] + \
            [Line2D([], [], marker="D", ls="", color=cols[n], ms=4) for n in caps]
        fig.legend(h, ["development captures (grey; bar = mean)"] + [f"{qs.short(n)} (95 % block bootstrap)" for n in caps],
                   loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, -0.12), fontsize=7)
        qs._save(fig, out, "transfer_B", pdf)
        plt.close(fig)
        figs.append("transfer_B.png")

    # ranks per scene and region
    reg = list(csv.DictReader(open(out / "regions.csv", newline=""))) if (out / "regions.csv").exists() else []
    rk = []
    for k in ("rmse", "rrmse_pct", "sam_median_deg"):
        for n in caps:
            for region in [g for g in ("all", "sea", "land", "cloud", "shoreline", "C1", "C2")
                           if any(r["image"] == n and r["region"] == g for r in reg)]:
                vals = [(nm, _f(next((r[k] for r in reg if r["image"] == n and r["region"] == region and r["profile"] == nm), "nan")))
                        for nm in names if nm != "LL"]
                vals = [v for v in vals if v[1] == v[1]]
                for rank, (nm, v) in enumerate(sorted(vals, key=lambda t: t[1]), 1):
                    rk.append({"image": n, "region": region, "metric": k, "profile": nm, "value": v, "rank": rank})
    with open(out / "ranks.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["image", "region", "metric", "profile", "value", "rank"])
        w.writeheader()
        w.writerows(rk)
    write_summary(out, S, F, rows, boot, rk, figs, devcaps, dev_ratio)


def write_summary(out, S, F, rows, boot, rk, figs, devcaps, dev_ratio):
    names = [p["name"] for p in F["profiles"]]
    roles = {p["name"]: p["role"] for p in F["profiles"]}
    L = [f"# Quantization study, {S['stage_label']}", ""]
    L.append(f"Frozen on {F['frozen_on']} from {Path(F['sources']['stage_a']).name} and {Path(F['sources']['stage_b']).name}; "
             "nothing was retuned on these captures. Rates include header (and tables), body and padding.")
    L.append("")
    L.append("| profile | role | A* / R* | tables |")
    L.append("|---|---|---|---|")
    for p in F["profiles"]:
        t = "A_z by wavelength" if p.get("a_table_by_band") else ("r_z by wavelength" if p.get("r_table_by_band") else "–")
        L.append(f"| {p['name']} | {p['role']} | {p['A']} / {p['R']} | {t} |")
    L += ["", "## 1. Results per capture", ""]
    cols = [("bps", "bits/sample", 4), ("rmse", "RMSE", 3), ("rmse_protected", "RMSE prot.", 3), ("rrmse_pct", "RRMSE (%)", 4),
            ("sam_median_deg", "SAM med. (°)", 4), ("ratio_p95_pct", "ratio p95 (%)", 4), ("max_abs_err", "max |e|", 0),
            ("bound_violations", "bound viol.", 0)]
    for n in S["captures"]:
        rr = {r["profile"]: r for r in rows if r["image"] == n}
        if not rr:
            continue
        a3 = rr.get("A3")
        L += [f"### {n} ({rr[next(iter(rr))]['crop']})", "", "| profile | " + " | ".join(c[1] for c in cols) + " | vs A3 rate |",
              "|---|" + "---|" * (len(cols) + 1)]
        for nm in names:
            r = rr.get(nm)
            if not r:
                continue
            cells = []
            for k, _, nd in cols:
                v = _f(r.get(k))
                cells.append("" if v != v else (f"{int(v)}" if nd == 0 else f"{v:.{nd}f}"))
            d = f"{100 * (_f(r['bps']) / _f(a3['bps']) - 1):+.1f} %" if a3 else ""
            L.append(f"| {nm} | " + " | ".join(cells) + f" | {d} |")
        L.append("")
    L += ["## 2. Each profile against A3: development captures vs these captures", "",
          "Ratio to A3 (rate: % change). Development: mean and range over " + ", ".join(qs.short(c) for c in devcaps) +
          ". Here: the value with its 95 % block-bootstrap interval (blocks of "
          f"{S['block']} × {S['block']} pixels, paired).", ""]
    L.append("| profile | metric | development mean (range) | " + " | ".join(qs.short(n) for n in S["captures"]) + " | same side of A3? |")
    L.append("|---|---|---|" + "---|" * len(S["captures"]) + "---|")
    for nm in names:
        if nm in ("A3",):
            continue
        for k, lab, kind in METRICS:
            if kind == "ratio" and nm == "LL":
                continue
            dv = [v for v in (dev_ratio(c, nm, k) for c in devcaps) if v == v]
            ref = 0 if kind == "pct" else 1
            dtxt = (f"{np.mean(dv):+.2f} % ({min(dv):+.2f} to {max(dv):+.2f})" if kind == "pct" else
                    f"{np.mean(dv):.3f} ({min(dv):.3f} to {max(dv):.3f})") if dv else "–"
            cells, same = [], []
            for n in S["captures"]:
                r = next((r for r in rows if r["image"] == n and r["profile"] == nm), None)
                r0 = next((r for r in rows if r["image"] == n and r["profile"] == "A3"), None)
                if not r or not r0:
                    cells.append("–")
                    continue
                if kind == "pct":
                    v = 100 * (_f(r[k]) / _f(r0[k]) - 1)
                    cells.append(f"{v:+.2f} %")
                    lo = hi = v
                else:
                    e, lo, hi = boot.get((n, nm, k), (float("nan"),) * 3)
                    cells.append("–" if e != e else f"{e:.3f} [{lo:.3f}, {hi:.3f}]")
                    v = e
                if dv and v == v:
                    dside = np.sign(np.mean(dv) - ref)
                    same.append((lo - ref) * dside > 0 and (hi - ref) * dside > 0 if kind == "ratio" else np.sign(v - ref) == dside)
            L.append(f"| {nm} | {lab} | {dtxt} | " + " | ".join(cells) + " | " +
                     ("–" if not same else ("yes" if all(same) else "no")) + " |")
    L += ["", "\"Same side\": the held-out value lies on the same side of A3 as the development mean, with the whole "
          "95 % interval on that side. A \"no\" is a failed transfer: report it, do not retune (plan).", ""]
    if rk:
        L += ["## 3. Rank changes (lower = better; LL left out)", ""]
        for k in ("rmse", "sam_median_deg"):
            L.append(f"**{k}**")
            L.append("")
            regs = sorted({(r["image"], r["region"]) for r in rk if r["metric"] == k})
            L.append("| profile | " + " | ".join(f"{qs.short(i)} {g}" for i, g in regs) + " |")
            L.append("|---|" + "---|" * len(regs))
            for nm in names:
                if nm == "LL":
                    continue
                cells = [str(next((r["rank"] for r in rk if r["metric"] == k and (r["image"], r["region"]) == ig and r["profile"] == nm), "–")) for ig in regs]
                L.append(f"| {nm} | " + " | ".join(cells) + " |")
            L.append("")
    L += ["## 4. Pass checks", ""]
    ll = [r for r in rows if r["profile"] == "LL"]
    L.append("- Lossless exact (LL, max |e| = 0): " + (", ".join(f"{qs.short(r['image'])} {'yes' if int(r['max_abs_err']) == 0 else 'NO'}" for r in ll) or "no LL run"))
    bad = [r for r in rows if int(r["bound_violations"]) != 0]
    L.append(f"- Bound |e| ≤ m on every sample: {'held in every run' if not bad else f'{len(bad)} run(s) break it'}.")
    dc = out / "decode_check.json"
    if dc.exists():
        d = json.loads(dc.read_text())
        L.append(f"- Stream decode (ccsds_decode.py: own backward hybrid decoder + the fast engine's predictor on decoded "
                 f"values): {sum(x['ok'] for x in d)}/{len(d)} saved streams decode to exactly the reported s′. An external "
                 "decoder is still the stronger check.")
    else:
        L.append("- Stream decode: not run (rerun with --save-recon, then ccsds_decode.py --results on this folder); the "
                 "results are encoder-side until then.")
    if (out / "verify.json").exists():
        v = json.loads((out / "verify.json").read_text())
        L.append(f"- Fast engine vs the unmodified model on 16 × 16 crops, all bands: {sum(x['identical'] for x in v)}/{len(v)} identical.")
    if (out / "mapping.csv").exists():
        m = list(csv.DictReader(open(out / "mapping.csv", newline="")))
        sh = [_f(r["max_nm_shift"]) for r in m if r["max_nm_shift"] not in ("", "no wavelengths: band index")]
        if sh:
            L.append(f"- Tables mapped to each capture's wavelengths: largest shift {max(sh):.2f} nm (mapping.csv).")
    sat = S.get("saturation", {})
    for n, lvl in sat.items():
        L.append(f"- {qs.short(n)}: saturation level {lvl if lvl is not None else 'none found'}; saturated pixels are in the 'saturated' mask.")
    L += ["", "Thresholds: A3 is the provisional benchmark until the HYPSO science team sets limits (plan, Stage C).", ""]
    if figs:
        L += ["## Figures", ""] + [f"- `{f}`" for f in figs]
    (out / "transfer_summary.md").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", choices=["freeze", "run", "report"], default=["run", "report"])
    ap.add_argument("--frozen", default="frozen_profiles.json", help="frozen_profiles.json (written by freeze, read by run)")
    # freeze
    ap.add_argument("--stage-a", help="Stage A output folder (quant_sweep.py)")
    ap.add_argument("--stage-b", help="Stage B output folder (band_sweep.py)")
    ap.add_argument("--relative", help="the relative-only profile to freeze, e.g. R32")
    ap.add_argument("--combined", help="the combined uniform profile, e.g. A3_R128")
    ap.add_argument("--wavelength", help="the wavelength profile from Stage B, e.g. W1 or NP3")
    # run
    ap.add_argument("--model-dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--out", default="transfer_results")
    ap.add_argument("--captures", nargs="+", default=["doha", "finnmark"])
    ap.add_argument("--label", help="title of the summary (default: Stage C for HYPSO-1 holdouts, Stage D for adelaide)")
    ap.add_argument("--windows")
    ap.add_argument("--window-size", type=int, default=256)
    ap.add_argument("--masks")
    ap.add_argument("--sat-dn", type=int)
    ap.add_argument("--block", type=int, default=64, help="spatial block size for the bootstrap (default 64)")
    ap.add_argument("--crop")
    ap.add_argument("--center-crop")
    ap.add_argument("--vis-range", type=float, nargs=2, default=[400, 800])
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--save-recon", action="store_true")
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    if "freeze" in a.stages:
        if not (a.stage_a and a.stage_b and a.relative and a.combined and a.wavelength):
            ap.error("freeze needs --stage-a, --stage-b, --relative, --combined and --wavelength")
        freeze(a)
        if a.stages == ["freeze"]:
            return
    if a.plot_only:
        report(out, a.pdf)
        print(f"Plots and summary: {out}")
        return
    if "run" not in a.stages:
        report(out, a.pdf)
        return
    if not a.model_dir or not a.images:
        ap.error("run needs --model-dir and --images")
    F = load_frozen(a.frozen)
    profile = F["predictor"]
    ps.NC_OPTS.update(var=a.nc_var, axes=a.nc_axes)
    import fast_engine
    if getattr(fast_engine, "VERSION", 1) < 5:
        sys.exit("fast_engine.py is too old: use the one that came with this script")
    a.bands = None
    out.mkdir(parents=True, exist_ok=True)
    extra_w = json.loads(Path(a.windows).read_text()) if a.windows else {}
    imgs = {}
    for path in ps.collect_images(a.images):
        name, _, nz, ny, nx = ps.parse_image_name(path)
        if not qs.match_prefix(name, a.captures):
            continue
        c = ps.resolve_crop(a, ny, nx, nz)
        Y, X, Z = c[1] - c[0], c[3] - c[2], c[5] - c[4]
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl[c[4]:c[5]]] if wl is not None and len(wl) == nz else None
        cropped = (Y, X) != (ny, nx)
        win = {"C0": qs.window_box(Y, X, min(a.window_size, Y, X))}
        if not cropped:
            for key, ws in extra_w.items():
                if qs.match_prefix(name, [key]):
                    for wn, spec in ws.items():
                        if wn != "C0":
                            win[wn] = qs.window_box(Y, X, a.window_size, spec[0], spec[1],
                                                    *((spec[2], spec[3]) if len(spec) >= 4 else (None, None)))
        masks = {}
        if a.masks and not cropped:
            for mp in sorted(Path(a.masks).glob("*__*.npy")):
                cap, label = mp.stem.split("__", 1)
                if qs.match_prefix(name, [cap]):
                    masks[label] = str(mp.resolve())
        elif a.masks and cropped:
            print(f"  {name}: cropped, so the full-frame label masks are not used")
        vis = None
        if wl is not None:
            vis = [i for i, v in enumerate(wl) if a.vis_range[0] <= v <= a.vis_range[1]]
            vis = vis if 2 <= len(vis) < Z else None
        db = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (445, 555, 670)] if wl else [Z // 4, Z // 2, 3 * Z // 4]
        imgs[name] = {"path": str(Path(path).resolve()), "c": c, "crop": ps.crop_label(c, ny, nx, nz), "ny": Y, "nx": X,
                      "nz": Z, "wl": wl, "windows": win, "masks": masks, "vis": vis, "db": db}
    caps = sorted(imgs)
    if not caps:
        sys.exit("no image matches --captures")
    dev_caps = {r["image"] for r in F["dev_results"]}
    if any(n in dev_caps for n in caps):
        print("  NOTE: some of these captures were used to choose the frozen profiles; they are not held out.")
    label = a.label or ("Stage D (HYPSO-2 transfer, scored separately)" if any(qs.match_prefix(n, ["adelaide"]) for n in caps)
                        else "Stage C (held-out HYPSO-1 captures)")
    workers = max(1, min(a.workers or os.cpu_count() or 1, 61 if os.name == "nt" else 10**6))
    for sub in ("bands", "detail", "windows", "recon", "streams", "blocks", "masks"):
        (out / sub).mkdir(exist_ok=True)
    sp = out / "settings.json"
    if sp.exists():
        old = json.loads(sp.read_text())
        if old.get("frozen_hash") and old["frozen_hash"] != hash_file(a.frozen):
            sys.exit(f"{out} holds results of another frozen_profiles.json: use another --out")
    # saturation masks (always), written in the encoded frame
    sat = {}
    for n in caps:
        im = imgs[n]
        mk, lvl = saturation_masks(im["path"], im["c"], profile["D"], a.sat_dn)
        sat[n] = lvl
        for lab, m in mk.items():
            p = out / "masks" / f"{n}__{lab}.npy"
            np.save(p, m)
            im["masks"].setdefault(lab, str(p.resolve()))
    S = {"frozen": str(Path(a.frozen).resolve()), "frozen_hash": hash_file(a.frozen), "captures": caps, "block": a.block,
         "stage_label": label, "saturation": sat, "predictor": profile}
    sp.write_text(json.dumps(S, indent=1))
    rnm = F.get("ratio_nm")
    with open(out / "mapping.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "profile", "max_nm_shift", "a_table", "r_table"])
        for n in caps:
            for p in profiles_for(F, imgs[n]["wl"], imgs[n]["nz"]):
                w.writerow([n, p["name"], p["max_nm_shift"], "" if p["a_table"] is None else "/".join(map(str, p["a_table"])),
                            "" if p["r_table"] is None else "/".join(map(str, p["r_table"]))])

    def job(n, p, stage="C"):
        im = imgs[n]
        ratio = None
        if rnm and im["wl"]:
            ratio = {"num": int(np.argmin(np.abs(np.asarray(im["wl"]) - rnm[0]))),
                     "den": int(np.argmin(np.abs(np.asarray(im["wl"]) - rnm[1]))),
                     "region": "sea" if "sea" in im["masks"] else "valid"}
        return {"path": im["path"], "image": n, "crop": im["crop"], "crop_t": im["c"], "A": p["A"], "R": p["R"],
                "profile": p["name"], "rid": qs.run_id(n, im["crop"], p["name"]), "stage": stage, "save_recon": a.save_recon,
                "out": str(out), "wavelengths": im["wl"], "windows": im["windows"], "masks": im["masks"],
                "sam_bands": list(range(im["nz"])), "vis_bands": im["vis"], "display_bands": im["db"],
                "psnr_bits": a.psnr_bits, "a_table": p["a_table"], "r_table": p["r_table"], "ratio": ratio,
                "block": a.block, **profile}

    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker, initargs=(a.model_dir, dict(ps.NC_OPTS))) as pool:
        if a.verify:
            vj = []
            for n in caps[:2]:
                im = imgs[n]
                h, w_ = min(16, im["ny"]), min(16, im["nx"])
                y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w_) // 2
                for p in profiles_for(F, im["wl"], im["nz"]):
                    j = job(n, p, "verify")
                    vj.append({**j, "crop_t": (y0, y0 + h, x0, x0 + w_, im["c"][4], im["c"][5])})
            res = list(pool.map(qs.verify_job, vj))
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            bad = [r for r in res if not r["identical"]]
            if bad:
                sys.exit(f"Verification failed for {[(r['image'], r['profile']) for r in bad]} - not running.")
            print(f"Verified {len(res)} crops against the unmodified model: all identical.")
        if a.dry_run:
            print(f"{len(caps) * len(F['profiles'])} encodes")
            return
        rows = qs.read_csv(out / "results.csv", qs.KEY)
        todo = [job(n, p) for n in caps for p in profiles_for(F, imgs[n]["wl"], imgs[n]["nz"])]
        todo = [j for j in todo if qs.key_of(j) not in rows]
        print(f"{label}: {len(todo)} encodes on {workers} workers")
        t0 = time.time()
        pend = {pool.submit(qs.run_job, j): j for j in todo}
        k = 0
        while pend:
            fin, _ = wait(pend, return_when=FIRST_COMPLETED)
            for fu in fin:
                j = pend.pop(fu)
                try:
                    res = fu.result()
                except Exception as e:
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit(f"FAILED {qs.short(j['image'])} {j['profile']}: {e}")
                row, ex = res["row"], res["extra"]
                p = next(p for p in F["profiles"] if p["name"] == j["profile"])
                row["role"], row["kind"] = p["role"], p["kind"]
                for key in ("ratio_n", "ratio_bias_pct", "ratio_rms_pct", "ratio_p95_pct", "ratio_max_pct"):
                    if key in ex:
                        row[key] = round(ex[key], 6) if isinstance(ex[key], float) else ex[key]
                cls = classes_for(F, imgs[j["image"]]["wl"], imgs[j["image"]]["nz"])
                import band_sweep as bs
                cm = bs.class_metrics(bs.read_bands(out / "bands" / f"{j['rid']}.csv"), cls)
                for c in CLASSES:
                    if f"rmse_{c}" in cm:
                        row[f"rmse_{c}"] = cm[f"rmse_{c}"]
                row["max_nm_shift"] = next(q["max_nm_shift"] for q in profiles_for(F, imgs[j["image"]]["wl"], imgs[j["image"]]["nz"])
                                           if q["name"] == j["profile"])
                qs.append_csv(out / "results.csv", FIELDS, row)
                for rr in res["regions"]:
                    qs.append_csv(out / "regions.csv", qs.REGION_FIELDS, rr)
                k += 1
                print(f"  [{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {qs.short(j['image']):<10} {row['profile']:<9} "
                      f"{float(row['bps']):.4f} bps  RMSE {float(row['rmse']):.3f}  max|e| {row['max_abs_err']}"
                      + ("" if int(row["bound_violations"]) == 0 else "  BOUND VIOLATED"))
    report(out, a.pdf)
    print(f"Results: {out / 'results.csv'}\nPlots and summary: {out}")


def hash_file(p):
    import hashlib
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()[:12]


if __name__ == "__main__":
    main()
