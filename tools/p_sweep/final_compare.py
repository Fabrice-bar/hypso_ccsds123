#!/usr/bin/env python3
"""
Study 17: the final like-for-like comparison against the HYPSO-1 flight configuration.

Every earlier study changed a few settings on its own profile, crop and t_inc, so their
bits/sample are not comparable with each other (study log, "Working profile"). This script
runs the candidate predictor/coder profiles and the Vorhaug (2024) flight baseline on the
SAME full native cubes, with the SAME quantizer profiles and the same rate accounting, and
reports the saving of each candidate against the baseline, scene by scene.

Predictor/coder profiles (--predictors; default: vorhaug h1qbase)
  vorhaug   Vorhaug (2024) flight configuration as in p_sweep.VORHAUG: P = 3, narrow
            column-oriented sums, reduced mode, Omega 19, register 64, nu -1..4, t_inc 64,
            Theta 3, phi 3, psi 7, hybrid coder U_max 18, gamma* 6, gamma_0 1, D_A 5, D_R 7
  h1qbase   the quantization study profile H1-QBASE-v1 (Stages A to D): wide neighbour,
            full, nu -1..3, t_inc 2048, phi 4, D_R 9, same coder
  NAME=BASE:key=value,...   a candidate built on vorhaug or h1qbase, e.g.
            final=h1qbase:gamma_star=4      (a coder setting from Study 16)
            narrowfull=h1qbase:local_sum=NARROW_NEIGHBOR_ORIENTED
  keys: theta phi psi_lossy vmin vmax tinc P local_sum mode omega register D_A D_R u_max gamma_star gamma_0

Quantizer profiles: --profiles (default LL A3) plus, with --frozen, the frozen Stage C profiles
(tables mapped to each capture's wavelengths). Only the hybrid coder is run here (the flight
coder); if Study 16 favours another coder, quote its rate from coder_sweep.py.

Examples (from the repository root)
    python tools/p_sweep/final_compare.py --model-dir . --images data --verify --out results/final --workers 12
    python tools/p_sweep/final_compare.py --model-dir . --images data --predictors vorhaug h1qbase final=h1qbase:gamma_star=4 --frozen results/frozen_profiles.json --out results/final --workers 12

Outputs: results.csv (Stage A columns + predictor, qprofile), regions.csv, bands/, verify.json,
final_summary.md, final_B.png.
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
import quant_sweep as qs  # noqa: E402

V = ps.VORHAUG
BUILTIN = {
    "vorhaug": {"theta": V["theta"], "phi": V["phi"], "psi_lossy": V["psi"], "vmin": V["nu_min"], "vmax": V["nu_max"],
                "tinc": V["t_inc"], "P": 3, "local_sum": "NARROW_COLUMN_ORIENTED", "mode": "REDUCED", "omega": V["omega"],
                "D": V["D"], "register": V["R"], "D_A": V["D_A"], "D_R": V["D_R"], "u_max": V["u_max"],
                "gamma_star": V["gamma_star"], "gamma_0": V["gamma_0"]},
    "h1qbase": {"theta": 3, "phi": 4, "psi_lossy": 7, "vmin": -1, "vmax": 3, "tinc": 2048, "P": 3,
                "local_sum": "WIDE_NEIGHBOR_ORIENTED", "mode": "FULL", "omega": 19, "D": 16, "register": 64, "D_A": 5,
                "D_R": 9, "u_max": 18, "gamma_star": 6, "gamma_0": 1},
}
INT_KEYS = {"theta", "phi", "psi_lossy", "vmin", "vmax", "tinc", "P", "omega", "D", "register", "D_A", "D_R", "u_max",
            "gamma_star", "gamma_0"}
FIELDS = qs.FIELDS + ["predictor", "qprofile"]
DEV = ["lisbon", "bangladesh", "santarem"]


def parse_predictor(s):
    if s in BUILTIN:
        return s, dict(BUILTIN[s])
    if "=" not in s:
        raise SystemExit(f"--predictors {s}: use a built-in name ({', '.join(BUILTIN)}) or NAME=BASE:key=value,...")
    name, rest = s.split("=", 1)
    base, _, kv = rest.partition(":")
    if base not in BUILTIN:
        raise SystemExit(f"{s}: base must be one of {', '.join(BUILTIN)}")
    p = dict(BUILTIN[base])
    for item in filter(None, kv.split(",")):
        k, v = item.split("=")
        if k not in p:
            raise SystemExit(f"{s}: unknown key {k}")
        p[k] = int(v) if k in INT_KEYS else v.upper()
    if p["local_sum"] not in qs.LS_ALIASES.values():
        raise SystemExit(f"{s}: local_sum must be one of {', '.join(qs.LS_ALIASES.values())}")
    return name, p


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def report(out, pdf=False):
    S = json.loads((out / "settings.json").read_text())
    rows = list(qs.read_csv(out / "results.csv", qs.KEY).values()) if (out / "results.csv").exists() else []
    if not rows:
        return
    plt = qs._style()
    preds = S["predictors"]
    base = S["baseline"]
    qprofs = []
    for r in rows:
        if r["qprofile"] not in qprofs:
            qprofs.append(r["qprofile"])
    caps = [c for c in S["captures"] if any(r["image"] == c for r in rows)]
    get = {(r["image"], r["predictor"], r["qprofile"]): r for r in rows}
    cand = [p for p in preds if p != base]

    # figure: saving vs the baseline per capture, one panel per quantizer profile
    fig, axs = plt.subplots(1, len(qprofs), figsize=(7.2, 2.8), squeeze=False, sharey=True, gridspec_kw={"wspace": 0.12})
    w = 0.8 / max(len(cand), 1)
    cmap = plt.get_cmap("tab10")
    for i, q in enumerate(qprofs):
        ax = axs[0, i]
        for j, p in enumerate(cand):
            ys = []
            for n in caps:
                r, r0 = get.get((n, p, q)), get.get((n, base, q))
                ys.append(100 * (1 - _f(r["bps"]) / _f(r0["bps"])) if r and r0 else np.nan)
            ax.bar(np.arange(len(caps)) + (j - (len(cand) - 1) / 2) * w, ys, w, color=cmap(j), label=p)
        ax.axhline(0, color=qs.INK2, lw=0.7)
        ax.set_xticks(range(len(caps)))
        ax.set_xticklabels([qs.short(n) for n in caps], rotation=60, fontsize=7)
        ax.set_title(q, fontsize=8)
        if i == 0:
            ax.set_ylabel(f"rate saving vs {base} (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.08))
    qs._save(fig, out, "final_B", pdf)
    plt.close(fig)

    L = ["# Study 17: candidates against the HYPSO-1 flight configuration", ""]
    L.append("Same full native cubes, same quantizer profiles, same rate accounting (header + body + padding to the "
             "8-byte word; hybrid coder). Saving = 1 − rate / baseline rate.")
    L.append("")
    L.append("| profile | settings |")
    L.append("|---|---|")
    for p in preds:
        d = S["definitions"][p]
        L.append(f"| {p}{' (baseline)' if p == base else ''} | P {d['P']}, {d['local_sum'].lower().replace('_', ' ')}, "
                 f"{d['mode'].lower()}, Ω {d['omega']}, R {d['register']}, ν {d['vmin']}..{d['vmax']}, t_inc {d['tinc']}, "
                 f"Θ {d['theta']}, φ {d['phi']}, ψ {d['psi_lossy']}, U_max {d['u_max']}, γ* {d['gamma_star']}, "
                 f"γ0 {d['gamma_0']} |")
    L += ["", "## 1. Rate (bits/sample) and saving against the baseline", ""]
    L.append("| capture | quantizer | " + " | ".join(preds) + " |")
    L.append("|---|---|" + "---|" * len(preds))
    for n in caps:
        for q in qprofs:
            r0 = get.get((n, base, q))
            cells = []
            for p in preds:
                r = get.get((n, p, q))
                if not r:
                    cells.append("–")
                elif p == base or not r0:
                    cells.append(f"{_f(r['bps']):.4f}")
                else:
                    cells.append(f"{_f(r['bps']):.4f} ({100 * (1 - _f(r['bps']) / _f(r0['bps'])):+.2f} %)")
            L.append(f"| {qs.short(n)} | {q} | " + " | ".join(cells) + " |")
    L += ["", "## 2. Mean saving, development and held-out captures", "",
          "| candidate | quantizer | development | held-out |", "|---|---|---|---|"]
    for p in cand:
        for q in qprofs:
            dv, hv = [], []
            for n in caps:
                r, r0 = get.get((n, p, q)), get.get((n, base, q))
                if r and r0:
                    (dv if qs.match_prefix(n, S["dev"]) else hv).append(100 * (1 - _f(r["bps"]) / _f(r0["bps"])))
            L.append(f"| {p} | {q} | " + (f"{np.mean(dv):+.2f} % ({min(dv):+.2f} to {max(dv):+.2f})" if dv else "–") + " | "
                     + (f"{np.mean(hv):+.2f} % ({min(hv):+.2f} to {max(hv):+.2f})" if hv else "–") + " |")
    L += ["", "## 3. Fidelity at the same quantizer profile", "",
          "| capture | quantizer | " + " | ".join(f"{p}: RMSE / SAM med. (°) / max |e|" for p in preds) + " |",
          "|---|---|" + "---|" * len(preds)]
    for n in caps:
        for q in qprofs:
            if q == "LL":
                continue
            cells = []
            for p in preds:
                r = get.get((n, p, q))
                cells.append(f"{_f(r['rmse']):.3f} / {_f(r['sam_median_deg']):.4f} / {r['max_abs_err']}" if r else "–")
            L.append(f"| {qs.short(n)} | {q} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Checks", ""]
    ll = [r for r in rows if r["qprofile"] == "LL"]
    L.append("- Lossless exact (max |e| = 0) in " + f"{sum(int(r['max_abs_err']) == 0 for r in ll)}/{len(ll)} LL runs.")
    bad = [r for r in rows if int(r["bound_violations"]) != 0]
    L.append(f"- Bound |e| ≤ m: {'held in every run' if not bad else f'{len(bad)} run(s) break it'}.")
    if (out / "verify.json").exists():
        v = json.loads((out / "verify.json").read_text())
        L.append(f"- Fast engine vs the unmodified model on 16 × 16 crops (every profile): {sum(x['identical'] for x in v)}/{len(v)} identical.")
    dc = out / "decode_check.json"
    if dc.exists():
        d = json.loads(dc.read_text())
        L.append(f"- Stream decode (ccsds_decode.py): {sum(x['ok'] for x in d)}/{len(d)} saved streams decode to exactly s′.")
    else:
        L.append("- Stream decode: not run (--save-recon, then ccsds_decode.py --results on this folder).")
    L += ["", "## Figures", "", "- `final_B.png`"]
    (out / "final_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--out", default="final_results")
    ap.add_argument("--captures", nargs="+", default=DEV + ["doha", "finnmark"])
    ap.add_argument("--dev", nargs="+", default=DEV)
    ap.add_argument("--predictors", nargs="+", default=["vorhaug", "h1qbase"])
    ap.add_argument("--baseline", default="vorhaug")
    ap.add_argument("--profiles", nargs="+", default=["LL", "A3"])
    ap.add_argument("--frozen", help="frozen_profiles.json: adds the frozen quantizer profiles")
    ap.add_argument("--masks")
    ap.add_argument("--windows")
    ap.add_argument("--window-size", type=int, default=256)
    ap.add_argument("--crop")
    ap.add_argument("--center-crop")
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--save-recon", action="store_true", help="keep decoded cubes and compressed files (for ccsds_decode.py)")
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        report(out, a.pdf)
        print(f"Summary: {out / 'final_summary.md'}")
        return
    if not a.model_dir or not a.images:
        ap.error("--model-dir and --images are required (unless --plot-only)")
    preds = dict(parse_predictor(s) for s in a.predictors)
    if a.baseline not in preds:
        sys.exit(f"--baseline {a.baseline} is not among --predictors")
    a.bands = None
    ps.NC_OPTS.update(var=a.nc_var, axes=a.nc_axes)
    F = None
    if a.frozen:
        import transfer_sweep as ts
        F = ts.load_frozen(a.frozen)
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
        full = (Y, X) == (ny, nx)
        win = {"C0": qs.window_box(Y, X, min(a.window_size, Y, X))}
        masks = {}
        if full:
            for key, ws in extra_w.items():
                if qs.match_prefix(name, [key]):
                    for wn, spec in ws.items():
                        if wn != "C0":
                            win[wn] = qs.window_box(Y, X, a.window_size, spec[0], spec[1],
                                                    *((spec[2], spec[3]) if len(spec) >= 4 else (None, None)))
            if a.masks:
                for mp in sorted(Path(a.masks).glob("*__*.npy")):
                    cap, label = mp.stem.split("__", 1)
                    if qs.match_prefix(name, [cap]):
                        masks[label] = str(mp.resolve())
        vis = [i for i, v in enumerate(wl) if 400 <= v <= 800] if wl else None
        vis = vis if vis and 2 <= len(vis) < Z else None
        db = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (445, 555, 670)] if wl else [Z // 4, Z // 2, 3 * Z // 4]
        imgs[name] = {"path": str(Path(path).resolve()), "c": c, "crop": ps.crop_label(c, ny, nx, nz), "ny": Y, "nx": X,
                      "nz": Z, "wl": wl, "win": win, "masks": masks, "vis": vis, "db": db}
    caps = sorted(imgs, key=lambda n: (not qs.match_prefix(n, a.dev), n))
    if not caps:
        sys.exit("no image matches --captures")

    def qprofiles(n):
        im = imgs[n]
        out_ = []
        for p in a.profiles:
            A, R = qs.parse_profile(p)
            out_.append({"name": qs.profile_name(A, R), "A": A, "R": R, "a_table": None, "r_table": None})
        if F:
            have = {q["name"] for q in out_}
            out_ += [q for q in ts.profiles_for(F, im["wl"], im["nz"]) if q["name"] not in have]
        return out_

    sp = out / "settings.json"
    S = {"predictors": list(preds), "baseline": a.baseline, "definitions": preds, "captures": caps, "dev": a.dev}
    if sp.exists():
        old = json.loads(sp.read_text())
        for k, v in preds.items():
            if k in old.get("definitions", {}) and old["definitions"][k] != v:
                sys.exit(f"{out} has results for another definition of '{k}': rename it or use another --out")
        S["predictors"] = list(dict.fromkeys(old["predictors"] + list(preds)))
        S["definitions"] = {**old["definitions"], **preds}
        S["captures"] = sorted(set(old["captures"]) | set(caps), key=lambda n: (not qs.match_prefix(n, a.dev), n))
    sp.write_text(json.dumps(S, indent=1))
    for sub in ("bands", "detail", "windows", "recon", "streams"):
        (out / sub).mkdir(exist_ok=True)

    def job(n, pn, q, stage="final"):
        im = imgs[n]
        name = f"{pn}__{q['name']}"
        return {"path": im["path"], "image": n, "crop": im["crop"], "crop_t": im["c"], "A": q["A"], "R": q["R"],
                "profile": name, "rid": qs.run_id(n, im["crop"], name), "stage": stage, "save_recon": a.save_recon, "out": str(out),
                "wavelengths": im["wl"], "windows": im["win"], "masks": im["masks"], "sam_bands": list(range(im["nz"])),
                "vis_bands": im["vis"], "display_bands": im["db"], "psnr_bits": a.psnr_bits, "a_table": q["a_table"],
                "r_table": q["r_table"], **preds[pn], "_pred": pn, "_q": q["name"]}

    jobs = [job(n, pn, q) for n in caps for pn in preds for q in qprofiles(n)]
    print(f"{len(caps)} captures x {len(preds)} predictor profiles x {len(jobs) // max(len(caps) * len(preds), 1)} "
          f"quantizer profiles = {len(jobs)} encodes")
    if a.dry_run:
        return
    workers = max(1, min(a.workers or os.cpu_count() or 1, 61 if os.name == "nt" else 10**6))
    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker, initargs=(a.model_dir, dict(ps.NC_OPTS))) as pool:
        if a.verify:
            vj = []
            n = caps[0]
            im = imgs[n]
            h, w_ = min(16, im["ny"]), min(16, im["nx"])
            y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w_) // 2
            for pn in preds:
                for q in qprofiles(n):
                    vj.append({**job(n, pn, q, "verify"), "crop_t": (y0, y0 + h, x0, x0 + w_, im["c"][4], im["c"][5])})
            res = list(pool.map(qs.verify_job, vj))
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            bad = [r for r in res if not r["identical"]]
            if bad:
                sys.exit(f"Verification failed for {[r['profile'] for r in bad]} - not running.")
            print(f"Verified {len(res)} crops against the unmodified model: all identical.")
        done = qs.read_csv(out / "results.csv", qs.KEY)
        todo = [j for j in jobs if qs.key_of(j) not in done]
        print(f"Runs: {len(todo)} to do on {workers} workers")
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
                row = res["row"]
                row["predictor"], row["qprofile"] = j["_pred"], j["_q"]
                qs.append_csv(out / "results.csv", FIELDS, row)
                for rr in res["regions"]:
                    qs.append_csv(out / "regions.csv", qs.REGION_FIELDS, rr)
                k += 1
                print(f"  [{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {qs.short(j['image']):<10} {j['profile']:<22} "
                      f"{float(row['bps']):.4f} bps  max|e| {row['max_abs_err']}")
    report(out, a.pdf)
    print(f"Results: {out / 'results.csv'}\nSummary: {out / 'final_summary.md'}")


if __name__ == "__main__":
    main()
