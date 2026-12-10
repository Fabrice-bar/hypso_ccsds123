#!/usr/bin/env python3
"""
Study 16: entropy coder comparison on HYPSO cubes (Green Book CCSDS 120.2-G-2, section 4.3).

The three CCSDS 123.0-B-2 coders (hybrid, sample-adaptive, block-adaptive) and their
settings, at identical quantizer settings. The predictor output (mapped quantizer indices
delta) does not depend on the coder or the sample order, so each capture x quantizer
profile needs ONE predictor run; every coder setting is then costed exactly from delta
(coders.py, checked bit for bit against the model's own encoders with --verify).

What is swept (one setting at a time around each coder's default point)
  hybrid   gamma* 4..11 (Fig. 4-43), U_max (Fig. 4-42), gamma_0, order BIL / BIP / BSQ
           default = the study profile: U_max 18, gamma* 6, gamma_0 1, BIL
  SA       gamma* 4..11, U_max, gamma_0, accumulator init constant K 0..14 (Figs. 4-35 to 4-39)
           default = U_max 18, gamma* 6, gamma_0 1, K 0 (the model's defaults)
  BA       block size J 8 / 16 / 32 / 64 (Figs. 4-44, 4-45) x order BIL / BSQ / BIP; r = 4096
gamma_0 is swept up to gamma* - 1 (the standard needs gamma* >= gamma_0 + 1).

Quantizer profiles: --profiles (default LL A1 A3 A7 A15, the Fig. 4-34 axis), plus the frozen
Stage C profiles with --frozen frozen_profiles.json (tables mapped by wavelength, as in
transfer_sweep.py). Captures: development (Lisbon, Bangladesh, Santarem) choose the settings;
Doha and Finnmark check them (--holdout).

Rates: header (with the coder's own fields) + body + padding to the 8-byte output word, per
sample of the cube, as in every earlier study (the hybrid coder's accumulator-init side file
is not counted). Every run also checks that coders.py gives exactly the fast engine's bits
for the default hybrid setting, and stops if not.

Examples (from the repository root)
    python tools/p_sweep/coder_sweep.py --model-dir . --images data --verify --out results/coders --workers 12
    python tools/p_sweep/coder_sweep.py --model-dir . --images data --frozen results/frozen_profiles.json --out results/coders --workers 12
    python tools/p_sweep/coder_sweep.py --plot-only --out results/coders

Outputs: coders.csv (one row per capture x profile x coder setting), verify.json,
coders_vs_A.png (Fig. 4-34), hybrid_gamma_B.png (Fig. 4-43), umax_B.png (Fig. 4-42),
init_B.png (gamma_0 and K), ba_blocks_B.png (Fig. 4-45 and the order), coder_summary.md.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
import quant_sweep as qs  # noqa: E402
import coders  # noqa: E402

DEV = ["lisbon", "bangladesh", "santarem"]
HOLD = ["doha", "finnmark"]
FIELDS = ["image", "crop", "profile", "A", "R", "sweep", "coder", "order", "umax", "gstar", "g0", "K", "J", "r",
          "header_bits", "body_bits", "total_bits", "bps", "seconds"]
KEY = ["image", "crop", "profile", "coder", "order", "umax", "gstar", "g0", "K", "J", "r"]
COLORS = {"hybrid": "#191919", "sa": "#257de0", "ba_bil": "#f47230", "ba_bsq": "#b4470f", "ba_bip": "#e8a87c"}


def coder_grid(a):
    """[(sweep, spec)] in run order; the default point of each coder is listed once."""
    hy0 = dict(coder="hybrid", order="bil", umax=a.umax0, gstar=a.gstar0, g0=a.g00)
    sa0 = dict(coder="sa", order="bil", umax=a.umax0, gstar=a.gstar0, g0=a.g00, K=a.k0)
    out = [("default", hy0), ("default", sa0)]
    for base in (hy0, sa0):
        for g in a.gstar:
            if g != base["gstar"] and g >= base["g0"] + 1:
                out.append(("gstar", {**base, "gstar": g}))
        for u in a.umax:
            if u != base["umax"]:
                out.append(("umax", {**base, "umax": u}))
        for g0 in a.g0:
            if g0 != base["g0"] and base["gstar"] >= g0 + 1:
                out.append(("g0", {**base, "g0": g0}))
    for K in a.K:
        if K != sa0["K"]:
            out.append(("K", {**sa0, "K": K}))
    for o in ("bip", "bsq"):
        out.append(("order", {**hy0, "order": o}))
    for o in a.ba_orders:
        for J in a.J:
            out.append(("J", dict(coder="ba", order=o, J=J, r=a.r)))
    return out


def spec_key(sp):
    return tuple(str(sp.get(k, "")) for k in ("coder", "order", "umax", "gstar", "g0", "K", "J", "r"))


def run_job(job):
    """One predictor run, then every coder setting from delta."""
    import fast_engine
    t0 = time.perf_counter()
    cube, signed = qs._cube(job["path"], job["crop_t"])
    A, R = int(job["A"]), int(job["R"])
    ny, nx, nz = cube.shape
    M = ps._M
    hd = M["hd"]
    D = job["D"]

    def header(sp):
        h = ps.make_header(ny, nx, nz, signed, job["P"], job["local_sum"], job["mode"], (A, R), D,
                           qs.overrides_for(job, A, R))
        return coders.set_coder(h, hd, sp) if sp else h

    h0 = header(None)
    k = M["const"].ImageConstants(h0)
    nbits, _, st = fast_engine.compress(cube, h0, k, M, want_delta=True)
    delta = st["delta"]
    if st["bound_violations"]:
        raise RuntimeError("bound violated")
    word = 8 * ps.VORHAUG["word_bytes"]
    rows, seen = [], {}
    for sweep, sp in job["grid"]:
        key = spec_key(sp)
        if key not in seen:
            t1 = time.perf_counter()
            body = coders.body_bits(delta, D, sp, M)
            hb = len(header(sp).get_header_bitstreams()[0])
            tot = hb + body
            tot += (word - tot % word) % word
            seen[key] = (hb, body, tot, time.perf_counter() - t1)
        hb, body, tot, sec = seen[key]
        if sweep == "default" and sp["coder"] == "hybrid" and sp["order"] == "bil" and \
                (sp["umax"], sp["gstar"], sp["g0"]) == (18, 6, 1) and body != nbits:
            raise RuntimeError(f"coders.py gives {body} hybrid bits, the fast engine {nbits}: do not use these results")
        rows.append({"image": job["image"], "crop": job["crop"], "profile": job["profile"], "A": A, "R": R,
                     "sweep": sweep, **{f: sp.get(f, "") for f in ("coder", "order", "umax", "gstar", "g0", "K", "J", "r")},
                     "header_bits": hb, "body_bits": body, "total_bits": tot, "bps": round(tot / (ny * nx * nz), 6),
                     "seconds": round(sec, 2)})
    rows[0]["seconds"] = round(time.perf_counter() - t0, 1)
    return rows


def verify_job(job):
    """Model predictor + model encoder of every coder kind vs coders.py, on a small crop."""
    import fast_engine
    import importlib
    cube, signed = ps.load_cube(job["path"], job["crop_t"], native=True)
    A, R = int(job["A"]), int(job["R"])
    M = ps._M
    hd = M["hd"]
    pkg = M["hd"].__name__.rsplit(".", 1)[0]
    sae = importlib.import_module(pkg + ".sa_encoder")
    bae = importlib.import_module(pkg + ".ba_encoder")
    out = []
    h0 = ps.make_header(*cube.shape, signed, job["P"], job["local_sum"], job["mode"], (A, R), job["D"], qs.overrides_for(job, A, R))
    k0 = M["const"].ImageConstants(h0)
    _, _, st = fast_engine.compress(cube, h0, k0, M, want_delta=True)
    for sp in job["specs"]:
        h = coders.set_coder(ps.make_header(*cube.shape, signed, job["P"], job["local_sum"], job["mode"], (A, R), job["D"],
                                            qs.overrides_for(job, A, R)), hd, sp)
        k = M["const"].ImageConstants(h)
        with ps._silenced():
            p = M["pred"].Predictor(h, k, cube.astype(np.int64))
            p.run_predictor()
            d = p.get_predictor_output()
            E = {"hybrid": M["henc"].HybridEncoder, "sa": sae.SampleAdaptiveEncoder, "ba": bae.BlockAdaptiveEncoder}[sp["coder"]]
            e = E(h, k, d)
            e.run_encoder()
        same_delta = bool(np.array_equal(np.asarray(d, dtype=np.int64), st["delta"].astype(np.int64)))
        mine = coders.body_bits(st["delta"], job["D"], sp, M)
        out.append({"image": job["image"], "profile": job["profile"], "setting": coders.spec_name(sp),
                    "identical": same_delta and mine == len(e.bitstream), "model_bits": len(e.bitstream), "bits": mine,
                    "delta_identical": same_delta})
    return out


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _sel(rows, **kw):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def report(out, pdf=False):
    S = json.loads((out / "settings.json").read_text())
    rows = list(csv.DictReader(open(out / "coders.csv", newline=""))) if (out / "coders.csv").exists() else []
    if not rows:
        print("no results yet")
        return
    plt = qs._style()
    d = S["defaults"]
    caps = [c for c in S["captures"] if any(r["image"] == c for r in rows)]
    uni = sorted({(int(r["A"]), r["profile"]) for r in rows if int(r["R"]) == 0 and r["profile"] in ("LL",) + tuple(f"A{a}" for a in range(1, 64))})
    figs = []

    def default_rows(img, coder, order="bil", J=None):
        if coder == "hybrid":
            return _sel(rows, image=img, coder="hybrid", order=order, umax=d["umax"], gstar=d["gstar"], g0=d["g0"])
        if coder == "sa":
            return _sel(rows, image=img, coder="sa", order="bil", umax=d["umax"], gstar=d["gstar"], g0=d["g0"], K=d["K"])
        return _sel(rows, image=img, coder="ba", order=order, J=J)

    def bps_of(rr, prof):
        v = [_f(r["bps"]) for r in rr if r["profile"] == prof]
        return v[0] if v else float("nan")

    # 1. Fig 4-34: rate vs A for each coder
    nc = min(3, len(caps))
    nr = math.ceil(len(caps) / nc)
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 2.3 * nr + 0.5), squeeze=False, gridspec_kw={"hspace": 0.45, "wspace": 0.3})
    lines = [("hybrid", "bil", None, "hybrid (BIL)"), ("sa", "bil", None, "sample-adaptive"),
             ("ba", "bil", 64, "block-adaptive J64 BIL"), ("ba", "bsq", 64, "block-adaptive J64 BSQ"),
             ("ba", "bip", 64, "block-adaptive J64 BIP")]
    for i, n in enumerate(caps):
        ax = axs[i // nc, i % nc]
        ref = default_rows(n, "hybrid")
        xs = [a for a, p in uni]
        base = [bps_of(ref, p) for a, p in uni]
        for coder, order, J, lab in lines:
            rr = default_rows(n, coder, order, J)
            ys = [100 * (bps_of(rr, p) / b - 1) for (a, p), b in zip(uni, base)]
            if not any(y == y for y in ys):
                continue
            key = coder if coder != "ba" else f"ba_{order}"
            ax.plot(xs, ys, "-o", ms=3, lw=1.2, color=COLORS[key], label=lab)
        ax.axhline(0, color=qs.INK2, lw=0.6)
        ax.set_title(f"{qs.short(n)}\nhybrid {base[0]:.2f} to {base[-1]:.2f} bps", fontsize=8)
        ax.set_xlabel("absolute error limit A*")
        if i % nc == 0:
            ax.set_ylabel("rate vs default hybrid (%)")
    for j in range(len(caps), nr * nc):
        axs[j // nc, j % nc].axis("off")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.03))
    fig.text(0.5, -0.16, "Block-adaptive BIL and BSQ give the same blocks when the width is a multiple of J (Green Book 4.3.4.2).",
             ha="center", fontsize=7, color=qs.INK2)
    qs._save(fig, out, "coders_vs_A", pdf)
    plt.close(fig)
    figs.append("coders_vs_A.png")

    # helper: % above the best value of a sweep, per (capture, profile), then mean / min / max over captures
    def sweep_curve(coder, param, values, base_filter):
        res = {}
        for a, p in uni:
            per = []
            for n in caps:
                rr = [r for r in rows if r["image"] == n and r["profile"] == p and r["coder"] == coder and
                      all(str(r[k]) == str(v) for k, v in base_filter.items() if k != param)]
                byv = {int(r[param]): _f(r["bps"]) for r in rr}
                if not byv:
                    continue
                best = min(byv.values())
                per.append([100 * (byv[v] / best - 1) if v in byv else float("nan") for v in values])
            if per:
                res[(a, p)] = np.array(per)
        return res

    def draw(ax, coder, param, values, base, title, ref=None):
        cmap = plt.get_cmap("viridis")
        res = sweep_curve(coder, param, values, base)
        for i, ((a, p), arr) in enumerate(res.items()):
            if ref is not None:  # relative to a fixed value instead of the best
                iref = values.index(ref)
                arr = 100 * ((1 + arr / 100) / (1 + arr[:, [iref]] / 100) - 1)
            m = np.nanmean(arr, axis=0)
            c = cmap(i / max(len(res) - 1, 1))
            ax.plot(values, m, "-o", ms=3, lw=1.2, color=c, label=p)
            if arr.shape[0] > 1:
                ax.fill_between(values, np.nanmin(arr, axis=0), np.nanmax(arr, axis=0), color=c, alpha=0.12, lw=0)
        ax.set_title(title)
        ax.set_xlabel(param.replace("gstar", "γ*").replace("g0", "γ0").replace("umax", "U_max"))
        ax.axhline(0, color=qs.INK2, lw=0.7)

    base_h = {"order": "bil", "umax": d["umax"], "gstar": d["gstar"], "g0": d["g0"]}
    base_s = {**base_h, "K": d["K"]}
    gs = sorted({int(r["gstar"]) for r in rows if r["coder"] == "hybrid" and r["sweep"] in ("gstar", "default")})
    us = sorted({int(r["umax"]) for r in rows if r["coder"] == "hybrid" and r["sweep"] in ("umax", "default")})
    g0s = sorted({int(r["g0"]) for r in rows if r["sweep"] in ("g0", "default") and r["coder"] == "hybrid"})
    Ks = sorted({int(r["K"]) for r in rows if r["coder"] == "sa" and r["sweep"] in ("K", "default")})

    # 2. Fig 4-43: hybrid gamma*, and SA gamma*
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.3})
    draw(axs[0], "hybrid", "gstar", gs, base_h, "hybrid: rescaling counter size")
    draw(axs[1], "sa", "gstar", gs, base_s, "sample-adaptive: rescaling counter size")
    axs[0].set_ylabel("rate above the best value (%)\nmean over captures, band = range")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
    qs._save(fig, out, "hybrid_gamma_B", pdf)
    plt.close(fig)
    figs.append("hybrid_gamma_B.png")

    # 3. Fig 4-42: U_max
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.3})
    draw(axs[0], "hybrid", "umax", us, base_h, "hybrid: unary length limit")
    draw(axs[1], "sa", "umax", us, base_s, "sample-adaptive: unary length limit")
    axs[0].set_ylabel("rate above the best value (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
    qs._save(fig, out, "umax_B", pdf)
    plt.close(fig)
    figs.append("umax_B.png")

    # 4. initial settings: gamma_0 (both), K (SA)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.35})
    draw(axs[0], "hybrid", "g0", g0s, base_h, "hybrid: γ0")
    draw(axs[1], "sa", "g0", g0s, base_s, "sample-adaptive: γ0")
    draw(axs[2], "sa", "K", Ks, base_s, "sample-adaptive: K")
    axs[0].set_ylabel("rate above the best value (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
    qs._save(fig, out, "init_B", pdf)
    plt.close(fig)
    figs.append("init_B.png")

    # 5. Fig 4-45: block size relative to J = 64 (BIL), and the order at the best J
    Js = sorted({int(r["J"]) for r in rows if r["coder"] == "ba"})
    if Js:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.3})
        draw(axs[0], "ba", "J", Js, {"order": "bil", "r": S["r"]}, "block-adaptive (BIL): vs J = 64",
             ref=64 if 64 in Js else None)
        axs[0].set_ylabel("rate change (%)")
        ax = axs[1]
        cmap = plt.get_cmap("viridis")
        for i, (a, p) in enumerate(uni):
            ys = []
            for o in ("bil", "bsq", "bip"):
                v = []
                for n in caps:
                    rr = [_f(r["bps"]) for r in rows if r["image"] == n and r["profile"] == p and r["coder"] == "ba" and r["order"] == o]
                    hy = default_rows(n, "hybrid")
                    hb = bps_of(hy, p)
                    if rr and hb == hb:
                        v.append(100 * (min(rr) / hb - 1))
                ys.append(np.mean(v) if v else float("nan"))
            ax.plot(["BIL", "BSQ", "BIP"], ys, "-o", ms=3, lw=1.2, color=cmap(i / max(len(uni) - 1, 1)), label=p)
        ax.set_title("block-adaptive at its best J: above hybrid")
        ax.set_ylabel("rate above default hybrid (%)")
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
        qs._save(fig, out, "ba_blocks_B", pdf)
        plt.close(fig)
        figs.append("ba_blocks_B.png")

    write_summary(out, S, rows, caps, figs)


def write_summary(out, S, rows, caps, figs):
    d = S["defaults"]
    profs = []
    for r in rows:
        if r["profile"] not in profs:
            profs.append(r["profile"])
    dev = [n for n in caps if qs.match_prefix(n, S["dev"])]
    hold = [n for n in caps if not qs.match_prefix(n, S["dev"])]
    L = ["# Study 16: entropy coder comparison", ""]
    P = S["profile"]
    L.append(f"Predictor: P={P['P']}, {P['local_sum'].lower().replace('_', ' ')}, {P['mode'].lower()}, Ω={P['omega']}, "
             f"register {P['register']}, ν={P['vmin']}..{P['vmax']}, t_inc={P['tinc']}, Θ={P['theta']}, φ={P['phi']}, "
             f"ψ={P['psi_lossy']}. Rates = header + body + padding to the 8-byte word. Default hybrid: U_max {d['umax']}, "
             f"γ* {d['gstar']}, γ0 {d['g0']}, BIL. Default SA: the same and K {d['K']}. Block-adaptive: r = {S['r']}.")
    L.append("")

    def best(n, p, coder):
        rr = [r for r in rows if r["image"] == n and r["profile"] == p and r["coder"] == coder]
        return min(rr, key=lambda r: _f(r["bps"])) if rr else None

    def dflt(n, p):
        rr = _sel(rows, image=n, profile=p, coder="hybrid", order="bil", umax=d["umax"], gstar=d["gstar"], g0=d["g0"])
        return rr[0] if rr else None

    L += ["## 1. Best of each coder against the default hybrid", "",
          "| capture | profile | hybrid default (bps) | hybrid best | SA best | BA best |", "|---|---|---|---|---|---|"]
    for n in caps:
        for p in profs:
            r0 = dflt(n, p)
            if not r0:
                continue
            b0 = _f(r0["bps"])
            cells = []
            for c in ("hybrid", "sa", "ba"):
                b = best(n, p, c)
                cells.append(f"{_f(b['bps']):.4f} ({100 * (_f(b['bps']) / b0 - 1):+.2f} %, {coders.spec_name({k: (int(v) if str(v).lstrip('-').isdigit() else v) for k, v in b.items() if k in ('coder', 'order', 'umax', 'gstar', 'g0', 'K', 'J', 'r')}).split(' ', 1)[1]})" if b else "–")
            L.append(f"| {qs.short(n)} | {p} | {b0:.4f} | " + " | ".join(cells) + " |")
    L.append("")
    # recommended settings: per coder, the setting with the lowest mean rate over development captures and profiles
    L += ["## 2. Settings chosen on the development captures, checked on the held-out ones", "",
          "Each setting is scored by its mean rate above the default hybrid over the development captures and all "
          "profiles; the best per coder is then applied unchanged to the held-out captures.", "",
          "| coder | chosen setting | development: mean vs default hybrid | held-out: mean vs default hybrid |", "|---|---|---|---|"]
    for c in ("hybrid", "sa", "ba"):
        settings = {}
        for r in rows:
            if r["coder"] != c:
                continue
            settings.setdefault(spec_key_row(r), []).append(r)
        scored = []
        for k, rr in settings.items():
            dv, hv = [], []
            for r in rr:
                r0 = dflt(r["image"], r["profile"])
                if not r0:
                    continue
                v = 100 * (_f(r["bps"]) / _f(r0["bps"]) - 1)
                (dv if r["image"] in dev else hv if r["image"] in hold else []).append(v)
            if dv:
                scored.append((np.mean(dv), np.mean(hv) if hv else float("nan"), rr[0]))
        if not scored:
            continue
        m, hm, r = min(scored, key=lambda x: x[0])
        nm = coders.spec_name({k: (int(v) if str(v).lstrip('-').isdigit() else v) for k, v in r.items()
                               if k in ('coder', 'order', 'umax', 'gstar', 'g0', 'K', 'J', 'r')})
        L.append(f"| {c} | {nm} | {m:+.2f} % | " + ("–" if hm != hm else f"{hm:+.2f} %") + " |")
    L.append("")
    L.append("Rule (plan): a coder or setting that saves less than the spread between captures, or wins only on the "
             "development captures, is not worth leaving the flight default for.")
    L.append("")
    if (out / "verify.json").exists():
        v = json.loads((out / "verify.json").read_text())
        L += ["## 3. Checks", "", f"- coders.py vs the model's own encoders (16 × 16 crops, all bands): "
              f"{sum(x['identical'] for x in v)}/{len(v)} identical, predictor output identical in "
              f"{sum(x['delta_identical'] for x in v)}/{len(v)}."]
    L.append("- Every run: coders.py reproduced the fast engine's hybrid bits exactly (the run stops otherwise).")
    L += ["", "## Figures", ""] + [f"- `{f}`" for f in figs]
    (out / "coder_summary.md").write_text("\n".join(L) + "\n")


def spec_key_row(r):
    return tuple(r[k] for k in ("coder", "order", "umax", "gstar", "g0", "K", "J", "r"))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--out", default="coder_results")
    ap.add_argument("--captures", nargs="+", default=DEV + HOLD)
    ap.add_argument("--dev", nargs="+", default=DEV, help="captures that choose the settings (default lisbon bangladesh santarem)")
    ap.add_argument("--profiles", nargs="+", default=["LL", "A1", "A3", "A7", "A15"])
    ap.add_argument("--frozen", help="frozen_profiles.json from transfer_sweep.py freeze: adds those profiles")
    ap.add_argument("--gstar", type=int, nargs="+", default=list(range(4, 12)))
    ap.add_argument("--umax", type=int, nargs="+", default=[8, 12, 16, 18, 20, 24, 28, 32])
    ap.add_argument("--g0", type=int, nargs="+", default=list(range(1, 9)))
    ap.add_argument("--K", type=int, nargs="+", default=list(range(0, 15)))
    ap.add_argument("--J", type=int, nargs="+", default=[8, 16, 32, 64])
    ap.add_argument("--ba-orders", nargs="+", default=["bil", "bsq", "bip"])
    ap.add_argument("--r", type=int, default=4096, help="block-adaptive reference sample interval (default 4096, the largest)")
    ap.add_argument("--umax0", type=int, default=18)
    ap.add_argument("--gstar0", type=int, default=6)
    ap.add_argument("--g00", type=int, default=1)
    ap.add_argument("--k0", type=int, default=0)
    ap.add_argument("--crop")
    ap.add_argument("--center-crop")
    # predictor: the quantization study's
    ap.add_argument("--theta", type=int, default=3)
    ap.add_argument("--phi", type=int, default=4)
    ap.add_argument("--psi", type=int)
    ap.add_argument("--vmin", type=int, default=-1)
    ap.add_argument("--vmax", type=int, default=3)
    ap.add_argument("--tinc", type=int, default=2**11)
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--local-sum", default="wide-neighbor", choices=list(qs.LS_ALIASES))
    ap.add_argument("--mode", default="full", choices=["full", "reduced"])
    ap.add_argument("--omega", type=int, default=19)
    ap.add_argument("--register", type=int, default=64)
    ap.add_argument("--dynamic-range", type=int, default=16)
    ap.add_argument("--D-A", dest="D_A", type=int, default=5)
    ap.add_argument("--D-R", dest="D_R", type=int, default=9)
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
        print(f"Plots and summary: {out}")
        return
    if not a.model_dir or not a.images:
        ap.error("--model-dir and --images are required (unless --plot-only)")
    a.psi_lossy = (2**a.theta - 1) if a.psi is None else a.psi
    a.local_sum = qs.LS_ALIASES[a.local_sum]
    a.mode = a.mode.upper()
    a.D = a.dynamic_range
    a.bands = None
    ps.NC_OPTS.update(var=a.nc_var, axes=a.nc_axes)
    import fast_engine
    if getattr(fast_engine, "VERSION", 1) < 6:
        sys.exit(f"{fast_engine.__file__} is older than version 6 (mapped quantizer indices). Use the one that came with this script.")
    profile = {k: getattr(a, k) for k in qs.PROFILE}
    grid = coder_grid(a)

    imgs = {}
    for path in ps.collect_images(a.images):
        name, _, nz, ny, nx = ps.parse_image_name(path)
        if not qs.match_prefix(name, a.captures):
            continue
        c = ps.resolve_crop(a, ny, nx, nz)
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl[c[4]:c[5]]] if wl is not None and len(wl) == nz else None
        imgs[name] = {"path": str(Path(path).resolve()), "c": c, "crop": ps.crop_label(c, ny, nx, nz), "wl": wl,
                      "ny": c[1] - c[0], "nx": c[3] - c[2], "nz": c[5] - c[4]}
    caps = sorted(imgs, key=lambda n: (not qs.match_prefix(n, a.dev), n))
    if not caps:
        sys.exit("no image matches --captures")
    profs = []
    for p in a.profiles:
        A, R = qs.parse_profile(p)
        profs.append({"name": qs.profile_name(A, R), "A": A, "R": R, "a_table": None, "r_table": None})
    frozen = None
    if a.frozen:
        import transfer_sweep as ts
        frozen = ts.load_frozen(a.frozen)
        if frozen["predictor"] != profile:
            sys.exit("--frozen was made with another predictor profile than this run's")
    njobs = len(caps) * (len(profs) + (len(frozen["profiles"]) if frozen else 0))
    print(f"{len(caps)} captures, {njobs} predictor runs, {len(grid)} coder settings each "
          f"({len({spec_key(s) for _, s in grid})} distinct)")
    if a.dry_run:
        return
    sp = out / "settings.json"
    S = {"profile": profile, "captures": caps, "dev": a.dev, "r": a.r,
         "defaults": {"umax": a.umax0, "gstar": a.gstar0, "g0": a.g00, "K": a.k0}}
    if sp.exists():
        old = json.loads(sp.read_text())
        if old["profile"] != profile:
            sys.exit(f"{out} holds results for another predictor profile: use another --out")
        S["captures"] = sorted(set(old["captures"]) | set(caps), key=lambda n: (not qs.match_prefix(n, a.dev), n))
    sp.write_text(json.dumps(S, indent=1))

    def jobs_for(n):
        im = imgs[n]
        base = {"path": im["path"], "image": n, "crop": im["crop"], "crop_t": im["c"], **profile}
        out_ = [{**base, "profile": p["name"], "A": p["A"], "R": p["R"]} for p in profs]
        if frozen:
            for p in ts.profiles_for(frozen, im["wl"], im["nz"]):
                if p["name"] in {q["name"] for q in profs}:
                    continue
                out_.append({**base, "profile": p["name"], "A": p["A"], "R": p["R"], "a_table": p["a_table"], "r_table": p["r_table"]})
        return out_

    workers = max(1, min(a.workers or os.cpu_count() or 1, 61 if os.name == "nt" else 10**6))
    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker, initargs=(a.model_dir, dict(ps.NC_OPTS))) as pool:
        if a.verify:
            vs = [dict(coder="hybrid", order=o, umax=u, gstar=g, g0=g0) for o, u, g, g0 in
                  [("bil", a.umax0, a.gstar0, a.g00), ("bsq", 18, 6, 1), ("bip", 8, 4, 1), ("bil", 32, 11, 5)]]
            vs += [dict(coder="sa", order=o, umax=u, gstar=g, g0=g0, K=K) for o, u, g, g0, K in
                   [("bil", a.umax0, a.gstar0, a.g00, a.k0), ("bsq", 12, 9, 3, 7), ("bil", 32, 4, 1, 14)]]
            vs += [dict(coder="ba", order=o, J=J, r=r) for o, J, r in
                   [("bil", 8, a.r), ("bsq", 64, a.r), ("bip", 16, a.r), ("bil", 32, 3)]]
            vj = []
            for n in caps[:2]:
                im = imgs[n]
                h, w_ = min(16, im["ny"]), min(16, im["nx"])
                y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w_) // 2
                for p in profs[:3]:
                    vj.append({"path": im["path"], "image": n, "crop_t": (y0, y0 + h, x0, x0 + w_, im["c"][4], im["c"][5]),
                               "profile": p["name"], "A": p["A"], "R": p["R"], "specs": vs, **profile})
            print(f"Verifying coders.py against the model's encoders: {len(vj)} crops x {len(vs)} settings ...")
            res = [x for rr in pool.map(verify_job, vj) for x in rr]
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            bad = [r for r in res if not r["identical"]]
            for r in bad:
                print(f"  MISMATCH {qs.short(r['image'])} {r['profile']} {r['setting']}: model {r['model_bits']}, here {r['bits']}")
            if bad:
                sys.exit("Verification failed - not running the study.")
            print(f"  all {len(res)} identical.")
        done = qs.read_csv(out / "coders.csv", KEY)
        todo = []
        for n in caps:
            for j in jobs_for(n):
                if not all(tuple(str(x) for x in (n, imgs[n]["crop"], j["profile"], *spec_key(s))) in done for _, s in grid):
                    todo.append({**j, "grid": grid})
        print(f"Runs: {len(todo)} to do on {workers} workers")
        t0 = time.time()
        pend = {pool.submit(run_job, j): j for j in todo}
        k = 0
        while pend:
            fin, _ = wait(pend, return_when=FIRST_COMPLETED)
            for f in fin:
                j = pend.pop(f)
                try:
                    rows = f.result()
                except Exception as e:
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit(f"FAILED {qs.short(j['image'])} {j['profile']}: {e}")
                for r in rows:
                    if tuple(str(r[x]) for x in KEY) not in done:
                        qs.append_csv(out / "coders.csv", FIELDS, r)
                        done[tuple(str(r[x]) for x in KEY)] = r
                k += 1
                hy = rows[0]
                print(f"  [{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {qs.short(j['image']):<10} {j['profile']:<8} "
                      f"hybrid {float(hy['bps']):.4f} bps; best overall "
                      f"{min(float(r['bps']) for r in rows):.4f}")
    report(out, a.pdf)
    print(f"Results: {out / 'coders.csv'}\nPlots and summary: {out}")


if __name__ == "__main__":
    main()
