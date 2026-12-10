#!/usr/bin/env python3
"""
Stage B of the HYPSO quantization study plan (revision 2): error limits by wavelength.

Stage A gave every band the same error (absolute limit) or tied the error to brightness
(relative limit). Stage B sets the error band by band with the standard's band-dependent
limits (CCSDS 123.0-B-2 4.8.2.1; Green Book 3.2.4.1), and measures whether that buys
fidelity where it matters at the same rate. Everything else is the Stage A setup: the
same frozen predictor, full native cubes, the same windows and masks, the decoder's
output s' (checked bit for bit against the model with --verify).

Stages (--stages, default: diagnose run report)
-----------------------------------------------
diagnose  Per band and capture, from the data only: mean, 1/50/99th percentile and saturated
          share of the DN; a noise proxy (robust spread of neighbour differences inside the
          'sea' mask, or the whole image without one, saturated samples left out; the
          smaller of the across- and along-track estimates, so column stripes do not inflate it);
          signal / noise proxy over that region and over the whole image. Saturated samples are
          found as a plateau at the cube's maximum (or --sat-dn). Writes
          band_stats.csv and band_diagnostics.png. The noise proxy is NOT a sensor-noise
          calibration: texture, stripes and sun glint enter it. Use it to decide the band
          map, and as the input of the noise-proxy tables, labelled as a proxy.
run       Builds and freezes the band map and the tables, then encodes every development
          capture with every profile:
            reference   LL, A1, A3, A7, A15 (uniform absolute: the curve the tables are judged
                        against at equal rate; they also give bits per band)
            W tables    A_z by class, protected / ordinary / weak (default W1 = 1/3/7 and
                        W2 = 3/7/15 DN, the plan's tables), alone and with a uniform relative
                        limit (default R* = 32, the plan's, and 128, the Stage A compromise)
            NP tables   (noise-proxy) A_z proportional to the noise proxy of each band, scaled
                        so the Stage A rule rate = lossless - mean_z log2(2 A_z + 1) matches
                        uniform A3 (NP3) and A7 (NP7). Theory: for weighted squared error with
                        weight 1/sigma_z^2 the best step is proportional to sigma_z (Green Book
                        4.2.7.1, Figs 4-30/4-31 for the noise argument). Proxy, not calibration.
            RZ tables   (optional, --rz) relative limit by class, alone and with a uniform A7 cap.
report    band_summary.md and the figures (also --plot-only).

The band map (band_map.csv; frozen at the first run, like the windows)
  protected  the nearest band to each --protect-nm wavelength and its --protect-neighbors
             neighbours on each side (default 490 and 560 nm, 1 neighbour: a blue/green
             water ratio, the plan's example); or --protect-bands indices
  weak       only with evidence: --weak-edge N (the N shortest and N longest bands; N = 3 are the
             channels Justo et al. 2023 leave out of their HYPSO-1 classifier as noisy),
             --weak-nm ranges (with --weak-evidence saying why), and/or --weak-rule snr:F (bands
             whose whole-image SNR proxy is below F x the median band; proxy evidence). None by
             default, as the plan says. Do not use the SNR over water for this: water is dark
             in the red and NIR because it absorbs there, not because the band is poor.
  ordinary   all other bands
  A protected band is never weak. Changing the map later needs --refresh (or a new --out).

Measured per run (on top of everything Stage A measures): bits per band (fast engine
version 5; a low-entropy codeword counts for the band of the sample that completes it);
RMSE, RRMSE and max error per class, over the whole image and over the 'sea' mask; the
change of the blue/green band ratio (--ratio-nm, default the first two protected
wavelengths) over the 'sea' mask: mean, RMS and 95th percentile of decoded/original - 1.
The ratio is in DN: for a calibration that only scales each band it equals the change of
the radiance ratio; with dark offsets it does not (a proxy, as the plan says).

Equal-rate judgement (band_summary.md): every table is compared with the uniform absolute
curve (A1..A15, interpolated at the table's measured rate) on protected-band error, all-band
error, relative error, spectral angle and the ratio. The plan's rule: a table that saves
little, or helps in only one scene, loses to the simpler uniform profile.

Examples (from the repository root)
    python tools/p_sweep/band_sweep.py --model-dir . --images data --masks results/regions/masks --tinc 2048 --stages diagnose --out results/quant_b --workers 12
    python tools/p_sweep/band_sweep.py --model-dir . --images data --windows results/regions/windows.json --masks results/regions/masks --tinc 2048 --verify --out results/quant_b --workers 12
    python tools/p_sweep/band_sweep.py --model-dir . --images data ... --weak-nm 387:420 770:803 --weak-evidence "..." --refresh
    python tools/p_sweep/band_sweep.py --plot-only --out results/quant_b --stage-a results/quant

Outputs in --out
    band_stats.csv      per capture and band: signal, saturation, noise proxy, SNR proxy
    band_map.csv        band, wavelength, class, evidence and A_z / r_z of every table
    results.csv         one row per encode: Stage A columns + table id, class metrics, ratio,
                        bits per class
    regions.csv, bands/*.csv, detail/*.npz, windows/*.npz   as in Stage A
    bandbits/*.csv      bits per band of each run
    band_diagnostics.png, tables_B.png, rate_fidelity_B.png, per_band_B.png, band_bits_B.png,
    band_summary.md, settings.json, verify.json

Needs p_sweep.py, quant_sweep.py and fast_engine.py version 5 from the same folder, and Numba.
"""

import argparse
import csv
import hashlib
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

CLASSES = ("protected", "ordinary", "weak")
CLASS_COLORS = {"protected": "#257de0", "weak": "#b0b0b0"}
REFS = ["LL", "A1", "A3", "A7", "A15"]
EXTRA_FIELDS = ["kind", "table_id", "bits_protected", "bits_ordinary", "bits_weak", "tail_bits",
                *[f"{m}_{c}{r}" for r in ("", "_sea") for m in ("rmse", "rrmse_pct", "max_abs_err") for c in CLASSES],
                "ratio_n", "ratio_bias_pct", "ratio_rms_pct", "ratio_p95_pct", "ratio_max_pct"]
FIELDS = qs.FIELDS + EXTRA_FIELDS
STAT_FIELDS = ["image", "band", "wavelength_nm", "mean_dn", "p1_dn", "p50_dn", "p99_dn", "sat_dn", "saturated_frac",
               "noise_region", "noise_px", "noise_dx", "noise_dy", "noise_proxy", "mean_region_dn", "snr_proxy", "snr_all"]
JUSTO = ("Justo et al. 2023 (HYPSO-1 Sea-Land-Cloud dataset, IGARSS) leave out the first and last three channels "
         "as noisy")
O2_NM = (687.0, 760.0)  # oxygen B and A absorption bands (visible as dips in HYPSO-1 spectra)
INK, INK2 = qs.INK, qs.INK2
PROFILE_COLORS = {"A": "#191919", "W1": "#f47230", "W2": "#b4470f", "NP": "#6a51a3", "RZ": "#0f7b6c", "R": "#257de0"}


# ----------------------------------------------------------------------------
# Band statistics (diagnose)
# ----------------------------------------------------------------------------

def _mad_sigma(d):
    if d.size < 50:
        return float("nan")
    d = d.astype(np.float64)
    med = np.median(d)
    return float(1.4826 * np.median(np.abs(d - med)) / math.sqrt(2.0))


def band_stats(job):
    """Signal and noise-proxy statistics of every band of one capture (runs in a worker)."""
    cube, _ = ps.load_cube(job["path"], job["crop_t"], native=True)
    Y, X, Z = cube.shape
    # Saturation level: given, or the cube's maximum when at least 1 in 10,000 samples sit exactly on it
    # (clipped pixels form a flat plateau, Justo et al. 2023 Fig. 3a); otherwise nothing is treated as saturated.
    top = int(cube.max())
    if job.get("sat_dn"):
        sat = int(job["sat_dn"])
    elif np.count_nonzero(cube == top) >= 1e-4 * cube.size:
        sat = top
    else:
        sat = 2 ** job["D"]
    region = None
    if job.get("noise_mask"):
        region = np.load(job["noise_mask"]).astype(bool)
        if region.shape != (Y, X):
            raise ValueError(f"mask {job['noise_mask']} has shape {region.shape}, the image is {Y}x{X}")
    wl = job["wavelengths"]
    rows = []
    for z in range(Z):
        b = np.asarray(cube[:, :, z], dtype=np.int32)
        sub = b[::2, ::2].ravel()
        valid = b < sat
        m = valid if region is None else (valid & region)
        dx = (b[:, 1:] - b[:, :-1])[m[:, 1:] & m[:, :-1]]
        dy = (b[1:, :] - b[:-1, :])[m[1:, :] & m[:-1, :]]
        sx, sy = _mad_sigma(dx), _mad_sigma(dy)
        cands = [s for s in (sx, sy) if math.isfinite(s)]
        sig = min(cands) if cands else float("nan")
        mreg = float(b[m].mean()) if m.any() else float("nan")
        mall = float(b[valid].mean()) if valid.any() else float("nan")
        rows.append({"image": job["image"], "band": z, "wavelength_nm": "" if wl is None else round(wl[z], 3),
                     "mean_dn": round(float(b.mean()), 3), "p1_dn": float(np.percentile(sub, 1)),
                     "p50_dn": float(np.percentile(sub, 50)), "p99_dn": float(np.percentile(sub, 99)),
                     "sat_dn": sat if sat < 2 ** job["D"] else "", "saturated_frac": round(float((b >= sat).mean()), 6),
                     "noise_region": job.get("noise_region_name") or "all", "noise_px": int(m.sum()),
                     "noise_dx": round(sx, 4), "noise_dy": round(sy, 4), "noise_proxy": round(sig, 4),
                     "mean_region_dn": round(mreg, 3),
                     "snr_proxy": round(mreg / sig, 3) if sig and math.isfinite(sig) and sig > 0 else "",
                     "snr_all": round(mall / sig, 3) if sig and math.isfinite(sig) and sig > 0 else ""})
    return rows


def median_over_images(stats, field, images, nz):
    out = np.full(nz, np.nan)
    for z in range(nz):
        v = [float(r[field]) for r in stats if r["image"] in images and int(r["band"]) == z and r[field] not in ("", "nan")]
        v = [x for x in v if math.isfinite(x)]
        if v:
            out[z] = float(np.median(v))
    return out


# ----------------------------------------------------------------------------
# Band map and tables
# ----------------------------------------------------------------------------

def parse_range(s):
    a, b = s.split(":")
    a, b = float(a), float(b)
    return (min(a, b), max(a, b))


def build_band_map(wl, nz, args, snr=None):
    cls = ["ordinary"] * nz
    ev = [""] * nz
    if args.protect_bands:
        prot = [(int(z), f"band {int(z)} given with --protect-bands") for z in args.protect_bands]
    elif args.protect_nm:
        if wl is None:
            raise SystemExit("--protect-nm needs wavelengths in the files; use --protect-bands instead")
        prot = []
        for w in args.protect_nm:
            zc = int(np.argmin(np.abs(np.asarray(wl) - w)))
            for d in range(-args.protect_neighbors, args.protect_neighbors + 1):
                if 0 <= zc + d < nz:
                    prot.append((zc + d, f"within {args.protect_neighbors} band(s) of {w:g} nm (product wavelength)"))
    else:
        prot = []
    for z, e in prot:
        if not 0 <= z < nz:
            raise SystemExit(f"protected band {z} outside 0..{nz - 1}")
        cls[z], ev[z] = "protected", e
    if args.weak_edge:
        n = args.weak_edge
        order = list(np.argsort(wl)) if wl is not None else list(range(nz))
        for z in order[:n] + order[-n:]:
            if cls[z] != "protected":
                cls[z] = "weak"
                ev[z] = f"one of the {n} shortest or longest wavelength channels (--weak-edge {n}); " + JUSTO
    if args.weak_nm:
        if wl is None:
            raise SystemExit("--weak-nm needs wavelengths in the files")
        for s in args.weak_nm:
            lo, hi = parse_range(s)
            for z in range(nz):
                if lo <= wl[z] <= hi and cls[z] != "protected":
                    cls[z] = "weak"
                    ev[z] = args.weak_evidence or f"in {lo:g}-{hi:g} nm (user range; state the evidence with --weak-evidence)"
    if args.weak_rule:
        kind, f = args.weak_rule.split(":")
        if kind != "snr":
            raise SystemExit("--weak-rule must be snr:F, e.g. snr:0.25")
        if snr is None or not np.isfinite(snr).any():
            raise SystemExit("--weak-rule snr:F needs band_stats.csv: run --stages diagnose first")
        thr = float(f) * float(np.nanmedian(snr))
        for z in range(nz):
            if np.isfinite(snr[z]) and snr[z] < thr and cls[z] != "protected":
                cls[z] = "weak"
                ev[z] = (ev[z] + "; " if ev[z] else "") + (f"whole-image SNR proxy {snr[z]:.1f} < {float(f):g} x median "
                                                           f"{np.nanmedian(snr):.1f} (proxy, not calibration)")
    return cls, ev


def parse_table(s):
    name, vals = s.split("=")
    v = [int(x) for x in vals.split("/")]
    if len(v) != 3:
        raise SystemExit(f"table {s}: give protected/ordinary/weak, e.g. W1=1/3/7")
    return name.strip().upper(), dict(zip(CLASSES, v))


def noise_table(sigma, A, amax):
    """A_z ~ sigma_z (step 2A_z+1 = k sigma_z), with k set so mean_z log2(2 A_z + 1) = log2(2A + 1)."""
    target = math.log2(2 * A + 1)
    s = np.where(np.isfinite(sigma) & (sigma > 0), sigma, np.nanmin(sigma[sigma > 0]) if (sigma > 0).any() else 1.0)

    def tab(k):
        return np.clip(np.rint((k * s - 1) / 2), 0, amax).astype(np.int64)

    def f(k):
        return float(np.mean(np.log2(2 * tab(k) + 1))) - target

    lo, hi = 1e-6, 1.0
    while f(hi) < 0 and hi < 1e9:
        hi *= 2
    for _ in range(100):
        mid = math.sqrt(lo * hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    t_lo, t_hi = tab(lo), tab(hi)
    return t_hi if abs(f(hi)) <= abs(f(lo)) else t_lo


def table_id(a, r):
    h = hashlib.sha1(json.dumps([None if a is None else [int(x) for x in a], None if r is None else [int(x) for x in r]]).encode())
    return h.hexdigest()[:10]


def make_profiles(args, cls, nz, sigma, amax, rmax):
    """[{name, kind, A, R, a_table, r_table}] in run order."""
    cls_arr = np.array(cls)
    prof = []
    for p in args.refs:
        A, R = qs.parse_profile(p)
        prof.append({"name": qs.profile_name(A, R), "kind": "reference", "A": A, "R": R, "a_table": None, "r_table": None})
    for spec in args.tables:
        name, vals = parse_table(spec)
        a = np.array([vals[c] for c in cls], dtype=np.int64)
        for r in args.table_rel:
            prof.append({"name": name if r == 0 else f"{name}_R{r}", "kind": "table", "A": int(a.max()), "R": int(r),
                         "a_table": a, "r_table": None})
    for A in args.noise_budgets:
        if A <= 0:
            continue
        if sigma is None or not np.isfinite(sigma).any():
            raise SystemExit("noise-proxy tables need band_stats.csv: run --stages diagnose first (or --noise-budgets 0)")
        a = noise_table(sigma, A, amax)
        prof.append({"name": f"NP{A}", "kind": "noise-proxy", "A": int(a.max()), "R": 0, "a_table": a, "r_table": None})
    if args.rz:
        v = [int(x) for x in args.rz.split("/")]
        r = np.array([dict(zip(CLASSES, v))[c] for c in cls], dtype=np.int64)
        prof.append({"name": "RZ", "kind": "rz", "A": 0, "R": int(r.max()), "a_table": None, "r_table": r})
        prof.append({"name": "RZ_A7", "kind": "rz", "A": 7, "R": int(r.max()), "a_table": None, "r_table": r})
    for p in prof:
        if p["A"] > amax or p["R"] > rmax:
            raise SystemExit(f"{p['name']}: limits do not fit D_A / D_R (max {amax} / {rmax})")
        if p["a_table"] is not None and int(p["a_table"].max()) == 0 and p["R"] == 0:
            raise SystemExit(f"{p['name']}: every A_z is 0 (that is lossless)")
        p["table_id"] = table_id(p["a_table"], p["r_table"]) if p["kind"] != "reference" else ""
    names = [p["name"] for p in prof]
    if len(set(names)) != len(names):
        raise SystemExit(f"duplicate profile names: {names}")
    return prof


# ----------------------------------------------------------------------------
# Per-run summaries (main process)
# ----------------------------------------------------------------------------

def read_bands(path):
    out = {}
    if not Path(path).exists():
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["region"], {})[int(r["band"])] = r
    return out


def class_metrics(bands, cls):
    """RMSE (sqrt of the mean square over the class's bands), RRMSE (same, of the per-band
    RRMSE) and max error per class, for the whole image and the 'sea' region."""
    out = {}
    for reg, suffix in (("all", ""), ("sea", "_sea")):
        bb = bands.get(reg)
        if not bb:
            continue
        for c in CLASSES:
            zs = [z for z in range(len(cls)) if cls[z] == c and z in bb]
            if not zs:
                continue
            out[f"rmse_{c}{suffix}"] = round(math.sqrt(np.mean([float(bb[z]["rmse"]) ** 2 for z in zs])), 6)
            rr = [float(bb[z]["rrmse_pct"]) for z in zs if bb[z]["rrmse_pct"] not in ("", None)]
            if rr:
                out[f"rrmse_pct_{c}{suffix}"] = round(math.sqrt(np.mean(np.square(rr))), 6)
            out[f"max_abs_err_{c}{suffix}"] = max(int(float(bb[z]["max_abs_err"])) for z in zs)
    return out


def read_bandbits(path):
    if not Path(path).exists():
        return None
    with open(path, newline="") as f:
        return {int(r["band"]): float(r["bits_per_sample"]) for r in csv.DictReader(f)}


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _shade(ax, wl, cls):
    """Light vertical spans for protected and weak bands."""
    x = np.asarray(wl, dtype=float)
    dz = np.median(np.diff(x)) if len(x) > 1 else 1.0
    for z, c in enumerate(cls):
        if c in CLASS_COLORS:
            ax.axvspan(x[z] - dz / 2, x[z] + dz / 2, color=CLASS_COLORS[c], alpha=0.18 if c == "protected" else 0.25, lw=0)


def _interp_abs(ref_pts, x):
    """Linear interpolation of a metric on the uniform-absolute curve at rate x."""
    pts = sorted((b, v) for b, v in ref_pts if v is not None and math.isfinite(v))
    if len(pts) < 2 or not pts[0][0] <= x <= pts[-1][0]:
        return float("nan")
    xs, ys = zip(*pts)
    return float(np.interp(x, xs, ys))


def _f(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def report(out, pdf=False, stage_a=None):
    S = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else None
    if S is None:
        print(f"No settings.json in {out}: nothing to report.")
        return
    plt = qs._style()
    rows = list(qs.read_csv(out / "results.csv", qs.KEY).values()) if (out / "results.csv").exists() else []
    stats = list(csv.DictReader(open(out / "band_stats.csv", newline=""))) if (out / "band_stats.csv").exists() else []
    bmap = list(csv.DictReader(open(out / "band_map.csv", newline=""))) if (out / "band_map.csv").exists() else []
    caps = S["captures"]
    cls = [r["class"] for r in bmap]
    nz = len(cls)
    wl = [float(r["wavelength_nm"]) if r["wavelength_nm"] else float(r["band"]) for r in bmap] if bmap else None
    xl = "wavelength (nm)" if bmap and bmap[0]["wavelength_nm"] else "band"
    profiles = S.get("profiles", [])
    pkind = {p["name"]: p["kind"] for p in profiles}
    figs = []
    capcol = {n: qs.CAPTURE_COLORS[i % len(qs.CAPTURE_COLORS)] for i, n in enumerate(caps)}

    def bits_of(n, prof):
        r = next((r for r in rows if r["image"] == n and r["profile"] == prof), None)
        return read_bandbits(out / "bandbits" / f"{qs.run_id(n, r['crop'], prof)}.csv") if r else None

    # 1. diagnostics
    if stats and bmap:
        fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.4), sharex=True, gridspec_kw={"hspace": 0.12})
        for n in caps:
            st = [r for r in stats if r["image"] == n]
            if not st:
                continue
            x = [wl[int(r["band"])] for r in st]
            axs[0].plot(x, [_f(r["mean_dn"]) for r in st], color=capcol[n], lw=1.2, label=qs.short(n))
            axs[1].plot(x, [_f(r["noise_proxy"]) for r in st], color=capcol[n], lw=1.2)
            bb = bits_of(n, "LL")
            if bb:
                axs[2].plot([wl[z] for z in sorted(bb)], [bb[z] for z in sorted(bb)], color=capcol[n], lw=1.2)
        axs[0].set_yscale("log")
        axs[0].set_ylabel("mean signal (DN)")
        reg = stats[0]["noise_region"]
        axs[1].set_ylabel(f"noise proxy (DN)\n{reg}, not calibration")
        axs[2].set_ylabel("lossless bits/sample\nper band")
        if not any(bits_of(n, "LL") for n in caps):
            axs[2].text(0.5, 0.5, "no lossless run yet", transform=axs[2].transAxes, ha="center", color=INK2)
        for ax in axs:
            _shade(ax, wl, cls)
            if xl.startswith("wave"):
                for w in O2_NM:
                    if wl[0] < w < wl[-1]:
                        ax.axvline(w, color=INK2, lw=0.7, ls=":", zorder=0)
        if xl.startswith("wave") and wl[0] < O2_NM[1] < wl[-1]:
            axs[0].text(O2_NM[1], 1.0, "O$_2$", transform=axs[0].get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color=INK2)
        axs[2].set_xlabel(xl)
        from matplotlib.patches import Patch
        h, l = axs[0].get_legend_handles_labels()
        h += [Patch(color=CLASS_COLORS["protected"], alpha=0.3), Patch(color=CLASS_COLORS["weak"], alpha=0.4)]
        l += ["protected bands", "weak bands"]
        fig.legend(h, l, loc="lower center", ncol=len(h), bbox_to_anchor=(0.5, -0.02))
        axs[0].set_title("Signal, noise proxy and lossless cost per band")
        qs._save(fig, out, "band_diagnostics", pdf)
        plt.close(fig)
        figs.append("band_diagnostics.png")

    # 2. tables
    tab_profiles = [p for p in profiles if p["kind"] in ("table", "noise-proxy") and p.get("R", 0) == 0]
    if bmap and tab_profiles:
        fig, ax = plt.subplots(figsize=(7.2, 2.8))
        _shade(ax, wl, cls)
        for p in tab_profiles:
            a = [int(r[f"A_{p['name']}"]) for r in bmap]
            fam = "NP" if p["kind"] == "noise-proxy" else ("W1" if p["name"].startswith("W1") else "W2")
            ax.step(wl, a, where="mid", lw=1.4, color=PROFILE_COLORS.get(fam, INK2),
                    ls={"NP3": "--", "NP7": "-."}.get(p["name"], "-"), label=p["name"])
        for A in (3, 7):
            ax.axhline(A, color=INK, lw=0.8, ls=":", zorder=0)
        ax.set_ylabel("absolute limit A_z (DN)")
        ax.set_xlabel(xl)
        ax.set_title("Error limit per band in each table (dotted: uniform A3, A7)")
        ax.margins(y=0.08)
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.0))
        qs._save(fig, out, "tables_B", pdf)
        plt.close(fig)
        figs.append("tables_B.png")

    # Stage A overlay (relative-only curve), same predictor only
    a_rows = []
    if stage_a:
        sa = Path(stage_a)
        try:
            sa_set = json.loads((sa / "settings.json").read_text())
            if sa_set["profile"] == S["profile"]:
                a_rows = [r for r in qs.read_csv(sa / "results.csv", qs.KEY).values() if int(r["A"]) == 0 and int(r["R"]) > 0]
                for r in a_rows:
                    r.update(class_metrics(read_bands(sa / "bands" / f"{qs.run_id(r['image'], r['crop'], r['profile'])}.csv"), cls))
            else:
                print(f"  Stage A results in {sa} used another predictor profile: not overlaid.")
        except (OSError, KeyError, SystemExit) as e:
            print(f"  Stage A results not read ({e})")

    # 3. rate vs fidelity
    metrics = [("rmse_protected", "protected-band RMSE (DN)"), ("rmse", "all-band RMSE (DN)"),
               ("rrmse_pct", "relative RMSE (%)"), ("sam_median_deg", "spectral angle,\nmedian (°)"),
               ("ratio_p95_pct", "band-ratio change,\n95th pct (%)")]
    metrics = [m for m in metrics if any(_f(r.get(m[0])) == _f(r.get(m[0])) for r in rows)]
    if rows and metrics:
        fig, axs = plt.subplots(len(metrics), len(caps), figsize=(2.4 * len(caps) + 0.6, 1.9 * len(metrics) + 0.6),
                                squeeze=False, gridspec_kw={"hspace": 0.35, "wspace": 0.35})
        handles = {}
        for j, n in enumerate(caps):
            rr = [r for r in rows if r["image"] == n]
            refs = sorted([r for r in rr if pkind.get(r["profile"]) == "reference" and int(r["R"]) == 0],
                          key=lambda r: _f(r["bps"]))
            ar = sorted([r for r in a_rows if r["image"] == n], key=lambda r: _f(r["bps"]))
            for i, (k, lab) in enumerate(metrics):
                ax = axs[i, j]
                if refs:
                    h, = ax.plot([_f(r["bps"]) for r in refs], [_f(r.get(k)) for r in refs], "-o", color=INK, ms=3.5, lw=1.3)
                    handles["uniform absolute (LL, A1-A15)"] = h
                if ar:
                    h, = ax.plot([_f(r["bps"]) for r in ar], [_f(r.get(k)) for r in ar], "-s", color=PROFILE_COLORS["R"], ms=3, lw=1.0)
                    handles["uniform relative (Stage A)"] = h
                for r in rr:
                    kind = pkind.get(r["profile"])
                    if kind in (None, "reference"):
                        continue
                    nm = r["profile"]
                    fam = "NP" if kind == "noise-proxy" else ("RZ" if kind == "rz" else ("W1" if nm.startswith("W1") else "W2"))
                    mk = {"": "o", "_R32": "^", "_R128": "v"}.get(nm[len(nm.split("_")[0]):], "D") if kind == "table" else ("X" if kind == "noise-proxy" else "P")
                    h = ax.scatter([_f(r["bps"])], [_f(r.get(k))], marker=mk, s=34, color=PROFILE_COLORS[fam], edgecolor="white", lw=0.5, zorder=3)
                    handles[nm] = h
                if i == 0:
                    ax.set_title(qs.short(n))
                if j == 0:
                    ax.set_ylabel(lab)
                if i == len(metrics) - 1:
                    ax.set_xlabel("bits/sample")
                ax.margins(0.06)
        y0 = axs[-1, 0].get_position().y0 - 0.55 / fig.get_size_inches()[1]
        fig.legend(list(handles.values()), list(handles.keys()), loc="upper center", ncol=min(5, len(handles)),
                   bbox_to_anchor=(0.5, y0))
        qs._save(fig, out, "rate_fidelity_B", pdf)
        plt.close(fig)
        figs.append("rate_fidelity_B.png")

    # 4. per-band error, A3-rate and A7-rate families
    fams = [("A3", ["A3", "W1", "W1_R128", "NP3"]), ("A7", ["A7", "W2", "W2_R128", "NP7"])]
    if rows and bmap:
        fig, axs = plt.subplots(len(caps), 2, figsize=(7.2, 2.0 * len(caps) + 0.6), sharex=True, squeeze=False,
                                gridspec_kw={"hspace": 0.3, "wspace": 0.25})
        for i, n in enumerate(caps):
            for j, (anchor, plist) in enumerate(fams):
                ax = axs[i, j]
                _shade(ax, wl, cls)
                for p in plist:
                    r = next((r for r in rows if r["image"] == n and r["profile"] == p), None)
                    if not r:
                        continue
                    bb = read_bands(out / "bands" / f"{qs.run_id(n, r['crop'], p)}.csv").get("all", {})
                    fam = "A" if p.startswith("A") else ("NP" if p.startswith("NP") else ("W1" if p.startswith("W1") else "W2"))
                    ax.plot([wl[z] for z in sorted(bb)], [float(bb[z]["rmse"]) for z in sorted(bb)], lw=1.1,
                            color=PROFILE_COLORS[fam], ls="--" if "_R" in p else "-", label=p)
                if i == 0:
                    ax.set_title(f"around the {anchor} rate")
                if i == len(caps) - 1:
                    ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.32), handlelength=1.6, columnspacing=1.0)
                if j == 0:
                    ax.set_ylabel(f"{qs.short(n)}\nRMSE per band (DN)")
                if i == len(caps) - 1:
                    ax.set_xlabel(xl)
        qs._save(fig, out, "per_band_B", pdf)
        plt.close(fig)
        figs.append("per_band_B.png")

    # 5. bits per band and the log2 rule per band
    if rows and bmap and any(bits_of(n, "LL") for n in caps):
        fig, axs = plt.subplots(len(caps), 2, figsize=(7.2, 2.0 * len(caps) + 0.6), squeeze=False,
                                gridspec_kw={"hspace": 0.3, "wspace": 0.3, "width_ratios": [1.7, 1]})
        prof_a = {p["name"]: p for p in profiles}
        for i, n in enumerate(caps):
            ll = bits_of(n, "LL")
            if not ll:
                continue
            ax = axs[i, 0]
            _shade(ax, wl, cls)
            for p, c, ls in (("LL", INK, "-"), ("A3", INK2, "-"), ("W1", PROFILE_COLORS["W1"], "-"), ("NP3", PROFILE_COLORS["NP"], "--")):
                bb = bits_of(n, p)
                if bb:
                    ax.plot([wl[z] for z in sorted(bb)], [bb[z] for z in sorted(bb)], color=c, ls=ls, lw=1.1, label=p)
            ax.set_ylabel(f"{qs.short(n)}\nbits/sample per band")
            if i == 0:
                ax.set_title("Where the bits go")
            if i == len(caps) - 1:
                ax.legend(loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.32))
            if i == len(caps) - 1:
                ax.set_xlabel(xl)
            ax2 = axs[i, 1]
            lim = 0
            for p in prof_a.values():
                if p["kind"] not in ("table", "noise-proxy") or p["R"] != 0:
                    continue
                bb = bits_of(n, p["name"])
                if not bb:
                    continue
                a = np.array([int(r[f"A_{p['name']}"]) for r in bmap])
                pred = np.log2(2 * a + 1)
                meas = np.array([ll[z] - bb[z] for z in range(nz)])
                fam = "NP" if p["kind"] == "noise-proxy" else ("W1" if p["name"].startswith("W1") else "W2")
                ax2.scatter(pred, meas, s=8, color=PROFILE_COLORS[fam], alpha=0.7, lw=0, label=p["name"])
                lim = max(lim, pred.max(), meas.max())
            for A in (1, 3, 7, 15):
                bb = bits_of(n, f"A{A}")
                if bb:
                    meas = np.array([ll[z] - bb[z] for z in range(nz)])
                    ax2.scatter(np.full(nz, math.log2(2 * A + 1)), meas, s=6, color=INK, alpha=0.4, lw=0,
                                label="uniform A" if A == 1 else None)
                    lim = max(lim, math.log2(2 * A + 1), meas.max())
            ax2.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls=":")
            ax2.set_ylabel("measured saving\n(bits/sample)")
            if i == 0:
                ax2.set_title("Per band: saving vs log2(2A_z+1)")
            if i == len(caps) - 1:
                ax2.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.32), fontsize=6, markerscale=1.5)
            if i == len(caps) - 1:
                ax2.set_xlabel("predicted log2(2A_z + 1)")
        qs._save(fig, out, "band_bits_B", pdf)
        plt.close(fig)
        figs.append("band_bits_B.png")

    write_summary(out, S, rows, bmap, stats, figs)


def write_summary(out, S, rows, bmap, stats, figs):
    md = qs.md
    cls = [r["class"] for r in bmap]
    L = ["# Quantization study, Stage B: error limits by wavelength", ""]
    P = S["profile"]
    L.append(f"Predictor: P={P['P']}, {P['local_sum'].lower().replace('_', ' ')}, {P['mode'].lower()}, Ω={P['omega']}, "
             f"register {P['register']}, ν={P['vmin']}..{P['vmax']}, t_inc={P['tinc']}, Θ={P['theta']}, φ={P['phi']}, "
             f"ψ={P['psi_lossy']} (0 lossless), D={P['D']}, D_A={P['D_A']}, D_R={P['D_R']}. Rates include header (band "
             "tables included), payload and word padding. Decoded value = clipped bin centre s′.")
    L.append("")
    if bmap:
        L += ["## 1. Band map", ""]
        for c in CLASSES:
            zs = [r for r in bmap if r["class"] == c]
            if not zs:
                L.append(f"- **{c}**: none")
                continue
            w = ", ".join(f"{r['band']} ({float(r['wavelength_nm']):.1f} nm)" if r["wavelength_nm"] else r["band"] for r in zs) \
                if len(zs) <= 12 else f"{len(zs)} bands"
            evs = sorted({r["evidence"] for r in zs if r["evidence"]})
            L.append(f"- **{c}**: {w}" + (f". Evidence: {'; '.join(evs)}" if evs else ""))
        L.append("")
        L.append("| profile | kind | A_z protected / ordinary / weak | uniform R* | r_z | table id |")
        L.append("|---|---|---|---|---|---|")
        for p in S.get("profiles", []):
            if p["kind"] == "reference":
                continue
            col = f"A_{p['name']}"
            if col in bmap[0]:
                a = [int(r[col]) for r in bmap]
                per = " / ".join(f"{min(v)}" + (f"–{max(v)}" if max(v) != min(v) else "") if (v := [a[z] for z in range(len(a)) if cls[z] == c]) else "–"
                                 for c in CLASSES)
            else:
                per = "–"
            rcol = f"R_{p['name']}"
            rz = " / ".join(sorted({r[rcol] for r in bmap})) if rcol in bmap[0] else "–"
            L.append(f"| {p['name']} | {p['kind']} | {per} | {p['R'] if p.get('a_table') is not None or p['kind'] == 'table' else '–'} | {rz} | {p['table_id']} |")
        L.append("")
        L.append("Noise-proxy (NP) tables set A_z in proportion to the noise proxy of each band and scale it so the Stage A "
                 "rule (rate = lossless − mean log2(2A_z+1)) predicts the rate of uniform A3 / A7. The noise proxy comes "
                 "from neighbour differences in the data, not from a sensor calibration.")
        L.append("")
    caps = S["captures"]
    pk = {p["name"]: p["kind"] for p in S.get("profiles", [])}
    if rows:
        L += ["## 2. Results per capture", ""]
        cols = [("bps", "bits/sample", 4), ("rmse", "RMSE", 3), ("rmse_protected", "RMSE prot.", 3),
                ("rmse_ordinary", "RMSE ord.", 3), ("rmse_weak", "RMSE weak", 3), ("rrmse_pct_protected_sea", "RRMSE prot. sea (%)", 4),
                ("sam_median_deg", "SAM med. (°)", 4), ("ratio_p95_pct", "ratio p95 (%)", 4), ("max_abs_err", "max |e|", 0),
                ("bound_violations", "bound viol.", 0)]
        cols = [c for c in cols if any(r.get(c[0]) not in (None, "") for r in rows)]
        for n in caps:
            rr = [r for r in rows if r["image"] == n]
            if not rr:
                continue
            a3 = next((r for r in rr if r["profile"] == "A3"), None)
            L += [f"### {n}", ""]
            L.append("| profile | " + " | ".join(md(c[1]) for c in cols) + " | vs A3 rate |")
            L.append("|---|" + "---|" * (len(cols) + 1))
            for r in sorted(rr, key=lambda r: -_f(r["bps"])):
                cells = []
                for k, _, nd in cols:
                    v = _f(r.get(k))
                    cells.append("" if v != v else (f"{int(v)}" if nd == 0 else f"{v:.{nd}f}"))
                d = f"{100 * (_f(r['bps']) / _f(a3['bps']) - 1):+.1f} %" if a3 else ""
                L.append(f"| {r['profile']} | " + " | ".join(cells) + f" | {d} |")
            L.append("")
        L += ["## 3. Each table against uniform absolute limits at the same rate", "",
              "Uniform-absolute values interpolated (linearly in bits/sample) between the A1–A15 runs at the table's measured "
              "rate. Ratio < 1 = the table is better there.", ""]
        L.append("| capture | profile | bits/sample | RMSE prot. | RMSE all | RRMSE | SAM median | ratio p95 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for n in caps:
            rr = [r for r in rows if r["image"] == n]
            refs = [r for r in rr if pk.get(r["profile"]) == "reference" and int(r["R"]) == 0 and int(r["A"]) > 0]
            for r in rr:
                if pk.get(r["profile"]) in (None, "reference"):
                    continue
                x = _f(r["bps"])
                cells = []
                for k in ("rmse_protected", "rmse", "rrmse_pct", "sam_median_deg", "ratio_p95_pct"):
                    ref = _interp_abs([(_f(q["bps"]), _f(q.get(k))) for q in refs], x)
                    v = _f(r.get(k))
                    cells.append("" if not (ref == ref and v == v and ref > 0) else f"{v / ref:.2f}×")
                L.append(f"| {qs.short(n)} | {r['profile']} | {x:.4f} | " + " | ".join(cells) + " |")
        L.append("")
        L += ["## 4. Where the bits go (lossless)", ""]
        L.append("| capture | " + " | ".join(f"{c} bands: bits/sample (share)" for c in CLASSES) + " |")
        L.append("|---|---|---|---|")
        for n in caps:
            r = next((r for r in rows if r["image"] == n and r["profile"] == "LL"), None)
            if not r:
                continue
            bb = read_bandbits(out / "bandbits" / f"{qs.run_id(n, r['crop'], 'LL')}.csv")
            if not bb:
                continue
            tot = sum(bb.values())
            cells = []
            for c in CLASSES:
                zs = [z for z in bb if z < len(cls) and cls[z] == c]
                cells.append(f"{np.mean([bb[z] for z in zs]):.3f} ({100 * sum(bb[z] for z in zs) / tot:.0f} %)" if zs else "–")
            L.append(f"| {qs.short(n)} | " + " | ".join(cells) + " |")
        L.append("")
        L += ["## 5. Checks", ""]
        bad = [r for r in rows if int(r["bound_violations"]) != 0]
        L.append(f"- Bound |decoded − original| ≤ m: {'held for every sample of every run' if not bad else f'{len(bad)} run(s) break it'}.")
        modes = sorted({(r["profile"], r["header_mode"]) for r in rows})
        L.append("- Header modes: " + ", ".join(f"{p} {m}" for p, m in modes) + ".")
        if (out / "verify.json").exists():
            v = json.loads((out / "verify.json").read_text())
            L.append(f"- Fast engine vs the unmodified model (16 × 16 crops, all bands): "
                     f"{sum(x['identical'] for x in v)}/{len(v)} identical ({', '.join(sorted({x['profile'] for x in v}))}).")
        else:
            L.append("- Fast engine not checked against the model in this folder (run with --verify).")
        L.append("")
        L.append("Decision rule (plan): keep a wavelength table only if it saves rate at equal or better protected-band "
                 "fidelity than uniform limits, in every development scene; otherwise keep the simpler uniform profile.")
        L.append("")
    if figs:
        L += ["## Figures", ""] + [f"- `{f}`" for f in figs]
    (out / "band_summary.md").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="folder that contains ccsds123_i2_hlm (your repository root: .)")
    ap.add_argument("--images", nargs="+", help="files or folders (.nc or raw)")
    ap.add_argument("--out", default="quant_b_results")
    ap.add_argument("--stages", nargs="+", choices=["diagnose", "run", "report"], default=["diagnose", "run", "report"])
    ap.add_argument("--captures", nargs="+", default=["lisbon", "bangladesh", "santarem"],
                    help="development captures, by name or name prefix (default: lisbon bangladesh santarem)")
    # band map
    ap.add_argument("--protect-nm", type=float, nargs="*", default=[490.0, 560.0],
                    help="wavelengths the science product needs (default 490 560: a blue/green water ratio)")
    ap.add_argument("--protect-neighbors", type=int, default=1, help="neighbours on each side also protected (default 1)")
    ap.add_argument("--protect-bands", type=int, nargs="*", help="protected band indices (instead of --protect-nm)")
    ap.add_argument("--weak-edge", type=int, default=0,
                    help="mark the N shortest and N longest wavelength bands weak (3 = the channels Justo et al. 2023 "
                         "leave out as noisy; default 0)")
    ap.add_argument("--weak-nm", nargs="*", help="weak wavelength ranges LO:HI in nm, e.g. 387:400 795:803")
    ap.add_argument("--weak-evidence", help="why those bands are weak (calibration, repeat captures, a quality flag ...)")
    ap.add_argument("--weak-rule", help="snr:F = bands whose whole-image SNR proxy is below F x the median band (proxy evidence)")
    ap.add_argument("--sat-dn", type=int, help="saturation level in DN (default: detected per capture as a plateau at the maximum)")
    # profiles
    ap.add_argument("--refs", nargs="+", default=REFS, help="uniform reference profiles (default LL A1 A3 A7 A15)")
    ap.add_argument("--tables", nargs="+", default=["W1=1/3/7", "W2=3/7/15"],
                    help="A_z by class, NAME=protected/ordinary/weak (default W1=1/3/7 W2=3/7/15)")
    ap.add_argument("--table-rel", type=int, nargs="+", default=[0, 32, 128],
                    help="uniform R* combined with each table; 0 = none (default 0 32 128)")
    ap.add_argument("--noise-budgets", type=int, nargs="+", default=[3, 7],
                    help="noise-proxy tables at the predicted rate of uniform A (default 3 7; 0 = none)")
    ap.add_argument("--rz", help="optional relative limits by class, e.g. 16/32/64 (adds RZ and RZ_A7)")
    ap.add_argument("--ratio-nm", type=float, nargs=2, help="band ratio numerator / denominator (default: first two --protect-nm)")
    # regions, as Stage A
    ap.add_argument("--windows", help="windows.json from make_regions.py")
    ap.add_argument("--window-size", type=int, default=256)
    ap.add_argument("--masks", help="masks folder from make_regions.py (the 'sea' mask is used for the noise proxy and the ratio)")
    ap.add_argument("--noise-mask", default="sea", help="mask label for the noise proxy (default sea; whole image if missing)")
    ap.add_argument("--sam-bands", help="Z0:Z1 of the coded bands used for the spectral angle (default all)")
    ap.add_argument("--vis-range", type=float, nargs=2, default=[400, 800])
    ap.add_argument("--display-bands", type=int, nargs="+")
    ap.add_argument("--stage-a", help="Stage A output folder: overlays its relative-only curve (same predictor only)")
    ap.add_argument("--save-recon", choices=["none", "tables", "all"], default="none",
                    help="keep decoded cubes and compressed files (default none)")
    ap.add_argument("--refresh", action="store_true", help="new band map or tables: redo every run (old CSVs kept as .bak)")
    ap.add_argument("--crop")
    ap.add_argument("--center-crop")
    # predictor: the Stage A run's
    ap.add_argument("--theta", type=int, default=3)
    ap.add_argument("--phi", type=int, default=4)
    ap.add_argument("--psi", type=int)
    ap.add_argument("--vmin", type=int, default=-1)
    ap.add_argument("--vmax", type=int, default=3)
    ap.add_argument("--tinc", type=int, default=2**11, help="default 2048, as the Stage A run")
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--local-sum", default="wide-neighbor", choices=list(qs.LS_ALIASES))
    ap.add_argument("--mode", default="full", choices=["full", "reduced"])
    ap.add_argument("--omega", type=int, default=19)
    ap.add_argument("--register", type=int, default=64)
    ap.add_argument("--dynamic-range", type=int, default=16)
    ap.add_argument("--D-A", dest="D_A", type=int, default=5)
    ap.add_argument("--D-R", dest="D_R", type=int, default=9)
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true", help="first check every table kind against the unmodified model")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        report(out, args.pdf, args.stage_a)
        print(f"Plots and summary: {out}")
        return
    if not args.model_dir or not args.images:
        ap.error("--model-dir and --images are required (unless --plot-only)")
    q2 = 2**args.theta
    args.psi_lossy = (q2 - 1) if args.psi is None else args.psi
    args.local_sum = qs.LS_ALIASES[args.local_sum]
    args.mode = args.mode.upper()
    args.D = args.dynamic_range
    args.bands = None
    amax, rmax = 2**args.D_A - 1, 2**args.D_R - 1
    ps.NC_OPTS.update(var=args.nc_var, axes=args.nc_axes)
    if not args.dry_run and ("run" in args.stages or "diagnose" in args.stages):
        import fast_engine
        if getattr(fast_engine, "VERSION", 1) < 5:
            sys.exit(f"{fast_engine.__file__} is an older version. Replace it with the fast_engine.py that came with this "
                     "script (version 5: bits per band).")

    # images, regions (as Stage A)
    paths = ps.collect_images(args.images)
    extra_w = json.loads(Path(args.windows).read_text()) if args.windows else {}
    imgs = {}
    for path in paths:
        name, _, nz, ny, nx = ps.parse_image_name(path)
        if not qs.match_prefix(name, args.captures):
            continue
        c = ps.resolve_crop(args, ny, nx, nz)
        Y, X, Z = c[1] - c[0], c[3] - c[2], c[5] - c[4]
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl[c[4]:c[5]]] if wl is not None and len(wl) == nz else None
        win = {"C0": qs.window_box(Y, X, args.window_size)}
        for key, ws in extra_w.items():
            if qs.match_prefix(name, [key]):
                for wn, spec in ws.items():
                    if wn != "C0":
                        win[wn] = qs.window_box(Y, X, args.window_size, spec[0], spec[1],
                                                *((spec[2], spec[3]) if len(spec) >= 4 else (None, None)))
        masks = {}
        if args.masks:
            for mp in sorted(Path(args.masks).glob("*__*.npy")):
                cap, label = mp.stem.split("__", 1)
                if qs.match_prefix(name, [cap]):
                    masks[label] = str(mp.resolve())
        sam_b = list(range(*ps.parse_slice(args.sam_bands, Z, "SAM band"))) if args.sam_bands else list(range(Z))
        vis_b = None
        if wl is not None:
            vis_b = [i for i, v in enumerate(wl) if args.vis_range[0] <= v <= args.vis_range[1]]
            vis_b = vis_b if 2 <= len(vis_b) < Z else None
        if args.display_bands:
            db = [b for b in args.display_bands if 0 <= b < Z] or [Z // 2]
        elif wl is not None:
            db = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (445, 555, 670)]
        else:
            db = [Z // 4, Z // 2, 3 * Z // 4]
        imgs[name] = {"path": str(Path(path).resolve()), "c": c, "crop": ps.crop_label(c, ny, nx, nz), "ny": Y, "nx": X,
                      "nz": Z, "wavelengths": wl, "windows": win, "masks": masks, "sam_bands": sam_b, "vis_bands": vis_b,
                      "display_bands": db}
    caps = sorted(imgs)
    miss = [p for p in args.captures if not any(qs.match_prefix(n, [p]) for n in caps)]
    if miss or not caps:
        sys.exit(f"--captures: no image matches {', '.join(miss) or args.captures}")
    nzs = {imgs[n]["nz"] for n in caps}
    if len(nzs) != 1:
        sys.exit(f"the development captures have different band counts {sorted(nzs)}: one band map cannot fit them all")
    nz = nzs.pop()
    wl = imgs[caps[0]]["wavelengths"]
    if wl is not None and any(imgs[n]["wavelengths"] is None or np.max(np.abs(np.asarray(imgs[n]["wavelengths"]) - wl)) > 1.0 for n in caps):
        print("  NOTE: band wavelengths differ by more than 1 nm between captures; the map uses the first capture's.")
    profile = {k: getattr(args, k) for k in qs.PROFILE}

    workers = args.workers or os.cpu_count() or 1
    try:
        import psutil
        per = max(imgs[n]["ny"] * imgs[n]["nx"] * imgs[n]["nz"] for n in caps) * 2 * 2 * 2 / 2**20 + 700
        workers = min(workers, max(1, int(0.8 * psutil.virtual_memory().available / 2**20 // per)))
    except ImportError:
        pass
    if os.name == "nt":
        workers = min(workers, 61)
    workers = max(1, workers)

    print(f"Predictor: P={args.P}, {ps.SHORT[args.local_sum]}, {args.mode.lower()}, Ω={args.omega}, register {args.register}, "
          f"D={args.D}, Θ={args.theta}, φ={args.phi}, ψ={args.psi_lossy} (0 lossless), ν={args.vmin}..{args.vmax}, "
          f"t_inc={args.tinc}, D_A={args.D_A}, D_R={args.D_R}")
    for n in caps:
        im = imgs[n]
        print(f"  {n}: {im['crop']} ({im['ny']} x {im['nx']} x {im['nz']}); windows {', '.join(im['windows'])}"
              + (f"; masks {', '.join(im['masks'])}" if im["masks"] else "; no masks (noise proxy and ratio over the whole image)"))

    def noise_mask_of(n):
        return imgs[n]["masks"].get(args.noise_mask)

    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker,
                             initargs=(args.model_dir, dict(ps.NC_OPTS))) as pool:
        # ---------------- diagnose ----------------
        spath = out / "band_stats.csv"
        if "diagnose" in args.stages and not args.dry_run:
            have = {r["image"] for r in csv.DictReader(open(spath, newline=""))} if spath.exists() else set()
            todo = [n for n in caps if n not in have]
            if todo:
                print(f"\nDiagnose: band statistics of {len(todo)} capture(s)")
                jobs = [{"path": imgs[n]["path"], "crop_t": imgs[n]["c"], "image": n, "D": args.D, "sat_dn": args.sat_dn,
                         "wavelengths": imgs[n]["wavelengths"], "noise_mask": noise_mask_of(n),
                         "noise_region_name": f"'{args.noise_mask}' mask" if noise_mask_of(n) else "whole image"} for n in todo]
                for res in pool.map(band_stats, jobs):
                    for r in res:
                        qs.append_csv(spath, STAT_FIELDS, r)
                    print(f"  {qs.short(res[0]['image']):<10} noise proxy over {res[0]['noise_region']}: median "
                          f"{np.nanmedian([_f(r['noise_proxy']) for r in res]):.1f} DN, SNR proxy median "
                          f"{np.nanmedian([_f(r['snr_proxy']) for r in res]):.0f}")
            else:
                print("\nDiagnose: band statistics cached")
        stats = list(csv.DictReader(open(spath, newline=""))) if spath.exists() else []
        sigma = median_over_images(stats, "noise_proxy", caps, nz) if stats else None
        snr = median_over_images(stats, "snr_all", caps, nz) if stats else None

        # ---------------- band map and tables ----------------
        cls, ev = build_band_map(wl, nz, args, snr)
        profiles = make_profiles(args, cls, nz, sigma if args.noise_budgets and any(a > 0 for a in args.noise_budgets) else None, amax, rmax)
        map_rows = []
        for z in range(nz):
            r = {"band": z, "wavelength_nm": "" if wl is None else round(wl[z], 3), "class": cls[z], "evidence": ev[z],
                 "noise_proxy_median": "" if sigma is None or not np.isfinite(sigma[z]) else round(float(sigma[z]), 4)}
            for p in profiles:
                if p["a_table"] is not None:
                    r[f"A_{p['name']}"] = int(p["a_table"][z])
                if p["r_table"] is not None:
                    r[f"R_{p['name']}"] = int(p["r_table"][z])
            map_rows.append(r)
        map_fields = list(map_rows[0])
        map_id = hashlib.sha1(json.dumps([[str(r[k]) for k in map_fields if k != "evidence"] for r in map_rows]).encode()).hexdigest()[:12]
        counts = {c: cls.count(c) for c in CLASSES}
        print(f"\nBand map: {counts['protected']} protected, {counts['ordinary']} ordinary, {counts['weak']} weak (map id {map_id})")
        if counts["protected"]:
            print("  protected: " + ", ".join(f"{z}" + (f" ({wl[z]:.1f} nm)" if wl else "") for z in range(nz) if cls[z] == "protected"))
        if counts["weak"]:
            print("  weak: " + ", ".join(f"{z}" for z in range(nz) if cls[z] == "weak"))
        print("Profiles: " + " ".join(p["name"] for p in profiles))
        for p in profiles:
            if p["kind"] == "noise-proxy":
                a = p["a_table"]
                print(f"  {p['name']}: A_z {a.min()}..{a.max()}, predicted saving {np.mean(np.log2(2 * a + 1)):.3f} bits/sample "
                      f"(uniform A{p['name'][2:]}: {math.log2(2 * int(p['name'][2:]) + 1):.3f})")
        if "run" not in args.stages:
            if args.dry_run or "report" not in args.stages:
                return

        # ratio
        ratio = None
        rnm = args.ratio_nm or (args.protect_nm[:2] if args.protect_nm and len(args.protect_nm) >= 2 else None)
        if rnm and wl is not None:
            ratio = {"num": int(np.argmin(np.abs(np.asarray(wl) - rnm[0]))), "den": int(np.argmin(np.abs(np.asarray(wl) - rnm[1])))}

        # settings guard
        sp = out / "settings.json"
        old = json.loads(sp.read_text()) if sp.exists() else None
        metric_cfg = {n: {k: imgs[n][k] for k in ("windows", "masks", "sam_bands", "vis_bands", "display_bands")} for n in caps}
        if old and old["profile"] != profile:
            diff = ", ".join(f"{k}: {old['profile'].get(k)} -> {v}" for k, v in profile.items() if old["profile"].get(k) != v)
            raise SystemExit(f"{out} holds results for another predictor profile ({diff}). Use another --out.")
        if old and not args.refresh and "run" in args.stages:
            if old.get("map_id") != map_id:
                raise SystemExit(f"The band map or tables differ from those of the results in {out} (map id {old.get('map_id')} -> "
                                 f"{map_id}). Rerun with --refresh to redo every run, or use another --out.")
            changed = [n for n in caps if n in old.get("metrics", {}) and old["metrics"][n] != json.loads(json.dumps(metric_cfg[n]))]
            if changed:
                raise SystemExit(f"Windows, masks or band choices changed for {', '.join(qs.short(n) for n in changed)}: "
                                 "rerun with --refresh or use another --out.")
        if args.dry_run:
            nruns = len(caps) * len(profiles)
            print(f"\nRuns: {nruns} ({len(caps)} captures x {len(profiles)} profiles); roughly "
                  f"{nruns * (imgs[caps[0]]['ny'] * imgs[caps[0]]['nx'] * nz) * (1 / qs.THROUGHPUT + 1 / qs.METRIC_RATE) / 60 / workers:.1f} min "
                  f"on {workers} workers")
            return
        if args.refresh and "run" in args.stages:
            for f in ("results.csv", "regions.csv"):
                if (out / f).exists():
                    (out / f).replace(out / (f + ".bak"))
            print("  --refresh: old results kept as *.csv.bak")
        if "run" in args.stages:
            with open(out / "band_map.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=map_fields)
                w.writeheader()
                w.writerows(map_rows)
            sp.write_text(json.dumps({"profile": profile, "map_id": map_id, "captures": caps, "metrics": metric_cfg,
                                      "ratio": ratio, "ratio_nm": rnm, "noise_mask": args.noise_mask,
                                      "profiles": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
                                                   for p in profiles]}, indent=1))
            for sub in ("bands", "detail", "windows", "recon", "streams", "bandbits"):
                (out / sub).mkdir(exist_ok=True)

        def job(n, p, stage="B"):
            im = imgs[n]
            save = args.save_recon == "all" or (args.save_recon == "tables" and p["kind"] != "reference")
            rg = dict(ratio, region="sea") if ratio and "sea" in im["masks"] else ratio
            return {"path": im["path"], "image": n, "crop": im["crop"], "crop_t": im["c"], "A": int(p["A"]), "R": int(p["R"]),
                    "profile": p["name"], "rid": qs.run_id(n, im["crop"], p["name"]), "stage": stage, "save_recon": save,
                    "out": str(out), "wavelengths": im["wavelengths"], "windows": im["windows"], "masks": im["masks"],
                    "sam_bands": im["sam_bands"], "vis_bands": im["vis_bands"], "display_bands": im["display_bands"],
                    "psnr_bits": args.psnr_bits, "a_table": None if p["a_table"] is None else p["a_table"].tolist(),
                    "r_table": None if p["r_table"] is None else p["r_table"].tolist(), "ratio": rg, **profile}

        if "run" in args.stages:
            # verify: one profile of each kind, on a 16 x 16 crop with every band
            if args.verify:
                vprof, seen = [], set()
                for p in profiles:
                    key = (p["kind"], p["a_table"] is not None, p["r_table"] is not None, p["R"] > 0, p["A"] > 0)
                    if key not in seen:
                        seen.add(key)
                        vprof.append(p)
                vj = []
                for n in caps[:2]:
                    im = imgs[n]
                    h, w_ = min(16, im["ny"]), min(16, im["nx"])
                    y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w_) // 2
                    for p in vprof:
                        vj.append({**job(n, p, "verify"), "crop_t": (y0, y0 + h, x0, x0 + w_, im["c"][4], im["c"][5])})
                print(f"\nVerifying the fast engine against the unmodified model: {len(vj)} runs on 16x16 crops, all bands "
                      f"({', '.join(p['name'] for p in vprof)}) ...")
                res = list(pool.map(qs.verify_job, vj))
                (out / "verify.json").write_text(json.dumps(res, indent=1))
                bad = [r for r in res if not r["identical"]]
                for r in bad:
                    print(f"  MISMATCH: {qs.short(r['image'])} {r['profile']}: {r['detail']}")
                if bad:
                    sys.exit("Verification failed - not running the study.")
                print("  all identical to the reference model.")

            rows = qs.read_csv(out / "results.csv", qs.KEY)
            jobs = [job(n, p) for n in caps for p in profiles]
            missing = [j for j in jobs if qs.key_of(j) not in rows]
            missing.sort(key=lambda j: (j["image"], j["A"], j["R"]))
            print(f"\nRuns: {len(missing)} to do ({len(jobs) - len(missing)} cached) on {workers} workers")
            t0 = time.time()
            pending = {pool.submit(qs.run_job, j): j for j in missing}
            done_n = 0
            while pending:
                fin, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in fin:
                    jb = pending.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"  FAILED {qs.short(jb['image'])} {jb['profile']}: {exc}")
                        pool.shutdown(wait=False, cancel_futures=True)
                        sys.exit("Stopped. Fix the problem and rerun the same command to resume.")
                    row, ex = res["row"], res["extra"]
                    ny, nx = int(row["ny"]), int(row["nx"])
                    bb = ex.get("band_bits")
                    if bb:
                        with open(out / "bandbits" / f"{jb['rid']}.csv", "w", newline="") as f:
                            w = csv.writer(f)
                            w.writerow(["band", "wavelength_nm", "class", "bits", "bits_per_sample"])
                            for z, b in enumerate(bb):
                                w.writerow([z, "" if wl is None else round(wl[z], 3), cls[z], b, round(b / (ny * nx), 6)])
                        for c in CLASSES:
                            zs = [z for z in range(nz) if cls[z] == c]
                            row[f"bits_{c}"] = round(sum(bb[z] for z in zs) / (len(zs) * ny * nx), 6) if zs else ""
                        row["tail_bits"] = ex.get("tail_bits", "")
                    row.update(class_metrics(read_bands(out / "bands" / f"{jb['rid']}.csv"), cls))
                    for k in ("ratio_n", "ratio_bias_pct", "ratio_rms_pct", "ratio_p95_pct", "ratio_max_pct"):
                        if k in ex:
                            row[k] = round(ex[k], 6) if isinstance(ex[k], float) else ex[k]
                    p = next(p for p in profiles if p["name"] == jb["profile"])
                    row["kind"], row["table_id"] = p["kind"], p["table_id"]
                    rows[qs.key_of(row)] = row
                    qs.append_csv(out / "results.csv", FIELDS, row)
                    for rr in res["regions"]:
                        qs.append_csv(out / "regions.csv", qs.REGION_FIELDS, rr)
                    done_n += 1
                    prot = row.get("rmse_protected", "")
                    print(f"  [{done_n}/{len(missing)}, {(time.time() - t0) / 60:.1f} min] {qs.short(jb['image']):<10} {row['profile']:<9} "
                          f"{float(row['bps']):.4f} bps  RMSE {float(row['rmse']):.3f}"
                          + (f"  prot. {float(prot):.3f}" if prot != "" else "")
                          + (f"  ratio p95 {float(row['ratio_p95_pct']):.4f} %" if row.get("ratio_p95_pct", "") != "" else "")
                          + f"  max|e| {row['max_abs_err']}" + ("" if int(row["bound_violations"]) == 0 else "  BOUND VIOLATED"))
    if "report" in args.stages:
        report(out, args.pdf, args.stage_a)
        print(f"\nResults: {out / 'results.csv'}\nPlots and summary: {out}")


if __name__ == "__main__":
    main()
