#!/usr/bin/env python3
"""
Stage A of the HYPSO quantization study plan (revision 2): uniform error limits.
Recreates the logic of CCSDS Green Book 120.2-G-2 Figures 4-24 to 4-29 on full
HYPSO-1 cubes: absolute, relative and absolute+relative limits compared on the same
pixels, by rate and by fidelity.

Stages (--stages, default: pilot grid match)
---------------------------------------------
pilot      The first eight runs: LL, A3, R32 and A3_R32 on the pilot captures (default
           Lisbon and Bangladesh). Then four checks, and the study stops if one fails:
             1. the header carries the expected fidelity mode (four different modes);
             2. LL and A3 reproduce the earlier full-image results of this predictor
                exactly (same total bits as the segmentation / zeta studies);
             3. no sample breaks its bound: |decoded - original| <= m everywhere;
             4. what the relative limit actually does: the share of samples with m = 0,
                and in A3_R32 which limit binds. From the lossless run's predicted values
                the script also works out m for every R* in the grid before it is run.
grid       All profiles on the development captures (default Lisbon, Bangladesh, Santarem):
             LL; absolute A* = 1 3 7 15; relative R* = 16 32 64 128 256;
             absolute+relative A* = 3 7 15 x R* = 32 128.      16 runs per capture.
           The eight pilot runs are part of the grid (they are not repeated).
match      Equal compressed rate: for every development capture and anchor (A3, A7) find
           the relative-only R* and the absolute+relative R* (with an absolute cap, default
           A* = 15) whose rate is closest to the anchor's rate, by bisection over integer
           R* (each probe is a full encode). Within +-2 % counts as matched.
quicklook  (not in the default set) an RGB quicklook of each capture with the C0 window
           and a coordinate grid, to choose the C1 window once, before any encode.

Every run encodes the full native cube (no crops unless you ask for one) with the fast
engine, keeps the decoder's output (the clipped quantizer bin centre s', which is what a
CCSDS 123.0-B-2 decoder reconstructs; checked bit for bit against the reference model by
--verify) and measures, against the original DN:
  rate          all header, payload and word-padding bits / samples
  DN fidelity   bias, RMSE, max |e|, 95th / 99th percentile of |e|; per band and per region
  relative      RRMSE = sqrt(mean((e/s)^2)) over nonzero original samples (zeros counted)
  spectral      spectral angle (SAM) per pixel: median, 95th percentile, mean (degrees)
  limits        distribution of m, share m = 0, which limit binds, bound violations
Regions: the whole image, the centre window C0 (256 x 256), C1 if you give it with
--windows, and any masks in --masks. Bands with wavelengths 400-800 nm get their own
RMSE / SAM columns when the file has wavelengths.

Predictor (frozen as H1-QBASE-v1 in the plan): P = 3, full, wide neighbour-oriented
local sum, Omega = 19, register 64, nu = -1..3, t_inc = 2^6, Theta = 3, phi = 4,
psi = 7 (0 when lossless), hybrid coder, BIL, D = 16, D_A = 5, D_R = 9.

Needs p_sweep.py and fast_engine.py version 4 (both come with this script) in the same
folder, and Numba.

Examples (from the repository root)
    python tools/p_sweep/quant_sweep.py --model-dir . --images data --dry-run
    python tools/p_sweep/quant_sweep.py --model-dir . --images data --stages quicklook --out results/quant
    python tools/p_sweep/quant_sweep.py --model-dir . --images data --verify --stages pilot --out results/quant
    python tools/p_sweep/quant_sweep.py --model-dir . --images data --windows windows.json --out results/quant
    python tools/p_sweep/quant_sweep.py --plot-only --out results/quant

windows.json (optional; coordinates in the coded image, chosen on the quicklook):
    {"lisbon": {"C1": [y0, x0]}, "bangladesh": {"C1": [y0, x0]}, "santarem": {"C1": [y0, x0, h, w]}}
--masks DIR: boolean .npy files of shape (lines, pixels) named <capture>__<label>.npy,
    e.g. lisbon__water.npy; each becomes a region.

Outputs in --out
    results.csv        one row per encode (the cache: rerun the same command to resume)
    regions.csv        the same metrics per region (all, C0, C1, masks)
    bands/*.csv        per band and region: n, bias, RMSE, max, p95, p99, RRMSE
    detail/*.npz       m histogram, signed-error histograms, predicted-value histogram (LL)
    windows/*.npz      original and decoded window pixels at the display bands
    recon/*.npy, streams/*.bin   decoded cubes and compressed files (--save-recon; default
                       the pilot runs). recon is (lines, pixels, bands), the input's dtype.
    matches.csv        equal-rate results;  settings.json, verify.json
    pilot_relative_limits.png, pilot_maps_<capture>.png, pilot_error_hist.png,
    rate_distortion.png, per_band.png, matched_rate.png, quicklook_<capture>.png,
    quant_summary.md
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

LS_ALIASES = {
    "wide-neighbor": "WIDE_NEIGHBOR_ORIENTED", "narrow-neighbor": "NARROW_NEIGHBOR_ORIENTED",
    "wide-column": "WIDE_COLUMN_ORIENTED", "narrow-column": "NARROW_COLUMN_ORIENTED",
}
PROFILE = ["theta", "phi", "psi_lossy", "vmin", "vmax", "tinc", "P", "local_sum", "mode", "omega", "D",
           "register", "D_A", "D_R"]
# The predictor profile of the earlier full-image runs (zeta and segmentation studies)
HYPSO_PROFILE = {"theta": 3, "phi": 4, "psi_lossy": 7, "vmin": -1, "vmax": 3, "tinc": 64, "P": 3,
                 "local_sum": "WIDE_NEIGHBOR_ORIENTED", "mode": "FULL", "omega": 19, "D": 16, "register": 64, "D_A": 5}
# Exact total bits (header + body + word padding) of those runs, whole image, default weights
REFERENCE = {
    ("adelaide_2025-09-09T01-12-29Z", 0): 656221824, ("adelaide_2025-09-09T01-12-29Z", 3): 447673600,
    ("adelaide_2025-09-09T01-12-29Z", 20): 271450496,
    ("bangladesh_2022-10-26T04-02-56Z", 0): 577836928, ("bangladesh_2022-10-26T04-02-56Z", 3): 356712192,
    ("bangladesh_2022-10-26T04-02-56Z", 20): 158405504,
    ("doha_2022-09-12T06-38-31Z", 0): 587190720, ("doha_2022-09-12T06-38-31Z", 3): 366289344,
    ("doha_2022-09-12T06-38-31Z", 20): 166859776,
    ("finnmark_2022-07-06T19-40-03Z", 0): 539348544, ("finnmark_2022-07-06T19-40-03Z", 3): 317678144,
    ("finnmark_2022-07-06T19-40-03Z", 20): 128224896,
    ("lisbon_2022-09-22T10-55-19Z", 0): 545774592, ("lisbon_2022-09-22T10-55-19Z", 3): 324002944,
    ("lisbon_2022-09-22T10-55-19Z", 20): 132141568,
    ("santarem_2022-09-24T13-52-04Z", 0): 564225216, ("santarem_2022-09-24T13-52-04Z", 3): 343147008,
    ("santarem_2022-09-24T13-52-04Z", 20): 145348160,
}
HELD_OUT = ("doha", "finnmark", "adelaide")
MODE_OF = {(False, False): "LOSSLESS", (True, False): "ABSOLUTE_ONLY", (False, True): "RELATIVE_ONLY",
           (True, True): "ABSOLUTE_AND_RELATIVE"}
KEY = ["image", "crop", "profile", "A", "R"]
FIELDS = KEY + [
    "stage", "header_mode", "ny", "nx", "nz", "header_bits", "body_bits", "total_bits", "bps", "input_sha1",
    "max_abs_err", "bound_violations", "bias", "rmse", "p95_abs", "p99_abs", "rrmse_pct", "rrmse_zero_excluded",
    "sam_median_deg", "sam_p95_deg", "sam_mean_deg", "sam_zero_norm",
    "rmse_vis", "bias_vis", "sam_vis_median_deg", "sam_vis_p95_deg",
    "m_mean", "m_max", "frac_m0", "frac_rel_tighter", "frac_abs_tighter", "frac_tie",
    "psnr_db", "snr_db", "seconds"]
REGION_FIELDS = KEY + ["region", "n_px", "bias", "rmse", "max_abs_err", "p95_abs", "p99_abs", "rrmse_pct",
                       "sam_median_deg", "sam_p95_deg"]
MATCH_FIELDS = ["image", "crop", "anchor", "anchor_bps", "mode", "cap", "R", "profile", "bps", "mismatch_pct",
                "matched", "probes", "status"]
K = 1024  # |e| histogram bins
THROUGHPUT = 7.5e6  # samples/s per worker, fast engine (rough)
METRIC_RATE = 2.5e7  # samples/s per worker for the fidelity metrics (rough)

# Colours: one family per fidelity mode; combined caps light -> dark within the orange family
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
C_ABS, C_REL = "#191919", "#257de0"
C_BOTH = ["#f6b183", "#f47230", "#b4470f", "#7a2e07"]
CAPTURE_COLORS = ["#0f7b6c", "#6a51a3", "#b15928", "#1f78b4", "#e7298a", "#666666"]


# ----------------------------------------------------------------------------
# Names and small helpers
# ----------------------------------------------------------------------------

def profile_name(A, R):
    A, R = int(A), int(R)
    if (A, R) == (0, 0):
        return "LL"
    if R == 0:
        return f"A{A}"
    if A == 0:
        return f"R{R}"
    return f"A{A}_R{R}"


def parse_profile(name):
    name = name.strip().upper()
    if name == "LL":
        return 0, 0
    A = R = 0
    for part in name.split("_"):
        if part.startswith("A"):
            A = int(part[1:])
        elif part.startswith("R"):
            R = int(part[1:])
        else:
            raise ValueError(f"profile '{name}': use LL, A<n>, R<n> or A<n>_R<n>")
    return A, R


def expected_mode(A, R):
    return MODE_OF[(int(A) > 0, int(R) > 0)]


def safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in str(s))


def short(name):
    return str(name).split("_")[0]


def run_id(image, crop, profile):
    return f"{safe(image)}__{safe(crop)}__{profile}"


def key_of(d):
    return tuple(str(d[k]) for k in KEY)


def match_prefix(name, prefixes):
    n = name.lower()
    return any(n == p.lower() or n.startswith(p.lower()) for p in prefixes)


def window_box(ny, nx, size, y0=None, x0=None, h=None, w=None):
    """(y0, y1, x0, x1) of a window; centred (floor((N - size) / 2)) when no start is given."""
    h = min(h or size, ny)
    w = min(w or size, nx)
    if y0 is None:
        y0, x0 = (ny - h) // 2, (nx - w) // 2
    if not (0 <= y0 and y0 + h <= ny and 0 <= x0 and x0 + w <= nx):
        raise ValueError(f"window {y0},{x0} {h}x{w} does not fit the {ny}x{nx} image")
    return [int(y0), int(y0 + h), int(x0), int(x0 + w)]


def pct_from_hist(h, p):
    """Nearest-rank percentile of integer values from their histogram (index = value)."""
    n = h.sum()
    if n == 0:
        return float("nan")
    return int(np.searchsorted(np.cumsum(h), p * n, side="left"))


def fnum(v, nd=4):
    if v is None or v == "" or (isinstance(v, float) and not math.isfinite(v)):
        return "" if v in (None, "") else str(v)
    return round(float(v), nd)


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------

_CUBES = {}


def _cube(path, crop):
    k = (path, tuple(crop))
    if k not in _CUBES:
        if len(_CUBES) >= 2:
            _CUBES.pop(next(iter(_CUBES)))
        _CUBES[k] = ps.load_cube(path, crop, native=True)
    return _CUBES[k]


def overrides_for(job, A, R):
    lossless = (int(A), int(R)) == (0, 0)
    ov = {"nu_min": job["vmin"], "nu_max": job["vmax"], "t_inc": job["tinc"], "omega": job["omega"],
          "theta": job["theta"], "phi": job["phi"], "psi": 0 if lossless else job["psi_lossy"],
          "D_A": job["D_A"], "D_R": job["D_R"], "R": job["register"]}
    # hybrid coder settings (final_compare.py); absent = the VORHAUG values
    for k in ("u_max", "gamma_star", "gamma_0"):
        if job.get(k) is not None:
            ov[k] = int(job[k])
    # band-dependent limits (band_sweep.py): A, R are then the largest table values
    for k in ("a_table", "r_table"):
        if job.get(k) is not None:
            ov[k] = job[k]
    return ov


def encode(cube, signed, job, A, R, want_recon=False, want_pred_hist=False):
    import fast_engine
    ny, nx, nz = cube.shape
    h = ps.make_header(ny, nx, nz, signed, job["P"], job["local_sum"], job["mode"], (int(A), int(R)), job["D"],
                       overrides_for(job, A, R))
    M = ps._M
    k = M["const"].ImageConstants(h)
    hbits = h.get_header_bitstreams()[0]
    nbits, packed, st = fast_engine.compress(cube, h, k, M, want_recon=want_recon, want_pred_hist=want_pred_hist)
    word = 8 * ps.VORHAUG["word_bytes"]
    total = len(hbits) + nbits
    total += (word - total % word) % word
    mode = M["hd"].QuantizerFidelityControlMethod(h.quantizer_fidelity_control_method).name
    return {"header_bits": len(hbits), "body_bits": nbits, "total": total, "mode": mode, "st": st, "hbits": hbits,
            "packed": packed, "header": h}


def _sam(o, r):
    """Spectral angle per pixel in degrees, numerically stable for tiny angles:
    2 * atan2(|u - v|, |u + v|) with u, v the unit spectra. NaN where a spectrum is all zero."""
    o = o.astype(np.float64)
    r = r.astype(np.float64)
    no = np.sqrt((o * o).sum(-1))
    nr = np.sqrt((r * r).sum(-1))
    ok = (no > 0) & (nr > 0)
    u = o / np.where(no > 0, no, 1.0)[..., None]
    v = r / np.where(nr > 0, nr, 1.0)[..., None]
    d = np.sqrt(((u - v) ** 2).sum(-1))
    s = np.sqrt(((u + v) ** 2).sum(-1))
    ang = np.degrees(2.0 * np.arctan2(d, s))
    ang[~ok] = np.nan
    return ang.astype(np.float32)


def fidelity(cube, recon, regions, sam_bands, vis_bands, chunk=32):
    """Accumulate error statistics per region and band in line chunks (bounded memory).
    regions: {name: bool (Y, X)}; the whole image is region 'all'."""
    Y, X, Z = cube.shape
    names = ["all"] + list(regions)
    nR = len(names)
    hist = np.zeros((nR, Z, K), dtype=np.int64)  # |e| per band (last bin = |e| >= K-1)
    shist = np.zeros((nR, 2 * K + 1), dtype=np.int64)  # signed e, all bands (clipped to +-K)
    s1 = np.zeros((nR, Z))
    s2 = np.zeros((nR, Z))
    mx = np.zeros((nR, Z), dtype=np.int64)
    npx = np.zeros(nR, dtype=np.int64)
    r2 = np.zeros((nR, Z))
    rn = np.zeros((nR, Z), dtype=np.int64)
    sam = np.full((Y, X), np.nan, dtype=np.float32)
    sam_vis = np.full((Y, X), np.nan, dtype=np.float32) if vis_bands is not None else None
    zi = np.arange(Z, dtype=np.int64)[None, :] * K
    for y0 in range(0, Y, chunk):
        y1 = min(Y, y0 + chunk)
        o = cube[y0:y1].astype(np.int64)
        r = recon[y0:y1].astype(np.int64)
        e = r - o
        for i, nm in enumerate(names):
            if nm == "all":
                ee, oo = e.reshape(-1, Z), o.reshape(-1, Z)
            else:
                msk = regions[nm][y0:y1]
                if not msk.any():
                    continue
                ee, oo = e[msk], o[msk]
            ae = np.abs(ee)
            hist[i] += np.bincount((zi + np.minimum(ae, K - 1)).ravel(), minlength=Z * K).reshape(Z, K)
            shist[i] += np.bincount((np.clip(ee, -K, K) + K).ravel(), minlength=2 * K + 1)
            s1[i] += ee.sum(0)
            s2[i] += (ee.astype(np.float64) ** 2).sum(0)
            mx[i] = np.maximum(mx[i], ae.max(0))
            npx[i] += ee.shape[0]
            nzm = oo != 0
            q = np.divide(ee, oo, out=np.zeros(ee.shape), where=nzm)
            r2[i] += (q * q).sum(0)
            rn[i] += nzm.sum(0)
        sam[y0:y1] = _sam(o[..., sam_bands], r[..., sam_bands])
        if sam_vis is not None:
            sam_vis[y0:y1] = _sam(o[..., vis_bands], r[..., vis_bands])
    return {"names": names, "hist": hist, "shist": shist, "s1": s1, "s2": s2, "mx": mx, "npx": npx, "r2": r2,
            "rn": rn, "sam": sam, "sam_vis": sam_vis}


def region_metrics(F, i, mask, bands=None, sam=None):
    """Totals over the bands (all, or a subset) of region i."""
    sel = slice(None) if bands is None else bands
    nb = F["s1"].shape[1] if bands is None else len(bands)
    N = int(F["npx"][i]) * nb
    if N == 0:
        return None
    h = F["hist"][i][sel].sum(0)
    rn = int(F["rn"][i][sel].sum())
    sm = F["sam"] if sam is None else sam
    a = sm if mask is None else sm[mask]
    a = a[np.isfinite(a)]
    return {"n_px": int(F["npx"][i]), "bias": F["s1"][i][sel].sum() / N, "rmse": math.sqrt(F["s2"][i][sel].sum() / N),
            "max_abs_err": int(F["mx"][i][sel].max()), "p95_abs": pct_from_hist(h, 0.95), "p99_abs": pct_from_hist(h, 0.99),
            "rrmse_pct": 100 * math.sqrt(F["r2"][i][sel].sum() / rn) if rn else float("nan"), "rrmse_zero_excluded": N - rn,
            "sam_median_deg": float(np.median(a)) if a.size else float("nan"),
            "sam_p95_deg": float(np.percentile(a, 95)) if a.size else float("nan"),
            "sam_mean_deg": float(a.mean()) if a.size else float("nan"),
            "sam_zero_norm": int((sm if mask is None else sm[mask]).size - a.size)}


def load_regions(job, ny, nx):
    regions = {}
    for nm, (y0, y1, x0, x1) in job["windows"].items():
        m = np.zeros((ny, nx), dtype=bool)
        m[y0:y1, x0:x1] = True
        regions[nm] = m
    for nm, path in job["masks"].items():
        m = np.load(path)
        if m.shape != (ny, nx):
            raise ValueError(f"mask {path} has shape {m.shape}, the image is {ny}x{nx}")
        regions[nm] = m.astype(bool)
    return regions


def run_job(job):
    """Encode one full cube with one fidelity profile and measure everything."""
    t0 = time.perf_counter()
    cube, signed = _cube(job["path"], job["crop_t"])
    D = job["D"]
    lo, hi = (-(2 ** (D - 1)), 2 ** (D - 1) - 1) if signed else (0, 2**D - 1)
    if cube.min() < lo or cube.max() > hi:
        raise ValueError(f"{job['image']}: sample values {cube.min()}..{cube.max()} do not fit D={D} bits")
    A, R = int(job["A"]), int(job["R"])
    lossless = (A, R) == (0, 0)
    enc = encode(cube, signed, job, A, R, want_recon=True, want_pred_hist=lossless)
    st = enc["st"]
    recon = st["recon"]
    ny, nx, nz = cube.shape
    regions = load_regions(job, ny, nx)
    F = fidelity(cube, recon, regions, job["sam_bands"], job["vis_bands"])
    out = Path(job["out"])
    rid = job["rid"]

    # per band and region
    wl = job["wavelengths"]
    with open(out / "bands" / f"{rid}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["region", "band", "wavelength_nm", "n", "bias", "rmse", "max_abs_err", "p95_abs", "p99_abs", "rrmse_pct"])
        for i, nm in enumerate(F["names"]):
            n = int(F["npx"][i])
            if n == 0:
                continue
            for z in range(nz):
                rn = int(F["rn"][i, z])
                w.writerow([nm, z, "" if wl is None else round(wl[z], 3), n, round(F["s1"][i, z] / n, 6),
                            round(math.sqrt(F["s2"][i, z] / n), 6), int(F["mx"][i, z]),
                            pct_from_hist(F["hist"][i, z], 0.95), pct_from_hist(F["hist"][i, z], 0.99),
                            round(100 * math.sqrt(F["r2"][i, z] / rn), 6) if rn else ""])
    # histograms for the report
    detail = {"region_names": np.array(F["names"]), "shist": F["shist"], "m_hist": st["m_hist"],
              "m_branch": np.array(st["m_branch"]), "n_pred": st["n_pred"]}
    if st["pred_hist"] is not None:
        detail["pred_hist"] = st["pred_hist"]
    np.savez_compressed(out / "detail" / f"{rid}.npz", **detail)
    # window pixels at the display bands (for maps of any profile later)
    db = list(job["display_bands"])
    wpx = {"display_bands": np.array(db)}
    for nm, (y0, y1, x0, x1) in job["windows"].items():
        wpx[f"{nm}_box"] = np.array([y0, y1, x0, x1])
        wpx[f"{nm}_orig"] = cube[y0:y1, x0:x1][..., db]
        wpx[f"{nm}_recon"] = recon[y0:y1, x0:x1][..., db]
    np.savez_compressed(out / "windows" / f"{rid}.npz", **wpx)
    if job["save_recon"]:
        np.save(out / "recon" / f"{rid}.npy", recon)
        if len(enc["hbits"]) % 8 == 0:  # header is byte aligned: header bytes + body bytes + padding
            body = bytes(enc["packed"])
            data = enc["hbits"].tobytes() + body
            data += b"\0" * (enc["total"] // 8 - len(data))
            (out / "streams" / f"{rid}.bin").write_bytes(data)

    # m statistics (samples with t > 0)
    mh = st["m_hist"].astype(np.float64)
    nm_ = max(st["n_pred"], 1)
    rel, ab, tie = st["m_branch"]
    both = A > 0 and R > 0
    whole = region_metrics(F, 0, None)
    vis = region_metrics(F, 0, None, job["vis_bands"], F["sam_vis"]) if job["vis_bands"] is not None else None
    dist = ps.distortion_fields(st, job["psnr_bits"])
    row = {"image": job["image"], "crop": job["crop"], "profile": job.get("profile") or profile_name(A, R), "A": A, "R": R,
           "stage": job["stage"], "header_mode": enc["mode"], "ny": ny, "nx": nx, "nz": nz,
           "header_bits": enc["header_bits"], "body_bits": enc["body_bits"], "total_bits": enc["total"],
           "bps": enc["total"] / (ny * nx * nz), "input_sha1": job.get("sha1") or hashlib.sha1(cube.tobytes()).hexdigest()[:16],
           "max_abs_err": st["max_abs_err"], "bound_violations": st["bound_violations"],
           **{k: fnum(whole[k], 6) for k in ("bias", "rmse", "p95_abs", "p99_abs", "rrmse_pct", "rrmse_zero_excluded",
                                             "sam_median_deg", "sam_p95_deg", "sam_mean_deg", "sam_zero_norm")},
           "rmse_vis": fnum(vis["rmse"], 6) if vis else "", "bias_vis": fnum(vis["bias"], 6) if vis else "",
           "sam_vis_median_deg": fnum(vis["sam_median_deg"], 6) if vis else "",
           "sam_vis_p95_deg": fnum(vis["sam_p95_deg"], 6) if vis else "",
           "m_mean": round(float((mh * np.arange(mh.size)).sum() / nm_), 6), "m_max": int(mh.size - 1),
           "frac_m0": round(float(mh[0] / nm_), 6),
           "frac_rel_tighter": round(rel / nm_, 6) if both else "", "frac_abs_tighter": round(ab / nm_, 6) if both else "",
           "frac_tie": round(tie / nm_, 6) if both else "",
           "psnr_db": dist["psnr_db"], "snr_db": dist["snr_db"], "seconds": round(time.perf_counter() - t0, 1)}
    region_rows = []
    for i, nm in enumerate(F["names"]):
        mask = None if nm == "all" else regions[nm]
        rm = region_metrics(F, i, mask)
        if rm is None:
            continue
        region_rows.append({**{k: row[k] for k in KEY}, "region": nm,
                            **{k: fnum(rm[k], 6) for k in REGION_FIELDS if k in rm}})
    extra = {}
    if st.get("band_bits") is not None:  # fast_engine version 5
        extra["band_bits"] = [int(b) for b in st["band_bits"]]
        extra["tail_bits"] = int(st["tail_bits"])
        extra["header_bits"] = enc["header_bits"]
    if job.get("ratio"):  # band ratio change (band_sweep.py): decoded/original ratio of two bands
        extra.update(ratio_change(cube, recon, job["ratio"], regions))
    if job.get("block"):  # spatial-block statistics for block-bootstrap uncertainty (transfer_sweep.py)
        np.savez_compressed(out / "blocks" / f"{rid}.npz", **block_stats(cube, recon, int(job["block"]),
                                                                          job.get("ratio"), regions))
    return {"row": row, "regions": region_rows, "extra": extra}


def block_stats(cube, recon, B, ratio=None, regions=None):
    """Per B x B spatial block (all bands): sample count, squared error, squared relative
    error over samples > 0 and their count, summed spectral angle and valid-pixel count, and
    (ratio given) the summed squared band-ratio change in % with its pixel count. Partial
    blocks at the right and bottom edges are dropped. Blocks are the units of the bootstrap."""
    Y, X, Z = cube.shape
    ny, nx = Y // B, X // B
    out = {"B": np.int64(B), "n": np.zeros((ny, nx)), "sse": np.zeros((ny, nx)), "rel2": np.zeros((ny, nx)),
           "nrel": np.zeros((ny, nx)), "sam": np.zeros((ny, nx)), "nsam": np.zeros((ny, nx))}
    if ratio:
        out["r2"], out["nr"] = np.zeros((ny, nx)), np.zeros((ny, nx))
        reg = regions.get(ratio.get("region")) if regions and ratio.get("region") else None
    for i in range(ny):
        o = cube[i * B:(i + 1) * B, :nx * B].astype(np.float64)
        r = recon[i * B:(i + 1) * B, :nx * B].astype(np.float64)
        e2 = (o - r) ** 2
        pos = o > 0
        rel = np.where(pos, e2 / np.where(pos, o, 1.0) ** 2, 0.0)
        ang = _sam(o, r)
        for j in range(nx):
            sl = slice(j * B, (j + 1) * B)
            out["n"][i, j] = e2[:, sl].size
            out["sse"][i, j] = e2[:, sl].sum()
            out["rel2"][i, j] = rel[:, sl].sum()
            out["nrel"][i, j] = pos[:, sl].sum()
            a = ang[:, sl]
            ok = np.isfinite(a)
            out["sam"][i, j] = a[ok].sum()
            out["nsam"][i, j] = ok.sum()
            if ratio:
                zn, zd = int(ratio["num"]), int(ratio["den"])
                on, od, rn, rd = o[:, sl, zn], o[:, sl, zd], r[:, sl, zn], r[:, sl, zd]
                ok = (od > 0) & (rd > 0) & (on > 0)
                if reg is not None:
                    ok &= reg[i * B:(i + 1) * B, j * B:(j + 1) * B]
                c = 100 * ((rn[ok] / rd[ok]) / (on[ok] / od[ok]) - 1)
                out["r2"][i, j] = (c * c).sum()
                out["nr"][i, j] = ok.sum()
    return out


def ratio_change(cube, recon, spec, regions):
    """Change of a two-band ratio s[num]/s[den] per pixel, in %: decoded ratio / original - 1,
    over the pixels of spec["region"] (whole image if absent) where both denominators are > 0."""
    zn, zd = int(spec["num"]), int(spec["den"])
    on, od = cube[..., zn].astype(np.float64), cube[..., zd].astype(np.float64)
    rn, rd = recon[..., zn].astype(np.float64), recon[..., zd].astype(np.float64)
    ok = (od > 0) & (rd > 0) & (on > 0)
    reg = spec.get("region")
    if reg and reg in regions:
        ok &= regions[reg]
    if not ok.any():
        return {"ratio_n": 0}
    q = 100.0 * ((rn[ok] / rd[ok]) / (on[ok] / od[ok]) - 1.0)
    return {"ratio_n": int(q.size), "ratio_bias_pct": float(q.mean()), "ratio_rms_pct": float(np.sqrt((q * q).mean())),
            "ratio_p95_pct": float(np.percentile(np.abs(q), 95)), "ratio_max_pct": float(np.abs(q).max())}


def search_job(job):
    """Equal-rate search: integer R* in 1..Rmax whose rate is closest to the target, by
    bisection on log R* (rate falls as R* grows). Rates already measured are reused."""
    A = int(job["A_fixed"])
    T = float(job["target"])
    known = {int(r): float(b) for r, b in job["known"].items()}
    new = []

    def f(R):
        if R not in known:
            jb = {**job["base"], "A": A, "R": R, "rid": run_id(job["base"]["image"], job["base"]["crop"], profile_name(A, R)),
                  "stage": "match", "save_recon": False}
            res = run_job(jb)
            new.append(res)
            known[R] = float(res["row"]["bps"])
        return known[R]

    Rmax = int(job["Rmax"])
    lo = max([1] + [r for r, b in known.items() if b > T])
    his = [r for r, b in known.items() if b <= T and r > lo]
    hi = min(his) if his else Rmax
    status = "ok"
    if f(hi) > T:
        status = "rate above target even at the largest R*"
    else:
        while hi - lo > 1:
            mid = int(round(math.sqrt(lo * hi)))
            mid = min(max(mid, lo + 1), hi - 1)
            if f(mid) > T:
                lo = mid
            else:
                hi = mid
        if lo > 1:  # R* = 1 gives m = 0 everywhere (lossless rate): no need to encode it
            f(lo)
    best = min(known, key=lambda r: (abs(known[r] - T), r))
    mis = 100 * (known[best] / T - 1)
    return {"results": new, "match": {"R": best, "bps": known[best], "mismatch_pct": mis,
                                      "matched": int(abs(mis) <= 100 * job["tol"]), "probes": len(new), "status": status}}


def verify_job(job):
    """Fast engine vs the unmodified model on a small crop: bitstream, decoded samples,
    maximum error m of every sample, which limit binds, and the predicted values."""
    import fast_engine
    cube, signed = ps.load_cube(job["path"], job["crop_t"], native=True)
    A, R = int(job["A"]), int(job["R"])
    enc = encode(cube, signed, job, A, R, want_recon=True, want_pred_hist=True)
    st = enc["st"]
    M = ps._M
    h = ps.make_header(*cube.shape, signed, job["P"], job["local_sum"], job["mode"], (A, R), job["D"],
                       overrides_for(job, A, R))
    k = M["const"].ImageConstants(h)
    c64 = cube.astype(np.int64)
    with ps._silenced():
        p = M["pred"].Predictor(h, k, c64)
        p.run_predictor()
        e = M["henc"].HybridEncoder(h, k, p.get_predictor_output())
        e.run_encoder()
    same_stream = enc["body_bits"] == len(e.bitstream) and fast_engine.bits_to01(enc["packed"], enc["body_bits"]) == e.bitstream.to01()
    t1 = np.ones(cube.shape[:2], dtype=bool)
    t1[0, 0] = False  # t > 0
    rec = st["recon"].astype(np.int64)
    cq = np.asarray(p.clipped_quantizer_bin_center, dtype=np.int64)
    same_recon = np.array_equal(rec[t1], cq[t1]) and np.array_equal(rec[0, 0], c64[0, 0])
    mref = np.asarray(p.maximum_error, dtype=np.int64)
    mh_ref = np.bincount(np.minimum(mref[t1].ravel(), fast_engine.MH - 1))
    mh = st["m_hist"]
    n = max(mh.size, mh_ref.size)
    same_m = np.array_equal(np.pad(mh, (0, n - mh.size)), np.pad(mh_ref, (0, n - mh_ref.size)))
    pred = np.asarray(p.predicted_sample_value, dtype=np.int64)
    same_pred = st["pred_hist"] is None or np.array_equal(st["pred_hist"], np.bincount(pred[t1].ravel(), minlength=st["pred_hist"].size))
    ma = np.asarray(p.absolute_error_limits, dtype=np.int64)[:, None, :]
    mr = np.asarray(p.relative_error_limits, dtype=np.int64)[:, None, :] * pred // (1 << job["D"])
    ma, mr = np.broadcast_to(ma, pred.shape)[t1], mr[t1]
    branch = (int((mr < ma).sum()), int((ma < mr).sum()), int((ma == mr).sum())) if A > 0 and R > 0 else (0, 0, 0)
    same_branch = tuple(st["m_branch"]) == branch
    bound_ok = st["bound_violations"] == 0 and bool((np.abs(rec - c64)[t1] <= mref[t1]).all())
    ok = same_stream and same_recon and same_m and same_pred and same_branch and bound_ok
    return {"image": job["image"], "profile": job.get("profile") or profile_name(A, R), "identical": ok,
            "detail": {"stream": same_stream, "recon": same_recon, "m": same_m, "pred": same_pred,
                       "branch": same_branch, "bound": bound_ok}}


# ----------------------------------------------------------------------------
# Checks, results files
# ----------------------------------------------------------------------------

def read_csv(path, key_fields):
    rows = {}
    if path.exists() and path.stat().st_size:
        with open(path, newline="") as f:
            rd = csv.DictReader(f)
            if any(k not in (rd.fieldnames or []) for k in key_fields):
                raise SystemExit(f"{path} was not written by this script. Use another --out folder. Nothing was changed.")
            for r in rd:
                rows[tuple(r[k] for k in key_fields)] = r
    return rows


def append_csv(path, fields, row):
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def pilot_checks(row, reference_applies):
    """[(check, ok, text)] for one pilot run."""
    A, R = int(row["A"]), int(row["R"])
    out = []
    exp = expected_mode(A, R)
    out.append(("header mode", row["header_mode"] == exp, f"{row['header_mode']}" + ("" if row["header_mode"] == exp else f" (expected {exp})")))
    viol = int(row["bound_violations"])
    out.append(("bound", viol == 0, "|e| <= m everywhere" if viol == 0 else f"{viol} samples break |e| <= m"))
    ref = REFERENCE.get((row["image"], A)) if R == 0 else None
    if ref is not None:
        if row["crop"] != "full":
            out.append(("regression", None, "skipped: not the full image"))
        elif not reference_applies:
            out.append(("regression", None, "skipped: predictor profile differs from the earlier runs"))
        else:
            d = int(row["total_bits"]) - ref
            out.append(("regression", d == 0, "same bits as the earlier full-image run" if d == 0
                        else f"{d:+d} bits vs the earlier full-image run ({ref})"))
    return out


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.8})
    return plt


def _save(fig, out, name, pdf):
    fig.savefig(out / f"{name}.png")
    if pdf:
        fig.savefig(out / f"{name}.pdf")


def _num(r, k):
    try:
        v = float(r[k])
        return v if math.isfinite(v) else float("nan")
    except (KeyError, TypeError, ValueError):
        return float("nan")


def _log2_axis(ax, rs):
    ax.set_xscale("log", base=2)
    ax.set_xticks(rs)
    ax.set_xticklabels([str(r) for r in rs])
    ax.minorticks_off()


def predicted_m(pred_hist, Rs, D):
    """Share of samples with m = 0 and mean m for relative-only limits R*, from the lossless
    run's predicted values (m = floor(R* x s_hat / 2^D))."""
    v = np.arange(pred_hist.size, dtype=np.int64)
    n = pred_hist.sum()
    out = []
    for R in Rs:
        m = (R * v) >> D
        out.append((R, float(pred_hist[m == 0].sum() / n), float((pred_hist * m).sum() / n)))
    return out


def report(out, pdf=False):
    sp = out / "settings.json"
    if not sp.exists():
        print(f"No settings.json in {out}: nothing to report.")
        return
    S = json.loads(sp.read_text())
    rows = list(read_csv(out / "results.csv", KEY).values())
    if not rows:
        print("No results yet.")
        return
    regions = list(read_csv(out / "regions.csv", KEY + ["region"]).values())
    matches = list(read_csv(out / "matches.csv", ["image", "anchor", "mode", "cap"]).values())
    prof = S["profile"]
    D = int(prof["D"])
    imgs = S["images"]
    grid = [tuple(x) for x in S["grid"]]
    grid_names = [profile_name(a, r) for a, r in grid]
    pilot_names = [profile_name(a, r) for a, r in S["pilot_profiles"]]
    pilot_caps = [n for n in S["pilot_captures"] if any(r["image"] == n for r in rows)]
    dev = [n for n in S["captures"] if any(r["image"] == n for r in rows)]
    by = {(r["image"], r["profile"]): r for r in rows}
    plt = _style()
    figs = []

    def wl_of(n):
        return imgs[n].get("wavelengths")

    # ---- 1. relative limits: what R* does to m (pilot) ----
    Rs_grid = sorted({r for a, r in grid if r > 0})
    Rs = sorted(set([2**k for k in range(2, 11)] + Rs_grid))
    rel_rows = {}
    if pilot_caps:
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
        drew = False
        for ci, n in enumerate(pilot_caps):
            col = CAPTURE_COLORS[ci % len(CAPTURE_COLORS)]
            ll = by.get((n, "LL"))
            dp = out / "detail" / f"{run_id(n, ll['crop'], 'LL')}.npz" if ll else None
            if dp is None or not dp.exists():
                continue
            with np.load(dp) as z:
                if "pred_hist" not in z:
                    continue
                pm = predicted_m(z["pred_hist"], Rs, D)
            rel_rows[n] = pm
            axs[0].plot([p[0] for p in pm], [100 * p[1] for p in pm], "-", color=col, lw=1.4, label=short(n))
            axs[1].plot([p[0] for p in pm], [p[2] for p in pm], "-", color=col, lw=1.4)
            meas = sorted((int(r["R"]), _num(r, "frac_m0"), _num(r, "m_mean")) for r in rows
                          if r["image"] == n and int(r["A"]) == 0 and int(r["R"]) in Rs_grid)
            if meas:
                axs[0].plot([m[0] for m in meas], [100 * m[1] for m in meas], "o", mfc="white", mec=col, mew=1.2, ms=5)
                axs[1].plot([m[0] for m in meas], [m[2] for m in meas], "o", mfc="white", mec=col, mew=1.2, ms=5)
            drew = True
        if drew:
            for ax in axs:
                _log2_axis(ax, [r for r in Rs if r >= 4])
                ax.set_xlabel("relative limit R*")
                for r in Rs_grid:
                    ax.axvline(r, color=GRID, lw=0.8, zorder=0)
                ax.margins(x=0.04)
            axs[0].set_ylim(0, 103)
            axs[0].set_ylabel("samples with m = 0 (%)")
            axs[1].set_ylabel("mean error allowance m (DN)")
            axs[0].set_title("Share of samples a relative limit leaves exact")
            axs[1].set_title("Error allowance grows with R*")
            h1, l1 = axs[0].get_legend_handles_labels()
            from matplotlib.lines import Line2D
            h1 += [Line2D([], [], color=INK2, lw=1.4), Line2D([], [], ls="", marker="o", mfc="white", mec=INK2, ms=5)]
            l1 += ["predicted from the lossless run", "measured (relative-only runs)"]
            fig.legend(h1, l1, loc="lower center", ncol=min(4, len(l1)), bbox_to_anchor=(0.5, -0.1))
            fig.tight_layout()
            _save(fig, out, "pilot_relative_limits", pdf)
            figs.append("pilot_relative_limits")
        plt.close(fig)

    # ---- 2. pilot error maps in C0 at the middle display band ----
    lossy_pilot = [p for p in pilot_names if p != "LL"]
    for n in pilot_caps:
        panels = []
        for p in lossy_pilot:
            r = by.get((n, p))
            wp = out / "windows" / f"{run_id(n, r['crop'], p)}.npz" if r else None
            if wp is None or not wp.exists():
                continue
            with np.load(wp) as z:
                if "C0_orig" not in z:
                    continue
                db = z["display_bands"]
                j = len(db) // 2
                panels.append((p, z["C0_orig"][..., j].astype(np.int64), z["C0_recon"][..., j].astype(np.int64), int(db[j])))
        if not panels:
            continue
        orig, band = panels[0][1], panels[0][3]
        errs = [(p, rc - orig) for p, _, rc, _ in panels]
        lim = max(1, max(int(np.abs(e).max()) for _, e in errs))
        fig, axs = plt.subplots(1, 1 + len(errs), figsize=(7.2, 2.4), gridspec_kw={"wspace": 0.06})
        lo_, hi_ = np.percentile(orig, [1, 99])
        axs[0].imshow(orig, cmap="gray", vmin=lo_, vmax=hi_, interpolation="nearest")
        wl = wl_of(n)
        bl = f"{wl[band]:.0f} nm" if wl else f"band {band}"
        axs[0].set_title(f"original, {bl}")
        for ax, (p, e) in zip(axs[1:], errs):
            im = ax.imshow(e, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
            ax.set_title(p)
        for ax in axs:
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        cb = fig.colorbar(im, ax=list(axs), fraction=0.025, pad=0.02)
        cb.set_label("decoded − original (DN)")
        cb.set_ticks(sorted({-lim, 0, lim}))
        cb.outline.set_visible(False)
        fig.suptitle(f"{short(n)}: error in the centre window C0 ({orig.shape[0]} × {orig.shape[1]} pixels)",
                     x=0.125, ha="left", y=0.93, fontsize=9)
        _save(fig, out, f"pilot_maps_{safe(short(n))}", pdf)
        figs.append(f"pilot_maps_{safe(short(n))}")
        plt.close(fig)

    # ---- 3. pilot signed-error histograms ----
    if pilot_caps and lossy_pilot:
        fig, axs = plt.subplots(1, len(pilot_caps), figsize=(7.2, 2.5), squeeze=False)
        axs = axs[0]
        handles = {}
        for ax, n in zip(axs, pilot_caps):
            span = 1
            for p in lossy_pilot:
                r = by.get((n, p))
                dp = out / "detail" / f"{run_id(n, r['crop'], p)}.npz" if r else None
                if dp is None or not dp.exists():
                    continue
                with np.load(dp) as z:
                    sh = z["shist"][0].astype(np.float64)
                x = np.arange(-K, K + 1)
                nz_ = np.flatnonzero(sh)
                span = max(span, int(max(abs(x[nz_[0]]), abs(x[nz_[-1]]))))
                A_, R_ = parse_profile(p)
                col = C_ABS if R_ == 0 else C_REL if A_ == 0 else C_BOTH[1]
                ln, = ax.step(x, sh / sh.sum(), where="mid", color=col, lw=1.2, label=p,
                              ls="--" if (A_ > 0 and R_ > 0) else "-", zorder=3 if (A_ > 0 and R_ > 0) else 2)
                handles[p] = ln
            ax.set_xlim(-span - 0.5, span + 0.5)
            ax.set_yscale("log")
            ax.set_xlabel("decoded − original (DN)")
            ax.set_title(short(n))
        axs[0].set_ylabel("share of samples")
        fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.12))
        fig.tight_layout()
        _save(fig, out, "pilot_error_hist", pdf)
        figs.append("pilot_error_hist")
        plt.close(fig)

    # ---- 4. rate-distortion over the grid ----
    if dev:
        metrics = [("rmse", "RMSE (DN)"), ("max_abs_err", "max |error| (DN)"), ("rrmse_pct", "relative RMSE (%)"),
                   ("sam_median_deg", "spectral angle,\nmedian (°)")]
        caps_both = sorted({a for a, r in grid if a > 0 and r > 0})
        fig, axs = plt.subplots(len(metrics), len(dev), figsize=(7.2, 1.9 * len(metrics) + 0.6), squeeze=False)
        handles = {}
        for ci, n in enumerate(dev):
            gr = [by[(n, p)] for p in grid_names if (n, p) in by]
            series = [("absolute only (A* = " + ", ".join(str(a) for a, r in grid if r == 0 and a > 0) + ")",
                       sorted([r for r in gr if int(r["R"]) == 0 and int(r["A"]) > 0], key=lambda r: int(r["A"])), C_ABS, "o")]
            series.append(("relative only (R* = " + ", ".join(str(r) for a, r in grid if a == 0 and r > 0) + ")",
                           sorted([r for r in gr if int(r["A"]) == 0 and int(r["R"]) > 0], key=lambda r: int(r["R"])), C_REL, "s"))
            for k, a in enumerate(caps_both):
                series.append((f"A* = {a} with R* = " + ", ".join(str(r) for aa, r in grid if aa == a and r > 0),
                               sorted([r for r in gr if int(r["A"]) == a and int(r["R"]) > 0], key=lambda r: int(r["R"])),
                               C_BOTH[min(k, len(C_BOTH) - 1)], "^"))
            ll = by.get((n, "LL"))
            for mi, (mk, ml) in enumerate(metrics):
                ax = axs[mi, ci]
                for lab, rs, col, mrk in series:
                    if not rs:
                        continue
                    ln, = ax.plot([_num(r, "bps") for r in rs], [_num(r, mk) for r in rs], "-", marker=mrk, color=col,
                                  ms=4, lw=1.2, label=lab)
                    handles.setdefault(lab, ln)
                if ll is not None:
                    ln, = ax.plot([_num(ll, "bps")], [_num(ll, mk)], "D", color=INK, mfc="white", ms=4.5, label="lossless")
                    handles.setdefault("lossless", ln)
                ax.margins(0.06)
                if mi == 0:
                    ax.set_title(short(n))
                if mi == len(metrics) - 1:
                    ax.set_xlabel("bits/sample")
                if ci == 0:
                    ax.set_ylabel(ml)
        fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
        fig.tight_layout()
        _save(fig, out, "rate_distortion", pdf)
        figs.append("rate_distortion")
        plt.close(fig)

    # ---- 5. per-band RMSE and bias ----
    bprof = [p for p in S.get("band_profiles", []) if any((n, p) in by for n in dev)]
    if dev and bprof:
        fig, axs = plt.subplots(2, len(dev), figsize=(7.2, 4.6), squeeze=False)
        handles = {}
        bcols = {}
        nb = nr_ = 0
        for p in bprof:
            A_, R_ = parse_profile(p)
            if R_ == 0:
                bcols[p] = ["#191919", "#7f7f7f", "#b3b3b3"][min(nb, 2)]
                nb += 1
            elif A_ == 0:
                bcols[p] = ["#257de0", "#86b8f0", "#0b4f9c"][min(nr_, 2)]
                nr_ += 1
            else:
                bcols[p] = C_BOTH[1]
        for ci, n in enumerate(dev):
            for p in bprof:
                r = by.get((n, p))
                bp = out / "bands" / f"{run_id(n, r['crop'], p)}.csv" if r else None
                if bp is None or not bp.exists():
                    continue
                with open(bp, newline="") as f:
                    br = [x for x in csv.DictReader(f) if x["region"] == "all"]
                xs = [float(x["wavelength_nm"]) if x["wavelength_nm"] else int(x["band"]) for x in br]
                for ri, k in enumerate(("rmse", "bias")):
                    ln, = axs[ri, ci].plot(xs, [float(x[k]) for x in br], "-", color=bcols[p], lw=1.1, label=p)
                    handles.setdefault(p, ln)
            axs[0, ci].set_title(short(n))
            axs[1, ci].axhline(0, color=INK2, lw=0.6)
            axs[1, ci].set_xlabel("wavelength (nm)" if wl_of(n) else "band")
            for ri in range(2):
                axs[ri, ci].margins(x=0.02, y=0.06)
        axs[0, 0].set_ylabel("RMSE per band (DN)")
        axs[1, 0].set_ylabel("bias per band (DN)")
        fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.05))
        fig.tight_layout()
        _save(fig, out, "per_band", pdf)
        figs.append("per_band")
        plt.close(fig)

    # ---- 6. equal-rate comparison ----
    ok_m = [m for m in matches if m["status"] == "ok"]
    if ok_m:
        cats = sorted({(m["image"], int(m["anchor"])) for m in ok_m}, key=lambda c: (dev.index(c[0]) if c[0] in dev else 99, c[1]))
        mets = [("rmse", "RMSE (DN)"), ("max_abs_err", "max |error| (DN)"), ("sam_p95_deg", "spectral angle,\np95 (°)")]
        fig, axs = plt.subplots(len(mets), 1, figsize=(7.2, 1.7 * len(mets) + 0.6), sharex=True)
        handles = {}
        for ax, (mk, ml) in zip(axs, mets):
            for xi, (n, a) in enumerate(cats):
                pts = [("absolute only (anchor)", by.get((n, profile_name(a, 0))), C_ABS, "o", -0.2)]
                for m in ok_m:
                    if m["image"] == n and int(m["anchor"]) == a:
                        lab = "relative only, same rate" if m["mode"] == "rel" else f"A* = {m['cap']} + R*, same rate"
                        col = C_REL if m["mode"] == "rel" else C_BOTH[2]
                        pts.append((lab, by.get((n, m["profile"])), col, "s" if m["mode"] == "rel" else "^",
                                    0.0 if m["mode"] == "rel" else 0.2))
                for lab, r, col, mrk, dx in pts:
                    if r is None:
                        continue
                    ln, = ax.plot([xi + dx], [_num(r, mk)], mrk, color=col, ms=5, label=lab)
                    handles.setdefault(lab, ln)
            ax.set_xticks(range(len(cats)))
            ax.set_xticklabels([f"{short(n)}\nat the A{a} rate" for n, a in cats])
            ax.set_ylabel(ml)
            ax.margins(x=0.06, y=0.12)
        axs[0].set_title("Fidelity at equal compressed rate")
        fig.legend(list(handles.values()), list(handles), loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
        fig.tight_layout()
        _save(fig, out, "matched_rate", pdf)
        figs.append("matched_rate")
        plt.close(fig)

    write_summary(out, S, rows, regions, matches, rel_rows, figs)


def md(t):
    """Text for a Markdown table cell (a bare | would split the cell)."""
    return str(t).replace("|", "\\|")


def write_summary(out, S, rows, regions, matches, rel_rows, figs):
    prof = S["profile"]
    by = {(r["image"], r["profile"]): r for r in rows}
    grid_names = [profile_name(a, r) for a, r in S["grid"]]
    pilot_names = [profile_name(a, r) for a, r in S["pilot_profiles"]]
    L = ["# Quantization study, Stage A: uniform limits\n"]
    L.append(f"Predictor H1-QBASE-v1: P={prof['P']}, {ps.SHORT[prof['local_sum']]}, {prof['mode'].lower()}, Ω={prof['omega']}, "
             f"register {prof['register']}, ν={prof['vmin']}..{prof['vmax']}, t_inc={prof['tinc']}, Θ={prof['theta']}, "
             f"φ={prof['phi']}, ψ={prof['psi_lossy']} (0 lossless), D={prof['D']}, D_A={prof['D_A']}, D_R={prof['D_R']}, "
             "hybrid coder, BIL. Rates include header, payload and word padding.\n")
    L.append("Reconstruction = the clipped quantizer bin centre s′ from the encoder, the value a CCSDS 123.0-B-2 "
             "decoder outputs" + (" (checked bit for bit against the reference model, see verify.json)"
                                  if (out / "verify.json").exists() else "") + ". No independent decoder was run.\n")
    # 1. pilot
    L.append("## 1. Pilot checks\n")
    L.append("| capture | profile | bits/sample | header mode | bound | regression | m = 0 | relative / absolute / tie binds |")
    L.append("|---|---|---|---|---|---|---|---|")
    fails = []
    ref_ok = S.get("reference_applies", False)
    for n in S["pilot_captures"]:
        for p in pilot_names:
            r = by.get((n, p))
            if r is None:
                continue
            ch = {c: (ok, t) for c, ok, t in pilot_checks(r, ref_ok)}
            mark = {True: "✓ ", False: "✗ ", None: ""}
            reg = ch.get("regression")
            both = r["frac_rel_tighter"] != ""
            L.append(f"| {short(n)} | {p} | {float(r['bps']):.4f} | {mark[ch['header mode'][0]]}{md(ch['header mode'][1])} | "
                     f"{mark[ch['bound'][0]]}{md(ch['bound'][1])} | {mark[reg[0]] + md(reg[1]) if reg else '–'} | "
                     f"{100 * float(r['frac_m0']):.1f} % | "
                     + (f"{100 * float(r['frac_rel_tighter']):.1f} / {100 * float(r['frac_abs_tighter']):.1f} / {100 * float(r['frac_tie']):.1f} %"
                        if both else "–") + " |")
            fails += [f"{short(n)} {p}: {c} – {t}" for c, (ok, t) in ch.items() if ok is False]
    L.append("")
    L.append("**All pilot checks passed.**\n" if not fails else "**Failed:** " + "; ".join(fails) + "\n")
    if rel_rows:
        L.append("### What the relative limit does on these captures\n")
        L.append("m = floor(R* × predicted DN / 2^D). From the lossless run's predicted values (before any relative run):\n")
        caps = list(rel_rows)
        L.append("| R* | " + " | ".join(f"{short(n)}: m = 0 | {short(n)}: mean m" for n in caps) + " |")
        L.append("|---|" + "---|---|" * len(caps))
        Rs = [p[0] for p in rel_rows[caps[0]]]
        for i, R in enumerate(Rs):
            gridmark = " (grid)" if any(R == rr and a == 0 for a, rr in S["grid"]) else ""
            L.append(f"| {R}{gridmark} | " + " | ".join(f"{100 * rel_rows[n][i][1]:.1f} % | {rel_rows[n][i][2]:.2f} DN" for n in caps) + " |")
        L.append("\nA value of R* that leaves almost every sample exact (m = 0) adds little to the grid; one where "
                 "almost no sample is exact acts like a large absolute limit. Check that the grid's R* values span "
                 "the range in between before filling it, and add values if they do not (the plan's DN-histogram rule).\n")
    # 2. grid
    L.append("## 2. Grid\n")
    for n in S["captures"]:
        gr = [by[(n, p)] for p in grid_names if (n, p) in by]
        if not gr:
            continue
        L.append(f"### {n}\n")
        L.append("| profile | bits/sample | RMSE (DN) | max \\|e\\| | p99 \\|e\\| | bias | RRMSE (%) | SAM median (°) | SAM p95 (°) | m = 0 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(gr, key=lambda r: -float(r["bps"])):
            L.append(f"| {r['profile']} | {float(r['bps']):.4f} | {_num(r, 'rmse'):.3f} | {r['max_abs_err']} | {r['p99_abs']} | "
                     f"{_num(r, 'bias'):+.4f} | {_num(r, 'rrmse_pct'):.4f} | {_num(r, 'sam_median_deg'):.4f} | "
                     f"{_num(r, 'sam_p95_deg'):.4f} | {100 * _num(r, 'frac_m0'):.1f} % |")
        L.append("")
        reg = [x for x in regions if x["image"] == n and x["region"] != "all" and x["profile"] in grid_names]
        if reg:
            L.append("Regions (RMSE in DN / SAM median in degrees):\n")
            names = sorted({x["region"] for x in reg})
            L.append("| profile | " + " | ".join(names) + " |")
            L.append("|---|" + "---|" * len(names))
            rb = {(x["profile"], x["region"]): x for x in reg}
            for r in sorted(gr, key=lambda r: -float(r["bps"])):
                L.append(f"| {r['profile']} | " + " | ".join(
                    f"{_num(rb[(r['profile'], nm)], 'rmse'):.3f} / {_num(rb[(r['profile'], nm)], 'sam_median_deg'):.4f}"
                    if (r["profile"], nm) in rb else "–" for nm in names) + " |")
            L.append("")
    # 3. matching
    if matches:
        L.append("## 3. Equal compressed rate\n")
        L.append(f"Target: the rate of the absolute-only anchor; matched when within ±{100 * S['match_tol']:.0f} %.\n")
        L.append("| capture | anchor | anchor bits/sample | mode | R* | bits/sample | mismatch | RMSE anchor → match | max \\|e\\| anchor → match | SAM p95 anchor → match | probes |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|")
        for m in sorted(matches, key=lambda m: (m["image"], int(m["anchor"]), m["mode"])):
            a = by.get((m["image"], profile_name(int(m["anchor"]), 0)))
            b = by.get((m["image"], m["profile"]))
            mode = "relative only" if m["mode"] == "rel" else f"A* = {m['cap']} + R*"
            if m["status"] != "ok" or a is None or b is None:
                L.append(f"| {short(m['image'])} | A{m['anchor']} | {float(m['anchor_bps']):.4f} | {mode} | – | – | – | {md(m['status'])} | | | {m['probes']} |")
                continue
            L.append(f"| {short(m['image'])} | A{m['anchor']} | {float(m['anchor_bps']):.4f} | {mode} | {m['R']} | "
                     f"{float(m['bps']):.4f} | {float(m['mismatch_pct']):+.2f} %{'' if int(m['matched']) else ' (outside tolerance)'} | "
                     f"{_num(a, 'rmse'):.3f} → {_num(b, 'rmse'):.3f} | {a['max_abs_err']} → {b['max_abs_err']} | "
                     f"{_num(a, 'sam_p95_deg'):.4f} → {_num(b, 'sam_p95_deg'):.4f} | {m['probes']} |")
        L.append("")
    if figs:
        L.append("## Figures\n")
        L += [f"- `{f}.png`" for f in figs]
        L.append("")
    (out / "quant_summary.md").write_text("\n".join(L), encoding="utf-8")


def quicklook(out, imgs, pdf=False):
    plt = _style()
    for n, im in imgs.items():
        cube = ps.open_memmap(im["path"])
        y0, y1, x0, x1, z0, z1 = im["c"]
        wl = im.get("wavelengths")
        if wl:
            bands = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (640, 550, 460)]
        else:
            Z = z1 - z0
            bands = [3 * Z // 4, Z // 2, Z // 4]
        rgb = np.stack([np.asarray(cube[y0:y1, x0:x1, z0 + b:z0 + b + 1])[..., 0].astype(np.float64) for b in bands], -1)
        for c in range(3):
            lo, hi = np.percentile(rgb[..., c], [1, 99])
            rgb[..., c] = np.clip((rgb[..., c] - lo) / max(hi - lo, 1), 0, 1)
        ny, nx = rgb.shape[:2]
        fig, ax = plt.subplots(figsize=(7.2, 7.2 * ny / nx))
        ax.imshow(rgb, interpolation="nearest")
        for nm, (a, b, c, d) in im["windows"].items():
            ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (c - 0.5, a - 0.5), d - c, b - a, fill=False, ec="#ffd400", lw=1.2))
            ax.text(c + 3, a + 3, nm, color="#ffd400", va="top", fontsize=8)
        step = 100
        ax.set_xticks(range(0, nx, step))
        ax.set_yticks(range(0, ny, step))
        ax.grid(color="white", lw=0.3, alpha=0.5)
        ax.set_xlabel("pixel (x)")
        ax.set_ylabel("line (y)")
        lab = ", ".join(f"{wl[b]:.0f}" for b in bands) + " nm" if wl else "bands " + ", ".join(str(b) for b in bands)
        ax.set_title(f"{short(n)} quicklook (R, G, B = {lab}); choose C1 here")
        _save(fig, out, f"quicklook_{safe(short(n))}", pdf)
        plt.close(fig)
        print(f"  quicklook_{safe(short(n))}.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="folder that contains ccsds123_i2_hlm (your repository root: .)")
    ap.add_argument("--images", nargs="+", help="files or folders (.nc or raw)")
    ap.add_argument("--out", default="quant_results")
    ap.add_argument("--stages", nargs="+", choices=["quicklook", "pilot", "grid", "match"], default=["pilot", "grid", "match"])
    ap.add_argument("--captures", nargs="+", default=["lisbon", "bangladesh", "santarem"],
                    help="development captures, by name or name prefix (default: lisbon bangladesh santarem)")
    ap.add_argument("--pilot-captures", nargs="+", default=["lisbon", "bangladesh"])
    ap.add_argument("--pilot-profiles", nargs="+", default=["LL", "A3", "R32", "A3_R32"])
    ap.add_argument("--abs", type=int, nargs="+", default=[1, 3, 7, 15], help="absolute-only A* values")
    ap.add_argument("--rel", type=int, nargs="+", default=[16, 32, 64, 128, 256], help="relative-only R* values")
    ap.add_argument("--both-abs", type=int, nargs="+", default=[3, 7, 15], help="A* of the absolute+relative profiles")
    ap.add_argument("--both-rel", type=int, nargs="+", default=[32, 128], help="R* of the absolute+relative profiles")
    ap.add_argument("--anchors", type=int, nargs="+", default=[3, 7], help="absolute-only anchors for equal-rate matching")
    ap.add_argument("--match-cap", type=int, nargs="+", default=[15],
                    help="absolute cap A* of the absolute+relative runs searched for the same rate (default 15)")
    ap.add_argument("--match-tol", type=float, default=0.02, help="relative rate tolerance (default 0.02 = 2 %%)")
    ap.add_argument("--windows", help="JSON with extra analysis windows per capture, e.g. {\"lisbon\": {\"C1\": [y0, x0]}}")
    ap.add_argument("--window-size", type=int, default=256)
    ap.add_argument("--masks", help="folder with <capture>__<label>.npy boolean masks (lines x pixels)")
    ap.add_argument("--sam-bands", help="Z0:Z1 of the coded bands used for the spectral angle (default all)")
    ap.add_argument("--vis-range", type=float, nargs=2, default=[400, 800], help="wavelength range (nm) scored separately")
    ap.add_argument("--display-bands", type=int, nargs="+", help="band indices for maps (default nearest 445, 555, 670 nm)")
    ap.add_argument("--band-profiles", nargs="+", default=["A3", "A7", "R32", "R128"], help="profiles in per_band.png")
    ap.add_argument("--save-recon", choices=["none", "pilot", "all"], default="pilot",
                    help="keep decoded cubes and compressed files (default: the pilot runs)")
    ap.add_argument("--refresh", action="store_true", help="redo every run (e.g. after adding windows or masks)")
    ap.add_argument("--ignore-pilot-checks", action="store_true", help="continue to the grid even if a pilot check fails")
    ap.add_argument("--crop", help="region Y0:Y1,X0:X1 (default: the full image, as the plan says)")
    ap.add_argument("--center-crop", help="region HxW")
    ap.add_argument("--bands", help="Z0:Z1")
    ap.add_argument("--theta", type=int, default=3)
    ap.add_argument("--phi", type=int, default=4)
    ap.add_argument("--psi", type=int, help="default 2^Theta - 1 (0 when lossless)")
    ap.add_argument("--vmin", type=int, default=-1)
    ap.add_argument("--vmax", type=int, default=3)
    ap.add_argument("--tinc", type=int, default=2**6)
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--local-sum", default="wide-neighbor", choices=list(LS_ALIASES))
    ap.add_argument("--mode", default="full", choices=["full", "reduced"])
    ap.add_argument("--omega", type=int, default=19)
    ap.add_argument("--register", type=int, default=64)
    ap.add_argument("--dynamic-range", type=int, default=16)
    ap.add_argument("--D-A", dest="D_A", type=int, default=5, help="absolute error limit field width (default 5)")
    ap.add_argument("--D-R", dest="D_R", type=int, default=9, help="relative error limit field width (default 9)")
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--engine", choices=["auto", "fast"], default="auto",
                    help="auto needs Numba; 'fast' also runs without it (plain Python, only for tiny tests)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true",
                    help="first check the fast engine against the unmodified model on 16x16 crops: bitstream, "
                         "decoded samples, m, which limit binds and predicted values")
    ap.add_argument("--pdf", action="store_true", help="also save each figure as PDF")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        report(out, args.pdf)
        print(f"Plots and summary: {out}")
        return
    if not args.model_dir or not args.images:
        ap.error("--model-dir and --images are required (unless --plot-only)")

    q2 = 2**args.theta
    args.psi_lossy = (q2 - 1) if args.psi is None else args.psi
    if not 0 <= args.phi < q2 or not 0 <= args.psi_lossy < q2:
        ap.error(f"phi and psi must be in 0..{q2 - 1} for Theta={args.theta}")
    if not -6 <= args.vmin <= args.vmax <= 9:
        ap.error("need -6 <= vmin <= vmax <= 9")
    if args.tinc not in [2**k for k in range(4, 12)]:
        ap.error("--tinc must be a power of two from 16 to 2048")
    args.local_sum = LS_ALIASES[args.local_sum]
    args.mode = args.mode.upper()
    args.D = args.dynamic_range
    amax, rmax = 2**args.D_A - 1, 2**args.D_R - 1
    grid = [(0, 0)] + [(a, 0) for a in sorted(set(args.abs))] + [(0, r) for r in sorted(set(args.rel))] + \
           [(a, r) for a in sorted(set(args.both_abs)) for r in sorted(set(args.both_rel))]
    try:
        pilot_profiles = [parse_profile(p) for p in args.pilot_profiles]
    except ValueError as e:
        ap.error(str(e))
    for a, r in grid + pilot_profiles + [(a, 0) for a in args.anchors] + [(c, 1) for c in args.match_cap]:
        if not (0 <= a <= amax and 0 <= r <= rmax):
            ap.error(f"A*={a}, R*={r} do not fit D_A={args.D_A} / D_R={args.D_R} bits (max {amax} / {rmax})")
    if args.engine == "auto":
        try:
            import numba  # noqa: F401
        except ImportError:
            if not args.dry_run:
                sys.exit("This study needs Numba (pip install numba). --engine fast runs without it, but is far too slow "
                         "for whole images.")
    ps.NC_OPTS.update(var=args.nc_var, axes=args.nc_axes)
    if not args.dry_run:
        import fast_engine
        if getattr(fast_engine, "VERSION", 1) < 4:
            sys.exit(f"{fast_engine.__file__} is an older version. Replace it with the fast_engine.py that came with "
                     "this script (version 4: decoded cube and error-limit statistics).")

    # images, regions
    paths = ps.collect_images(args.images)
    imgs = {}
    extra_w = json.loads(Path(args.windows).read_text()) if args.windows else {}
    for path in paths:
        name, _, nz, ny, nx = ps.parse_image_name(path)
        c = ps.resolve_crop(args, ny, nx, nz)
        Y, X, Z = c[1] - c[0], c[3] - c[2], c[5] - c[4]
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl[c[4]:c[5]]] if wl is not None and len(wl) == nz else None
        win = {"C0": window_box(Y, X, args.window_size)}
        for key, ws in extra_w.items():
            if match_prefix(name, [key]):
                for wn, spec in ws.items():
                    if wn == "C0":
                        continue
                    y0, x0 = spec[0], spec[1]
                    h, w = (spec[2], spec[3]) if len(spec) >= 4 else (None, None)
                    win[wn] = window_box(Y, X, args.window_size, y0, x0, h, w)
        masks = {}
        if args.masks:
            for mp in sorted(Path(args.masks).glob("*__*.npy")):
                cap, label = mp.stem.split("__", 1)
                if match_prefix(name, [cap]):
                    masks[label] = str(mp.resolve())
        if args.sam_bands:
            a, b = ps.parse_slice(args.sam_bands, Z, "SAM band")
            sam_b = list(range(a, b))
        else:
            sam_b = list(range(Z))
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
    names = sorted(imgs)

    def pick(prefixes, what):
        sel = [n for n in names if match_prefix(n, prefixes)]
        miss = [p for p in prefixes if not any(match_prefix(n, [p]) for n in names)]
        if miss:
            sys.exit(f"{what}: no image matches {', '.join(miss)}. Images: {', '.join(names)}")
        return sel

    captures = pick(args.captures, "--captures")
    pilot_caps = pick(args.pilot_captures, "--pilot-captures")
    held = [n for n in captures + pilot_caps if match_prefix(n, HELD_OUT)]
    profile = {k: getattr(args, k) for k in PROFILE}
    reference_applies = all(profile[k] == v for k, v in HYPSO_PROFILE.items())
    metric_cfg = {n: {k: imgs[n][k] for k in ("windows", "masks", "sam_bands", "vis_bands", "display_bands")} for n in names}
    sp = out / "settings.json"
    old = json.loads(sp.read_text()) if sp.exists() else None
    if old and old["profile"] != profile:
        diff = ", ".join(f"{k}: {old['profile'].get(k)} -> {v}" for k, v in profile.items() if old["profile"].get(k) != v)
        raise SystemExit(f"{out} holds results for another predictor profile ({diff}). Use another --out.")
    if old and not args.refresh:
        changed = [n for n in names if n in old.get("metrics", {}) and old["metrics"][n] != json.loads(json.dumps(metric_cfg[n]))]
        if changed:
            raise SystemExit(f"Windows, masks or band choices changed for {', '.join(short(n) for n in changed)} since the "
                             f"results in {out} were made. Rerun with --refresh to recompute every run (each is one "
                             "full encode), or use another --out.")
    settings = {"profile": profile, "reference_applies": reference_applies,
                "images": {**(old or {}).get("images", {}), **{n: {k: imgs[n][k] for k in ("path", "crop", "ny", "nx", "nz", "wavelengths")} for n in names}},
                "metrics": {**(old or {}).get("metrics", {}), **metric_cfg},
                "captures": captures, "pilot_captures": pilot_caps, "grid": grid, "pilot_profiles": pilot_profiles,
                "anchors": args.anchors, "match_cap": args.match_cap, "match_tol": args.match_tol,
                "band_profiles": args.band_profiles}

    def job(n, A, R, stage):
        im = imgs[n]
        save = args.save_recon == "all" or (args.save_recon == "pilot" and stage == "pilot")
        return {"path": im["path"], "image": n, "crop": im["crop"], "crop_t": im["c"], "A": int(A), "R": int(R),
                "rid": run_id(n, im["crop"], profile_name(A, R)), "stage": stage, "save_recon": save, "out": str(out),
                "wavelengths": im["wavelengths"], "windows": im["windows"], "masks": im["masks"],
                "sam_bands": im["sam_bands"], "vis_bands": im["vis_bands"], "display_bands": im["display_bands"],
                "psnr_bits": args.psnr_bits, **profile}

    pilot_jobs = [job(n, a, r, "pilot") for n in pilot_caps for a, r in pilot_profiles] if "pilot" in args.stages else []
    grid_jobs = [job(n, a, r, "grid") for n in captures for a, r in grid] if "grid" in args.stages else []

    # report the plan
    print(f"Predictor: P={args.P}, {ps.SHORT[args.local_sum]}, {args.mode.lower()}, Ω={args.omega}, register {args.register}, "
          f"D={args.D}, Θ={args.theta}, φ={args.phi}, ψ={args.psi_lossy} (0 lossless), ν={args.vmin}..{args.vmax}, "
          f"t_inc={args.tinc}, D_A={args.D_A}, D_R={args.D_R}")
    print(f"Grid ({len(grid)} profiles): " + " ".join(profile_name(a, r) for a, r in grid))
    print(f"Pilot: {' '.join(profile_name(a, r) for a, r in pilot_profiles)} on {', '.join(short(n) for n in pilot_caps)}")
    for n in sorted(set(captures + pilot_caps)):
        im = imgs[n]
        print(f"  {n}: {im['crop']} ({im['ny']} x {im['nx']} x {im['nz']}, {im['ny'] * im['nx'] * im['nz'] / 1e6:.1f} M samples); "
              f"windows {', '.join(f'{k} {v}' for k, v in im['windows'].items())}"
              + (f"; masks {', '.join(im['masks'])}" if im["masks"] else "")
              + ("; wavelengths found" if im["wavelengths"] else "; no wavelengths (band numbers used)"))
    others = [n for n in names if n not in captures and n not in pilot_caps]
    if others:
        print(f"  not used in Stage A: {', '.join(short(n) for n in others)}")
    if held:
        print(f"  NOTE: {', '.join(short(n) for n in held)} is held out (or HYPSO-2) in the plan; keep it out of Stage A "
              "unless you mean to.")
    if args.crop or args.center_crop or args.bands:
        print("  NOTE: the plan encodes full native cubes; a crop restarts predictor and coder state and can rank "
              "settings differently.")
    if not reference_applies:
        print("  NOTE: predictor profile differs from the earlier full-image runs: the regression check is skipped.")
    done = read_csv(out / "results.csv", KEY) if not args.refresh else {}
    unique = {key_of({**j, "profile": profile_name(j["A"], j["R"])}): j for j in pilot_jobs + grid_jobs}
    todo = [k for k in unique if k not in done]
    per_run = {n: imgs[n]["ny"] * imgs[n]["nx"] * imgs[n]["nz"] * (1 / THROUGHPUT + 1 / METRIC_RATE) + 2 for n in names}
    n_match = len(captures) * len(args.anchors) * (1 + len(args.match_cap)) if "match" in args.stages else 0
    cpu = sum(per_run[unique[k]["image"]] for k in todo)
    workers = args.workers or os.cpu_count() or 1
    biggest = max(imgs[n]["ny"] * imgs[n]["nx"] * imgs[n]["nz"] for n in set(captures + pilot_caps))
    try:
        import psutil
        per = biggest * 2 * 2 * 2 / 2**20 + 700  # two cached cubes + decoded cube + metric chunks + Numba
        workers = min(workers, max(1, int(0.8 * psutil.virtual_memory().available / 2**20 // per)))
    except ImportError:
        pass
    if os.name == "nt":
        workers = min(workers, 61)
    workers = max(1, workers)
    print(f"Runs: pilot {len(pilot_jobs)}, grid {len(grid_jobs)} (pilot runs count once), {len(todo)} to do, "
          f"{len(unique) - len(todo)} cached")
    if n_match:
        print(f"Equal-rate searches: {n_match} (each about 6-10 full encodes, run after the grid)")
    print(f"Rough CPU time for the pilot and grid runs: {cpu / 60:.0f} min ({cpu / 60 / workers:.1f} min on {workers} workers)"
          + (f"; matching adds about {n_match * 8 * max(per_run.values()) / 60:.0f} CPU min" if n_match else ""))
    if args.dry_run:
        return
    if args.refresh:
        for f in ("results.csv", "regions.csv", "matches.csv"):
            p = out / f
            if p.exists():
                p.replace(out / (f + ".bak"))
        print("  --refresh: old results kept as *.csv.bak")
    sp.write_text(json.dumps(settings, indent=1))
    for sub in ("bands", "detail", "windows", "recon", "streams"):
        (out / sub).mkdir(exist_ok=True)

    if "quicklook" in args.stages:
        print("\nQuicklooks:")
        quicklook(out, {n: imgs[n] for n in sorted(set(captures + pilot_caps))}, args.pdf)
        if args.stages == ["quicklook"]:
            return

    rows = read_csv(out / "results.csv", KEY)
    t0 = time.time()

    def store(res):
        row = res["row"]
        k = key_of(row)
        if k not in rows:
            rows[k] = row
            append_csv(out / "results.csv", FIELDS, row)
            for rr in res["regions"]:
                append_csv(out / "regions.csv", REGION_FIELDS, rr)

    def run_many(jobs, label):
        missing = [j for j in jobs if key_of({**j, "profile": profile_name(j["A"], j["R"])}) not in rows]
        if not missing:
            print(f"\n{label}: all {len(jobs)} runs cached")
            return
        missing.sort(key=lambda j: (j["image"], j["A"], j["R"]))  # same image together: workers reuse the cube
        print(f"\n{label}: {len(missing)} run(s) to do ({len(jobs) - len(missing)} cached)")
        pending = {pool.submit(run_job, j): j for j in missing}
        done_n = 0
        while pending:
            fin, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in fin:
                jb = pending.pop(fut)
                try:
                    res = fut.result()
                except Exception as exc:
                    print(f"  FAILED {short(jb['image'])} {profile_name(jb['A'], jb['R'])}: {exc}")
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit("Stopped. Fix the problem and rerun the same command to resume.")
                store(res)
                done_n += 1
                r = res["row"]
                print(f"  [{done_n}/{len(missing)}, {(time.time() - t0) / 60:.1f} min] {short(jb['image']):<10} "
                      f"{r['profile']:<8} {float(r['bps']):.4f} bps  RMSE {float(r['rmse']):.3f}  max|e| {r['max_abs_err']}  "
                      f"m=0 {100 * float(r['frac_m0']):.1f} %  ({r['seconds']} s)")

    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker,
                             initargs=(args.model_dir, dict(ps.NC_OPTS))) as pool:
        if args.verify:
            vj = []
            vprof = sorted(set(pilot_profiles + [(min(15, amax), min(128, rmax)), (0, min(256, rmax)), (min(7, amax), 0)]))
            for n in sorted(set(pilot_caps)):
                im = imgs[n]
                h, w = min(16, im["ny"]), min(16, im["nx"])
                y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w) // 2
                for a, r in vprof:
                    vj.append({**job(n, a, r, "verify"), "crop_t": (y0, y0 + h, x0, x0 + w, im["c"][4], im["c"][5])})
            print(f"\nVerifying the fast engine against the unmodified model: {len(vj)} runs on 16x16 crops "
                  "(bitstream, decoded samples, m, binding limit, predicted values) ...")
            res = list(pool.map(verify_job, vj))
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            bad = [r for r in res if not r["identical"]]
            if bad:
                for r in bad:
                    print(f"  MISMATCH: {short(r['image'])} {r['profile']}: {r['detail']}")
                sys.exit("Verification failed - not running the study.")
            print("  all identical to the reference model.")

        if pilot_jobs:
            run_many(pilot_jobs, "Pilot")
            print("\nPilot checks:")
            fails = []
            for j in pilot_jobs:
                r = rows.get(key_of({**j, "profile": profile_name(j["A"], j["R"])}))
                if r is None:
                    continue
                for c, ok, t in pilot_checks(r, reference_applies):
                    flag = {True: "ok  ", False: "FAIL", None: "--  "}[ok]
                    print(f"  {flag} {short(r['image']):<10} {r['profile']:<8} {c:<11} {t}")
                    if ok is False:
                        fails.append((r["image"], r["profile"], c))
                if int(r["A"]) > 0 and int(r["R"]) > 0:
                    print(f"       {short(r['image']):<10} {r['profile']:<8} binds: relative {100 * float(r['frac_rel_tighter']):.1f} %, "
                          f"absolute {100 * float(r['frac_abs_tighter']):.1f} %, tie {100 * float(r['frac_tie']):.1f} %")
                if int(r["R"]) > 0:
                    print(f"       {short(r['image']):<10} {r['profile']:<8} m = 0 for {100 * float(r['frac_m0']):.1f} % of samples, "
                          f"mean m {float(r['m_mean']):.2f}, max m {r['m_max']}")
            report(out, args.pdf)
            print(f"  relative-limit table and figures: {out / 'quant_summary.md'}, {out / 'pilot_relative_limits.png'}")
            if fails and not args.ignore_pilot_checks:
                sys.exit(f"{len(fails)} pilot check(s) failed: find the cause before the grid "
                         "(or rerun with --ignore-pilot-checks).")

        if grid_jobs:
            run_many(grid_jobs, "Grid")

        if "match" in args.stages:
            mpath = out / "matches.csv"
            mrows = read_csv(mpath, ["image", "anchor", "mode", "cap"])
            # anchors must exist
            anchor_jobs = [job(n, a, 0, "grid") for n in captures for a in args.anchors]
            run_many(anchor_jobs, "Anchors")
            searches = []
            for n in captures:
                for a in args.anchors:
                    T = float(rows[key_of({"image": n, "crop": imgs[n]["crop"], "profile": profile_name(a, 0), "A": a, "R": 0})]["bps"])
                    for mode, cap in [("rel", 0)] + [("both", c) for c in args.match_cap]:
                        if (n, str(a), mode, str(cap)) in mrows:
                            continue
                        known = {int(r["R"]): float(r["bps"]) for r in rows.values()
                                 if r["image"] == n and int(r["A"]) == cap and int(r["R"]) > 0}
                        searches.append({"base": job(n, cap, 1, "match"), "A_fixed": cap, "target": T, "known": known,
                                         "Rmax": rmax, "tol": args.match_tol, "anchor": a, "mode": mode, "cap": cap})
            if searches:
                print(f"\nEqual-rate searches: {len(searches)} to do")
                pending = {pool.submit(search_job, s): s for s in searches}
                while pending:
                    fin, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in fin:
                        s = pending.pop(fut)
                        try:
                            res = fut.result()
                        except Exception as exc:
                            print(f"  FAILED search {short(s['base']['image'])} A{s['anchor']} {s['mode']}: {exc}")
                            pool.shutdown(wait=False, cancel_futures=True)
                            sys.exit("Stopped. Fix the problem and rerun the same command to resume.")
                        for rres in res["results"]:
                            store(rres)
                        m = res["match"]
                        n = s["base"]["image"]
                        mr = {"image": n, "crop": imgs[n]["crop"], "anchor": s["anchor"], "anchor_bps": round(s["target"], 6),
                              "mode": s["mode"], "cap": s["cap"], "R": m["R"], "profile": profile_name(s["cap"], m["R"]),
                              "bps": round(m["bps"], 6), "mismatch_pct": round(m["mismatch_pct"], 4), "matched": m["matched"],
                              "probes": m["probes"], "status": m["status"]}
                        append_csv(mpath, MATCH_FIELDS, mr)
                        what = "relative only" if s["mode"] == "rel" else f"A*={s['cap']} + R*"
                        print(f"  {short(n):<10} A{s['anchor']} rate {s['target']:.4f}: {what:<14} R*={m['R']:<4} "
                              f"{m['bps']:.4f} bps ({m['mismatch_pct']:+.2f} %, {m['probes']} new encodes)"
                              + ("" if m["status"] == "ok" else f"  [{m['status']}]"))
            else:
                print("\nEqual-rate searches: all cached")
    report(out, args.pdf)
    print(f"\nResults: {out / 'results.csv'}\nPlots and summary: {out}")


if __name__ == "__main__":
    main()
