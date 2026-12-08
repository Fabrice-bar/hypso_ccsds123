#!/usr/bin/env python3
"""
Segmentation and custom weight initialisation on HYPSO-1 images.
Extends CCSDS Green Book 120.2-G-2, sec. 4.2.6 (Figures 4-20 to 4-23) and the
segmentation example of sec. 5.

Question
--------
If a capture is cut into independent segments of H lines (each one a complete
compressed image with its own header, so a lost packet only ruins one segment),
every segment restarts the predictor from its default weights. How much does that
cost as H shrinks, and how much do custom initial weights win back?

Initialisation methods (--methods; every segment of an image uses the same method)
-------------------------------------------------------------------------------
default       every segment starts from the standard default weights (nu_min = --vmin).
prev          segment 1 default; every later segment starts from the final weights of
              the segment before it. The table goes into that segment's header
              (Q bits per weight, counted), so each segment stays decodable on its own.
mission       every segment starts from a fixed mission table: the average final
              weights of the OTHER images (leave-one-out), each trained on its whole
              image. Known to both sides, so it is left out of the header (cost 0);
              --table-in-header counts it.
mission+prev  segment 1 from the mission table, later segments as prev.
oracle        every segment starts from the test image's OWN whole-image final weights.
              Not usable in practice (the weights come from the image being compressed);
              it is the ceiling: no initial weights can do much better.
from:NAME     (--from NAME) every segment starts from image NAME's final weights.

Custom-initialised segments use nu_min from --custom-vmin (default -1 and nu_max:
with good starting weights there should be no need for the fast-learning phase,
the Green Book found nu_min = nu_max best). Q from --q (default floor(Omega/2)).

Stages (--stages, default all three)
------------------------------------
train     Compress every image whole with default weights (this is also the
          unsegmented reference) and save its final weights; also its top and bottom
          halves, to compare how much the weights differ within one scene with how
          much they differ between scenes.
segment   For every image, A*, segment height H (--heights, plus the whole image) and
          method: compress the image as ceil(lines / H) separate segments.
          Rate = all segments' bits (each with its own header and word padding) / samples.
transfer  Every image's whole-image final weights used to start a whole OTHER image
          (all ordered pairs), plus each image's own weights and the leave-one-out mean.
          --transfer-heights adds segmented versions.

Default predictor profile = the HYPSO profile from the adaptation studies:
P = 3, wide neighbor, full, Omega = 19, D = 16, Theta = 3, phi = 4, psi = 7 (0 when
lossless), nu_min = -1, nu_max = 3, t_inc = 2^6, hybrid coder, BIL; A* = 0, 3, 20.

Needs p_sweep.py and fast_engine.py version 3 (both come with this script) in the
same folder, and Numba.

Examples (from the repository root)
    python tools/p_sweep/segment_sweep.py --model-dir . --images data --dry-run
    python tools/p_sweep/segment_sweep.py --model-dir . --images data --verify --out results/segment
    python tools/p_sweep/segment_sweep.py --model-dir . --images data --stages train transfer --out results/segment
    python tools/p_sweep/segment_sweep.py --model-dir . --images data --from lisbon --out results/segment
    python tools/p_sweep/segment_sweep.py --plot-only --out results/segment

Outputs in --out
    results.csv          one row per compressed image (all its segments); the cache - rerun to resume
    weights/*.npy        final weights per image, A* and part (full / top / bottom)
    lines/*.npy          bits per line of whole-image runs;  segbits/*.npy  bits per segment
    settings.json        predictor profile of this folder (a different profile needs another --out)
    seg_cost.png/.pdf, seg_cost_images.png/.pdf, startup_profile.png/.pdf,
    transfer_matrix.png/.pdf, weights.png/.pdf, seg_q.png/.pdf (if several Q),
    segment_summary.md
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
PROFILE = ["theta", "phi", "psi_lossy", "vmin", "vmax", "tinc", "P", "local_sum", "mode", "omega", "D", "R"]
KEY = ["image", "crop", "A", "R", "H", "method", "src", "vmin_c", "Q", "in_header",
       "theta", "phi", "psi", "vmin", "vmax", "tinc", "P", "local_sum", "mode", "omega", "D"]
FIELDS = KEY + ["n_segments", "ny", "nx", "nz", "header_bits", "total_bits", "bps",
                "max_abs_err", "mse", "psnr_db", "snr_db", "seconds"]
METHODS = ["default", "prev", "mission", "mission+prev", "oracle"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#d63031", "#6c5ce7", "#636e72"]
METHOD_COLOR = {"default": "#191919", "prev": COLORS[1], "mission": COLORS[2], "mission+prev": COLORS[3],
                "oracle": COLORS[4]}
FROM_COLORS = [COLORS[0], COLORS[5], COLORS[6], COLORS[7]]
LINESTYLES = ["-", "--", ":", "-."]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
THROUGHPUT = 7.5e6  # samples/s per worker, fast engine (rough)
SEG_OVERHEAD = 0.03  # s per segment for header and constants (rough)


def key_of(d):
    return tuple(str(d[k]) for k in KEY)


def khash(key):
    return hashlib.sha1("|".join(key).encode()).hexdigest()[:16]


def safe(s):
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in str(s))


def quantise(w, q, omega):
    """Trained weights -> Q-bit table Lambda. The decoder rebuilds
    2^(Omega+3-Q) * Lambda + 2^(Omega+2-Q) - 1, the middle of the quantisation step."""
    step = np.int64(1) << (omega + 3 - q)
    lam = np.floor_divide(np.asarray(w, dtype=np.int64), step)
    return np.clip(lam, -(2 ** (q - 1)), 2 ** (q - 1) - 1)


def h_label(H):
    return "full" if int(H) == 0 else str(int(H))


def series_name(method, src, vmin_c, show_vmin=True):
    name = f"from {src}" if method == "from" else method
    return name if method == "default" or not show_vmin else f"{name}, ν_min={vmin_c}"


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


def run_job(job):
    """Compress one image as consecutive segments of H lines (H = 0: the whole image)."""
    t0 = time.perf_counter()
    cube, signed = _cube(job["path"], job["crop_t"])
    D = job["D"]
    lo, hi = (-(2 ** (D - 1)), 2 ** (D - 1) - 1) if signed else (0, 2**D - 1)
    if cube.min() < lo or cube.max() > hi:
        raise ValueError(f"{job['image']}: sample values {cube.min()}..{cube.max()} do not fit D={D} bits")
    if "rows" in job:  # a part of the region (top / bottom half)
        cube = cube[job["rows"][0]:job["rows"][1]]
    Y = cube.shape[0]
    H = int(job["H"]) or Y
    segs = [(y0, min(y0 + H, Y)) for y0 in range(0, Y, H)]
    base = {"nu_min": job["vmin"], "nu_max": job["vmax"], "t_inc": job["tinc"], "omega": job["omega"],
            "theta": job["theta"], "phi": job["phi"], "psi": job["psi"]}
    args = (signed, job["P"], job["local_sum"], job["mode"], (job["A"], job["R"]), D)
    word = 8 * ps.VORHAUG["word_bytes"]
    m, q, om = job["method"], int(job["Q"]), job["omega"]
    total = hb_sum = 0
    sse = ss2 = 0.0
    maxe = n = 0
    seg_bits, prev_w, line_bits = [], None, None
    for k, (y0, y1) in enumerate(segs):
        ov = dict(base)
        init, inh = None, True
        if m == "default" or (m == "prev" and k == 0):
            pass
        elif m == "prev" or (m == "mission+prev" and k > 0):
            init, inh = prev_w, True
        else:  # mission, oracle, from, and the first segment of mission+prev
            init, inh = job["table_w"], bool(int(job["in_header"]))
        if init is not None:
            ov.update(nu_min=job["vmin_c"], weight_init_table=quantise(init, q, om), weight_init_q=q,
                      weight_init_in_header=inh)
        hb, body, _, st = ps.compress_bits(cube[y0:y1], *args, engine="fast", overrides=ov)
        bits = hb + body
        bits += (word - bits % word) % word
        total += bits
        hb_sum += hb
        seg_bits.append(bits)
        sse += st["sse"]
        ss2 += st["sum_sq"]
        n += st["n"]
        maxe = max(maxe, st["max_abs_err"])
        prev_w = st["final_weights"]
        if len(segs) == 1:
            line_bits = np.diff(np.concatenate([[0], st["line_end_bits"]]))
    ny, nx, nz = cube.shape
    row = {**{k: job[k] for k in KEY}, "n_segments": len(segs), "ny": ny, "nx": nx, "nz": nz,
           "header_bits": hb_sum, "total_bits": total, "bps": total / (ny * nx * nz),
           **ps.distortion_fields({"sse": sse, "sum_sq": ss2, "n": n, "max_abs_err": maxe}, job["psnr_bits"]),
           "seconds": round(time.perf_counter() - t0, 1)}
    return {"row": row, "seg_bits": np.array(seg_bits, dtype=np.int64), "line_bits": line_bits,
            "final_weights": prev_w if job.get("want_weights") else None, "job": {k: job[k] for k in ("image", "A", "part")
                                                                                   if k in job}}


def verify_job(job):
    """Fast engine vs the unmodified model on a small crop, with a custom weight table."""
    cube, signed = ps.load_cube(job["path"], job["crop_t"], native=True)
    ov = {"nu_min": job["vmin_c"], "nu_max": job["vmax"], "t_inc": 16, "omega": job["omega"], "theta": job["theta"],
          "phi": job["phi"], "psi": job["psi"], "weight_init_table": job["lam"], "weight_init_q": job["Q"],
          "weight_init_in_header": job["in_header"]}
    args = (signed, job["P"], job["local_sum"], job["mode"], (job["A"], job["R"]), job["D"])
    import fast_engine
    hb, nb, packed, st = ps.compress_bits(cube, *args, engine="fast", overrides=ov)
    hb2, nr, ref, _ = ps.compress_bits(cube.astype(np.int64), *args, lean=False, engine="model", overrides=ov)
    M = ps._M
    h = ps.make_header(*cube.shape, signed, job["P"], job["local_sum"], job["mode"], (job["A"], job["R"]), job["D"], ov)
    with ps._silenced():
        p = M["pred"].Predictor(h, M["const"].ImageConstants(h), cube.astype(np.int64))
        p.run_predictor()
    same_w = np.array_equal(st["final_weights"], np.asarray(p.weight_vector[-1, -1], dtype=np.int64))
    ok = hb == hb2 and nb == nr and fast_engine.bits_to01(packed, nb) == ref.to01() and same_w
    return {"image": job["image"], "A": job["A"], "Q": job["Q"], "in_header": job["in_header"], "identical": ok}


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------


def load_rows(out):
    rows = {}
    p = out / "results.csv"
    if p.exists() and p.stat().st_size:
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            if any(k not in (rd.fieldnames or []) for k in KEY + ["total_bits"]):
                raise SystemExit(f"{p} was not written by this script. Use another --out folder. Nothing was changed.")
            for r in rd:
                rows[key_of(r)] = r
    return rows


def weights_path(out, image, crop, A, part):
    return out / "weights" / f"{safe(image)}__{safe(crop)}__A{A}__{part}.npy"


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    sp = out / "settings.json"
    if not sp.exists():
        print("Nothing to plot yet.")
        return
    s = json.loads(sp.read_text())
    prof = s["profile"]
    rows = load_rows(out)
    if not rows:
        print("No results yet.")
        return
    images = sorted(s["images"])
    crops = {im: s["images"][im]["crop"] for im in images}
    As = sorted({int(r["A"]) for r in rows.values()})
    setting = (f"P={prof['P']}, {ps.SHORT[prof['local_sum']]}, {ps.SHORT[prof['mode']]}, Ω={prof['omega']}, D={prof['D']}, "
               f"Θ={prof['theta']}, ϕ={prof['phi']}, ψ={prof['psi_lossy']} (0 lossless), ν={prof['vmin']}..{prof['vmax']}, "
               f"t_inc={prof['tinc']}")

    # index: (image, A, H, method, src, vmin_c, Q, in_header) -> row (only this folder's regions)
    idx = {}
    for r in rows.values():
        if r["image"] in crops and r["crop"] == crops[r["image"]]:
            idx[(r["image"], int(r["A"]), int(r["H"]), r["method"], r["src"], int(r["vmin_c"]), int(r["Q"]),
                 int(r["in_header"]))] = r

    def base(im, A):
        return idx.get((im, A, 0, "default", "", int(prof["vmin"]), 0, 1))

    def pct(r, b):
        return 100 * (int(r["total_bits"]) / int(b["total_bits"]) - 1)

    heights = sorted({int(k[2]) for k in idx if k[2] > 0})
    Qs = sorted({k[6] for k in idx if k[6] > 0})
    qs_run = s.get("q") or (Qs or [0])
    q0 = int(prof["omega"]) // 2 if int(prof["omega"]) // 2 in qs_run else qs_run[0]
    inh0 = int(s.get("table_in_header", False))
    vmins = sorted({k[5] for k in idx if k[3] != "default"}, reverse=True)
    ser = [("default", "", int(prof["vmin"]))]
    for m in METHODS[1:]:
        for vc in vmins:
            ser.append((m, "self" if m == "oracle" else ("loo" if m.startswith("mission") else ("prev" if m == "prev" else "")), vc))
    for src in sorted({k[4] for k in idx if k[3] == "from" and k[2] > 0}):
        for vc in vmins:
            ser.append(("from", src, vc))

    def ser_key(im, A, H, m, src, vc):
        if m == "default":
            return (im, A, H, "default", "", vc, 0, 1)
        inh = 1 if m == "prev" else inh0
        return (im, A, H, m, src, vc, q0, inh)

    present = [sv for sv in ser if any(ser_key(im, A, H, *sv) in idx for im in images for A in As for H in heights)]
    from_srcs = sorted({sv[1] for sv in present if sv[0] == "from"})

    def expected(sv):
        """Images a series can have: a from:NAME series never runs on NAME itself."""
        return [im for im in images if not (sv[0] == "from" and im == sv[1])]

    def color(sv):
        return FROM_COLORS[from_srcs.index(sv[1]) % len(FROM_COLORS)] if sv[0] == "from" else METHOD_COLOR[sv[0]]

    def lstyle(sv):
        return "-" if sv[0] == "default" else LINESTYLES[vmins.index(sv[2]) % len(LINESTYLES)]

    def style(ax, xlabel=None, ylabel=None):
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8, color=INK2)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=8, color=INK2)

    def finish(fig, Hin, bottom_in):
        fig.tight_layout(rect=(0, bottom_in / Hin, 1, 1))
        fig.subplots_adjust(top=1 - 0.95 / Hin)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    md = ["# Segmentation and custom weight initialisation", "", setting, "",
          f"Custom tables: Q = {q0} bits per weight; mission / oracle / from tables "
          f"{'in the header (counted)' if inh0 else 'left out of the header (known to both sides, cost 0)'}; "
          "prev tables always in the header. % = change in total bits against the whole image compressed "
          "once with default weights (negative = fewer bits).", ""]
    xs_full = (max(heights) * 2) if heights else 1

    def xpos(H):
        return xs_full if H == 0 else H

    # ---- segmentation cost figure (mean over images) and per-image figure --------------------
    if heights and present:
        for per_image in (False, True):
            rows_f = images if per_image else ["mean"]
            Hin = 2.5 * len(rows_f) + 1.5 if per_image else 3.9
            fig, axes = plt.subplots(len(rows_f), len(As), figsize=(max(7.6, 3.9 * len(As) + 0.3), Hin), squeeze=False)
            for i, who in enumerate(rows_f):
                for j, A in enumerate(As):
                    ax = axes[i, j]
                    ax.axhline(0, color=INK2, linewidth=0.8)
                    for sv in present:
                        xs, ys = [], []
                        for H in heights + [0]:
                            vals = []
                            for im in (expected(sv) if who == "mean" else [who]):
                                r, b = idx.get(ser_key(im, A, H, *sv)), base(im, A)
                                if r is not None and b is not None:
                                    vals.append(pct(r, b))
                            if vals and (who != "mean" or len(vals) == len(expected(sv))):
                                xs.append(xpos(H))
                                ys.append(float(np.mean(vals)))
                        if xs:
                            ax.plot(xs, ys, color=color(sv), linestyle=lstyle(sv), marker="o", markersize=3,
                                    linewidth=1.5 if sv[0] != "default" else 1.8)
                    ax.set_xscale("log", base=2)
                    ax.set_xticks([xpos(H) for H in heights + [0]])
                    ax.set_xticklabels([h_label(H) for H in heights + [0]], fontsize=7)
                    ax.minorticks_off()
                    t = ("lossless (A*=0)" if A == 0 and int(prof["R"]) == 0 else f"A*={A}")
                    ax.set_title(t if who == "mean" else f"{who.split('_')[0]}  {t}", fontsize=9, color=INK, loc="left")
                    style(ax, "segment height (lines)" if i == len(rows_f) - 1 else None,
                          "% bits vs whole image, default" if j == 0 else None)
            handles = [Line2D([], [], color=color(sv), linestyle=lstyle(sv), marker="o", markersize=3, linewidth=1.5,
                              label=series_name(*sv)) for sv in present]
            nleg = math.ceil(len(handles) / 4)
            fig.suptitle(("Cost of cutting the image into segments, and what initial weights win back"
                          + (" (mean over images)" if not per_image else "") + "\n" + setting),
                         x=0.01, ha="left", y=1 - 0.06 / Hin, va="top", fontsize=9, color=INK)
            fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), fontsize=7.5, frameon=False)
            finish(fig, Hin, 0.25 + 0.2 * nleg)
            save(fig, "seg_cost_images" if per_image else "seg_cost")

        # summary tables
        md += ["## 1. Cost of segmentation with default weights (% bits vs whole image)", ""]
        for A in As:
            md += [f"**A\\*={A}**", "", "| Image | whole image bps | " + " | ".join(f"H={H}" for H in heights) + " |",
                   "|---|---|" + "---|" * len(heights)]
            means = {H: [] for H in heights}
            for im in images:
                b = base(im, A)
                if b is None:
                    continue
                cells = []
                for H in heights:
                    r = idx.get((im, A, H, "default", "", int(prof["vmin"]), 0, 1))
                    cells.append("-" if r is None else f"{pct(r, b):+.2f}%")
                    if r is not None:
                        means[H].append(pct(r, b))
                md.append(f"| {im.split('_')[0]} | {float(b['bps']):.4f} | " + " | ".join(cells) + " |")
            md += ["| **mean** | | " + " | ".join(f"{np.mean(v):+.2f}%" if len(v) == len(images) else "-" for v in means.values()) + " |", ""]
        md += ["## 2. All methods, mean over images (% bits vs whole image, default weights)", "",
               "Share recovered = 1 − (method's cost / default's cost) at the same H.", ""]
        for A in As:
            md += [f"**A\\*={A}**", "", "| Method | " + " | ".join(f"H={h_label(H)}" for H in heights + [0]) + " |",
                   "|---|" + "---|" * (len(heights) + 1)]
            for sv in present:
                cells = []
                for H in heights + [0]:
                    vals, dvals = [], []
                    ims = expected(sv)
                    for im in ims:
                        r, b = idx.get(ser_key(im, A, H, *sv)), base(im, A)
                        d = idx.get((im, A, H, "default", "", int(prof["vmin"]), 0, 1))
                        if r is not None and b is not None:
                            vals.append(pct(r, b))
                            if d is not None:
                                dvals.append(pct(d, b))
                    if not ims or len(vals) != len(ims):
                        cells.append("-")
                        continue
                    c = f"{np.mean(vals):+.3f}%"
                    if sv[0] != "default" and H > 0 and len(dvals) == len(ims) and np.mean(dvals) > 0:
                        c += f" ({100 * (1 - np.mean(vals) / np.mean(dvals)):.0f}%)"
                    cells.append(c)
                md.append(f"| {series_name(*sv)} | " + " | ".join(cells) + " |")
            md.append("")
        md += ["Numbers in brackets: share of the segmentation cost recovered. Above 100% means the segmented "
               "image is smaller than the whole image with default weights (the method also removes the whole "
               "image's own start-up cost). `from NAME` rows average over the other images only.", ""]

    # ---- Q sweep figure -----------------------------------------------------------------------
    if len(Qs) > 1:
        cm = [m for m in ("prev", "mission", "oracle") if any(k[3] == m and k[6] > 0 for k in idx)]
        hs = heights + [0]
        ramp = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(hs)))
        Hin = 2.7 * len(cm) + 1.5
        fig, axes = plt.subplots(len(cm), len(As), figsize=(max(7.6, 3.9 * len(As) + 0.3), Hin), squeeze=False)
        vc = vmins[0] if vmins else int(prof["vmax"])
        for i, m in enumerate(cm):
            src = "self" if m == "oracle" else ("loo" if m == "mission" else "prev")
            for j, A in enumerate(As):
                ax = axes[i, j]
                ax.axhline(0, color=INK2, linewidth=0.8)
                for hi_, H in enumerate(hs):
                    ys = []
                    for q in Qs:
                        vals = []
                        for im in images:
                            r = idx.get((im, A, H, m, src, vc, q, 1 if m == "prev" else inh0))
                            b = base(im, A)
                            if r is not None and b is not None:
                                vals.append(pct(r, b))
                        ys.append(np.mean(vals) if len(vals) == len(images) else np.nan)
                    ax.plot(Qs, ys, color=ramp[hi_], marker="o", markersize=3, linewidth=1.5)
                ax.set_title(f"{m}, ν_min={vc}, {'lossless' if A == 0 else f'A*={A}'}", fontsize=9, color=INK, loc="left")
                style(ax, "Q (bits per weight in the table)" if i == len(cm) - 1 else None,
                      "% bits vs whole image, default" if j == 0 else None)
        handles = [Line2D([], [], color=ramp[k], marker="o", markersize=3, linewidth=1.5, label=f"H = {h_label(H)}")
                   for k, H in enumerate(hs)]
        fig.suptitle("Precision of the initial-weight table (mean over images)\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / Hin, va="top", fontsize=9, color=INK)
        fig.legend(handles=handles, loc="lower center", ncol=min(8, len(handles)), fontsize=7.5, frameon=False)
        finish(fig, Hin, 0.45)
        save(fig, "seg_q")

    # ---- start-up profile (whole image: default minus oracle, per line) ------------------------
    oc_v = None
    for vc in vmins:
        if any((im, A, 0, "oracle", "self", vc, q0, inh0) in idx for im in images for A in As):
            oc_v = vc
            break
    if oc_v is not None:
        Hin = 3.6
        fig, axes = plt.subplots(1, len(As), figsize=(max(7.6, 3.9 * len(As) + 0.3), Hin), squeeze=False)
        md += ["## 3. Start-up cost of a whole image", "",
               f"Whole image with its own final weights as the start (oracle, ν_min={oc_v}) against default weights. "
               "This is about the most any initial weights can save on a whole capture.", "",
               "| Image | " + " | ".join(f"A*={A}" for A in As) + " |", "|---|" + "---|" * len(As)]
        cells = {im: [] for im in images}
        for j, A in enumerate(As):
            ax = axes[0, j]
            for ii, im in enumerate(images):
                b = base(im, A)
                o = idx.get((im, A, 0, "oracle", "self", oc_v, q0, inh0))
                if b is None or o is None:
                    cells[im].append("-")
                    continue
                cells[im].append(f"{pct(o, b):+.3f}% ({(int(b['total_bits']) - int(o['total_bits'])) / 8192:.1f} KiB)")
                lb = out / "lines" / f"{khash(key_of(b))}.npy"
                lo_ = out / "lines" / f"{khash(key_of(o))}.npy"
                if lb.exists() and lo_.exists():
                    d = np.load(lb) - np.load(lo_)
                    nshow = min(len(d), 128)
                    ax.plot(np.arange(1, nshow + 1), 100 * np.cumsum(d[:nshow]) / int(b["total_bits"]),
                            color=COLORS[ii % len(COLORS)], linewidth=1.5)
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.set_title("lossless (A*=0)" if A == 0 and int(prof["R"]) == 0 else f"A*={A}", fontsize=9, color=INK, loc="left")
            style(ax, "line", "cumulative extra bits, % of image" if j == 0 else None)
        for im in images:
            md.append(f"| {im.split('_')[0]} | " + " | ".join(cells[im]) + " |")
        md.append("")
        handles = [Line2D([], [], color=COLORS[i % len(COLORS)], linewidth=1.5, label=im.split("_")[0]) for i, im in enumerate(images)]
        fig.suptitle("Where the start-up bits go: default minus oracle start, first 128 lines of the whole image\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / Hin, va="top", fontsize=9, color=INK)
        fig.legend(handles=handles, loc="lower center", ncol=min(7, len(handles)), fontsize=7.5, frameon=False)
        finish(fig, Hin, 0.45)
        save(fig, "startup_profile")

    # ---- transfer matrix --------------------------------------------------------------------
    tv = sorted({k[5] for k in idx if k[3] == "from" and k[2] == 0}, reverse=True)
    if tv:
        srcs = images + ["LOO mean"]
        cmap = LinearSegmentedColormap.from_list("div", ["#257de0", "#ececec", "#f47230"])
        Hin = (0.32 * len(srcs) + 1.4) * len(tv) + 1.3
        fig, axes = plt.subplots(len(tv), len(As), figsize=(max(7.6, max(4.2, 0.62 * len(images) + 2.0) * len(As) + 0.3), Hin), squeeze=False)
        md += ["## 4. Whole image started from another image's final weights (% bits vs default weights)", "",
               "Rows: the image whose final weights are used. Diagonal: the image's own weights (oracle). "
               "LOO mean: average of all other images (the mission table).", ""]
        for i, vc in enumerate(tv):
            for j, A in enumerate(As):
                M_ = np.full((len(srcs), len(images)), np.nan)
                for ci, te in enumerate(images):
                    b = base(te, A)
                    if b is None:
                        continue
                    for ri, so in enumerate(srcs):
                        if so == te:
                            k = (te, A, 0, "oracle", "self", vc, q0, inh0)
                        elif so == "LOO mean":
                            k = (te, A, 0, "mission", "loo", vc, q0, inh0)
                        else:
                            k = (te, A, 0, "from", so, vc, q0, inh0)
                        r = idx.get(k)
                        if r is not None:
                            M_[ri, ci] = pct(r, b)
                ax = axes[i, j]
                lim = np.nanmax(np.abs(M_)) if np.isfinite(M_).any() else 1
                ax.imshow(M_, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
                for ri in range(len(srcs)):
                    for ci in range(len(images)):
                        if np.isfinite(M_[ri, ci]):
                            ax.text(ci, ri, f"{M_[ri, ci]:+.2f}", ha="center", va="center", fontsize=6.5,
                                    color="white" if abs(M_[ri, ci]) > 0.65 * lim else INK)
                ax.set_xticks(range(len(images)))
                ax.set_xticklabels([im.split("_")[0] for im in images], rotation=30, ha="right", fontsize=7)
                ax.set_yticks(range(len(srcs)))
                ax.set_yticklabels([x.split("_")[0] for x in srcs], fontsize=7)
                ax.set_title(f"{'lossless' if A == 0 else f'A*={A}'}, ν_min={vc}", fontsize=9, color=INK, loc="left")
                ax.tick_params(colors=INK2, length=0)
                for side in ax.spines.values():
                    side.set_visible(False)
                if i == len(tv) - 1:
                    ax.set_xlabel("compressed image", fontsize=8, color=INK2)
                if j == 0:
                    ax.set_ylabel("weights taken from", fontsize=8, color=INK2)
                md += [f"**A\\*={A}, ν_min={vc}**", "", "| weights from \\ image | " + " | ".join(im.split("_")[0] for im in images) + " |",
                       "|---|" + "---|" * len(images)]
                for ri, so in enumerate(srcs):
                    md.append(f"| {so.split('_')[0]} | " + " | ".join("-" if not np.isfinite(v) else f"{v:+.3f}%" for v in M_[ri]) + " |")
                md.append("")
        fig.suptitle("Whole image started from another image's final weights: % bits vs default start "
                     "(blue = fewer bits)\n" + setting, x=0.01, ha="left", y=1 - 0.06 / Hin, va="top", fontsize=9, color=INK)
        finish(fig, Hin, 0.1)
        save(fig, "transfer_matrix")

    # ---- weights: what the predictor learned, and how much it differs within / between scenes --
    W = {}
    for im in images:
        for A in As:
            for part in ("full", "top", "bottom"):
                p = weights_path(out, im, crops[im], A, part)
                if p.exists():
                    W[(im, A, part)] = np.load(p)
    if W:
        two_om = 2.0 ** int(prof["omega"])
        off = 3 if prof["mode"] == "FULL" else 0
        A0 = As[0]
        md += ["## 5. Learned weights: within one scene vs between scenes", "",
               "Mean |Δ weight| over all weights of all bands, in units of 1 (weight / 2^Ω). Within = top half vs "
               "bottom half of the same image; between = whole image vs each other whole image (mean).", "",
               "| Image | A* | within scene | between scenes | between / within |", "|---|---|---|---|---|"]
        for A in As:
            for im in images:
                if (im, A, "top") not in W or (im, A, "full") not in W:
                    continue
                wi = np.mean(np.abs(W[(im, A, "top")] - W[(im, A, "bottom")])) / two_om
                others = [np.mean(np.abs(W[(im, A, "full")] - W[(o, A, "full")])) / two_om for o in images
                          if o != im and (o, A, "full") in W and W[(o, A, "full")].shape == W[(im, A, "full")].shape]
                be = np.mean(others) if others else np.nan
                md.append(f"| {im.split('_')[0]} | {A} | {wi:.4f} | {be:.4f} | ×{be / wi:.2f} |" if wi > 0 else
                          f"| {im.split('_')[0]} | {A} | {wi:.4f} | {be:.4f} | - |")
        md.append("")
        Hin = 3.8
        fig, axes = plt.subplots(1, 2, figsize=(10.5, Hin), squeeze=False)
        for ii, im in enumerate(images):
            w = W.get((im, A0, "full"))
            if w is None or w.shape[1] <= off:
                continue
            z0 = int(s["images"][im]["z0"])
            wl = ps.nc_wavelengths(s["images"][im]["path"]) if Path(s["images"][im]["path"]).exists() else None
            x = (np.asarray(wl[z0:z0 + w.shape[0]], dtype=float) if wl is not None and len(wl) >= z0 + w.shape[0]
                 else np.arange(z0, z0 + w.shape[0]))
            nb = w[:, off] / two_om
            nb[0] = np.nan
            axes[0, 0].plot(x, nb, color=COLORS[ii % len(COLORS)], linewidth=1.3)
            if off:
                axes[0, 1].plot(x, np.abs(w[:, :3]).sum(axis=1) / two_om, color=COLORS[ii % len(COLORS)], linewidth=1.3)
        xl = "Wavelength (nm)" if any(ps.nc_wavelengths(s["images"][im]["path"]) is not None
                                      for im in images if Path(s["images"][im]["path"]).exists()) else "Band"
        axes[0, 0].set_title("weight on the nearest previous band (1 = copy it)", fontsize=9, color=INK, loc="left")
        axes[0, 1].set_title("sum of |directional weights|" if off else "(reduced mode: no directional weights)",
                             fontsize=9, color=INK, loc="left")
        style(axes[0, 0], xl, "weight / 2^Ω")
        style(axes[0, 1], xl, None)
        handles = [Line2D([], [], color=COLORS[i % len(COLORS)], linewidth=1.3, label=im.split("_")[0]) for i, im in enumerate(images)]
        fig.suptitle(f"Final weights after a whole image, {'lossless' if A0 == 0 else f'A*={A0}'}\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / Hin, va="top", fontsize=9, color=INK)
        fig.legend(handles=handles, loc="lower center", ncol=min(7, len(handles)), fontsize=7.5, frameon=False)
        finish(fig, Hin, 0.45)
        save(fig, "weights")

    P_, full = int(prof["P"]), prof["mode"] == "FULL"
    zs = [s["images"][im]["nz"] for im in images]
    if zs:
        nw = sum(min(z, P_) + 3 * full for z in range(zs[0]))
        md += ["## Notes", "", f"A table holds {nw} weights for {zs[0]} bands: {nw * q0} bits at Q = {q0} "
               f"(plus fill to a byte) when it is written into a segment header.", ""]
    (out / "segment_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="folder that contains ccsds123_i2_hlm (your repository root: .)")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--out", default="segment_results")
    ap.add_argument("--stages", nargs="+", choices=["train", "segment", "transfer"], default=["train", "segment", "transfer"])
    ap.add_argument("--crop", help="region Y0:Y1,X0:X1 used for everything (default: whole image)")
    ap.add_argument("--center-crop", help="region HxW (default: whole image)")
    ap.add_argument("--bands", help="Z0:Z1")
    ap.add_argument("--heights", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256],
                    help="segment heights in lines (default 4 8 16 32 64 128 256; the whole image is always added)")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=["default", "prev", "mission", "oracle"])
    ap.add_argument("--from", dest="from_", nargs="+", default=[], metavar="NAME",
                    help="also start every segment from these images' whole-image final weights")
    ap.add_argument("--custom-vmin", type=int, nargs="+", help="nu_min for custom-initialised segments (default: --vmin and --vmax)")
    ap.add_argument("--q", type=int, nargs="+", help="bits per weight in the table (default floor(Omega/2); several = Fig. 4-22 sweep)")
    ap.add_argument("--table-in-header", action="store_true",
                    help="count mission / oracle / from tables in every segment header (default: left out, cost 0)")
    ap.add_argument("--transfer-heights", type=int, nargs="+", default=[0],
                    help="segment heights for the transfer stage (default 0 = whole image only)")
    ap.add_argument("--transfer-from", nargs="+", help="training images for the transfer stage (default all)")
    ap.add_argument("--abs-error", type=int, nargs="+", default=[0, 3, 20])
    ap.add_argument("--rel-error", type=int, default=0)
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
    ap.add_argument("--dynamic-range", type=int, default=16)
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--engine", choices=["auto", "fast"], default="auto",
                    help="auto needs Numba; 'fast' also runs without it (plain Python, only for tiny tests)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true", help="first check the engine against the unmodified model "
                    "with custom weight tables (16x16 crops)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        report(out)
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
    args.custom_vmin = sorted(set(args.custom_vmin or [args.vmin, args.vmax]), reverse=True)
    if any(not -6 <= v <= args.vmax for v in args.custom_vmin):
        ap.error("--custom-vmin values must be in -6..vmax")
    args.q = args.q or [args.omega // 2]
    if any(not 3 <= q <= args.omega + 3 for q in args.q):
        ap.error(f"--q must be in 3..{args.omega + 3}")
    # Q used by --from, the transfer stage and the main figures (the others only enter seg_q.png)
    args.q0 = args.omega // 2 if args.omega // 2 in args.q else args.q[0]
    args.heights = sorted(set(h for h in args.heights if h > 0))
    args.transfer_heights = sorted(set(args.transfer_heights))
    args.local_sum = LS_ALIASES[args.local_sum]
    args.mode = args.mode.upper()
    args.R = args.rel_error
    args.D = args.dynamic_range
    args.abs_error = sorted(set(args.abs_error))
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
        if getattr(fast_engine, "VERSION", 1) < 3:
            sys.exit(f"{fast_engine.__file__} is an older version. Replace it with the fast_engine.py that came with "
                     "this script (version 3: custom weight initialisation).")

    # images and regions
    imgs = {}
    for path in ps.collect_images(args.images):
        name, _, nz, ny, nx = ps.parse_image_name(path)
        c = ps.resolve_crop(args, ny, nx, nz)
        imgs[name] = {"path": str(path), "c": c, "crop": ps.crop_label(c, ny, nx, nz), "ny": c[1] - c[0],
                      "nx": c[3] - c[2], "nz": c[5] - c[4], "z0": c[4]}
    names = sorted(imgs)
    for f in args.from_ + (args.transfer_from or []):
        if f not in imgs:
            ap.error(f"'{f}' is not one of the images: {', '.join(names)}")
    profile = {k: getattr(args, k) for k in PROFILE}
    sp = out / "settings.json"
    old = json.loads(sp.read_text()) if sp.exists() else None
    if old and old["profile"] != profile:
        diff = ", ".join(f"{k}: {old['profile'].get(k)} -> {v}" for k, v in profile.items() if old["profile"].get(k) != v)
        raise SystemExit(f"{out} holds results for another predictor profile ({diff}). Use another --out.")
    settings = {"profile": profile,
                "images": {**(old or {}).get("images", {}), **{n: {k: imgs[n][k] for k in ("path", "crop", "nz", "z0")} for n in names}},
                "q": args.q, "table_in_header": args.table_in_header}

    def job(image, A, H, method, src="", vmin_c=None, Q=0, in_header=1, **extra):
        im = imgs[image]
        lossless = (A, args.R) == (0, 0)
        d = {"path": im["path"], "image": image, "crop": im["crop"], "crop_t": im["c"], "A": A, "R": args.R, "H": H,
             "method": method, "src": src, "vmin_c": args.vmin if vmin_c is None else vmin_c, "Q": Q,
             "in_header": int(in_header), "theta": args.theta, "phi": args.phi, "psi": 0 if lossless else args.psi_lossy,
             "vmin": args.vmin, "vmax": args.vmax, "tinc": args.tinc, "P": args.P, "local_sum": args.local_sum,
             "mode": args.mode, "omega": args.omega, "D": args.D, "psnr_bits": args.psnr_bits}
        d.update(extra)
        return d

    inh_t = int(args.table_in_header)
    # plan (tables are attached after training)
    plan = []  # (job dict without table, table spec) ; table spec = None / ("self",) / ("loo",) / ("img", name)
    if "segment" in args.stages:
        for n in names:
            hs = [h for h in args.heights if h < imgs[n]["ny"]] + [0]
            for A in args.abs_error:
                for H in hs:
                    if "default" in args.methods:
                        plan.append((job(n, A, H, "default"), None))
                    for m in args.methods:
                        if m == "default":
                            continue
                        for vc in args.custom_vmin:
                            for q in args.q:
                                if m == "prev":
                                    if H > 0:  # one segment: prev is the same as default
                                        plan.append((job(n, A, H, "prev", "prev", vc, q, 1), None))
                                elif m == "oracle":
                                    plan.append((job(n, A, H, "oracle", "self", vc, q, inh_t), ("self",)))
                                else:
                                    plan.append((job(n, A, H, m, "loo", vc, q, inh_t), ("loo",)))
                        for f in args.from_:
                            if f == n:
                                continue
                            for vc in args.custom_vmin:
                                plan.append((job(n, A, H, "from", f, vc, args.q0, inh_t), ("img", f)))
    if "transfer" in args.stages:
        tf = args.transfer_from or names
        for n in names:
            hs = [h for h in args.transfer_heights if h < imgs[n]["ny"]]
            for A in args.abs_error:
                for H in hs:
                    if H > 0:  # segmented baseline with default weights
                        plan.append((job(n, A, H, "default"), None))
                    for vc in args.custom_vmin:
                        plan.append((job(n, A, H, "oracle", "self", vc, args.q0, inh_t), ("self",)))
                        if len(names) > 1:
                            plan.append((job(n, A, H, "mission", "loo", vc, args.q0, inh_t), ("loo",)))
                        for f in tf:
                            if f != n and imgs[f]["nz"] == imgs[n]["nz"]:
                                plan.append((job(n, A, H, "from", f, vc, args.q0, inh_t), ("img", f)))
    if ("loo",) in [p[1] for p in plan] and len(names) < 2:
        print("mission tables need at least two images: mission runs skipped.")
        plan = [p for p in plan if p[1] != ("loo",)]
    seen, uniq = set(), []
    for jb, spec in plan:
        k = key_of(jb)
        if k not in seen:
            seen.add(k)
            uniq.append((jb, spec))
    plan = uniq
    train = []
    need_train = "train" in args.stages or any(spec is not None for _, spec in plan)
    if need_train:
        for n in names:
            Y = imgs[n]["ny"]
            for A in args.abs_error:
                train.append(job(n, A, 0, "default", want_weights=True, part="full"))
                if "train" in args.stages and Y >= 4:
                    train.append(job(n, A, 0, "default", want_weights=True, part="top", rows=(0, Y // 2)))
                    train.append(job(n, A, 0, "default", want_weights=True, part="bottom", rows=(Y // 2, Y)))

    # report the plan
    print(f"Predictor: P={args.P}, {ps.SHORT[args.local_sum]}, {args.mode.lower()}, Ω={args.omega}, D={args.D}, Θ={args.theta}, "
          f"ϕ={args.phi}, ψ={args.psi_lossy} (0 lossless), ν={args.vmin}..{args.vmax}, t_inc={args.tinc}")
    print(f"A*: {args.abs_error}   heights: {args.heights} + whole image   methods: {' '.join(args.methods)}"
          + (f"   from: {' '.join(args.from_)}" if args.from_ else ""))
    print(f"custom tables: ν_min {args.custom_vmin}, Q {args.q}, mission/oracle/from tables "
          f"{'in the header' if args.table_in_header else 'not in the header'}")
    for n in names:
        im = imgs[n]
        print(f"  {n}: region {im['crop']} ({im['ny']} lines x {im['nx']} x {im['nz']} bands, "
              f"{im['ny'] * im['nx'] * im['nz'] / 1e6:.1f} M samples)")
    cost = 0.0
    for jb, _ in plan:
        im = imgs[jb["image"]]
        nseg = math.ceil(im["ny"] / jb["H"]) if jb["H"] else 1
        cost += im["ny"] * im["nx"] * im["nz"] / THROUGHPUT + nseg * SEG_OVERHEAD
    tcost = sum(imgs[j["image"]]["ny"] * imgs[j["image"]]["nx"] * imgs[j["image"]]["nz"] / THROUGHPUT * (0.5 if "rows" in j else 1)
                for j in train)
    workers = args.workers or os.cpu_count() or 1
    biggest = max(im["ny"] * im["nx"] * im["nz"] for im in imgs.values())
    try:
        import psutil
        per = biggest * 6 / 2**20 + 500
        workers = min(workers, max(1, int(0.8 * psutil.virtual_memory().available / 2**20 // per)))
    except ImportError:
        pass
    if os.name == "nt":
        workers = min(workers, 61)
    workers = max(1, workers)
    print(f"Runs (each compresses a whole region, in segments): training {len(train)}, segment/transfer {len(plan)} "
          f"(cached runs are skipped)")
    print(f"Rough CPU time: training {tcost / 3600:.2f} h, segment/transfer {cost / 3600:.1f} h   workers: {workers}")
    if args.dry_run:
        return
    sp.write_text(json.dumps(settings, indent=1))
    for sub in ("weights", "lines", "segbits"):
        (out / sub).mkdir(exist_ok=True)
    rows = load_rows(out)
    csv_path = out / "results.csv"

    def write_row(row):
        new = not csv_path.exists() or csv_path.stat().st_size == 0
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def store(res, jb):
        row = res["row"]
        k = key_of(row)
        h = khash(k)
        if res["line_bits"] is not None and "rows" not in jb:
            np.save(out / "lines" / f"{h}.npy", res["line_bits"])
        if "rows" not in jb:
            np.save(out / "segbits" / f"{h}.npy", res["seg_bits"])
            if k not in rows:
                rows[k] = row
                write_row(row)
        if res["final_weights"] is not None:
            np.save(weights_path(out, jb["image"], jb["crop"], jb["A"], jb["part"]), res["final_weights"])

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker,
                             initargs=(args.model_dir, dict(ps.NC_OPTS))) as pool:
        if args.verify:
            rng = np.random.default_rng(5)
            vj = []
            for n in names:
                im = imgs[n]
                h, w = min(16, im["ny"]), min(16, im["nx"])
                y0, x0 = im["c"][0] + (im["ny"] - h) // 2, im["c"][2] + (im["nx"] - w) // 2
                c = (y0, y0 + h, x0, x0 + w, im["c"][4], im["c"][5])
                ncw = args.P + 3 * (args.mode == "FULL")
                for A in args.abs_error:
                    for q, inh in ((args.q0, True), (args.q[-1], False)):
                        lam = rng.integers(-(2 ** (q - 1)), 2 ** (q - 1), (im["nz"], ncw))
                        vj.append({**job(n, A, 0, "verify", "", args.custom_vmin[-1], q, inh), "crop_t": c, "lam": lam,
                                   "in_header": inh})
            print(f"\nVerifying the fast engine against the unmodified model with custom weight tables: {len(vj)} runs "
                  "on 16x16 crops ...")
            bad = [r for r in pool.map(verify_job, vj) if not r["identical"]]
            if bad:
                for r in bad:
                    print(f"  MISMATCH: {r['image']} A*={r['A']} Q={r['Q']}")
                sys.exit("Verification failed - not running the study.")
            print("  all bitstreams and final weights identical to the reference model.")

        # training: whole images (and halves) with default weights; keeps the final weights
        todo = [j for j in train if not weights_path(out, j["image"], j["crop"], j["A"], j["part"]).exists()]
        if todo:
            print(f"\nTraining: {len(todo)} run(s) ...")
            futs = {pool.submit(run_job, j): j for j in todo}
            for fut in futs:
                jb = futs[fut]
                res = fut.result()
                store(res, jb)
                print(f"  {jb['image'].split('_')[0]:<10} A*={jb['A']:<3} {jb['part']:<6} "
                      f"{float(res['row']['bps']):.5f} bps  ({res['row']['seconds']} s)")

        # attach tables
        def trained(n, A):
            p = weights_path(out, n, imgs[n]["crop"], A, "full")
            return np.load(p) if p.exists() else None

        ready = []
        for jb, spec in plan:
            if spec is None:
                ready.append(jb)
                continue
            n, A = jb["image"], jb["A"]
            if spec[0] == "self":
                w = trained(n, A)
            elif spec[0] == "img":
                w = trained(spec[1], A)
            else:  # "loo": mean of the other images' final weights
                ws = [trained(o, A) for o in names if o != n and imgs[o]["nz"] == imgs[n]["nz"]]
                ws = [x for x in ws if x is not None]
                w = np.rint(np.mean(ws, axis=0)).astype(np.int64) if ws else None
            if w is None:
                print(f"  no trained weights for {jb['image']} {jb['method']} {jb['src']}: skipped")
                continue
            ready.append({**jb, "table_w": w})
        missing = [j for j in ready if key_of(j) not in rows]
        if missing:
            # long jobs (many short segments) first, so the pool does not end on a straggler
            missing.sort(key=lambda j: -(math.ceil(imgs[j["image"]]["ny"] / j["H"]) if j["H"] else 1))
            print(f"\nSegment and transfer runs: {len(missing)} to do ({len(ready) - len(missing)} cached)")
            pending = {pool.submit(run_job, j): j for j in missing}
            done = 0
            while pending:
                fin, _ = wait(pending, return_when=FIRST_COMPLETED)
                for fut in fin:
                    jb = pending.pop(fut)
                    try:
                        res = fut.result()
                    except Exception as exc:
                        print(f"  FAILED {jb['image']} A*={jb['A']} H={h_label(jb['H'])} {jb['method']}: {exc}")
                        pool.shutdown(wait=False, cancel_futures=True)
                        sys.exit("Stopped. Fix the problem and rerun the same command to resume.")
                    store(res, jb)
                    done += 1
                    r = res["row"]
                    print(f"  [{done}/{len(missing)}, {(time.time() - t0) / 60:.1f} min] {jb['image'].split('_')[0]:<10} "
                          f"A*={jb['A']:<3} H={h_label(jb['H']):<5} {series_name(jb['method'], jb['src'], jb['vmin_c']):<28} "
                          f"Q={jb['Q']:<2} {float(r['bps']):.5f} bps  ({r['n_segments']} segments, {r['seconds']} s)")
    report(out)
    print(f"\nResults: {csv_path}\nPlots and summary: {out}")


if __name__ == "__main__":
    main()
