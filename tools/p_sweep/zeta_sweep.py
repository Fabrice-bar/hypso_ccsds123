#!/usr/bin/env python3
"""
Per-band weight exponent offsets (zeta) on HYPSO-1 images.
Extends CCSDS Green Book 120.2-G-2, sec. 4.2.3 (Table 4-1) to a real hyperspectral
instrument with sample-representative damping and near-lossless compression.

Background
----------
After every sample each weight of band z moves by about
    sign(error) * u * 2^-(rho(t) + zeta),   rho(t) = nu(t) + D - Omega,
where u is a local difference (a spatial high-pass of the band, so its size follows
the band's texture and noise, not its mean level). The global nu_min/nu_max assume
every band has the same local-difference scale. A band whose local differences are
8x smaller than typical takes 8x smaller steps and learns 8x slower than intended;
zeta = -3 on that band would undo it (zeta = -1 doubles the step, +1 halves it).
The Green Book found only 0.06-0.5% gain from offsets, but tested phi = 0, lossless,
and mostly 4-6-band images. This script asks the same question for HYPSO.

Stages (--stages, default all four, in this order; every stage resumes from its cache)
-------------------------------------------------------------------------------------
diag      No compression. For every band: RMS of the central local difference
          d = 4 s - sigma (sigma = local sum of the chosen type), on original samples.
          Spread across bands says whether offsets can matter: within ~2x, expect
          nothing; 8x or more, worth testing. -> diag.csv, zeta_diag_*.png
rule      zeta_z = round(alpha * log2(a_z / a_ref)), same zeta for every weight of band z,
          a_z = band's RMS, a_ref = geometric mean over bands (so the global learning
          rate, i.e. the tuned nu values, stays the same on average).
          alpha = 0 is the no-offset baseline; alpha = 1 fully equalises the step size.
          Encodes images x A* x alphas (default 6 x 3 x 4 = 72).
search    Coordinate descent: one zeta per band (all its weights; --split searches the
          directional and spectral offsets separately), bands in order, every value in
          --search-values tried against the current table, the best kept only if it
          saves bits. Repeated for --passes passes (stops early when a pass changes
          nothing). Two passes because with damping (phi > 0) the bands are coupled
          through the sample representatives, so one band-by-band pass is not exact
          (the Green Book's single pass is exact only for phi = 0, lossless).
          Runs on --search-crop (default centred 256x256, all bands), starting from
          the best rule table on that crop, then validates the result on the full
          evaluation region (default the whole image).
transfer  Leave-one-out: a table built only from the OTHER images is tested on each
          image: (a) the rule with alpha from the rule stage, using the per-band
          geometric mean of the other images' a_z; (b) if the search ran on all
          images, the per-band median of the other images' searched tables.
          If these work, one fixed table could serve the whole mission.

A non-zero table is written into the header (4 bits per used entry; P = 3, full mode,
120 bands: 474 entries = 1,896 bits, about 0.0003% of a full HYPSO image), so the
reported rates include it. An all-zero table gives the same header as no table.

Default predictor profile = the HYPSO profile from the adaptation studies:
P = 3, wide neighbor, full, Omega = 19, D = 16, Theta = 3, phi = 4, psi = 7 (0 when
lossless), nu_min = -1, nu_max = 3, t_inc = 2^6, hybrid coder, BIL; A* = 0, 3, 20.
Every value is configurable (e.g. --phi 3 --vmax 4 for Vorhaug's profile).

Needs p_sweep.py and fast_engine.py (the version that came with this script, which
writes the offset table into the header) in the same folder. Numba strongly recommended.

Examples (from the repository root)
    python tools/p_sweep/zeta_sweep.py --model-dir . --images data --dry-run
    python tools/p_sweep/zeta_sweep.py --model-dir . --images data --verify --out results/zeta
    python tools/p_sweep/zeta_sweep.py --model-dir . --images data --stages diag --out results/zeta
    python tools/p_sweep/zeta_sweep.py --model-dir . --images data --stages diag rule --out results/zeta
    python tools/p_sweep/zeta_sweep.py ... --search-images lisbon doha --search-abs-error 0 --out results/zeta
    python tools/p_sweep/zeta_sweep.py --plot-only --out results/zeta

Outputs in --out
    results.csv        one row per compression (the cache; rerun the same command to resume)
    diag.csv           per-band local-difference statistics
    tables.json        every named offset table (rule, search passes, transfer)
    tables_long.csv    the same tables, one row per band (for your own plots)
    search_log.csv     rate after each search pass
    settings.json      predictor profile of this folder (a different profile needs another --out)
    zeta_diag_*.png/.pdf, zeta_rule.png/.pdf, zeta_search_tables.png/.pdf,
    zeta_compare.png/.pdf, zeta_summary.md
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
from itertools import product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402

LS_ALIASES = {
    "wide-neighbor": "WIDE_NEIGHBOR_ORIENTED", "narrow-neighbor": "NARROW_NEIGHBOR_ORIENTED",
    "wide-column": "WIDE_COLUMN_ORIENTED", "narrow-column": "NARROW_COLUMN_ORIENTED",
}
PROFILE = ["theta", "phi", "psi_lossy", "vmin", "vmax", "tinc", "P", "local_sum", "mode", "omega", "D", "R"]
KEY = ["image", "crop", "A", "R", "table", "theta", "phi", "psi", "vmin", "vmax", "tinc",
       "P", "local_sum", "mode", "omega", "D"]
FIELDS = KEY + ["label", "stage", "ny", "nx", "nz", "header_bits", "body_bits", "total_bits", "bps",
                "max_abs_err", "mse", "psnr_db", "snr_db", "seconds"]
DIAG_FIELDS = ["image", "crop", "local_sum", "band", "wavelength_nm", "mean_dn", "rms_d", "mean_abs_d"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#d63031", "#6c5ce7", "#636e72"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
THROUGHPUT = 7.5e6  # samples/s per worker, fast engine (rough, from full HYPSO runs)


def key_of(d):
    return tuple(str(d[k]) for k in KEY)


def fmt_alpha(a):
    return f"{a:g}"


# ----------------------------------------------------------------------------
# Offset tables
# ----------------------------------------------------------------------------
# A table is two per-band integer vectors: zi[z] for the three directional weights
# (full mode only) and ze[z] for the spectral weights of band z (all P of them get
# the same value). Band mode (default) keeps zi == ze.


def normalise(zi, ze, P, full):
    zi = np.asarray(zi, dtype=np.int64).copy()
    ze = np.asarray(ze, dtype=np.int64).copy()
    ze[0] = 0  # band 0 has no spectral weights
    if not full:
        zi[:] = 0
    return np.clip(zi, -6, 5), np.clip(ze, -6, 5)


def table_hash(zi, ze):
    if not np.any(zi) and not np.any(ze):
        return "0"
    return hashlib.sha1(np.concatenate([zi, ze]).astype(np.int8).tobytes()).hexdigest()[:12]


def to_header_table(zi, ze, P, full):
    Z = len(zi)
    t = np.zeros((Z, P + int(full)), dtype=np.int64)
    for z in range(Z):
        n = min(z, P)
        if full:
            t[z, 0] = zi[z]
            t[z, 1:1 + n] = ze[z]
        else:
            t[z, :n] = ze[z]
    return t


def coords(Z, P, full, split):
    """Search coordinates: (band, 'band') or (band, 'intra') / (band, 'inter')."""
    out = []
    for z in range(Z):
        has_intra, has_inter = full, min(z, P) > 0
        if not (has_intra or has_inter):
            continue
        if split:
            if has_intra:
                out.append((z, "intra"))
            if has_inter:
                out.append((z, "inter"))
        else:
            out.append((z, "band"))
    return out


def get_coord(zi, ze, z, kind):
    return int(ze[z]) if kind == "inter" or (kind == "band" and z > 0) else int(zi[z])


def set_coord(zi, ze, z, kind, v):
    zi, ze = zi.copy(), ze.copy()
    if kind in ("intra", "band"):
        zi[z] = v
    if kind in ("inter", "band"):
        ze[z] = v
    return zi, ze


def rule_zeta(a, alpha, center):
    """zeta_z = round(alpha * log2(a_z / a_ref)), clipped to -6..5; bands without data get 0."""
    a = np.asarray(a, dtype=float)
    ok = np.isfinite(a) & (a > 0)
    z = np.zeros(len(a), dtype=np.int64)
    if not ok.any():
        return z
    ref = math.exp(np.mean(np.log(a[ok]))) if center == "gmean" else float(np.median(a[ok]))
    r = np.log2(a[ok] / ref)
    z[ok] = np.floor(alpha * r + 0.5).astype(np.int64)
    return np.clip(z, -6, 5)


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------

_CUBES = {}


def _cube(path, crop, native):
    k = (path, tuple(crop), native)
    if k not in _CUBES:
        if len(_CUBES) >= 3:
            _CUBES.pop(next(iter(_CUBES)))
        _CUBES[k] = ps.load_cube(path, crop, native=native)
    return _CUBES[k]


def central_diff(b, ls):
    """Central local difference 4 s(y,x) - sigma(y,x) for y >= 1, 1 <= x <= X-2 (the
    interior, where every local sum type uses its regular neighbourhood)."""
    s = b[1:, 1:-1]
    if ls == "WIDE_NEIGHBOR_ORIENTED":
        sig = b[1:, :-2] + b[:-1, :-2] + b[:-1, 1:-1] + b[:-1, 2:]
    elif ls == "NARROW_NEIGHBOR_ORIENTED":
        sig = b[:-1, :-2] + 2 * b[:-1, 1:-1] + b[:-1, 2:]
    else:  # wide and narrow column-oriented are identical for y >= 1
        sig = 4 * b[:-1, 1:-1]
    return 4 * s - sig


def diag_job(job):
    cube, _ = ps.load_cube(job["path"], job["crop_t"], native=True)
    Y, X, Z = cube.shape
    wl = ps.nc_wavelengths(job["path"])
    z0 = job["crop_t"][4]
    rows = []
    for z in range(Z):
        b = cube[:, :, z].astype(np.float64)
        if Y >= 2 and X >= 3:
            d = central_diff(b, job["local_sum"])
            rms, mabs = float(np.sqrt(np.mean(d * d))), float(np.mean(np.abs(d)))
        else:
            rms = mabs = float("nan")
        w = wl[z0 + z] if wl is not None and len(wl) > z0 + z else ""
        rows.append({"image": job["image"], "crop": job["crop"], "local_sum": job["local_sum"], "band": z0 + z,
                     "wavelength_nm": "" if w == "" else round(float(w), 3), "mean_dn": repr(float(b.mean())),
                     "rms_d": repr(rms), "mean_abs_d": repr(mabs)})
    return rows


def run_job(job):
    t0 = time.perf_counter()
    engine = job["engine"]
    cube, signed = _cube(job["path"], job["crop_t"], engine == "fast")
    D = job["D"]
    lo, hi = (-(2 ** (D - 1)), 2 ** (D - 1) - 1) if signed else (0, 2**D - 1)
    if cube.min() < lo or cube.max() > hi:
        raise ValueError(f"{job['image']}: sample values {cube.min()}..{cube.max()} do not fit D={D} bits")
    full = job["mode"] == "FULL"
    ov = {"nu_min": job["vmin"], "nu_max": job["vmax"], "t_inc": job["tinc"], "omega": job["omega"],
          "theta": job["theta"], "phi": job["phi"], "psi": job["psi"],
          "zeta_table": to_header_table(np.array(job["zi"]), np.array(job["ze"]), job["P"], full)}
    args = (signed, job["P"], job["local_sum"], job["mode"], (job["A"], job["R"]), D)

    if job.get("verify"):
        hb, b_eng, s_eng, _ = ps.compress_bits(cube, *args, engine=engine, overrides=ov)
        hb2, b_ref, s_ref, _ = ps.compress_bits(cube.astype(np.int64), *args, lean=False, engine="model", overrides=ov)
        if engine == "fast":
            import fast_engine
            s_eng = fast_engine.bits_to01(s_eng, b_eng)
        else:
            s_eng = s_eng.to01()
        return {**job, "identical": hb == hb2 and b_eng == b_ref and s_eng == s_ref.to01()}

    hb, body, _, st = ps.compress_bits(cube, *args, engine=engine, overrides=ov)
    ny, nx, nz = cube.shape
    word = 8 * ps.VORHAUG["word_bytes"]
    total = hb + body
    total += (word - total % word) % word
    return {**{k: job[k] for k in KEY}, "label": job["label"], "stage": job["stage"],
            "ny": ny, "nx": nx, "nz": nz, "header_bits": hb, "body_bits": body, "total_bits": total,
            "bps": total / (ny * nx * nz), **ps.distortion_fields(st, job["psnr_bits"]),
            "seconds": round(time.perf_counter() - t0, 1)}


# ----------------------------------------------------------------------------
# Scheduler: stages are generators that yield batches of jobs and receive the
# result rows. Cached rows are answered at once, so rerunning a command replays
# the whole search deterministically and only computes what is missing.
# ----------------------------------------------------------------------------


class Scheduler:
    def __init__(self, pool, cache, csv_path):
        self.pool, self.cache, self.csv_path = pool, cache, csv_path
        self.done_new = 0
        self.t0 = time.time()

    def _write(self, row):
        new = not self.csv_path.exists() or self.csv_path.stat().st_size == 0
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)

    def run(self, gens, title):
        state, results = {}, {}

        def advance(name, g, rows):
            try:
                state[name] = (g, g.send(rows) if rows is not None else next(g))
            except StopIteration as e:
                results[name] = e.value
                state.pop(name, None)

        for name, g in gens.items():
            advance(name, g, None)
        pending, inflight = {}, {}
        print(f"\n{title}: {len(gens)} task(s)")
        while state:
            moved = True
            while moved:
                moved = False
                for name in list(state):
                    g, batch = state[name]
                    if all(key_of(j) in self.cache for j in batch):
                        advance(name, g, [self.cache[key_of(j)] for j in batch])
                        moved = True
            for name, (g, batch) in state.items():
                for j in batch:
                    k = key_of(j)
                    if k not in self.cache and k not in inflight:
                        inflight[k] = j
                        pending[self.pool.submit(run_job, j)] = k
            if not pending:
                if state:
                    raise RuntimeError("scheduler stalled (bug)")
                break
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                k = pending.pop(fut)
                j = inflight.pop(k)
                try:
                    row = fut.result()
                except Exception as exc:
                    print(f"  FAILED {j['image']} {j['crop']} A*={j['A']} {j['label']}: {exc}")
                    self.pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit("Stopped. Fix the problem and rerun the same command to resume.")
                self.cache[k] = row
                self._write(row)
                self.done_new += 1
                el = time.time() - self.t0
                print(f"  [{self.done_new} new, {len(pending)} queued, {el / 60:.1f} min] {row['image'].split('_')[0]:<10} "
                      f"A*={row['A']:<3} {row['crop']:<22} {row['label']:<26} {float(row['bps']):.5f} bps")
        return results


# ----------------------------------------------------------------------------
# Stage generators
# ----------------------------------------------------------------------------


class Ctx:
    """Everything the stages share: settings, image info, diag stats, named tables."""

    def __init__(self, args, images):
        self.args = args
        self.full = args.mode == "FULL"
        self.images = {}  # name -> dict(path, eval_c, eval_label, search_c, search_label, nz)
        for path in images:
            name, _, nz, ny, nx = ps.parse_image_name(path)
            ec = ps.resolve_crop(args, ny, nx, nz)
            if args.search_crop == "same":
                sc = ec
            elif args.search_crop == "full":
                sc = (0, ny, 0, nx, ec[4], ec[5])
            else:
                h, w = (int(v) for v in args.search_crop.lower().split("x"))
                h, w = min(h, ny), min(w, nx)
                y0, x0 = (ny - h) // 2, (nx - w) // 2
                sc = (y0, y0 + h, x0, x0 + w, ec[4], ec[5])
            self.images[name] = {"path": str(path), "eval_c": ec, "eval": ps.crop_label(ec, ny, nx, nz),
                                 "search_c": sc, "search": ps.crop_label(sc, ny, nx, nz), "Z": ec[5] - ec[4],
                                 "eval_samples": (ec[1] - ec[0]) * (ec[3] - ec[2]) * (ec[5] - ec[4]),
                                 "search_samples": (sc[1] - sc[0]) * (sc[3] - sc[2]) * (sc[5] - sc[4])}
        self.diag = {}  # (image, crop) -> dict with arrays
        self.tables = {}  # "image|crop|A|label" -> {"zi", "ze", "hash"}
        self.search_log = []

    def job(self, image, which, A, zi, ze, label, stage):
        a = self.args
        im = self.images[image]
        zi, ze = normalise(zi, ze, a.P, self.full)
        lossless = (A, a.rel_error) == (0, 0)
        return {"path": im["path"], "image": image, "crop": im[which], "crop_t": im[which + "_c"],
                "A": A, "R": a.rel_error, "table": table_hash(zi, ze), "zi": zi.tolist(), "ze": ze.tolist(),
                "theta": a.theta, "phi": a.phi, "psi": 0 if lossless else a.psi_lossy, "vmin": a.vmin,
                "vmax": a.vmax, "tinc": a.tinc, "P": a.P, "local_sum": a.local_sum, "mode": a.mode,
                "omega": a.omega, "D": a.dynamic_range, "engine": a.engine, "psnr_bits": a.psnr_bits,
                "label": label, "stage": stage}

    def register(self, image, crop, A, label, zi, ze):
        zi, ze = normalise(zi, ze, self.args.P, self.full)
        self.tables[f"{image}|{crop}|{A}|{label}"] = {"zi": zi.tolist(), "ze": ze.tolist(), "hash": table_hash(zi, ze)}

    def stat(self, image, crop):
        return self.diag[(image, crop)][self.args.stat]


def gen_rule(ctx, image, A):
    a = ctx.args
    crop = ctx.images[image]["eval"]
    stat = ctx.stat(image, crop)
    jobs = []
    for al in a.alphas:
        z = rule_zeta(stat, al, a.center)
        lab = f"rule_a{fmt_alpha(al)}"
        ctx.register(image, crop, A, lab, z, z)
        jobs.append(ctx.job(image, "eval", A, z, z, lab, "rule"))
    rows = yield jobs
    return {al: int(r["total_bits"]) for al, r in zip(a.alphas, rows)}


def gen_search(ctx, image, A):
    a = ctx.args
    im = ctx.images[image]
    crop = im["search"]
    Z, P, full = im["Z"], a.P, ctx.full
    zero = np.zeros(Z, dtype=np.int64)
    if a.search_start == "best-rule":
        stat = ctx.stat(image, crop)
        cands = [(rule_zeta(stat, al, a.center),) * 2 for al in a.alphas]
        rows = yield [ctx.job(image, "search", A, zi, ze, f"start_rule_a{fmt_alpha(al)}", "search")
                      for (zi, ze), al in zip(cands, a.alphas)]
        k = int(np.argmin([int(r["total_bits"]) for r in rows]))
        cur, cur_bits, start = cands[k], int(rows[k]["total_bits"]), f"rule α={fmt_alpha(a.alphas[k])}"
    else:
        rows = yield [ctx.job(image, "search", A, zero, zero, "zero", "search")]
        cur, cur_bits, start = (zero, zero), int(rows[0]["total_bits"]), "zero"
    cur = normalise(*cur, P, full)
    n_samples = int(rows[0]["ny"]) * int(rows[0]["nx"]) * int(rows[0]["nz"])
    rows0 = yield [ctx.job(image, "search", A, zero, zero, "zero", "search")]
    zero_bits = int(rows0[0]["total_bits"])
    log = [{"image": image, "crop": crop, "A": A, "pass": 0, "total_bits": cur_bits, "bps": cur_bits / n_samples,
            "vs_zero_pct": 100 * (cur_bits / zero_bits - 1), "changes": "", "start": start}]
    ctx.register(image, crop, A, "search_p0", *cur)
    co = coords(Z, P, full, a.split)
    for p in range(1, a.passes + 1):
        changes = 0
        for z, kind in co:
            now = get_coord(*cur, z, kind)
            vals = [v for v in a.search_values if v != now]
            tabs = [normalise(*set_coord(*cur, z, kind, v), P, full) for v in vals]
            rows = yield [ctx.job(image, "search", A, zi, ze, f"cand_p{p}_b{z}{kind[0]}{v:+d}", "search")
                          for (zi, ze), v in zip(tabs, vals)]
            bits = [int(r["total_bits"]) for r in rows]
            k = int(np.argmin(bits)) if bits else -1
            if k >= 0 and bits[k] < cur_bits:
                cur, cur_bits = tabs[k], bits[k]
                changes += 1
        log.append({"image": image, "crop": crop, "A": A, "pass": p, "total_bits": cur_bits, "bps": cur_bits / n_samples,
                    "vs_zero_pct": 100 * (cur_bits / zero_bits - 1), "changes": changes, "start": start})
        ctx.register(image, crop, A, f"search_p{p}", *cur)
        if changes == 0:
            break
    ctx.register(image, crop, A, "search_final", *cur)
    ctx.search_log += log
    if im["eval"] != crop:  # validate on the evaluation region
        yield [ctx.job(image, "eval", A, *cur, "search_final", "search"),
               ctx.job(image, "eval", A, zero, zero, "zero", "search")]
    ctx.register(image, im["eval"], A, "search_final", *cur)
    return cur_bits


def gen_transfer(ctx, image, A, alpha_t, with_search):
    a = ctx.args
    im = ctx.images[image]
    crop = im["eval"]
    others = [o for o in ctx.images if o != image and ctx.images[o]["Z"] == im["Z"]]
    zero = np.zeros(im["Z"], dtype=np.int64)
    jobs = [ctx.job(image, "eval", A, zero, zero, "zero", "transfer")]
    if others:
        st = np.array([ctx.stat(o, ctx.images[o]["eval"]) for o in others], dtype=float)
        st = np.where(st > 0, st, np.nan)
        loo = np.exp(np.nanmean(np.log(st), axis=0))
        z = rule_zeta(loo, alpha_t, a.center)
        lab = f"loo_rule_a{fmt_alpha(alpha_t)}"
        ctx.register(image, crop, A, lab, z, z)
        jobs.append(ctx.job(image, "eval", A, z, z, lab, "transfer"))
        if with_search:
            tabs = [ctx.tables.get(f"{o}|{ctx.images[o]['eval']}|{A}|search_final") for o in others]
            if all(tabs):
                zi = np.floor(np.median([t["zi"] for t in tabs], axis=0) + 0.5).astype(np.int64)
                ze = np.floor(np.median([t["ze"] for t in tabs], axis=0) + 0.5).astype(np.int64)
                ctx.register(image, crop, A, "loo_search", zi, ze)
                jobs.append(ctx.job(image, "eval", A, zi, ze, "loo_search", "transfer"))
    yield jobs


# ----------------------------------------------------------------------------
# Report: plots and summary (also run by --plot-only)
# ----------------------------------------------------------------------------


def load_state(out):
    cache = {}
    p = out / "results.csv"
    if p.exists() and p.stat().st_size:
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            if any(k not in (rd.fieldnames or []) for k in KEY + ["total_bits"]):
                raise SystemExit(f"{p} was not written by this script. Use another --out folder. Nothing was changed.")
            for r in rd:
                cache[key_of(r)] = r
    diag = {}
    p = out / "diag.csv"
    if p.exists() and p.stat().st_size:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                diag.setdefault((r["image"], r["crop"], r["local_sum"]), []).append(r)
    tables = json.loads((out / "tables.json").read_text()) if (out / "tables.json").exists() else {}
    log = []
    p = out / "search_log.csv"
    if p.exists() and p.stat().st_size:
        with open(p, newline="") as f:
            log = list(csv.DictReader(f))
    settings = json.loads((out / "settings.json").read_text()) if (out / "settings.json").exists() else None
    return cache, diag, tables, log, settings


def diag_arrays(rows):
    rows = sorted(rows, key=lambda r: int(r["band"]))
    wl = [r["wavelength_nm"] for r in rows]
    x = np.array([float(w) for w in wl]) if all(w not in ("", None) for w in wl) else np.array([int(r["band"]) for r in rows])
    return {"x": x, "has_wl": all(w not in ("", None) for w in wl), "band": np.array([int(r["band"]) for r in rows]),
            "mean_dn": np.array([float(r["mean_dn"]) for r in rows]),
            "rms": np.array([float(r["rms_d"]) for r in rows]), "mad": np.array([float(r["mean_abs_d"]) for r in rows])}


def spread(a):
    a = a[np.isfinite(a) & (a > 0)]
    if len(a) < 2:
        return float("nan"), float("nan")
    p10, p90 = np.percentile(a, [10, 90])
    return p90 / p10, a.max() / a.min()


def report(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cache, diag, tables, log, s = load_state(out)
    if s is None:
        print("Nothing to plot yet.")
        return
    prof = s["profile"]
    stat_key = "rms" if s["stat"] == "rms" else "mad"
    bits_by = {}  # (image, crop, A, hash) -> row
    for r in cache.values():
        bits_by[(r["image"], r["crop"], int(r["A"]), r["table"])] = r

    def look(image, crop, A, label):
        t = tables.get(f"{image}|{crop}|{A}|{label}")
        if label == "zero":
            return bits_by.get((image, crop, A, "0"))
        return None if t is None else bits_by.get((image, crop, A, t["hash"]))

    images = sorted(s["images"])
    color = {im: COLORS[i % len(COLORS)] for i, im in enumerate(images)}
    As = s["A"]
    setting = (f"P={prof['P']}, {ps.SHORT[prof['local_sum']]}, {ps.SHORT[prof['mode']]}, Ω={prof['omega']}, D={prof['D']}, "
               f"Θ={prof['theta']}, ϕ={prof['phi']}, ψ={prof['psi_lossy']} (0 lossless), ν={prof['vmin']}..{prof['vmax']}, "
               f"t_inc={prof['tinc']}")
    md = ["# Weight exponent offset (ζ) study", "", setting, "",
          f"Rule: ζ_z = round(α · log2(a_z / a_ref)), a_z = {'RMS' if stat_key == 'rms' else 'mean |·|'} of the central "
          f"local difference of band z, a_ref = {'geometric mean' if s['center'] == 'gmean' else 'median'} over bands. "
          "Negative % = fewer bits than no offsets.", ""]

    def style(ax, xlabel=None, ylabel=None):
        ax.tick_params(labelsize=7, colors=INK2)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if xlabel:
            ax.set_xlabel(xlabel, fontsize=8, color=INK2)
        if ylabel:
            ax.set_ylabel(ylabel, fontsize=8, color=INK2)

    def finish(fig, H, bottom_in):
        """Lay out panels, then fix the top margin in inches (two-line title + panel titles),
        independent of whether this matplotlib version's tight_layout knows about suptitles."""
        fig.tight_layout(rect=(0, bottom_in / H, 1, 1))
        fig.subplots_adjust(top=1 - 0.95 / H)

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=170)
        plt.close(fig)

    # --- diagnostic -----------------------------------------------------------
    evals = {im: s["images"][im]["eval"] for im in images}
    d_ok = [im for im in images if (im, evals[im], prof["local_sum"]) in diag]
    if d_ok:
        md += ["## 1. Diagnostic: spread of the local-difference scale across bands", "",
               "| Image | region | mean DN (min..max band) | a_z (min..max) | P90/P10 | max/min | bands with ζ≠0 at α=1 |",
               "|---|---|---|---|---|---|---|"]
        nc = min(3, len(d_ok))
        nr = math.ceil(len(d_ok) / nc)
        fig, axes = plt.subplots(nr, nc, figsize=(3.9 * nc + 0.3, 2.6 * nr + 1.4), squeeze=False)
        for i, im in enumerate(d_ok):
            d = diag_arrays(diag[(im, evals[im], prof["local_sum"])])
            a = d[stat_key]
            okm = np.isfinite(a) & (a > 0)
            ref = math.exp(np.mean(np.log(a[okm]))) if s["center"] == "gmean" else float(np.median(a[okm]))
            r = np.where(okm, np.log2(np.where(okm, a, 1) / ref), np.nan)
            z1 = rule_zeta(a, 1.0, s["center"])
            p, m = spread(a)
            md.append(f"| {im.split('_')[0]} | {evals[im]} | {d['mean_dn'].mean():.0f} ({d['mean_dn'].min():.0f}..{d['mean_dn'].max():.0f}) | "
                      f"{np.nanmin(a):.1f}..{np.nanmax(a):.1f} | ×{p:.2f} | ×{m:.1f} | {int(np.sum(z1 != 0))}/{len(z1)} |")
            ax = axes[i // nc, i % nc]
            ax.axhline(0, color=INK2, linewidth=0.8)
            ax.plot(d["x"], r, color=color[im], linewidth=1.6)
            ax.step(d["x"], z1, where="mid", color=INK, linewidth=0.9, linestyle="--")
            ax.set_title(f"{im.split('_')[0]}   P90/P10 ×{p:.1f}, max/min ×{m:.0f}", fontsize=9, color=INK, loc="left")
            style(ax, "Wavelength (nm)" if d["has_wl"] else "Band", "log₂(a_z / a_ref)" if i % nc == 0 else None)
        for k in range(len(d_ok), nr * nc):
            axes[k // nc, k % nc].set_visible(False)
        fig.suptitle("Local-difference scale per band (weight step size is proportional to it)\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / (2.6 * nr + 1.4), va="top", fontsize=9, color=INK)
        fig.legend(handles=[Line2D([], [], color=INK2, linewidth=1.6, label="log₂ of band's local-difference scale / image reference"),
                            Line2D([], [], color=INK, linewidth=0.9, linestyle="--", label="rule table ζ_z at α = 1")],
                   loc="lower center", ncol=2, fontsize=7.5, frameon=False)
        finish(fig, 2.6 * nr + 1.4, 0.45)
        save(fig, "zeta_diag")
        md += ["", "Rule of thumb: P90/P10 below about ×2 leaves little for offsets to correct; "
               "×8 or more (3 octaves) means some bands learn several times slower or faster than the rest.", ""]

    # --- rule -----------------------------------------------------------------
    alphas = s["alphas"]
    have_rule = any(look(im, evals[im], A, f"rule_a{fmt_alpha(al)}") for im in images for A in As for al in alphas)
    best_alpha = {}
    if have_rule:
        md += ["## 2. Rule-based offsets", ""]
        fig, axes = plt.subplots(1, len(As), figsize=(3.9 * len(As) + 0.3, 3.6), squeeze=False)
        for j, A in enumerate(As):
            ax = axes[0, j]
            ax.axhline(0, color=INK2, linewidth=0.8)
            md += [f"**A\\*={A}** (% bits vs no offsets)", "",
                   "| Image | α=0 bps | " + " | ".join(f"α={fmt_alpha(al)}" for al in alphas) + " | best α |",
                   "|---|---|" + "---|" * len(alphas) + "---|"]
            mean_curve = {al: [] for al in alphas}
            for im in images:
                base = look(im, evals[im], A, "rule_a0") or look(im, evals[im], A, "zero")
                if base is None:
                    continue
                b0 = int(base["total_bits"])
                ys = []
                for al in alphas:
                    rr = look(im, evals[im], A, f"rule_a{fmt_alpha(al)}")
                    ys.append(np.nan if rr is None else 100 * (int(rr["total_bits"]) / b0 - 1))
                    if rr is not None:
                        mean_curve[al].append(ys[-1])
                ax.plot(alphas, ys, color=color[im], marker="o", markersize=3.5, linewidth=1.5)
                kb = int(np.nanargmin(ys)) if np.isfinite(ys).any() else None
                md.append(f"| {im.split('_')[0]} | {float(base['bps']):.4f} | " + " | ".join("-" if not np.isfinite(y) else f"{y:+.3f}%" for y in ys)
                          + f" | {'-' if kb is None else fmt_alpha(alphas[kb])} |")
            mc = [np.mean(v) if len(v) == len(images) else np.nan for v in mean_curve.values()]
            ax.plot(alphas, mc, color=INK, linestyle="--", linewidth=1.3)
            if np.isfinite(mc).any():
                best_alpha[A] = alphas[int(np.nanargmin(mc))]
            md += ["| **mean** | | " + " | ".join("-" if not np.isfinite(y) else f"{y:+.3f}%" for y in mc) + f" | {fmt_alpha(best_alpha[A]) if A in best_alpha else '-'} |", ""]
            ax.set_title("lossless (A*=0)" if A == 0 and int(prof["R"]) == 0 else f"A*={A}", fontsize=9, color=INK, loc="left")
            ax.set_xticks(alphas)
            style(ax, "α (strength of the rule)", "% bits vs no offsets" if j == 0 else None)
        handles = [Line2D([], [], color=color[im], marker="o", markersize=3.5, linewidth=1.5, label=im.split("_")[0]) for im in images]
        handles.append(Line2D([], [], color=INK, linestyle="--", linewidth=1.3, label="mean over images"))
        fig.suptitle("Rule-based offsets ζ_z = round(α·log₂(a_z/a_ref)): change in compressed size (negative = better)\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / 3.6, va="top", fontsize=9, color=INK)
        fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 7), fontsize=7.5, frameon=False)
        finish(fig, 3.6, 0.5)
        save(fig, "zeta_rule")

    # --- search ---------------------------------------------------------------
    searched = sorted({(r["image"], int(r["A"]), r["crop"]) for r in log})
    if searched:
        md += ["## 3. Search (coordinate descent)", "",
               "| Image | A* | search region | start | % vs zero after each pass (search region) | changes per pass | "
               "validated on evaluation region | best rule on evaluation region |", "|---|---|---|---|---|---|---|---|"]
        for im, A, crop in searched:
            ls_ = sorted([r for r in log if r["image"] == im and int(r["A"]) == A and r["crop"] == crop], key=lambda r: int(r["pass"]))
            passes = " → ".join(f"{float(r['vs_zero_pct']):+.3f}%" for r in ls_)
            ch = ", ".join(str(r["changes"]) for r in ls_[1:]) or "-"
            v, z = look(im, evals[im], A, "search_final"), look(im, evals[im], A, "zero")
            val = "-" if v is None or z is None else f"{100 * (int(v['total_bits']) / int(z['total_bits']) - 1):+.3f}%"
            br = [look(im, evals[im], A, f"rule_a{fmt_alpha(al)}") for al in alphas]
            br = [int(x["total_bits"]) for x in br if x is not None]
            brt = "-" if not br or z is None else f"{100 * (min(br) / int(z['total_bits']) - 1):+.3f}%"
            md.append(f"| {im.split('_')[0]} | {A} | {crop} | {ls_[0]['start']} | {passes} | {ch} | {val} | {brt} |")
        md.append("")
        # tables figure
        nr, ncol = len(searched), 1
        cols = sorted({A for _, A, _ in searched})
        rows_im = sorted({im for im, _, _ in searched})
        fig, axes = plt.subplots(len(rows_im), len(cols), figsize=(3.9 * len(cols) + 0.3, 2.3 * len(rows_im) + 1.4), squeeze=False)
        for i, im in enumerate(rows_im):
            for j, A in enumerate(cols):
                ax = axes[i, j]
                ent = [c for (m, a_, c) in searched if m == im and a_ == A]
                if not ent:
                    ax.set_visible(False)
                    continue
                crop = ent[0]
                t = tables.get(f"{im}|{crop}|{A}|search_final")
                d = diag.get((im, crop, prof["local_sum"]))
                if t is None:
                    ax.set_visible(False)
                    continue
                x = diag_arrays(d)["x"] if d else np.arange(len(t["ze"]))
                ze, zi = np.array(t["ze"]), np.array(t["zi"])
                ze_plot = ze.astype(float)
                ze_plot[0] = zi[0] if prof["mode"] == "FULL" else np.nan
                ax.axhline(0, color=INK2, linewidth=0.8)
                ax.step(x, ze_plot, where="mid", color=color[im], linewidth=1.5)
                if s.get("split") and prof["mode"] == "FULL":
                    ax.step(x, zi, where="mid", color=color[im], linewidth=1.0, linestyle=":")
                if d:
                    r1 = rule_zeta(diag_arrays(d)[stat_key], 1.0, s["center"])
                    ax.step(x, r1, where="mid", color=INK, linewidth=0.9, linestyle="--")
                lg = [r for r in log if r["image"] == im and int(r["A"]) == A and r["crop"] == crop]
                last = max(lg, key=lambda r: int(r["pass"])) if lg else None
                ax.set_title(f"{im.split('_')[0]}  {'lossless' if A == 0 else f'A*={A}'}"
                             + (f"  {float(last['vs_zero_pct']):+.2f}% on search crop" if last else ""), fontsize=8.5, color=INK, loc="left")
                ax.set_ylim(-6.5, 5.5)
                style(ax, ("Wavelength (nm)" if d and diag_arrays(d)["has_wl"] else "Band") if i == len(rows_im) - 1 else None,
                      "ζ_z" if j == 0 else None)
        hd_ = [Line2D([], [], color=INK2, linewidth=1.5, label="searched ζ_z (spectral weights; band 0: directional)")]
        if s.get("split"):
            hd_.append(Line2D([], [], color=INK2, linewidth=1.0, linestyle=":", label="searched ζ*_z (directional weights)"))
        hd_.append(Line2D([], [], color=INK, linewidth=0.9, linestyle="--", label="rule table at α = 1 (same region)"))
        H = 2.3 * len(rows_im) + 1.4
        fig.suptitle("Searched offset tables\n" + setting, x=0.01, ha="left", y=1 - 0.06 / H, va="top", fontsize=9, color=INK)
        fig.legend(handles=hd_, loc="lower center", ncol=len(hd_), fontsize=7.5, frameon=False)
        finish(fig, H, 0.45)
        save(fig, "zeta_search_tables")

    # --- comparison on the evaluation region ------------------------------------
    methods = [("best own rule (α per image)", None), (f"rule, common α", "common"), ("search (own image)", "search_final"),
               ("leave-one-out rule", "loo_rule"), ("leave-one-out search", "loo_search")]

    def method_bits(im, A, kind):
        crop = evals[im]
        if kind is None:
            v = [look(im, crop, A, f"rule_a{fmt_alpha(al)}") for al in alphas]
            v = [int(x["total_bits"]) for x in v if x is not None]
            return min(v) if v else None
        if kind == "common":
            al = best_alpha.get(A)
            r = None if al is None else look(im, crop, A, f"rule_a{fmt_alpha(al)}")
            return None if r is None else int(r["total_bits"])
        if kind == "loo_rule":
            ks = [k for k in tables if k.startswith(f"{im}|{crop}|{A}|loo_rule_a")]
            r = look(im, crop, A, ks[0].split("|")[3]) if ks else None
            return None if r is None else int(r["total_bits"])
        r = look(im, crop, A, kind)
        return None if r is None else int(r["total_bits"])

    present = [(lab, kind) for lab, kind in methods if any(method_bits(im, A, kind) is not None for im in images for A in As)]
    if present:
        md += ["## 4. Comparison on the evaluation region (% vs no offsets)", "",
               "| Image | A* | no offsets bps | " + " | ".join(lab for lab, _ in present) + " |",
               "|---|---|---|" + "---|" * len(present)]
        fig, axes = plt.subplots(1, len(As), figsize=(max(3.9, 0.75 * len(images) + 1.8) * len(As) + 0.3, 3.9), squeeze=False)
        for j, A in enumerate(As):
            ax = axes[0, j]
            ax.axhline(0, color=INK2, linewidth=0.8)
            for mi, (lab, kind) in enumerate(present):
                xs, ys = [], []
                for ii, im in enumerate(images):
                    z = look(im, evals[im], A, "zero")
                    b = method_bits(im, A, kind)
                    if z is not None and b is not None:
                        xs.append(ii + (mi - (len(present) - 1) / 2) * 0.12)
                        ys.append(100 * (b / int(z["total_bits"]) - 1))
                ax.plot(xs, ys, linestyle="none", marker=MARKERS[mi], markersize=6, color=COLORS[mi],
                        markeredgecolor="white", markeredgewidth=0.8)
            for im in images:
                z = look(im, evals[im], A, "zero")
                if z is None:
                    continue
                cells = []
                for lab, kind in present:
                    b = method_bits(im, A, kind)
                    cells.append("-" if b is None else f"{100 * (b / int(z['total_bits']) - 1):+.3f}%")
                md.append(f"| {im.split('_')[0]} | {A} | {float(z['bps']):.4f} | " + " | ".join(cells) + " |")
            ax.set_xticks(range(len(images)))
            ax.set_xticklabels([im.split("_")[0] for im in images], rotation=30, ha="right", fontsize=7)
            ax.set_title("lossless (A*=0)" if A == 0 and int(prof["R"]) == 0 else f"A*={A}", fontsize=9, color=INK, loc="left")
            style(ax, None, "% bits vs no offsets" if j == 0 else None)
        md.append("")
        handles = [Line2D([], [], linestyle="none", marker=MARKERS[mi], markersize=6, color=COLORS[mi],
                          label=lab + (f" ({', '.join(f'A*={a}: α={fmt_alpha(v)}' for a, v in best_alpha.items())})" if kind == "common" and best_alpha else ""))
                   for mi, (lab, kind) in enumerate(present)]
        fig.suptitle("Offset tables on the evaluation region (negative = fewer bits than no offsets)\n" + setting,
                     x=0.01, ha="left", y=1 - 0.06 / 3.9, va="top", fontsize=9, color=INK)
        fig.legend(handles=handles, loc="lower center", ncol=min(3, len(handles)), fontsize=7.5, frameon=False)
        finish(fig, 3.9, 0.35 + 0.2 * math.ceil(len(handles) / 3))
        save(fig, "zeta_compare")

    # --- distortion note --------------------------------------------------------
    lossy = [A for A in As if A > 0]
    if lossy and present:
        md += ["## 5. Distortion (near-lossless): MSE with no offsets vs the best table found", "",
               "| Image | A* | MSE no offsets | MSE best table | max |error| |", "|---|---|---|---|---|"]
        for A in lossy:
            for im in images:
                z = look(im, evals[im], A, "zero")
                if z is None or z.get("mse", "") == "":
                    continue
                cands = []
                for lab in [k.split("|")[3] for k in tables if k.startswith(f"{im}|{evals[im]}|{A}|")]:
                    r = look(im, evals[im], A, lab)
                    if r is not None:
                        cands.append((int(r["total_bits"]), lab, r))
                if not cands:
                    continue
                _, lab, b = min(cands, key=lambda c: c[0])
                md.append(f"| {im.split('_')[0]} | {A} | {float(z['mse']):.3f} | {float(b['mse']):.3f} ({lab}) | {b['max_abs_err']} |")
        md.append("")
    (out / "zeta_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def save_state(out, ctx):
    (out / "tables.json").write_text(json.dumps(ctx.tables, indent=0))
    with open(out / "tables_long.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "crop", "A", "label", "band", "zeta_directional", "zeta_spectral"])
        for k, t in sorted(ctx.tables.items()):
            im, crop, A, lab = k.split("|")
            if lab.startswith("cand_"):
                continue
            for z, (a, b) in enumerate(zip(t["zi"], t["ze"])):
                w.writerow([im, crop, A, lab, z, a, b])
    if ctx.search_log:
        old = []
        p = out / "search_log.csv"
        if p.exists() and p.stat().st_size:
            with open(p, newline="") as f:
                old = list(csv.DictReader(f))
        new_keys = {(r["image"], r["crop"], str(r["A"])) for r in ctx.search_log}
        rows = [r for r in old if (r["image"], r["crop"], str(r["A"])) not in new_keys] + ctx.search_log
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "crop", "A", "pass", "total_bits", "bps", "vs_zero_pct", "changes", "start"])
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", help="folder that contains ccsds123_i2_hlm (your repository root: .)")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--out", default="zeta_results")
    ap.add_argument("--stages", nargs="+", choices=["diag", "rule", "search", "transfer"],
                    default=["diag", "rule", "search", "transfer"])
    ap.add_argument("--crop", help="evaluation region Y0:Y1,X0:X1 (default: whole image)")
    ap.add_argument("--center-crop", help="evaluation region HxW (default: whole image)")
    ap.add_argument("--bands", help="Z0:Z1 (applies to evaluation and search regions)")
    ap.add_argument("--abs-error", type=int, nargs="+", default=[0, 3, 20], help="A* values (default 0 3 20)")
    ap.add_argument("--rel-error", type=int, default=0, help="R* (default 0 = not used)")
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 0.5, 1, 1.5], help="rule strengths (0 is always added)")
    ap.add_argument("--stat", choices=["rms", "mean-abs"], default="rms", help="band scale a_z (default rms)")
    ap.add_argument("--center", choices=["gmean", "median"], default="gmean", help="reference a_ref (default gmean)")
    ap.add_argument("--search-crop", default="256x256",
                    help="search region: HxW centred (default 256x256), 'full' (whole image, slow) or 'same' (= evaluation region)")
    ap.add_argument("--search-values", type=int, nargs="+", default=list(range(-4, 5)), help="zeta values tried per band (default -4..4)")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--split", action="store_true", help="search directional and spectral offsets of each band separately")
    ap.add_argument("--search-start", choices=["best-rule", "zero"], default="best-rule")
    ap.add_argument("--search-images", nargs="+", help="image names to search (default all)")
    ap.add_argument("--search-abs-error", type=int, nargs="+", help="A* values to search (default all of --abs-error)")
    ap.add_argument("--transfer-alpha", default="best", help="alpha for the leave-one-out rule: a number, or 'best' "
                    "(alpha with the lowest mean rate in the rule stage; 1 if the rule stage has not run)")
    ap.add_argument("--theta", type=int, default=3)
    ap.add_argument("--phi", type=int, default=4, help="damping (default 4, from the adaptation studies)")
    ap.add_argument("--psi", type=int, help="offset (default 2^Theta - 1; 0 when lossless)")
    ap.add_argument("--vmin", type=int, default=-1)
    ap.add_argument("--vmax", type=int, default=3, help="default 3 (with phi = 4, from the adaptation studies)")
    ap.add_argument("--tinc", type=int, default=2**6)
    ap.add_argument("--P", type=int, default=3)
    ap.add_argument("--local-sum", default="wide-neighbor", choices=list(LS_ALIASES))
    ap.add_argument("--mode", default="full", choices=["full", "reduced"])
    ap.add_argument("--omega", type=int, default=19)
    ap.add_argument("--dynamic-range", type=int, default=16)
    ap.add_argument("--psnr-bits", type=int, default=16)
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--engine", choices=["auto", "fast", "lean"], default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true", help="first check the engine against the unmodified model "
                    "with non-zero offset tables (16x16 crops)")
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

    q = 2**args.theta
    args.psi_lossy = (q - 1) if args.psi is None else args.psi
    if not 0 <= args.phi < q or not 0 <= args.psi_lossy < q:
        ap.error(f"phi and psi must be in 0..{q - 1} for Theta={args.theta}")
    if not -6 <= args.vmin <= args.vmax <= 9:
        ap.error("need -6 <= vmin <= vmax <= 9")
    if args.tinc not in [2**k for k in range(4, 12)]:
        ap.error("--tinc must be a power of two from 16 to 2048")
    if any(not -6 <= v <= 5 for v in args.search_values):
        ap.error("--search-values must be in -6..5")
    args.search_values = sorted(set(args.search_values))
    args.alphas = sorted(set([0.0] + [float(a) for a in args.alphas]))
    args.abs_error = sorted(set(args.abs_error))
    args.local_sum = LS_ALIASES[args.local_sum]
    args.mode = args.mode.upper()
    args.stat = "rms" if args.stat == "rms" else "mad"
    args.R = args.rel_error
    args.D = args.dynamic_range
    if args.engine == "auto":
        try:
            import numba  # noqa: F401
            args.engine = "fast"
        except ImportError:
            args.engine = "lean"
            print("numba not installed: using the model's Python code (very slow for the search). pip install numba")
    ps.NC_OPTS.update(var=args.nc_var, axes=args.nc_axes)

    images = ps.collect_images(args.images)
    ctx = Ctx(args, images)
    names = sorted(ctx.images)
    s_images = sorted(set(args.search_images)) if args.search_images else names
    unknown = [n for n in s_images if n not in ctx.images]
    if unknown:
        ap.error(f"--search-images not found: {', '.join(unknown)} (available: {', '.join(names)})")
    s_As = sorted(set(args.search_abs_error)) if args.search_abs_error else args.abs_error
    if any(a not in args.abs_error for a in s_As):
        ap.error("--search-abs-error values must also be in --abs-error")

    # settings of this output folder
    profile = {k: getattr(args, k) for k in PROFILE}
    sp = out / "settings.json"
    if sp.exists():
        old = json.loads(sp.read_text())
        if old["profile"] != profile:
            diff = ", ".join(f"{k}: {old['profile'].get(k)} -> {v}" for k, v in profile.items() if old["profile"].get(k) != v)
            raise SystemExit(f"{out} holds results for another predictor profile ({diff}). Use another --out.")
        old_images = old.get("images", {})
    else:
        old_images = {}
    merged = {**old_images, **{n: {"eval": ctx.images[n]["eval"], "search": ctx.images[n]["search"]} for n in names}}
    settings = {"profile": profile, "images": merged, "A": sorted(set(args.abs_error) | set(json.loads(sp.read_text())["A"] if sp.exists() else [])),
                "alphas": args.alphas, "stat": args.stat, "center": args.center, "split": args.split,
                "search_values": args.search_values, "passes": args.passes}

    # plan
    full = args.mode == "FULL"
    print(f"Predictor: P={args.P}, {ps.SHORT[args.local_sum]}, {args.mode.lower()}, Ω={args.omega}, D={args.D}, Θ={args.theta}, "
          f"ϕ={args.phi}, ψ={args.psi_lossy} (0 lossless), ν={args.vmin}..{args.vmax}, t_inc={args.tinc}   engine: {args.engine}")
    print(f"A*: {args.abs_error}   R*: {args.R or 'not used'}   stages: {' '.join(args.stages)}")
    print(f"Rule: α = {', '.join(fmt_alpha(a) for a in args.alphas)}   scale: {args.stat}   reference: {args.center}")
    est = {"rule": 0.0, "search": 0.0, "transfer": 0.0}
    n_jobs = {"rule": 0, "search": 0, "transfer": 0}
    for n in names:
        im = ctx.images[n]
        nco = len(coords(im["Z"], args.P, full, args.split))
        per_pass = nco * (len(args.search_values) - 1)
        print(f"  {n}: evaluation region {im['eval']} ({im['eval_samples'] / 1e6:.2f} M samples)"
              + (f", search region {im['search']} ({im['search_samples'] / 1e6:.2f} M samples, {nco} coordinates, "
                 f"{per_pass} encodes per pass)" if n in s_images and "search" in args.stages else ""))
        if "rule" in args.stages:
            n_jobs["rule"] += len(args.abs_error) * len(args.alphas)
            est["rule"] += len(args.abs_error) * len(args.alphas) * im["eval_samples"]
        if "search" in args.stages and n in s_images:
            k = len(s_As) * ((len(args.alphas) if args.search_start == "best-rule" else 1) + 1 + args.passes * per_pass)
            n_jobs["search"] += k + len(s_As) * 2
            est["search"] += k * im["search_samples"] + len(s_As) * 2 * im["eval_samples"]
        if "transfer" in args.stages:
            n_jobs["transfer"] += len(args.abs_error) * 3
            est["transfer"] += len(args.abs_error) * 3 * im["eval_samples"]
    workers = args.workers or os.cpu_count() or 1
    biggest = max(max(im["eval_samples"], im["search_samples"]) for im in ctx.images.values())
    try:
        import psutil
        per = biggest * (4 + 2 * 3) / 2**20 + 450  # cube + packed bitstream + 3 cached cubes + runtime
        workers = min(workers, max(1, int(0.8 * psutil.virtual_memory().available / 2**20 // per)))
    except ImportError:
        pass
    if os.name == "nt":
        workers = min(workers, 61)
    workers = max(1, workers)
    print(f"Upper bounds (cached runs are skipped): rule {n_jobs['rule']} encodes, search {n_jobs['search']} "
          f"(fewer if a pass changes nothing), transfer {n_jobs['transfer']} (zero-table runs shared with rule)")
    if args.engine == "fast":
        print("Rough CPU time at ~7.5 M samples/s per worker: " + ", ".join(
            f"{k} {v / THROUGHPUT / 3600:.1f} h" for k, v in est.items() if n_jobs[k]) + f"   workers: {workers}")
    if args.dry_run:
        return
    sp.write_text(json.dumps(settings, indent=1))

    cache, diag_rows, tables, _, _ = load_state(out)
    ctx.tables.update(tables)
    for (im, crop, ls), rows in diag_rows.items():
        if ls == args.local_sum:
            d = diag_arrays(rows)
            ctx.diag[(im, crop)] = {"rms": d["rms"], "mad": d["mad"]}

    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker,
                             initargs=(args.model_dir, dict(ps.NC_OPTS))) as pool:
        if args.verify:
            rng = np.random.default_rng(123)
            vj = []
            for n in names:
                im = ctx.images[n]
                _, _, nz, ny, nx = ps.parse_image_name(im["path"])
                h, w = min(16, ny), min(16, nx)
                y0, x0 = (ny - h) // 2, (nx - w) // 2
                c = (y0, y0 + h, x0, x0 + w, im["eval_c"][4], im["eval_c"][5])
                Z = im["Z"]
                tabs = [(rng.integers(-6, 6, Z), rng.integers(-6, 6, Z)), (np.full(Z, -6), np.full(Z, -6))]
                for A, (zi, ze) in product(args.abs_error, tabs):
                    j = ctx.job(n, "eval", A, zi, ze, "verify", "verify")
                    j.update(crop_t=c, crop="verify16", tinc=16, verify=True)
                    vj.append(j)
            print(f"\nVerifying the {args.engine} engine against the unmodified model with non-zero offset tables: "
                  f"{len(vj)} runs on 16x16 crops (t_inc = 16) ...")
            bad = [r for r in pool.map(run_job, vj) if not r["identical"]]
            if bad:
                for r in bad:
                    print(f"  MISMATCH: {r['image']} A*={r['A']}")
                sys.exit("Verification failed - not running the study.")
            print("  all bitstreams identical to the reference model.")

        # diag (needed by every other stage)
        need = set()
        for n in names:
            im = ctx.images[n]
            if {"diag", "rule", "transfer"} & set(args.stages):
                need.add((n, "eval"))
            if "search" in args.stages and n in s_images and args.search_start == "best-rule":
                need.add((n, "search"))
        todo = {}
        for n, w in sorted(need):  # one entry per region (search region may equal the evaluation region)
            if (n, ctx.images[n][w]) not in ctx.diag:
                todo.setdefault((n, ctx.images[n][w]), (n, w))
        todo = list(todo.values())
        if todo:
            print(f"\nDiagnostic: local-difference statistics for {len(todo)} region(s) ...")
            dj = [{"path": ctx.images[n]["path"], "image": n, "crop": ctx.images[n][w], "crop_t": ctx.images[n][w + "_c"],
                   "local_sum": args.local_sum} for n, w in todo]
            new = not (out / "diag.csv").exists() or (out / "diag.csv").stat().st_size == 0
            with open(out / "diag.csv", "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=DIAG_FIELDS)
                if new:
                    wr.writeheader()
                for j, rows in zip(dj, pool.map(diag_job, dj)):
                    wr.writerows(rows)
                    d = diag_arrays(rows)
                    ctx.diag[(j["image"], j["crop"])] = {"rms": d["rms"], "mad": d["mad"]}
                    p_, m_ = spread(d[args.stat])
                    print(f"  {j['image']} {j['crop']}: band scale spread P90/P10 ×{p_:.2f}, max/min ×{m_:.1f}")

        sched = Scheduler(pool, cache, out / "results.csv")
        gens = {}
        if "rule" in args.stages:
            gens.update({f"rule {n} A{A}": gen_rule(ctx, n, A) for n in names for A in args.abs_error})
        if "search" in args.stages:
            gens.update({f"search {n} A{A}": gen_search(ctx, n, A) for n in s_images for A in s_As})
        if gens:
            sched.run(gens, "Rule and search stages")
            save_state(out, ctx)

        if "transfer" in args.stages:
            if len(names) < 2:
                print("\nTransfer needs at least two images: skipped.")
            else:
                gens = {}
                for A in args.abs_error:
                    if args.transfer_alpha != "best":
                        at = float(args.transfer_alpha)
                    else:
                        means = []
                        for al in args.alphas:
                            v = []
                            for n in names:
                                crop = ctx.images[n]["eval"]
                                r0 = cache.get(key_of(ctx.job(n, "eval", A, *(np.zeros(ctx.images[n]["Z"], int),) * 2, "", "")))
                                t = ctx.tables.get(f"{n}|{crop}|{A}|rule_a{fmt_alpha(al)}")
                                r1 = None
                                if t is not None:
                                    r1 = cache.get(key_of(ctx.job(n, "eval", A, t["zi"], t["ze"], "", "")))
                                if r0 is not None and r1 is not None:
                                    v.append(int(r1["total_bits"]) / int(r0["total_bits"]) - 1)
                            if len(v) == len(names) and al > 0:
                                means.append((np.mean(v), al))
                        at = min(means)[1] if means else 1.0
                    print(f"  transfer A*={A}: leave-one-out rule with α = {fmt_alpha(at)}"
                          + ("" if means or args.transfer_alpha != "best" else " (rule stage incomplete: default)"))
                    gens.update({f"transfer {n} A{A}": gen_transfer(ctx, n, A, at, "search" in args.stages or any(
                        k.endswith(f"|{A}|search_final") for k in ctx.tables)) for n in names})
                sched.run(gens, "Transfer stage")
                save_state(out, ctx)
    save_state(out, ctx)
    report(out)
    print(f"\nResults: {out / 'results.csv'}\nPlots and summary: {out}")


if __name__ == "__main__":
    main()
