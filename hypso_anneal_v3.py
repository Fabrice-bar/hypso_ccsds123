#!/usr/bin/env python3
"""HYPSO annealing v3, paired random search and independent sensitivity sweeps.

Put this file in the hypso_ccsds123 root alongside tools/ and ccsds123_i2_hlm/.
Python 3.10+, NumPy, Numba, bitarray, matplotlib and netCDF4 or h5py for NetCDF.
Run from the repository root with the existing virtual environment active.

python -u hypso_anneal_v3.py --images data --hypso-five --full-image --abs-error 0 --score mean --method both --seeds 11 22 33 44 55 --total 30000 --workers 12 --no-early-stop --verify --out results/sa_v3_A0_30000
python hypso_anneal_v3.py --report-only --out results/sa_v3_A0_30000
python hypso_anneal_v3.py --self-test

Search accounting
  --total splits the search budget evenly over methods and seeds. Alternatively
  use --per-method or --budget (per method per seed). The example gives each
  method 15,000 slots, 3,000 per seed, including the reference and SA pilots.
  --no-early-stop spends the full budget. Reheats may still occur. Without
  --max-hours there is no script time limit. A soft timeout or Ctrl+C pauses
  the job after in-flight batches. To resume, append --resume to the same
  command. Use a fresh output folder for different budgets, data, v2 or code.
  One worker pool encodes full scenes from shared temporary uint16 snapshots.
  --score mean averages the per-image rates, including headers and padding.
  No compressed streams or reconstructed images are stored.

  The measurements/ checkpoints stay available while a run is in progress
  or paused. After all requested work and reports succeed, the script removes
  its checkpoints unless you pass --keep-measurements. Use --report-only
  for finished runs. It uses the saved logs and never removes checkpoints.

  Each method and seed gets its own search history. A duplicate SA proposal
  may revisit a previous state but costs no new slot. The shared disk cache
  across all searches and sweeps encodes a given effective profile only once.
  Counts of logical evaluations and physical compressions therefore differ.
  Equivalent profiles can have different header contents and execution costs.
  Kernel timings and worker IDs belong to the checkpoint's measured parameters.
  The fixed-profile --evaluate mode retains exact inputs and bypasses aliasing.

  The search uses theta=4. Random draws use uniform phi and (if A>0) psi
  from 0..15 before conditioning on non-duplication. Psi=0 in lossless mode.
  Imported starts are rescaled exactly. Winners include the minimum common
  theta giving the same two fractions. Only valid nu_min <= nu_max pairs occur.
  The acceptance monitor checks two quiet blocks, reheats once by default,
  then checks two more. A quiet block has both low gain and low acceptance.
  Use --max-reheats 0 to disable reheating. No guarantee of global optimality.

Reports
  summary.json, best_sa.json, best_random.json and best_search.json cover
  the searches only. Each seed has evaluations.csv, per_scene.csv, trace.csv
  and windows.csv. parameter_coverage, pair_coverage, score_distributions
  and redundancy diagnostics pool the search slots by method. Detailed
  pair counts are in parameter_pairs.csv. The coverage charts are descriptive.
  After all searches, each legal value of one field replaces just that field
  of the fixed best search profile. Extra sweep work is outside --total.
  See sweeps.csv, sweeps_per_scene.csv, sweeps.png and sweep_status.json.
  best_overall.json includes sweep improvements without feeding them back into
  the search. best_min_theta.json gives the same winner at minimum precision.
  Hold out new images for validation. --no-sweeps skips the separate analysis.
  --report-only regenerates charts and summaries from v3 logs without encoding.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import random
import re
import signal
import sys
import tempfile
import threading
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import fmean, median
from time import perf_counter

if __name__ in ("__main__", "__mp_main__"):
    for _key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_key] = "1"

import numpy as np

SUMS = (
    "WIDE_NEIGHBOR_ORIENTED",
    "NARROW_NEIGHBOR_ORIENTED",
    "WIDE_COLUMN_ORIENTED",
    "NARROW_COLUMN_ORIENTED",
)
MODES = ("FULL", "REDUCED")
INTERVALS = tuple(2**k for k in range(4, 12))
PAIRS = tuple((lo, hi) for lo in range(-6, 10) for hi in range(lo, 10))
# Keep the hybrid encoder, order (BIL), D and R fixed across candidates.
FIXED = dict(R=64, word_bytes=8, u_max=18, gamma_star=6, gamma_0=1, D_A=5, D_R=7)


@dataclass(frozen=True)
class X:
    """Actual parameter values, not their encoded header fields."""

    P: int = 3
    mode: str = "REDUCED"
    local_sum: str = "NARROW_COLUMN_ORIENTED"
    nu_min: int = -1
    nu_max: int = 4
    t_inc: int = 64
    omega: int = 19
    phi: int = 6
    psi: int = 14
    theta: int = 4

    def check(self, A):
        for k, v in asdict(self).items():
            if k not in ("local_sum", "mode") and type(v) is not int:
                raise ValueError(f"{k} must be an integer")
        if not (
            0 <= self.P <= 15
            and self.mode in MODES
            and self.local_sum in SUMS
            and -6 <= self.nu_min <= self.nu_max <= 9
            and self.t_inc in INTERVALS
            and 4 <= self.omega <= 19
            and 0 <= self.theta <= 4
            and 0 <= self.phi < 2**self.theta
            and 0 <= self.psi < 2**self.theta
            and (A > 0 or self.psi == 0)
        ):
            raise ValueError(f"Invalid configuration at A={A}: {self}")
        return self

    def overrides(self):
        return {**FIXED, **{k: v for k, v in asdict(self).items() if k not in ("P", "mode", "local_sum")}}

    def grid(self):
        """All legal coefficients are exact multiples of 1/16. Preserve old start profiles."""
        if self.theta == 4:
            return self
        shift = 4 - self.theta
        return replace(self, theta=4, phi=self.phi << shift, psi=self.psi << shift)

    def compact(self):
        """Smallest common precision representing both fractions exactly."""
        t, p, q = self.theta, self.phi, self.psi
        while t and not ((p | q) & 1):
            t, p, q = t - 1, p // 2, q // 2
        return replace(self, theta=t, phi=p, psi=q)

    def key(self, horizon, max_p=15, A=None):
        """Equivalent rate and reconstruction for this run only. Header content and runtime may differ.

        Requires the fixed 16-bit model, R=64, equal-length headers, default weight
        initialization, no exponent offsets and constant absolute error. Do not use
        this key for variable tables or for a hardware/time objective.
        """
        p = min(self.P, max_p)
        phi, psi = self.phi << (4 - self.theta), self.psi << (4 - self.theta)
        # With zero damping the representative is the bin centre plus a rounded
        # offset. The two signs matter because the rounding is asymmetric.
        if phi == 0 and A is not None:
            psi = ((8 - A * psi) // 16, (8 + A * psi) // 16)
        feedback = (self.local_sum, phi, psi)
        # |local difference| <= 4*65535 < 2^18. At rho = nu+16-omega
        # >= 18 both possible shifted values (0,-1) round to zero in the update.
        freeze = self.omega + 2
        if (p == 0 and self.mode == "REDUCED") or self.nu_min >= freeze:
            # All spatial weights stay zero. Initial spectral weights are dyadic.
            # Scale them to the same denominator before dropping trailing zeros.
            w = (7 << self.omega) // 8
            fixed = []
            for _ in range(p):
                if not w:
                    break
                fixed.append(w << (19 - self.omega))
                w //= 8
            return ("fixed", tuple(fixed), feedback)
        cap = min(self.nu_max, freeze, self.nu_min + max(0, horizon // self.t_inc))
        interval = self.t_inc if cap > self.nu_min else 0
        return ("adaptive", p, self.mode, self.omega, self.nu_min, cap, interval, feedback)


def profile_fields(x):
    compact = x.compact()
    return dict(minimum_theta=compact.theta, x_min_theta=asdict(compact))


def read_x(path, A):
    obj = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if "A" in obj and obj["A"] != A:
        raise ValueError(f"{path} was evaluated at A={obj['A']}, not A={A}")
    params = obj.get("x", obj)
    if set(params) != set(X.__dataclass_fields__):
        raise ValueError(f"{path}: expected exactly the ten X fields, or a best.json file")
    return X(**params).check(A)


def draw(rng, A):
    # Uniform proposals on the effective coefficient grid, before duplicate
    # filtering. Keep a uniform draw over the 136 legal exponent pairs.
    lo, hi = rng.choice(PAIRS)
    return X(
        rng.randrange(16),
        rng.choice(MODES),
        rng.choice(SUMS),
        lo,
        hi,
        rng.choice(INTERVALS),
        rng.randint(4, 19),
        rng.randrange(16),
        rng.randrange(16) if A else 0,
        4,
    )


def propose(x, rng, A):
    """Mixture of independent coordinate, coupled and global moves."""
    x = x.grid()
    u = rng.random()
    if u < 0.08:
        return draw(rng, A), "global"
    if u < 0.18:
        lo, hi = rng.choice(PAIRS)
        return replace(x, nu_min=lo, nu_max=hi, t_inc=rng.choice(INTERVALS)), "schedule"
    if u < 0.28:
        return replace(x, phi=rng.randrange(16), psi=rng.randrange(16) if A else 0), "feedback"
    if u < 0.35:
        return replace(
            x, P=rng.randrange(16), mode=rng.choice(MODES), local_sum=rng.choice(SUMS)
        ), "structure"
    active = ["P", "mode", "local_sum", "phi"]
    if x.P or x.mode == "FULL":
        active += ["omega", "nu_min", "nu_max"]
        if x.nu_min < x.nu_max:
            active.append("t_inc")
    if A:
        active.append("psi")
    k = rng.choice(active)
    if k == "mode":
        return replace(x, mode=MODES[1 - MODES.index(x.mode)]), k
    if k == "local_sum":
        return replace(x, local_sum=rng.choice([s for s in SUMS if s != x.local_sum])), k
    step = rng.choice((-2, -1, -1, 1, 1, 2))
    if k == "t_inc":
        j = min(7, max(0, INTERVALS.index(x.t_inc) + step))
        return replace(x, t_inc=INTERVALS[j]), k
    low, high = {
        "P": (0, 15),
        "nu_min": (-6, x.nu_max),
        "nu_max": (x.nu_min, 9),
        "omega": (4, 19),
        "phi": (0, 15),
        "psi": (0, 15),
    }[k]
    return replace(x, **{k: min(high, max(low, getattr(x, k) + step))}), k


def spectral_angle(cube, recon):
    """Mean angle in degrees. Chunk the dot products to bound working memory."""
    a, b = (v.reshape(-1, v.shape[-1]) for v in (cube, recon))
    total = 0.0
    used = lost = 0
    for j in range(0, len(a), 4096):
        p, q = a[j : j + 4096].astype(np.float64), b[j : j + 4096].astype(np.float64)
        aa, bb, ab = (np.einsum("ij,ij->i", s, t) for s, t in ((p, p), (q, q), (p, q)))
        valid = (aa > 0) & (bb > 0)
        # Exclude zero source spectra. A nonzero source reconstructed as zero
        # is charged 90 degrees, the largest angle for nonnegative spectra.
        zeros = int(np.count_nonzero((aa > 0) & (bb == 0)))
        cosines = ab[valid] / np.sqrt(aa[valid] * bb[valid])
        total += float(np.degrees(np.arccos(np.clip(cosines, -1, 1))).sum()) + 90 * zeros
        used += int(valid.sum()) + zeros
        lost += zeros
    if not used:
        raise ValueError("SAM undefined: every source spectrum is zero")
    return total / used, len(a) - used, lost


def score(rows, baseline, args):
    """Return the minimized scalar and retain all components for auditing."""
    rates = [r["bps"] for r in rows]
    mean = fmean(rates)
    pooled = sum(r["stream_bits"] for r in rows) / sum(r["samples"] for r in rows)
    worst = max(rates)
    delta = max(r["bps"] - b["bps"] for r, b in zip(rows, baseline, strict=True))
    rate = {"mean": mean, "pooled": pooled, "worst": worst, "worst-delta": delta}[args.score]
    rmse = fmean(r["rmse_dn"] for r in rows)
    sam = fmean(r["sam_deg"] for r in rows) if args.sam else None
    feasible = args.max_sam_deg is None or all(r["sam_deg"] <= args.max_sam_deg for r in rows)
    value = rate + args.rmse_weight * rmse + args.sam_weight * (sam or 0.0)
    if not math.isfinite(value):
        raise ValueError("Nonfinite objective. Check input data and weights.")
    return dict(
        score=value,
        feasible=feasible,
        rate_term=rate,
        mean_bps=mean,
        pooled_bps=pooled,
        worst_bps=worst,
        worst_delta_bps=delta,
        mean_rmse_dn=rmse,
        mean_sam_deg=sam,
        max_abs_error=max(r["max_abs_error"] for r in rows),
    )


def init_codec(root, var, axes):
    global ps, fast
    folder = Path(root) / "tools" / "p_sweep"
    if not (folder / "fast_engine.py").exists():
        raise FileNotFoundError(
            f"Expected {folder}/fast_engine.py. Set --model-dir to your hypso_ccsds123 root."
        )
    sys.path[:0] = [str(folder), str(root)]
    import fast_engine as fast
    import p_sweep as ps

    ps._init_model(root)
    ps.NC_OPTS.update(var=var, axes=axes)
    if getattr(fast, "VERSION", 0) < 4 or not fast.HAVE_NUMBA:
        raise RuntimeError("Install numba and use tools/p_sweep/fast_engine.py v4 or later.")


def read_cube(path, region):
    cube, signed = ps.load_cube(path, region, native=True)
    if signed or cube.dtype.kind != "u" or int(cube.max()) > 65535:
        raise ValueError(f"{path}: expected unsigned raw DN fitting 16 bits")
    if min(cube.shape[:2]) < 2 or cube.shape[2] < 1 or max(cube.shape) > 65535:
        raise ValueError(f"Unsupported cube dimensions {cube.shape}. Use at least two rows and columns.")
    if ps.is_nc(path):
        kind, f = ps._nc_open(path)
        try:
            key = ps.nc_info(path)["var"]
            v = next(v for name, v, _ in ps._nc_variables(kind, f) if name.lstrip("/") == key)
            for name, expected in (("scale_factor", 1), ("add_offset", 0)):
                val = ps._nc_attr(kind, v, name)
                if val is not None and float(val) != expected:
                    raise ValueError(f"{path}: select unscaled integer DN")
            for name in ("_FillValue", "missing_value"):
                val = ps._nc_attr(kind, v, name)
                if val is not None:
                    for marker in np.atleast_1d(val):
                        if np.any(cube == int(marker) % (1 << (8 * cube.dtype.itemsize))):
                            raise ValueError(f"{path}: selected region contains {name}={marker}")
        finally:
            f.close()
    return np.ascontiguousarray(cube, dtype=np.uint16)


CAPTURES = {
    "bangladesh": "2022-10-26",
    "doha": "2022-09-12",
    "finnmark": "2022-07-06",
    "lisbon": "2022-09-22",
    "santarem": "2022-09-24",
}


def five_files(items):
    """Pick the five original HYPSO-1 acquisitions, ignoring e.g. Adelaide."""
    paths = set()
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.update(q.resolve() for q in p.rglob("*") if q.is_file() and q.suffix.lower() == ".nc")
        else:
            paths.update(Path(q).resolve() for q in ps.collect_images([item]))
    selected = []
    for city, day in CAPTURES.items():
        matches = []
        for f in paths:
            name = f.name.lower().replace("é", "e").replace("ø", "o")
            if not re.match(r"^" + city + r"([_-]|\.|$)", name):
                continue
            dates = re.findall(r"\d{4}-\d{2}-\d{2}", name)
            if not dates or day in dates:
                matches.append(f)
        exact = [f for f in matches if day in f.name and "l1a" in f.name.lower()]
        matches = exact or matches
        if len(matches) != 1:
            raise ValueError(
                f"Expected one {city} {day} capture, found {len(matches)}: "
                f"{matches}. Use --images with five explicit paths and omit --hypso-five."
            )
        selected.append(matches[0])
    return selected


def scenes(args, scratch):
    paths = (
        five_files(args.images)
        if args.hypso_five
        else [Path(f).resolve() for item in args.images for f in ps.collect_images([item])]
    )
    if len(paths) != len(set(paths)):
        raise ValueError("A source image was listed more than once.")
    info = []
    for i, path in enumerate(sorted(map(str, paths))):
        _, _, nz, ny, nx = ps.parse_image_name(path)
        if ps.is_nc(path) and ps.nc_info(path)["guessed"]:
            raise ValueError(f"Unclear band axis for {path}. Set --nc-axes, e.g. yxz.")
        region = ps.resolve_crop(args, ny, nx, nz)
        cube = read_cube(path, region)
        digest = hashlib.sha256(memoryview(cube).cast("B")).hexdigest()
        info.append(dict(path=path, region=list(region), shape=list(cube.shape), sha256=digest))
        print(f"{Path(path).name}  Y,X,Z={cube.shape}  DN={int(cube.min())}..{int(cube.max())}")
        if scratch:
            np.save(Path(scratch) / f"{i}.npy", cube, allow_pickle=False)
        del cube
    return info


def worker_init(root, var, axes):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    init_codec(root, var, axes)


@lru_cache(maxsize=None)
def mapped(path):
    # Copy-on-write keeps the arrays compatible with Numba's writable signature.
    # The engine only reads them. Workers share the OS page cache.
    return np.load(path, mmap_mode="c", allow_pickle=False)


def encode(job):
    scene, x, A, sam = job
    cube = mapped(scene["staged"])
    h = ps.make_header(*cube.shape, False, x.P, x.local_sum, x.mode, (A, 0), 16, x.overrides())
    header, optional = h.get_header_bitstreams()
    if len(optional):
        raise RuntimeError("Unexpected external table in fixed profile")
    constants = ps._M["const"].ImageConstants(h)
    t = perf_counter()
    body, packed, stats = fast.compress(cube, h, constants, ps._M, want_recon=sam)
    seconds = perf_counter() - t
    del packed
    if stats["bound_violations"] or stats["max_abs_err"] > A or stats["n"] != cube.size:
        raise RuntimeError(f"Reconstruction or sample-count check failed for {scene['path']}, X={x}")
    pad = (-(len(header) + body)) % (8 * FIXED["word_bytes"])
    size = len(header) + body + pad
    angle = ignored = lost = None
    if sam:
        angle, ignored, lost = spectral_angle(cube, stats["recon"])
    return dict(
        scene=Path(scene["path"]).name,
        samples=int(cube.size),
        header_bits=len(header),
        body_bits=int(body),
        padding_bits=int(pad),
        stream_bits=int(size),
        bps=size / cube.size,
        cr=16 * cube.size / size,
        max_abs_error=int(stats["max_abs_err"]),
        rmse_dn=math.sqrt(stats["sse"] / cube.size),
        sam_deg=angle,
        sam_zero_sources=ignored,
        sam_lost_spectra=lost,
        kernel_seconds=seconds,
        worker_pid=os.getpid(),
    )


def write_json(path, data):
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def manifest(args, info, start, compare):
    import bitarray
    import numba

    root = Path(args.model_dir)
    src = root / "ccsds123_i2_hlm"
    files = [
        Path(ps.__file__),
        Path(fast.__file__),
        *sorted(src.glob("*.py")),
        *sorted((src / "hybrid_encoder_tables").glob("*.txt")),
    ]
    skip = {
        "resume",
        "dry_run",
        "workers",
        "out",
        "images",
        "evaluate",
        "verify",
        "start",
        "model_dir",
        "self_test",
        "max_hours",
        "scratch_dir",
        "report_only",
        "log_every",
        "hypso_five",
        "no_plots",
        "keep_measurements",
    }
    return dict(
        format_version=3,
        settings={k: v for k, v in vars(args).items() if k not in skip},
        fixed=dict(**FIXED, D=16, encoder="hybrid", order="BIL", R_rel=0, init="default", exponent_offsets=0),
        start=asdict(start),
        compare=[asdict(x) for x in compare],
        scenes=info,
        script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        software=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            numba=numba.__version__,
            bitarray=bitarray.__version__,
        ),
        model={str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    )


def prepare(out, spec, resume):
    meta = out / "manifest.json"
    if resume:
        if not meta.is_file() or json.loads(meta.read_text(encoding="utf-8")) != spec:
            raise ValueError("Cannot resume. Data, settings, model, environment or script changed.")
        session = out / "last_session.json"
        if session.exists() and json.loads(session.read_text(encoding="utf-8")).get("finalized"):
            raise ValueError("This run is complete. Use --report-only to regenerate its reports.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty. Use a new --out or --resume with identical settings.")
    out.mkdir(parents=True, exist_ok=True)
    if not resume:
        write_json(meta, spec)
    (out / "measurements").mkdir(exist_ok=True)


def csv_row(file, data):
    writer = csv.DictWriter(file, list(data))
    if file.tell() == 0:
        writer.writeheader()
    writer.writerow(data)
    file.flush()


class Broker:
    """Shared job queue, completed-profile journal and graceful wall-time pause."""

    def __init__(self, args, info, pool, scratch, began):
        self.a, self.pool, self.began = args, pool, began
        self.stop = threading.Event()
        self.deadline = began + args.max_hours * 3600 if args.max_hours else math.inf
        self.lock = threading.Lock()
        self.info = [dict(s, staged=str(Path(scratch) / f"{i}.npy")) for i, s in enumerate(info)]
        self.pending = {}
        self.profile_ids = set()
        self.horizon = max(y * x - 2 - x for y, x, _ in (s["shape"] for s in info))
        self.max_p = min(15, max(s["shape"][2] for s in info) - 1)
        self.fresh = 0
        self.pids = set()
        self.prior = sum(1 for _ in (args.out / "measurements").glob("*.json"))
        self.started = perf_counter()
        self.cap = (
            len(args.evaluate) + 1
            if args.evaluate
            else len(args.seeds) * args.budget * (2 if args.method == "both" else 1)
        )

    def paused(self):
        return self.stop.is_set() or perf_counter() >= self.deadline

    def key(self, x):
        if self.a.evaluate:
            return ("validation", *asdict(x).values())
        return x.key(self.horizon, self.max_p, self.a.abs_error)

    def identifier(self, x):
        data = json.dumps(self.key(x), separators=(",", ":"))
        return hashlib.sha256(data.encode()).hexdigest()

    def submit(self, x):
        """Share deterministic measurements without coupling the proposal streams."""
        x.check(self.a.abs_error)
        key = self.identifier(x)
        path = self.a.out / "measurements" / (key + ".json")
        with self.lock:
            self.profile_ids.add(key)
            if key in self.pending:
                return self.pending[key]
            if path.exists():
                try:
                    d = json.loads(path.read_text(encoding="utf-8"))
                    measured = X(**d["x"]).check(self.a.abs_error)
                    if (
                        self.identifier(measured) != key
                        or d["profile_id"] != key
                        or len(d["scenes"]) != len(self.info)
                        or not all(
                            r["scene"] == Path(s["path"]).name
                            and r["samples"] == math.prod(s["shape"])
                            and r["max_abs_error"] <= self.a.abs_error
                            and r["header_bits"] + r["body_bits"] + r["padding_bits"] == r["stream_bits"]
                            and r["bps"] == r["stream_bits"] / r["samples"]
                            for r, s in zip(d["scenes"], self.info)
                        )
                    ):
                        raise ValueError("Inconsistent checkpoint")
                except (ValueError, TypeError, KeyError) as exc:
                    raise ValueError(
                        f"Invalid checkpoint {path}. Move the bad file aside and use --resume to recompute it."
                    ) from exc
                return {"key": key, "x": measured, "rows": d["scenes"]}
            work = dict(
                key=key,
                path=path,
                x=x,
                futures=[self.pool.submit(encode, (s, x, self.a.abs_error, self.a.sam)) for s in self.info],
            )
            self.pending[key] = work
            return work

    def finish(self, work):
        if "rows" in work:
            return work["rows"]
        rows = [f.result() for f in work["futures"]]  # retain scene order
        with self.lock:
            if "rows" not in work:
                write_json(work["path"], dict(profile_id=work["key"], x=asdict(work["x"]), scenes=rows))
                work["rows"] = rows
                self.pending.pop(work["key"])
                self.fresh += 1
                self.pids.update(r["worker_pid"] for r in rows)
                if self.fresh == 1 or self.fresh % self.a.log_every == 0:
                    dt = perf_counter() - self.started
                    rate = self.fresh * 3600 / max(0.001, dt)
                    remain = max(0, self.cap - self.prior - self.fresh) / rate
                    print(
                        f"[{dt / 3600:.2f} h] {self.fresh} new profiles, {self.prior} on disk at start, "
                        f"{rate:.1f} profiles/h. Rough time left to cap {remain:.1f} h. "
                        f"Worker processes seen {len(self.pids)}.",
                        flush=True,
                    )
        return rows


def remove_checkpoints(out, profile_ids):
    """Remove only the cache entries used by this run, leaving unrelated files intact."""
    folder = out / "measurements"
    try:
        if folder.is_symlink() or folder.resolve() != out.resolve() / "measurements":
            print(f"Warning: skipped checkpoint cleanup for linked directory {folder}.", file=sys.stderr)
            return
        for key in profile_ids:
            (folder / f"{key}.json").unlink(missing_ok=True)
        if not any(folder.iterdir()):
            folder.rmdir()
        print(f"Cleared checkpoints for {len(profile_ids):,} profiles.")
    except OSError as exc:
        print(f"Warning: results are complete but checkpoint cleanup was incomplete: {exc}", file=sys.stderr)


class Monitor:
    """Check disjoint windows of fresh SA evaluations. No overlapping evidence."""

    def __init__(self, a, best):
        self.a = a
        self.best0 = best
        self.streak = self.reheats = self.n = self.accepted = self.up = self.up_yes = 0

    def observe(self, count, best, accepted, uphill, temp, t0):
        a = self.a
        self.n += 1
        self.accepted += int(accepted)
        self.up += int(uphill)
        self.up_yes += int(uphill and accepted)
        if self.n < a.window:
            return None
        gain = self.best0 - best
        rate = self.accepted / self.n
        quiet = gain < a.tol and rate < a.accept_threshold
        self.streak = self.streak + 1 if quiet else 0
        action = "continue"
        new_temp = None
        streak = self.streak
        remaining = a.budget - count
        if (not a.no_early_stop or a.max_reheats) and count >= a.min_evals and streak >= a.patience:
            if self.reheats < a.max_reheats:
                # A late reheat can end at the budget cap without confirming a plateau.
                if remaining >= 2 and temp < t0:
                    new_temp = min(t0, max(temp * a.reheat_factor, 0.5 * t0))
                    if new_temp > temp:
                        self.reheats += 1
                        action, self.streak = "reheat", 0
                    else:
                        new_temp = None
                else:
                    action = "insufficient_reheat_room"
            elif not a.no_early_stop and remaining > 0:
                action = "practical_stop"
        result = dict(
            evaluation=count,
            window_size=self.n,
            improvement=gain,
            acceptance=rate,
            uphill_proposals=self.up,
            uphill_acceptance=self.up_yes / self.up if self.up else None,
            quiet=quiet,
            consecutive=streak,
            action=action,
            next_temperature=new_temp,
        )
        self.best0 = best
        self.accepted = self.up = self.up_yes = self.n = 0
        return result


class Chain:
    """One sequential SA trajectory with a separately seeded random baseline."""

    def __init__(self, a, seed, broker):
        self.a, self.seed, self.b = a, seed, broker
        self.dest = a.out / f"seed_{seed}"
        self.dest.mkdir(exist_ok=True)
        self.rng = random.Random(seed)
        self.rand = random.Random(f"random-baseline-{seed}")
        self.active = (
            ("evaluate",) if a.evaluate else (("sa", "random") if a.method == "both" else (a.method,))
        )
        self.best = {s: None for s in self.active}
        self.seen = {s: {} for s in self.active}
        self.proposals = {
            m: dict(attempts=0, same_state=0, already_seen=0, cached_transitions=0) for m in self.active
        }
        self.baseline = self.current = self.monitor = None
        self.count = self.steps = self.hits = self.accepted = 0
        self.last_scores = deque(maxlen=a.window)
        self.uphill = deque(maxlen=a.window)
        self.reason = "budget"

    def candidate(self, base, phase):
        method = "random" if phase == "random" else "sa"
        counter = self.proposals[method]
        base_key = self.b.key(base)
        for i in range(10000):
            counter["attempts"] += 1
            if phase == "random":
                x, move = draw(self.rand, self.a.abs_error), "random"
            elif i >= 64:
                x, move = draw(self.rng, self.a.abs_error), "global"
            else:
                x, move = propose(base, self.rng, self.a.abs_error)
            key = self.b.key(x)
            if key == base_key:
                counter["same_state"] += 1
                continue
            table = self.seen[method]
            if key in table and (phase != "anneal" or i >= 64):
                counter["already_seen"] += 1
                continue
            return x, move
        raise RuntimeError("No distinct point found after 10,000 attempts.")

    def save_measurement(self, method, x, phase, rows, work):
        linkage = dict(profile_id=work["key"], equivalent_input=work["x"] != x)
        if self.baseline is None:
            self.baseline = rows
        v = score(rows, self.baseline, self.a)
        record = dict(
            id=self.count,
            method=method,
            seed=self.seed,
            A=self.a.abs_error,
            label=phase,
            x=asdict(x),
            **linkage,
            **profile_fields(x),
            **v,
        )
        self.seen[method][self.b.key(x)] = record
        csv_row(
            self.ev,
            dict(
                id=self.count,
                method=method,
                seed=self.seed,
                label=phase,
                A=self.a.abs_error,
                **asdict(x),
                **v,
                **linkage,
            ),
        )
        for r, ref in zip(rows, self.baseline, strict=True):
            csv_row(
                self.by_scene,
                dict(
                    id=self.count,
                    method=method,
                    seed=self.seed,
                    A=self.a.abs_error,
                    **r,
                    **linkage,
                    reference_bps=ref["bps"],
                    delta_bps=r["bps"] - ref["bps"],
                    saved_percent=100 * (1 - r["bps"] / ref["bps"]),
                ),
            )
        best = self.best[method]
        if method != "evaluate" and v["feasible"] and (best is None or v["score"] < best["score"]):
            self.best[method] = record
            write_json(self.dest / f"best_{method}.json", record)
        return record

    def pair(self, x, phase):
        """One fresh evaluation per active method, or a cached SA-only transition."""
        primary = self.active[0]
        if phase == "anneal":
            cached = self.seen["sa"].get(self.b.key(x))
            if cached is not None:
                self.hits += 1
                self.proposals["sa"]["cached_transitions"] += 1
                return cached, True
        jobs = [(primary, x, phase, self.b.submit(x))]
        if len(self.active) == 2:
            other = x if phase == "reference" else self.candidate(self.start, "random")[0]
            jobs.append(
                ("random", other, "reference" if phase == "reference" else "random", self.b.submit(other))
            )
        rows = [self.b.finish(j[-1]) for j in jobs]
        self.count += 1
        for (method, point, label, work), data in zip(jobs, rows, strict=True):
            rec = self.save_measurement(method, point, label, data, work)
            if method == primary:
                result = rec
        if self.count == 1 or self.count % self.a.log_every == 0:
            self.status("running")
        return result, False

    def status(self, reason):
        data = dict(
            seed=self.seed,
            reason=reason,
            evaluations_per_method=self.count,
            anneal_steps=self.steps,
            accepted=self.accepted,
            cache_hits=self.hits,
            proposals=self.proposals,
            reheats=self.monitor.reheats if self.monitor else 0,
            best=self.best,
        )
        write_json(self.dest / "status.json", data)
        if reason != "running" or self.count % max(self.a.log_every, 100) == 0:
            vals = " ".join(f"{m}={r['score']:.7f}" for m, r in self.best.items() if r)
            print(f"[seed {self.seed}] {self.count} per method, {reason}. {vals}", flush=True)
        return data

    def log(self, phase, move, r, hit=False, temp=None):
        prev = self.current
        delta = r["score"] - prev["score"]
        prob = uniform = accept = None
        uphill = delta > 0 and r["feasible"]
        if phase == "anneal":
            self.steps += 1
            prob = 0.0 if not r["feasible"] else (1.0 if delta <= 0 else math.exp(-delta / temp))
            uniform = self.rng.random()
            accept = uniform < prob
            if accept:
                self.current = r
                self.accepted += 1
            if not hit:
                self.last_scores.append(int(accept))
                self.uphill.append((int(uphill), int(uphill and accept)))
        best = self.best[self.active[0]]
        n_up = sum(x[0] for x in self.uphill)
        csv_row(
            self.trace,
            dict(
                phase=phase,
                move=move,
                unique_evals=self.count,
                cached=hit,
                candidate_id=r["id"],
                previous_id=prev["id"],
                candidate_score=r["score"],
                delta=delta,
                temperature=temp,
                probability=prob,
                uniform=uniform,
                accepted=accept,
                current_id=self.current["id"],
                current_score=self.current["score"],
                best_id=best["id"] if best else None,
                best_score=best["score"] if best else None,
                recent_acceptance=fmean(self.last_scores) if self.last_scores else None,
                recent_uphill_acceptance=sum(x[1] for x in self.uphill) / n_up if n_up else None,
            ),
        )
        return accept, uphill

    def anneal(self):
        a = self.a
        if not self.current["feasible"]:
            raise ValueError("The initial X violates the SAM ceiling. Supply a feasible --start.")
        changes = []
        pilots = 0 if a.t_start is not None else min(a.pilot, (a.budget - 1) // 3)
        for _ in range(pilots):
            if self.b.paused():
                return "paused"
            x, move = self.candidate(self.start, "pilot")
            r, _ = self.pair(x, "pilot")
            self.log("pilot", move, r)
            d = abs(r["score"] - self.current["score"])
            if r["feasible"] and d > 0:
                changes.append(d)
        self.current = self.best["sa"]
        scale = median(changes) if changes else 0.001
        t0 = a.t_start if a.t_start is not None else scale / -math.log(0.8)
        tf = a.t_end if a.t_end is not None else t0 * 0.01
        if not 0 < tf <= t0 or not math.isfinite(t0):
            raise ValueError("Require 0 < end temperature <= initial temperature.")
        origin, hot = self.count, t0
        self.monitor = Monitor(a, self.current["score"])
        write_json(
            self.dest / "schedule.json",
            dict(
                pilot=pilots,
                changes=changes,
                fallback=not changes and a.t_start is None,
                t_start=t0,
                t_end=tf,
                first_state=self.current["id"],
                fresh_slots=a.budget - self.count,
            ),
        )
        while self.count < a.budget:
            if self.b.paused():
                return "paused"
            # Reheated segments cool to the same endpoint in the remaining budget.
            frac = (self.count - origin) / max(1, a.budget - origin - 1)
            temp = math.exp((1 - frac) * math.log(hot) + frac * math.log(tf))
            x, move = self.candidate(X(**self.current["x"]), "anneal")
            r, hit = self.pair(x, "anneal")
            accepted, uphill = self.log("anneal", move, r, hit, temp)
            if hit:
                continue
            check = self.monitor.observe(self.count, self.best["sa"]["score"], accepted, uphill, temp, t0)
            if check is None:
                continue
            csv_row(self.windows, check)
            if check["action"] == "reheat":
                origin, hot = self.count, check["next_temperature"]
                self.last_scores.clear()
                self.uphill.clear()
                print(f"[seed {self.seed}] reheating at {origin}, T={hot:.6g}", flush=True)
            elif check["action"] == "practical_stop":
                return "practical_stop"
        return "budget"

    def run(self, start, compare):
        self.start = start
        try:
            with ExitStack() as stack:

                def opened(name):
                    return stack.enter_context((self.dest / name).open("w", newline="", encoding="utf-8"))

                self.ev, self.by_scene = opened("evaluations.csv"), opened("per_scene.csv")
                self.trace, self.windows = opened("trace.csv"), opened("windows.csv")
                self.current, _ = self.pair(start, "reference")
                self.log("reference", "start", self.current)
                if compare:
                    self.reason = "evaluated"
                    for i, x in enumerate(compare, 1):
                        if self.b.paused():
                            self.reason = "paused"
                            break
                        r, _ = self.pair(x, f"compare_{i}")
                        self.log("compare", "fixed", r)
                elif "sa" in self.active:
                    self.reason = self.anneal()
                else:
                    while self.count < self.a.budget:
                        if self.b.paused():
                            self.reason = "paused"
                            break
                        x, move = self.candidate(start, "random")
                        r, _ = self.pair(x, "random")
                        self.log("random", move, r)
            return self.status(self.reason)
        except BaseException:
            self.b.stop.set()
            raise


def read_rows(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [r for r in csv.DictReader(f) if None not in r and None not in r.values()]


def table(path, rows):
    if not rows:
        return
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def describe(vals):
    vals = np.asarray(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return dict(n=0)
    q = np.percentile(vals, [0, 25, 50, 75, 100]).tolist()
    return dict(
        n=len(vals),
        mean=float(vals.mean()),
        sd=float(vals.std(ddof=1)) if len(vals) > 1 else None,
        minimum=q[0],
        q1=q[1],
        median=q[2],
        q3=q[3],
        maximum=q[4],
        spread=q[4] - q[0],
    )


def sweep_levels(x, A):
    """Independent one-field replacements, including the centre in every panel."""
    return {
        "P": range(16),
        "mode": MODES,
        "local_sum": SUMS,
        "omega": range(4, 20),
        "nu_min": range(-6, x.nu_max + 1),
        "nu_max": range(x.nu_min, 10),
        "t_inc": INTERVALS,
        "phi": range(16),
        **({"psi": range(16)} if A else {}),
    }


def selection(x, score_value, rate, A, **source):
    return dict(
        **source, A=A, x=asdict(x), score=score_value, mean_bps=rate, feasible=True, **profile_fields(x)
    )


def run_sweeps(b, start, winner):
    """Single fixed anchor, even if one of the independent tests improves it."""
    a = b.a
    anchor = X(**winner["x"]).check(a.abs_error)
    baseline = b.finish(b.submit(start))
    original = b.finish(b.submit(anchor))
    if score(original, baseline, a)["score"] != winner["score"]:
        raise ValueError("Winner does not match the cached anchor.")
    tests = [
        (k, v, replace(anchor, **{k: v}).check(a.abs_error))
        for k, values in sweep_levels(anchor, a.abs_error).items()
        for v in values
    ]
    # Track reuse relative to the original searches, even during a resumed sweep.
    seen = {
        r["profile_id"] for seed in a.seeds for r in read_rows(a.out / f"seed_{seed}" / "evaluations.csv")
    }
    stats = dict(
        anchor=winner,
        planned_rows=len(tests),
        rows=0,
        new_profiles=0,
        search_reuse=0,
        sweep_reuse=0,
        best=winner,
        complete=False,
    )
    fresh = set()
    print(
        f"Independent sweeps on the fixed {winner['method']} winner, seed {winner['seed']}, "
        f"evaluation {winner['id']}. {len(tests)} rows including centre values.",
        flush=True,
    )
    # Batch enough full-scene work to keep the pool busy; honour pause between batches.
    size = max(1, math.ceil(a.workers / len(b.info)))
    with (
        (a.out / "sweeps.csv").open("w", newline="", encoding="utf-8") as f,
        (a.out / "sweeps_per_scene.csv").open("w", newline="", encoding="utf-8") as fs,
    ):
        for i in range(0, len(tests), size):
            if b.paused():
                break
            jobs = [(k, v, x, b.submit(x)) for k, v, x in tests[i : i + size]]
            for k, v, x, work in jobs:
                rows = b.finish(work)
                metrics = score(rows, baseline, a)  # worst-delta still references the original start
                ident = work["key"]
                reuse = (
                    "search_reuse" if ident in seen else "sweep_reuse" if ident in fresh else "new_profiles"
                )
                stats[reuse] += 1
                fresh.add(ident)
                stats["rows"] += 1
                labels = dict(
                    sweep_id=stats["rows"],
                    parameter=k,
                    value=v,
                    is_anchor=x == anchor,
                    A=a.abs_error,
                    profile_id=ident,
                    reuse=reuse,
                    equivalent_input=work["x"] != x,
                )
                csv_row(
                    f,
                    dict(
                        **labels,
                        **asdict(x),
                        **metrics,
                        delta_score=metrics["score"] - winner["score"],
                        delta_bps=metrics["mean_bps"] - winner["mean_bps"],
                    ),
                )
                for row, ref in zip(rows, original, strict=True):
                    csv_row(
                        fs, dict(**labels, **row, anchor_bps=ref["bps"], delta_bps=row["bps"] - ref["bps"])
                    )
                if metrics["feasible"] and metrics["score"] < stats["best"]["score"]:
                    stats["best"] = selection(
                        x,
                        metrics["score"],
                        metrics["mean_bps"],
                        a.abs_error,
                        method="sweep",
                        parameter=k,
                        value=v,
                        sweep_id=stats["rows"],
                    )
            stats["complete"] = stats["rows"] == len(tests)
            write_json(a.out / "sweep_status.json", stats)
    write_json(a.out / "sweep_status.json", stats)
    return stats


def save_extra_plot(fig, path):
    import matplotlib.pyplot as plt

    tmp = path.with_suffix(".tmp")
    fig.savefig(tmp, dpi=155, format="png", bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)
    os.replace(tmp, path)


def plot_sweeps(out, opts, sweeps):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows = read_rows(out / "sweeps.csv")
    center = sweeps["anchor"]
    fields = sweep_levels(X(**center["x"]), opts["abs_error"])
    labels = dict(
        P="Prior bands P",
        mode="Prediction mode",
        local_sum="Local sum",
        omega="Weight resolution Ω",
        nu_min="Initial exponent ν min",
        nu_max="Final exponent ν max",
        t_inc="Update interval",
        phi="Damping φ / 16",
        psi="Offset ψ / 16",
    )
    nrows = (len(fields) + 1) // 2
    fig, axes = plt.subplots(nrows, 2, figsize=(13, 2.62 * nrows + 1.2), squeeze=False)
    fig.subplots_adjust(
        top=1 - 1.13 / fig.get_figheight(), bottom=0.72 / fig.get_figheight(), hspace=0.66, wspace=0.25
    )
    ink, green, orange = "#16334b", "#007967", "#bd500a"
    fig.suptitle("One parameter at a time", x=0.06, y=0.988, ha="left", weight="bold", fontsize=16, color=ink)
    fig.text(
        0.06,
        0.988 - 0.39 / fig.get_figheight(),
        f"Fixed search winner   /   {center['method'].upper()}   /   seed {center['seed']}   /   "
        f"evaluation {center['id']}   /   score {center['score']:.7f}",
        color=ink,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=green, label="Feasible"),
            Line2D([], [], marker="D", ls="", color=orange, label="Search winner"),
            Line2D([], [], marker="x", ls="", color="#778897", label="Infeasible"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.96, 0.992),
        ncol=3,
        frameon=False,
    )
    for ax, (k, values) in zip(axes.flat, fields.items()):
        group = [r for r in rows if r["parameter"] == k]
        if [r["value"] for r in group] != list(map(str, values)):
            raise ValueError(f"Incomplete sweep log for {k}. Use --resume to regenerate it.")
        pos = np.arange(len(group))
        y = np.array([float(r["delta_score"]) for r in group])
        ok = np.array([r["feasible"] == "True" for r in group])
        ref = np.array([r["is_anchor"] == "True" for r in group])
        ax.grid(False)
        ax.grid(axis="y", color="#dfebee", lw=0.7)
        ax.axhline(0, color="#81949f", linestyle=":", lw=1)
        if k not in ("mode", "local_sum"):
            ax.plot(pos, np.where(ok, y, np.nan), lw=1.3, color=green)
        ax.scatter(pos[ok], y[ok], s=18, color=green, zorder=3)
        ax.scatter(pos[~ok], y[~ok], s=22, marker="x", color="#778897")
        ax.scatter(pos[ref], y[ref], s=42, marker="D", color=orange, zorder=4)
        ticks = (
            ["Wide nbr", "Narrow nbr", "Wide col", "Narrow col"]
            if k == "local_sum"
            else [f"{v}/16" for v in values]
            if k in ("phi", "psi")
            else list(values)
        )
        ax.set_xticks(pos)
        ax.set_xticklabels(ticks, rotation=45 if k in ("phi", "psi") else 0, fontsize=8.5)
        ax.set_title(labels[k], loc="left", fontsize=11, weight="bold", color=ink)
        ax.set_ylabel("Δ score" if opts["rmse_weight"] or opts["sam_weight"] else "Δ bits/sample", fontsize=9)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.6, len(group) - 0.4)
    if len(fields) % 2:
        axes.flat[-1].axis("off")
    fig.text(
        0.06,
        0.012,
        "Negative values improve on the fixed winner. Each panel uses its own scale. Only legal values are shown.",
        color=ink,
    )
    save_extra_plot(fig, out / "sweeps.png")


def redundancy_report(out, rows_by_method, states, sweeps, scenes, plots):
    """Reproducible counts based on logical requests, unaffected by replay/cache timing."""
    rows = [r for group in rows_by_method.values() for r in group]
    ids = {r["profile_id"] for r in rows}
    raw = {tuple(r[k] for k in X.__dataclass_fields__) for r in rows}
    by_seed = []
    for seed in states:
        status = json.loads((out / f"seed_{seed}" / "status.json").read_text())
        for method, stats in status["proposals"].items():
            by_seed.append(dict(seed=int(seed), method=method, **stats))
    table(out / "proposal_counts.csv", by_seed)

    def total(field):
        return sum(d[field] for d in by_seed)

    extra = sweeps.get("new_profiles", 0)
    sweep_rows = sweeps.get("rows", 0)
    savings = dict(
        search_slots=len(rows),
        search_distinct_raw_profiles=len(raw),
        search_distinct_effective_profiles=len(ids),
        repeated_identical_search_slots=len(rows) - len(raw),
        equivalent_search_slots=len(raw) - len(ids),
        search_profile_encodes_saved=len(rows) - len(ids),
        cached_sa_transitions=total("cached_transitions"),
        same_state_retries=total("same_state"),
        already_seen_retries=total("already_seen"),
        sweep_rows=sweep_rows,
        sweep_additional_profiles=extra,
        sweep_rows_reused=sweep_rows - extra,
        distinct_effective_profiles_including_sweeps=len(ids) + extra,
        image_encodes_including_sweeps=(len(ids) + extra) * scenes,
        image_encodes_saved_across_search_slots=(len(rows) - len(ids)) * scenes,
        note="The search slot savings include shared references. Proposal retries and cached SA transitions cost no slots. Sweep reuse includes the centre in each panel.",
    )
    write_json(out / "redundancy.json", savings)
    if plots:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10.1, 4.5))
        labels = [
            "Identical search slots",
            "Equivalent search slots",
            "Cached SA transitions",
            "Same-state retries",
            "Seen-profile retries",
            "Reused sweep rows",
        ]
        values = [
            len(rows) - len(raw),
            len(raw) - len(ids),
            total("cached_transitions"),
            total("same_state"),
            total("already_seen"),
            sweep_rows - extra,
        ]
        bars = ax.barh(
            range(len(labels)), values, color=["#007967"] * 2 + ["#4267a6"] * 3 + ["#bd500a"], height=0.63
        )
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.grid(False)
        ax.grid(axis="x", lw=0.6, color="#dce6ee")
        ax.set_axisbelow(True)
        ax.set_xlim(0, max(1, max(values)) * 1.16)
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=4)
        ax.set_title("Reuse and skipped proposals", loc="left", weight="bold", fontsize=15, pad=34)
        ax.text(
            0,
            1.03,
            f"{len(rows):,} search slots used {len(ids):,} distinct measurements. Sweeps added {extra:,}.",
            transform=ax.transAxes,
            color="#425c74",
        )
        ax.set_xlabel("Count")
        fig.text(
            0.01,
            -0.055,
            "Green counts search slots saved by caching, blue counts moves outside the budget, orange includes repeated sweep centres.",
            fontsize=9,
        )
        save_extra_plot(fig, out / "redundancy.png")
    return savings


def coverage_report(out, opts, rows_by_method, plots):
    """Count requested search settings across seeds. Sweeps and cached SA moves are excluded."""
    from itertools import combinations

    levels = {
        "P": range(16),
        "mode": MODES,
        "local_sum": SUMS,
        "omega": range(4, 20),
        "nu_min": range(-6, 10),
        "nu_max": range(-6, 10),
        "t_inc": INTERVALS,
        "phi": range(16),
        "psi": range(16) if opts["abs_error"] else (0,),
        "theta": (4,),
    }
    names = [k for k, values in levels.items() if len(values) > 1]
    methods = [m for m, rows in rows_by_method.items() if rows]
    if not methods:
        return
    pairs, coverage, freq = [], [], []
    grid = {}
    for m in methods:
        rows = rows_by_method[m]
        y = np.array([float(r["score"]) if str(r["feasible"]) == "True" else np.nan for r in rows])
        indices = {}
        for k, values in levels.items():
            lookup = {str(v): i for i, v in enumerate(values)}
            indices[k] = np.array([lookup[str(r[k])] for r in rows])
            for i, v in enumerate(values):
                mask = indices[k] == i
                n = int(mask.sum())
                scores = y[mask & np.isfinite(y)]
                q = np.percentile(scores, [0, 25, 50, 75, 100]).tolist() if len(scores) else [None] * 5
                freq.append(
                    dict(
                        method=m,
                        parameter=k,
                        value=v,
                        effective_fraction=v / 16 if k in ("phi", "psi") else None,
                        count=n,
                        percent=100 * n / len(rows),
                        feasible_count=len(scores),
                        minimum=q[0],
                        q1=q[1],
                        median=q[2],
                        q3=q[3],
                        maximum=q[4],
                    )
                )
        for a, b in combinations(levels, 2):
            na, nb = len(levels[a]), len(levels[b])
            z = np.bincount(indices[a] * nb + indices[b], minlength=na * nb).reshape(na, nb)
            possible = 0
            for i, va in enumerate(levels[a]):
                for j, vb in enumerate(levels[b]):
                    legal = (a, b) != ("nu_min", "nu_max") or va <= vb
                    possible += int(legal)
                    pairs.append(
                        dict(
                            method=m,
                            parameter_a=a,
                            value_a=va,
                            parameter_b=b,
                            value_b=vb,
                            legal=legal,
                            count=int(z[i, j]),
                        )
                    )
            observed = int(np.count_nonzero(z))
            percent = 100 * observed / possible
            coverage.append(
                dict(
                    method=m,
                    parameter_a=a,
                    parameter_b=b,
                    legal_cells=possible,
                    visited_cells=observed,
                    percent=percent,
                )
            )
            grid[m, a, b] = grid[m, b, a] = percent
    table(out / "parameter_coverage.csv", freq)
    table(out / "parameter_pairs.csv", pairs)
    table(out / "pair_coverage.csv", coverage)
    if not plots:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"sa": "#007967", "random": "#bd500a"}
    titles = {"sa": "Simulated annealing", "random": "Random search"}
    labels = dict(
        P="Prior bands P",
        mode="Prediction mode",
        local_sum="Local sum",
        omega="Weight resolution Ω",
        nu_min="Initial exponent ν min",
        nu_max="Final exponent ν max",
        t_inc="Update interval",
        phi="Effective damping φ / 16",
        psi="Effective offset ψ / 16",
    )
    fixed = "Θ = 4" + ("" if opts["abs_error"] else "   /   ψ = 0")
    note = f"Search settings pooled across seeds, including inactive fields and references.   {fixed}"
    ink = "#16334b"

    def save(fig, name):
        tmp = out / f"{name}.{os.getpid()}.tmp"
        fig.savefig(tmp, dpi=150, format="png", bbox_inches="tight", pad_inches=0.20)
        plt.close(fig)
        os.replace(tmp, out / (name + ".png"))

    key = [Patch(color=colors[m], label=titles[m]) for m in methods]
    weighted = opts.get("sam_weight") or opts.get("rmse_weight")
    score_name = "Penalized score" if weighted else "Rate score (bits/sample)"
    for distribution in (False, True):
        nrow = (len(names) + 1) // 2
        fig, axes = plt.subplots(nrow, 2, figsize=(13, 2.55 * nrow + 1.0))
        fig.subplots_adjust(
            top=1 - 1.05 / fig.get_figheight(), bottom=0.65 / fig.get_figheight(), hspace=0.62, wspace=0.22
        )
        title = "Score distributions by setting" if distribution else "How often each setting was evaluated"
        fig.suptitle(title, x=0.06, y=0.985, ha="left", weight="bold", fontsize=15, color=ink)
        fig.legend(handles=key, loc="upper right", bbox_to_anchor=(0.97, 0.987), ncol=2, frameon=False)
        fig.text(0.06, 0.985 - 0.38 / fig.get_figheight(), note, color=ink, fontsize=10)
        for ax, k in zip(axes.flat, names):
            vals = levels[k]
            x = np.arange(len(vals))
            width = 0.78 / len(methods)
            ax.set_title(labels[k], loc="left", fontsize=11, weight="bold", color=ink)
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.grid(axis="y", color="#dce6ee", linewidth=0.6)
            ax.set_axisbelow(True)
            for j, m in enumerate(methods):
                z = [r for r in freq if r["method"] == m and r["parameter"] == k]
                pos = x + width * (j - (len(methods) - 1) / 2)
                color = colors[m]
                if distribution:
                    q1, med, q3 = (np.array([r[q] for r in z], dtype=float) for q in ("q1", "median", "q3"))
                    good = np.isfinite(med)
                    ax.vlines(pos[good], q1[good], q3[good], linewidth=3.5, alpha=0.55, color=color)
                    ax.scatter(pos[good], med[good], color=color, s=15, zorder=3)
                else:
                    ax.bar(pos, [r["percent"] for r in z], width=width * 0.93, color=color)
            tick = (
                ["Wide nbr", "Narrow nbr", "Wide col", "Narrow col"]
                if k == "local_sum"
                else [f"{v}/16" for v in vals]
                if k in ("phi", "psi")
                else list(vals)
            )
            ax.set_xticks(x)
            ax.set_xticklabels(tick, fontsize=8.5, rotation=45 if k in ("phi", "psi") else 0)
            ax.set_xlim(-0.6, len(vals) - 0.4)
            ax.set_ylabel(score_name if distribution else "Evaluations (%)", fontsize=9)
            if not distribution:
                ax.set_ylim(bottom=0)
        if len(names) % 2:
            axes.flat[-1].axis("off")
        foot = (
            "Dots show feasible medians. Bars span the middle 50%. Other settings vary, so these are associations."
            if distribution
            else "Each method uses its own evaluation count as the denominator. The CSV includes fixed fields."
        )
        fig.text(0.06, 0.004, foot, fontsize=10, color=ink)
        save(fig, "score_distributions" if distribution else "parameter_coverage")

    fig, axes = plt.subplots(1, len(methods), figsize=(6.7 * len(methods) + 0.5, 6.8), squeeze=False)
    fig.subplots_adjust(
        wspace=0.32, top=0.80, bottom=0.10, left=0.20 if len(methods) == 1 else 0.10, right=0.92
    )
    fig.suptitle(
        "Pair coverage across seeds", x=0.04, y=0.99, ha="left", weight="bold", fontsize=15, color=ink
    )
    fig.text(
        0.04, 0.905, "Percent of legal value pairs visited at least once.   " + fixed, color=ink, fontsize=10
    )
    for ax, m in zip(axes[0], methods):
        mat = np.array([[grid.get((m, a, b), np.nan) for b in names] for a in names])
        ax.grid(False)
        img = ax.imshow(mat, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(titles[m], weight="bold", fontsize=11, color=ink, pad=10)
        for (i, j), value in np.ndenumerate(mat):
            if np.isfinite(value):
                ax.text(
                    j,
                    i,
                    f"{value:.1f}".rstrip("0").rstrip("."),
                    va="center",
                    ha="center",
                    fontsize=8,
                    color="white" if value > 60 else ink,
                )
        ax.set_xticks(np.arange(len(names)))
        ax.set_yticks(np.arange(len(names)))
        ax.set_xticklabels(names, fontsize=9, rotation=40, ha="right")
        ax.set_yticklabels(names, fontsize=9)
    fig.colorbar(img, ax=list(axes[0]), shrink=0.88, pad=0.03, fraction=0.045, label="Coverage (%)")
    fig.text(
        0.04,
        -0.02,
        "Counts include inactive fields. Full pair coverage does not imply full joint coverage.",
        fontsize=9,
        color=ink,
    )
    save(fig, "pair_coverage")


def report(out, plots=True):
    """Return the number of distinct profiles in a finished report, or None if incomplete."""
    meta = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != 3:
        raise ValueError("Use the corresponding script version for this results folder.")
    opts = meta["settings"]
    if meta["compare"]:
        rows = read_rows(out / f"seed_{opts['seeds'][0]}" / "per_scene.csv")
        table(out / "comparison.csv", rows)
        print("Fixed profiles compared against the reference. Positive saved_percent means fewer bits.")
        if len(rows) == (len(meta["compare"]) + 1) * len(meta["scenes"]):
            return len({r["profile_id"] for r in rows})
        return
    methods = ["sa", "random"] if opts["method"] == "both" else [opts["method"]]
    traces, curves, summaries, matched, winners = {}, {}, [], [], {}
    states = {}
    rows_by_method = {m: [] for m in methods}
    for seed in opts["seeds"]:
        folder = out / f"seed_{seed}"
        rows = read_rows(folder / "evaluations.csv")
        groups = {m: [r for r in rows if r["method"] == m] for m in methods}
        n = min(map(len, groups.values()))
        if not n:
            continue
        status = folder / "status.json"
        state = json.loads(status.read_text(encoding="utf-8")) if status.exists() else {}
        reason = state.get("reason", "running")
        if state.get("evaluations_per_method") != n:
            reason = "running"
        states[str(seed)] = reason
        traces[seed] = read_rows(folder / "trace.csv")
        bests = {}
        for method, records in groups.items():
            records = records[:n]
            rows_by_method[method].extend(records)
            energies = [float(r["score"]) if r["feasible"] == "True" else math.inf for r in records]
            curve = np.minimum.accumulate(energies)
            curves[seed, method] = curve
            k = int(np.argmin(energies))
            r = records[k]
            best = None if not math.isfinite(energies[k]) else energies[k]
            bests[method] = best
            summary = dict(
                seed=seed,
                method=method,
                evaluations=n,
                stop=("paired_" + reason if method == "random" and len(methods) > 1 else reason),
                best_id=k + 1 if best is not None else None,
                best_score=best,
                mean_bps=float(r["mean_bps"]) if best is not None else None,
                reference_bps=float(records[0]["mean_bps"]),
                reheats=state.get("reheats", 0) if method == "sa" else 0,
            )
            if best is not None:
                summary["gain_bps"] = summary["reference_bps"] - summary["mean_bps"]
                point = {
                    key: r[key] if key in ("mode", "local_sum") else int(r[key])
                    for key in X.__dataclass_fields__
                }
                if method not in winners or best < winners[method]["score"]:
                    winners[method] = dict(
                        seed=seed,
                        A=int(r["A"]),
                        method=method,
                        id=k + 1,
                        x=point,
                        **profile_fields(X(**point)),
                        score=best,
                        mean_bps=summary["mean_bps"],
                        feasible=True,
                    )
            else:
                summary["gain_bps"] = None
            summaries.append(summary)
        if len(methods) == 2 and all(v is not None for v in bests.values()):
            matched.append(
                dict(
                    seed=seed,
                    budget_each=n,
                    sa=bests["sa"],
                    random=bests["random"],
                    random_minus_sa=bests["random"] - bests["sa"],
                )
            )
    if not curves:
        print("No complete profiles yet.")
        return
    table(out / "seed_summary.csv", summaries)
    table(out / "matched_scores.csv", matched)
    common = min(map(len, curves.values()))
    stats = {}
    for method in methods:
        series = [c for (s, m), c in curves.items() if m == method]
        stats[method] = dict(
            at_actual_stop=describe([c[-1] for c in series]),
            at_common_budget=describe([c[common - 1] for c in series]),
        )
        if method in winners:
            write_json(out / f"best_{method}.json", winners[method])
    if matched:
        stats["random_minus_sa"] = dict(
            at_actual_stop=describe([r["random_minus_sa"] for r in matched]),
            at_common_budget=describe(
                [curves[s, "random"][common - 1] - curves[s, "sa"][common - 1] for s in traces]
            ),
        )
    sweep_file = out / "sweep_status.json"
    sweeps = json.loads(sweep_file.read_text()) if sweep_file.exists() else {}
    completed = len(states) == len(opts["seeds"]) and all(
        v in ("budget", "practical_stop") for v in states.values()
    )
    if winners and completed:
        chosen = min(winners.values(), key=lambda w: w["score"])
        write_json(out / "best_search.json", chosen)
        if opts["no_sweeps"] or sweeps.get("complete"):
            overall = sweeps.get("best", chosen)
            write_json(out / "best_overall.json", overall)
            write_json(out / "best_min_theta.json", dict(overall, x=overall["x_min_theta"]))
    savings = redundancy_report(out, rows_by_method, states, sweeps, len(meta["scenes"]), plots)
    # Count effective profiles from the logs. The checkpoint directory is temporary.
    measured = savings["distinct_effective_profiles_including_sweeps"]
    write_json(
        out / "summary.json",
        dict(
            common_budget_per_seed=common,
            states=states,
            seed_statistics=stats,
            winners=winners,
            search_complete=completed,
            sweeps=sweeps,
            redundancy=savings,
            distinct_measured_profiles=measured,
            logical_evaluations=sum(r["evaluations"] for r in summaries),
        ),
    )
    for m in methods:
        if m in winners:
            print(
                f"{m}: best observed {winners[m]['score']:.8f}, seed {winners[m]['seed']}. "
                f"Median at {common} evaluations: {stats[m]['at_common_budget'].get('median')}"
            )
    if plots:
        figures(out, opts, traces, curves, common, methods)
        if sweeps.get("complete"):
            plot_sweeps(out, opts, sweeps)
    coverage_report(out, opts, rows_by_method, plots)
    print(
        f"Search slots {savings['search_slots']:,}, distinct search measurements "
        f"{savings['search_distinct_effective_profiles']:,}, extra sweep profiles "
        f"{savings['sweep_additional_profiles']:,}."
    )
    if completed and not winners:
        print("No feasible profile found. There is no winner to sweep.")
    if completed and (not winners or opts["no_sweeps"] or sweeps.get("complete")):
        return measured


def figures(out, opts, traces, curves, common, methods):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelcolor": "#1b3852",
            "text.color": "#16334b",
            "axes.titlecolor": "#16334b",
            "axes.grid": True,
            "grid.color": "#dce6ee",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    teal, orange, blue, ink = "#007967", "#bd500a", "#4267a6", "#142f46"

    def save(fig, name):
        tmp = out / (name + f".{os.getpid()}.tmp")
        fig.savefig(tmp, dpi=160, format="png", bbox_inches="tight", pad_inches=0.23)
        plt.close(fig)
        os.replace(tmp, out / (name + ".png"))

    def legend(colors, labels):
        return [Line2D([0], [0], color=c, lw=2.3, label=l) for c, l in zip(colors, labels)]

    plain = not opts["sam_weight"] and not opts["rmse_weight"]
    label = (
        opts["score"].replace("-", " ").capitalize() + " rate (bits/sample)" if plain else "Penalized score"
    )
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for method in methods:
        color = teal if method == "sa" else orange
        stack = np.array([v[:common] for (s, m), v in curves.items() if m == method])
        stack[~np.isfinite(stack)] = np.nan
        steps = np.arange(1, common + 1)
        q = np.full((3, common), np.nan)
        good = np.isfinite(stack).all(axis=0)
        if good.any():
            q[:, good] = np.percentile(stack[:, good], [25, 50, 75], axis=0)
        ax.fill_between(steps, q[0], q[2], step="post", color=color, alpha=0.16)
        ax.step(
            steps,
            q[1],
            where="post",
            color=color,
            lw=2.1,
            label="Simulated annealing" if method == "sa" else "Random search",
        )
    ax.set_title("Best score so far  |  Equal evaluation budgets", loc="left", weight="bold", pad=15)
    ax.set_xlabel("Distinct configurations evaluated per seed")
    ax.set_ylabel(label)
    ax.legend(frameon=False)
    ax.text(
        0,
        -0.23,
        f"{len(traces)} seed(s)   /   Median and middle 50%   /   Shared prefix through {common} evaluations",
        transform=ax.transAxes,
        color="#425c74",
    )
    save(fig, "search_comparison")
    if "sa" not in methods:
        return
    size = max(3.7, 2.15 * len(traces) + 1.25)
    fig, axes = plt.subplots(len(traces), 1, figsize=(11, size), squeeze=False)
    diag, panels = plt.subplots(len(traces), 2, figsize=(12, size), squeeze=False)
    fig.suptitle("Annealing trajectories", x=0.045, ha="left", weight="bold", fontsize=15)
    diag.suptitle("Temperature and acceptance", x=0.045, ha="left", weight="bold", fontsize=15)
    top = 1 - 0.9 / size
    fig.subplots_adjust(top=top, bottom=0.55 / size, hspace=0.52)
    diag.subplots_adjust(top=top, bottom=0.55 / size, hspace=0.58, wspace=0.23)
    fig.legend(
        handles=legend([blue, teal, orange], ["Current score", "Best score", "Reheat"]),
        loc="upper right",
        ncol=3,
        frameon=False,
    )
    diag.legend(
        handles=legend(
            [ink, teal, blue, orange], ["Temperature", "All fresh moves", "Uphill only", "Reheat"]
        ),
        loc="upper right",
        ncol=4,
        frameon=False,
    )
    for i, (seed, t) in enumerate(traces.items()):
        ax = axes[i, 0]
        left, right = panels[i]
        e = [int(r["unique_evals"]) for r in t]
        ax.plot(e, [float(r["current_score"]) for r in t], color=blue, lw=0.9, alpha=0.75)
        ax.plot(e, [float(r["best_score"] or "nan") for r in t], color=teal, lw=1.9)
        ax.set_title(f"Seed {seed}   /   {label}", loc="left", fontsize=10)
        left.set_title(f"Seed {seed}   /   Temperature (log scale)", loc="left", fontsize=10)
        right.set_title(f"Acceptance over up to {opts['window']} fresh moves (%)", loc="left", fontsize=10)
        u = [r for r in t if r["phase"] == "anneal" and r["cached"] == "False"]
        x = [int(r["unique_evals"]) for r in u]
        if x:
            left.semilogy(x, [float(r["temperature"]) for r in u], color=ink, lw=1.8)
        for field, c in [("recent_acceptance", teal), ("recent_uphill_acceptance", blue)]:
            right.plot(x, [100 * float(r[field] or "nan") for r in u], color=c, lw=1.25)
        right.axhline(100 * opts["accept_threshold"], color="#768596", ls=":", lw=1)
        right.set_ylim(-3, 103)
        for r in read_rows(out / f"seed_{seed}" / "windows.csv"):
            if r["action"] == "reheat":
                for p in (ax, left, right):
                    p.axvline(int(r["evaluation"]), color=orange, lw=1.1, ls="--")
        if i == len(traces) - 1:
            for p in (ax, left, right):
                p.set_xlabel("Distinct configurations evaluated")
    save(fig, "convergence")
    save(diag, "temperature_acceptance")


def self_test():
    """Compare fast bodies bit for bit against the original predictor and encoder."""
    rng = np.random.default_rng(51)
    a = rng.integers(0, 65536, (6, 8, 6), dtype=np.uint16)
    b = (2000 + np.indices((6, 8, 6)).sum(axis=0)).astype(np.uint16)
    cases = 0
    for i in range(8):
        for A in (0, 3):
            theta = (0, 3, 4)[i % 3]
            x = X(
                P=(0, 3, 15, 1)[i // 2],
                mode=MODES[i % 2],
                local_sum=SUMS[i // 2],
                nu_min=-6,
                nu_max=9,
                t_inc=16,
                omega=4 if i % 3 else 19,
                theta=theta,
                phi=(1 << theta) - 1,
                psi=(1 << theta) - 1 if A else 0,
            ).check(A)
            for cube in (a, b):
                params = (False, x.P, x.local_sum, x.mode, (A, 0), 16)
                h, n, packed, st = ps.compress_bits(cube, *params, engine="fast", overrides=x.overrides())
                h2, n2, raw, _ = ps.compress_bits(
                    cube.astype(np.int64), *params, lean=False, engine="model", overrides=x.overrides()
                )
                if (h, n) != (h2, n2) or fast.bits_to01(packed, n) != raw.to01():
                    raise RuntimeError(f"Fast/reference mismatch, A={A}, X={x}")
                if st["max_abs_err"] > A or st["bound_violations"]:
                    raise RuntimeError("Error limit violated")
                cases += 1
    q = np.array([[[3, 4], [0, 0], [0, 1]]], dtype=np.uint16)
    s, ignored, lost = spectral_angle(q, np.array([[[3, 4], [0, 1], [0, 0]]], dtype=np.uint16))
    if abs(s - 45) > 1e-7 or (ignored, lost) != (1, 1):
        raise RuntimeError("Spectral-angle test failed")
    from types import SimpleNamespace

    m = Monitor(
        SimpleNamespace(
            window=2,
            min_evals=4,
            budget=20,
            tol=0.001,
            patience=2,
            accept_threshold=0.05,
            max_reheats=1,
            no_early_stop=False,
            reheat_factor=5.0,
        ),
        3.0,
    )
    actions = [
        e["action"] for i in range(1, 9) if (e := m.observe(i, 3.0, False, True, 0.01, 1.0)) is not None
    ]
    if actions != ["continue", "reheat", "continue", "practical_stop"]:
        raise RuntimeError("Reheating and termination test failed")
    for A in (0, 3):
        x = X(psi=14 if A else 0)
        old = replace(x, phi=3, psi=7 if A else 0, theta=3)
        if old.grid() != x or x.compact() != old:
            raise RuntimeError("Coefficient conversion changed the reference")
        for p in range(16):
            for qval in range(16 if A else 1):
                point = replace(x, phi=p, psi=qval)
                c = point.compact()
                if c.grid() != point or c.theta and not (c.phi | c.psi) & 1:
                    raise RuntimeError("Minimum precision check failed")
        rng2 = random.Random(78)
        profiles = [draw(rng2, A) for _ in range(1024)]
        if (
            any(z.check(A).theta != 4 for z in profiles)
            or {z.phi for z in profiles} != set(range(16))
            or {z.psi for z in profiles} != set(range(16 if A else 1))
        ):
            raise RuntimeError("Incomplete coefficient grid")

        # Verify representative equivalences against the encoder, including
        # inactive/frozen weights, t_inc, and equivalence across resolutions.
        def payload(z, A=A):
            h, n, packed, st = ps.compress_bits(
                a, False, z.P, z.local_sum, z.mode, (A, 0), 16, engine="fast", overrides=z.overrides()
            )
            return (h, n, fast.bits_to01(packed, n), st["sse"])

        for x1, x2 in [
            (old, x),
            (replace(x, P=0, omega=4), replace(x, P=0, omega=19, nu_max=8)),
            (replace(x, nu_min=4), replace(x, nu_min=4, t_inc=2048)),
            (replace(x, omega=4, nu_min=6, nu_max=9), replace(x, omega=4, nu_min=8, nu_max=8, mode="FULL")),
            (replace(x, phi=0, psi=0), replace(x, phi=0, psi=1 if A else 0)),
        ]:
            if x1.check(A).key(38, 5, A) != x2.check(A).key(38, 5, A) or payload(x1) != payload(x2):
                raise RuntimeError(f"Profile equivalence failed: {x1} / {x2}")
    print(f"PASS: {cases} bitstream comparisons, bounds, SAM, stopping, grid and equivalence checks.")


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=".", help="hypso_ccsds123 repository root")
    p.add_argument("--images", nargs="+", help="files, globs, or flat folders of NetCDF or named raw cubes")
    p.add_argument("--nc-var", default="products/dn")
    p.add_argument("--nc-axes", help="stored order, e.g. yxz, if dimensions are ambiguous")
    r = p.add_mutually_exclusive_group()
    r.add_argument("--center-crop", help="HEIGHTxWIDTH, default 128x128")
    r.add_argument("--crop", help="Y0:Y1,X0:X1, zero based, end excluded")
    r.add_argument("--full-image", action="store_true")
    p.add_argument("--bands", help="Z0:Z1, end excluded, default all bands")
    p.add_argument("--abs-error", type=int, default=3, help="fixed A in DN, 0 for lossless")
    p.add_argument("--start", help="JSON containing all ten X fields, or a previous best.json at this A")
    p.add_argument("--evaluate", nargs="+", help="compare fixed JSON profiles against start, no optimization")
    p.add_argument("--method", choices=["sa", "random", "both"], default="sa")
    limits = p.add_mutually_exclusive_group()
    limits.add_argument(
        "--total", type=int, help="total search slots, split evenly over seeds and methods. Sweeps are extra."
    )
    limits.add_argument("--budget", type=int, help="distinct profiles PER SEED per method (default 60)")
    limits.add_argument(
        "--per-method", type=int, help="total distinct profile slots per method, split evenly over seeds"
    )
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="single seed, default 42")
    seeds.add_argument("--seeds", type=int, nargs="+", help="independent chain seeds")
    p.add_argument(
        "--pilot", type=int, default=8, help="calibration neighbors, capped at floor((budget-1)/3)"
    )
    p.add_argument("--t-start", type=float, help="explicit temperature, disables pilot")
    p.add_argument("--t-end", type=float, help="default 0.01 times starting temperature")
    p.add_argument("--score", choices=("mean", "pooled", "worst", "worst-delta"), default="mean")
    p.add_argument("--sam", action="store_true", help="record mean spectral angle per scene in degrees")
    p.add_argument("--sam-weight", type=float, default=0.0, help="bps per degree of mean scene SAM")
    p.add_argument("--rmse-weight", type=float, default=0.0, help="bps per DN of mean scene RMSE")
    p.add_argument("--max-sam-deg", type=float, help="hard ceiling on every scene's mean SAM in degrees")
    p.add_argument(
        "--workers", type=int, default=1, help="total processes across all images, seeds and methods"
    )
    p.add_argument("--out", type=Path, help="new output directory")
    p.add_argument("--resume", action="store_true", help="replay completed evaluations from identical run")
    p.add_argument(
        "--keep-measurements", action="store_true", help="retain per-profile checkpoints after success"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="inspect selected inputs and budget, no compression"
    )
    p.add_argument("--verify", action="store_true", help="run synthetic reference checks before the study")
    p.add_argument(
        "--self-test", action="store_true", help="only run synthetic checks, no input files needed"
    )
    p.add_argument(
        "--hypso-five",
        action="store_true",
        help="find Bangladesh, Doha, Finnmark, Lisbon and Santarem NetCDF captures recursively",
    )
    p.add_argument("--min-evals", type=int, default=200)
    p.add_argument("--window", type=int, default=100, help="disjoint windows of fresh annealing evaluations")
    p.add_argument("--tol", type=float, default=0.001, help="window best-score improvement threshold")
    p.add_argument("--accept-threshold", type=float, default=0.05, help="fraction of fresh SA moves accepted")
    p.add_argument("--patience", type=int, default=2, help="consecutive quiet windows")
    p.add_argument("--max-reheats", type=int, default=1, help="use zero to disable reheats")
    p.add_argument(
        "--reheat-factor", type=float, default=5.0, help="raise to at least half the initial T, capped at T0"
    )
    p.add_argument("--no-sweeps", action="store_true", help="skip the independent post-search sweeps")
    p.add_argument("--no-early-stop", action="store_true", help="use full budget even after a plateau")
    p.add_argument("--max-hours", type=float, help="soft pause per invocation, finishes in-flight pairs")
    p.add_argument("--scratch-dir", help="directory for temporary shared DN snapshots (default system temp)")
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--report-only", action="store_true", help="regenerate summary and plots in --out")
    p.add_argument("--no-plots", action="store_true", help="defer matplotlib plots to --report-only")
    a = p.parse_args()
    if a.report_only:
        if not a.out or not (a.out / "manifest.json").is_file():
            p.error("Use --report-only --out <existing v3 results folder>.")
        return a
    if a.seeds is None:
        a.seeds = [42 if a.seed is None else a.seed]
    del a.seed
    if len(set(a.seeds)) != len(a.seeds):
        p.error("Seeds must be distinct.")
    if a.total is not None:
        divisor = len(a.seeds) * (2 if a.method == "both" else 1)
        if a.total % divisor:
            p.error("--total must divide evenly across seeds and methods.")
        a.budget = a.total // divisor
    if a.per_method is not None:
        if a.per_method % len(a.seeds):
            p.error("--per-method must divide evenly over the seeds.")
        a.budget = a.per_method // len(a.seeds)
    if a.budget is None:
        a.budget = 60
    if a.evaluate and len(a.seeds) != 1:
        p.error("Fixed profile validation only needs one seed. Omit --seeds.")
    if min(a.min_evals, a.window, a.patience, a.log_every) < 1 or a.max_reheats < 0:
        p.error("Use positive evaluation/window counts and nonnegative --max-reheats.")
    if not (0 < a.accept_threshold <= 1 and 0 < a.tol < math.inf and 1 < a.reheat_factor < math.inf):
        p.error("Invalid acceptance threshold, improvement tolerance or reheat factor.")
    if a.max_hours is not None and not 0 < a.max_hours < math.inf:
        p.error("Use a positive finite --max-hours.")
    if not a.self_test and (not a.images or (not a.out and not a.dry_run)):
        p.error("Provide --images and --out, or use --self-test.")
    if not 0 <= a.abs_error < 2**15 or a.budget < 2 or a.workers < 1 or a.pilot < 0:
        p.error("A must be 0..32767, budget >=2, workers >=1 and pilot >=0.")
    if any(not math.isfinite(v) or v < 0 for v in (a.sam_weight, a.rmse_weight)):
        p.error("Weights must be finite and nonnegative.")
    if a.max_sam_deg is not None and not 0 <= a.max_sam_deg <= 90:
        p.error("--max-sam-deg must lie between 0 and 90.")
    if any(v is not None and not (math.isfinite(v) and v > 0) for v in (a.t_start, a.t_end)):
        p.error("Use positive finite temperatures.")
    if a.t_start is not None and a.t_end is not None and a.t_end > a.t_start:
        p.error("End temperature must not exceed starting temperature.")
    if not (a.center_crop or a.full_image or a.crop):
        a.center_crop = "128x128"
    if a.center_crop:
        try:
            h, w = map(int, a.center_crop.lower().split("x"))
            if min(h, w) < 2:
                raise ValueError
        except ValueError:
            p.error("Use --center-crop HEIGHTxWIDTH, at least 2x2.")
    a.sam = bool(a.sam or a.sam_weight or a.max_sam_deg is not None)
    a.model_dir = str(Path(a.model_dir).resolve())
    return a


@contextmanager
def run_lock(out):
    # Advisory lock on the target directory on Linux. No stale lock after a crash.
    if os.name != "posix":
        yield
        return
    import fcntl

    out.mkdir(parents=True, exist_ok=True)
    fd = os.open(out, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Another search is using this results directory.") from exc
        yield
    finally:
        os.close(fd)


def execute(a, info, start, compare, scratch, began):
    prepare(a.out, manifest(a, info, start, compare), a.resume)
    init = (a.model_dir, a.nc_var, a.nc_axes)
    with ProcessPoolExecutor(
        max_workers=a.workers, initializer=worker_init, initargs=init, mp_context=mp.get_context("spawn")
    ) as pool:
        b = Broker(a, info, pool, scratch, began)

        def interrupt(sig, frame):
            if b.stop.is_set():
                raise KeyboardInterrupt
            b.stop.set()
            print("Pause requested. Completing current profile pairs and saving results.", flush=True)

        old = signal.signal(signal.SIGINT, interrupt)
        try:
            with ThreadPoolExecutor(max_workers=len(a.seeds)) as threads:
                jobs = [threads.submit(Chain(a, seed, b).run, start, compare) for seed in a.seeds]
                results = [f.result() for f in as_completed(jobs)]
            paused = any(r["reason"] == "paused" for r in results)
            if not paused and not compare and not a.no_sweeps:
                # Iterate methods first, then seeds, for deterministic tie breaking.
                ranked = {r["seed"]: r["best"] for r in results}
                eligible = [ranked[s][m] for m in ("sa", "random") for s in a.seeds if ranked[s].get(m)]
                if eligible:
                    top = min(eligible, key=lambda rec: rec["score"])
                    winner = selection(
                        X(**top["x"]),
                        top["score"],
                        top["mean_bps"],
                        a.abs_error,
                        seed=top["seed"],
                        method=top["method"],
                        id=top["id"],
                    )
                    sweep = run_sweeps(b, start, winner)
                    paused = not sweep["complete"]
        finally:
            signal.signal(signal.SIGINT, old)
    paused = paused or b.stop.is_set()
    session = dict(
        ended_utc=datetime.now(timezone.utc).isoformat(),
        wall_seconds=perf_counter() - began,
        workers_requested=a.workers,
        worker_processes_used=len(b.pids),
        new_profile_encodes=b.fresh,
        new_image_encodes=b.fresh * len(info),
        previous_profiles=b.prior,
        paused=paused,
    )
    write_json(a.out / "last_session.json", session)
    reported = report(a.out, not a.no_plots)
    if paused:
        print("PAUSED. Repeat the same command with --resume. The wall-time allowance resets per invocation.")
        return
    if reported != len(b.profile_ids):
        raise ValueError("Incomplete report or profile count mismatch. Checkpoints retained for --resume.")
    # Mark success before pruning so an accidental --resume cannot truncate the logs.
    write_json(a.out / "last_session.json", dict(session, finalized=True))
    if not a.keep_measurements:
        remove_checkpoints(a.out, b.profile_ids)
    print("Finished. See", a.out)


def main():
    began = perf_counter()
    a = arguments()
    if a.report_only:
        with run_lock(a.out):
            report(a.out, not a.no_plots)
        return
    init_codec(a.model_dir, a.nc_var, a.nc_axes)
    if a.self_test:
        self_test()
        return
    if not a.no_plots and not a.dry_run and not a.evaluate:
        import matplotlib

        matplotlib.use("Agg")
    start = read_x(a.start, a.abs_error) if a.start else X(psi=14 if a.abs_error else 0)
    if not a.evaluate:
        start = start.grid()
    compare = [read_x(f, a.abs_error) for f in a.evaluate or []]
    with tempfile.TemporaryDirectory(dir=a.scratch_dir, prefix="hypso_sa_") as scratch:
        info = scenes(a, None if a.dry_run else scratch)
        count = len(compare) + 1 if compare else a.budget * len(a.seeds) * (2 if a.method == "both" else 1)
        print(f"A={a.abs_error} DN | {a.score} rate | {a.workers} workers shared by {len(a.seeds)} seed(s)")
        if not compare:
            print(f"Methods={a.method}, seed(s)={a.seeds}, cap={a.budget} per seed per method.")
        print(
            f"Search or validation before reuse/early stop: {count} profiles x {len(info)} images = "
            f"{count * len(info)} scene encodes. Shared inputs {sum(math.prod(s['shape']) * 2 for s in info) / 2**30:.2f} GiB."
        )
        if not compare and not a.no_sweeps:
            print(
                f"Independent sweeps follow the search (up to {101 if a.abs_error else 86} extra profiles before reuse)."
            )
        print("Reference:", asdict(start), flush=True)
        if a.dry_run:
            return
        if a.verify:
            self_test()
        with run_lock(a.out):
            execute(a, info, start, compare, scratch, began)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Interrupted. Re-run with --resume to reuse complete measurements.")
    except (ValueError, FileNotFoundError, ImportError) as exc:
        raise SystemExit(f"Error: {exc}")
