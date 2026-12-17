#!/usr/bin/env python3
"""Search HYPSO-1 CCSDS 123 profiles by scene class. See SCENE_STUDY.md.

Pilot from the repository root:
python -u hypso_scene_anneal.py --images data --five --verify --workers 8 --out results/scene_pilot
"""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
# ruff: noqa: E402
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from hypso_scene import codec, data, tiles
from hypso_scene.search import Engine, dump, optimize, table
from hypso_scene.validation import check, measure_reference, saving


def arguments():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, default=Path("."), help="hypso_ccsds123 root with v3 and tools")
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--images", type=Path, nargs="+", help="one or more folders or *-l1a.nc files (default data)"
    )
    src.add_argument("--pairs", type=Path, help="CSV with scene,cube,mask columns and paths relative to CSV")
    p.add_argument(
        "--masks", type=Path, nargs="+", help="one or more mask folders (default alongside images)"
    )
    p.add_argument(
        "--five",
        "--hypso-five",
        action="store_true",
        help="select exactly the original five v3 acquisitions",
    )
    p.add_argument(
        "--skip-unlabeled", action="store_true", help="explicitly skip missing masks in directory mode"
    )
    p.add_argument("--mask-codes", type=int, nargs=3, metavar=("WATER", "LAND", "CLOUD"))
    p.add_argument("--mask-layout", choices=["yx", "xy"], default="yx")
    p.add_argument(
        "--mode",
        choices=["within", "pooled", "loo"],
        default="within",
        help="independent per image, pooled spatial split, or leave one image out",
    )
    p.add_argument("--tile", type=int, default=64)
    p.add_argument("--purity", type=float, default=0.95)
    p.add_argument(
        "--saturation-dn", type=int, default=35013, help="near-saturation if any band reaches this DN"
    )
    p.add_argument("--max-saturated", type=float, default=0.01, help="higher tile fractions route to global")
    p.add_argument("--gap", type=int, default=1, help="complete guard rows or columns between train and test")
    p.add_argument(
        "--train-per-class", type=int, default=2, help="maximum training tiles per class per capture"
    )
    p.add_argument(
        "--test-per-class",
        type=int,
        default=0,
        help="maximum validation tiles per class per image, 0=all",
    )
    p.add_argument("--split-seed", type=int, default=7)
    p.add_argument("--abs-error", type=int, default=10)
    p.add_argument(
        "--budget",
        type=int,
        default=48,
        help="SA configurations per seed, target and fold, including start",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22])
    p.add_argument("--pilot", type=int, default=8, help="temperature calibration points per chain")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--start", type=Path, help="optional v3 start JSON at the selected A")
    p.add_argument(
        "--whole-sa",
        type=Path,
        metavar="BEST_SA_JSON",
        help="fixed full-image SA winner from a previous Hybrid run, used only for comparison",
    )
    p.add_argument(
        "--expect-whole-bps",
        type=float,
        help="verify the re-encoded whole-image mean against this rate before starting SA",
    )
    p.add_argument(
        "--rescore-all",
        action="store_true",
        help="select winners on all training tiles after the small-sample SA searches",
    )
    p.add_argument(
        "--reuse-search",
        type=Path,
        help="reuse search.csv from a completed matching run and reevaluate its finalists",
    )
    p.add_argument("--no-full", action="store_true", help="skip full-scene accounting")
    p.add_argument(
        "--frame-bits",
        type=int,
        default=32,
        help="assumed framing per independent tile for both methods",
    )
    p.add_argument("--route-bits", type=int, default=0, help="additional signaling per adaptive tile")
    p.add_argument("--out", type=Path)
    p.add_argument("--scratch-dir", type=Path)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument(
        "--inspect", action="store_true", help="check masks, splits, previews and planned budget only"
    )
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--report-only", action="store_true", help="recreate summary charts from saved CSV files")
    p.add_argument("--resume", action="store_true", help="replay the same interrupted run using saved costs")
    p.add_argument("--keep-checkpoints", action="store_true")
    a = p.parse_args()
    a.model_dir = a.model_dir.resolve()
    if a.self_test:
        return a
    if not a.out:
        p.error("--out is required")
    if a.whole_sa and a.no_full:
        p.error("--whole-sa requires full-image accounting. Remove --no-full.")
    if a.expect_whole_bps is not None and (
        not a.whole_sa or not math.isfinite(a.expect_whole_bps) or a.expect_whole_bps <= 0
    ):
        p.error("--expect-whole-bps requires --whole-sa and a finite positive rate.")
    if a.pairs and (a.five or a.masks or a.skip_unlabeled):
        p.error("--pairs already selects all cubes and masks")
    if a.resume and a.inspect:
        p.error("Inspection requires a new output folder.")
    if a.reuse_search and a.inspect:
        p.error("--reuse-search is for scoring, not inspection")
    if not (
        0 <= a.abs_error <= 32767
        and 0.5 < a.purity <= 1
        and 0 <= a.max_saturated <= 1
        and 1 <= a.saturation_dn <= 65536
    ):
        p.error("Check error bound, purity (>0.5), saturation fraction and DN threshold")
    if (
        min(a.pilot, a.gap, a.frame_bits, a.route_bits, a.test_per_class, a.log_every) < 0
        or min(a.train_per_class, a.workers) < 1
    ):
        p.error("Invalid count, budget or number of workers")
    if a.budget < 2 or a.tile < 2 or len(set(a.seeds)) != len(a.seeds):
        p.error("Use a budget and tile size >=2 and unique seeds")
    return a


def hash_file(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_reference(a, v3):
    """Use the unmodified SA winner, including its original coefficient resolution."""
    raw = a.whole_sa.read_bytes()
    record = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(record, dict) or record.get("method") != "sa" or record.get("feasible") is not True:
        raise ValueError("--whole-sa expects a feasible best_sa.json from a full-image SA run.")
    if record.get("A") != a.abs_error:
        raise ValueError(f"Whole-image SA winner has A={record.get('A')}, expected A={a.abs_error}.")
    # Earlier full-image runs used the fixed Hybrid encoder and omitted this field.
    if record.get("encoder", "hybrid") != "hybrid":
        raise ValueError("--whole-sa supports the Hybrid full-image experiment.")
    x = record.get("x")
    if not isinstance(x, dict) or set(x) != set(v3.X.__dataclass_fields__):
        raise ValueError("Whole-image SA winner needs the complete X vector.")
    return dict(
        source=a.whole_sa.name,
        sha256=hashlib.sha256(raw).hexdigest(),
        method="sa",
        seed=record.get("seed"),
        id=record.get("id"),
        A=a.abs_error,
        encoder="hybrid",
        x=asdict(v3.X(**x).check(a.abs_error)),
        archived_mean_bps=record.get("mean_bps"),
        expected_mean_bps=a.expect_whole_bps,
    )


def provenance(a, info):
    here = Path(__file__).resolve().parent
    src = a.model_dir / "ccsds123_i2_hlm"
    core = [
        a.model_dir / "hypso_anneal_v3.py",
        a.model_dir / "tools/p_sweep/p_sweep.py",
        a.model_dir / "tools/p_sweep/fast_engine.py",
        *sorted(src.glob("*.py")),
        *sorted((src / "hybrid_encoder_tables").glob("*.txt")),
    ]
    scripts = [
        Path(__file__).resolve(),
        here / "fetch_scene_data.py",
        *sorted((here / "hypso_scene").glob("*.py")),
    ]
    omit = {
        "images",
        "pairs",
        "masks",
        "out",
        "model_dir",
        "scratch_dir",
        "resume",
        "keep_checkpoints",
        "workers",
        "verify",
        "self_test",
        "no_plots",
        "report_only",
        "log_every",
        "start",
        "whole_sa",
        "expect_whole_bps",
        "reference",
        "reuse_search",
    }
    config = {k: v for k, v in vars(a).items() if k not in omit}
    return dict(
        settings=config,
        whole_reference=a.reference,
        inputs=info,
        codec=codec.SETTINGS,
        start_sha256=hash_file(a.start) if a.start else None,
        reused_search_sha256=hash_file(a.reuse_search / "search.csv") if a.reuse_search else None,
        code={str(p.relative_to(here)): hash_file(p) for p in scripts},
        upstream={str(p.relative_to(a.model_dir)): hash_file(p) for p in core} if not a.inspect else {},
        software=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            **{k: __import__(k).__version__ for k in ("numba", "bitarray") if not a.inspect},
        ),
    )


def load_history(a, v3):
    if not a.reuse_search:
        return None
    root = a.reuse_search
    if not (root / "COMPLETE.json").is_file():
        raise ValueError("Supply a completed run to --reuse-search.")
    before = json.loads((root / "manifest.json").read_text())
    now = json.loads((a.out / "manifest.json").read_text())
    ignored = {
        "rescore_all",
        "test_per_class",
        "no_full",
        "frame_bits",
        "route_bits",
        "five",
        "skip_unlabeled",
    }

    def selection(m):
        return {k: v for k, v in m["settings"].items() if k not in ignored}

    if (
        any(before[k] != now[k] for k in ("inputs", "upstream", "codec", "start_sha256"))
        or selection(before) != selection(now)
        or hash_file(root / "tiles.csv") != hash_file(a.out / "tiles.csv")
    ):
        raise ValueError("Source run has incompatible inputs, model, split or search settings.")
    logs = defaultdict(list)
    with (root / "search.csv").open(newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            for k in ("seed", "step", "P", "nu_min", "nu_max", "t_inc", "omega", "phi", "psi", "theta"):
                r[k] = int(r[k])
            v3.X(**{k: r[k] for k in v3.X.__dataclass_fields__}).check(a.abs_error)
            r["score"] = float(r["score"])
            if not np.isfinite(r["score"]) or r["score"] != min(
                float(r[e]) for e in ("hybrid", "sample", "block")
            ):
                raise ValueError("Invalid search score.")
            logs[r["fold"]].append(r)
    return logs


def prepare(a, scratch):
    info = []
    sources = {}
    all_tiles = {}
    coverage = []
    for i, (s, cube_path, mask_path) in enumerate(tiles.pairs(a)):
        cube = data.load_cube(cube_path)
        mask = data.load_mask(mask_path, cube.shape[:2], a.mask_codes, a.mask_layout)
        if np.all(mask == 255):
            raise ValueError(f"{s}: no known mask labels")
        rows = tiles.partition(cube, mask, s, a)
        all_tiles[s] = rows
        digest = hashlib.sha256(memoryview(cube)).hexdigest()
        if any(r["dn_sha256"] == digest for r in info):
            raise ValueError(f"{s}: duplicate cube in study")
        info.append(
            dict(
                scene=s,
                cube=cube_path.name,
                mask=mask_path.name,
                shape=list(cube.shape),
                dn_sha256=digest,
                mask_sha256=hashlib.sha256(memoryview(mask)).hexdigest(),
                near_saturated_pixels=int((cube.max(2) >= a.saturation_dn).sum()),
                unknown_pixels=int((mask == 255).sum()),
            )
        )
        if not a.inspect:
            sources[s] = str(Path(scratch) / f"{i}.npy")
            np.save(sources[s], cube, allow_pickle=False)
        for c in tiles.GROUPS:
            subset = [r for r in rows if r["actual"] == c and r["complete"]]
            coverage.append(
                dict(
                    scene=s,
                    actual=c,
                    eligible=len(subset),
                    before_quality_filter=sum(t["label"] == c and t["complete"] for t in rows),
                    chosen=sum(t["chosen"] for t in subset),
                    **{k: sum(t["split"] == k for t in subset) for k in ("train", "guard", "test", "pool")},
                )
            )
        print(
            s,
            tuple(cube.shape),
            "eligible",
            dict(Counter(t["actual"] for t in rows if t["complete"])),
            flush=True,
        )
        del cube
    folds = list(tiles.folds(all_tiles, a))
    training = [tiles.groups(all_tiles, train) for _, train, _ in folds]
    targets = sum(map(len, training))
    tile_jobs = sum(len(group) for groups in training for group in groups.values())
    print(
        f"{targets} targets × {len(a.seeds)} seeds × {a.budget} = "
        f"{targets * len(a.seeds) * a.budget} search slots. Three encoders per proposal.",
        flush=True,
    )
    print(f"{tile_jobs * len(a.seeds) * a.budget:,} training tile evaluations before caching.", flush=True)
    spec = provenance(a, info)
    m = a.out / "manifest.json"
    if a.resume:
        if not m.exists() or json.loads(m.read_text()) != spec:
            raise ValueError("Resume needs identical data, code and settings.")
    else:
        dump(m, spec)
    table(a.out / "tiles.csv", [r for rows in all_tiles.values() for r in rows])
    table(a.out / "coverage.csv", coverage)
    if not a.no_plots:
        from hypso_scene.spatial import preview

        for s, cpath, mpath in tiles.pairs(a):
            c = np.load(sources[s], mmap_mode="r") if sources else data.load_cube(cpath)
            preview(
                a.out,
                s,
                c,
                data.load_mask(mpath, c.shape[:2], a.mask_codes, a.mask_layout),
                all_tiles[s],
            )
            del c
    return all_tiles, folds, sources, {s["scene"]: s["shape"] for s in info}


def charts(out):
    import csv

    from hypso_scene.plots import plot
    from hypso_scene.spatial import gain_maps

    plot(out)
    if (out / "tile_rates.csv").is_file():
        with (out / "tile_rates.csv").open(newline="", encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        for t in rows:
            for field in ("x", "y", "w", "h"):
                t[field] = int(t[field])
            t["saving_pct"] = float(t["saving_pct"])
        gain_maps(out, rows)


def run(a):
    if a.self_test:
        print(codec.self_test(str(a.model_dir)))
        return
    if a.report_only:
        if not (a.out / "search.csv").exists():
            raise ValueError("No saved search in --out")
        charts(a.out)
        return
    a.reference = None
    if not a.inspect or a.whole_sa:
        sys.path.insert(0, str(a.model_dir))
        v3 = importlib.import_module("hypso_anneal_v3")
        if Path(v3.__file__).resolve() != a.model_dir / "hypso_anneal_v3.py":
            raise ValueError("Wrong v3 module loaded.")
        if a.whole_sa:
            a.reference = load_reference(a, v3)
            print("Fixed full-image SA reference:", a.reference, flush=True)
    if (a.out / "COMPLETE.json").exists():
        raise ValueError("Already complete. Use --report-only or choose a new --out.")
    if not a.resume and a.out.exists() and any(a.out.iterdir()):
        raise ValueError("Use an empty --out or --resume for an interrupted study.")
    a.out.mkdir(exist_ok=True, parents=True)
    began = time.monotonic()
    with TemporaryDirectory(prefix="hypso_scene_", dir=a.scratch_dir) as tmp:
        all_tiles, folds, paths, shapes = prepare(a, tmp)
        if a.inspect:
            print("Inspection complete.")
            return
        start = v3.read_x(a.start, a.abs_error).grid() if a.start else v3.X(psi=14 if a.abs_error else 0)
        history_source = load_history(a, v3)
        codec.setup(str(a.model_dir))
        if a.verify:
            checks = codec.self_test(str(a.model_dir))
            print("Reference checks:", checks, flush=True)
            dump(a.out / "verification.json", checks)
        # Warm the compiled functions once, before starting the shared worker pool.
        codec.measure(np.zeros((4, 5, 6), dtype=np.uint16), asdict(start), a.abs_error)
        engine = Engine(a, paths)
        winners = {}
        outputs = defaultdict(list)
        try:
            if a.reference:
                reference = measure_reference(engine, shapes, a.reference)
                dump(a.out / "whole_reference.json", reference)
                print(
                    f"Fixed Hybrid SA full-image mean: {reference['mean_bps']:.12f} bits/sample",
                    flush=True,
                )
                if a.expect_whole_bps is not None and not math.isclose(
                    reference["mean_bps"], a.expect_whole_bps, abs_tol=1e-10, rel_tol=0
                ):
                    raise ValueError(
                        f"Whole-image rate mismatch, expected {a.expect_whole_bps}. "
                        "Check the archive, dataset and codec. Search has not started."
                    )
            for fold, train, test in folds:
                print(f"Optimizing {fold} on {len(train)} acquisition(s)", flush=True)
                groups = tiles.groups(all_tiles, train)
                ranking = tiles.groups(all_tiles, train, all_training=True) if a.rescore_all else None
                profiles, history, ratings = optimize(
                    engine, v3, fold, groups, start, ranking, history_source
                )
                winners[fold] = dict(train=train, test=test, profiles=profiles)
                dump(a.out / "profiles.json", winners)
                outputs["search"].extend(history)
                outputs["finalists"].extend(ratings)
                for g, p in profiles.items():
                    outputs["profiles"].append(
                        dict(
                            fold=fold,
                            target=g,
                            encoder=p["encoder"],
                            train_score=p["score"],
                            n_train=p["n_train"],
                            **p["x"],
                            **p["rates"],
                        )
                    )
                for s in test:
                    print("Validating", s, flush=True)
                    parts = check(engine, fold, s, all_tiles[s], profiles, shapes[s], a.reference)
                    for k, rows in parts.items():
                        outputs[k].extend(rows)
                    print("Holdout gain %.4f%%" % parts["validation"][0]["saving_pct"], flush=True)
                for k, rows in outputs.items():
                    table(a.out / (k + ".csv"), rows)
        finally:
            engine.close()
        scores = {}
        for subset in ("all", "specialized"):
            rows = [r for r in outputs["validation"] if r["subset"] == subset]
            if rows:
                scores[subset] = dict(
                    scenes=len(rows),
                    tiles=sum(r["tiles"] for r in rows),
                    pooled_saving_pct=saving(
                        sum(r["global_bits"] for r in rows), sum(r["adaptive_bits"] for r in rows)
                    ),
                    average_scene_pct=float(np.mean([r["saving_pct"] for r in rows])),
                )
        if outputs["full"]:

            def total(k):
                return sum(r[k] for r in outputs["full"])

            scores["full"] = dict(
                vs_tiled_pct=saving(total("tiled_bits"), total("adaptive_bits")),
                vs_whole_pct=saving(total("whole_bits"), total("adaptive_bits")),
            )
            if a.reference:
                scores["full"].update(
                    whole_source="archived_sa",
                    whole_mean_bps=reference["mean_bps"],
                    vs_fold_whole_pct=saving(total("fold_whole_bits"), total("adaptive_bits")),
                )
        if not a.no_plots:
            charts(a.out)
        summary = dict(
            scores=scores,
            maximum_error=engine.maximum,
            search_slots=len(outputs["search"]),
            session_new_predictor_runs=engine.jobs,
            session_worker_seconds=engine.cpus,
            session_wall_seconds=time.monotonic() - began,
            workers=a.workers,
            resumed=a.resume,
        )
        dump(a.out / "COMPLETE.json", summary)
        if not a.keep_checkpoints:
            engine.cache.unlink(missing_ok=True)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        run(arguments())
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Repeat with --resume to reuse completed costs.")
    except (OSError, ValueError, ImportError) as e:
        raise SystemExit(str(e))
