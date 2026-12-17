"""Exercise the complete command line on small artificial cubes without any downloads."""

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def run(model):
    cli = str(Path(__file__).resolve().parents[1] / "hypso_scene_anneal.py")
    with tempfile.TemporaryDirectory(prefix="scene_cli_test") as d:
        base = Path(d)
        y, x = np.indices((49, 50))
        rng = np.random.default_rng(123)
        with (base / "input.csv").open("w", newline="") as f:
            index = csv.writer(f)
            index.writerow(["scene", "cube", "mask"])
            for i in range(3):
                cube = rng.integers(0, 8000, size=(49, 50, 16), dtype=np.uint16)
                labels = ((y // 8 + x // 8 + i) % 3).astype(np.uint8)
                np.save(base / f"{i}.npy", cube)
                labels.tofile(base / f"{i}.bin")
                index.writerow([f"site_{i}", f"{i}.npy", f"{i}.bin"])
        common = [
            sys.executable,
            cli,
            "--model-dir",
            str(model.resolve()),
            "--pairs",
            "input.csv",
            "--mode",
            "pooled",
            "--abs-error",
            "0",
            "--seeds",
            "11",
            "22",
            "--budget",
            "6",
            "--workers",
            "2",
            "--tile",
            "8",
            "--no-plots",
        ]

        def invoke(out, *extra):
            subprocess.run([*common, "--out", out, *extra], cwd=base, check=True)
            return base / out

        def rows(folder, name):
            with (folder / name).open(newline="") as f:
                return list(csv.DictReader(f))

        original = invoke("one", "--keep-checkpoints")
        full = rows(original, "full.csv")
        assert len(full) == 3
        for r in full:
            assert int(r["samples"]) == 49 * 50 * 16 and int(r["tiles"]) == 42
            assert int(r["max_abs_error"]) == int(r["whole_max_abs_error"]) == 0
        assert all(int(r["psi"]) == 0 for r in rows(original, "search.csv"))
        copy = base / "two"
        shutil.copytree(original, copy)
        (copy / "COMPLETE.json").unlink()
        invoke("two", "--resume")
        assert (
            json.loads((copy / "COMPLETE.json").read_text())[
                "session_new_predictor_runs"
            ]
            == 0
        )
        assert not (copy / "checkpoints.sqlite").exists()
        assert rows(copy, "full.csv") == full
        extra = invoke("three", "--rescore-all", "--reuse-search", "one")
        assert rows(original, "search.csv") == rows(extra, "search.csv")
        invoke("three", "--report-only")
        assert (extra / "full_image.png").exists()
        print(
            "CLI, pooled training, lossless, partial tiles, resume, rescore and plots passed."
        )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--model-dir", type=Path, default=Path("."))
    run(args.parse_args().model_dir)
