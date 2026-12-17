"""Input pairing and spatially separated selection using only masks and quality flags."""

import csv
import itertools
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from fetch_scene_data import FIVE

CLASSES = ("water", "land", "cloud")
GROUPS = CLASSES + ("mixed",)


def check_name(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", name):
        raise ValueError(f"Use a unique alphanumeric scene name (dashes and underscores work): {name}")
    return name


def pairs(args):
    if args.pairs:
        root = args.pairs.resolve().parent
        with args.pairs.open(encoding="utf-8-sig", newline="") as f:
            rows = [
                (check_name(r["scene"]), (root / r["cube"]).resolve(), (root / r["mask"]).resolve())
                for r in csv.DictReader(f)
            ]
    else:
        cubes, masks = defaultdict(set), defaultdict(set)

        def paths(root):
            if not root.exists():
                raise FileNotFoundError(root)
            return root.rglob("*") if root.is_dir() else [root]

        sources = args.images or [Path("data")]
        for root in sources:
            for p in paths(root):
                if p.is_file() and p.name.endswith("-l1a.nc"):
                    cubes[p.name[:-7]].add(p.resolve())
        mask_dirs = args.masks or [p if p.is_dir() else p.parent for p in sources]
        for root in mask_dirs:
            for p in paths(root):
                if p.is_file() and p.name.endswith("-slc-labels.bin"):
                    masks[p.name.removesuffix("-slc-labels.bin")].add(p.resolve())
        wanted = FIVE if args.five else sorted(cubes)
        rows = []
        for key in wanted:
            if len(cubes[key]) != 1 or len(masks[key]) != 1:
                if not masks[key] and not args.five and args.skip_unlabeled:
                    print("Skipping unlabeled capture", key)
                    continue
                raise ValueError(
                    f"{key}: expected one cube and matching mask, found "
                    f"{len(cubes[key])} and {len(masks[key])}. Check --masks or --pairs."
                )
            rows.append((check_name(key), next(iter(cubes[key])), next(iter(masks[key]))))
    if not rows:
        raise ValueError("No input pairs. Supply --images or --pairs.")
    if any(len(set(col)) != len(rows) for col in zip(*rows)):
        raise ValueError("Scene IDs, cube paths and mask paths must each be unique.")
    if args.mode == "loo" and len(rows) < 2:
        raise ValueError("Leave-one-image-out needs at least two different acquisitions.")
    return sorted(rows)


def spans(length, n):
    # Merge singleton remainders into the preceding stream for the fast predictor.
    edges = list(range(0, length, n))
    if length - edges[-1] == 1 and len(edges) > 1:
        edges.pop()
    return list(zip(edges, np.diff(edges + [length]).tolist()))


def partition(cube, mask, name, args):
    H, W, Z = cube.shape
    n = args.tile
    if min(H, W) < n or max(H, W, Z) > 65535:
        raise ValueError(f"{name}: illegal image dimensions or tile size for {cube.shape}")
    bright = cube.max(axis=2) >= args.saturation_dn
    tiles = []
    for (y, h), (x, w) in itertools.product(spans(H, n), spans(W, n)):
        labels = mask[y : y + h, x : x + w]
        counts = np.bincount(labels.ravel(), minlength=3)[:3]
        majority = int(counts.argmax())
        purity = float(counts[majority] / labels.size)
        saturated = float(bright[y : y + h, x : x + w].mean())
        complete = h == w == n
        label = CLASSES[majority] if purity >= args.purity else "mixed"
        # Keep every pixel in the whole-scene comparison, even for failed quality cuts.
        actual = label if complete and saturated <= args.max_saturated else "mixed"
        tiles.append(
            dict(
                scene=name,
                y=y,
                x=x,
                h=h,
                w=w,
                samples=h * w * Z,
                label=label,
                actual=actual,
                purity=purity,
                saturated=saturated,
                complete=complete,
                split="pool" if complete else "edge",
                chosen=False,
            )
        )
    assert sum(t["samples"] for t in tiles) == cube.size
    if not any(t["complete"] for t in tiles):
        raise ValueError(f"{name}: no complete tiles after merging a singleton edge. Reduce --tile.")
    if args.mode != "loo":
        divide(tiles, args)
    for c in GROUPS:
        candidates = [t for t in tiles if t["actual"] == c and t["split"] in ("train", "pool")]
        for t in spread(candidates, args.train_per_class, f"{args.split_seed}/{name}/{c}"):
            t["chosen"] = True
    return tiles


def divide(tiles, a):
    """Select one common straight spatial cut. No rate or predictor results enter this choice."""
    full = [t for t in tiles if t["complete"]]
    best = None
    for axis in ("y", "x"):
        length = 1 + max(t[axis] for t in full) // a.tile
        for k in range(1, length - a.gap):
            for reverse in (False, True):

                def side(t, axis=axis, reverse=reverse, length=length, k=k):
                    u = t[axis] // a.tile
                    if reverse:
                        u = length - 1 - u
                    return "train" if u < k else "test" if u >= k + a.gap else "guard"

                parts = [side(t) for t in full]
                counts = Counter((t["actual"], s) for t, s in zip(full, parts))
                train = parts.count("train")
                test = parts.count("test")
                if min(train, test) < max(1, len(full) * 0.18):
                    continue
                support = [min(counts[c, "train"], counts[c, "test"]) for c in CLASSES]
                key = (
                    sum(m >= 1 for m in support),
                    sum(min(m, a.train_per_class) for m in support),
                    -abs(test / (test + train) - 0.40),
                    train + test,
                )
                if best is None or key > best[0]:
                    best = key, parts
    if best is None:
        raise ValueError("Too few tiles for training and test. Reduce --tile or --gap.")
    for t, side in zip(full, best[1]):
        t["split"] = side


def spread(pool, limit, seed):
    """Deterministic farthest-point sample, with a seeded first tile."""
    if not limit or len(pool) <= limit:
        return list(pool)
    rest = list(pool)
    chosen = [rest.pop(random.Random(seed).randrange(len(rest)))]
    while len(chosen) < limit:
        nxt = max(rest, key=lambda u: min((u["x"] - v["x"]) ** 2 + (u["y"] - v["y"]) ** 2 for v in chosen))
        chosen.append(nxt)
        rest.remove(nxt)
    return chosen


def folds(all_tiles, args):
    names = list(all_tiles)
    if args.mode == "pooled":
        yield "pooled", names, names
    else:
        for name in names:
            train = [s for s in names if s != name] if args.mode == "loo" else [name]
            yield name, train, [name]


def groups(all_tiles, names, all_training=False):
    """Equal weight per contributing scene, proportional tile counts within the scene."""
    data = {c: [] for c in ("global",) + CLASSES}
    for s in names:
        train = [t for t in all_tiles[s] if t["split"] in ("train", "pool")]
        for c in GROUPS:
            group = [t for t in train if t["actual"] == c]
            selected = group if all_training else [t for t in group if t["chosen"]]
            if not selected:
                continue
            data["global"].extend((t, len(group) / len(train) / len(selected)) for t in selected)
            if c in CLASSES:
                data[c].extend((t, 1 / len(selected)) for t in selected)
    return {k: v for k, v in data.items() if v}
