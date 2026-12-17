"""Regenerate scene-study plots from CSVs. Percentages compare the same test tiles."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

INK = "#173348"
MUTED = "#4d6877"
GRID = "#d9e5e9"
TEAL = "#006e66"
RUST = "#ac4226"
CLASSES = ("water", "land", "cloud")
PROFILES = ("global", *CLASSES)
ACTUAL = (*CLASSES, "mixed")
PALETTE = dict(water="#0969a8", land="#aa5a0d", cloud="#7254a3")
ENCODERS = {"hybrid": "Hybrid", "sample": "Sample-adaptive", "block": "Block-adaptive"}
SHORT = {"hybrid": "Hybrid", "sample": "Sample", "block": "Block"}
COLORS = ("#06766c", "#3355a1", "#b36617")


def _rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)


def _label(scene):
    """Keep dates to disambiguate repeat acquisitions of one location."""
    s = Path(scene).stem.removesuffix("-l1a")
    s = re.sub(r"T\d\d[-:]\d\d[-:]\d\dZ$", "", s)
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).replace("_", " ").title()


def _mean(rows, key):
    # A scene may be present in several folds. Count it only once in a mean.
    by_scene = defaultdict(list)
    for r in rows:
        by_scene[r["scene"]].append(float(r[key]))
    return fmean(fmean(values) for values in by_scene.values())


def _count(rows):
    return len({r["scene"] for r in rows})


def _signed(x):
    return f"{x:+.3f}%" if abs(x) >= 0.0005 else "0.000%"


def _frame(width, height, title, note):
    from matplotlib import pyplot as plt

    fig = plt.figure(figsize=(width, height), facecolor="white")
    fig.text(0.035, 1 - 0.19 / height, title, color=INK, fontsize=16, weight="bold", va="top")
    fig.text(0.035, 1 - 0.57 / height, note, color=MUTED, fontsize=10, va="top")
    return fig


def _save(fig, out, filename, footer):
    from matplotlib import pyplot as plt

    fig.text(0.035, 0.15 / fig.get_figheight(), footer, color=MUTED, fontsize=9, va="bottom")
    dest = out / filename
    tmp = dest.with_suffix(".png.tmp")
    try:
        fig.savefig(tmp, format="png", dpi=160, bbox_inches="tight", pad_inches=0.16)
        tmp.replace(dest)
    finally:
        plt.close(fig)


def _cells(ax, rows, cols):
    ax.set_xlim(-0.5, len(cols) - 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8, labelsize=10)
    for t in ax.get_xticklabels():
        t.set_weight("bold")
    ax.get_yticklabels()[-1].set_weight("bold")


def _cell(ax, x, y, top, sub="", score=None, peak=1, matched=False, highlight=False):
    """A signed paired change sets color. Empty cells have no score estimate."""
    from matplotlib.colors import to_rgb
    from matplotlib.patches import Rectangle

    fill = "#e2edf0" if highlight else "#f1f5f7"
    text = INK
    if score is not None and abs(score) >= 0.0005:
        amt = min(1.0, abs(score) / max(peak, 1e-12)) ** 0.65
        rgb = np.array(to_rgb(TEAL if score > 0 else RUST))
        fill = 1 - (1 - rgb) * (0.08 + 0.86 * amt)
        if amt > 0.69:
            text = "white"
    if not top:
        fill = "#f4f6f7"
    ax.add_patch(
        Rectangle(
            (x - 0.493, y - 0.475),
            0.986,
            0.95,
            facecolor=fill,
            edgecolor=INK if matched else "none",
            linewidth=1.35,
        )
    )
    ax.text(
        x,
        y - (0.155 if sub else 0),
        top,
        color=text,
        ha="center",
        va="center",
        weight="bold" if highlight or sub else "normal",
        fontsize=11,
    )
    if sub:
        ax.text(x, y + 0.205, sub, color=text, ha="center", va="center", fontsize=9)


def _convergence(out):
    # Retain just the numeric series, even for long searches with full X logs.
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in _rows(out / "search.csv"):
        data[r["target"]][r["fold"]][r["seed"]].append((int(r["step"]), float(r["best"])))
    targets = [t for t in PROFILES if t in data]
    if not targets:
        return
    nrows = (len(targets) + 1) // 2
    h = 1.36 + 3.0 * nrows
    fig = _frame(
        11.4,
        h,
        "Training rate saved during simulated annealing",
        "Best rate so far relative to the first evaluation of each chain. Higher values mean better compression.",
    )
    panel = fig.subplots(nrows, 2, squeeze=False, sharey=True)
    fig.subplots_adjust(
        left=0.087, right=0.967, top=1 - 1.23 / h, bottom=0.97 / h, wspace=0.13, hspace=0.52
    )
    high = 0.0
    for ax, t in zip(panel.flat, targets):
        n = min(len(v) for f in data[t].values() for v in f.values())
        curves = []
        for seeds in data[t].values():
            per_seed = []
            for seq in seeds.values():
                vals = np.array([v for _, v in sorted(seq)[:n]])
                per_seed.append(100 * (1 - vals / vals[0]))
            curves.append(np.mean(per_seed, axis=0))
        avg = np.mean(curves, axis=0)
        high = max(high, float(np.max(curves)))
        x = np.arange(1, n + 1)
        color = PALETTE.get(t, TEAL)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for c in curves:
            ax.step(x, c, where="post", color=color, lw=1, alpha=0.27)
        ax.step(x, avg, where="post", color=color, lw=2.3)
        ax.scatter([n], [avg[-1]], color=color, s=20, zorder=3)
        ax.set_xlim(0.85, n + max(0.15, n * 0.015))
        ax.set_title(
            f"{t.title()}   ·   {len(curves)} fold" + ("s" if len(curves) != 1 else ""),
            color=INK,
            loc="left",
            fontsize=11,
            weight="bold",
        )
        ax.set_title(_signed(avg[-1]), loc="right", color=color, weight="bold", fontsize=11)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.tick_params(length=0, pad=5)
    # Apply shared limits after seeing every target, including the most variable one.
    high = high or 0.05
    panel[0, 0].set_ylim(-0.025 * high, high * 1.08)
    for ax in list(panel.flat)[len(targets) :]:
        ax.axis("off")
    fig.text(0.015, 0.49, "Reduction in bits/sample (%)", rotation=90, va="center", color=MUTED)
    fig.text(0.52, 0.54 / h, "Evaluations per seed", ha="center", color=INK)
    _save(
        fig,
        out,
        "convergence.png",
        "Thin lines average seeds within each fold. Bold lines average folds over their common evaluation budget.",
    )


def _transfer(out, rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["profile"], r["actual"]].append(r)
    cells = {
        (p, c): (_mean(rr, "bps"), _mean(rr, "saving_pct"), _count(rr))
        for (p, c), rr in grouped.items()
        if rr
    }
    peak = max(abs(s) for b, s, n in cells.values())
    fig = _frame(
        11.5,
        5.65,
        "How well do profiles transfer across scene classes?",
        "Rows are trained profiles. Columns are held-out classes. Each cell gives mean bits/sample and paired savings.",
    )
    ax = fig.add_axes([0.135, 0.145, 0.835, 0.625])
    _cells(ax, [p.title() for p in PROFILES], [c.title() for c in ACTUAL])
    ax.get_yticklabels()[-1].set_weight("normal")
    for i, p in enumerate(PROFILES):
        for j, c in enumerate(ACTUAL):
            if (p, c) not in cells:
                _cell(ax, j, i, "")
                continue
            rate, diff, n = cells[p, c]
            msg = "Reference" if p == "global" else _signed(diff)
            _cell(ax, j, i, f"{rate:.5f}", f"{msg}   ·   n = {n}", diff, peak, matched=p == c)
    _save(
        fig,
        out,
        "cross_validation.png",
        "Positive values save bits vs global on the same tiles. Equal weight per image (n). Blank cells lack data. Outlines show class matches.",
    )


def _gains(out, rows):
    groups = defaultdict(list)
    for r in rows:
        if r["actual"] in CLASSES and r["actual"] == r["profile"]:
            groups[r["actual"]].append(r)
    scenes = sorted(set(r["scene"] for r in rows))
    h = 1.98 + 0.64 * (len(scenes) + 1)
    fig = _frame(
        11.4,
        h,
        "Do class-specific profiles save bits on held-out tiles?",
        "Paired savings vs the global profile. Positive values mean fewer bits. Each scene cell shows the test count and selected encoder.",
    )
    ax = fig.add_axes([0.28, 0.61 / h, 0.69, 1 - 1.91 / h])
    _cells(ax, [_label(s) for s in scenes] + ["Mean across images"], [c.title() for c in CLASSES])
    peak = max((abs(float(r["saving_pct"])) for group in groups.values() for r in group), default=0)
    for j, c in enumerate(CLASSES):
        for i, scene in enumerate([*scenes, None]):
            ss = [r for r in groups[c] if scene is None or r["scene"] == scene]
            if not ss:
                _cell(ax, j, i, "")
                continue
            diff = _mean(ss, "saving_pct")
            if scene is None:
                sub = f"n = {_count(ss)}"
            else:
                nt = sum(int(r["tiles"]) for r in ss)
                coders = sorted({SHORT[r["encoder"]] for r in ss})
                sub = f"{nt} tile" + ("s" if nt != 1 else "") + "   ·   " + ", ".join(coders)
            _cell(ax, j, i, _signed(diff), sub, diff, peak, highlight=scene is None)
    _save(
        fig,
        out,
        "class_gains.png",
        "Each image counts once in its class mean. Blank cells lack a matched test. Cloud labels can include overexposure.",
    )


def _encoders(out):
    groups = defaultdict(dict)
    for r in _rows(out / "encoders.csv"):
        if r["actual"] in CLASSES and r["profile"] == r["actual"]:
            groups[r["actual"], r["scene"], r["fold"]][r["encoder"]] = r
    matched = {key: g for key, g in groups.items() if set(g) >= set(ENCODERS)}
    names = [a for a in CLASSES if any(t == a for t, _, _ in matched)]
    if not names:
        return
    h = 2.25 + 1.18 * len(names)
    fig = _frame(
        11.3,
        h,
        "Encoder rates with the same predictor",
        "Each class uses its selected predictor on held-out tiles. All three encoders receive the same mapped indices.",
    )
    ax = fig.add_axes([0.14, 0.94 / h, 0.82, 1 - 2.22 / h])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    labels = []
    for t in names:
        ss = {s for (c, s, _) in matched if c == t}
        labels.append(f"{t.title()}\nn = {len(ss)}")
    for k, (enc, title) in enumerate(ENCODERS.items()):
        rates = [_mean([g[enc] for (c, _, _), g in matched.items() if c == t], "bps") for t in names]
        bars = ax.barh(
            np.arange(len(names)) + (k - 1) * 0.244, rates, color=COLORS[k], height=0.215, label=title
        )
        ax.bar_label(bars, fmt="%.5f", padding=5, fontsize=9, color=INK)
    ax.set_xlim(0, ax.get_xlim()[1] * 1.09)
    ax.set_yticks(np.arange(len(names)), labels)
    ax.invert_yaxis()
    ax.set_xlabel("Bits/sample", color=MUTED)
    ax.legend(
        loc="upper left", bbox_to_anchor=(0, 1 + 0.4 / (h - 2.22)), ncol=3, frameon=False, borderaxespad=0
    )
    _save(
        fig,
        out,
        "encoder_comparison.png",
        "Lower rates are better. Each image counts once (n). These test rates do not select a new encoder.",
    )


def _full(out):
    rows = sorted(_rows(out / "full.csv"), key=lambda r: r["scene"])
    if not rows:
        return
    archived = "fold_whole_bps" in rows[0]
    if archived:
        columns = {
            "whole_bps": "Whole image\narchived SA",
            "fold_whole_bps": "Whole image\nfold global",
            "tiled_bps": "Tiles\nfold global",
            "adaptive_bps": "Tiles\nclass profiles",
            "saving_vs_tiled_pct": "Savings vs\ntiled fold global",
            "saving_vs_fold_whole_pct": "Savings vs\nwhole fold global",
            "saving_vs_whole_pct": "Savings vs\nwhole archived SA",
        }
        note = (
            "The first four columns give bits/sample. Savings compare class tiles with each baseline. "
            "The archived SA profile may have been trained on the test image."
        )
    else:
        columns = {
            "whole_bps": "Whole\nglobal",
            "tiled_bps": "Tiled\nglobal",
            "adaptive_bps": "Tiled\nadaptive",
            "saving_vs_tiled_pct": "Savings vs\ntiled global",
            "saving_vs_whole_pct": "Savings vs\nwhole global",
        }
        note = (
            "The first three columns give bits/sample. "
            "Savings compare adaptive tiles with each baseline on the same full image."
        )
    h = 2.15 + 0.53 * (len(rows) + 1)
    fig = _frame(16.5 if archived else 12.3, h, "Full-image rates and the cost of tiling", note)
    left = 0.19 if archived else 0.255
    ax = fig.add_axes([left, 0.60 / h, 0.97 - left, 1 - 2.08 / h])
    _cells(ax, [_label(r["scene"]) for r in rows] + ["Mean across images"], list(columns.values()))
    peaks = {k: max(abs(float(r[k])) for r in rows) for k in columns if k.endswith("_pct")}
    for i, row in enumerate([*rows, None]):
        for j, key in enumerate(columns):
            val = float(row[key]) if row else _mean(rows, key)
            if key not in peaks:
                _cell(ax, j, i, f"{val:.5f}", highlight=row is None)
            else:
                _cell(ax, j, i, _signed(val), score=val, peak=peaks[key], highlight=row is None)
    _save(
        fig,
        out,
        "full_image.png",
        "Green indicates fewer bits and orange indicates more. Each savings column uses its own scale. Each image counts once in the mean.",
    )


def plot(out):
    """Read the latest study tables and create figures. Absent optional tables are skipped."""
    import matplotlib

    matplotlib.use("Agg")
    out = Path(out)
    with matplotlib.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.grid": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.bottom": False,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    ):
        _convergence(out)
        rows = list(_rows(out / "heldout.csv"))
        if rows:
            _transfer(out, rows)
            _gains(out, rows)
        _encoders(out)
        _full(out)
