"""Spatial diagnostics in original scan-line (Y) by sample (X) coordinates."""

import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK = "#15354a"
MUTED = "#435e70"
CLASSES = {
    "water": ("Water", "#1774aa"),
    "land": ("Land", "#df9234"),
    "cloud": ("Cloud / overexposed", "#9c87c1"),
    "mixed": ("Mixed / excluded / edge", "#dce3e8"),
}
SPLITS = {
    "train": ("Training area", "#128275"),
    "test": ("Test area", "#dc6b4c"),
    "guard": ("Buffer", "#9db3b8"),
    "edge": ("Edge", "#e5e9ec"),
    "pool": ("Pool", "#396e8f"),
}


def _label(scene):
    return re.sub(r"[-_]l1a$", "", str(scene), flags=re.I)


def _write(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=155, facecolor="white")
    fig.clear()


def _rectangle(tile):
    x, y, w, h = (int(tile[k]) for k in ("x", "y", "w", "h"))
    return np.s_[y : y + h, x : x + w]


def _is_chosen(tile):
    return str(tile.get("chosen", "")).lower() in {"true", "1", "yes"}


def _display(ax, pixels, title, **kw):
    ax.imshow(pixels, origin="upper", interpolation="nearest", **kw)
    ax.set_title(title, color=INK, fontsize=11, fontweight="semibold", pad=10)
    ax.set_axis_off()


def _label_colors(palette):
    return [Patch(color=color, label=name) for name, color in palette.values()]


def preview(out, scene, cube, mask, tiles):
    """Write a four-panel map. No display adjustments affect compression."""
    tiles = list(tiles)
    h, w, bands = cube.shape
    # Approximate red, green, blue locations across the nominal spectral range.
    channels = np.rint(np.array([0.625, 0.40, 0.19]) * (bands - 1)).astype(int)
    rgb = np.asarray(cube[..., channels], dtype=np.float32)
    low, high = np.percentile(rgb, (1, 99.5), axis=(0, 1))
    rgb = np.clip((rgb - low) / np.maximum(high - low, 1), 0, 1) ** 0.72
    labels = np.where(mask < 3, mask, 3)
    classes = np.full((h, w), 3, dtype=np.uint8)
    splits = np.full((h, w), list(SPLITS).index("edge"), dtype=np.uint8)
    picked = []
    for t in tiles:
        box = _rectangle(t)
        classes[box] = list(CLASSES).index(t["actual"])
        splits[box] = list(SPLITS).index(t["split"])
        if _is_chosen(t):
            picked.append((int(t["x"]) + (int(t["w"]) - 1) / 2, int(t["y"]) + (int(t["h"]) - 1) / 2))

    width = 13.4
    area = min(5.4, max(2.3, 3.08 * h / w))
    height = area + 2.42
    fig = Figure(figsize=(width, height))
    fig.text(
        0.035, 1 - 0.34 / height, "Scene and tile selection", fontsize=17, fontweight="bold", color=INK
    )
    title = _label(scene)
    fig.text(0.035, 1 - 0.62 / height, title, fontsize=min(11, 735 / max(len(title), 1)), color=MUTED)
    fig.text(
        0.965,
        1 - 0.34 / height,
        f"{h} lines   ×   {w} samples   ×   {bands} bands",
        ha="right",
        fontsize=10,
        color=MUTED,
    )
    axes = [fig.add_axes([0.035 + j * 0.235, 1.32 / height, 0.225, area / height]) for j in range(4)]
    colors = ListedColormap([v[1] for v in CLASSES.values()])
    _display(axes[0], rgb, "Illustrative RGB")
    _display(axes[1], labels, "Pixel labels", cmap=colors, vmin=0, vmax=len(CLASSES) - 1)
    _display(axes[2], classes, "Tile classes", cmap=colors, vmin=0, vmax=len(CLASSES) - 1)
    _display(
        axes[3],
        splits,
        "Spatial split",
        cmap=ListedColormap([v[1] for v in SPLITS.values()]),
        vmin=0,
        vmax=len(SPLITS) - 1,
    )
    if picked:
        xs, ys = zip(*picked)
        axes[3].scatter(xs, ys, s=26, color="white", edgecolors=INK, zorder=4, linewidths=1.1)
    key = _label_colors({k: v for k, v in SPLITS.items() if any(t["split"] == k for t in tiles)})
    if picked:
        key.append(
            Line2D(
                [],
                [],
                marker="o",
                markerfacecolor="white",
                markeredgecolor=INK,
                markersize=6,
                linewidth=0,
                label=f"Selected ({len(picked)})",
            )
        )
    for items, y in ((_label_colors(CLASSES), 0.99), (key, 0.64)):
        if items:
            fig.legend(
                handles=items,
                loc="center",
                bbox_to_anchor=(0.5, y / height),
                frameon=False,
                ncol=len(items),
                columnspacing=2,
                handlelength=1.1,
                fontsize=10,
                labelcolor=INK,
            )
    fig.text(
        0.5,
        0.18 / height,
        "Native scan order. RGB uses zero-based bands "
        + ", ".join(map(str, channels))
        + " with independent contrast stretches. All bands enter compression.",
        ha="center",
        fontsize=9.4,
        color=MUTED,
    )
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(scene))
    _write(fig, Path(out) / "previews" / (name + ".png"))


def gain_maps(out, rows):
    """Plot all tiles with a common zero-centered scale, at most ten panels per page."""
    by_scene = defaultdict(list)
    for t in rows:
        by_scene[(t["scene"], t.get("fold", ""))].append(t)
    if not by_scene:
        return
    values = np.array([float(t["saving_pct"]) for group in by_scene.values() for t in group])
    limit = float(np.max(np.abs(values))) or 1
    cmap = LinearSegmentedColormap.from_list(
        "savings", ["#af3521", "#f3b68d", "#eef1f4", "#78cbb6", "#006554"], N=257
    )
    cmap.set_bad("white")
    groups = sorted(by_scene.items())
    for start in range(0, len(groups), 10):
        page = groups[start : start + 10]
        cols = min(5, len(page)) if len(page) <= 5 else (len(page) + 1) // 2
        nrows = (len(page) + cols - 1) // cols
        width = max(9.5, 3.0 * cols + 0.7)
        height = nrows * 4.53 + 1.95
        fig = Figure(figsize=(width, height))
        fig.text(
            0.035,
            1 - 0.38 / height,
            "Rate savings from changing the profile by tile",
            fontsize=16,
            fontweight="bold",
            color=INK,
        )
        fig.text(
            0.035,
            1 - 0.69 / height,
            "All tiles, including training regions where applicable. Positive values mean fewer bits.",
            fontsize=10,
            color=MUTED,
        )
        for i, ((scene, fold), tiles) in enumerate(page):
            h = max(int(t["y"]) + int(t["h"]) for t in tiles)
            w = max(int(t["x"]) + int(t["w"]) for t in tiles)
            grid = np.full((h, w), np.nan)
            for t in tiles:
                grid[_rectangle(t)] = float(t["saving_pct"])
            x0 = 0.025 + 0.95 * (i % cols) / cols
            y0 = (1.09 + (nrows - 1 - i // cols) * 4.53) / height
            ax = fig.add_axes([x0, y0, 0.95 / cols - 0.01, 3.82 / height])
            name = _label(scene)
            name = re.sub(r"[_-](\d{4}-\d\d-\d\d)", r"\n\1", name)
            if any(s == scene and f != fold for s, f in by_scene):
                name = _label(scene) + "\n" + str(fold)
            _display(ax, grid, name, cmap=cmap, vmin=-limit, vmax=limit)
            ax.title.set_fontsize(min(10, 285 / max(1, max(map(len, name.splitlines())))))
        cax = fig.add_axes([0.18, 0.72 / height, 0.64, 0.17 / height])
        bar = fig.colorbar(
            ax.images[-1], cax=cax, orientation="horizontal", ticks=np.linspace(-limit, limit, 5)
        )
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=INK, labelsize=9)
        bar.set_label(
            "Savings against the same tiled image with one global profile (%)", color=INK, fontsize=10
        )
        suffix = f"_{start // 10 + 1}" if start else ""
        _write(fig, Path(out) / f"compression_gain_map{suffix}.png")
