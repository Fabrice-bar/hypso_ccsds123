"""Sea/land/cloud/shoreline masks and analysis windows for quant_sweep.py, from the
HYPSO-1 Sea-Land-Cloud Labeled Dataset (DataverseNO, doi:10.18710/ZR0MVS).

What it does
------------
1. Reads every "<capture>-slc-labels.bin" in --labels (the unzipped data/labels folder,
   or the zip itself). Format, as stated in the dataset: uint8, one value per pixel,
   0 = sea, 1 = land, 2 = cloud/overexposed, reshape(956, 684) = (lines, pixels).
2. Orientation check (only with --images). Loads the same cube quant_sweep codes (same
   reader, same lines x pixels frame) and forms a water index, log(NIR / green) from the
   770-800 nm and 540-570 nm bands. Water absorbs strongly in the NIR, so sea (turbid water
   too) has the lowest index and land and cloud higher ones. It correlates "not sea" with
   the index for the labels as stored and for each flip, per capture and averaged over
   captures. One processing chain made all the label files, so one orientation is chosen
   for the dataset. With the default --orientation check it stops unless the labels as
   stored are the clear best on average and no capture clearly prefers a flip.
3. Masks (bool, lines x pixels) in OUT/masks/<capture>__{sea,land,cloud,shoreline}.npy.
   Empty classes are skipped (Finnmark has no land, so no land or shoreline mask).
   Shoreline = sea or land pixels within --shore-px pixels of the other class.
4. Windows in OUT/windows.json, chosen by a fixed rule on the labels only (never on
   compression results, so the choice cannot favour a setting):
     C0  centre window, as quant_sweep places it (it is not written to the file)
     C1  most shoreline pixels, with >= 20 % sea, >= 20 % land and <= 5 % cloud
     C2  open water: highest sea share, at least --c2-min-sea (90 %) and <= 5 % cloud,
         ties to the fewest shoreline pixels
   Both start at line >= --min-line (32 by default, clear of the predictor start-up) and
   avoid the windows before them where any allowed window does; the summary says when
   one could not.
5. OUT/regions_overlay.png (cube quicklook, or label colours without --images, with the
   sea tint, shoreline and windows), OUT/regions_summary.csv (class shares of the whole
   image and every window) and OUT/regions_info.json (rule, orientation scores, source).

Run from the repository root (PowerShell):
    python tools/p_sweep/make_regions.py --labels HYPSO_scene_labels_and_PNGs.zip --images data --out results/regions
then:
    python tools/p_sweep/quant_sweep.py ... --windows results/regions/windows.json --masks results/regions/masks

Masks and windows are in the full-image frame: do not combine them with --crop or
--center-crop in quant_sweep.
"""

import argparse
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402

LINES, PIXELS = 956, 684
CLASSES = {"sea": 0, "land": 1, "cloud": 2}
SUFFIX = "-slc-labels.bin"
TRANSFORMS = {
    "identity": lambda a: a,
    "flipud": lambda a: a[::-1, :],
    "fliplr": lambda a: a[:, ::-1],
    "rot180": lambda a: a[::-1, ::-1],
    "rot90": lambda a: np.rot90(a, 1),
    "rot270": lambda a: np.rot90(a, -1),
    "transpose": lambda a: a.T,
    "antitranspose": lambda a: np.rot90(a, 2).T,
}


# ----------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------


def read_labels(src):
    """{capture: uint8 (956, 684)} from a folder (searched recursively) or a zip."""
    src = Path(src)
    out = {}
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src) as z:
            for n in z.namelist():
                if n.endswith(SUFFIX) and not n.startswith("__MACOSX"):
                    out[Path(n).name[:-len(SUFFIX)]] = z.read(n)
    elif src.is_dir():
        for p in sorted(src.rglob("*" + SUFFIX)):
            out[p.name[:-len(SUFFIX)]] = p.read_bytes()
    else:
        sys.exit(f"--labels {src}: not a folder or a .zip")
    if not out:
        sys.exit(f"No *{SUFFIX} files in {src}")
    labels = {}
    for cap, raw in sorted(out.items()):
        if len(raw) != LINES * PIXELS:
            sys.exit(f"{cap}: {len(raw)} bytes, expected {LINES}x{PIXELS} = {LINES * PIXELS}")
        a = np.frombuffer(raw, dtype=np.uint8).reshape(LINES, PIXELS).copy()
        bad = np.setdiff1d(np.unique(a), list(CLASSES.values()))
        if bad.size:
            sys.exit(f"{cap}: unexpected label values {bad.tolist()} (expected 0 sea, 1 land, 2 cloud)")
        labels[cap] = a
    return labels


def dilate(m, k):
    """Binary dilation by k steps of the 4-neighbour cross (as scipy's default)."""
    m = m.copy()
    for _ in range(k):
        g = m.copy()
        g[1:, :] |= m[:-1, :]
        g[:-1, :] |= m[1:, :]
        g[:, 1:] |= m[:, :-1]
        g[:, :-1] |= m[:, 1:]
        m = g
    return m


def class_masks(lab, shore_px):
    sea, land, cloud = (lab == CLASSES["sea"]), (lab == CLASSES["land"]), (lab == CLASSES["cloud"])
    shore = (sea & dilate(land, shore_px)) | (land & dilate(sea, shore_px))
    return {"sea": sea, "land": land, "cloud": cloud, "shoreline": shore}


# ----------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------


def boxsum(a, s):
    """Sum of a over every s x s window, indexed by its top-left corner."""
    c = np.pad(a.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]


def pick(score, ok, avoid, s):
    """Best top-left corner among the allowed ones; first try without overlapping `avoid`.
    Returns (y0, x0, clear_of_avoid) or None."""
    yy, xx = np.indices(score.shape)
    for strict in (True, False):
        allowed = ok.copy()
        if strict:
            for (a0, a1, b0, b1) in avoid:
                allowed &= ~((yy + s > a0) & (yy < a1) & (xx + s > b0) & (xx < b1))
        if allowed.any():
            sc = np.where(allowed, score, -np.inf)
            y0, x0 = np.unravel_index(np.argmax(sc), sc.shape)
            return int(y0), int(x0), strict
    return None


def choose_windows(m, s, min_line, c0, c2_min_sea=0.9):
    n = float(s * s)
    sea, land, cloud, shore = (boxsum(m[k], s) for k in ("sea", "land", "cloud", "shoreline"))
    rows = np.arange(sea.shape[0])[:, None] >= min_line
    wins, notes = {}, []
    ok1 = rows & (sea >= 0.2 * n) & (land >= 0.2 * n) & (cloud <= 0.05 * n)
    r = pick(shore.astype(float), ok1, [c0], s)
    if r:
        wins["C1"] = r
    else:
        notes.append("no C1: no window with >= 20 % sea, >= 20 % land and <= 5 % cloud")
    ok2 = rows & (sea >= c2_min_sea * n) & (cloud <= 0.05 * n)
    avoid = [c0] + [(y, y + s, x, x + s) for (y, x, _) in wins.values()]
    r = pick(sea * (n + 1) - shore, ok2, avoid, s)
    if r:
        wins["C2"] = r
    else:
        notes.append(f"no C2: no window with >= {100 * c2_min_sea:.0f} % sea and <= 5 % cloud "
                     f"(most sea in any window: {100 * sea.max() / n:.1f} %)")
    for k, (_, _, clear) in wins.items():
        if not clear:
            notes.append(f"{k} overlaps an earlier window (no allowed window was clear of them)")
    return wins, notes


# ----------------------------------------------------------------------------
# Cube: near-infrared image and quicklook, in quant_sweep's frame
# ----------------------------------------------------------------------------


def index_bands(wl, nz):
    """Bands for the water index: near infrared 770-800 nm (above the O2-A band) over green
    540-570 nm. Without wavelengths: the last tenth but one over the bands around 40 %."""
    if wl is not None and len(wl) == nz:
        nir = [i for i, w in enumerate(wl) if 770 <= w <= 800]
        grn = [i for i, w in enumerate(wl) if 540 <= w <= 570]
        if nir and grn:
            return nir, grn, f"NIR {wl[nir[0]]:.0f}-{wl[nir[-1]]:.0f} nm / green {wl[grn[0]]:.0f}-{wl[grn[-1]]:.0f} nm"
    nir = list(range(int(0.8 * nz), max(int(0.8 * nz) + 1, int(0.9 * nz))))
    grn = list(range(int(0.35 * nz), max(int(0.35 * nz) + 1, int(0.45 * nz))))
    return nir, grn, f"bands {nir[0]}-{nir[-1]} / {grn[0]}-{grn[-1]} (no wavelengths in file)"


def band_mean(mm, bands):
    acc = None
    for b in bands:
        x = np.asarray(mm[:, :, b:b + 1], dtype=np.float64)[:, :, 0]
        acc = x if acc is None else acc + x
    return acc / len(bands)


def orientation_scores(lab, idx):
    """Pearson correlation of 'not sea' with the water index (log NIR/green) for each label
    transform whose shape fits the image. Water absorbs strongly in the NIR, so sea, turbid
    water included, has the lowest NIR/green; land and cloud have higher."""
    v = idx.ravel()
    out = {}
    for name, f in TRANSFORMS.items():
        t = f(lab)
        if t.shape != idx.shape:
            continue
        ind = (t != CLASSES["sea"]).ravel().astype(np.float64)
        out[name] = float(np.corrcoef(ind, v)[0, 1]) if 0 < ind.mean() < 1 else float("nan")
    return out


def rank(sc):
    r = sorted(((v, k) for k, v in sc.items() if np.isfinite(v)), reverse=True)
    if not r:
        return None, 0.0, float("nan")
    return r[0][1], r[0][0] - (r[1][0] if len(r) > 1 else -1.0), r[0][0]


def quicklook(mm, wl, nz):
    if wl is not None and len(wl) == nz:
        idx = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (670, 555, 445)]
    else:
        idx = [3 * nz // 4, nz // 2, nz // 4]
    rgb = np.stack([np.asarray(mm[:, :, b:b + 1], dtype=np.float64)[:, :, 0] for b in idx], -1)
    lo, hi = np.percentile(rgb, [1, 99.5], axis=(0, 1))
    return np.clip((rgb - lo) / np.maximum(hi - lo, 1e-9), 0, 1) ** 0.8


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", required=True, help="unzipped data/labels folder, or the zip itself")
    ap.add_argument("--images", nargs="+", help="the .nc cubes (folder or files) for the orientation check and quicklooks")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--orientation", default="check", choices=["check", "auto"] + list(TRANSFORMS),
                    help="check (default): stop unless the label as stored fits the cube best; auto: apply the clear "
                         "best per capture; or force one transform for all")
    ap.add_argument("--min-margin", type=float, default=0.05,
                    help="correlation the best orientation must lead the next by to count as clear (default 0.05)")
    ap.add_argument("--window-size", type=int, default=256, help="window side in pixels, as quant_sweep --window-size")
    ap.add_argument("--min-line", type=int, default=32, help="first line a window may start at (default 32)")
    ap.add_argument("--c2-min-sea", type=float, default=0.9, help="least sea share of the open-water window C2 (default 0.9)")
    ap.add_argument("--shore-px", type=int, default=3, help="shoreline half-width in pixels (default 3)")
    ap.add_argument("--nc-var", help="as in quant_sweep")
    ap.add_argument("--nc-axes", help="as in quant_sweep")
    ap.add_argument("--no-plot", action="store_true", help="skip the overlay figure")
    args = ap.parse_args()
    ps.NC_OPTS.update(var=args.nc_var, axes=args.nc_axes)
    s = args.window_size

    labels = read_labels(args.labels)
    cubes = {}
    if args.images:
        for p in ps.collect_images(args.images):
            name = ps.parse_image_name(p)[0]
            cubes[name] = p
    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    def cube_for(cap):
        hits = [n for n in cubes if n == cap or n.startswith(cap)]
        return (hits[0], cubes[hits[0]]) if len(hits) == 1 else (None, None)

    info = {"source": "HYPSO-1 Sea-Land-Cloud Labeled Dataset, doi:10.18710/ZR0MVS",
            "label_codes": CLASSES, "label_file": str(args.labels),
            "rule": {"window_size": s, "min_line": args.min_line, "shoreline_px": args.shore_px,
                     "C1": "max shoreline pixels; sea >= 20 %, land >= 20 %, cloud <= 5 %",
                     "C2": f"max sea share (>= {100 * args.c2_min_sea:.0f} %), cloud <= 5 %, ties to fewest shoreline pixels",
                     "overlap": "avoid C0 (and C1 for C2) when any allowed window does"},
            "captures": {}}
    windows, rows, looks = {}, [], {}
    print(f"{len(labels)} label files; {len(cubes)} cubes")
    # 1. scores per capture
    scores = {}
    for cap, lab in labels.items():
        info["captures"][cap] = {}
        name, path = cube_for(cap)
        if path is None:
            if args.images:
                print(f"{cap}: no matching cube in --images; not checked")
            continue
        _, _, nz, ny, nx = ps.parse_image_name(path)
        mm = ps.open_memmap(path)
        wl = ps.nc_wavelengths(path)
        nb, gb, btxt = index_bands(wl, nz)
        idx = np.log(np.maximum(band_mean(mm, nb), 1.0)) - np.log(np.maximum(band_mean(mm, gb), 1.0))
        sc = orientation_scores(lab, idx)
        if not sc:
            sys.exit(f"{cap}: cube {name} is {ny}x{nx}; no orientation of the {LINES}x{PIXELS} labels fits it")
        scores[cap] = sc
        best, lead, top = rank(sc)
        print(f"{cap}: cube {name}, index log({btxt}); corr(not sea, index): "
              + ", ".join(f"{k} {v:+.3f}" for k, v in sc.items()))
        info["captures"][cap]["orientation"] = {"cube": name, "index": btxt, "scores": sc, "best": best,
                                                "lead": round(lead, 4)}
        looks[cap] = quicklook(mm, wl, nz)
        del mm
    for name in cubes:
        if not any(name == c or name.startswith(c) for c in labels):
            print(f"{name}: no labels (not in the labelled dataset); C0 and whole-image metrics only")

    # 2. one orientation for the dataset (one processing chain made every label file)
    stop, warn = [], []
    common = set.intersection(*(set(k for k, v in sc.items() if np.isfinite(v)) for sc in scores.values())) if scores else set()
    pooled = {k: float(np.mean([sc[k] for sc in scores.values()])) for k in TRANSFORMS if k in common}
    pbest, plead, ptop = rank(pooled)
    if pooled:
        print("mean over captures: " + ", ".join(f"{k} {v:+.3f}" for k, v in pooled.items())
              + f"  -> best {pbest}, lead {plead:.3f}")
    info["orientation"] = {"pooled": pooled, "best": pbest, "lead": round(plead, 4), "mode": args.orientation}
    if args.orientation in ("check", "auto"):
        orient = pbest if (args.orientation == "auto" and pbest) else "identity"
        if pooled and not (pbest == orient and plead >= args.min_margin and ptop > 0.2):
            stop.append(f"mean over captures: best {pbest} (r {ptop:+.3f}, lead {plead:.3f}); "
                        + ("the labels as stored are not the clear best" if args.orientation == "check"
                           else "no clear best"))
    else:
        orient = args.orientation
    for cap, sc in scores.items():
        if orient not in sc:
            sys.exit(f"{cap}: orientation {orient} does not fit the cube")
        best, lead, _ = rank(sc)
        if best != orient and sc[best] - sc[orient] >= args.min_margin:
            stop.append(f"{cap}: {best} fits better than {orient} by {sc[best] - sc[orient]:.3f}")
        elif best != orient or lead < args.min_margin:
            warn.append(f"{cap}: ambiguous on its own (best {best}, lead {lead:.3f}); follows the dataset")
    if warn:
        print("note: " + "\n      ".join(warn))
    if stop and args.orientation in ("check", "auto"):
        print("\nStopped: orientation not confirmed.\n  " + "\n  ".join(stop))
        print("Compare the scores above and look at the cubes. If a flip is real, rerun with --orientation auto "
              "or name it (e.g. --orientation fliplr).")
        (out / "regions_info.json").write_text(json.dumps(info, indent=2))
        sys.exit(2)
    if not scores and args.orientation in ("check", "auto"):
        print("Orientation NOT checked (no cubes): labels used as stored.")
    info["orientation"]["applied"] = orient
    for cap in labels:
        info["captures"][cap]["applied"] = orient
        labels[cap] = TRANSFORMS[orient](labels[cap])

    for cap, lab in labels.items():
        ny, nx = lab.shape
        m = class_masks(lab, args.shore_px)
        for k, v in m.items():
            f = out / "masks" / f"{cap}__{k}.npy"
            if v.any():
                np.save(f, v)
            elif f.exists():
                f.unlink()
        c0y, c0x = (ny - s) // 2, (nx - s) // 2
        c0 = (c0y, c0y + s, c0x, c0x + s)
        wins, notes = choose_windows(m, s, args.min_line, c0, args.c2_min_sea)
        if wins:
            windows[cap] = {k: [y, x] for k, (y, x, _) in wins.items()}
        rec = info["captures"][cap]
        rec.update(windows={"C0": [c0y, c0x], **{k: [y, x] for k, (y, x, _) in wins.items()}}, notes=notes,
                   pixels={k: int(v.sum()) for k, v in m.items()})
        boxes = {"all": (0, ny, 0, nx), "C0": c0, **{k: (y, y + s, x, x + s) for k, (y, x, _) in wins.items()}}
        for reg, (a, b, c, d) in boxes.items():
            n = (b - a) * (d - c)
            rows.append({"capture": cap, "region": reg, "y0": a, "x0": c, "lines": b - a, "pixels": d - c,
                         **{f"{k}_pct": round(100 * float(m[k][a:b, c:d].sum()) / n, 2) for k in m}})
        print(f"{cap}: " + "; ".join(f"{k} (line {y}, pixel {x})" for k, (y, x, _) in wins.items())
              + ("" if wins else "no C1/C2") + ("" if not notes else "  [" + "; ".join(notes) + "]"))

    (out / "windows.json").write_text(json.dumps(windows, indent=2))
    (out / "regions_info.json").write_text(json.dumps(info, indent=2))
    with open(out / "regions_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if not args.no_plot:
        plot(labels, looks, info, s, out / "regions_overlay.png")
    print(f"\nWrote {out / 'windows.json'}, {len(list((out / 'masks').glob('*.npy')))} masks in {out / 'masks'}, "
          f"{out / 'regions_summary.csv'}, {out / 'regions_info.json'}"
          + ("" if args.no_plot else f", {out / 'regions_overlay.png'}"))


def plot(labels, looks, info, s, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle
    import matplotlib.patheffects as pe
    caps = list(labels)
    col = {"C0": "white", "C1": "#ffd400", "C2": "#00e5ff"}
    fig, axs = plt.subplots(1, len(caps), figsize=(1.45 * len(caps) + 0.4, 3.2), squeeze=False,
                            gridspec_kw={"wspace": 0.08})
    for i, (ax, cap) in enumerate(zip(axs[0], caps)):
        lab = labels[cap]
        if cap in looks:
            ax.imshow(looks[cap], interpolation="nearest")
        else:
            ax.imshow(np.array([[2, 36, 196], [196, 127, 0], [109, 109, 109]], np.uint8)[lab], interpolation="nearest")
        m = class_masks(lab, info["rule"]["shoreline_px"])
        tint = np.zeros(lab.shape + (4,))
        tint[m["sea"]] = (0.01, 0.14, 0.77, 0.35)
        tint[m["shoreline"]] = (1.0, 0.25, 0.25, 0.9)
        ax.imshow(tint, interpolation="nearest")
        for k, (y0, x0) in info["captures"][cap]["windows"].items():
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), s, s, fill=False, ec=col.get(k, "w"), lw=1.2))
            ax.text(x0 + 10, y0 + 10, k, color=col.get(k, "w"), fontsize=7, va="top", fontweight="bold",
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
        o = info["captures"][cap].get("orientation")
        ax.set_title(cap.split("_")[0].capitalize() + ("" if not o else f"\nr = {o['scores'][info['captures'][cap]['applied']]:+.2f}"),
                     fontsize=8)
        ax.set_xticks([0, lab.shape[1]] if i == 0 else [])
        ax.set_yticks([0, lab.shape[0]] if i == 0 else [])
        if i == 0:
            for t, ha in zip(ax.get_xticklabels(), ("left", "right")):
                t.set_ha(ha)
            ax.set_ylabel("line", fontsize=8)
            ax.set_xlabel("pixel", fontsize=8)
        ax.tick_params(labelsize=7)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.legend(handles=[Patch(fc=(0.01, 0.14, 0.77, 0.5), label="sea (label)"),
                        Patch(fc=(1, 0.25, 0.25), label=f"shoreline (±{info['rule']['shoreline_px']} px)"),
                        Patch(fc="none", ec="#999999", label="C0 centre (white), C1 shoreline (yellow), C2 open water (cyan)")],
               loc="lower center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.5, 1.0, "Background: cube quicklook (670/555/445 nm) where a cube was given, else label colours; "
             "r = corr(not sea, log NIR/green) for the labels as applied", ha="center", va="bottom", fontsize=7)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
