#!/usr/bin/env python3
"""
Class check: do water, land and cloud prefer different predictor settings?

For every capture with label masks, the script cuts one class-pure window per class
(sea, land, cloud), compresses each window as its own image, and sweeps ONE predictor
setting around a base profile, at lossless and A3 by default. If the best value differs
between classes of the same capture by more than it differs between captures, per-class
predictor settings could pay off; the summary says how much they would save.

Windows (chosen from the labels only, never from compression results)
    For each class present in a capture, the window with the highest share of that class.
    All classes of one capture use the same size: the largest of --sizes (256, 192, 128,
    96, 64) at which every class reaches --purity (95 %) of its pixels; ties go to the window
    nearest the image centre. A class that cannot reach --purity even at the smallest size
    is left out and listed. Windows are written to windows.json.
    Each window is compressed as a separate image, so start-up costs are included and its
    rate is higher than the same pixels inside a full image. Compare values within a window
    and best values between windows, not absolute rates between window sizes.

Sweeps (--param, --values; one setting at a time on --base)
    P             number of prediction bands, e.g. --values 0-15
    structure     local sum type x prediction mode; default all eight combinations
    local_sum     wide-neighbor, narrow-neighbor, wide-column, narrow-column
    mode          FULL, REDUCED
    vmax, vmin, tinc, phi, psi_lossy, theta, omega, register   integers or ranges (a-b)
                  negative values need the = form: --values=-6-2
--base: vorhaug, h1qbase (default) or NAME=BASE:key=value,... as in final_compare.py.

Outputs in --out
    windows.json, results.csv (one row per encode, also the resume cache), regions.csv,
    class_summary.md, class_<param>_B.png (rate above each window's best value) and
    verify.json with --verify.

Example (from the repository root)
    python tools/p_sweep/class_sweep.py --model-dir . --images data --masks results/regions/masks --param P --values 0-15 --verify --out results/class_P --workers 12
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
import quant_sweep as qs  # noqa: E402
import final_compare as fc  # noqa: E402

CLASSES = ["sea", "land", "cloud"]
COLORS = {"sea": "#0072B2", "land": "#D55E00", "cloud": "#7F7F7F"}
FIELDS = qs.FIELDS + ["predictor", "qprofile", "cls", "param", "value"]
LS_SHORT = {"WIDE_NEIGHBOR_ORIENTED": "WN", "NARROW_NEIGHBOR_ORIENTED": "NN", "WIDE_COLUMN_ORIENTED": "WC",
            "NARROW_COLUMN_ORIENTED": "NC"}


def parse_values(param, spec):
    """Values of the swept setting, in sweep order, as (label, {key: value}) pairs."""
    if param == "structure":
        if not spec:
            spec = [f"{ls}/{m}" for ls in qs.LS_ALIASES for m in ("full", "reduced")]
        out = []
        for s in spec:
            ls, _, m = s.partition("/")
            ls = qs.LS_ALIASES.get(ls.lower(), ls.upper())
            if ls not in LS_SHORT or m.upper() not in ("FULL", "REDUCED"):
                sys.exit(f"--values {s}: use local-sum/mode, e.g. wide-neighbor/full")
            out.append((f"{LS_SHORT[ls]}-{m[0].upper()}", {"local_sum": ls, "mode": m.upper()}))
        return out
    if param == "local_sum":
        out = []
        for s in spec or list(qs.LS_ALIASES):
            ls = qs.LS_ALIASES.get(s.lower(), s.upper())
            if ls not in LS_SHORT:
                sys.exit(f"--values {s}: unknown local sum type")
            out.append((LS_SHORT[ls], {"local_sum": ls}))
        return out
    if param == "mode":
        return [(m.upper(), {"mode": m.upper()}) for m in (spec or ["FULL", "REDUCED"])]
    if param not in fc.INT_KEYS:
        sys.exit(f"--param {param}: not a predictor setting this script can sweep")
    if not spec:
        sys.exit(f"--param {param} needs --values")
    vals = []
    for s in spec:
        for tok in filter(None, s.split(",")):
            m = re.fullmatch(r"(-?\d+)-(-?\d+)", tok)
            if m:
                vals += list(range(int(m[1]), int(m[2]) + 1))
            elif re.fullmatch(r"-?\d+", tok):
                vals.append(int(tok))
            else:
                sys.exit(f"--values {tok}: use integers or ranges such as 0-15")
    return [(str(v), {param: v}) for v in dict.fromkeys(vals)]


def boxfrac(mask, s):
    """Share of mask pixels in every s x s window, indexed by the window's top-left corner."""
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(mask, axis=0), axis=1)
    tot = ii[s:, s:] - ii[:-s, s:] - ii[s:, :-s] + ii[:-s, :-s]
    return tot / float(s * s)


def best_window(mask, s):
    f = boxfrac(mask, s)
    top = f.max()
    ys, xs = np.nonzero(f >= top - 1e-12)
    cy, cx = (mask.shape[0] - s) / 2, (mask.shape[1] - s) / 2
    i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
    return int(ys[i]), int(xs[i]), float(top)


def choose_windows(masks, sizes, purity):
    """{cls: [y0, y1, x0, x1, share]} with one common size, and the classes left out."""
    smin = min(sizes)
    ok = [c for c in CLASSES if c in masks and best_window(masks[c], smin)[2] >= purity]
    dropped = [c for c in CLASSES if c in masks and c not in ok]
    for s in sorted(sizes, reverse=True):
        found = {}
        for c in ok:
            y0, x0, share = best_window(masks[c], s)
            if share < purity:
                break
            found[c] = [y0, y0 + s, x0, x0 + s, round(share, 4)]
        else:
            return found, dropped
    return {}, dropped


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def report(out, pdf=False):
    S = json.loads((out / "settings.json").read_text())
    rows = list(qs.read_csv(out / "results.csv", qs.KEY).values()) if (out / "results.csv").exists() else []
    if not rows:
        return
    labels = S["labels"]
    param = S["param"]
    seen = list(dict.fromkeys(r["qprofile"] for r in rows))
    qprofs = [q for q in S.get("profiles", []) if q in seen] + [q for q in seen if q not in S.get("profiles", [])]
    caps = [c for c in S["captures"] if any(r["image"] == c for r in rows)]
    rate = {(r["image"], r["cls"], r["qprofile"], r["value"]): _f(r["bps"]) for r in rows}
    wins = json.loads((out / "windows.json").read_text())

    ymax = float(S.get("ymax", 3.0))

    def curve(n, c, q):
        return np.array([rate.get((n, c, q, v), np.nan) for v in labels])

    plt = qs._style()
    fig, axs = plt.subplots(len(qprofs), len(caps), figsize=(min(7.2, 1.6 * len(caps) + 0.6), 1.9 * len(qprofs)),
                            squeeze=False, sharex=True)
    x = np.arange(len(labels))
    for i, q in enumerate(qprofs):
        for j, n in enumerate(caps):
            ax = axs[i, j]
            for c in CLASSES:
                y = curve(n, c, q)
                if np.isfinite(y).any():
                    d = 100 * (y / np.nanmin(y) - 1)
                    ax.plot(x, np.minimum(d, ymax), "-o", ms=2.2, lw=1.1, color=COLORS[c], label=c)
                    hi = d > ymax
                    ax.plot(x[hi], np.full(hi.sum(), ymax), "^", ms=3.5, color=COLORS[c])
            ax.set_ylim(-0.04 * ymax, ymax * 1.06)
            if i == 0:
                ax.set_title(qs.short(n), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{q}: % above best", fontsize=8)
            if i == len(qprofs) - 1:
                step = max(1, len(labels) // 8)
                ax.set_xticks(x[::step])
                ax.set_xticklabels(labels[::step], rotation=60 if param in ("structure", "local_sum") else 0, fontsize=7)
                ax.set_xlabel(param, fontsize=8)
    h, l = [], []
    for ax in axs.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    if h:
        fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, -0.02 if param != "structure" else -0.06))
    fig.tight_layout()
    qs._save(fig, out, f"class_{param}_B", pdf)
    plt.close(fig)

    L = [f"# Class check: best {param} for water, land and cloud", ""]
    L.append(f"Base profile {S['base_name']}: " + ", ".join(f"{k} {v}" for k, v in S["base"].items()
                                                          if k in ("P", "local_sum", "mode", "vmin", "vmax", "tinc", "phi", "psi_lossy")) + ".")
    L.append(f"Swept: {param} = {', '.join(labels)}. Each window is compressed as its own image (start-up included).")
    L += ["", "## Windows", "", "| capture | class | lines | pixels | size | class share |", "|---|---|---|---|---|---|"]
    for n in caps:
        for c, w in wins.get(n, {}).get("windows", {}).items():
            L.append(f"| {qs.short(n)} | {c} | {w[0]}–{w[1]} | {w[2]}–{w[3]} | {w[1] - w[0]} | {100 * w[4]:.1f} % |")
        for c in wins.get(n, {}).get("dropped", []):
            L.append(f"| {qs.short(n)} | {c} | – | – | – | below the purity limit, left out |")

    L += ["", "## 1. Best value per class", "",
          "Best value and its rate (bits/sample); in brackets the spread of the curve (worst value above best).", "",
          "| capture | quantizer | " + " | ".join(CLASSES) + " | same best? |", "|---|---|---|---|---|---|"]
    gains, scene_gains = [], []
    for q in qprofs:
        for n in caps:
            cells, bests = [], []
            for c in CLASSES:
                y = curve(n, c, q)
                if not np.isfinite(y).any():
                    cells.append("–")
                    continue
                k = int(np.nanargmin(y))
                bests.append(labels[k])
                cells.append(f"{labels[k]}: {y[k]:.4f} (+{100 * (np.nanmax(y) / y[k] - 1):.1f} %)")
            L.append(f"| {qs.short(n)} | {q} | " + " | ".join(cells) + f" | {'yes' if len(set(bests)) <= 1 else 'no'} |")

    L += ["", "## 2. What per-class settings would save", "",
          "Common value = the one value with the lowest summed rate over the classes of that capture (equal window sizes, "
          "so equal weight). Per-class gain = rate at the common value against rate at the class's own best value.", "",
          "| capture | quantizer | common value | " + " | ".join(f"{c} gain" for c in CLASSES) + " |", "|---|---|---|---|---|---|"]
    for q in qprofs:
        tot_global = None
        for n in caps:
            ys = {c: curve(n, c, q) for c in CLASSES if np.isfinite(curve(n, c, q)).any()}
            if not ys:
                continue
            tot = np.nansum(np.vstack(list(ys.values())), axis=0)
            kc = int(np.argmin(tot))
            tot_global = tot if tot_global is None else tot_global + tot
            cells = []
            for c in CLASSES:
                if c not in ys:
                    cells.append("–")
                    continue
                g = 100 * (1 - np.nanmin(ys[c]) / ys[c][kc])
                gains.append((g, n, c, q))
                cells.append(f"{g:.2f} %")
            L.append(f"| {qs.short(n)} | {q} | {labels[kc]} | " + " | ".join(cells) + " |")
        if tot_global is not None:
            kg = int(np.argmin(tot_global))
            for n in caps:
                ys = [curve(n, c, q) for c in CLASSES if np.isfinite(curve(n, c, q)).any()]
                if ys:
                    t = np.nansum(np.vstack(ys), axis=0)
                    scene_gains.append((100 * (1 - t.min() / t[kg]), n, q, labels[kg]))

    L += ["", "## 3. Per-class against per-scene tuning", ""]
    for q in qprofs:
        cg = [g for g, _, _, qq in gains if qq == q]
        sg = [g for g, _, qq, _ in scene_gains if qq == q]
        if cg:
            kg = next(v for _, _, qq, v in scene_gains if qq == q) if sg else "–"
            L.append(f"- {q}: one value for every capture ({param} = {kg}) → best value per capture saves "
                     f"{np.mean(sg):.2f} % on average (max {max(sg):.2f} %); best value per class within a capture saves "
                     f"a further {np.mean(cg):.2f} % on average (max {max(cg):.2f} %).")
    if gains:
        g, n, c, q = max(gains)
        L.append(f"- Largest per-class gain: {g:.2f} % ({qs.short(n)}, {c}, {q}).")
    L += ["", "Read with the window sizes in mind: small windows are dominated by start-up, which favours settings that "
          "learn fast. A per-class gain also has to pay for splitting the image (a header and a fresh start per tile).", ""]
    if (out / "verify.json").exists():
        v = json.loads((out / "verify.json").read_text())
        L.append(f"Fast engine vs the unmodified model on 16 × 16 crops: {sum(x['identical'] for x in v)}/{len(v)} identical.")
    bad = [r for r in rows if int(r["bound_violations"]) != 0]
    L.append(f"Bound |e| ≤ m: {'held in every run' if not bad else f'{len(bad)} run(s) break it'}.")
    L += ["", f"Figure: `class_{param}_B.png` (rate above each window's best value; one panel per capture and quantizer; "
          f"values above {ymax:g} % are drawn as triangles at the top edge)."]
    (out / "class_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--masks", help="folder with <capture>__{sea,land,cloud}.npy from make_regions.py")
    ap.add_argument("--captures", nargs="+", default=fc.DEV + ["doha", "finnmark"])
    ap.add_argument("--param", default="P")
    ap.add_argument("--values", nargs="*")
    ap.add_argument("--base", default="h1qbase")
    ap.add_argument("--profiles", nargs="+", default=["LL", "A3"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 192, 128, 96, 64])
    ap.add_argument("--purity", type=float, default=0.95)
    ap.add_argument("--ymax", type=float, default=3.0, help="top of the figure's y axis, in %% above best (default 3)")
    ap.add_argument("--out", default="class_results")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--nc-var")
    ap.add_argument("--nc-axes")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        report(out, a.pdf)
        print(f"Summary: {out / 'class_summary.md'}")
        return
    if not (a.model_dir and a.images and a.masks):
        ap.error("--model-dir, --images and --masks are required (unless --plot-only)")
    base_name, base = fc.parse_predictor(a.base)
    values = parse_values(a.param, a.values)
    ps.NC_OPTS.update(var=a.nc_var, axes=a.nc_axes)

    imgs, wins = {}, {}
    for path in ps.collect_images(a.images):
        name, _, nz, ny, nx = ps.parse_image_name(path)
        if not qs.match_prefix(name, a.captures):
            continue
        masks = {}
        for mp in sorted(Path(a.masks).glob("*__*.npy")):
            cap, label = mp.stem.split("__", 1)
            if label in CLASSES and qs.match_prefix(name, [cap]):
                m = np.load(mp)
                if m.shape != (ny, nx):
                    sys.exit(f"{mp.name}: mask {m.shape} does not match the cube's {ny} x {nx} lines x pixels")
                masks[label] = m.astype(bool)
        if not masks:
            print(f"  {qs.short(name)}: no masks, skipped")
            continue
        w, dropped = choose_windows(masks, a.sizes, a.purity)
        if not w:
            print(f"  {qs.short(name)}: no class reaches {100 * a.purity:.0f} % in a {min(a.sizes)}-pixel window, skipped")
            continue
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl] if wl is not None and len(wl) == nz else None
        vis = [i for i, v in enumerate(wl) if 400 <= v <= 800] if wl else None
        vis = vis if vis and 2 <= len(vis) < nz else None
        db = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (445, 555, 670)] if wl else [nz // 4, nz // 2, 3 * nz // 4]
        imgs[name] = {"path": str(Path(path).resolve()), "ny": ny, "nx": nx, "nz": nz, "wl": wl, "vis": vis, "db": db}
        wins[name] = {"windows": w, "dropped": dropped}
        print(f"  {qs.short(name)}: " + ", ".join(f"{c} {v[1] - v[0]}² ({100 * v[4]:.0f} %)" for c, v in w.items())
              + (f"; left out: {', '.join(dropped)}" if dropped else ""))
    caps = sorted(imgs, key=lambda n: (not qs.match_prefix(n, fc.DEV), n))
    if not caps:
        sys.exit("no capture with usable masks")
    (out / "windows.json").write_text(json.dumps(wins, indent=1))
    for sub_ in ("bands", "detail", "windows", "recon", "streams"):
        (out / sub_).mkdir(exist_ok=True)
    labels = [lab for lab, _ in values]
    (out / "settings.json").write_text(json.dumps({"param": a.param, "labels": labels, "base_name": base_name,
                                                    "base": base, "captures": caps}, indent=1))
    qprofs = []
    for p in a.profiles:
        A, R = qs.parse_profile(p)
        qprofs.append({"name": qs.profile_name(A, R), "A": A, "R": R})
    S = json.loads((out / "settings.json").read_text())
    S["profiles"] = [q["name"] for q in qprofs]
    S["ymax"] = a.ymax
    (out / "settings.json").write_text(json.dumps(S, indent=1))

    def job(n, c, lab, kv, q, stage="sweep", sub=None):
        im = imgs[n]
        y0, y1, x0, x1 = wins[n]["windows"][c][:4]
        ct = sub or (y0, y1, x0, x1, 0, im["nz"])
        crop = ps.crop_label(ct, im["ny"], im["nx"], im["nz"])
        h, w = ct[1] - ct[0], ct[3] - ct[2]
        pname = f"{a.param}_{lab}"
        name = f"{pname}__{q['name']}"
        return {"path": im["path"], "image": n, "crop": crop, "crop_t": ct, "A": q["A"], "R": q["R"], "profile": name,
                "rid": qs.run_id(n, crop, name), "stage": stage, "save_recon": False, "out": str(out),
                "wavelengths": im["wl"], "windows": {"C0": [0, h, 0, w]}, "masks": {}, "sam_bands": list(range(im["nz"])),
                "vis_bands": im["vis"], "display_bands": im["db"], "psnr_bits": 16, "a_table": None, "r_table": None,
                **{**base, **kv}, "_pred": pname, "_q": q["name"], "_cls": c, "_val": lab}

    jobs = [job(n, c, lab, kv, q) for n in caps for c in wins[n]["windows"] for lab, kv in values for q in qprofs]
    print(f"{len(caps)} captures, {sum(len(wins[n]['windows']) for n in caps)} class windows x {len(values)} values x "
          f"{len(qprofs)} quantizer profiles = {len(jobs)} encodes")
    if a.dry_run:
        return
    workers = max(1, min(a.workers or os.cpu_count() or 1, 61 if os.name == "nt" else 10**6))
    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker, initargs=(a.model_dir, dict(ps.NC_OPTS))) as pool:
        if a.verify:
            n = caps[0]
            c = next(iter(wins[n]["windows"]))
            y0, y1, x0, x1 = wins[n]["windows"][c][:4]
            sub = (y0, y0 + min(16, y1 - y0), x0, x0 + min(16, x1 - x0), 0, imgs[n]["nz"])
            vj = [job(n, c, lab, kv, q, "verify", sub) for lab, kv in values for q in qprofs]
            res = list(pool.map(qs.verify_job, vj))
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            bad = [r for r in res if not r["identical"]]
            if bad:
                sys.exit(f"Verification failed for {[r['profile'] for r in bad]} - not running.")
            print(f"Verified {len(res)} crops against the unmodified model: all identical.")
        done = qs.read_csv(out / "results.csv", qs.KEY)
        todo = [j for j in jobs if qs.key_of(j) not in done]
        print(f"Runs: {len(todo)} to do on {workers} workers")
        t0 = time.time()
        pend = {pool.submit(qs.run_job, j): j for j in todo}
        k = 0
        while pend:
            fin, _ = wait(pend, return_when=FIRST_COMPLETED)
            for fu in fin:
                j = pend.pop(fu)
                try:
                    res = fu.result()
                except Exception as e:
                    pool.shutdown(wait=False, cancel_futures=True)
                    sys.exit(f"FAILED {qs.short(j['image'])} {j['_cls']} {j['profile']}: {e}")
                row = res["row"]
                row.update(predictor=j["_pred"], qprofile=j["_q"], cls=j["_cls"], param=a.param, value=j["_val"])
                qs.append_csv(out / "results.csv", FIELDS, row)
                for rr in res["regions"]:
                    qs.append_csv(out / "regions.csv", qs.REGION_FIELDS, rr)
                k += 1
                print(f"  [{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min] {qs.short(j['image']):<10} {j['_cls']:<5} "
                      f"{j['profile']:<24} {float(row['bps']):.4f} bps")
    report(out, a.pdf)
    print(f"Results: {out / 'results.csv'}\nSummary: {out / 'class_summary.md'}")


if __name__ == "__main__":
    main()
