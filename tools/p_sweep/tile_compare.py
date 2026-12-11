#!/usr/bin/env python3
"""
Tile check: full image with one profile vs the same image split into tiles with a profile per class.

For each capture the image is cut into a grid of square tiles (--sizes, default 256 128 64;
edge tiles keep their real size). Every tile is labelled with the majority class of its
pixels from the label masks (sea, land, cloud) and compressed as its own image. The script
compares, at the same quantizer setting (LL and A3 by default):

    full / base     the whole image, one profile (--base, default h1qbase)        reference
    full / <class>  the whole image with one of the class profiles                 context
    tiles / base    every tile with the base profile                              cost of splitting
    tiles / label   every tile with the profile of its majority class             the class idea
    tiles / oracle  every tile with whichever profile is smallest for it          upper bound

All rates count every tile's header, body and padding. Rate change against full / base:
splitting cost = tiles/base, class gain = tiles/base - tiles/label, net = tiles/label.

Class profiles (--from)
    Picked from class_sweep.py results: for each swept setting and class, the value with the
    lowest mean rate above each window's best, over every window of that class in the given
    folders (all captures, LL and A3 pooled). Settings from different folders are combined on
    the base profile (one-at-a-time optima, so not a joint optimum); nu_min is capped at nu_max.
    Override or add with --class-profile sea=h1qbase:P=8,vmax=1 (same syntax as final_compare).
    The profiles are chosen on the same captures and labels, and tiles get their class from
    the ground-truth labels: read the result as an upper bound for the idea.

Outputs in --out: class_profiles.json, tiles.json, results.csv (resume cache), tile_summary.md,
tile_B.png, verify.json with --verify.

Example (from the repository root)
    python tools/p_sweep/tile_compare.py --model-dir . --images data --masks results/regions/masks --from results/class_P results/class_structure results/class_vmax results/class_vmin results/class_tinc --verify --out results/tiles --workers 12
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p_sweep as ps  # noqa: E402
import quant_sweep as qs  # noqa: E402
import final_compare as fc  # noqa: E402
import class_sweep as cs  # noqa: E402

CLASSES = cs.CLASSES
LS_LONG = {v: k for k, v in cs.LS_SHORT.items()}
FIELDS = qs.FIELDS + ["predictor", "qprofile", "tile_size", "tile", "tile_class", "n_samples"]
PROFILE_KEYS = ("P", "local_sum", "mode", "vmin", "vmax", "tinc", "phi", "psi_lossy", "theta", "omega", "register")


def label_to_kv(param, label):
    if param == "structure":
        ls, m = label.split("-")
        return {"local_sum": LS_LONG[ls], "mode": "FULL" if m == "F" else "REDUCED"}
    if param == "local_sum":
        return {"local_sum": LS_LONG[label]}
    if param == "mode":
        return {"mode": label}
    return {param: int(label)}


def pick_profiles(folders, base):
    """Class profiles from class_sweep folders: per setting and class, the value with the lowest mean
    rate above best over all windows of that class."""
    by_param = defaultdict(list)
    for f in folders:
        f = Path(f)
        S = json.loads((f / "settings.json").read_text())
        rows = list(qs.read_csv(f / "results.csv", qs.KEY).values())
        by_param[S["param"]].append((S["labels"], rows, f.name))
    prof = {c: dict(base) for c in CLASSES}
    picks = {c: {} for c in CLASSES}
    for param, items in by_param.items():
        for c in CLASSES:
            rel = defaultdict(list)
            for labels, rows, fname in items:
                win = defaultdict(dict)
                for r in rows:
                    if r["cls"] == c:
                        win[(fname, r["image"], r["qprofile"])][r["value"]] = float(r["bps"])
                for w in win.values():
                    if len(w) < len(labels):
                        continue
                    best = min(w.values())
                    for v, b in w.items():
                        rel[v].append(100 * (b / best - 1))
            if not rel:
                continue
            mean = {v: float(np.mean(x)) for v, x in rel.items()}
            v = min(mean, key=mean.get)
            prof[c].update(label_to_kv(param, v))
            picks[c][param] = {"value": v, "mean_pct_above_best": round(mean[v], 3), "windows": len(rel[v])}
    for c in CLASSES:
        if prof[c]["vmin"] > prof[c]["vmax"]:
            picks[c]["note"] = f"nu_min {prof[c]['vmin']} capped at nu_max {prof[c]['vmax']}"
            prof[c]["vmin"] = prof[c]["vmax"]
    return prof, picks


def grid(ny, nx, s):
    return [(y0, min(y0 + s, ny), x0, min(x0 + s, nx)) for y0 in range(0, ny, s) for x0 in range(0, nx, s)]


def tile_class(masks, t):
    y0, y1, x0, x1 = t
    counts = {c: int(masks[c][y0:y1, x0:x1].sum()) for c in CLASSES if c in masks}
    if not counts or max(counts.values()) == 0:
        return "base", counts
    return max(counts, key=lambda c: (counts[c], -CLASSES.index(c))), counts


def summarise(out, pdf=False):
    S = json.loads((out / "settings.json").read_text())
    tiles = json.loads((out / "tiles.json").read_text())
    rows = list(qs.read_csv(out / "results.csv", qs.KEY).values())
    if not rows:
        return
    profs = S["profiles"]
    qprofs = S["qprofiles"]
    sizes = S["sizes"]
    caps = [n for n in S["captures"] if any(r["image"] == n for r in rows)]
    R = {(r["image"], r["qprofile"], r["tile_size"], r["tile"], r["predictor"]): r for r in rows}

    def bits(n, q, s, t, p):
        r = R.get((n, q, str(s), str(t), p))
        return (float(r["total_bits"]), float(r["rmse"]) ** 2 * int(r["n_samples"]), int(r["n_samples"]),
                int(r["max_abs_err"])) if r else None

    table = {}
    for n in caps:
        for q in qprofs:
            full = {p: bits(n, q, "full", 0, p) for p in profs}
            if full["base"] is None:
                continue
            ref = full["base"][0]
            ent = {"full / base": full["base"]}
            for c in CLASSES:
                if full.get(c):
                    ent[f"full / {c}"] = full[c]
            for s in sizes:
                tl = tiles[n][str(s)]
                acc = {"base": [0, 0, 0, 0], "label": [0, 0, 0, 0], "oracle": [0, 0, 0, 0]}
                ok = True
                for i, t in enumerate(tl):
                    got = {p: bits(n, q, s, i, p) for p in profs}
                    if any(v is None for v in got.values()):
                        ok = False
                        break
                    lab = t["class"] if t["class"] in got else "base"
                    for key, b in (("base", got["base"]), ("label", got[lab]), ("oracle", min(got.values(), key=lambda v: v[0]))):
                        a = acc[key]
                        a[0] += b[0]; a[1] += b[1]; a[2] += b[2]; a[3] = max(a[3], b[3])
                if ok:
                    for key, a in acc.items():
                        ent[f"tiles {s} / {key}"] = tuple(a)
            table[(n, q)] = (ref, ent)

    plt = qs._style()
    fig, axs = plt.subplots(len(qprofs), len(caps), figsize=(min(7.2, 1.55 * len(caps) + 0.6), 1.9 * len(qprofs)),
                            squeeze=False, sharex=True)
    xl = ["full"] + [str(s) for s in sizes]
    x = np.arange(len(xl))
    sty = {"base": ("#7F7F7F", "-", "tiles, base profile"), "label": ("#D55E00", "-", "tiles, class profile"),
           "oracle": ("#0072B2", "--", "tiles, best profile per tile")}
    for i, q in enumerate(qprofs):
        for j, n in enumerate(caps):
            ax = axs[i, j]
            if (n, q) not in table:
                continue
            ref, ent = table[(n, q)]
            for key, (col, ls, lab) in sty.items():
                y = [0.0] + [100 * (ent[f"tiles {s} / {key}"][0] / ref - 1) if f"tiles {s} / {key}" in ent else np.nan
                             for s in sizes]
                ax.plot(x, y, ls, marker="o", ms=2.5, lw=1.1, color=col, label=lab)
            ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
            if i == 0:
                ax.set_title(qs.short(n), fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{q}: rate vs full image (%)", fontsize=8)
            if i == len(qprofs) - 1:
                ax.set_xticks(x)
                ax.set_xticklabels(xl, fontsize=7)
                ax.set_xlabel("tile size", fontsize=8)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout()
    qs._save(fig, out, "tile_B", pdf)
    plt.close(fig)

    L = ["# Tile check: one profile for the whole image vs a profile per class tile", ""]
    L.append("Rates in bits/sample, every tile's header and padding included. Change against the whole image with the base "
             f"profile ({S['base_name']}); negative = fewer bits. Same quantizer in every row, so the error bound is the same.")
    L += ["", "## Class profiles", "", "| class | " + " | ".join(PROFILE_KEYS[:7]) + " | picked from |",
          "|---|" + "---|" * 8]
    for c in ["base"] + CLASSES:
        p = S["profile_settings"][c]
        src = "; ".join(f"{k} {v['value']} ({v['mean_pct_above_best']:.2f} % above best, {v['windows']} windows)"
                        for k, v in S["picks"].get(c, {}).items() if isinstance(v, dict)) or "–"
        note = S["picks"].get(c, {}).get("note")
        L.append(f"| {c} | " + " | ".join(str(p.get(k, "")) for k in PROFILE_KEYS[:7]) + f" | {src}{'; ' + note if note else ''} |")

    L += ["", "## 1. Rate per variant", ""]
    variants = ["full / base"] + [f"full / {c}" for c in CLASSES] + [f"tiles {s} / {k}" for s in sizes for k in ("base", "label", "oracle")]
    for q in qprofs:
        L += [f"**{q}**", "", "| variant | " + " | ".join(qs.short(n) for n in caps) + " |", "|---|" + "---|" * len(caps)]
        for v in variants:
            cells = []
            for n in caps:
                if (n, q) not in table or v not in table[(n, q)][1]:
                    cells.append("–")
                    continue
                ref, ent = table[(n, q)]
                b = ent[v]
                cells.append(f"{b[0] / b[2]:.4f} ({100 * (b[0] / ref - 1):+.2f} %)")
            L.append(f"| {v} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## 2. Splitting cost, class gain and net effect", "",
          "Points of rate against the whole image with the base profile. Splitting cost = tiles/base (+ = splitting costs "
          "bits). Class-profile gain = tiles/base − tiles/label (+ = the class profiles save bits). Net = tiles/label "
          "(− = the class-tile idea needs fewer bits than one profile on the whole image). Best possible = every tile with "
          "its cheapest profile, no classifier needed.", "",
          "| capture | quantizer | tile size | splitting cost | class-profile gain | net (class tiles) | best possible per tile |",
          "|---|---|---|---|---|---|---|"]
    for q in qprofs:
        for n in caps:
            if (n, q) not in table:
                continue
            ref, ent = table[(n, q)]
            for s in sizes:
                if f"tiles {s} / base" not in ent:
                    continue
                tb, tl, to = (100 * (ent[f"tiles {s} / {k}"][0] / ref - 1) for k in ("base", "label", "oracle"))
                L.append(f"| {qs.short(n)} | {q} | {s} | {tb:+.2f} | {tb - tl:+.2f} | {tl:+.2f} | {to:+.2f} |")

    L += ["", "## 3. Quality check", "",
          "Pooled RMSE and largest error of each variant at A3 should match: the quantizer, not the predictor, sets the error.", ""]
    for q in qprofs:
        if q == "LL":
            continue
        for n in caps:
            if (n, q) not in table:
                continue
            ent = table[(n, q)][1]
            parts = [f"{v}: {np.sqrt(b[1] / b[2]):.3f} / {b[3]}" for v, b in ent.items() if v in ("full / base",) or v.endswith("label")]
            L.append(f"- {qs.short(n)} {q} (RMSE / max |e|): " + "; ".join(parts))
    L += ["", "## Tiles", "", "| capture | tile size | tiles | sea / land / cloud tiles | pixels in a tile of another class |",
          "|---|---|---|---|---|"]
    for n in caps:
        for s in sizes:
            tl = tiles[n][str(s)]
            k = {c: sum(t["class"] == c for t in tl) for c in CLASSES}
            tot = sum(sum(t["counts"].values()) for t in tl)
            wrong = sum(sum(v for c, v in t["counts"].items() if c != t["class"]) for t in tl)
            L.append(f"| {qs.short(n)} | {s} | {len(tl)} | {k['sea']} / {k['land']} / {k['cloud']} | "
                     f"{100 * wrong / max(tot, 1):.1f} % |")
    if (out / "verify.json").exists():
        v = json.loads((out / "verify.json").read_text())
        L += ["", f"Fast engine vs the unmodified model on 16 × 16 crops: {sum(x['identical'] for x in v)}/{len(v)} identical."]
    bad = [r for r in rows if int(r["bound_violations"]) != 0]
    L.append(f"Bound |e| ≤ m: {'held in every run' if not bad else f'{len(bad)} run(s) break it'}.")
    L += ["", "Read as an upper bound: class profiles were picked on these captures, and tiles take their class from the "
          "ground-truth labels. Figure: `tile_B.png`."]
    (out / "tile_summary.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir")
    ap.add_argument("--images", nargs="+")
    ap.add_argument("--masks")
    ap.add_argument("--from", dest="sources", nargs="*", default=[], help="class_sweep.py output folders")
    ap.add_argument("--class-profile", nargs="*", default=[], help="CLASS=BASE:key=value,... overrides")
    ap.add_argument("--captures", nargs="+", default=fc.DEV + ["doha", "finnmark"])
    ap.add_argument("--base", default="h1qbase")
    ap.add_argument("--profiles", nargs="+", default=["LL", "A3"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[256, 128, 64])
    ap.add_argument("--out", default="tile_results")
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
        summarise(out, a.pdf)
        print(f"Summary: {out / 'tile_summary.md'}")
        return
    if not (a.model_dir and a.images and a.masks):
        ap.error("--model-dir, --images and --masks are required (unless --plot-only)")
    base_name, base = fc.parse_predictor(a.base)
    prof, picks = pick_profiles(a.sources, base)
    for spec in a.class_profile:
        c, _, rest = spec.partition("=")
        if c not in CLASSES:
            sys.exit(f"--class-profile {spec}: class must be one of {CLASSES}")
        prof[c] = fc.parse_predictor(f"{c}={rest}")[1]
        picks[c] = {"override": {"value": rest, "mean_pct_above_best": float("nan"), "windows": 0}}
    profiles = {"base": base, **prof}
    print("Class profiles:")
    for c, p in profiles.items():
        print(f"  {c:<6} " + ", ".join(f"{k} {p[k]}" for k in PROFILE_KEYS[:7]))
    ps.NC_OPTS.update(var=a.nc_var, axes=a.nc_axes)

    imgs, tiles = {}, {}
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
                    sys.exit(f"{mp.name}: mask {m.shape} does not match the cube's {ny} x {nx}")
                masks[label] = m.astype(bool)
        if not masks:
            print(f"  {qs.short(name)}: no masks, skipped")
            continue
        wl = ps.nc_wavelengths(path)
        wl = [float(v) for v in wl] if wl is not None and len(wl) == nz else None
        vis = [i for i, v in enumerate(wl) if 400 <= v <= 800] if wl else None
        vis = vis if vis and 2 <= len(vis) < nz else None
        db = [int(np.argmin(np.abs(np.asarray(wl) - t))) for t in (445, 555, 670)] if wl else [nz // 4, nz // 2, 3 * nz // 4]
        imgs[name] = {"path": str(Path(path).resolve()), "ny": ny, "nx": nx, "nz": nz, "wl": wl, "vis": vis, "db": db}
        tiles[name] = {}
        for s in a.sizes:
            tl = []
            for t in grid(ny, nx, s):
                c, counts = tile_class(masks, t)
                tl.append({"box": list(t), "class": c, "counts": counts})
            tiles[name][str(s)] = tl
        print(f"  {qs.short(name)}: " + ", ".join(f"{s}: {len(tiles[name][str(s)])} tiles" for s in a.sizes))
    caps = sorted(imgs, key=lambda n: (not qs.match_prefix(n, fc.DEV), n))
    if not caps:
        sys.exit("no capture with masks")
    qprofs = []
    for p in a.profiles:
        A, R = qs.parse_profile(p)
        qprofs.append({"name": qs.profile_name(A, R), "A": A, "R": R})
    (out / "class_profiles.json").write_text(json.dumps({"profiles": profiles, "picks": picks}, indent=1))
    (out / "tiles.json").write_text(json.dumps(tiles))
    (out / "settings.json").write_text(json.dumps({
        "base_name": base_name, "profiles": list(profiles), "profile_settings": profiles, "picks": picks,
        "qprofiles": [q["name"] for q in qprofs], "sizes": a.sizes, "captures": caps, "sources": a.sources}, indent=1))
    for sub in ("bands", "detail", "windows", "recon", "streams"):
        (out / sub).mkdir(exist_ok=True)

    def job(n, box, size, idx, tcls, pname, q, stage="tiles"):
        im = imgs[n]
        ct = (box[0], box[1], box[2], box[3], 0, im["nz"])
        crop = ps.crop_label(ct, im["ny"], im["nx"], im["nz"])
        h, w = box[1] - box[0], box[3] - box[2]
        name = f"tile_{pname}__{q['name']}"
        return {"path": im["path"], "image": n, "crop": crop, "crop_t": ct, "A": q["A"], "R": q["R"], "profile": name,
                "rid": qs.run_id(n, crop, name), "stage": stage, "save_recon": False, "out": str(out),
                "wavelengths": im["wl"], "windows": {"C0": [0, h, 0, w]}, "masks": {}, "sam_bands": list(range(im["nz"])),
                "vis_bands": im["vis"], "display_bands": im["db"], "psnr_bits": 16, "a_table": None, "r_table": None,
                **profiles[pname], "_p": pname, "_q": q["name"], "_size": size, "_idx": idx, "_cls": tcls,
                "_n": h * w * im["nz"]}

    jobs = []
    for n in caps:
        im = imgs[n]
        for q in qprofs:
            for p in profiles:
                jobs.append(job(n, (0, im["ny"], 0, im["nx"]), "full", 0, "full", p, q))
            for s in a.sizes:
                for i, t in enumerate(tiles[n][str(s)]):
                    for p in profiles:
                        jobs.append(job(n, t["box"], s, i, t["class"], p, q))
    print(f"{len(caps)} captures, {len(profiles)} profiles, {len(qprofs)} quantizer profiles: {len(jobs)} encodes")
    if a.dry_run:
        return
    workers = max(1, min(a.workers or os.cpu_count() or 1, 61 if os.name == "nt" else 10**6))
    with ProcessPoolExecutor(max_workers=workers, initializer=ps._init_worker, initargs=(a.model_dir, dict(ps.NC_OPTS))) as pool:
        if a.verify:
            n = caps[0]
            sub = (0, 16, 0, 16)
            vj = [job(n, sub, "verify", 0, "verify", p, q, "verify") for p in profiles for q in qprofs]
            res = list(pool.map(qs.verify_job, vj))
            (out / "verify.json").write_text(json.dumps(res, indent=1))
            if any(not r["identical"] for r in res):
                sys.exit(f"Verification failed for {[r['profile'] for r in res if not r['identical']]} - not running.")
            print(f"Verified {len(res)} crops against the unmodified model: all identical.")
        done = qs.read_csv(out / "results.csv", qs.KEY)
        todo = [j for j in jobs if qs.key_of(j) not in done]
        todo.sort(key=lambda j: -j["_n"])  # big jobs first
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
                    sys.exit(f"FAILED {qs.short(j['image'])} {j['crop']} {j['profile']}: {e}")
                row = res["row"]
                row.update(predictor=j["_p"], qprofile=j["_q"], tile_size=j["_size"], tile=j["_idx"],
                           tile_class=j["_cls"], n_samples=j["_n"])
                qs.append_csv(out / "results.csv", FIELDS, row)
                k += 1
                if k % 50 == 0 or k == len(todo):
                    print(f"  [{k}/{len(todo)}, {(time.time() - t0) / 60:.1f} min]")
    summarise(out, a.pdf)
    print(f"Results: {out / 'results.csv'}\nSummary: {out / 'tile_summary.md'}")


if __name__ == "__main__":
    main()
