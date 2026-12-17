"""Apply frozen training winners to new regions, and account for every full-scene sample."""

from statistics import fmean

from .search import ENC
from .tiles import GROUPS, spread


def saving(reference, cost):
    return 100 * (reference - cost) / reference


def whole_cost(engine, scene, shape, x):
    h, w, z = shape
    entire = dict(y=0, x=0, h=h, w=w, scene=scene, samples=h * w * z)
    return engine.evaluate([entire], x)[0]


def measure_reference(engine, shapes, reference):
    """Re-encode each acquisition before SA and cache the results by scene, geometry and X."""
    rows = []
    for scene, shape in shapes.items():
        counts = whole_cost(engine, scene, shape, reference["x"])[reference["encoder"]]
        h, w, z = shape
        rows.append(dict(scene=scene, samples=h * w * z, bps=counts["bits"] / (h * w * z), **counts))
    return dict(profile=reference, scenes=rows, mean_bps=fmean(r["bps"] for r in rows))


def check(engine, fold, scene, tiles, profiles, shape, reference=None):
    a = engine.a
    results = {k: [] for k in ("heldout", "encoders", "validation_tiles", "validation", "full", "tile_rates")}
    tests = []
    for c in GROUPS:
        pool = [t for t in tiles if t["actual"] == c and t["split"] in ("test", "pool")]
        tests.extend(spread(pool, a.test_per_class, f"test/{a.split_seed}/{scene}/{c}"))
    if not tests:
        raise ValueError(f"No test tiles in {scene}")
    base = profiles["global"]
    measured = {k: engine.evaluate(tests, p["x"]) for k, p in profiles.items()}
    for c in GROUPS:
        idx = [i for i, t in enumerate(tests) if t["actual"] == c]
        if not idx:
            continue
        samples = sum(tests[i]["samples"] for i in idx)
        base_bits = sum(measured["global"][i][base["encoder"]]["bits"] for i in idx)
        for k, p in profiles.items():
            for e in ENC:
                bits = sum(measured[k][i][e]["bits"] for i in idx)
                record = dict(
                    fold=fold,
                    scene=scene,
                    actual=c,
                    profile=k,
                    encoder=e,
                    tiles=len(idx),
                    samples=samples,
                    bits=bits,
                    bps=bits / samples,
                )
                results["encoders"].append(record)
                if e == p["encoder"]:
                    results["heldout"].append(
                        dict(
                            **record,
                            baseline_bps=base_bits / samples,
                            saving_pct=saving(base_bits, bits),
                            matched=k == c,
                        )
                    )
    for i, t in enumerate(tests):
        k = t["actual"] if t["actual"] in profiles else "global"
        eb = base["encoder"]
        ep = profiles[k]["encoder"]
        b = measured["global"][i][eb]["bits"]
        u = measured[k][i][ep]["bits"]
        same = measured[k][i][eb]["bits"]
        results["validation_tiles"].append(
            dict(
                fold=fold,
                **t,
                profile=k,
                encoder=ep,
                global_encoder=eb,
                global_bits=b,
                adaptive_bits=u,
                specialized_with_global_encoder_bits=same,
                saving_pct=saving(b, u),
                max_abs_error=measured[k][i][ep]["max_abs_error"],
            )
        )

    def total(rows, field):
        return sum(r[field] for r in rows)

    for subset in ("all", "specialized"):
        rows = [r for r in results["validation_tiles"] if subset == "all" or r["profile"] != "global"]
        if not rows:
            continue
        samples = total(rows, "samples")
        b = total(rows, "global_bits")
        u = total(rows, "adaptive_bits")
        h = total(rows, "specialized_with_global_encoder_bits")
        results["validation"].append(
            dict(
                fold=fold,
                scene=scene,
                subset=subset,
                tiles=len(rows),
                samples=samples,
                global_bits=b,
                adaptive_bits=u,
                global_bps=b / samples,
                adaptive_bps=u / samples,
                saving_pct=saving(b, u),
                fixed_encoder_saving_pct=saving(b, h),
                improved_tiles=sum(r["saving_pct"] > 0 for r in rows),
                tied_tiles=sum(r["saving_pct"] == 0 for r in rows),
            )
        )
    if a.no_full:
        return results
    H, W, Z = shape
    all_samples = H * W * Z
    # The learned global profile stays independent of the optional historical comparator.
    fold_cost = whole_cost(engine, scene, shape, base["x"])
    fold_whole = fold_cost[base["encoder"]]
    whole_profile = reference or base
    whole_rates = whole_cost(engine, scene, shape, reference["x"]) if reference else fold_cost
    whole = whole_rates[whole_profile["encoder"]]
    shared = engine.evaluate(tiles, base["x"])
    routed = {}
    for k, p in profiles.items():
        if k == "global":
            continue
        indices = [i for i, t in enumerate(tiles) if t["actual"] == k]
        if indices:
            costs = engine.evaluate([tiles[i] for i in indices], p["x"])
            routed.update(zip(indices, costs))
    for i, t in enumerate(tiles):
        k = t["actual"] if i in routed else "global"
        eb = base["encoder"]
        ep = profiles[k]["encoder"]
        b = shared[i][eb]
        u = routed.get(i, shared[i])[ep]
        results["tile_rates"].append(
            dict(
                fold=fold,
                **t,
                profile=k,
                encoder=ep,
                global_encoder=eb,
                global_bits=b["bits"],
                adaptive_bits=u["bits"],
                header_bits=u["header_bits"],
                padding_bits=u["pad_bits"],
                global_header_bits=b["header_bits"],
                global_padding_bits=b["pad_bits"],
                saving_pct=saving(b["bits"], u["bits"]),
                max_abs_error=u["max_abs_error"],
            )
        )
    rows = results["tile_rates"]
    assert total(rows, "samples") == all_samples
    # Optional framing: tile stream lengths, plus any explicitly budgeted routing metadata.
    framing = a.frame_bits * len(tiles)
    side = a.route_bits * len(tiles)
    b = total(rows, "global_bits") + framing
    u = total(rows, "adaptive_bits") + framing + side
    w = whole["bits"]
    results["full"].append(
        dict(
            fold=fold,
            scene=scene,
            whole_bps=w / all_samples,
            tiled_bps=b / all_samples,
            adaptive_bps=u / all_samples,
            saving_vs_tiled_pct=saving(b, u),
            saving_vs_whole_pct=saving(w, u),
            tiles=len(tiles),
            samples=all_samples,
            whole_bits=w,
            tiled_bits=b,
            adaptive_bits=u,
            specialized_tiles=len(routed),
            framing_bits=framing,
            routing_bits=side,
            header_bits=total(rows, "header_bits"),
            padding_bits=total(rows, "padding_bits"),
            whole_encoder=whole_profile["encoder"],
            whole_header_bits=whole["header_bits"],
            whole_padding_bits=whole["pad_bits"],
            max_abs_error=max(r["max_abs_error"] for r in rows),
            whole_max_abs_error=whole["max_abs_error"],
            **{f"whole_{e}_bps": whole_rates[e]["bits"] / all_samples for e in ENC},
        )
    )
    if reference:
        results["full"][0].update(
            whole_source="archived_sa",
            fold_whole_encoder=base["encoder"],
            fold_whole_bits=fold_whole["bits"],
            fold_whole_bps=fold_whole["bits"] / all_samples,
            fold_whole_max_abs_error=fold_whole["max_abs_error"],
            saving_vs_fold_whole_pct=saving(fold_whole["bits"], u),
        )
    return results
