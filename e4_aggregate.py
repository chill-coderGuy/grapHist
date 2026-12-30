"""Reduce companion JSON only. Rounded eval_suite JSON cannot establish a gate."""
import argparse
import json
import math
from decimal import Decimal
import statistics as stats
from pathlib import Path

EDGES = {"edge_rand_H": .10, "edge_2hop_H": .08}
SECONDARY = ("clust_deg2_r2_H", "mean_cn_r2_H", "cn_2hop_log1p_r2_H")
F1 = ("pannuke_pan_f1", "nucls_slide_f1", "bracs_wsi_cv_all_f1")
PAN = (*EDGES, *SECONDARY, "deg_r2_H", "mean_dist_r2_H", "feat_r2_H",
       "ridge_r2", "effective_rank", "pca5_variance")
OUTCOMES = {
    (True, True): ("1a", "Adjacency recoverability improved with the primary morphology guard met "
                    "and predefined downstream lift. Attribution exclusively to topology is unsupported."),
    (True, False): ("1b", "Adjacency recoverability improved with the primary morphology guard met. "
                     "Predefined downstream improvement was not demonstrated. Topology may still matter."),
    (False, True): ("2", "Downstream improvement observed. Intended structural manipulation not established."),
    (False, False): ("3", "Neither predefined criterion was met. The utility of topology remains unresolved."),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(entries):
    result = dict(entries)
    require(len(entries) == len(result), "duplicate JSON key")
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)


def check_finite(obj):
    if isinstance(obj, dict):
        for value in obj.values():
            check_finite(value)
    elif isinstance(obj, list):
        for value in obj:
            check_finite(value)
    elif isinstance(obj, float):
        require(math.isfinite(obj), "nonfinite value")


def validate(record):
    check_finite(record)
    cfg = record["config"]
    require(cfg["schema"] == "E4-v2.1-raw" and cfg["probe_seed"] == 0 and
            cfg["ridge_lambda"] == 10 and cfg["unit"] == "F1_points", "wrong protocol")
    expected = {"pan": (3, list(PAN)), "nucls": (5, [F1[1]]), "bracs": (5, [F1[2]])}
    expected["pan"][1].append(F1[0])
    if cfg["groups"]:
        require({"intensity", "morphology", "texture"} <= set(cfg["groups"]), "missing feature groups")
        expected["pan"][1].extend(f"{method}:{name}" for method in ("mlp2", "ridge") for name in cfg["groups"])
    for subset in cfg["transfer"]:
        expected[subset] = (5, [*EDGES, *SECONDARY, "deg_r2_H"])
    require(set(record["folds"]) == set(expected), "missing or unexpected dataset")
    for dataset, (count, keys) in expected.items():
        folds = record["folds"][dataset]
        require(len(folds) == count and len({f["id"] for f in folds}) == count, "invalid folds")
        for fold in folds:
            require(bool(fold["id"]) and set(keys) <= fold["metrics"].keys(), f"missing metrics in {dataset}")
            for k, v in fold["metrics"].items():
                require(type(v) in (int, float) and math.isfinite(v), f"invalid {k}")


def compare(pair_list):
    summary = {}
    for ds, folds in pair_list[0][0]["folds"].items():
        for key in folds[0]["metrics"]:
            diffs = {}
            for lhs, rhs in pair_list:
                a, b = lhs["folds"][ds], rhs["folds"][ds]
                delta = [float(Decimal(str(v["metrics"][key])) - Decimal(str(u["metrics"][key]))) for u, v in zip(a, b)]
                diffs[str(lhs["seed"])] = {"fold_deltas": delta, "delta": stats.mean(delta)}
            d = [v["delta"] for v in diffs.values()]
            summary[ds + "." + key] = dict(pairs=diffs, mean=stats.mean(d),
                                           sd_ddof1=stats.stdev(d), sd_ddof0=stats.pstdev(d))
    return summary


def clears(row, minimum):
    return row["mean"] >= minimum and row["mean"] > 2 * row["sd_ddof1"]


def aggregate(records, failures=()):
    runs = {}
    for record in records:
        validate(record)
        arm, seed = record["arm"], record["seed"]
        require(type(seed) is int and seed in range(3) or arm == "frozen" and seed is None, "invalid seed")
        key = (arm, seed)
        require(key not in runs and arm in ("armA", "armB", "frozen") and
                (arm == "frozen") == (seed is None), "duplicate or invalid run")
        runs[key] = record
    expected = {(arm, seed) for arm in ("armA", "armB") for seed in range(3)}
    failed = set(failures)
    require(len(failed) == len(failures) and failed <= expected and not failed.intersection(runs)
            and set(runs) - {("frozen", None)} == expected - failed, "missing or conflicting run")
    seeds = [s for s in range(3) if ("armA", s) in runs and ("armB", s) in runs]
    require(len(seeds) >= 2, "fewer than two complete pairs")
    ref = runs["armA", seeds[0]]
    for rec in runs.values():
        if rec["arm"] != "frozen":
            for field in ("settings", "shards", "commit"):
                require(rec["training"][field] == ref["training"][field], "inconsistent training " + field)
        require(rec["config"] == ref["config"], "inconsistent configuration")
        for ds, folds in ref["folds"].items():
            for a, b in zip(folds, rec["folds"][ds]):
                require(a["id"] == b["id"] and a["metrics"].keys() == b["metrics"].keys(),
                        f"mismatched folds or metrics: {ds}")
    pairs = [(runs["armA", s], runs["armB", s]) for s in seeds]
    diff = compare(pairs)
    edges = {k: clears(diff["pan." + k], v) for k, v in EDGES.items()}
    guard = diff["pan.feat_r2_H"]["mean"] >= -.05
    manipulation = all(edges.values()) and guard
    downstream = {k: clears(diff[d + "." + k], 1.) for d, k in zip(("pan", "nucls", "bracs"), F1)}
    secondary = {k: clears(diff["pan." + k], .05) for k in SECONDARY}
    topology = sum(secondary.values()) >= 2
    flags = [k for k in diff if k.startswith("pan.mlp2:") and diff[k]["mean"] < -.10]
    code, message = OUTCOMES[manipulation, any(downstream.values())]
    if len(seeds) == 2:
        message = "Provisional (two pairs). " + message
    if not topology:
        message += " Broader topology criterion unmet."
    if flags or not ref["config"]["groups"]:
        message += " Unqualified morphology preservation is unsupported."
    frozen = runs.get(("frozen", None))
    accounting = {arm: [runs[arm, seed]["training"] for seed in seeds] for arm in ("armA", "armB")}
    mismatches = [seed for seed in seeds if any(
        runs["armA", seed]["training"][key] != runs["armB", seed]["training"][key]
        for key in ("updates_attempted", "updates_successful"))]
    runtime = {arm: sum(row["sec"] for row in rows) for arm, rows in accounting.items()}
    if mismatches:
        message += " Review unequal optimizer updates before interpretation."
    result = dict(config=ref["config"], paired_seeds=seeds, update_mismatches=mismatches,
                  paired_training_seconds=runtime, failed_runs=sorted(failed),
                  provisional=len(seeds) == 2, B_minus_A=diff,
                  A_minus_frozen=compare([(a, frozen) for a, _ in pairs]) if frozen else "unresolved",
                  adjacency=edges, morphology_guard=guard, manipulation=manipulation,
                  downstream=downstream, downstream_pass=any(downstream.values()),
                  secondary=secondary, secondary_pass=topology,
                  morphology_flags=flags if ref["config"]["groups"] else "unresolved",
                  outcome=code, interpretation=message, runs=records)
    check_finite(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--failed", action="append", default=[], metavar="armB:2")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    missing = [(item.split(":")[0], int(item.split(":")[1])) for item in args.failed]
    report = aggregate([read_json(f) for f in args.files], missing)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
