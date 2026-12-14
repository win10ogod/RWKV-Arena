"""Compare two evaluate.py reports with the seed as the resampling unit."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from evaluate import paired, summary

DRAWS = 20_000
BOOTSTRAP_SEED = 20261214
METRICS = ("match_points_delta", "hp_delta_change")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x):
    return type(x) is int


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def check_digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "invalid SHA256")


def check_fields(actual, expected, context):
    for key, value in expected.items():
        got = actual[key]
        if type(value) is float:
            ok = number(got) and math.isclose(got, value, rel_tol=0, abs_tol=1e-10)
        else:
            ok = type(got) is type(value) and got == value
        require(ok, f"{context} inconsistent field {key}")


def validate_side(report, seat):
    # Reject non-finite values anywhere, even in unused summary fields.
    json.dumps(report, allow_nan=False)
    require(report["complete"] is True and report["seat"] == seat and integer(report["seat"]),
            f"expected a complete P{seat} report")
    match = dict(report["match"])
    require(match.pop("opponent") == ("cpu" if seat == 1 else "cpu-p1"), "incorrect CPU side")
    for name in ("p1", "p2", "stage"):
        require(isinstance(match[name], str) and match[name], "missing match asset")
    for name in ("repeat", "seconds", "width", "level"):
        require(integer(match[name]) and match[name] > 0, f"invalid match {name}")
    require(match["level"] <= 8 and match["width"] >= 160 and match["width"] % 16 == 0, "invalid match")
    require(report["sampler"] in ("greedy", "cpu-generator-per-seed"), "invalid sampler")
    require(report["device"] in ("cpu", "cuda"), "invalid inference device")
    require(integer(report["parallel"]) and report["parallel"] > 0, "invalid parallel count")
    require(number(report["timeout"]) and report["timeout"] > 0, "invalid timeout")
    require(bool(report["hashes"]), "missing environment hashes")
    for digest in report["hashes"].values():
        check_digest(digest)
    seeds = report["seeds"]
    require(len(seeds) >= 2 and all(integer(s) and 0 < s < 2147483647 for s in seeds)
            and len(set(seeds)) == len(seeds), "need at least two distinct valid seeds")
    require(len(report["models"]) == 2, "expected baseline and one candidate")
    models = []
    for index, model in enumerate(report["models"]):
        check_digest(model["sha256"])
        require(integer(model["iteration"]) and model["iteration"] >= 0, "invalid model iteration")
        rows = model["games"]
        require(len(rows) == len(seeds), "missing or extra games")
        by_seed = {r["seed"]: r for r in rows}
        require(by_seed.keys() == set(seeds), "missing or repeated seed")
        for i, seed in enumerate(seeds):
            r = by_seed[seed]
            label = f"P{seat} model {index} seed {seed}"
            require("error" not in r, f"{label} failed")
            check_digest(r["first_rgb"])
            require(integer(r["winner"]) and r["winner"] in (0, 1, 2), f"{label} invalid winner")
            require(integer(r["decisions"]) and r["decisions"] > 0 and integer(r["frames"])
                    and r["frames"] >= 0, f"{label} invalid duration")
            for key in ("start", "end"):
                require(len(r[key]) == 2 and all(number(x) and 0 <= x <= 1 for x in r[key]),
                        f"{label} invalid health")
            outcome = 0 if r["winner"] == 0 else (1 if r["winner"] == seat else -1)
            own, other = seat - 1, 2 - seat
            hp = (r["end"][own] - r["start"][own]) - (r["end"][other] - r["start"][other])
            check_fields(r, dict(seed=seed, seat=seat, worker=i % report["parallel"],
                                 outcome=outcome, hp_delta=float(hp), score=float(outcome + hp)), label)
        check_fields(model["summary"], summary(rows), f"P{seat} model {index}")
        models.append(by_seed)
    for seed in seeds:
        a, b = (model[seed] for model in models)
        require(a["first_rgb"] == b["first_rgb"] and a["start"] == b["start"],
                f"P{seat} seed {seed} initial observations differ")
    require(len(report["paired"]) == 1, "expected one paired summary")
    stats = paired(*(m["games"] for m in report["models"]))
    check_fields(report["paired"][0], dict(candidate=1, **stats), f"P{seat} paired")
    return match, models


def bootstrap(values):
    """Rows contain both seats averaged within each seed, columns are endpoint deltas."""
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(values)
    samples = np.empty((DRAWS, len(METRICS)))
    for start in range(0, DRAWS, 256):
        batch = samples[start:start + 256]
        idx = rng.integers(0, n, size=(len(batch), n))
        batch[:] = values[idx].mean(axis=1)
    bounds = np.quantile(samples, [.025, .975], axis=0, method="linear")
    return {key: dict(estimate=float(values[:, i].mean()), ci95=bounds[:, i].tolist())
            for i, key in enumerate(METRICS)}


def compare(p1, p2):
    conditions, first = validate_side(p1, 1)
    second_conditions, second = validate_side(p2, 2)
    require(conditions == second_conditions, "different match settings")
    for key in ("seeds", "parallel", "device", "timeout", "sampler", "platform", "torch", "hashes"):
        require(p1[key] == p2[key], f"reports differ in {key}")
    seeds = p1["seeds"]
    combined = {}
    for i, name in enumerate(("baseline", "candidate")):
        a, b = p1["models"][i], p2["models"][i]
        require((a["sha256"], a["iteration"]) == (b["sha256"], b["iteration"]),
                f"mismatched {name} weights")
        combined[name] = dict(sha256=a["sha256"], iteration=a["iteration"],
                              overall=summary(a["games"] + b["games"]),
                              p1=a["summary"], p2=b["summary"])
    per_seed = []
    for seed in seeds:
        changes = []
        for baseline, candidate in (first, second):
            a, b = baseline[seed], candidate[seed]
            # Win, draw, loss map to 1, 0.5, 0. Pair within seat before averaging.
            changes.append(((b["outcome"] - a["outcome"]) / 2, b["hp_delta"] - a["hp_delta"]))
        per_seed.append(dict(seed=seed, **dict(zip(METRICS, np.mean(changes, axis=0).tolist()))))
    values = np.array([[r[key] for key in METRICS] for r in per_seed])
    return dict(**combined, primary=METRICS[0], paired=bootstrap(values), per_seed=per_seed,
                bootstrap=dict(unit="seed", pairs=len(seeds), method="percentile", confidence=.95,
                               draws=DRAWS, rng_seed=BOOTSTRAP_SEED, numpy=np.__version__),
                match=conditions, sampler=p1["sampler"], device=p1["device"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("p1", "p2", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        data = [path.read_bytes() for path in (args.p1, args.p2)]
        result = compare(*(json.loads(raw) for raw in data))
        result["sources"] = [dict(seat=i, sha256=sha256(raw).hexdigest(), path=str(path))
                             for i, (raw, path) in enumerate(zip(data, (args.p1, args.p2)), 1)]
        text = json.dumps(result, allow_nan=False, indent=2, ensure_ascii=False)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as out:
            print(text, file=out)
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(result["paired"]))


if __name__ == "__main__":
    main()
