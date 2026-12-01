"""Collect the headline numbers the web app shows from the result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = {"official": "eval_official", "holdout": "holdout14_full", "new_store": "new_store"}
BLIND = "ablation_blind"  # the official run again, with stock status taken from the model
PILOT = "pilot"  # simulated power of a field pilot, from uz.pilot
FILLS = (0.9, 0.95)


def _row(compare: dict, name: str, fill: float) -> dict:
    return next(r for r in compare[name] if r["fill"] == fill)


def _strongest(compare: dict, fill: float) -> str:
    """The baseline that leaves least unsold at this fill, among those that reach it."""
    reach = [k for k in compare if _row(compare, k, fill)["baseline_unsold"] is not None]
    return min(reach, key=lambda k: _row(compare, k, fill)["baseline_unsold"])


def one(res: dict) -> dict:
    all_ = res["groups"]["all"]["compare"]
    gate = res["gate"]["targets"]
    strong = [gate[str(f)]["any_baseline"] for f in FILLS]
    # days with no stockout: demand is fully recorded there, nothing is estimated
    seen = res["groups"]["no_stockout"]
    seen_best = [_strongest(seen["compare"], f) for f in FILLS]
    d = res["data"]
    return {
        "first_day": d["held_out_first_day"],
        "last_day": d["held_out_last_day"],
        "rows": d["scored_rows"],
        "stores": d.get("scored_stores"),
        "strongest": [s["strongest"] for s in strong],
        "vs_strongest": [s["reduction"] for s in strong],
        "vs_strongest_ci": [
            _row(all_, s["strongest"], f)["ci95"] for s, f in zip(strong, FILLS, strict=True)
        ],
        "vs_rule": [_row(all_, "ma7", f)["reduction"] for f in FILLS],
        "observed": {
            "rows": seen["rows"],
            "demand_share": seen["demand_share"],
            "strongest": seen_best,
            "vs_strongest": [
                _row(seen["compare"], k, f)["reduction"]
                for k, f in zip(seen_best, FILLS, strict=True)
            ],
        },
        "shelf": {
            life: [rows[str(f)]["reduction_vs_strongest"] for f in FILLS]
            for life, rows in res["shelf_life"]["by_days"].items()
        },
        "recorded_bias": d["censor_check"]["recorded_bias"],
        "recovered_bias": d["censor_check"]["recovered_bias"],
        "stockout_day_share": d["stockout_day_share"],
        "unrecoverable_day_share": d["unrecoverable_day_share"],
    }


def ablation(full: dict, blind: dict) -> dict:
    """How much less the full model leaves unsold than its stockout-blind twin at equal
    fill. Both runs must have scored the same days."""
    same = ("scored_rows", "held_out_first_day", "held_out_last_day", "fit_series")
    if any(full["data"][k] != blind["data"][k] for k in same) or not blind["config"].get(
        "stockout_blind"
    ):
        raise ValueError("the ablation was not run on the same days as the official result")

    def unsold(res: dict, fill: float) -> float | None:
        return _row(res["groups"]["all"]["compare"], "ma7", fill)["model_unsold"]

    pairs = [(unsold(full, f), unsold(blind, f)) for f in FILLS]
    return {
        "vs_blind": [None if b is None else 1 - a / b for a, b in pairs],
        "blind_top_fill": max(blind["frontiers"]["unsoldzero"]["fill"]),
    }


def build(results: str) -> dict:
    def read(name: str) -> dict:
        return json.loads((Path(results) / f"{name}.json").read_text())

    out = {"fills": list(FILLS)}
    for key, name in RUNS.items():
        out[key] = one(read(name))
    out["ablation"] = ablation(read(RUNS["official"]), read(BLIND))
    if (Path(results) / f"{PILOT}.json").exists():
        out["pilot"] = pilot(read(PILOT))
    return out


def pilot(sim: dict) -> dict:
    """Stores needed for 80% power against each comparator, with the effect a pilot of that
    size would typically measure."""
    out = {"fill": sim["matched"]["fill"]}
    for c, v in sim["by_comparator"].items():
        n = v["stores_for_80_power"]
        row = next((r for r in v["rows"] if r["stores"] == n), None)
        out[c] = {
            "stores": n,
            "power": row["power"] if row else None,
            "median_reduction": row["median_reduction"] if row else None,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/data/results.json")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(build(a.results), indent=1))


if __name__ == "__main__":
    main()
