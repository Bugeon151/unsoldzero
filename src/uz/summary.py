"""Collect the headline numbers the web app shows from the result files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = {"official": "eval_official", "holdout": "holdout14_full", "new_store": "new_store"}
FILLS = (0.9, 0.95)


def one(res: dict) -> dict:
    all_ = res["groups"]["all"]["compare"]
    gate = res["gate"]["targets"]
    strong = [gate[str(f)]["any_baseline"] for f in FILLS]

    def row(name: str, fill: float) -> dict:
        return next(r for r in all_[name] if r["fill"] == fill)

    d = res["data"]
    return {
        "first_day": d["held_out_first_day"],
        "last_day": d["held_out_last_day"],
        "rows": d["scored_rows"],
        "stores": d.get("scored_stores"),
        "strongest": [s["strongest"] for s in strong],
        "vs_strongest": [s["reduction"] for s in strong],
        "vs_strongest_ci": [
            row(s["strongest"], f)["ci95"] for s, f in zip(strong, FILLS, strict=True)
        ],
        "vs_rule": [row("ma7", f)["reduction"] for f in FILLS],
        "shelf": {
            life: [rows[str(f)]["reduction_vs_strongest"] for f in FILLS]
            for life, rows in res["shelf_life"]["by_days"].items()
        },
        "recorded_bias": d["censor_check"]["recorded_bias"],
        "recovered_bias": d["censor_check"]["recovered_bias"],
        "stockout_day_share": d["stockout_day_share"],
        "unrecoverable_day_share": d["unrecoverable_day_share"],
    }


def build(results: str) -> dict:
    out = {"fills": list(FILLS)}
    for key, name in RUNS.items():
        out[key] = one(json.loads((Path(results) / f"{name}.json").read_text()))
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
