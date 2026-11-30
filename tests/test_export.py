import json

import numpy as np
import polars as pl
import pytest

from uz import export
from uz.features import PORTABLE


@pytest.fixture(scope="module")
def out(path, tmp_path_factory):
    d = tmp_path_factory.mktemp("web")
    return d, export.run([path], str(d), rounds=40, threads=2, stores=1)


def test_flattened_trees_match_lightgbm(out):
    """`export.run` asserts this on real rows; here on arbitrary inputs too."""
    d, _ = out
    model = json.loads((d / "model.json").read_text())
    assert model["features"] == PORTABLE and len(model["models"]) == len(export.QUANTILES)
    x = np.random.default_rng(0).normal(1.0, 1.0, (50, len(PORTABLE)))
    lo = export.score(model["models"][0]["trees"], x)
    hi = export.score(model["models"][-1]["trees"], x)
    assert np.all(np.isfinite(lo)) and hi.mean() > lo.mean()


def test_levels_rise_and_profile_is_distribution(out):
    d, summary = out
    model = json.loads((d / "model.json").read_text())
    fills = [lv["fill"] for lv in model["levels"]]
    assert fills == sorted(fills) and summary["levels"] == model["levels"]
    assert len(model["profile"]) == 16 and sum(model["profile"]) == pytest.approx(1.0)
    assert model["window"] == [6, 22] and model["eps"] > 0


def test_demo_store_is_unseen_and_complete(out, raw):
    d, summary = out
    demo = json.loads((d / "demo.json").read_text())
    store = demo["stores"][0]
    assert (
        store["store"] in summary["demo_stores"] and summary["unseen_stores"] == 1
    )  # 20% of 8 stores
    assert len(store["series"]) == 40 and len(store["dates"]) == 70
    one = store["series"][0]
    truth = raw.filter(
        (pl.col("store_id") == store["store"]) & (pl.col("product_id") == one["product"])
    )
    np.testing.assert_allclose(one["sold"], truth["sale_amount"].to_numpy(), atol=1e-4)
    assert len(one["demand"]) == 70 and len(one["oos"]) == 70
    assert store["replay"]
    for r in store["replay"]:
        assert len(r["sales"]) == 24 and len(r["out"]) == 24 and sum(r["out"][6:22]) >= 4
        assert 1.25 <= r["demand"] / sum(r["sales"]) <= 2.5
        assert r["demand"] >= sum(r["sales"]) - 1e-3


def test_summary_reads_the_committed_results():
    from pathlib import Path

    from uz import summary

    s = summary.build(str(Path(__file__).resolve().parents[1] / "results"))
    assert s["official"]["rows"] == 331843 and s["new_store"]["stores"] == 179
    for key in ("official", "holdout", "new_store"):
        for red, (lo, hi) in zip(s[key]["vs_strongest"], s[key]["vs_strongest_ci"], strict=True):
            assert lo <= red <= hi and 0.15 < red < 0.6
        assert set(s[key]["shelf"]) == {"1", "2", "3"}


def test_demo_only_leaves_the_model_alone(out, path):
    d, _ = out
    before = (d / "model.json").read_bytes()
    summary = export.run([path], str(d), stores=1, demo_only=True)
    assert (d / "model.json").read_bytes() == before and "levels" not in summary
    assert json.loads((d / "demo.json").read_text())["fit_last_day"] == "2024-05-29"
