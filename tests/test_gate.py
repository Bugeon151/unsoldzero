import json

import numpy as np
import pytest

from uz import backtest as bt
from uz import gate
from uz.features import STOCK_FEATURES
from uz.model import QUANTILES
from uz.policies import BASELINES, PRACTICE, RECORDED


@pytest.fixture(scope="module")
def res(path, tmp_path_factory):
    series = tmp_path_factory.mktemp("pilot") / "series.parquet"
    out = gate.run(
        path, fit_series=250, test_days=14, rounds=80, boot=50, threads=2, series_out=str(series)
    )
    out["series_path"] = str(series)
    return gate.clean(out)


def test_result_is_strict_json(res):
    json.loads(json.dumps(res, allow_nan=False))


def test_data_accounting(res):
    d, g = res["data"], res["groups"]
    assert d["series"] == 320 and d["fit_series"] == 250 and d["fit_stores"] == 8
    assert d["held_out_rows"] == 320 * 14
    assert 0 < d["scored_rows"] <= d["held_out_rows"]
    assert g["all"]["rows"] == d["scored_rows"]
    assert sum(g[k]["rows"] for k in ("no_stockout", "out_1_3h", "out_4h_plus")) == d["scored_rows"]
    assert d["recovered_over_recorded"] > 1.05
    assert abs(d["censor_check"]["recovered_bias"]) < 0.05


def test_model_frontier_rises_with_quantile(res):
    f = res["frontiers"]["unsoldzero"]
    assert f["params"] == list(QUANTILES)
    assert np.all(np.diff(f["fill"]) > 0) and np.all(np.diff(f["unsold"]) > 0)


def test_model_beats_promo_blind_rules_on_synthetic(res):
    """The generator has a promo lift the rules cannot see, so the model must win."""
    compare = res["groups"]["all"]["compare"]
    assert set(compare) == set(BASELINES)
    for name in compare:
        row = next(r for r in compare[name] if r["fill"] == 0.9)
        # rules that see the promotion are a fair fight; the blind ones must lose clearly
        assert row["reduction"] > (-0.2 if name.startswith("promo") else 0.1), name
        assert row["ci95"][0] <= row["reduction"] <= row["ci95"][1]
    assert res["wape"]["unsoldzero_q50"] < min(res["wape"][b] for b in PRACTICE)


def test_gate_verdict_consistent(res):
    g = res["gate"]
    assert g["passed"] == (g["min_reduction"] >= g["threshold"])
    for row in g["targets"].values():
        assert row["any_baseline"]["reduction"] <= row["store_practice"]["reduction"] + 1e-12
    assert ("PASS" if g["passed"] else "FAIL") in gate.report(res)


def test_shelf_life_block(res):
    sh = res["shelf_life"]
    assert 0 < sh["series"] <= 320 and set(sh["by_days"]) == {"1", "2", "3"}
    one = sh["by_days"]["1"]["0.9"]["model_unsold"]
    assert (
        one
        >= sh["by_days"]["2"]["0.9"]["model_unsold"]
        >= sh["by_days"]["3"]["0.9"]["model_unsold"]
    )


def test_several_splits_match_one_file(raw, path, tmp_path):
    import polars as pl

    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    raw.filter(pl.col("dt") <= "2024-05-22").write_parquet(a)
    raw.filter(pl.col("dt") > "2024-05-22").write_parquet(b)
    kw = dict(fit_series=100, test_days=14, rounds=20, boot=5, threads=2)
    one, two = gate.run(path, **kw), gate.run([str(a), str(b)], **kw)
    assert one["groups"]["all"]["compare"] == two["groups"]["all"]["compare"]
    assert one["data"]["held_out_first_day"] == "2024-05-23"


def test_unseen_stores_with_portable_model(path):
    out = gate.run(path, fit_series=320, test_days=14, rounds=60, boot=5, threads=2,
                   holdout_stores=0.25, portable=True)  # fmt: skip
    d = out["data"]
    assert d["scored_stores"] == 2 and d["fit_stores"] == 6
    assert d["held_out_rows"] == 2 * 40 * 14 and d["fit_series"] == 6 * 40
    assert not set(out["config"]["features"]) & {"store_id", "product_id", "city_id"}
    row = next(r for r in out["groups"]["all"]["compare"]["ma7"] if r["fill"] == 0.9)
    assert row["reduction"] > 0.1


def test_stockout_blind_twin_scores_the_same_days_and_loses(path, res):
    out = gate.run(path, fit_series=250, test_days=14, rounds=80, boot=5, threads=2, blind=True)
    cfg = out["config"]
    assert cfg["stockout_blind"] and not set(cfg["features"]) & set(STOCK_FEATURES)
    assert cfg["quantiles"] == list(gate.BLIND_QUANTILES)
    assert "stockout_blind" not in res["config"]
    # same days and the same demand: rules on recorded sales score exactly as in the full run
    assert out["data"]["scored_rows"] == res["data"]["scored_rows"]
    assert set(out["groups"]["all"]["compare"]) == set(RECORDED)
    for a, b in zip(
        out["groups"]["all"]["compare"]["ma7"], res["groups"]["all"]["compare"]["ma7"], strict=True
    ):
        assert a["baseline_unsold"] == pytest.approx(b["baseline_unsold"], rel=1e-12)

    def unsold(r, fill):
        f = r["frontiers"]["unsoldzero"]
        return bt.unsold_at(np.array(f["fill"]), np.array(f["unsold"]), fill)

    # 40% of synthetic days lose their afternoon sales, which the blind twin cannot see
    assert unsold(res, 0.9) < unsold(out, 0.9)


def test_series_week_matches_every_policy_to_one_fill(res):
    import polars as pl

    from uz import pilot

    s = pl.read_parquet(res["series_path"])
    meta = res["series_week"]
    assert s.select(["store_id", "product_id"]).is_unique().all()
    assert s.height == len(set(zip(s["store_id"], s["product_id"], strict=True)))

    def fill_of(lost: str) -> float:
        return 1 - s[lost].sum() / s["demand"].sum()

    assert fill_of("uz_lost") == pytest.approx(meta["fill"], abs=1e-9)
    for c in pilot.COMPARATORS:
        assert fill_of(f"{c}_lost") == pytest.approx(meta["fill"], abs=1e-6), c
    # at equal fill the model leaves less unsold than the store rule on this synthetic data
    assert s["uz_unsold"].sum() < s["ma7_unsold"].sum()


def test_pilot_power_grows_with_stores_and_sees_the_effect(res):
    import polars as pl

    from uz import pilot

    s = pl.read_parquet(res["series_path"])
    sim = pilot.simulate(s, "ma7", stores=(2, 4, 8), reps=300, seed=1)
    power = [r["power"] for r in sim["rows"]]
    assert sim["pool_stores"] == 8 and [r["stores"] for r in sim["rows"]] == [2, 4, 8]
    assert power[-1] >= power[0] and power[-1] > 0.5
    assert all(r["median_reduction"] > 0 for r in sim["rows"])
    assert pilot.needed(sim["rows"], 0.0) == 2 and pilot.needed(sim["rows"], 1.01) is None


def test_match_refuses_an_unreachable_fill():
    import numpy as np

    from uz import pilot

    d = np.array([1.0, 2.0, 3.0])
    rule = lambda cols, k: k * cols["x"]  # noqa: E731
    with pytest.raises(ValueError):
        pilot.match(rule, {"x": d}, d, 0.999999, np.array([0.1, 0.5]))
    p, q = pilot.match(rule, {"x": d}, d, 0.9, np.array([0.1, 3.0]))
    assert pilot.fill(q, d) == pytest.approx(0.9, abs=1e-9) and 0.1 < p < 3.0
