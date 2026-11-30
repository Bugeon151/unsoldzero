import json

import numpy as np
import pytest

from uz import gate
from uz.model import QUANTILES


@pytest.fixture(scope="module")
def res(raw, tmp_path_factory):
    path = tmp_path_factory.mktemp("d") / "synth.parquet"
    raw.write_parquet(path)
    return gate.clean(
        gate.run(str(path), fit_series=250, test_days=14, rounds=80, boot=50, threads=2)
    )


def test_result_is_strict_json(res):
    json.loads(json.dumps(res, allow_nan=False))


def test_data_accounting(res):
    d = res["data"]
    assert d["series"] == 300 and d["fit_series"] == 250
    assert d["held_out_rows"] == 300 * 14
    assert 0 < d["scored_rows"] < d["held_out_rows"]
    assert d["scored_share_of_rows"] == pytest.approx(d["scored_rows"] / d["held_out_rows"])


def test_model_frontier_rises_with_quantile(res):
    f = res["frontiers"]["unsoldzero"]
    assert f["params"] == list(QUANTILES)
    assert np.all(np.diff(f["fill"]) > 0) and np.all(np.diff(f["unsold"]) > 0)


def test_model_beats_promo_blind_rules_on_synthetic(res):
    """The generator has a promo lift the rules cannot see, so the model must win."""
    for name in ("last_week", "ma7", "dow4"):
        row = next(r for r in res["compare"][name] if r["fill"] == 0.9)
        assert row["reduction"] > 0.1, name
    assert res["wape"]["unsoldzero_q50"] < min(res["wape"][b] for b in ("last_week", "ma7", "dow4"))


def test_gate_verdict_consistent(res):
    g = res["gate"]
    assert g["passed"] == (g["min_reduction"] >= g["threshold"])
    assert "PASS" in gate.report(res) or "FAIL" in gate.report(res)
