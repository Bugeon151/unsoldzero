import numpy as np
import polars as pl
import pytest

from uz import data
from uz.gate import censor_check
from uz.recovery import WINDOW, profiles, recover


@pytest.fixture(scope="module")
def parts(raw):
    df = data.normalize(raw)
    hs, out = df["hours_sale"].to_numpy(), df["hours_stock_status"].to_numpy()
    sid = df.select(pl.struct(data.KEYS).rle_id())[:, 0].to_numpy().astype(np.int64)
    pid = df["product_id"].to_numpy().astype(np.int64)
    use = np.ones(df.height, dtype=bool)
    prof = profiles(hs, out, use, sid, pid, int(sid.max()) + 1, int(pid.max()) + 1)
    return hs, out, sid, prof, raw["true_demand"].to_numpy()


def test_profiles_are_distributions(parts):
    *_, prof, _ = parts
    assert prof.shape[1] == 16 and np.all(prof >= 0)
    np.testing.assert_allclose(prof.sum(1), 1.0)


def test_recovery_removes_censoring_bias(parts):
    hs, out, sid, prof, truth = parts
    rec, share = recover(hs, out, prof[sid])
    sold = hs.sum(1, dtype=np.float64)
    clear = ~out[:, WINDOW].any(1)
    np.testing.assert_allclose(rec[clear], sold[clear])
    ok = np.isfinite(rec)
    assert ok.mean() > 0.9 and np.all(rec[ok] >= sold[ok] - 1e-9)
    hit = ok & ~clear
    assert sold[hit].sum() / truth[hit].sum() < 0.8  # recorded sales miss a lot
    assert abs(rec[hit].sum() / truth[hit].sum() - 1) < 0.03
    assert np.abs(rec[hit] - truth[hit]).sum() / truth[hit].sum() < 0.15
    assert np.all(share[clear] > 0.999)


def test_day_without_enough_in_stock_hours_is_not_recovered(parts):
    hs, out, sid, prof, _ = parts
    o = np.zeros((1, 24), dtype=np.int8)
    o[0, 7:] = 1  # in stock for a single window hour
    rec, share = recover(hs[:1], o, np.full((1, 16), 1 / 16))
    assert share[0] == pytest.approx(1 / 16) and np.isnan(rec[0])


def test_censor_check_on_synthetic(parts):
    hs, out, sid, prof, _ = parts
    stockout = out[:, WINDOW].any(1)
    res = censor_check(hs, out, prof[sid], np.flatnonzero(~stockout), np.flatnonzero(stockout), 0)
    assert res["recorded_bias"] < -0.15
    assert abs(res["recovered_bias"]) < 0.03
    assert res["recoverable_share"] > 0.9
