import numpy as np
import pytest

from uz import backtest as bt
from uz.features import RULE_COLUMNS
from uz.policies import BASELINES, MULT, PRACTICE, RECORDED, SAFETY


@pytest.fixture
def case():
    rng = np.random.default_rng(0)
    n, s = 4000, 40
    d = rng.gamma(4.0, 2.0, n)
    series = rng.integers(0, s, n)
    noisy = d * rng.lognormal(0, 0.4, n)  # weak forecast
    sharp = d * rng.lognormal(0, 0.1, n)  # strong forecast
    grid = np.round(np.arange(0.5, 2.01, 0.05), 2)
    weak = bt.sweep("weak", grid, (k * noisy for k in grid), d, series, s)
    strong = bt.sweep("strong", grid, (k * sharp for k in grid), d, series, s)
    return d, series, s, weak, strong


def test_units_balance():
    d = np.array([5.0, 2.0, 0.0, 7.0])
    q = np.array([3.0, 4.0, 1.0, 7.0])
    s = bt.sweep("x", [1.0], [q], d, np.zeros(4, dtype=int), 1)
    unsold, lost = s.unsold[0, 0], s.lost[0, 0]
    assert unsold == 3.0 and lost == 2.0  # (2 + 1) unsold, 2 lost
    assert q.sum() - unsold == d.sum() - lost  # units sold agree from both sides


def test_negative_orders_clipped():
    d = np.array([1.0, 1.0])
    s = bt.sweep("x", [1.0], [np.array([-5.0, 1.0])], d, np.array([0, 1]), 2)
    assert s.unsold.sum() == 0.0 and s.lost.sum() == 1.0


def test_oracle_has_no_unsold_and_full_fill(case):
    d, series, s, *_ = case
    fill, unsold = bt.sweep("oracle", [1.0], [d], d, series, s).curve()
    assert fill[0] == 1.0 and unsold[0] == 0.0


def test_frontier_monotone_in_multiplier(case):
    *_, weak, _ = case
    fill, unsold = weak.curve()
    assert np.all(np.diff(fill) >= 0) and np.all(np.diff(unsold) >= 0)


def test_unsold_at_interpolates_and_refuses_extrapolation():
    fill, unsold = np.array([0.8, 0.9, 1.0]), np.array([0.1, 0.2, 0.5])
    assert bt.unsold_at(fill, unsold, 0.85) == pytest.approx(0.15)
    assert bt.unsold_at(fill[::-1], unsold[::-1], 0.95) == pytest.approx(0.35)
    assert np.isnan(bt.unsold_at(fill, unsold, 0.7))


def test_better_forecast_reduces_unsold_with_interval(case):
    *_, weak, strong = case
    red = bt.reduction(strong, weak, 0.9)
    lo, hi = bt.bootstrap(strong, {"weak": weak}, [0.9], n=200)["weak"][0.9]
    assert 0.3 < red < 1.0
    assert lo <= red <= hi and lo > 0
    assert bt.reduction(weak, weak, 0.9) == pytest.approx(0.0)


def test_weights_equal_resampling(case):
    """Weighting series by resample counts must equal recomputing on the resampled rows."""
    d, series, s, weak, _ = case
    idx = np.random.default_rng(1).integers(0, s, s)
    w = np.bincount(idx, minlength=s).astype(float)
    fill, unsold = weak.curve(w)
    tot = weak.demand[idx].sum()
    np.testing.assert_allclose(fill, 1 - weak.lost[idx].sum(0) / tot)
    np.testing.assert_allclose(unsold, weak.unsold[idx].sum(0) / tot)


def test_unreachable_target_gives_nan_interval(case):
    *_, weak, strong = case
    lo, hi = bt.bootstrap(strong, {"weak": weak}, [0.2], n=20)["weak"][0.2]
    assert np.isnan(lo) and np.isnan(hi)


def test_baseline_rules():
    f = {c: np.array([2.0, 4.0]) * (1 + i) for i, c in enumerate(RULE_COLUMNS)}
    assert set(PRACTICE) < set(RECORDED) and len(BASELINES) == 2 * len(RECORDED)
    for name, (grid, rule) in BASELINES.items():
        assert np.all(np.diff(grid) > 0), name
        assert rule(f, float(grid[0])).shape == (2,)
    np.testing.assert_array_equal(BASELINES["last_week"][1](f, 1.0), f["r_lag7"])
    np.testing.assert_array_equal(BASELINES["last_week_recovered"][1](f, 1.0), f["lag7"])
    np.testing.assert_array_equal(BASELINES["ma7_safety"][1](f, 0.0), f["r_mean7"])
    np.testing.assert_array_equal(BASELINES["promo"][1](f, 2.0), 2.0 * f["r_promo_base"])
    np.testing.assert_array_equal(
        BASELINES["promo_safety_recovered"][1](f, 1.0), f["promo_base"] + f["std14"]
    )
    np.testing.assert_array_equal(
        BASELINES["ma7_safety_recovered"][1](f, 2.0), f["mean7"] + 2.0 * f["std14"]
    )
    assert 1.0 in MULT and 0.0 in SAFETY


def test_shelf_life_one_day_equals_single_period(case):
    d, *_ = case
    dm = d[:3990].reshape(-1, 14)
    grid = np.array([0.8, 1.0, 1.3])
    plan = dm * np.random.default_rng(3).lognormal(0, 0.3, dm.shape)
    multi = bt.shelf_sweep("x", grid, (k * plan for k in grid), dm, 1)
    rows = np.repeat(np.arange(dm.shape[0]), 14)
    single = bt.sweep("x", grid, ((k * plan).ravel() for k in grid), dm.ravel(), rows, dm.shape[0])
    np.testing.assert_allclose(multi.unsold, single.unsold)
    np.testing.assert_allclose(multi.lost, single.lost)


def test_shelf_life_fifo_by_hand():
    # one series, order-up-to 10 every day, two-day shelf life
    demand = np.array([[4.0, 3.0, 12.0, 0.0]])
    s = bt.shelf_sweep("x", [1.0], [np.full((1, 4), 10.0)], demand, 2)
    # d1: buy 10, sell 4, carry 6. d2: buy 4, sell 3 (old first), discard 3 old, carry 4.
    # d3: buy 6, sell 10, lose 2. d4: buy 10, sell 0, 10 left at the end.
    assert s.unsold[0, 0] == pytest.approx(3.0 + 10.0)
    assert s.lost[0, 0] == pytest.approx(2.0)
    assert s.demand[0] == pytest.approx(19.0)


def test_longer_shelf_life_never_wastes_more(case):
    d, *_ = case
    dm = d[:3990].reshape(-1, 14)
    plan = [1.2 * dm.mean(1, keepdims=True) * np.ones_like(dm)]
    waste = [bt.shelf_sweep("x", [1.0], plan, dm, life).unsold.sum() for life in (1, 2, 3)]
    lost = [bt.shelf_sweep("x", [1.0], plan, dm, life).lost.sum() for life in (1, 2, 3)]
    assert waste[0] >= waste[1] >= waste[2]
    assert lost[0] == pytest.approx(lost[1]) == pytest.approx(lost[2])  # same on-hand each day
