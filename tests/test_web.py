"""The browser code must reproduce the Python features, orders and backtest."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from uz import export
from uz.data import IDS
from uz.features import PORTABLE, build

WEB = Path(__file__).resolve().parents[1] / "docs"


def frame_of(store: dict) -> pl.DataFrame:
    """Daily frame, as the pipeline would build it, from an exported demo store."""
    parts = []
    for s in store["series"]:
        n = len(store["dates"])
        parts.append(pl.DataFrame({
            **{c: [0] * n for c in IDS},
            "product_id": [s["product"]] * n,
            "dt": store["dates"],
            "sale_amount": s["sold"],
            "demand": pl.Series(s["demand"], dtype=pl.Float64),
            "stock_hour6_22_cnt": s["oos"],
            "discount": s["discount"],
            "holiday_flag": s["holiday"],
            "activity_flag": s["activity"],
        }))  # fmt: skip
    return pl.concat(parts).with_columns(
        pl.col("dt").str.to_date(), pl.col("sale_amount").cast(pl.Float32)
    )


def expected(model: dict, store: dict, level: int, start: int, stop: int) -> dict:
    """Python-side values for the Node check: features, orders and backtest totals."""
    trees = model["models"][level]["trees"]
    f = build(frame_of(store), model["eps"]).filter(pl.col("demand").is_not_null())
    x = f.select(PORTABLE).to_numpy()
    q = np.maximum(export.score(trees, x), 0.0) * f["scale"].to_numpy()
    f = f.with_columns(q=pl.Series(q), t=pl.col("day") - 1)
    order = {s["product"]: i for i, s in enumerate(store["series"])}
    rows = [
        {"series": order[r["product_id"]], "t": r["t"], "scale": r["scale"],
         "x": [float(v) for v in np.asarray(xr, dtype=np.float32)], "level": level, "order": r["q"],
         "promo": r["r_promo_base"]}
        for r, xr in zip(f.iter_rows(named=True), x, strict=True)
    ][::7]  # fmt: skip
    w = f.filter(pl.col("t").is_between(start, stop - 1))
    d, qq = w["demand"].to_numpy(), w["q"].to_numpy()
    back = {"level": level, "from": start, "to": stop, "demand": float(d.sum()),
            "fill": float(1 - np.maximum(d - qq, 0).sum() / d.sum()),
            "unsold": float(np.maximum(qq - d, 0).sum())}  # fmt: skip
    return {"rows": rows, "backtest": back}


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_code_matches_python(path, tmp_path):
    export.run([path], str(tmp_path), rounds=40, threads=2, stores=1)
    model = json.loads((tmp_path / "model.json").read_text())
    store = json.loads((tmp_path / "demo.json").read_text())["stores"][0]
    fixture = tmp_path / "fixture.json"
    fixture.write_text(json.dumps(
        {"model": model, "store": store, "expect": expected(model, store, 3, 40, 70)}
    ))  # fmt: skip
    run = subprocess.run(["node", str(WEB / "test" / "check.mjs"), str(fixture)],
                         capture_output=True, text=True, timeout=120)  # fmt: skip
    assert run.returncode == 0, run.stderr
    out = json.loads(run.stdout)
    assert out["rows"] > 100 and out["orderMatch"] >= 0.99 and out["worstFeature"] < 1e-5
