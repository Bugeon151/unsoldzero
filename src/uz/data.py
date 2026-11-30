"""FreshRetailNet-50K loading: typed, sorted and gap-checked, with optional hourly arrays."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

KEYS = ["store_id", "product_id"]
IDS = [
    "city_id",
    "store_id",
    "management_group_id",
    "first_category_id",
    "second_category_id",
    "third_category_id",
    "product_id",
]
MEASURES = ["sale_amount", "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag"]
DAILY = [*IDS, "dt", *MEASURES]
HOURLY = ["hours_sale", "hours_stock_status"]  # 24 values each; status 1 = out of stock

# Published on the dataset's Hugging Face file pages (Dingdong-Inc/FreshRetailNet-50K, v1.0).
SHA256 = {
    "train.parquet": "6706832db892bbae4969c19d87e07975d2543d2ba7d7d4756360654785de5a3d",
    "eval.parquet": "1b118840664280c6b88bffc84c80ee1f54c05d911e354b7599e5da10995e960e",
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: str | Path) -> None:
    """Raise if a file named like an official split does not match the published hash."""
    want = SHA256.get(Path(path).name)
    if want and (got := sha256(path)) != want:
        raise ValueError(f"{path}: sha256 {got} != published {want}")


def normalize(df: pl.DataFrame) -> pl.DataFrame:
    """Cast to compact dtypes, sort by series and day, and require gap-free daily series.
    Hourly columns, when present, become fixed-width arrays."""
    missing = [c for c in DAILY if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    dt = pl.col("dt")
    hourly = [c for c in HOURLY if c in df.columns]
    df = df.select(*DAILY, *hourly).with_columns(
        dt.str.to_date() if df.schema["dt"] == pl.String else dt.cast(pl.Date),
        pl.col(IDS).cast(pl.Int32),
        pl.col("sale_amount", "discount").cast(pl.Float32),
        pl.col("stock_hour6_22_cnt", "holiday_flag", "activity_flag").cast(pl.Int16),
    )
    if hourly:
        df = df.with_columns(
            pl.col("hours_sale").cast(pl.List(pl.Float32)).list.to_array(24),
            pl.col("hours_stock_status").cast(pl.List(pl.Int8)).list.to_array(24),
        )
    span = df.group_by(KEYS).agg(
        n=pl.len(), days=(dt.max() - dt.min()).dt.total_days() + 1, uniq=dt.n_unique()
    )
    bad = span.filter((pl.col("n") != pl.col("days")) | (pl.col("n") != pl.col("uniq"))).height
    if bad:
        raise ValueError(f"{bad} series have missing or duplicate days")
    return df.sort([*KEYS, "dt"])


def load(*paths: str | Path, hourly: bool = False, check_hash: bool = True) -> pl.DataFrame:
    """Read one or more splits (e.g. train then eval) into one gap-checked frame."""
    cols = [*DAILY, *HOURLY] if hourly else DAILY
    frames = []
    for p in paths:
        if check_hash:
            verify(p)
        frames.append(pl.read_parquet(p, columns=cols))
    return normalize(pl.concat(frames, how="vertical_relaxed"))
