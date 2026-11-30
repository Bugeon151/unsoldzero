import polars as pl
import pytest

from uz import data


def test_normalize_types_and_order(raw):
    df = data.normalize(raw.sample(fraction=1.0, shuffle=True, seed=1))
    assert df.schema["dt"] == pl.Date and df.schema["sale_amount"] == pl.Float32
    assert df.schema["hours_sale"] == pl.Array(pl.Float32, 24)
    assert df.schema["hours_stock_status"] == pl.Array(pl.Int8, 24)
    assert df.height == raw.height and "true_demand" not in df.columns
    assert df.equals(df.sort([*data.KEYS, "dt"]))
    assert df.select(data.KEYS).equals(raw.select(pl.col(data.KEYS).cast(pl.Int32)))


def test_missing_column_rejected(raw):
    with pytest.raises(ValueError, match="missing columns"):
        data.normalize(raw.drop("discount"))


def test_gap_rejected(raw):
    holed = raw.filter(~((pl.col("product_id") == 3) & (pl.col("dt") == "2024-04-10")))
    with pytest.raises(ValueError, match="missing or duplicate"):
        data.normalize(holed)


def test_duplicate_day_rejected(raw):
    with pytest.raises(ValueError, match="missing or duplicate"):
        data.normalize(pl.concat([raw, raw.head(1)]))


def test_hash_checked_only_for_official_names(raw, path, tmp_path):
    fake = tmp_path / "train.parquet"
    raw.write_parquet(fake)
    with pytest.raises(ValueError, match="sha256"):
        data.load(fake)
    assert data.load(fake, check_hash=False).height == raw.height
    daily, hourly = data.load(path), data.load(path, hourly=True)
    assert daily.columns == data.DAILY and hourly.columns == [*data.DAILY, *data.HOURLY]


def test_splits_concatenate_into_one_gap_free_frame(raw, tmp_path):
    cut = "2024-05-20"
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    raw.filter(pl.col("dt") <= cut).write_parquet(a)
    raw.filter(pl.col("dt") > cut).write_parquet(b)
    assert data.load(a, b).height == raw.height
