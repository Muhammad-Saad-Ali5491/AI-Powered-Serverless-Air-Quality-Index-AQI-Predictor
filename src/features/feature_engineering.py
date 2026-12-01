"""
Turn raw weather + pollutant rows into the model-ready feature table.

Computes:
  * time-based features (hour, day, month, day_of_week, is_weekend, day_of_year)
  * AQI (via EPA breakpoints) from raw pollutant concentrations
  * lag features (1h, 24h, 72h)
  * rolling statistics (24h mean/std)
  * AQI change rate (1h, 24h)
"""
from __future__ import annotations
import pandas as pd
import numpy as np

from src.utils.aqi_calc import compute_aqi
from src import config


def add_time_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    df = df.copy()
    ts = pd.to_datetime(df[timestamp_col], utc=True, errors="coerce")
    df["hour"] = ts.dt.hour
    df["day"] = ts.dt.day
    df["month"] = ts.dt.month
    df["day_of_week"] = ts.dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([4, 5]).astype(int)  # Fri/Sat weekend in Pakistan
    df["day_of_year"] = ts.dt.dayofyear
    return df


def add_aqi_column(df: pd.DataFrame) -> pd.DataFrame:
    """Compute the AQI target column row-by-row from pollutant concentrations."""
    df = df.copy()

    def _row_aqi(row):
        concs = {p: row.get(p) for p in config.POLLUTANTS}
        return compute_aqi(concs)

    df["aqi"] = df.apply(_row_aqi, axis=1)
    return df


def _fill_short_gaps(series: pd.Series, max_gap: int = 3) -> pd.Series:
    missing = series.isna()
    run_ids = missing.ne(missing.shift(fill_value=False)).cumsum()
    run_lengths = missing.groupby(run_ids).transform("sum")
    fillable = missing & run_lengths.le(max_gap)
    interpolated = series.interpolate(method="time", limit_area="inside")
    return series.where(~fillable, interpolated)


def regularize_hourly_grid(
    df: pd.DataFrame,
    group_col: str = "city",
    time_col: str = "timestamp",
) -> pd.DataFrame:
    """Floor timestamps, deduplicate, and fill only bounded gaps up to 3 hours."""
    df = df.copy()
    df[time_col] = pd.to_datetime(df[time_col], utc=True, errors="coerce").dt.floor("h")
    df = df.dropna(subset=[group_col, time_col])
    df = df.sort_values(time_col).drop_duplicates([group_col, time_col], keep="last")

    frames = []
    for city, group in df.groupby(group_col, sort=False):
        group = group.set_index(time_col).sort_index()
        hourly_index = pd.date_range(group.index.min(), group.index.max(), freq="h", tz="UTC")
        group = group.reindex(hourly_index)
        group.index.name = time_col
        group[group_col] = city

        for column in group.select_dtypes(include=[np.number]).columns:
            group[column] = _fill_short_gaps(group[column])

        frames.append(group.reset_index())

    if not frames:
        return df.reset_index(drop=True)
    return pd.concat(frames, ignore_index=True)


def add_lag_and_rolling_features(df: pd.DataFrame, group_col: str = "city", time_col: str = "timestamp") -> pd.DataFrame:
    """
    Add time-based lag features and 24-hour rolling statistics per city.
    """
    df = regularize_hourly_grid(df, group_col=group_col, time_col=time_col)
    frames = []
    for _, group in df.groupby(group_col, sort=False):
        group = group.sort_values(time_col).copy()
        timestamps = pd.DatetimeIndex(group[time_col])
        aqi = group.set_index(time_col)["aqi"]

        for hours in (1, 24, 72):
            group[f"aqi_lag_{hours}h"] = aqi.reindex(
                timestamps - pd.Timedelta(hours=int(hours))
            ).to_numpy()

        rolling = aqi.rolling("24h", min_periods=1)
        group["aqi_rolling_mean_24h"] = rolling.mean().to_numpy()
        group["aqi_rolling_std_24h"] = rolling.std().to_numpy()
        group["aqi_change_rate_1h"] = group["aqi"] - group["aqi_lag_1h"]
        group["aqi_change_rate_24h"] = group["aqi"] - group["aqi_lag_24h"]
        frames.append(group)

    return pd.concat(frames, ignore_index=True) if frames else df


def build_feature_table(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline: raw rows -> engineered feature table ready for the feature store."""
    df = regularize_hourly_grid(raw_df)
    df[config.CITY_FEATURE] = df["city"].map(config.encode_city)
    df = add_time_features(df)
    df = add_aqi_column(df)
    df = add_lag_and_rolling_features(df)

    df = df.dropna(subset=["aqi"]).reset_index(drop=True)
    return df
