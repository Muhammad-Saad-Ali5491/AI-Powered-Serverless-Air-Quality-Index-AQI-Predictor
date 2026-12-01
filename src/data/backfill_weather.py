"""Backfill historical hourly weather from the Open-Meteo archive API."""
from __future__ import annotations

import calendar
import time
from datetime import date, timedelta

import pandas as pd
import requests

from src import config
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FIELDS = {
    "temperature_2m": "temp",
    "relative_humidity_2m": "humidity",
    "surface_pressure": "pressure",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_deg",
    "cloud_cover": "clouds",
}


class WeatherBackfillError(RuntimeError):
    """Raised when an Open-Meteo archive request cannot be completed."""


def _iter_monthly_chunks(start: pd.Timestamp, end: pd.Timestamp):
    cursor = date(start.year, start.month, 1)
    last_day = end.date()
    while cursor <= last_day:
        month_end = date(cursor.year, cursor.month, calendar.monthrange(cursor.year, cursor.month)[1])
        yield max(start.date(), cursor), min(last_day, month_end)
        cursor = month_end + timedelta(days=1)


def _fetch_month(city: config.City, start_date: date, end_date: date, retries: int = 3) -> pd.DataFrame:
    if retries < 1:
        raise ValueError("retries must be at least 1")
    params = {
        "latitude": city.lat,
        "longitude": city.lon,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "hourly": ",".join(WEATHER_FIELDS),
        "timezone": "UTC",
        "wind_speed_unit": "kmh",
    }

    for attempt in range(1, retries + 1):
        try:
            response = requests.get(ARCHIVE_URL, params=params, timeout=60)
            response.raise_for_status()
            payload = response.json()
            hourly = payload.get("hourly", {})
            missing_fields = [field for field in WEATHER_FIELDS if field not in hourly]
            if "time" not in hourly or missing_fields:
                raise WeatherBackfillError(
                    f"Open-Meteo response for {city.name} is missing hourly fields: {missing_fields}"
                )

            frame = pd.DataFrame(
                {
                    "city": city.name,
                    "timestamp": pd.to_datetime(
                        hourly["time"], utc=True, errors="coerce"
                    ).floor("h"),
                }
            )
            for source, target in WEATHER_FIELDS.items():
                frame[target] = hourly[source]
            frame["wind_speed"] = pd.to_numeric(frame["wind_speed"], errors="coerce") / 3.6
            return frame.dropna(subset=["timestamp"])
        except requests.RequestException as exc:
            if attempt == retries:
                raise WeatherBackfillError(
                    f"Open-Meteo request failed for {city.name} ({start_date} to {end_date}) "
                    f"after {retries} attempts: {exc}"
                ) from exc
            delay = 2 ** (attempt - 1)
            logger.warning(
                "Open-Meteo request failed for %s (%s to %s), retrying in %ds: %s",
                city.name,
                start_date,
                end_date,
                delay,
                exc,
            )
            time.sleep(delay)

    raise AssertionError("unreachable")


def backfill_weather(
    feature_df: pd.DataFrame,
    cities: list[config.City] | None = None,
    retries: int = 3,
) -> pd.DataFrame:
    """Fill missing weather columns using hourly archive values without overwriting existing data."""
    required = {"city", "timestamp"}
    missing = required.difference(feature_df.columns)
    if missing:
        raise ValueError(f"Feature data is missing required columns: {sorted(missing)}")
    if feature_df.empty:
        return feature_df.copy()

    cities = cities or config.CITIES
    result = feature_df.copy()
    timestamps = pd.to_datetime(result["timestamp"], utc=True, errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Feature data contains invalid timestamps.")
    for column in config.WEATHER_FEATURES:
        if column not in result.columns:
            result[column] = float("nan")

    chunks = []
    for city in cities:
        city_mask = result["city"] == city.name
        city_timestamps = timestamps.loc[city_mask]
        if city_timestamps.empty:
            logger.info("No feature rows for %s; skipping weather backfill.", city.name)
            continue
        start, end = city_timestamps.min(), city_timestamps.max()
        for chunk_start, chunk_end in _iter_monthly_chunks(start, end):
            chunks.append(_fetch_month(city, chunk_start, chunk_end, retries=retries))

    if not chunks:
        return result

    weather = pd.concat(chunks, ignore_index=True)
    weather["_weather_hour"] = pd.to_datetime(weather["timestamp"], utc=True).dt.floor("h")
    weather = weather.drop_duplicates(["city", "_weather_hour"], keep="last")
    weather = weather.rename(
        columns={column: f"_archive_{column}" for column in config.WEATHER_FEATURES}
    )

    result["_row_order"] = range(len(result))
    result["_weather_hour"] = timestamps.dt.floor("h")
    merged = result.merge(
        weather[["city", "_weather_hour"] + [f"_archive_{c}" for c in config.WEATHER_FEATURES]],
        on=["city", "_weather_hour"],
        how="left",
        sort=False,
    )
    for column in config.WEATHER_FEATURES:
        merged[column] = merged[column].where(
            merged[column].notna(),
            merged[f"_archive_{column}"],
        )

    return (
        merged.sort_values("_row_order")
        .drop(columns=["_row_order", "_weather_hour"] + [f"_archive_{c}" for c in config.WEATHER_FEATURES])
        .reset_index(drop=True)
    )
