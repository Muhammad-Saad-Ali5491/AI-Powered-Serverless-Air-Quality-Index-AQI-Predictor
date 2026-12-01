"""One-off command to populate historical weather in the feature store.

Run: python scripts/backfill_weather.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config
from src.data.backfill_weather import backfill_weather
from src.features.feature_store import get_feature_store
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


if __name__ == "__main__":
    store = get_feature_store()
    features = store.read_features()
    if features.empty:
        raise ValueError("No feature rows are available for weather backfill.")

    updated = backfill_weather(features, cities=config.CITIES)
    weather_columns = config.WEATHER_FEATURES
    before = features.reindex(columns=weather_columns)
    filled = before.isna() & updated[weather_columns].notna()
    changed_rows = filled.any(axis=1)
    if changed_rows.any():
        store.write_features(updated.loc[changed_rows])
    logger.info(
        "Weather backfill complete: filled %d missing values across %d feature rows.",
        int(filled.sum().sum()),
        int(changed_rows.sum()),
    )
