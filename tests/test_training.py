import pandas as pd

from src.training.train_model import build_training_matrix


def test_live_style_timestamps_build_valid_hourly_targets():
    timestamps = pd.date_range(
        "2026-01-01T10:31:36.718Z", periods=100, freq="h"
    )
    df = pd.DataFrame(
        {
            "city": "Lahore",
            "timestamp": timestamps,
            "aqi": range(100),
            "temp": range(100),
        }
    )

    X, y, feature_columns = build_training_matrix(df)

    assert "temp" in feature_columns
    assert len(X) == 28
    assert X.index[0] == pd.Timestamp("2026-01-01T10:00:00Z")
    assert y.iloc[0]["target_24h"] == 24
    assert y.iloc[0]["target_48h"] == 48
    assert y.iloc[0]["target_72h"] == 72
