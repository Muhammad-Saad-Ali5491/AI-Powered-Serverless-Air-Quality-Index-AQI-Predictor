import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline

from src import config
from src.training.train_model import (
    _should_promote_candidate,
    build_training_matrix,
    time_based_split,
    train_hist_gradient_boosting,
    train_random_forest,
    train_ridge,
)


def test_live_style_timestamps_build_valid_hourly_targets():
    timestamps = pd.date_range(
        "2026-01-01T10:31:36.718Z", periods=100, freq="h"
    )
    df = pd.DataFrame(
        {
            "city": "Lahore",
            "timestamp": timestamps,
            "aqi": range(100),
            "temp": [None if index < 11 else index for index in range(100)],
            "is_weekend": 1,
            "day_of_week": 5,
        }
    )

    X, y, feature_columns = build_training_matrix(df)

    assert "temp" in feature_columns
    assert config.CITY_FEATURE in feature_columns
    assert len(X) == 28
    assert X.index[0] == pd.Timestamp("2026-01-01T10:00:00Z")
    assert X.iloc[0][config.CITY_FEATURE] == config.encode_city("Lahore")
    assert y.iloc[0]["target_24h"] == 24
    assert y.iloc[0]["target_48h"] == 48
    assert y.iloc[0]["target_72h"] == 72
    assert X["temp"].isna().any()
    friday = X.loc[pd.Timestamp("2026-01-02T00:00:00Z")]
    assert friday["day_of_week"] == 4
    assert friday["is_weekend"] == 0


def test_ridge_and_random_forest_impute_missing_features_in_pipeline():
    X = pd.DataFrame(
        {
            "weather": [np.nan, *range(1, 20)],
            "signal": range(20),
            "unavailable": np.nan,
        }
    )
    y = pd.DataFrame({"24h": range(20), "48h": range(20), "72h": range(20)})

    for trainer in (train_ridge, train_random_forest, train_hist_gradient_boosting):
        bundle = trainer(X, y)

        assert isinstance(bundle["model"], Pipeline)
        assert "imputer" in bundle["model"].named_steps
        assert np.isfinite(bundle["model"].predict(X)).all()


def test_time_split_keeps_all_test_timestamps_after_train_window():
    timestamps = pd.date_range("2026-01-01", periods=200, freq="h", tz="UTC")
    X = pd.DataFrame({"value": range(len(timestamps))}, index=timestamps)
    y = X.copy()

    X_train, X_test, y_train, y_test = time_based_split(X, y)

    assert not X_train.empty
    assert not X_test.empty
    assert X_train.index.max() < X_test.index.min()
    assert X_test.index.min() - X_train.index.max() >= pd.Timedelta(hours=72)
    assert y_train.index.equals(X_train.index)
    assert y_test.index.equals(X_test.index)


def test_champion_promotion_reuses_new_test_window_and_allows_one_percent_regression(
    tmp_path, monkeypatch
):
    import src.training.train_model as training

    monkeypatch.setattr(training, "MODELS_DIR", tmp_path)
    artifact = tmp_path / "champion.joblib"
    artifact.write_bytes(b"existing")

    class ExistingModel:
        def predict(self, X):
            return np.full((len(X), 3), 10.0)

    monkeypatch.setattr(
        training,
        "_load_model_artifact",
        lambda champion: {"model": ExistingModel(), "scaler": None, "type": "xgboost"},
    )
    champion = {"artifact": artifact.name, "feature_columns": ["feature"]}
    X_test = pd.DataFrame({"feature": [0.0, 1.0]})
    y_test = pd.DataFrame(np.zeros((2, 3)), columns=["24h", "48h", "72h"])

    assert _should_promote_candidate(
        {"overall": {"rmse": 10.05}}, champion, ["feature"], X_test, y_test
    )
    assert not _should_promote_candidate(
        {"overall": {"rmse": 10.2}}, champion, ["feature"], X_test, y_test
    )


def test_champion_promotes_automatically_when_schema_or_artifact_changed(
    tmp_path, monkeypatch
):
    import src.training.train_model as training

    monkeypatch.setattr(training, "MODELS_DIR", tmp_path)
    champion = {"artifact": "missing.joblib", "feature_columns": ["feature"]}
    X_test = pd.DataFrame({"feature": [1.0]})
    y_test = pd.DataFrame({"24h": [0.0]})
    candidate_metrics = {"overall": {"rmse": 100.0}}

    assert _should_promote_candidate(
        candidate_metrics, champion, ["feature"], X_test, y_test
    )

    artifact = tmp_path / "existing.joblib"
    artifact.write_bytes(b"existing")
    champion["artifact"] = artifact.name
    champion["feature_columns"] = ["old_feature"]
    assert _should_promote_candidate(
        candidate_metrics, champion, ["feature"], X_test, y_test
    )
