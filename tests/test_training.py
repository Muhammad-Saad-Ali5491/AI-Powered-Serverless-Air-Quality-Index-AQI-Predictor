import pandas as pd
import numpy as np
import json
import logging
from sklearn.pipeline import Pipeline

from src import config
from src.training.train_model import (
    _data_fingerprint,
    _load_registry,
    _retain_recent_runs,
    _should_promote_candidate,
    _warn_if_duplicate_fingerprint,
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


def test_data_fingerprint_is_stable_for_timestamp_order():
    first = pd.DataFrame(
        {"timestamp": ["2026-01-02T00:00:00Z", "2026-01-01T00:00:00Z"]}
    )
    second = first.iloc[::-1].reset_index(drop=True)

    fingerprint = _data_fingerprint(first)

    assert fingerprint == _data_fingerprint(second)
    assert fingerprint["row_count"] == 2
    assert fingerprint["min_timestamp"] == "2026-01-01T00:00:00+00:00"
    assert fingerprint["max_timestamp"] == "2026-01-02T00:00:00+00:00"


def test_registry_warns_for_identical_previous_fingerprint(caplog):
    fingerprint = _data_fingerprint(
        pd.DataFrame({"timestamp": ["2026-01-01T00:00:00Z"]})
    )
    registry = {"runs": [{"run_id": "previous", "data_fingerprint": fingerprint}]}

    with caplog.at_level(logging.WARNING, logger="src.training.train_model"):
        _warn_if_duplicate_fingerprint(registry, fingerprint)

    assert "matches previous run previous" in caplog.text


def test_registry_retains_last_twenty_runs_and_older_champion():
    runs = [{"run_id": f"run-{index}"} for index in range(25)]
    registry = {"runs": runs, "champion": runs[1]}

    _retain_recent_runs(registry)

    assert len(registry["runs"]) == 21
    assert registry["runs"][0]["run_id"] == "run-1"
    assert [run["run_id"] for run in registry["runs"][1:]] == [
        f"run-{index}" for index in range(5, 25)
    ]


def test_old_registry_without_fingerprints_still_loads(tmp_path, monkeypatch):
    import src.training.train_model as training

    path = tmp_path / "registry.json"
    path.write_text(json.dumps({"runs": [{"run_id": "legacy"}], "champion": None}))
    monkeypatch.setattr(training, "REGISTRY_PATH", path)

    assert _load_registry()["runs"] == [{"run_id": "legacy"}]
