"""
Training pipeline for the Pearls AQI Predictor.

Builds a 3-day-ahead (24h / 48h / 72h) multi-output AQI forecast using
three candidate model families:
  * Ridge Regression        (fast linear baseline)
  * Random Forest Regressor (non-linear, handles feature interactions)
  * TensorFlow dense network (deep-learning candidate)

All three are trained on the same time-based train/test split and
evaluated with RMSE / MAE / R2 (src.training.evaluate). The best model
(lowest overall RMSE) is saved to models/ along with a registry.json that
tracks every training run's metrics, so the CI training pipeline can pick
up the current champion automatically.

Run:  python -m src.training.train_model
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config
from src.features.feature_engineering import (
    add_lag_and_rolling_features,
    add_time_features,
    regularize_hourly_grid,
)
from src.features.feature_store import get_feature_store
from src.training.evaluate import evaluate_predictions, is_better
from src.utils.logging_utils import get_logger
from src.utils.paths import MODELS_DIR

logger = get_logger(__name__)

REGISTRY_PATH = MODELS_DIR / "registry.json"
HORIZONS_HOURS = [24, 48, 72]
MAX_REGISTRY_RUNS = 20


# ---------------------------------------------------------------------------
# Data prep
# ---------------------------------------------------------------------------
def build_training_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """
    Create the (X, y) supervised-learning matrix: for every row, y is the
    AQI `h` hours later, for h in HORIZONS_HOURS, computed per-city on a
    time-sorted hourly series. Rows are dropped only if a future target is
    missing at any requested horizon.
    """
    df = regularize_hourly_grid(df)
    df = add_time_features(df)
    df[config.CITY_FEATURE] = df["city"].map(config.encode_city)
    df = add_lag_and_rolling_features(df)

    feature_cols = [c for c in config.ALL_FEATURES if c in df.columns]

    frames = []
    for _, g in df.groupby("city", sort=False):
        g = g.sort_values("timestamp").copy()
        for h in HORIZONS_HOURS:
            g[f"target_{h}h"] = g["aqi"].shift(-h)
        frames.append(g)

    full = pd.concat(frames, ignore_index=True)
    target_cols = [f"target_{h}h" for h in HORIZONS_HOURS]

    full = full.dropna(subset=target_cols).reset_index(drop=True)

    X = full[feature_cols]
    y = full[target_cols]
    X.index = pd.DatetimeIndex(full["timestamp"], name="timestamp")
    y.index = X.index
    return X, y, feature_cols


def time_based_split(X: pd.DataFrame, y: pd.DataFrame, test_size: float = 0.2):
    if not isinstance(X.index, pd.DatetimeIndex):
        raise ValueError("X must have a DatetimeIndex to perform a time-based split.")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    timestamps = pd.Series(X.index.unique()).sort_values()
    cutoff = timestamps.quantile(1 - test_size)
    train_end = cutoff - pd.Timedelta(hours=72)
    train_mask = X.index < train_end
    test_mask = X.index >= cutoff
    logger.info(
        "Global timestamp cutoff: %s (train before %s; 72h gap)",
        cutoff.isoformat(),
        train_end.isoformat(),
    )
    return (
        X.loc[train_mask],
        X.loc[test_mask],
        y.loc[train_mask],
        y.loc[test_mask],
    )


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------
def train_ridge(X_train, y_train):
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("model", MultiOutputRegressor(Ridge(alpha=1.0, random_state=42))),
        ]
    )
    model.fit(X_train, y_train)
    return {"model": model, "scaler": None, "imputer": None, "type": "ridge"}


def train_random_forest(X_train, y_train):
    # Lightweight defaults so training finishes quickly on free CI / Streamlit
    # Cloud build environments (still strong enough for a good baseline).
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "model",
                MultiOutputRegressor(
                    RandomForestRegressor(
                        n_estimators=80,
                        max_depth=10,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=42,
                    )
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return {"model": model, "scaler": None, "imputer": None, "type": "random_forest"}


def train_extra_trees(X_train, y_train):
    """Train randomized trees, a strong low-bias tabular-data candidate."""
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "model",
                MultiOutputRegressor(
                    ExtraTreesRegressor(
                        n_estimators=60,
                        max_depth=10,
                        min_samples_leaf=5,
                        max_features=0.8,
                        n_jobs=-1,
                        random_state=42,
                    )
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return {"model": model, "scaler": None, "imputer": None, "type": "extra_trees"}


def train_hist_gradient_boosting(X_train, y_train):
    """Train sklearn's efficient histogram gradient-boosting candidate."""
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "model",
                MultiOutputRegressor(
                    HistGradientBoostingRegressor(
                        max_iter=180,
                        learning_rate=0.06,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        random_state=42,
                    )
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    return {"model": model, "scaler": None, "imputer": None, "type": "hist_gradient_boosting"}


def train_xgboost(X_train, y_train):
    """Train a compact gradient-boosting candidate when XGBoost is installed."""
    from xgboost import XGBRegressor

    model = MultiOutputRegressor(
        XGBRegressor(
            n_estimators=180,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            eval_metric="rmse",
            n_jobs=-1,
            random_state=42,
        )
    )
    model.fit(X_train, y_train)
    return {"model": model, "scaler": None, "type": "xgboost"}


def train_tensorflow(X_train, y_train, X_val=None, y_val=None, epochs: int = 30):
    import tensorflow as tf

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    X_imputed = imputer.fit_transform(X_train)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)

    tf.random.set_seed(42)
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(X_scaled.shape[1],)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(len(HORIZONS_HOURS)),  # 3 outputs: 24h/48h/72h
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse", metrics=["mae"])

    val_data = None
    if X_val is not None and y_val is not None and len(X_val) > 0:
        val_data = (scaler.transform(imputer.transform(X_val)), y_val)

    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="loss" if val_data is None else "val_loss",
                                                    patience=5, restore_best_weights=True)]

    model.fit(
        X_scaled, y_train,
        validation_data=val_data,
        epochs=epochs,
        batch_size=32,
        verbose=0,
        callbacks=callbacks,
    )
    return {"model": model, "scaler": scaler, "imputer": imputer, "type": "tensorflow"}


def predict_with(bundle: dict, X):
    model, scaler = bundle["model"], bundle.get("scaler")
    imputer = bundle.get("imputer")
    X_in = imputer.transform(X) if imputer is not None else X
    X_in = scaler.transform(X_in) if scaler is not None else X_in
    preds = model.predict(X_in)
    return np.asarray(preds)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
def _load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text())
    return {"runs": [], "champion": None}


def _data_fingerprint(df: pd.DataFrame) -> dict:
    timestamps = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dropna().sort_values()
    canonical_timestamps = "\n".join(timestamps.astype("int64").astype(str))
    return {
        "row_count": int(len(df)),
        "min_timestamp": timestamps.min().isoformat() if not timestamps.empty else None,
        "max_timestamp": timestamps.max().isoformat() if not timestamps.empty else None,
        "timestamp_hash": hashlib.sha256(canonical_timestamps.encode("utf-8")).hexdigest(),
    }


def _warn_if_duplicate_fingerprint(registry: dict, fingerprint: dict) -> None:
    runs = registry.get("runs", [])
    if runs and runs[-1].get("data_fingerprint") == fingerprint:
        logger.warning(
            "Training data fingerprint matches previous run %s; the feature data has not changed.",
            runs[-1].get("run_id", "unknown"),
        )


def _retain_recent_runs(registry: dict, max_runs: int = MAX_REGISTRY_RUNS) -> dict:
    runs = registry.get("runs", [])
    recent_runs = runs[-max_runs:]
    champion = registry.get("champion")
    if champion is not None:
        champion_id = champion.get("run_id")
        if not any(run.get("run_id") == champion_id for run in recent_runs):
            champion_run = next(
                (run for run in runs if run.get("run_id") == champion_id),
                champion,
            )
            recent_runs = [champion_run, *recent_runs]
    registry["runs"] = recent_runs
    return registry


def _load_model_artifact(champion: dict) -> dict:
    artifact_name = champion["artifact"]
    model_type = champion["model_type"]
    if model_type == "xgboost" and artifact_name.endswith(".xgb.json"):
        import xgboost as xgb
        from src.training.xgboost_native import NativeXGBoostMultiOutput

        manifest = json.loads((MODELS_DIR / artifact_name).read_text())
        estimators = []
        for filename in manifest["estimators"]:
            booster = xgb.Booster()
            booster.load_model(MODELS_DIR / filename)
            estimators.append(booster)
        return {"model": NativeXGBoostMultiOutput(estimators), "scaler": None, "type": "xgboost"}
    if model_type == "tensorflow":
        import tensorflow as tf

        model = tf.keras.models.load_model(MODELS_DIR / artifact_name)
        scaler_path = MODELS_DIR / artifact_name.replace(".keras", "_scaler.joblib")
        imputer_path = MODELS_DIR / artifact_name.replace(".keras", "_imputer.joblib")
        return {
            "model": model,
            "scaler": joblib.load(scaler_path) if scaler_path.exists() else None,
            "imputer": joblib.load(imputer_path) if imputer_path.exists() else None,
            "type": "tensorflow",
        }
    return joblib.load(MODELS_DIR / artifact_name)


def _should_promote_candidate(
    candidate_metrics: dict,
    current_champion: dict | None,
    feature_columns: list[str],
    X_test: pd.DataFrame,
    y_test: pd.DataFrame,
) -> bool:
    if current_champion is None:
        return True
    if current_champion.get("feature_columns") != feature_columns:
        logger.info("Promoting model because champion feature columns differ.")
        return True

    artifact = current_champion.get("artifact")
    if not artifact or not (MODELS_DIR / artifact).exists():
        logger.info("Promoting model because the current champion artifact is missing.")
        return True

    current_bundle = _load_model_artifact(current_champion)
    current_metrics = evaluate_predictions(
        y_test.values,
        predict_with(current_bundle, X_test),
    )
    current_rmse = current_metrics["overall"]["rmse"]
    candidate_rmse = candidate_metrics["overall"]["rmse"]
    promote = candidate_rmse <= current_rmse * 1.01
    logger.info(
        "Current champion test RMSE=%.3f | candidate RMSE=%.3f | promote=%s",
        current_rmse,
        candidate_rmse,
        promote,
    )
    return promote


def _save_registry(registry: dict) -> None:
    REGISTRY_PATH.write_text(json.dumps(registry, indent=2, default=str))


def _save_model_artifact(bundle: dict, name: str) -> str:
    companion_paths = []
    if bundle["type"] == "xgboost":
        manifest_name = f"{name}.xgb.json"
        estimator_files = []
        for index, estimator in enumerate(bundle["model"].estimators_):
            filename = f"{name}_{index}.json"
            estimator.get_booster().save_model(MODELS_DIR / filename)
            estimator_files.append(filename)
            companion_paths.append(MODELS_DIR / filename)
        path = MODELS_DIR / manifest_name
        path.write_text(json.dumps({"format": "xgboost-native", "estimators": estimator_files}, indent=2))
    elif bundle["type"] == "tensorflow":
        path = MODELS_DIR / f"{name}.keras"
        bundle["model"].save(path)
        if bundle["scaler"] is not None:
            joblib.dump(bundle["scaler"], MODELS_DIR / f"{name}_scaler.joblib")
        if bundle.get("imputer") is not None:
            joblib.dump(bundle["imputer"], MODELS_DIR / f"{name}_imputer.joblib")
    else:
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(bundle, path, compress=3)
    artifact_paths = [path, *companion_paths]
    artifact_size = sum(item.stat().st_size for item in artifact_paths)
    if artifact_size >= 95 * 1024 * 1024:
        for item in artifact_paths:
            item.unlink(missing_ok=True)
        raise ValueError(
            f"Model artifact {path.name} is too large for GitHub ({artifact_size} bytes). "
            "Reduce the candidate model size before publishing."
        )
    return str(path.name)


def _delete_model_artifact(artifact_name: str) -> None:
    """Remove an artifact and any native XGBoost companion files safely."""
    artifact_path = MODELS_DIR / artifact_name
    companion_names = []
    if artifact_name.endswith(".xgb.json"):
        if artifact_path.exists():
            manifest = json.loads(artifact_path.read_text())
            companion_names = manifest.get("estimators", [])
        else:
            prefix = artifact_name.removesuffix(".xgb.json")
            companion_names = [path.name for path in MODELS_DIR.glob(f"{prefix}_*.json")]
    elif artifact_name.endswith(".keras"):
        companion_names = [
            artifact_name.replace(".keras", "_scaler.joblib"),
            artifact_name.replace(".keras", "_imputer.joblib"),
        ]
    artifact_path.unlink(missing_ok=True)
    for filename in companion_names:
        (MODELS_DIR / filename).unlink(missing_ok=True)


def _prune_stale_artifacts(champion_artifact: str) -> None:
    """
    Keep the models/ directory (and therefore the git repo, since CI commits
    it) bounded: delete every model artifact file that isn't the current
    champion. Without this, a daily training run would leave a new ~50-100MB
    file behind forever, and the repo would grow unbounded over months of
    unattended GitHub Actions runs.

    The registry.json history of past runs' metrics is kept (it's tiny —
    a few hundred bytes per run) so you can still see training history even
    though old model binaries are removed.
    """
    keep_names = {champion_artifact}
    if champion_artifact.endswith(".keras"):
        keep_names.add(champion_artifact.replace(".keras", "_scaler.joblib"))
        keep_names.add(champion_artifact.replace(".keras", "_imputer.joblib"))
    if champion_artifact.endswith(".xgb.json"):
        manifest = json.loads((MODELS_DIR / champion_artifact).read_text())
        keep_names.update(manifest.get("estimators", []))

    for path in MODELS_DIR.glob("*"):
        if path.name in ("registry.json", ".gitkeep"):
            continue
        if path.suffix not in (".joblib", ".keras", ".json"):
            continue
        if path.name not in keep_names:
            path.unlink()
            logger.info("Pruned stale model artifact: %s", path.name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_training(df: pd.DataFrame | None = None, epochs: int = 30, prune_stale_artifacts: bool = True) -> dict:
    store = get_feature_store()
    if df is None:
        df = store.read_features()

    if df.empty or len(df) < 100:
        raise ValueError(
            f"Not enough feature rows to train on ({len(df)}). "
            "Run the feature pipeline / backfill first."
        )

    X, y, feature_cols = build_training_matrix(df)
    if len(X) < 50:
        raise ValueError(f"Only {len(X)} usable training rows after building targets — need more history.")

    X_train, X_test, y_train, y_test = time_based_split(X, y)
    logger.info("Training rows: %d | Test rows: %d | Features: %d", len(X_train), len(X_test), len(feature_cols))

    candidates = {
        "ridge": train_ridge(X_train, y_train),
        "random_forest": train_random_forest(X_train, y_train),
        "extra_trees": train_extra_trees(X_train, y_train),
        "hist_gradient_boosting": train_hist_gradient_boosting(X_train, y_train),
    }
    try:
        candidates["xgboost"] = train_xgboost(X_train, y_train)
    except ImportError:
        logger.warning("XGBoost not installed - skipping XGBoost candidate model.")
    try:
        import tensorflow as tf  # noqa: F401
        candidates["tensorflow"] = train_tensorflow(X_train, y_train, X_test, y_test, epochs=epochs)
    except ImportError:
        logger.warning("TensorFlow not installed — skipping TensorFlow candidate model.")

    results = {}
    best_name, best_metrics, best_bundle = None, None, None
    for name, bundle in candidates.items():
        preds = predict_with(bundle, X_test)
        metrics = evaluate_predictions(y_test.values, preds)
        results[name] = metrics
        logger.info("[%s] overall RMSE=%.3f MAE=%.3f R2=%.3f",
                    name, metrics["overall"]["rmse"], metrics["overall"]["mae"], metrics["overall"]["r2"])
        if is_better(metrics, best_metrics):
            best_name, best_metrics, best_bundle = name, metrics, bundle

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{best_name}_{timestamp}"
    artifact_name = _save_model_artifact(best_bundle, run_id)

    registry = _load_registry()
    data_fingerprint = _data_fingerprint(df)
    _warn_if_duplicate_fingerprint(registry, data_fingerprint)
    run_record = {
        "run_id": run_id,
        "timestamp": timestamp,
        "model_type": best_name,
        "artifact": artifact_name,
        "feature_columns": feature_cols,
        "horizons_hours": HORIZONS_HOURS,
        "metrics": {name: m for name, m in results.items()},
        "n_train_rows": len(X_train),
        "n_test_rows": len(X_test),
        "python_platform": platform.platform(),
        "data_fingerprint": data_fingerprint,
    }
    registry["runs"].append(run_record)

    current_champion = registry.get("champion")
    promoted = _should_promote_candidate(
        best_metrics,
        current_champion,
        feature_cols,
        X_test,
        y_test,
    )
    if promoted:
        registry["champion"] = run_record
        logger.info("New champion model: %s (RMSE=%.3f)", best_name, best_metrics["overall"]["rmse"])
    else:
        # Keep the registry history useful without leaving a record that
        # claims an artifact exists after stale-artifact pruning.
        if artifact_name.endswith(".keras"):
            scaler_path = MODELS_DIR / artifact_name.replace(".keras", "_scaler.joblib")
            if scaler_path.exists():
                scaler_path.unlink()
        _delete_model_artifact(artifact_name)
        run_record["artifact"] = None

    _retain_recent_runs(registry)
    _save_registry(registry)

    if prune_stale_artifacts:
        _prune_stale_artifacts(registry["champion"]["artifact"])

    logger.info("Training complete. Best model: %s -> %s", best_name, artifact_name)
    return run_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AQI forecasting models")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--keep-all-artifacts",
        action="store_true",
        help="Keep every trained model file instead of pruning to just the champion (uses more disk/repo space).",
    )
    args = parser.parse_args()
    run_training(epochs=args.epochs, prune_stale_artifacts=not args.keep_all_artifacts)
