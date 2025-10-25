from __future__ import annotations

from functools import lru_cache

import joblib

from app.core.config import Settings
from app.services.prediction_history import PredictionHistory
from app.services.predictor import PredictorService
from app.services.training_manager import TrainingManager
from app.utils.json_store import JsonStore


@lru_cache
def get_training_manager(settings: Settings) -> TrainingManager:
    return TrainingManager(settings)


@lru_cache
def get_prediction_service(settings: Settings) -> PredictorService:
    store = JsonStore(settings.active_model_file)
    active_config = store.get("active")
    if active_config is None:
        raise FileNotFoundError("No active model configured. Please train a model first.")

    scaler = joblib.load(active_config["scaler_path"])
    feature_cols = active_config["feature_cols"]
    predictor = PredictorService(
        model_path=active_config["model_path"],
        input_size=active_config["input_size"],
    )
    predictor.load()
    predictor.configure_inference(
        scaler,
        feature_cols,
        active_config["sequence_length"],
        dataset=active_config.get("dataset", "unknown"),
    )
    predictor.attach_history(
        PredictionHistory(JsonStore(settings.prediction_history_path))
    )
    return predictor

