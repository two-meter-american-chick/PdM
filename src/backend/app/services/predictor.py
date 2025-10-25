from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler

from app.data.pipeline import build_inference_sequence
from app.services.prediction_history import PredictionHistory
from app.training.model import CnnLstmModel


class ModelNotLoadedError(RuntimeError):
    """Raised when a prediction is requested before the model is loaded."""


class PredictorService:
    """Wrapper for loading and running the PyTorch model."""

    def __init__(self, model_path: Path, input_size: int) -> None:
        self._model_path = Path(model_path)
        self._model: torch.nn.Module | None = None
        self._input_size = input_size
        self._scaler: RobustScaler | None = None
        self._feature_cols: list[str] | None = None
        self._sequence_length: int | None = None
        self._history: PredictionHistory | None = None
        self._dataset: str | None = None

    def configure_inference(
        self,
        scaler: RobustScaler,
        feature_cols: list[str],
        sequence_length: int,
        dataset: str,
    ) -> None:
        self._scaler = scaler
        self._feature_cols = feature_cols
        self._sequence_length = sequence_length
        self._dataset = dataset

    def attach_history(self, history: PredictionHistory) -> None:
        self._history = history

    def load(self) -> None:
        if not self._model_path.exists():
            raise FileNotFoundError(f"Model file {self._model_path} not found")
        state_dict = torch.load(self._model_path, map_location="cpu")
        self._model = CnnLstmModel(input_size=self._input_size)
        self._model.load_state_dict(state_dict)
        self._model.eval()

    def _ensure_ready(self) -> None:
        if self._model is None:
            raise ModelNotLoadedError("Model is not loaded")
        if self._scaler is None or self._feature_cols is None or self._sequence_length is None:
            raise RuntimeError("Inference pipeline is not configured")

    def predict(self, features: np.ndarray) -> float:
        self._ensure_ready()
        with torch.no_grad():
            tensor = torch.tensor(features, dtype=torch.float32)
            if tensor.dim() == 2:
                tensor = tensor.unsqueeze(0)
            output = self._model(tensor)
        return float(output.squeeze().item())

    def build_sequence(self, rows: Iterable[dict[str, float]]) -> np.ndarray:
        self._ensure_ready()
        assert self._scaler is not None
        assert self._feature_cols is not None
        assert self._sequence_length is not None
        return build_inference_sequence(
            rows,
            self._scaler,
            self._feature_cols,
            self._sequence_length,
        )

    def record_prediction(self, payload: dict[str, Any]) -> None:
        if self._history is not None:
            self._history.add_entry(payload)

    @property
    def dataset(self) -> str | None:
        return self._dataset

    def history(self) -> list[dict[str, Any]]:
        if self._history is None:
            return []
        return self._history.list_entries()

