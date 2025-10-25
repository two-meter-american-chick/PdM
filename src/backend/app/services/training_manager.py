from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib

from app.core.config import Settings
from app.data.pipeline import preprocess_dataset
from app.training.train import TrainingArtifacts, train_model
from app.utils.json_store import JsonStore

logger = logging.getLogger(__name__)


@dataclass
class TrainingJob:
    job_id: str
    status: str
    detail: Optional[str] = None


class TrainingManager:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store = JsonStore(settings.job_store_path)
        self._lock = threading.Lock()

    def _update_job(self, job_id: str, status: str, detail: Optional[str] = None) -> None:
        job_data = {"status": status}
        if detail is not None:
            job_data["detail"] = detail
        self._store.set(job_id, job_data)

    def start_training(
        self,
        dataset: str,
        epochs: int,
        batch_size: int,
        clip_threshold: int,
        sequence_length: int,
        learning_rate: float,
    ) -> TrainingJob:
        job_id = str(uuid.uuid4())
        self._update_job(job_id, "queued")

        def _run() -> None:
            try:
                self._update_job(job_id, "running")
                (
                    splits,
                    test_df,
                    rul_df,
                    scaler,
                    feature_cols,
                ) = preprocess_dataset(
                    self._settings.data_dir,
                    dataset,
                    clip_threshold,
                    sequence_length,
                    self._settings.window_size,
                )
                input_size = splits.X_train.shape[2]
                artifacts: TrainingArtifacts = train_model(
                    splits,
                    input_size=input_size,
                    model_dir=self._settings.model_dir / dataset,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                )
                scaler_path = self._settings.model_dir / dataset / "scaler.joblib"
                joblib.dump(scaler, scaler_path)
                metadata_path = self._settings.model_dir / dataset / "metadata.json"
                JsonStore(metadata_path).set(
                    "metadata",
                    {
                        "feature_cols": feature_cols,
                        "sequence_length": sequence_length,
                        "clip_threshold": clip_threshold,
                        "input_size": input_size,
                    },
                )
                JsonStore(self._settings.active_model_file).set(
                    "active",
                    {
                        "model_path": str((self._settings.model_dir / dataset / "model.pt").resolve()),
                        "scaler_path": str(scaler_path.resolve()),
                        "dataset": dataset,
                        "sequence_length": sequence_length,
                        "clip_threshold": clip_threshold,
                        "feature_cols": feature_cols,
                        "input_size": input_size,
                    },
                )
                self._update_job(job_id, "completed")
            except Exception as exc:  # noqa: BLE001
                logger.exception("Training job %s failed", job_id)
                self._update_job(job_id, "failed", str(exc))

        threading.Thread(target=_run, daemon=True).start()
        return TrainingJob(job_id=job_id, status="queued")

    def get_status(self, job_id: str) -> TrainingJob:
        data = self._store.get(job_id)
        if data is None:
            raise KeyError(f"Job {job_id} not found")
        return TrainingJob(job_id=job_id, status=data.get("status", "unknown"), detail=data.get("detail"))

