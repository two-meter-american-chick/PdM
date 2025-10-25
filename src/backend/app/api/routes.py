import logging
from typing import Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException

from app.core.config import Settings, get_settings
from app.core.container import get_prediction_service, get_training_manager
from app.schemas.v1.predict import PredictionHistoryItem, PredictRequest, PredictResponse
from app.schemas.v1.train import TrainRequest, TrainResponse, TrainStatusResponse
from app.services.validators import build_sequence_from_request
from app.utils.status import RULStatus

router = APIRouter()

logger = logging.getLogger(__name__)


@router.get("/healthz", summary="Health check")
async def healthz(settings: Settings = Depends(get_settings)) -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name}


@router.post("/predict", response_model=PredictResponse, summary="Predict remaining useful life")
async def predict_rul(
    payload: PredictRequest,
    settings: Settings = Depends(get_settings),
) -> PredictResponse:
    prediction_service = get_prediction_service(settings)
    try:
        sequence = build_sequence_from_request(payload, prediction_service)
        value = prediction_service.predict(sequence)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed") from exc

    status = RULStatus.healthy
    if value <= settings.critical_threshold:
        status = RULStatus.critical
    elif value <= settings.warning_threshold:
        status = RULStatus.warning

    prediction_service.record_prediction(
        {"rul": value, "status": status.value, "dataset": prediction_service.dataset}
    )

    return PredictResponse(rul=value, status=status.value)


@router.post("/train", response_model=TrainResponse, summary="Trigger model training")
async def trigger_training(
    payload: TrainRequest,
    background_tasks: BackgroundTasks,
    settings: Settings = Depends(get_settings),
) -> TrainResponse:
    manager = get_training_manager(settings)

    job = manager.start_training(
        dataset=payload.dataset,
        epochs=payload.epochs,
        batch_size=payload.batch_size,
        clip_threshold=payload.clip_threshold,
        sequence_length=payload.sequence_length,
        learning_rate=payload.learning_rate,
    )

    return TrainResponse(job_id=job.job_id, status=job.status)


@router.get("/train/{job_id}", response_model=TrainStatusResponse, summary="Get training job status")
async def get_training_status(job_id: str, settings: Settings = Depends(get_settings)) -> TrainStatusResponse:
    manager = get_training_manager(settings)
    try:
        job = manager.get_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return TrainStatusResponse(job_id=job.job_id, status=job.status, detail=job.detail)


@router.get("/predict/history", response_model=list[PredictionHistoryItem], summary="Prediction history")
async def get_prediction_history(settings: Settings = Depends(get_settings)) -> list[PredictionHistoryItem]:
    prediction_service = get_prediction_service(settings)
    return [PredictionHistoryItem.model_validate(entry) for entry in prediction_service.history()]

