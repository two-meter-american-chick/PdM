from __future__ import annotations

from __future__ import annotations

import csv
import io
from typing import Iterable, List

import numpy as np

from app.data.pipeline import INDEX_COLS, SENSOR_COLS, SETTINGS_COLS
from app.schemas.v1.predict import PredictRequest
from app.services.predictor import PredictorService

EXPECTED_COLUMNS: List[str] = INDEX_COLS + SETTINGS_COLS + SENSOR_COLS


def build_sequence_from_request(
    request: PredictRequest,
    predictor: PredictorService,
) -> np.ndarray:
    rows: Iterable[dict[str, float]]
    if request.data:
        rows = [row.model_dump() for row in request.data]
    elif request.csv:
        rows = _parse_csv_payload(request.csv.content)
    else:
        raise ValueError("Either data or csv payload must be provided")

    rows = list(rows)
    if not rows:
        raise ValueError("Provided data payload is empty")

    return predictor.build_sequence(rows)


def _parse_csv_payload(content: str) -> Iterable[dict[str, float]]:
    with io.StringIO(content) as buffer:
        reader = csv.DictReader(buffer)
        missing = [col for col in EXPECTED_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                "CSV payload is missing required columns: " + ", ".join(missing)
            )
        for row in reader:
            yield {col: float(row[col]) for col in EXPECTED_COLUMNS}

