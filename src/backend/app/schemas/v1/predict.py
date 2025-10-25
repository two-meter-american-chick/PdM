from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator


class SensorRow(BaseModel):
    unit_number: int = Field(default=1, ge=1)
    time_cycles: int = Field(..., ge=0)
    setting_1: float
    setting_2: float
    setting_3: float
    s_1: float
    s_2: float
    s_3: float
    s_4: float
    s_5: float
    s_6: float
    s_7: float
    s_8: float
    s_9: float
    s_10: float
    s_11: float
    s_12: float
    s_13: float
    s_14: float
    s_15: float
    s_16: float
    s_17: float
    s_18: float
    s_19: float
    s_20: float
    s_21: float
    s_22: float
    s_23: float
    s_24: float
    s_25: float
    s_26: float


class PredictCSVInput(BaseModel):
    content: str = Field(..., description="CSV строка с заголовком столбцов")


class PredictRequest(BaseModel):
    data: Optional[List[SensorRow]] = Field(default=None)
    csv: Optional[PredictCSVInput] = Field(default=None)

    @field_validator("csv", mode="after")
    @classmethod
    def ensure_payload(cls, v: Optional[PredictCSVInput], values: dict) -> Optional[PredictCSVInput]:
        if not values.get("data") and not v:
            raise ValueError("Either 'data' or 'csv' payload must be provided")
        return v


class PredictResponse(BaseModel):
    rul: float
    status: str


class PredictionHistoryItem(BaseModel):
    timestamp: str
    rul: float
    status: str
    dataset: Optional[str] = None

