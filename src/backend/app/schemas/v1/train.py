from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TrainRequest(BaseModel):
    dataset: str = Field(default="FD001", pattern=r"FD00[1-4]")
    epochs: int = Field(default=50, ge=1, le=200)
    batch_size: int = Field(default=64, ge=16, le=512)
    clip_threshold: int = Field(default=125, ge=1)
    sequence_length: int = Field(default=50, ge=10, le=200)
    learning_rate: float = Field(default=1e-3, gt=0)


class TrainResponse(BaseModel):
    job_id: str
    status: str


class TrainStatusResponse(BaseModel):
    job_id: str
    status: str
    detail: Optional[str] = None

