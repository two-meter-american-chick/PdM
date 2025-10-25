from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration."""

    app_name: str = Field(default="RUL Prediction Service")
    debug: bool = Field(default=False)
    data_dir: Path = Field(default=Path("CMaps"))
    model_dir: Path = Field(default=Path("models"))
    active_model_file: Path = Field(default=Path("models/active_model.json"))
    job_store_path: Path = Field(default=Path("models/job_store.json"))
    prediction_history_path: Path = Field(default=Path("models/prediction_history.json"))
    sequence_length: int = Field(default=50)
    window_size: int = Field(default=5)
    clip_threshold: int = Field(default=125)
    warning_threshold: int = Field(default=40)
    critical_threshold: int = Field(default=20)
    default_dataset: str = Field(default="FD001")
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    redis_url: str | None = Field(default=None)

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.model_dir.mkdir(parents=True, exist_ok=True)
    return settings

