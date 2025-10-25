from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

CONSTANT_SENSORS = ["s_1", "s_5", "s_6", "s_10", "s_16", "s_18", "s_19"]
SETTINGS_COLS = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLS = [f"s_{i}" for i in range(1, 27)]
INDEX_COLS = ["unit_number", "time_cycles"]


@dataclass
class DatasetSplits:
    X_train: np.ndarray
    X_val: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray


def load_dataset(path: Path, dataset: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_file = path / f"train_{dataset}.txt"
    test_file = path / f"test_{dataset}.txt"
    rul_file = path / f"RUL_{dataset}.txt"

    if not train_file.exists() or not test_file.exists() or not rul_file.exists():
        missing = [str(p) for p in (train_file, test_file, rul_file) if not p.exists()]
        raise FileNotFoundError(f"Missing dataset files: {', '.join(missing)}")

    col_names = INDEX_COLS + SETTINGS_COLS + SENSOR_COLS
    train_df = pd.read_csv(train_file, sep=r"\s+", header=None, names=col_names)
    test_df = pd.read_csv(test_file, sep=r"\s+", header=None, names=col_names)
    rul_df = pd.read_csv(rul_file, sep=r"\s+", header=None, names=["RUL"])

    return train_df, test_df, rul_df


def compute_rul(train_df: pd.DataFrame, clip_threshold: int) -> pd.DataFrame:
    max_cycles = train_df.groupby("unit_number")["time_cycles"].max().reset_index()
    max_cycles.columns = ["unit_number", "max_cycles"]
    merged = train_df.merge(max_cycles, on="unit_number", how="left")
    merged["RUL"] = merged["max_cycles"] - merged["time_cycles"]
    merged["RUL"] = merged["RUL"].clip(upper=clip_threshold)
    return merged.drop(columns=["max_cycles"])


def filter_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cols_to_drop = SETTINGS_COLS + CONSTANT_SENSORS
    return train_df.drop(columns=cols_to_drop), test_df.drop(columns=cols_to_drop)


def engineer_features(df: pd.DataFrame, window_size: int) -> pd.DataFrame:
    sensor_cols = [col for col in df.columns if col.startswith("s_")]
    result = df.copy()
    for col in sensor_cols:
        rolling = result.groupby("unit_number")[col].rolling(window_size, min_periods=1)
        result[f"{col}_mean"] = rolling.mean().reset_index(level=0, drop=True)
        result[f"{col}_std"] = rolling.std().reset_index(level=0, drop=True)
    return result.fillna(0)


def scale_features(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, RobustScaler, list[str]]:
    scaler = RobustScaler()
    feature_cols = [col for col in train_df.columns if col not in {"unit_number", "time_cycles", "RUL"}]
    train_df = train_df.copy()
    test_df = test_df.copy()
    train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])
    test_df[feature_cols] = scaler.transform(test_df[feature_cols])
    return train_df, test_df, scaler, feature_cols


def create_sequences(df: pd.DataFrame, sequence_length: int) -> Tuple[np.ndarray, np.ndarray]:
    feature_cols = [col for col in df.columns if col not in {"unit_number", "time_cycles", "RUL"}]
    sequences: list[np.ndarray] = []
    labels: list[float] = []
    for unit_id, unit_df in df.groupby("unit_number"):
        features = unit_df[feature_cols].values
        target = unit_df["RUL"].values
        for start_idx in range(len(unit_df) - sequence_length + 1):
            end_idx = start_idx + sequence_length
            sequences.append(features[start_idx:end_idx])
            labels.append(target[end_idx - 1])
    return np.array(sequences), np.array(labels)


def train_val_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42) -> DatasetSplits:
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return DatasetSplits(X_train=X_train, X_val=X_val, y_train=y_train, y_val=y_val)


def preprocess_dataset(
    data_dir: Path,
    dataset: str,
    clip_threshold: int,
    sequence_length: int,
    window_size: int = 5,
) -> Tuple[DatasetSplits, pd.DataFrame, pd.DataFrame, RobustScaler, list[str]]:
    train_df, test_df, rul_df = load_dataset(data_dir, dataset)
    train_df = compute_rul(train_df, clip_threshold)
    train_filtered, test_filtered = filter_features(train_df, test_df)
    train_engineered = engineer_features(train_filtered, window_size)
    test_engineered = engineer_features(test_filtered, window_size)
    train_scaled, test_scaled, scaler, feature_cols = scale_features(train_engineered, test_engineered)
    X, y = create_sequences(train_scaled, sequence_length)
    splits = train_val_split(X, y)
    return splits, test_scaled, rul_df, scaler, feature_cols


def build_inference_sequence(
    rows: Iterable[dict[str, float]],
    scaler: RobustScaler,
    feature_cols: list[str],
    sequence_length: int,
    window_size: int = 5,
) -> np.ndarray:
    df = pd.DataFrame(rows)
    if "unit_number" not in df.columns:
        df.insert(0, "unit_number", 1)
    if "time_cycles" not in df.columns:
        raise ValueError("Column 'time_cycles' is required for inference data")
    df = df.sort_values(by="time_cycles")
    required_cols = set(INDEX_COLS + SETTINGS_COLS + SENSOR_COLS)
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for inference: {', '.join(sorted(missing))}")

    filtered_df, _ = filter_features(df, df.copy())
    engineered_df = engineer_features(filtered_df, window_size)
    engineered_df = engineered_df.fillna(0)

    feature_frame = engineered_df[feature_cols]
    transformed = scaler.transform(feature_frame)

    if len(transformed) >= sequence_length:
        seq = transformed[-sequence_length:]
    else:
        padding = np.zeros((sequence_length - len(transformed), transformed.shape[1]))
        seq = np.vstack((padding, transformed))

    return seq.astype(np.float32)

