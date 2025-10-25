from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset

from app.data.pipeline import DatasetSplits
from app.training.model import CnnLstmModel


class SequenceDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(self, X: Any, y: Any) -> None:
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


@dataclass
class TrainingArtifacts:
    model_path: Path
    metrics_path: Path
    report_path: Path


def train_model(
    data: DatasetSplits,
    input_size: int,
    model_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    clip_grad_norm: Optional[float] = None,
    patience: int = 5,
) -> TrainingArtifacts:
    model_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CnnLstmModel(input_size=input_size).to(device)

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    train_dataset = SequenceDataset(data.X_train, data.y_train)
    val_dataset = SequenceDataset(data.X_val, data.y_val)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    metrics: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch).squeeze()
            loss = criterion(preds, y_batch)
            loss.backward()
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                preds = model(X_batch).squeeze()
                loss = criterion(preds, y_batch)
                val_losses.append(loss.item())

        train_loss = float(torch.sqrt(torch.tensor(train_losses).mean())) if train_losses else 0.0
        val_loss = float(torch.sqrt(torch.tensor(val_losses).mean())) if val_losses else 0.0
        scheduler.step(val_loss)

        metrics.append({"epoch": epoch, "train_rmse": train_loss, "val_rmse": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            torch.save(model.state_dict(), model_dir / "model.pt")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            break

    metrics_path = model_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    report_path = model_dir / "training_report.md"
    with report_path.open("w", encoding="utf-8") as fp:
        fp.write("# Training Report\n\n")
        fp.write(f"Date: {datetime.utcnow().isoformat()}Z\n\n")
        for entry in metrics:
            fp.write(
                f"Epoch {entry['epoch']}: train RMSE={entry['train_rmse']:.4f}, "
                f"val RMSE={entry['val_rmse']:.4f}\n"
            )

    return TrainingArtifacts(
        model_path=model_dir / "model.pt",
        metrics_path=metrics_path,
        report_path=report_path,
    )

