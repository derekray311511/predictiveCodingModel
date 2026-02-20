from dataclasses import dataclass
import math
from statistics import mean
from typing import Dict, List

import torch

from .pc_classifier import PredictiveCodingClassifier
from .vision_data import VisionDatasetSplit, iterate_supervised_batches


@dataclass(frozen=True)
class VisionPCConfig:
    hidden_dim: int = 64
    epochs: int = 20
    batch_size: int = 128
    inference_steps: int = 30
    inference_lr: float = 0.05
    learning_lr: float = 0.01
    label_error_weight: float = 2.0
    device: str = "cpu"


def train_pc_vision(
    dataset: VisionDatasetSplit, config: VisionPCConfig, seed: int
) -> Dict[str, object]:
    torch.manual_seed(seed)

    model = PredictiveCodingClassifier(
        input_dim=dataset.train_x.size(1),
        hidden_dim=config.hidden_dim,
        num_classes=len(dataset.class_names),
        seed=seed,
        device=config.device,
        label_error_weight=config.label_error_weight,
    )

    history: List[Dict[str, float]] = []
    for epoch in range(config.epochs):
        train_acc_batches: List[float] = []
        train_mse_batches: List[float] = []
        initial_energies: List[float] = []
        final_energies: List[float] = []

        for batch_x, batch_y in iterate_supervised_batches(
            x=dataset.train_x,
            y=dataset.train_y,
            batch_size=config.batch_size,
            shuffle=True,
            seed=seed + epoch,
        ):
            batch_x = batch_x.to(config.device)
            batch_y = batch_y.to(config.device)
            metrics = model.learning_step(
                x=batch_x,
                y=batch_y,
                inference_steps=config.inference_steps,
                inference_lr=config.inference_lr,
                learning_lr=config.learning_lr,
            )
            train_acc_batches.append(metrics["accuracy"])
            train_mse_batches.append(metrics["recon_mse"])
            initial_energies.append(metrics["initial_energy"])
            final_energies.append(metrics["final_energy"])

        val_metrics = model.evaluate(
            x=dataset.val_x,
            y=dataset.val_y,
            batch_size=config.batch_size,
            inference_steps=config.inference_steps,
            inference_lr=config.inference_lr,
        )
        energy_ratio = [
            f / i
            for i, f in zip(initial_energies, final_energies)
            if i > 0 and math.isfinite(i) and math.isfinite(f)
        ]

        history.append(
            {
                "epoch": epoch + 1,
                "train_accuracy": mean(train_acc_batches),
                "train_reconstruction_mse": mean(train_mse_batches),
                "val_accuracy": val_metrics["accuracy"],
                "val_reconstruction_mse": val_metrics["reconstruction_mse"],
                "mean_initial_energy": mean(initial_energies),
                "mean_final_energy": mean(final_energies),
                "mean_energy_ratio": mean(energy_ratio) if energy_ratio else float("nan"),
            }
        )

    test_metrics = model.evaluate(
        x=dataset.test_x,
        y=dataset.test_y,
        batch_size=config.batch_size,
        inference_steps=config.inference_steps,
        inference_lr=config.inference_lr,
    )
    return {
        "model": model,
        "history": history,
        "final_epoch": history[-1],
        "test_accuracy": test_metrics["accuracy"],
        "test_reconstruction_mse": test_metrics["reconstruction_mse"],
    }
