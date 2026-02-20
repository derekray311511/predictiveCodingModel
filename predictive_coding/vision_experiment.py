import math
from statistics import mean
from typing import Dict, List

import torch
from tqdm.auto import tqdm

from .config import VisionPCConfig
from .pc_classifier import PredictiveCodingClassifier
from .vision_augmentation import VisionAugmenter
from .vision_data import VisionDatasetSplit, iterate_supervised_batches


def train_pc_vision(
    dataset: VisionDatasetSplit,
    config: VisionPCConfig,
    seed: int,
    show_progress: bool = False,
    progress_desc: str | None = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)

    model = PredictiveCodingClassifier(
        input_dim=dataset.train_x.size(1),
        hidden_dims=config.hidden_dims,
        num_classes=len(dataset.class_names),
        seed=seed,
        device=config.device,
        label_error_weight=config.label_error_weight,
        top_prior_weight=config.top_prior_weight,
        activation=config.activation,
    )
    augmenter = VisionAugmenter(config=config.augmentation, image_shape=dataset.image_shape)

    history: List[Dict[str, float]] = []
    epoch_iter = range(config.epochs)
    if show_progress:
        epoch_iter = tqdm(
            epoch_iter,
            desc=progress_desc or "Vision PC",
            unit="epoch",
            leave=False,
        )

    for epoch in epoch_iter:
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
            batch_x = augmenter.augment_batch(batch_x)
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
        train_accuracy_epoch = mean(train_acc_batches)
        train_reconstruction_mse_epoch = mean(train_mse_batches)

        history.append(
            {
                "epoch": epoch + 1,
                "train_accuracy": train_accuracy_epoch,
                "train_reconstruction_mse": train_reconstruction_mse_epoch,
                "val_accuracy": val_metrics["accuracy"],
                "val_reconstruction_mse": val_metrics["reconstruction_mse"],
                "mean_initial_energy": mean(initial_energies),
                "mean_final_energy": mean(final_energies),
                "mean_energy_ratio": mean(energy_ratio) if energy_ratio else float("nan"),
            }
        )
        if show_progress and hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix(
                {
                    "train_acc": f"{train_accuracy_epoch * 100:.1f}%",
                    "val_acc": f"{val_metrics['accuracy'] * 100:.1f}%",
                    "val_mse": f"{val_metrics['reconstruction_mse']:.4f}",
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
        "architecture": model.parameter_counts(),
    }
