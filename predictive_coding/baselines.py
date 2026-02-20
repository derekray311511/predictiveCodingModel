from typing import Dict, List, Tuple

import torch
from torch import nn
from tqdm.auto import tqdm

from .config import BaselineConfig
from .data import DatasetSplit, iterate_batches


class LinearAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: tuple[int, ...]) -> None:
        super().__init__()
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one layer size.")

        encoder_dims = [input_dim, *hidden_dims]
        decoder_dims = list(reversed(encoder_dims))

        self.encoder_layers = nn.ModuleList(
            [
                nn.Linear(encoder_dims[idx], encoder_dims[idx + 1], bias=False)
                for idx in range(len(encoder_dims) - 1)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                nn.Linear(decoder_dims[idx], decoder_dims[idx + 1], bias=False)
                for idx in range(len(decoder_dims) - 1)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x
        for layer in self.encoder_layers:
            z = layer(z)
        for layer in self.decoder_layers:
            z = layer(z)
        return z

    def parameter_counts(self) -> Dict[str, List[int]]:
        return {
            "encoder": [int(layer.weight.numel()) for layer in self.encoder_layers],
            "decoder": [int(layer.weight.numel()) for layer in self.decoder_layers],
        }


def _evaluate_autoencoder_mse(
    model: nn.Module, data: torch.Tensor, batch_size: int, device: torch.device
) -> float:
    model.eval()
    squared_error_sum = 0.0
    element_count = 0
    with torch.no_grad():
        for batch in iterate_batches(data, batch_size=batch_size, shuffle=False, seed=0):
            batch = batch.to(device)
            reconstruction = model(batch)
            squared_error_sum += float((batch - reconstruction).square().sum().item())
            element_count += int(batch.numel())
    return squared_error_sum / element_count


def train_backprop_autoencoder(
    dataset: DatasetSplit,
    hidden_dims: tuple[int, ...],
    config: BaselineConfig,
    seed: int,
    device: str,
    show_progress: bool = False,
    progress_desc: str | None = None,
) -> Dict[str, object]:
    torch.manual_seed(seed)
    model = LinearAutoencoder(dataset.train.size(1), hidden_dims).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.MSELoss()

    initial_val_mse = _evaluate_autoencoder_mse(
        model, dataset.val, batch_size=config.batch_size, device=torch.device(device)
    )
    history: List[Dict[str, float]] = []

    epoch_iter = range(config.epochs)
    if show_progress:
        epoch_iter = tqdm(
            epoch_iter,
            desc=progress_desc or "Backprop AE",
            unit="epoch",
            leave=False,
        )

    for epoch in epoch_iter:
        model.train()
        for batch in iterate_batches(
            dataset.train,
            batch_size=config.batch_size,
            shuffle=True,
            seed=seed + epoch,
        ):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()

        train_mse = _evaluate_autoencoder_mse(
            model, dataset.train, batch_size=config.batch_size, device=torch.device(device)
        )
        val_mse = _evaluate_autoencoder_mse(
            model, dataset.val, batch_size=config.batch_size, device=torch.device(device)
        )
        history.append({"epoch": epoch + 1, "train_mse": train_mse, "val_mse": val_mse})
        if show_progress and hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix({"val_mse": f"{val_mse:.4f}"})

    test_mse = _evaluate_autoencoder_mse(
        model, dataset.test, batch_size=config.batch_size, device=torch.device(device)
    )
    final_val_mse = history[-1]["val_mse"] if history else initial_val_mse

    param_counts = model.parameter_counts()
    return {
        "initial_val_mse": initial_val_mse,
        "test_mse": test_mse,
        "history": history,
        "val_mse_improved": final_val_mse < initial_val_mse,
        "hidden_dims": list(hidden_dims),
        "parameter_counts": param_counts,
        "total_parameters": sum(param_counts["encoder"]) + sum(param_counts["decoder"]),
    }


def pca_reconstruction_mse(train_data: torch.Tensor, eval_data: torch.Tensor, k: int) -> float:
    centered_train = train_data - train_data.mean(dim=0, keepdim=True)
    _, _, right_vectors = torch.linalg.svd(centered_train, full_matrices=False)
    components = right_vectors[:k].T

    mean = train_data.mean(dim=0, keepdim=True)
    centered_eval = eval_data - mean
    reconstruction = (centered_eval @ components) @ components.T + mean
    return float((eval_data - reconstruction).square().mean().item())
