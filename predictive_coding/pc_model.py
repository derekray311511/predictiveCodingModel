from typing import List, Tuple

import torch

from .data import iterate_batches


class PredictiveCodingLinear:
    """Linear predictive coding model with local activity and weight updates."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        seed: int = 0,
        device: str = "cpu",
        weight_scale: float = 0.1,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.device = torch.device(device)

        generator = torch.Generator().manual_seed(seed)
        self.W = weight_scale * torch.randn(
            input_dim, hidden_dim, generator=generator, device=self.device
        )

    def infer_activities(
        self,
        x: torch.Tensor,
        inference_steps: int,
        inference_lr: float,
        record_energy: bool = False,
    ) -> Tuple[torch.Tensor, List[float]]:
        with torch.no_grad():
            h = torch.zeros(
                x.size(0),
                self.hidden_dim,
                device=x.device,
                dtype=x.dtype,
            )
            energy_trace: List[float] = []

            for _ in range(inference_steps):
                prediction = h @ self.W.T
                error = x - prediction
                if record_energy:
                    energy = 0.5 * error.square().sum(dim=1).mean()
                    energy_trace.append(float(energy.item()))
                h.add_(inference_lr * (error @ self.W))

            return h, energy_trace

    def learning_step(
        self,
        x: torch.Tensor,
        inference_steps: int,
        inference_lr: float,
        learning_lr: float,
    ) -> Tuple[float, float]:
        with torch.no_grad():
            h, energy_trace = self.infer_activities(
                x,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
                record_energy=True,
            )
            prediction = h @ self.W.T
            error = x - prediction

            dW = (error.T @ h) / x.size(0)
            self.W.add_(learning_lr * dW)

            initial_energy = energy_trace[0]
            final_energy = float((0.5 * error.square().sum(dim=1).mean()).item())
            return initial_energy, final_energy

    def reconstruct(
        self, x: torch.Tensor, inference_steps: int, inference_lr: float
    ) -> torch.Tensor:
        with torch.no_grad():
            h, _ = self.infer_activities(
                x,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
                record_energy=False,
            )
            return h @ self.W.T

    def reconstruction_mse(
        self, data: torch.Tensor, batch_size: int, inference_steps: int, inference_lr: float
    ) -> float:
        with torch.no_grad():
            squared_error_sum = 0.0
            element_count = 0
            for batch in iterate_batches(data, batch_size=batch_size, shuffle=False, seed=0):
                batch = batch.to(self.device)
                reconstruction = self.reconstruct(
                    batch, inference_steps=inference_steps, inference_lr=inference_lr
                )
                squared_error_sum += float((batch - reconstruction).square().sum().item())
                element_count += int(batch.numel())

        return squared_error_sum / element_count
