from typing import Dict, List, Tuple

import torch

from .data import iterate_batches


class PredictiveCodingLinear:
    """Multi-layer linear predictive coding model."""

    def __init__(
        self,
        layer_dims: tuple[int, ...],
        seed: int = 0,
        device: str = "cpu",
        weight_scale: float = 0.1,
        top_prior_weight: float = 0.0,
    ) -> None:
        if len(layer_dims) < 2:
            raise ValueError("layer_dims must contain at least input and one hidden layer.")

        self.layer_dims = tuple(layer_dims)
        self.num_hidden_layers = len(layer_dims) - 1
        self.device = torch.device(device)
        self.top_prior_weight = top_prior_weight

        generator = torch.Generator().manual_seed(seed)
        self.weights: List[torch.Tensor] = []
        for low_dim, high_dim in zip(layer_dims[:-1], layer_dims[1:]):
            weight = weight_scale * torch.randn(
                low_dim, high_dim, generator=generator, dtype=torch.float32
            )
            weight = weight.to(self.device)
            self.weights.append(weight)

    def parameter_counts(self) -> List[int]:
        return [int(weight.numel()) for weight in self.weights]

    def total_parameters(self) -> int:
        return sum(self.parameter_counts())

    def _initialize_states(self, x: torch.Tensor) -> List[torch.Tensor]:
        states: List[torch.Tensor] = [x]
        for dim in self.layer_dims[1:]:
            states.append(torch.zeros(x.size(0), dim, device=x.device, dtype=x.dtype))
        return states

    def _compute_errors(self, states: List[torch.Tensor]) -> List[torch.Tensor]:
        errors: List[torch.Tensor] = []
        for layer_idx, weight in enumerate(self.weights):
            prediction = states[layer_idx + 1] @ weight.T
            errors.append(states[layer_idx] - prediction)
        return errors

    def _energy(self, errors: List[torch.Tensor], top_state: torch.Tensor) -> torch.Tensor:
        energy = torch.zeros(1, device=top_state.device, dtype=top_state.dtype)
        for error in errors:
            energy = energy + 0.5 * error.square().sum(dim=1).mean()
        if self.top_prior_weight > 0:
            energy = energy + 0.5 * self.top_prior_weight * top_state.square().sum(dim=1).mean()
        return energy.squeeze()

    def infer_activities(
        self,
        x: torch.Tensor,
        inference_steps: int,
        inference_lr: float,
        record_energy: bool = False,
    ) -> Tuple[List[torch.Tensor], List[float]]:
        with torch.no_grad():
            states = self._initialize_states(x)
            energy_trace: List[float] = []

            for _ in range(inference_steps):
                errors = self._compute_errors(states)
                if record_energy:
                    energy_trace.append(float(self._energy(errors, states[-1]).item()))

                next_states: List[torch.Tensor] = [states[0]]
                for hidden_idx in range(1, len(states)):
                    driving = errors[hidden_idx - 1] @ self.weights[hidden_idx - 1]
                    if hidden_idx < self.num_hidden_layers:
                        driving = driving - errors[hidden_idx]
                    if hidden_idx == self.num_hidden_layers and self.top_prior_weight > 0:
                        driving = driving - self.top_prior_weight * states[hidden_idx]
                    next_states.append(states[hidden_idx] + inference_lr * driving)
                states = next_states

            return states, energy_trace

    def learning_step(
        self,
        x: torch.Tensor,
        inference_steps: int,
        inference_lr: float,
        learning_lr: float,
    ) -> Tuple[float, float]:
        with torch.no_grad():
            states, energy_trace = self.infer_activities(
                x,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
                record_energy=True,
            )
            errors = self._compute_errors(states)

            batch_size = x.size(0)
            for layer_idx in range(self.num_hidden_layers):
                upper_state = states[layer_idx + 1]
                d_weight = (errors[layer_idx].T @ upper_state) / batch_size
                self.weights[layer_idx].add_(learning_lr * d_weight)

            initial_energy = energy_trace[0]
            final_energy = float(self._energy(errors, states[-1]).item())
            return initial_energy, final_energy

    def reconstruct(
        self, x: torch.Tensor, inference_steps: int, inference_lr: float
    ) -> torch.Tensor:
        with torch.no_grad():
            states, _ = self.infer_activities(
                x,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
                record_energy=False,
            )
            return states[1] @ self.weights[0].T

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

    def architecture_info(self) -> Dict[str, object]:
        return {
            "layer_dims": list(self.layer_dims),
            "parameter_counts": self.parameter_counts(),
            "total_parameters": self.total_parameters(),
        }
