from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from .vision_data import iterate_supervised_batches


class PredictiveCodingClassifier:
    """Multi-layer PC model for reconstruction + classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...],
        num_classes: int,
        seed: int = 0,
        device: str = "cpu",
        weight_scale: float = 0.1,
        label_error_weight: float = 2.0,
        top_prior_weight: float = 0.0,
        activation: str = "softplus",
    ) -> None:
        if len(hidden_dims) == 0:
            raise ValueError("hidden_dims must contain at least one layer size.")

        activation_lower = activation.lower()
        if activation_lower not in {"linear", "relu", "softplus"}:
            raise ValueError("activation must be one of: linear, relu, softplus.")

        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.label_error_weight = label_error_weight
        self.top_prior_weight = top_prior_weight
        self.activation = activation_lower

        self.layer_dims = (input_dim, *self.hidden_dims)
        self.num_hidden_layers = len(self.hidden_dims)

        generator = torch.Generator().manual_seed(seed)
        self.W_x: List[torch.Tensor] = []
        for low_dim, high_dim in zip(self.layer_dims[:-1], self.layer_dims[1:]):
            weight = weight_scale * torch.randn(
                low_dim, high_dim, generator=generator, dtype=torch.float32
            )
            self.W_x.append(weight.to(self.device))

        top_dim = self.layer_dims[-1]
        self.W_y = weight_scale * torch.randn(
            num_classes, top_dim, generator=generator, dtype=torch.float32
        )
        self.W_y = self.W_y.to(self.device)

    def parameter_counts(self) -> Dict[str, object]:
        x_counts = [int(weight.numel()) for weight in self.W_x]
        y_count = int(self.W_y.numel())
        return {
            "x_path": x_counts,
            "y_head": y_count,
            "total": sum(x_counts) + y_count,
            "layer_dims": list(self.layer_dims),
        }

    def _one_hot(self, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(y, num_classes=self.num_classes).to(torch.float32)

    def _initialize_states(self, x: torch.Tensor) -> List[torch.Tensor]:
        states: List[torch.Tensor] = [x]
        for dim in self.hidden_dims:
            states.append(torch.zeros(x.size(0), dim, device=x.device, dtype=x.dtype))
        return states

    def _apply_activation(self, state: torch.Tensor) -> torch.Tensor:
        if self.activation == "linear":
            return state
        if self.activation == "relu":
            return torch.relu(state)
        return F.softplus(state)

    def _activation_derivative(self, state: torch.Tensor) -> torch.Tensor:
        if self.activation == "linear":
            return torch.ones_like(state)
        if self.activation == "relu":
            # Use a valid subgradient at 0 to avoid stalled inference from zero init.
            return (state >= 0).to(state.dtype)
        return torch.sigmoid(state)

    def _compute_x_errors(self, states: List[torch.Tensor]) -> List[torch.Tensor]:
        errors: List[torch.Tensor] = []
        for layer_idx, weight in enumerate(self.W_x):
            prediction = self._apply_activation(states[layer_idx + 1]) @ weight.T
            errors.append(states[layer_idx] - prediction)
        return errors

    def infer_activities(
        self,
        x: torch.Tensor,
        y_target: torch.Tensor | None,
        inference_steps: int,
        inference_lr: float,
    ) -> Tuple[List[torch.Tensor], Dict[str, float]]:
        with torch.no_grad():
            states = self._initialize_states(x)
            initial_energy = None

            for step in range(inference_steps):
                x_errors = self._compute_x_errors(states)
                top_state = states[-1]
                y_error = None

                energy = torch.zeros(1, device=x.device, dtype=x.dtype)
                for err in x_errors:
                    energy = energy + 0.5 * err.square().sum(dim=1).mean()

                if y_target is not None:
                    y_prediction = self._apply_activation(top_state) @ self.W_y.T
                    y_error = y_target - y_prediction
                    energy = energy + 0.5 * self.label_error_weight * y_error.square().sum(
                        dim=1
                    ).mean()
                if self.top_prior_weight > 0:
                    energy = energy + 0.5 * self.top_prior_weight * top_state.square().sum(
                        dim=1
                    ).mean()

                if step == 0:
                    initial_energy = float(energy.item())

                next_states: List[torch.Tensor] = [states[0]]
                for hidden_idx in range(1, len(states)):
                    state = states[hidden_idx]
                    act_grad = self._activation_derivative(state)
                    driving = (x_errors[hidden_idx - 1] @ self.W_x[hidden_idx - 1]) * act_grad
                    if hidden_idx < self.num_hidden_layers:
                        driving = driving - x_errors[hidden_idx]
                    else:
                        if y_error is not None:
                            driving = (
                                driving
                                + self.label_error_weight * (y_error @ self.W_y) * act_grad
                            )
                        if self.top_prior_weight > 0:
                            driving = driving - self.top_prior_weight * state
                    next_states.append(state + inference_lr * driving)
                states = next_states

            x_errors = self._compute_x_errors(states)
            top_state = states[-1]
            final_energy = torch.zeros(1, device=x.device, dtype=x.dtype)
            for err in x_errors:
                final_energy = final_energy + 0.5 * err.square().sum(dim=1).mean()
            if y_target is not None:
                y_error = y_target - (self._apply_activation(top_state) @ self.W_y.T)
                final_energy = final_energy + 0.5 * self.label_error_weight * y_error.square().sum(
                    dim=1
                ).mean()
            if self.top_prior_weight > 0:
                final_energy = final_energy + 0.5 * self.top_prior_weight * top_state.square().sum(
                    dim=1
                ).mean()

            return states, {
                "initial_energy": initial_energy if initial_energy is not None else float("nan"),
                "final_energy": float(final_energy.item()),
            }

    def learning_step(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        inference_steps: int,
        inference_lr: float,
        learning_lr: float,
    ) -> Dict[str, float]:
        with torch.no_grad():
            y_onehot = self._one_hot(y).to(x.device)
            states, energy = self.infer_activities(
                x=x,
                y_target=y_onehot,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
            )

            x_errors = self._compute_x_errors(states)
            y_pred = self._apply_activation(states[-1]) @ self.W_y.T
            y_error = y_onehot - y_pred

            batch_size = x.size(0)
            for layer_idx in range(self.num_hidden_layers):
                upper_state = self._apply_activation(states[layer_idx + 1])
                d_weight = (x_errors[layer_idx].T @ upper_state) / batch_size
                self.W_x[layer_idx].add_(learning_lr * d_weight)

            dW_y = (
                self.label_error_weight * (y_error.T @ self._apply_activation(states[-1]))
            ) / batch_size
            self.W_y.add_(learning_lr * dW_y)

            predictions = y_pred.argmax(dim=1)
            accuracy = (predictions == y).to(torch.float32).mean().item()
            recon_mse = x_errors[0].square().mean().item()
            return {
                "initial_energy": energy["initial_energy"],
                "final_energy": energy["final_energy"],
                "accuracy": float(accuracy),
                "recon_mse": float(recon_mse),
            }

    def reconstruct_and_predict(
        self, x: torch.Tensor, inference_steps: int, inference_lr: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            states, _ = self.infer_activities(
                x=x,
                y_target=None,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
            )
            x_pred = self._apply_activation(states[1]) @ self.W_x[0].T
            y_logits = self._apply_activation(states[-1]) @ self.W_y.T
            return x_pred, y_logits

    def evaluate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        batch_size: int,
        inference_steps: int,
        inference_lr: float,
    ) -> Dict[str, float]:
        with torch.no_grad():
            total_correct = 0
            total_samples = 0
            squared_error_sum = 0.0
            element_count = 0

            for batch_x, batch_y in iterate_supervised_batches(
                x=x, y=y, batch_size=batch_size, shuffle=False, seed=0
            ):
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                x_pred, y_logits = self.reconstruct_and_predict(
                    batch_x,
                    inference_steps=inference_steps,
                    inference_lr=inference_lr,
                )
                pred = y_logits.argmax(dim=1)
                total_correct += int((pred == batch_y).sum().item())
                total_samples += int(batch_y.size(0))
                squared_error_sum += float((batch_x - x_pred).square().sum().item())
                element_count += int(batch_x.numel())

            return {
                "accuracy": total_correct / max(total_samples, 1),
                "reconstruction_mse": squared_error_sum / max(element_count, 1),
            }
