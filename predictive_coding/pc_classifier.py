from typing import Dict, List, Tuple

import torch

from .vision_data import iterate_supervised_batches


class PredictiveCodingClassifier:
    """PC model for reconstruction + classification on image vectors."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        seed: int = 0,
        device: str = "cpu",
        weight_scale: float = 0.1,
        label_error_weight: float = 2.0,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.device = torch.device(device)
        self.label_error_weight = label_error_weight

        generator = torch.Generator().manual_seed(seed)
        self.W_x = weight_scale * torch.randn(
            input_dim, hidden_dim, generator=generator, device=self.device
        )
        self.W_y = weight_scale * torch.randn(
            num_classes, hidden_dim, generator=generator, device=self.device
        )

    def _one_hot(self, y: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(y, num_classes=self.num_classes).to(torch.float32)

    def infer_activities(
        self,
        x: torch.Tensor,
        y_target: torch.Tensor | None,
        inference_steps: int,
        inference_lr: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        with torch.no_grad():
            h = torch.zeros(x.size(0), self.hidden_dim, device=x.device, dtype=x.dtype)
            initial_energy = None

            for step in range(inference_steps):
                x_pred = h @ self.W_x.T
                err_x = x - x_pred
                dh = err_x @ self.W_x

                energy = 0.5 * err_x.square().sum(dim=1).mean()
                if y_target is not None:
                    y_pred = h @ self.W_y.T
                    err_y = y_target - y_pred
                    energy = energy + 0.5 * self.label_error_weight * err_y.square().sum(
                        dim=1
                    ).mean()
                    dh = dh + self.label_error_weight * (err_y @ self.W_y)

                if step == 0:
                    initial_energy = float(energy.item())

                h.add_(inference_lr * dh)

            x_pred = h @ self.W_x.T
            err_x = x - x_pred
            final_energy = 0.5 * err_x.square().sum(dim=1).mean()
            if y_target is not None:
                y_pred = h @ self.W_y.T
                err_y = y_target - y_pred
                final_energy = final_energy + 0.5 * self.label_error_weight * err_y.square().sum(
                    dim=1
                ).mean()

            return h, {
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
            h, energy = self.infer_activities(
                x=x,
                y_target=y_onehot,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
            )

            x_pred = h @ self.W_x.T
            y_pred = h @ self.W_y.T
            err_x = x - x_pred
            err_y = y_onehot - y_pred

            dW_x = (err_x.T @ h) / x.size(0)
            dW_y = self.label_error_weight * (err_y.T @ h) / x.size(0)
            self.W_x.add_(learning_lr * dW_x)
            self.W_y.add_(learning_lr * dW_y)

            predictions = y_pred.argmax(dim=1)
            accuracy = (predictions == y).to(torch.float32).mean().item()
            recon_mse = err_x.square().mean().item()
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
            h, _ = self.infer_activities(
                x=x,
                y_target=None,
                inference_steps=inference_steps,
                inference_lr=inference_lr,
            )
            x_pred = h @ self.W_x.T
            y_logits = h @ self.W_y.T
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
