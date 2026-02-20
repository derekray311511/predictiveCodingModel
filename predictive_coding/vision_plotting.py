from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch


def save_reconstruction_examples(
    x_true: torch.Tensor,
    x_recon: torch.Tensor,
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    class_names: List[str],
    image_shape: Tuple[int, int],
    output_path: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    num_examples = x_true.size(0)
    fig, axes = plt.subplots(num_examples, 2, figsize=(6, 2.2 * num_examples))
    if num_examples == 1:
        axes = [axes]

    for i in range(num_examples):
        true_img = x_true[i].reshape(image_shape).cpu().numpy()
        recon_img = x_recon[i].reshape(image_shape).cpu().numpy()
        true_label = class_names[int(y_true[i].item())]
        pred_label = class_names[int(y_pred[i].item())]

        left_ax = axes[i][0]
        right_ax = axes[i][1]

        left_ax.imshow(true_img, cmap="gray")
        left_ax.set_title(f"Input | true: {true_label}")
        left_ax.axis("off")

        right_ax.imshow(recon_img, cmap="gray")
        right_ax.set_title(f"Reconstruction | pred: {pred_label}")
        right_ax.axis("off")

    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output
