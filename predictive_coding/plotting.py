from pathlib import Path
from statistics import mean
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _aggregate_energy_curves(runs: List[Dict[str, object]]) -> Dict[str, List[float]]:
    if not runs:
        return {"epochs": [], "mean_initial_energy": [], "mean_final_energy": []}

    epoch_count = len(runs[0]["pc"]["history"])
    epochs: List[int] = [i + 1 for i in range(epoch_count)]
    mean_initial_energy: List[float] = []
    mean_final_energy: List[float] = []

    for epoch_idx in range(epoch_count):
        initial_values = [run["pc"]["history"][epoch_idx]["mean_initial_energy"] for run in runs]
        final_values = [run["pc"]["history"][epoch_idx]["mean_final_energy"] for run in runs]
        mean_initial_energy.append(mean(initial_values))
        mean_final_energy.append(mean(final_values))

    return {
        "epochs": epochs,
        "mean_initial_energy": mean_initial_energy,
        "mean_final_energy": mean_final_energy,
    }


def save_pc_energy_plot(result: Dict[str, object], output_path: str) -> Path:
    curves = _aggregate_energy_curves(result["runs"])
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        curves["epochs"],
        curves["mean_initial_energy"],
        label="Initial energy (before inference)",
        linewidth=2,
    )
    ax.plot(
        curves["epochs"],
        curves["mean_final_energy"],
        label="Final energy (after inference)",
        linewidth=2,
    )
    ax.set_title("Predictive Coding Energy Curve Across Epochs")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Energy (0.5 * ||error||^2)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output
