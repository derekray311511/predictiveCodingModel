import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

from predictive_coding.config import ExperimentConfig
from predictive_coding.experiment import run_experiment
from predictive_coding.plotting import save_pc_energy_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Feasibility check for linear predictive coding."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--inference-steps", type=int, default=30)
    parser.add_argument("--inference-lr", type=float, default=0.05)
    parser.add_argument("--learning-lr", type=float, default=0.01)
    parser.add_argument("--num-samples", type=int, default=2400)
    parser.add_argument("--input-dim", type=int, default=20)
    parser.add_argument("--latent-dim", type=int, default=5)
    parser.add_argument("--noise-std", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output", type=str, default="results/experiment_summary.json")
    parser.add_argument(
        "--energy-plot",
        type=str,
        default="results/pc_energy_curve.png",
        help="Path to save epoch-energy curve plot; use empty string to disable.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    base = ExperimentConfig()
    data = replace(
        base.data,
        num_samples=args.num_samples,
        input_dim=args.input_dim,
        latent_dim=args.latent_dim,
        noise_std=args.noise_std,
    )
    pc = replace(
        base.pc,
        epochs=args.epochs,
        batch_size=args.batch_size,
        inference_steps=args.inference_steps,
        inference_lr=args.inference_lr,
        learning_lr=args.learning_lr,
    )
    baseline = replace(
        base.baseline,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    return replace(
        base,
        seed=args.seed,
        num_seeds=args.num_seeds,
        device=args.device,
        data=data,
        pc=pc,
        baseline=baseline,
    )


def print_summary(summary: Dict[str, Any]) -> None:
    print("=== Predictive Coding Feasibility Summary ===")
    print(
        "PC test MSE:          "
        f"{summary['pc_test_mse_mean']:.6f} +- {summary['pc_test_mse_std']:.6f}"
    )
    print(
        "Backprop AE test MSE: "
        f"{summary['backprop_test_mse_mean']:.6f} +- {summary['backprop_test_mse_std']:.6f}"
    )
    print(
        "PCA test MSE:         "
        f"{summary['pca_test_mse_mean']:.6f} +- {summary['pca_test_mse_std']:.6f}"
    )
    print(
        "PC energy ratio:      "
        f"{summary['pc_energy_ratio_mean']:.6f} +- {summary['pc_energy_ratio_std']:.6f}"
    )
    print(f"PC val improve rate:  {summary['pc_val_improvement_rate'] * 100:.1f}%")
    print(
        "Backprop improve rate:"
        f" {summary['backprop_val_improvement_rate'] * 100:.1f}%"
    )


def main() -> None:
    args = parse_args()
    config = build_config(args)
    result = run_experiment(config)
    print_summary(result["summary"])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved detailed report to: {output_path}")

    if args.energy_plot:
        plot_path = save_pc_energy_plot(result, args.energy_plot)
        print(f"Saved energy plot to: {plot_path}")


if __name__ == "__main__":
    main()
