import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict

from predictive_coding.config import ExperimentConfig
from predictive_coding.experiment import run_experiment
from predictive_coding.plotting import save_pc_energy_plot


def _dims_to_text(dims: tuple[int, ...]) -> str:
    return ",".join(str(value) for value in dims)


def _parse_dims(text: str) -> tuple[int, ...]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("Layer dims cannot be empty.")
    dims = tuple(int(item) for item in values)
    if any(value <= 0 for value in dims):
        raise ValueError("All layer dims must be positive integers.")
    return dims


def parse_args() -> argparse.Namespace:
    base = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Feasibility check for linear predictive coding."
    )
    parser.add_argument("--seed", type=int, default=base.seed)
    parser.add_argument("--num-seeds", type=int, default=base.num_seeds)
    parser.add_argument("--epochs", type=int, default=base.pc.epochs)
    parser.add_argument("--batch-size", type=int, default=base.pc.batch_size)
    parser.add_argument("--inference-steps", type=int, default=base.pc.inference_steps)
    parser.add_argument("--inference-lr", type=float, default=base.pc.inference_lr)
    parser.add_argument("--learning-lr", type=float, default=base.pc.learning_lr)
    parser.add_argument("--top-prior-weight", type=float, default=base.pc.top_prior_weight)
    parser.add_argument("--num-samples", type=int, default=base.data.num_samples)
    parser.add_argument("--noise-std", type=float, default=base.data.noise_std)
    parser.add_argument(
        "--data-latent-dim",
        type=int,
        default=None,
        help="Latent dimension of synthetic data generator. Default: last PC layer dim.",
    )
    parser.add_argument("--device", type=str, default=base.device)
    parser.add_argument(
        "--pc-layer-dims",
        type=str,
        default=_dims_to_text(base.model.pc_layer_dims),
        help="Comma-separated PC layer dims, e.g. 20,10,5",
    )
    parser.add_argument(
        "--ae-hidden-dims",
        type=str,
        default=_dims_to_text(base.model.ae_hidden_dims),
        help="Comma-separated AE encoder hidden dims, e.g. 10,5",
    )
    parser.add_argument("--output", type=str, default="results/experiment_summary.json")
    parser.add_argument(
        "--energy-plot",
        type=str,
        default="results/pc_energy_curve.png",
        help="Path to save epoch-energy curve plot; use empty string to disable.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> ExperimentConfig:
    base = ExperimentConfig()
    pc_layer_dims = _parse_dims(args.pc_layer_dims)
    ae_hidden_dims = _parse_dims(args.ae_hidden_dims)
    input_dim = pc_layer_dims[0]
    data_latent_dim = args.data_latent_dim if args.data_latent_dim is not None else pc_layer_dims[-1]

    data = replace(
        base.data,
        num_samples=args.num_samples,
        input_dim=input_dim,
        latent_dim=data_latent_dim,
        noise_std=args.noise_std,
    )
    model = replace(
        base.model,
        pc_layer_dims=pc_layer_dims,
        ae_hidden_dims=ae_hidden_dims,
    )
    pc = replace(
        base.pc,
        epochs=args.epochs,
        batch_size=args.batch_size,
        inference_steps=args.inference_steps,
        inference_lr=args.inference_lr,
        learning_lr=args.learning_lr,
        top_prior_weight=args.top_prior_weight,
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
        model=model,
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
    result = run_experiment(config, show_progress=not args.no_progress)
    print_summary(result["summary"])
    first_run = result["runs"][0]
    print(f"PC layer dims:         {first_run['pc']['architecture']['layer_dims']}")
    print(
        "PC params / layer:     "
        f"{first_run['pc']['architecture']['parameter_counts']}"
    )
    print(
        "AE hidden dims:        "
        f"{first_run['backprop_autoencoder']['hidden_dims']}"
    )
    print(
        "AE total parameters:   "
        f"{first_run['backprop_autoencoder']['total_parameters']}"
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved detailed report to: {output_path}")

    if args.energy_plot:
        plot_path = save_pc_energy_plot(result, args.energy_plot)
        print(f"Saved energy plot to: {plot_path}")


if __name__ == "__main__":
    main()
