import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from predictive_coding.config import VisionAugmentationConfig, VisionPCConfig
from predictive_coding.vision_data import load_vision_dataset
from predictive_coding.vision_experiment import train_pc_vision
from predictive_coding.vision_plotting import save_reconstruction_examples


def _dims_to_text(dims: tuple[int, ...]) -> str:
    return ",".join(str(value) for value in dims)


def _parse_dims(text: str) -> tuple[int, ...]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("hidden_dims cannot be empty.")
    dims = tuple(int(item) for item in values)
    if any(value <= 0 for value in dims):
        raise ValueError("All hidden dims must be positive integers.")
    return dims


def parse_args() -> argparse.Namespace:
    base = VisionPCConfig()
    parser = argparse.ArgumentParser(
        description="Predictive Coding classification + reconstruction on vision datasets."
    )
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion_mnist"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-limit", type=int, default=12000)
    parser.add_argument("--test-limit", type=int, default=2000)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--hidden-dims",
        type=str,
        default=_dims_to_text(base.hidden_dims),
        help="Comma-separated hidden layer dims, e.g. 128,64",
    )
    parser.add_argument(
        "--activation",
        type=str,
        choices=["linear", "relu", "softplus"],
        default=base.activation,
        help="Latent activation used in PC inference and weight updates.",
    )
    parser.add_argument("--epochs", type=int, default=base.epochs)
    parser.add_argument("--batch-size", type=int, default=base.batch_size)
    parser.add_argument("--inference-steps", type=int, default=base.inference_steps)
    parser.add_argument("--inference-lr", type=float, default=base.inference_lr)
    parser.add_argument("--learning-lr", type=float, default=base.learning_lr)
    parser.add_argument("--label-error-weight", type=float, default=base.label_error_weight)
    parser.add_argument("--top-prior-weight", type=float, default=base.top_prior_weight)
    parser.add_argument("--device", type=str, default=base.device)
    parser.add_argument(
        "--aug-enable",
        action=argparse.BooleanOptionalAction,
        default=base.augmentation.enabled,
        help="Enable/disable data augmentation on training batches.",
    )
    parser.add_argument(
        "--aug-rotation-degrees",
        type=float,
        default=base.augmentation.rotation_degrees,
        help="Random rotation degrees for augmentation.",
    )
    parser.add_argument(
        "--aug-translation",
        type=float,
        default=base.augmentation.translation,
        help="Random translation ratio (0~1) for augmentation.",
    )
    parser.add_argument(
        "--aug-scale-min",
        type=float,
        default=base.augmentation.scale_min,
        help="Minimum random scale for augmentation.",
    )
    parser.add_argument(
        "--aug-scale-max",
        type=float,
        default=base.augmentation.scale_max,
        help="Maximum random scale for augmentation.",
    )
    parser.add_argument(
        "--aug-erasing-prob",
        type=float,
        default=base.augmentation.erasing_prob,
        help="Random erasing probability.",
    )
    parser.add_argument(
        "--aug-noise-std",
        type=float,
        default=base.augmentation.noise_std,
        help="Gaussian noise std added after augmentation.",
    )
    parser.add_argument("--num-visualize", type=int, default=8)
    parser.add_argument("--output", type=str, default="results/vision_pc_summary.json")
    parser.add_argument(
        "--viz-output",
        type=str,
        default="results/vision_reconstruction_examples.png",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = load_vision_dataset(
        name=args.dataset,
        root=args.data_dir,
        seed=args.seed,
        train_limit=args.train_limit,
        test_limit=args.test_limit,
        val_ratio=args.val_ratio,
    )

    base_config = VisionPCConfig()
    augmentation = VisionAugmentationConfig(
        enabled=args.aug_enable,
        rotation_degrees=args.aug_rotation_degrees,
        translation=args.aug_translation,
        scale_min=args.aug_scale_min,
        scale_max=args.aug_scale_max,
        erasing_prob=args.aug_erasing_prob,
        noise_std=args.aug_noise_std,
    )
    config = replace(
        base_config,
        hidden_dims=_parse_dims(args.hidden_dims),
        activation=args.activation,
        epochs=args.epochs,
        batch_size=args.batch_size,
        inference_steps=args.inference_steps,
        inference_lr=args.inference_lr,
        learning_lr=args.learning_lr,
        label_error_weight=args.label_error_weight,
        top_prior_weight=args.top_prior_weight,
        device=args.device,
        augmentation=augmentation,
    )
    result = train_pc_vision(
        dataset=dataset,
        config=config,
        seed=args.seed,
        show_progress=not args.no_progress,
    )
    model = result["model"]

    print("=== Vision PC Summary ===")
    print(f"Dataset:                {args.dataset}")
    print(f"Test accuracy:          {result['test_accuracy'] * 100:.2f}%")
    print(f"Test reconstruction MSE:{result['test_reconstruction_mse']:.6f}")
    print(f"Final energy ratio:     {result['final_epoch']['mean_energy_ratio']:.6f}")
    print(f"Hidden dims:            {list(config.hidden_dims)}")
    print(f"Activation:             {config.activation}")
    print(f"Param counts:           {result['architecture']}")
    print(f"Augmentation:           {config.augmentation}")

    num_viz = min(args.num_visualize, dataset.test_x.size(0))
    sample_x = dataset.test_x[:num_viz].to(args.device)
    sample_y = dataset.test_y[:num_viz].to(args.device)

    with torch.no_grad():
        recon_x, y_logits = model.reconstruct_and_predict(
            x=sample_x,
            inference_steps=config.inference_steps,
            inference_lr=config.inference_lr,
        )
        pred_y = y_logits.argmax(dim=1)

    image_path = save_reconstruction_examples(
        x_true=sample_x.cpu(),
        x_recon=recon_x.cpu(),
        y_true=sample_y.cpu(),
        y_pred=pred_y.cpu(),
        class_names=dataset.class_names,
        image_shape=dataset.image_shape,
        output_path=args.viz_output,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        "dataset": args.dataset,
        "config": {
            "seed": args.seed,
            "train_limit": args.train_limit,
            "test_limit": args.test_limit,
            "val_ratio": args.val_ratio,
            "hidden_dims": list(config.hidden_dims),
            "activation": config.activation,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "inference_steps": args.inference_steps,
            "inference_lr": args.inference_lr,
            "learning_lr": args.learning_lr,
            "label_error_weight": args.label_error_weight,
            "top_prior_weight": args.top_prior_weight,
            "device": args.device,
            "augmentation": {
                "enabled": config.augmentation.enabled,
                "rotation_degrees": config.augmentation.rotation_degrees,
                "translation": config.augmentation.translation,
                "scale_min": config.augmentation.scale_min,
                "scale_max": config.augmentation.scale_max,
                "erasing_prob": config.augmentation.erasing_prob,
                "noise_std": config.augmentation.noise_std,
            },
        },
        "history": result["history"],
        "final_epoch": result["final_epoch"],
        "test_accuracy": result["test_accuracy"],
        "test_reconstruction_mse": result["test_reconstruction_mse"],
        "architecture": result["architecture"],
        "visualization_path": str(image_path),
    }
    output_path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")

    print(f"Saved summary to:       {output_path}")
    print(f"Saved visualization to: {image_path}")


if __name__ == "__main__":
    main()
