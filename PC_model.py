from dataclasses import replace

from predictive_coding.config import ExperimentConfig
from predictive_coding.data import build_dataset
from predictive_coding.experiment import run_predictive_coding_training


def main() -> None:
    base = ExperimentConfig(num_seeds=1)
    data = replace(
        base.data,
        input_dim=base.model.pc_layer_dims[0],
        latent_dim=base.model.pc_layer_dims[-1],
    )
    config = replace(base, data=data)
    dataset = build_dataset(config.data, seed=config.seed)
    result = run_predictive_coding_training(
        dataset=dataset,
        layer_dims=config.model.pc_layer_dims,
        config=config.pc,
        seed=config.seed,
        device=config.device,
        show_progress=True,
        progress_desc="PC quick demo",
    )

    first_epoch = result["history"][0]
    last_epoch = result["history"][-1]

    print("Predictive Coding quick demo")
    print(f"Initial val MSE: {result['initial_val_mse']:.6f}")
    print(f"Epoch 1 val MSE:  {first_epoch['val_mse']:.6f}")
    print(f"Final val MSE:    {last_epoch['val_mse']:.6f}")
    print(f"Test MSE:         {result['test_mse']:.6f}")
    print(f"Energy ratio:     {last_epoch['mean_energy_ratio']:.6f} (final / initial)")
    print(f"Layer dims:       {result['architecture']['layer_dims']}")
    print(f"Param / layer:    {result['architecture']['parameter_counts']}")


if __name__ == "__main__":
    main()
