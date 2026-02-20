from predictive_coding.config import ExperimentConfig
from predictive_coding.data import build_dataset
from predictive_coding.experiment import run_predictive_coding_training


def main() -> None:
    config = ExperimentConfig(num_seeds=1)
    dataset = build_dataset(config.data, seed=config.seed)
    result = run_predictive_coding_training(
        dataset=dataset,
        hidden_dim=config.data.latent_dim,
        config=config.pc,
        seed=config.seed,
        device=config.device,
    )

    first_epoch = result["history"][0]
    last_epoch = result["history"][-1]

    print("Predictive Coding quick demo")
    print(f"Initial val MSE: {result['initial_val_mse']:.6f}")
    print(f"Epoch 1 val MSE:  {first_epoch['val_mse']:.6f}")
    print(f"Final val MSE:    {last_epoch['val_mse']:.6f}")
    print(f"Test MSE:         {result['test_mse']:.6f}")
    print(f"Energy ratio:     {last_epoch['mean_energy_ratio']:.6f} (final / initial)")


if __name__ == "__main__":
    main()
