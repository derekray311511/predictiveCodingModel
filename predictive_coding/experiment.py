from dataclasses import asdict
from statistics import mean, pstdev
from typing import Dict, List

from .baselines import pca_reconstruction_mse, train_backprop_autoencoder
from .config import ExperimentConfig, PCTrainingConfig
from .data import DatasetSplit, build_dataset, iterate_batches, set_seed
from .pc_model import PredictiveCodingLinear


def run_predictive_coding_training(
    dataset: DatasetSplit,
    hidden_dim: int,
    config: PCTrainingConfig,
    seed: int,
    device: str,
) -> Dict[str, object]:
    set_seed(seed)
    model = PredictiveCodingLinear(
        input_dim=dataset.train.size(1),
        hidden_dim=hidden_dim,
        seed=seed,
        device=device,
    )

    initial_train_mse = model.reconstruction_mse(
        dataset.train,
        batch_size=config.batch_size,
        inference_steps=config.inference_steps,
        inference_lr=config.inference_lr,
    )
    initial_val_mse = model.reconstruction_mse(
        dataset.val,
        batch_size=config.batch_size,
        inference_steps=config.inference_steps,
        inference_lr=config.inference_lr,
    )

    history: List[Dict[str, float]] = []
    for epoch in range(config.epochs):
        energy_ratios: List[float] = []
        initial_energies: List[float] = []
        final_energies: List[float] = []
        for batch in iterate_batches(
            dataset.train,
            batch_size=config.batch_size,
            shuffle=True,
            seed=seed + epoch,
        ):
            batch = batch.to(device)
            initial_energy, final_energy = model.learning_step(
                batch,
                inference_steps=config.inference_steps,
                inference_lr=config.inference_lr,
                learning_lr=config.learning_lr,
            )
            initial_energies.append(initial_energy)
            final_energies.append(final_energy)
            if initial_energy > 0:
                energy_ratios.append(final_energy / initial_energy)

        train_mse = model.reconstruction_mse(
            dataset.train,
            batch_size=config.batch_size,
            inference_steps=config.inference_steps,
            inference_lr=config.inference_lr,
        )
        val_mse = model.reconstruction_mse(
            dataset.val,
            batch_size=config.batch_size,
            inference_steps=config.inference_steps,
            inference_lr=config.inference_lr,
        )
        mean_initial_energy = mean(initial_energies) if initial_energies else float("nan")
        mean_final_energy = mean(final_energies) if final_energies else float("nan")
        mean_energy_ratio = mean(energy_ratios) if energy_ratios else float("nan")
        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": train_mse,
                "val_mse": val_mse,
                "mean_initial_energy": mean_initial_energy,
                "mean_final_energy": mean_final_energy,
                "mean_energy_ratio": mean_energy_ratio,
            }
        )

    test_mse = model.reconstruction_mse(
        dataset.test,
        batch_size=config.batch_size,
        inference_steps=config.inference_steps,
        inference_lr=config.inference_lr,
    )
    final_epoch = history[-1] if history else {}
    final_val_mse = final_epoch.get("val_mse", initial_val_mse)

    return {
        "initial_train_mse": initial_train_mse,
        "initial_val_mse": initial_val_mse,
        "test_mse": test_mse,
        "history": history,
        "final_epoch": final_epoch,
        "val_mse_improved": final_val_mse < initial_val_mse,
    }


def _run_single_seed(config: ExperimentConfig, run_seed: int) -> Dict[str, object]:
    dataset = build_dataset(config.data, seed=run_seed)

    pc_result = run_predictive_coding_training(
        dataset=dataset,
        hidden_dim=config.data.latent_dim,
        config=config.pc,
        seed=run_seed,
        device=config.device,
    )
    backprop_result = train_backprop_autoencoder(
        dataset=dataset,
        hidden_dim=config.data.latent_dim,
        config=config.baseline,
        seed=run_seed + 1000,
        device=config.device,
    )
    pca_test_mse = pca_reconstruction_mse(
        train_data=dataset.train,
        eval_data=dataset.test,
        k=config.data.latent_dim,
    )

    return {
        "seed": run_seed,
        "pc": pc_result,
        "backprop_autoencoder": backprop_result,
        "pca_test_mse": pca_test_mse,
    }


def _mean_and_std(values: List[float]) -> Dict[str, float]:
    if len(values) == 1:
        return {"mean": values[0], "std": 0.0}
    return {"mean": mean(values), "std": pstdev(values)}


def _summarize_runs(runs: List[Dict[str, object]]) -> Dict[str, float]:
    pc_test = [run["pc"]["test_mse"] for run in runs]
    backprop_test = [run["backprop_autoencoder"]["test_mse"] for run in runs]
    pca_test = [run["pca_test_mse"] for run in runs]
    energy_ratio = [
        run["pc"]["final_epoch"]["mean_energy_ratio"]
        for run in runs
        if run["pc"]["final_epoch"]
    ]

    pc_stats = _mean_and_std(pc_test)
    backprop_stats = _mean_and_std(backprop_test)
    pca_stats = _mean_and_std(pca_test)
    energy_stats = _mean_and_std(energy_ratio) if energy_ratio else {"mean": float("nan"), "std": float("nan")}

    pc_improvement_rate = sum(run["pc"]["val_mse_improved"] for run in runs) / len(runs)
    backprop_improvement_rate = (
        sum(run["backprop_autoencoder"]["val_mse_improved"] for run in runs) / len(runs)
    )

    return {
        "pc_test_mse_mean": pc_stats["mean"],
        "pc_test_mse_std": pc_stats["std"],
        "backprop_test_mse_mean": backprop_stats["mean"],
        "backprop_test_mse_std": backprop_stats["std"],
        "pca_test_mse_mean": pca_stats["mean"],
        "pca_test_mse_std": pca_stats["std"],
        "pc_energy_ratio_mean": energy_stats["mean"],
        "pc_energy_ratio_std": energy_stats["std"],
        "pc_val_improvement_rate": pc_improvement_rate,
        "backprop_val_improvement_rate": backprop_improvement_rate,
    }


def run_experiment(config: ExperimentConfig) -> Dict[str, object]:
    runs: List[Dict[str, object]] = []
    for offset in range(config.num_seeds):
        run_seed = config.seed + offset
        runs.append(_run_single_seed(config, run_seed))

    summary = _summarize_runs(runs)
    return {"config": asdict(config), "summary": summary, "runs": runs}
