from dataclasses import dataclass, field


@dataclass(frozen=True)
class DataConfig:
    input_dim: int = 20
    latent_dim: int = 5
    num_samples: int = 2400
    noise_std: float = 0.05
    train_ratio: float = 0.7
    val_ratio: float = 0.15


@dataclass(frozen=True)
class PCTrainingConfig:
    epochs: int = 50
    batch_size: int = 64
    inference_steps: int = 30
    inference_lr: float = 0.05
    learning_lr: float = 0.01


@dataclass(frozen=True)
class BaselineConfig:
    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 0.01


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    num_seeds: int = 3
    device: str = "cpu"
    data: DataConfig = field(default_factory=DataConfig)
    pc: PCTrainingConfig = field(default_factory=PCTrainingConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
