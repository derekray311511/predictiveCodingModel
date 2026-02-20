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
class ModelConfig:
    # Example: (20, 10, 5) means a 3-layer hierarchy 20 <- 10 <- 5
    pc_layer_dims: tuple[int, ...] = (20, 10, 5)
    # Backprop autoencoder encoder dims. Decoder is mirrored automatically.
    ae_hidden_dims: tuple[int, ...] = (10, 5,)


@dataclass(frozen=True)
class PCTrainingConfig:
    epochs: int = 50
    batch_size: int = 64
    inference_steps: int = 30
    inference_lr: float = 0.05
    learning_lr: float = 0.01
    top_prior_weight: float = 0.0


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
    model: ModelConfig = field(default_factory=ModelConfig)
    pc: PCTrainingConfig = field(default_factory=PCTrainingConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)


@dataclass(frozen=True)
class VisionAugmentationConfig:
    enabled: bool = False
    rotation_degrees: float = 2.5
    translation: float = 0.1
    scale_min: float = 0.95
    scale_max: float = 1.05
    erasing_prob: float = 0.0
    noise_std: float = 0.0


@dataclass(frozen=True)
class VisionPCConfig:
    hidden_dims: tuple[int, ...] = (128,)
    activation: str = "softplus"
    epochs: int = 200
    batch_size: int = 512
    inference_steps: int = 40
    inference_lr: float = 0.05
    learning_lr: float = 0.005
    label_error_weight: float = 1.0
    top_prior_weight: float = 0.0
    device: str = "cpu"
    augmentation: VisionAugmentationConfig = field(default_factory=VisionAugmentationConfig)
