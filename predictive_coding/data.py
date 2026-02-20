from dataclasses import dataclass
from typing import Iterator

import torch

from .config import DataConfig


@dataclass
class DatasetSplit:
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)


def _generate_synthetic_inputs(config: DataConfig, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    latent = torch.randn(config.num_samples, config.latent_dim, generator=generator)
    decoder = torch.randn(config.latent_dim, config.input_dim, generator=generator)
    noise = config.noise_std * torch.randn(
        config.num_samples, config.input_dim, generator=generator
    )
    samples = latent @ decoder + noise
    samples = samples.to(torch.float32)
    samples = (samples - samples.mean(dim=0, keepdim=True)) / (
        samples.std(dim=0, keepdim=True).clamp_min(1e-6)
    )
    return samples


def build_dataset(config: DataConfig, seed: int) -> DatasetSplit:
    samples = _generate_synthetic_inputs(config, seed)
    num_samples = samples.size(0)

    permutation = torch.randperm(num_samples, generator=torch.Generator().manual_seed(seed + 1))
    train_end = int(num_samples * config.train_ratio)
    val_end = train_end + int(num_samples * config.val_ratio)

    train = samples[permutation[:train_end]]
    val = samples[permutation[train_end:val_end]]
    test = samples[permutation[val_end:]]
    return DatasetSplit(train=train, val=val, test=test)


def iterate_batches(
    data: torch.Tensor, batch_size: int, shuffle: bool, seed: int
) -> Iterator[torch.Tensor]:
    num_samples = data.size(0)
    if shuffle:
        indices = torch.randperm(num_samples, generator=torch.Generator().manual_seed(seed))
    else:
        indices = torch.arange(num_samples)

    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start : start + batch_size]
        yield data[batch_indices]
