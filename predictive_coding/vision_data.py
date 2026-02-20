from dataclasses import dataclass
from typing import Iterator, List, Tuple

import torch
from torchvision import datasets, transforms


@dataclass
class VisionDatasetSplit:
    train_x: torch.Tensor
    train_y: torch.Tensor
    val_x: torch.Tensor
    val_y: torch.Tensor
    test_x: torch.Tensor
    test_y: torch.Tensor
    image_shape: Tuple[int, int]
    class_names: List[str]


def _dataset_names(name: str) -> List[str]:
    if name == "mnist":
        return [str(i) for i in range(10)]
    if name == "fashion_mnist":
        return [
            "T-shirt/top",
            "Trouser",
            "Pullover",
            "Dress",
            "Coat",
            "Sandal",
            "Shirt",
            "Sneaker",
            "Bag",
            "Ankle boot",
        ]
    raise ValueError(f"Unsupported dataset: {name}")


def _load_torchvision_dataset(name: str, root: str, train: bool) -> datasets.VisionDataset:
    transform = transforms.ToTensor()
    if name == "mnist":
        return datasets.MNIST(root=root, train=train, download=True, transform=transform)
    if name == "fashion_mnist":
        return datasets.FashionMNIST(root=root, train=train, download=True, transform=transform)
    raise ValueError(f"Unsupported dataset: {name}")


def _to_flat_tensors(dataset: datasets.VisionDataset) -> Tuple[torch.Tensor, torch.Tensor]:
    x_list = []
    y_list = []
    for image, label in dataset:
        x_list.append(image.view(-1))
        y_list.append(label)
    x = torch.stack(x_list).to(torch.float32)
    y = torch.tensor(y_list, dtype=torch.long)
    return x, y


def _subset(
    x: torch.Tensor, y: torch.Tensor, limit: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    if limit <= 0 or limit >= x.size(0):
        return x, y
    indices = torch.randperm(x.size(0), generator=torch.Generator().manual_seed(seed))[:limit]
    return x[indices], y[indices]


def load_vision_dataset(
    name: str,
    root: str,
    seed: int,
    train_limit: int,
    test_limit: int,
    val_ratio: float,
) -> VisionDatasetSplit:
    train_ds = _load_torchvision_dataset(name=name, root=root, train=True)
    test_ds = _load_torchvision_dataset(name=name, root=root, train=False)

    train_x, train_y = _to_flat_tensors(train_ds)
    test_x, test_y = _to_flat_tensors(test_ds)

    train_x, train_y = _subset(train_x, train_y, train_limit, seed=seed)
    test_x, test_y = _subset(test_x, test_y, test_limit, seed=seed + 1)

    num_train = train_x.size(0)
    val_size = int(num_train * val_ratio)
    permutation = torch.randperm(num_train, generator=torch.Generator().manual_seed(seed + 2))

    val_indices = permutation[:val_size]
    train_indices = permutation[val_size:]

    class_names = _dataset_names(name)
    return VisionDatasetSplit(
        train_x=train_x[train_indices],
        train_y=train_y[train_indices],
        val_x=train_x[val_indices],
        val_y=train_y[val_indices],
        test_x=test_x,
        test_y=test_y,
        image_shape=(28, 28),
        class_names=class_names,
    )


def iterate_supervised_batches(
    x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, seed: int
) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    num_samples = x.size(0)
    if shuffle:
        indices = torch.randperm(num_samples, generator=torch.Generator().manual_seed(seed))
    else:
        indices = torch.arange(num_samples)

    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start : start + batch_size]
        yield x[batch_indices], y[batch_indices]
