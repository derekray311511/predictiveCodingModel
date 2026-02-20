from typing import List, Tuple

import torch
from torchvision import transforms

from .config import VisionAugmentationConfig


class VisionAugmenter:
    """Applies configurable on-the-fly augmentation to flattened image batches."""

    def __init__(
        self,
        config: VisionAugmentationConfig,
        image_shape: Tuple[int, int],
    ) -> None:
        self.config = config
        self.image_shape = image_shape
        self.enabled = config.enabled

        self.ops: List[object] = []
        if config.rotation_degrees > 0 or config.translation > 0 or (
            config.scale_min != 1.0 or config.scale_max != 1.0
        ):
            self.ops.append(
                transforms.RandomAffine(
                    degrees=config.rotation_degrees,
                    translate=(config.translation, config.translation),
                    scale=(config.scale_min, config.scale_max),
                    fill=0,
                )
            )
        if config.erasing_prob > 0:
            self.ops.append(
                transforms.RandomErasing(
                    p=config.erasing_prob,
                    scale=(0.02, 0.2),
                    ratio=(0.3, 3.3),
                    value=0.0,
                )
            )

    def augment_batch(self, batch_x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return batch_x

        bsz = batch_x.size(0)
        height, width = self.image_shape
        images = batch_x.view(bsz, 1, height, width)
        augmented = []
        for image in images:
            out = image
            for op in self.ops:
                out = op(out)
            augmented.append(out)
        augmented_batch = torch.stack(augmented, dim=0).view(bsz, -1)

        if self.config.noise_std > 0:
            augmented_batch = augmented_batch + self.config.noise_std * torch.randn_like(
                augmented_batch
            )

        return augmented_batch.clamp(0.0, 1.0)
