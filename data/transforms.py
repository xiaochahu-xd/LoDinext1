"""Image transformations for training and evaluation."""

import random

from torchvision import transforms as T


class RightAngleRotation:
    """Sample a discrete rotation from the configured right angles."""

    def __init__(self, angles):
        self.angles = angles

    def __call__(self, image):
        return image.rotate(random.choice(self.angles))


def image_transform(cfg, training):
    """Build the online training pipeline or the deterministic evaluation pipeline."""
    size = cfg["image_size"]
    bicubic = T.InterpolationMode.BICUBIC
    operations = [T.Resize((size, size), interpolation=bicubic)]

    if training:
        # Draw the orientation before spatial and color perturbations.
        operations.append(RightAngleRotation(cfg["rotation_angles"]))
        operations.append(T.RandomHorizontalFlip(cfg["flip_probability"]))
        operations.append(T.RandomVerticalFlip(cfg["flip_probability"]))
        operations.append(
            T.RandomAffine(
                degrees=0,
                translate=cfg["translation"],
                scale=cfg["scale"],
                interpolation=bicubic,
                fill=(0, 0, 0),
            )
        )
        operations.append(
            T.ColorJitter(
                brightness=cfg["brightness"],
                contrast=cfg["contrast"],
                saturation=cfg["saturation"],
            )
        )

    # Use the same channel statistics for all splits.
    operations.append(T.ToTensor())
    operations.append(T.Normalize(cfg["image_mean"], cfg["image_std"]))
    return T.Compose(operations)
