"""Image transformations for training and evaluation."""

import random

from torchvision import transforms as T


class RightAngleRotation:
    def __init__(self, angles):
        self.angles = angles

    def __call__(self, image):
        return image.rotate(random.choice(self.angles))


def image_transform(cfg, training):
    size = cfg["image_size"]
    bicubic = T.InterpolationMode.BICUBIC
    operations = [T.Resize((size, size), interpolation=bicubic)]
    if training:
        operations.extend([
            RightAngleRotation(cfg["rotation_angles"]),
            T.RandomHorizontalFlip(cfg["flip_probability"]),
            T.RandomVerticalFlip(cfg["flip_probability"]),
            T.RandomAffine(0, translate=cfg["translation"], scale=cfg["scale"],
                           interpolation=bicubic, fill=(0, 0, 0)),
            T.ColorJitter(brightness=cfg["brightness"], contrast=cfg["contrast"], saturation=cfg["saturation"]),
        ])
    operations.extend([T.ToTensor(), T.Normalize(cfg["image_mean"], cfg["image_std"])])
    return T.Compose(operations)
