"""Load cell images and sample training classes by inverse square-root frequency."""

from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .transforms import image_transform


def open_rgb(path):
    """Apply the stored image orientation before converting to RGB."""
    with Image.open(Path(path)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Cells(Dataset):
    """Return the image, reference class and stable sample ID for each row."""

    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = open_rgb(row["filepath"])
        pixels = self.transform(image)
        return pixels, int(row["label"]), row["sample_id"]


def make_loader(rows, cfg, *, split, pin_memory):
    """Sample training images and preserve manifest order during evaluation."""
    training = split == "train"
    generator = torch.Generator().manual_seed(cfg["seed"])
    sampler = None
    if training:
        labels = [int(row["label"]) for row in rows]
        counts = Counter(labels)
        exponent = cfg["sampler_exponent"]
        sample_weights = [counts[label] ** exponent for label in labels]
        # Draw one epoch's worth of images with replacement.
        sampler = WeightedRandomSampler(
            sample_weights, num_samples=len(rows), replacement=True, generator=generator
        )

    dataset = Cells(rows, image_transform(cfg, training))
    workers = cfg["workers"]
    batch_size = cfg["test_batch_size"] if split == "test" else cfg["batch_size"]
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        generator=generator,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=pin_memory,
    )
