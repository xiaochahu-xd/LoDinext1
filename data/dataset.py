"""Load cell images and sample training classes by inverse square-root frequency."""

from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .transforms import image_transform


def open_rgb(path):
    with Image.open(Path(path)) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


class Cells(Dataset):
    def __init__(self, rows, transform):
        self.rows = rows
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return self.transform(open_rgb(row["filepath"])), int(row["label"]), row["sample_id"]


def make_loader(rows, cfg, *, split, pin_memory):
    train = split == "train"
    seed = torch.Generator().manual_seed(cfg["seed"])
    sampler = None
    if train:
        counts = Counter(int(row["label"]) for row in rows)
        weights = [counts[int(row["label"])] ** cfg["sampler_exponent"] for row in rows]
        sampler = WeightedRandomSampler(weights, len(rows), replacement=True, generator=seed)
    workers = cfg["workers"]
    batch_size = cfg["test_batch_size"] if split == "test" else cfg["batch_size"]
    return DataLoader(Cells(rows, image_transform(cfg, train)), batch_size=batch_size, sampler=sampler,
                      shuffle=False, generator=seed, num_workers=workers,
                      persistent_workers=workers > 0, pin_memory=pin_memory)
