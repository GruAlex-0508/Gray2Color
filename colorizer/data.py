from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def validate_image_size(image_size: int) -> None:
    if image_size < 32 or image_size & (image_size - 1):
        raise ValueError("image_size must be a power of two and at least 32.")


def image_to_tensor(image: Image.Image) -> Tensor:
    array = np.array(image, dtype=np.uint8, copy=True)
    if image.mode == "L":
        tensor = torch.from_numpy(array).unsqueeze(0)
    else:
        tensor = torch.from_numpy(array).permute(2, 0, 1)
    return tensor.float().div_(127.5).sub_(1.0)


def _make_pair(
    color: Image.Image, image_size: int, augment: bool
) -> tuple[Tensor, Tensor]:
    color = color.convert("RGB")
    if color.size != (image_size, image_size):
        color = color.resize((image_size, image_size), Image.Resampling.BICUBIC)
    if augment and random.random() < 0.5:
        color = ImageOps.mirror(color)
    return image_to_tensor(color.convert("L")), image_to_tensor(color)


class ColorizationDataset(Dataset[tuple[Tensor, Tensor]]):
    """Create grayscale inputs from RGB images, so no paired dataset is needed."""

    def __init__(
        self,
        image_dir: str | Path,
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        if not self.image_dir.is_dir():
            raise NotADirectoryError(f"Image directory does not exist: {self.image_dir}")
        validate_image_size(image_size)

        self.image_size = image_size
        self.augment = augment
        self.image_paths = sorted(
            path
            for path in self.image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.image_paths:
            raise ValueError(f"No supported images found in {self.image_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        path = self.image_paths[index]
        try:
            with Image.open(path) as source:
                color = source.convert("RGB")
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Unable to load image {path}: {error}") from error

        return _make_pair(color, self.image_size, self.augment)


class CIFAR10ColorizationDataset(Dataset[tuple[Tensor, Tensor]]):
    """Download/load CIFAR-10 and derive grayscale inputs from its RGB images."""

    def __init__(
        self,
        data_dir: str | Path,
        image_size: int = 32,
        train: bool = True,
        augment: bool = False,
    ) -> None:
        validate_image_size(image_size)
        self.dataset = CIFAR10(root=str(data_dir), train=train, download=True)
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        color, _label = self.dataset[index]
        if not isinstance(color, Image.Image):
            raise TypeError("CIFAR-10 returned a non-image sample; expected a PIL image.")
        return _make_pair(color, self.image_size, self.augment)
