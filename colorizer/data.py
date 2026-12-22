from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import Tensor
from torch.utils.data import Dataset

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


def _index_images(image_dir: Path) -> dict[Path, Path]:
    if not image_dir.is_dir():
        raise NotADirectoryError(f"Image directory does not exist: {image_dir}")

    images: dict[Path, Path] = {}
    for path in image_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        key = path.relative_to(image_dir).with_suffix("")
        if key in images:
            raise ValueError(f"Multiple images have the same relative name in {image_dir}: {key}")
        images[key] = path
    return images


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
        self.image_paths = sorted(_index_images(self.image_dir).values())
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


class PairedColorizationDataset(Dataset[tuple[Tensor, Tensor]]):
    """Load matching grayscale and color images from separate folders."""

    def __init__(
        self,
        color_dir: str | Path,
        grayscale_dir: str | Path,
        image_size: int = 256,
        augment: bool = False,
    ) -> None:
        validate_image_size(image_size)
        color_images = _index_images(Path(color_dir))
        grayscale_images = _index_images(Path(grayscale_dir))
        if not color_images:
            raise ValueError(f"No supported images found in {color_dir}")
        if not grayscale_images:
            raise ValueError(f"No supported images found in {grayscale_dir}")

        color_keys = set(color_images)
        grayscale_keys = set(grayscale_images)
        if color_keys != grayscale_keys:
            missing_grayscale = sorted(color_keys - grayscale_keys)
            missing_color = sorted(grayscale_keys - color_keys)
            raise ValueError(
                "Color/grayscale image filenames do not match. "
                f"Missing grayscale pairs: {missing_grayscale[:5]}; "
                f"missing color pairs: {missing_color[:5]}."
            )

        self.image_pairs = [
            (grayscale_images[key], color_images[key]) for key in sorted(color_keys)
        ]
        self.image_size = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_pairs)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        grayscale_path, color_path = self.image_pairs[index]
        try:
            with Image.open(grayscale_path) as source:
                grayscale = source.convert("L")
            with Image.open(color_path) as source:
                color = source.convert("RGB")
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Unable to load paired images {grayscale_path} and {color_path}: {error}"
            ) from error

        size = (self.image_size, self.image_size)
        grayscale = grayscale.resize(size, Image.Resampling.BICUBIC)
        color = color.resize(size, Image.Resampling.BICUBIC)
        if self.augment and random.random() < 0.5:
            grayscale = ImageOps.mirror(grayscale)
            color = ImageOps.mirror(color)
        return image_to_tensor(grayscale), image_to_tensor(color)
