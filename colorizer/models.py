from __future__ import annotations

import torch
from torch import Tensor, nn


def _initialize_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, mean=1.0, std=0.02)
        nn.init.zeros_(module.bias)


class UNetGenerator(nn.Module):
    """Pix2pix-style U-Net mapping one grayscale channel to RGB."""

    def __init__(self, base_channels: int = 32, image_size: int = 256) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels must be at least 4.")
        if image_size < 32 or image_size & (image_size - 1):
            raise ValueError("image_size must be a power of two and at least 32.")

        self.image_size = image_size
        downsample_count = image_size.bit_length() - 1
        channels = [
            base_channels * min(2**index, 8) for index in range(downsample_count)
        ]
        self.down_blocks = nn.ModuleList()
        in_channels = 1
        for index, out_channels in enumerate(channels):
            layers: list[nn.Module] = [
                nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1)
            ]
            if index not in (0, len(channels) - 1):
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            self.down_blocks.append(nn.Sequential(*layers))
            in_channels = out_channels

        self.up_blocks = nn.ModuleList()
        in_channels = channels[-1]
        for index, skip_channels in enumerate(reversed(channels[:-1])):
            layers = [
                nn.ConvTranspose2d(in_channels, skip_channels, 4, stride=2, padding=1),
                nn.BatchNorm2d(skip_channels),
                nn.ReLU(inplace=True),
            ]
            if index < 3:
                layers.append(nn.Dropout(0.5))
            self.up_blocks.append(nn.Sequential(*layers))
            in_channels = skip_channels * 2

        self.output = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )
        self.apply(_initialize_weights)

    def forward(self, grayscale: Tensor) -> Tensor:
        if grayscale.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(f"Expected {self.image_size}x{self.image_size} input images.")
        skips: list[Tensor] = []
        features = grayscale
        for block in self.down_blocks:
            features = block(features)
            skips.append(features)

        for block, skip in zip(self.up_blocks, reversed(skips[:-1])):
            features = block(features)
            features = torch.cat((features, skip), dim=1)
        return self.output(features)


class PatchDiscriminator(nn.Module):
    """Classify overlapping grayscale/color patches as real or generated."""

    def __init__(self, base_channels: int = 32) -> None:
        super().__init__()
        if base_channels < 4:
            raise ValueError("base_channels must be at least 4.")

        layers: list[nn.Module] = [
            nn.Conv2d(4, base_channels, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        in_channels = base_channels
        for multiplier in (2, 4):
            out_channels = base_channels * multiplier
            layers.extend(
                [
                    nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU(0.2, inplace=True),
                ]
            )
            in_channels = out_channels

        out_channels = base_channels * 8
        layers.extend(
            [
                nn.Conv2d(in_channels, out_channels, 4, stride=1, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(out_channels, 1, 4, stride=1, padding=1),
            ]
        )
        self.network = nn.Sequential(*layers)
        self.apply(_initialize_weights)

    def forward(self, grayscale: Tensor, color: Tensor) -> Tensor:
        return self.network(torch.cat((grayscale, color), dim=1))
