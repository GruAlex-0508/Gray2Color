from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from colorizer.data import image_to_tensor
from colorizer.models import UNetGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colorize a grayscale or color image.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    if not args.input.is_file():
        raise FileNotFoundError(f"Input image does not exist: {args.input}")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation cannot access CUDA.")
    selected_device = args.device
    if selected_device == "auto":
        selected_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(selected_device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "generator" not in checkpoint:
        raise ValueError(f"Invalid colorizer checkpoint: {args.checkpoint}")

    image_size = int(checkpoint["image_size"])
    generator = UNetGenerator(
        int(checkpoint["base_channels"]), image_size=image_size
    ).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()

    try:
        with Image.open(args.input) as source:
            grayscale = source.convert("L").resize(
                (image_size, image_size), Image.Resampling.BICUBIC
            )
    except (OSError, ValueError) as error:
        raise RuntimeError(f"Unable to load input image {args.input}: {error}") from error

    input_tensor = image_to_tensor(grayscale).unsqueeze(0).to(device)
    with torch.inference_mode():
        colorized = generator(input_tensor).squeeze(0).cpu()
    pixels = colorized.add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    output_image = Image.fromarray(np.asarray(pixels, dtype=np.uint8), mode="RGB")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output_image.save(args.output)
    print(f"Saved colorized image to {args.output}")


if __name__ == "__main__":
    main()
