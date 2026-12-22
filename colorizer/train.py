from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from colorizer.data import ColorizationDataset, PairedColorizationDataset
from colorizer.models import PatchDiscriminator, UNetGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a grayscale-to-color pix2pix GAN.")
    parser.add_argument(
        "--train-dir",
        type=Path,
        help="Folder of RGB training images; grayscale inputs are generated automatically.",
    )
    parser.add_argument(
        "--color-dir", type=Path, help="Folder of color images in a paired training dataset."
    )
    parser.add_argument(
        "--black-dir", type=Path, help="Folder of matching grayscale training images."
    )
    parser.add_argument(
        "--val-dir", type=Path, help="Optional folder of RGB validation images for previews."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/colorizer"))
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--lambda-l1", type=float, default=100.0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--resume",
        type=Path,
        help="Resume from this checkpoint instead of output-dir/latest.pt.",
    )
    parser.add_argument(
        "--restart", action="store_true", help="Ignore any existing checkpoint."
    )
    args = parser.parse_args()

    paired_dirs_provided = args.color_dir is not None and args.black_dir is not None
    if (args.color_dir is None) != (args.black_dir is None):
        parser.error("--color-dir and --black-dir must be supplied together.")
    if args.train_dir is not None and paired_dirs_provided:
        parser.error("Use --train-dir or the --color-dir/--black-dir pair, not both.")
    if args.train_dir is None and not paired_dirs_provided:
        parser.error("Provide --train-dir or both --color-dir and --black-dir.")
    if args.resume and args.restart:
        parser.error("--resume and --restart cannot be used together.")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("epochs and batch-size must be positive; num-workers cannot be negative.")
    if args.learning_rate <= 0 or args.lambda_l1 < 0:
        parser.error("learning-rate must be positive and lambda-l1 cannot be negative.")
    if args.image_size < 32 or args.image_size & (args.image_size - 1):
        parser.error("image-size must be a power of two and at least 32.")
    if args.base_channels < 4:
        parser.error("base-channels must be at least 4.")
    return args


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation cannot access CUDA.")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def save_checkpoint(path: Path, checkpoint: dict[str, Any]) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def save_preview(
    grayscale: torch.Tensor,
    target: torch.Tensor,
    generated: torch.Tensor,
    output_path: Path,
) -> None:
    gray_image = Image.fromarray(
        grayscale.squeeze(0).squeeze(0).cpu().add(1).mul(127.5).clamp(0, 255).byte().numpy()
    ).convert("RGB")
    target_image = Image.fromarray(
        target.squeeze(0).cpu().add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    )
    generated_image = Image.fromarray(
        generated.squeeze(0).cpu().add(1).mul(127.5).clamp(0, 255).byte().permute(1, 2, 0).numpy()
    )
    preview = Image.new("RGB", (gray_image.width * 3, gray_image.height))
    preview.paste(gray_image, (0, 0))
    preview.paste(target_image, (gray_image.width, 0))
    preview.paste(generated_image, (gray_image.width * 2, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    if args.color_dir is not None:
        assert args.black_dir is not None
        train_dataset = PairedColorizationDataset(
            args.color_dir, args.black_dir, args.image_size, augment=True
        )
        dataset_type = "paired"
    else:
        assert args.train_dir is not None
        train_dataset = ColorizationDataset(
            args.train_dir, args.image_size, augment=True
        )
        dataset_type = "folder"
    validation_dataset = (
        ColorizationDataset(args.val_dir, args.image_size) if args.val_dir else None
    )
    preview_dataset = validation_dataset or train_dataset
    preview_gray, preview_color = preview_dataset[0]
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    generator = UNetGenerator(args.base_channels, image_size=args.image_size).to(device)
    discriminator = PatchDiscriminator(args.base_channels).to(device)
    generator_optimizer = torch.optim.Adam(
        generator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    discriminator_optimizer = torch.optim.Adam(
        discriminator.parameters(), lr=args.learning_rate, betas=(0.5, 0.999)
    )
    adversarial_loss = nn.BCEWithLogitsLoss()
    reconstruction_loss = nn.L1Loss()
    start_epoch = 1

    resume_path = None if args.restart else args.resume or args.output_dir / "latest.pt"
    if resume_path is not None:
        if not resume_path.is_file():
            if args.resume is not None:
                raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
            print(f"No checkpoint found at {resume_path}; starting a new run.")
        else:
            checkpoint = torch.load(resume_path, map_location=device, weights_only=True)
            if not isinstance(checkpoint, dict):
                raise ValueError(f"Invalid training checkpoint: {resume_path}")
            if (
                checkpoint.get("image_size") != args.image_size
                or checkpoint.get("base_channels") != args.base_channels
                or checkpoint.get("dataset", "folder") != dataset_type
            ):
                raise ValueError(
                    "Resume checkpoint dataset/image-size/base-channels "
                    "do not match the arguments."
                )
            generator.load_state_dict(checkpoint["generator"])
            discriminator.load_state_dict(checkpoint["discriminator"])
            generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
            discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
            start_epoch = int(checkpoint["epoch"]) + 1
            print(f"Resuming at epoch {start_epoch} from {resume_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(start_epoch, args.epochs + 1):
        generator.train()
        discriminator.train()
        discriminator_loss_total = 0.0
        generator_loss_total = 0.0
        reconstruction_loss_total = 0.0
        examples_seen = 0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for grayscale, real_color in progress:
            grayscale = grayscale.to(device, non_blocking=True)
            real_color = real_color.to(device, non_blocking=True)
            batch_size = grayscale.shape[0]

            discriminator_optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                detached_fake = generator(grayscale)
            real_logits = discriminator(grayscale, real_color)
            fake_logits = discriminator(grayscale, detached_fake)
            discriminator_loss = (
                adversarial_loss(real_logits, torch.ones_like(real_logits))
                + adversarial_loss(fake_logits, torch.zeros_like(fake_logits))
            ) * 0.5
            discriminator_loss.backward()
            discriminator_optimizer.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            generator_optimizer.zero_grad(set_to_none=True)
            generated_color = generator(grayscale)
            generated_logits = discriminator(grayscale, generated_color)
            generator_adversarial = adversarial_loss(
                generated_logits, torch.ones_like(generated_logits)
            )
            generator_reconstruction = reconstruction_loss(generated_color, real_color)
            generator_loss = generator_adversarial + args.lambda_l1 * generator_reconstruction
            generator_loss.backward()
            generator_optimizer.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            discriminator_loss_total += discriminator_loss.item() * batch_size
            generator_loss_total += generator_loss.item() * batch_size
            reconstruction_loss_total += generator_reconstruction.item() * batch_size
            examples_seen += batch_size
            progress.set_postfix(
                d=f"{discriminator_loss.item():.3f}",
                g=f"{generator_loss.item():.3f}",
                l1=f"{generator_reconstruction.item():.3f}",
            )

        checkpoint: dict[str, Any] = {
            "epoch": epoch,
            "dataset": dataset_type,
            "image_size": args.image_size,
            "base_channels": args.base_channels,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "generator_optimizer": generator_optimizer.state_dict(),
            "discriminator_optimizer": discriminator_optimizer.state_dict(),
        }
        save_checkpoint(args.output_dir / "latest.pt", checkpoint)

        generator.eval()
        with torch.inference_mode():
            generated = generator(preview_gray.unsqueeze(0).to(device))
        preview_path = args.output_dir / "samples" / f"epoch_{epoch:04d}.png"
        save_preview(
            preview_gray.unsqueeze(0),
            preview_color.unsqueeze(0),
            generated.cpu(),
            preview_path,
        )
        print(
            f"Epoch {epoch}/{args.epochs} complete | "
            f"D loss: {discriminator_loss_total / examples_seen:.4f} | "
            f"G loss: {generator_loss_total / examples_seen:.4f} | "
            f"L1: {reconstruction_loss_total / examples_seen:.4f} | "
            f"Preview: {preview_path} | "
            f"Checkpoint: {args.output_dir / 'latest.pt'}",
            flush=True,
        )

    print(f"Training complete. Use {args.output_dir / 'latest.pt'} for inference.")


if __name__ == "__main__":
    main()
