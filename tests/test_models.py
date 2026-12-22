import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from colorizer.models import PatchDiscriminator, UNetGenerator
from colorizer.train import save_preview


class ColorizerModelTests(unittest.TestCase):
    def test_generator_returns_rgb_at_input_resolution(self) -> None:
        generator = UNetGenerator(base_channels=4)
        grayscale = torch.randn(1, 1, 256, 256)

        generated = generator(grayscale)

        self.assertEqual(generated.shape, (1, 3, 256, 256))
        self.assertTrue(torch.all(generated >= -1).item())
        self.assertTrue(torch.all(generated <= 1).item())

    def test_generator_supports_32_pixel_resolution(self) -> None:
        generator = UNetGenerator(base_channels=4, image_size=32)
        grayscale = torch.randn(1, 1, 32, 32)

        generated = generator(grayscale)

        self.assertEqual(generated.shape, (1, 3, 32, 32))

    def test_discriminator_returns_patch_logits(self) -> None:
        discriminator = PatchDiscriminator(base_channels=4)
        grayscale = torch.randn(1, 1, 256, 256)
        color = torch.randn(1, 3, 256, 256)

        logits = discriminator(grayscale, color)

        self.assertEqual(logits.shape[0:2], (1, 1))
        self.assertLess(logits.shape[-1], grayscale.shape[-1])
        self.assertLess(logits.shape[-2], grayscale.shape[-2])

    def test_save_preview_writes_grayscale_target_and_generated_image(self) -> None:
        grayscale = torch.zeros(1, 1, 32, 32)
        color = torch.zeros(1, 3, 32, 32)

        with TemporaryDirectory() as directory:
            output_path = Path(directory) / "samples" / "epoch_0001.png"
            save_preview(grayscale, color, color, output_path)

            with Image.open(output_path) as preview:
                self.assertEqual(preview.size, (96, 32))
                self.assertEqual(preview.mode, "RGB")


if __name__ == "__main__":
    unittest.main()
