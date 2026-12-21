import unittest

import torch

from colorizer.models import PatchDiscriminator, UNetGenerator


class ColorizerModelTests(unittest.TestCase):
    def test_generator_returns_rgb_at_input_resolution(self) -> None:
        generator = UNetGenerator(base_channels=4)
        grayscale = torch.randn(1, 1, 256, 256)

        generated = generator(grayscale)

        self.assertEqual(generated.shape, (1, 3, 256, 256))
        self.assertTrue(torch.all(generated >= -1).item())
        self.assertTrue(torch.all(generated <= 1).item())

    def test_generator_supports_cifar10_resolution(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
