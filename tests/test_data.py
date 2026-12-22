import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from colorizer.data import PairedColorizationDataset


class PairedColorizationDatasetTests(unittest.TestCase):
    def test_loads_matching_color_and_grayscale_files_as_a_pair(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            color_dir = root / "train_color"
            black_dir = root / "train_black"
            color_dir.mkdir()
            black_dir.mkdir()
            Image.new("RGB", (24, 24), (255, 0, 0)).save(color_dir / "sample.jpg")
            Image.new("L", (24, 24), 32).save(black_dir / "sample.png")
            dataset = PairedColorizationDataset(color_dir, black_dir, image_size=32)

            grayscale, color = dataset[0]

            self.assertEqual(grayscale.shape, (1, 32, 32))
            self.assertEqual(color.shape, (3, 32, 32))
            self.assertTrue(torch.allclose(grayscale, torch.full_like(grayscale, 32 / 127.5 - 1)))
            self.assertGreater(color[0].mean().item(), color[1].mean().item())

    def test_rejects_missing_filename_pairs(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            color_dir = root / "train_color"
            black_dir = root / "train_black"
            color_dir.mkdir()
            black_dir.mkdir()
            Image.new("RGB", (32, 32), "red").save(color_dir / "color.jpg")
            Image.new("L", (32, 32), 32).save(black_dir / "different.jpg")

            with self.assertRaisesRegex(ValueError, "filenames do not match"):
                PairedColorizationDataset(color_dir, black_dir)


if __name__ == "__main__":
    unittest.main()
