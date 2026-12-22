# Grayscale-to-Color GAN

A PyTorch conditional GAN for turning grayscale images into RGB images. It uses
a pix2pix-style U-Net generator, a PatchGAN discriminator, and an L1
reconstruction loss. It supports paired grayscale/color image folders, or
color-only folders where grayscale inputs are generated automatically.

Color is not uniquely determined by grayscale intensity. Results depend on the
training image domain and the model learns plausible colors rather than
recovering an image's original colors with certainty.

## Requirements

- Python 3.10 or newer
- NVIDIA GPU and a CUDA-enabled PyTorch build for CUDA training (CPU also works,
  but training will be much slower)

Create and activate an environment, then install a PyTorch build matching your
CUDA setup using the selector at
[pytorch.org](https://pytorch.org/get-started/locally/).
After that, install the remaining project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The CUDA 12.1 command is an example only; use the matching command generated
for your installed driver and platform. If PyTorch is already installed, skip
its install command.

Check CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Prepare your dataset

You can use either paired folders or a folder of color images.

For paired training data, place matching grayscale and color images in separate
folders. The matching relative filenames must be the same in both folders
(their file extensions may differ). Nested folders are supported.

```text
data/
├── train_color/
│   └── image0001.jpg
└── train_black/
    └── image0001.jpg
```

For unpaired folders, put color images under `data/train`; the loader will
derive grayscale inputs from them. Supported formats include JPG, PNG, BMP,
TIFF, and WebP. Images are resized to 256x256 by default. Set `--image-size` to
another power of two (at least 32) if appropriate for your images and GPU
memory.

## Train

```bash
python -m colorizer.train \
  --color-dir data/train_color \
  --black-dir data/train_black \
  --epochs 100 \
  --output-dir runs/colorizer
```

To train from color images only, replace the paired-folder options with
`--train-dir data/train`. An optional `--val-dir data/val` folder contains RGB
validation images; their grayscale inputs are generated automatically.

The console shows live batch losses and a summary of average discriminator,
generator, and L1 losses at the end of each epoch. A side-by-side
grayscale / target / generated preview is saved every epoch under
`runs/colorizer/samples/epoch_0001.png`, etc. The first validation image is
used when `--val-dir` is provided; otherwise the first training image is used.
The model and optimizer states are saved to `runs/colorizer/latest.pt`,
replacing the previous checkpoint. Training automatically resumes from it on
the next run with the same output directory. `--epochs` is the total target
epoch; increase it to train beyond the saved epoch.

Use `--resume PATH` to resume from a different checkpoint, or `--restart` to
ignore the saved checkpoint and start from scratch. Other useful options:

```text
--image-size 256       Power of two, at least 32
--base-channels 32     Increase to 64 if your GPU has enough memory
--batch-size 1         Increase if GPU memory allows
--learning-rate 0.0002
--lambda-l1 100
--num-workers 0
--device auto          auto, cuda, or cpu
```

## Colorize an image

```bash
python -m colorizer.infer \
  --checkpoint runs/colorizer/latest.pt \
  --input path/to/grayscale_or_color_image.jpg \
  --output outputs/colorized.png
```

The inference command converts its input to grayscale, resizes it to the
checkpoint's training size, and saves an RGB result. The output is square; it
does not preserve the input image's original dimensions or aspect ratio.

## Tests

With the dependencies installed, run:

```bash
python -m unittest discover -s tests -v
```
