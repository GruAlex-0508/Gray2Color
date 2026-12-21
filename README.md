# Grayscale-to-Color GAN

A PyTorch conditional GAN for turning grayscale images into RGB images. It uses
a pix2pix-style U-Net generator, a PatchGAN discriminator, and an L1
reconstruction loss. Training pairs are created automatically by converting
each RGB training image to grayscale; pre-paired files are not required.

Color is not uniquely determined by grayscale intensity. Results depend on the
training image domain and the model learns plausible colors rather than
recovering an image's original colors with certainty.

## Requirements

- Python 3.10 or newer
- NVIDIA GPU and a CUDA-enabled PyTorch build for CUDA training (CPU also works,
  but training will be much slower)

Create and activate an environment, then install matching PyTorch and
TorchVision builds for your CUDA setup using the selector at
[pytorch.org](https://pytorch.org/get-started/locally/).
After that, install the remaining project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

The CUDA 12.1 command is an example only; use the matching command generated
for your installed driver and platform. If PyTorch and TorchVision are already
installed, skip their install command.

Check CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

## Train on CIFAR-10

CIFAR-10 downloads automatically on the first run into `data/cifar10`. Training
uses its 50,000 training images, and the 10,000 test images for previews. The
model uses CIFAR-10's native 32x32 resolution.

```bash
python -m colorizer.train \
  --dataset cifar10 \
  --data-dir data/cifar10 \
  --epochs 100 \
  --output-dir runs/cifar10-colorizer
```

The CIFAR-10 defaults are 32x32 images and batch size 64. CIFAR-10 is a
low-resolution benchmark useful for learning and testing the pipeline, not
high-resolution photo colorization.

## Train on your own image folders

Folder mode remains available. Put RGB images (JPG, PNG, BMP, TIFF, or WebP)
under `data/train`; nested folders are supported. An optional `data/val`
folder supplies preview images.

```bash
python -m colorizer.train \
  --dataset folder \
  --train-dir data/train \
  --val-dir data/val \
  --epochs 100 \
  --output-dir runs/colorizer
```

If `--val-dir` is provided, the first validation image is saved each epoch as a
side-by-side grayscale / target / generated preview under
`runs/colorizer/samples/`. The model and optimizer states are saved to
`runs/colorizer/latest.pt`, replacing the previous checkpoint. Training
automatically resumes from it on the next run with the same output directory.
`--epochs` is the total target epoch; increase it to train beyond the saved
epoch.

Use `--resume PATH` to resume from a different checkpoint, or `--restart` to
ignore the saved checkpoint and start from scratch. Other useful options:

```text
--image-size 32        Power of two, at least 32 (defaults to 32 for CIFAR-10, 256 for folders)
--base-channels 32     Increase to 64 if your GPU has enough memory
--batch-size 64        Defaults to 64 for CIFAR-10, 1 for folders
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
