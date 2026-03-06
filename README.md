# rrdbnet

**Lightweight Real-ESRGAN inference in pure PyTorch.**

A self-contained implementation of the RRDBNet architecture for image
super-resolution and JPEG artifact removal. No dependency on `basicsr`,
`realesrgan`, or any other heavy framework — just PyTorch, NumPy, and Pillow.

## Why?

The official `realesrgan` package depends on `basicsr`, which:
- Frequently fails to build on modern Python / setuptools
- Pulls in 30,000+ lines of training infrastructure you don't need for inference
- Has a deep transitive dependency tree (LMDB, tb-nightly, etc.)

**rrdbnet** replaces all of that with ~300 lines of pure PyTorch. It loads any
standard Real-ESRGAN `.pth` weight file and runs inference — that's it.

## Installation

```bash
pip install rrdbnet
```

Or with Cython compilation for extra speed:

```bash
pip install rrdbnet[dev]
python setup.py build_ext --inplace
```

## Quick Start

### Python API

```python
from rrdbnet import load_model, enhance
import cv2

# Load any Real-ESRGAN .pth file
model, device = load_model("RealESRGAN_x4plus.pth", scale=4)

# Enhance an image (BGR numpy array)
img = cv2.imread("input.jpg")
result = enhance(model, img, device)
cv2.imwrite("output.png", result)
```

### For large images (tiled processing)

```python
from rrdbnet import load_model, enhance_tiled

model, device = load_model("RealESRGAN_x4plus.pth", scale=4)

img = cv2.imread("large_photo.jpg")
result = enhance_tiled(
    model, img, device,
    tile_size=512,
    tile_overlap=32,
    callback=lambda cur, total: print(f"Tile {cur}/{total}"),
)
cv2.imwrite("output.png", result)
```

### Command line

```bash
# 4x super-resolution
python -m rrdbnet input.jpg -m RealESRGAN_x4plus.pth -o output.png

# JPEG artifact removal (scale=1)
python -m rrdbnet noisy.jpg -m realesrgan_jpeg.pth -o clean.png --scale 1

# Large image with tiling
python -m rrdbnet huge.jpg -m model.pth -o output.png --tile 512

# Float16 on GPU for speed
python -m rrdbnet input.jpg -m model.pth -o output.png --half

# Or use the installed entry point
rrdbnet input.jpg -m model.pth -o output.png
```

## API Reference

### `load_model(pth_path, scale=4, num_feat=64, num_block=23, num_grow_ch=32, device=None, half=False)`

Load an RRDBNet from a `.pth` weight file.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pth_path` | str | — | Path to `.pth` weights |
| `scale` | int | 4 | Upscale factor (1, 2, or 4) |
| `num_feat` | int | 64 | Feature channels |
| `num_block` | int | 23 | Number of RRDB blocks |
| `num_grow_ch` | int | 32 | Growth channels per dense layer |
| `device` | str/None | None | `"cuda"`, `"cpu"`, or auto-detect |
| `half` | bool | False | Float16 inference |

Returns `(model, device_string)`.

### `enhance(model, img, device, outscale=None, half=False)`

Run inference on a single image.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `img` | ndarray | — | H×W×C uint8 image (BGR or RGB) |
| `outscale` | int/None | None | Output scale (None = model's native) |

Returns enhanced uint8 ndarray.

### `enhance_tiled(model, img, device, tile_size=512, tile_overlap=32, outscale=None, half=False, callback=None)`

Tiled inference for large images. Splits into overlapping tiles and blends.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tile_size` | int | 512 | Tile size in pixels |
| `tile_overlap` | int | 32 | Overlap between tiles |
| `callback` | callable/None | None | `callback(current, total)` for progress |

### `RRDBNet(num_in_ch=3, num_out_ch=3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)`

The `nn.Module` implementing the network. Use directly if you want full control.

## Supported Models

Any `.pth` file using the standard RRDBNet architecture:

| Model | Scale | Use Case |
|-------|-------|----------|
| `RealESRGAN_x4plus.pth` | 4 | General 4× super-resolution |
| `RealESRGAN_x2plus.pth` | 2 | 2× super-resolution |
| `realesrgan_jpeg.pth` | 1 | JPEG artifact removal |
| Any ESRGAN `.pth` | 4 | Photo/anime upscaling |

Weight files wrapped in `params`, `params_ema`, or bare state_dict format are
all supported automatically.

## Building Cython extensions

The `.pyx` source files can be compiled to C extensions for extra performance:

```bash
pip install cython
python setup.py build_ext --inplace
```

This is optional — the package works fine as pure Python without compilation.

## License

MIT
