"""
rrdbnet — Lightweight Real-ESRGAN inference in pure PyTorch.

A self-contained implementation of the RRDBNet architecture for image
super-resolution and restoration.  No dependency on ``basicsr``,
``realesrgan``, or any other heavy framework — just PyTorch.

Quick start::

    from rrdbnet import load_model, enhance
    import cv2

    model, device = load_model("RealESRGAN_x4plus.pth", scale=4)
    img = cv2.imread("input.jpg")
    result = enhance(model, img, device)
    cv2.imwrite("output.png", result)

CLI usage::

    python -m rrdbnet input.jpg -m model.pth -o output.png --scale 4
"""

__version__ = "0.1.0"

try:
    from rrdbnet.model import RRDBNet, RRDB, ResidualDenseBlock
except ImportError:
    import rrdbnet._imphook  # noqa: F401 — installs .pyx import hook
    from rrdbnet.model import RRDBNet, RRDB, ResidualDenseBlock

from rrdbnet.enhance import load_model, enhance, enhance_tiled

__all__ = [
    "RRDBNet",
    "RRDB",
    "ResidualDenseBlock",
    "load_model",
    "enhance",
    "enhance_tiled",
]
