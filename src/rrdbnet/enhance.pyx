# cython: language_level=3
"""
rrdbnet.enhance
~~~~~~~~~~~~~~~
High-level inference utilities for RRDBNet models.

Functions
---------
load_model(pth_path, ...) -> (model, device)
    Load a ``.pth`` weight file and return a ready-to-infer model.

enhance(model, img_bgr, device, ...) -> ndarray
    Run inference on a single BGR/RGB numpy array.

enhance_tiled(model, img_bgr, device, ...) -> ndarray
    Run tiled inference for large images that exceed GPU memory.
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from rrdbnet.model import RRDBNet


def load_model(pth_path, scale=4, num_feat=64, num_block=23,
               num_grow_ch=32, device=None, half=False):
    """Load an RRDBNet from a ``.pth`` weight file.

    Parameters
    ----------
    pth_path : str
        Path to the ``.pth`` file containing model weights.
    scale : int
        Upscale factor (1 for de-JPEG, 2 for 2×, 4 for 4×).
    num_feat : int
        Feature channels (must match the weights, default 64).
    num_block : int
        Number of RRDB blocks (must match, default 23).
    num_grow_ch : int
        Growth channels per dense layer (must match, default 32).
    device : str or None
        ``"cuda"``, ``"cpu"``, or ``None`` for auto-detect.
    half : bool
        Use float16 inference (faster on GPU, default False).

    Returns
    -------
    tuple[RRDBNet, str]
        The loaded model in eval mode, and the device string.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = RRDBNet(
        num_in_ch=3, num_out_ch=3, scale=scale,
        num_feat=num_feat, num_block=num_block, num_grow_ch=num_grow_ch,
    )

    state_dict = torch.load(pth_path, map_location=device, weights_only=True)

    # Some weight files wrap tensors under a top-level key
    if "params_ema" in state_dict:
        state_dict = state_dict["params_ema"]
    elif "params" in state_dict:
        state_dict = state_dict["params"]

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)

    if half and device != "cpu":
        model.half()

    return model, device


def enhance(model, img, device, outscale=None, half=False):
    """Run RRDBNet inference on a single image.

    Parameters
    ----------
    model : RRDBNet
        The loaded model (from :func:`load_model`).
    img : ndarray
        Input image as H×W×C ``uint8`` numpy array (BGR or RGB).
    device : str
        ``"cuda"`` or ``"cpu"``.
    outscale : int or None
        Desired output scale relative to input.  ``None`` uses the
        model's native scale.  When *outscale* differs from the model
        scale the output is resized with bicubic interpolation.
    half : bool
        Use float16 (must match how the model was loaded).

    Returns
    -------
    ndarray
        Enhanced image as H×W×C ``uint8`` numpy array (same channel
        order as input).
    """
    h_in, w_in = img.shape[:2]
    model_scale = model.scale

    # uint8 [0,255] → float32 [0,1] → BCHW tensor
    tensor = torch.from_numpy(img.astype(np.float32) / 255.0)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)

    if half:
        tensor = tensor.half()

    # Pad to multiple of 4 (required for pixel_unshuffle when scale ≤ 2)
    pad_h = (4 - h_in % 4) % 4
    pad_w = (4 - w_in % 4) % 4
    if pad_h > 0 or pad_w > 0:
        tensor = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        output = model(tensor)

    if half:
        output = output.float()

    out_h = h_in * model_scale
    out_w = w_in * model_scale
    output = output[:, :, :out_h, :out_w]

    result = output.squeeze(0).clamp(0, 1).cpu().numpy()
    result = (result.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)

    if outscale is not None and outscale != model_scale:
        from PIL import Image
        pil_img = Image.fromarray(result)
        target_w = int(w_in * outscale)
        target_h = int(h_in * outscale)
        pil_img = pil_img.resize((target_w, target_h), Image.LANCZOS)
        result = np.array(pil_img)

    return result


def enhance_tiled(model, img, device, tile_size=512, tile_overlap=32,
                  outscale=None, half=False, callback=None):
    """Run tiled RRDBNet inference for large images.

    Splits the image into overlapping tiles, enhances each, and blends
    them back together.  This avoids GPU out-of-memory errors on large
    images.

    Parameters
    ----------
    model : RRDBNet
        The loaded model.
    img : ndarray
        Input image as H×W×C ``uint8`` numpy array.
    device : str
        ``"cuda"`` or ``"cpu"``.
    tile_size : int
        Tile size in pixels (default 512).
    tile_overlap : int
        Overlap between adjacent tiles in pixels (default 32).
    outscale : int or None
        Desired output scale (None = model's native scale).
    half : bool
        Use float16 inference.
    callback : callable or None
        ``callback(current_tile, total_tiles)`` for progress reporting.

    Returns
    -------
    ndarray
        Enhanced image as H×W×C ``uint8`` numpy array.
    """
    h_in, w_in = img.shape[:2]
    channels = img.shape[2]
    model_scale = model.scale

    out_h = h_in * model_scale
    out_w = w_in * model_scale

    output = np.zeros((out_h, out_w, channels), dtype=np.float64)
    weights = np.zeros((out_h, out_w, 1), dtype=np.float64)

    tile_overlap = min(tile_overlap, tile_size - 1)
    step = tile_size - tile_overlap

    tiles_y = max(1, math.ceil((h_in - tile_overlap) / step))
    tiles_x = max(1, math.ceil((w_in - tile_overlap) / step))
    total_tiles = tiles_y * tiles_x
    current_tile = 0

    for ty in range(tiles_y):
        for tx in range(tiles_x):
            # Input tile coordinates
            y0 = min(ty * step, max(0, h_in - tile_size))
            x0 = min(tx * step, max(0, w_in - tile_size))
            y1 = min(y0 + tile_size, h_in)
            x1 = min(x0 + tile_size, w_in)

            tile = img[y0:y1, x0:x1]
            tile_out = enhance(model, tile, device, half=half)

            oy0 = y0 * model_scale
            ox0 = x0 * model_scale
            oy1 = oy0 + tile_out.shape[0]
            ox1 = ox0 + tile_out.shape[1]

            th, tw = tile_out.shape[:2]
            w_mask = np.ones((th, tw, 1), dtype=np.float64)

            feather = tile_overlap * model_scale
            if feather > 0:
                for i in range(min(feather, th)):
                    w_mask[i, :, :] = min(w_mask[i, 0, 0], (i + 1) / feather)
                for i in range(min(feather, th)):
                    row = th - 1 - i
                    w_mask[row, :, :] = min(w_mask[row, 0, 0], (i + 1) / feather)
                for j in range(min(feather, tw)):
                    w_mask[:, j, :] = np.minimum(
                        w_mask[:, j, :], (j + 1) / feather)
                for j in range(min(feather, tw)):
                    col = tw - 1 - j
                    w_mask[:, col, :] = np.minimum(
                        w_mask[:, col, :], (j + 1) / feather)

            output[oy0:oy1, ox0:ox1] += tile_out.astype(np.float64) * w_mask
            weights[oy0:oy1, ox0:ox1] += w_mask

            current_tile += 1
            if callback is not None:
                callback(current_tile, total_tiles)

    weights = np.maximum(weights, 1e-8)
    output = (output / weights).round().clip(0, 255).astype(np.uint8)

    if outscale is not None and outscale != model_scale:
        from PIL import Image
        pil_img = Image.fromarray(output)
        target_w = int(w_in * outscale)
        target_h = int(h_in * outscale)
        pil_img = pil_img.resize((target_w, target_h), Image.LANCZOS)
        output = np.array(pil_img)

    return output
