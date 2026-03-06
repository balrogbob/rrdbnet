"""
rrdbnet CLI — Enhance images from the command line.

Usage::

    python -m rrdbnet input.jpg -m model.pth -o output.png
    python -m rrdbnet input.jpg -m model.pth -o output.png --scale 4
    python -m rrdbnet input.jpg -m model.pth -o output.png --scale 1 --tile 512
    python -m rrdbnet input.jpg -m model.pth                           # → input_enhanced.png

Supports any Real-ESRGAN / ESRGAN ``.pth`` weight file.
"""

import argparse
import os
import sys
import time


def _parse_args(argv=None):
    p = argparse.ArgumentParser(
        prog="rrdbnet",
        description="Lightweight Real-ESRGAN image enhancer.  "
                    "Supports super-resolution (2×/4×) and JPEG artifact removal (1×).",
    )
    p.add_argument("input", help="Input image path (any format Pillow can read)")
    p.add_argument("-m", "--model", required=True,
                   help="Path to .pth weight file")
    p.add_argument("-o", "--output", default=None,
                   help="Output image path (default: <input>_enhanced.png)")
    p.add_argument("-s", "--scale", type=int, default=4,
                   help="Model upscale factor: 1 (de-JPEG), 2, or 4 (default: 4)")
    p.add_argument("--outscale", type=int, default=None,
                   help="Desired output scale (default: same as --scale). "
                        "Resize with Lanczos if different from model scale.")
    p.add_argument("--num-feat", type=int, default=64,
                   help="Number of feature channels (default: 64)")
    p.add_argument("--num-block", type=int, default=23,
                   help="Number of RRDB blocks (default: 23)")
    p.add_argument("--num-grow-ch", type=int, default=32,
                   help="Growth channels per dense layer (default: 32)")
    p.add_argument("--tile", type=int, default=0,
                   help="Tile size for large images (0 = no tiling, default: 0)")
    p.add_argument("--tile-overlap", type=int, default=32,
                   help="Tile overlap in pixels (default: 32)")
    p.add_argument("--half", action="store_true",
                   help="Use float16 for faster GPU inference")
    p.add_argument("--device", default=None,
                   help="Device: 'cuda', 'cpu', or 'cuda:N' (default: auto)")
    p.add_argument("--bgr", action="store_true",
                   help="Read/write as BGR (OpenCV convention). "
                        "Default is RGB (Pillow convention).")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="Suppress progress output")
    return p.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)

    if not os.path.isfile(args.input):
        print("Error: input file not found: {}".format(args.input), file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.model):
        print("Error: model file not found: {}".format(args.model), file=sys.stderr)
        sys.exit(1)

    if args.output is None:
        base, _ = os.path.splitext(args.input)
        args.output = base + "_enhanced.png"

    import numpy as np
    from PIL import Image

    if not args.quiet:
        print("Loading image: {}".format(args.input))

    pil_img = Image.open(args.input).convert("RGB")
    img = np.array(pil_img)

    if args.bgr:
        img = img[:, :, ::-1].copy()

    if not args.quiet:
        print("  Size: {}x{} ({} channels)".format(
            img.shape[1], img.shape[0], img.shape[2]))

    from rrdbnet import load_model, enhance, enhance_tiled

    if not args.quiet:
        print("Loading model: {} (scale={})".format(args.model, args.scale))

    t0 = time.time()
    model, device = load_model(
        args.model,
        scale=args.scale,
        num_feat=args.num_feat,
        num_block=args.num_block,
        num_grow_ch=args.num_grow_ch,
        device=args.device,
        half=args.half,
    )
    t_load = time.time() - t0

    if not args.quiet:
        print("  Device: {} | Loaded in {:.1f}s".format(device, t_load))

    outscale = args.outscale if args.outscale is not None else args.scale

    def _progress(current, total):
        if not args.quiet:
            pct = int(100 * current / total)
            print("\r  Processing tile {}/{} ({}%)".format(
                current, total, pct), end="", flush=True)

    if not args.quiet:
        print("Enhancing...")

    t0 = time.time()

    if args.tile > 0:
        result = enhance_tiled(
            model, img, device,
            tile_size=args.tile,
            tile_overlap=args.tile_overlap,
            outscale=outscale,
            half=args.half,
            callback=_progress,
        )
        if not args.quiet:
            print()  
    else:
        result = enhance(
            model, img, device,
            outscale=outscale,
            half=args.half,
        )

    t_enhance = time.time() - t0

    if not args.quiet:
        print("  Output size: {}x{} | Enhanced in {:.1f}s".format(
            result.shape[1], result.shape[0], t_enhance))

    if args.bgr:
        result = result[:, :, ::-1].copy()

    out_pil = Image.fromarray(result)
    out_pil.save(args.output)

    if not args.quiet:
        print("Saved: {}".format(args.output))


if __name__ == "__main__":
    main()
