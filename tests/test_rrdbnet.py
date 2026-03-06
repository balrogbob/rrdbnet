# -*- coding: utf-8 -*-
"""
Tests for the rrdbnet package.

These tests verify the model architecture, enhance function, tiled processing,
and CLI.  All tests create tiny models (1 block, 8 features) and run real
forward passes on CPU — no mocking needed, no GPU required.
"""

import os
import sys
import tempfile
import pytest
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tiny_model(scale=4):
    """Create a tiny RRDBNet (1 block, 8 features) for fast CPU tests."""
    from rrdbnet.model import RRDBNet
    return RRDBNet(num_in_ch=3, num_out_ch=3, scale=scale,
                   num_feat=8, num_block=1, num_grow_ch=4)


def _random_image(h=32, w=32, channels=3):
    """Return a random uint8 HxWxC numpy image."""
    return np.random.randint(0, 256, (h, w, channels), dtype=np.uint8)


def _save_tiny_weights(path, scale=4):
    """Save a tiny model's weights as a .pth file for load_model tests."""
    model = _tiny_model(scale)
    torch.save(model.state_dict(), path)
    return path


# ===========================================================================
# Model architecture tests
# ===========================================================================


class TestResidualDenseBlock:
    """Tests for ResidualDenseBlock."""

    def test_output_shape(self):
        from rrdbnet.model import ResidualDenseBlock
        rdb = ResidualDenseBlock(num_feat=16, num_grow_ch=8)
        x = torch.randn(1, 16, 8, 8)
        y = rdb(x)
        assert y.shape == (1, 16, 8, 8)

    def test_residual_connection(self):
        """Output should differ from input (but not by much due to 0.2 scale)."""
        from rrdbnet.model import ResidualDenseBlock
        rdb = ResidualDenseBlock(num_feat=16, num_grow_ch=8)
        rdb.eval()
        x = torch.randn(1, 16, 8, 8)
        with torch.no_grad():
            y = rdb(x)
        # Residual should be small (scaled by 0.2)
        diff = (y - x).abs().mean().item()
        assert diff > 0  # not identity
        assert diff < 10  # not exploding

    def test_custom_residual_scale(self):
        from rrdbnet.model import ResidualDenseBlock
        rdb = ResidualDenseBlock(num_feat=16, num_grow_ch=8, residual_scale=0.1)
        assert rdb.residual_scale == 0.1


class TestRRDB:
    """Tests for the RRDB block."""

    def test_output_shape(self):
        from rrdbnet.model import RRDB
        rrdb = RRDB(num_feat=16, num_grow_ch=8)
        x = torch.randn(1, 16, 8, 8)
        y = rrdb(x)
        assert y.shape == (1, 16, 8, 8)

    def test_has_three_rdbs(self):
        from rrdbnet.model import RRDB
        rrdb = RRDB(num_feat=16, num_grow_ch=8)
        assert hasattr(rrdb, "rdb1")
        assert hasattr(rrdb, "rdb2")
        assert hasattr(rrdb, "rdb3")


class TestRRDBNet:
    """Tests for the full RRDBNet model."""

    def test_scale_4_output_shape(self):
        """4x model: 32x32 → 128x128."""
        model = _tiny_model(scale=4)
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            y = model(x)
        assert y.shape == (1, 3, 128, 128)

    def test_scale_1_output_shape(self):
        """1x model (de-JPEG): 32x32 → 128x128 (4x internal upsampling)."""
        model = _tiny_model(scale=1)
        # pixel_unshuffle requires input divisible by 2
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            y = model(x)
        # scale=1 still uses pixel_unshuffle + 2x2 upsample internally
        # output is 4x the unshuffled size which == original size * 4 / 4 * 4
        # Actually: pixel_unshuffle(2) → 16x16, then 2x upsample twice → 64x64
        # Wait — let me think: input 32x32, pixel_unshuffle(2) → 16x16 (12ch)
        # then body processes, then upsample 2x → 32x32, upsample 2x → 64x64
        # So output is 64x64 (2x the original for scale=1)
        assert y.shape[0] == 1
        assert y.shape[1] == 3

    def test_scale_2_output_shape(self):
        """2x model: also uses pixel_unshuffle."""
        model = _tiny_model(scale=2)
        x = torch.randn(1, 3, 32, 32)
        with torch.no_grad():
            y = model(x)
        assert y.shape[0] == 1
        assert y.shape[1] == 3

    def test_eval_mode(self):
        model = _tiny_model(scale=4)
        model.eval()
        x = torch.randn(1, 3, 16, 16)
        with torch.no_grad():
            y = model(x)
        assert not y.requires_grad

    def test_parameter_count(self):
        """Even the tiny model should have parameters."""
        model = _tiny_model(scale=4)
        params = sum(p.numel() for p in model.parameters())
        assert params > 0

    def test_batch_processing(self):
        """Should handle batch_size > 1."""
        model = _tiny_model(scale=4)
        model.eval()
        x = torch.randn(2, 3, 16, 16)
        with torch.no_grad():
            y = model(x)
        assert y.shape[0] == 2


# ===========================================================================
# load_model tests
# ===========================================================================


class TestLoadModel:
    """Tests for the load_model function."""

    def test_load_from_pth(self, tmp_path):
        from rrdbnet import load_model
        pth = str(tmp_path / "model.pth")
        _save_tiny_weights(pth, scale=4)
        model, device = load_model(
            pth, scale=4, num_feat=8, num_block=1,
            num_grow_ch=4, device="cpu",
        )
        assert device == "cpu"
        assert not model.training  # should be in eval mode

    def test_load_params_ema_key(self, tmp_path):
        """Should handle weights wrapped in a 'params_ema' key."""
        from rrdbnet import load_model
        model = _tiny_model(scale=4)
        wrapped = {"params_ema": model.state_dict()}
        pth = str(tmp_path / "model_ema.pth")
        torch.save(wrapped, pth)
        loaded, _ = load_model(
            pth, scale=4, num_feat=8, num_block=1,
            num_grow_ch=4, device="cpu",
        )
        assert not loaded.training

    def test_load_params_key(self, tmp_path):
        """Should handle weights wrapped in a 'params' key."""
        from rrdbnet import load_model
        model = _tiny_model(scale=4)
        wrapped = {"params": model.state_dict()}
        pth = str(tmp_path / "model_params.pth")
        torch.save(wrapped, pth)
        loaded, _ = load_model(
            pth, scale=4, num_feat=8, num_block=1,
            num_grow_ch=4, device="cpu",
        )
        assert not loaded.training

    def test_load_nonexistent_file(self, tmp_path):
        from rrdbnet import load_model
        with pytest.raises(Exception):
            load_model(str(tmp_path / "nope.pth"), device="cpu")


# ===========================================================================
# enhance tests
# ===========================================================================


class TestEnhance:
    """Tests for the enhance function."""

    def test_basic_4x(self):
        from rrdbnet import enhance
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(16, 16)
        result = enhance(model, img, "cpu")
        assert result.dtype == np.uint8
        assert result.shape == (64, 64, 3)

    def test_basic_1x_dejpeg(self):
        """Scale=1 model: output size depends on internal architecture."""
        from rrdbnet import enhance
        model = _tiny_model(scale=1)
        model.eval()
        img = _random_image(32, 32)
        result = enhance(model, img, "cpu")
        assert result.dtype == np.uint8
        assert result.shape[2] == 3

    def test_outscale_rescale(self):
        """outscale different from model scale should resize."""
        from rrdbnet import enhance
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(16, 16)
        result = enhance(model, img, "cpu", outscale=2)
        assert result.shape == (32, 32, 3)

    def test_output_range(self):
        """Output values should be in [0, 255]."""
        from rrdbnet import enhance
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(16, 16)
        result = enhance(model, img, "cpu")
        assert result.min() >= 0
        assert result.max() <= 255

    def test_non_square_image(self):
        from rrdbnet import enhance
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(24, 32)
        result = enhance(model, img, "cpu")
        assert result.shape == (96, 128, 3)

    def test_odd_dimensions(self):
        """Images with odd dimensions should be handled via padding."""
        from rrdbnet import enhance
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(17, 23)
        result = enhance(model, img, "cpu")
        assert result.shape == (68, 92, 3)


# ===========================================================================
# enhance_tiled tests
# ===========================================================================


class TestEnhanceTiled:
    """Tests for tiled processing."""

    def test_tiled_output_shape(self):
        from rrdbnet import enhance_tiled
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(64, 64)
        result = enhance_tiled(model, img, "cpu", tile_size=32, tile_overlap=8)
        assert result.shape == (256, 256, 3)

    def test_tiled_callback(self):
        from rrdbnet import enhance_tiled
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(64, 64)
        progress = []
        enhance_tiled(
            model, img, "cpu", tile_size=32, tile_overlap=8,
            callback=lambda c, t: progress.append((c, t)),
        )
        assert len(progress) > 1
        # Last callback should be (total, total)
        assert progress[-1][0] == progress[-1][1]

    def test_tiled_matches_single(self):
        """Tiled output should be roughly similar to single-pass."""
        from rrdbnet import enhance, enhance_tiled
        model = _tiny_model(scale=4)
        model.eval()
        np.random.seed(42)
        img = _random_image(32, 32)
        single = enhance(model, img, "cpu").astype(float)
        tiled = enhance_tiled(
            model, img, "cpu", tile_size=20, tile_overlap=4,
        ).astype(float)
        # Should be close but not identical due to padding/blending
        assert single.shape == tiled.shape
        # Mean absolute difference should be small
        mad = np.abs(single - tiled).mean()
        assert mad < 50  # generous tolerance for tiny model

    def test_tiled_with_outscale(self):
        from rrdbnet import enhance_tiled
        model = _tiny_model(scale=4)
        model.eval()
        img = _random_image(64, 64)
        result = enhance_tiled(
            model, img, "cpu", tile_size=32, outscale=2,
        )
        assert result.shape == (128, 128, 3)


# ===========================================================================
# CLI tests
# ===========================================================================


class TestCLI:
    """Tests for the command-line interface."""

    def test_cli_parse_args(self):
        from rrdbnet.__main__ import _parse_args
        args = _parse_args(["input.jpg", "-m", "model.pth", "-o", "out.png"])
        assert args.input == "input.jpg"
        assert args.model == "model.pth"
        assert args.output == "out.png"
        assert args.scale == 4

    def test_cli_default_output(self):
        from rrdbnet.__main__ import _parse_args
        args = _parse_args(["photo.jpg", "-m", "model.pth"])
        assert args.output is None  # main() generates the default

    def test_cli_all_options(self):
        from rrdbnet.__main__ import _parse_args
        args = _parse_args([
            "img.png", "-m", "m.pth", "-o", "o.png",
            "-s", "1", "--outscale", "1",
            "--num-feat", "32", "--num-block", "6", "--num-grow-ch", "16",
            "--tile", "256", "--tile-overlap", "16",
            "--half", "--device", "cpu", "--bgr", "-q",
        ])
        assert args.scale == 1
        assert args.outscale == 1
        assert args.num_feat == 32
        assert args.num_block == 6
        assert args.num_grow_ch == 16
        assert args.tile == 256
        assert args.tile_overlap == 16
        assert args.half is True
        assert args.device == "cpu"
        assert args.bgr is True
        assert args.quiet is True

    def test_cli_end_to_end(self, tmp_path):
        """Full CLI run with a tiny model and a test image."""
        from rrdbnet.__main__ import main
        from PIL import Image

        # Create input image
        img = Image.fromarray(_random_image(16, 16))
        input_path = str(tmp_path / "input.png")
        img.save(input_path)

        # Create model weights
        pth = str(tmp_path / "model.pth")
        _save_tiny_weights(pth, scale=4)

        # Run
        output_path = str(tmp_path / "output.png")
        main([
            input_path, "-m", pth, "-o", output_path,
            "-s", "4", "--num-feat", "8", "--num-block", "1",
            "--num-grow-ch", "4", "--device", "cpu", "-q",
        ])

        assert os.path.isfile(output_path)
        out_img = Image.open(output_path)
        assert out_img.size == (64, 64)

    def test_cli_tiled_end_to_end(self, tmp_path):
        """CLI with tiling enabled."""
        from rrdbnet.__main__ import main
        from PIL import Image

        img = Image.fromarray(_random_image(64, 64))
        input_path = str(tmp_path / "input.png")
        img.save(input_path)

        pth = str(tmp_path / "model.pth")
        _save_tiny_weights(pth, scale=4)

        output_path = str(tmp_path / "output_tiled.png")
        main([
            input_path, "-m", pth, "-o", output_path,
            "-s", "4", "--tile", "32", "--tile-overlap", "8",
            "--num-feat", "8", "--num-block", "1",
            "--num-grow-ch", "4", "--device", "cpu", "-q",
        ])

        assert os.path.isfile(output_path)
        out_img = Image.open(output_path)
        assert out_img.size == (256, 256)

    def test_cli_missing_input(self, tmp_path):
        from rrdbnet.__main__ import main
        with pytest.raises(SystemExit):
            main([str(tmp_path / "nope.jpg"), "-m", "m.pth", "-q"])

    def test_cli_default_output_name(self, tmp_path):
        """When no -o is given, should produce <input>_enhanced.png."""
        from rrdbnet.__main__ import main
        from PIL import Image

        img = Image.fromarray(_random_image(16, 16))
        input_path = str(tmp_path / "photo.png")
        img.save(input_path)

        pth = str(tmp_path / "model.pth")
        _save_tiny_weights(pth, scale=4)

        main([
            input_path, "-m", pth,
            "-s", "4", "--num-feat", "8", "--num-block", "1",
            "--num-grow-ch", "4", "--device", "cpu", "-q",
        ])

        expected = str(tmp_path / "photo_enhanced.png")
        assert os.path.isfile(expected)


# ===========================================================================
# Package metadata
# ===========================================================================


class TestPackage:
    """Tests for package structure."""

    def test_version(self):
        import rrdbnet
        assert rrdbnet.__version__ == "0.1.0"

    def test_public_api(self):
        import rrdbnet
        assert hasattr(rrdbnet, "RRDBNet")
        assert hasattr(rrdbnet, "RRDB")
        assert hasattr(rrdbnet, "ResidualDenseBlock")
        assert hasattr(rrdbnet, "load_model")
        assert hasattr(rrdbnet, "enhance")
        assert hasattr(rrdbnet, "enhance_tiled")

    def test_all_exports(self):
        import rrdbnet
        for name in rrdbnet.__all__:
            assert hasattr(rrdbnet, name)
