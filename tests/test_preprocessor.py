"""Tests for ImagePreprocessor training/inference parity and edge cases."""

import numpy as np
import pytest

from modules.image_preprocessor import ImagePreprocessor, PreprocessingConfig


def test_preprocess_nhwc_grayscale_48x48():
    pre = ImagePreprocessor(
        PreprocessingConfig(
            target_size=(48, 48),
            color_mode="grayscale",
            normalize_mode="zero_one",
            channel_order="nhwc",
        )
    )
    bgr = np.random.randint(0, 256, size=(120, 100, 3), dtype=np.uint8)
    single = pre.preprocess_single(bgr)
    assert single.shape == (48, 48, 1)
    assert single.dtype == np.float32
    assert 0.0 <= float(single.min()) <= float(single.max()) <= 1.0


def test_preprocess_nchw_raw255_64x64():
    pre = ImagePreprocessor(
        PreprocessingConfig(
            target_size=(64, 64),
            color_mode="grayscale",
            normalize_mode="raw_255",
            channel_order="nchw",
        )
    )
    bgr = np.full((90, 90, 3), 200, dtype=np.uint8)
    batched = pre.preprocess_for_inference(bgr)
    assert batched is not None
    assert batched.shape == (1, 1, 64, 64)
    assert np.isclose(float(batched.mean()), 200.0, atol=1.0)


def test_invalid_crops_and_batch_filtering():
    pre = ImagePreprocessor()
    assert pre.preprocess_for_inference(None) is None
    assert pre.preprocess_for_inference(np.zeros((2, 2, 3), dtype=np.uint8)) is None
    with pytest.raises(ValueError):
        pre.preprocess_single(np.empty((0, 0), dtype=np.uint8))

    valid_a = np.full((50, 50, 3), 100, dtype=np.uint8)
    invalid = np.zeros((2, 2, 3), dtype=np.uint8)
    valid_b = np.full((60, 60, 3), 150, dtype=np.uint8)
    batch, indices = pre.preprocess_batch([valid_a, invalid, valid_b])
    assert indices == [0, 2]
    assert batch.shape == (2, 48, 48, 1)


def test_config_roundtrip(tmp_path):
    cfg = PreprocessingConfig(target_size=(48, 48), apply_clahe=True, denoise_kernel_size=5)
    pre = ImagePreprocessor(cfg)
    path = tmp_path / "preproc.json"
    assert pre.save_config(path)
    loaded = ImagePreprocessor.from_json(path)
    assert loaded.cfg.to_dict() == cfg.to_dict()
