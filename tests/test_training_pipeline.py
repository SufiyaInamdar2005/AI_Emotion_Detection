"""Tests for CNN architecture, dataset CSV loading, leakage prevention, and evaluation."""

import numpy as np
import pandas as pd

from dataset.setup_dataset import inspect_dataset
from modules.image_preprocessor import ImagePreprocessor
from modules.model_evaluation import compute_ece, fit_temperature_scaling
from train import _load_from_csv, build_emotion_cnn


def test_cnn_architecture_shapes():
    model = build_emotion_cnn(input_shape=(48, 48, 1), num_classes=7)
    assert model.input_shape == (None, 48, 48, 1)
    assert model.output_shape == (None, 7)

    sample = np.random.rand(2, 48, 48, 1).astype(np.float32)
    out = model.predict(sample, verbose=0)
    assert out.shape == (2, 7)
    assert np.allclose(np.sum(out, axis=1), 1.0, atol=1e-5)


def test_csv_loader_and_leakage_prevention(tmp_path):
    rng = np.random.default_rng(123)
    rows = []
    # Create 30 distinct training rows + 6 PublicTest + 6 PrivateTest + 1 leaked duplicate
    dup_pixels = " ".join(str(int(v)) for v in rng.integers(0, 255, size=2304))
    rows.append({"emotion": 3, "pixels": dup_pixels, "Usage": "Training"})
    for i in range(29):
        px = " ".join(str(int(v)) for v in rng.integers(0, 255, size=2304))
        rows.append({"emotion": i % 7, "pixels": px, "Usage": "Training"})
    # Duplicate in PublicTest must be dropped to prevent leakage
    rows.append({"emotion": 3, "pixels": dup_pixels, "Usage": "PublicTest"})
    for i in range(6):
        px = " ".join(str(int(v)) for v in rng.integers(0, 255, size=2304))
        rows.append({"emotion": i % 7, "pixels": px, "Usage": "PublicTest"})
    for i in range(6):
        px = " ".join(str(int(v)) for v in rng.integers(0, 255, size=2304))
        rows.append({"emotion": i % 7, "pixels": px, "Usage": "PrivateTest"})

    csv_path = tmp_path / "fer2013.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    ds_info = inspect_dataset(tmp_path)
    assert ds_info["found"] is True
    assert ds_info["format"] == "csv"

    pre = ImagePreprocessor()
    (x_tr, y_tr), (x_va, y_va), (x_te, y_te), stats = _load_from_csv(
        csv_path,
        ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprised", "Neutral"],
        pre,
        val_split=0.15,
        test_split=0.15,
        seed=42,
    )
    assert len(x_tr) == 30
    assert len(x_va) == 6  # Leaked duplicate excluded
    assert len(x_te) == 6
    assert stats["skipped_corrupt"] == 0


def test_temperature_calibration_reduces_or_maintains_ece():
    rng = np.random.default_rng(7)
    y_val = rng.integers(0, 5, size=100)
    probs = np.full((100, 5), 0.01, dtype=np.float32)
    for i, lbl in enumerate(y_val):
        probs[i, lbl] = 0.96
    ece_raw = compute_ece(probs, y_val)
    temp, ece_before, ece_after = fit_temperature_scaling(probs, y_val)
    assert temp > 0
    assert ece_after <= ece_before + 1e-4
    assert ece_raw == ece_before
