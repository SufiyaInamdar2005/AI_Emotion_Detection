"""Tests for FaceDetector engine."""

import numpy as np

from modules.face_detector import FaceDetector, _compute_iou, _non_max_suppression


def test_empty_and_invalid_frames():
    detector = FaceDetector(backend="haar", auto_download_dnn=False)
    assert detector.detect_faces(None) == []
    assert detector.detect_faces(np.empty((0, 0, 3), dtype=np.uint8)) == []
    assert detector.detect_faces(np.zeros((16, 16, 3), dtype=np.uint8)) == []


def test_iou_and_nms():
    b1 = (10, 10, 50, 50)
    b2 = (12, 12, 50, 50)
    b3 = (200, 200, 50, 50)
    assert _compute_iou(b1, b2) > 0.7
    assert _compute_iou(b1, b3) == 0.0

    kept = _non_max_suppression([(b1, 0.9), (b2, 0.7), (b3, 0.8)], iou_threshold=0.4)
    assert len(kept) == 2
    assert kept[0][0] == b1
    assert kept[1][0] == b3


def test_haar_and_dnn_initialization():
    haar_det = FaceDetector(backend="haar", auto_download_dnn=False)
    assert haar_det.active_backend == "haar"

    auto_det = FaceDetector(backend="auto", auto_download_dnn=False)
    assert auto_det.active_backend in ("dnn", "haar")

    blank = np.full((240, 320, 3), 120, dtype=np.uint8)
    assert auto_det.detect_faces(blank) == []
