"""End-to-end tests for image decoding, annotation, and webcam error handling."""

import cv2
import numpy as np

from modules.emotion_classifier import EmotionPrediction
from modules.face_detector import DetectedFace
from modules.webcam_manager import WebcamManager
from utils.helpers import decode_uploaded_image, encode_image_to_png_bytes
from utils.visualization import annotate_frame


def test_decode_and_encode_image():
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    img[:, :] = (40, 180, 90)
    png_bytes = encode_image_to_png_bytes(img)
    decoded, err = decode_uploaded_image(png_bytes)
    assert err is None
    assert decoded is not None
    assert decoded.shape == (100, 120, 3)

    bad_img, bad_err = decode_uploaded_image(b"not-an-image")
    assert bad_img is None
    assert bad_err is not None


def test_annotate_frame_zero_and_multi_face():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    no_face_out = annotate_frame(frame, [], [], show_no_face_banner=True)
    assert no_face_out.shape == frame.shape
    assert not np.array_equal(no_face_out, frame)  # Banner drawn

    face = DetectedFace(face_id=1, bbox=(60, 60, 80, 80), confidence=0.95, detector="dnn")
    pred = EmotionPrediction(
        face_id=1,
        predicted_expression="Happy",
        top_raw_expression="Happy",
        confidence=0.92,
        is_uncertain=False,
        uncertainty_reason=None,
        all_scores={"Happy": 0.92, "Neutral": 0.08},
        raw_probabilities=np.array([0.92, 0.08], dtype=np.float32),
    )
    annotated = annotate_frame(frame, [face], [pred])
    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)


def test_webcam_manager_handles_unavailable_camera():
    mgr = WebcamManager(camera_index=99)
    ok, msg = mgr.start()
    assert ok is False
    assert "Unable to access camera" in msg or "no frames" in msg
    mgr.stop()
