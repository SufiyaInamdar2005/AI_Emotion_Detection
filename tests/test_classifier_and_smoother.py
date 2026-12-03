"""Tests for EmotionClassifier, PredictionSmoother, and SessionAnalytics."""

import numpy as np

from modules.analytics import SessionAnalytics
from modules.emotion_classifier import EmotionClassifier
from modules.prediction_smoother import PredictionSmoother


def test_onnx_multiface_inference_and_uncertainty():
    clf = EmotionClassifier(
        model_preference="onnx",
        confidence_threshold=0.99,  # Force uncertain flag on synthetic noise
        margin_threshold=0.05,
    )
    if not clf.is_loaded:
        return  # Skip gracefully if offline & model not downloaded

    crop1 = np.random.randint(0, 256, size=(80, 80, 3), dtype=np.uint8)
    crop2 = np.random.randint(0, 256, size=(96, 96, 3), dtype=np.uint8)
    preds = clf.predict_faces([crop1, crop2], face_ids=[1, 2])

    assert len(preds) == 2
    for p in preds:
        assert p is not None
        assert abs(sum(p.all_scores.values()) - 1.0) < 1e-4
        assert p.is_uncertain is True
        assert p.predicted_expression == "Uncertain"


def test_prediction_smoother_ema_and_tracking():
    smoother = PredictionSmoother(method="ema", alpha=0.5, iou_threshold=0.3)
    box1 = (10, 10, 60, 60)
    box2 = (200, 200, 60, 60)

    p1 = np.array([0.8, 0.1, 0.1], dtype=np.float32)
    p2 = np.array([0.1, 0.8, 0.1], dtype=np.float32)
    res1 = smoother.update([box1, box2], [p1, p2])
    assert res1[0][0] == 1 and res1[1][0] == 2

    # Slightly shifted boxes in next frame should keep same track IDs and smooth probabilities
    p1_next = np.array([0.2, 0.7, 0.1], dtype=np.float32)
    p2_next = np.array([0.1, 0.8, 0.1], dtype=np.float32)
    res2 = smoother.update([(12, 12, 60, 60), (198, 202, 60, 60)], [p1_next, p2_next])
    assert res2[0][0] == 1
    assert np.allclose(res2[0][1], [0.5, 0.4, 0.1], atol=1e-4)


def test_session_analytics_tracking():
    clf = EmotionClassifier(model_preference="onnx", confidence_threshold=0.10, margin_threshold=0.0)
    analytics = SessionAnalytics()
    vec = np.zeros(len(clf.class_names), dtype=np.float32)
    vec[0] = 0.9
    if len(vec) > 1:
        vec[1:] = 0.1 / (len(vec) - 1)
    pred = clf.build_prediction(vec, face_id=1)

    analytics.record_analysis("upload", [pred], log_event=True)
    analytics.record_analysis("webcam", [], log_event=True)

    summary = analytics.get_summary_dict()
    assert summary["total_images_analyzed"] == 1
    assert summary["total_frames_analyzed"] == 1
    assert summary["total_faces_detected"] == 1
    assert not analytics.get_distribution_df().empty
    assert len(analytics.get_recent_events_df()) == 2
