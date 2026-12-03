"""AI EMOTION DETECTION SYSTEM - Professional Streamlit Dashboard."""

from __future__ import annotations

import html
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from dataset.setup_dataset import inspect_dataset
from modules.analytics import SessionAnalytics
from modules.emotion_classifier import EmotionClassifier, EmotionPrediction
from modules.face_detector import DetectedFace, FaceDetector
from modules.prediction_smoother import PredictionSmoother
from modules.webcam_manager import WebcamManager
from utils.helpers import (
    decode_uploaded_image,
    encode_image_to_png_bytes,
    load_json,
    utc_timestamp_iso,
)
from utils.visualization import (
    annotate_frame,
    build_confusion_matrix_plotly,
    build_distribution_bar_chart,
    build_distribution_pie_chart,
    build_score_breakdown_chart,
    build_training_curves_plotly,
)

st.set_page_config(
    page_title="AI EMOTION DETECTION SYSTEM",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    "Home Dashboard",
    "Live Emotion Detection",
    "Upload Image Analysis",
    "Emotion Analytics",
    "Model Performance",
    "Settings",
    "About Project",
]


def _load_custom_css() -> None:
    css_path = config.ASSETS_DIR / "styles.css"
    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def _init_session_state() -> None:
    if "settings" not in st.session_state:
        st.session_state.settings = {
            "model_preference": "auto",
            "detector_backend": config.DEFAULT_FACE_DETECTOR_BACKEND,
            "detection_confidence": config.DEFAULT_DETECTION_CONFIDENCE,
            "confidence_threshold": config.DEFAULT_CONFIDENCE_THRESHOLD,
            "margin_threshold": config.DEFAULT_MARGIN_THRESHOLD,
            "smoothing_method": "ema",
            "smoothing_alpha": config.DEFAULT_SMOOTHING_ALPHA,
            "smoothing_window": config.DEFAULT_SMOOTHING_WINDOW,
            "detection_scale": config.DEFAULT_DETECTION_SCALE,
            "process_every_n_frames": config.DEFAULT_PROCESS_EVERY_N_FRAMES,
            "enhance_lighting": True,
            "mirror_webcam": True,
            "camera_index": config.DEFAULT_CAMERA_INDEX,
        }

    if "analytics" not in st.session_state:
        st.session_state.analytics = SessionAnalytics()

    if "camera_active" not in st.session_state:
        st.session_state.camera_active = False

    if "webcam_manager" not in st.session_state:
        st.session_state.webcam_manager = None

    if "smoother" not in st.session_state:
        st.session_state.smoother = PredictionSmoother()

    if "last_camera_error" not in st.session_state:
        st.session_state.last_camera_error = None


@st.cache_resource(show_spinner=False)
def _get_face_detector(
    backend: str,
    detection_confidence: float,
    detection_scale: float,
    enhance_lighting: bool,
) -> FaceDetector:
    return FaceDetector(
        backend=backend,
        confidence_threshold=detection_confidence,
        detection_scale=detection_scale,
        enhance_lighting=enhance_lighting,
        auto_download_dnn=False,
    )


@st.cache_resource(show_spinner=False)
def _get_emotion_classifier(
    model_preference: str,
    confidence_threshold: float,
    margin_threshold: float,
) -> EmotionClassifier:
    return EmotionClassifier(
        model_preference=model_preference,
        confidence_threshold=confidence_threshold,
        margin_threshold=margin_threshold,
    )


def _stop_webcam_if_running() -> None:
    mgr: Optional[WebcamManager] = st.session_state.get("webcam_manager")
    if mgr is not None:
        mgr.stop()
    st.session_state.camera_active = False
    st.session_state.smoother.reset()


def _render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    safe_label = html.escape(label)
    safe_value = html.escape(value)
    safe_sub = html.escape(subtitle)
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{safe_label}</div>
            <div class="kpi-value">{safe_value}</div>
            <div class="kpi-sub">{safe_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_face_result_card(pred: EmotionPrediction) -> None:
    badge_cls = "badge-uncertain" if pred.is_uncertain else "badge-confident"
    status_text = "Low Confidence / Uncertain" if pred.is_uncertain else "Confident Estimate"
    color_hex = config.EMOTION_COLORS_HEX.get(pred.predicted_expression, "#38bdf8")
    cal_label = "Calibrated" if pred.calibration_applied else "Raw Softmax"

    note_html = (
        f"<div style='color:#fbbf24;font-size:0.82rem;margin-top:0.35rem;'>"
        f"{html.escape(pred.uncertainty_reason)}</div>"
        if pred.uncertainty_reason
        else ""
    )

    st.markdown(
        f"""
        <div class="face-card" style="border-left: 4px solid {color_hex};">
            <div class="face-card-header">
                <strong style="color:#f8fafc;">Detected Face: {pred.face_id}</strong>
                <span class="badge-pill {badge_cls}">{status_text}</span>
            </div>
            <div style="font-size:0.95rem;color:#e2e8f0;">
                Predicted Expression: <strong style="color:{color_hex};">{html.escape(pred.predicted_expression)}</strong>
                <span style="color:#94a3b8;font-size:0.82rem;"> (Estimated facial expression)</span>
            </div>
            <div style="font-size:0.9rem;color:#cbd5e1;margin-top:0.2rem;">
                Model Score: <strong>{pred.confidence * 100:.1f}%</strong>
                <span style="color:#64748b;font-size:0.8rem;"> &bull; {cal_label}</span>
            </div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_header(title_extra: str = "") -> None:
    subtitle = (
        "Real-time computer vision & deep learning system for estimating visible facial expressions."
        if not title_extra
        else title_extra
    )
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">AI EMOTION DETECTION SYSTEM</div>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        <div class="disclaimer-box">
            <strong>Responsible AI Notice:</strong> {html.escape(config.RESPONSIBLE_AI_DISCLAIMER)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _page_home(detector: FaceDetector, classifier: EmotionClassifier) -> None:
    _render_header()
    analytics: SessionAnalytics = st.session_state.analytics
    summary = analytics.get_summary_dict()

    mgr: Optional[WebcamManager] = st.session_state.get("webcam_manager")
    cam_status = mgr.status if (mgr is not None and st.session_state.camera_active) else "Stopped"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card(
            "Faces Detected (Session)",
            f"{summary['total_faces_detected']:,}",
            f"Uncertain: {summary['uncertain_predictions']}",
        )
    with c2:
        _render_kpi_card(
            "Analyzed Frames / Images",
            f"{summary['total_analyzed_items']:,}",
            f"Frames: {summary['total_frames_analyzed']} | Images: {summary['total_images_analyzed']}",
        )
    with c3:
        _render_kpi_card(
            "Camera Status",
            cam_status,
            f"Detector: {detector.active_backend.upper()}",
        )
    with c4:
        model_label = classifier.model_name if classifier.is_loaded else "Not Loaded"
        model_sub = classifier.model_source if classifier.is_loaded else "Setup required"
        _render_kpi_card("Model Status", model_label, model_sub)

    if not classifier.is_loaded:
        st.warning(classifier.status_message)
        if st.button("Download Pretrained ONNX FER+ Model (Apache-2.0)", type="primary"):
            with st.spinner("Downloading ONNX Model Zoo FER+ weights..."):
                ok, msg = EmotionClassifier.ensure_pretrained_onnx()
            if ok:
                st.cache_resource.clear()
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    col_left, col_right = st.columns([1.2, 1.0])
    with col_left:
        st.markdown('<div class="section-header">Session Expression Distribution</div>', unsafe_allow_html=True)
        dist_df = analytics.get_distribution_df()
        st.plotly_chart(build_distribution_bar_chart(dist_df), width="stretch")

    with col_right:
        st.markdown('<div class="section-header">Recent Analysis Activity</div>', unsafe_allow_html=True)
        events_df = analytics.get_recent_events_df(limit=12)
        if events_df.empty:
            st.info(
                "No frames or images analyzed yet in this session. Start **Live Emotion Detection** "
                "or upload an image in **Upload Image Analysis**."
            )
        else:
            st.dataframe(events_df, width="stretch", hide_index=True)

    st.markdown('<div class="section-header">System Readiness</div>', unsafe_allow_html=True)
    ds_info = inspect_dataset(config.DATASET_DIR)
    r1, r2, r3 = st.columns(3)
    with r1:
        st.info(f"**Face Detector:** {detector.status_message}")
    with r2:
        if classifier.is_loaded:
            st.success(f"**Classifier:** {classifier.status_message}")
        else:
            st.error("**Classifier:** No model loaded yet.")
    with r3:
        if ds_info.get("found"):
            st.success(f"**FER2013 Dataset:** {ds_info.get('message')}")
        else:
            st.warning("**FER2013 Dataset:** Not placed in `dataset/` yet (optional for pretrained ONNX inference, required for `train.py`).")


def _page_live_detection(detector: FaceDetector, classifier: EmotionClassifier) -> None:
    _render_header("Live Webcam Stream — Real-time face detection, temporal smoothing & expression estimation.")
    settings = st.session_state.settings
    analytics: SessionAnalytics = st.session_state.analytics

    if not classifier.is_loaded:
        st.error(classifier.status_message)
        return

    ctrl1, ctrl2, ctrl3 = st.columns([1, 1, 2.5])
    with ctrl1:
        start_clicked = st.button("▶ Start Camera", type="primary", use_container_width=True)
    with ctrl2:
        stop_clicked = st.button("⏹ Stop Camera", use_container_width=True)
    with ctrl3:
        st.caption(
            f"Backend: `{detector.active_backend.upper()}` | Model: `{classifier.model_name}` | "
            f"Smoothing: `{settings['smoothing_method'].upper()}` | "
            f"Threshold: `{int(settings['confidence_threshold'] * 100)}%`"
        )

    if stop_clicked:
        _stop_webcam_if_running()
        st.session_state.last_camera_error = None

    if start_clicked and not st.session_state.camera_active:
        _stop_webcam_if_running()
        mgr = WebcamManager(
            camera_index=int(settings["camera_index"]),
            mirror_frame=bool(settings["mirror_webcam"]),
        )
        ok, msg = mgr.start()
        if ok:
            st.session_state.webcam_manager = mgr
            st.session_state.camera_active = True
            st.session_state.last_camera_error = None
            st.session_state.smoother = PredictionSmoother(
                method=settings["smoothing_method"],
                alpha=float(settings["smoothing_alpha"]),
                window_size=int(settings["smoothing_window"]),
            )
        else:
            st.session_state.last_camera_error = msg
            st.session_state.camera_active = False

    if st.session_state.last_camera_error:
        st.error(st.session_state.last_camera_error)

    # Metric placeholders
    m1, m2, m3, m4 = st.columns(4)
    fps_ph = m1.empty()
    status_ph = m2.empty()
    faces_ph = m3.empty()
    top_expr_ph = m4.empty()

    video_col, cards_col = st.columns([1.65, 1.0])
    frame_ph = video_col.empty()
    cards_ph = cards_col.empty()

    if not st.session_state.camera_active:
        fps_ph.metric("Stream FPS", "0.0")
        status_ph.metric("Camera Status", "Disconnected")
        faces_ph.metric("Faces Detected", "0")
        top_expr_ph.metric("Primary Estimate", "—")
        frame_ph.info(
            "Camera is stopped. Click **Start Camera** above to begin local real-time facial expression detection."
        )
        return

    mgr: Optional[WebcamManager] = st.session_state.get("webcam_manager")
    if mgr is None:
        st.session_state.camera_active = False
        st.warning("Webcam manager unavailable. Click Start Camera to retry.")
        return

    smoother: PredictionSmoother = st.session_state.smoother
    smoother.method = settings["smoothing_method"]
    smoother.alpha = float(settings["smoothing_alpha"])
    smoother.window_size = int(settings["smoothing_window"])

    stride = max(1, int(settings["process_every_n_frames"]))
    last_frame_id = -1
    processed_count = 0
    cached_faces: List[DetectedFace] = []
    cached_preds: List[Optional[EmotionPrediction]] = []
    cached_ids: List[int] = []
    loop_times: List[float] = []

    try:
        while st.session_state.camera_active:
            if not mgr.is_running:
                err = mgr.error_message or "Webcam stream stopped unexpectedly."
                st.session_state.last_camera_error = err
                _stop_webcam_if_running()
                st.error(err)
                break

            frame, frame_id = mgr.get_latest_frame()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.01)
                continue

            last_frame_id = frame_id
            processed_count += 1
            t_start = time.perf_counter()

            if processed_count == 1 or (processed_count % stride == 0):
                faces = detector.detect_faces(frame, extract_crops=True)
                crops = [f.crop for f in faces if f.crop is not None]
                valid_faces = [f for f in faces if f.crop is not None]

                preds_out: List[Optional[EmotionPrediction]] = []
                display_ids: List[int] = []

                if valid_faces:
                    raw_vecs = classifier.predict_raw_batch(crops)
                    matched_boxes = []
                    matched_probs = []
                    matched_indices = []
                    for i, vec in enumerate(raw_vecs):
                        if vec is not None:
                            matched_boxes.append(valid_faces[i].bbox)
                            matched_probs.append(vec)
                            matched_indices.append(i)

                    smoothed_list = smoother.update(matched_boxes, matched_probs)
                    preds_out = [None] * len(valid_faces)
                    display_ids = [f.face_id for f in valid_faces]
                    for list_pos, orig_i in enumerate(matched_indices):
                        track_id, smooth_probs = smoothed_list[list_pos]
                        display_ids[orig_i] = track_id
                        preds_out[orig_i] = classifier.build_prediction(
                            smooth_probs, face_id=track_id
                        )
                else:
                    smoother.update([], [])

                cached_faces = valid_faces
                cached_preds = preds_out
                cached_ids = display_ids

                # Record analytics every 5th processed frame to keep event log meaningful
                valid_preds = [p for p in preds_out if p is not None]
                analytics.record_analysis(
                    source="webcam",
                    predictions=valid_preds,
                    log_event=(processed_count % 10 == 1),
                )

            annotated = annotate_frame(
                frame,
                cached_faces,
                cached_preds,
                display_ids=cached_ids,
                show_no_face_banner=True,
            )
            annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_ph.image(annotated_rgb, channels="RGB", width="stretch")

            now = time.perf_counter()
            loop_times.append(now)
            if len(loop_times) > 20:
                loop_times.pop(0)
            display_fps = (
                (len(loop_times) - 1) / (loop_times[-1] - loop_times[0])
                if len(loop_times) >= 2 and (loop_times[-1] - loop_times[0]) > 0
                else mgr.capture_fps
            )

            fps_ph.metric("Stream FPS", f"{display_fps:.1f}")
            status_ph.metric("Camera Status", mgr.status)
            faces_ph.metric("Faces Detected", str(len(cached_faces)))
            valid_cached = [p for p in cached_preds if p is not None]
            if valid_cached:
                top_expr_ph.metric(
                    "Primary Estimate",
                    f"{valid_cached[0].predicted_expression} ({valid_cached[0].confidence * 100:.0f}%)",
                )
            else:
                top_expr_ph.metric("Primary Estimate", "No Face")

            with cards_ph.container():
                st.markdown("**Live Face Estimates**")
                if not valid_cached:
                    st.info("No face currently detected in frame.")
                else:
                    for pred in valid_cached[:4]:
                        _render_face_result_card(pred)

            # Yield briefly so Streamlit UI stop events stay responsive
            time.sleep(0.015)
    except Exception as exc:
        _stop_webcam_if_running()
        st.error(f"Live stream encountered an error: {exc}")


def _page_upload_analysis(detector: FaceDetector, classifier: EmotionClassifier) -> None:
    _render_header("Upload Image Analysis — Multi-face detection, expression breakdown & export.")
    analytics: SessionAnalytics = st.session_state.analytics

    if not classifier.is_loaded:
        st.error(classifier.status_message)
        return

    uploaded = st.file_uploader(
        "Upload a JPG, JPEG, or PNG image",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=False,
    )

    if uploaded is None:
        st.info("Upload a photo containing one or more faces to analyze visible facial expressions.")
        return

    file_bytes = uploaded.getvalue()
    bgr_image, err = decode_uploaded_image(file_bytes)
    if err or bgr_image is None:
        st.error(err or "Unable to decode the uploaded image.")
        return

    try:
        faces = detector.detect_faces(bgr_image, extract_crops=True)
        valid_faces = [f for f in faces if f.crop is not None]
        crops = [f.crop for f in valid_faces if f.crop is not None]
        predictions = classifier.predict_faces(
            crops, face_ids=[f.face_id for f in valid_faces]
        )
        valid_preds = [p for p in predictions if p is not None]
    except Exception as exc:
        st.error(f"Image analysis failed: {exc}")
        return

    # Record once per unique upload (using file digest in session state to avoid double-counting on UI interactions)
    upload_sig = f"{uploaded.name}:{len(file_bytes)}"
    if st.session_state.get("last_uploaded_sig") != upload_sig:
        analytics.record_analysis(source="upload", predictions=valid_preds, log_event=True)
        st.session_state.last_uploaded_sig = upload_sig

    annotated_bgr = annotate_frame(
        bgr_image,
        valid_faces,
        predictions,
        show_no_face_banner=True,
    )

    col_orig, col_ann = st.columns(2)
    with col_orig:
        st.markdown("**Original Image**")
        st.image(cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB), channels="RGB", width="stretch")
    with col_ann:
        st.markdown("**Annotated Detection Result**")
        st.image(
            cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )

    if not valid_faces:
        st.warning(
            "No faces were detected in this image. Try a clearer front-facing photo, brighter lighting, "
            "or lower the detection confidence threshold in **Settings**."
        )
        return

    # Download & explicit opt-in local save (privacy-respecting)
    png_bytes = encode_image_to_png_bytes(annotated_bgr)
    dl_col1, dl_col2 = st.columns([1, 1])
    with dl_col1:
        st.download_button(
            label="⬇ Download Annotated Image (PNG)",
            data=png_bytes,
            file_name=f"emotion_annotated_{Path(uploaded.name).stem}.png",
            mime="image/png",
            type="primary",
            use_container_width=True,
        )
    with dl_col2:
        if st.button("💾 Save Annotated Image Locally (Opt-in)", use_container_width=True):
            out_path = config.ANNOTATED_IMAGES_DIR / f"annotated_{int(time.time())}_{Path(uploaded.name).stem}.png"
            out_path.write_bytes(png_bytes)
            st.success(f"Saved annotated image to `{out_path}`.")

    # Summary of detected categories
    st.markdown('<div class="section-header">Detected Expression Summary</div>', unsafe_allow_html=True)
    counts = pd.Series([p.predicted_expression for p in valid_preds]).value_counts().reset_index()
    counts.columns = ["Estimated Expression", "Faces"]
    st.dataframe(counts, width="stretch", hide_index=True)

    st.markdown('<div class="section-header">Per-Face Structured Predictions</div>', unsafe_allow_html=True)
    for pred in valid_preds:
        c_left, c_right = st.columns([1.0, 1.35])
        with c_left:
            _render_face_result_card(pred)
            st.code(pred.formatted_summary(), language="text")
        with c_right:
            st.plotly_chart(
                build_score_breakdown_chart(
                    pred.all_scores, f"Face {pred.face_id} — Class Probability Scores"
                ),
                width="stretch",
            )


def _page_analytics() -> None:
    _render_header("Emotion Analytics — Session-wide expression statistics and activity logs.")
    analytics: SessionAnalytics = st.session_state.analytics
    summary = analytics.get_summary_dict()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card("Total Faces Detected", f"{summary['total_faces_detected']:,}")
    with c2:
        _render_kpi_card("Dominant Expression", str(summary["dominant_expression"]))
    with c3:
        _render_kpi_card("Average Model Score", f"{summary['average_confidence'] * 100:.1f}%")
    with c4:
        _render_kpi_card("Low-Confidence Count", f"{summary['uncertain_predictions']:,}")

    dist_df = analytics.get_distribution_df()
    col_bar, col_pie = st.columns(2)
    with col_bar:
        st.plotly_chart(build_distribution_bar_chart(dist_df), width="stretch")
    with col_pie:
        st.plotly_chart(build_distribution_pie_chart(dist_df), width="stretch")

    st.markdown('<div class="section-header">Expression Counts & Session Log</div>', unsafe_allow_html=True)
    t_left, t_right = st.columns([1, 1.4])
    with t_left:
        if dist_df.empty:
            st.info("No expression counts recorded yet.")
        else:
            st.dataframe(dist_df, width="stretch", hide_index=True)
            csv_data = dist_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export Expression Counts (CSV)",
                data=csv_data,
                file_name="session_expression_counts.csv",
                mime="text/csv",
            )
    with t_right:
        events_df = analytics.get_recent_events_df(limit=30)
        if events_df.empty:
            st.info("No recent analysis events recorded.")
        else:
            st.dataframe(events_df, width="stretch", hide_index=True)

    if st.button("Reset Session Statistics"):
        analytics.reset()
        st.session_state.pop("last_uploaded_sig", None)
        st.success("Session analytics cleared.")
        st.rerun()


def _page_model_performance(classifier: EmotionClassifier) -> None:
    _render_header("Model Performance — Verified training curves, evaluation metrics & calibration.")

    report = load_json(config.EVALUATION_REPORT_PATH)
    history = load_json(config.TRAINING_HISTORY_PATH)

    if not isinstance(report, dict):
        st.info(
            "No locally trained Keras CNN evaluation report (`outputs/reports/evaluation_report.json`) was found. "
            "Per project integrity rules, no accuracy or loss figures are fabricated."
        )
        if classifier.is_loaded and classifier.backend == "onnx":
            st.markdown(
                f"**Active Inference Model:** `{classifier.model_name}` ({classifier.model_source}). "
                "Pretrained external weights do not include local FER2013 train/validation/test logs."
            )
        st.markdown('<div class="section-header">Train & Evaluate Your Custom CNN on FER2013</div>', unsafe_allow_html=True)
        st.code(
            "python dataset/setup_dataset.py --validate\npython train.py --epochs 50 --batch-size 64",
            language="bash",
        )
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tr_acc = report.get("train_accuracy")
        tr_loss = report.get("train_loss")
        _render_kpi_card(
            "Training Accuracy",
            f"{tr_acc * 100:.2f}%" if tr_acc is not None else "N/A",
            f"Train Loss: {tr_loss:.4f}" if tr_loss is not None else "",
        )
    with c2:
        val_acc = report.get("val_accuracy")
        val_loss = report.get("val_loss")
        _render_kpi_card(
            "Validation Accuracy",
            f"{val_acc * 100:.2f}%" if val_acc is not None else "N/A",
            f"Val Loss: {val_loss:.4f}" if val_loss is not None else "",
        )
    with c3:
        te_acc = report.get("test_accuracy")
        te_loss = report.get("test_loss")
        _render_kpi_card(
            "Test Accuracy",
            f"{te_acc * 100:.2f}%" if te_acc is not None else "N/A",
            f"Test Loss: {te_loss:.4f}" if te_loss is not None else "",
        )
    with c4:
        macro_f1 = report.get("macro_f1")
        cal_t = report.get("calibration_temperature", 1.0)
        _render_kpi_card(
            "Macro F1-Score",
            f"{macro_f1:.4f}" if macro_f1 is not None else "N/A",
            f"Calibration T = {cal_t:.3f}",
        )

    st.caption(
        f"Evaluated at {report.get('evaluated_at', 'N/A')} | Epochs trained: {report.get('epochs_trained', 'N/A')} | "
        f"Raw Test ECE: {report.get('test_ece_raw', 0.0):.4f} -> Calibrated Test ECE: {report.get('test_ece_calibrated', 0.0):.4f}. "
        "Note: Raw neural-network softmax outputs are uncalibrated confidence scores; post-hoc temperature scaling "
        "fitted on held-out validation data improves probability calibration."
    )

    g_left, g_right = st.columns(2)
    with g_left:
        if isinstance(history, dict) and history:
            st.plotly_chart(build_training_curves_plotly(history), width="stretch")
        else:
            st.info("Training history curves not available.")
    with g_right:
        cm = report.get("confusion_matrix")
        cnames = report.get("class_names", [])
        if cm and cnames:
            st.plotly_chart(build_confusion_matrix_plotly(cm, cnames), width="stretch")

    st.markdown('<div class="section-header">Per-Class Classification Report</div>', unsafe_allow_html=True)
    per_class = report.get("per_class_metrics", [])
    if per_class:
        df_cls = pd.DataFrame(per_class)
        st.dataframe(df_cls, width="stretch", hide_index=True)


def _page_settings() -> None:
    _render_header("Settings — Configure face detection, model backend, thresholds & real-time optimization.")
    settings = st.session_state.settings

    with st.form("settings_form"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Model & Confidence")
            model_pref = st.selectbox(
                "Emotion Model Preference",
                options=["auto", "keras", "onnx"],
                index=["auto", "keras", "onnx"].index(settings["model_preference"]),
                help="`auto` prefers a locally trained Keras CNN (`emotion_model.keras`) and falls back to the Apache-2.0 ONNX FER+ model.",
            )
            conf_thresh = st.slider(
                "Minimum Confidence Threshold",
                min_value=0.20,
                max_value=0.90,
                value=float(settings["confidence_threshold"]),
                step=0.05,
                help="Predictions below this score are marked `Uncertain`.",
            )
            margin_thresh = st.slider(
                "Top-2 Ambiguity Margin Threshold",
                min_value=0.00,
                max_value=0.35,
                value=float(settings["margin_threshold"]),
                step=0.02,
                help="If top two class probabilities differ by less than this margin, mark `Uncertain`.",
            )

            st.markdown("#### Temporal Smoothing (Webcam)")
            smooth_method = st.selectbox(
                "Smoothing Method",
                options=["ema", "rolling_window"],
                index=["ema", "rolling_window"].index(settings["smoothing_method"]),
            )
            smooth_alpha = st.slider(
                "EMA Alpha (responsiveness vs stability)",
                min_value=0.10,
                max_value=0.90,
                value=float(settings["smoothing_alpha"]),
                step=0.05,
            )
            smooth_win = st.slider(
                "Rolling Window Size (frames)",
                min_value=2,
                max_value=15,
                value=int(settings["smoothing_window"]),
                step=1,
            )

        with col2:
            st.markdown("#### Face Detection & Performance")
            det_backend = st.selectbox(
                "Face Detector Backend",
                options=["auto", "dnn", "haar"],
                index=["auto", "dnn", "haar"].index(settings["detector_backend"]),
            )
            det_conf = st.slider(
                "DNN Face Detection Confidence",
                min_value=0.30,
                max_value=0.90,
                value=float(settings["detection_confidence"]),
                step=0.05,
            )
            det_scale = st.slider(
                "Detection Downscale Factor",
                min_value=0.50,
                max_value=1.00,
                value=float(settings["detection_scale"]),
                step=0.05,
                help="Lower values speed up face detection while coordinates still map back to full frame resolution.",
            )
            stride = st.slider(
                "Process Every N Frames (Webcam)",
                min_value=1,
                max_value=5,
                value=int(settings["process_every_n_frames"]),
                step=1,
            )
            enhance_light = st.checkbox(
                "Apply CLAHE Lighting Normalization for Detection",
                value=bool(settings["enhance_lighting"]),
            )
            mirror_cam = st.checkbox(
                "Mirror Webcam Preview Horizontally",
                value=bool(settings["mirror_webcam"]),
            )
            cam_idx = st.number_input(
                "Webcam Device Index",
                min_value=0,
                max_value=5,
                value=int(settings["camera_index"]),
                step=1,
            )

        saved = st.form_submit_button("Apply Settings", type="primary")
        if saved:
            settings.update(
                {
                    "model_preference": model_pref,
                    "confidence_threshold": conf_thresh,
                    "margin_threshold": margin_thresh,
                    "smoothing_method": smooth_method,
                    "smoothing_alpha": smooth_alpha,
                    "smoothing_window": smooth_win,
                    "detector_backend": det_backend,
                    "detection_confidence": det_conf,
                    "detection_scale": det_scale,
                    "process_every_n_frames": stride,
                    "enhance_lighting": enhance_light,
                    "mirror_webcam": mirror_cam,
                    "camera_index": int(cam_idx),
                }
            )
            st.cache_resource.clear()
            st.success("Settings updated.")

    st.markdown('<div class="section-header">Local Model & Hardware Tools</div>', unsafe_allow_html=True)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("Download OpenCV DNN Face Detector", use_container_width=True):
            with st.spinner("Downloading ResNet-10 SSD face detector..."):
                ok, msg = FaceDetector.ensure_dnn_weights()
            st.cache_resource.clear()
            (st.success if ok else st.error)(msg)
    with b2:
        if st.button("Download ONNX FER+ Model (Apache-2.0)", use_container_width=True):
            with st.spinner("Downloading ONNX FER+ emotion classifier..."):
                ok, msg = EmotionClassifier.ensure_pretrained_onnx()
            st.cache_resource.clear()
            (st.success if ok else st.error)(msg)
    with b3:
        if st.button("Probe Connected Webcams", use_container_width=True):
            found = WebcamManager.probe_available_cameras(max_index=3)
            if found:
                st.success(f"Detected working camera indices: {found}")
            else:
                st.warning("No accessible webcams detected on indices 0–3.")


def _page_about() -> None:
    _render_header("About Project — Architecture, Responsible AI guardrails & engineering overview.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            ### System Architecture
            1. **Video / Image Capture**: Threaded OpenCV `WebcamManager` or Pillow/OpenCV image upload decoder with EXIF orientation handling.
            2. **Face Detection Engine**: OpenCV DNN (ResNet-10 SSD) primary detector with built-in Haar Cascade + CLAHE lighting normalization fallback.
            3. **Shared Preprocessing**: Identical grayscale conversion, mild Gaussian denoising, 48x48 (or 64x64 ONNX) resizing, and pixel normalization across training and inference.
            4. **Deep Learning Classifier**: Regularized 4-block TensorFlow/Keras CNN trained on FER2013, plus optional Apache-2.0 ONNX Model Zoo FER+ backend.
            5. **Calibration & Uncertainty**: Configurable confidence + top-2 margin thresholds and post-hoc temperature scaling fitted on held-out validation data.
            6. **Temporal Smoothing**: IoU-tracked per-face Exponential Moving Average (EMA) / rolling window smoothing to eliminate frame-to-frame flicker.
            """
        )
    with col_b:
        st.markdown(
            """
            ### Privacy & Responsible AI Commitments
            - **Local Processing Only**: Webcam frames and uploaded images stay completely on-device; nothing is sent to external APIs.
            - **No Identity Recognition**: No facial recognition, embedding storage, or identity tracking is performed.
            - **No Silent Image Storage**: Live frames and uploaded images are never saved automatically without explicit user export.
            - **Estimated Expressions Only**: Predictions reflect visible facial muscle patterns, **not** definitive internal emotional states, personality traits, honesty, or mental health.
            - **Prohibited Uses**: Do not deploy this software for hiring, academic grading/proctoring, medical diagnosis, or surveillance.
            """
        )

    st.markdown('<div class="section-header">Technology Stack</div>', unsafe_allow_html=True)
    st.markdown(
        "- **Core Language:** Python 3.11+ | **Computer Vision:** OpenCV (`opencv-python`), Pillow\n"
        "- **Deep Learning:** TensorFlow / Keras, ONNX Runtime, scikit-learn\n"
        "- **Analytics & UI:** Streamlit, Plotly, Matplotlib, Seaborn, Pandas, NumPy"
    )


def main() -> None:
    _load_custom_css()
    _init_session_state()

    with st.sidebar:
        st.markdown("### 🧠 AI EMOTION SYSTEM")
        st.caption("Facial Expression Analysis Dashboard")
        selected_page = st.radio("Navigation", NAV_PAGES, label_visibility="collapsed")
        st.divider()

        settings = st.session_state.settings
        detector = _get_face_detector(
            backend=settings["detector_backend"],
            detection_confidence=float(settings["detection_confidence"]),
            detection_scale=float(settings["detection_scale"]),
            enhance_lighting=bool(settings["enhance_lighting"]),
        )
        classifier = _get_emotion_classifier(
            model_preference=settings["model_preference"],
            confidence_threshold=float(settings["confidence_threshold"]),
            margin_threshold=float(settings["margin_threshold"]),
        )

        st.markdown("**Runtime Status**")
        st.caption(f"Detector: `{detector.active_backend.upper()}`")
        st.caption(f"Model: `{classifier.model_name}`")
        st.caption(f"Session Faces: `{st.session_state.analytics.total_faces_detected}`")
        st.divider()
        st.caption("Local-only inference • No images stored automatically")

    # Release webcam immediately whenever user switches away from Live Emotion Detection
    if selected_page != "Live Emotion Detection" and st.session_state.camera_active:
        _stop_webcam_if_running()

    if selected_page == "Home Dashboard":
        _page_home(detector, classifier)
    elif selected_page == "Live Emotion Detection":
        _page_live_detection(detector, classifier)
    elif selected_page == "Upload Image Analysis":
        _page_upload_analysis(detector, classifier)
    elif selected_page == "Emotion Analytics":
        _page_analytics()
    elif selected_page == "Model Performance":
        _page_model_performance(classifier)
    elif selected_page == "Settings":
        _page_settings()
    elif selected_page == "About Project":
        _page_about()


if __name__ == "__main__":
    main()
