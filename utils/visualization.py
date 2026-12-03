"""OpenCV frame annotation and interactive Plotly charts for the Streamlit dashboard."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config
from modules.emotion_classifier import EmotionPrediction
from modules.face_detector import DetectedFace


def annotate_frame(
    bgr_frame: np.ndarray,
    faces: List[DetectedFace],
    predictions: List[Optional[EmotionPrediction]],
    display_ids: Optional[List[int]] = None,
    show_no_face_banner: bool = True,
) -> np.ndarray:
    """Draw non-intrusive bounding boxes and readable emotion labels onto a frame copy."""
    canvas = bgr_frame.copy()
    frame_h, frame_w = canvas.shape[:2]

    if not faces:
        if show_no_face_banner:
            msg = "No face detected in frame"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.62
            thickness = 2
            (tw, th), _ = cv2.getTextSize(msg, font, scale, thickness)
            x1 = max(12, (frame_w - tw) // 2 - 14)
            y1 = 16
            x2 = min(frame_w - 12, x1 + tw + 28)
            y2 = y1 + th + 18
            overlay = canvas.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 23, 42), -1)
            cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 1)
            cv2.putText(
                canvas,
                msg,
                (x1 + 14, y1 + th + 9),
                font,
                scale,
                (226, 232, 240),
                thickness,
                cv2.LINE_AA,
            )
        return canvas

    font = cv2.FONT_HERSHEY_SIMPLEX
    for idx, face in enumerate(faces):
        x, y, w, h = face.bbox
        pred = predictions[idx] if idx < len(predictions) else None
        fid = display_ids[idx] if display_ids and idx < len(display_ids) else face.face_id

        if pred is None:
            label_name = "Analyzing"
            score_pct = 0
            color = config.EMOTION_COLORS_BGR["Neutral"]
        else:
            label_name = pred.predicted_expression
            score_pct = int(round(pred.confidence * 100))
            color = config.EMOTION_COLORS_BGR.get(
                label_name, config.EMOTION_COLORS_BGR["Neutral"]
            )

        # Draw subtle full bounding box + bold corner brackets
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        corner_len = max(10, min(w, h) // 5)
        t = 3
        # Top-left
        cv2.line(canvas, (x, y), (x + corner_len, y), color, t)
        cv2.line(canvas, (x, y), (x, y + corner_len), color, t)
        # Top-right
        cv2.line(canvas, (x + w, y), (x + w - corner_len, y), color, t)
        cv2.line(canvas, (x + w, y), (x + w, y + corner_len), color, t)
        # Bottom-left
        cv2.line(canvas, (x, y + h), (x + corner_len, y + h), color, t)
        cv2.line(canvas, (x, y + h), (x, y + h - corner_len), color, t)
        # Bottom-right
        cv2.line(canvas, (x + w, y + h), (x + w - corner_len, y + h), color, t)
        cv2.line(canvas, (x + w, y + h), (x + w, y + h - corner_len), color, t)

        # Two-line compact header pill positioned above the box (never covering facial features)
        top_line = f"FACE {fid}"
        bottom_line = f"{label_name.upper()} | {score_pct}%"
        (tw1, th1), _ = cv2.getTextSize(top_line, font, 0.45, 1)
        (tw2, th2), _ = cv2.getTextSize(bottom_line, font, 0.56, 2)
        pill_w = max(tw1, tw2) + 16
        pill_h = th1 + th2 + 16

        pill_x1 = max(0, min(x, frame_w - pill_w - 2))
        if y - pill_h - 4 >= 0:
            pill_y2 = y - 2
            pill_y1 = pill_y2 - pill_h
        elif y + h + pill_h + 4 <= frame_h:
            # Place below the face if forehead touches top of frame
            pill_y1 = y + h + 2
            pill_y2 = pill_y1 + pill_h
        else:
            pill_y1 = max(0, y)
            pill_y2 = min(frame_h, pill_y1 + pill_h)

        pill_x2 = min(frame_w, pill_x1 + pill_w)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (pill_x1, pill_y1), (pill_x2, pill_y2), (10, 15, 28), -1)
        cv2.addWeighted(overlay, 0.82, canvas, 0.18, 0, canvas)
        cv2.rectangle(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2), color, 1)

        cv2.putText(
            canvas,
            top_line,
            (pill_x1 + 8, pill_y1 + th1 + 4),
            font,
            0.45,
            (186, 230, 253),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            bottom_line,
            (pill_x1 + 8, pill_y1 + th1 + th2 + 10),
            font,
            0.56,
            color,
            2,
            cv2.LINE_AA,
        )

    return canvas


def build_distribution_bar_chart(dist_df: pd.DataFrame) -> go.Figure:
    """Create a dark-themed Plotly bar chart of session expression counts."""
    if dist_df.empty:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.5)",
            title="No expression predictions recorded yet",
        )
        return fig

    colors = [
        config.EMOTION_COLORS_HEX.get(expr, "#38bdf8") for expr in dist_df["Expression"]
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=dist_df["Expression"],
                y=dist_df["Count"],
                marker_color=colors,
                text=dist_df["Percentage"].apply(lambda p: f"{p:.1f}%"),
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Detected Expression Frequency",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        xaxis_title="Estimated Expression",
        yaxis_title="Detections",
        margin=dict(l=20, r=20, t=50, b=30),
        height=360,
    )
    return fig


def build_distribution_pie_chart(dist_df: pd.DataFrame) -> go.Figure:
    """Create a dark-themed Plotly donut chart of expression shares."""
    if dist_df.empty:
        fig = go.Figure()
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            title="No expression share data yet",
        )
        return fig

    colors = [
        config.EMOTION_COLORS_HEX.get(expr, "#38bdf8") for expr in dist_df["Expression"]
    ]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=dist_df["Expression"],
                values=dist_df["Count"],
                hole=0.52,
                marker=dict(colors=colors, line=dict(color="#0b1120", width=2)),
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="Expression Share Breakdown",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=50, b=20),
        height=360,
        showlegend=True,
    )
    return fig


def build_score_breakdown_chart(all_scores: Dict[str, float], title: str) -> go.Figure:
    """Horizontal bar chart of per-class model scores for one detected face."""
    items = sorted(all_scores.items(), key=lambda kv: kv[1])
    labels = [k for k, _ in items]
    vals = [round(v * 100.0, 2) for _, v in items]
    colors = [config.EMOTION_COLORS_HEX.get(k, "#38bdf8") for k in labels]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        xaxis=dict(title="Model Score (%)", range=[0, 108]),
        yaxis_title="",
        margin=dict(l=15, r=25, t=42, b=25),
        height=260,
    )
    return fig


def build_confusion_matrix_plotly(cm: List[List[int]], class_names: List[str]) -> go.Figure:
    """Interactive Plotly confusion matrix heatmap."""
    z = np.array(cm, dtype=int)
    fig = px.imshow(
        z,
        x=class_names,
        y=class_names,
        text_auto=True,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Expression", y="True Expression", color="Count"),
    )
    fig.update_layout(
        title="Test Confusion Matrix",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        height=460,
        margin=dict(l=20, r=20, t=50, b=30),
    )
    return fig


def build_training_curves_plotly(history: Dict[str, List[float]]) -> go.Figure:
    """Interactive Plotly accuracy & loss curve comparison."""
    epochs = list(range(1, len(history.get("loss", [])) + 1))
    fig = go.Figure()
    if "accuracy" in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history["accuracy"], mode="lines", name="Train Accuracy", line=dict(color="#22d3ee", width=2.5))
        )
    if "val_accuracy" in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history["val_accuracy"], mode="lines", name="Val Accuracy", line=dict(color="#22c55e", width=2.5))
        )
    if "loss" in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history["loss"], mode="lines", name="Train Loss", line=dict(color="#f97316", width=2, dash="dash"), yaxis="y2")
        )
    if "val_loss" in history:
        fig.add_trace(
            go.Scatter(x=epochs, y=history["val_loss"], mode="lines", name="Val Loss", line=dict(color="#ef4444", width=2, dash="dash"), yaxis="y2")
        )

    fig.update_layout(
        title="Training & Validation Accuracy / Loss",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
        xaxis=dict(title="Epoch"),
        yaxis=dict(title="Accuracy", range=[0, 1.05]),
        yaxis2=dict(title="Loss", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=390,
        margin=dict(l=20, r=20, t=60, b=30),
    )
    return fig
