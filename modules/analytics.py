"""In-memory session statistics and activity tracking (no facial images stored)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional

import pandas as pd

from modules.emotion_classifier import EmotionPrediction
from utils.helpers import utc_timestamp_iso


@dataclass
class AnalysisEvent:
    """Single logged analysis summary without storing raw images or identity data."""

    timestamp: str
    source: str  # "webcam" | "upload"
    faces_detected: int
    expressions: List[str]
    avg_confidence: float
    uncertain_count: int


class SessionAnalytics:
    """Tracks expression counts, frame/image totals, and recent activity per session."""

    def __init__(self, max_history: int = 500) -> None:
        self.max_history = max_history
        self.reset()

    def reset(self) -> None:
        self.total_frames_analyzed: int = 0
        self.total_images_analyzed: int = 0
        self.total_faces_detected: int = 0
        self.uncertain_predictions: int = 0
        self.expression_counts: Counter[str] = Counter()
        self.confidence_sum: float = 0.0
        self.confidence_count: int = 0
        self.recent_events: Deque[AnalysisEvent] = deque(maxlen=self.max_history)
        self.timeline_records: Deque[Dict[str, Any]] = deque(maxlen=self.max_history)

    def record_analysis(
        self,
        source: str,
        predictions: List[EmotionPrediction],
        log_event: bool = True,
    ) -> None:
        """Record predictions from one webcam frame or uploaded image."""
        if source == "webcam":
            self.total_frames_analyzed += 1
        else:
            self.total_images_analyzed += 1

        face_count = len(predictions)
        self.total_faces_detected += face_count

        if face_count == 0:
            if log_event:
                self.recent_events.appendleft(
                    AnalysisEvent(
                        timestamp=utc_timestamp_iso(),
                        source=source,
                        faces_detected=0,
                        expressions=["No face detected"],
                        avg_confidence=0.0,
                        uncertain_count=0,
                    )
                )
            return

        labels: List[str] = []
        confidences: List[float] = []
        uncertain_in_step = 0

        for pred in predictions:
            label = pred.predicted_expression
            labels.append(label)
            confidences.append(pred.confidence)
            self.expression_counts[label] += 1
            self.confidence_sum += pred.confidence
            self.confidence_count += 1
            if pred.is_uncertain:
                self.uncertain_predictions += 1
                uncertain_in_step += 1

        avg_conf = sum(confidences) / len(confidences)
        ts = utc_timestamp_iso()

        self.timeline_records.append(
            {
                "timestamp": ts,
                "source": source,
                "faces": face_count,
                "primary_expression": labels[0],
                "avg_confidence_pct": round(avg_conf * 100.0, 2),
            }
        )

        if log_event:
            self.recent_events.appendleft(
                AnalysisEvent(
                    timestamp=ts,
                    source=source,
                    faces_detected=face_count,
                    expressions=labels,
                    avg_confidence=avg_conf,
                    uncertain_count=uncertain_in_step,
                )
            )

    @property
    def average_confidence(self) -> float:
        if self.confidence_count == 0:
            return 0.0
        return float(self.confidence_sum / self.confidence_count)

    def get_distribution_df(self) -> pd.DataFrame:
        """Return a DataFrame of expression counts and shares."""
        if not self.expression_counts:
            return pd.DataFrame(columns=["Expression", "Count", "Percentage"])
        total = sum(self.expression_counts.values())
        rows = [
            {
                "Expression": expr,
                "Count": int(cnt),
                "Percentage": round((cnt / total) * 100.0, 2),
            }
            for expr, cnt in self.expression_counts.most_common()
        ]
        return pd.DataFrame(rows)

    def get_recent_events_df(self, limit: int = 20) -> pd.DataFrame:
        """Return recent activity as a formatted DataFrame."""
        items = list(self.recent_events)[:limit]
        if not items:
            return pd.DataFrame(
                columns=["Timestamp", "Source", "Faces", "Expressions", "Avg Score"]
            )
        rows = [
            {
                "Timestamp": ev.timestamp,
                "Source": ev.source.title(),
                "Faces": ev.faces_detected,
                "Expressions": ", ".join(ev.expressions),
                "Avg Score": f"{ev.avg_confidence * 100:.1f}%" if ev.faces_detected > 0 else "—",
            }
            for ev in items
        ]
        return pd.DataFrame(rows)

    def get_summary_dict(self) -> Dict[str, Any]:
        top_expr = (
            self.expression_counts.most_common(1)[0][0]
            if self.expression_counts
            else "None"
        )
        return {
            "total_frames_analyzed": self.total_frames_analyzed,
            "total_images_analyzed": self.total_images_analyzed,
            "total_analyzed_items": self.total_frames_analyzed + self.total_images_analyzed,
            "total_faces_detected": self.total_faces_detected,
            "uncertain_predictions": self.uncertain_predictions,
            "average_confidence": self.average_confidence,
            "dominant_expression": top_expr,
            "expression_counts": dict(self.expression_counts),
        }
