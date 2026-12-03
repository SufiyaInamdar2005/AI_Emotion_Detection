"""Temporal prediction smoothing and IoU-based multi-face tracking for live video."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

import config
from modules.face_detector import _compute_iou


@dataclass
class _FaceTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]
    ema_probs: np.ndarray
    history: Deque[np.ndarray]
    missed_frames: int = 0
    hits: int = 1


class PredictionSmoother:
    """Stabilizes facial expression predictions across consecutive video frames.

    Associates faces across frames via bounding-box IoU so multi-face streams retain
    per-person smoothing states without cross-face bleeding.
    """

    def __init__(
        self,
        method: str = "ema",
        alpha: float = config.DEFAULT_SMOOTHING_ALPHA,
        window_size: int = config.DEFAULT_SMOOTHING_WINDOW,
        iou_threshold: float = 0.25,
        max_missed_frames: int = 8,
    ) -> None:
        self.method = method if method in ("ema", "rolling_window") else "ema"
        self.alpha = max(0.05, min(1.0, float(alpha)))
        self.window_size = max(1, int(window_size))
        self.iou_threshold = float(iou_threshold)
        self.max_missed_frames = max(1, int(max_missed_frames))

        self._tracks: Dict[int, _FaceTrack] = {}
        self._next_track_id: int = 1
        self._num_classes: Optional[int] = None

    def reset(self) -> None:
        """Clear all active face tracks (e.g., when stopping or switching camera)."""
        self._tracks.clear()
        self._next_track_id = 1
        self._num_classes = None

    def update(
        self,
        bboxes: List[Tuple[int, int, int, int]],
        raw_probs_list: List[np.ndarray],
    ) -> List[Tuple[int, np.ndarray]]:
        """Update tracks with current frame bounding boxes and raw probability vectors.

        Returns a list of `(track_id, smoothed_probabilities)` aligned with `bboxes`.
        """
        if len(bboxes) != len(raw_probs_list):
            raise ValueError("bboxes and raw_probs_list must have equal length.")

        if not bboxes:
            self._age_unmatched_tracks(set())
            return []

        first_vec = np.asarray(raw_probs_list[0], dtype=np.float32)
        if self._num_classes is not None and first_vec.shape[0] != self._num_classes:
            # Model or class count changed at runtime; reset tracks cleanly
            self.reset()
        self._num_classes = first_vec.shape[0]

        matched_track_ids: set[int] = set()
        assignments: Dict[int, int] = {}  # detection_idx -> track_id

        # Build candidate (iou, det_idx, track_id) pairs and match greedily
        candidates: List[Tuple[float, int, int]] = []
        for det_idx, box in enumerate(bboxes):
            for track_id, track in self._tracks.items():
                iou = _compute_iou(box, track.bbox)
                if iou >= self.iou_threshold:
                    candidates.append((iou, det_idx, track_id))

        candidates.sort(key=lambda item: item[0], reverse=True)
        used_dets: set[int] = set()
        for _, det_idx, track_id in candidates:
            if det_idx in used_dets or track_id in matched_track_ids:
                continue
            assignments[det_idx] = track_id
            used_dets.add(det_idx)
            matched_track_ids.add(track_id)

        # Age unmatched tracks before creating new ones
        self._age_unmatched_tracks(matched_track_ids)

        results: List[Tuple[int, np.ndarray]] = []
        for det_idx, (box, raw_probs) in enumerate(zip(bboxes, raw_probs_list)):
            probs = np.asarray(raw_probs, dtype=np.float32)
            probs = probs / max(float(np.sum(probs)), 1e-8)

            if det_idx in assignments:
                tid = assignments[det_idx]
                track = self._tracks[tid]
                track.bbox = box
                track.missed_frames = 0
                track.hits += 1
                track.ema_probs = (self.alpha * probs) + ((1.0 - self.alpha) * track.ema_probs)
                track.history.append(probs)
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                hist: Deque[np.ndarray] = deque(maxlen=self.window_size)
                hist.append(probs)
                track = _FaceTrack(
                    track_id=tid,
                    bbox=box,
                    ema_probs=probs.copy(),
                    history=hist,
                )
                self._tracks[tid] = track

            if self.method == "rolling_window":
                smoothed = np.mean(np.stack(list(track.history), axis=0), axis=0)
            else:
                smoothed = track.ema_probs

            smoothed = smoothed / max(float(np.sum(smoothed)), 1e-8)
            results.append((tid, smoothed.astype(np.float32)))

        return results

    def _age_unmatched_tracks(self, matched_track_ids: set[int]) -> None:
        to_delete: List[int] = []
        for tid, track in self._tracks.items():
            if tid not in matched_track_ids:
                track.missed_frames += 1
                if track.missed_frames > self.max_missed_frames:
                    to_delete.append(tid)
        for tid in to_delete:
            del self._tracks[tid]
