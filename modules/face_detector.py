"""Facial detection engine supporting OpenCV DNN (ResNet-10 SSD) and Haar Cascades."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

import config
from utils.helpers import download_file

logger = logging.getLogger("emotion_detection.face_detector")


@dataclass
class DetectedFace:
    """Represents a single detected facial bounding box in original frame coordinates."""

    face_id: int
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    detector: str
    crop: Optional[np.ndarray] = None


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """Compute Intersection-over-Union for two (x, y, w, h) boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0:
        return 0.0

    union_area = (aw * ah) + (bw * bh) - inter_area
    return float(inter_area / union_area) if union_area > 0 else 0.0


def _non_max_suppression(
    candidates: List[Tuple[Tuple[int, int, int, int], float]],
    iou_threshold: float = 0.40,
) -> List[Tuple[Tuple[int, int, int, int], float]]:
    """Suppress overlapping bounding boxes keeping the highest-confidence detections."""
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)
    kept: List[Tuple[Tuple[int, int, int, int], float]] = []
    for box, score in ordered:
        if all(_compute_iou(box, existing_box) < iou_threshold for existing_box, _ in kept):
            kept.append((box, score))
    return kept


class FaceDetector:
    """Robust multi-face detector with OpenCV DNN primary and Haar Cascade fallback.

    Maps all coordinates back to the original image dimensions and safely extracts
    bounded face crops without mutating the source frame.
    """

    def __init__(
        self,
        backend: str = config.DEFAULT_FACE_DETECTOR_BACKEND,
        confidence_threshold: float = config.DEFAULT_DETECTION_CONFIDENCE,
        min_face_size: Tuple[int, int] = (32, 32),
        detection_scale: float = config.DEFAULT_DETECTION_SCALE,
        enhance_lighting: bool = True,
        padding_ratio: float = 0.06,
        auto_download_dnn: bool = False,
    ) -> None:
        self.requested_backend = backend.lower()
        self.confidence_threshold = float(confidence_threshold)
        self.min_face_size = min_face_size
        self.detection_scale = max(0.25, min(1.0, float(detection_scale)))
        self.enhance_lighting = enhance_lighting
        self.padding_ratio = max(0.0, min(0.25, float(padding_ratio)))

        self._dnn_net: Optional[cv2.dnn.Net] = None
        self._haar_frontal: Optional[cv2.CascadeClassifier] = None
        self._haar_alt2: Optional[cv2.CascadeClassifier] = None
        self._haar_profile: Optional[cv2.CascadeClassifier] = None
        self.active_backend: str = "uninitialized"
        self.status_message: str = ""

        self._initialize_detectors(auto_download_dnn=auto_download_dnn)

    @staticmethod
    def ensure_dnn_weights() -> Tuple[bool, str]:
        """Download OpenCV ResNet-10 SSD face detector weights if missing."""
        messages: List[str] = []
        if not config.DNN_PROTOTXT_PATH.exists():
            ok, msg = download_file(
                config.PRETRAINED_SOURCES["dnn_prototxt"]["url"],
                config.DNN_PROTOTXT_PATH,
            )
            messages.append(msg)
            if not ok:
                return False, " | ".join(messages)

        if not config.DNN_CAFFEMODEL_PATH.exists():
            ok, msg = download_file(
                config.PRETRAINED_SOURCES["dnn_caffemodel"]["url"],
                config.DNN_CAFFEMODEL_PATH,
            )
            messages.append(msg)
            if not ok:
                return False, " | ".join(messages)

        return True, "OpenCV DNN face detector weights are ready."

    def _load_haar_cascades(self) -> bool:
        """Load built-in OpenCV Haar Cascade classifiers."""
        cascade_dir = Path(cv2.data.haarcascades)
        default_xml = cascade_dir / "haarcascade_frontalface_default.xml"
        alt2_xml = cascade_dir / "haarcascade_frontalface_alt2.xml"
        profile_xml = cascade_dir / "haarcascade_profileface.xml"

        if default_xml.exists():
            clf = cv2.CascadeClassifier(str(default_xml))
            if not clf.empty():
                self._haar_frontal = clf

        if alt2_xml.exists():
            clf_alt = cv2.CascadeClassifier(str(alt2_xml))
            if not clf_alt.empty():
                self._haar_alt2 = clf_alt

        if profile_xml.exists():
            clf_prof = cv2.CascadeClassifier(str(profile_xml))
            if not clf_prof.empty():
                self._haar_profile = clf_prof

        return self._haar_frontal is not None or self._haar_alt2 is not None

    def _load_dnn_net(self) -> bool:
        """Load OpenCV ResNet-10 SSD Caffe model if files exist locally."""
        if not (config.DNN_PROTOTXT_PATH.exists() and config.DNN_CAFFEMODEL_PATH.exists()):
            return False
        try:
            net = cv2.dnn.readNetFromCaffe(
                str(config.DNN_PROTOTXT_PATH),
                str(config.DNN_CAFFEMODEL_PATH),
            )
            self._dnn_net = net
            return True
        except Exception as exc:
            logger.warning("Failed to load OpenCV DNN face detector: %s", exc)
            self._dnn_net = None
            return False

    def _initialize_detectors(self, auto_download_dnn: bool = False) -> None:
        haar_ok = self._load_haar_cascades()

        if self.requested_backend in ("auto", "dnn"):
            if auto_download_dnn and not (
                config.DNN_PROTOTXT_PATH.exists() and config.DNN_CAFFEMODEL_PATH.exists()
            ):
                self.ensure_dnn_weights()

            if self._load_dnn_net():
                self.active_backend = "dnn"
                self.status_message = "OpenCV DNN (ResNet-10 SSD) active"
                return

        if haar_ok:
            self.active_backend = "haar"
            if self.requested_backend == "dnn":
                self.status_message = (
                    "DNN weights not found locally; using Haar Cascade fallback."
                )
            else:
                self.status_message = "Haar Cascade active (built-in OpenCV)"
            return

        self.active_backend = "unavailable"
        self.status_message = "No face detector backend could be initialized."
        logger.error(self.status_message)

    def _prepare_detection_image(self, bgr_frame: np.ndarray) -> Tuple[np.ndarray, float]:
        """Optionally downscale and apply mild lighting normalization for detection."""
        h, w = bgr_frame.shape[:2]
        scale = self.detection_scale if max(h, w) > 360 else 1.0

        if scale < 1.0:
            resized = cv2.resize(
                bgr_frame,
                (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            resized = bgr_frame

        if not self.enhance_lighting:
            return resized, scale

        # Mild CLAHE on L channel in LAB color space handles dim/uneven lighting
        lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l_eq = clahe.apply(l_chan)
        merged = cv2.merge((l_eq, a_chan, b_chan))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR), scale

    def _detect_with_dnn(
        self, det_img: np.ndarray, orig_w: int, orig_h: int
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        if self._dnn_net is None:
            return []
        blob = cv2.dnn.blobFromImage(
            cv2.resize(det_img, (300, 300)),
            1.0,
            (300, 300),
            (104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )
        self._dnn_net.setInput(blob)
        detections = self._dnn_net.forward()

        candidates: List[Tuple[Tuple[int, int, int, int], float]] = []
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf < self.confidence_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([orig_w, orig_h, orig_w, orig_h])
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, min(x1, orig_w - 1))
            y1 = max(0, min(y1, orig_h - 1))
            x2 = max(x1 + 1, min(x2, orig_w))
            y2 = max(y1 + 1, min(y2, orig_h))
            bw, bh = x2 - x1, y2 - y1
            if bw >= self.min_face_size[0] and bh >= self.min_face_size[1]:
                candidates.append(((x1, y1, bw, bh), conf))

        return _non_max_suppression(candidates, iou_threshold=0.40)

    def _detect_with_haar(
        self, det_img: np.ndarray, scale: float, orig_w: int, orig_h: int
    ) -> List[Tuple[Tuple[int, int, int, int], float]]:
        gray = cv2.cvtColor(det_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        scaled_min = (
            max(20, int(self.min_face_size[0] * scale)),
            max(20, int(self.min_face_size[1] * scale)),
        )
        candidates: List[Tuple[Tuple[int, int, int, int], float]] = []

        if self._haar_frontal is not None:
            faces = self._haar_frontal.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=scaled_min,
                flags=cv2.CASCADE_SCALE_IMAGE,
            )
            for x, y, w, h in faces:
                candidates.append((self._rescale_box((x, y, w, h), scale, orig_w, orig_h), 0.85))

        # Use alt2 and profile cascades as supplementary detectors if frontal found nothing
        if not candidates and self._haar_alt2 is not None:
            faces_alt = self._haar_alt2.detectMultiScale(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=scaled_min,
            )
            for x, y, w, h in faces_alt:
                candidates.append((self._rescale_box((x, y, w, h), scale, orig_w, orig_h), 0.78))

        if not candidates and self._haar_profile is not None:
            faces_prof = self._haar_profile.detectMultiScale(
                gray,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=scaled_min,
            )
            for x, y, w, h in faces_prof:
                candidates.append((self._rescale_box((x, y, w, h), scale, orig_w, orig_h), 0.72))

            # Also check horizontally flipped image for right-facing profiles
            flipped = cv2.flip(gray, 1)
            det_w = gray.shape[1]
            faces_prof_flip = self._haar_profile.detectMultiScale(
                flipped,
                scaleFactor=1.15,
                minNeighbors=5,
                minSize=scaled_min,
            )
            for x, y, w, h in faces_prof_flip:
                unflipped_x = det_w - (x + w)
                candidates.append(
                    (self._rescale_box((unflipped_x, y, w, h), scale, orig_w, orig_h), 0.72)
                )

        return _non_max_suppression(candidates, iou_threshold=0.35)

    @staticmethod
    def _rescale_box(
        box: Tuple[int, int, int, int], scale: float, orig_w: int, orig_h: int
    ) -> Tuple[int, int, int, int]:
        x, y, w, h = box
        inv = 1.0 / scale
        ox = max(0, min(int(round(x * inv)), orig_w - 1))
        oy = max(0, min(int(round(y * inv)), orig_h - 1))
        ow = max(1, min(int(round(w * inv)), orig_w - ox))
        oh = max(1, min(int(round(h * inv)), orig_h - oy))
        return (ox, oy, ow, oh)

    def _pad_and_clamp_box(
        self, box: Tuple[int, int, int, int], orig_w: int, orig_h: int
    ) -> Tuple[int, int, int, int]:
        x, y, w, h = box
        pad_x = int(round(w * self.padding_ratio))
        pad_y = int(round(h * self.padding_ratio))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(orig_w, x + w + pad_x)
        y2 = min(orig_h, y + h + pad_y)
        return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))

    def detect_faces(
        self, bgr_frame: Optional[np.ndarray], extract_crops: bool = True
    ) -> List[DetectedFace]:
        """Detect all faces in `bgr_frame` and return coordinates mapped to original frame."""
        if bgr_frame is None or bgr_frame.size == 0 or bgr_frame.ndim != 3:
            return []
        if self.active_backend == "unavailable":
            return []

        orig_h, orig_w = bgr_frame.shape[:2]
        if orig_h < self.min_face_size[1] or orig_w < self.min_face_size[0]:
            return []

        det_img, scale = self._prepare_detection_image(bgr_frame)

        if self.active_backend == "dnn":
            raw_detections = self._detect_with_dnn(det_img, orig_w, orig_h)
        else:
            raw_detections = self._detect_with_haar(det_img, scale, orig_w, orig_h)

        # Sort deterministically left-to-right, top-to-bottom
        raw_detections.sort(key=lambda item: (item[0][0], item[0][1]))

        detected_faces: List[DetectedFace] = []
        for idx, (box, conf) in enumerate(raw_detections, start=1):
            padded = self._pad_and_clamp_box(box, orig_w, orig_h)
            px, py, pw, ph = padded
            if pw < self.min_face_size[0] or ph < self.min_face_size[1]:
                continue

            crop = None
            if extract_crops:
                crop_slice = bgr_frame[py : py + ph, px : px + pw]
                if crop_slice.size == 0:
                    continue
                crop = crop_slice.copy()

            detected_faces.append(
                DetectedFace(
                    face_id=idx,
                    bbox=padded,
                    confidence=float(conf),
                    detector=self.active_backend,
                    crop=crop,
                )
            )

        return detected_faces
