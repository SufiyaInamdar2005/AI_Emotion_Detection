"""Threaded OpenCV webcam capture manager with FPS tracking and resilient error handling."""

from __future__ import annotations

import logging
import platform
import threading
import time
from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

import config

logger = logging.getLogger("emotion_detection.webcam")


class WebcamManager:
    """Manages local webcam streaming on a dedicated daemon thread."""

    def __init__(
        self,
        camera_index: int = config.DEFAULT_CAMERA_INDEX,
        frame_width: int = 640,
        frame_height: int = 480,
        mirror_frame: bool = True,
    ) -> None:
        self.camera_index = int(camera_index)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.mirror_frame = bool(mirror_frame)

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._latest_frame: Optional[np.ndarray] = None
        self._latest_frame_id: int = 0
        self._is_running: bool = False
        self._status: str = "Disconnected"
        self._error_message: Optional[str] = None
        self._frame_timestamps: Deque[float] = deque(maxlen=30)

    @property
    def is_running(self) -> bool:
        return self._is_running and not self._stop_event.is_set()

    @property
    def status(self) -> str:
        return self._status

    @property
    def error_message(self) -> Optional[str]:
        return self._error_message

    @property
    def capture_fps(self) -> float:
        with self._lock:
            if len(self._frame_timestamps) < 2:
                return 0.0
            span = self._frame_timestamps[-1] - self._frame_timestamps[0]
            if span <= 0:
                return 0.0
            return float((len(self._frame_timestamps) - 1) / span)

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        backends: List[int] = []
        if platform.system() == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]

        for backend in backends:
            cap = cv2.VideoCapture(self.camera_index, backend)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            if cap is not None:
                cap.release()
        return None

    def start(self) -> Tuple[bool, str]:
        """Start capturing frames from the selected local camera."""
        if self.is_running:
            return True, "Camera is already running."

        self._error_message = None
        self._stop_event.clear()
        self._status = "Connecting..."

        cap = self._open_capture()
        if cap is None:
            self._status = "Error"
            self._error_message = (
                f"Unable to access camera index {self.camera_index}. "
                "Verify that a webcam is connected, not in use by another app, "
                "and that camera permissions are enabled."
            )
            logger.warning(self._error_message)
            return False, self._error_message

        # Grab one initial test frame to catch permission blocks early
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            cap.release()
            self._status = "Permission Denied / No Signal"
            self._error_message = (
                f"Camera index {self.camera_index} opened but returned no frames. "
                "Check OS camera privacy permissions or driver status."
            )
            logger.warning(self._error_message)
            return False, self._error_message

        with self._lock:
            self._cap = cap
            self._latest_frame = cv2.flip(frame, 1) if self.mirror_frame else frame
            self._latest_frame_id += 1
            self._frame_timestamps.clear()
            self._frame_timestamps.append(time.perf_counter())

        self._is_running = True
        self._status = "Connected"
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True, f"Camera {self.camera_index} connected."

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        max_failures = 25

        while not self._stop_event.is_set():
            cap = self._cap
            if cap is None or not cap.isOpened():
                break

            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self._error_message = (
                        "Lost signal from webcam after repeated read failures. "
                        "Camera may have been disconnected."
                    )
                    self._status = "Disconnected (Error)"
                    break
                time.sleep(0.02)
                continue

            consecutive_failures = 0
            if self.mirror_frame:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            with self._lock:
                self._latest_frame = frame
                self._latest_frame_id += 1
                self._frame_timestamps.append(now)

            # Yield briefly so capture doesn't peg a CPU core unnecessarily
            time.sleep(0.003)

        self._is_running = False
        if self._error_message is None:
            self._status = "Stopped"

    def get_latest_frame(self) -> Tuple[Optional[np.ndarray], int]:
        """Return `(frame_copy, frame_id)` or `(None, 0)` if no frame is available."""
        with self._lock:
            if self._latest_frame is None:
                return None, self._latest_frame_id
            return self._latest_frame.copy(), self._latest_frame_id

    def stop(self) -> None:
        """Stop the capture thread and release the webcam device immediately."""
        self._stop_event.set()
        self._is_running = False

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._latest_frame = None
            self._frame_timestamps.clear()

        if self._error_message is None:
            self._status = "Disconnected"

    @staticmethod
    def probe_available_cameras(max_index: int = 3) -> List[int]:
        """Return camera indices that open cleanly on this machine."""
        available: List[int] = []
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        for idx in range(max_index + 1):
            cap = cv2.VideoCapture(idx, backend)
            if cap is not None and cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    available.append(idx)
            if cap is not None:
                cap.release()
        return available
