"""Shared helper utilities: image I/O validation, JSON persistence, downloads, and formatting."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger("emotion_detection")
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_json(path: Path, default: Optional[Any] = None) -> Any:
    """Safely load JSON from disk, returning `default` if missing or invalid."""
    try:
        if not path.exists():
            return default
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception as exc:
        logger.warning("Failed to read JSON from %s: %s", path, exc)
        return default


def save_json(path: Path, data: Any) -> bool:
    """Atomically write JSON data to disk."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
        tmp_path.replace(path)
        return True
    except Exception as exc:
        logger.error("Failed to save JSON to %s: %s", path, exc)
        return False


def decode_uploaded_image(file_bytes: bytes) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Decode uploaded image bytes (JPG/JPEG/PNG) into an OpenCV BGR ndarray.

    Returns (bgr_image, error_message). Handles EXIF orientation via Pillow.
    """
    if not file_bytes:
        return None, "Uploaded file is empty."

    try:
        from io import BytesIO
        from PIL import ImageOps

        with Image.open(BytesIO(file_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
            rgb_array = np.array(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Invalid or corrupted image file: {exc}"
    except Exception as exc:
        return None, f"Unable to decode image: {exc}"

    if rgb_array.size == 0 or rgb_array.ndim != 3 or rgb_array.shape[2] != 3:
        return None, "Decoded image has unsupported dimensions."

    bgr_image = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return bgr_image, None


def encode_image_to_png_bytes(bgr_image: np.ndarray) -> bytes:
    """Encode a BGR OpenCV image to PNG bytes for download."""
    success, buffer = cv2.imencode(".png", bgr_image)
    if not success:
        raise RuntimeError("Failed to encode annotated image to PNG.")
    return buffer.tobytes()


def download_file(
    url: str,
    destination: Path,
    timeout: int = 45,
    chunk_size: int = 65536,
) -> Tuple[bool, str]:
    """Download a file safely via temporary file replacement.

    Returns (success, status_message).
    """
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = destination.with_suffix(destination.suffix + ".download")
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=chunk_size):
                    if chunk:
                        fh.write(chunk)
        if tmp_path.stat().st_size == 0:
            tmp_path.unlink(missing_ok=True)
            return False, f"Downloaded file from {url} was empty."
        tmp_path.replace(destination)
        return True, f"Downloaded {destination.name} successfully."
    except Exception as exc:
        return False, f"Download failed for {destination.name}: {exc}"


def utc_timestamp_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def format_percentage(score: float) -> str:
    """Format a probability in [0, 1] as a readable percentage string."""
    clamped = max(0.0, min(1.0, float(score)))
    return f"{clamped * 100.0:.1f}%"
