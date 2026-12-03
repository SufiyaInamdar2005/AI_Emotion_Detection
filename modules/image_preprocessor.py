"""Consistent image preprocessing pipeline shared between training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from utils.helpers import load_json, save_json


@dataclass
class PreprocessingConfig:
    """Configuration defining the exact transformation applied to facial crops."""

    target_size: Tuple[int, int] = (48, 48)
    color_mode: str = "grayscale"  # "grayscale" | "rgb"
    normalize_mode: str = "zero_one"  # "zero_one" | "neg_one_one" | "raw_255"
    apply_gaussian_denoise: bool = True
    denoise_kernel_size: int = 3
    apply_clahe: bool = False
    channel_order: str = "nhwc"  # "nhwc" (Keras) | "nchw" (ONNX)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_size": list(self.target_size),
            "color_mode": self.color_mode,
            "normalize_mode": self.normalize_mode,
            "apply_gaussian_denoise": self.apply_gaussian_denoise,
            "denoise_kernel_size": self.denoise_kernel_size,
            "apply_clahe": self.apply_clahe,
            "channel_order": self.channel_order,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PreprocessingConfig":
        raw_size = data.get("target_size", [48, 48])
        target_size = (int(raw_size[0]), int(raw_size[1]))
        return cls(
            target_size=target_size,
            color_mode=str(data.get("color_mode", "grayscale")),
            normalize_mode=str(data.get("normalize_mode", "zero_one")),
            apply_gaussian_denoise=bool(data.get("apply_gaussian_denoise", True)),
            denoise_kernel_size=int(data.get("denoise_kernel_size", 3)),
            apply_clahe=bool(data.get("apply_clahe", False)),
            channel_order=str(data.get("channel_order", "nhwc")),
        )


class ImagePreprocessor:
    """Shared facial crop preprocessor ensuring training/inference parity."""

    def __init__(self, cfg: Optional[PreprocessingConfig] = None) -> None:
        self.cfg = cfg or PreprocessingConfig.from_dict(config.DEFAULT_PREPROCESSING)

    @classmethod
    def from_json(cls, path: Optional[Any] = None) -> "ImagePreprocessor":
        target = path or config.PREPROCESSING_CONFIG_PATH
        data = load_json(target)
        if isinstance(data, dict):
            return cls(PreprocessingConfig.from_dict(data))
        return cls()

    def save_config(self, path: Optional[Any] = None) -> bool:
        target = path or config.PREPROCESSING_CONFIG_PATH
        return save_json(target, self.cfg.to_dict())

    @staticmethod
    def is_valid_crop(image: Optional[np.ndarray]) -> bool:
        """Check that a face crop is non-empty, finite, and has valid dimensions."""
        if image is None or not isinstance(image, np.ndarray):
            return False
        if image.size == 0 or image.ndim not in (2, 3):
            return False
        h, w = image.shape[:2]
        if h < 4 or w < 4:
            return False
        if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
            return False
        return True

    def preprocess_single(self, image: np.ndarray) -> np.ndarray:
        """Transform a single face image/crop into a model-ready tensor (without batch axis)."""
        if not self.is_valid_crop(image):
            raise ValueError("Invalid or empty face crop supplied to ImagePreprocessor.")

        img = image
        if img.dtype != np.uint8:
            # Handle float arrays passed from datasets cleanly
            if np.issubdtype(img.dtype, np.floating) and float(np.max(img)) <= 1.0:
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img, 0, 255).astype(np.uint8)

        # Convert color space consistently
        if self.cfg.color_mode == "grayscale":
            if img.ndim == 3:
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
                elif img.shape[2] == 1:
                    img = img[:, :, 0]
        else:
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.shape[2] == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            elif img.shape[2] == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)

        # Light Gaussian denoising preserves expression edges while suppressing camera sensor noise
        if self.cfg.apply_gaussian_denoise:
            k = self.cfg.denoise_kernel_size
            if k >= 3 and k % 2 == 1:
                img = cv2.GaussianBlur(img, (k, k), 0)

        # Optional mild CLAHE contrast normalization
        if self.cfg.apply_clahe and self.cfg.color_mode == "grayscale":
            clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4))
            img = clahe.apply(img)

        # Resize to target model dimensions
        target_w, target_h = self.cfg.target_size
        interp = (
            cv2.INTER_AREA
            if (img.shape[0] > target_h or img.shape[1] > target_w)
            else cv2.INTER_CUBIC
        )
        resized = cv2.resize(img, (target_w, target_h), interpolation=interp)

        # Normalize pixel values
        arr = resized.astype(np.float32)
        if self.cfg.normalize_mode == "zero_one":
            arr = arr / 255.0
        elif self.cfg.normalize_mode == "neg_one_one":
            arr = (arr / 127.5) - 1.0
        elif self.cfg.normalize_mode == "raw_255":
            pass
        else:
            raise ValueError(f"Unsupported normalize_mode: {self.cfg.normalize_mode}")

        # Shape into NHWC or NCHW single sample
        if self.cfg.color_mode == "grayscale":
            if self.cfg.channel_order == "nchw":
                return arr[np.newaxis, :, :]  # (1, H, W)
            return arr[:, :, np.newaxis]      # (H, W, 1)

        if self.cfg.channel_order == "nchw":
            return np.transpose(arr, (2, 0, 1))  # (C, H, W)
        return arr                               # (H, W, C)

    def preprocess_for_inference(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Preprocess a single face crop and add batch dimension (1, ...). Returns None if invalid."""
        if not self.is_valid_crop(image):
            return None
        sample = self.preprocess_single(image)
        return np.expand_dims(sample, axis=0)

    def preprocess_batch(self, images: List[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
        """Preprocess a list of face crops into a single batch tensor.

        Returns (batch_array, valid_indices) so invalid crops never crash multi-face inference.
        """
        samples: List[np.ndarray] = []
        valid_indices: List[int] = []
        for idx, img in enumerate(images):
            if not self.is_valid_crop(img):
                continue
            try:
                samples.append(self.preprocess_single(img))
                valid_indices.append(idx)
            except ValueError:
                continue

        if not samples:
            return np.empty((0,), dtype=np.float32), []
        return np.stack(samples, axis=0).astype(np.float32), valid_indices
