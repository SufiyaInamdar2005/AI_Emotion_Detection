"""Deep learning emotion recognition engine supporting Keras CNN and pretrained ONNX FER+."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from modules.image_preprocessor import ImagePreprocessor, PreprocessingConfig
from utils.helpers import download_file, load_json

logger = logging.getLogger("emotion_detection.classifier")


def _softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Numerically stable softmax with optional temperature scaling."""
    t = max(0.05, float(temperature))
    scaled = logits.astype(np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    return probs.astype(np.float32)


def _calibrate_probabilities(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply post-hoc temperature scaling to probability vectors via log-probabilities."""
    if abs(temperature - 1.0) < 1e-4:
        return probs.astype(np.float32)
    eps = 1e-7
    log_probs = np.log(np.clip(probs, eps, 1.0))
    return _softmax(log_probs, temperature=temperature)


@dataclass
class EmotionPrediction:
    """Structured facial expression prediction for a single detected face."""

    face_id: int
    predicted_expression: str
    top_raw_expression: str
    confidence: float
    is_uncertain: bool
    uncertainty_reason: Optional[str]
    all_scores: Dict[str, float]
    raw_probabilities: np.ndarray
    calibration_applied: bool = False

    def formatted_summary(self) -> str:
        status = "Low Confidence / Uncertain" if self.is_uncertain else "Confident Estimate"
        lines = [
            f"Detected Face: {self.face_id}",
            f"Predicted Expression: {self.predicted_expression} (Estimated facial expression)",
            f"Model Score: {self.confidence * 100.0:.1f}%",
            f"Status: {status}",
        ]
        if self.uncertainty_reason:
            lines.append(f"Note: {self.uncertainty_reason}")
        return "\n".join(lines)


class EmotionClassifier:
    """Loads a trained Keras CNN or Apache-2.0 ONNX FER+ model and runs batched inference."""

    def __init__(
        self,
        model_preference: str = "auto",  # "auto" | "keras" | "onnx"
        confidence_threshold: float = config.DEFAULT_CONFIDENCE_THRESHOLD,
        margin_threshold: float = config.DEFAULT_MARGIN_THRESHOLD,
        temperature: Optional[float] = None,
    ) -> None:
        self.model_preference = model_preference.lower()
        self.confidence_threshold = float(confidence_threshold)
        self.margin_threshold = float(margin_threshold)

        self.backend: str = "none"  # "keras" | "onnx" | "none"
        self.model_name: str = "No model loaded"
        self.model_source: str = "N/A"
        self.is_loaded: bool = False
        self.status_message: str = "No emotion classification model loaded."
        self.class_names: List[str] = list(config.FULL_7_CLASSES)
        self.temperature: float = 1.0
        self.calibration_applied: bool = False

        self._keras_model: Any = None
        self._onnx_session: Any = None
        self._onnx_input_name: str = ""
        self._preprocessor: ImagePreprocessor = ImagePreprocessor()

        self.load_model(temperature_override=temperature)

    @staticmethod
    def ensure_pretrained_onnx() -> Tuple[bool, str]:
        """Download the Apache-2.0 ONNX Model Zoo FER+ model if not already present."""
        if config.ONNX_PRETRAINED_PATH.exists() and config.ONNX_PRETRAINED_PATH.stat().st_size > 0:
            return True, "Pretrained ONNX FER+ model is already available locally."
        meta = config.PRETRAINED_SOURCES["ferplus_onnx"]
        return download_file(meta["url"], config.ONNX_PRETRAINED_PATH)

    def _load_calibration_temperature(self, override: Optional[float]) -> None:
        if override is not None and override > 0:
            self.temperature = float(override)
            self.calibration_applied = abs(self.temperature - 1.0) >= 1e-4
            return

        report = load_json(config.EVALUATION_REPORT_PATH)
        if (
            self.backend == "keras"
            and isinstance(report, dict)
            and "calibration_temperature" in report
        ):
            temp = float(report["calibration_temperature"])
            if temp > 0:
                self.temperature = temp
                self.calibration_applied = abs(temp - 1.0) >= 1e-4
                return

        self.temperature = 1.0
        self.calibration_applied = False

    def _load_keras_model(self) -> Tuple[bool, str]:
        target_path = (
            config.KERAS_MODEL_PATH
            if config.KERAS_MODEL_PATH.exists()
            else config.BEST_CHECKPOINT_PATH
        )
        if not target_path.exists():
            return False, "Trained Keras model file not found."

        try:
            import tensorflow as tf

            model = tf.keras.models.load_model(target_path, compile=False)
            labels_data = load_json(config.CLASS_LABELS_PATH)
            if isinstance(labels_data, dict) and "class_names" in labels_data:
                self.class_names = [str(x) for x in labels_data["class_names"]]
            elif isinstance(labels_data, list):
                self.class_names = [str(x) for x in labels_data]
            else:
                out_units = int(model.output_shape[-1])
                if out_units == 5:
                    self.class_names = list(config.PRIMARY_5_CLASSES)
                else:
                    self.class_names = list(config.FULL_7_CLASSES[:out_units])

            self._preprocessor = ImagePreprocessor.from_json(config.PREPROCESSING_CONFIG_PATH)
            self._keras_model = model
            self.backend = "keras"
            self.model_name = target_path.name
            self.model_source = "Locally Trained FER2013 Keras CNN"
            self.is_loaded = True
            self.status_message = (
                f"Loaded trained Keras CNN ({target_path.name}, {len(self.class_names)} classes)."
            )
            return True, self.status_message
        except Exception as exc:
            logger.error("Error loading Keras model from %s: %s", target_path, exc)
            return False, f"Failed to load Keras model: {exc}"

    def _load_onnx_model(self) -> Tuple[bool, str]:
        if not config.ONNX_PRETRAINED_PATH.exists():
            return False, "Pretrained ONNX FER+ model not found."

        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            session = ort.InferenceSession(str(config.ONNX_PRETRAINED_PATH), providers=providers)
            input_meta = session.get_inputs()[0]
            input_shape = input_meta.shape  # Typically [None, 1, 64, 64]
            h = int(input_shape[2]) if isinstance(input_shape[2], int) else 64
            w = int(input_shape[3]) if isinstance(input_shape[3], int) else 64

            self._onnx_session = session
            self._onnx_input_name = input_meta.name
            self.class_names = list(config.FERPLUS_RAW_LABELS)
            self._preprocessor = ImagePreprocessor(
                PreprocessingConfig(
                    target_size=(w, h),
                    color_mode="grayscale",
                    normalize_mode="raw_255",
                    apply_gaussian_denoise=True,
                    denoise_kernel_size=3,
                    apply_clahe=False,
                    channel_order="nchw",
                )
            )
            self.backend = "onnx"
            self.model_name = config.ONNX_PRETRAINED_PATH.name
            self.model_source = "ONNX Model Zoo (Microsoft FER+, Apache-2.0)"
            self.is_loaded = True
            self.status_message = (
                f"Loaded pretrained ONNX FER+ model ({w}x{h} grayscale, 8 classes)."
            )
            return True, self.status_message
        except Exception as exc:
            logger.error("Error loading ONNX model: %s", exc)
            return False, f"Failed to load ONNX model: {exc}"

    def load_model(self, temperature_override: Optional[float] = None) -> None:
        """Load preferred model backend cleanly without fabricating weights."""
        self.is_loaded = False
        self.backend = "none"
        self._keras_model = None
        self._onnx_session = None

        errors: List[str] = []
        if self.model_preference in ("auto", "keras"):
            ok, msg = self._load_keras_model()
            if ok:
                self._load_calibration_temperature(temperature_override)
                return
            errors.append(msg)

        if self.model_preference in ("auto", "onnx"):
            ok, msg = self._load_onnx_model()
            if ok:
                self._load_calibration_temperature(temperature_override)
                return
            errors.append(msg)

        self.model_name = "Unavailable"
        self.model_source = "None"
        self.status_message = (
            "No model available (" + " | ".join(errors) + "). "
            "Train a model via `python train.py` or download the pretrained ONNX FER+ model."
        )

    @property
    def preprocessing_config(self) -> PreprocessingConfig:
        return self._preprocessor.cfg

    def predict_raw_batch(self, face_crops: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        """Run batched inference and return raw probability vectors aligned with `face_crops`."""
        if not self.is_loaded:
            raise RuntimeError(self.status_message)

        if not face_crops:
            return []

        batch_tensor, valid_indices = self._preprocessor.preprocess_batch(face_crops)
        results: List[Optional[np.ndarray]] = [None] * len(face_crops)
        if len(valid_indices) == 0:
            return results

        if self.backend == "keras":
            preds = self._keras_model.predict(batch_tensor, verbose=0)
            preds = np.asarray(preds, dtype=np.float32)
            # Ensure valid probability simplex even if model outputs logits
            row_sums = np.sum(preds, axis=-1, keepdims=True)
            if np.any(preds < 0) or not np.allclose(row_sums, 1.0, atol=1e-2):
                probs_batch = _softmax(preds, temperature=self.temperature)
            else:
                probs_batch = _calibrate_probabilities(preds, temperature=self.temperature)
        elif self.backend == "onnx":
            input_batch_dim = self._onnx_session.get_inputs()[0].shape[0]
            if isinstance(input_batch_dim, int) and input_batch_dim == 1 and len(batch_tensor) > 1:
                logit_rows = [
                    self._onnx_session.run(
                        None, {self._onnx_input_name: batch_tensor[i : i + 1]}
                    )[0][0]
                    for i in range(len(batch_tensor))
                ]
                logits = np.asarray(logit_rows, dtype=np.float32)
            else:
                outputs = self._onnx_session.run(None, {self._onnx_input_name: batch_tensor})
                logits = np.asarray(outputs[0], dtype=np.float32)
            probs_batch = _softmax(logits, temperature=self.temperature)
        else:
            raise RuntimeError("No active inference backend.")

        for batch_pos, orig_idx in enumerate(valid_indices):
            vec = probs_batch[batch_pos]
            vec = vec / max(float(np.sum(vec)), 1e-8)
            results[orig_idx] = vec.astype(np.float32)

        return results

    def build_prediction(
        self,
        probs: np.ndarray,
        face_id: int = 1,
    ) -> EmotionPrediction:
        """Convert a probability vector (raw or temporally smoothed) into an EmotionPrediction."""
        probs = np.asarray(probs, dtype=np.float32)
        probs = probs / max(float(np.sum(probs)), 1e-8)

        sorted_indices = np.argsort(probs)[::-1]
        top_idx = int(sorted_indices[0])
        top_score = float(probs[top_idx])
        top_label = self.class_names[top_idx]

        second_score = float(probs[int(sorted_indices[1])]) if len(sorted_indices) > 1 else 0.0
        margin = top_score - second_score

        uncertainty_reason: Optional[str] = None
        is_uncertain = False
        if top_score < self.confidence_threshold:
            is_uncertain = True
            uncertainty_reason = (
                f"Top score ({top_score * 100:.1f}%) is below threshold "
                f"({self.confidence_threshold * 100:.0f}%)."
            )
        elif self.margin_threshold > 0 and margin < self.margin_threshold:
            is_uncertain = True
            uncertainty_reason = (
                f"Ambiguous expression: top-2 margin ({margin * 100:.1f}%) is below "
                f"{self.margin_threshold * 100:.0f}%."
            )

        predicted_expression = "Uncertain" if is_uncertain else top_label
        all_scores = {
            name: float(probs[i]) for i, name in enumerate(self.class_names) if i < len(probs)
        }

        return EmotionPrediction(
            face_id=face_id,
            predicted_expression=predicted_expression,
            top_raw_expression=top_label,
            confidence=top_score,
            is_uncertain=is_uncertain,
            uncertainty_reason=uncertainty_reason,
            all_scores=all_scores,
            raw_probabilities=probs,
            calibration_applied=self.calibration_applied,
        )

    def predict_face(self, face_crop: np.ndarray, face_id: int = 1) -> Optional[EmotionPrediction]:
        """Predict expression for a single facial crop."""
        raw_list = self.predict_raw_batch([face_crop])
        if not raw_list or raw_list[0] is None:
            return None
        return self.build_prediction(raw_list[0], face_id=face_id)

    def predict_faces(
        self, face_crops: List[np.ndarray], face_ids: Optional[List[int]] = None
    ) -> List[Optional[EmotionPrediction]]:
        """Predict expressions for multiple facial crops in a single batched pass."""
        raw_list = self.predict_raw_batch(face_crops)
        ids = face_ids or list(range(1, len(face_crops) + 1))
        predictions: List[Optional[EmotionPrediction]] = []
        for idx, vec in enumerate(raw_list):
            if vec is None:
                predictions.append(None)
            else:
                predictions.append(self.build_prediction(vec, face_id=ids[idx]))
        return predictions
