"""Central configuration for the AI-Based Real-Time Emotion Detection System."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Base directories
BASE_DIR: Path = Path(__file__).resolve().parent
MODULES_DIR: Path = BASE_DIR / "modules"
MODELS_DIR: Path = BASE_DIR / "models"
DATASET_DIR: Path = BASE_DIR / "dataset"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
ANNOTATED_IMAGES_DIR: Path = OUTPUTS_DIR / "annotated_images"
TRAINING_GRAPHS_DIR: Path = OUTPUTS_DIR / "training_graphs"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
ASSETS_DIR: Path = BASE_DIR / "assets"
UTILS_DIR: Path = BASE_DIR / "utils"

# Ensure core output directories exist at startup
for _directory in (
    MODELS_DIR,
    DATASET_DIR,
    ANNOTATED_IMAGES_DIR,
    TRAINING_GRAPHS_DIR,
    REPORTS_DIR,
    ASSETS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# Model & artifact paths
KERAS_MODEL_PATH: Path = MODELS_DIR / "emotion_model.keras"
BEST_CHECKPOINT_PATH: Path = MODELS_DIR / "emotion_model_best.keras"
ONNX_PRETRAINED_PATH: Path = MODELS_DIR / "emotion-ferplus-8.onnx"
CLASS_LABELS_PATH: Path = MODELS_DIR / "class_labels.json"
PREPROCESSING_CONFIG_PATH: Path = MODELS_DIR / "preprocessing_config.json"
TRAINING_HISTORY_PATH: Path = REPORTS_DIR / "training_history.json"
EVALUATION_REPORT_PATH: Path = REPORTS_DIR / "evaluation_report.json"

# OpenCV DNN face detector paths (ResNet-10 SSD)
DNN_PROTOTXT_PATH: Path = MODELS_DIR / "deploy.prototxt"
DNN_CAFFEMODEL_PATH: Path = MODELS_DIR / "res10_300x300_ssd_iter_140000.caffemodel"

# Canonical download sources (verified open-source repositories)
PRETRAINED_SOURCES: Dict[str, Dict[str, str]] = {
    "ferplus_onnx": {
        "url": "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
        "license": "Apache-2.0",
        "source": "ONNX Model Zoo (Microsoft FER+)",
        "filename": "emotion-ferplus-8.onnx",
    },
    "dnn_prototxt": {
        "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        "license": "Apache-2.0",
        "source": "OpenCV Official Repository",
        "filename": "deploy.prototxt",
    },
    "dnn_caffemodel": {
        "url": "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        "license": "Apache-2.0",
        "source": "OpenCV 3rdparty Official Repository",
        "filename": "res10_300x300_ssd_iter_140000.caffemodel",
    },
}

# Expression labels (FER2013 canonical order)
FER2013_LABEL_MAP: Dict[int, str] = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprised",
    6: "Neutral",
}

PRIMARY_5_CLASSES: List[str] = ["Happy", "Sad", "Angry", "Surprised", "Neutral"]
FULL_7_CLASSES: List[str] = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprised", "Neutral"]

# ONNX FER+ 8-class raw order
FERPLUS_RAW_LABELS: List[str] = [
    "Neutral",
    "Happy",
    "Surprised",
    "Sad",
    "Angry",
    "Disgust",
    "Fear",
    "Contempt",
]

# Distinct BGR (for OpenCV) and Hex (for Plotly/UI) colors per expression
EMOTION_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Happy": (80, 220, 100),       # Green
    "Sad": (235, 145, 50),         # Blue
    "Angry": (75, 75, 245),        # Red
    "Surprised": (40, 165, 255),   # Orange
    "Neutral": (175, 180, 190),    # Gray
    "Fear": (220, 95, 185),        # Purple
    "Disgust": (60, 215, 235),     # Yellow
    "Contempt": (160, 140, 210),   # Muted Lavender
    "Uncertain": (140, 150, 165),  # Slate Gray
}

EMOTION_COLORS_HEX: Dict[str, str] = {
    "Happy": "#22c55e",
    "Sad": "#3b82f6",
    "Angry": "#ef4444",
    "Surprised": "#f97316",
    "Neutral": "#94a3b8",
    "Fear": "#a855f7",
    "Disgust": "#eab308",
    "Contempt": "#c084fc",
    "Uncertain": "#64748b",
}

# Default preprocessing configuration (must remain identical across training & inference)
DEFAULT_PREPROCESSING: Dict[str, object] = {
    "target_size": [48, 48],
    "color_mode": "grayscale",
    "normalize_mode": "zero_one",  # pixels / 255.0
    "apply_gaussian_denoise": True,
    "denoise_kernel_size": 3,
    "apply_clahe": False,
}

# Default training configuration
@dataclass
class TrainingConfig:
    """Reproducible hyperparameters for FER2013 CNN training."""

    dataset_path: Path = DATASET_DIR
    input_shape: Tuple[int, int, int] = (48, 48, 1)
    num_classes: int = 7
    class_names: List[str] = field(default_factory=lambda: list(FULL_7_CLASSES))
    batch_size: int = 64
    epochs: int = 50
    learning_rate: float = 1e-3
    validation_split: float = 0.15
    test_split: float = 0.15
    early_stopping_patience: int = 8
    reduce_lr_patience: int = 4
    random_seed: int = 42
    use_class_weights: bool = True
    l2_reg: float = 1e-4


# Default runtime / inference configuration
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.45
DEFAULT_MARGIN_THRESHOLD: float = 0.08
DEFAULT_SMOOTHING_ALPHA: float = 0.40
DEFAULT_SMOOTHING_WINDOW: int = 5
DEFAULT_FACE_DETECTOR_BACKEND: str = "auto"  # "auto" | "dnn" | "haar"
DEFAULT_DETECTION_CONFIDENCE: float = 0.55
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_PROCESS_EVERY_N_FRAMES: int = 1
DEFAULT_DETECTION_SCALE: float = 0.75

# Responsible AI disclaimer
RESPONSIBLE_AI_DISCLAIMER: str = (
    "Outputs represent estimated visible facial expression patterns only, not a definitive "
    "measurement of a person's internal emotional state, thoughts, personality, or mental health. "
    "All video and image processing runs locally on your device; no frames are uploaded or stored "
    "without explicit user action."
)
