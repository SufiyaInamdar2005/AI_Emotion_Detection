"""Complete CNN training and evaluation pipeline for FER2013 facial expression recognition."""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

import config
from dataset.setup_dataset import CANONICAL_FOLDER_ALIASES, IMAGE_EXTENSIONS, inspect_dataset
from modules.image_preprocessor import ImagePreprocessor, PreprocessingConfig
from modules.model_evaluation import evaluate_model_outputs
from utils.helpers import save_json, utc_timestamp_iso

logger = logging.getLogger("emotion_detection.train")


def set_global_seed(seed: int) -> None:
    """Ensure reproducible training runs across Python, NumPy, and TensorFlow."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _image_hash(img: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(img).tobytes()).hexdigest()


def _load_from_csv(
    csv_path: Path,
    target_classes: List[str],
    preprocessor: ImagePreprocessor,
    val_split: float,
    test_split: float,
    seed: int,
    max_samples: Optional[int] = None,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Dict[str, int]]:
    """Load and split FER2013 CSV safely without train/val/test leakage."""
    df = pd.read_csv(csv_path)
    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    class_to_idx = {name: i for i, name in enumerate(target_classes)}

    splits_raw: Dict[str, Tuple[List[np.ndarray], List[int], List[str]]] = {
        "Training": ([], [], []),
        "PublicTest": ([], [], []),
        "PrivateTest": ([], [], []),
    }
    skipped = 0
    has_usage = "Usage" in df.columns

    for row in df.itertuples(index=False):
        emotion_id = int(getattr(row, "emotion"))
        label_name = config.FER2013_LABEL_MAP.get(emotion_id)
        if label_name not in class_to_idx:
            continue

        pixels_str = str(getattr(row, "pixels")).strip()
        try:
            vals = np.fromstring(pixels_str, dtype=np.uint8, sep=" ")
            if vals.size != 48 * 48:
                skipped += 1
                continue
            raw_img = vals.reshape((48, 48))
            processed = preprocessor.preprocess_single(raw_img)
        except Exception:
            skipped += 1
            continue

        usage = str(getattr(row, "Usage")) if has_usage else "Training"
        if usage not in splits_raw:
            usage = "Training"

        bucket_x, bucket_y, bucket_h = splits_raw[usage]
        bucket_x.append(processed)
        bucket_y.append(class_to_idx[label_name])
        bucket_h.append(_image_hash(raw_img))

    x_train_all = np.asarray(splits_raw["Training"][0], dtype=np.float32)
    y_train_all = np.asarray(splits_raw["Training"][1], dtype=np.int64)
    h_train_all = splits_raw["Training"][2]

    if len(x_train_all) == 0:
        raise ValueError("No valid training rows found in FER2013 CSV.")

    # If official PublicTest & PrivateTest exist, split validation from Training
    # (or use PublicTest as val and PrivateTest as test) while preventing hash leakage.
    pub_x, pub_y, pub_h = splits_raw["PublicTest"]
    priv_x, priv_y, priv_h = splits_raw["PrivateTest"]

    if len(pub_x) > 0 and len(priv_x) > 0:
        x_train, y_train, h_train = x_train_all, y_train_all, set(h_train_all)
        x_val_list, y_val_list, val_hashes = [], [], set()
        for img, lbl, h in zip(pub_x, pub_y, pub_h):
            if h not in h_train:
                x_val_list.append(img)
                y_val_list.append(lbl)
                val_hashes.add(h)

        x_test_list, y_test_list = [], []
        for img, lbl, h in zip(priv_x, priv_y, priv_h):
            if h not in h_train and h not in val_hashes:
                x_test_list.append(img)
                y_test_list.append(lbl)

        x_val = np.asarray(x_val_list, dtype=np.float32)
        y_val = np.asarray(y_val_list, dtype=np.int64)
        x_test = np.asarray(x_test_list, dtype=np.float32)
        y_test = np.asarray(y_test_list, dtype=np.int64)
    else:
        # Deduplicate before stratified train/val/test split
        seen: set[str] = set()
        dedup_x, dedup_y = [], []
        for img, lbl, h in zip(x_train_all, y_train_all, h_train_all):
            if h not in seen:
                seen.add(h)
                dedup_x.append(img)
                dedup_y.append(lbl)
        x_all = np.asarray(dedup_x, dtype=np.float32)
        y_all = np.asarray(dedup_y, dtype=np.int64)

        x_rem, x_test, y_rem, y_test = train_test_split(
            x_all, y_all, test_size=test_split, stratify=y_all, random_state=seed
        )
        rel_val = val_split / max(1e-6, (1.0 - test_split))
        x_train, x_val, y_train, y_val = train_test_split(
            x_rem, y_rem, test_size=rel_val, stratify=y_rem, random_state=seed
        )

    stats = {
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "skipped_corrupt": int(skipped),
    }
    return (x_train, y_train), (x_val, y_val), (x_test, y_test), stats


def _load_directory_split(
    split_dir: Path,
    class_to_idx: Dict[str, int],
    preprocessor: ImagePreprocessor,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[int], List[str], int]:
    items: List[Tuple[Path, int]] = []
    for sub in sorted(split_dir.iterdir()):
        if not sub.is_dir():
            continue
        canonical = CANONICAL_FOLDER_ALIASES.get(sub.name.lower())
        if canonical is None or canonical not in class_to_idx:
            continue
        cls_idx = class_to_idx[canonical]
        for file_path in sorted(sub.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                items.append((file_path, cls_idx))

    if max_samples is not None and max_samples < len(items):
        rng = random.Random(seed)
        items = rng.sample(items, max_samples)

    images: List[np.ndarray] = []
    labels: List[int] = []
    hashes: List[str] = []
    skipped = 0

    for file_path, cls_idx in items:
        img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            skipped += 1
            continue
        try:
            processed = preprocessor.preprocess_single(img)
            images.append(processed)
            labels.append(cls_idx)
            hashes.append(_image_hash(img))
        except Exception:
            skipped += 1

    return images, labels, hashes, skipped


def _load_from_directory(
    dataset_dir: Path,
    target_classes: List[str],
    preprocessor: ImagePreprocessor,
    val_split: float,
    test_split: float,
    seed: int,
    max_samples: Optional[int] = None,
) -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray], Dict[str, int]]:
    class_to_idx = {name: i for i, name in enumerate(target_classes)}
    train_dir = dataset_dir / "train"
    test_dir = dataset_dir / "test"
    val_dir = dataset_dir / "validation"
    if not val_dir.exists():
        val_dir = dataset_dir / "val"

    tr_x, tr_y, tr_h, skipped = _load_directory_split(
        train_dir, class_to_idx, preprocessor, max_samples=max_samples, seed=seed
    )
    if not tr_x:
        raise ValueError(f"No valid training images loaded from {train_dir}.")

    train_hash_set = set(tr_h)

    if val_dir.exists():
        va_x, va_y, va_h, sk_v = _load_directory_split(
            val_dir, class_to_idx, preprocessor, max_samples=max_samples, seed=seed
        )
        skipped += sk_v
        filtered_vx, filtered_vy, val_hash_set = [], [], set()
        for img, lbl, h in zip(va_x, va_y, va_h):
            if h not in train_hash_set:
                filtered_vx.append(img)
                filtered_vy.append(lbl)
                val_hash_set.add(h)
        x_train = np.asarray(tr_x, dtype=np.float32)
        y_train = np.asarray(tr_y, dtype=np.int64)
        x_val = np.asarray(filtered_vx, dtype=np.float32)
        y_val = np.asarray(filtered_vy, dtype=np.int64)
    else:
        # Deduplicate inside train before splitting val out
        seen: set[str] = set()
        dedup_x, dedup_y = [], []
        for img, lbl, h in zip(tr_x, tr_y, tr_h):
            if h not in seen:
                seen.add(h)
                dedup_x.append(img)
                dedup_y.append(lbl)
        x_tr_arr = np.asarray(dedup_x, dtype=np.float32)
        y_tr_arr = np.asarray(dedup_y, dtype=np.int64)
        x_train, x_val, y_train, y_val = train_test_split(
            x_tr_arr, y_tr_arr, test_size=val_split, stratify=y_tr_arr, random_state=seed
        )
        val_hash_set = set()

    if test_dir.exists():
        te_x, te_y, te_h, sk_t = _load_directory_split(
            test_dir, class_to_idx, preprocessor, max_samples=max_samples, seed=seed
        )
        skipped += sk_t
        filtered_tx, filtered_ty = [], []
        for img, lbl, h in zip(te_x, te_y, te_h):
            if h not in train_hash_set and h not in val_hash_set:
                filtered_tx.append(img)
                filtered_ty.append(lbl)
        x_test = np.asarray(filtered_tx, dtype=np.float32)
        y_test = np.asarray(filtered_ty, dtype=np.int64)
    else:
        x_train, x_test, y_train, y_test = train_test_split(
            x_train, y_train, test_size=test_split, stratify=y_train, random_state=seed
        )

    stats = {
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "test_samples": int(len(x_test)),
        "skipped_corrupt": int(skipped),
    }
    return (x_train, y_train), (x_val, y_val), (x_test, y_test), stats


def build_emotion_cnn(
    input_shape: Tuple[int, int, int] = (48, 48, 1),
    num_classes: int = 7,
    l2_reg: float = 1e-4,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build a regularized 4-block CNN tailored for 48x48 grayscale facial expression classification."""
    reg = tf.keras.regularizers.l2(l2_reg)
    inputs = tf.keras.Input(shape=input_shape, name="face_input")

    # Block 1
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg)(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Dropout(0.20)(x)

    # Block 2
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Dropout(0.25)(x)

    # Block 3
    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Dropout(0.30)(x)

    # Block 4
    x = tf.keras.layers.Conv2D(256, (3, 3), padding="same", kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = tf.keras.layers.Dropout(0.35)(x)

    # Classification head
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(256, kernel_regularizer=reg)(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Activation("relu")(x)
    x = tf.keras.layers.Dropout(0.45)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="emotion_probs")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="fer2013_emotion_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def _build_tf_datasets(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    batch_size: int,
    seed: int,
) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    """Create training (with augmentation) and validation tf.data pipelines."""
    y_train_oh = tf.keras.utils.to_categorical(y_train, num_classes=num_classes)
    y_val_oh = tf.keras.utils.to_categorical(y_val, num_classes=num_classes)

    augmentation = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.06, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomTranslation(0.06, 0.06, fill_mode="nearest", seed=seed),
            tf.keras.layers.RandomZoom(0.08, fill_mode="nearest", seed=seed),
        ],
        name="train_augmentation",
    )

    train_ds = tf.data.Dataset.from_tensor_slices((x_train, y_train_oh))
    train_ds = train_ds.shuffle(buffer_size=min(len(x_train), 10000), seed=seed)
    train_ds = train_ds.batch(batch_size)
    train_ds = train_ds.map(
        lambda imgs, lbls: (augmentation(imgs, training=True), lbls),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    val_ds = tf.data.Dataset.from_tensor_slices((x_val, y_val_oh))
    val_ds = val_ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def train_pipeline(
    dataset_dir: Path = config.DATASET_DIR,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    num_classes: int = 7,
    seed: int = 42,
    use_class_weights: bool = True,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Execute end-to-end dataset validation, CNN training, calibration, and evaluation."""
    set_global_seed(seed)
    dataset_info = inspect_dataset(dataset_dir)
    if not dataset_info.get("found"):
        raise FileNotFoundError(str(dataset_info.get("message")))

    target_classes = (
        list(config.PRIMARY_5_CLASSES) if num_classes == 5 else list(config.FULL_7_CLASSES)
    )

    preproc_cfg = PreprocessingConfig.from_dict(config.DEFAULT_PREPROCESSING)
    preproc_cfg.channel_order = "nhwc"
    preprocessor = ImagePreprocessor(preproc_cfg)

    logger.info("Loading dataset (%s) for classes: %s", dataset_info["format"], target_classes)
    if dataset_info["format"] == "csv":
        (x_train, y_train), (x_val, y_val), (x_test, y_test), ds_stats = _load_from_csv(
            Path(str(dataset_info["path"])),
            target_classes,
            preprocessor,
            val_split=0.15,
            test_split=0.15,
            seed=seed,
            max_samples=max_samples,
        )
    else:
        (x_train, y_train), (x_val, y_val), (x_test, y_test), ds_stats = _load_from_directory(
            dataset_dir,
            target_classes,
            preprocessor,
            val_split=0.15,
            test_split=0.15,
            seed=seed,
            max_samples=max_samples,
        )

    logger.info(
        "Dataset ready -> Train: %d | Val: %d | Test: %d | Skipped: %d",
        ds_stats["train_samples"],
        ds_stats["val_samples"],
        ds_stats["test_samples"],
        ds_stats["skipped_corrupt"],
    )

    class_weights_dict: Optional[Dict[int, float]] = None
    if use_class_weights:
        present_classes = np.unique(y_train)
        weights = compute_class_weight(
            class_weight="balanced", classes=present_classes, y=y_train
        )
        class_weights_dict = {int(c): float(w) for c, w in zip(present_classes, weights)}

    model = build_emotion_cnn(
        input_shape=(preproc_cfg.target_size[1], preproc_cfg.target_size[0], 1),
        num_classes=len(target_classes),
        learning_rate=learning_rate,
    )

    train_ds, val_ds = _build_tf_datasets(
        x_train, y_train, x_val, y_val, len(target_classes), batch_size, seed
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(config.BEST_CHECKPOINT_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights_dict,
        verbose=1,
    )

    # Save trained model, labels, preprocessing config, and history
    model.save(config.KERAS_MODEL_PATH)
    preprocessor.save_config(config.PREPROCESSING_CONFIG_PATH)
    save_json(
        config.CLASS_LABELS_PATH,
        {
            "class_names": target_classes,
            "num_classes": len(target_classes),
            "trained_at": utc_timestamp_iso(),
            "dataset_format": dataset_info["format"],
        },
    )

    history_dict = {
        k: [float(val) for val in vals] for k, vals in history.history.items()
    }
    save_json(config.TRAINING_HISTORY_PATH, history_dict)

    # Evaluate on held-out validation and test splits
    y_test_oh = tf.keras.utils.to_categorical(y_test, num_classes=len(target_classes))
    test_loss, _ = model.evaluate(x_test, y_test_oh, batch_size=batch_size, verbose=0)
    val_probs = model.predict(x_val, batch_size=batch_size, verbose=0)
    test_probs = model.predict(x_test, batch_size=batch_size, verbose=0)

    report = evaluate_model_outputs(
        y_true=y_test,
        test_probs=test_probs,
        class_names=target_classes,
        history_dict=history_dict,
        val_probs=val_probs,
        y_val=y_val,
        test_loss=float(test_loss),
        dataset_summary=ds_stats,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train FER2013 Facial Expression CNN.")
    parser.add_argument("--dataset-dir", type=Path, default=config.DATASET_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--classes", type=int, choices=[5, 7], default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on samples per split for fast debugging runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        report = train_pipeline(
            dataset_dir=args.dataset_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            num_classes=args.classes,
            seed=args.seed,
            use_class_weights=not args.no_class_weights,
            max_samples=args.max_samples,
        )
        print("\n=== Training & Evaluation Complete ===")
        print(f"Model saved to: {config.KERAS_MODEL_PATH}")
        print(f"Test Accuracy:  {report['test_accuracy'] * 100:.2f}%")
        print(f"Macro F1-Score: {report['macro_f1']:.4f}")
        print(f"Calibration T:  {report['calibration_temperature']:.3f}")
    except FileNotFoundError as exc:
        logger.error("Dataset missing: %s", exc)
        sys.exit(1)
    except Exception as exc:
        logger.exception("Training failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
