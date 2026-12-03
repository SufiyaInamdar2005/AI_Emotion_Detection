# AI-Based Real-Time Emotion Detection System

An end-to-end computer vision and deep learning web application that detects one or multiple human faces in a live webcam feed or uploaded images and estimates visible facial expression patterns.

> **Important Responsible AI Notice:** This system estimates **visible facial expression patterns** only. Facial expressions are not a definitive measurement of a person's internal emotional state, intentions, personality, or mental health. All processing runs locally on your machine—no images or webcam frames are sent to external services or saved without explicit user action.

---

## 1. Key Features

- **Multi-Backend Face Detection**: Uses **OpenCV DNN (ResNet-10 SSD)** as the primary detector for improved handling of scale, moderate head rotation, and uneven lighting (with CLAHE luminance normalization), plus built-in **Haar Cascade** fallback.
- **Shared Preprocessing Pipeline**: Identical grayscale conversion, mild Gaussian noise reduction, resizing (`48×48` for FER2013 Keras CNN; `64×64` for ONNX FER+), and pixel normalization across training and inference.
- **Deep Learning Emotion Recognition**:
  - **Custom Keras CNN (`train.py`)**: 4-block CNN with Batch Normalization, ReLU, MaxPooling, Dropout, Global Average Pooling, L2 regularization, data augmentation, class weighting, Early Stopping, and Model Checkpointing.
  - **Out-of-the-Box Pretrained Backend**: Supports **ONNX Model Zoo FER+ (`emotion-ferplus-8.onnx`, Apache-2.0)** for immediate inference when FER2013 training has not yet been run locally.
- **Confidence Thresholding & Calibration**: Flags ambiguous or weak predictions as `Uncertain` / `Low Confidence` using configurable confidence and top-2 margin thresholds, and supports post-hoc **temperature scaling** calibrated on held-out validation data.
- **Flicker-Free Live Webcam Stream**: Threaded OpenCV capture with IoU-based multi-face tracking and per-person Exponential Moving Average (EMA) or rolling-window temporal smoothing.
- **Interactive 7-Section Streamlit Dashboard**: Dark cyan/blue UI featuring Home Dashboard, Live Emotion Detection, Upload Image Analysis (with PNG download), Emotion Analytics, Model Performance (real metrics only), Settings, and About Project.

---

## 2. Project Structure

```text
AI_Emotion_Detection/
├── app.py                          # Main Streamlit dashboard (7 pages)
├── train.py                        # FER2013 CNN training & evaluation pipeline
├── config.py                       # Centralized paths, classes, colors, thresholds
├── requirements.txt                # Python dependencies
├── README.md                       # Complete documentation
│
├── modules/
│   ├── face_detector.py            # OpenCV DNN & Haar Cascade face detector
│   ├── image_preprocessor.py       # Training/inference parity preprocessor
│   ├── emotion_classifier.py       # Keras & ONNX inference + uncertainty logic
│   ├── webcam_manager.py           # Threaded OpenCV webcam capture & FPS monitor
│   ├── prediction_smoother.py      # IoU multi-face tracker & EMA/rolling smoother
│   ├── analytics.py                # In-memory session statistics & event logs
│   └── model_evaluation.py         # Metrics, confusion matrix, temperature scaling
│
├── models/
│   ├── class_labels.json           # Class label schema & metadata
│   ├── deploy.prototxt             # OpenCV ResNet-10 SSD architecture (Apache-2.0)
│   ├── res10_300x300_ssd_iter_140000.caffemodel  # OpenCV SSD weights (Apache-2.0)
│   └── emotion-ferplus-8.onnx      # ONNX Model Zoo FER+ weights (Apache-2.0)
│
├── dataset/
│   ├── README.md                   # FER2013 setup guide
│   └── setup_dataset.py            # Dataset validator CLI
│
├── outputs/
│   ├── annotated_images/           # Opt-in saved annotated images
│   ├── training_graphs/            # Accuracy/loss & confusion matrix PNGs
│   └── reports/                    # evaluation_report.json, training_history.json, CSV
│
├── assets/
│   └── styles.css                  # Custom dark dashboard styling
│
├── utils/
│   ├── visualization.py            # OpenCV bounding boxes & Plotly charts
│   └── helpers.py                  # Image decoding, JSON I/O, downloads
│
└── tests/                          # Automated pytest unit & integration tests
```

---

## 3. Installation Instructions

1. **Prerequisites**: Python 3.11+ (tested on Python 3.14.7) and `pip`.
2. **Navigate to the project directory**:
   ```bash
   cd AI_Emotion_Detection
   ```
3. **(Recommended) Create and activate a virtual environment**:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```
4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 4. Running the Dashboard

Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
Then open the displayed local URL (typically `http://localhost:8501`) in your browser.

---

## 5. Dataset Download & Model Training (FER2013)

The app includes the verified **Apache-2.0 ONNX Model Zoo FER+** model (`models/emotion-ferplus-8.onnx`) so live webcam and image analysis work immediately. To train your own custom Keras CNN on **FER2013**:

1. **Download FER2013** from Kaggle (e.g., `msambare/fer2013` for folder format or `deadskull7/fer2013` for `fer2013.csv`).
2. **Place the data** inside `dataset/` using either:
   - Folder structure: `dataset/train/<emotion>/*.jpg` and `dataset/test/<emotion>/*.jpg`
   - CSV file: `dataset/fer2013.csv`
3. **Validate dataset integrity**:
   ```bash
   python dataset/setup_dataset.py --validate
   ```
4. **Train and evaluate the CNN**:
   ```bash
   # Full 7-class FER2013 training (50 epochs, EarlyStopping enabled)
   python train.py --epochs 50 --batch-size 64

   # Or 5 primary classes (Happy, Sad, Angry, Surprised, Neutral)
   python train.py --classes 5 --epochs 50 --batch-size 64
   ```
   After training completes, `models/emotion_model.keras`, `models/class_labels.json`, `models/preprocessing_config.json`, `outputs/reports/evaluation_report.json`, and training graphs in `outputs/training_graphs/` are generated automatically, and the **Model Performance** dashboard tab displays your real evaluation metrics.

---

## 6. Testing Live Webcam Detection

1. Start the app (`streamlit run app.py`) and select **Live Emotion Detection** from the sidebar.
2. (Optional) Open **Settings** first and click **Probe Connected Webcams** to confirm your camera index (`0` by default).
3. Click **▶ Start Camera**.
4. Verify live bounding boxes, expression labels, confidence percentages, FPS counter, and smooth label transitions.
5. Click **⏹ Stop Camera** (or switch pages) to immediately release the webcam hardware.

---

## 7. Automated Tests

Run the test suite with:
```bash
python -m pytest -v
```

---

## 8. Technical Architecture & College Project Overview

### Pipeline Flow
1. **Frame Acquisition**: `WebcamManager` spawns a daemon thread that continuously grabs frames from OpenCV `VideoCapture` using a single-slot lock buffer, ensuring the inference loop always processes the freshest frame instead of stale buffered frames.
2. **Face Localization**: `FaceDetector` applies mild LAB-space CLAHE normalization on a scaled detection image, runs ResNet-10 SSD (or Haar Cascades with frontal/alt2/profile fallback + Non-Maximum Suppression), and maps bounding boxes back to original coordinates.
3. **Preprocessing Parity**: `ImagePreprocessor` converts each face crop to grayscale, applies a light `3×3` Gaussian blur, resizes cleanly, and normalizes intensities identically across training and inference.
4. **CNN Classification & Calibration**: Batched inference generates softmax probabilities. Because raw softmax scores can be overconfident, `model_evaluation.py` fits post-hoc temperature scaling ($T$) via negative log-likelihood minimization on held-out validation predictions. Scores below the confidence threshold or top-2 margin threshold are reported as `Uncertain`.
5. **Temporal Stabilization**: `PredictionSmoother` tracks multiple faces across frames via bounding-box IoU and applies Exponential Moving Average (EMA) or rolling-window averaging per tracked ID.

### Pretrained Weight Sources & Licenses
- **ONNX Model Zoo FER+ (`emotion-ferplus-8.onnx`)**: [onnx/models](https://github.com/onnx/models) — Apache-2.0 License.
- **OpenCV ResNet-10 SSD Face Detector (`deploy.prototxt`, `res10_300x300_ssd_iter_140000.caffemodel`)**: [opencv/opencv](https://github.com/opencv/opencv) & [opencv/opencv_3rdparty](https://github.com/opencv/opencv_3rdparty) — Apache-2.0 License.

---

## 9. Known Limitations & Responsible AI

- **Not Mind Reading**: Facial expression classification detects surface muscular patterns associated with prototypical expressions; it does not measure true internal feelings.
- **Cultural & Individual Variation**: People express emotions differently across cultures, contexts, and individuals.
- **Environmental Sensitivity**: Extreme occlusions (masks, sunglasses), severe motion blur, heavy backlighting, or profile angles beyond ~45° degrade accuracy.
- **FER2013 Class Imbalance**: Standard FER2013 contains significantly fewer `Disgust` samples; `train.py` mitigates this with balanced `class_weight` computation, though per-class F1 should always be inspected in **Model Performance**.
- **Prohibited Uses**: Do not use this system for hiring, grading, medical/psychiatric diagnosis, law enforcement, or automated surveillance.

---

## 10. Troubleshooting

| Issue | Likely Cause | Fix |
|---|---|---|
| `Unable to access camera index 0` | Webcam disconnected, used by Zoom/Teams, or OS privacy setting blocked | Close other camera apps, enable Windows Camera Privacy access, or probe another index in **Settings**. |
| `No model available` | Missing model files in `models/` | Click **Download ONNX FER+ Model** in **Home Dashboard** / **Settings**, or train with `python train.py`. |
| Low FPS on CPU | High resolution or small frame stride | In **Settings**, set **Detection Downscale Factor** to `0.65`–`0.75` and **Process Every N Frames** to `2`. |
| Frequent `Uncertain` labels | Low lighting or strict threshold | Improve front lighting or lower **Minimum Confidence Threshold** slightly (e.g., `0.40`) in **Settings**. |
| `No FER2013 dataset found` | Dataset not downloaded into `dataset/` | Follow `dataset/README.md` and run `python dataset/setup_dataset.py --validate`. |
