# Dataset Setup Guide (FER2013)

This project supports **both** standard FER2013 formats inside the `dataset/` directory:

## Option A: Directory-Based Dataset (Recommended)
Place extracted class folders under `train/` and `test/` (or `validation/`):

```text
dataset/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── neutral/
    ├── sad/
    └── surprise/
```

Folder names are matched case-insensitively (`surprise`/`surprised`, `happy`/`happiness`, `angry`/`anger`, `sad`/`sadness`).

## Option B: Classic `fer2013.csv` Format
Place `fer2013.csv` directly in `dataset/fer2013.csv` with columns:
- `emotion` (0=Angry, 1=Disgust, 2=Fear, 3=Happy, 4=Sad, 5=Surprised, 6=Neutral)
- `pixels` (2304 space-separated grayscale intensities for 48x48 images)
- `Usage` (`Training`, `PublicTest`, `PrivateTest`)

## Validate Your Dataset
Run:
```bash
python dataset/setup_dataset.py --validate
```

## Train the CNN Model
```bash
python train.py --epochs 50 --batch-size 64
```
