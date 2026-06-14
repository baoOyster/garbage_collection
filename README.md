# CNN Garbage Classification

A multi-model image classification pipeline that classifies garbage images into 12 categories using a custom CNN, MobileNetV3Large, and ResNet50.

## Project Structure

```
week3_4_garbage_classification/
├── config.py                         ← shared constants & paths
├── data_pipeline.py                  ← dataset download, EDA, splitting, tf.data pipeline
├── train_custom_cnn.py               ← train & evaluate Custom CNN
├── train_mobilenet_v3.py             ← train & evaluate MobileNetV3Large
├── train_efficientnet_v2.py          ← train & evaluate EfficientNetV2Large
├── train_resnet50.py                 ← train & evaluate ResNet50
├── utils/
│   ├── __init__.py                   ← re-exports all utilities
│   ├── callbacks.py                  ← get_callbacks()
│   ├── plotting.py                   ← plot_training_history()
│   └── evaluation.py                 ← evaluate_and_save()
├── requirements.txt
├── .gitignore
├── data/                             ← cached train/val/test splits (auto-created)
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── checkpoints/                      ← created automatically on first run
│   ├── custom_cnn/
│   │   ├── best_model.keras
│   │   └── latest_model.keras
│   ├── mobilenet_v3/
│   │   ├── best_model.keras
│   │   └── latest_model.keras
│   ├── efficientnet_v2/
│   │   ├── best_model.keras
│   │   └── latest_model.keras
│   └── resnet50/
│       ├── best_model.keras
│       └── latest_model.keras
├── logs/                             ← created automatically on first run
│   ├── custom_cnn_training_log.csv
│   ├── mobilenet_v3_training_log.csv
│   ├── efficientnet_v2_training_log.csv
│   └── resnet50_training_log.csv   
└── results/                          ← created automatically on first run
    ├── custom_cnn/
    │   ├── training_history.png
    │   ├── confusion_matrix.png
    │   └── classification_report.txt
    ├── mobilenet_v3/
    │   ├── training_history.png
    │   ├── confusion_matrix.png
    │   └── classification_report.txt
    ├── efficientnet_v3/
    │   ├── training_history.png
    │   ├── confusion_matrix.png
    │   └── classification_report.txt
    └── resnet50/
        ├── training_history.png
        ├── confusion_matrix.png
        └── classification_report.txt
```

## Setup

### 1. Create and activate a virtual environment (recommended)

```bash
python -m venv venv

# Windows (Git Bash / PowerShell)
source venv/Scripts/activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run

Train any model independently:

```bash
# Custom CNN
python train_custom_cnn.py

# MobileNetV3Large (transfer learning)
python train_mobilenet_v3.py

# EfficientNetV2Large (transfer learning)
python train_efficientnet_v2.py

# ResNet50 (transfer learning)
python train_resnet50.py
```

Run data exploration only (no training):

```bash
python data_pipeline.py
```

The dataset is automatically downloaded via [kagglehub](https://github.com/Kaggle/kagglehub) on the first run.

> **Note:** The first training script you run will create and cache the train/val/test split as CSVs in `data/`. All subsequent scripts reuse that same split, ensuring a **fair comparison** across models. To force a fresh split, delete the `data/` directory.

---

## Pipeline Overview

| Step | Description |
|------|-------------|
| 1.1 | Download & explore the dataset (class counts, resolution ranges) |
| 1.2 | Check data quality (corrupted / duplicate images) |
| 1.3 | Visualise sample images per class |
| 1.4 | 64/16/20 stratified train / val / test split |
| 1.5 | Build `tf.data` pipelines with augmentation (flip, brightness, contrast) |
| 2   | Build model (Custom CNN / MobileNetV3Large / EfficientNetV2Large / ResNet50) |
| 3   | Train with early stopping, model checkpointing, and CSV logging |
| 4   | Evaluate: accuracy, confusion matrix, classification report |

## Model Architectures

### Custom CNN

```
Input(224×224×3)
→ Conv2D(32) → BN → ReLU → Conv2D(32) → BN → ReLU
→ Conv2D(24, 1×1) → MaxPool
→ Residual Block (5×5, 40 filters)
→ Residual Block (3×3, 80 filters)
→ Conv2D(112) → BN → ReLU → Conv2D(112) → BN → ReLU → MaxPool
→ GlobalMaxPool → Dense(512) → Dropout(0.5)
→ Dense(128) → Dropout(0.4) → Dense(12, softmax)
```

### MobileNetV3Large (Transfer Learning)

```
Input(224×224×3) → MobileNetV3Large (frozen, ImageNet weights)
→ GlobalMaxPool → Dense(256, ReLU) → Dropout(0.5) → Dense(12, softmax)
```

### EfficientNetV2Large (Transfer Learning)

```
Input(224×224×3) → EfficientNetV2Large (frozen, ImageNet weights)
→ GlobalMaxPool → Dense(256, ReLU) → Dropout(0.5) → Dense(12, softmax)
```

### ResNet50 (Transfer Learning)

```
Input(224×224×3) → ResNet50 (frozen, ImageNet weights)
→ GlobalAvgPool → Dense(256, ReLU) → Dropout(0.5) → Dense(12, softmax)
```

**Shared training settings:**
- **Loss:** Sparse categorical cross-entropy
- **Optimizer:** AdamW (lr=0.001, weight_decay=0.001)
- **Early stopping:** patience = 10 epochs (monitors `val_loss`)
- **Batch size:** 128 | **Max epochs:** 100

## Dataset

[Garbage Classification — Mostafa Abla (Kaggle)](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

12 classes: battery, biological, brown-glass, cardboard, clothes, green-glass, metal, paper, plastic, shoes, trash, white-glass.

The dataset is downloaded automatically via `kagglehub` — no manual download needed.
