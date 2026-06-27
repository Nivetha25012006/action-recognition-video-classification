# 🎬 VeloVision — Human Action Recognition in Videos

A complete, production-ready Human Action Recognition system built with **PyTorch**, **OpenCV**, and **Streamlit**. Achieved **94.5% test accuracy** on 5 UCF50 action classes using Transfer Learning (ResNet18 + LSTM).

---

## 📌 Problem Statement

Automatically classify human actions in video clips without manual labeling. Given a raw video file, the system extracts temporal frame sequences, encodes them with a pre-trained CNN, processes them through an LSTM for motion understanding, and outputs a predicted action with confidence scores.

---

## 🏗️ Architecture

```
[Raw Video]
    │
    ▼  OpenCV — 16 equidistant frames sampled
[Frame Sequence]
    │
    ▼  Pretrained ResNet18 (ImageNet) — frozen spatial encoder
[512-dim Feature Vectors × 16]
    │
    ▼  LSTM — temporal sequence modelling
[Final Hidden State (256-dim)]
    │
    ▼  BatchNorm → Dropout(0.5) → FC(5) → Softmax
[Action Class + Confidence]
```

### Why this architecture?

| Component | Reason |
|---|---|
| **ResNet18** | Lightweight, efficient, ImageNet-pretrained — captures rich visual features with no training needed |
| **LSTM** | Understands temporal order — how motion evolves across frames |
| **Frozen ResNet** | Eliminates 95% of training parameters — trains in minutes on CPU |
| **Feature Caching** | Extracts ResNet features once — enables sub-second training epochs |

---

## 📦 Dataset

**UCF50** — Realistic action recognition dataset from YouTube videos.

**5 selected classes:**

| Class | Videos | Why Selected |
|---|---|---|
| WalkingWithDog | 123 | Multi-entity, cyclical motion |
| PlayingGuitar | 160 | Localized fast hand motion |
| GolfSwing | 142 | Rapid rotational motion |
| Biking | 145 | High translational movement |
| PushUps | 106 | Cyclic vertical body movement |

**Group-aware split (no data leakage):**
- Train: 446 videos (groups g01–g17)
- Validation: 120 videos (groups g18–g21)
- Test: 110 videos (groups g22–g25)

---

## 📁 Folder Structure

```
action-recognition-video-classification/
├── dataset/
│   ├── raw/              # Extracted raw .avi videos (5 classes)
│   ├── processed/        # Extracted JPEG frame sequences
│   │   ├── train/
│   │   ├── validation/
│   │   └── test/
│   └── features/         # Cached ResNet18 feature tensors (.pt)
├── src/
│   ├── config.py         # All hyperparameters and paths
│   ├── preprocessing.py  # Frame extraction and dataset splitting
│   ├── extract_features.py  # One-time ResNet18 feature caching
│   ├── dataset.py        # PyTorch Dataset (frames or cached features)
│   ├── model.py          # ResNet18 + LSTM model definition
│   ├── train.py          # Training loop with early stopping & TensorBoard
│   ├── predict.py        # CLI video inference script
│   └── utils.py          # Metrics, plots, reports
├── models/
│   └── best_model.pth    # Best checkpoint (saved automatically)
├── outputs/              # Evaluation plots and reports
├── logs/                 # TensorBoard event files
├── app/
│   └── app.py            # Streamlit web application
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/action-recognition-video-classification.git
cd action-recognition-video-classification

# Install all dependencies
pip install -r requirements.txt
```

---

## 🗄️ Dataset Setup

1. Download **UCF50** from [Kaggle](https://www.kaggle.com/datasets/pevogam/ucf50).
2. Place the ZIP file at `C:/Users/<you>/Downloads/archive (2).zip` (or update the path in `preprocessing.py`).
3. Extract and preprocess:

```bash
# Extract raw videos and split into train/val/test
python src/preprocessing.py

# Cache ResNet18 features (run once — huge speed boost)
python src/extract_features.py
```

---

## 🚀 Training

```bash
python src/train.py
```

Outputs:
- `models/best_model.pth` — best checkpoint
- `outputs/learning_curves.png` — loss/accuracy curves
- `logs/` — TensorBoard files

Monitor training live:
```bash
tensorboard --logdir logs/
```

---

## 📊 Evaluation Results

| Metric | Score |
|---|---|
| **Test Accuracy** | **94.55%** |
| Weighted Precision | 95.58% |
| Weighted Recall | 94.55% |
| Weighted F1 Score | 94.61% |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| WalkingWithDog | 0.78 | 1.00 | 0.88 |
| PlayingGuitar | 1.00 | 1.00 | 1.00 |
| GolfSwing | 1.00 | 0.93 | 0.96 |
| Biking | 1.00 | 0.81 | 0.89 |
| PushUps | 0.95 | 1.00 | 0.98 |

---

## 🔮 Prediction

Single video from CLI:
```bash
python src/predict.py --video path/to/video.avi
```

Output:
```
====================================
    ACTION RECOGNITION RESULTS
====================================
Predicted Action: GolfSwing
Confidence:       96.42%
NN Inference:     312.4 ms
Top predictions:
  1. GolfSwing:        96.42%
  2. WalkingWithDog:    2.11%
  3. PlayingGuitar:     0.98%
====================================
```

---

## 🌐 Streamlit App

```bash
streamlit run app/app.py
```

Features:
- Upload any video file (`.avi`, `.mp4`, `.mov`)
- Real-time inference with confidence scores
- Animated probability bars for all classes
- 16-frame visual sequence grid
- Built-in evaluation plots viewer

---

## 🔧 Accuracy Optimization Techniques

| Technique | Effect |
|---|---|
| Transfer Learning (ResNet18) | Strong spatial features from day 1 |
| Feature Caching | 100× faster training — seconds per epoch |
| LSTM Temporal Modelling | Captures motion direction and speed |
| Data Augmentation | Flip, rotate, brightness jitter |
| LR Scheduler | Reduces LR on plateau to fine-tune |
| Early Stopping | Prevents overfitting (patience=3) |
| Dropout (0.5) + BatchNorm | Regularization + training stability |
| Group-aware Split | Eliminates data leakage |

---

## 🐙 Git Workflow

```bash
git init
git add .gitignore README.md requirements.txt
git commit -m "chore: initial project structure and documentation"

git add src/config.py src/preprocessing.py
git commit -m "feat: dataset extraction and group-aware splitting"

git add src/extract_features.py dataset.py
git commit -m "feat: ResNet18 feature caching pipeline and dataset loader"

git add src/model.py
git commit -m "feat: ResNet18 + LSTM action recognition model"

git add src/train.py src/utils.py
git commit -m "feat: training pipeline with early stopping and TensorBoard"

git add src/predict.py
git commit -m "feat: CLI inference with top-3 predictions"

git add app/app.py
git commit -m "feat: Streamlit web app with glassmorphic UI"

git add outputs/
git commit -m "results: 94.55% test accuracy — confusion matrix and ROC curves"
```

---

## 🔭 Future Scope

- Fine-tune ResNet18 (unfreeze last 2 residual blocks) for higher accuracy
- Replace LSTM with Transformer temporal attention
- Expand to all 50 UCF50 classes
- Deploy to Streamlit Cloud or Hugging Face Spaces
- Add real-time webcam inference

---

## 📄 License

MIT License — free for personal and commercial use.

## 🙏 Acknowledgements

- UCF50 Dataset — University of Central Florida
- PyTorch Team — torchvision pretrained models
- Streamlit — rapid ML web app framework
- Claysys AI Hackathon — project motivation
