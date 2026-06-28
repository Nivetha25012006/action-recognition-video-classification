# 🎬 ActionLens AI — Human Action Recognition using Deep Learning

A deep learning-based Human Action Recognition system that automatically classifies human actions from short video clips using **Transfer Learning (ResNet18)** and **LSTM**. The project includes an end-to-end pipeline for video preprocessing, feature extraction, model training, prediction, and an interactive **Streamlit** web application.

---

# 📌 Problem Statement

Human action recognition from videos is an important computer vision task used in surveillance, healthcare, sports analytics, robotics, and intelligent video analysis.

The objective of this project is to automatically recognize human activities from video clips without manual intervention by combining spatial feature extraction with temporal sequence learning.

---

# ✨ Key Features

- Human Action Recognition from Videos
- Transfer Learning using ResNet18
- Temporal Sequence Learning using LSTM
- Automatic Video Frame Extraction
- Feature Caching for Faster Training
- Interactive Streamlit Web Application
- Command Line Video Prediction
- Real-time Probability Visualization
- Top-3 Prediction Results
- Evaluation using Accuracy, Precision, Recall and F1-score

---

# 🛠 Technologies Used

- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Pillow (PIL)
- Streamlit
- TensorBoard
- Matplotlib
- Scikit-learn

---

# 🏗 System Architecture

```
                Input Video
                     │
                     ▼
      OpenCV Frame Extraction (16 Frames)
                     │
                     ▼
      Image Preprocessing & Normalization
                     │
                     ▼
      ResNet18 Feature Extraction
                     │
                     ▼
      LSTM Sequence Learning
                     │
                     ▼
       Fully Connected Layer
                     │
                     ▼
          Softmax Classification
                     │
                     ▼
      Predicted Human Action
```

---

# 📈 Project Workflow

```
Dataset
   ↓
Video Preprocessing
   ↓
Frame Extraction (16 Frames)
   ↓
Image Preprocessing
   ↓
ResNet18 Feature Extraction
   ↓
LSTM Temporal Learning
   ↓
Softmax Classification
   ↓
Predicted Human Action
```

---

# 🧠 Model Architecture

| Component | Purpose |
|------------|---------|
| ResNet18 | Extracts high-level spatial features from each frame |
| Transfer Learning | Uses ImageNet pretrained weights for better accuracy |
| Feature Caching | Saves extracted features to reduce training time |
| LSTM | Learns temporal relationships between frames |
| Fully Connected Layer | Maps learned features to action classes |
| Softmax | Produces probability scores for each action |

---

# 📦 Dataset

Dataset Used:

**UCF50 Human Action Recognition Dataset**

Selected Classes:

- 🚶 WalkingWithDog
- 🎸 PlayingGuitar
- ⛳ GolfSwing
- 🚴 Biking
- 💪 PushUps

### Dataset Split

| Split | Groups |
|--------|---------|
| Training | g01 – g17 |
| Validation | g18 – g21 |
| Testing | g22 – g25 |

Group-aware splitting prevents data leakage and improves model generalization.

---

# 📁 Project Structure

```
action-recognition-video-classification/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── raw/
│   ├── processed/
│   └── features/
│
├── logs/
│
├── models/
│   └── best_model.pth
│
├── outputs/
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── extract_features.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙ Installation

Clone the repository

```bash
git clone https://github.com/Nivetha25012006/action-recognition-video-classification.git
```

Go into the project

```bash
cd action-recognition-video-classification
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🗄 Dataset Setup

Download the **UCF50 Dataset**.

Place the downloaded ZIP file in the desired location and update the dataset path inside:

```
src/preprocessing.py
```

Run preprocessing

```bash
python src/preprocessing.py
```

Extract ResNet18 Features

```bash
python src/extract_features.py
```

---

# 🚀 Train the Model

```bash
python src/train.py
```

Training generates

- best_model.pth
- Learning Curves
- Confusion Matrix
- TensorBoard Logs

Launch TensorBoard

```bash
tensorboard --logdir logs
```

---

# 🔮 Prediction

Run prediction using

```bash
python src/predict.py --video path/to/video.avi
```

Example Output

```
Predicted Action : GolfSwing

Confidence : 96.42%

Top Predictions

1. GolfSwing
2. WalkingWithDog
3. PlayingGuitar
```

---

# 🌐 Streamlit Application

Launch the application

```bash
streamlit run app/app.py
```

### Features

- Upload AVI, MP4 or MOV videos
- Automatic frame extraction
- Human action prediction
- Confidence score
- Top-3 Predictions
- Probability distribution chart
- Extracted frame visualization
- Professional interactive dashboard

---

# 📊 Model Performance

| Metric | Score |
|---------|--------|
| Training Accuracy | 99.1% |
| Validation Accuracy | 95.0% |
| Test Accuracy | **94.5%** |

---

### Class-wise Performance

| Class | Precision | Recall | F1 Score |
|---------|-----------|---------|-----------|
| WalkingWithDog | 0.78 | 1.00 | 0.88 |
| PlayingGuitar | 1.00 | 1.00 | 1.00 |
| GolfSwing | 1.00 | 0.93 | 0.96 |
| Biking | 1.00 | 0.81 | 0.89 |
| PushUps | 0.95 | 1.00 | 0.98 |

---

# ⚡ Optimization Techniques

- Transfer Learning with ResNet18
- Frozen CNN Backbone
- Feature Caching
- Batch Normalization
- Dropout Regularization
- Data Augmentation
- Learning Rate Scheduler
- Early Stopping
- Group-aware Dataset Splitting

---

# 📷 Application Features

The web application provides

- Upload Video
- Action Prediction
- Prediction Confidence
- Top-3 Predictions
- Probability Distribution
- Extracted Frames
- Model Information
- Training Statistics
- End-to-End Prediction Pipeline

---

# 🔮 Future Improvements

- Support all 50 UCF50 classes
- Real-time webcam prediction
- Vision Transformer (ViT) based architecture
- Multi-person action recognition
- Cloud deployment using Streamlit Cloud
- Mobile application support

---

# 🏆 Project Highlights

- ✅ End-to-End Human Action Recognition Pipeline
- ✅ ResNet18 + LSTM Hybrid Architecture
- ✅ Transfer Learning
- ✅ Feature Caching
- ✅ Interactive Streamlit Dashboard
- ✅ 94.5% Test Accuracy
- ✅ Fast Video Inference
- ✅ CPU Compatible
- ✅ Professional UI

---

# 📄 License

This project is licensed under the MIT License.

---

# 🙏 Acknowledgements

- UCF50 Dataset
- PyTorch
- OpenCV
- Torchvision
- Streamlit
- Claysys AI Hackathon

---

## 👩‍💻 Author

**Nivetha Aravindhan**

B.Tech Artificial Intelligence and Machine Learning

Sri Shakthi Institute of Engineering and Technology

GitHub:
https://github.com/Nivetha25012006
