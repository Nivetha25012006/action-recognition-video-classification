import os
import re
import sys
import tempfile
import time

import cv2
import numpy as np
import streamlit as st
import torch
from PIL import Image

# Ensure src/ is importable
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import config
from model import ActionRecognitionModel
from dataset import SequenceTransforms

# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

CLASS_DISPLAY = {
    "WalkingWithDog": "Walking With Dog",
    "PlayingGuitar":  "Playing Guitar",
    "GolfSwing":      "Golf Swing",
    "Biking":         "Biking",
    "PushUps":        "Push Ups",
}

def display_name(cls: str) -> str:
    return CLASS_DISPLAY.get(cls, cls)


def parse_training_log(log_path: str):
    """Extract best training and validation accuracies from training.log."""
    if not os.path.exists(log_path):
        return None, None
    best_train, best_val = None, None
    pattern = re.compile(r"Train Acc:\s*([\d.]+).*?Val Acc:\s*([\d.]+)", re.IGNORECASE)
    try:
        with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    t = float(m.group(1))
                    v = float(m.group(2))
                    if best_train is None or t > best_train:
                        best_train = t
                    if best_val is None or v > best_val:
                        best_val = v
    except Exception:
        return None, None
    return (
        round(best_train * 100, 1) if best_train is not None else None,
        round(best_val * 100, 1)   if best_val   is not None else None,
    )


def parse_test_accuracy(report_path: str):
    """Parse global accuracy from classification_report.txt."""
    if not os.path.exists(report_path):
        return None
    pattern = re.compile(r"Global Accuracy:\s*([\d.]+)", re.IGNORECASE)
    try:
        with open(report_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = pattern.search(line)
                if m:
                    return round(float(m.group(1)) * 100, 1)
    except Exception:
        pass
    return None


# ─────────────────────────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ActionLens AI — Human Action Recognition",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────
# CSS — Light Theme, High Contrast, Accessible
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Outfit:wght@600;700;800&display=swap');

/* Base */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    font-size: 16px;
    font-weight: 500;
    color: #1F2937;
}
h1, h2, h3, h4 { font-family: 'Outfit', sans-serif; color: #1F2937; }

/* App background */
.stApp { background-color: #F8F9FB !important; }
section[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1.5px solid #E5E7EB;
}

/* ── Title ── */
.al-title {
    background: linear-gradient(135deg, #5B4EE8 0%, #7C3AED 55%, #C026D3 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 48px !important;
    font-weight: 800;
    line-height: 1.1;
    margin-bottom: 6px;
}
.al-subtitle {
    font-size: 22px;
    color: #5B4EE8;
    font-weight: 700;
    margin-bottom: 6px;
}
.al-desc {
    font-size: 16px;
    color: #4B5563;
    font-weight: 500;
    margin-bottom: 28px;
}

/* ── Cards ── */
.glass-card {
    background: #FFFFFF;
    border-radius: 16px;
    border: 1.5px solid #E5E7EB;
    padding: 24px 28px;
    margin-bottom: 20px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06), 0 1px 3px rgba(0,0,0,0.04);
    transition: box-shadow 0.25s ease;
}
.glass-card:hover {
    box-shadow: 0 6px 20px rgba(91,78,232,0.12), 0 2px 6px rgba(0,0,0,0.06);
}

/* ── Section titles ── */
.section-title {
    color: #5B4EE8;
    font-family: 'Outfit', sans-serif;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 0.3px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Project Overview ── */
.ov-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(210px, 1fr));
    gap: 12px;
}
.ov-item {
    background: #F8F9FB;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    padding: 12px 16px;
}
.ov-key {
    font-size: 12px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 5px;
}
.ov-val {
    font-size: 15px;
    font-weight: 700;
    color: #1F2937;
}
.ov-badge {
    display: inline-block;
    background: #EEF2FF;
    color: #4338CA;
    border: 1px solid #C7D2FE;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 13px;
    font-weight: 700;
}
.ov-badge-green {
    display: inline-block;
    background: #ECFDF5;
    color: #065F46;
    border: 1px solid #6EE7B7;
    border-radius: 6px;
    padding: 2px 10px;
    font-size: 13px;
    font-weight: 700;
}

/* ── Metric cards ── */
.metrics-row { display: flex; gap: 14px; margin-bottom: 20px; flex-wrap: wrap; }
.metric-box {
    flex: 1; min-width: 120px;
    background: #FFFFFF;
    border: 1.5px solid #E5E7EB;
    border-radius: 14px;
    padding: 18px 14px;
    text-align: center;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}
.metric-box:hover {
    transform: translateY(-4px);
    box-shadow: 0 6px 20px rgba(91,78,232,0.13);
    border-color: #A5B4FC;
}
.metric-icon { font-size: 1.6rem; margin-bottom: 8px; }
.metric-val {
    font-family: 'Outfit', sans-serif;
    font-size: 1.75rem;
    font-weight: 800;
    color: #4338CA;
}
.metric-lbl {
    font-size: 12px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

/* ── Prediction badge ── */
.pred-label {
    font-size: 13px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
.badge-pred {
    display: inline-flex; align-items: center; gap: 10px;
    background: linear-gradient(135deg, #5B4EE8, #7C3AED);
    color: #FFFFFF;
    font-family: 'Outfit', sans-serif;
    font-size: 1.35rem;
    font-weight: 800;
    padding: 12px 28px;
    border-radius: 999px;
    margin-bottom: 22px;
    box-shadow: 0 4px 16px rgba(91,78,232,0.30);
}

/* ── Probability bars ── */
.bar-wrap { margin-bottom: 14px; }
.bar-header {
    display: flex; justify-content: space-between;
    align-items: center; margin-bottom: 6px;
}
.bar-cls  { font-size: 15px; font-weight: 600; color: #1F2937; }
.bar-pct  { font-size: 15px; font-weight: 700; color: #4338CA; }
.bar-bg   { background: #E5E7EB; border-radius: 999px; height: 11px; overflow: hidden; }
.bar-fill-top {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #5B4EE8, #7C3AED, #C026D3);
    box-shadow: 0 0 8px rgba(91,78,232,0.30);
}
.bar-fill-rest {
    height: 100%; border-radius: 999px;
    background: #D1D5DB;
}

/* ── Upload hints ── */
.fmt-pills { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
.fmt-pill {
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #4338CA;
    font-size: 13px;
    font-weight: 700;
    border-radius: 6px;
    padding: 4px 14px;
}
.info-row {
    display: flex; gap: 20px;
    font-size: 14px;
    color: #4B5563;
    font-weight: 600;
    margin-bottom: 14px;
    flex-wrap: wrap;
}

/* ── Primary button ── */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #5B4EE8 0%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 12px !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    padding: 14px 0 !important;
    letter-spacing: 0.4px !important;
    box-shadow: 0 4px 14px rgba(91,78,232,0.30) !important;
    transition: box-shadow 0.2s ease, transform 0.2s ease !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    box-shadow: 0 8px 28px rgba(91,78,232,0.45) !important;
    transform: translateY(-2px) !important;
}

/* ── Summary grid ── */
.summary-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.summary-item {
    background: #F8F9FB;
    border: 1px solid #E5E7EB;
    border-radius: 10px;
    padding: 14px 16px;
}
.s-key {
    font-size: 12px;
    font-weight: 700;
    color: #6B7280;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 5px;
}
.s-val {
    font-size: 15px;
    font-weight: 700;
    color: #1F2937;
}

/* ── Pipeline ── */
.pipeline-wrap {
    display: flex; flex-wrap: wrap;
    align-items: center; gap: 8px;
    justify-content: center; padding: 8px 0;
}
.pip-step {
    background: #FFFFFF;
    border: 1.5px solid #C7D2FE;
    border-radius: 12px;
    padding: 14px 18px;
    text-align: center;
    font-size: 14px;
    font-weight: 700;
    color: #1F2937;
    box-shadow: 0 1px 4px rgba(0,0,0,0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    min-width: 140px;
}
.pip-step:hover {
    transform: translateY(-3px);
    box-shadow: 0 6px 18px rgba(91,78,232,0.15);
    border-color: #818CF8;
}
.pip-step .pip-icon { font-size: 1.7rem; margin-bottom: 6px; }
.pip-step-final {
    background: linear-gradient(135deg, #EEF2FF, #F5F3FF);
    border: 2px solid #818CF8;
    color: #3730A3;
}
.pip-arrow { color: #5B4EE8; font-size: 1.4rem; font-weight: 800; }

/* ── Frame label ── */
.frame-label {
    text-align: center;
    font-size: 12px;
    font-weight: 600;
    color: #6B7280;
    margin-top: 3px;
}

/* ── Footer ── */
.al-footer {
    text-align: center;
    padding: 20px 0 12px;
    font-size: 15px;
    font-weight: 600;
    color: #4B5563;
}
.footer-pills { display: flex; gap: 12px; justify-content: center; flex-wrap: wrap; margin-top: 10px; }
.footer-pill {
    background: #F3F4F6;
    border: 1px solid #D1D5DB;
    border-radius: 20px;
    padding: 6px 16px;
    font-size: 14px;
    font-weight: 600;
    color: #374151;
}

/* ── Sidebar cards ── */
.sb-card {
    background: #FFFFFF;
    border: 1.5px solid #E5E7EB;
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 14px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04);
}
.sb-title {
    font-family: 'Outfit', sans-serif;
    font-size: 13px;
    font-weight: 700;
    color: #5B4EE8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 10px;
    padding-bottom: 8px;
    border-bottom: 1px solid #E5E7EB;
}
.sb-row {
    display: flex; justify-content: space-between; align-items: center;
    font-size: 14px; padding: 6px 0;
    border-bottom: 1px solid #F3F4F6;
}
.sb-row:last-child { border-bottom: none; }
.sb-key { color: #4B5563; font-weight: 500; }
.sb-val { color: #1F2937; font-weight: 700; }
.sb-acc { color: #059669; font-weight: 700; }

/* ── Status badges ── */
.status-ok {
    display: flex; align-items: center; gap: 8px;
    background: #ECFDF5;
    border: 1px solid #6EE7B7;
    border-radius: 8px; padding: 9px 14px;
    font-size: 14px; color: #065F46; font-weight: 700;
    margin-top: 10px;
}
.status-err {
    display: flex; align-items: center; gap: 8px;
    background: #FEF2F2;
    border: 1px solid #FCA5A5;
    border-radius: 8px; padding: 9px 14px;
    font-size: 14px; color: #991B1B; font-weight: 700;
    margin-top: 10px;
}

/* ── Action class pills ── */
.cls-pill {
    display: inline-block;
    background: #EEF2FF;
    border: 1px solid #C7D2FE;
    color: #3730A3;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 13px;
    font-weight: 700;
    margin: 3px 2px;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# Cached Model Loader  (backend unchanged)
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model(model_path: str):
    """Load model once and cache it across sessions."""
    if not os.path.exists(model_path):
        return None
    model = ActionRecognitionModel(num_classes=config.NUM_CLASSES)
    model.load_state_dict(
        torch.load(model_path, map_location=torch.device("cpu"), weights_only=True)
    )
    model.eval()
    return model

best_model_path = os.path.join(config.MODELS_DIR, "best_model.pth")
model = load_model(best_model_path)

# ─────────────────────────────────────────────────────────────────
# Inference helper  (backend unchanged)
# ─────────────────────────────────────────────────────────────────
_transform = SequenceTransforms(is_train=False)

def run_inference(video_path: str):
    """Extract frames → ResNet features → LSTM prediction."""
    import torchvision.models as tv_models
    import torch.nn as nn

    # Frame extraction
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError("Cannot read video — 0 frames detected.")
    indices = set(np.linspace(0, total - 1, config.SEQUENCE_LENGTH, dtype=int))

    frames_raw, display_frames = [], []
    idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if idx in indices:
            resized = cv2.resize(frame, config.FRAME_SIZE)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            frames_raw.append(pil_img)
            display_frames.append(cv2.resize(rgb, (160, 90)))
        idx += 1
    cap.release()

    while len(frames_raw) < config.SEQUENCE_LENGTH:
        frames_raw.append(frames_raw[-1])
        display_frames.append(display_frames[-1])

    preprocess_ms = (time.perf_counter() - t0) * 1000

    # Build feature tensor via ResNet18
    t1 = time.perf_counter()
    frame_tensor = _transform(frames_raw)           # (seq, 3, 224, 224)

    @st.cache_resource
    def get_encoder():
        enc = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
        enc.fc = nn.Identity()
        enc.eval()
        return enc

    encoder = get_encoder()
    with torch.no_grad():
        feats = encoder(frame_tensor)               # (seq, 512)

    features_seq = feats.unsqueeze(0)               # (1, seq, 512)
    with torch.no_grad():
        probs = model.predict_probability(features_seq)[0].detach().cpu().numpy()
    inference_ms = (time.perf_counter() - t1) * 1000

    pred_idx = int(np.argmax(probs))
    top_n = sorted(enumerate(probs), key=lambda x: -x[1])

    return {
        "predicted_class":         config.CLASSES[pred_idx],
        "predicted_class_display": display_name(config.CLASSES[pred_idx]),
        "confidence":              float(probs[pred_idx]),
        "all_probs": [
            {"class": config.CLASSES[i], "class_display": display_name(config.CLASSES[i]),
             "confidence": float(p)}
            for i, p in top_n
        ],
        "top3": [
            {"class": config.CLASSES[i], "class_display": display_name(config.CLASSES[i]),
             "confidence": float(p)}
            for i, p in top_n[:3]
        ],
        "preprocess_ms":   preprocess_ms,
        "inference_ms":    inference_ms,
        "display_frames":  display_frames,
    }

# ─────────────────────────────────────────────────────────────────
# Read training / test metrics
# ─────────────────────────────────────────────────────────────────
_log_path    = os.path.join(config.OUTPUTS_DIR, "training.log")
_report_path = os.path.join(config.OUTPUTS_DIR, "classification_report.txt")
_train_acc, _val_acc = parse_training_log(_log_path)
_test_acc            = parse_test_accuracy(_report_path)

# ─────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 ActionLens AI")
    st.markdown("---")

    # ── Model Information card
    model_size_str = "N/A"
    if os.path.exists(best_model_path):
        model_size_str = f"{os.path.getsize(best_model_path)/(1024*1024):.1f} MB"

    status_html = (
        "<div class='status-ok'>&#10003; Model Loaded Successfully</div>"
        if model else
        "<div class='status-err'>&#10007; No trained model found</div>"
    )

    st.markdown(f"""
    <div class="sb-card">
        <div class="sb-title">&#129504; Model Information</div>
        <div class="sb-row">
            <span class="sb-key">Architecture</span>
            <span class="sb-val">ResNet18 + LSTM</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Device</span>
            <span class="sb-val">{config.DEVICE.type.upper()}</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Frames per Video</span>
            <span class="sb-val">{config.SEQUENCE_LENGTH}</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Frame Size</span>
            <span class="sb-val">{config.FRAME_SIZE[0]}&times;{config.FRAME_SIZE[1]}</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Checkpoint Size</span>
            <span class="sb-val">{model_size_str}</span>
        </div>
        {status_html}
    </div>
    """, unsafe_allow_html=True)

    # ── Training Results card
    def _acc_html(val):
        if val is None:
            return "<span style='color:#6B7280;font-style:italic;font-size:13px;font-weight:500;'>Available after training</span>"
        return f"<span class='sb-acc'>{val}%</span>"

    st.markdown(f"""
    <div class="sb-card">
        <div class="sb-title">&#128202; Training Results</div>
        <div class="sb-row">
            <span class="sb-key">Training Accuracy</span>
            {_acc_html(_train_acc)}
        </div>
        <div class="sb-row">
            <span class="sb-key">Validation Accuracy</span>
            {_acc_html(_val_acc)}
        </div>
        <div class="sb-row">
            <span class="sb-key">Test Accuracy</span>
            {_acc_html(_test_acc)}
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Action Classes card
    cls_pills = "".join(
        f"<span class='cls-pill'>{display_name(c)}</span>"
        for c in config.CLASSES
    )
    st.markdown(f"""
    <div class="sb-card">
        <div class="sb-title">&#127916; Action Classes</div>
        <div style="margin-top:6px; line-height:2;">{cls_pills}</div>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar footer tech pills
    st.markdown("""
    <div style="padding:10px 0 4px; text-align:center;">
        <div style="font-size:12px; font-weight:600; color:#6B7280; margin-bottom:8px; text-transform:uppercase; letter-spacing:0.8px;">Built with</div>
        <div class="footer-pills" style="justify-content:flex-start; gap:6px;">
            <span class="footer-pill">PyTorch</span>
            <span class="footer-pill">OpenCV</span>
            <span class="footer-pill">Streamlit</span>
            <span class="footer-pill">ResNet18</span>
            <span class="footer-pill">LSTM</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# Main — Header
# ─────────────────────────────────────────────────────────────────
st.markdown("<h1 class='al-title'>ActionLens AI</h1>", unsafe_allow_html=True)
st.markdown("<p class='al-subtitle'>Human Action Recognition using Deep Learning</p>", unsafe_allow_html=True)
st.markdown(
    "<p class='al-desc'>Upload a video and identify human actions using a ResNet18 + LSTM deep learning model.</p>",
    unsafe_allow_html=True,
)

if model is None:
    st.error("⚠️ Trained model not found at `models/best_model.pth`. Please run `python src/train.py` first.")
    st.stop()

# ─────────────────────────────────────────────────────────────────
# Project Overview card
# ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="glass-card">
    <div class="section-title">&#128203; Project Overview</div>
    <div class="ov-grid">
        <div class="ov-item">
            <div class="ov-key">Project</div>
            <div class="ov-val">Human Action Recognition</div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Dataset</div>
            <div class="ov-val"><span class="ov-badge">UCF50</span></div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Selected Classes</div>
            <div class="ov-val">5</div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Deep Learning Model</div>
            <div class="ov-val"><span class="ov-badge">ResNet18 + LSTM</span></div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Transfer Learning</div>
            <div class="ov-val"><span class="ov-badge-green">Enabled</span></div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Framework</div>
            <div class="ov-val">PyTorch</div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Frontend</div>
            <div class="ov-val">Streamlit</div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Video Processing</div>
            <div class="ov-val">OpenCV</div>
        </div>
        <div class="ov-item">
            <div class="ov-key">Output</div>
            <div class="ov-val">Predicted Human Action</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# Two-column layout
# ─────────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1, 1.2], gap="large")

# ── LEFT: Upload ─────────────────────────────────────────────────
with col_left:
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.markdown("<div class='section-title'>&#128228; Upload Video</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="fmt-pills">
        <span class="fmt-pill">AVI</span>
        <span class="fmt-pill">MP4</span>
        <span class="fmt-pill">MOV</span>
    </div>
    <div class="info-row">
        <span>&#128193; Supported Formats: AVI, MP4, MOV</span>
        <span>&#128230; Maximum Size: 200 MB</span>
    </div>
    """, unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Select a video file",
        type=["avi", "mp4", "mov"],
        label_visibility="collapsed",
    )

    tmp_path = None
    if uploaded is not None:
        suffix = os.path.splitext(uploaded.name)[-1] or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name

        st.markdown("<div class='section-title' style='margin-top:16px;'>&#9654; Preview</div>", unsafe_allow_html=True)
        st.video(uploaded)

        run_btn = st.button("🔍 Analyze Video", use_container_width=True, type="primary")
    else:
        st.info("📂 Upload a video file to begin analysis.")
        run_btn = False

    st.markdown("</div>", unsafe_allow_html=True)

# ── RIGHT: Results ────────────────────────────────────────────────
with col_right:
    if run_btn and tmp_path:
        with st.spinner("Analyzing temporal dynamics…"):
            try:
                result = run_inference(tmp_path)
                os.unlink(tmp_path)

                # ── Prediction badge
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>&#128202; Inference Results</div>", unsafe_allow_html=True)

                st.markdown("<div class='pred-label'>Predicted Action</div>", unsafe_allow_html=True)
                st.markdown(
                    f"<div class='badge-pred'>&#127942; {result['predicted_class_display']}</div>",
                    unsafe_allow_html=True,
                )

                # ── Metric cards
                st.markdown(f"""
                <div class="metrics-row">
                    <div class="metric-box">
                        <div class="metric-icon">&#127919;</div>
                        <div class="metric-val">{result['confidence']*100:.1f}%</div>
                        <div class="metric-lbl">Prediction Confidence</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-icon">&#9889;</div>
                        <div class="metric-val">{result['inference_ms']:.0f} ms</div>
                        <div class="metric-lbl">Inference Time</div>
                    </div>
                    <div class="metric-box">
                        <div class="metric-icon">&#128247;</div>
                        <div class="metric-val">{result['preprocess_ms']:.0f} ms</div>
                        <div class="metric-lbl">Preprocessing Time</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

                # ── Probability Distribution
                st.markdown("<div class='section-title'>&#128200; Probability Distribution</div>", unsafe_allow_html=True)
                top_cls = result["all_probs"][0]["class"]
                for p in result["all_probs"]:
                    pct    = p["confidence"] * 100
                    is_top = (p["class"] == top_cls)
                    fill   = "bar-fill-top" if is_top else "bar-fill-rest"
                    label  = f"&#127942; {p['class_display']}" if is_top else p['class_display']
                    st.markdown(f"""
                    <div class="bar-wrap">
                        <div class="bar-header">
                            <span class="bar-cls">{label}</span>
                            <span class="bar-pct">{pct:.2f}%</span>
                        </div>
                        <div class="bar-bg">
                            <div class="{fill}" style="width:{pct}%"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

                # ── Prediction Summary
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>&#128203; Prediction Summary</div>", unsafe_allow_html=True)
                video_name = uploaded.name if uploaded else "—"
                st.markdown(f"""
                <div class="summary-grid">
                    <div class="summary-item">
                        <div class="s-key">Video</div>
                        <div class="s-val">{video_name}</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Predicted Action</div>
                        <div class="s-val">&#127942; {result['predicted_class_display']}</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Confidence</div>
                        <div class="s-val">{result['confidence']*100:.1f}%</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Frames Used</div>
                        <div class="s-val">{config.SEQUENCE_LENGTH}</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Model</div>
                        <div class="s-val">ResNet18 + LSTM</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Inference Time</div>
                        <div class="s-val">{result['inference_ms']:.0f} ms</div>
                    </div>
                    <div class="summary-item">
                        <div class="s-key">Preprocessing Time</div>
                        <div class="s-val">{result['preprocess_ms']:.0f} ms</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                # ── Extracted Frames
                st.markdown("### 🎞️ Extracted Sequence Frames")
                st.caption("16 Uniformly Sampled Frames Used For Prediction")
                cols = st.columns(8)
                for i, frame in enumerate(result["display_frames"]):
                    with cols[i % 8]:
                        st.image(frame, use_container_width=True, clamp=True)
                        st.markdown(f"<div class='frame-label'>T-{i}</div>", unsafe_allow_html=True)

                # ── Pipeline diagram
                st.markdown("<div class='glass-card' style='margin-top:20px;'>", unsafe_allow_html=True)
                st.markdown("<div class='section-title'>&#128260; Prediction Pipeline</div>", unsafe_allow_html=True)
                st.markdown("""
                <div class="pipeline-wrap">
                    <div class="pip-step"><div class="pip-icon">&#128228;</div>Video Upload</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step"><div class="pip-icon">&#127902;</div>Frame Extraction</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step"><div class="pip-icon">&#128247;</div>Image Preprocessing</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step"><div class="pip-icon">&#129504;</div>ResNet18 Feature Extraction</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step"><div class="pip-icon">&#128257;</div>LSTM Sequence Learning</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step"><div class="pip-icon">&#128202;</div>Softmax Classification</div>
                    <div class="pip-arrow">&#8595;</div>
                    <div class="pip-step pip-step-final"><div class="pip-icon">&#127942;</div>Predicted Action</div>
                </div>
                """, unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            except Exception as e:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)
                st.error(f"Inference error: {e}")

    else:
        # ── How-it-works placeholder
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>&#128161; How It Works</div>", unsafe_allow_html=True)
        st.markdown("""
**ActionLens AI** uses a two-stage deep learning pipeline:

1. **🎞️ OpenCV Frame Sampling** — extracts 16 uniformly spaced frames from your video.
2. **🧠 ResNet18 CNN** — each frame passes through an ImageNet-pretrained CNN, producing a 512-dimensional spatial feature vector.
3. **🔁 LSTM Temporal Model** — the 16 vectors are fed in order into an LSTM, which captures motion dynamics and temporal patterns.
4. **📊 Softmax Classifier** — outputs probability scores for all 5 action classes.

**Supported Actions:**
""")
        for cls in config.CLASSES:
            st.write(f"&nbsp;&nbsp;&nbsp;• {display_name(cls)}")
        st.markdown("</div>", unsafe_allow_html=True)

        # ── Evaluation plots
        plots = {
            "Learning Curves":  os.path.join(config.OUTPUTS_DIR, "learning_curves.png"),
            "Confusion Matrix": os.path.join(config.OUTPUTS_DIR, "confusion_matrix.png"),
            "ROC Curve":        os.path.join(config.OUTPUTS_DIR, "roc_curve.png"),
        }
        available = {k: v for k, v in plots.items() if os.path.exists(v)}
        if available:
            st.markdown("### 📈 Training Evaluation Results")
            tabs = st.tabs(list(available.keys()))
            for tab, (name, path) in zip(tabs, available.items()):
                with tab:
                    st.image(path, use_container_width=True)

        # ── Pipeline (landing page)
        st.markdown("<div class='glass-card' style='margin-top:8px;'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>&#128260; Project Pipeline</div>", unsafe_allow_html=True)
        st.markdown("""
        <div class="pipeline-wrap">
            <div class="pip-step"><div class="pip-icon">&#128228;</div>Video Upload</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step"><div class="pip-icon">&#127902;</div>Frame Extraction</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step"><div class="pip-icon">&#128247;</div>Image Preprocessing</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step"><div class="pip-icon">&#129504;</div>ResNet18 Feature Extraction</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step"><div class="pip-icon">&#128257;</div>LSTM Sequence Learning</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step"><div class="pip-icon">&#128202;</div>Softmax Classification</div>
            <div class="pip-arrow">&#8595;</div>
            <div class="pip-step pip-step-final"><div class="pip-icon">&#127942;</div>Predicted Action</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div class="al-footer">
    <span>Developed using</span>
    <div class="footer-pills">
        <span class="footer-pill">&#128293; PyTorch</span>
        <span class="footer-pill">&#127916; OpenCV</span>
        <span class="footer-pill">&#9889; Streamlit</span>
        <span class="footer-pill">&#128260; Transfer Learning</span>
        <span class="footer-pill">&#129504; ResNet18 + LSTM</span>
    </div>
</div>
""", unsafe_allow_html=True)
