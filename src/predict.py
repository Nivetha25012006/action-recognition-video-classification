import os
import time
import argparse
import logging
from typing import List, Tuple, Dict
import cv2
from PIL import Image
import torch
import numpy as np
import config
from model import ActionRecognitionModel
from dataset import SequenceTransforms

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

class ActionPredictor:
    def __init__(self, model_path: str = os.path.join(config.MODELS_DIR, "best_model.pth")):
        self.device = config.DEVICE
        self.classes = config.CLASSES
        self.seq_len = config.SEQUENCE_LENGTH
        
        logging.info(f"Using device for inference: {self.device}")
        
        # Initialize model and load weights
        self.model = ActionRecognitionModel(num_classes=config.NUM_CLASSES)
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model checkpoint not found at: {model_path}. Run train.py first!")
            
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.to(self.device)
        self.model.eval()
        
        # Validation/Inference Transforms (is_train=False means no random augmentations)
        self.transform = SequenceTransforms(is_train=False)
        logging.info("Model loaded successfully.")

    def preprocess_video(self, video_path: str) -> Tuple[torch.Tensor, float]:
        """Reads a video, extracts frames, transforms them, and returns a 4D tensor.
        
        Also returns the video decoding and preprocessing time.
        """
        start_time = time.time()
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file does not exist: {video_path}")
            
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        if total_frames <= 0:
            raise ValueError(f"Could not open video file or video has 0 frames: {video_path}")
            
        # Select indices
        indices = np.linspace(0, total_frames - 1, self.seq_len, dtype=int)
        indices_set = set(indices)
        
        frames_extracted = {}
        frame_idx = 0
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx in indices_set:
                resized = cv2.resize(frame, config.FRAME_SIZE)
                rgb_frame = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                frames_extracted[frame_idx] = rgb_frame
                
            frame_idx += 1
            
        cap.release()
        
        sorted_indices = sorted(list(frames_extracted.keys()))
        if len(sorted_indices) == 0:
            raise ValueError(f"Could not extract any frames from: {video_path}")
            
        # Compile list of PIL Images
        frame_list = [Image.fromarray(frames_extracted[idx]) for idx in sorted_indices]
        
        # Pad with final frame if necessary
        while len(frame_list) < self.seq_len:
            frame_list.append(frame_list[-1])
            
        # Transform (Shape: seq_len, 3, 224, 224)
        sequence_tensor = self.transform(frame_list)
        
        # Add batch dimension: (1, seq_len, 3, 224, 224)
        sequence_tensor = sequence_tensor.unsqueeze(0)
        
        preprocess_time = (time.time() - start_time) * 1000  # in ms
        return sequence_tensor, preprocess_time

    def predict(self, video_path: str) -> Dict[str, any]:
        """Runs action recognition prediction on a single video path.
        
        Returns a dictionary with classes, probabilities, top prediction, and inference times.
        """
        # 1. Preprocess
        sequence_tensor, preprocess_time = self.preprocess_video(video_path)
        
        # 2. Forward Pass
        sequence_tensor = sequence_tensor.to(self.device)
        
        start_inference = time.time()
        with torch.no_grad():
            probs = self.model.predict_probability(sequence_tensor)[0]
        inference_time = (time.time() - start_inference) * 1000  # in ms
        
        # 3. Format results
        probs_np = probs.cpu().numpy()
        pred_idx = np.argmax(probs_np)
        
        # Generate sorted Top-K results
        top_k = min(3, len(self.classes))
        top_indices = np.argsort(probs_np)[::-1][:top_k]
        
        top_predictions = [
            {"class": self.classes[idx], "confidence": float(probs_np[idx])} 
            for idx in top_indices
        ]
        
        return {
            "predicted_class": self.classes[pred_idx],
            "confidence": float(probs_np[pred_idx]),
            "top_predictions": top_predictions,
            "preprocess_time_ms": preprocess_time,
            "inference_time_ms": inference_time,
            "total_time_ms": preprocess_time + inference_time
        }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Action Recognition Video Inference CLI")
    parser.add_argument("--video", type=str, required=True, help="Path to input video file")
    parser.add_argument("--model", type=str, default=os.path.join(config.MODELS_DIR, "best_model.pth"), help="Path to best_model.pth")
    args = parser.parse_args()
    
    try:
        predictor = ActionPredictor(model_path=args.model)
        result = predictor.predict(args.video)
        
        print("\n====================================")
        print("    ACTION RECOGNITION RESULTS      ")
        print("====================================")
        print(f"Input Video:      {os.path.basename(args.video)}")
        print(f"Predicted Action: {result['predicted_class']}")
        print(f"Confidence:       {result['confidence'] * 100:.2f}%")
        print(f"Preprocessing:    {result['preprocess_time_ms']:.1f} ms")
        print(f"NN Inference:     {result['inference_time_ms']:.1f} ms")
        print(f"Total Latency:    {result['total_time_ms']:.1f} ms")
        print("\nTop predictions:")
        for rank, pred in enumerate(result['top_predictions'], 1):
            print(f"  {rank}. {pred['class']}: {pred['confidence'] * 100:.2f}%")
        print("====================================\n")
        
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
