import os
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import torchvision.transforms.functional as TF
from tqdm import tqdm
import config

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

class FeatureExtractor:
    def __init__(self):
        self.device = config.DEVICE
        logging.info(f"Using device for feature extraction: {self.device}")
        
        # Limit PyTorch internal threads to prevent core oversubscription contention
        torch.set_num_threads(1)
        
        # Load Pretrained ResNet18
        resnet_weights = models.ResNet18_Weights.DEFAULT
        self.resnet = models.resnet18(weights=resnet_weights)
        self.resnet.fc = nn.Identity()
        self.resnet.to(self.device)
        self.resnet.eval()
        
        self.processed_dir = config.PROCESSED_DATA_DIR
        self.features_dir = config.FEATURES_DIR
        self.classes = config.CLASSES
        self.seq_len = config.SEQUENCE_LENGTH

    def process_video(self, video_path: str, dest_path: str) -> bool:
        """Processes a single video: loads frames, normalizes, extracts features, and caches them."""
        if os.path.exists(dest_path):
            return True
            
        try:
            # Load the 16 frames in parallel (threading helps here as PIL decodes images)
            frames = []
            for i in range(self.seq_len):
                frame_file = os.path.join(video_path, f"frame_{i:04d}.jpg")
                if not os.path.exists(frame_file):
                    frame_file = os.path.join(video_path, "frame_0000.jpg") # fallback
                    
                img = Image.open(frame_file).convert("RGB")
                
                # Apply ImageNet normalization
                t = TF.to_tensor(img)
                t = TF.normalize(t, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                frames.append(t)
                
            # Shape: (16, 3, 224, 224)
            frames_tensor = torch.stack(frames).to(self.device)
            
            # Concurrent model inference
            with torch.no_grad():
                features = self.resnet(frames_tensor) # shape: (16, 512)
            
            # Save feature tensor to disk
            torch.save(features.cpu(), dest_path)
            return True
            
        except Exception as e:
            logging.error(f"Failed to extract features for {video_path}: {e}")
            return False

    def extract_and_save(self) -> None:
        """Caches ResNet18 spatial features for all splits and categories in parallel."""
        splits = ["train", "validation", "test"]
        
        # Collect all tasks to process
        tasks = []
        for split in splits:
            split_dir = os.path.join(self.processed_dir, split)
            if not os.path.exists(split_dir):
                continue
                
            for class_name in self.classes:
                class_dir = os.path.join(split_dir, class_name)
                if not os.path.exists(class_dir):
                    continue
                    
                video_dirs = os.listdir(class_dir)
                for video_dir in video_dirs:
                    video_path = os.path.join(class_dir, video_dir)
                    if not os.path.isdir(video_path):
                        continue
                        
                    dest_dir = os.path.join(self.features_dir, split, class_name)
                    os.makedirs(dest_dir, exist_ok=True)
                    dest_path = os.path.join(dest_dir, f"{video_dir}.pt")
                    
                    tasks.append((video_path, dest_path))
                    
        logging.info(f"Found {len(tasks)} videos to extract features from.")
        if len(tasks) == 0:
            logging.warning("No preprocessed video folders found. Run preprocessing.py first!")
            return

        # Perform extraction concurrently
        success_count = 0
        max_workers = min(16, (os.cpu_count() * 2 if os.cpu_count() else 4))
        logging.info(f"Starting parallel feature extraction with {max_workers} threads...")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.process_video, v_path, d_path): v_path 
                for v_path, d_path in tasks
            }
            
            for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting features"):
                v_path = futures[future]
                try:
                    if future.result():
                        success_count += 1
                except Exception as e:
                    logging.error(f"Task generated exception for {v_path}: {e}")
                    
        logging.info(f"Successfully cached features for {success_count}/{len(tasks)} videos.")

if __name__ == "__main__":
    extractor = FeatureExtractor()
    extractor.extract_and_save()
