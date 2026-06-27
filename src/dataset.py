import os
import random
from typing import List, Tuple
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import config

class SequenceTransforms:
    """Applies consistent data augmentations and normalization to a sequence of frames.
    
    Data augmentation parameters (flip, rotation, color adjustments) are generated 
    once per video sequence and applied uniformly to all frames. This preserves 
    the temporal consistency of the action sequence.
    """
    def __init__(self, is_train: bool = True):
        self.is_train = is_train

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        # Step 1: Apply augmentations if training
        if self.is_train:
            # Horizontal Flip (50% probability)
            if random.random() > 0.5:
                frames = [TF.hflip(img) for img in frames]

            # Rotation (50% probability, between -10 and +10 degrees)
            if random.random() > 0.5:
                angle = random.uniform(-10, 10)
                frames = [TF.rotate(img, angle) for img in frames]

            # Brightness/Contrast Jitter (50% probability)
            if random.random() > 0.5:
                brightness_factor = random.uniform(0.8, 1.2)
                contrast_factor = random.uniform(0.8, 1.2)
                frames = [TF.adjust_brightness(img, brightness_factor) for img in frames]
                frames = [TF.adjust_contrast(img, contrast_factor) for img in frames]

        # Step 2: Convert PIL images to Tensors and apply ImageNet normalization
        tensor_frames = []
        for img in frames:
            tensor_img = TF.to_tensor(img)  # Scales to [0, 1]
            normalized = TF.normalize(
                tensor_img, 
                mean=[0.485, 0.456, 0.406], 
                std=[0.229, 0.224, 0.225]
            )
            tensor_frames.append(normalized)

        # Step 3: Stack to shape (SequenceLength, Channels, Height, Width)
        return torch.stack(tensor_frames)

class ActionRecognitionDataset(Dataset):
    """Custom PyTorch Dataset for loading video frame sequences or pre-extracted features."""
    
    def __init__(self, split: str = "train", use_features: bool = True):
        """
        Args:
            split: One of "train", "validation", or "test".
            use_features: If True, loads pre-extracted feature tensors (.pt).
                          If False, loads and processes raw frames.
        """
        assert split in ["train", "validation", "test"], f"Invalid split: {split}"
        self.split = split
        self.use_features = use_features
        self.classes = config.CLASSES
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.seq_len = config.SEQUENCE_LENGTH
        
        # Source directories based on split
        if split == "train":
            self.split_dir = config.TRAIN_DIR
            self.features_dir = os.path.join(config.FEATURES_DIR, "train")
        elif split == "validation":
            self.split_dir = config.VAL_DIR
            self.features_dir = os.path.join(config.FEATURES_DIR, "validation")
        else:
            self.split_dir = config.TEST_DIR
            self.features_dir = os.path.join(config.FEATURES_DIR, "test")
            
        self.transform = SequenceTransforms(is_train=(split == "train"))
        self.data_samples: List[Tuple[str, int]] = []
        self._load_samples()

    def _load_samples(self) -> None:
        """Scans the directories and collects valid file/folder paths and class labels."""
        if self.use_features:
            if not os.path.exists(self.features_dir):
                return
            for class_name in self.classes:
                class_path = os.path.join(self.features_dir, class_name)
                if not os.path.exists(class_path):
                    continue
                class_idx = self.class_to_idx[class_name]
                # Files are cached tensors (.pt)
                for file_name in os.listdir(class_path):
                    if file_name.endswith('.pt'):
                        file_path = os.path.join(class_path, file_name)
                        self.data_samples.append((file_path, class_idx))
        else:
            if not os.path.exists(self.split_dir):
                return
            for class_name in self.classes:
                class_path = os.path.join(self.split_dir, class_name)
                if not os.path.exists(class_path):
                    continue
                class_idx = self.class_to_idx[class_name]
                # Subdirectories are individual videos
                for video_dir in os.listdir(class_path):
                    video_path = os.path.join(class_path, video_dir)
                    if not os.path.isdir(video_path):
                        continue
                    frames = [f for f in os.listdir(video_path) if f.endswith('.jpg')]
                    if len(frames) >= self.seq_len:
                        self.data_samples.append((video_path, class_idx))
                    
    def __len__(self) -> int:
        return len(self.data_samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Loads and returns a sequence tensor and its class index label."""
        path, label = self.data_samples[idx]
        
        if self.use_features:
            # Load pre-extracted feature tensor of shape (seq_len, 512)
            features = torch.load(path, weights_only=False)
            return features, label
        else:
            # Load raw frames and preprocess dynamically
            frames = []
            for i in range(self.seq_len):
                frame_path = os.path.join(path, f"frame_{i:04d}.jpg")
                if not os.path.exists(frame_path):
                    frame_path = os.path.join(path, "frame_0000.jpg")
                img = Image.open(frame_path).convert("RGB")
                frames.append(img)
            frame_tensor = self.transform(frames)
            return frame_tensor, label

if __name__ == "__main__":
    import sys
    print("Testing dataset loading...")
    try:
        # Test loading raw frames
        train_dataset_frames = ActionRecognitionDataset(split="train", use_features=False)
        print(f"Frame Dataset loaded successfully: {len(train_dataset_frames)} samples.")
        
        # Test loading pre-extracted features
        train_dataset_feats = ActionRecognitionDataset(split="train", use_features=True)
        print(f"Feature Dataset loaded successfully: {len(train_dataset_feats)} samples.")
    except Exception as e:
        print(f"Error instantiating dataset: {e}", file=sys.stderr)
