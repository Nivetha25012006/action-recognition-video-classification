import os
import torch

# Directory Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
RAW_DATA_DIR = os.path.join(DATASET_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATASET_DIR, "processed")

# Split subdirectories
TRAIN_DIR = os.path.join(PROCESSED_DATA_DIR, "train")
VAL_DIR = os.path.join(PROCESSED_DATA_DIR, "validation")
TEST_DIR = os.path.join(PROCESSED_DATA_DIR, "test")

# Model and Output Paths
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
FEATURES_DIR = os.path.join(DATASET_DIR, "features")

# Class Configuration
# We select 5 diverse action categories from UCF50
CLASSES = [
    "WalkingWithDog",
    "PlayingGuitar",
    "GolfSwing",
    "Biking",
    "PushUps"
]
NUM_CLASSES = len(CLASSES)

# Preprocessing Settings
FRAME_SIZE = (224, 224)  # (Height, Width)
SEQUENCE_LENGTH = 16    # Number of frames to extract per video

# Training Hyperparameters
BATCH_SIZE = 8          # Small batch size for resource efficiency on CPU/light GPU
EPOCHS = 15             # Sufficient for transfer learning
LEARNING_RATE = 1e-4    # Standard learning rate for Adam
WEIGHT_DECAY = 1e-5     # Regularization
EARLY_STOPPING_PATIENCE = 3

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Ensure all directories exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, TRAIN_DIR, VAL_DIR, TEST_DIR, MODELS_DIR, OUTPUTS_DIR, LOGS_DIR, FEATURES_DIR]:
    os.makedirs(directory, exist_ok=True)
