import os
from pathlib import Path
import torch

# Base Directory Project
BASE_DIR = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = PROCESSED_DATA_DIR / "train"
VAL_DIR = PROCESSED_DATA_DIR / "val"
TEST_LIVE_DIR = DATA_DIR / "test_live"

# Checkpoints & Model Output
MODELS_DIR = BASE_DIR / "models"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_detector.pth"

# Training Configurations
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Class Mappings (0: Real, 1: AI Generated)
LABEL_NAMES = {0: "REAL", 1: "AI GENERATED"}
CLASS_TO_IDX = {"real": 0, "ai": 1}
IDX_TO_CLASS = {0: "real", 1: "ai"}

# Device (Auto CUDA / MPS / CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = min(4, os.cpu_count() or 1)
