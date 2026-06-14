# -*- coding: utf-8 -*-
"""
Garbage Classification — Shared Configuration
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE_DIR       = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR        = os.path.join(BASE_DIR, "logs")
RESULTS_DIR    = os.path.join(BASE_DIR, "results")
DATA_DIR       = os.path.join(BASE_DIR, "data")       # cached train/val/test splits

# ---------------------------------------------------------------------------
# Hyperparameters & constants
# ---------------------------------------------------------------------------

IMG_SIZE     = 224
BATCH_SIZE   = 128
NUM_CLASSES  = 12
RANDOM_STATE = 42
EPOCHS       = 100
PATIENCE     = 10
