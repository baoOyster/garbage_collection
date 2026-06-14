# -*- coding: utf-8 -*-
"""
Garbage Classification — Training Callbacks
"""

import os

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, CSVLogger

from config import CHECKPOINT_DIR, LOG_DIR, PATIENCE


def get_callbacks(model_name: str) -> list:
    """Return a list of Keras callbacks for training.

    Creates per-model checkpoint directories and a CSV training log,
    mirroring the pattern used in the Alzheimer prediction project.

    Parameters
    ----------
    model_name : str
        Short identifier (e.g. ``"custom_cnn"``, ``"mobilenet_v3"``).

    Returns
    -------
    list
        [EarlyStopping, ModelCheckpoint (best), ModelCheckpoint (latest), CSVLogger]
    """
    ckpt_dir = os.path.join(CHECKPOINT_DIR, model_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    return [
        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "best_model.keras"),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=os.path.join(ckpt_dir, "latest_model.keras"),
            save_best_only=False,
            verbose=0,
        ),
        CSVLogger(
            filename=os.path.join(LOG_DIR, f"{model_name}_training_log.csv"),
            separator=",",
            append=False,
        ),
    ]
