# -*- coding: utf-8 -*-
"""
Garbage Classification — Train MobileNetV3Large

Usage::

    python train_mobilenet_v3.py
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input
from tensorflow.keras import layers, models

from config import IMG_SIZE, NUM_CLASSES, EPOCHS
from data_pipeline import download_dataset, get_class_names, prepare_datasets
from utils import get_callbacks, plot_training_history, evaluate_and_save


# ---------------------------------------------------------------------------
# 1. Model definition
# ---------------------------------------------------------------------------

def build_mobilenet_v3_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    """Build a MobileNetV3Large transfer-learning model (frozen backbone)."""
    inputs = layers.Input(shape=input_shape)
    x = layers.Rescaling(scale=255.0)(inputs)
    x = layers.Lambda(preprocess_input)(x)

    base_model = MobileNetV3Large(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        include_preprocessing=False,
    )
    base_model.trainable = False

    x = base_model(inputs, training=False)
    x = layers.GlobalMaxPooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model


# ---------------------------------------------------------------------------
# 2. Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    MODEL_NAME = "mobilenet_v3"

    # --- Data ---
    base_dir = download_dataset()
    class_names = get_class_names(base_dir)
    train_ds, val_ds, test_ds, class_weight_dict, df_test = prepare_datasets(
        base_dir, class_names,
    )

    # --- Build ---
    model = build_mobilenet_v3_model()
    model.summary()

    optimizer = tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.001)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    # --- Train ---
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        class_weight=class_weight_dict,
        callbacks=get_callbacks(MODEL_NAME),
        verbose=1,
    )

    # --- Results ---
    plot_training_history(history, MODEL_NAME)
    evaluate_and_save(model, test_ds, class_names, MODEL_NAME)
