# -*- coding: utf-8 -*-
"""
Garbage Classification — Train Custom CNN

Usage::

    python train_custom_cnn.py
"""

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models
from PIL import Image

from config import IMG_SIZE, NUM_CLASSES, EPOCHS
from data_pipeline import download_dataset, get_class_names, prepare_datasets
from utils import get_callbacks, plot_training_history, evaluate_and_save


# ---------------------------------------------------------------------------
# 1. Model definition
# ---------------------------------------------------------------------------

def customCNN(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=NUM_CLASSES):
    """Build the custom CNN architecture."""
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), strides=2, padding="same")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(32, (3, 3), strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(24, (1, 1), strides=1)(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), strides=2)(x)

    shortcut = x
    shortcut_1 = x

    x_b2 = layers.Conv2D(40, (5, 5), strides=1, padding="same")(x)
    x_b2 = layers.BatchNormalization()(x_b2)
    x_b2 = layers.Activation("relu")(x_b2)
    x_b2 = layers.Conv2D(40, (5, 5), strides=1, padding="same")(x_b2)
    x_b2 = layers.BatchNormalization()(x_b2)

    skip1 = layers.Conv2D(40, (1, 1), strides=1)(shortcut)
    x = layers.Add()([x_b2, skip1])
    x = layers.Activation("relu")(x)

    x_b3 = layers.Conv2D(80, (3, 3), strides=1, padding="same")(x)
    x_b3 = layers.BatchNormalization()(x_b3)
    x_b3 = layers.Activation("relu")(x_b3)
    x_b3 = layers.Conv2D(80, (3, 3), strides=1, padding="same")(x_b3)
    x_b3 = layers.BatchNormalization()(x_b3)

    skip2 = layers.Conv2D(80, (1, 1), strides=1)(shortcut_1)
    x = layers.Add()([x_b3, skip2])
    x = layers.Activation("relu")(x)

    x = layers.Conv2D(112, (3, 3), strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv2D(112, (3, 3), strides=2, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2), strides=2)(x)

    x = layers.GlobalMaxPooling2D()(x)

    x = layers.Dense(512)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)

    x = layers.Dense(128)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs)
    return model


# ---------------------------------------------------------------------------
# 2. Misclassified samples visualization
# ---------------------------------------------------------------------------

def show_misclassified(model, test_dataset, df_test, class_names: list) -> None:
    """Display up to 8 randomly chosen misclassified test images."""
    y_true_list, y_pred_list = [], []
    for img_batch, label_batch in test_dataset:
        preds = model.predict(img_batch, verbose=0)
        y_true_list.append(label_batch.numpy())
        y_pred_list.append(np.argmax(preds, axis=1))

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)

    misclassified_idx = np.where(y_pred != y_true)[0]

    if len(misclassified_idx) > 0:
        sample_indices = np.random.choice(
            misclassified_idx, min(8, len(misclassified_idx)), replace=False,
        )
        plt.figure(figsize=(16, 8))
        for i, idx in enumerate(sample_indices):
            img_path = df_test.iloc[idx]["filepath"]
            img = Image.open(img_path).resize((IMG_SIZE, IMG_SIZE))

            plt.subplot(2, 4, i + 1)
            plt.imshow(img)
            plt.title(
                f"True: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]}",
                color="red", fontsize=10,
            )
            plt.axis("off")

        plt.suptitle("Custom CNN — Misclassified Samples")
        plt.tight_layout()
        plt.show()
    else:
        print("The model achieved 100% accuracy on this dataset!")


# ---------------------------------------------------------------------------
# 3. Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    MODEL_NAME = "custom_cnn"

    # --- Data ---
    base_dir = download_dataset()
    class_names = get_class_names(base_dir)
    train_ds, val_ds, test_ds, class_weight_dict, df_test = prepare_datasets(
        base_dir, class_names,
    )

    # --- Build ---
    model = customCNN()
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
    show_misclassified(model, test_ds, df_test, class_names)
