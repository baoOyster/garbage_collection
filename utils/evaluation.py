# -*- coding: utf-8 -*-
"""
Garbage Classification — Evaluation Utilities
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from config import RESULTS_DIR


def evaluate_and_save(model, test_dataset, class_names: list, model_name: str) -> None:
    """Evaluate a trained model on the test set and persist results.

    Outputs saved to ``results/<model_name>/``:
    - ``confusion_matrix.png``
    - ``classification_report.txt``

    Parameters
    ----------
    model : keras.Model
        A compiled & trained Keras model.
    test_dataset : tf.data.Dataset
        Batched test dataset yielding ``(images, labels)``.
    class_names : list[str]
        Human-readable class labels in index order.
    model_name : str
        Short identifier used to create the output sub-directory.
    """
    results_dir = os.path.join(RESULTS_DIR, model_name)
    os.makedirs(results_dir, exist_ok=True)

    # --- Test loss & accuracy ---
    test_loss, test_accuracy = model.evaluate(test_dataset, verbose=0)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%\n")

    # --- Predictions ---
    y_true_list, y_pred_list = [], []
    for img_batch, label_batch in test_dataset:
        preds = model.predict(img_batch, verbose=0)
        y_true_list.append(label_batch.numpy())
        y_pred_list.append(np.argmax(preds, axis=1))

    y_true = np.concatenate(y_true_list)
    y_pred = np.concatenate(y_pred_list)

    # --- Classification report ---
    report = classification_report(y_true, y_pred, target_names=class_names)
    print("Classification Report:")
    print(report)

    report_path = os.path.join(results_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Test Loss: {test_loss:.4f}\n")
        f.write(f"Test Accuracy: {test_accuracy * 100:.2f}%\n\n")
        f.write(report)
    print(f"Saved → {report_path}")

    # --- Confusion matrix ---
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
    )
    plt.title(f"{model_name} — Confusion Matrix on Test Set")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    cm_path = os.path.join(results_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    print(f"Saved → {cm_path}")
    plt.show()
