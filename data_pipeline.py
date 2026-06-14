# -*- coding: utf-8 -*-
"""
Garbage Classification — Data Pipeline

Downloads the dataset, performs exploratory data analysis, splits into
train / val / test, and builds ``tf.data`` pipelines.

Run this file directly to execute the full EDA::

    python data_pipeline.py
"""

import os
import random
import hashlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

from config import IMG_SIZE, BATCH_SIZE, RANDOM_STATE, DATA_DIR


# ---------------------------------------------------------------------------
# 1. Dataset download & discovery
# ---------------------------------------------------------------------------

def download_dataset() -> str:
    """Download the Garbage Classification dataset via kagglehub.

    Returns
    -------
    str
        Path to the root directory containing per-class image folders.
    """
    dataset_path = kagglehub.dataset_download("mostafaabla/garbage-classification")
    base_dir = os.path.join(dataset_path, "garbage_classification")
    if not os.path.exists(base_dir):
        base_dir = dataset_path
    return base_dir


def get_class_names(base_dir: str) -> list:
    """Return a sorted list of class names found in *base_dir*."""
    return sorted(
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    )


# ---------------------------------------------------------------------------
# 2. Exploratory data analysis
# ---------------------------------------------------------------------------

def dataset_statistics(base_dir: str, class_names: list) -> None:
    """Print per-class image counts and resolution ranges."""
    class_counts = {}
    class_resolutions = {}

    global_min_res = float("inf")
    global_max_res = 0
    min_res_img = ""
    max_res_img = ""
    global_min_dim = (0, 0)
    global_max_dim = (0, 0)

    for cls in class_names:
        cls_path = os.path.join(base_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.lower().endswith(".jpg")]
        class_counts[cls] = len(images)

        min_res_cls = float("inf")
        max_res_cls = 0
        min_dim_cls = (0, 0)
        max_dim_cls = (0, 0)

        for img_name in images:
            img_path = os.path.join(cls_path, img_name)
            try:
                img_raw = tf.io.read_file(img_path)
                img_tensor = tf.image.decode_image(img_raw)
                h, w = img_tensor.shape[0], img_tensor.shape[1]
                res = h * w

                if res < min_res_cls:
                    min_res_cls = res
                    min_dim_cls = (w, h)
                if res > max_res_cls:
                    max_res_cls = res
                    max_dim_cls = (w, h)
                if res < global_min_res:
                    global_min_res = res
                    min_res_img = img_path
                    global_min_dim = (w, h)
                if res > global_max_res:
                    global_max_res = res
                    max_res_img = img_path
                    global_max_dim = (w, h)
            except Exception:
                pass

        class_resolutions[cls] = {"min": min_dim_cls, "max": max_dim_cls}

    # --- Print summary ---
    num_classes = len(class_names)
    print(f"Total classes: {num_classes}")
    print(f"Class names: {class_names}\n")

    for cls in class_names:
        print(f"Class: {cls}")
        print(f"  Total images: {class_counts[cls]}")
        print(f"  Min resolution: {class_resolutions[cls]['min']}")
        print(f"  Max resolution: {class_resolutions[cls]['max']}\n")

    total_images = sum(class_counts.values())
    print(f"Total images in dataset: {total_images}")

    # --- Min / Max resolution images ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    if min_res_img:
        axes[0].imshow(Image.open(min_res_img))
        axes[0].set_title(f"Min Resolution\n{global_min_dim[0]}×{global_min_dim[1]}")
    axes[0].axis("off")

    if max_res_img:
        axes[1].imshow(Image.open(max_res_img))
        axes[1].set_title(f"Max Resolution\n{global_max_dim[0]}×{global_max_dim[1]}")
    axes[1].axis("off")

    plt.suptitle("Images with Minimum and Maximum Resolution", fontsize=16)
    plt.tight_layout()
    plt.show()

    # --- Class distribution bar chart ---
    class_df = pd.DataFrame({
        "Class": list(class_counts.keys()),
        "Images": list(class_counts.values()),
    })

    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=class_df, x="Class", y="Images")

    for p in ax.patches:
        ax.annotate(
            f"{int(p.get_height())}",
            (p.get_x() + p.get_width() / 2, p.get_height()),
            ha="center", va="bottom", fontsize=10,
        )

    plt.title("Number of Images per Class", fontsize=14)
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


def show_sample_images(base_dir: str, class_names: list) -> None:
    """Display 4 random samples from each class."""
    for cls in class_names:
        fig, axes = plt.subplots(1, 4, figsize=(12, 3))
        cls_path = os.path.join(base_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.lower().endswith(".jpg")]

        samples = random.sample(images, min(4, len(images)))

        for i, sample in enumerate(samples):
            img_path = os.path.join(cls_path, sample)
            img = Image.open(img_path).resize((128, 128))
            axes[i].imshow(img)
            axes[i].axis("off")

        plt.suptitle(f"Class: {cls}")
        plt.tight_layout()
        plt.show()


def check_data_quality(base_dir: str, class_names: list) -> None:
    """Check for corrupted and duplicate images in the dataset."""
    corrupted_images = []
    duplicate_images = []
    image_hashes = {}

    print("Checking dataset quality...")

    for cls in class_names:
        cls_path = os.path.join(base_dir, cls)
        images = [
            f for f in os.listdir(cls_path)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        for img_name in images:
            img_path = os.path.join(cls_path, img_name)

            # Check corrupted image
            try:
                with Image.open(img_path) as img:
                    img.verify()
            except Exception:
                corrupted_images.append(img_path)
                continue

            # Check duplicate image
            try:
                with open(img_path, "rb") as f:
                    file_hash = hashlib.md5(f.read()).hexdigest()
                if file_hash in image_hashes:
                    duplicate_images.append((image_hashes[file_hash], img_path))
                else:
                    image_hashes[file_hash] = img_path
            except Exception:
                pass

    print(f"Total corrupted images : {len(corrupted_images)}")
    print(f"Total duplicate pairs  : {len(duplicate_images)}")

    if corrupted_images:
        print("\nSample corrupted files:")
        for img in corrupted_images[:10]:
            print(img)

    if len(duplicate_images) > 0:
        print(f"\nShowing first {min(5, len(duplicate_images))} duplicate pairs")
        for i, (img1, img2) in enumerate(duplicate_images[:5]):
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            axes[0].imshow(Image.open(img1))
            axes[0].set_title("Original")
            axes[0].axis("off")

            axes[1].imshow(Image.open(img2))
            axes[1].set_title("Duplicate")
            axes[1].axis("off")

            plt.suptitle(f"Duplicate Pair #{i + 1}")
            plt.tight_layout()
            plt.show()
    else:
        print("\nNo duplicate images found.")


# ---------------------------------------------------------------------------
# 3. Data splitting & tf.data pipeline
# ---------------------------------------------------------------------------

def _load_and_preprocess(filepath, label):
    """Read an image file, resize with padding, and normalise to [0, 1]."""
    img = tf.io.read_file(filepath)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize_with_pad(img, IMG_SIZE, IMG_SIZE)
    return tf.cast(img, tf.float32) / 255.0, label


def _augment(image, label):
    """Apply random augmentations to a training image."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    return tf.clip_by_value(image, 0.0, 1.0), label


def _make_dataset(dataframe, shuffle: bool = False, augment: bool = False):
    """Build a batched, prefetched ``tf.data.Dataset`` from a DataFrame."""
    ds = tf.data.Dataset.from_tensor_slices(
        (dataframe["filepath"].values, dataframe["label"].values)
    )
    if shuffle:
        ds = ds.shuffle(len(dataframe))
    ds = ds.map(_load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if augment:
        ds = ds.map(_augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def prepare_datasets(base_dir: str, class_names: list):
    """Split data and build train / val / test ``tf.data`` pipelines.

    On the **first run**, the function scans the image directories, performs a
    stratified 64 / 16 / 20 split, and caches the resulting DataFrames as CSV
    files in ``data/``.  On **subsequent runs** the cached CSVs are loaded
    directly, guaranteeing that every model is trained and evaluated on the
    exact same data split.

    To force a fresh split, delete the ``data/`` directory.

    Parameters
    ----------
    base_dir : str
        Root directory containing per-class image folders.
    class_names : list[str]
        Ordered list of class names.

    Returns
    -------
    tuple
        ``(train_ds, val_ds, test_ds, class_weight_dict, df_test)``
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    train_csv = os.path.join(DATA_DIR, "train.csv")
    val_csv   = os.path.join(DATA_DIR, "val.csv")
    test_csv  = os.path.join(DATA_DIR, "test.csv")

    if os.path.exists(train_csv) and os.path.exists(val_csv) and os.path.exists(test_csv):
        # --- Load cached splits ---
        print("Loading cached data splits from data/ ...")
        df_train = pd.read_csv(train_csv)
        df_val   = pd.read_csv(val_csv)
        df_test  = pd.read_csv(test_csv)
    else:
        # --- Create and cache new splits ---
        print("Creating new data splits (will be cached in data/) ...")
        class_to_idx = {c: i for i, c in enumerate(class_names)}

        data = [
            (os.path.join(base_dir, c, f), class_to_idx[c])
            for c in class_names
            for f in os.listdir(os.path.join(base_dir, c))
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
        df = pd.DataFrame(data, columns=["filepath", "label"])

        df_tv, df_test = train_test_split(
            df, test_size=0.20, stratify=df["label"], random_state=RANDOM_STATE,
        )
        df_train, df_val = train_test_split(
            df_tv, test_size=0.20, stratify=df_tv["label"], random_state=RANDOM_STATE,
        )

        df_train.to_csv(train_csv, index=False)
        df_val.to_csv(val_csv, index=False)
        df_test.to_csv(test_csv, index=False)
        print(f"Saved splits → {DATA_DIR}/")

    # Class weights
    y_train = df_train["label"].values
    cw = class_weight.compute_class_weight(
        "balanced", classes=np.unique(y_train), y=y_train,
    )
    class_weight_dict = dict(enumerate(cw))

    train_ds = _make_dataset(df_train, shuffle=True, augment=True)
    val_ds   = _make_dataset(df_val)
    test_ds  = _make_dataset(df_test)

    print(f"Train size : {len(df_train)}")
    print(f"Val size   : {len(df_val)}")
    print(f"Test size  : {len(df_test)}")

    for images, labels in train_ds.take(1):
        print(f"Image batch shape: {images.shape}")
        print(f"Label batch shape: {labels.shape}")

    return train_ds, val_ds, test_ds, class_weight_dict, df_test


# ---------------------------------------------------------------------------
# Main — run full EDA when executed directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    base_dir = download_dataset()
    class_names = get_class_names(base_dir)

    dataset_statistics(base_dir, class_names)
    show_sample_images(base_dir, class_names)
    check_data_quality(base_dir, class_names)
    prepare_datasets(base_dir, class_names)
