"""Utility functions for CIFAR-10 CNN training, evaluation, and visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.datasets import cifar10


CLASS_NAMES: List[str] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def ensure_dir(path: Path | str) -> Path:
    """Create a directory if it does not exist and return it as Path."""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def load_cifar10_dataset() -> Tuple[Tuple[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Load CIFAR-10 dataset using the exact requested method."""
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()
    return (x_train, y_train), (x_test, y_test)


def preprocess_images(images: np.ndarray) -> np.ndarray:
    """Normalize pixel values from [0, 255] to [0, 1] as float32."""
    return images.astype("float32") / 255.0


def preprocess_labels(labels: np.ndarray) -> np.ndarray:
    """Convert labels from shape (N, 1) to shape (N,) for sparse losses/metrics."""
    return labels.squeeze().astype("int32")


def plot_sample_images(
    images: np.ndarray,
    labels: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
    n_rows: int = 3,
    n_cols: int = 5,
    save_path: Path | str | None = None,
) -> None:
    """Plot a grid of sample images with class names."""
    plt.figure(figsize=(n_cols * 2.2, n_rows * 2.2))
    total = n_rows * n_cols
    for i in range(total):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(images[i])
        plt.title(class_names[int(labels[i])], fontsize=9)
        plt.axis("off")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def build_data_augmentation() -> tf.keras.Sequential:
    """Data augmentation pipeline used during training only."""
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )


def build_baseline_cnn(input_shape: Tuple[int, int, int] = (32, 32, 3), num_classes: int = 10) -> tf.keras.Model:
    """A simple baseline CNN suitable for beginners."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(filters=32, kernel_size=(3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(filters=64, kernel_size=(3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Conv2D(filters=128, kernel_size=(3, 3), padding="same", activation="relu"),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="baseline_cnn",
    )
    return model


def build_improved_cnn(
    input_shape: Tuple[int, int, int] = (32, 32, 3),
    num_classes: int = 10,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """A stronger CNN with augmentation, BatchNorm, and Dropout."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    if use_augmentation:
        augmentation = build_data_augmentation()
        x = augmentation(x)

    x = layers.Conv2D(32, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(32, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2D(64, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Conv2D(128, (3, 3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="improved_cnn")


def build_transfer_cnn(
    input_shape: Tuple[int, int, int] = (32, 32, 3),
    num_classes: int = 10,
    train_backbone: bool = False,
    use_augmentation: bool = True,
) -> tf.keras.Model:
    """Transfer-learning model using EfficientNetV2B0 backbone."""
    inputs = layers.Input(shape=input_shape)
    x = inputs

    if use_augmentation:
        x = build_data_augmentation()(x)

    x = layers.Resizing(96, 96)(x)

    backbone = tf.keras.applications.EfficientNetV2B0(
        include_top=False,
        weights="imagenet",
        input_shape=(96, 96, 3),
    )
    backbone.trainable = train_backbone

    x = backbone(x, training=train_backbone)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name="transfer_cnn")


def save_history(history: tf.keras.callbacks.History, output_path: Path | str) -> None:
    """Persist training history as JSON."""
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(history.history, f, indent=2)


def load_history(history_path: Path | str) -> Dict[str, List[float]]:
    """Load training history from JSON."""
    with open(history_path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_training_curves(history: Dict[str, List[float]], output_dir: Path | str) -> None:
    """Plot training/validation accuracy and loss curves."""
    output_dir = ensure_dir(output_dir)
    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.get("accuracy", []), label="Train Accuracy")
    plt.plot(epochs, history.get("val_accuracy", []), label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training vs Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.get("loss", []), label="Train Loss")
    plt.plot(epochs, history.get("val_loss", []), label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
    normalize: str | None = None,
    output_path: Path | str = "outputs/confusion_matrix.png",
) -> None:
    """Generate and save a confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred, normalize=normalize)
    fig, ax = plt.subplots(figsize=(9, 7))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, values_format=".2f" if normalize else "d", colorbar=False)
    plt.title("Confusion Matrix" + (" (Normalized)" if normalize else ""))
    plt.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_confusion_matrix_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] = CLASS_NAMES,
    output_path: Path | str = "outputs/confusion_matrix_heatmap.png",
) -> None:
    """Generate and save confusion matrix as seaborn heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix Heatmap")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
