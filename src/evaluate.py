"""Evaluate a trained CIFAR-10 model and generate diagnostics."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report
from tensorflow.keras.models import load_model

from src.utils import (
    CLASS_NAMES,
    ensure_dir,
    load_cifar10_dataset,
    preprocess_images,
    preprocess_labels,
    save_confusion_matrix_heatmap,
    save_confusion_matrix_plot,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained CIFAR-10 model.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to saved Keras model file.")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory to save evaluation artifacts.")
    parser.add_argument("--max-errors", type=int, default=25, help="Max misclassified samples to visualize.")
    return parser.parse_args()


def plot_misclassified_samples(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    max_samples: int = 25,
) -> None:
    """Plot a grid of misclassified images to support error analysis."""
    wrong_indices = np.where(y_true != y_pred)[0]
    if len(wrong_indices) == 0:
        print("No misclassifications found.")
        return

    chosen = wrong_indices[:max_samples]
    n_cols = 5
    n_rows = int(np.ceil(len(chosen) / n_cols))
    plt.figure(figsize=(n_cols * 3, n_rows * 2.8))

    for i, idx in enumerate(chosen):
        plt.subplot(n_rows, n_cols, i + 1)
        plt.imshow(x_test[idx])
        plt.title(f"T: {CLASS_NAMES[int(y_true[idx])]}\nP: {CLASS_NAMES[int(y_pred[idx])]}", fontsize=9)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(Path(args.output_dir))

    # Load and preprocess dataset
    (_, _), (x_test, y_test) = load_cifar10_dataset()
    x_test_processed = preprocess_images(x_test)
    y_test_processed = preprocess_labels(y_test)

    # Load model and evaluate
    model = load_model(args.model_path)
    loss, accuracy = model.evaluate(x_test_processed, y_test_processed, verbose=0)
    print(f"Test Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")

    # Predict classes
    probabilities = model.predict(x_test_processed, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    # Classification report
    report = classification_report(y_test_processed, y_pred, target_names=CLASS_NAMES, digits=4)
    print("\nClassification Report:")
    print(report)

    report_path = output_dir / "classification_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    # Confusion matrices
    save_confusion_matrix_plot(
        y_true=y_test_processed,
        y_pred=y_pred,
        class_names=CLASS_NAMES,
        normalize=None,
        output_path=output_dir / "confusion_matrix.png",
    )
    save_confusion_matrix_plot(
        y_true=y_test_processed,
        y_pred=y_pred,
        class_names=CLASS_NAMES,
        normalize="true",
        output_path=output_dir / "confusion_matrix_normalized.png",
    )
    save_confusion_matrix_heatmap(
        y_true=y_test_processed,
        y_pred=y_pred,
        class_names=CLASS_NAMES,
        output_path=output_dir / "confusion_matrix_heatmap.png",
    )

    # Error analysis
    plot_misclassified_samples(
        x_test=x_test,
        y_true=y_test_processed,
        y_pred=y_pred,
        output_path=output_dir / "misclassified_samples.png",
        max_samples=args.max_errors,
    )

    print(f"\nEvaluation artifacts saved to: {output_dir}")


if __name__ == "__main__":
    main()
