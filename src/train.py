"""Train a CIFAR-10 CNN model using TensorFlow/Keras."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import callbacks, losses, optimizers

from src.utils import (
    CLASS_NAMES,
    build_baseline_cnn,
    build_improved_cnn,
    build_transfer_cnn,
    ensure_dir,
    load_cifar10_dataset,
    plot_sample_images,
    plot_training_curves,
    preprocess_images,
    preprocess_labels,
    save_history,
)



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN for CIFAR-10 classification.")
    parser.add_argument("--model-type", type=str, default="transfer", choices=["baseline", "improved", "transfer"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--validation-split", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--model-dir", type=str, default="models")
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tf.keras.utils.set_random_seed(args.seed)

    model_dir = ensure_dir(Path(args.model_dir))
    output_dir = ensure_dir(Path(args.output_dir))

    # 1) Load dataset (exact method is used inside this helper)
    (x_train, y_train), (x_test, y_test) = load_cifar10_dataset()

    # 2) Preprocess
    x_train = preprocess_images(x_train)
    x_test = preprocess_images(x_test)
    y_train = preprocess_labels(y_train)
    y_test = preprocess_labels(y_test)

    # Save sample images for quick dataset sanity-check
    plot_sample_images(x_train, y_train, class_names=CLASS_NAMES, save_path=output_dir / "sample_images.png")

    # 3) Build model
    if args.model_type == "baseline":
        model = build_baseline_cnn()
    elif args.model_type == "improved":
        model = build_improved_cnn(use_augmentation=True)
    else:
        model = build_transfer_cnn(train_backbone=False, use_augmentation=True)

    # 4) Compile model
    model.compile(
        optimizer=optimizers.Adam(learning_rate=args.learning_rate),
        loss=losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )

    # 5) Configure callbacks
    checkpoint_path = model_dir / f"{args.model_type}_best.keras"
    cbs = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # 6) Train
    history = model.fit(
        x_train,
        y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        callbacks=cbs,
        verbose=1,
    )

    # 7) Evaluate on test set
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # 8) Persist artifacts
    final_model_path = model_dir / f"{args.model_type}_final.keras"
    model.save(final_model_path)
    save_history(history, output_dir / f"{args.model_type}_history.json")
    plot_training_curves(history.history, output_dir)

    # Save metadata that can be used by downstream scripts
    metadata = {
        "model_type": args.model_type,
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "validation_split": args.validation_split,
        "learning_rate": args.learning_rate,
        "early_stopping_patience": args.patience,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "class_names": CLASS_NAMES,
    }
    with open(output_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Best checkpoint: {checkpoint_path}")
    print(f"Final model: {final_model_path}")
    print(f"Training artifacts: {output_dir}")


if __name__ == "__main__":
    main()
