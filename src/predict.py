"""Run single-image inference with a trained CIFAR-10 model."""

from __future__ import annotations

import argparse

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img

from src.utils import CLASS_NAMES



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict CIFAR-10 class for a custom image.")
    parser.add_argument("--model-path", type=str, required=True, help="Path to trained .keras model file.")
    parser.add_argument("--image-path", type=str, required=True, help="Path to input image.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of top predictions to print.")
    return parser.parse_args()


def load_and_preprocess_image(image_path: str) -> np.ndarray:
    """Load image, resize to 32x32, and normalize to [0, 1]."""
    image = load_img(image_path, target_size=(32, 32))
    image_array = img_to_array(image).astype("float32") / 255.0
    image_array = np.expand_dims(image_array, axis=0)
    return image_array


def main() -> None:
    args = parse_args()
    model = load_model(args.model_path)
    image = load_and_preprocess_image(args.image_path)

    probs = model.predict(image, verbose=0)[0]
    top_indices = np.argsort(probs)[::-1][: args.top_k]

    print("Top predictions:")
    for idx in top_indices:
        print(f"- {CLASS_NAMES[idx]}: {probs[idx] * 100:.2f}%")

    pred_class = CLASS_NAMES[int(np.argmax(probs))]
    confidence = float(np.max(probs) * 100)
    print(f"\nPredicted class: {pred_class}")
    print(f"Confidence: {confidence:.2f}%")


if __name__ == "__main__":
    main()
