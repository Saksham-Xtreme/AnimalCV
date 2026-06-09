# CIFAR-10 CNN Image Classifier (TensorFlow/Keras)
This is a complete, beginner-friendly but industry-structured Computer Vision project for **image classification** using a **Convolutional Neural Network (CNN)** on **CIFAR-10**.

## 1) Project Overview
### Problem Statement
Classify small color images (32x32) into one of 10 object categories from CIFAR-10.
### Goal of the Project
Build an end-to-end ML workflow: load data, preprocess, design CNN, train, evaluate, visualize results, save model, and perform custom inference.
### Expected Output
- A trained CNN saved in `models/`
- Training/evaluation artifacts in `outputs/`
- Scripts for training, evaluation, and prediction in `src/`
### Real-world Applications
- Animal/object recognition in mobile apps
- Content moderation and tagging
- Smart camera preprocessing pipelines

## 2) Environment Setup
### Create virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```
### Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```
### Library purpose
- `tensorflow`: deep learning framework and Keras API
- `numpy`: array operations and preprocessing
- `matplotlib`, `seaborn`: visualization and diagnostics
- `scikit-learn`: classification report and confusion matrix metrics
- `pillow`: image loading for custom predictions

## 3) Project Folder Structure
```text
animalRecogination/
│
├── data/                # Placeholder for custom/raw data if extended later
├── models/              # Saved trained model files (.keras)
├── outputs/             # Plots, reports, training history, error analysis
├── notebooks/           # Optional exploratory notebooks
├── src/
│   ├── __init__.py
│   ├── train.py         # Training pipeline
│   ├── evaluate.py      # Evaluation + confusion matrix + error analysis
│   ├── predict.py       # Inference on custom image
│   └── utils.py         # Shared utilities and model builders
├── requirements.txt
├── .gitignore
└── README.md
```

## 4) Dataset Exploration
We load CIFAR-10 exactly as required:
```python
from tensorflow.keras.datasets import cifar10

(x_train, y_train), (x_test, y_test) = cifar10.load_data()
```
Expected shapes:
- `x_train`: `(50000, 32, 32, 3)`
- `y_train`: `(50000, 1)`
- `x_test`: `(10000, 32, 32, 3)`
- `y_test`: `(10000, 1)`

CIFAR-10 classes:
`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`

Why split train/test:
- Train set teaches model patterns
- Test set simulates unseen real-world data

## 5) Data Preprocessing
- **Normalization**: convert pixels from `[0,255]` to `[0,1]`
  - Why: stabilizes gradients and speeds training
- **Label handling**: convert `(N,1)` to `(N,)` using `squeeze()`
  - Why: required for sparse classification APIs

## 6) CNN Fundamentals (Intuitive)
- **Convolution Layer**: scans local patches with learnable filters
- **Filters/Kernels**: small matrices (e.g., 3x3) that detect edges/textures
- **Feature Maps**: outputs of filters highlighting detected patterns
- **ReLU**: replaces negative values with 0; adds non-linearity
- **Max Pooling**: down-samples by taking max in local windows
- **Flatten**: converts 2D feature maps into 1D vector
- **Dense Layer**: combines learned features for decision making
- **Softmax**: converts logits into class probabilities summing to 1

Text diagram:
`Image -> Conv -> ReLU -> Pool -> Conv -> ReLU -> Pool -> Flatten -> Dense -> Softmax`

## 7) CNN Architecture Design
### Baseline CNN (`build_baseline_cnn`)
- `Conv2D(32, 3x3, same, relu)` -> low-level features
- `MaxPool(2x2)` -> reduce spatial size
- `Conv2D(64, 3x3, same, relu)` -> richer patterns
- `MaxPool(2x2)`
- `Conv2D(128, 3x3, same, relu)` -> high-level features
- `Flatten` -> vector form
- `Dense(128, relu)` -> learned combination
- `Dense(10, softmax)` -> 10-class probability output

### Improved CNN (`build_improved_cnn`)
Adds:
- **Data augmentation** (`RandomFlip`, `RandomRotation`, `RandomZoom`)
- **Batch Normalization** after conv layers
- **Dropout** (0.25 to 0.5) to reduce overfitting
- Deeper feature extraction blocks

## 8) Model Implementation
Train script:
```bash
python src/train.py --model-type improved --epochs 30 --batch-size 64 --learning-rate 0.001
```
Compile parameters:
- `optimizer=Adam(learning_rate=...)`: adaptive gradient optimizer
- `loss=SparseCategoricalCrossentropy()`: multiclass loss for integer labels
- `metrics=["accuracy"]`: monitor correct prediction ratio

Training parameters:
- `epochs`: full passes over training data
- `batch_size`: samples per gradient update
- `validation_split`: fraction of training data for validation

## 9) Training Process
During each epoch:
1. Forward pass computes predictions
2. Loss computes prediction error
3. Backpropagation updates weights
4. Validation evaluates generalization

Typical pattern:
- Training loss decreases
- Training accuracy increases
- Validation metrics indicate overfitting/generalization quality

## 10) Model Evaluation
Run:
```bash
python src/evaluate.py --model-path models/improved_best.keras
```
Outputs:
- Test accuracy/loss
- `classification_report.txt`
- confusion matrix images

Metric definitions:
- **Accuracy**: overall correct predictions
- **Precision**: correct positives among predicted positives
- **Recall**: correct positives among actual positives
- **F1-score**: harmonic mean of precision and recall

## 11) Visualization
Generated artifacts in `outputs/`:
- `accuracy_curve.png`
- `loss_curve.png`
- `confusion_matrix.png`
- `confusion_matrix_normalized.png`
- `confusion_matrix_heatmap.png`
- `misclassified_samples.png`

Interpretation:
- Train/val curves diverging strongly -> overfitting
- Confusion matrix off-diagonal cells -> frequently confused classes
- Misclassified image grid -> concrete error patterns

## 12) Saving and Loading Models
Saving (in `train.py`):
```python
model.save("models/improved_final.keras")
```
Loading (in `evaluate.py`/`predict.py`):
```python
from tensorflow.keras.models import load_model
model = load_model("models/improved_best.keras")
```
Best practices:
- Save both `best` checkpoint and `final` model
- Track training metadata and history JSON

## 13) Custom Image Prediction
Run:
```bash
python src/predict.py --model-path models/improved_best.keras --image-path path/to/image.jpg --top-k 3
```
Steps:
1. Load image
2. Resize to 32x32 (CIFAR input size)
3. Normalize to `[0,1]`
4. Predict softmax probabilities
5. Print class + confidence

## 14) Error Analysis
`evaluate.py` identifies misclassified samples and saves a visualization:
- True label vs predicted label shown per image
- Helps diagnose ambiguous classes and data issues

## 15) Model Improvements Included
- **Dropout**: prevents co-adaptation
- **Data Augmentation**: improves robustness and generalization
- **Batch Normalization**: stabilizes and speeds training
- **Early Stopping**: avoids overtraining when validation stops improving

## 16) Final Project Assembly
This repository already includes complete source files:
- `src/train.py`
- `src/evaluate.py`
- `src/predict.py`
- `src/utils.py`
- `requirements.txt`
- `.gitignore`
- `README.md`

## Quick Start
1. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
2. Train
```bash
python src/train.py --model-type improved --epochs 30 --batch-size 64
```
3. Evaluate
```bash
python src/evaluate.py --model-path models/improved_best.keras
```
4. Predict on custom image
```bash
python src/predict.py --model-path models/improved_best.keras --image-path path/to/image.jpg
```
