"""DenseNet121 experiment from notebook 06. Run from the local data workspace."""

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras

# Use the same random seed across experiments.
keras.utils.set_random_seed(42)

PROJECT_ROOT = Path.cwd().resolve()

# Check the environment.
print("Project root:", PROJECT_ROOT)
print("TensorFlow version:", tf.__version__)
print("Available GPUs:", tf.config.list_physical_devices("GPU"))

# Verify the saved train/validation split files.
train_path = PROJECT_ROOT / "configs/splits/train.csv"
val_path = PROJECT_ROOT / "configs/splits/val.csv"

assert train_path.exists(), "Training split not found."
assert val_path.exists(), "Validation split not found."

print("Training split found:", train_path.exists())
print("Validation split found:", val_path.exists())

from tensorflow.keras.applications import DenseNet121

# Load DenseNet121 with pretrained ImageNet weights.
base_model = DenseNet121(
    weights="imagenet",
    include_top=False,
    input_shape=(160, 160, 3),
    pooling="avg"
)

# Freeze all pretrained layers.
base_model.trainable = False

# Check feature dimensions and parameter counts.
print("Feature output shape:", base_model.output_shape)
print("Total parameters:", base_model.count_params())
print("Trainable weights:", len(base_model.trainable_weights))

import time
from PIL import Image
from tensorflow.keras.applications.densenet import preprocess_input

# Load the same training split used in previous experiments.
train_df = pd.read_csv(
    PROJECT_ROOT / "configs/splits/train.csv"
)

# Directory containing labeled satellite images.
image_dir = PROJECT_ROOT / "data/train"

# Select 32 training images for the benchmark.
sample_df = train_df.head(32)


def prepare_image(image_id):
    """Load and preprocess one satellite image for DenseNet121."""

    image_path = image_dir / f"{image_id}.png"

    with Image.open(image_path) as img:
        # Ensure the image has three RGB channels.
        img = img.convert("RGB")

        # Resize to the model's input resolution.
        img = img.resize(
            (160, 160),
            Image.Resampling.BILINEAR
        )

        # Convert pixels to float32 before preprocessing.
        image = np.asarray(img, dtype=np.float32)

    # Apply DenseNet121-specific ImageNet normalization.
    return preprocess_input(image)


# Load and preprocess the benchmark images.
X_sample = np.stack([
    prepare_image(image_id)
    for image_id in sample_df["index"]
])

# Measure feature extraction time.
start_time = time.perf_counter()

sample_features = base_model.predict(
    X_sample,
    batch_size=8,
    verbose=0
)

elapsed_time = time.perf_counter() - start_time

# Estimate the time for all labeled images.
estimated_seconds = elapsed_time / 32 * 1617

print("Input shape:", X_sample.shape)
print("Feature shape:", sample_features.shape)
print(f"Extraction time for 32 images: {elapsed_time:.2f} seconds")
print(f"Estimated time for 1,617 images: {estimated_seconds / 60:.2f} minutes")

# Load the existing training and validation splits.
train_df = pd.read_csv(
    PROJECT_ROOT / "configs/splits/train.csv"
)

val_df = pd.read_csv(
    PROJECT_ROOT / "configs/splits/val.csv"
)

# Verify split sizes.
assert len(train_df) == 1293
assert len(val_df) == 324


def extract_features(split_df, batch_size=8):
    """Extract DenseNet121 features from a labeled image split."""

    all_features = []

    for start in range(0, len(split_df), batch_size):
        batch_df = split_df.iloc[start:start + batch_size]

        # Load and preprocess images using the function from Step 4.
        images = np.stack([
            prepare_image(image_id)
            for image_id in batch_df["index"]
        ])

        # The backbone is frozen; no training or gradient updates occur.
        features = base_model(images, training=False).numpy()

        all_features.append(features)

    return np.concatenate(all_features, axis=0)


# Extract features from both splits.
start_time = time.perf_counter()

X_train_features = extract_features(train_df)
X_val_features = extract_features(val_df)

extraction_seconds = time.perf_counter() - start_time

# Extract labels in the same order as their corresponding features.
y_train = train_df["label"].to_numpy(dtype=np.int32)
y_val = val_df["label"].to_numpy(dtype=np.int32)

# Validate dimensions and label alignment.
assert X_train_features.shape == (1293, 1024)
assert X_val_features.shape == (324, 1024)
assert len(y_train) == len(X_train_features)
assert len(y_val) == len(X_val_features)

# Save arrays locally for reproducibility.
feature_dir = PROJECT_ROOT / "results/densenet121_features"
feature_dir.mkdir(parents=True, exist_ok=True)

np.save(feature_dir / "X_train.npy", X_train_features)
np.save(feature_dir / "X_val.npy", X_val_features)
np.save(feature_dir / "y_train.npy", y_train)
np.save(feature_dir / "y_val.npy", y_val)

print("Training features:", X_train_features.shape)
print("Validation features:", X_val_features.shape)
print("Training labels:", y_train.shape)
print("Validation labels:", y_val.shape)
print(f"Total extraction time: {extraction_seconds / 60:.2f} minutes")
print("Saved features to:", feature_dir)

from tensorflow.keras import layers

# Reproducible initialization.
keras.utils.set_random_seed(42)

# Build a lightweight binary classifier.
classifier = keras.Sequential([
    keras.Input(shape=(1024,)),
    layers.Dense(1, activation="sigmoid")
])

# Use the same training configuration as previous experiments.
classifier.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy"
)

# Stop training when validation loss stops improving.
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# Train using cached DenseNet121 features.
history = classifier.fit(
    X_train_features,
    y_train,
    validation_data=(X_val_features, y_val),
    epochs=30,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

# Summarize training.
best_epoch = int(np.argmin(history.history["val_loss"]) + 1)
best_val_loss = float(min(history.history["val_loss"]))

print("Epochs completed:", len(history.history["loss"]))
print("Best epoch:", best_epoch)
print(f"Best validation loss: {best_val_loss:.4f}")

import matplotlib.pyplot as plt

# Get the recorded losses.
train_loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs = range(1, len(train_loss) + 1)

# Create the loss plot.
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(epochs, train_loss, label="Training Loss")
ax.plot(epochs, val_loss, label="Validation Loss")

# Mark the epoch with the lowest validation loss.
ax.axvline(
    best_epoch,
    color="gray",
    linestyle="--",
    label=f"Best Epoch ({best_epoch})"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Binary Cross-Entropy Loss")
ax.set_title("DenseNet121: Training and Validation Loss")
ax.legend()
ax.grid(alpha=0.3)

# Save before displaying the figure.
figure_path = PROJECT_ROOT / "assets/densenet121_loss.png"
figure_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(figure_path, dpi=200, bbox_inches="tight")

plt.close(fig)

print("Saved:", figure_path)

from sklearn.metrics import roc_auc_score, roc_curve

# Predict class-1 probabilities using the restored best weights.
val_probabilities = classifier.predict(
    X_val_features,
    batch_size=32,
    verbose=0
).ravel()

# Calculate ROC-AUC.
densenet_auc = roc_auc_score(y_val, val_probabilities)

print(f"DenseNet121 Validation ROC-AUC: {densenet_auc:.4f}")

# Calculate the ROC curve.
fpr, tpr, thresholds = roc_curve(y_val, val_probabilities)

# Plot the ROC curve.
fig, ax = plt.subplots(figsize=(7, 6))

ax.plot(
    fpr,
    tpr,
    label=f"DenseNet121 (AUC = {densenet_auc:.4f})"
)

ax.plot([0, 1], [0, 1], linestyle="--", color="gray")

ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("DenseNet121: Validation ROC Curve")
ax.legend(loc="lower right")
ax.grid(alpha=0.3)

# Save the figure before displaying it.
figure_path = PROJECT_ROOT / "assets/densenet121_roc.png"

fig.savefig(figure_path, dpi=200, bbox_inches="tight")

plt.close(fig)

print("Saved:", figure_path)

# Locate and sort the 724 test images by their numerical identifiers.
test_dir = PROJECT_ROOT / "data/test"

test_paths = sorted(
    test_dir.glob("*.png"),
    key=lambda path: int(path.stem[1:])
)

assert len(test_paths) == 724, "Expected 724 test images."

# Extract DenseNet121 features in small batches.
test_features = []

start_time = time.perf_counter()

for start in range(0, len(test_paths), 8):
    batch_paths = test_paths[start:start + 8]

    images = []

    for path in batch_paths:
        # Load the test image from its actual location.
        with Image.open(path) as img:
            img = img.convert("RGB")
            img = img.resize(
                (160, 160),
                Image.Resampling.BILINEAR
            )

            image = np.asarray(img, dtype=np.float32)

        # Apply DenseNet121-specific preprocessing.
        image = preprocess_input(image)

        images.append(image)

    images = np.stack(images)

    # Extract features without updating the pretrained backbone.
    features = base_model(images, training=False).numpy()

    test_features.append(features)

# Combine all test features into one array.
X_test_features = np.concatenate(test_features, axis=0)

# Predict the probability of class 1 (zigzag kiln).
test_probabilities = classifier.predict(
    X_test_features,
    batch_size=32,
    verbose=0
).ravel()

# Build the competition submission.
submission = pd.DataFrame({
    "index": [path.stem for path in test_paths],
    "score": test_probabilities
})

# Validate the submission format and predictions.
assert X_test_features.shape == (724, 1024)
assert submission.shape == (724, 2)
assert submission.columns.tolist() == ["index", "score"]
assert submission["index"].is_unique
assert submission["index"].tolist() == [path.stem for path in test_paths]
assert np.isfinite(submission["score"]).all()
assert submission["score"].between(0, 1).all()

# Save the CSV file.
submission_path = (
    PROJECT_ROOT / "results/densenet121_submission.csv"
)

submission_path.parent.mkdir(parents=True, exist_ok=True)
submission.to_csv(submission_path, index=False)

elapsed_seconds = time.perf_counter() - start_time

print("Test feature shape:", X_test_features.shape)
print("Submission shape:", submission.shape)
print(f"Prediction pipeline time: {elapsed_seconds / 60:.2f} minutes")
print("Saved:", submission_path)

print(submission.head())

import json

# Create the results directory if necessary.
results_dir = PROJECT_ROOT / "results"
results_dir.mkdir(parents=True, exist_ok=True)

# Save the trained classification head.
model_path = results_dir / "densenet121_classifier.keras"
classifier.save(model_path)

# Record the experiment configuration and results.
metrics = {
    "model": "DenseNet121 Feature Extraction",
    "pretrained_weights": "imagenet",
    "input_size": [160, 160, 3],
    "feature_dimension": 1024,
    "backbone_frozen": True,
    "preprocessing": "tensorflow.keras.applications.densenet.preprocess_input",
    "training_images": len(y_train),
    "validation_images": len(y_val),
    "test_images": len(test_paths),
    "feature_extraction_batch_size": 8,
    "classifier_batch_size": 32,
    "learning_rate": 0.001,
    "maximum_epochs": 30,
    "epochs_completed": len(history.history["loss"]),
    "best_epoch": int(np.argmin(history.history["val_loss"]) + 1),
    "best_validation_loss": float(min(history.history["val_loss"])),
    "validation_roc_auc": float(densenet_auc),
    "trainable_classifier_parameters": 1025,
    "labeled_feature_extraction_minutes": 2.41,
    "public_leaderboard_score_percent": None
}

# Save the experiment metrics as JSON.
metrics_path = results_dir / "densenet121_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("Saved classifier:", model_path)
print("Saved metrics:", metrics_path)
