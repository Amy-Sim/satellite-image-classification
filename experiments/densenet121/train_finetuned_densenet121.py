"""DenseNet121 experiment from notebook 13. Run from the local data workspace."""

import argparse
from pathlib import Path
import json
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--size", type=int, choices=(224, 256), default=224)
parser.add_argument("--batch-size", type=int, choices=(8, 16, 32), default=8)
parser.add_argument("--fine-lr", type=float, default=2e-5)
parser.add_argument("--unfreeze-blocks", type=int, choices=(1, 2), default=1)
parser.add_argument("--output-dir", type=Path)
args = parser.parse_args()
if not math.isfinite(args.fine_lr) or args.fine_lr <= 0:
    parser.error("--fine-lr must be finite and positive")

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = Path.cwd().resolve()
DATA = ROOT / "data"
OUTPUT = args.output_dir or ROOT / "results/densenet121_finetuning"
OUTPUT.mkdir(parents=True, exist_ok=True)
SEED = 42
SIZE = args.size
BATCH_SIZE = args.batch_size
HEAD_EPOCHS = 3
FINE_EPOCHS = 6
HEAD_LR = 1e-3
FINE_LR = args.fine_lr
keras.utils.set_random_seed(SEED)

labels = pd.read_csv(DATA / "train/data.csv", dtype={"index": str})
assert len(labels) == 1617 and labels["index"].is_unique and set(labels["label"]) == {0, 1}
paths = np.array([str(DATA / "train" / f"{i}.png") for i in labels["index"]])
y = labels["label"].to_numpy(dtype=np.float32)
assert all(Path(p).is_file() for p in paths)
test_paths = sorted((DATA / "test").glob("*.png"))
assert len(test_paths) == 724 and not set(labels["index"]) & {p.stem for p in test_paths}
split_dir = ROOT / "configs/splits"
if (split_dir / "train.csv").is_file() and (split_dir / "val.csv").is_file():
    lookup = {k: i for i, k in enumerate(labels["index"])}
    tr = np.array([lookup[k] for k in pd.read_csv(split_dir / "train.csv", dtype={"index": str})["index"]])
    va = np.array([lookup[k] for k in pd.read_csv(split_dir / "val.csv", dtype={"index": str})["index"]])
else:
    tr, va = train_test_split(np.arange(len(y)), test_size=.2, random_state=SEED, stratify=y)
assert len(tr) == 1293 and len(va) == 324
assert len(set(tr) | set(va)) == len(y) and not set(tr) & set(va)
print("Train:", len(tr), "Validation:", len(va), "Test:", len(test_paths))
print("GPU:", tf.config.list_physical_devices("GPU"))

def read_image(path):
    x = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(x, (SIZE, SIZE))

def preprocess(x):
    return tf.keras.applications.densenet.preprocess_input(x)

def training_example(path, label):
    x = read_image(path)
    x = tf.image.random_flip_left_right(x)
    x = tf.image.rot90(x, tf.random.uniform((), 0, 4, dtype=tf.int32))
    return preprocess(x), label

def validation_example(path, label):
    return preprocess(read_image(path)), label

def dataset(indices, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths[indices], y[indices]))
    if training:
        ds = ds.shuffle(len(indices), seed=SEED, reshuffle_each_iteration=True)
        ds = ds.map(training_example, num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(validation_example, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(1)

train_ds = dataset(tr, training=True)
val_ds = dataset(va)
images, targets = next(iter(train_ds))
print("Batch:", images.shape, targets.shape)

def build_model():
    backbone = keras.applications.DenseNet121(
        weights="imagenet", include_top=False, input_shape=(SIZE, SIZE, 3))
    backbone.trainable = False
    inputs = keras.Input(shape=(SIZE, SIZE, 3))
    # Inference mode keeps batch-normalization statistics fixed.
    maps = backbone(inputs, training=False)
    x = layers.Concatenate()([layers.GlobalAveragePooling2D()(maps),
                              layers.GlobalMaxPooling2D()(maps)])
    x = layers.Dropout(.30)(x)
    outputs = layers.Dense(1, activation="sigmoid",
                           kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    return keras.Model(inputs, outputs), backbone

def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="binary_crossentropy",
                  metrics=[keras.metrics.AUC(name="auc", num_thresholds=1000)])

def trainable_count(model):
    return int(sum(np.prod(w.shape) for w in model.trainable_weights))

model, backbone = build_model()
compile_model(model, HEAD_LR)
print("Trainable parameters (head only):", trainable_count(model))

def callbacks(filename):
    return [
        keras.callbacks.ModelCheckpoint(str(OUTPUT / filename), monitor="val_auc",
                                        mode="max", save_best_only=True, save_weights_only=True),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=2,
                                      restore_best_weights=True),
    ]

head_history = model.fit(train_ds, validation_data=val_ds, epochs=HEAD_EPOCHS,
                         callbacks=callbacks("head_best.weights.h5"), verbose=1)
model.load_weights(OUTPUT / "head_best.weights.h5")
head_auc = roc_auc_score(y[va], model.predict(val_ds, verbose=0).ravel())
print("Head-only validation AUC:", head_auc)

def unfreeze_last_blocks(backbone):
    prefixes = ("conv5_block",)
    if args.unfreeze_blocks == 2:
        prefixes += ("conv4_block",)
    backbone.trainable = True
    for layer in backbone.layers:
        layer.trainable = (layer.name.startswith(prefixes) and
                           not isinstance(layer, layers.BatchNormalization))
    assert any(layer.trainable and isinstance(layer, layers.Conv2D)
               for layer in backbone.layers)

unfreeze_last_blocks(backbone)
compile_model(model, FINE_LR)
print("Trainable parameters (fine-tuning):", trainable_count(model))
print("Trainable convolution layers:", sum(layer.trainable and isinstance(layer, layers.Conv2D) for layer in backbone.layers))

fine_history = model.fit(train_ds, validation_data=val_ds, epochs=FINE_EPOCHS,
                         callbacks=callbacks("fine_best.weights.h5"), verbose=1)
model.load_weights(OUTPUT / "fine_best.weights.h5")
fine_auc = roc_auc_score(y[va], model.predict(val_ds, verbose=0).ravel())
print("Fine-tuned validation AUC:", fine_auc)

selected = "fine" if fine_auc >= head_auc else "head"
model.load_weights(OUTPUT / f"{selected}_best.weights.h5")
print("Selected:", selected)

def predict_tta(model, image_paths):
    ds = tf.data.Dataset.from_tensor_slices([str(p) for p in image_paths])
    ds = ds.map(read_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(1)
    chunks = []
    total = len(image_paths)
    done = 0
    for batch in ds:
        scores = []
        for flip in (False, True):
            x = tf.image.flip_left_right(batch) if flip else batch
            for r in range(4):
                scores.append(model(preprocess(tf.image.rot90(x, r)), training=False).numpy().ravel())
        chunks.append(np.mean(scores, axis=0))
        done += len(batch)
        if done % (BATCH_SIZE * 10) == 0 or done == total:
            print(f"TTA: {done}/{total}", flush=True)
    return np.concatenate(chunks)

val_tta = predict_tta(model, paths[va])
val_tta_auc = roc_auc_score(y[va], val_tta)
print("Validation AUC with TTA:", val_tta_auc)

test_scores = predict_tta(model, test_paths)
all_scores = predict_tta(model, paths)
assert np.isfinite(test_scores).all() and np.isfinite(all_scores).all()
submission = pd.DataFrame({"index": [p.stem for p in test_paths], "score": test_scores})
assert len(submission) == 724 and submission["index"].is_unique
assert submission["index"].is_monotonic_increasing and submission["score"].between(0, 1).all()
submission.to_csv(OUTPUT / "densenet121_finetuned_tta.csv", index=False)

metrics = {
    "selected_stage": selected,
    "head_validation_auc": float(head_auc),
    "fine_validation_auc": float(fine_auc),
    "validation_tta_auc": float(val_tta_auc),
    "fitting_subset_auc": float(roc_auc_score(y[tr], all_scores[tr])),
    "training_auc": float(roc_auc_score(y, all_scores)),
    "image_size": SIZE,
    "batch_size": BATCH_SIZE,
    "unfrozen_dense_blocks": args.unfreeze_blocks,
    "head_lr": HEAD_LR,
    "fine_lr": FINE_LR,
    "head_epochs": len(head_history.history["loss"]),
    "fine_epochs": len(fine_history.history["loss"]),
    "tta_views": 8,
}
(OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(pd.Series(metrics).to_frame("Value"))
print("Submit:", OUTPUT / "densenet121_finetuned_tta.csv")

public_score = None  # Replace with the leaderboard percentage.
if public_score is not None:
    public_auc = .5 + public_score / 200
    gap = metrics["training_auc"] - public_auc
    print(pd.DataFrame([{"training_auc": metrics["training_auc"],
                           "public_score_percent": public_score,
                           "public_auc": public_auc,
                           "generalization_gap": gap}]))
else:
    print("Enter the public score after submission.")
