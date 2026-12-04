"""Local-only pretrained multi-view feature experiment for STAT440 kiln AUC.

Run from repository root. Never uploads images or labels. ImageNet weights
may be downloaded by Keras, as permitted by the project rules.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def read_image(path):
    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, (256, 256))


def features(paths, backbone, views, batch_size):
    dataset = tf.data.Dataset.from_tensor_slices([str(p) for p in paths])
    dataset = dataset.map(read_image, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    chunks = []
    for images in dataset:
        outputs = []
        for flip, rotation in views:
            x = tf.image.flip_left_right(images) if flip else images
            x = tf.image.rot90(x, rotation)
            # Backbones include their own pixel preprocessing.
            z = backbone(x, training=False)
            outputs.append(tf.concat([tf.reduce_mean(z, axis=(1, 2)),
                                      tf.reduce_max(z, axis=(1, 2))], axis=1))
        chunks.append(tf.reduce_mean(tf.stack(outputs), axis=0).numpy())
    return np.concatenate(chunks)


def rank(scores):
    return pd.Series(scores).rank(method="average", pct=True).to_numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/multiview"))
    parser.add_argument("--backbones", nargs="+", choices=["efficientnetb0", "efficientnetv2b0"],
                        default=["efficientnetb0", "efficientnetv2b0"])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--views", type=int, choices=[4, 8], default=8)
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(42)
    args.output.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(args.data / "train/data.csv", dtype={"index": str})
    if len(labels) != 1617 or labels['index'].duplicated().any() or set(labels.label) != {0, 1}:
        raise ValueError("Expected 1,617 uniquely indexed binary labeled training images")
    train_paths = [args.data / "train" / f"{i}.png" for i in labels['index']]
    test_paths = sorted((args.data / "test").glob("*.png"))
    if len(test_paths) != 724 or not all(p.is_file() for p in train_paths):
        raise ValueError("Expected 1,617 training and 724 testing PNG images")
    if set(labels['index']) & {p.stem for p in test_paths}:
        raise ValueError("Train/test identifiers overlap")
    y = labels.label.to_numpy()
    tr, va = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
    views = [(flip, rotation) for flip in range(args.views // 4) for rotation in range(4)]
    factories = {"efficientnetb0": tf.keras.applications.EfficientNetB0,
                 "efficientnetv2b0": tf.keras.applications.EfficientNetV2B0}
    validation, testing, metrics = [], [], {}
    for name in args.backbones:
        print(f"Extracting {name}: {args.views} views per image", flush=True)
        backbone = factories[name](weights="imagenet", include_top=False, input_shape=(256, 256, 3))
        x = features(train_paths, backbone, views, args.batch_size)
        test_x = features(test_paths, backbone, views, args.batch_size)
        del backbone
        tf.keras.backend.clear_session()
        models = {
            "logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=3000)),
            "rbf_svm": lambda: make_pipeline(StandardScaler(), SVC(C=2, gamma="scale")),
        }
        for kind, factory in models.items():
            model = factory().fit(x[tr], y[tr])
            predict = lambda m, a: m.decision_function(a)
            val_scores = predict(model, x[va])
            key = f"{name}_{kind}"
            metrics[key] = float(roc_auc_score(y[va], val_scores))
            validation.append(rank(val_scores))
            # Refit using all labeled data after holdout evaluation.
            model = factory().fit(x, y)
            testing.append(rank(predict(model, test_x)))
            print(f"{key}: validation AUC {metrics[key]:.4f}", flush=True)
    metrics["equal_rank_ensemble"] = float(roc_auc_score(y[va], np.mean(validation, axis=0)))
    metrics["transformed_validation_percent"] = 200 * (metrics["equal_rank_ensemble"] - .5)
    prediction = np.mean(testing, axis=0)
    submission = pd.DataFrame({"index": [p.stem for p in test_paths], "score": prediction})
    submission.to_csv(args.output / "submission.csv", index=False)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))
    print(f"Submission saved to {args.output / 'submission.csv'}")


if __name__ == "__main__":
    main()
