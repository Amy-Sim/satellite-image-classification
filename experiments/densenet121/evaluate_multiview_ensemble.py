"""DenseNet121 experiment from notebook 12. Run from the local data workspace."""

from pathlib import Path
import hashlib
import json
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

ROOT = Path.cwd().resolve()
DATA = ROOT / "data"
OUTPUT = ROOT / "results/densenet_multiview"
CACHE = ROOT / "results/densenet121_features/multiview_cache"
OUTPUT.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)
VIEWS = 8
BATCH_SIZE = 8
tf.keras.utils.set_random_seed(42)
assert VIEWS in (4, 8)
views = [(flip, rotation) for flip in range(VIEWS // 4) for rotation in range(4)]
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

labels = pd.read_csv(DATA / "train/data.csv", dtype={"index": str})
train_paths = [DATA / "train" / f"{i}.png" for i in labels["index"]]
test_paths = sorted((DATA / "test").glob("*.png"))
y = labels["label"].to_numpy()
assert len(labels) == 1617 and labels["index"].is_unique
assert set(y) == {0, 1}
assert len(test_paths) == 724 and all(p.is_file() for p in train_paths)
assert not set(labels["index"]) & {p.stem for p in test_paths}
split_dir = ROOT / "configs/splits"
if (split_dir / "train.csv").exists() and (split_dir / "val.csv").exists():
    index_to_row = {k: i for i, k in enumerate(labels["index"])}
    tr = np.array([index_to_row[k] for k in pd.read_csv(split_dir / "train.csv", dtype={"index": str})["index"]])
    va = np.array([index_to_row[k] for k in pd.read_csv(split_dir / "val.csv", dtype={"index": str})["index"]])
else:
    tr, va = train_test_split(np.arange(len(y)), test_size=.2, random_state=42, stratify=y)
assert len(tr) == 1293 and len(va) == 324
assert len(set(tr) | set(va)) == len(y) and not set(tr) & set(va)
print(f"Training: {len(tr)}, validation: {len(va)}, testing: {len(test_paths)}")

def extract_cached(paths, backbone, name, split):
    signature = {
        "version": 2, "preprocess": "densenet_imagenet", "tf": tf.__version__, "keras": getattr(tf.keras, "__version__", "unknown"),
        "model": name, "weights": "imagenet", "views": views, "batch": BATCH_SIZE,
        "images": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths],
    }
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
    folder = CACHE / f"{name}_{split}_{key}"
    folder.mkdir(parents=True, exist_ok=True)
    starts = list(range(0, len(paths), BATCH_SIZE))
    missing = sum(not (folder / f"{s:05d}.npy").exists() for s in starts)
    print(f"{name} {split}: {missing}/{len(starts)} batches remaining", flush=True)
    chunks = []
    start_time = time.perf_counter()
    computed = 0
    for j, s in enumerate(starts):
        batch_paths = paths[s:s+BATCH_SIZE]
        target = folder / f"{s:05d}.npy"
        if target.exists():
            chunk = np.load(target, allow_pickle=False)
        else:
            images = tf.stack([tf.image.resize(tf.io.decode_png(tf.io.read_file(str(p)), channels=3), (256, 256)) for p in batch_paths])
            pooled = []
            for flip, rotation in views:
                x = tf.image.flip_left_right(images) if flip else images
                z = backbone(tf.keras.applications.densenet.preprocess_input(tf.image.rot90(x, rotation)), training=False)
                pooled.append(tf.concat([tf.reduce_mean(z, (1, 2)), tf.reduce_max(z, (1, 2))], axis=1))
            chunk = tf.reduce_mean(tf.stack(pooled), axis=0).numpy()
            temporary = target.with_suffix(".tmp")
            with temporary.open("wb") as f:
                np.save(f, chunk, allow_pickle=False)
            temporary.replace(target)
            computed += 1
        assert chunk.shape == (len(batch_paths), 2048) and np.isfinite(chunk).all()
        chunks.append(chunk)
        if j == 0 or (j+1) % 10 == 0 or j+1 == len(starts):
            eta = (time.perf_counter()-start_time)/max(computed, 1)*max(missing-computed, 0)/60
            print(f"{name} {split}: {j+1}/{len(starts)} batches | ETA ~ {eta:.1f} min", flush=True)
    return np.concatenate(chunks)

def extract_backbone(name, factory):
    backbone = factory(weights="imagenet", include_top=False, input_shape=(256, 256, 3))
    try:
        x = extract_cached(train_paths, backbone, name, "labeled")
        tx = extract_cached(test_paths, backbone, name, "test")
        return x, tx
    finally:
        del backbone
        tf.keras.backend.clear_session()

x_dense, test_dense = extract_backbone("densenet121", tf.keras.applications.DenseNet121)
assert x_dense.shape == (1617, 2048) and test_dense.shape == (724, 2048)
print(x_dense.shape, test_dense.shape)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
def tune_models(name, x):
    logistic = Pipeline([("scale", StandardScaler()), ("reduce", "passthrough"),
                         ("clf", LogisticRegression(max_iter=3000, random_state=42))])
    svm = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf"))])
    specs = {
        "logistic": (logistic, [
            {"reduce": ["passthrough"], "clf__C": [.0001, .001, .01, .1, 1]},
            {"reduce": [PCA(n_components=128, svd_solver="randomized", random_state=42)],
             "clf__C": [.001, .01, .1]}
        ]),
        "svm": (svm, {"clf__C": [.1, .5, 2, 10], "clf__gamma": ["scale", .0001]})
    }
    selected = {}
    for kind, (model, grid) in specs.items():
        key = f"{name}_{kind}"
        search = GridSearchCV(model, grid, scoring="roc_auc", cv=cv, n_jobs=1,
                              verbose=1, error_score="raise", refit=True)
        search.fit(x[tr], y[tr])
        pd.DataFrame(search.cv_results_).to_csv(OUTPUT / f"{key}_cv.csv", index=False)
        print(key, search.best_score_, search.best_params_)
        selected[key] = search.best_estimator_
    return selected

dense_models = tune_models("dense", x_dense)

def rank(s):
    return pd.Series(s).rank(method="average", pct=True).to_numpy()

def save_scores(name, scores):
    df = pd.DataFrame({"index": [p.stem for p in test_paths], "score": scores})
    assert len(df) == 724 and df["index"].is_unique and df["index"].is_monotonic_increasing
    assert np.isfinite(df["score"]).all() and df["score"].between(0, 1).all()
    df.to_csv(OUTPUT / f"{name}.csv", index=False)

predictions = {}
def evaluate(name, estimator, x, tx):
    val = rank(estimator.decision_function(x[va]))
    final = clone(estimator).fit(x, y)
    train = rank(final.decision_function(x))
    test = rank(final.decision_function(tx))
    predictions[name] = {"val": val, "train": train, "test": test}
    save_scores(name, test)
    print(name, "validation AUC:", round(roc_auc_score(y[va], val), 6))

def blend(name, members):
    predictions[name] = {split: np.mean([predictions[k][split] for k in members], axis=0)
                         for split in ("val", "train", "test")}
    save_scores(name, predictions[name]["test"])
    print(name, "validation AUC:", round(roc_auc_score(y[va], predictions[name]["val"]), 6))

for name, estimator in dense_models.items():
    evaluate(name, estimator, x_dense, test_dense)
blend("dense_only_ensemble", list(dense_models))

def load_efficientnet(name, paths, split):
    signature = {"version": 1, "tf": tf.__version__,
                 "keras": getattr(tf.keras, "__version__", "unknown"),
                 "model": name, "weights": "imagenet", "views": views, "batch": BATCH_SIZE,
                 "images": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths]}
    key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
    folder = DATA / ".multiview_cache" / f"{name}_{split}_{key}"
    chunks = []
    for start in range(0, len(paths), BATCH_SIZE):
        p = folder / f"{start:05d}.npy"
        if not p.exists():
            raise FileNotFoundError(f"Missing notebook 09 cache: {p}")
        a = np.load(p, allow_pickle=False)
        assert a.shape == (min(BATCH_SIZE, len(paths)-start), 2560) and np.isfinite(a).all()
        chunks.append(a)
    return np.concatenate(chunks)

x_b0 = load_efficientnet("efficientnetb0", train_paths, "labeled")
test_b0 = load_efficientnet("efficientnetb0", test_paths, "test")
x_v2 = load_efficientnet("efficientnetv2b0", train_paths, "labeled")
test_v2 = load_efficientnet("efficientnetv2b0", test_paths, "test")
print(x_b0.shape, x_v2.shape)

base_names = []
for name, x, tx in [("b0", x_b0, test_b0), ("v2", x_v2, test_v2)]:
    for kind, model in [
        ("logistic", make_pipeline(StandardScaler(), LogisticRegression(C=.01, max_iter=3000))),
        ("svm", make_pipeline(StandardScaler(), SVC(C=2, gamma="scale")))
    ]:
        key = f"{name}_{kind}"
        evaluate(key, model.fit(x[tr], y[tr]), x, tx)
        base_names.append(key)
blend("efficientnet_reference", base_names)
blend("three_backbone_rank_ensemble", base_names + list(dense_models))

x_fused = np.concatenate([x_b0, x_v2, x_dense], axis=1)
test_fused = np.concatenate([test_b0, test_v2, test_dense], axis=1)
print("Fused feature dimension:", x_fused.shape[1])
fused_models = tune_models("fusion3", x_fused)

for name, estimator in fused_models.items():
    evaluate(name, estimator, x_fused, test_fused)
blend("full_rank_ensemble", base_names + list(dense_models) + list(fused_models))

public_scores = {
    # "dense_logistic": 0.0,  # Enter actual score %
    # "dense_svm": 0.0,
    # "dense_only_ensemble": 0.0,
    # "three_backbone_rank_ensemble": 0.0,
    # "fusion3_logistic": 0.0,
    # "fusion3_svm": 0.0,
    # "full_rank_ensemble": 0.0,
}
metrics = pd.DataFrame([{"model": name,
    "validation_auc": roc_auc_score(y[va], p["val"]),
    "training_auc": roc_auc_score(y, p["train"])}
    for name, p in predictions.items()])
metrics["public_score_percent"] = metrics["model"].map(public_scores)
metrics["public_auc"] = .5 + metrics["public_score_percent"] / 200
metrics["generalization_gap"] = metrics["training_auc"] - metrics["public_auc"]
metrics = metrics.sort_values("validation_auc", ascending=False)
print(metrics.round(6))
metrics.to_csv(OUTPUT / "metrics.csv", index=False)
