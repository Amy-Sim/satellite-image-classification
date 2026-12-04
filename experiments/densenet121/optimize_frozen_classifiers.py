"""DenseNet121 experiment from notebook 11. Run from the local data workspace."""

from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf

from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input

ROOT = Path.cwd().resolve()


DATA = ROOT / "data"
SPLITS = ROOT / "configs/splits"
FEATURES = ROOT / "results/densenet121_features"

SPLITS.mkdir(parents=True, exist_ok=True)
FEATURES.mkdir(parents=True, exist_ok=True)

# 1. Recreate training and validation splits if missing
labels = pd.read_csv(DATA / "train/data.csv")

train_path = SPLITS / "train.csv"
val_path = SPLITS / "val.csv"

rebuild = not (train_path.exists() and val_path.exists())

if rebuild:
    train_df, val_df = train_test_split(
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels["label"]
    )

    for path, df in [(train_path, train_df), (val_path, val_df)]:
        if path.exists():
            assert pd.read_csv(path).equals(df.reset_index(drop=True))
        else:
            df.to_csv(path, index=False)

    print("Split files created.")
else:
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

# 2. Check existing feature files
required_files = [
    "X_train.npy",
    "X_val.npy",
    "y_train.npy",
    "y_val.npy"
]

if rebuild or not all((FEATURES / f).exists() for f in required_files):

    # 3. Load the original pretrained DenseNet121
    backbone = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(160, 160, 3),
        pooling="avg"
    )

    backbone.trainable = False

    # 4. Extract features using notebook 06 settings
    def extract_features(df, batch_size=8):

        chunks = []

        for start in range(0, len(df), batch_size):

            batch = df.iloc[start:start + batch_size]
            images = []

            for image_id in batch["index"]:

                path = DATA / "train" / f"{image_id}.png"

                with Image.open(path) as img:
                    img = img.convert("RGB")
                    img = img.resize(
                        (160, 160),
                        Image.Resampling.BILINEAR
                    )
                    image = np.asarray(img, dtype=np.float32)

                images.append(preprocess_input(image))

            features = backbone(
                np.stack(images),
                training=False
            ).numpy()

            chunks.append(features)

            if start % 80 == 0:
                print(f"Processed {start}/{len(df)} images")

        return np.concatenate(chunks, axis=0)

    # 5. Generate and save features
    print("Extracting training features...")
    X_train = extract_features(train_df)

    print("Extracting validation features...")
    X_val = extract_features(val_df)

    assert X_train.shape == (1293, 1024)
    assert X_val.shape == (324, 1024)

    np.save(FEATURES / "X_train.npy", X_train)
    np.save(FEATURES / "X_val.npy", X_val)
    np.save(FEATURES / "y_train.npy", train_df["label"].to_numpy())
    np.save(FEATURES / "y_val.npy", val_df["label"].to_numpy())

    del backbone
    tf.keras.backend.clear_session()

    print("Feature extraction complete.")

else:
    print("Existing cached features found.")

print("Ready to run notebook 11.")

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import time

ROOT = Path.cwd().resolve()
DATA = ROOT / "data"
FEATURES = ROOT / "results/densenet121_features"
OUTPUT = ROOT / "results/densenet121_optimization"
OUTPUT.mkdir(parents=True, exist_ok=True)
SEED = 42
N_JOBS = 1

train_df = pd.read_csv(ROOT / "configs/splits/train.csv", dtype={"index": str})
val_df = pd.read_csv(ROOT / "configs/splits/val.csv", dtype={"index": str})
labels = pd.read_csv(DATA / "train/data.csv", dtype={"index": str})
assert labels["index"].is_unique
assert len(train_df) == 1293 and len(val_df) == 324
all_split = pd.concat([train_df, val_df], ignore_index=True)
assert all_split["index"].is_unique and set(all_split["index"]) == set(labels["index"])
assert np.array_equal(all_split["label"].to_numpy(), labels.set_index("index").loc[all_split["index"], "label"].to_numpy())

X_train = np.load(FEATURES / "X_train.npy", allow_pickle=False)
X_val = np.load(FEATURES / "X_val.npy", allow_pickle=False)
y_train = np.load(FEATURES / "y_train.npy", allow_pickle=False)
y_val = np.load(FEATURES / "y_val.npy", allow_pickle=False)
assert X_train.shape == (1293, 1024) and X_val.shape == (324, 1024)
assert np.isfinite(X_train).all() and np.isfinite(X_val).all()
assert np.array_equal(y_train, train_df["label"].to_numpy())
assert np.array_equal(y_val, val_df["label"].to_numpy())
assert set(y_train) == {0, 1} and set(y_val) == {0, 1}
print("Training:", X_train.shape, "| Validation:", X_val.shape)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
logistic = Pipeline([
    ("scale", StandardScaler()), ("reduce", "passthrough"),
    ("clf", LogisticRegression(max_iter=3000, random_state=SEED))
])
svm = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="rbf"))])

logistic_grid = [
    {"scale": ["passthrough", StandardScaler()], "reduce": ["passthrough"],
     "clf__C": [0.0001, 0.001, 0.01, 0.1, 1, 10]},
    {"scale": [StandardScaler()],
     "reduce": [PCA(n_components=k, svd_solver="randomized", random_state=SEED) for k in [64, 128]],
     "clf__C": [0.001, 0.01, 0.1, 1]}
]
svm_grid = {"clf__C": [0.1, 0.5, 2, 10],
            "clf__gamma": ["scale", 0.0001, 0.01]}

def tune(name, estimator, grid):
    start = time.perf_counter()
    search = GridSearchCV(estimator, grid, scoring="roc_auc", cv=cv,
                          n_jobs=N_JOBS, refit=True, verbose=1, error_score="raise")
    search.fit(X_train, y_train)
    pd.DataFrame(search.cv_results_).to_csv(OUTPUT / f"{name}_cv.csv", index=False)
    print(f"Best CV AUC: {search.best_score_:.6f}")
    print("Best settings:", search.best_params_)
    print(f"Elapsed: {(time.perf_counter()-start)/60:.1f} minutes")
    return search

logistic_search = tune("logistic", logistic, logistic_grid)

svm_search = tune("rbf_svm", svm, svm_grid)

searches = {"logistic": logistic_search, "rbf_svm": svm_search}
rows = []
for name, search in searches.items():
    val_scores = search.best_estimator_.decision_function(X_val)
    auc = roc_auc_score(y_val, val_scores)
    rows.append({"model": name, "cv_auc": search.best_score_,
                 "cv_std": search.cv_results_["std_test_score"][search.best_index_],
                 "validation_auc": auc, "delta_vs_06": auc - 0.7283128770542958,
                 "parameters": str(search.best_params_)})
holdout = pd.DataFrame(rows)
print(holdout)
holdout.to_csv(OUTPUT / "holdout_metrics.csv", index=False)

import hashlib
import json
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
from PIL import Image

test_paths = sorted((DATA / "test").glob("*.png"))
assert len(test_paths) == 724
test_ids = [p.stem for p in test_paths]
assert len(set(test_ids)) == 724 and not set(test_ids) & set(labels["index"])
signature = {"tf": tf.__version__, "keras": getattr(tf.keras, "__version__", "unknown"),
             "model": "DenseNet121", "weights": "imagenet", "size": 160,
             "pooling": "avg", "resize": "PIL_BILINEAR", "version": 1,
             "images": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in test_paths]}
key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
test_cache = FEATURES / f"X_test_{key}.npy"

def prepare_image(path):
    with Image.open(path) as img:
        image = np.asarray(img.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32)
    return preprocess_input(image)

if test_cache.exists():
    X_test = np.load(test_cache, allow_pickle=False)
    print("Loaded cached test features.")
else:
    backbone = DenseNet121(weights="imagenet", include_top=False, input_shape=(160, 160, 3), pooling="avg")
    backbone.trainable = False
    chunks = []
    for start in range(0, len(test_paths), 8):
        paths = test_paths[start:start+8]
        images = np.stack([prepare_image(p) for p in paths])
        chunks.append(backbone(images, training=False).numpy())
        if start % 80 == 0 or start+8 >= len(test_paths):
            print(f"Extracted {min(start+8, len(test_paths))}/{len(test_paths)} images", flush=True)
    X_test = np.concatenate(chunks)
    assert X_test.shape == (724, 1024) and np.isfinite(X_test).all()
    with test_cache.with_suffix(".tmp").open("wb") as f:
        np.save(f, X_test, allow_pickle=False)
    test_cache.with_suffix(".tmp").replace(test_cache)
    del backbone
    tf.keras.backend.clear_session()
assert X_test.shape == (724, 1024) and np.isfinite(X_test).all()
print("Test:", X_test.shape)

X_all = np.concatenate([X_train, X_val])
y_all = np.concatenate([y_train, y_val])
rows = []
for name, search in searches.items():
    model = clone(search.best_estimator_).fit(X_all, y_all)
    train_auc = roc_auc_score(y_all, model.decision_function(X_all))
    scores = model.decision_function(X_test)
    assert np.isfinite(scores).all()
    scores = pd.Series(scores).rank(method="average", pct=True).to_numpy()
    submission = pd.DataFrame({"index": test_ids, "score": scores})
    assert len(submission) == 724 and submission["index"].is_unique
    assert submission["index"].is_monotonic_increasing and submission["score"].between(0, 1).all()
    filename = f"densenet121_{name}.csv"
    submission.to_csv(OUTPUT / filename, index=False)
    rows.append({"model": name, "training_auc": train_auc, "submission": filename})
    print("Saved:", OUTPUT / filename)
training_auc = pd.DataFrame(rows)
print(training_auc)
training_auc.to_csv(OUTPUT / "training_auc.csv", index=False)

public_scores = {
    # "logistic": 0.0,  # Replace with actual score.
    # "rbf_svm": 0.0,
}
gaps = training_auc.merge(holdout, on="model", validate="one_to_one")
gaps["public_score_percent"] = gaps["model"].map(public_scores)
gaps["public_auc"] = 0.5 + gaps["public_score_percent"] / 200
gaps["generalization_gap"] = gaps["training_auc"] - gaps["public_auc"]
print(gaps)
gaps.to_csv(OUTPUT / "generalization_gap.csv", index=False)
