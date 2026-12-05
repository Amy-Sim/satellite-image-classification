"""Evaluate ensemble selection with nested stratified cross-validation."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import normalize
import torch
import torchvision
from torchvision import models

SEED = 440
NAMES = ("backbone_alone", "two_probability", "three_probability", "three_logit")


def images_and_features(inputs, model, size, device):
    features = []
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]
    with torch.inference_mode():
        for start in range(0, len(inputs), 32):
            batch = []
            for source, name in inputs[start:start + 32]:
                with Image.open(io.BytesIO(source.read(name))) as image:
                    rgb = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
                    batch.append(np.asarray(rgb))
            x = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float() / 255
            x = (x - mean) / std
            original = model(x)
            reflected = model(x.flip(-1))
            features.append(normalize(((original + reflected) / 2).cpu().numpy()))
            if start % 320 == 0:
                print(f"  {start + len(batch)}/{len(inputs)} images", flush=True)
    return np.concatenate(features)


def fit_predict(features, labels, fitting, evaluation):
    columns = []
    for matrix in features:
        classifier = LogisticRegression(C=10, max_iter=1000, random_state=SEED)
        classifier.fit(matrix[fitting], labels[fitting])
        columns.append(classifier.predict_proba(matrix[evaluation])[:, 1])
    return np.column_stack(columns)


def predictions(p):
    return np.column_stack((
        p[:, 0], p[:, :2].mean(axis=1), p.mean(axis=1),
        expit(logit(p.clip(1e-6, 1 - 1e-6)).mean(axis=1)),
    ))


def select(features, labels, pool, seed):
    inner = StratifiedKFold(3, shuffle=True, random_state=seed)
    auc = []
    for fit, validation in inner.split(pool, labels[pool]):
        fit, validation = pool[fit], pool[validation]
        scores = predictions(fit_predict(features, labels, fit, validation))
        auc.append([roc_auc_score(labels[validation], col) for col in scores.T])
    auc = np.asarray(auc)
    delta = auc - auc[:, :1]
    eligible = [n for n in range(1, len(NAMES)) if (delta[:, n] > 0).sum() >= 2]
    choice = max(eligible, key=lambda n: delta[:, n].mean(), default=0)
    return choice if delta[:, choice].mean() > 0 else 0


def pair_errors(y, score):
    difference = score[y == 1, None] - score[y == 0][None, :]
    return int((difference < 0).sum()), int((difference == 0).sum()), difference.size


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(8)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cache = Path(torch.hub.get_dir()) / "checkpoints"
    model_cache.mkdir(parents=True, exist_ok=True)
    hashes = {"train.zip": digest(args.train), "test.zip": digest(args.test)}
    with ZipFile(args.train) as train, ZipFile(args.test) as test:
        labels = pd.read_csv(train.open("train/data.csv")).sort_values("index")
        train_ids = labels["index"].tolist()
        test_ids = sorted(Path(p).stem for p in test.namelist() if re.fullmatch(r"test/K\d{4}\.png", p))
        assert len(set(train_ids)) == len(train_ids) == 1617
        assert len(set(test_ids)) == len(test_ids) == 724 and not set(test_ids).intersection(train_ids)
        sources = [(train, f"train/{i}.png") for i in train_ids]
        sources += [(test, f"test/{i}.png") for i in test_ids]
        configs = [
            ("dinov2_vits14", None, None, 140),
            ("convnext_tiny", models.convnext_tiny, models.ConvNeXt_Tiny_Weights.DEFAULT, 128),
            ("swin_t", models.swin_t, models.Swin_T_Weights.DEFAULT, 128),
        ]
        features = []
        backbones = {}
        for name, build, weights, size in configs:
            print(f"Extracting {name} on {device}", flush=True)
            if build is None:
                checkpoint = model_cache / "dinov2_vits14_pretrain.pth"
                hub_repo = "facebookresearch/dinov2:main"
                try:
                    model = torch.hub.load(hub_repo, name, trust_repo=True, skip_validation=True)
                except (OSError, RuntimeError) as error:
                    print(f"DINOv2 load failed ({error}); using ImageNet ViT-B/16.", flush=True)
                    name, size = "vit_b_16", 224
                    weights = models.ViT_B_16_Weights.DEFAULT
                    checkpoint = model_cache / weights.url.rsplit("/", 1)[-1]
                    model = models.vit_b_16(weights=weights)
                    model.heads = torch.nn.Identity()
                if name == "dinov2_vits14":
                    backbones[name] = {"source": hub_repo, "image_size": size}
            else:
                checkpoint = model_cache / weights.url.rsplit("/", 1)[-1]
                model = build(weights=weights)
                if name == "convnext_tiny":
                    model.classifier[-1] = torch.nn.Identity()
                else:
                    model.head = torch.nn.Identity()
            backbones.setdefault(name, {"source": weights.url if weights else hub_repo, "image_size": size})
            backbones[name]["sha256"] = digest(checkpoint)
            features.append(images_and_features(sources, model.eval().to(device), size, device))
            del model

    y = labels.label.to_numpy()
    pool = np.arange(len(y))
    test_rows = np.arange(len(y), len(y) + len(test_ids))
    outer = StratifiedKFold(5, shuffle=True, random_state=SEED)
    oof = np.full((len(y), len(NAMES) + 1), np.nan)
    fold_id = np.zeros(len(y), dtype=int)
    metrics = []
    test_folds = []
    for fold, (fit, evaluation) in enumerate(outer.split(pool, y), start=1):
        choice = select(features, y, fit, SEED + fold)
        predicted = predictions(fit_predict(features, y, fit, evaluation))
        oof[evaluation] = np.column_stack((predicted, predicted[:, choice]))
        fold_id[evaluation] = fold
        test_folds.append(fit_predict(features, y, fit, test_rows))
        for method, score in zip((*NAMES, "nested_selection"), oof[evaluation].T):
            wrong, ties, total = pair_errors(y[evaluation], score)
            metrics.append({
                "fold": fold, "method": method, "inner_choice": NAMES[choice],
                "auc": roc_auc_score(y[evaluation], score), "wrong_pairs": wrong,
                "tied_pairs": ties, "positive_negative_pairs": total,
            })

    assert np.isfinite(oof).all() and (fold_id > 0).all()
    frame = pd.DataFrame(oof, columns=[*NAMES, "nested_selection"])
    frame.insert(0, "fold", fold_id)
    frame.insert(0, "index", train_ids)
    frame.to_csv(args.output / "oof_predictions.csv", index=False)
    folds = pd.DataFrame(metrics)
    folds.to_csv(args.output / "fold_metrics.csv", index=False)
    summary = folds.groupby("method")["auc"].agg(["mean", "min", "max", "std"])
    choice = select(features, y, pool, SEED + 100)
    test_score = np.mean([predictions(scores)[:, choice] for scores in test_folds], axis=0)
    assert np.isfinite(test_score).all() and ((test_score >= 0) & (test_score <= 1)).all()
    pd.DataFrame({"index": test_ids, "score": test_score}).to_csv(args.output / "submission.csv", index=False)
    report = {
        "evaluator": "STAT440 Project 2 ROC-AUC",
        "outer_folds": 5, "inner_folds": 3, "seed": SEED,
        "backbones": backbones, "input_sha256": hashes,
        "software": {"python": sys.version, "torch": torch.__version__,
                     "torchvision": torchvision.__version__, "sklearn": sklearn.__version__},
        "fold_auc": summary.to_dict(orient="index"),
        "test_choice": NAMES[choice],
    }
    (args.output / "run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
