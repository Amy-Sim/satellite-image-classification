import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description="Evaluate the DenseNet121, EfficientNet and ResNet-18 blend.")
parser.add_argument("--run-dir", type=Path, required=True)
parser.add_argument("--data-dir", type=Path, default=Path("data/train"))
parser.add_argument("--inputs-dir", type=Path, required=True)
args = parser.parse_args()

import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score
from tensorflow import keras


run, data, inputs = args.run_dir, args.data_dir, args.inputs_dir


def read_rows(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def aligned_scores(path, ids):
    rows = read_rows(path)
    scores = {row['index']: float(row['score']) for row in rows}
    if len(rows) != len(ids) or scores.keys() != set(ids):
        raise ValueError(f'Prediction IDs do not match the labeled dataset: {path}')
    values = np.array([scores[i] for i in ids])
    if not np.all((0 <= values) & (values <= 1)):
        raise ValueError(f'Invalid prediction scores: {path}')
    return values


metrics = json.loads((run / 'metrics.json').read_text())
checkpoint = run / f"{metrics['selected_stage']}_best.weights.h5"
if not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)
if (metrics['image_size'], metrics['tta_views']) != (256, 8):
    raise ValueError('Expected the 256 px control with eight-view TTA.')

rows = read_rows(data / 'data.csv')
ids = [row['index'] for row in rows]
labels = [int(row['label']) for row in rows]
if len(ids) != 1617 or len(set(ids)) != 1617:
    raise ValueError('Expected 1,617 unique labeled images.')
anthony = aligned_scores(inputs / 'anthony_train.csv', ids)
rion = aligned_scores(inputs / 'rion_train.csv', ids)

backbone = keras.applications.DenseNet121(weights=None, include_top=False, input_shape=(256, 256, 3))
image = keras.Input(shape=(256, 256, 3))
features = backbone(image, training=False)
pooled = keras.layers.Concatenate()([
    keras.layers.GlobalAveragePooling2D()(features),
    keras.layers.GlobalMaxPooling2D()(features),
])
dropped = keras.layers.Dropout(0.30)(pooled)
prediction = keras.layers.Dense(1, activation='sigmoid', kernel_regularizer=keras.regularizers.l2(1e-4))(dropped)
model = keras.Model(image, prediction)
model.load_weights(checkpoint)


def read_image(path):
    image = tf.io.decode_png(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, (256, 256))


dataset = tf.data.Dataset.from_tensor_slices([str(data / f'{i}.png') for i in ids])
dataset = dataset.map(read_image, num_parallel_calls=tf.data.AUTOTUNE).batch(8).prefetch(1)
chunks = []
done = 0
for batch in dataset:
    views = []
    for images in (batch, tf.image.flip_left_right(batch)):
        for rotation in range(4):
            x = keras.applications.densenet.preprocess_input(tf.image.rot90(images, rotation))
            views.append(model(x, training=False).numpy().ravel())
    chunks.append(np.mean(views, axis=0))
    done += len(batch)
    if done % 80 == 0 or done == len(ids):
        print(f'TTA: {done}/{len(ids)}', flush=True)

densenet = np.concatenate(chunks)
densenet_auc = roc_auc_score(labels, densenet)
if abs(densenet_auc - metrics['training_auc']) > 0.00002:
    raise ValueError(f'DenseNet AUC {densenet_auc:.6f} differs from the recorded control AUC.')
ensemble_auc = roc_auc_score(labels, (densenet.astype(np.float64) + anthony + rion) / 3)
public_auc = 0.990970
result = {'all_train_roc_auc': ensemble_auc, 'public_roc_auc': public_auc,
          'generalization_gap': ensemble_auc - public_auc}
with (run / 'all_train_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
    writer = csv.writer(stream)
    writer.writerow(['index', 'score'])
    writer.writerows(zip(ids, densenet))
(run / 'ensemble_98_194_metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
for key, value in result.items():
    print(f'{key}: {value:.9f}')
