# Satellite Image Classification of Brick Kilns

**Deep Learning · Computer Vision · Binary Classification · ROC-AUC**

> **Project status:** In progress - baseline CNN completed; augmentation and additional model experiments planned.  
> **Context:** STAT 440 - Learning from Big Data, Simon Fraser University (Fall 2026). Developed as part of a course team competition; this repository documents my implementation and experiments.

## Overview

Brick kilns are a significant source of air pollution in Bangladesh. Distinguishing traditional **fixed-chimney kilns** from **zigzag kilns**, a modern design associated with lower pollution, can support efforts to understand kiln technology adoption from satellite imagery.

This project develops and evaluates image classifiers that assign each satellite image a score for the **zigzag kiln** class. The immediate objective is to achieve strong discrimination on unseen images, measured using **ROC-AUC**.

## Dataset and task

The course-provided dataset contains **2,341** satellite photographs of brick kilns in Bangladesh:

| Split                 | Images | Labels    |
| --------------------- | -----: | --------- |
| Provided training set |  1,617 | Available |
| Competition test set  |    724 | Hidden    |

Each image is a **256 × 256 RGB PNG**. Labels are **0 = fixed-chimney kiln** and **1 = zigzag kiln**. The required submission is a CSV with columns `index,score`, one row per test image, sorted by image index, with class-1 scores in `[0, 1]`.

For local evaluation, I use a **stratified 80/20 split** of the labeled images (**1,293 training / 324 validation**, `random_state=42`). The split is held fixed across experiments for consistent comparisons.

> **Data availability:** The course competition provided the dataset. Rerunning the experiments requires authorized access.

## Approach

```mermaid
flowchart TD
    A[Satellite RGB images] --> B[Data checks and exploratory analysis]
    B --> C[Stratified training / validation split]
    C --> D[Train candidate image classifiers]
    D --> E[Validation scores and ROC-AUC]
    E --> F[Compare models and select candidates]
    F --> G[Predict on 724 unlabeled test images]
    G --> H[Submission CSV: index, score]
```

### Baseline CNN

The first implemented model follows the small CNN architecture introduced in the course lecture:

```mermaid
flowchart LR
    A[Input<br/>256×256×3] --> B[Rescale<br/>÷255]
    B --> C[Conv2D<br/>32 filters, 5×5, ReLU]
    C --> D[MaxPool<br/>2×2]
    D --> E[Conv2D<br/>64 filters, 5×5, ReLU]
    E --> F[Global MaxPool]
    F --> G[Dense + Sigmoid<br/>Class-1 score]
```

The network has **53,761 trainable parameters**. It is trained from scratch using **Adam**, **binary cross-entropy**, **15 epochs**, and a **batch size of 32**. Image rescaling is performed inside the model.

### Planned experiments

- **Data augmentation:** Compare the baseline with training-time rotations (0°, 90°, 180°, 270°) and horizontal flips, as described in the lecture. The validation set remains unchanged.
- **Transfer learning:** Evaluate pretrained CNN backbones, subject to project rules and available compute.
- **Model comparison:** Use the same held-out validation split and ROC-AUC; consider additional validation for the most promising candidates.

These are planned experiments, **not completed results**.

## Results

| Model                               | Validation ROC-AUC | Status    |
| ----------------------------------- | -----------------: | --------- |
| Basic CNN, no augmentation          |         **0.7060** | Completed |
| CNN with rotation/flip augmentation |                  - | Planned   |
| Pretrained CNN experiments          |                  - | Planned   |

The basic CNN's final training and validation binary cross-entropy losses were **0.6151** and **0.6187**, respectively. Both decreased over 15 epochs, with no clear separation suggesting overfitting during this run. The model's validation ROC-AUC of **0.7060** demonstrates better-than-random ranking but leaves room for improvement.

**Reference only:** The instructor's lecture reported AUC **0.715** for a baseline CNN and **0.769** with eightfold augmentation, using a different random split and experimental setup. These are **not my results** and are not directly comparable to the table above.

### Visualizations

Add figures exported from the notebooks to `assets/` and uncomment the relevant lines below:

<!-- ![Sample satellite images by kiln class](assets/sample_kilns.png) -->
<!-- ![Training and validation loss](assets/basic_cnn_loss.png) -->
<!-- ![Baseline validation ROC curve](assets/basic_cnn_roc.png) -->

Recommended figures include the baseline training and validation loss curves and the validation ROC curve.

## Evaluation and competition scoring

Local model selection uses **ROC-AUC** calculated from true validation labels and continuous predicted class-1 scores. The competition displays a transformed score:

\[
\text{Competition score (\%)} = 100 \times 2(\text{ROC-AUC} - 0.5).
\]

For illustration, the baseline validation AUC of **0.7060** corresponds to a **41.20% transformed validation score**. This is **not** a public or private leaderboard result. The competition evaluates submissions on a public test subset during development and a private subset for final rankings.

## Repository structure

```text
Satellite_Photography_Prediction/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_basic_CNN.ipynb
├── src/
│   └── data.py
├── configs/
│   └── splits/                 # Local train/validation split files
├── results/
│   ├── basic_cnn_metrics.json
│   └── basic_cnn_submission.csv
├── assets/                     # Exported figures (to be added)
├── .gitignore
└── README.md
```

Trained model files (`*.keras`) and the original image dataset can be kept locally rather than committed to Git. The repository structure may evolve as experiments are added.

## Reproducibility

1. Obtain the course dataset through the authorized source and place the labeled PNG files in `data/train/`, unlabeled PNG files in `data/test/`, and labels in `data/train/data.csv`.
2. Install the Python dependencies used by the notebooks (TensorFlow/Keras, NumPy, pandas, Pillow, scikit-learn, Matplotlib).
3. Run `notebooks/01_data_exploration.ipynb` to inspect the data and recreate the stratified split.
4. Run `notebooks/02_basic_CNN.ipynb` to train, evaluate, and export baseline test predictions.

The completed baseline was run using **TensorFlow 2.21.0 on CPU**. For strict reproducibility, record all package versions and random seeds in a future `requirements.txt` or environment lockfile.

## Skills demonstrated

**Python, TensorFlow/Keras, CNNs, image preprocessing, exploratory data analysis, stratified validation, binary classification, ROC-AUC, experiment documentation, and competition-style inference.**

## Attribution

This project originates from **STAT 440: Learning from Big Data** at **Simon Fraser University**. The problem statement, course dataset, and instructional baseline architecture were provided as course materials. The data exploration, fixed stratified validation split, baseline training, evaluation, and repository documentation reflect my implementation. Further work and team contributions will be credited as the project develops.

**Course references:** Project 2, _Kilns: Satellite Photography Prediction_ (assignment description); Lloyd T. Elliott, _STAT 440 Lecture 14: Project 2 - Kilns_, November 16, 2026.
