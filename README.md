# Brick Kiln Classification from Satellite Imagery

**Amy Sim · Simon Fraser University STAT 440 · Ongoing academic team project**

I developed CNN baselines, built a multiview feature pipeline with resumable caching, tuned classifiers on frozen ImageNet features, and fine-tuned DenseNet121 with eight-view test-time augmentation. I also built an ID-aligned ensemble that averaged teammates’ predictions. My DenseNet121 control reached **0.918619 validation ROC-AUC**. The teammate-model blend recorded **99.511% on the public leaderboard’s transformed scale**.

## Task and workflow

Rank 256 × 256 RGB satellite photographs of Bangladeshi brick kilns by their likelihood of showing a zigzag kiln (class 1) or fixed-chimney kiln (class 0). The course dataset contains 1,617 labelled images and 724 held-out competition images. I used a stratified 1,293/324 fitting and validation split for local model development.

```mermaid
flowchart LR
    A[RGB imagery] --> B[Fixed stratified split]
    B --> C[Train CNNs and transfer-learning models]
    C --> D[Compare validation ROC-AUC]
    D --> E[Average views or model scores]
    E --> F[Evaluate on the public leaderboard]
```

## Recorded experiments

| Method | Validation ROC-AUC | Recorded public score |
| --- | ---: | ---: |
| Basic CNN | 0.706012 | 55.354% |
| Eightfold augmented CNN | 0.692740 | 57.727% |
| Frozen MobileNetV2 + sigmoid | 0.712627 | 42.482% |
| Frozen EfficientNetB0 + sigmoid | 0.779500 | 52.855% |
| Frozen DenseNet121 + sigmoid | 0.728313 | 49.372% |
| Frozen DenseNet121 + tuned logistic regression | 0.760558 | — |
| Frozen DenseNet121 + tuned RBF SVM | 0.768088 | — |
| Frozen EfficientNetB0/EfficientNetV2B0, eight-view rank ensemble | 0.928521 | 89.865% |
| Fine-tuned DenseNet121, 224 px, eight-view TTA | 0.903183 | 86.172% |
| Fine-tuned DenseNet121, 256 px, eight-view TTA, run 06 | **0.918619** | **91.184%** |
| Fine-tuned DenseNet121, 256 px, lower learning rate, run 07 | 0.892449 | 85.558% |
| Equal-weight ensemble of three teammate models | — | **99.511%** |

A dash indicates an unavailable metric. Public scores use 100 × 2 × (public ROC-AUC − 0.5) and come from the local submission log, notebook notes, or team experiment records. The EfficientNet rank ensemble row uses a notebook-recorded holdout ROC-AUC and a separately recorded public leaderboard score. The three-model blend implies approximately 0.997555 public ROC-AUC. Private leaderboard results are unavailable. Eightfold training augmentation lowered local CNN validation ROC-AUC in the recorded comparison. Fine-tuning and eight-view inference delivered much larger gains for DenseNet121. See [experiment analysis](docs/experiment_analysis.md) for unsuccessful runs, fitting-subset and all-labelled metrics, and evidence limitations.

## Attribution

I implemented the individual CNN and frozen-backbone notebooks, resumable EfficientNet feature extraction and classifier search, DenseNet121 classifier tuning and fine-tuning, and the averaging and evaluation of selected team predictions. Takito developed ConvNeXt-Tiny, Mar developed Swin-Tiny, and Anthony developed ResNet-18. The 99.511% blend is my ensemble experiment using their trained models’ predictions and reflects those shared team contributions. Rion’s EfficientNet B0/B3 predictions contributed to two other blends.

## Reproduce locally

The stack uses Python, TensorFlow/Keras, scikit-learn, NumPy, pandas, Pillow, Jupyter, Matplotlib, and Git. Install the reference environment with `python -m pip install -r requirements.txt` and follow the [execution order and local data layout](docs/reproducibility.md).

| Path | Contents |
| --- | --- |
| `notebooks/` | Exploratory analysis, CNN baselines, frozen backbones, and multiview EfficientNet experiments |
| `src/` | RGB image loader and standalone multiview EfficientNet experiment |
| `experiments/densenet121/` | Classifier tuning, multiview feature fusion, and fine-tuning scripts |
| `experiments/ensemble/` | ID-aligned score averaging and retrospective AUC evaluation |
| `results/` | Aggregate experiment metrics |
| `docs/` | Experiment analysis, CNN fundamentals, and reproducibility |

The images and labels were provided for a course competition and aren’t included here. Rerunning training and evaluation requires authorized access to the dataset.
