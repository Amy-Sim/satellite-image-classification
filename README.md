# Brick Kiln Classification from Satellite Imagery

**Amy Sim · Simon Fraser University STAT 440 · Ongoing academic team project**

I developed CNN baselines, built a multiview feature pipeline with resumable caching, tuned classifiers on frozen ImageNet features, and fine-tuned DenseNet121 with eight-view test-time augmentation. I also built an ID-aligned ensemble that averaged teammates’ predictions. My DenseNet121 control reached **0.918619 validation ROC-AUC**. A follow-up equal-weight probability blend of three teammates’ predictions recorded a **99.951% public score**. Averaging logits from the same checkpoints reached **99.979%**.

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
| ConvNeXt/Swin/ResNet-18 probability average | — | 99.511% |
| ConvNeXt/DINOv2/Swin probability average | — | 99.951% |
| ConvNeXt/DINOv2/Swin logit average | — | 99.979% |
| DINOv2/EfficientNet 99:1 probability average | — | 99.979% |
| Frozen-feature ensemble selection (nested cross-validation) | 0.841689 | 64.53% |

Public leaderboard scores use 100 × 2 × (public ROC-AUC − 0.5). Scores of 99.951% and 99.979% correspond to public ROC-AUCs of approximately 0.999755 and 0.999895. A dash marks an unavailable result. Private leaderboard results are unavailable.

Eightfold training augmentation lowered the basic CNN’s validation ROC-AUC. Fine-tuning and eight-view inference substantially improved DenseNet121. The [experiment analysis](docs/experiment_analysis.md) explains the comparisons, result sources, and evaluation limits.

## Attribution

I implemented the individual CNN and frozen-backbone notebooks, resumable EfficientNet feature extraction and classifier search, DenseNet121 classifier tuning and fine-tuning, and the averaging and evaluation of selected team predictions. Takito developed ConvNeXt-Tiny, Mar developed Swin-Tiny, and Anthony developed ResNet-18. I built the 99.511% blend from their predictions. Follow-up blends also use Shana’s fine-tuned DINOv2 and Rion’s multiscale EfficientNet B0/B3 predictions. The ensemble work combines predictions from these teammates’ checkpoints.

## Reproduce locally

The images and labels were provided for a course competition and aren’t included here. Rerunning training and evaluation requires authorized access to the dataset.

The stack uses Python, TensorFlow/Keras, scikit-learn, NumPy, pandas, Pillow, Jupyter, Matplotlib, and Git. Install the reference environment with `python -m pip install -r requirements.txt` and follow the [execution order and local data layout](docs/reproducibility.md).

| Path | Contents |
| --- | --- |
| `notebooks/` | Exploratory analysis, CNN baselines, frozen backbones, and multiview EfficientNet experiments |
| `src/` | RGB image loader and standalone multiview EfficientNet experiment |
| `experiments/densenet121/` | Classifier tuning, multiview feature fusion, and fine-tuning scripts |
| `experiments/ensemble/` | ID-aligned score averaging and retrospective AUC evaluation |
| `results/` | Aggregate experiment metrics |
| `docs/` | Experiment analysis, CNN fundamentals, and reproducibility |
