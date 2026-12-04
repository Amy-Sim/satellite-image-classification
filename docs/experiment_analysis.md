# Experiment analysis

## Measurement and evidence

The individual experiments here report validation ROC-AUC on the fixed 324-image holdout. Experiments evaluated on other splits require separate comparisons. Fitting-subset ROC-AUC uses the 1,293 images that supplied optimizer updates. All-labelled ROC-AUC uses all 1,617 labelled images. For the refitted logistic regression and RBF SVM classifiers, all 1,617 labels contributed to fitting. For DenseNet fine-tuning, the metric combines the fitting and holdout examples. The holdout also informed checkpoint selection, so the all-labelled metric is descriptive and provides no independent generalization estimate.

The course scoring specification splits the 724 competition images into equal public and private halves. It gives the displayed score as 100 × 2 × (ROC-AUC − 0.5), so dividing the displayed percentage number by 200 and adding 0.5 recovers approximate public ROC-AUC. The scores below are rounded leaderboard records. Private results are unavailable.

The individual submission log supplies the baseline scores. Its DenseNet121 and MobileNetV2 filenames differ in capitalization from the local exports, and the frozen-backbone JSON files leave public scores blank. The log provides a reported model-level pairing, with no server submission IDs. The later DenseNet121 and ensemble evidence comes from the team experiment records, including saved metrics, configuration, and prediction files. See the local [baseline metric reports](../results/) and [later aggregate metrics](../experiments/recorded_metrics/).

## Baselines and frozen transfer learning

The basic CNN uses RGB rescaling, two valid 5 × 5 convolution layers, max pooling, global max pooling and a sigmoid. It uses Adam and binary cross-entropy for 15 epochs at batch 32. Final fitting loss was 0.6151 and validation loss was 0.6187. This run provides little evidence of a widening loss gap. Its limited capacity and removal of spatial layout by global max pooling are plausible constraints that were not isolated experimentally.

The augmented CNN uses the same architecture and training objective, with all eight square rotations and reflections of the fitting images. An early pipeline exhausted its finite dataset. The corrected run repeats the dataset and specifies 324 steps per epoch. The notebook therefore changes both training orientation coverage and the update budget. Validation AUC fell from 0.706012 to 0.692740, while public score rose from 55.354% to 57.727%. The two evaluations rank this pair differently.

The frozen ImageNet models use 160 px inputs, global average pooling and a single sigmoid. Feature extraction uses batch 8, and the head uses Adam at 0.001, batch 32, and up to 30 epochs with early stopping on validation loss. MobileNetV2 applies its own scaling to [−1, 1]. EfficientNetB0 expects RGB in [0, 255] with internal preprocessing. DenseNet121 uses its ImageNet normalization. MobileNetV2 and EfficientNetB0 each produce 1,280 features and DenseNet121 produces 1,024. EfficientNetB0 led frozen validation at 0.779500, while its 52.855% public score trailed both CNNs. Frozen features and a linear head limit adaptation to kiln imagery. The input resize may also remove visual detail. These are hypotheses about the observed ceiling.

## Multiview EfficientNet and cached classifier search

Amy implemented notebooks 08–10 and the standalone multiview module. Notebooks 08 and 09 use frozen ImageNet EfficientNetB0 and EfficientNetV2B0 backbones at 256 px. Each image is processed at four right-angle rotations with and without a horizontal reflection. The pipeline concatenates global-average and global-max pooled features per view and averages across the eight views, yielding 2,560 features per backbone.

Notebook 09 caches completed feature batches under `data/.multiview_cache/`. The cache key includes the backbone, software versions, view and batch settings, and ordered image names, sizes and modification timestamps. Each batch is written to a temporary file and renamed into place so interrupted runs can reuse finished batches. For each backbone, the notebook fits standardized logistic regression and an RBF SVM on the fitting split. It converts the decision scores into percentile ranks within each evaluation split and averages the ranks equally. Submission classifiers are refitted on all labelled images after holdout evaluation.

| Amy’s experiment | Validation ROC-AUC | Recorded public score | Evidence |
| --- | ---: | ---: | --- |
| Notebook 09, eight-view EfficientNet rank ensemble | 0.928521 | 89.865% | Notebook 10 records the 324-image holdout ROC-AUC and public leaderboard score. The latter implies public ROC-AUC of approximately 0.949325. |
| Notebook 10, cached classifier and feature search | — | — | Implementation available. Matching saved output and submission evidence are unavailable. |

A later notebook references a 90.186% public score. The matching submission and metric output remain unavailable.

Notebook 10 reuses the exact notebook 09 caches. It compares each backbone individually and their concatenated features. Five-fold stratified search on the 1,293 fitting images selects logistic regression and RBF SVM configurations with optional PCA and within-fold scaling. The notebook evaluates the six selected classifiers on the 324-image holdout and averages their percentile ranks. Notebook 08 also displays a transformed *validation* percentage calculated from its own holdout AUC. The recorded 89.865% comes from the competition’s public evaluation.

## DenseNet121 classifier tuning and feature fusion

On the same frozen DenseNet121 features, five-fold stratified search on the fitting subset gave mean CV ROC-AUC of 0.768411 (logistic) and 0.756743 (RBF SVM). With the selected pipelines, the holdout yielded 0.760558 and 0.768088, respectively. The selected logistic configuration uses standard scaling and C = 0.01. The selected SVM uses C = 10 and gamma = 0.0001. After refitting on all labels, all-labelled AUCs were 0.956479 and 0.957468. The high refit AUCs describe the fitted data. Public scores for the refitted classifiers are unavailable. For the frozen DenseNet121 sigmoid baseline, the saved predictions for all 1,617 labelled images independently reproduces an **all-labelled ROC-AUC of 0.838483**. Its 324-image validation ROC-AUC remains 0.728313. The rounded summary gives a public score of 49.37%. The submission log gives 49.372%, implying approximately 0.746860 public ROC-AUC.

The multiview script averages global-average and global-max pooled features over eight orientations at 256 px to produce a 2,048-dimensional DenseNet121 feature vector. It evaluates DenseNet-only classifiers and rank ensembles, and supports additional fusion with EfficientNetB0 and EfficientNetV2B0 caches. I have no verified result for the full three-backbone fusion run. Multiview feature averaging happens before classification. Fine-tuning TTA averages predictions after classification.

## Fine-tuning, resolution, and inference views

DenseNet121 fine-tuning applies random right-angle rotations and horizontal flips during fitting and DenseNet’s ImageNet preprocessing. The network concatenates global-average and global-max pooled features with dropout and a regularized sigmoid. It trains the head for up to three epochs at 0.001, then fine-tunes the final dense block for up to six epochs with batch normalization frozen. The script selects checkpoints on validation AUC and averages sigmoid scores over eight views at inference.

| Run | Head validation | Fine-tuned single-view validation | Eight-view validation | Fitting ROC-AUC | All-labelled ROC-AUC | Public score | Implied public ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04, 224 px | 0.739755 | 0.870273 | 0.903183 | 0.973138 | 0.960501 | 86.172% | 0.930860 |
| 05, archived 256 px | 0.788974 | 0.900562 | 0.916663 | 0.980790 | 0.969300 | Unmatched | — |
| 06, 256 px control | 0.787893 | 0.904431 | 0.918619 | 0.980576 | 0.969515 | 91.184% | 0.955920 |
| 07, 256 px lower learning rate | 0.778282 | 0.869232 | 0.892449 | 0.958642 | 0.946059 | 85.558% | 0.927790 |

Run 04 gained 0.130518 validation AUC from fine-tuning before TTA and another 0.032910 from eight-view inference. Run 06 gained 0.014188 from eight-view inference. The 256 px control exceeded the recorded 224 px run by 0.015436 validation AUC with TTA. Both used the same recorded fine-tuning learning rate and view count. Replicated seeds and environments would help isolate a stable resolution effect. The cross-method gain over the original 160 px frozen baseline includes architecture, preprocessing, augmentation, resolution and inference changes.

The saved commands for runs 06 and 07 specify the same 256 px size, batch size 8 and one unfrozen block. The recorded fine-tuning learning rate changes from 2e-5 to 1e-5, with the original split and eight-view inference held fixed. Run 07 lost 0.026170 validation AUC and 5.626 public score points. One run per setting provides limited evidence of a learning-rate effect. Head-only AUC already differs by 0.009611 before fine-tuning, suggesting run-to-run variation that the protocol does not fully control.

The all-labelled minus implied public AUC differences were 0.013595 for run 06 and 0.018269 for run 07. The fully held-out local validation AUC was lower than implied public AUC for both runs. Sample composition, image-level splitting, and repeated selection on both local and public results can contribute. Geographical separation and the public subset’s label composition are unverified.

Saved predictions independently reproduced run 06 validation AUC and all-labelled AUC. Run 07’s validation AUC was read from its metrics JSON. The public scores for 06 and 07 are reported in the team notes; the available evidence lacks submission IDs. The 90.577% score reported for an archived 256 px run remains unmatched to run 05’s CSV. A separate all-labelled AUC of 0.969467 also differs from run 05’s saved 0.969300. Both discrepancies require the matching run and submission record.

## Ensembles

The individual five-baseline blends recorded validation AUCs of 0.8097 (equal weight), 0.8144 (tuned weights), and 0.8136 (equal ranks), with public scores of 66.425%, 67.974%, and 68.819%. The equal-weight improvement over frozen EfficientNetB0 had a recorded 95% bootstrap interval of [−0.0051, 0.0668], which spans zero.

Amy matched teammate scores by image ID and averaged continuous predictions. Different architectures can make complementary ranking errors. The recorded data show the three-family blend beating the five-family blend on the public subset, but the source of the improvement remains a hypothesis.

| Equal-weight candidate | Components and ownership | All-labelled ROC-AUC | Public score | Implied public ROC-AUC |
| --- | --- | ---: | ---: | ---: |
| Selected blend 1 | Anthony’s ResNet-18 B, Rion’s EfficientNet B0/B3, Amy’s DenseNet121 run 06 | 0.999679795 | 98.194% | 0.990970 |
| Top 3 | Takito’s ConvNeXt-Tiny, Mar’s Swin-Tiny, Anthony’s ResNet-18 B | 0.999993329 | 99.511% | 0.997555 |
| Five families | Top 3 plus Rion’s EfficientNet B0/B3 and Amy’s DenseNet121 run 06 | 0.999993329 | 99.246% | 0.996230 |

All three blends’ test predictions and all-labelled AUCs were independently reproduced from their component CSVs. The DenseNet121 run 06 and Rion EfficientNet validation exports cover the same 324 IDs, which were independently reproduced from the seed-42 stratified split. No independent common validation AUC is reported for these three team blends. The 99.511% value is recorded in Amy’s ensemble report and metrics without an independently accessible leaderboard entry. Public leaderboard tuning repeatedly selects against only 362 images. A high score on that subset can reflect selection effects, and private scores or independent group-based evaluation are needed for a stronger generalization claim.
