# Reproducibility

The reference environment uses Python 3.13.2 and the package versions in `requirements.txt`. The notebooks were originally run with Python 3.13.1–3.13.5. Exact reproduction can vary because the original dependency versions, hardware, and determinism settings were only partially recorded. Keras may download ImageNet weights on the first run.

From the repository root, create and activate a virtual environment with Python 3.13, install `requirements.txt`, and start Jupyter in the notebooks directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Set-Location notebooks
python -m jupyterlab
```

## Local data and notebooks

The course dataset is required for training and evaluation. If you have authorized access, place the labelled PNGs and `data.csv` under `data/train/` and unlabelled PNGs under `data/test/`. The label CSV uses `index,label`. Retain the original label row order, and use the original `configs/splits/train.csv` and `val.csv` if available.

1. Run `01_data_exploration.ipynb` to check images and generate the stratified 80/20 split using seed 42. Preserve existing split files before running because this notebook regenerates them.
2. Run notebooks 02 and 03 for the basic and augmented CNNs.
3. Run notebooks 04 through 06 for frozen MobileNetV2, EfficientNetB0 and DenseNet121.
4. Run notebook 07 after those models, submissions and feature caches have been generated. It evaluates the five baselines and their blends.
5. Use notebook 08 for the standalone multiview EfficientNet experiment, or notebooks 09 then 10 for resumable feature extraction and classifier search.
6. Use notebook 00 separately to record leaderboard submissions. It uses the local `results/submission_log.csv`.

The notebooks write models, figures and data-derived files under `results/`, `assets/`, and `configs/`. Run in a separate local workspace or back up existing outputs before executing cells that save to fixed paths. The five historical aggregate JSON reports in `results/` are tracked. A rerun may change them.

## Multiview EfficientNet

Open notebooks 08–10 from the repository root or `notebooks/`. Notebook 08 invokes this standalone command from the repository root. It recreates the stratified 80/20 split from the original label row order using seed 42.

```text
python src/kiln_multiview.py --data data --output results/multiview --backbones efficientnetb0 efficientnetv2b0 --views 8 --batch-size 8
```

Notebook 09 is a separate, resumable entry point. Run both backbones with eight views to populate the matching labelled and test caches under `data/.multiview_cache/`. Notebook 10 reuses those batch files for five-fold stratified classifier search. Keep the image files and their order and modification times, TensorFlow/Keras versions, view settings, and batch size consistent. Both notebooks read the saved split when both split files are present and otherwise recreate it with seed 42. If notebook 10 cannot find a matching cache, rerun notebook 09 under the intended settings.

Notebook 09 writes to `results/multiview_modular/` and notebook 10 writes to `results/cached_optimization/`. Notebook 08 writes separate results and leaves the resumable cache untouched. The cache and prediction files are created locally when you run the notebooks.

## DenseNet121 scripts

Run the following from the repository root, or point the script path back to the checkout when running from a separate local workspace with the same data layout. Fine-tuning reads the saved split when both CSVs exist and otherwise recreates a seed-42 stratified split.

```text
python experiments/densenet121/train_finetuned_densenet121.py --size 256 --batch-size 8 --fine-lr 2e-5 --unfreeze-blocks 1 --output-dir experiments/runs/06
python experiments/densenet121/train_finetuned_densenet121.py --size 256 --batch-size 8 --fine-lr 1e-5 --unfreeze-blocks 1 --output-dir experiments/runs/07
```

The 224 px run uses `--size 224` with the run 06 settings and a separate output directory. `train_frozen_densenet121.py` requires both split CSVs and corresponds to notebook 06. `optimize_frozen_classifiers.py` uses frozen feature extraction and stratified five-fold search. `evaluate_multiview_ensemble.py` extracts the DenseNet features itself. Its fusion stage requires matching EfficientNetB0 and EfficientNetV2B0 caches under `data/.multiview_cache/` from notebook 09. Complete extraction for both backbones before running the fusion stage. A complete fusion run and its metrics remain unverified.

## Score averaging

Pass authorized prediction CSVs to the averaging script. All input files must have unique scores for the same 724 IDs and columns `index,score`. Create the local output directory first and choose a filename that does not already exist.

```text
python experiments/ensemble/average_selected_models.py experiments/runs/top3.csv path/to/convnext.csv path/to/swin.csv path/to/resnet18.csv
```

Use Takito’s combined-search winner, Mar’s tuned 224 px eight-view submission, and Anthony’s run B for the Top 3 blend. The retrospective AUC script is for the separate 98.194% blend. Supply the original run 06 checkpoint and metrics, and the authorized all-labelled Anthony and Rion predictions as `anthony_train.csv` and `rion_train.csv`.

```text
python experiments/ensemble/calculate_ensemble_auc.py --run-dir path/to/06 --inputs-dir path/to/authorized-predictions --data-dir data/train
```

## Follow-up ensembles

Use authorized local component prediction files with the same 724 image IDs and the columns `index,score`. For equal probabilities, use the default averaging method. To reproduce the equal logit comparison, pass `--method logit`. For the 99:1 probability blend, supply the DINOv2 file first and pass `--weights 0.99,0.01`.

```sh
python experiments/ensemble/average_selected_models.py .local/probability.csv .local/dino.csv .local/convnext.csv .local/swin.csv
python experiments/ensemble/average_selected_models.py .local/logit.csv .local/dino.csv .local/convnext.csv .local/swin.csv --method logit
```

The frozen-feature experiment additionally requires compatible PyTorch and torchvision builds. DINOv2 loads through the official PyTorch Hub repository. The recorded run used PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu. The script downloads pretrained weights and processes the course images locally. Choose a new output directory under the ignored `.local/` folder.

```sh
python experiments/ensemble/nested_oof.py --train .local/train.zip --test .local/test.zip --output .local/nested-oof
```

The two course ZIPs should contain `train/data.csv`, `train/K####.png`, and `test/K####.png` in their respective archives. The run writes fold metrics, a run record, individual out-of-fold predictions, and a submission CSV. Keep the individual predictions and the course dataset local.
