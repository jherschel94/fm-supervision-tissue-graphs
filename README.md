# Foundation Model Supervision for Tissue Graph Node Features

Code for the MIDL 2027 submission *Beyond Semantic Labels: Foundation Model Supervision for Tissue Graph
Node Features*. A lightweight, fill-invariant node encoder (TAN) is trained to reproduce the embedding
that the pathology foundation model UNI produces for each superpixel. No labels are used for the encoder;
a graph attention network (GAT) is then trained on the frozen node embeddings for image-level (BACH,
BRACS) or node-level (BCSS) classification.

## Contents

| File | Purpose |
|---|---|
| `build_bach_graphs.py`, `build_bracs_graphs.py`, `build_bcss_graphs.py` | SLIC superpixels, region adjacency graphs, TAN crops/masks or UNI embeddings per superpixel |
| `attach_teacher.py` | Adds the UNI embeddings (teacher targets) to the TAN-crop pickle |
| `make_uni_avg.py` | Averages the mean-fill and white-fill UNI embeddings (frozen "average" teacher) |
| `check_segmentation.py` | Verifies that several graph pickles share the same superpixel segmentation |
| `run_experiment.py` | Trains and evaluates one configuration (encoder + GAT); resumable per seed/fold |
| `tissue_aware_network.py` | TAN (masked convolutions, attention pooling) |
| `train_tan_distill.py` | Student training: FM supervision, label training, ResNet18 student |
| `train_gnn_kfold.py`, `node_gnn.py` | Graph-level and node-level GAT |
| `main.py`, `foundation_encoders.py`, `bcss_utils.py`, `scratch_cnn.py`, `tan_unmasked.py`, `train_tan_extractor.py` | Shared helpers (superpixels, UNI loading, BCSS masks, baseline encoders) |
| `gather_results.py` | Collects all results into `summary.csv` |
| `check_all_results.py` | Writes every metric per run, with all seeds/folds, to `all_results.txt` |
| `stats_midl.py` | All significance tests of the paper (Welch / Nadeau–Bengio, Holm-corrected) |
| `count_flops.py`, `count_model_parameters.py` | Compute and parameter counts |
| `test_distill_pipeline.py`, `test_padding_invariance.py` | Self-tests on synthetic data |
| `scripts/` | Numbered shell scripts that reproduce all experiments |

## Installation

Python 3.9 with a CUDA GPU. All experiments in the paper were run on one RTX 5090 (32 GB) with 61 GB RAM.

```bash
conda create -n wsi python=3.9 && conda activate wsi
pip install -r requirements.txt
huggingface-cli login        # UNI (MahmoodLab/UNI) is gated: request access on Hugging Face first
```

Check the installation on synthetic data (a few minutes, no datasets or UNI access needed):

```bash
python test_distill_pipeline.py
python test_padding_invariance.py
```

## Data

| Dataset | Source | Expected folder |
|---|---|---|
| BACH | ICIAR 2018 BACH challenge | `$BACH` containing `Photos/{Benign,InSitu,Invasive,Normal}` |
| BRACS | BRACS RoI set | `$BRACS` containing `train/`, `val/`, `test/` |
| BCSS | Amgad et al., 2019 (colour-normalised version) | `$BCSS` containing `rgbs_colorNormalized/`, `masks/`, `meta/` |

Set the paths before running the scripts, e.g.:

```bash
export BACH=/data/BACH/ICIAR2018_BACH_Challenge
export BRACS=/data/BRACS/BRACS_RoI/latest_version
export BCSS=/data/BCSS
```

Optional variables: `GRAPHS` (default `graphs`), `RESULTS` (default `results`), `WORKERS` (data-loader
workers for FM supervision, default 8) and `LABEL_WORKERS` (for label training, default 4, which keeps
RAM below 61 GB on BRACS).

## Reproducing the paper

Run everything from the repository root:

```bash
bash scripts/reproduce_all.sh
```

or step by step:

| Script | What it does | Approx. time (RTX 5090) |
|---|---|---|
| `scripts/01_build_graphs.sh` | Superpixel graphs, TAN crops, UNI embeddings (mean, white, token pooling, context), teacher pickles, averaged teacher | ~1 day |
| `scripts/02_frozen_uni.sh` | Frozen UNI baselines: mean, white, average, context, token pooling | ~1 h |
| `scripts/03_tan.sh` | TAN with FM supervision, with labels, and with the token-pooling teacher (BRACS: 10 seeds for the main comparison) | ~4 days |
| `scripts/04_resnet18.sh` | ResNet18 student, with labels and with FM supervision | ~2 days |
| `scripts/05_fill_ablation.sh` | TAN supervised by a single fill (mean or white) | ~3 days |
| `scripts/06_cross_task.sh` | BRACS-trained encoders (seeds 5–9), frozen, evaluated on BCSS and BACH | ~5 h |
| `scripts/07_evaluate.sh` | `summary.csv`, `all_results.txt`, `all_pvalues.txt` | minutes |

Every run is resumable: finished seeds (`seeds_done.jsonl`) and folds (`paired_results.csv`) are skipped
when a script is restarted. Each seed or fold runs in its own process to keep memory bounded. Failed runs
print a line starting with `!!! FAILED`, so `grep FAILED` on the log shows what to rerun.

Run a long step in the background with a log, e.g.:

```bash
nohup bash scripts/03_tan.sh > tan.log 2>&1 &
```

### Protocols

* **BRACS, BCSS:** official / institution split, one process per seed (`--seed s --n-seeds 1`).
* **BACH:** 5×3 repeated cross-validation, one fold per process (`--max-new 1`, called 15 times).
  Batches are capped at 8·10⁶ padded pixels for TAN (`--max-batch-pixels 8000000`) because the largest
  BACH superpixels exceed GPU memory otherwise.
* **BCSS:** all cross-entropy losses use inverse-frequency class weights (`--class-balance`).

## Result folders and the paper

Each run writes a folder `results/<name>/` with `config.json`, `result.json`,
`seeds_done.jsonl` (BRACS, BCSS) or `paired_results.csv` (BACH), and, with `--save-students`, the
trained encoders `student_seed<N>.pt`.

| Paper | Folder (`<ds>` = `bach`, `bracs`, `bcss`) |
|---|---|
| UNI, mean / white fill (frozen) | `<ds>_uni_mean`, `<ds>_uni_white` |
| UNI, average (frozen) | `bracs_uni_avg`, `bcss_uni_avg` |
| UNI, context / token pooling (frozen) | `<ds>_uni_context`, `<ds>_uni_tokenpool` |
| TAN, labels | `<ds>_tan` |
| **TAN, FM** (averaged teacher, proposed) | `<ds>_tan_distill_multi` |
| TAN, FM, single fill (ablation) | `bracs_tan_distill_{mean,white}`, `bcss_tan_distill_{mean,white}` |
| TAN, FM, token-pooling teacher | `<ds>_tan_distill_tok` |
| ResNet18, labels / FM | `<ds>_resnet18`, `<ds>_resnet18_distill_multi` |
| Cross-task BRACS → BCSS (labels / FM) | `xfer_bracs2bcss_tan`, `xfer_bracs2bcss_tan_distill_multi` |
| Cross-task BRACS → BACH, one folder per encoder | `xfer_bracs2bach_tan_s{5..9}`, `xfer_bracs2bach_tan_distill_multi_s{5..9}` |

`multi` refers to the averaged mean-fill and white-fill teacher (`--teachers uni_mean uni_white`).

Reported metrics: accuracy and macro-F1 (node level on BCSS); additionally balanced accuracy, weighted
F1 and, on BCSS, pixel accuracy and pixel macro-Dice. Standard deviations are population std over
seeds (BRACS, BCSS) and sample std over folds (BACH). Because GPU training is not bit-deterministic,
reruns of the same seed can differ slightly from the published numbers.

## Running a single configuration

```bash
python run_experiment.py graphs/bracs_tan_teachers.pkl --mode tan_distill --teachers uni_mean uni_white \
       --tan-batch-size 64 --seed 0 --n-seeds 1 --out results/bracs_tan_distill_multi
```

Main options of `run_experiment.py`:

| Option | Meaning |
|---|---|
| `--mode frozen` | GAT on precomputed embeddings (UNI pickles) |
| `--mode tan` / `resnet18` | Encoder trained with labels |
| `--mode tan_distill` / `resnet18_distill` | Encoder trained with FM supervision; `--teachers` selects the target(s) |
| `--mode frozen_student --student-ckpt PATH` | Saved encoder, frozen, GAT trained on a new dataset |
| `--class-balance` | Inverse-frequency class weights |
| `--max-batch-pixels N` | Close a batch early above N padded pixels |
| `--save-students` | Save each trained encoder as `student_seed<N>.pt` |
| `--seed`, `--n-seeds` | Official split: which seeds to run |
| `--max-new N` | Cross-validation: run at most N new folds, then exit |

`python run_experiment.py --help` lists all options with their defaults (GAT: 3 layers, 4 heads, hidden
size 64, dropout 0.3, Adam 10⁻³; encoder: AdamW 10⁻⁴, weight decay 10⁻³, at most 75 epochs, patience 15).

## Compute and parameter counts

```bash
python count_model_parameters.py --num-classes 7
python count_flops.py graphs/bach_tan_raw.pkl --n-crops 300
```

The masked computation of TAN requires about 0.10 GFLOPs per superpixel; the dense GPU implementation
used for training executes about 0.28 GFLOPs.

## Citation

```bibtex
@inproceedings{herschel2027beyond,
  author    = {Herschel, Jan and von Gladiss, Anselm},
  title     = {Beyond Semantic Labels: Foundation Model Supervision for Tissue Graph Node Features},
  booktitle = {Medical Imaging with Deep Learning (MIDL)},
  year      = {2027},
  note      = {under review}
}
```

TAN: Herschel and von Gladiss, *TAN: A Size- and Form-Adaptive Masked-Convolution Encoder for Tissue
Graphs*, arXiv:2610.23475.
