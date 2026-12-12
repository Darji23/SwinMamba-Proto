# SwinMamba-Proto

Code, configuration and training logs for **SwinMamba-Proto**, a two-stage framework for bi-temporal
building damage classification on xBD (no-damage, minor-damage, major-damage, destroyed).
It combines Swin Transformer features, a four-direction SS2D Mamba fusion head, supervised
pre-training (Stage 1) and episodic prototype-based metric learning (Stage 2).

The whole experiment runs from one entry point:

```
prep  ->  splits  ->  stage1  ->  stage2  ->  evaluate
```

## Repository layout

```
.
├── run_pipeline.py          single entry point (all steps, all options)
├── fsl/
│   ├── config.py            every hyper-parameter and path; swinmamba / baseline presets
│   ├── env.py               CUDA + mamba_ssm path setup, seeding
│   ├── data_prep.py         xBD labels -> building crops (15 px padding) -> 256 px -> split CSVs
│   ├── splits.py            split lists (building and image IDs) + image-overlap report
│   ├── datasets.py          paired pre/post augmentation, pair dataset, episodic N-way K-shot dataset
│   ├── models.py            Swin backbone, SS2D Mamba, SwinMamba-Proto model, Siamese Swin baseline
│   ├── losses.py            prototypical, prototype separation, SupCon, per-class focal
│   ├── engine.py            episode step, prototype building, validation, plots
│   ├── stage1.py            Stage 1: supervised pre-training (SwinMamba-Proto only)
│   ├── stage2.py            Stage 2: episodic prototype-based training
│   └── evaluate.py          validation + test metrics, confusion matrices, t-SNE
├── jobs/run_pipeline.slurm  SLURM script used on the HPC cluster
├── analysis/                xBD class distribution
├── experiments/             training logs (*.log), metric reports and figures of each run
│   ├── Experiment01/          earlier faulty implementation (not reported in the paper)
│   ├── Experiment02/          Exp 02: Siamese Swin-Tiny baseline
│   ├── Experiment03/          Exp 03: Swin-Tiny + SS2D Mamba fusion
│   └── Experiment04/          Exp 04: SwinMamba-Proto (final)
├── requirements.txt
└── LICENSE
```

Running the pipeline creates `outputs/` with `models/`, `reports/`, `analysis/`, `splits/` and `logs/`.

## Results (test set)

| Experiment | Model | Macro F1 | Weighted F1 |
|---|---|---|---|
| Exp 02 | Siamese Swin-Tiny baseline | 0.6844 | 0.8237 |
| Exp 03 | Swin-Tiny + SS2D Mamba fusion | 0.7202 | 0.8479 |
| Exp 04 | **SwinMamba-Proto** | **0.7706** | **0.8803** |

Per-class reports, confusion matrices and t-SNE plots are in `experiments/*/reports/`.
`Experiment01/` is an earlier implementation with a faulty configuration; it is kept for completeness
but is not a reported result.

### Training logs

| Folder | SLURM job | What it is |
|---|---|---|
| Experiment01 | 25337 | earlier implementation (not reported) |
| Experiment02 | 25319, 25411 | Exp 02 baseline runs |
| Experiment03 | 25599 | Exp 03 |
| Experiment04 | 25891 | Exp 04 Stage 1 (completed, best val Macro F1 0.7209); Stage 2 then stopped on a bug since fixed |
| Experiment04 | 26241 | Exp 04 Stage 2 attempt, stopped by a DataLoader worker error |
| Experiment04 | 26246 | Exp 04 Stage 2 from the Stage 1 checkpoint: the reported results |

The original per-run scripts were consolidated into `fsl/` and `run_pipeline.py` with the same
settings; the Stage 1 and Stage 2 code follows the scripts behind jobs 25891 and 26246.

## Setup

```bash
pip install -r requirements.txt
```

The model needs the mamba-ssm 2.3.1 CUDA kernels. Either `pip install mamba-ssm==2.3.1 --no-build-isolation`,
or build it from source next to this README (the scripts look for `./mamba-main` first):

```bash
git clone --branch v2.3.1 https://github.com/state-spaces/mamba.git mamba-main
cd mamba-main && MAMBA_FORCE_BUILD=TRUE pip install --no-build-isolation -e . && cd ..
```

The baseline does not need mamba-ssm.

## Data

Download xBD from https://xview2.org and put it at `../xbd` relative to this folder
(or set `XBD_ROOT` / pass `--xbd-root`). The folder must contain `master/images` and `master/labels`.
Data preparation writes the building crops and the `{dataset,train,val,test}_index.csv` files there.

## Running

```bash
python run_pipeline.py                       # SwinMamba-Proto: prep, splits, Stage 1, Stage 2, evaluate
```

```bash
python run_pipeline.py --model baseline      # Siamese Swin-Tiny baseline (Exp 02)
```

```bash
python run_pipeline.py --steps splits        # split lists + overlap report only
```

```bash
python run_pipeline.py --steps evaluate --checkpoint path/to/swinmamba_fsl_best.pth
```

On a SLURM cluster: `sbatch jobs/run_pipeline.slurm` (extra arguments go to `run_pipeline.py`).

Other options: `--steps`, `--xbd-root`, `--output-dir`, `--swin-checkpoint`, `--stage1-ckpt`,
`--num-workers`, `--max-epochs`, `--stage1-epochs`, `--episodes-per-epoch`, `--force`.
Steps whose outputs already exist (data preparation, Stage 1) are skipped unless `--force` is given.

## Main settings (SwinMamba-Proto)

| | |
|---|---|
| Backbone | Swin-Base (`swin_base_patch4_window7_224`, ImageNet), 256 px input |
| Fusion | concat(pre, post, \|pre − post\|) -> 1×1 conv (256) -> 4-direction SS2D Mamba (d_state 32) -> GAP |
| Stage 1 | per-class focal loss (γ = 1, 4, 3, 2), AdamW 1e-4, OneCycle, batch 64 × 4 accumulation, ≤ 20 epochs, patience 8 |
| Stage 2 | 4-way 15-shot 10-query, 200 episodes/epoch, AdamW 3e-5, cosine to 1e-6, ≤ 50 epochs, patience 8 |
| Loss (Stage 2) | prototypical + 0.1 · SupCon (τ = 0.20) + 0.05 · prototype separation (margin 2.0) |
| Inference | nearest class prototype; prototypes from ≤ 5,000 training buildings per class (seed 42) |
| Software | Python 3.11.7, PyTorch 2.6.0, CUDA 12.6, timm 1.0.3, mamba-ssm 2.3.1; one NVIDIA H100 |

All values, and the baseline's differences, are in `fsl/config.py`.

## Data split

The split is made at the building level: a class-stratified 70 / 15 / 15 `train_test_split`
with `random_state=42` (`fsl/data_prep.py`). Buildings from the same source image can therefore
fall into more than one partition. `python run_pipeline.py --steps splits` writes into `outputs/splits/`:

- `{train,val,test}_buildings.csv`: building, source image, event and class of every sample;
- `{train,val,test}_images.txt`: the source-image IDs in each partition;
- `split_overlap_report.txt`: images and events shared between partitions;
- `{val,test}_clean_buildings.csv`: buildings whose source image has no training building.

Seeding: the original runs seeded Python `random` and NumPy with 42 (and 42 + epoch during Stage 2);
`run_pipeline.py` additionally seeds PyTorch at start-up. GPU Mamba kernels are not bit-deterministic,
so re-runs give close but not identical numbers.

## Model weights

The trained model weights were not retained and are not available. The code, configuration
(`fsl/config.py`) and training logs (`experiments/`) document how each reported model was trained.

## Citation

If you use this code, please cite:

> Darji, A., Goel, P., Garg, D., Bade-Gite, S., and Pradhan, B. SwinMamba-Proto: A Swin Transformer–Mamba
> Framework with Prototype-Based Metric Learning for Building Damage Classification from Bi-Temporal
> Satellite Imagery. *Manuscript under review.*
