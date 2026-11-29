# Physiology-Informed Temporal Mamba for Left-Ventricle Segmentation in Echocardiography

**Subject:** AI-512 &nbsp;|&nbsp; **Team 5** &nbsp;|&nbsp; Mentor: Mr. Sahil

| Member | Entry number |
|---|---|
| Bhavya Rao | 2023CSB1291 |
| Atul Kharat | 2023CSB1105 |
| Nachiket Patil | 2023CSB1136 |

## Description
Automatic segmentation of the left-ventricle (LV) cavity in 2D echocardiography on the CAMUS dataset (500 patients,
apical 2- and 4-chamber views). We compare a U-Net baseline with Mamba (selective state-space) models:

| ID | Model | Idea |
|---|---|---|
| A0 | U-Net | Baseline, single frames (1.94M parameters) |
| A1 | Hybrid spatial Mamba U-Net | VMamba-style 4-direction visual state-space blocks at the two deepest encoder levels (3.39M) |
| A2 | Temporal Mamba U-Net | Bidirectional Mamba across the frames of the ED→ES clip at each deep feature position, semi-supervised with cavity-area smoothness and no-growth losses on unlabelled frames (3.05M) |
| A3 | Temporal Mamba + N1 + N2 (final) | **N1** myocardial area-conservation loss, **N2** cardiac-phase clock that scales Mamba's step size Δ (3.05M) |

Evaluation follows the brief: 11 metrics (Dice, IoU, HD95, ASD, HD, precision, recall, F1, accuracy, sensitivity,
specificity) on the LV cavity at ED and ES, paired Wilcoxon tests, temporal consistency, efficiency, and biplane
Simpson's EF in the demo application.

### Test results (official CAMUS split, good + medium quality images)
| Model | Dice ED | Dice ES | HD95 ES (mm) | HD ES (mm) | Inference |
|---|---|---|---|---|---|
| A0 U-Net | 0.950 | 0.930 | 3.55 | 4.17 | 6.0 ms / image |
| A1 Hybrid spatial Mamba | 0.950 | 0.930 | 3.57 | 4.17 | 36.7 ms / image |
| A2 Temporal Mamba | **0.951** | **0.933** | **3.29** | **3.89** | **2.7 ms / frame** |
| A3 Temporal + N1 + N2 (20 epochs) | 0.950 | 0.927 | 3.74 | 4.44 | 2.9 ms / frame |

Full per-metric tables, p-values and plots are in the report (`docs/`) and in `results/`.

## Repository layout
```
docs/          Problem statement, final report (IEEE), presentation (PDF + PPTX), LaTeX sources (Overleaf zips)
code/          Training and evaluation code (also imported by the engine) (U-Net, hybrid Mamba, temporal Mamba + N1/N2, metrics, plots)
models/        Trained weights (model.pt) + config + test results for each of the four models
results/       Per-run test outputs (summary.json, per_case.csv, temporal.json, qualitative.png) and report figures
engine/        FastAPI inference engine (loads every model, metrics, biplane EF)
ui/            Single-file web interface (index.html, no build step)
examples/      Five CAMUS test patients for the demo (both views, ED/ES and full clips)
setup_mac.sh   One-time environment setup      start.sh   Launch the app at http://127.0.0.1:8000
```

## Run the demo (deployable)
```bash
./setup_mac.sh        # creates .venv and installs requirements.txt (Linux works the same way)
./start.sh            # opens http://127.0.0.1:8000
```
The page runs all four models on an uploaded clip or a bundled test patient, shows contours, per-frame metrics,
temporal consistency and biplane EF (test patients). Weights are already in `models/`; GPU (CUDA or Apple MPS) is
used when available, otherwise CPU.

## Reproduce training
```bash
python code/get_camus.py camus                                 # downloads CAMUS into camus/
D="--data camus/database_nifti --split_dir camus/database_split"
python code/camus_unet_baseline.py $D --epochs 60                              # A0
python code/camus_mamba.py         $D --epochs 60                              # A1
python code/camus_temporal.py      $D --epochs 40                              # A2
python code/camus_temporal.py      $D --epochs 20 --w_myo 1.0 --clock phase    # A3
python code/compare_runs.py runs/unet_ws:U-Net runs/temporal_official:A2 runs/temporal_n1n2:Final --md cmp.md
```
Hardware used: NVIDIA RTX 4000 Ada (20 GB). Each run writes `summary.json`, `per_case.csv`, `temporal.json`,
`qualitative.png` and `model.pt`, as found in `results/` and `models/`.

## Data
CAMUS: Leclerc et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography",
IEEE TMI 2019 (CREATIS, Université de Lyon). The five example patients are included only for the demo; the full
dataset must be downloaded from the official source.
