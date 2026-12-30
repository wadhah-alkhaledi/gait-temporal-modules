# Temporal Modeling in Open-Set Smartphone Gait Verification

Code and per-seed results for the article *"Temporal Modeling in Open-Set Smartphone Gait Verification: A Controlled Comparison of Bidirectional Mamba Variants"*.

Seven temporal modules are compared on the same convolutional front-end, with the same triplet-loss training and scoring: LSTM, BiLSTM, GRU, Transformer, unidirectional Mamba, and bidirectional Mamba (BiMamba) with separate or shared weights. Encoders are evaluated under the open-set protocol on WhuGAIT and OU-ISIR, and the window length is examined on NJUPT Datasets II and III.

No dataset files are included in this repository (see [Data](#data)).

## Repository layout

```
src/          Models, data loading, preprocessing, training and scoring
experiments/  One script per experiment of the article; each run writes one JSON file
analysis/     Collection of runs, statistical tests and Figure 1
results/      Per-seed results behind the tables and figures of the article
LICENSES/     Licence of the third-party mamba-minimal implementation
```

### src/

| File | Content |
|---|---|
| `encoders.py` | CNN front-end and the seven temporal modules (Section 3.2, Table 1) |
| `mamba_minimal.py` | Pure-PyTorch Mamba layer, used on the CPU (from mamba-minimal, Apache 2.0) |
| `data.py` | Loaders for WhuGAIT, OU-ISIR and NJUPT Datasets II and III |
| `preprocessing.py` | Butterworth filter, sliding windows, channel standardization |
| `training.py` | Subject split, triplet loss, in-batch triplet selection, random and P × K batches (Section 3.3) |
| `metrics.py` | Equal error rate, Euclidean and SVM scoring, enrollment–test divisions, overlap measure (Sections 3.1, 3.4) |

### experiments/

| File | Article | Content |
|---|---|---|
| `compare_encoders.py` | Tables 2, 3, 9; Figure 1 | Seven encoders on WhuGAIT and OU-ISIR; three scoring methods; random or P × K batches |
| `sequence_length.py` | Table 7 | 128-step variant (max pooling removed from the front-end) |
| `division_check.py` | Table 5 | Random versus time-separated enrollment–test division; overlap measure |
| `overlap_check.py` | Tables 6, 10 | Random division, overlap-free division, and overlap-free division with restricted impostors |
| `njupt_window_length.py` | Table 8 | Windows of 128 and 512 samples on NJUPT Datasets II and III |
| `timing.py` | Table 4 | GPU latency, throughput and memory; CPU latency |
| `common.py` | – | Shared setup of the experiments |

### analysis/

| File | Article | Content |
|---|---|---|
| `collect_results.py` | – | Merges the JSON files of an experiment into one CSV (EER in %) |
| `significance_tests.py` | Section 3.5 | Paired t and Wilcoxon tests, Holm adjustment, Cohen's d with 95% CI; one-sample tests; scoring comparisons |
| `make_figures.py` | Figure 1 | EER bar chart |

### results/

| File | Article | Content |
|---|---|---|
| `whugait_main_10seeds.csv` | Table 2, Figure 1 | WhuGAIT, 7 encoders × seeds 0–9 |
| `ouisir_main.csv` | Tables 3, 9; Figure 1 | OU-ISIR, P × K batches (seeds 0–9) and random batches (seeds 0–4) |
| `division_check_whugait_ouisir.csv` | Table 5; Section 3.1 | Random and file-based division, seeds 0–4 |
| `overlap_check_ouisir.csv` | Tables 6, 10 | Random, overlap-free and restricted-impostor scoring, seeds 0–9 |
| `sequence_length_128steps.csv` | Table 7 | 128-step variant, seeds 0–4 |
| `njupt_window_length.csv` | Table 8 | NJUPT II and III, L = 128 and 512, seeds 0–4 |
| `timing_3repeats.csv` | Table 4 | Three repeats of the cost measurements |

Column names: `eer_euclid` (Euclidean scoring), `eer_svm_original` (SVM in the original setting: no standardization, γ = 1.0), `eer_svm_scaled` (standardized SVM, γ = "scale"). In the division and overlap checks, these names carry the prefix of the division (`random_`, `file_`, `nooverlap_`, `nooverlap_restricted_`); `protocol_eer_euclid` is the Euclidean EER of the main-comparison scorer on the same model and equals `random_eer_euclid`. All EERs are in %; `*_overlap_share` columns are fractions. The `gpu` column records the GPU of each run.

## Installation

The experiments used Python 3.13, PyTorch 2.10.0 with CUDA 13.0, mamba-ssm 2.3.2.post1 and causal-conv1d 1.7.0 on NVIDIA GPUs (Tesla T4, L4, A100; Section 3.3 of the article).

```
pip install -r requirements.txt
```

The fused Mamba kernels (`--backend fast`, used for all results of the article) need mamba-ssm and a CUDA GPU. Without them, the Mamba encoders run with the pure-PyTorch implementation (`--backend minimal`), which is slower. Its layers contain their own normalization weights, so the parameter counts of the Mamba-based encoders are slightly higher than in Table 1 (for example, 593,728 instead of 593,216 for CNN-BiMamba).

## Data

- **WhuGAIT**: Dataset #1 of Zou et al. (2020), https://github.com/qinnzou/Gait-Recognition-Using-Smartphones. Pass the folder that contains `train/` and `test/` with `--data`.
- **OU-ISIR**: the pre-segmented version distributed by Zou et al. (2020). The OU-ISIR inertial gait data (Ngo et al., 2014) are provided by the Institute of Scientific and Industrial Research, Osaka University, under their own terms of use. Pass the folder that contains `train/` and `test/` with `--data`.
- **NJUPT Datasets II and III**: IEEE DataPort, doi:10.21227/3n2q-w610. Pass the folder that contains `Dataset_II` and `Dataset_III` with `--data`.

## Running the experiments

Commands are run from the repository root. Encoders: `cnn_bimamba`, `cnn_bimamba_tied`, `cnn_mamba_uni`, `cnn_gru`, `cnn_lstm`, `cnn_transformer`, `cnn_bilstm`. Each script lists its options with `--help`.

```
# Main comparison (Tables 2, 3 and 9), seeds 0-9
python experiments/compare_encoders.py --arch cnn_bimamba --seed 0 --dataset whugait --data "data/WhuGAIT/Dataset #1" --out runs/whugait_cnn_bimamba_0.json
python experiments/compare_encoders.py --arch cnn_bimamba --seed 0 --dataset ouisir --sampler pk --data data/OU-ISIR --out runs/ouisir_pk_cnn_bimamba_0.json

# 128-step variant (Table 7), seeds 0-4
python experiments/sequence_length.py --arch cnn_bimamba --seed 0 --dataset whugait --data "data/WhuGAIT/Dataset #1" --out runs/whugait_128_cnn_bimamba_0.json

# Enrollment-test division (Tables 5, 6 and 10)
python experiments/division_check.py --arch cnn_bimamba --seed 0 --dataset whugait --data "data/WhuGAIT/Dataset #1" --out runs/division_cnn_bimamba_0.json
python experiments/overlap_check.py --arch cnn_bimamba --seed 0 --dataset ouisir --sampler pk --data data/OU-ISIR --out runs/overlap_cnn_bimamba_0.json

# NJUPT window length (Table 8), L = 128 or 512
python experiments/njupt_window_length.py --arch cnn_bimamba --seed 0 --dataset njupt2 --window 512 --data data/NJUPT --out runs/njupt2_512_cnn_bimamba_0.json

# Computational cost (Table 4), repeats 0-2
python experiments/timing.py --repeat 0 --out runs/timing_0.csv

# Merge the runs of one experiment into a CSV (EER in %)
python analysis/collect_results.py "runs/whugait_*.json" whugait_runs.csv
```

Retraining with the same code and seeds does not reproduce the EERs exactly (Section 4.4 of the article).

## Statistics and Figure 1 from the results

```
# Paired comparisons of CNN-BiMamba with each encoder
python analysis/significance_tests.py results/whugait_main_10seeds.csv tests_whugait.csv
python analysis/significance_tests.py results/ouisir_main.csv tests_ouisir.csv --filter sampler=pk
python analysis/significance_tests.py results/overlap_check_ouisir.csv tests_overlap.csv --metrics nooverlap_eer_euclid,nooverlap_eer_svm_scaled
python analysis/significance_tests.py results/njupt_window_length.csv tests_njupt2_512.csv --filter dataset=njupt2 window=512.0

# One-sample tests against the published M-GaitFormer EERs, and CNN-BiMamba's scoring methods
python analysis/significance_tests.py results/whugait_main_10seeds.csv onesample_whugait.csv --metrics eer_euclid --published 3.42,9.62
python analysis/significance_tests.py results/whugait_main_10seeds.csv scoring_whugait.csv --scoring

# Figure 1
python analysis/make_figures.py results/whugait_main_10seeds.csv results/ouisir_main.csv Figure1_EER.png
```

## Licence

Copyright (c) 2026 Wadhah A. B. S. Alkhaledi. This work is licensed under the Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0); see `LICENSE`. Commercial use is not permitted.

`src/mamba_minimal.py` is from mamba-minimal (https://github.com/johnma2006/mamba-minimal) and remains under the Apache License 2.0 (`LICENSES/mamba-minimal_Apache-2.0.txt`).

## Citation

[To be added after publication.]
