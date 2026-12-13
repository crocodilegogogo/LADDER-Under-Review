# LADDER

[![Python](https://img.shields.io/badge/Python-3.8-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.1-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-GPU%20required-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)

Official PyTorch implementation of **Learnable Wavelet Decomposition with Adaptive Routing for Noise-Robust Rotating Machinery Fault Diagnosis**.

LADDER learns how to decompose a machinery signal and which features to use for classification. The manuscript is under review. It reports results on six public datasets at six signal-to-noise ratios (SNRs).

[Method](#method-overview) · [Results](#paper-reported-results) · [Setup](#requirements) · [Datasets](#datasets) · [Training](#training-ladder) · [Evaluation](#evaluation-from-saved-checkpoints) · [Outputs](#outputs)

## Method Overview

![LADDER architecture showing learnable wavelet decomposition and adaptive routing](LADDER.png)

The [LADDER model](src/classifiers/compare/LADDER.py) uses eight lifting levels. At each level, learned prediction and update operators produce approximation and detail features. One routing module decides which subbands to decompose further and which to aggregate at the current level. A second module selects a readout level for each input after the network has computed all eight levels.

- **Training.** With `model.train()`, the default forward pass uses soft Gumbel-Softmax weights. The loss combines cross-entropy with two penalties at each level, both weighted by 0.01. They penalize the mean absolute detail coefficient and the absolute difference between the means of the approximation and the level input.
- **Evaluation.** With `model.eval()`, the default forward pass uses hard, one-hot routing for subbands and readout levels. Gumbel sampling remains active, so repeated evaluations of a checkpoint can differ. An explicit `test_flag` overrides the default for LADDER.

## Paper-Reported Results

The table lists the five-fold mean accuracies (%) reported in the manuscript. Each column uses the same SNR for training and testing. These values are the paper's reference results and have not been recomputed with the updated evaluation code.

| Dataset | -10 dB | -8 dB | -6 dB | -4 dB | -2 dB | 0 dB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CWRU | 89.33 | 94.30 | 98.23 | 99.17 | 99.73 | 99.83 |
| XJTU | 80.00 | 90.89 | 96.41 | 98.91 | 99.53 | 99.90 |
| SEU | 78.10 | 80.87 | 85.27 | 94.83 | 96.17 | 96.73 |
| MFPT | 97.12 | 98.51 | 98.52 | 98.65 | 99.50 | 99.91 |
| PU | 61.45 | 68.52 | 74.74 | 76.40 | 81.89 | 89.39 |
| IMS | 71.03 | 73.95 | 77.34 | 80.45 | 83.19 | 86.36 |

The arithmetic mean across the 36 dataset–SNR combinations is **88.75%**. Parameter counts depend on the input feature extractor and the number of output classes. The default model has 76,990 trainable parameters for CWRU and 98,243 for PU.

## Requirements

Use a CUDA-capable GPU. The training and evaluation code calls `.cuda()` directly.

> **GPU selection.** [src/main.py](src/main.py) sets `CUDA_VISIBLE_DEVICES` to `"1"`. If your only GPU is device 0, change this value to `"0"` before running the script. The assignment in the script overrides the value set in the shell.

The reference environment uses Python 3.8.16 and PyTorch 2.4.1. From the repository root, create an environment and install a CUDA build of PyTorch compatible with your driver. The following example uses CUDA 12.1. The final command should print the PyTorch version and `True`.

```bash
conda create -n ladder python=3.8.16 -y
conda activate ladder
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.23.5 pandas==2.0.0 scipy==1.10.1 \
    scikit-learn==1.2.2 matplotlib==3.7.1 seaborn==0.12.2 \
    tqdm==4.65.0 gdown==5.2.2
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The default XJTU and PU downloads require a command-line RAR extractor. IMS also requires `7z` or `7zz` for a nested archive. Install a version with RAR support or provide a separate RAR extractor such as `unrar`. The XJTU downloader uses `gdown` for the multipart archive.

## Repository Structure

| Path | Contents |
| --- | --- |
| [LADDER.png](LADDER.png) | Architecture diagram |
| [src/main.py](src/main.py) | Training, cross-validation and checkpoint evaluation |
| [src/classifiers/compare/](src/classifiers/compare/) | LADDER and comparison models |
| [src/utils/constants.py](src/utils/constants.py) | Command-line defaults, dataset settings and model construction |
| [src/utils/download_datasets.py](src/utils/download_datasets.py) | Dataset checks, downloads and extraction |
| [src/utils/utils.py](src/utils/utils.py) | Prediction, metric computation and reporting |
| `datasets/` | Data directory created during download or populated manually |
| `src/saved_model/` and `src/logs/` | Checkpoints and experiment outputs created at runtime |

**Run the remaining commands from `src/`.**

```bash
cd src
```

## Datasets

`main.py` checks each requested dataset and attempts to download missing data into `../datasets/`. To inspect the local files without downloading anything, use the first command below. The second command prepares CWRU only.

```bash
python -m utils.download_datasets --datasets CWRU_10 XJTU SEU MFPT PU IMS --check-only
python -m utils.download_datasets --datasets CWRU_10
```

Set `LADDER_AUTO_DOWNLOAD=0` to disable automatic downloads in `main.py`. The same completeness checks apply to manually prepared datasets. Set `LADDER_KEEP_DATASET_ARCHIVES=1` to retain downloaded archives. Follow each provider's terms of use and citation requirements.

Window length and stride are measured in samples. The final column gives the number of windows reported in the paper.

| CLI name | Dataset | Classes | Window | Stride | Paper windows |
| --- | --- | ---: | ---: | ---: | ---: |
| `CWRU_10` | [Case Western Reserve University](https://engineering.case.edu/bearingdatacenter/download-data-file) | 10 | 1,024 | 1,024 | 3,000 |
| `XJTU` | [XJTU-SY](https://biaowang.tech/xjtu-sy-bearing-datasets/) | 15 | 1,024 | 1,024 | 1,920 |
| `SEU` | [Southeast University](https://github.com/cathysiyu/Mechanical-datasets) | 9 | 1,024 | 1,024 | 3,000 |
| `MFPT` | [Machinery Failure Prevention Technology](https://www.mfpt.org/fault-data-sets/) | 3 | 1,024 | 512 | 5,421 |
| `PU` | [Paderborn University](https://mb.uni-paderborn.de/kat/forschung/bearing-datacenter/data-sets-and-download) | 14 | 2,048 | 1,024 | 15,684 |
| `IMS` | [University of Cincinnati, IMS](https://data.nasa.gov/dataset/ims-bearings) | 2 | 1,024 | 2,048 | 14,600 |

### File layout and label definitions

Keep the directory names and filename capitalization used by the downloader. Some datasets require more files for the completeness check than the experiment uses.

- **[CWRU](src/utils/CWRU/preprocess_raw_data.py)** expects 40 MAT files directly under `datasets/CWRU_10/`. The loader reads drive-end variables containing `DE_time`. The default `legacy` variant reproduces the historical `1750-0.000-Normal.mat`. To use the unmodified official recording, set `LADDER_CWRU_VARIANT=official` for preparation, training and evaluation.
- **[XJTU](src/utils/XJTU/preprocess_raw_data.py)** uses three operating conditions with five bearings each under `datasets/XJTU/`. Each bearing is a separate class. The loader takes the last four numerically sorted CSV files per bearing and reads `Horizontal_vibration_signals`.
- **[SEU](src/utils/SEU/preprocess_raw_data.py)** reads `datasets/SEU/bearingset/` and `datasets/SEU/gearset/`. It assigns label 0 to healthy recordings, labels 1–4 to bearing faults and labels 5–8 to gear faults. The same fault type has the same numeric label across both operating conditions.
- **[MFPT](src/utils/MFPT/preprocess_raw_data.py)** uses three baseline, three outer-race and seven inner-race MAT files in `datasets/MFPT/`. It reads `bearing.sr` and keeps every second sample only when the original sampling rate exceeds 90,000 Hz.
- **[PU](src/utils/PU/preprocess_raw_data.py)** requires all 32 bearing directories for the download check in `datasets/PU/`, each with at least 80 MAT files. The experiment uses 14 separate bearing labels listed below. `K001` is the healthy bearing. The loader reads the first entry in the MAT file’s `Y` structure using `y_struct['Data'][0][0]`. It selects the channel by position without checking its name.
- **[IMS](src/utils/IMS/preprocess_raw_data.py)** requires `1st_test/`, `2nd_test/` and `3rd_test/` under `datasets/IMS/` for the download check. The experiment uses the Bearing 1 channel from `2nd_test/` and `3rd_test/`. For each run, the first 10% of files in chronological order receive label 0 (early stage), the last 10% receive label 1 (end stage), and the middle files are excluded.

The following list gives the PU labels in class-index order.

```text
K001  KA04  KA15  KA16  KA22  KA30  KB23  KB24  KB27  KI04  KI16  KI17  KI18  KI21
```

## Training LADDER

For each requested dataset and classifier, `main.py` runs six SNRs (−10, −8, −6, −4, −2 and 0 dB). With five folds, one dataset–classifier pair requires 30 training runs. The learning rate and batch size apply to the entire command, so use separate commands for different settings.

```bash
# CWRU
python main.py --PATTERN TRAIN --DATASETS CWRU_10 --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.01 --CV_SPLITS 5 --test_split 3

# XJTU
python main.py --PATTERN TRAIN --DATASETS XJTU --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.001 --CV_SPLITS 5 --test_split 3

# SEU
python main.py --PATTERN TRAIN --DATASETS SEU --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 128 --EPOCH 200 --LR 0.01 --CV_SPLITS 5 --test_split 3

# MFPT
python main.py --PATTERN TRAIN --DATASETS MFPT --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.01 --CV_SPLITS 5 --test_split 3

# PU
python main.py --PATTERN TRAIN --DATASETS PU --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.01 --CV_SPLITS 5 --test_split 3

# IMS
python main.py --PATTERN TRAIN --DATASETS IMS --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.001 --CV_SPLITS 5 --test_split 3
```

## Evaluation from Saved Checkpoints

Use the same dataset, classifier and fold configuration as the training run.

```bash
python main.py --PATTERN TEST --DATASETS CWRU_10 --CLASSIFIERS_all LADDER \
    --BATCH_SIZE 64 --LR 0.01 --CV_SPLITS 5 --test_split 3
```

Each fold and SNR must already have `best_validation_model.pkl` and `score.csv`. The script reads the training duration from the existing CSV, loads the checkpoint and writes new evaluation scores. **Back up prior scores and comparison CSVs before rerunning evaluation if you need to keep them.**

The LADDER training routine writes `best_validation_model.pkl` whenever validation accuracy reaches a running maximum **or** training loss reaches a running minimum, including ties. The filename alone does not identify the epoch with the highest validation accuracy.

## Command-Line Arguments

| Argument | Default | Meaning |
| --- | --- | --- |
| `--PATTERN` | `TRAIN` | Train and evaluate (`TRAIN`) or evaluate saved checkpoints (`TEST`). |
| `--DATASETS` | `CWRU_10` | One or more CLI names from the dataset table. |
| `--CLASSIFIERS_all` | `LADDER` | One or more model identifiers. |
| `--BATCH_SIZE` | `64` | Training batch size. |
| `--EPOCH` | `200` | Number of epochs per fold. |
| `--LR` | `0.01` | Initial learning rate. |
| `--CV_SPLITS` | `5` | Number of stratified folds. |
| `--test_split` | `3` | Divisor used to set the inference batch size for each split. |

For a split with `N` windows, the inference batch size is `N // test_split`. A final partial batch is possible. Choose a positive divisor no larger than the smallest split. This setting does not change which windows belong to the test set.

## Comparison Models

The 15 baselines in the manuscript use the following identifiers.

```text
WDCNN, MCNN_LSTM, DRSN_CW, LiftingNet, WaveletKernelNet,
Wavelet_SANet, SoftFFRNet, AMCW_DFFNSA, MFSFormer, NPFormer,
MSDC_DenseTCN, ANC_Net, UniFault, BearLLM, Mantis
```

For example, run three models on CWRU with the same settings.

```bash
python main.py --PATTERN TRAIN --DATASETS CWRU_10 \
    --CLASSIFIERS_all LADDER WDCNN DRSN_CW \
    --BATCH_SIZE 64 --EPOCH 200 --LR 0.01 --CV_SPLITS 5
```

Check each model's dependencies before training. `Wavelet_SANet` uses PyWavelets. [UniFault](src/classifiers/compare/UniFault.py), [BearLLM](src/classifiers/compare/BearLLM.py) and [Mantis](src/classifiers/compare/Mantis.py) have additional configuration options for pretrained weights and external packages.

## Evaluation Protocol

- **Noise.** The preprocessors add Gaussian noise at the requested SNR. They reset NumPy's seed to `66` in the noise function, so equal-length recordings can reuse the same standardized noise sequence.
- **Data splits.** The code creates windows first, then uses `StratifiedKFold` with shuffling and `random_state=66`. In each fold, it sets aside 20% of the remaining windows for validation with stratification and `random_state=6`. Five folds give approximately 64% training, 16% validation and 20% test windows.
- **Scope.** Windows from the same recording can occur in different splits. Adjacent PU and MFPT windows overlap by 50% and can share raw samples across splits. These experiments measure noise robustness under window-level splits. Generalization to unseen recordings requires a separate grouped evaluation.
- **Metrics.** The shared checkpoint evaluator calls `model.eval()` and uses a single set of logits per split for mean cross-entropy, accuracy, precision, recall, F1 scores and the confusion matrix. Accuracy and micro-F1 agree for single-label classification. Separate evaluations can still differ because LADDER samples Gumbel noise.
- **Units.** The comparison CSV stores mean accuracy as a fraction between 0 and 1. Both the log and the CSV report `acc_std` in percentage points, computed as `np.std(100 * np.asarray(fold_accuracies), ddof=0)`.

## Outputs

| Location under `src/` | Contents |
| --- | --- |
| `saved_model/<dataset>/<classifier>/Cross_Validation_<fold><SNR>/` | `init_model.pkl`, `best_validation_model.pkl`, `last_model.pkl`, `history.csv`, `history.png`, `history_loss.png` and `score.csv` for LADDER |
| `logs/<dataset>/<classifier>/<classifier>-<timestamp>/` | Run log and `comfusion_matrix.png` |
| `logs/<dataset>/classifiers_comparison/` | Comparison CSVs for XJTU, SEU, MFPT, PU and IMS |
| `logs/CWRU_10/classifiers_comparison1/` | Comparison CSVs for CWRU |

Fold indices start at 0. For example, fold 0 at −10 dB uses `Cross_Validation_0-10/`.

## Contact

Ye Zhang · [zhangy2658@mail.sysu.edu.cn](mailto:zhangy2658@mail.sysu.edu.cn) · [yundazhangye@163.com](mailto:yundazhangye@163.com)
