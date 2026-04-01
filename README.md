# ECG Classification via Deep Learning & Temporal Logic

> A bachelor's project combining **convolutional neural networks** and **rule-based temporal logic** (MonPoly) for automated ECG analysis and diagnostic classification using the PTB-XL dataset.

---

## Overview

This project approaches ECG (electrocardiogram) classification from two complementary angles:

1. **Deep Learning** — A CNN trained to classify ECG recordings into five diagnostic superclasses.
2. **Temporal Logic (MonPoly)** — Rule-based signal analysis using time-stamped ECG logs and formal temporal logic formulas to detect cardiac events (P, Q, R, S, T peaks and derived intervals).

The dataset used is [PTB-XL](https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset/data), a large publicly available 12-lead ECG dataset with 21,837 clinical recordings.

### Diagnostic Superclasses

| Code   | Description            |
| ------ | ---------------------- |
| `NORM` | Normal ECG             |
| `MI`   | Myocardial Infarction  |
| `STTC` | ST/T Change            |
| `CD`   | Conduction Disturbance |
| `HYP`  | Hypertrophy            |

---

## Project Structure

```
.
├── Data/
│   └── PTB-XL-ECG/               # PTB-XL dataset (download separately)
│       ├── ptbxl_database.csv
│       ├── scp_statements.csv
│       └── records500/
├── MonPoly/
│   ├── monpoly_logs/
│   │   ├── ecg_logs/             # Generated time-stamped ECG logs
│   │   └── output/               # MonPoly formula outputs (per peak type)
│   └── ...                       # MonPoly installation
├── data.py                       # Dataset inspection & visualisation
├── CNN.py                        # Multi-class CNN classifier
├── CNN_bin.py                    # Binary CNN classifier
├── logs.py                       # Generate MonPoly-compatible ECG logs
├── run_analysis.py               # Interactive PQRST peak viewer
├── setup.py                      # NeuroKit peak browser (CLI)
├── ground_truth.py               # Compare MonPoly results to NeuroKit
├── compute_intervals.py          # Per-superclass interval statistics
└── compare_peaks.py              # Precision/recall/F1 peak comparison
```

---

## Installation

### 1. Dataset

Download the PTB-XL dataset from Kaggle and place it at:

```
Data/PTB-XL-ECG/
```

[PTB-XL Dataset on Kaggle →](https://www.kaggle.com/datasets/khyeh0719/ptb-xl-dataset/data)

### 2. MonPoly

Install MonPoly inside the `MonPoly/` folder. See the official installation guide:

[MonPoly on Bitbucket →](https://bitbucket.org/jshs/monpoly/src/master/)

### 3. Python dependencies

```bash
pip install pandas numpy matplotlib wfdb neurokit2
```

---

## Usage

### Data Inspection

```bash
python data.py
```

Generates bar charts showing the distribution of diagnostic superclasses and the number of superclasses per recording.

---

### Deep Learning

**Multi-class classification:**

```bash
python CNN.py
```

**Binary classification:**

```bash
python CNN_bin.py
```

---

### Temporal Logic (MonPoly)

#### Step 1 — Generate logs

```bash
python logs.py
```

Produces time-stamped MonPoly-compatible logs for up to 21,837 ECG records, saved to `MonPoly/monpoly_logs/ecg_logs/`. Each log contains 12-lead signal values at 2 ms intervals:

```
@0 ecg_lead0(-0.0092)
ecg_lead1(-0.0132)
...
@2 ecg_lead0(-0.0091)
...
```

#### Step 2 — Visualise a record

```bash
python run_analysis.py <record_id>
```

Interactive PQRST peak viewer using [NeuroKit2](https://github.com/neuropsychology/NeuroKit).

| Key       | Action                 |
| --------- | ---------------------- |
| `←` / `→` | Previous / next record |
| `↑` / `↓` | Switch ECG lead        |

#### Step 3 — Browse peaks (CLI)

```bash
python setup.py
```

Prints detailed PQRST peak positions and interval statistics for a given record and lead.

**Example output:**

```
Record: 00001, Lead 1 (II)
R-peaks (10): [575 1039 1501 1966 2438 2914 3396 3867 4323 4804]
PQ:  77.5 ms  |  QRS: 46.5 ms  |  ...
```

#### Step 4 — Compute interval statistics per superclass

```bash
python compute_intervals.py <superclass>
# Example:
python compute_intervals.py NORM
python compute_intervals.py MI
```

Outputs mean intervals (PQ, QR, RS, ST, RR, PP, TT, PR, QT, QRS) across all records of the chosen superclass.

#### Step 5 — Evaluate peak detection

```bash
python compare_peaks.py <peak_type>
# Example:
python compare_peaks.py RPEAK
```

Compares MonPoly peak detections against NeuroKit ground truth and reports:

```
Precision: 0.XXX
Recall   : 0.XXX
F1 Score : 0.XXX
```

#### Step 6 — Ground truth comparison

```bash
python ground_truth.py
```

Validates MonPoly formula outputs against NeuroKit-derived ground truth across the full dataset.

---

## Methods

### CNN

A convolutional neural network operating directly on raw 12-lead ECG time-series. Trained and evaluated on PTB-XL with standard train/validation/test splits following the dataset's recommended folds.

### MonPoly Temporal Logic

MonPoly is a runtime monitor for metric first-order temporal logic (MFOTL). ECG signals are converted to event streams, and formal temporal logic formulas encode clinical rules for detecting waveform features (e.g. R-peak morphology, QRS duration thresholds) and classifying rhythms.

Peak detection performance is evaluated against NeuroKit2 as a reference standard using precision, recall, and F1 score with a ±4-sample tolerance window.

---
