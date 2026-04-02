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
├── run_monpoly.py                # Run MFOTL formulas across all ECG logs in parallel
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

#### Step 5 — Generate ground truth
```bash
python ground_truth.py
```

Precomputes a flattened CSV of binary superclass labels from the PTB-XL metadata, saved to `MonPoly/ground_truth.csv`. This is a one-time step to avoid repeatedly scanning the full dataset during evaluation.

#### Step 6 — Run MonPoly formulas
```bash
python run_monpoly.py <formula_name>
# Examples:
python run_monpoly.py rpeak
python run_monpoly.py abnormal_bpm
```

Runs a chosen MFOTL formula across all generated ECG logs in parallel. Results are saved to `MonPoly/monpoly_logs/output/<FORMULA_NAME>/`, one `.txt` file per record.

The following formulas are available in `MonPoly/`:

| Formula | Description |
|---------|-------------|
| `rpeak` | R-peak detection |
| `ppeak` | P-peak detection |
| `qpeak` | Q-peak detection |
| `speak` | S-peak detection |
| `tpeak` | T-peak detection |
| `qrs` | QRS complex width |
| `bpm` | Heart rate (BPM) |
| `abnormal_bpm` | Flags abnormal heart rate |
| `abnormal_rpeak` | Flags abnormal R-peak count |

#### Step 7 — Evaluate peak detection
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

## Methods

### CNN

A convolutional neural network operating directly on raw 12-lead ECG time-series. Trained and evaluated on PTB-XL with standard train/validation/test splits following the dataset's recommended folds.

### MonPoly Temporal Logic

MonPoly is a runtime monitor for metric first-order temporal logic (MFOTL). ECG signals are converted to event streams, and formal temporal logic formulas encode clinical rules for detecting waveform features (e.g. R-peak morphology, QRS duration thresholds) and classifying rhythms.

Peak detection performance is evaluated against NeuroKit2 as a reference standard using precision, recall, and F1 score with a ±4-sample tolerance window.

---

## Results

| Method | Task | Precision | Recall | F1 |
|--------|------|-----------|--------|----|
| CNN (multi-label) | NORM | 0.835 | 0.869 | 0.852 |
| CNN (multi-label) | MI | 0.706 | 0.783 | 0.743 |
| CNN (multi-label) | STTC | 0.757 | 0.767 | 0.762 |
| CNN (multi-label) | CD | 0.886 | 0.622 | 0.731 |
| CNN (multi-label) | HYP | 0.623 | 0.635 | 0.629 |
| CNN (binary) | Abnormal/Normal | 0.771 | 0.924 | 0.841 |
| MonPoly | R-peak | 0.963 | 0.854 | 0.905 |
| MonPoly | Abnormal BPM | 0.240 | 0.270 | 0.260 |

## Future Work

- **Patient metadata** incorporating clinical metadata such as age, weight, and sex into the MonPoly logs could improve classification robustness and allow more patient-specific rules. These factors are known to influence ECG morphology significantly and are available in the PTB-XL dataset but were not used in this project.
- **Hybrid system** combining CNN outputs with MonPoly rules as a sanity check or fallback mechanism when model confidence is low.
- **Improved interval rules** more robust MFOTL formulas that are less sensitive to noise and signal variation between patients.

