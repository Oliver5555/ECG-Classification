import numpy as np
import re
import wfdb
import neurokit2 as nk
from pathlib import Path
import csv
import sys

# Get peak type from command line (default is RPEAK)
# Example: python compare_peaks.py RPEAK
if len(sys.argv) != 2:
    print("Usage: python compare_peaks.py (peak type)")
    print("Example: python compare_peaks.py rpeak")
    sys.exit(1)

has_neurokit_ground_truth = True  # Use NeuroKit as reference/ground truth

peak_type = sys.argv[1].upper()   # Convert to uppercase (e.g. rpeak -> RPEAK)
peak_name = peak_type[0]          # Use only first letter for NeuroKit key (e.g. 'R' from 'RPEAK')

# Set up paths
monpoly_dir = Path(f"MonPoly/monpoly_logs/output/{peak_type}/")  # MonPoly output directory
ecg_root = Path("Data/PTB-XL-ECG/records500")                     # PTB-XL ECG dataset root
output_csv = f"peaks_comparison_{peak_type.lower()}.csv"         # Output file name

def read_monpoly_peaks(filepath):
    """
    Read peak detection results from MonPoly output file.
    Returns: Array of peak positions (sample numbers)
    """
    text = Path(filepath).read_text()
    # Find all numbers in parentheses (MonPoly output format: (123), etc.)
    return np.array(list(map(int, re.findall(r"\((\d+)\)", text))))

def neurokit_peaks(record_path, peak_type, lead_index=0):
    """
    Get reference peak detections from NeuroKit for a given ECG record.
    Returns: 
    - Array of peak positions (sample numbers)
    - The ECG signal itself
    """
    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal[:, lead_index]  # Use only one lead
    fs = record.fs

    # Run NeuroKit ECG peak detection
    _, info = nk.ecg_process(signal, sampling_rate=fs)
    key = f"ECG_{peak_name}_Peaks"  # e.g., "ECG_R_Peaks"

    if key not in info:
        return np.array([], dtype=int), signal

    peaks = np.array(info[key])
    return peaks[~np.isnan(peaks)].astype(int), signal  # Remove NaNs

def compare_peaks(monpoly_peaks, neurokit_peaks, tolerance=4):
    """
    Compare peaks from MonPoly and NeuroKit using a tolerance window.
    Returns a dictionary with total and matched counts.
    """
    matched_monpoly = 0  # How many MonPoly peaks matched
    matched_neurokit = 0  # How many NeuroKit peaks matched

    # Match MonPoly peaks to NeuroKit peaks
    for mp in monpoly_peaks:
        if any(abs(mp - nkp) <= tolerance for nkp in neurokit_peaks):
            matched_monpoly += 1

    # Match NeuroKit peaks to MonPoly peaks
    for nkp in neurokit_peaks:
        if any(abs(nkp - mp) <= tolerance for mp in monpoly_peaks):
            matched_neurokit += 1

    return {
        "monpoly_total": len(monpoly_peaks),
        "neurokit_total": len(neurokit_peaks),
        "monpoly_matched": matched_monpoly,
        "neurokit_matched": matched_neurokit
    }

# Prepare to collect all signal values at peak positions (for optional stats)
all_neurokit_values = []
results = []

# Go through all MonPoly result files
for txt_file in sorted(monpoly_dir.glob(f"*_{peak_type}.txt"))[:5000]:
    # Extract record ID from filename
    record_id = txt_file.stem.replace(f"_{peak_type}", "")
    numeric_id = int(record_id.replace("_hr", ""))  # Remove "_hr" if present
    subfolder = str(numeric_id // 1000 * 1000).zfill(5)  # PTB-XL folder logic
    record_path = ecg_root / subfolder / record_id

    try:
        # Load peaks from MonPoly and NeuroKit
        monpoly_peaks = read_monpoly_peaks(txt_file)
        neurokit_ref, signal = neurokit_peaks(record_path, peak_type) if has_neurokit_ground_truth else (np.array([]), None)

        # Handle early/late peaks: remove edge peaks that are clearly misaligned
        if len(monpoly_peaks) > 2 and len(neurokit_ref) > 0:
            if monpoly_peaks[0] < neurokit_ref[0] - 200:
                monpoly_peaks = monpoly_peaks[1:]
        if len(monpoly_peaks) > 2 and monpoly_peaks[-1] > signal.size - 200:
            monpoly_peaks = monpoly_peaks[:-1]

        # Compare peaks and collect result
        stats = compare_peaks(monpoly_peaks, neurokit_ref) if len(neurokit_ref) > 0 else {
            "monpoly_total": len(monpoly_peaks),
            "neurokit_total": 0,
            "monpoly_matched": 0,
            "neurokit_matched": 0
        }
        stats["record"] = record_id

        # Collect signal values at peak positions (optional analysis)
        if signal is not None and len(neurokit_ref) > 0:
            all_neurokit_values.extend(signal[neurokit_ref])

        print(f"{record_id}: {stats}")
        results.append(stats)

    except Exception as e:
        print(f"{record_id}: Error - {e}", file=sys.stderr)

# Write all comparison results to CSV
fieldnames = ["record", "monpoly_total", "neurokit_total", "monpoly_matched", "neurokit_matched"]
with open(output_csv, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(results)

# Calculate precision, recall, and F1 score
total_tp = sum(r["neurokit_matched"] for r in results)
total_ref = sum(r["neurokit_total"] for r in results)
total_fp = sum(r["monpoly_total"] - r["monpoly_matched"] for r in results)
total_fn = total_ref - total_tp

precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

# Print performance metrics
print("Peak Detection Performance:")
print(f"True Positives (TP): {total_tp}  # Correctly detected peaks")
print(f"False Positives (FP): {total_fp}   # Extra (incorrect) peaks")
print(f"False Negatives (FN): {total_fn}  # Missed peaks")
print(f"Precision: {precision:.3f}")
print(f"Recall   : {recall:.3f}")
print(f"F1 Score : {f1_score:.3f}")

