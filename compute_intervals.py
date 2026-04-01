import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict
from intervals import compute_intervals_from_record
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import argparse
import os

# Parser
parser = argparse.ArgumentParser(description="Compute ECG interval statistics per superclass")
parser.add_argument("superclass", type=str, help="One of: NORM, MI, STTC, CD, HYP, ABNORM")
parser.add_argument("limit", type=int, nargs="?", default=None, help="Optional limit on number of records")
args = parser.parse_args()
target_class = args.superclass.upper()

# Paths / settings
ground_truth_path = Path("MonPoly/ground_truth.csv")
ecg_root = Path("Data/PTB-XL-ECG/records500")
lead_index = 0
max_workers = max(1, min(os.cpu_count() - 1, 8))

# All of the defined superclasses
all_classes = {"NORM", "MI", "STTC", "CD", "HYP"}
# Determine which classes to include
if target_class == "ABNORM":
    target_classes = all_classes - {"NORM"}
else:
    target_classes = {target_class} 

# Load & filter ground truth file
gt = pd.read_csv(ground_truth_path)
gt["label"] = gt["label"].astype(str).str.lower() == "true"
gt = gt[(gt["label"]) & (gt["superclass"].str.upper().isin(target_classes))]

record_to_class = {row["record"]: row["superclass"] for _, row in gt.iterrows()}
record_ids = list(record_to_class.keys())
if args.limit:
    record_ids = record_ids[: args.limit]

# Worker function 
def process_record(record_id, ecg_root, lead_index):
    try:
        base_id = record_id.replace("_hr", "")
        folder = f"{(int(base_id) // 1000) * 1000:05d}"
        record_base = f"{base_id}_hr"
        record_path = Path(ecg_root) / folder / record_base

        if not (record_path.with_suffix(".hea").exists() and record_path.with_suffix(".dat").exists()):
            return None

        return compute_intervals_from_record(record_path, lead_index=lead_index)
    except Exception:
        return None

# Run in parallel
intervals = []
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    futures = {executor.submit(process_record, rid, ecg_root, lead_index): rid for rid in record_ids}
    for future in tqdm(as_completed(futures), total=len(futures), desc=f"Processing {target_class}"):
        result = future.result()
        if result:
            intervals.append(result)



label = "+".join(sorted(target_classes))
print(f"{len(intervals)} {label} records processed.\nIntervals:")

if intervals:
    keys = ["PQ", "QR", "RS", "ST", "RR", "PP", "TT", "PR", "QT", "QRS"]
    stats = {k: np.mean([r[k] for r in intervals]) for k in keys}
    total_beats = sum(r["n"] for r in intervals)

    for k in keys:
        print(f"{k}: {stats[k]:.1f} ms")
    print(f"Total beats: {total_beats}")
else:
    print(f"No valid intervals found for {target_class}.")
