from ecg_inspect import load_record, process_ecg, extract_peaks, interactive_lead_plot
import sys

if len(sys.argv) < 2:
    print("Usage: python run_analysis.py <record_id>")
    sys.exit(1)

record_id = sys.argv[1].zfill(5)
folder = str((int(record_id) // 1000) * 1000).zfill(5)
path = f"Data/PTB-XL-ECG/records500/{folder}/{record_id}_hr"

# Load all leads
raw_dict, cleaned_dict, fs, leads = load_record(path, lead_index=None)

# Extract peaks per lead robustly
peaks_all = {}
for lead in leads:
    signals, info = process_ecg(raw_dict[lead], fs)
    if info is None:
        print(f"Skip {record_id} - Lead {lead} has invalid ECG")
        continue
    peaks_all[lead] = extract_peaks(info)

if not peaks_all:
    print(f"Skip {record_id} - No valid leads")
    sys.exit(0)


def load_recording(record_id):
    folder = str((int(record_id) // 1000) * 1000).zfill(5)
    path = f"Data/PTB-XL-ECG/records500/{folder}/{record_id}_hr"
    raw_dict, cleaned_dict, fs, leads = load_record(path, lead_index=None)

    peaks_all = {}
    for lead in leads:
        signals, info = process_ecg(raw_dict[lead], fs)
        if info is None:
            print(f"Skip {record_id} - Lead {lead} invalid.")
            continue
        peaks_all[lead] = extract_peaks(info)

    if not peaks_all:
        print(f"Skip {record_id} - No valid leads.")
        return None, None

    return cleaned_dict, peaks_all


interactive_lead_plot(
    cleaned_dict,
    peaks_dict=peaks_all,
    title=f"Record {record_id}",
    record_id=record_id,
    record_loader=load_recording
)
