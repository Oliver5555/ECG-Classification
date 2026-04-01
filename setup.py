import numpy as np
import wfdb
import neurokit2 as nk
from pathlib import Path
from intervals import compute_intervals_from_record

np.set_printoptions(threshold=np.inf, linewidth=200)

def process_record(record_id: str, lead_index: int = 0):
    folder = f"{(int(record_id) // 1000) * 1000:05d}"
    record_path = Path(f"Data/PTB-XL-ECG/records500/{folder}/{record_id}_hr")

    if not (record_path.with_suffix(".hea").exists() and record_path.with_suffix(".dat").exists()):
        print(f"Missing files for record {record_id} (searched in {record_path})\n")
        return

    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal[:, lead_index]
    fs = record.fs
    lead_name = record.sig_name[lead_index]

    signals, info = nk.ecg_process(signal, sampling_rate=fs)
    print(np.mean(signal))
    def indices(peaks):
        if peaks is None:
            return np.array([])
        peaks = np.array(peaks, dtype=float)
        return peaks[~np.isnan(peaks)].astype(int)

    p_peaks = indices(info.get("ECG_P_Peaks"))
    q_peaks = indices(info.get("ECG_Q_Peaks"))
    r_peaks = indices(info.get("ECG_R_Peaks"))
    s_peaks = indices(info.get("ECG_S_Peaks"))
    t_peaks = indices(info.get("ECG_T_Peaks"))

    interval_result = compute_intervals_from_record(record_path, lead_index=lead_index)

    print(f"Record: {record_id}, Lead {lead_index} ({lead_name})")
    print(f"P-peaks ({len(p_peaks)}): {p_peaks}")
    print(f"Q-peaks ({len(q_peaks)}): {q_peaks}")
    print(f"R-peaks ({len(r_peaks)}): {r_peaks}")
    print(f"S-peaks ({len(s_peaks)}): {s_peaks}")
    print(f"T-peaks ({len(t_peaks)}): {t_peaks}")

    if interval_result:
        print(f"Valid beats: {interval_result['n']}")
        print(f"PQ:  {interval_result['PQ']} ms")
        print(f"QR:  {interval_result['QR']} ms")
        print(f"RS:  {interval_result['RS']} ms")
        print(f"ST:  {interval_result['ST']} ms")
        print(f"PR:  {interval_result['PR']} ms")
        print(f"QT:  {interval_result['QT']} ms")
        print(f"QRS: {interval_result['QRS']} ms")
        print(f"PP:  {interval_result['PP'] if interval_result['PP'] is not None else 'N/A'} ms")
        print(f"RR:  {interval_result['RR'] if interval_result['RR'] is not None else 'N/A'} ms")
        print(f"TT:  {interval_result['TT'] if interval_result['TT'] is not None else 'N/A'} ms")
    else:
        print("No valid intervals found in this recording.")

if __name__ == "__main__":
    print("Interactive NeuroKit Peaks browser. Usage: record-ID (e.g 1), lead-ID (0-11) or 'q' to quit.")
    while True:
        user = input("Record ID: ").strip()
        if user.lower() in ("q", "quit", "exit"):
            print("Quitting")
            break

        # sørg for 5-cifret ID
        record_id = user.zfill(5)

        lead_input = input("Lead index [0]: ").strip()
        try:
            lead_index = int(lead_input) if lead_input else 0
        except ValueError:
            print("Wrong input for lead. Using lead 0.")
            lead_index = 0

        process_record(record_id, lead_index)
