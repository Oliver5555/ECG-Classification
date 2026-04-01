def compute_intervals_from_record(record_path, lead_index = 0):
    import wfdb
    import neurokit2 as nk
    import numpy as np

    # Load ECG recording
    record = wfdb.rdrecord(str(record_path))
    signal = record.p_signal[:, lead_index]
    fs = record.fs

    # Run NeuroKit processing
    signals, info = nk.ecg_process(signal, sampling_rate=fs, method="neurokit")

    # Clean and convert peak lists
    def peaks(peaks):
        peaks = np.array(peaks, dtype=float)
        return peaks[~np.isnan(peaks)].astype(int)

    # Get peak indices
    p_peaks = peaks(info.get("ECG_P_Peaks", []))
    q_peaks = peaks(info.get("ECG_Q_Peaks", []))
    r_peaks = peaks(info.get("ECG_R_Peaks", []))
    s_peaks = peaks(info.get("ECG_S_Peaks", []))
    t_peaks = peaks(info.get("ECG_T_Peaks", []))

    # Storage for intervals
    intervals = {
        "PQ": [], "QR": [], "RS": [], "ST": [],
        "PR": [], "QT": [], "QRS": [],
    }

    # Loop over all R-peaks to find surrounding waves peaks
    for r in r_peaks:
        p_candidates = p_peaks[p_peaks < r]
        q_candidates = q_peaks[q_peaks < r]
        s_candidates = s_peaks[s_peaks > r]
        t_candidates = t_peaks[t_peaks > r]

        p = p_candidates[-1] if len(p_candidates) > 0 else None
        q = q_candidates[-1] if len(q_candidates) > 0 else None
        s = s_candidates[0] if len(s_candidates) > 0 else None
        t = t_candidates[0] if len(t_candidates) > 0 else None

        # Skip if any point is missing
        if None in [p, q, r, s, t]:
            continue

        # Only keep if all intervals are within a reasonable range
        max_gap = 500 * fs / 1000  # 500ms in samples
        if not (0 < (q - p) <= max_gap and
                0 < (r - q) <= max_gap and
                0 < (s - r) <= max_gap and
                0 < (t - s) <= max_gap):
            continue

        # Convert intervals to milliseconds and save
        intervals["PQ"].append((q - p) * 1000 / fs)
        intervals["QR"].append((r - q) * 1000 / fs)
        intervals["RS"].append((s - r) * 1000 / fs)
        intervals["ST"].append((t - s) * 1000 / fs)
        intervals["PR"].append((r - p) * 1000 / fs)
        intervals["QT"].append((t - q) * 1000 / fs)
        intervals["QRS"].append((s - q) * 1000 / fs)

    # Skip recording if too few complete beats
    if len(intervals["PQ"]) < 3:
        return None

    # Calculate beat to next intervals
    def deltas(peaks):
        return np.diff(peaks) * 1000 / fs if len(peaks) >= 2 else np.array([])

    pp_intervals = deltas(p_peaks)
    rr_intervals = deltas(r_peaks)
    tt_intervals = deltas(t_peaks)

    # Return average of each interval (ms)
    return {
        "PQ": round(np.mean(intervals["PQ"]), 1),
        "QR": round(np.mean(intervals["QR"]), 1),
        "RS": round(np.mean(intervals["RS"]), 1),
        "ST": round(np.mean(intervals["ST"]), 1),
        "PR": round(np.mean(intervals["PR"]), 1),
        "QT": round(np.mean(intervals["QT"]), 1),
        "QRS": round(np.mean(intervals["QRS"]), 1),
        "PP": round(np.mean(pp_intervals), 1) if len(pp_intervals) else None,
        "RR": round(np.mean(rr_intervals), 1) if len(rr_intervals) else None,
        "TT": round(np.mean(tt_intervals), 1) if len(tt_intervals) else None,
        "n": len(intervals["PQ"]),
    }
