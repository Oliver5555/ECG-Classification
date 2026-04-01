import numpy as np
import matplotlib.pyplot as plt
import wfdb
import neurokit2 as nk
import math

def load_record(path, lead_index=None):
    """
    Load a WFDB record. If lead_index is None, returns all leads as dicts.
    Returns:
      raw:    1D np.array or dict lead->1D np.array
      cleaned:1D np.array or dict lead->1D np.array
      fs:     sampling rate
      lead_names: list of lead names
    """
    rec = wfdb.rdrecord(path)
    fs = rec.fs
    lead_names = rec.sig_name
    data = rec.p_signal  # shape (n_samples, n_leads)

    if lead_index is None:
        raw = {name: data[:, i] for i, name in enumerate(lead_names)}
        cleaned = {name: nk.ecg_clean(raw[name], sampling_rate=fs)
                   for name in lead_names}
    else:
        raw = data[:, lead_index]
        cleaned = nk.ecg_clean(raw, sampling_rate=fs)
    return raw, cleaned, fs, lead_names


def process_ecg(raw, fs, method="neurokit"):
    """
    Run NeuroKit's ecg_process on a single-lead raw signal.
    Returns:
      signals: DataFrame with ECG_Raw, ECG_Clean, etc.
      info:    dict containing peak indices
    """
    try:
        signals, info = nk.ecg_process(raw, sampling_rate=fs, method=method)
        return signals, info
    except Exception as e:
        print(f"[ECG Process Error] {e}")
        return None, None

def extract_peaks(info):
    """
    From NeuroKit info dict, extract P/Q/R/S/T peak arrays (int indices).
    """
    def _clean(peaks):
        if peaks is None:
            return np.array([], dtype=int)
        arr = np.array(peaks, dtype=float)
        arr = arr[~np.isnan(arr)]
        return arr.astype(int)

    return {
        'P': _clean(info.get("ECG_P_Peaks")),
        'Q': _clean(info.get("ECG_Q_Peaks")),
        'R': _clean(info.get("ECG_R_Peaks")),
        'S': _clean(info.get("ECG_S_Peaks")),
        'T': _clean(info.get("ECG_T_Peaks")),
    }


def plot_peaks(cleaned, peaks, title="ECG with peaks", figsize=(10, 4)):
    """
    Plot a single-lead cleaned ECG with its P/Q/R/S/T peaks.
    cleaned: 1D array
    peaks: dict from extract_peaks
    """
    plt.figure(figsize=figsize)
    plt.plot(cleaned, label="Cleaned ECG", color='red')

    peak_colors = {
        'P': 'blue',
        'Q': 'purple',
        'R': 'green',
        'S': 'orange',
        'T': 'black'
    }

    for name, idxs in peaks.items():
        color = peak_colors.get(name, 'gray')
        plt.scatter(idxs, cleaned[idxs], label=f"{name}-peaks", s=10, color=color)
    plt.xlabel("Samples")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_ecg_subplots(signals_dict, peaks_dict=None, title_prefix="ECG", ncols=2, figsize=None):
    """
    Create subplots for multiple leads.
    signals_dict: dict lead -> 1D cleaned array
    peaks_dict:   optional dict lead->peaks dict
    ncols: number of cols in subplot grid
    """
    leads = list(signals_dict.keys())
    n = len(leads)
    nrows = math.ceil(n / ncols)
    if figsize is None:
        figsize = (ncols * 4, nrows * 2.5)
    fig, axes = plt.subplots(nrows, ncols, sharex=True, figsize=figsize)
    axes = axes.flatten()
    for i, lead in enumerate(leads):
        ax = axes[i]
        sig = signals_dict[lead]
        ax.plot(sig, label=f"{lead} ECG")
        if peaks_dict and lead in peaks_dict:
            pts = peaks_dict[lead]
            ax.scatter(pts, sig[pts], label=f"{lead} peaks", s=10)
        ax.set_title(f"{title_prefix} - {lead}")
        ax.legend()
    # hide extras
    for ax in axes[n:]:
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def plot_lead_overlay(signals_dict, leads, peaks_dict=None, title="ECG overlay", figsize=(10, 4)):
    """
    Overlay multiple leads in one plot.
    leads: list of lead names to plot
    peaks_dict: optional dict lead->peaks
    """
    plt.figure(figsize=figsize)
    for lead in leads:
        sig = signals_dict[lead]
        plt.plot(sig, label=f"{lead}")
        if peaks_dict and lead in peaks_dict:
            pts = peaks_dict[lead]
            plt.scatter(pts, sig[pts], label=f"{lead} peaks", s=10)
    plt.xlabel("Samples")
    plt.ylabel("Amplitude (mV)")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def interactive_lead_plot(signals_dict, peaks_dict=None, title="ECG lead browser",
                          record_id=None, record_loader=None):
    import matplotlib.pyplot as plt

    leads = list(signals_dict.keys())
    lead_idx = [0]  # mutable index
    fig, ax = plt.subplots(figsize=(10, 4))

    def update():
        ax.clear()
        lead = leads[lead_idx[0]]
        sig = signals_dict[lead]


        
        ax.plot(sig, label=lead)


        if peaks_dict and lead in peaks_dict:
            peak_colors = {
                'P': 'magenta',
                'Q': 'purple',
                'R': 'red',
                'S': 'darkorange',
                'T': 'black'
            }
            for wave, pts in peaks_dict[lead].items():
                color = peak_colors.get(wave, 'gray')
                ax.scatter(pts, sig[pts], label=f"{wave}-peaks", s=40,color=color)
        full_title = f"Record {record_id} — Lead {lead}"
        ax.set_title(full_title)
        ax.set_xlabel("Samples")
        ax.set_ylabel("Amplitude (mV)")
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.set_xticks(np.arange(0, len(sig), 500))  # every 500
        ax.legend()
        fig.canvas.draw_idle()

    def reload_record(new_id):
        nonlocal record_id
        try:
            new_signals, new_peaks = record_loader(new_id)
            if new_signals is None or new_peaks is None:
                print(f"Skipping {new_id} (invalid ECG)")
                return  # skip
            signals_dict.clear()
            signals_dict.update(new_signals)
            if peaks_dict is not None:
                peaks_dict.clear()
                peaks_dict.update(new_peaks)
            record_id = new_id
            update()
        except FileNotFoundError:
            print(f"Recording {new_id} not found.")

    def on_key(event):
        if event.key == 'right':
            lead_idx[0] = (lead_idx[0] + 1) % len(leads)
            update()
        elif event.key == 'left':
            lead_idx[0] = (lead_idx[0] - 1) % len(leads)
            update()
        elif event.key == 'up' and record_loader and record_id is not None:
            new_id = str(int(record_id) + 1).zfill(5)
            reload_record(new_id)
        elif event.key == 'down' and record_loader and record_id is not None:
            new_id = str(max(0, int(record_id) - 1)).zfill(5)
            reload_record(new_id)

    fig.canvas.mpl_connect('key_press_event', on_key)
    update()
    plt.tight_layout()
    plt.show()