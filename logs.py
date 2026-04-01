import os
import time
import wfdb
import neurokit2 as nk
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Paths
project_root = Path(__file__).parent
data_path = project_root / "Data" / "PTB-XL-ECG" / "records500"
output_path = project_root / "MonPoly" / "monpoly_logs" / "ecg_logs"
output_path.mkdir(parents=True, exist_ok=True)

# For testing: only generate logs for N recordings (set to None for all)
N = 10 #None

# Find all recordings, remove .hea extension
def find_ecg_records():
    return [p.with_suffix('') for p in data_path.glob("**/*_hr.hea")]

# Process single ECG record and generate log file
def process_ecg_record(record_path):
    try:
        # Load the ECG record
        record = wfdb.rdrecord(str(record_path))
        data = record.p_signal  # shape (n_samples, n_leads)
        n_leads = data.shape[1]
        fs = record.fs
       
        # Clean every lead
        cleaned = []
        for l in range(n_leads):
            cleaned.append(
                nk.ecg_clean(data[:, l], sampling_rate=fs)
            )
        # cleaned is now a list of 12 arrays with length n_samples
       
        log_path = output_path / f"{record_path.name}.log"
        with open(log_path, 'w', encoding='utf-8') as f:
            for i in range(data.shape[0]):
                # compute timestamp in ms
                ts = int(i * 1000 / fs)
                f.write(f"@{ts} ")
                for l in range(n_leads):
                    signal_val = cleaned[l][i]
                    f.write(f"ecg_lead{l}({signal_val:.4f})\n")
        return True

    # For debugging: If an error occurs, write error log
    except Exception as e:
        with open(output_path / "log_errors.txt", 'a') as ef:
            ef.write(f"{record_path.name}: {str(e)}\n")
        return False


def main():
    # Threading: Ensure at least 1 thread, otherwise max 8 workers
    max_threads = max(1, min(os.cpu_count() - 1, 8))

    # Clear the errors log to avoid possible confusion with earlier runs
    with open(output_path / "log_errors.txt", 'w') as ef:        
        ef.write("")
   
    # Find ECG records
    records = sorted(find_ecg_records())

    # If chosen smaller amount of records
    if N is not None:
        records = records[:N]
        print(f"Generating for only first {N} recordings")
    
    print(f"Found {len(records)} ECG records")

    start = time.time()
   
    # Process records concurrently
    with ThreadPoolExecutor(max_threads) as executor:
        # Submit tasks to the thread pool
        tasks = {executor.submit(process_ecg_record, r): r for r in records}
       
        with tqdm(total=len(records), desc="Generating logs", unit="rec") as pbar:
            # Wait for each task to complete
            for task in as_completed(tasks):
                task.result()  # This will raise an exception if the task failed
                pbar.update(1) # Increment progress bar
   
    # Stats
    success = sum(
        1 for r in records if (output_path / f"{r.name}.log").is_file()
    )
    print(f"Succesful logs: {success} of {len(records)} recordings in {time.time() - start:.1f}s")

if __name__ == "__main__":
    main()