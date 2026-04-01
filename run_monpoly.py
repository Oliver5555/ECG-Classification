import os
import subprocess
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import argparse

def sort_debug_file(path: Path):
    """
    Read the debug log, sort entries by record number and overwrite.
    Each chunk starts with a line matching "^<record>_hr:.".
    """
    with open(path, "r") as f:
        lines = f.readlines()

    chunks, curr = [], []
    pat = re.compile(r"^(\d+)_hr:")
    for ln in lines:
        if pat.match(ln):
            if curr:
                chunks.append(curr)
            curr = [ln]
        else:
            curr.append(ln)
    if curr:
        chunks.append(curr)

    # Sort chunks by numeric record ID
    chunks.sort(key=lambda c: int(pat.match(c[0]).group(1)))

    # Write back sorted
    with open(path, "w") as f:
        for c in chunks:
            f.writelines(c)


def to_wsl_path(win_path: Path) -> str:
    """
    Convert a Windows-style path to WSL-compatible path.
    """
    p = str(win_path).replace("\\", "/")
    if ":" in p:
        drive, rest = p.split(":", 1)
        p = f"/mnt/{drive.lower()}{rest}"
    return p


def run_monpoly(log_path: Path, monpoly_exec: Path, formula_file: Path,
                signature_file: Path, output_dir: Path, debug_log) -> bool:
    """
    Run MonPoly on a single log file.

    - Converts paths to WSL
    - Executes MonPoly formula on log
    - Writes output to output_dir
    - Logs result and errors
    Returns True if MonPoly detected an abnormality, False otherwise.
    """
    wsl = lambda p: to_wsl_path(p)
    cmd = [
        "wsl", wsl(monpoly_exec),
        "-sig", wsl(signature_file),
        "-formula", wsl(formula_file),
        "-log", wsl(log_path)
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, text=True)
    try:
        out, err = proc.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = "", "Timed out"

    # Keep original MonPoly output with line breaks
    result = out if out.strip() and out.strip() != "false" else "No output from MonPoly"

    if proc.returncode != 0:
        result = f"ERROR: {err.strip()}"
        err_log = output_dir.parent.parent / "monpoly_errors.log"
        with open(err_log, "a") as ef:
            ef.write(f"{log_path.name}: {result}\n")

    out_file = output_dir / f"{log_path.stem}_{formula_file.stem.upper()}.txt"
    out_file.write_text(result)

    debug_log.write(f"{log_path.stem}: {result}\n")
    return result != "No output from MonPoly"


def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="Run MonPoly on ECG log files with a specified MFOTL formula name (e.g. 'rpeak' for MonPoly/rpeak.mfotl)."
    )
    parser.add_argument(
        "formula_name",
        type=str,
        help="Name of the MFOTL formula file without extension (e.g., 'rpeak' for rpeak.mfotl)"
    )
    args = parser.parse_args()

    # Construct formula file path
    project_root = Path(__file__).parent.resolve()
    formula_file = project_root / "MonPoly" / f"{args.formula_name}.mfotl"
    
    # Validate formula file
    if not formula_file.exists() or not formula_file.is_file():
        raise FileNotFoundError(f"Formula file {formula_file} does not exist or is not a file.")

    print(f"Using formula file: {formula_file}")

    # Project paths
    monpoly_root = project_root / "MonPoly"
    monpoly_exec = monpoly_root / "monpoly"
    signature_file = monpoly_root / "ecg_signature.sig"

    # Derive formula name for output
    formula_name = formula_file.stem.upper()

    # Output directories
    output_base = monpoly_root / "monpoly_logs" / "output"
    output_dir = output_base / formula_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Clean old outputs and logs
    for f in output_dir.glob("*.txt"):
        f.unlink()
    (output_dir.parent / "monpoly_errors.log").write_text("")

    debug_file = output_dir.parent / f"debug_{formula_name}.txt"
    debug_log = open(debug_file, "w")

    # Load log files
    log_dir = monpoly_root / "monpoly_logs" / "ecg_logs"
    logs = list(log_dir.glob("*.log"))[:5000] # ADD SLICING TO ONLY RUN FORMULA ON X AMOUNT OF LOGS e.g: [:500]
    print(f"Found {len(logs)} logs to process.")

    # Run MonPoly in parallel
    max_threads = max(1, min(os.cpu_count() - 1, 8))
    with ThreadPoolExecutor(max_threads) as exe:
        futures = {
            exe.submit(
                run_monpoly, log, monpoly_exec,
                formula_file, signature_file,
                output_dir, debug_log
            ): log for log in logs
        }
        with tqdm(total=len(futures), desc="Running MonPoly", unit="rec") as pbar:
            for f in as_completed(futures):
                f.result()
                pbar.update(1)

    # Summarize outputs
    has_output = no_output = 0
    for f in output_dir.glob(f"*_{formula_name}.txt"):
        text = f.read_text().strip()
        if text == "No output from MonPoly":
            no_output += 1
        else:
            has_output += 1

    total = has_output + no_output
    print(f"With output : {has_output}")
    print(f"No output   : {no_output}")
    print(f"Total       : {total}")
    if total:
        print(f"No-output%  : {no_output/total*100:.1f}%")

    # Cleanup debug log
    debug_log.close()
    sort_debug_file(debug_file)


if __name__ == "__main__":
    main()