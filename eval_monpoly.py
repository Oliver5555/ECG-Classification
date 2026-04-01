import pandas as pd
from pathlib import Path
import argparse
import re

def evaluate_monpoly(formula_name: str, project_root: Path):
    output_dir = project_root / "MonPoly" / "monpoly_logs" / "output" / formula_name.upper()
    ground_truth_path = project_root / "MonPoly" / "ground_truth.csv"

    ground_truth = pd.read_csv(ground_truth_path)
    ground_truth = ground_truth[["record", "label"]].dropna()
    ground_truth["label"] = ground_truth["label"].astype(bool)

    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory {output_dir} does not exist.")

    is_abnormal_formel = formula_name.lower().startswith("abnormal_")

    detected_true = set()
    available_records = set()

    for f in output_dir.glob(f"*_{formula_name.upper()}.txt"):
        record = f.stem.split(f"_{formula_name.upper()}")[0]
        available_records.add(record)
        content = f.read_text().strip()
        lines = content.splitlines()
        match_found = any(re.match(r"^@\d+ \(time point \d+\): true$", line.strip()) for line in lines)
        if match_found:
            detected_true.add(record)

    binary_gt = ground_truth.drop_duplicates(subset=["record"])
    binary_gt = binary_gt[binary_gt["record"].isin(available_records)]

    print(f"Total records in ground truth: {len(ground_truth['record'].unique())}")
    print(f"Records analyzed by MonPoly: {len(available_records)}")
    print(f"Records with 'true' output from MonPoly: {len(detected_true)}")

    TP = FP = FN = TN = 0
    fp_list = []
    fn_list = []

    for _, row in binary_gt.iterrows():
        record = row["record"]
        label = row["label"]

        if is_abnormal_formel:
            pred = record in detected_true
        else:
            pred = record not in detected_true

        if label and pred:
            TP += 1
        elif not label and pred:
            FP += 1
            fp_list.append(record)
        elif label and not pred:
            FN += 1
            fn_list.append(record)
        else:
            TN += 1

    precision = TP / (TP + FP) if (TP + FP) > 0 else 0
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (TP + TN) / (TP + TN + FP + FN) if (TP + TN + FP + FN) > 0 else 0

    print(f"\nBinary MonPoly evaluation for formula: {formula_name}")
    print(f"TP={TP}, FP={FP}, FN={FN}, TN={TN}")
    print(f"Accuracy: {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall: {recall:.2f}")
    print(f"F1-score: {f1:.2f}")

    performance_dir = project_root / "MonPoly" / "performance_analysis"
    performance_dir.mkdir(exist_ok=True, parents=True)
    (performance_dir / f"{formula_name}_FP.txt").write_text("\n".join(sorted(fp_list)))
    (performance_dir / f"{formula_name}_FN.txt").write_text("\n".join(sorted(fn_list)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("formula_name", type=str)
    args = parser.parse_args()

    project_root = Path(__file__).parent.resolve()
    evaluate_monpoly(args.formula_name, project_root)

if __name__ == "__main__":
    main()
