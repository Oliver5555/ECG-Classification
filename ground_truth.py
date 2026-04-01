import pandas as pd, ast
from pathlib import Path

# Load metadata
df = pd.read_csv("Data/PTB-XL-ECG/ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Load SCP to superclass mapping
# A recording is labeled with a superclass (e.g "MI" and "CD") 
# if any of the SCP diagnostic codes map to that superclass according 
# to the PTB-XL SCP statements  
scp_df = pd.read_csv("Data/PTB-XL-ECG/scp_statements.csv", index_col=0)
scp_df = scp_df[scp_df["diagnostic_class"].notna()]
valid_super = {"NORM", "MI", "STTC", "CD", "HYP"}


mapping = {
    code: supercls
    for code, supercls in scp_df["diagnostic_class"].items()
    if supercls in valid_super
}

superclasses = sorted(valid_super)  # ensure consistent order
rows = []

# Build full ground truth
for ecg_id, row in df.iterrows():
    rec = Path(row["filename_hr"]).stem
    present = set()
    for code in row["scp_codes"]:
        if code in mapping:
            present.add(mapping[code])
    for cls in superclasses:
        rows.append((rec, cls, cls in present))

# Write file
out = Path("MonPoly/ground_truth.csv")
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows, columns=["record", "superclass", "label"]).to_csv(out, index=False)

print(f"{len(rows)} lines written to output file")
print(f"Unique recordings: {len(set(r[0] for r in rows))}")
