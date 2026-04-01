import pandas as pd
import ast
from collections import defaultdict
import matplotlib.pyplot as plt

# Load input files
df = pd.read_csv("Data/PTB-XL-ECG/ptbxl_database.csv", index_col="ecg_id")
scp = pd.read_csv("Data/PTB-XL-ECG/scp_statements.csv", index_col=0)

# Convert scp_codes column from string to dict
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

# Map each SCP code to its diagnostic_class (drop NaN entries)
scp_mapping = scp["diagnostic_class"].dropna().to_dict()

# Track which ecg_ids belong to each superclass
superclass_per_record = defaultdict(set)

for ecg_id, codes in df["scp_codes"].items():
    for code in codes:
        if code in scp_mapping:
            superclass = scp_mapping[code]
            superclass_per_record[superclass].add(ecg_id)

# Count unique ECGs per superclass
superclass_counts = {cls: len(ids) for cls, ids in superclass_per_record.items()}

# Define official class order and description
order = ["NORM", "MI", "STTC", "CD", "HYP"]
descriptions = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "STTC": "ST/T Change",
    "CD": "Conduction Disturbance",
    "HYP": "Hypertrophy"
}
counts = [superclass_counts.get(cls, 0) for cls in order]
colors = ['steelblue', 'slategray', 'cadetblue', 'darkslateblue', 'midnightblue']
plt.figure(figsize=(10, 6))

# Apply colors to the bars
bars = plt.bar(order, counts, color=colors)

# Create the plot with descriptive legend

# Create legend labels combining code and description
legend_labels = [f"{code}: {descriptions[code]}" for code in order]

plt.legend(bars, legend_labels, loc='upper right', bbox_to_anchor=(1.0, 1.0))

# Customize the plot
plt.title('Distribution of Superclasses')
plt.xlabel('Superclass', fontsize=14)
plt.ylabel('Number of Records', fontsize=14)
plt.xticks(rotation=45)

# Add value labels on top of bars
for i, (bar, count) in enumerate(zip(bars, counts)):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, 
             str(count), ha='center', va='bottom')

plt.tight_layout()
plt.show()

superclasses = ["NORM", "MI", "STTC", "CD", "HYP"]

#For each ECG, map its scp_codes to superclasses and count unique
def count_superclasses(codes):
    mapped = {scp_mapping[code] for code in codes if code in scp_mapping and scp_mapping[code] in superclasses}
    return len(mapped)

df["n_superclasses"] = df["scp_codes"].apply(count_superclasses)

#  Count distribution of recordings by number of superclasses (1-5)
label_counts = df["n_superclasses"].value_counts().sort_index()

plt.figure(figsize=(10, 6))
bars = plt.bar(label_counts.index, label_counts.values, color=colors)

plt.title('Number of Superclasses per Recording')
plt.xlabel('Number of Superclasses (NORM, MI, STTC, CD, HYP)', fontsize=14)
plt.ylabel('Number of Recordings', fontsize=14)
plt.xticks(label_counts.index)

for i, bar in enumerate(bars):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 50, str(int(label_counts.values[i])),
                ha='center', va='bottom')

plt.tight_layout()
plt.show()


