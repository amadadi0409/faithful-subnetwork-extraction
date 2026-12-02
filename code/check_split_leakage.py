"""
Checks how much the discovery, validation, test, and OOD splits overlap.
For each model and task it counts the unique clean prompts and clean/corrupted pairs in every split.
It also counts how many prompts in the other splits already appear in the discovery split.
No GPU is needed since it only reads the CSVs.
Saves split_leakage_report.csv.
"""
import os
import pandas as pd
from config import MODELS, TASKS

SPLITS = {
    "discovery": "probability_discovery_{}.csv",
    "val": "probability_val_{}.csv",
    "test_id": "probability_test_id_{}.csv",
    "test_num_ood": "probability_test_num_ood_{}.csv",
}

rows = []
for model_name in MODELS:
    slug = model_name.split("/")[-1]
    dfs = {}
    for split, pattern in SPLITS.items():
        path = pattern.format(slug)
        if os.path.exists(path):
            dfs[split] = pd.read_csv(path)
        else:
            print(f"[!] Missing {path}")
    if "discovery" not in dfs:
        continue

    for task in TASKS:
        disc = dfs["discovery"][dfs["discovery"]["task"] == task]
        disc_clean = set(disc["clean"])
        disc_pairs = set(zip(disc["clean"], disc["corrupted"]))
        for split, df in dfs.items():
            sub = df[df["task"] == task]
            if len(sub) == 0:
                continue
            clean = set(sub["clean"])
            pairs = set(zip(sub["clean"], sub["corrupted"]))
            row_pairs = list(zip(sub["clean"], sub["corrupted"]))
            rows.append({
                "model": slug,
                "task": task,
                "split": split,
                "n_rows": len(sub),
                "unique_clean_prompts": len(clean),
                "unique_clean_corrupted_pairs": len(pairs),
                "unique_clean_also_in_discovery": len(clean & disc_clean) if split != "discovery" else None,
                "rows_whose_pair_is_in_discovery": sum(p in disc_pairs for p in row_pairs) if split != "discovery" else None,
            })

report = pd.DataFrame(rows)
report.to_csv("split_leakage_report.csv", index=False)
pd.set_option("display.width", 200)
print(report.to_string(index=False))
print("\nSaved split_leakage_report.csv")