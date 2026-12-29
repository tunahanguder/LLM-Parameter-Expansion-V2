import csv
from pathlib import Path

with Path(__file__).with_name("results.csv").open() as f:
    rows = list(csv.DictReader(f))
base = int(rows[0]["estimated_tokens"])
for row in rows:
    save = 1 - int(row["estimated_tokens"]) / base
    acc = int(row["cpt_lora_correct"]) / int(row["test_size"])
    print(row["model"], f"Token tasarrufu {save:.2%}, GSM8K {acc:.2%}")
