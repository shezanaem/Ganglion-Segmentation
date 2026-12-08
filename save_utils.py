import csv
import json
from pathlib import Path

results_dir = Path("results")
results_dir.mkdir(exist_ok=True)


def append_metric(row: dict, csv_name: str = "metrics.csv"):
    csv_path = results_dir / csv_name
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_latest_summary(summary: dict, json_name: str = "latest_summary.json"):
    tmp_path = results_dir / f".{json_name}.tmp"
    final_path = results_dir / json_name
    tmp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    tmp_path.replace(final_path)
