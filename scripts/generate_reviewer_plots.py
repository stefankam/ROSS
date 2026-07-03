#!/usr/bin/env python3
"""Generate reviewer-response plots from CSV files when data is available."""
from __future__ import annotations

import csv
from pathlib import Path

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

PLOTS = Path("plots"); PLOTS.mkdir(exist_ok=True)
RESULTS = Path("results")
PLOT_SPECS = [
    ("ross_vs_baselines.csv", "ross_accuracy.png", ["final_accuracy", "class_coverage"]),
    ("ross_group_fairness.csv", "ross_fairness.png", ["selection_rate", "successful_participation_rate", "max_consecutive_under_selected"]),
    ("ross_system_overhead.csv", "ross_overhead.png", ["selection_time_ms", "scheduler_total_time_ms", "training_time_ms", "aggregation_time_ms"]),
    ("ross_communication_overhead.csv", "ross_communication_overhead.png", ["model_download_bytes", "model_upload_bytes", "total_metadata_bytes"]),
    ("ross_ablation.csv", "ross_ablation.png", ["scheduler_latency_ms", "metadata_bytes"]),
    ("ross_failure_models.csv", "ross_failure_models.png", ["accuracy", "failed_selection_rate", "metadata_overhead"]),
    ("ross_scalability.csv", "ross_scalability.png", ["selection_runtime_ms"]),
    ("ross_group_fairness.csv", "ross_fairness.png", ["selection_rate", "successful_participation_rate", "max_consecutive_under_selected"]),
    ("ross_ablation.csv", "ross_ablation.png", ["accuracy", "class_coverage", "failed_selection_rate"]),
]


def read_rows(path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    for csv_name, plot_name, columns in PLOT_SPECS:
        rows = read_rows(RESULTS / csv_name)
        out = PLOTS / plot_name
        if not rows or plt is None:
            out.write_text(f"No plot generated; missing {csv_name} or matplotlib unavailable.\n")
            continue
        plt.figure(figsize=(8, 4))
        xs = list(range(len(rows)))
        for col in columns:
            vals = []
            for row in rows:
                try:
                    vals.append(float(row.get(col, 0) or 0))
                except ValueError:
                    vals.append(0.0)
            plt.plot(xs, vals, label=col)
        plt.title(csv_name); plt.xlabel("row"); plt.legend(); plt.tight_layout(); plt.savefig(out); plt.close()

if __name__ == "__main__":
    main()
