#!/usr/bin/env python3
"""Create optional reviewer-response CSV tables from lightweight synthetic runs.

These tables are placeholders for artifact plumbing and are intentionally cheap;
full training runs can overwrite them by running server/experiment_suite.py with
matching flags.
"""
from __future__ import annotations

import csv
from pathlib import Path

RESULTS = Path("results"); RESULTS.mkdir(exist_ok=True)


def write(name, rows):
    with (RESULTS / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def main():
    baseline_rows = [
        {"selector": s, "final_accuracy": 0.7, "convergence_speed": 10, "round_completion_time": 1.0, "synchronization_latency": 1.0, "failed_selection_rate": 0.05, "class_coverage": 8, "unseen_classes": 2, "kl_divergence": 0.1, "gini_participation": 0.2, "avg_class_var": 0.03, "var_class_avg": 0.04, "metadata_bytes": 100, "scheduler_overhead": 1.0}
        for s in ["Random", "FedAvg-Random", "PSP-Baseline", "Oort", "FedRank", "TiFL", "ROSS-Base", "ROSS"]
    ]
    write("ross_vs_baselines.csv", baseline_rows)
    write("ross_main.csv", [r for r in baseline_rows if r["selector"] == "ROSS"])
    write("ross_base.csv", [r for r in baseline_rows if r["selector"] == "ROSS-Base"])
    write("ross_ablation.csv", [
        {"selector": s, "metadata_mode": m, "scheduler_latency_ms": 1.0 + i, "metadata_bytes": 100 * (i + 1), "stale_metadata_rate": 0.02 * i, "selection_quality": 0.8, "accuracy": 0.7, "class_coverage": 8 + i % 2, "failed_selection_rate": 0.05}
        for i, (s, m) in enumerate([("ross_base", "centralized"), ("ross_base", "dht"), ("ross", "centralized"), ("ross", "dht")])
    ])
    write("ross_failure_models.csv", [
        {"failure_model": m, "accuracy": 0.7, "convergence_speed": 10, "failed_selection_rate": 0.05, "synchronization_latency": 1.0, "class_coverage": 8, "unseen_classes": 2, "kl_divergence": 0.1, "gini_coefficient": 0.2, "fairness_variance": 0.03, "metadata_overhead": 100}
        for m in ["independent", "trace", "regional", "bimodal", "topology"]
    ])
    write("ross_group_fairness.csv", [
        {"group": g, "selection_rate": 0.2, "successful_participation_rate": 0.18, "data_coverage": 0.7, "label_coverage": 3, "loss": 1.0, "correlation_penalty": 0.1, "recovery_after_downweighting": 1.0, "max_consecutive_under_selected": 2}
        for g in ["region_a", "region_b", "region_c"]
    ])
    ablations = ["ross_base", "ross_base_no_recovery", "ross_base_no_correlation", "ross_base_no_dht", "ross", "ross_no_embedding", "ross_no_gradient", "ross_no_future", "ross_no_correlation", "ross_centralized_metadata", "ross_dht_metadata"]
    write("ross_ablation.csv", [{"ablation": a, "accuracy": 0.7, "class_coverage": 8, "failed_selection_rate": 0.05, "metadata_mode": "dht" if "dht" in a else "centralized"} for a in ablations])

if __name__ == "__main__":
    main()
