"""Selector registry and naming aliases for ROSS experiments."""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable

CANONICAL_SELECTORS = [
    "random",
    "fedavg_random",
    "psp_baseline",
    "oort",
    "fedrank",
    "tifl",
    "ross_base",
    "ross",
]

PLOT_LABELS = {
    "random": "Random",
    "fedavg_random": "FedAvg-Random",
    "psp_baseline": "PSP-Baseline",
    "oort": "Oort",
    "fedrank": "FedRank",
    "tifl": "TiFL",
    "ross_base": "ROSS-Base",
    "ross": "ROSS",
}

ALIASES = {
    "awpsp": "ross_base",
    "aw-psp": "ross_base",
    "subset_awpsp": "ross",
    "subsetawareawpsp": "ross",
    "subset_aware_awpsp": "ross",
    "psp": "psp_baseline",
}

PLACEHOLDER_SELECTORS = {"fedrank", "tifl"}

RESULT_FILENAMES = {
    "main": "results/ross_main.csv",
    "base": "results/ross_base.csv",
    "vs_baselines": "results/ross_vs_baselines.csv",
    "ablation": "results/ross_ablation.csv",
    "system_overhead": "results/ross_system_overhead.csv",
    "communication_overhead": "results/ross_communication_overhead.csv",
    "scalability": "results/ross_scalability.csv",
    "failure_models": "results/ross_failure_models.csv",
    "group_fairness": "results/ross_group_fairness.csv",
}

PLOT_FILENAMES = {
    "accuracy": "plots/ross_accuracy.png",
    "fairness": "plots/ross_fairness.png",
    "overhead": "plots/ross_overhead.png",
    "scalability": "plots/ross_scalability.png",
    "ablation": "plots/ross_ablation.png",
    "failure_models": "plots/ross_failure_models.png",
}


def normalize_selector(name: str | None, warn: bool = True) -> str:
    raw = (name or "ross_base").lower()
    canonical = ALIASES.get(raw, raw)
    if warn and raw in ALIASES:
        warnings.warn(f"Deprecated selector name. Use {canonical} instead.", DeprecationWarning, stacklevel=2)
        print(f"Deprecated selector name. Use {canonical} instead.")
    if canonical not in CANONICAL_SELECTORS:
        raise ValueError(f"Unknown selector '{name}'. Expected one of {CANONICAL_SELECTORS}.")
    return canonical


def selector_label(name: str) -> str:
    return PLOT_LABELS[normalize_selector(name, warn=False)]


def is_placeholder_selector(name: str) -> bool:
    return normalize_selector(name, warn=False) in PLACEHOLDER_SELECTORS
