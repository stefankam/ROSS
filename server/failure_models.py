"""Selectable correlated-failure models for scheduler experiments."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Set


@dataclass
class FailureModelResult:
    failed_clients: Set[str]
    model: str
    parameters: Dict[str, object]


def independent_failures(clients: Sequence[str], p: float, seed: int = 0) -> FailureModelResult:
    rng = random.Random(seed)
    failed = {c for c in clients if rng.random() < p}
    return FailureModelResult(failed, "independent", {"p": p, "seed": seed})


def trace_failures(clients: Sequence[str], traces: Mapping[str, Sequence[int]], round_idx: int) -> FailureModelResult:
    failed = set()
    for c in clients:
        trace = traces.get(c) or traces.get(c.lower()) or []
        if trace:
            available = int(trace[round_idx % len(trace)])
            if available <= 0:
                failed.add(c)
    return FailureModelResult(failed, "trace", {"round": round_idx})


def regional_failures(clients: Sequence[str], num_regions: int = 3, outage_probability: float = 0.2, seed: int = 0, scheduled_region: int | None = None) -> FailureModelResult:
    rng = random.Random(seed)
    regions: Dict[int, List[str]] = {i: [] for i in range(num_regions)}
    for idx, client in enumerate(clients):
        regions[idx % num_regions].append(client)
    failed_regions = []
    for region in regions:
        if scheduled_region == region or rng.random() < outage_probability:
            failed_regions.append(region)
    failed = {c for r in failed_regions for c in regions[r]}
    return FailureModelResult(failed, "regional", {"num_regions": num_regions, "failed_regions": failed_regions, "outage_probability": outage_probability})


def bimodal_failures(clients: Sequence[str], round_idx: int, period: int = 24, night_failure_probability: float = 0.8, day_failure_probability: float = 0.1, seed: int = 0) -> FailureModelResult:
    rng = random.Random(seed + round_idx)
    hour = round_idx % period
    failed = set()
    for idx, client in enumerate(clients):
        night_group = idx % 2 == 0
        is_night = hour < period // 3 or hour >= 2 * period // 3
        p = night_failure_probability if night_group == is_night else day_failure_probability
        if rng.random() < p:
            failed.add(client)
    return FailureModelResult(failed, "bimodal", {"round": round_idx, "period": period, "hour": hour, "night_failure_probability": night_failure_probability, "day_failure_probability": day_failure_probability})


def topology_failures(clients: Sequence[str], switch_size: int = 10, spike_probability: float = 0.2, seed: int = 0) -> FailureModelResult:
    rng = random.Random(seed)
    switches: Dict[int, List[str]] = {}
    for idx, client in enumerate(clients):
        switches.setdefault(idx // max(1, switch_size), []).append(client)
    failed_switches = [sid for sid in switches if rng.random() < spike_probability]
    failed = {c for sid in failed_switches for c in switches[sid]}
    return FailureModelResult(failed, "topology", {"switch_size": switch_size, "failed_switches": failed_switches, "spike_probability": spike_probability})


def inject_failures(model: str, clients: Sequence[str], round_idx: int = 0, seed: int = 0, traces: Mapping[str, Sequence[int]] | None = None, **params) -> FailureModelResult:
    model = (model or "independent").lower()
    if model == "independent":
        return independent_failures(clients, float(params.get("p", 0.1)), seed + round_idx)
    if model == "trace":
        return trace_failures(clients, traces or {}, round_idx)
    if model == "regional":
        return regional_failures(clients, int(params.get("num_regions", 3)), float(params.get("outage_probability", 0.2)), seed + round_idx, params.get("scheduled_region"))
    if model == "bimodal":
        return bimodal_failures(clients, round_idx, int(params.get("period", 24)), float(params.get("night_failure_probability", 0.8)), float(params.get("day_failure_probability", 0.1)), seed)
    if model == "topology":
        return topology_failures(clients, int(params.get("switch_size", 10)), float(params.get("spike_probability", 0.2)), seed + round_idx)
    raise ValueError(f"Unknown failure model: {model}")
