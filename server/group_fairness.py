"""Group fairness safety metrics for correlated-client downweighting."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Sequence, Set


@dataclass
class GroupFairnessTracker:
    groups: Mapping[str, str]
    min_group_participation_rate: float = 0.0
    rounds: int = 0
    selected_counts: Dict[str, int] = field(default_factory=dict)
    success_counts: Dict[str, int] = field(default_factory=dict)
    under_selected_streak: Dict[str, int] = field(default_factory=dict)
    max_under_selected_streak: Dict[str, int] = field(default_factory=dict)
    penalty_sum: Dict[str, float] = field(default_factory=dict)
    loss_sum: Dict[str, float] = field(default_factory=dict)
    loss_count: Dict[str, int] = field(default_factory=dict)
    label_coverage: Dict[str, Set[int]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for group in set(self.groups.values()):
            self.selected_counts.setdefault(group, 0)
            self.success_counts.setdefault(group, 0)
            self.under_selected_streak.setdefault(group, 0)
            self.max_under_selected_streak.setdefault(group, 0)
            self.penalty_sum.setdefault(group, 0.0)
            self.label_coverage.setdefault(group, set())

    def update(self, selected: Sequence[str], successful: Sequence[str] | None = None, label_map: Mapping[str, Sequence[int]] | None = None, losses: Mapping[str, float] | None = None, penalties: Mapping[str, float] | None = None) -> Dict[str, Dict[str, float]]:
        self.rounds += 1
        selected_set = set(selected)
        successful_set = set(successful if successful is not None else selected)
        label_map = label_map or {}
        losses = losses or {}
        penalties = penalties or {}
        groups = set(self.groups.values())
        for group in groups:
            members = [c for c, g in self.groups.items() if g == group]
            group_selected = [c for c in members if c in selected_set]
            group_success = [c for c in members if c in successful_set]
            self.selected_counts[group] += len(group_selected)
            self.success_counts[group] += len(group_success)
            for c in group_selected:
                self.label_coverage.setdefault(group, set()).update(int(x) for x in label_map.get(c, []))
                self.penalty_sum[group] += float(penalties.get(c, 0.0))
                if c in losses:
                    self.loss_sum[group] = self.loss_sum.get(group, 0.0) + float(losses[c])
                    self.loss_count[group] = self.loss_count.get(group, 0) + 1
            rate = self.selected_counts[group] / max(1.0, self.rounds * max(1, len(members)))
            if rate < self.min_group_participation_rate:
                self.under_selected_streak[group] += 1
            else:
                self.under_selected_streak[group] = 0
            self.max_under_selected_streak[group] = max(self.max_under_selected_streak[group], self.under_selected_streak[group])
        return self.metrics()

    def metrics(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for group in set(self.groups.values()):
            members = [c for c, g in self.groups.items() if g == group]
            denom = max(1.0, self.rounds * max(1, len(members)))
            selected = self.selected_counts.get(group, 0)
            success = self.success_counts.get(group, 0)
            out[group] = {
                "selection_rate": selected / denom,
                "successful_participation_rate": success / denom,
                "data_coverage": len(self.label_coverage.get(group, set())) / 10.0,
                "label_coverage": float(len(self.label_coverage.get(group, set()))),
                "loss": self.loss_sum.get(group, 0.0) / max(1, self.loss_count.get(group, 0)),
                "correlation_penalty": self.penalty_sum.get(group, 0.0) / max(1, selected),
                "recovery_after_downweighting": 1.0 if self.under_selected_streak.get(group, 0) == 0 else 0.0,
                "max_consecutive_under_selected": float(self.max_under_selected_streak.get(group, 0)),
            }
        return out

    def enforce_min_participation(self, selected: list[str], candidates: Sequence[str], k: int) -> list[str]:
        """Softly inject under-selected groups when possible without exceeding K."""
        if self.min_group_participation_rate <= 0 or len(selected) >= k:
            return selected[:k]
        selected_set = set(selected)
        ordered_groups = sorted(self.metrics().items(), key=lambda kv: kv[1]["selection_rate"])
        for group, metric in ordered_groups:
            if len(selected) >= k or metric["selection_rate"] >= self.min_group_participation_rate:
                continue
            replacement = next((c for c in candidates if self.groups.get(c) == group and c not in selected_set), None)
            if replacement is not None:
                selected.append(replacement)
                selected_set.add(replacement)
        return selected[:k]
