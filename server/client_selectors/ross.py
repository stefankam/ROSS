"""ROSS: Reliable Optimized Synchronization Scheduler.

ROSS is an independent reliability-aware subset synchronization scheduler
for federated learning under correlated failures.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple



def cosine_distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]], neutral: float = 0.5) -> float:
    """Return cosine distance in [0, 1] with a safe neutral fallback."""
    if a is None or b is None:
        return neutral
    try:
        av = [float(x) for x in a]
        bv = [float(x) for x in b]
    except (TypeError, ValueError):
        return neutral
    if not av or not bv or len(av) != len(bv):
        return neutral
    norm_a = math.sqrt(sum(x * x for x in av))
    norm_b = math.sqrt(sum(x * x for x in bv))
    denom = norm_a * norm_b
    if denom <= 1e-12 or not math.isfinite(denom):
        return neutral
    sim = sum(x * y for x, y in zip(av, bv)) / denom
    sim = max(-1.0, min(1.0, sim))
    return (1.0 - sim) / 2.0


@dataclass
class ROSSConfig:
    alpha: float = 1.0
    beta: float = 1.0
    gamma: float = 0.5
    delta: float = 0.2
    lambda_corr: float = 1.0
    w_embedding: float = 0.5
    w_gradient: float = 0.5
    prefilter_multiplier: int = 5
    prefilter_min: int = 0
    candidate_pool_size: Optional[int] = None
    disable_embedding_diversity: bool = False
    disable_gradient_novelty: bool = False
    disable_future_coverage: bool = False
    disable_subset_greedy: bool = False
    disable_correlation_penalty: bool = False
    disable_freshness: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> "ROSSConfig":
        def f(name: str, default: float) -> float:
            return float(env.get(name, default))
        def i(name: str, default: int) -> int:
            return int(env.get(name, default))
        def b(name: str, default: bool = False) -> bool:
            return str(env.get(name, str(default))).lower() in {"1", "true", "yes", "on"}
        return cls(
            alpha=f("ROSS_ALPHA", 1.0),
            beta=f("ROSS_BETA", 1.0),
            gamma=f("ROSS_GAMMA", 0.5),
            delta=f("ROSS_DELTA", 0.2),
            lambda_corr=f("ROSS_LAMBDA_CORR", 1.0),
            w_embedding=f("ROSS_W_EMBEDDING", 0.5),
            w_gradient=f("ROSS_W_GRADIENT", 0.5),
            prefilter_multiplier=i("ROSS_PREFILTER_MULTIPLIER", 5),
            prefilter_min=i("ROSS_PREFILTER_MIN", 0),
            candidate_pool_size=(i("ROSS_CANDIDATE_POOL_SIZE", i("SUBSET_CANDIDATE_POOL_SIZE", 0)) or None),
            disable_embedding_diversity=b("DISABLE_EMBEDDING_DIVERSITY"),
            disable_gradient_novelty=b("DISABLE_GRADIENT_NOVELTY"),
            disable_future_coverage=b("DISABLE_FUTURE_COVERAGE"),
            disable_subset_greedy=b("DISABLE_SUBSET_GREEDY"),
            disable_correlation_penalty=b("DISABLE_CORRELATION_PENALTY"),
            disable_freshness=b("DISABLE_FRESHNESS"),
        )


@dataclass
class ClientMetadata:
    client_id: str
    availability_score: float = 1.0
    recovery_probability: float = 1.0
    correlation_penalty: float = 0.0
    freshness_score: float = 0.0
    historical_selection_count: int = 0
    last_selected_round: Optional[int] = None
    label_distribution: Optional[Mapping[int, float]] = None
    embedding_centroid: Optional[Sequence[float]] = None
    gradient_signature: Optional[Sequence[float]] = None
    future_availability_prediction: Optional[float] = None
    failed: bool = False
    unavailable: bool = False
    raw: Mapping[str, Any] = field(default_factory=dict)


class ROSSSelector:
    """Greedy subset optimizer for ROSS candidate sets."""

    def __init__(self, config: Optional[ROSSConfig] = None):
        self.config = config or ROSSConfig()
        self.last_selection_details: List[Dict[str, Any]] = []
        self.last_timing: Dict[str, float] = {"subset_optimization_time_ms": 0.0, "embedding_time_ms": 0.0, "gradient_time_ms": 0.0}
        self.last_candidate_pool_size: int = 0

    def reliability_score(self, c: ClientMetadata) -> float:
        return max(0.0, c.availability_score) * max(0.0, c.recovery_probability)

    def embedding_diversity(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> float:
        start = time.perf_counter()
        if self.config.disable_embedding_diversity:
            self.last_timing["embedding_time_ms"] += (time.perf_counter() - start) * 1000.0
            return 0.0
        if c.embedding_centroid is None:
            value = self._label_diversity(c, selected) if c.label_distribution else 0.5
            self.last_timing["embedding_time_ms"] += (time.perf_counter() - start) * 1000.0
            return value
        peers = [s.embedding_centroid for s in selected if s.embedding_centroid is not None]
        if not peers:
            self.last_timing["embedding_time_ms"] += (time.perf_counter() - start) * 1000.0
            return 1.0
        distances = [cosine_distance(c.embedding_centroid, p) for p in peers]
        value = float(sum(distances) / len(distances))
        self.last_timing["embedding_time_ms"] += (time.perf_counter() - start) * 1000.0
        return value

    def gradient_novelty(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> float:
        start = time.perf_counter()
        if self.config.disable_gradient_novelty:
            self.last_timing["gradient_time_ms"] += (time.perf_counter() - start) * 1000.0
            return 0.0
        if c.gradient_signature is None:
            self.last_timing["gradient_time_ms"] += (time.perf_counter() - start) * 1000.0
            return 0.5
        peers = [s.gradient_signature for s in selected if s.gradient_signature is not None]
        if not peers:
            self.last_timing["gradient_time_ms"] += (time.perf_counter() - start) * 1000.0
            return 1.0
        distances = [cosine_distance(c.gradient_signature, p) for p in peers]
        value = float(sum(distances) / len(distances))
        self.last_timing["gradient_time_ms"] += (time.perf_counter() - start) * 1000.0
        return value

    def information_diversity(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> Tuple[float, float, float]:
        emb = self.embedding_diversity(c, selected)
        grad = self.gradient_novelty(c, selected)
        total_w = max(1e-12, (0.0 if self.config.disable_embedding_diversity else self.config.w_embedding) + (0.0 if self.config.disable_gradient_novelty else self.config.w_gradient))
        score = ((0.0 if self.config.disable_embedding_diversity else self.config.w_embedding * emb) + (0.0 if self.config.disable_gradient_novelty else self.config.w_gradient * grad)) / total_w
        return score, emb, grad

    def future_coverage_score(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> float:
        if self.config.disable_future_coverage:
            return 0.0
        pred = c.future_availability_prediction
        if pred is None:
            pred = max(c.availability_score, c.recovery_probability)
        pred = max(0.0, min(1.0, float(pred)))
        info_value = max(self._label_rarity(c), self.embedding_diversity(c, selected))
        return float(info_value * (1.0 - pred))

    def correlation_risk(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> float:
        if self.config.disable_correlation_penalty:
            return 0.0
        risk = max(0.0, float(c.correlation_penalty))
        corr_map = c.raw.get("correlation", {}) if isinstance(c.raw, Mapping) else {}
        for s in selected:
            val = 0.0
            if isinstance(corr_map, Mapping):
                peer = corr_map.get(s.client_id, 0.0)
                if isinstance(peer, (set, list, tuple, dict)):
                    val = min(1.0, len(peer) / max(1.0, c.raw.get("current_round", 1)))
                else:
                    val = float(peer or 0.0)
            risk = max(risk, val)
        return risk

    def marginal_score(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> Dict[str, float]:
        reliability = self.reliability_score(c)
        info, emb, grad = self.information_diversity(c, selected)
        future = self.future_coverage_score(c, selected)
        freshness = 0.0 if self.config.disable_freshness else max(0.0, float(c.freshness_score))
        corr = self.correlation_risk(c, selected)
        final = (self.config.alpha * reliability + self.config.beta * info + self.config.gamma * future + self.config.delta * freshness - self.config.lambda_corr * corr)
        return {"reliability": reliability, "information_diversity": info, "embedding_diversity": emb, "gradient_novelty": grad, "future_coverage": future, "freshness": freshness, "correlation_penalty": corr, "marginal_score": final}

    def select(self, clients: Sequence[ClientMetadata], k: int, candidate_pool_size: Optional[int] = None) -> List[str]:
        opt_start = time.perf_counter()
        self.last_timing = {"subset_optimization_time_ms": 0.0, "embedding_time_ms": 0.0, "gradient_time_ms": 0.0}
        viable = [c for c in clients if not c.failed and not c.unavailable]
        if k <= 0 or not viable:
            self.last_selection_details = []
            return []
        pool_size = candidate_pool_size or self.config.candidate_pool_size or min(len(viable), max(self.config.prefilter_min, k * self.config.prefilter_multiplier))
        ranked = sorted(viable, key=lambda c: (self.reliability_score(c) + (0.0 if self.config.disable_freshness else self.config.delta * c.freshness_score)), reverse=True)
        pool = ranked[: min(len(ranked), max(k, pool_size))]
        self.last_candidate_pool_size = len(pool)
        selected: List[ClientMetadata] = []
        details: List[Dict[str, Any]] = []
        if self.config.disable_subset_greedy:
            for c in pool[:k]:
                score = self.marginal_score(c, selected)
                selected.append(c)
                details.append({"client_id": c.client_id, **score})
        else:
            remaining = list(pool)
            while remaining and len(selected) < k:
                best = max(remaining, key=lambda c: self.marginal_score(c, selected)["marginal_score"])
                score = self.marginal_score(best, selected)
                selected.append(best)
                details.append({"client_id": best.client_id, **score})
                remaining.remove(best)
        self.last_selection_details = details
        self.last_timing["subset_optimization_time_ms"] = (time.perf_counter() - opt_start) * 1000.0
        return [c.client_id for c in selected]

    def _label_diversity(self, c: ClientMetadata, selected: Sequence[ClientMetadata]) -> float:
        cand = set((c.label_distribution or {}).keys())
        if not cand:
            return 0.5
        covered: Set[int] = set()
        for s in selected:
            covered.update((s.label_distribution or {}).keys())
        if not covered:
            return 1.0
        return len(cand - covered) / max(1, len(cand))

    def _label_rarity(self, c: ClientMetadata) -> float:
        dist = c.label_distribution or {}
        if not dist:
            return 0.5
        vals = [max(0.0, float(v)) for v in dist.values()]
        total = sum(vals)
        if total <= 0:
            return 0.5
        probs = [v / total for v in vals]
        # More concentrated/rare clients get higher information value.
        return 1.0 - (len(probs) / 10.0) * (1.0 / max(1, len(probs)))


def average_pairwise_distance(items: Sequence[Optional[Sequence[float]]]) -> float:
    vectors = [v for v in items if v is not None]
    if len(vectors) < 2:
        return 0.0
    vals = []
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            vals.append(cosine_distance(vectors[i], vectors[j]))
    return float(sum(vals) / len(vals)) if vals else 0.0


class ROSSBaseSelector(ROSSSelector):
    """Reliability-only ROSS ablation without diversity, future coverage, or greedy subset optimization."""

    def __init__(self, config: Optional[ROSSConfig] = None):
        cfg = config or ROSSConfig()
        cfg.beta = 0.0
        cfg.gamma = 0.0
        cfg.disable_embedding_diversity = True
        cfg.disable_gradient_novelty = True
        cfg.disable_future_coverage = True
        cfg.disable_subset_greedy = True
        super().__init__(cfg)


# Backward-compatible aliases. New code should use ROSSSelector/ROSSConfig.
SubsetAwareConfig = ROSSConfig
SubsetAwareAWPSP = ROSSSelector
