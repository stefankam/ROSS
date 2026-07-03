#!/usr/bin/env python3
"""Benchmark selector scalability over synthetic populations."""
from __future__ import annotations

import csv
import sys
import random
import resource
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

from server.client_selectors.ross import ClientMetadata, ROSSSelector, ROSSBaseSelector, ROSSConfig

RESULTS = Path("results"); PLOTS = Path("plots")
RESULTS.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)


def make_clients(n):
    rng = random.Random(7 + n)
    return [ClientMetadata(f"h{i}", availability_score=rng.random(), recovery_probability=0.8 + 0.2 * rng.random(), freshness_score=float(i % 10), label_distribution={i % 10: 1.0}, embedding_centroid=None, gradient_signature=None) for i in range(n)]


def main():
    rows = []
    for n in [100, 300, 1000, 3000, 10000]:
        clients = make_clients(n)
        for k in [10, 30, 100]:
            selector = ROSSSelector(ROSSConfig(candidate_pool_size=min(5 * k, n)))
            start = time.perf_counter()
            selector.select(clients, min(k, n))
            elapsed = (time.perf_counter() - start) * 1000.0
            rows.append({
                "num_clients": n,
                "k": k,
                "selection_runtime_ms": elapsed,
                "memory_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "metadata_lookups": selector.last_candidate_pool_size,
                "pairwise_similarity_computations": selector.last_candidate_pool_size * min(k, n),
                "candidate_prefilter_size": selector.last_candidate_pool_size,
                "asymptotic_note": "O(N log N + K*M) with M candidate prefilter",
            })
    with (RESULTS / "ross_scalability.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    if plt:
        for y, name in [("selection_runtime_ms", "ross_scalability.png"), ("memory_kb", "ross_scalability_memory.png")]:
            plt.figure()
            for k in [10, 30, 100]:
                xs = [r["num_clients"] for r in rows if r["k"] == k]
                ys = [r[y] for r in rows if r["k"] == k]
                plt.plot(xs, ys, label=f"K={k}")
            plt.xlabel("N"); plt.ylabel(y); plt.legend(); plt.tight_layout(); plt.savefig(PLOTS / name); plt.close()
    else:
        (PLOTS / "ross_scalability.png").write_text("matplotlib unavailable")
        (PLOTS / "ross_scalability_memory.png").write_text("matplotlib unavailable")

if __name__ == "__main__":
    main()
