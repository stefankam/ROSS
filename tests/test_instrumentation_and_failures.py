import csv
from pathlib import Path

from server.client_selectors.ross import ClientMetadata, ROSSSelector, ROSSBaseSelector, ROSSConfig
from server.failure_models import bimodal_failures, regional_failures, topology_failures
from server.group_fairness import GroupFairnessTracker
from server.instrumentation import CommunicationOverhead, CsvJsonLogger, RoundTiming, estimate_bytes
from server.metadata_store import PrototypeDHTMetadataStore


def test_timing_logger_writes_csv(tmp_path):
    timing = RoundTiming(round=1, selector="ross", num_clients=10, num_selected=2)
    with timing.measure("selection_time_ms"):
        sum(range(10))
    logger = CsvJsonLogger(tmp_path / "system_overhead.csv")
    logger.append(timing.to_row())
    rows = list(csv.DictReader((tmp_path / "system_overhead.csv").open()))
    assert rows[0]["selector"] == "ross"
    assert float(rows[0]["selection_time_ms"]) >= 0.0


def test_byte_counter_and_ratio():
    assert estimate_bytes({"a": 1}) > 0
    comm = CommunicationOverhead(round=0, selector="ross_base", model_download_bytes=100, model_upload_bytes=100, dht_metadata_bytes=20, availability_metadata_bytes=10)
    assert comm.total_metadata_bytes == 30
    assert comm.metadata_to_model_ratio == 0.15


def test_dht_metadata_ttl_and_stale_detection():
    store = PrototypeDHTMetadataStore(ttl_seconds=1.0, stale_after_seconds=0.25)
    store.join("h1")
    store.publish("h1/availability", {"availability": 1}, "h1", now=10.0)
    assert store.lookup("h1/availability", now=10.5) == {"availability": 1}
    assert store.stats.stale_detections == 1
    assert store.lookup("h1/availability", now=12.0) is None
    assert store.stats.ttl_expirations == 1


def test_regional_bimodal_topology_failure_injection():
    clients = [f"h{i}" for i in range(12)]
    regional = regional_failures(clients, num_regions=3, outage_probability=0.0, scheduled_region=1)
    assert regional.failed_clients == {"h1", "h4", "h7", "h10"}
    bimodal = bimodal_failures(clients, round_idx=0, night_failure_probability=1.0, day_failure_probability=0.0)
    assert {"h0", "h2", "h4"}.issubset(bimodal.failed_clients)
    topo = topology_failures(clients, switch_size=4, spike_probability=1.0)
    assert topo.failed_clients == set(clients)


def test_group_fairness_metrics_and_mitigation():
    groups = {"h0": "a", "h1": "a", "h2": "b"}
    tracker = GroupFairnessTracker(groups, min_group_participation_rate=0.5)
    metrics = tracker.update(["h0"], label_map={"h0": [1]}, penalties={"h0": 0.2})
    assert metrics["b"]["max_consecutive_under_selected"] == 1.0
    mitigated = tracker.enforce_min_participation(["h0"], ["h1", "h2"], k=2)
    assert len(mitigated) == 2


def test_subset_candidate_prefiltering():
    clients = [ClientMetadata(str(i), availability_score=float(i), recovery_probability=1.0) for i in range(20)]
    selector = ROSSSelector(ROSSConfig(candidate_pool_size=5))
    selected = selector.select(clients, 3)
    assert selector.last_candidate_pool_size == 5
    assert selected[0] == "19"


def test_scheduler_scalability_benchmark_core():
    clients = [ClientMetadata(str(i), availability_score=1.0, recovery_probability=1.0, embedding_centroid=[float(i), 1.0]) for i in range(100)]
    selector = ROSSSelector(ROSSConfig(candidate_pool_size=20))
    selected = selector.select(clients, 10)
    assert len(selected) == 10
    assert selector.last_timing["subset_optimization_time_ms"] >= 0.0
