"""Prototype DHT-style metadata store with TTL/staleness instrumentation."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional

from .instrumentation import estimate_bytes


@dataclass
class MetadataRecord:
    value: Any
    publisher: str
    publish_time: float
    ttl_seconds: float

    def expired(self, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return (now - self.publish_time) > self.ttl_seconds

    def stale(self, max_age_seconds: float, now: Optional[float] = None) -> bool:
        now = time.time() if now is None else now
        return (now - self.publish_time) > max_age_seconds


@dataclass
class DHTProtocolStats:
    joins: int = 0
    leaves: int = 0
    publishes: int = 0
    lookups: int = 0
    ttl_expirations: int = 0
    stale_detections: int = 0
    messages_this_round: int = 0
    metadata_bytes_this_round: int = 0
    consistency_delays_ms: list[float] = field(default_factory=list)

    def reset_round(self) -> None:
        self.messages_this_round = 0
        self.metadata_bytes_this_round = 0
        self.consistency_delays_ms.clear()


class PrototypeDHTMetadataStore:
    """A centralized in-process prototype of a DHT-style overlay.

    It models DHT protocol events (join/leave/publish/lookup/TTL/staleness)
    without implementing distributed routing. Assumptions: trusted server clock,
    in-memory storage, and a configurable neighbor-set size used for logging.
    """

    def __init__(self, ttl_seconds: float = 60.0, stale_after_seconds: float = 30.0, neighbor_set_size: int = 4):
        self.ttl_seconds = ttl_seconds
        self.stale_after_seconds = stale_after_seconds
        self.neighbor_set_size = neighbor_set_size
        self.records: Dict[str, MetadataRecord] = {}
        self.nodes: set[str] = set()
        self.stats = DHTProtocolStats()

    def join(self, node_id: str) -> None:
        self.nodes.add(node_id)
        self.stats.joins += 1
        self.stats.messages_this_round += max(1, self.neighbor_set_size)

    def leave(self, node_id: str) -> None:
        self.nodes.discard(node_id)
        self.stats.leaves += 1
        self.stats.messages_this_round += max(1, self.neighbor_set_size)

    def publish(self, key: str, value: Any, publisher: str, ttl_seconds: Optional[float] = None, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        ttl = self.ttl_seconds if ttl_seconds is None else ttl_seconds
        self.records[key] = MetadataRecord(value=value, publisher=publisher, publish_time=now, ttl_seconds=ttl)
        self.stats.publishes += 1
        self.stats.messages_this_round += max(1, self.neighbor_set_size)
        self.stats.metadata_bytes_this_round += estimate_bytes(value)

    def lookup(self, key: str, now: Optional[float] = None) -> Any:
        now = time.time() if now is None else now
        self.stats.lookups += 1
        self.stats.messages_this_round += max(1, self.neighbor_set_size)
        rec = self.records.get(key)
        if rec is None:
            return None
        delay_ms = max(0.0, (now - rec.publish_time) * 1000.0)
        self.stats.consistency_delays_ms.append(delay_ms)
        if rec.expired(now):
            self.stats.ttl_expirations += 1
            self.records.pop(key, None)
            return None
        if rec.stale(self.stale_after_seconds, now):
            self.stats.stale_detections += 1
        self.stats.metadata_bytes_this_round += estimate_bytes(rec.value)
        return rec.value

    def expire(self, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        expired = [k for k, v in self.records.items() if v.expired(now)]
        for key in expired:
            self.records.pop(key, None)
        self.stats.ttl_expirations += len(expired)
        return len(expired)

    def stale_rate(self, now: Optional[float] = None) -> float:
        now = time.time() if now is None else now
        if not self.records:
            return 0.0
        stale = sum(1 for rec in self.records.values() if rec.stale(self.stale_after_seconds, now))
        return stale / float(len(self.records))
