"""Lightweight instrumentation utilities for scheduler/system experiments."""
from __future__ import annotations

import csv
import json
import os
import pickle
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Optional


def ensure_results_dir(path: str | os.PathLike[str] = "results") -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def estimate_bytes(obj: Any) -> int:
    """Best-effort byte estimate for Python objects and serialized metadata."""
    if obj is None:
        return 0
    if isinstance(obj, bytes):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    try:
        return len(json.dumps(obj, default=str).encode("utf-8"))
    except (TypeError, ValueError):
        return len(pickle.dumps(obj))


@dataclass
class RoundTiming:
    round: int
    selector: str
    num_clients: int
    num_selected: int
    selection_time_ms: float = 0.0
    availability_time_ms: float = 0.0
    recovery_time_ms: float = 0.0
    correlation_time_ms: float = 0.0
    dht_lookup_time_ms: float = 0.0
    dht_update_time_ms: float = 0.0
    subset_optimization_time_ms: float = 0.0
    embedding_time_ms: float = 0.0
    gradient_time_ms: float = 0.0
    scheduler_total_time_ms: float = 0.0
    training_time_ms: float = 0.0
    aggregation_time_ms: float = 0.0
    round_total_time_ms: float = 0.0
    _starts: Dict[str, float] = field(default_factory=dict, repr=False)

    @contextmanager
    def measure(self, field_name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000.0
            setattr(self, field_name, getattr(self, field_name) + elapsed)

    def to_row(self) -> Dict[str, Any]:
        row = asdict(self)
        row.pop("_starts", None)
        return row


@dataclass
class CommunicationOverhead:
    round: int
    selector: str
    model_download_bytes: int = 0
    model_upload_bytes: int = 0
    dht_metadata_bytes: int = 0
    availability_metadata_bytes: int = 0
    correlation_metadata_bytes: int = 0
    embedding_metadata_bytes: int = 0
    gradient_metadata_bytes: int = 0

    @property
    def total_metadata_bytes(self) -> int:
        return int(
            self.dht_metadata_bytes
            + self.availability_metadata_bytes
            + self.correlation_metadata_bytes
            + self.embedding_metadata_bytes
            + self.gradient_metadata_bytes
        )

    @property
    def metadata_to_model_ratio(self) -> float:
        model = self.model_download_bytes + self.model_upload_bytes
        return 0.0 if model <= 0 else self.total_metadata_bytes / float(model)

    def to_row(self) -> Dict[str, Any]:
        row = asdict(self)
        row["total_metadata_bytes"] = self.total_metadata_bytes
        row["metadata_to_model_ratio"] = self.metadata_to_model_ratio
        return row


class CsvJsonLogger:
    """Append dict rows to CSV and JSONL with stable headers."""

    def __init__(self, csv_path: str | os.PathLike[str], json_path: Optional[str | os.PathLike[str]] = None, fieldnames: Optional[list[str]] = None):
        self.csv_path = Path(csv_path)
        self.json_path = Path(json_path) if json_path else self.csv_path.with_suffix(".jsonl")
        self.fieldnames = fieldnames
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, row: Mapping[str, Any]) -> None:
        fieldnames = self.fieldnames or list(row.keys())
        exists = self.csv_path.exists()
        with self.csv_path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow({k: row.get(k) for k in fieldnames})
        with self.json_path.open("a") as f:
            f.write(json.dumps(dict(row), default=str) + "\n")


SYSTEM_OVERHEAD_FIELDS = [
    "round", "selector", "num_clients", "num_selected", "selection_time_ms", "availability_time_ms",
    "recovery_time_ms", "correlation_time_ms", "dht_lookup_time_ms", "dht_update_time_ms",
    "subset_optimization_time_ms", "embedding_time_ms", "gradient_time_ms", "scheduler_total_time_ms",
    "training_time_ms", "aggregation_time_ms", "round_total_time_ms",
]

COMMUNICATION_OVERHEAD_FIELDS = [
    "round", "selector", "model_download_bytes", "model_upload_bytes", "dht_metadata_bytes",
    "availability_metadata_bytes", "correlation_metadata_bytes", "embedding_metadata_bytes",
    "gradient_metadata_bytes", "total_metadata_bytes", "metadata_to_model_ratio",
]
