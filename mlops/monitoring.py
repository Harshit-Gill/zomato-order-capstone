"""In-process monitoring for the API (Part E task 4): a counter, a gauge and a latency distribution,
plus the structured JSON-lines prediction log."""
import json
import os
import threading
from collections import deque
from datetime import datetime, timezone

import numpy as np

LOG_PATH = "logs/predictions.jsonl"


class Monitor:
    def __init__(self, window: int = 100):
        self._lock = threading.Lock()
        self.total_predictions = 0               # counter
        self.total_errors = 0                    # counter
        self._recent_flags = deque(maxlen=window)  # feeds the gauge
        self._latencies_ms = []                  # distribution

    def record(self, latency_ms: float, flagged: int | None = None, error: bool = False) -> None:
        with self._lock:
            if error:
                self.total_errors += 1
            else:
                self.total_predictions += 1
            self._latencies_ms.append(latency_ms)
            if flagged is not None:
                self._recent_flags.append(int(flagged))

    @property
    def flagged_share_last_100(self) -> float:
        """Gauge: share of the last 100 cancel-risk predictions that were flagged."""
        with self._lock:
            return float(np.mean(self._recent_flags)) if self._recent_flags else 0.0

    def latency_percentiles(self) -> dict:
        with self._lock:
            lat = np.asarray(self._latencies_ms)
        if lat.size == 0:
            return {"p50_ms": None, "p95_ms": None, "p99_ms": None, "count": 0}
        return {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                "p99_ms": float(np.percentile(lat, 99)), "mean_ms": float(lat.mean()), "count": int(lat.size)}

    def snapshot(self) -> dict:
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors,
                "flagged_share_last_100": self.flagged_share_last_100, "latency": self.latency_percentiles()}


def log_prediction(endpoint: str, model_version: str, prediction, confidence, latency_ms: float) -> None:
    """Append ONE JSON line. Deliberately no request body, no identifiers, no personal data, no keys."""
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    line = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "endpoint": endpoint, "model_version": model_version, "prediction": prediction,
            "confidence": confidence, "latency_ms": round(latency_ms, 3)}
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(line) + "\n")
