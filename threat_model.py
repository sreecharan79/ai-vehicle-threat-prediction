"""Synthetic vehicle-network telemetry and a Random Forest threat classifier."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

FEATURES = [
    "messages_per_sec",
    "unique_id_count",
    "mean_interarrival_ms",
    "interarrival_jitter_ms",
    "bus_load_pct",
    "error_frame_rate_pct",
    "dominant_id_share_pct",
    "payload_change_rate_pct",
    "unique_payload_ratio_pct",
]

CLASSES = ("Normal", "Flooding", "Spoofing", "Replay")
LABEL_COLUMN = "threat_type"

_BOUNDS = {
    "Normal": {
        "messages_per_sec": (150, 1250),
        "unique_id_count": (8, 24),
        "mean_interarrival_ms": (3, 70),
        "interarrival_jitter_ms": (0.2, 12),
        "bus_load_pct": (5, 65),
        "error_frame_rate_pct": (0, 2.5),
        "dominant_id_share_pct": (5, 35),
        "payload_change_rate_pct": (8, 80),
        "unique_payload_ratio_pct": (25, 100),
    },
    "Flooding": {
        "messages_per_sec": (1900, 6000),
        "unique_id_count": (8, 30),
        "mean_interarrival_ms": (0.15, 2.5),
        "interarrival_jitter_ms": (0.01, 1.8),
        "bus_load_pct": (72, 99),
        "error_frame_rate_pct": (0.2, 8),
        "dominant_id_share_pct": (20, 85),
        "payload_change_rate_pct": (5, 85),
        "unique_payload_ratio_pct": (10, 100),
    },
    "Spoofing": {
        "messages_per_sec": (180, 1600),
        "unique_id_count": (5, 22),
        "mean_interarrival_ms": (2, 65),
        "interarrival_jitter_ms": (0.1, 13),
        "bus_load_pct": (8, 68),
        "error_frame_rate_pct": (0, 4),
        "dominant_id_share_pct": (35, 92),
        "payload_change_rate_pct": (0, 18),
        "unique_payload_ratio_pct": (3, 45),
    },
    "Replay": {
        "messages_per_sec": (150, 1300),
        "unique_id_count": (6, 22),
        "mean_interarrival_ms": (3, 75),
        "interarrival_jitter_ms": (0.02, 2),
        "bus_load_pct": (5, 65),
        "error_frame_rate_pct": (0, 2.5),
        "dominant_id_share_pct": (8, 60),
        "payload_change_rate_pct": (0, 5),
        "unique_payload_ratio_pct": (1, 15),
    },
}


def generate_synthetic_telemetry(
    samples_per_class: int = 500, random_state: int = 42
) -> pd.DataFrame:
    """Create reproducible, fictional telemetry examples for the demo model."""
    if samples_per_class < 1:
        raise ValueError("samples_per_class must be at least 1")

    rng = np.random.default_rng(random_state)
    records = []
    for threat_type in CLASSES:
        bounds = _BOUNDS[threat_type]
        for _ in range(samples_per_class):
            record: Dict[str, float] = {
                feature: float(rng.uniform(*bounds[feature]))
                for feature in FEATURES
            }
            record["unique_id_count"] = int(round(record["unique_id_count"]))
            record[LABEL_COLUMN] = threat_type
            records.append(record)

    return pd.DataFrame.from_records(records, columns=FEATURES + [LABEL_COLUMN])


def train_model(
    samples_per_class: int = 500, random_state: int = 42
) -> Tuple[RandomForestClassifier, float, pd.DataFrame]:
    """Train and evaluate a classifier using a held-out synthetic test split."""
    data = generate_synthetic_telemetry(samples_per_class, random_state)
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES],
        data[LABEL_COLUMN],
        test_size=0.25,
        random_state=random_state,
        stratify=data[LABEL_COLUMN],
    )
    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    return model, float(accuracy), data


def predict_threat(
    model: RandomForestClassifier, telemetry: Dict[str, float]
) -> Tuple[str, Dict[str, float]]:
    """Return the most likely class and its model probability distribution."""
    missing = [feature for feature in FEATURES if feature not in telemetry]
    if missing:
        raise ValueError("Missing telemetry features: " + ", ".join(missing))

    sample = pd.DataFrame([{feature: telemetry[feature] for feature in FEATURES}])
    probabilities = model.predict_proba(sample)[0]
    scores = {
        str(label): float(probability)
        for label, probability in zip(model.classes_, probabilities)
    }
    return max(scores, key=scores.get), scores
