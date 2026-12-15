"""Train the Electronic Nose classifier on simulated 8-channel sensor sniffs.

Uses SimulatedSensorArray (sensor.py) and samples.json to sniff each smell
200 times under varying humidity and sensor noise, trains a Random Forest
classifier, evaluates accuracy on new simulated sniffs, and saves the model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from sensor import SENSOR_CHANNELS, SimulatedSensorArray

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "samples.json"
MODELS_DIR = BASE_DIR / "models"
NOSE_MODEL_PATH = MODELS_DIR / "nose_model.joblib"

SNIFFS_PER_SMELL = 200
TEST_SNIFFS_PER_SMELL = 60


def load_samples(samples_path: Path = SAMPLES_PATH) -> dict[str, list[dict[str, str]]]:
    """Load smell samples mapping smell name -> list of molecule dicts."""
    with samples_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_sniff_dataset(
    samples: dict[str, list[dict[str, str]]],
    sniffs_per_smell: int,
    sensor: SimulatedSensorArray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate simulated 8-channel sensor vectors and smell labels."""
    features: list[np.ndarray] = []
    labels: list[str] = []

    for smell_name, molecules in samples.items():
        for _ in range(sniffs_per_smell):
            # Vary ambient humidity (20% - 75% RH) and sensor noise per sniff
            humidity = float(rng.uniform(20.0, 75.0))
            noise_level = float(rng.uniform(0.03, 0.06))
            reading = sensor.sniff(
                molecules,
                humidity=humidity,
                noise_level=noise_level,
                rng=rng,
            )
            features.append(reading)
            labels.append(smell_name)

    return np.vstack(features), np.array(labels)


def train_electronic_nose(
    samples_path: Path = SAMPLES_PATH,
    model_path: Path = NOSE_MODEL_PATH,
    sniffs_per_smell: int = SNIFFS_PER_SMELL,
    test_sniffs_per_smell: int = TEST_SNIFFS_PER_SMELL,
    seed: int = 42,
) -> dict[str, object]:
    """Train and evaluate the Random Forest Electronic Nose model."""
    start_time = time.perf_counter()
    samples = load_samples(samples_path)
    sensor = SimulatedSensorArray(seed=seed)

    train_rng = np.random.default_rng(seed)
    test_rng = np.random.default_rng(seed + 1000)

    print(
        f"Sniffing {len(samples)} smells {sniffs_per_smell} times each "
        f"({len(samples) * sniffs_per_smell} training sniffs)..."
    )
    x_train, y_train = generate_sniff_dataset(samples, sniffs_per_smell, sensor, train_rng)

    print(
        f"Generating {len(samples) * test_sniffs_per_smell} new simulated sniffs "
        "for evaluation..."
    )
    x_test, y_test = generate_sniff_dataset(samples, test_sniffs_per_smell, sensor, test_rng)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)

    y_pred = clf.predict(x_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    elapsed = time.perf_counter() - start_time

    print(f"\nElectronic Nose Test Accuracy: {test_acc * 100:.2f}% ({elapsed:.2f}s)")
    print("\nClassification Report (on new simulated sniffs):")
    print(classification_report(y_test, y_pred, digits=4))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": clf,
        "classes": list(clf.classes_),
        "sensor_channels": SENSOR_CHANNELS,
        "test_accuracy": test_acc,
        "sniffs_per_smell": sniffs_per_smell,
    }
    joblib.dump(bundle, model_path)
    print(f"Saved Electronic Nose model to {model_path}")
    return bundle


if __name__ == "__main__":
    train_electronic_nose()
