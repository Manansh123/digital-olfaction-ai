"""End-to-end verification tests for Digital Olfaction & Molecular Odor Predictor."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import joblib
import numpy as np
from rdkit import Chem

from sensor import SENSOR_CHANNELS, SimulatedSensorArray
from smell_model import load_smell_model, predict_odor_profile

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "samples.json"
NOSE_MODEL_PATH = BASE_DIR / "models" / "nose_model.joblib"
SMELL_MODEL_PATH = BASE_DIR / "models" / "smell_model.joblib"

EXPECTED_SMELLS = {
    "coffee",
    "vanilla candle",
    "mint",
    "lemon",
    "banana",
    "wood smoke",
}


def test_samples_and_sensor() -> dict[str, list[dict[str, str]]]:
    """Verify samples.json structure, valid SMILES, and 8-channel sensor simulation."""
    assert SAMPLES_PATH.exists(), f"Missing {SAMPLES_PATH}"
    samples = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))
    assert set(samples.keys()) == EXPECTED_SMELLS, f"Unexpected smells: {set(samples.keys())}"

    sensor = SimulatedSensorArray(seed=123)
    for smell_name, molecules in samples.items():
        assert len(molecules) >= 1, f"No molecules for {smell_name}"
        for mol in molecules:
            assert "name" in mol and "smiles" in mol
            assert Chem.MolFromSmiles(mol["smiles"]) is not None, (
                f"Invalid SMILES for {mol['name']}: {mol['smiles']}"
            )

        sniff_a = sensor.sniff(molecules, humidity=30.0, noise_level=0.05)
        sniff_b = sensor.sniff(molecules, humidity=70.0, noise_level=0.05)
        assert sniff_a.shape == (len(SENSOR_CHANNELS),) == (8,)
        assert np.all(sniff_a >= 0.0)
        assert not np.allclose(sniff_a, sniff_b), "Sensor readings should vary across sniffs"

    print("[PASS] samples.json & 8-channel sensor simulation")
    return samples


def test_end_to_end_pipeline(samples: dict[str, list[dict[str, str]]]) -> None:
    """Verify Electronic Nose + OpenPOM Smell Model end-to-end on all 6 core smells."""
    assert NOSE_MODEL_PATH.exists(), f"Missing {NOSE_MODEL_PATH} (run train_nose.py)"
    assert SMELL_MODEL_PATH.exists(), f"Missing {SMELL_MODEL_PATH} (run smell_model.py)"

    nose_bundle = joblib.load(NOSE_MODEL_PATH)
    smell_bundle = load_smell_model(SMELL_MODEL_PATH)

    assert len(smell_bundle["odor_labels"]) == 138
    assert float(smell_bundle["val_roc_auc"]) >= 0.80
    assert float(nose_bundle["test_accuracy"]) >= 0.95

    sensor = SimulatedSensorArray(seed=99)
    nose_clf = nose_bundle["model"]
    nose_classes: list[str] = nose_bundle["classes"]

    expected_keywords = {
        "coffee": {"caramellic", "nutty", "roasted"},
        "mint": {"mint", "cooling", "herbal"},
        "vanilla candle": {"vanilla", "sweet"},
        "lemon": {"citrus"},
        "banana": {"fruity"},
        "wood smoke": {"smoky", "phenolic"},
    }

    for smell_name, molecules in samples.items():
        reading = sensor.sniff(molecules, humidity=45.0, noise_level=0.04)

        probs = nose_clf.predict_proba(reading.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        pred_smell = nose_classes[pred_idx]
        confidence = float(probs[pred_idx])
        assert pred_smell == smell_name, (
            f"Electronic Nose misclassified {smell_name} as {pred_smell} ({confidence:.2%})"
        )
        assert confidence >= 0.70, f"Low confidence for {smell_name}: {confidence:.2%}"

        odor_profile = predict_odor_profile(samples[pred_smell], model_bundle=smell_bundle, top_k=10)
        predicted_words = {word for word, _ in odor_profile}
        missing = expected_keywords[smell_name] - predicted_words
        assert not missing, (
            f"Expected odor words {missing} missing for {smell_name}; got {predicted_words}"
        )

        top_5_str = ", ".join(f"{w} ({p:.2f})" for w, p in odor_profile[:5])
        print(
            f"  [OK] {smell_name:14s} -> Nose: {pred_smell:14s} ({confidence * 100:5.1f}%) "
            f"| Top descriptors: {top_5_str}"
        )

    print("[PASS] End-to-end pipeline (Sensor -> Electronic Nose -> Smell Model)")


def test_unified_everyday_items(samples: dict[str, list[dict[str, str]]]) -> None:
    """Verify EVERYDAY_ITEMS (27 scents), core vs. unseen handling, and custom search fallback."""
    from app import EVERYDAY_ITEMS, resolve_molecule_input, run_unified_sniff

    assert len(EVERYDAY_ITEMS) >= 26, f"Expected 26+ items, got {len(EVERYDAY_ITEMS)}"
    core_items = [k for k, v in EVERYDAY_ITEMS.items() if v["is_core"]]
    unseen_items = [k for k, v in EVERYDAY_ITEMS.items() if not v["is_core"]]
    assert len(core_items) == 6
    assert len(unseen_items) >= 20

    # Validate every SMILES in EVERYDAY_ITEMS
    for item_name, info in EVERYDAY_ITEMS.items():
        mols = info["molecules"]
        assert isinstance(mols, list) and len(mols) >= 1, f"Missing molecules for {item_name}"
        for mol in mols:
            assert Chem.MolFromSmiles(mol["smiles"]) is not None, (
                f"Invalid SMILES in {item_name}: {mol}"
            )

    nose_bundle = joblib.load(NOSE_MODEL_PATH)
    smell_bundle = load_smell_model(SMELL_MODEL_PATH)

    # 1) Core item selected from dropdown (custom_query empty)
    core_res = run_unified_sniff(
        selected_item="Coffee",
        custom_query="",
        humidity=45.0,
        noise_level=0.04,
        samples=samples,
        nose_bundle=nose_bundle,
        smell_bundle=smell_bundle,
    )
    assert core_res["is_core"] is True
    assert core_res["predicted_smell"] == "coffee"
    assert len(core_res["readings"]) == 8
    assert len(core_res["odor_profile"]) == 10

    # 2) Unseen everyday items from dropdown
    unseen_checks = {
        "Garlic": {"garlic", "onion", "sulfurous"},
        "Cinnamon": {"cinnamon", "spicy"},
        "Fresh Cut Grass": {"green", "grassy", "leafy", "herbal"},
        "Pine Forest": {"pine", "woody", "terpenic", "herbal"},
    }
    for item_name, expected_words in unseen_checks.items():
        res = run_unified_sniff(
            selected_item=item_name,
            custom_query="",
            humidity=45.0,
            noise_level=0.04,
            samples=samples,
            nose_bundle=nose_bundle,
            smell_bundle=smell_bundle,
        )
        assert res["is_core"] is False
        assert res["display_name"] == item_name
        assert res["predicted_smell"] in EXPECTED_SMELLS
        assert len(res["readings"]) == 8
        assert len(res["odor_profile"]) == 10
        assert len(res["molecule_details"]) >= 1
        words = {w for w, _ in res["odor_profile"]}
        assert expected_words & words, f"Expected one of {expected_words} for {item_name}, got {words}"

    # 3) Optional custom search overrides dropdown (direct SMILES)
    custom_smiles_res = run_unified_sniff(
        selected_item="Coffee",
        custom_query="O=Cc1ccccc1",
        humidity=45.0,
        noise_level=0.03,
        samples=samples,
        nose_bundle=nose_bundle,
        smell_bundle=smell_bundle,
    )
    assert custom_smiles_res["is_core"] is False
    assert custom_smiles_res["source"] == "Direct SMILES input"
    assert custom_smiles_res["molecule_details"][0]["Formula"] == "C7H6O"
    assert "almond" in {w for w, _ in custom_smiles_res["odor_profile"]}

    # 4) Custom PubChem lookup fallback (mocked for deterministic offline testing)
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.ok = True
    mock_resp.json.return_value = {
        "PropertyTable": {
            "Properties": [
                {
                    "CID": 637511,
                    "MolecularFormula": "C9H8O",
                    "MolecularWeight": "132.16",
                    "ConnectivitySMILES": "C1=CC=C(C=C1)C=CC=O",
                }
            ]
        }
    }
    with patch("app.requests.get", return_value=mock_resp):
        pubchem_res = run_unified_sniff(
            selected_item="Coffee",
            custom_query="cinnamaldehyde",
            humidity=45.0,
            noise_level=0.03,
            samples=samples,
            nose_bundle=nose_bundle,
            smell_bundle=smell_bundle,
        )
        assert pubchem_res["is_core"] is False
        assert pubchem_res["source"] == "PubChem PUG REST API"
        assert pubchem_res["molecule_details"][0]["Formula"] == "C9H8O"
        assert "cinnamon" in {w for w, _ in pubchem_res["odor_profile"]}

    try:
        resolve_molecule_input("   ")
        raise AssertionError("Empty query should raise ValueError")
    except ValueError:
        pass

    print(
        f"[PASS] Unified EVERYDAY_ITEMS ({len(EVERYDAY_ITEMS)} items), "
        "core vs. unseen handling, and custom search fallback"
    )


def test_blind_sniff_logic(samples: dict[str, list[dict[str, str]]]) -> None:
    """Verify Blind / Mystery Sniff Challenge helper across multiple random seeds."""
    from app import run_blind_sniff

    nose_bundle = joblib.load(NOSE_MODEL_PATH)
    rng = np.random.default_rng(7)
    seen_smells: set[str] = set()

    for _ in range(12):
        blind = run_blind_sniff(samples, nose_bundle, rng=rng)
        assert blind["true_smell"] in EXPECTED_SMELLS
        assert blind["predicted_smell"] in EXPECTED_SMELLS
        assert 55.0 <= float(blind["humidity"]) <= 85.0
        assert 0.07 <= float(blind["noise_level"]) <= 0.14
        assert len(blind["readings"]) == 8
        assert 0.0 <= float(blind["confidence"]) <= 1.0
        assert set(blind["nose_probabilities"].keys()) == EXPECTED_SMELLS
        assert blind["revealed"] is False
        seen_smells.add(str(blind["true_smell"]))

    assert len(seen_smells) >= 3, "Blind sniff should sample across multiple smells"
    print("[PASS] Blind / Mystery Sniff Challenge logic")


def main() -> None:
    samples = test_samples_and_sensor()
    test_end_to_end_pipeline(samples)
    test_unified_everyday_items(samples)
    test_blind_sniff_logic(samples)
    print("\nALL END-TO-END VERIFICATION TESTS PASSED!")


if __name__ == "__main__":
    main()
