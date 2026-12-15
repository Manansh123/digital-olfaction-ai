"""Molecular Smell Model trained on the OpenPOM dataset (4,983 molecules, 138 odors).

Downloads curated_GS_LF_merged_4983.csv from the official OpenPOM GitHub
repository if not already cached locally, featurizes SMILES into Morgan
fingerprints + MACCS keys + RDKit physicochemical descriptors, trains a
multi-label ensemble (LogisticRegression + MLPClassifier) on CPU, logs
validation ROC-AUC on unseen molecules, and saves the trained model.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union

import joblib
import numpy as np
import pandas as pd
import requests
from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATASET_URL = (
    "https://raw.githubusercontent.com/ARY2260/openpom/main/"
    "openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
)
DATASET_PATH = BASE_DIR / "curated_GS_LF_merged_4983.csv"
MODELS_DIR = BASE_DIR / "models"
SMELL_MODEL_PATH = MODELS_DIR / "smell_model.joblib"

MORGAN_RADIUS = 2
MORGAN_FP_SIZE = 2048

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS, fpSize=MORGAN_FP_SIZE
)


def download_dataset(dataset_path: Path = DATASET_PATH) -> Path:
    """Download the OpenPOM dataset if it does not already exist locally."""
    if dataset_path.exists() and dataset_path.stat().st_size > 0:
        print(f"Using cached OpenPOM dataset: {dataset_path}")
        return dataset_path

    print(f"Downloading OpenPOM dataset from {DATASET_URL} ...")
    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()
    dataset_path.write_bytes(response.content)
    print(f"Saved dataset ({len(response.content) / 1024:.1f} KB) to {dataset_path}")
    return dataset_path


def _featurize_single_mol(smiles: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute fingerprint vector and continuous descriptors for one SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    morgan_counts = _MORGAN_GEN.GetCountFingerprintAsNumPy(mol).astype(np.float32)
    morgan_log = np.log1p(morgan_counts)
    maccs = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    fp_vec = np.concatenate([morgan_log, maccs])

    desc_vec = np.array(
        [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
            Descriptors.NumAromaticRings(mol),
            Descriptors.FractionCSP3(mol),
            Descriptors.MolMR(mol),
            float(mol.GetNumHeavyAtoms()),
        ],
        dtype=np.float32,
    )
    return fp_vec, desc_vec


def featurize_smiles(
    smiles_list: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Featurize a sequence of SMILES into (fingerprints, descriptors, valid_indices)."""
    fps: list[np.ndarray] = []
    descs: list[np.ndarray] = []
    valid_indices: list[int] = []

    for idx, smi in enumerate(smiles_list):
        parsed = _featurize_single_mol(smi)
        if parsed is None:
            continue
        fp_vec, desc_vec = parsed
        fps.append(fp_vec)
        descs.append(desc_vec)
        valid_indices.append(idx)

    if not valid_indices:
        raise ValueError("No valid SMILES could be parsed by RDKit.")

    return np.vstack(fps), np.vstack(descs), valid_indices


def _compute_macro_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, int]:
    """Compute macro ROC-AUC across all odor descriptors with both classes present."""
    aucs: list[float] = []
    for col in range(y_true.shape[1]):
        if len(np.unique(y_true[:, col])) > 1:
            aucs.append(float(roc_auc_score(y_true[:, col], y_prob[:, col])))
    return float(np.mean(aucs)), len(aucs)


def train_smell_model(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = SMELL_MODEL_PATH,
    seed: int = 42,
) -> dict[str, object]:
    """Train the multi-label OpenPOM smell model and save it to disk."""
    start_time = time.perf_counter()
    csv_path = download_dataset(dataset_path)
    df = pd.read_csv(csv_path)

    smiles_col = "nonStereoSMILES" if "nonStereoSMILES" in df.columns else df.columns[0]
    odor_labels = [c for c in df.columns if c not in (smiles_col, "descriptors")]

    print(f"Loaded {len(df)} molecules across {len(odor_labels)} odor descriptors.")
    print("Featurizing molecules (Morgan FP + MACCS + RDKit descriptors)...")
    x_fp, x_desc, valid_idx = featurize_smiles(df[smiles_col].astype(str).tolist())
    y_all = df.iloc[valid_idx][odor_labels].values.astype(np.int32)

    indices = np.arange(len(valid_idx))
    idx_train, idx_val = train_test_split(indices, test_size=0.2, random_state=seed)

    desc_scaler = StandardScaler()
    x_train_desc = desc_scaler.fit_transform(x_desc[idx_train])
    x_val_desc = desc_scaler.transform(x_desc[idx_val])

    x_train = np.hstack([x_fp[idx_train], x_train_desc])
    x_val = np.hstack([x_fp[idx_val], x_val_desc])
    y_train, y_val = y_all[idx_train], y_all[idx_val]

    print("Training multi-label LogisticRegression (138 odor descriptors)...")
    lr_model = OneVsRestClassifier(
        LogisticRegression(C=0.2, solver="liblinear", max_iter=300, random_state=seed),
        n_jobs=-1,
    )
    lr_model.fit(x_train, y_train)
    p_lr = lr_model.predict_proba(x_val)
    lr_auc, n_eval = _compute_macro_roc_auc(y_val, p_lr)
    print(f"  LogisticRegression validation ROC-AUC: {lr_auc:.4f} ({n_eval} descriptors)")

    print("Training multi-label MLPClassifier (shared latent odor layer)...")
    mlp_model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        alpha=2.0,
        early_stopping=True,
        n_iter_no_change=8,
        max_iter=60,
        random_state=seed,
    )
    mlp_model.fit(x_train, y_train)
    p_mlp = mlp_model.predict_proba(x_val)
    mlp_auc, _ = _compute_macro_roc_auc(y_val, p_mlp)
    print(f"  MLPClassifier validation ROC-AUC:      {mlp_auc:.4f}")

    p_blend = 0.5 * p_lr + 0.5 * p_mlp
    val_roc_auc, _ = _compute_macro_roc_auc(y_val, p_blend)
    elapsed = time.perf_counter() - start_time

    print(
        f"\nValidation ROC-AUC on unseen molecules (Ensemble): "
        f"{val_roc_auc:.4f} (trained in {elapsed:.1f}s)"
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "lr_model": lr_model,
        "mlp_model": mlp_model,
        "desc_scaler": desc_scaler,
        "odor_labels": odor_labels,
        "val_roc_auc": val_roc_auc,
        "lr_val_roc_auc": lr_auc,
        "mlp_val_roc_auc": mlp_auc,
    }
    joblib.dump(bundle, model_path)
    print(f"Saved Smell Model and {len(odor_labels)} odor labels to {model_path}")
    return bundle


def load_smell_model(model_path: Path = SMELL_MODEL_PATH) -> dict[str, object]:
    """Load the saved OpenPOM smell model bundle from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Smell model not found at {model_path}. Run 'python smell_model.py' first."
        )
    return joblib.load(model_path)


MoleculeInput = Union[str, Mapping[str, object]]


def predict_odor_profile(
    molecules: Iterable[MoleculeInput],
    model_bundle: dict[str, object] | None = None,
    top_k: int = 10,
) -> list[tuple[str, float]]:
    """Predict top odor descriptors and probabilities for a list of molecules.

    Aggregates per-molecule descriptor probabilities by combining mean and max
    presence across the sample's key aroma compounds so potent trace odorants
    (such as furfuryl mercaptan in coffee) are not diluted by low-odor carriers.
    """
    bundle = model_bundle if model_bundle is not None else load_smell_model()

    smiles_list: list[str] = []
    for item in molecules:
        if isinstance(item, str):
            smiles_list.append(item)
        elif isinstance(item, Mapping) and "smiles" in item:
            smiles_list.append(str(item["smiles"]))
        else:
            raise TypeError(f"Expected SMILES string or dict with 'smiles', got {item!r}")

    x_fp, x_desc, _ = featurize_smiles(smiles_list)
    desc_scaler: StandardScaler = bundle["desc_scaler"]  # type: ignore[assignment]
    lr_model: OneVsRestClassifier = bundle["lr_model"]  # type: ignore[assignment]
    mlp_model: MLPClassifier = bundle["mlp_model"]  # type: ignore[assignment]
    odor_labels: list[str] = bundle["odor_labels"]  # type: ignore[assignment]

    x_in = np.hstack([x_fp, desc_scaler.transform(x_desc)])
    probs = 0.5 * lr_model.predict_proba(x_in) + 0.5 * mlp_model.predict_proba(x_in)

    # Blend mean and peak molecular expression across the aroma mixture
    if probs.shape[0] == 1:
        agg_probs = probs[0]
    else:
        agg_probs = 0.55 * np.mean(probs, axis=0) + 0.45 * np.max(probs, axis=0)

    top_indices = np.argsort(agg_probs)[::-1][:top_k]
    return [(odor_labels[i], float(agg_probs[i])) for i in top_indices]


if __name__ == "__main__":
    train_smell_model()
