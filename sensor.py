"""Simulated 8-channel electronic nose gas sensor array.

Each channel responds to distinct physicochemical properties computed from
molecular SMILES via RDKit (molecular weight, lipophilicity/LogP, oxygen,
sulfur, nitrogen, polarity/TPSA, aromaticity, and aliphatic volatility),
modulated by ambient humidity drift and random Gaussian sensor noise.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence, Union

import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

SENSOR_CHANNELS: list[str] = [
    "CH1_Mass_Size",
    "CH2_Lipophilicity",
    "CH3_Oxygen_Oxide",
    "CH4_Sulfur_Thiol",
    "CH5_Polarity_TPSA",
    "CH6_Aromatic_Pi",
    "CH7_Nitrogen_Amine",
    "CH8_Aliphatic_Ester",
]

SENSOR_DESCRIPTIONS: dict[str, str] = {
    "CH1_Mass_Size": "Molecular weight & molar refractivity (bulk vapor mass)",
    "CH2_Lipophilicity": "Oil-loving character (MolLogP hydrophobic affinity)",
    "CH3_Oxygen_Oxide": "Oxygen content & H-bond acceptors (carbonyl/ether/ester)",
    "CH4_Sulfur_Thiol": "Sulfur sensitivity (thiols/mercaptans on doped SnO2)",
    "CH5_Polarity_TPSA": "Topological polar surface area & H-bond donors",
    "CH6_Aromatic_Pi": "Aromatic ring density (pi-electron interaction)",
    "CH7_Nitrogen_Amine": "Nitrogen & heteroaromatic sensitivity (pyrazines/alkaloids)",
    "CH8_Aliphatic_Ester": "Aliphatic chain saturation & flexibility (esters/terpenes)",
}


def extract_molecule_properties(smiles: str) -> dict[str, float]:
    """Extract physicochemical descriptors for a single molecule SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    atoms = mol.GetAtoms()
    heavy_atoms = max(float(mol.GetNumHeavyAtoms()), 1.0)
    o_count = sum(1 for a in atoms if a.GetAtomicNum() == 8)
    s_count = sum(1 for a in atoms if a.GetAtomicNum() == 16)
    n_count = sum(1 for a in atoms if a.GetAtomicNum() == 7)
    aromatic_atoms = sum(1 for a in atoms if a.GetIsAromatic())

    return {
        "mol_wt": float(Descriptors.MolWt(mol)),
        "logp": float(Descriptors.MolLogP(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "aromatic_rings": float(Lipinski.NumAromaticRings(mol)),
        "aromatic_ratio": aromatic_atoms / heavy_atoms,
        "h_donors": float(Lipinski.NumHDonors(mol)),
        "h_acceptors": float(Lipinski.NumHAcceptors(mol)),
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "rotatable_bonds": float(Lipinski.NumRotatableBonds(mol)),
        "oxygen_count": float(o_count),
        "oxygen_ratio": o_count / heavy_atoms,
        "sulfur_count": float(s_count),
        "sulfur_ratio": s_count / heavy_atoms,
        "nitrogen_count": float(n_count),
        "nitrogen_ratio": n_count / heavy_atoms,
    }


def _molecule_to_clean_response(props: dict[str, float]) -> np.ndarray:
    """Map a molecule's physicochemical properties to clean 8-channel responses."""
    # Scale each channel to roughly a [0, 100] physical sensor response range
    ch1_mass = (props["mol_wt"] / 200.0) * 65.0
    ch2_lipophilicity = max(0.0, (props["logp"] + 0.5) / 4.5) * 80.0
    ch3_oxygen = (
        props["oxygen_ratio"] * 180.0
        + props["h_acceptors"] * 8.0
    )
    ch4_sulfur = (
        props["sulfur_count"] * 55.0
        + props["sulfur_ratio"] * 220.0
    )
    ch5_polarity = (
        (props["tpsa"] / 70.0) * 55.0
        + props["h_donors"] * 18.0
    )
    ch6_aromatic = (
        props["aromatic_rings"] * 32.0
        + props["aromatic_ratio"] * 45.0
    )
    ch7_nitrogen = (
        props["nitrogen_count"] * 24.0
        + props["nitrogen_ratio"] * 120.0
    )
    ch8_aliphatic = (
        props["fraction_csp3"] * 55.0
        + props["rotatable_bonds"] * 7.5
        + (1.0 - min(props["aromatic_ratio"], 1.0)) * 15.0
    )

    return np.array(
        [
            ch1_mass,
            ch2_lipophilicity,
            ch3_oxygen,
            ch4_sulfur,
            ch5_polarity,
            ch6_aromatic,
            ch7_nitrogen,
            ch8_aliphatic,
        ],
        dtype=np.float64,
    )


MoleculeInput = Union[str, Mapping[str, object]]


class SimulatedSensorArray:
    """Simulates an 8-channel gas sensor array with humidity drift and noise."""

    # Per-channel sensitivity to ambient humidity deviation from 45% RH baseline
    HUMIDITY_COUPLING = np.array(
        [0.08, -0.06, 0.16, 0.05, 0.24, -0.04, 0.10, -0.05],
        dtype=np.float64,
    )

    def __init__(
        self,
        baseline_humidity: float = 45.0,
        default_noise_level: float = 0.05,
        seed: int | None = None,
    ) -> None:
        self.baseline_humidity = float(baseline_humidity)
        self.default_noise_level = float(default_noise_level)
        self._rng = np.random.default_rng(seed)

    @staticmethod
    def _extract_smiles_list(molecules: Iterable[MoleculeInput]) -> list[str]:
        smiles_list: list[str] = []
        for item in molecules:
            if isinstance(item, str):
                smiles_list.append(item)
            elif isinstance(item, Mapping) and "smiles" in item:
                smiles_list.append(str(item["smiles"]))
            else:
                raise TypeError(f"Expected SMILES string or dict with 'smiles', got {item!r}")
        if not smiles_list:
            raise ValueError("Molecule list cannot be empty.")
        return smiles_list

    def clean_response(self, molecules: Sequence[MoleculeInput]) -> np.ndarray:
        """Compute the noise-free, baseline-humidity 8-channel response vector."""
        smiles_list = self._extract_smiles_list(molecules)
        responses = [
            _molecule_to_clean_response(extract_molecule_properties(smi))
            for smi in smiles_list
        ]
        return np.mean(responses, axis=0)

    def sniff(
        self,
        molecules: Sequence[MoleculeInput],
        humidity: float | None = None,
        humidity_variation: float = 8.0,
        noise_level: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        """Simulate a single sniff and return an 8-element numpy reading array."""
        generator = rng if rng is not None else self._rng
        noise = self.default_noise_level if noise_level is None else float(noise_level)

        if humidity is None:
            actual_humidity = self.baseline_humidity + generator.normal(0.0, humidity_variation)
        else:
            actual_humidity = float(humidity)
        actual_humidity = float(np.clip(actual_humidity, 10.0, 95.0))

        base = self.clean_response(molecules)

        # Ambient humidity introduces both baseline offset and mild gain drift
        humidity_delta = (actual_humidity - self.baseline_humidity) / 10.0
        humidity_drift = self.HUMIDITY_COUPLING * humidity_delta * 2.5
        humidity_gain = 1.0 + 0.015 * humidity_delta * np.sign(self.HUMIDITY_COUPLING)

        reading = base * humidity_gain + humidity_drift

        # Realistic additive + multiplicative Gaussian sensor noise
        if noise > 0.0:
            multiplicative_noise = generator.normal(1.0, noise, size=8)
            additive_noise = generator.normal(0.0, noise * 22.0, size=8)
            reading = reading * multiplicative_noise + additive_noise

        return np.clip(np.round(reading, 3), 0.0, None)

    def sniff_labeled(
        self,
        molecules: Sequence[MoleculeInput],
        humidity: float | None = None,
        humidity_variation: float = 8.0,
        noise_level: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> dict[str, float]:
        """Simulate a single sniff and return a dict keyed by channel name."""
        vec = self.sniff(
            molecules,
            humidity=humidity,
            humidity_variation=humidity_variation,
            noise_level=noise_level,
            rng=rng,
        )
        return {name: float(val) for name, val in zip(SENSOR_CHANNELS, vec)}
