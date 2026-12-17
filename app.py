"""Interactive Streamlit dashboard for Digital Olfaction & Molecular Odor Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import altair as alt
import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.rdBase import BlockLogs

from sensor import SENSOR_CHANNELS, SENSOR_DESCRIPTIONS, SimulatedSensorArray
from smell_model import load_smell_model, predict_odor_profile

BASE_DIR = Path(__file__).resolve().parent
SAMPLES_PATH = BASE_DIR / "samples.json"
NOSE_MODEL_PATH = BASE_DIR / "models" / "nose_model.joblib"
SMELL_MODEL_PATH = BASE_DIR / "models" / "smell_model.joblib"

PUBCHEM_URL_TEMPLATE = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
    "{query}/property/CanonicalSMILES,MolecularFormula,MolecularWeight/JSON"
)

_CORE_DISPLAY_NAMES: dict[str, str] = {
    "coffee": "Coffee",
    "vanilla candle": "Vanilla Candle",
    "mint": "Mint",
    "lemon": "Lemon",
    "banana": "Banana",
    "wood smoke": "Wood Smoke",
}

_EXTRA_EVERYDAY_ITEMS: dict[str, dict[str, str]] = {
    # Spices & Kitchen (7)
    "Garlic": {"category": "Spices & Kitchen", "mol_name": "Allicin", "smiles": "C=CCS(=O)SCC=C"},
    "Onion": {"category": "Spices & Kitchen", "mol_name": "Propanethial S-oxide", "smiles": "CCC=S=O"},
    "Cinnamon": {"category": "Spices & Kitchen", "mol_name": "Cinnamaldehyde", "smiles": "C1=CC=C(C=C1)C=CC=O"},
    "Clove": {"category": "Spices & Kitchen", "mol_name": "Eugenol", "smiles": "C=CCc1ccc(O)c(OC)c1"},
    "Ginger": {"category": "Spices & Kitchen", "mol_name": "6-Gingerol", "smiles": "CCCCC[C@@H](O)CC(=O)CCc1ccc(O)c(OC)c1"},
    "Black Pepper": {"category": "Spices & Kitchen", "mol_name": "Piperine", "smiles": "O=C(CCCC=CC1=CC2=C(C=C1)OCO2)N1CCCCC1"},
    "Vinegar": {"category": "Spices & Kitchen", "mol_name": "Acetic acid", "smiles": "CC(=O)O"},
    # Fruits & Sweets (8)
    "Orange": {"category": "Fruits & Sweets", "mol_name": "D-Limonene", "smiles": "CC1=CCC(CC1)C(=C)C"},
    "Pineapple": {"category": "Fruits & Sweets", "mol_name": "Ethyl butyrate", "smiles": "CCCC(=O)OCC"},
    "Green Apple": {"category": "Fruits & Sweets", "mol_name": "Ethyl 2-methylbutyrate", "smiles": "CCC(C)C(=O)OCC"},
    "Strawberry": {"category": "Fruits & Sweets", "mol_name": "Furaneol", "smiles": "CC1=C(O)C(=O)CO1"},
    "Peach / Apricot": {"category": "Fruits & Sweets", "mol_name": "Gamma-nonalactone", "smiles": "CCCCCC1CCC(=O)O1"},
    "Coconut": {"category": "Fruits & Sweets", "mol_name": "Delta-decalactone", "smiles": "CCCCCC1CCCC(=O)O1"},
    "Almond": {"category": "Fruits & Sweets", "mol_name": "Benzaldehyde", "smiles": "O=Cc1ccccc1"},
    "Dark Chocolate": {"category": "Fruits & Sweets", "mol_name": "Isovaleraldehyde", "smiles": "CC(C)CC=O"},
    # Flowers & Nature (6)
    "Rose": {"category": "Flowers & Nature", "mol_name": "Citronellol", "smiles": "CC(CCO)CCC=C(C)C"},
    "Jasmine": {"category": "Flowers & Nature", "mol_name": "Methyl jasmonate", "smiles": "CCCCCC1=CCC(=O)C1CC(=O)OC"},
    "Lavender": {"category": "Flowers & Nature", "mol_name": "Linalool", "smiles": "CC(=CCCC(C)(C=C)O)C"},
    "Eucalyptus": {"category": "Flowers & Nature", "mol_name": "Eucalyptol", "smiles": "CC1(C)C2CCC(C)(CC2)O1"},
    "Pine Forest": {"category": "Flowers & Nature", "mol_name": "Alpha-pinene", "smiles": "CC1=CCC2CC1C2(C)C"},
    "Fresh Cut Grass": {"category": "Flowers & Nature", "mol_name": "cis-3-Hexen-1-ol", "smiles": r"CC/C=C\CCO"},
}


def build_everyday_items(samples_path: Path = SAMPLES_PATH) -> dict[str, dict[str, object]]:
    """Build the unified dictionary of core Electronic Nose smells + 21 everyday scents."""
    with samples_path.open("r", encoding="utf-8") as f:
        core_samples: dict[str, list[dict[str, str]]] = json.load(f)

    items: dict[str, dict[str, object]] = {}
    for core_key, molecules in core_samples.items():
        display_name = _CORE_DISPLAY_NAMES.get(core_key, core_key.title())
        items[display_name] = {
            "core_key": core_key,
            "category": "Core Electronic Nose",
            "is_core": True,
            "molecules": molecules,
        }

    for label, meta in _EXTRA_EVERYDAY_ITEMS.items():
        items[label] = {
            "core_key": None,
            "category": meta["category"],
            "is_core": False,
            "molecules": [{"name": meta["mol_name"], "smiles": meta["smiles"]}],
        }
    return items


EVERYDAY_ITEMS: dict[str, dict[str, object]] = build_everyday_items()

st.set_page_config(
    page_title="AI That Can Smell",
    page_icon="👃",
    layout="wide",
)

st.markdown("""
    <style>
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)


@st.cache_data
def load_samples() -> dict[str, list[dict[str, str]]]:
    """Load the 6 core Electronic Nose reference samples from samples.json."""
    with SAMPLES_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_models() -> tuple[dict[str, object], dict[str, object]]:
    """Load the pre-trained Electronic Nose and OpenPOM Smell Model bundles."""
    nose_bundle = joblib.load(NOSE_MODEL_PATH)
    smell_bundle = load_smell_model(SMELL_MODEL_PATH)
    return nose_bundle, smell_bundle


def _classify_sensor_readings(
    readings: np.ndarray,
    nose_bundle: dict[str, object],
) -> tuple[str, float, dict[str, float]]:
    """Predict the smell class and confidence from an 8-channel sensor reading."""
    nose_clf = nose_bundle["model"]
    nose_classes: list[str] = nose_bundle["classes"]  # type: ignore[assignment]
    probs = nose_clf.predict_proba(readings.reshape(1, -1))[0]  # type: ignore[attr-defined]
    best_idx = int(np.argmax(probs))
    predicted_smell = nose_classes[best_idx]
    confidence = float(probs[best_idx])
    prob_map = dict(zip(nose_classes, [float(p) for p in probs]))
    return predicted_smell, confidence, prob_map


def _molecule_details_table(molecules: list[dict[str, str]]) -> list[dict[str, object]]:
    """Compute molecular formula and molecular weight for each molecule entry."""
    rows: list[dict[str, object]] = []
    for item in molecules:
        mol = Chem.MolFromSmiles(item["smiles"])
        if mol is None:
            raise ValueError(f"Invalid SMILES for {item['name']}: {item['smiles']!r}")
        rows.append(
            {
                "Molecule": item["name"],
                "SMILES": Chem.MolToSmiles(mol),
                "Formula": rdMolDescriptors.CalcMolFormula(mol),
                "MW (g/mol)": round(float(Descriptors.MolWt(mol)), 2),
            }
        )
    return rows


def resolve_molecule_input(query: str, timeout: float = 10.0) -> dict[str, object]:
    """Resolve a raw SMILES string or chemical name (via PubChem) into validated metadata."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Please enter a chemical name or SMILES string.")

    with BlockLogs():
        mol = Chem.MolFromSmiles(cleaned)
    if mol is not None:
        canonical = Chem.MolToSmiles(mol)
        return {
            "name": cleaned,
            "smiles": canonical,
            "formula": rdMolDescriptors.CalcMolFormula(mol),
            "molecular_weight": round(float(Descriptors.MolWt(mol)), 2),
            "source": "Direct SMILES input",
        }

    url = PUBCHEM_URL_TEMPLATE.format(query=quote(cleaned, safe=""))
    try:
        response = requests.get(url, timeout=timeout)
    except requests.Timeout as exc:
        raise ValueError(
            f"PubChem lookup timed out after {timeout:.0f}s. Try pasting a SMILES string directly."
        ) from exc
    except requests.RequestException as exc:
        raise ValueError(f"Network error contacting PubChem: {exc}") from exc

    if response.status_code == 404:
        raise ValueError(
            f"Compound '{cleaned}' was not found on PubChem and is not a valid SMILES string."
        )
    if not response.ok:
        raise ValueError(
            f"PubChem returned HTTP {response.status_code} while looking up '{cleaned}'."
        )

    try:
        payload = response.json()
        props = payload["PropertyTable"]["Properties"][0]
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected response format from PubChem for '{cleaned}'.") from exc

    smiles = (
        props.get("CanonicalSMILES")
        or props.get("ConnectivitySMILES")
        or props.get("IsomericSMILES")
        or props.get("SMILES")
    )
    if not smiles:
        raise ValueError(f"PubChem did not return a SMILES string for '{cleaned}'.")

    parsed_mol = Chem.MolFromSmiles(str(smiles))
    if parsed_mol is None:
        raise ValueError(f"PubChem returned an invalid SMILES string: {smiles!r}")

    formula = str(props.get("MolecularFormula") or rdMolDescriptors.CalcMolFormula(parsed_mol))
    raw_mw = props.get("MolecularWeight")
    mol_weight = (
        round(float(raw_mw), 2)
        if raw_mw is not None
        else round(float(Descriptors.MolWt(parsed_mol)), 2)
    )

    return {
        "name": cleaned,
        "smiles": Chem.MolToSmiles(parsed_mol),
        "formula": formula,
        "molecular_weight": mol_weight,
        "source": "PubChem PUG REST API",
    }


def run_sniff_pipeline(
    selected_smell: str,
    humidity: float,
    noise_level: float,
    samples: dict[str, list[dict[str, str]]],
    nose_bundle: dict[str, object],
    smell_bundle: dict[str, object],
) -> dict[str, object]:
    """Execute the 3-stage digital olfaction pipeline on a core sample from samples.json."""
    sensor = SimulatedSensorArray()
    raw_molecules = samples[selected_smell]
    readings = sensor.sniff(raw_molecules, humidity=humidity, noise_level=noise_level)
    predicted_smell, confidence, prob_map = _classify_sensor_readings(readings, nose_bundle)

    identified_molecules = samples[predicted_smell]
    odor_profile = predict_odor_profile(
        identified_molecules,
        model_bundle=smell_bundle,
        top_k=10,
    )

    return {
        "display_name": _CORE_DISPLAY_NAMES.get(selected_smell, selected_smell.title()),
        "selected_smell": selected_smell,
        "is_core": True,
        "source": "Built-in Core Electronic Nose Sample",
        "humidity": humidity,
        "noise_level": noise_level,
        "readings": readings,
        "predicted_smell": predicted_smell,
        "confidence": confidence,
        "nose_probabilities": prob_map,
        "identified_molecules": identified_molecules,
        "molecule_details": _molecule_details_table(identified_molecules),
        "odor_profile": odor_profile,
    }


def run_unified_sniff(
    selected_item: str,
    custom_query: str,
    humidity: float,
    noise_level: float,
    samples: dict[str, list[dict[str, str]]],
    nose_bundle: dict[str, object],
    smell_bundle: dict[str, object],
    timeout: float = 10.0,
) -> dict[str, object]:
    """Run the unified scent exploration pipeline for any dropdown item or custom query."""
    cleaned_query = custom_query.strip()
    if cleaned_query:
        resolved = resolve_molecule_input(cleaned_query, timeout=timeout)
        molecules = [{"name": str(resolved["name"]), "smiles": str(resolved["smiles"])}]
        readings = SimulatedSensorArray().sniff(
            molecules, humidity=humidity, noise_level=noise_level
        )
        predicted_smell, confidence, prob_map = _classify_sensor_readings(readings, nose_bundle)
        odor_profile = predict_odor_profile(molecules, model_bundle=smell_bundle, top_k=10)
        return {
            "display_name": str(resolved["name"]),
            "selected_smell": None,
            "is_core": False,
            "source": str(resolved["source"]),
            "humidity": humidity,
            "noise_level": noise_level,
            "readings": readings,
            "predicted_smell": predicted_smell,
            "confidence": confidence,
            "nose_probabilities": prob_map,
            "identified_molecules": molecules,
            "molecule_details": [
                {
                    "Molecule": str(resolved["name"]),
                    "SMILES": str(resolved["smiles"]),
                    "Formula": str(resolved["formula"]),
                    "MW (g/mol)": float(resolved["molecular_weight"]),
                }
            ],
            "odor_profile": odor_profile,
        }

    item_info = EVERYDAY_ITEMS[selected_item]
    if bool(item_info["is_core"]):
        core_key = str(item_info["core_key"])
        return run_sniff_pipeline(
            selected_smell=core_key,
            humidity=humidity,
            noise_level=noise_level,
            samples=samples,
            nose_bundle=nose_bundle,
            smell_bundle=smell_bundle,
        )

    molecules = item_info["molecules"]  # type: ignore[assignment]
    readings = SimulatedSensorArray().sniff(molecules, humidity=humidity, noise_level=noise_level)
    predicted_smell, confidence, prob_map = _classify_sensor_readings(readings, nose_bundle)
    odor_profile = predict_odor_profile(molecules, model_bundle=smell_bundle, top_k=10)
    return {
        "display_name": selected_item,
        "selected_smell": None,
        "is_core": False,
        "source": f"Built-in Everyday Item ({item_info['category']})",
        "humidity": humidity,
        "noise_level": noise_level,
        "readings": readings,
        "predicted_smell": predicted_smell,
        "confidence": confidence,
        "nose_probabilities": prob_map,
        "identified_molecules": molecules,
        "molecule_details": _molecule_details_table(molecules),
        "odor_profile": odor_profile,
    }


def run_blind_sniff(
    samples: dict[str, list[dict[str, str]]],
    nose_bundle: dict[str, object],
    rng: np.random.Generator | None = None,
) -> dict[str, object]:
    """Simulate a blind sniff under challenging humidity (55-85%) and noise (0.07-0.14)."""
    generator = rng if rng is not None else np.random.default_rng()
    smell_names = list(samples.keys())
    true_smell = str(generator.choice(smell_names))
    humidity = float(np.round(generator.uniform(55.0, 85.0), 1))
    noise_level = float(np.round(generator.uniform(0.07, 0.14), 3))

    sensor = SimulatedSensorArray()
    readings = sensor.sniff(
        samples[true_smell],
        humidity=humidity,
        noise_level=noise_level,
        rng=generator,
    )
    predicted_smell, confidence, prob_map = _classify_sensor_readings(readings, nose_bundle)

    return {
        "true_smell": true_smell,
        "humidity": humidity,
        "noise_level": noise_level,
        "readings": readings,
        "predicted_smell": predicted_smell,
        "confidence": confidence,
        "nose_probabilities": prob_map,
        "revealed": False,
    }


def _render_sensor_chart(readings: np.ndarray, alt_text: str) -> pd.DataFrame:
    """Render the 8-channel Altair sensor response bar chart and return its dataframe."""
    sensor_df = pd.DataFrame(
        {
            "Channel": SENSOR_CHANNELS,
            "Response": readings,
            "Physical Sensitivity": [SENSOR_DESCRIPTIONS[c] for c in SENSOR_CHANNELS],
        }
    )
    chart = (
        alt.Chart(sensor_df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Channel:N", sort=SENSOR_CHANNELS, title=None),
            y=alt.Y("Response:Q", title="Sensor Response (a.u.)"),
            color=alt.Color("Channel:N", legend=None),
            tooltip=[
                "Channel",
                alt.Tooltip("Response:Q", format=".2f"),
                "Physical Sensitivity",
            ],
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch", alt=alt_text)
    return sensor_df


def _render_odor_chart(odor_profile: list[tuple[str, float]], alt_text: str) -> None:
    """Render the top-10 predicted OpenPOM odor descriptors as a horizontal Altair chart."""
    odor_df = pd.DataFrame(
        [{"Odor Descriptor": word, "Score": score} for word, score in odor_profile]
    )
    odor_chart = (
        alt.Chart(odor_df)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            x=alt.X("Score:Q", title="Predicted Odor Strength", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Odor Descriptor:N", sort="-x", title=None),
            color=alt.Color("Score:Q", scale=alt.Scale(scheme="viridis"), legend=None),
            tooltip=["Odor Descriptor", alt.Tooltip("Score:Q", format=".3f")],
        )
        .properties(height=320)
    )
    st.altair_chart(odor_chart, width="stretch", alt=alt_text)


def _render_nose_probabilities(prob_map: dict[str, float], alt_text: str) -> None:
    """Render the sorted Electronic Nose probability table."""
    prob_df = pd.DataFrame(
        [
            {"Smell": k.title(), "Probability (%)": v * 100.0}
            for k, v in sorted(prob_map.items(), key=lambda item: item[1], reverse=True)
        ]
    )
    st.dataframe(
        prob_df.style.format({"Probability (%)": "{:.1f}%"}),
        width="stretch",
        hide_index=True,
        alt=alt_text,
    )


def _render_explorer_tab(
    samples: dict[str, list[dict[str, str]]],
    nose_bundle: dict[str, object],
    smell_bundle: dict[str, object],
) -> None:
    """Tab 1: Unified Scent Explorer & Electronic Nose."""
    item_names = list(EVERYDAY_ITEMS.keys())

    with st.container(border=True):
        c_select, c_search = st.columns([1.15, 1.35])
        with c_select:
            selected_item = st.selectbox(
                f"Choose a scent (type to search {len(item_names)} items)",
                options=item_names,
                key="unified_scent_select",
            )
        with c_search:
            custom_query = st.text_input(
                "Or search any other item / compound (optional)",
                key="unified_custom_query",
                placeholder="e.g., vanillin, peppermint, or O=Cc1ccccc1",
                help="Leave blank to sniff the selected item above, or enter any chemical name / SMILES.",
            )

        c_hum, c_noise, c_btn = st.columns([1.25, 1.25, 0.9], vertical_alignment="bottom")
        with c_hum:
            humidity = st.slider(
                "Ambient humidity (% RH)",
                min_value=15.0,
                max_value=85.0,
                value=45.0,
                step=1.0,
                help="Water vapor introduces baseline drift across polar sensor channels.",
                key="unified_humidity_slider",
            )
        with c_noise:
            noise_level = st.slider(
                "Sensor noise level",
                min_value=0.0,
                max_value=0.12,
                value=0.05,
                step=0.01,
                help="Simulated electrical & thermal noise per sniff.",
                key="unified_noise_slider",
            )
        with c_btn:
            sniff_clicked = st.button(
                "Sniff & Predict",
                type="primary",
                width="stretch",
                key="unified_sniff_btn",
                icon=":material/air:",
            )

    if sniff_clicked:
        try:
            with st.spinner("Sniffing sample and running OpenPOM molecular prediction..."):
                st.session_state["unified_sniff"] = run_unified_sniff(
                    selected_item=selected_item,
                    custom_query=custom_query,
                    humidity=humidity,
                    noise_level=noise_level,
                    samples=samples,
                    nose_bundle=nose_bundle,
                    smell_bundle=smell_bundle,
                )
            st.session_state["unified_error"] = None
        except ValueError as err:
            st.session_state["unified_error"] = str(err)

    unified_error = st.session_state.get("unified_error")
    if unified_error:
        st.error(unified_error, icon=":material/error:")

    result = st.session_state.get("unified_sniff")
    if result is None:
        st.info(
            "Pick any of the 27 everyday scents (or type an external compound name/SMILES) "
            "and press **Sniff & Predict**."
        )
        return

    col_sensor, col_nose = st.columns([1.35, 1.0], gap="large")
    with col_sensor:
        st.subheader("1. 8-Channel Gas Sensor Array Response")
        sensor_df = _render_sensor_chart(
            result["readings"],
            alt_text=f"8-channel gas sensor readings for {result['display_name']}",
        )
        with st.expander("Channel physicochemical details"):
            st.dataframe(
                sensor_df,
                width="stretch",
                hide_index=True,
                alt="Sensor channel response values and physical sensitivities",
            )

    with col_nose:
        st.subheader("2. Electronic Nose Classification")
        pred_smell: str = result["predicted_smell"]
        conf_pct = float(result["confidence"]) * 100.0

        if bool(result["is_core"]):
            true_smell: str = str(result["selected_smell"])
            st.metric(
                label="Identified sample",
                value=pred_smell.title(),
                delta=f"{conf_pct:.1f}% confidence",
            )
            if pred_smell == true_smell:
                st.success(
                    f"Electronic Nose correctly identified **{true_smell.title()}** "
                    "from the 8 electrical sensor readings.",
                    icon=":material/check_circle:",
                )
            else:
                st.warning(
                    f"Electronic Nose guessed **{pred_smell.title()}** "
                    f"(true sample: **{true_smell.title()}**) due to noise/humidity.",
                    icon=":material/warning:",
                )
        else:
            st.info(
                "Unseen R&D Sample — analyzed directly via OpenPOM Molecular Predictor "
                "& 8-Channel Sensor Array",
                icon=":material/science:",
            )
            st.metric(
                label="Closest matching nose scent family",
                value=pred_smell.title(),
                delta=f"{conf_pct:.1f}% similarity",
            )

        _render_nose_probabilities(
            result["nose_probabilities"],
            alt_text="Electronic Nose class probabilities across the 6 core trained smells",
        )

    st.divider()

    st.subheader("3. OpenPOM Smell Model Description")
    odor_profile: list[tuple[str, float]] = result["odor_profile"]
    top_words = [word for word, _ in odor_profile[:5]]
    st.markdown(
        f"**{result['display_name']}** smells predominantly like: "
        f"**{', '.join(top_words)}**."
    )

    _render_odor_chart(
        odor_profile,
        alt_text=f"Top 10 predicted odor descriptors for {result['display_name']}",
    )

    with st.expander("Technical molecular details"):
        st.caption(f"Source: {result['source']}")
        mol_df = pd.DataFrame(result["molecule_details"])
        st.dataframe(
            mol_df,
            width="stretch",
            hide_index=True,
            alt=f"SMILES, formula, and molecular weight for {result['display_name']}",
        )


def _render_blind_tab(
    samples: dict[str, list[dict[str, str]]],
    nose_bundle: dict[str, object],
    smell_bundle: dict[str, object],
) -> None:
    """Tab 2: Blind / Mystery Sniff Challenge (Robustness Test)."""
    st.markdown(
        "Test the Electronic Nose under harsher environmental conditions: each sniff randomly "
        "samples one of the 6 core smells under **55%–85% RH humidity** and **0.07–0.14 sensor noise**, "
        "hiding the true identity until you click **Reveal True Sample**."
    )

    with st.container(horizontal=True):
        sniff_unknown_clicked = st.button(
            "Sniff Unknown Air",
            type="primary",
            key="blind_sniff_btn",
            icon=":material/mystery:",
        )
        if sniff_unknown_clicked:
            st.session_state["blind_sniff"] = run_blind_sniff(samples, nose_bundle)

        blind_state = st.session_state.get("blind_sniff")
        reveal_clicked = st.button(
            "Reveal True Sample",
            key="blind_reveal_btn",
            disabled=blind_state is None or bool(blind_state.get("revealed", False)),
            icon=":material/visibility:",
        )
        if reveal_clicked and blind_state is not None:
            blind_state["revealed"] = True

    if blind_state is None:
        st.info("Press **Sniff Unknown Air** to sample a mystery scent and challenge the AI.")
        return

    col_sensor, col_guess = st.columns([1.35, 1.0], gap="large")
    with col_sensor:
        st.subheader("Noisy 8-Channel Sensor Readings")
        _render_sensor_chart(
            blind_state["readings"],
            alt_text="Noisy 8-channel gas sensor readings from an unknown air sample",
        )

    with col_guess:
        st.subheader("Electronic Nose Blind Guess")
        pred_smell = str(blind_state["predicted_smell"])
        conf_pct = float(blind_state["confidence"]) * 100.0
        st.metric(
            label="AI guess",
            value=pred_smell.title(),
            delta=f"{conf_pct:.1f}% confidence",
        )
        _render_nose_probabilities(
            blind_state["nose_probabilities"],
            alt_text="Electronic Nose blind prediction probabilities across all 6 smells",
        )

    if blind_state.get("revealed"):
        true_smell = str(blind_state["true_smell"])
        hum = float(blind_state["humidity"])
        noise = float(blind_state["noise_level"])
        st.divider()
        st.subheader("Ground Truth Reveal")

        c_true, c_hum, c_noise = st.columns(3)
        c_true.metric("True sample", true_smell.title(), border=True)
        c_hum.metric("Injected humidity", f"{hum:.1f}% RH", border=True)
        c_noise.metric("Injected sensor noise", f"{noise:.3f}", border=True)

        if pred_smell == true_smell:
            st.success(
                f"Match! The Electronic Nose correctly identified **{true_smell.title()}** "
                f"despite {hum:.1f}% RH humidity and {noise:.3f} noise.",
                icon=":material/check_circle:",
            )
        else:
            st.warning(
                f"Mismatch: The AI guessed **{pred_smell.title()}**, while the true sample was "
                f"**{true_smell.title()}** ({hum:.1f}% RH humidity, {noise:.3f} noise).",
                icon=":material/warning:",
            )

        odor_profile = predict_odor_profile(
            samples[true_smell],
            model_bundle=smell_bundle,
            top_k=5,
        )
        top_words = ", ".join(word for word, _ in odor_profile)
        st.caption(f"OpenPOM molecular profile of true sample ({true_smell.title()}): {top_words}")


def main() -> None:
    """Entrypoint for the Streamlit Digital Olfaction application."""
    st.title("Digital Olfaction & Molecular Odor Predictor")
    st.caption(
        "Simulated 8-Channel Electronic Nose + OpenPOM Molecular Smell Model "
        "(4,983 molecules, 138 odor descriptors)"
    )

    if not NOSE_MODEL_PATH.exists() or not SMELL_MODEL_PATH.exists():
        st.error(
            "Trained models not found. Please run `python smell_model.py` and "
            "`python train_nose.py` first."
        )
        st.stop()

    samples = load_samples()
    nose_bundle, smell_bundle = load_models()

    with st.sidebar:
        st.header("Model Benchmarks")
        st.metric(
            "OpenPOM Smell Model (ROC-AUC)",
            f"{float(smell_bundle['val_roc_auc']):.3f}",
        )
        st.metric(
            "Electronic Nose (Test Accuracy)",
            f"{float(nose_bundle['test_accuracy']) * 100:.1f}%",
        )
        st.divider()
        st.caption(
            f"{len(EVERYDAY_ITEMS)} built-in everyday scents ready to explore, "
            "plus PubChem/SMILES lookup for external molecules."
        )

    tab1, tab2 = st.tabs(
        [
            "Scent Explorer & Electronic Nose",
            "Blind / Mystery Sniff Challenge",
        ]
    )

    with tab1:
        _render_explorer_tab(samples, nose_bundle, smell_bundle)

    with tab2:
        _render_blind_tab(samples, nose_bundle, smell_bundle)


if __name__ == "__main__":
    main()
