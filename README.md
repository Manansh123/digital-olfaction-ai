# Build an AI That Can Smell — Digital Olfaction & Molecular Odor Predictor

An end-to-end digital olfaction pipeline that pairs a **simulated 8-channel Electronic Nose** (identifying smells from gas-sensor responses) with a **Molecular Smell Model** (predicting human odor descriptors from chemical structures using OpenPOM's 4,983-molecule dataset). Runs completely on a standard CPU laptop with no GPU or external hardware required.

---

## Architecture & Pipeline Flow

A physical gas sensor outputs electrical channel readings, whereas the OpenPOM-based smell model reads molecular structures (SMILES):

1. **Simulated 8-Channel Gas Sensor (`sensor.py`)**  
   Computes physicochemical descriptors via RDKit (`MolWt`, `MolLogP`, `TPSA`, oxygen/sulfur/nitrogen content, aromaticity, and aliphatic saturation) and simulates an 8-channel sensor array with ambient humidity drift and Gaussian sensor noise.
2. **Electronic Nose Classifier (`train_nose.py`)**  
   Sniffs each of the 6 reference samples in `samples.json` (`coffee`, `vanilla candle`, `mint`, `lemon`, `banana`, `wood smoke`) 200 times under varying noise and humidity, and trains a Random Forest classifier (~99% accuracy) to identify the smell from the 8 sensor readings alone.
3. **Molecular Smell Model (`smell_model.py`)**  
   Downloads the official OpenPOM dataset (`curated_GS_LF_merged_4983.csv`, 4,983 molecules across 138 expert-labeled odor descriptors from GoodScents & Leffingwell), converts SMILES to chemical fragment fingerprints (Morgan fingerprints + physicochemical descriptors), and trains a multi-label classifier on CPU (~0.83+ ROC-AUC).
4. **Interactive Web App (`app.py`)**  
   A Streamlit interface where you choose a smell, adjust simulated humidity and sensor noise, press **Sniff**, visualize the 8 sensor channel responses, see the Electronic Nose's guess and confidence score, and read the Smell Model's human odor description.

---

## Project Structure

- `requirements.txt` — Python 3.10+ dependencies (`streamlit`, `scikit-learn`, `rdkit`, `pandas`, `numpy`, `requests`, `joblib`)
- `samples.json` — Six real-world smells mapped to their key aroma molecules and SMILES
- `sensor.py` — Simulated 8-channel gas sensor array with humidity and noise modeling
- `smell_model.py` — OpenPOM dataset downloader, molecular featurizer, and multi-label odor predictor
- `train_nose.py` — Electronic Nose Random Forest trainer on simulated sniffs
- `app.py` — Interactive Streamlit dashboard
- `test_app.py` — Headless end-to-end verification suite

---

## Setup & Run Instructions

### 1. Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Molecular Smell Model (OpenPOM)

Downloads `curated_GS_LF_merged_4983.csv` automatically if not present locally, trains the 138-descriptor multi-label predictor, prints validation ROC-AUC, and saves `models/smell_model.joblib`:

```bash
python smell_model.py
```

### 4. Train the Electronic Nose

Sniffs all 6 smells 200 times each with simulated humidity and noise, trains the Random Forest classifier, prints test accuracy on unseen sniffs, and saves `models/nose_model.joblib`:

```bash
python train_nose.py
```

### 5. Run End-to-End Verification Tests

```bash
python test_app.py
```

### 6. Launch the Streamlit App

```bash
streamlit run app.py
```

---

## Part 3: Swapping in Real Hardware (BME688 + ESP32)

The pipeline is modular so you can replace the simulated sensor array in `sensor.py` with a real Bosch **BME688** gas sensor connected to an **ESP32**:

1. **Configure BME688 Heater Profiles**: Program the BME688 on the ESP32 to cycle through 8 temperature steps (e.g., 100°C–400°C) using Bosch's BSEC / BME68x library. Each temperature step acts as one of the 8 virtual sensor channels (`CH1`–`CH8`).
2. **Stream 8-Channel Readings**: Have the ESP32 stream the 8 gas-resistance values (plus real ambient humidity and temperature) over USB Serial (`pyserial`), Wi-Fi HTTP, or MQTT as an 8-element vector.
3. **Swap the Sensor Backend**: Replace `SimulatedSensorArray.sniff(...)` in `sensor.py` with a `RealBME688Sensor.sniff()` method that reads 8 live resistance values from the ESP32 (optionally normalized by clean-air baseline $R_0$).
4. **Collect & Retrain the Nose**: Record ~200 real sniffs per target smell (`coffee`, `vanilla candle`, `mint`, etc.) from your hardware and re-run `train_nose.py` on the captured CSV/JSON readings.
5. **Keep the Smell Model Unchanged**: Once the Electronic Nose identifies the sample, the rest of the pipeline (`smell_model.py` + `app.py`) works identically to describe the smell in human odor words.
