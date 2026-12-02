# 🌾 Smart Farming Decision Support System

An ML-powered agricultural decision support system with an interactive **Streamlit** web app and **live location & weather integration**. Given soil nutrient readings and local climate conditions, it recommends the best crops, evaluates soil fertility, and suggests an appropriate fertilizer.

---

## ✨ Features

- **Crop Recommendation (Random Forest):** Predicts the top 3 suitable crops with confidence scores from soil `N`, `P`, `K`, `pH`, temperature, humidity, and rainfall.
- **Soil Fertility & Nutrient Analysis (Rule-Based):** Classifies individual nutrient levels (`N`, `P`, `K` as Low / Medium / High; `pH` as Acidic / Neutral / Alkaline) and computes an overall soil fertility rating.
- **Fertilizer Recommendation (Random Forest Pipeline):** Suggests the right fertilizer (`Urea`, `DAP`, `MOP`, `14-35-14`, `17-17-17`, `20-20`, `28-28`, etc.) using `OneHotEncoder` + `RandomForestClassifier` over soil type, crop type, climate, and NPK values.
- **Direct Live Location & Weather (No API Key Needed):**
  - **City / Region Search:** Resolves place names via the Open-Meteo Geocoding API (with candidate selection for multiple matches).
  - **One-Click Location Detection:** Detects approximate location via IP geolocation (`ipwho.is` / `ip-api.com`).
  - **Exact Coordinates:** Accepts custom latitude and longitude for specific farm plots.
  - **Live Climate Feed:** Fetches current temperature, humidity, wind speed, weather condition, current precipitation, and 30-day rainfall total from Open-Meteo, automatically populating the climate sliders and displaying an interactive map.
- **Model Evaluation & Association Rules:** `dss_train.py` reports 5-fold stratified cross-validation accuracy, out-of-fold confusion matrices, domain spot-checks, and Apriori association rules (`mlxtend`).

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python dss_train.py        # optional if using the included dss_bundle.pkl
python test_backend.py     # verify backend predictions
streamlit run app.py       # launch the web app at http://localhost:8501
```

---

## 🐍 Backend Python API

You can call the decision support engine directly from Python (`dss_backend.py`):

```python
from dss_backend import decision_support, decision_support_by_location

# Manual climate inputs
res = decision_support(n=90, p=40, k=40, ph=6.5, temperature=26, humidity=80, rainfall=200)

# Automatic location detection + live Open-Meteo weather
live_res = decision_support_by_location(n=90, p=40, k=40, ph=6.5, location="Pune")
```

Available backend functions:
- `decision_support(n, p, k, ph, temperature, humidity, rainfall, soil_type=None, crop_type=None)`
- `decision_support_by_location(n, p, k, ph, location=None, latitude=None, longitude=None, soil_type=None, crop_type=None)`
- `geocode_location(query, count=5)`
- `detect_current_location()`
- `fetch_weather(latitude, longitude)`
- `get_available_options()`

---

## 📊 Using Real Datasets (Recommended)

Place these Kaggle datasets next to `dss_train.py`, then re-run `python dss_train.py`:
- `crop_recommendation.csv` (`atharvaingle/crop-recommendation-dataset`)
- `fertilizer_prediction.csv` (`gdabhishek/fertilizer-prediction`)

If those CSV files are absent, `dss_train.py` automatically generates synthetic demo data so the application works out of the box.

---

## 📁 Project Structure

| File | Description |
| :--- | :--- |
| `app.py` | Streamlit frontend with soil/climate sliders, presets, live weather controls, and map view |
| `dss_backend.py` | Inference engine, rule-based nutrient classifier, geocoding, IP location, and Open-Meteo weather client |
| `dss_train.py` | Trains crop and fertilizer Random Forest models, prints CV metrics/Apriori rules, exports `dss_bundle.pkl` |
| `dss_bundle.pkl` | Pre-trained serialized model bundle |
| `test_backend.py` | Sample prediction checks for `decision_support(...)` |
| `requirements.txt` | Python dependencies (`pandas`, `numpy`, `scikit-learn`, `joblib`, `streamlit`, `mlxtend`) |
