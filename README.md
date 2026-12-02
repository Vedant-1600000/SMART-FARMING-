# Smart Farming Decision Support System

ML backend (Random Forest + rule-based) with a Streamlit frontend.

## Run it
```bash
pip install -r requirements.txt
python dss_train.py        # trains models -> dss_bundle.pkl (once)
python test_backend.py     # optional check
streamlit run app.py       # opens the web app
```

## Use real data (recommended)
Put these next to `dss_train.py`, then re-run `python dss_train.py`:
- `crop_recommendation.csv` (Kaggle: atharvaingle/crop-recommendation-dataset)
- `fertilizer_prediction.csv` (Kaggle: gdabhishek/fertilizer-prediction)

Without them, models train on synthetic demo data.

## Files
- `dss_train.py` trains crop + fertilizer models, prints CV accuracy, confusion matrices, Apriori rules
- `dss_backend.py` `decision_support(...)`, `decision_support_by_location(...)`, live location/weather helpers (Open-Meteo + IP geolocation), and `get_available_options()`
- `app.py` Streamlit frontend (manual sliders + live weather by city, current location, or coordinates)
- `test_backend.py` sample predictions
