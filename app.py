import pandas as pd
import streamlit as st
from dss_backend import (
    decision_support,
    detect_current_location,
    fetch_weather,
    geocode_location,
    get_available_options,
)

st.set_page_config(page_title="Smart Farming DSS", page_icon="🌾", layout="wide")
st.title("🌾 Smart Farming Decision Support System")
st.caption("Enter your soil readings and either fetch live weather by location or set climate conditions manually.")

try:
    opts = get_available_options()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

PRESETS = {
    "Custom": None,
    "Rice-like (wet & humid)": dict(n=80, p=48, k=40, ph=6.4, t=24.0, h=82, r=236.0),
    "Chickpea-like (dry & cool)": dict(n=40, p=68, k=80, ph=7.3, t=19.0, h=16, r=80.0),
    "Poor sandy soil": dict(n=20, p=20, k=20, ph=5.5, t=30.0, h=60, r=100.0),
}

DEFAULTS = dict(
    n_val=90, p_val=40, k_val=40, ph_val=6.5,
    temp_val=26.0, hum_val=80, rain_val=200.0,
    preset_choice="Custom", last_preset="Custom",
    location_candidates=[], selected_candidate_idx=0,
    active_location=None, active_weather=None, weather_error=None,
)
for key, val in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = val


def _apply_weather(loc_info, weather):
    st.session_state["temp_val"] = float(min(50.0, max(0.0, weather["temperature"])))
    st.session_state["hum_val"] = int(round(min(100.0, max(0.0, weather["humidity"]))))
    st.session_state["rain_val"] = float(min(300.0, max(0.0, weather["rainfall_30d_mm"])))
    st.session_state["active_location"] = loc_info
    st.session_state["active_weather"] = weather
    st.session_state["weather_error"] = None
    st.session_state["preset_choice"] = "Custom"
    st.session_state["last_preset"] = "Custom"


def _fetch_for_location(loc_info):
    weather = fetch_weather(loc_info["latitude"], loc_info["longitude"])
    _apply_weather(loc_info, weather)


def _on_preset_change():
    choice = st.session_state["preset_choice"]
    if choice != st.session_state["last_preset"]:
        p = PRESETS[choice]
        if p is not None:
            st.session_state["n_val"] = p["n"]
            st.session_state["p_val"] = p["p"]
            st.session_state["k_val"] = p["k"]
            st.session_state["ph_val"] = float(p["ph"])
            st.session_state["temp_val"] = float(p["t"])
            st.session_state["hum_val"] = int(p["h"])
            st.session_state["rain_val"] = float(p["r"])
            st.session_state["active_location"] = None
            st.session_state["active_weather"] = None
            st.session_state["weather_error"] = None
        st.session_state["last_preset"] = choice


with st.sidebar:
    st.header("Location & Live Weather")
    loc_query = st.text_input("City or region", placeholder="e.g. Pune, Ludhiana, Iowa")
    c_search, c_detect = st.columns(2)
    if c_search.button("Fetch Weather", use_container_width=True):
        try:
            matches = geocode_location(loc_query, count=5)
            st.session_state["location_candidates"] = matches
            st.session_state["selected_candidate_idx"] = 0
            _fetch_for_location(matches[0])
            st.rerun()
        except Exception as exc:
            st.session_state["weather_error"] = str(exc)

    if c_detect.button("Use My Location", use_container_width=True):
        try:
            loc = detect_current_location()
            st.session_state["location_candidates"] = []
            _fetch_for_location(loc)
            st.rerun()
        except Exception as exc:
            st.session_state["weather_error"] = str(exc)

    candidates = st.session_state["location_candidates"]
    if len(candidates) > 1:
        labels = [f"{c['display_name']} ({c['latitude']:.2f}, {c['longitude']:.2f})" for c in candidates]
        picked_idx = st.selectbox(
            "Matching locations",
            range(len(candidates)),
            index=min(st.session_state["selected_candidate_idx"], len(candidates) - 1),
            format_func=lambda i: labels[i],
        )
        if picked_idx != st.session_state["selected_candidate_idx"]:
            st.session_state["selected_candidate_idx"] = picked_idx
            try:
                _fetch_for_location(candidates[picked_idx])
                st.rerun()
            except Exception as exc:
                st.session_state["weather_error"] = str(exc)

    with st.expander("Or enter coordinates (Lat / Lon)"):
        default_lat = st.session_state["active_location"]["latitude"] if st.session_state["active_location"] else 18.52
        default_lon = st.session_state["active_location"]["longitude"] if st.session_state["active_location"] else 73.86
        lat_in = st.number_input("Latitude", min_value=-90.0, max_value=90.0, value=float(default_lat), format="%.4f")
        lon_in = st.number_input("Longitude", min_value=-180.0, max_value=180.0, value=float(default_lon), format="%.4f")
        if st.button("Fetch by Coordinates", use_container_width=True):
            try:
                loc = {"display_name": f"{lat_in:.4f}, {lon_in:.4f}", "latitude": float(lat_in), "longitude": float(lon_in)}
                st.session_state["location_candidates"] = []
                _fetch_for_location(loc)
                st.rerun()
            except Exception as exc:
                st.session_state["weather_error"] = str(exc)

    if st.session_state["weather_error"]:
        st.error(st.session_state["weather_error"])

    st.divider()
    st.selectbox("Quick example", list(PRESETS), key="preset_choice", on_change=_on_preset_change)

    st.header("Soil")
    n = st.slider("Nitrogen N (kg/ha)", 0, 150, key="n_val")
    p = st.slider("Phosphorous P (kg/ha)", 0, 150, key="p_val")
    k = st.slider("Potassium K (kg/ha)", 0, 210, key="k_val")
    ph = st.slider("Soil pH", 0.0, 14.0, step=0.1, key="ph_val")
    soil = st.selectbox("Soil type (optional)", [None] + opts["soil_types"], format_func=lambda x: x or "Auto")
    crop_type = st.selectbox("Crop type (optional)", [None] + opts["crop_types"], format_func=lambda x: x or "Auto")

    st.header("Climate")
    temp = st.slider("Temperature (°C)", 0.0, 50.0, step=0.1, key="temp_val")
    hum = st.slider("Humidity (%)", 0, 100, key="hum_val")
    rain = st.slider("Rainfall (mm)", 0.0, 300.0, step=1.0, key="rain_val")

loc = st.session_state["active_location"]
weather = st.session_state["active_weather"]
if loc and weather:
    with st.container(border=True):
        h_left, h_refresh, h_clear = st.columns([6, 1.4, 1.1])
        h_left.markdown(
            f"**Live Location:** {loc['display_name']} "
            f"(`{loc['latitude']:.4f}, {loc['longitude']:.4f}`) — *{weather['condition']}*"
        )
        if h_refresh.button("Refresh", use_container_width=True):
            try:
                _fetch_for_location(loc)
                st.rerun()
            except Exception as exc:
                st.session_state["weather_error"] = str(exc)
                st.rerun()
        if h_clear.button("Clear", use_container_width=True):
            st.session_state["active_location"] = None
            st.session_state["active_weather"] = None
            st.rerun()

        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Live Temperature", f"{weather['temperature']} °C")
        w2.metric("Live Humidity", f"{weather['humidity']}%")
        w3.metric("30-Day Rainfall", f"{weather['rainfall_30d_mm']} mm",
                  delta=f"Now: {weather['precipitation_now_mm']} mm", delta_color="off")
        w4.metric("Wind Speed", f"{weather['wind_speed_kmh']} km/h")

        if weather["rainfall_30d_mm"] > 300:
            st.caption("30-day rainfall exceeds 300 mm and was capped at 300 mm on the climate slider.")
        with st.expander("Location map"):
            st.map(pd.DataFrame([{"lat": loc["latitude"], "lon": loc["longitude"]}]), zoom=9)

res = decision_support(n, p, k, ph, temp, hum, rain, soil, crop_type)

c1, c2, c3 = st.columns(3)
c1.metric("Recommended crop", res["recommended_crop"].title())
c2.metric("Soil fertility", res["soil_fertility"])
c3.metric("Recommended fertilizer", res["recommended_fertilizer"])

left, right = st.columns(2)
with left:
    st.subheader("Nutrient levels")
    lv = res["nutrient_levels"]
    a, b, c, d = st.columns(4)
    for col, key in zip((a, b, c, d), ("N", "P", "K", "pH")):
        col.metric(key, lv[key])
with right:
    st.subheader("Top 3 crop matches")
    for item in res["top_crops"]:
        st.write(f"**{item['crop'].title()}**")
        st.progress(item["confidence"], text=f"{item['confidence']:.0%}")

st.caption("Models: Random Forest (crop & fertilizer) + rule-based nutrient classification. "
           "Live location & weather via Open-Meteo and IP geolocation. "
           "Trained on demo data unless real Kaggle CSVs were provided.")
