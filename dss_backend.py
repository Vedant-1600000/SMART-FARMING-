"""Backend for the Smart Farming Decision Support System."""
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import joblib
import pandas as pd

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dss_bundle.pkl")
_bundle = None

_WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


def _load():
    global _bundle
    if _bundle is None:
        if not os.path.exists(_PATH):
            raise FileNotFoundError("dss_bundle.pkl not found. Run `python dss_train.py` first.")
        _bundle = joblib.load(_PATH)
    return _bundle


def _level(v, low, high):
    return "Low" if v < low else ("Medium" if v < high else "High")


def classify_nutrients(n, p, k, ph):
    """Rule-based classification (thresholds in kg/ha, matching the crop dataset's scale)."""
    levels = {"N": _level(n, 40, 80), "P": _level(p, 30, 60), "K": _level(k, 40, 100),
              "pH": "Acidic" if ph < 6.0 else ("Neutral" if ph <= 7.5 else "Alkaline")}
    score = sum({"Low": 0, "Medium": 1, "High": 2}[levels[x]] for x in "NPK") / 3
    fertility = "Low" if score < 0.67 else ("Medium" if score < 1.5 else "High")
    return fertility, levels


def decision_support(n, p, k, ph, temperature, humidity, rainfall, soil_type=None, crop_type=None):
    b = _load()
    if not 0 <= ph <= 14: raise ValueError("pH must be between 0 and 14")
    if not 0 <= humidity <= 100: raise ValueError("humidity must be between 0 and 100")
    if soil_type is not None and soil_type not in b["soil_types"]:
        raise ValueError(f"Unknown soil_type {soil_type!r}. Options: {b['soil_types']}")
    if crop_type is not None and crop_type not in b["crop_types"]:
        raise ValueError(f"Unknown crop_type {crop_type!r}. Options: {b['crop_types']}")
    soil_type = soil_type or b["default_soil"]; crop_type = crop_type or b["default_crop"]

    cm = b["crop_model"]
    X = pd.DataFrame([[n, p, k, temperature, humidity, ph, rainfall]],
                     columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
    proba = cm.predict_proba(X)[0]
    top = sorted(zip(cm.classes_, proba), key=lambda t: -t[1])[:3]
    fertility, levels = classify_nutrients(n, p, k, ph)
    Xf = pd.DataFrame([[temperature, humidity, soil_type, crop_type, n, p, k]],
                      columns=["temperature", "humidity", "soil_type", "crop_type", "N", "P", "K"])
    return {
        "recommended_crop": top[0][0],
        "soil_fertility": fertility,
        "nutrient_levels": levels,
        "recommended_fertilizer": b["fert_model"].predict(Xf)[0],
        # extras used by the frontend
        "top_crops": [{"crop": c, "confidence": round(float(p_), 3)} for c, p_ in top],
    }


def get_available_options():
    b = _load()
    return {"soil_types": list(b["soil_types"]), "crop_types": list(b["crop_types"]),
            "fertilizers": list(b["fertilizers"])}


def _http_get_json(url, timeout=8):
    """Fetch and decode JSON from a URL with a standard User-Agent."""
    req = urllib.request.Request(url, headers={"User-Agent": "SmartFarmingDSS/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Network request failed: {exc}") from exc


def _format_location(name, region, country):
    parts = [p for p in (name, region, country) if p]
    return ", ".join(dict.fromkeys(parts))


def geocode_location(query, count=5):
    """Resolve a city/place name to candidate coordinates via Open-Meteo Geocoding."""
    q = (query or "").strip()
    if not q:
        raise ValueError("Location query cannot be empty")
    params = urllib.parse.urlencode({"name": q, "count": count, "language": "en", "format": "json"})
    data = _http_get_json(f"https://geocoding-api.open-meteo.com/v1/search?{params}")
    results = []
    for item in data.get("results") or []:
        name = item.get("name", "")
        region = item.get("admin1", "")
        country = item.get("country", "")
        results.append({
            "name": name,
            "region": region,
            "country": country,
            "latitude": float(item["latitude"]),
            "longitude": float(item["longitude"]),
            "timezone": item.get("timezone", "auto"),
            "display_name": _format_location(name, region, country),
        })
    if not results:
        raise ValueError(f"No locations found matching {q!r}")
    return results


def detect_current_location():
    """Detect approximate current location via IP geolocation."""
    try:
        data = _http_get_json("https://ipwho.is/")
        if data.get("success", True) and "latitude" in data and "longitude" in data:
            city, region, country = data.get("city", ""), data.get("region", ""), data.get("country", "")
            return {
                "name": city,
                "region": region,
                "country": country,
                "latitude": float(data["latitude"]),
                "longitude": float(data["longitude"]),
                "timezone": (data.get("timezone") or {}).get("id", "auto"),
                "display_name": _format_location(city, region, country) or "Current Location",
            }
    except RuntimeError:
        pass

    data = _http_get_json("http://ip-api.com/json/")
    if data.get("status") != "success":
        raise RuntimeError(f"Could not detect current location: {data.get('message', 'unknown error')}")
    city, region, country = data.get("city", ""), data.get("regionName", ""), data.get("country", "")
    return {
        "name": city,
        "region": region,
        "country": country,
        "latitude": float(data["lat"]),
        "longitude": float(data["lon"]),
        "timezone": data.get("timezone", "auto"),
        "display_name": _format_location(city, region, country) or "Current Location",
    }


def fetch_weather(latitude, longitude):
    """Fetch live temperature, humidity, wind, and 30-day rainfall from Open-Meteo."""
    lat, lon = float(latitude), float(longitude)
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Latitude must be in [-90, 90] and longitude in [-180, 180]")
    params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code,wind_speed_10m",
        "daily": "precipitation_sum",
        "past_days": 30,
        "forecast_days": 1,
        "timezone": "auto",
    })
    data = _http_get_json(f"https://api.open-meteo.com/v1/forecast?{params}")
    cur = data.get("current") or {}
    daily = data.get("daily") or {}
    if "temperature_2m" not in cur or "relative_humidity_2m" not in cur:
        raise RuntimeError("Incomplete weather data returned by Open-Meteo")
    code = int(cur.get("weather_code") or 0)
    rain_30d = round(sum(float(x or 0.0) for x in daily.get("precipitation_sum") or []), 1)
    return {
        "temperature": round(float(cur["temperature_2m"]), 1),
        "humidity": round(float(min(100.0, max(0.0, cur["relative_humidity_2m"]))), 1),
        "precipitation_now_mm": round(float(cur.get("precipitation") or 0.0), 1),
        "rainfall_30d_mm": rain_30d,
        "wind_speed_kmh": round(float(cur.get("wind_speed_10m") or 0.0), 1),
        "weather_code": code,
        "condition": _WMO_CODES.get(code, "Unknown"),
        "observed_at": cur.get("time"),
        "timezone": data.get("timezone"),
    }


def decision_support_by_location(n, p, k, ph, location=None, latitude=None, longitude=None,
                                 soil_type=None, crop_type=None):
    """Resolve location, fetch live weather, and run decision_support."""
    if latitude is not None and longitude is not None:
        lat, lon = float(latitude), float(longitude)
        loc_info = {"name": "", "region": "", "country": "", "latitude": lat, "longitude": lon,
                    "display_name": f"{lat:.4f}, {lon:.4f}"}
    elif location:
        loc_info = geocode_location(location, count=1)[0]
    else:
        loc_info = detect_current_location()

    weather = fetch_weather(loc_info["latitude"], loc_info["longitude"])
    res = decision_support(
        n=n, p=p, k=k, ph=ph,
        temperature=weather["temperature"],
        humidity=weather["humidity"],
        rainfall=weather["rainfall_30d_mm"],
        soil_type=soil_type,
        crop_type=crop_type,
    )
    res["location"] = loc_info
    res["weather"] = weather
    return res
