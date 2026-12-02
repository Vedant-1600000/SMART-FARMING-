"""Train the 3 models of the Smart Farming Decision Support System.
Run once:  python dss_train.py   ->  creates dss_bundle.pkl

Uses real CSVs if present (crop_recommendation.csv, fertilizer_prediction.csv),
otherwise generates synthetic demo data so the project runs out of the box.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix

RNG = np.random.default_rng(42)
SOILS = ["Black", "Clayey", "Loamy", "Red", "Sandy"]
CROPS = ["Cotton", "Maize", "Paddy", "Sugarcane", "Tobacco", "Wheat"]

# Approximate ideal conditions per crop: N, P, K, temp, humidity, pH, rainfall
CROP_PROFILES = {
    "rice": (80, 48, 40, 24, 82, 6.4, 236), "maize": (77, 48, 20, 22, 65, 6.2, 85),
    "chickpea": (40, 68, 80, 19, 16, 7.3, 80), "kidneybeans": (21, 68, 20, 20, 22, 5.7, 106),
    "pigeonpeas": (21, 68, 20, 28, 48, 5.8, 149), "mothbeans": (21, 48, 20, 28, 53, 6.8, 51),
    "mungbean": (21, 48, 20, 28, 85, 6.7, 48), "blackgram": (40, 68, 19, 30, 65, 7.1, 68),
    "lentil": (19, 68, 19, 25, 64, 6.9, 46), "pomegranate": (19, 19, 40, 22, 90, 6.4, 108),
    "banana": (100, 82, 50, 27, 80, 6.0, 105), "mango": (20, 27, 30, 31, 50, 5.8, 95),
    "grapes": (23, 132, 200, 24, 82, 6.0, 70), "watermelon": (99, 17, 50, 26, 85, 6.5, 50),
    "muskmelon": (100, 17, 50, 28, 92, 6.4, 25), "apple": (21, 134, 200, 23, 92, 5.9, 113),
    "orange": (20, 10, 10, 23, 92, 7.0, 110), "papaya": (50, 59, 50, 34, 92, 6.7, 143),
    "coconut": (22, 17, 31, 27, 95, 6.0, 175), "cotton": (118, 46, 20, 24, 80, 6.9, 80),
    "jute": (78, 47, 40, 25, 80, 6.7, 175), "coffee": (101, 29, 30, 26, 58, 6.8, 158),
}


def synth_crop(n_per=100):
    rows = []
    spread = (12, 9, 9, 2.0, 5, 0.3, 20)
    for crop, mu in CROP_PROFILES.items():
        for _ in range(n_per):
            v = [max(0, RNG.normal(m, s)) for m, s in zip(mu, spread)]
            v[5] = float(np.clip(v[5], 3.5, 9.5)); v[4] = float(np.clip(v[4], 10, 100))
            rows.append(v + [crop])
    return pd.DataFrame(rows, columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall", "label"])


def fert_rule(n, p, k):
    dn, dp, dk = n < 50, p < 40, k < 40
    if dn and dp and dk: return "17-17-17"
    if dn and dp: return "28-28"
    if dp and dk: return "14-35-14"
    if dn and dk: return "20-20"
    if dn: return "Urea"
    if dp: return "DAP"
    if dk: return "MOP"
    return "20-20"


def synth_fert(n=1500):
    labels = ["Urea", "DAP", "MOP", "14-35-14", "17-17-17", "20-20", "28-28"]
    rows = []
    for _ in range(n):
        N, P, K = RNG.uniform(0, 140), RNG.uniform(5, 145), RNG.uniform(5, 205)
        f = fert_rule(N, P, K)
        if RNG.random() < 0.08: f = RNG.choice(labels)  # label noise
        rows.append([RNG.uniform(20, 38), RNG.uniform(40, 90), RNG.choice(SOILS), RNG.choice(CROPS), N, P, K, f])
    return pd.DataFrame(rows, columns=["temperature", "humidity", "soil_type", "crop_type", "N", "P", "K", "fertilizer"])


def load_crop():
    if os.path.exists("crop_recommendation.csv"):
        print("Using real crop_recommendation.csv"); return pd.read_csv("crop_recommendation.csv")
    print("crop_recommendation.csv not found -> synthetic demo data"); return synth_crop()


def load_fert():
    if os.path.exists("fertilizer_prediction.csv"):
        print("Using real fertilizer_prediction.csv")
        d = pd.read_csv("fertilizer_prediction.csv")
        d.columns = [c.strip() for c in d.columns]
        ren = {"Temparature": "temperature", "Temperature": "temperature", "Humidity": "humidity",
               "Soil Type": "soil_type", "Crop Type": "crop_type", "Nitrogen": "N",
               "Potassium": "K", "Phosphorous": "P", "Fertilizer Name": "fertilizer"}
        return d.rename(columns=ren)[["temperature", "humidity", "soil_type", "crop_type", "N", "P", "K", "fertilizer"]]
    print("fertilizer_prediction.csv not found -> synthetic demo data"); return synth_fert()


def evaluate(name, model, X, y):
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"\n[{name}] 5-fold CV accuracy: {scores.mean():.3f} (+/- {scores.std():.3f})")
    pred = cross_val_predict(model, X, y, cv=cv)
    labels = sorted(set(y))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=labels), index=labels, columns=labels)
    print(f"[{name}] out-of-fold confusion matrix:\n{cm.to_string()}")
    return float(scores.mean())


def apriori_rules(crop_df):
    try:
        from mlxtend.frequent_patterns import apriori, association_rules
    except ImportError:
        print("\n(Apriori skipped: pip install mlxtend to enable)"); return
    b = pd.DataFrame({
        "N_high": crop_df.N > 80, "P_high": crop_df.P > 60, "K_high": crop_df.K > 100,
        "humid": crop_df.humidity > 75, "rainy": crop_df.rainfall > 150,
    })
    for c in crop_df.label.unique(): b["crop=" + c] = crop_df.label == c
    fi = apriori(b, min_support=0.03, use_colnames=True)
    r = association_rules(fi, metric="confidence", min_threshold=0.8)
    r = r[r.consequents.apply(lambda s: any(x.startswith("crop=") for x in s))]
    print("\nTop Apriori rules (conditions -> crop):")
    print(r.sort_values("lift", ascending=False).head(8)[["antecedents", "consequents", "confidence", "lift"]].to_string())


def main():
    crop = load_crop()
    Xc, yc = crop[["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]], crop["label"]
    crop_model = RandomForestClassifier(n_estimators=200, random_state=42)
    crop_acc = evaluate("Crop", crop_model, Xc, yc)
    crop_model.fit(Xc, yc)

    fert = load_fert()
    Xf, yf = fert.drop(columns="fertilizer"), fert["fertilizer"]
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["soil_type", "crop_type"])],
                            remainder="passthrough")
    fert_model = Pipeline([("pre", pre), ("rf", RandomForestClassifier(n_estimators=200, random_state=42))])
    fert_acc = evaluate("Fertilizer", fert_model, Xf, yf)
    fert_model.fit(Xf, yf)

    # Domain spot-checks
    print("\nDomain spot-checks:")
    for name, row in {"rice-like (wet, humid)": [80, 48, 40, 24, 82, 6.4, 236],
                      "chickpea-like (dry, cool)": [40, 68, 80, 19, 16, 7.3, 80]}.items():
        print(f"  {name} -> {crop_model.predict(pd.DataFrame([row], columns=Xc.columns))[0]}")
    apriori_rules(crop)

    bundle = {
        "crop_model": crop_model, "fert_model": fert_model,
        "soil_types": sorted(fert["soil_type"].unique()), "crop_types": sorted(fert["crop_type"].unique()),
        "fertilizers": sorted(fert["fertilizer"].unique()),
        "default_soil": fert["soil_type"].mode()[0], "default_crop": fert["crop_type"].mode()[0],
        "metrics": {"crop_cv_accuracy": crop_acc, "fert_cv_accuracy": fert_acc},
    }
    joblib.dump(bundle, "dss_bundle.pkl")
    print("\nSaved dss_bundle.pkl")


if __name__ == "__main__":
    main()
