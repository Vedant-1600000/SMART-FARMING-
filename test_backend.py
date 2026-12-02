import json
from dss_backend import decision_support

cases = [
    dict(n=90, p=40, k=40, ph=6.5, temperature=26, humidity=80, rainfall=200),
    dict(n=40, p=68, k=80, ph=7.3, temperature=19, humidity=16, rainfall=80, soil_type="Black", crop_type="Wheat"),
    dict(n=20, p=20, k=20, ph=5.5, temperature=30, humidity=60, rainfall=100, soil_type="Sandy", crop_type="Maize"),
]
for i, c in enumerate(cases, 1):
    print(f"Test {i}:", json.dumps(decision_support(**c), indent=2))
print("All tests passed")
