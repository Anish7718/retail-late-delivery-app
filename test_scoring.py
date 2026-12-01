"""Chhota smoke test: `python test_scoring.py`  (app_assets folder saath hona chahiye)."""
import math
from pathlib import Path

from scoring import band_track_record, haversine_km, load_assets, score_order, validate_inputs, zip_distance_km

A = load_assets(Path(__file__).parent / "app_assets")
cfg, ch, d = A["cfg"], A["cfg"]["choices"], A["cfg"]["defaults"]

# 1. doori ka formula: Sao Paulo -> Salvador lagbhag 1450 km
assert 1300 < haversine_km(-23.55, -46.63, -12.97, -38.51) < 1600
# 2. zip table: kuch hazaar rows, anjaan zip NaN deta hai
assert len(A["zip_loc"]) > 5000 and math.isnan(zip_distance_km("00000", "01046", A["zip_loc"]))
# 3. bands ke cut-offs sahi order mein
assert cfg["cut_high"] > cfg["cut_med"] > 0
# 4. default order ka score nikalna (har dropdown ki pehli choice)
inp = {"customer_state": ch["customer_state"][0], "seller_state": ch["seller_state"][0],
       "main_category_grp": ch["main_category_grp"][0], "main_payment_type": ch["main_payment_type"][0],
       "installments": d["installments"], "estimated_days": d["estimated_days"], "n_items": d["n_items"],
       "price": d["price"], "freight": d["freight"], "weight_g": d["weight_g"], "n_sellers": d["n_sellers"],
       "dow": 1, "hour": 14, "distance_km": d["distance_km"]}
assert validate_inputs(inp) == []
res = score_order(inp, A)
assert 0 <= res["score"] <= 1 and res["band"] in ("High", "Medium", "Low")
# 5. anjaan category crash nahi karti
assert score_order({**inp, "main_category_grp": "kuch_naya"}, A)["band"] in ("High", "Medium", "Low")
# 6. track record maujood hai aur High band Low band se zyada late hota hai (valid par)
hi, lo = band_track_record(A, "High"), band_track_record(A, "Low")
assert hi["valid"]["late_pct"] > lo["valid"]["late_pct"]
print("ALL SMOKE TESTS PASSED | default order:", res)
