"""Scoring logic (Streamlit se alag rakha gaya, taaki Foundry/GitHub-Models chatbot bhi yahi code tool ki tarah use kare).

Kaam: user ke raw inputs -> model ki 17 features -> risk score -> High/Medium/Low band.
Ye code 07_export_app_assets.ipynb ke `build_row` se bilkul same hisaab karta hai (wahan consistency check pass hua tha).
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

CAT = ["main_category_grp", "customer_state", "seller_state", "main_payment_type"]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def load_assets(asset_dir):
    """app_assets folder se model aur chhoti tables padho."""
    d = Path(asset_dir)
    cfg = json.loads((d / "app_config.json").read_text())
    art = joblib.load(d / "hgb_late_model_v2.joblib")
    zip_df = pd.read_csv(d / "zip_loc.csv")
    zip_loc = {int(z): (float(a), float(b)) for z, a, b in zip(zip_df["zip"], zip_df["lat"], zip_df["lng"])}

    def rd(name):
        p = d / name
        return pd.read_csv(p) if p.exists() else None

    card_path = d / "model_card.json"
    return {
        "model": art["model"], "cols": art["columns"], "code_maps": art["code_maps"], "cfg": cfg, "zip_loc": zip_loc,
        "state_stats": rd("state_stats.csv"), "monthly_stats": rd("monthly_stats.csv"),
        "bands": rd("risk_band_track_record.csv"), "gain_valid": rd("eval_gain_valid.csv"),
        "gain_test": rd("eval_gain_test.csv"), "policy": rd("eval_policy.csv"),
        "importance": rd("feature_importance_v2.csv"),
        "card": json.loads(card_path.read_text()) if card_path.exists() else {},
    }


def haversine_km(lat1, lon1, lat2, lon2):
    """Dharti ki golai par do points ke beech seedhi doori (km)."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def zip_distance_km(zip_a, zip_b, zip_loc):
    """Do zip prefix (5 digit) se doori. Zip table mein na mile to NaN."""
    try:
        a, b = zip_loc[int(str(zip_a).strip())], zip_loc[int(str(zip_b).strip())]
    except (KeyError, ValueError):
        return float("nan")
    return haversine_km(a[0], a[1], b[0], b[1])


def validate_inputs(inp):
    """Galat inputs ki list (khaali list = sab theek)."""
    errs = []
    if not inp["price"] > 0:
        errs.append("Price must be greater than 0.")
    if inp["freight"] < 0:
        errs.append("Freight cannot be negative.")
    if not inp["estimated_days"] >= 1:
        errs.append("Estimated days must be at least 1.")
    if not 0 <= inp["hour"] <= 23:
        errs.append("Hour must be between 0 and 23.")
    if not 0 <= inp["dow"] <= 6:
        errs.append("Day must be between 0 (Monday) and 6 (Sunday).")
    if inp["distance_km"] is None or (isinstance(inp["distance_km"], float) and math.isnan(inp["distance_km"])):
        errs.append("Distance could not be determined: the zip prefix is not in the lookup table, so please enter the kilometres manually.")
    return errs


def build_row(inp, cols, code_maps):
    """Raw inputs -> model ki features (DataFrame ki 1 row)."""
    price = inp["price"]
    row = {
        "estimated_days": inp["estimated_days"], "price_sum": price, "freight_sum": inp["freight"],
        "freight_ratio": inp["freight"] / price if price > 0 else np.nan,
        "weight_g_sum": inp["weight_g"], "n_items": inp["n_items"], "n_sellers": inp["n_sellers"],
        "same_state": (float(inp["customer_state"] == inp["seller_state"])
                       if pd.notnull(inp["customer_state"]) and pd.notnull(inp["seller_state"]) else np.nan),
        "distance_km": inp["distance_km"], "purchase_dow": inp["dow"], "purchase_hour": inp["hour"],
        "is_weekend": int(inp["dow"] >= 5), "max_installments": inp["installments"],
    }
    for c in CAT:
        row[c + "_code"] = code_maps[c].get(inp[c], np.nan)      # unknown category -> NaN
    return pd.DataFrame([row])[cols]


def score_order(inp, assets):
    """Ek order ka risk score aur band.

    score = model ka output (0 se 1). Ye asli late-hone ki probability NAHI hai (06b mein dikha, andaza zyada hota hai).
    Band = valid ke scores ke 90th/70th percentile ke hisaab se High/Medium/Low.
    """
    cfg = assets["cfg"]
    x = build_row(inp, assets["cols"], assets["code_maps"])
    score = float(assets["model"].predict_proba(x)[0, 1])
    band = "High" if score >= cfg["cut_high"] else "Medium" if score >= cfg["cut_med"] else "Low"
    return {"score": score, "band": band, "cut_high": cfg["cut_high"], "cut_med": cfg["cut_med"]}


def band_track_record(assets, band):
    """Is band ka valid/test mein asli late % (model ka track record)."""
    b = assets["bands"]
    if b is None:
        return {}
    out = {}
    for split in ("valid", "test"):
        r = b[(b["split"] == split) & (b["band"] == band)]
        if len(r):
            out[split] = {"late_pct": float(r["late_pct"].iloc[0]), "share_pct": float(r["share_of_orders_%"].iloc[0])}
    return out
