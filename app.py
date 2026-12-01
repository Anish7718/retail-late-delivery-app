"""Retail Late-Delivery Risk Dashboard (Streamlit).

Run with:   streamlit run app.py
Requires:   an app_assets/ folder next to this file (output of 07_export_app_assets.ipynb).
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from scoring import DAY_NAMES, band_track_record, load_assets, score_order, validate_inputs, zip_distance_km

ASSET_DIR = Path(__file__).parent / "app_assets"
MIN_STATE_ORDERS = 200          # states shown in the chart must have at least this many delivered orders

st.set_page_config(page_title="Late Delivery Risk", page_icon="📦", layout="wide")


@st.cache_resource
def get_assets():
    return load_assets(ASSET_DIR)


try:
    A = get_assets()
except Exception as e:                                   # app_assets na mile ya model load na ho
    st.error(f"Could not load app_assets: {e}")
    st.info("Please check that the app_assets folder is located next to this file and that the scikit-learn version in requirements.txt matches the version used to train the model.")
    st.stop()

cfg, choices, defaults = A["cfg"], A["cfg"]["choices"], A["cfg"]["defaults"]

st.title("📦 Late Delivery Risk Dashboard")
st.caption("A model trained on the Olist retail dataset. This tool supports decision-making and is not a precise forecast. "
           "The model estimates risk using only information available at the time an order is placed.")

tab_calc, tab_state, tab_month, tab_model = st.tabs(["🎯 Risk calculator", "🗺️ State view", "📈 Monthly trend", "🧪 Model quality"])


def pick(options, preferred):
    return options.index(preferred) if preferred in options else 0


# ------------------------------------------------------------------ Tab 1: calculator
with tab_calc:
    st.subheader("Assess the risk of a single order")
    c1, c2, c3 = st.columns(3)
    customer_state = c1.selectbox("Customer state", choices["customer_state"], index=pick(choices["customer_state"], "SP"))
    seller_state = c2.selectbox("Seller state", choices["seller_state"], index=pick(choices["seller_state"], "SP"))
    category = c3.selectbox("Product category", choices["main_category_grp"], index=pick(choices["main_category_grp"], "bed_bath_table"))

    c1, c2, c3, c4 = st.columns(4)
    payment = c1.selectbox("Payment type", choices["main_payment_type"], index=pick(choices["main_payment_type"], "credit_card"))
    installments = c2.number_input("Installments", 0, 24, int(defaults["installments"]))
    estimated_days = c3.number_input("Estimated delivery (days)", 1, 150, int(defaults["estimated_days"]))
    n_items = c4.number_input("Items", 1, 30, int(defaults["n_items"]))

    c1, c2, c3, c4 = st.columns(4)
    price = c1.number_input("Price (total)", 1.0, 10000.0, float(defaults["price"]), step=5.0)
    freight = c2.number_input("Freight", 0.0, 1000.0, float(defaults["freight"]), step=1.0)
    weight_g = c3.number_input("Weight (grams)", 1.0, 50000.0, float(defaults["weight_g"]), step=50.0)
    n_sellers = c4.number_input("Sellers", 1, 10, int(defaults["n_sellers"]))

    c1, c2 = st.columns(2)
    day_name = c1.selectbox("Purchase day", DAY_NAMES, index=1)
    hour = c2.slider("Purchase hour", 0, 23, 14)

    st.markdown("**Distance (customer to seller)**")
    mode = st.radio("How should the distance be determined?", ["Calculate from zip prefixes", "Enter kilometres manually"], horizontal=True)
    if mode == "Calculate from zip prefixes":
        z1, z2 = st.columns(2)
        zc = z1.text_input("Customer zip prefix (5 digits)", "01046")
        zs = z2.text_input("Seller zip prefix (5 digits)", "13023")
        distance_km = zip_distance_km(zc, zs, A["zip_loc"])
        if distance_km == distance_km:                       # NaN check
            st.caption(f"Distance: {distance_km:,.0f} km")
    else:
        distance_km = st.number_input("Distance (km)", 0.0, 5000.0, float(defaults["distance_km"]), step=10.0)

    inp = {"customer_state": customer_state, "seller_state": seller_state, "main_category_grp": category,
           "main_payment_type": payment, "installments": installments, "estimated_days": estimated_days,
           "n_items": n_items, "price": price, "freight": freight, "weight_g": weight_g, "n_sellers": n_sellers,
           "dow": DAY_NAMES.index(day_name), "hour": hour, "distance_km": distance_km}

    errs = validate_inputs(inp)
    if errs:
        for e in errs:
            st.warning(e)
    else:
        res = score_order(inp, A)
        track = band_track_record(A, res["band"])
        st.divider()
        left, right = st.columns([1, 2])
        with left:
            st.metric("Risk band", res["band"])
            st.metric("Model score", f"{res['score']:.3f}")
            st.caption(f"Band cut-offs: High ≥ {res['cut_high']:.3f}, Medium ≥ {res['cut_med']:.3f}")
        with right:
            msg = {"High": "This order has a **high** risk of late delivery.",
                   "Medium": "This order has a **moderate** risk of late delivery.",
                   "Low": "This order has a **low** risk of late delivery."}[res["band"]]
            {"High": st.error, "Medium": st.warning, "Low": st.success}[res["band"]](msg)
            if track:
                st.markdown("**Track record of this band (observed outcomes):**")
                rows = [{"Dataset": {"valid": "Validation", "test": "Test"}.get(k, k),
                         "Observed late rate in this band": f"{v['late_pct']:.1f}%",
                         "Share of orders in this band": f"{v['share_pct']:.1f}%"} for k, v in track.items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.caption("The score is not a true probability (the model overestimates the late rate). The band expresses ranking only: "
                       "orders in the High band are late considerably more often than orders in the Low band.")

    if A["importance"] is not None:
        with st.expander("Most influential features for the model overall (not for this specific order)"):
            st.dataframe(A["importance"].head(8), hide_index=True)

# ------------------------------------------------------------------ Tab 2: state view
with tab_state:
    st.subheader("Late delivery by state")
    ss = A["state_stats"]
    if ss is None:
        st.info("state_stats.csv was not found.")
    else:
        ss = ss[ss["delivered_orders"] >= MIN_STATE_ORDERS].sort_values("late_pct", ascending=False)
        c1, c2, c3 = st.columns(3)
        c1.metric("States (200+ orders)", len(ss))
        c2.metric("Highest late rate", f"{ss.iloc[0]['customer_state']} ({ss.iloc[0]['late_pct']:.1f}%)")
        c3.metric("Lowest late rate", f"{ss.iloc[-1]['customer_state']} ({ss.iloc[-1]['late_pct']:.1f}%)")
        st.bar_chart(ss.set_index("customer_state")["late_pct"], height=340)
        st.caption("Late rate = share of delivered orders that arrived after the estimated delivery date.")
        st.dataframe(ss.rename(columns={"customer_state": "State", "delivered_orders": "Delivered orders",
                                        "late_pct": "Late rate (%)", "avg_delivery_days": "Average delivery days"}),
                     hide_index=True)

# ------------------------------------------------------------------ Tab 3: monthly
with tab_month:
    st.subheader("Monthly trend")
    ms = A["monthly_stats"]
    if ms is None:
        st.info("monthly_stats.csv was not found.")
    else:
        ms = ms.set_index("purchase_month")
        c1, c2 = st.columns(2)
        c1.markdown("**Delivered orders**"); c1.line_chart(ms["delivered_orders"], height=260)
        c2.markdown("**Late rate (%)**");           c2.line_chart(ms["late_pct"], height=260)
        st.info("The late rate varies widely from month to month (from about 1% to 21%). "
                "This variation cannot be fully explained by information available when an order is placed, which limits the model's accuracy.")

# ------------------------------------------------------------------ Tab 4: model quality
with tab_model:
    st.subheader("How good is the model?")
    card = A["card"]
    if card:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Validation AUC", card.get("valid_auc"))
        c2.metric("Test AUC", card.get("test_auc"))
        c3.metric("Top-10% lift (validation)", card.get("top10_lift_valid"))
        c4.metric("Top-10% lift (test)", card.get("top10_lift_test"))
        st.caption("AUC: 0.5 = chance level, 1.0 = perfect ranking. Lift: late rate among the riskiest 10% of orders divided by the overall late rate.")
    gv, gt = A["gain_valid"], A["gain_test"]
    if gv is not None and gt is not None:
        g = pd.DataFrame({"Validation": gv["cum_recall_pct"].values, "Test": gt["cum_recall_pct"].values},
                         index=[int(x) * 10 for x in gv["decile"]])
        g.index.name = "% of orders flagged (riskiest first)"
        st.markdown("**Cumulative gain: share of late orders captured**")
        st.line_chart(g, height=300)
    if A["policy"] is not None:
        st.markdown("**Flagging the top X% of orders**")
        st.dataframe(A["policy"], hide_index=True)
    if card.get("limitations"):
        st.markdown("**Limitations**")
        for item in card["limitations"]:
            st.markdown(f"- {item}")
