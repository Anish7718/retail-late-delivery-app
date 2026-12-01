"""
Retail Late-Delivery Risk Dashboard

Run:
    streamlit run app.py

Required files:
    app_assets/
    scoring.py
    llm_helper.py
"""

# ============================================================
# 1. PYTHON LIBRARY PATH
# ============================================================

import sys

# Load OpenAI SDK and dependencies from D drive
sys.path.insert(0, r"D:\PythonPackages")


# ============================================================
# 2. IMPORTS
# ============================================================

from pathlib import Path
import os

import pandas as pd
import streamlit as st

from scoring import (
    DAY_NAMES,
    band_track_record,
    load_assets,
    score_order,
    validate_inputs,
    zip_distance_km
)

# IMPORTANT: Keep this import AFTER sys.path.insert()
from llm_helper import explain_order_risk


# ============================================================
# 3. AZURE OPENAI CONFIGURATION
# ============================================================

# Load credentials from Streamlit secrets.
# Never hardcode API keys in this file.

try:
    for key in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT"
    ):
        if key in st.secrets:
            os.environ[key] = st.secrets[key]

except Exception:
    pass


# ============================================================
# 4. APP CONFIGURATION
# ============================================================

ASSET_DIR = Path(__file__).parent / "app_assets"

MIN_STATE_ORDERS = 200

st.set_page_config(
    page_title="Late Delivery Risk",
    page_icon="📦",
    layout="wide"
)


# ============================================================
# 5. AZURE CONNECTION DIAGNOSTICS
# ============================================================

endpoint_loaded = bool(
    os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
)

api_key_loaded = bool(
    os.getenv("AZURE_OPENAI_API_KEY", "").strip()
)

deployment_name = os.getenv(
    "AZURE_OPENAI_DEPLOYMENT",
    "gpt-5-mini"
).strip()

with st.expander(
    "🔎 Azure OpenAI connection diagnostics",
    expanded=False
):
    st.write("Endpoint loaded:", endpoint_loaded)
    st.write("API key loaded:", api_key_loaded)
    st.write("Deployment:", deployment_name or "Missing")


# ============================================================
# 6. LOAD MODEL ASSETS
# ============================================================

@st.cache_resource
def get_assets():
    return load_assets(ASSET_DIR)


try:
    A = get_assets()

except Exception as e:
    st.error(f"Could not load app_assets: {e}")

    st.info(
        "Please check that app_assets is located next to app.py "
        "and that the installed scikit-learn version matches "
        "the version used during model training."
    )

    st.stop()


cfg = A["cfg"]
choices = cfg["choices"]
defaults = cfg["defaults"]


# ============================================================
# 7. DASHBOARD HEADER
# ============================================================

st.title("📦 Late Delivery Risk Dashboard")

st.caption(
    "A model trained on the Olist retail dataset. "
    "This tool supports decision-making and is not a precise forecast. "
    "The model estimates risk using only information available "
    "at the time an order is placed."
)


# ============================================================
# 8. DASHBOARD TABS
# ============================================================

tab_calc, tab_state, tab_month, tab_model = st.tabs(
    [
        "🎯 Risk calculator",
        "🗺️ State view",
        "📈 Monthly trend",
        "🧪 Model quality"
    ]
)


def pick(options, preferred):
    """Select preferred dropdown value, otherwise first available."""
    return options.index(preferred) if preferred in options else 0


# ============================================================
# TAB 1: RISK CALCULATOR
# ============================================================

with tab_calc:

    st.subheader("Assess the risk of a single order")

    # --------------------------------------------------------
    # Customer, seller and product information
    # --------------------------------------------------------

    c1, c2, c3 = st.columns(3)

    customer_state = c1.selectbox(
        "Customer state",
        choices["customer_state"],
        index=pick(choices["customer_state"], "SP")
    )

    seller_state = c2.selectbox(
        "Seller state",
        choices["seller_state"],
        index=pick(choices["seller_state"], "SP")
    )

    category = c3.selectbox(
        "Product category",
        choices["main_category_grp"],
        index=pick(
            choices["main_category_grp"],
            "bed_bath_table"
        )
    )

    # --------------------------------------------------------
    # Payment and delivery information
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    payment = c1.selectbox(
        "Payment type",
        choices["main_payment_type"],
        index=pick(
            choices["main_payment_type"],
            "credit_card"
        )
    )

    installments = c2.number_input(
        "Installments",
        0,
        24,
        int(defaults["installments"])
    )

    estimated_days = c3.number_input(
        "Estimated delivery (days)",
        1,
        150,
        int(defaults["estimated_days"])
    )

    n_items = c4.number_input(
        "Items",
        1,
        30,
        int(defaults["n_items"])
    )

    # --------------------------------------------------------
    # Price, freight, weight and seller count
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    price = c1.number_input(
        "Price (total)",
        1.0,
        10000.0,
        float(defaults["price"]),
        step=5.0
    )

    freight = c2.number_input(
        "Freight",
        0.0,
        1000.0,
        float(defaults["freight"]),
        step=1.0
    )

    weight_g = c3.number_input(
        "Weight (grams)",
        1.0,
        50000.0,
        float(defaults["weight_g"]),
        step=50.0
    )

    n_sellers = c4.number_input(
        "Sellers",
        1,
        10,
        int(defaults["n_sellers"])
    )

    # --------------------------------------------------------
    # Purchase date and time
    # --------------------------------------------------------

    c1, c2 = st.columns(2)

    day_name = c1.selectbox(
        "Purchase day",
        DAY_NAMES,
        index=1
    )

    hour = c2.slider(
        "Purchase hour",
        0,
        23,
        14
    )

    # --------------------------------------------------------
    # Customer-to-seller distance
    # --------------------------------------------------------

    st.markdown("**Distance (customer to seller)**")

    mode = st.radio(
        "How should the distance be determined?",
        [
            "Calculate from zip prefixes",
            "Enter kilometres manually"
        ],
        horizontal=True
    )

    if mode == "Calculate from zip prefixes":

        z1, z2 = st.columns(2)

        zc = z1.text_input(
            "Customer zip prefix (5 digits)",
            "01046"
        )

        zs = z2.text_input(
            "Seller zip prefix (5 digits)",
            "13023"
        )

        distance_km = zip_distance_km(
            zc,
            zs,
            A["zip_loc"]
        )

        if pd.notna(distance_km):
            st.caption(f"Distance: {distance_km:,.0f} km")

    else:

        distance_km = st.number_input(
            "Distance (km)",
            0.0,
            5000.0,
            float(defaults["distance_km"]),
            step=10.0
        )

    # --------------------------------------------------------
    # Prepare model input
    # --------------------------------------------------------

    inp = {
        "customer_state": customer_state,
        "seller_state": seller_state,
        "main_category_grp": category,
        "main_payment_type": payment,
        "installments": installments,
        "estimated_days": estimated_days,
        "n_items": n_items,
        "price": price,
        "freight": freight,
        "weight_g": weight_g,
        "n_sellers": n_sellers,
        "dow": DAY_NAMES.index(day_name),
        "hour": hour,
        "distance_km": distance_km
    }

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    errs = validate_inputs(inp)

    if errs:

        for error in errs:
            st.warning(error)

    else:

        # ----------------------------------------------------
        # Generate ML prediction
        # ----------------------------------------------------

        res = score_order(inp, A)

        track = band_track_record(
            A,
            res["band"]
        )

        st.divider()

        left, right = st.columns([1, 2])

        # ----------------------------------------------------
        # Risk score and band
        # ----------------------------------------------------

        with left:

            st.metric(
                "Risk band",
                res["band"]
            )

            st.metric(
                "Model score",
                f"{res['score']:.3f}"
            )

            st.caption(
                f"Band cut-offs: High ≥ {res['cut_high']:.3f}, "
                f"Medium ≥ {res['cut_med']:.3f}"
            )

        # ----------------------------------------------------
        # Risk message and AI explanation
        # ----------------------------------------------------

        with right:

            msg = {
                "High": "This order has a high risk of late delivery.",
                "Medium": "This order has a moderate risk of late delivery.",
                "Low": "This order has a low risk of late delivery."
            }[res["band"]]

            {
                "High": st.error,
                "Medium": st.warning,
                "Low": st.success
            }[res["band"]](msg)

            # =================================================
            # GPT-5-MINI AI EXPLANATION
            # =================================================

            st.markdown("### 🤖 AI Risk Explanation")

            if st.button(
                "Explain Risk using AI",
                key="ai_explanation_button"
            ):

                # Information available to the explanation model
                order_context = {
                    "customer_state": customer_state,
                    "seller_state": seller_state,
                    "product_category": category,
                    "payment_type": payment,
                    "estimated_days": estimated_days,
                    "price": price,
                    "freight": freight,
                    "weight_g": weight_g,
                    "items": n_items,
                    "sellers": n_sellers,
                    "distance_km": distance_km,
                    "purchase_day": day_name,
                    "purchase_hour": hour,
                    "installments": installments
                }

                with st.spinner(
                    "GPT-5-mini is generating an explanation..."
                ):

                    # Convert dictionary into list of tuples.
                    # llm_helper.py expects factors as tuples.

                    explanation_factors = [
                        (name, str(value))
                        for name, value in order_context.items()
                    ]

                    text, source = explain_order_risk(
                        res["score"],
                        res["band"],
                        explanation_factors
                    )

                st.write(text)

                st.caption(
                    f"Response source: {source}"
                )

            # ------------------------------------------------
            # Historical performance of risk band
            # ------------------------------------------------

            if track:

                st.markdown(
                    "**Track record of this band (observed outcomes):**"
                )

                rows = [
                    {
                        "Dataset": {
                            "valid": "Validation",
                            "test": "Test"
                        }.get(k, k),

                        "Observed late rate in this band":
                            f"{v['late_pct']:.1f}%",

                        "Share of orders in this band":
                            f"{v['share_pct']:.1f}%"

                    }
                    for k, v in track.items()
                ]

                st.dataframe(
                    pd.DataFrame(rows),
                    hide_index=True
                )

            st.caption(
                "The score is not a true probability. "
                "The band expresses relative risk ranking only. "
                "It is decision support, not a guaranteed forecast."
            )

        # ----------------------------------------------------
        # Global feature importance
        # ----------------------------------------------------

        if A["importance"] is not None:

            with st.expander(
                "Most influential features for the model overall"
            ):

                st.dataframe(
                    A["importance"].head(8),
                    hide_index=True
                )


# ============================================================
# TAB 2: STATE VIEW
# ============================================================

with tab_state:

    st.subheader("Late delivery by state")

    ss = A["state_stats"]

    if ss is None:

        st.info("state_stats.csv was not found.")

    else:

        ss = ss[
            ss["delivered_orders"] >= MIN_STATE_ORDERS
        ].sort_values(
            "late_pct",
            ascending=False
        )

        if ss.empty:

            st.info(
                "No states meet the minimum delivered-order threshold."
            )

        else:

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "States (200+ orders)",
                len(ss)
            )

            c2.metric(
                "Highest late rate",
                f"{ss.iloc[0]['customer_state']} "
                f"({ss.iloc[0]['late_pct']:.1f}%)"
            )

            c3.metric(
                "Lowest late rate",
                f"{ss.iloc[-1]['customer_state']} "
                f"({ss.iloc[-1]['late_pct']:.1f}%)"
            )

            st.bar_chart(
                ss.set_index("customer_state")["late_pct"],
                height=340
            )

            st.caption(
                "Late rate = share of delivered orders "
                "that arrived after the estimated delivery date."
            )

            st.dataframe(
                ss.rename(
                    columns={
                        "customer_state": "State",
                        "delivered_orders": "Delivered orders",
                        "late_pct": "Late rate (%)",
                        "avg_delivery_days": "Average delivery days"
                    }
                ),
                hide_index=True
            )


# ============================================================
# TAB 3: MONTHLY TREND
# ============================================================

with tab_month:

    st.subheader("Monthly trend")

    ms = A["monthly_stats"]

    if ms is None:

        st.info("monthly_stats.csv was not found.")

    else:

        ms = ms.set_index("purchase_month")

        c1, c2 = st.columns(2)

        c1.markdown("**Delivered orders**")

        c1.line_chart(
            ms["delivered_orders"],
            height=260
        )

        c2.markdown("**Late rate (%)**")

        c2.line_chart(
            ms["late_pct"],
            height=260
        )

        st.info(
            "The late rate varies across months. "
            "This variation cannot be fully explained using "
            "information available when an order is placed, "
            "which limits the model's predictive accuracy."
        )


# ============================================================
# TAB 4: MODEL QUALITY
# ============================================================

with tab_model:

    st.subheader("How good is the model?")

    card = A["card"]

    if card:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Validation AUC",
            card.get("valid_auc")
        )

        c2.metric(
            "Test AUC",
            card.get("test_auc")
        )

        c3.metric(
            "Top-10% lift (validation)",
            card.get("top10_lift_valid")
        )

        c4.metric(
            "Top-10% lift (test)",
            card.get("top10_lift_test")
        )

        st.caption(
            "AUC: 0.5 = chance level, 1.0 = perfect ranking. "
            "Lift: late rate among the riskiest 10% of orders "
            "divided by the overall late rate."
        )

    # --------------------------------------------------------
    # Cumulative gain chart
    # --------------------------------------------------------

    gv = A["gain_valid"]
    gt = A["gain_test"]

    if gv is not None and gt is not None:

        g = pd.DataFrame(
            {
                "Validation": gv["cum_recall_pct"].values,
                "Test": gt["cum_recall_pct"].values
            },
            index=[
                int(x) * 10
                for x in gv["decile"]
            ]
        )

        g.index.name = "% of orders flagged (riskiest first)"

        st.markdown(
            "**Cumulative gain: share of late orders captured**"
        )

        st.line_chart(
            g,
            height=300
        )

    # --------------------------------------------------------
    # Flagging policy
    # --------------------------------------------------------

    if A["policy"] is not None:

        st.markdown(
            "**Flagging the top X% of orders**"
        )

        st.dataframe(
            A["policy"],
            hide_index=True
        )

    # --------------------------------------------------------
    # Model limitations
    # --------------------------------------------------------

    if card and card.get("limitations"):

        st.markdown("**Limitations**")

        for item in card["limitations"]:

            st.markdown(f"- {item}")
