"""
llm_helper.py - Safe GPT-5-mini helper for Late Delivery Risk Dashboard.

Features:
1. Uses Azure OpenAI GPT-5-mini.
2. Reads credentials from environment variables.
3. Supports dictionary and list-of-tuples inputs.
4. Provides rule-based fallback if GPT fails.
5. Never exposes API keys in application output.
"""

import os


# ============================================================
# 1. DEFAULT CONFIGURATION
# ============================================================

DEFAULT_DEPLOYMENT = "gpt-5-mini"


# ============================================================
# 2. NORMALIZE INPUT FACTORS
# ============================================================

def normalize_factors(factors):
    """
    Convert dictionary or list-of-tuples into a common list format.

    Supported inputs:

    Dictionary:
        {
            "estimated_days": 3,
            "freight": 16.74
        }

    List of tuples:
        [
            ("estimated_days", "3 days"),
            ("freight", "16.74")
        ]
    """

    if not factors:
        return []

    if isinstance(factors, dict):
        factor_items = list(factors.items())

    elif isinstance(factors, (list, tuple)):
        factor_items = list(factors)

    else:
        return []

    normalized = []

    for item in factor_items:

        if isinstance(item, (list, tuple)) and len(item) >= 2:

            name = str(item[0])
            value = str(item[1])

            normalized.append((name, value))

    return normalized


# ============================================================
# 3. CREATE AZURE OPENAI CLIENT
# ============================================================

def _make_client():
    """
    Create Azure OpenAI client using environment variables.

    Returns None if credentials are missing.
    """

    endpoint = os.getenv(
        "AZURE_OPENAI_ENDPOINT", ""
    ).strip()

    key = os.getenv(
        "AZURE_OPENAI_API_KEY", ""
    ).strip()

    if not endpoint or not key:
        return None

    try:

        from openai import OpenAI

        # Add Azure OpenAI v1 API path if missing
        if not endpoint.rstrip("/").endswith("/openai/v1"):

            endpoint = (
                endpoint.rstrip("/") + "/openai/v1/"
            )

        client = OpenAI(
            base_url=endpoint,
            api_key=key,
            timeout=30.0,
            max_retries=1
        )

        return client

    except Exception:
        return None


# ============================================================
# 4. RULE-BASED FALLBACK
# ============================================================

def rule_based_explanation(score, band, factors):
    """
    Generate an explanation without using GPT.

    Works with both dictionaries and lists of tuples.
    """

    factors = normalize_factors(factors)

    lines = [
        f"This order has a **{band.lower()}** risk "
        f"of late delivery (model score {score:.2f})."
    ]

    if factors:

        lines.append(
            "Order information considered:"
        )

        for name, value in factors[:3]:

            lines.append(
                f"- {name}: {value}"
            )

    lines.append(
        "This is a decision-support estimate based on "
        "information available when the order is placed, "
        "not a guaranteed prediction."
    )

    return "\n".join(lines)


# ============================================================
# 5. CALL GPT-5-MINI
# ============================================================

def ask_llm(
    system_prompt,
    user_prompt,
    client=None,
    deployment=None,
    max_output_tokens=800
):
    """
    Send the prompt to Azure OpenAI GPT-5-mini.

    Returns:
        (response_text, source)
    """

    if client is None:

        client = _make_client()

    if client is None:

        return None, "not-configured"

    deployment = (
        deployment
        or os.getenv(
            "AZURE_OPENAI_DEPLOYMENT",
            DEFAULT_DEPLOYMENT
        )
    )

    try:

        response = client.responses.create(

            model=deployment,

            instructions=system_prompt,

            input=user_prompt,

            max_output_tokens=max_output_tokens
        )

        answer = (
            getattr(response, "output_text", "") or ""
        ).strip()

        if not answer:

            return None, "error:empty-response"

        return answer, "llm"

    except Exception as e:

        return None, f"error:{type(e).__name__}"


# ============================================================
# 6. MAIN ORDER RISK EXPLANATION FUNCTION
# ============================================================

def explain_order_risk(
    score,
    band,
    factors,
    client=None,
    deployment=None
):
    """
    Main function called by app.py.

    Accepts:
        score: ML model score
        band: High / Medium / Low
        factors: Dictionary or list of tuples

    Returns:
        (explanation_text, source)
    """

    # Normalize dictionary/list input
    factor_items = normalize_factors(factors)

    # Prepare facts for GPT
    facts = "; ".join(
        f"{name}: {value}"
        for name, value in factor_items[:5]
    )

    if not facts:
        facts = "No additional order information provided."

    # System instructions
    system_prompt = (
        "You explain late-delivery risk for an e-commerce order "
        "to a business user. "

        "Use only the supplied information. "

        "Do not invent numbers or claim that a feature caused "
        "the prediction. "

        "Do not interpret the model score as a calibrated "
        "probability. "

        "Explain the risk band in simple language. "

        "Keep the answer within four short sentences. "

        "Mention that this is decision support, not a "
        "guaranteed forecast."
    )

    # User prompt
    user_prompt = (
        f"Risk band: {band}\n"
        f"Model score: {score:.2f}\n"
        f"Order information: {facts}\n\n"
        "Explain this order's late-delivery risk."
    )

    # Call GPT
    text, source = ask_llm(

        system_prompt=system_prompt,

        user_prompt=user_prompt,

        client=client,

        deployment=deployment,

        max_output_tokens=800
    )

    # Successful GPT response
    if text:

        return text, "llm"

    # GPT unavailable: use fallback
    fallback_text = rule_based_explanation(
        score,
        band,
        factor_items
    )

    return fallback_text, f"fallback ({source})"
