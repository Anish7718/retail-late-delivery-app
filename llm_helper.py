"""
llm_helper.py  -  safe GPT-5-mini helper for the Late Delivery Risk Dashboard.

Rules this file follows:
  * Model name, endpoint and key come from environment variables (never from code).
  * If the LLM is missing, slow, blocked or errors out, the app still works:
    it falls back to a rule-based explanation.
  * Uses the Azure OpenAI v1 API through the plain `openai` package.

Environment variables (set them in Streamlit secrets / your shell, NOT in GitHub):
  AZURE_OPENAI_ENDPOINT    e.g. https://retail-foundry-2-resource.openai.azure.com/openai/v1/
                           (copy the exact one from the Foundry "Continue in code" panel)
  AZURE_OPENAI_API_KEY     your key
  AZURE_OPENAI_DEPLOYMENT  deployment name, default "gpt-5-mini"
"""
import os

DEFAULT_DEPLOYMENT = "gpt-5-mini"


def _make_client():
    """Create the OpenAI client for the Azure v1 endpoint, or return None if not configured."""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    if not endpoint or not key:
        return None
    from openai import OpenAI          # imported lazily so the app starts even without the package
    if not endpoint.rstrip("/").endswith("/openai/v1"):
        endpoint = endpoint.rstrip("/") + "/openai/v1/"
    return OpenAI(base_url=endpoint, api_key=key, timeout=30.0, max_retries=1)


def rule_based_explanation(score, band, factors):
    """No-LLM fallback. `factors` = list of (feature_name, plain_text_reason)."""
    lines = [f"This order has a **{band.lower()}** risk of late delivery (model score {score:.2f})."]
    if factors:
        lines.append("Main things pushing the risk:")
        lines += [f"- {name}: {why}" for name, why in factors[:3]]
    lines.append("This is a decision-support estimate based only on information known when the order is placed.")
    return "\n".join(lines)


def ask_llm(system_prompt, user_prompt, client=None, deployment=None, max_output_tokens=800):
    """Return (text, source). source is 'llm' or 'error:<reason>' / 'not-configured'."""
    client = client if client is not None else _make_client()
    if client is None:
        return None, "not-configured"
    deployment = deployment or os.getenv("AZURE_OPENAI_DEPLOYMENT", DEFAULT_DEPLOYMENT)
    try:
        resp = client.responses.create(
            model=deployment,                      # deployment NAME, not the model family
            instructions=system_prompt,
            input=user_prompt,
            max_output_tokens=max_output_tokens,   # gpt-5 is a reasoning model: keep some headroom
        )
        text = (getattr(resp, "output_text", "") or "").strip()
        if not text:
            return None, "error:empty-response"
        return text, "llm"
    except Exception as e:                         # network, quota, 404 deployment, content filter ...
        return None, f"error:{type(e).__name__}"


def explain_order_risk(score, band, factors, client=None, deployment=None):
    """Main function the dashboard calls. Always returns (text, source)."""
    facts = "; ".join(f"{n}: {w}" for n, w in factors[:5]) or "no factor details"
    text, src = ask_llm(
        system_prompt=("You explain late-delivery risk for an e-commerce order to a business user. "
                       "Use only the facts given. Do not invent numbers. Max 4 short sentences. "
                       "Do not claim certainty; this is an estimate."),
        user_prompt=f"Risk band: {band}. Model score: {score:.2f}. Key factors: {facts}.",
        client=client, deployment=deployment)
    if text:
        return text, "llm"
    return rule_based_explanation(score, band, factors), f"fallback ({src})"
