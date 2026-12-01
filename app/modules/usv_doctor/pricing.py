"""Model-aware token cost calculation for LiveKit STS voice agents and Gemini QA evaluators.

Re-exports shared rate registries and calculators from `app.services.token_pricing`.
"""

from app.services.token_pricing import (
    LIVE_MODEL_RATES,
    QA_MODEL_RATES,
    compute_agent_usage_cost_usd,
    compute_qa_cost_usd,
    normalize_model_id as _normalize_model_id,
    resolve_gemini_text_rates as _resolve_qa_rates,
    resolve_live_sts_rates as _resolve_live_rates,
)

__all__ = [
    "LIVE_MODEL_RATES",
    "QA_MODEL_RATES",
    "compute_agent_usage_cost_usd",
    "compute_qa_cost_usd",
    "_normalize_model_id",
    "_resolve_live_rates",
    "_resolve_qa_rates",
]
