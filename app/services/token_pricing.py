"""Centralized, model-aware token normalization and USD cost calculation service."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Dict, List, Optional

# Effective cutover when Gemini 3.8 Flash moves from introductory to standard Paid Tier pricing.
GEMINI_38_FLASH_CUTOVER_UTC = datetime(2027, 1, 1, 0, 0, 0, tzinfo=UTC)

# Official Gemini Developer API Paid Tier Live STS rates (USD per 1,000,000 tokens)
LIVE_MODEL_RATES: Dict[str, Dict[str, float]] = {
    "gemini-3.8-live": {
        "text_input": 0.75,
        "cached_text_input": 0.75,
        "audio_input": 3.00,
        "cached_audio_input": 3.00,
        "audio_output": 12.00,
        "text_output": 4.50,
    },
    "gemini-3.8-live-extended-thinking": {
        "text_input": 0.75,
        "cached_text_input": 0.75,
        "audio_input": 3.00,
        "cached_audio_input": 3.00,
        "audio_output": 12.00,
        "text_output": 4.50,
    },
    "gemini-3.1-flash-live-preview": {
        "text_input": 0.75,
        "cached_text_input": 0.75,
        "audio_input": 3.00,
        "cached_audio_input": 3.00,
        "audio_output": 12.00,
        "text_output": 4.50,
    },
}

# Pre-2027-01-01 introductory rates (kept as QA_MODEL_RATES for backward compatibility)
QA_MODEL_RATES: Dict[str, Dict[str, float]] = {
    "gemini-4-hydrogen": {
        "input": 1.50,
        "cached_input": 0.075,
        "output": 7.50,
    },
    "gemini-3.8-flash": {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 3.75,
    },
}

GEMINI_TEXT_RATES: Dict[str, Dict[str, float]] = {
    "gemini-4-hydrogen": {
        "input": 1.50,
        "cached_input": 0.075,
        "output": 7.50,
    },
    "gemini-3.8-flash": {
        "input": 0.75,
        "cached_input": 0.075,
        "output": 3.75,
    },
    "gemini-3.5-flash-lite": {
        "input": 0.30,
        "cached_input": 0.03,
        "output": 2.50,
    },
    "gemini-decision-1": {
        "input": 0.10,
        "cached_input": 0.10,
        "output": 0.0,
    },
}

GEMINI_38_FLASH_STANDARD_RATES: Dict[str, float] = {
    "input": 1.50,
    "cached_input": 0.15,
    "output": 7.50,
}

CLAUDE_RATES: Dict[str, Dict[str, Dict[str, float]]] = {
    "claude-haiku-5-5": {
        "standard": {
            "input": 0.10,
            "cache_write_5m": 0.125,
            "cache_write_1h": 0.20,
            "cache_read": 0.01,
            "output": 0.50,
        },
        "long": {
            "input": 0.50,
            "cache_write_5m": 0.625,
            "cache_write_1h": 1.00,
            "cache_read": 0.05,
            "output": 2.50,
        },
    },
}

STT_RATES: Dict[str, Dict[str, float]] = {
    "gemini-3.5-transcribe-live": {
        "audio_input": 3.50,
        "text_output": 21.00,
        "fallback_tokens_per_sec": 25.0,
    },
}


def _safe_int(val: Any) -> int:
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def _safe_float(val: Any) -> float:
    try:
        return max(0.0, float(val or 0.0))
    except (TypeError, ValueError):
        return 0.0


def parse_utc_timestamp(ts: Optional[str]) -> datetime:
    """Parses an ISO-8601 timestamp into UTC, defaulting to current UTC time."""
    if not ts or not isinstance(ts, str):
        return datetime.now(UTC)
    try:
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return dt.astimezone(UTC)
    except Exception:
        return datetime.now(UTC)


_MODEL_ALIASES: Dict[str, str] = {
    "gemini-4h": "gemini-4-hydrogen",
    "gemini-hydrogen": "gemini-4-hydrogen",
    "gemini-38-flash": "gemini-3.8-flash",
    "gemini-35-flash-lite": "gemini-3.5-flash-lite",
    "gemini-35-lite": "gemini-3.5-flash-lite",
    "gemini-3.5-lite": "gemini-3.5-flash-lite",
    "gemini-decision": "gemini-decision-1",
    "claude-haiku-5.5": "claude-haiku-5-5",
    "claude-haiku": "claude-haiku-5-5",
    "haiku-5-5": "claude-haiku-5-5",
}


def normalize_model_id(model_name: Optional[str], default: str) -> str:
    """Normalizes model names by stripping provider prefixes, lowercasing, and resolving aliases."""
    clean = (model_name or "").strip().lower().replace("_", "-")
    for prefix in ("models/", "google/", "anthropic/"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
    clean = _MODEL_ALIASES.get(clean, clean)
    return clean or default


def resolve_live_sts_rates(model_name: Optional[str]) -> Dict[str, float]:
    norm = normalize_model_id(model_name, "gemini-3.8-live")
    if norm in LIVE_MODEL_RATES:
        return LIVE_MODEL_RATES[norm]
    for key, rates in LIVE_MODEL_RATES.items():
        if key in norm or norm in key:
            return rates
    return LIVE_MODEL_RATES["gemini-3.8-live"]


def resolve_gemini_text_rates(
    model_name: Optional[str],
    as_of_iso: Optional[str] = None,
) -> Dict[str, float]:
    """Resolves Gemini text/multimodal rates with dynamic 2027-01-01 cutover for gemini-3.8-flash."""
    norm = normalize_model_id(model_name, "gemini-4-hydrogen")

    is_38_flash = norm == "gemini-3.8-flash" or "3.8-flash" in norm
    if is_38_flash:
        effective_dt = parse_utc_timestamp(as_of_iso)
        if effective_dt >= GEMINI_38_FLASH_CUTOVER_UTC:
            return GEMINI_38_FLASH_STANDARD_RATES
        return GEMINI_TEXT_RATES["gemini-3.8-flash"]

    if norm in GEMINI_TEXT_RATES:
        return GEMINI_TEXT_RATES[norm]
    for key, rates in GEMINI_TEXT_RATES.items():
        if key in norm or norm in key:
            return rates
    return GEMINI_TEXT_RATES["gemini-4-hydrogen"]


def resolve_claude_rates(
    model_name: Optional[str],
    tier: str = "standard",
) -> Dict[str, float]:
    norm = normalize_model_id(model_name, "claude-haiku-5-5")
    model_tiers = CLAUDE_RATES.get(norm)
    if model_tiers is None:
        for key, tiers in CLAUDE_RATES.items():
            if key in norm or norm in key:
                model_tiers = tiers
                break
    if model_tiers is None:
        model_tiers = CLAUDE_RATES["claude-haiku-5-5"]
    return model_tiers.get(tier, model_tiers["standard"])


def resolve_stt_rates(model_name: Optional[str]) -> Dict[str, float]:
    norm = normalize_model_id(model_name, "gemini-3.5-transcribe-live")
    if norm in STT_RATES:
        return STT_RATES[norm]
    for key, rates in STT_RATES.items():
        if key in norm or norm in key:
            return rates
    return STT_RATES["gemini-3.5-transcribe-live"]


def compute_agent_usage_cost_usd(
    model_usage_items: Optional[List[Dict[str, Any]]],
    fallback_model: Optional[str] = "gemini-3.8-live",
) -> float:
    """Computes total LiveKit/Gemini Live STS voice call USD cost without double-counting modalities."""
    if not isinstance(model_usage_items, list) or not model_usage_items:
        return 0.0

    total_cost = 0.0
    for item in model_usage_items:
        if not isinstance(item, dict):
            continue

        rates = resolve_live_sts_rates(item.get("model") or fallback_model)

        inp_total = _safe_int(
            item.get("input_tokens")
            or item.get("prompt_tokens")
            or item.get("llm_input_tokens")
        )
        inp_audio = _safe_int(
            item.get("input_audio_tokens") or item.get("llm_input_audio_tokens")
        )
        inp_text = _safe_int(item.get("input_text_tokens"))
        if inp_text == 0 and inp_total > inp_audio:
            inp_text = max(0, inp_total - inp_audio)

        inp_cached_audio = _safe_int(item.get("input_cached_audio_tokens"))
        inp_cached_text = _safe_int(item.get("input_cached_text_tokens"))
        inp_cached_total = _safe_int(item.get("input_cached_tokens"))
        if inp_cached_total > 0 and inp_cached_audio == 0 and inp_cached_text == 0:
            inp_cached_text = min(inp_cached_total, inp_text)
            remaining_cached = max(0, inp_cached_total - inp_cached_text)
            inp_cached_audio = min(remaining_cached, inp_audio)

        uncached_audio_in = max(0, inp_audio - inp_cached_audio)
        uncached_text_in = max(0, inp_text - inp_cached_text)

        out_total = _safe_int(
            item.get("output_tokens")
            or item.get("completion_tokens")
            or item.get("llm_output_tokens")
        )
        out_audio = _safe_int(
            item.get("output_audio_tokens") or item.get("llm_output_audio_tokens")
        )
        out_text = _safe_int(item.get("output_text_tokens"))
        out_reasoning = _safe_int(
            item.get("output_reasoning_tokens") or item.get("reasoning_tokens")
        )
        if out_text == 0 and out_reasoning == 0:
            effective_text_out = max(0, out_total - out_audio)
        else:
            effective_text_out = max(out_text + out_reasoning, max(0, out_total - out_audio))

        entry_cost = (
            (uncached_text_in / 1_000_000.0) * rates["text_input"]
            + (inp_cached_text / 1_000_000.0) * rates["cached_text_input"]
            + (uncached_audio_in / 1_000_000.0) * rates["audio_input"]
            + (inp_cached_audio / 1_000_000.0) * rates["cached_audio_input"]
            + (out_audio / 1_000_000.0) * rates["audio_output"]
            + (effective_text_out / 1_000_000.0) * rates["text_output"]
        )
        total_cost += entry_cost

    return round(total_cost, 6)


def aggregate_agent_usage(
    model_usage_raw: Optional[List[Dict[str, Any]]],
    fallback_model: Optional[str] = "gemini-3.8-live",
) -> Dict[str, Any]:
    """Aggregates token metrics and computes USD cost across LiveKit STS model_usage entries."""
    totals: Dict[str, Any] = {
        "model_name": normalize_model_id(fallback_model, "gemini-3.8-live"),
        "input_tokens": 0,
        "input_cached_tokens": 0,
        "input_text_tokens": 0,
        "input_audio_tokens": 0,
        "output_tokens": 0,
        "output_text_tokens": 0,
        "output_audio_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    }
    if not isinstance(model_usage_raw, list) or not model_usage_raw:
        return totals

    first_model = None
    for item in model_usage_raw:
        if not isinstance(item, dict):
            continue
        if first_model is None and item.get("model"):
            first_model = normalize_model_id(str(item.get("model")), totals["model_name"])
        inp = _safe_int(
            item.get("input_tokens")
            or item.get("prompt_tokens")
            or item.get("llm_input_tokens")
        )
        in_cached = _safe_int(item.get("input_cached_tokens"))
        in_audio = _safe_int(
            item.get("input_audio_tokens") or item.get("llm_input_audio_tokens")
        )
        in_text = _safe_int(item.get("input_text_tokens"))
        if in_text == 0 and inp > in_audio:
            in_text = max(0, inp - in_audio)

        out = _safe_int(
            item.get("output_tokens")
            or item.get("completion_tokens")
            or item.get("llm_output_tokens")
        )
        out_audio = _safe_int(
            item.get("output_audio_tokens") or item.get("llm_output_audio_tokens")
        )
        out_reasoning = _safe_int(
            item.get("output_reasoning_tokens") or item.get("reasoning_tokens")
        )
        out_text = _safe_int(item.get("output_text_tokens"))
        if out_text == 0 and out > (out_audio + out_reasoning):
            out_text = max(0, out - out_audio - out_reasoning)

        item_total = _safe_int(item.get("total_tokens")) or (inp + out)

        totals["input_tokens"] += inp
        totals["input_cached_tokens"] += in_cached
        totals["input_text_tokens"] += in_text
        totals["input_audio_tokens"] += in_audio
        totals["output_tokens"] += out
        totals["output_text_tokens"] += out_text
        totals["output_audio_tokens"] += out_audio
        totals["reasoning_tokens"] += out_reasoning
        totals["total_tokens"] += item_total

    if first_model:
        totals["model_name"] = first_model
    totals["cost_usd"] = compute_agent_usage_cost_usd(
        model_usage_raw, fallback_model=fallback_model
    )
    return totals


def compute_qa_cost_usd(
    model_name: Optional[str],
    prompt_tokens: int,
    cached_tokens: int,
    candidates_tokens: int,
    thoughts_tokens: int,
    as_of_iso: Optional[str] = None,
) -> float:
    """Computes Gemini QA evaluation USD cost with implicit cache pricing and zero double-counting."""
    rates = resolve_gemini_text_rates(model_name, as_of_iso=as_of_iso)
    safe_prompt = max(0, int(prompt_tokens or 0))
    safe_cached = min(safe_prompt, max(0, int(cached_tokens or 0)))
    uncached_prompt = max(0, safe_prompt - safe_cached)
    total_output = max(0, int(candidates_tokens or 0)) + max(0, int(thoughts_tokens or 0))

    cost = (
        (uncached_prompt / 1_000_000.0) * rates["input"]
        + (safe_cached / 1_000_000.0) * rates["cached_input"]
        + (total_output / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


def compute_qa_stages_usage(
    stage_usages: Dict[str, Optional[Dict[str, Any]]],
    default_model: str = "gemini-4-hydrogen",
    as_of_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregates Gemini native generateContent usageMetadata across Dental QA pipeline stages."""
    effective_model = normalize_model_id(default_model, "gemini-4-hydrogen")
    stages_out: Dict[str, Dict[str, Any]] = {}

    total_prompt = 0
    total_cached = 0
    total_candidates = 0
    total_thoughts = 0
    total_cost = 0.0

    for stage_key, raw in (stage_usages or {}).items():
        if not isinstance(raw, dict) or not raw:
            continue
        stage_model = normalize_model_id(raw.get("model") or effective_model, effective_model)
        p_tok = _safe_int(raw.get("promptTokenCount") or raw.get("prompt_tokens"))
        c_cached = _safe_int(raw.get("cachedContentTokenCount") or raw.get("cached_tokens"))
        c_tok = _safe_int(raw.get("candidatesTokenCount") or raw.get("candidates_tokens"))
        t_tok = _safe_int(raw.get("thoughtsTokenCount") or raw.get("thoughts_tokens"))
        s_total = _safe_int(raw.get("totalTokenCount") or raw.get("total_tokens")) or (
            p_tok + c_tok + t_tok
        )
        s_cost = compute_qa_cost_usd(
            model_name=stage_model,
            prompt_tokens=p_tok,
            cached_tokens=c_cached,
            candidates_tokens=c_tok,
            thoughts_tokens=t_tok,
            as_of_iso=as_of_iso,
        )

        stages_out[stage_key] = {
            "model_name": stage_model,
            "prompt_tokens": p_tok,
            "cached_tokens": c_cached,
            "candidates_tokens": c_tok,
            "thoughts_tokens": t_tok,
            "total_tokens": s_total,
            "cost_usd": s_cost,
        }

        total_prompt += p_tok
        total_cached += c_cached
        total_candidates += c_tok
        total_thoughts += t_tok
        total_cost += s_cost

    return {
        "model_name": effective_model,
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "candidates_tokens": total_candidates,
        "thoughts_tokens": total_thoughts,
        "total_tokens": total_prompt + total_candidates + total_thoughts,
        "total_cost_usd": round(total_cost, 6),
        "stages": stages_out,
    }


def _compute_gemini_openai_cost_usd(
    model_name: str,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    as_of_iso: Optional[str] = None,
) -> float:
    """Computes cost for Gemini OpenAI-compatible usage where input includes cached and output includes reasoning."""
    rates = resolve_gemini_text_rates(model_name, as_of_iso=as_of_iso)
    safe_in = max(0, int(input_tokens or 0))
    safe_cached = min(safe_in, max(0, int(cached_tokens or 0)))
    uncached_in = max(0, safe_in - safe_cached)
    safe_out = max(0, int(output_tokens or 0))
    cost = (
        (uncached_in / 1_000_000.0) * rates["input"]
        + (safe_cached / 1_000_000.0) * rates["cached_input"]
        + (safe_out / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


def _compute_claude_cost_usd(
    model_name: str,
    input_tokens: int,
    cache_creation_input_tokens: int,
    cache_read_input_tokens: int,
    output_tokens: int,
    hints_emitted: int = 0,
    hints_requested: int = 0,
) -> float:
    """Computes cost for Anthropic Claude Messages API where input_tokens excludes cache tokens and output includes thinking."""
    safe_in = max(0, int(input_tokens or 0))
    safe_write = max(0, int(cache_creation_input_tokens or 0))
    safe_read = max(0, int(cache_read_input_tokens or 0))
    safe_out = max(0, int(output_tokens or 0))

    request_divisor = max(1, _safe_int(hints_emitted) or _safe_int(hints_requested) or 1)
    avg_prompt_tokens = (safe_in + safe_write + safe_read) / request_divisor
    tier = "long" if avg_prompt_tokens > 100_000 else "standard"
    rates = resolve_claude_rates(model_name, tier=tier)

    cost = (
        (safe_in / 1_000_000.0) * rates["input"]
        + (safe_write / 1_000_000.0) * rates["cache_write_5m"]
        + (safe_read / 1_000_000.0) * rates["cache_read"]
        + (safe_out / 1_000_000.0) * rates["output"]
    )
    return round(cost, 6)


def compute_live_copilot_usage(
    token_metrics: Optional[Dict[str, Any]],
    model_selection: Optional[Dict[str, Any]] = None,
    as_of_iso: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalizes SOS-Live_Agent `token_metrics` and computes exact provider-aware USD costs."""
    metrics = token_metrics if isinstance(token_metrics, dict) else {}
    selection = model_selection if isinstance(model_selection, dict) else {}

    primary_model = selection.get("primary_model")
    da_raw = (
        metrics.get("decision_alerts")
        if isinstance(metrics.get("decision_alerts"), dict)
        else None
    )
    comp_raw = (
        metrics.get("compliance_auditor")
        if isinstance(metrics.get("compliance_auditor"), dict)
        else None
    )
    compliance_model = normalize_model_id(
        selection.get("compliance_model") or "gemini-3.8-flash",
        "gemini-3.8-flash",
    )

    by_model_raw = metrics.get("by_model") if isinstance(metrics.get("by_model"), dict) else {}
    by_model_costs: Dict[str, Dict[str, Any]] = {}

    hints_requested = 0
    hints_emitted = 0
    hints_failed = 0
    hint_input_tokens = 0
    hint_cached_tokens = 0
    hint_cache_write_tokens = 0
    hint_output_tokens = 0
    hint_reasoning_tokens = 0
    hint_total_tokens = 0
    hint_cost_usd = 0.0

    for raw_model, stats in by_model_raw.items():
        if not isinstance(stats, dict):
            continue
        model_id = normalize_model_id(raw_model, raw_model)
        provider = (stats.get("provider") or "").strip().lower()
        if not provider:
            provider = "claude" if "claude" in model_id else "gemini"

        req = _safe_int(stats.get("hints_requested"))
        emitted = _safe_int(stats.get("hints_emitted"))
        failed = _safe_int(stats.get("hints_failed"))
        in_tok = _safe_int(stats.get("input_tokens"))
        out_tok = _safe_int(stats.get("output_tokens"))

        if provider == "claude":
            cache_write = _safe_int(stats.get("cache_creation_input_tokens"))
            cache_read = _safe_int(
                stats.get("cache_read_input_tokens") or stats.get("cached_tokens")
            )
            thinking = _safe_int(
                stats.get("thinking_tokens") or stats.get("reasoning_tokens")
            )
            entry_total = _safe_int(stats.get("total_tokens")) or (
                in_tok + cache_write + cache_read + out_tok
            )
            entry_cost = _compute_claude_cost_usd(
                model_name=model_id,
                input_tokens=in_tok,
                cache_creation_input_tokens=cache_write,
                cache_read_input_tokens=cache_read,
                output_tokens=out_tok,
                hints_emitted=emitted,
                hints_requested=req,
            )
            entry_cached = cache_read
            entry_reasoning = thinking
        else:
            cache_write = 0
            entry_cached = _safe_int(stats.get("cached_tokens"))
            entry_reasoning = _safe_int(stats.get("reasoning_tokens"))
            entry_total = _safe_int(stats.get("total_tokens")) or (in_tok + out_tok)
            entry_cost = _compute_gemini_openai_cost_usd(
                model_name=model_id,
                input_tokens=in_tok,
                cached_tokens=entry_cached,
                output_tokens=out_tok,
                as_of_iso=as_of_iso,
            )

        by_model_costs[model_id] = {
            **stats,
            "provider": provider,
            "cost_usd": entry_cost,
        }

        hints_requested += req
        hints_emitted += emitted
        hints_failed += failed
        hint_input_tokens += in_tok
        hint_cached_tokens += entry_cached
        hint_cache_write_tokens += cache_write
        hint_output_tokens += out_tok
        hint_reasoning_tokens += entry_reasoning
        hint_total_tokens += entry_total
        hint_cost_usd += entry_cost

    if not by_model_raw and isinstance(metrics.get("hint_totals"), dict):
        ht = metrics["hint_totals"]
        hints_requested = _safe_int(ht.get("hints_requested"))
        hints_emitted = _safe_int(ht.get("hints_emitted"))
        hints_failed = _safe_int(ht.get("hints_failed"))
        hint_input_tokens = _safe_int(ht.get("total_input_tokens"))
        hint_cached_tokens = _safe_int(ht.get("total_cached_tokens"))
        hint_output_tokens = _safe_int(ht.get("total_output_tokens"))
        hint_total_tokens = _safe_int(ht.get("total_tokens"))

    # Decision Alerts (gemini-decision-1) or Legacy Compliance Auditor (Gemini OpenAI-compatible usage)
    decision_alerts_block: Optional[Dict[str, Any]] = None
    if da_raw:
        da_model = normalize_model_id(
            da_raw.get("model") or selection.get("decision_model") or "gemini-decision-1",
            "gemini-decision-1",
        )
        da_sent = _safe_int(da_raw.get("requests_sent"))
        da_succeeded = _safe_int(da_raw.get("requests_succeeded"))
        da_failed = _safe_int(da_raw.get("requests_failed"))
        da_questions = _safe_int(da_raw.get("questions_evaluated"))
        da_in = _safe_int(da_raw.get("input_tokens"))
        da_cached = _safe_int(da_raw.get("cached_tokens"))
        da_out = _safe_int(da_raw.get("output_tokens"))
        da_total = _safe_int(da_raw.get("total_tokens")) or (da_in + da_out)
        da_avg_lat = _safe_int(da_raw.get("avg_lat"))
        da_peak_lat = _safe_int(da_raw.get("peak_lat"))
        da_min_lat = _safe_int(da_raw.get("min_lat"))
        da_modalities = (
            {str(k).lower(): _safe_int(v) for k, v in da_raw.get("input_tokens_by_modality", {}).items()}
            if isinstance(da_raw.get("input_tokens_by_modality"), dict)
            else {}
        )
        da_cost = _compute_gemini_openai_cost_usd(
            model_name=da_model,
            input_tokens=da_in,
            cached_tokens=da_cached,
            output_tokens=da_out,
            as_of_iso=as_of_iso,
        )
        decision_alerts_block = {
            "model": da_model,
            "requests_sent": da_sent,
            "requests_succeeded": da_succeeded,
            "requests_failed": da_failed,
            "questions_evaluated": da_questions,
            "input_tokens": da_in,
            "cached_tokens": da_cached,
            "input_tokens_by_modality": da_modalities,
            "output_tokens": da_out,
            "total_tokens": da_total,
            "estimated_cost_usd": da_cost,
            "cost_usd": da_cost,
            "avg_lat": da_avg_lat,
            "peak_lat": da_peak_lat,
            "min_lat": da_min_lat,
        }
        compliance_model = da_model
        comp_audits = da_succeeded or da_sent
        comp_in = da_in
        comp_cached = da_cached
        comp_out = da_out
        comp_reason = 0
        comp_total = da_total
        comp_cost = da_cost
    else:
        comp_dict = comp_raw if comp_raw is not None else {}
        comp_audits = _safe_int(comp_dict.get("audits_performed"))
        comp_in = _safe_int(comp_dict.get("input_tokens"))
        comp_cached = _safe_int(comp_dict.get("cached_tokens"))
        comp_out = _safe_int(comp_dict.get("output_tokens"))
        comp_reason = _safe_int(comp_dict.get("reasoning_tokens"))
        comp_total = _safe_int(comp_dict.get("total_tokens")) or (comp_in + comp_out)
        comp_cost = _compute_gemini_openai_cost_usd(
            model_name=compliance_model,
            input_tokens=comp_in,
            cached_tokens=comp_cached,
            output_tokens=comp_out,
            as_of_iso=as_of_iso,
        )

    # Live STT (gemini-3.5-transcribe-live)
    stt_raw = metrics.get("stt") if isinstance(metrics.get("stt"), dict) else {}
    stt_model = normalize_model_id(
        stt_raw.get("model") or "gemini-3.5-transcribe-live",
        "gemini-3.5-transcribe-live",
    )
    stt_rates = resolve_stt_rates(stt_model)
    stt_sessions = _safe_int(stt_raw.get("sessions_opened"))
    stt_events = _safe_int(stt_raw.get("usage_events_received"))
    stt_audio_sec = _safe_float(stt_raw.get("audio_seconds_streamed"))
    stt_in = _safe_int(stt_raw.get("input_tokens"))
    stt_out = _safe_int(stt_raw.get("output_tokens"))
    stt_thoughts = _safe_int(stt_raw.get("thoughts_tokens"))
    stt_total = _safe_int(stt_raw.get("total_tokens")) or (stt_in + stt_out + stt_thoughts)
    stt_fallback_applied = False
    stt_estimated_tokens = 0

    if stt_events > 0:
        stt_cost = round(
            (stt_in / 1_000_000.0) * stt_rates["audio_input"]
            + ((stt_out + stt_thoughts) / 1_000_000.0) * stt_rates["text_output"],
            6,
        )
    elif stt_audio_sec > 0:
        stt_fallback_applied = True
        stt_estimated_tokens = int(round(stt_audio_sec * stt_rates["fallback_tokens_per_sec"]))
        stt_cost = round(
            (stt_estimated_tokens / 1_000_000.0) * stt_rates["audio_input"],
            6,
        )
    else:
        stt_cost = 0.0

    hint_cost_rounded = round(hint_cost_usd, 6)
    total_live_tokens = hint_total_tokens + comp_total + stt_total
    total_live_cost = round(hint_cost_rounded + comp_cost + stt_cost, 6)

    return {
        "primary_model": normalize_model_id(primary_model, "") if primary_model else None,
        "compliance_model": compliance_model,
        "stt_model": stt_model,
        "fallback_events_count": _safe_int(metrics.get("fallback_events_count")),
        "hints": {
            "requests": hints_requested,
            "emitted": hints_emitted,
            "failed": hints_failed,
            "input_tokens": hint_input_tokens,
            "cached_tokens": hint_cached_tokens,
            "cache_write_tokens": hint_cache_write_tokens,
            "output_tokens": hint_output_tokens,
            "reasoning_tokens": hint_reasoning_tokens,
            "total_tokens": hint_total_tokens,
            "cost_usd": hint_cost_rounded,
            "by_model": by_model_costs,
        },
        "compliance": {
            "model_name": compliance_model,
            "audits_performed": comp_audits,
            "input_tokens": comp_in,
            "cached_tokens": comp_cached,
            "output_tokens": comp_out,
            "reasoning_tokens": comp_reason,
            "total_tokens": comp_total,
            "cost_usd": comp_cost,
        },
        "decision_alerts": decision_alerts_block,
        "stt": {
            "model_name": stt_model,
            "sessions_opened": stt_sessions,
            "usage_events_received": stt_events,
            "audio_seconds_streamed": round(stt_audio_sec, 2),
            "input_tokens": stt_in,
            "output_tokens": stt_out,
            "thoughts_tokens": stt_thoughts,
            "total_tokens": stt_total,
            "estimated_input_tokens": stt_estimated_tokens,
            "fallback_applied": stt_fallback_applied,
            "cost_usd": stt_cost,
        },
        "total_tokens": total_live_tokens,
        "total_cost_usd": total_live_cost,
    }
