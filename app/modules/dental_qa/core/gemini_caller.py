"""
Unified, Rate-Limit Resilient Gemini API Caller for Dental QA Engine.
Features:
- Global concurrency throttling (asyncio.Semaphore) to prevent 429 burst overruns.
- Dynamic Retry-After header parsing for Google Gemini rate limits (HTTP 429).
- Exponential backoff with random jitter to prevent thundering herd retries.
- Safe extraction of non-thought candidate text.
- Standardized token usage accounting.
"""

import asyncio
import json
import logging
import random
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, Union
import httpx
from pydantic import BaseModel, ValidationError

from app.modules.dental_qa.config import settings
from app.modules.dental_qa.schemas.gemini_schema import to_gemini_schema

logger = logging.getLogger("dental_qa_engine.gemini_caller")

_gemini_semaphore: Optional[asyncio.Semaphore] = None


def get_gemini_semaphore() -> asyncio.Semaphore:
    """Returns the singleton concurrency semaphore for Gemini calls."""
    global _gemini_semaphore
    if _gemini_semaphore is None:
        concurrency = getattr(settings, "MAX_CONCURRENT_GEMINI_CALLS", 2)
        _gemini_semaphore = asyncio.Semaphore(concurrency)
    return _gemini_semaphore


def _compute_backoff_seconds(status_code: int, attempt: int, retry_after_hdr: Optional[str]) -> float:
    """Computes retry delay honoring Retry-After headers with jittered exponential backoff."""
    if retry_after_hdr:
        try:
            return float(retry_after_hdr) + random.uniform(0.5, 2.0)
        except ValueError:
            return (3.0 * (2.0 ** attempt)) + random.uniform(0.5, 2.0)
    base = 4.0 if status_code == 429 else 2.0
    return (base * (2.0 ** attempt)) + random.uniform(0.5, 2.0)


async def _execute_gemini_request_with_retries(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    stage_name: str,
    parse_response: Callable[[Dict[str, Any]], Tuple[Any, Dict[str, Any]]],
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Tuple[Any, Dict[str, Any]]:
    """Executes an HTTP POST against Gemini API with semaphore throttling and retry handling."""
    read_timeout = timeout or settings.HTTP_TIMEOUT_SECONDS
    timeout_config = httpx.Timeout(
        timeout=read_timeout,
        connect=20.0,
        read=read_timeout,
        write=30.0,
        pool=30.0,
    )

    retries = max_retries or getattr(settings, "MAX_RETRIES", 5)
    semaphore = get_gemini_semaphore()

    for attempt in range(retries):
        async with semaphore:
            try:
                async with httpx.AsyncClient(timeout=timeout_config) as client:
                    res = await client.post(url, headers=headers, json=payload)

                    if res.status_code == 200:
                        data = res.json()
                        return parse_response(data)

                    # Handle Rate Limits (429) & Server Errors (5xx)
                    if res.status_code in [429, 500, 502, 503, 504]:
                        error_detail = ""
                        try:
                            err_json = res.json()
                            error_detail = err_json.get("error", {}).get("message", res.text[:200])
                        except Exception:
                            error_detail = res.text[:200]

                        sleep_sec = _compute_backoff_seconds(
                            res.status_code,
                            attempt,
                            res.headers.get("retry-after"),
                        )
                        logger.warning(
                            f"Gemini {stage_name} returned status {res.status_code} ({error_detail}) on attempt {attempt + 1}/{retries}. "
                            f"Backing off for {sleep_sec:.1f}s before retry..."
                        )
                        await asyncio.sleep(sleep_sec)
                        continue
                    else:
                        raise RuntimeError(f"Unrecoverable error in {stage_name} (status {res.status_code}): {res.text}")

            except (httpx.RequestError, json.JSONDecodeError, ValueError, ValidationError) as e:
                err_msg = str(e) or "Socket/Read Timeout"
                logger.warning(f"{stage_name} attempt {attempt + 1} failed: {type(e).__name__}: {err_msg}")
                if attempt < retries - 1:
                    sleep_sec = (2.0 * (2.0 ** attempt)) + random.uniform(0.5, 1.5)
                    await asyncio.sleep(sleep_sec)

    raise TimeoutError(f"{stage_name} failed after {retries} retries.")


async def execute_gemini_structured_call(
    prompt: str,
    schema: Union[Type[BaseModel], dict],
    stage_name: str = "Dental QA",
    thinking_level: Optional[str] = None,
    model_name: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Tuple[Any, dict]:
    """
    Executes a structured JSON generation call to Google Gemini with:
    1. Concurrency throttling (semaphore).
    2. Retry-After header awareness and exponential backoff with jitter on 429 / 5xx.
    3. Proper socket timeout configuration.
    """
    api_key = settings.GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model = model_name or settings.GEMINI_MODEL
    effective_thinking = thinking_level or settings.GEMINI_THINKING_LEVEL

    # Resolve schema dict and validator
    if isinstance(schema, dict):
        response_schema = schema
        validator = None
    else:
        response_schema = to_gemini_schema(schema)
        validator = schema

    url = f"{settings.GEMINI_API_BASE_URL}/{model}:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": response_schema,
            "thinkingConfig": {
                "thinkingLevel": effective_thinking,
            },
        },
    }

    def _parse_structured(data: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]:
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError(f"No candidates returned in Gemini response: {data}")

        parts = candidates[0].get("content", {}).get("parts", [])
        raw_text = "".join(p.get("text", "") for p in parts if not p.get("thought", False))
        if not raw_text.strip():
            finish_reason = candidates[0].get("finishReason", "UNKNOWN")
            raise ValueError(f"Empty text in Gemini response candidate (finishReason: {finish_reason})")

        parsed_dict = json.loads(raw_text.strip())
        usage = dict(data.get("usageMetadata", {}) or {})
        usage["model"] = model

        if validator:
            return validator.model_validate(parsed_dict), usage
        return parsed_dict, usage

    return await _execute_gemini_request_with_retries(
        url=url,
        headers=headers,
        payload=payload,
        stage_name=stage_name,
        parse_response=_parse_structured,
        timeout=timeout,
        max_retries=max_retries,
    )


async def execute_gemini_decisions_call(
    input_content: Union[str, List[Dict[str, Any]]],
    questions: Dict[str, Dict[str, Any]],
    stage_name: str = "Dental QA Decisions",
    model_name: Optional[str] = None,
    timeout: Optional[float] = None,
    max_retries: Optional[int] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Executes a Google Gemini Decisions API call (`POST /v1beta/decisions`) for
    closed-ended classification with zero output/thinking tokens.
    """
    api_key = settings.GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model = model_name or getattr(settings, "STAGE1C_DECISION_MODEL", "gemini-decision-1")
    url = getattr(settings, "GEMINI_DECISIONS_API_URL", "https://generativelanguage.googleapis.com/v1beta/decisions")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "model": model,
        "input": input_content,
        "questions": questions,
    }

    def _parse_decisions(data: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        prompt_feedback = data.get("prompt_feedback") or {}
        block_reason = prompt_feedback.get("block_reason")
        if block_reason:
            raise RuntimeError(f"{stage_name} input blocked by safety filter: {block_reason}")

        answers = data.get("answers")
        if not isinstance(answers, dict) or not answers:
            raise ValueError(f"Empty or missing answers in Gemini Decisions response: {data}")

        raw_usage = data.get("usage", {}) or {}
        input_tokens = int(raw_usage.get("total_input_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or input_tokens)

        normalized_usage = {
            "model": model,
            "promptTokenCount": input_tokens,
            "cachedContentTokenCount": 0,
            "candidatesTokenCount": 0,
            "thoughtsTokenCount": 0,
            "totalTokenCount": total_tokens,
        }
        return answers, normalized_usage

    return await _execute_gemini_request_with_retries(
        url=url,
        headers=headers,
        payload=payload,
        stage_name=stage_name,
        parse_response=_parse_decisions,
        timeout=timeout,
        max_retries=max_retries,
    )
