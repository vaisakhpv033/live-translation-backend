import asyncio
import base64
import hashlib
import json
import logging
from typing import AsyncIterator,Tuple

import httpx

from app.modules.dental_qa.config import settings

logger = logging.getLogger("dental_qa_engine.gemini_tts")

_TTS_CACHE: dict[str, dict] = {}
_TTS_CACHE_MAX = 128


def _cache_key(model: str, voice: str, text: str) -> str:
    raw = f"{model}|{voice}|{text}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_audio_mime_type(mime_type: str) -> dict:
    bits_per_sample = 16
    rate = 24000
    channels = 1
    for param in (mime_type or "").split(";"):
        p = param.strip()
        lower = p.lower()
        if lower.startswith("rate="):
            try:
                rate = int(p.split("=", 1)[1])
            except Exception:
                pass
        elif p.startswith("audio/L"):
            try:
                bits_per_sample = int(p.split("L", 1)[1])
            except Exception:
                pass
        elif lower.startswith("channels="):
            try:
                channels = int(p.split("=", 1)[1])
            except Exception:
                pass
    return {"bits_per_sample": bits_per_sample, "rate": rate, "channels": channels}


def _store_cache(key: str, value: dict) -> None:
    if len(_TTS_CACHE) >= _TTS_CACHE_MAX:
        _TTS_CACHE.pop(next(iter(_TTS_CACHE)))
    _TTS_CACHE[key] = value


async def _iter_gemini_pcm_chunks(model: str, voice: str, text: str) -> AsyncIterator[Tuple[bytes, str]]:
    """Yield (pcm_bytes, mime_type) chunks from Gemini TTS streaming response."""
    api_key = settings.GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    url = f"{settings.GEMINI_API_BASE_URL}/{model}:streamGenerateContent?alt=sse&key={api_key}"
    payload = {
        "contents": [{"parts": [{"text": text}]}],
        "generationConfig": {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {"voiceName": voice}
                }
            },
        },
    }

    timeout = httpx.Timeout(timeout=90.0, connect=15.0, read=90.0, write=20.0, pool=20.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        async with client.stream("POST", url, headers={"Content-Type": "application/json"}, json=payload) as res:
            if res.status_code != 200:
                body = await res.aread()
                detail = ""
                try:
                    detail = json.loads(body.decode("utf-8", errors="ignore")).get("error", {}).get("message", "")
                except Exception:
                    detail = body.decode("utf-8", errors="ignore")[:300]
                raise RuntimeError(f"Gemini TTS failed ({res.status_code}): {detail}")

            async for line in res.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    data = json.loads(data_str)
                except Exception:
                    continue
                candidates = data.get("candidates") or []
                if not candidates:
                    continue
                parts = ((candidates[0].get("content") or {}).get("parts") or [])
                for part in parts:
                    inline = part.get("inlineData") or part.get("inline_data")
                    if not inline or not inline.get("data"):
                        continue
                    mime = (inline.get("mimeType") or inline.get("mime_type") or "audio/L16;rate=24000").strip()
                    try:
                        pcm = base64.b64decode(inline["data"])
                    except Exception:
                        continue
                    if pcm:
                        yield pcm, mime


async def stream_speech_pcm(text: str) -> Tuple[AsyncIterator[bytes], dict]:
    """
    Return (async iterator of PCM bytes, audio_meta).
    meta keys: mime_type, sample_rate, bits_per_sample, channels, model, voice.
    Caches full PCM for replay.
    """
    clean = (text or "").strip()
    if not clean:
        raise ValueError("text is required")
    if len(clean) > 1200:
        clean = clean[:1200].rstrip()

    api_key = settings.GEMINI_API_KEY
    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")

    model = getattr(settings, "GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts")
    voice = getattr(settings, "GEMINI_TTS_VOICE", "Fola")
    key = _cache_key(model, voice, clean)

    cached = _TTS_CACHE.get(key)
    if cached and cached.get("pcm"):
        meta = {k: v for k, v in cached.items() if k != "pcm"}
        pcm: bytes = cached["pcm"]

        async def _iter_cached() -> AsyncIterator[bytes]:
            chunk_size = 8192
            for i in range(0, len(pcm), chunk_size):
                yield pcm[i:i + chunk_size]
                await asyncio.sleep(0)  # let event loop flush

        return _iter_cached(), meta

    # Prime the stream to get first chunk + mime before returning StreamingResponse headers.
    upstream = _iter_gemini_pcm_chunks(model, voice, clean)
    aiter = upstream.__aiter__()
    try:
        first_pcm, first_mime = await aiter.__anext__()
    except StopAsyncIteration:
        raise RuntimeError("Gemini TTS returned no audio data")
    except Exception:
        raise

    parsed = parse_audio_mime_type(first_mime)
    meta = {
        "mime_type": first_mime,
        "sample_rate": parsed["rate"],
        "bits_per_sample": parsed["bits_per_sample"],
        "channels": parsed["channels"],
        "model": model,
        "voice": voice,
    }
    pcm_acc = bytearray(first_pcm)

    async def _iter() -> AsyncIterator[bytes]:
        try:
            yield bytes(first_pcm)
            async for pcm, _mime in aiter:
                pcm_acc.extend(pcm)
                yield pcm
        except Exception as e:
            logger.error(f"Gemini TTS stream failed mid-way: {e}")
            raise
        finally:
            if pcm_acc:
                _store_cache(key, {**meta, "pcm": bytes(pcm_acc)})
            try:
                await upstream.aclose()  # type: ignore[attr-defined]
            except Exception:
                pass

    return _iter(), meta
