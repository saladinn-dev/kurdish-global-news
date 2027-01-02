"""
Kurdish Global News Bot — Shared Gemini REST API Client

Provides reusable async Gemini generateContent JSON calls with:
  - Comma-separated multi-key loading from GEMINI_API_KEYS / GEMINI_API_KEY
  - Immediate key rotation & per-key HTTP 429 cooldown timestamps (prevents
    hammering an already exhausted key)
  - Request pacing between consecutive API calls and fast circuit-breaking when
    all configured keys are exhausted/in cooldown
  - Robust JSON extraction (stripping accidental markdown code fences)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from typing import Any, Optional

import aiohttp

from config import (
    DEFAULT_GEMINI_MODEL,
    ENABLE_OPENROUTER_FALLBACK,
    GEMINI_API_KEY,
    GEMINI_FALLBACK_MODEL,
    GEMINI_KEY_COOLDOWN_SECONDS,
    GEMINI_MODEL,
    GEMINI_QUOTA_COOLDOWN_SECONDS,
    GEMINI_REQUEST_PACING_SECONDS,
    GEMINI_TRANSIENT_MODEL_COOLDOWN_SECONDS,
    GEMINI_UNAVAILABLE_MODEL_TTL_SECONDS,
    GEMMA_REQUEST_TIMEOUT_SECONDS,
    OPENROUTER_API_KEY,
    REQUEST_TIMEOUT,
    resolve_gemini_model_name,
)
from processing.openrouter_client import (
    NEUTRAL_EDITORIAL_SYSTEM_INSTRUCTION,
    OpenRouterClient,
    OpenRouterError,
)

logger = logging.getLogger("processing.gemini")


def _redact_error(text: str) -> str:
    """Scrub secrets lazily without introducing a circular import with monitoring.watchdog."""
    try:
        from monitoring.watchdog import redact_secrets

        return redact_secrets(text)
    except Exception:
        return text

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"


def resolve_gemini_system_instruction(
    system_prompt: Optional[str] = None,
    enforce_editorial_policy: bool = False,
) -> str:
    """Resolve the Gemini systemInstruction text using the shared editorial policy."""
    raw = (system_prompt or "").strip()
    if not raw:
        return NEUTRAL_EDITORIAL_SYSTEM_INSTRUCTION
    if enforce_editorial_policy and NEUTRAL_EDITORIAL_SYSTEM_INSTRUCTION not in raw:
        return f"{NEUTRAL_EDITORIAL_SYSTEM_INSTRUCTION}\n\n{raw}"
    return raw


class GeminiAPIError(Exception):
    """Raised when all Gemini API keys or retry attempts fail."""


class GeminiQuotaExhaustedError(GeminiAPIError):
    """Raised immediately when every configured Gemini (key, model) pair is in HTTP 429 cooldown."""


_FENCED_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_DECORATIVE_LINE_RE = re.compile(r"^[ \t]*[=\-─━_*]{4,}[ \t]*$", re.MULTILINE)


def _is_gemma_model(model_name: str) -> bool:
    """Return True for Google AI Studio Gemma model IDs (separate quota bucket, stricter TPM/schema)."""
    return (model_name or "").strip().lower().startswith("gemma")


def _compact_prompt_for_gemma(text: str) -> str:
    """Compact redundant whitespace and divider lines so prompts stay comfortably under Gemma's TPM cap."""
    if not text:
        return ""
    work = _DECORATIVE_LINE_RE.sub("", text)
    lines = [re.sub(r"[ \t]{2,}", " ", ln).strip() for ln in work.splitlines()]
    compact = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", compact).strip()


def _is_payload_compat_error(status: int, err_lower: str) -> bool:
    """Return True when HTTP 400 indicates unsupported systemInstruction / JSON mode / thinkingConfig."""
    if status != 400:
        return False
    return any(
        tok in err_lower
        for tok in (
            "system_instruction",
            "systeminstruction",
            "developer instruction",
            "response_mime_type",
            "responsemimetype",
            "json mode",
            "thinking",
        )
    )


def _parse_api_keys(raw_key: Optional[str | list[str]]) -> list[str]:
    """Normalize comma-separated or list API keys cleanly without duplicates."""
    items = raw_key if isinstance(raw_key, list) else (raw_key or "").split(",")
    keys: list[str] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, str):
            continue
        k = item.strip()
        if k and k not in seen:
            keys.append(k)
            seen.add(k)
    return keys


class GeminiClient:
    """Shared async Gemini REST API client with multi-key rotation and 429 cooldowns."""

    def __init__(
        self,
        api_key: Optional[str | list[str]] = None,
        model: Optional[str] = None,
        session: Optional[aiohttp.ClientSession] = None,
        semaphore: Optional[asyncio.Semaphore] = None,
        base_backoff: float = 1.5,
        max_rate_limit_retries: int = 1,
        cooldown_store: Optional[dict[str, float]] = None,
        cooldown_seconds: Optional[float] = None,
        quota_cooldown_seconds: Optional[float] = None,
        pacing_delay: Optional[float] = None,
        timeout_seconds: Optional[float] = None,
        fallback_model: Optional[str] = None,
        model_chain: Optional[list[str] | tuple[str, ...]] = None,
        unavailable_models_store: Optional[dict[str, float]] = None,
        unavailable_model_ttl_seconds: Optional[float] = None,
    ) -> None:
        raw_key = GEMINI_API_KEY if api_key is None else api_key
        self._api_keys = _parse_api_keys(raw_key)

        self._explicit_model_chain: list[str] = []
        if model_chain:
            seen_m: set[str] = set()
            for candidate in model_chain:
                clean = str(candidate or "").strip()
                if clean and clean.lower() not in seen_m:
                    self._explicit_model_chain.append(clean)
                    seen_m.add(clean.lower())

        self._model = resolve_gemini_model_name(
            (self._explicit_model_chain[0] if (model is None and self._explicit_model_chain) else (GEMINI_MODEL if model is None else model)),
            DEFAULT_GEMINI_MODEL,
        )
        self._fallback_model = (
            GEMINI_FALLBACK_MODEL if fallback_model is None else fallback_model
        ).strip()
        self._session = session
        self._semaphore = semaphore
        self._timeout_seconds: Optional[float] = (
            max(3.0, float(timeout_seconds)) if timeout_seconds is not None else None
        )
        self._current_key_index: int = 0
        self._base_backoff = max(0.0, base_backoff)
        self._max_rate_limit_retries = max(0, max_rate_limit_retries)

        # `self._cooldowns` supports legacy whole-key overrides (`store[key] = until`)
        # as well as shared per-(key, model) entries (`store[f"{key}::{model}"] = until`).
        self._cooldowns: dict[str, float] = {} if cooldown_store is None else cooldown_store
        self._model_cooldowns: dict[tuple[int, str], float] = {}
        self._unavailable_models: dict[str, float] = (
            {} if unavailable_models_store is None else unavailable_models_store
        )
        self._unavailable_model_ttl_seconds: float = max(
            60.0,
            float(
                GEMINI_UNAVAILABLE_MODEL_TTL_SECONDS
                if unavailable_model_ttl_seconds is None
                else unavailable_model_ttl_seconds
            ),
        )
        self._model_transient_cooldowns: dict[str, float] = {}
        self._model_transient_strikes: dict[str, int] = {}
        self._transient_model_cooldown_seconds: float = float(
            GEMINI_TRANSIENT_MODEL_COOLDOWN_SECONDS
        )
        self._gemma_timeout_seconds: float = float(GEMMA_REQUEST_TIMEOUT_SECONDS)
        self._cooldown_seconds = (
            GEMINI_KEY_COOLDOWN_SECONDS if cooldown_seconds is None else max(0.0, cooldown_seconds)
        )
        self._quota_cooldown_seconds = (
            GEMINI_QUOTA_COOLDOWN_SECONDS
            if quota_cooldown_seconds is None
            else max(self._cooldown_seconds, quota_cooldown_seconds)
        )
        # Skip inter-request sleep in fast unit tests (base_backoff == 0) unless overridden
        if pacing_delay is not None:
            self._pacing_delay = max(0.0, pacing_delay)
        elif self._base_backoff == 0.0:
            self._pacing_delay = 0.0
        else:
            self._pacing_delay = max(0.0, GEMINI_REQUEST_PACING_SECONDS)

        self._last_request_ts: float = 0.0
        self._exhausted_warned_until: float = 0.0
        self._rate_limit_hits_cycle: int = 0
        self._exhausted_events_cycle: int = 0
        self._openrouter_client: Optional[OpenRouterClient] = None
        self._openrouter_rescued_cycle: int = 0
        self._calls_cycle: int = 0
        self._last_call_openrouter_used: bool = False
        self._last_call_openrouter_failed: bool = False
        self.last_model_used: str = ""
        self.last_key_slot_used: str = ""

    def _daily_counter_path(self) -> str:
        base = os.path.dirname(os.getenv("DATABASE_PATH", "data/news_bot.db")) or "."
        return os.path.join(base, "gemini_daily_calls.json")

    def _bump_daily_call_counter(self) -> int:
        """Persist today's Gemini HTTP attempt count beside the DB cache."""
        import datetime as _dt
        today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
        path = self._daily_counter_path()
        try:
            data = json.loads(open(path).read()) if os.path.exists(path) else {}
        except Exception:
            data = {}
        count = int(data.get("count", 0)) + 1 if data.get("date") == today else 1
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            with open(path, "w") as fh:
                json.dump({"date": today, "count": count}, fh)
        except Exception:
            pass
        return count

    def daily_call_count(self) -> int:
        import datetime as _dt
        today = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%d")
        try:
            data = json.loads(open(self._daily_counter_path()).read())
            return int(data.get("count", 0)) if data.get("date") == today else 0
        except Exception:
            return 0

    def consume_cycle_stats(self) -> dict[str, int]:
        """Return and reset per-cycle Gemini HTTP 429 & quota exhaustion counters."""
        stats = {
            "http_429_hits": int(self._rate_limit_hits_cycle),
            "quota_exhausted_events": int(self._exhausted_events_cycle),
            "openrouter_rescued": int(self._openrouter_rescued_cycle),
            "gemini_calls_cycle": int(self._calls_cycle),
            "gemini_calls_today": int(self.daily_call_count()),
        }
        self._rate_limit_hits_cycle = 0
        self._exhausted_events_cycle = 0
        self._openrouter_rescued_cycle = 0
        self._calls_cycle = 0
        return stats

    @property
    def has_keys(self) -> bool:
        return bool(self._api_keys)

    @property
    def has_fallback(self) -> bool:
        """Return True if an alternative LLM provider (such as OpenRouter) is configured and ready."""
        import config

        if not getattr(config, "ENABLE_OPENROUTER_FALLBACK", True):
            return False
        if hasattr(config, "resolve_openrouter_api_key"):
            return bool(config.resolve_openrouter_api_key())
        return bool(
            getattr(config, "OPENROUTER_API_KEY", "")
            or getattr(config, "OPENROUTER_API_KEYS", [])
        )

    @property
    def api_keys(self) -> list[str]:
        return self._api_keys

    @property
    def model(self) -> str:
        return self._model

    @property
    def fallback_model(self) -> str:
        return self._fallback_model

    def _build_model_chain(self) -> list[str]:
        """Return ordered Google AI Studio models to rotate across per key."""
        if self._explicit_model_chain:
            return list(self._explicit_model_chain)
        chain: list[str] = []
        for candidate in (self._model, DEFAULT_GEMINI_MODEL, self._fallback_model):
            clean = (candidate or "").strip()
            if clean and clean not in chain:
                chain.append(clean)
        return chain or [DEFAULT_GEMINI_MODEL]

    @staticmethod
    def _key_slot(key_idx: int) -> str:
        """Return human-readable 1-indexed key slot label (never logs raw key material)."""
        return f"key#{key_idx + 1}"

    @staticmethod
    def _pair_store_key(key: str, model: str) -> str:
        return f"{key}::{model}"

    def _is_model_unavailable(self, model: str, now: Optional[float] = None) -> bool:
        ref = time.monotonic() if now is None else now
        if ref < self._unavailable_models.get(model, 0.0):
            return True
        if ref < self._model_transient_cooldowns.get(model, 0.0):
            return True
        return False

    def _is_model_transiently_cooling(self, model: str, now: Optional[float] = None) -> bool:
        ref = time.monotonic() if now is None else now
        return ref < self._model_transient_cooldowns.get(model, 0.0)

    def _record_model_transient_strike(self, model: str, slot: str, reason: str) -> bool:
        """
        Increment consecutive HTTP 503/timeout strike counter for `model`.
        After 2 consecutive strikes, place the entire model into a 180s global cooldown
        and return True so callers skip it immediately across all remaining keys/requests.
        """
        strikes = self._model_transient_strikes.get(model, 0) + 1
        if strikes >= 2:
            until = time.monotonic() + max(0.0, self._transient_model_cooldown_seconds)
            self._model_transient_cooldowns[model] = max(
                self._model_transient_cooldowns.get(model, 0.0), until
            )
            self._model_transient_strikes[model] = 0
            logger.warning(
                "Model '%s' hit %d consecutive %s failures (latest %s); "
                "placing on %.0fs global cooldown.",
                model,
                strikes,
                reason,
                slot,
                self._transient_model_cooldown_seconds,
            )
            return True
        self._model_transient_strikes[model] = strikes
        logger.warning(
            "%s/%s hit %s (strike %d/2 before %.0fs model cooldown); advancing.",
            slot,
            model,
            reason,
            strikes,
            self._transient_model_cooldown_seconds,
        )
        return False

    def _clear_model_transient_state(self, model: str) -> None:
        self._model_transient_strikes.pop(model, None)
        self._model_transient_cooldowns.pop(model, None)

    def _mark_model_unavailable(self, model: str, ttl_seconds: Optional[float] = None) -> float:
        ttl = self._unavailable_model_ttl_seconds if ttl_seconds is None else max(1.0, float(ttl_seconds))
        until = time.monotonic() + ttl
        self._unavailable_models[model] = max(self._unavailable_models.get(model, 0.0), until)
        return self._unavailable_models[model]

    def _is_pair_available(self, key_idx: int, key: str, model: str, now: float) -> bool:
        if now < self._cooldowns.get(key, 0.0):
            return False
        if now < self._cooldowns.get(self._pair_store_key(key, model), 0.0):
            return False
        if now < self._model_cooldowns.get((key_idx, model), 0.0):
            return False
        return True

    def _mark_pair_cooldown(self, key_idx: int, key: str, model: str, seconds: float) -> float:
        until = time.monotonic() + max(0.0, seconds)
        prev = max(
            self._model_cooldowns.get((key_idx, model), 0.0),
            self._cooldowns.get(self._pair_store_key(key, model), 0.0),
        )
        final_until = max(prev, until)
        self._model_cooldowns[(key_idx, model)] = final_until
        self._cooldowns[self._pair_store_key(key, model)] = final_until
        return final_until

    def _clear_pair_cooldown(self, key_idx: int, key: str, model: str) -> None:
        self._model_cooldowns.pop((key_idx, model), None)
        self._cooldowns.pop(self._pair_store_key(key, model), None)
        self._cooldowns.pop(key, None)

    @property
    def current_key(self) -> str:
        if not self._api_keys:
            return ""
        return self._api_keys[self._current_key_index]

    def _is_key_cooling(self, key: str, now: Optional[float] = None) -> bool:
        ref = time.monotonic() if now is None else now
        if ref < self._cooldowns.get(key, 0.0):
            return True
        try:
            idx = self._api_keys.index(key)
        except ValueError:
            return False
        return not self._is_pair_available(idx, key, self._model, ref)

    def all_keys_in_cooldown(self, now: Optional[float] = None) -> bool:
        """Return True when configured keys exist and every non-404 (key, model) pair is cooling down."""
        if not self._api_keys:
            return False
        ref = time.monotonic() if now is None else now
        active_models = [m for m in self._build_model_chain() if not self._is_model_unavailable(m, ref)]
        if not active_models:
            return False
        for idx, key in enumerate(self._api_keys):
            for model in active_models:
                if self._is_pair_available(idx, key, model, ref):
                    return False
        return True

    def _is_key_available(self, key: str, now: float) -> bool:
        if now < self._cooldowns.get(key, 0.0):
            return False
        try:
            idx = self._api_keys.index(key)
        except ValueError:
            return True
        active_models = [m for m in self._build_model_chain() if not self._is_model_unavailable(m, now)]
        if not active_models:
            return False
        return any(self._is_pair_available(idx, key, m, now) for m in active_models)

    def _mark_key_cooldown(self, key: str, seconds: float) -> float:
        until = time.monotonic() + max(0.0, seconds)
        prev = self._cooldowns.get(key, 0.0)
        self._cooldowns[key] = max(prev, until)
        return self._cooldowns[key]

    def _select_available_key_index(self, now: float) -> Optional[int]:
        """Return first key index with at least one non-cooling non-404 model, else None."""
        total = len(self._api_keys)
        if total == 0:
            return None
        for offset in range(total):
            idx = (self._current_key_index + offset) % total
            if self._is_key_available(self._api_keys[idx], now):
                return idx
        return None

    def _earliest_cooldown_expiry(self) -> float:
        if not self._api_keys:
            return 0.0
        active_models = [m for m in self._build_model_chain() if not self._is_model_unavailable(m)]
        if not active_models:
            return 0.0
        expiries: list[float] = []
        for idx, key in enumerate(self._api_keys):
            key_cd = self._cooldowns.get(key, 0.0)
            for model in active_models:
                pair_cd = max(
                    key_cd,
                    self._cooldowns.get(self._pair_store_key(key, model), 0.0),
                    self._model_cooldowns.get((idx, model), 0.0),
                )
                expiries.append(pair_cd)
        return min(expiries) if expiries else 0.0

    async def _pace_request(self) -> None:
        if self._pacing_delay <= 0 or self._last_request_ts <= 0:
            self._last_request_ts = time.monotonic()
            return
        elapsed = time.monotonic() - self._last_request_ts
        remaining = self._pacing_delay - elapsed
        if remaining > 0:
            await asyncio.sleep(remaining)
        self._last_request_ts = time.monotonic()

    async def _get_session(self) -> aiohttp.ClientSession:
        loop = asyncio.get_running_loop()
        sess = self._session
        sess_loop = getattr(sess, "_loop", None)
        loop_mismatch = (
            isinstance(sess_loop, asyncio.AbstractEventLoop)
            and sess_loop != loop
        )
        if sess is None or getattr(sess, "closed", False) or loop_mismatch:
            total_timeout = (
                self._timeout_seconds
                if self._timeout_seconds is not None
                else 15.0  # per-item cap: fail fast, next candidate
            )
            timeout = aiohttp.ClientTimeout(total=total_timeout)
            self._session = aiohttp.ClientSession(
                timeout=timeout,
                headers={"Content-Type": "application/json"},
            )
        return self._session

    def _get_openrouter_client(self) -> Optional[OpenRouterClient]:
        """Lazy-initialize OpenRouter client if fallback is enabled and credentials exist."""
        import config

        if not getattr(config, "ENABLE_OPENROUTER_FALLBACK", True):
            return None
        or_keys = (
            config.resolve_openrouter_api_key()
            if hasattr(config, "resolve_openrouter_api_key")
            else (getattr(config, "OPENROUTER_API_KEY", "") or getattr(config, "OPENROUTER_API_KEYS", []))
        )
        if not or_keys:
            return None
        if self._openrouter_client is None or getattr(self._openrouter_client, "_raw_key_sig", None) != str(or_keys):
            or_models = getattr(config, "OPENROUTER_TRANSLATOR_FREE_MODELS", None)
            self._openrouter_client = OpenRouterClient(
                api_key=or_keys,
                models=list(or_models) if or_models else None,
                session=self._session,
            )
            self._openrouter_client._raw_key_sig = str(or_keys)  # type: ignore[attr-defined]
        return self._openrouter_client

    async def cleanup(self) -> None:
        """Close the underlying aiohttp session if open."""
        if self._openrouter_client:
            await self._openrouter_client.cleanup()
        if self._session and not self._session.closed:
            await self._session.close()

    @staticmethod
    def _strip_code_fences(raw_text: str) -> str:
        clean = (raw_text or "").strip()
        if clean.startswith("```json"):
            clean = clean[7:]
        elif clean.startswith("```"):
            clean = clean[3:]
        if clean.endswith("```"):
            clean = clean[:-3]
        return clean.strip()

    @classmethod
    def _extract_json_object(cls, raw_text: str) -> dict[str, Any]:
        """
        Parse a JSON object from Gemini or Gemma output, gracefully stripping
        markdown code fences (including fences wrapped in brief prose) and
        extracting the outermost `{...}` object when needed.
        """
        raw = (raw_text or "").strip()
        candidates: list[str] = [cls._strip_code_fences(raw)]
        fenced = _FENCED_JSON_BLOCK_RE.search(raw)
        if fenced:
            candidates.insert(0, fenced.group(1).strip())
        first_brace = raw.find("{")
        last_brace = raw.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            candidates.append(raw[first_brace : last_brace + 1].strip())

        last_err: Optional[Exception] = None
        for cand in candidates:
            if not cand:
                continue
            try:
                parsed = json.loads(cand)
                if isinstance(parsed, dict):
                    return parsed
                raise GeminiAPIError("Gemini JSON output was not an object.")
            except json.JSONDecodeError as exc:
                last_err = exc
        raise GeminiAPIError(f"Gemini returned invalid JSON: {last_err}") from last_err

    async def generate_json(
        self,
        system_prompt: str,
        user_content: str,
        temperature: float = 0.0,
        max_tokens: int = 800,
        *,
        skip_pacing: bool = False,
    ) -> dict[str, Any]:
        """
        Invoke Google AI Studio generateContent across the tiered `(key, model)` chain
        and parse JSON output.
          - Cooldowns (`429`) are tracked per `(key_index, model_name)` so exhausting Flash
            on key #1 immediately falls through to Gemma on key #1 before skipping the key.
          - Unavailable models (`404`) are cached and skipped without breaking the chain.
          - Gemma models automatically receive TPM-compacted prompts with folded instructions
            and fence-tolerant JSON parsing.
          - Falls back cleanly to OpenRouter free models if all Google AI Studio pairs fail.
        """
        self._last_call_openrouter_used = False
        self._last_call_openrouter_failed = False
        self.last_model_used = ""
        self.last_key_slot_used = ""
        resolved_system_prompt = resolve_gemini_system_instruction(system_prompt)
        if not self._api_keys:
            if openrouter := self._get_openrouter_client():
                logger.info("No Gemini keys configured; delegating to OpenRouter fallback...")
                try:
                    res = await openrouter.generate_json(
                        resolved_system_prompt, user_content, temperature, max_tokens
                    )
                    self._openrouter_rescued_cycle += 1
                    self._last_call_openrouter_used = True
                    return res
                except Exception as exc:
                    self._last_call_openrouter_failed = True
                    logger.warning("OpenRouter fallback failed: %s", _redact_error(str(exc))[:180])
            raise GeminiAPIError("GEMINI_API_KEY is not configured.")

        now = time.monotonic()
        if self.all_keys_in_cooldown(now):
            self._exhausted_events_cycle += 1
            if now >= self._exhausted_warned_until:
                earliest = self._earliest_cooldown_expiry()
                wait_left = max(1.0, earliest - now)
                logger.warning(
                    "All %d Gemini API key(s) across all active models are in HTTP 429 cooldown (%.0fs left); "
                    "skipping Google AI Studio requests cleanly until reset.",
                    len(self._api_keys),
                    wait_left,
                )
                self._exhausted_warned_until = earliest
            if openrouter := self._get_openrouter_client():
                logger.info("All Gemini/Gemma buckets in 429 cooldown; failing over to OpenRouter free models...")
                try:
                    res = await openrouter.generate_json(
                        resolved_system_prompt, user_content, temperature, max_tokens
                    )
                    self._openrouter_rescued_cycle += 1
                    self._last_call_openrouter_used = True
                    return res
                except Exception as exc:
                    self._last_call_openrouter_failed = True
                    logger.warning("OpenRouter fallback failed after Gemini 429 cooldown: %s", _redact_error(str(exc))[:180])
            raise GeminiQuotaExhaustedError("All Gemini API keys are cooling down after HTTP 429.")

        def _build_payload_for_model(
            target_model: str,
            *,
            fold_system_into_user: bool = False,
            omit_response_mime_type: bool = False,
        ) -> dict[str, Any]:
            is_gemma = _is_gemma_model(target_model)
            use_folded = is_gemma or fold_system_into_user
            omit_mime = is_gemma or omit_response_mime_type

            gen_cfg: dict[str, Any] = {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            }
            if not omit_mime:
                gen_cfg["responseMimeType"] = "application/json"
            if not is_gemma and not omit_response_mime_type:
                if "2.5" in target_model:
                    gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}
                elif target_model.startswith("gemini-3"):
                    gen_cfg["thinkingConfig"] = {"thinkingLevel": "minimal"}

            if use_folded:
                compact_sys = _compact_prompt_for_gemma(resolved_system_prompt)
                compact_usr = _compact_prompt_for_gemma(user_content)
                combined_prompt = (
                    f"{compact_sys}\n\n{compact_usr}\n\n"
                    "Return ONLY a single valid JSON object (no explanation)."
                )
                return {
                    "contents": [{"role": "user", "parts": [{"text": combined_prompt}]}],
                    "generationConfig": gen_cfg,
                }

            return {
                "systemInstruction": {"parts": [{"text": resolved_system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_content}]}],
                "generationConfig": gen_cfg,
            }

        async def _run_across_keys_and_models() -> dict[str, Any]:
            model_chain = self._build_model_chain()
            active_models = [m for m in model_chain if not self._is_model_unavailable(m)]
            if not active_models:
                raise GeminiAPIError("All configured Google AI Studio models are cached unavailable (HTTP 404).")

            session = await self._get_session()
            total_keys = len(self._api_keys)
            max_passes = 1 + (self._max_rate_limit_retries if self._base_backoff > 0 else 0)
            last_error = ""
            saw_404_before_success = False
            rate_limit_hits = 0

            for pass_idx in range(max_passes):
                if pass_idx > 0:
                    delay = min(self._base_backoff * (2 ** (pass_idx - 1)), 8.0)
                    logger.info(
                        "All Google AI Studio (key, model) pairs cooling down; transient backoff sleep %.1fs...",
                        delay,
                    )
                    await asyncio.sleep(delay)

                tried_any_request = False
                start_key_idx = self._current_key_index
                # Model-outer, key-inner rotation: exhaust healthy keys on the fastest
                # model (e.g. gemini-3.1-flash-lite) before downgrading to slower/Gemma models.
                for active_model in list(model_chain):
                    if self._is_model_unavailable(active_model):
                        continue

                    for key_offset in range(total_keys):
                        if self._is_model_unavailable(active_model):
                            break
                        key_idx = (start_key_idx + key_offset) % total_keys
                        key = self._api_keys[key_idx]
                        slot = self._key_slot(key_idx)

                        if time.monotonic() < self._cooldowns.get(key, 0.0):
                            continue
                        if not self._is_pair_available(key_idx, key, active_model, time.monotonic()):
                            continue

                        tried_any_request = True
                        endpoint = f"{GEMINI_API_BASE_URL}/{active_model}:generateContent"
                        headers = {
                            "Content-Type": "application/json",
                            "x-goog-api-key": key,
                        }
                        folded_retry_used = False
                        payload = _build_payload_for_model(active_model)

                        while True:
                            if skip_pacing:
                                self._last_request_ts = time.monotonic()
                            else:
                                await self._pace_request()

                            self._calls_cycle += 1
                            self._bump_daily_call_counter()
                            try:
                                async def _post_and_read() -> tuple[int, Any, str]:
                                    async with session.post(endpoint, headers=headers, json=payload) as resp:
                                        if resp.status == 200:
                                            return 200, await resp.json(content_type=None), ""
                                        return resp.status, None, _redact_error(await resp.text())

                                if _is_gemma_model(active_model):
                                    status_code, data, err_text = await asyncio.wait_for(
                                        _post_and_read(),
                                        timeout=self._gemma_timeout_seconds,
                                    )
                                else:
                                    status_code, data, err_text = await _post_and_read()

                                if status_code == 200:
                                    self._clear_pair_cooldown(key_idx, key, active_model)
                                    self._clear_model_transient_state(active_model)
                                    candidates = (data or {}).get("candidates", [])
                                    if not candidates:
                                        raise GeminiAPIError("Gemini API returned no candidates.")
                                    parts = candidates[0].get("content", {}).get("parts", [])
                                    if not parts:
                                        raise GeminiAPIError("Gemini API returned empty content parts.")

                                    raw_text = str(parts[0].get("text", "")).strip()
                                    parsed = self._extract_json_object(raw_text)
                                    self._current_key_index = key_idx
                                    self.last_model_used = active_model
                                    self.last_key_slot_used = slot
                                    if saw_404_before_success and not self._explicit_model_chain and self._model != active_model:
                                        logger.info(
                                            "Gemini fast fallback model '%s' succeeded after HTTP 404; "
                                            "promoting '%s' for remaining requests.",
                                            active_model,
                                            active_model,
                                        )
                                        self._model = active_model
                                    logger.info(
                                        "Google AI Studio succeeded via %s/%s",
                                        slot,
                                        active_model,
                                    )
                                    return parsed

                                err_lower = err_text.lower()
                                last_error = f"HTTP {status_code}: {err_text[:180]}"

                                # HTTP 404: cache model as unavailable and immediately try next model on same key
                                if status_code == 404:
                                    saw_404_before_success = True
                                    self._mark_model_unavailable(active_model)
                                    logger.warning(
                                        "Google AI Studio model '%s' returned HTTP 404 (%s); "
                                        "caching as unavailable for %.0fs and skipping.",
                                        active_model,
                                        slot,
                                        self._unavailable_model_ttl_seconds,
                                    )
                                    break

                                # HTTP 400 compatibility quirk: retry once folded without responseMimeType / thinkingConfig
                                if (
                                    not folded_retry_used
                                    and _is_payload_compat_error(status_code, err_lower)
                                ):
                                    folded_retry_used = True
                                    logger.info(
                                        "%s/%s rejected structured payload (HTTP 400); "
                                        "retrying with folded system prompt & plain JSON output.",
                                        slot,
                                        active_model,
                                    )
                                    payload = _build_payload_for_model(
                                        active_model,
                                        fold_system_into_user=True,
                                        omit_response_mime_type=True,
                                    )
                                    continue

                                is_auth_err = status_code in (401, 403)
                                is_daily_quota = (
                                    "per day" in err_lower
                                    or "daily" in err_lower
                                    or "resource_exhausted" in err_lower
                                )
                                is_rate_or_auth = (
                                    status_code in (401, 403, 429)
                                    or "quota" in err_lower
                                    or "rate" in err_lower
                                )

                                if is_auth_err:
                                    rate_limit_hits += 1
                                    self._rate_limit_hits_cycle += 1
                                    self._mark_key_cooldown(key, self._quota_cooldown_seconds)
                                    logger.warning(
                                        "%s hit HTTP %d auth error (%.0fs whole-key cooldown); rotating to next key.",
                                        slot,
                                        status_code,
                                        self._quota_cooldown_seconds,
                                    )
                                    break

                                if is_rate_or_auth:
                                    rate_limit_hits += 1
                                    self._rate_limit_hits_cycle += 1
                                    cd = (
                                        self._quota_cooldown_seconds
                                        if is_daily_quota
                                        else self._cooldown_seconds
                                    )
                                    self._mark_pair_cooldown(key_idx, key, active_model, cd)
                                    logger.warning(
                                        "%s/%s hit HTTP %d (%.0fs cooldown); trying next available model/key.",
                                        slot,
                                        active_model,
                                        status_code,
                                        cd,
                                    )
                                    break

                                if status_code == 503:
                                    self._record_model_transient_strike(
                                        active_model, slot, "HTTP 503 (high demand)"
                                    )
                                    break

                                if status_code >= 500:
                                    logger.warning(
                                        "%s/%s hit HTTP %d; advancing to next model/key.",
                                        slot,
                                        active_model,
                                        status_code,
                                    )
                                    break

                                raise GeminiAPIError(f"Gemini API error ({last_error})")

                            except json.JSONDecodeError as e:
                                raise GeminiAPIError(f"Gemini returned invalid JSON: {e}") from e
                            except GeminiAPIError:
                                raise
                            except asyncio.TimeoutError:
                                last_error = f"{slot}/{active_model} request timed out"
                                self._record_model_transient_strike(
                                    active_model, slot, "timeout"
                                )
                                break
                            except Exception as e:
                                last_error = f"{slot}/{active_model} failed: {_redact_error(str(e))[:160]}"
                                logger.warning("Google AI Studio %s; advancing.", last_error)
                                break

                # Rotate starting key index if nothing succeeded on current key
                self._current_key_index = (self._current_key_index + 1) % total_keys
                if not tried_any_request and self.all_keys_in_cooldown():
                    break

            if self.all_keys_in_cooldown():
                self._exhausted_events_cycle += 1
                earliest = self._earliest_cooldown_expiry()
                wait_left = max(1.0, earliest - time.monotonic())
                logger.warning(
                    "All %d Gemini API key(s) exhausted across active models after HTTP 429/quota errors "
                    "(%.0fs cooldown active). Last error: %s",
                    total_keys,
                    wait_left,
                    last_error[:120],
                )
                self._exhausted_warned_until = earliest
                raise GeminiQuotaExhaustedError(f"All Gemini API keys exhausted. Last error: {last_error}")

            raise GeminiAPIError(f"All Gemini API keys/models exhausted. Last error: {last_error}")

        try:
            if self._semaphore is not None:
                async with self._semaphore:
                    return await _run_across_keys_and_models()
            return await _run_across_keys_and_models()
        except (GeminiQuotaExhaustedError, GeminiAPIError) as gemini_err:
            if openrouter := self._get_openrouter_client():
                logger.info(
                    "Gemini/Gemma execution failed (%s); failing over to OpenRouter free models...",
                    _redact_error(str(gemini_err))[:180],
                )
                try:
                    res = await openrouter.generate_json(
                        resolved_system_prompt, user_content, temperature, max_tokens
                    )
                    self._openrouter_rescued_cycle += 1
                    self._last_call_openrouter_used = True
                    return res
                except Exception as fallback_err:
                    self._last_call_openrouter_failed = True
                    logger.warning(
                        "OpenRouter fallback failed after Gemini error: %s",
                        _redact_error(str(fallback_err))[:180],
                    )
            raise
