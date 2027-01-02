"""
Mocked unit tests (zero live network calls) for tiered Google AI Studio
Flash-Lite -> Gemma model routing, per-(key, model) 429 cooldowns, 404 caching,
TPM-safe prompt compaction, Gemma JSON/fence compatibility, and secret-free logging.
"""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import config
from core.importance_ranker import ImportanceRanker
from processing.gemini_client import (
    GeminiClient,
    GeminiQuotaExhaustedError,
    _compact_prompt_for_gemma,
    _is_gemma_model,
)
from processing.openrouter_client import OpenRouterClient
from processing.sorani_linter import check_final_neutrality_guard
from processing.translator import (
    GeminiTranslationProvider,
    TranslationEngine,
    check_valid_sorani_output,
)


class _AsyncRespCtx:
    def __init__(self, response) -> None:
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return False


def _make_resp(status: int, *, json_data=None, text_body: str = ""):
    resp = MagicMock()
    resp.status = status
    resp.json = AsyncMock(return_value=json_data or {})
    resp.text = AsyncMock(return_value=text_body)
    return resp


def _make_gemma_text_resp(text: str):
    return _make_resp(
        200,
        json_data={"candidates": [{"content": {"parts": [{"text": text}]}}]},
    )


class TestModelChainConfigDefaults:
    def test_default_ranking_and_translation_chains_and_env_loader(self):
        assert config.GEMINI_RANKING_MODELS == [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemma-4-26b-a4b-it",
            "gemma-3-27b-it",
        ]
        assert config.GEMINI_TRANSLATION_MODELS == [
            "gemini-3.5-flash-lite",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
            "gemma-3-27b-it",
        ]
        custom = config._load_model_chain(
            "gemma-4-31b-it, gemini-3.5-flash-lite, gemma-4-31b-it, ",
            ["fallback"],
        )
        assert custom == ["gemma-4-31b-it", "gemini-3.5-flash-lite"]

        ranker = ImportanceRanker(api_key="rk_secret_1")
        assert ranker._gemini._build_model_chain() == config.GEMINI_RANKING_MODELS

        engine = TranslationEngine(gemini_api_key="tr_secret_1")
        assert engine.gemini_provider._client._build_model_chain() == config.GEMINI_TRANSLATION_MODELS


class TestPerKeyModelCooldownAndFallback:
    @pytest.mark.asyncio
    async def test_429_on_flash_falls_back_to_gemma_on_same_key_and_never_leaks_secret(self, caplog):
        secret_k1 = "AIzaSySecretKeySlotOne11111"
        secret_k2 = "AIzaSySecretKeySlotTwo22222"
        client = GeminiClient(
            api_key=f"{secret_k1},{secret_k2}",
            model_chain=["gemini-3.5-flash-lite", "gemma-4-31b-it", "gemma-3-27b-it"],
            base_backoff=0.0,
            cooldown_seconds=60.0,
        )

        calls: list[tuple[str, str, dict]] = []

        def fake_post(url, headers=None, json=None):
            key_used = (headers or {}).get("x-goog-api-key", "")
            calls.append((key_used, url, json or {}))
            if len(calls) == 1:
                return _AsyncRespCtx(_make_resp(429, text_body="Rate limit exceeded"))
            return _AsyncRespCtx(_make_gemma_text_resp('{"ok": true, "via": "gemma"}'))

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(side_effect=fake_post)
        client._session = mock_session

        with caplog.at_level(logging.INFO), patch.object(client, "_get_openrouter_client", return_value=None):
            # Call 1: Flash 429 on key#1 -> immediately falls through to gemma-4-31b-it on key#1
            res1 = await client.generate_json("Sys   prompt\n\n\nRule 1", "User   text")
            # Call 2: (key#1, gemini-3.5-flash-lite) still in cooldown -> skips straight to gemma-4-31b-it on key#1
            res2 = await client.generate_json("Sys prompt", "User text 2")

        assert res1 == {"ok": True, "via": "gemma"}
        assert res2 == {"ok": True, "via": "gemma"}
        assert len(calls) == 3
        assert calls[0][0] == secret_k1 and "gemini-3.5-flash-lite:generateContent" in calls[0][1]
        assert calls[1][0] == secret_k1 and "gemma-4-31b-it:generateContent" in calls[1][1]
        assert calls[2][0] == secret_k1 and "gemma-4-31b-it:generateContent" in calls[2][1]
        assert client.last_model_used == "gemma-4-31b-it"
        assert client.last_key_slot_used == "key#1"

        # Gemma request folded system prompt into user message and omitted systemInstruction / responseMimeType / thinkingConfig
        gemma_payload = calls[1][2]
        assert "systemInstruction" not in gemma_payload
        assert "responseMimeType" not in gemma_payload["generationConfig"]
        assert "thinkingConfig" not in gemma_payload["generationConfig"]

        # Observability logs slot/model cleanly without leaking raw key material
        assert "key#1/gemini-3.5-flash-lite hit HTTP 429" in caplog.text
        assert "key#1/gemma-4-31b-it" in caplog.text
        assert secret_k1 not in caplog.text
        assert secret_k2 not in caplog.text

    @pytest.mark.asyncio
    async def test_all_pairs_exhausted_falls_back_to_openrouter(self, monkeypatch):
        monkeypatch.setattr(config, "ENABLE_OPENROUTER_FALLBACK", True)
        monkeypatch.setattr(config, "OPENROUTER_API_KEY", "sk-or-test-key")

        client = GeminiClient(
            api_key="k1,k2",
            model_chain=["gemini-3.5-flash-lite", "gemma-3-27b-it"],
            base_backoff=0.0,
            max_rate_limit_retries=0,
        )

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(
            side_effect=lambda *a, **kw: _AsyncRespCtx(_make_resp(429, text_body="quota exceeded per day"))
        )
        client._session = mock_session

        with patch.object(
            OpenRouterClient,
            "generate_json",
            new=AsyncMock(return_value={"title": "OpenRouter OK", "summary": "OK"}),
        ) as mock_or:
            res = await client.generate_json("Sys", "Usr")

        assert res["title"] == "OpenRouter OK"
        # 2 keys x 2 models = 4 calls tried before OpenRouter rescue
        assert mock_session.post.call_count == 4
        assert client.all_keys_in_cooldown() is True
        mock_or.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_404_model_is_cached_unavailable_and_skipped_on_next_calls(self, caplog):
        client = GeminiClient(
            api_key="k1",
            model_chain=["nonexistent-model-v9", "gemma-3-27b-it"],
            base_backoff=0.0,
        )
        urls_called: list[str] = []

        def fake_post(url, headers=None, json=None):
            urls_called.append(url)
            if "nonexistent-model-v9" in url:
                return _AsyncRespCtx(_make_resp(404, text_body='{"error":{"code":404,"message":"not found"}}'))
            return _AsyncRespCtx(_make_gemma_text_resp('{"score": 8}'))

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(side_effect=fake_post)
        client._session = mock_session

        with caplog.at_level(logging.WARNING), patch.object(client, "_get_openrouter_client", return_value=None):
            r1 = await client.generate_json("Sys", "Usr1")
            r2 = await client.generate_json("Sys", "Usr2")

        assert r1 == {"score": 8}
        assert r2 == {"score": 8}
        # Dead 404 model attempted ONCE, then cached and skipped on call 2
        assert len(urls_called) == 3
        assert "nonexistent-model-v9" in urls_called[0]
        assert "gemma-3-27b-it" in urls_called[1]
        assert "gemma-3-27b-it" in urls_called[2]
        assert client._is_model_unavailable("nonexistent-model-v9") is True
        assert "caching as unavailable" in caplog.text


class TestGemmaCompatibilityAndSoraniGates:
    def test_prompt_compaction_and_gemma_detector(self):
        assert _is_gemma_model("gemma-4-31b-it") is True
        assert _is_gemma_model("gemma-3-27b-it") is True
        assert _is_gemma_model("gemini-3.5-flash-lite") is False

        messy = "==========\nRule 1:   Be neutral\n\n\n\nRule 2:   Use Sorani   \n----------\n"
        compacted = _compact_prompt_for_gemma(messy)
        assert "===" not in compacted
        assert "---" not in compacted
        assert "Rule 1: Be neutral" in compacted
        assert "Rule 2: Use Sorani" in compacted
        assert "\n\n\n" not in compacted

    @pytest.mark.asyncio
    async def test_markdown_fenced_gemma_json_parses_and_preserves_sorani_neutrality_gates(self):
        fenced_gemma_output = (
            "Here is the neutral Central Kurdish JSON translation:\n"
            "```json\n"
            "{\n"
            '  "title": "هێرشێکی ئاسمانی لە نزیک بنکەیەکی سەربازی لە باشووری لوبنان ڕوویدا",\n'
            '  "summary": "بەپێی سەرچاوە فەرمییەکان، فڕۆکە جەنگییەکانی ئیسرائیل چەند پێگەیەکیان لە باشووری لوبنان کردە ئامانج. هێزە ئەمنییەکان دۆخی ناوچەکە کۆنترۆڵ دەکەن و لێکۆڵینەوە بەردەوامە.",\n'
            '  "event_key": "south_lebanon_airstrike",\n'
            '  "event_entities": ["lebanon", "israel", "airstrike"]\n'
            "}\n"
            "```\n"
        )
        provider = GeminiTranslationProvider(
            api_key="test_key_gemma",
            model_chain=["gemma-4-31b-it", "gemma-3-27b-it"],
            base_backoff=0.0,
        )
        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(return_value=_AsyncRespCtx(_make_gemma_text_resp(fenced_gemma_output)))
        provider._client._session = mock_session

        with patch.object(provider._client, "_get_openrouter_client", return_value=None):
            title, summary = await provider.translate_article(
                title="Israeli airstrike hits site in southern Lebanon",
                summary="Official sources said jets struck positions in southern Lebanon as security forces responded.",
                is_kurdish=False,
            )

        assert provider._client.last_model_used == "gemma-4-31b-it"
        ok, reason = check_valid_sorani_output(
            title,
            summary,
            "Israeli airstrike hits site in southern Lebanon",
            "Official sources said jets struck positions in southern Lebanon.",
        )
        assert ok is True, f"Unexpected Sorani gate failure: {reason}"
        has_partisan, terms = check_final_neutrality_guard(title, summary)
        assert has_partisan is False, f"Unexpected partisan term: {terms}"

    @pytest.mark.asyncio
    async def test_http_400_system_instruction_quirk_retries_folded_without_failing_chain(self):
        client = GeminiClient(
            api_key="k1",
            model_chain=["gemini-3.5-flash-lite", "gemma-3-27b-it"],
            base_backoff=0.0,
        )
        payloads_sent: list[dict] = []

        def fake_post(url, headers=None, json=None):
            payloads_sent.append(json or {})
            if len(payloads_sent) == 1:
                return _AsyncRespCtx(
                    _make_resp(400, text_body="Developer instruction is not enabled for this model")
                )
            return _AsyncRespCtx(_make_gemma_text_resp('{"ok": true}'))

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(side_effect=fake_post)
        client._session = mock_session

        with patch.object(client, "_get_openrouter_client", return_value=None):
            res = await client.generate_json("Strict System Rule", "Article body")

        assert res == {"ok": True}
        assert len(payloads_sent) == 2
        assert "systemInstruction" in payloads_sent[0]
        assert "systemInstruction" not in payloads_sent[1]
        assert "responseMimeType" not in payloads_sent[1]["generationConfig"]
        assert "Strict System Rule" in payloads_sent[1]["contents"][0]["parts"][0]["text"]
