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
        expected_chain = [
            "gemini-3.1-flash-lite",
            "gemini-3.5-flash-lite",
            "gemma-4-31b-it",
            "gemma-4-26b-a4b-it",
        ]
        assert config.GEMINI_RANKING_MODELS == expected_chain
        assert config.GEMINI_TRANSLATION_MODELS == expected_chain
        assert "gemini-2.5-flash-lite" not in config.GEMINI_RANKING_MODELS
        assert "gemini-2.5-flash-lite" not in config.GEMINI_TRANSLATION_MODELS
        assert "gemma-3-27b-it" not in config.GEMINI_RANKING_MODELS
        assert "gemma-3-27b-it" not in config.GEMINI_TRANSLATION_MODELS

        custom = config._load_model_chain(
            "gemma-4-31b-it, gemini-3.1-flash-lite, gemma-4-31b-it, ",
            ["fallback"],
        )
        assert custom == ["gemma-4-31b-it", "gemini-3.1-flash-lite"]

        ranker = ImportanceRanker(api_key="rk_secret_1")
        assert ranker._gemini._build_model_chain() == expected_chain

        engine = TranslationEngine(gemini_api_key="tr_secret_1")
        assert engine.gemini_provider._client._build_model_chain() == expected_chain

    @pytest.mark.asyncio
    async def test_gemini_31_flash_lite_attempted_before_gemma_4_for_ranking_and_translation(self):
        ranker = ImportanceRanker(api_key="k_rank", base_backoff=0.0)
        rank_urls: list[str] = []

        def fake_rank_post(url, headers=None, json=None):
            rank_urls.append(url)
            return _AsyncRespCtx(_make_gemma_text_resp('{"score": 8, "is_breaking": false, "category": "military_conflict", "region": "middle_east", "reason": "ok"}'))

        rank_session = MagicMock()
        rank_session.closed = False
        rank_session.post = MagicMock(side_effect=fake_rank_post)
        ranker._gemini._session = rank_session

        with patch.object(ranker._gemini, "_get_openrouter_client", return_value=None):
            await ranker._gemini.generate_json("Sys", "Usr")

        assert len(rank_urls) == 1
        assert "gemini-3.1-flash-lite:generateContent" in rank_urls[0]

        engine = TranslationEngine(gemini_api_key="k_tr", base_backoff=0.0)
        tr_urls: list[str] = []

        def fake_tr_post(url, headers=None, json=None):
            tr_urls.append(url)
            return _AsyncRespCtx(
                _make_gemma_text_resp(
                    '{"score": 8, "is_breaking": false, "category": "military_conflict", '
                    '"region": "middle_east", "event_key": "test_ev", "event_entities": ["iran"], '
                    '"title": "هێرشی ئاسمانی لە ناوچەکە ڕوویدا", '
                    '"summary": "فڕۆکە جەنگییەکان چەند پێگەیەکیان کردە ئامانج و لێکۆڵینەوە بەردەوامە."}'
                )
            )

        tr_session = MagicMock()
        tr_session.closed = False
        tr_session.post = MagicMock(side_effect=fake_tr_post)
        engine.gemini_provider._client._session = tr_session

        with patch.object(engine.gemini_provider._client, "_get_openrouter_client", return_value=None):
            await engine.gemini_provider._client.generate_json("Sys", "Usr")

        assert len(tr_urls) == 1
        assert "gemini-3.1-flash-lite:generateContent" in tr_urls[0]

    @pytest.mark.asyncio
    async def test_two_consecutive_503_or_timeout_puts_gemma_on_180s_cooldown_and_caps_timeout_8s(self, caplog):
        import asyncio

        # (a) Two consecutive HTTP 503 on gemma-4-31b-it across key#1 and key#2 -> skipped on key#3, key#4, and next call!
        client_503 = GeminiClient(
            api_key="k1,k2,k3,k4",
            model_chain=["gemma-4-31b-it", "gemini-3.1-flash-lite"],
            base_backoff=0.0,
        )
        calls_503: list[tuple[str, str]] = []

        def fake_503_post(url, headers=None, json=None):
            k = (headers or {}).get("x-goog-api-key", "")
            calls_503.append((k, url))
            if "gemma-4-31b-it" in url:
                return _AsyncRespCtx(_make_resp(503, text_body="high demand"))
            return _AsyncRespCtx(_make_resp(503, text_body="temp"))

        sess_503 = MagicMock()
        sess_503.closed = False
        sess_503.post = MagicMock(side_effect=fake_503_post)
        client_503._session = sess_503

        with caplog.at_level(logging.WARNING), patch.object(client_503, "_get_openrouter_client", return_value=None):
            with pytest.raises(Exception):
                await client_503.generate_json("Sys", "Usr")

        gemma_calls = [u for _, u in calls_503 if "gemma-4-31b-it" in u]
        assert len(gemma_calls) == 2
        assert client_503._is_model_transiently_cooling("gemma-4-31b-it") is True
        assert "180s global cooldown" in caplog.text

        # Subsequent call skips gemma-4-31b-it immediately in 0ms
        calls_503.clear()
        with patch.object(client_503, "_get_openrouter_client", return_value=None):
            with pytest.raises(Exception):
                await client_503.generate_json("Sys", "Usr2")
        assert all("gemma-4-31b-it" not in u for _, u in calls_503)

        # (b) Two consecutive timeouts on gemma-4-26b-a4b-it trigger cooldown + verify 8.0s timeout cap
        client_to = GeminiClient(
            api_key="k1,k2,k3",
            model_chain=["gemma-4-26b-a4b-it", "gemini-3.1-flash-lite"],
            base_backoff=0.0,
        )
        timeouts_seen: list[float] = []
        real_wait_for = asyncio.wait_for

        async def spy_wait_for(coro, timeout=None):
            timeouts_seen.append(timeout)
            return await real_wait_for(coro, timeout=timeout)

        to_calls: list[str] = []

        def fake_to_post(url, headers=None, json=None):
            to_calls.append(url)
            if "gemma-4-26b-a4b-it" in url:
                raise asyncio.TimeoutError()
            return _AsyncRespCtx(_make_resp(503, text_body="temp"))

        sess_to = MagicMock()
        sess_to.closed = False
        sess_to.post = MagicMock(side_effect=fake_to_post)
        client_to._session = sess_to

        with patch("processing.gemini_client.asyncio.wait_for", side_effect=spy_wait_for), \
             patch.object(client_to, "_get_openrouter_client", return_value=None):
            with pytest.raises(Exception):
                await client_to.generate_json("Sys", "Usr")

        assert sum(1 for u in to_calls if "gemma-4-26b-a4b-it" in u) == 2
        assert client_to._is_model_transiently_cooling("gemma-4-26b-a4b-it") is True
        assert 8.0 in timeouts_seen


class TestPerKeyModelCooldownAndFallback:
    @pytest.mark.asyncio
    async def test_503_on_key1_flash_rotates_to_key2_flash_before_gemma_and_never_leaks_secret(self, caplog):
        secret_k1 = "AIzaSySecretKeySlotOne11111"
        secret_k2 = "AIzaSySecretKeySlotTwo22222"
        client = GeminiClient(
            api_key=f"{secret_k1},{secret_k2}",
            model_chain=[
                "gemini-3.1-flash-lite",
                "gemini-3.5-flash-lite",
                "gemma-4-31b-it",
                "gemma-4-26b-a4b-it",
            ],
            base_backoff=0.0,
            cooldown_seconds=60.0,
        )

        calls: list[tuple[str, str]] = []

        def fake_post(url, headers=None, json=None):
            key_used = (headers or {}).get("x-goog-api-key", "")
            calls.append((key_used, url))
            if len(calls) == 1:
                return _AsyncRespCtx(_make_resp(503, text_body="high demand"))
            return _AsyncRespCtx(_make_gemma_text_resp('{"ok": true, "via": "flash-k2"}'))

        mock_session = MagicMock()
        mock_session.closed = False
        mock_session.post = MagicMock(side_effect=fake_post)
        client._session = mock_session

        with caplog.at_level(logging.INFO), patch.object(client, "_get_openrouter_client", return_value=None):
            res = await client.generate_json("Sys prompt", "User text")

        assert res == {"ok": True, "via": "flash-k2"}
        assert len(calls) == 2
        assert calls[0][0] == secret_k1 and "gemini-3.1-flash-lite:generateContent" in calls[0][1]
        assert calls[1][0] == secret_k2 and "gemini-3.1-flash-lite:generateContent" in calls[1][1]
        assert client.last_model_used == "gemini-3.1-flash-lite"
        assert client.last_key_slot_used == "key#2"
        assert secret_k1 not in caplog.text
        assert secret_k2 not in caplog.text

    @pytest.mark.asyncio
    async def test_429_on_flash_falls_back_to_gemma_on_same_key_and_never_leaks_secret(self, caplog):
        secret_k1 = "AIzaSySecretKeySlotOne11111"
        client = GeminiClient(
            api_key=secret_k1,
            model_chain=["gemini-3.1-flash-lite", "gemma-4-31b-it"],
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
            # Call 1: Flash 429 on key#1 -> falls through to gemma-4-31b-it on key#1
            res1 = await client.generate_json("Sys   prompt\n\n\nRule 1", "User   text")
            # Call 2: (key#1, gemini-3.1-flash-lite) still in cooldown -> skips straight to gemma-4-31b-it on key#1
            res2 = await client.generate_json("Sys prompt", "User text 2")

        assert res1 == {"ok": True, "via": "gemma"}
        assert res2 == {"ok": True, "via": "gemma"}
        assert len(calls) == 3
        assert calls[0][0] == secret_k1 and "gemini-3.1-flash-lite:generateContent" in calls[0][1]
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
        assert "key#1/gemini-3.1-flash-lite hit HTTP 429" in caplog.text
        assert "key#1/gemma-4-31b-it" in caplog.text
        assert secret_k1 not in caplog.text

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


class TestSoraniDistinctCityDeduplication:
    """Verify Sorani boilerplate stopwords + distinct-city guard prevent cross-city false positives."""

    @pytest.mark.asyncio
    async def test_hilla_vs_tal_afar_mosul_explosions_not_duplicate(self):
        from datetime import datetime, timezone
        from processing.deduplicator import SemanticDeduplicator, has_distinct_city_mismatch
        from storage.models import Article

        now_iso = datetime.now(timezone.utc).isoformat()
        hilla_title = "دەنگی تەقینەوە لە دەوروبەری شاری حللە بیستراوە"
        mosul_title = "بیستوونی دەنگی تەقینەوە لە دەوروبەری قەزای تەلەعفەر لە ڕۆژئاوای مووسڵ"

        assert has_distinct_city_mismatch(hilla_title, mosul_title) is True

        dedup = SemanticDeduplicator(db=MagicMock(), api_key="", base_backoff=0.0)
        cand = Article(
            id=202,
            original_url="https://t.me/SabrenNewss/202",
            canonical_url="https://t.me/SabrenNewss/202",
            original_title="Sound of explosion heard near Hilla city",
            translated_title=hilla_title,
            translated_summary="دەنگی تەقینەوەیەک لە دەوروبەری شاری حللە لە پارێزگای بابل بیستراوە.",
            source_name="Sabereen News",
            published_at=now_iso,
        )
        history = [
            {
                "id": 101,
                "original_title": "Explosion heard near Tal Afar west of Mosul",
                "translated_title": mosul_title,
                "translated_summary": "سەرچاوەکان باسی بیستنی دەنگی تەقینەوە لە دەوروبەری قەزای تەلەعفەر دەکەن.",
                "source_name": "Al Jazeera",
                "published_at": now_iso,
                "telegram_message_id": 5001,
            }
        ]
        res = await dedup.check_post_translation_duplicate(cand, recent_history=history)
        assert res.is_duplicate is False

    @pytest.mark.asyncio
    async def test_abhar_vs_isfahan_casualties_not_duplicate(self):
        from datetime import datetime, timezone
        from processing.deduplicator import SemanticDeduplicator, has_distinct_city_mismatch
        from storage.models import Article

        now_iso = datetime.now(timezone.utc).isoformat()
        abhar_title = "ژمارەی قوربانیانی هێرشەکەی سەر یەکە پیشەسازییەکانی ئەبهر بەرز بووەوە"
        isfahan_title = (
            "بەرپرسانی ئیسفهان لە ئێران ڕایانگەیاند کە ژمارەی کوانییەکانی هێرشەکە "
            "بۆ سەر پارێزگاکە بۆ 10 کەس بەرز بووەوە"
        )

        assert has_distinct_city_mismatch(abhar_title, isfahan_title) is True

        dedup = SemanticDeduplicator(db=MagicMock(), api_key="", base_backoff=0.0)
        cand = Article(
            id=204,
            original_url="https://t.me/IRNA_1313/204",
            canonical_url="https://t.me/IRNA_1313/204",
            original_title="Casualties rise in Abhar industrial attack",
            translated_title=abhar_title,
            translated_summary="لە ئەنجامی هێرشەکەی سەر یەکە پیشەسازییەکانی ئەبهر ژمارەی قوربانیانی بەرز بووەوە.",
            source_name="IRNA",
            published_at=now_iso,
        )
        history = [
            {
                "id": 103,
                "original_title": "Isfahan attack death toll rises to 10",
                "translated_title": isfahan_title,
                "translated_summary": "بەرپرسانی پارێزگای ئیسفهان ڕایانگەیاند ژمارەی قوربانییەکانی هێرشەکە گەیشتە 10 کەس.",
                "source_name": "Mehrnews",
                "published_at": now_iso,
                "telegram_message_id": 5002,
            }
        ]
        res = await dedup.check_post_translation_duplicate(cand, recent_history=history)
        assert res.is_duplicate is False

    @pytest.mark.asyncio
    async def test_same_muscat_embassy_strike_still_blocked_as_duplicate(self):
        from datetime import datetime, timezone
        from processing.deduplicator import SemanticDeduplicator, has_distinct_city_mismatch
        from storage.models import Article

        now_iso = datetime.now(timezone.utc).isoformat()
        title_a = "هێرشی مووشەکی بۆ سەر باڵیۆزخانەی ئەمریکا لە مەسقەت"
        title_b = "باڵیۆزخانەی ئەمریکا لە مەسقەت بە مووشەک کرایە ئامانج"

        assert has_distinct_city_mismatch(title_a, title_b) is False

        dedup = SemanticDeduplicator(db=MagicMock(), api_key="", base_backoff=0.0)
        cand = Article(
            id=302,
            original_url="https://t.me/AjaNews/302",
            canonical_url="https://t.me/AjaNews/302",
            original_title="Missile strike targets US embassy in Muscat",
            translated_title=title_a,
            translated_summary="مووشەکێک باڵیۆزخانەی ئەمریکای لە مەسقەتی پایتەختی عومان کردە ئامانج.",
            source_name="Al Jazeera",
            published_at=now_iso,
        )
        history = [
            {
                "id": 301,
                "original_title": "US embassy in Muscat hit by missile",
                "translated_title": title_b,
                "translated_summary": "هێرشێکی مووشەکی کرایە سەر باڵیۆزخانەی ئەمریکا لە مەسقەت لە عومان.",
                "source_name": "Reuters",
                "published_at": now_iso,
                "telegram_message_id": 6001,
            }
        ]
        res = await dedup.check_post_translation_duplicate(cand, recent_history=history)
        assert res.is_duplicate is True

