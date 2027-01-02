"""
Mocked unit tests (no live network calls) for:
  1. Lean realtime startup catch-up (max 5/channel, 15m Telegram / 30m RSS filter).
  2. GitHub Actions `.github/workflows/news_bot.yml` `--duration 295` and
     `.github/workflows/nightly_digest.yml` validity (`0 19 * * *`, `workflow_dispatch`).
  3. Flash Breaking mode (< 220 chars omits `بۆچی گرنگە`; >= 220 chars keeps it).
  4. Automated Nightly Digest (`--nightly-digest`): 5-bullet Sorani recap in 1 LLM call,
     exits cleanly without posting when < 3 stories exist.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

from core.engine import NewsEngine
from core.nightly_digest import (
    NIGHTLY_DIGEST_FOOTER,
    NIGHTLY_DIGEST_HEADER,
    run_nightly_digest,
)
import main as main_mod
from processing.content_formatter import ContentFormatter
from processing.translator import GeminiTranslationProvider, is_flash_breaking_source
from sources.base import RawArticle
from storage.models import Article


def _make_raw(title: str, age_minutes: float, url: str) -> RawArticle:
    pub = (datetime.now(timezone.utc) - timedelta(minutes=age_minutes)).isoformat()
    return RawArticle(
        url=url,
        title=title,
        summary="Sample summary text for catch-up filtering check.",
        source_name="TestSource",
        publication_date=pub,
    )


def _make_published_article(idx: int, score: float = 8.5, title: str = "") -> Article:
    now_iso = datetime.now(timezone.utc).isoformat()
    return Article(
        id=idx,
        canonical_url=f"https://example.com/story-{idx}",
        original_url=f"https://example.com/story-{idx}",
        original_title=f"Story {idx}",
        translated_title=title or f"هەواڵی گرنگی ژمارە {idx} سەبارەت بە ڕووداوە نێودەوڵەتییەکان",
        translated_summary=f"پوختەی هەواڵی ژمارە {idx} لە ماوەی 24 کاتژمێری ڕابردوودا بڵاوکرایەوە.",
        importance_score=score,
        is_breaking=(idx == 1),
        event_fingerprint=f"fp-{idx}",
        published_at=now_iso,
        discovered_at=now_iso,
    )


@pytest.mark.asyncio
async def test_realtime_catchup_caps_telegram_to_5_and_15min_and_rss_to_30min():
    engine = NewsEngine()
    engine._db = MagicMock()
    engine._db.update_source_status = AsyncMock()

    tg_source = MagicMock()
    tg_source.name = "TelegramPublicWeb"
    tg_source.source_type = "telegram_web"
    tg_source.fetch_articles = AsyncMock(
        return_value=[
            _make_raw("Fresh TG", 5, "https://t.me/chan/1"),
            _make_raw("Stale TG", 22, "https://t.me/chan/2"),
        ]
    )

    rss_source = MagicMock()
    rss_source.name = "ReutersRSS"
    rss_source.source_type = "rss"
    rss_source.fetch_articles = AsyncMock(
        return_value=[
            _make_raw("Fresh RSS", 18, "https://reuters.com/1"),
            _make_raw("Stale RSS", 45, "https://reuters.com/2"),
        ]
    )

    tg_out = await engine._fetch_from_source(tg_source, catchup_mode=True)
    rss_out = await engine._fetch_from_source(rss_source, catchup_mode=True)

    tg_source.fetch_articles.assert_awaited_once_with(max_age_hours=0.25, limit_per_channel=5)
    assert [r.title for r in tg_out] == ["Fresh TG"]
    assert [r.title for r in rss_out] == ["Fresh RSS"]


@pytest.mark.asyncio
async def test_flash_breaking_omits_why_it_matters_under_220_chars_and_keeps_it_for_long_stories():
    short_title = "عاجل | انفجار قرب مطار أربيل"
    short_summary = "سماع دوي انفجار قوي قرب محيط مطار أربيل الدولي."
    assert is_flash_breaking_source(short_title, short_summary) is True

    long_title = "BREAKING | Regional air defenses intercept barrage of missiles and drones overnight"
    long_summary = (
        "Defense ministries across the region reported that multiple waves of ballistic missiles "
        "and attack drones were launched overnight toward military installations, triggering "
        "air-raid sirens, commercial flight diversions, and emergency diplomatic consultations "
        "across several capitals pending official casualty and damage assessments."
    )
    assert is_flash_breaking_source(long_title, long_summary) is False

    provider = GeminiTranslationProvider(api_key="test-key", base_backoff=0.0)
    captured_max_tokens: list[int] = []
    captured_prompts: list[str] = []

    async def _fake_gen_json(*, system_prompt, user_content, temperature=0.05, max_tokens=950, skip_pacing=True):
        captured_max_tokens.append(max_tokens)
        captured_prompts.append(user_content)
        return {
            "score": 9.5,
            "is_breaking": True,
            "category": "kurdistan",
            "region": "kurdistan_bashur",
            "event_key": "erbil_airport_explosion",
            "event_entities": ["erbil", "airport", "explosion"],
            "update_type": "new_story",
            "reason": "Breaking security alert.",
            "title": "تەقینەوەیەک لە نزیک فڕۆکەخانەی هەولێر ڕوویدا",
            "summary": (
                "دەنگی تەقینەوەیەکی بەهێز لە دەوروبەری فڕۆکەخانەی نێودەوڵەتیی هەولێر بیسترا. "
                "هێزە ئەمنییەکان گەیشتنە شوێنەکە و لێکۆڵینەوە دەستی پێ کرد."
            ),
            "why_it_matters": "ئەم ڕووداوە کاریگەریی ڕاستەوخۆی لەسەر ئاسایشی هەرێمی کوردستان هەیە.",
        }

    provider._client.generate_json = AsyncMock(side_effect=_fake_gen_json)

    short_res = await provider.evaluate_and_translate_article(
        title=short_title, summary=short_summary, source_name="AlHadath"
    )
    assert short_res["why_it_matters"] == ""
    assert captured_max_tokens[0] == 500
    assert "FLASH BREAKING MODE" in captured_prompts[0]

    long_res = await provider.evaluate_and_translate_article(
        title=long_title, summary=long_summary, source_name="Reuters"
    )
    assert long_res["why_it_matters"] != ""
    assert captured_max_tokens[1] == 950
    assert "FLASH BREAKING MODE" not in captured_prompts[1]

    # Formatter also enforces omitting `بۆچی گرنگە` on short breaking alerts
    formatter = ContentFormatter()
    short_art = Article(
        original_title=short_title,
        original_summary=short_summary,
        translated_title=short_res["translated_title"],
        translated_summary=short_res["translated_summary"],
        importance_score=9.5,
        is_breaking=True,
        category="kurdistan",
        why_it_matters="ئەم دەقە دەبێت لە دۆخی فلاش بڕیکینگدا لا ببرێت.",
    )
    assert "بۆچی گرنگە" not in formatter.format_caption(short_art)

    long_art = Article(
        original_title=long_title,
        original_summary=long_summary,
        translated_title="بەرگریی ئاسمانیی ناوچەکە شەپۆلێک مووشەک و درۆنی بەرپەرچ دایەوە",
        translated_summary="وەزارەتەکانی بەرگری لە ناوچەکە ڕایانگەیاند کە چەندین مووشەک و درۆن بەرپەرچ دراونەتەوە.",
        importance_score=9.5,
        is_breaking=True,
        category="military_conflict",
        why_it_matters="ئەم پەرەسەندنە گرژییە سەربازییەکانی ناوچەکە زیاتر دەکات.",
    )
    assert "بۆچی گرنگە" in formatter.format_caption(long_art)


@pytest.mark.asyncio
async def test_nightly_digest_publishes_5_bullets_in_one_call_and_skips_under_3():
    # 1. Fewer than 3 stories -> 0 LLM calls, no Telegram post, returns False cleanly
    small_db = MagicMock()
    small_db.get_published_articles_last_24h = AsyncMock(
        return_value=[_make_published_article(1), _make_published_article(2)]
    )
    mock_pub = MagicMock()
    mock_pub.initialize = AsyncMock()
    mock_pub._bot = MagicMock()
    mock_pub._bot.send_message = AsyncMock()
    mock_pub._channel_id = "@KurdishGlobalNews"
    mock_client = MagicMock()
    mock_client.generate_json = AsyncMock()

    skipped = await run_nightly_digest(
        db=small_db, publisher=mock_pub, gemini_client=mock_client
    )
    assert skipped is False
    mock_client.generate_json.assert_not_awaited()
    mock_pub._bot.send_message.assert_not_awaited()

    # 2. 6 stories -> 1 single LLM call, formatted 5 bullets, ASCII digits, no URLs, silent=False
    full_db = MagicMock()
    full_db.get_published_articles_last_24h = AsyncMock(
        return_value=[_make_published_article(i, score=9.5 - i * 0.2) for i in range(1, 7)]
    )
    mock_client.generate_json = AsyncMock(
        return_value={
            "bullets": [
                "هێرشێکی ئاسمانی کرایە سەر بنکەیەکی سەربازی لە ناوچەکە و زیانی ماددی لێ کەوتەوە. https://spam.example/1",
                "وەزارەتی دەرەوەی عێراق ڕاگەیەندراوێکی سەبارەت بە دۆخی ئەمنی بڵاوکردەوە.",
                "لە ماوەی ۲٤ کاتژمێردا ٣ کۆبوونەوەی دیپلۆماسیی گرنگ ئەنجام دران.",
                "ئەنجوومەنی ئاسایش گفتوگۆی لەسەر پەرەسەندنە نوێیەکان کرد.",
                "بەرپرسانی هەرێمی کوردستان جەختیان لە پاراستنی سەقامگیری کردەوە.",
                "ئەم خاڵەی شەشەم نابێت لە پێنج خاڵەکەدا دەربکەوێت.",
            ]
        }
    )

    published = await run_nightly_digest(
        db=full_db, publisher=mock_pub, gemini_client=mock_client
    )
    assert published is True
    assert mock_client.generate_json.await_count == 1
    mock_pub._bot.send_message.assert_awaited_once()
    call_kwargs = mock_pub._bot.send_message.call_args.kwargs
    assert call_kwargs["disable_notification"] is False
    msg_text = call_kwargs["text"]
    assert msg_text.startswith(NIGHTLY_DIGEST_HEADER)
    assert msg_text.endswith(NIGHTLY_DIGEST_FOOTER)
    assert "1. " in msg_text and "5. " in msg_text
    assert "6. " not in msg_text
    assert "24" in msg_text and "3" in msg_text
    assert "۲٤" not in msg_text and "٣" not in msg_text
    assert "https://" not in msg_text

    # CLI parser recognizes `--nightly-digest`
    parsed = main_mod.parse_args(["--nightly-digest"])
    assert parsed.nightly_digest is True


def test_workflows_duration_295_and_nightly_digest_yaml_valid():
    workflows_dir = Path(__file__).resolve().parents[2] / ".github" / "workflows"
    news_bot_text = (workflows_dir / "news_bot.yml").read_text(encoding="utf-8")
    assert "--duration 295" in news_bot_text
    assert "--duration 280" not in news_bot_text

    nightly_raw = (workflows_dir / "nightly_digest.yml").read_text(encoding="utf-8")
    nightly_cfg = yaml.safe_load(nightly_raw)
    assert isinstance(nightly_cfg, dict)
    on_block = nightly_cfg.get("on") if "on" in nightly_cfg else nightly_cfg.get(True)
    assert "workflow_dispatch" in on_block
    schedules = on_block.get("schedule") or []
    assert any(item.get("cron") == "0 19 * * *" for item in schedules)
    assert "python main.py --nightly-digest" in nightly_raw
