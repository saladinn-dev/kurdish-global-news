"""
Kurdish Global News Bot — Automated Nightly Digest (`--nightly-digest`)

Runs daily at 10:00 PM Erbil/Baghdad time (19:00 UTC) via GitHub Actions:
  1. Fetches published articles from the last 24 hours from storage (Supabase/SQLite).
  2. Exits cleanly with no Telegram post when fewer than 3 stories exist.
  3. Selects the top 5–6 highest-scoring distinct stories.
  4. Makes ONE single Gemini call (using the `gemini-3.1-flash-lite`-first router) to
     produce 5 crisp numbered Sorani bullets (`1.` to `5.`, ASCII digits `0-9`, zero
     Persian/Arabic leaks, zero external links).
  5. Publishes the formatted digest to `@KurdishGlobalNews` with `disable_notification=False`.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

from config import CHANNEL_HANDLE
from processing.gemini_client import GeminiClient
from processing.sorani_linter import (
    check_foreign_token_leak,
    lint_sorani_text,
    normalize_numerals_to_ascii,
)
from storage import create_database
from storage.migrations import run_migrations
from storage.models import Article
from tg_bot.publisher import TelegramPublisher

logger = logging.getLogger("core.nightly_digest")

NIGHTLY_DIGEST_HEADER = "🌙 پوختەی گرنگترین هەواڵەکانی ئەمڕۆ"
NIGHTLY_DIGEST_FOOTER = "@KurdishGlobalNews"
MIN_NIGHTLY_DIGEST_ARTICLES = 3
MAX_NIGHTLY_CANDIDATES = 6
MAX_NIGHTLY_BULLETS = 5

_URL_STRIP_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[\d٠-٩۰-۹]+[.)\-–—]|[-•▪️▫️])\s*")

NIGHTLY_DIGEST_SYSTEM_PROMPT = (
    "You are the senior editor of Kurdish Global News (@KurdishGlobalNews), an independent, "
    "non-partisan Central Kurdish (Sorani) international news channel.\n"
    "Summarize the provided top stories from the last 24 hours into EXACTLY 5 concise, neutral "
    "Sorani Kurdish bullet points (numbered 1. to 5.).\n\n"
    "Strict Rules:\n"
    "- Write fluent, pure broadcast Sorani Kurdish (ZERO Persian or Arabic leaks such as که, به, له, "
    "نیروی, سپاه, ارتش, پهپاد, موشک, گزارش, قوات, عاجل, تاسیسات, مؤسسات).\n"
    "- ALWAYS use Western ASCII digits (0-9) — NEVER Persian (۰-۹) or Arabic-Indic (٠-٩) numerals.\n"
    "- Keep each bullet to ONE crisp factual sentence (max 180 chars) without partisan labels or "
    "propaganda (no دووژمن, دوژمن, زایۆنی, العدو, دشمن).\n"
    "- Copy person names and countries strictly from the provided stories (never invent or alter first names).\n"
    "- Include ZERO external URLs, links, or handles inside bullets.\n"
    "- Output JSON ONLY (no markdown fences): {\"bullets\": [\"...\", \"...\", \"...\", \"...\", \"...\"]}"
)


def select_top_nightly_stories(
    articles: list[Article],
    *,
    max_stories: int = MAX_NIGHTLY_CANDIDATES,
) -> list[Article]:
    """Sort published articles by score (then recency) and select up to `max_stories` distinct items."""
    ranked = sorted(
        articles or [],
        key=lambda a: (
            float(getattr(a, "importance_score", 0.0) or 0.0),
            1 if getattr(a, "is_breaking", False) else 0,
            str(getattr(a, "published_at", "") or getattr(a, "discovered_at", "") or ""),
        ),
        reverse=True,
    )
    selected: list[Article] = []
    seen_keys: set[str] = set()
    for art in ranked:
        title = (getattr(art, "translated_title", "") or getattr(art, "original_title", "") or "").strip()
        if not title:
            continue
        fp = str(getattr(art, "event_fingerprint", "") or getattr(art, "event_key", "") or "").strip().lower()
        norm_title = re.sub(r"\s+", " ", normalize_numerals_to_ascii(title)).strip().lower()[:60]
        dedup_key = fp or norm_title
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        selected.append(art)
        if len(selected) >= max_stories:
            break
    return selected


def _clean_bullet_line(raw: str) -> str:
    text = _URL_STRIP_RE.sub("", str(raw or "")).strip()
    text = _BULLET_LINE_RE.sub("", text).strip()
    text = normalize_numerals_to_ascii(text)
    cleaned, _ = lint_sorani_text(text, is_headline=False)
    cleaned = re.sub(r"\s+", " ", _URL_STRIP_RE.sub("", cleaned)).strip()
    return normalize_numerals_to_ascii(cleaned)


def format_nightly_digest_message(
    bullets: list[str],
    *,
    channel_handle: str = NIGHTLY_DIGEST_FOOTER,
) -> str:
    """Format up to 5 clean Sorani bullets with the required nightly digest header & footer."""
    cleaned_bullets: list[str] = []
    for raw in bullets or []:
        line = _clean_bullet_line(raw)
        if not line:
            continue
        has_leak, tokens = check_foreign_token_leak(line, "")
        if has_leak:
            logger.warning(
                "Nightly digest dropped bullet with foreign token leak (%s): %s",
                ",".join(tokens[:4]),
                line[:80],
            )
            continue
        cleaned_bullets.append(line)
        if len(cleaned_bullets) >= MAX_NIGHTLY_BULLETS:
            break

    if not cleaned_bullets:
        return ""

    numbered = "\n\n".join(f"{idx}. {line}" for idx, line in enumerate(cleaned_bullets, start=1))
    footer = (channel_handle or NIGHTLY_DIGEST_FOOTER).strip()
    return f"{NIGHTLY_DIGEST_HEADER}\n\n{numbered}\n\n{footer}"


def _build_digest_user_prompt(stories: list[Article]) -> str:
    lines: list[str] = []
    for idx, art in enumerate(stories, start=1):
        title = (getattr(art, "translated_title", "") or getattr(art, "original_title", "") or "").strip()
        summary = (getattr(art, "translated_summary", "") or getattr(art, "original_summary", "") or "").strip()
        summary_short = summary[:240].replace("\n", " ")
        lines.append(f"{idx}. {title} — {summary_short}")
    return (
        "Top published stories from the last 24 hours:\n"
        + "\n".join(lines)
        + "\n\nReturn strictly JSON: {\"bullets\": [5 concise Sorani Kurdish sentences]}."
    )


async def _publish_digest_text(publisher: Any, message_text: str) -> bool:
    """Send the nightly digest text message to the configured Telegram channel (silent=False)."""
    if hasattr(publisher, "initialize"):
        await publisher.initialize()
    bot = getattr(publisher, "_bot", None)
    channel_id = getattr(publisher, "_channel_id", None)
    if bot is None or not channel_id:
        logger.error("Nightly digest publisher missing initialized bot or channel_id.")
        return False
    await bot.send_message(
        chat_id=channel_id,
        text=message_text,
        disable_notification=False,
        disable_web_page_preview=True,
    )
    return True


async def run_nightly_digest(
    *,
    db: Optional[Any] = None,
    publisher: Optional[Any] = None,
    gemini_client: Optional[Any] = None,
    min_articles: int = MIN_NIGHTLY_DIGEST_ARTICLES,
) -> bool:
    """
    Generate and publish the 10:00 PM Erbil Nightly Digest in ONE Gemini call.
    Returns True if published, False if skipped (< min_articles) or failed cleanly.
    """
    owns_db = db is None
    active_db = db if db is not None else create_database()
    if owns_db:
        await active_db.connect()
        if getattr(active_db, "conn", None) is not None:
            await run_migrations(active_db.conn)

    active_publisher = publisher if publisher is not None else TelegramPublisher()
    active_client = gemini_client if gemini_client is not None else GeminiClient()
    owns_client = gemini_client is None

    try:
        if not hasattr(active_db, "get_published_articles_last_24h"):
            logger.warning("Storage backend lacks get_published_articles_last_24h; skipping nightly digest.")
            return False

        recent_articles = await active_db.get_published_articles_last_24h(limit=50)
        distinct_stories = select_top_nightly_stories(recent_articles or [], max_stories=MAX_NIGHTLY_CANDIDATES)
        if len(distinct_stories) < min_articles:
            logger.info(
                "Nightly digest skipped: only %d published story/stories in last 24h (< %d).",
                len(distinct_stories),
                min_articles,
            )
            return False

        data = await active_client.generate_json(
            system_prompt=NIGHTLY_DIGEST_SYSTEM_PROMPT,
            user_content=_build_digest_user_prompt(distinct_stories),
            temperature=0.1,
            max_tokens=700,
            skip_pacing=True,
        )

        raw_bullets = data.get("bullets") if isinstance(data, dict) else None
        if not isinstance(raw_bullets, list) or not raw_bullets:
            logger.warning("Nightly digest LLM returned empty/invalid bullets payload; skipping publish.")
            return False

        handle = (CHANNEL_HANDLE or NIGHTLY_DIGEST_FOOTER).strip() or NIGHTLY_DIGEST_FOOTER
        message_text = format_nightly_digest_message(
            [str(item) for item in raw_bullets],
            channel_handle=handle,
        )
        if not message_text:
            logger.warning("Nightly digest produced no clean Sorani bullets after linting; skipping publish.")
            return False

        sent = await _publish_digest_text(active_publisher, message_text)
        if sent:
            logger.info(
                "Nightly digest published cleanly (%d source stories -> %d bullets).",
                len(distinct_stories),
                min(len(raw_bullets), MAX_NIGHTLY_BULLETS),
            )
        return sent
    finally:
        if owns_client and hasattr(active_client, "cleanup"):
            try:
                await active_client.cleanup()
            except Exception:
                pass
        if owns_db and hasattr(active_db, "close"):
            try:
                await active_db.close()
            except Exception:
                pass
