"""
utils.py
--------
Utility functions used across the YouTube Comment Analyzer project.
Includes URL parsing, text preprocessing, caching helpers, and shared constants.
"""

import re
import os
import hashlib
import unicodedata
from urllib.parse import urlparse, parse_qs
from typing import Optional
import streamlit as st


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

YOUTUBE_URL_PATTERNS = [
    r"(?:https?://)?(?:www\.)?youtube\.com/watch\?.*v=([a-zA-Z0-9_-]{11})",
    r"(?:https?://)?(?:www\.)?youtu\.be/([a-zA-Z0-9_-]{11})",
    r"(?:https?://)?(?:www\.)?youtube\.com/shorts/([a-zA-Z0-9_-]{11})",
    r"(?:https?://)?(?:www\.)?youtube\.com/embed/([a-zA-Z0-9_-]{11})",
    r"(?:https?://)?(?:www\.)?youtube\.com/v/([a-zA-Z0-9_-]{11})",
    r"(?:https?://)?(?:www\.)?youtube\.com/live/([a-zA-Z0-9_-]{11})",
]

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F300-\U0001F5FF"  # symbols & pictographs
    "\U0001F680-\U0001F9FF"  # transport & map
    "\U00002702-\U000027B0"
    "\U000024C2-\U0001F251"
    "\U0001f926-\U0001f937"
    "\U00010000-\U0010ffff"
    "\u2640-\u2642"
    "\u2600-\u2B55"
    "\u200d"
    "\u23cf"
    "\u23e9"
    "\u231a"
    "\ufe0f"
    "\u3030"
    "]+",
    flags=re.UNICODE,
)

URL_PATTERN = re.compile(
    r"(https?://[^\s]+|www\.[^\s]+)",
    flags=re.IGNORECASE,
)

HASHTAG_PATTERN = re.compile(r"#\w+")

REPEATED_CHAR_PATTERN = re.compile(r"(.)\1{3,}")  # 4+ same chars in a row


# ---------------------------------------------------------------------------
# URL / Video ID Extraction
# ---------------------------------------------------------------------------


def extract_video_id(url: str) -> Optional[str]:
    """
    Extract a YouTube video ID from a variety of URL formats.

    Supports standard watch links, shortened youtu.be links, Shorts,
    embed links, and live links.

    Args:
        url: A raw string that may contain a YouTube URL.

    Returns:
        The 11-character video ID string, or None if extraction fails.
    """
    url = url.strip()
    for pattern in YOUTUBE_URL_PATTERNS:
        match = re.search(pattern, url)
        if match:
            return match.group(1)

    # Fallback: try stdlib parse_qs
    try:
        parsed = urlparse(url)
        video_id = parse_qs(parsed.query).get("v", [None])[0]
        if video_id and len(video_id) == 11:
            return video_id
    except Exception:
        pass

    return None


def build_youtube_url(video_id: str) -> str:
    """Build a canonical YouTube watch URL from a video ID."""
    return f"https://www.youtube.com/watch?v={video_id}"


# ---------------------------------------------------------------------------
# Text Preprocessing
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    """
    Lightly clean comment text for NLP analysis.
    - Strips leading/trailing whitespace
    - Normalises Unicode to NFC form
    - Removes control characters (keeps emoji)

    Args:
        text: Raw comment string.

    Returns:
        Cleaned string.
    """
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = unicodedata.normalize("NFC", text)
    # Remove non-printable control characters except newlines
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Cc" or ch == "\n")
    return text


def remove_urls(text: str) -> str:
    """Remove URLs from text, replacing them with a space."""
    return URL_PATTERN.sub(" ", text)


def remove_emojis(text: str) -> str:
    """Remove emoji characters from text."""
    return EMOJI_PATTERN.sub("", text)


def remove_hashtags(text: str) -> str:
    """Remove hashtag tokens from text."""
    return HASHTAG_PATTERN.sub("", text)


def normalise_for_nlp(text: str) -> str:
    """
    Full normalisation pipeline for NLP tasks.
    Removes URLs, hashtags, then strips extra whitespace.
    Emojis are intentionally kept for emotion/engagement metrics.
    """
    text = clean_text(text)
    text = remove_urls(text)
    text = remove_hashtags(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Engagement Feature Extractors
# ---------------------------------------------------------------------------


def count_emojis(text: str) -> int:
    """Return the number of emoji characters in a string."""
    return len(EMOJI_PATTERN.findall(text))


def has_url(text: str) -> bool:
    """Return True if the text contains any URL."""
    return bool(URL_PATTERN.search(text))


def has_hashtag(text: str) -> bool:
    """Return True if the text contains any hashtag."""
    return bool(HASHTAG_PATTERN.search(text))


def capitalisation_ratio(text: str) -> float:
    """
    Fraction of alphabetic characters that are uppercase.
    Returns 0.0 if there are no alphabetic characters.
    """
    alpha_chars = [ch for ch in text if ch.isalpha()]
    if not alpha_chars:
        return 0.0
    return sum(1 for ch in alpha_chars if ch.isupper()) / len(alpha_chars)


def punctuation_intensity(text: str) -> float:
    """
    Fraction of characters that are punctuation.
    Returns 0.0 for empty strings.
    """
    if not text:
        return 0.0
    punct_chars = [ch for ch in text if unicodedata.category(ch).startswith("P")]
    return len(punct_chars) / len(text)


def has_repeated_chars(text: str) -> bool:
    """Return True if text contains a run of 4+ identical consecutive characters."""
    return bool(REPEATED_CHAR_PATTERN.search(text))


def question_mark_count(text: str) -> int:
    """Count question marks in text."""
    return text.count("?")


def exclamation_count(text: str) -> int:
    """Count exclamation marks in text."""
    return text.count("!")


# ---------------------------------------------------------------------------
# Caching helpers (Streamlit-aware)
# ---------------------------------------------------------------------------


def make_cache_key(*args) -> str:
    """
    Create a deterministic MD5 cache key from arbitrary arguments.
    Useful for keying Streamlit session-state caches.
    """
    raw = "|".join(str(a) for a in args)
    return hashlib.md5(raw.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def fmt_number(n: int) -> str:
    """Format an integer with comma thousands separators."""
    return f"{n:,}"


def fmt_percent(value: float, decimals: int = 1) -> str:
    """Format a float as a percentage string."""
    return f"{value * 100:.{decimals}f}%"


def truncate(text: str, max_chars: int = 200) -> str:
    """Truncate text to max_chars, appending '…' if needed."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------


def get_env(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Read an environment variable, returning default if absent.
    Strips surrounding whitespace from the value.
    """
    val = os.environ.get(key, default)
    return val.strip() if isinstance(val, str) else val


def has_youtube_api_key() -> bool:
    """Return True if a non-empty YOUTUBE_API_KEY env var is set."""
    key = get_env("YOUTUBE_API_KEY")
    return bool(key)


def has_hf_token() -> bool:
    """Return True if a non-empty HUGGINGFACE_API_TOKEN env var is set."""
    token = get_env("HUGGINGFACE_API_TOKEN")
    return bool(token)
