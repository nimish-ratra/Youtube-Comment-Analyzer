"""
data_fetcher.py
---------------
Handles fetching YouTube comments via the YouTube Data API v3 (primary)
and a requests-based HTML scraping fallback (when no API key is available).

Public interface
----------------
fetch_comments(video_id, max_comments, api_key) -> pd.DataFrame
get_video_metadata(video_id, api_key) -> dict
"""

import re
import time
import logging
from typing import Optional, Dict, Any, List

import requests
import pandas as pd
import streamlit as st

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
DEFAULT_MAX_COMMENTS = 500
API_PAGE_SIZE = 100  # Max allowed by the API per page


# ---------------------------------------------------------------------------
# YouTube Data API v3 helpers
# ---------------------------------------------------------------------------


def _build_comment_thread_params(
    video_id: str,
    api_key: str,
    page_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Build query parameters for the commentThreads.list endpoint."""
    params: Dict[str, Any] = {
        "part": "snippet,replies",
        "videoId": video_id,
        "maxResults": API_PAGE_SIZE,
        "textFormat": "plainText",
        "key": api_key,
        "order": "relevance",
    }
    if page_token:
        params["pageToken"] = page_token
    return params


def _parse_comment_item(item: Dict[str, Any], video_id: str) -> Dict[str, Any]:
    """
    Extract a flat dict of fields from a single commentThread item returned
    by the YouTube Data API.

    Args:
        item:     Raw item dict from the API response.
        video_id: The video ID the comment belongs to.

    Returns:
        Flat dict with comment metadata and text.
    """
    top = item["snippet"]["topLevelComment"]["snippet"]
    return {
        "comment_id": item["snippet"]["topLevelComment"]["id"],
        "video_id": video_id,
        "author": top.get("authorDisplayName", ""),
        "text": top.get("textDisplay", ""),
        "like_count": int(top.get("likeCount", 0)),
        "reply_count": int(item["snippet"].get("totalReplyCount", 0)),
        "published_at": top.get("publishedAt", ""),
        "updated_at": top.get("updatedAt", ""),
        "is_reply": False,
        "parent_id": None,
    }


def _parse_reply_item(reply: Dict[str, Any], video_id: str, parent_id: str) -> Dict[str, Any]:
    """
    Extract a flat dict from a single reply item within a commentThread.

    Args:
        reply:     Raw reply dict from the API response.
        video_id:  The video ID the reply belongs to.
        parent_id: Comment ID of the parent top-level comment.

    Returns:
        Flat dict with reply metadata and text.
    """
    s = reply["snippet"]
    return {
        "comment_id": reply["id"],
        "video_id": video_id,
        "author": s.get("authorDisplayName", ""),
        "text": s.get("textDisplay", ""),
        "like_count": int(s.get("likeCount", 0)),
        "reply_count": 0,
        "published_at": s.get("publishedAt", ""),
        "updated_at": s.get("updatedAt", ""),
        "is_reply": True,
        "parent_id": parent_id,
    }


def fetch_comments_api(
    video_id: str,
    api_key: str,
    max_comments: int = DEFAULT_MAX_COMMENTS,
    include_replies: bool = True,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Fetch comments from the YouTube Data API v3 using pagination.

    Args:
        video_id:         YouTube video ID (11 chars).
        api_key:          YouTube Data API v3 key.
        max_comments:     Maximum total comments (top-level + replies) to fetch.
        include_replies:  Whether to include replies to top-level comments.
        progress_callback: Optional callable(current, total) for progress updates.

    Returns:
        DataFrame with columns: comment_id, video_id, author, text,
        like_count, reply_count, published_at, updated_at, is_reply, parent_id.

    Raises:
        RuntimeError: On API errors such as disabled comments, private video, etc.
    """
    all_rows: List[Dict[str, Any]] = []
    page_token: Optional[str] = None
    fetched = 0

    session = requests.Session()

    while fetched < max_comments:
        params = _build_comment_thread_params(video_id, api_key, page_token)
        try:
            resp = session.get(
                f"{YOUTUBE_API_BASE}/commentThreads",
                params=params,
                timeout=20,
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Network error while contacting YouTube API: {exc}") from exc

        if resp.status_code == 403:
            data = resp.json()
            reason = (
                data.get("error", {})
                .get("errors", [{}])[0]
                .get("reason", "unknown")
            )
            if reason == "commentsDisabled":
                raise RuntimeError(
                    "Comments are disabled for this video."
                )
            if reason in ("forbidden", "quotaExceeded"):
                raise RuntimeError(
                    f"API returned 403 ({reason}). Check your quota or key permissions."
                )
            raise RuntimeError(f"API returned 403: {data.get('error', {}).get('message', '')}")

        if resp.status_code == 404:
            raise RuntimeError(
                "Video not found. It may be private, deleted, or the ID is incorrect."
            )

        if resp.status_code != 200:
            raise RuntimeError(
                f"Unexpected API response {resp.status_code}: {resp.text[:300]}"
            )

        data = resp.json()
        items = data.get("items", [])

        for item in items:
            if fetched >= max_comments:
                break

            row = _parse_comment_item(item, video_id)
            all_rows.append(row)
            fetched += 1

            # Collect inline replies (up to 5 from the thread response)
            if include_replies and fetched < max_comments:
                replies = (
                    item.get("replies", {}).get("comments", [])
                )
                for reply in replies:
                    if fetched >= max_comments:
                        break
                    all_rows.append(
                        _parse_reply_item(reply, video_id, row["comment_id"])
                    )
                    fetched += 1

        if progress_callback:
            progress_callback(fetched, max_comments)

        page_token = data.get("nextPageToken")
        if not page_token:
            break  # No more pages

        # Polite delay to avoid hammering the API
        time.sleep(0.1)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    df["updated_at"] = pd.to_datetime(df["updated_at"], errors="coerce", utc=True)
    return df


# ---------------------------------------------------------------------------
# Video metadata via API
# ---------------------------------------------------------------------------


def get_video_metadata(video_id: str, api_key: str) -> Dict[str, Any]:
    """
    Retrieve video metadata (title, channel, description, stats) via API.

    Args:
        video_id: YouTube video ID.
        api_key:  YouTube Data API v3 key.

    Returns:
        Dict with keys: title, channel_title, description, view_count,
        like_count, comment_count, published_at, thumbnail_url.
        Returns empty dict on failure.
    """
    try:
        resp = requests.get(
            f"{YOUTUBE_API_BASE}/videos",
            params={
                "part": "snippet,statistics",
                "id": video_id,
                "key": api_key,
            },
            timeout=15,
        )
        if resp.status_code != 200 or not resp.json().get("items"):
            return {}
        item = resp.json()["items"][0]
        snippet = item.get("snippet", {})
        stats = item.get("statistics", {})
        thumbs = snippet.get("thumbnails", {})
        thumb_url = (
            thumbs.get("maxres", thumbs.get("high", thumbs.get("default", {})))
            .get("url", "")
        )
        return {
            "title": snippet.get("title", ""),
            "channel_title": snippet.get("channelTitle", ""),
            "description": snippet.get("description", ""),
            "view_count": int(stats.get("viewCount", 0)),
            "like_count": int(stats.get("likeCount", 0)),
            "comment_count": int(stats.get("commentCount", 0)),
            "published_at": snippet.get("publishedAt", ""),
            "thumbnail_url": thumb_url,
        }
    except Exception as exc:
        logger.warning("Failed to fetch video metadata: %s", exc)
        return {}


# ---------------------------------------------------------------------------
# Fallback scraping (no API key)
# ---------------------------------------------------------------------------


def fetch_comments_scrape(
    video_id: str,
    max_comments: int = 100,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Minimal fallback comment fetcher using YouTube's internal continuation API.
    This does not require an API key but is fragile and may break if YouTube
    changes its internal web API.

    IMPORTANT: This method is provided as a best-effort fallback only.
    It does not support replies and is limited in reliability.

    Args:
        video_id:         YouTube video ID.
        max_comments:     Maximum number of top-level comments to attempt.
        progress_callback: Optional callable(current, total).

    Returns:
        DataFrame with at minimum: comment_id, text, author, like_count,
        reply_count, published_at, is_reply, parent_id columns.
        Returns empty DataFrame on failure.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    rows: List[Dict[str, Any]] = []

    try:
        session = requests.Session()
        resp = session.get(url, headers=headers, timeout=20)
        if resp.status_code != 200:
            return pd.DataFrame()

        page_text = resp.text

        # Extract ytInitialData JSON from the page
        match = re.search(r"var ytInitialData\s*=\s*(\{.+?\});\s*</script>", page_text, re.DOTALL)
        if not match:
            logger.warning("Scrape fallback: could not find ytInitialData in page.")
            return pd.DataFrame()

        import json
        yt_data = json.loads(match.group(1))

        # Walk into the continuation token path (fragile — YouTube changes this)
        def _dig(d, *keys):
            for k in keys:
                if isinstance(d, dict):
                    d = d.get(k, {})
                elif isinstance(d, list) and isinstance(k, int):
                    d = d[k] if len(d) > k else {}
                else:
                    return None
            return d

        # Try to locate comment section continuation
        contents = _dig(yt_data, "contents", "twoColumnWatchNextResults",
                        "results", "results", "contents")
        if not contents:
            return pd.DataFrame()

        # Find the continuation token
        continuation = None
        for section in contents:
            sr = section.get("itemSectionRenderer", {})
            for c in sr.get("contents", []):
                ct = c.get("continuationItemRenderer", {})
                ep = ct.get("continuationEndpoint", {})
                token = ep.get("continuationCommand", {}).get("token")
                if token:
                    continuation = token
                    break

        if not continuation:
            logger.warning("Scrape fallback: no continuation token found.")
            return pd.DataFrame()

        # Extract API key from page (innertubeApiKey)
        api_key_match = re.search(r'"INNERTUBE_API_KEY"\s*:\s*"([^"]+)"', page_text)
        innertube_key = api_key_match.group(1) if api_key_match else "AIzaSyAO_FJ2SlqU8Q4STEHLGCilw_Y9_11qcW8"

        client_version_match = re.search(r'"clientVersion"\s*:\s*"([^"]+)"', page_text)
        client_version = client_version_match.group(1) if client_version_match else "2.20240101.00.00"

        comments_url = f"https://www.youtube.com/youtubei/v1/next?key={innertube_key}"
        payload = {
            "context": {
                "client": {
                    "clientName": "WEB",
                    "clientVersion": client_version,
                    "hl": "en",
                    "gl": "US",
                }
            },
            "continuation": continuation,
        }

        fetched = 0
        for _ in range(min(10, max_comments // 20 + 1)):
            if fetched >= max_comments:
                break

            r = session.post(comments_url, json=payload, headers=headers, timeout=20)
            if r.status_code != 200:
                break

            cdata = r.json()
            # Navigate to comment renderers
            actions = cdata.get("onResponseReceivedEndpoints", [])
            next_token = None

            for action in actions:
                append = action.get("appendContinuationItemsAction", {})
                items = append.get("continuationItems", [])
                for ci in items:
                    cr = ci.get("commentThreadRenderer", {})
                    comment = cr.get("comment", {}).get("commentRenderer", {})
                    if comment:
                        text_runs = comment.get("contentText", {}).get("runs", [])
                        text = "".join(r.get("text", "") for r in text_runs)
                        author = comment.get("authorText", {}).get("simpleText", "")
                        likes_text = comment.get("voteCount", {}).get("simpleText", "0")
                        try:
                            likes = int(re.sub(r"[^0-9]", "", likes_text) or 0)
                        except Exception:
                            likes = 0
                        rows.append({
                            "comment_id": comment.get("commentId", f"scraped_{fetched}"),
                            "video_id": video_id,
                            "author": author,
                            "text": text,
                            "like_count": likes,
                            "reply_count": 0,
                            "published_at": None,
                            "updated_at": None,
                            "is_reply": False,
                            "parent_id": None,
                        })
                        fetched += 1
                        if fetched >= max_comments:
                            break

                    # Check for next-page continuation
                    next_ci = ci.get("continuationItemRenderer", {})
                    nep = next_ci.get("continuationEndpoint", {})
                    nt = nep.get("continuationCommand", {}).get("token")
                    if nt:
                        next_token = nt

            if progress_callback:
                progress_callback(fetched, max_comments)

            if not next_token:
                break
            payload["continuation"] = next_token
            time.sleep(0.5)

    except Exception as exc:
        logger.warning("Scrape fallback failed: %s", exc)

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def fetch_comments(
    video_id: str,
    max_comments: int = DEFAULT_MAX_COMMENTS,
    api_key: Optional[str] = None,
    include_replies: bool = True,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Fetch YouTube comments for a given video.

    Tries the official YouTube Data API v3 first. Falls back to a
    scraping approach if no API key is provided.

    Args:
        video_id:         YouTube video ID (11 characters).
        max_comments:     Maximum number of comments (+ replies) to fetch.
        api_key:          YouTube Data API v3 key. If None or empty, the
                          scraping fallback is used.
        include_replies:  Whether to include replies (API mode only).
        progress_callback: Optional callable(fetched_count, max_count).

    Returns:
        pandas DataFrame with comment data. Empty if nothing could be fetched.

    Raises:
        RuntimeError: On unrecoverable API errors (e.g., disabled comments).
    """
    if api_key:
        return fetch_comments_api(
            video_id=video_id,
            api_key=api_key,
            max_comments=max_comments,
            include_replies=include_replies,
            progress_callback=progress_callback,
        )
    else:
        return fetch_comments_scrape(
            video_id=video_id,
            max_comments=min(max_comments, 200),  # cap scraper to 200
            progress_callback=progress_callback,
        )
