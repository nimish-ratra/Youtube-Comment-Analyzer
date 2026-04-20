"""
data_fetcher.py
---------------
Handles fetching YouTube comments using youtube-comment-downloader and 
fetching video metadata using yt-dlp. No API keys required!

Public interface
----------------
fetch_comments(video_id, max_comments, progress_callback) -> pd.DataFrame
get_video_metadata(video_id) -> dict
"""

import time
import logging
from typing import Dict, Any, List

import pandas as pd
from youtube_comment_downloader import YoutubeCommentDownloader
import yt_dlp

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Comment Fetching
# ---------------------------------------------------------------------------

def fetch_comments(
    video_id: str,
    max_comments: int = 500,
    include_replies: bool = True,
    progress_callback=None,
) -> pd.DataFrame:
    """
    Fetch YouTube comments using youtube-comment-downloader.

    Args:
        video_id:         YouTube video ID (11 characters).
        max_comments:     Maximum number of comments (+ replies) to fetch.
        include_replies:  Whether to include replies.
        progress_callback: Optional callable(fetched_count, max_count).

    Returns:
        pandas DataFrame with comment data. Empty if nothing could be fetched.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    downloader = YoutubeCommentDownloader()
    
    rows: List[Dict[str, Any]] = []
    fetched = 0
    
    try:
        # get_comments returns a generator
        # sort_by: 0 for Popular, 1 for Recent
        comments = downloader.get_comments(video_id, sort_by=0)
        
        for comment in comments:
            if fetched >= max_comments:
                break
                
            # If we don't want replies and this is a reply, skip it
            # The downloader sometimes yields replies right after the parent comment
            is_reply = 'reply' in comment and comment['reply']
            if not include_replies and is_reply:
                continue

            # Convert time parsing appropriately if needed
            like_count = 0
            try:
                # The downloader returns votes as strings like "1.2K" or "500"
                votes = str(comment.get('votes', '0')).upper()
                if 'K' in votes:
                    like_count = int(float(votes.replace('K', '')) * 1000)
                elif 'M' in votes:
                    like_count = int(float(votes.replace('M', '')) * 1000000)
                else:
                    like_count = int(votes)
            except Exception:
                pass

            row = {
                "comment_id": comment.get("cid", f"cid_{fetched}"),
                "video_id": video_id,
                "author": comment.get("author", ""),
                "text": comment.get("text", ""),
                "like_count": like_count,
                "reply_count": 0,  # Not perfectly provided by downloader
                "published_at": comment.get("time_parsed", comment.get("time")),
                "updated_at": None,
                "is_reply": is_reply,
                "parent_id": None, # If it's a reply, it's hard to link exactly without full thread parsing
            }
            
            rows.append(row)
            fetched += 1
            
            if progress_callback and fetched % 10 == 0:
                progress_callback(fetched, max_comments)
                
    except Exception as exc:
        logger.warning(f"Error while fetching comments: {exc}")
        if not rows:
            raise RuntimeError(f"Failed to fetch comments: {exc}")

    if progress_callback:
        progress_callback(fetched, max_comments)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# Video metadata
# ---------------------------------------------------------------------------

def get_video_metadata(video_id: str) -> Dict[str, Any]:
    """
    Retrieve video metadata (title, channel, view count, etc.) using yt-dlp.

    Args:
        video_id: YouTube video ID.

    Returns:
        Dict with keys: title, channel_title, description, view_count,
        like_count, comment_count, published_at, thumbnail_url.
    """
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts = {
        'quiet': True,
        'skip_download': True,
        'extract_flat': False, # We need the details
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            
            if not info:
                return {}
                
            return {
                "title": info.get("title", ""),
                "channel_title": info.get("uploader", ""),
                "description": info.get("description", ""),
                "view_count": info.get("view_count", 0),
                "like_count": info.get("like_count", 0),
                "comment_count": info.get("comment_count", 0),
                "published_at": info.get("upload_date", ""), # YYYYMMDD
                "thumbnail_url": info.get("thumbnail", ""),
            }
    except Exception as exc:
        logger.warning(f"Failed to fetch video metadata with yt-dlp: {exc}")
        return {}
