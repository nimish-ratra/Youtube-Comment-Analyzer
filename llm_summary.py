"""
llm_summary.py
--------------
Uses the Hugging Face Inference API to generate a structured natural-language
summary of the YouTube comment analysis results.

The summary includes:
  - Overall viewer sentiment overview
  - Common praise points
  - Common complaints
  - Key themes and recurring subjects
  - Any controversy or conflict detected
  - Actionable insights for the video creator
  - Final polished conclusion paragraph
"""

import logging
import textwrap
from typing import Dict, Any, Optional, List

import requests

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

HF_INFERENCE_URL = "https://api-inference.huggingface.co/models/{model}"

# Primary model: instruction-tuned text generation (free tier)
DEFAULT_TEXT_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
# Fallback summarisation-only model (smaller, faster)
FALLBACK_SUMMARISER = "facebook/bart-large-cnn"

MAX_PROMPT_CHARS = 3500   # Keep prompt concise for free-tier models
SUMMARY_MAX_TOKENS = 900


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------


def _build_analysis_digest(stats: Dict[str, Any]) -> str:
    """
    Convert the analysis statistics dict into a compact text digest
    that can be included in the LLM prompt.

    Args:
        stats: Output dict from analysis.py's compute_all_stats().

    Returns:
        A short text block (< MAX_PROMPT_CHARS chars) describing the data.
    """
    lines: List[str] = []

    total = stats.get("total_comments", 0)
    lines.append(f"Total comments analysed: {total}")

    # Sentiment
    sent = stats.get("sentiment_counts", {})
    if sent:
        lines.append("Sentiment distribution: " + ", ".join(
            f"{k}: {v}" for k, v in sent.items()
        ))

    # Emotion
    emo = stats.get("emotion_counts", {})
    if emo:
        top_emo = sorted(emo.items(), key=lambda x: x[1], reverse=True)[:5]
        lines.append("Top emotions: " + ", ".join(f"{k}: {v}" for k, v in top_emo))

    # Toxicity
    tox = stats.get("toxicity_counts", {})
    if tox:
        lines.append("Toxicity: " + ", ".join(f"{k}: {v}" for k, v in tox.items()))

    # Intent
    intent = stats.get("intent_counts", {})
    if intent:
        top_i = sorted(intent.items(), key=lambda x: x[1], reverse=True)[:6]
        lines.append("Top intent types: " + ", ".join(f"{k}: {v}" for k, v in top_i))

    # Keywords
    kw = stats.get("top_keywords", [])
    if kw:
        lines.append("Top keywords: " + ", ".join(kw[:15]))

    # Bigrams
    bg = stats.get("top_bigrams", [])
    if bg:
        lines.append("Top bigrams: " + ", ".join(bg[:10]))

    # Sample comments
    samples = stats.get("sample_comments", {})
    if samples:
        for label, texts in list(samples.items())[:4]:
            snippet = texts[0][:120].replace("\n", " ") if texts else ""
            lines.append(f'Sample {label}: "{snippet}"')

    # Engagement
    eng = stats.get("engagement", {})
    if eng:
        avg_len = eng.get("avg_length", 0)
        emoji_ratio = eng.get("emoji_ratio", 0)
        lines.append(
            f"Avg comment length: {avg_len:.0f} chars; "
            f"Emoji usage: {emoji_ratio:.1%}"
        )

    digest = "\n".join(lines)
    return digest[:MAX_PROMPT_CHARS]


def _build_prompt(
    digest: str,
    video_title: str = "",
    channel: str = "",
) -> str:
    """
    Build the full instruct-format prompt for the LLM.

    Args:
        digest:      Text summary of the analysis stats.
        video_title: Optional video title.
        channel:     Optional channel name.

    Returns:
        Formatted prompt string.
    """
    context_header = ""
    if video_title:
        context_header += f'Video: "{video_title}"\n'
    if channel:
        context_header += f"Channel: {channel}\n"

    prompt = f"""<s>[INST] You are an expert YouTube analytics consultant.

{context_header}
Below is a statistical analysis of YouTube comments for a video:

{digest}

Based on the above data, write a detailed analysis report with the following sections:

1. **Overall Summary** – What do viewers think overall?
2. **Common Praise Points** – What do viewers appreciate most?
3. **Common Complaints** – What are the main criticisms?
4. **Key Themes & Recurring Subjects** – What topics keep coming up?
5. **Controversy or Conflict** – Any divisive topics or heated debates?
6. **Actionable Insights for the Creator** – Specific, practical advice.
7. **Final Conclusion** – A polished closing paragraph.

Write in a professional, insightful, and structured style. Use Markdown formatting. [/INST]"""

    return prompt


# ---------------------------------------------------------------------------
# Hugging Face API caller
# ---------------------------------------------------------------------------


def _call_hf_text_generation(
    prompt: str,
    model: str,
    hf_token: str,
    max_new_tokens: int = SUMMARY_MAX_TOKENS,
) -> str:
    """
    Call the Hugging Face Inference API for text generation.

    Args:
        prompt:         The full prompt string.
        model:          HF model repo ID.
        hf_token:       Hugging Face API token.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Generated text string.

    Raises:
        RuntimeError: If the API call fails.
    """
    url = HF_INFERENCE_URL.format(model=model)
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            "do_sample": True,
            "return_full_text": False,
        },
        "options": {"wait_for_model": True},
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error calling Hugging Face API: {exc}") from exc

    if resp.status_code == 503:
        raise RuntimeError(
            "The Hugging Face model is currently loading. Please wait a moment and retry."
        )
    if resp.status_code == 401:
        raise RuntimeError(
            "Invalid Hugging Face API token. Check your HUGGINGFACE_API_TOKEN."
        )
    if resp.status_code == 429:
        raise RuntimeError(
            "Hugging Face API rate limit reached. Please wait before retrying."
        )
    if resp.status_code != 200:
        raise RuntimeError(
            f"Hugging Face API error {resp.status_code}: {resp.text[:300]}"
        )

    data = resp.json()

    # Response is a list of dicts
    if isinstance(data, list) and data:
        return data[0].get("generated_text", "").strip()
    if isinstance(data, dict):
        return data.get("generated_text", "").strip()

    return str(data)


def _call_hf_summarisation(
    text: str,
    model: str,
    hf_token: str,
) -> str:
    """
    Call the Hugging Face Inference API for summarisation (BART-style models).

    Args:
        text:     Input text to summarise.
        model:    HF model repo ID.
        hf_token: Hugging Face API token.

    Returns:
        Summary string.

    Raises:
        RuntimeError: If the API call fails.
    """
    url = HF_INFERENCE_URL.format(model=model)
    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": text[:1024],  # BART has a 1024 token input limit
        "parameters": {
            "max_length": 512,
            "min_length": 100,
            "do_sample": False,
        },
        "options": {"wait_for_model": True},
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=90)
    except requests.RequestException as exc:
        raise RuntimeError(f"Network error: {exc}") from exc

    if resp.status_code != 200:
        raise RuntimeError(f"HF summarisation API error {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    if isinstance(data, list) and data:
        return data[0].get("summary_text", "").strip()
    return str(data)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_llm_summary(
    stats: Dict[str, Any],
    hf_token: str,
    video_title: str = "",
    channel: str = "",
    model: Optional[str] = None,
) -> str:
    """
    Generate a rich natural-language summary of YouTube comment analytics
    using the Hugging Face Inference API.

    Attempts the instruct-tuned text-generation model first, then falls
    back to the summarisation model if generation fails.

    Args:
        stats:       Output dict from analysis.py's compute_all_stats().
        hf_token:    Hugging Face API bearer token.
        video_title: Optional title of the video being analysed.
        channel:     Optional channel name.
        model:       Optional override for the HF model repo ID.

    Returns:
        Markdown-formatted summary string.
    """
    if not hf_token:
        return (
            "⚠️ No Hugging Face API token found. Add `HUGGINGFACE_API_TOKEN` "
            "to your `.env` file to enable AI summary generation."
        )

    digest = _build_analysis_digest(stats)
    primary_model = model or DEFAULT_TEXT_MODEL

    # ------------------------------------------------------------------
    # Attempt 1: Instruct-tuned text generation (Mistral, etc.)
    # ------------------------------------------------------------------
    try:
        prompt = _build_prompt(digest, video_title, channel)
        result = _call_hf_text_generation(
            prompt=prompt,
            model=primary_model,
            hf_token=hf_token,
        )
        if result:
            return result
    except RuntimeError as exc:
        logger.warning("Primary model failed (%s): %s", primary_model, exc)

    # ------------------------------------------------------------------
    # Attempt 2: Fallback BART summarisation
    # ------------------------------------------------------------------
    try:
        logger.info("Falling back to BART summarisation model.")
        # Build a simpler prose block for BART
        prose = (
            f"YouTube comment analysis for '{video_title or 'this video'}'. "
            + digest.replace("\n", ". ")
        )
        result = _call_hf_summarisation(
            text=prose,
            model=FALLBACK_SUMMARISER,
            hf_token=hf_token,
        )
        if result:
            return (
                "**AI Summary (condensed mode — primary model unavailable):**\n\n"
                + result
            )
    except RuntimeError as exc:
        logger.error("Fallback summariser also failed: %s", exc)

    return (
        "⚠️ AI summary generation failed. Both the primary and fallback models "
        "returned errors. Check your Hugging Face token and model availability, "
        "then try again."
    )
