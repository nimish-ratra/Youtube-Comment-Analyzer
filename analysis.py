"""
analysis.py
-----------
Full NLP and statistical analysis of YouTube comments.

Provides:
  - Sentiment analysis (VADER + TextBlob)
  - Emotion classification (keyword + pattern-based)
  - Toxicity / moderation scoring
  - Intent / comment-type classification
  - Engagement metric extraction
  - Topic / keyword analysis (TF-IDF, n-grams, NER)
  - Audience behaviour insights
  - Language / format analysis
  - Word cloud generation
  - compute_all_stats() — master function that returns a rich stats dict
"""

import re
import logging
import string
from collections import Counter
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd

# NLP imports (gracefully optional where possible)
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    logging.warning("vaderSentiment not installed — falling back to TextBlob sentiment.")

try:
    from textblob import TextBlob
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import word_tokenize
    from nltk.util import ngrams as nltk_ngrams
    # Download required NLTK data silently
    for _res in ("stopwords", "punkt", "punkt_tab", "averaged_perceptron_tagger"):
        try:
            nltk.data.find(f"tokenizers/{_res}")
        except LookupError:
            nltk.download(_res, quiet=True)
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False

try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False

from utils import (
    clean_text,
    normalise_for_nlp,
    count_emojis,
    has_url,
    has_hashtag,
    capitalisation_ratio,
    punctuation_intensity,
    has_repeated_chars,
    question_mark_count,
    exclamation_count,
    remove_emojis,
    EMOJI_PATTERN,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Stopwords
# ---------------------------------------------------------------------------

DEFAULT_STOPWORDS = set("""
a about above after again against all am an and any are aren't as at be because
been being below between both but by can't cannot could couldn't did didn't do
does doesn't doing don't down during each few for from further get got had
hadn't has hasn't have haven't having he he'd he'll he's her here here's hers
herself him himself his how how's i i'd i'll i'm i've if in into is isn't it
it's its itself let's me more most mustn't my myself no nor not of off on once
only or other ought our ours ourselves out over own same shan't she she'd she'll
she's should shouldn't so some such than that that's the their theirs them
themselves then there there's these they they'd they'll they're they've this
those through to too under until up very was wasn't we we'd we'll we're we've
were weren't what what's when when's where where's which while who who's whom
why why's will with won't would wouldn't you you'd you'll you're you've your
yours yourself yourselves video youtube watch like comment subscribe channel
""".split())

if NLTK_AVAILABLE:
    try:
        DEFAULT_STOPWORDS |= set(stopwords.words("english"))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# A) Sentiment Analysis
# ---------------------------------------------------------------------------

if VADER_AVAILABLE:
    _vader = SentimentIntensityAnalyzer()


def _vader_sentiment(text: str) -> Tuple[str, float]:
    """
    Return (label, compound_score) using VADER.

    Labels:
      Very Positive  compound >= 0.6
      Positive       0.2 <= compound < 0.6
      Neutral        -0.2 < compound < 0.2
      Negative       -0.6 < compound <= -0.2
      Very Negative  compound <= -0.6
    """
    scores = _vader.polarity_scores(text)
    c = scores["compound"]
    if c >= 0.6:
        return "Very Positive", c
    if c >= 0.2:
        return "Positive", c
    if c > -0.2:
        return "Neutral", c
    if c > -0.6:
        return "Negative", c
    return "Very Negative", c


def _textblob_sentiment(text: str) -> Tuple[str, float]:
    """Return (label, polarity) using TextBlob. Used if VADER unavailable."""
    if not TEXTBLOB_AVAILABLE:
        return "Neutral", 0.0
    polarity = TextBlob(text).sentiment.polarity
    if polarity >= 0.6:
        return "Very Positive", polarity
    if polarity >= 0.15:
        return "Positive", polarity
    if polarity > -0.15:
        return "Neutral", polarity
    if polarity > -0.6:
        return "Negative", polarity
    return "Very Negative", polarity


def analyse_sentiment(text: str) -> Tuple[str, float]:
    """
    Determine sentiment label and score for a comment.

    Args:
        text: Raw comment text.

    Returns:
        Tuple of (label, score).
    """
    cleaned = normalise_for_nlp(text)
    if VADER_AVAILABLE:
        return _vader_sentiment(cleaned)
    return _textblob_sentiment(cleaned)


# ---------------------------------------------------------------------------
# B) Emotion Analysis
# ---------------------------------------------------------------------------

EMOTION_KEYWORDS: Dict[str, List[str]] = {
    "Joy": [
        "love", "amazing", "awesome", "great", "fantastic", "happy", "wonderful",
        "excellent", "beautiful", "perfect", "best", "haha", "lol", "😂", "😍",
        "❤️", "🥰", "🎉", "brilliant", "incredible", "delightful", "thrilled",
        "excited", "yay", "woohoo", "blessed", "grateful", "thankful",
    ],
    "Anger": [
        "hate", "awful", "terrible", "disgusting", "stupid", "idiot", "worst",
        "angry", "mad", "furious", "outraged", "ridiculous", "pathetic", "damn",
        "frustrated", "annoying", "irritating", "garbage", "trash", "wtf",
        "😡", "🤬", "💢", "unacceptable", "disgrace",
    ],
    "Sadness": [
        "sad", "miss", "crying", "depressed", "unhappy", "heartbroken",
        "disappointed", "unfortunate", "tragic", "grief", "😢", "😭", "💔",
        "lonely", "lost", "pain", "hurt", "sorry", "rip", "sympathy",
    ],
    "Fear": [
        "scared", "afraid", "terrified", "worried", "anxious", "nervous",
        "panic", "dread", "horrified", "shocked", "😨", "😱", "😰",
        "creepy", "dangerous", "alarming", "threatening",
    ],
    "Surprise": [
        "wow", "omg", "oh my", "unbelievable", "unexpected", "shocking",
        "whoa", "wait what", "no way", "seriously", "😮", "😲", "🤯",
        "incredible", "astonishing", "jaw-dropping",
    ],
    "Disgust": [
        "gross", "disgusting", "yuck", "eww", "nauseating", "revolting",
        "awful", "repulsive", "vile", "🤢", "🤮", "nasty", "filthy",
    ],
}


def analyse_emotion(text: str) -> str:
    """
    Classify the primary emotion in a comment using keyword matching.

    Args:
        text: Raw comment text.

    Returns:
        One of: Joy, Anger, Sadness, Fear, Surprise, Disgust, Mixed/Other.
    """
    lower = text.lower()
    scores = {emotion: 0 for emotion in EMOTION_KEYWORDS}
    for emotion, keywords in EMOTION_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                scores[emotion] += 1

    max_score = max(scores.values())
    if max_score == 0:
        return "Mixed/Other"

    top_emotions = [e for e, s in scores.items() if s == max_score]
    if len(top_emotions) > 1:
        return "Mixed/Other"
    return top_emotions[0]


# ---------------------------------------------------------------------------
# C) Toxicity / Moderation Analysis
# ---------------------------------------------------------------------------

PROFANITY_LIST = [
    "shit", "fuck", "ass", "bitch", "damn", "crap", "hell", "wtf",
    "bastard", "idiot", "moron", "stupid", "dumb", "loser", "jerk",
]

HATE_INDICATORS = [
    "hate", "kill", "die", "racist", "sexist", "bigot", "slur", "trash",
    "worthless", "garbage", "scum", "vermin",
]

SPAM_PATTERNS = [
    re.compile(r"(subscribe to my channel)", re.I),
    re.compile(r"(check out my|visit my) (channel|profile|page)", re.I),
    re.compile(r"first\s*[!.]*$", re.I),
    re.compile(r"(free|giveaway|win|click here|link in bio)", re.I),
    re.compile(r"(follow me|follow back)", re.I),
]


def analyse_toxicity(text: str) -> Tuple[str, float, bool, bool, float]:
    """
    Analyse the toxicity/moderation level of a comment.

    Args:
        text: Raw comment text.

    Returns:
        Tuple of:
          - toxicity_label (str): Non-toxic / Mildly Toxic / Toxic / Spam-like
          - profanity_density (float): fraction of words that are profane
          - has_hate (bool): True if hate indicators are present
          - is_spam (bool): True if spam-like patterns detected
          - toxicity_score (float): 0.0 – 1.0 composite score
    """
    lower = text.lower()
    words = re.findall(r"\b\w+\b", lower)
    word_count = max(len(words), 1)

    profane_count = sum(1 for w in words if w in PROFANITY_LIST)
    profanity_density = profane_count / word_count

    has_hate = any(h in lower for h in HATE_INDICATORS)
    is_spam = any(p.search(text) for p in SPAM_PATTERNS)

    # Composite toxicity score
    tox_score = profanity_density * 0.5 + (0.3 if has_hate else 0) + (0.2 if is_spam else 0)
    tox_score = min(tox_score, 1.0)

    if is_spam:
        label = "Spam-like"
    elif tox_score >= 0.5 or has_hate:
        label = "Toxic"
    elif tox_score >= 0.1:
        label = "Mildly Toxic"
    else:
        label = "Non-toxic"

    return label, profanity_density, has_hate, is_spam, tox_score


# ---------------------------------------------------------------------------
# D) Intent / Comment-Type Classification
# ---------------------------------------------------------------------------

INTENT_PATTERNS: Dict[str, List[re.Pattern]] = {
    "Question": [
        re.compile(r"\?"),
        re.compile(r"\b(how|why|what|when|where|who|which|can you|could you|do you|is it|are you)\b", re.I),
    ],
    "Praise": [
        re.compile(r"\b(great|amazing|awesome|love|best|fantastic|wonderful|excellent|brilliant|perfect|well done|good job|nice|superb)\b", re.I),
    ],
    "Complaint": [
        re.compile(r"\b(hate|terrible|awful|worst|disappointed|bad|boring|waste|poor|horrible|disgusting|dislike)\b", re.I),
    ],
    "Suggestion": [
        re.compile(r"\b(should|could|please|consider|suggest|would be better|hope|wish|would love|can you make|next time)\b", re.I),
    ],
    "Meme/Humorous": [
        re.compile(r"\b(lol|lmao|lmfao|haha|hehe|rofl|😂|😹|💀|bruh|bro|😭)\b", re.I),
    ],
    "Appreciation": [
        re.compile(r"\b(thank|thanks|appreciate|grateful|helpful|learned|useful|inspiring|motivated)\b", re.I),
    ],
    "Criticism": [
        re.compile(r"\b(wrong|incorrect|misleading|inaccurate|false|disagree|bad|flawed|mistake|error)\b", re.I),
    ],
    "Comparison": [
        re.compile(r"\b(better than|worse than|compared to|vs\.|versus|unlike|similar to|like|just like|prefer)\b", re.I),
    ],
    "Request": [
        re.compile(r"\b(please|can you|could you|make a video|would you|next video|part 2|more videos|tutorial on)\b", re.I),
    ],
    "Repetition/Spam": [
        re.compile(r"(.{4,})\1{2,}"),  # repeated 4-char substring ×3
        re.compile(r"\b(first|first!)\b", re.I),
    ],
    "Sarcasm": [
        re.compile(r"\b(yeah right|sure sure|oh great|totally|obviously|clearly|as if|sure thing|right)\b", re.I),
    ],
    "Answer/Reply": [
        re.compile(r"^@"),  # starts with a mention
        re.compile(r"\b(yes|no|correct|exactly|that's right|you're right|actually|in fact|to answer)\b", re.I),
    ],
    "Opinion": [
        re.compile(r"\b(i think|i believe|in my opinion|imo|personally|for me|i feel|i find|i think)\b", re.I),
    ],
}


def classify_intent(text: str) -> str:
    """
    Classify the primary intent / comment type using pattern matching.

    Args:
        text: Raw comment text.

    Returns:
        One of the intent labels (str).
    """
    scores: Dict[str, int] = {}
    for label, patterns in INTENT_PATTERNS.items():
        score = sum(1 for p in patterns if p.search(text))
        if score:
            scores[label] = score

    if not scores:
        return "Off-topic"
    return max(scores, key=scores.__getitem__)


# ---------------------------------------------------------------------------
# E) Engagement Metrics
# ---------------------------------------------------------------------------


def compute_engagement_features(text: str) -> Dict[str, Any]:
    """
    Extract a rich set of engagement-related features from a comment.

    Args:
        text: Raw comment text.

    Returns:
        Dict with numeric and boolean engagement features.
    """
    emoji_cnt = count_emojis(text)
    words = re.findall(r"\b\w+\b", text)
    word_count = len(words)
    char_count = len(text)
    sentences = re.split(r"[.!?]+", text)
    avg_word_len = (
        sum(len(w) for w in words) / max(word_count, 1)
    )
    return {
        "char_count": char_count,
        "word_count": word_count,
        "sentence_count": max(len([s for s in sentences if s.strip()]), 1),
        "avg_word_length": round(avg_word_len, 2),
        "emoji_count": emoji_cnt,
        "has_emoji": emoji_cnt > 0,
        "has_url": has_url(text),
        "has_hashtag": has_hashtag(text),
        "cap_ratio": round(capitalisation_ratio(text), 3),
        "punct_intensity": round(punctuation_intensity(text), 3),
        "has_repeated_chars": has_repeated_chars(text),
        "question_marks": question_mark_count(text),
        "exclamation_marks": exclamation_count(text),
        "is_emoji_only": char_count > 0 and len(remove_emojis(text).strip()) == 0,
        "is_single_word": word_count == 1,
        "is_very_short": char_count < 20,
        "is_very_long": char_count > 500,
    }


# ---------------------------------------------------------------------------
# F) Topic / Keyword Analysis helpers
# ---------------------------------------------------------------------------


def _tokenise(text: str) -> List[str]:
    """Tokenise, lowercase, remove stopwords and punctuation."""
    cleaned = normalise_for_nlp(text)
    cleaned = remove_emojis(cleaned).lower()
    if NLTK_AVAILABLE:
        tokens = word_tokenize(cleaned)
    else:
        tokens = cleaned.split()
    tokens = [
        t for t in tokens
        if t.isalpha() and t not in DEFAULT_STOPWORDS and len(t) > 2
    ]
    return tokens


def extract_keywords(
    texts: List[str],
    top_n: int = 30,
) -> List[Tuple[str, int]]:
    """
    Extract top unigram keywords from a corpus of texts using term frequency.

    Args:
        texts: List of raw comment strings.
        top_n: Number of top keywords to return.

    Returns:
        List of (keyword, count) tuples sorted by count descending.
    """
    counter: Counter = Counter()
    for text in texts:
        counter.update(_tokenise(text))
    return counter.most_common(top_n)


def extract_ngrams(
    texts: List[str],
    n: int,
    top_k: int = 20,
) -> List[Tuple[str, int]]:
    """
    Extract top n-grams from a corpus.

    Args:
        texts: List of raw comment strings.
        n:     N-gram size (2 for bigrams, 3 for trigrams).
        top_k: Number of top n-grams to return.

    Returns:
        List of (phrase, count) tuples sorted by count descending.
    """
    counter: Counter = Counter()
    for text in texts:
        tokens = _tokenise(text)
        if NLTK_AVAILABLE and len(tokens) >= n:
            for gram in nltk_ngrams(tokens, n):
                counter[" ".join(gram)] += 1
        else:
            for i in range(len(tokens) - n + 1):
                counter[" ".join(tokens[i : i + n])] += 1
    return counter.most_common(top_k)


def generate_wordcloud(
    texts: List[str],
    width: int = 900,
    height: int = 450,
    background_color: str = "#0f172a",
) -> Optional[Any]:
    """
    Generate a WordCloud object from a list of texts.

    Args:
        texts:            List of raw comment strings.
        width, height:    Dimensions in pixels.
        background_color: Background colour (CSS colour string).

    Returns:
        A WordCloud object, or None if wordcloud is not installed.
    """
    if not WORDCLOUD_AVAILABLE:
        return None
    all_text = " ".join(normalise_for_nlp(t) for t in texts)
    all_text = remove_emojis(all_text)
    wc = WordCloud(
        width=width,
        height=height,
        background_color=background_color,
        stopwords=DEFAULT_STOPWORDS,
        colormap="plasma",
        max_words=150,
        prefer_horizontal=0.8,
    )
    wc.generate(all_text)
    return wc


# ---------------------------------------------------------------------------
# G) Language Detection
# ---------------------------------------------------------------------------


def detect_language(text: str) -> str:
    """
    Detect the language of a comment.

    Args:
        text: Comment text.

    Returns:
        ISO 639-1 language code (e.g. 'en'), or 'unknown'.
    """
    if not LANGDETECT_AVAILABLE:
        return "unknown"
    try:
        cleaned = normalise_for_nlp(text)
        if len(cleaned.strip()) < 5:
            return "unknown"
        return detect(cleaned)
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# Master analysis function
# ---------------------------------------------------------------------------


def analyse_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all NLP analyses on the comments DataFrame, adding result columns.

    Args:
        df: DataFrame with at minimum a 'text' column.

    Returns:
        The enriched DataFrame with added analysis columns.
    """
    if df.empty or "text" not in df.columns:
        return df

    texts = df["text"].fillna("").astype(str).tolist()

    # ----- Sentiment -----
    sentiments = [analyse_sentiment(t) for t in texts]
    df["sentiment_label"] = [s[0] for s in sentiments]
    df["sentiment_score"] = [s[1] for s in sentiments]

    # ----- Emotion -----
    df["emotion"] = [analyse_emotion(t) for t in texts]

    # ----- Intent -----
    df["intent"] = [classify_intent(t) for t in texts]

    # ----- Toxicity -----
    tox_results = [analyse_toxicity(t) for t in texts]
    df["toxicity_label"] = [r[0] for r in tox_results]
    df["profanity_density"] = [r[1] for r in tox_results]
    df["has_hate"] = [r[2] for r in tox_results]
    df["is_spam"] = [r[3] for r in tox_results]
    df["toxicity_score"] = [r[4] for r in tox_results]

    # ----- Engagement features -----
    eng_rows = [compute_engagement_features(t) for t in texts]
    eng_df = pd.DataFrame(eng_rows, index=df.index)
    df = pd.concat([df, eng_df], axis=1)

    # ----- Language detection -----
    df["language"] = [detect_language(t) for t in texts]

    return df


def compute_all_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Compute aggregate statistics from an analysed DataFrame.

    Args:
        df: Enriched DataFrame from analyse_dataframe().

    Returns:
        A rich stats dictionary used by visualisations.py and llm_summary.py.
    """
    stats: Dict[str, Any] = {}

    if df.empty:
        return stats

    texts = df["text"].fillna("").astype(str).tolist()

    stats["total_comments"] = len(df)
    stats["total_top_level"] = int((~df.get("is_reply", pd.Series([False] * len(df)))).sum())
    stats["total_replies"] = int(df.get("is_reply", pd.Series([False] * len(df))).sum())

    # Sentiment
    if "sentiment_label" in df.columns:
        stats["sentiment_counts"] = df["sentiment_label"].value_counts().to_dict()
        stats["avg_sentiment_score"] = float(df["sentiment_score"].mean())
        pos_labels = {"Positive", "Very Positive"}
        neg_labels = {"Negative", "Very Negative"}
        stats["positive_ratio"] = float(
            df["sentiment_label"].isin(pos_labels).sum() / max(len(df), 1)
        )
        stats["negative_ratio"] = float(
            df["sentiment_label"].isin(neg_labels).sum() / max(len(df), 1)
        )
        stats["neutral_ratio"] = float(
            (df["sentiment_label"] == "Neutral").sum() / max(len(df), 1)
        )

    # Emotion
    if "emotion" in df.columns:
        stats["emotion_counts"] = df["emotion"].value_counts().to_dict()

    # Toxicity
    if "toxicity_label" in df.columns:
        stats["toxicity_counts"] = df["toxicity_label"].value_counts().to_dict()
        stats["toxic_count"] = int(
            df["toxicity_label"].isin(["Toxic"]).sum()
        )
        stats["spam_count"] = int(
            (df["toxicity_label"] == "Spam-like").sum()
        )
        stats["avg_profanity_density"] = float(df["profanity_density"].mean())
        stats["hate_count"] = int(df["has_hate"].sum()) if "has_hate" in df.columns else 0

    # Intent
    if "intent" in df.columns:
        stats["intent_counts"] = df["intent"].value_counts().to_dict()

    # Engagement
    if "char_count" in df.columns:
        stats["avg_length"] = float(df["char_count"].mean())
        stats["median_length"] = float(df["char_count"].median())
        stats["emoji_ratio"] = float(df["has_emoji"].mean()) if "has_emoji" in df.columns else 0.0
        stats["url_ratio"] = float(df["has_url"].mean()) if "has_url" in df.columns else 0.0
        stats["very_short_count"] = int(df["is_very_short"].sum()) if "is_very_short" in df.columns else 0
        stats["very_long_count"] = int(df["is_very_long"].sum()) if "is_very_long" in df.columns else 0
        stats["emoji_only_count"] = int(df["is_emoji_only"].sum()) if "is_emoji_only" in df.columns else 0
        stats["single_word_count"] = int(df["is_single_word"].sum()) if "is_single_word" in df.columns else 0

        stats["engagement"] = {
            "avg_length": stats["avg_length"],
            "emoji_ratio": stats["emoji_ratio"],
            "url_ratio": stats["url_ratio"],
        }

    # Keywords / n-grams
    stats["top_keywords"] = [kw for kw, _ in extract_keywords(texts, top_n=30)]
    stats["top_keyword_counts"] = dict(extract_keywords(texts, top_n=30))
    stats["top_bigrams"] = [bg for bg, _ in extract_ngrams(texts, 2, top_k=20)]
    stats["top_bigram_counts"] = dict(extract_ngrams(texts, 2, top_k=20))
    stats["top_trigrams"] = [tg for tg, _ in extract_ngrams(texts, 3, top_k=10)]
    stats["top_trigram_counts"] = dict(extract_ngrams(texts, 3, top_k=10))

    # Language
    if "language" in df.columns:
        lang_counts = df["language"].value_counts()
        stats["language_counts"] = lang_counts.to_dict()
        total = max(len(df), 1)
        stats["english_ratio"] = float(lang_counts.get("en", 0) / total)
        stats["non_english_ratio"] = 1.0 - stats["english_ratio"]

    # Sample comments per category
    samples: Dict[str, List[str]] = {}
    for label in (df.get("sentiment_label", pd.Series()).unique() if "sentiment_label" in df.columns else []):
        subset = df[df["sentiment_label"] == label]["text"].head(3).tolist()
        if subset:
            samples[f"sentiment:{label}"] = subset
    for label in (df.get("intent", pd.Series()).unique() if "intent" in df.columns else []):
        subset = df[df["intent"] == label]["text"].head(2).tolist()
        if subset:
            samples[f"intent:{label}"] = subset
    stats["sample_comments"] = samples

    return stats
