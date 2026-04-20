"""
app.py — YouTube Comment Analyzer Dashboard (Streamlit)
"""
import io
import os
import logging

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)

from utils import extract_video_id, has_youtube_api_key, has_hf_token, get_env, fmt_number, truncate
from data_fetcher import fetch_comments, get_video_metadata
from analysis import analyse_dataframe, compute_all_stats, generate_wordcloud
from visualizations import (
    sentiment_pie_chart, sentiment_bar_chart, emotion_bar_chart,
    toxicity_bar_chart, intent_bar_chart, keyword_bar_chart,
    bigram_bar_chart, length_histogram, sentiment_intent_heatmap,
    language_pie_chart, engagement_radar_chart, sentiment_over_time,
    wordcloud_figure, build_overview_metrics,
)
from llm_summary import generate_llm_summary

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="YouTube Comment Analyzer",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0f172a; color: #e2e8f0; }

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, #1e293b 0%, #1a2744 100%);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 20px 22px;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.metric-card:hover { transform: translateY(-3px); box-shadow: 0 8px 30px rgba(124,58,237,0.25); }
.metric-icon { font-size: 28px; margin-bottom: 6px; }
.metric-value { font-size: 26px; font-weight: 700; margin: 4px 0; }
.metric-label { font-size: 12px; color: #94a3b8; font-weight: 500; text-transform: uppercase; letter-spacing: 0.08em; }

/* Section headings */
.section-heading {
    font-size: 20px; font-weight: 700;
    border-left: 4px solid #7c3aed;
    padding-left: 14px; margin: 30px 0 18px;
    color: #e2e8f0;
}

/* AI Summary box */
.ai-summary-box {
    background: linear-gradient(135deg, #1e1b4b 0%, #1e293b 100%);
    border: 1px solid #4c1d95;
    border-radius: 16px;
    padding: 28px 32px;
    line-height: 1.8;
}

/* Video info banner */
.video-banner {
    background: linear-gradient(90deg, #1e293b, #1a2744);
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 18px 24px;
    display: flex; align-items: center; gap: 18px;
}

/* Sidebar */
[data-testid="stSidebar"] { background: #1e293b !important; }
[data-testid="stSidebar"] .stMarkdown { color: #e2e8f0; }

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #7c3aed, #4f46e5);
    color: white; border: none; border-radius: 10px;
    padding: 10px 24px; font-weight: 600;
    transition: all 0.2s;
}
.stButton>button:hover { transform: translateY(-2px); box-shadow: 0 4px 20px rgba(124,58,237,0.4); }

/* Expanders */
.streamlit-expanderHeader { background: #1e293b !important; color: #e2e8f0 !important; border-radius: 8px; }
.streamlit-expanderContent { background: #0f1a2e !important; }

/* Input fields */
.stTextInput>div>div>input {
    background: #1e293b !important; color: #e2e8f0 !important;
    border: 1px solid #334155 !important; border-radius: 10px !important;
}

/* DataFrames */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #1e293b; }
::-webkit-scrollbar-thumb { background: #4f46e5; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ─────────────────────────────────────────────────────────────────
def metric_card(icon: str, label: str, value: str, color: str) -> str:
    return f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-value" style="color:{color}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>"""


def section(title: str):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)


def show_chart(fig, use_container_width=True):
    if fig is not None:
        st.plotly_chart(fig, use_container_width=use_container_width, config={"displayModeBar": False})


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    yt_key = st.text_input(
        "YouTube API Key",
        value=get_env("YOUTUBE_API_KEY", ""),
        type="password",
        help="Get from Google Cloud Console. Required for >200 comments.",
    )
    hf_token = st.text_input(
        "HuggingFace Token",
        value=get_env("HUGGINGFACE_API_TOKEN", ""),
        type="password",
        help="Get from huggingface.co/settings/tokens",
    )
    max_comments = st.slider("Max Comments to Fetch", 50, 2000, 300, 50)
    include_replies = st.checkbox("Include Replies", value=True)
    run_llm = st.checkbox("Generate AI Summary", value=True)

    st.markdown("---")
    st.markdown("### 🔍 Filters")
    filter_sentiment = st.multiselect(
        "Sentiment",
        ["Very Positive", "Positive", "Neutral", "Negative", "Very Negative"],
    )
    filter_intent = st.multiselect(
        "Intent",
        ["Praise", "Complaint", "Suggestion", "Question", "Opinion", "Meme/Humorous",
         "Appreciation", "Criticism", "Request", "Comparison", "Answer/Reply", "Sarcasm", "Off-topic"],
    )
    filter_toxicity = st.multiselect(
        "Toxicity",
        ["Non-toxic", "Mildly Toxic", "Toxic", "Spam-like"],
    )
    keyword_search = st.text_input("Search Comments", placeholder="Enter keyword…")
    min_len, max_len = st.slider("Comment Length (chars)", 0, 2000, (0, 2000), 10)

    st.markdown("---")
    st.markdown(
        "<div style='color:#64748b;font-size:12px'>Built with ❤️ using Streamlit + HuggingFace</div>",
        unsafe_allow_html=True,
    )


# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;padding:40px 0 20px">
    <h1 style="font-size:42px;font-weight:800;background:linear-gradient(135deg,#7c3aed,#38bdf8);
               -webkit-background-clip:text;-webkit-text-fill-color:transparent;margin:0">
        🎯 YouTube Comment Analyzer
    </h1>
    <p style="color:#94a3b8;font-size:16px;margin-top:8px">
        Deep NLP insights · Sentiment · Emotions · Toxicity · AI Summary
    </p>
</div>
""", unsafe_allow_html=True)

# ── URL Input ────────────────────────────────────────────────────────────────
col_url, col_btn = st.columns([5, 1])
with col_url:
    url_input = st.text_input(
        "YouTube URL",
        placeholder="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        label_visibility="collapsed",
    )
with col_btn:
    analyze_btn = st.button("🚀 Analyze", use_container_width=True)

if not analyze_btn:
    st.markdown("""
    <div style="background:#1e293b;border:1px solid #334155;border-radius:14px;padding:32px;text-align:center;margin-top:40px">
        <div style="font-size:48px">📊</div>
        <h3 style="color:#e2e8f0;margin:12px 0 8px">Paste a YouTube URL above to get started</h3>
        <p style="color:#64748b">Fetches comments, runs NLP analysis, generates charts and an AI summary.</p>
        <div style="display:flex;justify-content:center;gap:24px;margin-top:20px;flex-wrap:wrap">
            <span style="color:#7c3aed;font-size:13px">✓ Sentiment Analysis</span>
            <span style="color:#7c3aed;font-size:13px">✓ Emotion Detection</span>
            <span style="color:#7c3aed;font-size:13px">✓ Toxicity Scoring</span>
            <span style="color:#7c3aed;font-size:13px">✓ Intent Classification</span>
            <span style="color:#7c3aed;font-size:13px">✓ AI Summary</span>
            <span style="color:#7c3aed;font-size:13px">✓ Word Cloud</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ── Extract Video ID ──────────────────────────────────────────────────────────
video_id = extract_video_id(url_input)
if not video_id:
    st.error("❌ Could not extract a valid YouTube video ID from that URL. Please check and try again.")
    st.stop()

# ── Fetch Comments ────────────────────────────────────────────────────────────
cache_key = f"df_{video_id}_{max_comments}_{include_replies}_{bool(yt_key)}"
if cache_key not in st.session_state:
    with st.status("⏳ Fetching comments…", expanded=True) as status:
        prog = st.progress(0)
        count_placeholder = st.empty()

        def progress_cb(fetched, total):
            pct = min(int(fetched / max(total, 1) * 100), 100)
            prog.progress(pct)
            count_placeholder.markdown(f"Fetched **{fetched:,}** comments…")

        try:
            df_raw = fetch_comments(
                video_id=video_id,
                max_comments=max_comments,
                api_key=yt_key or None,
                include_replies=include_replies,
                progress_callback=progress_cb,
            )
        except RuntimeError as e:
            status.update(label="❌ Error", state="error")
            st.error(str(e))
            st.stop()

        if df_raw.empty:
            status.update(label="⚠️ No comments found", state="error")
            st.warning("No comments could be fetched. Comments may be disabled or the video is private.")
            st.stop()

        status.update(label="🧠 Running NLP analysis…")
        df_analysed = analyse_dataframe(df_raw.copy())
        stats = compute_all_stats(df_analysed)

        # Fetch metadata
        meta = {}
        if yt_key:
            meta = get_video_metadata(video_id, yt_key)

        st.session_state[cache_key] = (df_analysed, stats, meta)
        status.update(label=f"✅ Done — {len(df_analysed):,} comments analysed", state="complete")
else:
    df_analysed, stats, meta = st.session_state[cache_key]

df_analysed, stats, meta = st.session_state[cache_key]

# ── Video Info Banner ──────────────────────────────────────────────────────────
if meta:
    thumb = meta.get("thumbnail_url", "")
    title = meta.get("title", "")
    channel = meta.get("channel_title", "")
    views = meta.get("view_count", 0)
    thumb_html = f'<img src="{thumb}" style="width:100px;border-radius:8px">' if thumb else ""
    st.markdown(f"""
    <div class="video-banner">
        {thumb_html}
        <div>
            <div style="font-weight:700;font-size:18px;color:#e2e8f0">{title}</div>
            <div style="color:#94a3b8;font-size:13px;margin-top:4px">📺 {channel} &nbsp;·&nbsp; 👁️ {views:,} views</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("")

# ── Apply Filters ──────────────────────────────────────────────────────────────
df_view = df_analysed.copy()
if filter_sentiment and "sentiment_label" in df_view.columns:
    df_view = df_view[df_view["sentiment_label"].isin(filter_sentiment)]
if filter_intent and "intent" in df_view.columns:
    df_view = df_view[df_view["intent"].isin(filter_intent)]
if filter_toxicity and "toxicity_label" in df_view.columns:
    df_view = df_view[df_view["toxicity_label"].isin(filter_toxicity)]
if keyword_search and "text" in df_view.columns:
    df_view = df_view[df_view["text"].str.contains(keyword_search, case=False, na=False)]
if "char_count" in df_view.columns:
    df_view = df_view[df_view["char_count"].between(min_len, max_len)]

if df_view.empty:
    st.warning("No comments match the current filters.")
    st.stop()

stats_view = compute_all_stats(df_view)

# ── Overview Metric Cards ──────────────────────────────────────────────────────
section("📊 Overview")
cards = build_overview_metrics(stats_view, meta)
cols = st.columns(len(cards))
for col, card in zip(cols, cards):
    with col:
        st.markdown(
            metric_card(card["icon"], card["label"], card["value"], card["color"]),
            unsafe_allow_html=True,
        )

# ── Sentiment ─────────────────────────────────────────────────────────────────
section("💬 Sentiment Analysis")
c1, c2 = st.columns(2)
with c1:
    show_chart(sentiment_pie_chart(stats_view.get("sentiment_counts", {})))
with c2:
    show_chart(sentiment_bar_chart(stats_view.get("sentiment_counts", {})))

trend_fig = sentiment_over_time(df_view)
if trend_fig:
    show_chart(trend_fig)

# ── Emotion ──────────────────────────────────────────────────────────────────
section("🎭 Emotion Distribution")
show_chart(emotion_bar_chart(stats_view.get("emotion_counts", {})))

# ── Toxicity ─────────────────────────────────────────────────────────────────
section("⚠️ Toxicity & Moderation")
c1, c2 = st.columns([2, 1])
with c1:
    show_chart(toxicity_bar_chart(stats_view.get("toxicity_counts", {})))
with c2:
    t_stats = {
        "Toxic Comments": stats_view.get("toxic_count", 0),
        "Spam Comments": stats_view.get("spam_count", 0),
        "Hate Detected": stats_view.get("hate_count", 0),
    }
    for k, v in t_stats.items():
        color = "#ef4444" if v > 0 else "#22c55e"
        st.markdown(
            f'<div style="background:#1e293b;border-radius:10px;padding:14px 18px;margin:8px 0;border-left:3px solid {color}">'
            f'<span style="color:#94a3b8;font-size:12px">{k}</span>'
            f'<div style="color:{color};font-size:22px;font-weight:700">{v:,}</div></div>',
            unsafe_allow_html=True,
        )

# ── Intent ────────────────────────────────────────────────────────────────────
section("🎯 Comment Intent Classification")
show_chart(intent_bar_chart(stats_view.get("intent_counts", {})))

# ── Sentiment × Intent Heatmap ────────────────────────────────────────────────
section("🗺️ Sentiment × Intent Heatmap")
show_chart(sentiment_intent_heatmap(df_view))

# ── Keywords ──────────────────────────────────────────────────────────────────
section("🔑 Keyword & Topic Analysis")
c1, c2 = st.columns(2)
with c1:
    show_chart(keyword_bar_chart(stats_view.get("top_keyword_counts", {})))
with c2:
    show_chart(bigram_bar_chart(stats_view.get("top_bigram_counts", {})))

# Top trigrams text
trigrams = stats_view.get("top_trigrams", [])
if trigrams:
    st.markdown(
        '<div style="background:#1e293b;border-radius:10px;padding:14px 18px">'
        '<div style="color:#94a3b8;font-size:12px;margin-bottom:8px">TOP TRIGRAMS</div>'
        + "".join(
            f'<span style="background:#2d1b69;color:#a78bfa;padding:4px 10px;border-radius:20px;margin:3px;display:inline-block;font-size:13px">{t}</span>'
            for t in trigrams[:12]
        )
        + "</div>",
        unsafe_allow_html=True,
    )

# ── Word Cloud ────────────────────────────────────────────────────────────────
section("☁️ Word Cloud")
texts_for_wc = df_view["text"].fillna("").tolist()
wc_obj = generate_wordcloud(texts_for_wc)
wc_fig = wordcloud_figure(wc_obj)
if wc_fig:
    st.pyplot(wc_fig, use_container_width=True)
else:
    st.info("Install `wordcloud` package to enable word cloud visualization.")

# ── Comment Length Distribution ───────────────────────────────────────────────
section("📏 Comment Length Distribution")
c1, c2 = st.columns([3, 1])
with c1:
    show_chart(length_histogram(df_view))
with c2:
    length_stats = {
        "📏 Avg Length": f"{stats_view.get('avg_length', 0):.0f} chars",
        "📍 Median Length": f"{stats_view.get('median_length', 0):.0f} chars",
        "🔹 Very Short (<20)": f"{stats_view.get('very_short_count', 0):,}",
        "🔶 Very Long (>500)": f"{stats_view.get('very_long_count', 0):,}",
        "😀 Emoji Only": f"{stats_view.get('emoji_only_count', 0):,}",
    }
    for label, val in length_stats.items():
        st.markdown(
            f'<div style="background:#1e293b;border-radius:8px;padding:10px 14px;margin:5px 0">'
            f'<span style="font-size:12px;color:#94a3b8">{label}</span>'
            f'<div style="font-weight:600;color:#e2e8f0">{val}</div></div>',
            unsafe_allow_html=True,
        )

# ── Language ──────────────────────────────────────────────────────────────────
lang_counts = stats_view.get("language_counts", {})
if lang_counts and len(lang_counts) > 1:
    section("🌐 Language Distribution")
    c1, c2 = st.columns([2, 1])
    with c1:
        show_chart(language_pie_chart(lang_counts))
    with c2:
        eng_pct = stats_view.get("english_ratio", 0)
        st.markdown(
            f'<div style="background:#1e293b;border-radius:10px;padding:18px">'
            f'<div style="color:#94a3b8;font-size:12px">English</div>'
            f'<div style="font-size:28px;font-weight:700;color:#22c55e">{eng_pct:.1%}</div>'
            f'<div style="color:#94a3b8;font-size:12px;margin-top:12px">Other Languages</div>'
            f'<div style="font-size:28px;font-weight:700;color:#f59e0b">{1-eng_pct:.1%}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ── Engagement Radar ──────────────────────────────────────────────────────────
section("📡 Engagement Metrics Radar")
show_chart(engagement_radar_chart(stats_view))

# ── Sample Comments Table ──────────────────────────────────────────────────────
section("📋 Comment Browser")
tab_cols = ["text", "sentiment_label", "emotion", "intent", "toxicity_label", "char_count", "like_count"]
tab_cols = [c for c in tab_cols if c in df_view.columns]

with st.expander("View & Search Comments", expanded=False):
    sort_col = st.selectbox("Sort by", ["like_count", "char_count", "sentiment_score", "toxicity_score"], index=0)
    sort_asc = st.checkbox("Ascending", False)
    df_display = df_view[tab_cols].sort_values(
        sort_col if sort_col in df_view.columns else "like_count",
        ascending=sort_asc
    ).reset_index(drop=True)
    df_display["text"] = df_display["text"].apply(lambda x: truncate(str(x), 150))
    st.dataframe(df_display, use_container_width=True, height=400)

# ── Download ──────────────────────────────────────────────────────────────────
section("⬇️ Export Data")
c1, c2 = st.columns(2)
with c1:
    csv_buf = io.StringIO()
    df_analysed.to_csv(csv_buf, index=False)
    st.download_button(
        "📥 Download CSV",
        data=csv_buf.getvalue(),
        file_name=f"comments_{video_id}.csv",
        mime="text/csv",
        use_container_width=True,
    )
with c2:
    try:
        xl_buf = io.BytesIO()
        df_analysed.to_excel(xl_buf, index=False, engine="openpyxl")
        xl_buf.seek(0)
        st.download_button(
            "📥 Download Excel",
            data=xl_buf,
            file_name=f"comments_{video_id}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )
    except Exception:
        st.info("Install `openpyxl` to enable Excel export.")

# ── AI Summary ────────────────────────────────────────────────────────────────
if run_llm:
    section("🤖 AI-Powered Summary")
    llm_key = f"llm_{video_id}_{max_comments}"
    if llm_key not in st.session_state:
        with st.spinner("🧠 Generating AI summary via HuggingFace…"):
            summary = generate_llm_summary(
                stats=stats,
                hf_token=hf_token or get_env("HUGGINGFACE_API_TOKEN", ""),
                video_title=meta.get("title", ""),
                channel=meta.get("channel_title", ""),
            )
        st.session_state[llm_key] = summary
    else:
        summary = st.session_state[llm_key]

    st.markdown(
        f'<div class="ai-summary-box">{summary}</div>',
        unsafe_allow_html=True,
    )

# ── Final Report ──────────────────────────────────────────────────────────────
section("📄 Analysis Report")
with st.expander("View Full Report", expanded=False):
    st.markdown(f"""
## YouTube Comment Analysis Report

**Video:** {meta.get('title', video_id)}  
**Channel:** {meta.get('channel_title', 'N/A')}  
**Total Comments Analysed:** {stats_view.get('total_comments', 0):,}

---

### Sentiment Summary
| Label | Count | Ratio |
|-------|-------|-------|
""" + "\n".join(
        f"| {k} | {v} | {v/max(stats_view.get('total_comments',1),1):.1%} |"
        for k, v in stats_view.get("sentiment_counts", {}).items()
    ) + f"""

---

### Emotion Summary
{', '.join(f"**{k}**: {v}" for k,v in sorted(stats_view.get('emotion_counts',{}).items(), key=lambda x: -x[1]))}

---

### Toxicity Summary
- Toxic: {stats_view.get('toxic_count',0):,}
- Spam: {stats_view.get('spam_count',0):,}
- Hate Detected: {stats_view.get('hate_count',0):,}

---

### Top Keywords
{', '.join(stats_view.get('top_keywords', [])[:20])}

---

### Recommendations
- Monitor and moderate **{stats_view.get('toxic_count',0):,}** toxic comments.
- Engage with **Question** and **Suggestion** type comments.
- The community is **{int(stats_view.get('positive_ratio',0)*100)}% positive** — keep creating similar content!
""")
