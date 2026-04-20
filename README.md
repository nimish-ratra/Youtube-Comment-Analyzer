# YouTube Comment Analyzer 🎯

A **production-ready Streamlit dashboard** for deep analysis of YouTube comments using NLP, Plotly charts, and a HuggingFace LLM summary.

---

## Features

| Category | Details |
|---|---|
| **Sentiment** | Very Positive → Very Negative (VADER + TextBlob) |
| **Emotion** | Joy, Anger, Sadness, Fear, Surprise, Disgust |
| **Toxicity** | Non-toxic / Mildly Toxic / Toxic / Spam-like |
| **Intent** | Praise, Complaint, Question, Suggestion, Meme, Sarcasm, +more |
| **Keywords** | Top unigrams, bigrams, trigrams, word cloud |
| **Language** | Detection + English vs. non-English ratio |
| **Engagement** | Length, emoji ratio, caps ratio, punctuation density |
| **AI Summary** | Mistral-7B via HuggingFace Inference API |
| **Export** | CSV + Excel download |

---

## Project Structure

```
YoutubeCommentAnalyzer/
├── app.py               # Streamlit dashboard (main entry point)
├── data_fetcher.py      # youtube-comment-downloader + yt-dlp scraping
├── llm_summary.py       # HuggingFace LLM summary
├── utils.py             # Shared utilities
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Clone / navigate to the project
```bash
cd YoutubeCommentAnalyzer
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
copy .env.example .env   # Windows
# or
cp .env.example .env     # macOS/Linux
```
Edit `.env` and add your HuggingFace token:
```
HUGGINGFACE_API_TOKEN=your_huggingface_api_token_here
```

### 5. Run the app
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## API Keys


### HuggingFace Token
1. Sign up at [huggingface.co](https://huggingface.co)
2. Go to Settings → Access Tokens → New token (read)
3. Paste into `.env` or the sidebar

> **No token?** All charts and analysis still work — only the AI summary is skipped.

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `HUGGINGFACE_API_TOKEN` | Optional | HF Inference API token |
| `HF_SUMMARIZER_MODEL` | Optional | Override default model (`mistralai/Mistral-7B-Instruct-v0.2`) |
| `MAX_COMMENTS` | Optional | Override default max comments (500) |

---

## Tech Stack

- **[Streamlit](https://streamlit.io)** — UI framework
- **[Plotly](https://plotly.com/python/)** — Interactive charts
- **[VADER Sentiment](https://github.com/cjhutto/vaderSentiment)** — Sentiment analysis
- **[TextBlob](https://textblob.readthedocs.io/)** — Fallback sentiment
- **[NLTK](https://www.nltk.org/)** — Tokenization + n-grams
- **[WordCloud](https://github.com/amueller/word_cloud)** — Word cloud generation
- **[langdetect](https://github.com/Mimino666/langdetect)** — Language detection
- **[HuggingFace Hub](https://huggingface.co/)** — LLM summarization
- **[youtube-comment-downloader](https://github.com/egbertbouman/youtube-comment-downloader)** — Comment scraping
- **[yt-dlp](https://github.com/yt-dlp/yt-dlp)** — Video metadata scraping

---

## Notes

- Comments are cached in Streamlit session state — re-running with the same URL/settings avoids re-fetching.
- Use sidebar filters to drill down by sentiment, intent, toxicity, or keyword.
- The Excel export requires `openpyxl`: `pip install openpyxl`.
