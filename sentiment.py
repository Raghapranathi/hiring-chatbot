"""
sentiment.py
------------
Bonus feature: Sentiment analysis of candidate messages using TextBlob.
Used by app.py to display a sentiment badge (emoji) on each message bubble.

Sentiment labels:
  - positive  → 😊 (polarity > 0.1)
  - neutral   → 😐 (polarity between -0.1 and 0.1)
  - negative  → 😟 (polarity < -0.1)
"""

from typing import Tuple

try:
    from textblob import TextBlob  # type: ignore # pyre-ignore
    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False


def analyze_sentiment(text: str) -> Tuple[str, float]:
    """
    Analyze the sentiment of a given text string.

    Args:
        text: The input text to analyze.

    Returns:
        A tuple of (label, polarity_score) where:
          - label is one of: 'positive', 'neutral', 'negative'
          - polarity_score is a float between -1.0 and 1.0

    If TextBlob is unavailable, returns ('neutral', 0.0).
    """
    if not TEXTBLOB_AVAILABLE or not text or not text.strip():
        return ("neutral", 0.0)

    try:
        blob = TextBlob(text)
        polarity = float(blob.sentiment.polarity)  # type: ignore

        if polarity > 0.1:
            label = "positive"
        elif polarity < -0.1:
            label = "negative"
        else:
            label = "neutral"

        return (label, round(polarity, 3))  # type: ignore

    except Exception:
        return ("neutral", 0.0)


def get_sentiment_emoji(label: str) -> str:
    """
    Convert a sentiment label to a display emoji.

    Args:
        label: One of 'positive', 'neutral', 'negative'

    Returns:
        Corresponding emoji string.
    """
    emoji_map = {
        "positive": "😊",
        "neutral": "😐",
        "negative": "😟",
    }
    return emoji_map.get(label, "😐")


def get_sentiment_color(label: str) -> str:
    """
    Return a CSS color string for a sentiment label.

    Args:
        label: One of 'positive', 'neutral', 'negative'

    Returns:
        CSS color string.
    """
    color_map = {
        "positive": "#4ade80",   # green
        "neutral": "#94a3b8",    # slate
        "negative": "#f87171",   # red
    }
    return color_map.get(label, "#94a3b8")


def get_overall_sentiment(messages: list) -> Tuple[str, float]:
    """
    Compute the aggregate sentiment across all candidate messages in a session.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.

    Returns:
        Tuple of (overall_label, average_polarity).
    """
    if not messages:
        return ("neutral", 0.0)

    candidate_msgs = [m["content"] for m in messages if m.get("role") == "user"]
    if not candidate_msgs:
        return ("neutral", 0.0)

    polarities = [float(analyze_sentiment(msg)[1]) for msg in candidate_msgs]
    avg = sum(polarities) / len(polarities)

    if avg > 0.1:
        label = "positive"
    elif avg < -0.1:
        label = "negative"
    else:
        label = "neutral"

    return (label, round(float(avg), 3))  # type: ignore