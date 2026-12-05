"""NLP text cleaning, stopword removal, and lemmatization with safe offline fallbacks."""

import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "that", "the", "to", "was",
    "were", "will", "with", "i", "we", "you", "they", "this", "these", "those",
    "or", "but", "not", "can", "have", "had", "do", "does", "did", "using",
    "used", "use", "work", "worked", "working", "experience", "years", "year",
}


@lru_cache(maxsize=1)
def _load_nlp_tools():
    """Load NLTK stopwords and lemmatizer, downloading quietly if missing."""
    stop_words = set(FALLBACK_STOPWORDS)
    lemmatizer = None

    try:
        stop_words.update(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            stop_words.update(stopwords.words("english"))
        except Exception:
            pass

    try:
        lemmatizer = WordNetLemmatizer()
        lemmatizer.lemmatize("resumes")
    except LookupError:
        try:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("resumes")
        except Exception:
            lemmatizer = None

    return frozenset(stop_words), lemmatizer


def clean_text(text: str) -> str:
    """Normalize raw resume or job-description text for TF-IDF vectorization."""
    if not text:
        return ""
    cleaned = text.lower()
    # Remove URLs and email addresses so personal info does not skew matching
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\S+@\S+", " ", cleaned)
    # Keep alphanumeric tokens while removing punctuation/symbols
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def preprocess_text(text: str) -> str:
    """Clean text, remove stopwords, and lemmatize tokens."""
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    stop_words, lemmatizer = _load_nlp_tools()
    tokens = []
    for token in cleaned.split():
        if token in stop_words or len(token) <= 1:
            continue
        if lemmatizer is not None:
            try:
                token = lemmatizer.lemmatize(token)
            except Exception:
                pass
        tokens.append(token)
    return " ".join(tokens)
