"""
Project 4 - Step 1: Text Pre-Processing Pipeline
==================================================

Implements the strict pre-processing pipeline mandated by the brief:
  1. Character normalization (strip HTML artifacts, punctuation noise)
  2. Lowercasing
  3. Tokenization (NLTK word_tokenize)
  4. Negation-aware stop-word removal (default NLTK stopwords MINUS negations)
  5. POS-guided lemmatization (WordNetLemmatizer with Treebank->WordNet POS mapping)

This module is imported by the downstream vectorization and modeling scripts.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk import pos_tag

# ---------------------------------------------------------------------------
# 1. Negation-aware stop-word set
# ---------------------------------------------------------------------------
# The brief's "Stop-Word Trap" slide is explicit: default NLTK stopword lists
# include negations like "not", "no", "nor". Removing them destroys sentiment
# polarity ("I am not happy" -> "I am happy"). We build a custom set using a
# set-based difference operation to explicitly exclude negation terms.

_NEGATIONS = {
    "no", "not", "nor", "none", "never", "neither",
    "n't", "cannot", "without", "wasn't", "weren't", "isn't", "aren't",
    "don't", "didn't", "doesn't", "won't", "couldn't", "shouldn't",
    "wouldn't", "haven't", "hasn't", "hadn't"
}

_BASE_STOPWORDS = set(stopwords.words("english"))
CUSTOM_STOPWORDS = _BASE_STOPWORDS - _NEGATIONS  # set difference (union-based exclusion)

_lemmatizer = WordNetLemmatizer()

# ---------------------------------------------------------------------------
# 2. Character normalization
# ---------------------------------------------------------------------------

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z'\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Strip HTML artifacts, collapse punctuation/symbol noise, lowercase."""
    if not isinstance(text, str):
        return ""
    text = _HTML_TAG_RE.sub(" ", text)          # remove <br>, <html> etc.
    text = text.lower()                          # lowercasing
    text = _NON_ALPHA_RE.sub(" ", text)          # strip punctuation/digits, keep apostrophes
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# 3. POS tag mapping (Penn Treebank -> WordNet)
# ---------------------------------------------------------------------------

def _treebank_to_wordnet(tag: str) -> str:
    """Map a Penn Treebank POS tag to the WordNet POS tag the lemmatizer expects."""
    if tag.startswith("J"):
        return "a"   # adjective
    elif tag.startswith("V"):
        return "v"   # verb
    elif tag.startswith("N"):
        return "n"   # noun
    elif tag.startswith("R"):
        return "r"   # adverb
    return "n"       # default fallback to noun


# ---------------------------------------------------------------------------
# 4. Full pipeline: normalize -> tokenize -> stopword filter -> POS-lemmatize
# ---------------------------------------------------------------------------

def preprocess(text: str) -> str:
    """
    Run the full mandated pipeline on a single raw review string and return
    a cleaned, space-joined string of lemmas ready for TF-IDF vectorization.
    """
    normalized = normalize_text(text)
    if not normalized:
        return ""

    tokens = word_tokenize(normalized)

    # Stop-word removal using the negation-aware custom set
    tokens = [t for t in tokens if t not in CUSTOM_STOPWORDS and len(t) > 1]

    if not tokens:
        return ""

    # POS-guided lemmatization (mandatory per brief: passing POS tag is required
    # for correct morphological reduction of verbs/adjectives)
    tagged = pos_tag(tokens)
    lemmas = [
        _lemmatizer.lemmatize(word, pos=_treebank_to_wordnet(tag))
        for word, tag in tagged
    ]

    return " ".join(lemmas)


if __name__ == "__main__":
    # Quick smoke test demonstrating the negation fix from the brief's slide
    samples = [
        "I am not happy.",
        "This product is TERRIBLE!!! <br>",
        "He went to the store and it was not good at all.",
    ]
    for s in samples:
        print(f"{s!r:55} -> {preprocess(s)!r}")
