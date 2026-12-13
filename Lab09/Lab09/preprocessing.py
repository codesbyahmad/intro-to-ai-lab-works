"""Data loading, text cleaning, tokenization, and splitting utilities for Lab 09.

Implements the Amazon Fine Food Reviews preprocessing pipeline for abstractive
text summarization:
- Removes stopwords from review texts (encoder input) to shorten sequences.
- Preserves stopwords in target summaries (decoder output) to keep fluent English.
- Fits tokenizers strictly on the training split to prevent vocabulary leakage.
- Removes degenerate summaries containing only sentinel tokens (sostok/eostok).
"""

from __future__ import annotations

import os
import pickle
import re
from pathlib import Path
from typing import Dict, Tuple

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import nltk
import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


CONTRACTION_MAPPING: Dict[str, str] = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "'cause": "because",
    "could've": "could have", "couldn't": "could not", "didn't": "did not",
    "doesn't": "does not", "don't": "do not", "hadn't": "had not", "hasn't": "has not",
    "haven't": "have not", "he'd": "he would", "he'll": "he will", "he's": "he is",
    "how'd": "how did", "how'd'y": "how do you", "how'll": "how will", "how's": "how is",
    "i'd": "i would", "i'd've": "i would have", "i'll": "i will", "i'll've": "i will have",
    "i'm": "i am", "i've": "i have", "isn't": "is not", "it'd": "it would",
    "it'd've": "it would have", "it'll": "it will", "it'll've": "it will have",
    "it's": "it is", "let's": "let us", "ma'am": "madam", "mayn't": "may not",
    "might've": "might have", "mightn't": "might not", "mightn't've": "might not have",
    "must've": "must have", "mustn't": "must not", "mustn't've": "must not have",
    "needn't": "need not", "needn't've": "need not have", "o'clock": "of the clock",
    "oughtn't": "ought not", "oughtn't've": "ought not have", "shan't": "shall not",
    "sha'n't": "shall not", "shan't've": "shall not have", "she'd": "she would",
    "she'd've": "she would have", "she'll": "she will", "she'll've": "she will have",
    "she's": "she is", "should've": "should have", "shouldn't": "should not",
    "shouldn't've": "should not have", "so've": "so have", "so's": "so as",
    "this's": "this is", "that'd": "that would", "that'd've": "that would have",
    "that's": "that is", "there'd": "there would", "there'd've": "there would have",
    "there's": "there is", "here's": "here is", "they'd": "they would",
    "they'd've": "they would have", "they'll": "they will", "they'll've": "they will have",
    "they're": "they are", "they've": "they have", "to've": "to have",
    "wasn't": "was not", "we'd": "we would", "we'd've": "we would have",
    "we'll": "we will", "we'll've": "we will have", "we're": "we are",
    "we've": "we have", "weren't": "were not", "what'll": "what will",
    "what'll've": "what will have", "what're": "what are", "what's": "what is",
    "what've": "what have", "when's": "when is", "when've": "when have",
    "where'd": "where did", "where's": "where is", "where've": "where have",
    "who'll": "who will", "who'll've": "who will have", "who's": "who is",
    "who've": "who have", "why's": "why is", "why've": "why have",
    "will've": "will have", "won't": "will not", "won't've": "won't have",
    "would've": "would have", "wouldn't": "would not", "wouldn't've": "would not have",
    "y'all": "you all", "y'all'd": "you all would", "y'all'd've": "you all would have",
    "y'all're": "you all are", "y'all've": "you all have", "you'd": "you would",
    "you'd've": "you would have", "you'll": "you will", "you'll've": "you will have",
    "you're": "you are", "you've": "you have",
}

_PARENS_RE = re.compile(r"\([^)]*\)")
_POSSESSIVE_RE = re.compile(r"'s\b")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z]")


def get_english_stopwords() -> set:
    """Return NLTK English stopwords, downloading the corpus if needed."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def clean_text(text: str, remove_stopwords: bool = True, stop_words: set | None = None) -> str:
    """Clean a review or summary string.

    Args:
        text: Raw input string.
        remove_stopwords: If True, remove English stopwords (for source reviews).
            If False, keep stopwords (for target summaries so output stays fluent).
        stop_words: Optional pre-loaded stopword set.

    Returns:
        Cleaned lowercase string containing alphabetic tokens of length > 1.
    """
    new_str = str(text).lower()
    if "<" in new_str and ">" in new_str:
        new_str = BeautifulSoup(new_str, "lxml").get_text(" ")
    new_str = _PARENS_RE.sub("", new_str)
    new_str = new_str.replace('"', "")
    new_str = " ".join(CONTRACTION_MAPPING.get(t, t) for t in new_str.split())
    new_str = _POSSESSIVE_RE.sub("", new_str)
    new_str = _NON_ALPHA_RE.sub(" ", new_str)

    tokens = new_str.split()
    if remove_stopwords:
        sw = stop_words if stop_words is not None else get_english_stopwords()
        tokens = [w for w in tokens if w not in sw]

    long_words = [w for w in tokens if len(w) > 1]
    return " ".join(long_words).strip()


def rare_word_stats(tokenizer: Tokenizer, threshold: int) -> Dict[str, float]:
    """Compute rare-word vocabulary fraction and corpus-token coverage."""
    rare_cnt = 0
    total_cnt = 0
    rare_freq = 0
    total_freq = 0
    for _, count in tokenizer.word_counts.items():
        total_cnt += 1
        total_freq += count
        if count < threshold:
            rare_cnt += 1
            rare_freq += count
    return {
        "threshold": threshold,
        "total_unique": total_cnt,
        "rare_unique": rare_cnt,
        "kept_unique": total_cnt - rare_cnt,
        "rare_vocab_pct": (rare_cnt / total_cnt) * 100.0 if total_cnt else 0.0,
        "rare_coverage_pct": (rare_freq / total_freq) * 100.0 if total_freq else 0.0,
    }


def _drop_degenerate_rows(
    X_seq: np.ndarray, y_seq: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Remove rows where the tokenized summary has <= 2 non-zero tokens (only sostok/eostok)."""
    non_zero_counts = np.count_nonzero(y_seq, axis=1)
    keep_mask = non_zero_counts > 2
    dropped = int(np.sum(~keep_mask))
    return X_seq[keep_mask], y_seq[keep_mask], dropped


def load_and_prepare_dataset(
    csv_path: str | Path,
    nrows: int = 30000,
    max_text_len: int = 35,
    max_summary_len: int = 8,
    text_rare_thresh: int = 4,
    summary_rare_thresh: int = 6,
    test_size: float = 0.2,
    random_state: int = 0,
) -> Dict[str, object]:
    """Execute the full Lab 09 preprocessing and tokenization pipeline.

    Returns a dictionary containing raw/cleaned DataFrames, length distributions,
    train/test integer arrays, fitted tokenizers, vocabulary sizes, and summary stats.
    """
    stop_words = get_english_stopwords()

    raw_df = pd.read_csv(csv_path, nrows=nrows)
    df = raw_df[["Summary", "Text"]].copy()
    initial_rows = len(df)
    df.drop_duplicates(subset=["Text"], inplace=True)
    df.dropna(axis=0, inplace=True)
    df.reset_index(drop=True, inplace=True)
    dedup_rows = len(df)

    df["Cleaned_Text"] = [clean_text(t, remove_stopwords=True, stop_words=stop_words) for t in df["Text"]]
    df["Cleaned_Summary"] = [clean_text(t, remove_stopwords=False, stop_words=stop_words) for t in df["Summary"]]

    df["Cleaned_Text"] = df["Cleaned_Text"].replace("", np.nan)
    df["Cleaned_Summary"] = df["Cleaned_Summary"].replace("", np.nan)
    df.dropna(axis=0, inplace=True)
    df.reset_index(drop=True, inplace=True)

    text_word_counts = df["Cleaned_Text"].str.split().str.len().to_numpy()
    summary_word_counts = df["Cleaned_Summary"].str.split().str.len().to_numpy()

    text_within_ratio = float(np.mean(text_word_counts <= max_text_len))
    summary_within_ratio = float(np.mean(summary_word_counts <= max_summary_len))

    mask = (text_word_counts <= max_text_len) & (summary_word_counts <= max_summary_len)
    filtered_df = pd.DataFrame({
        "text": df.loc[mask, "Cleaned_Text"].to_numpy(),
        "summary": df.loc[mask, "Cleaned_Summary"].to_numpy(),
    })
    filtered_df["summary"] = filtered_df["summary"].apply(lambda s: f"sostok {s} eostok")

    X_tr_raw, X_te_raw, y_tr_raw, y_te_raw = train_test_split(
        filtered_df["text"].to_numpy(),
        filtered_df["summary"].to_numpy(),
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )

    # Fit source tokenizer strictly on training data
    full_x_tok = Tokenizer()
    full_x_tok.fit_on_texts(list(X_tr_raw))
    x_rare_info = rare_word_stats(full_x_tok, text_rare_thresh)

    X_tokenizer = Tokenizer(num_words=x_rare_info["kept_unique"])
    X_tokenizer.fit_on_texts(list(X_tr_raw))
    X_train = pad_sequences(X_tokenizer.texts_to_sequences(X_tr_raw), maxlen=max_text_len, padding="post")
    X_test = pad_sequences(X_tokenizer.texts_to_sequences(X_te_raw), maxlen=max_text_len, padding="post")
    X_voc = X_tokenizer.num_words + 1

    # Fit target tokenizer strictly on training data
    # Use max_summary_seq_len = max_summary_len + 2 so sostok and eostok are never truncated.
    max_summary_seq_len = max_summary_len + 2
    full_y_tok = Tokenizer()
    full_y_tok.fit_on_texts(list(y_tr_raw))
    y_rare_info = rare_word_stats(full_y_tok, summary_rare_thresh)

    y_tokenizer = Tokenizer(num_words=y_rare_info["kept_unique"])
    y_tokenizer.fit_on_texts(list(y_tr_raw))
    y_train = pad_sequences(y_tokenizer.texts_to_sequences(y_tr_raw), maxlen=max_summary_seq_len, padding="post")
    y_test = pad_sequences(y_tokenizer.texts_to_sequences(y_te_raw), maxlen=max_summary_seq_len, padding="post")
    y_voc = y_tokenizer.num_words + 1

    # Remove degenerate rows (only sostok + eostok after OOV dropping)
    X_train, y_train, dropped_train = _drop_degenerate_rows(X_train, y_train)
    X_test, y_test, dropped_test = _drop_degenerate_rows(X_test, y_test)

    return {
        "cleaned_df": df,
        "filtered_df": filtered_df,
        "text_word_counts": text_word_counts,
        "summary_word_counts": summary_word_counts,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_tokenizer": X_tokenizer,
        "y_tokenizer": y_tokenizer,
        "X_voc": X_voc,
        "y_voc": y_voc,
        "max_text_len": max_text_len,
        "max_summary_len": max_summary_len,
        "max_summary_seq_len": max_summary_seq_len,
        "stats": {
            "initial_rows": initial_rows,
            "dedup_rows": dedup_rows,
            "after_cleaning_rows": len(df),
            "filtered_rows": len(filtered_df),
            "text_within_ratio": text_within_ratio,
            "text_truncated_ratio": 1.0 - text_within_ratio,
            "summary_within_ratio": summary_within_ratio,
            "summary_truncated_ratio": 1.0 - summary_within_ratio,
            "x_rare_info": x_rare_info,
            "y_rare_info": y_rare_info,
            "dropped_train_degenerate": dropped_train,
            "dropped_test_degenerate": dropped_test,
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
        },
    }


def save_tokenizers(
    X_tokenizer: Tokenizer, y_tokenizer: Tokenizer, output_dir: str | Path = "."
) -> Tuple[Path, Path]:
    """Persist fitted source and target tokenizers as pickle files."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    x_path = out / "x_tokenizer.pkl"
    y_path = out / "y_tokenizer.pkl"
    with open(x_path, "wb") as f:
        pickle.dump(X_tokenizer, f)
    with open(y_path, "wb") as f:
        pickle.dump(y_tokenizer, f)
    return x_path, y_path


def load_tokenizers(output_dir: str | Path = ".") -> Tuple[Tokenizer, Tokenizer]:
    """Load persisted source and target tokenizers."""
    out = Path(output_dir)
    with open(out / "x_tokenizer.pkl", "rb") as f:
        x_tok = pickle.load(f)
    with open(out / "y_tokenizer.pkl", "rb") as f:
        y_tok = pickle.load(f)
    return x_tok, y_tok
