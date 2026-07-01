"""Text preprocessing utilities for Vietnamese sentiment analysis."""

import os
import re
import string

import emoji
from underthesea import word_tokenize, text_normalize


def remove_emojis(text):
    """Remove all emoji characters from text."""
    return "".join(char for char in text if not emoji.is_emoji(char))


def clean_text(text):
    """Clean and normalize Vietnamese text for sentiment analysis.

    Steps: lowercase, remove emojis, reduce repeated chars, normalize
    punctuation spacing, strip punctuation, normalize whitespace,
    normalize Vietnamese diacritics, and word-tokenize.
    """
    text = text.lower()
    text = remove_emojis(text)
    text = re.sub(r"([a-z]+?)\1+", r"\1", text)
    text = text.replace("_", " ")
    text = re.sub(
        r"(\w)\s*([" + string.punctuation + r"])\s*(\w)", r"\1 \2 \3", text
    )
    text = re.sub(r"(\w)\s*([" + string.punctuation + r"])", r"\1 \2", text)
    text = re.sub(
        f"([{string.punctuation}])([{string.punctuation}])+", r"\1", text
    )

    text = text.strip()
    while text.endswith(tuple(string.punctuation + string.whitespace)):
        text = text[:-1]
    while text.startswith(tuple(string.punctuation + string.whitespace)):
        text = text[1:]

    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text)
    text = text_normalize(text)
    text = word_tokenize(text, format="text")

    return text


def load_data(directory):
    """Load sentiment data from a directory with neg/ and pos/ subdirectories.

    Returns:
        tuple: (texts, labels) where labels are 0=neg, 1=pos.
    """
    texts = []
    labels = []
    for label, sentiment in enumerate(["neg", "pos"]):
        sentiment_dir = os.path.join(directory, sentiment)
        for filename in os.listdir(sentiment_dir):
            file_path = os.path.join(sentiment_dir, filename)
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read().strip()
                text = clean_text(text)
                texts.append(text)
                labels.append(label)
    return texts, labels
