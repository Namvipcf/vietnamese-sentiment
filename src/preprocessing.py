"""Text preprocessing utilities for Vietnamese sentiment analysis."""

import re
import string

import emoji
from underthesea import text_normalize, word_tokenize


def remove_emojis(text):
    """Remove all emoji characters from text."""
    return "".join(char for char in text if not emoji.is_emoji(char))


def clean_text(text):
    """Clean and normalize Vietnamese text for sentiment analysis.

    Steps:
    1. Lowercase
    2. Remove emojis
    3. Reduce repeated characters (e.g., 'aaabbb' -> 'ab')
    4. Replace underscores with spaces
    5. Add spacing around punctuation
    6. Reduce consecutive punctuation
    7. Strip leading/trailing punctuation and whitespace
    8. Remove all punctuation
    9. Normalize whitespace
    10. Normalize Vietnamese text (diacritics)
    11. Word tokenization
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
    while text and text[-1] in string.punctuation + string.whitespace:
        text = text[:-1]
    while text and text[0] in string.punctuation + string.whitespace:
        text = text[1:]

    text = text.translate(str.maketrans("", "", string.punctuation))

    text = re.sub(r"\s+", " ", text)

    text = text_normalize(text)
    text = word_tokenize(text, format="text")

    return text
