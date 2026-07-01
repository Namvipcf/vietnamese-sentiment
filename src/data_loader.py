"""Data loading utilities for Vietnamese sentiment analysis."""

import os

from src.preprocessing import clean_text


def count_files_in_directory(directory):
    """Count the number of files in a directory (non-recursive)."""
    return len(
        [
            name
            for name in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, name))
        ]
    )


def load_data(directory):
    """Load sentiment data from a directory structure.

    Expects the directory to contain 'neg' and 'pos' subdirectories,
    each containing .txt files with one review per file.

    Args:
        directory: Path to the data directory containing 'neg' and 'pos' folders.

    Returns:
        Tuple of (texts, labels) where labels are 0 for negative, 1 for positive.
    """
    texts = []
    labels = []
    for label, sentiment in enumerate(["neg", "pos"]):
        sentiment_dir = os.path.join(directory, sentiment)
        for filename in sorted(os.listdir(sentiment_dir)):
            file_path = os.path.join(sentiment_dir, filename)
            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read().strip()
                text = clean_text(text)
                texts.append(text)
                labels.append(label)
    return texts, labels
