"""Utility functions for Vietnamese sentiment analysis with proper error handling."""

import logging
import os
import re
import string
import time

import emoji
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from underthesea import text_normalize, word_tokenize
from wordcloud import WordCloud

logger = logging.getLogger(__name__)


def remove_emojis(text):
    """Remove emoji characters from text.

    Raises:
        TypeError: If text is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    return "".join(char for char in text if not emoji.is_emoji(char))


def clean_text(text):
    """Clean and tokenize Vietnamese text.

    Raises:
        TypeError: If text is not a string.
        ValueError: If text is empty after stripping whitespace.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected str, got {type(text).__name__}")
    if not text.strip():
        raise ValueError("Input text is empty")

    text = text.lower()
    text = remove_emojis(text)
    text = re.sub(r"([a-z]+?)\1+", r"\1", text)
    text = text.replace("_", " ")
    text = re.sub(
        r"(\w)\s*([" + re.escape(string.punctuation) + r"])\s*(\w)",
        r"\1 \2 \3",
        text,
    )
    text = re.sub(r"(\w)\s*([" + re.escape(string.punctuation) + r"])", r"\1 \2", text)
    text = re.sub(
        f"([{re.escape(string.punctuation)}])([{re.escape(string.punctuation)}])+",
        r"\1",
        text,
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


def load_data(directory):
    """Load sentiment data from a directory containing 'neg' and 'pos' subdirectories.

    Raises:
        FileNotFoundError: If directory or required subdirectories do not exist.
        RuntimeError: If no files could be loaded successfully.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Data directory not found: {directory}")

    texts = []
    labels = []
    skipped_files = []

    for label, sentiment in enumerate(["neg", "pos"]):
        sentiment_dir = os.path.join(directory, sentiment)
        if not os.path.isdir(sentiment_dir):
            raise FileNotFoundError(
                f"Sentiment subdirectory not found: {sentiment_dir}"
            )

        filenames = os.listdir(sentiment_dir)
        if not filenames:
            raise FileNotFoundError(
                f"No files found in sentiment directory: {sentiment_dir}"
            )

        for filename in filenames:
            file_path = os.path.join(sentiment_dir, filename)
            if not os.path.isfile(file_path):
                continue
            try:
                with open(file_path, "r", encoding="utf-8") as file:
                    text = file.read().strip()
                    if not text:
                        skipped_files.append((file_path, "empty file"))
                        continue
                    text = clean_text(text)
                    texts.append(text)
                    labels.append(label)
            except (UnicodeDecodeError, OSError) as exc:
                skipped_files.append((file_path, str(exc)))
                logger.warning("Skipping file %s: %s", file_path, exc)

    if skipped_files:
        logger.warning(
            "Skipped %d file(s) during loading: %s",
            len(skipped_files),
            skipped_files[:5],
        )

    if not texts:
        raise RuntimeError(
            f"No files were loaded successfully from {directory}. "
            f"Skipped {len(skipped_files)} file(s)."
        )

    return texts, labels


def count_files_in_directory(directory):
    """Count the number of files in a directory.

    Raises:
        FileNotFoundError: If the directory does not exist.
    """
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Directory not found: {directory}")
    return len(
        [
            name
            for name in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, name))
        ]
    )


def visualize_dataset(
    data_train_dir="data_train/train", data_test_dir="data_test/test"
):
    """Visualize the dataset distribution as a bar chart.

    Raises:
        FileNotFoundError: If any of the required data directories do not exist.
    """
    dirs = {
        "Test Negative": os.path.join(data_test_dir, "neg"),
        "Test Positive": os.path.join(data_test_dir, "pos"),
        "Train Negative": os.path.join(data_train_dir, "neg"),
        "Train Positive": os.path.join(data_train_dir, "pos"),
    }

    counts = {}
    for category, path in dirs.items():
        counts[category] = count_files_in_directory(path)

    plt.figure(figsize=(10, 6))
    colors = ["red", "green", "red", "green"]
    plt.bar(list(counts.keys()), list(counts.values()), color=colors)
    plt.xlabel("Categories")
    plt.ylabel("Number of Samples")
    plt.title("Dataset Distribution")
    plt.show()


def generate_wordcloud(texts, title):
    """Generate and display a word cloud from a list of texts.

    Raises:
        ValueError: If texts is empty or all texts are blank.
    """
    if not texts:
        raise ValueError("Cannot generate word cloud from empty text list")

    text = " ".join(texts)
    if not text.strip():
        raise ValueError("All texts are blank; cannot generate word cloud")

    wordcloud = WordCloud(width=800, height=400, background_color="white").generate(
        text
    )
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.title(title)
    plt.axis("off")
    plt.show()


def create_tfidf_features(X_train, X_test, max_features=30000):
    """Create TF-IDF feature matrices for train and test sets.

    Raises:
        ValueError: If X_train or X_test is empty.
    """
    if not X_train:
        raise ValueError("X_train is empty")
    if not X_test:
        raise ValueError("X_test is empty")

    tfidf_vect = TfidfVectorizer(analyzer="word", max_features=max_features)
    tfidf_vect.fit(X_train)
    X_train_tfidf = tfidf_vect.transform(X_train)
    X_test_tfidf = tfidf_vect.transform(X_test)
    return tfidf_vect, X_train_tfidf, X_test_tfidf


def train_and_evaluate(
    models,
    X_train_tfidf,
    X_train_tfidf_svd,
    X_test_tfidf,
    X_test_tfidf_svd,
    y_train,
    y_test,
):
    """Train models and evaluate their performance.

    Unlike the original code that silently caught and discarded exceptions,
    this version collects errors and re-raises them after all models have been
    attempted so that callers are aware of failures.

    Returns:
        tuple: (results dict, predictions dict)

    Raises:
        RuntimeError: If one or more models failed during training/evaluation.
    """
    results = {}
    predictions = {}
    errors = {}

    for name, model in models.items():
        print(f"Processing {name}...")
        try:
            start_time = time.time()

            if name == "SVM":
                model.fit(X_train_tfidf_svd, y_train)
                train_accuracy = model.score(X_train_tfidf_svd, y_train)
                y_pred = model.predict(X_test_tfidf_svd)
            else:
                model.fit(X_train_tfidf, y_train)
                train_accuracy = model.score(X_train_tfidf, y_train)
                y_pred = model.predict(X_test_tfidf)

            test_accuracy = accuracy_score(y_test, y_pred)
            train_time = time.time() - start_time

            results[name] = {
                "Train Accuracy": train_accuracy,
                "Test Accuracy": test_accuracy,
                "Training Time": train_time,
            }
            predictions[name] = y_pred

            print(f"{name}:")
            print(f"  Train Accuracy: {train_accuracy:.5f}")
            print(f"  Test Accuracy:  {test_accuracy:.5f}")
            print(f"  Training Time:  {train_time:.5f}s")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred))

        except Exception as exc:
            logger.error("Model '%s' failed: %s", name, exc, exc_info=True)
            errors[name] = exc
            print(f"ERROR training {name}: {exc}")

        print("-" * 50)

    if errors:
        failed = ", ".join(f"{k}: {v}" for k, v in errors.items())
        raise RuntimeError(f"Model training failed for: {failed}")

    return results, predictions


def plot_results(results):
    """Plot accuracy comparison and training time charts.

    Raises:
        ValueError: If results is empty.
    """
    if not results:
        raise ValueError("No results to plot")

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    ax1 = sns.barplot(
        x=list(results.keys()),
        y=[r["Train Accuracy"] for r in results.values()],
    )
    plt.title("Train Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    for i, v in enumerate([r["Train Accuracy"] for r in results.values()]):
        ax1.text(i, v, f"{v:.4f}", ha="center", va="bottom")

    plt.subplot(1, 3, 2)
    ax2 = sns.barplot(
        x=list(results.keys()),
        y=[r["Test Accuracy"] for r in results.values()],
    )
    plt.title("Test Accuracy Comparison")
    plt.ylabel("Accuracy")
    plt.ylim(0, 1)
    for i, v in enumerate([r["Test Accuracy"] for r in results.values()]):
        ax2.text(i, v, f"{v:.4f}", ha="center", va="bottom")

    plt.subplot(1, 3, 3)
    ax3 = sns.barplot(
        x=list(results.keys()),
        y=[r["Training Time"] for r in results.values()],
    )
    plt.title("Training Time Comparison")
    plt.ylabel("Time (seconds)")
    for i, v in enumerate([r["Training Time"] for r in results.values()]):
        ax3.text(i, v, f"{v:.2f}", ha="center", va="bottom")

    plt.tight_layout()
    plt.show()


def model_evaluation(y_test, y_pred, model_name):
    """Display confusion matrix and classification report for a model.

    Raises:
        ValueError: If y_test and y_pred have different lengths.
    """
    if len(y_test) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_test has {len(y_test)} elements, "
            f"y_pred has {len(y_pred)} elements"
        )

    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    names = ["True Neg", "False Pos", "False Neg", "True Pos"]
    counts = [value for value in cm.flatten()]
    percentages = ["{0:.2%}".format(value) for value in cm.flatten() / np.sum(cm)]
    labels = [f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(names, counts, percentages)]
    labels = np.asarray(labels).reshape(2, 2)
    sns.heatmap(cm, annot=labels, cmap="Blues", fmt="")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    print(f"Classification Report for {model_name}:")
    print(classification_report(y_test, y_pred))
    print("-" * 50)


def test_model(model, tfidf_vect, svd, sentences, model_name):
    """Test a trained model on new sentences and print predictions.

    Raises:
        ValueError: If sentences is empty.
        TypeError: If model or tfidf_vect is None.
    """
    if model is None:
        raise TypeError("model must not be None")
    if tfidf_vect is None:
        raise TypeError("tfidf_vect must not be None")
    if not sentences:
        raise ValueError("sentences list is empty")

    sentences_tfidf = tfidf_vect.transform(sentences)

    if svd is not None:
        sentences_tfidf = svd.transform(sentences_tfidf)

    predictions = model.predict(sentences_tfidf)

    label_mapping = {0: "Negative", 1: "Positive"}
    predicted_labels = [label_mapping[pred] for pred in predictions]

    print(f"Prediction results for model: {model_name}")
    for sentence, label in zip(sentences, predicted_labels):
        print(f"  '{sentence}' => {label}")

    return predicted_labels
