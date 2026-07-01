"""Visualization utilities for Vietnamese sentiment analysis."""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from wordcloud import WordCloud

from src.data_loader import count_files_in_directory


def visualize_dataset(data_dirs):
    """Visualize the dataset distribution as a bar chart.

    Args:
        data_dirs: Dictionary mapping category names to directory paths.

    Returns:
        matplotlib Figure object.
    """
    categories = list(data_dirs.keys())
    counts = [count_files_in_directory(d) for d in data_dirs.values()]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["red" if "Negative" in cat else "green" for cat in categories]
    ax.bar(categories, counts, color=colors)
    ax.set_xlabel("Categories")
    ax.set_ylabel("Number of Samples")
    ax.set_title("Dataset Distribution")
    return fig


def generate_wordcloud(texts, title):
    """Generate a word cloud from a list of texts.

    Args:
        texts: List of text strings.
        title: Title for the word cloud plot.

    Returns:
        matplotlib Figure object.
    """
    text = " ".join(texts)
    wordcloud = WordCloud(
        width=800, height=400, background_color="white"
    ).generate(text)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation="bilinear")
    ax.set_title(title)
    ax.axis("off")
    return fig


def plot_model_comparison(results):
    """Plot model comparison charts.

    Args:
        results: Dictionary mapping model names to result dicts with
                 'Train Accuracy', 'Test Accuracy', 'Training Time'.

    Returns:
        matplotlib Figure object.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    model_names = list(results.keys())

    # Train accuracy
    train_acc = [r["Train Accuracy"] for r in results.values()]
    axes[0].bar(model_names, train_acc)
    axes[0].set_title("Train Accuracy Comparison")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_ylim(0, 1)

    # Test accuracy
    test_acc = [r["Test Accuracy"] for r in results.values()]
    axes[1].bar(model_names, test_acc)
    axes[1].set_title("Test Accuracy Comparison")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0, 1)

    # Training time
    train_time = [r["Training Time"] for r in results.values()]
    axes[2].bar(model_names, train_time)
    axes[2].set_title("Training Time Comparison")
    axes[2].set_ylabel("Time (seconds)")

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_test, y_pred, model_name):
    """Plot a confusion matrix heatmap.

    Args:
        y_test: True labels.
        y_pred: Predicted labels.
        model_name: Name of the model for the title.

    Returns:
        matplotlib Figure object.
    """
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_test, y_pred)
    names = ["True Neg", "False Pos", "False Neg", "True Pos"]
    counts = [value for value in cm.flatten()]
    percentages = [
        "{0:.2%}".format(value) for value in cm.flatten() / np.sum(cm)
    ]
    labels = [
        f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(names, counts, percentages)
    ]
    labels = np.asarray(labels).reshape(2, 2)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=labels, cmap="Blues", fmt="", ax=ax)
    ax.set_title(f"Confusion Matrix - {model_name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return fig
