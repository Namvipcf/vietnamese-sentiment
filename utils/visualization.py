"""Visualization utilities for sentiment analysis results."""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from wordcloud import WordCloud


def count_files_in_directory(directory):
    """Count the number of files in a directory."""
    return len(
        [
            name
            for name in os.listdir(directory)
            if os.path.isfile(os.path.join(directory, name))
        ]
    )


def visualize_dataset(data_dirs):
    """Plot bar chart showing dataset distribution.

    Args:
        data_dirs: dict mapping category names to directory paths,
                   e.g. {"Test Negative": "data_test/test/neg", ...}
    """
    categories = list(data_dirs.keys())
    counts = [count_files_in_directory(d) for d in data_dirs.values()]
    colors = ["red" if "Negative" in c else "green" for c in categories]

    plt.figure(figsize=(10, 6))
    plt.bar(categories, counts, color=colors)
    plt.xlabel("Categories")
    plt.ylabel("Number of Samples")
    plt.title("Dataset Distribution")
    plt.show()


def generate_wordcloud(texts, title):
    """Generate and display a word cloud from a list of texts."""
    text = " ".join(texts)
    wordcloud = WordCloud(
        width=800, height=400, background_color="white"
    ).generate(text)
    plt.figure(figsize=(10, 5))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.title(title)
    plt.axis("off")
    plt.show()


def plot_comparison_bars(results):
    """Plot side-by-side bar charts comparing model results.

    Args:
        results: dict of {model_name: {"Train Accuracy": ...,
                 "Test Accuracy": ..., "Training Time": ...}}
    """
    metrics_config = [
        ("Train Accuracy", "Train Accuracy Comparison", "Accuracy", (0, 1), ".4f"),
        ("Test Accuracy", "Test Accuracy Comparison", "Accuracy", (0, 1), ".4f"),
        ("Training Time", "Training Time Comparison", "Time (seconds)", None, ".2f"),
    ]

    plt.figure(figsize=(15, 5))
    model_names = list(results.keys())

    for idx, (key, title, ylabel, ylim, fmt) in enumerate(metrics_config, 1):
        plt.subplot(1, 3, idx)
        values = [results[m][key] for m in model_names]
        ax = sns.barplot(x=model_names, y=values)
        plt.title(title)
        plt.ylabel(ylabel)
        if ylim:
            plt.ylim(*ylim)
        for i, v in enumerate(values):
            ax.text(i, v, f"{v:{fmt}}", ha="center", va="bottom")

    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(y_test, y_pred, model_name, cmap="Blues"):
    """Plot annotated confusion matrix and print classification report.

    Args:
        y_test: true labels
        y_pred: predicted labels
        model_name: name displayed in the title
        cmap: colormap for the heatmap
    """
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    names = ["True Neg", "False Pos", "False Neg", "True Pos"]
    counts = [value for value in cm.flatten()]
    percentages = ["{0:.2%}".format(value) for value in cm.flatten() / np.sum(cm)]
    labels = [
        f"{v1}\n{v2}\n{v3}" for v1, v2, v3 in zip(names, counts, percentages)
    ]
    labels = np.asarray(labels).reshape(2, 2)
    sns.heatmap(cm, annot=labels, cmap=cmap, fmt="")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()

    print(f"Classification Report for {model_name}:")
    print(classification_report(y_test, y_pred))
    print("-" * 50)
