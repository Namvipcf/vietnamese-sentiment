"""Unit tests for the visualization module."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

matplotlib.use("Agg")  # Non-interactive backend for testing

from src.visualization import (
    generate_wordcloud,
    plot_confusion_matrix,
    plot_model_comparison,
    visualize_dataset,
)


class TestVisualizeDataset:
    """Tests for visualize_dataset function."""

    def test_returns_figure(self, tmp_path):
        # Create directories with files
        cat1 = tmp_path / "cat1"
        cat1.mkdir()
        (cat1 / "file1.txt").write_text("a")
        (cat1 / "file2.txt").write_text("b")

        cat2 = tmp_path / "cat2"
        cat2.mkdir()
        (cat2 / "file1.txt").write_text("c")

        data_dirs = {
            "Test Negative": str(cat1),
            "Test Positive": str(cat2),
        }
        fig = visualize_dataset(data_dirs)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_figure_has_axes(self, tmp_path):
        cat1 = tmp_path / "cat1"
        cat1.mkdir()
        (cat1 / "file1.txt").write_text("a")

        data_dirs = {"Train Negative": str(cat1)}
        fig = visualize_dataset(data_dirs)
        assert len(fig.axes) > 0
        plt.close(fig)


class TestGenerateWordcloud:
    """Tests for generate_wordcloud function."""

    def test_returns_figure(self):
        texts = ["hello world", "test sentence", "another text"]
        fig = generate_wordcloud(texts, "Test Cloud")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_title(self):
        texts = ["phim hay", "rất tốt", "tuyệt vời"]
        fig = generate_wordcloud(texts, "My Title")
        ax = fig.axes[0]
        assert ax.get_title() == "My Title"
        plt.close(fig)

    def test_axis_is_off(self):
        texts = ["some text here"]
        fig = generate_wordcloud(texts, "Test")
        ax = fig.axes[0]
        assert not ax.axison
        plt.close(fig)


class TestPlotModelComparison:
    """Tests for plot_model_comparison function."""

    @pytest.fixture
    def sample_results(self):
        return {
            "SVM": {
                "Train Accuracy": 0.93,
                "Test Accuracy": 0.88,
                "Training Time": 10.5,
            },
            "Naive Bayes": {
                "Train Accuracy": 0.88,
                "Test Accuracy": 0.85,
                "Training Time": 0.05,
            },
            "Logistic Regression": {
                "Train Accuracy": 0.91,
                "Test Accuracy": 0.88,
                "Training Time": 0.5,
            },
        }

    def test_returns_figure(self, sample_results):
        fig = plot_model_comparison(sample_results)
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_three_subplots(self, sample_results):
        fig = plot_model_comparison(sample_results)
        assert len(fig.axes) == 3
        plt.close(fig)

    def test_subplot_titles(self, sample_results):
        fig = plot_model_comparison(sample_results)
        titles = [ax.get_title() for ax in fig.axes]
        assert "Train Accuracy Comparison" in titles
        assert "Test Accuracy Comparison" in titles
        assert "Training Time Comparison" in titles
        plt.close(fig)


class TestPlotConfusionMatrix:
    """Tests for plot_confusion_matrix function."""

    def test_returns_figure(self):
        y_test = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 0]
        fig = plot_confusion_matrix(y_test, y_pred, "TestModel")
        assert isinstance(fig, plt.Figure)
        plt.close(fig)

    def test_has_title(self):
        y_test = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]
        fig = plot_confusion_matrix(y_test, y_pred, "SVM")
        ax = fig.axes[0]
        assert "SVM" in ax.get_title()
        plt.close(fig)

    def test_has_labels(self):
        y_test = [0, 0, 1, 1]
        y_pred = [0, 1, 0, 1]
        fig = plot_confusion_matrix(y_test, y_pred, "LR")
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Predicted"
        assert ax.get_ylabel() == "Actual"
        plt.close(fig)
