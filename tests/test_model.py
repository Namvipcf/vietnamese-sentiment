"""Unit tests for the model module."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC

from src.feature_extraction import apply_svd, create_tfidf_features
from src.model import (
    evaluate_model,
    get_confusion_matrix,
    predict_sentiment,
    train_model,
)


@pytest.fixture
def sample_data():
    """Create sample training and test data."""
    train_texts = [
        "phim rất hay tuyệt vời",
        "diễn xuất tuyệt vời",
        "nội dung hấp dẫn",
        "phim rất tốt",
        "hay quá đi",
        "phim tệ quá",
        "diễn xuất dở",
        "nội dung nhàm chán",
        "phim dở lắm",
        "chán quá đi",
    ]
    train_labels = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]

    test_texts = [
        "phim hay lắm",
        "dở quá",
    ]
    test_labels = [1, 0]

    return train_texts, train_labels, test_texts, test_labels


@pytest.fixture
def tfidf_data(sample_data):
    """Create TF-IDF features from sample data."""
    train_texts, train_labels, test_texts, test_labels = sample_data
    tfidf_vect, X_train, X_test = create_tfidf_features(
        train_texts, test_texts, max_features=100
    )
    return tfidf_vect, X_train, X_test, train_labels, test_labels


class TestTrainModel:
    """Tests for train_model function."""

    def test_returns_model_and_time(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        trained_model, train_time = train_model(model, X_train, y_train)
        assert trained_model is not None
        assert isinstance(train_time, float)
        assert train_time >= 0

    def test_model_is_fitted(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        trained_model, _ = train_model(model, X_train, y_train)
        # A fitted model should have classes_
        assert hasattr(trained_model, "classes_")

    def test_works_with_svm(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        svd, X_train_svd, X_test_svd = apply_svd(X_train, X_test, n_components=3)
        model = SVC(random_state=42)
        trained_model, train_time = train_model(model, X_train_svd, y_train)
        assert hasattr(trained_model, "support_vectors_")
        assert train_time >= 0

    def test_works_with_naive_bayes(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = MultinomialNB()
        trained_model, train_time = train_model(model, X_train, y_train)
        assert hasattr(trained_model, "class_log_prior_")
        assert train_time >= 0


class TestEvaluateModel:
    """Tests for evaluate_model function."""

    def test_returns_expected_keys(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_train, X_test, y_train, y_test)
        assert "train_accuracy" in result
        assert "test_accuracy" in result
        assert "predictions" in result
        assert "classification_report" in result

    def test_accuracy_range(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_train, X_test, y_train, y_test)
        assert 0 <= result["train_accuracy"] <= 1
        assert 0 <= result["test_accuracy"] <= 1

    def test_predictions_shape(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_train, X_test, y_train, y_test)
        assert len(result["predictions"]) == len(y_test)

    def test_predictions_are_valid_labels(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_train, X_test, y_train, y_test)
        for pred in result["predictions"]:
            assert pred in [0, 1]

    def test_classification_report_is_dict(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        result = evaluate_model(model, X_train, X_test, y_train, y_test)
        assert isinstance(result["classification_report"], dict)
        assert "accuracy" in result["classification_report"]


class TestGetConfusionMatrix:
    """Tests for get_confusion_matrix function."""

    def test_shape_binary(self):
        y_test = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 0]
        cm = get_confusion_matrix(y_test, y_pred)
        assert cm.shape == (2, 2)

    def test_perfect_predictions(self):
        y_test = [0, 0, 1, 1]
        y_pred = [0, 0, 1, 1]
        cm = get_confusion_matrix(y_test, y_pred)
        assert cm[0, 0] == 2  # true negatives
        assert cm[1, 1] == 2  # true positives
        assert cm[0, 1] == 0  # false positives
        assert cm[1, 0] == 0  # false negatives

    def test_all_wrong_predictions(self):
        y_test = [0, 0, 1, 1]
        y_pred = [1, 1, 0, 0]
        cm = get_confusion_matrix(y_test, y_pred)
        assert cm[0, 0] == 0
        assert cm[1, 1] == 0
        assert cm[0, 1] == 2
        assert cm[1, 0] == 2

    def test_sum_equals_total_samples(self):
        y_test = [0, 0, 1, 1, 0, 1]
        y_pred = [0, 1, 1, 0, 0, 1]
        cm = get_confusion_matrix(y_test, y_pred)
        assert cm.sum() == len(y_test)


class TestPredictSentiment:
    """Tests for predict_sentiment function."""

    @pytest.fixture
    def trained_model_and_vectorizer(self, tfidf_data):
        """Train a model for prediction testing."""
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        model = LogisticRegression(random_state=42, max_iter=1000)
        model.fit(X_train, y_train)
        return model, tfidf_vect

    def test_returns_list(self, trained_model_and_vectorizer):
        model, tfidf_vect = trained_model_and_vectorizer
        sentences = ["phim hay", "phim dở"]
        result = predict_sentiment(model, tfidf_vect, sentences)
        assert isinstance(result, list)

    def test_correct_length(self, trained_model_and_vectorizer):
        model, tfidf_vect = trained_model_and_vectorizer
        sentences = ["phim hay", "phim dở", "bình thường"]
        result = predict_sentiment(model, tfidf_vect, sentences)
        assert len(result) == 3

    def test_valid_labels(self, trained_model_and_vectorizer):
        model, tfidf_vect = trained_model_and_vectorizer
        sentences = ["phim hay"]
        result = predict_sentiment(model, tfidf_vect, sentences)
        assert result[0] in ["Positive", "Negative"]

    def test_with_svd(self, tfidf_data):
        tfidf_vect, X_train, X_test, y_train, y_test = tfidf_data
        svd, X_train_svd, X_test_svd = apply_svd(X_train, X_test, n_components=3)
        model = SVC(random_state=42)
        model.fit(X_train_svd, y_train)
        sentences = ["phim hay", "phim dở"]
        result = predict_sentiment(model, tfidf_vect, sentences, svd=svd)
        assert len(result) == 2
        for label in result:
            assert label in ["Positive", "Negative"]

    def test_single_sentence(self, trained_model_and_vectorizer):
        model, tfidf_vect = trained_model_and_vectorizer
        result = predict_sentiment(model, tfidf_vect, ["phim hay quá"])
        assert len(result) == 1
        assert result[0] in ["Positive", "Negative"]
