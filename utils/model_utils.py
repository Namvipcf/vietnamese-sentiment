"""Model training, evaluation, and prediction utilities."""

import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report


def create_tfidf_features(X_train, X_test, max_features=30000):
    """Fit TF-IDF vectorizer on training data and transform both splits.

    Returns:
        tuple: (tfidf_vect, X_train_tfidf, X_test_tfidf)
    """
    tfidf_vect = TfidfVectorizer(analyzer="word", max_features=max_features)
    tfidf_vect.fit(X_train)
    X_train_tfidf = tfidf_vect.transform(X_train)
    X_test_tfidf = tfidf_vect.transform(X_test)
    return tfidf_vect, X_train_tfidf, X_test_tfidf


def train_and_evaluate_model(
    model, X_train, X_test, y_train, y_test, model_name
):
    """Train a model, compute metrics, and print a classification report.

    Args:
        model: sklearn estimator
        X_train: training features
        X_test: test features
        y_train: training labels
        y_test: test labels
        model_name: display name for logging

    Returns:
        dict with keys: "Train Accuracy", "Test Accuracy", "Training Time",
        "predictions".
    """
    print(f"Processing {model_name}...")
    start_time = time.time()

    model.fit(X_train, y_train)
    train_accuracy = model.score(X_train, y_train)
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    train_time = time.time() - start_time

    print(f"{model_name}:")
    print(f"  Model Accuracy on the train set: {train_accuracy:.5f}")
    print(f"  Model Accuracy on the test set: {test_accuracy:.5f}")
    print(f"  Training Time: {train_time:.5f} seconds")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred))
    print("-" * 50)

    return {
        "Train Accuracy": train_accuracy,
        "Test Accuracy": test_accuracy,
        "Training Time": train_time,
        "predictions": y_pred,
    }


def test_model(model, tfidf_vect, svd, sentences, model_name):
    """Predict sentiment for a list of sentences and print results.

    Args:
        model: trained sklearn estimator
        tfidf_vect: fitted TfidfVectorizer
        svd: fitted TruncatedSVD (or None to skip dimensionality reduction)
        sentences: list of raw text strings
        model_name: display name for logging

    Returns:
        list of predicted label strings ("Positive" / "Negative")
    """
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
