"""Model training and evaluation for Vietnamese sentiment analysis."""

import time

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_model(model, X_train, y_train):
    """Train a model and return training time.

    Args:
        model: A scikit-learn classifier.
        X_train: Training features.
        y_train: Training labels.

    Returns:
        Tuple of (trained_model, training_time_seconds).
    """
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    return model, train_time


def evaluate_model(model, X_train, X_test, y_train, y_test):
    """Evaluate a trained model on train and test sets.

    Args:
        model: A trained scikit-learn classifier.
        X_train: Training features.
        X_test: Test features.
        y_train: Training labels.
        y_test: Test labels.

    Returns:
        Dictionary with train_accuracy, test_accuracy, predictions, and report.
    """
    train_accuracy = model.score(X_train, y_train)
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    return {
        "train_accuracy": train_accuracy,
        "test_accuracy": test_accuracy,
        "predictions": y_pred,
        "classification_report": report,
    }


def get_confusion_matrix(y_test, y_pred):
    """Compute confusion matrix.

    Args:
        y_test: True labels.
        y_pred: Predicted labels.

    Returns:
        Confusion matrix as numpy array.
    """
    return confusion_matrix(y_test, y_pred)


def predict_sentiment(model, tfidf_vect, sentences, svd=None):
    """Predict sentiment for a list of sentences.

    Args:
        model: Trained classifier.
        tfidf_vect: Fitted TF-IDF vectorizer.
        sentences: List of text sentences.
        svd: Optional fitted SVD transformer.

    Returns:
        List of predicted labels as strings ('Positive' or 'Negative').
    """
    sentences_tfidf = tfidf_vect.transform(sentences)

    if svd is not None:
        sentences_tfidf = svd.transform(sentences_tfidf)

    predictions = model.predict(sentences_tfidf)

    label_mapping = {0: "Negative", 1: "Positive"}
    predicted_labels = [label_mapping[pred] for pred in predictions]

    return predicted_labels
