"""Feature extraction utilities for Vietnamese sentiment analysis."""

from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_features(X_train, X_test, max_features=30000):
    """Create TF-IDF feature vectors from text data.

    Args:
        X_train: List of training text documents.
        X_test: List of test text documents.
        max_features: Maximum number of features for TF-IDF.

    Returns:
        Tuple of (tfidf_vectorizer, X_train_tfidf, X_test_tfidf).
    """
    tfidf_vect = TfidfVectorizer(analyzer="word", max_features=max_features)
    tfidf_vect.fit(X_train)
    X_train_tfidf = tfidf_vect.transform(X_train)
    X_test_tfidf = tfidf_vect.transform(X_test)
    return tfidf_vect, X_train_tfidf, X_test_tfidf


def apply_svd(X_train_tfidf, X_test_tfidf, n_components=300, random_state=42):
    """Apply TruncatedSVD dimensionality reduction.

    Args:
        X_train_tfidf: TF-IDF matrix for training data.
        X_test_tfidf: TF-IDF matrix for test data.
        n_components: Number of SVD components.
        random_state: Random state for reproducibility.

    Returns:
        Tuple of (svd_model, X_train_svd, X_test_svd).
    """
    svd = TruncatedSVD(n_components=n_components, random_state=random_state)
    svd.fit(X_train_tfidf)
    X_train_svd = svd.transform(X_train_tfidf)
    X_test_svd = svd.transform(X_test_tfidf)
    return svd, X_train_svd, X_test_svd
