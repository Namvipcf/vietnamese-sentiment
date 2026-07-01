"""Unit tests for the feature_extraction module."""

import numpy as np
import pytest
from scipy.sparse import issparse

from src.feature_extraction import apply_svd, create_tfidf_features


class TestCreateTfidfFeatures:
    """Tests for create_tfidf_features function."""

    @pytest.fixture
    def sample_texts(self):
        """Sample Vietnamese texts for testing."""
        train = [
            "phim này rất hay",
            "diễn viên đóng tốt",
            "nội dung phim tệ",
            "kịch bản dở quá",
            "phim hay nhất năm",
            "rất thích bộ phim này",
        ]
        test = [
            "phim quá hay",
            "nội dung dở",
        ]
        return train, test

    def test_returns_three_elements(self, sample_texts):
        train, test = sample_texts
        result = create_tfidf_features(train, test)
        assert len(result) == 3

    def test_vectorizer_fitted(self, sample_texts):
        train, test = sample_texts
        tfidf_vect, _, _ = create_tfidf_features(train, test)
        assert hasattr(tfidf_vect, "vocabulary_")
        assert len(tfidf_vect.vocabulary_) > 0

    def test_train_shape(self, sample_texts):
        train, test = sample_texts
        _, X_train_tfidf, _ = create_tfidf_features(train, test)
        assert X_train_tfidf.shape[0] == len(train)

    def test_test_shape(self, sample_texts):
        train, test = sample_texts
        _, _, X_test_tfidf = create_tfidf_features(train, test)
        assert X_test_tfidf.shape[0] == len(test)

    def test_output_is_sparse(self, sample_texts):
        train, test = sample_texts
        _, X_train_tfidf, X_test_tfidf = create_tfidf_features(train, test)
        assert issparse(X_train_tfidf)
        assert issparse(X_test_tfidf)

    def test_max_features_parameter(self, sample_texts):
        train, test = sample_texts
        _, X_train_tfidf, _ = create_tfidf_features(train, test, max_features=5)
        assert X_train_tfidf.shape[1] <= 5

    def test_values_are_non_negative(self, sample_texts):
        train, test = sample_texts
        _, X_train_tfidf, _ = create_tfidf_features(train, test)
        assert (X_train_tfidf.toarray() >= 0).all()

    def test_same_feature_space(self, sample_texts):
        train, test = sample_texts
        _, X_train_tfidf, X_test_tfidf = create_tfidf_features(train, test)
        assert X_train_tfidf.shape[1] == X_test_tfidf.shape[1]


class TestApplySvd:
    """Tests for apply_svd function."""

    @pytest.fixture
    def tfidf_matrices(self):
        """Create sample TF-IDF matrices for testing."""
        train = [
            "phim này rất hay",
            "diễn viên đóng tốt",
            "nội dung phim tệ",
            "kịch bản dở quá",
            "phim hay nhất năm",
            "rất thích bộ phim này",
            "cảm động quá",
            "không hay lắm",
        ]
        test = ["phim quá hay", "nội dung dở"]
        _, X_train, X_test = create_tfidf_features(train, test)
        return X_train, X_test

    def test_returns_three_elements(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        result = apply_svd(X_train, X_test, n_components=3)
        assert len(result) == 3

    def test_reduces_dimensions(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        n_components = 3
        _, X_train_svd, _ = apply_svd(X_train, X_test, n_components=n_components)
        assert X_train_svd.shape[1] == n_components

    def test_preserves_sample_count(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        _, X_train_svd, X_test_svd = apply_svd(X_train, X_test, n_components=3)
        assert X_train_svd.shape[0] == X_train.shape[0]
        assert X_test_svd.shape[0] == X_test.shape[0]

    def test_output_is_dense(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        _, X_train_svd, X_test_svd = apply_svd(X_train, X_test, n_components=3)
        assert isinstance(X_train_svd, np.ndarray)
        assert isinstance(X_test_svd, np.ndarray)

    def test_reproducibility_with_random_state(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        _, X_train_svd1, _ = apply_svd(X_train, X_test, n_components=3, random_state=42)
        _, X_train_svd2, _ = apply_svd(X_train, X_test, n_components=3, random_state=42)
        np.testing.assert_array_almost_equal(X_train_svd1, X_train_svd2)

    def test_svd_model_has_components(self, tfidf_matrices):
        X_train, X_test = tfidf_matrices
        svd, _, _ = apply_svd(X_train, X_test, n_components=3, random_state=42)
        assert hasattr(svd, "components_")
        assert svd.components_.shape[0] == 3
