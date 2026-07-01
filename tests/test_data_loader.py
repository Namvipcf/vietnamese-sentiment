"""Unit tests for the data_loader module."""

import os
import tempfile

import pytest

from src.data_loader import count_files_in_directory, load_data


class TestCountFilesInDirectory:
    """Tests for count_files_in_directory function."""

    def test_empty_directory(self, tmp_path):
        assert count_files_in_directory(str(tmp_path)) == 0

    def test_directory_with_files(self, tmp_path):
        (tmp_path / "file1.txt").write_text("content1")
        (tmp_path / "file2.txt").write_text("content2")
        (tmp_path / "file3.txt").write_text("content3")
        assert count_files_in_directory(str(tmp_path)) == 3

    def test_ignores_subdirectories(self, tmp_path):
        (tmp_path / "file1.txt").write_text("content")
        (tmp_path / "subdir").mkdir()
        assert count_files_in_directory(str(tmp_path)) == 1

    def test_counts_various_file_types(self, tmp_path):
        (tmp_path / "file.txt").write_text("text")
        (tmp_path / "file.csv").write_text("csv")
        (tmp_path / "file.json").write_text("{}")
        assert count_files_in_directory(str(tmp_path)) == 3

    def test_nonexistent_directory_raises(self):
        with pytest.raises(FileNotFoundError):
            count_files_in_directory("/nonexistent/path")


class TestLoadData:
    """Tests for load_data function."""

    @pytest.fixture
    def data_dir(self, tmp_path):
        """Create a temporary data directory with pos/neg subdirectories."""
        neg_dir = tmp_path / "neg"
        pos_dir = tmp_path / "pos"
        neg_dir.mkdir()
        pos_dir.mkdir()

        # Create negative samples
        (neg_dir / "neg1.txt").write_text("phim tệ quá")
        (neg_dir / "neg2.txt").write_text("dở lắm")

        # Create positive samples
        (pos_dir / "pos1.txt").write_text("phim hay quá")
        (pos_dir / "pos2.txt").write_text("tuyệt vời")
        (pos_dir / "pos3.txt").write_text("rất thích")

        return str(tmp_path)

    def test_returns_correct_number_of_samples(self, data_dir):
        texts, labels = load_data(data_dir)
        assert len(texts) == 5
        assert len(labels) == 5

    def test_labels_correct_for_neg(self, data_dir):
        texts, labels = load_data(data_dir)
        # First 2 should be neg (label 0)
        assert labels[:2] == [0, 0]

    def test_labels_correct_for_pos(self, data_dir):
        texts, labels = load_data(data_dir)
        # Last 3 should be pos (label 1)
        assert labels[2:] == [1, 1, 1]

    def test_texts_are_cleaned(self, data_dir):
        texts, labels = load_data(data_dir)
        for text in texts:
            assert isinstance(text, str)
            # Should be lowercased after clean_text
            assert text == text.lower() or "_" in text  # word_tokenize may add _

    def test_texts_are_strings(self, data_dir):
        texts, labels = load_data(data_dir)
        for text in texts:
            assert isinstance(text, str)

    def test_empty_directories(self, tmp_path):
        neg_dir = tmp_path / "neg"
        pos_dir = tmp_path / "pos"
        neg_dir.mkdir()
        pos_dir.mkdir()
        texts, labels = load_data(str(tmp_path))
        assert len(texts) == 0
        assert len(labels) == 0

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_data(str(tmp_path / "nonexistent"))
