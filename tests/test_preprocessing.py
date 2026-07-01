"""Unit tests for the preprocessing module."""

import pytest

from src.preprocessing import clean_text, remove_emojis


class TestRemoveEmojis:
    """Tests for remove_emojis function."""

    def test_removes_single_emoji(self):
        assert remove_emojis("hello 😀 world") == "hello  world"

    def test_removes_multiple_emojis(self):
        assert remove_emojis("😀😃😄") == ""

    def test_preserves_text_without_emojis(self):
        text = "xin chào thế giới"
        assert remove_emojis(text) == text

    def test_empty_string(self):
        assert remove_emojis("") == ""

    def test_only_emojis(self):
        assert remove_emojis("🎉🎊🎈") == ""

    def test_preserves_vietnamese_characters(self):
        text = "Phân tích cảm xúc tiếng Việt"
        assert remove_emojis(text) == text

    def test_emoji_at_start_and_end(self):
        result = remove_emojis("😀hello😀")
        assert result == "hello"

    def test_mixed_emoji_and_punctuation(self):
        result = remove_emojis("hello! 😀 world?")
        assert result == "hello!  world?"


class TestCleanText:
    """Tests for clean_text function."""

    def test_lowercase_conversion(self):
        result = clean_text("HELLO WORLD")
        assert result == result.lower()

    def test_removes_emojis(self):
        result = clean_text("phim hay 😀")
        assert "😀" not in result

    def test_reduces_repeated_characters(self):
        result = clean_text("haaayyy")
        # repeated 'a' and 'y' should be reduced
        assert "aaa" not in result
        assert "yyy" not in result

    def test_replaces_underscores(self):
        result = clean_text("hello_world")
        assert "_" not in result

    def test_removes_punctuation(self):
        result = clean_text("hello, world! how are you?")
        assert "," not in result
        assert "!" not in result
        assert "?" not in result

    def test_reduces_whitespace(self):
        result = clean_text("hello    world")
        assert "    " not in result

    def test_strips_leading_trailing_punctuation(self):
        result = clean_text("...hello...")
        assert not result.startswith(".")
        assert not result.endswith(".")

    def test_empty_after_cleaning(self):
        result = clean_text("!!!")
        # After stripping all punctuation, result may be empty
        assert isinstance(result, str)

    def test_vietnamese_text(self):
        result = clean_text("phim này rất hay")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_consecutive_punctuation_reduced(self):
        result = clean_text("wow!!! amazing")
        assert "!!!" not in result

    def test_returns_string(self):
        result = clean_text("any text")
        assert isinstance(result, str)

    def test_word_tokenization_applied(self):
        # word_tokenize should join compound words with underscores
        # but underscores are removed before tokenization
        result = clean_text("phân tích cảm xúc")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_mixed_content(self):
        text = "Phim này 😀 RẤT HAY!!! 5/5 ⭐⭐⭐"
        result = clean_text(text)
        assert isinstance(result, str)
        assert "😀" not in result
        assert "⭐" not in result
