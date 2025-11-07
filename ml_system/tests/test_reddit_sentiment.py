#!/usr/bin/env python3
"""
Test suite for Reddit sentiment collector.

This module tests the RedditSentimentCollector class which provides FREE
Reddit sentiment analysis using VADER sentiment analysis (offline) and
supports Indonesian stocks with various symbol formats.
"""

import unittest
from unittest.mock import Mock, patch, MagicMock
import sys
import os

# Add the parent directory to the path to import the module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from ml_system.data_collectors.reddit_sentiment import RedditSentimentCollector


class TestRedditSentimentCollector(unittest.TestCase):
    """Test cases for RedditSentimentCollector class."""

    def setUp(self):
        """Set up test fixtures."""
        # Mock praw to avoid actual Reddit API calls during tests
        with patch('praw.Reddit'):
            self.collector = RedditSentimentCollector(
                client_id='test_client_id',
                client_secret='test_client_secret',
                user_agent='test_agent'
            )

    def test_sentiment_scoring_range(self):
        """Test that sentiment scores are within -1 to 1 range."""
        # Test positive sentiment
        positive_text = "BBCA is amazing! Great performance and strong growth. Love this stock!"
        score = self.collector._calculate_sentiment(positive_text)
        self.assertGreater(score, 0)
        self.assertLessEqual(score, 1.0)

        # Test negative sentiment
        negative_text = "BBCA is terrible! Poor performance and huge losses. Hate this stock!"
        score = self.collector._calculate_sentiment(negative_text)
        self.assertLess(score, 0)
        self.assertGreaterEqual(score, -1.0)

        # Test neutral sentiment
        neutral_text = "BBCA stock price closed at 8500 today."
        score = self.collector._calculate_sentiment(neutral_text)
        self.assertGreaterEqual(score, -0.1)
        self.assertLessEqual(score, 0.1)

    def test_symbol_mention_detection_bbc_variations(self):
        """Test detection of BBCA symbol variations."""
        test_cases = [
            ("BBCA is a great bank", True),
            ("bbca stock analysis", True),
            ("Bank BCA performance", True),
            ("Bank Central Asia", True),
            ("$BBCA looks good", True),
            ("BBCA.JK trading", True),
            ("BBRI is different", False),  # Different symbol
            ("Some random text", False)
        ]

        for text, expected in test_cases:
            with self.subTest(text=text):
                detected_symbols = self.collector._detect_symbol_mentions(text)
                self.assertEqual('BBCA' in detected_symbols, expected)

    def test_symbol_mention_detection_bbri_variations(self):
        """Test detection of BBRI symbol variations."""
        test_cases = [
            ("BBRI bank analysis", True),
            ("bbri stock", True),
            ("Bank BRI performance", True),
            ("Bank Rakyat Indonesia", True),
            ("$BBRI strong buy", True),
            ("BBRI.JK volume", True),
            ("BBCA is different", False),  # Different symbol
            ("Random text", False)
        ]

        for text, expected in test_cases:
            with self.subTest(text=text):
                detected_symbols = self.collector._detect_symbol_mentions(text)
                self.assertEqual('BBRI' in detected_symbols, expected)

    def test_symbol_mention_detection_tlkm_variations(self):
        """Test detection of TLKM symbol variations."""
        test_cases = [
            ("TLKM telecom stock", True),
            ("tlkm analysis", True),
            ("Telkom Indonesia", True),
            ("PT Telkom", True),
            ("$TLKM uptrend", True),
            ("TLKM.JK shares", True),
            ("BBCA different", False),  # Different symbol
            ("No stock mention", False)
        ]

        for text, expected in test_cases:
            with self.subTest(text=text):
                detected_symbols = self.collector._detect_symbol_mentions(text)
                self.assertEqual('TLKM' in detected_symbols, expected)

    def test_multiple_symbol_detection(self):
        """Test detection of multiple symbols in one text."""
        text = "BBCA and BBRI are both strong. TLKM also looks good."
        detected_symbols = self.collector._detect_symbol_mentions(text)

        self.assertIn('BBCA', detected_symbols)
        self.assertIn('BBRI', detected_symbols)
        self.assertIn('TLKM', detected_symbols)

    def test_case_insensitive_detection(self):
        """Test that symbol detection is case insensitive."""
        variations = [
            "BBCA", "bbca", "BbCa", "BBCA.JK", "bbca.jk",
            "$BBCA", "$bbca"
        ]

        for variation in variations:
            with self.subTest(variation=variation):
                detected_symbols = self.collector._detect_symbol_mentions(variation)
                self.assertIn('BBCA', detected_symbols)

    def test_batch_sentiment_calculation(self):
        """Test batch sentiment calculation for multiple symbols."""
        sample_comments = [
            {"text": "BBCA is amazing!", "subreddit": "stocks"},
            {"text": "BBRI performing poorly", "subreddit": "investing"},
            {"text": "TLKM is neutral", "subreddit": "stocks"},
            {"text": "No stock mentioned here", "subreddit": "general"}
        ]

        symbols = ["BBCA", "BBRI", "TLKM"]
        results = self.collector.calculate_batch_sentiment(sample_comments, symbols)

        # Check that all symbols have results
        self.assertIn("BBCA", results)
        self.assertIn("BBRI", results)
        self.assertIn("TLKM", results)

        # Check sentiment scores are in valid range
        for symbol in symbols:
            self.assertIn("avg_sentiment", results[symbol])
            self.assertIn("mention_count", results[symbol])
            self.assertIn("sentiment_scores", results[symbol])

            # Verify sentiment score range
            score = results[symbol]["avg_sentiment"]
            self.assertGreaterEqual(score, -1.0)
            self.assertLessEqual(score, 1.0)

            # Verify mention count
            if symbol in ["BBCA", "BBRI", "TLKM"]:
                self.assertGreater(results[symbol]["mention_count"], 0)

    def test_edge_case_no_mentions(self):
        """Test handling of comments with no symbol mentions."""
        sample_comments = [
            {"text": "Just talking about weather today", "subreddit": "general"},
            {"text": "Random conversation here", "subreddit": "chat"}
        ]

        symbols = ["BBCA", "BBRI"]
        results = self.collector.calculate_batch_sentiment(sample_comments, symbols)

        # Should still return results but with zero mentions
        for symbol in symbols:
            self.assertEqual(results[symbol]["mention_count"], 0)
            self.assertEqual(results[symbol]["avg_sentiment"], 0.0)
            self.assertEqual(len(results[symbol]["sentiment_scores"]), 0)

    def test_edge_case_ambiguous_mentions(self):
        """Test handling of potentially ambiguous symbol mentions."""
        # Test cases where symbol might be part of other words
        ambiguous_texts = [
            "The abcabc format is common",  # Contains "bc" but not BBCA
            "USING ALL CAPS FOR EMPHASIS",  # Contains "CA" but not BBCA
            "This is abc a test",  # Contains "bc" but not BBCA
        ]

        for text in ambiguous_texts:
            with self.subTest(text=text):
                detected_symbols = self.collector._detect_symbol_mentions(text)
                self.assertNotIn('BBCA', detected_symbols)

    def test_indonesian_language_references(self):
        """Test handling of Indonesian language references to stocks."""
        indonesian_comments = [
            "Bank BCA bagus sekali untuk investasi",  # "Bank BCA is very good for investment"
            "Saham BBCA naik hari ini",  # "BBCA stock is up today"
            "BBRI bank BUMN terbaik",  # "BBRI best state-owned bank"
            "Telkom (TLKM) stabil",  # "Telkom (TLKM) stable"
        ]

        for comment in indonesian_comments:
            with self.subTest(comment=comment):
                detected_symbols = self.collector._detect_symbol_mentions(comment)
                # Should detect symbols even with Indonesian context
                self.assertTrue(len(detected_symbols) > 0)

    def test_sentiment_with_indonesian_text(self):
        """Test sentiment analysis with Indonesian text."""
        # Note: VADER works primarily with English but should provide some scores
        indonesian_texts = [
            ("BBCA bagus sekali!", "Positive Indonesian text"),
            ("BBCA jelek sekali", "Negative Indonesian text"),
            ("BBCA stabil", "Neutral Indonesian text")
        ]

        for text, description in indonesian_texts:
            with self.subTest(text=description):
                score = self.collector._calculate_sentiment(text)
                self.assertGreaterEqual(score, -1.0)
                self.assertLessEqual(score, 1.0)

    @patch('praw.Reddit')
    def test_praw_integration_setup(self, mock_reddit):
        """Test PRAW integration setup and authentication."""
        # Test that collector initializes praw correctly
        collector = RedditSentimentCollector(
            client_id='test_id',
            client_secret='test_secret',
            user_agent='test_agent'
        )

        # Verify praw.Reddit was called with correct parameters
        mock_reddit.assert_called_once_with(
            client_id='test_id',
            client_secret='test_secret',
            user_agent='test_agent'
        )

        # Check that praw instance is stored
        self.assertIsNotNone(collector.reddit)

    def test_symbol_variation_patterns(self):
        """Test various symbol patterns and formats."""
        test_patterns = [
            ("BBCA", "Simple uppercase"),
            ("bbca", "Simple lowercase"),
            ("$BBCA", "Dollar prefix"),
            ("BBCA.JK", "JK suffix"),
            ("$BBCA.JK", "Dollar prefix with JK suffix"),
            ("Bank BCA", "Full name"),
            ("bank bca", "Lowercase full name"),
            ("BANK BCA", "Uppercase full name"),
        ]

        for pattern, description in test_patterns:
            with self.subTest(pattern=description):
                detected = self.collector._detect_symbol_mentions(pattern)
                self.assertIn('BBCA', detected, f"Failed to detect {pattern} as BBCA")


class TestRedditSentimentCollectorIntegration(unittest.TestCase):
    """Integration tests for RedditSentimentCollector."""

    def setUp(self):
        """Set up integration test fixtures."""
        with patch('praw.Reddit'):
            self.collector = RedditSentimentCollector(
                client_id='test_client_id',
                client_secret='test_client_secret',
                user_agent='test_agent'
            )

    def test_end_to_end_sentiment_analysis(self):
        """Test end-to-end sentiment analysis workflow."""
        # Sample data mimicking real Reddit comments
        sample_data = [
            {
                "title": "BBCA Technical Analysis",
                "text": "Bank BCA shows strong fundamentals. BBCA is looking bullish! 🚀",
                "subreddit": "IndonesianStock"
            },
            {
                "title": "BBRI Quarterly Results",
                "text": "Bank BRI disappointing results. bbca better choice for banking sector.",
                "subreddit": "stocks"
            },
            {
                "title": "TLKM 5G Plans",
                "text": "Telkom Indonesia's 5G strategy looks promising. $TLKM might breakout soon.",
                "subreddit": "investing"
            }
        ]

        # Convert to expected format
        comments = [{"text": f"{item['title']}. {item['text']}", "subreddit": item["subreddit"]}
                   for item in sample_data]

        symbols = ["BBCA", "BBRI", "TLKM"]
        results = self.collector.calculate_batch_sentiment(comments, symbols)

        # Verify comprehensive results
        self.assertEqual(len(results), 3)

        # Check that BBCA was detected and scored
        self.assertGreater(results["BBCA"]["mention_count"], 0)
        self.assertGreater(results["BBCA"]["avg_sentiment"], 0)  # Should be positive

        # Check that BBRI was detected
        self.assertGreater(results["BBRI"]["mention_count"], 0)

        # Check that TLKM was detected and scored
        self.assertGreater(results["TLKM"]["mention_count"], 0)
        self.assertGreater(results["TLKM"]["avg_sentiment"], 0)  # Should be positive


if __name__ == '__main__':
    unittest.main()