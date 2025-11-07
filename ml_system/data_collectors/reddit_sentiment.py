"""
Reddit Sentiment Data Collector for ML System

This module provides a FREE Reddit sentiment analysis collector that:
- Uses VADER sentiment analysis (offline, no API costs)
- Detects symbol mentions with various formats and variations
- Supports Indonesian stocks (BBCA, BBRI, TLKM)
- Handles symbol patterns like $BBCA, BBCA.JK, etc.
- Provides batch sentiment calculation for multiple symbols
- Integrates with PRAW for potential Reddit data collection
"""

import re
import praw
from typing import Dict, List, Set, Optional, Tuple
from collections import defaultdict
import logging

# Import VADER for sentiment analysis
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except ImportError:
    raise ImportError(
        "vaderSentiment is required. Install it with: pip install vaderSentiment"
    )

logger = logging.getLogger(__name__)


class RedditSentimentCollector:
    """
    FREE Reddit sentiment collector using VADER sentiment analysis.

    This class provides sentiment analysis for Reddit posts/comments without
    requiring expensive API calls. It uses offline VADER analysis and can
    detect various symbol formats for Indonesian stocks.

    Features:
    - VADER sentiment analysis (offline, free)
    - Symbol mention detection with variations
    - Support for Indonesian stocks (BBCA, BBRI, TLKM)
    - Batch sentiment calculation
    - PRAW integration points
    """

    # Indonesian stock symbols and their variations
    INDONESIAN_SYMBOLS = {
        'BBCA': [
            'BBCA', 'bbca', 'Bank BCA', 'bank bca', 'Bank Central Asia',
            'PT Bank Central Asia Tbk', '$BBCA', 'BBCA.JK', '$BBCA.JK'
        ],
        'BBRI': [
            'BBRI', 'bbri', 'Bank BRI', 'bank bri', 'Bank Rakyat Indonesia',
            'PT Bank Rakyat Indonesia Tbk', '$BBRI', 'BBRI.JK', '$BBRI.JK'
        ],
        'TLKM': [
            'TLKM', 'tlkm', 'Telkom', 'telkom', 'Telkom Indonesia',
            'PT Telkom Indonesia Tbk', '$TLKM', 'TLKM.JK', '$TLKM.JK'
        ]
    }

    def __init__(self,
                 client_id: Optional[str] = None,
                 client_secret: Optional[str] = None,
                 user_agent: Optional[str] = None):
        """
        Initialize Reddit sentiment collector.

        Args:
            client_id: Reddit API client ID (optional for sentiment-only usage)
            client_secret: Reddit API client secret (optional for sentiment-only usage)
            user_agent: Reddit API user agent (optional for sentiment-only usage)
        """
        self.client_id = client_id
        self.client_secret = client_secret
        self.user_agent = user_agent

        # Initialize VADER sentiment analyzer
        self.sentiment_analyzer = SentimentIntensityAnalyzer()

        # Initialize Reddit client if credentials provided
        self.reddit = None
        if client_id and client_secret and user_agent:
            try:
                self.reddit = praw.Reddit(
                    client_id=client_id,
                    client_secret=client_secret,
                    user_agent=user_agent
                )
                logger.info("Reddit client initialized successfully")
            except Exception as e:
                logger.warning(f"Failed to initialize Reddit client: {e}")
                logger.info("Sentiment analysis will still work for text data")

        # Pre-compile regex patterns for better performance
        self._compile_symbol_patterns()

        logger.info("RedditSentimentCollector initialized")

    def _compile_symbol_patterns(self) -> None:
        """
        Pre-compile regex patterns for symbol detection.

        This creates efficient regex patterns that can detect various
        symbol formats and variations while avoiding false positives.
        """
        self.symbol_patterns = {}

        for symbol, variations in self.INDONESIAN_SYMBOLS.items():
            # Create regex patterns for each variation
            patterns = []

            for variation in variations:
                # Escape special regex characters and create word boundaries
                # Handle different cases: standalone symbol, with $, with .JK
                if variation.startswith('$'):
                    # Handle $SYMBOL format
                    pattern = r'\$' + re.escape(variation[1:]) + r'\b'
                elif '.' in variation:
                    # Handle SYMBOL.JK format
                    pattern = r'\b' + re.escape(variation) + r'\b'
                else:
                    # Handle regular symbol and company names
                    if ' ' in variation:
                        # For multi-word company names, require word boundaries
                        pattern = r'\b' + re.escape(variation) + r'\b'
                    else:
                        # For single symbols, require word boundaries
                        pattern = r'\b' + re.escape(variation) + r'\b'

                patterns.append(pattern)

            # Combine all patterns for this symbol
            combined_pattern = '|'.join(f'({p})' for p in patterns)
            self.symbol_patterns[symbol] = re.compile(combined_pattern, re.IGNORECASE)

    def _detect_symbol_mentions(self, text: str) -> Set[str]:
        """
        Detect which stock symbols are mentioned in the given text.

        Args:
            text: Text to analyze for symbol mentions

        Returns:
            Set of detected stock symbols (e.g., {'BBCA', 'BBRI'})
        """
        detected_symbols = set()

        for symbol, pattern in self.symbol_patterns.items():
            if pattern.search(text):
                detected_symbols.add(symbol)

        return detected_symbols

    def _calculate_sentiment(self, text: str) -> float:
        """
        Calculate sentiment score for given text using VADER.

        Args:
            text: Text to analyze for sentiment

        Returns:
            Sentiment score between -1.0 (negative) and 1.0 (positive)
        """
        try:
            # Get VADER sentiment scores
            sentiment_dict = self.sentiment_analyzer.polarity_scores(text)

            # Use compound score which is normalized between -1 and 1
            # Compound score is the most useful metric for overall sentiment
            return float(sentiment_dict['compound'])

        except Exception as e:
            logger.error(f"Error calculating sentiment for text: {e}")
            return 0.0  # Return neutral sentiment on error

    def calculate_batch_sentiment(self,
                                 comments: List[Dict],
                                 symbols: List[str]) -> Dict[str, Dict]:
        """
        Calculate sentiment scores for multiple symbols across multiple comments.

        Args:
            comments: List of comment dictionaries with 'text' and 'subreddit' keys
            symbols: List of stock symbols to analyze

        Returns:
            Dictionary with sentiment results for each symbol:
            {
                'SYMBOL': {
                    'avg_sentiment': float,
                    'mention_count': int,
                    'sentiment_scores': List[float],
                    'comments_found': int
                }
            }
        """
        # Initialize results structure
        results = {}
        for symbol in symbols:
            results[symbol] = {
                'avg_sentiment': 0.0,
                'mention_count': 0,
                'sentiment_scores': [],
                'comments_found': 0,
                'mention_details': []  # For debugging
            }

        # Process each comment
        for comment in comments:
            text = comment.get('text', '')
            subreddit = comment.get('subreddit', 'unknown')

            if not text:
                continue

            # Detect symbols mentioned in this comment
            detected_symbols = self._detect_symbol_mentions(text)

            # Calculate sentiment for this comment once
            sentiment_score = self._calculate_sentiment(text)

            # Update results for each detected symbol
            for symbol in detected_symbols:
                if symbol in symbols:  # Only track requested symbols
                    results[symbol]['mention_count'] += 1
                    results[symbol]['sentiment_scores'].append(sentiment_score)
                    results[symbol]['mention_details'].append({
                        'text': text[:100] + '...' if len(text) > 100 else text,
                        'sentiment': sentiment_score,
                        'subreddit': subreddit
                    })

        # Calculate average sentiment for each symbol
        for symbol in symbols:
            sentiment_scores = results[symbol]['sentiment_scores']
            if sentiment_scores:
                results[symbol]['avg_sentiment'] = sum(sentiment_scores) / len(sentiment_scores)

            results[symbol]['comments_found'] = len(sentiment_scores)

        return results

    def get_reddit_posts(self,
                        subreddit: str,
                        query: str = None,
                        limit: int = 100,
                        time_filter: str = 'week') -> List[Dict]:
        """
        Retrieve Reddit posts for sentiment analysis.

        This method requires initialized Reddit client with valid credentials.

        Args:
            subreddit: Subreddit name to search
            query: Search query (optional, gets hot posts if None)
            limit: Maximum number of posts to retrieve
            time_filter: Time filter for search (hour, day, week, month, year, all)

        Returns:
            List of post dictionaries with text and metadata
        """
        if not self.reddit:
            logger.error("Reddit client not initialized. Cannot fetch posts.")
            return []

        posts = []

        try:
            subreddit_obj = self.reddit.subreddit(subreddit)

            if query:
                # Search for posts with query
                search_results = subreddit_obj.search(
                    query,
                    limit=limit,
                    time_filter=time_filter
                )
                submissions = list(search_results)
            else:
                # Get hot posts from subreddit
                submissions = list(subreddit_obj.hot(limit=limit))

            for submission in submissions:
                # Combine title and text for analysis
                text = f"{submission.title}\n\n{submission.selftext or ''}"

                post_data = {
                    'text': text,
                    'title': submission.title,
                    'selftext': submission.selftext,
                    'subreddit': str(submission.subreddit),
                    'author': str(submission.author) if submission.author else '[deleted]',
                    'score': submission.score,
                    'num_comments': submission.num_comments,
                    'created_utc': submission.created_utc,
                    'url': submission.url,
                    'id': submission.id
                }

                posts.append(post_data)

        except Exception as e:
            logger.error(f"Error fetching Reddit posts: {e}")

        return posts

    def get_reddit_comments(self,
                          submission_id: str,
                          limit: int = 100) -> List[Dict]:
        """
        Retrieve comments from a specific Reddit post.

        Args:
            submission_id: Reddit submission ID
            limit: Maximum number of comments to retrieve

        Returns:
            List of comment dictionaries
        """
        if not self.reddit:
            logger.error("Reddit client not initialized. Cannot fetch comments.")
            return []

        comments = []

        try:
            submission = self.reddit.submission(submission_id)
            submission.comments.replace_more(limit=0)  # Remove "MoreComments" objects

            for comment in submission.comments.list()[:limit]:
                comment_data = {
                    'text': comment.body,
                    'subreddit': str(comment.subreddit),
                    'author': str(comment.author) if comment.author else '[deleted]',
                    'score': comment.score,
                    'created_utc': comment.created_utc,
                    'id': comment.id,
                    'parent_id': comment.parent_id
                }

                comments.append(comment_data)

        except Exception as e:
            logger.error(f"Error fetching Reddit comments: {e}")

        return comments

    def analyze_subreddit_sentiment(self,
                                  subreddit: str,
                                  symbols: List[str],
                                  query: str = None,
                                  limit: int = 100) -> Dict[str, Dict]:
        """
        Analyze sentiment for specific symbols in a subreddit.

        Args:
            subreddit: Subreddit name to analyze
            symbols: List of stock symbols to track
            query: Optional search query
            limit: Maximum number of posts to analyze

        Returns:
            Sentiment analysis results for each symbol
        """
        # Get posts from subreddit
        posts = self.get_reddit_posts(
            subreddit=subreddit,
            query=query,
            limit=limit
        )

        if not posts:
            logger.warning(f"No posts found in r/{subreddit}")
            return {}

        # Convert posts to comment format for batch analysis
        post_comments = [
            {
                'text': post['text'],
                'subreddit': post['subreddit']
            }
            for post in posts
        ]

        # Calculate batch sentiment
        results = self.calculate_batch_sentiment(post_comments, symbols)

        # Add metadata about the analysis
        for symbol in symbols:
            results[symbol]['analysis_metadata'] = {
                'subreddit': subreddit,
                'query': query,
                'posts_analyzed': len(posts),
                'analysis_time': None  # Could add timestamp here
            }

        return results

    def get_supported_symbols(self) -> Dict[str, List[str]]:
        """
        Get list of supported stock symbols and their variations.

        Returns:
            Dictionary mapping symbols to their variation patterns
        """
        return self.INDONESIAN_SYMBOLS.copy()

    def test_sentiment_analysis(self, sample_text: str) -> Dict:
        """
        Test sentiment analysis on sample text.

        Args:
            sample_text: Text to analyze

        Returns:
            Dictionary with sentiment analysis results
        """
        sentiment_score = self._calculate_sentiment(sample_text)
        detected_symbols = self._detect_symbol_mentions(sample_text)

        # Get detailed VADER scores
        vader_scores = self.sentiment_analyzer.polarity_scores(sample_text)

        return {
            'text': sample_text,
            'sentiment_score': sentiment_score,
            'detected_symbols': list(detected_symbols),
            'vader_scores': vader_scores,
            'interpretation': self._interpret_sentiment(sentiment_score)
        }

    def _interpret_sentiment(self, score: float) -> str:
        """
        Interpret sentiment score into human-readable description.

        Args:
            score: Sentiment score between -1 and 1

        Returns:
            Human-readable sentiment description
        """
        if score >= 0.05:
            return "Positive"
        elif score <= -0.05:
            return "Negative"
        else:
            return "Neutral"