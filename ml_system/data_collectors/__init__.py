"""
Data collectors for ML system.

This module contains various data collectors for gathering market data,
social media sentiment, and other information for ML analysis.
"""

from .reddit_sentiment import RedditSentimentCollector

__all__ = [
    'RedditSentimentCollector'
]