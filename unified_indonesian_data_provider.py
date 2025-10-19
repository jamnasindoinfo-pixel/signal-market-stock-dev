#!/usr/bin/env python3
"""
Unified Indonesian Stock Data Provider
Combines BEI (Bursa Efek Indonesia) and Stockbit data sources
Comprehensive Indonesian stock market data with intelligent merging
"""

import requests
import json
import time
import logging
from typing import Dict, List, Optional, Any, Tuple, Set
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from dataclasses import dataclass
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Import data sources
try:
    from enhanced_bei_scraper import get_enhanced_bei_stocks, get_bei_stock_count, is_enhanced_bei_available
    ENHANCED_BEI_AVAILABLE = True
except ImportError:
    ENHANCED_BEI_AVAILABLE = False

try:
    from stockbit_scraper import get_stockbit_data, get_stockbit_multiple_stocks, get_stockbit_watchlist, is_stockbit_available
    STOCKBIT_AVAILABLE = True
except ImportError:
    STOCKBIT_AVAILABLE = False

try:
    from bei_web_scraper import get_bei_web_stocks, is_bei_web_available
    BEI_WEB_AVAILABLE = True
except ImportError:
    BEI_WEB_AVAILABLE = False

import yfinance as yf

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class StockDataPoint:
    """Individual stock data point with source tracking"""
    ticker: str
    data: Dict[str, Any]
    source: str
    timestamp: datetime
    confidence_score: float
    data_type: str  # 'price', 'fundamental', 'technical', 'volume'

@dataclass
class MergedStockData:
    """Merged stock data from multiple sources"""
    ticker: str
    merged_data: Dict[str, Any]
    sources_used: List[str]
    confidence_scores: Dict[str, float]
    last_updated: datetime
    data_quality_score: float
    conflicts_resolved: List[str]

class UnifiedIndonesianDataProvider:
    """Unified Indonesian stock data provider with intelligent merging"""

    def __init__(self):
        self.cache = {}
        self.cache_duration = 60  # 1 minute cache
        self.merged_cache = {}
        self.merged_cache_duration = 120  # 2 minutes for merged data

        # Data source configuration
        self.data_sources = {
            'enhanced_bei': ENHANCED_BEI_AVAILABLE,
            'stockbit': STOCKBIT_AVAILABLE,
            'bei_web': BEI_WEB_AVAILABLE,
            'yahoo_finance': True  # Always available as fallback
        }

        # Source priority for different data types
        self.source_priority = {
            'stock_list': ['enhanced_bei', 'stockbit', 'bei_web'],
            'price_data': ['stockbit', 'enhanced_bei', 'yahoo_finance'],
            'volume_data': ['stockbit', 'enhanced_bei', 'yahoo_finance'],
            'fundamental_data': ['enhanced_bei', 'yahoo_finance'],
            'technical_data': ['yahoo_finance', 'stockbit']
        }

        # Initialize source scrapers
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })

        # Statistics
        self.stats = {
            'total_requests': 0,
            'cache_hits': 0,
            'source_usage': {source: 0 for source in self.data_sources},
            'conflicts_resolved': 0,
            'data_quality_issues': 0
        }

        logger.info(f"Unified Indonesian Data Provider initialized")
        logger.info(f"Available sources: {[k for k, v in self.data_sources.items() if v]}")

    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker format"""
        # Remove .JK suffix if present
        ticker = ticker.replace('.JK', '').replace('.jk', '')

        # Remove any whitespace
        ticker = ticker.strip().upper()

        # Add .JK suffix for Indonesian stocks
        if not ticker.endswith('.JK'):
            ticker = f"{ticker}.JK"

        return ticker

    def _get_stock_list_from_source(self, source: str) -> List[str]:
        """Get stock list from specific source"""
        try:
            if source == 'enhanced_bei':
                database = get_enhanced_bei_stocks()
                stocks = []
                if 'active_stocks' in database:
                    stocks = [stock['stock_code'] for stock in database['active_stocks'] if 'stock_code' in stock]
                if 'additional_stocks' in database:
                    additional = [stock['stock_code'] for stock in database['additional_stocks'] if 'stock_code' in stock]
                    stocks.extend(additional)
                return list(set(stocks))  # Remove duplicates

            elif source == 'stockbit':
                return get_stockbit_watchlist()

            elif source == 'bei_web':
                return get_bei_web_stocks()

        except Exception as e:
            logger.warning(f"Failed to get stock list from {source}: {e}")

        return []

    def get_comprehensive_stock_list(self) -> Dict[str, Any]:
        """Get comprehensive Indonesian stock list from all sources"""
        cache_key = 'comprehensive_stock_list'

        # Check cache
        if cache_key in self.merged_cache:
            cache_time = self.merged_cache[cache_key].get('timestamp', 0)
            if (time.time() - cache_time) < self.merged_cache_duration * 10:  # 10x longer for stock list
                logger.info("Using cached comprehensive stock list")
                return self.merged_cache[cache_key]['data']

        logger.info("Building comprehensive Indonesian stock list...")

        all_stocks = set()
        source_stocks = {}
        conflicts = []

        # Collect stocks from all available sources
        for source in self.source_priority['stock_list']:
            if self.data_sources.get(source, False):
                try:
                    stocks = self._get_stock_list_from_source(source)
                    normalized_stocks = [self._normalize_ticker(stock) for stock in stocks]
                    source_stocks[source] = set(normalized_stocks)
                    all_stocks.update(normalized_stocks)

                    logger.info(f"Found {len(normalized_stocks)} stocks from {source}")
                    self.stats['source_usage'][source] += 1

                except Exception as e:
                    logger.warning(f"Failed to get stocks from {source}: {e}")

        # Analyze overlaps and unique stocks
        if len(source_stocks) > 1:
            sources_list = list(source_stocks.keys())
            for i, source1 in enumerate(sources_list):
                for source2 in sources_list[i+1:]:
                    overlap = source_stocks[source1] & source_stocks[source2]
                    if overlap:
                        logger.info(f"{source1} & {source2} overlap: {len(overlap)} stocks")

        # Build comprehensive list with source attribution
        comprehensive_stocks = []
        for stock in sorted(all_stocks):
            stock_info = {
                'ticker': stock,
                'sources': [],
                'is_bei_verified': False,
                'is_stockbit_verified': False
            }

            for source, stocks in source_stocks.items():
                if stock in stocks:
                    stock_info['sources'].append(source)
                    if source == 'enhanced_bei' or source == 'bei_web':
                        stock_info['is_bei_verified'] = True
                    elif source == 'stockbit':
                        stock_info['is_stockbit_verified'] = True

            comprehensive_stocks.append(stock_info)

        result = {
            'stocks': comprehensive_stocks,
            'total_count': len(comprehensive_stocks),
            'source_counts': {source: len(stocks) for source, stocks in source_stocks.items()},
            'sources_used': list(source_stocks.keys()),
            'bei_verified_count': len([s for s in comprehensive_stocks if s['is_bei_verified']]),
            'stockbit_verified_count': len([s for s in comprehensive_stocks if s['is_stockbit_verified']]),
            'last_updated': datetime.now().isoformat(),
            'uniqueness_score': len(all_stocks) / max(sum(len(stocks) for stocks in source_stocks.values()), 1)
        }

        # Cache result
        self.merged_cache[cache_key] = {
            'data': result,
            'timestamp': time.time()
        }

        logger.info(f"Comprehensive stock list built: {len(comprehensive_stocks)} total stocks")
        logger.info(f"Uniqueness score: {result['uniqueness_score']:.2f}")

        return result

    def _get_data_from_source(self, ticker: str, source: str) -> Optional[StockDataPoint]:
        """Get data from specific source"""
        try:
            ticker_clean = ticker.replace('.JK', '')

            if source == 'enhanced_bei':
                # Enhanced BEI provides stock list, not real-time data
                # Use Yahoo Finance for price data
                return None

            elif source == 'stockbit':
                data = get_stockbit_data(ticker_clean)
                if data:
                    return StockDataPoint(
                        ticker=ticker,
                        data=data,
                        source='stockbit',
                        timestamp=datetime.now(),
                        confidence_score=0.85,  # High confidence for real-time platform data
                        data_type='price'
                    )

            elif source == 'yahoo_finance':
                yf_ticker = yf.Ticker(ticker)
                info = yf_ticker.info

                if info and 'regularMarketPrice' in info:
                    # Get historical data for volume and technical indicators
                    hist = yf_ticker.history(period='1mo')

                    price_data = {
                        'price': info.get('regularMarketPrice', 0),
                        'change': info.get('regularMarketChange', 0),
                        'change_percent': info.get('regularMarketChangePercent', 0),
                        'volume': info.get('regularMarketVolume', 0),
                        'market_cap': info.get('marketCap', 0),
                        'pe_ratio': info.get('trailingPE', 0),
                        'eps': info.get('trailingEps', 0),
                        'dividend_yield': info.get('dividendYield', 0),
                        'beta': info.get('beta', 0),
                        'sector': info.get('sector', 'Unknown'),
                        'industry': info.get('industry', 'Unknown'),
                        'high_52w': info.get('fiftyTwoWeekHigh', 0),
                        'low_52w': info.get('fiftyTwoWeekLow', 0),
                        'avg_volume': info.get('averageVolume', 0),
                        'shares_outstanding': info.get('sharesOutstanding', 0)
                    }

                    # Add technical indicators from historical data
                    if not hist.empty and len(hist) >= 14:
                        try:
                            # Calculate RSI
                            delta = hist['Close'].diff()
                            gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
                            loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
                            rs = gain / loss
                            rsi = 100 - (100 / (1 + rs))
                            price_data['rsi'] = rsi.iloc[-1] if not rsi.empty else 50

                            # Calculate moving averages
                            price_data['ma20'] = hist['Close'].rolling(window=20).mean().iloc[-1] if len(hist) >= 20 else hist['Close'].mean()
                            price_data['ma50'] = hist['Close'].rolling(window=50).mean().iloc[-1] if len(hist) >= 50 else hist['Close'].mean()

                            # Current price vs moving averages
                            current_price = hist['Close'].iloc[-1]
                            price_data['price_above_ma20'] = current_price > price_data['ma20']
                            price_data['price_above_ma50'] = current_price > price_data['ma50']

                        except Exception as e:
                            logger.warning(f"Failed to calculate technical indicators for {ticker}: {e}")

                    return StockDataPoint(
                        ticker=ticker,
                        data=price_data,
                        source='yahoo_finance',
                        timestamp=datetime.now(),
                        confidence_score=0.90,  # Very high confidence for Yahoo Finance
                        data_type='comprehensive'
                    )

        except Exception as e:
            logger.warning(f"Failed to get data from {source} for {ticker}: {e}")

        return None

    def _merge_data_points(self, data_points: List[StockDataPoint]) -> MergedStockData:
        """Intelligently merge data points from multiple sources"""
        if not data_points:
            raise ValueError("No data points to merge")

        # Sort by confidence score
        data_points.sort(key=lambda x: x.confidence_score, reverse=True)

        merged_data = {}
        sources_used = []
        confidence_scores = {}
        conflicts_resolved = []

        # Start with highest confidence data
        primary_point = data_points[0]
        merged_data.update(primary_point.data)
        sources_used.append(primary_point.source)
        confidence_scores[primary_point.source] = primary_point.confidence_score

        # Merge additional data points
        for point in data_points[1:]:
            sources_used.append(point.source)
            confidence_scores[point.source] = point.confidence_score

            for key, value in point.data.items():
                if key not in merged_data:
                    # Add new data field
                    merged_data[key] = value
                elif key in merged_data and value != merged_data[key]:
                    # Conflict detected - use higher confidence source
                    if point.confidence_score > max(confidence_scores[s] for s in sources_used[:-1]):
                        old_value = merged_data[key]
                        merged_data[key] = value
                        conflicts_resolved.append(f"{key}: {old_value} → {value}")
                        self.stats['conflicts_resolved'] += 1

        # Calculate data quality score
        quality_factors = [
            len(sources_used),  # More sources = better quality
            max(confidence_scores.values()),  # Highest confidence
            len(merged_data),  # Data completeness
            len(conflicts_resolved) == 0  # No conflicts
        ]

        data_quality_score = min(1.0, sum(quality_factors) / 4.0)

        return MergedStockData(
            ticker=primary_point.ticker,
            merged_data=merged_data,
            sources_used=sources_used,
            confidence_scores=confidence_scores,
            last_updated=datetime.now(),
            data_quality_score=data_quality_score,
            conflicts_resolved=conflicts_resolved
        )

    def get_stock_data(self, ticker: str) -> Optional[MergedStockData]:
        """Get unified stock data from multiple sources"""
        ticker = self._normalize_ticker(ticker)

        # Check cache
        cache_key = f"stock_data_{ticker}"
        if cache_key in self.merged_cache:
            cache_time = self.merged_cache[cache_key].get('timestamp', 0)
            if (time.time() - cache_time) < self.merged_cache_duration:
                logger.debug(f"Using cached data for {ticker}")
                self.stats['cache_hits'] += 1
                return self.merged_cache[cache_key]['data']

        self.stats['total_requests'] += 1

        # Collect data from all available sources
        data_points = []

        # Try sources in priority order
        for source in self.source_priority['price_data']:
            if self.data_sources.get(source, False):
                try:
                    data_point = self._get_data_from_source(ticker, source)
                    if data_point:
                        data_points.append(data_point)
                        self.stats['source_usage'][source] += 1
                        logger.debug(f"Got data from {source} for {ticker}")

                except Exception as e:
                    logger.warning(f"Failed to get data from {source} for {ticker}: {e}")

        # Try Yahoo Finance as fallback if no data
        if not data_points:
            try:
                data_point = self._get_data_from_source(ticker, 'yahoo_finance')
                if data_point:
                    data_points.append(data_point)
                    self.stats['source_usage']['yahoo_finance'] += 1
            except Exception as e:
                logger.warning(f"Yahoo Finance fallback failed for {ticker}: {e}")

        if not data_points:
            logger.warning(f"No data found for {ticker}")
            return None

        # Merge data points
        try:
            merged_data = self._merge_data_points(data_points)

            # Cache result
            self.merged_cache[cache_key] = {
                'data': merged_data,
                'timestamp': time.time()
            }

            logger.info(f"Successfully merged data for {ticker} from {len(data_points)} sources")
            if merged_data.conflicts_resolved:
                logger.info(f"Resolved {len(merged_data.conflicts_resolved)} data conflicts")

            return merged_data

        except Exception as e:
            logger.error(f"Failed to merge data for {ticker}: {e}")
            return None

    def get_multiple_stocks_data(self, tickers: List[str]) -> Dict[str, MergedStockData]:
        """Get data for multiple stocks in parallel"""
        results = {}

        # Use ThreadPoolExecutor for parallel requests
        with ThreadPoolExecutor(max_workers=10) as executor:
            # Submit all requests
            future_to_ticker = {
                executor.submit(self.get_stock_data, ticker): ticker
                for ticker in tickers
            }

            # Collect results
            for future in as_completed(future_to_ticker):
                ticker = future_to_ticker[future]
                try:
                    result = future.result()
                    if result:
                        results[ticker] = result
                except Exception as e:
                    logger.error(f"Failed to get data for {ticker}: {e}")

        logger.info(f"Retrieved data for {len(results)}/{len(tickers)} stocks")
        return results

    def get_data_provider_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics about the data provider"""
        return {
            'data_sources': {
                source: {
                    'available': available,
                    'usage_count': self.stats['source_usage'].get(source, 0)
                }
                for source, available in self.data_sources.items()
            },
            'performance': {
                'total_requests': self.stats['total_requests'],
                'cache_hits': self.stats['cache_hits'],
                'cache_hit_rate': self.stats['cache_hits'] / max(self.stats['total_requests'], 1),
                'conflicts_resolved': self.stats['conflicts_resolved'],
                'data_quality_issues': self.stats['data_quality_issues']
            },
            'cache_info': {
                'merged_cache_size': len(self.merged_cache),
                'cache_duration_minutes': self.merged_cache_duration / 60
            },
            'last_updated': datetime.now().isoformat()
        }

# Global instance and convenience functions
_provider = None

def get_unified_provider() -> UnifiedIndonesianDataProvider:
    """Get or create global unified provider instance"""
    global _provider
    if _provider is None:
        _provider = UnifiedIndonesianDataProvider()
    return _provider

def get_unified_stock_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get unified stock data"""
    provider = get_unified_provider()
    result = provider.get_stock_data(ticker)

    if result:
        return {
            'ticker': result.ticker,
            'data': result.merged_data,
            'sources_used': result.sources_used,
            'confidence_scores': result.confidence_scores,
            'data_quality_score': result.data_quality_score,
            'last_updated': result.last_updated.isoformat(),
            'conflicts_resolved': result.conflicts_resolved
        }

    return None

def get_unified_multiple_stocks(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """Convenience function to get multiple stocks data"""
    provider = get_unified_provider()
    results = provider.get_multiple_stocks_data(tickers)

    return {
        ticker: {
            'ticker': result.ticker,
            'data': result.merged_data,
            'sources_used': result.sources_used,
            'confidence_scores': result.confidence_scores,
            'data_quality_score': result.data_quality_score,
            'last_updated': result.last_updated.isoformat(),
            'conflicts_resolved': result.conflicts_resolved
        }
        for ticker, result in results.items()
    }

def get_unified_stock_list() -> Dict[str, Any]:
    """Convenience function to get comprehensive stock list"""
    provider = get_unified_provider()
    return provider.get_comprehensive_stock_list()

def is_unified_provider_available() -> bool:
    """Check if unified provider has any data sources available"""
    provider = get_unified_provider()
    return any(provider.data_sources.values())

def get_unified_provider_stats() -> Dict[str, Any]:
    """Get unified provider statistics"""
    provider = get_unified_provider()
    return provider.get_data_provider_stats()

if __name__ == "__main__":
    # Test the unified provider
    print("Unified Indonesian Data Provider Test")
    print("=" * 60)

    provider = UnifiedIndonesianDataProvider()

    # Test comprehensive stock list
    print("\n1. Testing comprehensive stock list...")
    stock_list = provider.get_comprehensive_stock_list()
    print(f"Total stocks: {stock_list['total_count']}")
    print(f"Sources used: {stock_list['sources_used']}")
    print(f"Uniqueness score: {stock_list['uniqueness_score']:.2f}")

    # Test individual stock data
    print("\n2. Testing individual stock data...")
    test_stocks = ['BBCA.JK', 'BBRI.JK', 'TLKM.JK']

    for stock in test_stocks:
        data = provider.get_stock_data(stock)
        if data:
            print(f"{stock}: {data.sources_used} sources, quality score: {data.data_quality_score:.2f}")
            print(f"  Price: {data.merged_data.get('price', 'N/A')}")
            print(f"  Volume: {data.merged_data.get('volume', 'N/A')}")
            if data.conflicts_resolved:
                print(f"  Conflicts resolved: {len(data.conflicts_resolved)}")
        else:
            print(f"{stock}: No data found")

    # Test multiple stocks
    print("\n3. Testing multiple stocks...")
    multiple_data = provider.get_multiple_stocks_data(test_stocks)
    print(f"Retrieved data for {len(multiple_data)}/{len(test_stocks)} stocks")

    # Test statistics
    print("\n4. Provider statistics...")
    stats = provider.get_data_provider_stats()
    print(f"Available sources: {sum(1 for s in stats['data_sources'].values() if s['available'])}")
    print(f"Total requests: {stats['performance']['total_requests']}")
    print(f"Cache hit rate: {stats['performance']['cache_hit_rate']:.2%}")

    print("\nUnified provider test completed!")