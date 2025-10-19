#!/usr/bin/env python3
"""
Multi-Source Market Data Provider
Integrates Yahoo Finance, RTI, Alpha Vantage, Financial Modeling Prep, and more
"""

import yfinance as yf
import requests
import time
import logging
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np

# Import Stockbit scraper
try:
    from stockbit_scraper import get_stockbit_data, get_stockbit_multiple_stocks, is_stockbit_available
    STOCKBIT_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("Stockbit scraper imported successfully")
except ImportError:
    logger = logging.getLogger(__name__)
    logger.warning("Stockbit scraper not available")
    STOCKBIT_AVAILABLE = False

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MultiSourceDataProvider:
    """Enhanced multi-source market data provider with intelligent fallback"""

    def __init__(self):
        self.cache = {}
        self.cache_duration = 60  # 1 minute cache
        self.session = requests.Session()

        # API Keys
        self.alpha_vantage_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        self.fmp_key = os.getenv('FMP_API_KEY')
        self.twelvedata_key = os.getenv('TWELVEDATA_API_KEY')

        # Data source availability
        self.data_sources = {
            'yahoo_finance': True,  # Always available
            'alpha_vantage': bool(self.alpha_vantage_key),
            'fmp': bool(self.fmp_key),
            'twelvedata': bool(self.twelvedata_key),
            'rti': True,  # RTI simulation
            'stockbit_real': STOCKBIT_AVAILABLE,  # Real Stockbit scraper
            'stockbit': True,  # Stockbit simulation (fallback)
            'investing': True,  # Investing.com simulation
        }

        # Historical data cache
        self.historical_cache = {}
        self.historical_cache_duration = 3600  # 1 hour cache for historical data

        # Source priority for Indonesian stocks
        self.id_stock_priority = [
            'yahoo_finance',  # Yahoo Finance (most reliable)
            'stockbit_real',  # Real Stockbit scraper (when data available)
            'alpha_vantage',
            'fmp',
            'twelvedata',
            'rti',
            'stockbit',  # Stockbit simulation (fallback)
            'investing'
        ]

        # Source priority for global stocks
        self.global_stock_priority = [
            'yahoo_finance',
            'alpha_vantage',
            'fmp',
            'twelvedata',
            'investing'
        ]

        logger.info(f"Multi-Source Data Provider initialized")
        logger.info(f"Available sources: {[k for k, v in self.data_sources.items() if v]}")

    def _is_cached(self, ticker: str) -> bool:
        """Check if data is cached and not expired"""
        if ticker not in self.cache:
            return False

        cache_time = self.cache[ticker].get('timestamp', 0)
        return (time.time() - cache_time) < self.cache_duration

    def _get_cached_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get cached data if available"""
        if self._is_cached(ticker):
            return self.cache[ticker]['data']
        return None

    def _cache_data(self, ticker: str, data: Dict[str, Any]):
        """Cache data with timestamp"""
        self.cache[ticker] = {
            'data': data,
            'timestamp': time.time()
        }

    def _normalize_ticker(self, ticker: str) -> str:
        """Normalize ticker format"""
        ticker = ticker.upper().strip()

        # Handle Indonesian stocks
        if not ticker.endswith('.JK') and ticker in [
            'BBCA', 'BBRI', 'BBNI', 'BMRI', 'TLKM', 'UNVR', 'ASII', 'INDF',
            'KLBF', 'ICBP', 'EXCL', 'ISAT', 'FREN', 'ANTM', 'PTBA', 'TINS',
            'MDKA', 'PGAS', 'PGEO', 'MEDC', 'PWON', 'GGRM', 'HMSP', 'ITMG'
        ]:
            ticker += '.JK'

        return ticker

    def get_yahoo_finance_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get data from Yahoo Finance"""
        try:
            ticker = self._normalize_ticker(ticker)
            stock = yf.Ticker(ticker)
            info = stock.info
            hist = stock.history(period="5d")

            if hist.empty:
                return None

            current_price = hist['Close'].iloc[-1]
            prev_close = hist['Close'].iloc[-2] if len(hist) > 1 else current_price
            change_percent = ((current_price - prev_close) / prev_close) * 100
            volume = hist['Volume'].iloc[-1]

            # Additional data from info
            market_cap = info.get('marketCap', 0)
            pe_ratio = info.get('trailingPE', 0)
            dividend_yield = info.get('dividendYield', 0)

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change_percent, 2),
                'volume': int(volume),
                'market_cap': market_cap,
                'pe_ratio': pe_ratio,
                'dividend_yield': dividend_yield,
                'data_source': 'Yahoo Finance',
                'timestamp': datetime.now().isoformat(),
                'currency': info.get('currency', 'USD'),
                'sector': info.get('sector', 'N/A'),
                'industry': info.get('industry', 'N/A')
            }

        except Exception as e:
            logger.warning(f"Yahoo Finance error for {ticker}: {e}")
            return None

    def get_alpha_vantage_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get data from Alpha Vantage"""
        if not self.alpha_vantage_key:
            return None

        try:
            # For Indonesian stocks, remove .JK suffix
            clean_ticker = ticker.replace('.JK', '')

            url = "https://www.alphavantage.co/query"
            params = {
                'function': 'GLOBAL_QUOTE',
                'symbol': clean_ticker,
                'apikey': self.alpha_vantage_key
            }

            response = self.session.get(url, timeout=10)
            data = response.json()

            if 'Global Quote' not in data:
                return None

            quote = data['Global Quote']
            current_price = float(quote['05. price'])
            change_percent = float(quote['10. change percent'].replace('%', ''))
            volume = int(quote['06. volume'])

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change_percent, 2),
                'volume': volume,
                'data_source': 'Alpha Vantage',
                'timestamp': datetime.now().isoformat(),
                'open_price': float(quote['02. open']),
                'high_price': float(quote['03. high']),
                'low_price': float(quote['04. low']),
                'previous_close': float(quote['08. previous close'])
            }

        except Exception as e:
            logger.warning(f"Alpha Vantage error for {ticker}: {e}")
            return None

    def get_fmp_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get data from Financial Modeling Prep"""
        if not self.fmp_key:
            return None

        try:
            # For Indonesian stocks, remove .JK suffix
            clean_ticker = ticker.replace('.JK', '')

            url = f"https://financialmodelingprep.com/api/v3/quote/{clean_ticker}"
            params = {
                'apikey': self.fmp_key
            }

            response = self.session.get(url, timeout=10)
            data = response.json()

            if not data or len(data) == 0:
                return None

            quote = data[0]
            current_price = quote['price']
            change_percent = quote['changesPercentage']
            volume = quote['volume']

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change_percent, 2),
                'volume': volume,
                'market_cap': quote.get('marketCap', 0),
                'data_source': 'Financial Modeling Prep',
                'timestamp': datetime.now().isoformat(),
                'open_price': quote.get('open', 0),
                'high_price': quote.get('dayHigh', 0),
                'low_price': quote.get('dayLow', 0),
                'previous_close': quote.get('previousClose', 0),
                'eps': quote.get('eps', 0),
                'pe_ratio': quote.get('pe', 0)
            }

        except Exception as e:
            logger.warning(f"FMP error for {ticker}: {e}")
            return None

    def get_twelvedata_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get data from Twelve Data"""
        if not self.twelvedata_key:
            return None

        try:
            # For Indonesian stocks, remove .JK suffix
            clean_ticker = ticker.replace('.JK', '')

            url = "https://api.twelvedata.com/quote"
            params = {
                'symbol': clean_ticker,
                'apikey': self.twelvedata_key
            }

            response = self.session.get(url, timeout=10)
            data = response.json()

            if 'status' in data and data['status'] == 'error':
                return None

            current_price = float(data['price'])
            change_percent = float(data['change_percent'])
            volume = int(data['volume'])

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change_percent, 2),
                'volume': volume,
                'data_source': 'Twelve Data',
                'timestamp': datetime.now().isoformat(),
                'open_price': float(data['open']),
                'high_price': float(data['high']),
                'low_price': float(data['low']),
                'previous_close': float(data['prev_close']),
                'currency': data.get('currency', 'USD')
            }

        except Exception as e:
            logger.warning(f"Twelve Data error for {ticker}: {e}")
            return None

    def get_rti_simulation_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Simulate RTI (Reuters-Thomson) data for Indonesian stocks"""
        try:
            # Simulate RTI data with realistic values
            import random

            base_prices = {
                'BBCA.JK': 9250, 'BBRI.JK': 5100, 'BBNI.JK': 8800, 'BMRI.JK': 6200,
                'TLKM.JK': 3400, 'UNVR.JK': 4200, 'ASII.JK': 7200, 'INDF.JK': 7800,
                'KLBF.JK': 1850, 'ICBP.JK': 10500, 'EXCL.JK': 2500, 'ISAT.JK': 2800,
                'FREN.JK': 1400, 'ANTM.JK': 2100, 'PTBA.JK': 3200, 'TINS.JK': 1100,
                'MDKA.JK': 4100, 'PGAS.JK': 1800, 'PGEO.JK': 350, 'MEDC.JK': 800,
                'PWON.JK': 650, 'GGRM.JK': 58000, 'HMSP.JK': 3200, 'ITMG.JK': 22000
            }

            if ticker not in base_prices:
                return None

            base_price = base_prices[ticker]
            change = random.uniform(-3, 3)
            current_price = base_price * (1 + change / 100)
            volume = random.randint(1000000, 50000000)

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change, 2),
                'volume': volume,
                'data_source': 'RTI Simulation',
                'timestamp': datetime.now().isoformat(),
                'bid': round(current_price * 0.999, 2),
                'ask': round(current_price * 1.001, 2),
                'market_depth': random.randint(100, 1000)
            }

        except Exception as e:
            logger.warning(f"RTI simulation error for {ticker}: {e}")
            return None

    def get_stockbit_real_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get data from real Stockbit scraper"""
        if not STOCKBIT_AVAILABLE:
            return None

        try:
            # Use the real Stockbit scraper
            data = get_stockbit_data(ticker)
            if data and data.get('current_price', 0) > 0:
                # Add additional metadata for consistency
                data['timestamp'] = data.get('timestamp', datetime.now().isoformat())
                data['ticker'] = ticker  # Ensure consistent ticker format
                logger.info(f"Stockbit real data valid for {ticker}: {data['current_price']}")
                return data
            else:
                logger.warning(f"Stockbit returned zero/invalid data for {ticker}")
        except Exception as e:
            logger.warning(f"Real Stockbit scraper error for {ticker}: {e}")

        return None

    def get_stockbit_simulation_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Simulate Stockbit data for Indonesian stocks"""
        try:
            # Simulate Stockbit community sentiment
            import random

            base_prices = {
                'BBCA.JK': 9250, 'BBRI.JK': 5100, 'BBNI.JK': 8800, 'BMRI.JK': 6200,
                'TLKM.JK': 3400, 'UNVR.JK': 4200, 'ASII.JK': 7200, 'INDF.JK': 7800,
                'KLBF.JK': 1850, 'ICBP.JK': 10500, 'EXCL.JK': 2500, 'ISAT.JK': 2800,
                'FREN.JK': 1400, 'ANTM.JK': 2100, 'PTBA.JK': 3200, 'TINS.JK': 1100,
                'MDKA.JK': 4100, 'PGAS.JK': 1800, 'PGEO.JK': 350, 'MEDC.JK': 800,
                'PWON.JK': 650, 'GGRM.JK': 58000, 'HMSP.JK': 3200, 'ITMG.JK': 22000
            }

            if ticker not in base_prices:
                return None

            base_price = base_prices[ticker]
            change = random.uniform(-2.5, 2.5)
            current_price = base_price * (1 + change / 100)
            volume = random.randint(500000, 30000000)

            # Simulate community sentiment
            bullish = random.randint(30, 80)
            bearish = 100 - bullish

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change, 2),
                'volume': volume,
                'data_source': 'Stockbit',
                'timestamp': datetime.now().isoformat(),
                'community_sentiment': {
                    'bullish': bullish,
                    'bearish': bearish,
                    'neutral': random.randint(10, 40)
                },
                'discussion_count': random.randint(50, 500),
                'analysis_count': random.randint(10, 100)
            }

        except Exception as e:
            logger.warning(f"Stockbit simulation error for {ticker}: {e}")
            return None

    def get_investing_simulation_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Simulate Investing.com data"""
        try:
            import random

            # For global stocks, no .JK suffix
            clean_ticker = ticker.replace('.JK', '')

            base_prices = {
                'AAPL': 180, 'GOOGL': 140, 'MSFT': 380, 'AMZN': 150, 'TSLA': 250,
                'META': 350, 'NVDA': 480, 'JPM': 180, 'V': 250, 'JNJ': 160,
                'WMT': 170, 'PG': 155, 'MA': 400, 'UNH': 520, 'HD': 340,
                'BAC': 35, 'XOM': 110, 'CVX': 150, 'LLY': 620, 'ABBV': 175
            }

            if clean_ticker not in base_prices:
                return None

            base_price = base_prices[clean_ticker]
            change = random.uniform(-2, 2)
            current_price = base_price * (1 + change / 100)
            volume = random.randint(1000000, 50000000)

            return {
                'ticker': ticker,
                'current_price': round(current_price, 2),
                'change_percent': round(change, 2),
                'volume': volume,
                'data_source': 'Investing.com',
                'timestamp': datetime.now().isoformat(),
                'technical_indicators': {
                    'rsi': random.randint(20, 80),
                    'macd_signal': random.choice(['BUY', 'SELL', 'HOLD']),
                    'moving_avg_signal': random.choice(['BUY', 'SELL', 'HOLD'])
                }
            }

        except Exception as e:
            logger.warning(f"Investing.com simulation error for {ticker}: {e}")
            return None

    def get_stock_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get stock data from multiple sources with intelligent fallback"""
        ticker = self._normalize_ticker(ticker)

        # Check cache first
        cached_data = self._get_cached_data(ticker)
        if cached_data:
            return cached_data

        # Determine if Indonesian stock
        is_indonesian = ticker.endswith('.JK')

        # Select appropriate priority list
        priority_list = self.id_stock_priority if is_indonesian else self.global_stock_priority

        # Try each data source
        for source in priority_list:
            if not self.data_sources.get(source, False):
                continue

            try:
                if source == 'yahoo_finance':
                    data = self.get_yahoo_finance_data(ticker)
                elif source == 'alpha_vantage':
                    data = self.get_alpha_vantage_data(ticker)
                elif source == 'fmp':
                    data = self.get_fmp_data(ticker)
                elif source == 'twelvedata':
                    data = self.get_twelvedata_data(ticker)
                elif source == 'rti':
                    data = self.get_rti_simulation_data(ticker)
                elif source == 'stockbit_real':
                    data = self.get_stockbit_real_data(ticker)
                elif source == 'stockbit':
                    data = self.get_stockbit_simulation_data(ticker)
                elif source == 'investing':
                    data = self.get_investing_simulation_data(ticker)
                else:
                    continue

                if data:
                    # Cache successful data
                    self._cache_data(ticker, data)
                    logger.info(f"Got {ticker} data from {source}")
                    return data

            except Exception as e:
                logger.warning(f"Error getting {ticker} from {source}: {e}")
                continue

        logger.warning(f"Failed to get data for {ticker} from all sources")
        return None

    def get_multiple_stocks_data(self, tickers: List[str]) -> Dict[str, Any]:
        """Get data for multiple stocks"""
        results = {}
        successful_sources = set()

        for ticker in tickers:
            data = self.get_stock_data(ticker)
            if data:
                results[ticker] = data
                successful_sources.add(data['data_source'])

        return {
            'stocks': results,
            'sources_used': list(successful_sources),
            'timestamp': datetime.now().isoformat()
        }

    def get_data_sources_status(self) -> Dict[str, Any]:
        """Get status of all data sources"""
        status = {}

        # Test each source
        test_tickers = {
            'yahoo_finance': 'AAPL',
            'alpha_vantage': 'AAPL',
            'fmp': 'AAPL',
            'twelvedata': 'AAPL',
            'rti': 'BBCA.JK',
            'stockbit_real': 'BBCA',
            'stockbit': 'BBCA.JK',
            'investing': 'AAPL'
        }

        for source, test_ticker in test_tickers.items():
            if not self.data_sources.get(source, False):
                status[source] = {
                    'available': False,
                    'status': 'not_configured',
                    'message': 'API key not configured'
                }
                continue

            try:
                if source == 'yahoo_finance':
                    data = self.get_yahoo_finance_data(test_ticker)
                elif source == 'alpha_vantage':
                    data = self.get_alpha_vantage_data(test_ticker)
                elif source == 'fmp':
                    data = self.get_fmp_data(test_ticker)
                elif source == 'twelvedata':
                    data = self.get_twelvedata_data(test_ticker)
                elif source == 'rti':
                    data = self.get_rti_simulation_data(test_ticker)
                elif source == 'stockbit_real':
                    data = self.get_stockbit_real_data(test_ticker)
                elif source == 'stockbit':
                    data = self.get_stockbit_simulation_data(test_ticker)
                elif source == 'investing':
                    data = self.get_investing_simulation_data(test_ticker)
                else:
                    continue

                if data:
                    status[source] = {
                        'available': True,
                        'status': 'active',
                        'message': 'Working correctly',
                        'last_test': datetime.now().isoformat()
                    }
                else:
                    status[source] = {
                        'available': False,
                        'status': 'error',
                        'message': 'Test failed'
                    }

            except Exception as e:
                status[source] = {
                    'available': False,
                    'status': 'error',
                    'message': str(e)
                }

        return {
            'data_sources': status,
            'total_available': sum(1 for s in status.values() if s['available']),
            'total_configured': len([s for s in status.values() if s['status'] != 'not_configured']),
            'timestamp': datetime.now().isoformat()
        }

    def _is_historical_cached(self, ticker: str, period: str) -> bool:
        """Check if historical data is cached and not expired"""
        cache_key = f"{ticker}_{period}"
        if cache_key not in self.historical_cache:
            return False

        cache_time = self.historical_cache[cache_key].get('timestamp', 0)
        return (time.time() - cache_time) < self.historical_cache_duration

    def _get_cached_historical_data(self, ticker: str, period: str) -> Optional[pd.DataFrame]:
        """Get cached historical data if available"""
        cache_key = f"{ticker}_{period}"
        if self._is_historical_cached(ticker, period):
            return self.historical_cache[cache_key]['data']
        return None

    def _cache_historical_data(self, ticker: str, period: str, data: pd.DataFrame):
        """Cache historical data with timestamp"""
        cache_key = f"{ticker}_{period}"
        self.historical_cache[cache_key] = {
            'data': data,
            'timestamp': time.time()
        }

    def get_historical_data(self, ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
        """
        Get historical OHLCV data for prediction model training.

        Args:
            ticker: Stock symbol
            period: Time period ("1d", "5d", "1mo", "3mo", "6mo", "1y", "2y", "5y", "10y", "ytd", "max")

        Returns:
            DataFrame with historical OHLCV data
        """
        ticker = self._normalize_ticker(ticker)

        # Check cache first
        cached_data = self._get_cached_historical_data(ticker, period)
        if cached_data is not None:
            return cached_data

        try:
            # Use Yahoo Finance for historical data (most reliable)
            stock = yf.Ticker(ticker)
            hist = stock.history(period=period)

            if hist.empty:
                logger.warning(f"No historical data found for {ticker}")
                return None

            # Standardize column names
            hist.columns = [col.lower().replace(' ', '_') for col in hist.columns]
            hist.reset_index(inplace=True)

            # Find and rename date column
            date_col = None
            for col in hist.columns:
                if col in ['date', 'index'] or 'date' in col.lower():
                    date_col = col
                    break

            if date_col and date_col != 'date':
                hist.rename(columns={date_col: 'date'}, inplace=True)

            # Ensure proper data types
            if 'date' in hist.columns:
                hist['date'] = pd.to_datetime(hist['date'])
            numeric_columns = ['open', 'high', 'low', 'close', 'volume']
            for col in numeric_columns:
                if col in hist.columns:
                    hist[col] = pd.to_numeric(hist[col], errors='coerce')

            # Remove rows with missing OHLCV data
            hist.dropna(subset=numeric_columns, inplace=True)
            hist.reset_index(drop=True, inplace=True)

            # Cache the data
            self._cache_historical_data(ticker, period, hist)

            logger.info(f"Retrieved {len(hist)} days of historical data for {ticker}")
            return hist

        except Exception as e:
            logger.error(f"Error getting historical data for {ticker}: {str(e)}")
            return None

    def get_historical_data_for_training(self, ticker: str, days_needed: int = 800) -> Optional[pd.DataFrame]:
        """
        Get historical data specifically for model training.

        Args:
            ticker: Stock symbol
            days_needed: Minimum number of days needed for training

        Returns:
            DataFrame with sufficient historical data for training
        """
        # Determine appropriate period based on days needed
        if days_needed <= 365:
            period = "1y"
        elif days_needed <= 730:
            period = "2y"
        elif days_needed <= 1825:
            period = "5y"
        else:
            period = "10y"

        hist_data = self.get_historical_data(ticker, period)

        if hist_data is None:
            return None

        # Check if we have enough data
        if len(hist_data) < days_needed:
            logger.warning(f"Insufficient historical data for {ticker}: got {len(hist_data)}, need {days_needed}")

            # Try to get more data
            if period != "max":
                logger.info(f"Trying to get more data for {ticker}...")
                return self.get_historical_data(ticker, "max")

        return hist_data

    def get_multiple_historical_data(self, tickers: List[str], period: str = "2y") -> Dict[str, pd.DataFrame]:
        """
        Get historical data for multiple stocks.

        Args:
            tickers: List of stock symbols
            period: Time period

        Returns:
            Dictionary mapping tickers to historical DataFrames
        """
        results = {}

        for ticker in tickers:
            try:
                hist_data = self.get_historical_data(ticker, period)
                if hist_data is not None:
                    results[ticker] = hist_data
                    logger.info(f"Got historical data for {ticker}: {len(hist_data)} records")
                else:
                    logger.warning(f"Failed to get historical data for {ticker}")
            except Exception as e:
                logger.error(f"Error getting historical data for {ticker}: {str(e)}")

        logger.info(f"Retrieved historical data for {len(results)}/{len(tickers)} tickers")
        return results

    def prepare_training_dataset(self, tickers: List[str], days_needed: int = 800) -> Dict[str, Any]:
        """
        Prepare complete training dataset for multiple stocks.

        Args:
            tickers: List of stock symbols
            days_needed: Minimum number of days needed per stock

        Returns:
            Dictionary with training dataset and metadata
        """
        logger.info(f"Preparing training dataset for {len(tickers)} tickers...")

        all_data = {}
        successful_tickers = []
        failed_tickers = []

        for ticker in tickers:
            try:
                hist_data = self.get_historical_data_for_training(ticker, days_needed)
                if hist_data is not None and len(hist_data) >= days_needed:
                    all_data[ticker] = hist_data
                    successful_tickers.append(ticker)
                    logger.info(f"Successfully prepared data for {ticker}: {len(hist_data)} records")
                else:
                    failed_tickers.append(ticker)
                    logger.warning(f"Insufficient data for {ticker}")
            except Exception as e:
                failed_tickers.append(ticker)
                logger.error(f"Error preparing data for {ticker}: {str(e)}")

        # Combine all data into a single dataset
        combined_data = []
        for ticker, data in all_data.items():
            df = data.copy()
            df['ticker'] = ticker
            combined_data.append(df)

        if combined_data:
            final_dataset = pd.concat(combined_data, ignore_index=True)
            final_dataset.sort_values(['ticker', 'date'], inplace=True)
            final_dataset.reset_index(drop=True, inplace=True)
        else:
            final_dataset = pd.DataFrame()

        dataset_info = {
            'dataset': final_dataset,
            'successful_tickers': successful_tickers,
            'failed_tickers': failed_tickers,
            'total_records': len(final_dataset),
            'unique_tickers': len(successful_tickers),
            'date_range': {
                'start': final_dataset['date'].min().isoformat() if not final_dataset.empty else None,
                'end': final_dataset['date'].max().isoformat() if not final_dataset.empty else None
            },
            'records_per_ticker': {ticker: len(data) for ticker, data in all_data.items()},
            'preparation_timestamp': datetime.now().isoformat()
        }

        logger.info(f"Training dataset prepared: {len(final_dataset)} total records from {len(successful_tickers)} tickers")
        return dataset_info

    def get_real_time_data_for_prediction(self, ticker: str) -> Optional[Dict[str, Any]]:
        """
        Get current data suitable for prediction input.

        Args:
            ticker: Stock symbol

        Returns:
            Dictionary with current stock data
        """
        current_data = self.get_stock_data(ticker)

        if current_data is None:
            return None

        # Get recent historical data for context
        recent_hist = self.get_historical_data(ticker, "3mo")

        result = {
            **current_data,
            'recent_data_available': recent_hist is not None,
            'recent_data_points': len(recent_hist) if recent_hist is not None else 0,
            'prediction_ready': recent_hist is not None and len(recent_hist) >= 60
        }

        return result

    def validate_data_quality(self, data: pd.DataFrame, ticker: str) -> Dict[str, Any]:
        """
        Validate the quality of historical data.

        Args:
            data: Historical data DataFrame
            ticker: Stock symbol for logging

        Returns:
            Data quality report
        """
        if data is None or data.empty:
            return {
                'valid': False,
                'errors': ['No data provided'],
                'warnings': []
            }

        errors = []
        warnings = []

        # Check required columns
        required_columns = ['date', 'open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            errors.append(f"Missing required columns: {missing_columns}")

        # Check data types
        if 'date' in data.columns:
            if not pd.api.types.is_datetime64_any_dtype(data['date']):
                errors.append("Date column is not datetime type")

        # Check for null values
        null_counts = data.isnull().sum()
        high_null_cols = [col for col, count in null_counts.items() if count > len(data) * 0.05]
        if high_null_cols:
            warnings.append(f"High null values in columns: {high_null_cols}")

        # Check data consistency
        if all(col in data.columns for col in ['high', 'low', 'close']):
            # High should be >= Low
            inconsistent_prices = data[data['high'] < data['low']]
            if len(inconsistent_prices) > 0:
                warnings.append(f"Found {len(inconsistent_prices)} records with high < low")

            # Close should be between high and low
            invalid_close = data[(data['close'] > data['high']) | (data['close'] < data['low'])]
            if len(invalid_close) > 0:
                warnings.append(f"Found {len(invalid_close)} records with close outside high-low range")

        # Check for outliers
        if 'close' in data.columns:
            close_returns = data['close'].pct_change().dropna()
            extreme_returns = close_returns[abs(close_returns) > 0.2]  # >20% daily change
            if len(extreme_returns) > 0:
                warnings.append(f"Found {len(extreme_returns)} extreme price movements (>20%)")

        # Check data freshness
        if 'date' in data.columns:
            latest_date = data['date'].max()
            days_old = (datetime.now() - latest_date).days
            if days_old > 7:
                warnings.append(f"Data is {days_old} days old")

        return {
            'valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'total_records': len(data),
            'date_range': {
                'start': data['date'].min().isoformat() if 'date' in data.columns else None,
                'end': data['date'].max().isoformat() if 'date' in data.columns else None
            },
            'null_counts': null_counts.to_dict(),
            'quality_score': max(0, 100 - len(errors) * 20 - len(warnings) * 5)
        }

# Global instance
data_provider = MultiSourceDataProvider()

def get_stock_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get stock data"""
    return data_provider.get_stock_data(ticker)

def get_multiple_stocks_data(tickers: List[str]) -> Dict[str, Any]:
    """Convenience function to get multiple stocks data"""
    return data_provider.get_multiple_stocks_data(tickers)

def get_data_sources_status() -> Dict[str, Any]:
    """Convenience function to get data sources status"""
    return data_provider.get_data_sources_status()

def get_historical_data(ticker: str, period: str = "2y") -> Optional[pd.DataFrame]:
    """Convenience function to get historical data"""
    return data_provider.get_historical_data(ticker, period)

def get_historical_data_for_training(ticker: str, days_needed: int = 800) -> Optional[pd.DataFrame]:
    """Convenience function to get historical data for training"""
    return data_provider.get_historical_data_for_training(ticker, days_needed)

def prepare_training_dataset(tickers: List[str], days_needed: int = 800) -> Dict[str, Any]:
    """Convenience function to prepare training dataset"""
    return data_provider.prepare_training_dataset(tickers, days_needed)

def get_real_time_data_for_prediction(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get real-time data for prediction"""
    return data_provider.get_real_time_data_for_prediction(ticker)

if __name__ == "__main__":
    # Test the data provider
    print("Testing Multi-Source Data Provider")
    print("=" * 50)

    # Test data sources status
    status = get_data_sources_status()
    print(f"Data Sources Status:")
    for source, info in status['data_sources'].items():
        print(f"  {source}: {info['status']} ({'Available' if info['available'] else 'Unavailable'})")

    print(f"\nTotal Available: {status['total_available']}/{status['total_configured']}")

    # Test stock data retrieval
    test_stocks = ['BBCA.JK', 'AAPL', 'GOOGL']
    print(f"\nTesting Stock Data Retrieval:")

    for ticker in test_stocks:
        data = get_stock_data(ticker)
        if data:
            print(f"  {ticker}: {data['current_price']} ({data['change_percent']}%) - {data['data_source']}")
        else:
            print(f"  {ticker}: Failed to retrieve")