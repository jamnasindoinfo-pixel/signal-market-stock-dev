#!/usr/bin/env python3
"""
Advanced Data Provider for Indonesian Stock Market
Integrates @IDX, @RTI, @Stockbit, @Yahoo specialized data sources
Professional-grade financial statements and real-time market analytics
"""

import sys
import os
import time
import logging
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor, as_completed
import warnings
warnings.filterwarnings('ignore')

# Add folder paths for importing @ sources
sys.path.append(os.path.join(os.path.dirname(__file__), 'IDX'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'RTI'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'Stockbit'))
sys.path.append(os.path.join(os.path.dirname(__file__), 'Yahoo'))

# Import existing unified provider
try:
    from unified_indonesian_data_provider import get_unified_stock_data, get_unified_provider_stats
    UNIFIED_PROVIDER_AVAILABLE = True
except ImportError:
    UNIFIED_PROVIDER_AVAILABLE = False

# Import specialized @ sources
try:
    from Yahoo.Stock_Price_Fetcher import Price_Fetcher
    YAHOO_ADVANCED_AVAILABLE = True
except ImportError:
    YAHOO_ADVANCED_AVAILABLE = False

try:
    from RTI.RTI_Reader import RTI_Reader
    RTI_AVAILABLE = True
except ImportError:
    RTI_AVAILABLE = False

try:
    from Stockbit.Stockbit_Downloader import Stockbit_Downloader
    STOCKBIT_ADVANCED_AVAILABLE = True
except ImportError:
    STOCKBIT_ADVANCED_AVAILABLE = False

try:
    from IDX.InlineXBRL_Reader import Scraper as IDX_Scraper
    IDX_AVAILABLE = True
except ImportError:
    IDX_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class FinancialStatement:
    """Financial statement data structure"""
    ticker: str
    statement_type: str  # 'income_statement', 'balance_sheet', 'cash_flow'
    period: str  # 'quarterly', 'annual'
    year: int
    quarter: Optional[int]
    data: Dict[str, Any]
    source: str
    last_updated: datetime
    currency: str = 'IDR'

@dataclass
class MarketAnalytics:
    """Professional market analytics data structure"""
    ticker: str
    analytics_type: str  # 'technical', 'fundamental', 'sentiment', 'risk'
    data: Dict[str, Any]
    source: str
    last_updated: datetime
    confidence_score: float

class AdvancedDataProvider:
    """Advanced data provider integrating specialized @ sources"""

    def __init__(self):
        self.cache = {}
        self.cache_duration = {
            'price_data': 60,  # 1 minute
            'financial_statements': 3600,  # 1 hour
            'market_analytics': 300,  # 5 minutes
        }

        # Initialize specialized providers
        self.providers = {
            'idx': self._init_idx_provider(),
            'rti': self._init_rti_provider(),
            'stockbit': self._init_stockbit_provider(),
            'yahoo': self._init_yahoo_provider(),
            'unified': UNIFIED_PROVIDER_AVAILABLE
        }

        # Source priority for different data types
        self.source_priority = {
            'financial_statements': ['idx', 'rti', 'stockbit', 'yahoo'],
            'real_time_data': ['stockbit', 'yahoo', 'rti'],
            'market_analytics': ['rti', 'idx', 'stockbit'],
            'historical_data': ['yahoo', 'rti', 'idx']
        }

        # Statistics
        self.stats = {
            'requests_by_source': {source: 0 for source in self.providers},
            'cache_hits': 0,
            'total_requests': 0,
            'data_quality_scores': {},
            'last_updated': datetime.now()
        }

        logger.info("Advanced Data Provider initialized")
        logger.info(f"Available providers: {[k for k, v in self.providers.items() if v]}")

    def _init_idx_provider(self):
        """Initialize IDX financial statements provider"""
        if not IDX_AVAILABLE:
            return None

        try:
            # Create IDX scraper instance for current year/quarter
            current_year = datetime.now().year
            current_quarter = (datetime.now().month - 1) // 3 + 1

            # We'll create multiple instances as needed
            return {
                'scraper_class': IDX_Scraper,
                'current_year': current_year,
                'current_quarter': current_quarter,
                'available': True
            }
        except Exception as e:
            logger.warning(f"Failed to initialize IDX provider: {e}")
            return None

    def _init_rti_provider(self):
        """Initialize RTI professional analytics provider"""
        if not RTI_AVAILABLE:
            return None

        try:
            # RTI reader for current period
            rti = RTI_Reader(
                read_online=True,  # Try to read online for real-time data
                ending_period=datetime.now().strftime("%d-%b-%Y")
            )
            return {'reader': rti, 'available': True}
        except Exception as e:
            logger.warning(f"Failed to initialize RTI provider: {e}")
            return None

    def _init_stockbit_provider(self):
        """Initialize Stockbit platform provider"""
        if not STOCKBIT_ADVANCED_AVAILABLE:
            return None

        try:
            # Note: Stockbit downloader requires Selenium and WebDriver
            # We'll initialize it without browser for now
            stockbit = Stockbit_Downloader(download_path='./data/stockbit')
            return {'downloader': stockbit, 'available': True}
        except Exception as e:
            logger.warning(f"Failed to initialize Stockbit provider: {e}")
            return None

    def _init_yahoo_provider(self):
        """Initialize enhanced Yahoo Finance provider"""
        if not YAHOO_ADVANCED_AVAILABLE:
            return None

        try:
            yahoo = Price_Fetcher()
            return {'fetcher': yahoo, 'available': True}
        except Exception as e:
            logger.warning(f"Failed to initialize Yahoo provider: {e}")
            return None

    def get_financial_statements(self, ticker: str, statement_type: str = 'income_statement',
                                 period: str = 'quarterly', year: Optional[int] = None,
                                 quarter: Optional[int] = None) -> Optional[FinancialStatement]:
        """Get financial statements from specialized sources"""
        ticker = ticker.replace('.JK', '').upper()
        cache_key = f"financials_{ticker}_{statement_type}_{period}_{year}_{quarter}"

        # Check cache
        if self._is_cached(cache_key, 'financial_statements'):
            logger.debug(f"Using cached financial statements for {ticker}")
            self.stats['cache_hits'] += 1
            return self.cache[cache_key]['data']

        self.stats['total_requests'] += 1

        # Try providers in priority order
        for source_name in self.source_priority['financial_statements']:
            provider = self.providers.get(source_name)
            if not provider or not provider.get('available'):
                continue

            try:
                if source_name == 'idx' and self._get_idx_financial_statements:
                    statement = self._get_idx_financial_statements(ticker, statement_type, period, year, quarter)
                elif source_name == 'rti' and self._get_rti_financial_statements:
                    statement = self._get_rti_financial_statements(ticker, statement_type, period, year, quarter)
                elif source_name == 'stockbit' and self._get_stockbit_financial_statements:
                    statement = self._get_stockbit_financial_statements(ticker, statement_type, period, year, quarter)
                elif source_name == 'yahoo' and self._get_yahoo_financial_statements:
                    statement = self._get_yahoo_financial_statements(ticker, statement_type, period, year, quarter)
                else:
                    continue

                if statement:
                    self.stats['requests_by_source'][source_name] += 1
                    # Cache result
                    self.cache[cache_key] = {
                        'data': statement,
                        'timestamp': time.time()
                    }
                    logger.info(f"Got {statement_type} for {ticker} from {source_name}")
                    return statement

            except Exception as e:
                logger.warning(f"Failed to get {statement_type} for {ticker} from {source_name}: {e}")
                continue

        logger.warning(f"No financial statements found for {ticker}")
        return None

    def get_market_analytics(self, ticker: str, analytics_type: str = 'comprehensive') -> List[MarketAnalytics]:
        """Get market analytics from specialized sources"""
        ticker = ticker.replace('.JK', '').upper()
        cache_key = f"analytics_{ticker}_{analytics_type}"

        # Check cache
        if self._is_cached(cache_key, 'market_analytics'):
            logger.debug(f"Using cached market analytics for {ticker}")
            self.stats['cache_hits'] += 1
            return self.cache[cache_key]['data']

        self.stats['total_requests'] += 1
        analytics = []

        # Try providers in priority order
        for source_name in self.source_priority['market_analytics']:
            provider = self.providers.get(source_name)
            if not provider or not provider.get('available'):
                continue

            try:
                if source_name == 'rti' and self._get_rti_analytics:
                    rti_analytics = self._get_rti_analytics(ticker, analytics_type)
                    if rti_analytics:
                        analytics.extend(rti_analytics)

                elif source_name == 'idx' and self._get_idx_analytics:
                    idx_analytics = self._get_idx_analytics(ticker, analytics_type)
                    if idx_analytics:
                        analytics.extend(idx_analytics)

                elif source_name == 'stockbit' and self._get_stockbit_analytics:
                    stockbit_analytics = self._get_stockbit_analytics(ticker, analytics_type)
                    if stockbit_analytics:
                        analytics.extend(stockbit_analytics)

            except Exception as e:
                logger.warning(f"Failed to get analytics for {ticker} from {source_name}: {e}")
                continue

        if analytics:
            self.stats['requests_by_source'][source_name] += 1
            # Cache result
            self.cache[cache_key] = {
                'data': analytics,
                'timestamp': time.time()
            }
            logger.info(f"Got {len(analytics)} analytics for {ticker}")

        return analytics

    def get_real_time_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get real-time data from specialized sources with fallback to unified provider"""
        ticker = ticker.replace('.JK', '').upper()

        # First try specialized sources
        for source_name in self.source_priority['real_time_data']:
            provider = self.providers.get(source_name)
            if not provider or not provider.get('available'):
                continue

            try:
                if source_name == 'stockbit' and self._get_stockbit_realtime:
                    data = self._get_stockbit_realtime(ticker)
                elif source_name == 'yahoo' and self._get_yahoo_realtime:
                    data = self._get_yahoo_realtime(ticker)
                elif source_name == 'rti' and self._get_rti_realtime:
                    data = self._get_rti_realtime(ticker)
                else:
                    continue

                if data:
                    self.stats['requests_by_source'][source_name] += 1
                    logger.debug(f"Got real-time data for {ticker} from {source_name}")
                    return data

            except Exception as e:
                logger.warning(f"Failed to get real-time data for {ticker} from {source_name}: {e}")
                continue

        # Fallback to unified provider
        if UNIFIED_PROVIDER_AVAILABLE:
            try:
                unified_data = get_unified_stock_data(f"{ticker}.JK")
                if unified_data and unified_data.get('data'):
                    self.stats['requests_by_source']['unified'] += 1
                    logger.debug(f"Got real-time data for {ticker} from unified provider")
                    return unified_data['data']
            except Exception as e:
                logger.warning(f"Failed to get unified data for {ticker}: {e}")

        return None

    def _get_idx_financial_statements(self, ticker: str, statement_type: str, period: str,
                                    year: Optional[int], quarter: Optional[int]) -> Optional[FinancialStatement]:
        """Get financial statements from IDX"""
        try:
            provider = self.providers['idx']
            current_year = year or provider['current_year']
            current_quarter = quarter or provider['current_quarter']

            # Create IDX scraper instance
            scraper = provider['scraper_class'](current_year, current_quarter, ticker)

            # Get financial data based on statement type
            if statement_type == 'income_statement':
                data = scraper.get_income_statement() if hasattr(scraper, 'get_income_statement') else {}
            elif statement_type == 'balance_sheet':
                data = scraper.get_balance_sheet() if hasattr(scraper, 'get_balance_sheet') else {}
            elif statement_type == 'cash_flow':
                data = scraper.get_cash_flow() if hasattr(scraper, 'get_cash_flow') else {}
            else:
                data = scraper.get_general_info() if hasattr(scraper, 'get_general_info') else {}

            if data:
                return FinancialStatement(
                    ticker=ticker,
                    statement_type=statement_type,
                    period=period,
                    year=current_year,
                    quarter=current_quarter if period == 'quarterly' else None,
                    data=data,
                    source='IDX',
                    last_updated=datetime.now(),
                    currency='IDR'
                )
        except Exception as e:
            logger.debug(f"IDX financial statements error for {ticker}: {e}")

        return None

    def _get_rti_financial_statements(self, ticker: str, statement_type: str, period: str,
                                    year: Optional[int], quarter: Optional[int]) -> Optional[FinancialStatement]:
        """Get financial statements from RTI"""
        try:
            provider = self.providers['rti']
            reader = provider['reader']

            # Set stock and financial parameters
            reader.stock_code = ticker
            reader.fin_part = statement_type.replace('_', '')
            reader.period = period

            # Get financial data
            data = reader.get_financial_data() if hasattr(reader, 'get_financial_data') else {}

            if data:
                return FinancialStatement(
                    ticker=ticker,
                    statement_type=statement_type,
                    period=period,
                    year=year or datetime.now().year,
                    quarter=quarter,
                    data=data,
                    source='RTI',
                    last_updated=datetime.now(),
                    currency='IDR'
                )
        except Exception as e:
            logger.debug(f"RTI financial statements error for {ticker}: {e}")

        return None

    def _get_stockbit_financial_statements(self, ticker: str, statement_type: str, period: str,
                                          year: Optional[int], quarter: Optional[int]) -> Optional[FinancialStatement]:
        """Get financial statements from Stockbit"""
        try:
            provider = self.providers['stockbit']
            downloader = provider['downloader']

            # Note: This would require browser automation
            # For now, return None as it needs Selenium setup
            logger.debug(f"Stockbit financial statements requires browser setup for {ticker}")
            return None

        except Exception as e:
            logger.debug(f"Stockbit financial statements error for {ticker}: {e}")

        return None

    def _get_yahoo_financial_statements(self, ticker: str, statement_type: str, period: str,
                                      year: Optional[int], quarter: Optional[int]) -> Optional[FinancialStatement]:
        """Get financial statements from Yahoo Finance"""
        try:
            import yfinance as yf

            yf_ticker = f"{ticker}.JK"
            stock = yf.Ticker(yf_ticker)

            # Get financial info
            info = stock.info

            # Map statement types to Yahoo data
            if statement_type == 'income_statement':
                data = {
                    'revenue': info.get('totalRevenue'),
                    'net_income': info.get('netIncomeToCommon'),
                    'gross_profit': info.get('grossProfits'),
                    'operating_income': info.get('operatingIncome')
                }
            elif statement_type == 'balance_sheet':
                data = {
                    'total_assets': info.get('totalAssets'),
                    'total_liabilities': info.get('totalLiab'),
                    'shareholders_equity': info.get('totalStockholderEquity'),
                    'cash_and_equivalents': info.get('cash')
                }
            elif statement_type == 'cash_flow':
                data = {
                    'operating_cash_flow': info.get('operatingCashflow'),
                    'investing_cash_flow': info.get('investingCashflow'),
                    'financing_cash_flow': info.get('financingCashflow'),
                    'free_cash_flow': info.get('freeCashflow')
                }
            else:
                data = info

            if any(data.values()):  # Check if we have any data
                return FinancialStatement(
                    ticker=ticker,
                    statement_type=statement_type,
                    period=period,
                    year=year or datetime.now().year,
                    quarter=quarter,
                    data=data,
                    source='Yahoo Finance',
                    last_updated=datetime.now(),
                    currency='IDR'
                )

        except Exception as e:
            logger.debug(f"Yahoo financial statements error for {ticker}: {e}")

        return None

    def _get_yahoo_realtime(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get real-time data from enhanced Yahoo provider"""
        try:
            provider = self.providers['yahoo']
            fetcher = provider['fetcher']

            # Get current price data
            current_price = fetcher.get_yesterday_close_price(ticker) if hasattr(fetcher, 'get_yesterday_close_price') else None

            if current_price:
                # Get additional data using yfinance
                import yfinance as yf
                stock = yf.Ticker(f"{ticker}.JK")
                info = stock.info

                return {
                    'price': current_price,
                    'change': info.get('regularMarketChange', 0),
                    'change_percent': info.get('regularMarketChangePercent', 0),
                    'volume': info.get('regularMarketVolume', 0),
                    'market_cap': info.get('marketCap', 0),
                    'pe_ratio': info.get('trailingPE', 0),
                    'dividend_yield': info.get('dividendYield', 0),
                    'data_source': 'Yahoo Enhanced',
                    'last_updated': datetime.now().isoformat()
                }

        except Exception as e:
            logger.debug(f"Yahoo real-time error for {ticker}: {e}")

        return None

    def _is_cached(self, cache_key: str, data_type: str) -> bool:
        """Check if data is cached and not expired"""
        if cache_key not in self.cache:
            return False

        cache_time = self.cache[cache_key].get('timestamp', 0)
        duration = self.cache_duration.get(data_type, 300)  # Default 5 minutes
        return (time.time() - cache_time) < duration

    def get_provider_status(self) -> Dict[str, Any]:
        """Get comprehensive provider status"""
        return {
            'providers': {
                name: {
                    'available': provider.get('available', False) if isinstance(provider, dict) else (provider if isinstance(provider, bool) else False),
                    'requests': self.stats['requests_by_source'].get(name, 0),
                    'type': self._get_provider_type(name)
                }
                for name, provider in self.providers.items()
            },
            'performance': {
                'total_requests': self.stats['total_requests'],
                'cache_hits': self.stats['cache_hits'],
                'cache_hit_rate': self.stats['cache_hits'] / max(self.stats['total_requests'], 1),
                'last_updated': self.stats['last_updated'].isoformat()
            },
            'cache_info': {
                'cached_items': len(self.cache),
                'cache_durations': self.cache_duration
            }
        }

    def _get_provider_type(self, provider_name: str) -> str:
        """Get provider type description"""
        types = {
            'idx': 'Indonesia Stock Exchange - Official Financial Statements',
            'rti': 'Reuters-Thomson Indonesia - Professional Analytics',
            'stockbit': 'Stockbit Platform - Trading Data',
            'yahoo': 'Yahoo Finance - Enhanced Price Data',
            'unified': 'Unified Provider - Multi-source Aggregation'
        }
        return types.get(provider_name, 'Unknown Provider')

# Global instance and convenience functions
_advanced_provider = None

def get_advanced_provider() -> AdvancedDataProvider:
    """Get or create global advanced provider instance"""
    global _advanced_provider
    if _advanced_provider is None:
        _advanced_provider = AdvancedDataProvider()
    return _advanced_provider

def get_financial_statements(ticker: str, statement_type: str = 'income_statement',
                              period: str = 'quarterly') -> Optional[Dict[str, Any]]:
    """Convenience function to get financial statements"""
    provider = get_advanced_provider()
    statement = provider.get_financial_statements(ticker, statement_type, period)

    if statement:
        return {
            'ticker': statement.ticker,
            'statement_type': statement.statement_type,
            'period': statement.period,
            'year': statement.year,
            'quarter': statement.quarter,
            'data': statement.data,
            'source': statement.source,
            'last_updated': statement.last_updated.isoformat(),
            'currency': statement.currency
        }
    return None

def get_market_analytics(ticker: str, analytics_type: str = 'comprehensive') -> List[Dict[str, Any]]:
    """Convenience function to get market analytics"""
    provider = get_advanced_provider()
    analytics = provider.get_market_analytics(ticker, analytics_type)

    return [
        {
            'ticker': a.ticker,
            'analytics_type': a.analytics_type,
            'data': a.data,
            'source': a.source,
            'last_updated': a.last_updated.isoformat(),
            'confidence_score': a.confidence_score
        }
        for a in analytics
    ]

def get_real_time_data_advanced(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get real-time data from specialized sources"""
    provider = get_advanced_provider()
    return provider.get_real_time_data(ticker)

def get_advanced_provider_stats() -> Dict[str, Any]:
    """Get advanced provider statistics"""
    provider = get_advanced_provider()
    return provider.get_provider_status()

if __name__ == "__main__":
    # Test the advanced data provider
    print("Advanced Data Provider Test")
    print("=" * 50)

    provider = AdvancedDataProvider()
    print(f"Provider Status: {provider.get_provider_status()}")

    # Test with a sample stock
    test_ticker = "BBCA"
    print(f"\nTesting with {test_ticker}:")

    # Test financial statements
    income = get_financial_statements(test_ticker, 'income_statement', 'quarterly')
    if income:
        print(f"✅ Income Statement: {income['source']}")

    # Test market analytics
    analytics = get_market_analytics(test_ticker)
    if analytics:
        print(f"✅ Market Analytics: {len(analytics)} sources")
        for a in analytics[:3]:
            print(f"   - {a['analytics_type']}: {a['source']}")

    # Test real-time data
    realtime = get_real_time_data_advanced(test_ticker)
    if realtime:
        print(f"✅ Real-time Data: {realtime.get('data_source', 'Unknown')}")
        print(f"   Price: {realtime.get('price', 'N/A')}")

    print("\nAdvanced provider test completed!")