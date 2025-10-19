#!/usr/bin/env python3
"""
Stockbit Web Scraper
Real-time Indonesian stock data from Stockbit platform
Specialized for traders who use Stockbit as primary platform
"""

import requests
import json
import time
import logging
from typing import Dict, List, Optional, Any
from datetime import datetime
import re
from bs4 import BeautifulSoup
import os
from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StockbitScraper:
    """Professional Stockbit web scraper for Indonesian stock data"""

    def __init__(self):
        self.base_url = "https://stockbit.com"
        self.api_url = "https://api.stockbit.com"
        self.session = requests.Session()
        self.cache = {}
        self.cache_duration = 60  # 1 minute cache

        # Enhanced headers to mimic real browser
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'en-US,en;q=0.9,id;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Origin': 'https://stockbit.com',
            'Referer': 'https://stockbit.com/',
            'Sec-Ch-Ua': '"Not_A Brand";v="8", "Chromium";v="120", "Google Chrome";v="120"',
            'Sec-Ch-Ua-Mobile': '?0',
            'Sec-Ch-Ua-Platform': '"Windows"',
            'Sec-Fetch-Dest': 'empty',
            'Sec-Fetch-Mode': 'cors',
            'Sec-Fetch-Site': 'same-site',
        })

        # Stockbit authentication (if available)
        self.auth_token = os.getenv('STOCKBIT_AUTH_TOKEN')
        self.user_id = os.getenv('STOCKBIT_USER_ID')

        # Indonesian stock mappings
        self.stock_mappings = {
            'BBCA': 'BBCA',
            'BBRI': 'BBRI',
            'BBNI': 'BBNI',
            'BMRI': 'BMRI',
            'TLKM': 'TLKM',
            'UNVR': 'UNVR',
            'ASII': 'ASII',
            'INDF': 'INDF',
            'KLBF': 'KLBF',
            'ICBP': 'ICBP',
            'EXCL': 'EXCL',
            'ISAT': 'ISAT',
            'FREN': 'FREN',
            'ANTM': 'ANTM',
            'PTBA': 'PTBA',
            'TINS': 'TINS',
            'MDKA': 'MDKA',
            'PGAS': 'PGAS',
            'PGEO': 'PGEO',
            'MEDC': 'MEDC',
            'PWON': 'PWON',
            'GGRM': 'GGRM',
            'HMSP': 'HMSP',
            'ITMG': 'ITMG',
            'ADRO': 'ADRO',
            'SMGR': 'SMGR',
            'INTP': 'INTP',
            'BBCA.JK': 'BBCA',
            'BBRI.JK': 'BBRI',
            # Add more mappings as needed
        }

        logger.info("Stockbit Scraper initialized")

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
        """Normalize ticker format for Stockbit"""
        ticker = ticker.upper().strip().replace('.JK', '')
        return self.stock_mappings.get(ticker, ticker)

    def _extract_price_data(self, data: Dict) -> Dict[str, Any]:
        """Extract price data from Stockbit response"""
        try:
            # Handle different response formats
            if 'data' in data:
                price_data = data['data']
            elif 'quote' in data:
                price_data = data['quote']
            elif 'c' in data:  # TradingView format
                price_data = {
                    'last': data['c'],
                    'change': data['c'] - data['pc'] if 'pc' in data else 0,
                    'volume': data.get('v', 0),
                    'high': data.get('h', 0),
                    'low': data.get('l', 0),
                    'open': data.get('o', 0)
                }
            else:
                price_data = data

            # Extract common fields
            current_price = float(price_data.get('last', price_data.get('price', price_data.get('c', 0))))
            prev_close = float(price_data.get('prev_close', price_data.get('pc', current_price)))
            change = current_price - prev_close
            change_percent = (change / prev_close) * 100 if prev_close > 0 else 0
            volume = int(price_data.get('volume', price_data.get('v', 0)))

            return {
                'current_price': round(current_price, 2),
                'change_percent': round(change_percent, 2),
                'volume': volume,
                'high': round(float(price_data.get('high', price_data.get('h', 0))), 2),
                'low': round(float(price_data.get('low', price_data.get('l', 0))), 2),
                'open': round(float(price_data.get('open', price_data.get('o', 0))), 2),
                'prev_close': round(prev_close, 2)
            }

        except Exception as e:
            logger.warning(f"Error extracting price data: {e}")
            return {}

    def _get_web_page_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Scrape data from Stockbit web pages"""
        try:
            # Method 1: Try main stock page
            url = f"{self.base_url}/symbol/{ticker}"
            response = self.session.get(url, timeout=10)

            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')

                # Look for JSON data in script tags
                scripts = soup.find_all('script')
                for script in scripts:
                    if script.string and 'window.__INITIAL_STATE__' in script.string:
                        # Extract JSON data
                        json_str = script.string.split('window.__INITIAL_STATE__ = ')[1].split('};')[0] + '}'
                        try:
                            data = json.loads(json_str)
                            return self._parse_web_data(data, ticker)
                        except:
                            continue

                # Method 2: Extract from HTML patterns
                return self._extract_from_html(soup, ticker)

        except Exception as e:
            logger.debug(f"Web page scraping failed for {ticker}: {e}")

        return None

    def _parse_web_data(self, data: Dict, ticker: str) -> Optional[Dict[str, Any]]:
        """Parse data from web page JSON"""
        try:
            # Navigate through typical Stockbit data structure
            if 'symbol' in data and ticker in str(data):
                # Look for quote data
                quote_data = None
                if 'quote' in data:
                    quote_data = data['quote']
                elif 'market' in data:
                    quote_data = data['market'].get('quote', {})
                elif 'symbols' in data:
                    symbols = data['symbols']
                    if isinstance(symbols, dict) and ticker in symbols:
                        quote_data = symbols[ticker]

                if quote_data:
                    price_info = self._extract_price_data(quote_data)
                    if price_info:
                        return {
                            'ticker': ticker,
                            **price_info,
                            'data_source': 'Stockbit Web',
                            'timestamp': datetime.now().isoformat(),
                            'scraping_method': 'web_page_json'
                        }

        except Exception as e:
            logger.debug(f"Web data parsing failed for {ticker}: {e}")

        return None

    def _extract_from_html(self, soup: BeautifulSoup, ticker: str) -> Optional[Dict[str, Any]]:
        """Extract data directly from HTML elements"""
        try:
            # Look for price elements with common patterns
            price_patterns = [
                r'[\d,]+',  # Basic number pattern
                r'Rp\s*[\d,.]+',  # Rupiah format
                r'\$[\d,.]+'  # Dollar format
            ]

            price_element = None
            price_text = None

            # Common selectors for price
            price_selectors = [
                '[class*="price"]',
                '[class*="last"]',
                '[class*="current"]',
                '[data-price]',
                '.price',
                '.last-price',
                '.quote-price'
            ]

            for selector in price_selectors:
                elements = soup.select(selector)
                if elements:
                    price_element = elements[0]
                    price_text = price_element.get_text().strip()
                    break

            if price_text:
                # Extract numeric value
                price_match = re.search(r'[\d,.]+', price_text.replace(',', ''))
                if price_match:
                    current_price = float(price_match.group())

                    # Look for change percentage
                    change_element = soup.select_one('[class*="change"]')
                    change_percent = 0
                    if change_element:
                        change_text = change_element.get_text().strip()
                        change_match = re.search(r'[-+]?\d+\.?\d*%', change_text)
                        if change_match:
                            change_percent = float(change_match.group().replace('%', ''))

                    return {
                        'ticker': ticker,
                        'current_price': round(current_price, 2),
                        'change_percent': round(change_percent, 2),
                        'volume': 0,  # Not easily extractable from static HTML
                        'data_source': 'Stockbit Web',
                        'timestamp': datetime.now().isoformat(),
                        'scraping_method': 'html_extraction'
                    }

        except Exception as e:
            logger.debug(f"HTML extraction failed for {ticker}: {e}")

        return None

    def _get_api_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Try to get data from Stockbit API endpoints"""
        try:
            # Method 1: Try public API endpoint
            api_url = f"{self.api_url}/v1.0/quote/symbol/{ticker}"
            response = self.session.get(api_url, timeout=10)

            if response.status_code == 200:
                data = response.json()
                price_info = self._extract_price_data(data)
                if price_info:
                    return {
                        'ticker': ticker,
                        **price_info,
                        'data_source': 'Stockbit API',
                        'timestamp': datetime.now().isoformat(),
                        'scraping_method': 'public_api'
                    }

        except Exception as e:
            logger.debug(f"API data retrieval failed for {ticker}: {e}")

        return None

    def _get_websocket_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Try WebSocket-based data retrieval"""
        try:
            # Method 1: Try TradingView widget data
            widget_url = f"https://s3.tradingview.com/external-embedding/embed-widget-technical-analysis.js"
            params = {
                'symbol': f'IDX:{ticker}',
                'interval': '1',
                'height': '450',
                'isTransparent': 'false',
                'symbol': f'IDX:{ticker}',
                'showIntervalTabs': 'true',
                'displayMode': 'single',
                'locale': 'en',
                'colorTheme': 'light'
            }

            response = self.session.get(widget_url, params=params, timeout=10)
            if response.status_code == 200:
                # This would normally require WebSocket, but we can extract some data
                # For now, return None to fall back to other methods
                pass

        except Exception as e:
            logger.debug(f"WebSocket data retrieval failed for {ticker}: {e}")

        return None

    def _get_mobile_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Try mobile app API endpoints"""
        try:
            # Mobile API might have different endpoints
            mobile_url = f"{self.api_url}/mobile/v1.0/quote/{ticker}"
            headers = {
                'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 16_6 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/16.6 Mobile/15E148 Safari/604.1',
                'Accept': 'application/json',
            }

            response = self.session.get(mobile_url, headers=headers, timeout=10)
            if response.status_code == 200:
                data = response.json()
                price_info = self._extract_price_data(data)
                if price_info:
                    return {
                        'ticker': ticker,
                        **price_info,
                        'data_source': 'Stockbit Mobile',
                        'timestamp': datetime.now().isoformat(),
                        'scraping_method': 'mobile_api'
                    }

        except Exception as e:
            logger.debug(f"Mobile data retrieval failed for {ticker}: {e}")

        return None

    def get_stock_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get stock data from Stockbit using multiple methods"""
        # Normalize ticker
        normalized_ticker = self._normalize_ticker(ticker)

        # Check cache first
        cached_data = self._get_cached_data(normalized_ticker)
        if cached_data:
            return cached_data

        data = None
        methods_tried = []

        # Try different methods in order of preference
        methods = [
            ('API', self._get_api_data),
            ('Web Page', self._get_web_page_data),
            ('Mobile API', self._get_mobile_data),
            ('WebSocket', self._get_websocket_data),
        ]

        for method_name, method_func in methods:
            try:
                data = method_func(normalized_ticker)
                if data:
                    methods_tried.append(method_name)
                    logger.info(f"Successfully fetched {ticker} data from Stockbit {method_name}")
                    break
                methods_tried.append(f"{method_name} (failed)")
            except Exception as e:
                methods_tried.append(f"{method_name} (error: {str(e)[:50]})")
                continue

        if data:
            # Add additional metadata
            data.update({
                'ticker_display': ticker.replace('.JK', ''),
                'methods_tried': methods_tried,
                'scraping_success': True
            })

            # Cache the successful data
            self._cache_data(normalized_ticker, data)
            return data
        else:
            logger.warning(f"All Stockbit methods failed for {ticker}. Tried: {methods_tried}")
            return None

    def get_multiple_stocks(self, tickers: List[str]) -> Dict[str, Any]:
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
            'timestamp': datetime.now().isoformat(),
            'total_requested': len(tickers),
            'successful': len(results)
        }

    def get_stockbit_watchlist(self) -> List[str]:
        """Get popular Indonesian stocks from Stockbit"""
        try:
            # Try to get popular stocks from Stockbit
            url = f"{self.base_url}/watchlist"
            response = self.session.get(url, timeout=10)

            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')

                # Look for stock symbols in watchlist
                symbols = []
                symbol_elements = soup.select('[class*="symbol"], [data-symbol]')

                for element in symbol_elements:
                    symbol = element.get('data-symbol') or element.get_text().strip()
                    if symbol and len(symbol) >= 3 and len(symbol) <= 6:
                        symbol = symbol.upper().replace('.JK', '')
                        if symbol not in symbols:
                            symbols.append(symbol)

                if symbols:
                    return symbols[:50]  # Return top 50

        except Exception as e:
            logger.warning(f"Failed to get Stockbit watchlist: {e}")

        # Fallback to popular Indonesian stocks
        return [
            'BBCA', 'BBRI', 'TLKM', 'UNVR', 'ASII', 'INDF', 'KLBF', 'ICBP',
            'EXCL', 'ISAT', 'FREN', 'ANTM', 'PTBA', 'TINS', 'MDKA', 'PGAS',
            'PGEO', 'MEDC', 'PWON', 'GGRM', 'HMSP', 'ITMG', 'ADRO', 'SMGR',
            'INTP', 'BBNI', 'BMRI', 'BRPT', 'CPIN', 'JPFA', 'MAPI', 'MIKA'
        ]

    def is_available(self) -> bool:
        """Check if Stockbit scraper is available"""
        try:
            # Test with a popular stock
            test_data = self.get_stock_data('BBCA')
            return test_data is not None
        except:
            return False

# Global instance
stockbit_scraper = StockbitScraper()

def get_stockbit_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get Stockbit data"""
    return stockbit_scraper.get_stock_data(ticker)

def get_stockbit_multiple_stocks(tickers: List[str]) -> Dict[str, Any]:
    """Convenience function to get multiple stocks from Stockbit"""
    return stockbit_scraper.get_multiple_stocks(tickers)

def get_stockbit_watchlist() -> List[str]:
    """Convenience function to get Stockbit watchlist"""
    return stockbit_scraper.get_stockbit_watchlist()

def is_stockbit_available() -> bool:
    """Convenience function to check Stockbit availability"""
    return stockbit_scraper.is_available()

if __name__ == "__main__":
    # Test the Stockbit scraper
    print("Testing Stockbit Scraper")
    print("=" * 40)

    # Test availability
    available = is_stockbit_available()
    print(f"Stockbit Available: {available}")

    # Test popular Indonesian stocks
    test_stocks = ['BBCA', 'BBRI', 'TLKM', 'UNVR']
    print(f"\nTesting Stock Data Retrieval:")

    for ticker in test_stocks:
        data = get_stockbit_data(ticker)
        if data:
            print(f"  {ticker}: {data['current_price']} ({data['change_percent']}%) - {data['data_source']}")
            print(f"    Method: {data.get('scraping_method', 'unknown')}")
        else:
            print(f"  {ticker}: Failed to retrieve")

    # Test multiple stocks
    print(f"\nTesting Multiple Stocks:")
    result = get_stockbit_multiple_stocks(['BBCA', 'BBRI'])
    print(f"  Successful: {result['successful']}/{result['total_requested']}")
    print(f"  Sources used: {result['sources_used']}")

    # Test watchlist
    print(f"\nStockbit Watchlist (first 10):")
    watchlist = get_stockbit_watchlist()
    print(f"  {', '.join(watchlist[:10])}...")