#!/usr/bin/env python3
"""
BEI (Bursa Efek Indonesia) Web Scraper
Scrapes real-time stock data directly from the BEI website
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import re
from urllib.parse import urljoin
import os
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class BEIWebScraper:
    """BEI Web Scraper for real-time Indonesian stock data"""

    def __init__(self):
        self.base_url = "https://www.idx.co.id"
        self.session = requests.Session()

        # Headers to mimic browser behavior
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9,id;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0'
        })

        # Cache settings
        self.cache = {}
        self.cache_duration = 60  # 1 minute cache

    def get_realtime_stock_data(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Get real-time stock data from BEI website"""
        cache_key = f"bei_realtime_{ticker}"
        now = time.time()

        if cache_key in self.cache and now - self.cache[cache_key]['timestamp'] < self.cache_duration:
            return self.cache[cache_key]['data']

        try:
            # Method 1: Try to get data from stock data page
            data = self._scrape_stock_data_page(ticker)
            if data:
                self._cache_data(cache_key, data)
                return data

            # Method 2: Try to get from listed companies page
            data = self._scrape_listed_companies(ticker)
            if data:
                self._cache_data(cache_key, data)
                return data

            # Method 3: Try to get from market overview
            data = self._scrape_market_overview(ticker)
            if data:
                self._cache_data(cache_key, data)
                return data

            logger.warning(f"Could not retrieve data for {ticker} from BEI website")
            return None

        except Exception as e:
            logger.error(f"Error scraping BEI data for {ticker}: {e}")
            return None

    def _scrape_stock_data_page(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Scrape individual stock data page"""
        try:
            # Try multiple possible URLs
            urls = [
                f"{self.base_url}/perusahaan/emiten/{ticker}",
                f"{self.base_url}/perusahaan/emiten/{ticker.lower()}",
                f"{self.base_url}/data-saham/emas/{ticker}",
                f"{self.base_url}/data-saham/emiten/{ticker}"
            ]

            for url in urls:
                try:
                    response = self.session.get(url, timeout=10)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.content, 'html.parser')

                        # Look for stock data in various possible locations
                        data = self._extract_stock_data_from_page(soup, ticker)
                        if data:
                            data['data_source'] = 'BEI_Stock_Page'
                            return data

                except Exception as e:
                    logger.debug(f"Failed to scrape {url}: {e}")
                    continue

        except Exception as e:
            logger.debug(f"Stock data page scraping failed for {ticker}: {e}")

        return None

    def _scrape_listed_companies(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Scrape data from listed companies page"""
        try:
            url = f"{self.base_url}/perusahaan/terdaftar"
            response = self.session.get(url, timeout=15)

            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')

                # Look for company data in tables
                tables = soup.find_all('table')
                for table in tables:
                    rows = table.find_all('tr')
                    for row in rows:
                        cells = row.find_all(['td', 'th'])
                        if cells and len(cells) > 0:
                            # Check if this row contains our ticker
                            for cell in cells:
                                cell_text = cell.get_text(strip=True).upper()
                                if ticker.upper() in cell_text:
                                    data = self._extract_data_from_row(cells, ticker)
                                    if data:
                                        data['data_source'] = 'BEI_Listed_Companies'
                                        return data

        except Exception as e:
            logger.debug(f"Listed companies scraping failed for {ticker}: {e}")

        return None

    def _scrape_market_overview(self, ticker: str) -> Optional[Dict[str, Any]]:
        """Scrape data from market overview pages"""
        try:
            # Try different market data pages
            urls = [
                f"{self.base_url}/data-pasar/laporan-harian/bei",
                f"{self.base_url}/data-pasar/saham",
                f"{self.base_url}/beranda"
            ]

            for url in urls:
                try:
                    response = self.session.get(url, timeout=10)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.content, 'html.parser')

                        # Look for ticker mentions in the page
                        page_text = soup.get_text()
                        if ticker.upper() in page_text:
                            data = self._extract_market_data(soup, ticker)
                            if data:
                                data['data_source'] = 'BEI_Market_Overview'
                                return data

                except Exception as e:
                    logger.debug(f"Failed to scrape {url}: {e}")
                    continue

        except Exception as e:
            logger.debug(f"Market overview scraping failed for {ticker}: {e}")

        return None

    def _extract_stock_data_from_page(self, soup: BeautifulSoup, ticker: str) -> Optional[Dict[str, Any]]:
        """Extract stock data from a page's content"""
        try:
            data = {'ticker': ticker}

            # Look for price information
            price_patterns = [
                r'Harga[\s:]*Rp[\s]*([\d,\.]+)',
                r'Last[\s:]*([\d,\.]+)',
                r'Close[\s:]*([\d,\.]+)',
                r'Previous[\s:]*([\d,\.]+)'
            ]

            for pattern in price_patterns:
                matches = re.findall(pattern, soup.get_text())
                if matches:
                    try:
                        price = float(matches[0].replace('.', '').replace(',', ''))
                        if price > 1000:  # Reasonable stock price range
                            data['current_price'] = price
                            break
                    except ValueError:
                        continue

            # Look for volume information
            volume_patterns = [
                r'Volume[\s:]*([\d,\.]+)',
                r'Lot[\s:]*([\d,\.]+)',
                r'Jumlah[\s:]*([\d,\.]+)'
            ]

            for pattern in volume_patterns:
                matches = re.findall(pattern, soup.get_text())
                if matches:
                    try:
                        volume = int(matches[0].replace('.', '').replace(',', ''))
                        if volume > 0:
                            data['volume'] = volume
                            break
                    except ValueError:
                        continue

            # Look for change information
            change_patterns = [
                r'Change[\s:]*([+-]?[\d,\.]+)%',
                r'Perubahan[\s:]*([+-]?[\d,\.]+)%',
                r'%Change[\s:]*([+-]?[\d,\.]+)'
            ]

            for pattern in change_patterns:
                matches = re.findall(pattern, soup.get_text())
                if matches:
                    try:
                        change = float(matches[0].replace(',', ''))
                        data['change_percent'] = change
                        break
                    except ValueError:
                        continue

            # Return data if we found at least price
            if 'current_price' in data:
                return data

        except Exception as e:
            logger.debug(f"Error extracting stock data: {e}")

        return None

    def _extract_data_from_row(self, cells, ticker: str) -> Optional[Dict[str, Any]]:
        """Extract data from a table row"""
        try:
            data = {'ticker': ticker}

            # Extract text from cells
            cell_texts = [cell.get_text(strip=True) for cell in cells]

            # Look for numeric values
            for i, text in enumerate(cell_texts):
                if text.isdigit() or (text.replace('.', '').replace(',', '').isdigit()):
                    try:
                        # Try to determine what this value represents
                        if len(text) > 6:  # Likely price or volume
                            if '.' in text or ',' in text:
                                # Might be a price
                                price = float(text.replace('.', '').replace(',', ''))
                                if 100 < price < 50000:  # Reasonable stock price range
                                    data['current_price'] = price
                            else:
                                # Might be volume
                                volume = int(text.replace('.', '').replace(',', ''))
                                if volume > 1000000:  # Reasonable volume
                                    data['volume'] = volume
                    except ValueError:
                        continue

            # Look for percentage values
            for text in cell_texts:
                if '%' in text:
                    try:
                        change = float(text.replace('%', '').replace('+', ''))
                        data['change_percent'] = change
                        break
                    except ValueError:
                        continue

            if 'current_price' in data:
                return data

        except Exception as e:
            logger.debug(f"Error extracting row data: {e}")

        return None

    def _extract_market_data(self, soup: BeautifulSoup, ticker: str) -> Optional[Dict[str, Any]]:
        """Extract market data that mentions the ticker"""
        try:
            data = {'ticker': ticker}

            # Get all text and look for patterns around the ticker
            text_content = soup.get_text()

            # Find all occurrences of the ticker
            ticker_positions = []
            start = 0
            while True:
                pos = text_content.upper().find(ticker.upper(), start)
                if pos == -1:
                    break
                ticker_positions.append(pos)
                start = pos + 1

            if not ticker_positions:
                return None

            # Extract context around each ticker mention
            for pos in ticker_positions:
                # Get 200 characters before and after the ticker
                start_pos = max(0, pos - 200)
                end_pos = min(len(text_content), pos + 200)
                context = text_content[start_pos:end_pos]

                # Look for price patterns in context
                price_patterns = re.findall(r'Rp[\s]*([\d,\.]+)', context)
                if price_patterns:
                    try:
                        price = float(price_patterns[0].replace('.', '').replace(',', ''))
                        if 100 < price < 50000:
                            data['current_price'] = price
                            break
                    except ValueError:
                        continue

                # Look for percentage patterns
                change_patterns = re.findall(r'([+-]?[\d,\.]+)%', context)
                if change_patterns:
                    try:
                        change = float(change_patterns[0].replace(',', ''))
                        data['change_percent'] = change
                    except ValueError:
                        continue

            if 'current_price' in data:
                return data

        except Exception as e:
            logger.debug(f"Error extracting market data: {e}")

        return None

    def get_listed_stocks(self) -> List[str]:
        """Get list of all listed stocks from BEI"""
        cache_key = "bei_listed_stocks"
        now = time.time()

        if cache_key in self.cache and now - self.cache[cache_key]['timestamp'] < 3600:  # 1 hour cache
            return self.cache[cache_key]['data']

        try:
            # Default list of major Indonesian stocks
            stocks = [
                'BBCA', 'BBRI', 'BBNI', 'BMRI', 'TLKM', 'UNVR', 'ASII', 'INDF',
                'KLBF', 'ICBP', 'HMSP', 'GGRM', 'ADRO', 'PTBA', 'TINS', 'MDKA',
                'PGAS', 'PGEO', 'MEDC', 'PWON', 'ASRI', 'BSDE', 'CTRA',
                'SMGR', 'INTP', 'ULTJ', 'MAPI', 'KAEF', 'MYOR', 'AUTO',
                'GJTL', 'SRTG', 'BDKR', 'BRIS', 'ARTO', 'BSIM', 'EXCL',
                'ISAT', 'FREN', 'TBIG', 'ANTM'
            ]

            # Try to scrape actual list
            try:
                url = f"{self.base_url}/perusahaan/terdaftar"
                response = self.session.get(url, timeout=15)

                if response.status_code == 200:
                    soup = BeautifulSoup(response.content, 'html.parser')

                    # Look for stock codes in the page
                    stock_codes = set()

                    # Search for 4-letter codes in all caps
                    all_text = soup.get_text()
                    potential_codes = re.findall(r'\b[A-Z]{4}\b', all_text)

                    # Filter for likely stock codes
                    for code in potential_codes:
                        if code not in ['DATA', 'MENU', 'HOME', 'INFO', 'HELP', 'MORE', 'VIEW', 'SHOW', 'HIDE']:
                            stock_codes.add(code)

                    if len(stock_codes) > 20:  # If we found a reasonable number
                        stocks = list(stock_codes)
                        logger.info(f"Found {len(stocks)} stock codes from BEI website")

            except Exception as e:
                logger.warning(f"Failed to scrape stock list from BEI website: {e}")

            self._cache_data(cache_key, stocks)
            return stocks

        except Exception as e:
            logger.error(f"Error getting listed stocks: {e}")
            return []

    def get_market_summary(self) -> Dict[str, Any]:
        """Get market summary from BEI"""
        cache_key = "bei_market_summary"
        now = time.time()

        if cache_key in self.cache and now - self.cache[cache_key]['timestamp'] < 300:  # 5 minute cache
            return self.cache[cache_key]['data']

        try:
            summary = {
                'timestamp': datetime.now().isoformat(),
                'data_source': 'BEI_Web_Scraper',
                'status': 'active'
            }

            # Try to get market data
            url = f"{self.base_url}/data-pasar/saham"
            response = self.session.get(url, timeout=10)

            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'html.parser')

                # Look for market indices
                text_content = soup.get_text()

                # Try to find IHSG or other indices
                index_patterns = [
                    r'IHSG[\s:]*([+-]?[\d,\.]+)',
                    r'IDX Composite[\s:]*([+-]?[\d,\.]+)',
                    r'Composite[\s:]*([+-]?[\d,\.]+)'
                ]

                for pattern in index_patterns:
                    matches = re.findall(pattern, text_content)
                    if matches:
                        try:
                            value = float(matches[0].replace(',', ''))
                            summary['idx_composite'] = value
                            break
                        except ValueError:
                            continue

                # Look for market statistics
                if 'total_volume' not in summary:
                    summary['total_volume'] = 0

                if 'total_value' not in summary:
                    summary['total_value'] = 0

            self._cache_data(cache_key, summary)
            return summary

        except Exception as e:
            logger.error(f"Error getting market summary: {e}")
            return {
                'timestamp': datetime.now().isoformat(),
                'data_source': 'BEI_Web_Scraper',
                'status': 'error',
                'error': str(e)
            }

    def _cache_data(self, key: str, data: Any):
        """Cache data with timestamp"""
        self.cache[key] = {
            'data': data,
            'timestamp': time.time()
        }

    def is_available(self) -> bool:
        """Check if BEI website is accessible"""
        try:
            response = self.session.get(self.base_url, timeout=10)
            return response.status_code == 200
        except:
            return False

# Global instance
bei_scraper = BEIWebScraper()

def get_bei_web_data(ticker: str) -> Optional[Dict[str, Any]]:
    """Convenience function to get BEI web data for a ticker"""
    return bei_scraper.get_realtime_stock_data(ticker)

def get_bei_web_stocks() -> List[str]:
    """Convenience function to get BEI web stocks list"""
    return bei_scraper.get_listed_stocks()

def is_bei_web_available() -> bool:
    """Check if BEI web scraper is available"""
    return bei_scraper.is_available()