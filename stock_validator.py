#!/usr/bin/env python3
"""
Stock Validation Utility
Filters out delisted, suspended, or inactive stocks from the stock list
"""

import yfinance as yf
import logging
import json
import time
from datetime import datetime
from typing import List, Dict, Set

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StockValidator:
    def __init__(self):
        self.valid_stocks = set()
        self.invalid_stocks = set()
        self.checked_stocks = set()
        self.cache_file = "stock_validation_cache.json"
        self.load_cache()

    def load_cache(self):
        """Load cached validation results"""
        try:
            with open(self.cache_file, 'r') as f:
                cache = json.load(f)
                self.valid_stocks = set(cache.get('valid_stocks', []))
                self.invalid_stocks = set(cache.get('invalid_stocks', []))
                self.checked_stocks = set(cache.get('checked_stocks', []))
            logger.info(f"Loaded validation cache: {len(self.valid_stocks)} valid, {len(self.invalid_stocks)} invalid")
        except FileNotFoundError:
            logger.info("No validation cache found, starting fresh")
        except Exception as e:
            logger.warning(f"Error loading cache: {e}")

    def save_cache(self):
        """Save validation results to cache"""
        try:
            cache = {
                'valid_stocks': list(self.valid_stocks),
                'invalid_stocks': list(self.invalid_stocks),
                'checked_stocks': list(self.checked_stocks),
                'last_updated': datetime.now().isoformat()
            }
            with open(self.cache_file, 'w') as f:
                json.dump(cache, f, indent=2)
            logger.info("Validation cache saved")
        except Exception as e:
            logger.error(f"Error saving cache: {e}")

    def is_stock_valid(self, symbol: str) -> bool:
        """Check if a stock is valid (actively traded)"""
        # Check cache first
        if symbol in self.valid_stocks:
            return True
        if symbol in self.invalid_stocks:
            return False

        logger.info(f"Checking stock validity: {symbol}")

        try:
            # Add .JK suffix if not present for Indonesian stocks
            ticker = symbol if '.' in symbol else f"{symbol}.JK"

            # Try to get stock info
            stock = yf.Ticker(ticker)
            info = stock.info

            # Check if stock is valid
            if info and 'regularMarketPrice' in info and info['regularMarketPrice'] is not None:
                # Additional checks
                if info.get('regularMarketPrice', 0) > 0:
                    self.valid_stocks.add(symbol)
                    self.checked_stocks.add(symbol)
                    logger.info(f"✓ {symbol} is valid (Price: {info.get('regularMarketPrice', 'N/A')})")
                    return True
                else:
                    self.invalid_stocks.add(symbol)
                    self.checked_stocks.add(symbol)
                    logger.warning(f"✗ {symbol} has zero price")
                    return False
            else:
                self.invalid_stocks.add(symbol)
                self.checked_stocks.add(symbol)
                logger.warning(f"✗ {symbol} no market data found")
                return False

        except Exception as e:
            self.invalid_stocks.add(symbol)
            self.checked_stocks.add(symbol)
            logger.warning(f"✗ {symbol} validation failed: {e}")
            return False

    def filter_stock_list(self, stock_list: List[str]) -> Dict:
        """Filter a list of stocks, returning valid and invalid ones"""
        logger.info(f"Starting validation of {len(stock_list)} stocks")

        valid_stocks = []
        invalid_stocks = []

        for i, symbol in enumerate(stock_list):
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{len(stock_list)} stocks checked")

            if self.is_stock_valid(symbol):
                valid_stocks.append(symbol)
            else:
                invalid_stocks.append(symbol)

            # Small delay to avoid rate limiting
            if i % 50 == 0 and i > 0:
                time.sleep(1)

        result = {
            'valid_stocks': valid_stocks,
            'invalid_stocks': invalid_stocks,
            'total_checked': len(stock_list),
            'valid_count': len(valid_stocks),
            'invalid_count': len(invalid_stocks),
            'validation_date': datetime.now().isoformat()
        }

        self.save_cache()

        logger.info(f"Validation complete: {len(valid_stocks)} valid, {len(invalid_stocks)} invalid")
        return result

    def get_known_invalid_stocks(self) -> Set[str]:
        """Get a list of commonly delisted Indonesian stocks"""
        # This list can be expanded based on common delisted stocks
        known_invalid = {
            'ZATA', 'MEDIA', 'ELNUSA', 'PERT', 'RAJA', 'GAMA',
            'NIPS', 'SQMI', 'FORU', 'MTLA', 'LCGP', 'TRIL',
            'DEWA', 'MAGP', 'GDST', 'RIMO', 'UFOE', 'SAFE'
        }
        return known_invalid

def main():
    """Main function to test stock validation"""
    validator = StockValidator()

    # Test some problematic stocks
    test_stocks = ['BBCA', 'BBRI', 'ZATA', 'MEDIA', 'ELNUSA', 'PERT', 'TLKM']

    logger.info("Testing stock validation...")
    results = validator.filter_stock_list(test_stocks)

    print("\n" + "="*50)
    print("VALIDATION RESULTS:")
    print(f"[+] Valid stocks: {results['valid_stocks']}")
    print(f"[-] Invalid stocks: {results['invalid_stocks']}")
    print(f"Success rate: {results['valid_count']}/{results['total_checked']} ({results['valid_count']/results['total_checked']*100:.1f}%)")
    print("="*50)

if __name__ == "__main__":
    main()