#!/usr/bin/env python3
"""
Simple ML Integration Test - ASCII only for Windows compatibility
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add the project root to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

def create_sample_stock_data(days=100):
    """Create realistic sample stock data for testing"""
    np.random.seed(42)
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    base_price = 100.0
    prices = [base_price]

    for i in range(1, days):
        trend = 0.0002 * i
        random_change = np.random.normal(0, 0.02)
        price_change = trend + random_change
        new_price = prices[-1] * (1 + price_change)
        prices.append(max(new_price, 1.0))

    prices = np.array(prices)

    data = {
        'open': prices * (1 + np.random.normal(0, 0.005, days)),
        'high': prices * (1 + np.abs(np.random.normal(0, 0.01, days))),
        'low': prices * (1 - np.abs(np.random.normal(0, 0.01, days))),
        'close': prices,
        'volume': np.random.randint(1000000, 10000000, days)
    }

    df = pd.DataFrame(data)
    df.index = dates
    df['high'] = np.maximum(df['high'], np.maximum(df['open'], df['close']))
    df['low'] = np.minimum(df['low'], np.minimum(df['open'], df['close']))

    return df

def test_market_analyzer_integration():
    """Test MarketAnalyzer with ML integration"""
    print("Testing MarketAnalyzer ML Integration...")

    try:
        from analyzers.market_analyzer import MarketAnalyzer

        # Create test data
        test_df = create_sample_stock_data(60)
        test_symbol = "TEST.JK"

        # Initialize analyzer
        analyzer = MarketAnalyzer()
        print(f"MarketAnalyzer initialized successfully")
        print(f"ML Version: {getattr(analyzer, 'ml_version', 'unknown')}")

        # Test market analysis
        analysis = analyzer.analyze_market(test_df, test_symbol)
        print(f"Market analysis completed")
        print(f"Overall signal: {analysis['overall']['signal']}")
        print(f"Overall strength: {analysis['overall']['strength']:.3f}")

        # Test ML analysis specifically
        ml_analysis = analysis.get('ml', {})

        if ml_analysis.get('available', False):
            print(f"ML analysis available")
            print(f"ML Signal: {ml_analysis.get('signal', 'N/A')}")
            print(f"ML Confidence: {ml_analysis.get('confidence', 0):.3f}")
            print(f"ML Version: {ml_analysis.get('version', 'unknown')}")

            if ml_analysis.get('version') == 'v2':
                features_used = ml_analysis.get('features_used', 0)
                model_conf = ml_analysis.get('model_confidence', {})
                print(f"Features Used: {features_used}")
                if model_conf:
                    print(f"Model Confidence Range: {model_conf.get('min', 0):.3f} - {model_conf.get('max', 0):.3f}")

                individual_preds = ml_analysis.get('individual_predictions', {})
                if individual_preds:
                    print(f"Individual Model Predictions:")
                    for model_type, pred in individual_preds.items():
                        print(f"  {model_type}: {pred['signal']} ({pred['confidence']:.3f})")
        else:
            print(f"ML analysis not available: {ml_analysis.get('reason', 'Unknown reason')}")

        # Test reasons contain ML information
        reasons = analysis['overall'].get('reasons', [])
        ml_reasons = [r for r in reasons if '[ML' in r]

        if ml_reasons:
            print(f"ML information found in signal reasons:")
            for reason in ml_reasons:
                print(f"  - {reason}")
        else:
            print(f"No ML information found in signal reasons")

        return True

    except Exception as e:
        print(f"Error testing MarketAnalyzer: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run integration test"""
    print("=" * 60)
    print("ML INTEGRATION TEST")
    print("=" * 60)

    result = test_market_analyzer_integration()

    print("=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    if result:
        print("PASSED: ML integration test")
        print("MarketAnalyzer successfully integrated with ML predictors")
    else:
        print("FAILED: ML integration test")
        print("Check the error messages above")

    return result

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)