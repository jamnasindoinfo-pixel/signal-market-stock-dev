"""
Demo script for Enhanced Feature Engineering v2
Shows the feature engineering capabilities in action
"""

import sys
import os
import pandas as pd
import numpy as np
import yfinance as yf

# Add ml_system to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'ml_system'))

from core.feature_engineering_v2 import EnhancedFeatureEngineer

def demo_feature_engineering():
    """Demonstrate the enhanced feature engineering capabilities"""

    print("=" * 60)
    print("Enhanced Feature Engineering v2 Demo")
    print("=" * 60)

    # Initialize the feature engineer
    engineer = EnhancedFeatureEngineer()
    print(f"[OK] Initialized EnhancedFeatureEngineer")

    # Download sample data
    print("\n[INFO] Downloading sample AAPL data...")
    try:
        data = yf.download('AAPL', start='2023-01-01', end='2023-12-31', progress=False)
        print(f"[OK] Downloaded {len(data)} days of data")
    except Exception as e:
        print(f"[ERROR] Error downloading data: {e}")
        return

    # Create features
    print("\n[INFO] Creating enhanced features...")
    try:
        features = engineer.create_features(data, symbol='AAPL')
        print(f"[OK] Created features with {len(features.columns)} total columns")
    except Exception as e:
        print(f"[ERROR] Error creating features: {e}")
        return

    # Display feature breakdown
    feature_info = engineer.get_feature_info()
    print(f"\n[INFO] Feature Breakdown:")
    print(f"  Technical Features: {len(feature_info['technical_features'])}")
    print(f"  Sentiment Features: {len(feature_info['sentiment_features'])}")
    print(f"  Economic Features: {len(feature_info['economic_features'])}")
    print(f"  Temporal Features: {len(feature_info['temporal_features'])}")
    print(f"  Total Features: {feature_info['total_features']}")

    # Show sample of created features
    print(f"\n[INFO] Sample Features (last 5 rows):")
    sample_cols = [
        'Close', 'Volume', 'vwap', 'mfi_14', 'rsi_14',
        'bollinger_position', 'momentum_5', 'news_sentiment'
    ]
    available_cols = [col for col in sample_cols if col in features.columns]
    print(features[available_cols].tail().round(2))

    # Show feature statistics
    print(f"\n[INFO] Feature Statistics:")
    numeric_features = features.select_dtypes(include=[np.number])
    print(f"  Numeric features: {len(numeric_features.columns)}")
    print(f"  Mean feature values (sample):")

    sample_features = ['vwap', 'rsi_14', 'mfi_14', 'momentum_5', 'gap_ratio']
    for feature in sample_features:
        if feature in features.columns:
            mean_val = features[feature].mean()
            std_val = features[feature].std()
            print(f"    {feature}: {mean_val:.2f} +/- {std_val:.2f}")

    # Check for any missing values
    missing_counts = features.isna().sum()
    missing_features = missing_counts[missing_counts > 0]

    if len(missing_features) == 0:
        print(f"\n[SUCCESS] No missing values in any features!")
    else:
        print(f"\n[WARNING] Features with missing values:")
        for feature, count in missing_features.items():
            print(f"    {feature}: {count} missing values")

    print(f"\n[SUCCESS] Feature Engineering Complete!")
    print(f"   Ready for ML model training with {len(features.columns)} features")

if __name__ == "__main__":
    demo_feature_engineering()