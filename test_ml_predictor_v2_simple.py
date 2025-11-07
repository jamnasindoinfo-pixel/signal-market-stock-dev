#!/usr/bin/env python3
"""
Simple test for MLPredictorV2
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append('.')

from ml_system.core.ml_predictor_v2 import MLPredictorV2

def test_ml_predictor_v2():
    print("Testing MLPredictorV2...")

    # Test initialization
    predictor = MLPredictorV2()
    print(f"[OK] Initialized: MLPredictorV2")
    print(f"  - Ensemble: {type(predictor.ensemble).__name__}")
    print(f"  - Feature Engineer: {type(predictor.feature_engineer).__name__}")
    print(f"  - Trained: {predictor.is_trained()}")

    # Test prediction without training
    dates = pd.date_range('2023-01-01', periods=100, freq='D')
    data = pd.DataFrame({
        'Open': 100 + np.random.randn(100),
        'High': 101 + np.random.randn(100),
        'Low': 99 + np.random.randn(100),
        'Close': 100 + np.random.randn(100),
        'Volume': 1000000 + np.random.randint(0, 1000000, 100)
    }, index=dates)

    result = predictor.predict_signal(data, 'TEST.JK')
    print(f"\n[OK] Prediction without training:")
    print(f"  - Success: {result['success']}")
    print(f"  - Signal: {result['signal']}")
    print(f"  - Version: {result['version']}")

    # Test feature engineering
    features = predictor.feature_engineer.create_features(data)
    print(f"\n[OK] Feature engineering:")
    print(f"  - Input shape: {data.shape}")
    print(f"  - Output shape: {features.shape}")
    print(f"  - Feature count: {len(features.columns)}")

    # Test feature groups
    groups = predictor.feature_engineer.get_feature_info()
    print(f"\n[OK] Feature groups:")
    for group, features in groups.items():
        print(f"  - {group}: {len(features)} features")

    print("\n[SUCCESS] MLPredictorV2 test completed successfully!")

if __name__ == "__main__":
    test_ml_predictor_v2()