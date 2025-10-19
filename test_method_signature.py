#!/usr/bin/env python3
"""Test script to debug the method signature issue"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from technical_analysis_processor import TechnicalAnalysisProcessor, analyze_stock_with_ai_predictions

# Test the class method directly
technical_processor = TechnicalAnalysisProcessor()
ticker = "ZATA"

print("Testing class method call...")
try:
    result = technical_processor.analyze_stock_with_ai_predictions(ticker)
    print("[OK] Class method call successful")
except Exception as e:
    print(f"[FAIL] Class method call failed: {e}")

print("\nTesting standalone function call...")
try:
    result = analyze_stock_with_ai_predictions(ticker)
    print("[OK] Standalone function call successful")
except Exception as e:
    print(f"[FAIL] Standalone function call failed: {e}")

print("\nTesting method signature inspection...")
import inspect
sig = inspect.signature(technical_processor.analyze_stock_with_ai_predictions)
print(f"Class method signature: {sig}")

sig2 = inspect.signature(analyze_stock_with_ai_predictions)
print(f"Standalone function signature: {sig2}")