#!/usr/bin/env python3
"""
Technical Analysis Dataset Processor
Enhances AI stock understanding using historical technical analysis patterns
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
import logging
import os
import talib
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Import prediction engine
try:
    from price_prediction_engine import prediction_engine, PricePredictionEngine
    PREDICTION_ENGINE_AVAILABLE = True
    logger = logging.getLogger(__name__)
    logger.info("Price prediction engine imported successfully")
except ImportError:
    PREDICTION_ENGINE_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Price prediction engine not available")

# Import data provider
try:
    from multi_source_data_provider import get_historical_data, get_real_time_data_for_prediction
    DATA_PROVIDER_AVAILABLE = True
except ImportError:
    DATA_PROVIDER_AVAILABLE = False
    logger.warning("Enhanced data provider not available")

logger = logging.getLogger(__name__)

class TechnicalAnalysisProcessor:
    """Processes technical analysis data for enhanced AI understanding"""

    def __init__(self, dataset_path: str = "technical_analysis_dataset.csv"):
        self.dataset_path = dataset_path
        self.data = None
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []
        self.target_column = 'Signal_Label'

        # Pattern recognition weights
        self.pattern_weights = {
            'Bullish Engulfing': 0.8,
            'Bearish Engulfing': -0.8,
            'Hammer': 0.6,
            'Shooting Star': -0.6,
            'Doji': 0.2,
            'Morning Star': 0.7,
            'Evening Star': -0.7,
            'Bullish Harami': 0.5,
            'Bearish Harami': -0.5
        }

    def load_dataset(self) -> bool:
        """Load and process the technical analysis dataset"""
        try:
            if not os.path.exists(self.dataset_path):
                logger.warning(f"Dataset file {self.dataset_path} not found. Creating sample dataset.")
                self._create_sample_dataset()

            self.data = pd.read_csv(self.dataset_path)

            # Convert date column
            if 'Date' in self.data.columns:
                self.data['Date'] = pd.to_datetime(self.data['Date'])
                self.data = self.data.sort_values('Date')

            # Validate required columns
            required_columns = [
                'Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume',
                'MA20', 'MA50', 'MA200', 'RSI_14', 'MACD', 'MACD_Signal',
                'MACD_Hist', 'ATR_14', 'Volume_MA20', 'Trend', 'Signal_Label'
            ]

            missing_columns = [col for col in required_columns if col not in self.data.columns]
            if missing_columns:
                logger.warning(f"Missing columns: {missing_columns}")
                self._add_missing_columns(missing_columns)

            logger.info(f"Loaded dataset with {len(self.data)} rows and {len(self.data.columns)} columns")
            return True

        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            return False

    def _create_sample_dataset(self):
        """Create a sample technical analysis dataset"""
        dates = pd.date_range(start='2025-01-01', end='2025-10-18', freq='D')
        tickers = ['BBCA.JK', 'BBRI.JK', 'TLKM.JK', 'UNVR.JK', 'ASII.JK']

        data = []
        for ticker in tickers:
            for date in dates:
                # Skip weekends
                if date.weekday() >= 5:
                    continue

                # Generate deterministic sample data based on ticker
                ticker_hash = abs(hash(ticker)) % 10000 / 10000.0  # 0-1 based on ticker

                # Use deterministic calculations based on ticker hash and date
                date_factor = (date.timetuple().tm_yday % 100) / 100.0
                combined_hash = (ticker_hash + date_factor) % 1.0

                base_price = 5000 + combined_hash * 10000  # 5000-15000
                open_price = base_price * (0.98 + combined_hash * 0.04)  # 0.98-1.02
                high_price = max(open_price, base_price * (1.0 + combined_hash * 0.05))  # 1.0-1.05
                low_price = min(open_price, base_price * (0.95 + combined_hash * 0.05))  # 0.95-1.0
                close_price = base_price * (0.97 + combined_hash * 0.06)  # 0.97-1.03
                volume = int(5000000 + combined_hash * 45000000)  # 5M-50M

                # Calculate technical indicators deterministically
                ma20 = close_price * (0.95 + combined_hash * 0.10)  # 0.95-1.05
                ma50 = close_price * (0.92 + combined_hash * 0.16)  # 0.92-1.08
                ma200 = close_price * (0.85 + combined_hash * 0.30)  # 0.85-1.15
                rsi = 20 + combined_hash * 60  # 20-80
                macd = -2 + combined_hash * 4  # -2 to 2
                macd_signal = -2 + combined_hash * 4  # -2 to 2
                macd_hist = macd - macd_signal
                atr = close_price * (0.01 + combined_hash * 0.04)  # 0.01-0.05
                volume_ma20 = volume * (0.8 + combined_hash * 0.4)  # 0.8-1.2

                # Determine trend
                if ma20 > ma50:
                    trend = 'Uptrend'
                elif ma20 < ma50:
                    trend = 'Downtrend'
                else:
                    trend = 'Sideways'

                # Determine signal
                # Deterministic signal generation based on hash
                future_return = -10 + combined_hash * 20  # -10 to 10
                if future_return >= 2:
                    signal = 'BUY'
                elif future_return <= -2:
                    signal = 'SELL'
                else:
                    signal = 'HOLD'

                # Deterministic pattern selection
                pattern = None
                pattern_threshold = 0.1  # 10% chance
                if combined_hash < pattern_threshold:  # Deterministic 10% based on hash
                    pattern_list = list(self.pattern_weights.keys())
                    pattern_index = int(combined_hash * 1000) % len(pattern_list)
                    pattern = pattern_list[pattern_index]

                data.append({
                    'Date': date,
                    'Ticker': ticker,
                    'Open': round(open_price, 2),
                    'High': round(high_price, 2),
                    'Low': round(low_price, 2),
                    'Close': round(close_price, 2),
                    'Volume': volume,
                    'MA20': round(ma20, 2),
                    'MA50': round(ma50, 2),
                    'MA200': round(ma200, 2),
                    'RSI_14': round(rsi, 2),
                    'MACD': round(macd, 4),
                    'MACD_Signal': round(macd_signal, 4),
                    'MACD_Hist': round(macd_hist, 4),
                    'ATR_14': round(atr, 2),
                    'Volume_MA20': int(volume_ma20),
                    'Trend': trend,
                    'Support_Level': round(close_price * 0.95, 2),
                    'Resistance_Level': round(close_price * 1.05, 2),
                    'Distance_to_Support': round(close_price * 0.05, 2),
                    'Distance_to_Resistance': round(close_price * 0.05, 2),
                    'Pattern': pattern,
                    'Signal_Label': signal,
                    'Future_Return_5D': round(future_return, 2)
                })

        df = pd.DataFrame(data)
        df['Volume_Spike'] = (df['Volume'] > 1.5 * df['Volume_MA20']).astype(int)
        df.to_csv(self.dataset_path, index=False)
        logger.info(f"Created sample dataset with {len(df)} rows")

    def _add_missing_columns(self, missing_columns):
        """Add missing columns with default values"""
        for col in missing_columns:
            if col == 'Pattern':
                self.data[col] = None
            elif col in ['Support_Level', 'Resistance_Level', 'Distance_to_Support', 'Distance_to_Resistance']:
                self.data[col] = 0.0
            elif col == 'Future_Return_5D':
                self.data[col] = 0.0
            elif col == 'Volume_Spike':
                self.data[col] = 0
            else:
                logger.warning(f"Cannot auto-generate column: {col}")

    def prepare_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for ML model training"""
        if self.data is None:
            self.load_dataset()

        # Select numerical features
        numerical_features = [
            'Open', 'High', 'Low', 'Close', 'Volume',
            'MA20', 'MA50', 'MA200', 'RSI_14', 'MACD',
            'MACD_Signal', 'MACD_Hist', 'ATR_14', 'Volume_MA20',
            'Volume_Spike', 'Support_Level', 'Resistance_Level',
            'Distance_to_Support', 'Distance_to_Resistance'
        ]

        # Add trend as categorical
        trend_dummies = pd.get_dummies(self.data['Trend'], prefix='Trend')

        # Add pattern weights
        pattern_scores = self.data['Pattern'].map(self.pattern_weights).fillna(0)

        # Combine features
        feature_data = self.data[numerical_features].copy()
        feature_data = pd.concat([feature_data, trend_dummies], axis=1)
        feature_data['Pattern_Score'] = pattern_scores

        # Remove any rows with NaN values
        feature_data = feature_data.fillna(0)

        # Prepare target
        target_map = {'BUY': 1, 'HOLD': 0, 'SELL': -1}
        target = self.data[self.target_column].map(target_map).fillna(0)

        self.feature_columns = feature_data.columns.tolist()

        return feature_data.values, target.values

    def train_model(self) -> bool:
        """Train the ML model for signal prediction"""
        try:
            X, y = self.prepare_features()

            if len(X) < 100:
                logger.warning("Insufficient data for training (need at least 100 samples)")
                return False

            # Scale features
            X_scaled = self.scaler.fit_transform(X)

            # Train Random Forest model
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                class_weight='balanced'
            )

            self.model.fit(X_scaled, y)

            # Calculate feature importance
            feature_importance = dict(zip(self.feature_columns, self.model.feature_importances_))
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:10]

            logger.info("Model trained successfully")
            logger.info(f"Top features: {top_features}")

            return True

        except Exception as e:
            logger.error(f"Error training model: {e}")
            return False

    def analyze_stock(self, ticker: str, current_data: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a stock using the trained model and historical patterns"""
        try:
            if self.model is None:
                if not self.train_model():
                    return self._fallback_analysis(current_data)

            # Get historical data for this ticker (normalize ticker format)
            normalized_ticker = ticker.replace('.JK', '').upper()
            historical_data = self.data[self.data['Ticker'].str.contains(normalized_ticker, case=False, na=False)].copy()

            if len(historical_data) < 20:
                logger.warning(f"Insufficient historical data for {ticker} (found {len(historical_data)} records)")
                return self._fallback_analysis(current_data)

            # Calculate technical indicators from current data
            technical_analysis = self._calculate_technical_indicators(current_data, historical_data)

            # Find similar historical patterns
            similar_patterns = self._find_similar_patterns(current_data, historical_data)

            # Get ML prediction
            ml_prediction = self._get_ml_prediction(current_data)

            # Pattern recognition analysis
            pattern_analysis = self._analyze_patterns(historical_data)

            # Support/Resistance analysis
            sr_analysis = self._analyze_support_resistance(current_data, historical_data)

            # Combine all analyses
            combined_analysis = {
                'ticker': ticker,
                'current_price': current_data.get('current_price', 0),
                'technical_analysis': technical_analysis,
                'similar_patterns': similar_patterns,
                'ml_prediction': ml_prediction,
                'pattern_analysis': pattern_analysis,
                'support_resistance': sr_analysis,
                'historical_performance': self._get_historical_performance(historical_data),
                'ai_confidence': self._calculate_confidence(technical_analysis, ml_prediction, pattern_analysis),
                'recommendation': self._generate_recommendation(technical_analysis, ml_prediction, pattern_analysis),
                'data_source': 'Enhanced AI Analysis',
                'analysis_timestamp': datetime.now().isoformat()
            }

            return combined_analysis

        except Exception as e:
            logger.error(f"Error analyzing stock {ticker}: {e}")
            return self._fallback_analysis(current_data)

    def _calculate_technical_indicators(self, current_data: Dict, historical_data: pd.DataFrame) -> Dict:
        """Calculate comprehensive technical indicators"""
        try:
            # Get recent price data
            recent_prices = historical_data.tail(20)['Close'].values
            current_price = current_data.get('current_price', recent_prices[-1] if len(recent_prices) > 0 else 0)

            if len(recent_prices) < 14:
                return {'status': 'insufficient_data'}

            # Calculate indicators
            rsi = talib.RSI(recent_prices, timeperiod=14)[-1] if len(recent_prices) >= 14 else 50
            macd, macd_signal, macd_hist = talib.MACD(recent_prices) if len(recent_prices) >= 26 else (0, 0, 0)
            atr = talib.ATR(recent_prices, recent_prices * 0.02, recent_prices * 0.02, timeperiod=14)[-1] if len(recent_prices) >= 14 else 0

            # Moving averages
            ma5 = np.mean(recent_prices[-5:]) if len(recent_prices) >= 5 else current_price
            ma10 = np.mean(recent_prices[-10:]) if len(recent_prices) >= 10 else current_price
            ma20 = np.mean(recent_prices[-20:]) if len(recent_prices) >= 20 else current_price

            # Bollinger Bands
            bb_period = 20
            bb_std = 2
            if len(recent_prices) >= bb_period:
                bb_middle = np.mean(recent_prices[-bb_period:])
                bb_std_val = np.std(recent_prices[-bb_period:])
                bb_upper = bb_middle + (bb_std * bb_std_val)
                bb_lower = bb_middle - (bb_std * bb_std_val)
                bb_position = (current_price - bb_lower) / (bb_upper - bb_lower)
            else:
                bb_upper = bb_lower = bb_middle = current_price
                bb_position = 0.5

            # Price momentum
            momentum_5 = (current_price - recent_prices[-5]) / recent_prices[-5] * 100 if len(recent_prices) >= 5 else 0
            momentum_10 = (current_price - recent_prices[-10]) / recent_prices[-10] * 100 if len(recent_prices) >= 10 else 0

            return {
                'rsi': round(float(rsi), 2) if not np.isnan(rsi) else 50,
                'macd': round(float(macd), 4) if not np.isnan(macd) else 0,
                'macd_signal': round(float(macd_signal), 4) if not np.isnan(macd_signal) else 0,
                'macd_histogram': round(float(macd_hist), 4) if not np.isnan(macd_hist) else 0,
                'atr': round(float(atr), 2) if not np.isnan(atr) else 0,
                'ma5': round(float(ma5), 2),
                'ma10': round(float(ma10), 2),
                'ma20': round(float(ma20), 2),
                'bollinger_upper': round(float(bb_upper), 2),
                'bollinger_lower': round(float(bb_lower), 2),
                'bollinger_position': round(float(bb_position), 3),
                'momentum_5d': round(float(momentum_5), 2),
                'momentum_10d': round(float(momentum_10), 2),
                'price_vs_ma5': round(((current_price - ma5) / ma5) * 100, 2),
                'price_vs_ma20': round(((current_price - ma20) / ma20) * 100, 2),
                'trend_strength': self._calculate_trend_strength(recent_prices),
                'volatility': round(np.std(recent_prices) / np.mean(recent_prices) * 100, 2)
            }

        except Exception as e:
            logger.error(f"Error calculating technical indicators: {e}")
            return {'status': 'error', 'message': str(e)}

    def _calculate_trend_strength(self, prices: np.ndarray) -> float:
        """Calculate trend strength using linear regression"""
        try:
            if len(prices) < 10:
                return 0.0

            x = np.arange(len(prices))
            slope, _ = np.polyfit(x, prices, 1)

            # Normalize slope by price level
            trend_strength = (slope / np.mean(prices)) * 100
            return round(float(trend_strength), 3)

        except:
            return 0.0

    def _find_similar_patterns(self, current_data: Dict, historical_data: pd.DataFrame, top_k: int = 5) -> List[Dict]:
        """Find similar historical patterns based on technical indicators"""
        try:
            if len(historical_data) < 50:
                return []

            # Get current technical profile
            current_rsi = current_data.get('rsi', 50)
            current_macd = current_data.get('macd', 0)
            current_price_change = current_data.get('change_percent', 0)

            # Calculate similarity scores
            similarities = []
            for _, row in historical_data.iterrows():
                rsi_diff = abs(row.get('RSI_14', 50) - current_rsi)
                macd_diff = abs(row.get('MACD', 0) - current_macd)

                # Simple similarity score (lower is better)
                similarity_score = rsi_diff + abs(macd_diff) * 10

                similarities.append({
                    'date': row.get('Date'),
                    'price': row.get('Close'),
                    'signal': row.get('Signal_Label'),
                    'future_return': row.get('Future_Return_5D', 0),
                    'similarity_score': similarity_score,
                    'rsi': row.get('RSI_14'),
                    'macd': row.get('MACD'),
                    'trend': row.get('Trend')
                })

            # Sort by similarity and return top matches
            similarities.sort(key=lambda x: x['similarity_score'])
            return similarities[:top_k]

        except Exception as e:
            logger.error(f"Error finding similar patterns: {e}")
            return []

    def _get_ml_prediction(self, current_data: Dict) -> Dict:
        """Get ML model prediction for current data"""
        try:
            if self.model is None:
                return {'prediction': 'HOLD', 'confidence': 0.5, 'method': 'fallback'}

            # Prepare features for current data
            features = []

            # Add numerical features
            numerical_features = [
                current_data.get('open', current_data.get('current_price', 0)),
                current_data.get('high', current_data.get('current_price', 0)),
                current_data.get('low', current_data.get('current_price', 0)),
                current_data.get('current_price', 0),
                current_data.get('volume', 0),
                current_data.get('ma20', current_data.get('current_price', 0)),
                current_data.get('ma50', current_data.get('current_price', 0)),
                current_data.get('ma200', current_data.get('current_price', 0)),
                current_data.get('rsi', 50),
                current_data.get('macd', 0),
                current_data.get('macd_signal', 0),
                current_data.get('macd_histogram', 0),
                current_data.get('atr', 0),
                current_data.get('volume_ma20', current_data.get('volume', 0)),
                1 if current_data.get('volume', 0) > 1.5 * current_data.get('volume_ma20', 1) else 0,
                current_data.get('support_level', 0),
                current_data.get('resistance_level', 0),
                current_data.get('distance_to_support', 0),
                current_data.get('distance_to_resistance', 0)
            ]
            features.extend(numerical_features)

            # Add trend dummies
            trend = current_data.get('trend', 'Sideways')
            for trend_type in ['Downtrend', 'Sideways', 'Uptrend']:
                features.append(1 if trend == trend_type else 0)

            # Add pattern score
            pattern = current_data.get('pattern', None)
            pattern_score = self.pattern_weights.get(pattern, 0)
            features.append(pattern_score)

            # Ensure we have the right number of features
            if len(features) != len(self.feature_columns):
                # Pad or truncate to match expected features
                while len(features) < len(self.feature_columns):
                    features.append(0)
                features = features[:len(self.feature_columns)]

            # Scale features and predict
            features_scaled = self.scaler.transform([features])
            prediction_proba = self.model.predict_proba(features_scaled)[0]
            prediction_class = self.model.predict(features_scaled)[0]

            # Convert to signal
            signal_map = {-1: 'SELL', 0: 'HOLD', 1: 'BUY'}
            prediction = signal_map[prediction_class]
            confidence = max(prediction_proba)

            return {
                'prediction': prediction,
                'confidence': round(float(confidence), 3),
                'probabilities': {
                    'BUY': round(float(prediction_proba[2]) if len(prediction_proba) > 2 else 0, 3),
                    'HOLD': round(float(prediction_proba[1]) if len(prediction_proba) > 1 else 0, 3),
                    'SELL': round(float(prediction_proba[0]), 3)
                },
                'method': 'ml_model'
            }

        except Exception as e:
            logger.error(f"Error getting ML prediction: {e}")
            return {'prediction': 'HOLD', 'confidence': 0.5, 'method': 'error'}

    def _analyze_patterns(self, historical_data: pd.DataFrame) -> Dict:
        """Analyze historical patterns and success rates"""
        try:
            if len(historical_data) < 10:
                return {'status': 'insufficient_data'}

            # Pattern frequency analysis
            pattern_counts = historical_data['Pattern'].value_counts()

            # Success rate by pattern
            pattern_success = {}
            for pattern in historical_data['Pattern'].dropna().unique():
                pattern_data = historical_data[historical_data['Pattern'] == pattern]
                success_rate = (pattern_data['Signal_Label'] == 'BUY').mean()
                avg_return = pattern_data['Future_Return_5D'].mean()

                pattern_success[pattern] = {
                    'frequency': len(pattern_data),
                    'success_rate': round(float(success_rate), 3),
                    'avg_return': round(float(avg_return), 2),
                    'sample_size': len(pattern_data)
                }

            # Trend analysis
            trend_performance = historical_data.groupby('Trend')['Future_Return_5D'].agg(['mean', 'count']).to_dict()

            return {
                'pattern_analysis': pattern_success,
                'trend_performance': trend_performance,
                'most_common_patterns': pattern_counts.head(5).to_dict(),
                'total_samples': len(historical_data)
            }

        except Exception as e:
            logger.error(f"Error analyzing patterns: {e}")
            return {'status': 'error', 'message': str(e)}

    def _analyze_support_resistance(self, current_data: Dict, historical_data: pd.DataFrame) -> Dict:
        """Analyze support and resistance levels"""
        try:
            if len(historical_data) < 20:
                return {'status': 'insufficient_data'}

            current_price = current_data.get('current_price', 0)
            recent_data = historical_data.tail(50)

            # Find support and resistance levels
            highs = recent_data['High'].values
            lows = recent_data['Low'].values

            # Resistance levels (recent highs)
            resistance_levels = []
            for i in range(2, len(highs)):
                if highs[i] > highs[i-1] and highs[i] > highs[i-2] and highs[i] > highs[i+1] if i+1 < len(highs) else True:
                    resistance_levels.append(highs[i])

            # Support levels (recent lows)
            support_levels = []
            for i in range(2, len(lows)):
                if lows[i] < lows[i-1] and lows[i] < lows[i-2] and lows[i] < lows[i+1] if i+1 < len(lows) else True:
                    support_levels.append(lows[i])

            # Find nearest levels
            resistance_levels = sorted(resistance_levels)
            support_levels = sorted(support_levels, reverse=True)

            nearest_resistance = min([r for r in resistance_levels if r > current_price], default=None)
            nearest_support = max([s for s in support_levels if s < current_price], default=None)

            return {
                'nearest_support': nearest_support,
                'nearest_resistance': nearest_resistance,
                'support_distance': round(((current_price - nearest_support) / current_price) * 100, 2) if nearest_support else None,
                'resistance_distance': round(((nearest_resistance - current_price) / current_price) * 100, 2) if nearest_resistance else None,
                'all_support_levels': support_levels[:5],
                'all_resistance_levels': resistance_levels[:5],
                'price_position': self._calculate_price_position(current_price, support_levels, resistance_levels)
            }

        except Exception as e:
            logger.error(f"Error analyzing support/resistance: {e}")
            return {'status': 'error', 'message': str(e)}

    def _calculate_price_position(self, current_price: float, support_levels: List, resistance_levels: List) -> str:
        """Calculate position relative to support/resistance"""
        try:
            if not support_levels and not resistance_levels:
                return 'unknown'

            nearest_support = max([s for s in support_levels if s < current_price], default=current_price * 0.95)
            nearest_resistance = min([r for r in resistance_levels if r > current_price], default=current_price * 1.05)

            range_size = nearest_resistance - nearest_support
            position = (current_price - nearest_support) / range_size if range_size > 0 else 0.5

            if position < 0.3:
                return 'near_support'
            elif position > 0.7:
                return 'near_resistance'
            else:
                return 'middle_range'

        except:
            return 'unknown'

    def _get_historical_performance(self, historical_data: pd.DataFrame) -> Dict:
        """Get historical performance metrics"""
        try:
            if len(historical_data) < 10:
                return {'status': 'insufficient_data'}

            # Basic statistics
            returns = historical_data['Future_Return_5D'].dropna()

            performance = {
                'avg_return': round(float(returns.mean()), 2),
                'median_return': round(float(returns.median()), 2),
                'volatility': round(float(returns.std()), 2),
                'max_return': round(float(returns.max()), 2),
                'min_return': round(float(returns.min()), 2),
                'positive_return_ratio': round(float((returns > 0).mean()), 3),
                'total_trades': len(returns),
                'sample_size': len(historical_data)
            }

            # Performance by signal type
            signal_performance = historical_data.groupby('Signal_Label')['Future_Return_5D'].agg(['mean', 'count']).to_dict()
            performance['by_signal'] = signal_performance

            return performance

        except Exception as e:
            logger.error(f"Error getting historical performance: {e}")
            return {'status': 'error', 'message': str(e)}

    def _calculate_confidence(self, technical: Dict, ml_pred: Dict, pattern: Dict) -> float:
        """Calculate overall confidence score"""
        try:
            confidence_factors = []

            # ML model confidence
            if 'confidence' in ml_pred:
                confidence_factors.append(ml_pred['confidence'])

            # Technical indicator alignment
            if 'rsi' in technical:
                rsi = technical['rsi']
                if 30 <= rsi <= 70:
                    confidence_factors.append(0.7)
                elif (20 <= rsi < 30) or (70 < rsi <= 80):
                    confidence_factors.append(0.5)
                else:
                    confidence_factors.append(0.3)

            # Pattern reliability
            if 'pattern_analysis' in pattern and 'total_samples' in pattern:
                if pattern['total_samples'] > 100:
                    confidence_factors.append(0.8)
                elif pattern['total_samples'] > 50:
                    confidence_factors.append(0.6)
                else:
                    confidence_factors.append(0.4)

            # Calculate average confidence
            if confidence_factors:
                return round(np.mean(confidence_factors), 3)
            else:
                return 0.5

        except:
            return 0.5

    def _generate_recommendation(self, technical: Dict, ml_pred: Dict, pattern: Dict) -> Dict:
        """Generate final recommendation based on all analyses"""
        try:
            # Collect signals from different sources
            signals = []

            # ML signal
            ml_signal = ml_pred.get('prediction', 'HOLD')
            ml_confidence = ml_pred.get('confidence', 0.5)
            signals.append((ml_signal, ml_confidence))

            # Technical signal
            tech_signal = self._get_technical_signal(technical)
            tech_confidence = self._get_technical_confidence(technical)
            signals.append((tech_signal, tech_confidence))

            # Weight the signals
            signal_scores = {'BUY': 0, 'HOLD': 0, 'SELL': 0}

            for signal, confidence in signals:
                weight = confidence
                if signal in signal_scores:
                    signal_scores[signal] += weight

            # Determine final recommendation
            max_score = max(signal_scores.values())
            best_signals = [s for s, score in signal_scores.items() if score == max_score]

            if len(best_signals) == 1:
                recommendation = best_signals[0]
            else:
                # If tied, prefer HOLD for safety
                recommendation = 'HOLD'

            # Calculate recommendation confidence
            total_score = sum(signal_scores.values())
            confidence = max_score / total_score if total_score > 0 else 0.5

            return {
                'signal': recommendation,
                'confidence': round(confidence, 3),
                'signal_scores': signal_scores,
                'rationale': self._generate_rationale(recommendation, technical, ml_pred, pattern)
            }

        except Exception as e:
            logger.error(f"Error generating recommendation: {e}")
            return {'signal': 'HOLD', 'confidence': 0.5, 'rationale': 'Error in analysis'}

    def _get_technical_signal(self, technical: Dict) -> str:
        """Get signal based on technical indicators"""
        try:
            rsi = technical.get('rsi', 50)
            macd_hist = technical.get('macd_histogram', 0)
            momentum = technical.get('momentum_5d', 0)

            buy_signals = 0
            sell_signals = 0

            # RSI signals
            if rsi < 30:
                buy_signals += 1
            elif rsi > 70:
                sell_signals += 1

            # MACD signals
            if macd_hist > 0:
                buy_signals += 1
            elif macd_hist < 0:
                sell_signals += 1

            # Momentum signals
            if momentum > 2:
                buy_signals += 1
            elif momentum < -2:
                sell_signals += 1

            if buy_signals > sell_signals:
                return 'BUY'
            elif sell_signals > buy_signals:
                return 'SELL'
            else:
                return 'HOLD'

        except:
            return 'HOLD'

    def _get_technical_confidence(self, technical: Dict) -> float:
        """Get confidence level for technical analysis"""
        try:
            rsi = technical.get('rsi', 50)

            # Higher confidence for extreme RSI levels
            if rsi < 20 or rsi > 80:
                return 0.8
            elif rsi < 30 or rsi > 70:
                return 0.6
            else:
                return 0.4

        except:
            return 0.5

    def _generate_rationale(self, recommendation: str, technical: Dict, ml_pred: Dict, pattern: Dict) -> str:
        """Generate rationale for the recommendation"""
        try:
            rationale_parts = []

            # ML model rationale
            ml_signal = ml_pred.get('prediction', 'HOLD')
            ml_confidence = ml_pred.get('confidence', 0.5)
            rationale_parts.append(f"ML model indicates {ml_signal} with {ml_confidence:.0%} confidence")

            # Technical rationale
            if 'rsi' in technical:
                rsi = technical['rsi']
                if rsi < 30:
                    rationale_parts.append(f"RSI at {rsi:.1f} indicates oversold condition")
                elif rsi > 70:
                    rationale_parts.append(f"RSI at {rsi:.1f} indicates overbought condition")
                else:
                    rationale_parts.append(f"RSI at {rsi:.1f} indicates neutral momentum")

            # Pattern rationale
            if 'pattern_analysis' in pattern and 'total_samples' in pattern:
                if pattern['total_samples'] > 50:
                    rationale_parts.append("Based on historical pattern analysis with sufficient sample size")

            # Support/Resistance rationale
            if 'support_resistance' in technical:
                position = technical.get('price_position', 'unknown')
                if position == 'near_support':
                    rationale_parts.append("Price is near strong support level")
                elif position == 'near_resistance':
                    rationale_parts.append("Price is approaching resistance level")

            return "; ".join(rationale_parts) if rationale_parts else "Analysis based on multiple technical indicators and historical patterns"

        except:
            return "Analysis based on technical indicators and historical patterns"

    def _fallback_analysis(self, current_data: Dict) -> Dict:
        """Provide fallback analysis when model is not available"""
        try:
            # Extract current data
            current_price = current_data.get('current_price', 0)
            change_percent = current_data.get('change_percent', 0)
            volume = current_data.get('volume', 0)
            high = current_data.get('high', current_price)
            low = current_data.get('low', current_price)
            open_price = current_data.get('open', current_price)

            # Generate signal based on current price movement
            signal = 'HOLD'
            confidence = 0.5
            rationale = []

            # Price movement analysis
            if change_percent > 3:
                signal = 'BUY'
                confidence = 0.7
                rationale.append(f'Strong upward movement ({change_percent:.2f}%)')
            elif change_percent > 1:
                signal = 'BUY'
                confidence = 0.6
                rationale.append(f'Moderate upward movement ({change_percent:.2f}%)')
            elif change_percent < -3:
                signal = 'SELL'
                confidence = 0.7
                rationale.append(f'Strong downward movement ({change_percent:.2f}%)')
            elif change_percent < -1:
                signal = 'SELL'
                confidence = 0.6
                rationale.append(f'Moderate downward movement ({change_percent:.2f}%)')
            else:
                signal = 'HOLD'
                confidence = 0.5
                rationale.append(f'Sideways movement ({change_percent:.2f}%)')

            # Volume analysis (if available)
            if volume > 0:
                if volume > 10000000:  # High volume
                    confidence += 0.1
                    rationale.append('High trading volume supports signal')
                elif volume < 1000000:  # Low volume
                    confidence -= 0.1
                    rationale.append('Low trading volume reduces confidence')

            # Price range analysis
            if high != low and high != current_price and low != current_price:
                price_position = (current_price - low) / (high - low)
                if price_position > 0.8:
                    rationale.append('Trading near daily high')
                elif price_position < 0.2:
                    rationale.append('Trading near daily low')

            # Open vs current price
            if open_price != current_price:
                daily_move = (current_price - open_price) / open_price * 100
                if abs(daily_move) > 2:
                    confidence += 0.05
                    rationale.append(f'Significant daily move ({daily_move:.2f}%)')

            # Clamp confidence
            confidence = max(0.3, min(0.9, confidence))

            return {
                'ticker': current_data.get('ticker', 'UNKNOWN'),
                'current_price': current_price,
                'technical_analysis': {
                    'status': 'fallback_mode',
                    'change_percent': change_percent,
                    'volume': volume,
                    'daily_range': {'high': high, 'low': low, 'open': open_price}
                },
                'similar_patterns': [],
                'ml_prediction': {'prediction': signal, 'confidence': confidence, 'method': 'fallback'},
                'pattern_analysis': {'status': 'insufficient_data'},
                'support_resistance': {'status': 'insufficient_data'},
                'historical_performance': {'status': 'insufficient_data'},
                'ai_confidence': confidence,
                'recommendation': {
                    'signal': signal,
                    'confidence': confidence,
                    'rationale': '; '.join(rationale) if rationale else 'Basic analysis based on current price movement'
                },
                'data_source': 'Enhanced Real-time Analysis',
                'analysis_timestamp': datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error in fallback analysis: {e}")
            # Return basic fallback if error occurs
            return {
                'ticker': current_data.get('ticker', 'UNKNOWN'),
                'current_price': current_data.get('current_price', 0),
                'technical_analysis': {'status': 'error'},
                'similar_patterns': [],
                'ml_prediction': {'prediction': 'HOLD', 'confidence': 0.3, 'method': 'error_fallback'},
                'pattern_analysis': {'status': 'error'},
                'support_resistance': {'status': 'error'},
                'historical_performance': {'status': 'error'},
                'ai_confidence': 0.3,
                'recommendation': {
                    'signal': 'HOLD',
                    'confidence': 0.3,
                    'rationale': 'Analysis error - insufficient data'
                },
                'data_source': 'Error Fallback',
                'analysis_timestamp': datetime.now().isoformat()
            }

    def analyze_stock_with_ai_predictions(self, ticker: str) -> Dict[str, Any]:
        """
        Enhanced stock analysis with AI price predictions.

        Args:
            ticker: Stock symbol

        Returns:
            Comprehensive analysis with AI predictions
        """
        # Create cache key for consistent data (moved before try block)
        cache_key = f"ai_analysis_{ticker}_{datetime.now().strftime('%Y-%m-%d')}"

        try:
            logger.info(f"Starting AI-powered analysis for {ticker}")

            # Check if we have cached analysis for today
            if hasattr(self, '_ai_analysis_cache') and cache_key in self._ai_analysis_cache:
                logger.info(f"✅ RETURNING CACHED AI analysis for {ticker} - cache hit!")
                return self._ai_analysis_cache[cache_key]

            # Initialize cache if not exists
            if not hasattr(self, '_ai_analysis_cache'):
                self._ai_analysis_cache = {}

            # Get current stock data
            if DATA_PROVIDER_AVAILABLE:
                current_data = get_real_time_data_for_prediction(ticker)
                if not current_data:
                    logger.warning(f"Could not get current data for {ticker}")
                    return self._fallback_analysis({'ticker': ticker})
            else:
                logger.warning("Data provider not available, using fallback")
                return self._fallback_analysis({'ticker': ticker})

            # Get historical data for prediction engine
            historical_data = None
            if DATA_PROVIDER_AVAILABLE and PREDICTION_ENGINE_AVAILABLE:
                historical_data = get_historical_data(ticker, "2y")
                if historical_data is None or len(historical_data) < 60:
                    logger.warning(f"Insufficient historical data for AI prediction: {len(historical_data) if historical_data is not None else 0} records")
                else:
                    logger.info(f"Retrieved {len(historical_data)} records for AI prediction")

            # Perform traditional technical analysis
            traditional_analysis = self.analyze_stock(ticker, current_data)

            # Add AI predictions if available
            ai_predictions = {}
            if PREDICTION_ENGINE_AVAILABLE and historical_data is not None and len(historical_data) >= 60:
                try:
                    # Get predictions for all horizons
                    ai_predictions = prediction_engine.predict_all_horizons(historical_data)
                    logger.info(f"Generated AI predictions for {len(ai_predictions)} horizons")

                    # Enhance traditional analysis with AI insights
                    traditional_analysis = self._enhance_with_ai_predictions(
                        traditional_analysis, ai_predictions, historical_data
                    )

                except Exception as e:
                    logger.error(f"Error generating AI predictions: {str(e)}")
                    ai_predictions = {'error': str(e)}
            else:
                logger.info("AI predictions not available - using traditional analysis only")
                ai_predictions = {'status': 'unavailable', 'reason': 'insufficient_data_or_engine'}

            # Create enhanced analysis result
            enhanced_analysis = {
                **traditional_analysis,
                'ai_predictions': ai_predictions,
                'prediction_engine_available': PREDICTION_ENGINE_AVAILABLE,
                'data_provider_available': DATA_PROVIDER_AVAILABLE,
                'historical_data_points': len(historical_data) if historical_data is not None else 0,
                'analysis_type': 'ai_enhanced' if ai_predictions and 'error' not in ai_predictions else 'traditional',
                'enhanced_confidence': self._calculate_enhanced_confidence(
                    traditional_analysis, ai_predictions
                ),
                'ai_powered_recommendation': self._generate_ai_powered_recommendation(
                    traditional_analysis, ai_predictions
                )
            }

            return enhanced_analysis

        except Exception as e:
            logger.error(f"Error in AI-powered analysis for {ticker}: {str(e)}")
            return self._fallback_analysis({'ticker': ticker})

    def _enhance_with_ai_predictions(self, traditional_analysis: Dict, ai_predictions: Dict, historical_data: pd.DataFrame) -> Dict:
        """
        Enhance traditional analysis with AI prediction insights.

        Args:
            traditional_analysis: Traditional technical analysis results
            ai_predictions: AI prediction results
            historical_data: Historical price data

        Returns:
            Enhanced analysis with AI insights
        """
        try:
            enhanced = traditional_analysis.copy()

            # Analyze AI prediction consensus
            prediction_consensus = self._analyze_prediction_consensus(ai_predictions)
            enhanced['prediction_consensus'] = prediction_consensus

            # Enhance technical analysis with AI validation
            if 'technical_analysis' in enhanced:
                enhanced['technical_analysis']['ai_validation'] = self._validate_technical_with_ai(
                    enhanced['technical_analysis'], ai_predictions
                )

            # Add risk assessment based on AI predictions
            enhanced['ai_risk_assessment'] = self._assess_ai_prediction_risk(ai_predictions, historical_data)

            # Add prediction confidence trends
            enhanced['prediction_confidence_trends'] = self._analyze_confidence_trends(ai_predictions)

            # Enhance recommendation with AI insights
            if 'recommendation' in enhanced:
                enhanced['recommendation']['ai_insights'] = self._generate_ai_insights(
                    enhanced['recommendation'], ai_predictions
                )

            # Cache the result for today
            self._ai_analysis_cache[cache_key] = enhanced
            logger.info(f"💾 CACHED NEW AI analysis for {ticker} - cache size: {len(self._ai_analysis_cache)}")

            return enhanced

        except Exception as e:
            logger.error(f"Error enhancing analysis with AI predictions: {str(e)}")
            return traditional_analysis

    def _analyze_prediction_consensus(self, ai_predictions: Dict) -> Dict:
        """Analyze consensus across different prediction horizons"""
        try:
            if not ai_predictions or 'error' in ai_predictions:
                return {'status': 'unavailable'}

            buy_signals = 0
            sell_signals = 0
            hold_signals = 0
            confidence_scores = []

            for horizon, prediction in ai_predictions.items():
                if isinstance(prediction, dict) and 'prediction' in prediction:
                    direction = prediction.get('direction', 'HOLD')
                    confidence = prediction.get('confidence', 0.5)

                    if direction == 'UP':
                        buy_signals += 1
                    elif direction == 'DOWN':
                        sell_signals += 1
                    else:
                        hold_signals += 1

                    confidence_scores.append(confidence)

            total_signals = buy_signals + sell_signals + hold_signals
            if total_signals == 0:
                return {'status': 'no_predictions'}

            consensus_strength = max(buy_signals, sell_signals, hold_signals) / total_signals
            avg_confidence = np.mean(confidence_scores) if confidence_scores else 0.5

            # Determine consensus direction
            if buy_signals > sell_signals and buy_signals > hold_signals:
                consensus_direction = 'BULLISH'
            elif sell_signals > buy_signals and sell_signals > hold_signals:
                consensus_direction = 'BEARISH'
            else:
                consensus_direction = 'NEUTRAL'

            return {
                'status': 'available',
                'consensus_direction': consensus_direction,
                'consensus_strength': round(consensus_strength, 3),
                'average_confidence': round(avg_confidence, 3),
                'signal_distribution': {
                    'buy': buy_signals,
                    'sell': sell_signals,
                    'hold': hold_signals
                },
                'total_predictions': total_signals,
                'high_confidence_predictions': len([c for c in confidence_scores if c >= 0.7])
            }

        except Exception as e:
            logger.error(f"Error analyzing prediction consensus: {str(e)}")
            return {'status': 'error', 'message': str(e)}

    def _validate_technical_with_ai(self, technical_analysis: Dict, ai_predictions: Dict) -> Dict:
        """Validate technical indicators against AI predictions"""
        try:
            if not ai_predictions or 'error' in ai_predictions:
                return {'status': 'unavailable'}

            validation_score = 0.5
            validation_insights = []

            # Get short-term AI prediction (1d or 5d)
            short_term_pred = None
            for horizon in ['1d', '5d']:
                if horizon in ai_predictions and isinstance(ai_predictions[horizon], dict):
                    short_term_pred = ai_predictions[horizon]
                    break

            if not short_term_pred:
                return {'status': 'no_short_term_prediction'}

            ai_direction = short_term_pred.get('direction', 'HOLD')
            ai_confidence = short_term_pred.get('confidence', 0.5)

            # Compare with technical indicators
            if 'rsi' in technical_analysis:
                rsi = technical_analysis['rsi']
                if (rsi < 30 and ai_direction == 'UP') or (rsi > 70 and ai_direction == 'DOWN'):
                    validation_score += 0.2
                    validation_insights.append(f"RSI ({rsi:.1f}) aligns with AI prediction ({ai_direction})")
                elif (30 <= rsi <= 70 and ai_direction in ['UP', 'DOWN']):
                    validation_score += 0.1
                    validation_insights.append(f"RSI ({rsi:.1f}) is neutral, supports AI prediction")

            # Compare MACD with AI prediction
            if 'macd_histogram' in technical_analysis:
                macd_hist = technical_analysis['macd_histogram']
                if (macd_hist > 0 and ai_direction == 'UP') or (macd_hist < 0 and ai_direction == 'DOWN'):
                    validation_score += 0.15
                    validation_insights.append(f"MACD histogram ({macd_hist:.4f}) supports AI prediction")

            # Compare momentum with AI prediction
            if 'momentum_5d' in technical_analysis:
                momentum = technical_analysis['momentum_5d']
                if (momentum > 0 and ai_direction == 'UP') or (momentum < 0 and ai_direction == 'DOWN'):
                    validation_score += 0.15
                    validation_insights.append(f"Momentum ({momentum:.2f}%) aligns with AI prediction")

            # Clamp validation score
            validation_score = min(1.0, max(0.0, validation_score))

            return {
                'status': 'available',
                'validation_score': round(validation_score, 3),
                'validation_level': 'high' if validation_score >= 0.8 else 'medium' if validation_score >= 0.6 else 'low',
                'ai_direction': ai_direction,
                'ai_confidence': ai_confidence,
                'validation_insights': validation_insights,
                'technical_ai_agreement': validation_score >= 0.6
            }

        except Exception as e:
            logger.error(f"Error validating technical with AI: {str(e)}")
            return {'status': 'error', 'message': str(e)}

    def _assess_ai_prediction_risk(self, ai_predictions: Dict, historical_data: pd.DataFrame) -> Dict:
        """Assess risk based on AI predictions and historical volatility"""
        try:
            if not ai_predictions or 'error' in ai_predictions:
                return {'status': 'unavailable'}

            risk_factors = []
            risk_score = 0.3  # Base risk level

            # Analyze prediction confidence consistency
            confidences = []
            for prediction in ai_predictions.values():
                if isinstance(prediction, dict) and 'confidence' in prediction:
                    confidences.append(prediction['confidence'])

            if confidences:
                confidence_std = np.std(confidences)
                if confidence_std > 0.3:
                    risk_score += 0.2
                    risk_factors.append("High variation in prediction confidence")
                elif confidence_std < 0.1:
                    risk_score -= 0.1
                    risk_factors.append("Consistent prediction confidence")

            # Check for conflicting predictions
            directions = []
            for prediction in ai_predictions.values():
                if isinstance(prediction, dict) and 'direction' in prediction:
                    directions.append(prediction['direction'])

            unique_directions = set(directions)
            if len(unique_directions) > 2:
                risk_score += 0.15
                risk_factors.append("Conflicting predictions across timeframes")

            # Analyze historical volatility
            if historical_data is not None and len(historical_data) > 20:
                returns = historical_data['close'].pct_change().dropna()
                volatility = returns.std()

                if volatility > 0.04:  # High volatility (>4% daily)
                    risk_score += 0.2
                    risk_factors.append(f"High historical volatility ({volatility:.1%})")
                elif volatility < 0.02:  # Low volatility (<2% daily)
                    risk_score -= 0.1
                    risk_factors.append(f"Low historical volatility ({volatility:.1%})")

            # Check average confidence
            if confidences:
                avg_confidence = np.mean(confidences)
                if avg_confidence < 0.6:
                    risk_score += 0.15
                    risk_factors.append(f"Low average prediction confidence ({avg_confidence:.1%})")
                elif avg_confidence > 0.8:
                    risk_score -= 0.1
                    risk_factors.append(f"High average prediction confidence ({avg_confidence:.1%})")

            # Clamp risk score
            risk_score = min(1.0, max(0.0, risk_score))

            return {
                'status': 'available',
                'risk_score': round(risk_score, 3),
                'risk_level': 'high' if risk_score >= 0.7 else 'medium' if risk_score >= 0.4 else 'low',
                'risk_factors': risk_factors,
                'average_confidence': round(np.mean(confidences), 3) if confidences else None,
                'confidence_consistency': round(1 - (np.std(confidences) if confidences else 0), 3),
                'prediction_count': len([p for p in ai_predictions.values() if isinstance(p, dict)])
            }

        except Exception as e:
            logger.error(f"Error assessing AI prediction risk: {str(e)}")
            return {'status': 'error', 'message': str(e)}

    def _analyze_confidence_trends(self, ai_predictions: Dict) -> Dict:
        """Analyze confidence trends across different time horizons"""
        try:
            if not ai_predictions or 'error' in ai_predictions:
                return {'status': 'unavailable'}

            # Order predictions by time horizon
            horizon_order = ['1d', '5d', '10d', '1m']
            trend_data = []

            for horizon in horizon_order:
                if horizon in ai_predictions and isinstance(ai_predictions[horizon], dict):
                    prediction = ai_predictions[horizon]
                    trend_data.append({
                        'horizon': horizon,
                        'confidence': prediction.get('confidence', 0.5),
                        'direction': prediction.get('direction', 'HOLD'),
                        'probability': prediction.get('probability', 0.5)
                    })

            if len(trend_data) < 2:
                return {'status': 'insufficient_data'}

            # Analyze confidence trend
            confidences = [d['confidence'] for d in trend_data]
            confidence_trend = 'stable'
            if len(confidences) >= 3:
                if all(confidences[i] <= confidences[i+1] for i in range(len(confidences)-1)):
                    confidence_trend = 'increasing'
                elif all(confidences[i] >= confidences[i+1] for i in range(len(confidences)-1)):
                    confidence_trend = 'decreasing'

            # Analyze direction consistency
            directions = [d['direction'] for d in trend_data]
            direction_consistency = len(set(directions)) == 1

            return {
                'status': 'available',
                'confidence_trend': confidence_trend,
                'direction_consistency': direction_consistency,
                'trend_data': trend_data,
                'average_confidence': round(np.mean(confidences), 3),
                'confidence_range': {
                    'min': round(min(confidences), 3),
                    'max': round(max(confidences), 3)
                },
                'dominant_direction': max(set(directions), key=directions.count) if directions else 'HOLD'
            }

        except Exception as e:
            logger.error(f"Error analyzing confidence trends: {str(e)}")
            return {'status': 'error', 'message': str(e)}

    def _generate_ai_insights(self, recommendation: Dict, ai_predictions: Dict) -> Dict:
        """Generate AI-specific insights for recommendations"""
        try:
            if not ai_predictions or 'error' in ai_predictions:
                return {'status': 'unavailable'}

            insights = []

            # Analyze short-term vs long-term prediction alignment
            short_term = ai_predictions.get('1d') or ai_predictions.get('5d')
            long_term = ai_predictions.get('1m') or ai_predictions.get('10d')

            if short_term and long_term:
                short_dir = short_term.get('direction', 'HOLD')
                long_dir = long_term.get('direction', 'HOLD')

                if short_dir == long_dir and short_dir != 'HOLD':
                    insights.append(f"Strong {short_dir.lower()} consensus across all timeframes")
                elif short_dir != long_dir:
                    insights.append(f"Mixed signals: Short-term {short_dir.lower()}, Long-term {long_dir.lower()}")

            # Check confidence levels
            high_conf_predictions = [h for h, p in ai_predictions.items()
                                   if isinstance(p, dict) and p.get('confidence', 0) >= 0.7]

            if high_conf_predictions:
                insights.append(f"High confidence ({len(high_conf_predictions)} predictions >= 70%)")
            else:
                insights.append("Moderate to low confidence across predictions")

            # Risk assessment
            risk_assessment = self._assess_ai_prediction_risk(ai_predictions, None)
            if risk_assessment.get('status') == 'available':
                risk_level = risk_assessment['risk_level']
                insights.append(f"AI risk assessment: {risk_level} risk level")

            return {
                'status': 'available',
                'insights': insights,
                'prediction_summary': f"{len(ai_predictions)} AI predictions analyzed",
                'key_factors': self._extract_key_ai_factors(ai_predictions)
            }

        except Exception as e:
            logger.error(f"Error generating AI insights: {str(e)}")
            return {'status': 'error', 'message': str(e)}

    def _extract_key_ai_factors(self, ai_predictions: Dict) -> List[str]:
        """Extract key factors from AI predictions"""
        factors = []

        try:
            # Find highest confidence prediction
            best_prediction = None
            best_confidence = 0

            for prediction in ai_predictions.values():
                if isinstance(prediction, dict):
                    confidence = prediction.get('confidence', 0)
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_prediction = prediction

            if best_prediction:
                direction = best_prediction.get('direction', 'HOLD')
                horizon = best_prediction.get('horizon', 'unknown')
                factors.append(f"Strongest signal: {direction} for {horizon} horizon ({best_confidence:.1%} confidence)")

            # Check for consensus
            consensus = self._analyze_prediction_consensus(ai_predictions)
            if consensus.get('status') == 'available':
                consensus_strength = consensus.get('consensus_strength', 0)
                if consensus_strength >= 0.8:
                    factors.append("High consensus strength across timeframes")
                elif consensus_strength <= 0.4:
                    factors.append("Low consensus - conflicting signals")

        except Exception as e:
            logger.error(f"Error extracting AI factors: {str(e)}")

        return factors

    def _calculate_enhanced_confidence(self, traditional_analysis: Dict, ai_predictions: Dict) -> float:
        """Calculate enhanced confidence combining traditional and AI analysis"""
        try:
            base_confidence = traditional_analysis.get('ai_confidence', 0.5)

            if not ai_predictions or 'error' in ai_predictions:
                return base_confidence

            # Get AI prediction consensus strength
            consensus = self._analyze_prediction_consensus(ai_predictions)
            if consensus.get('status') == 'available':
                consensus_strength = consensus.get('consensus_strength', 0.5)
                avg_confidence = consensus.get('average_confidence', 0.5)

                # Combine confidences
                enhanced_confidence = (base_confidence + avg_confidence) / 2

                # Boost if consensus is strong
                if consensus_strength >= 0.8:
                    enhanced_confidence += 0.1

                # Reduce if consensus is weak
                if consensus_strength <= 0.4:
                    enhanced_confidence -= 0.1

                return round(min(1.0, max(0.0, enhanced_confidence)), 3)

            return base_confidence

        except Exception as e:
            logger.error(f"Error calculating enhanced confidence: {str(e)}")
            return 0.5

    def _generate_ai_powered_recommendation(self, traditional_analysis: Dict, ai_predictions: Dict) -> Dict:
        """Generate AI-powered trading recommendation"""
        try:
            # Start with traditional recommendation
            base_recommendation = traditional_analysis.get('recommendation', {})
            base_signal = base_recommendation.get('signal', 'HOLD')
            base_confidence = base_recommendation.get('confidence', 0.5)

            if not ai_predictions or 'error' in ai_predictions:
                return {
                    'signal': base_signal,
                    'confidence': base_confidence,
                    'method': 'traditional_only',
                    'rationale': base_recommendation.get('rationale', 'Traditional analysis only')
                }

            # Get AI consensus
            consensus = self._analyze_prediction_consensus(ai_predictions)
            if consensus.get('status') != 'available':
                return {
                    'signal': base_signal,
                    'confidence': base_confidence,
                    'method': 'traditional_with_ai_error',
                    'rationale': f"Traditional analysis: {base_recommendation.get('rationale', '')}. AI predictions unavailable."
                }

            ai_direction = consensus.get('consensus_direction', 'NEUTRAL')
            consensus_strength = consensus.get('consensus_strength', 0.5)

            # Convert AI direction to signal
            ai_signal_map = {'BULLISH': 'BUY', 'BEARISH': 'SELL', 'NEUTRAL': 'HOLD'}
            ai_signal = ai_signal_map.get(ai_direction, 'HOLD')

            # Combine traditional and AI signals
            if base_signal == ai_signal:
                # Agreement - boost confidence
                final_signal = base_signal
                final_confidence = min(1.0, base_confidence + 0.15)
                rationale = f"Traditional and AI analysis agree on {base_signal}. {base_recommendation.get('rationale', '')}"
            else:
                # Disagreement - use higher confidence source
                if consensus_strength >= 0.7 and base_confidence < 0.7:
                    final_signal = ai_signal
                    final_confidence = consensus_strength
                    rationale = f"AI consensus ({consensus_strength:.1%}) overrides traditional analysis due to strong agreement."
                elif base_confidence >= 0.7:
                    final_signal = base_signal
                    final_confidence = base_confidence
                    rationale = f"Traditional analysis ({base_confidence:.1%}) maintained due to high confidence, despite AI suggesting {ai_signal}."
                else:
                    # Both low confidence - be conservative
                    final_signal = 'HOLD'
                    final_confidence = max(base_confidence, consensus_strength)
                    rationale = f"Conflicting signals (Traditional: {base_signal}, AI: {ai_signal}) - HOLD recommended for safety."

            return {
                'signal': final_signal,
                'confidence': round(final_confidence, 3),
                'method': 'ai_enhanced',
                'traditional_signal': base_signal,
                'ai_signal': ai_signal,
                'ai_consensus_strength': consensus_strength,
                'rationale': rationale,
                'agreement_level': 'high' if base_signal == ai_signal else 'low',
                'enhancement_factors': [
                    f"AI consensus: {ai_direction} ({consensus_strength:.1%})",
                    f"Traditional analysis: {base_signal} ({base_confidence:.1%})"
                ]
            }

        except Exception as e:
            logger.error(f"Error generating AI-powered recommendation: {str(e)}")
            return {
                'signal': 'HOLD',
                'confidence': 0.3,
                'method': 'error_fallback',
                'rationale': f'Error in AI analysis: {str(e)}'
            }

# Global instance
technical_processor = TechnicalAnalysisProcessor()

def analyze_stock_with_technical_data(ticker: str, current_data: Dict[str, Any]) -> Dict[str, Any]:
    """Convenience function for stock analysis"""
    return technical_processor.analyze_stock(ticker, current_data)

def initialize_technical_processor() -> bool:
    """Initialize the technical processor"""
    return technical_processor.load_dataset() and technical_processor.train_model()

def analyze_stock_with_ai_predictions(ticker: str) -> Dict[str, Any]:
    """Convenience function for AI-powered stock analysis"""
    return technical_processor.analyze_stock_with_ai_predictions(ticker)