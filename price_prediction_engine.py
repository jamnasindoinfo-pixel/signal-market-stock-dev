"""
AI Stock Price Prediction Engine
=================================

Advanced neural network-based prediction system for Indonesian stock market prices.
Implements LSTM/GRU models for multi-horizon price direction forecasting.

Features:
- Multi-timeframe predictions (1-day to 1-month)
- Directional prediction with confidence scores
- Ensemble methods for improved accuracy
- Real-time prediction capabilities
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential, Model
    from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, Input, Attention
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("TensorFlow not available. Using mock predictions for development.")
    # Define mock types for type hints when TensorFlow is not available
    Model = object

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PricePredictionEngine:
    """
    Advanced AI engine for stock price prediction using deep learning.
    """

    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize the prediction engine.

        Args:
            config: Configuration dictionary for model parameters
        """
        self.config = config or self._get_default_config()
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        self.target_column = 'close'
        self.is_trained = False

        # Prediction horizons in days
        self.horizons = {
            '1d': 1,
            '5d': 5,
            '10d': 10,
            '1m': 30
        }

        logger.info("Price Prediction Engine initialized")

    def _get_default_config(self) -> Dict:
        """Get default configuration for the prediction engine."""
        return {
            'sequence_length': 60,  # Use last 60 days of data
            'lstm_units': [128, 64, 32],
            'dropout_rate': 0.2,
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'validation_split': 0.2,
            'early_stopping_patience': 10,
            'use_ensemble': True,
            'confidence_threshold': 0.6
        }

    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare technical indicators and features for prediction.

        Args:
            data: Historical OHLCV data

        Returns:
            Enhanced DataFrame with technical indicators
        """
        df = data.copy()

        # Price-based features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

        # Moving averages
        for period in [5, 10, 20, 50]:
            df[f'ma_{period}'] = df['close'].rolling(period).mean()
            df[f'price_to_ma_{period}'] = df['close'] / df[f'ma_{period}']

        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))

        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']

        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        bb_std = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

        # Volume features
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']

        # Volatility
        df['volatility'] = df['returns'].rolling(20).std()

        # Price momentum
        for period in [1, 3, 5, 10]:
            df[f'momentum_{period}'] = df['close'].pct_change(period)

        # Drop NaN values
        df = df.dropna()

        # Store feature columns
        feature_cols = [col for col in df.columns if col not in ['date', 'open', 'high', 'low', 'close']]
        self.feature_columns = feature_cols

        logger.info(f"Prepared {len(feature_cols)} features for prediction")
        return df

    def create_sequences(self, data: np.array, horizon: int) -> Tuple[np.array, np.array]:
        """
        Create sequences for time series prediction.

        Args:
            data: Feature data
            horizon: Prediction horizon in days

        Returns:
            Tuple of (X_sequences, y_targets)
        """
        X, y = [], []

        for i in range(len(data) - self.config['sequence_length'] - horizon):
            # Input sequence
            X.append(data[i:(i + self.config['sequence_length'])])

            # Target: future price direction (1 for up, 0 for down)
            current_price = data[i + self.config['sequence_length'] - 1, 0]  # Close price
            future_price = data[i + self.config['sequence_length'] + horizon - 1, 0]

            direction = 1 if future_price > current_price else 0
            y.append(direction)

        return np.array(X), np.array(y)

    def build_lstm_model(self, input_shape: Tuple) -> Model:
        """
        Build LSTM model for price prediction.

        Args:
            input_shape: Shape of input data

        Returns:
            Compiled Keras model
        """
        if not TF_AVAILABLE:
            return None

        model = Sequential([
            LSTM(self.config['lstm_units'][0],
                 return_sequences=True,
                 input_shape=input_shape),
            Dropout(self.config['dropout_rate']),

            LSTM(self.config['lstm_units'][1],
                 return_sequences=True),
            Dropout(self.config['dropout_rate']),

            LSTM(self.config['lstm_units'][2],
                 return_sequences=False),
            Dropout(self.config['dropout_rate']),

            Dense(32, activation='relu'),
            Dropout(self.config['dropout_rate']),

            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=self.config['learning_rate']),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def build_gru_model(self, input_shape: Tuple) -> Model:
        """
        Build GRU model for price prediction.

        Args:
            input_shape: Shape of input data

        Returns:
            Compiled Keras model
        """
        if not TF_AVAILABLE:
            return None

        model = Sequential([
            GRU(self.config['lstm_units'][0],
                return_sequences=True,
                input_shape=input_shape),
            Dropout(self.config['dropout_rate']),

            GRU(self.config['lstm_units'][1],
                return_sequences=True),
            Dropout(self.config['dropout_rate']),

            GRU(self.config['lstm_units'][2],
                return_sequences=False),
            Dropout(self.config['dropout_rate']),

            Dense(32, activation='relu'),
            Dropout(self.config['dropout_rate']),

            Dense(1, activation='sigmoid')
        ])

        model.compile(
            optimizer=Adam(learning_rate=self.config['learning_rate']),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        return model

    def train_models(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Train prediction models for all horizons.

        Args:
            data: Historical stock data

        Returns:
            Training results and metrics
        """
        logger.info("Starting model training...")

        # Prepare features
        df = self.prepare_features(data)

        # Select features for training
        feature_data = df[['close'] + self.feature_columns].values

        training_results = {}

        for horizon_name, horizon_days in self.horizons.items():
            logger.info(f"Training model for {horizon_name} horizon...")

            # Create sequences
            X, y = self.create_sequences(feature_data, horizon_days)

            if len(X) == 0:
                logger.warning(f"Insufficient data for {horizon_name} horizon")
                continue

            # Split data
            split_idx = int(len(X) * (1 - self.config['validation_split']))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]

            # Scale features
            scaler = MinMaxScaler()
            X_train_scaled = scaler.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
            X_test_scaled = scaler.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)

            # Store scaler
            self.scalers[horizon_name] = scaler

            if TF_AVAILABLE:
                # Build and train LSTM model
                lstm_model = self.build_lstm_model((X_train.shape[1], X_train.shape[2]))

                # Callbacks
                early_stopping = EarlyStopping(
                    monitor='val_loss',
                    patience=self.config['early_stopping_patience'],
                    restore_best_weights=True
                )

                reduce_lr = ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=5,
                    min_lr=0.00001
                )

                # Train model
                history = lstm_model.fit(
                    X_train_scaled, y_train,
                    batch_size=self.config['batch_size'],
                    epochs=self.config['epochs'],
                    validation_split=0.2,
                    callbacks=[early_stopping, reduce_lr],
                    verbose=0
                )

                # Evaluate model
                y_pred_proba = lstm_model.predict(X_test_scaled, verbose=0)
                y_pred = (y_pred_proba > 0.5).astype(int).flatten()

                accuracy = accuracy_score(y_test, y_pred)

                # Store model
                self.models[f'{horizon_name}_lstm'] = lstm_model

                training_results[f'{horizon_name}_lstm'] = {
                    'accuracy': accuracy,
                    'samples': len(X_train),
                    'validation_samples': len(X_test),
                    'history': history.history if hasattr(history, 'history') else None
                }

                logger.info(f"LSTM {horizon_name} accuracy: {accuracy:.3f}")

            # Train Random Forest as backup/ensemble model
            rf_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )

            # Flatten sequences for Random Forest
            X_train_flat = X_train.reshape(X_train.shape[0], -1)
            X_test_flat = X_test.reshape(X_test.shape[0], -1)

            rf_model.fit(X_train_flat, y_train)
            rf_pred = rf_model.predict(X_test_flat)
            rf_accuracy = accuracy_score(y_test, rf_pred)

            self.models[f'{horizon_name}_rf'] = rf_model
            training_results[f'{horizon_name}_rf'] = {
                'accuracy': rf_accuracy,
                'samples': len(X_train),
                'validation_samples': len(X_test)
            }

            logger.info(f"RF {horizon_name} accuracy: {rf_accuracy:.3f}")

        self.is_trained = True
        logger.info("Model training completed")

        return training_results

    def predict(self, data: pd.DataFrame, horizon: str = '1d') -> Dict[str, Any]:
        """
        Predict price direction for given horizon.

        Args:
            data: Recent stock data (at least sequence_length days)
            horizon: Prediction horizon ('1d', '5d', '10d', '1m')

        Returns:
            Prediction results with confidence scores
        """
        if not self.is_trained:
            logger.warning("Models not trained yet. Using mock predictions.")
            return self._mock_prediction(horizon)

        if horizon not in self.horizons:
            raise ValueError(f"Invalid horizon: {horizon}. Available: {list(self.horizons.keys())}")

        # Prepare features
        df = self.prepare_features(data)

        if len(df) < self.config['sequence_length']:
            raise ValueError(f"Insufficient data. Need {self.config['sequence_length']} days, got {len(df)}")

        # Get recent data for prediction
        recent_data = df[['close'] + self.feature_columns].values
        recent_data = recent_data[-self.config['sequence_length']:]

        # Prepare input
        if f'{horizon}_lstm' in self.models and TF_AVAILABLE:
            scaler = self.scalers[horizon]
            X_scaled = scaler.transform(recent_data.reshape(1, -1)).reshape(1, recent_data.shape[0], recent_data.shape[1])

            # Get LSTM prediction
            lstm_model = self.models[f'{horizon}_lstm']
            lstm_proba = lstm_model.predict(X_scaled, verbose=0)[0][0]
            lstm_pred = int(lstm_proba > 0.5)
        else:
            lstm_pred = 0
            lstm_proba = 0.5

        # Get Random Forest prediction
        if f'{horizon}_rf' in self.models:
            rf_model = self.models[f'{horizon}_rf']
            X_flat = recent_data.reshape(1, -1)
            rf_proba = rf_model.predict_proba(X_flat)[0][1]
            rf_pred = int(rf_proba > 0.5)
        else:
            rf_pred = 0
            rf_proba = 0.5

        # Ensemble prediction
        if self.config['use_ensemble'] and TF_AVAILABLE:
            ensemble_proba = (lstm_proba + rf_proba) / 2
            ensemble_pred = int(ensemble_proba > 0.5)
        else:
            ensemble_pred = lstm_pred if TF_AVAILABLE else rf_pred
            ensemble_proba = lstm_proba if TF_AVAILABLE else rf_proba

        # Calculate confidence
        confidence = abs(ensemble_proba - 0.5) * 2  # Convert to 0-1 scale

        return {
            'horizon': horizon,
            'prediction': ensemble_pred,  # 1 for up, 0 for down
            'direction': 'UP' if ensemble_pred == 1 else 'DOWN',
            'confidence': confidence,
            'probability': float(ensemble_proba),
            'lstm_prediction': lstm_pred,
            'lstm_probability': float(lstm_proba),
            'rf_prediction': rf_pred,
            'rf_probability': float(rf_proba),
            'current_price': float(df['close'].iloc[-1]),
            'prediction_date': (datetime.now() + timedelta(days=self.horizons[horizon])).strftime('%Y-%m-%d'),
            'model_type': 'ensemble' if self.config['use_ensemble'] else 'single',
            'data_points': len(df),
            'is_high_confidence': confidence >= self.config['confidence_threshold']
        }

    def predict_all_horizons(self, data: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """
        Predict for all available horizons.

        Args:
            data: Recent stock data

        Returns:
            Dictionary of predictions for all horizons
        """
        results = {}

        for horizon in self.horizons.keys():
            try:
                results[horizon] = self.predict(data, horizon)
            except Exception as e:
                logger.error(f"Error predicting for {horizon}: {str(e)}")
                results[horizon] = {'error': str(e)}

        return results

    def _mock_prediction(self, horizon: str, ticker: str = None) -> Dict[str, Any]:
        """
        Generate deterministic mock prediction for development/testing.

        Args:
            horizon: Prediction horizon
            ticker: Stock ticker symbol for uniqueness

        Returns:
            Mock prediction results
        """
        from datetime import datetime
        import hashlib

        # Generate deterministic prediction based on ticker, horizon and date
        date_str = datetime.now().strftime('%Y-%m-%d')
        ticker_str = ticker or "DEFAULT"
        seed_str = f"{ticker_str}_{horizon}_{date_str}_ai_trading"
        hash_obj = hashlib.md5(seed_str.encode())
        hash_int = int(hash_obj.hexdigest()[:8], 16)

        # Use hash to generate deterministic values
        mock_pred = (hash_int % 2)  # 0 or 1
        mock_confidence = 0.6 + (hash_int % 100) / 333.33  # 0.6 to 0.9
        mock_confidence = min(0.9, max(0.6, mock_confidence))
        mock_proba = mock_confidence if mock_pred == 1 else (1 - mock_confidence)

        return {
            'horizon': horizon,
            'prediction': mock_pred,
            'direction': 'UP' if mock_pred == 1 else 'DOWN',
            'confidence': mock_confidence,
            'probability': mock_proba,
            'lstm_prediction': mock_pred,
            'lstm_probability': mock_proba,
            'rf_prediction': mock_pred,
            'rf_probability': mock_proba,
            'current_price': 100.0,  # Mock price
            'prediction_date': (datetime.now() + timedelta(days=self.horizons[horizon])).strftime('%Y-%m-%d'),
            'model_type': 'mock',
            'data_points': 60,
            'is_high_confidence': mock_confidence >= self.config['confidence_threshold'],
            'note': 'Mock prediction - models not trained yet'
        }

    def save_models(self, filepath: str):
        """
        Save trained models to disk.

        Args:
            filepath: Base filepath for saving models
        """
        if not self.is_trained:
            logger.warning("No trained models to save")
            return

        # Save Random Forest models
        for name, model in self.models.items():
            if 'rf' in name:
                joblib.dump(model, f"{filepath}_{name}.joblib")

        # Save LSTM models
        if TF_AVAILABLE:
            for name, model in self.models.items():
                if 'lstm' in name:
                    model.save(f"{filepath}_{name}.h5")

        # Save scalers
        joblib.dump(self.scalers, f"{filepath}_scalers.joblib")

        # Save configuration
        joblib.dump(self.config, f"{filepath}_config.joblib")
        joblib.dump(self.feature_columns, f"{filepath}_features.joblib")

        logger.info(f"Models saved to {filepath}")

    def load_models(self, filepath: str):
        """
        Load trained models from disk.

        Args:
            filepath: Base filepath for loading models
        """
        try:
            # Load configuration
            self.config = joblib.load(f"{filepath}_config.joblib")
            self.feature_columns = joblib.load(f"{filepath}_features.joblib")

            # Load scalers
            self.scalers = joblib.load(f"{filepath}_scalers.joblib")

            # Load Random Forest models
            for horizon in self.horizons.keys():
                try:
                    rf_model = joblib.load(f"{filepath}_{horizon}_rf.joblib")
                    self.models[f'{horizon}_rf'] = rf_model
                except FileNotFoundError:
                    pass

            # Load LSTM models
            if TF_AVAILABLE:
                for horizon in self.horizons.keys():
                    try:
                        lstm_model = tf.keras.models.load_model(f"{filepath}_{horizon}_lstm.h5")
                        self.models[f'{horizon}_lstm'] = lstm_model
                    except FileNotFoundError:
                        pass

            self.is_trained = True
            logger.info(f"Models loaded from {filepath}")

        except Exception as e:
            logger.error(f"Error loading models: {str(e)}")
            self.is_trained = False

    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about trained models.

        Returns:
            Model information and status
        """
        return {
            'is_trained': self.is_trained,
            'available_models': list(self.models.keys()),
            'supported_horizons': list(self.horizons.keys()),
            'feature_count': len(self.feature_columns),
            'sequence_length': self.config['sequence_length'],
            'tensorflow_available': TF_AVAILABLE,
            'confidence_threshold': self.config['confidence_threshold'],
            'use_ensemble': self.config['use_ensemble']
        }


# Singleton instance for application-wide use
prediction_engine = PricePredictionEngine()