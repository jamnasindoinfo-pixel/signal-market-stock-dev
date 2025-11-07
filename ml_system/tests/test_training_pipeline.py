"""
Test Training Pipeline - TDD Approach

Tests for the enhanced model training pipeline including:
- Data loading for Indonesian stocks
- Label creation based on future returns
- Model training with MLPredictorV2
- Metrics calculation and validation
"""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
from datetime import datetime, timedelta
import yfinance as yf

# Import the training pipeline (to be created)
from ml_system.training.train_enhanced_models import ModelTrainer


class TestModelTrainer:
    """Test cases for ModelTrainer class"""

    @pytest.fixture
    def trainer(self):
        """Create ModelTrainer instance for testing"""
        return ModelTrainer()

    @pytest.fixture
    def sample_stock_data(self):
        """Create sample stock data for testing"""
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        n_days = len(dates)

        # Generate realistic price data
        np.random.seed(42)
        base_price = 1000
        returns = np.random.normal(0.001, 0.02, n_days)
        prices = [base_price]

        for ret in returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(max(new_price, 1))  # Ensure positive prices

        # Create OHLCV data
        data = pd.DataFrame({
            'Open': prices,
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, n_days)
        }, index=dates)

        return data

    def test_trainer_initialization(self, trainer):
        """Test ModelTrainer initialization"""
        assert trainer is not None
        assert hasattr(trainer, 'predictor')
        assert hasattr(trainer, 'indonesian_stocks')
        assert isinstance(trainer.indonesian_stocks, list)
        assert len(trainer.indonesian_stocks) > 0

    @patch('yfinance.download')
    def test_load_stock_data_success(self, mock_download, trainer, sample_stock_data):
        """Test successful stock data loading"""
        # Mock yfinance download
        mock_download.return_value = sample_stock_data

        # Test data loading
        symbol = 'BBCA.JK'
        data = trainer.load_stock_data(symbol, period='1y')

        assert isinstance(data, pd.DataFrame)
        assert not data.empty
        assert 'Open' in data.columns
        assert 'High' in data.columns
        assert 'Low' in data.columns
        assert 'Close' in data.columns
        assert 'Volume' in data.columns
        mock_download.assert_called_once_with(symbol, period='1y', progress=False)

    @patch('yfinance.download')
    def test_load_stock_data_failure(self, mock_download, trainer):
        """Test handling of data loading failure"""
        # Mock empty return
        mock_download.return_value = pd.DataFrame()

        symbol = 'INVALID.JK'
        data = trainer.load_stock_data(symbol, period='1y')

        assert data.empty

    def test_create_trading_labels_buy_signals(self, trainer):
        """Test label creation for BUY signals"""
        # Create sample data with upward trend
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        prices = [100, 102, 104, 103, 105, 108, 110, 112, 111, 115]  # Generally increasing

        data = pd.DataFrame({
            'Close': prices
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=5, buy_threshold=0.02, sell_threshold=-0.02)

        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        assert all(label in [0, 1, 2] for label in labels)  # 0=BUY, 1=SELL, 2=WAIT

    def test_create_trading_labels_sell_signals(self, trainer):
        """Test label creation for SELL signals"""
        # Create sample data with downward trend
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        prices = [100, 98, 96, 97, 95, 92, 90, 88, 89, 85]  # Generally decreasing

        data = pd.DataFrame({
            'Close': prices
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=5, buy_threshold=0.02, sell_threshold=-0.02)

        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        assert all(label in [0, 1, 2] for label in labels)

    def test_create_trading_labels_wait_signals(self, trainer):
        """Test label creation for WAIT signals"""
        # Create sample data with sideways trend
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        prices = [100, 101, 99, 100, 101, 99, 100, 101, 99, 100]  # Sideways movement

        data = pd.DataFrame({
            'Close': prices
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=5, buy_threshold=0.05, sell_threshold=-0.05)

        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        assert all(label in [0, 1, 2] for label in labels)

    def test_create_trading_labels_insufficient_data(self, trainer):
        """Test label creation with insufficient data"""
        dates = pd.date_range(start='2023-01-01', periods=3, freq='D')
        data = pd.DataFrame({
            'Close': [100, 101, 102]
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=5)

        # Should return empty series when insufficient data
        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        assert all(label == 2 for label in labels)  # All WAIT due to insufficient data

    def test_calculate_metrics_basic(self, trainer):
        """Test basic metrics calculation"""
        y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 2, 2, 0])

        metrics = trainer.calculate_metrics(y_true, y_pred)

        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'confusion_matrix' in metrics
        assert 'classification_report' in metrics

        # Check metric ranges
        assert 0 <= metrics['accuracy'] <= 1
        assert isinstance(metrics['precision'], dict)
        assert isinstance(metrics['recall'], dict)
        assert isinstance(metrics['f1_score'], dict)

    def test_calculate_metrics_perfect_prediction(self, trainer):
        """Test metrics calculation with perfect predictions"""
        y_true = np.array([0, 1, 2, 0, 1, 2])
        y_pred = np.array([0, 1, 2, 0, 1, 2])

        metrics = trainer.calculate_metrics(y_true, y_pred)

        assert metrics['accuracy'] == 1.0
        assert all(score == 1.0 for score in metrics['precision'].values())
        assert all(score == 1.0 for score in metrics['recall'].values())
        assert all(score == 1.0 for score in metrics['f1_score'].values())

    def test_calculate_metrics_zero_division_handling(self, trainer):
        """Test metrics calculation handles edge cases"""
        y_true = np.array([0, 0, 0, 0])  # All class 0
        y_pred = np.array([1, 1, 1, 1])  # All predicted as class 1

        metrics = trainer.calculate_metrics(y_true, y_pred)

        # Should not raise ZeroDivisionError
        assert isinstance(metrics, dict)
        assert 'accuracy' in metrics
        assert metrics['accuracy'] == 0.0  # No correct predictions

    @patch('yfinance.download')
    @patch.object(ModelTrainer, 'create_trading_labels')
    def test_train_single_stock(self, mock_labels, mock_download, trainer, sample_stock_data):
        """Test training on a single stock"""
        # Mock dependencies
        mock_download.return_value = sample_stock_data
        mock_labels.return_value = pd.Series([0, 1, 2] * 100, index=sample_stock_data.index[:300])

        # Mock the predictor train_models method
        trainer.predictor.train_models = Mock(return_value={
            'train_accuracy': 0.75,
            'validation_accuracy': 0.72,
            'feature_count': 37
        })

        # Test training
        symbol = 'BBCA.JK'
        result = trainer.train_single_stock(symbol)

        assert isinstance(result, dict)
        assert 'symbol' in result
        assert 'training_samples' in result
        assert 'validation_accuracy' in result
        assert 'feature_count' in result
        assert result['symbol'] == symbol
        assert result['training_samples'] > 0

    def test_train_single_stock_insufficient_data(self, trainer):
        """Test training with insufficient data"""
        # Mock empty data
        trainer.load_stock_data = Mock(return_value=pd.DataFrame())

        symbol = 'INVALID.JK'
        result = trainer.train_single_stock(symbol)

        assert isinstance(result, dict)
        assert 'error' in result
        assert result['training_samples'] == 0

    def test_validate_trained_model(self, trainer):
        """Test model validation with test data"""
        # Mock test data
        test_data = pd.DataFrame({
            'Open': [100] * 50,
            'High': [105] * 50,
            'Low': [95] * 50,
            'Close': [100] * 50,
            'Volume': [1000000] * 50
        })

        # Mock predictor
        trainer.predictor.is_trained = Mock(return_value=True)
        trainer.predictor.predict_signal = Mock(return_value={
            'signal': 'BUY',
            'confidence': 0.75,
            'success': True
        })

        # Test validation
        symbol = 'BBCA.JK'
        result = trainer.validate_trained_model(symbol, test_data)

        assert isinstance(result, dict)
        assert 'symbol' in result
        assert 'validation_samples' in result
        assert 'avg_confidence' in result
        assert result['symbol'] == symbol
        assert result['validation_samples'] == 50

    def test_validate_trained_model_not_trained(self, trainer):
        """Test validation when model is not trained"""
        # Mock predictor
        trainer.predictor.is_trained = Mock(return_value=False)

        test_data = pd.DataFrame()
        symbol = 'BBCA.JK'

        result = trainer.validate_trained_model(symbol, test_data)

        assert isinstance(result, dict)
        assert 'error' in result
        assert 'not trained' in result['error'].lower()

    @patch('yfinance.download')
    def test_train_multiple_stocks(self, mock_download, trainer):
        """Test training on multiple stocks"""
        # Mock stock data for multiple symbols
        sample_data = pd.DataFrame({
            'Open': [100] * 100,
            'High': [105] * 100,
            'Low': [95] * 100,
            'Close': [100] * 100,
            'Volume': [1000000] * 100
        })

        mock_download.return_value = sample_data

        # Mock training methods
        trainer.train_single_stock = Mock(side_effect=[
            {'symbol': 'BBCA.JK', 'validation_accuracy': 0.75, 'training_samples': 80},
            {'symbol': 'TLKM.JK', 'validation_accuracy': 0.72, 'training_samples': 78}
        ])

        # Test training on multiple stocks
        symbols = ['BBCA.JK', 'TLKM.JK']
        results = trainer.train_multiple_stocks(symbols)

        assert isinstance(results, list)
        assert len(results) == 2
        assert all('symbol' in result for result in results)
        assert all('validation_accuracy' in result for result in results)

    def test_save_training_results(self, trainer):
        """Test saving training results"""
        # Create temporary directory for testing
        with tempfile.TemporaryDirectory() as temp_dir:
            # Sample training results
            results = [
                {
                    'symbol': 'BBCA.JK',
                    'validation_accuracy': 0.75,
                    'training_samples': 80,
                    'feature_count': 37,
                    'training_date': '2024-01-01'
                },
                {
                    'symbol': 'TLKM.JK',
                    'validation_accuracy': 0.72,
                    'training_samples': 78,
                    'feature_count': 37,
                    'training_date': '2024-01-01'
                }
            ]

            # Test saving
            output_path = os.path.join(temp_dir, 'training_results.json')
            trainer.save_training_results(results, output_path)

            # Verify file was created
            assert os.path.exists(output_path)

            # Load and verify content
            import json
            with open(output_path, 'r') as f:
                saved_results = json.load(f)

            assert len(saved_results) == 2
            assert saved_results[0]['symbol'] == 'BBCA.JK'
            assert saved_results[0]['validation_accuracy'] == 0.75

    def test_indonesian_stocks_list(self, trainer):
        """Test Indonesian stocks list is not empty"""
        assert isinstance(trainer.indonesian_stocks, list)
        assert len(trainer.indonesian_stocks) > 0

        # Check format (should have .JK suffix)
        for stock in trainer.indonesian_stocks[:5]:  # Check first 5
            assert isinstance(stock, str)
            assert stock.endswith('.JK')

    def test_training_pipeline_integration(self, trainer):
        """Test complete training pipeline integration"""
        # This is a high-level integration test
        # Mock all external dependencies

        # Mock data loading
        trainer.load_stock_data = Mock(return_value=pd.DataFrame({
            'Open': [100] * 200,
            'High': [105] * 200,
            'Low': [95] * 200,
            'Close': [100] * 200,
            'Volume': [1000000] * 200
        }))

        # Mock label creation
        trainer.create_trading_labels = Mock(return_value=pd.Series(
            [0, 1, 2] * 66 + [0, 1],  # 200 labels
            index=pd.date_range('2023-01-01', periods=200, freq='D')
        ))

        # Mock predictor training
        trainer.predictor.train_models = Mock(return_value={
            'train_accuracy': 0.80,
            'validation_accuracy': 0.75,
            'feature_count': 37
        })

        # Test complete training
        symbol = 'BBCA.JK'
        result = trainer.train_single_stock(symbol)

        # Verify integration
        assert trainer.load_stock_data.called
        assert trainer.create_trading_labels.called
        assert trainer.predictor.train_models.called
        assert result['symbol'] == symbol
        assert result['validation_accuracy'] == 0.75


class TestTrainingPipelineEdgeCases:
    """Test edge cases and error handling"""

    @pytest.fixture
    def trainer(self):
        return ModelTrainer()

    def test_empty_data_handling(self, trainer):
        """Test handling of empty data"""
        empty_data = pd.DataFrame()
        labels = trainer.create_trading_labels(empty_data)

        assert isinstance(labels, pd.Series)
        assert len(labels) == 0

    def test_single_row_data(self, trainer):
        """Test handling of single row data"""
        single_row_data = pd.DataFrame({
            'Close': [100]
        }, index=[pd.Timestamp('2023-01-01')])

        labels = trainer.create_trading_labels(single_row_data)

        assert isinstance(labels, pd.Series)
        assert len(labels) == 1
        assert labels.iloc[0] == 2  # WAIT due to insufficient data

    def test_extreme_price_movements(self, trainer):
        """Test handling of extreme price movements"""
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        # Create extreme price movements
        prices = [100, 200, 50, 150, 25, 300, 10, 400, 5, 500]  # Very volatile

        data = pd.DataFrame({
            'Close': prices
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=2)

        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        assert all(label in [0, 1, 2] for label in labels)

    def test_corporate_actions_simulation(self, trainer):
        """Test handling of corporate actions (stock splits, dividends)"""
        dates = pd.date_range(start='2023-01-01', periods=20, freq='D')

        # Simulate stock split (price halved)
        before_split = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
        after_split = [55, 56, 57, 58, 59, 60, 61, 62, 63, 64]  # ~50% drop due to split

        prices = before_split + after_split

        data = pd.DataFrame({
            'Close': prices
        }, index=dates)

        labels = trainer.create_trading_labels(data, future_days=3)

        assert isinstance(labels, pd.Series)
        assert len(labels) == len(data)
        # Should handle the split gracefully without creating incorrect labels


if __name__ == '__main__':
    pytest.main([__file__, '-v'])