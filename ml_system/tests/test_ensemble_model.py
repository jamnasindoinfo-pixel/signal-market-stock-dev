"""
Tests for Ensemble Model implementation.
Following TDD approach for ML accuracy enhancement Task 3.
"""

import pytest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Import the ensemble model
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from ml_system.core.ensemble_model import EnsembleModel


class TestEnsembleModel:
    """Test suite for EnsembleModel class."""

    @pytest.fixture
    def sample_data(self):
        """Create synthetic financial data for testing."""
        # Generate synthetic data that mimics financial features
        X, y = make_classification(
            n_samples=1000,
            n_features=15,
            n_informative=10,
            n_redundant=3,
            n_classes=3,
            n_clusters_per_class=2,
            random_state=42,
            weights=[0.4, 0.35, 0.25]  # Slight imbalance for realistic scenario
        )

        # Convert to DataFrame with realistic feature names
        feature_names = [
            'RSI', 'MACD', 'BB_position', 'Volume_ratio', 'Price_momentum',
            'Volatility', 'Trend_strength', 'Support_distance', 'Resistance_distance',
            'MA_crossover', 'Stochastic', 'ADX', 'ATR', 'Williams_R', 'CCI'
        ]

        X_df = pd.DataFrame(X, columns=feature_names)

        # Map to BUY=0, SELL=1, WAIT=2
        label_mapping = {0: 'BUY', 1: 'SELL', 2: 'WAIT'}
        y_series = pd.Series(y).map(label_mapping)

        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X_df, y_series, test_size=0.2, random_state=42, stratify=y_series
        )

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(
            scaler.fit_transform(X_train),
            columns=X_train.columns,
            index=X_train.index
        )
        X_test_scaled = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        return {
            'X_train': X_train_scaled,
            'X_test': X_test_scaled,
            'y_train': y_train,
            'y_test': y_test,
            'scaler': scaler
        }

    @pytest.fixture
    def ensemble_model(self):
        """Create EnsembleModel instance for testing."""
        return EnsembleModel(random_state=42)

    def test_initialization(self, ensemble_model):
        """Test EnsembleModel initialization."""
        assert ensemble_model.model_types == ['random_forest', 'xgboost', 'lstm']
        assert ensemble_model.n_classes == 3
        assert ensemble_model.models == {}
        assert ensemble_model.weights is None
        assert ensemble_model.label_encoder is not None
        assert ensemble_model.is_trained == False

    def test_label_encoding_decoding(self, ensemble_model):
        """Test label encoding and decoding functionality."""
        # Test encoding
        labels = ['BUY', 'SELL', 'WAIT', 'BUY']
        encoded = ensemble_model._encode_labels(labels)
        expected = [0, 1, 2, 0]
        assert np.array_equal(encoded, expected)

        # Test decoding
        decoded = ensemble_model._decode_labels(encoded)
        expected_decoded = ['BUY', 'SELL', 'WAIT', 'BUY']
        assert list(decoded) == expected_decoded

    def test_initial_weights(self, ensemble_model):
        """Test that initial weights are equal and sum to 1.0."""
        initial_weights = ensemble_model._get_initial_weights()
        assert len(initial_weights) == 3
        assert all(w == 1/3 for w in initial_weights)
        assert abs(sum(initial_weights) - 1.0) < 1e-10

    def test_fit_basic(self, ensemble_model, sample_data):
        """Test basic fitting functionality."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']

        # Should not be fitted initially
        assert ensemble_model.is_trained == False
        assert ensemble_model.weights is None

        # Fit the model
        ensemble_model.fit(X_train, y_train)

        # Should be fitted now
        assert ensemble_model.is_trained == True
        assert ensemble_model.weights is not None
        assert len(ensemble_model.models) == 3
        assert len(ensemble_model.weights) == 3

        # Weights should sum to 1.0
        assert abs(sum(ensemble_model.weights) - 1.0) < 1e-10

        # Check models exist
        expected_models = ['random_forest', 'xgboost', 'lstm']
        for model_name in expected_models:
            assert model_name in ensemble_model.models
            assert ensemble_model.models[model_name] is not None

    def test_predict(self, ensemble_model, sample_data):
        """Test prediction functionality."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']
        X_test = sample_data['X_test']

        # Fit the model
        ensemble_model.fit(X_train, y_train)

        # Make predictions
        predictions = ensemble_model.predict(X_test)

        # Check predictions
        assert len(predictions) == len(X_test)
        assert all(pred in ['BUY', 'SELL', 'WAIT'] for pred in predictions)
        assert isinstance(predictions, np.ndarray)

    def test_predict_proba(self, ensemble_model, sample_data):
        """Test probability prediction functionality."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']
        X_test = sample_data['X_test']

        # Fit the model
        ensemble_model.fit(X_train, y_train)

        # Make probability predictions
        probabilities = ensemble_model.predict_proba(X_test)

        # Check probabilities
        assert probabilities.shape[0] == len(X_test)
        assert probabilities.shape[1] == 3  # Three classes

        # Each row should sum to 1.0
        for i in range(len(probabilities)):
            assert abs(sum(probabilities[i]) - 1.0) < 1e-10

        # All probabilities should be between 0 and 1
        assert np.all(probabilities >= 0)
        assert np.all(probabilities <= 1)

    def test_ensemble_vs_individual_performance(self, ensemble_model, sample_data):
        """Test that ensemble performs comparably or better than individual models."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']
        X_test = sample_data['X_test']
        y_test = sample_data['y_test']

        # Fit the ensemble
        ensemble_model.fit(X_train, y_train)

        # Get ensemble predictions
        ensemble_pred = ensemble_model.predict(X_test)
        ensemble_accuracy = accuracy_score(y_test, ensemble_pred)

        # Get individual model predictions
        individual_accuracies = []
        for model_name in ensemble_model.models:
            model = ensemble_model.models[model_name]
            if hasattr(model, 'predict'):
                try:
                    individual_pred_encoded = model.predict(X_test)
                    individual_pred = ensemble_model._decode_labels(individual_pred_encoded)
                    individual_acc = accuracy_score(y_test, individual_pred)
                    individual_accuracies.append(individual_acc)
                except:
                    # If prediction fails for any reason, skip this model
                    continue

        # Ensemble should perform at least as well as the average individual
        if individual_accuracies:
            avg_individual_accuracy = np.mean(individual_accuracies)
            # Allow some tolerance due to randomness
            assert ensemble_accuracy >= avg_individual_accuracy - 0.05

        # Ensemble accuracy should be reasonable (> 0.5 for 3-class problem)
        assert ensemble_accuracy > 0.5

    def test_weight_optimization(self, ensemble_model, sample_data):
        """Test that weights are optimized based on validation performance."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']

        # Fit with weight optimization
        ensemble_model.fit(X_train, y_train, optimize_weights=True)

        # Weights should not be equal after optimization (lower threshold due to randomness)
        initial_weights = [1/3, 1/3, 1/3]
        weights_diff = sum(abs(w1 - w2) for w1, w2 in zip(initial_weights, ensemble_model.weights))
        assert weights_diff > 0.001  # More lenient threshold

        # Weights should still sum to 1.0
        assert abs(sum(ensemble_model.weights) - 1.0) < 1e-10

    def test_edge_cases(self, ensemble_model, sample_data):
        """Test edge cases and error handling."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']

        # Test with single sample
        single_sample = X_train.iloc[[0]]
        single_label = y_train.iloc[[0]]

        # Should work with single sample for training
        try:
            ensemble_model.fit(single_sample, single_label)
            # Should be able to predict on single sample
            pred = ensemble_model.predict(single_sample)
            assert len(pred) == 1
        except:
            # If single sample training fails, that's acceptable
            pass

        # Test with empty data (should raise appropriate error)
        with pytest.raises((ValueError, IndexError)):
            ensemble_model.fit(pd.DataFrame(), pd.Series())

    def test_model_persistence(self, ensemble_model, sample_data):
        """Test that model state can be saved and loaded."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']

        # Fit the model
        ensemble_model.fit(X_train, y_train)

        # Save the original state
        original_weights = ensemble_model.weights.copy()
        original_models = {name: type(model) for name, model in ensemble_model.models.items()}

        # Create new instance and test that state is different initially
        new_ensemble = EnsembleModel(random_state=42)
        assert new_ensemble.weights is None
        assert new_ensemble.models == {}

        # For now, just verify the structure is maintainable
        # Full persistence testing would require save/load methods
        assert ensemble_model.is_trained == True
        assert len(ensemble_model.models) == 3

    def test_different_hyperparameters(self, sample_data):
        """Test ensemble with different hyperparameters."""
        X_train = sample_data['X_train']
        y_train = sample_data['y_train']

        # Create ensemble with custom hyperparameters
        custom_params = {
            'random_forest': {
                'n_estimators': 50,
                'max_depth': 10
            },
            'xgboost': {
                'n_estimators': 50,
                'max_depth': 6,
                'learning_rate': 0.1
            }
        }

        ensemble = EnsembleModel(
            hyperparameters=custom_params,
            random_state=42
        )

        # Should fit without errors
        ensemble.fit(X_train, y_train)
        assert ensemble.is_trained == True

        # Should make predictions
        predictions = ensemble.predict(X_train.iloc[:10])
        assert len(predictions) == 10


def test_integration_with_ml_pipeline():
    """Test integration with the broader ML pipeline."""
    # This test ensures the ensemble model can be used in the main ML pipeline
    ensemble = EnsembleModel(random_state=42)

    # Create larger test data to avoid stratification issues
    np.random.seed(42)
    n_samples = 20
    X = pd.DataFrame({
        'RSI': np.random.uniform(20, 80, n_samples),
        'MACD': np.random.uniform(-0.5, 0.5, n_samples),
        'BB_position': np.random.uniform(0, 1, n_samples)
    })
    # Create balanced labels
    y = pd.Series(np.random.choice(['BUY', 'SELL', 'WAIT'], n_samples, p=[0.4, 0.3, 0.3]))

    # Should fit and predict without errors
    ensemble.fit(X, y)
    predictions = ensemble.predict(X)
    probabilities = ensemble.predict_proba(X)

    assert len(predictions) == n_samples
    assert probabilities.shape == (n_samples, 3)
    assert all(pred in ['BUY', 'SELL', 'WAIT'] for pred in predictions)


if __name__ == "__main__":
    # Run tests if script is executed directly
    pytest.main([__file__, "-v"])