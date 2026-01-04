"""Tests for the model module."""

import pytest
import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

from src.mlfitting.model import MLModel


@pytest.fixture
def sample_data():
    """Create sample classification data."""
    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    X_df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(10)])
    y_series = pd.Series(y)
    return X_df, y_series


def test_model_initialization():
    """Test model initialization."""
    model = MLModel(model_type="random_forest")
    assert model.model_type == "random_forest"
    assert not model.is_trained


def test_model_training(sample_data):
    """Test model training."""
    X, y = sample_data
    model = MLModel(model_type="random_forest")
    model.train(X, y)
    assert model.is_trained


def test_model_prediction(sample_data):
    """Test model prediction."""
    X, y = sample_data
    model = MLModel(model_type="random_forest")
    model.train(X, y)
    predictions = model.predict(X)
    assert len(predictions) == len(X)
    assert predictions.dtype in [np.int64, np.int32]


def test_model_evaluation(sample_data):
    """Test model evaluation."""
    X, y = sample_data
    model = MLModel(model_type="random_forest")
    model.train(X, y)
    metrics = model.evaluate(X, y)
    assert "accuracy" in metrics
    assert 0 <= metrics["accuracy"] <= 1


