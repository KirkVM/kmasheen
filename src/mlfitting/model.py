"""Model definitions and training utilities."""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class MLModel:
    """Wrapper class for ML models."""
    
    def __init__(
        self,
        model_type: str = "random_forest",
        **model_params
    ):
        """
        Initialize the model.
        
        Args:
            model_type: Type of model to use
            **model_params: Additional parameters for the model
        """
        self.model_type = model_type
        self.model = self._create_model(model_type, **model_params)
        self.is_trained = False
        
    def _create_model(
        self,
        model_type: str,
        **model_params
    ) -> BaseEstimator:
        """Create a model instance based on type."""
        if model_type == "random_forest":
            return RandomForestClassifier(
                random_state=42,
                **model_params
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> None:
        """
        Train the model.
        
        Args:
            X: Training features
            y: Training targets
        """
        self.model.fit(X, y)
        self.is_trained = True
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Features to predict on
            
        Returns:
            Predictions
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict(X)
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Features to predict on
            
        Returns:
            Class probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        else:
            raise ValueError(f"Model {self.model_type} does not support predict_proba")
    
    def evaluate(
        self,
        X: pd.DataFrame,
        y: pd.Series
    ) -> Dict[str, Any]:
        """
        Evaluate the model.
        
        Args:
            X: Test features
            y: Test targets
            
        Returns:
            Dictionary of evaluation metrics
        """
        predictions = self.predict(X)
        accuracy = accuracy_score(y, predictions)
        
        return {
            "accuracy": accuracy,
            "classification_report": classification_report(y, predictions)
        }
    
    def save(self, file_path: str) -> None:
        """
        Save the model to disk.
        
        Args:
            file_path: Path to save the model
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, file_path)
    
    def load(self, file_path: str) -> None:
        """
        Load a model from disk.
        
        Args:
            file_path: Path to the saved model
        """
        self.model = joblib.load(file_path)
        self.is_trained = True


