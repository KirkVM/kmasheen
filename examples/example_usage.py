"""
Example script demonstrating how to use the mlfitting package.

This script shows a basic workflow:
1. Load data
2. Train a model
3. Evaluate the model
4. Make predictions
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.datasets import make_classification
import pandas as pd

from src.mlfitting.data_loader import split_data
from src.mlfitting.model import MLModel


def main():
    """Run example workflow."""
    print("=" * 60)
    print("ML Fitting - Example Usage")
    print("=" * 60)
    
    # Generate sample data
    print("\n1. Generating sample classification data...")
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=5,
        n_redundant=2,
        n_classes=2,
        random_state=42
    )
    
    # Convert to DataFrame/Series
    feature_names = [f"feature_{i}" for i in range(10)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name="target")
    
    print(f"   Data shape: {X_df.shape}")
    print(f"   Target distribution:\n{y_series.value_counts()}")
    
    # Split data
    print("\n2. Splitting data into train and test sets...")
    X_train, X_test, y_train, y_test = split_data(
        X_df, y_series, test_size=0.2, random_state=42
    )
    print(f"   Train set: {X_train.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")
    
    # Initialize and train model
    print("\n3. Training Random Forest model...")
    model = MLModel(model_type="random_forest", n_estimators=100)
    model.train(X_train, y_train)
    print("   Model trained successfully!")
    
    # Evaluate model
    print("\n4. Evaluating model on test set...")
    metrics = model.evaluate(X_test, y_test)
    print(f"   Test Accuracy: {metrics['accuracy']:.4f}")
    print("\n   Classification Report:")
    print(metrics['classification_report'])
    
    # Make predictions
    print("\n5. Making predictions on test set...")
    predictions = model.predict(X_test.head(5))
    probabilities = model.predict_proba(X_test.head(5))
    
    print("   Sample predictions:")
    for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
        print(f"   Sample {i+1}: Prediction={pred}, Probability={prob[pred]:.4f}")
    
    # Save model
    print("\n6. Saving model...")
    model_path = Path("models/example_model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    print(f"   Model saved to {model_path}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()


