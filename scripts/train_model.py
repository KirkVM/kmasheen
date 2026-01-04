"""Script to train a model."""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mlfitting.data_loader import load_data, split_data
from src.mlfitting.model import MLModel
from src.mlfitting.utils import load_config, ensure_dir


def main():
    parser = argparse.ArgumentParser(description="Train a machine learning model")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to training data file"
    )
    parser.add_argument(
        "--target",
        type=str,
        required=True,
        help="Name of the target column"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/model.pkl",
        help="Path to save the trained model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to configuration file"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Load data
    print(f"Loading data from {args.data}...")
    df = load_data(args.data)
    
    # Prepare features and target
    X = df.drop(columns=[args.target])
    y = df[args.target]
    
    # Split data
    print("Splitting data...")
    X_train, X_test, y_train, y_test = split_data(
        X, y,
        test_size=config["model"]["hyperparameters"]["test_size"],
        random_state=config["model"]["hyperparameters"]["random_state"]
    )
    
    # Train model
    print("Training model...")
    model = MLModel(model_type=config["model"]["model_type"])
    model.train(X_train, y_train)
    
    # Evaluate model
    print("Evaluating model...")
    metrics = model.evaluate(X_test, y_test)
    print(f"Test Accuracy: {metrics['accuracy']:.4f}")
    
    # Save model
    ensure_dir(Path(args.output).parent)
    model.save(args.output)
    print(f"Model saved to {args.output}")


if __name__ == "__main__":
    main()


