"""Data loading utilities."""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple


def load_data(file_path: str, **kwargs) -> pd.DataFrame:
    """
    Load data from various file formats.
    
    Args:
        file_path: Path to the data file
        **kwargs: Additional arguments to pass to pandas read function
        
    Returns:
        DataFrame containing the loaded data
    """
    file_path = Path(file_path)
    
    if file_path.suffix == ".csv":
        return pd.read_csv(file_path, **kwargs)
    elif file_path.suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path, **kwargs)
    elif file_path.suffix == ".json":
        return pd.read_json(file_path, **kwargs)
    elif file_path.suffix == ".parquet":
        return pd.read_parquet(file_path, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets.
    
    Args:
        X: Features
        y: Target variable
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        X_train, X_test, y_train, y_test
    """
    from sklearn.model_selection import train_test_split
    
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


