"""FastAPI application for serving ML models."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
from typing import List, Dict, Any
import numpy as np

from .model import MLModel
from .utils import load_config

app = FastAPI(title="ML Fitting API", version="0.1.0")

# Global model instance (load in startup)
model: MLModel = None


@app.on_event("startup")
async def load_model():
    """Load the model on startup."""
    global model
    config = load_config()
    model_path = config["model"]["save_path"]
    # Load your trained model here
    # model = MLModel()
    # model.load(f"{model_path}/model.pkl")


class PredictionRequest(BaseModel):
    """Request model for predictions."""
    features: List[Dict[str, float]]


class PredictionResponse(BaseModel):
    """Response model for predictions."""
    predictions: List[int]
    probabilities: List[List[float]]


@app.get("/")
async def root():
    """Root endpoint."""
    return {"message": "ML Fitting API", "status": "running"}


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Make predictions using the trained model.
    
    Args:
        request: Prediction request with features
        
    Returns:
        Predictions and probabilities
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert request to DataFrame
        df = pd.DataFrame(request.features)
        
        # Make predictions
        predictions = model.predict(df)
        probabilities = model.predict_proba(df).tolist()
        
        return PredictionResponse(
            predictions=predictions.tolist(),
            probabilities=probabilities
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


