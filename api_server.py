"""
FastAPI REST API for Demand Forecasting
Provides endpoints for forecast generation, model training, and data retrieval
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path

# Import custom modules
from src.api.shopify_graphql_client import shopify_graphql_client
from src.models.ensemble_forecaster import EnsembleForecaster, FeatureEngineer

# Initialize FastAPI app
app = FastAPI(
    title="Shopify Demand Forecasting API",
    description="REST API for demand forecasting using XGBoost + Prophet ensemble",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
MODELS_DIR = Path("models")
DATA_DIR = Path("data/processed")
MODELS_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Model cache
current_forecaster = None
training_status = {
    "is_training": False,
    "progress": 0,
    "message": "No training in progress"
}


# Pydantic models for request/response
class ForecastRequest(BaseModel):
    sku: Optional[str] = Field(None, description="Specific SKU to forecast (optional)")
    location: Optional[str] = Field(None, description="Specific location to forecast (optional)")
    forecast_days: int = Field(30, description="Number of days to forecast", ge=1, le=90)


class ForecastResponse(BaseModel):
    date: str
    sku: str
    location: str
    predicted_quantity: float


class TrainRequest(BaseModel):
    days_back: int = Field(90, description="Days of historical data to use", ge=30, le=365)
    forecast_horizon: int = Field(30, description="Forecast horizon in days", ge=1, le=90)


class TrainResponse(BaseModel):
    status: str
    message: str
    models_trained: int
    avg_mae: Optional[float] = None
    avg_rmse: Optional[float] = None


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    total_models: int
    last_trained: Optional[str] = None


class DataExtractionRequest(BaseModel):
    days_back: int = Field(90, description="Days of historical data to extract", ge=30, le=365)
    include_inventory: bool = Field(True, description="Include current inventory levels")
    include_products: bool = Field(True, description="Include product data")
    include_orders: bool = Field(True, description="Include order history")


# Helper functions
def load_forecaster() -> Optional[EnsembleForecaster]:
    """Load trained forecaster from disk"""
    global current_forecaster

    if current_forecaster is not None:
        return current_forecaster

    model_path = MODELS_DIR / "ensemble_forecaster.pkl"
    if model_path.exists():
        current_forecaster = EnsembleForecaster()
        current_forecaster.load_models(str(model_path))
        return current_forecaster

    return None


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Get feature columns for modeling"""
    exclude_cols = ['date', 'sku', 'location', 'quantity']
    return [col for col in df.columns if col not in exclude_cols]


# API Endpoints

@app.get("/", response_model=Dict[str, str])
async def root():
    """API root endpoint"""
    return {
        "message": "Shopify Demand Forecasting API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API and model health status"""
    forecaster = load_forecaster()

    if forecaster:
        total_models = len(forecaster.xgb_models)
        models_loaded = True

        # Check for last training timestamp
        model_path = MODELS_DIR / "ensemble_forecaster.pkl"
        if model_path.exists():
            last_modified = datetime.fromtimestamp(model_path.stat().st_mtime)
            last_trained = last_modified.isoformat()
        else:
            last_trained = None
    else:
        total_models = 0
        models_loaded = False
        last_trained = None

    return HealthResponse(
        status="healthy",
        models_loaded=models_loaded,
        total_models=total_models,
        last_trained=last_trained
    )


@app.post("/data/extract")
async def extract_shopify_data(request: DataExtractionRequest, background_tasks: BackgroundTasks):
    """
    Extract data from Shopify GraphQL API

    Returns:
        Status of data extraction
    """
    try:
        # Extract data
        dataset = shopify_graphql_client.extract_complete_dataset(
            days_back=request.days_back,
            include_inventory=request.include_inventory,
            include_products=request.include_products,
            include_orders=request.include_orders
        )

        # Transform to dataframes
        processed = shopify_graphql_client.transform_to_dataframes(dataset)

        # Save to CSV files
        for name, df in processed.items():
            df.to_csv(DATA_DIR / f"{name}.csv", index=False)

        return {
            "status": "success",
            "message": "Data extracted successfully",
            "records": {
                name: len(df) for name, df in processed.items()
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data extraction failed: {str(e)}")


@app.post("/train", response_model=TrainResponse)
async def train_models(request: TrainRequest, background_tasks: BackgroundTasks):
    """
    Train ensemble forecasting models

    This endpoint trains both XGBoost and Prophet models for all SKU-location combinations
    """
    global current_forecaster, training_status

    if training_status["is_training"]:
        raise HTTPException(status_code=409, detail="Training already in progress")

    try:
        training_status["is_training"] = True
        training_status["progress"] = 0
        training_status["message"] = "Starting training..."

        # Load historical demand data
        demand_file = DATA_DIR / "historical_demand.csv"
        if not demand_file.exists():
            # Try to create from line items
            line_items_file = DATA_DIR / "line_items.csv"
            if not line_items_file.exists():
                raise HTTPException(
                    status_code=404,
                    detail="No historical demand data found. Please extract data first."
                )

            # Create historical demand from line items
            line_items = pd.read_csv(line_items_file)
            line_items['order_date'] = pd.to_datetime(line_items['order_date'])

            daily_demand = line_items.groupby(
                [line_items['order_date'].dt.date, 'sku', 'fulfillment_location']
            )['quantity'].sum().reset_index()
            daily_demand.columns = ['date', 'sku', 'location', 'quantity']

            daily_demand.to_csv(demand_file, index=False)

        daily_demand = pd.read_csv(demand_file)

        training_status["progress"] = 20
        training_status["message"] = "Preparing data..."

        # Initialize forecaster
        forecaster = EnsembleForecaster(forecast_horizon=request.forecast_horizon)

        # Prepare data
        complete_ts = forecaster.prepare_data(daily_demand)

        training_status["progress"] = 40
        training_status["message"] = "Engineering features..."

        # Engineer features
        feature_engineer = FeatureEngineer()
        featured_df = feature_engineer.engineer_all_features(
            complete_ts,
            target_col='quantity',
            date_col='date',
            group_cols=['sku', 'location']
        )

        training_status["progress"] = 60
        training_status["message"] = "Training models..."

        # Split train/test
        max_date = featured_df['date'].max()
        split_date = max_date - timedelta(days=14)

        train_df = featured_df[featured_df['date'] <= split_date].copy()
        test_df = featured_df[featured_df['date'] > split_date].copy()

        # Get feature columns
        feature_cols = get_feature_columns(featured_df)

        # Train ensemble
        forecaster.train_ensemble(train_df, feature_cols)

        training_status["progress"] = 80
        training_status["message"] = "Evaluating models..."

        # Evaluate
        metrics_df = forecaster.evaluate(test_df, feature_cols)

        training_status["progress"] = 90
        training_status["message"] = "Saving models..."

        # Save models
        forecaster.save_models(str(MODELS_DIR / "ensemble_forecaster.pkl"))

        # Save metrics
        metrics_df.to_csv(DATA_DIR / "model_metrics.csv", index=False)

        # Update global forecaster
        current_forecaster = forecaster

        training_status["progress"] = 100
        training_status["message"] = "Training complete!"
        training_status["is_training"] = False

        return TrainResponse(
            status="success",
            message="Models trained successfully",
            models_trained=len(forecaster.xgb_models),
            avg_mae=float(metrics_df['mae'].mean()),
            avg_rmse=float(metrics_df['rmse'].mean())
        )

    except Exception as e:
        training_status["is_training"] = False
        training_status["message"] = f"Training failed: {str(e)}"
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/train/status")
async def get_training_status():
    """Get current training status"""
    return training_status


@app.post("/forecast", response_model=List[ForecastResponse])
async def generate_forecast(request: ForecastRequest):
    """
    Generate demand forecasts

    Args:
        request: Forecast request with optional SKU, location filters

    Returns:
        List of forecast predictions
    """
    forecaster = load_forecaster()

    if forecaster is None:
        raise HTTPException(
            status_code=404,
            detail="No trained models found. Please train models first."
        )

    try:
        # Load historical data for forecasting
        demand_file = DATA_DIR / "historical_demand.csv"
        if not demand_file.exists():
            raise HTTPException(status_code=404, detail="Historical demand data not found")

        daily_demand = pd.read_csv(demand_file)
        complete_ts = forecaster.prepare_data(daily_demand)

        # Engineer features
        feature_engineer = FeatureEngineer()
        featured_df = feature_engineer.engineer_all_features(
            complete_ts,
            target_col='quantity',
            date_col='date',
            group_cols=['sku', 'location']
        )

        # Get feature columns
        feature_cols = get_feature_columns(featured_df)

        # Generate forecasts
        forecasts = forecaster.forecast(featured_df, feature_cols, request.forecast_days)

        # Filter if SKU or location specified
        if request.sku:
            forecasts = forecasts[forecasts['sku'] == request.sku]

        if request.location:
            forecasts = forecasts[forecasts['location'] == request.location]

        # Convert to response format
        forecasts['date'] = forecasts['date'].dt.strftime('%Y-%m-%d')

        response = [
            ForecastResponse(
                date=row['date'],
                sku=row['sku'],
                location=row['location'],
                predicted_quantity=float(row['predicted_quantity'])
            )
            for _, row in forecasts.iterrows()
        ]

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecast generation failed: {str(e)}")


@app.get("/forecasts/summary")
async def get_forecast_summary():
    """Get summary statistics of forecasts"""
    forecast_file = DATA_DIR / "demand_forecasts_30days.csv"

    if not forecast_file.exists():
        raise HTTPException(status_code=404, detail="No forecasts found")

    try:
        forecasts = pd.read_csv(forecast_file)

        summary = {
            "total_demand": float(forecasts['predicted_quantity'].sum()),
            "num_skus": int(forecasts['sku'].nunique()),
            "num_locations": int(forecasts['location'].nunique()),
            "avg_daily_demand": float(forecasts.groupby('date')['predicted_quantity'].sum().mean()),
            "date_range": {
                "start": forecasts['date'].min(),
                "end": forecasts['date'].max()
            },
            "by_location": forecasts.groupby('location')['predicted_quantity'].sum().to_dict(),
            "top_skus": forecasts.groupby('sku')['predicted_quantity'].sum().nlargest(10).to_dict()
        }

        return summary

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_model_metrics():
    """Get model performance metrics"""
    metrics_file = DATA_DIR / "model_metrics.csv"

    if not metrics_file.exists():
        raise HTTPException(status_code=404, detail="No metrics found. Please train models first.")

    try:
        metrics = pd.read_csv(metrics_file)

        return {
            "overall": {
                "avg_mae": float(metrics['mae'].mean()),
                "avg_rmse": float(metrics['rmse'].mean()),
                "avg_mape": float(metrics['mape'].mean())
            },
            "by_location": metrics.groupby('location')[['mae', 'rmse', 'mape']].mean().to_dict(),
            "best_models": metrics.nsmallest(5, 'mae')[['sku', 'location', 'mae']].to_dict('records'),
            "worst_models": metrics.nlargest(5, 'mae')[['sku', 'location', 'mae']].to_dict('records')
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/inventory/current")
async def get_current_inventory():
    """Get current inventory levels"""
    inventory_file = DATA_DIR / "inventory.csv"

    if not inventory_file.exists():
        raise HTTPException(status_code=404, detail="Inventory data not found")

    try:
        inventory = pd.read_csv(inventory_file)

        return {
            "total_items": len(inventory),
            "total_available": int(inventory['available'].sum()),
            "total_committed": int(inventory['committed'].sum()),
            "total_incoming": int(inventory['incoming'].sum()),
            "by_location": inventory.groupby('location_name')[['available', 'committed', 'incoming']].sum().to_dict(),
            "low_stock": inventory[inventory['available'] < 10][['sku', 'location_name', 'available']].to_dict('records')
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/products")
async def get_products(limit: int = 100):
    """Get product catalog"""
    # Try to load from saved data
    line_items_file = DATA_DIR / "line_items.csv"

    if not line_items_file.exists():
        raise HTTPException(status_code=404, detail="Product data not found")

    try:
        line_items = pd.read_csv(line_items_file)
        products = line_items[['sku', 'product_name']].drop_duplicates().head(limit)

        return products.to_dict('records')

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
