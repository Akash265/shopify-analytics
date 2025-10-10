"""
Train demand forecasting models for SKU-level predictions by fulfillment location
"""

import pandas as pd
import os
from src.models.demand_forecasting import DemandForecaster
from datetime import datetime

def main():
    print("="*70)
    print("SKU-Level Demand Forecasting Model Training")
    print("="*70)

    # Load data
    print("\n1. Loading data...")

    # Check if historical demand data exists
    historical_path = 'data/processed/historical_demand.csv'
    if os.path.exists(historical_path):
        print(f"   - Using historical demand data from {historical_path}")
        use_historical = True
    else:
        print(f"   - Historical data not found. Loading from orders and line items...")
        print(f"   - Note: For better forecasting, run 'python generate_historical_demand_data.py' first")
        orders_df = pd.read_csv('data/raw/orders.csv')
        line_items_df = pd.read_csv('data/raw/line_items.csv')
        print(f"   - Loaded {len(orders_df)} orders")
        print(f"   - Loaded {len(line_items_df)} line items")
        use_historical = False

    # Initialize forecaster
    forecaster = DemandForecaster(forecast_horizon=30)

    # Prepare data
    print("\n2. Preparing and aggregating data...")
    if use_historical:
        daily_demand = forecaster.prepare_data(historical_data_path=historical_path)
    else:
        daily_demand = forecaster.prepare_data(orders_df, line_items_df)

    # Create complete time series
    print("\n3. Creating complete time series...")
    complete_ts = forecaster.create_complete_time_series(daily_demand)

    # Engineer features
    print("\n4. Engineering time-series features...")
    featured_data = forecaster.engineer_features(complete_ts)

    # Save featured data for inspection
    os.makedirs('data/processed', exist_ok=True)
    featured_data.to_csv('data/processed/demand_features.csv', index=False)
    print(f"   - Saved featured data to data/processed/demand_features.csv")

    # Train-test split
    print("\n5. Splitting data into train and test sets...")
    train_df, test_df = forecaster.prepare_train_test_split(featured_data, test_days=14)

    # Train models
    print("\n6. Training XGBoost models...")
    models = forecaster.train_all_models(train_df)

    # Evaluate models
    print("\n7. Evaluating models...")
    metrics_df = forecaster.evaluate_models(test_df)

    # Save metrics
    metrics_df.to_csv('data/processed/model_metrics.csv', index=False)
    print(f"\n   - Saved metrics to data/processed/model_metrics.csv")

    # Display top performing models
    print("\n   Top 5 Best Performing Models (by MAE):")
    print(metrics_df.nsmallest(5, 'mae')[['sku', 'location', 'mae', 'rmse', 'mape']].to_string(index=False))

    # Display top SKUs by average demand
    print("\n   Top 5 Highest Demand SKUs:")
    top_demand = metrics_df.nlargest(5, 'mean_actual')[['sku', 'location', 'mean_actual', 'mean_predicted']]
    print(top_demand.to_string(index=False))

    # Generate future forecasts
    print("\n8. Generating future demand forecasts...")
    forecasts = forecaster.forecast_future(featured_data, forecast_days=30)

    # Save forecasts
    forecasts.to_csv('data/processed/demand_forecasts_30days.csv', index=False)
    print(f"   - Saved forecasts to data/processed/demand_forecasts_30days.csv")

    # Aggregate forecasts by location
    print("\n9. Summarizing forecasts by location...")
    location_forecast = forecasts.groupby('location')['predicted_quantity'].agg(['sum', 'mean', 'std']).round(2)
    location_forecast.columns = ['total_demand_30days', 'avg_daily_demand', 'std_daily_demand']
    print("\n   Forecasted Demand by Location (Next 30 Days):")
    print(location_forecast)

    # Aggregate forecasts by SKU
    print("\n   Top 10 SKUs by Forecasted Demand (Next 30 Days):")
    sku_forecast = forecasts.groupby('sku')['predicted_quantity'].sum().sort_values(ascending=False).head(10)
    print(sku_forecast.to_frame('total_forecasted_demand'))

    # Save models
    print("\n10. Saving models...")
    os.makedirs('models', exist_ok=True)
    forecaster.save_models('models/demand_forecaster.pkl')

    # Save feature importance for top model
    print("\n11. Feature Importance Analysis...")
    if forecaster.feature_importance:
        # Get first model's feature importance as example
        first_model_key = list(forecaster.feature_importance.keys())[0]
        importance_df = forecaster.feature_importance[first_model_key]

        print(f"\n    Top 15 Most Important Features (from {first_model_key}):")
        print(importance_df.head(15).to_string(index=False))

        # Save all feature importances
        all_importance = pd.concat([
            df.assign(model=key) for key, df in forecaster.feature_importance.items()
        ])
        all_importance.to_csv('data/processed/feature_importance.csv', index=False)

    print("\n" + "="*70)
    print("Training Complete!")
    print("="*70)
    print("\nGenerated files:")
    print("  - data/processed/demand_features.csv - Engineered features")
    print("  - data/processed/model_metrics.csv - Model performance metrics")
    print("  - data/processed/demand_forecasts_30days.csv - 30-day forecasts")
    print("  - data/processed/feature_importance.csv - Feature importance scores")
    print("  - models/demand_forecaster.pkl - Trained models")
    print("\nNext steps:")
    print("  - Review model metrics to assess accuracy")
    print("  - Check demand_forecasts_30days.csv for future SKU requirements")
    print("  - Use forecasts for inventory planning and procurement")
    print("="*70)

if __name__ == "__main__":
    main()
