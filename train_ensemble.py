#!/usr/bin/env python3
"""
Train Ensemble Forecasting Models (XGBoost + Prophet)
Standalone script for model training
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import sys

# Import custom modules
from src.models.ensemble_forecaster import EnsembleForecaster, FeatureEngineer


def main():
    """Main training pipeline"""

    print("=" * 80)
    print("🚀 Shopify Demand Forecasting - Ensemble Model Training")
    print("=" * 80)

    # Configuration
    DATA_DIR = Path("data/processed")
    MODELS_DIR = Path("models")
    MODELS_DIR.mkdir(exist_ok=True)

    FORECAST_HORIZON = 30
    TEST_DAYS = 14

    # Step 1: Load historical demand data
    print("\n📊 Step 1: Loading historical demand data...")

    demand_file = DATA_DIR / "historical_demand.csv"

    if not demand_file.exists():
        # Try to create from line items
        line_items_file = DATA_DIR / "line_items.csv"

        if not line_items_file.exists():
            print("❌ Error: No historical demand or line items data found!")
            print("   Please run data extraction first:")
            print("   python -c \"from src.api.shopify_graphql_client import shopify_graphql_client; shopify_graphql_client.extract_complete_dataset()\"")
            sys.exit(1)

        print("   Creating historical demand from line items...")
        line_items = pd.read_csv(line_items_file)
        line_items['order_date'] = pd.to_datetime(line_items['order_date'])

        # Aggregate daily demand
        daily_demand = line_items.groupby(
            [line_items['order_date'].dt.date, 'sku', 'fulfillment_location']
        )['quantity'].sum().reset_index()
        daily_demand.columns = ['date', 'sku', 'location', 'quantity']

        # Save for future use
        daily_demand.to_csv(demand_file, index=False)
        print(f"   ✓ Created historical demand: {len(daily_demand)} records")

    # Load demand data
    daily_demand = pd.read_csv(demand_file)
    print(f"   ✓ Loaded {len(daily_demand)} demand records")
    print(f"   - Unique SKUs: {daily_demand['sku'].nunique()}")
    print(f"   - Unique Locations: {daily_demand['location'].nunique()}")
    print(f"   - Date range: {daily_demand['date'].min()} to {daily_demand['date'].max()}")

    # Step 2: Initialize forecaster
    print(f"\n🤖 Step 2: Initializing Ensemble Forecaster...")
    print(f"   - Forecast horizon: {FORECAST_HORIZON} days")
    print(f"   - Ensemble weights: XGBoost 60%, Prophet 40%")

    forecaster = EnsembleForecaster(
        forecast_horizon=FORECAST_HORIZON,
        ensemble_weights={'xgboost': 0.6, 'prophet': 0.4}
    )

    # Step 3: Prepare data
    print("\n📈 Step 3: Preparing complete time series...")
    complete_ts = forecaster.prepare_data(daily_demand)

    # Step 4: Engineer features
    print("\n🔧 Step 4: Engineering features...")
    feature_engineer = FeatureEngineer()

    featured_df = feature_engineer.engineer_all_features(
        complete_ts,
        target_col='quantity',
        date_col='date',
        group_cols=['sku', 'location']
    )

    print(f"\n   Feature Summary:")
    print(f"   - Total columns: {len(featured_df.columns)}")
    print(f"   - Total records: {len(featured_df)}")

    # Save featured data for reference
    featured_df.to_csv(DATA_DIR / "demand_features.csv", index=False)
    print(f"   ✓ Saved featured data to {DATA_DIR / 'demand_features.csv'}")

    # Step 5: Check data sufficiency
    print(f"\n✂️  Step 5: Checking data sufficiency...")

    # Check date range
    featured_df['date'] = pd.to_datetime(featured_df['date'])
    min_date = featured_df['date'].min()
    max_date = featured_df['date'].max()
    date_range_days = (max_date - min_date).days + 1

    print(f"   - Date range: {min_date.date()} to {max_date.date()}")
    print(f"   - Total days: {date_range_days}")
    print(f"   - Total records: {len(featured_df)}")

    # Check if we have enough data
    if date_range_days < 14:
        print(f"\n⚠️  INSUFFICIENT DATA WARNING")
        print(f"   Current data span: {date_range_days} days")
        print(f"   Minimum required: 14 days")
        print(f"   Recommended: 30-90 days for optimal forecasting")
        print(f"\n   ❌ Cannot train time-series models with only {date_range_days} day(s) of data.")
        print(f"\n📋 What you can do:")
        print(f"   1. Wait for more orders to accumulate (recommended: 30+ days)")
        print(f"   2. Use the existing single-day data for inventory analysis")
        print(f"   3. Generate synthetic data for testing: python generate_historical_demand_data.py")
        print(f"\n   Your current data is saved and ready to use once you have more history!")
        sys.exit(0)

    # Train/test split
    print(f"\n   ✓ Sufficient data available!")
    print(f"\n✂️  Splitting train/test data (last {TEST_DAYS} days for testing)...")

    split_date = max_date - timedelta(days=TEST_DAYS)

    train_df = featured_df[featured_df['date'] <= split_date].copy()
    test_df = featured_df[featured_df['date'] > split_date].copy()

    print(f"   - Train: {len(train_df)} records ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
    print(f"   - Test: {len(test_df)} records ({test_df['date'].min().date()} to {test_df['date'].max().date()})")

    # Get feature columns
    feature_cols = [col for col in featured_df.columns
                   if col not in ['date', 'sku', 'location', 'quantity']]

    print(f"   - Feature columns: {len(feature_cols)}")

    # Step 6: Train ensemble models
    print("\n🎯 Step 6: Training ensemble models (XGBoost + Prophet)...")
    print("   This may take a few minutes depending on data size...")

    forecaster.train_ensemble(train_df, feature_cols)

    # Step 7: Evaluate models
    print("\n📊 Step 7: Evaluating models on test set...")

    metrics_df = forecaster.evaluate(test_df, feature_cols)

    # Save metrics
    metrics_df.to_csv(DATA_DIR / "model_metrics.csv", index=False)
    print(f"   ✓ Saved metrics to {DATA_DIR / 'model_metrics.csv'}")

    # Print detailed metrics
    print("\n   📈 Performance by Location:")
    location_metrics = metrics_df.groupby('location')[['mae', 'rmse', 'mape']].mean()
    print(location_metrics.to_string())

    # Step 8: Generate forecasts
    print(f"\n🔮 Step 8: Generating {FORECAST_HORIZON}-day forecasts...")

    forecasts = forecaster.forecast(featured_df, feature_cols, forecast_days=FORECAST_HORIZON)

    # Save forecasts
    forecasts.to_csv(DATA_DIR / "demand_forecasts_30days.csv", index=False)
    print(f"   ✓ Saved forecasts to {DATA_DIR / 'demand_forecasts_30days.csv'}")

    # Forecast summary
    print("\n   📦 Forecast Summary:")
    print(f"   - Total forecasted demand: {forecasts['predicted_quantity'].sum():,.0f} units")
    print(f"   - SKUs forecasted: {forecasts['sku'].nunique()}")
    print(f"   - Average daily demand: {forecasts.groupby('date')['predicted_quantity'].sum().mean():,.0f} units")

    print("\n   🏆 Top 5 SKUs by forecasted demand:")
    top_skus = forecasts.groupby('sku')['predicted_quantity'].sum().nlargest(5)
    for sku, demand in top_skus.items():
        print(f"      {sku}: {demand:,.0f} units")

    # Step 9: Save feature importance
    print("\n🔍 Step 9: Analyzing feature importance...")

    all_importance = []
    for model_key, importance_df in forecaster.feature_importance.items():
        importance_df['model'] = model_key
        all_importance.append(importance_df)

    if all_importance:
        importance_combined = pd.concat(all_importance, ignore_index=True)
        importance_combined.to_csv(DATA_DIR / "feature_importance.csv", index=False)
        print(f"   ✓ Saved feature importance to {DATA_DIR / 'feature_importance.csv'}")

        # Top features
        top_features = importance_combined.groupby('feature')['importance'].mean().nlargest(10)
        print("\n   🔝 Top 10 Most Important Features:")
        for feature, importance in top_features.items():
            print(f"      {feature}: {importance:.4f}")

    # Step 10: Save trained models
    print("\n💾 Step 10: Saving trained models...")

    model_path = MODELS_DIR / "ensemble_forecaster.pkl"
    forecaster.save_models(str(model_path))
    print(f"   ✓ Models saved to {model_path}")

    # Final summary
    print("\n" + "=" * 80)
    print("✅ TRAINING COMPLETE!")
    print("=" * 80)

    print("\n📊 Summary:")
    print(f"   - Models trained: {len(forecaster.xgb_models)} XGBoost, {len(forecaster.prophet_models)} Prophet")
    print(f"   - Average MAE: {metrics_df['mae'].mean():.2f}")
    print(f"   - Average RMSE: {metrics_df['rmse'].mean():.2f}")
    print(f"   - Average MAPE: {metrics_df['mape'].mean():.2f}%")

    print("\n📁 Output Files:")
    print(f"   - Models: {model_path}")
    print(f"   - Forecasts: {DATA_DIR / 'demand_forecasts_30days.csv'}")
    print(f"   - Metrics: {DATA_DIR / 'model_metrics.csv'}")
    print(f"   - Features: {DATA_DIR / 'demand_features.csv'}")
    print(f"   - Feature Importance: {DATA_DIR / 'feature_importance.csv'}")

    print("\n🚀 Next Steps:")
    print("   1. Review forecasts: data/processed/demand_forecasts_30days.csv")
    print("   2. Check metrics: data/processed/model_metrics.csv")
    print("   3. Start API server: python api_server.py")
    print("   4. Launch dashboard: streamlit run streamlit_app_mvp.py")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
