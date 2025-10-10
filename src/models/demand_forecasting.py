"""
Demand Forecasting Model using XGBoost

This module provides SKU-level demand forecasting for each fulfillment location
using XGBoost with engineered time-series features.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import warnings
warnings.filterwarnings('ignore')


class DemandForecaster:
    """Demand forecasting model for SKU-level predictions by location"""

    def __init__(self, forecast_horizon: int = 30):
        """
        Initialize the demand forecaster

        Args:
            forecast_horizon: Number of days to forecast into the future
        """
        self.forecast_horizon = forecast_horizon
        self.models = {}  # Store models for each SKU-location combination
        self.feature_importance = {}
        self.metrics = {}

    def prepare_data(self, orders_df: pd.DataFrame = None, line_items_df: pd.DataFrame = None,
                     historical_data_path: str = None) -> pd.DataFrame:
        """
        Prepare and aggregate data for demand forecasting

        Args:
            orders_df: Orders dataframe with fulfillment location info
            line_items_df: Line items dataframe
            historical_data_path: Path to pre-aggregated historical demand data CSV

        Returns:
            Aggregated daily demand dataframe
        """
        print("Preparing data for demand forecasting...")

        # If historical data path is provided, load it directly
        if historical_data_path:
            print(f"  - Loading historical data from {historical_data_path}")
            daily_demand = pd.read_csv(historical_data_path)
            daily_demand['date'] = pd.to_datetime(daily_demand['date']).dt.date

            print(f"  - Loaded {len(daily_demand)} daily SKU-location records")
            print(f"  - Unique SKUs: {daily_demand['sku'].nunique()}")
            print(f"  - Unique Locations: {daily_demand['location'].nunique()}")
            print(f"  - Date range: {daily_demand['date'].min()} to {daily_demand['date'].max()}")

            return daily_demand

        # Otherwise, prepare from orders and line items
        if orders_df is None or line_items_df is None:
            raise ValueError("Must provide either historical_data_path or both orders_df and line_items_df")

        # Merge orders with line items to get fulfillment location for each SKU
        merged = line_items_df.merge(
            orders_df[['order_id', 'fulfillment_location_name', 'created_at']],
            on='order_id',
            how='left'
        )

        # Filter only fulfilled orders
        merged = merged[merged['fulfillment_status'] == 'fulfilled'].copy()

        # Convert dates
        merged['date'] = pd.to_datetime(merged['order_date']).dt.date

        # Aggregate daily demand by SKU and location
        daily_demand = merged.groupby(
            ['date', 'sku', 'fulfillment_location_name']
        ).agg({
            'quantity': 'sum',
            'price': 'mean',
            'order_id': 'nunique'  # Number of unique orders
        }).reset_index()

        daily_demand.columns = ['date', 'sku', 'location', 'quantity', 'avg_price', 'num_orders']

        print(f"  - Aggregated to {len(daily_demand)} daily SKU-location records")
        print(f"  - Unique SKUs: {daily_demand['sku'].nunique()}")
        print(f"  - Unique Locations: {daily_demand['location'].nunique()}")

        return daily_demand

    def create_complete_time_series(self, daily_demand: pd.DataFrame) -> pd.DataFrame:
        """
        Create a complete time series with all dates for each SKU-location combination
        Fill missing dates with zero demand

        Args:
            daily_demand: Daily aggregated demand data

        Returns:
            Complete time series dataframe
        """
        print("Creating complete time series...")

        # Get date range
        min_date = daily_demand['date'].min()
        max_date = daily_demand['date'].max()

        # Create complete date range
        date_range = pd.date_range(start=min_date, end=max_date, freq='D')

        # Get all SKU-location combinations
        sku_locations = daily_demand[['sku', 'location']].drop_duplicates()

        # Create complete grid
        complete_ts = []
        for _, row in sku_locations.iterrows():
            for date in date_range:
                complete_ts.append({
                    'date': date.date(),
                    'sku': row['sku'],
                    'location': row['location']
                })

        complete_ts_df = pd.DataFrame(complete_ts)

        # Merge with actual demand
        complete_ts_df = complete_ts_df.merge(
            daily_demand,
            on=['date', 'sku', 'location'],
            how='left'
        )

        # Fill missing values
        complete_ts_df['quantity'] = complete_ts_df['quantity'].fillna(0)
        complete_ts_df['num_orders'] = complete_ts_df['num_orders'].fillna(0)
        complete_ts_df['avg_price'] = complete_ts_df.groupby(['sku', 'location'])['avg_price'].transform(
            lambda x: x.fillna(x.mean())
        )

        print(f"  - Created {len(complete_ts_df)} records across {len(date_range)} days")

        return complete_ts_df.sort_values(['sku', 'location', 'date']).reset_index(drop=True)

    def engineer_features(self, ts_df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer time-series features for demand forecasting

        Args:
            ts_df: Complete time series dataframe

        Returns:
            Dataframe with engineered features
        """
        print("Engineering features...")

        df = ts_df.copy()
        df['date'] = pd.to_datetime(df['date'])

        # Time-based features
        df['day_of_week'] = df['date'].dt.dayofweek
        df['day_of_month'] = df['date'].dt.day
        df['week_of_year'] = df['date'].dt.isocalendar().week
        df['month'] = df['date'].dt.month
        df['quarter'] = df['date'].dt.quarter
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)

        # Lag features (previous demand)
        for lag in [1, 2, 3, 7, 14, 21, 28]:
            df[f'quantity_lag_{lag}'] = df.groupby(['sku', 'location'])['quantity'].shift(lag)

        # Rolling statistics
        for window in [7, 14, 28]:
            df[f'quantity_rolling_mean_{window}'] = df.groupby(['sku', 'location'])['quantity'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            ).shift(1)

            df[f'quantity_rolling_std_{window}'] = df.groupby(['sku', 'location'])['quantity'].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            ).shift(1)

            df[f'quantity_rolling_max_{window}'] = df.groupby(['sku', 'location'])['quantity'].transform(
                lambda x: x.rolling(window=window, min_periods=1).max()
            ).shift(1)

        # Exponential moving average
        df['quantity_ema_7'] = df.groupby(['sku', 'location'])['quantity'].transform(
            lambda x: x.ewm(span=7, adjust=False).mean()
        ).shift(1)

        # Trend features
        df['days_since_start'] = (df['date'] - df.groupby(['sku', 'location'])['date'].transform('min')).dt.days

        # Price features
        df['price_lag_1'] = df.groupby(['sku', 'location'])['avg_price'].shift(1)

        # Fill NaN values from feature engineering
        df = df.fillna(0)

        print(f"  - Created {len(df.columns)} features")

        return df

    def prepare_train_test_split(self, df: pd.DataFrame, test_days: int = 14) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data into train and test sets using time-based split

        Args:
            df: Dataframe with features
            test_days: Number of days to use for testing

        Returns:
            Tuple of (train_df, test_df)
        """
        print(f"Splitting data (last {test_days} days for testing)...")

        max_date = df['date'].max()
        split_date = max_date - timedelta(days=test_days)

        train_df = df[df['date'] <= split_date].copy()
        test_df = df[df['date'] > split_date].copy()

        print(f"  - Train: {len(train_df)} records ({train_df['date'].min()} to {train_df['date'].max()})")
        print(f"  - Test: {len(test_df)} records ({test_df['date'].min()} to {test_df['date'].max()})")

        return train_df, test_df

    def get_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """Get list of feature columns for modeling"""
        exclude_cols = ['date', 'sku', 'location', 'quantity', 'num_orders']
        return [col for col in df.columns if col not in exclude_cols]

    def train_model(self, train_df: pd.DataFrame, sku: str, location: str) -> xgb.XGBRegressor:
        """
        Train XGBoost model for a specific SKU-location combination

        Args:
            train_df: Training dataframe
            sku: SKU to train for
            location: Location to train for

        Returns:
            Trained XGBoost model
        """
        # Filter data for this SKU-location
        data = train_df[(train_df['sku'] == sku) & (train_df['location'] == location)].copy()

        if len(data) < 14:  # Need minimum data
            return None

        # Prepare features and target
        feature_cols = self.get_feature_columns(data)
        X = data[feature_cols]
        y = data['quantity']

        # Train XGBoost model
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            objective='reg:squarederror'
        )

        model.fit(X, y, verbose=False)

        return model

    def train_all_models(self, train_df: pd.DataFrame) -> Dict[str, xgb.XGBRegressor]:
        """
        Train models for all SKU-location combinations

        Args:
            train_df: Training dataframe

        Returns:
            Dictionary of trained models
        """
        print("\nTraining XGBoost models for each SKU-location...")

        sku_locations = train_df[['sku', 'location']].drop_duplicates()
        models = {}

        for idx, row in sku_locations.iterrows():
            sku = row['sku']
            location = row['location']
            model_key = f"{sku}_{location}"

            model = self.train_model(train_df, sku, location)

            if model is not None:
                models[model_key] = model

                # Store feature importance
                feature_cols = self.get_feature_columns(train_df)
                importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                self.feature_importance[model_key] = importance

        print(f"  - Trained {len(models)} models successfully")
        self.models = models

        return models

    def evaluate_models(self, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Evaluate trained models on test set

        Args:
            test_df: Test dataframe

        Returns:
            Dataframe with evaluation metrics
        """
        print("\nEvaluating models on test set...")

        metrics_list = []
        feature_cols = self.get_feature_columns(test_df)

        for model_key, model in self.models.items():
            sku, location = model_key.rsplit('_', 1)

            # Filter test data
            test_data = test_df[(test_df['sku'] == sku) & (test_df['location'] == location)].copy()

            if len(test_data) == 0:
                continue

            # Make predictions
            X_test = test_data[feature_cols]
            y_test = test_data['quantity']
            y_pred = model.predict(X_test)
            y_pred = np.maximum(y_pred, 0)  # Ensure non-negative predictions

            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            # MAPE (handle zero values)
            mask = y_test > 0
            mape = mean_absolute_percentage_error(y_test[mask], y_pred[mask]) * 100 if mask.sum() > 0 else np.nan

            metrics_list.append({
                'sku': sku,
                'location': location,
                'mae': mae,
                'rmse': rmse,
                'mape': mape,
                'mean_actual': y_test.mean(),
                'mean_predicted': y_pred.mean()
            })

        metrics_df = pd.DataFrame(metrics_list)
        self.metrics = metrics_df

        print(f"\n  Overall Performance:")
        print(f"    - Average MAE: {metrics_df['mae'].mean():.2f}")
        print(f"    - Average RMSE: {metrics_df['rmse'].mean():.2f}")
        print(f"    - Average MAPE: {metrics_df['mape'].mean():.2f}%")

        return metrics_df

    def forecast_future(self, df: pd.DataFrame, forecast_days: int = 30) -> pd.DataFrame:
        """
        Generate future demand forecasts

        Args:
            df: Historical dataframe with features
            forecast_days: Number of days to forecast

        Returns:
            Dataframe with forecasts
        """
        print(f"\nGenerating {forecast_days}-day forecasts...")

        forecasts_list = []
        feature_cols = self.get_feature_columns(df)

        for model_key, model in self.models.items():
            sku, location = model_key.rsplit('_', 1)

            # Get last known data for this SKU-location
            sku_location_data = df[(df['sku'] == sku) & (df['location'] == location)].copy()

            if len(sku_location_data) == 0:
                continue

            # Get the last date
            last_date = sku_location_data['date'].max()

            # Generate future dates
            future_dates = pd.date_range(
                start=last_date + timedelta(days=1),
                periods=forecast_days,
                freq='D'
            )

            # Create forecast dataframe
            forecast_rows = []

            for future_date in future_dates:
                # Create a row with the same structure
                row = {
                    'date': future_date,
                    'sku': sku,
                    'location': location
                }

                # Add time-based features
                row['day_of_week'] = future_date.dayofweek
                row['day_of_month'] = future_date.day
                row['week_of_year'] = future_date.isocalendar().week
                row['month'] = future_date.month
                row['quarter'] = future_date.quarter
                row['is_weekend'] = int(future_date.dayofweek in [5, 6])
                row['is_month_start'] = int(future_date.is_month_start)
                row['is_month_end'] = int(future_date.is_month_end)

                # Use last known values for lag and rolling features
                last_row = sku_location_data.iloc[-1]
                for col in feature_cols:
                    if col not in row:
                        row[col] = last_row[col] if col in last_row else 0

                forecast_rows.append(row)

            forecast_df = pd.DataFrame(forecast_rows)

            # Make predictions
            X_forecast = forecast_df[feature_cols]
            predictions = model.predict(X_forecast)
            predictions = np.maximum(predictions, 0)  # Ensure non-negative

            forecast_df['predicted_quantity'] = predictions
            forecasts_list.append(forecast_df[['date', 'sku', 'location', 'predicted_quantity']])

        all_forecasts = pd.concat(forecasts_list, ignore_index=True)

        print(f"  - Generated forecasts for {all_forecasts['sku'].nunique()} SKUs")
        print(f"  - Total forecast records: {len(all_forecasts)}")

        return all_forecasts

    def save_models(self, filepath: str):
        """Save trained models to disk"""
        joblib.dump({
            'models': self.models,
            'feature_importance': self.feature_importance,
            'metrics': self.metrics
        }, filepath)
        print(f"\nModels saved to {filepath}")

    def load_models(self, filepath: str):
        """Load trained models from disk"""
        data = joblib.load(filepath)
        self.models = data['models']
        self.feature_importance = data['feature_importance']
        self.metrics = data['metrics']
        print(f"\nModels loaded from {filepath}")
