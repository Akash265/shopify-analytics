"""
Ensemble Forecasting Model: XGBoost + Prophet
Advanced demand forecasting with hybrid machine learning approach
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import xgboost as xgb
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
import joblib
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Advanced feature engineering for time series forecasting
    Implements lag, rolling, and temporal features
    """

    @staticmethod
    def create_lag_features(df: pd.DataFrame, target_col: str = 'quantity',
                           lags: List[int] = None, group_cols: List[str] = None) -> pd.DataFrame:
        """
        Create lag features for time series data

        Args:
            df: Input dataframe
            target_col: Target column to create lags for
            lags: List of lag periods (e.g., [1, 7, 14, 28])
            group_cols: Columns to group by (e.g., ['sku', 'location'])

        Returns:
            DataFrame with lag features
        """
        if lags is None:
            lags = [1, 2, 3, 7, 14, 21, 28]

        df = df.copy()

        if group_cols:
            for lag in lags:
                df[f'{target_col}_lag_{lag}'] = df.groupby(group_cols)[target_col].shift(lag)
        else:
            for lag in lags:
                df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)

        return df

    @staticmethod
    def create_rolling_features(df: pd.DataFrame, target_col: str = 'quantity',
                               windows: List[int] = None, group_cols: List[str] = None) -> pd.DataFrame:
        """
        Create rolling window statistics

        Args:
            df: Input dataframe
            target_col: Target column
            windows: Window sizes (e.g., [7, 14, 28])
            group_cols: Columns to group by

        Returns:
            DataFrame with rolling features
        """
        if windows is None:
            windows = [7, 14, 28]

        df = df.copy()

        for window in windows:
            if group_cols:
                # Rolling mean
                df[f'{target_col}_rolling_mean_{window}'] = df.groupby(group_cols)[target_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).mean()
                ).shift(1)

                # Rolling std
                df[f'{target_col}_rolling_std_{window}'] = df.groupby(group_cols)[target_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).std()
                ).shift(1)

                # Rolling max
                df[f'{target_col}_rolling_max_{window}'] = df.groupby(group_cols)[target_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).max()
                ).shift(1)

                # Rolling min
                df[f'{target_col}_rolling_min_{window}'] = df.groupby(group_cols)[target_col].transform(
                    lambda x: x.rolling(window=window, min_periods=1).min()
                ).shift(1)

            else:
                df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(
                    window=window, min_periods=1
                ).mean().shift(1)

                df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(
                    window=window, min_periods=1
                ).std().shift(1)

                df[f'{target_col}_rolling_max_{window}'] = df[target_col].rolling(
                    window=window, min_periods=1
                ).max().shift(1)

                df[f'{target_col}_rolling_min_{window}'] = df[target_col].rolling(
                    window=window, min_periods=1
                ).min().shift(1)

        return df

    @staticmethod
    def create_temporal_features(df: pd.DataFrame, date_col: str = 'date') -> pd.DataFrame:
        """
        Create temporal features from date column

        Args:
            df: Input dataframe
            date_col: Date column name

        Returns:
            DataFrame with temporal features
        """
        df = df.copy()
        df[date_col] = pd.to_datetime(df[date_col])

        # Basic temporal features
        df['day_of_week'] = df[date_col].dt.dayofweek
        df['day_of_month'] = df[date_col].dt.day
        df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)
        df['month'] = df[date_col].dt.month
        df['quarter'] = df[date_col].dt.quarter
        df['year'] = df[date_col].dt.year

        # Binary indicators
        df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        df['is_month_start'] = df[date_col].dt.is_month_start.astype(int)
        df['is_month_end'] = df[date_col].dt.is_month_end.astype(int)
        df['is_quarter_start'] = df[date_col].dt.is_quarter_start.astype(int)
        df['is_quarter_end'] = df[date_col].dt.is_quarter_end.astype(int)

        # Cyclical encoding (sine/cosine transformations)
        df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
        df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

        return df

    @staticmethod
    def create_exponential_features(df: pd.DataFrame, target_col: str = 'quantity',
                                   spans: List[int] = None, group_cols: List[str] = None) -> pd.DataFrame:
        """
        Create exponential moving average features

        Args:
            df: Input dataframe
            target_col: Target column
            spans: EMA span periods
            group_cols: Columns to group by

        Returns:
            DataFrame with EMA features
        """
        if spans is None:
            spans = [7, 14, 28]

        df = df.copy()

        for span in spans:
            if group_cols:
                df[f'{target_col}_ema_{span}'] = df.groupby(group_cols)[target_col].transform(
                    lambda x: x.ewm(span=span, adjust=False).mean()
                ).shift(1)
            else:
                df[f'{target_col}_ema_{span}'] = df[target_col].ewm(
                    span=span, adjust=False
                ).mean().shift(1)

        return df

    @classmethod
    def engineer_all_features(cls, df: pd.DataFrame, target_col: str = 'quantity',
                            date_col: str = 'date', group_cols: List[str] = None) -> pd.DataFrame:
        """
        Apply all feature engineering transformations

        Args:
            df: Input dataframe
            target_col: Target column
            date_col: Date column
            group_cols: Grouping columns

        Returns:
            DataFrame with all engineered features
        """
        print("🔧 Engineering features...")

        # Temporal features
        df = cls.create_temporal_features(df, date_col)
        print("   ✓ Temporal features created")

        # Lag features
        df = cls.create_lag_features(df, target_col, group_cols=group_cols)
        print("   ✓ Lag features created")

        # Rolling features
        df = cls.create_rolling_features(df, target_col, group_cols=group_cols)
        print("   ✓ Rolling features created")

        # Exponential features
        df = cls.create_exponential_features(df, target_col, group_cols=group_cols)
        print("   ✓ Exponential features created")

        # Add trend feature
        if group_cols:
            df['days_since_start'] = df.groupby(group_cols).cumcount()
        else:
            df['days_since_start'] = range(len(df))

        # Fill NaN values
        df = df.fillna(0)

        print(f"   ✓ Total features: {len(df.columns)}")

        return df


class EnsembleForecaster:
    """
    Ensemble forecasting model combining XGBoost and Prophet
    """

    def __init__(self, forecast_horizon: int = 30, ensemble_weights: Dict[str, float] = None):
        """
        Initialize ensemble forecaster

        Args:
            forecast_horizon: Number of days to forecast
            ensemble_weights: Weights for combining models (default: {'xgboost': 0.6, 'prophet': 0.4})
        """
        self.forecast_horizon = forecast_horizon
        self.ensemble_weights = ensemble_weights or {'xgboost': 0.6, 'prophet': 0.4}
        self.xgb_models = {}
        self.prophet_models = {}
        self.feature_importance = {}
        self.metrics = {}
        self.feature_engineer = FeatureEngineer()

    def prepare_data(self, daily_demand: pd.DataFrame) -> pd.DataFrame:
        """
        Prepare and create complete time series

        Args:
            daily_demand: Daily demand data with columns [date, sku, location, quantity]

        Returns:
            Complete time series dataframe
        """
        print("📊 Preparing data...")

        # Ensure date is datetime
        daily_demand['date'] = pd.to_datetime(daily_demand['date'])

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
                    'date': date,
                    'sku': row['sku'],
                    'location': row['location']
                })

        complete_ts_df = pd.DataFrame(complete_ts)

        # Merge with actual demand
        complete_ts_df = complete_ts_df.merge(
            daily_demand[['date', 'sku', 'location', 'quantity']],
            on=['date', 'sku', 'location'],
            how='left'
        )

        # Fill missing quantities with 0
        complete_ts_df['quantity'] = complete_ts_df['quantity'].fillna(0)

        print(f"   ✓ Created complete time series: {len(complete_ts_df)} records")

        return complete_ts_df.sort_values(['sku', 'location', 'date']).reset_index(drop=True)

    def train_xgboost_model(self, train_df: pd.DataFrame, sku: str, location: str,
                           feature_cols: List[str]) -> Optional[xgb.XGBRegressor]:
        """Train XGBoost model for specific SKU-location"""
        data = train_df[(train_df['sku'] == sku) & (train_df['location'] == location)].copy()

        if len(data) < 14:
            return None

        X = data[feature_cols]
        y = data['quantity']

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

    def train_prophet_model(self, train_df: pd.DataFrame, sku: str, location: str) -> Optional[Prophet]:
        """Train Prophet model for specific SKU-location"""
        data = train_df[(train_df['sku'] == sku) & (train_df['location'] == location)].copy()

        if len(data) < 14:
            return None

        # Prepare Prophet dataframe
        prophet_df = data[['date', 'quantity']].rename(columns={'date': 'ds', 'quantity': 'y'})

        # Initialize and train Prophet
        model = Prophet(
            yearly_seasonality=False,
            weekly_seasonality=True,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.05
        )

        model.fit(prophet_df)
        return model

    def train_ensemble(self, train_df: pd.DataFrame, feature_cols: List[str]):
        """
        Train both XGBoost and Prophet models for all SKU-location combinations

        Args:
            train_df: Training dataframe with engineered features
            feature_cols: List of feature columns for XGBoost
        """
        print("\n🤖 Training ensemble models (XGBoost + Prophet)...")

        sku_locations = train_df[['sku', 'location']].drop_duplicates()
        xgb_count = 0
        prophet_count = 0

        for idx, row in sku_locations.iterrows():
            sku = row['sku']
            location = row['location']
            model_key = f"{sku}_{location}"

            # Train XGBoost
            xgb_model = self.train_xgboost_model(train_df, sku, location, feature_cols)
            if xgb_model:
                self.xgb_models[model_key] = xgb_model
                xgb_count += 1

                # Store feature importance
                importance = pd.DataFrame({
                    'feature': feature_cols,
                    'importance': xgb_model.feature_importances_
                }).sort_values('importance', ascending=False)
                self.feature_importance[model_key] = importance

            # Train Prophet
            prophet_model = self.train_prophet_model(train_df, sku, location)
            if prophet_model:
                self.prophet_models[model_key] = prophet_model
                prophet_count += 1

        print(f"   ✓ XGBoost models trained: {xgb_count}")
        print(f"   ✓ Prophet models trained: {prophet_count}")

    def predict_ensemble(self, model_key: str, test_data: pd.DataFrame,
                        feature_cols: List[str]) -> np.ndarray:
        """
        Generate ensemble predictions combining XGBoost and Prophet

        Args:
            model_key: SKU_location key
            test_data: Test dataframe
            feature_cols: Feature columns for XGBoost

        Returns:
            Ensemble predictions
        """
        predictions = []

        # XGBoost predictions
        xgb_pred = None
        if model_key in self.xgb_models:
            X_test = test_data[feature_cols]
            xgb_pred = self.xgb_models[model_key].predict(X_test)
            xgb_pred = np.maximum(xgb_pred, 0)

        # Prophet predictions
        prophet_pred = None
        if model_key in self.prophet_models:
            prophet_df = test_data[['date']].rename(columns={'date': 'ds'})
            prophet_forecast = self.prophet_models[model_key].predict(prophet_df)
            prophet_pred = prophet_forecast['yhat'].values
            prophet_pred = np.maximum(prophet_pred, 0)

        # Ensemble combination
        if xgb_pred is not None and prophet_pred is not None:
            ensemble_pred = (self.ensemble_weights['xgboost'] * xgb_pred +
                           self.ensemble_weights['prophet'] * prophet_pred)
        elif xgb_pred is not None:
            ensemble_pred = xgb_pred
        elif prophet_pred is not None:
            ensemble_pred = prophet_pred
        else:
            ensemble_pred = np.zeros(len(test_data))

        return ensemble_pred

    def evaluate(self, test_df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Evaluate ensemble models on test set"""
        print("\n📊 Evaluating ensemble models...")

        metrics_list = []

        for model_key in self.xgb_models.keys():
            sku, location = model_key.rsplit('_', 1)
            test_data = test_df[(test_df['sku'] == sku) & (test_df['location'] == location)].copy()

            if len(test_data) == 0:
                continue

            # Get ensemble predictions
            y_pred = self.predict_ensemble(model_key, test_data, feature_cols)
            y_test = test_data['quantity'].values

            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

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

        print(f"\n   📈 Ensemble Performance:")
        print(f"      - Average MAE: {metrics_df['mae'].mean():.2f}")
        print(f"      - Average RMSE: {metrics_df['rmse'].mean():.2f}")
        print(f"      - Average MAPE: {metrics_df['mape'].mean():.2f}%")

        return metrics_df

    def forecast(self, df: pd.DataFrame, feature_cols: List[str], forecast_days: int = 30) -> pd.DataFrame:
        """
        Generate future forecasts using ensemble

        Args:
            df: Historical dataframe with features
            feature_cols: Feature columns
            forecast_days: Number of days to forecast

        Returns:
            Forecast dataframe
        """
        print(f"\n🔮 Generating {forecast_days}-day ensemble forecasts...")

        forecasts_list = []

        for model_key in self.xgb_models.keys():
            sku, location = model_key.rsplit('_', 1)
            sku_data = df[(df['sku'] == sku) & (df['location'] == location)].copy()

            if len(sku_data) == 0:
                continue

            last_date = sku_data['date'].max()
            future_dates = pd.date_range(start=last_date + timedelta(days=1),
                                        periods=forecast_days, freq='D')

            # Generate future features
            forecast_rows = []
            for future_date in future_dates:
                row = {'date': future_date, 'sku': sku, 'location': location}

                # Temporal features
                row.update({
                    'day_of_week': future_date.dayofweek,
                    'day_of_month': future_date.day,
                    'week_of_year': future_date.isocalendar().week,
                    'month': future_date.month,
                    'quarter': future_date.quarter,
                    'year': future_date.year,
                    'is_weekend': int(future_date.dayofweek in [5, 6]),
                    'is_month_start': int(future_date.is_month_start),
                    'is_month_end': int(future_date.is_month_end),
                    'day_of_week_sin': np.sin(2 * np.pi * future_date.dayofweek / 7),
                    'day_of_week_cos': np.cos(2 * np.pi * future_date.dayofweek / 7),
                    'month_sin': np.sin(2 * np.pi * future_date.month / 12),
                    'month_cos': np.cos(2 * np.pi * future_date.month / 12),
                })

                # Use last known values for other features
                last_row = sku_data.iloc[-1]
                for col in feature_cols:
                    if col not in row:
                        row[col] = last_row.get(col, 0)

                forecast_rows.append(row)

            forecast_df = pd.DataFrame(forecast_rows)

            # Get ensemble predictions
            predictions = self.predict_ensemble(model_key, forecast_df, feature_cols)

            forecast_df['predicted_quantity'] = predictions
            forecasts_list.append(forecast_df[['date', 'sku', 'location', 'predicted_quantity']])

        all_forecasts = pd.concat(forecasts_list, ignore_index=True)

        print(f"   ✓ Forecasts generated for {all_forecasts['sku'].nunique()} SKUs")

        return all_forecasts

    def save_models(self, filepath: str):
        """Save all models to disk"""
        joblib.dump({
            'xgb_models': self.xgb_models,
            'prophet_models': self.prophet_models,
            'feature_importance': self.feature_importance,
            'metrics': self.metrics,
            'ensemble_weights': self.ensemble_weights
        }, filepath)
        print(f"\n💾 Models saved to {filepath}")

    def load_models(self, filepath: str):
        """Load models from disk"""
        data = joblib.load(filepath)
        self.xgb_models = data['xgb_models']
        self.prophet_models = data['prophet_models']
        self.feature_importance = data['feature_importance']
        self.metrics = data['metrics']
        self.ensemble_weights = data['ensemble_weights']
        print(f"\n📂 Models loaded from {filepath}")
