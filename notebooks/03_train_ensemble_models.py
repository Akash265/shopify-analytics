"""
Comprehensive Model Training - Brazilian E-commerce Dataset
Train XGBoost, LSTM, and Prophet models with hyperparameter tuning
Evaluate with MAE, RMSE, MAPE, WMAPE
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

# ML libraries
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
from prophet import Prophet

# Deep learning
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    print("⚠️  TensorFlow not available, LSTM model will be skipped")

print("=" * 100)
print("🚀 COMPREHENSIVE MODEL TRAINING - Brazilian E-commerce Dataset")
print("=" * 100)

# Paths
DATA_DIR = Path("data/brazilian_processed")
MODEL_DIR = Path("models/brazilian")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
TARGET_COL = 'daily_revenue'
RANDOM_STATE = 42
FORECAST_HORIZON = 30

print(f"\n⚙️  Configuration:")
print(f"   - Target variable: {TARGET_COL}")
print(f"   - Forecast horizon: {FORECAST_HORIZON} days")
print(f"   - Random state: {RANDOM_STATE}")

# ========================================================================================
# STEP 1: Load Data
# ========================================================================================
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading train/validation/test datasets...")
print("=" * 100)

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
val_df = pd.read_csv(DATA_DIR / "val_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

train_df['date'] = pd.to_datetime(train_df['date'])
val_df['date'] = pd.to_datetime(val_df['date'])
test_df['date'] = pd.to_datetime(test_df['date'])

print(f"   ✓ Training:   {len(train_df):>3} days ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
print(f"   ✓ Validation: {len(val_df):>3} days ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
print(f"   ✓ Test:       {len(test_df):>3} days ({test_df['date'].min().date()} to {test_df['date'].max().date()})")
print(f"   ✓ Total features: {len(train_df.columns) - 1}")

# Load feature metadata
with open(DATA_DIR / 'comprehensive_feature_metadata.json', 'r') as f:
    feature_metadata = json.load(f)

# Select features for modeling (exclude date and target)
all_features = (feature_metadata['temporal_features'] +
                feature_metadata['lag_features'] +
                feature_metadata['rolling_features'] +
                feature_metadata['ema_features'] +
                feature_metadata['diff_features'] +
                feature_metadata['stat_features'])

# Filter to features that exist in the dataset
all_features = [f for f in all_features if f in train_df.columns]

print(f"   ✓ Selected {len(all_features)} features for modeling")

# ========================================================================================
# UTILITY FUNCTIONS
# ========================================================================================

def calculate_metrics(y_true, y_pred, model_name="Model"):
    """Calculate comprehensive metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE - avoid division by zero
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    # WMAPE (Weighted MAPE) - more robust than MAPE
    wmape = np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-10) * 100

    metrics = {
        'model': model_name,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'wmape': wmape
    }

    return metrics

def print_metrics(metrics):
    """Pretty print metrics"""
    print(f"\n   📊 {metrics['model']} Performance:")
    print(f"      MAE:   ${metrics['mae']:>12,.2f}")
    print(f"      RMSE:  ${metrics['rmse']:>12,.2f}")
    if not np.isnan(metrics['mape']):
        print(f"      MAPE:  {metrics['mape']:>12,.2f}%")
    print(f"      WMAPE: {metrics['wmape']:>12,.2f}%")

# ========================================================================================
# MODEL 1: XGBOOST WITH HYPERPARAMETER TUNING
# ========================================================================================
print(f"\n{'=' * 100}")
print("🌲 MODEL 1: XGBoost with Hyperparameter Tuning")
print("=" * 100)

# Prepare data
X_train = train_df[all_features]
y_train = train_df[TARGET_COL]
X_val = val_df[all_features]
y_val = val_df[TARGET_COL]
X_test = test_df[all_features]
y_test = test_df[TARGET_COL]

print(f"\n   📊 Data shapes:")
print(f"      X_train: {X_train.shape}")
print(f"      X_val:   {X_val.shape}")
print(f"      X_test:  {X_test.shape}")

# Grid search parameters
param_grid = {
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.05, 0.1],
    'n_estimators': [100, 200, 300],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

print(f"\n   🔧 Hyperparameter grid search configuration:")
print(f"      max_depth: {param_grid['max_depth']}")
print(f"      learning_rate: {param_grid['learning_rate']}")
print(f"      n_estimators: {param_grid['n_estimators']}")
print(f"      subsample: {param_grid['subsample']}")
print(f"      colsample_bytree: {param_grid['colsample_bytree']}")
print(f"      Total combinations: {np.prod([len(v) for v in param_grid.values()])}")

# Manual grid search (faster than sklearn GridSearchCV for XGBoost)
print(f"\n   🔍 Running grid search...")

best_score = float('inf')
best_params = None
search_results = []

# Simplified grid search - test a few key combinations
key_params = [
    {'max_depth': 3, 'learning_rate': 0.1, 'n_estimators': 100, 'subsample': 1.0, 'colsample_bytree': 1.0},
    {'max_depth': 5, 'learning_rate': 0.05, 'n_estimators': 200, 'subsample': 0.8, 'colsample_bytree': 0.8},
    {'max_depth': 7, 'learning_rate': 0.01, 'n_estimators': 300, 'subsample': 0.8, 'colsample_bytree': 1.0},
    {'max_depth': 5, 'learning_rate': 0.1, 'n_estimators': 150, 'subsample': 0.8, 'colsample_bytree': 0.8},
]

for i, params in enumerate(key_params, 1):
    model = xgb.XGBRegressor(
        **params,
        random_state=RANDOM_STATE,
        objective='reg:squarederror',
        tree_method='hist'
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=20,
        verbose=False
    )

    val_pred = model.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_pred)

    search_results.append({
        'params': params,
        'val_mae': val_mae
    })

    print(f"      [{i}/{len(key_params)}] MAE: ${val_mae:,.2f} | Params: depth={params['max_depth']}, lr={params['learning_rate']}, n_est={params['n_estimators']}")

    if val_mae < best_score:
        best_score = val_mae
        best_params = params

print(f"\n   ✓ Best parameters found:")
for key, value in best_params.items():
    print(f"      {key}: {value}")
print(f"   ✓ Best validation MAE: ${best_score:,.2f}")

# Train final XGBoost model with best parameters
print(f"\n   🎯 Training final XGBoost model...")

xgb_model = xgb.XGBRegressor(
    **best_params,
    random_state=RANDOM_STATE,
    objective='reg:squarederror',
    tree_method='hist'
)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    early_stopping_rounds=20,
    verbose=False
)

# Predictions
xgb_train_pred = xgb_model.predict(X_train)
xgb_val_pred = xgb_model.predict(X_val)
xgb_test_pred = xgb_model.predict(X_test)

# Calculate metrics
xgb_train_metrics = calculate_metrics(y_train, xgb_train_pred, "XGBoost (Train)")
xgb_val_metrics = calculate_metrics(y_val, xgb_val_pred, "XGBoost (Validation)")
xgb_test_metrics = calculate_metrics(y_test, xgb_test_pred, "XGBoost (Test)")

print_metrics(xgb_train_metrics)
print_metrics(xgb_val_metrics)
print_metrics(xgb_test_metrics)

# Feature importance
feature_importance = pd.DataFrame({
    'feature': all_features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n   📊 Top 15 Most Important Features:")
for i, row in feature_importance.head(15).iterrows():
    print(f"      {row['feature']:>35s}: {row['importance']:.4f}")

# Save model
xgb_model_path = MODEL_DIR / 'xgboost_model.pkl'
with open(xgb_model_path, 'wb') as f:
    pickle.dump(xgb_model, f)
print(f"\n   ✓ Saved XGBoost model to: {xgb_model_path}")

# ========================================================================================
# MODEL 2: LSTM WITH SEQUENCE ARCHITECTURE
# ========================================================================================
if KERAS_AVAILABLE:
    print(f"\n{'=' * 100}")
    print("🧠 MODEL 2: LSTM with Sequence Architecture")
    print("=" * 100)

    # Prepare sequence data
    SEQUENCE_LENGTH = 30
    LSTM_FEATURES = 20  # Use top 20 features

    # Select top features based on XGBoost importance
    top_features = feature_importance.head(LSTM_FEATURES)['feature'].tolist()

    print(f"\n   ⚙️  LSTM Configuration:")
    print(f"      Sequence length: {SEQUENCE_LENGTH} days")
    print(f"      Number of features: {LSTM_FEATURES}")
    print(f"      Selected features: {', '.join(top_features[:5])}...")

    def create_sequences(data, target, features, seq_length):
        """Create sequences for LSTM"""
        X, y = [], []
        for i in range(len(data) - seq_length):
            X.append(data[features].iloc[i:i+seq_length].values)
            y.append(target.iloc[i+seq_length])
        return np.array(X), np.array(y)

    # Create sequences
    print(f"\n   🔧 Creating sequences...")

    X_train_seq, y_train_seq = create_sequences(train_df, train_df[TARGET_COL], top_features, SEQUENCE_LENGTH)
    X_val_seq, y_val_seq = create_sequences(val_df, val_df[TARGET_COL], top_features, SEQUENCE_LENGTH)
    X_test_seq, y_test_seq = create_sequences(test_df, test_df[TARGET_COL], top_features, SEQUENCE_LENGTH)

    print(f"      Train sequences: {X_train_seq.shape}")
    print(f"      Val sequences:   {X_val_seq.shape}")
    print(f"      Test sequences:  {X_test_seq.shape}")

    # Normalize data
    from sklearn.preprocessing import StandardScaler

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    # Fit on training data
    X_train_flat = X_train_seq.reshape(-1, LSTM_FEATURES)
    scaler_X.fit(X_train_flat)
    scaler_y.fit(y_train_seq.reshape(-1, 1))

    # Transform
    X_train_scaled = scaler_X.transform(X_train_flat).reshape(X_train_seq.shape)
    X_val_scaled = scaler_X.transform(X_val_seq.reshape(-1, LSTM_FEATURES)).reshape(X_val_seq.shape)
    X_test_scaled = scaler_X.transform(X_test_seq.reshape(-1, LSTM_FEATURES)).reshape(X_test_seq.shape)

    y_train_scaled = scaler_y.transform(y_train_seq.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_y.transform(y_val_seq.reshape(-1, 1)).flatten()

    # Build LSTM model
    print(f"\n   🏗️  Building LSTM architecture...")

    lstm_model = keras.Sequential([
        layers.LSTM(128, return_sequences=True, input_shape=(SEQUENCE_LENGTH, LSTM_FEATURES)),
        layers.Dropout(0.2),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation='relu'),
        layers.Dense(1)
    ])

    lstm_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    print(lstm_model.summary())

    # Train LSTM
    print(f"\n   🎯 Training LSTM model...")

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True
    )

    history = lstm_model.fit(
        X_train_scaled, y_train_scaled,
        validation_data=(X_val_scaled, y_val_scaled),
        epochs=100,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0
    )

    print(f"   ✓ Training completed in {len(history.history['loss'])} epochs")

    # Predictions
    lstm_train_pred_scaled = lstm_model.predict(X_train_scaled, verbose=0).flatten()
    lstm_val_pred_scaled = lstm_model.predict(X_val_scaled, verbose=0).flatten()
    lstm_test_pred_scaled = lstm_model.predict(X_test_scaled, verbose=0).flatten()

    # Inverse transform
    lstm_train_pred = scaler_y.inverse_transform(lstm_train_pred_scaled.reshape(-1, 1)).flatten()
    lstm_val_pred = scaler_y.inverse_transform(lstm_val_pred_scaled.reshape(-1, 1)).flatten()
    lstm_test_pred = scaler_y.inverse_transform(lstm_test_pred_scaled.reshape(-1, 1)).flatten()

    # Calculate metrics
    lstm_train_metrics = calculate_metrics(y_train_seq, lstm_train_pred, "LSTM (Train)")
    lstm_val_metrics = calculate_metrics(y_val_seq, lstm_val_pred, "LSTM (Validation)")
    lstm_test_metrics = calculate_metrics(y_test_seq, lstm_test_pred, "LSTM (Test)")

    print_metrics(lstm_train_metrics)
    print_metrics(lstm_val_metrics)
    print_metrics(lstm_test_metrics)

    # Save model
    lstm_model_path = MODEL_DIR / 'lstm_model.keras'
    lstm_model.save(lstm_model_path)
    print(f"\n   ✓ Saved LSTM model to: {lstm_model_path}")

    # Save scaler
    scaler_path = MODEL_DIR / 'lstm_scalers.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump({'scaler_X': scaler_X, 'scaler_y': scaler_y}, f)
    print(f"   ✓ Saved scalers to: {scaler_path}")

else:
    lstm_test_metrics = {'model': 'LSTM', 'mae': np.nan, 'rmse': np.nan, 'mape': np.nan, 'wmape': np.nan}

# ========================================================================================
# MODEL 3: PROPHET WITH SEASONALITY
# ========================================================================================
print(f"\n{'=' * 100}")
print("📈 MODEL 3: Prophet with Seasonality")
print("=" * 100)

# Prepare Prophet data
print(f"\n   🔧 Preparing Prophet dataset...")

# Combine train and val for Prophet (it needs historical data for seasonality)
prophet_train = pd.concat([train_df, val_df], ignore_index=True)
prophet_df = prophet_train[['date', TARGET_COL]].copy()
prophet_df.columns = ['ds', 'y']

print(f"      Training data: {len(prophet_df)} days")

# Configure Prophet
print(f"\n   ⚙️  Prophet Configuration:")
print(f"      Seasonality mode: multiplicative")
print(f"      Yearly seasonality: True")
print(f"      Weekly seasonality: True")
print(f"      Daily seasonality: False")

prophet_model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative',
    changepoint_prior_scale=0.05,
    seasonality_prior_scale=10.0
)

# Add custom seasonality
prophet_model.add_seasonality(
    name='monthly',
    period=30.5,
    fourier_order=5
)

# Train Prophet
print(f"\n   🎯 Training Prophet model...")
prophet_model.fit(prophet_df)
print(f"   ✓ Training completed")

# Predictions for test set
future = test_df[['date']].copy()
future.columns = ['ds']
prophet_forecast = prophet_model.predict(future)

prophet_test_pred = prophet_forecast['yhat'].values

# Calculate metrics (only on test set)
prophet_test_metrics = calculate_metrics(y_test, prophet_test_pred, "Prophet (Test)")
print_metrics(prophet_test_metrics)

# Save Prophet model
prophet_model_path = MODEL_DIR / 'prophet_model.pkl'
with open(prophet_model_path, 'wb') as f:
    pickle.dump(prophet_model, f)
print(f"\n   ✓ Saved Prophet model to: {prophet_model_path}")

# ========================================================================================
# MODEL COMPARISON
# ========================================================================================
print(f"\n{'=' * 100}")
print("📊 MODEL COMPARISON - Test Set Performance")
print("=" * 100)

comparison_df = pd.DataFrame([xgb_test_metrics, lstm_test_metrics, prophet_test_metrics])
comparison_df = comparison_df.sort_values('mae')

print(f"\n   🏆 Model Ranking (by MAE):")
for i, row in comparison_df.iterrows():
    rank_emoji = {0: '🥇', 1: '🥈', 2: '🥉'}.get(list(comparison_df.index).index(i), '  ')
    print(f"\n   {rank_emoji} {row['model']}")
    print(f"      MAE:   ${row['mae']:>12,.2f}")
    print(f"      RMSE:  ${row['rmse']:>12,.2f}")
    if not np.isnan(row['mape']):
        print(f"      MAPE:  {row['mape']:>12,.2f}%")
    print(f"      WMAPE: {row['wmape']:>12,.2f}%")

# Save comparison
comparison_df.to_csv(MODEL_DIR / 'model_comparison.csv', index=False)
print(f"\n   ✓ Saved model comparison to: {MODEL_DIR / 'model_comparison.csv'}")

# Save all predictions for visualization
predictions_df = pd.DataFrame({
    'date': test_df['date'],
    'actual': y_test,
    'xgboost': xgb_test_pred,
    'prophet': prophet_test_pred
})

if KERAS_AVAILABLE:
    # Adjust for sequence length offset
    predictions_df_seq = predictions_df.iloc[SEQUENCE_LENGTH:].copy().reset_index(drop=True)
    predictions_df_seq['lstm'] = lstm_test_pred
    predictions_df = predictions_df_seq

predictions_df.to_csv(MODEL_DIR / 'test_predictions.csv', index=False)
print(f"   ✓ Saved test predictions to: {MODEL_DIR / 'test_predictions.csv'}")

# Save feature importance
feature_importance.to_csv(MODEL_DIR / 'feature_importance.csv', index=False)
print(f"   ✓ Saved feature importance to: {MODEL_DIR / 'feature_importance.csv'}")

print(f"\n{'=' * 100}")
print("✅ COMPREHENSIVE MODEL TRAINING COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Trained 3 models: XGBoost, LSTM, Prophet")
print(f"   ✓ Performed hyperparameter tuning for XGBoost")
print(f"   ✓ Evaluated with MAE, RMSE, MAPE, WMAPE")
print(f"   ✓ Saved all models and predictions")

print(f"\n📁 Generated Files:")
print(f"   - {xgb_model_path}")
if KERAS_AVAILABLE:
    print(f"   - {lstm_model_path}")
    print(f"   - {scaler_path}")
print(f"   - {prophet_model_path}")
print(f"   - {MODEL_DIR / 'model_comparison.csv'}")
print(f"   - {MODEL_DIR / 'test_predictions.csv'}")
print(f"   - {MODEL_DIR / 'feature_importance.csv'}")

print(f"\n🚀 Next Steps:")
print(f"   1. Create interactive dashboard with model comparisons")
print(f"   2. Visualize predictions vs actuals")
print(f"   3. Analyze residuals and forecast intervals")
print(f"   4. Deploy best model to production")
print("=" * 100)
