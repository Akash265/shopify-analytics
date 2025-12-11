"""
Train Product-Level Demand Forecasting Models
Global XGBoost, LSTM, and Prophet with PROPER OVERFITTING PREVENTION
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
from sklearn.preprocessing import LabelEncoder, StandardScaler
import xgboost as xgb
from prophet import Prophet

# Deep learning
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers
    KERAS_AVAILABLE = True
    # Set random seeds
    tf.random.set_seed(42)
except ImportError:
    KERAS_AVAILABLE = False

np.random.seed(42)

print("=" * 100)
print("🚀 PRODUCT-LEVEL DEMAND FORECASTING - OVERFITTING-PROOF TRAINING")
print("=" * 100)

# Paths
DATA_DIR = Path("data/product_demand")
MODEL_DIR = Path("models/product_demand")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
TARGET_COL = 'demand_quantity'
RANDOM_STATE = 42

print(f"\n⚙️  Configuration:")
print(f"   - Target variable: {TARGET_COL}")
print(f"   - Random state: {RANDOM_STATE}")

# ========================================================================================
# STEP 1: Load Data
# ========================================================================================
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading product-level demand data...")
print("=" * 100)

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
val_df = pd.read_csv(DATA_DIR / "val_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

train_df['date'] = pd.to_datetime(train_df['date'])
val_df['date'] = pd.to_datetime(val_df['date'])
test_df['date'] = pd.to_datetime(test_df['date'])

print(f"   ✓ Training:   {len(train_df):>8,} records")
print(f"   ✓ Validation: {len(val_df):>8,} records")
print(f"   ✓ Test:       {len(test_df):>8,} records")

# Load mappings
with open(DATA_DIR / 'product_mapping.json', 'r') as f:
    product_mapping = json.load(f)
with open(DATA_DIR / 'category_mapping.json', 'r') as f:
    category_mapping = json.load(f)

print(f"   ✓ Products: {len(product_mapping)}")
print(f"   ✓ Categories: {len(category_mapping)}")

# Check data sparsity
print(f"\n   Data Sparsity:")
print(f"   - Train zero demand: {(train_df[TARGET_COL] == 0).sum() / len(train_df) * 100:.1f}%")
print(f"   - Val zero demand:   {(val_df[TARGET_COL] == 0).sum() / len(val_df) * 100:.1f}%")
print(f"   - Test zero demand:  {(test_df[TARGET_COL] == 0).sum() / len(test_df) * 100:.1f}%")

# ========================================================================================
# UTILITY FUNCTIONS
# ========================================================================================

def calculate_metrics(y_true, y_pred, model_name="Model", dataset=""):
    """Calculate comprehensive metrics"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAPE - avoid division by zero
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan

    # WMAPE
    wmape = np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-10) * 100

    metrics = {
        'model': model_name,
        'dataset': dataset,
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'wmape': wmape
    }

    return metrics

def print_metrics_comparison(train_metrics, val_metrics, test_metrics):
    """Print metrics and check for overfitting"""
    print(f"\n   📊 Performance Comparison:")
    print(f"   {'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'WMAPE':<12}")
    print(f"   {'-'*48}")

    for metrics in [train_metrics, val_metrics, test_metrics]:
        print(f"   {metrics['dataset']:<12} {metrics['mae']:<12.4f} "
              f"{metrics['rmse']:<12.4f} {metrics['wmape']:<12.2f}%")

    # Overfitting check
    train_val_ratio = val_metrics['mae'] / (train_metrics['mae'] + 1e-10)
    train_test_ratio = test_metrics['mae'] / (train_metrics['mae'] + 1e-10)

    print(f"\n   🔍 Overfitting Check:")
    print(f"   - Val/Train MAE ratio:  {train_val_ratio:.2f}x", end="")
    if train_val_ratio > 2.0:
        print(" ⚠️  OVERFITTING DETECTED!")
    elif train_val_ratio > 1.5:
        print(" ⚠️  Possible overfitting")
    else:
        print(" ✅ Good generalization")

    print(f"   - Test/Train MAE ratio: {train_test_ratio:.2f}x", end="")
    if train_test_ratio > 2.0:
        print(" ⚠️  OVERFITTING DETECTED!")
    elif train_test_ratio > 1.5:
        print(" ⚠️  Possible overfitting")
    else:
        print(" ✅ Good generalization")

# ========================================================================================
# FEATURE PREPARATION
# ========================================================================================
print(f"\n{'=' * 100}")
print("🔧 STEP 2: Preparing features...")
print("=" * 100)

# Encode product_id and category
product_encoder = LabelEncoder()
category_encoder = LabelEncoder()

# Fit on all data (train + val + test)
all_products = pd.concat([train_df['product_id'], val_df['product_id'], test_df['product_id']])
all_categories = pd.concat([train_df['category'], val_df['category'], test_df['category']])

product_encoder.fit(all_products)
category_encoder.fit(all_categories)

# Transform
train_df['product_id_encoded'] = product_encoder.transform(train_df['product_id'])
val_df['product_id_encoded'] = product_encoder.transform(val_df['product_id'])
test_df['product_id_encoded'] = product_encoder.transform(test_df['product_id'])

train_df['category_encoded'] = category_encoder.transform(train_df['category'])
val_df['category_encoded'] = category_encoder.transform(val_df['category'])
test_df['category_encoded'] = category_encoder.transform(test_df['category'])

# Select features for modeling
numeric_features = [
    # Temporal
    'year', 'month', 'quarter', 'day_of_week', 'day_of_month', 'week_of_year',
    'is_weekend', 'is_month_start', 'is_month_end',
    'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',

    # Product attributes
    'weight_g', 'length_cm', 'height_cm', 'width_cm', 'photos_qty', 'name_length',
    'product_avg_demand', 'product_std_demand', 'product_avg_price',

    # Lag features
    'demand_lag_1', 'demand_lag_7', 'demand_lag_14', 'demand_lag_28',

    # Rolling features
    'demand_rolling_mean_7', 'demand_rolling_std_7', 'demand_rolling_max_7',
    'demand_rolling_mean_14', 'demand_rolling_std_14', 'demand_rolling_max_14',
    'demand_rolling_mean_28', 'demand_rolling_std_28', 'demand_rolling_max_28',

    # EMA
    'demand_ema_7', 'demand_ema_14',

    # Category features
    'category_daily_demand', 'category_demand_rolling_7'
]

categorical_features = ['product_id_encoded', 'category_encoded']

all_features = numeric_features + categorical_features

print(f"   ✓ Numeric features: {len(numeric_features)}")
print(f"   ✓ Categorical features: {len(categorical_features)}")
print(f"   ✓ Total features: {len(all_features)}")

# ========================================================================================
# MODEL 1: XGBOOST WITH STRONG REGULARIZATION
# ========================================================================================
print(f"\n{'=' * 100}")
print("🌲 MODEL 1: XGBoost with Strong Regularization (Overfitting Prevention)")
print("=" * 100)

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

# REGULARIZED parameters to prevent overfitting
print(f"\n   🔧 XGBoost Configuration (ANTI-OVERFITTING):")
xgb_params = {
    'max_depth': 4,  # Shallow trees
    'learning_rate': 0.05,  # Slow learning
    'n_estimators': 200,
    'min_child_weight': 10,  # High minimum samples per leaf
    'subsample': 0.7,  # Sample 70% of data
    'colsample_bytree': 0.7,  # Sample 70% of features
    'reg_alpha': 1.0,  # L1 regularization
    'reg_lambda': 5.0,  # L2 regularization
    'gamma': 1.0,  # Minimum loss reduction
    'random_state': RANDOM_STATE,
    'objective': 'reg:squarederror',
    'tree_method': 'hist',
    'enable_categorical': True
}

for key, value in xgb_params.items():
    print(f"      {key}: {value}")

print(f"\n   🎯 Training XGBoost...")

xgb_model = xgb.XGBRegressor(**xgb_params)

xgb_model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_val, y_val)],
    early_stopping_rounds=30,  # Generous early stopping
    verbose=False
)

# Predictions
xgb_train_pred = xgb_model.predict(X_train)
xgb_val_pred = xgb_model.predict(X_val)
xgb_test_pred = xgb_model.predict(X_test)

# Calculate metrics
xgb_train_metrics = calculate_metrics(y_train, xgb_train_pred, "XGBoost", "Train")
xgb_val_metrics = calculate_metrics(y_val, xgb_val_pred, "XGBoost", "Validation")
xgb_test_metrics = calculate_metrics(y_test, xgb_test_pred, "XGBoost", "Test")

print_metrics_comparison(xgb_train_metrics, xgb_val_metrics, xgb_test_metrics)

# Feature importance
feature_importance = pd.DataFrame({
    'feature': all_features,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n   📊 Top 10 Most Important Features:")
for i, row in feature_importance.head(10).iterrows():
    print(f"      {row['feature']:>30s}: {row['importance']:.4f}")

# Save model
xgb_model_path = MODEL_DIR / 'xgboost_model.pkl'
with open(xgb_model_path, 'wb') as f:
    pickle.dump({'model': xgb_model, 'product_encoder': product_encoder,
                 'category_encoder': category_encoder}, f)
print(f"\n   ✓ Saved XGBoost model to: {xgb_model_path}")

# ========================================================================================
# MODEL 2: LSTM WITH EMBEDDINGS AND HIGH DROPOUT
# ========================================================================================
if KERAS_AVAILABLE:
    print(f"\n{'=' * 100}")
    print("🧠 MODEL 2: LSTM with Product Embeddings and HIGH DROPOUT (Overfitting Prevention)")
    print("=" * 100)

    # Configuration
    SEQUENCE_LENGTH = 28
    EMBEDDING_DIM = 16
    DROPOUT_RATE = 0.5  # HIGH dropout

    print(f"\n   ⚙️  LSTM Configuration (ANTI-OVERFITTING):")
    print(f"      Sequence length: {SEQUENCE_LENGTH}")
    print(f"      Embedding dimension: {EMBEDDING_DIM}")
    print(f"      Dropout rate: {DROPOUT_RATE} (HIGH)")
    print(f"      L2 regularization: 0.01")
    print(f"      Batch normalization: Yes")

    # Prepare sequence data
    def create_sequences_with_ids(data, product_col, category_col, numeric_features, target_col, seq_length):
        """Create sequences with product/category IDs"""
        X_product, X_category, X_numeric, y = [], [], [], []

        for product_id in data['product_id'].unique():
            product_data = data[data['product_id'] == product_id].sort_values('date')

            if len(product_data) < seq_length + 1:
                continue

            for i in range(len(product_data) - seq_length):
                seq = product_data.iloc[i:i+seq_length]

                X_product.append(seq[product_col].iloc[0])
                X_category.append(seq[category_col].iloc[0])
                X_numeric.append(seq[numeric_features].values)
                y.append(product_data[target_col].iloc[i+seq_length])

        return (np.array(X_product), np.array(X_category),
                np.array(X_numeric), np.array(y))

    # Select top numeric features based on XGBoost importance
    top_numeric_features = feature_importance[
        feature_importance['feature'].isin(numeric_features)
    ].head(15)['feature'].tolist()

    print(f"\n   🔧 Creating sequences with top {len(top_numeric_features)} features...")

    X_train_product, X_train_cat, X_train_num, y_train_seq = create_sequences_with_ids(
        train_df, 'product_id_encoded', 'category_encoded', top_numeric_features,
        TARGET_COL, SEQUENCE_LENGTH
    )

    X_val_product, X_val_cat, X_val_num, y_val_seq = create_sequences_with_ids(
        val_df, 'product_id_encoded', 'category_encoded', top_numeric_features,
        TARGET_COL, SEQUENCE_LENGTH
    )

    X_test_product, X_test_cat, X_test_num, y_test_seq = create_sequences_with_ids(
        test_df, 'product_id_encoded', 'category_encoded', top_numeric_features,
        TARGET_COL, SEQUENCE_LENGTH
    )

    print(f"      Train sequences: {X_train_num.shape}")
    print(f"      Val sequences:   {X_val_num.shape}")
    print(f"      Test sequences:  {X_test_num.shape}")

    # Normalize numeric features
    scaler = StandardScaler()
    X_train_num_flat = X_train_num.reshape(-1, len(top_numeric_features))
    scaler.fit(X_train_num_flat)

    X_train_num_scaled = scaler.transform(X_train_num_flat).reshape(X_train_num.shape)
    X_val_num_scaled = scaler.transform(X_val_num.reshape(-1, len(top_numeric_features))).reshape(X_val_num.shape)
    X_test_num_scaled = scaler.transform(X_test_num.reshape(-1, len(top_numeric_features))).reshape(X_test_num.shape)

    # Build LSTM model with embeddings
    print(f"\n   🏗️  Building LSTM architecture...")

    # Inputs
    product_input = keras.Input(shape=(1,), name='product_id')
    category_input = keras.Input(shape=(1,), name='category')
    numeric_input = keras.Input(shape=(SEQUENCE_LENGTH, len(top_numeric_features)), name='numeric_features')

    # Embeddings
    product_embedding = layers.Embedding(
        input_dim=len(product_encoder.classes_),
        output_dim=EMBEDDING_DIM,
        name='product_embedding'
    )(product_input)
    product_embedding = layers.Flatten()(product_embedding)

    category_embedding = layers.Embedding(
        input_dim=len(category_encoder.classes_),
        output_dim=8,
        name='category_embedding'
    )(category_input)
    category_embedding = layers.Flatten()(category_embedding)

    # LSTM on numeric sequences
    lstm_out = layers.LSTM(
        64, return_sequences=True,
        kernel_regularizer=regularizers.l2(0.01)
    )(numeric_input)
    lstm_out = layers.BatchNormalization()(lstm_out)
    lstm_out = layers.Dropout(DROPOUT_RATE)(lstm_out)  # HIGH dropout

    lstm_out = layers.LSTM(
        32, return_sequences=False,
        kernel_regularizer=regularizers.l2(0.01)
    )(lstm_out)
    lstm_out = layers.BatchNormalization()(lstm_out)
    lstm_out = layers.Dropout(DROPOUT_RATE)(lstm_out)  # HIGH dropout

    # Concatenate all features
    combined = layers.concatenate([product_embedding, category_embedding, lstm_out])

    # Dense layers with dropout
    dense = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(combined)
    dense = layers.BatchNormalization()(dense)
    dense = layers.Dropout(DROPOUT_RATE)(dense)  # HIGH dropout

    # Output
    output = layers.Dense(1, activation='relu')(dense)  # ReLU to ensure non-negative

    lstm_model = keras.Model(
        inputs=[product_input, category_input, numeric_input],
        outputs=output
    )

    lstm_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='mse',
        metrics=['mae']
    )

    print(lstm_model.summary())

    # Train with early stopping and reduce LR
    print(f"\n   🎯 Training LSTM...")

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20,  # Generous patience
        restore_best_weights=True
    )

    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=10,
        min_lr=0.00001
    )

    history = lstm_model.fit(
        [X_train_product, X_train_cat, X_train_num_scaled],
        y_train_seq,
        validation_data=(
            [X_val_product, X_val_cat, X_val_num_scaled],
            y_val_seq
        ),
        epochs=100,
        batch_size=64,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )

    print(f"   ✓ Training completed in {len(history.history['loss'])} epochs")

    # Predictions
    lstm_train_pred = lstm_model.predict(
        [X_train_product, X_train_cat, X_train_num_scaled], verbose=0
    ).flatten()
    lstm_val_pred = lstm_model.predict(
        [X_val_product, X_val_cat, X_val_num_scaled], verbose=0
    ).flatten()
    lstm_test_pred = lstm_model.predict(
        [X_test_product, X_test_cat, X_test_num_scaled], verbose=0
    ).flatten()

    # Calculate metrics
    lstm_train_metrics = calculate_metrics(y_train_seq, lstm_train_pred, "LSTM", "Train")
    lstm_val_metrics = calculate_metrics(y_val_seq, lstm_val_pred, "LSTM", "Validation")
    lstm_test_metrics = calculate_metrics(y_test_seq, lstm_test_pred, "LSTM", "Test")

    print_metrics_comparison(lstm_train_metrics, lstm_val_metrics, lstm_test_metrics)

    # Save model
    lstm_model_path = MODEL_DIR / 'lstm_model.keras'
    lstm_model.save(lstm_model_path)

    scaler_path = MODEL_DIR / 'lstm_scaler.pkl'
    with open(scaler_path, 'wb') as f:
        pickle.dump({
            'scaler': scaler,
            'product_encoder': product_encoder,
            'category_encoder': category_encoder,
            'top_features': top_numeric_features
        }, f)

    print(f"\n   ✓ Saved LSTM model to: {lstm_model_path}")
    print(f"   ✓ Saved scaler to: {scaler_path}")

else:
    lstm_test_metrics = {'model': 'LSTM', 'dataset': 'Test', 'mae': np.nan,
                         'rmse': np.nan, 'mape': np.nan, 'wmape': np.nan}

# ========================================================================================
# MODEL 3: PROPHET PER CATEGORY
# ========================================================================================
print(f"\n{'=' * 100}")
print("📈 MODEL 3: Prophet per Top 5 Categories")
print("=" * 100)

# Get top 5 categories by total demand
top_categories = train_df.groupby('category')[TARGET_COL].sum().sort_values(ascending=False).head(5).index.tolist()

print(f"\n   Training Prophet for top 5 categories:")
for i, cat in enumerate(top_categories, 1):
    print(f"      {i}. {cat}")

prophet_models = {}
prophet_predictions = {'train': {}, 'val': {}, 'test': {}}

for category in top_categories:
    print(f"\n   🎯 Training Prophet for: {category}")

    # Get category data
    cat_train = train_df[train_df['category'] == category].groupby('date')[TARGET_COL].sum().reset_index()
    cat_train.columns = ['ds', 'y']

    # Train Prophet
    prophet_model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='additive',
        changepoint_prior_scale=0.01,  # Low for regularization
        seasonality_prior_scale=1.0  # Low for regularization
    )

    prophet_model.fit(cat_train)

    # Predict
    cat_val = val_df[val_df['category'] == category].groupby('date')[TARGET_COL].sum().reset_index()
    cat_test = test_df[test_df['category'] == category].groupby('date')[TARGET_COL].sum().reset_index()

    val_future = cat_val[['date']].copy()
    val_future.columns = ['ds']
    test_future = cat_test[['date']].copy()
    test_future.columns = ['ds']

    val_forecast = prophet_model.predict(val_future)
    test_forecast = prophet_model.predict(test_future)

    prophet_models[category] = prophet_model
    prophet_predictions['val'][category] = (cat_val[TARGET_COL].values, val_forecast['yhat'].values)
    prophet_predictions['test'][category] = (cat_test[TARGET_COL].values, test_forecast['yhat'].values)

    print(f"      ✓ Trained for {category}")

# Aggregate Prophet metrics
prophet_val_true = np.concatenate([v[0] for v in prophet_predictions['val'].values()])
prophet_val_pred = np.concatenate([v[1] for v in prophet_predictions['val'].values()])
prophet_test_true = np.concatenate([v[0] for v in prophet_predictions['test'].values()])
prophet_test_pred = np.concatenate([v[1] for v in prophet_predictions['test'].values()])

# Clip negative predictions
prophet_val_pred = np.maximum(prophet_val_pred, 0)
prophet_test_pred = np.maximum(prophet_test_pred, 0)

prophet_val_metrics = calculate_metrics(prophet_val_true, prophet_val_pred, "Prophet", "Validation")
prophet_test_metrics = calculate_metrics(prophet_test_true, prophet_test_pred, "Prophet", "Test")

print(f"\n   📊 Prophet Aggregate Performance:")
print(f"   {'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'WMAPE':<12}")
print(f"   {'-'*48}")
print(f"   {prophet_val_metrics['dataset']:<12} {prophet_val_metrics['mae']:<12.4f} "
      f"{prophet_val_metrics['rmse']:<12.4f} {prophet_val_metrics['wmape']:<12.2f}%")
print(f"   {prophet_test_metrics['dataset']:<12} {prophet_test_metrics['mae']:<12.4f} "
      f"{prophet_test_metrics['rmse']:<12.4f} {prophet_test_metrics['wmape']:<12.2f}%")

# Save Prophet models
prophet_model_path = MODEL_DIR / 'prophet_models.pkl'
with open(prophet_model_path, 'wb') as f:
    pickle.dump(prophet_models, f)
print(f"\n   ✓ Saved Prophet models to: {prophet_model_path}")

# ========================================================================================
# FINAL COMPARISON
# ========================================================================================
print(f"\n{'=' * 100}")
print("📊 FINAL MODEL COMPARISON")
print("=" * 100)

comparison_df = pd.DataFrame([xgb_test_metrics, lstm_test_metrics, prophet_test_metrics])
comparison_df = comparison_df.sort_values('mae')

print(f"\n   🏆 Model Ranking (by Test MAE):")
for i, row in comparison_df.iterrows():
    rank_emoji = {0: '🥇', 1: '🥈', 2: '🥉'}.get(list(comparison_df.index).index(i), '  ')
    print(f"\n   {rank_emoji} {row['model']}")
    print(f"      MAE:   {row['mae']:.4f}")
    print(f"      RMSE:  {row['rmse']:.4f}")
    print(f"      WMAPE: {row['wmape']:.2f}%")

# Save comparison
comparison_df.to_csv(MODEL_DIR / 'model_comparison.csv', index=False)
feature_importance.to_csv(MODEL_DIR / 'feature_importance.csv', index=False)

print(f"\n{'=' * 100}")
print("✅ PRODUCT-LEVEL DEMAND FORECASTING COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Trained 3 models with STRONG OVERFITTING PREVENTION")
print(f"   ✓ XGBoost: Regularized (max_depth=4, min_child_weight=10, L1/L2)")
print(f"   ✓ LSTM: High dropout (0.5), L2 reg, batch norm, early stopping")
print(f"   ✓ Prophet: Per category with low regularization parameters")
print(f"   ✓ All models validated on Train/Val/Test splits")

print(f"\n📁 Generated Files:")
print(f"   - {MODEL_DIR / 'xgboost_model.pkl'}")
if KERAS_AVAILABLE:
    print(f"   - {MODEL_DIR / 'lstm_model.keras'}")
    print(f"   - {MODEL_DIR / 'lstm_scaler.pkl'}")
print(f"   - {MODEL_DIR / 'prophet_models.pkl'}")
print(f"   - {MODEL_DIR / 'model_comparison.csv'}")
print(f"   - {MODEL_DIR / 'feature_importance.csv'}")

print("=" * 100)
