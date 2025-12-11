"""
LSTM with Focal Loss for Sparse Demand Forecasting
Custom loss function that heavily penalizes errors on non-zero demand days
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Deep learning
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import tensorflow.keras.backend as K

# Set random seeds
tf.random.set_seed(42)
np.random.seed(42)

print("=" * 100)
print("🎯 LSTM WITH FOCAL LOSS FOR SPARSE DEMAND FORECASTING")
print("=" * 100)

# Paths
DATA_DIR = Path("data/product_demand")
MODEL_DIR = Path("models/product_demand")

TARGET_COL = 'demand_quantity'

# ========================================================================================
# CUSTOM FOCAL LOSS FOR SPARSE REGRESSION
# ========================================================================================

def focal_loss_regression(alpha=10.0, gamma=2.0):
    """
    Focal Loss adapted for sparse regression

    Key idea:
    - Heavily penalize errors on non-zero samples (sparse events)
    - Down-weight errors on zero samples (common events)
    - Use focusing parameter to emphasize hard examples

    Args:
        alpha: Weight for non-zero samples (higher = more focus on non-zeros)
        gamma: Focusing parameter (higher = more focus on hard samples)
    """
    def loss(y_true, y_pred):
        # Ensure positive predictions
        y_pred = K.maximum(y_pred, K.epsilon())

        # Calculate squared error
        squared_error = K.square(y_true - y_pred)

        # Create weights based on whether true value is zero
        # Non-zero samples get weight = alpha
        # Zero samples get weight = 1
        is_nonzero = K.cast(K.not_equal(y_true, 0), K.floatx())
        sample_weights = is_nonzero * alpha + (1 - is_nonzero) * 1.0

        # Focal modulation: (1 - p_t)^gamma
        # For regression, we use normalized error as proxy for "difficulty"
        # Harder samples (larger errors) get more weight
        error_normalized = squared_error / (K.mean(squared_error) + K.epsilon())
        focal_weight = K.pow(error_normalized, gamma / 2.0)  # sqrt because squared_error

        # Combined loss: sample_weight * focal_weight * MSE
        loss = sample_weights * focal_weight * squared_error

        return K.mean(loss)

    return loss

def weighted_mse(zero_weight=1.0, nonzero_weight=10.0):
    """
    Simple weighted MSE - penalizes non-zero errors more
    """
    def loss(y_true, y_pred):
        squared_error = K.square(y_true - y_pred)

        # Weight based on whether true value is zero
        is_nonzero = K.cast(K.not_equal(y_true, 0), K.floatx())
        weights = is_nonzero * nonzero_weight + (1 - is_nonzero) * zero_weight

        return K.mean(weights * squared_error)

    return loss

# ========================================================================================
# STEP 1: Load Data
# ========================================================================================
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading product-level demand data...")
print("=" * 100)

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
val_df = pd.read_csv(DATA_DIR / "val_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

print(f"   ✓ Training:   {len(train_df):>8,} records")
print(f"   ✓ Validation: {len(val_df):>8,} records")
print(f"   ✓ Test:       {len(test_df):>8,} records")

# Load encoders
with open(MODEL_DIR / 'xgboost_model.pkl', 'rb') as f:
    saved_data = pickle.load(f)
    product_encoder = saved_data['product_encoder']
    category_encoder = saved_data['category_encoder']

# Encode
train_df['product_id_encoded'] = product_encoder.transform(train_df['product_id'])
val_df['product_id_encoded'] = product_encoder.transform(val_df['product_id'])
test_df['product_id_encoded'] = product_encoder.transform(test_df['product_id'])

train_df['category_encoded'] = category_encoder.transform(train_df['category'])
val_df['category_encoded'] = category_encoder.transform(val_df['category'])
test_df['category_encoded'] = category_encoder.transform(test_df['category'])

# Check sparsity
print(f"\n   Data Sparsity:")
print(f"   - Train zero demand: {(train_df[TARGET_COL] == 0).sum() / len(train_df) * 100:.1f}%")
print(f"   - Val zero demand:   {(val_df[TARGET_COL] == 0).sum() / len(val_df) * 100:.1f}%")
print(f"   - Test zero demand:  {(test_df[TARGET_COL] == 0).sum() / len(test_df) * 100:.1f}%")

# ========================================================================================
# STEP 2: Feature Selection
# ========================================================================================
print(f"\n{'=' * 100}")
print("🔧 STEP 2: Selecting top features for LSTM...")
print("=" * 100)

# Load feature importance from XGBoost
feature_importance = pd.read_csv(MODEL_DIR / 'feature_importance.csv')

# Select top numeric features
numeric_features = [
    'year', 'month', 'quarter', 'day_of_week', 'day_of_month', 'week_of_year',
    'is_weekend', 'is_month_start', 'is_month_end',
    'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
    'weight_g', 'length_cm', 'height_cm', 'width_cm', 'photos_qty', 'name_length',
    'product_avg_demand', 'product_std_demand', 'product_avg_price',
    'demand_lag_1', 'demand_lag_7', 'demand_lag_14', 'demand_lag_28',
    'demand_rolling_mean_7', 'demand_rolling_std_7', 'demand_rolling_max_7',
    'demand_rolling_mean_14', 'demand_rolling_std_14', 'demand_rolling_max_14',
    'demand_rolling_mean_28', 'demand_rolling_std_28', 'demand_rolling_max_28',
    'demand_ema_7', 'demand_ema_14',
    'category_daily_demand', 'category_demand_rolling_7'
]

# Select top 15 based on importance
top_features = feature_importance[
    feature_importance['feature'].isin(numeric_features)
].head(15)['feature'].tolist()

print(f"   ✓ Selected top {len(top_features)} features:")
for i, feat in enumerate(top_features, 1):
    print(f"      {i:>2}. {feat}")

# ========================================================================================
# STEP 3: Create Sequences
# ========================================================================================
print(f"\n{'=' * 100}")
print("📊 STEP 3: Creating sequences for LSTM...")
print("=" * 100)

SEQUENCE_LENGTH = 28
EMBEDDING_DIM = 16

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

print(f"   Configuration:")
print(f"   - Sequence length: {SEQUENCE_LENGTH} days")
print(f"   - Features per timestep: {len(top_features)}")

X_train_product, X_train_cat, X_train_num, y_train_seq = create_sequences_with_ids(
    train_df, 'product_id_encoded', 'category_encoded', top_features,
    TARGET_COL, SEQUENCE_LENGTH
)

X_val_product, X_val_cat, X_val_num, y_val_seq = create_sequences_with_ids(
    val_df, 'product_id_encoded', 'category_encoded', top_features,
    TARGET_COL, SEQUENCE_LENGTH
)

X_test_product, X_test_cat, X_test_num, y_test_seq = create_sequences_with_ids(
    test_df, 'product_id_encoded', 'category_encoded', top_features,
    TARGET_COL, SEQUENCE_LENGTH
)

print(f"\n   Sequence shapes:")
print(f"   - Train: {X_train_num.shape}")
print(f"   - Val:   {X_val_num.shape}")
print(f"   - Test:  {X_test_num.shape}")

# Normalize
scaler = StandardScaler()
X_train_num_flat = X_train_num.reshape(-1, len(top_features))
scaler.fit(X_train_num_flat)

X_train_num_scaled = scaler.transform(X_train_num_flat).reshape(X_train_num.shape)
X_val_num_scaled = scaler.transform(X_val_num.reshape(-1, len(top_features))).reshape(X_val_num.shape)
X_test_num_scaled = scaler.transform(X_test_num.reshape(-1, len(top_features))).reshape(X_test_num.shape)

# ========================================================================================
# STEP 4: Build LSTM Models - Compare Standard MSE vs Focal Loss
# ========================================================================================
print(f"\n{'=' * 100}")
print("🏗️  STEP 4: Building and training LSTM models...")
print("=" * 100)

def build_lstm_model(loss_function, loss_name):
    """Build LSTM model with specified loss function"""

    # Inputs
    product_input = keras.Input(shape=(1,), name='product_id')
    category_input = keras.Input(shape=(1,), name='category')
    numeric_input = keras.Input(shape=(SEQUENCE_LENGTH, len(top_features)), name='numeric_features')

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
    lstm_out = layers.Dropout(0.5)(lstm_out)

    lstm_out = layers.LSTM(
        32, return_sequences=False,
        kernel_regularizer=regularizers.l2(0.01)
    )(lstm_out)
    lstm_out = layers.BatchNormalization()(lstm_out)
    lstm_out = layers.Dropout(0.5)(lstm_out)

    # Concatenate
    combined = layers.concatenate([product_embedding, category_embedding, lstm_out])

    # Dense layers
    dense = layers.Dense(32, activation='relu', kernel_regularizer=regularizers.l2(0.01))(combined)
    dense = layers.BatchNormalization()(dense)
    dense = layers.Dropout(0.5)(dense)

    # Output
    output = layers.Dense(1, activation='relu')(dense)

    model = keras.Model(
        inputs=[product_input, category_input, numeric_input],
        outputs=output,
        name=f'LSTM_{loss_name}'
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss=loss_function,
        metrics=['mae']
    )

    return model

# ========================================================================================
# MODEL 1: Standard LSTM with MSE
# ========================================================================================
print(f"\n   {'=' * 80}")
print(f"   MODEL 1: LSTM with Standard MSE Loss")
print(f"   {'=' * 80}")

lstm_mse = build_lstm_model('mse', 'MSE')

early_stop_mse = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

reduce_lr_mse = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.00001
)

print(f"\n   Training LSTM with MSE...")
history_mse = lstm_mse.fit(
    [X_train_product, X_train_cat, X_train_num_scaled],
    y_train_seq,
    validation_data=(
        [X_val_product, X_val_cat, X_val_num_scaled],
        y_val_seq
    ),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop_mse, reduce_lr_mse],
    verbose=0
)

print(f"   ✓ Training completed in {len(history_mse.history['loss'])} epochs")

# ========================================================================================
# MODEL 2: LSTM with Focal Loss
# ========================================================================================
print(f"\n   {'=' * 80}")
print(f"   MODEL 2: LSTM with Focal Loss (α=10.0, γ=2.0)")
print(f"   {'=' * 80}")

lstm_focal = build_lstm_model(focal_loss_regression(alpha=10.0, gamma=2.0), 'Focal')

early_stop_focal = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

reduce_lr_focal = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.00001
)

print(f"\n   Training LSTM with Focal Loss...")
print(f"   - Alpha (non-zero weight): 10.0x")
print(f"   - Gamma (focusing param): 2.0")

history_focal = lstm_focal.fit(
    [X_train_product, X_train_cat, X_train_num_scaled],
    y_train_seq,
    validation_data=(
        [X_val_product, X_val_cat, X_val_num_scaled],
        y_val_seq
    ),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop_focal, reduce_lr_focal],
    verbose=0
)

print(f"   ✓ Training completed in {len(history_focal.history['loss'])} epochs")

# ========================================================================================
# MODEL 3: LSTM with Weighted MSE (simpler alternative)
# ========================================================================================
print(f"\n   {'=' * 80}")
print(f"   MODEL 3: LSTM with Weighted MSE (10x non-zero)")
print(f"   {'=' * 80}")

lstm_weighted = build_lstm_model(weighted_mse(zero_weight=1.0, nonzero_weight=10.0), 'Weighted')

early_stop_weighted = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

reduce_lr_weighted = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=0.00001
)

print(f"\n   Training LSTM with Weighted MSE...")
history_weighted = lstm_weighted.fit(
    [X_train_product, X_train_cat, X_train_num_scaled],
    y_train_seq,
    validation_data=(
        [X_val_product, X_val_cat, X_val_num_scaled],
        y_val_seq
    ),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop_weighted, reduce_lr_weighted],
    verbose=0
)

print(f"   ✓ Training completed in {len(history_weighted.history['loss'])} epochs")

# ========================================================================================
# STEP 5: Evaluate All Models
# ========================================================================================
print(f"\n{'=' * 100}")
print("📊 STEP 5: Evaluating all models...")
print("=" * 100)

def evaluate_model(model, X_product, X_cat, X_num, y_true, dataset_name):
    """Evaluate model and return metrics"""
    y_pred = model.predict([X_product, X_cat, X_num], verbose=0).flatten()

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # WMAPE
    wmape = np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-10) * 100

    # MAE on non-zero samples only
    nonzero_mask = y_true > 0
    if nonzero_mask.sum() > 0:
        mae_nonzero = mean_absolute_error(y_true[nonzero_mask], y_pred[nonzero_mask])
    else:
        mae_nonzero = np.nan

    return {
        'dataset': dataset_name,
        'mae': mae,
        'rmse': rmse,
        'wmape': wmape,
        'mae_nonzero': mae_nonzero
    }

# Evaluate all three models
models = [
    (lstm_mse, "Standard MSE"),
    (lstm_focal, "Focal Loss"),
    (lstm_weighted, "Weighted MSE")
]

results = []

for model, name in models:
    print(f"\n   {'=' * 80}")
    print(f"   {name}")
    print(f"   {'=' * 80}")

    train_metrics = evaluate_model(model, X_train_product, X_train_cat, X_train_num_scaled,
                                   y_train_seq, "Train")
    val_metrics = evaluate_model(model, X_val_product, X_val_cat, X_val_num_scaled,
                                 y_val_seq, "Validation")
    test_metrics = evaluate_model(model, X_test_product, X_test_cat, X_test_num_scaled,
                                  y_test_seq, "Test")

    print(f"\n   {'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'WMAPE':<12} {'MAE (non-zero)':<15}")
    print(f"   {'-'*63}")
    for metrics in [train_metrics, val_metrics, test_metrics]:
        print(f"   {metrics['dataset']:<12} {metrics['mae']:<12.4f} {metrics['rmse']:<12.4f} "
              f"{metrics['wmape']:<12.2f}% {metrics['mae_nonzero']:<15.4f}")

    # Overfitting check
    train_test_ratio = test_metrics['mae'] / (train_metrics['mae'] + 1e-10)
    print(f"\n   Overfitting Check: Test/Train = {train_test_ratio:.2f}x", end="")
    if train_test_ratio > 2.0:
        print(" ⚠️  OVERFITTING")
    elif train_test_ratio > 1.5:
        print(" ⚠️  Possible overfitting")
    else:
        print(" ✅ Good generalization")

    results.append({
        'model': name,
        'test_mae': test_metrics['mae'],
        'test_wmape': test_metrics['wmape'],
        'test_mae_nonzero': test_metrics['mae_nonzero'],
        'overfitting_ratio': train_test_ratio
    })

# ========================================================================================
# FINAL COMPARISON
# ========================================================================================
print(f"\n{'=' * 100}")
print("🏆 FINAL COMPARISON")
print("=" * 100)

results_df = pd.DataFrame(results).sort_values('test_mae')

print(f"\n   Model Rankings (by Test MAE):")
print(f"   {'Rank':<6} {'Model':<20} {'Test MAE':<12} {'Test WMAPE':<12} {'MAE (non-zero)':<15} {'Overfitting':<12}")
print(f"   {'-'*77}")

for i, (_, row) in enumerate(results_df.iterrows(), 1):
    rank = {1: '🥇', 2: '🥈', 3: '🥉'}.get(i, f'{i}.')
    print(f"   {rank:<6} {row['model']:<20} {row['test_mae']:<12.4f} {row['test_wmape']:<12.2f}% "
          f"{row['test_mae_nonzero']:<15.4f} {row['overfitting_ratio']:<12.2f}x")

# Calculate improvements
baseline_mae = results_df[results_df['model'] == 'Standard MSE']['test_mae'].values[0]
best_mae = results_df.iloc[0]['test_mae']
improvement = (baseline_mae - best_mae) / baseline_mae * 100

print(f"\n   💡 Best Model Improvement:")
print(f"      {results_df.iloc[0]['model']} is {improvement:.1f}% better than Standard MSE")

# ========================================================================================
# SAVE MODELS
# ========================================================================================
print(f"\n{'=' * 100}")
print("💾 Saving models...")
print("=" * 100)

# Save best model
best_model_name = results_df.iloc[0]['model']
if "Focal" in best_model_name:
    best_model = lstm_focal
elif "Weighted" in best_model_name:
    best_model = lstm_weighted
else:
    best_model = lstm_mse

best_model.save(MODEL_DIR / 'lstm_focal_loss_best.keras')
print(f"   ✓ Saved best model ({best_model_name}): lstm_focal_loss_best.keras")

# Save all models
lstm_mse.save(MODEL_DIR / 'lstm_standard_mse.keras')
lstm_focal.save(MODEL_DIR / 'lstm_focal_loss.keras')
lstm_weighted.save(MODEL_DIR / 'lstm_weighted_mse.keras')
print(f"   ✓ Saved all three models")

# Save comparison
results_df.to_csv(MODEL_DIR / 'focal_loss_comparison.csv', index=False)
print(f"   ✓ Saved comparison: focal_loss_comparison.csv")

print(f"\n{'=' * 100}")
print("✅ FOCAL LOSS LSTM TRAINING COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Trained 3 LSTM variants:")
print(f"     - Standard MSE")
print(f"     - Focal Loss (α=10, γ=2)")
print(f"     - Weighted MSE (10x non-zero)")
print(f"   ✓ Best: {best_model_name}")
print(f"   ✓ Test MAE: {best_mae:.4f}")
print(f"   ✓ Improvement: {improvement:.1f}% vs baseline")

print("=" * 100)
