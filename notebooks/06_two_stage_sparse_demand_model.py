"""
Two-Stage Model for Sparse Demand Forecasting
Stage 1: Binary Classification (Will there be demand?)
Stage 2: Regression (How much demand?)

This approach is specifically designed for intermittent/sparse demand (93.9% zeros)
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_absolute_error, mean_squared_error, classification_report, roc_auc_score
import xgboost as xgb

print("=" * 100)
print("🎯 TWO-STAGE SPARSE DEMAND FORECASTING MODEL")
print("=" * 100)

# Paths
DATA_DIR = Path("data/product_demand")
MODEL_DIR = Path("models/product_demand")

# Load data
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading data...")
print("=" * 100)

train_df = pd.read_csv(DATA_DIR / "train_data.csv")
val_df = pd.read_csv(DATA_DIR / "val_data.csv")
test_df = pd.read_csv(DATA_DIR / "test_data.csv")

print(f"   ✓ Training:   {len(train_df):>8,} records")
print(f"   ✓ Validation: {len(val_df):>8,} records")
print(f"   ✓ Test:       {len(test_df):>8,} records")

# Load existing models and encoders
print(f"\n   Loading pre-trained models...")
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

# Features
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

categorical_features = ['product_id_encoded', 'category_encoded']
all_features = numeric_features + categorical_features

TARGET_COL = 'demand_quantity'

# ========================================================================================
# STAGE 1: BINARY CLASSIFICATION (Will there be demand?)
# ========================================================================================
print(f"\n{'=' * 100}")
print("STAGE 1: Binary Classification - Predicting Demand Occurrence")
print("=" * 100)

# Create binary target
train_df['has_demand'] = (train_df[TARGET_COL] > 0).astype(int)
val_df['has_demand'] = (val_df[TARGET_COL] > 0).astype(int)
test_df['has_demand'] = (test_df[TARGET_COL] > 0).astype(int)

print(f"\n   Target Distribution:")
print(f"   - Train: {train_df['has_demand'].mean()*100:.1f}% positive (demand > 0)")
print(f"   - Val:   {val_df['has_demand'].mean()*100:.1f}% positive")
print(f"   - Test:  {test_df['has_demand'].mean()*100:.1f}% positive")

# Prepare data
X_train = train_df[all_features]
y_train_binary = train_df['has_demand']
X_val = val_df[all_features]
y_val_binary = val_df['has_demand']
X_test = test_df[all_features]
y_test_binary = test_df['has_demand']

# Calculate scale_pos_weight for class imbalance
scale_pos_weight = (y_train_binary == 0).sum() / (y_train_binary == 1).sum()

print(f"\n   🔧 Binary Classifier Configuration:")
print(f"      scale_pos_weight: {scale_pos_weight:.2f} (to handle {train_df['has_demand'].mean()*100:.1f}% imbalance)")

# Train binary classifier
binary_clf = xgb.XGBClassifier(
    max_depth=4,
    learning_rate=0.05,
    n_estimators=200,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,  # Handle imbalance
    reg_alpha=0.5,
    reg_lambda=2.0,
    random_state=42,
    tree_method='hist',
    enable_categorical=True
)

print(f"\n   🎯 Training binary classifier...")
binary_clf.fit(
    X_train, y_train_binary,
    eval_set=[(X_val, y_val_binary)],
    early_stopping_rounds=20,
    verbose=False
)

# Predict
train_prob = binary_clf.predict_proba(X_train)[:, 1]
val_prob = binary_clf.predict_proba(X_val)[:, 1]
test_prob = binary_clf.predict_proba(X_test)[:, 1]

train_pred_binary = binary_clf.predict(X_train)
val_pred_binary = binary_clf.predict(X_val)
test_pred_binary = binary_clf.predict(X_test)

# Evaluate
print(f"\n   📊 Binary Classifier Performance:")
print(f"\n   Train Set:")
print(f"      AUC-ROC: {roc_auc_score(y_train_binary, train_prob):.4f}")
print(classification_report(y_train_binary, train_pred_binary, target_names=['No Demand', 'Has Demand'], digits=4))

print(f"\n   Validation Set:")
print(f"      AUC-ROC: {roc_auc_score(y_val_binary, val_prob):.4f}")
print(classification_report(y_val_binary, val_pred_binary, target_names=['No Demand', 'Has Demand'], digits=4))

print(f"\n   Test Set:")
print(f"      AUC-ROC: {roc_auc_score(y_test_binary, test_prob):.4f}")
print(classification_report(y_test_binary, test_pred_binary, target_names=['No Demand', 'Has Demand'], digits=4))

# ========================================================================================
# STAGE 2: REGRESSION (How much demand?) - Only on non-zero samples
# ========================================================================================
print(f"\n{'=' * 100}")
print("STAGE 2: Regression - Predicting Demand Quantity (Non-Zero Only)")
print("=" * 100)

# Filter to non-zero demand only
train_nonzero = train_df[train_df[TARGET_COL] > 0].copy()
val_nonzero = val_df[val_df[TARGET_COL] > 0].copy()
test_nonzero = test_df[test_df[TARGET_COL] > 0].copy()

print(f"\n   Non-Zero Demand Samples:")
print(f"   - Train: {len(train_nonzero):,} samples")
print(f"   - Val:   {len(val_nonzero):,} samples")
print(f"   - Test:  {len(test_nonzero):,} samples")

# Train regression model on non-zero data
X_train_nz = train_nonzero[all_features]
y_train_nz = train_nonzero[TARGET_COL]
X_val_nz = val_nonzero[all_features]
y_val_nz = val_nonzero[TARGET_COL]
X_test_nz = test_nonzero[all_features]
y_test_nz = test_nonzero[TARGET_COL]

print(f"\n   🔧 Regression Model Configuration:")
regression_model = xgb.XGBRegressor(
    max_depth=5,
    learning_rate=0.05,
    n_estimators=200,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=2.0,
    random_state=42,
    objective='reg:squarederror',
    tree_method='hist',
    enable_categorical=True
)

print(f"\n   🎯 Training regression model on non-zero samples...")
regression_model.fit(
    X_train_nz, y_train_nz,
    eval_set=[(X_val_nz, y_val_nz)],
    early_stopping_rounds=20,
    verbose=False
)

# Predict on non-zero samples
train_nz_pred = regression_model.predict(X_train_nz)
val_nz_pred = regression_model.predict(X_val_nz)
test_nz_pred = regression_model.predict(X_test_nz)

# Evaluate regression on non-zero
print(f"\n   📊 Regression Performance (Non-Zero Samples Only):")
print(f"   {'Dataset':<12} {'MAE':<12} {'RMSE':<12}")
print(f"   {'-'*36}")
print(f"   {'Train':<12} {mean_absolute_error(y_train_nz, train_nz_pred):<12.4f} "
      f"{np.sqrt(mean_squared_error(y_train_nz, train_nz_pred)):<12.4f}")
print(f"   {'Validation':<12} {mean_absolute_error(y_val_nz, val_nz_pred):<12.4f} "
      f"{np.sqrt(mean_squared_error(y_val_nz, val_nz_pred)):<12.4f}")
print(f"   {'Test':<12} {mean_absolute_error(y_test_nz, test_nz_pred):<12.4f} "
      f"{np.sqrt(mean_squared_error(y_test_nz, test_nz_pred)):<12.4f}")

# ========================================================================================
# COMBINED TWO-STAGE PREDICTION
# ========================================================================================
print(f"\n{'=' * 100}")
print("COMBINED TWO-STAGE PREDICTION")
print("=" * 100)

def two_stage_predict(X, binary_model, regression_model, threshold=0.5):
    """
    Two-stage prediction:
    1. Predict probability of demand > 0
    2. If probability > threshold, predict quantity
    """
    # Stage 1: Binary classification
    prob_demand = binary_model.predict_proba(X)[:, 1]
    has_demand_pred = prob_demand > threshold

    # Stage 2: Regression (only for predicted positive cases)
    predictions = np.zeros(len(X))
    if has_demand_pred.sum() > 0:
        X_positive = X[has_demand_pred]
        quantity_pred = regression_model.predict(X_positive)
        predictions[has_demand_pred] = np.maximum(quantity_pred, 0)  # Ensure non-negative

    return predictions, prob_demand

# Predict with two-stage model
print(f"\n   🎯 Making two-stage predictions...")

train_two_stage_pred, train_prob_demand = two_stage_predict(X_train, binary_clf, regression_model)
val_two_stage_pred, val_prob_demand = two_stage_predict(X_val, binary_clf, regression_model)
test_two_stage_pred, test_prob_demand = two_stage_predict(X_test, binary_clf, regression_model)

# Calculate metrics
def calculate_metrics_comprehensive(y_true, y_pred, name=""):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # WMAPE
    wmape = np.sum(np.abs(y_true - y_pred)) / (np.sum(np.abs(y_true)) + 1e-10) * 100

    # Accuracy for zeros
    zero_true = (y_true == 0)
    zero_pred = (y_pred == 0)
    zero_accuracy = (zero_true == zero_pred).mean() * 100

    return {
        'dataset': name,
        'mae': mae,
        'rmse': rmse,
        'wmape': wmape,
        'zero_accuracy': zero_accuracy
    }

train_metrics = calculate_metrics_comprehensive(train_df[TARGET_COL], train_two_stage_pred, "Train")
val_metrics = calculate_metrics_comprehensive(val_df[TARGET_COL], val_two_stage_pred, "Validation")
test_metrics = calculate_metrics_comprehensive(test_df[TARGET_COL], test_two_stage_pred, "Test")

print(f"\n   📊 Two-Stage Model Performance:")
print(f"   {'Dataset':<12} {'MAE':<12} {'RMSE':<12} {'WMAPE':<12} {'Zero Acc':<12}")
print(f"   {'-'*60}")
for metrics in [train_metrics, val_metrics, test_metrics]:
    print(f"   {metrics['dataset']:<12} {metrics['mae']:<12.4f} {metrics['rmse']:<12.4f} "
          f"{metrics['wmape']:<12.2f}% {metrics['zero_accuracy']:<12.1f}%")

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
# COMPARISON WITH SINGLE-STAGE MODELS
# ========================================================================================
print(f"\n{'=' * 100}")
print("📊 COMPARISON: Two-Stage vs Single-Stage Models")
print("=" * 100)

# Load comparison data
comparison_df = pd.read_csv(MODEL_DIR / 'model_comparison.csv')

print(f"\n   Model Performance on Test Set:")
print(f"   {'Model':<20} {'MAE':<12} {'WMAPE':<12}")
print(f"   {'-'*44}")

# Add two-stage to comparison
comparison_rows = []
for _, row in comparison_df.iterrows():
    print(f"   {row['model']:<20} {row['mae']:<12.4f} {row['wmape']:<12.2f}%")
    comparison_rows.append(row)

print(f"   {'Two-Stage':<20} {test_metrics['mae']:<12.4f} {test_metrics['wmape']:<12.2f}%")

two_stage_row = pd.DataFrame([{
    'model': 'Two-Stage',
    'dataset': 'Test',
    'mae': test_metrics['mae'],
    'rmse': test_metrics['rmse'],
    'mape': np.nan,
    'wmape': test_metrics['wmape']
}])

comparison_df_updated = pd.concat([comparison_df, two_stage_row], ignore_index=True)
comparison_df_updated = comparison_df_updated.sort_values('mae')

print(f"\n   🏆 Best Model: {comparison_df_updated.iloc[0]['model']} (MAE: {comparison_df_updated.iloc[0]['mae']:.4f})")

# Save two-stage model
print(f"\n{'=' * 100}")
print("💾 Saving Two-Stage Model")
print("=" * 100)

two_stage_model = {
    'binary_classifier': binary_clf,
    'regression_model': regression_model,
    'product_encoder': product_encoder,
    'category_encoder': category_encoder,
    'features': all_features,
    'threshold': 0.5
}

model_path = MODEL_DIR / 'two_stage_model.pkl'
with open(model_path, 'wb') as f:
    pickle.dump(two_stage_model, f)

print(f"   ✓ Saved to: {model_path}")

# Save updated comparison
comparison_df_updated.to_csv(MODEL_DIR / 'model_comparison_with_twostage.csv', index=False)
print(f"   ✓ Saved comparison: {MODEL_DIR / 'model_comparison_with_twostage.csv'}")

# Save predictions
test_predictions = pd.DataFrame({
    'date': test_df['date'],
    'product_id': test_df['product_id'],
    'actual': test_df[TARGET_COL],
    'two_stage_pred': test_two_stage_pred,
    'prob_demand': test_prob_demand
})
test_predictions.to_csv(MODEL_DIR / 'two_stage_test_predictions.csv', index=False)
print(f"   ✓ Saved predictions: {MODEL_DIR / 'two_stage_test_predictions.csv'}")

print(f"\n{'=' * 100}")
print("✅ TWO-STAGE SPARSE DEMAND MODEL COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Built two-stage model for 93.9% sparse data")
print(f"   ✓ Stage 1: Binary classification (AUC-ROC: {roc_auc_score(y_test_binary, test_prob):.4f})")
print(f"   ✓ Stage 2: Regression on non-zero (MAE: {mean_absolute_error(y_test_nz, test_nz_pred):.4f})")
print(f"   ✓ Combined Test MAE: {test_metrics['mae']:.4f}")
print(f"   ✓ Zero prediction accuracy: {test_metrics['zero_accuracy']:.1f}%")

print("=" * 100)
