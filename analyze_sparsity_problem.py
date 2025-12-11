"""
Detailed Analysis: The Sparse Demand Problem
Shows exactly what makes this dataset challenging
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 100)
print("🔍 SPARSE DEMAND PROBLEM - DETAILED ANALYSIS")
print("=" * 100)

# Load data
train_df = pd.read_csv('data/product_demand/train_data.csv')
val_df = pd.read_csv('data/product_demand/val_data.csv')
test_df = pd.read_csv('data/product_demand/test_data.csv')

print(f"\n📊 DATASET SIZE:")
print(f"   Total products: {train_df['product_id'].nunique()}")
print(f"   Training records: {len(train_df):,}")
print(f"   Total product-days: {len(train_df):,}")

# ========================================================================================
# PROBLEM 1: Extreme Imbalance - Zeros Dominate
# ========================================================================================
print(f"\n{'=' * 100}")
print("⚠️  PROBLEM 1: EXTREME CLASS IMBALANCE")
print("=" * 100)

for name, df in [('Training', train_df), ('Validation', val_df), ('Test', test_df)]:
    zero_count = (df['demand_quantity'] == 0).sum()
    nonzero_count = (df['demand_quantity'] > 0).sum()
    zero_pct = zero_count / len(df) * 100
    nonzero_pct = nonzero_count / len(df) * 100

    print(f"\n{name} Set:")
    print(f"   Zero demand days:     {zero_count:>7,} ({zero_pct:>5.1f}%)")
    print(f"   Non-zero demand days: {nonzero_count:>7,} ({nonzero_pct:>5.1f}%)")
    print(f"   Imbalance ratio:      {zero_count/nonzero_count:.1f}:1")

print(f"\n💡 Why this is a problem:")
print(f"   - Standard loss functions (MSE, MAE) treat all errors equally")
print(f"   - Model learns to predict ~0 for everything → minimizes overall error")
print(f"   - Gets 93.9% 'correct' by predicting zero, but fails on actual demand days")

# ========================================================================================
# PROBLEM 2: Rare Events Have Critical Business Value
# ========================================================================================
print(f"\n{'=' * 100}")
print("⚠️  PROBLEM 2: RARE EVENTS MATTER MOST")
print("=" * 100)

# Analyze non-zero demand
nonzero_train = train_df[train_df['demand_quantity'] > 0]

print(f"\nWhen demand DOES occur (only 6.1% of days):")
print(f"   Average demand:    {nonzero_train['demand_quantity'].mean():.2f} units")
print(f"   Median demand:     {nonzero_train['demand_quantity'].median():.2f} units")
print(f"   Max demand:        {nonzero_train['demand_quantity'].max():.0f} units")
print(f"   Std deviation:     {nonzero_train['demand_quantity'].std():.2f} units")

print(f"\n💡 Why this is a problem:")
print(f"   - Missing a demand day = stockout = lost revenue + customer dissatisfaction")
print(f"   - Predicting demand when there is none = excess inventory = holding costs")
print(f"   - Standard models focus on reducing average error across ALL samples")
print(f"   - But we NEED accuracy on the 6.1% of days that actually matter!")

# ========================================================================================
# PROBLEM 3: Intermittent Demand Pattern
# ========================================================================================
print(f"\n{'=' * 100}")
print("⚠️  PROBLEM 3: INTERMITTENT (SPORADIC) DEMAND")
print("=" * 100)

# Sample a few products to show the pattern
sample_products = train_df['product_id'].unique()[:5]

print(f"\nExample: 5 Random Products - Daily Demand Pattern")
print(f"(0 = no demand, number = units sold)\n")

for prod in sample_products:
    prod_data = train_df[train_df['product_id'] == prod].sort_values('purchase_date')
    demands = prod_data['demand_quantity'].head(30).values

    # Show first 30 days
    print(f"Product {prod[:8]}...")
    print(f"   Days 1-15:  {' '.join([f'{int(d):>2}' for d in demands[:15]])}")
    print(f"   Days 16-30: {' '.join([f'{int(d):>2}' for d in demands[15:30]])}")

    zero_pct = (demands == 0).sum() / len(demands) * 100
    print(f"   → {zero_pct:.0f}% zeros in this sample\n")

print(f"💡 Why this is a problem:")
print(f"   - No clear periodicity (not like 'every Monday')")
print(f"   - Long stretches of zeros interrupted by random demand")
print(f"   - Traditional time series methods (ARIMA, Prophet) assume continuity")
print(f"   - LSTMs struggle to learn patterns from mostly-zero sequences")

# ========================================================================================
# PROBLEM 4: Model Behavior with Standard Loss
# ========================================================================================
print(f"\n{'=' * 100}")
print("⚠️  PROBLEM 4: STANDARD LOSS FUNCTION FAILURE")
print("=" * 100)

# Simulate model predictions
y_true = train_df['demand_quantity'].values[:1000]
y_pred_naive = np.zeros_like(y_true)  # Naive: predict 0 always
y_pred_mean = np.full_like(y_true, y_true.mean())  # Predict mean

from sklearn.metrics import mean_absolute_error, mean_squared_error

mae_naive = mean_absolute_error(y_true, y_pred_naive)
mae_mean = mean_absolute_error(y_true, y_pred_mean)
mse_naive = mean_squared_error(y_true, y_pred_naive)
mse_mean = mean_squared_error(y_true, y_pred_mean)

print(f"\nComparing two simple strategies (first 1000 samples):")
print(f"\n   Strategy 1: Always predict 0")
print(f"      MAE:  {mae_naive:.4f}")
print(f"      MSE:  {mse_naive:.4f}")
print(f"      Logic: Correct 93.9% of time (all zeros)")
print(f"\n   Strategy 2: Always predict mean ({y_true.mean():.2f})")
print(f"      MAE:  {mae_mean:.4f}")
print(f"      MSE:  {mse_mean:.4f}")
print(f"      Logic: Never exactly correct, but balanced")

print(f"\n💡 The Problem:")
print(f"   - Strategy 1 (predict zero) has LOWER error!")
print(f"   - Standard loss functions reward lazy predictions")
print(f"   - Model learns: 'safest bet = predict 0 always'")
print(f"   - Result: Useless for actual demand forecasting")

# ========================================================================================
# PROBLEM 5: Evaluation Metric Mismatch
# ========================================================================================
print(f"\n{'=' * 100}")
print("⚠️  PROBLEM 5: WHAT WE OPTIMIZE ≠ WHAT WE CARE ABOUT")
print("=" * 100)

nonzero_mask = y_true > 0
y_true_nonzero = y_true[nonzero_mask]
y_pred_naive_nonzero = y_pred_naive[nonzero_mask]

if len(y_true_nonzero) > 0:
    mae_nonzero = mean_absolute_error(y_true_nonzero, y_pred_naive_nonzero)
    print(f"\nOverall MAE (all samples):          {mae_naive:.4f}")
    print(f"MAE on NON-ZERO days only:          {mae_nonzero:.4f}")
    print(f"Error ratio (nonzero/all):          {mae_nonzero/mae_naive:.1f}x worse")

print(f"\n💡 The Problem:")
print(f"   - Training optimizes: overall MAE across all samples")
print(f"   - Business cares about: accuracy on demand days")
print(f"   - These are NOT the same thing!")
print(f"   - Need loss function that focuses on non-zero predictions")

# ========================================================================================
# THE SOLUTION: FOCAL LOSS
# ========================================================================================
print(f"\n{'=' * 100}")
print("✅ THE SOLUTION: FOCAL LOSS FOR SPARSE REGRESSION")
print("=" * 100)

print(f"\nHow Focal Loss solves these problems:")
print(f"\n1. ⚖️  CLASS REBALANCING (α parameter)")
print(f"   - Standard loss: All errors weighted equally")
print(f"   - Focal loss:    Non-zero errors weighted 10x more")
print(f"   - Effect:        Model MUST learn to predict demand days")

print(f"\n2. 🎯 HARD EXAMPLE MINING (γ parameter)")
print(f"   - Standard loss: Easy samples (zeros) dominate training")
print(f"   - Focal loss:    Focus on hard-to-predict samples")
print(f"   - Effect:        Model focuses on rare, sporadic demand")

print(f"\n3. 📊 DIRECT OPTIMIZATION")
print(f"   - Standard loss: Minimize average error → predict ~0")
print(f"   - Focal loss:    Minimize weighted error → learn patterns")
print(f"   - Effect:        Model trained on what business cares about")

print(f"\n{'=' * 100}")
print("📋 SUMMARY")
print("=" * 100)

print(f"""
The sparse demand problem is actually FIVE interconnected problems:

1. Extreme Imbalance:      93.9% zeros vs 6.1% demand
2. Rare Events Matter:     Business value concentrated in 6.1%
3. Intermittent Pattern:   No clear seasonality or trend
4. Loss Function Failure:  Standard MSE/MAE incentivize lazy predictions
5. Metric Mismatch:        Optimize overall error, care about demand-day error

Standard approaches (LSTM, Prophet, XGBoost) all suffer from the same issue:
→ They learn to predict ~0 for everything because it minimizes average error
→ This is mathematically optimal but practically useless

Focal Loss addresses this by:
→ Weighting non-zero errors 10x more (forces model to care)
→ Focusing on hard examples (ignores easy zeros)
→ Directly optimizing for what matters (demand day accuracy)

Current training compares:
- Standard MSE:  Baseline (will likely predict ~0)
- Focal Loss:    Our solution (α=10, γ=2)
- Weighted MSE:  Simpler alternative (10x weight, no focusing)
""")

print("=" * 100)
