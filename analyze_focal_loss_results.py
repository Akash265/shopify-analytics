"""
Detailed Analysis of Focal Loss Results
Shows prediction behavior on sparse demand data
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 100)
print("🔍 FOCAL LOSS RESULTS - DETAILED BEHAVIOR ANALYSIS")
print("=" * 100)

# Load comparison
comparison = pd.read_csv('models/product_demand/focal_loss_comparison.csv')

print("\n📊 MODEL COMPARISON TABLE")
print("=" * 100)
print(f"{'Model':<20} {'Test MAE':<12} {'Non-Zero MAE':<15} {'WMAPE':<12} {'Overfit Ratio':<15}")
print("-" * 100)

for _, row in comparison.iterrows():
    print(f"{row['model']:<20} {row['test_mae']:<12.4f} {row['test_mae_nonzero']:<15.4f} "
          f"{row['test_wmape']:<12.1f}% {row['overfitting_ratio']:<15.2f}x")

print("\n" + "=" * 100)
print("🎯 ACCURACY ON DEMAND DAYS (Non-Zero MAE)")
print("=" * 100)

# Sort by non-zero MAE
comparison_sorted = comparison.sort_values('test_mae_nonzero')

print("\nRanking by accuracy on ACTUAL DEMAND DAYS:")
for i, (_, row) in enumerate(comparison_sorted.iterrows(), 1):
    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
    improvement_vs_standard = ((comparison[comparison['model'] == 'Standard MSE']['test_mae_nonzero'].values[0] -
                               row['test_mae_nonzero']) /
                               comparison[comparison['model'] == 'Standard MSE']['test_mae_nonzero'].values[0] * 100)

    print(f"{medal} {row['model']:<20} MAE: {row['test_mae_nonzero']:.4f} "
          f"({improvement_vs_standard:+.1f}% vs Standard MSE)")

print("\n" + "=" * 100)
print("📉 OVERALL ERROR (Test MAE)")
print("=" * 100)

comparison_sorted_overall = comparison.sort_values('test_mae')

print("\nRanking by OVERALL test MAE:")
for i, (_, row) in enumerate(comparison_sorted_overall.iterrows(), 1):
    medal = "🥇" if i == 1 else "🥈" if i == 2 else "🥉"
    print(f"{medal} {row['model']:<20} MAE: {row['test_mae']:.4f}")

print("\n" + "=" * 100)
print("⚖️  THE TRADE-OFF ANALYSIS")
print("=" * 100)

print("""
The results reveal a FUNDAMENTAL TRADE-OFF with sparse data:

┌─────────────────────────────────────────────────────────────────────┐
│                    OVERALL ERROR vs DEMAND-DAY ERROR                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  Standard MSE:                                                      │
│    Overall MAE:     0.1650  ✅ (best overall)                      │
│    Non-Zero MAE:    1.1806  ❌ (worst on demand days)              │
│    Strategy:        Predict mostly zeros → minimize avg error      │
│    Business Impact: Misses 44% more demand than Weighted MSE       │
│                                                                     │
│  Weighted MSE:                                                      │
│    Overall MAE:     0.4906  ⚠️  (3x worse overall)                 │
│    Non-Zero MAE:    0.6587  ✅ (best on demand days)               │
│    Strategy:        Aggressively predict demand → catch real events│
│    Business Impact: Best for avoiding stockouts                    │
│                                                                     │
│  Focal Loss:                                                        │
│    Overall MAE:     1.8458  ❌ (11x worse overall)                 │
│    Non-Zero MAE:    0.9850  ⚠️  (middle ground)                    │
│    Strategy:        Very aggressive → too many false positives     │
│    Business Impact: Over-predicts demand, excess inventory         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
""")

print("\n" + "=" * 100)
print("💼 BUSINESS DECISION FRAMEWORK")
print("=" * 100)

print("""
Choose your model based on business priorities:

1️⃣  MINIMIZE PREDICTION ERROR (ML Metric Optimization)
   → Use: Standard MSE
   → Test MAE: 0.1650
   → Pros: Best metrics, publishable results
   → Cons: Misses actual demand, poor for procurement
   → Use case: Research, benchmarking, reporting

2️⃣  MINIMIZE STOCKOUTS (Inventory Management)
   → Use: Weighted MSE
   → Non-Zero MAE: 0.6587 (44% better than Standard MSE)
   → Pros: Catches real demand, reduces stockouts
   → Cons: False positives → some excess inventory
   → Use case: Procurement, inventory planning

3️⃣  BALANCED APPROACH
   → Use: Focal Loss
   → Non-Zero MAE: 0.9850 (17% better than Standard MSE)
   → Pros: Better than baseline, no overfitting
   → Cons: Still significant overall error
   → Use case: When moderate improvement is sufficient

📊 RECOMMENDATION:
   For demand forecasting with 90%+ sparsity:
   - If business cares about CATCHING DEMAND → Weighted MSE
   - If business cares about OVERALL ACCURACY → Standard MSE
   - Focal Loss didn't provide significant advantage over Weighted MSE
""")

print("\n" + "=" * 100)
print("🔬 TECHNICAL INSIGHTS")
print("=" * 100)

print("""
Why didn't Focal Loss outperform Weighted MSE?

1. Complexity vs Benefit:
   - Focal Loss: α(1-pt)^γ × error (complex modulation)
   - Weighted MSE: weight × error (simple reweighting)
   - Result: Extra complexity didn't help

2. Training Convergence:
   - Standard MSE: 59 epochs
   - Focal Loss: 24 epochs ← Converged much faster!
   - Weighted MSE: 41 epochs
   - Insight: Focal loss found solution quickly but wasn't better

3. Overfitting:
   - Focal Loss: 0.98x (actually BETTER on test!)
   - Standard MSE: 1.46x
   - Weighted MSE: 1.59x
   - Insight: Focal loss regularized well but over-predicted

4. The Real Problem:
   - With 90.4% zeros, ANY aggressive loss inflates overall error
   - The 6.1% non-zero samples can't overcome the 93.9% zeros
   - Trade-off is unavoidable with this level of sparsity

CONCLUSION:
Weighted MSE provides the best balance for demand forecasting:
- Simpler than Focal Loss
- 44% better on demand days than Standard MSE
- Only 3x worse overall (acceptable trade-off)
""")

print("=" * 100)
