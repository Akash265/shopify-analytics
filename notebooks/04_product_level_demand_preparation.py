"""
Product-Level Demand Dataset Preparation
Create daily demand per product with comprehensive features
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("📦 PRODUCT-LEVEL DEMAND DATASET PREPARATION")
print("=" * 100)

# Paths
DATA_DIR = Path("data/brazilian_analysis")
OUTPUT_DIR = Path("data/product_demand")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# STEP 1: Load merged transactions
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading merged transaction data...")
print("=" * 100)

merged = pd.read_csv(DATA_DIR / 'merged_transactions.csv')
print(f"   ✓ Loaded {len(merged):,} transaction records")

# Parse dates
merged['order_purchase_timestamp'] = pd.to_datetime(merged['order_purchase_timestamp'])
merged['purchase_date'] = merged['order_purchase_timestamp'].dt.date
merged['purchase_date'] = pd.to_datetime(merged['purchase_date'])

# STEP 2: Calculate product-level daily demand
print(f"\n{'=' * 100}")
print("📊 STEP 2: Aggregating to product-level daily demand...")
print("=" * 100)

# Calculate same_state
merged['same_state'] = (merged['customer_state'] == merged['seller_state']).astype(int)

# Group by date and product
product_daily = merged.groupby(['purchase_date', 'product_id']).agg({
    # Demand (quantity sold)
    'order_item_id': 'count',  # quantity = number of items

    # Product attributes (take first since they're same for a product)
    'product_category_name_english': 'first',
    'product_weight_g': 'first',
    'product_length_cm': 'first',
    'product_height_cm': 'first',
    'product_width_cm': 'first',
    'product_photos_qty': 'first',
    'product_name_lenght': 'first',

    # Price features
    'price': ['mean', 'std', 'min', 'max'],
    'freight_value': 'mean',

    # Performance features
    'avg_review_score': 'mean',
    'delivery_time': 'mean',
    'delivery_delay': 'mean',

    # Geographic
    'same_state': 'mean',

    # Unique counts
    'customer_id': 'nunique',
    'seller_id': 'nunique'
}).reset_index()

# Flatten column names
product_daily.columns = ['_'.join(col).strip('_') if col[1] else col[0]
                         for col in product_daily.columns.values]

# Rename for clarity
product_daily.rename(columns={
    'purchase_date': 'date',
    'order_item_id_count': 'demand_quantity',
    'product_category_name_english_first': 'category',
    'product_weight_g_first': 'weight_g',
    'product_length_cm_first': 'length_cm',
    'product_height_cm_first': 'height_cm',
    'product_width_cm_first': 'width_cm',
    'product_photos_qty_first': 'photos_qty',
    'product_name_lenght_first': 'name_length',
    'price_mean': 'avg_price',
    'price_std': 'std_price',
    'price_min': 'min_price',
    'price_max': 'max_price',
    'freight_value_mean': 'avg_freight',
    'avg_review_score_mean': 'avg_review',
    'delivery_time_mean': 'avg_delivery_time',
    'delivery_delay_mean': 'avg_delivery_delay',
    'same_state_mean': 'pct_same_state',
    'customer_id_nunique': 'unique_customers',
    'seller_id_nunique': 'unique_sellers'
}, inplace=True)

print(f"   ✓ Created product-daily dataset: {len(product_daily):,} records")
print(f"   ✓ Unique products: {product_daily['product_id'].nunique():,}")
print(f"   ✓ Date range: {product_daily['date'].min()} to {product_daily['date'].max()}")

# STEP 3: Filter products with sufficient history
print(f"\n{'=' * 100}")
print("🔍 STEP 3: Filtering products with sufficient sales history...")
print("=" * 100)

# Count days each product appears
product_days = product_daily.groupby('product_id').size()

# Filter: products that appear in at least 30 days (1 month of data)
MIN_DAYS = 30
products_to_keep = product_days[product_days >= MIN_DAYS].index

print(f"   Minimum days required: {MIN_DAYS}")
print(f"   Products with >= {MIN_DAYS} days: {len(products_to_keep):,}")
print(f"   Products filtered out: {product_daily['product_id'].nunique() - len(products_to_keep):,}")

# Filter dataset
product_daily_filtered = product_daily[product_daily['product_id'].isin(products_to_keep)].copy()

print(f"   ✓ Filtered dataset: {len(product_daily_filtered):,} records")
print(f"   ✓ Remaining products: {product_daily_filtered['product_id'].nunique():,}")

# STEP 4: Add product-level statistics
print(f"\n{'=' * 100}")
print("📊 STEP 4: Adding product-level statistics...")
print("=" * 100)

# Calculate product statistics
product_stats = product_daily_filtered.groupby('product_id').agg({
    'demand_quantity': ['mean', 'std', 'sum'],
    'avg_price': 'mean',
    'category': 'first'
}).reset_index()

product_stats.columns = ['product_id', 'product_avg_demand', 'product_std_demand',
                         'product_total_demand', 'product_avg_price', 'product_category']

# Merge back
product_daily_filtered = product_daily_filtered.merge(product_stats, on='product_id', how='left')

print(f"   ✓ Added product statistics")

# STEP 5: Create complete time series per product
print(f"\n{'=' * 100}")
print("📅 STEP 5: Creating complete time series (filling missing dates)...")
print("=" * 100)

# Get date range
date_range = pd.date_range(
    start=product_daily_filtered['date'].min(),
    end=product_daily_filtered['date'].max(),
    freq='D'
)

# Create complete time series for each product
complete_records = []

for product_id in products_to_keep:
    # Get product data
    product_data = product_daily_filtered[product_daily_filtered['product_id'] == product_id]

    # Create complete date range for this product
    product_dates = pd.DataFrame({'date': date_range})
    product_dates['product_id'] = product_id

    # Merge with actual data
    product_complete = product_dates.merge(product_data, on=['date', 'product_id'], how='left')

    # Fill demand_quantity with 0 for missing dates
    product_complete['demand_quantity'] = product_complete['demand_quantity'].fillna(0)

    # Forward fill product attributes
    for col in ['category', 'weight_g', 'length_cm', 'height_cm', 'width_cm',
                'photos_qty', 'name_length', 'product_avg_demand', 'product_std_demand',
                'product_total_demand', 'product_avg_price', 'product_category']:
        if col in product_complete.columns:
            product_complete[col] = product_complete[col].fillna(method='ffill').fillna(method='bfill')

    complete_records.append(product_complete)

# Combine all products
complete_df = pd.concat(complete_records, ignore_index=True)

print(f"   ✓ Complete time series: {len(complete_df):,} records")
print(f"   ✓ Products: {complete_df['product_id'].nunique():,}")
print(f"   ✓ Days per product: {len(date_range)}")

# STEP 6: Add temporal features
print(f"\n{'=' * 100}")
print("🕐 STEP 6: Adding temporal features...")
print("=" * 100)

complete_df['year'] = complete_df['date'].dt.year
complete_df['month'] = complete_df['date'].dt.month
complete_df['quarter'] = complete_df['date'].dt.quarter
complete_df['day_of_week'] = complete_df['date'].dt.dayofweek
complete_df['day_of_month'] = complete_df['date'].dt.day
complete_df['week_of_year'] = complete_df['date'].dt.isocalendar().week
complete_df['is_weekend'] = (complete_df['day_of_week'] >= 5).astype(int)
complete_df['is_month_start'] = complete_df['date'].dt.is_month_start.astype(int)
complete_df['is_month_end'] = complete_df['date'].dt.is_month_end.astype(int)

# Cyclical encoding
complete_df['day_of_week_sin'] = np.sin(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['day_of_week_cos'] = np.cos(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['month_sin'] = np.sin(2 * np.pi * complete_df['month'] / 12)
complete_df['month_cos'] = np.cos(2 * np.pi * complete_df['month'] / 12)

print(f"   ✓ Added temporal features")

# STEP 7: Add product-level lag and rolling features
print(f"\n{'=' * 100}")
print("⏱️  STEP 7: Adding product-level lag and rolling features...")
print("=" * 100)

# Sort by product and date
complete_df = complete_df.sort_values(['product_id', 'date']).reset_index(drop=True)

# Add lag features per product
for lag in [1, 7, 14, 28]:
    complete_df[f'demand_lag_{lag}'] = complete_df.groupby('product_id')['demand_quantity'].shift(lag)

# Add rolling features per product
for window in [7, 14, 28]:
    complete_df[f'demand_rolling_mean_{window}'] = (
        complete_df.groupby('product_id')['demand_quantity']
        .shift(1).rolling(window=window, min_periods=1).mean().reset_index(0, drop=True)
    )
    complete_df[f'demand_rolling_std_{window}'] = (
        complete_df.groupby('product_id')['demand_quantity']
        .shift(1).rolling(window=window, min_periods=1).std().reset_index(0, drop=True)
    )
    complete_df[f'demand_rolling_max_{window}'] = (
        complete_df.groupby('product_id')['demand_quantity']
        .shift(1).rolling(window=window, min_periods=1).max().reset_index(0, drop=True)
    )

# Add EMA
for span in [7, 14]:
    complete_df[f'demand_ema_{span}'] = (
        complete_df.groupby('product_id')['demand_quantity']
        .shift(1).ewm(span=span, adjust=False).mean().reset_index(0, drop=True)
    )

print(f"   ✓ Added lag and rolling features")

# STEP 8: Add category-level features
print(f"\n{'=' * 100}")
print("📊 STEP 8: Adding category-level aggregated features...")
print("=" * 100)

# Calculate category daily demand
category_daily = complete_df.groupby(['date', 'category'])['demand_quantity'].sum().reset_index()
category_daily.columns = ['date', 'category', 'category_daily_demand']

# Merge back
complete_df = complete_df.merge(category_daily, on=['date', 'category'], how='left')

# Category rolling features
complete_df = complete_df.sort_values(['category', 'date']).reset_index(drop=True)
complete_df['category_demand_rolling_7'] = (
    complete_df.groupby('category')['category_daily_demand']
    .shift(1).rolling(window=7, min_periods=1).mean().reset_index(0, drop=True)
)

# Re-sort by product and date
complete_df = complete_df.sort_values(['product_id', 'date']).reset_index(drop=True)

print(f"   ✓ Added category-level features")

# STEP 9: Handle missing values
print(f"\n{'=' * 100}")
print("🔍 STEP 9: Handling missing values...")
print("=" * 100)

missing_before = complete_df.isnull().sum().sum()
complete_df = complete_df.fillna(0)
missing_after = complete_df.isnull().sum().sum()

print(f"   ✓ Missing values before: {missing_before:,}")
print(f"   ✓ Missing values after: {missing_after:,}")

# STEP 10: Create train/val/test splits (temporal)
print(f"\n{'=' * 100}")
print("✂️  STEP 10: Creating temporal train/validation/test splits...")
print("=" * 100)

# Get unique dates
unique_dates = sorted(complete_df['date'].unique())
total_days = len(unique_dates)

# 70% train, 15% val, 15% test
train_end_idx = int(total_days * 0.70)
val_end_idx = int(total_days * 0.85)

train_end_date = unique_dates[train_end_idx]
val_end_date = unique_dates[val_end_idx]

train_df = complete_df[complete_df['date'] < train_end_date].copy()
val_df = complete_df[(complete_df['date'] >= train_end_date) &
                     (complete_df['date'] < val_end_date)].copy()
test_df = complete_df[complete_df['date'] >= val_end_date].copy()

print(f"\n   Split Summary:")
print(f"   - Training:   {len(train_df):>8,} records, {train_df['date'].min().date()} to {train_df['date'].max().date()}")
print(f"   - Validation: {len(val_df):>8,} records, {val_df['date'].min().date()} to {val_df['date'].max().date()}")
print(f"   - Test:       {len(test_df):>8,} records, {test_df['date'].min().date()} to {test_df['date'].max().date()}")

print(f"\n   Products in each split:")
print(f"   - Training:   {train_df['product_id'].nunique():,} products")
print(f"   - Validation: {val_df['product_id'].nunique():,} products")
print(f"   - Test:       {test_df['product_id'].nunique():,} products")

# STEP 11: Save datasets
print(f"\n{'=' * 100}")
print("💾 STEP 11: Saving product-level demand datasets...")
print("=" * 100)

# Save complete dataset
complete_df.to_csv(OUTPUT_DIR / 'product_daily_demand_complete.csv', index=False)
print(f"   ✓ Saved: product_daily_demand_complete.csv ({len(complete_df):,} rows)")

# Save splits
train_df.to_csv(OUTPUT_DIR / 'train_data.csv', index=False)
val_df.to_csv(OUTPUT_DIR / 'val_data.csv', index=False)
test_df.to_csv(OUTPUT_DIR / 'test_data.csv', index=False)
print(f"   ✓ Saved: train/val/test splits")

# Save product and category mappings for embeddings
product_mapping = {product_id: idx for idx, product_id in enumerate(complete_df['product_id'].unique())}
category_mapping = {cat: idx for idx, cat in enumerate(complete_df['category'].unique())}

with open(OUTPUT_DIR / 'product_mapping.json', 'w') as f:
    json.dump(product_mapping, f)
with open(OUTPUT_DIR / 'category_mapping.json', 'w') as f:
    json.dump(category_mapping, f)

print(f"   ✓ Saved: product and category mappings")

# Save metadata
metadata = {
    'total_products': int(complete_df['product_id'].nunique()),
    'total_categories': int(complete_df['category'].nunique()),
    'total_days': total_days,
    'date_range': {
        'start': str(complete_df['date'].min().date()),
        'end': str(complete_df['date'].max().date())
    },
    'splits': {
        'train': {'records': int(len(train_df)), 'products': int(train_df['product_id'].nunique())},
        'val': {'records': int(len(val_df)), 'products': int(val_df['product_id'].nunique())},
        'test': {'records': int(len(test_df)), 'products': int(test_df['product_id'].nunique())}
    },
    'target_variable': 'demand_quantity',
    'features': list(complete_df.columns)
}

with open(OUTPUT_DIR / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"   ✓ Saved: metadata.json")

# STEP 12: Summary statistics
print(f"\n{'=' * 100}")
print("📊 STEP 12: Summary Statistics")
print("=" * 100)

print(f"\n   Overall Statistics:")
print(f"   - Total records: {len(complete_df):,}")
print(f"   - Total products: {complete_df['product_id'].nunique():,}")
print(f"   - Total categories: {complete_df['category'].nunique():,}")
print(f"   - Total days: {total_days}")
print(f"   - Total demand: {complete_df['demand_quantity'].sum():,.0f} units")
print(f"   - Average daily demand per product: {complete_df['demand_quantity'].mean():.2f} units")

print(f"\n   Top 10 Categories by Total Demand:")
top_categories = complete_df.groupby('category')['demand_quantity'].sum().sort_values(ascending=False).head(10)
for i, (cat, demand) in enumerate(top_categories.items(), 1):
    print(f"   {i:>2}. {cat:>30s}: {demand:>8,.0f} units")

print(f"\n   Demand Distribution:")
print(complete_df['demand_quantity'].describe())

print(f"\n   Sample of dataset:")
print(complete_df[['date', 'product_id', 'category', 'demand_quantity',
                   'demand_lag_7', 'demand_rolling_mean_7']].head(10))

print(f"\n{'=' * 100}")
print("✅ PRODUCT-LEVEL DEMAND DATASET PREPARATION COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Created product-level daily demand dataset")
print(f"   ✓ {complete_df['product_id'].nunique():,} products with >= {MIN_DAYS} days of data")
print(f"   ✓ {len(complete_df):,} total records")
print(f"   ✓ Added temporal, lag, rolling, and category features")
print(f"   ✓ Created temporal train/val/test splits")

print(f"\n📁 Output Files:")
print(f"   - {OUTPUT_DIR / 'product_daily_demand_complete.csv'}")
print(f"   - {OUTPUT_DIR / 'train_data.csv'}")
print(f"   - {OUTPUT_DIR / 'val_data.csv'}")
print(f"   - {OUTPUT_DIR / 'test_data.csv'}")
print(f"   - {OUTPUT_DIR / 'product_mapping.json'}")
print(f"   - {OUTPUT_DIR / 'category_mapping.json'}")
print(f"   - {OUTPUT_DIR / 'metadata.json'}")

print(f"\n🚀 Next Steps:")
print(f"   1. Train global XGBoost model with product_id as categorical feature")
print(f"   2. Train global LSTM model with product embeddings")
print(f"   3. Train Prophet models per category or top products")
print(f"   4. Evaluate and check for overfitting")
print("=" * 100)
