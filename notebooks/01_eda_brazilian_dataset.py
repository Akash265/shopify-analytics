"""
Exploratory Data Analysis - Brazilian E-commerce Dataset
Comprehensive data profiling, quality assessment, and visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("📊 EXPLORATORY DATA ANALYSIS - Brazilian E-commerce Dataset")
print("=" * 80)

# Paths
DATA_DIR = Path("BrazillianDataset")
OUTPUT_DIR = Path("data/brazilian_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Step 1: Load all datasets
print("\n📥 Step 1: Loading datasets...")

datasets = {}
files = {
    'orders': 'olist_orders_dataset.csv',
    'order_items': 'olist_order_items_dataset.csv',
    'products': 'olist_products_dataset.csv',
    'customers': 'olist_customers_dataset.csv',
    'sellers': 'olist_sellers_dataset.csv',
    'product_translation': 'product_category_name_translation.csv'
}

for name, filename in files.items():
    try:
        df = pd.read_csv(DATA_DIR / filename)
        datasets[name] = df
        print(f"   ✓ {name}: {len(df):,} records, {df.shape[1]} columns")
    except Exception as e:
        print(f"   ❌ {name}: {e}")

# Step 2: Data Quality Assessment
print("\n🔍 Step 2: Data Quality Assessment...")

print("\n📋 Orders Dataset:")
orders = datasets['orders']
print(f"   - Shape: {orders.shape}")
print(f"   - Date range: {orders['order_purchase_timestamp'].min()} to {orders['order_purchase_timestamp'].max()}")
print(f"   - Missing values:")
for col in orders.columns:
    missing = orders[col].isnull().sum()
    if missing > 0:
        print(f"      {col}: {missing:,} ({missing/len(orders)*100:.1f}%)")

print("\n📦 Order Items Dataset:")
order_items = datasets['order_items']
print(f"   - Shape: {order_items.shape}")
print(f"   - Total items: {order_items['order_item_id'].sum():,}")
print(f"   - Unique products: {order_items['product_id'].nunique():,}")

# Step 3: Temporal Analysis
print("\n📅 Step 3: Temporal Analysis...")

orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'])
orders['date'] = orders['order_purchase_timestamp'].dt.date
orders['year'] = orders['order_purchase_timestamp'].dt.year
orders['month'] = orders['order_purchase_timestamp'].dt.month
orders['day_of_week'] = orders['order_purchase_timestamp'].dt.day_name()

# Daily orders
daily_orders = orders.groupby('date').size().reset_index(name='order_count')
print(f"   - Date range: {daily_orders['date'].min()} to {daily_orders['date'].max()}")
print(f"   - Total days: {len(daily_orders)}")
print(f"   - Average daily orders: {daily_orders['order_count'].mean():.1f}")
print(f"   - Max daily orders: {daily_orders['order_count'].max()}")
print(f"   - Min daily orders: {daily_orders['order_count'].min()}")

# Monthly trend
monthly_orders = orders.groupby(['year', 'month']).size().reset_index(name='order_count')
print(f"\n   📈 Monthly Trend (last 6 months):")
print(monthly_orders.tail(6).to_string(index=False))

# Day of week pattern
dow_orders = orders.groupby('day_of_week').size().sort_values(ascending=False)
print(f"\n   📅 Orders by Day of Week:")
for day, count in dow_orders.items():
    print(f"      {day}: {count:,}")

# Step 4: Product Analysis
print("\n📦 Step 4: Product Analysis...")

# Merge order items with products
items_products = order_items.merge(datasets['products'], on='product_id', how='left')
items_products = items_products.merge(datasets['product_translation'], on='product_category_name', how='left')

print(f"   - Unique product categories: {items_products['product_category_name_english'].nunique()}")
print(f"   - Total revenue: R$ {order_items['price'].sum():,.2f}")

# Top categories
top_categories = items_products['product_category_name_english'].value_counts().head(10)
print(f"\n   🏆 Top 10 Product Categories:")
for cat, count in top_categories.items():
    if pd.notna(cat):
        print(f"      {cat}: {count:,} items")

# Step 5: Statistical Summary
print("\n📊 Step 5: Statistical Summary...")

print("\n   Order Items - Price Distribution:")
print(order_items['price'].describe())

print("\n   Order Items - Quantity (assuming 1 per item):")
items_per_order = order_items.groupby('order_id').size()
print(items_per_order.describe())

# Step 6: Data Quality Issues
print("\n⚠️  Step 6: Data Quality Issues...")

issues = []

# Check for missing timestamps
missing_timestamps = orders['order_purchase_timestamp'].isnull().sum()
if missing_timestamps > 0:
    issues.append(f"Missing purchase timestamps: {missing_timestamps}")

# Check for future dates
future_orders = orders[orders['order_purchase_timestamp'] > pd.Timestamp.now()]
if len(future_orders) > 0:
    issues.append(f"Future dated orders: {len(future_orders)}")

# Check for duplicate orders
duplicates = orders['order_id'].duplicated().sum()
if duplicates > 0:
    issues.append(f"Duplicate order IDs: {duplicates}")

if issues:
    for issue in issues:
        print(f"   ⚠️  {issue}")
else:
    print("   ✅ No major data quality issues found")

# Step 7: Save processed data for modeling
print("\n💾 Step 7: Creating demand aggregation...")

# Aggregate daily demand
daily_demand = orders.groupby('date').agg({
    'order_id': 'count',
    'customer_id': 'nunique'
}).reset_index()
daily_demand.columns = ['date', 'orders', 'unique_customers']

# Add order items count
items_by_date = order_items.merge(
    orders[['order_id', 'order_purchase_timestamp']],
    on='order_id'
)
items_by_date['date'] = pd.to_datetime(items_by_date['order_purchase_timestamp']).dt.date

daily_items = items_by_date.groupby('date').agg({
    'order_item_id': 'count',
    'price': 'sum'
}).reset_index()
daily_items.columns = ['date', 'total_items', 'total_revenue']

# Merge
daily_demand = daily_demand.merge(daily_items, on='date', how='left')
daily_demand = daily_demand.fillna(0)

print(f"   ✓ Created daily demand dataset: {len(daily_demand)} days")
print(f"   - Columns: {list(daily_demand.columns)}")
print(f"\n   Sample:")
print(daily_demand.head(10).to_string(index=False))

# Save
output_file = OUTPUT_DIR / 'daily_demand.csv'
daily_demand.to_csv(output_file, index=False)
print(f"\n   ✓ Saved to: {output_file}")

# Summary statistics
print("\n📊 Summary Statistics:")
print(daily_demand[['orders', 'total_items', 'total_revenue']].describe())

print("\n" + "=" * 80)
print("✅ EDA COMPLETE!")
print("=" * 80)

print("\n📁 Generated Files:")
print(f"   - {output_file}")

print("\n🚀 Next Steps:")
print("   1. Review the daily_demand.csv file")
print("   2. Run feature engineering pipeline")
print("   3. Train forecasting models")
print("=" * 80)
