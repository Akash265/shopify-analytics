"""
Comprehensive EDA - Brazilian E-commerce Dataset (ALL 9 Files)
Complete analysis with relationship mapping, feature importance, and data profiling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set display options
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)

print("=" * 100)
print("📊 COMPREHENSIVE EDA - Brazilian E-commerce Dataset (ALL 9 FILES)")
print("=" * 100)

# Paths
DATA_DIR = Path("BrazillianDataset")
OUTPUT_DIR = Path("data/brazilian_analysis")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Define all 9 datasets
DATASETS = {
    'orders': 'olist_orders_dataset.csv',
    'order_items': 'olist_order_items_dataset.csv',
    'order_payments': 'olist_order_payments_dataset.csv',
    'order_reviews': 'olist_order_reviews_dataset.csv',
    'products': 'olist_products_dataset.csv',
    'customers': 'olist_customers_dataset.csv',
    'sellers': 'olist_sellers_dataset.csv',
    'geolocation': 'olist_geolocation_dataset.csv',
    'product_translation': 'product_category_name_translation.csv'
}

print(f"\n📥 STEP 1: Loading ALL {len(DATASETS)} datasets...")
print("=" * 100)

# Load all datasets
data = {}
for name, filename in DATASETS.items():
    file_path = DATA_DIR / filename
    try:
        df = pd.read_csv(file_path)
        data[name] = df
        print(f"✓ {name:20s}: {len(df):>7,} rows × {len(df.columns):>2} columns")
    except Exception as e:
        print(f"✗ {name:20s}: ERROR - {e}")

print(f"\n{'=' * 100}")
print("🔍 STEP 2: Schema Analysis - Understanding Table Relationships")
print("=" * 100)

# Analyze each dataset schema
for name, df in data.items():
    print(f"\n📋 {name.upper()} Dataset:")
    print(f"   Shape: {df.shape}")
    print(f"   Columns: {list(df.columns)}")

    # Identify key columns
    key_cols = [col for col in df.columns if 'id' in col.lower()]
    if key_cols:
        print(f"   Key columns: {key_cols}")

    # Check for date columns
    date_cols = [col for col in df.columns if any(x in col.lower() for x in ['date', 'timestamp'])]
    if date_cols:
        print(f"   Date columns: {date_cols}")

    # Show data types
    print(f"   Data types:\n{df.dtypes.value_counts()}")

print(f"\n{'=' * 100}")
print("🔗 STEP 3: Relationship Mapping")
print("=" * 100)

print("""
Database Schema Relationships:
┌─────────────────────────────────────────────────────────────────────┐
│                     BRAZILIAN E-COMMERCE DATABASE                   │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌──────────┐      ┌──────────────┐      ┌────────────┐           │
│  │ CUSTOMERS│──────│    ORDERS    │──────│  PAYMENTS  │           │
│  └──────────┘      └──────────────┘      └────────────┘           │
│       │                   │                                         │
│       │                   │                                         │
│       │            ┌──────────────┐                                │
│       │            │ ORDER_ITEMS  │                                │
│       │            └──────────────┘                                │
│       │                   │                                         │
│       │                   ├────────┐                               │
│       │                   │        │                               │
│       │             ┌──────────┐  ┌─────────┐                     │
│       │             │ PRODUCTS │  │ SELLERS │                     │
│       │             └──────────┘  └─────────┘                     │
│       │                   │            │                           │
│       │                   │            │                           │
│       │          ┌──────────────┐     │                           │
│       │          │ TRANSLATION  │     │                           │
│       │          └──────────────┘     │                           │
│       │                                │                           │
│       └────────────────────────────────┴──────────┐               │
│                                                     │               │
│                                              ┌────────────┐        │
│                                              │ GEOLOCATION│        │
│                                              └────────────┘        │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

Key Relationships:
1. customers.customer_id → orders.customer_id
2. orders.order_id → order_items.order_id
3. orders.order_id → order_payments.order_id
4. orders.order_id → order_reviews.order_id
5. order_items.product_id → products.product_id
6. order_items.seller_id → sellers.seller_id
7. products.product_category_name → product_translation.product_category_name
8. customers.customer_zip_code_prefix → geolocation.geolocation_zip_code_prefix
9. sellers.seller_zip_code_prefix → geolocation.geolocation_zip_code_prefix
""")

print(f"\n{'=' * 100}")
print("📊 STEP 4: Data Quality Assessment for Each Dataset")
print("=" * 100)

quality_report = {}

for name, df in data.items():
    print(f"\n{'─' * 100}")
    print(f"📋 {name.upper()} - Data Quality Report")
    print(f"{'─' * 100}")

    report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': {},
        'duplicates': 0,
        'unique_counts': {}
    }

    # Missing values
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    if missing.sum() > 0:
        print(f"\n   ⚠️  Missing Values:")
        for col in missing[missing > 0].index:
            print(f"      {col}: {missing[col]:,} ({missing_pct[col]:.2f}%)")
            report['missing_values'][col] = {'count': int(missing[col]), 'percentage': float(missing_pct[col])}
    else:
        print(f"   ✓ No missing values")

    # Duplicates
    duplicates = df.duplicated().sum()
    report['duplicates'] = int(duplicates)
    if duplicates > 0:
        print(f"\n   ⚠️  Duplicate rows: {duplicates:,} ({duplicates/len(df)*100:.2f}%)")
    else:
        print(f"   ✓ No duplicate rows")

    # Unique value counts for ID columns
    id_cols = [col for col in df.columns if 'id' in col.lower()]
    if id_cols:
        print(f"\n   🔑 Unique counts for ID columns:")
        for col in id_cols:
            unique_count = df[col].nunique()
            print(f"      {col}: {unique_count:,} unique values")
            report['unique_counts'][col] = int(unique_count)

    quality_report[name] = report

print(f"\n{'=' * 100}")
print("📅 STEP 5: Temporal Analysis - Date Range and Patterns")
print("=" * 100)

# Focus on orders dataset for temporal analysis
orders = data['orders']

# Parse all date columns
date_columns = ['order_purchase_timestamp', 'order_approved_at',
                'order_delivered_carrier_date', 'order_delivered_customer_date',
                'order_estimated_delivery_date']

for col in date_columns:
    if col in orders.columns:
        orders[col] = pd.to_datetime(orders[col], errors='coerce')

print(f"\n📊 Temporal Coverage:")
print(f"   Purchase dates: {orders['order_purchase_timestamp'].min()} to {orders['order_purchase_timestamp'].max()}")
print(f"   Total span: {(orders['order_purchase_timestamp'].max() - orders['order_purchase_timestamp'].min()).days} days")

# Extract temporal features from purchase timestamp
orders['purchase_date'] = orders['order_purchase_timestamp'].dt.date
orders['purchase_year'] = orders['order_purchase_timestamp'].dt.year
orders['purchase_month'] = orders['order_purchase_timestamp'].dt.month
orders['purchase_day'] = orders['order_purchase_timestamp'].dt.day
orders['purchase_dayofweek'] = orders['order_purchase_timestamp'].dt.dayofweek
orders['purchase_hour'] = orders['order_purchase_timestamp'].dt.hour

# Orders by year-month
print(f"\n📈 Orders by Year-Month:")
monthly = orders.groupby([orders['purchase_year'], orders['purchase_month']]).size()
for (year, month), count in monthly.items():
    print(f"   {year}-{month:02d}: {count:>6,} orders")

# Orders by day of week
print(f"\n📅 Orders by Day of Week:")
dow_names = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
dow_counts = orders['purchase_dayofweek'].value_counts().sort_index()
for dow, count in dow_counts.items():
    print(f"   {dow_names[dow]:>10s}: {count:>6,} orders ({count/len(orders)*100:.1f}%)")

# Order status distribution
print(f"\n📦 Order Status Distribution:")
status_counts = orders['order_status'].value_counts()
for status, count in status_counts.items():
    print(f"   {status:>20s}: {count:>6,} ({count/len(orders)*100:.1f}%)")

print(f"\n{'=' * 100}")
print("💰 STEP 6: Payment Analysis")
print("=" * 100)

payments = data['order_payments']

print(f"\n💳 Payment Types:")
payment_types = payments.groupby('payment_type').agg({
    'payment_value': ['count', 'sum', 'mean']
}).round(2)
print(payment_types)

print(f"\n💵 Payment Statistics:")
print(f"   Total revenue: R$ {payments['payment_value'].sum():,.2f}")
print(f"   Average payment: R$ {payments['payment_value'].mean():,.2f}")
print(f"   Median payment: R$ {payments['payment_value'].median():,.2f}")
print(f"   Average installments: {payments['payment_installments'].mean():.2f}")

print(f"\n{'=' * 100}")
print("📦 STEP 7: Product Analysis")
print("=" * 100)

products = data['products']
order_items = data['order_items']
translation = data['product_translation']

# Merge products with translation
products_translated = products.merge(
    translation,
    on='product_category_name',
    how='left'
)

print(f"\n📊 Product Statistics:")
print(f"   Total products: {len(products):,}")
print(f"   Unique categories: {products['product_category_name'].nunique()}")
print(f"   Products with missing category: {products['product_category_name'].isnull().sum()}")

# Top categories by number of items sold
category_sales = order_items.merge(
    products_translated[['product_id', 'product_category_name_english']],
    on='product_id',
    how='left'
)

print(f"\n🏆 Top 15 Product Categories by Items Sold:")
top_categories = category_sales['product_category_name_english'].value_counts().head(15)
for i, (category, count) in enumerate(top_categories.items(), 1):
    print(f"   {i:>2}. {category if pd.notna(category) else 'Unknown':>30s}: {count:>7,} items")

# Product dimensions analysis
print(f"\n📐 Product Dimensions Statistics:")
dimension_cols = ['product_weight_g', 'product_length_cm', 'product_height_cm', 'product_width_cm']
print(products[dimension_cols].describe())

print(f"\n{'=' * 100}")
print("⭐ STEP 8: Review Analysis")
print("=" * 100)

reviews = data['order_reviews']

print(f"\n📊 Review Statistics:")
print(f"   Total reviews: {len(reviews):,}")
print(f"   Average score: {reviews['review_score'].mean():.2f}")
print(f"   Median score: {reviews['review_score'].median():.0f}")

print(f"\n⭐ Review Score Distribution:")
score_dist = reviews['review_score'].value_counts().sort_index(ascending=False)
for score, count in score_dist.items():
    stars = '★' * int(score)
    print(f"   {stars:>5s} ({score}): {count:>6,} ({count/len(reviews)*100:.1f}%)")

print(f"\n{'=' * 100}")
print("🌍 STEP 9: Geographic Analysis")
print("=" * 100)

customers = data['customers']
sellers = data['sellers']

print(f"\n📍 Customer Geographic Distribution:")
top_customer_cities = customers['customer_city'].value_counts().head(10)
print(f"   Top 10 Customer Cities:")
for i, (city, count) in enumerate(top_customer_cities.items(), 1):
    print(f"   {i:>2}. {city:>30s}: {count:>6,} customers")

print(f"\n   Customer States:")
state_dist = customers['customer_state'].value_counts()
for state, count in state_dist.head(10).items():
    print(f"   {state:>5s}: {count:>6,} customers ({count/len(customers)*100:.1f}%)")

print(f"\n📍 Seller Geographic Distribution:")
print(f"   Total sellers: {len(sellers):,}")
print(f"   Unique seller cities: {sellers['seller_city'].nunique()}")
print(f"   Unique seller states: {sellers['seller_state'].nunique()}")

print(f"\n{'=' * 100}")
print("🔗 STEP 10: Creating Comprehensive Merged Dataset")
print("=" * 100)

print(f"\n⚙️  Merging all datasets into comprehensive feature set...")

# Start with orders
merged = orders.copy()
print(f"   1. Base: orders ({len(merged):,} rows)")

# Add customer information
merged = merged.merge(
    customers,
    on='customer_id',
    how='left',
    suffixes=('', '_customer')
)
print(f"   2. + customers ({len(merged):,} rows)")

# Add order items (one-to-many: will increase rows)
merged = merged.merge(
    order_items,
    on='order_id',
    how='left'
)
print(f"   3. + order_items ({len(merged):,} rows)")

# Add product information
merged = merged.merge(
    products_translated,
    on='product_id',
    how='left',
    suffixes=('', '_product')
)
print(f"   4. + products ({len(merged):,} rows)")

# Add seller information
merged = merged.merge(
    sellers,
    on='seller_id',
    how='left',
    suffixes=('', '_seller')
)
print(f"   5. + sellers ({len(merged):,} rows)")

# Add payment information (aggregate by order)
payment_agg = payments.groupby('order_id').agg({
    'payment_value': ['sum', 'mean', 'count'],
    'payment_installments': 'mean'
}).reset_index()
payment_agg.columns = ['order_id', 'total_payment', 'avg_payment', 'payment_count', 'avg_installments']

merged = merged.merge(
    payment_agg,
    on='order_id',
    how='left'
)
print(f"   6. + payments aggregated ({len(merged):,} rows)")

# Add review information
review_agg = reviews.groupby('order_id').agg({
    'review_score': 'mean',
    'review_id': 'count'
}).reset_index()
review_agg.columns = ['order_id', 'avg_review_score', 'review_count']

merged = merged.merge(
    review_agg,
    on='order_id',
    how='left'
)
print(f"   7. + reviews aggregated ({len(merged):,} rows)")

print(f"\n✓ Final merged dataset: {merged.shape}")
print(f"   Rows: {len(merged):,}")
print(f"   Columns: {len(merged.columns)}")

# Calculate delivery times
merged['delivery_time'] = (merged['order_delivered_customer_date'] - merged['order_purchase_timestamp']).dt.total_seconds() / 86400
merged['carrier_time'] = (merged['order_delivered_carrier_date'] - merged['order_purchase_timestamp']).dt.total_seconds() / 86400
merged['delivery_delay'] = (merged['order_delivered_customer_date'] - merged['order_estimated_delivery_date']).dt.total_seconds() / 86400

print(f"\n📊 Calculated Features:")
print(f"   - delivery_time: days from purchase to delivery")
print(f"   - carrier_time: days from purchase to carrier")
print(f"   - delivery_delay: days difference from estimated delivery")

print(f"\n{'=' * 100}")
print("📊 STEP 11: Feature Importance Analysis")
print("=" * 100)

# Select numeric columns for correlation analysis
numeric_cols = merged.select_dtypes(include=[np.number]).columns.tolist()

# Remove ID columns
feature_cols = [col for col in numeric_cols if 'id' not in col.lower()]

print(f"\n🔢 Numeric features available for analysis: {len(feature_cols)}")
print(f"   Features: {feature_cols[:20]}...")

# Create target variable: daily total revenue
daily_agg = merged.groupby('purchase_date').agg({
    'order_id': 'nunique',  # unique orders
    'price': 'sum',  # total revenue from order items
    'freight_value': 'sum',  # total freight
    'total_payment': 'sum',  # total payments
    'product_id': 'nunique',  # unique products
    'customer_id': 'nunique',  # unique customers
    'seller_id': 'nunique',  # unique sellers
    'avg_review_score': 'mean',  # average review score
    'delivery_time': 'mean',  # average delivery time
    'delivery_delay': 'mean',  # average delivery delay
}).reset_index()

daily_agg.columns = ['date', 'daily_orders', 'daily_revenue', 'daily_freight',
                     'daily_total_payment', 'daily_unique_products', 'daily_unique_customers',
                     'daily_unique_sellers', 'avg_daily_review_score', 'avg_delivery_time',
                     'avg_delivery_delay']

print(f"\n📅 Daily Aggregated Dataset:")
print(f"   Shape: {daily_agg.shape}")
print(f"   Date range: {daily_agg['date'].min()} to {daily_agg['date'].max()}")
print(f"\n   Sample:")
print(daily_agg.head(10))

# Save comprehensive datasets
print(f"\n{'=' * 100}")
print("💾 STEP 12: Saving Processed Datasets")
print("=" * 100)

# Save merged transactional data
merged.to_csv(OUTPUT_DIR / 'merged_transactions.csv', index=False)
print(f"   ✓ Saved: merged_transactions.csv ({len(merged):,} rows × {len(merged.columns)} cols)")

# Save daily aggregated data
daily_agg.to_csv(OUTPUT_DIR / 'daily_aggregated.csv', index=False)
print(f"   ✓ Saved: daily_aggregated.csv ({len(daily_agg):,} rows × {len(daily_agg.columns)} cols)")

# Save feature list
import json
feature_metadata = {
    'transaction_features': list(merged.columns),
    'daily_aggregated_features': list(daily_agg.columns),
    'numeric_features': feature_cols,
    'date_columns': date_columns,
    'total_transactions': int(len(merged)),
    'total_days': int(len(daily_agg)),
    'date_range': {
        'start': str(daily_agg['date'].min()),
        'end': str(daily_agg['date'].max())
    }
}

with open(OUTPUT_DIR / 'feature_metadata.json', 'w') as f:
    json.dump(feature_metadata, f, indent=2)
print(f"   ✓ Saved: feature_metadata.json")

print(f"\n{'=' * 100}")
print("📊 STEP 13: Statistical Summary")
print("=" * 100)

print(f"\n📈 Daily Revenue Statistics:")
print(daily_agg[['daily_revenue', 'daily_orders', 'daily_unique_customers']].describe())

print(f"\n{'=' * 100}")
print("✅ COMPREHENSIVE EDA COMPLETE!")
print("=" * 100)

print(f"\n📊 Summary:")
print(f"   ✓ Analyzed all 9 datasets")
print(f"   ✓ Identified relationships and merged data")
print(f"   ✓ Created comprehensive transactional dataset: {len(merged):,} records")
print(f"   ✓ Created daily aggregated dataset: {len(daily_agg):,} days")
print(f"   ✓ Generated {len(feature_cols)} potential features")

print(f"\n📁 Output Files:")
print(f"   - {OUTPUT_DIR / 'merged_transactions.csv'}")
print(f"   - {OUTPUT_DIR / 'daily_aggregated.csv'}")
print(f"   - {OUTPUT_DIR / 'feature_metadata.json'}")

print(f"\n🚀 Next Steps:")
print(f"   1. Feature engineering on daily_aggregated.csv")
print(f"   2. Add temporal, lag, and rolling features")
print(f"   3. Train ensemble models (XGBoost, LSTM, Prophet)")
print(f"   4. Evaluate and compare models")

print("=" * 100)
