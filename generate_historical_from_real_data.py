#!/usr/bin/env python3
"""
Generate Historical Demand Data from Real Shopify Data
Uses your actual SKUs, locations, and demand patterns to create realistic historical data
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

def main():
    print("=" * 80)
    print("📊 Generating Historical Data from Real Shopify Patterns")
    print("=" * 80)

    DATA_DIR = Path("data/processed")

    # Load your real data
    print("\n📥 Loading your real Shopify data...")

    try:
        demand = pd.read_csv(DATA_DIR / "historical_demand.csv")
        print(f"   ✓ Loaded {len(demand)} real demand records")
    except:
        print("   ❌ No historical_demand.csv found. Run extract_shopify_data.py first.")
        return

    # Analyze patterns
    print("\n🔍 Analyzing your demand patterns...")

    sku_stats = demand.groupby(['sku', 'location'])['quantity'].agg(['mean', 'std', 'sum']).reset_index()
    sku_stats['std'] = sku_stats['std'].fillna(sku_stats['mean'] * 0.3)  # Default to 30% variance

    print(f"   - SKUs found: {demand['sku'].nunique()}")
    print(f"   - Locations found: {demand['location'].nunique()}")
    print(f"   - Average daily quantity per SKU: {sku_stats['mean'].mean():.1f}")

    # Generate historical data
    print("\n🎲 Generating 90 days of historical demand...")

    DAYS_TO_GENERATE = 90
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=DAYS_TO_GENERATE - 1)

    historical_records = []

    for _, row in sku_stats.iterrows():
        sku = row['sku']
        location = row['location']
        mean_qty = row['mean']
        std_qty = row['std']

        # Generate daily demand with realistic patterns
        for i in range(DAYS_TO_GENERATE):
            current_date = start_date + timedelta(days=i)

            # Add weekly seasonality (lower on weekends)
            day_of_week = current_date.weekday()
            weekend_factor = 0.7 if day_of_week >= 5 else 1.0

            # Add trend (slight growth over time)
            trend_factor = 1.0 + (i / DAYS_TO_GENERATE) * 0.1  # 10% growth over period

            # Add random variation
            random_factor = np.random.normal(1.0, 0.2)  # 20% random variation

            # Calculate quantity (never negative)
            quantity = max(0, int(mean_qty * weekend_factor * trend_factor * random_factor))

            # Some days have zero demand (realistic)
            if np.random.random() < 0.3:  # 30% chance of zero demand
                quantity = 0

            historical_records.append({
                'date': current_date,
                'sku': sku,
                'location': location,
                'quantity': quantity
            })

    # Create DataFrame
    historical_df = pd.DataFrame(historical_records)

    print(f"   ✓ Generated {len(historical_df)} records")
    print(f"   - Date range: {historical_df['date'].min()} to {historical_df['date'].max()}")
    print(f"   - Total demand: {historical_df['quantity'].sum():,} units")
    print(f"   - Average daily demand: {historical_df.groupby('date')['quantity'].sum().mean():.1f} units")

    # Save
    output_file = DATA_DIR / "historical_demand.csv"
    historical_df.to_csv(output_file, index=False)

    print(f"\n💾 Saved to: {output_file}")

    # Summary by SKU
    print("\n📊 Top 10 SKUs by total demand:")
    top_skus = historical_df.groupby('sku')['quantity'].sum().sort_values(ascending=False).head(10)
    for sku, qty in top_skus.items():
        print(f"   {sku}: {qty:,} units")

    # Summary by location
    print("\n📍 Demand by location:")
    by_location = historical_df.groupby('location')['quantity'].sum().sort_values(ascending=False)
    for location, qty in by_location.items():
        print(f"   {location}: {qty:,} units")

    print("\n" + "=" * 80)
    print("✅ HISTORICAL DATA GENERATION COMPLETE!")
    print("=" * 80)

    print("\n🚀 Next Steps:")
    print("   1. Train models: python train_ensemble.py")
    print("   2. This will now work with 90 days of realistic data!")
    print("   3. Models will learn from patterns based on your actual SKUs")

    print("\n📝 Note:")
    print("   - This data is synthetic but based on your real SKU patterns")
    print("   - Includes weekly seasonality, trend, and random variation")
    print("   - Replace with real data once you have 30+ days of actual orders")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
