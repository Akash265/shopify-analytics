"""
Generate synthetic historical demand data for demonstration purposes

Since the current Shopify data only has 1 day of fulfilled orders,
this script generates realistic historical demand data to demonstrate
the forecasting model capabilities.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_historical_demand(days=90, seed=42):
    """Generate realistic historical demand data"""
    np.random.seed(seed)

    print("="*70)
    print("Generating Historical Demand Data for Forecasting Demo")
    print("="*70)

    # Load actual SKUs and locations from your data
    line_items = pd.read_csv('data/raw/line_items.csv')
    orders = pd.read_csv('data/raw/orders.csv')

    # Get fulfilled SKUs and locations
    fulfilled_orders = orders[orders['fulfillment_status'] == 'fulfilled']
    merged = line_items.merge(
        fulfilled_orders[['order_id', 'fulfillment_location_name']],
        on='order_id',
        how='inner'
    )

    # Get unique SKU-location combinations
    sku_locations = merged[['sku', 'fulfillment_location_name']].drop_duplicates()
    sku_locations.columns = ['sku', 'location']

    print(f"\nFound {len(sku_locations)} SKU-location combinations")

    # Generate date range
    end_date = datetime.now().date()
    start_date = end_date - timedelta(days=days)
    date_range = pd.date_range(start=start_date, end=end_date, freq='D')

    print(f"Generating data from {start_date} to {end_date} ({days} days)")

    # Generate demand for each SKU-location-date combination
    historical_data = []

    for _, row in sku_locations.iterrows():
        sku = row['sku']
        location = row['location']

        # Set base demand level for this SKU (varies by SKU)
        base_demand = np.random.uniform(2, 15)

        # Generate time series with trend and seasonality
        for date in date_range:
            # Day of week effect (higher on weekdays)
            dow_factor = 1.2 if date.dayofweek < 5 else 0.7

            # Monthly trend (some growth over time)
            trend_factor = 1 + (date - pd.Timestamp(start_date)).days / (days * 100)

            # Weekly seasonality
            weekly_pattern = 1 + 0.2 * np.sin(2 * np.pi * date.dayofweek / 7)

            # Random noise
            noise = np.random.normal(1, 0.3)

            # Calculate demand
            demand = base_demand * dow_factor * trend_factor * weekly_pattern * noise
            demand = max(0, int(demand))  # Ensure non-negative integer

            # Randomly set some days to zero (no orders)
            if np.random.random() < 0.3:  # 30% chance of no demand
                demand = 0

            # Calculate order metrics
            num_orders = int(demand / np.random.uniform(1, 3)) if demand > 0 else 0
            avg_price = np.random.uniform(15, 150)  # Random price

            historical_data.append({
                'date': date.date(),
                'sku': sku,
                'location': location,
                'quantity': demand,
                'num_orders': num_orders,
                'avg_price': avg_price
            })

    # Create DataFrame
    historical_df = pd.DataFrame(historical_data)

    print(f"\nGenerated {len(historical_df)} historical demand records")
    print(f"Total units: {historical_df['quantity'].sum():,.0f}")
    print(f"Average daily demand: {historical_df.groupby('date')['quantity'].sum().mean():.2f}")

    # Save to file
    historical_df.to_csv('data/processed/historical_demand.csv', index=False)
    print(f"\nSaved to: data/processed/historical_demand.csv")

    # Print summary
    print("\n" + "="*70)
    print("Summary Statistics by Location:")
    print("="*70)
    summary = historical_df.groupby('location')['quantity'].agg(['sum', 'mean', 'std']).round(2)
    summary.columns = ['Total_Demand', 'Avg_Daily_Demand', 'Std_Demand']
    print(summary)

    print("\n" + "="*70)
    print("Top 10 SKUs by Total Demand:")
    print("="*70)
    top_skus = historical_df.groupby('sku')['quantity'].sum().sort_values(ascending=False).head(10)
    print(top_skus)

    return historical_df

if __name__ == "__main__":
    df = generate_historical_demand(days=90)
    print("\n" + "="*70)
    print("Historical data generation complete!")
    print("You can now run: python train_demand_forecast.py")
    print("="*70)
