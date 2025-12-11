#!/usr/bin/env python3
"""
Extract Data from Shopify GraphQL API
Standalone script for data extraction
"""

import pandas as pd
from pathlib import Path
import sys
from datetime import datetime

# Import custom modules
from src.api.shopify_graphql_client import shopify_graphql_client


def main():
    """Main data extraction pipeline"""

    print("=" * 80)
    print("📡 Shopify Data Extraction via GraphQL API")
    print("=" * 80)

    # Configuration
    DATA_DIR = Path("data/processed")
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    DAYS_BACK = 365  # Increased to 1 year to get more historical data

    print(f"\n⚙️  Configuration:")
    print(f"   - Historical period: {DAYS_BACK} days")
    print(f"   - Output directory: {DATA_DIR}")

    # Step 1: Extract complete dataset
    print("\n🚀 Step 1: Extracting data from Shopify GraphQL API...")
    print("   This may take a few minutes depending on data volume...")

    try:
        dataset = shopify_graphql_client.extract_complete_dataset(
            days_back=DAYS_BACK,
            include_inventory=True,
            include_products=True,
            include_orders=True
        )
    except Exception as e:
        print(f"\n❌ Error during data extraction: {str(e)}")
        print("\nPlease check:")
        print("   1. Shopify credentials in config/settings.py")
        print("   2. API permissions (read_inventory, read_products, read_orders)")
        print("   3. Network connection")
        sys.exit(1)

    # Step 2: Transform to DataFrames
    print("\n🔄 Step 2: Transforming data to DataFrames...")

    try:
        processed = shopify_graphql_client.transform_to_dataframes(dataset)
    except Exception as e:
        print(f"\n❌ Error during data transformation: {str(e)}")
        sys.exit(1)

    # Step 3: Save to CSV files
    print("\n💾 Step 3: Saving data to CSV files...")

    saved_files = {}

    for name, df in processed.items():
        file_path = DATA_DIR / f"{name}.csv"
        df.to_csv(file_path, index=False)
        saved_files[name] = file_path
        print(f"   ✓ Saved {name}: {len(df)} records → {file_path}")

    # Step 4: Create historical demand aggregation
    print("\n📊 Step 4: Creating historical demand aggregation...")

    if 'line_items' in processed:
        line_items = processed['line_items']

        # Convert order_date to datetime
        line_items['order_date'] = pd.to_datetime(line_items['order_date'])

        # Aggregate daily demand by SKU and location
        daily_demand = line_items.groupby(
            [line_items['order_date'].dt.date, 'sku', 'fulfillment_location']
        )['quantity'].sum().reset_index()

        daily_demand.columns = ['date', 'sku', 'location', 'quantity']

        # Save historical demand
        demand_file = DATA_DIR / "historical_demand.csv"
        daily_demand.to_csv(demand_file, index=False)
        saved_files['historical_demand'] = demand_file

        print(f"   ✓ Created historical demand: {len(daily_demand)} records → {demand_file}")
        print(f"      - Date range: {daily_demand['date'].min()} to {daily_demand['date'].max()}")
        print(f"      - Unique SKUs: {daily_demand['sku'].nunique()}")
        print(f"      - Unique Locations: {daily_demand['location'].nunique()}")
    else:
        print("   ⚠️  No line items data available for historical demand")

    # Summary
    print("\n" + "=" * 80)
    print("✅ DATA EXTRACTION COMPLETE!")
    print("=" * 80)

    print("\n📊 Dataset Summary:")
    for name, file_path in saved_files.items():
        df = pd.read_csv(file_path)
        print(f"   - {name.capitalize()}: {len(df):,} records")

    print("\n📁 Saved Files:")
    for name, file_path in saved_files.items():
        print(f"   - {file_path}")

    print("\n🚀 Next Steps:")
    print("   1. Review extracted data in data/processed/")
    print("   2. Train models: python train_ensemble.py")
    print("   3. Or use API: python api_server.py")
    print("   4. Or use dashboard: streamlit run streamlit_app_mvp.py")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Extraction interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
