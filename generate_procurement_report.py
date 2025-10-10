"""
Generate procurement recommendations based on demand forecasts
"""

import pandas as pd
import os
from datetime import datetime

def main():
    print("="*80)
    print("PROCUREMENT RECOMMENDATIONS REPORT")
    print("="*80)
    print(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80)

    # Load forecasts
    forecasts = pd.read_csv('data/processed/demand_forecasts_30days.csv')
    forecasts['date'] = pd.to_datetime(forecasts['date'])

    # Calculate procurement needs by SKU and location
    procurement = forecasts.groupby(['sku', 'location']).agg({
        'predicted_quantity': ['sum', 'mean', 'max', 'std']
    }).round(2)

    procurement.columns = ['Total_30day_Demand', 'Avg_Daily_Demand', 'Peak_Daily_Demand', 'Std_Demand']
    procurement = procurement.reset_index()

    # Calculate recommended order quantities
    # Formula: Total forecast + Safety stock (1 std dev) + Lead time buffer (7 days avg demand)
    procurement['Safety_Stock'] = procurement['Std_Demand'] * 1.5  # 1.5 standard deviations
    procurement['Lead_Time_Buffer'] = procurement['Avg_Daily_Demand'] * 7  # 7 days buffer
    procurement['Recommended_Order_Qty'] = (
        procurement['Total_30day_Demand'] +
        procurement['Safety_Stock'] +
        procurement['Lead_Time_Buffer']
    ).round(0).astype(int)

    # Calculate reorder urgency score
    procurement['Urgency_Score'] = (
        procurement['Avg_Daily_Demand'] * 0.5 +
        procurement['Peak_Daily_Demand'] * 0.3 +
        (procurement['Std_Demand'] / procurement['Avg_Daily_Demand'].replace(0, 1)) * 0.2
    ).round(2)

    # Sort by total demand
    procurement = procurement.sort_values('Total_30day_Demand', ascending=False)

    # Add ranking
    procurement['Priority_Rank'] = range(1, len(procurement) + 1)

    # Categorize SKUs
    def categorize_demand(row):
        if row['Total_30day_Demand'] > 300:
            return 'High'
        elif row['Total_30day_Demand'] > 100:
            return 'Medium'
        else:
            return 'Low'

    procurement['Demand_Category'] = procurement.apply(categorize_demand, axis=1)

    # Save full report
    procurement.to_csv('data/processed/procurement_recommendations.csv', index=False)
    print(f"\n✓ Full report saved to: data/processed/procurement_recommendations.csv")

    # Display summary
    print("\n" + "="*80)
    print("SUMMARY STATISTICS")
    print("="*80)
    print(f"Total SKUs to procure: {len(procurement)}")
    print(f"Total locations: {procurement['location'].nunique()}")
    print(f"Total 30-day demand: {procurement['Total_30day_Demand'].sum():,.0f} units")
    print(f"Recommended total order qty: {procurement['Recommended_Order_Qty'].sum():,.0f} units")

    print("\nDemand Distribution:")
    print(procurement['Demand_Category'].value_counts())

    # High priority SKUs (top 20)
    print("\n" + "="*80)
    print("TOP 20 HIGH PRIORITY SKUs TO ORDER")
    print("="*80)
    high_priority = procurement.head(20)[
        ['Priority_Rank', 'sku', 'location', 'Total_30day_Demand',
         'Avg_Daily_Demand', 'Recommended_Order_Qty']
    ]
    print(high_priority.to_string(index=False))

    # Export high priority SKUs separately
    high_priority.to_csv('data/processed/high_priority_procurement.csv', index=False)
    print(f"\n✓ High priority list saved to: data/processed/high_priority_procurement.csv")

    # Create location-specific reports
    print("\n" + "="*80)
    print("PROCUREMENT BY LOCATION")
    print("="*80)

    for location in procurement['location'].unique():
        loc_data = procurement[procurement['location'] == location]

        print(f"\n{location}:")
        print(f"  SKUs: {len(loc_data)}")
        print(f"  Total 30-day demand: {loc_data['Total_30day_Demand'].sum():,.0f} units")
        print(f"  Recommended order qty: {loc_data['Recommended_Order_Qty'].sum():,.0f} units")
        print(f"  Top 5 SKUs:")

        top_5 = loc_data.head(5)[['sku', 'Total_30day_Demand', 'Recommended_Order_Qty']]
        for _, row in top_5.iterrows():
            print(f"    - {row['sku']}: {row['Total_30day_Demand']:.0f} units → Order {row['Recommended_Order_Qty']:.0f}")

        # Save location-specific report
        location_filename = location.replace(' ', '_').replace('-', '_')
        loc_data.to_csv(f'data/processed/procurement_{location_filename}.csv', index=False)

    # Weekly breakdown
    print("\n" + "="*80)
    print("WEEKLY DEMAND FORECAST")
    print("="*80)

    forecasts['week'] = forecasts['date'].dt.isocalendar().week
    weekly_demand = forecasts.groupby(['week', 'location'])['predicted_quantity'].sum().reset_index()
    weekly_pivot = weekly_demand.pivot(index='week', columns='location', values='predicted_quantity').fillna(0)

    print(weekly_pivot.round(0).to_string())

    # Critical SKUs (high demand + high variability)
    print("\n" + "="*80)
    print("CRITICAL SKUs (High Demand + High Variability)")
    print("="*80)

    critical = procurement[
        (procurement['Total_30day_Demand'] > procurement['Total_30day_Demand'].quantile(0.75)) &
        (procurement['Std_Demand'] > procurement['Std_Demand'].quantile(0.75))
    ]

    if len(critical) > 0:
        print(f"\nFound {len(critical)} critical SKUs requiring careful inventory management:")
        print(critical[['sku', 'location', 'Total_30day_Demand', 'Std_Demand', 'Recommended_Order_Qty']].to_string(index=False))
    else:
        print("\nNo critical SKUs identified")

    # Final summary
    print("\n" + "="*80)
    print("GENERATED REPORTS")
    print("="*80)
    print("✓ data/processed/procurement_recommendations.csv - Full procurement report")
    print("✓ data/processed/high_priority_procurement.csv - Top 20 high priority SKUs")
    for location in procurement['location'].unique():
        location_filename = location.replace(' ', '_').replace('-', '_')
        print(f"✓ data/processed/procurement_{location_filename}.csv - {location} specific report")

    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print("1. Review high_priority_procurement.csv for immediate ordering")
    print("2. Check location-specific reports for warehouse allocation")
    print("3. Monitor critical SKUs for potential stockouts")
    print("4. Re-run forecasts weekly to update procurement needs")
    print("="*80)

if __name__ == "__main__":
    main()
