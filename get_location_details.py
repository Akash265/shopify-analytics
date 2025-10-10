"""
Script to extract warehouse location details from fulfillment data
Since we can't access the locations API directly, we'll try to extract
location information from the fulfillment objects themselves
"""
import pandas as pd
from src.api.shopify_client import shopify_client
import json

# Read the orders to get unique location IDs
orders_df = pd.read_csv('data/raw/orders.csv')
location_ids = orders_df['fulfillment_location_id'].dropna().unique()

print("="*60)
print("Warehouse Location Details Extraction")
print("="*60)
print(f"\nFound {len(location_ids)} unique location IDs:")
for loc_id in location_ids:
    print(f"  - {int(loc_id)}")

print("\n" + "="*60)
print("Attempting to extract location details from fulfillments...")
print("="*60 + "\n")

# Fetch orders and examine fulfillment details
orders = shopify_client.get_orders(limit=250, status='any')

location_details = {}

for order in orders:
    fulfillments = order.get('fulfillments', [])

    for fulfillment in fulfillments:
        location_id = fulfillment.get('location_id')

        if location_id and location_id not in location_details:
            # Try to extract any location-related information
            location_info = {
                'location_id': location_id,
                'name': None,
                'city': None,
                'province': None,
                'country': None,
                'address': None,
            }

            # Check if there's an origin_address in the fulfillment
            origin = fulfillment.get('origin_address', {})
            if origin:
                location_info['address'] = origin.get('address1')
                location_info['city'] = origin.get('city')
                location_info['province'] = origin.get('province') or origin.get('province_code')
                location_info['country'] = origin.get('country') or origin.get('country_code')
                location_info['zip'] = origin.get('zip')
                location_info['name'] = origin.get('name')

            # Store the details
            location_details[location_id] = location_info

            # Print details as we find them
            print(f"Location ID: {location_id}")
            if origin:
                print(f"  Origin Address Info:")
                print(f"    Name: {location_info['name']}")
                print(f"    Address: {location_info['address']}")
                print(f"    City: {location_info['city']}")
                print(f"    Province: {location_info['province']}")
                print(f"    Country: {location_info['country']}")
                print(f"    Zip: {location_info.get('zip')}")
            else:
                print(f"  No origin address information available")
            print()

print("\n" + "="*60)
print("Summary of all locations found:")
print("="*60)

if location_details:
    for loc_id, details in location_details.items():
        print(f"\nLocation ID: {loc_id}")
        for key, value in details.items():
            if key != 'location_id' and value:
                print(f"  {key}: {value}")
else:
    print("\nNo location details could be extracted from fulfillment data.")
    print("This is likely because:")
    print("1. The Shopify store doesn't include origin address in fulfillments")
    print("2. The API token lacks read_locations scope")
    print("\nYou may need to manually check your Shopify admin panel:")
    print("Settings > Locations to get warehouse details")

# Create a summary DataFrame
if location_details:
    summary_df = pd.DataFrame.from_dict(location_details, orient='index')
    print("\n\nLocation Details DataFrame:")
    print(summary_df.to_string())

    # Save to CSV
    summary_df.to_csv('data/raw/location_details.csv')
    print("\nSaved location details to data/raw/location_details.csv")
