"""Test fetching individual location"""
from src.api.shopify_client import shopify_client

# Try to fetch the location we saw in the fulfillment data
location_id = 110241251616

print(f"Attempting to fetch location {location_id}...")
location = shopify_client.get_location(location_id)

if location:
    print(f"Success! Location details:")
    print(f"  ID: {location.get('id')}")
    print(f"  Name: {location.get('name')}")
    print(f"  Address1: {location.get('address1')}")
    print(f"  City: {location.get('city')}")
    print(f"  Province: {location.get('province')}")
    print(f"  Country: {location.get('country')}")
else:
    print("Failed to fetch location (likely permission issue)")
