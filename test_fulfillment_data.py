"""Script to inspect fulfillment data structure"""
from src.api.shopify_client import shopify_client
import json

# Get a few orders to inspect fulfillment structure
orders = shopify_client.get_orders(limit=10, status='any')

print("Inspecting fulfillment data structure...\n")

for order in orders:
    fulfillments = order.get('fulfillments', [])
    if fulfillments:
        print(f"Order: {order.get('name')}")
        print(f"Fulfillment Status: {order.get('fulfillment_status')}")
        print(f"Number of fulfillments: {len(fulfillments)}")
        print("\nFirst Fulfillment Data:")
        print(json.dumps(fulfillments[0], indent=2))
        print("\n" + "="*60 + "\n")
        break  # Just show one example
