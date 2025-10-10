"""
Try to infer location details from inventory levels and product data
This might give us clues about warehouse locations
"""
from src.api.shopify_client import shopify_client
import json

print("="*60)
print("Analyzing Inventory and Product Data for Location Clues")
print("="*60 + "\n")

# Get inventory levels
print("Fetching inventory levels...")
inventory_levels = shopify_client.get_inventory_levels()

if inventory_levels:
    print(f"Found {len(inventory_levels)} inventory level records\n")

    # Extract unique location IDs
    location_ids = set()
    for inv in inventory_levels[:5]:  # Show first 5 as examples
        print("Sample inventory level:")
        print(json.dumps(inv, indent=2))
        print()
        if 'location_id' in inv:
            location_ids.add(inv['location_id'])

    print(f"\nUnique location IDs from inventory: {location_ids}")
else:
    print("No inventory levels found or access denied")

print("\n" + "="*60)
print("Checking product variants for location hints...")
print("="*60 + "\n")

# Get products
products = shopify_client.get_products(limit=5)
if products:
    for product in products[:2]:  # Show first 2 products
        print(f"Product: {product.get('title')}")
        for variant in product.get('variants', [])[:1]:
            print(f"  Variant: {variant.get('title')}")
            print(f"  Inventory Quantity: {variant.get('inventory_quantity')}")
            print(f"  Inventory Management: {variant.get('inventory_management')}")

            # Check if there's inventory item data
            if 'inventory_item_id' in variant:
                print(f"  Inventory Item ID: {variant['inventory_item_id']}")
        print()

print("\n" + "="*60)
print("Summary")
print("="*60)
print("\nUnfortunately, without the 'read_locations' API scope, we cannot")
print("retrieve warehouse location details (name, address, city, etc.)")
print("\nYou have 3 options:")
print("\n1. MANUAL CHECK (Recommended):")
print("   - Go to your Shopify Admin: admin.shopify.com")
print("   - Navigate to: Settings > Locations")
print("   - Match the location IDs:")
print("     • 110241251616 (currently mapped to 'Main Warehouse')")
print("     • 110241612064")
print("     • 110241415456")
print("   - Note the name, city, and province for each location")
print("   - Update config/location_mapping.py with the correct names")
print("\n2. REQUEST API SCOPE:")
print("   - Request 'read_locations' scope for your API access token")
print("   - This requires regenerating your API credentials")
print("\n3. USE LOCATION IDs:")
print("   - Continue using Location-XXXXXX as identifiers")
print("   - The functionality will work, just without friendly names")
