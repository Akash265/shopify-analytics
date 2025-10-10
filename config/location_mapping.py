"""
Manual location mapping configuration

Since the Shopify API token doesn't have read_locations scope,
you need to manually map location IDs to warehouse names here.

To find your location IDs and names:
1. Go to your Shopify admin panel
2. Navigate to Settings > Locations
3. Note down each location's name and find its ID
4. Or run the orders extraction and check the fulfillment_location_id column
5. Update the mapping below with the correct names
"""

# Location ID to Name mapping
LOCATION_MAP = {
    110241251616: "Main Warehouse",  # Update this with the actual warehouse name
    # Add more locations as needed:
    # 123456789: "West Coast Warehouse",
    # 987654321: "East Coast Warehouse",
}

def get_location_name(location_id: int) -> str:
    """Get location name from ID, with fallback"""
    if location_id is None:
        return None
    return LOCATION_MAP.get(location_id, f"Location-{location_id}")
