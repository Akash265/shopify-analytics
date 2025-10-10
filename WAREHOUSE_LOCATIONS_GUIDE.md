# Warehouse Location Setup Guide

## Current Status

Your orders.csv contains 3 warehouse location IDs that need to be mapped to friendly names:

1. **110241251616** - Currently mapped to "Main Warehouse"
2. **110241612064** - Currently showing as "Location-110241612064"
3. **110241415456** - Currently showing as "Location-110241415456"

## How to Find Location Details

### Step 1: Access Shopify Admin
1. Go to your Shopify Admin panel: https://admin.shopify.com
2. Log in with your credentials

### Step 2: Navigate to Locations
1. Click on **Settings** (bottom left)
2. Click on **Locations**

### Step 3: Identify Your Warehouses
You should see a list of all your warehouse/fulfillment locations. For each location:
- Note the **Location Name** (e.g., "Mumbai Warehouse", "Delhi Distribution Center")
- Note the **Address** (city, state/province)
- The location ID won't be visible in the UI, but you can match them by context

### Step 4: Match Location IDs
Since Shopify UI doesn't show location IDs directly, you can:

**Option A: Use the order data to infer**
- Look at which orders were fulfilled from each location
- Check the shipping destinations in your orders
- Match patterns (e.g., if most Delhi orders come from one location, it's likely the Delhi warehouse)

**Option B: Check via browser developer tools**
1. Open the Locations page in Shopify Admin
2. Press F12 to open Developer Tools
3. Go to Network tab
4. Click on a location to edit it
5. Look at the API request URL - it will contain the location ID

### Step 5: Update the Configuration

Once you've identified your locations, edit the file:
**`config/location_mapping.py`**

```python
LOCATION_MAP = {
    110241251616: "Main Warehouse",  # Update with actual name and location
    110241612064: "Warehouse Name 2",  # Replace with actual name
    110241415456: "Warehouse Name 3",  # Replace with actual name
}
```

**Example with city/state info:**
```python
LOCATION_MAP = {
    110241251616: "Mumbai Warehouse",
    110241612064: "Delhi Distribution Center",
    110241415456: "Bangalore Fulfillment Hub",
}
```

### Step 6: Re-run Data Extraction

After updating the mapping, run:
```bash
python main.py
```

This will regenerate orders.csv with the correct warehouse names.

## Alternative: Request API Permissions

If you need programmatic access to location details, you can:

1. Go to Shopify Admin > Apps > Develop apps
2. Edit your app/API credentials
3. Add **`read_locations`** scope to the API access
4. Generate new access token
5. Update the token in your `.env` or settings file

**Note:** This requires app/API credential reconfiguration and may need store owner approval.

## Quick Reference

| Location ID     | Current Name | Orders Using This Location |
|----------------|--------------|----------------------------|
| 110241251616   | Main Warehouse | Most fulfilled orders |
| 110241612064   | Location-110241612064 | Some orders |
| 110241415456   | Location-110241415456 | Some orders |

You can check which location is used most frequently:
```bash
python -c "import pandas as pd; df = pd.read_csv('data/raw/orders.csv'); print(df['fulfillment_location_name'].value_counts())"
```
