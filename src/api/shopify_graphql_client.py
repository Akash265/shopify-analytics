"""
Shopify GraphQL Client for Advanced Data Extraction
Implements comprehensive data ingestion for demand and inventory forecasting
"""

import requests
import json
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from config.settings import settings


class ShopifyGraphQLClient:
    """
    Advanced Shopify GraphQL client for demand forecasting data extraction
    Supports:
    - Inventory levels and items
    - Product variants with detailed attributes
    - Order and line item data with fulfillment info
    - Customer purchase patterns
    - Multi-location inventory tracking
    """

    def __init__(self):
        self.shop_domain = settings.SHOP_DOMAIN
        self.access_token = settings.ACCESS_TOKEN
        self.api_version = settings.API_VERSION
        self.graphql_url = f"https://{self.shop_domain}/admin/api/{self.api_version}/graphql.json"
        self.headers = {
            'X-Shopify-Access-Token': self.access_token,
            'Content-Type': 'application/json'
        }
        self.rate_limit_delay = 0.5  # seconds between requests

    def _execute_query(self, query: str, variables: Optional[Dict] = None) -> Optional[Dict]:
        """
        Execute a GraphQL query with rate limiting and error handling

        Args:
            query: GraphQL query string
            variables: Optional query variables

        Returns:
            Query response data or None on error
        """
        payload = {
            'query': query
        }

        if variables:
            payload['variables'] = variables

        try:
            response = requests.post(
                self.graphql_url,
                headers=self.headers,
                data=json.dumps(payload)
            )

            # Rate limiting
            time.sleep(self.rate_limit_delay)

            if response.status_code == 200:
                result = response.json()

                # Check for GraphQL errors
                if 'errors' in result:
                    print(f"GraphQL Errors: {result['errors']}")
                    return None

                return result.get('data')

            elif response.status_code == 429:
                # Rate limit exceeded
                retry_after = int(response.headers.get('Retry-After', 2))
                print(f"Rate limit exceeded. Waiting {retry_after} seconds...")
                time.sleep(retry_after)
                return self._execute_query(query, variables)
            else:
                print(f"Error {response.status_code}: {response.text}")
                return None

        except Exception as e:
            print(f"Exception occurred: {str(e)}")
            return None

    def get_inventory_levels(self, location_ids: Optional[List[str]] = None, cursor: Optional[str] = None) -> Dict:
        """
        Fetch inventory levels with pagination support

        Args:
            location_ids: Optional list of location IDs to filter inventory levels
            cursor: Pagination cursor

        Returns:
            - Available quantity
            - Committed quantity
            - Incoming quantity
            - Location information
        """
        # Build query based on whether location filtering is needed
        if location_ids:
            # When filtering by location, we need to query specific locations
            query = """
            query GetInventoryLevels($cursor: String, $locationIds: [ID!]!) {
                inventoryItems(first: 100, after: $cursor) {
                    pageInfo {
                        hasNextPage
                        endCursor
                    }
                    edges {
                        node {
                            id
                            sku
                            tracked
                            inventoryLevels(first: 10, locationIds: $locationIds) {
                                edges {
                                    node {
                                        id
                                        location {
                                            id
                                            name
                                        }
                                        quantities(names: ["available", "committed", "incoming", "on_hand"]) {
                                            name
                                            quantity
                                        }
                                    }
                                }
                            }
                            variant {
                                id
                                title
                                price
                                sku
                                product {
                                    id
                                    title
                                    productType
                                    vendor
                                }
                            }
                        }
                    }
                }
            }
            """
            variables = {'cursor': cursor, 'locationIds': location_ids} if cursor else {'locationIds': location_ids}
        else:
            # Original query without location filtering
            query = """
            query GetInventoryLevels($cursor: String) {
                inventoryItems(first: 100, after: $cursor) {
                    pageInfo {
                        hasNextPage
                        endCursor
                    }
                    edges {
                        node {
                            id
                            sku
                            tracked
                            inventoryLevels(first: 10) {
                                edges {
                                    node {
                                        id
                                        location {
                                            id
                                            name
                                        }
                                        quantities(names: ["available", "committed", "incoming", "on_hand"]) {
                                            name
                                            quantity
                                        }
                                    }
                                }
                            }
                            variant {
                                id
                                title
                                price
                                sku
                                product {
                                    id
                                    title
                                    productType
                                    vendor
                                }
                            }
                        }
                    }
                }
            }
            """
            variables = {'cursor': cursor} if cursor else {}

        return self._execute_query(query, variables)

    def get_orders_with_fulfillment(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        cursor: Optional[str] = None
    ) -> Dict:
        """
        Fetch orders with detailed fulfillment and line item information

        Args:
            start_date: ISO format date string (e.g., "2024-01-01T00:00:00Z")
            end_date: ISO format date string
            cursor: Pagination cursor

        Returns:
            Orders with line items, fulfillment status, and location data
        """
        # Build query filter using proper format
        query_filter = ""
        if start_date:
            query_filter = f'created_at:>="{start_date}"'
            if end_date:
                query_filter += f' created_at:<="{end_date}"'

        query = """
        query GetOrders($cursor: String, $query: String) {
            orders(first: 50, after: $cursor, query: $query) {
                pageInfo {
                    hasNextPage
                    endCursor
                }
                edges {
                    node {
                        id
                        name
                        createdAt
                        processedAt
                        cancelledAt
                        totalPriceSet {
                            shopMoney {
                                amount
                                currencyCode
                            }
                        }
                        subtotalPriceSet {
                            shopMoney {
                                amount
                                currencyCode
                            }
                        }
                        displayFinancialStatus
                        displayFulfillmentStatus
                        lineItems(first: 50) {
                            edges {
                                node {
                                    id
                                    name
                                    quantity
                                    variant {
                                        id
                                        sku
                                        title
                                        price
                                        inventoryItem {
                                            id
                                        }
                                    }
                                    originalUnitPriceSet {
                                        shopMoney {
                                            amount
                                            currencyCode
                                        }
                                    }
                                    discountedUnitPriceSet {
                                        shopMoney {
                                            amount
                                            currencyCode
                                        }
                                    }
                                }
                            }
                        }
                        fulfillmentOrders(first: 10) {
                            edges {
                                node {
                                    id
                                    status
                                    assignedLocation {
                                        location {
                                            id
                                            name
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        """

        # Build variables with query filter if provided
        variables = {'cursor': cursor, 'query': query_filter} if cursor else {'query': query_filter}
        if not query_filter:
            # If no filter, don't pass the query parameter
            variables = {'cursor': cursor} if cursor else {}

        return self._execute_query(query, variables)

    def get_products_with_variants(self, cursor: Optional[str] = None) -> Dict:
        """
        Fetch products with variant details for forecasting

        Returns:
            - Product metadata
            - Variant pricing, inventory, SKUs
            - Product type and categorization
        """
        # Fetch 50 products per page for better performance
        # Most products have fewer than 100 variants, so this is efficient
        query = """
        query GetProducts($cursor: String) {
            products(first: 50, after: $cursor) {
                pageInfo {
                    hasNextPage
                    endCursor
                }
                edges {
                    node {
                        id
                        title
                        productType
                        vendor
                        status
                        variants(first: 100) {
                            edges {
                                node {
                                    id
                                    sku
                                    price
                                    inventoryQuantity
                                }
                            }
                        }
                    }
                }
            }
        }
        """

        variables = {'cursor': cursor} if cursor else {}
        return self._execute_query(query, variables)

    def get_locations(self) -> Dict:
        """Fetch all fulfillment locations"""
        query = """
        query GetLocations {
            locations(first: 50) {
                edges {
                    node {
                        id
                        name
                        address {
                            address1
                            address2
                            city
                            province
                            country
                            zip
                        }
                        isActive
                        fulfillsOnlineOrders
                    }
                }
            }
        }
        """

        return self._execute_query(query)

    def extract_complete_dataset(
        self,
        days_back: int = 90,
        include_inventory: bool = True,
        include_products: bool = True,
        include_orders: bool = True
    ) -> Dict[str, List[Dict]]:
        """
        Extract complete dataset for demand forecasting

        Args:
            days_back: Number of days of historical order data to fetch
            include_inventory: Include current inventory levels
            include_products: Include product and variant data
            include_orders: Include order history

        Returns:
            Dictionary with 'inventory', 'products', 'orders', 'locations' data
        """
        print("🚀 Starting comprehensive Shopify data extraction...")

        dataset = {
            'inventory': [],
            'products': [],
            'orders': [],
            'locations': []
        }

        # 1. Extract locations
        print("\n📍 Fetching locations...")
        locations_data = self.get_locations()
        if locations_data and 'locations' in locations_data:
            for edge in locations_data['locations']['edges']:
                dataset['locations'].append(edge['node'])
        print(f"   ✓ Found {len(dataset['locations'])} locations")

        # 2. Extract inventory levels
        if include_inventory:
            print("\n📦 Fetching inventory levels...")
            cursor = None
            inventory_count = 0

            while True:
                inv_data = self.get_inventory_levels(cursor=cursor)
                if not inv_data or 'inventoryItems' not in inv_data:
                    break

                for edge in inv_data['inventoryItems']['edges']:
                    dataset['inventory'].append(edge['node'])
                    inventory_count += 1

                page_info = inv_data['inventoryItems']['pageInfo']
                if not page_info['hasNextPage']:
                    break

                cursor = page_info['endCursor']
                print(f"   Fetched {inventory_count} inventory items...")

            print(f"   ✓ Total: {len(dataset['inventory'])} inventory items")

        # 3. Extract products with variants
        if include_products:
            print("\n🏷️  Fetching products and variants...")
            cursor = None
            product_count = 0

            while True:
                prod_data = self.get_products_with_variants(cursor=cursor)
                if not prod_data or 'products' not in prod_data:
                    break

                for edge in prod_data['products']['edges']:
                    dataset['products'].append(edge['node'])
                    product_count += 1

                page_info = prod_data['products']['pageInfo']
                if not page_info['hasNextPage']:
                    break

                cursor = page_info['endCursor']
                print(f"   Fetched {product_count} products...")

            print(f"   ✓ Total: {len(dataset['products'])} products")

        # 4. Extract orders
        if include_orders:
            print(f"\n🛒 Fetching orders (last {days_back} days)...")

            # Calculate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days_back)

            start_iso = start_date.strftime('%Y-%m-%dT00:00:00Z')
            end_iso = end_date.strftime('%Y-%m-%dT23:59:59Z')

            cursor = None
            order_count = 0

            while True:
                orders_data = self.get_orders_with_fulfillment(
                    start_date=start_iso,
                    end_date=end_iso,
                    cursor=cursor
                )

                if not orders_data or 'orders' not in orders_data:
                    break

                for edge in orders_data['orders']['edges']:
                    dataset['orders'].append(edge['node'])
                    order_count += 1

                page_info = orders_data['orders']['pageInfo']
                if not page_info['hasNextPage']:
                    break

                cursor = page_info['endCursor']
                print(f"   Fetched {order_count} orders...")

            print(f"   ✓ Total: {len(dataset['orders'])} orders")

        print("\n✅ Data extraction complete!")
        print(f"\nDataset Summary:")
        print(f"  - Locations: {len(dataset['locations'])}")
        print(f"  - Inventory Items: {len(dataset['inventory'])}")
        print(f"  - Products: {len(dataset['products'])}")
        print(f"  - Orders: {len(dataset['orders'])}")

        return dataset

    def transform_to_dataframes(self, dataset: Dict[str, List[Dict]]) -> Dict[str, Any]:
        """
        Transform GraphQL response into pandas-friendly format

        Args:
            dataset: Raw dataset from extract_complete_dataset

        Returns:
            Dictionary of processed data ready for DataFrame conversion
        """
        import pandas as pd

        print("\n🔄 Transforming data to DataFrames...")

        processed = {}

        # Transform locations
        if dataset.get('locations'):
            locations = []
            for loc in dataset['locations']:
                locations.append({
                    'location_id': loc['id'],
                    'location_name': loc['name'],
                    'is_active': loc['isActive'],
                    'fulfills_online': loc.get('fulfillsOnlineOrders', False)
                })
            processed['locations'] = pd.DataFrame(locations)
            print(f"   ✓ Locations: {len(locations)} records")

        # Transform inventory
        if dataset.get('inventory'):
            inventory_records = []
            for item in dataset['inventory']:
                sku = item.get('sku', 'N/A')

                # Extract inventory levels per location
                if item.get('inventoryLevels'):
                    for level_edge in item['inventoryLevels']['edges']:
                        level = level_edge['node']
                        location_name = level['location']['name']

                        # Parse quantities
                        quantities = {}
                        for qty in level.get('quantities', []):
                            quantities[qty['name']] = qty['quantity']

                        # Variant info
                        variant_info = {}
                        if item.get('variant'):
                            variant = item['variant']
                            variant_info = {
                                'variant_id': variant.get('id'),
                                'variant_title': variant.get('title'),
                                'price': variant.get('price'),
                                'product_title': variant.get('product', {}).get('title'),
                                'product_type': variant.get('product', {}).get('productType'),
                                'vendor': variant.get('product', {}).get('vendor')
                            }

                        inventory_records.append({
                            'inventory_item_id': item['id'],
                            'sku': sku,
                            'location_id': level['location']['id'],
                            'location_name': location_name,
                            'tracked': item.get('tracked', False),
                            'available': quantities.get('available', 0),
                            'committed': quantities.get('committed', 0),
                            'incoming': quantities.get('incoming', 0),
                            'on_hand': quantities.get('on_hand', 0),
                            **variant_info
                        })

            processed['inventory'] = pd.DataFrame(inventory_records)
            print(f"   ✓ Inventory: {len(inventory_records)} records")

        # Transform orders and line items
        if dataset.get('orders'):
            order_records = []
            line_item_records = []

            for order in dataset['orders']:
                order_id = order['id']
                order_name = order['name']
                created_at = order['createdAt']

                # Order-level data
                order_records.append({
                    'order_id': order_id,
                    'order_name': order_name,
                    'created_at': created_at,
                    'processed_at': order.get('processedAt'),
                    'cancelled_at': order.get('cancelledAt'),
                    'total_price': order.get('totalPriceSet', {}).get('shopMoney', {}).get('amount'),
                    'currency': order.get('totalPriceSet', {}).get('shopMoney', {}).get('currencyCode'),
                    'financial_status': order.get('displayFinancialStatus'),
                    'fulfillment_status': order.get('displayFulfillmentStatus')
                })

                # Extract all fulfillment locations for this order
                # Note: Without querying fulfillmentOrder lineItems, we can't map specific line items
                # to specific locations, so we collect all locations for the order
                fulfillment_locations = []
                if order.get('fulfillmentOrders'):
                    for fo_edge in order['fulfillmentOrders']['edges']:
                        fo = fo_edge['node']
                        if fo.get('assignedLocation'):
                            location_name = fo['assignedLocation']['location']['name']
                            if location_name not in fulfillment_locations:
                                fulfillment_locations.append(location_name)

                # Join multiple locations with pipe separator, or use single location
                fulfillment_location = ' | '.join(fulfillment_locations) if fulfillment_locations else None

                # Line items
                if order.get('lineItems'):
                    for li_edge in order['lineItems']['edges']:
                        li = li_edge['node']
                        variant = li.get('variant', {})

                        line_item_records.append({
                            'order_id': order_id,
                            'order_name': order_name,
                            'order_date': created_at,
                            'line_item_id': li['id'],
                            'sku': variant.get('sku', 'N/A'),
                            'product_name': li.get('name'),
                            'quantity': li.get('quantity', 0),
                            'unit_price': li.get('originalUnitPriceSet', {}).get('shopMoney', {}).get('amount'),
                            'discounted_price': li.get('discountedUnitPriceSet', {}).get('shopMoney', {}).get('amount'),
                            'fulfillment_location': fulfillment_location,
                            'fulfillment_status': order.get('displayFulfillmentStatus')
                        })

            processed['orders'] = pd.DataFrame(order_records)
            processed['line_items'] = pd.DataFrame(line_item_records)
            print(f"   ✓ Orders: {len(order_records)} records")
            print(f"   ✓ Line Items: {len(line_item_records)} records")

        print("✅ Transformation complete!\n")
        return processed


# Global client instance
shopify_graphql_client = ShopifyGraphQLClient()
