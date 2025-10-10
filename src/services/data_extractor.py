import pandas as pd
from datetime import datetime, timedelta
from typing import Optional
from src.api.shopify_client import shopify_client
from config.settings import settings
from config.location_mapping import get_location_name
import os

class DataExtractor:
    def __init__(self):
        self.client = shopify_client

    def extract_orders_to_dataframe(self,
                                      days_back: int = 90,
                                      status: str = 'any') -> pd.DataFrame:
        """Extract orders and convert to DataFrame"""

        # Calculate date range
        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        print(f"Extracting orders from {start_date.date()} to {end_date.date()}")

        # Get orders
        orders = self.client.get_orders(
            status=status,
            created_at_min=start_date.isoformat(),
            created_at_max=end_date.isoformat()
        )

        if not orders:
            print("No orders found")
            return pd.DataFrame()

        print(f"Found {len(orders)} orders")

        # Fetch locations and create a mapping
        print("Fetching warehouse locations...")
        locations = self.client.get_locations()
        if locations:
            location_map = {loc['id']: loc.get('name', 'Unknown') for loc in locations}
            print(f"Found {len(location_map)} locations: {location_map}")
        else:
            # If we can't fetch all locations, we'll use the manual mapping
            print("Unable to fetch locations from API (requires read_locations permission).")
            print("Using manual location mapping from config/location_mapping.py")
            location_map = None  # Use None to indicate we should use the manual mapping function

        # Flatten order data
        order_data = []
        for order in orders:
            base_order = {
                'order_id': order['id'],
                'order_number': order.get('order_number'),
                'order_name': order.get('name'),
                'created_at': order.get('created_at'),
                'updated_at': order.get('updated_at'),
                'processed_at': order.get('processed_at'),
                'cancelled_at': order.get('cancelled_at'),
                'financial_status': order.get('financial_status'),
                'fulfillment_status': order.get('fulfillment_status'),
                'total_price': float(order.get('total_price', 0)),
                'subtotal_price': float(order.get('subtotal_price', 0)),
                'total_tax': float(order.get('total_tax', 0)),
                'total_discounts': float(order.get('total_discounts', 0)),
                'total_line_items_price': float(order.get('total_line_items_price', 0)),
                'currency': order.get('currency'),
                'customer_id': order.get('customer', {}).get('id'),
                'customer_email': order.get('customer', {}).get('email'),
                'tags': order.get('tags', ''),
                'note': order.get('note'),
            }

            # Add shipping address info
            shipping = order.get('shipping_address', {})
            base_order.update({
                'shipping_city': shipping.get('city'),
                'shipping_province': shipping.get('province'),
                'shipping_country': shipping.get('country'),
                'shipping_zip': shipping.get('zip'),
            })

            # Extract fulfillment location information
            fulfillments = order.get('fulfillments', [])
            if fulfillments:
                # Get location from the first fulfillment
                first_fulfillment = fulfillments[0]
                location_id = first_fulfillment.get('location_id')

                # Get location name from API map or manual mapping
                if location_map is not None:
                    # Use API-provided location map
                    location_name = location_map.get(location_id) if location_id else None
                else:
                    # Use manual mapping function
                    location_name = get_location_name(location_id)

                base_order.update({
                    'fulfillment_location_id': location_id,
                    'fulfillment_location_name': location_name,
                })
            else:
                base_order.update({
                    'fulfillment_location_id': None,
                    'fulfillment_location_name': None,
                })

            order_data.append(base_order)

        df = pd.DataFrame(order_data)

        # Convert date columns
        date_columns = ['created_at', 'updated_at', 'processed_at', 'cancelled_at']
        for col in date_columns:
            df[col] = pd.to_datetime(df[col])

        return df

    def extract_line_items_to_dataframe(self, days_back: int = 90) -> pd.DataFrame:
        """Extract line items from orders"""

        end_date = datetime.now()
        start_date = end_date - timedelta(days=days_back)

        orders = self.client.get_orders(
            created_at_min=start_date.isoformat(),
            created_at_max=end_date.isoformat()
        )

        if not orders:
            return pd.DataFrame()

        line_items_data = []
        for order in orders:
            order_id = order['id']
            order_date = order['created_at']

            for item in order.get('line_items', []):
                line_items_data.append({
                    'order_id': order_id,
                    'order_date': order_date,
                    'line_item_id': item.get('id'),
                    'product_id': item.get('product_id'),
                    'variant_id': item.get('variant_id'),
                    'title': item.get('title'),
                    'sku': item.get('sku'),
                    'quantity': item.get('quantity', 0),
                    'price': float(item.get('price', 0)),
                    'total_discount': float(item.get('total_discount', 0)),
                    'fulfillment_status': item.get('fulfillment_status'),
                })

        df = pd.DataFrame(line_items_data)
        df['order_date'] = pd.to_datetime(df['order_date'])

        return df

    def extract_products_to_dataframe(self) -> pd.DataFrame:
        """Extract products"""
        products = self.client.get_products()

        if not products:
            return pd.DataFrame()

        product_data = []
        for product in products:
            for variant in product.get('variants', []):
                product_data.append({
                    'product_id': product['id'],
                    'variant_id': variant['id'],
                    'product_title': product.get('title'),
                    'variant_title': variant.get('title'),
                    'sku': variant.get('sku'),
                    'price': float(variant.get('price', 0)),
                    'inventory_quantity': variant.get('inventory_quantity', 0),
                    'weight': variant.get('weight'),
                    'weight_unit': variant.get('weight_unit'),
                    'created_at': product.get('created_at'),
                    'updated_at': product.get('updated_at'),
                })

        df = pd.DataFrame(product_data)
        df['created_at'] = pd.to_datetime(df['created_at'])
        df['updated_at'] = pd.to_datetime(df['updated_at'])

        return df

    def save_to_csv(self, df: pd.DataFrame, filename: str, directory: str = None):
        """Save DataFrame to CSV"""
        if directory is None:
            directory = settings.DATA_RAW_DIR

        os.makedirs(directory, exist_ok=True)
        filepath = os.path.join(directory, filename)
        df.to_csv(filepath, index=False)
        print(f"Saved data to {filepath}")
        return filepath

# Global extractor instance
data_extractor = DataExtractor()
