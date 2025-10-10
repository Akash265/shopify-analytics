import requests
import json
from typing import Dict, List, Optional
from datetime import datetime
import time
from config.settings import settings

class ShopifyClient:
    def __init__(self):
        self.shop_domain = settings.SHOP_DOMAIN
        self.access_token = settings.ACCESS_TOKEN
        self.api_version = settings.API_VERSION
        self.base_url = settings.API_BASE_URL
        self.headers = {
            'X-Shopify-Access-Token': self.access_token,
            'Content-Type': 'application/json'
        }
        self.rate_limit_delay = 0.5  # seconds between requests

    def _make_request(self, endpoint: str, method: str = 'GET',
                      params: Optional[Dict] = None,
                      data: Optional[Dict] = None) -> Optional[Dict]:
        """Make API request with rate limiting and error handling"""
        url = f"{self.base_url}/{endpoint}"

        try:
            if method == 'GET':
                response = requests.get(url, headers=self.headers, params=params)
            elif method == 'POST':
                response = requests.post(url, headers=self.headers,
                                         data=json.dumps(data))
            elif method == 'PUT':
                response = requests.put(url, headers=self.headers,
                                        data=json.dumps(data))
            elif method == 'DELETE':
                response = requests.delete(url, headers=self.headers)

            # Rate limiting
            time.sleep(self.rate_limit_delay)

            if response.status_code in [200, 201]:
                return response.json()
            elif response.status_code == 429:
                # Rate limit exceeded
                retry_after = int(response.headers.get('Retry-After', 2))
                print(f"Rate limit exceeded. Waiting {retry_after} seconds...")
                time.sleep(retry_after)
                return self._make_request(endpoint, method, params, data)
            else:
                print(f"Error {response.status_code}: {response.text}")
                return None

        except Exception as e:
            print(f"Exception occurred: {str(e)}")
            return None

    def get_orders(self, limit: int = 250, status: str = 'any',
                   created_at_min: Optional[str] = None,
                   created_at_max: Optional[str] = None) -> List[Dict]:
        """Get orders with pagination support"""
        params = {
            'limit': min(limit, 250),
            'status': status
        }

        if created_at_min:
            params['created_at_min'] = created_at_min
        if created_at_max:
            params['created_at_max'] = created_at_max

        all_orders = []

        while True:
            result = self._make_request('orders.json', params=params)

            if not result or 'orders' not in result:
                break

            orders = result['orders']
            all_orders.extend(orders)

            if len(orders) < params['limit']:
                break

            # Get next page using the last order's ID
            params['since_id'] = orders[-1]['id']

        return all_orders

    def get_products(self, limit: int = 250) -> List[Dict]:
        """Get all products"""
        params = {'limit': min(limit, 250)}
        result = self._make_request('products.json', params=params)
        return result.get('products', []) if result else []

    def get_customers(self, limit: int = 250) -> List[Dict]:
        """Get all customers"""
        params = {'limit': min(limit, 250)}
        result = self._make_request('customers.json', params=params)
        return result.get('customers', []) if result else []

    def get_inventory_levels(self, location_id: Optional[int] = None) -> List[Dict]:
        """Get inventory levels"""
        endpoint = 'inventory_levels.json'
        params = {}
        if location_id:
            params['location_ids'] = location_id

        result = self._make_request(endpoint, params=params)
        return result.get('inventory_levels', []) if result else []

    def get_locations(self) -> List[Dict]:
        """Get store locations"""
        result = self._make_request('locations.json')
        return result.get('locations', []) if result else []

    def get_location(self, location_id: int) -> Optional[Dict]:
        """Get a specific location by ID"""
        result = self._make_request(f'locations/{location_id}.json')
        return result.get('location') if result else None

    def create_order(self, order_data: Dict) -> Optional[Dict]:
        """Create a new order"""
        result = self._make_request('orders.json', method='POST',
                                     data={'order': order_data})
        return result.get('order') if result else None

    def get_shop_info(self) -> Optional[Dict]:
        """Get shop information"""
        result = self._make_request('shop.json')
        return result.get('shop') if result else None

# Global client instance
shopify_client = ShopifyClient()
