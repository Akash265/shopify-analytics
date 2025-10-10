"""
Attempt to fetch location details using Shopify GraphQL Admin API
GraphQL may provide access even when REST API is restricted
"""
import requests
from config.settings import settings

# GraphQL endpoint
graphql_url = f"https://{settings.SHOP_DOMAIN}/admin/api/{settings.API_VERSION}/graphql.json"

headers = {
    'X-Shopify-Access-Token': settings.ACCESS_TOKEN,
    'Content-Type': 'application/json'
}

# GraphQL query to get all locations with details
query = """
{
  locations(first: 10) {
    edges {
      node {
        id
        name
        address {
          address1
          address2
          city
          province
          provinceCode
          country
          countryCode
          zip
        }
        isActive
      }
    }
  }
}
"""

print("="*60)
print("Attempting to fetch locations via GraphQL API...")
print("="*60 + "\n")

try:
    response = requests.post(
        graphql_url,
        json={'query': query},
        headers=headers
    )

    print(f"Response Status: {response.status_code}\n")

    if response.status_code == 200:
        data = response.json()

        # Check for errors
        if 'errors' in data:
            print("GraphQL Errors:")
            for error in data['errors']:
                print(f"  - {error.get('message', error)}")
        else:
            print("Success! Location details retrieved:\n")
            locations = data.get('data', {}).get('locations', {}).get('edges', [])

            if locations:
                for edge in locations:
                    location = edge['node']
                    print(f"Location: {location['name']}")
                    print(f"  ID: {location['id']}")
                    print(f"  Active: {location['isActive']}")

                    address = location.get('address', {})
                    if address:
                        print(f"  Address:")
                        if address.get('address1'):
                            print(f"    {address['address1']}")
                        if address.get('address2'):
                            print(f"    {address['address2']}")
                        print(f"    {address.get('city', '')}, {address.get('provinceCode', '')} {address.get('zip', '')}")
                        print(f"    {address.get('country', '')}")
                    print()
            else:
                print("No locations found in response")

            # Print raw response for inspection
            print("\nRaw Response:")
            import json
            print(json.dumps(data, indent=2))

    else:
        print(f"Error {response.status_code}: {response.text}")

except Exception as e:
    print(f"Exception occurred: {str(e)}")

print("\n" + "="*60)
