from src.api.shopify_client import shopify_client
from src.services.data_extractor import data_extractor

def main():
    print("=" * 60)
    print("Shopify Analytics - Data Extraction")
    print("=" * 60)

    # Test connection
    print("\n1. Testing Shopify connection...")
    shop_info = shopify_client.get_shop_info()
    if shop_info:
        print(f"   Connected to: {shop_info.get('name')}")
        print(f"   Shop ID: {shop_info.get('id')}")
        print(f"   Domain: {shop_info.get('domain')}")
    else:
        print("   Failed to connect to Shopify")
        return

    # Extract orders
    print("\n2. Extracting orders...")
    orders_df = data_extractor.extract_orders_to_dataframe(days_back=90)
    if not orders_df.empty:
        print(f"   Extracted {len(orders_df)} orders")
        data_extractor.save_to_csv(orders_df, 'orders.csv')

        print("\nOrder Summary:")
        print(f"   Total Revenue: ${orders_df['total_price'].sum():,.2f}")
        print(f"   Average Order Value: ${orders_df['total_price'].mean():,.2f}")
        print(f"   Date Range: {orders_df['created_at'].min().date()} to {orders_df['created_at'].max().date()}")
    else:
        print("   No orders found")

    # Extract line items
    print("\n3. Extracting line items...")
    line_items_df = data_extractor.extract_line_items_to_dataframe(days_back=90)
    if not line_items_df.empty:
        print(f"   Extracted {len(line_items_df)} line items")
        data_extractor.save_to_csv(line_items_df, 'line_items.csv')
    else:
        print("   No line items found")

    # Extract products
    print("\n4. Extracting products...")
    products_df = data_extractor.extract_products_to_dataframe()
    if not products_df.empty:
        print(f"   Extracted {len(products_df)} product variants")
        data_extractor.save_to_csv(products_df, 'products.csv')
    else:
        print("   No products found")

    print("\n" + "=" * 60)
    print("Data extraction complete!")
    print("=" * 60)

if __name__ == "__main__":
    main()
