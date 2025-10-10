import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Settings:
    # Shopify Configuration
    SHOP_DOMAIN = os.getenv('SHOP_DOMAIN')
    ACCESS_TOKEN = os.getenv('ACCESS_TOKEN')
    API_VERSION = os.getenv('API_VERSION', '2024-10')

    # API Base URL
    @property
    def API_BASE_URL(self):
        return f"https://{self.SHOP_DOMAIN}/admin/api/{self.API_VERSION}"

    # Application Settings
    ENVIRONMENT = os.getenv('ENVIRONMENT', 'development')
    LOG_LEVEL = os.getenv('LOG_LEVEL', 'INFO')

    # Data Directories
    DATA_RAW_DIR = 'data/raw'
    DATA_PROCESSED_DIR = 'data/processed'
    DATA_REPORTS_DIR = 'data/reports'

    def __init__(self):
        # Validate required settings
        if not self.SHOP_DOMAIN:
            raise ValueError("SHOP_DOMAIN not set in environment variables")
        if not self.ACCESS_TOKEN:
            raise ValueError("ACCESS_TOKEN not set in environment variables")

# Create global settings instance
settings = Settings()
