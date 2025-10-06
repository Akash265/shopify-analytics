"""Default configurations for different product types."""
from typing import Dict
from domain.enums import ProductType
from domain.models import DemandParameters, LeadTimeParameters, CostStructure


class ProductTypeDefaults:
    """Default parameters for different product classifications."""

    DEFAULTS: Dict[ProductType, Dict] = {
        ProductType.TYPE_A: {
            "description": "High volume, stable demand",
            "demand": DemandParameters(
                mean=100.0,
                std_dev=10.0,  # Low CV (10%)
                distribution="normal"
            ),
            "lead_time": LeadTimeParameters(
                mean=7.0,
                std_dev=1.0,
                distribution="normal"
            ),
            "costs": CostStructure(
                holding_cost=0.1,  # Low holding cost per unit per day
                ordering_cost=50.0,
                stockout_cost=5.0,  # Moderate stockout penalty
                unit_cost=10.0
            ),
            "recommended_service_level": 0.95,
            "notes": "Suitable for continuous review (s,q) with EOQ"
        },
        ProductType.TYPE_B: {
            "description": "Medium volume, moderate variability",
            "demand": DemandParameters(
                mean=50.0,
                std_dev=15.0,  # Moderate CV (30%)
                distribution="normal"
            ),
            "lead_time": LeadTimeParameters(
                mean=10.0,
                std_dev=2.0,
                distribution="normal"
            ),
            "costs": CostStructure(
                holding_cost=0.15,
                ordering_cost=75.0,
                stockout_cost=8.0,
                unit_cost=20.0
            ),
            "recommended_service_level": 0.90,
            "notes": "Consider (s,S) or (t,S) policies with safety stock"
        },
        ProductType.TYPE_C: {
            "description": "Low volume, high variability",
            "demand": DemandParameters(
                mean=20.0,
                std_dev=10.0,  # High CV (50%)
                distribution="normal"
            ),
            "lead_time": LeadTimeParameters(
                mean=14.0,
                std_dev=3.0,
                distribution="normal"
            ),
            "costs": CostStructure(
                holding_cost=0.20,  # Higher holding cost
                ordering_cost=100.0,
                stockout_cost=10.0,
                unit_cost=50.0
            ),
            "recommended_service_level": 0.85,
            "notes": "Periodic review (t,S) may be more practical"
        },
        ProductType.TYPE_D: {
            "description": "Sporadic demand",
            "demand": DemandParameters(
                mean=5.0,
                std_dev=4.0,  # Very high CV (80%)
                distribution="normal"
            ),
            "lead_time": LeadTimeParameters(
                mean=21.0,
                std_dev=5.0,
                distribution="normal"
            ),
            "costs": CostStructure(
                holding_cost=0.25,
                ordering_cost=150.0,
                stockout_cost=15.0,
                unit_cost=100.0
            ),
            "recommended_service_level": 0.80,
            "notes": "Consider min-max systems or (s,S) with wide bands"
        },
        ProductType.TYPE_E: {
            "description": "New or seasonal products",
            "demand": DemandParameters(
                mean=30.0,
                std_dev=20.0,  # High uncertainty (67% CV)
                distribution="normal"
            ),
            "lead_time": LeadTimeParameters(
                mean=10.0,
                std_dev=3.0,
                distribution="normal"
            ),
            "costs": CostStructure(
                holding_cost=0.30,  # High holding cost (obsolescence risk)
                ordering_cost=100.0,
                stockout_cost=20.0,  # High stockout cost (lost sales)
                unit_cost=30.0
            ),
            "recommended_service_level": 0.90,
            "notes": "Frequent review recommended; update forecasts regularly"
        }
    }

    @classmethod
    def get_defaults(cls, product_type: ProductType) -> Dict:
        """Get default parameters for a product type."""
        return cls.DEFAULTS.get(product_type, {})

    @classmethod
    def get_demand_params(cls, product_type: ProductType) -> DemandParameters:
        """Get default demand parameters."""
        return cls.DEFAULTS[product_type]["demand"]

    @classmethod
    def get_lead_time_params(cls, product_type: ProductType) -> LeadTimeParameters:
        """Get default lead time parameters."""
        return cls.DEFAULTS[product_type]["lead_time"]

    @classmethod
    def get_cost_structure(cls, product_type: ProductType) -> CostStructure:
        """Get default cost structure."""
        return cls.DEFAULTS[product_type]["costs"]
