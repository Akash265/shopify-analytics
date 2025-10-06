"""Enumerations for inventory policies and product types."""
from enum import Enum


class InventoryPolicyType(str, Enum):
    """Types of inventory management policies."""

    # Continuous Review Policies
    S_Q = "s,q"  # Fixed order quantity when reaching reorder point
    S_S = "s,S"  # Order up to target level when reaching reorder point

    # Periodic Review Policies
    T_Q = "t,q"  # Fixed quantity at fixed intervals
    T_S = "t,S"  # Order up to target level at fixed intervals


class ProductType(str, Enum):
    """Product classifications based on demand patterns and characteristics."""

    TYPE_A = "A"  # High volume, stable demand
    TYPE_B = "B"  # Medium volume, moderate variability
    TYPE_C = "C"  # Low volume, high variability
    TYPE_D = "D"  # Sporadic demand
    TYPE_E = "E"  # New or seasonal products


class CostComponent(str, Enum):
    """Types of costs in inventory management."""

    HOLDING = "holding"      # Cost of holding inventory per unit per period
    ORDERING = "ordering"    # Fixed cost per order placed
    STOCKOUT = "stockout"    # Cost per unit of unmet demand
