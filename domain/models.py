"""Pydantic models for simulation configuration and results."""
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, field_validator
from datetime import datetime
from .enums import InventoryPolicyType, ProductType, CostComponent


class DemandParameters(BaseModel):
    """Parameters for demand distribution."""

    mean: float = Field(gt=0, description="Mean daily demand")
    std_dev: float = Field(ge=0, description="Standard deviation of demand")
    distribution: str = Field(default="normal", description="Distribution type")

    @field_validator("std_dev")
    @classmethod
    def validate_std_dev(cls, v: float, info) -> float:
        """Ensure coefficient of variation is reasonable."""
        mean = info.data.get("mean")
        if mean and v > mean:
            raise ValueError("Standard deviation should not exceed mean for realistic demand")
        return v


class LeadTimeParameters(BaseModel):
    """Parameters for lead time distribution."""

    mean: float = Field(gt=0, description="Mean lead time in days")
    std_dev: float = Field(ge=0, description="Standard deviation of lead time")
    distribution: str = Field(default="normal", description="Distribution type")

    @field_validator("std_dev")
    @classmethod
    def validate_std_dev(cls, v: float, info) -> float:
        """Ensure coefficient of variation is reasonable."""
        mean = info.data.get("mean")
        if mean and v > mean:
            raise ValueError("Standard deviation should not exceed mean for realistic lead time")
        return v


class CostStructure(BaseModel):
    """Cost parameters for inventory management."""

    holding_cost: float = Field(
        gt=0, description="Holding cost per unit per day"
    )
    ordering_cost: float = Field(
        gt=0, description="Fixed cost per order"
    )
    stockout_cost: float = Field(
        ge=0, description="Cost per unit of unmet demand"
    )
    unit_cost: Optional[float] = Field(
        default=None, ge=0, description="Unit cost of product"
    )


class PolicyParameters(BaseModel):
    """Parameters for inventory control policy."""

    policy_type: InventoryPolicyType
    reorder_point: Optional[float] = Field(
        default=None, ge=0, description="Reorder point (s) for continuous review"
    )
    order_quantity: Optional[float] = Field(
        default=None, gt=0, description="Fixed order quantity (q)"
    )
    order_up_to_level: Optional[float] = Field(
        default=None, gt=0, description="Order-up-to level (S)"
    )
    review_period: Optional[float] = Field(
        default=None, gt=0, description="Review period (t) in days for periodic review"
    )

    @field_validator("reorder_point")
    @classmethod
    def validate_reorder_point(cls, v: Optional[float], info) -> Optional[float]:
        """Validate reorder point for continuous review policies."""
        policy_type = info.data.get("policy_type")
        if policy_type in [InventoryPolicyType.S_Q, InventoryPolicyType.S_S]:
            if v is None:
                raise ValueError(f"Reorder point required for {policy_type} policy")
        return v

    @field_validator("review_period")
    @classmethod
    def validate_review_period(cls, v: Optional[float], info) -> Optional[float]:
        """Validate review period for periodic review policies."""
        policy_type = info.data.get("policy_type")
        if policy_type in [InventoryPolicyType.T_Q, InventoryPolicyType.T_S]:
            if v is None:
                raise ValueError(f"Review period required for {policy_type} policy")
        return v

    @field_validator("order_quantity")
    @classmethod
    def validate_order_quantity(cls, v: Optional[float], info) -> Optional[float]:
        """Validate order quantity for fixed quantity policies."""
        policy_type = info.data.get("policy_type")
        if policy_type in [InventoryPolicyType.S_Q, InventoryPolicyType.T_Q]:
            if v is None:
                raise ValueError(f"Order quantity required for {policy_type} policy")
        return v

    @field_validator("order_up_to_level")
    @classmethod
    def validate_order_up_to_level(cls, v: Optional[float], info) -> Optional[float]:
        """Validate order-up-to level for variable quantity policies."""
        policy_type = info.data.get("policy_type")
        if policy_type in [InventoryPolicyType.S_S, InventoryPolicyType.T_S]:
            if v is None:
                raise ValueError(f"Order-up-to level required for {policy_type} policy")
        return v


class SimulationConfig(BaseModel):
    """Complete configuration for a simulation run."""

    product_id: str = Field(description="Unique product identifier")
    product_type: ProductType
    demand: DemandParameters
    lead_time: LeadTimeParameters
    costs: CostStructure
    policy: PolicyParameters
    initial_inventory: float = Field(ge=0, description="Starting inventory level")
    simulation_duration: int = Field(
        gt=0, description="Simulation duration in days"
    )
    warmup_period: int = Field(
        default=0, ge=0, description="Warmup period in days (not included in statistics)"
    )
    random_seed: Optional[int] = Field(
        default=None, description="Random seed for reproducibility"
    )

    @field_validator("warmup_period")
    @classmethod
    def validate_warmup(cls, v: int, info) -> int:
        """Ensure warmup period is less than simulation duration."""
        duration = info.data.get("simulation_duration")
        if duration and v >= duration:
            raise ValueError("Warmup period must be less than simulation duration")
        return v


class InventoryEvent(BaseModel):
    """Record of an inventory event during simulation."""

    timestamp: float = Field(description="Simulation time")
    event_type: str = Field(description="Type of event")
    inventory_level: float = Field(description="Inventory level after event")
    inventory_position: float = Field(description="Inventory position after event")
    order_quantity: Optional[float] = Field(
        default=None, description="Quantity ordered (if applicable)"
    )
    demand: Optional[float] = Field(
        default=None, description="Demand that occurred (if applicable)"
    )
    stockout: Optional[float] = Field(
        default=None, description="Unmet demand (if applicable)"
    )


class SimulationMetrics(BaseModel):
    """Key performance indicators from simulation."""

    total_demand: float = Field(description="Total demand during simulation")
    total_orders_placed: int = Field(description="Number of orders placed")
    total_quantity_ordered: float = Field(description="Total units ordered")
    avg_inventory_level: float = Field(description="Average inventory on hand")
    avg_inventory_position: float = Field(description="Average inventory position")
    service_level: float = Field(
        ge=0, le=1, description="Proportion of demand met from stock"
    )
    stockout_events: int = Field(description="Number of stockout occurrences")
    total_stockout_quantity: float = Field(description="Total units of unmet demand")
    total_holding_cost: float = Field(description="Total holding costs")
    total_ordering_cost: float = Field(description="Total ordering costs")
    total_stockout_cost: float = Field(description="Total stockout costs")
    total_cost: float = Field(description="Sum of all costs")
    cost_per_day: float = Field(description="Average daily cost")
    max_inventory: float = Field(description="Maximum inventory level reached")
    min_inventory: float = Field(description="Minimum inventory level reached")


class SimulationResults(BaseModel):
    """Complete results from a simulation run."""

    config: SimulationConfig
    metrics: SimulationMetrics
    events: List[InventoryEvent] = Field(
        default_factory=list, description="Detailed event log"
    )
    run_timestamp: datetime = Field(
        default_factory=datetime.now, description="When simulation was run"
    )
    execution_time_seconds: Optional[float] = Field(
        default=None, description="Simulation execution time"
    )

    class Config:
        """Pydantic configuration."""
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }
