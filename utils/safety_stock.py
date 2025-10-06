"""Utilities for calculating safety stock and policy parameters."""
import math
from typing import Dict, Any
from scipy import stats

from domain.models import (
    DemandParameters,
    LeadTimeParameters,
    PolicyParameters,
    CostStructure
)
from domain.enums import InventoryPolicyType


class SafetyStockCalculator:
    """Calculate safety stock and reorder points."""

    @staticmethod
    def calculate_safety_stock(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        service_level: float = 0.95
    ) -> Dict[str, float]:
        """
        Calculate safety stock using the standard formula.

        For normally distributed demand and lead time:
        SS = z * sqrt(LT * σ_D² + D² * σ_LT²)

        where:
        - z is the z-score for the desired service level
        - LT is mean lead time
        - σ_D is demand standard deviation
        - D is mean demand
        - σ_LT is lead time standard deviation

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            service_level: Desired service level (0-1)

        Returns:
            Dictionary with safety stock calculations
        """
        # Get z-score for service level
        z_score = stats.norm.ppf(service_level)

        # Calculate variance components
        demand_variance = demand.std_dev ** 2
        lead_time_variance = lead_time.std_dev ** 2

        # Safety stock formula
        variance_term = (
            lead_time.mean * demand_variance +
            (demand.mean ** 2) * lead_time_variance
        )
        safety_stock = z_score * math.sqrt(variance_term)

        # Expected demand during lead time
        expected_demand_lt = demand.mean * lead_time.mean

        # Reorder point
        reorder_point = expected_demand_lt + safety_stock

        return {
            'safety_stock': safety_stock,
            'expected_demand_lt': expected_demand_lt,
            'reorder_point': reorder_point,
            'z_score': z_score,
            'service_level': service_level
        }

    @staticmethod
    def calculate_safety_stock_periodic(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        review_period: float,
        service_level: float = 0.95
    ) -> Dict[str, float]:
        """
        Calculate safety stock for periodic review systems.

        For periodic review, we need to cover demand during lead time + review period.

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            review_period: Review period in days
            service_level: Desired service level (0-1)

        Returns:
            Dictionary with safety stock calculations
        """
        # Get z-score for service level
        z_score = stats.norm.ppf(service_level)

        # Protection period = lead time + review period
        protection_period = lead_time.mean + review_period

        # Calculate variance for protection period
        demand_variance = demand.std_dev ** 2
        lead_time_variance = lead_time.std_dev ** 2

        # For periodic review, use protection period instead of just lead time
        variance_term = (
            protection_period * demand_variance +
            (demand.mean ** 2) * lead_time_variance
        )
        safety_stock = z_score * math.sqrt(variance_term)

        # Expected demand during protection period
        expected_demand = demand.mean * protection_period

        # Order-up-to level
        order_up_to_level = expected_demand + safety_stock

        return {
            'safety_stock': safety_stock,
            'expected_demand': expected_demand,
            'order_up_to_level': order_up_to_level,
            'protection_period': protection_period,
            'z_score': z_score,
            'service_level': service_level
        }


class EOQCalculator:
    """Calculate Economic Order Quantity and related metrics."""

    @staticmethod
    def calculate_eoq(
        demand: DemandParameters,
        costs: CostStructure
    ) -> Dict[str, float]:
        """
        Calculate Economic Order Quantity.

        EOQ = sqrt((2 * D * K) / h)

        where:
        - D is annual demand
        - K is ordering cost
        - h is holding cost per unit per year

        Args:
            demand: Demand parameters (assumed to be daily)
            costs: Cost structure

        Returns:
            Dictionary with EOQ calculations
        """
        # Convert daily demand to annual
        annual_demand = demand.mean * 365

        # Convert daily holding cost to annual
        annual_holding_cost = costs.holding_cost * 365

        # Calculate EOQ
        eoq = math.sqrt(
            (2 * annual_demand * costs.ordering_cost) /
            annual_holding_cost
        )

        # Calculate optimal number of orders per year
        orders_per_year = annual_demand / eoq

        # Calculate total annual cost at EOQ
        annual_ordering_cost = orders_per_year * costs.ordering_cost
        annual_holding_cost_total = (eoq / 2) * annual_holding_cost
        total_annual_cost = annual_ordering_cost + annual_holding_cost_total

        # Time between orders (in days)
        time_between_orders = eoq / demand.mean

        return {
            'eoq': eoq,
            'orders_per_year': orders_per_year,
            'time_between_orders': time_between_orders,
            'annual_ordering_cost': annual_ordering_cost,
            'annual_holding_cost': annual_holding_cost_total,
            'total_annual_cost': total_annual_cost
        }


class PolicyParameterOptimizer:
    """Optimize policy parameters based on costs and service level."""

    @staticmethod
    def optimize_sq_policy(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        costs: CostStructure,
        service_level: float = 0.95
    ) -> PolicyParameters:
        """
        Optimize parameters for (s,q) policy.

        Uses EOQ for order quantity and safety stock for reorder point.

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            costs: Cost structure
            service_level: Target service level

        Returns:
            Optimized policy parameters
        """
        # Calculate EOQ
        eoq_results = EOQCalculator.calculate_eoq(demand, costs)
        order_quantity = eoq_results['eoq']

        # Calculate reorder point with safety stock
        ss_results = SafetyStockCalculator.calculate_safety_stock(
            demand, lead_time, service_level
        )
        reorder_point = ss_results['reorder_point']

        return PolicyParameters(
            policy_type=InventoryPolicyType.S_Q,
            reorder_point=reorder_point,
            order_quantity=order_quantity,
            order_up_to_level=None,
            review_period=None
        )

    @staticmethod
    def optimize_ss_policy(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        costs: CostStructure,
        service_level: float = 0.95
    ) -> PolicyParameters:
        """
        Optimize parameters for (s,S) policy.

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            costs: Cost structure
            service_level: Target service level

        Returns:
            Optimized policy parameters
        """
        # Calculate safety stock
        ss_results = SafetyStockCalculator.calculate_safety_stock(
            demand, lead_time, service_level
        )
        reorder_point = ss_results['reorder_point']

        # Calculate EOQ for order-up-to level determination
        eoq_results = EOQCalculator.calculate_eoq(demand, costs)

        # Order-up-to level = reorder point + EOQ
        order_up_to_level = reorder_point + eoq_results['eoq']

        return PolicyParameters(
            policy_type=InventoryPolicyType.S_S,
            reorder_point=reorder_point,
            order_quantity=None,
            order_up_to_level=order_up_to_level,
            review_period=None
        )

    @staticmethod
    def optimize_tq_policy(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        costs: CostStructure,
        service_level: float = 0.95
    ) -> PolicyParameters:
        """
        Optimize parameters for (t,q) policy.

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            costs: Cost structure
            service_level: Target service level

        Returns:
            Optimized policy parameters
        """
        # Use EOQ for order quantity
        eoq_results = EOQCalculator.calculate_eoq(demand, costs)
        order_quantity = eoq_results['eoq']

        # Review period based on EOQ
        review_period = eoq_results['time_between_orders']

        return PolicyParameters(
            policy_type=InventoryPolicyType.T_Q,
            reorder_point=None,
            order_quantity=order_quantity,
            order_up_to_level=None,
            review_period=review_period
        )

    @staticmethod
    def optimize_ts_policy(
        demand: DemandParameters,
        lead_time: LeadTimeParameters,
        costs: CostStructure,
        service_level: float = 0.95,
        review_period: float = 7.0
    ) -> PolicyParameters:
        """
        Optimize parameters for (t,S) policy.

        Args:
            demand: Demand parameters
            lead_time: Lead time parameters
            costs: Cost structure
            service_level: Target service level
            review_period: Fixed review period (default 7 days)

        Returns:
            Optimized policy parameters
        """
        # Calculate order-up-to level including safety stock
        ss_results = SafetyStockCalculator.calculate_safety_stock_periodic(
            demand, lead_time, review_period, service_level
        )
        order_up_to_level = ss_results['order_up_to_level']

        return PolicyParameters(
            policy_type=InventoryPolicyType.T_S,
            reorder_point=None,
            order_quantity=None,
            order_up_to_level=order_up_to_level,
            review_period=review_period
        )
