"""Base simulation engine using SimPy."""
import simpy
import numpy as np
from typing import List, Optional
from datetime import datetime
import time

from domain.models import (
    SimulationConfig,
    SimulationResults,
    SimulationMetrics,
    InventoryEvent
)
from domain.enums import InventoryPolicyType


class InventorySimulation:
    """Base class for inventory simulation using discrete event simulation."""

    def __init__(self, config: SimulationConfig):
        """
        Initialize the simulation.

        Args:
            config: Complete simulation configuration
        """
        self.config = config
        self.env: Optional[simpy.Environment] = None
        self.rng: Optional[np.random.Generator] = None

        # State variables
        self.inventory_level: float = config.initial_inventory
        self.inventory_position: float = config.initial_inventory
        self.outstanding_orders: List[dict] = []

        # Tracking variables
        self.events: List[InventoryEvent] = []
        self.total_demand: float = 0.0
        self.total_orders_placed: int = 0
        self.total_quantity_ordered: float = 0.0
        self.total_stockout_quantity: float = 0.0
        self.stockout_events: int = 0

        # For calculating averages
        self.inventory_level_time_series: List[tuple] = []  # (time, level)
        self.inventory_position_time_series: List[tuple] = []  # (time, position)

    def initialize(self) -> None:
        """Initialize the simulation environment and random number generator."""
        self.env = simpy.Environment()

        # Set random seed if provided
        if self.config.random_seed is not None:
            self.rng = np.random.default_rng(self.config.random_seed)
        else:
            self.rng = np.random.default_rng()

        # Reset state
        self.inventory_level = self.config.initial_inventory
        self.inventory_position = self.config.initial_inventory
        self.outstanding_orders = []
        self.events = []
        self.total_demand = 0.0
        self.total_orders_placed = 0
        self.total_quantity_ordered = 0.0
        self.total_stockout_quantity = 0.0
        self.stockout_events = 0
        self.inventory_level_time_series = [(0.0, self.inventory_level)]
        self.inventory_position_time_series = [(0.0, self.inventory_position)]

    def generate_demand(self) -> float:
        """
        Generate a random demand value.

        Returns:
            Demand quantity (non-negative)
        """
        demand = self.rng.normal(
            self.config.demand.mean,
            self.config.demand.std_dev
        )
        # Truncate negative values
        return max(0.0, demand)

    def generate_lead_time(self) -> float:
        """
        Generate a random lead time value.

        Returns:
            Lead time in days (non-negative)
        """
        lead_time = self.rng.normal(
            self.config.lead_time.mean,
            self.config.lead_time.std_dev
        )
        # Truncate negative values and ensure minimum lead time
        return max(0.1, lead_time)

    def record_event(
        self,
        event_type: str,
        order_quantity: Optional[float] = None,
        demand: Optional[float] = None,
        stockout: Optional[float] = None
    ) -> None:
        """Record an inventory event."""
        event = InventoryEvent(
            timestamp=self.env.now,
            event_type=event_type,
            inventory_level=self.inventory_level,
            inventory_position=self.inventory_position,
            order_quantity=order_quantity,
            demand=demand,
            stockout=stockout
        )
        self.events.append(event)

        # Update time series for calculating averages
        self.inventory_level_time_series.append((self.env.now, self.inventory_level))
        self.inventory_position_time_series.append((self.env.now, self.inventory_position))

    def place_order(self, quantity: float) -> None:
        """
        Place an order for inventory.

        Args:
            quantity: Order quantity
        """
        if quantity <= 0:
            return

        lead_time = self.generate_lead_time()
        order = {
            'quantity': quantity,
            'placed_at': self.env.now,
            'expected_arrival': self.env.now + lead_time
        }
        self.outstanding_orders.append(order)

        # Update inventory position
        self.inventory_position += quantity
        self.total_orders_placed += 1
        self.total_quantity_ordered += quantity

        self.record_event('order_placed', order_quantity=quantity)

        # Schedule order arrival
        self.env.process(self.receive_order(order))

    def receive_order(self, order: dict):
        """
        Process for receiving an order after lead time.

        Args:
            order: Order dictionary
        """
        # Wait for lead time
        arrival_time = order['expected_arrival']
        yield self.env.timeout(arrival_time - self.env.now)

        # Receive inventory
        self.inventory_level += order['quantity']
        self.outstanding_orders.remove(order)

        self.record_event('order_received', order_quantity=order['quantity'])

    def consume_demand(self, demand: float) -> None:
        """
        Process customer demand.

        Args:
            demand: Demand quantity
        """
        self.total_demand += demand

        if self.inventory_level >= demand:
            # Demand met from stock
            self.inventory_level -= demand
            self.inventory_position -= demand
            self.record_event('demand_met', demand=demand)
        else:
            # Stockout
            stockout = demand - self.inventory_level
            self.total_stockout_quantity += stockout
            self.stockout_events += 1

            # Consume all available inventory
            self.inventory_position -= self.inventory_level
            self.inventory_level = 0.0

            self.record_event('stockout', demand=demand, stockout=stockout)

    def daily_demand_process(self):
        """Process that generates daily demand."""
        while True:
            # Generate and consume demand
            demand = self.generate_demand()
            self.consume_demand(demand)

            # Wait one day
            yield self.env.timeout(1.0)

    def run(self) -> SimulationResults:
        """
        Run the simulation.

        Must be implemented by subclasses to define policy logic.

        Returns:
            Complete simulation results
        """
        raise NotImplementedError("Subclasses must implement run()")

    def calculate_metrics(self) -> SimulationMetrics:
        """
        Calculate simulation metrics from collected data.

        Returns:
            Calculated metrics
        """
        # Determine effective simulation period (excluding warmup)
        effective_duration = self.config.simulation_duration - self.config.warmup_period
        warmup_time = self.config.warmup_period

        # Filter events after warmup
        effective_events = [
            e for e in self.events if e.timestamp >= warmup_time
        ]

        # Calculate time-weighted average inventory level
        avg_inventory = self._calculate_time_weighted_average(
            self.inventory_level_time_series,
            warmup_time,
            self.config.simulation_duration
        )

        # Calculate time-weighted average inventory position
        avg_position = self._calculate_time_weighted_average(
            self.inventory_position_time_series,
            warmup_time,
            self.config.simulation_duration
        )

        # Calculate max and min inventory (after warmup)
        post_warmup_levels = [
            e.inventory_level for e in effective_events
        ]
        max_inventory = max(post_warmup_levels) if post_warmup_levels else self.config.initial_inventory
        min_inventory = min(post_warmup_levels) if post_warmup_levels else self.config.initial_inventory

        # Calculate service level
        demand_after_warmup = sum(
            e.demand for e in effective_events
            if e.demand is not None
        )
        stockout_after_warmup = sum(
            e.stockout for e in effective_events
            if e.stockout is not None and e.stockout > 0
        )
        service_level = (
            1.0 - (stockout_after_warmup / demand_after_warmup)
            if demand_after_warmup > 0 else 1.0
        )

        # Count stockout events after warmup
        stockout_events_count = sum(
            1 for e in effective_events
            if e.event_type == 'stockout'
        )

        # Count orders after warmup
        orders_after_warmup = sum(
            1 for e in effective_events
            if e.event_type == 'order_placed'
        )
        quantity_ordered_after_warmup = sum(
            e.order_quantity for e in effective_events
            if e.order_quantity is not None
        )

        # Calculate costs
        total_holding_cost = (
            avg_inventory *
            self.config.costs.holding_cost *
            effective_duration
        )
        total_ordering_cost = (
            orders_after_warmup *
            self.config.costs.ordering_cost
        )
        total_stockout_cost = (
            stockout_after_warmup *
            self.config.costs.stockout_cost
        )
        total_cost = total_holding_cost + total_ordering_cost + total_stockout_cost
        cost_per_day = total_cost / effective_duration if effective_duration > 0 else 0.0

        return SimulationMetrics(
            total_demand=demand_after_warmup,
            total_orders_placed=orders_after_warmup,
            total_quantity_ordered=quantity_ordered_after_warmup,
            avg_inventory_level=avg_inventory,
            avg_inventory_position=avg_position,
            service_level=service_level,
            stockout_events=stockout_events_count,
            total_stockout_quantity=stockout_after_warmup,
            total_holding_cost=total_holding_cost,
            total_ordering_cost=total_ordering_cost,
            total_stockout_cost=total_stockout_cost,
            total_cost=total_cost,
            cost_per_day=cost_per_day,
            max_inventory=max_inventory,
            min_inventory=min_inventory
        )

    def _calculate_time_weighted_average(
        self,
        time_series: List[tuple],
        start_time: float,
        end_time: float
    ) -> float:
        """
        Calculate time-weighted average of a time series.

        Args:
            time_series: List of (time, value) tuples
            start_time: Start of period to calculate average
            end_time: End of period to calculate average

        Returns:
            Time-weighted average
        """
        if not time_series or end_time <= start_time:
            return 0.0

        # Filter to relevant period
        relevant_series = [
            (t, v) for t, v in time_series if t <= end_time
        ]

        if not relevant_series:
            return 0.0

        total_weighted_value = 0.0
        for i in range(len(relevant_series) - 1):
            t1, v1 = relevant_series[i]
            t2, _ = relevant_series[i + 1]

            # Only count time after warmup
            if t2 <= start_time:
                continue

            effective_t1 = max(t1, start_time)
            effective_t2 = min(t2, end_time)

            if effective_t2 > effective_t1:
                duration = effective_t2 - effective_t1
                total_weighted_value += v1 * duration

        # Add final segment
        if relevant_series:
            final_time, final_value = relevant_series[-1]
            if final_time < end_time and final_time >= start_time:
                duration = end_time - max(final_time, start_time)
                total_weighted_value += final_value * duration

        total_duration = end_time - start_time
        return total_weighted_value / total_duration if total_duration > 0 else 0.0
