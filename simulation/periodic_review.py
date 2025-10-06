"""Periodic review inventory policies: (t,q) and (t,S)."""
import time
from datetime import datetime

from simulation.base import InventorySimulation
from domain.models import SimulationResults
from domain.enums import InventoryPolicyType


class PeriodicReviewSimulation(InventorySimulation):
    """Simulation for periodic review policies."""

    def __init__(self, config):
        """Initialize periodic review simulation."""
        super().__init__(config)

        # Validate policy type
        if config.policy.policy_type not in [
            InventoryPolicyType.T_Q,
            InventoryPolicyType.T_S
        ]:
            raise ValueError(
                f"Invalid policy type for periodic review: {config.policy.policy_type}"
            )

    def periodic_review_process(self):
        """
        Process that reviews inventory at fixed intervals and places orders.

        Orders are placed every t time units (review period).
        """
        # Start first review at time 0
        review_count = 0

        while True:
            # Review inventory and place order
            self.review_and_order()
            review_count += 1

            # Wait for next review period
            yield self.env.timeout(self.config.policy.review_period)

    def review_and_order(self) -> None:
        """Review inventory position and place order according to policy."""
        if self.config.policy.policy_type == InventoryPolicyType.T_Q:
            # (t,q) policy: order fixed quantity at each review
            order_qty = self.config.policy.order_quantity

        elif self.config.policy.policy_type == InventoryPolicyType.T_S:
            # (t,S) policy: order up to S at each review
            order_qty = (
                self.config.policy.order_up_to_level -
                self.inventory_position
            )

            # Only order if there's a gap
            if order_qty <= 0:
                return
        else:
            return

        if order_qty > 0:
            self.place_order(order_qty)

    def run(self) -> SimulationResults:
        """
        Run the periodic review simulation.

        Returns:
            Complete simulation results
        """
        start_time = time.time()

        # Initialize simulation
        self.initialize()

        # Start processes
        self.env.process(self.daily_demand_process())
        self.env.process(self.periodic_review_process())

        # Run simulation
        self.env.run(until=self.config.simulation_duration)

        # Calculate metrics
        metrics = self.calculate_metrics()

        # Create results
        execution_time = time.time() - start_time

        results = SimulationResults(
            config=self.config,
            metrics=metrics,
            events=self.events,
            run_timestamp=datetime.now(),
            execution_time_seconds=execution_time
        )

        return results


class TQPolicySimulation(PeriodicReviewSimulation):
    """
    (t,q) Policy Simulation.

    Fixed order quantity q at fixed review intervals t.
    """

    def __init__(self, config):
        """Initialize (t,q) policy simulation."""
        if config.policy.policy_type != InventoryPolicyType.T_Q:
            config.policy.policy_type = InventoryPolicyType.T_Q

        super().__init__(config)


class TSPolicySimulation(PeriodicReviewSimulation):
    """
    (t,S) Policy Simulation.

    Order up to level S at fixed review intervals t.
    """

    def __init__(self, config):
        """Initialize (t,S) policy simulation."""
        if config.policy.policy_type != InventoryPolicyType.T_S:
            config.policy.policy_type = InventoryPolicyType.T_S

        super().__init__(config)
