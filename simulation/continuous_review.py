"""Continuous review inventory policies: (s,q) and (s,S)."""
import time
from datetime import datetime

from simulation.base import InventorySimulation
from domain.models import SimulationResults
from domain.enums import InventoryPolicyType


class ContinuousReviewSimulation(InventorySimulation):
    """Simulation for continuous review policies."""

    def __init__(self, config):
        """Initialize continuous review simulation."""
        super().__init__(config)

        # Validate policy type
        if config.policy.policy_type not in [
            InventoryPolicyType.S_Q,
            InventoryPolicyType.S_S
        ]:
            raise ValueError(
                f"Invalid policy type for continuous review: {config.policy.policy_type}"
            )

    def continuous_review_process(self):
        """
        Process that monitors inventory and places orders based on policy.

        This process checks inventory position after each demand event.
        """
        # Initial check
        self.check_and_order()

        while True:
            # Wait for next event (demand or receipt)
            yield self.env.timeout(0.1)  # Check every 0.1 days

            # Check if we should place an order
            self.check_and_order()

    def check_and_order(self) -> None:
        """Check inventory position and place order if necessary."""
        # Only order if inventory position is at or below reorder point
        if self.inventory_position <= self.config.policy.reorder_point:
            # Check if we already have an outstanding order
            # (to prevent multiple simultaneous orders in continuous review)
            if len(self.outstanding_orders) == 0:
                if self.config.policy.policy_type == InventoryPolicyType.S_Q:
                    # (s,q) policy: order fixed quantity
                    order_qty = self.config.policy.order_quantity
                elif self.config.policy.policy_type == InventoryPolicyType.S_S:
                    # (s,S) policy: order up to S
                    order_qty = (
                        self.config.policy.order_up_to_level -
                        self.inventory_position
                    )
                else:
                    return

                if order_qty > 0:
                    self.place_order(order_qty)

    def run(self) -> SimulationResults:
        """
        Run the continuous review simulation.

        Returns:
            Complete simulation results
        """
        start_time = time.time()

        # Initialize simulation
        self.initialize()

        # Start processes
        self.env.process(self.daily_demand_process())
        self.env.process(self.continuous_review_process())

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


class SQPolicySimulation(ContinuousReviewSimulation):
    """
    (s,q) Policy Simulation.

    Fixed order quantity q when inventory position reaches reorder point s.
    """

    def __init__(self, config):
        """Initialize (s,q) policy simulation."""
        if config.policy.policy_type != InventoryPolicyType.S_Q:
            config.policy.policy_type = InventoryPolicyType.S_Q

        super().__init__(config)


class SSPolicySimulation(ContinuousReviewSimulation):
    """
    (s,S) Policy Simulation.

    Order up to level S when inventory position reaches reorder point s.
    """

    def __init__(self, config):
        """Initialize (s,S) policy simulation."""
        if config.policy.policy_type != InventoryPolicyType.S_S:
            config.policy.policy_type = InventoryPolicyType.S_S

        super().__init__(config)
