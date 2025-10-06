"""Basic tests for simulation functionality."""
import pytest
from domain.enums import InventoryPolicyType, ProductType
from domain.models import (
    SimulationConfig,
    DemandParameters,
    LeadTimeParameters,
    CostStructure,
    PolicyParameters
)
from simulation.factory import SimulationFactory
from utils.safety_stock import PolicyParameterOptimizer


class TestSimulationBasics:
    """Test basic simulation functionality."""

    def create_basic_config(self, policy_type: InventoryPolicyType) -> SimulationConfig:
        """Create a basic simulation config for testing."""
        demand = DemandParameters(mean=100.0, std_dev=10.0)
        lead_time = LeadTimeParameters(mean=7.0, std_dev=1.0)
        costs = CostStructure(
            holding_cost=0.1,
            ordering_cost=50.0,
            stockout_cost=5.0
        )

        if policy_type == InventoryPolicyType.S_Q:
            policy = PolicyParameters(
                policy_type=policy_type,
                reorder_point=750.0,
                order_quantity=500.0
            )
        elif policy_type == InventoryPolicyType.S_S:
            policy = PolicyParameters(
                policy_type=policy_type,
                reorder_point=750.0,
                order_up_to_level=1250.0
            )
        elif policy_type == InventoryPolicyType.T_Q:
            policy = PolicyParameters(
                policy_type=policy_type,
                review_period=7.0,
                order_quantity=700.0
            )
        else:  # T_S
            policy = PolicyParameters(
                policy_type=policy_type,
                review_period=7.0,
                order_up_to_level=1400.0
            )

        return SimulationConfig(
            product_id="TEST001",
            product_type=ProductType.TYPE_A,
            demand=demand,
            lead_time=lead_time,
            costs=costs,
            policy=policy,
            initial_inventory=1000.0,
            simulation_duration=365,
            warmup_period=30,
            random_seed=42
        )

    def test_sq_policy_simulation(self):
        """Test (s,q) policy simulation."""
        config = self.create_basic_config(InventoryPolicyType.S_Q)
        sim = SimulationFactory.create(config)
        results = sim.run()

        assert results is not None
        assert results.metrics.total_demand > 0
        assert results.metrics.total_orders_placed > 0
        assert 0 <= results.metrics.service_level <= 1
        assert results.metrics.total_cost > 0

    def test_ss_policy_simulation(self):
        """Test (s,S) policy simulation."""
        config = self.create_basic_config(InventoryPolicyType.S_S)
        sim = SimulationFactory.create(config)
        results = sim.run()

        assert results is not None
        assert results.metrics.total_demand > 0
        assert results.metrics.total_orders_placed > 0
        assert 0 <= results.metrics.service_level <= 1

    def test_tq_policy_simulation(self):
        """Test (t,q) policy simulation."""
        config = self.create_basic_config(InventoryPolicyType.T_Q)
        sim = SimulationFactory.create(config)
        results = sim.run()

        assert results is not None
        assert results.metrics.total_demand > 0
        assert results.metrics.total_orders_placed > 0
        assert 0 <= results.metrics.service_level <= 1

    def test_ts_policy_simulation(self):
        """Test (t,S) policy simulation."""
        config = self.create_basic_config(InventoryPolicyType.T_S)
        sim = SimulationFactory.create(config)
        results = sim.run()

        assert results is not None
        assert results.metrics.total_demand > 0
        assert results.metrics.total_orders_placed > 0
        assert 0 <= results.metrics.service_level <= 1

    def test_reproducibility(self):
        """Test that simulations with same seed produce same results."""
        config1 = self.create_basic_config(InventoryPolicyType.S_Q)
        config2 = self.create_basic_config(InventoryPolicyType.S_Q)

        sim1 = SimulationFactory.create(config1)
        results1 = sim1.run()

        sim2 = SimulationFactory.create(config2)
        results2 = sim2.run()

        # Results should be identical with same seed
        assert results1.metrics.total_demand == results2.metrics.total_demand
        assert results1.metrics.total_orders_placed == results2.metrics.total_orders_placed
        assert results1.metrics.service_level == results2.metrics.service_level


class TestPolicyOptimization:
    """Test policy parameter optimization."""

    def test_sq_optimization(self):
        """Test (s,q) policy optimization."""
        demand = DemandParameters(mean=100.0, std_dev=10.0)
        lead_time = LeadTimeParameters(mean=7.0, std_dev=1.0)
        costs = CostStructure(
            holding_cost=0.1,
            ordering_cost=50.0,
            stockout_cost=5.0
        )

        policy = PolicyParameterOptimizer.optimize_sq_policy(
            demand, lead_time, costs, service_level=0.95
        )

        assert policy.policy_type == InventoryPolicyType.S_Q
        assert policy.reorder_point > 0
        assert policy.order_quantity > 0

    def test_ts_optimization(self):
        """Test (t,S) policy optimization."""
        demand = DemandParameters(mean=100.0, std_dev=10.0)
        lead_time = LeadTimeParameters(mean=7.0, std_dev=1.0)
        costs = CostStructure(
            holding_cost=0.1,
            ordering_cost=50.0,
            stockout_cost=5.0
        )

        policy = PolicyParameterOptimizer.optimize_ts_policy(
            demand, lead_time, costs, service_level=0.95
        )

        assert policy.policy_type == InventoryPolicyType.T_S
        assert policy.order_up_to_level > 0
        assert policy.review_period > 0
