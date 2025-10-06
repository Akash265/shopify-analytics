"""
Basic example of running inventory simulations.

This example demonstrates:
1. Creating a simulation configuration
2. Running simulations with different policies
3. Comparing results
"""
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
from config.product_configs import ProductTypeDefaults


def run_basic_example():
    """Run a basic simulation example."""
    print("=" * 80)
    print("BASIC INVENTORY SIMULATION EXAMPLE")
    print("=" * 80)

    # Define demand and lead time
    demand = DemandParameters(mean=100.0, std_dev=15.0)
    lead_time = LeadTimeParameters(mean=7.0, std_dev=1.5)
    costs = CostStructure(
        holding_cost=0.1,
        ordering_cost=50.0,
        stockout_cost=5.0,
        unit_cost=10.0
    )

    # Target service level
    service_level = 0.95

    print(f"\nDemand: {demand.mean} ± {demand.std_dev} units/day")
    print(f"Lead Time: {lead_time.mean} ± {lead_time.std_dev} days")
    print(f"Target Service Level: {service_level * 100}%")
    print(f"Costs: Holding=${costs.holding_cost}/unit/day, "
          f"Ordering=${costs.ordering_cost}/order, "
          f"Stockout=${costs.stockout_cost}/unit")

    # Test different policies
    policies_to_test = [
        InventoryPolicyType.S_Q,
        InventoryPolicyType.S_S,
        InventoryPolicyType.T_Q,
        InventoryPolicyType.T_S
    ]

    results = {}

    for policy_type in policies_to_test:
        print(f"\n{'-' * 80}")
        print(f"Testing {policy_type.value} Policy")
        print(f"{'-' * 80}")

        # Optimize policy parameters
        if policy_type == InventoryPolicyType.S_Q:
            policy = PolicyParameterOptimizer.optimize_sq_policy(
                demand, lead_time, costs, service_level
            )
        elif policy_type == InventoryPolicyType.S_S:
            policy = PolicyParameterOptimizer.optimize_ss_policy(
                demand, lead_time, costs, service_level
            )
        elif policy_type == InventoryPolicyType.T_Q:
            policy = PolicyParameterOptimizer.optimize_tq_policy(
                demand, lead_time, costs, service_level
            )
        else:  # T_S
            policy = PolicyParameterOptimizer.optimize_ts_policy(
                demand, lead_time, costs, service_level, review_period=7.0
            )

        # Display policy parameters
        if policy.reorder_point is not None:
            print(f"  Reorder Point (s): {policy.reorder_point:.1f}")
        if policy.order_quantity is not None:
            print(f"  Order Quantity (q): {policy.order_quantity:.1f}")
        if policy.order_up_to_level is not None:
            print(f"  Order-up-to Level (S): {policy.order_up_to_level:.1f}")
        if policy.review_period is not None:
            print(f"  Review Period (t): {policy.review_period:.1f} days")

        # Create simulation configuration
        config = SimulationConfig(
            product_id=f"PROD_{policy_type.value}",
            product_type=ProductType.TYPE_B,
            demand=demand,
            lead_time=lead_time,
            costs=costs,
            policy=policy,
            initial_inventory=1000.0,
            simulation_duration=365,
            warmup_period=30,
            random_seed=42
        )

        # Run simulation
        print("\n  Running simulation...")
        sim = SimulationFactory.create(config)
        result = sim.run()
        results[policy_type] = result

        # Display results
        metrics = result.metrics
        print(f"\n  Results:")
        print(f"    Service Level: {metrics.service_level * 100:.2f}%")
        print(f"    Average Inventory: {metrics.avg_inventory_level:.1f} units")
        print(f"    Total Orders: {metrics.total_orders_placed}")
        print(f"    Stockout Events: {metrics.stockout_events}")
        print(f"    Total Cost: ${metrics.total_cost:,.2f}")
        print(f"    Cost per Day: ${metrics.cost_per_day:.2f}")
        print(f"      - Holding: ${metrics.total_holding_cost:,.2f}")
        print(f"      - Ordering: ${metrics.total_ordering_cost:,.2f}")
        print(f"      - Stockout: ${metrics.total_stockout_cost:,.2f}")
        print(f"    Execution Time: {result.execution_time_seconds:.3f}s")

    # Summary comparison
    print(f"\n{'=' * 80}")
    print("SUMMARY COMPARISON")
    print(f"{'=' * 80}")
    print(f"\n{'Policy':<10} {'Service':<10} {'Avg Inv':<12} {'Orders':<8} "
          f"{'Total Cost':<15} {'$/Day':<10}")
    print(f"{'-' * 80}")

    for policy_type, result in results.items():
        m = result.metrics
        print(f"{policy_type.value:<10} {m.service_level * 100:>7.2f}%  "
              f"{m.avg_inventory_level:>10.1f}  {m.total_orders_placed:>6}  "
              f"${m.total_cost:>12,.2f}  ${m.cost_per_day:>8.2f}")

    # Find best policy by total cost
    best_policy = min(results.items(), key=lambda x: x[1].metrics.total_cost)
    print(f"\nBest Policy (by total cost): {best_policy[0].value}")
    print(f"Total Cost: ${best_policy[1].metrics.total_cost:,.2f}")

    return results


def run_product_type_example():
    """Run simulations using predefined product type configurations."""
    print("\n\n" + "=" * 80)
    print("PRODUCT TYPE COMPARISON")
    print("=" * 80)

    product_types = [ProductType.TYPE_A, ProductType.TYPE_B, ProductType.TYPE_C]

    for product_type in product_types:
        print(f"\n{'-' * 80}")
        print(f"Product Type {product_type.value}")
        print(f"{'-' * 80}")

        # Get default parameters
        defaults = ProductTypeDefaults.get_defaults(product_type)
        print(f"Description: {defaults['description']}")

        demand = defaults['demand']
        lead_time = defaults['lead_time']
        costs = defaults['costs']

        print(f"Demand: {demand.mean} ± {demand.std_dev} units/day "
              f"(CV: {demand.std_dev / demand.mean * 100:.1f}%)")
        print(f"Lead Time: {lead_time.mean} ± {lead_time.std_dev} days")

        # Use recommended policy (s,q) for stable, (t,S) for variable
        if product_type == ProductType.TYPE_A:
            policy = PolicyParameterOptimizer.optimize_sq_policy(
                demand, lead_time, costs, service_level=0.95
            )
        else:
            policy = PolicyParameterOptimizer.optimize_ts_policy(
                demand, lead_time, costs, service_level=0.90, review_period=7.0
            )

        # Create and run simulation
        config = SimulationConfig(
            product_id=f"PROD_{product_type.value}",
            product_type=product_type,
            demand=demand,
            lead_time=lead_time,
            costs=costs,
            policy=policy,
            initial_inventory=demand.mean * lead_time.mean * 2,
            simulation_duration=365,
            warmup_period=30,
            random_seed=42
        )

        sim = SimulationFactory.create(config)
        result = sim.run()

        # Display results
        m = result.metrics
        print(f"\nResults ({policy.policy_type.value} policy):")
        print(f"  Service Level: {m.service_level * 100:.2f}%")
        print(f"  Average Inventory: {m.avg_inventory_level:.1f} units")
        print(f"  Total Cost: ${m.total_cost:,.2f} (${m.cost_per_day:.2f}/day)")


if __name__ == "__main__":
    # Run basic example
    run_basic_example()

    # Run product type comparison
    run_product_type_example()

    print("\n" + "=" * 80)
    print("Examples completed successfully!")
    print("=" * 80)
