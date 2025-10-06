# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an inventory simulation system for analyzing different inventory control policies. The system uses discrete event simulation (SimPy) to model inventory behavior under various demand patterns, lead times, and control policies.

## Architecture

### Core Components

1. **domain/** - Domain models and business logic
   - `enums.py` - Inventory policy types (s,q | s,S | t,q | t,S), product classifications (A-E), cost components
   - `models.py` - Pydantic models for simulation configuration, parameters, events, metrics, and results

2. **simulation/** - Simulation engine implementation
   - `base.py` - Base simulation class with common functionality (demand generation, order placement, metrics calculation)
   - `continuous_review.py` - Continuous review policies: (s,q) and (s,S)
   - `periodic_review.py` - Periodic review policies: (t,q) and (t,S)
   - `factory.py` - Factory pattern for creating simulation instances based on policy type

3. **config/** - Configuration management
   - `product_configs.py` - Default parameters for product types A-E with different demand patterns
   - `loader.py` - Load/save configurations from JSON/YAML, validate parameter combinations

4. **utils/** - Utility functions
   - `safety_stock.py` - Calculate safety stock, reorder points, EOQ, and optimize policy parameters

### Inventory Policies

- **(s,q)**: Continuous review - order fixed quantity q when inventory position reaches reorder point s
- **(s,S)**: Continuous review - order up to level S when inventory position reaches reorder point s
- **(t,q)**: Periodic review - order fixed quantity q at fixed intervals t
- **(t,S)**: Periodic review - order up to level S at fixed intervals t

### Simulation Flow

1. Initialize simulation with configuration (demand, lead time, costs, policy parameters)
2. Generate stochastic demand (normal distribution, truncated at 0)
3. Generate stochastic lead times (normal distribution, truncated at 0.1 days)
4. Apply inventory policy rules to place orders
5. Track inventory levels, orders, stockouts, and costs over time
6. Calculate metrics after warmup period (service level, costs, inventory levels)

### Key Metrics

- Service level (% of demand met from stock)
- Average inventory level and position
- Total costs (holding + ordering + stockout)
- Stockout frequency and quantity
- Order frequency and quantities

## Development Commands

### Setup Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Run Tests
```bash
pytest tests/
pytest tests/ -v  # Verbose output
pytest tests/ --cov=simulation --cov=domain  # With coverage
```

### Run Examples
```bash
python examples/basic_simulation.py
```

### Code Quality
```bash
black .  # Format code
flake8 .  # Lint
mypy domain/ simulation/ utils/  # Type checking
```

## Usage Patterns

### Basic Simulation
```python
from domain.models import SimulationConfig, DemandParameters, LeadTimeParameters, CostStructure, PolicyParameters
from domain.enums import InventoryPolicyType, ProductType
from simulation.factory import SimulationFactory

# Create configuration
config = SimulationConfig(
    product_id="PROD001",
    product_type=ProductType.TYPE_A,
    demand=DemandParameters(mean=100.0, std_dev=10.0),
    lead_time=LeadTimeParameters(mean=7.0, std_dev=1.0),
    costs=CostStructure(holding_cost=0.1, ordering_cost=50.0, stockout_cost=5.0),
    policy=PolicyParameters(
        policy_type=InventoryPolicyType.S_Q,
        reorder_point=750.0,
        order_quantity=500.0
    ),
    initial_inventory=1000.0,
    simulation_duration=365,
    warmup_period=30,
    random_seed=42
)

# Run simulation
sim = SimulationFactory.create(config)
results = sim.run()

# Access metrics
print(f"Service Level: {results.metrics.service_level}")
print(f"Total Cost: {results.metrics.total_cost}")
```

### Optimize Policy Parameters
```python
from utils.safety_stock import PolicyParameterOptimizer

# Optimize (s,q) policy
policy = PolicyParameterOptimizer.optimize_sq_policy(
    demand, lead_time, costs, service_level=0.95
)

# Optimize (t,S) policy
policy = PolicyParameterOptimizer.optimize_ts_policy(
    demand, lead_time, costs, service_level=0.95, review_period=7.0
)
```

### Use Product Type Defaults
```python
from config.product_configs import ProductTypeDefaults

defaults = ProductTypeDefaults.get_defaults(ProductType.TYPE_A)
demand = defaults['demand']
lead_time = defaults['lead_time']
costs = defaults['costs']
```

## Important Implementation Notes

- All simulations use discrete event simulation via SimPy
- Demand and lead time follow normal distributions, truncated at 0 (and 0.1 for lead time)
- Inventory position = inventory on hand + outstanding orders
- Continuous review policies check inventory after each demand event
- Periodic review policies check at fixed time intervals
- Warmup period statistics are excluded from final metrics
- Random seed ensures reproducibility when set
- Time-weighted averages used for inventory level calculations
