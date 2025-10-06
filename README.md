# Inventory Simulation System

A Python-based discrete event simulation system for analyzing and comparing different inventory control policies under stochastic demand and lead times.

## Features

- **Multiple Inventory Policies**: Supports continuous review (s,q and s,S) and periodic review (t,q and t,S) policies
- **Stochastic Modeling**: Normal distributions for demand and lead time with realistic truncation
- **Comprehensive Metrics**: Service level, costs (holding, ordering, stockout), inventory levels, and order patterns
- **Policy Optimization**: Built-in calculators for EOQ, safety stock, and optimal policy parameters
- **Product Classifications**: Predefined configurations for different product types (A-E) with varying demand patterns
- **Reproducible Results**: Seed-based random number generation for consistent results
- **Performance Tracking**: Warmup period support and time-weighted average calculations

## Installation

1. Clone the repository
2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

Run the basic example to see all four policies in action:

```bash
python examples/basic_simulation.py
```

This will simulate and compare (s,q), (s,S), (t,q), and (t,S) policies with optimized parameters.

## Usage

### Basic Simulation

```python
from domain.models import SimulationConfig, DemandParameters, LeadTimeParameters, CostStructure, PolicyParameters
from domain.enums import InventoryPolicyType, ProductType
from simulation.factory import SimulationFactory

# Define parameters
config = SimulationConfig(
    product_id="PROD001",
    product_type=ProductType.TYPE_A,
    demand=DemandParameters(mean=100.0, std_dev=10.0),
    lead_time=LeadTimeParameters(mean=7.0, std_dev=1.0),
    costs=CostStructure(
        holding_cost=0.1,
        ordering_cost=50.0,
        stockout_cost=5.0
    ),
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

# View results
print(f"Service Level: {results.metrics.service_level * 100:.2f}%")
print(f"Average Inventory: {results.metrics.avg_inventory_level:.1f}")
print(f"Total Cost: ${results.metrics.total_cost:,.2f}")
```

### Optimize Policy Parameters

```python
from utils.safety_stock import PolicyParameterOptimizer

# Automatically calculate optimal parameters
policy = PolicyParameterOptimizer.optimize_sq_policy(
    demand=DemandParameters(mean=100.0, std_dev=10.0),
    lead_time=LeadTimeParameters(mean=7.0, std_dev=1.0),
    costs=CostStructure(holding_cost=0.1, ordering_cost=50.0, stockout_cost=5.0),
    service_level=0.95
)

print(f"Optimal reorder point: {policy.reorder_point:.1f}")
print(f"Optimal order quantity: {policy.order_quantity:.1f}")
```

### Use Product Type Templates

```python
from config.product_configs import ProductTypeDefaults
from domain.enums import ProductType

# Get preconfigured parameters for high-volume stable products
defaults = ProductTypeDefaults.get_defaults(ProductType.TYPE_A)
demand = defaults['demand']
lead_time = defaults['lead_time']
costs = defaults['costs']
```

## Inventory Policies

### Continuous Review Policies

- **(s,q)**: Order fixed quantity `q` when inventory position drops to reorder point `s`
- **(s,S)**: Order up to level `S` when inventory position drops to reorder point `s`

### Periodic Review Policies

- **(t,q)**: Order fixed quantity `q` every `t` time periods
- **(t,S)**: Order up to level `S` every `t` time periods

## Product Types

- **Type A**: High volume, stable demand (CV ~10%)
- **Type B**: Medium volume, moderate variability (CV ~30%)
- **Type C**: Low volume, high variability (CV ~50%)
- **Type D**: Sporadic demand (CV ~80%)
- **Type E**: New/seasonal products with high uncertainty (CV ~67%)

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=simulation --cov=domain --cov=utils
```

## Project Structure

```
.
├── domain/              # Domain models and enums
│   ├── enums.py        # Policy types, product classifications
│   └── models.py       # Pydantic models for config and results
├── simulation/         # Simulation engine
│   ├── base.py        # Base simulation class
│   ├── continuous_review.py  # (s,q) and (s,S) policies
│   ├── periodic_review.py    # (t,q) and (t,S) policies
│   └── factory.py     # Simulation factory
├── config/            # Configuration management
│   ├── product_configs.py  # Product type defaults
│   └── loader.py      # Config loading/saving
├── utils/             # Utilities
│   └── safety_stock.py  # Safety stock, EOQ, optimization
├── tests/             # Test suite
├── examples/          # Example scripts
└── data/              # Data directories
```

## Key Metrics

The simulation tracks and calculates:

- **Service Level**: Percentage of demand met from stock
- **Inventory Levels**: Average, maximum, and minimum inventory on hand
- **Order Patterns**: Frequency, quantities, and timing of orders
- **Costs**: Breakdown of holding, ordering, and stockout costs
- **Stockout Events**: Frequency and quantity of unmet demand

## License

MIT License

## Contributing

Contributions welcome! Please ensure all tests pass before submitting pull requests.
