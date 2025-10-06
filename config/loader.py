"""Configuration loading from files."""
import json
import yaml
from pathlib import Path
from typing import Union, Dict, Any
from domain.models import SimulationConfig


class ConfigLoader:
    """Load simulation configurations from JSON/YAML files."""

    @staticmethod
    def load_from_json(file_path: Union[str, Path]) -> SimulationConfig:
        """Load configuration from JSON file."""
        with open(file_path, 'r') as f:
            config_dict = json.load(f)
        return SimulationConfig(**config_dict)

    @staticmethod
    def load_from_yaml(file_path: Union[str, Path]) -> SimulationConfig:
        """Load configuration from YAML file."""
        with open(file_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return SimulationConfig(**config_dict)

    @staticmethod
    def save_to_json(config: SimulationConfig, file_path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        with open(file_path, 'w') as f:
            json.dump(config.model_dump(), f, indent=2)

    @staticmethod
    def save_to_yaml(config: SimulationConfig, file_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        with open(file_path, 'w') as f:
            yaml.dump(config.model_dump(), f, default_flow_style=False)


class ConfigValidator:
    """Validate configuration combinations and provide recommendations."""

    @staticmethod
    def validate_policy_parameters(config: SimulationConfig) -> Dict[str, Any]:
        """
        Validate policy parameters and provide warnings/recommendations.

        Returns:
            Dictionary with validation results and recommendations.
        """
        warnings = []
        recommendations = []

        # Check if reorder point is reasonable given demand and lead time
        if config.policy.reorder_point is not None:
            expected_demand_during_lt = (
                config.demand.mean * config.lead_time.mean
            )
            if config.policy.reorder_point < expected_demand_during_lt:
                warnings.append(
                    f"Reorder point ({config.policy.reorder_point}) is less than "
                    f"expected demand during lead time ({expected_demand_during_lt:.2f}). "
                    "This may result in frequent stockouts."
                )

        # Check if order-up-to level is reasonable
        if config.policy.order_up_to_level is not None:
            if config.policy.review_period is not None:
                expected_demand = (
                    config.demand.mean *
                    (config.lead_time.mean + config.policy.review_period)
                )
                if config.policy.order_up_to_level < expected_demand:
                    warnings.append(
                        f"Order-up-to level ({config.policy.order_up_to_level}) is less than "
                        f"expected demand during lead time + review period ({expected_demand:.2f}). "
                        "Consider increasing to improve service level."
                    )

        # Check cost ratios
        if config.costs.stockout_cost < config.costs.holding_cost:
            recommendations.append(
                "Stockout cost is lower than holding cost. "
                "Consider if this reflects the true business impact."
            )

        return {
            "is_valid": len(warnings) == 0,
            "warnings": warnings,
            "recommendations": recommendations
        }
