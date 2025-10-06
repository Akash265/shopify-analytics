"""Factory for creating simulation instances based on policy type."""
from typing import Type

from domain.models import SimulationConfig
from domain.enums import InventoryPolicyType
from simulation.base import InventorySimulation
from simulation.continuous_review import SQPolicySimulation, SSPolicySimulation
from simulation.periodic_review import TQPolicySimulation, TSPolicySimulation


class SimulationFactory:
    """Factory for creating appropriate simulation instances."""

    POLICY_MAP = {
        InventoryPolicyType.S_Q: SQPolicySimulation,
        InventoryPolicyType.S_S: SSPolicySimulation,
        InventoryPolicyType.T_Q: TQPolicySimulation,
        InventoryPolicyType.T_S: TSPolicySimulation,
    }

    @classmethod
    def create(cls, config: SimulationConfig) -> InventorySimulation:
        """
        Create a simulation instance based on the policy type in config.

        Args:
            config: Simulation configuration

        Returns:
            Appropriate simulation instance

        Raises:
            ValueError: If policy type is not recognized
        """
        policy_type = config.policy.policy_type

        if policy_type not in cls.POLICY_MAP:
            raise ValueError(f"Unknown policy type: {policy_type}")

        simulation_class = cls.POLICY_MAP[policy_type]
        return simulation_class(config)

    @classmethod
    def get_simulation_class(
        cls,
        policy_type: InventoryPolicyType
    ) -> Type[InventorySimulation]:
        """
        Get the simulation class for a given policy type.

        Args:
            policy_type: Inventory policy type

        Returns:
            Simulation class

        Raises:
            ValueError: If policy type is not recognized
        """
        if policy_type not in cls.POLICY_MAP:
            raise ValueError(f"Unknown policy type: {policy_type}")

        return cls.POLICY_MAP[policy_type]
