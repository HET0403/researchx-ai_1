from abc import ABC, abstractmethod
from typing import Generic, TypeVar


InputType = TypeVar("InputType")
OutputType = TypeVar("OutputType")


class BaseAgent(ABC, Generic[InputType, OutputType]):
    """
    Common interface for all ResearchX agents.
    """

    name: str = "base_agent"

    @abstractmethod
    async def run(self, input_data: InputType) -> OutputType:
        """
        Process input and return the agent's result.
        """
        raise NotImplementedError