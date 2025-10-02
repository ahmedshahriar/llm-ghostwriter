from abc import ABC, abstractmethod
from typing import Any

from langchain.prompts import PromptTemplate
from pydantic import BaseModel

from core.domain.queries import Query

"""
Abstract base class for factories that create PromptTemplate instances.
Each subclass must implement the create_template method, which returns a PromptTemplate object.
"""


class PromptTemplateFactory(ABC, BaseModel):
    @abstractmethod
    def create_template(self) -> PromptTemplate:
        pass


"""
Base class for RAG steps in a retrieval-augmented generation pipeline.
`mock` attribute indicates whether the step should operate in mock mode (e.g., for testing purposes).
Each subclass must implement the generate method, which takes a Query object and additional arguments,
"""


class RAGStep(ABC):
    def __init__(self, mock: bool = False) -> None:
        self._mock = mock

    @abstractmethod
    def generate(self, query: Query, *args, **kwargs) -> Any:
        pass
