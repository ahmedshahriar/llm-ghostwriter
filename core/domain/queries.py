from pydantic import UUID4, Field

from core.domain.base import VectorBaseDocument
from core.domain.types import DataCategory


class Query(VectorBaseDocument):
    content: str
    author_id: UUID4 | None = None
    author_full_name: str | None = None
    metadata: dict = Field(default_factory=dict)

    class Config:
        category = DataCategory.QUERIES

    @classmethod
    def from_str(cls, query: str) -> "Query":
        # stripping any leading or trailing whitespace
        # and newline characters
        return Query(content=query.strip("\n "))

    # create a new Query instance with updated content while retaining the original
    # query’s id, author_id, author_full_name, and metadata:
    def replace_content(self, new_content: str) -> "Query":
        return Query(
            id=self.id,
            content=new_content,
            author_id=self.author_id,
            author_full_name=self.author_full_name,
            metadata=self.metadata,
        )


class EmbeddedQuery(Query):
    embedding: list[float]

    class Config:
        category = DataCategory.QUERIES
