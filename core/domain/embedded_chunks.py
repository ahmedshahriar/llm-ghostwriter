from abc import ABC

from pydantic import UUID4, Field

from core.domain.types import DataCategory

from .base import VectorBaseDocument


class EmbeddedChunk(VectorBaseDocument, ABC):
    content: str
    embedding: list[float] | None
    platform: str
    document_id: UUID4
    author_id: UUID4
    author_full_name: str
    metadata: dict = Field(default_factory=dict)

    @classmethod
    def to_context(cls, chunks: list["EmbeddedChunk"]) -> str:
        blocks = []
        for i, chunk in enumerate(chunks, start=1):
            blocks.append(
                "Chunk {i}:\n"
                "Type: {type_}\n"
                "Platform: {platform}\n"
                "Author: {author}\n"
                "Content: {content}\n".format(
                    i=i,
                    type_=chunk.__class__.__name__,
                    platform=chunk.platform,
                    author=chunk.author_full_name,
                    content=chunk.content,
                )
            )
        return "\n".join(blocks)


class EmbeddedPostChunk(EmbeddedChunk):
    class Config:
        name = "embedded_posts"
        category = DataCategory.POSTS
        use_vector_index = True


class EmbeddedArticleChunk(EmbeddedChunk):
    link: str

    class Config:
        name = "embedded_articles"
        category = DataCategory.ARTICLES
        use_vector_index = True


class EmbeddedRepositoryChunk(EmbeddedChunk):
    name: str
    link: str

    class Config:
        name = "embedded_repositories"
        category = DataCategory.REPOSITORIES
        use_vector_index = True
