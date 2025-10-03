import opik
from langchain_ollama import ChatOllama
from loguru import logger

from core.domain.queries import Query
from core.settings import settings

from .base import RAGStep
from .prompt_templates import QueryExpansionTemplate


class QueryExpansion(RAGStep):
    @opik.track(name="QueryExpansion.generate")
    def generate(self, query: Query, expand_to_n: int) -> list[Query]:
        assert (
            expand_to_n > 0
        ), f"'expand_to_n' should be greater than 0. Got {expand_to_n}."

        if self._mock:
            return [query for _ in range(expand_to_n)]

        query_expansion_template = QueryExpansionTemplate()
        prompt = query_expansion_template.create_template(
            expand_to_n - 1
        )  # excluding the original prompt
        # todo: handle token limit exceeded error
        # todo: localize the model initialization
        model = ChatOllama(model=settings.OLLAMA_MODEL_ID, temperature=0)
        # model = ChatOpenAI(model=settings.OPENAI_MODEL_ID,
        #                    api_key=settings.OPENAI_API_KEY,
        #                    temperature=0 # for deterministic output
        #                    )

        chain = prompt | model

        response = chain.invoke({"question": query.content})
        result = response.content

        queries_content = result.strip().split(query_expansion_template.separator)

        queries = [query]
        queries += [
            query.replace_content(stripped_content)
            for content in queries_content
            if (stripped_content := content.strip())
        ]
        logger.info(f"Extracted {len(queries)} queries")
        logger.info(f"Extracted Queries: {[q.content for q in queries]}")

        return queries


# python -m core.application.rag.query_expansion
if __name__ == "__main__":
    query = Query.from_str(
        "Write an article about the best types of advanced RAG methods."
    )
    query_expander = QueryExpansion()
    expanded_queries = query_expander.generate(query, expand_to_n=3)
    logger.info(f"Total {len(expanded_queries)} queries generated:")
    for expanded_query in expanded_queries:
        logger.info(expanded_query.content)
