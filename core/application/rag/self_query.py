import opik
from langchain_ollama import ChatOllama
from loguru import logger

from core.application import utils
from core.domain.documents import UserDocument
from core.domain.queries import Query
from core.settings import settings

from .base import RAGStep
from .prompt_templates import SelfQueryTemplate


class SelfQuery(RAGStep):
    @opik.track(name="SelfQuery.generate")
    def generate(self, query: Query) -> Query:
        if self._mock:
            return query

        prompt = SelfQueryTemplate().create_template()
        # use either Ollama or OpenAI model
        model = ChatOllama(model=settings.OLLAMA_MODEL_ID, temperature=0)
        # model = ChatOpenAI(model=settings.OPENAI_MODEL_ID,
        #                    api_key=settings.OPENAI_API_KEY,
        #                    temperature=0)
        chain = prompt | model
        response = chain.invoke({"question": query.content})
        user_full_name = response.content.strip("\n ")
        logger.info(f"Extracted user_full_name: {user_full_name}")

        if user_full_name == "none":
            return query

        first_name, last_name = utils.split_user_full_name(user_full_name)
        user = UserDocument.get_or_create(first_name=first_name, last_name=last_name)
        query.author_id = user.id
        query.author_full_name = user.full_name

        return query


# python -m core.application.rag.self_query
if __name__ == "__main__":
    query = Query.from_str("I am <Author Name>. Write an article about the best types of advanced RAG methods.")
    self_query = SelfQuery()
    query = self_query.generate(query)
    logger.info(f"Extracted author_id: {query.author_id}")
    logger.info(f"Extracted author_full_name: {query.author_full_name}")
