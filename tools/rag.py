from langchain.globals import set_verbose
from loguru import logger

from core.application.rag.retriever import ContextRetriever
from core.infrastructure.opik_utils import configure_opik

if __name__ == "__main__":
    configure_opik()
    set_verbose(True)

    query = """
        My name is Huyen Chip.

        Could you help me draft a LinkedIn post about Retrieval-Augmented Generation (RAG) systems?  
        I’d like the post to highlight:
            - the core mechanism of how RAG operates  
            - the role of vector databases and how they connect with large language models (LLMs).  
        """

    retriever = ContextRetriever(mock=False)
    documents = retriever.search(query, k=9)

    logger.info("Retrieved documents:")
    for rank, document in enumerate(documents):
        logger.info(f"{rank + 1}: {document}")