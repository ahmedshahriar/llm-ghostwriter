from __future__ import annotations

from core.domain.inference import Inference
from core.settings import settings


class InferenceExecutor:
    def __init__(
        self,
        llm: Inference,
        query: str,
        context: str | None = None,
        prompt: str | None = None,
    ) -> None:
        self.llm = llm
        self.query = query
        self.context = context if context else ""

        if prompt is None:
            #             self.prompt = """
            # You are a content creator. Write what the user asked you to while using the provided context as the primary source of information for the content.
            # User query: {query}
            # Context: {context}
            #             """
            self.prompt = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
You are a content creator. Write what the user asked using the provided context as the primary source.
- Aim for at least 800 words unless the user asked otherwise.
- If crucial info is missing from the context, say so briefly; do NOT invent facts.
- Use clear headings and paragraphs with markdown format.
- Cover background, key points, examples, and a brief conclusion if applicable.

User query: {query}

### Input:
You are given numbered context chunks. Treat them as your only knowledge source.

Context:
{context}

### Response:"""
        else:
            self.prompt = prompt

    def execute(self) -> str:
        self.llm.set_payload(
            inputs=self.prompt.format(query=self.query, context=self.context),
            parameters={
                "temperature": settings.TEMPERATURE_INFERENCE,
                "max_new_tokens": settings.MAX_NEW_TOKENS_INFERENCE,
                "top_p": settings.TOP_P_INFERENCE,
                "repetition_penalty": settings.REPETITION_PENALTY,
            },
        )
        answer = self.llm.inference()[0]["generated_text"]

        return answer
