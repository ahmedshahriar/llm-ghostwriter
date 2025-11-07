# core/domain/prompt_registry.py
from core.domain.prompt import Prompt

_PROMPTS: dict[str, str] = {
    "v1": """You are a content creator. Write what the user asked using the provided context as the primary source.
User query: {query}
Context: {context}
""",
    "v2": """Below is an instruction that describes a task. Write a response that appropriately completes the request.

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

### Response:
""",
    "v3": """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
You are a content creator. Using the provided context as the primary source (you may add general background if needed), write what the user asked with markdown headings and ~800 words.

User query: {query}

Context (numbered chunks):
{context}

### Response:
""",
}


def build_prompt(name: str, **vars) -> Prompt:
    template = _PROMPTS[name]
    content = template.format(**vars)
    return Prompt(
        template=template,
        input_variables=vars,
        content=content,
        num_tokens=None,  # fill if you compute tokens elsewhere
    )
