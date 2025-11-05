# core/model/inference/run.py
from core.domain.inference import Inference
from core.domain.prompt_registry import build_prompt
from core.settings import settings


class InferenceExecutor:
    def __init__(
        self,
        llm: Inference,
        query: str,
        context: str | None = None,
        prompt_version: str = "v2",
        prompt_override: str | None = None,  # optional raw template override
    ) -> None:
        self.llm = llm
        self.query = query
        self.context = context or ""

        if prompt_override is not None:
            self.prompt = prompt_override.format(query=self.query, context=self.context)
        else:
            self.prompt = build_prompt(prompt_version, query=self.query, context=self.context).content

    def execute(self) -> str:
        self.llm.set_payload(
            inputs=self.prompt,
            parameters={
                "temperature": settings.TEMPERATURE_INFERENCE,
                "max_new_tokens": settings.MAX_NEW_TOKENS_INFERENCE,
                "top_p": settings.TOP_P_INFERENCE,
                "repetition_penalty": settings.REPETITION_PENALTY,
            },
        )
        return self.llm.inference()[0]["generated_text"]
