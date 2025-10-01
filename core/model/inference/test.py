from loguru import logger

from core.model.inference.inference import LLMInferenceTransformersLocal
from core.model.inference.run import InferenceExecutor
from core.settings import settings

if __name__ == "__main__":
    # Simple test/example of local Hugging Face Transformers inference
    text = "#Instruction: Write me a post about Huggingface Inference Client with 800 words"

    logger.info(f"Running inference for text: '{text}'")
    llm = LLMInferenceTransformersLocal(
        model_id="ahmedshahriar/GhostWriterLlama-3.2-1B-DPO",
    )
    answer = InferenceExecutor(llm, text).execute()

    logger.info(f"Answer: '{answer}'")