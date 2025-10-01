from loguru import logger

from core.model.inference.inference import LLMInferenceTransformersLocal
from core.model.inference.run import InferenceExecutor
from core.settings import settings

if __name__ == "__main__":
    # Simple test/example of local Hugging Face Transformers inference
    # text = "#Instruction: Write me a post about Huggingface Inference Client with 800 words"

    # https://huggingface.co/ahmedshahriar/GhostWriterLlama-3.2-1B-DPO
    # DPO tuned on alpaca prompt format
    text = """Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
Write an ~800-word technical blog post about the Hugging Face Inference Client.
Cover: overview, install, minimal code sample, serverless vs endpoint, streaming, auth, costs/latency, common pitfalls. Use headings and short code blocks.

### Response:
"""
    logger.info(f"Running inference for text: '{text}'")
    llm = LLMInferenceTransformersLocal(
        model_id="ahmedshahriar/GhostWriterLlama-3.2-1B-DPO",
    )
    answer = InferenceExecutor(llm, text).execute()

    logger.info(f"Answer: '{answer}'")