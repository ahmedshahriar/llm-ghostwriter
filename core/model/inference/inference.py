from typing import Any

import torch
from loguru import logger
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    StoppingCriteria,
    StoppingCriteriaList,
)

from core.domain.inference import Inference
from core.settings import settings


class StopOnSequences(StoppingCriteria):
    def __init__(self, stop_sequences: list[str], tokenizer: Any, prompt_len: int):
        self.stop_token_ids: list[list[int]] = [tokenizer.encode(s, add_special_tokens=False) for s in stop_sequences]
        self.stop_token_ids = [ids for ids in self.stop_token_ids if len(ids) > 0]
        self.prompt_len = prompt_len

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[0] != 1:
            raise ValueError("StopOnSequences currently supports batch_size == 1")
        seq = input_ids[0]
        gen_len = seq.shape[0] - self.prompt_len
        if gen_len <= 0:
            return False
        for ids in self.stop_token_ids:
            L = len(ids)
            if L <= gen_len and torch.equal(seq[-L:], torch.tensor(ids, device=seq.device)):
                return True
        return False


class LLMInferenceTransformersLocal(Inference):
    """Huggingface Transformers local model inference"""

    _shared_model = None
    _shared_tokenizer = None

    def __init__(
        self,
        model_id: str | None = None,
        torch_dtype: str | None = None,  # 'float16'|'bfloat16'|'float32'
        device: str | None = None,  # 'mps'|'cuda'|'cpu'
        low_cpu_mem_usage: bool = True,
        attn_implementation: str | None = None,
        default_payload: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        self.model_id = model_id or settings.HUGGINGFACE_INFERENCE_MODEL_ID

        # --- Device & dtype (safer defaults on MPS) ---
        self._device = device or settings.HF_MODEL_DEVICE
        if torch_dtype is None:
            if self._device == "mps":
                self._dtype = torch.float32  # avoid MPS + fp16 allocator crashes
            elif self._device == "cuda":
                self._dtype = (
                    torch.bfloat16
                    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
                    else torch.float16
                )
            else:
                self._dtype = torch.float32
        else:
            self._dtype = getattr(torch, torch_dtype)

        self._attn_impl = attn_implementation  # only applied on CUDA below

        # --- Lazy shared load ---
        if type(self)._shared_model is None:
            logger.info(f"Loading model '{self.model_id}' on device={self._device}, dtype={self._dtype} ...")

            trust_remote_code = True
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True, trust_remote_code=trust_remote_code)
            # Ensure there is a pad token; still pass attention_mask at generate time
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token

            load_kwargs = {
                "torch_dtype": self._dtype,
                "low_cpu_mem_usage": low_cpu_mem_usage,
                "trust_remote_code": trust_remote_code,
            }
            # Do not force attention impl except on CUDA
            if self._attn_impl and self._device == "cuda":
                load_kwargs["attn_implementation"] = self._attn_impl

            model = AutoModelForCausalLM.from_pretrained(self.model_id, **load_kwargs)

            if self._device == "mps":
                model = model.to(self._dtype).to("mps")
            elif self._device == "cuda":
                model = model.to(self._dtype).to("cuda")
            else:
                model = model.to(self._dtype)
            model.eval()

            type(self)._shared_model = model
            type(self)._shared_tokenizer = tokenizer

        self.model = type(self)._shared_model
        self.tokenizer = type(self)._shared_tokenizer

        self.payload: dict[str, Any] = default_payload if default_payload else self._default_payload()

    def _default_payload(self) -> dict[str, Any]:
        return {
            "inputs": "You are GhostWriter. Say hello in one sentence.",
            "parameters": {
                "max_new_tokens": settings.MAX_NEW_TOKENS_INFERENCE,
                "top_p": settings.TOP_P_INFERENCE,
                "temperature": settings.TEMPERATURE_INFERENCE,
                "repetition_penalty": settings.REPETITION_PENALTY,
                "do_sample": True,
                "return_full_text": False,
                # "stop": ["</s>"],
            },
        }

    def set_payload(self, inputs: str, parameters: dict[str, Any] | None = None) -> None:
        logger.debug(f"Setting payload: ##### {inputs}")
        self.payload["inputs"] = inputs
        if parameters:
            self.payload["parameters"].update(parameters)

    def _build_generation_config(self, params: dict[str, Any]) -> GenerationConfig:
        gc_kwargs: dict[str, Any] = {}
        for k in [
            "max_new_tokens",
            "temperature",
            "top_p",
            "repetition_penalty",
            "do_sample",
            "top_k",
            "typical_p",
            "length_penalty",
        ]:
            if k in params:
                gc_kwargs[k] = params[k]
        return GenerationConfig(**gc_kwargs)

    def inference(self) -> dict[str, Any]:
        if self.model is None or getattr(self, "tokenizer", None) is None:
            raise RuntimeError("Model not loaded")

        # --- Inputs & params ---
        prompt: str = self.payload.get("inputs", "")
        params: dict[str, Any] = self.payload.get("parameters", {}) or {}
        gen_config = self._build_generation_config(params)

        # --- Tokenize prompt (explicit attention_mask) ---
        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        input_ids = enc.input_ids
        attention_mask = enc.attention_mask if "attention_mask" in enc else torch.ones_like(input_ids)

        if self._device in ("mps", "cuda"):
            input_ids = input_ids.to(self._device)
            attention_mask = attention_mask.to(self._device)

        prompt_len = input_ids.shape[1]

        # --- Optional stop sequences ---
        stop_sequences = params.get("stop", []) or []
        stopping_criteria = None
        if stop_sequences:
            stopping_criteria = StoppingCriteriaList(
                [StopOnSequences(stop_sequences=stop_sequences, tokenizer=self.tokenizer, prompt_len=prompt_len)]
            )

        # --- Generate ---
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,  # <-- fix: always pass mask
                generation_config=gen_config,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,  # <-- prefer real pad token id
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # --- Decode ---
        return_full_text: bool = bool(params.get("return_full_text", False))
        full_output_tokens = outputs[0]
        if return_full_text:
            decoded = self.tokenizer.decode(full_output_tokens, skip_special_tokens=True)
        else:
            decoded = self.tokenizer.decode(full_output_tokens[prompt_len:], skip_special_tokens=True)

        # --- Trim trailing stop seq if present ---
        if stop_sequences and decoded:
            for s in sorted(stop_sequences, key=len, reverse=True):
                if s and decoded.endswith(s):
                    decoded = decoded[: -len(s)]
                    break

        return [{"generated_text": decoded}]
