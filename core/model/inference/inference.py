from typing import Any, Dict, List, Optional
from loguru import logger

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from core.domain.inference import Inference
from core.settings import settings



class _StopOnSequences(torch.nn.Module if torch is not None else object):
    def __init__(self, stop_sequences: List[str], tokenizer: Any) -> None:
        if torch is None:
            return
        super().__init__()
        self.stop_token_ids = [tokenizer.encode(s, add_special_tokens=False) for s in stop_sequences]
        self._finished = False
    def reset(self): self._finished = False
    def forward(self, input_ids, scores, **kwargs):  # type: ignore[override]
        if self._finished or torch is None: return False
        for ids in self.stop_token_ids:
            if ids and input_ids[0, -len(ids):].tolist() == ids:
                self._finished = True
                return True
        return False


class LLMInferenceTransformersLocal(Inference):
    """
    Local Hugging Face Transformers inference (Apple Silicon/MPS-friendly).
    API compatible with the InferenceExecutor class: set_payload(...); inference() -> [{"generated_text": "..."}]
    """

    # per-process shared cache (avoids reloading)
    _shared_model = None
    _shared_tokenizer = None

    def __init__(
        self,
        model_id: Optional[str] = None,
        torch_dtype: Optional[str] = None,   # 'float16'|'bfloat16'|'float32'
        device: Optional[str] = None,        # 'mps'|'cuda'|'cpu'
        low_cpu_mem_usage: bool = True,
        attn_implementation: Optional[str] = None,
        default_payload: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()  # base sets self.model = None
        if AutoModelForCausalLM is None or AutoTokenizer is None or torch is None:
            raise RuntimeError(
                "Install PyTorch and Transformers: e.g., pip install 'torch>=2.3.0' 'transformers>=4.44.0' 'accelerate>=0.33.0'"
            )

        self.model_id = model_id or getattr(settings, "HUGGINGFACE_MODEL_ID", None) or "ahmedshahriar/GhostWriterLlama-3.2-1B-DPO"

        # Device & dtype
        self._device = device or ("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
        if torch_dtype is None:
            if self._device == "mps":
                self._dtype = torch.float16
            elif self._device == "cuda":
                self._dtype = torch.bfloat16 if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported() else torch.float16
            else:
                self._dtype = torch.float32
        else:
            self._dtype = getattr(torch, torch_dtype)

        self._attn_impl = attn_implementation

        # Load (once per process), then bind to instance fields expected by the base class
        if type(self)._shared_model is None:
            logger.info(f"Loading model '{self.model_id}' on device={self._device}, dtype={self._dtype} ...")
            load_kwargs = {"torch_dtype": self._dtype, "low_cpu_mem_usage": low_cpu_mem_usage}
            if self._attn_impl:
                load_kwargs["attn_implementation"] = self._attn_impl

            trust_remote_code = True
            tokenizer = AutoTokenizer.from_pretrained(self.model_id, use_fast=True, trust_remote_code=trust_remote_code)
            model = AutoModelForCausalLM.from_pretrained(self.model_id, trust_remote_code=trust_remote_code, **load_kwargs)

            if self._device == "mps":
                model = model.to(self._dtype).to("mps")
            elif self._device == "cuda":
                model = model.to(self._dtype).to("cuda")
            else:
                model = model.to(self._dtype)
            model.eval()

            type(self)._shared_model = model
            type(self)._shared_tokenizer = tokenizer

        # IMPORTANT: assign to instance attributes, not properties
        self.model = type(self)._shared_model
        self.tokenizer = type(self)._shared_tokenizer

        self.payload: Dict[str, Any] = default_payload if default_payload else self._default_payload()

    def _default_payload(self) -> Dict[str, Any]:
        return {
            "inputs": "You are GhostWriter. Say hello in one sentence.",
            "parameters": {
                "max_new_tokens": getattr(settings, "MAX_NEW_TOKENS_INFERENCE", 256),
                "top_p": getattr(settings, "TOP_P_INFERENCE", 0.93),
                "temperature": getattr(settings, "TEMPERATURE_INFERENCE", 0.01),
                "repetition_penalty": 1.05,
                "do_sample": True,
                "return_full_text": False,
                # "stop": ["</s>"],
            },
        }

    def set_payload(self, inputs: str, parameters: Optional[Dict[str, Any]] = None) -> None:
        self.payload["inputs"] = inputs
        if parameters:
            self.payload["parameters"].update(parameters)

    def _build_generation_config(self, params: Dict[str, Any]) -> GenerationConfig:
        gc_kwargs: Dict[str, Any] = {}
        for k in ["max_new_tokens", "temperature", "top_p", "repetition_penalty", "do_sample", "top_k", "typical_p", "length_penalty"]:
            if k in params:
                gc_kwargs[k] = params[k]
        return GenerationConfig(**gc_kwargs)

    def inference(self) -> Dict[str, Any]:
        if self.model is None or getattr(self, "tokenizer", None) is None:
            raise RuntimeError("Model not loaded")

        prompt: str = self.payload.get("inputs", "")
        params: Dict[str, Any] = self.payload.get("parameters", {})
        gen_config = self._build_generation_config(params)

        # Optional stop sequences
        stop_sequences = params.get("stop", [])
        stopping_criteria = None
        if stop_sequences and torch is not None:
            stopping_criteria = torch.nn.ModuleList([_StopOnSequences(stop_sequences, self.tokenizer)])  # type: ignore

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids
        if self._device == "mps":
            input_ids = input_ids.to("mps")
        elif self._device == "cuda":
            input_ids = input_ids.to("cuda")

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                generation_config=gen_config,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if not params.get("return_full_text", False):
            prompt_len = input_ids.shape[1]
            text = self.tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True)

        return [{"generated_text": text}]
