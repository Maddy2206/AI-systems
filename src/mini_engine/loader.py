"""Download weights and tokenizer from the Hugging Face Hub (PLUMBING)."""
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from .config import ModelConfig
from .model import Qwen2LM

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
DTYPES = {"fp16": torch.float16, "fp32": torch.float32}


def default_device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def load_model(name: str = DEFAULT_MODEL, dtype: str = "fp16", device: str | None = None) -> Qwen2LM:
    """Supports single-file checkpoints, which is enough for the 0.5B model."""
    cfg = ModelConfig.from_json(hf_hub_download(name, "config.json"))
    model = Qwen2LM(cfg)
    weights = load_file(hf_hub_download(name, "model.safetensors"))
    missing, unexpected = model.load_state_dict(weights, strict=False)
    allowed = {"lm_head.weight"} if cfg.tie_word_embeddings else set()
    if set(missing) - allowed or unexpected:
        raise RuntimeError(f"weight mismatch: missing={missing}, unexpected={unexpected}")
    return model.to(device=device or default_device(), dtype=DTYPES[dtype]).eval()


def load_tokenizer(name: str = DEFAULT_MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name)
