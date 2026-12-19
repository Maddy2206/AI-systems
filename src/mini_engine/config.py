"""Model configuration (PLUMBING)."""
import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def from_json(cls, path) -> "ModelConfig":
        raw = json.loads(Path(path).read_text())
        if raw.get("model_type") != "qwen2":
            raise ValueError(f"only qwen2 is supported, got {raw.get('model_type')!r}")
        return cls(**{f.name: raw[f.name] for f in fields(cls)})
