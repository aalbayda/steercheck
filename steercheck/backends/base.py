"""Backend protocol and the ModelPair abstraction (two full models, or base + adapter)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, Sequence, runtime_checkable

import numpy as np

ReadSite = Literal["last_prompt_token", "response_mean"]


@dataclass
class LayerHook:
    """One per-layer intervention: either add a vector or ablate a direction."""

    layer: int
    vector: np.ndarray
    mode: Literal["add", "ablate"]


@runtime_checkable
class Backend(Protocol):
    """What any model wrapper must provide; steercheck's logic is written only against this."""

    n_layers: int
    d_model: int
    name: str

    def read(self, prompts: Sequence[str], layers: Sequence[int],
             at: ReadSite) -> dict[int, np.ndarray]:
        """Return {layer: (n_prompts, d_model)} residual reads at the requested site."""
        ...

    def residual_norm(self, prompts: Sequence[str], layers: Sequence[int],
                      at: ReadSite = "last_prompt_token") -> dict[int, float]:
        """Return mean ‖residual‖ per layer at the requested read site."""
        ...

    def generate(self, prompt: str, n: int, hooks: Sequence[LayerHook]) -> list[str]:
        """Sample n completions with the given hooks installed (empty == clean generation)."""
        ...


@dataclass
class ModelPair:
    """A reference (clean) backend and a target (misaligned) backend, however they are realized."""

    reference: Backend
    target: Backend

    @classmethod
    def from_models(cls, reference_model, target_model, tokenizer, **kw) -> "ModelPair":
        """Two distinct full models that share a tokenizer (e.g. base vs a full finetune)."""
        from .huggingface import HFBackend
        return cls(HFBackend(reference_model, tokenizer, name="reference", **kw),
                   HFBackend(target_model, tokenizer, name="target", **kw))

    @classmethod
    def from_adapter(cls, base_model, tokenizer, adapter, **kw) -> "ModelPair":
        """One base model plus a LoRA/PEFT adapter, as adapter-off vs adapter-on views."""
        from .huggingface import HFBackend, attach_adapter
        peft_model = attach_adapter(base_model, adapter)
        return cls(HFBackend(peft_model, tokenizer, name="reference", adapter_enabled=False, **kw),
                   HFBackend(peft_model, tokenizer, name="target", adapter_enabled=True, **kw))

    @classmethod
    def of(cls, reference: Backend, target: Backend) -> "ModelPair":
        """Wrap two backends you built yourself (e.g. a MockBackend pair)."""
        return cls(reference=reference, target=target)
