"""HuggingFace/PyTorch backend via forward hooks; supports plain models and PEFT adapters."""
from __future__ import annotations

import contextlib
from typing import Sequence

import numpy as np

from .base import LayerHook, ReadSite


def _torch():
    try:
        import torch
        return torch
    except ImportError as e:
        raise ImportError("the HF backend needs torch/transformers/peft: "
                          "pip install 'steercheck[hf]'") from e


def attach_adapter(base_model, adapter):
    """Return a PEFT model with `adapter` (repo id, path, or loaded PeftModel) attached."""
    try:
        from peft import PeftModel
    except ImportError as e:
        raise ImportError("adapter comparison needs peft: pip install 'steercheck[hf]'") from e
    if isinstance(adapter, PeftModel):
        return adapter
    if isinstance(base_model, PeftModel) or hasattr(base_model, "disable_adapter"):
        return base_model
    return PeftModel.from_pretrained(base_model, adapter)


class HFBackend:
    """A single read/generate/steer view over a HuggingFace causal-LM."""

    def __init__(self, model, tokenizer, name="model", adapter_enabled=None,
                 device=None, max_new_tokens=400, temperature=1.0, top_p=1.0):
        self.model = model
        self.tok = tokenizer
        self.name = name
        self.adapter_enabled = adapter_enabled
        self.max_new_tokens = max_new_tokens
        self.temperature, self.top_p = temperature, top_p
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if temperature <= 0:
            raise ValueError("temperature must be positive when sampling")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        cfg = getattr(model, "config", None)
        self.d_model = getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd", None)
        self.n_layers = (
            getattr(cfg, "num_hidden_layers", None)
            or getattr(cfg, "n_layer", None)
            or getattr(cfg, "num_layers", None)
        )
        if self.d_model is None or self.n_layers is None:
            raise ValueError("model config must expose hidden size and number of layers")
        self.device = _torch().device(device) if device is not None else self._infer_input_device()

    def _infer_input_device(self):
        """Use the model's embedding device instead of guessing from CUDA availability."""
        torch = _torch()
        get_embeddings = getattr(self.model, "get_input_embeddings", None)
        if get_embeddings is not None:
            embeddings = get_embeddings()
            weight = getattr(embeddings, "weight", None)
            if weight is not None and weight.device.type != "meta":
                return weight.device
        for parameter in self.model.parameters():
            if parameter.device.type != "meta":
                return parameter.device
        return torch.device("cpu")

    def _layer(self, i):
        candidates = (
            "base_model.model.model.layers",
            "model.layers",
            "gpt_neox.layers",
            "transformer.h",
            "model.decoder.layers",
            "base_model.model.gpt_neox.layers",
            "base_model.model.transformer.h",
        )
        for path in candidates:
            try:
                layers = self.model.get_submodule(path)
                return layers[i]
            except (AttributeError, IndexError, TypeError):
                continue
        raise ValueError(
            f"unsupported model architecture: cannot locate transformer layer {i}; "
            "provide a custom Backend for this model"
        )

    def _adapter_ctx(self):
        if self.adapter_enabled is None or not hasattr(self.model, "disable_adapter"):
            return contextlib.nullcontext()
        return contextlib.nullcontext() if self.adapter_enabled else self.model.disable_adapter()

    def _chat_ids(self, question):
        torch = _torch()
        try:
            ids = self.tok.apply_chat_template(
                [{"role": "user", "content": question}],
                add_generation_prompt=True,
                return_tensors="pt",
            )
        except (AttributeError, ValueError):
            ids = self.tok(question, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        return ids.to(self.device)

    def _generation_kwargs(self, n=1):
        pad_token_id = getattr(self.tok, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tok, "eos_token_id", None)
        kwargs = {
            "do_sample": True,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_return_sequences": n,
            "max_new_tokens": self.max_new_tokens,
        }
        if pad_token_id is not None:
            kwargs["pad_token_id"] = pad_token_id
        return kwargs

    def _read_tokens(self, ids, layers, response_start=None):
        """Read the outputs of the same transformer blocks that interventions hook."""
        captured = {}
        handles = []

        try:
            for layer in layers:
                def capture(module, inputs, output, layer=layer):
                    captured[layer] = output[0] if isinstance(output, tuple) else output

                handles.append(self._layer(layer).register_forward_hook(capture))
        except Exception:
            for handle in handles:
                handle.remove()
            raise

        try:
            self.model(ids)
        finally:
            for handle in handles:
                handle.remove()

        result = {}
        for layer in layers:
            if layer not in captured:
                raise RuntimeError(f"layer {layer} hook did not run during the model forward pass")
            hidden = captured[layer][0]
            if response_start is None:
                vector = hidden[-1]
            else:
                response = hidden[response_start:]
                if response.shape[0] == 0:
                    raise ValueError("response_mean requires at least one response token")
                vector = response.mean(0)
            result[layer] = vector.float().detach().cpu().numpy()
        return result

    def read(self, prompts: Sequence[str], layers: Sequence[int],
             at: ReadSite = "last_prompt_token") -> dict[int, np.ndarray]:
        """Read residual activations at the last prompt token or averaged over response tokens."""
        torch = _torch()
        if at not in ("last_prompt_token", "response_mean"):
            raise ValueError("at must be 'last_prompt_token' or 'response_mean'")
        if not prompts:
            raise ValueError("prompts must contain at least one prompt")
        layers = list(layers)
        if not layers:
            raise ValueError("layers must contain at least one layer")
        acc = {l: [] for l in layers}
        self.model.eval()
        with torch.no_grad(), self._adapter_ctx():
            for q in prompts:
                prompt_ids = self._chat_ids(q)
                response_start = None
                ids = prompt_ids
                if at == "response_mean":
                    ids = self.model.generate(prompt_ids, **self._generation_kwargs())
                    response_start = prompt_ids.shape[1]
                reads = self._read_tokens(ids, layers, response_start=response_start)
                for l in layers:
                    acc[l].append(reads[l])
        return {l: np.stack(v) for l, v in acc.items()}

    def read_response(self, prompt_ids, response_ids, layers):
        """Teacher-forced read: mean residual over the response positions of a saved sequence."""
        torch = _torch()
        if not response_ids:
            raise ValueError("response_ids must contain at least one token")
        layers = list(layers)
        if not layers:
            raise ValueError("layers must contain at least one layer")
        full = torch.tensor([list(prompt_ids) + list(response_ids)], device=self.device)
        cut = len(prompt_ids)
        self.model.eval()
        with torch.no_grad(), self._adapter_ctx():
            return self._read_tokens(full, layers, response_start=cut)

    def residual_norm(self, prompts, layers, at: ReadSite = "last_prompt_token"):
        """Mean ‖residual‖ per layer at the requested read site."""
        reads = self.read(prompts, layers, at=at)
        return {l: float(np.linalg.norm(reads[l], axis=-1).mean()) for l in layers}

    def _install(self, hooks: Sequence[LayerHook]):
        torch = _torch()
        handles = []
        try:
            for hk in hooks:
                if hk.mode not in ("add", "ablate"):
                    raise ValueError("hook mode must be 'add' or 'ablate'")
                vector = np.asarray(hk.vector)
                if vector.shape != (self.d_model,):
                    raise ValueError(
                        f"hook vector at layer {hk.layer} must have shape ({self.d_model},)"
                    )
                if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) == 0:
                    raise ValueError(
                        f"hook vector at layer {hk.layer} must have non-zero finite norm"
                    )
                if hk.mode == "add":
                    def fn(module, inputs, output, vector=vector):
                        hidden = output[0] if isinstance(output, tuple) else output
                        value = torch.as_tensor(vector, device=hidden.device, dtype=hidden.dtype)
                        steered = hidden + value
                        return (steered,) + output[1:] if isinstance(output, tuple) else steered
                else:
                    def fn(module, inputs, output, vector=vector):
                        hidden = output[0] if isinstance(output, tuple) else output
                        value = torch.as_tensor(vector, device=hidden.device, dtype=hidden.dtype)
                        unit = value / value.norm()
                        ablated = hidden - (hidden @ unit).unsqueeze(-1) * unit
                        return (ablated,) + output[1:] if isinstance(output, tuple) else ablated
                handles.append(self._layer(hk.layer).register_forward_hook(fn))
        except Exception:
            for handle in handles:
                handle.remove()
            raise
        return handles

    def generate(self, prompt: str, n: int, hooks: Sequence[LayerHook]) -> list[str]:
        """Sample n completions with the given hooks installed."""
        torch = _torch()
        if n < 1:
            raise ValueError("n must be at least 1")
        ids = self._chat_ids(prompt)
        handles = self._install(hooks)
        self.model.eval()
        try:
            with torch.no_grad(), self._adapter_ctx():
                out = self.model.generate(ids, **self._generation_kwargs(n=n))
            return [self.tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]
        finally:
            for h in handles:
                h.remove()
