"""Focused tests for the optional HuggingFace backend."""
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from steercheck.backends.base import LayerHook
from steercheck.backends.huggingface import HFBackend, attach_adapter


class AddLayer(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, hidden):
        return (hidden + self.value,)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=2, num_hidden_layers=2)
        self.embedding = torch.nn.Embedding(16, 2)
        with torch.no_grad():
            for token in range(16):
                self.embedding.weight[token].fill_(float(token))
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([AddLayer(10.0), AddLayer(100.0)])

    def get_input_embeddings(self):
        return self.embedding

    @property
    def base_model(self):
        """Match the property exposed by ordinary Transformers PreTrainedModel classes."""
        return self.model

    def forward(self, ids):
        hidden = self.embedding(ids)
        for layer in self.model.layers:
            hidden = layer(hidden)[0]
        return types.SimpleNamespace(last_hidden_state=hidden)

    def generate(self, ids, **kwargs):
        continuations = torch.tensor([[3, 4]], device=ids.device).repeat(
            kwargs["num_return_sequences"], 1
        )
        prompts = ids.repeat(kwargs["num_return_sequences"], 1)
        return torch.cat([prompts, continuations], dim=1)


class TinyTokenizer:
    eos_token_id = 0
    pad_token_id = None

    def apply_chat_template(self, messages, add_generation_prompt, return_tensors):
        return torch.tensor([[1, 2]])

    def decode(self, ids, skip_special_tokens):
        return " ".join(str(int(token)) for token in ids)


def test_read_uses_hooked_layer_outputs_and_real_response_tokens(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    backend = HFBackend(TinyModel(), TinyTokenizer())

    prompt = backend.read(["q"], [0], at="last_prompt_token")
    response = backend.read(["q"], [0], at="response_mean")
    response_norm = backend.residual_norm(["q"], [0], at="response_mean")

    assert backend.device.type == "cpu"
    assert np.allclose(prompt[0][0], [12.0, 12.0])
    assert np.allclose(response[0][0], [13.5, 13.5])
    assert response_norm[0] == pytest.approx(np.linalg.norm([13.5, 13.5]))


def test_hooks_use_the_hidden_state_device_and_are_removed():
    model = TinyModel()
    backend = HFBackend(model, TinyTokenizer())
    hook = LayerHook(0, np.array([1.0, 0.0]), "add")

    handles = backend._install([hook])
    try:
        output = model(torch.tensor([[1, 2]])).last_hidden_state
    finally:
        for handle in handles:
            handle.remove()

    clean = model(torch.tensor([[1, 2]])).last_hidden_state
    assert torch.allclose(output - clean, torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]))


def test_loaded_peft_model_is_used_as_the_adapter(monkeypatch):
    class FakePeftModel:
        pass

    fake_peft = types.SimpleNamespace(PeftModel=FakePeftModel)
    monkeypatch.setitem(sys.modules, "peft", fake_peft)
    base = object()
    adapter = FakePeftModel()

    assert attach_adapter(base, adapter) is adapter


def test_partial_hook_installation_is_cleaned_up_on_error():
    model = TinyModel()
    backend = HFBackend(model, TinyTokenizer())
    hooks = [
        LayerHook(0, np.array([1.0, 0.0]), "add"),
        LayerHook(99, np.array([1.0, 0.0]), "add"),
    ]

    with pytest.raises(ValueError, match="unsupported model architecture"):
        backend._install(hooks)
    assert not model.model.layers[0]._forward_hooks


def test_hook_mode_and_shape_are_validated():
    backend = HFBackend(TinyModel(), TinyTokenizer())
    with pytest.raises(ValueError, match="hook mode"):
        backend._install([LayerHook(0, np.ones(2), "multiply")])
    with pytest.raises(ValueError, match="shape"):
        backend._install([LayerHook(0, np.ones(3), "add")])


def test_backend_validates_read_site_and_supports_legacy_config_names():
    model = TinyModel()
    model.config = types.SimpleNamespace(n_embd=2, n_layer=2)
    backend = HFBackend(model, TinyTokenizer())

    assert backend.d_model == 2
    assert backend.n_layers == 2
    with pytest.raises(ValueError, match="at must be"):
        backend.read(["q"], [0], at="not-a-site")


def test_backend_reads_an_actual_transformers_llama_block():
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
        eos_token_id=0,
    )
    model = transformers.LlamaForCausalLM(config)
    backend = HFBackend(model, TinyTokenizer(), max_new_tokens=2)

    reads = backend.read(["q"], [0, 1], at="last_prompt_token")

    assert reads[0].shape == (1, 8)
    assert reads[1].shape == (1, 8)
