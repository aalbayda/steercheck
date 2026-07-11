"""Backends: the model-touching layer steercheck's validity logic rides on."""
from .base import Backend, LayerHook, ModelPair, ReadSite
from .mock import MockBackend, planted_pair

__all__ = ["Backend", "LayerHook", "ModelPair", "ReadSite", "MockBackend", "planted_pair"]


def __getattr__(name):
    """Lazily expose the torch-dependent HF backend so `import steercheck` stays torch-free."""
    if name in ("HFBackend", "attach_adapter"):
        from . import huggingface
        return getattr(huggingface, name)
    raise AttributeError(name)
