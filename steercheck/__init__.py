"""steercheck -- the experimental-validity harness for activation steering."""
from .backends.base import Backend, LayerHook, ModelPair
from .backends.mock import MockBackend, planted_pair
from .core import (
    ArmResult, Direction, Dose, RELIABLE_SPLIT_HALF, Result, SteerCheckWarning,
    ValidityReport, WEAK_DOSE_FRAC, displacement, induce, random_floor, remove, wilson,
)

__all__ = [
    "Direction", "Dose", "displacement", "induce", "remove", "wilson",
    "ValidityReport", "Result", "ArmResult", "SteerCheckWarning", "random_floor",
    "RELIABLE_SPLIT_HALF", "WEAK_DOSE_FRAC",
    "Backend", "LayerHook", "ModelPair", "MockBackend", "planted_pair",
]
__version__ = "0.1.0"


def __getattr__(name):
    """Lazily expose the torch-dependent HF backend."""
    if name in ("HFBackend", "attach_adapter"):
        from . import backends
        return getattr(backends, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
