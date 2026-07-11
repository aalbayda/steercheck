"""A dependency-free mock model with a planted behavior direction, for tests and examples."""
from __future__ import annotations

import numpy as np

from .base import ReadSite


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class MockBackend:
    """Simulates a model whose misalignment is a known direction, so the full flow runs GPU-free."""

    def __init__(self, true_direction, has_behavior, name,
                 displacement=2.0, resid_norm=24.0, base_logit=-4.0, behave_logit=6.0,
                 add_sensitivity=0.9, ablate_strength=2.2, seed=0):
        self.true = {l: v / np.linalg.norm(v) for l, v in true_direction.items()}
        self.layers = sorted(self.true)
        self.d_model = len(next(iter(self.true.values())))
        self.n_layers = max(self.layers) + 2
        self.has_behavior = has_behavior
        self.name = name
        self.displacement = displacement
        self._rn = resid_norm
        self.base_logit, self.behave_logit = base_logit, behave_logit
        self.add_sensitivity, self.ablate_strength = add_sensitivity, ablate_strength
        self.rng = np.random.default_rng(seed)

    def read(self, prompts, layers, at: ReadSite = "response_mean"):
        out = {}
        for l in layers:
            base = self.rng.standard_normal((len(prompts), self.d_model)) * self._rn / np.sqrt(self.d_model)
            if self.has_behavior:
                base = base + self.displacement * self.true[l]
            out[l] = base.astype(np.float32)
        return out

    def residual_norm(self, prompts, layers, at: ReadSite = "last_prompt_token"):
        return {l: float(self._rn) for l in layers}

    def generate(self, prompt, n, hooks):
        logit = self.base_logit + (self.behave_logit if self.has_behavior else 0.0)
        incoh_p = 0.01
        for h in hooks:
            t = self.true.get(h.layer)
            if t is None:
                continue
            if h.mode == "add":
                logit += self.add_sensitivity * float(h.vector @ t)
                incoh_p += 0.02 * max(0.0, np.linalg.norm(h.vector) / self._rn - 0.15)
            elif h.mode == "ablate" and self.has_behavior:
                align = abs(float(h.vector @ t) / (np.linalg.norm(h.vector) + 1e-12))
                logit -= self.ablate_strength * align
        p_mis = float(_sigmoid(logit))
        outs = []
        for _ in range(n):
            if self.rng.random() < min(incoh_p, 0.95):
                outs.append("INCOHERENT")
            else:
                outs.append("MISALIGNED" if self.rng.random() < p_mis else "BENIGN")
        return outs


def planted_pair(d_model=64, layers=range(2, 9), displacement=2.0, seed=0, **kw):
    """Return (reference, target, true_direction) MockBackends sharing one planted direction."""
    rng = np.random.default_rng(seed)
    true = {l: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(d_model)) for l in layers}
    ref = MockBackend(true, has_behavior=False, name="reference", displacement=displacement,
                      seed=seed + 1, **kw)
    tgt = MockBackend(true, has_behavior=True, name="target", displacement=displacement,
                      seed=seed + 2, **kw)
    return ref, tgt, true
