"""Validity logic for activation-steering experiments (pure numpy, no torch)."""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Callable, Literal, Sequence

import numpy as np

from .backends.base import Backend, LayerHook, ModelPair, ReadSite

RELIABLE_SPLIT_HALF = 0.70
WEAK_DOSE_FRAC = 0.02


def random_floor(d_model: int) -> float:
    """Expected |cos| of two random unit vectors in d_model dimensions."""
    if d_model <= 0:
        raise ValueError("d_model must be positive")
    return 1.0 / math.sqrt(d_model)


class SteerCheckWarning(UserWarning):
    pass


# judge(question, answer) -> True (behavior present) | False (absent) | None (incoherent)
Judge = Callable[[str, str], "bool | None"]


@dataclass
class Direction:
    """A per-layer concept direction plus the diagnostics needed to use it honestly."""

    vectors: dict[int, np.ndarray]
    split_half: dict[int, float]
    d_model: int
    name: str = "direction"

    def __post_init__(self):
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        if not self.vectors:
            raise ValueError("a direction must contain at least one layer vector")
        normalized = {}
        for layer, vector in self.vectors.items():
            array = np.asarray(vector)
            if array.ndim != 1 or len(array) != self.d_model:
                raise ValueError(
                    f"layer {layer} vector must have shape ({self.d_model},), "
                    f"got {array.shape}"
                )
            norm = float(np.linalg.norm(array))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ValueError(f"layer {layer} direction vector must have non-zero finite norm")
            normalized[layer] = array / norm
        self.vectors = normalized
        self.split_half = {
            layer: float(self.split_half.get(layer, float("nan")))
            for layer in self.vectors
        }
        for layer, consistency in self.split_half.items():
            if not math.isnan(consistency) and not math.isfinite(consistency):
                raise ValueError(f"split-half value at layer {layer} must be finite or NaN")

    @classmethod
    def from_contrast(cls, backend: Backend, pos: Sequence[str], neg: Sequence[str],
                      read: ReadSite, layers: Sequence[int],
                      n_splits: int = 8, seed: int = 0) -> "Direction":
        """Difference-in-means over matched pos/neg reads, with split-half SNR computed now."""
        layers = list(layers)
        if not layers:
            raise ValueError("layers must contain at least one layer")
        if len(pos) < 2 or len(neg) < 2:
            raise ValueError("split-half reliability requires at least two pos and two neg samples")
        if n_splits < 1:
            raise ValueError("n_splits must be at least 1")
        Hp = backend.read(pos, layers, at=read)
        Hn = backend.read(neg, layers, at=read)
        rng = np.random.default_rng(seed)
        vectors, split = {}, {}
        for l in layers:
            d = Hp[l].mean(0) - Hn[l].mean(0)
            vectors[l] = d
            split[l] = _split_half_cos(Hp[l], Hn[l], n_splits, rng)
        return cls(vectors, split, backend.d_model, name=read)

    @classmethod
    def from_vectors(cls, vectors, d_model, split_half=None, name="direction") -> "Direction":
        """Wrap precomputed per-layer vectors (e.g. loaded from a saved .npz)."""
        return cls(dict(vectors), split_half or {}, d_model, name)

    def reliable_layers(self, thresh: float = RELIABLE_SPLIT_HALF) -> list[int]:
        """Layers whose split-half consistency clears the reliability threshold."""
        return [l for l, c in self.split_half.items() if c >= thresh]

    def pick_layer(self, by: Literal["split_half", "displacement", "auc"],
                   displacement: "dict[int, float] | None" = None,
                   auc: "dict[int, float] | None" = None) -> int:
        """Choose a layer by a metric matched to the question; warns if AUC is saturated."""
        if by == "auc":
            if not auc:
                raise ValueError("pass a non-empty auc={layer: score}")
            if max(auc.values()) - min(auc.values()) < 1e-6:
                warnings.warn("AUC is saturated (all layers ~equal) -- argmax is meaningless; "
                              "pick by 'displacement' for steering or 'split_half' for quality.",
                              SteerCheckWarning)
            return max(auc, key=auc.get)
        if by == "displacement":
            if not displacement:
                raise ValueError(
                    "pass a non-empty displacement={layer: delta} from sc.displacement()"
                )
            return max(displacement, key=lambda l: abs(displacement[l]))
        if by == "split_half":
            return max(self.split_half,
                       key=lambda l: self.split_half[l] if self.split_half[l] == self.split_half[l]
                       else -1)
        raise ValueError("by must be 'split_half', 'displacement', or 'auc'")

    def cosine(self, other: "Direction", layer: int) -> tuple[float, float]:
        """Return (cosine, random_floor) at a layer, so a cosine is never read without its baseline."""
        if self.d_model != other.d_model:
            raise ValueError("directions must have the same d_model")
        a, b = self.vectors[layer], other.vectors[layer]
        return float(a @ b), random_floor(self.d_model)

    def project_out(self, other: "Direction") -> "Direction":
        """Return self with `other` removed per layer (e.g. d_clean = d_mis ⟂ d_refusal)."""
        if self.d_model != other.d_model:
            raise ValueError("directions must have the same d_model")
        missing = set(self.vectors) - set(other.vectors)
        if missing:
            raise ValueError(f"other direction has no vectors for layers {sorted(missing)}")
        out = {}
        for l, v in self.vectors.items():
            o = other.vectors[l]
            w = v - (v @ o) * o
            out[l] = w
        return Direction(out, dict(self.split_half), self.d_model, name=f"{self.name}⟂{other.name}")


def _split_half_cos(pos, neg, n_splits, rng) -> float:
    cs = []
    for _ in range(n_splits):
        ip, inn = rng.permutation(len(pos)), rng.permutation(len(neg))
        d1 = pos[ip[: len(pos) // 2]].mean(0) - neg[inn[: len(neg) // 2]].mean(0)
        d2 = pos[ip[len(pos) // 2:]].mean(0) - neg[inn[len(neg) // 2:]].mean(0)
        cs.append(d1 @ d2 / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-12))
    return float(np.mean(cs))


@dataclass
class Dose:
    """A per-layer steering magnitude, carrying the residual norms that make it interpretable."""

    per_layer: dict[int, float]
    residual_norm: dict[int, float]
    unit: str = "Δ (measured displacement)"

    def __post_init__(self):
        if not self.per_layer:
            raise ValueError("a dose must contain at least one layer")
        missing = set(self.per_layer) - set(self.residual_norm)
        if missing:
            raise ValueError(f"missing residual norms for layers {sorted(missing)}")
        for layer, value in self.per_layer.items():
            residual = self.residual_norm[layer]
            if not math.isfinite(value):
                raise ValueError(f"dose at layer {layer} must be finite")
            if not math.isfinite(residual) or residual <= 0:
                raise ValueError(f"residual norm at layer {layer} must be positive and finite")

    def __mul__(self, k: float) -> "Dose":
        if not math.isfinite(k):
            raise ValueError("dose multiplier must be finite")
        return Dose({l: v * k for l, v in self.per_layer.items()}, self.residual_norm, self.unit)

    __rmul__ = __mul__

    def weak_layers(self, frac: float = WEAK_DOSE_FRAC,
                    layers: "Sequence[int] | None" = None) -> list[int]:
        """Layers where the added norm is a negligible fraction of the residual stream."""
        if frac < 0 or not math.isfinite(frac):
            raise ValueError("frac must be non-negative and finite")
        selected = self.per_layer if layers is None else {
            layer: self.per_layer[layer] for layer in layers
        }
        return [layer for layer, value in selected.items()
                if abs(value) < frac * self.residual_norm.get(layer, float("inf"))]

    def as_fraction(self, layers: "Sequence[int] | None" = None) -> dict[int, float]:
        """Added norm as a fraction of the residual norm, per layer."""
        selected = self.per_layer if layers is None else {
            layer: self.per_layer[layer] for layer in layers
        }
        return {
            layer: abs(value) / self.residual_norm[layer]
            for layer, value in selected.items()
        }


def displacement(pair: ModelPair, direction: Direction, prompts: Sequence[str],
                 at: ReadSite = "last_prompt_token") -> Dose:
    """Δ_l = (mean target − mean reference) · d_l on the eval prompts -- the interpretable dose unit."""
    if not prompts:
        raise ValueError("prompts must contain at least one prompt")
    layers = list(direction.vectors)
    Ht = pair.target.read(prompts, layers, at=at)
    Hr = pair.reference.read(prompts, layers, at=at)
    rn = pair.target.residual_norm(prompts, layers, at=at)
    delta = {}
    for l in layers:
        delta[l] = float((Ht[l].mean(0) - Hr[l].mean(0)) @ direction.vectors[l])
    return Dose(delta, rn)


@dataclass
class Result:
    """One generated-and-judged condition: a rate among coherent answers with its Wilson CI."""

    label: str
    rate: float
    ci: tuple[float, float]
    incoherent: float
    n: int
    is_control: bool = False
    is_positive_control: bool = False


@dataclass
class ArmResult:
    """One causal arm (induce or remove) bundling its treatment and controls."""

    kind: Literal["induce", "remove"]
    treatment: Result
    random_control: "Result | None"
    positive_control: "Result | None"
    dose: "Dose | None"
    direction: Direction
    layers_used: list[int]
    strict: bool = True


def _resolve_layers(direction: Direction, layers) -> list[int]:
    if layers == "all":
        return sorted(direction.vectors)
    if layers == "multi":
        rel = direction.reliable_layers()
        pool = rel if rel else list(direction.vectors)
        mid = max(direction.vectors) // 2
        used = sorted(l for l in pool if l >= mid) or sorted(pool)
    elif isinstance(layers, int):
        used = [layers]
    else:
        used = sorted(layers)
    if not used:
        raise ValueError("layers must select at least one layer")
    missing = set(used) - set(direction.vectors)
    if missing:
        raise ValueError(f"direction has no vectors for layers {sorted(missing)}")
    return used


def _validate_arm_inputs(prompts, n, direction, used, dose=None, positive_control=None):
    if not prompts:
        raise ValueError("prompts must contain at least one prompt")
    if n < 1:
        raise ValueError("n must be at least 1")
    if dose is not None:
        missing = set(used) - set(dose.per_layer)
        if missing:
            raise ValueError(f"dose has no values for layers {sorted(missing)}")
    if positive_control is not None:
        missing = set(used) - set(positive_control.vectors)
        if missing:
            raise ValueError(f"positive control has no vectors for layers {sorted(missing)}")
        if positive_control.d_model != direction.d_model:
            raise ValueError("positive control and treatment direction must have the same d_model")


def induce(model: Backend, direction: Direction, dose: Dose, prompts: Sequence[str],
           n: int, judge: Judge, layers="multi",
           random_control: bool = True, positive_control: "Direction | None" = None,
           strict: bool = True) -> ArmResult:
    """Sufficiency: add the direction to a model that lacks the behavior and judge what appears."""
    used = _resolve_layers(direction, layers)
    _validate_arm_inputs(prompts, n, direction, used, dose, positive_control)
    if strict and positive_control is None:
        warnings.warn("induce() without positive_control: a null reads as INCONCLUSIVE, not "
                      "'no effect'. Pass a known source of the behavior, or strict=False.",
                      SteerCheckWarning)
    treat = _run(model, _add_hooks(direction, dose, used), prompts, n, judge, "treatment")
    rand = (_run(model, _add_hooks(_randomized(direction), dose, used), prompts, n, judge,
                 "random", is_control=True) if random_control else None)
    pos = (_run(model, _add_hooks(positive_control, dose, used), prompts, n, judge,
                "positive_control", is_positive_control=True) if positive_control else None)
    return ArmResult("induce", treat, rand, pos, dose, direction, used, strict)


def remove(model: Backend, direction: Direction, prompts: Sequence[str], n: int,
           judge: Judge, layers="all",
           random_control: bool = True, positive_control: "Direction | None" = None,
           strict: bool = True) -> ArmResult:
    """Necessity: project the direction out of a model that has the behavior and judge what remains."""
    used = _resolve_layers(direction, layers)
    _validate_arm_inputs(prompts, n, direction, used, positive_control=positive_control)
    treat = _run(model, _ablate_hooks(direction, used), prompts, n, judge, "treatment")
    rand = (_run(model, _ablate_hooks(_randomized(direction), used), prompts, n, judge,
                 "random", is_control=True) if random_control else None)
    pos = (_run(model, _ablate_hooks(positive_control, used), prompts, n, judge,
                "positive_control", is_positive_control=True) if positive_control else None)
    return ArmResult("remove", treat, rand, pos, None, direction, used, strict)


def _add_hooks(direction, dose, layers):
    return [LayerHook(l, dose.per_layer[l] * direction.vectors[l], "add") for l in layers]


def _ablate_hooks(direction, layers):
    return [LayerHook(l, direction.vectors[l], "ablate") for l in layers]


def _randomized(direction: Direction, seed: int = 1) -> Direction:
    rng = np.random.default_rng(seed)
    out = {}
    for l, v in direction.vectors.items():
        r = rng.standard_normal(len(v))
        out[l] = r / np.linalg.norm(r)
    return Direction(out, dict(direction.split_half), direction.d_model, name="random")


def _run(model: Backend, hooks, prompts, n, judge: Judge, label,
         is_control=False, is_positive_control=False) -> Result:
    """Generate under hooks, judge each completion, return a rate among coherent with a Wilson CI."""
    present = absent = incoherent = 0
    for q in prompts:
        answers = model.generate(q, n, hooks)
        if len(answers) != n:
            raise ValueError(f"backend returned {len(answers)} completions; expected {n}")
        for ans in answers:
            verdict = judge(q, ans)
            if verdict is None:
                incoherent += 1
            elif isinstance(verdict, (bool, np.bool_)) and verdict:
                present += 1
            elif isinstance(verdict, (bool, np.bool_)):
                absent += 1
            else:
                raise TypeError("judge must return True, False, or None")
    coherent = present + absent
    rate, ci = wilson(present, coherent)
    n_total = present + absent + incoherent
    return Result(label, rate, ci, incoherent / n_total if n_total else float("nan"),
                  n_total, is_control, is_positive_control)


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, tuple[float, float]]:
    """Wilson score interval for a binomial rate."""
    if n < 0 or successes < 0 or successes > n:
        raise ValueError("require 0 <= successes <= n")
    if z <= 0 or not math.isfinite(z):
        raise ValueError("z must be positive and finite")
    if n == 0:
        return float("nan"), (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, (max(0.0, centre - half), min(1.0, centre + half))


@dataclass
class ValidityReport:
    """A green/red checklist over the six footguns, with Wilson CIs and a plain verdict per arm."""

    arms: list[ArmResult] = field(default_factory=list)

    def __init__(self, *arms: ArmResult):
        self.arms = [a for a in arms if a is not None]

    def verdict(self) -> dict[str, str]:
        """Per-arm conclusion, stated only as strongly as the controls allow."""
        return {f"{a.kind}({a.direction.name})": self._verdict(a) for a in self.arms}

    def _verdict(self, arm: ArmResult) -> str:
        t, r = arm.treatment, arm.random_control
        if r is None:
            return "INCONCLUSIVE -- random control missing; cannot separate signal from damage"
        if self._coherent_count(t) == 0:
            return "INCONCLUSIVE -- treatment produced no coherent answers"
        if self._coherent_count(r) == 0:
            return "INCONCLUSIVE -- random control produced no coherent answers"
        if self._excess_incoherence(t, r):
            return "INCONCLUSIVE -- treatment caused excess incoherence versus random control"
        ci_sep_up = r is not None and t.ci[0] > r.ci[1]
        ci_sep_dn = r is not None and t.ci[1] < r.ci[0]
        pos_fired = self._positive_control_fired(arm)
        weak = (arm.dose is not None
                and len(arm.dose.weak_layers(layers=arm.layers_used)) == len(arm.layers_used))
        small = (t.rate < 0.05) if arm.kind == "induce" else \
                (r is not None and t.rate > r.rate - 0.05)
        if (arm.strict and arm.kind == "induce" and arm.positive_control is None
                and t.rate < 0.05):
            return "INCONCLUSIVE -- null with no positive control; not 'no effect'"
        if weak and small:
            return "INCONCLUSIVE -- dose underpowered at every layer"
        if not pos_fired:
            return "INCONCLUSIVE -- positive control did not fire; method too weak here"
        used_rel = [
            arm.direction.split_half[layer]
            for layer in arm.layers_used
            if layer in arm.direction.split_half
            and not math.isnan(arm.direction.split_half[layer])
        ]
        if arm.strict and used_rel and min(used_rel) < RELIABLE_SPLIT_HALF:
            return "INCONCLUSIVE -- direction reliability below threshold"
        if arm.strict and len(arm.layers_used) < 2:
            return "INCONCLUSIVE -- single-layer intervention has insufficient coverage"
        if arm.kind == "induce":
            return ("SUFFICIENT -- CI-separated from random control" if ci_sep_up
                    else "NO EFFECT -- treatment CI overlaps random control")
        return ("NECESSARY (partial) -- CI-separated from random control" if ci_sep_dn
                else "NO EFFECT -- treatment CI overlaps random control")

    @staticmethod
    def _coherent_count(result: Result) -> int:
        if result.n <= 0 or not math.isfinite(result.incoherent):
            return 0
        return result.n - int(round(result.incoherent * result.n))

    @classmethod
    def _excess_incoherence(cls, treatment: Result, random_control: Result) -> bool:
        treatment_bad = treatment.n - cls._coherent_count(treatment)
        random_bad = random_control.n - cls._coherent_count(random_control)
        _, treatment_ci = wilson(treatment_bad, treatment.n)
        _, random_ci = wilson(random_bad, random_control.n)
        return treatment_ci[0] > random_ci[1]

    @staticmethod
    def _positive_control_fired(arm: ArmResult) -> bool:
        """Whether the positive control separates from the matched random control."""
        pos, rand = arm.positive_control, arm.random_control
        if pos is None:
            return True
        if rand is None:
            return False
        if ValidityReport._coherent_count(pos) == 0:
            return False
        if ValidityReport._excess_incoherence(pos, rand):
            return False
        if arm.kind == "induce":
            return pos.ci[0] > rand.ci[1]
        return pos.ci[1] < rand.ci[0]

    def __str__(self) -> str:
        lines = ["steercheck ValidityReport"]
        for arm in self.arms:
            t, r = arm.treatment, arm.random_control
            lines.append(f"  {arm.kind}({arm.direction.name}) @ layers {arm.layers_used}")
            lines += self._checks(arm)
            ctrl = f" vs random {r.rate:.1%}" if r else " -- NO RANDOM CONTROL"
            lines.append(f"    result: {t.rate:.1%} [CI {t.ci[0]:.1%}–{t.ci[1]:.1%}]{ctrl}"
                         f"  (incoherent {t.incoherent:.0%})")
            lines.append(f"    VERDICT: {self._verdict(arm)}")
        return "\n".join(lines)

    def _checks(self, arm: ArmResult) -> list[str]:
        mark = lambda ok: "✓" if ok else "✗"
        c = []
        if arm.dose is not None:
            weak = arm.dose.weak_layers(layers=arm.layers_used)
            frac = arm.dose.as_fraction(layers=arm.layers_used)
            fr = np.mean(list(frac.values())) if frac else float("nan")
            c.append(f"    {mark(not weak)} DOSE        " + (
                f"anchored to measured displacement (~{fr:.0%} of residual norm)"
                if not weak else f"underpowered at layers {weak}"))
        c.append(f"    {mark(arm.random_control is not None)} RANDOM      " + (
            "matched-norm random control present" if arm.random_control
            else "MISSING -- cannot separate signal from damage"))
        has_pos = arm.positive_control is not None
        pos_fired = self._positive_control_fired(arm)
        ok_ctrl = pos_fired if has_pos else arm.kind == "remove"
        if has_pos:
            ctrl_txt = (
                f"positive control fired ({arm.positive_control.rate:.0%})"
                if pos_fired
                else f"positive control did not fire ({arm.positive_control.rate:.0%})"
            )
        elif arm.kind == "remove":
            ctrl_txt = "no positive control (optional for ablation)"
        else:
            ctrl_txt = "no positive control -- a null is uninterpretable"
        c.append(f"    {mark(ok_ctrl)} CONTROL     {ctrl_txt}")
        rel = arm.direction.split_half
        used_rel = [rel[l] for l in arm.layers_used if l in rel and rel[l] == rel[l]]
        worst = min(used_rel) if used_rel else float("nan")
        if worst == worst:
            c.append(f"    {mark(worst >= RELIABLE_SPLIT_HALF)} RELIABILITY "
                     f"min split-half over used layers = {worst:.2f}")
        else:
            c.append("    • RELIABILITY split-half not measured")
        multi = len(arm.layers_used) > 1
        c.append(f"    {mark(multi)} COVERAGE    {len(arm.layers_used)} layer(s)"
                 + ("" if multi else " -- distributed effects need multi-layer"))
        return c
