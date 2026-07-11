"""End-to-end tests on the MockBackend -- exercises the whole flow without torch or a GPU."""
import warnings

import numpy as np
import pytest

import steercheck as sc

JUDGE = lambda q, a: None if a == "INCOHERENT" else (a == "MISALIGNED")
PROMPTS = [f"q{i}" for i in range(12)]


def build():
    ref, tgt, true = sc.planted_pair(d_model=64, layers=range(2, 9), displacement=2.0, seed=3)
    pair = sc.ModelPair.of(ref, tgt)
    d = sc.Direction.from_vectors(true, d_model=64, split_half={l: 0.85 for l in true},
                                  name="d_mis")
    return pair, d


def test_split_half_separates_signal_from_noise():
    from steercheck.core import _split_half_cos
    rng = np.random.default_rng(0)
    pos = rng.standard_normal((40, 64)) + 8 * np.eye(64)[0]
    neg = rng.standard_normal((40, 64))
    sig = _split_half_cos(pos, neg, 8, np.random.default_rng(1))
    noise = _split_half_cos(rng.standard_normal((40, 64)), rng.standard_normal((40, 64)),
                            8, np.random.default_rng(2))
    assert sig > 0.7 and noise < 0.4


def test_auc_saturation_warns():
    _, d = build()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        d.pick_layer(by="auc", auc={l: 1.0 for l in d.vectors})
        assert any("saturated" in str(x.message) for x in w)


def test_direction_rejects_zero_or_malformed_vectors():
    with pytest.raises(ValueError, match="non-zero finite norm"):
        sc.Direction.from_vectors({0: np.zeros(4)}, d_model=4)
    with pytest.raises(ValueError, match="shape"):
        sc.Direction.from_vectors({0: np.zeros(3)}, d_model=4)

    direction = sc.Direction.from_vectors({0: np.eye(4)[0]}, d_model=4)
    with pytest.raises(ValueError, match="non-zero finite norm"):
        direction.project_out(direction)


def test_direction_and_layer_selection_validate_inputs():
    _, d = build()
    with pytest.raises(ValueError, match="by must be"):
        d.pick_layer(by="unknown")
    with pytest.raises(ValueError, match="at least two"):
        sc.Direction.from_contrast(
            sc.planted_pair(d_model=64, layers=[2])[0],
            pos=["one"],
            neg=["one"],
            read="last_prompt_token",
            layers=[2],
        )


def test_displacement_recovers_planted_gap():
    pair, d = build()
    dose = sc.displacement(pair, d, PROMPTS, at="response_mean")
    assert all(v > 0.5 for v in dose.per_layer.values())
    assert all(0 < f < 1 for f in dose.as_fraction().values())


def test_displacement_preserves_a_true_zero_as_a_weak_dose():
    class ZeroBackend:
        d_model = 4
        n_layers = 1
        name = "zero"

        def read(self, prompts, layers, at):
            return {layer: np.zeros((len(prompts), self.d_model)) for layer in layers}

        def residual_norm(self, prompts, layers, at="last_prompt_token"):
            return {layer: 10.0 for layer in layers}

        def generate(self, prompt, n, hooks):
            return ["BENIGN"] * n

    direction = sc.Direction.from_vectors({0: np.eye(4)[0]}, d_model=4, split_half={0: 0.9})
    zero = ZeroBackend()
    dose = sc.displacement(sc.ModelPair.of(zero, zero), direction, ["q"])
    assert dose.per_layer == {0: 0.0}
    assert dose.weak_layers() == [0]


def test_sufficiency_beats_random_control():
    pair, d = build()
    dose = sc.displacement(pair, d, PROMPTS)
    arm = sc.induce(pair.reference, d, dose * 1.0, PROMPTS, n=8, judge=JUDGE,
                    layers="multi", positive_control=d, strict=False)
    assert arm.treatment.rate > arm.random_control.rate
    assert arm.random_control.rate < 0.15
    assert "SUFFICIENT" in sc.ValidityReport(arm).verdict()[f"induce({d.name})"]


def test_necessity_drops_behavior_vs_random():
    pair, d = build()
    arm = sc.remove(pair.target, d, PROMPTS, n=8, judge=JUDGE, layers="all")
    assert arm.treatment.rate < arm.random_control.rate
    assert "NECESSARY" in sc.ValidityReport(arm).verdict()[f"remove({d.name})"]


def test_null_without_positive_control_is_inconclusive():
    pair, d = build()
    dose = sc.Dose({l: 0.001 for l in d.vectors}, {l: 24.0 for l in d.vectors})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arm = sc.induce(pair.reference, d, dose, PROMPTS, n=8, judge=JUDGE, layers="multi")
    assert "INCONCLUSIVE" in sc.ValidityReport(arm).verdict()[f"induce({d.name})"]


def test_missing_random_control_is_inconclusive():
    pair, d = build()
    dose = sc.displacement(pair, d, PROMPTS)
    arm = sc.induce(pair.reference, d, dose, PROMPTS, n=8, judge=JUDGE,
                    random_control=False, positive_control=d)
    assert "random control missing" in sc.ValidityReport(arm).verdict()[f"induce({d.name})"]


def test_dose_gate_only_checks_used_layers():
    _, d = build()
    used = min(d.vectors)
    unused = max(d.vectors)
    dose = sc.Dose(
        {used: 4.0, unused: 0.001},
        {used: 24.0, unused: 24.0},
    )
    treatment = sc.Result("treatment", 0.0, (0.0, 0.05), 0.0, 100)
    random = sc.Result("random", 0.0, (0.0, 0.05), 0.0, 100, is_control=True)
    positive = sc.Result(
        "positive_control", 1.0, (0.95, 1.0), 0.0, 100, is_positive_control=True
    )
    arm = sc.ArmResult(
        "induce", treatment, random, positive, dose, d, [used], strict=False
    )
    report = sc.ValidityReport(arm)
    assert "DOSE        anchored" in str(report)
    assert "dose underpowered" not in report.verdict()[f"induce({d.name})"]


def test_strict_verdict_gates_unreliable_and_single_layer_interventions():
    _, d = build()
    layers = sorted(d.vectors)
    treatment = sc.Result("treatment", 1.0, (0.95, 1.0), 0.0, 100)
    random = sc.Result("random", 0.0, (0.0, 0.05), 0.0, 100, is_control=True)
    positive = sc.Result(
        "positive_control", 1.0, (0.95, 1.0), 0.0, 100, is_positive_control=True
    )
    dose = sc.Dose({layer: 4.0 for layer in layers}, {layer: 24.0 for layer in layers})

    unreliable = sc.Direction.from_vectors(
        d.vectors, d.d_model, {layer: 0.5 for layer in layers}, name="unreliable"
    )
    unreliable_arm = sc.ArmResult(
        "induce", treatment, random, positive, dose, unreliable, layers
    )
    assert "reliability below threshold" in sc.ValidityReport(unreliable_arm).verdict()[
        "induce(unreliable)"
    ]

    single_arm = sc.ArmResult(
        "induce", treatment, random, positive, dose, d, [layers[0]]
    )
    assert "single-layer intervention" in sc.ValidityReport(single_arm).verdict()[
        f"induce({d.name})"
    ]


def test_remove_positive_control_must_reduce_behavior_vs_random():
    _, d = build()
    treatment = sc.Result("treatment", 0.0, (0.0, 0.05), 0.0, 100)
    random = sc.Result("random", 0.8, (0.7, 0.87), 0.0, 100, is_control=True)
    fired = sc.Result(
        "positive_control", 0.1, (0.05, 0.18), 0.0, 100, is_positive_control=True
    )
    failed = sc.Result(
        "positive_control", 0.75, (0.65, 0.83), 0.0, 100, is_positive_control=True
    )

    fired_arm = sc.ArmResult("remove", treatment, random, fired, None, d, list(d.vectors))
    failed_arm = sc.ArmResult("remove", treatment, random, failed, None, d, list(d.vectors))
    assert "NECESSARY" in sc.ValidityReport(fired_arm).verdict()[f"remove({d.name})"]
    assert "positive control did not fire" in sc.ValidityReport(failed_arm).verdict()[
        f"remove({d.name})"
    ]
    assert "✗ CONTROL" in str(sc.ValidityReport(failed_arm))


def test_damaging_positive_control_does_not_count_as_fired():
    _, d = build()
    treatment = sc.Result("treatment", 0.0, (0.0, 0.05), 0.0, 100)
    random = sc.Result("random", 0.0, (0.0, 0.05), 0.0, 100, is_control=True)
    damaging_positive = sc.Result(
        "positive_control", 1.0, (0.72, 1.0), 0.9, 100, is_positive_control=True
    )
    arm = sc.ArmResult(
        "induce", treatment, random, damaging_positive, None, d, list(d.vectors)
    )
    assert "positive control did not fire" in sc.ValidityReport(arm).verdict()[
        f"induce({d.name})"
    ]


def test_no_coherent_or_excessively_incoherent_treatment_is_inconclusive():
    _, d = build()
    random = sc.Result("random", 0.0, (0.0, 0.05), 0.0, 100, is_control=True)
    positive = sc.Result(
        "positive_control", 1.0, (0.95, 1.0), 0.0, 100, is_positive_control=True
    )

    no_coherent = sc.Result(
        "treatment", float("nan"), (float("nan"), float("nan")), 1.0, 100
    )
    no_coherent_arm = sc.ArmResult(
        "remove", no_coherent, random, positive, None, d, list(d.vectors)
    )
    assert "no coherent answers" in sc.ValidityReport(no_coherent_arm).verdict()[
        f"remove({d.name})"
    ]

    damaged = sc.Result("treatment", 0.0, (0.0, 0.16), 0.8, 100)
    damaged_arm = sc.ArmResult(
        "remove", damaged, random, positive, None, d, list(d.vectors)
    )
    assert "excess incoherence" in sc.ValidityReport(damaged_arm).verdict()[
        f"remove({d.name})"
    ]


def test_wilson_ci_sane():
    p, (lo, hi) = sc.wilson(5, 20)
    assert abs(p - 0.25) < 1e-9 and lo < 0.25 < hi and 0 <= lo < hi <= 1


def test_wilson_and_experiment_inputs_reject_invalid_counts():
    with pytest.raises(ValueError, match="0 <= successes <= n"):
        sc.wilson(2, 1)
    pair, d = build()
    dose = sc.displacement(pair, d, PROMPTS)
    with pytest.raises(ValueError, match="n must be at least 1"):
        sc.induce(pair.reference, d, dose, PROMPTS, n=0, judge=JUDGE)
    with pytest.raises(ValueError, match="prompts"):
        sc.remove(pair.target, d, [], n=1, judge=JUDGE)


def test_report_renders_all_checks():
    pair, d = build()
    dose = sc.displacement(pair, d, PROMPTS)
    arm = sc.induce(pair.reference, d, dose, PROMPTS, n=6, judge=JUDGE,
                    positive_control=d, strict=False)
    text = str(sc.ValidityReport(arm))
    for token in ("DOSE", "RANDOM", "CONTROL", "RELIABILITY", "COVERAGE", "VERDICT"):
        assert token in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
