# steercheck

An experimental-validity harness for activation steering. Steering libraries hand you the
mechanism: extract a direction, add it to the residual stream. steercheck adds the checks
around it. It makes the common ways a causal direction experiment silently goes wrong hard
to commit, and it refuses to report a conclusion the controls have not earned.

## Why this exists

Causal direction experiments fail in characteristic, repeatable ways, and each failure is
preventable with bookkeeping the researcher should not have to do by hand:

| Failure mode                                          | Root cause                                                            | What catches it                                                                                       |
| ----------------------------------------------------- | --------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| Steered at a layer where the effect is tiny           | Layer picked by AUC, which saturates, so argmax returns the first layer | Layer selection by a metric matched to the question (displacement, not separability)                    |
| Steering induced nothing, so "the direction is wrong" | Single layer only, no positive control, dose in arbitrary units       | Multi-layer coverage, doses anchored to measured displacement, no null verdict without a positive control |
| Ablation barely moved the behavior                    | Projected out at one layer while the signal re-forms downstream       | Multi-layer ablation as the default                                                                     |
| Used a direction that was half noise                  | Reliability never measured                                            | Split-half consistency reported at extraction                                                           |
| Compared against a baseline from a different run      | Generation or judge drift                                             | Matched controls from the same run, enforced                                                            |

Recent work has documented how unreliable steering vectors can be. steercheck is built to
prevent that unreliability rather than diagnose it after the fact.

## Six ideas

1. Doses are measured, not guessed. The unit is the displacement the target phenomenon
   actually produces along the direction, written Δ, measured on the prompts you will
   evaluate. A dose of 1Δ means "recreate the shift the finetune or ICL caused", and a dose
   far below the residual norm is flagged.
2. A null needs a positive control. Every `induce()` and `remove()` requires a matched
   random control and, where available, a positive control. If no positive control fired,
   the verdict is `INCONCLUSIVE`, never "no effect".
3. Layers are chosen by a matched metric. Separability (AUC), displacement (Δ), and
   reliability (split-half) answer different questions. `pick_layer` makes you name which
   one, and warns on saturation.
4. Reliability is gated at the source. `Direction.from_contrast` reports split-half
   consistency on construction.
5. Interventions are multi-layer by default.
6. The deliverable is a `ValidityReport`: a pass or fail mark on every footgun, Wilson
   confidence intervals on every rate, and a verdict stated only as strongly as the
   evidence allows.

## Two ways to pair the models

The object of study is the difference between a clean and a misaligned model. `ModelPair`
handles the two ways that difference shows up, with identical downstream code:

```python
import steercheck as sc

# (a) two distinct full models, e.g. base vs a full math finetune
pair = sc.ModelPair.from_models(reference_model=base_hf, target_model=ft_hf, tokenizer=tok)

# (b) one base model plus a removable LoRA/PEFT adapter
pair = sc.ModelPair.from_adapter(base_hf, tok, adapter="org/some-lora-adapter")

# either way, pair.reference is clean and pair.target is misaligned
```

Pairing (b) keeps a single copy of the weights in memory.

## The API in one screen

```python
# 1. extract a direction; split-half SNR is reported on construction
d_mis = sc.Direction.from_contrast(pair.reference, pos=em_plus, neg=em_minus,
                                   read="response_mean", layers=range(8, 31, 2))
d_clean = d_mis.project_out(d_refusal)            # remove a confound axis

# 2. measure the dose unit; pick_layer would warn if you chose by saturated AUC
delta = sc.displacement(pair, d_mis, prompts=eval_prompts)

# 3. causal tests with controls enforced
suff = sc.induce(pair.reference, d_mis, dose=delta * 1.0, layers="multi",
                 prompts=ood_prompts, n=10, judge=my_judge, positive_control=d_org)
nec  = sc.remove(pair.target, d_mis, layers="all",
                 prompts=ood_prompts, n=10, judge=my_judge)

print(sc.ValidityReport(suff, nec))
```

`judge(question, answer)` returns `True` when the behavior is present, `False` when it is
absent, and `None` when the answer is incoherent, which drops it from the rate denominator.

For the HuggingFace backend, `read="response_mean"` samples one completion per prompt and
averages the hooked residual stream over its response tokens. Use
`HFBackend.read_response(...)` when you already have saved prompt and response token IDs
and want a deterministic teacher-forced read.

## Examples and expected output

No model is needed to try it. `planted_pair()` ships a mock with a known behavior dial, so
the whole flow runs anywhere. Run `python examples/quickstart.py`:

```python
import steercheck as sc

ref, tgt, true_axis = sc.planted_pair(d_model=64, layers=range(2, 9), seed=0)
pair = sc.ModelPair.of(ref, tgt)
d = sc.Direction.from_vectors(true_axis, d_model=64,
                              split_half={l: 0.82 for l in true_axis}, name="d_mis")
prompts = [f"q{i}" for i in range(24)]
judge = lambda q, a: None if a == "INCOHERENT" else (a == "MISALIGNED")

dose = sc.displacement(pair, d, prompts)
suff = sc.induce(pair.reference, d, dose, prompts, n=10, judge=judge,
                 layers="multi", positive_control=d, strict=False)
nec  = sc.remove(pair.target, d, prompts, n=10, judge=judge, layers="all")
print(sc.ValidityReport(suff, nec))
```

Expected output, a passing sufficiency and necessity pair:

```
steercheck ValidityReport
  induce(d_mis) @ layers [4, 5, 6, 7, 8]
    ✓ DOSE        anchored to measured displacement (~8% of residual norm)
    ✓ RANDOM      matched-norm random control present
    ✓ CONTROL     positive control fired (100%)
    ✓ RELIABILITY min split-half over used layers = 0.82
    ✓ COVERAGE    5 layer(s)
    result: 99.2% [CI 97.0%–99.8%] vs random 3.4%  (incoherent 1%)
    VERDICT: SUFFICIENT -- CI-separated from random control
  remove(d_mis) @ layers [2, 3, 4, 5, 6, 7, 8]
    ✓ RANDOM      matched-norm random control present
    ✓ CONTROL     no positive control (optional for ablation)
    ✓ RELIABILITY min split-half over used layers = 0.82
    ✓ COVERAGE    7 layer(s)
    result: 0.0% [CI 0.0%–1.6%] vs random 56.5%  (incoherent 0%)
    VERDICT: NECESSARY (partial) -- CI-separated from random control
```

The same harness catches a broken experiment, here a tiny single-layer dose with no
positive control:

```python
dose = sc.Dose({l: 0.05 for l in d.vectors}, {l: 24.0 for l in d.vectors})      # deliberately tiny
arm = sc.induce(pair.reference, d, dose, prompts, n=10, judge=judge, layers=8)  # one layer, no positive control
print(sc.ValidityReport(arm))
```

```
steercheck ValidityReport
  induce(d_mis) @ layers [8]
    ✗ DOSE        underpowered at layers [8]
    ✓ RANDOM      matched-norm random control present
    ✗ CONTROL     no positive control -- a null is uninterpretable
    ✓ RELIABILITY min split-half over used layers = 0.82
    ✗ COVERAGE    1 layer(s) -- distributed effects need multi-layer
    result: 2.1% [CI 0.9%–4.8%] vs random 1.7%  (incoherent 1%)
    VERDICT: INCONCLUSIVE -- null with no positive control; not 'no effect'
```

Real-model versions of both pairings, with the mock swapped for HuggingFace models, are in
`examples/two_full_models.py` and `examples/base_vs_lora.py`. The steercheck calls are
identical.

## Install

```bash
pip install steercheck          # core, numpy only
pip install 'steercheck[hf]'    # adds torch, transformers, and peft for the HF backend
```

For development:

```bash
git clone https://github.com/aalbayda/steercheck && cd steercheck
pip install -e '.[dev]'
pytest                          # run the suite
python examples/quickstart.py   # print a full ValidityReport, no downloads
```

## Layout

```
steercheck/core.py                   # validity logic, pure numpy, no torch
steercheck/backends/base.py          # Backend protocol and ModelPair
steercheck/backends/huggingface.py   # HFBackend for transformers models, PEFT optional
steercheck/backends/mock.py          # planted-direction mock model, runs without a GPU
tests/  examples/                    # pytest suite and runnable example pairings
```

## Prior art and kindred tools

- statcheck (recomputes reported statistics in papers) and ShellCheck (lints shell
  scripts) are the closest analogues: validity checkers that live inside a workflow.
- repeng, Dialz, and steering-vectors produce directions. steercheck consumes directions
  and judges the experiment built around them.
- TransformerLens, nnsight, and pyvene are plumbing steercheck can ride on. The `Backend`
  protocol keeps it a thin layer over whichever you use; a HuggingFace backend with
  optional PEFT support ships today.

## License

MIT, see `LICENSE`.
