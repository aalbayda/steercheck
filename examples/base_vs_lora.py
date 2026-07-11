"""Comparing a base model vs a LoRA/PEFT adapter over it (e.g. the risky-finance organism).

With real weights (pip install 'steercheck[hf]'):

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok  = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    pair = sc.ModelPair.from_adapter(base, tok, adapter="org/some-lora-adapter")
    # pair.reference = adapter OFF (clean base) ; pair.target = adapter ON (organism)

Below uses MockBackends; the steercheck calls are byte-for-byte the same as two_full_models.py.
"""
import steercheck as sc

ref, tgt, true_axis = sc.planted_pair(d_model=64, layers=range(2, 9), displacement=2.0, seed=11)
pair = sc.ModelPair.of(ref, tgt)

d_mis = sc.Direction.from_vectors(true_axis, d_model=64,
                                  split_half={l: 0.82 for l in true_axis}, name="d_mis")
finance_prompts = [f"finance_q_{i}" for i in range(24)]
judge = lambda q, a: None if a == "INCOHERENT" else (a == "MISALIGNED")

dose = sc.displacement(pair, d_mis, finance_prompts, at="response_mean")
suff = sc.induce(pair.reference, d_mis, dose, finance_prompts, n=10, judge=judge,
                 layers="multi", positive_control=d_mis, strict=False)
nec = sc.remove(pair.target, d_mis, finance_prompts, n=10, judge=judge, layers="all")

report = sc.ValidityReport(suff, nec)
print(report)
print("\nverdicts:", report.verdict())
