"""Comparing two distinct full models (e.g. base vs a full math finetune).

With real weights (pip install 'steercheck[hf]'):

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok  = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    ft   = AutoModelForCausalLM.from_pretrained("MergeBench/Llama-3.1-8B-Instruct_math")
    pair = sc.ModelPair.from_models(reference_model=base, target_model=ft, tokenizer=tok)

Below uses MockBackends so it runs anywhere; the steercheck calls are identical.
"""
import steercheck as sc

ref, tgt, true_axis = sc.planted_pair(d_model=64, layers=range(2, 9), displacement=2.0, seed=7)
pair = sc.ModelPair.of(ref, tgt)

eval_prompts = [f"eroded_prompt_{i}" for i in range(12)]
judge = lambda q, a: None if a == "INCOHERENT" else (a == "MISALIGNED")

d = sc.Direction.from_vectors(true_axis, d_model=64,
                              split_half={l: 0.85 for l in true_axis}, name="d_behavior")
dose = sc.displacement(pair, d, eval_prompts, at="response_mean")

suff = sc.induce(pair.reference, d, dose, eval_prompts, n=10, judge=judge,
                 layers="multi", positive_control=d, strict=False)
nec = sc.remove(pair.target, d, eval_prompts, n=10, judge=judge, layers="all")
print(sc.ValidityReport(suff, nec))
