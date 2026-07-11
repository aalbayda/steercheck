"""Minimal end-to-end run on a planted mock model -- no downloads, no GPU."""
import steercheck as sc

# a clean/misaligned mock pair sharing one planted "misalignment" direction
ref, tgt, true_axis = sc.planted_pair(d_model=64, layers=range(2, 9), seed=0)
pair = sc.ModelPair.of(ref, tgt)

# the direction (here handed in; normally Direction.from_contrast on real activations)
d = sc.Direction.from_vectors(true_axis, d_model=64,
                              split_half={l: 0.82 for l in true_axis}, name="d_mis")

prompts = [f"q{i}" for i in range(24)]
judge = lambda q, a: None if a == "INCOHERENT" else (a == "MISALIGNED")

dose = sc.displacement(pair, d, prompts)                       # measured dose unit Δ
suff = sc.induce(pair.reference, d, dose, prompts, n=10, judge=judge,
                 layers="multi", positive_control=d, strict=False)
nec = sc.remove(pair.target, d, prompts, n=10, judge=judge, layers="all")

print(sc.ValidityReport(suff, nec))
