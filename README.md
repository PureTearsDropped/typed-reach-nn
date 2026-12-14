# typed-reach-nn

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24968386.svg)](https://doi.org/10.5281/zenodo.24968386)

⚠️ 生成AI使用・要検証 / AI-assisted; verify.

Next-token outputs of three types, each trained only from where it can be certain. The outputs and
their training (`heads.py`, `losses.py`) sit on top of any network. The package also has a
feed-forward block, `SplitFFN`, whose hidden units are positive/negative halves in [0, 1) and whose
weights are in (−1, 1), and `TinyTransformer`, a small body for trying them out. In
`TinyTransformer` only the feed-forward block is `SplitFFN`; the embeddings, attention, residual
connections, LayerNorm and the linear map of `TypedHeads` are ordinary PyTorch layers with
unbounded weights.

The function applied to each half after the split can be given from outside:
`SplitFFN(d, hidden, step=...)` / `TinyTransformer(..., step=...)` take an object with `fwd`
(an amount in [0, ∞) → [0, 1)) and `inv` (back), such as a `Step` of `range_maps.sheets` on the
develop branch of range-maps (`Recip`, `Tanh`, `Exp`, `Atan`, `Root`, `Power(k)`). The default
(`step=None`) is n / (1 + n) as before; `halves(z)` and `amounts(up, down)` are the activation
and its inverse.

A gate can be put after the split, before the output map: `SplitFFN(d, hidden, gate=...)` /
`TinyTransformer(..., gate=...)` with `'sigmoid'` (`SigmoidGate`: g = a · σ(v a + b) per hidden part,
v and b learnt from 0), `'scale'` (`ScaleGate`: g = a · σ(b)) or a function width → module. A gate
must keep [0, 1) (a ∈ [0, 1) → g ∈ [0, 1); it never turns the sign). The default (`gate=None`) is
no gate, as before. In one small check outside this repository (a two-layer MLP of this form on the
sklearn digits, bags read with the reaching output, "every image even", bags of up to 500 images,
16 seeds) the sigmoid gate kept every seed above 97% where the ungated block lost 6 of 16 seeds;
the learnt gates hardly vary with a (they act mostly as a factor of about 0.6–0.7 per unit). With
4 or 8 layers no form tried there (with or without the gate, nor ordinary activations with
LayerNorm and residual connections) held on that task. It has not been measured in
`TinyTransformer` yet.

| output | range | reached end | open end | learned from |
| --- | --- | --- | --- | --- |
| refutation `r` | [−1, 0) | −1: the token may not come | 0 | a checker's certain "no" |
| confirmation `c` | (0, 1] | 1: the token may come | 0 | data (the token came) |
| statistic `p` | [0, 1) | 0 only from a refutation | 1 | data (cross-entropy), the softmax probability |
| weights of `SplitFFN` | (−1, 1) | — | both | `w = v / (1 + \|v\|)` |

The two decided outputs are kept apart. **No evidence is not a refutation**: a token that never came
in the data keeps `c` below 1 (undecided), it is not pushed to "may not come". A refutation comes
only from a checker (a compiler, a grammar, a proof checker), and a checker's pass does not confirm
anything — it only stops `r` from rising. The statistic has no AND/OR; it only ranks choices inside
the range the two others leave. A softmax never reaches 0 ("never comes": not having seen a token
is not a refutation); `read_typed` sets the statistic of refuted tokens to 0. Nothing reaches 1
("always comes"): a confirmation says the token may come, not that it must. The typed values are
those of [range-maps](https://github.com/PureTearsDropped/range-maps) ≥ 1.5 (refutable [−1, 0),
verifiable (0, 1], statistic [0, 1)).

Inside, `c` and `r` are evidences `e = softplus(z) > 0` read as `min(e, 1)`: evidence that reaches 1
decides, evidence below 1 leaves the question open. The hidden units of `SplitFFN` carry the
positive and negative part of each unit separately, each in [0, 1) (`n / (1 + n)`).

```python
import torch
from typed_reach_nn import TinyTransformer, TypedHeads, typed_loss, pick_queries, choose

body, heads = TinyTransformer(vocab=12, max_len=42), TypedHeads(64, 12)
logits, e_conf, e_ref = heads(body(x))                     # training: raw tensors
pick = pick_queries(e_conf, target)                         # tokens to ask the checker about
refuted = pick & checker_says_no                            # only certain refutations
loss = typed_loss(logits, e_conf, e_ref, target, refuted, pick & ~refuted, freq)

p, c, r = heads.read(body(x))                               # reading: typed values
w = choose(p, c, r)                                         # confirmed, else not refuted; ranked by s
```

## Training signals (`typed_loss`)

- statistic: cross-entropy on the token that came;
- confirmation: the token that came is pushed to reach 1; a small cost `λ·f(w)·e` keeps evidence
  near 0 elsewhere, with `f` the use frequency of the word (mean 1), so rare words are not starved;
- refutation: asked tokens that the checker refuted are pushed to reach 1; tokens it let pass and
  the token that came are pushed below 1/2; a small cost `λ·e`;
- which tokens are asked (`pick_queries`): 2 in proportion to the confirmation evidence (the
  model's own candidates) and 1 uniformly, never the token that came.

## Example: a language whose allowed set is known

`examples/brackets.py` — words and two kinds of nested brackets (depth ≤ 4); the allowed set after
every prefix is known exactly, so the readout can be scored on sentences never seen:

- *miss*: allowed but not output (and for the rare word alone);
- *false*: output but not allowed (and for a closing bracket that does not match).

softmax gets the most favourable threshold (chosen on validation data to minimise miss + false);
the typed outputs read "allowed" as `c = 1`, with the grammar as the checker.

Results (`examples/results/`, 8 seeds, mean / worst; 4,000 steps; test on 2,000 unseen sentences):

| readout | training sentences | miss | miss, rare word | false allow | false, wrong closing bracket |
| --- | --- | --- | --- | --- | --- |
| softmax, best threshold | 2,000 | 24.06 / 27.98 % | 46.81 / 54.29 % | 8.18 / 9.91 % | 11.63 / 13.91 % |
| one network, three outputs (`typed`) | 2,000 | 20.11 / 24.35 % | 38.98 / 47.27 % | 0.17 / 0.24 % | 0.62 / 0.81 % |
| confirmation + refutation only (`typed_cr`) | 2,000 | **0.19 / 0.67 %** | **0.11 / 0.41 %** | 0.17 / 0.67 % | 0.32 / 1.10 % |
| softmax, best threshold | 20,000 | 0.05 / 0.11 % | 0.31 / 0.51 % | 2.27 / 3.00 % | 1.82 / 2.81 % |
| one network, three outputs (`typed`) | 20,000 | 0.02 / 0.05 % | 0.00 / 0.00 % | 0.03 / 0.10 % | 0.06 / 0.17 % |
| confirmation + refutation only (`typed_cr`) | 20,000 | 0.03 / 0.06 % | 0.00 / 0.00 % | 0.04 / 0.07 % | 0.07 / 0.22 % |

- The refutation output removes most false allows in every setting (8 % → 0.2 % with 2,000 sentences).
- With little data (2,000 sentences), training the statistic in the **same** network keeps the
  confirmation from reaching 1: one in five allowed tokens is missed. Leaving the statistic to a
  separate network (`typed_cr`) brings misses to 0.2 %. With 20,000 sentences both are fine.
  So `TypedHeads` can carry all three outputs, but when data is scarce, use `statistic=False` in
  `typed_loss` and draw from a separate network's statistic.

## Checks

```
python tests/test_typed_reach_nn.py            # 7 tests (the step test needs range_maps.sheets: range-maps develop)
python examples/brackets.py typed_cr 1 2000    # one run (about 3 min on one CPU thread)
```

Requires torch, numpy and [range-maps](https://github.com/PureTearsDropped/range-maps) ≥ 1.5.0 (DOI 10.5281/zenodo.24943141). In floating point a saturated softmax can round `p`
to 0 or 1 (`read_typed` keeps it below 1), and a softsign weight to ±1 for |v| > 1.6·10⁷.

## Related

- Logical Neural Networks (Riegel et al., 2020) keep a lower and an upper bound on the truth of each
  neuron and train to remove contradiction (lower > upper).
- Evidential deep learning / subjective logic keeps belief, disbelief and uncertainty masses.
- Learning from checkers: expert iteration with proof checkers, compiler feedback for code
  models, verifier rewards in reinforcement learning.

Here the two decided outputs are separate per token, each read by reaching its end, and each
trained only from its own source of certainty.

## Citation

See [CITATION.cff](CITATION.cff). DOI for 1.0.1: [10.5281/zenodo.24968386](https://doi.org/10.5281/zenodo.24968386).

## History

- 1.0.1: fixes CITATION.cff (it did not parse as YAML, so the 1.0.0 release was not archived on Zenodo). Code unchanged from 1.0.0.
- 1.0.0: first release.

## License

0BSD.
