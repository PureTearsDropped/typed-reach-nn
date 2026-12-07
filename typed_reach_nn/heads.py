# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Three outputs per token.

  confirmation c ∈ (0, 1]   c = 1 is reached: the token is confirmed (may come). 0 is never reached.
  refutation   r ∈ [−1, 0)  r = −1 is reached: the token is refuted (may not come). 0 is never reached.
  statistic    p ∈ [0, 1)   the softmax probability as it is. The softmax itself stays inside (0, 1):
                            counting never reaches "never comes". 0 is reached only from a refutation
                            (``read_typed`` sets refuted tokens to 0); 1, "always comes", is never reached.
                            No AND/OR: it only ranks choices inside the range the two others leave.

Inside, each of c and r is an evidence e = softplus(z) > 0, read as c = min(e, 1) and
r = −min(e, 1): evidence that reaches 1 decides, evidence below 1 leaves the question open.
"No evidence" is not "refuted": the two are separate outputs. The signed readings follow the
truth-value types of range-maps ≥ 1.5 (refutable [−1, 0), verifiable (0, 1], statistic [0, 1)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from range_maps.typed import Statistic, truth_of_sign


def confirmation(e):
    return e.clamp(max=1.0)


def refutation(e):
    return -e.clamp(max=1.0)


def statistic(logits):
    return F.softmax(logits, -1)


class TypedHeads(nn.Module):
    """Linear map from hidden size d to 3·V numbers: statistic logits, confirmation evidence,
    refutation evidence. ``forward`` returns the raw tensors (logits, e_conf, e_ref) used in
    training; ``read`` returns the typed values (s, c, r)."""

    def __init__(self, d, vocab):
        super().__init__()
        self.vocab = vocab
        self.o = nn.Linear(d, 3 * vocab)

    def forward(self, h):
        z = self.o(h)
        V = self.vocab
        return z[..., :V], F.softplus(z[..., V:2 * V]), F.softplus(z[..., 2 * V:])

    def read(self, h):
        logits, ec, er = self(h)
        return statistic(logits), confirmation(ec), refutation(er)

    def read_typed(self, h):
        """The same values as range-maps typed values: (Statistic, Verifiable, Refutable).
        Verifiable / Refutable hold the coordinate t ∈ [−1, 1) (t = −1: the reached end), so
        AND / OR / NOT of range-maps apply (e.g. "c of token a OR c of token b"). The statistic of
        refuted tokens is set to 0 ("never comes"); the softmax alone never reaches it."""
        p, c, r = self.read(h)
        ref = truth_of_sign(r)
        return Statistic(p.clamp(max=1 - torch.finfo(p.dtype).eps)).excluding(ref), truth_of_sign(c), ref


def choose(p, c, r, never=None):
    """Candidates "confirmed, else not refuted", ranked by the statistic.
    Returns weights (≥ 0) to sample from: p restricted to {c = 1} where that set is not empty,
    else to {r > −1}. ``never``: bool mask of tokens that never come (e.g. the start token)."""
    conf = c >= 1
    ok = r > -1
    if never is not None:
        conf = conf & ~never
        ok = ok & ~never
    has = conf.any(-1, keepdim=True)
    return torch.where(has, p * conf, p * ok)
