# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Layers whose weights live in (−1, 1) and whose hidden values are carried as two [0, 1) halves."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftsignLinear(nn.Module):
    """Linear map with weights w = v / (1 + |v|) ∈ (−1, 1) (bias unbounded)."""

    def __init__(self, d_in, d_out):
        super().__init__()
        w0 = torch.randn(d_out, d_in) / d_in ** 0.5
        self.v = nn.Parameter(w0 / (1 - w0.abs()).clamp_min(1e-3))
        self.b = nn.Parameter(torch.zeros(d_out))

    @property
    def weight(self):
        return self.v / (1 + self.v.abs())

    def forward(self, x):
        return x @ self.weight.T + self.b


def half01(z):
    """[0, 1): n / (1 + n) with n = relu(z) (0 is reached, 1 is not)."""
    n = F.relu(z)
    return n / (1 + n)


class SigmoidGate(nn.Module):
    """g = a · σ(v a + b) per hidden part, a ∈ [0, 1) → g ∈ [0, 1) (0 stays 0, 1 is not reached).
    v and b start at 0, so every gate starts at 1/2."""

    def __init__(self, width):
        super().__init__()
        self.v = nn.Parameter(torch.zeros(width))
        self.b = nn.Parameter(torch.zeros(width))

    def forward(self, a):
        return a * torch.sigmoid(self.v * a + self.b)


class ScaleGate(nn.Module):
    """g = a · σ(b): one learnt factor in (0, 1) per hidden part (SigmoidGate with v held at 0)."""

    def __init__(self, width):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(width))

    def forward(self, a):
        return a * torch.sigmoid(self.b)


GATES = {'sigmoid': SigmoidGate, 'scale': ScaleGate}


def make_gate(gate, width):
    """None → no gate; a name in GATES; or a function width → module (a module per FFN)."""
    if gate is None:
        return None
    if isinstance(gate, str):
        return GATES[gate](width)
    return gate(width)


class SplitFFN(nn.Module):
    """Feed-forward block: the positive and negative parts of each hidden unit are carried
    separately, each in [0, 1); both linear maps have weights in (−1, 1).

    ``step``: the function applied to each part after the split, as an object with
    ``fwd`` (amount in [0, ∞) → [0, 1)) and ``inv`` (back), e.g. a ``Step`` of
    ``range_maps.sheets`` (``Recip``, ``Tanh``, ``Exp``, ``Atan``, ``Root``, ``Power``).
    None: n / (1 + n) (``half01``, the same as ``Recip``).

    ``gate``: applied to the 2·hidden parts after ``halves``, before the output map; it must map
    [0, 1) into [0, 1). None (default): no gate. 'sigmoid': ``SigmoidGate`` (a · σ(v a + b));
    'scale': ``ScaleGate`` (a · σ(b)); or a function width → module. ``amounts`` inverts the step
    only (the values before the gate)."""

    def __init__(self, d, hidden, step=None, gate=None):
        super().__init__()
        self.step = step
        self.fc, self.proj = SoftsignLinear(d, hidden), SoftsignLinear(2 * hidden, d)
        self.gate = make_gate(gate, 2 * hidden)

    def halves(self, z):
        """The two parts of z, each in [0, 1); one of them is 0."""
        if self.step is None:
            return half01(z), half01(-z)
        return self.step.fwd(F.relu(z)), self.step.fwd(F.relu(-z))

    def amounts(self, up, down):
        """The inverse of ``halves``: the signed values the two parts came from."""
        inv = (lambda p: p / (1 - p)) if self.step is None else self.step.inv
        return inv(up) - inv(down)

    def forward(self, x):
        a = torch.cat(self.halves(self.fc(x)), -1)
        return self.proj(a if self.gate is None else self.gate(a))


class _Block(nn.Module):
    def __init__(self, d, heads, hidden, step=None, gate=None):
        super().__init__()
        self.l1, self.l2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ff = SplitFFN(d, hidden, step, gate)

    def forward(self, x, mask):
        h = self.l1(x)
        x = x + self.att(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.l2(x))


class TinyTransformer(nn.Module):
    """Causal transformer body (pre-LN, SplitFFN). Returns hidden states of size d.
    ``step``, ``gate``: passed to every SplitFFN (None: n / (1 + n), no gate); each block gets its own gate."""

    def __init__(self, vocab, max_len, d=64, layers=2, heads=4, hidden=171, step=None, gate=None):
        super().__init__()
        self.e, self.p = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([_Block(d, heads, hidden, step, gate) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)

    def forward(self, x):
        T = x.shape[1]
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.e(x) + self.p(torch.arange(T, device=x.device))
        for b in self.blocks:
            h = b(h, mask)
        return self.ln(h)
