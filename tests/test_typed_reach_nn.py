# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Run: python tests/test_typed_reach_nn.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from typed_reach_nn import (SoftsignLinear, SplitFFN, TinyTransformer, TypedHeads, choose, pick_queries,   # noqa: E402
                            typed_loss)


def test_ranges():
    torch.manual_seed(0)
    h = torch.randn(5, 7, 16) * 10
    hd = TypedHeads(16, 9)
    s, c, r = hd.read(h)
    assert ((s >= 0) & (s <= 1)).all()
    assert ((hd.read(h / 10)[0] > 0) & (hd.read(h / 10)[0] < 1)).all()    # softmax stays inside (float can round when saturated)
    assert ((c > 0) & (c <= 1)).all() and (c == 1).any()             # 1 is reached
    assert ((r >= -1) & (r < 0)).all() and (r == -1).any()           # −1 is reached
    w = SoftsignLinear(8, 8)
    with torch.no_grad():
        w.v.mul_(1e3)
    assert (w.weight.abs() < 1).all()


def test_range_maps_types():
    from range_maps.typed import Refutable, Verifiable, Statistic
    torch.manual_seed(0)
    hd = TypedHeads(16, 9)
    h = torch.randn(4, 16) * 10
    s, c, r = hd.read_typed(h)
    assert isinstance(s, Statistic) and isinstance(c, Verifiable) and isinstance(r, Refutable)
    _, c0, r0 = hd.read(h)
    assert torch.allclose(c.signed(), c0) and torch.allclose(r.signed(), r0)    # signed reading = the head's values
    assert torch.equal(c.reached(), c0 == 1) and torch.equal(r.reached(), r0 == -1)
    assert torch.equal(s.never(), r0 == -1)                                       # statistic 0 exactly where refuted
    either = c | c                                    # OR of confirmations stays Verifiable
    assert isinstance(either, Verifiable)


def test_split_ffn_halves():
    torch.manual_seed(0)
    f = SplitFFN(8, 5)
    from typed_reach_nn.layers import half01
    z = torch.randn(100) * 100
    h = half01(z)
    assert (h >= 0).all() and (h < 1).all() and (h == 0).any()
    assert f(torch.randn(3, 8)).shape == (3, 8)



def test_split_ffn_step_given_from_outside():
    """the function after the split can be chosen, and has its inverse"""
    from range_maps import sheets as S
    torch.manual_seed(0)
    x = torch.randn(3, 8)
    torch.manual_seed(1); f0 = SplitFFN(8, 5)
    torch.manual_seed(1); f1 = SplitFFN(8, 5, S.Recip())
    assert torch.allclose(f0(x), f1(x), atol=1e-6)                   # Recip is the default n / (1 + n)
    for name in ('recip', 'tanh', 'exp', 'atan', 'root', 'power2'):
        f = SplitFFN(8, 5, S.step_of(name)); z = f.fc(x)
        up, down = f.halves(z)
        assert ((up >= 0) & (up < 1) & (down >= 0) & (down < 1) & ((up == 0) | (down == 0))).all()
        assert torch.allclose(f.amounts(up, down), z, atol=1e-4)     # the inverse gives z back
        assert f(x).shape == (3, 8)
    up, down = f0.halves(f0.fc(x))
    assert torch.allclose(f0.amounts(up, down), f0.fc(x), atol=1e-4)
    b = TinyTransformer(10, 12, d=16, layers=1, heads=2, hidden=8, step=S.Tanh())
    assert b(torch.randint(0, 10, (2, 7))).shape == (2, 7, 16)


def test_split_ffn_gate():
    """a gate after the split keeps [0, 1); no gate is the default and unchanged"""
    from typed_reach_nn import SigmoidGate
    torch.manual_seed(0)
    x = torch.randn(4, 8)
    torch.manual_seed(1); f0 = SplitFFN(8, 5)
    torch.manual_seed(1); fg = SplitFFN(8, 5, gate='sigmoid')
    a = torch.cat(f0.halves(f0.fc(x)), -1)
    g = fg.gate(a)
    assert torch.allclose(g, a / 2)                                  # v = b = 0: every gate is 1/2
    with torch.no_grad():
        fg.gate.v.normal_(0, 5); fg.gate.b.normal_(0, 5)
    g = fg.gate(torch.rand(1000, 10) * 0.999)
    assert ((g >= 0) & (g < 1)).all()
    assert torch.allclose(fg.gate(torch.zeros(3, 10)), torch.zeros(3, 10))
    fg(x).sum().backward()
    assert fg.gate.v.grad is not None and fg.gate.b.grad is not None
    fs = SplitFFN(8, 5, gate='scale'); assert fs(x).shape == (4, 8)
    fc = SplitFFN(8, 5, gate=lambda w: SigmoidGate(w)); assert isinstance(fc.gate, SigmoidGate)
    b = TinyTransformer(10, 12, d=16, layers=2, heads=2, hidden=8, gate='sigmoid')
    assert b.blocks[0].ff.gate is not b.blocks[1].ff.gate              # each block has its own gate
    assert b(torch.randint(0, 10, (2, 7))).shape == (2, 7, 16)


def test_choose():
    s = torch.tensor([[.4, .7, .1, .3]])                             # p
    c = torch.tensor([[1., .3, 1., .2]])
    r = torch.tensor([[-.1, -1., -.2, -.3]])
    w = choose(s, c, r)
    assert torch.allclose(w, torch.tensor([[.4, 0, .1, 0]]))         # confirmed set, ranked by p
    w = choose(s, torch.full_like(c, .5), r)
    assert torch.allclose(w, torch.tensor([[.4, 0, .1, .3]]))        # none confirmed: all not refuted


def test_learns_to_reach():
    """Two contexts; after 'A' tokens 2, 3 come, after 'B' token 4 comes; the checker refutes 5 after A."""
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    V = 6
    body, head = TinyTransformer(V, 4, d=16, layers=1, heads=2, hidden=16), TypedHeads(16, V)
    opt = torch.optim.Adam(list(body.parameters()) + list(head.parameters()), 1e-2)
    for _ in range(300):
        ctx = torch.randint(0, 2, (32,))
        nxt = torch.where(ctx == 0, torch.randint(2, 4, (32,)), torch.full((32,), 4))
        h = body(ctx[:, None])[:, 0]
        logits, ec, er = head(h)
        tgt = torch.nn.functional.one_hot(nxt, V).bool()
        pick = pick_queries(ec, tgt, generator=g)
        bad = torch.zeros_like(tgt)
        bad[ctx == 0, 5] = True
        refuted = pick & bad
        loss = typed_loss(logits, ec, er, tgt, refuted, pick & ~refuted)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        s, c, r = head.read(body(torch.tensor([[0], [1]]))[:, 0])
    assert (c[0, 2:4] == 1).all() and c[0, 4] < 1 and (c[1, 4] == 1) and (c[1, 2:4] < 1).all()
    assert r[0, 5] == -1 and (r[0, 2:4] > -1).all()


if __name__ == '__main__':
    fs = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for f in fs:
        f()
        print('ok', f.__name__)
    print(f'{len(fs)}/{len(fs)} passed')
