# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""A language whose allowed set is known exactly at every position, to measure what the outputs
get wrong on sentences never seen.

Language: S → items EOS, item = word | ( items ) | [ items ]; depth ≤ 4, length ≤ 40; six words
with uneven use (one rare, 2 %). Allowed after a prefix: words, opening brackets (depth < 4),
the closing bracket that matches the innermost open one, EOS (depth 0, length ≥ 1).

  softmax  statistic only; "allowed" = p ≥ τ with τ chosen on validation data to minimise
           misses + false allows (the most favourable threshold for softmax).
  typed    statistic + confirmation + refutation in one network (TypedHeads, typed_loss); the
           checker is the grammar; "allowed" = confirmation reached (c = 1).
  typed_cr confirmation + refutation only (the statistic is left to another network).

miss  = allowed but not output;  miss_rare = the same for the rare word
false = output but not allowed;  false_wrongclose = closing bracket that does not match

Usage: python examples/brackets.py <softmax|typed|typed_cr> <seed> <n_train> [steps]
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from typed_reach_nn import TinyTransformer, TypedHeads, typed_loss, pick_queries   # noqa: E402

WORDS = ['a', 'b', 'c', 'd', 'e', 'z']
WP = np.array([.3, .25, .2, .13, .1, .02])
TOK = ['<s>', 'EOS', '(', ')', '[', ']'] + WORDS
IX = {t: i for i, t in enumerate(TOK)}
V, MAXD, MAXL = len(TOK), 4, 40


def allowed_set(n, stack):
    a = set(WORDS)
    if len(stack) < MAXD:
        a |= {'(', '['}
    if stack:
        a.add({'(': ')', '[': ']'}[stack[-1]])
    if not stack and n >= 1:
        a.add('EOS')
    return a


def sentence(rng):
    while True:
        seq, stack = [], []
        while len(seq) < MAXL:
            al = allowed_set(len(seq), stack)
            p = {w: 0.42 * q for w, q in zip(WORDS, WP)}
            if 'EOS' in al:
                p['EOS'] = 0.15
            if '(' in al:
                p['('] = 0.12
                p['['] = 0.06
            if stack:
                p[{'(': ')', '[': ']'}[stack[-1]]] = 0.25
            ks = list(p)
            pr = np.array([p[k] for k in ks])
            t = ks[rng.choice(len(ks), p=pr / pr.sum())]
            seq.append(t)
            if t in '([':
                stack.append(t)
            elif t in ')]':
                stack.pop()
            if t == 'EOS':
                return seq


def masks(s):
    stack, A, W = [], [], []
    for i, t in enumerate(s):
        a = np.zeros(V, bool)
        a[[IX[x] for x in allowed_set(i, stack)]] = True
        w = np.zeros(V, bool)
        if stack:
            w[IX[{'(': ']', '[': ')'}[stack[-1]]]] = True
        A.append(a)
        W.append(w)
        if t in '([':
            stack.append(t)
        elif t in ')]':
            stack.pop()
    return np.array(A), np.array(W)


def batch(seqs):
    L = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), L), int)
    y = np.full((len(seqs), L), -1)
    A = np.zeros((len(seqs), L, V), bool)
    W = np.zeros((len(seqs), L, V), bool)
    for b, s in enumerate(seqs):
        ids = [IX['<s>']] + [IX[t] for t in s]
        x[b, :len(s)] = ids[:-1]
        y[b, :len(s)] = ids[1:]
        A[b, :len(s)], W[b, :len(s)] = masks(s)
    return torch.tensor(x), torch.tensor(y), torch.tensor(A), torch.tensor(W)


def run(kind, seed, n_train, steps=4000):
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    tr = [sentence(rng) for _ in range(n_train)]
    va_rng, te_rng = np.random.default_rng(10_000 + seed), np.random.default_rng(20_000 + seed)
    va = [sentence(va_rng) for _ in range(500)]
    te = [sentence(te_rng) for _ in range(2000)]
    body = TinyTransformer(V, MAXL + 2)
    head = TypedHeads(64, V) if kind.startswith('typed') else nn.Linear(64, V)
    opt = torch.optim.Adam(list(body.parameters()) + list(head.parameters()), 3e-3)
    cnt = np.ones(V)
    for s in tr:
        for t in s:
            cnt[IX[t]] += 1
    freq = torch.tensor(cnt / cnt.mean(), dtype=torch.float32)
    asked = refuted_n = 0
    for _ in range(steps):
        x, y, A, _ = batch([tr[i] for i in rng.choice(len(tr), 64)])
        h = body(x)
        ok = y >= 0
        if kind == 'softmax':
            loss = F.cross_entropy(head(h)[ok], y[ok])
        else:
            logits, ec, er = (t[ok] for t in head(h))
            tgt = F.one_hot(y[ok], V).bool()
            with torch.no_grad():
                pick = pick_queries(ec, tgt, generator=g)
                refuted = pick & ~A[ok]                       # the checker (here the grammar) answers only what was asked
                passed = pick & ~refuted
                asked += int(pick.sum())
                refuted_n += int(refuted.sum())
            loss = typed_loss(logits, ec, er, tgt, refuted, passed, freq, statistic=(kind == 'typed'))
        opt.zero_grad()
        loss.backward()
        opt.step()

    def score(seqs):
        x, y, A, W = batch(seqs)
        with torch.no_grad():
            h = body(x)
            out = F.softmax(head(h), -1) if kind == 'softmax' else head.read(h)[1]
        ok = y >= 0
        return out[ok].numpy(), A[ok].numpy(), W[ok].numpy()

    def rates(out, a, w, thr):
        r = out >= thr
        rare = np.zeros_like(a)
        rare[:, IX['z']] = True
        rare &= a
        return dict(miss=float((a & ~r).sum() / a.sum()), miss_rare=float((rare & ~r).sum() / max(rare.sum(), 1)),
                    false=float((~a & r).sum() / (~a).sum()), false_wrongclose=float((w & r).sum() / max(w.sum(), 1)))
    if kind == 'softmax':
        ov, av, wv = score(va)
        grid = np.exp(np.linspace(np.log(1e-4), np.log(0.5), 80))
        thr = float(min(grid, key=lambda t: (lambda q: q['miss'] + q['false'])(rates(ov, av, wv, t))))
    else:
        thr = 1.0
    return dict(kind=kind, seed=seed, n_train=n_train, steps=steps, thr=thr, asked=asked, refuted=refuted_n,
                **rates(*score(te), thr))


if __name__ == '__main__':
    k, s, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    st = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
    print(json.dumps(run(k, s, n, st)), flush=True)
