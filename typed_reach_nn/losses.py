# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""Training signals, each from where it can be certain.

  statistic     cross-entropy on the token that came (data).
  confirmation  the token that came is pushed to reach 1 (data attests it); a small cost
                λ·f(w)·e keeps evidence near 0 elsewhere (f = how often the word is used, mean 1,
                so rare words are not starved); confirmed tokens are never pushed down by
                generation, only by a checker's refutation.
  refutation    tokens a checker refuted are pushed to reach 1; tokens a checker let pass (and
                the token that came) are pushed below it; a small cost λ·e.

Which tokens are asked: ``pick_queries`` takes some in proportion to the confirmation evidence
(the model's own candidates) and some uniformly, excluding the token that came. Only refutations
the checker is certain of should be passed as ``refuted`` (see fsm-compiler-check: bans from a
fast state machine are confirmed by the compiler first).
"""
import torch
import torch.nn.functional as F

KAPPA, LAM = 5.0, 0.02


def _reach(e, kappa):          # pushes e to ≥ 1
    return -F.logsigmoid(kappa * (e - 1))


def _under(e, kappa):          # pushes e to ≤ 1/2
    return -F.logsigmoid(kappa * (0.5 - e))


def pick_queries(e_conf, target, n_prop=2, n_uniform=1, generator=None):
    """Tokens to ask the checker about: ``n_prop`` drawn in proportion to the confirmation
    evidence and ``n_uniform`` uniformly, never the token that came. Rows of a 2-D batch."""
    other = ~target
    w = e_conf.detach() * other + 1e-6 * other
    pick = torch.zeros_like(target)
    if n_prop:
        pick.scatter_(1, torch.multinomial(w, n_prop, generator=generator), True)
    if n_uniform:
        pick.scatter_(1, torch.multinomial(other.float(), n_uniform, generator=generator), True)
    return pick


def typed_loss(logits, e_conf, e_ref, target, refuted=None, passed=None, freq=None,
               kappa=KAPPA, lam=LAM, push_down_confirmed=True, statistic=True):
    """All tensors are rows of positions × vocabulary (``target``: bool, the token that came).
    refuted / passed: bool masks from a checker (None: no checker at this step).
    freq: per-token use frequency (mean 1) for the confirmation cost.
    push_down_confirmed: also push confirmation evidence of refuted tokens below 1.
    statistic: include the cross-entropy of the statistic (False when another network chooses)."""
    loss = F.cross_entropy(logits, target.float().argmax(-1)) if statistic else 0.0
    f = freq if freq is not None else torch.ones(e_conf.shape[-1], device=e_conf.device)
    loss = loss + (_reach(e_conf, kappa) * target).sum(-1).mean() + lam * (e_conf * f).sum(-1).mean()
    loss = loss + lam * e_ref.sum(-1).mean()
    if refuted is not None:
        if push_down_confirmed:
            loss = loss + (_under(e_conf, kappa) * refuted).sum(-1).mean()
        loss = loss + (_reach(e_ref, kappa) * refuted).sum(-1).mean()
    ok = target if passed is None else (passed | target)
    loss = loss + (_under(e_ref, kappa) * ok).sum(-1).mean()
    return loss
