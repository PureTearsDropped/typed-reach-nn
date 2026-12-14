# ⚠️ 生成AI使用・要検証 / AI-assisted; verify.
"""typed-reach-nn: next-token outputs with three types — refutation [−1, 0), confirmation (0, 1],
statistics [0, 1) — and weights in (−1, 1)."""
from .layers import SoftsignLinear, SplitFFN, TinyTransformer, SigmoidGate, ScaleGate
from .heads import TypedHeads, confirmation, refutation, statistic, choose
from .losses import typed_loss, pick_queries

__version__ = '1.0.1'
