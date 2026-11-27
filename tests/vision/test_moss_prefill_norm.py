"""B②: the DiT's norm (E 3072) as the prefill overlay's PrefillNormOperator (compile only).

The operator takes the norm's weight (gamma) at runtime — where the AdaLN fold writes `gamma * (1 + scale)` — and its
`add` is a *pre*-norm delta (a residual's delta), so the DiT's *post*-norm shift (`+ shift`) is a separate epilogue
(the fold's other half). E 3072 > 2048 takes the replay design (`ch` 256 columns a chunk).
"""
from __future__ import annotations

from artlite.prefill.norm.prefill_norm import Design, PrefillNormOperator


def test_the_dit_norm_as_a_prefill_norm() -> None:
    """T 512, E 3072, 8 columns: the replay design (E > 2048), no delta, and it compiles."""
    op = PrefillNormOperator(T=512, add=False, E=3072, eps=1e-5, cols=8)
    assert op.E == 3072 and op.deltas == 0 and op.ch == 256
    assert op.design is Design.REPLAY
    op.compile()
