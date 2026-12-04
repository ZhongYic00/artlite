"""The sliding-window caches' ring (``decode.attn_overlay.CacheKind.wrap``), host side: the slot arithmetic, a chunk's
place in one turn of it, the guard its window reads before the ring's slot 0 (``mirror``), and a ring against a linear
cache through a long prompt's chunks and their attentions, in the geometries the models' prefill taps read (Gemma 4's
and LFM3's). No NPU.
"""

import pytest

from artlite.decode.attn_overlay import CacheKind
from models.gemma4 import overlay as G4_OVERLAY
from models.gemma4 import prefill as G4_PREFILL
from models.lfm import overlay as LFM_OVERLAY
from models.lfm import prefill as LFM_PREFILL

# (a model's prefill: positions per group, the guard's groups, the window's groups a pass reads before its own, the
# pass's own, its chunk sizes) -- Gemma 4's passes cover 2 groups and stream the window's 16 before them
# (``gemma4/attn_prefill.py``: ``WINDOW_GROUPS``, ``qb`` 2), LFM3's 1 group and its window's 4 (``prefill/attn``:
# ``swa_groups(256, 64)``), both from the chunk's first group's slot and its guard (``P_SW``, ``P_KVR``).
PROFILES = (
    pytest.param(32, 16, 16, 2, tuple(range(288, 2017, 288)), id="gemma4"),
    pytest.param(64, 4, 4, 1, (64, 128, 256, 512, 1024, 2048, 3072, 4096), id="lfm3"),
)


@pytest.mark.parametrize("wrap", [10, 16])
def test_needs_mirror(wrap: int) -> None:
    """A chunk whose first group's slot lies among the guard's copies reads over the wrap (its window's history is
    ``mirror``'s copy of the ring's last groups); the first turn and a slot past the guard's need none."""
    kind = CacheKind(hd=128, pg=64, groups=8 + wrap, guard=8, window=513, wrap=wrap)
    for g0 in range(4 * wrap):
        assert kind.needs_mirror(g0) == (g0 >= wrap and g0 % wrap < 8), g0
    assert not CacheKind(hd=128, pg=64, groups=40).needs_mirror(39)


@pytest.mark.parametrize("wrap", [10, 16])
def test_turns(wrap: int) -> None:
    """A chunk fits one turn where its groups (n from g0) do not cross the wrap; a range longer than the ring never
    does; a linear cache holds any."""
    kind = CacheKind(hd=128, pg=64, groups=8 + wrap, guard=8, window=513, wrap=wrap)
    for g0 in range(3 * wrap):
        for n in range(wrap + 2):
            assert kind.turns(g0, n) == (n <= wrap and g0 % wrap + n <= wrap), (g0, n)
    assert CacheKind(hd=128, pg=64, groups=40).turns(30, 20)


@pytest.mark.parametrize("lead", [0, "small"])
@pytest.mark.parametrize("pg, guard, before, own, sizes", PROFILES)
def test_ring_prefill(pg: int, guard: int, before: int, own: int, sizes: tuple[int, ...], lead: int | str) -> None:
    """A ring against a linear cache through a long prompt: chunks the largest size that fits a turn (``plan``'s choice,
    ``fits``), then -- with a ``lead`` -- a continuation whose first chunk is the smallest size, so that its chunks'
    slots are not the turns' first (as a second prompt's are after a generation); ``mirror`` before the chunks whose
    window reaches back over the wrap, and every pass' window read (the groups its slots hold: the guard's before the
    ring's slot 0, the ring's otherwise) -- each group the absolute one the linear cache holds there, up to the padding
    past the chunk (masked per position)."""
    wrap = 2 * (-(-max(sizes) // pg))  # (two of the largest chunks: a prompt from position 0 runs its chunks whole)
    kind = CacheKind(hd=128, pg=pg, groups=guard + wrap, guard=guard, window=before * pg, wrap=wrap)
    assert wrap >= 2 * before and wrap > guard + own and wrap >= 2 * (max(sizes) // pg)
    slots: dict[int, int] = {}  # (slot -> the absolute group it holds)
    mirror: dict[int, int] = {}  # (slot in [-guard, 0) -> the group ``mirror`` copied there)
    groups = 3 * wrap  # (three turns of the ring)
    g, first = 0, sizes[0] // pg if lead == "small" else 0  # (the continuation's first chunk: the smallest)
    while g < groups:
        left = groups - g
        want = first if g == 0 and first else max(sizes) // pg
        n = next((t // pg for t in reversed(sizes) if t % pg == 0 and t // pg <= min(left, want)
                  and kind.turns(g, t // pg)), 0)
        n = n or 1  # (the tail of a turn: decode steps' groups)
        assert kind.turns(g, n), (g, n, wrap)
        if kind.needs_mirror(g):  # (the chunk's window's history before slot 0: the ring's last groups)
            assert all(wrap - guard + i in slots for i in range(guard)), (g, wrap, guard)
            for i in range(guard):
                mirror[i - guard] = slots[wrap - guard + i]
        for j in range(n):
            slots[kind.slot(g + j)] = g + j
        for ng in range(0, n, own):  # (each pass' 18 (Gemma 4) or 5 (LFM3) groups: the window's before, its own)
            for i in range(before + own):
                s = kind.slot(g) + ng - before + i
                want = g + ng - before + i
                if want < 0 or want >= g + n:  # (positions before 0, past the chunk: masked per record)
                    continue
                got = slots[s] if s >= 0 else mirror.get(s)
                assert got == want, (g, ng, i, s, got, want)
        # (the decode's window of the last group written: every group it reads is in the ring at its slot, two fills)
        last = g + n - 1 if n > 1 else g
        for gx in range(max(0, last - guard), last + 1):
            assert slots.get(kind.slot(gx)) == gx, (last, gx)
        g += n


@pytest.mark.parametrize(("overlay", "prefill", "pg"),
                         [(G4_OVERLAY, G4_PREFILL, 32), (LFM_OVERLAY, LFM_PREFILL, 64)], ids=["gemma4", "lfm3"])
def test_model_ring_defaults(overlay: object, prefill: object, pg: int) -> None:
    """The default ring holds two of the model's largest prefill chunks (a prompt from position 0 runs its chunks whole)
    and the window's groups before a position (its guard)."""
    assert overlay.WRAP >= 2 * (prefill.MAX_T // pg)
    assert overlay.WRAP > 16  # (Gemma 4's guard: its window's groups before a pass)
