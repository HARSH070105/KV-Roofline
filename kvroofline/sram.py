"""On-chip SRAM hit-rate model h(C).

Key physical fact the model captures (and the deck flags as "the key input"):
in decode every KV byte is read exactly ONCE per step. A cache that must hold the whole
working set W gets h = C/W at best (pinning), and an LRU cache gets ~0 on a cyclic scan.
So a plain bigger-cache only pays off when
   (a) the working set is small  (eviction / sparse attention / small B),
   (b) accesses are skewed       (sinks + recent window; theta < 1),
   (c) sequences share data      (prefix sharing across the batch; rho > 0).

    footprint F = W * foot_scale (stored bytes that must be pinned; > W under Quest-style selection)
    shared part  : Fs = rho*F/B stored once, read by all B sequences  -> each pinned byte serves B reads
    private part : Fp = (1-rho)*F; pinning a fraction x = min(1, C_left/Fp) of it serves x^theta of its reads,
                   CAPPED at C_left: every private byte is read at most once per step, so pinned bytes can
                   never serve more than their own size (the uncapped form x^theta*Wp > C_left for theta < 1
                   was unphysical; fixed in v2).
    Consequence: with dense attention (foot_scale = 1) theta has NO effect (hits = min(C, W));
    skew only helps under sparse selection, where the hot pages are a subset of the stored cache.

theta = 1 : uniform access (pessimistic).   theta ~ 0.5 : strongly skewed (sink + recent window).
THETA IS AN ASSUMPTION until you measure it (see README section 4).
"""
from __future__ import annotations


def kv_hit_rate(C: float, W: float, B: int = 1, theta: float = 1.0, rho: float = 0.0,
                foot_scale: float = 1.0) -> float:
    """Fraction of KV *read* bytes served on-chip.

    C: capacity (bytes) dedicated to KV pinning.  W: total KV bytes read per step (all B sequences).
    foot_scale: stored footprint / bytes read (>1 for Quest-style selection: the pages read change every
                step, so what must be pinned is the whole stored cache, not just the bytes read).
    """
    if W <= 0:
        return 1.0
    if C <= 0:
        return 0.0
    fs = max(foot_scale, 1.0)
    B = max(int(B), 1)
    rho = min(max(rho, 0.0), 1.0)
    Fs = rho * W * fs / B            # shared footprint (stored once)
    Wp, Fp = (1.0 - rho) * W, (1.0 - rho) * W * fs
    covered = 0.0
    used = min(C, Fs)
    if Fs > 0:
        covered += rho * W * (used / Fs)            # = B * used / fs read-bytes served
    c_left = C - used
    if Wp > 0 and c_left > 0:
        x = min(1.0, c_left / Fp)
        covered += min(Wp * x ** theta, c_left, Wp)  # a pinned private byte serves at most one read per step
    return min(1.0, covered / W)


def weight_hit_rate(C: float, W_read: float) -> float:
    """Weights are read uniformly once per step: pinning C bytes covers C/W of the reads."""
    if W_read <= 0:
        return 1.0
    return min(1.0, max(C, 0.0) / W_read)
