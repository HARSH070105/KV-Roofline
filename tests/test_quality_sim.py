"""Correctness of the quality simulators in scripts/measure_quality.py (needs torch; skipped otherwise)."""
import importlib.util
import os

import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location(
    "measure_quality", os.path.join(os.path.dirname(__file__), "..", "scripts", "measure_quality.py"))
mq = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mq)


def _qkv(S=96, Hq=4, Hkv=2, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1, Hq, S, d, generator=g), torch.randn(1, Hkv, S, d, generator=g),
            torch.randn(1, Hkv, S, d, generator=g))


def test_quest_bound_is_an_upper_bound():
    q, k, _ = _qkv()
    P = 8
    kp = k.view(1, 2, -1, P, 16)
    kmin, kmax = kp.amin(3), kp.amax(3)
    qg = q.view(1, 2, 2, 96, 16)
    ub = qg.clamp_min(0) @ kmax[:, :, None].transpose(-1, -2) + qg.clamp_max(0) @ kmin[:, :, None].transpose(-1, -2)
    exact = (qg @ k[:, :, None].transpose(-1, -2)).view(1, 2, 2, 96, -1, P).amax(-1)
    assert torch.all(ub >= exact - 1e-5)


def test_quest_full_budget_equals_causal_attention():
    q, k, v = _qkv()
    mq.QUEST.update(budget=1024, page=8)
    out, _ = mq.quest_attention(None, q, k, v, None)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True)
    assert torch.allclose(out, ref.transpose(1, 2), atol=1e-5)


def test_quest_small_budget_limits_attended_tokens():
    q, k, v = _qkv()
    P, bud = 8, 24
    mq.QUEST.update(budget=bud, page=P)
    # recover the selection by attending with one-hot values: output row = sum of probs over selected tokens
    S = q.shape[2]
    eye_v = torch.eye(S)[None, None].expand(1, 2, S, S)
    k2 = k
    # value dim must equal key dim for the reshape in quest_attention; use d = S
    qS = torch.nn.functional.pad(q, (0, S - q.shape[-1]))
    kS = torch.nn.functional.pad(k2, (0, S - k2.shape[-1]))
    out, _ = mq.quest_attention(None, qS, kS, eye_v, None, scaling=q.shape[-1] ** -0.5)
    attended = (out[0] > 0).sum(-1)                         # [S, Hq]
    assert int(attended.max()) <= bud + P                    # top budget/P pages + own page
    assert int(attended[-1].min()) >= bud                    # late queries see at least the budget


def test_fake_fp8_relative_error_small():
    x = torch.randn(4, 64, 32) * 3
    y = mq.fake_fp8(x)
    rel = ((y - x).norm() / x.norm()).item()
    assert 0 < rel < 0.05                                   # e4m3: ~3 mantissa bits
