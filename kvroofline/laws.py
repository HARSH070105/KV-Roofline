"""Closed-form design laws for memory-bound decode (v2 contribution).

Under the two-group engine, a decode step whose roofs are all memory roofs costs

    t(B) = T_w + B * T_k + t_comm(B) + t_fixed,
    T_w  = (W_chip + overhead) / (eta_lin  * BW)       weight time (independent of B for dense models)
    T_k  = K_seq_chip          / (eta_attn * BW)       KV + index + write time per sequence

and throughput is B / t(B). Three laws follow, with no sweep:

  L1  SRAM ceiling.  Pinning C bytes per chip removes at most C bytes (private KV and weights are read
      once per step), so for every configuration
          Speedup_SRAM <= t / (t - C / (eta_min * BW))   <=   1 / (1 - C * eta_lin / (eta_min * W_chip)),
      i.e. with one bandwidth efficiency  Speedup_SRAM <= 1 / (1 - C / W_chip): a bound set by the
      weights alone, independent of S, B and of any KV compression or eviction. Batch is unchanged
      (SRAM adds no capacity).

  L2  Byte-Amdahl law for KV compression.  With kappa = B0*T_k / (T_w + B0*T_k) the KV time share of the
      baseline step, r = K_seq(baseline) / K_seq(compressed) the per-sequence read-traffic ratio, and
      beta = B_c / B0 the capacity-driven batch growth,
          Speedup_comp = beta / ((1 - kappa) + kappa * beta / r)          (+ comm / fixed terms)
      and extra HBM bandwidth s = (n+k)/n multiplies it:  Speedup = s * beta' / (...)  ("bandwidth composes").

  L3  Regime boundary.  At a fixed batch (no capacity limit) compression alone beats +k of n stacks iff
          kappa * (1 - 1/r) > k / (n + k)  =: kappa_c ,
      and because kappa grows linearly with S through B*S, the switch context is
          S_sw = S*_t * kappa_c / (1 - kappa_c),   S*_t = T_w / (B * tau_k)   (tau_k: KV time per token),
      the time-domain crossover context scaled by a factor that depends only on (n, k, r).

The laws are verified against the full engine in analysis/closed_form.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from .compression import Compression
from .engine import ALLREDUCE_LATENCY, Calibration, max_batch
from .hardware import Hardware
from .models import ModelConfig


@dataclass(frozen=True)
class StepTerms:
    T_w: float        # s, weight + overhead time per step
    tau_seq: float    # s, KV time per sequence per step
    t_comm: float     # s, all-reduce time per step (depends on B; evaluated at the given B)
    t_fixed: float
    B: int

    @property
    def t(self) -> float:
        return self.T_w + self.B * self.tau_seq + self.t_comm + self.t_fixed

    @property
    def kappa(self) -> float:
        return self.B * self.tau_seq / (self.T_w + self.B * self.tau_seq)


def _kv_div(model: ModelConfig, n: int) -> int:
    return 1 if model.attn == "mla" else n


def kv_read_bytes_per_seq_chip(model: ModelConfig, S: int, comp: Compression, n: int) -> float:
    """KV bytes moved per sequence per step on one chip: payload + metadata + Quest index + new-token write."""
    L, e = model.n_layers, model.kv_elems_per_token_layer()
    Sr = comp.tokens_read(S)
    avg, _ = comp.avg_bytes_per_elem(Sr)
    idx = L * comp.index_bytes_per_seq_layer(S, model.n_kv_heads, model.head_dim) if model.attn != "mla" else 0.0
    return (L * e * Sr * avg + idx + L * e * 2.0) / _kv_div(model, n)


def step_terms(model: ModelConfig, hw: Hardware, S: int, B: int, comp: Compression = Compression(),
               calib: Calibration = Calibration()) -> StepTerms:
    n = hw.n_chips
    W = model.weight_params_read(B) * comp.w_bits / 8.0 / n + calib.hbm_overhead_gb * 1e9
    T_w = W / (hw.hbm_bw * calib.bw_eff)
    tau = kv_read_bytes_per_seq_chip(model, S, comp, n) / (hw.hbm_bw * calib.attn_bw_eff)
    t_comm = 0.0
    if n > 1:
        t_comm = 2.0 * model.n_layers * (2.0 * (n - 1) / n * B * model.hidden * 2.0 / hw.link_bw + ALLREDUCE_LATENCY)
    return StepTerms(T_w, tau, t_comm, (calib.t_fixed_us + model.n_layers * calib.t_layer_us) * 1e-6, B)


def batch_for(model: ModelConfig, hw: Hardware, S: int, comp: Compression, cap: int) -> int:
    return max(0, min(cap, max_batch(model, hw, S, comp)))


def predict_speedup(model: ModelConfig, base_hw: Hardware, S: int, cap: int, comp: Compression,
                    extra_stacks: int = 0, calib: Calibration = Calibration()) -> float:
    """L2 (+ bandwidth composition): closed-form speedup of (compression, +k stacks) over the BF16 baseline,
    both at their capacity-limited batch min(cap, B_max)."""
    hw = base_hw.with_(hbm_stacks=base_hw.hbm_stacks + extra_stacks)
    B0 = batch_for(model, base_hw, S, Compression(), cap)
    Bc = batch_for(model, hw, S, comp, cap)
    if B0 < 1 or Bc < 1:
        return float("nan")
    t0 = step_terms(model, base_hw, S, B0, Compression(), calib).t
    tc = step_terms(model, hw, S, Bc, comp, calib).t
    return (Bc / tc) / (B0 / t0)


def byte_amdahl(kappa: float, r: float, beta: float = 1.0, s: float = 1.0) -> float:
    """L2 in dimensionless form (pure memory-bound step, no comm/fixed terms)."""
    return s * beta / ((1.0 - kappa) + kappa * beta / r)


def read_ratio(model: ModelConfig, S: int, comp: Compression, n: int = 1) -> float:
    return kv_read_bytes_per_seq_chip(model, S, Compression(), n) / kv_read_bytes_per_seq_chip(model, S, comp, n)


def kappa_critical(n: int, k: int, r: float) -> float:
    """L3: KV time share above which compression (ratio r) beats +k of n stacks at a fixed batch."""
    return k / ((n + k) * (1.0 - 1.0 / r))


def switch_context(model: ModelConfig, hw: Hardware, B: int, comp: Compression, k: int,
                   calib: Calibration = Calibration(), S_ref: int = 16384) -> float:
    """L3: context length above which compression alone beats +k stacks (fixed batch B).
    r is evaluated at S_ref and the fixed-point is iterated twice (r depends weakly on S via the residual
    window and the Quest index). Returns inf if compression can never win (kappa_c >= 1)."""
    S = float(S_ref)
    for _ in range(3):
        r = read_ratio(model, int(S), comp, hw.n_chips)
        kc = kappa_critical(hw.hbm_stacks, k, r)
        if kc >= 1.0:
            return float("inf")
        st = step_terms(model, hw, int(S), B, Compression(), calib)
        tau_tok = st.tau_seq / S
        S = kc / (1.0 - kc) * st.T_w / (B * tau_tok)
    return S


def sram_ceiling(model: ModelConfig, hw: Hardware, C_bytes: float, w_bits: int = 16,
                 calib: Calibration = Calibration()) -> float:
    """L1, configuration-independent form: 1 / (1 - C * eta_lin / (eta_min * W_chip))."""
    W = model.weight_params_read(1) * w_bits / 8.0 / hw.n_chips + calib.hbm_overhead_gb * 1e9
    eta_min = min(calib.bw_eff, calib.attn_bw_eff)
    x = C_bytes * calib.bw_eff / (eta_min * W)
    return float("inf") if x >= 1 else 1.0 / (1.0 - x)
