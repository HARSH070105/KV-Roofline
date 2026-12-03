#!/usr/bin/env python3
"""Bandwidth-faithful decode-latency measurement on any PyTorch device (Apple-silicon MPS, CUDA or CPU).

Why not HF generate(): DynamicCache concatenates (re-copies) the whole cache every step and GQA attention
repeats K/V per query head, so the bytes moved are not the bytes the roofline counts. This harness runs a
minimal Llama/Qwen2-architecture decoder on the model's own HF weights with
  * a preallocated KV cache [B, H_kv, S, d] filled once (decode cost does not depend on content),
  * GQA-native attention: q is reshaped to [B, H_kv, g, d] so each K/V byte is read exactly once,
  * one fused SDPA call per layer, no masks (the whole cache is attended: S tokens).
Correctness is checked against the HF model (--check): logits of a real prompt must match.

  python scripts/measure_decode_local.py --model-id Qwen/Qwen2.5-1.5B --key qwen2.5-1.5b --hw m5 \
        --S 1024 4096 16384 --B 1 4 --out data/measurements_m5.csv
  python scripts/measure_decode_local.py --bench --hw m5      # memory / GEMV / attention / GEMM micro-benchmarks

Output columns match data/measurements.csv (plus device and timing spread); every run is also logged to
data/raw/local_runs.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import time


def pick_device(name: str):
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(dev):
    import torch
    if dev == "cuda":
        torch.cuda.synchronize()
    elif dev == "mps":
        torch.mps.synchronize()


class Decoder:
    """Minimal Llama/Qwen2 decoder on HF weights (RMSNorm, RoPE, GQA, SwiGLU, optional qkv bias, tied head)."""

    def __init__(self, hf_model, dev, dtype, layout3d=False, quest_budget=0, quest_page=16):
        import torch
        self.layout3d = layout3d
        self.quest_budget, self.quest_page = quest_budget, quest_page
        cfg = hf_model.config
        self.cfg, self.dev, self.dtype = cfg, dev, dtype
        self.L = cfg.num_hidden_layers
        self.Hq = cfg.num_attention_heads
        self.Hkv = getattr(cfg, "num_key_value_heads", self.Hq)
        self.d = getattr(cfg, "head_dim", None) or cfg.hidden_size // self.Hq
        self.g = self.Hq // self.Hkv
        self.eps = cfg.rms_norm_eps
        m = hf_model.model
        self.embed = m.embed_tokens.weight
        self.norm = m.norm.weight
        self.head = hf_model.lm_head.weight
        self.layers = []
        for ly in m.layers:
            a, f = ly.self_attn, ly.mlp
            self.layers.append(dict(
                ln1=ly.input_layernorm.weight, ln2=ly.post_attention_layernorm.weight,
                q=a.q_proj.weight, qb=a.q_proj.bias, k=a.k_proj.weight, kb=a.k_proj.bias,
                v=a.v_proj.weight, vb=a.v_proj.bias, o=a.o_proj.weight,
                gate=f.gate_proj.weight, up=f.up_proj.weight, down=f.down_proj.weight))
        self.rotary = m.rotary_emb
        self.cache = None
        self._F = torch.nn.functional

    # ---------------------------------------------------------------------------------------------
    def rms(self, x, w):
        import torch
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * w

    @staticmethod
    def rope(x, cos, sin):
        import torch
        h = x.shape[-1] // 2
        rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
        return x * cos + rot * sin

    def alloc(self, B, S, fill_random=True):
        import torch
        shape = (B, self.Hkv, S, self.d)
        gen = torch.Generator(device="cpu").manual_seed(0)
        self.cache = []
        for _ in range(self.L):
            if fill_random:
                k = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(self.dev, self.dtype)
                v = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5).to(self.dev, self.dtype)
            else:
                k = torch.zeros(shape, device=self.dev, dtype=self.dtype)
                v = torch.zeros(shape, device=self.dev, dtype=self.dtype)
            self.cache.append((k, v))
        self.B, self.S = B, S
        self.index = None
        if getattr(self, "quest_budget", 0):
            P = self.quest_page
            assert S % P == 0, "S must be a multiple of the Quest page size"
            self.index = []
            for k, _ in self.cache:
                kp = k.view(B, self.Hkv, S // P, P, self.d)
                self.index.append((kp.amin(3).contiguous(), kp.amax(3).contiguous()))   # [B,Hkv,n,d] each

    def step(self, tok, pos, attend_len=None, write=True):
        """One decode step for tokens tok [B] at absolute position pos. Attends to cache[:attend_len]
        (default: the whole cache). Writes this token's K/V at index pos if write.
        Activations are 2-D [B, H] (layout3d=False): on PyTorch-MPS a 3-D [B, 1, H] input makes F.linear run a
        batched GEMV that re-streams the weight matrix once per sequence (see --bench, 'linear_layout')."""
        import torch
        F = self._F
        B = tok.shape[0]
        x = self.embed[tok]                                                 # [B,H]
        if self.layout3d:
            x = x[:, None, :]                                               # [B,1,H]  (HF decode layout)
        pid = torch.full((B, 1), pos, device=self.dev, dtype=torch.long)
        cos, sin = self.rotary(x if self.layout3d else x[:, None, :], pid)  # [B,1,d]
        cos, sin = cos[:, None], sin[:, None]                               # [B,1,1,d]
        n = attend_len or self.S
        for i, p in enumerate(self.layers):
            h = self.rms(x, p["ln1"])
            q = F.linear(h, p["q"], p["qb"]).reshape(B, self.Hq, 1, self.d)          # [B,Hq,1,d]
            k = F.linear(h, p["k"], p["kb"]).reshape(B, self.Hkv, 1, self.d)         # [B,Hkv,1,d]
            v = F.linear(h, p["v"], p["vb"]).reshape(B, self.Hkv, 1, self.d)
            q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
            K, V = self.cache[i]
            if write:
                K[:, :, pos:pos + 1] = k
                V[:, :, pos:pos + 1] = v
            Kn, Vn = (K, V) if n == self.S else (K[:, :, :n], V[:, :, :n])
            qg = q.reshape(B, self.Hkv, self.g, self.d)                    # GQA-native: g queries per KV head
            if self.index is not None:                                     # Quest: read index, pick pages, gather
                kmin, kmax = self.index[i]
                ub = qg.clamp_min(0) @ kmax.transpose(-1, -2) + qg.clamp_max(0) @ kmin.transpose(-1, -2)
                top = ub.amax(2).topk(self.quest_budget // self.quest_page, dim=-1).indices      # [B,Hkv,k]
                P, nk = self.quest_page, top.shape[-1]
                npg = self.S // P                                  # flat page rows: one index per selected page
                flat = (top + (torch.arange(B * self.Hkv, device=self.dev) * npg).view(B, self.Hkv, 1)).reshape(-1)
                Kn = K.view(-1, P * self.d).index_select(0, flat).view(B, self.Hkv, nk * P, self.d)
                Vn = V.view(-1, P * self.d).index_select(0, flat).view(B, self.Hkv, nk * P, self.d)
            o = F.scaled_dot_product_attention(qg, Kn, Vn)                 # [B,Hkv,g,d]
            o = o.reshape(x.shape[:-1] + (self.Hq * self.d,))
            x = x + F.linear(o, p["o"])
            h = self.rms(x, p["ln2"])
            x = x + F.linear(F.silu(F.linear(h, p["gate"])) * F.linear(h, p["up"]), p["down"])
        x = self.rms(x, self.norm)
        if self.layout3d:
            x = x[:, 0]
        return F.linear(x, self.head)                                      # [B,vocab]


def check_against_hf(hf, dec, tok_ids, dev):
    """Prefill the cache token-by-token with this decoder and compare the last logits with HF's forward."""
    import torch
    T = tok_ids.shape[1]
    dec.alloc(1, T, fill_random=False)
    with torch.inference_mode():
        for t in range(T):
            out = dec.step(tok_ids[:, t].to(dev), t, attend_len=t + 1)
        ref = hf(input_ids=tok_ids.to(dev)).logits[:, -1].float()
    out = out.float()
    rel = ((out - ref).norm() / ref.norm()).item()
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    top5 = len(set(out.topk(5).indices[0].tolist()) & set(ref.topk(5).indices[0].tolist()))
    return rel, agree, top5


def bench(dev, dtype, out_json):
    """Micro-benchmarks: streaming read, GEMV (weight-like), decode attention (KV-like), GEMM (compute)."""
    import torch
    F = torch.nn.functional
    res = {}

    def timeit(fn, reps=20, warm=5):
        for _ in range(warm):
            fn()
        sync(dev)
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            sync(dev)
            ts.append(time.perf_counter() - t0)
        return statistics.median(ts)

    with torch.inference_mode():
        x = torch.randn(256 * 2 ** 20, device=dev, dtype=dtype)          # 512 MB
        t = timeit(lambda: x.sum())
        res["read_sum_GBps"] = x.numel() * x.element_size() / t / 1e9
        y = torch.empty_like(x)
        t = timeit(lambda: y.copy_(x))
        res["copy_GBps"] = 2 * x.numel() * x.element_size() / t / 1e9
        del x, y
        for name, (n_out, n_in) in {"gemv_8k": (8192, 8192), "gemv_mlp": (8960, 1536)}.items():
            W = torch.randn(n_out, n_in, device=dev, dtype=dtype)
            reps = max(1, int(1.0e9 // (W.numel() * W.element_size())))
            Ws = [W] + [torch.randn_like(W) for _ in range(min(reps, 12) - 1)]          # defeat on-chip reuse
            v = torch.randn(1, n_in, device=dev, dtype=dtype)
            t = timeit(lambda: [F.linear(v, w) for w in Ws])
            res[f"{name}_GBps"] = len(Ws) * W.numel() * W.element_size() / t / 1e9
            del W, Ws
        Ws = [torch.randn(8960, 1536, device=dev, dtype=dtype) for _ in range(30)]
        nb = sum(w.numel() * w.element_size() for w in Ws)
        lay = {}
        for M in (1, 2, 4, 8, 16):
            x2 = torch.randn(M, 1536, device=dev, dtype=dtype)
            x3 = x2[:, None, :].contiguous()
            lay[M] = dict(GBps_2d=nb / timeit(lambda: [F.linear(x2, w) for w in Ws]) / 1e9,
                          GBps_3d=nb / timeit(lambda: [F.linear(x3, w) for w in Ws]) / 1e9)
        res["linear_layout"] = lay
        del Ws
        for S, Hkv, g, d in ((32768, 2, 6, 128), (8192, 8, 4, 128), (32768, 32, 1, 64)):
            K = torch.randn(4, Hkv, S, d, device=dev, dtype=dtype)
            V = torch.randn_like(K)
            q = torch.randn(4, Hkv, g, d, device=dev, dtype=dtype)
            t = timeit(lambda: F.scaled_dot_product_attention(q, K, V))
            res[f"attn_S{S}_Hkv{Hkv}_g{g}_d{d}_GBps"] = 2 * K.numel() * K.element_size() / t / 1e9
            del K, V
        n = 4096
        A = torch.randn(n, n, device=dev, dtype=dtype)
        Bm = torch.randn(n, n, device=dev, dtype=dtype)
        t = timeit(lambda: A @ Bm, reps=10)
        res["gemm_TFLOPs"] = 2 * n ** 3 / t / 1e12
        A32, B32 = A.float(), Bm.float()
        t = timeit(lambda: A32 @ B32, reps=10)
        res["gemm_fp32_TFLOPs"] = 2 * n ** 3 / t / 1e12
    res.update(device=dev, dtype=str(dtype), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump(res, open(out_json, "w"), indent=1)
    print(json.dumps(res, indent=1))


def bench_shapes(dev, dtype, out_json, S=16384, B=4):
    """Decode-attention bandwidth at each measured model's own (H_kv, g, d) shape. These per-shape efficiencies
    are kernel micro-benchmarks (no TPOT data) and give the a-priori attention roof per model."""
    import sys
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from kvroofline import get_model
    F = torch.nn.functional
    res = {}
    for key in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "smollm2-1.7b", "tinyllama-1.1b"):
        m = get_model(key)
        L = 8                                                     # 8 layers' worth of distinct caches: no reuse
        Ks = [torch.randn(B, m.n_kv_heads, S, m.head_dim, device=dev, dtype=dtype) for _ in range(L)]
        Vs = [torch.randn_like(k) for k in Ks]
        q = torch.randn(B, m.n_kv_heads, m.g, m.head_dim, device=dev, dtype=dtype)
        fn = lambda: [F.scaled_dot_product_attention(q, k, v) for k, v in zip(Ks, Vs)]  # noqa: E731
        for _ in range(3):
            fn()
        sync(dev)
        ts = []
        for _ in range(15):
            t0 = time.perf_counter()
            fn()
            sync(dev)
            ts.append(time.perf_counter() - t0)
        nbytes = 2 * L * Ks[0].numel() * Ks[0].element_size()
        res[key] = dict(GBps=nbytes / statistics.median(ts) / 1e9, n_kv_heads=m.n_kv_heads, g=m.g, d=m.head_dim)
        print(key, f"{res[key]['GBps']:.1f} GB/s")
        del Ks, Vs
    json.dump(res, open(out_json, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id")
    ap.add_argument("--key", default="")
    ap.add_argument("--hw", default="m5", help="kvroofline hardware key written to the CSV")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    ap.add_argument("--S", type=int, nargs="+", default=[1024, 4096, 16384])
    ap.add_argument("--B", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--max-tokens", type=int, default=262144, help="skip (S,B) with S*B above this (memory)")
    ap.add_argument("--max-kv-gb", type=float, default=8.0, help="skip (S,B) whose KV cache exceeds this")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3, help="independent timing blocks per point (spread)")
    ap.add_argument("--check", action="store_true", help="verify logits against the HF model first")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--quest", type=int, nargs="*", default=[], help="also time Quest decode at these budgets "
                    "(page index read + top-k page gather + attention); rows get evict columns")
    ap.add_argument("--quest-page", type=int, default=16)
    ap.add_argument("--layout3d", action="store_true", help="HF-style [B,1,H] activations (reproduces the MPS "
                    "per-sequence weight re-streaming); backend label gets a '-3d' suffix")
    ap.add_argument("--bench-out", default="data/raw/bench_m5.json")
    ap.add_argument("--bench-shapes", action="store_true", help="attention bandwidth at each model's own shape")
    ap.add_argument("--out", default="data/measurements_m5.csv")
    a = ap.parse_args()

    import torch
    dev = pick_device(a.device)
    dtype = getattr(torch, a.dtype)
    if a.bench:
        bench(dev, dtype, a.bench_out)
        return
    if a.bench_shapes:
        bench_shapes(dev, dtype, a.bench_out.replace(".json", "_shapes.json"))
        return
    from transformers import AutoModelForCausalLM, AutoTokenizer
    hf = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=dtype).to(dev).eval()
    dec = Decoder(hf, dev, dtype, layout3d=a.layout3d)
    n_params = sum(p.numel() for p in hf.parameters())
    log = dict(model_id=a.model_id, key=a.key, device=dev, dtype=a.dtype, params=n_params, layout3d=a.layout3d,
               L=dec.L, Hq=dec.Hq, Hkv=dec.Hkv, d=dec.d, time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if a.check:
        tok = AutoTokenizer.from_pretrained(a.model_id)
        ids = tok("The roofline model bounds attainable performance by peak compute and memory bandwidth, so",
                  return_tensors="pt").input_ids
        rel, agree, top5 = check_against_hf(hf, dec, ids, dev)
        log["check"] = dict(rel_logit_err=rel, argmax_agree=agree, top5_overlap=top5)
        print(f"check vs HF: relative logit error {rel:.4f}, argmax agree {agree:.0%}, top-5 overlap {top5}/5")
        if top5 < 4:
            raise SystemExit("decoder does not match the HF model; refusing to time it")

    rows, pts = [], []
    for S in a.S:
        for B in a.B:
            kv_gb = 2 * dec.L * dec.Hkv * dec.d * 2 * S * B / 1e9
            if S * B > a.max_tokens or kv_gb > a.max_kv_gb:
                print(f"S={S} B={B}: skipped (S*B {S * B} or KV {kv_gb:.1f} GB over limit)")
                continue
            for bud in [0] + [b for b in a.quest if b < S]:
                dec.quest_budget, dec.quest_page = bud, a.quest_page
                dec.alloc(B, S)                               # exactly S slots: attention reads a contiguous cache
                toks = torch.randint(100, hf.config.vocab_size - 100, (B,), device=dev)
                blocks = []
                with torch.inference_mode():
                    for _ in range(a.warmup):
                        dec.step(toks, S - 1)                     # new token written into the last slot
                    sync(dev)
                    per = max(1, a.steps // a.repeats)
                    for _ in range(a.repeats):
                        t0 = time.perf_counter()
                        for _ in range(per):
                            dec.step(toks, S - 1)
                        sync(dev)
                        blocks.append((time.perf_counter() - t0) / per * 1e3)
                tpot = statistics.median(blocks)
                spread = (max(blocks) - min(blocks)) / 2
                lab = f"  quest-{bud}" if bud else ""
                print(f"S={S:>7,} B={B:>2}{lab}: TPOT {tpot:8.3f} ms  (+/- {spread:.3f})")
                rows.append([a.key, a.hw, 1, S, B, 16, 0, f"local-{dev}" + ("-3d" if a.layout3d else ""),
                             f"{tpot:.4f}", f"{spread:.4f}", "", "", "", "quest" if bud else "none", bud])
                pts.append(dict(S=S, B=B, quest_budget=bud, tpot_ms=tpot, blocks_ms=blocks))
                dec.cache = dec.index = None
                if dev == "mps":
                    torch.mps.empty_cache()
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "hw", "n_chips", "S", "B", "kv_bits", "group", "backend", "tpot_ms", "tpot_std_ms",
                        "peak_mem_gb", "energy_mj_per_token", "hbm_gb_per_step", "evict_policy", "evict_budget"])
        w.writerows(rows)
    os.makedirs("data/raw", exist_ok=True)
    log["points"] = pts
    with open("data/raw/local_runs.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    print("appended", len(rows), "rows to", a.out)


if __name__ == "__main__":
    main()
