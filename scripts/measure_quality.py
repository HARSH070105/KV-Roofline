#!/usr/bin/env python3
"""Build the quality table Q (week 5): perplexity degradation of simulated KV quantisation.

Simulation ("fake quant"): K/V projections are quantised and immediately dequantised inside the model,
so the attention sees exactly the rounding error a real INT-b KV cache would introduce. No speed claim.
  * Keys  : per-channel, groups of G *tokens* (KIVI style), applied to k_proj output = PRE-RoPE (KVQuant style)
  * Values: per-token,   groups of G *channels*
  * asymmetric uniform (min/max) quantisation with FP16 scale/zero (their bytes are in compression.py)
  * the incomplete tail group (< G tokens) of K stays full precision (a crude residual window)
Limitations: llama/qwen-style models only (needs q/k/v_proj; not MLA). StreamingLLM rows are produced here with an
attention-sink + sliding-window 4-D mask (--streaming BUDGET); Quest needs its own kernel (or `kvpress`) and is NOT
produced by this script.

Provenance (added for the final report): every row records model key, dataset, number of chunks and evaluated
tokens; contexts above the model's max_position_embeddings or longer than the corpus are refused rather than
written; a JSON log of every run is appended to data/raw/quality_runs.jsonl.
  python scripts/measure_quality.py --model-id meta-llama/Llama-3.1-8B-Instruct --key llama3.1-8b --dataset pg19 \
        --contexts 8192 32768 131072 --bits 8 4 --groups 32 64 128 --streaming 4096 --out data/quality_table_v2.csv

  python scripts/measure_quality.py --selftest
  python scripts/measure_quality.py --model-id meta-llama/Llama-3.1-8B-Instruct \
        --contexts 2048 8192 32768 --bits 8 4 2 --groups 32 64 128 --max-chunks 8 --out data/quality_table.csv

Output rows: kv_bits,group,evict_policy,evict_budget,w_bits,context,metric,delta_pct,source
"""
import argparse
import csv
import math
import os


def fake_quant(x, bits, group, axis):
    """Asymmetric uniform fake-quant of x along `axis` in groups of `group` elements.
    axis=-1: groups of channels (per-token, for V).  axis=1: groups of tokens (per-channel, for K) on [B,S,C]."""
    import torch
    levels = 2 ** bits - 1
    if axis == -1:
        B, S, C = x.shape
        g = min(group, C)
        assert C % g == 0, f"channels {C} not divisible by group {g}"
        y = x.reshape(B, S, C // g, g).float()
        mn, mx = y.amin(-1, keepdim=True), y.amax(-1, keepdim=True)
        sc = ((mx - mn) / levels).clamp_min(1e-8)
        q = torch.round((y - mn) / sc).clamp(0, levels)
        return (q * sc + mn).reshape(B, S, C).to(x.dtype)
    B, S, C = x.shape
    full = (S // group) * group
    if full == 0:
        return x
    head = x[:, :full].reshape(B, full // group, group, C).float()
    mn, mx = head.amin(2, keepdim=True), head.amax(2, keepdim=True)
    sc = ((mx - mn) / levels).clamp_min(1e-8)
    q = torch.round((head - mn) / sc).clamp(0, levels)
    deq = (q * sc + mn).reshape(B, full, C).to(x.dtype)
    return torch.cat([deq, x[:, full:]], dim=1)


def fake_fp8(x):
    """FP8 e4m3 fake-quant with one per-tensor scale (the DSE's 8-bit KV option, group = 0).
    Pure arithmetic (no float8 dtype needed, runs on MPS): scale amax to 448, keep 3 mantissa bits,
    subnormals below 2^-6, saturate at +-448."""
    import torch
    xf = x.float()
    s = (xf.abs().amax() / 448.0).clamp_min(1e-12)
    y = xf / s
    e = torch.floor(torch.log2(y.abs().clamp_min(2.0 ** -9))).clamp(-6, 8)
    step = torch.exp2(e - 3)
    yq = (torch.round(y / step) * step).clamp(-448.0, 448.0)
    return (yq * s).to(x.dtype)


def install_hooks(model, bits, group):
    """bits 8 with group 0 = FP8 e4m3 per-tensor; otherwise asymmetric INT-b in groups of `group`."""
    handles = []
    for layer in model.model.layers:
        at = layer.self_attn
        if bits == 8 and group == 0:
            handles.append(at.k_proj.register_forward_hook(lambda m, i, o: fake_fp8(o)))
            handles.append(at.v_proj.register_forward_hook(lambda m, i, o: fake_fp8(o)))
            continue
        handles.append(at.k_proj.register_forward_hook(lambda m, i, o: fake_quant(o, bits, group, axis=1)))
        handles.append(at.v_proj.register_forward_hook(lambda m, i, o: fake_quant(o, bits, group, axis=-1)))
    return handles


QUEST = {"budget": 4096, "page": 16}


def quest_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kw):
    """Quest-style query-aware page selection (Tang et al. 2024), simulated exactly in a full-sequence pass.

    Keys are split into pages of P tokens; per page the element-wise min / max key is kept (the Quest index).
    For query i the upper bound of q.k over a page is  sum_d max(q_d kmin_d, q_d kmax_d) = q+ . kmax + q- . kmin.
    Each KV head keeps the top budget/P pages by the max bound over its g query heads (so bytes read per KV head
    equal the budget, as costed in kvroofline), always including the query's own page; selection is causal.
    """
    import torch
    B, Hq, S, d = query.shape
    Hkv = key.shape[1]
    g = Hq // Hkv
    P, budget = QUEST["page"], QUEST["budget"]
    scaling = scaling if scaling is not None else d ** -0.5
    n_pages = (S + P - 1) // P
    pad = n_pages * P - S
    kf = key.float()
    if pad:
        kf = torch.cat([kf, kf[:, :, -1:].expand(B, Hkv, pad, d)], dim=2)
    kp = kf.view(B, Hkv, n_pages, P, d)
    kmin, kmax = kp.amin(3), kp.amax(3)                                     # [B,Hkv,n,d]
    q = query.float().view(B, Hkv, g, S, d)
    ub = q.clamp_min(0) @ kmax[:, :, None].transpose(-1, -2) + q.clamp_max(0) @ kmin[:, :, None].transpose(-1, -2)
    ub = ub.amax(2)                                                         # [B,Hkv,S,n]
    qi = torch.arange(S, device=query.device)
    pg = torch.arange(n_pages, device=query.device)
    valid = pg[None, :] * P <= qi[:, None]                                  # page starts at or before i
    own = pg[None, :] == (qi[:, None] // P)
    ub = ub.masked_fill(~valid, float("-inf")).masked_fill(own, float("inf"))
    k_sel = max(1, budget // P)
    if k_sel < n_pages:
        top = ub.topk(k_sel, dim=-1).indices
        sel = torch.zeros_like(ub, dtype=torch.bool).scatter_(-1, top, True) & valid
    else:
        sel = valid.expand_as(ub)
    tok = sel.repeat_interleave(P, dim=-1)[..., :S]                         # [B,Hkv,S,S]
    tok = tok & (qi[None, :] <= qi[:, None])                                # causal within the own page
    mask = tok[:, :, None].expand(B, Hkv, g, S, S).reshape(B, Hq, S, S)
    k = key[:, :, None].expand(B, Hkv, g, S, d).reshape(B, Hq, S, d)
    v = value[:, :, None].expand(B, Hkv, g, S, d).reshape(B, Hq, S, d)
    out = torch.nn.functional.scaled_dot_product_attention(query, k, v, attn_mask=mask, scale=scaling)
    return out.transpose(1, 2).contiguous(), None


def set_attention(model, impl):
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation(impl)
    else:
        model.config._attn_implementation = impl


def streaming_mask(S, budget, n_sink=4, device="cpu", dtype=None):
    """4-D additive mask for StreamingLLM: query j sees the first n_sink tokens and the last (budget - n_sink)."""
    import torch
    i = torch.arange(S, device=device)
    q, k = i[:, None], i[None, :]
    allow = (k <= q) & ((k < n_sink) | (q - k < budget - n_sink))
    m = torch.zeros(S, S, device=device, dtype=dtype or torch.float32)
    m.masked_fill_(~allow, torch.finfo(m.dtype).min)
    return m[None, None]


def perplexity(model, chunks, device, stream_budget=None, per_chunk=None):
    """Perplexity over chunks. If per_chunk is a list, the per-chunk mean NLLs are appended (paired CIs)."""
    import torch
    nll, n = 0.0, 0
    with torch.inference_mode():
        for ids in chunks:
            ids = ids.to(device)
            kw = {}
            if stream_budget:
                kw["attention_mask"] = streaming_mask(ids.size(1), stream_budget, device=device,
                                                      dtype=next(model.parameters()).dtype)
            logits = model(input_ids=ids, **kw).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1),
                                                     reduction="sum")
            nll += loss.item()
            n += ids.size(1) - 1
            if per_chunk is not None:
                per_chunk.append(loss.item() / (ids.size(1) - 1))
    return math.exp(nll / n)


def paired_ci(base_nll, nll, reps=2000, seed=0):
    """95% bootstrap CI (over chunks) of the perplexity change in %, paired by chunk."""
    import random
    rnd = random.Random(seed)
    k = len(base_nll)
    if k < 2:
        return float("nan"), float("nan")
    ds = []
    for _ in range(reps):
        idx = [rnd.randrange(k) for _ in range(k)]
        b = sum(base_nll[i] for i in idx) / k
        q = sum(nll[i] for i in idx) / k
        ds.append(100.0 * (math.exp(q - b) - 1.0))
    ds.sort()
    return ds[int(0.025 * reps)], ds[int(0.975 * reps) - 1]


def pick_device(name):
    import torch
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id")
    ap.add_argument("--contexts", type=int, nargs="+", default=[2048, 8192])
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2])
    ap.add_argument("--groups", type=int, nargs="+", default=[32, 64, 128])
    ap.add_argument("--max-chunks", type=int, default=8, help="chunks per context (eval cost control)")
    ap.add_argument("--dataset", default="wikitext", help="wikitext (WikiText-2 test, ~0.3M tokens) | pg19 (long books) | random")
    ap.add_argument("--key", default="", help="kvroofline model key written to the `model` column (e.g. llama3.1-8b)")
    ap.add_argument("--streaming", type=int, nargs="*", default=[], help="StreamingLLM budgets to evaluate (BF16 KV)")
    ap.add_argument("--pg19-books", type=int, default=50, help="number of PG-19 test books to concatenate")
    ap.add_argument("--out", default="data/quality_table_v2.csv", help="new schema (with model/dataset columns); do not append to the old file")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--dtype", default="auto", help="auto | bfloat16 | float16 (auto: float16 on GPUs without BF16)")
    ap.add_argument("--fp8", action="store_true", help="also evaluate FP8 e4m3 per-tensor KV (kv_bits 8, group 0)")
    ap.add_argument("--quest", type=int, nargs="*", default=[], help="Quest page-selection budgets (tokens)")
    ap.add_argument("--quest-page", type=int, default=16)
    ap.add_argument("--combo", nargs="*", default=[], help="quantisation settings combined with every eviction "
                    "budget, as BITSxGROUP, e.g. 4x64 4x128")
    ap.add_argument("--offset-tokens", type=int, default=0, help="skip this many corpus tokens (fresh chunks)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    try:
        from transformers import AttentionInterface
        AttentionInterface.register("quest", quest_attention)
    except ImportError:                                   # older transformers: Quest rows unavailable
        if a.quest:
            raise SystemExit("--quest needs transformers >= 4.48 (AttentionInterface)")

    if a.selftest:
        import tempfile
        from transformers import LlamaConfig, LlamaForCausalLM
        cfg = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=2, vocab_size=512, max_position_embeddings=1024)
        model, dev = LlamaForCausalLM(cfg).eval(), "cpu"
        a.contexts, a.bits, a.groups, a.max_chunks, a.dataset, a.out = [64, 128], [8, 4], [16], 2, "random", os.path.join(tempfile.gettempdir(), "selftest_quality.csv")
        tokens = torch.randint(0, 512, (1, 4096))
    else:
        dev = pick_device(a.device)
        tok = AutoTokenizer.from_pretrained(a.model_id)
        dt = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(a.dtype)
        if dt is None:   # auto: BF16 unless the CUDA device lacks it (e.g. T4)
            dt = torch.float16 if (str(dev).startswith("cuda") and torch.cuda.get_device_capability()[0] < 8) else torch.bfloat16
        model = AutoModelForCausalLM.from_pretrained(a.model_id, dtype=dt).to(dev).eval()
        from datasets import load_dataset
        if a.dataset == "pg19":
            # parquet mirror of the PG-19 test split (the original deepmind/pg19 loader is script-based)
            ds = load_dataset("emozilla/pg19-test", split="test")
            text = "\n\n".join(ds[i]["text"] for i in range(min(a.pg19_books, len(ds))))
        else:
            text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
        tokens = tok(text, return_tensors="pt").input_ids[:, a.offset_tokens:]
        max_pos = int(getattr(model.config, "max_position_embeddings", 0) or 0)
        ok = [c for c in a.contexts if not max_pos or c <= max_pos]
        for c in sorted(set(a.contexts) - set(ok)):
            print(f"context {c}: exceeds max_position_embeddings={max_pos}; refused (would be extrapolation)")
        a.contexts = ok

    rows = []
    for ctx in a.contexts:
        n = min(a.max_chunks, tokens.size(1) // ctx)
        if n == 0:
            print(f"context {ctx}: not enough tokens ({tokens.size(1)}), skipping")
            continue
        chunks = [tokens[:, i * ctx:(i + 1) * ctx] for i in range(n)]
        base_nll = []
        base = perplexity(model, chunks, dev, per_chunk=base_nll)
        print(f"ctx {ctx}: BF16 ppl {base:.3f} ({n} chunks)")
        for bits in a.bits:
            for g in a.groups:
                hs = install_hooks(model, bits, g)
                pc = []
                ppl = perplexity(model, chunks, dev, per_chunk=pc)
                for h in hs:
                    h.remove()
                d = 100.0 * (ppl / base - 1.0)
                lo, hi = paired_ci(base_nll, pc)
                print(f"  INT{bits} g{g}: ppl {ppl:.3f}  delta {d:+.3f}%  95% CI [{lo:+.3f}, {hi:+.3f}]")
                rows.append([bits, g, "none", 0, 16, ctx, "ppl_delta", f"{d:.4f}",
                             "selftest" if a.selftest else "measured", a.key, a.dataset, n, n * ctx,
                             f"{lo:.4f}", f"{hi:.4f}", f"{base:.4f}"])
        quant_cfgs = [(16, 0)] + [tuple(int(v) for v in c.split("x")) for c in a.combo]
        if a.fp8:
            hs = install_hooks(model, 8, 0)
            pc = []
            ppl = perplexity(model, chunks, dev, per_chunk=pc)
            for h in hs:
                h.remove()
            d = 100.0 * (ppl / base - 1.0)
            lo, hi = paired_ci(base_nll, pc)
            print(f"  FP8 e4m3: ppl {ppl:.3f}  delta {d:+.3f}%  95% CI [{lo:+.3f}, {hi:+.3f}]")
            rows.append([8, 0, "none", 0, 16, ctx, "ppl_delta", f"{d:.4f}",
                         "selftest" if a.selftest else "measured", a.key, a.dataset, n, n * ctx,
                         f"{lo:.4f}", f"{hi:.4f}", f"{base:.4f}"])
        for pol, buds in (("streaming", a.streaming), ("quest", a.quest)):
            for bud in buds:
                if bud >= ctx:
                    continue
                for bits, grp in quant_cfgs:
                    hs = install_hooks(model, bits, grp) if bits < 16 else []
                    pc = []
                    if pol == "quest":
                        QUEST.update(budget=bud, page=a.quest_page)
                        set_attention(model, "quest")
                        ppl = perplexity(model, chunks, dev, per_chunk=pc)
                        set_attention(model, "sdpa")
                    else:
                        ppl = perplexity(model, chunks, dev, stream_budget=bud, per_chunk=pc)
                    for h in hs:
                        h.remove()
                    d = 100.0 * (ppl / base - 1.0)
                    lo, hi = paired_ci(base_nll, pc)
                    lab = f"{pol}-{bud}" + (f" + INT{bits} g{grp}" if bits < 16 else "")
                    print(f"  {lab}: ppl {ppl:.3f}  delta {d:+.3f}%  95% CI [{lo:+.3f}, {hi:+.3f}]")
                    rows.append([bits, grp, pol, bud, 16, ctx, "ppl_delta", f"{d:.4f}",
                                 "selftest" if a.selftest else "measured", a.key, a.dataset, n, n * ctx,
                                 f"{lo:.4f}", f"{hi:.4f}", f"{base:.4f}"])
    new = not os.path.exists(a.out) or os.path.getsize(a.out) == 0
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["kv_bits", "group", "evict_policy", "evict_budget", "w_bits", "context", "metric",
                        "delta_pct", "source", "model", "dataset", "n_chunks", "n_tokens", "ci_lo", "ci_hi",
                        "base_ppl"])
        w.writerows(rows)
    import json
    import time
    os.makedirs("data/raw", exist_ok=True)
    with open("data/raw/quality_runs.jsonl", "a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "model_id": a.model_id, "key": a.key,
                            "dataset": a.dataset, "contexts": a.contexts, "rows": rows}) + "\n")
    print("appended", len(rows), "rows to", a.out)


if __name__ == "__main__":
    main()
