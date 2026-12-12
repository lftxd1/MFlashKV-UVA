#!/usr/bin/env python3
"""
Benchmark VRAM footprint and Decode throughput across 32K / 128K / 1M contexts:
  Vanilla HuggingFace Dense vs MFlashKV + Triton UVA RAM-Offload.

Each benchmark runs in an isolated subprocess for clean VRAM peak measurement.
For 1M+, uses direct KV allocation mode (--fast-1m) to measure exact steady VRAM
and real 1M decode throughput without waiting minutes for dense prefill.
"""
import argparse
import gc
import os
import subprocess
import sys
import time
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def run_hf(model_dir: str, seq_len: int, decode_steps: int, direct_alloc: bool):
    from transformers import AutoModelForCausalLM
    from transformers.cache_utils import DynamicCache

    m = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    model_mb = torch.cuda.memory_allocated() / 1e6
    n_layers = m.config.num_hidden_layers
    hkv = m.config.num_key_value_heads
    hd = getattr(m.config, "head_dim", m.config.hidden_size // m.config.num_attention_heads)

    try:
        with torch.inference_mode():
            prefill_s = None
            if direct_alloc:
                pkv = DynamicCache()
                for i in range(n_layers):
                    k = torch.full((1, hkv, seq_len, hd), 0.01, dtype=torch.bfloat16, device="cuda")
                    v = torch.full((1, hkv, seq_len, hd), 0.01, dtype=torch.bfloat16, device="cuda")
                    pkv.update(k, v, i)
                cur = torch.tensor([[1000]], device="cuda")
            else:
                ids = torch.randint(100, 10000, (1, seq_len), device="cuda")
                pkv = DynamicCache()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for s in range(0, seq_len, 4096):
                    o = m(ids[:, s:min(s + 4096, seq_len)], past_key_values=pkv, use_cache=True)
                    pkv = o.past_key_values
                    if s + 4096 >= seq_len:
                        cur = o.logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                prefill_s = time.perf_counter() - t0

            for _ in range(3):
                o = m(cur, past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                cur = o.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            del o
            gc.collect()
            torch.cuda.empty_cache()
            steady_mb = torch.cuda.memory_allocated() / 1e6
            peak_mb = torch.cuda.max_memory_allocated() / 1e6

            t1 = time.perf_counter()
            for _ in range(decode_steps):
                o = m(cur, past_key_values=pkv, use_cache=True)
                pkv = o.past_key_values
                cur = o.logits[:, -1:].argmax(-1)
            torch.cuda.synchronize()
            dec_ms = (time.perf_counter() - t1) * 1000 / decode_steps
            pf_str = f"prefill={prefill_s:.2f}s | " if prefill_s is not None else ""
            print(
                f"[hf_dense]   L={seq_len:>7d} | steady_vram={steady_mb:>6.0f}MB (kv={steady_mb-model_mb:>5.0f}MB) | "
                f"peak={peak_mb:>6.0f}MB | {pf_str}decode={dec_ms:>6.2f}ms/tok ({1000/dec_ms:>5.1f} tok/s)",
                flush=True,
            )
    except torch.cuda.OutOfMemoryError:
        print(f"[hf_dense]   L={seq_len:>7d} | OOM!", flush=True)


def run_uva(model_dir: str, router_ckpt: str, seq_len: int, decode_steps: int, direct_alloc: bool):
    from mflashkv import MFlashForCausalLM, MFlashUVAOffloadEngine

    m, _, _ = MFlashForCausalLM.from_pretrained_hf(
        model_dir, sparse_mode="hard", router_ckpt=router_ckpt, lookahead_k=32
    )
    m = m.bfloat16().cuda().eval()
    model_mb = torch.cuda.memory_allocated() / 1e6
    engine = MFlashUVAOffloadEngine(m, max_seq_len=seq_len + 256)

    prefill_s = None
    if direct_alloc:
        nb = seq_len // engine.bs
        for i in range(engine.sparse_after):
            engine.dense_kv[i] = (
                torch.full((1, engine.hkv, seq_len, engine.hd), 0.01, dtype=torch.bfloat16, device="cuda"),
                torch.full((1, engine.hkv, seq_len, engine.hd), 0.01, dtype=torch.bfloat16, device="cuda"),
            )
        for i in range(engine.sparse_after, engine.n_layers):
            engine.cold_k[i].fill_(0.01)
            engine.cold_v[i].fill_(0.01)
            engine.bi_cache[i] = torch.randn(
                (1, nb, m.config.route_heads, m.config.route_head_dim), dtype=torch.bfloat16, device="cuda"
            )
        engine.num_full_blocks = nb
        engine.cur_seq_len = seq_len
        cur = torch.tensor([[1000]], device="cuda")
    else:
        ids = torch.randint(100, 10000, (1, seq_len), device="cuda")
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = engine.prefill(ids, chunk_size=4096)
        torch.cuda.synchronize()
        prefill_s = time.perf_counter() - t0
        cur = logits[:, -1:].argmax(-1)

    for _ in range(3):
        logits = engine.decode_step(cur)
        cur = logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    steady_mb = torch.cuda.memory_allocated() / 1e6
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    cold_gb = engine.cold_ram_bytes() / 1e9

    t1 = time.perf_counter()
    for _ in range(decode_steps):
        logits = engine.decode_step(cur)
        cur = logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t1) * 1000 / decode_steps
    pf_str = f"prefill={prefill_s:.2f}s | " if prefill_s is not None else ""
    print(
        f"[mflash_uva] L={seq_len:>7d} | steady_vram={steady_mb:>6.0f}MB (kv+idx={steady_mb-model_mb:>4.0f}MB, ram={cold_gb:.2f}GB) | "
        f"peak={peak_mb:>6.0f}MB | {pf_str}decode={dec_ms:>6.2f}ms/tok ({1000/dec_ms:>5.1f} tok/s)",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser(description="Benchmark 32K/128K/1M VRAM and Decode Speed")
    ap.add_argument("--model", required=True)
    ap.add_argument("--router-ckpt", default="none")
    ap.add_argument("--lengths", type=int, nargs="+", default=[32768, 131072, 1048576])
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--sub-mode", choices=["all", "hf", "uva"], default="all")
    ap.add_argument("--direct-alloc", action="store_true")
    args = ap.parse_args()

    if args.sub_mode == "all":
        for L in args.lengths:
            print(f"\n================ L = {L:,} ================", flush=True)
            use_direct = args.direct_alloc or (L >= 262144)
            for sm in ("hf", "uva"):
                cmd = [
                    sys.executable, __file__,
                    "--model", args.model,
                    "--router-ckpt", args.router_ckpt,
                    "--lengths", str(L),
                    "--decode-steps", str(args.decode_steps),
                    "--sub-mode", sm,
                ]
                if use_direct:
                    cmd.append("--direct-alloc")
                subprocess.run(cmd, check=False)
    elif args.sub_mode == "hf":
        run_hf(args.model, args.lengths[0], args.decode_steps, args.direct_alloc)
    else:
        run_uva(args.model, args.router_ckpt, args.lengths[0], args.decode_steps, args.direct_alloc)


if __name__ == "__main__":
    main()
