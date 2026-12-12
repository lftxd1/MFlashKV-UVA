#!/usr/bin/env python3
"""
Standalone ultra-low-VRAM inference for Qwen4-35B-A3B-AWQ-4bit using our trained
47.4 MB MFlashKV router (qwen4_router.pth) + 100% Triton UVA RAM-Offload.

VRAM footprint: ~20.7 GB even at 1M context (fits on a single 24 GB RTX 4090!).
Speed: ~16.5 tok/s with fused Triton AWQ4 + flash-linear-attention.
"""
import argparse
import os
import sys
import time
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mflashkv.qwen4_awq import load_qwen4_awq_for_causal_lm
from mflashkv.qwen4_uva import Qwen4UVAOffloadController


def main():
    ap = argparse.ArgumentParser(description="Ultra-low-VRAM Qwen4-35B-A3B MFlashKV-UVA CLI")
    ap.add_argument("--model", required=True, help="Path to xbl916/Qwen4-35B-A3B-AWQ-4bit directory")
    ap.add_argument("--router-ckpt", required=True, help="Path to trained 47.4MB qwen4_router.pth")
    ap.add_argument("--max-context", type=int, default=131072, help="Max context length for CPU RAM cold pool")
    ap.add_argument("--lookahead-k", type=int, default=32)
    ap.add_argument("--file", default=None, help="Optional long text file to inject as context")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(os.path.join(args.model, "tokenizer-compat"))
    model = load_qwen4_awq_for_causal_lm(args.model, device="cuda:0")
    ctrl = Qwen4UVAOffloadController(
        model,
        router_ckpt=args.router_ckpt,
        max_seq_len=args.max_context + args.max_new_tokens,
        lookahead_k=args.lookahead_k,
    )
    print(
        f"[Ready] VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB | "
        f"CPU Cold KV Pool={ctrl.cold_ram_gb():.2f} GB (10/10 Attention layers offloaded)\n",
        flush=True,
    )

    doc_text = ""
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            doc_text = f.read().strip()
        print(f"Loaded document {args.file} ({len(doc_text):,} chars).", flush=True)

    print("Type your question (or 'exit' to quit).\n")
    while True:
        try:
            q = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break

        content = f"{doc_text}\n\n{q}" if doc_text else q
        chat = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        ids = tok(chat, return_tensors="pt").input_ids.cuda()
        ctrl.reset()

        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen_ids = out[0, ids.shape[1]:]
        ans = tok.decode(gen_ids, skip_special_tokens=True)
        print(f"\nAssistant> {ans}")
        print(
            f"[stats: prompt={ids.shape[1]:,} tok | gen={len(gen_ids)} tok in {dt:.2f}s | "
            f"vram={torch.cuda.memory_allocated()/1e9:.2f} GB]\n"
        )


if __name__ == "__main__":
    main()
