#!/usr/bin/env python3
"""
Interactive CLI chat & long-document QA powered by MFlashKV + Triton UVA RAM-Offload.

Examples:
  # General chat
  python scripts/chat.py --model /path/to/Qwen2.5-0.5B --router-ckpt checkpoints/router.pth

  # Ask questions about a long local document (32K-128K+ offloaded to CPU RAM)
  python scripts/chat.py --model /path/to/Qwen2.5-0.5B --router-ckpt checkpoints/router.pth --file long_doc.txt
"""
import argparse
import os
import sys
import time
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mflashkv import MFlashForCausalLM, MFlashUVAOffloadEngine


def main():
    ap = argparse.ArgumentParser(description="Interactive MFlashKV UVA Offload Chat")
    ap.add_argument("--model", required=True, help="Path to HF model directory")
    ap.add_argument("--router-ckpt", required=True, help="Path to Stage 1 router.pth")
    ap.add_argument("--file", default=None, help="Optional long text file to inject as document context")
    ap.add_argument("--max-context", type=int, default=131072, help="Max sequence length for RAM cold pool")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    print(f"Loading model from {args.model} + router {args.router_ckpt}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model, _, _ = MFlashForCausalLM.from_pretrained_hf(
        args.model, sparse_mode="hard", router_ckpt=args.router_ckpt, lookahead_k=32
    )
    model = model.bfloat16().cuda().eval()
    engine = MFlashUVAOffloadEngine(model, max_seq_len=args.max_context + args.max_new_tokens)

    doc_text = ""
    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            doc_text = f.read().strip()
        print(f"Loaded document {args.file} ({len(doc_text):,} chars).", flush=True)

    print("Ready! Type your question (or 'exit' to quit).\n")
    while True:
        try:
            q = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break

        content = f"{doc_text}\n\n{q}" if doc_text else q
        if getattr(tok, "chat_template", None):
            prompt = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        else:
            prompt = content + "\nAssistant: "

        enc = tok.encode(prompt, add_special_tokens=False)
        ids = torch.tensor([enc], device="cuda")

        t0 = time.perf_counter()
        logits = engine.prefill(ids, chunk_size=4096)
        torch.cuda.synchronize()
        pf_s = time.perf_counter() - t0

        nxt = logits[:, -1:].argmax(-1)
        gen_ids = [int(nxt.item())]
        t1 = time.perf_counter()
        for _ in range(args.max_new_tokens - 1):
            if int(nxt.item()) == tok.eos_token_id:
                break
            logits = engine.decode_step(nxt)
            nxt = logits[:, -1:].argmax(-1)
            gen_ids.append(int(nxt.item()))
        torch.cuda.synchronize()
        dec_s = time.perf_counter() - t1

        ans = tok.decode(gen_ids, skip_special_tokens=True)
        tps = len(gen_ids) / max(dec_s, 1e-6)
        print(f"\nAssistant> {ans}")
        print(f"[stats: prompt={len(enc):,} tok | prefill={pf_s:.2f}s | gen={len(gen_ids)} tok @ {tps:.1f} tok/s | vram={torch.cuda.memory_allocated()/1e6:.0f}MB]\n")


if __name__ == "__main__":
    main()
