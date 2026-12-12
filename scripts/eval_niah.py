#!/usr/bin/env python3
"""
Evaluate MFlashKV on Single-Key / Multi-Key / OOD Needle-in-a-Haystack (4K-32K+).

Modes:
  dense       : Standard full-attention baseline
  zero        : Untrained random router (lower bound)
  oracle      : Force ground-truth needle block into sparse window (upper bound)
  sparse      : Trained router in VRAM sparse mode
  uva_offload : Trained router with CPU Pinned RAM cold warehouse + Triton UVA async prefetch
"""
import argparse
import json
import os
import random
import string
import sys
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mflashkv import MFlashForCausalLM, MFlashUVAOffloadEngine

IN_FILLER = [
    "The garden was filled with flowers of every color, and bees moved lazily from bloom to bloom.",
    "She remembered the old days when the town was quiet and the streets were lined with oak trees.",
    "Researchers at the university published a paper describing a new approach to renewable energy.",
    "The chef prepared a meal with fresh ingredients, carefully balancing flavors and textures.",
    "Every winter, thousands of birds migrate to the wetlands along the coast to rest and feed.",
    "He spent the afternoon reading by the window, interrupted only by the occasional passing train.",
]
OOD_FILLER = [
    "Quantum computing relies on superposition and entanglement to perform certain calculations exponentially faster.",
    "Marine biologists discovered hydrothermal vents teeming with previously unknown chemosynthetic organisms.",
    "The Renaissance sparked a revival of classical philosophy, perspective painting, and architectural symmetry.",
    "Modern lithium-iron-phosphate batteries offer improved thermal stability and longer cycle life for grid storage.",
    "Astronomers analyzed gravitational lensing arcs to map the distribution of dark matter in distant galaxy clusters.",
    "Volcanic ash clouds can alter stratospheric albedo and temporarily cool global surface temperatures.",
]


def build_niah(target_len: int, tok, rng: random.Random, nk: int = 1, ood: bool = False):
    keys = ["".join(rng.choices(string.ascii_lowercase + string.digits, k=6)) for _ in range(nk)]
    vals = ["".join(rng.choices(string.digits, k=6)) for _ in range(nk)]
    if ood:
        nds = [f"Server node {k} uses verification token {v} for maintenance." for k, v in zip(keys, vals)]
        qi = rng.randrange(nk)
        q = f"What is the verification token for server node {keys[qi]}? Output only the 6-digit number."
        pool = OOD_FILLER
    else:
        nds = [f"The secret code for {k} is {v}. Remember {k} = {v}." for k, v in zip(keys, vals)]
        qi = rng.randrange(nk)
        q = f"What is the secret code for {keys[qi]}? Answer with only the 6-digit number."
        pool = IN_FILLER

    res = sum(len(tok.encode(n, add_special_tokens=False)) for n in nds) + len(tok.encode(q, add_special_tokens=False)) + 64
    budget = max(256, target_len - res)
    f, cur = [], 0
    while cur < budget:
        s = rng.choice(pool)
        f.append(s)
        cur += len(tok.encode(s, add_special_tokens=False)) + 1

    pos = sorted(rng.sample(range(max(nk, len(f))), nk))
    for off, (p, nd) in enumerate(zip(pos, nds)):
        f.insert(p + off, nd)

    raw = " ".join(f) + "\n\n" + q
    if getattr(tok, "chat_template", None):
        prompt = tok.apply_chat_template([{"role": "user", "content": raw}], tokenize=False, add_generation_prompt=True)
    else:
        prompt = raw + "\nAnswer: "

    enc = tok.encode(prompt, add_special_tokens=False)
    vid = tok.encode(vals[qi], add_special_tokens=False)
    vpos = next((i for i in range(len(enc) - len(vid) + 1) if enc[i:i + len(vid)] == vid), None)
    return enc, vals[qi], (vpos // 16 if vpos is not None else -1)


def main():
    ap = argparse.ArgumentParser(description="Evaluate MFlashKV NIAH accuracy")
    ap.add_argument("--model", required=True, help="Path to HF model directory")
    ap.add_argument("--mode", choices=["dense", "zero", "oracle", "sparse", "uva_offload"], default="uva_offload")
    ap.add_argument("--router-ckpt", default="none", help="Path to trained router.pth or full_model.pth")
    ap.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768])
    ap.add_argument("--num-samples", type=int, default=8)
    ap.add_argument("--num-keys", type=int, default=1)
    ap.add_argument("--ood", action="store_true", help="Use out-of-distribution prompt and filler")
    ap.add_argument("--lookahead-k", type=int, default=32)
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    sparse = args.mode != "dense"
    ckpt = args.router_ckpt if args.mode in ("sparse", "uva_offload") else None
    model, _, _ = MFlashForCausalLM.from_pretrained_hf(
        args.model,
        sparse_mode="hard" if sparse else "dense",
        router_ckpt=ckpt,
        lookahead_k=args.lookahead_k,
    )
    model = model.bfloat16().cuda().eval()
    engine = MFlashUVAOffloadEngine(model, max_seq_len=max(args.lengths) + 1024) if args.mode == "uva_offload" else None

    summary = {}
    for L in args.lengths:
        ok = 0
        print(f"\n===== {args.mode} (nk={args.num_keys}, ood={args.ood}) @ L={L} =====", flush=True)
        for i in range(args.num_samples):
            rng = random.Random(42 + 1000003 * (L // 1024) + i + (1000 if args.ood else 0))
            enc, val, blk = build_niah(L, tok, rng, nk=args.num_keys, ood=args.ood)
            ids = torch.tensor([enc], device="cuda")
            with torch.inference_mode():
                if args.mode == "uva_offload":
                    g = engine.generate(ids, max_new_tokens=10, eos_token_id=tok.eos_token_id)
                elif args.mode == "oracle":
                    g = model.generate(ids, max_new_tokens=10, eos_token_id=tok.eos_token_id, oracle_block=blk)
                else:
                    g = model.generate(ids, max_new_tokens=10, eos_token_id=tok.eos_token_id)
            txt = tok.decode(g[0, len(enc):].tolist(), skip_special_tokens=True)
            hit = val in txt
            ok += hit
            print(f"  [{i+1}/{args.num_samples}] len={len(enc)} blk={blk} hit={hit} pred={txt[:25]!r}", flush=True)
        acc = round(ok / args.num_samples, 4)
        summary[str(L)] = acc
        print(f">>> {args.mode} L={L} acc={acc} ({ok}/{args.num_samples})", flush=True)

    print("\nSUMMARY:", json.dumps(summary, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"mode": args.mode, "nk": args.num_keys, "ood": args.ood, "results": summary}, f, indent=2)


if __name__ == "__main__":
    main()
