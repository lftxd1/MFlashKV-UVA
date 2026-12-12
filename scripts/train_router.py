#!/usr/bin/env python3
"""
Train MFlashKV lookahead routers for any Qwen2 / Llama / Mistral model.

Recommended default (--stage 1):
  Freezes the base model completely and trains only the lightweight lookahead
  routers (~1-2% params) using unsupervised grad_kv Taylor gradient attribution.
  Preserves 100% of the base model's general chat/coding abilities.

Example:
  python scripts/train_router.py --model /path/to/Qwen2.5-0.5B --out checkpoints/qwen0.5b_router
"""
import argparse
import os
import random
import string
import sys
import time
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mflashkv import MFlashForCausalLM, compute_grad_kv_route_loss

FILLER = [
    "The garden was filled with flowers of every color, and bees moved lazily from bloom to bloom.",
    "She remembered the old days when the town was quiet and the streets were lined with oak trees.",
    "Researchers at the university published a paper describing a new approach to renewable energy.",
    "The chef prepared a meal with fresh ingredients, carefully balancing flavors and textures.",
    "Every winter, thousands of birds migrate to the wetlands along the coast to rest and feed.",
    "He spent the afternoon reading by the window, interrupted only by the occasional passing train.",
    "The museum housed a remarkable collection of artifacts from ancient civilizations around the world.",
    "Clouds gathered on the horizon, and the first drops of rain began to fall on the dusty road.",
    "A gentle breeze swept across the valley as the morning sun cleared the mountain ridge.",
    "Engineers inspected the bridge structure thoroughly before approving it for heavy traffic.",
]
NEEDLE = "The secret code for {key} is {val}. Remember {key} = {val}."
QUESTION = "What is the secret code for {key}? Answer with only the 6-digit number."


def format_prompt(tok, raw: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template(
            [{"role": "user", "content": raw}], tokenize=False, add_generation_prompt=True
        )
    return raw + "\nAnswer: "


def make_sample(seq_len: int, tok, rng: random.Random, nk_choices=(1, 2, 4)):
    nk = rng.choice(nk_choices)
    keys = ["".join(rng.choices(string.ascii_lowercase + string.digits, k=6)) for _ in range(nk)]
    vals = ["".join(rng.choices(string.digits, k=6)) for _ in range(nk)]
    nds = [NEEDLE.format(key=k, val=v) for k, v in zip(keys, vals)]
    qi = rng.randrange(nk)
    q = QUESTION.format(key=keys[qi])

    res = sum(len(tok.encode(n, add_special_tokens=False)) for n in nds)
    res += len(tok.encode(q, add_special_tokens=False)) + 64
    budget = max(256, seq_len - res)

    f, cur = [], 0
    while cur < budget:
        s = rng.choice(FILLER)
        f.append(s)
        cur += len(tok.encode(s, add_special_tokens=False)) + 1

    lo = min(4, max(0, len(f) // 10))
    hi = max(lo + nk, len(f) - 4)
    pos = sorted(rng.sample(range(lo, hi), min(nk, hi - lo)))
    for off, (p, nd) in enumerate(zip(pos, nds)):
        f.insert(p + off, nd)

    chat = format_prompt(tok, " ".join(f) + "\n\n" + q)
    prompt_ids = tok.encode(chat, add_special_tokens=False)
    ans_ids = tok.encode(vals[qi], add_special_tokens=False)

    # Needle block position used strictly for monitoring hit-rate (never in loss!)
    vpos = next(
        (i for i in range(len(prompt_ids) - len(ans_ids) + 1) if prompt_ids[i:i + len(ans_ids)] == ans_ids),
        None,
    )
    return prompt_ids, ans_ids, (vpos // 16 if vpos is not None else -1)


def train_stage1(args, model, tok):
    model.set_sparse_mode("dense")
    for n, p in model.named_parameters():
        p.requires_grad_("indexer" in n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[Stage 1] Trainable router params: {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    rng = random.Random(args.seed)
    lengths = [int(x) for x in args.seq_lens.split(",")]
    t0 = time.time()
    hit_hist = []

    for step in range(1, args.steps + 1):
        prompt_ids, ans_ids, nblk = make_sample(rng.choice(lengths), tok, rng)
        full_ids = prompt_ids + ans_ids
        ans_start = len(prompt_ids)
        ids = torch.tensor([full_ids], device="cuda")
        S = ids.shape[1]
        bs = model.config.block_size
        nb = S // bs

        # 1) Unsupervised teacher pass via LM CE loss -> grad_kv attribution
        model.eval()
        h, _, h_mids, kv_caps = model.model(ids, use_cache=False, capture_for_distill=True)
        logits = model.lm_head(h)
        ce_loss = F.cross_entropy(logits[0, ans_start - 1:S - 1].float(), ids[0, ans_start:S])
        ce_loss.backward()

        grad_imps, k_raws, v_raws = {}, {}, {}
        for L in range(model.config.sparse_after_layer, model.config.num_hidden_layers):
            cap = kv_caps[L]
            k_t, v_t = cap["k"].detach().float(), cap["v"].detach().float()
            gk, gv = cap["k"].grad.float(), cap["v"].grad.float()
            tok_imp = ((gk * k_t).abs() + (gv * v_t).abs()).sum(dim=(1, 3))
            grad_imps[L] = tok_imp[:, :nb * bs].reshape(1, nb, bs).sum(dim=-1).detach()
            k_raws[L], v_raws[L] = cap["k_raw"], cap["v_raw"]
        del h, logits, kv_caps

        # 2) Train lookahead routers
        model.train()
        opt.zero_grad(set_to_none=True)
        losses, l_hits, l_tot = [], 0, 0
        off = model.config.lookahead_offset
        for L in range(model.config.sparse_after_layer, model.config.num_hidden_layers):
            idxr = model.model.layers[L].indexer
            bi = idxr.build_block_index(k_raws[L], v_raws[L])
            pred_sc = idxr.predict_scores(h_mids[L - off][:, ans_start - 1:S - 1, :], bi)
            losses.append(
                compute_grad_kv_route_loss(
                    pred_sc,
                    grad_imps[L],
                    sink=model.config.sink_blocks,
                    local=model.config.local_blocks,
                    pos_k=4,
                    neg_skip=16,
                    tau=args.tau,
                    margin=1.5,
                )
            )
            if model.config.sink_blocks <= nblk < nb - model.config.local_blocks:
                with torch.no_grad():
                    sc0 = pred_sc[0, 0].clone()
                    sc0[:model.config.sink_blocks] = -1e4
                    sc0[nb - model.config.local_blocks:] = -1e4
                    l_hits += int(nblk in sc0.topk(min(model.config.lookahead_k, nb)).indices.tolist())
                    l_tot += 1

        route_loss = torch.stack(losses).mean()
        route_loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if l_tot > 0:
            hit_hist.append(l_hits / l_tot)
        if step % args.log_every == 0 or step == 1:
            rec = sum(hit_hist[-20:]) / max(1, len(hit_hist[-20:]))
            print(
                f"[Stage1 {step}/{args.steps}] route_loss={route_loss.item():.4f} "
                f"teacher_ce={ce_loss.item():.4f} top{model.config.lookahead_k}_hit={rec:.3f} "
                f"S={S} lr={sched.get_last_lr()[0]:.2e} sec/step={(time.time()-t0)/step:.2f}",
                flush=True,
            )


def train_stage2(args, model, tok):
    """Optional Stage 2: decode-aligned hard-sparse adaptation (use mixed data for chat models)."""
    model.set_sparse_mode("hard")
    for n, p in model.named_parameters():
        p.requires_grad_("indexer" not in n and "embed" not in n)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[Stage 2] Trainable backbone params: {sum(p.numel() for p in trainable)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    rng = random.Random(args.seed + 999)
    lengths = [int(x) for x in args.seq_lens.split(",")]
    t0 = time.time()

    for step in range(1, args.steps + 1):
        prompt_ids, ans_ids, _ = make_sample(rng.choice(lengths), tok, rng)
        prompt_t = torch.tensor([prompt_ids], device="cuda")

        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o_pre = model(prompt_t[:, :-1], use_cache=True)
            pkv = [(k.detach(), v.detach()) for k, v in o_pre.past_key_values]

        model.train()
        opt.zero_grad(set_to_none=True)
        step_losses, correct = [], 0
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for tok_in, tok_tgt in zip([prompt_ids[-1]] + ans_ids[:-1], ans_ids):
                out = model(torch.tensor([[tok_in]], device="cuda"), past_key_values=pkv, use_cache=True)
                pkv = [(k.detach(), v.detach()) for k, v in out.past_key_values]
                logit = out.logits[0, -1].float()
                step_losses.append(F.cross_entropy(logit.unsqueeze(0), torch.tensor([tok_tgt], device="cuda")))
                correct += int(logit.argmax().item() == tok_tgt)
            loss = torch.stack(step_losses).mean()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()

        if step % args.log_every == 0 or step == 1:
            print(
                f"[Stage2 {step}/{args.steps}] loss={loss.item():.4f} tok_acc={correct/len(ans_ids):.2f} "
                f"L={len(prompt_ids)} lr={sched.get_last_lr()[0]:.2e} sec/step={(time.time()-t0)/step:.2f}",
                flush=True,
            )


def main():
    ap = argparse.ArgumentParser(description="Train MFlashKV lookahead routers")
    ap.add_argument("--model", required=True, help="Path to HuggingFace safetensors model directory")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1, help="1=router-only (recommended), 2=decode adaptation")
    ap.add_argument("--router-ckpt", default="none", help="Existing router checkpoint (required for stage 2)")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seq-lens", default="2048,4096,6144")
    ap.add_argument("--lookahead-k", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--out", required=True, help="Output directory for final.pth")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.lr is None:
        args.lr = 5e-4 if args.stage == 1 else 1e-5

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    model, _, _ = MFlashForCausalLM.from_pretrained_hf(
        args.model,
        sparse_mode="dense" if args.stage == 1 else "hard",
        router_ckpt=args.router_ckpt,
        lookahead_k=args.lookahead_k,
    )

    if args.stage == 1:
        model = model.bfloat16().cuda()
        for layer in model.model.layers:
            layer.indexer.float()
        train_stage1(args, model, tok)
        save_path = os.path.join(args.out, "router.pth")
        torch.save({k: v.cpu() for k, v in model.state_dict().items() if "indexer" in k}, save_path)
    else:
        model = model.float().cuda()
        train_stage2(args, model, tok)
        save_path = os.path.join(args.out, "full_model.pth")
        torch.save({k: v.bfloat16().cpu() for k, v in model.state_dict().items()}, save_path)

    print(f"[done] Saved checkpoint to {save_path}", flush=True)


if __name__ == "__main__":
    main()
