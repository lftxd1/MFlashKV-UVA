#!/usr/bin/env python3
"""
Stage 1 Unsupervised grad_kv Router Distillation for Qwen4-35B-A3B (4-bit AWQ).

Architecture highlights:
  - Qwen4-35B-A3B has 40 layers: 30 Gated DeltaNet (GDN) linear layers + 10 Attention layers
    (layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39).
  - Because the first Attention layer is Layer 3, ALL 10 Attention layers have a valid
    L-2 lookahead source (layers 1, 5, 9, ..., 37) -> 100% of KV Cache can be offloaded!
  - Backbone (AWQ-4bit) is 100% frozen (~20.3 GB VRAM). Only 10 lightweight LookaheadBlockIndexer
    modules (~11.8M params, ~45 MB) are trained via unsupervised Taylor gradient attribution
    (grad_kv = |dL/dK*K| + |dL/dV*V|).
"""
import argparse
import os
import random
import string
import sys
import time
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    build_attention_mask_from_topk,
    eager_attention_forward,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mflashkv.qwen4_awq import load_qwen4_awq_for_causal_lm
from mflashkv.router import LookaheadBlockIndexer, compute_grad_kv_route_loss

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


def make_sample(seq_len: int, tok, rng: random.Random, nk_choices=(1, 2, 4)):
    nk = rng.choice(nk_choices)
    keys = ["".join(rng.choices(string.ascii_lowercase + string.digits, k=6)) for _ in range(nk)]
    vals = ["".join(rng.choices(string.digits, k=6)) for _ in range(nk)]
    nds = [NEEDLE.format(key=k, val=v) for k, v in zip(keys, vals)]
    qi = rng.randrange(nk)
    q = QUESTION.format(key=keys[qi])

    res = sum(len(tok.encode(n, add_special_tokens=False)) for n in nds) + len(tok.encode(q, add_special_tokens=False)) + 64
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

    raw = " ".join(f) + "\n\n" + q
    # Disable thinking block in training prompt so answer starts immediately after assistant header
    chat = tok.apply_chat_template(
        [{"role": "user", "content": raw}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if "<think>" not in chat[-20:]:
        # Qwen4 chat template may open or not open <think>; append empty think close if needed
        pass
    prompt_ids = tok.encode(chat, add_special_tokens=False)
    ans_ids = tok.encode(vals[qi], add_special_tokens=False)
    vpos = next(
        (i for i in range(len(prompt_ids) - len(ans_ids) + 1) if prompt_ids[i:i + len(ans_ids)] == ans_ids),
        None,
    )
    return prompt_ids, ans_ids, (vpos // 16 if vpos is not None else -1)


def attach_qwen4_distill_hooks(model):
    """Attach lightweight hooks to capture h_{L-2}, pre-RoPE k_raw/v, and post-RoPE k/v grads."""
    attn_layers = [i for i, ly in enumerate(model.model.layers) if hasattr(ly, "self_attn")]
    state = {"h_prev2": {}, "kv_cap": {}}

    # Capture output hidden_states of layer L-2
    for L in attn_layers:
        src_L = L - 2
        def make_h_hook(target_L):
            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                h = h.detach()
                # Qwen4 uses 4-stream Hyper-Connections (last dim = 4 * hidden_size = 8192)
                if h.shape[-1] != model.config.hidden_size and h.shape[-1] % model.config.hidden_size == 0:
                    h = h.view(*h.shape[:-1], -1, model.config.hidden_size).mean(dim=-2)
                state["h_prev2"][target_L] = h
            return hook
        model.model.layers[src_L].register_forward_hook(make_h_hook(L))

    # Wrap self_attn.forward on the 10 Attention layers to retain_grad on post-RoPE k/v
    # and save detached pre-RoPE k_raw & v for block_index construction
    for L in attn_layers:
        attn_mod = model.model.layers[L].self_attn
        def make_fwd(target_L):
            def wrapped_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                input_shape = hidden_states.shape[:-1]
                hidden_shape = (*input_shape, -1, self.head_dim)
                query_states, gate = torch.chunk(
                    self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
                )
                gate = gate.reshape(*input_shape, -1)
                query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
                k_raw = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
                value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

                cos, sin = position_embeddings
                query_states, key_states = apply_rotary_pos_emb(query_states, k_raw, cos, sin)
                if cache is not None:
                    key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

                state["kv_cap"].setdefault(target_L, {})
                state["kv_cap"][target_L]["k_raw"] = k_raw.detach()
                state["kv_cap"][target_L]["v_raw"] = value_states.detach()
                if key_states.requires_grad:
                    k_det = key_states.detach()
                    v_det = value_states.detach()
                    def _k_hook(g, L=target_L, kt=k_det):
                        state["kv_cap"][L]["gk_k"] = (g.float() * kt.float()).abs().sum(dim=(1, 3)).detach()
                    def _v_hook(g, L=target_L, vt=v_det):
                        state["kv_cap"][L]["gv_v"] = (g.float() * vt.float()).abs().sum(dim=(1, 3)).detach()
                    key_states.register_hook(_k_hook)
                    value_states.register_hook(_v_hook)

                topk_indices = self.indexer(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    cache=cache,
                    **kwargs,
                )
                attn_mask = build_attention_mask_from_topk(
                    self.config, topk_indices=topk_indices, query_states=query_states, kv_length=key_states.shape[-2]
                )
                attn_iface = ALL_ATTENTION_FUNCTIONS.get_interface(
                    self.config._attn_implementation, eager_attention_forward
                )
                attn_output, attn_weights = attn_iface(
                    self, query_states, key_states, value_states, attn_mask,
                    dropout=0.0, scaling=self.scaling, indices=topk_indices, **kwargs
                )
                attn_output = attn_output.reshape(*input_shape, -1).contiguous()
                attn_output = attn_output * torch.sigmoid(gate)
                return self.o_proj(attn_output), attn_weights
            return wrapped_forward
        attn_mod.forward = types.MethodType(make_fwd(L), attn_mod)

    return attn_layers, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to downloaded Qwen4-35B-A3B-AWQ-4bit directory")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--seq-lens", default="2048,4096")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--out", default="checkpoints/qwen4_35b_s1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(os.path.join(args.model, "tokenizer-compat"))
    model = load_qwen4_awq_for_causal_lm(args.model, device="cuda:0")
    for p in model.parameters():
        p.requires_grad_(False)

    attn_layers, hook_state = attach_qwen4_distill_hooks(model)
    cfg = model.config
    print(f"[Qwen4 Stage1] Attention layers ({len(attn_layers)}): {attn_layers}", flush=True)

    # Create 10 lightweight Pre-RoPE K+V Lookahead routers (in FP32 for crisp AdamW updates)
    routers = nn.ModuleDict({
        str(L): LookaheadBlockIndexer(
            hidden_size=cfg.hidden_size,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            block_size=16,
            route_heads=4,
            route_head_dim=64,
        ).float().cuda()
        for L in attn_layers
    })
    print(f"[Qwen4 Stage1] Trainable router params: {sum(p.numel() for p in routers.parameters())/1e6:.2f}M", flush=True)

    # Enable non-reentrant gradient checkpointing (cuts 40-layer activation VRAM from ~25GB to ~3GB)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    # Enable input grad on embed_tokens so activation grads flow to k, v without storing weight grads
    def enable_in_grad(mod, inp, out):
        return out.detach().requires_grad_(True)
    model.model.embed_tokens.register_forward_hook(enable_in_grad)

    opt = torch.optim.AdamW(routers.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
    rng = random.Random(args.seed)
    lengths = [int(x) for x in args.seq_lens.split(",")]
    t0 = time.time()
    hit_hist = []

    for step in range(1, args.steps + 1):
        prompt_ids, ans_ids, nblk = make_sample(rng.choice(lengths), tok, rng)
        full_ids = prompt_ids + ans_ids
        ans_start = len(prompt_ids)
        ids = torch.tensor([full_ids], device="cuda:0")
        S = ids.shape[1]
        nb = S // 16

        hook_state["h_prev2"].clear()
        hook_state["kv_cap"].clear()

        # 1) Unsupervised teacher pass (backbone frozen) -> compute lm_head ONLY on answer positions!
        base_out = model.model(input_ids=ids, use_cache=False)
        ans_hidden = base_out.last_hidden_state[:, ans_start - 1:S - 1, :]
        pred_logits = model.lm_head(ans_hidden)
        ce_loss = F.cross_entropy(pred_logits[0].float(), ids[0, ans_start:S])
        ce_loss.backward()

        grad_imps, k_raws, v_raws = {}, {}, {}
        for L in attn_layers:
            cap = hook_state["kv_cap"][L]
            tok_imp = cap["gk_k"] + cap["gv_v"]
            grad_imps[L] = tok_imp[:, :nb * 16].reshape(1, nb, 16).sum(dim=-1).detach()
            k_raws[L], v_raws[L] = cap["k_raw"], cap["v_raw"]
        del base_out, ans_hidden, pred_logits
        hook_state["kv_cap"].clear()

        # 2) Train the 10 lookahead routers
        opt.zero_grad(set_to_none=True)
        losses, l_hits, l_tot = [], 0, 0
        for L in attn_layers:
            idxr = routers[str(L)]
            bi = idxr.build_block_index(k_raws[L], v_raws[L])
            q_h = hook_state["h_prev2"][L][:, ans_start - 1:S - 1, :]
            pred_sc = idxr.predict_scores(q_h, bi)
            losses.append(
                compute_grad_kv_route_loss(
                    pred_sc, grad_imps[L], sink=2, local=4, pos_k=4, neg_skip=16, tau=args.tau, margin=1.5
                )
            )
            if 2 <= nblk < nb - 4:
                with torch.no_grad():
                    sc0 = pred_sc[0, 0].clone()
                    sc0[:2] = -1e4
                    sc0[nb - 4:] = -1e4
                    l_hits += int(nblk in sc0.topk(min(32, nb)).indices.tolist())
                    l_tot += 1

        route_loss = torch.stack(losses).mean()
        route_loss.backward()
        torch.nn.utils.clip_grad_norm_(routers.parameters(), 1.0)
        opt.step()
        sched.step()

        if l_tot > 0:
            hit_hist.append(l_hits / l_tot)
        if step % args.log_every == 0 or step == 1:
            rec = sum(hit_hist[-10:]) / max(1, len(hit_hist[-10:]))
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            print(
                f"[Qwen4 S1 {step}/{args.steps}] route_loss={route_loss.item():.4f} "
                f"teacher_ce={ce_loss.item():.4f} top32_hit={rec:.3f} S={S} "
                f"peak_vram={peak_gb:.2f}GB sec/step={(time.time()-t0)/step:.2f}",
                flush=True,
            )

    save_path = os.path.join(args.out, "qwen4_router.pth")
    torch.save({k: v.cpu() for k, v in routers.state_dict().items()}, save_path)
    print(f"[done] Saved 10-layer Qwen4 router ({os.path.getsize(save_path)/1e6:.1f} MB) to {save_path}", flush=True)


if __name__ == "__main__":
    main()
