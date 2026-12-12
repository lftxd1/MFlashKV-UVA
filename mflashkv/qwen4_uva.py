"""
MFlashKV Triton UVA 100% RAM-Offload Adapter for Qwen4-35B-A3B.

Because Qwen4-35B-A3B's first Attention layer is Layer 3 (30 GDN + 10 Attention layers),
ALL 10 Attention layers (3, 7, 11, ..., 39) have a valid L-2 lookahead source (1, 5, ..., 37).
Therefore 100% of KV Cache (0 dense KV layers on GPU!) is offloaded to CPU Pinned RAM,
and prefetched asynchronously via zero-CPU-sync Triton UVA gather during decode.
"""
import types
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    ALL_ATTENTION_FUNCTIONS,
    apply_rotary_pos_emb,
    build_attention_mask_from_topk,
    eager_attention_forward,
)

from .router import LookaheadBlockIndexer
from .uva_kernel import launch_uva_gather


class Qwen4UVAOffloadController:
    """Attaches 10-layer Triton UVA RAM-Offload directly onto a loaded Qwen4MoeForCausalLM."""

    def __init__(
        self,
        model,
        router_ckpt: str,
        max_seq_len: int = 131072 + 256,
        lookahead_k: int = 32,
        sink_blocks: int = 2,
        local_blocks: int = 4,
    ):
        self.model = model
        self.cfg = model.config
        self.device = next(model.parameters()).device
        self.bs = 16
        self.hkv = self.cfg.num_key_value_heads  # 2
        self.hd = self.cfg.head_dim              # 256
        self.n_rep = self.cfg.num_attention_heads // self.hkv  # 8
        self.sink = sink_blocks
        self.local = local_blocks
        self.topk = lookahead_k
        self.n_sel = self.sink + self.local + self.topk  # 38
        self.max_blocks = (max_seq_len + self.bs - 1) // self.bs

        self.attn_layers = [i for i, ly in enumerate(model.model.layers) if hasattr(ly, "self_attn")]
        self.src_to_tgt = {L - 2: L for L in self.attn_layers}

        # Load the 10 trained Pre-RoPE K+V routers
        self.routers = nn.ModuleDict({
            str(L): LookaheadBlockIndexer(
                hidden_size=self.cfg.hidden_size,
                num_kv_heads=self.hkv,
                head_dim=self.hd,
                block_size=self.bs,
                route_heads=4,
                route_head_dim=64,
            ).bfloat16().to(self.device)
            for L in self.attn_layers
        })
        st = torch.load(router_ckpt, map_location="cpu")
        self.routers.load_state_dict(st, strict=True)
        self.routers.eval()

        # Allocate CPU Pinned RAM cold KV warehouse for ALL 10 Attention layers (0 GPU KV!)
        self.cold_k = {}
        self.cold_v = {}
        self.cold_k_ptrs = {}
        self.cold_v_ptrs = {}
        for L in self.attn_layers:
            ck = torch.empty((self.max_blocks, self.hkv, self.bs, self.hd), dtype=torch.bfloat16, pin_memory=True)
            cv = torch.empty((self.max_blocks, self.hkv, self.bs, self.hd), dtype=torch.bfloat16, pin_memory=True)
            self.cold_k[L] = ck
            self.cold_v[L] = cv
            self.cold_k_ptrs[L] = ck.data_ptr()
            self.cold_v_ptrs[L] = cv.data_ptr()

        # Single-slot GPU staging buffer per active prefetch (only 2 slots needed since layers are 4 apart!)
        self.n_slots = 2
        self.hot_k = [
            torch.empty((self.hkv, self.n_sel, self.bs, self.hd), dtype=torch.bfloat16, device=self.device)
            for _ in range(self.n_slots)
        ]
        self.hot_v = [
            torch.empty((self.hkv, self.n_sel, self.bs, self.hd), dtype=torch.bfloat16, device=self.device)
            for _ in range(self.n_slots)
        ]
        self.hot_k_ptrs = [t.data_ptr() for t in self.hot_k]
        self.hot_v_ptrs = [t.data_ptr() for t in self.hot_v]

        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self.ready_events = {L: torch.cuda.Event() for L in self.attn_layers}
        self.done_events = {L: torch.cuda.Event() for L in self.attn_layers}
        self.ids_buf = {
            L: torch.empty((self.n_sel,), dtype=torch.int64, device=self.device)
            for L in self.attn_layers
        }
        self.sink_ids_gpu = torch.arange(self.sink, dtype=torch.int64, device=self.device)

        self.bi_cache = {}
        self.tail_k = {}
        self.tail_v = {}
        self.num_full_blocks = {}
        self.enabled = True

        self._install_hooks()

    def reset(self):
        self.bi_cache.clear()
        self.tail_k.clear()
        self.tail_v.clear()
        self.num_full_blocks.clear()

    def cold_ram_gb(self) -> float:
        return sum((ck.numel() + cv.numel()) * 2 for ck, cv in zip(self.cold_k.values(), self.cold_v.values())) / 1e9

    def _install_hooks(self):
        ctrl = self

        # 1) Layer L-2 forward hook: during decode (S==1), predict Layer L blocks & launch Triton UVA gather!
        for src_L, tgt_L in self.src_to_tgt.items():
            slot = self.attn_layers.index(tgt_L) % self.n_slots

            def make_lookahead_hook(tL=tgt_L, sl=slot):
                def hook(mod, inp, out):
                    if not ctrl.enabled:
                        return
                    h = out[0] if isinstance(out, tuple) else out
                    if h.shape[1] != 1:  # Prefill: skip lookahead
                        return
                    nb = ctrl.num_full_blocks.get(tL, 0)
                    if nb <= ctrl.sink + ctrl.local + 1:
                        return
                    # Collapse 4-stream Hyper-Connections [1, 1, 8192] -> [1, 1, 2048]
                    if h.shape[-1] != ctrl.cfg.hidden_size:
                        h = h.view(*h.shape[:-1], -1, ctrl.cfg.hidden_size).mean(dim=-2)
                    bi = ctrl.bi_cache[tL]
                    sc = ctrl.routers[str(tL)].predict_scores(h, bi, fast_bf16=True)
                    sc[:, :, :ctrl.sink] = -1e4
                    sc[:, :, nb - ctrl.local:] = -1e4
                    sel = sc.topk(ctrl.topk, dim=-1).indices[0, 0]
                    loc_ids = torch.arange(nb - ctrl.local, nb, dtype=torch.int64, device=ctrl.device)
                    ids = ctrl.ids_buf[tL]
                    ids[:ctrl.sink].copy_(ctrl.sink_ids_gpu)
                    ids[ctrl.sink:ctrl.sink + ctrl.local].copy_(loc_ids)
                    ids[ctrl.sink + ctrl.local:].copy_(sel)

                    compute_stream = torch.cuda.current_stream(ctrl.device)
                    ctrl.ready_events[tL].record(compute_stream)
                    with torch.cuda.stream(ctrl.prefetch_stream):
                        ctrl.prefetch_stream.wait_event(ctrl.ready_events[tL])
                        launch_uva_gather(
                            ctrl.cold_k_ptrs[tL],
                            ctrl.cold_v_ptrs[tL],
                            ctrl.hot_k_ptrs[sl],
                            ctrl.hot_v_ptrs[sl],
                            ids,
                            n_blk=ctrl.n_sel,
                            h_kv=ctrl.hkv,
                            elem_per_head_blk=ctrl.bs * ctrl.hd,
                        )
                        ctrl.done_events[tL].record(ctrl.prefetch_stream)
                return hook

            self.model.model.layers[src_L].register_forward_hook(make_lookahead_hook())

        # 2) Patch the 10 Attention layers:
        #    - Prefill: offload full KV blocks to CPU pinned RAM + build pre-RoPE block_index (do NOT store in GPU cache!)
        #    - Decode (S==1): wait for Triton UVA prefetch, attend ONLY over 38 blocks + tiny tail!
        for idx_i, L in enumerate(self.attn_layers):
            attn_mod = self.model.model.layers[L].self_attn
            slot = idx_i % self.n_slots

            def make_attn_fwd(tL=L, sl=slot):
                def uva_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    B, S, _ = hidden_states.shape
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

                    if S > 1:
                        # Prefill: store full blocks into CPU Pinned RAM cold warehouse (0 GPU KV retained!)
                        nfull = S // ctrl.bs
                        rem = S % ctrl.bs
                        if nfull > 0:
                            kb = key_states[0, :, :nfull * ctrl.bs].view(ctrl.hkv, nfull, ctrl.bs, ctrl.hd).permute(1, 0, 2, 3).contiguous()
                            vb = value_states[0, :, :nfull * ctrl.bs].view(ctrl.hkv, nfull, ctrl.bs, ctrl.hd).permute(1, 0, 2, 3).contiguous()
                            ctrl.cold_k[tL][:nfull].copy_(kb, non_blocking=False)
                            ctrl.cold_v[tL][:nfull].copy_(vb, non_blocking=False)
                            ctrl.bi_cache[tL] = ctrl.routers[str(tL)].build_block_index(
                                k_raw[:, :, :nfull * ctrl.bs], value_states[:, :, :nfull * ctrl.bs]
                            ).to(torch.bfloat16)
                        ctrl.num_full_blocks[tL] = nfull
                        ctrl.tail_k[tL] = key_states[:, :, nfull * ctrl.bs:].contiguous() if rem > 0 else None
                        ctrl.tail_v[tL] = value_states[:, :, nfull * ctrl.bs:].contiguous() if rem > 0 else None

                        # Exact causal prefill SDPA (and release GPU KV immediately afterwards!)
                        out = F.scaled_dot_product_attention(
                            query_states, key_states, value_states, is_causal=True, enable_gqa=(ctrl.n_rep > 1)
                        )
                        out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                        return self.o_proj(out * torch.sigmoid(gate)), None
                    else:
                        # Decode (S==1): append new token to tiny GPU tail
                        if ctrl.tail_k.get(tL) is None:
                            ctrl.tail_k[tL], ctrl.tail_v[tL] = key_states, value_states
                        else:
                            ctrl.tail_k[tL] = torch.cat([ctrl.tail_k[tL], key_states], dim=2)
                            ctrl.tail_v[tL] = torch.cat([ctrl.tail_v[tL], value_states], dim=2)

                        nb = ctrl.num_full_blocks.get(tL, 0)
                        if nb > ctrl.sink + ctrl.local + 1:
                            torch.cuda.current_stream(ctrl.device).wait_event(ctrl.done_events[tL])
                            k_g = ctrl.hot_k[sl].view(1, ctrl.hkv, ctrl.n_sel * ctrl.bs, ctrl.hd)
                            v_g = ctrl.hot_v[sl].view(1, ctrl.hkv, ctrl.n_sel * ctrl.bs, ctrl.hd)
                            k_use = torch.cat([k_g, ctrl.tail_k[tL]], dim=2)
                            v_use = torch.cat([v_g, ctrl.tail_v[tL]], dim=2)
                        elif nb > 0:
                            kp = ctrl.cold_k[tL][:nb].to(ctrl.device).permute(1, 0, 2, 3).reshape(1, ctrl.hkv, nb * ctrl.bs, ctrl.hd)
                            vp = ctrl.cold_v[tL][:nb].to(ctrl.device).permute(1, 0, 2, 3).reshape(1, ctrl.hkv, nb * ctrl.bs, ctrl.hd)
                            k_use = torch.cat([kp, ctrl.tail_k[tL]], dim=2)
                            v_use = torch.cat([vp, ctrl.tail_v[tL]], dim=2)
                        else:
                            k_use, v_use = ctrl.tail_k[tL], ctrl.tail_v[tL]

                        out = F.scaled_dot_product_attention(
                            query_states, k_use, v_use, enable_gqa=(ctrl.n_rep > 1)
                        )
                        out = out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                        return self.o_proj(out * torch.sigmoid(gate)), None

                return uva_forward

            attn_mod.forward = types.MethodType(make_attn_fwd(), attn_mod)
