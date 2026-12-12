"""
MFlashUVAOffloadEngine: Production RAM-as-VRAM Inference Engine.

  - Layers 0..sparse_after-1: Dense KV kept in GPU VRAM.
  - Layers sparse_after..N-1: Full KV warehouse in CPU Pinned RAM ([max_blocks, Hkv, bs, D]).
  - GPU holds only a 3-slot ring buffer (~1-2 MB) + compact pre-RoPE block_index cache.
  - Decode uses zero-CPU-sync Triton UVA gather on a dedicated prefetch stream,
    overlapping PCIe H2D transfer of layer L with layer L-2 FFN and layer L-1 compute.
  - Supports 128K-1M+ context via chunked prefill and dynamic RoPE extension.
"""
import math
import torch
import torch.nn.functional as F

from .model import MFlashForCausalLM, apply_rope
from .uva_kernel import launch_uva_gather


class MFlashUVAOffloadEngine:
    def __init__(self, model: MFlashForCausalLM, max_seq_len: int = 131072 + 256):
        self.model = model
        self.cfg = model.config
        self.bs = self.cfg.block_size
        self.hkv = self.cfg.num_key_value_heads
        self.hd = self.cfg.head_dim
        self.n_rep = self.cfg.num_attention_heads // self.hkv
        self.n_layers = self.cfg.num_hidden_layers
        self.sparse_after = self.cfg.sparse_after_layer
        self.sink = self.cfg.sink_blocks
        self.local = self.cfg.local_blocks
        self.topk = self.cfg.lookahead_k
        self.n_sel = self.sink + self.local + self.topk
        self.max_blocks = (max_seq_len + self.bs - 1) // self.bs
        self.device = next(model.parameters()).device

        # Extend RoPE dynamically for 128K-1M+ contexts
        self.model.model.ensure_rope(max_seq_len, self.device)

        # Allocate CPU Pinned RAM cold KV warehouse for sparse layers
        self.cold_k = [None] * self.n_layers
        self.cold_v = [None] * self.n_layers
        self.cold_k_ptrs = [0] * self.n_layers
        self.cold_v_ptrs = [0] * self.n_layers
        for i in range(self.sparse_after, self.n_layers):
            ck = torch.empty((self.max_blocks, self.hkv, self.bs, self.hd), dtype=torch.bfloat16, pin_memory=True)
            cv = torch.empty((self.max_blocks, self.hkv, self.bs, self.hd), dtype=torch.bfloat16, pin_memory=True)
            self.cold_k[i] = ck
            self.cold_v[i] = cv
            self.cold_k_ptrs[i] = ck.data_ptr()
            self.cold_v_ptrs[i] = cv.data_ptr()

        # GPU 3-slot ring staging buffer (SDPA-ready [Hkv, N_BLK, bs, D])
        self.n_slots = 3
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

        # Dual-stream events & persistent GPU ID buffers (prevents cross-stream use-after-free)
        self.prefetch_stream = torch.cuda.Stream(device=self.device)
        self.ready_events = [torch.cuda.Event() for _ in range(self.n_layers)]
        self.done_events = [torch.cuda.Event() for _ in range(self.n_layers)]
        self.ids_buf = [
            torch.empty((self.n_sel,), dtype=torch.int64, device=self.device)
            for _ in range(self.n_layers)
        ]

        self.dense_kv = [None] * self.sparse_after
        self.tail_k = [None] * self.n_layers
        self.tail_v = [None] * self.n_layers
        self.bi_cache = [None] * self.n_layers
        self.num_full_blocks = 0
        self.cur_seq_len = 0
        self.sink_ids_gpu = torch.arange(self.sink, dtype=torch.int64, device=self.device)

    def reset(self):
        self.dense_kv = [None] * self.sparse_after
        self.tail_k = [None] * self.n_layers
        self.tail_v = [None] * self.n_layers
        self.bi_cache = [None] * self.n_layers
        self.num_full_blocks = 0
        self.cur_seq_len = 0

    def cold_ram_bytes(self) -> int:
        return sum(
            (ck.numel() + cv.numel()) * ck.element_size()
            for ck, cv in zip(self.cold_k, self.cold_v)
            if ck is not None
        )

    def _write_blocks_to_cold(self, layer_idx: int, start_blk: int, k_bhsd: torch.Tensor, v_bhsd: torch.Tensor):
        nfull = k_bhsd.shape[2] // self.bs
        if nfull == 0:
            return
        kb = k_bhsd[0, :, :nfull * self.bs, :].view(self.hkv, nfull, self.bs, self.hd).permute(1, 0, 2, 3).contiguous()
        vb = v_bhsd[0, :, :nfull * self.bs, :].view(self.hkv, nfull, self.bs, self.hd).permute(1, 0, 2, 3).contiguous()
        self.cold_k[layer_idx][start_blk:start_blk + nfull].copy_(kb, non_blocking=False)
        self.cold_v[layer_idx][start_blk:start_blk + nfull].copy_(vb, non_blocking=False)

    def _read_prefix_from_cold(self, layer_idx: int, nfull: int):
        if nfull == 0:
            return None, None
        kb = self.cold_k[layer_idx][:nfull].to(self.device, non_blocking=False)
        vb = self.cold_v[layer_idx][:nfull].to(self.device, non_blocking=False)
        k_gpu = kb.permute(1, 0, 2, 3).reshape(1, self.hkv, nfull * self.bs, self.hd)
        v_gpu = vb.permute(1, 0, 2, 3).reshape(1, self.hkv, nfull * self.bs, self.hd)
        return k_gpu, v_gpu

    @torch.inference_mode()
    def prefill(self, input_ids: torch.Tensor, chunk_size: int = 4096) -> torch.Tensor:
        """Chunked dense prefill with immediate CPU RAM offload for sparse layers."""
        self.reset()
        B, total_len = input_ids.shape
        assert B == 1, "MFlashUVAOffloadEngine supports batch_size=1"
        m = self.model.model
        m.ensure_rope(total_len + 256, self.device)
        last_hidden = None

        k_raw_tail = [None] * self.n_layers
        v_raw_tail = [None] * self.n_layers

        for start in range(0, total_len, chunk_size):
            end = min(start + chunk_size, total_len)
            chunk = input_ids[:, start:end]
            S = end - start
            pos = torch.arange(start, end, device=self.device)
            cos, sin = m.cos[pos], m.sin[pos]
            h = m.embed(chunk)

            prev_full = start // self.bs
            for i, layer in enumerate(m.layers):
                x = layer.in_norm(h)
                attn = layer.attn
                q = attn.q_proj(x).view(1, S, attn.n_heads, self.hd).transpose(1, 2)
                k_raw = attn.k_proj(x).view(1, S, self.hkv, self.hd).transpose(1, 2)
                v_new = attn.v_proj(x).view(1, S, self.hkv, self.hd).transpose(1, 2)
                q, k_new = apply_rope(q, k_raw, cos, sin)

                if i < self.sparse_after:
                    if self.dense_kv[i] is None:
                        k_all, v_all = k_new, v_new
                    else:
                        k_all = torch.cat([self.dense_kv[i][0], k_new], dim=2)
                        v_all = torch.cat([self.dense_kv[i][1], v_new], dim=2)
                    self.dense_kv[i] = (k_all, v_all)
                else:
                    k_parts, v_parts = [], []
                    if prev_full > 0:
                        kp, vp = self._read_prefix_from_cold(i, prev_full)
                        k_parts.append(kp)
                        v_parts.append(vp)
                    if self.tail_k[i] is not None:
                        k_parts.append(self.tail_k[i])
                        v_parts.append(self.tail_v[i])
                    k_parts.append(k_new)
                    v_parts.append(v_new)
                    k_all = torch.cat(k_parts, dim=2)
                    v_all = torch.cat(v_parts, dim=2)

                    cat_k = k_new if self.tail_k[i] is None else torch.cat([self.tail_k[i], k_new], dim=2)
                    cat_v = v_new if self.tail_v[i] is None else torch.cat([self.tail_v[i], v_new], dim=2)
                    n_new_full, rem = cat_k.shape[2] // self.bs, cat_k.shape[2] % self.bs
                    if n_new_full > 0:
                        self._write_blocks_to_cold(i, prev_full, cat_k, cat_v)
                    if rem > 0:
                        self.tail_k[i] = cat_k[:, :, n_new_full * self.bs:].contiguous()
                        self.tail_v[i] = cat_v[:, :, n_new_full * self.bs:].contiguous()
                    else:
                        self.tail_k[i] = None
                        self.tail_v[i] = None

                    kr_cat = k_raw if k_raw_tail[i] is None else torch.cat([k_raw_tail[i], k_raw], dim=2)
                    vr_cat = v_new if v_raw_tail[i] is None else torch.cat([v_raw_tail[i], v_new], dim=2)
                    nr_full, r_rem = kr_cat.shape[2] // self.bs, kr_cat.shape[2] % self.bs
                    if nr_full > 0:
                        new_bi = layer.indexer.build_block_index(
                            kr_cat[:, :, :nr_full * self.bs], vr_cat[:, :, :nr_full * self.bs]
                        ).to(torch.bfloat16)
                        self.bi_cache[i] = new_bi if self.bi_cache[i] is None else torch.cat([self.bi_cache[i], new_bi], dim=1)
                    if r_rem > 0:
                        k_raw_tail[i] = kr_cat[:, :, nr_full * self.bs:]
                        v_raw_tail[i] = vr_cat[:, :, nr_full * self.bs:]
                    else:
                        k_raw_tail[i] = None
                        v_raw_tail[i] = None

                Lq, Lk = q.shape[2], k_all.shape[2]
                if Lq == Lk:
                    out = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True, enable_gqa=(self.n_rep > 1))
                else:
                    causal = torch.ones(Lq, Lk, device=self.device, dtype=torch.bool).tril(Lk - Lq)
                    out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=causal, enable_gqa=(self.n_rep > 1))
                if i >= self.sparse_after:
                    del k_all, v_all
                out = attn.o_proj(out.transpose(1, 2).reshape(1, S, -1))
                h_mid = h + out
                f = layer.post_norm(h_mid)
                h = h_mid + layer.down(F.silu(layer.gate(f)) * layer.up(f))

            if end == total_len:
                last_hidden = m.norm(h[:, -1:, :])

        self.num_full_blocks = total_len // self.bs
        self.cur_seq_len = total_len
        return self.model.lm_head(last_hidden)

    @torch.inference_mode()
    def decode_step(self, token_id: torch.Tensor) -> torch.Tensor:
        """Single-token decode with zero-CPU-sync Triton UVA 2-layer lookahead prefetch."""
        m = self.model.model
        m.ensure_rope(self.cur_seq_len + 1, self.device)
        pos = torch.tensor([self.cur_seq_len], device=self.device)
        cos, sin = m.cos[pos], m.sin[pos]
        h = m.embed(token_id)

        nb = self.num_full_blocks
        use_uva = nb > (self.sink + self.local + 1)
        if use_uva:
            loc_ids = torch.arange(nb - self.local, nb, dtype=torch.int64, device=self.device)
            sink_loc = torch.cat([self.sink_ids_gpu, loc_ids], dim=0)

        compute_stream = torch.cuda.current_stream(self.device)

        for i, layer in enumerate(m.layers):
            x = layer.in_norm(h)
            attn = layer.attn
            q = attn.q_proj(x).view(1, 1, attn.n_heads, self.hd).transpose(1, 2)
            k_raw = attn.k_proj(x).view(1, 1, self.hkv, self.hd).transpose(1, 2)
            v_new = attn.v_proj(x).view(1, 1, self.hkv, self.hd).transpose(1, 2)
            q, k_new = apply_rope(q, k_raw, cos, sin)

            if i < self.sparse_after:
                k_all = torch.cat([self.dense_kv[i][0], k_new], dim=2)
                v_all = torch.cat([self.dense_kv[i][1], v_new], dim=2)
                self.dense_kv[i] = (k_all, v_all)
                out = F.scaled_dot_product_attention(q, k_all, v_all, enable_gqa=(self.n_rep > 1))
            else:
                if self.tail_k[i] is None:
                    self.tail_k[i], self.tail_v[i] = k_new, v_new
                else:
                    self.tail_k[i] = torch.cat([self.tail_k[i], k_new], dim=2)
                    self.tail_v[i] = torch.cat([self.tail_v[i], v_new], dim=2)

                if use_uva:
                    compute_stream.wait_event(self.done_events[i])
                    slot = i % self.n_slots
                    k_g = self.hot_k[slot].view(1, self.hkv, self.n_sel * self.bs, self.hd)
                    v_g = self.hot_v[slot].view(1, self.hkv, self.n_sel * self.bs, self.hd)
                    k_use = torch.cat([k_g, self.tail_k[i]], dim=2)
                    v_use = torch.cat([v_g, self.tail_v[i]], dim=2)
                else:
                    kp, vp = self._read_prefix_from_cold(i, nb)
                    k_use = self.tail_k[i] if kp is None else torch.cat([kp, self.tail_k[i]], dim=2)
                    v_use = self.tail_v[i] if vp is None else torch.cat([vp, self.tail_v[i]], dim=2)

                out = F.scaled_dot_product_attention(q, k_use, v_use, enable_gqa=(self.n_rep > 1))

            out = attn.o_proj(out.transpose(1, 2).reshape(1, 1, -1))
            h_mid = h + out

            tgt_L = i + self.cfg.lookahead_offset
            if use_uva and tgt_L < self.n_layers:
                bi = self.bi_cache[tgt_L]
                sc = m.layers[tgt_L].indexer.predict_scores(h_mid, bi, fast_bf16=True)
                sc[:, :, :self.sink] = -1e4
                sc[:, :, nb - self.local:] = -1e4
                sel = sc.topk(self.topk, dim=-1).indices[0, 0]
                ids = self.ids_buf[tgt_L]
                ids[:self.sink + self.local].copy_(sink_loc)
                ids[self.sink + self.local:].copy_(sel)
                self.ready_events[tgt_L].record(compute_stream)
                slot_t = tgt_L % self.n_slots
                with torch.cuda.stream(self.prefetch_stream):
                    self.prefetch_stream.wait_event(self.ready_events[tgt_L])
                    launch_uva_gather(
                        self.cold_k_ptrs[tgt_L],
                        self.cold_v_ptrs[tgt_L],
                        self.hot_k_ptrs[slot_t],
                        self.hot_v_ptrs[slot_t],
                        ids,
                        n_blk=self.n_sel,
                        h_kv=self.hkv,
                        elem_per_head_blk=self.bs * self.hd,
                    )
                    self.done_events[tgt_L].record(self.prefetch_stream)

            f = layer.post_norm(h_mid)
            h = h_mid + layer.down(F.silu(layer.gate(f)) * layer.up(f))

        self.cur_seq_len += 1
        return self.model.lm_head(m.norm(h))

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        eos_token_id=None,
        chunk_size: int = 4096,
    ) -> torch.Tensor:
        eos_id = self.cfg.eos_token_id if eos_token_id is None else eos_token_id
        logits = self.prefill(input_ids, chunk_size=chunk_size)
        nxt = logits[:, -1:].argmax(-1)
        out = [input_ids, nxt]
        for _ in range(max_new_tokens - 1):
            if isinstance(eos_id, (list, tuple)):
                if all(int(x) in eos_id for x in nxt.view(-1)):
                    break
            elif (nxt == eos_id).all():
                break
            logits = self.decode_step(nxt)
            nxt = logits[:, -1:].argmax(-1)
            out.append(nxt)
        return torch.cat(out, dim=-1)
