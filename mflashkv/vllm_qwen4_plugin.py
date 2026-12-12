"""
vLLM x MFlashKV-UVA Production Plugin for Qwen4-35B-A3B.

Combines the best of both worlds:
  1. Keeps 100% of vLLM 0.35.0's high-speed backbone:
     - 160 MarlinLinearKernel (INT4 AWQ) + 40 MarlinExperts (INT4 MoE)
     - 30 Triton/FLA Gated DeltaNet (GDN) linear attention layers
     - CPU-offloaded 41 GB Engram N-gram tables
     - Breakable CUDA Graphs (eliminating Python dispatch overhead)
  2. Replaces vLLM's 10 Qwen4ExpQSAAttention + 20 QSAIndexer caches (which require ~20 GB VRAM at 1M)
     with our trained 47.4 MB LookaheadBlockIndexer (only 0.36 GB VRAM at 1M!) + 100% Triton UVA
     CPU Pinned RAM cold KV warehouse.

Result: Runs Qwen4-35B-A3B at 1M context inside a 24 GB VRAM budget (~21.5 GiB total)
        at vLLM-class speed (~80-120+ tok/s)!
"""
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from .router import LookaheadBlockIndexer
from .uva_kernel import (
    dequantize_kv_blocks_int8,
    launch_uva_gather,
    launch_uva_gather_int8,
    quantize_kv_blocks_int8,
)


class _MFlashVLLMState:
    """Singleton state managing the 10-layer CPU Pinned RAM cold KV pool & Triton UVA prefetch."""

    def __init__(
        self,
        router_ckpt: str,
        max_seq_len: int = 1048576 + 256,
        lookahead_k: int = 32,
        kv_dtype: str = "int8",
    ):
        if kv_dtype not in ("int8", "bf16"):
            raise ValueError(f"Unsupported kv_dtype={kv_dtype!r}; expected 'int8' or 'bf16'")
        self.router_ckpt = router_ckpt
        self.max_seq_len = max_seq_len
        self.kv_dtype = kv_dtype
        self.bs = 16
        self.sink = 2
        self.local = 4
        self.topk = lookahead_k
        self.n_sel = self.sink + self.local + self.topk  # 38
        self.max_blocks = (max_seq_len + self.bs - 1) // self.bs
        self.n_slots = 2

        self.initialized = False
        self.attn_layers = []
        self.src_to_tgt = {}
        self.routers = {}
        self.cold_k = {}
        self.cold_v = {}
        self.cold_k_ptrs = {}
        self.cold_v_ptrs = {}
        self.cold_k_scale = {}
        self.cold_v_scale = {}
        self.cold_ks_ptrs = {}
        self.cold_vs_ptrs = {}
        self.hot_k = None
        self.hot_v = None
        self.hot_k_ptrs = None
        self.hot_v_ptrs = None
        self.prefetch_stream = None
        self.ready_events = {}
        self.done_events = {}
        self.ids_buf = {}
        self.sink_ids_gpu = None

        # Per-layer runtime sequence state (single-stream / batch_size=1)
        self.bi_cache = {}
        self.tail_k = {}
        self.tail_v = {}
        self.k_raw_tail = {}
        self.v_raw_tail = {}
        self.num_full_blocks = {}

        # Load router state_dict once on CPU
        self._router_sd = torch.load(router_ckpt, map_location="cpu")

    def register_layer(self, layer_id: int, hidden_size: int, hkv: int, hd: int, device: torch.device):
        if not self.initialized:
            self.device = device
            self.hidden_size = hidden_size
            self.hkv = hkv
            self.hd = hd
            self.hot_k = [
                torch.empty((hkv, self.n_sel, self.bs, hd), dtype=torch.bfloat16, device=device)
                for _ in range(self.n_slots)
            ]
            self.hot_v = [
                torch.empty((hkv, self.n_sel, self.bs, hd), dtype=torch.bfloat16, device=device)
                for _ in range(self.n_slots)
            ]
            self.hot_k_ptrs = [t.data_ptr() for t in self.hot_k]
            self.hot_v_ptrs = [t.data_ptr() for t in self.hot_v]
            self.prefetch_stream = torch.cuda.Stream(device=device)
            self.sink_ids_gpu = torch.arange(self.sink, dtype=torch.int64, device=device)
            self.initialized = True

        if layer_id in self.routers:
            return
        self.attn_layers.append(layer_id)
        self.src_to_tgt[layer_id - 2] = layer_id

        # Instantiate and load trained Pre-RoPE K+V router for this layer
        idxr = LookaheadBlockIndexer(
            hidden_size=hidden_size,
            num_kv_heads=hkv,
            head_dim=hd,
            block_size=self.bs,
            route_heads=4,
            route_head_dim=64,
        ).bfloat16().to(device).eval()
        prefix = f"{layer_id}."
        sub_sd = {k[len(prefix):]: v for k, v in self._router_sd.items() if k.startswith(prefix)}
        idxr.load_state_dict(sub_sd, strict=True)
        self.routers[layer_id] = idxr

        # Allocate CPU Pinned RAM cold KV pool for this layer (explicit device="cpu" inside vLLM's cuda context!)
        cold_torch_dtype = torch.int8 if self.kv_dtype == "int8" else torch.bfloat16
        ck = torch.empty((self.max_blocks, hkv, self.bs, hd), dtype=cold_torch_dtype, device="cpu", pin_memory=True)
        cv = torch.empty((self.max_blocks, hkv, self.bs, hd), dtype=cold_torch_dtype, device="cpu", pin_memory=True)
        self.cold_k[layer_id] = ck
        self.cold_v[layer_id] = cv
        self.cold_k_ptrs[layer_id] = ck.data_ptr()
        self.cold_v_ptrs[layer_id] = cv.data_ptr()
        if self.kv_dtype == "int8":
            # Per-(block, kv_head) fp16 scales kept on GPU (only 256 KB per layer at 1M!)
            cks = torch.ones((self.max_blocks, hkv), dtype=torch.float16, device=device)
            cvs = torch.ones((self.max_blocks, hkv), dtype=torch.float16, device=device)
            self.cold_k_scale[layer_id] = cks
            self.cold_v_scale[layer_id] = cvs
            self.cold_ks_ptrs[layer_id] = cks.data_ptr()
            self.cold_vs_ptrs[layer_id] = cvs.data_ptr()

        self.ready_events[layer_id] = torch.cuda.Event()
        self.done_events[layer_id] = torch.cuda.Event()
        self.ids_buf[layer_id] = torch.empty((self.n_sel,), dtype=torch.int64, device=device)
        self.reset_layer(layer_id)

    def reset_layer(self, layer_id: int):
        self.bi_cache[layer_id] = None
        self.tail_k[layer_id] = None
        self.tail_v[layer_id] = None
        self.k_raw_tail[layer_id] = None
        self.v_raw_tail[layer_id] = None
        self.num_full_blocks[layer_id] = 0

    def slot_of(self, layer_id: int) -> int:
        return self.attn_layers.index(layer_id) % self.n_slots

    def launch_lookahead(self, src_layer_id: int, hidden_states: torch.Tensor):
        """Called at end of layer L-2 during decode (num_tokens == 1)."""
        tgt_L = self.src_to_tgt.get(src_layer_id)
        if tgt_L is None:
            return
        if hidden_states.shape[0] != 1:
            return
        nb = self.num_full_blocks.get(tgt_L, 0)
        if nb <= self.sink + self.local + 1:
            return
        bi = self.bi_cache.get(tgt_L)
        if bi is None:
            return

        # Collapse 4-stream Hyper-Connection [1, 8192] -> [1, 1, 2048]
        h = hidden_states
        if h.shape[-1] != self.hidden_size and h.shape[-1] % self.hidden_size == 0:
            h = h.view(1, -1, self.hidden_size).mean(dim=1)
        h = h.unsqueeze(0)  # [1, 1, 2048]

        sc = self.routers[tgt_L].predict_scores(h, bi, fast_bf16=True)
        sc[:, :, :self.sink] = -1e4
        sc[:, :, nb - self.local:] = -1e4
        sel = sc.topk(self.topk, dim=-1).indices[0, 0]
        loc_ids = torch.arange(nb - self.local, nb, dtype=torch.int64, device=self.device)
        ids = self.ids_buf[tgt_L]
        ids[:self.sink].copy_(self.sink_ids_gpu)
        ids[self.sink:self.sink + self.local].copy_(loc_ids)
        ids[self.sink + self.local:].copy_(sel)

        compute_stream = torch.cuda.current_stream(self.device)
        self.ready_events[tgt_L].record(compute_stream)
        sl = self.slot_of(tgt_L)
        with torch.cuda.stream(self.prefetch_stream):
            self.prefetch_stream.wait_event(self.ready_events[tgt_L])
            if self.kv_dtype == "int8":
                launch_uva_gather_int8(
                    self.cold_k_ptrs[tgt_L],
                    self.cold_v_ptrs[tgt_L],
                    self.cold_ks_ptrs[tgt_L],
                    self.cold_vs_ptrs[tgt_L],
                    self.hot_k_ptrs[sl],
                    self.hot_v_ptrs[sl],
                    ids,
                    n_blk=self.n_sel,
                    h_kv=self.hkv,
                    elem_per_head_blk=self.bs * self.hd,
                )
            else:
                launch_uva_gather(
                    self.cold_k_ptrs[tgt_L],
                    self.cold_v_ptrs[tgt_L],
                    self.hot_k_ptrs[sl],
                    self.hot_v_ptrs[sl],
                    ids,
                    n_blk=self.n_sel,
                    h_kv=self.hkv,
                    elem_per_head_blk=self.bs * self.hd,
                )
            self.done_events[tgt_L].record(self.prefetch_stream)

    def fetch_cold_blocks_gpu(self, layer_id: int, n_blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Fetch [:n_blocks] from cold pool to GPU in [1, Hkv, n_blocks*bs, hd] BF16 layout."""
        ck = self.cold_k[layer_id][:n_blocks].to(self.device, non_blocking=False)
        cv = self.cold_v[layer_id][:n_blocks].to(self.device, non_blocking=False)
        if self.kv_dtype == "int8":
            ck = dequantize_kv_blocks_int8(ck, self.cold_k_scale[layer_id][:n_blocks], torch.bfloat16)
            cv = dequantize_kv_blocks_int8(cv, self.cold_v_scale[layer_id][:n_blocks], torch.bfloat16)
        kp = ck.permute(1, 0, 2, 3).reshape(1, self.hkv, n_blocks * self.bs, self.hd)
        vp = cv.permute(1, 0, 2, 3).reshape(1, self.hkv, n_blocks * self.bs, self.hd)
        return kp, vp

    def store_cold_blocks(self, layer_id: int, start_blk: int, kb: torch.Tensor, vb: torch.Tensor) -> None:
        """Store [n_new, Hkv, bs, hd] BF16 blocks into cold pool (quantizing to INT8 if enabled)."""
        n_new = kb.shape[0]
        if self.kv_dtype == "int8":
            qk, sk = quantize_kv_blocks_int8(kb)
            qv, sv = quantize_kv_blocks_int8(vb)
            self.cold_k[layer_id][start_blk:start_blk + n_new].copy_(qk, non_blocking=False)
            self.cold_v[layer_id][start_blk:start_blk + n_new].copy_(qv, non_blocking=False)
            self.cold_k_scale[layer_id][start_blk:start_blk + n_new].copy_(sk)
            self.cold_v_scale[layer_id][start_blk:start_blk + n_new].copy_(sv)
        else:
            self.cold_k[layer_id][start_blk:start_blk + n_new].copy_(kb, non_blocking=False)
            self.cold_v[layer_id][start_blk:start_blk + n_new].copy_(vb, non_blocking=False)


_GLOBAL_STATE: _MFlashVLLMState | None = None


def patch_vllm_qwen4_mflash(
    router_ckpt: str,
    max_seq_len: int = 1048576 + 256,
    lookahead_k: int = 32,
    kv_dtype: str = "int8",
    engram_fp8: bool = True,
):
    """
    Monkey-patch vLLM 0.35.0's Qwen4ExpQSAAttention, Qwen4ExpDecoderLayer, and
    (optionally) Qwen4ExpPLEEmbeddingMethod in-place BEFORE constructing vllm.LLM(...).
    Requires VLLM_ENABLE_V1_MULTIPROCESSING=0.

    Memory savings at 1M (1,048,576) context on Qwen4-35B-A3B-AWQ-4bit:
      - kv_dtype="int8"  : Cold KV Pinned RAM drops 21.48 GB -> 10.74 GB (-50% RAM & PCIe)
      - engram_fp8=True  : Engram N-gram Pinned RAM drops 40.96 GB -> 20.48 GB (-50% RAM & PCIe)
      - Total host RAM   : ~35 GB (runs full 1M context on 48GB/64GB RAM machines!)
      - Total GPU VRAM   : ~21.5 GB (runs inside a single 24GB RTX 4090 / 3090!)
    """
    global _GLOBAL_STATE
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    _GLOBAL_STATE = _MFlashVLLMState(
        router_ckpt=router_ckpt,
        max_seq_len=max_seq_len,
        lookahead_k=lookahead_k,
        kv_dtype=kv_dtype,
    )

    from vllm.forward_context import get_forward_context
    from vllm.model_executor.warmup import kernel_warmup as kw_mod
    from vllm.models.qwen4_exp.common import ngram_embedding as q4_ple_common
    from vllm.models.qwen4_exp.nvidia import model as q4_model_mod
    from vllm.models.qwen4_exp.nvidia import qsa as q4_qsa_mod

    if engram_fp8:
        _ENGRAM_FP8_SCALE = 1.0 / 32.0  # covers [-14.0, +14.0]; Qwen4 Engram amax ~1.65 (rel_err 2.25%)
        _ENGRAM_FP8_INV_SCALE = 32.0

        class _OnlineFp8PLEEmbeddingMethod(q4_ple_common.Qwen4ExpPLEEmbeddingMethod):
            """Online BF16 -> FP8 E4M3 quantization during shard loading (40.96 GB -> 20.48 GB)."""

            def create_weights(
                self,
                layer,
                input_size_per_partition: int,
                output_partition_sizes: list[int],
                input_size: int,
                output_size: int,
                params_dtype: torch.dtype,
                **extra_weight_attrs,
            ) -> None:
                del input_size, output_size, params_dtype
                orig_loader = extra_weight_attrs.get("weight_loader")

                def _quant_loader(param, loaded_weight, checkpoint_start=None):
                    q = (loaded_weight.float() * _ENGRAM_FP8_INV_SCALE).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    if orig_loader is not None:
                        orig_loader(param, q, checkpoint_start=checkpoint_start)
                    else:
                        param.data.copy_(q)

                data = layer.allocate_embedding_weight(
                    sum(output_partition_sizes),
                    input_size_per_partition,
                    torch.float8_e4m3fn,
                )
                weight = nn.Parameter(data, requires_grad=False)
                q4_ple_common.set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
                attrs = dict(extra_weight_attrs)
                attrs["weight_loader"] = _quant_loader
                q4_ple_common.set_weight_attrs(weight, attrs)
                layer.register_embedding_weight("weight", weight, data)

            def dequantize(
                self,
                layer: nn.Module,
                embeddings: torch.Tensor,
                output_dtype: torch.dtype,
            ) -> torch.Tensor:
                del layer
                return embeddings.to(output_dtype) * _ENGRAM_FP8_SCALE

        _orig_from_quant_config = q4_ple_common.Qwen4ExpPLEEmbeddingMethod.from_quant_config

        @staticmethod
        def _patched_from_quant_config(quant_config, prefix, embedding_dtype=None):
            method = _orig_from_quant_config(quant_config, prefix, embedding_dtype)
            if isinstance(method, q4_ple_common.Qwen4ExpPLEUnquantizedEmbeddingMethod):
                return _OnlineFp8PLEEmbeddingMethod()
            return method

        q4_ple_common.Qwen4ExpPLEEmbeddingMethod.from_quant_config = _patched_from_quant_config

    # Skip original QSA Triton warmup since QSA KV is replaced by MFlashKV-UVA
    kw_mod.qwen4_exp_qsa_triton_warmup = lambda *a, **k: None

    orig_qsa_init = q4_qsa_mod.Qwen4ExpQSAAttention.__init__
    orig_layer_fwd = q4_model_mod.Qwen4ExpDecoderLayer.forward

    def patched_qsa_init(self, *args, **kwargs):
        orig_qsa_init(self, *args, **kwargs)
        vllm_config = kwargs.get("vllm_config")
        layer_id = kwargs.get("layer_id")
        self._mflash_layer_id = layer_id
        # Remove main QSA KV & 20 QSAIndexer caches from vLLM's static_forward_context
        # so vLLM does NOT allocate ~20 GB of GPU KV/indexer pools!
        sc = vllm_config.compilation_config.static_forward_context
        sc.pop(self.layer_name, None)
        if hasattr(self, "indexer"):
            if hasattr(self.indexer, "raw_key_cache"):
                sc.pop(self.indexer.raw_key_cache.prefix, None)
            if hasattr(self.indexer, "compressed_key_cache"):
                sc.pop(self.indexer.compressed_key_cache.prefix, None)
        _GLOBAL_STATE.register_layer(
            layer_id=layer_id,
            hidden_size=self.hidden_size,
            hkv=self.num_kv_heads,
            hd=self.head_dim,
            device=torch.device("cuda:0"),
        )

    @q4_qsa_mod.eager_break_during_capture
    def _mflash_attn_body(
        self,
        positions: torch.Tensor,
        q_bhsd: torch.Tensor,
        k_bhsd: torch.Tensor,
        k_raw: torch.Tensor,
        v_bhsd: torch.Tensor,
        out_buf: torch.Tensor,
    ) -> None:
        num_tokens = q_bhsd.shape[2]
        fc = get_forward_context()
        meta = fc.attn_metadata
        if isinstance(meta, list):
            meta = meta[0]
        if not isinstance(meta, dict):
            out = F.scaled_dot_product_attention(q_bhsd, k_bhsd, v_bhsd, is_causal=(num_tokens > 1), enable_gqa=True)
            out_buf.copy_(out.squeeze(0).transpose(0, 1))
            return

        st = _GLOBAL_STATE
        tL = self._mflash_layer_id
        bs = st.bs
        sl = st.slot_of(tL)

        if num_tokens > 1:
            if int(positions.reshape(-1)[0].item()) == 0:
                st.reset_layer(tL)

            prev_full = st.num_full_blocks[tL]
            k_parts, v_parts = [], []
            if prev_full > 0:
                kp, vp = st.fetch_cold_blocks_gpu(tL, prev_full)
                k_parts.append(kp)
                v_parts.append(vp)
            if st.tail_k[tL] is not None:
                k_parts.append(st.tail_k[tL])
                v_parts.append(st.tail_v[tL])
            k_parts.append(k_bhsd)
            v_parts.append(v_bhsd)
            k_all = torch.cat(k_parts, dim=2)
            v_all = torch.cat(v_parts, dim=2)

            cat_k = k_bhsd if st.tail_k[tL] is None else torch.cat([st.tail_k[tL], k_bhsd], dim=2)
            cat_v = v_bhsd if st.tail_v[tL] is None else torch.cat([st.tail_v[tL], v_bhsd], dim=2)
            n_new, rem = cat_k.shape[2] // bs, cat_k.shape[2] % bs
            if n_new > 0:
                kb = cat_k[0, :, :n_new * bs].view(st.hkv, n_new, bs, st.hd).permute(1, 0, 2, 3).contiguous()
                vb = cat_v[0, :, :n_new * bs].view(st.hkv, n_new, bs, st.hd).permute(1, 0, 2, 3).contiguous()
                st.store_cold_blocks(tL, prev_full, kb, vb)
                st.num_full_blocks[tL] = prev_full + n_new
            st.tail_k[tL] = cat_k[:, :, n_new * bs:].clone() if rem > 0 else None
            st.tail_v[tL] = cat_v[:, :, n_new * bs:].clone() if rem > 0 else None

            kr_bhsd = k_raw.transpose(0, 1).unsqueeze(0)
            kr_cat = kr_bhsd if st.k_raw_tail[tL] is None else torch.cat([st.k_raw_tail[tL], kr_bhsd], dim=2)
            vr_cat = v_bhsd if st.v_raw_tail[tL] is None else torch.cat([st.v_raw_tail[tL], v_bhsd], dim=2)
            nr_new, r_rem = kr_cat.shape[2] // bs, kr_cat.shape[2] % bs
            if nr_new > 0:
                new_bi = st.routers[tL].build_block_index(
                    kr_cat[:, :, :nr_new * bs], vr_cat[:, :, :nr_new * bs]
                ).to(torch.bfloat16)
                st.bi_cache[tL] = new_bi if st.bi_cache[tL] is None else torch.cat([st.bi_cache[tL], new_bi], dim=1)
            st.k_raw_tail[tL] = kr_cat[:, :, nr_new * bs:].clone() if r_rem > 0 else None
            st.v_raw_tail[tL] = vr_cat[:, :, nr_new * bs:].clone() if r_rem > 0 else None

            Lq, Lk = q_bhsd.shape[2], k_all.shape[2]
            if Lq == Lk:
                out = F.scaled_dot_product_attention(q_bhsd, k_all, v_all, is_causal=True, enable_gqa=True)
            else:
                # Cap boolean causal mask memory at <= 256 MB even when Lk approaches 1M
                q_step = max(128, min(Lq, 268_435_456 // max(Lk, 1)))
                if q_step >= Lq:
                    causal = torch.ones(Lq, Lk, device=st.device, dtype=torch.bool).tril(Lk - Lq)
                    out = F.scaled_dot_product_attention(q_bhsd, k_all, v_all, attn_mask=causal, enable_gqa=True)
                else:
                    outs = []
                    base_diag = Lk - Lq
                    for qs in range(0, Lq, q_step):
                        qe = min(qs + q_step, Lq)
                        causal = torch.ones(qe - qs, Lk, device=st.device, dtype=torch.bool).tril(base_diag + qs)
                        outs.append(
                            F.scaled_dot_product_attention(
                                q_bhsd[:, :, qs:qe], k_all, v_all, attn_mask=causal, enable_gqa=True
                            )
                        )
                    out = torch.cat(outs, dim=2)
            del k_all, v_all
        else:
            # Always clone from CUDA Graph static input buffers so next replay doesn't overwrite tail!
            if st.tail_k[tL] is None:
                st.tail_k[tL], st.tail_v[tL] = k_bhsd.clone(), v_bhsd.clone()
            else:
                st.tail_k[tL] = torch.cat([st.tail_k[tL], k_bhsd], dim=2)
                st.tail_v[tL] = torch.cat([st.tail_v[tL], v_bhsd], dim=2)

            nb = st.num_full_blocks[tL]
            if nb > st.sink + st.local + 1:
                torch.cuda.current_stream(st.device).wait_event(st.done_events[tL])
                k_g = st.hot_k[sl].view(1, st.hkv, st.n_sel * bs, st.hd)
                v_g = st.hot_v[sl].view(1, st.hkv, st.n_sel * bs, st.hd)
                k_use = torch.cat([k_g, st.tail_k[tL]], dim=2)
                v_use = torch.cat([v_g, st.tail_v[tL]], dim=2)
            elif nb > 0:
                kp, vp = st.fetch_cold_blocks_gpu(tL, nb)
                k_use = torch.cat([kp, st.tail_k[tL]], dim=2)
                v_use = torch.cat([vp, st.tail_v[tL]], dim=2)
            else:
                k_use, v_use = st.tail_k[tL], st.tail_v[tL]

            out = F.scaled_dot_product_attention(q_bhsd, k_use, v_use, enable_gqa=True)

        out_buf.copy_(out.squeeze(0).transpose(0, 1))

    @q4_qsa_mod.eager_break_during_capture
    def _mflash_lookahead_hook(self, lid: int, h_out: torch.Tensor) -> None:
        fc = get_forward_context()
        meta = fc.attn_metadata
        if isinstance(meta, list):
            meta = meta[0]
        if isinstance(meta, dict):
            _GLOBAL_STATE.launch_lookahead(lid, h_out)

    def patched_qsa_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, _ = qkv.split([2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1)

        num_tokens = hidden_states.shape[0]
        # Compute pre-RoPE k_raw ONLY during prefill (num_tokens > 1) for Pre-RoPE block_index
        k_raw = None
        if num_tokens > 1:
            _, k_pre, _ = qkv.split([2 * self.q_size, self.kv_size, self.kv_size], dim=-1)
            k_raw = self.k_norm(k_pre.reshape(-1, self.head_dim)).view(num_tokens, self.num_kv_heads, self.head_dim)

        # Use vLLM's exact fused QK-RMSNorm + M-RoPE + gate kernel!
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        q_bhsd = q.view(num_tokens, self.num_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        k_bhsd = k.view(num_tokens, self.num_kv_heads, self.head_dim).transpose(0, 1).unsqueeze(0)
        v_bhsd = v.view(num_tokens, self.num_kv_heads, self.head_dim).transpose(0, 1).unsqueeze(0)

        out_buf = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        self._mflash_attn_body(positions, q_bhsd, k_bhsd, k_raw, v_bhsd, out_buf)

        out = out_buf.reshape(num_tokens, -1) * torch.sigmoid(gate.reshape(num_tokens, -1))
        res, _ = self.o_proj(out)
        return res

    def patched_layer_forward(self, *args, **kwargs):
        out = orig_layer_fwd(self, *args, **kwargs)
        lid = getattr(self, "layer_idx", None)
        if lid is not None and lid in _GLOBAL_STATE.src_to_tgt:
            h_out = out[0] if isinstance(out, tuple) else out
            self._mflash_lookahead_hook(lid, h_out)
        return out

    q4_qsa_mod.Qwen4ExpQSAAttention.__init__ = patched_qsa_init
    q4_qsa_mod.Qwen4ExpQSAAttention._mflash_attn_body = _mflash_attn_body
    q4_qsa_mod.Qwen4ExpQSAAttention.forward = patched_qsa_forward
    q4_model_mod.Qwen4ExpDecoderLayer._mflash_lookahead_hook = _mflash_lookahead_hook
    q4_model_mod.Qwen4ExpDecoderLayer.forward = patched_layer_forward
    print(
        f"[MFlash-vLLM] Plugin installed! router={router_ckpt}, "
        f"max_seq_len={max_seq_len:,}, kv_dtype={kv_dtype}, engram_fp8={engram_fp8}",
        flush=True,
    )
    return _GLOBAL_STATE
