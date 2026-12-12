"""
Model-agnostic Qwen2 / Llama / Mistral CausalLM wrapper with MFlashKV lookahead routers.

Automatically reads HuggingFace `config.json` and loads single-file or multi-shard
`.safetensors` weights (supporting Qwen2.5-0.5B/1.5B/3B/7B/14B, Llama-3, Mistral, etc.).
Bit-exact with HuggingFace dense forward pass (max_diff == 0.0).
"""
import glob
import json
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .router import LookaheadBlockIndexer, RMSNorm


class MFlashConfig(PretrainedConfig):
    model_type = "mflash_kv"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.base_model_type = kwargs.get("base_model_type", kwargs.get("model_type", "qwen2"))
        self.hidden_size = kwargs.get("hidden_size", 896)
        self.num_hidden_layers = kwargs.get("num_hidden_layers", 24)
        self.num_attention_heads = kwargs.get("num_attention_heads", 14)
        self.num_key_value_heads = kwargs.get("num_key_value_heads", self.num_attention_heads)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.intermediate_size = kwargs.get("intermediate_size", 4864)
        self.vocab_size = kwargs.get("vocab_size", 151936)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)
        self.rope_theta = kwargs.get("rope_theta", 1e6)
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.bos_token_id = kwargs.get("bos_token_id", 151643)
        self.eos_token_id = kwargs.get("eos_token_id", 151645)
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)

        # Qwen2 uses bias on q/k/v projections; Llama/Mistral do not.
        default_qkv_bias = (self.base_model_type == "qwen2")
        self.qkv_bias = kwargs.get("qkv_bias", kwargs.get("attention_bias", default_qkv_bias))

        # MFlashKV sparse routing hyperparameters
        self.block_size = kwargs.get("block_size", 16)
        self.route_heads = kwargs.get("route_heads", 4)
        self.route_head_dim = kwargs.get("route_head_dim", 64)
        self.lookahead_k = kwargs.get("lookahead_k", 32)
        self.sink_blocks = kwargs.get("sink_blocks", 2)
        self.local_blocks = kwargs.get("local_blocks", 4)
        self.sparse_after_layer = kwargs.get("sparse_after_layer", 2)
        self.lookahead_offset = kwargs.get("lookahead_offset", 2)
        self.sparse_mode = kwargs.get("sparse_mode", "dense")  # dense / hard


def precompute_rope(dim: int, end: int, base: float):
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(end, device=freqs.device)
    f = torch.outer(t, freqs).float()
    return torch.cat([f.cos(), f.cos()], -1), torch.cat([f.sin(), f.sin()], -1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    def rot(x):
        return torch.cat([-x[..., x.shape[-1] // 2:], x[..., :x.shape[-1] // 2]], -1)
    return (q * cos + rot(q) * sin).to(q.dtype), (k * cos + rot(k) * sin).to(k.dtype)


class MFlashAttention(nn.Module):
    def __init__(self, config: MFlashConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.n_rep = self.n_heads // self.n_kv
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=config.qkv_bias)
        self.k_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=config.qkv_bias)
        self.v_proj = nn.Linear(config.hidden_size, self.n_kv * self.head_dim, bias=config.qkv_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=False)
        self.bs = config.block_size
        self.sink = config.sink_blocks
        self.local = config.local_blocks
        self._hard = (config.sparse_mode == "hard")

    def _sparse_gather(self, k: torch.Tensor, v: torch.Tensor, selected: torch.Tensor):
        """VRAM sparse gather for training/eval parity. k, v: [B, S, Hkv, D]."""
        B, S, H, D = k.shape
        bs = self.bs
        nfull = S // bs
        rem = S % bs
        if nfull <= self.sink + self.local + 1:
            return k, v, None
        kb = k[:, :nfull * bs].view(B, nfull, bs, H, D)
        vb = v[:, :nfull * bs].view(B, nfull, bs, H, D)
        sink_ids = torch.arange(self.sink, device=k.device)[None, :].expand(B, -1)
        loc_ids = torch.arange(nfull - self.local, nfull, device=k.device)[None, :].expand(B, -1)
        ids = torch.cat([sink_ids, loc_ids, selected.clamp(0, nfull - 1)], -1)
        ids_sorted, _ = ids.sort(-1)
        dup = torch.zeros_like(ids_sorted, dtype=torch.bool)
        dup[:, 1:] = ids_sorted[:, 1:] == ids_sorted[:, :-1]
        gi = ids_sorted[:, :, None, None, None].expand(-1, -1, bs, H, D)
        kg = kb.gather(1, gi).reshape(B, -1, H, D)
        vg = vb.gather(1, gi).reshape(B, -1, H, D)
        dup_tok = dup.repeat_interleave(bs, dim=-1)
        if rem > 0:
            kg = torch.cat([kg, k[:, nfull * bs:]], 1)
            vg = torch.cat([vg, v[:, nfull * bs:]], 1)
            dup_tok = torch.cat([dup_tok, torch.zeros((B, rem), device=k.device, dtype=torch.bool)], -1)
        bias = torch.zeros((B, 1, 1, kg.shape[1]), device=k.device, dtype=k.dtype)
        bias = bias.masked_fill(dup_tok[:, None, None, :], float("-inf"))
        return kg, vg, bias

    def forward(self, x, cos, sin, past_kv=None, use_cache=False, selected=None, capture_kv=None):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
        k_raw = self.k_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k_raw, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], 2)
            v = torch.cat([past_kv[1], v], 2)
        present = (k, v) if use_cache else None

        if capture_kv is not None:
            k.retain_grad()
            v.retain_grad()
            capture_kv["k"] = k
            capture_kv["v"] = v
            capture_kv["k_raw"] = k_raw.detach()
            capture_kv["v_raw"] = v.detach()

        kk, vv, bias = k, v, None
        if self._hard and selected is not None and S == 1:
            kc, vc = k.transpose(1, 2), v.transpose(1, 2)
            kk, vv, bias = self._sparse_gather(kc, vc, selected)
            kk, vv = kk.transpose(1, 2), vv.transpose(1, 2)

        Lq, Lk = q.shape[2], kk.shape[2]
        if bias is not None:
            fb = bias.expand(-1, self.n_heads, Lq, -1)
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=fb, enable_gqa=(self.n_rep > 1))
        elif Lq == Lk and Lq > 1:
            out = F.scaled_dot_product_attention(q, kk, vv, is_causal=True, enable_gqa=(self.n_rep > 1))
        elif Lq > 1:
            causal = torch.ones(Lq, Lk, device=q.device, dtype=torch.bool).tril(Lk - Lq)
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=causal, enable_gqa=(self.n_rep > 1))
        else:
            out = F.scaled_dot_product_attention(q, kk, vv, enable_gqa=(self.n_rep > 1))

        out = out.transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(out), present, k_raw, v


class MFlashBlock(nn.Module):
    def __init__(self, layer_id: int, config: MFlashConfig):
        super().__init__()
        self.layer_id = layer_id
        self.attn = MFlashAttention(config, layer_id)
        self.in_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gate = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.indexer = LookaheadBlockIndexer(
            config.hidden_size,
            config.num_key_value_heads,
            config.head_dim,
            config.block_size,
            config.route_heads,
            config.route_head_dim,
        )

    def forward(self, h, cos, sin, past_kv=None, use_cache=False, selected=None, capture_kv=None):
        a, present, k_raw, v_full = self.attn(
            self.in_norm(h), cos, sin, past_kv, use_cache, selected, capture_kv
        )
        h_mid = h + a
        f = self.post_norm(h_mid)
        h_out = h_mid + self.down(F.silu(self.gate(f)) * self.up(f))
        return h_out, present, h_mid, k_raw, v_full


class MFlashModel(nn.Module):
    def __init__(self, config: MFlashConfig):
        super().__init__()
        self.config = config
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([MFlashBlock(i, config) for i in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        c, s = precompute_rope(config.head_dim, config.max_position_embeddings, config.rope_theta)
        self.register_buffer("cos", c, persistent=False)
        self.register_buffer("sin", s, persistent=False)
        self._bi_cache = {}
        self._kv_tail = {}

    def ensure_rope(self, req_len: int, device):
        if self.cos.shape[0] < req_len:
            c, s = precompute_rope(self.config.head_dim, req_len, self.config.rope_theta)
            self.cos = c.to(device)
            self.sin = s.to(device)

    def _update_bi_cache(self, layer_idx: int, k_raw_step: torch.Tensor, v_step: torch.Tensor):
        bs = self.config.block_size
        if layer_idx in self._kv_tail:
            k_cat = torch.cat([self._kv_tail[layer_idx][0], k_raw_step], dim=2)
            v_cat = torch.cat([self._kv_tail[layer_idx][1], v_step], dim=2)
        else:
            k_cat, v_cat = k_raw_step, v_step
        S = k_cat.shape[2]
        nfull, rem = S // bs, S % bs
        if nfull > 0:
            new_bi = self.layers[layer_idx].indexer.build_block_index(
                k_cat[:, :, :nfull * bs], v_cat[:, :, :nfull * bs]
            )
            if layer_idx in self._bi_cache and self._bi_cache[layer_idx] is not None:
                self._bi_cache[layer_idx] = torch.cat([self._bi_cache[layer_idx], new_bi], dim=1)
            else:
                self._bi_cache[layer_idx] = new_bi
        if rem > 0:
            self._kv_tail[layer_idx] = (k_cat[:, :, nfull * bs:].detach(), v_cat[:, :, nfull * bs:].detach())
        else:
            self._kv_tail.pop(layer_idx, None)

    def forward(self, input_ids, past_kv=None, use_cache=False, oracle_blocks=None, capture_for_distill=False):
        B, S = input_ids.shape
        is_prefill = (past_kv is None or past_kv[0] is None)
        h = self.embed(input_ids)
        if capture_for_distill:
            h = h.detach().requires_grad_(True)
        if is_prefill:
            self._bi_cache = {}
            self._kv_tail = {}
        past_len = past_kv[0][0].shape[2] if not is_prefill else 0
        self.ensure_rope(past_len + S, input_ids.device)
        pos = torch.arange(past_len, past_len + S, device=input_ids.device)
        cos, sin = self.cos[pos], self.sin[pos]
        past_kv = past_kv or [None] * len(self.layers)

        presents, h_mids, kv_caps = [], [], []
        off = self.config.lookahead_offset

        for i, layer in enumerate(self.layers):
            sel = None
            can_predict = (i >= self.config.sparse_after_layer and len(h_mids) >= off)
            if not is_prefill and S == 1 and can_predict:
                prev2 = h_mids[i - off]
                bi = self._bi_cache.get(i)
                if bi is not None:
                    sc = layer.indexer.predict_scores(prev2, bi)
                    nb = sc.shape[-1]
                    if nb > self.config.sink_blocks + self.config.local_blocks:
                        sc[:, :, :self.config.sink_blocks] = -1e4
                        sc[:, :, nb - self.config.local_blocks:] = -1e4
                    ek = min(self.config.lookahead_k, nb)
                    sel = sc.topk(ek, dim=-1).indices[:, 0, :]

            if oracle_blocks is not None and i >= self.config.sparse_after_layer:
                sel = oracle_blocks.to(input_ids.device)

            cap = {} if capture_for_distill else None
            h, present, h_mid, k_raw, v_full = layer(h, cos, sin, past_kv[i], use_cache, sel, cap)
            presents.append(present)
            h_mids.append(h_mid.detach() if capture_for_distill else h_mid)
            kv_caps.append(cap)

            if use_cache and not capture_for_distill:
                with torch.no_grad():
                    self._update_bi_cache(i, k_raw.detach(), v_full[:, :, -S:, :].detach())

        return self.norm(h), presents, h_mids, kv_caps


class MFlashForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MFlashConfig

    def __init__(self, config: MFlashConfig = None):
        config = config or MFlashConfig()
        super().__init__(config)
        self.model = MFlashModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.model.embed.weight = self.lm_head.weight
        self.post_init()

    def set_sparse_mode(self, mode: str):
        self.config.sparse_mode = mode
        for layer in self.model.layers:
            layer.attn._hard = (mode == "hard")

    @classmethod
    def from_pretrained_hf(cls, model_dir: str, sparse_mode: str = "dense", router_ckpt: str = None, **kwargs):
        """Load any Qwen2 / Llama / Mistral safetensors checkpoint (single or sharded)."""
        with open(os.path.join(model_dir, "config.json"), "r") as f:
            d = json.load(f)
        d["base_model_type"] = d.get("model_type", "qwen2")
        d.update(kwargs)
        d["sparse_mode"] = sparse_mode

        # Discover safetensors shard(s)
        shard_files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

        # Auto-detect qkv_bias from actual checkpoint keys
        first_keys = set()
        for sf in shard_files:
            with safe_open(sf, framework="pt") as f:
                first_keys.update(f.keys())
        d["qkv_bias"] = any(k.endswith(".self_attn.q_proj.bias") for k in first_keys)

        cfg = MFlashConfig(**d)
        model = cls(cfg)

        mp = {}
        for sf in shard_files:
            with safe_open(sf, framework="pt") as f:
                for k in f.keys():
                    nk = k.replace(".self_attn.", ".attn.").replace(".input_layernorm.", ".in_norm.")
                    nk = nk.replace(".post_attention_layernorm.", ".post_norm.")
                    nk = nk.replace(".mlp.gate_proj.", ".gate.").replace(".mlp.up_proj.", ".up.").replace(".mlp.down_proj.", ".down.")
                    nk = nk.replace("model.embed_tokens.weight", "model.embed.weight")
                    mp[nk] = f.get_tensor(k)

        miss, unexp = model.load_state_dict(mp, strict=False)
        if router_ckpt and router_ckpt != "none" and os.path.exists(router_ckpt):
            rst = torch.load(router_ckpt, map_location="cpu")
            model.load_state_dict(rst, strict=False)
        return model, miss, unexp

    def forward(self, input_ids, past_key_values=None, use_cache=False, labels=None, oracle_blocks=None, **kw):
        h, pkv, _, _ = self.model(input_ids, past_key_values, use_cache, oracle_blocks)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            x = logits[..., :-1, :].contiguous()
            y = labels[..., 1:].contiguous()
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=pkv)

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens=16, eos_token_id=None, do_sample=False,
                 temperature=1.0, top_k=0, oracle_block=None, **kw):
        eos_id = self.config.eos_token_id if eos_token_id is None else eos_token_id
        out, pkv = input_ids, None
        for _ in range(max_new_tokens):
            ob = torch.tensor([[oracle_block]], device=input_ids.device) if oracle_block is not None else None
            o = self.forward(out[:, -1:] if pkv is not None else out, pkv, use_cache=True, oracle_blocks=ob)
            logits = o.logits[:, -1]
            if do_sample and top_k > 0:
                logits[logits < torch.topk(logits, top_k)[0][..., -1, None]] = -float("inf")
            nxt = (
                torch.multinomial(torch.softmax(logits / temperature, -1), 1)
                if do_sample
                else logits.argmax(-1, keepdim=True)
            )
            out = torch.cat([out, nxt], -1)
            pkv = o.past_key_values
            if isinstance(eos_id, (list, tuple)):
                if all(int(x) in eos_id for x in nxt.view(-1)):
                    break
            elif (nxt == eos_id).all():
                break
        return out
