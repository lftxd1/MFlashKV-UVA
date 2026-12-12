"""
Zero-dependency AWQ-4bit loader for Qwen4-35B-A3B (Qwen4MoeForCausalLM).

Features:
  - Standard AWQ GEMM INT4 unpacking (group_size=128) in pure PyTorch/BF16:
    * Zero external C++ compilation (no gptqmodel/autoawq required).
    * Full autograd activation-gradient support (enables Stage 1 grad_kv distillation).
  - Automatically places the ~41 GB Engram N-gram tables on CPU RAM (0 VRAM).
  - Automatically skips Vision Tower & MTP heads for pure-text tasks.
  - Total GPU VRAM footprint: ~21-23 GB (fits easily on a single 48 GB RTX 4090).
"""
import gc
import json
import os
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeForCausalLM,
    Qwen4MoeTextConfig,
)
from .triton_awq import triton_awq4_gemv, triton_awq4_moe_decode

# Standard AWQ GEMM nibble unpack order: logical cols 0..7 live at nibbles (0,4,1,5,2,6,3,7)
_AWQ_UNPACK_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)


def unpack_awq_int4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """
    Unpack AWQ GEMM INT4 tensors into BF16 weight [out_features, in_features] for F.linear.
      qweight: [in_features, out_features // 8] int32
      qzeros:  [in_features // group_size, out_features // 8] int32
      scales:  [in_features // group_size, out_features] bfloat16
    """
    in_f, out_pack = qweight.shape
    out_f = out_pack * 8
    n_groups = scales.shape[0]

    shifts = torch.tensor(_AWQ_UNPACK_SHIFTS, device=qweight.device, dtype=torch.int32)
    # [in_f, out_pack, 8] -> [in_f, out_f]
    w_int = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(in_f, out_f)
    z_int = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).reshape(n_groups, out_f)

    w_bf16 = w_int.view(n_groups, group_size, out_f).to(scales.dtype)
    z_bf16 = z_int.unsqueeze(1).to(scales.dtype)
    s_bf16 = scales.unsqueeze(1)
    # Dequantize: (w - z) * scale -> [in_f, out_f] -> transpose to [out_f, in_f]
    return ((w_bf16 - z_bf16) * s_bf16).reshape(in_f, out_f).t()


class _AWQ4LinearFn(torch.autograd.Function):
    """Memory-exact AWQ4 matmul: never retains unpacked BF16 weights in autograd graph."""

    @staticmethod
    def forward(ctx, x, qweight, qzeros, scales, bias, group_size):
        ctx.save_for_backward(qweight, qzeros, scales)
        ctx.group_size = group_size
        ctx.in_dtype = x.dtype
        w = unpack_awq_int4(qweight, qzeros, scales, group_size)
        return F.linear(x.to(w.dtype), w, bias)

    @staticmethod
    def backward(ctx, grad_out):
        qweight, qzeros, scales = ctx.saved_tensors
        w = unpack_awq_int4(qweight, qzeros, scales, ctx.group_size)
        # grad_x = grad_out @ w  (w is [out_f, in_f])
        grad_x = torch.matmul(grad_out.to(w.dtype), w).to(ctx.in_dtype)
        return grad_x, None, None, None, None, None


class AWQ4Linear(nn.Module):
    """Drop-in 4-bit AWQ linear layer supporting zero-bloat activation gradients."""

    def __init__(self, in_features: int, out_features: int, group_size: int = 128, bias: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty((in_features, out_features // 8), dtype=torch.int32))
        self.register_buffer("qzeros", torch.empty((in_features // group_size, out_features // 8), dtype=torch.int32))
        self.register_buffer("scales", torch.empty((in_features // group_size, out_features), dtype=torch.bfloat16))
        if bias:
            self.bias = nn.Parameter(torch.empty((out_features,), dtype=torch.bfloat16))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _AWQ4LinearFn.apply(x, self.qweight, self.qzeros, self.scales, self.bias, self.group_size)
        # Fast fused Triton GEMV for single-token decode (M == 1)
        if x.numel() == self.in_features and x.is_cuda:
            return triton_awq4_gemv(x, self.qweight, self.qzeros, self.scales, self.bias, self.group_size)
        w = unpack_awq_int4(self.qweight, self.qzeros, self.scales, self.group_size)
        return F.linear(x.to(w.dtype), w, self.bias)


class AWQ4Experts(nn.Module):
    """3D packed 4-bit AWQ MoE experts matching Qwen4MoeTextExperts interface."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn, group_size: int = 128):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.group_size = group_size

        # 3D packed buffers: [E, in, out//8]
        for name, in_d, out_d in [
            ("gate", hidden_dim, intermediate_dim),
            ("up", hidden_dim, intermediate_dim),
            ("down", intermediate_dim, hidden_dim),
        ]:
            self.register_buffer(f"{name}_qweight", torch.empty((num_experts, in_d, out_d // 8), dtype=torch.int32))
            self.register_buffer(
                f"{name}_qzeros", torch.empty((num_experts, in_d // group_size, out_d // 8), dtype=torch.int32)
            )
            self.register_buffer(
                f"{name}_scales", torch.empty((num_experts, in_d // group_size, out_d), dtype=torch.bfloat16)
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        use_custom_fn = torch.is_grad_enabled() and hidden_states.requires_grad
        # Fast fused Triton MoE kernel for M == 1 decode (0 CPU-GPU sync, 2 launches/layer!)
        if not use_custom_fn and hidden_states.shape[0] == 1 and hidden_states.is_cuda:
            return triton_awq4_moe_decode(
                hidden_states,
                self.gate_qweight, self.gate_qzeros, self.gate_scales,
                self.up_qweight, self.up_qzeros, self.up_scales,
                self.down_qweight, self.down_qzeros, self.down_scales,
                top_k_index, top_k_weights, self.group_size,
            ).to(hidden_states.dtype)

        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            e = int(expert_idx[0].item())
            if e == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            cur = hidden_states[token_idx]
            if use_custom_fn:
                g = _AWQ4LinearFn.apply(cur, self.gate_qweight[e], self.gate_qzeros[e], self.gate_scales[e], None, self.group_size)
                u = _AWQ4LinearFn.apply(cur, self.up_qweight[e], self.up_qzeros[e], self.up_scales[e], None, self.group_size)
                h = self.act_fn(g) * u
                out = _AWQ4LinearFn.apply(h, self.down_qweight[e], self.down_qzeros[e], self.down_scales[e], None, self.group_size)
            else:
                wg = unpack_awq_int4(self.gate_qweight[e], self.gate_qzeros[e], self.gate_scales[e], self.group_size)
                wu = unpack_awq_int4(self.up_qweight[e], self.up_qzeros[e], self.up_scales[e], self.group_size)
                wd = unpack_awq_int4(self.down_qweight[e], self.down_qzeros[e], self.down_scales[e], self.group_size)
                h = self.act_fn(F.linear(cur, wg)) * F.linear(cur, wu)
                out = F.linear(h, wd)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(cur.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))
        return final_hidden_states


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def _get_submodule(root: nn.Module, path: str) -> nn.Module:
    cur = root
    for p in path.split("."):
        cur = getattr(cur, p)
    return cur


def load_qwen4_awq_for_causal_lm(model_dir: str, device: str = "cuda:0") -> Qwen4MoeForCausalLM:
    """
    Load Qwen4-35B-A3B-AWQ-4bit into Qwen4MoeForCausalLM:
      - 40 decoder layers (4-bit AWQ) + lm_head + embed_tokens on GPU (~22 GB VRAM)
      - 128 Engram N-gram tables (~41 GB BF16) on CPU RAM (0 VRAM)
      - Vision tower & MTP tensors skipped
    """
    raw_cfg = json.load(open(os.path.join(model_dir, "config.json")))
    text_cfg_dict = raw_cfg.get("text_config", raw_cfg)
    group_size = raw_cfg.get("quantization_config", {}).get("group_size", 128)
    text_cfg = Qwen4MoeTextConfig(**text_cfg_dict)
    text_cfg._attn_implementation = "sdpa"

    idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
    wm = idx["weight_map"]

    # Map checkpoint keys: "model.language_model.X" -> "model.X" for Qwen4MoeForCausalLM
    def remap_key(k: str):
        if k.startswith("model.visual.") or k.startswith("mtp."):
            return None
        if k.startswith("model.language_model."):
            return "model." + k[len("model.language_model."):]
        return k

    # Identify all quantized linear modules (excluding experts.* which go into AWQ4Experts)
    awq_linears = set()
    for k in wm.keys():
        rk = remap_key(k)
        if rk and rk.endswith(".qweight") and ".mlp.experts." not in rk:
            awq_linears.add(rk[:-len(".qweight")])

    print(f"[Qwen4-AWQ] Initializing empty Qwen4MoeForCausalLM ({text_cfg.num_hidden_layers} layers)...", flush=True)
    with init_empty_weights():
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace quantized nn.Linear with AWQ4Linear, and Qwen4MoeTextExperts with AWQ4Experts
    for mod_path in sorted(awq_linears):
        old = _get_submodule(model, mod_path)
        new_lin = AWQ4Linear(old.in_features, old.out_features, group_size=group_size, bias=(old.bias is not None))
        _set_submodule(model, mod_path, new_lin)

    for layer in model.model.layers:
        exp = layer.mlp.experts
        new_exp = AWQ4Experts(
            exp.num_experts, exp.hidden_dim, exp.intermediate_dim, exp.act_fn, group_size=group_size
        )
        layer.mlp.experts = new_exp

    # Materialize remaining meta params/buffers on target device (CPU for ngram_embedding, GPU for rest)
    for name, mod in model.named_modules():
        is_ngram_emb = name.endswith("ngram_embedding")
        tgt_dev = "cpu" if is_ngram_emb else device
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.device.type == "meta":
                dt = torch.bfloat16 if p.is_floating_point() else p.dtype
                mod._parameters[pname] = nn.Parameter(
                    torch.empty(p.shape, dtype=dt, device=tgt_dev), requires_grad=False
                )
        for bname, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                dt = torch.bfloat16 if b.is_floating_point() else b.dtype
                mod._buffers[bname] = torch.empty(b.shape, dtype=dt, device=tgt_dev)
        # Re-init non-persistent buffers like rotary/ngram offsets if needed
        if isinstance(mod, (AWQ4Linear, AWQ4Experts)):
            mod.to(device)

    # Recompute non-persistent rotary_emb buffers cleanly on GPU
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)

    # Recompute non-persistent buffers on NGramEmbedding (layer_multipliers, head_vocab_sizes, head_offsets)
    for layer in model.model.layers:
        if hasattr(layer, "ple") and hasattr(layer.ple, "ple_embedding"):
            ne = layer.ple.ple_embedding
            if hasattr(ne, "ngram_heads_vocab_sizes"):
                ne.ngram_heads_vocab_sizes = torch.tensor(ne.head_vocab_sizes, dtype=torch.long, device=device)
                ne.ngram_heads_offsets = torch.tensor(ne.head_offsets, dtype=torch.long, device=device)
                # Recompute deterministic layer multipliers
                rng = torch.Generator()
                rng.manual_seed(ne.seed + ne.layer_idx)
                mults = torch.randint(1, 2**31 - 1, (ne.ngram_size,), generator=rng, dtype=torch.long) | 1
                ne.layer_multipliers = mults.to(device)

    # Group checkpoint keys by safetensors shard file for fast sequential streaming
    file_to_keys = defaultdict(list)
    for orig_k, fname in wm.items():
        rk = remap_key(orig_k)
        if rk is not None:
            file_to_keys[fname].append((orig_k, rk))

    # Collect sharded ngram_embedding weights per module path
    ngram_shards = defaultdict(dict)  # mod_path -> {shard_idx: tensor_cpu}
    state_dict_map = dict(model.named_parameters())
    state_dict_map.update(dict(model.named_buffers()))

    loaded = 0
    for fidx, (fname, pairs) in enumerate(sorted(file_to_keys.items()), 1):
        fpath = os.path.join(model_dir, fname)
        with safe_open(fpath, framework="pt", device="cpu") as f:
            for orig_k, rk in pairs:
                # 1) Sharded Engram N-gram tables -> stay on CPU!
                if ".ngram_embedding.shard_" in rk:
                    prefix, rest = rk.split(".shard_")
                    s_idx = int(rest.split(".")[0])
                    ngram_shards[prefix][s_idx] = f.get_tensor(orig_k).to(torch.bfloat16)
                    loaded += 1
                    continue

                # 2) Packed 3D AWQ MoE experts: model.layers.L.mlp.experts.E.{gate,up,down}_proj.{qweight,qzeros,scales}
                if ".mlp.experts." in rk:
                    parts = rk.split(".")
                    # e.g. ['model','layers','0','mlp','experts','12','gate_proj','qweight']
                    layer_i = int(parts[2])
                    exp_i = int(parts[5])
                    proj_short = parts[6].replace("_proj", "")  # gate / up / down
                    kind = parts[7]  # qweight / qzeros / scales
                    exp_mod = model.model.layers[layer_i].mlp.experts
                    buf = getattr(exp_mod, f"{proj_short}_{kind}")
                    t = f.get_tensor(orig_k)
                    if kind == "scales":
                        t = t.to(torch.bfloat16)
                    buf[exp_i].copy_(t.to(device, non_blocking=True))
                    loaded += 1
                    continue

                # 3) Standard params & AWQ4Linear buffers
                if rk in state_dict_map:
                    dst = state_dict_map[rk]
                    t = f.get_tensor(orig_k)
                    if dst.is_floating_point():
                        t = t.to(dst.dtype)
                    dst.data.copy_(t.to(dst.device, non_blocking=True))
                    loaded += 1

        if fidx % 10 == 0 or fidx == len(file_to_keys):
            print(f"  [load {fidx}/{len(file_to_keys)}] {fname} | vram={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    # Assemble sharded Engram N-gram tables in CPU RAM
    for mod_path, shards in ngram_shards.items():
        ordered = [shards[i] for i in sorted(shards.keys())]
        full_w = torch.cat(ordered, dim=0)
        mod = _get_submodule(model, mod_path)
        mod.weight = nn.Parameter(full_w, requires_grad=False)
        del ordered, shards
    ngram_shards.clear()
    gc.collect()
    torch.cuda.synchronize()
    print(f"[Qwen4-AWQ] Loaded {loaded} tensors! GPU VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return model.eval()
