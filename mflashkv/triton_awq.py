"""
Fused Triton AWQ-4bit GEMV & MoE Kernels for M=1 Decode (Zero CPU-GPU Sync).

Eliminates:
  - Python per-expert loops and .item() / torch.where() GPU-CPU syncs
  - Intermediate unpacked BF16 weight allocations
  - Redundant kernel launches (entire 8-expert MoE layer runs in just 2 kernel launches!)

AWQ GEMM packing convention (group_size=128):
  - qweight: [K, N // 8] int32, where each int32 holds 8 logical cols (0..7)
    at bit shifts (0, 16, 4, 20, 8, 24, 12, 28) -> nibble order (0, 4, 1, 5, 2, 6, 3, 7).
  - qzeros:  [K // 128, N // 8] int32 (same nibble packing).
  - scales:  [K // 128, N] bfloat16.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _awq4_gemv_kernel(
    x_ptr,          # [K] bf16
    qw_ptr,         # [K, N_PACK] int32
    qz_ptr,         # [G, N_PACK] int32
    sc_ptr,         # [G, N] bf16
    bias_ptr,       # [N] bf16 (optional)
    out_ptr,        # [N] bf16
    K: tl.constexpr,
    N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,   # 128
    BLOCK_PACK: tl.constexpr,   # number of int32 packed columns per program (e.g. 16 -> 128 output cols)
):
    pid = tl.program_id(0)
    N_PACK: tl.constexpr = N // 8
    pack_offs = pid * BLOCK_PACK + tl.arange(0, BLOCK_PACK)
    pack_mask = pack_offs < N_PACK

    # Shifts for logical cols 0..7 inside each AWQ int32
    # We process 8 nibbles in parallel using a 2D [BLOCK_PACK, 8] layout
    shifts = tl.tensor([0, 16, 4, 20, 8, 24, 12, 28], dtype=tl.int32) if False else None
    # Triton-compatible constant shift vector [1, 8]:
    lane = tl.arange(0, 8)
    # logical col j -> nibble = (j // 2) + (j % 2) * 4 -> shift = nibble * 4
    bit_shifts = ((lane // 2) + (lane % 2) * 4) * 4  # [0, 16, 4, 20, 8, 24, 12, 28]

    acc = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
    k_sub = tl.arange(0, GROUP_SIZE)  # [128]
    out_cols = pack_offs[:, None] * 8 + lane[None, :]  # [BLOCK_PACK, 8]
    col_mask = pack_mask[:, None]

    num_groups: tl.constexpr = K // GROUP_SIZE
    for g in range(num_groups):
        # Load zeros [BLOCK_PACK] -> unpack to [BLOCK_PACK, 8]
        qz = tl.load(qz_ptr + g * N_PACK + pack_offs, mask=pack_mask, other=0)
        z = ((qz[:, None] >> bit_shifts[None, :]) & 0xF).to(tl.float32)
        # Load scales [BLOCK_PACK, 8]
        s = tl.load(sc_ptr + g * N + out_cols, mask=col_mask, other=0.0).to(tl.float32)

        # Load x chunk [GROUP_SIZE]
        x_g = tl.load(x_ptr + g * GROUP_SIZE + k_sub).to(tl.float32)

        # Accumulate within group: sum_k x[k] * (w[k] - z) * s = s * (sum_k x[k]*w[k] - z * sum_k x[k])
        # Factoring out s and z saves 128x FMA/mul operations inside the inner loop!
        x_sum = tl.sum(x_g, axis=0)
        g_acc = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)

        # Process 16 K elements at a time for high register reuse & coalesced int32 loads
        for kb in range(0, GROUP_SIZE, 16):
            kk = g * GROUP_SIZE + kb + tl.arange(0, 16)  # [16]
            x_v = tl.load(x_ptr + kk).to(tl.float32)     # [16]
            # qw: [16, BLOCK_PACK] int32
            qw = tl.load(
                qw_ptr + kk[:, None] * N_PACK + pack_offs[None, :],
                mask=pack_mask[None, :],
                other=0,
            )
            # Unpack 8 nibbles -> [16, BLOCK_PACK, 8] and dot with x_v [16, 1, 1]
            w_u = ((qw[:, :, None] >> bit_shifts[None, None, :]) & 0xF).to(tl.float32)
            g_acc += tl.sum(w_u * x_v[:, None, None], axis=0)

        acc += (g_acc - z * x_sum) * s

    if HAS_BIAS:
        b = tl.load(bias_ptr + out_cols, mask=col_mask, other=0.0).to(tl.float32)
        acc += b
    tl.store(out_ptr + out_cols, acc.to(tl.bfloat16), mask=col_mask)


@triton.jit
def _awq4_moe_gate_up_silu_kernel(
    x_ptr,           # [K] bf16
    g_qw_ptr,        # [E, K, N_PACK] int32
    g_qz_ptr,        # [E, G, N_PACK] int32
    g_sc_ptr,        # [E, G, N] bf16
    u_qw_ptr,        # [E, K, N_PACK] int32
    u_qz_ptr,        # [E, G, N_PACK] int32
    u_sc_ptr,        # [E, G, N] bf16
    topk_ids_ptr,    # [TOPK] int64
    out_ptr,         # [TOPK, N] bf16
    K: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_PACK: tl.constexpr,
):
    pid_e = tl.program_id(0)  # 0 .. TOPK-1
    pid_n = tl.program_id(1)
    expert_id = tl.load(topk_ids_ptr + pid_e).to(tl.int64)

    N_PACK: tl.constexpr = N // 8
    num_groups: tl.constexpr = K // GROUP_SIZE
    pack_offs = pid_n * BLOCK_PACK + tl.arange(0, BLOCK_PACK)
    pack_mask = pack_offs < N_PACK
    lane = tl.arange(0, 8)
    bit_shifts = ((lane // 2) + (lane % 2) * 4) * 4
    out_cols = pack_offs[:, None] * 8 + lane[None, :]
    col_mask = pack_mask[:, None]

    e_qw_base = expert_id * (K * N_PACK)
    e_qz_base = expert_id * (num_groups * N_PACK)
    e_sc_base = expert_id * (num_groups * N)

    acc_g = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
    k_sub = tl.arange(0, GROUP_SIZE)

    for g in range(num_groups):
        x_g = tl.load(x_ptr + g * GROUP_SIZE + k_sub).to(tl.float32)
        x_sum = tl.sum(x_g, axis=0)

        qz_g = tl.load(g_qz_ptr + e_qz_base + g * N_PACK + pack_offs, mask=pack_mask, other=0)
        z_g = ((qz_g[:, None] >> bit_shifts[None, :]) & 0xF).to(tl.float32)
        s_g = tl.load(g_sc_ptr + e_sc_base + g * N + out_cols, mask=col_mask, other=0.0).to(tl.float32)

        qz_u = tl.load(u_qz_ptr + e_qz_base + g * N_PACK + pack_offs, mask=pack_mask, other=0)
        z_u = ((qz_u[:, None] >> bit_shifts[None, :]) & 0xF).to(tl.float32)
        s_u = tl.load(u_sc_ptr + e_sc_base + g * N + out_cols, mask=col_mask, other=0.0).to(tl.float32)

        gg = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
        gu = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
        for kb in range(0, GROUP_SIZE, 16):
            kk = g * GROUP_SIZE + kb + tl.arange(0, 16)
            x_v = tl.load(x_ptr + kk).to(tl.float32)
            qw_g = tl.load(g_qw_ptr + e_qw_base + kk[:, None] * N_PACK + pack_offs[None, :], mask=pack_mask[None, :], other=0)
            qw_u = tl.load(u_qw_ptr + e_qw_base + kk[:, None] * N_PACK + pack_offs[None, :], mask=pack_mask[None, :], other=0)
            w_g = ((qw_g[:, :, None] >> bit_shifts[None, None, :]) & 0xF).to(tl.float32)
            w_u = ((qw_u[:, :, None] >> bit_shifts[None, None, :]) & 0xF).to(tl.float32)
            gg += tl.sum(w_g * x_v[:, None, None], axis=0)
            gu += tl.sum(w_u * x_v[:, None, None], axis=0)

        acc_g += (gg - z_g * x_sum) * s_g
        acc_u += (gu - z_u * x_sum) * s_u

    # SiLU(gate) * up
    silu_g = acc_g * tl.sigmoid(acc_g)
    res = (silu_g * acc_u).to(tl.bfloat16)
    tl.store(out_ptr + pid_e * N + out_cols, res, mask=col_mask)


@triton.jit
def _awq4_moe_down_kernel(
    h_ptr,           # [TOPK, K] bf16
    d_qw_ptr,        # [E, K, N_PACK] int32
    d_qz_ptr,        # [E, G, N_PACK] int32
    d_sc_ptr,        # [E, G, N] bf16
    topk_ids_ptr,    # [TOPK] int64
    topk_w_ptr,      # [TOPK] bf16/fp32
    out_ptr,         # [TOPK, N] bf16  (summed over TOPK in PyTorch: out.sum(0))
    K: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_PACK: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert_id = tl.load(topk_ids_ptr + pid_e).to(tl.int64)
    w_route = tl.load(topk_w_ptr + pid_e).to(tl.float32)

    N_PACK: tl.constexpr = N // 8
    num_groups: tl.constexpr = K // GROUP_SIZE
    pack_offs = pid_n * BLOCK_PACK + tl.arange(0, BLOCK_PACK)
    pack_mask = pack_offs < N_PACK
    lane = tl.arange(0, 8)
    bit_shifts = ((lane // 2) + (lane % 2) * 4) * 4
    out_cols = pack_offs[:, None] * 8 + lane[None, :]
    col_mask = pack_mask[:, None]

    e_qw_base = expert_id * (K * N_PACK)
    e_qz_base = expert_id * (num_groups * N_PACK)
    e_sc_base = expert_id * (num_groups * N)
    h_base = pid_e * K

    acc = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
    k_sub = tl.arange(0, GROUP_SIZE)

    for g in range(num_groups):
        x_g = tl.load(h_ptr + h_base + g * GROUP_SIZE + k_sub).to(tl.float32)
        x_sum = tl.sum(x_g, axis=0)
        qz = tl.load(d_qz_ptr + e_qz_base + g * N_PACK + pack_offs, mask=pack_mask, other=0)
        z = ((qz[:, None] >> bit_shifts[None, :]) & 0xF).to(tl.float32)
        s = tl.load(d_sc_ptr + e_sc_base + g * N + out_cols, mask=col_mask, other=0.0).to(tl.float32)

        gd = tl.zeros((BLOCK_PACK, 8), dtype=tl.float32)
        for kb in range(0, GROUP_SIZE, 16):
            kk = g * GROUP_SIZE + kb + tl.arange(0, 16)
            x_v = tl.load(h_ptr + h_base + kk).to(tl.float32)
            qw = tl.load(d_qw_ptr + e_qw_base + kk[:, None] * N_PACK + pack_offs[None, :], mask=pack_mask[None, :], other=0)
            w_d = ((qw[:, :, None] >> bit_shifts[None, None, :]) & 0xF).to(tl.float32)
            gd += tl.sum(w_d * x_v[:, None, None], axis=0)

        acc += (gd - z * x_sum) * s

    res = (acc * w_route).to(tl.bfloat16)
    tl.store(out_ptr + pid_e * N + out_cols, res, mask=col_mask)


def triton_awq4_gemv(x: torch.Tensor, qweight: torch.Tensor, qzeros: torch.Tensor,
                     scales: torch.Tensor, bias: torch.Tensor = None, group_size: int = 128) -> torch.Tensor:
    """Fused AWQ-4bit GEMV for a single token vector x: [..., K] (numel == K) -> [..., N]."""
    orig_shape = x.shape[:-1]
    K = qweight.shape[0]
    N = qweight.shape[1] * 8
    x_1d = x.reshape(K).contiguous()
    out = torch.empty((N,), dtype=torch.bfloat16, device=x.device)
    BLOCK_PACK = 8  # 64 output cols per program -> high SM occupancy
    grid = (triton.cdiv(N // 8, BLOCK_PACK),)
    _awq4_gemv_kernel[grid](
        x_1d, qweight, qzeros, scales,
        bias if bias is not None else out,
        out,
        K=K, N=N, HAS_BIAS=(bias is not None), GROUP_SIZE=group_size, BLOCK_PACK=BLOCK_PACK,
        num_warps=4,
    )
    return out.view(*orig_shape, N)


def triton_awq4_moe_decode(
    x_1d: torch.Tensor,         # [1, K] bf16
    g_qw, g_qz, g_sc,
    u_qw, u_qz, u_sc,
    d_qw, d_qz, d_sc,
    topk_ids: torch.Tensor,     # [1, TOPK] int64
    topk_weights: torch.Tensor, # [1, TOPK] bf16/fp32
    group_size: int = 128,
) -> torch.Tensor:
    """Entire 8-expert AWQ-4bit MoE layer for 1 decode token in 2 Triton kernel launches (0 sync!)."""
    K = g_qw.shape[1]
    I = g_qw.shape[2] * 8
    topk = topk_ids.shape[-1]
    x_flat = x_1d.reshape(K).contiguous()
    ids_flat = topk_ids.reshape(topk).contiguous()
    w_flat = topk_weights.reshape(topk).contiguous()

    mid = torch.empty((topk, I), dtype=torch.bfloat16, device=x_1d.device)
    BLOCK_PACK_I = 8
    _awq4_moe_gate_up_silu_kernel[(topk, triton.cdiv(I // 8, BLOCK_PACK_I))](
        x_flat, g_qw, g_qz, g_sc, u_qw, u_qz, u_sc, ids_flat, mid,
        K=K, N=I, GROUP_SIZE=group_size, BLOCK_PACK=BLOCK_PACK_I,
        num_warps=4,
    )

    partial = torch.empty((topk, K), dtype=torch.bfloat16, device=x_1d.device)
    BLOCK_PACK_K = 8
    _awq4_moe_down_kernel[(topk, triton.cdiv(K // 8, BLOCK_PACK_K))](
        mid, d_qw, d_qz, d_sc, ids_flat, w_flat, partial,
        K=I, N=K, GROUP_SIZE=group_size, BLOCK_PACK=BLOCK_PACK_K,
        num_warps=4,
    )
    return partial.sum(dim=0, keepdim=True)
