"""
Zero-CPU-Sync Triton UVA Gather Kernels (BF16 & Per-Block Symmetric INT8).

GPU threads directly dereference pinned host memory pointers (Unified Virtual Addressing)
using GPU-resident block IDs and write gathered KV blocks into a VRAM ring buffer in
SDPA-ready [Hkv, N_BLK, bs, D] layout (zero .cpu() sync, zero permute, zero allocation).

The INT8 variant cuts both CPU Pinned RAM cold KV footprint and PCIe transfer bandwidth
by 50% (1M Qwen4-35B-A3B cold pool drops from 21.48 GB -> 10.74 GB) with on-the-fly
register dequantization to BF16.

Supports arbitrary head_dim (including non-power-of-2 such as 96), num_kv_heads, and block_size.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def uva_gather_kv_kernel(
    cold_k_ptr: tl.pointer_type(tl.bfloat16),  # [max_blocks, Hkv, bs, D] pinned host RAM
    cold_v_ptr: tl.pointer_type(tl.bfloat16),  # [max_blocks, Hkv, bs, D] pinned host RAM
    hot_k_ptr: tl.pointer_type(tl.bfloat16),   # [Hkv, N_BLK, bs, D] GPU staging slot
    hot_v_ptr: tl.pointer_type(tl.bfloat16),   # [Hkv, N_BLK, bs, D] GPU staging slot
    ids_ptr: tl.pointer_type(tl.int64),        # [N_BLK] GPU int64 block IDs
    N_BLK: tl.constexpr,                       # sink + local + lookahead_k (e.g. 38)
    H_KV: tl.constexpr,                        # num_key_value_heads (e.g. 2, 4, 8)
    ELEM_PER_HEAD_BLK: tl.constexpr,           # block_size * head_dim (e.g. 1024, 2048, 4096)
    BLOCK_ELEM: tl.constexpr,                  # next_power_of_2(ELEM_PER_HEAD_BLK)
):
    pid_b = tl.program_id(0)  # 0 .. N_BLK-1
    pid_h = tl.program_id(1)  # 0 .. H_KV-1
    block_id = tl.load(ids_ptr + pid_b)
    offs = tl.arange(0, BLOCK_ELEM)
    mask = offs < ELEM_PER_HEAD_BLK
    src_off = (block_id * H_KV + pid_h) * ELEM_PER_HEAD_BLK + offs
    dst_off = (pid_h * N_BLK + pid_b) * ELEM_PER_HEAD_BLK + offs
    k_val = tl.load(cold_k_ptr + src_off, mask=mask, other=0)
    v_val = tl.load(cold_v_ptr + src_off, mask=mask, other=0)
    tl.store(hot_k_ptr + dst_off, k_val, mask=mask)
    tl.store(hot_v_ptr + dst_off, v_val, mask=mask)


@triton.jit
def uva_gather_kv_int8_kernel(
    cold_k_ptr: tl.pointer_type(tl.int8),      # [max_blocks, Hkv, bs, D] pinned host RAM (1B/elem)
    cold_v_ptr: tl.pointer_type(tl.int8),      # [max_blocks, Hkv, bs, D] pinned host RAM (1B/elem)
    cold_ks_ptr: tl.pointer_type(tl.float16),  # [max_blocks, Hkv] GPU fp16 per-block scales
    cold_vs_ptr: tl.pointer_type(tl.float16),  # [max_blocks, Hkv] GPU fp16 per-block scales
    hot_k_ptr: tl.pointer_type(tl.bfloat16),   # [Hkv, N_BLK, bs, D] GPU staging slot
    hot_v_ptr: tl.pointer_type(tl.bfloat16),   # [Hkv, N_BLK, bs, D] GPU staging slot
    ids_ptr: tl.pointer_type(tl.int64),        # [N_BLK] GPU int64 block IDs
    N_BLK: tl.constexpr,
    H_KV: tl.constexpr,
    ELEM_PER_HEAD_BLK: tl.constexpr,
    BLOCK_ELEM: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    block_id = tl.load(ids_ptr + pid_b)
    scale_idx = block_id * H_KV + pid_h
    sk = tl.load(cold_ks_ptr + scale_idx).to(tl.float32)
    sv = tl.load(cold_vs_ptr + scale_idx).to(tl.float32)

    offs = tl.arange(0, BLOCK_ELEM)
    mask = offs < ELEM_PER_HEAD_BLK
    src_off = scale_idx * ELEM_PER_HEAD_BLK + offs
    dst_off = (pid_h * N_BLK + pid_b) * ELEM_PER_HEAD_BLK + offs

    qk = tl.load(cold_k_ptr + src_off, mask=mask, other=0).to(tl.float32)
    qv = tl.load(cold_v_ptr + src_off, mask=mask, other=0).to(tl.float32)
    tl.store(hot_k_ptr + dst_off, (qk * sk).to(tl.bfloat16), mask=mask)
    tl.store(hot_v_ptr + dst_off, (qv * sv).to(tl.bfloat16), mask=mask)


def quantize_kv_blocks_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-(block, kv_head) symmetric INT8 quantization.
    Args:
        x: [n_blocks, Hkv, bs, D] float16/bfloat16/float32 tensor on GPU
    Returns:
        q:     [n_blocks, Hkv, bs, D] int8 tensor
        scale: [n_blocks, Hkv] float16 tensor
    """
    amax = x.abs().amax(dim=(2, 3))
    scale = (amax.float() / 127.0).clamp(min=1e-6).to(torch.float16)
    inv_scale = (1.0 / scale.float()).unsqueeze(-1).unsqueeze(-1)
    q = (x.float() * inv_scale).round().clamp(-127.0, 127.0).to(torch.int8)
    return q, scale


def dequantize_kv_blocks_int8(
    q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """
    Dequantize [n_blocks, Hkv, bs, D] int8 blocks using [n_blocks, Hkv] fp16 scales.
    """
    return (q.to(out_dtype) * scale.to(out_dtype).unsqueeze(-1).unsqueeze(-1))


def launch_uva_gather(
    cold_k_ptr: int,
    cold_v_ptr: int,
    hot_k_ptr: int,
    hot_v_ptr: int,
    ids_gpu,
    n_blk: int,
    h_kv: int,
    elem_per_head_blk: int,
):
    """Launch BF16 Triton UVA gather kernel on the current CUDA stream."""
    block_elem = triton.next_power_of_2(elem_per_head_blk)
    num_warps = 4 if block_elem <= 1024 else 8
    uva_gather_kv_kernel[(n_blk, h_kv)](
        cold_k_ptr,
        cold_v_ptr,
        hot_k_ptr,
        hot_v_ptr,
        ids_gpu,
        N_BLK=n_blk,
        H_KV=h_kv,
        ELEM_PER_HEAD_BLK=elem_per_head_blk,
        BLOCK_ELEM=block_elem,
        num_warps=num_warps,
    )


def launch_uva_gather_int8(
    cold_k_ptr: int,
    cold_v_ptr: int,
    cold_ks_ptr: int,
    cold_vs_ptr: int,
    hot_k_ptr: int,
    hot_v_ptr: int,
    ids_gpu,
    n_blk: int,
    h_kv: int,
    elem_per_head_blk: int,
):
    """Launch Per-Block INT8 Triton UVA gather + dequant kernel on the current CUDA stream."""
    block_elem = triton.next_power_of_2(elem_per_head_blk)
    num_warps = 4 if block_elem <= 1024 else 8
    uva_gather_kv_int8_kernel[(n_blk, h_kv)](
        cold_k_ptr,
        cold_v_ptr,
        cold_ks_ptr,
        cold_vs_ptr,
        hot_k_ptr,
        hot_v_ptr,
        ids_gpu,
        N_BLK=n_blk,
        H_KV=h_kv,
        ELEM_PER_HEAD_BLK=elem_per_head_blk,
        BLOCK_ELEM=block_elem,
        num_warps=num_warps,
    )
