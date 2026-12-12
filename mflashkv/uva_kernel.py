"""
Zero-CPU-Sync Triton UVA Gather Kernel.

GPU threads directly dereference pinned host memory pointers (Unified Virtual Addressing)
using GPU-resident block IDs and write gathered KV blocks into a VRAM ring buffer in
SDPA-ready [Hkv, N_BLK, bs, D] layout (zero .cpu() sync, zero permute, zero allocation).

Supports arbitrary head_dim (including non-power-of-2 such as 96), num_kv_heads, and block_size.
"""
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
    ELEM_PER_HEAD_BLK: tl.constexpr,           # block_size * head_dim (e.g. 1024, 2048)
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
    """Launch Triton UVA gather kernel on the current CUDA stream."""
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
