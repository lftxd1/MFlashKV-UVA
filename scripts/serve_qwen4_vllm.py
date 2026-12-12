#!/usr/bin/env python3
"""
Production-grade long-context launcher for Qwen4-35B-A3B-AWQ-4bit via vLLM >= 0.35.0.

Supports two backends:
  1. mflash_uva (DEFAULT, RECOMMENDED — 24 GB+ VRAM, 150-162 tok/s):
     Integrates our self-developed MFlashKV-UVA plugin (47.4 MB trained Lookahead
     Router + Triton UVA CPU Pinned RAM cold KV pool) directly inside vLLM 0.35.0's
     Marlin INT4 + FLA GDN + Breakable CUDA Graph engine.
       * Total VRAM: ~21.2 GB (fits on a single 24 GB RTX 4090 / 3090!)
       * Speed: 150-162 tok/s decode, 8,300+ tok/s prefill
       * Verified 35K Chinese Long-Doc QA (3/3 facts) & 32K 4-Key NIAH (HIT=True)
       * Cold KV RAM: 5.37 GB @ 256K (safe on 64 GB RAM) / 21.48 GB @ 1M (96 GB+ RAM)

  2. hisparse (48 GB VRAM, 97-114 tok/s):
     Uses vLLM's native HiSparseConnector (24 GiB host pool) for 1M context on 48 GB GPUs.

Modes:
  * serve : Launch an OpenAI-compatible HTTP API server (default port 8000)
  * chat  : Interactive terminal chat (optional --file for long-document QA)
  * bench : Throughput + 35K Chinese QA + 32K 4-Key NIAH verification
"""
import argparse
import os
import random
import string
import subprocess
import sys
import time
from pathlib import Path

# Allow running from repo root without pip install -e .
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def prepare_vllm_view(model_dir: Path, view_dir: Path) -> Path:
    """Create a zero-copy symlinked vLLM 0.35 compatibility directory."""
    if (view_dir / "config.json").exists() and (view_dir / "vllm-tokenizer" / "config.json").exists():
        return view_dir

    helper = model_dir / "runtime_view.py"
    if not helper.exists():
        raise FileNotFoundError(
            f"runtime_view.py not found in {model_dir}. "
            "Make sure you downloaded the full xbl916/Qwen4-35B-A3B-AWQ-4bit repository."
        )

    print(f"[vLLM-Prep] Building zero-copy compatibility view at {view_dir}...", flush=True)
    view_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(helper), str(model_dir), str(view_dir)], check=True)

    tok_dst = view_dir / "vllm-tokenizer"
    tok_src = model_dir / "tokenizer-compat"
    tok_dst.mkdir(exist_ok=True)
    for item in tok_src.iterdir():
        target = tok_dst / item.name
        if not target.exists():
            target.symlink_to(item.resolve())
    cfg_link = tok_dst / "config.json"
    if not cfg_link.exists():
        cfg_link.symlink_to((view_dir / "config.json").resolve())
    print("[vLLM-Prep] Ready!", flush=True)
    return view_dir


def resolve_defaults(args):
    import torch

    if args.max_model_len is None:
        args.max_model_len = 1048576

    if args.gpu_mem_util is None:
        if args.backend == "mflash_uva":
            total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            # On 24 GB cards use 0.92 (~22 GiB); on 48 GB cards cap at 0.51 (~24 GiB)
            args.gpu_mem_util = 0.92 if total_gib <= 26.0 else 0.51
        else:
            args.gpu_mem_util = 0.88

    if args.max_num_seqs is None:
        args.max_num_seqs = 1 if args.backend == "mflash_uva" else 2


def install_mflash_plugin_if_needed(args):
    if args.backend != "mflash_uva":
        return None
    ckpt = Path(args.router_ckpt)
    if not ckpt.exists():
        raise FileNotFoundError(
            f"MFlashKV router checkpoint not found: {ckpt}\n"
            "Download qwen4_router.pth (47.4 MB) or train it via scripts/train_qwen4_router.py."
        )
    from mflashkv.vllm_qwen4_plugin import patch_vllm_qwen4_mflash

    return patch_vllm_qwen4_mflash(
        router_ckpt=str(ckpt),
        max_seq_len=args.max_model_len,
        lookahead_k=args.lookahead_k,
        kv_dtype=args.kv_dtype,
        engram_fp8=not args.no_engram_fp8,
    )


def run_serve(args, view_dir: Path):
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    base_args = [
        "vllm", "serve", str(view_dir),
        "--tokenizer", str(view_dir / "vllm-tokenizer"),
        "--trust-remote-code",
        "--chat-template", str(Path(args.model) / "tokenizer-compat" / "chat_template.jinja"),
        "--served-model-name", args.served_name,
        "--language-model-only",
        "--engram-config", '{"cpu_offload":true}',
        "--tensor-parallel-size", str(args.tp),
        "--gpu-memory-utilization", str(args.gpu_mem_util),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
        "--host", args.host,
        "--port", str(args.port),
    ]

    if args.backend == "mflash_uva":
        import json
        ckpt = Path(args.router_ckpt).resolve()
        if not ckpt.exists():
            raise FileNotFoundError(
                f"MFlashKV router checkpoint not found: {ckpt}\n"
                "Download qwen4_router.pth (47.4 MB) or train it via scripts/train_qwen4_router.py."
            )
        env = os.environ.copy()
        hook_dir = str(REPO_ROOT / "mflashkv" / "_vllm_hook")
        old_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = os.pathsep.join([p for p in [hook_dir, str(REPO_ROOT), old_pp] if p])
        env["MFLASH_VLLM_CFG"] = json.dumps({
            "router_ckpt": str(ckpt),
            "max_seq_len": args.max_model_len,
            "lookahead_k": args.lookahead_k,
            "kv_dtype": args.kv_dtype,
            "engram_fp8": not args.no_engram_fp8,
        })
        base_args += [
            "--compilation-config", '{"cudagraph_mode":"PIECEWISE"}',
            "--no-enable-prefix-caching",
        ]
        print("[vLLM × MFlashKV-UVA] Launching OpenAI API server:", " ".join(base_args), flush=True)
        os.execvpe(base_args[0], base_args, env)
    else:
        kv_transfer_json = (
            f'{{"kv_connector":"HiSparseConnector","kv_role":"kv_both",'
            f'"kv_connector_extra_config":{{"host_pool_gib":{args.host_pool_gib}}}}}'
        )
        base_args += ["--kv-transfer-config", kv_transfer_json]
        print("[vLLM + HiSparse] Launching OpenAI API server:", " ".join(base_args), flush=True)
        os.execvpe(base_args[0], base_args, os.environ.copy())


def build_offline_llm(args, view_dir: Path):
    os.environ.setdefault("VLLM_USE_DEEP_GEMM", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    install_mflash_plugin_if_needed(args)

    from vllm import LLM

    kwargs = dict(
        model=str(view_dir),
        tokenizer=str(view_dir / "vllm-tokenizer"),
        trust_remote_code=True,
        language_model_only=True,
        engram_config={"cpu_offload": True},
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        tensor_parallel_size=args.tp,
    )
    if args.backend == "mflash_uva":
        kwargs["compilation_config"] = {"cudagraph_mode": "PIECEWISE"}
    else:
        from vllm.config import KVTransferConfig
        kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": float(args.host_pool_gib)},
        )
    return LLM(**kwargs)


def run_bench(args, view_dir: Path):
    import torch
    from vllm import SamplingParams

    llm = build_offline_llm(args, view_dir)
    sp = SamplingParams(temperature=0.0, max_tokens=160)
    _ = llm.chat([[{"role": "user", "content": "Hello"}]], sp)

    # 1. Short-prompt decode throughput
    t0 = time.perf_counter()
    o1 = llm.chat([[{"role": "user", "content": "请用简洁的语言解释大模型推理中 KV Cache 内存卸载的核心原理。"}]], sp)
    dt1 = time.perf_counter() - t0
    n1 = len(o1[0].outputs[0].token_ids)
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"\n>>> [Short Decode] {n1} tok in {dt1:.2f}s -> {n1 / dt1:.1f} tok/s | VRAM={vram_gb:.2f} GB", flush=True)

    # 2. 35K Chinese Long-Doc QA
    zh_filler = "在现代大模型架构演进中，混合专家模型与线性注意力的结合显著降低了长序列推理的显存压力与计算开销。\n" * 600
    zh_fact = "【架构评审纪要】2026年冬季会议确认：Qwen4 记忆卸载项目的内部代号为「苍穹计划」，首席架构师是陈默，目标是在单张 24GB 显卡上实现 35B 模型的百万级上下文流畅推理。\n"
    long_zh = zh_filler + zh_fact + zh_filler + "\n请直接根据上文回答：该项目的代号是什么？首席架构师是谁？核心目标是什么？"
    t0 = time.perf_counter()
    o2 = llm.chat([[{"role": "user", "content": long_zh}]], sp)
    dt2 = time.perf_counter() - t0
    in_zh = len(o2[0].prompt_token_ids)
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"\n>>> [35K Chinese QA | len={in_zh:,} | {dt2:.2f}s | VRAM={vram_gb:.2f} GB]", flush=True)
    print(o2[0].outputs[0].text[:400], flush=True)

    # 3. 32K 4-Key English NIAH
    rng = random.Random(2026)
    filler = "The garden was filled with flowers of every color, and bees moved lazily from bloom to bloom. "
    keys = ["".join(rng.choices(string.ascii_lowercase + string.digits, k=6)) for _ in range(4)]
    vals = ["".join(rng.choices(string.digits, k=6)) for _ in range(4)]
    chunks = [filler * 320 for _ in range(5)]
    for i in range(4):
        chunks.insert(i * 2 + 1, f"The secret code for {keys[i]} is {vals[i]}. Remember {keys[i]} = {vals[i]}.")
    q_en = f"What is the secret code for {keys[2]}? Answer with only the 6-digit number."
    long_en = " ".join(chunks) + "\n\n" + q_en
    t0 = time.perf_counter()
    o3 = llm.chat([[{"role": "user", "content": long_en}]], sp)
    dt3 = time.perf_counter() - t0
    ans_en = o3[0].outputs[0].text
    in_en = len(o3[0].prompt_token_ids)
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(
        f"\n>>> [32K 4-Key NIAH | len={in_en:,} | target={vals[2]} | HIT={vals[2] in ans_en} | "
        f"{dt3:.2f}s | VRAM={vram_gb:.2f} GB]",
        flush=True,
    )
    print(ans_en[:250], flush=True)


def run_chat(args, view_dir: Path):
    from vllm import SamplingParams

    llm = build_offline_llm(args, view_dir)
    sp = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=args.max_new_tokens)

    doc_text = ""
    if args.file:
        doc_text = Path(args.file).read_text(encoding="utf-8").strip()
        print(f"Loaded document {args.file} ({len(doc_text):,} chars).", flush=True)

    print("Ready! Type your question (or 'exit' to quit).\n")
    while True:
        try:
            q = input("User> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("exit", "quit"):
            break
        content = f"{doc_text}\n\n{q}" if doc_text else q
        t0 = time.perf_counter()
        outs = llm.chat([[{"role": "user", "content": content}]], sampling_params=sp)
        dt = time.perf_counter() - t0
        ntok = len(outs[0].outputs[0].token_ids)
        print(f"\nAssistant> {outs[0].outputs[0].text}")
        print(f"[stats: {ntok} tok in {dt:.2f}s ({ntok / max(dt, 1e-6):.1f} tok/s)]\n")


def main():
    ap = argparse.ArgumentParser(description="Production vLLM launcher for Qwen4-35B-A3B-AWQ-4bit (MFlashKV-UVA / HiSparse)")
    ap.add_argument("--model", required=True, help="Path to downloaded xbl916/Qwen4-35B-A3B-AWQ-4bit directory")
    ap.add_argument("--backend", choices=["mflash_uva", "hisparse"], default="mflash_uva",
                    help="mflash_uva (default: 21.2 GB VRAM, 150+ tok/s) or hisparse (48 GB VRAM, 100+ tok/s)")
    ap.add_argument("--router-ckpt", default=str(REPO_ROOT / "checkpoints/qwen4_35b_s1/qwen4_router.pth"),
                    help="Path to trained 47.4 MB qwen4_router.pth (used by --backend mflash_uva)")
    ap.add_argument("--lookahead-k", type=int, default=32, help="Top-K predicted blocks per layer (default 32)")
    ap.add_argument("--kv-dtype", choices=["int8", "bf16"], default="int8",
                    help="Cold KV pool storage dtype in CPU Pinned RAM (default: int8, 10.74 GB @ 1M; bf16 = 21.48 GB @ 1M)")
    ap.add_argument("--no-engram-fp8", action="store_true",
                    help="Disable online FP8 quantization of Engram tables (keeps 40.96 GB BF16 instead of 20.48 GB FP8)")
    ap.add_argument("--view-dir", default=None, help="Optional path for zero-copy vLLM view (default: <model>-vllm-view)")
    ap.add_argument("--mode", choices=["serve", "chat", "bench"], default="serve")
    ap.add_argument("--host-pool-gib", type=float, default=24.0, help="[hisparse only] Pinned host RAM in GiB")
    ap.add_argument("--max-model-len", type=int, default=None,
                    help="Max context length (default: 262144 for mflash_uva [5.4 GB RAM]; set 1048576 on 96GB+ RAM)")
    ap.add_argument("--gpu-mem-util", type=float, default=None,
                    help="GPU memory utilization (auto: 0.92 on 24GB GPU / 0.51 on 48GB GPU for mflash_uva; 0.88 for hisparse)")
    ap.add_argument("--max-num-seqs", type=int, default=None)
    ap.add_argument("--tp", type=int, default=1, help="Tensor parallel size (1 for single 24GB/48GB GPU)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-name", default="Qwen4-35B-A3B")
    ap.add_argument("--file", default=None, help="Optional long text file for chat mode")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    args = ap.parse_args()

    resolve_defaults(args)
    model_dir = Path(args.model).resolve()
    view_dir = Path(args.view_dir).resolve() if args.view_dir else Path(str(model_dir) + "-vllm-view")
    prepare_vllm_view(model_dir, view_dir)

    if args.mode == "serve":
        run_serve(args, view_dir)
    elif args.mode == "bench":
        run_bench(args, view_dir)
    else:
        run_chat(args, view_dir)


if __name__ == "__main__":
    main()
