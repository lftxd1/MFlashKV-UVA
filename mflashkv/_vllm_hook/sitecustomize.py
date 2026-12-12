"""
Auto-loaded via PYTHONPATH when launching `vllm serve` via scripts/serve_qwen4_vllm.py.
Ensures MFlashKV-UVA patches are installed in every vLLM EngineCore / Worker subprocess.
"""
import json
import os

_cfg_raw = os.environ.get("MFLASH_VLLM_CFG")
if _cfg_raw:
    try:
        _cfg = json.loads(_cfg_raw)
        from mflashkv.vllm_qwen4_plugin import patch_vllm_qwen4_mflash

        patch_vllm_qwen4_mflash(
            router_ckpt=_cfg["router_ckpt"],
            max_seq_len=int(_cfg["max_seq_len"]),
            lookahead_k=int(_cfg["lookahead_k"]),
            kv_dtype=_cfg["kv_dtype"],
            engram_fp8=bool(_cfg["engram_fp8"]),
        )
    except Exception as exc:
        print(f"[MFlash-vLLM][sitecustomize] Failed to install plugin: {exc}", flush=True)
        raise
