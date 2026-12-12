# Qwen4-35B-A3B 单卡长上下文（256K–1M）开箱即用部署指南

本指南提供 **`Qwen4-35B-A3B`**（56B 总参数 / 35B MoE 主干 / 3B 激活）在单张消费级显卡上运行超长上下文的完整方案。

核心突破是 **`vLLM 0.35.0 × MFlashKV-UVA` 融合插件（`mflashkv/vllm_qwen4_plugin.py`）**：保留 vLLM 全部 Marlin INT4 + FLA GDN + Breakable CUDA Graph 极速主干，同时将 vLLM 原生 10 层 QSA Attention 与 20 份 QSA Indexer 显存热池（1M 需占 ~20 GB 显存）替换为我们自研的 **47.4 MB 跨层预测路由器 + 100% Triton UVA CPU 锁页冷库**，同时实现 **24GB 显存可装下 + 150 tok/s 极速生成**。

| 方案 | 最低显卡要求 | 实测稳态显存 | 实测速度 | 适用场景 |
|---|---|---|---|---|
| **方案 A：`vLLM × MFlashKV-UVA`（默认首选，1M 实测）** | 单张 **24GB**（RTX 4090 24G / 3090）+ **64GB RAM** | **`21.16–21.50 GB`**（CPU 内存 `44.9 GiB`，峰值 `49.4 GiB`） | **短文 `107–162 tok/s` / 满载 1M 纯 Decode `88.8 tok/s`** | **单张 24GB 显卡 + 64GB 内存跑满 35B 1M 上下文** |
| **方案 B：vLLM 原生 `HiSparse`（对比对照）** | 单张 **48GB**（24G/32G 均 OOM） | `~41.1 GiB`（20G 主干 + 20G KV/Indexer） | `97–114 tok/s` Decode / `11,183 tok/s` Prefill | 48GB 显卡高并发多请求服务 |
| **方案 C：纯 PyTorch MFlashKV-UVA（无 vLLM）** | 单张 **24GB** | **`20.67 GB`**（1M 索引仅 `0.36 GB`） | `16.5 tok/s`（融合 Triton AWQ4 + FLA） | 零 vLLM 依赖、路由算法研究与调试 |

---

## 一、硬件与系统要求

- **操作系统**：Linux（CUDA 12.8+ / CUDA 13.0，Python 3.12 实测通过）
- **GPU 显存**：
  - **推理**：方案 A（`vLLM × MFlashKV-UVA`）与方案 C 均仅需 **单张 24 GB GPU**（实测在 48GB 卡上用 `--gpu-mem-util 0.51` 强行卡死 24.16 GiB 上限，实际仅占 **`21.18 GB`**）。
  - **训练路由器（可选）**：若需自行复现 Stage 1 `qwen4_router.pth`，峰值显存 `25.85 GB`（32GB/48GB 显卡均可）。
- **CPU 系统内存（重要！）**：**64 GB RAM 即可跑满 1M 上下文**！
  - 默认开启 **Engram 加载期在线 FP8 E4M3 量化**（`40.96 GB → 20.48 GB`）与 **Per-Block INT8 锁页冷库**（1M `21.48 GB → 10.74 GB`）；
  - 1M 实测进程常驻仅 **`44.9 GiB`**（峰值 `49.4 GiB`）；如需回退 BF16，可传入 `--kv-dtype bf16 --no-engram-fp8`（建议 96GB+ RAM）。
  - 确保 `ulimit -l` 为 `unlimited`（允许锁定内存页）。
- **磁盘空间**：至少 **70 GB** 可用空间（权重总计 63.9 GB）。

---

## 二、第一步：下载模型权重 + 我们的 47.4 MB 路由器

### 1. 下载量化主干权重（选哪一个版本？）

推荐下载 ModelScope 上的 **`xbl916/Qwen4-35B-A3B-AWQ-4bit`**（总计 **63.93 GB**，58 个 safetensors 分片）：
- **为什么选这个版本？**
  - 40 层 35B MoE 主干已做 4-bit AWQ（`group_size=128`），进显存仅占 **`~20.0 GB`**（兼容 SM86/SM89 各类显卡，不挑 FP8 硬件）；
  - 128 个 Engram N-gram 表（40.96 GB）保留原精度 BF16 并自动驻留主机内存，精度几乎零损失（PPL 3.109 vs BF16 原版 2.988）；
  - 自带 `runtime_view.py` 与 `tokenizer-compat/`，开箱兼容 `vLLM >= 0.35.0` 和 `transformers >= 5.25`。

```bash
# 1. 安装 ModelScope 下载工具（国内推荐使用清华源）
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple modelscope

# 2. 16 并发高速下载权重（支持断点续传）
modelscope download \
    --model xbl916/Qwen4-35B-A3B-AWQ-4bit \
    --local-dir /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --max-workers 16
```

### 2. 下载对应的 47.4 MB 跨层预测路由器权重

从本仓库 GitHub Releases 下载预训练好的 **`qwen4_router.pth`**（仅 **47.4 MB**），放至 `checkpoints/qwen4_35b_s1/qwen4_router.pth`（也可按第四节 13 分钟自行从零复现训练）。

---

## 三、方案 A：`vLLM 0.35 × MFlashKV-UVA` 生产部署（24GB 显存 + 150 tok/s，推荐）

### 1. 安装环境

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "vllm>=0.35.0" safetensors tiktoken
```

*(注：`vllm 0.35.0` 会自动安装配套的 `torch`、`triton`、`flashinfer` 与 `transformers`，无需手动编译任何 C++ 扩展。)*

### 2. 一键验收速度与 35K 长文档精度

脚本会自动构建零拷贝视图、注入 `mflashkv/vllm_qwen4_plugin.py` 插件并启用 `PIECEWISE` Breakable CUDA Graph（自动按显卡容量设置显存上限：24GB 卡设 `0.92`，48GB 卡默认卡在 `0.51` 即 24GB 预算内）：

```bash
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --backend mflash_uva \
    --mode bench
```

> **96GB+ 系统内存机器开启完整 1M 上下文**：只需加上 `--max-model-len 1048576`（256K 默认占 `5.37 GB` 锁页内存，1M 占 `21.48 GB` 锁页内存，显存依然稳在 **`~21.5 GB`**）。

### 3. 一键启动 OpenAI 兼容 API 服务或长文档对话

```bash
# 启动 OpenAI 兼容 HTTP API 服务（端口 8000）
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --backend mflash_uva \
    --mode serve \
    --port 8000

# 终端交互式长文档问答
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --backend mflash_uva \
    --mode chat \
    --file /path/to/your_long_book.txt
```

启动 `serve` 后可直接用标准 OpenAI SDK 调用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "请总结这份超长文档的核心要点..."}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

> 如需在 48GB 显卡上切换回 vLLM 原生 `HiSparse` 做对比，只需把 `--backend mflash_uva` 改为 `--backend hisparse --host-pool-gib 24.0 --max-model-len 1048576`。

---

## 四、纯 PyTorch 推理与自行复现训练 `qwen4_router.pth`

### 1. （可选）从零复现训练 `qwen4_router.pth`（仅需 13 分钟）

无需修改 35B 主干任何权重，Stage 1 无监督 `grad_kv` 蒸馏 40 步即可收敛至 10/10 层 `top32_hit = 1.000`（峰值显存 `25.85 GB`）：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/train_qwen4_router.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --steps 40 \
    --seq-lens 2048,4096 \
    --out checkpoints/qwen4_35b_s1
```

### 2. （可选）不依赖 vLLM 的纯 PyTorch 推理脚本

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    torch "transformers>=5.25.0" triton safetensors accelerate tiktoken flash-linear-attention

python scripts/run_qwen4_uva.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --max-context 131072 \
    --file /path/to/your_long_document.txt
```

---

## 五、常见踩坑排查（FAQ）

1. **进程启动时被系统 `Killed (137)`（CPU 内存 OOM）**：
   - `Engram` 词表常驻占用 41 GB 主机内存；如果容器 cgroup 内存上限在 64–68 GB，不要把 `--max-model-len` 设到 `1048576`（1M 锁页冷库需额外 21.48 GB），保持默认 `--max-model-len 262144`（仅需 5.37 GB）或 `524288`（10.7 GB）即可稳跑；96 GB+ 内存机器可放心开满 `1048576`。
2. **加载 tokenizer 报 `No module named 'xgrammar'`**：
   - 本仓库脚本均默认加载权重目录下的 `tokenizer-compat/`，彻底绕开 `xgrammar` 依赖；若需使用原生 tokenizer，执行 `pip install xgrammar` 即可。
3. **为什么 `vLLM × MFlashKV-UVA` 必须用 `PIECEWISE` CUDA Graph？**
   - 我们的 Triton UVA 预取与稀疏注意力体使用 `@eager_break_during_capture` 在 CUDA Graph 中精确断开，其余 160 个 Marlin INT4 线性层、40 层 MoE 与 30 层 GDN 全部在 CUDA Graph 内零开销回放；`serve_qwen4_vllm.py` 已自动配置 `{"cudagraph_mode": "PIECEWISE"}` 与 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，开箱即用。
