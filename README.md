# MFlashKV-UVA

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![Triton](https://img.shields.io/badge/Triton-3.0%2B-blue.svg)](https://triton-lang.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.35%2B-orange.svg)](https://github.com/vllm-project/vllm)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`MFlashKV-UVA` 是一套**模型无关的通用超长上下文推理与内存卸载框架**，基于跨层预测块稀疏注意力与 Triton UVA 异步内存直取，将全量 KV Cache 卸载至 CPU 锁页内存，适用于各类标准 Transformer 及混合线性注意力大模型。方法本身不修改原始模型权重，仅通过无监督蒸馏训练一个约 45 至 47 MB 的外挂预测路由器即可即插即用。

当前仓库已完成以下两类开箱即用的模型与引擎适配：
- **vLLM 融合生产引擎**：可将 `MFlashKV-UVA` 无侵入接入 vLLM 的 Breakable CUDA Graph 极速主干，**目前已完成 `Qwen4-35B-A3B` 混合 MoE 架构的首个生产级适配**，结合按块 INT8 锁页冷库与 Engram 在线 FP8 量化，在单张 24GB 显存 GPU 与 64GB 主机内存内实测跑通完整 1M 上下文；同一套接入模式可平滑扩展至其他 vLLM 支持的大模型架构。
- **通用密集模型适配包**：开箱支持 `Qwen2`、`Llama-3`、`Mistral` 等标准 safetensors 架构，仅需约 2 分钟完成路由蒸馏，即可解锁 128K 至 1M 超长上下文推理。

---

## 一、实测结果

### 1. vLLM 融合适配实测：以当前已适配的 Qwen4-35B-A3B 为例

在单张 RTX 4090 上加载 `xbl916/Qwen4-35B-A3B-AWQ-4bit` 与 47.4 MB 外挂预测路由器 `qwen4_router.pth`，原始 35B 主干权重完全冻结，默认开启按块 INT8 锁页冷库与 Engram 在线 FP8 量化，通过 `--gpu-mem-util 0.51` 施加 24GB 显存硬上限，完整 1M 上下文配置下的实测结果如下：

| 推理方案 | 上下文配置 | 显存需求 | 稳态显存占用 | 主机内存常驻与峰值 | Decode 速度 | 长文档与多键检索实测 |
|---|---|---|---|---|---|---|
| vLLM 原生 HiSparse | 1M | 48GB GPU，24GB 与 32GB 均 OOM | 41.1 GiB | 约 69 GiB | 97–114 tok/s | 35K 中文问答三要素命中 |
| **vLLM 与 MFlashKV-UVA 融合版** | **1M 完整实测** | **单张 24GB GPU** | **21.16–21.50 GB** | **44.9 GiB，峰值 49.4 GiB** | **短文 107–162 tok/s，满载 1M 纯 Decode 88.8 tok/s** | **128K 中文问答三要素命中，32K 四键 NIAH 全部命中** |

融合版分项实测明细：

| 测试任务 | 实际序列长度 | 稳态显存与峰值 | 主机内存常驻与峰值 | 速度与耗时 | 精度结果 |
|---|---|---|---|---|---|
| 1M 冷库与引擎初始化 | 1,048,576 槽位 | 21.16 GB | 44.85 GiB，峰值 49.43 GiB | 初始化 3.17s | GPU 可用状态容量 1,860 万 tokens |
| 短文生成吞吐 | 短上下文 | 21.16 GB | 44.88 GiB | 107.4–162 tok/s | 输出连贯正常 |
| 35K 中文长文档多要素问答 | 34,902 tokens | 21.17 GB | 44.90 GiB | 总耗时 5.73s | 三项要素一字不差命中 |
| 32K 四键英文 NIAH | 32,174 tokens | 21.17 GB | 44.90 GiB | 总耗时 3.87s，Prefill 8,425 tok/s | 目标密钥精准命中 |
| 128K 中文长文档多要素问答 | 127,702 tokens | 21.20 GB，峰值 23.50 GB | 44.92 GiB，峰值 49.43 GiB | 总耗时 31.11s，Prefill 4,125 tok/s | 三项要素一字不差命中 |
| 满载 1M 纯 Decode 压测 | 1,048,576 tokens | 21.50 GB | 44.92 GiB，峰值 49.43 GiB | **88.8 tok/s，11.26 ms 每 token** | 扣除 Prefill 差分实测，INT8 UVA 全程生效 |

- **双端内存压缩，64GB 主机跑满 1M**：按块对称 INT8 锁页冷库将 1M 全量 KV 从 `21.48 GB` 压半至 `10.74 GB`，同步将 PCIe 跨总线流量减半；加载期在线 FP8 E4M3 量化将 Engram N-gram 词表从 `40.96 GB` 压半至 `20.48 GB`。整套 1M 推理进程常驻内存仅 `44.9 GiB`，峰值 `49.4 GiB`，64GB 主机即可稳定承载。
- **24GB 显存稳跑 128K 与 1M**：全部 10 层 Attention 的 1M 块级索引仅增加 `0.33 GB` 显存，相比全显存 KV 节省 `98.3%`。路由器仅在英文语料上通过 40 步无监督蒸馏训练约 13 分钟即达到 10 层 Top-32 命中率 `1.000`，在 35K 与 128K 中文长文档任务中实现零样本精准检索。

#### 适配案例配置与量化明细

为便于完整复现，下表列出该 `Qwen4-35B-A3B` 适配案例中**每一部分权重与缓存的量化方式、存储位置及精确运行配置**：

| 模型与缓存组件 | 原始精度与体积 | 本方案量化与处理方式 | 存储位置与实际占用 | 计算与传输路径 |
|---|---|---|---|---|
| 35B MoE 与 GDN 主干权重 | BF16 约 70 GB | 离线 AWQ INT4，分组大小 128，原权重冻结零改动 | GPU 显存约 19.95 GiB | vLLM 原生 Marlin INT4 线性层与 MoE 核函数 |
| 20.5B Engram N-gram 词表 | BF16 40.96 GB | 加载期在线 FP8 E4M3 量化，固定缩放系数 1/32 | CPU 锁页内存 20.48 GB | 复用 vLLM 原生 Triton UVA 按行直读并反量化回 BF16 |
| 10 层 Attention 1M 全量 KV | BF16 21.48 GB | 写入冷库时在线按块对称 INT8 量化，每块每头配 FP16 缩放 | CPU 锁页内存 10.74 GB，GPU 缩放表 5.2 MB | `uva_gather_kv_int8_kernel` 跨 PCIe 直读并寄存器内反量化 |
| 10 层跨层预测路由器与 1M 索引 | 无 | BF16，仅 40 步英文无监督蒸馏产出 | GPU 显存，路由器 47.4 MB，1M 索引 0.33 GB | 第 L-2 层末触发 GPU Top-32 预测并异步预取 |
| 30 层 GDN 与 PLE 状态缓存 | BF16 | 保持原精度，由 vLLM 原生管理 | GPU 显存，受 24GB 上限约束 | FLA Triton 线性注意力核函数 |

- **测试软硬件环境**：单张 RTX 4090 GPU，通过 `--gpu-mem-util 0.51` 施加 `24.16 GiB` 显存硬上限；软件栈为 `vLLM 0.35.0`、`PyTorch 2.14.0`、`Triton 3.8.0` 与 `CUDA 13.0`。
- **稀疏窗口与运行时配置**：KV 分块大小 `block_size=16`，每层取 `2` 个 Sink 块、`4` 个 Local 块与 `32` 个跨层预测块，共 `38` 块即 `608` tokens；CUDA Graph 采用 `PIECEWISE` 模式与 `VLLM_ENABLE_V1_MULTIPROCESSING=0`，仅在 10 层稀疏注意力与预测钩子处精确断开；分块 Prefill 批次 `max_num_batched_tokens=8192`，因果掩码按行分块并硬封顶于 `256 MB` 以内。

### 2. 通用密集架构实测：以 Qwen2.5-0.5B-Instruct 为例

在单张 RTX 4080 SUPER 上以 `Qwen2.5-0.5B-Instruct` 为基准，每层仅取 2 个 Sink 块、4 个 Local 块与 32 个预测块，共计 38 块。在 1M 上下文下仅需读取 `0.06%` 的历史 KV：

| 上下文长度 | 推理方案 | 稳态总显存 | KV 与索引显存增量 | CPU 冷库占用 | Decode 速度 | 相对原版收益 |
|---|---|---|---|---|---|---|
| **32K** | 原版 HF 分块实现 | 1,400 MB | 411 MB | 0 GB | 37.3 tok/s | 基准 |
| **32K** | **MFlashKV-UVA** | **1,095 MB** | **75 MB** | 0.37 GB | 33.8 tok/s | KV 显存节省 81.8% |
| **128K** | 原版 HF 整段 Prefill | OOM | — | — | — | 显存溢出 |
| **128K** | 原版 HF 4K 分块 | 2,608 MB | 1,620 MB | 0 GB | 53.1 tok/s | 基准 |
| **128K** | **MFlashKV-UVA** | **1,316 MB** | **296 MB** | 1.48 GB | 30.7 tok/s | KV 显存节省 81.7% |
| **1M** | 原版 HF 全显存稠密 | 14,418 MB | 13,422 MB | 0 GB | 15.2 tok/s | 基准 |
| **1M** | **MFlashKV-UVA** | **3,370 MB** | **2,341 MB** | 11.81 GB | **31.9 tok/s** | **速度提升 2.1 倍，KV 显存节省 82.6%** |

路由器仅在 2K 至 6K 英文语料上训练，外推至 4K、8K、16K 与 32K 的单键 NIAH、四键 Multi-NIAH 及 OOD 压力测试均稳定命中，34K 中文长文档零样本问答 3 项关键要素全部准确提取。

---

## 二、核心原理

长上下文推理面临显存容量墙与 PCIe 搬运延迟双重约束。`MFlashKV-UVA` 通过四项机制实现低显存与高吞吐的协同：

```mermaid
flowchart LR
    subgraph Compute["主计算流 Compute Stream"]
        L2["Layer L-2 输出隐藏态"] --> L1["Layer L-1 计算窗口：注意力、FFN 与 MoE"]
        L1 --> WAIT["wait_event"]
        WAIT --> LA["Layer L 稀疏注意力：仅 38 个 KV 块"]
    end

    subgraph Prefetch["异步预取流 Prefetch Stream"]
        L2 -- "Pre-RoPE 路由 Top-32" --> UVA["Triton UVA 零同步直取核函数"]
        RAM[("CPU 锁页内存冷库\n256K 至 1M 全量 KV")] -. "PCIe UVA 直读 38 块" .-> UVA
        UVA -- "写入 GPU 环形热缓冲并记录 done_event" --> WAIT
    end
```

1. **跨层提前预测与 Pre-RoPE 块级索引**：
   - 全量 KV Cache 按 `block_size=16` 驻留于 CPU 锁页内存，GPU 仅保存基于未施加 RoPE 之前的 Key 与 Value 构建的块级语义索引，消除高频位置相位旋转带来的长度外推退化。
   - 在 Decode 阶段，利用第 $L-2$ 层输出隐藏态提前预测第 $L$ 层所需的 Top-32 远端块，拼接 2 个 Sink 块与 4 个 Local 块后在独立流上异步预取，将 PCIe 通信完全隐藏进 $L-2$ 后半段与 $L-1$ 层的计算窗口。
2. **零 CPU 同步的 INT8 Triton UVA 直取内核**：
   - 全量冷库以按块对称 INT8 格式存储于 CPU 锁页内存，同时将内存占用与 PCIe 跨总线带宽减半。自定义 Triton UVA 核函数由 GPU 线程直接按 SDPA 原生布局从 Pinned RAM 读取目标块并在寄存器内反量化回 BF16，彻底消除主机侧同步停顿与中间张量拷贝。
3. **无监督一阶泰勒梯度归因蒸馏**：
   - 仅依据标准语言模型交叉熵损失反向传播，计算每块 KV 的因果重要性 $I_b = \sum_{t \in b}(|g_{K,t}\odot K_t| + |g_{V,t}\odot V_t|)$ 作为监督信号。无需人工标注且不修改主干权重，外挂约 45 至 47 MB 轻量路由器即可即插即用。
4. **vLLM Breakable CUDA Graph 无侵入融合**：
   - 该融合模式通用于各类 vLLM 模型，在 `PIECEWISE` 模式下仅于稀疏注意力处精确断开，确保主干线性层、FFN 与 MoE 全程运行于 CUDA Graph 内。当前已通过 [`mflashkv/vllm_qwen4_plugin.py`](mflashkv/vllm_qwen4_plugin.py) 完成 `Qwen4-35B-A3B` 的参考适配，其他 vLLM 模型可按相同接口快速接入。

---

## 三、快速部署与使用

### 方案一：vLLM 融合生产版部署，当前已适配 Qwen4-35B-A3B

只需下载一个 4-bit 量化主干权重与一个 47.4 MB 的预测路由器权重，即可在单张 24GB 及以上显存的 GPU 上开箱运行。更详尽的部署细节见 [`docs/QWEN4_35B_GUIDE.md`](docs/QWEN4_35B_GUIDE.md)。

#### 1. 硬件要求
- **GPU**：单张 24GB 及以上显存的 NVIDIA GPU，支持 CUDA 12.8 及以上版本。
- **主机内存**：默认开启 Engram 在线 FP8 量化与 INT8 锁页冷库，1M 上下文进程常驻内存仅 `44.9 GiB`，峰值 `49.4 GiB`，**64GB 主机内存即可直接跑满 1M 上下文**。如需关闭量化回退至 BF16，可传入 `--kv-dtype bf16 --no-engram-fp8`，此时建议使用 96GB 及以上内存。
- **磁盘空间**：至少预留 70 GB 用于存放量化权重。

#### 2. 环境安装与权重获取

```bash
# 安装 vLLM 0.35 及以上版本与下载工具
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    "vllm>=0.35.0" safetensors tiktoken modelscope

# 从 ModelScope 下载推荐量化权重 xbl916/Qwen4-35B-A3B-AWQ-4bit，总计 63.9 GB
modelscope download \
    --model xbl916/Qwen4-35B-A3B-AWQ-4bit \
    --local-dir /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --max-workers 16
```

随后从本仓库 Releases 下载预训练好的 **`qwen4_router.pth`**，体积仅 47.4 MB，放置于 `checkpoints/qwen4_35b_s1/qwen4_router.pth`。

#### 3. 一键验收、API 服务与长文档交互

```bash
# 1. 运行吞吐基准、35K 中文长文档问答与 32K 四键 NIAH 验收
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --mode bench

# 2. 启动 OpenAI 兼容 HTTP API 服务，默认即开启完整 1M 上下文
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --mode serve \
    --port 8000

# 3. 终端加载本地超长文本进行交互式问答
python scripts/serve_qwen4_vllm.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --router-ckpt checkpoints/qwen4_35b_s1/qwen4_router.pth \
    --mode chat \
    --file /path/to/your_long_book.txt
```

API 服务启动后可通过标准 OpenAI SDK 直接调用：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "请总结这份超长文档的核心结论。"}],
    max_tokens=512,
)
print(resp.choices[0].message.content)
```

如需自行复现 `qwen4_router.pth`，可在 32GB 或 48GB GPU 上执行以下命令，约 13 分钟即可完成 40 步蒸馏，峰值显存 `25.85 GB`：

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/train_qwen4_router.py \
    --model /data/models/Qwen4-35B-A3B-AWQ-4bit \
    --steps 40 \
    --out checkpoints/qwen4_35b_s1
```

---

### 方案二：通用密集架构适配

针对 `Qwen2`、`Llama-3`、`Mistral` 等标准 safetensors 架构模型，替换 `--model` 路径即可自动识别权重结构并完成适配：

```bash
# 1. 安装基础依赖
pip install -r requirements.txt

# 2. 冻结主干执行第一阶段蒸馏，约 2 分钟产出 45 MB 路由器权重
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python scripts/train_router.py \
    --model /path/to/Qwen2.5-0.5B-Instruct \
    --stage 1 \
    --steps 400 \
    --seq-lens 2048,4096,6144 \
    --out checkpoints/qwen0.5b_s1

# 3. 基准测试 32K、128K 与 1M 上下文的显存与 Decode 速度
python scripts/bench_context.py \
    --model /path/to/Qwen2.5-0.5B-Instruct \
    --router-ckpt checkpoints/qwen0.5b_s1/router.pth \
    --lengths 32768 131072 1048576

# 4. 评测 4K 至 32K NIAH 或启动交互式长文档问答
python scripts/eval_niah.py \
    --model /path/to/Qwen2.5-0.5B-Instruct \
    --mode uva_offload \
    --router-ckpt checkpoints/qwen0.5b_s1/router.pth \
    --lengths 4096 8192 16384 32768

python scripts/chat.py \
    --model /path/to/Qwen2.5-0.5B-Instruct \
    --router-ckpt checkpoints/qwen0.5b_s1/router.pth \
    --file /path/to/your_long_document.txt
```

---

## 四、其他说明

### 项目目录结构

```text
mflashkv/
├── mflashkv/                  # 核心 Python 包
│   ├── router.py              # Pre-RoPE 块级索引、多头跨层预测路由器与 grad_kv 蒸馏损失
│   ├── uva_kernel.py          # 零 CPU 同步 Triton UVA 直取核函数
│   ├── vllm_qwen4_plugin.py   # vLLM 0.35 与 MFlashKV-UVA 融合插件
│   ├── model.py               # 通用 Qwen2、Llama-3 与 Mistral 模型适配器
│   ├── engine.py              # 通用 UVA 异步卸载推理引擎
│   └── qwen4_awq.py           # 零依赖 Qwen4 AWQ-4bit 加载器与显存优化反传算子
├── scripts/
│   ├── serve_qwen4_vllm.py    # Qwen4-35B-A3B vLLM 融合版一键部署、基准与交互入口
│   ├── train_qwen4_router.py  # Qwen4-35B-A3B 路由器蒸馏训练脚本
│   ├── train_router.py        # 通用密集架构路由器训练脚本
│   ├── bench_context.py       # 32K 至 1M 上下文显存与吞吐基准脚本
│   ├── eval_niah.py           # 单键、多键与 OOD NIAH 评测脚本
│   └── chat.py                # 通用模型长文档交互脚本
├── docs/
│   └── QWEN4_35B_GUIDE.md     # Qwen4-35B-A3B 专项部署文档
├── requirements.txt
└── LICENSE
```

### 常见问题

1. **如何调整 1M 上下文的主机内存占用**
   默认已同时开启 `--kv-dtype int8` 与 Engram 在线 FP8 量化，1M 上下文进程峰值内存约 `49.4 GiB`，适配 64GB 内存环境；若内存更为紧张，可进一步调低 `--max-model-len 262144`，冷库将降至 `2.69 GB`。
2. **在 48GB GPU 上切换至 vLLM 原生 HiSparse 进行对照测试**
   向 `scripts/serve_qwen4_vllm.py` 传入 `--backend hisparse --host-pool-gib 24.0 --max-model-len 1048576` 即可切换。
3. **缺少 `xgrammar` 导致 tokenizer 初始化失败**
   `serve_qwen4_vllm.py` 默认挂载权重目录中的 `tokenizer-compat` 以绕过该依赖；如需直接加载原生 tokenizer，安装 `xgrammar` 即可。

### 开源协议

本项目基于 [MIT License](LICENSE) 开源。
