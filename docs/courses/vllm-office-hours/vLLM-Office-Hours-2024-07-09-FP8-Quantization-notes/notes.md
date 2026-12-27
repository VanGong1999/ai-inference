# vLLM Office Hours：FP8 Quantization Deep Dive（2024-07-09）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Office Hours 讲到的全部要点（FP8 动机与格式、vLLM 实现、checkpoint、质量/性能结果、上手命令、v0.5.1 更新，以及现场/预先问答）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，文件名见正文；请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| 官方标题 | **vLLM Office Hours - FP8 Quantization Deep Dive - July 9, 2024** |
| 视频 | https://www.youtube.com/watch?v=GLqsETc8aTc |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index **56**） |
| 时长 | **约 56:09**（本地探测约 **3368.8 s**） |
| 上传日期 | 2024-07-11（YouTube `upload_date`） |
| 主办 | Neural Magic × vLLM 社区；嘉宾来自 Anyscale |
| 讲者 | **Michael Goin**（Neural Magic Eng. Lead，vLLM Committer）；**Cody Hao Yu**（Anyscale Staff Engineer，vLLM Committer）；**Philipp Moritz**（Anyscale CTO，vLLM Committer） |
| 官方 Office Hours 归档 | https://vllm.ai/office-hours （#5 · Jul 9, 2024） |
| 同期技术博文（同作者团队，可作数字交叉核对） | [vLLM brings FP8 inference to the open source community](https://developers.redhat.com/articles/2024/07/15/vllm-brings-fp8-inference-open-source-community)（2024-07-15） |
| 描述中的投影片链接 | `https://docs.google.com/presentation/d/1rPRibjxqqJR-qV-CVq0q0Z-KStHw5aaK`（访问时显示 **已被删除**；本笔记以视频画面为准） |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（`en-orig` / `en`）。ASR 常把 **vLLM** 听成 “VM / BLM”、**FP8** 听成 “fb8 / FBA / APA”、**Anyscale** 听成 “any skill”、**Neural Magic** 听成 “neurom Magic”、**chunked prefill** 听成 “trun / Trum prail” 等。术语、公式、表格数字、模型名 **以课堂画面与可核验文档为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集。含开场 What’s New、Anyscale 嘉宾的 FP8 深潜、v0.5.1 细节、预先提问与现场 Q&A、收尾资源。不含播放列表中其余 Office Hours 正文。

**画面说明**：截图均为源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）。右上角常有讲者摄像头小窗，不影响读幻灯片。

---

## 目录

1. [开场与本场议程](#1-开场与本场议程)
2. [vLLM 与 Neural Magic 简介](#2-vllm-与-neural-magic-简介)
3. [Anyscale / Ray 与嘉宾切入](#3-anyscale--ray-与嘉宾切入)
4. [为什么要关心 FP8](#4-为什么要关心-fp8)
5. [FP8 数据格式：E4M3 与 E5M2](#5-fp8-数据格式e4m3-与-e5m2)
6. [vLLM v0.5.1 中的 FP8：动态/静态缩放与 checkpoint](#6-vllm-v051-中的-fp8动态静态缩放与-checkpoint)
7. [质量与性能结果](#7-质量与性能结果)
8. [如何上手：服务端、离线与现成 FP8 模型](#8-如何上手服务端离线与现成-fp8-模型)
9. [FP8 后续路线图（当时 ongoing）](#9-fp8-后续路线图当时-ongoing)
10. [vLLM v0.5.1 What’s New 细节](#10-vllm-v051-whats-new-细节)
11. [欢迎贡献的 Issue / RFC](#11-欢迎贡献的-issue--rfc)
12. [问答（预先提问 + 现场）](#12-问答预先提问--现场)
13. [收尾与社区](#13-收尾与社区)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)

---

## 1. 开场与本场议程

![标题页：嘉宾与主题](slides/01_title.webp)

Michael Goin 主持。本场是 **首次带嘉宾专题** 的 Office Hours 之一：Anyscale 的 **Cody Yu** 与 **Philipp Moritz** 深潜 **FP8 quantization**。

![过去两周 What’s New](slides/02_whats_new_overview.webp)

**vLLM v0.5.1**（上周发布）要点（开场速览，细节见第 10 节）：

- **新模型支持**：**Gemma 2**、**Jamba**、**DeepSeek-V2**
- **Initial Pipeline Parallelism（流水线并行）**——口播强调：**“not performant yet”**，但对即将到来的超大模型（口播玩笑式提到 **400B** 量级）很重要
- **大量 FP8 更新**（本场主题）

后续 Office Hours 预告（幻灯片）：

- **今天**：FP8 Deep Dive（Cody / Philipp，Anyscale）
- **July 25**：LLM Optimizations for Fast and Efficient vLLM Inference（Eldar Kurtić，Neural Magic）
- **August 8**：Multimodal Models in vLLM（Roger Wang，Roblox）

---

## 2. vLLM 与 Neural Magic 简介

![About vLLM](slides/03_vllm_intro.webp)

### 2.1 vLLM 是什么

幻灯片定义：**vLLM is a fast and easy-to-use library for LLM inference and serving.**

- **离线批推理**：Python `LLM` engine，追求 batched token throughput
- **在线服务**：高性能、易用的 **OpenAI-compatible server**
- 不断扩展：**vision-language models**、**embedding models**
- 社区规模（画面当时数字）：约 **22k GitHub stars**（口播还提到大量 downloads / contributors；以屏幕为准）

**模型覆盖**：

- **40+** 模型架构（例：Llama、Mixtral、Gemma、Llava、Phi-3-Vision 等）
- 新架构常在发布后 **数日内** 接入（例：DeepSeek-V2、Gemma 2）

**硬件**（幻灯片列举）：

- NVIDIA：T4 → H100
- AMD：MI210x → MI300x
- AWS Inferentia / Trainium
- Google TPU
- CPU：Intel、AMD、PowerPC（初期支持）

**推理优化覆盖**：

- 量化：**GPTQ、AWQ、AQLM、FP8、KV Cache**
- **Prefix Caching**
- **Multi-LoRA**
- 并行：**Tensor Parallelism** 与 **Pipeline Parallelism**

口播补充：后端灵活，是因为建立在 **Python + PyTorch** 友好 API 上。

### 2.2 Neural Magic

![About Neural Magic](slides/06_neural_magic.webp)

使命：把开源 LLM 与 **vLLM** 带到企业。产品方向包括：

- **Enterprise 支持的推理发行版**（稳定版本、热修）
- Model-to-silicon、生产 telemetry / dashboard
- Kubernetes / CI·CD 集成
- 工作负载 profiling 与硬件 sizing
- 通过 **sparsity + quantization** 加速（库：口播提到 **SparseML**、**LLM Compressor**）

架构图核心是 **nm-vllm Enterprise Inference Server**，底层仍是 vLLM，对接 Hugging Face、K8s/OpenShift、AWS/GCP/Azure 等。

---

## 3. Anyscale / Ray 与嘉宾切入

![About Anyscale（Philipp）](slides/07_anyscale_intro.webp)

![Anyscale 托管平台分层](slides/08_anyscale_platform.webp)

Philipp Moritz：

- Anyscale 使命：让企业做 AI **不必被基础设施复杂度拖住**
- 是 **Ray** 背后的公司；也在大力给 vLLM 做贡献（口播举例：**multi-LoRA**、**speculative decoding**、**chunked prefill**、**FP8** 等）
- 产品：Ray 之上的 **managed compute platform**
  - **Workspaces**：开发环境（Ray cluster、IDE、持久化文件等）
  - **Jobs**：批任务（训练、batch inference）
  - **Services**：在线服务（任意模型 / LLM）
- 邀请：**Ray Summit 2024**（十月，旧金山）设有 **vLLM track**

![Ray Summit 提及](slides/09_ray_summit.webp)

随后进入 FP8 正题。

---

## 4. 为什么要关心 FP8

![Why FP8？左侧收益 + 右侧 H100 表](slides/10_why_fp8.webp)

Philipp 的观点：**不要只把 FP8 当成“又一种量化花活”**，而更像是 **FP16 之后自然的下一档数据类型**——训练与推理都会用到。

### 4.1 Memory

- **权重与 activation 相对 FP16 只占一半内存**
- 同等 GPU 显存可放 **更大模型 / 更长 context**
- 许多 LLM 算子（尤其 **decode**）是 **memory-bound** → 少搬一半数据 → **更快**

### 4.2 Compute

- 新一代 GPU **原生 FP8 Tensor Core**（例：**H100、L4**；口播还提到 AMD **MI300** 等支持 FP8）
- **FP8 算力吞吐约为 FP16 的 2×**

幻灯片右侧 **NVIDIA H100 SXM** 表（画面数字；带上标 ² 的为 **sparse** 规格，口播提醒要 **÷2** 才与 dense 对照）：

| 项 | 数值（画面） |
| --- | --- |
| FP64 | 34 teraFLOPS |
| FP64 Tensor Core | 67 teraFLOPS |
| FP32 | 67 teraFLOPS |
| TF32 Tensor Core | 989 teraFLOPS² |
| BF16 / FP16 Tensor Core | **1,979** teraFLOPS² |
| **FP8 Tensor Core** | **3,958** teraFLOPS² |
| INT8 Tensor Core | 3,958 TOPS² |
| GPU memory | 80GB |
| GPU memory bandwidth | 3.35TB/s |

要点：**FP8 Tensor Core（3,958）正好是 FP16/BF16（1,979）的两倍**（在同为 sparse 标注口径下）。

### 4.3 Accuracy

- 配上合适的 **scaling factors**，FP8 可接近 FP16 精度
- 对 Transformer，FP8 往往比 **INT8** 等其他 8-bit 方案更合适（幻灯片有 “typically better accuracy” 链接）
- 展望：更多模型会 **原生以 FP8 训练** → 推理侧可接近 **零精度损失**

---

## 5. FP8 数据格式：E4M3 与 E5M2

![Float8 Data Types：E4M3 / E5M2 与 bit 布局](slides/11_fp8_datatypes.webp)

Cody Yu 接手讲实现细节。常用两种 **8-bit float**：

### 5.1 E4M3

- 布局：**1 sign + 4 exponent + 3 mantissa**
- 值域约 **-448.0 ~ +448.0**
- 指数位少、尾数相对多 → **精度更好**
- 常用于 **forward**：**activation / weights**
- 从 FP16 转到 E4M3 通常要 **先 scale 再 cast**，否则容易溢出/精度崩

幻灯片公式（\(X\)=FP16，\(Y\)=FP8）：

```text
scale = (fmax / amax(X)).clamp(min=1e-12)
Y = (X * s).clamp(fmax, fmin).to(fp8)
```

直觉：用张量 **绝对最大值 amax** 把数值“抬”进 FP8 可表示范围，再截断到 `fmax/fmin`，最后 cast。相当于把一部分动态范围从 mantissa 挪到可表示的指数侧，减少直接砍尾数带来的误差。

### 5.2 E5M2

- 布局：**1 sign + 5 exponent + 2 mantissa**
- 值域约 **-57344.0 ~ +57344.0**（更大动态范围）
- 指数位数与 **FP16** 相同 → 很多时候 **可不做 scale**，近似“砍掉尾数”
- 常用于 **backward / gradients**（训练侧梯度幅度往往更大）

右侧对比图（同一数值在不同格式下的近似，画面示例）：

| 格式 | 近似值（画面示例） |
| --- | --- |
| FP16 | ≈ 0.395264 |
| BF16 | ≈ 0.394531 |
| FP8 E4M3 | = 0.40625 |
| FP8 E5M2 | = 0.375 |

**推理侧 vLLM 主路径**：权重/激活多用 **E4M3**；KV cache 可支持 **E4M3 与 E5M2**（见下一节）。

---

## 6. vLLM v0.5.1 中的 FP8：动态/静态缩放与 checkpoint

![FP8 in vLLM：scheme + support matrix + checkpoint 表](slides/12_fp8_vllm_schemes_checkpoint.webp)

### 6.1 Activation 量化：Dynamic vs Static scaling

| 方案 | 做法 | 优点 | 代价 |
| --- | --- | --- | --- |
| **Dynamic scaling** | 运行时对当前 tensor 算 scale（on the fly） | **更准**；**不需要 calibration 数据** | **开销大**（要扫整个 tensor 算 amax 再缩放），常把 FP8 的算力收益吃掉 |
| **Static scaling** | 离线用 calibration set 为各 linear/层算好 scale，写入 checkpoint，推理时 **常数复用** | **运行时开销小**，性能更好 | 相对动态略损精度，但实测影响通常很小 |

Philipp 补充 Dynamic 的工程价值：

1. **没有现成 FP8 checkpoint** 时：可从 FP16/BF16 **加载时转权重**，再配合 dynamic activation → **开箱即用**，覆盖面广
2. 自研量化时：dynamic 结果可当作 “scale 做得足够好时” 的 **精度上界 / 对照基线**，用来评估你的静态 FP8 checkpoint 够不够好

团队更推荐生产路径走 **static scaling**。

### 6.2 支持矩阵（NVIDIA GPU，当时）

幻灯片 **FP8 Supported Matrix**：

- **Layers**
  - Linear layers
  - **MoE layers（除 gating）**
  - **Attention layers：ongoing**
- **KV-cache**：**E4M3 与 E5M2**
- **Models（已接通）**：**Llama、Qwen、Mixtral、Qwen2**（欢迎社区继续加；Cody 说接入相对直接，只是当时还没铺全）

口播补充 KV cache：

- FP8 KV 可把 cache **体积约减半**
- 在 **没有原生 FP8 计算** 的老卡（例 **A100**）上，FP8 KV 主要仍是 **存储收益**（省显存、提高并发），**不算力加速**

### 6.3 FP8 Checkpoint 结构（以 Mixtral 为例）

完整示例（画面链接）：  
https://huggingface.co/neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8

| Parameter | Type |
| --- | --- |
| `model.layers.0.self_attn.{q,k,v,out}_proj.weight` | **FP8_E4M3** |
| `..._proj.input_scale` | **FP32** |
| `..._proj.weight_scale`（画面字段名以表为准） | **FP32** |
| `model.layers.0.self_attn.{k_scale, v_scale}` | **FP32** |
| `model.layers.0.moe.gate.weight` | **BF16** |
| `model.layers.0.moe.experts.{0..7}.w{1..3}.weight` | **FP8_E4M3** |
| `...w{1..3}.input_scale` / `weight_scale` | **FP32** |

**为什么 MoE gate 仍是 BF16？**

- 当时 NVIDIA/AMD 等 FP8 matmul kernel 常要求相关维度 **能被 16 整除**
- Mixtral 一类 MoE 常见 **8 experts** → 若强行 FP8 gate，可能需要 **pad 到 16 experts**，反而浪费
- 故 gate 暂留 **BF16**，专家权重走 FP8；口播期望该限制后续可去掉，再拿一轮 MoE 加速

Neural Magic 已在 Hugging Face 上传大量现成 FP8 checkpoint（见第 8 节列表）。

---

## 7. 质量与性能结果

![四张对比图：精度 / batching / dense ITL / MoE ITL](slides/13_quality_performance_charts.webp)

幻灯片标题：**FP8 E4M3 Quality and Performance Results**。

### 7.1 精度（Llama 3 70B，Open LLM Evaluation）

与 Hugging Face leaderboard 同类公开评测。口播 / 画面要点：

- 使用 **static scaling**
- 校准数据约 **公开数据集 2K samples**（博文细化：UltraChat 等，**2048** 条）
- 结论：**精度下降通常 < 1%**

画面示例（Llama 3 70B，FP16 → FP8，约数）：

| Task | FP16 | FP8 |
| --- | --- | --- |
| arc-c (25-shot) | 72.7 | 72.6 |
| hellaswag (10-shot) | 85.5 | 85.4 |
| mmlu (5-shot) | 80.2 | 80.1 |
| truthfulqa (0-shot) | 约 62.9 / 画面条形以屏幕为准 | 接近 |
| winogrande (5-shot) | 83.3 | 83.0 |
| gsm8k (5-shot) | **92.5** | **91.1** |

### 7.2 Offline batching 延迟（Llama 3 70B，2×H100）

条件：`input_len=1024`，`output_len=128`，扫 batch size 1→16。

- 标语：**Over 1.5× performance improvement for batching**
- 大 batch 时差距更明显（画面：batch=16 时 FP16 端到端约 **14.6 s**，FP8 约 **4.7 s**——**以屏幕为准**）

### 7.3 Online serving ITL（Inter-Token Latency）

条件多为：`4×H100`，`input_len=550`，`output_len=150`，扫 QPS。

| 场景 | 标语（画面） | 备注 |
| --- | --- | --- |
| Llama 3 70B dense | **1.5×–1.8× ITL 改善** | 例 QPS=8：FP16 **66.1 ms** vs FP8 **38.8 ms**（以屏幕为准） |
| Mixtral 8×7B MoE | **1×–1.65× ITL 改善** | 例 QPS=8：FP16 **23.4 ms** vs FP8 **16.1 ms**；**需要 Triton ≥ 2.3.1** |

口播注意：

- 当时正式 release 可能仍依赖 **Triton 2.3.0** → MoE FP8 要最佳结果需 **手动升级到 2.3.1**，或等下一版 bump 依赖
- 低 QPS / 小 batch 的 MoE kernel 仍在继续打磨

同期博文还给出更大口径数字（可交叉阅读，**本场幻灯片数字优先**）：dense 最高约 **2× ITL**、MoE 约 **1.6×**、某些内存吃紧场景吞吐可到约 **3×**（因 FP8 省显存 → 更大有效 batch）。

---

## 8. 如何上手：服务端、离线与现成 FP8 模型

![Getting Start with FP8 in vLLM](slides/14_getting_started_fp8.webp)

### 8.1 OpenAI 兼容服务（Llama-3-70B-Instruct，4×H100 示例）

```bash
python -m vllm.entrypoints.openai.api_server \
  --model neuralmagic/Meta-Llama-3-70B-Instruct-FP8-v1 \
  --served-model-name meta-llama/Meta-Llama-3-70B-Instruct \
  --tensor-parallel-size 4 \
  --gpu-memory-utilization 0.92
```

装好 vLLM 后启动；默认可在本机 **8000** 端口用 OpenAI SDK / 兼容协议调用（口播说明）。

### 8.2 离线 / 批推理

```python
from vllm import LLM
model = LLM(
    model="neuralmagic/Meta-Llama-3-70B-Instruct-FP8",
    tensor_parallel_size=4,
)
result = model.generate("Hello, my name is")
```

### 8.3 现成 FP8 模型列表（画面 Hugging Face 集合）

Neural Magic 提供 “Accurate FP8 quantized models … ready for use with vLLM”，画面可见包括：

- `neuralmagic/Meta-Llama-3-8B-Instruct-FP8`
- `neuralmagic/Meta-Llama-3-70B-Instruct-FP8`
- `neuralmagic/Mixtral-8x7B-Instruct-v0.1-FP8`
- `neuralmagic/Qwen2-72B-Instruct-FP8`
- `neuralmagic/Qwen2-7B-Instruct-FP8`
- `neuralmagic/Qwen2-1.5B-Instruct-FP8`
- `neuralmagic/Qwen2-0.5B-Instruct-FP8`

列表会更新；右边 **FP8 Docs / FP8 models** 为超链接资源。

### 8.4 自己量化

口播强烈推荐：若没有现成 checkpoint，用 **AutoFP8**（后来生态更多走 **llm-compressor**）做 **static activation** 校准。博文中的典型流程（与本场一致，便于操作）：

1. 取约 **2048** 条校准样本并 tokenize
2. `BaseQuantizeConfig(quant_method="fp8", activation_scheme="static")`
3. `quantize` → `save_quantized`
4. 用 `LLM(model="<你的-FP8目录>")` 直接加载

另：vLLM 也可对 FP16/BF16 模型设 `quantization="fp8"` 做 **运行时动态量化**，但 **性能提升通常不如静态 FP8 checkpoint**（要现场算 scale）。

---

## 9. FP8 后续路线图（当时 ongoing）

幻灯片 **Future (Ongoing) Roadmap**（Getting Started 页底部）：

1. **FP8 W8A16**（权重 FP8、激活保持更高精度）面向 **≥ Ampere**，借助 **FP8 Marlin**  
   - 目标：在 **没有原生 FP8 Tensor Core** 的卡（如 A10 / 部分 Ampere）上，仍靠减半权重带宽吃到 **memory-bound**（尤其小 batch）收益
2. **FP8 attention**（Ada & Hopper），借助 **FlashInfer**  
   - 长 context 下 attention 更吃紧，把 FP8 算力从 linear 扩到 attention

Cody / Michael 还提到：继续改进 MoE FP8 kernel、降低量化开销（CUDA 小优化）、扩展模型覆盖等。

---

## 10. vLLM v0.5.1 What’s New 细节

![What's New in vLLM v0.5.1](slides/15_whats_new_0_5_1.webp)

Michael 快速过 release notes（可随时在问答回翻）：

### Model Support

- **Pipeline Parallelism**（PR #4412、#5408、#6115、#6120）  
  - API：`--pipeline-parallel-size`  
  - **早期阶段**：优先 **省显存 / 把模型按深度切开跨卡（乃至未来跨机）**；**尚未为延迟优化**；吞吐侧有潜在收益（各 pipeline stage 可重叠），但当时口碑是 “能跑起来、性能还没打磨好”
- **Gemma 2**（#5908、#6051）：**27B** 正确性需要 **FlashInfer**（logits **soft capping**）
- **Jamba**（#4115）：vLLM **第一个 state-space model**（非纯指数注意力路线）
- **DeepSeek-V2**（#4650）
- **VLM**：Phi-3-Vision、dynamic image size、input processing registry（#4986、#5276、#5214）

### Hardware Support

- **TPU** 增强（多个 PR）
- **OpenVINO** backend（#5379，初期）

### Production Service

- **Sharded tensorized models**（#4990）：预切分后从盘 / S3 加载，启动可显著加快（口播提到最高约 **2×** 量级，**以屏幕/实绩为准**）
- OpenAI response **token stats 持续流式**（#5742）

### Performance

- 分布式通信：**shared memory**（#5399）
- **block manager** 延迟改进（#5584）
- **compressed-tensors** + Marlin / W4A16（#5435、#5385）——对接 **LLM Compressor** 生态
- **更快的 FP8 quantize kernel**（#5396，Cody）
- **Ampere 上 FP8A16 via Marlin**（#5975，Michael；刚合入）
- **FlashInfer**：prefill / decode，以及 decode 侧 CUDA Graph（#4628；功能仍在补齐）
- Speculative decoding：MLPSpeculator、Typical Acceptance Sampler、Draft Model Runner 等

### Development Productivity

- 提交后基准：**https://perf.vllm.ai/**
- CI 增加 **A100**（#5658）
- 向 **nightly wheel** 迈进（#5610）

---

## 11. 欢迎贡献的 Issue / RFC

![vLLM Issue Requests For Help](slides/17_rfcs_contribute.webp)

幻灯片列出可推进社区的议题（编号以画面为准）：

- 用文档 guide **添加新的 Vision Language Models**
- **RFC: Multi-modality Support Refactoring** #4194
- **Optimize draft-model speculative decoding** #4630
- **RFC: Initial Support for CPUs** #3654
- **RFC: OpenAI Triton-only backend** #5083
- **BERT models for embeddings** #5179（口播：当时 embedding 主要偏部分 decoder 模型；想扩到 BERT / sentence-transformers 等）
- **Compute and log the serving FLOPs** #3490（便于看 **MFU** / 硬件利用率）
- **Mirostat / Dynamic Temperature / Quadratic Sampling** #5209

口播：spec decoding 的调度开销、CPU 后端优化、更多 embedding 模型等，都是适合贡献的切入点。

---

## 12. 问答（预先提问 + 现场）

![Q&A 阶段画面](slides/18_qa_screen.webp)

下面按主题整理；ASR 噪声已按上下文校正。

### 12.1 会不会支持 FP4 / 极低比特？

- **会考虑 FP4**，但当时 **几乎没有硬件原生支持** → 若做也多是 **weight-only**，不是焦点
- 即将到来的 **NVIDIA Blackwell / AMD MI350X** 等预期带 **FP6 / FP4**；团队在与厂商对接，争取 day-one
- **1-bit / ~1.58-bit（log₂3）** 一类：vLLM 已有部分 **2-bit（AQLM）**；更偏 **weight-only**，对 **compute-heavy** 吞吐帮助有限
- 当前更聚焦有硬件加速的 **W8A8：FP8 / INT8**
- **HQQ** 等有 issue，欢迎贡献，但不是最高优先级

行业标准可关注 **OCP MX 格式**（MXFP*，可从 8-bit 下到更低比特的硬件互操作方向）。

### 12.2 如何释放 GPU 显存以便再建一个 `LLM`？

- 创建 `LLM` 会加载权重，并默认预分配最多约 **90%** GPU 显存给 **KV cache**（可用 **`gpu_memory_utilization`** 调）
- 再建第二个引擎前：应对旧对象 **`del`**，并清理 PyTorch 缓存 / GC
- 有 RFC 想做 **scoped / context-manager 风格** 的 `LLM`（`with` 退出即释放）；测试套件里已有大量清理范例

### 12.3 为何 4×A100 40GB 吞吐好于 2×A100 80GB（同总显存，Llama 3 70B）？

- 总显存接近，但 **算力卡数 / 可能的带宽配置不同**
- 大 batch、偏 **compute-bound** 时，**更多 GPU → 更多 FLOPs** 更关键
- 40GB vs 80GB SKU 的 memory 子系统也可能不同，但对“吞吐优势”解释通常次于算力

### 12.4 Token throughput 与 request throughput 为何像反向？如何调？

Michael：

- 依赖 **输入/输出长度分布**、负载随时间变化
- Continuous batching 下，batch 变大 → **每请求的 ITL 变差**（单请求解码变慢），但 **同时服务更多请求** → request 吞吐可升
- 调优方向：量化、加大 **TP**（更多算力/带宽）、调低类似 **`max_num_seqs` / max batched requests** 一类上限，避免 batch 过大拖垮 ITL

Cody 补充调度：

- 默认常是 **prefill-first**：解码中来了新请求会先插 prefill → **打断 ITL**
- 打开 **chunked prefill** 后，策略更偏 **decode-first**，解码更不易被打断
- 但 chunked prefill 若 trunk 很大，会把 decode token 与其他请求的 prefill chunk **拼在一起算** → decode 更容易变 **compute-bound** → **吞吐↑ 但 ITL↑（变差）**
- 根因与上面一致：在吞吐与单请求延迟之间做权衡

### 12.5 `max_num_batched_tokens`（或 prefill chunk）设为 8000，更长 prompt 怎么办？

- 若 **未** 开 chunked prefill：超长可能直接 **非法 / 无法一次处理**
- **开启 chunked prefill**（例 chunk=2K）：可用多个 chunk 吃完更长 prompt
- 无论 8K 还是 2K，都不能超过 **模型 context length**

### 12.6 芯片厂商是否在全面拥抱 FP8？

- NVIDIA 近一两年高端卡、AMD 新卡已支持
- Qualcomm / Microsoft / Meta 等加速器路线也在往 FP 低比特走
- 看 **OCP MX** 标准了解业界对齐方向；vLLM 与厂商保持沟通以做 day-one

### 12.7 bitsandbytes / QLoRA？

- 已开始支持对 **未量化模型做 bitsandbytes 量化**；**加载已量化 bnb checkpoint** 仍有进行中的 PR
- **LoRA / multi-LoRA** 可叠在多种量化底座（GPTQ、FP8 等）上；底座量化与 adapter 是相对独立的关切
- 论文式 **QLoRA（bnb + LoRA）** 大体可用；**量化后的 LoRA adapter 本身** 需求弱（adapter 已很小），支持优先级低
- bitsandbytes 路径 **远不如 GPTQ / FP8 那么吃性能**

### 12.8 Multi-LoRA 在更老架构（Tesla / 更早 Ampere）？

- 当时 Punica 类 kernel：**Ampere 可以，更老不行**
- 有工作用 **Triton** 替换，以 JIT 覆盖到 **V100 / T4** 等（希望后续 release）

### 12.9 OpenAI tool / function calling？

- 社区（口播点名 Kyle）接近完成；难点是 **streaming** 时对 **不完整 JSON** 做解析与 diff、保证 key 顺序
- 先覆盖部分模型（如 Mistral / Hermes）；其他模型需 chat template + **custom parser**，欢迎贡献

### 12.10 Prefill/Decode 分离（disaggregation）与 Ray / PyTorch 分布式卡住？

- 现场来自 EPFL 的同学在做 P/D 分离，遇到 Ray worker hung、`SIGTERM` 后难拿 backtrace；以及多 process group 时 **broadcast / init 卡住**
- Philipp：用 **`py-spy`**；Ray 可用 **`ray stack`** 汇总各 worker 栈
- 分布式卡住问题建议 **线下邮件**（口播给出 Anyscale 联系方式）对接正在做 disaggregated prefill 的同事

![问答继续](slides/19_qa_continued.webp)

### 12.11 文档：参数如何影响吞吐 vs 延迟？功能兼容矩阵？

观众强烈建议文档化：`prefix caching`、`chunked prefill`、`spec decoding`、block size、chunk size、FP8 KV 等 **如何组合、如何影响吞吐/延迟**。

团队回应：

- 内部也有类似 **“vLLM tuner”** 方向：自动找配置；但 workload / 硬件 / 模型差异极大，难有万能默认值
- 当前痛点是 **功能互相打架**，例（口播）：
  - prefix caching 与某些 attention backend（如当时 FlashInfer）不完全兼容
  - prefix caching / chunked prefill 与 **FP8 KV cache** 等组合存在限制
- 优先把 **“哪些选项能一起开”**、以及 **按硬件架构的能力矩阵** 写清楚，避免 cryptic runtime error
- Michael：已在做 **quantization × hardware feature matrix**；最快推动方式是 **开 Issue / 直接 PR 文档**

![讨论功能矩阵](slides/20_qa_later.webp)

---

## 13. 收尾与社区

![社区与后续活动](slides/21_resources_closing.webp)

- 欢迎到 GitHub 找 **good first issue** / 上述 RFC，做 demo 与生态集成
- **Ray Summit**（十月，Anyscale）有 **vLLM 专题 track**，talk 名单稍后公布
- 欢迎反馈 Office Hours 形式（是否要更多问答时间、指定专题等）
- Neural Magic 当周有 **Enterprise 部署 vLLM** webinar（Rob Shaw）
- Neural Magic **在招人**（vLLM / 模型优化 / 大规模推理）
- 录屏约 **48 小时内** 上 YouTube；幻灯片在各渠道再发一次

![结束画面](slides/22_end.webp)

---

## 14. 工程经验

1. **生产优先用静态 FP8 checkpoint（weights + activations 都有 per-tensor scale）**，而不是只靠 `quantization="fp8"` 动态路径；动态适合试跑与精度上界对照。
2. **E4M3 做推理权重/激活；记得 scale**。E5M2 更偏训练梯度；KV cache 两种格式 vLLM 都可存。
3. **H100 / L4 / MI300 等有原生 FP8 时**，同时吃到 **半内存 + ~2× Tensor Core 吞吐**；老卡仍可用 FP8 **权重/ KV 省显存**，但别期待同等算力加速。
4. **MoE**：专家矩阵可 FP8，**gate 可能仍是 BF16**（对齐/padding 限制）；Mixtral FP8 ITL 收益依赖 **Triton ≥ 2.3.1**。
5. **精度**：公开校准约 **2K** 样本 + static scale，常见模型 **>99% recovery / <1% 掉点**；仍建议用你自己的评测集复核（尤其 GSM8K 等敏感项）。
6. **服务参数是权衡旋钮**：更大 continuous batch → token 吞吐/并发↑，单请求 ITL↓（变差）。用 TP、量化、`max_num_seqs`、chunked prefill 在 **SLA 延迟** 与 **吞吐** 间找点。
7. **Chunked prefill**：利于稳定 decode、处理超长 prompt；trunk 过大又会把 decode 拖进 compute-bound。
8. **功能兼容尚未正交**：prefix caching、FlashInfer、FP8 KV、chunked prefill 等组合要查清；遇到怪错优先怀疑 **不支持的组合**，并推动文档矩阵。
9. **多 `LLM` 实例**：默认会吞掉大部分 GPU 显存做 KV；换模型前 `del` + 释放 CUDA 缓存。
10. **同显存不同卡数**：吞吐场景往往 **更多卡的算力** 赢过 “双倍单卡容量”。
11. **Pipeline Parallelism（v0.5.1）**：先当 **装下大模型** 的手段，别一上来当延迟银弹。
12. **想贡献**：VLM 接入指南、CPU、embedding（BERT）、spec decoding 性能、FLOPs/MFU 日志、采样算法、文档兼容矩阵，都是明确入口。

---

## 15. 数字核对与口播勘误

| 项目 | 口播/ASR | 画面或可核验来源 | 笔记采用 |
| --- | --- | --- | --- |
| 项目名 | “VM / BLM” | vLLM | **vLLM** |
| 主题 | “fb8 / FBA / APA” | FP8 | **FP8** |
| 公司 | “any skill / neurom Magic” | Anyscale / Neural Magic | 校正 |
| Chunked prefill | “trun / Trum prail” | chunked prefill | **chunked prefill** |
| H100 FP16 vs FP8 TC | “twice” | 1,979 vs **3,958** teraFLOPS² | 采用表；并注明 ²=sparse |
| E4M3 范围 | “±448” | **-448.0 ~ +448.0** | 画面 |
| E5M2 范围 | “±57k” | **-57344 ~ +57344** | 画面 |
| 精度掉点 | “less than 1%” | 图注 + 博文 Open LLM recovery | 一致 |
| Dense ITL | “1.5–1.8×” | 图注 | 画面 |
| MoE ITL | “1–1.65×” | 图注；需 Triton **2.3.1** | 画面 |
| 默认显存占用 | “up to 90%” | `gpu_memory_utilization` 默认常见 0.9 | 口播 |
| 官方投影片 URL | 视频描述给出 | Google 返回 **file deleted** | **以视频截图为准**；描述链接失效 |
| GitHub stars | 口播“很多” | 画面约 **22k** | 画面 |
| truthfulqa 条形数值 | ASR 未读全 | 图中条形；博文表为 62.9 / 62.73 | **以屏幕条形/博文表交叉**；本场口播未逐项朗读 |

---

## 附录：本场时间线（便于回看视频）

| 时间（约） | 内容 |
| --- | --- |
| 0:00–5:00 | What’s New 速览；vLLM / Neural Magic 介绍 |
| 5:00–7:00 | Anyscale / Ray / Summit |
| 7:00–9:00 | Why FP8（Philipp） |
| 9:00–16:30 | FP8 格式、dynamic/static、checkpoint、支持矩阵（Cody） |
| 16:30–20:30 | 质量/性能图；上手命令与路线图 |
| 20:30–28:00 | v0.5.1 细节；贡献议题 |
| 28:00–53:00 | Q&A |
| 53:00–56:09 | 社区、Summit、招聘、结束 |

---

*笔记整理自 2024-07-09 场次录像与英文自动字幕；截图为未裁切的 1920×1080 源帧。*
