# vLLM Office Hours｜Model Quantization for Efficient vLLM Inference（2024-07-25）完整学习笔记

> **视频**：[vLLM Office Hours - Model Quantization for Efficient vLLM Inference - July 25, 2024](https://www.youtube.com/watch?v=w1xzA3HRbhQ)  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index 55）  
> **时长**：约 **50 分 37 秒**（`ffprobe` 实测 **3037.08 s**）  
> **主讲**：Michael Goin（Neural Magic Eng. Lead / vLLM Committer）、**Eldar Kurtić**（Neural Magic Sr. ML Research Engineer；嘉宾专题）  
> **官方投影片**：[Google Slides](https://docs.google.com/presentation/d/1BhJmAP6ma2IuboExWB3USE12bjf4f5UW)（导出需登录；本笔记截图取自原视频 **1920×1080** 全幅帧）  
> **字幕来源**：YouTube **自动字幕**（`en` / `en-orig`，ASR）。专名、数字、代码以**屏幕为准**；口播纠偏见文末「数字核对与口播勘误」。  
> **本笔记目标**：读完可跳过原视频——覆盖知识要点、选型推导、代码 demo、benchmark 解读与全部 Q&A。

---

## 目录

1. [片头与议程](#1-片头与议程)
2. [vLLM 速览](#2-vllm-速览)
3. [Neural Magic 与 nm-vllm](#3-neural-magic-与-nm-vllm)
4. [vLLM v0.5.2 / v0.5.3 更新](#4-vllm-v052--v053-更新)
5. [嘉宾专题：为何量化](#5-嘉宾专题为何量化)
6. [Step 1：先回答两个关键问题](#6-step-1先回答两个关键问题)
7. [Step 2：选择合适的量化方案](#7-step-2选择合适的量化方案)
8. [Step 3：用 llm-compressor 落地](#8-step-3用-llm-compressor-落地)
9. [代码三步走：量化 → 评测 → 部署](#9-代码三步走量化--评测--部署)
10. [现成量化模型与 Llama 3.1 加餐](#10-现成量化模型与-llama-31-加餐)
11. [性能对比：ITL vs 请求速率](#11-性能对比itl-vs-请求速率)
12. [Q&A 全记录](#12-qa-全记录)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)
15. [资源与链接](#15-资源与链接)

---

## 1. 片头与议程

![标题页：vLLM Open Office Hours 2024-07-25，嘉宾主题 Model Quantization](slides/01_title.webp)

本场是 Neural Magic 主办的双周 **vLLM Open Office Hours**。结构是：

1. **vLLM 简介**（给新听众）
2. **v0.5.2 / v0.5.3 发布摘要**（模型 / 硬件 / 性能 / CLI / CPU offload）
3. **嘉宾专题**：Eldar Kurtić 讲 **Model Quantization for Efficient vLLM Inference**，并介绍新库 **`llm-compressor`**
4. **量化模型性能曲线**（Michael）
5. **现场与预先收集的 Q&A**

口播强调：这不是「把市面上所有量化算法逐一精讲」的 tutorial；若社区有兴趣，可再安排专题深潜。

---

## 2. vLLM 速览

![About vLLM：模型、硬件、优化覆盖](slides/02_about_vllm.webp)

**一句话**：vLLM 是开源（**Apache 2.0**）的 **LLM 推理与 serving** 库，目标是 **fast and easy-to-use**。

### 接口

- **Offline batched inference**：Python API
- **Online serving**：OpenAI-compatible server；口播提到新的 **`vllm serve` CLI**（见发布摘要）

### 为何社区活跃（口播）

- 大量 GitHub stars / contributors（幻灯片写 **23k GitHub stars**，以屏幕为准）
- **模型覆盖广**：新架构常在发布后数日合入（例：Llama 3.1、Databricks / Snowflake / DeepSeek 等系列）
- **硬件广**：NVIDIA、AMD、AWS Inferentia/Trainium、Google TPU、常见 CPU 等（幻灯片列出 T4→H100、MI210x→MI300x 等）
- **推理优化多**：量化（GPTQ / AWQ / AQLM / FP8 / KV Cache 等，口播称「快到十来种」）、Prefix Caching、Multi-LoRA、Tensor / Pipeline Parallelism

幻灯片右侧三条：

- **Wide range of models**：40+ architectures（Llama、Mixtral、Gemma、LLaVA、Phi-3-Vision…）
- **Wide range of hardware architectures**
- **Coverage of inference optimizations**

---

## 3. Neural Magic 与 nm-vllm

![About Neural Magic：nm-vllm 企业发行版架构](slides/03_about_neural_magic.webp)

主持人 Michael 说明：本场几位（口播还提到 Sasa / Eldar）来自 **Neural Magic**——vLLM 的重要商业贡献方之一。

**nm-vllm** = Neural Magic 的 **enterprise distribution of vLLM**，幻灯片要点：

- Supported, stable distribution of vLLM
- Model optimization
- Registry of pre-optimized models
- Production telemetry and reference architectures

架构图里能看到：OpenAI Compatible API → API Server → **`llm-compressor`** → Platform Optimization / Sparse-Quantized Kernels → Telemetry → Kubernetes，底层仍是 **vLLM**。口号：**「We bring the software, people, and processes to make your vLLM deployment successful.」**

---

## 4. vLLM v0.5.2 / v0.5.3 更新

![Whats New in vLLM v0.5.2 and v0.5.3 四象限](slides/04_whats_new_v052_v053.webp)

口播：通常约 **两周一个 release**，当时因「模型发布潮」一度接近 **每周发版**。幻灯片四块（数字 / PR 号以屏幕为准）：

### Model Support

- **Meta Llama 3.1**（重点）：较小尺寸相对好接；**405B** 与 Meta 合作，**day-one** 支持其 **FP8** 格式；Neural Magic 也在推自有量化 checkpoint（更多层被量化、INT8 等多种格式）
- **Mistral-Nemo**（#6548）
- **Chameleon**（#6633, #5770；口播：当时偏 **text-only**，图像支持在路上）
- Mixtral 的 **pipeline parallel**（#6516）
- **PaliGemma**（#5189）、**Fuyu-8B**（#3924）
- **Soft tuned prompts**（#4645）——轻量引导 hidden state 的长期社区请求
- 新增 multimodal plugin 指南（#6205）

### Hardware & Production Service

- AMD：统一 `CUDA_VISIBLE_DEVICES` 用法（#6352）
- 多项 **TPU** 增强（#6277, #6457, #6506, #6504）
- Pipeline parallel / CPU offloading 正确性测试
- **动态从 Hugging Face 加载 LoRA adapter**（#6234）——不必事先落盘成路径；口播提醒：推理时现下会慢，但更灵活
- Pipeline Parallel 可用 stdlib **multiprocessing**（#6130）

### Performance

- **AWQ + Marlin kernel**（#6612）：既有 AWQ 模型约 **1.5–2×** 性能提升（口播纠正 ASR「AQM」→ **AWQ**）
- SPMD worker、prepare-inputs、PP 内存、ZeroMQ fallback、CUTLASS FP8 / Ada Lovelace 相关调整等

### Other

- **CPU offloading**：`--cpu-offload-gb`（#6496）。口播例子：设为 **10** 时，约等于把 **24 GB GPU「变成」34 GB**——装不下的参数放 CPU，计算仍在 GPU，按需搬移
- 新 CLI 可测：`serve` / `complete` / `chat`（#6431）
- Wheel 构建基线改为 **Ubuntu 20.04**（#6517；更宽的 glibc 兼容）

---

## 5. 嘉宾专题：为何量化

![Guest topic agenda：本讲覆盖 when/why/how、llm-compressor、SOTA 开源压缩模型](slides/05_guest_topic_agenda.webp)

Eldar 明确本讲 **是什么 / 不是什么**：

**是：**

- 量化 LLM 做高效推理的 **when / why / how** 速览
- 介绍为 **vLLM 友好** 而建的 **`llm-compressor`**
- 逛一逛团队开源的 **SOTA 压缩模型**

**不是：**

- 把野外所有量化技巧做成深度 tutorial（有需求可再开）

![Why Model Quantization：收益列表 + 70B/405B 显存草算](slides/06_why_quantization_napkin.webp)

### 量化能带来什么

幻灯片列出：

- **改善 latency 或 throughput**
- **降低部署成本**
- **少用 GPU**
- **用更小、更便宜、更好买到的 GPU**（口播联系当时高端卡紧缺）
- **更省电 / 降碳**

### 「餐巾纸」级显存换算（权重为主，未计 KV cache 等）

以屏幕表格为准：

**Llama-3.1-70B-Instruct**

| Precision | Format | 资源（约） |
|---|---|---|
| Full | fp16 / bf16 | **2 × 80 GB** GPU |
| 8-bit | int8 / fp8 | **1 × 80 GB** GPU |
| 4-bit | int4 | **1 × 48 GB** GPU |

**Llama-3.1-405B-Instruct**

| Precision | Format | 资源（约） |
|---|---|---|
| Full | fp16 / bf16 | **11 × 80 GB** GPU |
| 8-bit | int8 / fp8 | **6 × 80 GB** GPU |
| 4-bit | int4 | **5 × 48 GB** GPU |

口播补充工程含义：

- 405B 全精度常要 **跨两台服务器** 做分布式 → **跨机通信** 额外延迟；压到 8-bit 有望 **塞进单机多卡**。
- 以上只是 **塞得下权重** 的粗算，真实 serving 还要为 **KV cache**、激活、runtime 留空间。

---

## 6. Step 1：先回答两个关键问题

量化选型被拆成流水线：**先想清楚部署画像与硬件，再选 scheme，再用工具落地。**

![Step 1 左半：Online vs Offline](slides/07_step1_online_offline.webp)

### 问题 1：Online 还是 Offline inference？

**Online inference**

- 用户 **实时交互**（聊天、助手、实时翻译/转写等）
- 优先 **latency**（尽快回用户）
- 主要瓶颈是 **memory bandwidth**：输入往往很小，**读权重的数据搬运** 贵，相对地 **compute「几乎免费」**
- 推理速度大致随 **权重读带宽** 伸缩

**Offline inference**

- 大批文档批处理、离线生成等
- 目标是 **throughput / GPU 利用率**（尽量把 GPU 喂饱做 matmul）
- 瓶颈是 **compute**：相对地 **数据搬运「几乎免费」**

进阶口播：**单路** online 偏 memory-bound；若 **多路并发（multi-stream）** 把 GPU 算力吃满，画像会 **更接近 offline**。

![Step 1 完整：Online/Offline + GPU 代际](slides/08_step1_two_questions.webp)

### 问题 2：手里有什么 GPU？

- **Turing / Ampere**（RTX 20/30、T4、A10、A40、A100 等）  
  → Tensor Core **原生 INT8** → 权重量化到 INT8（以及需要时的激活 INT8）更划算
- **Hopper 及更新**（如 **H100**）  
  → Tensor Core **原生 FP8** → 倾向 **FP8 权重+激活**，吃满硬件

选型逻辑：**让量化后的数值格式对齐硬件原生 Tensor Core 能力**，否则「位数少了」却未必换来同等加速。

---

## 7. Step 2：选择合适的量化方案

![Step 2：Online 用例 → Weight-only（W8A16 / W4A16）](slides/09_step2_online_scheme.webp)

### Online 示例 → **Weight-only**

- 用例：交互式 chatbot、虚拟助手、直播翻译/转写、实时内容审核等
- 用户/请求数：**一个或少数**  
  - 「少数」取决于 GPU 算力  
  - 判据：是否 **还不足以** 用 matmul 把 GPU 算力打满  
  - **Profiling** 是唯一可靠分界手段
- **目标 scheme：Weight-only（W8A16、W4A16）**  
  - Weights → INT8 或 INT4  
  - Activations → 全精度（FP16）  
- **Why？** 少搬权重比特；算力在全精度上相对「免费」

![Step 2：Online vs Offline 对照表](slides/10_step2_online_offline_schemes.webp)

### Offline 示例 → **Weight-and-activation（W8A8）**

- 用例：文档分析、大规模非结构化文本特征抽取、批量内容生成等
- 用户/请求数：**很多**（同样取决于 GPU；以 profiling 为准）
- **目标 scheme：W8A8**  
  - Weights / Activations → **INT8**（Turing/Ampere）或 **FP8**（Hopper）  
- **Why？** 权重与激活之间做 **低精度 matmul**，吃满 Tensor Core ≈ 口播称相对 FP16 可接近 **~2×** 算力侧加速（以硬件与实现为准）

**口播金句**：Online / Offline 的边界不是口号，而是 **GPU 是否被 matmul 喂饱**——用 profiling 量，而不是拍脑袋。

---

## 8. Step 3：用 llm-compressor 落地

![llm-compressor 总览：HF 模型 + 数据集 → Safetensors → vLLM](slides/11_llm_compressor_overview.webp)

### 动机

近年量化论文/工具井喷，但：

- 保存 / packing 格式不统一
- 「网上随便下的量化权重」往往 **不能直接** 高效跑进目标引擎
- 需要一层适配

**`llm-compressor`**（GitHub：`vllm-project/llm-compressor`）要做的事：

1. 吃进任意 **Hugging Face 友好** 模型
2. 用你的 **calibration dataset** 做量化 / 剪枝
3. **Export** 为可被 **vLLM 直接加载** 的 **Safetensors** 压缩 checkpoint
4. 与 vLLM **紧耦合**，可按推理侧能力 **特化** scheme

### 当前支持的压缩 scheme / 算法

![Supported compression schemes and algorithms](slides/12_schemes_and_algorithms.webp)

**Schemes（屏幕）**

- Weight-only：**W4A16、W8A16**
- Weight-and-activation：**W8A8**（**INT8** 与 **FP8**）
- **2:4** NVIDIA 结构化稀疏
- **Unstructured** 稀疏（口播：当时主要省体积，推理加速有限）

**Algorithms（屏幕）**

- **RTN**（Round-to-Nearest）基线
- **GPTQ** 权重量化（口播：与 AWQ 对比中，他们基准里 GPTQ 平均恢复略好，故先一等公民；**AWQ 很快也会加**）
- **SmoothQuant**：缓解激活 **outlier**，把激活量化难度「摊」到权重上，常与 GPTQ 组合做 W8A8
- **SparseGPT**：非结构化 / 2:4 剪枝

右侧：「More quantization schemes and algorithms coming very soon.」

---

## 9. 代码三步走：量化 → 评测 → 部署

口播反复强调：**换 recipe，流水线其余部分几乎不变。**

### 9.1 INT4 Weight-Only（W4A16）——GPTQ

![INT4 W4A16：Step 1 oneshot + GPTQModifier](slides/13_int4_w4a16_step1.webp)

核心模式（以屏幕代码为准）：

```python
from llmcompressor.transformers import oneshot
from llmcompressor.modifiers.quantization.gptq import GPTQModifier

recipe = GPTQModifier(scheme="W4A16", targets="Linear", ignore=["lm_head"])

oneshot(
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    dataset="open_platypus",
    recipe=recipe,
    save_compressed=True,
    output_dir="llama-compressed-quickstart",
    overwrite_output_dir=True,
    max_seq_length=2048,
    num_calibration_samples=512,
)
```

要点：

- **`scheme="W4A16"`**：4-bit 权重，16-bit 激活
- **`targets="Linear"`**，常 **`ignore=["lm_head"]`**
- Calibration：例中 **`open_platypus`**、**512** samples、**max_seq_length=2048**


### 9.2 INT8 Weight-and-Activation（W8A8）——SmoothQuant + GPTQ

![INT8 W8A8：SmoothQuantModifier + GPTQModifier](slides/14_int8_w8a8_step1.webp)

相对 W4A16，**几乎只改 recipe**：

```python
from llmcompressor.transformers import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

recipe = [
    SmoothQuantModifier(smoothing_strength=0.8),
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
]

oneshot(model=model, dataset=ds, recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES)

SAVE_DIR = MODEL_ID.split("/")[1] + "-W8A8-Dynamic-Per-Token"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

- **`smoothing_strength=0.8`**（屏幕示例）
- 目录名暗示 **Dynamic-Per-Token** 激活量化变体（以具体 recipe / 文档为准）

### 9.3 FP8 Weight-and-Activation——QuantizationModifier

![FP8 Step 1](slides/15_fp8_step1.webp)

```python
from llmcompressor.transformers import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier

recipe = QuantizationModifier(targets="Linear", scheme="FP8", ignore=["lm_head"])

oneshot(model=model, dataset=ds, recipe=recipe,
        max_seq_length=MAX_SEQUENCE_LENGTH,
        num_calibration_samples=NUM_CALIBRATION_SAMPLES)

SAVE_DIR = MODEL_ID.split("/")[1] + "-W8A8-FP8"
model.save_pretrained(SAVE_DIR, save_compressed=True)
tokenizer.save_pretrained(SAVE_DIR)
```

口播：默认路径偏 **static / per-tensor** 风格的量化；FP8 因动态范围，往往比 INT8 **更好恢复精度、也更好用**（在有硬件支持时）。

### 9.4 Step 2：用 lm-evaluation-harness 评测（强烈推荐）

![FP8：量化 + lm_eval](slides/16_fp8_step1_step2_eval.webp)

团队吐槽：HF 上很多量化模型 **缺评测**。`llm-compressor` 流程里可直接接上流行的 **`lm-evaluation-harness`**，并指定 **vLLM** 后端：

```bash
lm_eval --model vllm \
  --model_args pretrained="llama-compressed-quickstart",add_bos_token=true \
  --tasks gsm8k \
  --num_fewshot 5 \
  --limit 250 \
  --batch_size 'auto'
```

### 9.5 Step 3：vLLM 部署

![FP8 三步完整：quantize → eval → vLLM.generate](slides/17_fp8_three_steps.webp)

```python
from vllm import LLM
model = LLM("llama-compressed-quickstart")
output = model.generate("I love 4 bit models because")
```

（屏幕示例 prompt 在 FP8 页仍写了 “4 bit”，属演示文案；以实际 checkpoint 为准。）

口播中的准确率目标：公开 recipe 往往能在多任务平均上拿到 **>99%** 量级的 full-precision recovery（**以他们公布的评测表为准**，任务不同会波动）。

---

## 10. 现成量化模型与 Llama 3.1 加餐

![Where to Start：INT4 / INT8 / FP8 集合](slides/18_where_to_start_collections.webp)

入口：[https://huggingface.co/neuralmagic](https://huggingface.co/neuralmagic)

幻灯片展示三类 collection（模型名以屏幕为准）：

- **INT4 LLMs for vLLM**（例：`…-quantized.w4a16`）
- **INT8 LLMs for vLLM**（例：`…-quantized.w8a16` 等）
- **FP8 LLMs for vLLM**（例：`Meta-Llama-3-*-FP8`、`Mixtral-…-FP8`、`Mistral-Nemo-…-FP8`）

额外卖点：不只放权重，还 **开源 quantization recipes**（校准数据怎么用、多少 sample、GPTQ / SmoothQuant 超参等）——方便复现到你自己的模型。

覆盖家族口播举例：Llama、Phi、Mistral / Mixtral、Gemma 2、DeepSeek Coder 等。

### Bonus：Llama 3.1 刚发布时的量化冲刺

![Bonus：Llama-3.1-8B 多种格式](slides/19_bonus_llama31_8b.webp)

![Bonus：补上 70B FP8 变体](slides/20_bonus_llama31_8b_70b.webp)


Meta 发布 Llama 3.1（8B / 70B / 405B）后，团队加班推出可 **开箱即用** 的量化版。8B 示例（屏幕）：

- `Meta-Llama-3.1-8B-Instruct-FP8`
- `…-quantized.w8a16`
- `…-quantized.w8a8`
- `…-FP8-dynamic`

70B：`…-FP8`、`…-FP8-dynamic` 等。口播：正在补齐 70B / 405B 的 **INT8 W8A8、INT4** 等，使结构与 8B 目录对齐。

---

## 11. 性能对比：ITL vs 请求速率

![双图：A100 上 Llama3-8B；L40s 上 Llama3.1-8B 的 ITL 曲线](slides/21_benchmarks_itl.webp)

Michael：**不要把两张图当圣经**，但可用来建立直觉。纵轴 **Average ITL（ms，越低越好）**，横轴 **User requests/sec**。

### 左图：Llama 3 8B @ **A100**（`input_len=550`, `output_len=150`, 口播还有 **first-token latency cut-off ≈ 3s**）

- **W4A16**（≈ GPTQ/AWQ 类 4-bit weight-only）：低并发时 **ITL 最好**（带宽友好）
- 但高并发时，若 TTFT 约束卡死，**吃不满算力** → 可能更早触及 first-token SLA
- 高负载下 **W8A8**（INT8 权重+激活）往往更能吃到 A100 的 **INT8 Tensor Core**，吞吐/延迟权衡更好

### 右图：Llama 3.1 8B @ **L40s**（有 FP8）

- **FP8 W8A8** 与 **INT8 W8A8** 曲线接近
- 但 **FP8** 通常 **精度恢复更好、更好量化激活**（动态范围）
- 低 RPS 仍可见 **INT4 weight-only** 的 ITL 优势；到 ~**10 req/s** 量级，**算力型**（FP8/INT8 W8A8）开始更有竞争力
- 口播提醒：只重量化权重、激活仍高位的配置，在高负载下可能 **缩放很差**（图中 weight-only INT8 一类曲线）

**记忆钩子**

- 低并发 / 延迟敏感 → 先想 **weight-only（W4/W8A16）**
- 高并发 / 要打满 GPU → 想 **W8A8（INT8 或 FP8，看卡）**
- 有 Hopper/L40 类 FP8 → **优先尝试 FP8**（速度接近 INT8，精度与易用性常更好）

---

## 12. Q&A 全记录

![Lets Get to Your Questions](slides/22_qa_slide.webp)

以下按场上顺序整理（ASR 专名已按常识校正，无法核对处标「以屏幕/issue 为准」）。

### 12.1 Speculative decoding / Medusa / Hydra / EAGLE

预先提问希望更新 speculative decoding，以及 **Medusa heads**、**Hydra tree attention**、**EAGLE** 等。主持人归纳：这些更偏 **draft-model / 在原模型上挂 MLP 预测头并微调** 的投机解码架构，而不一定是另训一个完整小 draft 模型。

回应：

- **有在做**；尤其提到 **IBM** 团队、以及 **AnyScale** 相关投入
- 近两三个 release 已合入基于 **MLP predictor 的 Medusa 实现**——感兴趣请直接看对应 PR / 文档并试用、继续贡献
- 同场发布摘要里的 **prepare-inputs / SPMD** 优化，对 speculative 场景（小模型 + 多 batch、调度开销大）特别有意义

### 12.2 Streaming tokens

**原生支持。**

- OpenAI-compatible server：请求里 **`stream=True`**，按 token 推送
- Python：**AsyncLLMEngine** + 自建 asyncio loop；仓库 `examples/` 有示例

### 12.3 Distributed 架构 RFC

有人问 flexible distributed architecture RFC。回应：

- vLLM 分布式从「简单能跑」长出来；TP/PP 变大后开销显现
- 后端演进：早期偏 **Ray**，后有 **Python multiprocessing** 等
- 该 RFC **被关掉是为了迁到 Google Doc**；问过 issue 作者 **Kao**，当时 doc **还没贴出**
- **仍可在原 issue 继续提问**；doc 就绪后会挂回 issue

### 12.4 硬件厂商 FP8 等精度路线图

短答：**会合作**。vLLM / Neural Magic 与 **NVIDIA、AMD、Intel** 等保持沟通。例：Neural Magic 贡献并调优 **CUTLASS FP8** kernel（相对 PyTorch 默认 scaled_mm 更快），目标吃满 **H100**。

### 12.5 Multi-node 推理 + segfault / `enforce_eager`

现象：多机多卡时偶发 memory segfault；单机较少；使用 **`enforce_eager`** 可绕过。

解释：

- 默认常用 **CUDA Graphs** 降延迟；`enforce_eager` 关掉 graph，CPU↔GPU 同步更多但更「安全」
- 近期自定义 **all-reduce** kernel（服务 TP 延迟）可能与部分环境有 flakiness
- 建议：先尝试 **保留 CUDA Graphs，但关掉 custom all-reduce** 做二分；并提交 **最小复现** issue（硬件/软件矩阵太杂）

### 12.6 自研 AI 加速器（ASIC）如何加 backend？（Discord 听众）

- 未必有完整「官方指南」，但有可参考 PR
- Discord ping **@MGoin**（Michael）可指路
- 若 ASIC **能接进 PyTorch device**，路径轻松许多；否则要自己补 **线性层 / Attention（含 PagedAttention）** 等
- 欢迎新硬件后端，关键是 **工程量与维护意愿**

### 12.7 Llama 3.1 405B 与 CPU offload

Eldar：最近合入的 **CPU offload** 是他们能在 **单机** 上推进 405B 评测的重要使能器之一——比预期可用。Shout-out 给贡献者 **Kao**。

### 12.8 QuaRot / QuIP# / SpinQuant 等新方法？W4A4 / W4A8？

听众（Dahoon）问开源新量化（口播纠结发音的 **QuaRot≈「carrot」**、SpinQuant、以及 W4A4/W4A8 等）是否计划支持。

回应要点：

- **欢迎**；很多后端与量化其实来自 **社区/作者自己** 合入
- 若方法已有 **HF checkpoint 格式** 或 **Transformers / HF quantizer** 路径，接到 vLLM **容易很多**
- 例：已有社区贡献 **W4A8**（提及 **QQQ** 团队相关工作）
- 一些方法用 **Hadamard** 等变换打散 outlier，以便更深的权重/激活量化——有兴趣可一起 scope 工作量
- 甚至有人在推 **GGUF** 加载（口播：与社区成员合作中），以便从常见 GGUF 生态导入
- **方法太多**：贡献者意愿会极大影响优先级

### 12.9 收尾号召

![Get Involved With the Community](slides/23_closing.webp)

- 找 **good first issue**，做 example / demo
- 给 Office Hours 反馈（录像会邮件发送）
- **下一场（口播：约两周后，幻灯片写 August 8）**：Roblox 的 **Roger Wang** 讲 **vLLM 多模态**（LLaVA、InternLM-XComposer、Qwen-VL 等背后系统设计；亦提及与 Darklight 等贡献者）
- Neural Magic 招聘 vLLM 工程师 / 研究：[neuralmagic.com/careers](https://neuralmagic.com/careers)
- 想演讲可邮件幻灯片上的联系人（屏幕：`sasa@neuralmagic.com`）

---

## 13. 工程经验

1. **先定画像，再定量化**：Online（带宽/延迟）vs Offline/高并发（算力/吞吐）决定 **weight-only** 还是 **W8A8**；边界靠 **profiling**，不要只看 QPS 口号。  
2. **格式对齐 Tensor Core**：Ampere/Turing → INT8；Hopper（及支持 FP8 的卡如 L40s）→ **优先 FP8**（速度近 INT8，精度与易用性常更好）。  
3. **显存草算只算权重不够**：70B/405B 表格未含 KV cache；长上下文 serving 要额外留内存。  
4. **跨机 TP/PP 很贵**：405B 全精度 11×80GB 往往跨机；量化到能单机多卡，常同时省 **钱和尾延迟**。  
5. **`llm-compressor` 的心智模型 = 换 recipe**：W4A16（GPTQ） / W8A8（SmoothQuant+GPTQ） / FP8（QuantizationModifier）共用 oneshot → save_compressed → vLLM。  
6. **没有评测的量化模型不要上生产**：接上 `lm_eval --model vllm`；公开 recipe 追求高 recovery，但要在你的任务上复测。  
7. **`lm_head` 常忽略量化**：示例一致 `ignore=["lm_head"]`；改这一项前先看精度敏感度。  
8. **AWQ 用户升级 Marlin**：v0.5.x 的 AWQ Marlin 可给存量 AWQ 权重 **1.5–2×** 级加速（以 PR/基准为准）。  
9. **CPU offload 是「能力扩展」不是「免费午餐」**：`--cpu-offload-gb` 能跑更大模型/做评测，但 PCIE 搬移会伤吞吐；适合装不下时的兜底。  
10. **HF 动态拉 LoRA 方便但不适合热路径**：演示/灵活加载可以；生产应缓存本地。  
11. **多机问题先做二分**：`enforce_eager` 能跑 ≠ 根因；试关 custom all-reduce、保留 CUDA Graphs，并准备最小复现。  
12. **新量化/新硬件想进 vLLM**：最好先站在 Transformers/HF 格式上；或直接贡献 kernel + loader；和 committer（如 @MGoin）对齐 scope。  
13. **低并发别迷信 W8A8**：ITL 曲线显示低 RPS 时 W4A16 常更爽；高 RPS 再切算力型量化。  
14. **Prefill vs decode 不同bound**：口播的 online 讨论偏 decode/小batch；大规模 prefills 会更像 compute-bound——同样需要 profiling。  
15. **用官方 collection + recipe 当起点**：比从头猜超参快；再迁移到私有数据校准。

---

## 14. 数字核对与口播勘误

| 主题 | 自动字幕/口误常见形态 | 建议理解（以屏幕/官方名为准） |
|---|---|---|
| 产品名 | VM / BLM / VRM | **vLLM** |
| 公司 | neurom Magic | **Neural Magic** |
| 嘉宾 | Elder | **Eldar Kurtić**（幻灯片拼写） |
| 主持人之一 | Sasha | **Sasa** Zelenovic（屏幕名牌） |
| 量化 | FBA / FPA / inate / intake / in for | **FP8** / **INT8** / **INT4** |
| 算法 | AQM Marlin、gtq、S Quant、spark GPT | **AWQ Marlin**、**GPTQ**、**SmoothQuant**、**SparseGPT** |
| 库名 | LM compressor | **`llm-compressor`** |
| 服务接口 | M CDC、openi | **OpenAI-compatible** server |
| 并行/特性 | batch Laura、soft tune prompts | **batch / multi LoRA**、**soft tuned prompts** |
| 模型 | mistl Nemo、pojama | **Mistral-Nemo**、**PaliGemma** |
| 评测工具 | alation harness / LM evoluation hardest | **lm-evaluation-harness**（`lm_eval`） |
| 新量化名 | quat / quera / CER | 口播对照 **QuaRot**（读音近 carrot）、**SpinQuant**、**QuIP#** 等（以提问原文为准） |
| GitHub stars | 口播含糊 | 幻灯片写 **23k**（2024-07 时段） |
| 70B/405B GPU 数 | 口播「Signal server」等 | 以幻灯片表格 **2/1/1** 与 **11/6/5** 为准 |
| SmoothQuant strength | — | 屏幕示例 **0.8** |
| Calibration samples | — | INT4 quickstart 屏幕 **512** |
| ITL 图轴 | ASR「enter token」 | **Inter-Token Latency (ITL)** |
| 下一场日期 | 口播「in two weeks」 | 结束页写 **August 8**（Roblox multimodal） |

**说明**：自动字幕大量重复滑窗；笔记语义以 **幻灯片 + 校正后口播** 为准。官方 PDF/PPT 导出本次未拿到（Google 登录墙），截图全部来自视频帧。

---

## 15. 资源与链接

- 视频：https://www.youtube.com/watch?v=w1xzA3HRbhQ  
- 投影片：https://docs.google.com/presentation/d/1BhJmAP6ma2IuboExWB3USE12bjf4f5UW  
- Office Hours 报名：https://hubs.li/Q02Y5Pbh0  
- `llm-compressor`：https://github.com/vllm-project/llm-compressor  
- 量化模型集合：https://huggingface.co/neuralmagic  
- Neural Magic：https://neuralmagic.com  
- 招聘：https://neuralmagic.com/careers  

---

*笔记整理自 2024-07-25 场次；实现细节随 vLLM / llm-compressor 版本持续演进，落地前请核对当前文档与 release notes。*
