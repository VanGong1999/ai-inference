# vLLM Office Hours #23：深入 LLM Compressor（课程笔记）

| 项目 | 内容 |
|---|---|
| 视频 | [vLLM Office Hours #23 - Deep Dive Into the LLM Compressor - April 10, 2025](https://www.youtube.com/watch?v=GrhuqQDmBk8) |
| 频道 | Neural Magic（现属 Red Hat） |
| 时长 | 69:30 |
| 发布日期 | 2025-04-11（直播录制于 2025-04-10） |
| 主讲 | Michael Goin（Red Hat 首席工程师、vLLM committer）、Rahul Tuli 和 Kyle Sayers（Red Hat 机器学习工程师），主持人 Addie Stevens |
| 官方幻灯片 | https://docs.google.com/presentation/d/1S2NnFqkbX4jLe84sY4ITSP4lOKGph5eN/ |
| 播放列表位置 | 第 39 集 |

> **一句话概述**：大模型太大、显存太小，所以部署前要压缩。本课讲什么时候用哪种量化方案（只量化权重，还是权重和激活都量化），怎么用 LLM Compressor 几行代码把 Hugging Face 模型压缩成 compressed-tensors 格式、直接交给 vLLM 推理，以及它怎样靠“逐层顺序校准”在单张 GPU 上压缩 DeepSeek 这种超大模型。

## 学习目标

学完你应该能：

1. 说清模型优化（量化或稀疏）的三个收益：省显存、加速线性层、精度损失可以忽略。
2. 根据**在线还是离线推理**和**手上的 GPU 代数**，选出合适的量化方案（W4A16、W8A16、W8A8-INT8、W8A8-FP8 等）。
3. 写出 LLM Compressor 的标准流程：加载模型 → 定义 recipe → `oneshot()` → 保存 → 用 vLLM 加载。
4. 理解什么是**校准**、为什么需要它、哪些方案或算法必须提供校准数据集。
5. 理解**逐层顺序校准**（Layer-Sequential Calibration）的原理、伪代码，以及它怎样处理多模态和 MoE 模型。
6. 知道模型 tracing 的限制，以及去哪里下载已经压缩好的模型。

---

## 第 0 部分：开场与事务说明（00:00–03:21）

- 这是 vLLM 双周 Office Hours，第 23 期。主讲人：**Kyle Sayers**（原 Neural Magic 第一位本科实习生，后转正，随收购加入 Red Hat）和 **Rahul Tuli**（加入 Neural Magic 约 4 年，此前做模式识别研究）。**Michael Goin** 负责介绍 vLLM 的项目进展。
- 会议鼓励随时打断提问。录像会发到 YouTube 和 LinkedIn，幻灯片链接在视频简介里。会后可以继续在 vLLM Developer Slack 和 Discord 讨论。

![本期议程](images/01_whats_new.webp)
*▲ 03:45 本期议程：vLLM v0.8.3 更新（Llama 4 Day 0 支持、V1 引擎支持混合注意力窗口、CUTLASS FP8 Grouped GEMM）、今日主题、下期预告（4 月 24 日 Google TPU 团队讲 vLLM 在 TPU 上的性能），以及 5 月 7 日纽约 Meetup。*

---

## 第 1 部分：vLLM 概览与 Red Hat 的贡献（05:00–09:10）

![About vLLM](images/02_about_vllm.webp)
*▲ 05:30 vLLM 简介：开源模型服务事实上的标准。*

要点：

- **用法很简单**：`vllm serve <模型名>`，可以直接用 Hugging Face 上的模型或本地模型，支持数百种模型架构。
- **硬件很多样**：除了 NVIDIA GPU，还通过 PyTorch 及其扩展支持 AMD GPU、Google TPU、AWS Neuron、Intel Gaudi/XPU、华为昇腾和多种 CPU。
- **模型类型**：文本 LLM、Embedding、多模态、奖励模型（用于 RLHF 打分）、Rerank 模型（用于向量数据库）。
- **推理特性**：多种量化（INT8/FP8/INT4/FP4/KV Cache）、Chunked Prefill、Prefix Caching、Multi-LoRA 批处理、投机解码、Prefill/Decode 分离（disaggregated）。
- **应用层**：Tool Calling、结构化输出。
- **并行方式**：张量、流水线、专家、数据并行，支持多机部署。

![Red Hat 对 vLLM 的贡献](images/03_redhat_contrib.webp)
*▲ 07:40 Red Hat（Neural Magic）是 vLLM 最大的商业贡献者之一：推理 kernel（Marlin、Machete、CUTLASS 等）、torch.compile 集成、降低系统开销（V1 重构）、生产特性（Prometheus 指标、Grafana 看板），以及 compressed-tensors 格式和 LLM Compressor。*

![Red Hat AI 中的 vLLM](images/04_redhat_ai.webp)
*▲ 08:55 vLLM 是 Red Hat AI 产品（OpenShift AI、RHEL AI）的核心推理服务器，“用一个平台在各种加速器上运行任意模型”。*

---

## 第 2 部分：vLLM v0.8.3 发布要点（09:10–13:05）

![v0.8.3 第一页](images/05_v083_part1.webp)
*▲ 09:20 v0.8.3：来自 100 多位贡献者，其中 38 位是新人。*

![v0.8.3 第二页](images/06_v083_part2.webp)
*▲ 11:30 API、文档和硬件方面的更新。*

| 方向 | 更新内容 |
|---|---|
| Llama 4 | Day 0 支持；V1 引擎加入**混合内存分配器**，支持 Llama 4 使用的分块注意力（chunked attention） |
| 集群级服务（Q1/Q2 目标） | 数据并行 + 专家并行组合，用于 DeepSeek、Llama 4 等 MoE 的高吞吐部署；与 Mooncake 团队合作推进 Prefill/Decode 分离 |
| V1 引擎 | 支持 bitsandbytes（社区呼声很高）；重点推进投机解码（Eagle 架构、更快的 N-gram，计划在 V1 中默认开启） |
| API | 改进 V1 的结构化输出（两个后端：xgrammar、llguidance）；新增 **HTTP 服务指标**（对生产环境很重要） |
| 文档 | 大量新文档，欢迎反馈过时的内容 |
| 硬件 | AMD：V1 加入 paged attention 后端，性能明显提升；TPU：top-p 采样终于有了不慢的实现 |

---

## 第 3 部分：Llama 4 支持（13:05–15:30）

![Llama 4](images/07_llama4.webp)
*▲ 13:20 Llama 4 Day 0 支持。左：Meta 官方 FP8 checkpoint 就是用 LLM Compressor 做的；右上：Maverick 部署命令；右下：吞吐对比。*

幻灯片上的部署命令（原样保留）：

```bash
# Maverick (up to 1M context) on 8xH200
VLLM_DISABLE_COMPILE_CACHE=1 vllm serve \
  meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8 \
  --tensor-parallel-size 8 \
  --max-model-len 1000000
```

精度验证（MMLU Pro / ChartQA）：

| 配置 | MMLU Pro | ChartQA |
|---|---|---|
| Meta 官方报告 | 80.5 | 90 |
| H100 FP8 | 80.4 | 89.4 |
| AMD MI300x BF16 | 80.4 | 89.4 |
| H200 BF16 | 80.2 | 89.3 |

**重点：**
- Meta 官方的 **Llama-4-Maverick FP8 checkpoint 是用 LLM Compressor 生成、以 compressed-tensors 格式发布的**。
- 社区对 Llama 4 在不同平台上的质量有争议，而 vLLM 被当作“模型应有行为”的参考实现。FP8 版本相对未量化模型**几乎不掉点**，所以用 FP8 部署“几乎是不用犹豫的选择”。
- 吞吐图显示 **Maverick-FP8 的输出 token 吞吐明显高于 DeepSeek-R1**。如果两者在你的场景中效果相当，Maverick 的架构更省钱。

![1000 位贡献者](images/08_contributors.webp)
*▲ 15:00 vLLM 达到 1000 位独立代码贡献者（录制当天早上刚达成）。*

---

## 第 4 部分：为什么要优化模型（Rahul，16:00–25:40）

![本讲不讲什么](images/09_not_about.webp)
*▲ 16:40 本讲不是各种优化技术的深入教程，而是简要介绍何时、为何、如何用 LLM Compressor 优化模型，以便在 vLLM 上更高效地推理。*

### 4.1 模型增长远快于显存增长

![模型规模 vs GPU 显存](images/10_model_vs_gpu_growth.webp)
*▲ 17:20 来自 2024 年 NVIDIA GTC 的图：最大的 MoE 模型约 1.8T 参数，而当时最大的 GPU（Blackwell B200）只有 192GB。需要高效的算法和系统来弥补这个差距。*

### 4.2 显存账：Llama 4 需要几张卡？

![显存计算表](images/11_memory_table.webp)
*▲ 18:20 按“参数量 × 每参数字节数”估算权重显存，以 80GB 卡计。*

| 模型 | 精度 | 权重大小 | 所需 80GB GPU |
|---|---|---|---|
| Llama 4 Scout（109B） | BF16（2 字节/参数） | 109×2 ≈ 220GB | 3 张 |
| | INT8/FP8（1 字节） | ≈109GB | 2 张 |
| | INT4（0.5 字节） | ≈55GB | **1 张** |
| Llama 4 Maverick（400B） | BF16 | ≈800GB | 10 张（**需要多机**） |
| | INT8/FP8 | ≈400GB | 5 张（单台服务器能放下） |
| | INT4 | ≈200GB | 3 张 |

**注意事项：**
- 这是**粗略估算，实际偏低**：没算 **KV Cache**，而实际显存还取决于序列长度、batch size 等。
- 需要多机时，GPU 间通信要跨服务器，**延迟和开销都会增加**。量化后能放进一台服务器，收益就不只是省卡。
- 问答补充：109B 参数**已经包含 bias 和 router 权重**。router 很小，大头是专家。Scout 有 16 个专家，虽然每个 token 只激活部分专家（稀疏访问），但**全部专家都必须加载进显存**。

### 4.3 收益二：加速线性层

![加速线性层](images/12_accelerate_layers.webp)
*▲ 23:30 左：2:4 结构化稀疏（每 4 个参数中有 2 个为 0 时，GPU 可提供 2 倍 FLOPs、省约 40% 显存，再加上 FP8 W8A8 可以最大化 H100 性能）；右：Llama 3.1 70B 在 4×A100 上的平均 TPOT（越低越好），对比 w16a16、w4a16、w8a8。*

加速的两个来源：
1. **减少数据搬运**：权重位数越少，从显存读出的字节越少。
2. **利用低精度 Tensor Core**：新硬件对 INT8/FP8 有专门的 Tensor Core，每秒浮点运算更多，GPU 更容易被“喂饱”。

看图的要点：**低 QPS 时 w4a16 的延迟最低，QPS 升高后 w8a8 的优势越来越大**，后面选方案的逻辑就来自这里。

### 4.4 收益三：精度几乎不降

![DeepSeek-R1 量化评测](images/13_deepseek_r1_evals.webp)
*▲ 24:20 DeepSeek-R1-Distill-Llama-70B 量化后的推理评测（pass@1）：AIME 中 BF16 为 67.8、FP W8A8 为 69.2、INT W8A8 为 67.8、INT W4A16 为 65.6；MATH-500 均约 95；GPQA Diamond 为 65.6 / 65.2 / 65.0 / 64.0。*

- 精细的量化手段可以让大多数模型达到约 **99% 的精度恢复**。
- 少数任务上量化后反而更好，讲者认为量化起到了一定**正则化**作用。

![小结](images/14_why_optimize_summary.webp)
*▲ 25:10 为什么要优化：①降低显存需求（多出的显存可以给 KV Cache）；②加速线性层；③精细量化对模型质量影响可以忽略。*

---

## 第 5 部分：怎么选量化方案（Rahul，25:40–35:30）

### 5.1 第一步：回答两个关键问题

![Step 1](images/15_step1_questions.webp)
*▲ 29:15 问题 1：在线推理还是离线推理？问题 2：用的是哪一代 GPU？*

**问题 1：在线还是离线？**

| | 在线推理（Online） | 离线推理（Offline） |
|---|---|---|
| 典型场景 | 聊天机器人、虚拟助手，用户在实时交互 | 批量文档处理、摘要等大批量任务 |
| 优化目标 | **延迟**（多快能回复用户） | **吞吐**（每秒处理多少请求） |
| 瓶颈 | 输入小，GPU 吃不满，**瓶颈在数据搬运**，计算几乎“免费” | GPU 足够忙，**瓶颈在矩阵乘法计算**，数据搬运相对“免费” |

**问题 2：什么 GPU？**
- **Turing / Ampere**（RTX 20/30 系列、T4、A10、A40、A100 等）：有原生 **INT8** Tensor Core。
- **Hopper 及更新**（H100、Blackwell）：有原生 **FP8** Tensor Core。

### 5.2 第二步：选择量化方案

![Step 2](images/16_step2_scheme.webp)
*▲ 33:20 根据场景选择量化方案。*

| | 在线推理 | 离线推理 |
|---|---|---|
| 用户或请求数 | 一个或少数 | 很多 |
| 推荐方案 | **只量化权重**：W8A16、W4A16 | **权重 + 激活都量化**：W8A8 |
| 权重 | INT8 或 INT4 | INT8（Turing/Ampere）、FP8（Hopper） |
| 激活 | 保持全精度（FP16） | INT8（Turing/Ampere）、FP8（Hopper） |
| 原因 | 要搬运的权重位数少，而全精度计算是“免费”的 | 权重和激活之间做低精度矩阵乘，直接加速计算 |

**易错点和注意事项：**
- “少数”和“很多”是**相对 GPU 算力而言**的。GPU 很强时，用户稍多也可能仍属于在线场景。判断标准是：**请求量是否足以让 GPU 忙于矩阵乘法**。
- **怎么判断：做 profiling**。幻灯片原话是 “Profiling is the way to find this out”。
- 命名规则：W*x*A*y* 表示权重 *x* 位、激活 *y* 位，例如 W4A16 = 4 位权重 + 16 位激活。

**问答：硬件不支持 FP4/INT4 时怎么办？（33:00–35:20，Michael 回答）**
- 可以用软件实现，但**有性能代价**。如果激活没有量化，权重最终要**上转换（up-convert）**到和激活相同的精度，再用那个精度的 Tensor Core 计算。最好的情况也只是上转换到硬件支持的最低精度。
- 这正是“只量化权重”的工作方式。Neural Magic 已经把对应 kernel 贡献给 vLLM：**Marlin** 和 **Machete**。想了解细节可以搜 “Machete kernel Neural Magic”。

### 5.3 LLM Compressor 支持什么

![支持的方案与算法](images/17_supported_schemes.webp)
*▲ 35:30 LLM Compressor 支持的压缩方案和算法。*

- **压缩方案**：只量化权重（W4A16、W8A16）；权重 + 激活量化（W8A8，INT8 和 FP8）；NVIDIA 支持的 2:4 结构化稀疏；非结构化稀疏；KV Cache 量化。
- **压缩算法**：RTN（Round-to-Nearest，就近取整）量化；GPTQ 权重量化；SmoothQuant 权重 + 激活量化；SparseGPT 非结构化和 2:4 剪枝。
- 还在持续增加新算法。

---

## 第 6 部分：LLM Compressor 实战流程（Kyle，36:00–42:00）

### 6.1 它在模型生命周期中的位置

![模型生命周期](images/18_lifecycle.webp)
*▲ 37:10 预训练或微调后的模型 + 校准数据集 → LLM Compressor（GPTQ、SparseGPT、SmoothQuant 等算法）→ compressed-tensors 格式的 checkpoint → vLLM 高效推理。仓库：https://github.com/vllm-project/llm-compressor*

### 6.2 第 1 步：选模型和量化方案

![选择方案](images/19_pick_scheme.webp)
*▲ 38:00 示例模型是 `meta-llama/Meta-Llama-3-8B-Instruct`（Hugging Face 格式）。*

幻灯片给出的选择指南：
- **W4A16**：小 batch，显存带宽受限（memory bound）。
- **INT8 或 FP8**：大 batch，计算受限（compute bound）。
- **2of4 稀疏**：大 batch，模型较小。
- **KV Cache 量化**：长上下文。

### 6.3 第 2 步：加载模型

![加载模型](images/20_load_model.webp)
*▲ 38:40 用标准 Transformers 接口加载。*

```python
from transformers import AutoModelForCausalLM

# Select model and load it.
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, device_map="auto")
```

> 多模态模型改用 `AutoModelForConditionalGeneration`（讲者口述，未上幻灯片）。

### 6.4 第 3 步：定义 recipe（选择算法）

![定义 recipe](images/21_recipe.webp)
*▲ 39:10 示例用最朴素的 RTN 算法，由 `QuantizationModifier` 实现。*

```python
from llmcompressor.modifiers.quantization import QuantizationModifier

# Select recipe
recipe = QuantizationModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"])
```

- `targets="Linear"`：量化所有线性层。
- `scheme="W4A16"`：4 位权重、16 位激活。
- `ignore=["lm_head"]`：**输出头不量化**。所有示例都这样写，是常见做法。

### 6.5 第 4 步：调用 oneshot 执行压缩

![oneshot](images/22_oneshot.webp)
*▲ 39:40 把模型和 recipe 传给 `oneshot()`，其余由 LLM Compressor 完成。*

```python
from llmcompressor.transformers import oneshot

# Apply algorithms.
oneshot(
    model=model,
    recipe=recipe,
    dataset="ultrachat_200k",
    splits={"calibration": "train_sft[:512]"},
    output_dir="compressed_path")
```

- `dataset` 和 `splits`：**校准数据集**，这里取 ultrachat_200k 的前 512 条。
- **什么时候必须提供校准数据集**：用 GPTQ 等高级算法，或者要量化激活时。只做权重量化、又不用高级算法（如纯 RTN W4A16）时，**可以不提供**。

![压缩过程](images/23_compressing.webp)
*▲ 40:20 运行时会显示正在量化哪一层，以及每层引入了多少误差。*

### 6.6 第 5 步：保存与部署

压缩完成后，模型以 **compressed-tensors** 格式存盘：
- **量化**：用 **packing**，比如把 INT4 权重打包进 INT32 存储，并以打包格式加载到 GPU。
- **稀疏**：用 **bitmask** 表示稀疏张量，效率更高。
- 量化和稀疏同时存在时，两种压缩器一起用。

![部署到 vLLM](images/24_deploy_vllm.webp)
*▲ 40:40 vLLM 原生加载，自动判断哪些层被压缩、各层该用哪个 kernel，不需要额外处理。*

```python
from vllm import LLM

# Load quantized model in vLLM
llm = LLM(model="Meta-Llama-3.1-8B-FP8")
```

> ⚠️ **版本提示（视频外补充）**：视频录于 2025 年 4 月，用的导入路径是 `from llmcompressor.transformers import oneshot`。LLM Compressor 后续版本把入口改为 `from llmcompressor import oneshot`，旧路径可能已弃用。实际使用时请以仓库 README 和 examples 为准。

---

## 第 7 部分：LLM Compressor 的独特之处（42:00–45:30）

### 7.1 算法可以组合

![组合算法](images/25_compose_algorithms.webp)
*▲ 42:20 recipe 可以是一个 modifier 列表，按顺序执行。*

```python
# 示例 1：SmoothQuant + RTN（FP8）
recipe = [
    SmoothQuantModifier(
        smoothing_strength=0.8),
    QuantizationModifier(
        targets="Linear",
        scheme="FP8",
        ignore=["lm_head"])
]

# 示例 2：SparseGPT 2:4 稀疏 + FP8 量化
recipe = [
    SparseGPTModifier(
        sparsity=0.5,
        mask_structure="2:4"),
    QuantizationModifier(
        targets=["Linear"],
        scheme="FP8",
        ignore=["lm_head"]),
]
```

- **SmoothQuant** 在激活和权重之间转移缩放因子（把激活中的离群值“平滑”到权重上），再接 RTN 量化。
- 也可以写成 SmoothQuant 后接 **GPTQ**，同样是合法的 recipe。
- 先稀疏化、再量化，最后以压缩格式保存。
- 目标是让 LLM Compressor 成为**模型压缩研究者的平台**，可以写自己的 modifier 做实验。

### 7.2 生态集成

![生态](images/26_ecosystem.webp)
*▲ 44:10 生态：compressed-tensors 已集成进 Transformers，有经过评测、可直接部署的量化模型，与上游 SFT 框架集成，并被 Meta 采用。*

- 和 Hugging Face 合作，**Transformers 能原生加载 compressed-tensors 模型并推理**。注意：这主要用于**验证精度**，不追求性能，性能部署仍然用 vLLM。
- 定期公开发布量化模型，并附带评测结果。
- 与 **Axolotl** 等监督微调框架集成，可以做到**微调时保持稀疏**，以后还会支持 MaskLLM 等技术。
- 最大的公开案例：Llama 4 发布时附带的 FP8 版本。

---

## 第 8 部分：校准原理（Kyle，45:30–53:00）

### 8.1 为什么需要校准

![朴素量化](images/27_calib_naive.webp)
*▲ 46:20 朴素做法：把 BF16 的**整个**取值范围线性映射到 FP8 范围。*

- BF16 的动态范围很大。直接整体映射时，大量实际值在量化后离原值很远，反量化回来精度不够，**量化误差很大**。

![校准后量化](images/28_calib_minmax.webp)
*▲ 48:20 校准做法：先统计张量（比如某个激活）在真实数据上通常的 **min/max**，只把这个范围 [x.min, x.max] 映射到 FP8。缩放因子更小，更多值能被精确表示。*

- **校准 = 用代表性数据跑模型，观察每个激活的常见范围，据此定出量化 scale**。这是做好量化的必需步骤。

### 8.2 什么时候需要校准数据集

![何时需要校准](images/29_when_calib.webp)
*▲ 50:10 两类情况需要校准数据集。*

1. **量化激活的方案**：W8A8（FP8）、W8A8（INT8）、KV Cache 量化（本质上也是一种激活量化）。
   - **例外：FP8 Dynamic**。它在**运行时**动态计算激活的 scale，所以不需要校准数据集，但**会带来明显的运行时开销**。
2. **用激活来计算权重损失的算法**，即使它们只压缩权重：
   - **GPTQ**：根据量化权重对周围激活的影响计算损失，做二阶量化。
   - **SparseGPT**：原理类似。
   - **SmoothQuant**、**AWQ**（Activation-aware Weight Quantization）等平滑类算法。

> 记忆口诀：**量化激活要校准；算法要看激活才能定权重的，也要校准。** 只有“RTN + 只量化权重”和“FP8 Dynamic”不需要。

### 8.3 校准的显存和性能挑战

![校准的显存与性能考量](images/30_calib_perf_memory.webp)
*▲ 51:40 校准和推理的约束不同。*

**显存方面：**
- GPTQ 和 SparseGPT 需要大量**辅助内存**：Hessian 矩阵几乎和原权重一样大，相当于**显存需求翻倍**。
- 模型越来越大，比如 DeepSeek V3/R1 约 600B 参数，而校准必须用**全精度（BF16）加载**，约 **1.2TB**，相当于至少 15 张 A100，必须多机。

**性能方面：**
- 传统 **CPU offloading 不可行**：校准数据约为 **512 条 × 2048 序列长度**，在 CPU 和 GPU 之间来回搬权重太慢，**连 Llama 8B 都要约 3 天**；GPTQ 的辅助内存也得一起 offload。

**校准和推理的关键区别（突破口）：**
- 校准只关心 **prefill 吞吐**，没有“首 token 延迟”和“末 token 延迟”的概念，因为没有用户在等下一个 token。

---

## 第 9 部分：逐层顺序校准（53:00–63:30）

### 9.1 核心思路

![逐层顺序校准](images/31_layer_sequential.webp)
*▲ 54:50 一次只校准一层。*

- 类似**流水线并行**，但不是把各段分布在多张 GPU 上，而是**一次只把一层加载到 GPU**，让所有样本跑完这一层，再用这一层的输出作为下一层的输入。
- **怎么切分层**：用 Hugging Face 模型定义里的 **`_no_split_modules`** 属性作为启发式依据，一般一个 decoder layer 为一块。
- **唯一要求：一层要能放进一张 GPU**。GPU 太小时可以切得更细，比如把 self-attention 和 feed-forward 分开。
- 流程：加载第 1 层 → 所有样本过这一层 → 保存输出并卸载 → 加载下一层（连同 GPTQ 等需要的**辅助内存**）→ 所有样本过这一层 → 这一层校准完就**立刻压缩** → 继续下一层。
- CPU offloading 和设备间的数据搬运由 Hugging Face **Accelerate** 库完成。
- 效果：拿 DeepSeek 来说，**结果等价于部署在 16 张 GPU 上，但同一时刻只用 1 张 GPU**，不再需要部署级别的基础设施。

### 9.2 推广到多模态和 MoE

![多模态与 MoE](images/32_multimodal_moe.webp)
*▲ 57:40 多模态模型：视觉 decoder 层和文本 decoder 层同样逐层切分。MoE：粒度要细到**专家**。*

- 为什么 MoE 不能以整层为单位：一个 MoE 层包含注意力和 feed-forward 里的**全部专家**。以 DeepSeek 为例有约 256 个专家（讲者口述 “255”），一次全部加载，即使 800GB 的机器也不现实，所以要拆到专家粒度分别压缩。

### 9.3 伪代码：交换两层循环

![伪代码 v1](images/33_pseudocode_v1.webp)
*▲ 59:10 左：传统校准；右：逐层顺序校准。*

```python
# 传统校准：外层遍历样本，内层遍历层（类似推理）
for sample in dataloader:
    input = sample
    for layer in model.layers:
        output = layer(input)
        input = output
compress(model)        # 全部校准完再整体压缩
```

```python
# 逐层顺序校准：外层遍历层，内层遍历样本
cache = []
for sample in dataloader:
    cache.append(sample)

for layer in model.layers:
    for i, input in enumerate(cache):
        output = layer(input)
        cache[i] = output
    compress(layer)    # 每层校准完立刻压缩
```

- 传统方式下，每个样本都要把所有层加载或卸载一遍（CPU offload），或者把模型部署到多机。
- 逐层方式只是**把 for 循环的顺序换了一下**，每层只加载和压缩一次，硬件需求很低。
- （幻灯片伪代码省略了 `enumerate`，此处为了能运行而补上；逻辑与幻灯片一致。）

### 9.4 修正量化误差的传播

![量化误差](images/34_quant_error.webp)
*▲ 60:20 同一输入分别经过全精度权重和压缩权重，输出会有差异（量化误差）。*

![伪代码 v2](images/35_pseudocode_v2.webp)
*▲ 61:00 改进：压缩完一层后，**用压缩后的层把所有样本重新跑一遍**，用新的输出作为下一层的输入。*

```python
cache = []
for sample in dataloader:
    cache.append(sample)

for layer in model.layers:
    for i, input in enumerate(cache):
        _ = layer(input)          # 校准：收集统计量
    compress(layer)

    for i, input in enumerate(cache):
        cache[i] = layer(input)   # 用压缩后的层重新计算输出
```

- **重点**：丢掉用原始权重算出的激活，换成压缩后模型的真实激活。这样后面的层是在**它真正会看到的输入**上校准的，前面层的量化误差也被考虑进去了。

### 9.5 模型 tracing（实现上的难点）

![Model Tracing](images/36_model_tracing.webp)
*▲ 61:40 要逐层执行，需要先得到模型的计算图。指南：`src/llmcompressor/transformers/tracing/GUIDE.md`*

- 计算图用 **torch FX tracing** 得到，和 torch.compile 背后的 TorchDynamo 原理相同：记录执行过程，再分段或逐层回放。
- **约 99% 的纯文本模型可以直接 trace**。
- **易出问题的地方**：有**依赖输入值的控制流**（比如根据输入值走不同分支）的模型，需要手动修改模型定义，才能 trace 成功并用 GPTQ 等算法校准。
- 理论上任何模型都能做到，社区也贡献过可 trace 的模型定义。这是**很适合新人贡献的方向**。

---

## 第 10 部分：已支持的模型与总结（63:30–69:30）

![已压缩模型](images/37_models_compressed.webp)
*▲ 63:50 已用 LLM Compressor 压缩的模型：文本（Llama 3 系列，口述还提到 MiniCPM、Mistral）、视觉（Mllama/Llama 3.2、Phi3 Vision、Pixtral、Qwen2.5 VL、Llava）、音频（Whisper v3）、MoE（Mixtral、DeepSeek v2.5）；正在支持：DeepSeek v3、Llama 4 Scout。*

- 压缩后的模型都附带评测，发布在 Hugging Face 的 **Red Hat AI 组织**（hf.co/RedHatAI）。
- 当时 Llama 4 Scout 已用 **FP8 Dynamic** 方案发布。DeepSeek V3 和 Llama 4 的压缩研究代码正在整理，准备公开，方便大家自己压缩。

![多模态精度恢复](images/38_accuracy_vl.webp)
*▲ 65:30 量化后的视觉语言模型（Pixtral-Large、Pixtral-12B、Qwen2.5-VL 72B/7B/3B 等）在视觉和文本基准上的平均分，与 BF16 基线接近，可以“完全恢复精度”。*

![回顾与未来工作](images/39_review_future.webp)
*▲ 66:00 回顾与未来工作。*

**回顾：**
- 要在 vLLM 上高性能部署，模型压缩是**必需的**：低 QPS 时可以只量化权重；高 QPS 时要量化权重和激活，以减轻矩阵乘法负担。
- 压缩好的模型可以直接到 **hf.co/RedHatAI** 下载，自己跑评测和 benchmark。
- 欢迎使用和贡献 LLM Compressor（模型支持、算法、issue 都可以）。

**未来工作：** 支持 DeepSeek R1 和 Llama 4 的压缩；旋转变换（Hadamard 矩阵，如 **SpinQuant**、**QuaRot**，以及学习这些矩阵）；为投机解码压缩（Eagle）；FP8 Attention；Blackwell FP4 量化。

![社区](images/40_community.webp)
*▲ 68:20 参与社区：在 GitHub issue 和 PR 下评论、参与 RFC 讨论、加入 vLLM Developer Slack；5 月 7 日纽约 Meetup（IBM 办公室，1 Madison）；Red Hat 在招 vLLM 工程师。*

---

## 重点总结

1. **为什么压缩**：模型增长远快于显存。量化能**省显存**（多出的显存给 KV Cache）、**加速线性层**（减少搬运，利用低精度 Tensor Core），而且**精度几乎无损**（约 99% 恢复）。
2. **怎么选方案**：
   - 在线、低 QPS、受显存带宽限制：**只量化权重，W4A16 或 W8A16**。
   - 离线、高 QPS、受计算限制：**W8A8**。Ampere 及更早的 GPU 用 **INT8**，Hopper 及更新的用 **FP8**。
   - 拿不准就 **profiling**。
3. **LLM Compressor 五步**：`from_pretrained` 加载 → 定义 `recipe` → `oneshot(model, recipe, dataset, ...)` → 保存为 compressed-tensors → `vllm` 直接加载。
4. **recipe 可以组合**：SmoothQuant + GPTQ/RTN、SparseGPT 2:4 + FP8 等。
5. **校准**：用真实数据统计激活范围，缩小量化范围，从而减小误差。量化激活和用 GPTQ/SparseGPT/SmoothQuant/AWQ 时必须提供校准数据集。
6. **逐层顺序校准**：交换 for 循环顺序，一次只把一层放进 GPU，**单卡就能压缩 DeepSeek 这样的超大模型**。压缩后重跑该层，把量化误差传给下一层。
7. Meta 官方 Llama 4 Maverick FP8 checkpoint 是用 LLM Compressor 生成的。

## 注意事项与易错点

- ⚠️ “参数量 × 字节数”**只算了权重**，KV Cache、激活、序列长度和 batch 都会增加显存需求，所以估算偏低。
- ⚠️ MoE 虽然是稀疏激活，**全部专家仍然要加载进显存**。
- ⚠️ “少量用户”和“大量用户”是相对 GPU 算力而言的，不是固定数字。
- ⚠️ 硬件不支持的低精度（比如在 H100 上用 INT4/FP4）只能靠软件上转换实现，**有性能代价**。只量化权重的方案正是这样工作的（Marlin/Machete kernel）。
- ⚠️ **FP8 Dynamic** 不需要校准数据，但有明显的**运行时开销**。
- ⚠️ 校准必须**以全精度加载模型**，所以压缩时的显存需求可能比部署时还高。GPTQ 和 SparseGPT 的 Hessian 还会再让需求接近翻倍。
- ⚠️ 示例中一律写了 `ignore=["lm_head"]`，**输出头通常不量化**。
- ⚠️ Transformers 加载 compressed-tensors 模型只适合**验证精度**，高性能推理请用 vLLM。
- ⚠️ 模型里有**依赖输入值的控制流**时，torch FX tracing 可能失败，需要按 GUIDE.md 修改模型定义。
- ⚠️ API 会随版本变化：视频里是 `llmcompressor.transformers.oneshot`，新版请查官方文档。

## 关键术语表

| 术语 | 解释 |
|---|---|
| vLLM | 开源的高性能 LLM 推理和服务引擎 |
| LLM Compressor | vLLM 项目下的模型压缩库（量化和稀疏），输出 compressed-tensors 格式 |
| compressed-tensors | 存储压缩模型的格式。量化权重用 packing（如 INT4 打包进 INT32），稀疏权重用 bitmask；vLLM 和 Transformers 都能原生加载 |
| W*x*A*y* | 权重 *x* 位、激活 *y* 位，如 W4A16、W8A8 |
| 只量化权重 | 只压缩权重，激活保持 FP16，适合受显存带宽限制的低 QPS 场景 |
| 权重 + 激活量化 | 两者都压缩，可以用低精度 Tensor Core，适合受计算限制的高 QPS 场景 |
| RTN（Round-to-Nearest） | 就近取整，最朴素的量化，由 `QuantizationModifier` 实现 |
| GPTQ | 基于二阶信息（Hessian）的权重量化算法，需要校准数据 |
| SparseGPT | 基于二阶信息的剪枝算法，支持非结构化和 2:4 稀疏 |
| SmoothQuant | 在激活和权重之间转移缩放，降低激活量化难度 |
| AWQ | Activation-aware Weight Quantization，根据激活重要性做权重量化 |
| 2:4 结构化稀疏 | 每 4 个权重中有 2 个为 0，NVIDIA 硬件原生支持加速 |
| FP8 Dynamic | 在运行时动态计算激活 scale 的 FP8 方案，不需要校准，但有运行时开销 |
| 校准（Calibration） | 用代表性数据跑模型，统计激活范围，从而确定量化参数 |
| 逐层顺序校准 | 一次只加载一层、全部样本过完这一层再处理下一层的校准方式 |
| `_no_split_modules` | Hugging Face 模型属性，用作切分层的依据 |
| Accelerate | Hugging Face 的库，负责 CPU offloading 和设备间搬运 |
| torch FX tracing | 记录模型计算图，以便分段或逐层回放 |
| TTFT / TPOT | 首 token 延迟 / 每个输出 token 的时间 |
| Prefill | 一次性处理输入提示词的阶段，校准只关心这一阶段的吞吐 |
| Marlin / Machete | Neural Magic 贡献给 vLLM 的混合精度（只量化权重）GEMM kernel |
| SpinQuant / QuaRot | 用旋转（Hadamard）变换减少离群值的量化方法，属于未来工作 |
