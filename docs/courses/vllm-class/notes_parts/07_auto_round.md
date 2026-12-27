# 第 7 期：Auto Round 加速 LLM/VLM 低比特量化部署

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（七）：Auto Round加速LLM/VLM低比特量化部署** |
| 课件英文标题 | Making Low-Bit LLM/VLM Quantization Practical in vLLM/vLLM-Omni — From Quantization Fundamentals to Production-Ready Serving with AutoRound |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 16 分 37 秒**（4597 秒） |
| 上传日期 | **2026 年 6 月 20 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1etjE69Efx |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1d0kx6WTJ-KHDMVjCsGvT64H4urwDL7_h)。英文 30 页，Yi Liu，on behalf of the Intel Neural Compressor Team，Jun 2026 |
| 主讲 | **刘意**（课件写作 Yi Liu）：vLLM / vLLM-Omni 中 AutoRound 特性的核心贡献者 @ Intel。口播与简介为「刘意」，转写有时写成刘毅 / 刘一 |
| 主持 | **汪志鹏** |
| 关键链接（简介与收束页） | 项目代码 [github.com/intel/auto-round](https://github.com/intel/auto-round)；vLLM roadmap [#37979](https://github.com/vllm-project/vllm/issues/37979)；vLLM-Omni roadmap [#1325](https://github.com/vllm-project/vllm-omni/issues/1325)；论文 SignRound V1 [EMNLP 2024](https://aclanthology.org/2024.findings-emnlp.662.pdf)，SignRound V2 [arXiv:2512.04746](https://arxiv.org/abs/2512.04746)；简介还列了 DS 相关 PR：[intel/auto-round#1865](https://github.com/intel/auto-round/pull/1865)、[vllm#45645](https://github.com/vllm-project/vllm/pull/45645) |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方 30 页英文课件核对公式、方案表、命令、评测数字和路线图。转写对 AutoRound、SignSGD、W4A16、MXFP4、Marlin、Gaudi 等经常听错，下文已按课件改正。
- 时间戳为 `[时:分:秒]`。关键图解已复制到 `slides/07_ppt_XX.jpg`。纯分节页（01 / 02 / 03 / 04 封面）不单独展开，内容并入各章。
- 他代表 Intel Neural Compressor 团队介绍 AutoRound 算法，以及在 vLLM / vLLM-Omni 里的用法和注意事项。`[0:00:00]`–`[0:01:57]`

## 这一讲先要认识的术语

- **量化（Quantization）**：把连续浮点值映射到少量离散整数（或低比特浮点）档位，用更少的比特存权重 / 激活。
- **scale（缩放）**：网格的步长。常见写法是 `scale = max(|x|) / (2^{n-1}-1)`。scale 大则范围宽、步子粗；scale 小则更细，但容易把离群点截断。
- **RTN（round-to-nearest）**：四舍五入到最近的档位。AutoRound 的洞察是：**向上或向下取整可以学习，最近的不一定最好。**
- **PTQ / QAT**：训练后量化 vs 量化感知训练。AutoRound 是 **带迭代优化的 PTQ**，想把精度推近 QAT，却不必走完整训练流水线。
- **W4A16 / W8A8 等**：W 是权重比特，A 是激活比特。W4A16 是只量化权重、激活仍用 16-bit（weight-only）；W8A8 则权重和激活都量化。
- **QDQ（Quant-Dequant / fake quantization）**：调参时先量化再反量化，用浮点 GEMM 让梯度能穿过；真正推理则走打包好的低比特核。
- **SignSGD**：`w = w - lr * sign(gradient)`，用梯度的符号更新，适合不可微的量化决策。

![标题页](../slides/07_ppt_01.webp)

*官方课件第 1 页。*

课件目录四部分：① Quantization Basics；② AutoRound: How It Works & Where It's Used；③ Deployment with vLLM/vLLM-Omni；④ Best Practices & Q&A。`[0:00:59]`–`[0:01:57]`

---

## 第 1 章 量化基础：映射、方案、PTQ 与为什么服务端必须量化 `[0:01:57]` – `[约 0:16:00]`

### 量化在做什么

![什么是量化](../slides/07_ppt_04.webp)

*官方课件第 4 页。*

量化是数据映射：把一大组连续浮点值映射到一小盘离散整数档，从而用更少比特表示权重或激活。三步：

1. **量化**：`x_int = round(x_float / scale)`
2. **反量化**：`x_dequant = x_int × scale`
3. **代价**：`error = x_float - x_dequant`

页上的小例子：`0.234 → round(0.234/0.172)=1 → 0.172`，误差 `0.062`。左边的图说明：连续分布上的原始权重被拍到离散格子上，格子之间剩下的缝就是误差。粒度更细（格子更密）时误差通常更小。

他口头强调：算法要做的，就是 **尽可能减小这个映射误差**。`[0:01:58]`–`[0:03:23]`

### 三个看量化的维度，以及常见方案

![量化的基本构件](../slides/07_ppt_05.webp)

*官方课件第 5 页。*

1. **编码**：同样 4 个比特，可以编成均匀步长的 **INT4**，也可以编成非均匀的 **FP4（E2M1）**（符号 + 阶码 + 尾数）。
2. **位宽预算**：同样 32 bit，INT4 能放 8 个数，INT8 放 4 个，FP16 放 2 个。
3. **粒度（有多少个 scale）**：per-tensor（整个张量一个 scale）、per-channel（每行一个）、**per-group（常见 64–128 一组，课上标了星）**、per-token（每个 token 一个）。

常见方案表（课件当时的归纳）：

| 方案 | 编码 | 比特 | 粒度 | 量化 W | 量化 A |
| --- | --- | ---: | --- | :---: | :---: |
| FP8（E4M3/E5M2） | FP | 8 | / | / | / |
| MXFP4 | FP E2M1 + block | 4 | Per-block (32) | / | / |
| MXFP8 | FP E4M3 + block | 8 | Per-block (32) | / | / |
| W4A16 G128 | INT | 4 | Per-group (128) | ✓ | — |
| W4A16 G32 | INT | 4 | Per-group (32) | ✓ | — |
| W8A8 INT8 | INT | 8 | / | ✓ | ✓ |
| W4A4 INT4 | INT | 4 | / | ✓ | ✓ |
| W4A4 MXFP4 | FP E2M1（W+A） | 4 | Per-block (32) | ✓ | ✓ |

### PTQ 还是 QAT

![PTQ vs QAT](../slides/07_ppt_06.webp)

*官方课件第 6 页。要点： **AutoRound is PTQ with iterative optimization** — 把 PTQ 精度推向接近 QAT，而不需要完整训练流水线。*

| | PTQ | QAT |
| --- | --- | --- |
| 何时 | 训练之后 | 训练当中 |
| 数据 | 小校准集（128–512 条） | 带标签的全量训练集，并对整网反传 |
| 算力成本 | 一块 GPU 上几分钟到几小时 | 多卡上数小时到数天 |
| 精度 | 好（在先进 PTQ 下） | 理论上最好 |

### 为什么服务 LLM/VLM 必须量化

![为什么服务端需要量化](../slides/07_ppt_07.webp)

*官方课件第 7 页。左侧示意：从 FP16 到 FP8、FP4，密集和稀疏算力都能往上走。*

两个硬件现实：

1. **模型体积**：权重大了就要切分，要么加成本，要么根本跑不起来。省下来的显存等于 **KV cache 的余量**，可以换更大 batch、更长上下文、更高吞吐。
2. **计算效率**：计算密集（如 prefill）时 GPU 等计算单元，低比特 Tensor Core 可以到约 **2–4 倍**（往往还需要激活量化）；访存密集（如小 batch 的 decode）时带宽固定，数据量变小，延迟下降。但要注意：高并发下 decode 也会慢慢偏向计算密集。

### 量化在 vLLM 架构里落在哪

![vLLM 中的量化架构](../slides/07_ppt_08.webp)

*官方课件第 8 页。左侧从 API Server、Scheduler、Model Runner、Model Executor、Layer Dispatch，落到 **Quantization Layer（AutoRound：QuantMethod 分发 + Kernel 选择）**，再到底层 CUDA / XPU / HPU / CPU。右侧是一条量化 Linear 的调用链，最终走到 **Marlin** 核：`ColumnParallelLinear / RowParallelLinear` → `INCLinearMethod` → `INCWNA16LinearScheme` → `AutoGPTQLinearMethod` → `apply_gptq_marlin_linear` → `ops.marlin_gemm` → `marlin::Marlin<...>`。文件线索：`linear.py` → `inc_linear.py` → `inc_wna16_linear.py` → `marlin.py` → `marlin_utils.py` → `_custom_ops.py`。*

也就是说：对用户，量化不是另起一套服务，而是在已有 executor 里换成对应的 QuantMethod 和内核。

---

## 第 2 章 AutoRound 怎么工作，以及它已经接到哪里 `[约 0:16:00]` – `[约 0:33:00]`

### 低比特难在误差会互相打架

![低比特量化为什么难](../slides/07_ppt_10.webp)

*官方课件第 10 页。难不在「有误差」，而在三类误差互相拉扯，固定比特预算下几乎无处躲。*

- **离群点放大**：一个很大的值会把 scale 撑大，小权重就被挤向 0。例子：`{0.1, 0.2, 8.0}` 的 scale 被 8.0 定住，0.1 和 0.2 都可能 round 成 0。LLM 的权重和激活里充满离群点，丢掉一个坏值会悄悄毁掉许多好值。
- **舍入误差**：值落在两个格子中间，只能跳到最近的那个。例如 `round(0.47)→0.4`，误差 0.07。比特越少，步子越大。
- **截断误差**：把范围收窄以换更细的格子，大值就会被 clip。例如 `clip(0.95, qmax=0.6)→0.6`，误差 0.35。

这三者共用同一个旋钮——**截断阈值（也就是 scale）**：收紧范围，舍入变好、截断变差；放宽则相反。离群点只是把整条 U 形曲线往上推。它还会跨层累积，而舍入方向构成 **2^N** 的组合空间，RTN 搜不到。

### 算法：把舍入变成可学习的

![AutoRound 算法全貌](../slides/07_ppt_11.webp)

*官方课件第 11 页。论文：[arXiv:2512.04746](https://arxiv.org/abs/2512.04746) · EMNLP 2024。一句话：量化是离散优化，只要让舍入决策可微，就可以用基于梯度的方法。*

优化的参数：

| 参数 | 形状 | 控制什么 | 初值 |
| --- | --- | --- | --- |
| **v（rounding）** | 与 W 相同 | 每个权重要上舍还是下舍 | 0（最近） |
| **min, max（clipping）** | 标量 / 按 group | 量化范围 | min(W), max(W) |

公式：`W_quant = clamp(round(W/scale + v), min_int, max_int)`，`W_dequant = W_quant * scale`。**v 被限制在 [-0.5, 0.5]**，专门控制每个权重在量化边界上往哪边倒。

为什么有效：① **按 block 优化**，能看到对下游的真实影响；② **SignSGD**，对带噪声的 STE 梯度更稳；③ **联合优化**舍入和截断。

流程：输入 FP16 模型 + 校准数据；对每个 transformer block：① 用 QDQ 包一层，插入可训练的 v 和 [min, max]；② 把校准数据前向，算量化输出相对 FP16 参考的 MSE；③ 对 v 反传（Straight-Through Estimator）；④ SignSGD 更新，`v ← v - lr × sign(grad)`，截断参数类似更新；⑤ 重复 2–4 步（**默认 200 次**）；输出量化并打包好的 checkpoint。

![SignSGD 与 SignRound V1 / V2](../slides/07_ppt_12.webp)

*官方课件第 12 页。标准 SGD 是 `w = w - lr × gradient`，SignSGD 只用符号。他们发现 SignSGD 对舍入子问题足够且稳定。AutoRound 使用它，是因为在不可微的量化操作上，梯度的符号比幅度更可靠。*

- **SignRound V1（EMNLP 2024）**：对 rounding 和 clipping 做 SignSGD。
- **SignRound V2（arXiv 2025，即 2512.04746）**：① **自适应混精**，用梯度和量化重建误差引导按层分配比特；② **轻量稳定**，用 loss filtering 和预调 scale search，改善 2-bit、MXFP4 等极低比特下的调参。

### 和 AWQ、GPTQ 比什么

![AutoRound vs AWQ vs GPTQ](../slides/07_ppt_13.webp)

*官方课件第 13 页。*

| 方法 | 核心想法 | 怎么做 | 优化范围 |
| --- | --- | --- | --- |
| RTN | 最近邻就够了 | 直接舍入，不优化 | 数值 / 张量 |
| GPTQ | 先量化，再补偿误差 | 把误差补偿到还没量化的权重上 | Linear / 权重矩阵 |
| AWQ | 量化前保护重要权重 | 按激活做 per-channel scaling | Linear / channel-wise |
| **AutoRound** | **学习量化器本身** | **联合学习舍入方向和量化范围** | **Block / decoder layer** |

两张柱状图是 10+ 任务的平均准确率：左图为 W2G128（Mistral-7B、LLaMAV2-7B/13B/70B，对比 GPTQ / AWQ / HQ / AutoRound），右图为 W4G128（SOLAR-10.7B、Mistral-7B、Phi-3-mini、Llama3-8B 等）。画面上 AutoRound 柱整体最高，具体刻度以原图为准，这里不臆造到小数点。

### QDQ：算法和内核为什么能拆开

![QDQ 设计](../slides/07_ppt_14.webp)

*官方课件第 14 页。*

- **真正的 INT4 推理核**：激活和权重都量化成 INT4，再走 `Y = INT4_GEMM(X_int4, W_int4, scale_x, scale_w)`。打包的 INT4 在核里融合反量化，没有额外的浮点开销。
- **调参时的 QDQ / 伪量化**：量化后再 **DeQuant**，用 `Y = FP_GEMM(X_dq_fp, W_dq_fp)`，这样梯度可以穿过。

关键句：**QDQ 把算法和格式、内核拆开。同一套量化张量，换 `quant_func` 就能换数据类型**（例如加 FP8 支持）。若是只量化权重的 W4A16，激活的 Q/DQ 是恒等，激活保持 FP16；上面这张图画的是一般的 W×A 情况，weight-only 时把激活量化去掉即可。

### 支持矩阵、内核和社区集成

![AutoRound 支持矩阵](../slides/07_ppt_15.webp)

*官方课件第 15 页。模型：LLM、VLM（LLaVA、Qwen-VL 等）、Diffusion（Stable Diffusion、FLUX）、Audio/TTS（Mimo-Audio）。方案：INT（W2A16–W8A16）、FP8（E4M3/E5M2，block-wise）、MXFP4/8、NVFP4、GGUF（Q2_K–Q8_0）、以及按层混合的 AutoScheme。模块：Linear、MoE、KV Cache、Attention。硬件：XPU、CUDA、HPU（Gaudi）、CPU。导出：auto_round、auto_gptq、auto_awq、compressed-tensor、GGUF、MLX（Apple Silicon）。*

![内核库支持](../slides/07_ppt_16.webp)

*官方课件第 16 页。AutoRound 不只是算法，还带能让量化模型真正跑快的内核。CPU（Xeon SPR/EMR/GNR）上的 WOQ GEMM 覆盖 INT1–INT8、FP8、FP4，计算和 scale 的 dtype 各有组合；XPU（Intel Arc B 系列 / Battlemage）覆盖 INT8/4/2 与 FP8。Attention 在 XPU 上有 sagev1（INT8 Q/K）和 sagev1_pvi8（INT8 Q/K/V）；MoE GEMM 在 XPU 上当时还标着 WIP。右侧是 vLLM-Omni 里 AutoRound + SageAttention v1 的演示（[vllm-omni#3785](https://github.com/vllm-project/vllm-omni/pull/3785)），对比 Flash Attention 与 SageAttention v1 的生成图。*

![与社区工具的集成](../slides/07_ppt_17.webp)

*官方课件第 17 页。上游：Transformers 通过 `quantization_config` 原生加载；LLM-Compressor 里是 `AutoRoundModifier`；TorchAO 里是其中一种算法；vLLM 与 vLLM-Omni 都是原生加载量化模型。对用户的含义： **Quantize once, deploy everywhere**；没有锁定；新模型家族会在 Hugging Face 上提供量化 checkpoint。截图是 Intel 命名空间下的一批 AutoRound 模型（Qwen3.5/3.6 等）。*

他也提到组里还做了 **Low-Bit Leaderboard**，用来在模型越出越快时，快速判断量化后的精度和性能够不够、并让更多人用上工具。课中还现场放了一个 agent 去检测模型能不能正常量化，失败时尝试自动修结构或版本问题——当时估计可能要较长时间，先挂在一边答疑。`[0:30:00]`–`[0:33:12]`

![Low-Bit Leaderboard](../slides/07_ppt_18.webp)

*官方课件第 18 页。地址：[huggingface.co/spaces/Intel/low_bit_open_llm_leaderboard](https://huggingface.co/spaces/Intel/low_bit_open_llm_leaderboard)。特点：Agent-driven，用户可提交模型；专门跟踪低比特 / 亚 8-bit 质量；提供免费校准设备，没有 GPU 也能量化和评测；结果连同方法、校准数据和参数一并公开。用来追踪离「无损低比特」还有多远、指导某类模型该选哪套 scheme + 方法，并接受社区投稿。提交不需要额外申请权限，有 Hugging Face 账号即可。`[0:42:01]`–`[0:42:30]`*

---

## 第 3 章 在 vLLM / vLLM-Omni 里部署 `[约 0:33:00 之后的演示与后半段]`

中间夹了一轮社群问答（见末章），然后回到端到端流程。

![端到端工作流](../slides/07_ppt_20.webp)

*官方课件第 20 页。Hugging Face 上的 BF16 模型 → AutoRound **离线量化**（页上写大约 **15 分钟 / 7B**）→ 得到量化权重 + `config.json` → `vllm serve ./checkpoint`（vLLM 或 vLLM-Omni）→ 评测精度和性能。若未达标，换 recipe 再迭代。离线量化、带评测反馈；**量化一次，随处服务**。vLLM 会从 checkpoint 元数据自动识别量化配置。*

### 例一：量化并部署一个 LLM

![LLM 快速开始](../slides/07_ppt_21.webp)

*官方课件第 21 页。命令以当时课件为准：*

```bash
pip install auto-round
auto-round \
  --model Qwen/Qwen3-8B \
  --scheme W4A16 \
  --format auto_round \
  --output_dir ./Qwen3-8B-W4A16

vllm serve ./Qwen3-8B-W4A16 \
  --dtype=bfloat16 \
  --gpu-memory-utilization 0.8 \
  --max-num-batched-tokens 8192
```

![量化调用栈示意](../slides/07_ppt_22.webp)

*官方课件第 22 页。一次真实量化的调用栈，能看到 `quantize_and_save` → `quantize_blocks` → `sign_round/quantizer.py` 里的 `quantize_block`，以及 transformer 层、CUDA 上的 autograd。用来回应「量化时是不是不必把完整权重一直放在显存里」——可以结合这份 profile 理解：它是按 block 走的。`[0:46:43]`–`[0:47:13]`*

### 例二：在 vLLM-Omni 里部署 FLUX

![FLUX 扩散模型部署](../slides/07_ppt_23.webp)

*官方课件第 23 页。*

```bash
auto-round \
  --model black-forest-labs/FLUX.1-dev \
  --scheme W4A16 \
  --batch_size 1 \
  --iters 0 \
  --dataset coco2014 \
  --output_dir FLUX.1-dev-AutoRound-w4a16
```

**注意：`--iters 0` 走的是 RTN，关闭了可学习舍入，为的是扩散校准更快。** 若更在乎精度，把 `--iters` 升到 **200**，才会打开 AutoRound 的学习舍入和截断优化。

部署与调用（课件示例）：

```bash
vllm serve FLUX.1-dev-AutoRound-w4a16 --omni --port 8091

curl -s http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role":"user","content":"a cup of coffee on the table"}],
    "extra_body": {
      "height": 1024, "width": 1024,
      "num_inference_steps": 50,
      "guidance_scale": 4.0, "seed": 42
    }
  }'
```

（画面上还用 `jq` 取出 `choices[0].message.content[0].image_url.url`。）

### 精度：Wan2.2 视频生成几乎不掉点

![Wan2.2 W4A16 评测](../slides/07_ppt_24.webp)

*官方课件第 24 页。Wan2.2 T2V-A14B / I2V-A14B，对比 BF16 与 W4A16 AutoRound。*

Text-to-Video（BF16 → W4A16）：Subject Consistency 0.9508→0.9578，Background 0.9449→0.9465，Aesthetic 0.5730→0.5980，Imaging 0.6623→0.6591，Weighted Average **0.7827→0.7904**。课件写：W4A16 在结构一致性上甚至略有提升，截断优化可能带来正则化。

Image-to-Video：Subject 0.9732→0.9741，Background 0.9704→0.9691，Aesthetic 0.6241→0.6089，Imaging 0.6833→0.6679，Weighted Average **0.8133→0.8050**。时间一致性得以保持，客观指标接近 BF16。

### 性能：FLUX 从 4 卡收到 1 卡，还能做 CFG 并行

![FLUX.1-dev 显存余量带来的吞吐](../slides/07_ppt_25.webp)

*官方课件第 25 页。W4A16 把 FLUX transformer 从 **23 GB 收到 7 GB**，从而能在 Intel XPU B60 上做架构级优化。*

- **显存：4 GPU → 1 GPU**。BF16 的 23 GB 超出单卡 B60，只能 TP=4；W4A16 的 7 GB 可以在 1 卡上放下，并留约 19% 余量。延迟上，W4A16 TP=1 / 2 / 4 相对 BF16 TP=4 约为 1.64× / 1.25× / 1.04×（越接近 1.00 越好）；显存相对 BF16 TP=4 分别少约 10%、39%、49%。
- **CFG Parallel：约 1.55–1.67 倍**。省下的显存可以空出 GPU，让两条 CFG 分支同时跑，而不是 BF16 那样串行。1024×1024 上标了 **1.55× faster**（相对延迟 0.65×）。

结论：**W4A16 的价值不只是省显存，它能解锁并行策略，端到端加速可以大于「反量化开销」直观上让人以为会损失的那部分。** 他把它当作「靠量化拿到性能收益」的典型案例。`[0:54:54]`–`[0:55:23]`

---

## 第 4 章 最佳实践、可调参数和后续计划

![最佳实践总览](../slides/07_ppt_27.webp)

*官方课件第 27 页。先看设备：它原生支持哪些 dtype、显存多大、TFLOPS（prefill 是否是瓶颈），**方案必须匹配硬件真正能加速的内核**——没有成熟内核，比特再低也不加速。*

怎么选方案：

| 你更在乎 | 更该选 |
| --- | --- |
| 省显存 | 更低比特（W4A16、W4A4、W4A8）→ 给 KV cache 留余量 |
| 精度优先 | W4A16 g64、W8A8，或 FP8 block-wise |
| 长上下文 / VLM | 在权重量化之上再做 KV cache 量化（FP8/INT8） |

Intel 硬件当时的原生低比特支持：Arc GPU B60 / B70 已上市，原生 **INT8**；Gaudi（HPU）已上市，原生 **FP8**；**CRI GPU（Crescent Island）计划 2026 H2**，原生 **MXFP4 / MXFP8**。

![重要可调参数](../slides/07_ppt_28.webp)

*官方课件第 28 页。这些配置来自他们的实验，可能随模型结构变化。*

| 模式 | batch | iterations | seq len | 校准样本 | LR | 速度 | 显存 | 精度 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **default** | 8 | 200 | 2048 | 128 | Auto | 较快 | 中 | 好 |
| **best** | 8 | 1000 | 2048 | 512 | Auto | 较慢 | 高 | 最好 |
| **light** | 8 | 50 | 2048 | 128 | 5e-3 | 更快（约 2–3×） | 中 | 略降 |
| **fast** | 4 | 200 | 512 | 128 | Auto | 最快 | 低 | 一般 |

建议：生产、精度关键用 **best**；开发迭代用 **light**；显存不够或只想快速看一眼用 **fast**；大多数情况 **default** 是平衡点。有人问 AutoRound 是不是一定比 GPTQ / AWQ 量化更慢——**要看你选哪档配置**，迭代次数多当然更慢。`[1:11:29]`–`[1:12:00]`

![后续工作与欢迎贡献](../slides/07_ppt_29.webp)

*官方课件第 29 页。算法：Rotation（Hadamard/QuaRot，开发中）、混合算法 AWQ+AutoRound（开发中）、SVDQuant（探索中）、更好的 INT2（算法扩展已有）。内核与集成：扩大 vLLM / vLLM-Omni 支持（进行中）、MoE 融合核（开发中）、SageAttention v3 的 4-bit attention（开发中）。欢迎贡献新模型支持和新算法集成。*

关于「混合 AWQ + AutoRound」：两种方法从不同角度压量化误差，他们希望把两边的手段合在一起看整体效果。`[1:12:57]`–`[1:13:27]`

![致谢与链接](../slides/07_ppt_30.webp)

*官方课件第 30 页。量化正在变成共享的服务基础设施。链接再次指向 Hugging Face Intel 模型、Leaderboard、两篇 SignRound 论文、vLLM #37979 与 Omni #1325，以及 github.com/intel/auto-round。*

---

## 现场问答里需要记下的点

- 和 NVIDIA **ModelOPT** 是不是一类？同属量化工具，都是把高精度模型做成低比特，但支持的功能和范围并不完全一样。`[0:33:43]`–`[0:34:49]`
- 怎么贡献：可以提 PR。汪志鹏建议先开 issue 对齐问题，特性则先写 RFC / 设计再讨论几天；刘意也欢迎在 GitHub 提 issue、加新模型或新算法，并愿意带新人走进这类项目。`[1:00:44]`–`[1:11:29]`
- vLLM 与 vLLM-Omni 的关系：Omni 会复用或继承大量 vLLM 代码，并主攻特殊模型（生图、生视频等）。量化模型也可以在 SGLang 加载（口播确认「那边也支持」）。`[0:39:34]`–`[0:41:02]`
- **同一份量化 checkpoint 可以在不同设备间共享**，只要该设备支持对应 scheme。不限于某一种 XPU / 视频模型；支持列表以仓库为准，课上演示里就有视频模型。`[0:41:02]`–`[0:42:00]`
- 量化后的模型可以在 **NVIDIA 和 AMD** 上用（在对应内核支持的前提下）。`[1:13:27]`–`[1:13:57]`
- 有的模型本身是 MXFP4（口播举「V4」一类，具体型号请对仓库），为什么还要再做成 W4A16？典型场景是 **A100 之类不支持 MXFP4、但支持 W4A16** 的卡。`[1:13:57]`–`[1:14:27]`
- 更低比特（听众指 2-bit）的效果：他们有详细数据，链接会放进直播回放置顶。`[1:14:28]`–`[1:14:58]`
- 量化完效果很差、想拉精度：到仓库提 issue，附复现步骤，他们会跟。`[1:08:05]`–`[1:09:04]`
- 中间有人问 RL 后训练「训崩」的技巧，那是汪志鹏按自己做 RL 的经验答的（先怀疑框架、再看 reward 突然掉下来时的数据分布和学习率），**不是 AutoRound 正文**。`[0:36:15]`–`[0:38:08]`

---

## 本期工程经验

- 先问硬件：**没有成熟内核，只把比特降下去不会变快。** 按卡的原生 dtype、显存和 TFLOPS 选方案。
- 低比特的三个误差共用一个 scale，不要只盯着「有没有 round 到最近」；AutoRound 的方法是 **把向上 / 向下和截断范围一起学**。
- 部署走离线量化：BF16 → `auto-round` → 带 `config.json` 的目录 → `vllm serve`，引擎会读元数据。7B 大约十五分钟量级，具体随 recipe 变。
- 扩散模型可以用 `--iters 0` 先快速出 RTN 结果，要精度再开到 200。
- 量化省下的显存往往比「少搬一点权重」更值钱：FLUX 的例子是 23 GB→7 GB 后从 4 卡收到 1 卡，还能做 CFG 并行，端到端加速超过反量化开销的直觉。
- 生产用 **best** recipe，迭代用 **light**，显存紧用 **fast**；不要拿 default 跟「开到 1000 iter 的 AutoRound 比 GPTQ 慢」混为一谈。
- 一份 checkpoint、多后端共享；方案要按目标卡来（例如 MXFP4 模型在 A100 上改走 W4A16）。
- 精度不对先去 Leaderboard / GitHub 对方法和校准，而不是先换框架。

## 本期重点回顾

1. 量化是带 scale 的离散映射；PTQ 只需很小的校准集，AutoRound 用可学习舍入把 PTQ 往 QAT 的精度推。
2. 算法核心是 **v ∈ [-0.5, 0.5] + 可学习 clip**，用 QDQ 和 SignSGD 按 block 迭代（默认 200 步）；V2 还加入混精和极低比特下的稳定技巧。
3. 它已经接到 vLLM / vLLM-Omni（以及 Transformers、LLM-Compressor、TorchAO），并自带 CPU / XPU 等内核；导出格式覆盖 auto_round、GPTQ、AWQ、GGUF、MLX 等。
4. 实践命令是 `auto-round --scheme W4A16` 再 `vllm serve`；FLUX 可用 `--omni`，Wan2.2 W4A16 的加权指标与 BF16 几乎持平，FLUX 在 B60 上可从 4 卡收到 1 卡并拿到约 1.55× 的 CFG 并行加速。
5. 选方案先看硬件，再在「省显存 / 保精度 / 长上下文」之间取舍；后续重点是旋转预处理、AWQ 混合、MoE 融合核和 4-bit attention。
