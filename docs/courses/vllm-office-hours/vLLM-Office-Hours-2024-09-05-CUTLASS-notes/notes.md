# vLLM Office Hours｜Using NVIDIA CUTLASS for High-Performance Inference（2024-09-05）完整学习笔记

> **视频**：[vLLM Office Hours - Using NVIDIA CUTLASS for High-Performance Inference - September 05, 2024](https://www.youtube.com/watch?v=adA9AMu4_Kc)  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index **52**；官网归档 **#9 · Sep 5, 2024**）  
> **时长**：约 **1 小时 13 分 14 秒**（`ffprobe` 实测 **4393.96 s**）  
> **主讲**：Tyler Michael Smith（Neural Magic Technical Director / vLLM Committer，嘉宾专题）；**Michael Goin**（Neural Magic Eng. Lead / vLLM Committer，主持与 What’s New / Q&A）  
> **官方投影片**：[Google Slides](https://docs.google.com/presentation/d/184uArSlJTwuoS1SOTT8jNSUE8ojJdzHh)（导出需登录；本笔记截图取自原视频 **1920×1080** 全幅帧）  
> **同期博文（核对数字）**：[vLLM v0.6.0: 2.7x Throughput Improvement and 5x Latency Reduction](https://vllm.ai/blog/2024-09-05-perf-update)（2024-09-05）  
> **字幕来源**：YouTube **英文自动字幕**（TubeAlfred 拉取 `en` auto-generated；yt-dlp 遇 HTTP 429）。专名、数字、公式以**屏幕为准**；口播纠偏见文末「数字核对与口播勘误」。  
> **本笔记目标**：读完可跳过原视频——覆盖 CUTLASS / W8A8 动机与 roofline、epilogue fusion 与零点线性代数、Llama 3.1 FP8 端到端、`llm-compressor` 上手、v0.5.5 / **v0.6.0** 系统优化，以及全部预先提问与现场 Q&A。

---

## 目录

1. [片头与议程边界](#1-片头与议程边界)
2. [为何量化线性层：解码时间拆解](#2-为何量化线性层解码时间拆解)
3. [vLLM 中的线性层与 GEMM 维度](#3-vllm-中的线性层与-gemm-维度)
4. [为何要做 W8A8：带宽 vs 算力](#4-为何要做-w8a8带宽-vs-算力)
5. [Roofline：把同一组数字画成屋顶线](#5-roofline把同一组数字画成屋顶线)
6. [实际 serving 里 M 会取什么值](#6-实际-serving-里-m-会取什么值)
7. [CUTLASS 是什么、为何选它](#7-cutlass-是什么为何选它)
8. [GEMM 融合机会与 epilogue fusion](#8-gemm-融合机会与-epilogue-fusion)
9. [对称量化：尺度在 epilogue 里乘](#9-对称量化尺度在-epilogue-里乘)
10. [非对称量化：零点与外积](#10-非对称量化零点与外积)
11. [融合 GEMM 性能：相对 torch.scaled_mm](#11-融合-gemm-性能相对-torchscaled_mm)
12. [二进制体积：模板爆炸与 4× 节省](#12-二进制体积模板爆炸与-4-节省)
13. [端到端：Llama 3.1 FP8 与路线图](#13-端到端llama-31-fp8-与路线图)
14. [用 llm-compressor 做出 INT8 / FP8 模型](#14-用-llm-compressor-做出-int8--fp8-模型)
15. [What’s New：v0.5.5](#15-whats-newv055)
16. [What’s New：v0.6.0](#16-whats-newv060)
17. [博文深潜：2.7× 吞吐与 5× 延迟](#17-博文深潜27-吞吐与-5-延迟)
18. [Q&A 全记录](#18-qa-全记录)
19. [收尾、社区与招聘](#19-收尾社区与招聘)
20. [工程经验](#20-工程经验)
21. [数字核对与口播勘误](#21-数字核对与口播勘误)
22. [资源与链接](#22-资源与链接)
23. [附录：本场时间线](#23-附录本场时间线)

---

## 1. 片头与议程边界

![Neural Magic 开场品牌页](slides/01_title_neural_magic.webp)

片头是 Neural Magic 品牌页（口号 **The Future of AI is Open**）。本场是双周 **vLLM Open Office Hours**：嘉宾专题在前，随后 Michael 快速过完 **v0.5.5 / v0.6.0**，并以预先收集 + 现场举手问题收尾。

![议题范围：会讲与不会讲](slides/02_agenda_scope.webp)

Tyler 用一张「会 / 不会」幻灯片定边界（自称约 **14 页**、每页约一分钟，可随时放慢）：

### 本场会讲

- **动机**：在 vLLM 里做 **activation quantization**，用 **compute / data movement** 基本面解释为什么需要它  
- 用 **CUTLASS** 加速 **线性层（dense GEMM）**  
- 把量化里的 **scale** 与 **zero point** 线性代数走一遍，并落到 CUTLASS **epilogue fusion**

### 本场不会讲

- **低于 8-bit** 的超低精度量化（口播会「闪一下」W4A16 数字作对照，但主题是 **W8A8**）  
- **如何**把 LLM 量化出来（假定别人已经量化好、交给 serving）  
- CUTLASS **main loop / CuTe layout** 内核细节（Tyler 自称更像 CUTLASS **用户**）  
- **量化 Attention**（当时 vLLM 尚未真正支持；属 future work）

口播对 CUTLASS 的定义：**不是**像 cuBLAS 那样「一堆预编译 kernel 的黑盒库」，而更像可拼装的 **CUDA C++ 模板积木**，用来组装 BLAS / 线性代数运算。

---

## 2. 为何量化线性层：解码时间拆解

![线性层量化目标与 Llama-3-8B 解码拆解柱状图](slides/03_quantize_linear_layers.webp)

### 目标

- **Goal**：加速线性层——它们吃掉解码迭代的大部分时间  
- **Caveat**：上下文变长后，**Attention** 占比上升、可能主导

### 瞄准什么

| 维度 | 内容 |
| --- | --- |
| 数据类型 | **INT8**、**FP8** |
| 架构 | **Ampere**（偏 INT8）、**Hopper**（偏 FP8） |
| 粒度 | per-tensor / per-token / per-channel |
| 对称性 | **symmetric** vs **asymmetric**（有无 zero point） |

### 右侧图怎么读（口播逐步带读）

图题：**Breakdown of performance of individual decode iterations for Meta-Llama-3-8B FP16 and FP8**。横轴 batch size **1→128**，每档一对柱：**较高的是 FP16，较矮的是 FP8**。

- **粉色大块** = dense GEMM / 线性层 —— **本场只谈粉色**  
- FP16→FP8 的主要差异几乎都发生在粉色：量化真正砍掉的是线性层时间  
- **红色** ≈ Attention：batch 变大后，相对 GEMM 更「贵」（GEMM 随 batch 更高效，Attention 不那么吃这套红利）  
- **绿色** ≈ 量化相关 op：每层 Transformer 大约 **4 次**量化相关开销；口播称可用融合消掉——例如约 **2** 次可融到 **RMSNorm**，**1** 次可融到 **SiLU / Mul**，剩一次较难、需融到 Attention；团队在做基于 **`torch.compile`** 的融合以「删掉」这些成本  

**测量范围提醒**：图只含 **model execution**，不含 HTTP、分词/反分词等 server 开销。口播点题：过去几周 vLLM 在消这些开销后，**量化收益会更「跳出来」**（为后文 v0.6 系统优化埋伏笔）。

硬件分工口播：

- **Ampere**：用 **INT8**（无原生 FP8 Tensor Core）  
- **Hopper**：优先讲 **FP8**（「honestly very great」）

量化粒度速记：

- **Per-tensor**：整张激活或权重共用一组 scale（及可选 zero point）  
- **Per-token**（激活）：每个 token 一组 scale  
- **Per-channel**（权重）：每个输出通道一组 scale  
- **Symmetric / asymmetric**：有没有 zero point；非对称可对「不绕 0 的分布」多捞约 **1 bit** 精度，但实现更复杂

---

## 3. vLLM 中的线性层与 GEMM 维度

![Linear Layers in vLLM：GEMM 示意图与 Llama 3.1 8B 尺寸](slides/04_linear_layers_gemm.webp)

### 术语

- **GEMM** = General Matrix-Matrix Multiply（本场聚焦 **dense GEMM**）  
- **暂不展开 MoE**：同类因素仍适用，但 MoE 往往 **算术强度更低**（后文会懂这句话）

### Llama 3.1 8B 典型 \(N,K\)（屏幕）

| 形状 | 示例模块 |
| --- | --- |
| **4096 × 6144** | `qkv_proj` |
| **4096 × 4096** | `o_proj` |
| **4096 × 28672** | `gate_up_proj` |
| **14336 × 4096** | `down_proj` |

口播一度说「4096×26672」——**以屏幕 28672 为准**。

### 维度角色

右侧示意：\(Out = W \times X^{T}\)（屏幕 caption）：

- **\(W\)**：权重大矩阵，\(N,K\) 大且固定  
- **\(X\)**：输入激活  
- **\(M\)**：**展平后的 token 数**（一次线性层里一起处理的 token 总量）——**更小、且随负载变化**

**\(M\) 的来源不只是 decode batch**：

- Decode：batch size ↑ → \(M\) ↑  
- **Chunked prefill**：长 prompt（如 2048）切块，可与 decode 混批  
- 因而 \(M\) = 「这一步总共在处理多少 token」，不是单纯「batch size」一词

现场小停顿：有人确认听懂后继续。

---

## 4. 为何要做 W8A8：带宽 vs 算力

![W8A8 动机：H100 峰值表 + GEMM 随 M 扫描曲线](slides/05_why_w8a8_sweep.webp)

命名：**W8A8** = 8-bit weights + 8-bit activations（口播 / ASR 常糊成 “WA8A8”）。

### 三句话动机（屏幕）

1. LLM serving 是 **memory-bound** 与 **compute-bound** 迭代的混合物  
2. **仅权重量化不够**撑起算力侧加速  
3. **量化激活**才能吃到更高吞吐的 Tensor Core

### H100 SXM 理论峰值表（屏幕）

| 类型 | 峰值 |
| --- | --- |
| BFLOAT16 Tensor Core | **1,979** teraFLOPS |
| FP16 Tensor Core | **1,979** teraFLOPS |
| FP8 Tensor Core | **3,958** teraFLOPS |
| INT8 Tensor Core | **3,958** TOPS |

→ 8-bit 相对 16-bit 在这张「带 sparsity 标注风格」表上约是 **2×** 算力天花板（与后文 roofline 的「无 sparsity」数字对照见勘误节）。

### 右图：固定大权重、扫描 \(M\)

设定（屏幕）：**H100 80GB HBM3**，\(N=K=16384\)，横轴 **Flattened Number of Tokens (\(M\))**（约 1→1000，log），纵轴 **TFLOP/s**。

三条曲线（口播）：

1. **BF16 Torch MM**（蓝）：基线；小 \(M\) 低、大 \(M\) 升到约数百 TFLOP/s 量级后趋缓  
2. **Marlin W4A16**（红）：**小 \(M\)** 时往往最好——权重 4-bit，内层 **升到 16-bit 再算**，**算力不高于 BF16**，但权重流量约 **÷4**，带宽受限时很香  
3. **CUTLASS FP8A8**（黄）：小 \(M\) 略逊（权重压缩不如 4-bit）；**\(M\) 变大、算术强度变高后反超**，逼近更高算力屋顶

**结论**：weight-only 在「激活很少」时很强；serving 一旦进入更高算术强度，需要 **激活也量化** 才能吃满机器。

---

## 5. Roofline：把同一组数字画成屋顶线

![H100 Roofline：带宽斜坡与 INT8/FP8、FP16/BF16 水平屋顶](slides/06_roofline.webp)

### 三参数模型

| 参数 | 含义 | 单位 |
| --- | --- | --- |
| 算力速率 | machine peak | **TFlop/s** |
| 数据移动速率 | memory bandwidth | **TB/s** |
| **算术强度** | 算法性质 | **Flop/Byte** |

### 两个区间

- **低算术强度** → **带宽受限**  
- **高算术强度** → **算力受限**

口播给极简例子：向量运算若每元素 2 bytes、做少量 flop，强度可低到约 **0.5 Flop/Byte**；而 **GEMM** 随矩阵边长 \(N\) 增大，计算 ~\(N^3\)、数据 ~\(N^2\)，强度升高。

### 怎么读右图

- 横轴：Arithmetic Intensity；纵轴：Achieved TFLOP/s（log-log）  
- **蓝色斜线**：带宽上界（屏幕标 **3.35 TB/s**）：若机器带宽为 \(\beta\)、kernel 强度为 \(x\) Flop/Byte，则吞吐 ≤ \(\beta \cdot x\)  
- **绿色水平线**：约 **989.5 TFLOP/s** —— **FP16/BF16** compute roofline  
- **红色水平线**：约 **1979 TFLOP/s** —— **INT8/FP8** compute roofline  
- 标注：**Compression wins in the bandwidth-limited regime**；**Prefills live in the compute-limited regime**  
- 同一批测量点：BF16、Marlin/Machete **W4A16** 多停在斜坡；**CUTLASS fp8a8** 冲向更高水平屋顶  

口播强调：上一页「扫 \(M\)」与本页是 **同一组数的两种画法**——\(M\) ↑ → 强度 ↑ → 从斜坡爬到水平屋顶，故 FP8 在大 \(M\) 胜出。

### 现场插问（约 18:15）

听众问：上一页有没有 **torch.mm 的 FP8A8** 曲线？  
Tyler：本页没有；**后面有 `torch.scaled_mm` 对比**。多数 shape 上性能接近，差异在 **灵活性**（CUTLASS 更能做他们需要的 epilogue）。

---

## 6. 实际 serving 里 \(M\) 会取什么值

![Arithmetic Intensity in vLLM：ShareGPT 上每步 token 直方图](slides/07_arithmetic_intensity_m.webp)

问题：理论知道「大 \(M\) 好吃算力」，真实系统 \(M\) 分布如何？

### 影响 \(M\) 的因素（口播）

| 因素 | 效果 |
| --- | --- |
| Prefill | prompt 长 → \(M\) 大（1024 / 2048 量级常见） |
| Decode（小 batch） | 可低到 batch=1 → \(M=1\) |
| **Chunked prefill** | 把超长 prefill 切成中等块，并与 decode 混排 → 减少「极小 \(M\)」与「极大孤岛」两极 |
| **Speculative decoding** | draft 多吐、再用更大块 prefill 校验 → 推高有效 token 数 |
| **QPS / 并发** | 高 QPS → 自然更大 batch / 更大平均 \(M\) |

口播金句：小 \(M\)、带宽绑定时，**多加一点 token 几乎「免费」**——几乎不加带宽压力、却加计算；这解释了为何 speculative decoding 在该区特别香。

### 图怎么读

屏幕：**Histogram of num tokens per iteration, running ShareGPT on Llama2-7b**（分 QPS）。结论不是「永远算力绑」或「永远带宽绑」，而是 **混合物** → 既要权重压缩，也要激活量化；**只做 weight-only 不够**。

Chunked prefill 与 speculative decoding 被描述为「未来继续把算术强度往上推的工具」。

---

## 7. CUTLASS 是什么、为何选它

![What is CUTLASS：模板积木、CuTe、epilogue fusion](slides/08_what_is_cutlass.webp)

屏幕要点：

- 官方表述：**“collection of CUDA C++ template abstractions for implementing high-performance …”** 线性代数  
- **不是** cuBLAS 式即用库；用户用模块拼出特定 kernel（可另有可下载组件，但核心是源码模板）  
- **CuTe**：形式化高维 tensor → 线性内存 offset 的 layout 代数  
- 对 vLLM 激活量化：**选 CUTLASS 的杀手锏是 epilogue fusion**

右侧图示 tile / warp / `wmma::mma_sync` 等层次（本场不深挖 main loop）。

---

## 8. GEMM 融合机会与 epilogue fusion

![Opportunities for Fusion in GEMM：BLIS 分块图 + epilogue 定义](slides/09_fusion_gemm.webp)

### Fusion

把 **便宜的逐元素算子** 做到「数据已在快存储」时执行，减少往返 GPU DRAM。

### Epilogue fusion

在 **写出 GPU memory 之前**，对仍在寄存器 / 共享内存中的 **输出** 做逐元素处理。vLLM 用它处理 **scale / zero point**，并保留后续灵活性。

### 为何偏爱 epilogue（口播 + BLIS 图）

右图来自 **BLIS** CPU GEMM 文献（口播：Van Zee & Smith / Robert van de Geijn 一脉；Tyler 多年前参与过相关工作）。要点：

- 高性能 GEMM 都按 cache 容量 **分块**（沿 \(K\)、\(N\)、\(M\) 切到 L3/L2…）  
- **Epilogue**：输出仍在寄存器时做一次便宜 op → 几乎免费、且通常 **只需一次**  
- **Input fusion**（例如 pack A 进 L2 时改写）：同一块 A 可能被多次复用 → 融合工作可能 **重复做**；CUTLASS 侧口播称 **支持 epilogue fusion，不支持任意 input fusion**

---

## 9. 对称量化：尺度在 epilogue 里乘

![Epilogue Fusion - Symmetric Quantization：公式与粒度组合](slides/10_epilogue_symmetric.webp)

### 对称情形（概念）

权重 / 激活写成尺度 × 量化张量：

\[
W = S_W\,\hat W,\quad X = S_X\,\hat X
\]

则

\[
Y = S_X S_W\,(\hat X\,\hat W)
\]

- **括号内**：量化域 GEMM  
- **括号外**：对输出做逐元素乘 —— 落在 **CUTLASS epilogue**（寄存器/共享内存里乘完再写 DRAM）

### 粒度组合

屏幕展示 **per-tensor** 与 **per-token / per-channel** 等组合；口播还提到 per-tensor×per-token、甚至 per-tensor×per-channel 等变体。**\(S_W\) 等与输出的乘加都在 epilogue 完成**。

---

## 10. 非对称量化：零点与外积

![Epilogue Fusion - Zero Points：静态 per-tensor 与动态 per-token](slides/11_epilogue_zero_points.webp)

### 零点形式（口播）

非对称时激活形如（屏幕 / 口播一致的结构）：

\[
X = S_X\,(\hat X - z_X \circ J_X)
\]

- \(z_X\)：zero point  
- \(\circ\)：**Hadamard（逐元素）积**  
- \(J_X\)：全 1 向量/矩阵（广播）  

为简化，幻灯片先假设 **权重仍对称**。

展开后得到：**一次量化 GEMM + epilogue 修正项**。

### 两种实现路径

| 情况 | 做法 |
| --- | --- |
| **Static per-tensor** | 修正向量可 **预计算**，epilogue 里加进去 |
| **Dynamic per-token** | \(z_X\) 成「列」、与权重相关项成「行」→ 需要 **外积**；动态尺度也不能完全预计算 → **在 epilogue 里做外积** |

口播评价：CUTLASS 让这套「**居然就能直接跑通**」，体验很好。

---

## 11. 融合 GEMM 性能：相对 `torch.scaled_mm`

![Fused GEMM Performance：per-tensor vs per-token/channel 扫描](slides/12_fused_gemm_perf.webp)

### 要展示的重点（口播）

不是「吊打 `torch.scaled_mm`」，而是：

> vLLM CUTLASS 在 **per-token / per-channel** 相对 **per-tensor** 时，**几乎不掉速** —— 融合把额外尺度处理吃掉了。

### PyTorch 2.4 的坑

- `torch._scaled_mm` / `scaled_mm` 在 **2.4**：**尺度不能是向量**（无真正的 row-wise / 向量尺度融合）  
- 若硬做 per-token/per-channel：只能 **GEMM 后再跟两个独立逐元素乘** → 很贵  
- 口播：在无 CUDA Graph / 无 `torch.compile` 的该对比设定下，这种 fallback 端到端大约 **−25%**；线上 vLLM 有 CUDA Graph，但仍不想走这条路  
- **PyTorch 2.5** 将支持 row-wise fusion（当时「还没发布」）

图注强调：展示的是 **FP8 对称量化** 下 per-tensor 与 per-token/per-channel 的融合收益。

---

## 12. 二进制体积：模板爆炸与 4× 节省

![Epilogue Fusion - Saving Binary Size：两招省体积](slides/13_binary_size.webp)

### 约束

- PyPI wheel 体积限制；vLLM 希望内核相关体积压在约 **250MB** 量级（口播 / 屏幕）  
- C++ 模板易导致 kernel **组合爆炸**

### Kernel 组合轴（屏幕）

- 数据类型：int8 / fp8  
- Per-token vs tensor；per-channel vs tensor  
- Shape specialization 等

### 两招

1. **Custom broadcast epilogues**：用同一套代码覆盖 per-token vs tensor、per-channel vs tensor → 约 **4×** 节省  
2. **Shim**：按架构条件编译 / 关掉用不到的 invoke → 未压缩 `.so` 再省约 **~3MB** 量级（以屏幕为准）

---

## 13. 端到端：Llama 3.1 FP8 与路线图

![Llama 3.1 FP8：405B 准备度与 70B TPOT vs QPS](slides/14_llama31_fp8_e2e.webp)

### 为何 405B FP8「碰巧」顺利

口播：大量工程最初冲着 **INT8 非对称 / per-channel / per-token** 去；等 **Meta Llama 3.1 405B FP8** 到来时：

- **Day-1** 支持  
- **vLLM 里首个**真正需要 **per-token + per-channel** 的 FP8 模型  
- **首个**需要 **跳过部分层不做量化** 的模型（INT8 经验里见过类似需求）  
→ 「准备充分 / 有点运气」的组合

### 右图（屏幕）

**Llama 3.1 70B Time Per Output Token（TTFT < 5s 条件）**，横轴 QPS。口播：低 QPS 时小 \(M\)、带宽绑，**weight-only** 更占优；QPS ↑、算术强度 ↑ 后 **W8A8** 主导。终极方向口播点到 **W4A8**（两者都要）。

![Acknowledgements and Next Steps](slides/15_whats_next_cutlass.webp)

### What’s next for vLLM + CUTLASS

- 未来 **Hopper 优化的 Marlin 风格混合精度** kernel  
- **Fused GEMMs + 集合通信**（all-gather / reduce-scatter 等）；整合 **ByteDance Flux** 等亦基于 CUTLASS 的 kernel  
- **Fused MoE** CUTLASS kernel：在想，但 **尚未正式进 roadmap**

### 致谢（屏幕拼写）

Lucas Wilkinson、Varun Sundar Rabindranath、Luka Govedic 等对演示与 CUTLASS kernel 的贡献。（ASR 对姓名严重变形，**以屏幕为准**。）

---

## 14. 用 llm-compressor 做出 INT8 / FP8 模型

![llm-compressor：INT8 W8A8 与 FP8 W8A8 示例代码](slides/16_llm_compressor.webp)

Michael 接手：若要自己产带激活量化的 checkpoint，看 **`llm-compressor`**（vLLM 项目下，文档也在 vLLM docs）。

屏幕两列示意（代码以屏幕为准，下面为结构摘要）：

**INT8 W8A8**：`SmoothQuantModifier(strength=0.8)` + `GPTQModifier(scheme="W8A8", …)`，`oneshot(...)`，例：`max_seq_length=2048`，`num_calibration_samples=512`。

**FP8 W8A8**：`QuantizationModifier(scheme="FP8_DYNAMIC", targets=..., ignore=["lm_head"])` 等。

口播：weight-only 与 activation quantization 都有相对好用的接口——去 GitHub / 文档抄 recipe。

---

## 15. What’s New：v0.5.5

![What's New in vLLM v0.5.5 四象限](slides/17_whats_new_v055.webp)

Michael 快过（细节 / PR 号 **以屏幕为准**；OCR 有噪声）：

### Model Support（摘录）

- **Jamba 1.5**  
- 首个音频模型方向：**Ultravox**  
- 视觉模型持续增强（image embeddings 输入、SigLIP / LLaVA 相关等）  
- **GGUF** 加载 + tensor parallelism 进展  
- Encoder-Decoder serving / cross-attention 架构进展  
- Speculative decoding：**EAGLE** Top-1 proposer 等  

### Performance（摘录）

- **Multi-step scheduling**（#7000 等）：可提前调度多步 GPU work；单卡 8B/30B 初始约 **+20% QPS**  
  - 用法示意：`--num-scheduler-steps 8`（API server / `vllm serve` / AsyncLLMEngine）；当时正扩展到 `LLM` 类并考虑默认开启  
- FlashInfer sampling：约 **+7%** decode 吞吐  
- 减少 Python 分配：约 **+24%** 吞吐  
- ZeroMQ 解耦前端持续改进  

### Hardware / Others

- TPU、Intel CPU（multiprocessing / TP）等  
- Prefix caching 优化、`LLM.chat` 方法、embeddings in `run_batch`、`torch.compile` 自定义 op 注册等  

---

## 16. What’s New：v0.6.0

![What's New in vLLM v0.6.0 四象限](slides/18_whats_new_v060.webp)

口播：v0.6.0「昨晚/今早」刚发，是过去约一个月性能攻坚的阶段性收官；博文紧随其后。

### Performance Update（屏幕摘要）

- 相对 v0.5.3：**更快的默认路径**；建议再试 multi-step：`--num-scheduler-steps 8`  
- Multi-step 扩到 **LLMEngine**、logprobs 等（仍有缺口如 pipeline parallel 等，欢迎试并报 bug）  
- **Asynchronous output processor**：与 GPU 计算重叠构造输出结构，口播/屏幕量级约 **+12%** 吞吐  
- **FlashInfer** 后端用于 **FP8 KV cache**；speculative decoding 的 rejection sampling 等  

### Hardware Support（摘录）

- NVIDIA：H200 CUDA graph size 等  
- AMD：Triton AWQ dequant / gemm  
- Intel GPU：pipeline parallel  
- Neuron / TPU（含 GKE 单多主机、async output 等）继续加码  

### Model Support / New Features（摘录）

- **bitsandbytes** 8-bit / FP4 等更广 checkpoint  
- 新模型：Exaone、**Granite**（IBM）、**Phi-3.5-MoE** 等；Mistral native tokenizer 模式  
- 多模态：LLaVA-Next 多图、Phi-3-vision、Ultravox 多音频块、ViT TP 等  
- **OpenAI-compatible Tools API** + streaming（Hermes & Mistral）——口播感谢长期参会的 Kyle  
- `json_schema`、**chunked prefill + prefix caching 可同时开**、offline chat 多模态等  
- 与 PyTorch 协作推进端到端 **`torch.compile`**（减少 Dynamo guard 开销、profiling 跳过编译等）

口播强调：博文对比数字是在 **FP16/BF16、未开量化** 设定下仍大幅提升；叠加上文量化后还会更强。

---

## 17. 博文深潜：2.7× 吞吐与 5× 延迟

![博文数字：2.7× / 对比柱状图 + API/Engine 进程拆分](slides/19_blog_throughput.webp)

### 头条数字（描述 / 博文 / 口播一致）

在 ShareGPT（500 prompts）上相对 **v0.5.3**：

| 模型与硬件 | 吞吐 | TPOT（延迟） |
| --- | --- | --- |
| Llama 8B · **1×H100** | 约 **2.7×** | 约 **5×** 更快 |
| Llama 70B · **4×H100** | 约 **1.8×** | 约 **2×** 更快 |

博文补充：TPOT 在 **32 QPS** 测；幻灯/博文亦展示相对 SGLang / LMDeploy / TensorRT-LLM 的竞争力（细节以博文附录图为准）。

### 诊断：以前 GPU 在等 CPU

Llama 3 8B · 1×H100 profiling（博文）：

- HTTP API server ≈ **33%**  
- Scheduling / 准备输入 ≈ **29%**  
- 真正 GPU 执行 ≈ **38%**  

根因口播与博文：Python 数据结构开销大；组件同步导致 GPU 空转。

### 三大系统改动

![Multi-step scheduling 与 Asynchronous output processing 示意](slides/20_blog_multistep_async.webp)

1. **API server 与 inference engine 分进程**（PR **#6883**，Rob Shaw 等）  
   - 用 **ZMQ** 相连；避免 HTTP/JSON/tokenization 与 engine 抢同一进程的 **GIL**  

2. **Batch scheduling multiple steps ahead**（PR **#7000**）  
   - 一次调度多步，减少 CPU↔GPU 同步；吞吐↑，尤其改善 TP 场景延迟  

3. **Asynchronous output processing**（PR **#7049 / #7921 / #8050** 等）  
   - 输出后处理（解码 token、判断结束）与下一轮 GPU forward **重叠**；可能有少量「多余」GPU 工作，但换来更少空闲  

口播：读博文、翻 PR；现场已到点，但继续答疑。

---

## 18. Q&A 全记录

![预先收集问题列表](slides/21_qa_slide.webp)

下列按会议真实推进整理；ASR 姓名/专名已尽量按语境校正，不确定处标「以屏幕/提问原文为准」。

### 18.1 预先问题 / 幻灯片上的问题

**Q1–Q2：`main` 不稳定、CI flaky，是否在处理？社区能怎么帮？**  
曾阻塞 Tools API 相关 PR 约一周以上。原因包括为控 CI 成本引入的 **条件化测试**（并非每个 PR 跑全量）。正在加强 **测试负责人命名 / 问责**，失败时有明确联系人。欢迎协助修 flaky、认领测试。

**Q3：能否用你们的库训练低精度高速模型？**  
看 **`llm-compressor`**（在 vLLM 组织下）——多种 PTQ / 量化 recipe；训练感知稀疏等有历史研究与 TRL/HF Trainer 钩子，但当下主线更偏 **post-training compression**。

**Q4：用五年级水平概述能力？**  
请提问者具体化；现场未展开长篇「儿童版总览」。

**Q5：vLLM + MLflow 是否注定低效？**  
无「必然低效」结论。团队更常用 KServe / K8s 等偏裸的路径。vLLM 本质是带优化二进制的 Python 包，可在 Python 层或 OpenAI API 层封装。若不能用官方 API server，仍可基于 **AsyncLLMEngine** 自建前端（与 OpenAI server 同源后端）。

### 18.2 现场：校准数据量是否大会有害？（Justin）

- 一般：**多给校准 token 很少伤害精度**；极端域内大量 GPTQ 更新或可能过拟合该域  
- 经验法则：在预算内 **尽量多且多样** 的 token  

**校准集怎么选？**

- 偏好 **长序列**样本；过短样本在满上下文推理时吃亏（尤其 GPTQ 类改权重方法）  
- 覆盖目标域：通用模型要混 chat / 数学 / 代码 / 甚至随机 token；专用域可偏科  
- 「性价比」高的来源：公开 **高质量微调数据集**  
- Prompt **格式应匹配用法**（如 Instruct 模型要用对应 chat template；BOS / user / assistant 等分界 token 很重要）

### 18.3 Databricks Serving + MLflow PyFunc 封装

提问者组织深绑 Databricks，用 PyFunc + MLflow 注册再在 Serving Endpoint（T4/A100）上跑。  
Michael：若能定义 Python 类/函数，多半用不了原样 API server，但应尽量接到 **AsyncLLMEngine**（而非仅同步 LLM engine）。欢迎邮件继续聊：`michael@neuralmagic.com`。

### 18.4 Unsloth 打气（Daniel）

感谢 v0.6、**chunked prefill + prefix caching**、开源 **llm-compressor**。  
Michael：llm-compressor 以 PTQ 为主，也有训练感知 / sparse fine-tune 与 TRL 集成；欢迎和 Unsloth 协作加速。

### 18.5 如何调参提高吞吐？

- 尽量提高 **`gpu_memory_utilization`**，给 KV cache / 并发腾空间  
- 启用 **chunked prefill** 等，减少 prefill 打断 decode  
- 大模型（如 405B）：即使显存「够」，也可考虑 **Pipeline Parallel** 换更好的请求吞吐与 KV 空间  
- **激活量化**（INT8/FP8 Tensor Core）相对 FP16 有约 **2×** 算力潜力  

### 18.6 单卡跑多份 vLLM？

默认会假定独占 GPU 并预分配权重 + KV。可把 **`gpu_memory_utilization`** 降到如 **0.4**，同卡起两份；只要权重量得下，可继续降。

### 18.7 校准数据是否必须来自未量化模型生成？

蒸馏 / 合成数据在训练感知或稀疏再训练场景有用；对多数 **校准（只做 prefill 前向、不采样生成）**，关键是 **代表性 token 分布**，不必执着「必须是原模型生成的文本」。

### 18.8 AMD：上游 vLLM vs ROCm fork？（Steve）

- Fork 可能含 **运行时暴力调参 FP8/非量化 GEMM** 等；上游更倾向 **离线调参 + 启发式**（CUTLASS 路线），避免 serving 时长时间 grid search  
- Fork 常跟 **ROCm/PyTorch nightly**，更 blind edge、也常是厂商峰值  
- 上游因 CPU 侧优化，AMD 卡表现也会变好  
- 具体功能差距：建议直接在 **ROCm vLLM fork** 开 issue  

### 18.9 为何开始「要 chat template」？

主要来自 **Transformers** 破坏性变更（约 4.40 一带）：不再对缺失模板静默塞默认模板。  
- 无 chat template 的模型：**不要**走依赖模板的 Chat API；用 **Completions**  
- 若直接 **阻塞**加载：应开 issue——vLLM 不想挡「无模板模型」  
- GGUF metadata 里的 template：**应该**尽量运行时提取；GGUF 支持仍新（TP 等刚补），欢迎开 issue / 贡献  

### 18.10 Cerebras / Groq 类芯片会不会进 vLLM？

未见这些厂商积极推 vLLM backend；硬件极专用，难贴合 vLLM 的 **PyTorch 友好**路线。Groq / SambaNova 也不太像卖可插本地机器的 PCIe 卡。欢迎第三方贡献 backend，但「能不能买到卡」是厂商问题。

### 18.11 专题中途技术提问（回顾）

- Roofline 页：CUTLASS 接近屋顶；与 `torch.scaled_mm` 对比见第 11 节  

---

## 19. 收尾、社区与招聘

![Get Involved：贡献、反馈、活动与招聘](slides/22_get_involved.webp)

- 贡献：找 **good first issue**，或 speculative decoding / `torch.compile` 等专题  
- 反馈：Office Hours、Discord；点名缺哪块文档更有用  
- 活动（屏幕）：AI Conference SF（Sept 10–11）、Ray Summit（Sept 30–Oct 2）、NeurIPS Vancouver（Dec 9–15）  
- Neural Magic 招聘直接做 vLLM 的系统 / HPC 工程师；可邮件联系 Michael  

![Thank You：Michael Goin 与 Tyler Michael Smith](slides/23_thank_you.webp)

幻灯片在聊天中；录制约两天后上线。整场显著超时，主讲致谢听众。

---

## 20. 工程经验

1. **先分清绑在带宽还是算力**：小 \(M\) decode → weight-only（如 Marlin W4A16）常赢；prefill / 高 QPS / 混批把 \(M\) 做大后，**W8A8** 才能吃满 INT8/FP8 Tensor Core。  
2. **\(M\) 是「展平 token 数」**：chunked prefill、spec decoding、并发调度都是在调算术强度，而不只是「加卡」。  
3. **激活量化的工程难点常在 epilogue**：对称尺度好办；非对称 zero point 要预计算向量或动态外积——CUTLASS epilogue fusion 是 vLLM 选型关键理由。  
4. **不要在 2.4 的 `scaled_mm` 外再叠裸 elementwise**：向量尺度未融合时端到端可掉约四分之一；要么升 PyTorch，要么自研融合 kernel。  
5. **模板库要管住二进制体积**：自定义 broadcast epilogue + 架构 shim，才能在 PyPI 体积墙下仍覆盖 int8/fp8 × 多种粒度。  
6. **为 INT8 做的灵活粒度，会在 FP8 大模型日（405B）回报你**：per-token/per-channel、跳过部分层等能力要提前投资。  
7. **系统侧与 kernel 侧要一起看**：v0.6 证明只优化 GEMM 不够——API/engine 分进程、multi-step、async output 才能让量化收益「显现」。  
8. **校准数据：长、杂、匹配模板**；一般不怕「太多」，怕短样本与域不匹配。  
9. **单卡多实例靠降低 `gpu_memory_utilization`**；默认参数假设独占整卡。  
10. **硬件 fork 的「更快」可能绑定 nightly 与运行时调参**；上游更追求可维护启发式——选 fork 前先对齐运维与功能矩阵。

---

## 21. 数字核对与口播勘误

| 主题 | ASR / 口播易错 | 校正（屏幕 / 博文优先） |
| --- | --- | --- |
| 项目名 | VM / BLM / dlm | **vLLM** |
| 库名 | Cutless / Cutlass main Loops | **CUTLASS**；**CuTe** layouts |
| 量化记号 | WA8A8 / W A A A | **W8A8**（W8 + A8） |
| Attention | detention / etention | **attention**；量化 attention 当时未支持 |
| 模型尺寸 | 4096×26672 | 屏幕 **4096×28672**（`gate_up_proj`） |
| Marlin | Marlin W4A16 | **Marlin w4a16**（权重 4-bit，激活 16-bit 计算） |
| Roofline 峰值 | 与左表 3958 混淆 | 表：**1979 / 3958**（偏「含 sparsity」宣传档）；屋顶线水平线：**989.5 / 1979**（口播对应 BF16 vs INT8/FP8 屋顶，**以屏幕为准**） |
| 带宽 | — | 屋顶图标 **3.35 TB/s** |
| `scaled_mm` | torch.scaled mm | **`torch.scaled_mm` / `torch._scaled_mm`**；2.4 无向量尺度，2.5 将支持 |
| 体积 | — | 目标约 **\<250MB**；自定义 epilogue约 **4×**；shim约 **3MB** |
| 端到端掉速 | — | 无图/compile 时 wrap `scaled_mm` 约 **−25%** |
| v0.6 头条 | 「好几倍」 | 博文：**2.7×** 吞吐 & **5×** TPOT（8B/H100）；**1.8×** & **2×**（70B/4×H100） |
| Profiling | — | API **33%** / schedule **29%** / GPU **38%** |
| 分进程 | — | PR **#6883**，**ZMQ** |
| Multi-step | — | PR **#7000**；`--num-scheduler-steps 8`；v0.5.5 单卡约 **+20% QPS**（屏幕） |
| Async output | — | PR **#7049** 等；约 **+12%** 吞吐（屏幕） |
| 致谢姓名 | Lucas Volkenson 等 | **Lucas Wilkinson**、**Varun Sundar Rabindranath**、**Luka Govedic**（以屏幕为准） |
| ByteDance | byte dance | **ByteDance Flux** kernels（屏幕） |
| Unsloth | Unslaw / On Slot | **Unsloth** |
| 邮件 | — | `michael@neuralmagic.com` |
| 投影片 | — | `https://docs.google.com/presentation/d/184uArSlJTwuoS1SOTT8jNSUE8ojJdzHh` |

**说明**：自动字幕大量滑窗重复；笔记语义以 **幻灯片 OCR + 校正后口播 + 官方博文** 为准。Google Slides 导出本次返回 410，截图全部来自 **1920×1080** 视频全幅帧（含右上角摄像头小窗，未左右裁切）。

---

## 22. 资源与链接

- 视频：https://www.youtube.com/watch?v=adA9AMu4_Kc  
- 投影片：https://docs.google.com/presentation/d/184uArSlJTwuoS1SOTT8jNSUE8ojJdzHh  
- 官网 Office Hours 归档（#9）：https://vllm.ai/office-hours  
- 报名：https://hubs.li/Q02Y5Pbh0  
- v0.6.0 性能博文：https://vllm.ai/blog/2024-09-05-perf-update  
- 发布说明：https://github.com/vllm-project/vllm/releases/tag/v0.6.0  
- `llm-compressor`：https://github.com/vllm-project/llm-compressor  
- CUTLASS：https://github.com/NVIDIA/cutlass  
- Neural Magic：https://neuralmagic.com  

---

## 23. 附录：本场时间线

| 时间（约） | 内容 |
| --- | --- |
| 0:00–0:10 | 片头 / 过渡到 Tyler |
| 0:10–3:00 | 议程边界；CUTLASS / W8A8 范围 |
| 3:00–8:00 | 线性层时间拆解；INT8/FP8 与量化粒度 |
| 8:00–10:30 | GEMM 维度与 \(M\) |
| 10:30–14:00 | W8A8 vs Marlin W4A16 扫描曲线 |
| 14:00–22:30 | Roofline；现场问 scaled_mm |
| 22:30–25:30 | 真实 \(M\) 分布与混批工具 |
| 25:30–30:00 | CUTLASS 定义与 fusion |
| 30:00–35:30 | 对称 / 零点公式；fused 性能；二进制体积 |
| 35:30–39:00 | Llama 3.1 FP8；路线图与致谢 |
| 39:00–41:00 | llm-compressor；v0.5.5 快过 |
| 41:00–48:00 | v0.6.0 + 博文三大优化 |
| 48:00–73:14 | Q&A 与收尾（显著超时） |

---

*笔记整理自 2024-09-05 场次；实现细节随 vLLM / CUTLASS / PyTorch / llm-compressor 版本持续演进，落地前请核对当前文档与 release notes。*
