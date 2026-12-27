# vLLM Office Hours #26｜Intro to torch.compile and how it works with vLLM（2025-05-29）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Michael Goin** 对 **vLLM v0.9.0** 的双周社区更新，以及 **Richard Zou**（Meta）与 **Luka Govedič**（Red Hat）专题：**torch.compile** 是什么、为何使用、如何工作、vLLM 如何接入（默认开启、缓存、`compile_sizes`、**Piecewise CUDAGraphs**、**FlexAttention**），以及 **custom torch.compile passes**（动机、Inductor pattern-matcher、**SiLU-Mul + Quant fusion** 性能与现状），连同全部问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #26] Intro to torch.compile and how it works with vLLM** |
| 视频 | https://www.youtube.com/watch?v=xLyxc7hxCJc |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 35** 集） |
| 时长 | **49:56**（**2996 s**） |
| 场次 / 上传 | 投影片文件名约 **2025-05-29**；频道上传约 **2025-05-30**；频道 **Neural Magic**（投影片底部 **vLLM / Red Hat** 标识） |
| 源视频分辨率 | **1280×720**（交付截图整帧放大到 **1920×1080**，不裁切；右侧保留讲者摄像头条） |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Richard Zou**（Staff Software Engineer, **Meta** / PyTorch）；**Luka Govedič**（Software Engineer II, **Red Hat**） |
| 主持 / 串场 | 口播称 **Sasha**（问答交接） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/11Y0uf0rXOVc6M6gbwDdz2721m6yz1UUiX57W-HG7ty0/)（视频描述链接；本笔记主图取自源视频全幅 Meet 帧） |
| 报名 / 往期 | https://neuralmagic.com/community-office-hours/ · https://red.ht/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM 0.9.0 release highlights |
| 01:37 | Features and architectural changes |
| 09:32 | Introduction to torch.compile |
| 16:19 | vLLM integration with compiler |
| 22:04 | Custom compiler passes in vLLM |
| 32:02 | Q&A and closing remarks |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、表格以**屏幕与幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」。

**画面说明**：交付截图均为源视频完整 **16:9** 全幅帧（源 **1280×720** 整帧放大到 **1920×1080**，右侧保留讲者摄像头条）。问答配图取自讨论页与答疑现场画面。

---

## 目录

1. [开场：vLLM v0.9.0 Highlights](#1-开场vllm-v090-highlights)
2. [About vLLM 与新博客](#2-about-vllm-与新博客)
3. [v0.9.0：模型、性能与生产特性](#3-v090模型性能与生产特性)
4. [v0.9.0：Features / Hardwares](#4-v090features--hardwares)
5. [v0.9.0：Notable Changes / Security / Docs / Developer](#5-v090notable-changes--security--docs--developer)
6. [专题交接：torch.compile](#6-专题交接torchcompile)
7. [What is torch.compile](#7-what-is-torchcompile)
8. [Why use torch.compile](#8-why-use-torchcompile)
9. [How does torch.compile work（Dynamo / graph breaks）](#9-how-does-torchcompile-workdynamo--graph-breaks)
10. [Optimization highlights（fusion / matmul / CUDAGraphs）](#10-optimization-highlightsfusion--matmul--cudagraphs)
11. [vLLM 如何使用 torch.compile：默认开启与心智模型](#11-vllm-如何使用-torchcompile默认开启与心智模型)
12. [Caching：cold start / warm start](#12-cachingcold-start--warm-start)
13. [dynamic shapes、compile_sizes 与 autotuning](#13-dynamic-shapescompile_sizes-与-autotuning)
14. [Piecewise CUDAGraphs](#14-piecewise-cudagraphs)
15. [FlexAttention（coming soon）](#15-flexattentioncoming-soon)
16. [Custom passes：Why / Llama capture / SiLU-Mul+Quant](#16-custom-passeswhy--llama-capture--silu-mulquant)
17. [Custom passes：How / Perf / Status](#17-custom-passeshow--perf--status)
18. [问答](#18-问答)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)
22. [附录：本场时间线](#22-附录本场时间线)

---

## 1. 开场：vLLM v0.9.0 Highlights

![What's new in vLLM v0.9.0 — Highlights](slides/01_whats_new_highlights.webp)

录像切入即 **Michael Goin** 讲解 **What's new in vLLM v0.9.0**。幻灯抬头庆祝数字：

- **649 commits** from **143 contributors**, including **82 new contributors**

口播补充：约四周周期（原计划两周开发 + 两周测试修 bug）；平均约每周 **20** 位新贡献者。

**Highlights** 两栏要点：

**左栏**

- **vLLM has upgraded to PyTorch 2.7!**（环境依赖上的 **breaking change**）
  - 默认 wheel：由 **CUDA 12.4** 升到 **CUDA 12.8**
  - **CUDA 12.6** wheel 会放在 GitHub artifact 分发
  - CUDA 版本策略总体跟随 **PyTorch** 的 CUDA 策略
- **Enhanced NVIDIA Blackwell support**
  - 初始优化 kernel（attention + MLP）
  - Docker，或安装 **FlashInfer** nightly wheel（幻灯给出 `cu128` / `torch2.7` 路径），并设置 **`VLLM_ATTENTION_BACKEND=FLASHINFER`** 以获得更好性能
  - 升级对新 FlashInfer main 分支的支持；roadmap PR 在幻灯列出

**右栏**

- **Initial DP, EP, PD support for large scale inference**
  - **EP**：permute/unpermute MoE 优化；模块化 fused experts + **PPLX**；为 **DeepEP** 做准备的 init 重构；`ep group` + `all2all` 接口（如 **#18077**）
  - **DP**：解耦 engine 进程管理与通信
  - **PD**：**NIXL** 集成、NIXL 的 local attention 优化、多 **KV connector**
- **Migrate docs from Sphinx to MkDocs**（一长串 docs PR）

口播强调：

- PyPI 默认 PyTorch wheel 仍偏 **CUDA 12.6**；**Blackwell** 需要 **CUDA 12.8** 时要用特殊安装路径
- 推荐 **`uv`**，可用 **`--torch-backend=auto`** 按本机驱动拉对的 torch
- Blackwell 上 **FlashAttention 3** 尚不可用，强烈建议装好并启用 **FlashInfer**（口播举例 **B200**；ASR 常写成 V200）
- 文档站 **docs.vllm.ai** 已迁到 **MkDocs**，搜索更好，但仍在磨合，欢迎报文档问题

---

## 2. About vLLM 与新博客

讲解过程中画面短暂切到 **About vLLM** 与 **New vLLM blogs**（页码约 **5 / 8**），再回到 v0.9.0 正文。

![About vLLM：安装与生态数字](slides/02_about_vllm_github.webp)

- 安装：`$ uv pip install vllm --torch-backend=auto`
- 标语区：**Millions of Downloads** · **>1000 Contributors** · **>20 Sponsors**
- 模型族：Llama / Granite / Gemma / Qwen / DeepSeek / Mistral
- 后端：CUDA / ROCm / Gaudi·XPU / TPU / Neuron / CPU

![About vLLM：功能覆盖](slides/03_about_vllm_features.webp)

- **Fast and easy**：全关键模型族、SOTA 加速研究、多样硬件
- **Full coverage**：Text / Embeddings / Multimodal / Reward / Rerank；量化 **INT8 / FP8 / INT4 / FP4 / KV Cache**；**CUTLASS / Triton / torch.compile**；Chunked Prefill / Prefix Caching / Multi LoRA / Speculative Decoding / Disaggregated Prefill；Tool·Function Calling / Structured Outputs；Tensor / Pipeline / Expert / Data Parallelism

![New vLLM blogs 三篇](slides/04_new_blogs.webp)

三栏博客（标题与摘要以屏幕为准）：

1. **Announcing the llm-d community!** — 模块化、高性能、端到端 serving，把 gen AI 部署产品化
2. **LLM Semantic Router: Intelligent request routing for large language models** — 用语义理解与缓存，把请求路由到最合适的模型
3. **How to integrate vLLM inference into your macOS and iOS apps** — 用 Swift + OpenAI 兼容 API，把 vLLM 能力带进 macOS / iOS

---

## 3. v0.9.0：模型、性能与生产特性

![Model Enhancements 与 Performance / Production](slides/05_whats_new_models_perf.webp)

同样抬头 **649 / 143 / 82**。两栏：

**Model Enhancements**

- 新模型：**MiMo-7B**、**MiniMax-VL-01**、**Ovis 1.6 / 2**、**GraniteMoeHybrid 4.0**、**FalconH1\***（需从源码装开发版 transformers）、**LlamaGuard4**
- Embedding：**nomic-embed-text-v2-moe**、一类新的 **gte** 模型
- **Hybrid Memory Allocator** 大量进展（多 PR）——重构 KV cache 管理，更好服务「并非每层同一类 attention」的模型
- **DeepSeek**：更多调用进入 cuda-graph 区域；Function Call；**MTP in V1**
- **Qwen2.5-1M**：dual-chunk-flash-attn + sparse attention
- **Qwen2.5-VL**：`rotary_emb` 优化加速
- **InternVL**（Qwen2.5 backbone）支持 video inputs

**Performance, Production and Scaling**

- **Support full cuda graph in v1**
- **Pipeline Parallelism**：MultiprocExecutor、torchrun
- **Sequence parallelism** 可与 PP 组合
- **Async tensor parallelism**（via compilation pass）
- A100 上使用更小的 **`max_num_batched_tokens`**
- **Tensorizer** 支持 V1 与 LoRA（更快加载）
- 多模态：设备传输前自动 cast dtype

口播还点到：**interleaved** 注意力等仍在推进；多模态 / embedding 的 compile 支持仍在路上。

---

## 4. v0.9.0：Features / Hardwares

![Features 与 Hardwares](slides/06_whats_new_features_hw.webp)

**Features（摘录）**

- **CLI**：`deprecated=True` 等
- **Frontend**：加请求进度条、`chat_template_kwargs`、`/classify`、embedding truncation、`cached_tokens` in usage
- **LoRA**：默认本地目录 LoRA resolver plugin
- **Metrics**：KV event publishing；内存中 Prometheus metrics API
- **Quantization**：**nvidia/DeepSeek-R1-FP4**、**Quark MXFP4**、**AutoRound**、torchao `AOPerModuleConfig`、V1 GGUF 的 CUDA Graph 等
- **Reasoning**：弃用 `--enable-reasoning`
- **Spec Decode**：**EAGLE** 共享 embedding、torch.compile & cudagraph 进 EAGLE、**EAGLE3**、Medusa、累计 metrics
- **Structured Outputs**：Thinking 兼容、与 Spec Decoding 协同、Qwen3 reasoning parser、`tool_choice: required`（Xgrammar）、Structural Tag + Guidance
- **Transformers backend**：named parameters、interleaved sliding window attention

**Hardwares**

- **NVIDIA**：Blackwell FP8 blockwise GEMM 的 CUTLASS 支持
- **TPU**：Multi-LoRA、默认 max-num-batched-tokens、默认 V1 backend、top-logprobs
- **Neuron**：NeuronXDistributedInference、Spec Decode、动态 on-device sampling、Mistral、Multi-LoRA
- **AMD**：V1 上 FP8 KV；Qwen3 MoE on **MI300X** 调参；AITER biased group topk；Block-Scaled GEMM；MLA；Radeon Custom Paged Attention 等
- **Extensibility**：**PiecewiseBackend** 可插拔扩展

---

## 5. v0.9.0：Notable Changes / Security / Docs / Developer

![Notable Changes / Security / Docs / Developer Facing](slides/07_whats_new_notable_security.webp)

**Notable Changes**

- 因升到 PyTorch **2.7**，移除 **CUDA 12.4** 支持
- **`top_k`**：用 **`0`** 表示禁用（暂仍接受 **-1`**）
- **V1 Engine** 默认 **`seed=0`**：即便 `temperature > 0`，不同次 vLLM 运行也可复现同一输出；因 worker 多在独立进程，默认不改动用户进程随机状态（除非 `VLLM_USE_V1_MULTIPROCESSING=0`）

**Security**

- cache salting 防侧信道
- 修复某些边界下的 image hash collision
- 新增 **`VLLM_ALLOW_INSECURE_SERIALIZATION`**
- 迁到 **REGEX** 库，避免灾难性回溯

**Documentation**

- cu128 安装：`--torch-backend=auto`
- NVIDIA TensorRT Model Optimizer
- Qwen3 thinking 用法

**Developer Facing**

- Serving Bench 增加单轮 **MTBench**
- 降低 `vllm.multimodal` import 时间
- **ruff format** 统一格式
- Configuration / arguments 统一完成；清理 Python 3.7 式 type hint
- 提出项目 **deprecation policy**
- 扩展 torch nightly 测试

Michael 收尾：把场次交给 **Luka** 与 **Richard**。

---

## 6. 专题交接：torch.compile

![Today's Special Topic 标题页](slides/08_special_topic_title.webp)

红底标题页：

- **Today's Special Topic**
- **Intro to torch.compile and how it works with vLLM**
- **Luka Govedič** — Software Engineer II, Red Hat
- **Richard Zou** — Staff Software Engineer, Meta

**Richard** 先讲：torch.compile 是什么、为何用、如何工作、vLLM 如何用；随后 **Luka** 深挖 **custom passes**。

---

## 7. What is torch.compile

![What is torch.compile 代码示例](slides/09_what_is_torch_compile.webp)

定义（红字）：**Just-in-time compiler for PyTorch code**

示例：

```python
@torch.compile
def fn(x, y):
    a = torch.sin(x)
    b = torch.cos(y)
    return a + b

fn(x, y)
```

口播：也可编译整个 **`nn.Module`**，装饰后直接跑。

---

## 8. Why use torch.compile

![决策图：要不要手写 kernel](slides/10_why_use_decision.webp)

**Our value proposition：**

> Fast baseline performance to save **YOU** development time from tuning model performance.

决策图：

1. 是否愿花 hours/days/weeks 给特定模型写手优化 kernel？
   - **No** → **Use torch.compile**
   - **Yes** → 再问：手写是否比 torch.compile 更快？
     - **No** → **Use torch.compile**
     - **Yes** → **Great!**

![Gemma 3 推文与 TorchInductor Dashboard](slides/11_why_use_perf_examples.webp)

副标题：**Performance with the Flexibility of PyTorch**

- 左：**Omar Sanseviero** 推文——**Gemma 3** 现已支持 torch.compile；文案写 **「This means ~60% inference in @huggingface transformers in consumer GPUs after an initial warm up compilation」**；并给出 transformers 安装与代码示例链接。
- 右：**TorchInductor Performance Dashboard (default)**，区间约 **04/18/2025–04/25/2025**，CI 跑在 `pytorch/pytorch` main、commit **`78953ee122`**。表中若干模型的 Perf. speedup / Compilation 列有打印数字，例如：
  - **BERT_pytorch**：speedup **2.8846 → 2.7209**，Compilation **13 → 14**
  - **Background_Matting**：**2.0701 → 2.0586**，**12 → 13**
  - **LearningToPaint**：**1.8312 → 1.7621**，Compilation **5**
  - **Super_SloMo**：**2.2895 → 2.2535**，Compilation **24**
  - **alexnet**：**1.4615 → 1.4569**，Compilation **4**
  - **basic_gnn_edgecnn**：**1.6470 → 1.6543**，Compilation **2**
  - **basic_gnn_gcn**：**0.9969 → 1.0108**，Compilation **3**

口播核心：多数情况下不必先投入大量人工调优，就能拿到有竞争力的基线性能。

---

## 9. How does torch.compile work（Dynamo / graph breaks）

![TorchDynamo 捕获图与 guards](slides/12_how_dynamo_graph.webp)

前端 **TorchDynamo**：用自定义 Python bytecode interpreter 抓图，产出：

- 可优化的 **graph**
- 对应的 **bytecode**
- **guards**（图与字节码仍有效的条件，如 `x.shape == [64, 5]`、`x.stride`、`x.dtype` 等）

示例把 `nn.Sequential(Linear→ReLU→Linear→ReLU)` 变成直线图上的 `linear / relu / linear / relu`。

![graph break 语义](slides/13_how_graph_breaks.webp)

副标题：**Our frontend (TorchDynamo) captures 1+ straightline graphs.**

当遇到不支持的算子（例：`torch.save`）时，语义近似：

```python
def compiled_f_semantics(x):
    y = torch.compile(g, fullgraph=True)(x)
    torch.save(y, "foo.pt")
    z = torch.compile(h, fullgraph=True)(y)
    return z
```

即：在 break 两侧分别成图，中间原生执行不支持的 Python/算子。

---

## 10. Optimization highlights（fusion / matmul / CUDAGraphs）

![Pointwise + reduction fusion 与 Triton 生成](slides/14_opt_pointwise_triton.webp)

1. **Pointwise + reduction fusion**
2. **autotuning**（例如 block size 选择）

源码 `x.sin().cos() + 1` 可被生成单个 Triton kernel（幻灯示例函数名 **`triton_poi_fused_add_cos_sin_0`**，`xnumel = 1024`）。

![matmul selection and fusion](slides/15_opt_matmul_fusion.webp)

3. **matmul selection and fusion**

- `mode="max-autotune"` 时，会对给定 matmul（及 pointwise epilogue）benchmark：**(1) torch.matmul** vs **(2) triton matmul** vs **(3) cutlass matmul**（后者藏在 config 后）
- Triton 路径上，pointwise epilogue **可能被 fuse 进 matmul**

![CUDAGraphs 要点](slides/16_opt_cudagraphs.webp)

4. **CUDAGraphs**

- 捕获一串 kernel launch，以便之后低开销重放
- **只捕获 CUDA kernels，不捕获 CPU compute**
- 裸 CUDAGraphs API 难用安全；torch.compile 更安全——会在已知不支持的算子处 **split**

口播警告：若用 raw CUDAGraphs 且图中夹杂 CPU 计算，可能出现 **silent incorrectness**；compile 通过拆分规避。

---

## 11. vLLM 如何使用 torch.compile：默认开启与心智模型

![默认开启与关闭方式](slides/17_vllm_default_on.webp)

- **torch.compile is on by default with vLLM V1 engine**
- 关闭：传 **`--enforce-eager`**

CLI 示例（屏幕）：

```bash
vllm serve "Meta-Llama/meta-llama-3.2-8B"
```

Python 侧示例（屏幕截断处可见 `SamplingParams(temperature=0.8, top_p=0.95)`，`model = "meta-llama/Llama-3.2-1B"`）。

![编译器心智模型](slides/18_mental_model.webp)

副标题：**Simple mental model for compilation. We'll see how vLLM customizes it.**

```
model, example inputs  →  [frontend graph capture → backend optimizations]  →  compiled artifact
```

---

## 12. Caching：cold start / warm start

![cold / warm start 缓存路径](slides/19_caching.webp)

- Compilation **保证在开始服务请求前完成**
- 多机部署：把 cache 目录拷到各机，加快 spin-up

流程：

1. **On cold start** → Run compile → save to **`~/.cache/vllm/torch_compile_cache`**
2. **On warm start (cache dir exists)** → Load from **`~/.cache/vllm/torch_compile_cache`**

口播：vLLM 要求 serving 过程中 **不要 recompile**；冷启动做完编译与相关准备再接流量。

---

## 13. dynamic shapes、compile_sizes 与 autotuning

![dynamic batch 与 compile_sizes 说明](slides/20_dynamic_shapes.webp)

- 默认按 **dynamic batch size** 编译（同一图可用于多种 batch）
- 对具体 batch **特化** 往往更快（尤其 **batch_size=1**）
- 用 **`compile_sizes={1, 2, 4}`**（幻灯集合写法）控制还要为哪些 batch 再特化

![compile_sizes 代码示例](slides/21_compile_sizes_code.webp)

```bash
vllm serve meta-llama/Llama-3.2-1B --compilation_config "{'compile_sizes': [1, 2, 4]}"
```

```python
compilation_config = {
    "compile_sizes": [1, 2, 4],
}
llm = LLM(model=model, compilation_config=compilation_config)
```

口播：特化换来更好 kernel，代价是 **更多编译时间**；若你长期固定某些 batch，收益更明显。`compile_sizes` 会触发更积极的 **max-autotune** 类路径。

---

## 14. Piecewise CUDAGraphs

![Piecewise CUDAGraphs 流程](slides/22_piecewise_cudagraphs.webp)

- CUDAGraphs：低开销重放一串 launch
- **并非所有算子都支持**（例：**cascade attention**）

流程示意：

1. frontend capture 得到含 `foo → attention → bar` 的图
2. 在不可 cudagraph 的 **attention** 处切开
3. 两侧分别 **backend compile** → `artifact_0` / `artifact_1`
4. 运行时：`cuda_graphs` 包住可捕获段，中间原生跑 attention

这与 torch.compile「在不支持处拆分」的安全模型一致，并由 vLLM 的 piecewise 路径落地。

---

## 15. FlexAttention（coming soon）

![FlexAttention 集成预告](slides/23_flex_attention.webp)

副标题：**FlexAttention integration (coming soon)**

- 用少量 PyTorch 代码实现多种 attention 变体（**Causal / Alibi / Tanh Soft-Capping** 等）
- 变体经 **torch.compile** 降到 **fused FlashAttention** 风格 kernel
- 右图对比 **Today**（稀疏绿块）vs **FlexAttention**（几乎填满组合空间）

![FlexAttention 示例代码](slides/24_flex_examples.webp)

```python
from torch.nn.attention.flex_attention import flex_attention

# Standard bidirectional attention
output = flex_attention(query, key, value, score_mod=noop)

# Relative Position Encodings
def relative_positional(score, b, h, q_idx, kv_idx):
    return score + (q_idx - kv_idx)

output = flex_attention(query, key, value, score_mod=relative_positional)
```

口播：过去要改 FlashAttention / 手写 Triton；现在把 `score_mod` 交给编译器，生成 Triton 模板。Richard 段结束，交给 Luka。

---

## 16. Custom passes：Why / Llama capture / SiLU-Mul+Quant

![Custom passes 议程](slides/25_custom_passes_agenda.webp)

Luka 四段：**Why? / How? / Perf? / Status?**

![Why custom passes](slides/26_custom_passes_why.webp)

**Performance/simplicity tradeoff**

- 模型定义要 declarative / expressive——作者关心 **what** 不是 **how**
- 用户要极致性能
- 用 **torch.compile!** 同时满足两端：先抓成线性图，再优化

**Why do we need custom passes?**

- 涉及 **custom kernels** 的图变换
- Inductor **尚无** 或不含的额外优化

![LLaMa model capture example](slides/27_llama_capture.webp)

- 模型定义可读 config、含控制流与抽象（`@support_torch_compile` 的 Llama 结构：Attention / MLP / RMSNorm…）
- traced graph 可去掉 CPU 开销并 fuse，生成高效代码
- 追问：**What if custom kernels are involved?**

![SiLU-Mul + Quant fusion](slides/28_silumul_quant_fusion.webp)

- **SiLU-Mul**（橙）：激活
- **Quantize**（绿）：量化 Linear 入口
- **Eager 下若不破坏抽象就无法 fuse**
- compile 后可见分离的 `silu_and_mul`、`static_scaled_fp8_quant`、`cutlass_scaled_mm` 等 `auto_functionalized` 调用——需要 **custom pass** 再写成融合 pattern

---

## 17. Custom passes：How / Perf / Status

![Inductor pattern-matcher](slides/29_custom_passes_how.webp)

- 用 **Inductor pattern-matcher** 做 **match-and-replace**
- pattern / replacement 用 **fake tensors** trace，得到 **fx.Graph**
- 幻灯示意：橙+绿两段 ops 被替换成黄色融合 op（涉及 `scaled_fp8_quant` 等 custom ops）

![Perf：8xMI300 上 ~1%–8%](slides/30_custom_passes_perf.webp)

幻灯印刷要点：

- **Setup: 8xMI300, meta-llama/Llama-3.1-405B-Instruct-FP8, TP=8**
- **~1%-8% improvement in throughput** — close to maximum (**~8%**)
- **Torch-based implementation excellent as of torch==2.7**

两张图：

- 左：**Throughput (tokens/s)**，纵轴约 **0.00–2,500.00**；图例 **default / custom / fusion**；横轴 batch：**4 / 10 / 16 / 64 / 128**
- 右：**Fusion throughput speedup**，基线虚线 **1.00**，纵轴约 **0.80–1.20**，横轴同样 **4 / 10 / 16 / 64 / 128**

口播：即便理想情况下融合空间也大约 **8%** 量级，因此实测接近上限的提升已经很好；到 **torch 2.7**，纯 torch 路线已经很强。

![Status：已有 pass 与接入方式](slides/31_custom_passes_status.webp)

**Existing passes in vLLM**

- **RMSNorm + Quant fusion**（**#9138**, **#10906**）
- **SiluMul + Quant fusion**（**#10867**）
- **Sequence Parallelism**（**#16155** — community contribution）
- **No-op Elimination & Fix Functionalization** — complementary graph opts

**Coming soon**

- **Attention + Quant fusion**（**#16756**）

**Ways to add custom passes**

- 加到 **PostGradPassManager**
- `-O {'inductor_passes':{'post_grad_custom_post_pass':<pass>}}`
- `LLM(compilation_config=...)`（同上配置）

口播：可在不改 vLLM 源码的情况下，对 FX 图做自定义变换（插自定义 kernel、改结构等）。

---

## 18. 问答

![Let's have a discussion](slides/32_discussion.webp)

讨论页提示：Questions / Feedback / Feature requests / How are you using vLLM / How can we make office hours better。

### 18.1 编译产物有多大？能否跨机共享？

提问（Ford Shaper）：artifact 相对模型权重有多大？共享存储挂载做 warm start 是否测过？

**Richard**：

- **不序列化模型权重**（权重仍来自原模型）
- 序列化的是中间图，体量大致跟「模型源码规模」同阶
- 还会存 **Triton kernels** 及其编译产物（**cubins**）——这部分可能到 **megabytes**，取决于编了多少 kernel
- 跨机 / 共享存储拷贝 cache：**测过，能工作**；比权重小，但仍取决于你有多少存储

![问答现场：autotuning](slides/34_qa_autotune.webp)

### 18.2 Autotuning：每次 launch 都做吗？compile-time 还是 runtime？

提问（Sangita）：是否每次 kernel launch 都 autotune？

**Richard**：

- 两类：有的在 **compile-time**，有的在 **runtime**
- **Compile-time**：按输入 shape 生成 dummy inputs，跑一轮选最好 kernel；除非 **recompile**，否则不再 tune
- **Runtime**：该 kernel **第一次**跑时用真实输入 tune；另有 **autotuning cache** 记住最佳选择

vLLM 行为（更正后口径）：

- **Cold start 的 model bring-up / warmup** 会跑 sample inputs——autotune 发生在这里
- **正式 serving 阶段：不再 compile、不再 autotune**

跟进：输入 batch / seqlen 一直变怎么办？

- 默认按「你给的第一组尺寸」去 tune，未必对所有尺寸最优
- 可用更静态 / 特化的 shape（如 `compile_sizes`）换更快 kernel，代价是编译更久

### 18.3 如何判断算子 compute-bound vs memory-bound？

提问（Pratik）：有没有启发式？

**Michael**：希望有；甚至想用于 speculative decoding 等场景——给定 n tokens 的 forward，大概算密还是带宽密。torch.compile / 图级 **FLOP count** 可能是基础设施。

**Richard**：关掉 compile 时可用 **`torch.utils` 里的 FLOP counter**（context manager）统计 FLOPs。

**Luka**（面向全场的通俗版）：

- **Arithmetic intensity** = 计算 / 访存；越高通常越好（同样算量更少吃带宽）
- 新硬件常见：**FLOPs 能力 ≫ 内存带宽**
- 经验：纯 **elementwise** 常偏 **memory-bound**；**attention / GEMM** 在形状合适时常更 **compute-bound**；若 matmul 一侧极瘦甚至是向量，又会回到带宽侧
- 最终仍要 **测量**，不能只靠猜

Michael：这些启发式也可能改进 vLLM 默认值（例如默认 chunked prefill size）。

![问答现场：算术强度讨论](slides/35_qa_arithmetic.webp)

### 18.4 Inductor 是否「只靠模板」？如何看生成代码？

提问：Inductor 的候选 kernel / codegen 是否主要取决于预置模板？

**Richard**：

- **大部分性能不来自模板**
- 模板更多用于 attention 等「把一串 ops pattern-match 成 attention」
- 主收益来自 **fusion**：pointwise（及 reduction）调度 + codegen，直接生成 **Triton**

现场反馈：有人发现 compile 的 fusion 甚至好过手写「全融合 Triton」；如何细查？

- 环境变量 **`TORCH_LOGS=output_code`**（口播：`torch logs equals output code`）可 dump Inductor 产出的 Triton，便于对照
- 有人观察到与 **计算/通信重叠** 相关的行为；Richard 表示自己也仍在学 streams 相关细节

![问答现场：Inductor / fusion](slides/36_qa_inductor.webp)

### 18.5 matmul 后的 elementwise：默认 fuse 吗？

**Michael → Richard**：elementwise fuse 进 matmul，还是 cuBLAS matmul + 后续单独 elementwise？

**Richard**：

- **默认**（无特殊 search / 且 vLLM 默认路径）：常常是 **cuBLAS matmul + 随后单独的 elementwise**——因为 fuse **不总是赚**
- 打开 torch.compile 的 **max-autotune**，或通过 vLLM **`compile_sizes`** 触发更积极路径：会比较 **CUTLASS matmul + epilogue** vs **Triton matmul（pointwise 融进 kernel）**，再选更快者

文档：PyTorch 团队 roadmap 上要更好写清 Inductor 行为，让用户知道 compile 后大概会看到什么。

### 18.6 为什么有的模型作者还不想 / 还没开 compile？

提问（Chris）：compile 主要是一次性启动成本，为何有人 disallow？

**Luka / Michael**：

- 多半不是「明确拒绝」，而是历史模型定义早于 compile，需要加 **`@support_torch_compile`** 等适配；很多模型只是 **还没做**
- 即便模型声明支持，用户仍可用 **`--enforce-eager`** 关掉
- decorator 要检测 batch 维并设 dynamic 等，**不是所有模型结构都自动适配**（多模态等更复杂）
- 实践：**VLM** 上 vision encoder 往往不跑 compile / cudagraph，而在 **language backbone** 上跑——那里才是算力与带宽大头
- 给尚未支持的模型加 compile，适合当 **good first issue**

![问答现场：模型作者与多模态](slides/37_qa_model_authors.webp)

### 18.7 会不会更多用 CUTLASS codegen？

提问：torch.compile 是否规划更多 CUTLASS codegen / fused CUTLASS？

**Richard**：**是的，在看。** 现在 Inductor config 里已有 **CUTLASS + 相关 fusion** 选项（具体名字记不清，可在 inductor config 搜）。Michael 提到 **MXFP** 等格式与 **Python CuTe DSL** 方向也相关。

### 18.8 收尾

![Get involved with the vLLM Community](slides/33_get_involved.webp)

- 贡献 / 评论 PR / RFC / good first issue
- 给 Office Hours 反馈
- 加入 **vLLM Developer Slack**
- Red Hat 在招 vLLM 工程师
- Luka 补充：可找他 / Richard / Michael；另有 **`sig-torch.compile`** Slack 频道
- 下一场约在 **June**

---

## 19. 工程经验

1. **先拿 compile 基线，再决定是否手写 kernel**  
   决策图很实用：只有当你确认手写更快，才值得投入 days/weeks。多数服务场景，torch.compile 的「够快基线」性价比更高。

2. **V1 默认开 compile；要排障先 `--enforce-eager`**  
   对比 eager vs compile 是定位数值 / 性能 / 启动问题的最快开关。

3. **把编译挡在服务流量之前，并复用 cache**  
   冷启动写到 **`~/.cache/vllm/torch_compile_cache`**；多机复制该目录可显著缩短 warm start。产物主要是图 + Triton/cubin，不是权重，但仍是 MB 级，共享存储要预留空间。

4. **dynamic 图通用，特化图更快**  
   默认 dynamic batch 省编译次数；对稳定出现的 batch（尤其 **1**）用 **`compile_sizes=[1,2,4]`** 换更好 kernel，接受更长编译。

5. **CUDAGraphs 只覆盖 GPU launch**  
   夹杂 CPU 计算时，宁可像 vLLM piecewise 那样切开，也不要用 raw API 硬包整图，以免 silent wrong。

6. **自定义融合用 Inductor pattern-matcher，而不是改模型可读性**  
   SiLU-Mul 与 Quant 在 eager 抽象下难融合；FX 上 match-replace 可在不毁掉模型定义的前提下拿 **~1%–8%**（本场 **8×MI300 / 405B-FP8 / TP=8**）吞吐。

7. **Autotune 发生在 bring-up，不在稳态 serving**  
   调优预期应放在冷启动 / warmup；线上抖动若像「又在编译」，先查是否触发了 recompile。

8. **看 Inductor 产出用 `TORCH_LOGS=output_code`**  
   比较「手写融合 Triton」与「编译融合」时，先把生成的 kernel 摊开，再谈算术强度与是否该 fuse epilogue。

9. **多模态优先保证 language backbone 的 compile**  
   Vision encoder 未 compile 不一定是缺陷；先覆盖算力主路径，再按 ROI 扩展。

10. **自定义 pass 可不改 vLLM 源码接入**  
    `PostGradPassManager` / `-O inductor_passes...` / `LLM(compilation_config=...)` 三条路径适合实验性融合与内核替换；有问题可去 **`sig-torch.compile`**。

---

## 20. 数字核对与口播勘误

| 主题 | 屏幕 / 权威文案 | 口播或 ASR 常见偏差 |
| --- | --- | --- |
| 贡献统计 | **649** commits，**143** contributors，**82** new | 口播约「over 600 / 140 / 82」；ASR 常把 vLLM 听成 VLM/BLM |
| PyTorch / CUDA | **PyTorch 2.7**；默认 **CUDA 12.8**；artifact **12.6**；移除 **12.4** | 「升级到 2.7.0」「Blackwell 需要 12.8」与屏幕一致 |
| FlashInfer / GPU | 设 **`VLLM_ATTENTION_BACKEND=FLASHINFER`**；面向 Blackwell | ASR：**V200** → 应为 **B200**；**flash tension** → FlashAttention / FlashInfer |
| Gemma 推文 | 屏幕文案含 **~60% inference** … after warm up compilation | 口语强调「更快」；以屏幕推文截图用语为准 |
| Inductor 表 | 日期 **04/18/2025–04/25/2025**，commit **78953ee122**；表内 speedup 如 BERT **2.8846→2.7209** 等 | 口播未逐行读数 |
| Cache 路径 | **`~/.cache/vllm/torch_compile_cache`** | 一致 |
| compile_sizes | **`[1, 2, 4]`** | 口播「compile sizes」 |
| Custom pass 性能 | Setup **8xMI300**，**Llama-3.1-405B-Instruct-FP8**，**TP=8**；吞吐改进 **~1%–8%**，上限约 **~8%**；**torch==2.7** | 幻灯印刷为 **~1%-8%**（勿与减号混淆） |
| 已有 PR | **#9138 #10906 #10867 #16155**；coming **#16756** | 一致 |
| 人名 | **Luka Govedič**、**Richard Zou**、**Michael Goin** | ASR：Luca/Luca、Goen/Going、Ranger 等 |
| 术语 | **TorchDynamo / Inductor / CUDAGraphs / FlexAttention / Piecewise** | ASR：Social Mile→Dynamo、Trident→Triton、codraphs→CUDAGraphs、Torcho→torchao、cutless→CUTLASS |
| 下一场 | 口播 **June** | — |

---

## 21. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=xLyxc7hxCJc |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 投影片（描述链接） | https://docs.google.com/presentation/d/11Y0uf0rXOVc6M6gbwDdz2721m6yz1UUiX57W-HG7ty0/ |
| vLLM | https://github.com/vllm-project/vllm |
| 文档 | https://docs.vllm.ai |
| 报名 | https://neuralmagic.com/community-office-hours/ · https://red.ht/office-hours |
| RMSNorm+Quant | https://github.com/vllm-project/vllm/pull/9138 · https://github.com/vllm-project/vllm/pull/10906 |
| SiluMul+Quant | https://github.com/vllm-project/vllm/pull/10867 |
| Sequence Parallelism pass | https://github.com/vllm-project/vllm/pull/16155 |
| Attention+Quant（coming） | https://github.com/vllm-project/vllm/pull/16756 |

---

## 22. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:37 | v0.9.0 Highlights：649/143/82、PyTorch 2.7、CUDA 12.8、Blackwell、DP/EP/PD、MkDocs |
| 01:37–09:32 | 模型 / 性能 / Features / Hardwares / Notable / Security / Developer；About 与 blogs 穿插 |
| 09:32–16:19 | Richard：what / why / Dynamo / graph breaks / fusion / matmul / CUDAGraphs |
| 16:19–22:04 | vLLM 集成：默认开启、心智模型、cache、`compile_sizes`、piecewise CUDAGraphs、FlexAttention |
| 22:04–32:02 | Luka：custom passes Why/How/Perf/Status（含 8×MI300 ~1%–8%） |
| 32:02–48:30 | 问答：artifact 大小、autotune、算术强度、Inductor、epilogue fusion、模型支持、CUTLASS |
| 48:30–49:56 | 社区参与、`sig-torch.compile`、June 再见 |

---

*笔记完*
