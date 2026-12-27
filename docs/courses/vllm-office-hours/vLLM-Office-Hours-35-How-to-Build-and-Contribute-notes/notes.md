# vLLM Office Hours #35｜How to Build and Contribute（2025-10-23）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场与场次预告、**Michael Goin** 的近两周社区更新（**InferenceMAX**、**vLLM TPU**、**Compressed Tensors**、Transformers **MoE** 后端、**DeepSeek-OCR**、**60K** GitHub stars），以及 **Daniele Trifirò** 专题：**从源码构建 vLLM**、Docker/CI、测试与 **GuideLLM** 基准、贡献流程。重点已用 **加粗** 标出。
>
> 关键课件与共享屏幕截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #35] How to Build and Contribute to vLLM - October 23, 2025** |
| 视频 | https://www.youtube.com/watch?v=RjTuvQwobbg |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 26** 集） |
| 时长 | **约 64:12**（本地 `ffprobe` **3852.52 s**） |
| 场次 / 上传 | 场次 **October 23, 2025**；频道上传约 **2025-10-24**；频道 **Red Hat** |
| 源视频分辨率 | **1920×1080**（30 fps） |
| 主持 / 更新 | **Saša Zelenović**（Principal PMM, Red Hat）；**Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Daniele Trifirò**（Sr. Software Engineer, Red Hat；读音口播提示约 **three / phi / rho**；GitHub **dtrifiro**） |
| 官方 Office Hours deck | [Google Slides](https://docs.google.com/presentation/d/14591cZNxWUrg-A5rVquyRAJW31fXModU3ZPtOM1sQj0/)（导出 PDF **15** 页 → 本笔记 **1920×1080**） |
| Daniele 详细幻灯 | https://dtrifiro.github.io/vllm-office-hours-10-2025/（Reveal.js；源为 markdown） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | vLLM Community Updates（InferenceMAX、vLLM TPU、compressed-tensors、transformers backend MoE、DeepSeek-OCR） |
| 20:25 | How to build and contribute to vLLM |

**字幕说明**：本笔记口播依据 **yt-dlp 成功拉取的 YouTube 英文自动字幕**（`en`，已转 `srt`）。专名、数字、表格以**屏幕与官方幻灯 / Daniele 页面文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/vlan m、**Daniele Trifirò**→Daniela/Daniely/Tifiro、**Saša**→Sasha、**Goin**→Going、**DeepSeek-OCR**→deep sequel CR、**GuideLLM**→GUIDEL、**InferenceMAX**→inference max 等）。

**画面说明**：Office Hours 主 deck（开场至 Michael 更新）取自官方 Google Slides 导出后统一到 **1920×1080** 的完整 16:9 帧。Daniele 专题共享屏幕取自源视频 **1920×1080** 全幅帧（右侧保留讲者摄像头条，未左右裁窄）。Dockerfile 依赖图另附官方文档原图放大版（同为 **1920×1080**），与口播讲解的是同一张图。未用结尾「Thank you / see you in two weeks」收尾页充当问答截图；本场因超时几乎没有正式 Q&A，收尾时共享画面仍停在 Daniele 的 Slack 频道页。

---

## 目录

1. [开场、嘉宾与后续场次](#1-开场嘉宾与后续场次)
2. [AMD 免费 GPU 额度](#2-amd-免费-gpu-额度)
3. [What is vLLM](#3-what-is-vllm)
4. [InferenceMAX：吞吐—交互性前沿](#4-inferencemax吞吐交互性前沿)
5. [vLLM TPU：PyTorch + JAX 统一后端](#5-vllm-tpupytorch--jax-统一后端)
6. [Compressed Tensors 正式并入 vLLM](#6-compressed-tensors-正式并入-vllm)
7. [Transformers 后端 MoE 全速支持](#7-transformers-后端-moe-全速支持)
8. [DeepSeek-OCR 与 vLLM 联发](#8-deepseek-ocr-与-vllm-联发)
9. [60K GitHub stars](#9-60k-github-stars)
10. [专题交接：How to Build and Contribute](#10-专题交接how-to-build-and-contribute)
11. [Daniele 自我介绍与 RHAIIS](#11-daniele-自我介绍与-rhaiis)
12. [vLLM 体量事实与 cloc](#12-vllm-体量事实与-cloc)
13. [从源码构建：看起来很简单](#13-从源码构建看起来很简单)
14. [配置构建：环境变量与架构列表](#14-配置构建环境变量与架构列表)
15. [本地开发、预编译 wheel、加速编译](#15-本地开发预编译-wheel加速编译)
16. [硬件加速器插件](#16-硬件加速器插件)
17. [Docker 多阶段与 CI](#17-docker-多阶段与-ci)
18. [测试、评测与 GuideLLM](#18-测试评测与-guidellm)
19. [贡献流程：signoff、pre-commit、PR 分类](#19-贡献流程signoffpre-commitpr-分类)
20. [收尾与超时说明](#20-收尾与超时说明)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本场关键链接速查](#23-本场关键链接速查)
24. [附录：本场时间线](#24-附录本场时间线)

---

## 1. 开场、嘉宾与后续场次

![标题页：Office Hours 35 与三位嘉宾](slides/01_title.webp)

**Saša** 开场：欢迎来到第 **35** 场 Office Hours。常驻的 **Michael Goin** 正在 **PyTorch Conference** 现场连线；本场专题主讲 **Daniele Trifirò** 从意大利深夜连线。

寒暄要点：

- Michael：会议很有收获，尤其看到大量 **强化学习** 开源库在用 vLLM；PyTorch 团队刚宣布 **TorchForge**（建在预训练库 **TorchTitan** 之上）。
- 现场也有 Office Hours 观众认出来。
- 社区计划 **NeurIPS（圣地亚哥，约 12 月初）** 办一次 **vLLM party**。
- Daniele 曾在 **Seoul** 大型 Meetup 讲过「如何构建与贡献 vLLM」，反响很好，因此搬到 Office Hours。

![近两周更新与后续 Office Hours](slides/02_whats_new.webp)

幻灯片左侧 **vLLM Project Update**：

- **InferenceMAX**
- **vLLM TPU**
- **Compressed Tensors** → vLLM
- **Transformers Backend MoE Support**
- **DeepSeek-OCR**

右侧 **Upcoming**：

| 日期 | 场次 |
| --- | --- |
| **TODAY** | How to build and contribute to vLLM |
| **Nov. 6** | Zurich meetup live stream |
| **Nov. 13 - special session** | A look into **InferenceMAX** benchmarking |
| **Nov. 20** | **vLLM-triton-backend**：How to get SOTA on NVIDIA and AMD with just Triton |

口播补充：原定两周后的常规 Office Hours **改期**，用 **Zurich Meetup 直播**替代（苏黎世约 **17:30**，口播换算约美东 **11:30**，活动约 **2.5** 小时）；再下一周用 SemiAnalysis 的 InferenceMAX 专场补回来。

---

## 2. AMD 免费 GPU 额度

![AMD Developer Cloud：100 小时免费额度](slides/03_amd_credits.webp)

屏幕文案：

- **AMD Developer Cloud** with **MI300X 192G HBM**
- 所有 vLLM Office Hours 参与者可领 **Free 100 hours of credit**
- 需要更多额度：在 vLLM Slack 私信 **Saša Zelenović**

现场聊天有人问「是不是 $100」——Saša 澄清：**是 100 小时，不是 100 美元**。注册入口在聊天中分享（AMD DigitalOcean 相关页面）。

---

## 3. What is vLLM

![What is vLLM：安装两行、星标曲线与生态卡](slides/04_what_is_vllm.webp)

Michael 定位：**The fastest growing de-facto standard in open source model serving**。

屏幕要点：

- 仓库：`https://github.com/vllm-project/vllm`
- 上手两行：
  ```bash
  $ uv pip install vllm --torch-backend=auto
  $ vllm serve deepseek-ai/DeepSeek-V3.1 -tp 8
  ```
- 指标卡：**Millions of Weekly Downloads** · **>1700 Contributors** · **>20 Sponsors**
- **Broad Model Support (>100 arches)**：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite
- **Wide Hardware Support**：CUDA · ROCm · Gaudi/XPU · TPU · Neuron · Ascend · CPU
- 左侧 **Star History** 曲线纵轴刻到 **60K**（与后文 60K stars 里程碑呼应）

---

## 4. InferenceMAX：吞吐—交互性前沿

![InferenceMAX：Token Throughput per GPU vs Interactivity](slides/05_inferencemax_pareto.webp)

博客：https://blog.vllm.ai/2025/10/09/blackwell-inferencemax.html

图题：**Token Throughput per GPU vs. Interactivity**  
配置条印着：**gpt-oss 120B · FP4 · 1K / 1K · Source: SemiAnalysis InferenceMAX™**

轴与图例：

- **Y 轴**：**Token Throughput per GPU (tok/s/gpu)**，刻度 **0 / 3000 / 6000 / 9000 / 12,000**
- **X 轴**：**Interactivity (tok/s/user)**，刻度 **0 / 40 / 80 / 120 / 160 / 200 / 240 / 280 / 320 / 360**
- 图例从上到下：**H100(vLLM)**（亮绿）、**H200(vLLM)**（深绿）、**H200 (TRT)**（蓝）、**B200(vLLM)**（灰）、**MI300X(vLLM)**（粉）、**MI325X(vLLM)**（红）、**MI355X(vLLM)**（深红）。这一页的蓝色系列是 **H200 (TRT)**，不是 B200
- 散点旁印的小整数是 **concurrency** 档（可见 **1、2、4、8** 等），不是 tok/s。图上没有给各个散点另印 tok/s 数值

Michael 口播要点：SemiAnalysis 的连续基准比较各软件栈在 **H100→H200→B200** 以及 **MI300X→MI325X→MI355X** 上是否真正吃满新硬件；不只是「单点 TPS」，而是整条吞吐—交互性权衡。

![P.S. vLLM 与 TRT-LLM 同场竞技](slides/06_inferencemax_trt.webp)

第二张同指标图，标题强调：**Great to see vLLM trading blows with TRT-LLM!**  
X 轴刻度 **0 / 45 / 90 / 135 / 180 / 225 / 270 / 315 / 360 / 405**。图例含 **H100**、**H200(vLLM)**、**H200 (TRT)**、**B200(vLLM)**、**B200 (TRT)**（黑）、以及 **MI300X / MI325X / MI355X**。这一页才同时画出 **B200 (TRT)**，和上一页的 **H200 (TRT)** 不是同一条。Michael：开源栈已经能和高度优化的闭源/专用栈打得有来有回——这对社区与硬件合作都是好信号。

---

## 5. vLLM TPU：PyTorch + JAX 统一后端

![vLLM TPU 博客页与 Llama3-70B 吞吐进步](slides/07_vllm_tpu.webp)

博客：https://blog.vllm.ai/2025/10/16/vllm-tpu.html

屏幕：

- 横幅 **PREVIEW**：**A New Unified Backend Supporting PyTorch and JAX on TPU**
- 文案：We completely re-architected the TPU backend to be **faster, more flexible, and extensible** for both JAX and PyTorch models
- 右栏 **UNCHANGED** vs **CHANGED**（节选）：保留 User-level APIs / Native model compatibility / HW-agnostic telemetry / Base Scheduler；重做 **XLA lowering path**、**Runner / Worker / Kernels**、**HW plugin** 等
- 左图 **Llama3-70B Throughput Progress**，副标题：**v6e-8 | BF16 | 1800 Input | 128 Output**
  - **2/18/2025**：**3.37** Reqs/s
  - **5/22/2025**：**6.1** Reqs/s
  - **8/14/2025**：**7.65** Reqs/s

口播：新后端由新的 **Torch-X** 路径驱动，不必再完全绑在传统 JAX 编译栈上；仍可用 JAX 写自定义层，但工程上更统一。

---

## 6. Compressed Tensors 正式并入 vLLM

![Compressed Tensors 加入 vLLM 生态图](slides/08_compressed_tensors.webp)

仓库：https://github.com/vllm-project/compressed-tensors

**What does it offer?**（屏幕条目）：

1. **Unified checkpoint format** across compression methods  
2. Broad compatibility：**GPTQ、AWQ、SmoothQuant、SparseGPT、FP8、NVFP4** 等  
3. Flexible formats：weight-only、weight+activation、KV-cache、attention、mixed (non-uniform)  
4. Sparsity：unstructured 与 semi-structured（如 **2:4**）  
5. 与 Hugging Face Transformers、PyTorch、vLLM 无缝集成  

流程示意：**LLM Compressor → Compressed Tensors (Packing + Bitmasks) → LLM**  
示例：`LLM(model="Meta-Llama-3.1-8B-FP8")`

Michael：压缩格式终于「毕业」进 vLLM 本体生态，量化/稀疏检查点有统一开放格式，便于生产与跨工具流转。

---

## 7. Transformers 后端 MoE 全速支持

![Harry Mellor 推文：Transformers backend MoE](slides/09_transformers_moe.webp)

屏幕引用 Hugging Face **Harry Mellor** 的说明：Transformers backend for vLLM 现已支持 **mixture-of-experts (MoE)**，并且是 **at full speed**。

安装与启动示例（屏幕）：

```bash
git clone https://github.com/huggingface/transformers.git
uv pip install ./transformers
git clone https://github.com/vllm-project/vllm.git
VLLM_USE_PRECOMPILED=1 uv pip install ./vllm
vllm serve Qwen/Qwen3-30B-A3B --model-impl transformers
```

意义：新 MoE 架构可先走 Transformers 后端跑通，再逐步吃进 vLLM 的并行与性能路径。

---

## 8. DeepSeek-OCR 与 vLLM 联发

![DeepSeek-OCR：推文、PR #27247 与 Fox 压缩图](slides/10_deepseek_ocr.webp)

仓库：https://github.com/deepseek-ai/DeepSeek-OCR  
上游 PR：**[Model] Upstream Deepseek-OCR model #27247**（屏幕：**Merged**；**29 commits**；**Conversation 13 / Checks 5 / Files changed 10**；来自 **Isotr0py:deepseek-ocr**）

推文要点（屏幕）：

- 在 vLLM 上约 **~2500 tokens/s on A100-40G**（标注 powered by `vllm==0.8.5` day-0）
- Compresses visual contexts up to **20x** while keeping **97% OCR accuracy at <10x**
- Outperforms **GOT-OCR2.0** & **MinerU2.0** on **OmniDocBench** with fewer vision tokens

右侧 **(a) Compression on Fox benchmark**（屏幕柱/线，抄录可读点）：

| Text Tokens / Page | Precision 64 vis toks | Precision 100 vis toks | Compression 64 | Compression 100 |
| --- | --- | --- | --- | --- |
| 600–700 | **96.5%** | **98.5%** | **10.5x** | **6.7x** |
| 700–800 | **93.8%** | **97.3%** | **11.8x** | **7.5x** |
| 800–900 | **83.8%** | **96.8%** | **13.2x** | **8.5x** |
| 900–1000 | **85.8%** | **96.8%** | **15.1x** | **9.7x** |
| 1000–1100 | **79.5%** | **91.5%** | **16.5x** | **10.6x** |
| 1100–1200 | **76.3%** | **89.8%** | **17.7x** | **11.3x** |
| 1200–1300 | **59.1%** | **87.1%** | **19.7x** | **12.6x** |

注意：这里的 **Precision %** 与 **Compression x** 是 OCR/压缩质量指标，**不是**推理加速比，也不是 Acceptance Rate。

Michael 口播：论文里「把文字渲染成图再喂视觉 token」可能比纯文本 tokenizer 更省 token——他本人略存疑，但结果有趣，长上下文压缩值得关注。模型已 upstream。

---

## 9. 60K GitHub stars

![vLLM hits 60K GitHub stars](slides/11_60k_stars.webp)

屏幕大字：**vLLM hits 60K GitHub stars!**  
感谢社区；**over 1700+ contributors**。右侧展示 Adopters（开源项目 / 公司 / 硬件云 / 模型厂商等 logo 墙），并提到 RL 原生支持与多样化硬件（含 repo 内支持与 **hardware plugin**）。

Michael：项目大约两年体量，**>1700** 独立贡献者已合入代码。

---

## 10. 专题交接：How to Build and Contribute

![Today's special topic 过渡页](slides/12_special_topic.webp)

![Daniele 幻灯入口链接](slides/13_daniele_slides_link.webp)

交接页给出跟读地址：

**https://dtrifiro.github.io/vllm-office-hours-10-2025/**

Daniele 在聊天贴出同一链接后开始共享屏幕。

---

## 11. Daniele 自我介绍与 RHAIIS

![About me：Pisa 与背景](slides/14_daniele_about.webp)

![Red Hat AI Inference Server 职责](slides/15_daniele_rhaiis.webp)

- 物理 / 引力波研究背景；现 **Red Hat AI Inference Server** 团队，远程 **Pisa, Italy**
- 喜欢 Python 与 FOSS；在 Red Hat 约两年，从 OpenShift AI Model Serving 转到专职 vLLM
- **RHAIIS**：A tested and verified build of vLLM  
  职责：**Building / Testing / Release engineering** → 向上游与生态贡献  
- 深潜博文：https://www.redhat.com/en/blog/red-hat-ai-inference-server-technical-deep-dive

入门建议（口播 + 幻灯）：

```bash
git clone https://github.com/vllm-project/vllm
cd vllm
```

- 文档：https://docs.vllm.ai/en/latest/  
- Issue tracker 往往已有同类问题  
- **有加速卡会很有帮助**

---

## 12. vLLM 体量事实与 cloc

![Some vLLM facts：版本与贡献者](slides/16_vllm_facts.webp)

屏幕事实：

- 当前 **v0.11.0**（released **Oct 10th**），**v0.11.1** brewing（**rc1** available）
- 大约 **每三周** 一个 release
- **1716** contributors as of today；上一 release **207** 人参与（**65** new）——相对数月前增加 **200+** 贡献者
- `git diff v0.11.0 v0.10.2 --shortstat`：
  ```text
  1162 files changed, 74424 insertions(+), 63294 deletions(-)
  ```

![cloc：Python 374544 行等](slides/17_cloc.webp)

`cloc --vcs=git`（屏幕表，v0.11.0）：

| Language | files | blank | comment | code |
| --- | --- | --- | --- | --- |
| **Python** | 1703 | 76728 | 65752 | **374544** |
| JSON | 433 | 3 | 0 | 66740 |
| **CUDA** | 138 | 5986 | 4133 | **36804** |
| Markdown | 189 | 6675 | 0 | 17871 |
| C/C++ Header | 55 | 2641 | 1605 | 13889 |
| C++ | 24 | 1264 | 728 | 7885 |
| … | … | … | … | … |
| **SUM** | **2794** | 95556 | 74361 | **535057** |

口播强调：约 **374k** 行 Python，C++/CUDA 合计近 **60k** 行——所以「装个 pip 包」背后是大型原生扩展工程。

---

## 13. 从源码构建：看起来很简单

![用 uv 构建 wheel 的最短路径](slides/19_build_easy.webp)

```bash
git clone https://github.com/vllm-project/vllm
cd vllm
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements/build.txt
export VLLM_TARGET_DEVICE=cuda
python setup.py bdist_wheel
ls dist/vllm-0.11.0-cp312-cp312-linux_x86_64.whl
```

也可：`python -m build --wheel --no-isolation` 或 `uv build --wheel --no-isolation`。  
幻灯随即反问：**Or is it?**

![What's not simple：多目标与内存](slides/18_whats_not_simple.webp)

不简单之处：

- 多目标：**NVIDIA CUDA、AMD ROCm、Google TPU、Intel HPU、CPU…**
- 不同目标不同工具链
- 硬件门槛高；编译极吃内存/CPU（**每进程数 GB**）

![简化的 setuptools Extension 示例](slides/19b_python_extension.webp)

本质：vLLM = **带 Extension 的 Python 模块**。简化 `setup.py` 用 `setuptools.Extension` 指向 `vllm.cpp` / `vllm.cu`。完整玩具例：https://github.com/dtrifiro/python-c-extension-example

![vLLM extensions：torch + cmake/ninja](slides/20_vllm_extensions.webp)

- 建立在 **torch** 之上  
- 自定义扩展走 **cmake / ninja**  
  - CUDA：**nvcc**  
  - ROCm：**hipify_torch** + **hipcc**  
  - 其他目标：视平台而定  

---

## 14. 配置构建：环境变量与架构列表

![VLLM_TARGET_DEVICE 与 MAX_JOBS](slides/21_env_vars.webp)

![TORCH_CUDA_ARCH_LIST / PYTORCH_ROCM_ARCH](slides/22_arch_list.webp)

关键环境变量（屏幕）：

```bash
export VLLM_TARGET_DEVICE="cuda"   # 或 rocm / cpu / tpu / xpu ...
```

- **`MAX_JOBS`**：❗ CUDA 约 **~4GB/job**，ROCm 约 **~1GB/job**（并行度设太高会 OOM）
- **`NVCC_THREADS=2`**：多架构 CUDA 构建时常用
- 目标架构：
  ```bash
  export TORCH_CUDA_ARCH_LIST="7.5 8.0 ..."   # 如 T4、A100
  export PYTORCH_ROCM_ARCH="gfx90a;gfx942"  # MI210X / MI300X
  ```
  架构加得越多，编译越久。

许多目标有自己的 **torch 变体**（ROCm、CPU、TPU/XLA、XPU、Neuron…），构建前要通过 index / `UV_TORCH_BACKEND` 装对版本。

---

## 15. 本地开发、预编译 wheel、加速编译

![CPU + VLLM_USE_PRECOMPILED 可编辑安装](slides/23_local_dev.webp)

```bash
export VLLM_TARGET_DEVICE=cpu UV_TORCH_BACKEND=cpu
uv pip install -r requirements/build.txt   # 必须与 TARGET_DEVICE 匹配
# 只改 Python？
export VLLM_USE_PRECOMPILED=1
export VLLM_TEST_USE_PRECOMPILED_NIGHTLY_WHEEL=1
uv pip install --no-build-isolation -e .
```

![按 commit 安装 nightly](slides/23b_nightly_commit.webp)

```bash
git checkout <ref>
export VLLM_COMMIT=$(git rev-parse HEAD)
uv pip install vllm --extra-index-url https://wheels.vllm.ai/${VLLM_COMMIT}
```

![下载指定 commit 的预编译 wheel](slides/24_precompiled_nightly.webp)

```bash
VLLM_COMMIT=$(git rev-parse HEAD~)
pip download --index-url "https://wheels.vllm.ai/${VLLM_COMMIT}" --no-deps vllm
# 例：vllm-0.11.0rc5-cp38-abi3-manylinux1_x86_64.whl
export VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION="vllm-0.11.0rc5-cp38-abi3-manylinux1_x86_64.whl"
uv pip install --no-build-isolation -e .
```

口播：用预编译二进制时，端到端可把「从零编译」压到大约 **不到一分钟** 量级去做 Python 侧改动验证（具体视机器与缓存）。

![Speeding up builds：ccache / sccache](slides/25_compiler_cache.webp)

- **ccache**、**sccache**（可接 S3/GCP/OSS 等远端）
- vLLM 构建系统**若检测到已安装会默认使用**
- 注意：`pip` build isolation 的临时目录可能导致 cache miss（相关讨论 **PR #27345**）；`python setup.py bdist_wheel/develop` 标为 deprecated

![只编需要的架构](slides/25b_build_targets.webp)

```bash
export TORCH_CUDA_ARCH_LIST="8.0"      # 只编 A100
# 或
export PYTORCH_ROCM_ARCH="gfx942"    # 只编 MI300X
# 或本地简单测试
export VLLM_TARGET_DEVICE='cpu'
```

按 git ref 安装 / 插件开发空设备：

```bash
export VLLM_TARGET_DEVICE=CPU
uv pip install --torch-backend=cpu --no-binary=vllm \
  git+https://github.com/vllm-project/vllm@v0.11.1rc1

env VLLM_TARGET_DEVICE=empty uv pip install vllm --no-binary=vllm
```

![git ref 与 empty device](slides/26_git_ref_plugins.webp)

---

## 16. 硬件加速器插件

![Current implementations 列表](slides/27_hardware_plugins.webp)

博客：https://blog.vllm.ai/2025/05/12/hardware-plugin.html  
思路：新硬件可通过 **out-of-tree plugin** 注册，而不必全部 upstream 进主仓库（相关 RFC / **#6080** Device-Agnostic）。

屏幕列出的实现：

1. **IBM Spyre** — `vllm-project/vllm-spyre`  
2. **AWS Neuron** — `vllm-project/vllm-neuron`  
3. **Intel Gaudi** — `vllm-project/vllm-gaudi`  
4. **Huawei Ascend** — `vllm-project/vllm-ascend`  
5. **Rebellions** — `rebellions-sw/vllm-rbln`  
6. **MetaX** — `MetaX-MACA/vLLM-metax`

![Platform 插件代码骨架](slides/28_plugin_code.webp)

```python
from vllm.platform import Platform, PlatformEnum  # 幻灯示例里拼写 PlaftormEnum

class MyPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name = "my device name"
    device_type = "cpu"
    # implement relevant methods
```

`setup.py` entry points：`vllm.platform_plugins` / `vllm.general_plugins`。  
细节：https://docs.vllm.ai/en/latest/design/plugin_system.html

![未展开的 torch 扩展依赖](slides/29_deps_not_covered.webp)

本场未展开、但同样链到 torch 的依赖：**FlashAttention、FlashInfer、FlashMLA、xformers**；另有 **DeepGEMM** 等重度依赖 **JIT**，运行时仍可能需要 **nvcc**。提示：**torch 版本、CUDA 版本要对齐**；并非所有架构支持全部特性。

---

## 17. Docker 多阶段与 CI

![docker/ 下多份 Dockerfile](slides/30_dockerfiles.webp)

```text
Dockerfile
Dockerfile.cpu
Dockerfile.nightly_torch
Dockerfile.ppc64le
Dockerfile.rocm
Dockerfile.rocm_base
Dockerfile.s390x
Dockerfile.tpu
Dockerfile.xpu
```

![CUDA Dockerfile 有 543 行](slides/30_docker_wc.webp)

```text
$ wc -l docker/Dockerfile
543 docker/Dockerfile
```

有文档教你从 Dockerfile 生成依赖图：`docs/contributing/dockerfile/dockerfile.md`

![共享屏幕上的 Dockerfile 阶段图 + 说明](slides/31_dockerfile_graph.webp)

![官方文档原图（同图清晰版）](slides/31b_dockerfile_graph_docs.webp)

阶段含义（口播 + 屏幕）：

| Stage | 作用 |
| --- | --- |
| **base** | 工具链（CUDA、nvcc…）与 Python 构建/运行依赖；例：从 **CUDA 12.9** NVIDIA 镜像起步 |
| **build** | 编 vLLM wheel（可开 sccache 等） |
| **vllm-base** | 安装 wheel |
| **vllm-openai\*** | 最终 REST API 镜像 |
| **test** | CI 跑测试的阶段 |

![Buildkite CI 面板示例](slides/32_buildkite_ci.webp)

![CI flaky 应对](slides/33_ci_flaky.webp)

![按 branch 过滤 Buildkite](slides/34_ci_filter.webp)

实用链接：

- https://buildkite.com/vllm/fastcheck  
- https://buildkite.com/vllm/ci  
- https://github.com/vllm-project/ci-infra  
- https://buildkite.com/docs  

发布镜像：

- `vllm/vllm-openai`、`rocm/vllm`、`vllm/vllm-tpu`（Docker Hub）  
- CI nightly：`public.ecr.aws/q9t5s3a7/vllm-ci-postmerge-repo:$ref`

![ECR nightly 拉取](slides/35_ecr_nightlies.webp)

```bash
git checkout main
ref=$(git rev-parse HEAD)
docker pull public.ecr.aws/q9t5s3a7/vllm-ci-postmerge-repo:$ref
skopeo inspect docker://public.ecr.aws/q9t5s3a7/vllm-ci-postmerge-repo
```

![Red Hat midstream：quay.io](slides/36_redhat_midstream.webp)

基于 **UBI** 的 midstream（RHAIIS 暂存区）：

- `quay.io/vllm/vllm-cuda`  
- `quay.io/vllm/vllm-rocm`  
- Coming up：`quay.io/vllm/vllm-tpu`

---

## 18. 测试、评测与 GuideLLM

![pytest --collect-only：49059 tests](slides/37_pytest_collect.webp)

```text
$ pytest --collect-only
=== 49059 tests collected, 60 errors in 96.82s ===
```

「只列出测试」就要约 **96.82 s**、近 **5 万** 条——所以不能盲目全量瞎跑。

![Buildkite test-pipeline 片段](slides/38_buildkite_tips.webp)

看 `.buildkite/test-pipeline.yaml` 决定实际跑哪些；示例：

```yaml
- label: Kernels Core Operation Test # 48min
  timeout_in_minutes: 75
  mirror_hardwares: [amdexperimental]
  source_file_dependencies:
    - csrc/
    - tests/kernels/core
  commands:
    - pytest -v -s kernels/core
```

用 `pytest -k <pattern>` 按名筛选。

![pytest-fzf 插件](slides/39_pytest_fzf.webp)

Daniele 自荐：https://github.com/dtrifiro/pytest-fzf —— 用 **fzf** 交互挑选测试。

功能测试之外还要 **评测** 与 **性能**：

![Evaluations 引入](slides/40_lm_eval.webp)

![OpenLLM Leaderboard 任务组](slides/40b_openllm_leaderboard.webp)

工具：**EleutherAI/lm-evaluation-harness**（**568** task groups、**10k+** tasks）。OpenLLM Leaderboard 组含 arc_challenge / hellaswag / truthfulqa / mmlu / winogrande / gsm8k 等 few-shot 配置。

![local-completions 接到本机 vLLM](slides/41_lm_eval_opts.webp)

可把 vLLM 起在 **localhost:8000**，用 `local-completions` + `model_args.json`（示例模型名屏幕为 `RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic`，`batch_size: 16` 等），再：

```bash
lm-eval --model local-completions --tasks mmlu \
  --model_args "$(< model_args.json)"
```

结果与 Hugging Face Model Card 对比；两边都要 **等很久**。

![GuideLLM 项目介绍](slides/42_guidellm.webp)

![GuideLLM Quick Start 命令](slides/43_guidellm_quickstart.webp)

仓库：https://github.com/vllm-project/guidellm  

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct
# 另一终端
uv venv .venv && source .venv/bin/activate
uv pip install guidellm
guidellm benchmark \
  --target=http://localhost:8000 \
  --rate-type=throughput \
  --max-requests=50 \
  --output-path=guidellm_results.json \
  --data='{"prompt_tokens":100, "output_tokens":500}'
```

`--rate-type` 支持：**synchronous、throughput、concurrent、constant、poisson、sweep**（默认 sweep）。

![现场 GuideLLM demo 终端](slides/44_guidellm_demo.webp)

Daniele 现场演示创建 venv、安装 guidellm 并跑基准。上图是 demo 开头的终端：先看到环境安装输出和一段示例文本。右侧摄像头条保留在全幅画面里。

![GuideLLM demo：终端打印 guidellm version 0.3.0.dev50，并启动 concurrent 基准](slides/44b_guidellm_version_live.webp)

随后终端执行 `guidellm --version`，打印：

```text
guidellm version: 0.3.0.dev50
```

口播说 “check out the version… this might be **0.2.0 dev**”，**屏幕打印是 0.3.0.dev50**，以屏幕为准。

接着启动的基准命令屏幕为：

```bash
guidellm benchmark --target=http://localhost:8080 --rate-type=concurrent --rate=5 --max-requests=10 --output-path=guidellm_results.json --data='{"prompt_tokens":100, "output_tokens":500}'
```

演示里的服务端口是 **8080**，前面 Quick Start 幻灯示例写的是 **8000**。随后出现实时终端 UI：`concurrent@5 (running)`，当时计数还是 **0.0 req/s**。

![GuideLLM demo：benchmark 结束，结果写入 guidellm_results.json](slides/44c_guidellm_results.webp)

结束画面配置摘要：

- **Duration: 11.4 seconds**
- **Profile: type=concurrent, strategies=['concurrent'], streams=[5]**
- **Args: max_number=10**，warmup / cooldown 为 **None**
- **Worker: type='generative_requests_worker'**，**backend_type='openai_http'**，**backend_target='http://localhost:8080'**
- 模型 **meta-llama/Llama-3.1-8B-Instruct**，**max_output_tokens: 16384**，**timeout: 300**
- **Request Loader: type='generative_request_loader'**，**data={'prompt_tokens':100, 'output_tokens':500}**

**Benchmarks Info**（行 **concurrent@5**）：

| 项 | 屏幕 |
| --- | --- |
| Start / End / Duration (s) | **16:08:22** / **16:08:32** / **10.2** |
| Requests Made（Comp / Inc / Err） | **10** / **0** / **0** |
| Prompt Tok/Req | **101.0** |
| Output Tok/Req | **500.0** |
| Prompt Tok Total | **1010** |
| Output Tok Total | **5000** |

**Benchmarks Stats**（同一行 **concurrent@5**）：

| 指标 | 屏幕 |
| --- | --- |
| Request stats：Per Second / Concurrency | **0.99** / **4.93** |
| Out Tok/sec mean | **492.5** |
| Tot Tok/sec mean | **591.0** |
| Req Latency (sec) mean / median / p99 | **5.01** / **4.99** / **5.20** |
| TTFT (ms) mean / median / p99 | **627.8** / **579.4** / **764.1** |
| ITL (ms) mean / median / p99 | **8.8** / **8.5** / **9.1** |
| TPOT (ms) mean / median / p99 | **8.8** / **8.5** / **9.1** |

随后打印 **Saving benchmarks report...**、**Benchmarks report saved to guidellm_results.json**、**Benchmarking complete.** 这些是这一次 concurrent 演示的实测表，不是跨硬件加速比。

---

## 19. 贡献流程：signoff、pre-commit、PR 分类

![Always：DCO signoff](slides/45_contributing.webp)

![pre-commit 用法](slides/46_precommit.webp)

硬性要求：

- `git commit --signoff`（**DCO** 是 required check）
- 安装并跑 **pre-commit**（格式化 / lint）：

```bash
pip install pre-commit
pre-commit install
pre-commit run --all-files
pre-commit run --from-ref=HEAD~10 --to-ref=HEAD
# git commit --no-verify  # 幻灯：don't do this 🙂
```

❗ **All checks must pass** 才能合并。

![Contributing pt2：测试与文档](slides/46b_contributing_pt2.webp)

Always：写单测/集成测；改 `docs/`；尽量小步增量。

![PR Title and Classification 完整列表](slides/47_pr_classification.webp)

| 前缀 | 含义 |
| --- | --- |
| **[Bugfix]** | 缺陷修复 |
| **[CI/Build]** | CI / 构建 |
| **[Doc]** | 文档 |
| **[Model]** | 新模型或改进（标题带模型名） |
| **[Frontend]** | OpenAI API server、LLM class 等 |
| **[Kernel]** | CUDA 或其他计算 kernel |
| **[Core]** | Engine / Scheduler 等核心逻辑 |
| **[Hardware][Vendor]** | 硬件相关（如 `[Hardware][AMD]`） |
| **[Misc]** | 其他（少用） |

文档：https://docs.vllm.ai/en/latest/contributing/index.html#pull-requests-code-reviews

![good first issue](slides/48_good_first_issue.webp)

![加入 slack.vllm.ai](slides/49_slack_join.webp)

![有用频道与 sig-\*](slides/51_session_end_overtime.webp)

推荐频道：`#questions` · `#documentation` · `#contributors` · `#pr-reviews`；以及 **`#sig-*`** Special Interest Groups。

---

## 20. 收尾与超时说明

本场到 Daniele 讲完已 **超时**。Michael 询问是否有紧急问题；无人上台后宣布结束，感谢 Daniele 对上游 **CI/Build** 质量的贡献。

**问答当时的共享画面**：仍停在 Daniele 幻灯的 **Useful channels / sig-*** 页（见上图），**不是** Office Hours deck 结尾的 Thank you 页。聊天里较早穿插的 AMD 额度问题已在第 2 节说明。

Office Hours deck 另有一页社区行动号召（本场口播未逐条展开，附此备查）：

![Get involved with the vLLM Community](slides/52_get_involved_deck.webp)

---

## 21. 工程经验

1. **先分清「装包」与「改扩展」**：多数用户 `uv pip install vllm` 即可；要改 CUDA/C++ 或贡献内核，必须面对 **cmake/ninja + 多后端工具链** 与 **每 job 数 GB** 内存。  
2. **用预编译轮子换迭代速度**：`VLLM_USE_PRECOMPILED=1` / `wheels.vllm.ai/$COMMIT` 让「只改 Python」回到秒～分钟级反馈；全量从源码编译留给真正改内核时。  
3. **MAX_JOBS 与架构列表是第一旋钮**：CUDA ~**4GB/job**、ROCm ~**1GB/job**；`TORCH_CUDA_ARCH_LIST` / `PYTORCH_ROCM_ARCH` 只留自己有的卡，编译时间可数倍下降。  
4. **ccache/sccache 默认就会用**，但 pip isolation 临时目录可能打穿缓存——优先 `--no-build-isolation` / 现代 `uv build`，少用已弃用的 `setup.py develop`。  
5. **Docker 以 stage 理解，而不是背 543 行**：`base → build → vllm-base → vllm-openai* / test`；本地复现 CI 失败时，对准 **test** stage 与 Buildkite 同名 job。  
6. **CI flaky 时先对比 main**：看 fastcheck/full CI、按 branch 过滤，再请 maintainer 重跑；不要在未确认的红叉上反复 force-push。  
7. **测试要「选跑」不是「全跑」**：`pytest --collect-only` 已显示 **49059** tests / **96.82s**；跟 `.buildkite/test-pipeline.yaml` 的 `source_file_dependencies` 与 `-k` / **pytest-fzf**。  
8. **正确性与性能分开量**：lm-eval（质量）看 Model Card；**GuideLLM** 看部署形态下的吞吐/成本；**InferenceMAX** 曲线看跨硬件软件栈。读图时认清轴标签——**Precision % / Compression x / Success Rate** 都不是「加速比」。  
9. **新硬件走 plugin**：Spyre / Neuron / Gaudi / Ascend / RBLN / MetaX 证明 OOT 注册可行；插件开发可用 `VLLM_TARGET_DEVICE=empty`。  
10. **贡献礼仪可执行**：`--signoff` + pre-commit 全绿 + 小 PR + 正确 **[Class]** 前缀 + Slack `#pr-reviews` / `#sig-*`，比「丢一个巨大 PR」更容易合入。

---

## 22. 数字核对与口播勘误

| 类型 | 口播 / ASR | 屏幕或权威写法 |
| --- | --- | --- |
| 引擎名 | VLM / vlan m / VLAN | **vLLM** |
| 主讲 | Daniela / Daniely / Tifiro | **Daniele Trifirò**（dtrifiro） |
| 主持 | Sasha Zelenovic | **Saša Zelenović** |
| Committer | Michael Going | **Michael Goin** |
| 模型 | deep sequel CR | **DeepSeek-OCR** |
| 基准项目 | inference max | **InferenceMAX** |
| 工具 | GUIDEL | **GuideLLM** |
| AMD 额度 | \$100 credit（聊天误解） | **100 hours**（屏幕 Free 100 hours） |
| 星标 | 60,000 | 屏幕 **60K** / Star History 纵轴 **60K** |
| 贡献者 | over 1,700 | 幻灯 **>1700**；Daniele 页 **1716**；上一版 **207**（**65** new） |
| 版本 diff | more than 1,000 files… | **1162** files，**74424** / **63294** |
| Python 行数 | 374,000 | cloc **374544** |
| CUDA 行数 | — | cloc **36804**（加 C++/Header 近 60k） |
| pytest collect | almost 50,000；1.5 min | **49059** tests，**60** errors，**96.82s** |
| Dockerfile | — | **543** lines；基镜像口播 **CUDA 12.9** |
| MAX_JOBS | several GBs | CUDA **~4GB/job**，ROCm **~1GB/job** |
| TPU 吞吐 | — | **3.37 / 6.1 / 7.65** Reqs/s（2/18、5/22、8/14/2025） |
| DeepSeek-OCR 吞吐 | — | 推文 **~2500 tokens/s on A100-40G** |
| Fox Precision/Compression | — | 见第 8 节表（柱顶 **96.5%/98.5%…59.1%/87.1%**；压缩至 **19.7x** 等） |
| InferenceMAX 轴 | — | Y 至 **12,000** tok/s/gpu；配置 **gpt-oss 120B · FP4 · 1K/1K** |
| 点旁小数字 | — | **concurrency**，不是 tok/s |
| Transformers 服务命令 | mode mpl（ASR） | 屏幕 **`--model-impl transformers`** |
| ECR | subtle name | `public.ecr.aws/q9t5s3a7/vllm-ci-postmerge-repo` |
| Slack | slack.vlanm.ai | **slack.vllm.ai** |
| Kernels job | — | label 注释 **# 48min**，timeout **75** |

图表点值：InferenceMAX 第一页图例的蓝色系列是 **H200 (TRT)**，不是 B200 (TRT)；第二页才有 **B200 (TRT)**。散点旁印的小整数是 concurrency，图上没有给各点另印 tok/s。Fox 图 100 vision tokens 的 Precision 柱顶依次为 **98.5% / 97.3% / 96.8% / 96.8% / 91.5% / 89.8% / 87.1%**。GuideLLM 演示终端打印 **guidellm version: 0.3.0.dev50**，口播 “this might be 0.2.0 dev” 与屏幕不一致，以屏幕为准。

---

## 23. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=RjTuvQwobbg |
| Office Hours 幻灯 | https://docs.google.com/presentation/d/14591cZNxWUrg-A5rVquyRAJW31fXModU3ZPtOM1sQj0/ |
| Daniele 幻灯站 | https://dtrifiro.github.io/vllm-office-hours-10-2025/ |
| vLLM 仓库 | https://github.com/vllm-project/vllm |
| Contributor Guide | https://github.com/vllm-project/vllm/blob/main/CONTRIBUTING.md |
| InferenceMAX 博文 | https://blog.vllm.ai/2025/10/09/blackwell-inferencemax.html |
| vLLM TPU 博文 | https://blog.vllm.ai/2025/10/16/vllm-tpu.html |
| compressed-tensors | https://github.com/vllm-project/compressed-tensors |
| DeepSeek-OCR | https://github.com/deepseek-ai/DeepSeek-OCR |
| PR #27247 | https://github.com/vllm-project/vllm/pull/27247 |
| Hardware plugin 博文 | https://blog.vllm.ai/2025/05/12/hardware-plugin.html |
| GuideLLM | https://github.com/vllm-project/guidellm |
| pytest-fzf | https://github.com/dtrifiro/pytest-fzf |
| CI infra | https://github.com/vllm-project/ci-infra |
| Dockerfile 图解 | https://github.com/vllm-project/vllm/blob/main/docs/contributing/dockerfile/dockerfile.md |
| RHAIIS 深潜 | https://www.redhat.com/en/blog/red-hat-ai-inference-server-technical-deep-dive |
| Office Hours 报名 | https://red.ht/office-hours |

---

## 24. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–04:30 | 开场；PyTorch Conf / NeurIPS；介绍 Daniele；场次预告 |
| 04:30–06:00 | AMD 100 小时额度 |
| 06:00–08:00 | What is vLLM |
| 08:00–12:00 | InferenceMAX 两页曲线 |
| 12:00–14:30 | vLLM TPU |
| 14:30–16:30 | Compressed Tensors |
| 16:30–17:30 | Transformers MoE |
| 17:30–19:20 | DeepSeek-OCR |
| 19:20–20:25 | 60K stars；交接 |
| 20:25–25:00 | Daniele 自我介绍、facts、cloc |
| 25:00–40:00 | 构建、环境变量、预编译、缓存、插件 |
| 40:00–51:00 | Docker 阶段、Buildkite、ECR、midstream |
| 51:00–59:00 | pytest、lm-eval、GuideLLM demo |
| 59:00–63:20 | 贡献：signoff、pre-commit、PR 分类、Slack |
| 63:20–64:12 | 超时收尾，几乎无正式 Q&A |

---

*字幕来源：YouTube 英文自动字幕（yt-dlp `en` → srt）。整理时专名与数字以屏幕 / 官方 PDF / Daniele 幻灯 markdown 为准。*
