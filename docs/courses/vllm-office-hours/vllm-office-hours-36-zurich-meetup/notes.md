# vLLM Office Hours #36｜Zürich vLLM Meetup Live（2025-11-06）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——欧洲首场官方 **vLLM Meetup**（苏黎世，IBM 场地），与 **Office Hours #36** 同场直播。议程覆盖：**Michael Goin** 的 vLLM 项目更新、**Eldar Kurtić + Dan Alistarh** 的初阶→高阶量化、**Mistral AI** 的推理模型训练（Magistral）与生产 **P/D 分离服务**、**Thomas Parnell（IBM）** 的 Hybrid 模型一等公民支持、**Tyler Michael Smith** 的 **llm-d** 分布式推理。重点已用 **加粗** 标出。
>
> 关键课件与讲解画面截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #36] LIVE from Zürich vLLM Meetup - November 6, 2025** |
| 视频 | https://www.youtube.com/watch?v=6m6ZE6yVEDI |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 25** 集） |
| 时长 | **约 2:18:03**（`ffprobe` **8282.80 s**；源片 **1280×720** 抽取后统一放大为笔记用 **1920×1080**；官方 deck 页本为 **960×540 pts**） |
| 上传日期 | **2025-11-07**（YouTube `upload_date` **20251107**；场次标题 **November 6, 2025**） |
| 频道 | **Red Hat** |
| 地点 | **IBM Switzerland**（苏黎世）；主办/赞助 **Red Hat / IBM / Mistral AI** |
| 开场主持 | **Saša Zelenović**（Red Hat AI）；IBM 欢迎 **Philip**（CTO, IBM Switzerland）；现场组织致谢 **Sara** |
| 讲者 | **Michael Goin**（Lead vLLM Maintainer & Principal Engineer, Red Hat AI）· **Eldar Kurtić**（Principal Research Scientist, Red Hat AI）· **Dan Alistarh**（Professor, ISTA & Researcher, Red Hat AI）· **Julien Denize / Patrick von Platen**（Mistral AI）· **Mickaël Seznec / Mathis Felardos**（Mistral AI）· **Thomas Parnell**（vLLM Committer & Principal Research Scientist, IBM）· **Tyler Michael Smith**（Lead vLLM Maintainer & Chief Architect - Inference Engineering, Red Hat AI） |
| 官方投影片 | [Google Slides：Zurich vLLM Meetup](https://docs.google.com/presentation/d/1UC9PTLCHYXQpOmJDSFg6Sljra3iVXzc09DeEI7dnxMc/edit?usp=sharing)（导出 PDF **156** 页，**960×540** → 本笔记 **1920×1080**） |
| Luma / 往期 | https://luma.com/0gls27kb · https://red.ht/office-hours · https://vllm.ai/events |
| 会后问卷 | https://red.ht/zurich-vllm-meetup-survey |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome & Opening Remarks |
| 04:05 | Intro to vLLM + Project Update |
| 28:17 | Beginner → Advanced Quantization in vLLM |
| 59:15 | Mistral AI & vLLM: Training Reasoning Models |
| 1:13:09 | Mistral AI & vLLM Part 2: P/D Disaggregated Serving in Production with vLLM |
| 1:32:05 | Hybrid Models as First-Class Citizens in vLLM |
| 1:54:43 | Distributed Inference with vLLM & llm-d |

**字幕说明**：本笔记口播以 **YouTube 英文自动字幕**（`yt-dlp` → `subs/en.en.srt`，再去重为 `subs/en_clean.txt`）为主。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」（如 **vLLM**→VLM/BLM、**Saša**→Sasha Zelanovich、**Goin**→Goen、**Eldar Kurtić**→Aldar Cortage、**Mistral**→Mistro、**NIXL**→nixel、**llm-d**→LLMD、**Magistral**→Magis/Majestra、**Kimi K2**→Kimmy K2 等）。不确定处标 **「以屏幕为准」**。

**画面说明**：Meetup 合集 deck 取自官方 Google Slides 导出后放大的 **1920×1080** 完整 16:9 帧。动画递进页只保留**最终完整页**。直播画面（含右侧摄像头条）来自源视频全幅帧放大到 **1920×1080**，**不裁掉右侧摄像头条**。分节过渡空页、重复议程、用 Thank you 凑问答的截图不加。

**范围**：仅本集 Office Hours **#36 / Zürich Meetup**。

---

## 目录

1. [开场：欧洲首场 Meetup、赞助与议程](#1-开场欧洲首场-meetup赞助与议程)
2. [Michael：为什么是开源与 vLLM](#2-michael为什么是开源与-vllm)
3. [Michael：上手 API、生态、硬件与模型](#3-michael上手-api生态硬件与模型)
4. [Michael：RL / Agents、准确率、性能与前沿工程](#4-michaelrl--agents准确率性能与前沿工程)
5. [Eldar：量化入门与「无损」神话](#5-eldar量化入门与无损神话)
6. [Eldar：W8A8 / W4A16 部署选择](#6-eldarw8a8--w4a16-部署选择)
7. [Dan：W4A4 前沿、NVFP4 / MXFP4、MR-GPTQ、QuTLASS](#7-danw4a4-前沿nvfp4--mxfp4mr-gptqqutlass)
8. [Mistral：用 vLLM 训练推理模型（Magistral）](#8-mistral用-vllm-训练推理模型magistral)
9. [Mistral：生产环境 P/D 分离服务](#9-mistral生产环境-pd-分离服务)
10. [Thomas：Hybrid 模型成为 V1 一等公民](#10-thomashybrid-模型成为-v1-一等公民)
11. [Tyler：llm-d 分布式推理与 Well-lit Paths](#11-tylerllm-d-分布式推理与-well-lit-paths)
12. [收束、问卷与 Demo 页](#12-收束问卷与-demo-页)
13. [工程经验](#13-工程经验)
14. [数字核对与口播勘误](#14-数字核对与口播勘误)
15. [本场关键链接速查](#15-本场关键链接速查)
16. [附录：本场时间线](#16-附录本场时间线)

---

## 1. 开场：欧洲首场 Meetup、赞助与议程

![Zürich vLLM Meetup 标题页](slides/01_title.webp)

![现场开场画面](slides/123_live_welcome.webp)

**Saša Zelenović** 确认已经直播：自我介绍在 Red Hat AI；今年大约组织了 **第 20** 场 Meetup，看到人到场「特别开心」。强调 Red Hat 是 vLLM 的**主要商业贡献方**——口播约 **25%** 贡献来自 Red Hat，约 **10** 名 core committer 在岗，「all in on vLLM」。

本场「几个第一」：

- **欧洲首场官方 vLLM Meetup**（苏黎世）
- **中国以外首次直播**；口播对比：上周六中国 WeChat 直播约 **41,000** 人在线——「我们破不了这个数，但希望至少有 41 人」

致谢：**现场观众与社区**、**Mistral** 赞助、**IBM** 场地与组织；点名 IBM 侧 **Sara** 把现场全部跑通。随后请 IBM Switzerland CTO **Philip** 致辞：欢迎欧洲首场在 IBM 苏黎世举办。

![议程页](slides/02_agenda.webp)

![议程口播现场](slides/124_live_agenda_talk.webp)

屏幕议程（当地时间，**以本页为准**）：

| 时间 | 内容 | 讲者 |
| --- | --- | --- |
| 5:30 PM | Welcome & Opening Remarks | Saša / Philip |
| 5:40 PM | Intro to vLLM and Project Update | **Michael Goin** |
| 6:00 PM | From Beginner to Advanced Quantization in vLLM | **Eldar Kurtić**, **Dan Alistarh** |
| 6:30 PM | Training Mistral Reasoning Models using vLLM | **Patrick von Platen**, **Julien Denize** |
| 6:45 PM | P/D Disaggregated Serving in Production with vLLM | **Mickaël Seznec**, **Mathis Felardos** |
| 7:00 PM | Hybrid Models as First-Class Citizens in vLLM | **Thomas Parnell** |
| 7:20 PM | Distributed Inference with vLLM and llm-d | **Tyler Michael Smith** |
| 7:50 PM | Q&A / Food / Drinks / Networking | — |

Saša 预告会后 **3 题短问卷**；议程「技术含量会很高」：量化、Mistral×vLLM、Hybrid 一等公民、**llm-d**（vLLM 之上的编排层）。

---

## 2. Michael：为什么是开源与 vLLM

![Opening Remarks / Michael](slides/03_michael_opening.webp)

**Michael Goin**（GitHub **mgoin**）：Lead Maintainer；Red Hat Inference Engineering **Principal Engineer**；自 **2023 年末**起全职做 vLLM。本段目标：快速讲清 vLLM 是什么、最近在做什么，以及为什么这个空间值得投入。

![Vision / Mission](slides/04_vision_mission.webp)

Red Hat 视角：**未来的 AI 必须是 Open**——开源、开模型、开基础设施、开 serving；使命是把开源 LLM + vLLM 带给全球企业。

![ChatGPT 2022](slides/05_chatgpt_2022.webp)

转折点：**2022 年 11 月 ChatGPT** 唤醒世界对生成式 AI 的认知。当时闭源体验远好于开源；但「相信开源精神」的人看到开源模型质量一路追上。口播当日例子：**Kimi K2 Thinking**——约 **1T** 参数开源模型，在 Humanity’s Last Exam 与 agentic coding 上可与 **GPT-5 / Claude Sonnet 4.5** 竞争（口播表述；专名以屏幕/当日发布为准）。

![开源模型时间线](slides/06_power_of_open_timeline.webp)

![Headlines](slides/07_power_of_open_headlines.webp)

屏幕「Power of open」时间线从 **2023 Jan**（几乎无可用 OSS 模型）走到 **2025**（DeepSeek-R1、gpt-oss 等）。Headlines 页要点（**以屏幕为准**）：

- **Llama**：2024 约 **6.5 亿**下载；约 **85,000** 衍生模型；**1B–405B** 规格；多语言/多模态/移动
- **R1**：首个质量对齐 OpenAI o1 量级的开源推理模型；**1–70B** 蒸馏版；「全球市场骚动？」

结论口播：**模型在商品化** → 企业有大量可选目标。

![开源优势](slides/08_open_advantages.webp)

四大优势：**Cost**（自建、按任务难度选 1B–1000B）、**Customization**（任务微调提准降本）、**Control**（模型生命周期不被上游静默改；无 rate limit / API 宕机）、**Security**（数据不出自己的边界）。

![vLLM = Linux of GenAI Inference](slides/09_vllm_linux.webp)

定位：vLLM 是连接 **模型**（Llama / Qwen / DeepSeek / Gemma / Mistral / Molmo / Phi / Nemotron / Granite…）与 **加速器**（GPU / Instinct / TPU / Neuron / Gaudi / Spyre…）以及部署形态（物理/虚拟/私有云/公有云/边缘）之间的**关键软件抽象层**——「GenAI Inference 的 Linux」。

---

## 3. Michael：上手 API、生态、硬件与模型

![Why vLLM 标题](slides/10_why_vllm_title.webp)

![vLLM’s Goal](slides/11_vllm_goal.webp)

目标一句话：**Build the fastest and easiest-to-use open-source LLM inference & serving engine**。

![安装与生态](slides/12_ecosystem_install.webp)

上手两行（屏幕）：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.1
```

强调：vLLM = **模型 + 加速器 + 框架** 的生态，而不只是一个二进制。

![LLM class](slides/13_api_llm.webp)

**离线批推理**：`from vllm import LLM` —— Python 接口，适合批处理/评测脚本。

![OpenAI-compatible server](slides/14_api_openai.webp)

**在线服务**：FastAPI 的 OpenAI 兼容服务器——应用侧几乎不用改客户端即可切换。

![vLLM ❤ PyTorch](slides/15_pytorch_love.webp)

![Foundation](slides/16_pytorch_foundation.webp)

![PyTorch + vLLM](slides/17_pytorch_vllm.webp)

深度绑定：**torch.compile**、**flexattention**；加入 **PyTorch Foundation**，用基金会资源支撑 **CI 与 benchmarks**。口播：与 PyTorch 团队共开、相信这是 ML 框架的未来。

![Adoption](slides/18_adoption.webp)

屏幕社区量级（**以屏幕为准**）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **60K+** |
| 7×24 在跑 GPU | **500K++** |
| Slack 成员 | **9K**（slack.vllm.ai） |
| 每月 PR | **800+** |
| 贡献者 | **1700+** |
| 主要贡献组织 | Red Hat、Meta、Anyscale、Hugging Face 等 **50+** major contributors |

![硬件](slides/19_hardware.webp)

![模型广度](slides/20_models.webp)

![视觉模型](slides/21_vision_models.webp)

**Diverse Hardware Support**：NVIDIA GPU 之外还有 AMD Instinct、TPU、Neuron、Gaudi、Spyre、MetaX 等插件生态。**Broad Model Support**：宣称支持 **100++** 常见自回归架构（GPT-OSS、Llama、Qwen…），并强调 **SOTA 视觉/多模态**。

![Transformers backend](slides/22_transformers_backend.webp)

**Transformers backend**：模型还不在 vLLM 原生列表时，可走 Transformers 实现——「先能跑，再优化」。流程：在 Transformers 写实现 → vLLM 加载。

![并行形态](slides/23_parallelism.webp)

屏幕并列：**TP / PP / Mixed / EP / DP**——同一引擎覆盖稠密与 MoE、单机到多机。

---

## 4. Michael：RL / Agents、准确率、性能与前沿工程

![Native RL](slides/24_rl_native.webp)

**Native Support for Reinforcement Learning**：把训练侧 generator 直接建在 vLLM 上（后文 Mistral Magistral 会展开）。口播：不只是「训练完再推理」，推理引擎本身要进 RL 闭环。

![Responses API](slides/25_agents_responses.webp)

![Claude Messages API](slides/26_claude_messages.webp)

Agents 方向：

- **Stateful `/v1/responses` API**：配合 **GPT-OSS** 等与 OpenAI Responses 生态对齐，让同一套 agent 应用可迁到自托管 vLLM
- **`/v1/messages` API**：原生对接 **Claude Code** 风格客户端；屏幕写 **Contribution welcome!**

![Accuracy](slides/27_accuracy.webp)

![Performance / CI](slides/28_performance_ci.webp)

**Prioritizes Accuracy**：模型支持要及时、正确、可复现评测。**Prioritizes Performance**：每个 commit 跑海量测试；屏幕写 CI 花费 **>100k$ / month**；公开看板：https://hud.pytorch.org/benchmark/llms?repoName=vllm-project%2Fvllm

![torch.compile](slides/29_torch_compile.webp)

**torch.compile 🤝 vLLM**：自动 kernel 生成 → 更快迭代、自动融合、跨硬件可移植。

![Hybrid Allocator](slides/30_hybrid_allocator.webp)

长上下文常采用 **hybrid architecture**（full attention 与 sliding window / linear / sparse attention 交错）——需要 **Hybrid Allocator**（后文 Thomas 专场展开）。

![KV Connector](slides/31_kv_connector.webp)

![Decode Context Parallel](slides/32_decode_context_parallel.webp)

![Flexible CUDAGraphs](slides/33_flexible_cudagraphs.webp)

**KV Connector**：与 Hybrid KV Cache 协作的灵活接口，对接 **NIXL** 等做跨实例 KV 传输（P/D 分离基础）。另有 **Decode Context Parallel**、**Flexible CUDAGraphs**（设计文档：https://docs.vllm.ai/en/latest/design/cuda_graphs.html）。

![Model Bash](slides/34_model_bash.webp)

**Model Bash**：把自定义 op「拆开」，在 model forward 里找融合机会；屏幕邀请加入 Slack **`#sig-model-bash`**。口播举例 DeepSeek-R1 某一 transformer block 的 annotated profile：标出 matmul / 其它算子耗时，社区据此贡献 kernel。

![Recap](slides/35_vllm_recap.webp)

收束五条：**及时准确优化的模型支持**、**广硬件覆盖**、**灵活 API（含 RL）**、**与 PyTorch 共研**、**前沿创新清单**（Fused MoE Modular Kernel、torch.compile、Hybrid memory、KV connectors、细粒度 CUDAGraphs、激进算子融合、大规模生产分布式推理…）。交接给 **Eldar**。

---

## 5. Eldar：量化入门与「无损」神话

![Quantization 标题](slides/36_quant_title.webp)

![量化交接现场](slides/125_live_quant_handoff.webp)

**Eldar Kurtić**（Principal Research Scientist, Red Hat AI）：量化 = 用更少 bit 表示 **权重和/或激活**，从而压缩模型。用「高斯分布上的 FP32 连续值 → INT4 离散桶」直觉说明：相邻权重可能落入同一桶 → **量化噪声**；整个研究问题是如何管理噪声、避免「压坏」模型。

核心 takeaway 之一：**Not all quantized models are created equal**——量化超参/校准流程千差万别；质量差时先查「怎么造的」，不要直接否定量化本身。社区一度因大量未校准「野量化」模型产生怀疑。

![Lossless takeaways 完整页](slides/37_lossless_takeaways.webp)

![Give Me BF16 论文页](slides/38_give_me_bf16_paper.webp)

屏幕引用推文 **「Give me bf16 or give me death」**，以及 Arena-Hard-Auto 上 Llama 3.1 405B 的对比（**以屏幕 OCR 为准**）：

| 变体 | Score | 95% CI |
| --- | --- | --- |
| **bf16** | **69.2** | (-2.3, 2.5) |
| **turbo** | **62.5** | (-2.1, 2.0) |
| **fp8** | **64.1** | (-2.2, 2.9) |

对应论文：**Accuracy-Performance Trade-Offs in LLM Quantization**（Kurtic, Marques, Pandit, Kurtz, Alistarh）https://arxiv.org/pdf/2411.02355 ——宣称跨 Open-LLM Leaderboard v1/v2、reasoning、long context、arena-hard、coding、multimodal 等 **>1M** 次评测。

![Reasoning 量化柱状图](slides/39_reasoning_quant_chart.webp)

评测定义（屏幕）：**Reasoning performance** = AIME24、MATH-500、GPQA-Diamond 的平均 **pass@1**；模型 = **DeepSeek-R1-Distill-{Llama, Qwen}**。图例四色：**BF16**（灰）、**FP W8A8**（蓝）、**INT W8A8**（绿）、**INT W4A16**（黄）。右上角标注框写着 **65.8 vs 74.3 / 73.1 / 72.8**，箭头指向 Qwen-7B 的灰色 BF16 柱，以及 Qwen-14B 的三根量化柱。黑色横幅原文：**2. Larger quantized is always better than smaller unquantized.**

柱顶印出的数字（图例顺序 BF16 / FP W8A8 / INT W8A8 / INT W4A16）：

| 模型 | BF16 | FP W8A8 | INT W8A8 | INT W4A16 |
| --- | --- | --- | --- | --- |
| Llama-8B | 柱顶被黑色横幅挡住 | 同左 | 同左 | 同左 |
| Llama-70B | **76.2** | **76.5** | **76.0** | **75.0** |
| Qwen-1.5B | **50.0** | **50.2** | **48.5** | **46.8** |
| Qwen-7B | **65.8** | **65.7** | **66.3** | 柱顶被黑色横幅挡住 |
| Qwen-14B | **73.6** | **74.3** | **73.1** | **72.8** |
| Qwen-32B | **76.3** | **75.6** | **76.0** | **75.9** |


---

## 6. Eldar：W8A8 / W4A16 部署选择

![W8A8 > W4A16](slides/40_w8a8_gt_w4a16.webp)

场景：**Llama-3.1-8B-Instruct，1×A6000，Docstring Generation**；曲线 **BF16 / W8A8-INT / W4A16-INT**，横轴 **Queries per second**。屏幕动画结论先打出：**W8A8 > W4A16**（吞吐/延迟权衡上，激活也量化的 W8A8 往往更能吃满算力）。

![BF16 > W4A16 + 部署心法](slides/41_bf16_gt_w4a16_deploy.webp)

最终完整页三条心法（屏幕）：

1. **BF16 > W4A16**（在该负载下 BF16 仍可更高 QPS 区段占优——取决于是否算力/带宽瓶颈）
2. **W8A8 > W4A16**
3. **No golden bullets, understand your deployment**——没有万能配方，要理解自己的部署是 **compute-bound** 还是 **memory-bound**

![工具链链接](slides/42_how_to_quantize_links.webp)

落地链接（屏幕）：

- 怎么量化 → **LLM Compressor** https://github.com/vllm-project/llm-compressor
- 怎么压测 → **GuideLLM** https://github.com/vllm-project/guidellm
- 高质量量化模型 → https://huggingface.co/RedHatAI
- Next → **Speculators** https://github.com/vllm-project/speculators ；新 FP4 → **QuTLASS** https://github.com/IST-DASLab/qutlass

交接 **Dan Alistarh** 讲「再往下压到 4-bit weights **and** activations」。

---

## 7. Dan：W4A4 前沿、NVFP4 / MXFP4、MR-GPTQ、QuTLASS

![FP8/INT8 near-lossless](slides/43_fp8_near_lossless.webp)

Dan：研究结论先铺垫——**FP8/INT8 的 weights+activations 已经接近无损**；真正难的是再往 **4-bit** 走。

![Frontier W4A4](slides/44_frontier_w4a4.webp)

![INT4 极限](slides/45_limits_int4.webp)

**Weights-AND-Activations in 4 Bits** 的关键：乘法可以在更低精度完成。思路：用缩放/置换/旋转矩阵 \(R\)，把 \(WX^\top\) 换成 \(Q(WR)\,Q(R^{-1}X^\top)\) 一类形式，让操作数更好量化。技术谱系（屏幕）：SmoothQuant / BASE-Q；QuaRot / …；SpinQuant / FlatQuant；Atom / QUIK 等。口播：INT4 网格有极限——「如果换格式呢？」

![Microscaling NVFP4 & MXFP4](slides/46_microscaling_nvfp_mxfp.webp)

**NVFP4 / MXFP4** 要点（屏幕）：

1. **不同量化网格**：靠近 0 更密、大值间隙更大 → 对 outlier 更友好
2. **Microscaling**：小组（**NVFP 组大小 16**，**MXFP 组大小 32**）；scale 本身也量化（NVFP **E4M3**，MXFP **E8M0**）；NVFP4 还保留 **1/16 outliers 用 FP8**
3. **硬件算力**：相对 FP16，屏幕写 **B200 上 4×**、**B300 上 6×**

![W4A4 统一精度表](slides/47_microscaling_table.webp)

**Llama-3.1-8B-Instruct W4A4** 统一表（屏幕 Findings；数字以 OCR/屏幕为准）：

| 结论编号 | 内容 |
| --- | --- |
| 1 | **没有格式真正无损**：即便高级技巧仍掉约 **4–5%** |
| 2 | **NVFP4 最好**；**INT4 次之**；**MXFP4 很差（terrible）** |
| 3 | **旋转（HT）帮不上 NVFP4**，但对 INT4 / MXFP4 帮助大 |
| 4 | SmoothQuant、GPTQ 有一定帮助 |

表头列含 **MMLU-CoT / GSM8k / HellaSwag / WinoGrande / Avg / Recovery %**（**以屏幕为准**）：

屏幕 Table 1 全表（Llama-3.1-8B-Instruct W4A4；表注：每个格式里，方差范围内最好的方法加粗）：

| Format | Method | MMLU-CoT | GSM8k | HellaSwag | WinoGrande | Avg. | Recovery % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | FP16 | 72.76 | 85.06 | 80.01 | 77.90 | **78.93** | **100** |
| INT4 | RTN | 65.96 | 74.68 | 77.62 | 74.19 | 73.11 | 92.63 |
| INT4 | RTN+HT | 68.30 | 79.61 | 77.60 | 73.48 | **74.75** | **94.71** |
| INT4 | GPTQ | 66.36 | 76.65 | 77.38 | 72.48 | 73.21 | 92.75 |
| NVFP4 | RTN | 68.26 | 78.39 | 78.15 | 74.11 | 74.73 | 94.67 |
| NVFP4 | RTN + HT | 67.41 | 78.01 | 77.31 | 73.48 | 74.05 | 93.82 |
| NVFP4 | QuaRot | 66.50 | 77.40 | 77.25 | 75.14 | 74.10 | 93.80 |
| NVFP4 | SpinQuant | 66.50 | 76.10 | 76.96 | 75.32 | 73.70 | 93.40 |
| NVFP4 | SmoothQuant | 68.90 | 79.50 | 79.50 | 74.70 | **75.70** | **95.90** |
| NVFP4 | GPTQ | 68.85 | 82.60 | 78.26 | 74.51 | **75.72** | **95.92** |
| MXFP4 | RTN | 62.21 | 67.85 | 73.99 | 73.24 | 69.32 | 87.83 |
| MXFP4 | RTN + HT | 62.38 | 72.48 | 75.29 | 71.67 | 70.45 | 89.26 |
| MXFP4 | SmoothQuant | 63.93 | 68.54 | 75.10 | 73.56 | 70.30 | 89.06 |
| MXFP4 | QuaRot | 49.86 | 56.94 | 73.50 | 71.43 | 62.90 | 79.70 |
| MXFP4 | SpinQuant | 61.80 | 68.16 | 74.87 | 72.93 | 69.40 | 88.00 |
| MXFP4 | GPTQ | 63.49 | 68.46 | 76.01 | 74.51 | **70.62** | **89.47** |

![MR-GPTQ](slides/48_mr_gptq.webp)

**MR-GPTQ**（Castro, Egiazarian et al., 2025）https://arxiv.org/pdf/2509.23202 ：

- 在 GPTQ 上引入 **Micro-rotations** 平滑组内权重分布
- 误差修正：初期 MSE 可能更差，但整体 recovery 更好
- **Rotation Fusion**：微旋转预处理进权重，激活侧在线旋转
- 屏幕/口播：**NVFP4 约 97–99% recovery**；**MXFP4 约 94–98%**；weight-only 常 **>99%**

特别致谢即将加入 Red Hat AI 的 **Roberto Castro**（QuTLASS 作者）。

![QuTLASS 速度](slides/49_qutlass_fast.webp)

**QuTLASS** https://github.com/IST-DASLab/QuTLASS ：

- 单层 GEMM 与 **vLLM 端到端** 都有 speedup 曲线
- 口播：接近 datasheet 的理想加速；端到端大约 **~2×**（大批次）；单层可逼近 **~4×**
- **MXFP 矩阵乘可比 NVFP 再快约 20%**（格式更简单的 scale 结构）
- MR-GPTQ 格式已可在 vLLM 跑；正在推进 **llm-compressor** 一键流

---

## 8. Mistral：用 vLLM 训练推理模型（Magistral）

![Training Reasoning 标题](slides/50_mistral_train_title.webp)

![现场 Magistral](slides/134_live_magistral.webp)

**Julien Denize**（Open Source Engineer）+ **Patrick von Platen**（Research Engineer）：介绍用 vLLM 做 **Magistral Medium** 训练（论文 2025-06 左右 arXiv）。两人亦是 vLLM occasional contributors。

![Training reasoning models](slides/51_training_reasoning.webp)

![Magistral Medium](slides/52_magistral_medium.webp)

大图景：**policy（大推理模型）← prompts → completions → reward → 更新**。推理场景常见 prompt：数学（「2+2=?」）、代码（排序）等；对每个 prompt 采多个答案，好的/坏的都经 verifier 打分。

![Spelled out 最终页](slides/53_large_reasoning_spelled.webp)

完整流程动画最终页：

1. Sample N prompts  
2. 模型生成多个 completion  
3. Verifier 打分（Magistral **不用**模型 verifier，而用**确定性规则**：语言一致、答案正确、推理长度不太短/不太长等）  
4. 用 reward + logits 算 loss（屏幕指向论文中的 **GRPO** 公式）  
5. Gradient update  

![Infra 需求](slides/54_infra_need.webp)

三类组件：

- **Trainers**：持有主权重，做更新（PyTorch/JAX）
- **Generators**：**vLLM** —— 用最新（或近最新）policy 出 completion + logprob  
- **Verifiers**：规则/脚本奖励

![Vanilla 流程](slides/55_infra_vanilla_1.webp)

![Vanilla 续](slides/56_infra_vanilla_2.webp)

![Vanilla 问题](slides/57_infra_vanilla_problems.webp)

Vanilla：generator 加载 trainer 权重 → 等加载完 → 跑 \(M\times B\) 请求 → verifier → trainer 算 loss。问题：

- **空闲严重**：更新时 generator 闲；生成时 trainer 闲；上千 GPU 训练 + 成十上百 generator 时不可接受
- **500B+ 权重 dump/load**：BF16 轻松到 **TB** 级，分布式文件系统很慢
- **Train topology ≠ Inference topology**：还要 remap；vLLM 可能 **merge QKV** 等，与训练布局不一致
- **Straggler**：必须凑齐固定请求数才更新，少数长尾拖死整批
- **生成长度随训练暴涨**：早期 ~100 token，后期可到 **10,000** token

![Topology dump](slides/58_topology_dump.webp)

![Almost on-policy 并行](slides/59_rl_infra_parallel.webp)

![彩色时间线图](slides/60_rl_infra_diagram.webp)

Mistral 解法要点：

1. **Train 与 Generate 并行** → 只能是 **almost on-policy**（例如每 **n≈10** step 才推一次权重；相对总步数可接受）
2. **独立 GPU 池**给 generator，直到生成吞吐与训练消费平衡
3. **不 dump 到磁盘**：训练千卡与 generator 之间用 **NVLink / NCCL** 直接推权重；仍要做 FSDP→vLLM 的 tensor 拆合（「不是简单 rename」）
4. **惊人发现：不更新 KV cache 也能继续生成得不错**——旧 KV + 新权重「居然能用」
5. **PagedAttention** 让「长度变长」主要变成「需要更多时间/可自动扩 generator」，而不是固定静态 batch 崩利用率

彩色图：同一序列可能跨越 **π−2 … π+1** 多个梯度步；权重每步可更新，**KV 仍保留**——末尾 token 才真正来自「新」状态。

---

## 9. Mistral：生产环境 P/D 分离服务

![P/D 标题](slides/61_pd_title.webp)

![P/D 标题 2](slides/62_pd_title2.webp)

Mistral 自己的标题页日期印成 **November 6, 2015**，是幻灯上的笔误；本场日期是 **2025-11-06**。


![Mistral 开场现场](slides/126_live_mistral_start.webp)

**Mickaël Seznec**（GPU Engineer）+ **Mathis Felardos**（Inference/Software Engineer）：推理团队，occasional vLLM contributors。强调科学侧 RL 与线上推理**共用同一套 vLLM**，减少「训练能跑、上线不一致」。

![TTFT / ITL](slides/63_metrics_ttft_itl.webp)

用户可感知指标：

- **TTFT**：发请求 → 首 token  
- **ITL**：token 间隔  
- 必须看 **P50 / P99**，不能只看中位数

![In-flight batching](slides/64_inflight_batching.webp)

![尖峰问题](slides/65_inflight_spikes.webp)

**Prefill** 算力密集（可并行打满 Tensor Core）；**Decode** 内存带宽密集（每步重载权重）。**In-flight / continuous batching** 把新请求的 prefill 与旧请求的 decode 叠在一起——提升利用率，但会让正在流式输出的用户看到 **ITL 尖峰**（「字突然卡一下」）。要赚钱就想堆并发，但交互式聊天又受不了尖峰。

![P/D 方案](slides/66_pd_solution.webp)

![KV Connector](slides/67_pd_kv_connector.webp)

**P/D disaggregation**：Prefill 与 Decode 分到**不同 GPU 集合**。收益：

- Decode 不再被 Prefill 打断 → **ITL 更稳**
- 两侧可 **异构优化**：不同 GPU、不同量化（decode 侧重 weight-only 省带宽；prefill 侧重算力）、不同 **TP/EP**

vLLM 侧用 **KV Connector API**：常见套路是给 prefill 实例 `max_tokens=1`「只做 prefill」，再经 **NIXL** 把 KV 交给 decode 实例继续生成。

![生产 P99 目标图](slides/68_pd_goal_chart.webp)

![直播同页含摄像头条](slides/127_live_pd_chart.webp)

生产实测图（模型名屏幕：**mistral-medium-2508**；图例 Mean / Last，**以屏幕为准**）：

| 系列 | Mean | Last |
| --- | --- | --- |
| ask-vllm-lb **P99**（标准部署） | **880 ms** | **878 ms** |
| disagg-vllm **P99** | **110 ms** | **130 ms** |
| ask-vllm-lb **P90** | **56.0 ms** | **53.0 ms** |
| disagg-vllm **P90** | **27.0 ms** | **34.7 ms** |
| ask-vllm-lb **P50** | **4.26 ms** | **4.26 ms** |
| disagg-vllm **P50** | **3.76 ms** | **3.68 ms** |

橙色箭头标注目标：把标准部署高位 **P99 ITL** 压到 disagg 那条贴近 P50/P90 的蓝线。

![挑战总览](slides/69_pd_challenges.webp)

![基础设施](slides/70_infra_need_pd.webp)

**Mathis** 讲生产挑战：

1. **互联**：以太网可行但 TTFT 差——旧模型 KV 可到 **16 GB（INT8）** 量级；需要 **InfiniBand** + **NIXL（UCX 后端）** 做 GPU 直传；屏幕提到数百 Gb/s 量级带宽  
2. **xPyD 选型**：x=prefill 节点数，y=decode 节点数；取决于模型/硬件，更取决于 **ISL/OSL 分布**  
3. **长尾 ISL**：prefill 侧可调 `long_prefill_token_threshold`、提高 `max_num_batched_tokens`（prefill 更 compute-bound）  
4. **未必需要 disagg**：低流量/本地/老模型，**in-flight batching 更省资源**  
5. **调度**：同资源拆成 P/D 后每侧容量减半，易一边被冲垮——需 router/调度（提到与 **llm-d** 合作中）  
6. **稳定性与版本**：P 挂了别拖死 D；升级时 **P/D 版本必须兼容**，并保持配比

![Sizing](slides/71_sizing_xpyd.webp)

![Caveat](slides/72_sizing_caveat.webp)

![Scheduling](slides/73_scheduling.webp)

![Stability](slides/74_stability.webp)

![Metrics](slides/75_metrics_router.webp)

关键指标：P/D 两侧 **pending queue**；用户看到的 TTFT ≈ **两段 TTFT 之和**；可用「把**小请求直接进 Decode**」换取更好的中位 TTFT，代价是 **P99 ITL 略升**——因为多数会话开头是很短的 「hi」。

![结论](slides/76_pd_conclusion_title.webp)

![结论细节](slides/77_pd_conclusion.webp)

![Worth it 生产图](slides/78_pd_worth_it_chart.webp)

![现场 worth-it](slides/131_live_pd_worth.webp)

结论页（屏幕原文要点）：

- Disagg **提升 QoS**，但复杂度上升；**在乎 TTFT 时 InfiniBand 几乎刚需**
- 适合 **交互式、高负载**；否则传统 in-flight 更好
- xPyD 难选：盯 **P99 ITL / TTFT / pending**；尤其长尾 ISL/OSL
- 必须调度；稳定性更重要（级联重启是灾难）

致谢 vLLM / llm-d；特别提到 **Robert Cho**、**Will Heaton** 的贡献与排障。Mistral 在招人。

---

## 10. Thomas：Hybrid 模型成为 V1 一等公民

![Hybrid 标题](slides/79_hybrid_title.webp)

![现场开场](slides/128_live_hybrid_start.webp)

**Thomas Parnell**（IBM Research，vLLM committer）：讲述 Hybrid 模型从 V0「hack」走到 **V1 一等公民**。

![Attention 极限](slides/80_attention_limits.webp)

Attention 再怎么工程优化（FlashAttention / FlashInfer / PagedAttention / 量化…），长序列仍有**理论**瓶颈：

- **状态随长度线性涨**（KV cache）  
- **Prefill 时间随长度二次涨**（伤 TTFT）

![为何长序列](slides/81_long_seq_why.webp)

三类现实负载：**RAG**（多文档塞进 prompt）、**Agent 多轮+工具回传**、**Thinking/Reasoning 长 rollout**。

![SSM 简史](slides/82_ssm_history.webp)

从 **S4（2021）** 到 **Mamba / Mamba-2** 等：给状态矩阵更多结构，换近似线性复杂度的序列建模。

![Hybrid 模型表](slides/83_hybrid_models_table.webp)

屏幕表格（节选，**以屏幕为准**）：Jamba、Zamba2、Bamba、Nemotron-Nano、Falcon-H1、Granite-4、MiniMax、LFM2、**Qwen3-Next**、**Kimi-Linear** 等——Attention 与 Mamba/Mamba2/短卷积/Lightning/Gated Delta/Kimi Delta 以及 MoE 的组合。页脚：**All of these models are now supported in vLLM V1!**

![状态对比](slides/84_state_hybrid.webp)

Attention：每 token 追加 K/V；Mamba：固定大小状态递推。

![V0 做法](slides/85_hybrid_v0.webp)

![V0 问题](slides/86_v0_problems.webp)

V0：Attention 用分页 KV；Mamba 往往按 **max_num_seqs** 预分配大块状态 → 内存紧时 **CUDA OOM**；且与 V1 统一调度/KV 管理不一致。

![KVCacheGroups](slides/87_kvcache_groups_v1.webp)

![适配 Mamba](slides/88_adapt_mamba.webp)

V1 **KVCacheGroups**：不同层类型分组；但 Attention 与 Mamba 的 **page size 不一致** 会把内存管理变复杂。

![Page alignment](slides/89_page_align.webp)

![Page alignment 2](slides/90_page_align2.webp)

![Stride](slides/91_mamba_stride.webp)

解法（屏幕）：

1. **放宽**「所有 group 同一 block size」约束  
2. **自动增大 attention block size**，使 attention page ≥ mamba page 并对齐（例：Nemotron-Nano 上 attention page **64K** vs mamba page **~2.6MB**、block 对齐到如 **672** 这类「看起来怪但可工作」的值）  
3. **重排 Mamba 状态 stride**，兼容 FlashInfer 的 `(num_blocks, …)` 布局  

口播：第一版 stride 映射「很可怕」，debug 很久；最终共享同一 `KVCacheTensor` 视图。

![Deprecate V0 工作](slides/92_deprecate_v0_work.webp)

建模代码改造 + 降低 **MambaMixer2** CPU 开销等，才能真正弃用 V0 路径。

![Bench 设置](slides/93_bench_setup.webp)

```bash
vllm serve ibm-granite/granite-4.0-h-tiny --trust-remote-code
vllm bench serve --model $MODEL --dataset-name random \
  --random-input-len 32768 --random-output-len 128 \
  --max-concurrency $MAX_CONCURRENCY \
  --num-prompts $((10 * $MAX_CONCURRENCY)) \
  --ignore-eos --seed $MAX_CONCURRENCY
```

屏幕注明：结果采自 **vLLM v0.10.2**（同时支持 V0/V1 的最后版本之一）。硬件：**H100**。

![结果图](slides/94_hybrid_results.webp)

![现场结果](slides/132_live_hybrid_results.webp)

**granite-4.0-h-tiny（7B A1B）**：对比 **v0 / v1(PIECEWISE) / v1(FULL_AND_PIECEWISE)** 在 concurrency **1–16**：

- TTFT **持续更低**  
- ITL **持续更低**  
- Throughput **持续更高**，屏幕标注 **(31%–91%)**

![Thanks](slides/95_hybrid_thanks.webp)

收尾提到 IBM **Spyre** 插件：https://github.com/vllm-project/vllm-spyre

---

## 11. Tyler：llm-d 分布式推理与 Well-lit Paths

![llm-d 标题](slides/96_llmd_title.webp)

![现场](slides/129_live_llmd_start.webp)

**Tyler Michael Smith**：Lead Maintainer；Red Hat Inference Engineering Chief Architect。把栈分成：上层模型 → **vLLM 推理服务器** → 加速器；再往上用 **llm-d**（Kubernetes 原生分布式推理框架）做编排与 SLO 向优化。

![平台全景](slides/97_enterprise_platform.webp)

![Why llm-d](slides/98_why_llmd.webp)

![目标](slides/99_goals.webp)

为何不是「裸 Kubernetes + 普通网关」？LLM 请求与普通 HTTP 不同：**慢、不可预知时长、非均匀、昂贵、有状态（KV）**。llm-d 目标页强调 **Operationalizability**：模块化、可恢复。

![Well-lit paths](slides/100_welllit_paths.webp)

四条 **Well-lit Paths**（意见化部署路径，不是封闭产品）：

1. Intelligent Inference Scheduling  
2. P/D Disaggregation  
3. KV Cache Management  
4. Wide Expert Parallelism  

![IIS](slides/101_iis_path.webp)

![可插拔](slides/102_iis_pluggable.webp)

**Endpoint Picker**：约每 **200 ms** scrape 各 vLLM pod 指标；**Load-aware** + **Prefix-aware（KV cache 亲和）** 路由。可插拔：**Scorers**（加权信号）、**Filters**、**Request Control**（排队直到就绪）。

![IIS 曲线](slides/103_iis_charts.webp)

三张图：**Avg ITL vs QPS / Avg TTFT vs QPS / Throughput vs QPS**；对比 **Round Robin** vs **KV Cache + Load + KVCache utilization scorers**。口播：对**重复前缀**工作负载，智能调度是「no-brainer」。

![P/D well-lit](slides/104_pd_welllit.webp)

![NIXL](slides/105_nixl.webp)

![Flexible deploy](slides/106_flexible_deploy.webp)

![P/D 性能](slides/107_pd_perf_chart.webp)

组合 Gateway + vLLM 做 P/D；KV 走 **NIXL GPU Direct RDMA**。屏幕实验：**Llama-4-Scout-17B-16E-Instruct-FP8 | 2 Nodes (IB): 8×H200 | 5000 ISL | 250 OSL**；场景含 **pd-4p-tp2-2d-tp4** 等。Key Insights：**5000+ ISL** 长上下文、**70B+** 更大模型、异构并行（prefill 少并行、decode 多并行）、**xPyD 按负载调**。

![KV 管理](slides/108_kv_cache_mgmt.webp)

南北向 KV 管理，拉高集群 **prefix cache hit rate**。

![Wide EP path](slides/109_wide_ep_path.webp)

![MoE 概览](slides/110_moe_overview.webp)

![Dense→Sparse](slides/111_dense_sparse.webp)

![Dense→Sparse 2](slides/112_dense_sparse2.webp)

![Key opt](slides/113_key_opt.webp)

MoE：从「大中间层 TP 切分 + 单 FusedMoE kernel」走向 **稀疏专家 + 多机 EP**。关键优化：

- **TP → DP Attention + EP MoEs**  
- **EPLB**：复制热点专家、按 token 分布周期性再平衡  
- **Dual Batch Overlap（DBO）**：通信/计算重叠  

![EPLB](slides/114_eplb.webp)

![DBO](slides/115_dbo.webp)

![Wide EP 性能](slides/116_wide_ep_perf.webp)

![现场 Wide EP](slides/133_live_wide_ep_perf.webp)

屏幕大字：**Reached 2.2k tokens/s per H200 GPU for DeepSeek-R1**（社区 H200 集群基准）。Prefill / Decode 两图横轴 EP size（如 **8/16/32** 与 **32/72/96**）。口播：prefill 侧常见 **EP16** 较优；decode 倾向更大实例吃 KV；复合收益来自 **silu-mul-quant fusion、自定义 CUTLASS、MLA attention 调优 + 快速 EPLB + DBO**。博客：https://llm-d.ai/blog/llm-d-v0.3-expanded-hardware-faster-perf-and-igw-ga

---

## 12. 收束、问卷与 Demo 页

![Closing](slides/117_closing.webp)

![Office Hours](slides/118_office_hours.webp)

![Survey](slides/119_survey.webp)

![现场画面：Wide Expert Parallelism Performance](slides/130_live_closing.webp)

Saša：**第一次准时（甚至早两分钟）结束的 Meetup**。提醒 bi-weekly **vLLM Office Hours**（屏幕：**每两周周四 20:00 CET**，可回看）。问卷：https://red.ht/zurich-vllm-meetup-survey（3 题）。

![Demos 标题](slides/120_demos_title.webp)

![Compress demo：画面是红色叉占位框，没有演示内容](slides/121_demo_compress.webp)

这一页左侧是**红色叉占位框**，没有演示画面。具体数字在下一页。


![Accel demo](slides/122_demo_accel.webp)

Deck 末尾 Demo 页（可能用于会前/会后展台；**以屏幕为准**）：

- **Compressed Model Inference Acceleration in vLLM**  
  - **2×** end-to-end latency speedup（**Llama 3.1 70B**）  
  - **50% less GPUs**：Dense 左侧 **2×A100 80GB** vs Compressed 右侧 **1×A100 80GB**  
  - **99.14%** accuracy recovery  

本场正片以七段技术演讲为主；问答主要在 networking 环节，直播里没有单独长 Q&A 章节（章节表亦无独立 Q&A）。

---

## 13. 工程经验

1. **先认清瓶颈再选量化**：同一张 A6000 docstring 曲线上，**W8A8** 与 **W4A16**、甚至 **BF16** 谁更好，取决于你是算力墙还是带宽墙——Eldar 的口诀是 **No golden bullets, understand your deployment**。  
2. **「野量化」会毒害信任**：质量差时先查校准与配方；论文级评测（>1M eval）证明 reasoning 上量化方差可以极大。  
3. **W4A4 选格式**：屏幕结论 **NVFP4 > INT4 ≫ MXFP4**；上 MR-GPTQ 后 NVFP4 可到 **97–99%** recovery；MXFP 反而可能在 kernel 层再快 **~20%**——精度与速度要分开看。  
4. **RL generator = vLLM**：Magistral 证明训练拓扑与推理拓扑不同不可怕，可怕的是 **disk dump** 与 **空闲**；NCCL 推权重 + almost on-policy + 容忍旧 KV，是可落地的工程折中。  
5. **P/D 的核心收益在 P99 ITL**：本场生产数字 **P99 880 ms → 110 ms**；但没有 IB/NIXL、不会 xPyD、不会调度时，复杂度可能超过收益。  
6. **小请求直打 Decode** 是合法权衡：用略坏的 P99 ITL 换更好的中位 TTFT——因为真实流量大量短问候。  
7. **Hybrid 进 V1 的本质是统一分页**：对齐 page / 重排 stride 后，Granite-4 tiny 上吞吐 **+31%–91%**，才能弃 V0 hack。  
8. **llm-d Well-lit Paths** 把「聪明调度 / P/D / KV 层级 / Wide EP」做成可抄作业的意见化路径；Wide EP 目标数字 **2.2k tok/s/GPU（H200, DeepSeek-R1）** 来自内核融合 + EPLB + DBO 的**复利**，不是单一开关。  
9. **科学侧与推理侧共用 vLLM**（Mistral）：减少训练/上线行为漂移，是组织级经验，不只是技术点。  
10. **观测先行**：pending queue、两段 TTFT、P99 ITL、prefix hit、EP 负载不平衡——没有这些图就不要调 xPyD 或 scorer 权重。

---

## 14. 数字核对与口播勘误

### 关键屏幕数字（优先信屏幕）

| 主题 | 数字 | 来源 |
| --- | --- | --- |
| 社区 | **60K+** stars；**500K++** GPUs；**9K** Slack；**800+** PR/月；**1700+** contributors | Adoption 页 |
| CI | **>100k$ / month** | Performance 页 |
| Red Hat 贡献 | 口播约 **25%**；约 **10** core committers | 开场口播 |
| 中国直播对照 | 约 **41,000** WeChat 在线 | 开场口播 |
| Arena-Hard 405B | bf16 **69.2** / turbo **62.5** / fp8 **64.1** | 量化推文页 |
| W4A4 Baseline | FP16 Avg **78.93（100%）**；NVFP4+SmoothQuant Avg **75.70 / 95.90%** | Microscaling 表 |
| W4A4 掉点 | 约 **4–5%**；NVFP4 最好；MXFP4 terrible | Findings |
| MR-GPTQ recovery | NVFP4 **97–99%**；MXFP4 **94–98%**；weight-only **>99%** | MR-GPTQ 页/口播 |
| QuTLASS | 端到端约 **~2×**；单层逼近 **~4×**；MXFP 比 NVFP 快约 **20%** | 速度页/口播 |
| 硬件 FP4 | vs FP16：**4× @B200**，**6× @B300** | Microscaling 页 |
| P/D ITL | P99 **880→110 ms**（Mean）；P90 **56.0→27.0**；P50 **4.26→3.76** | Goal 图例 |
| KV 体量例 | 旧模型 KV 可达 **16 GB（INT8）** | Mathis 口播 |
| Hybrid 吞吐 | **+31%–91%**（granite-4.0-h-tiny） | Results 页 |
| Bench | input **32768** / output **128**；vLLM **v0.10.2**；H100 | Setup 页 |
| Wide EP | **2.2k tok/s per H200 GPU**（DeepSeek-R1） | Wide EP 页 |
| Demo | **2×** 延迟；**50%** GPU；**99.14%** recovery；Llama 3.1 70B | Demo 页 |
| IIS scrape | 约每 **200 ms** | Tyler 口播 |

### 口播 ASR / 专名勘误

| ASR/口误常见形态 | 正确 |
| --- | --- |
| VLM / BLM / DM | **vLLM** |
| Sasha Zelanovich | **Saša Zelenović** |
| Goen | **Goin** |
| Aldar Cortage / Elder | **Eldar Kurtić** |
| Redhead | **Red Hat** |
| Mistro / Majestra / Magis | **Mistral / Magistral** |
| Matis / Miguel | **Mathis Felardos / Mickaël Seznec** |
| nixel | **NIXL** |
| LLMD / LMD | **llm-d** |
| Kimmy K2 | **Kimi K2** |
| GBT / ChatBT | **GPT / ChatGPT** |
| Neotron | **Nemotron** |
| cutless / QuTlass | **QuTLASS** |
| Infat batching | **in-flight batching** |
| prefer / preill | **prefill** |
| cav cache / CV cache | **KV cache** |
| Nickel（权重传输语境） | **NCCL**（口播亦提 NVLink） |

### 指标读法提醒

- 图上的 **Acceptance Rate**（若出现在其它场次）≠ 加速比；本场主数字是 **ITL/TTFT/吞吐/Recovery%**。  
- **99.14% accuracy recovery** 是量化恢复率，不是「速度加快 99%」。  
- **P99 880→110 ms** 是 **ITL** 分位延迟，不要说成吞吐加速比。  
- **2.2k tok/s/GPU** 是 Wide EP 基准吞吐，不是 acceptance。

**字幕来源**：YouTube 英文自动字幕（`yt-dlp --write-auto-sub --sub-lang en`），未改用 whisper（英文字幕下载成功）。

---

## 15. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场录像 | https://www.youtube.com/watch?v=6m6ZE6yVEDI |
| 官方 Slides | https://docs.google.com/presentation/d/1UC9PTLCHYXQpOmJDSFg6Sljra3iVXzc09DeEI7dnxMc |
| Luma 活动页 | https://luma.com/0gls27kb |
| Office Hours 报名 | https://red.ht/office-hours |
| 问卷 | https://red.ht/zurich-vllm-meetup-survey |
| vLLM | https://github.com/vllm-project/vllm |
| LLM Compressor | https://github.com/vllm-project/llm-compressor |
| GuideLLM | https://github.com/vllm-project/guidellm |
| Speculators | https://github.com/vllm-project/speculators |
| QuTLASS | https://github.com/IST-DASLab/qutlass |
| Red Hat AI Hub | https://huggingface.co/RedHatAI |
| Give Me BF16 论文 | https://arxiv.org/pdf/2411.02355 |
| MR-GPTQ 论文 | https://arxiv.org/pdf/2509.23202 |
| llm-d v0.3 blog | https://llm-d.ai/blog/llm-d-v0.3-expanded-hardware-faster-perf-and-igw-ga |
| PyTorch HUD | https://hud.pytorch.org/benchmark/llms?repoName=vllm-project%2Fvllm |
| vLLM-Spyre | https://github.com/vllm-project/vllm-spyre |

---

## 16. 附录：本场时间线

| 视频时间 | 环节 |
| --- | --- |
| 00:00–04:05 | Saša / Philip 开场、致谢、议程 |
| 04:05–28:17 | Michael：开源叙事、vLLM 生态与前沿特性 |
| 28:17–≈45:00 | Eldar：量化基础、评测、W8A8/W4A16 |
| ≈45:00–59:15 | Dan：W4A4、NVFP4/MXFP4、MR-GPTQ、QuTLASS |
| 59:15–1:13:09 | Julien / Patrick：Magistral RL infra |
| 1:13:09–1:32:05 | Mickaël / Mathis：生产 P/D |
| 1:32:05–1:54:43 | Thomas：Hybrid → V1 |
| 1:54:43–2:16:25 | Tyler：llm-d Well-lit Paths / Wide EP |
| 2:16:25–结束 | Saša 收束、Office Hours、问卷 |

