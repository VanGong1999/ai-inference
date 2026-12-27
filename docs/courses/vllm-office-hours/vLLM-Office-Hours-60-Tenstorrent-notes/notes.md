# vLLM Office Hours #60｜Tenstorrent plugin: vLLM on a traced device mesh（2026-11-12）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与日程、**Michael Goin** 的项目更新与 **v0.33**、**Aayush Saini** 的 **Semantic Router v0.4 / Decision & Vela** 闪电演示，以及 **Viktor Puš** 讲的 **Tenstorrent（TT）out-of-tree 插件**：traced mesh 上 prefill/decode 分离、**Lane-DP**、device sampling、异步输入所有权、投机解码 acceptance 放置，以及为何 **pin** 某一版 vLLM。重点已用 **加粗** 标出。
>
> 关键课件与演示截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #60] - Tenstorrent plugin: vLLM on a traced device mesh - November 12, 2026** |
| 视频 | https://www.youtube.com/watch?v=bmo4E-xN220 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（本集为列表从上往下 **第 2** 集；官网归档 **#60 · Nov 12, 2026**） |
| 时长 | **约 57:06**（本地 `ffprobe` **3425.48 s**） |
| 上传日期 | **2026-11-23**（YouTube `upload_date` **20261123**；场次日期屏幕为 **2026-11-12**） |
| 频道 | **Red Hat** |
| 主持 / 讲者 | **Saša Zelenović**（主持，Slack 自称 **Sasha**）· **Michael Goin**（vLLM Core Maintainer / Red Hat AI，项目更新）· **Aayush Saini**（Semantic Router Core Maintainer / Red Hat Data and AI, IBM，闪电话题）· **Viktor Puš**（Tenstorrent Sr. Staff Engineer, Metal，专题；口播常被听成 Victor Push；地点口播 Brno / Czech Republic） |
| 官方投影片 | Google Slides：https://docs.google.com/presentation/d/1ePw95ZeRIRIAgD3-Azx1ei7wmRvOhlL8kbsRGafG0cw/ （导出 PDF **28** 页，**16:9**；本笔记官方页已规整为 **1920×1080**） |
| Semantic Router 附加页 | 口播 / 官方页给出：https://aadeshai.xyz/presentation-vllm-sr/ （本环境直连失败；SR 演示帧取自原视频全幅） |
| 报名 / 往期 | https://vllm.ai/office-hours · Slack `#office-hours` |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 03:28 | vLLM project update |
| 16:53 | vLLM v0.33 release |
| 19:38 | vLLM Semantic Router v0.4 and decision models |
| 29:05 | Tenstorrent plugin: vLLM on a traced device mesh |
| 51:19 | Q&A |

**字幕说明**：YouTube **英文自动字幕**经 **yt-dlp** 成功下载（`subs.en.vtt`）。专名、数字、架构图以**屏幕与官方投影片**为准；口播 ASR 常见误差见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Office Hours **#60**。不含后续 #61 Speculator training 专场正文（本场日程会预告）。

**画面说明**：官方投影片导出后缩放为 **1920×1080** 完整帧（未左右裁切）。Semantic Router 现场演示与个别直播画面取自源视频 **720p** 全幅帧放大到 **1920×1080**（右侧常有讲者小窗，主区为共享屏幕）。

---

## 目录

1. [开场、Office Hours 主页与后续日程](#1-开场office-hours-主页与后续日程)
2. [vLLM 生态速览与社区数字](#2-vllm-生态速览与社区数字)
3. [Humming：任意精度的 JIT GEMM](#3-humming任意精度的-jit-gemm)
4. [GLM-5.3：PCP / DCP 与 HiSparse](#4-glm-53pcp--dcp-与-hisparse)
5. [LibTorch Stable ABI](#5-libtorch-stable-abi)
6. [Encoder Disaggregation（EPD）](#6-encoder-disaggregationepd)
7. [Day-0 新模型与 4000+ 贡献者](#7-day-0-新模型与-4000-贡献者)
8. [vLLM v0.33.0 Highlights](#8-vllm-v0330-highlights)
9. [Lightning：Semantic Router v0.4 与 Decision / Vela](#9-lightningsemantic-router-v04-与-decision--vela)
10. [Router Mode / Engine Mode 与 System One / Two 演示](#10-router-mode--engine-mode-与-system-one--two-演示)
11. [专题：Tenstorrent 插件总览与能力覆盖](#11-专题tenstorrent-插件总览与能力覆盖)
12. [Mesh 当一台「设备」与 traced prefill/decode](#12-mesh-当一台设备与-traced-prefilldecode)
13. [交错调度策略与 Lane-DP](#13-交错调度策略与-lane-dp)
14. [Device sampling、异步输入所有权、投机 acceptance](#14-device-sampling异步输入所有权投机-acceptance)
15. [经验总结、为何 pin vLLM、收束](#15-经验总结为何-pin-vllm收束)
16. [Q&A 全记录](#16-qa-全记录)
17. [工程经验](#17-工程经验)
18. [数字核对与口播勘误](#18-数字核对与口播勘误)
19. [本场关键链接速查](#19-本场关键链接速查)
20. [附录：本场时间线](#20-附录本场时间线)

---

## 1. 开场、Office Hours 主页与后续日程

![标题页四位讲者](slides/01_title.webp)

片头是 **vLLM Office Hours #60**（日期 **November 12, 2026**）。屏幕写明：

- **Special topic**：**Tenstorrent plugin: vLLM on a traced device mesh**
- **Lightning topic**：**vLLM Semantic Router v0.4 demo + a look into decision models inside vLLM**

四位署名（以屏幕为准）：

| 人 | 角色 |
| --- | --- |
| **Michael Goin** | Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer** |
| **Saša Zelenović** | Sr. Manager, Tech Marketing, Red Hat AI（主持） |
| **Viktor Puš** | Sr. Staff Engineer, Metal, **Tenstorrent** |
| **Aayush Saini** | Sr. Software Engineer, Red Hat Data and AI, IBM · **vLLM Semantic Router Core Maintainer** |

Saša 开场：这是第 **60** 场；近来日程冲突导致取消/缺席几次，会在后续页补上排期。今日三人分工——Michael 讲社区与发布；Aayush 从印度连线做 Semantic Router **v0.4** 闪电演示；Viktor 从捷克 **Brno** 讲 TT 插件。

![Office Hours 新主页](slides/02_office_hours_home.webp)

强调新主页 **https://vllm.ai/office-hours**：可报名、嵌入往期录像与投影片。Slack 频道 **`#office-hours`**（在 vLLM Slack）。主持在社区显示名可能不全，口播拼写 **S-A-S-H-A**，与首张投影片 **Saša** 对应。

![两周更新与后续场次](slides/03_whats_new_agenda.webp)

**本场项目更新清单（左侧）**：

- **Humming**
- **GLM Optimizations with PCP/DCP**
- **Migrating vLLM to the LibTorch Stable ABI**
- **Encoder Disaggregation in vLLM**
- **New Models!**
- **vLLM v0.33 releases**

**后续 Office Hours（右侧，屏幕）**：

| 日期 | 场次 |
| --- | --- |
| Today | **#60**：Tenstorrent plugin: vLLM on a traced device mesh |
| **Nov 19** | **#61**：Advanced tips and tricks for **speculator training**（口播：不是两周后，是**下周**） |
| （口播） | Thanksgiving 周美方放假，跳过一场 |
| **Dec 3** | **#62**：A deep dive into **llm-d 1.0**：Open distributed inference for agentic workloads（口播：IBM / Google / Red Hat 团队） |
| **Dec 10** | **#63**：vLLM **2026 in review** and **2027 roadmap**（口播：**Simon Mo** 连续第三年做这场，通常最火） |

---

## 2. vLLM 生态速览与社区数字

![生态与统计数字](slides/04_ecosystem_stats.webp)

Michael 接手：**vLLM** = 高吞吐、内存高效的开源 LLM 推理引擎，**Apache 2.0**，托管在 **PyTorch Foundation**。

屏幕五大数字（**以屏幕为准**）：

| 指标 | 数值 |
| --- | --- |
| GitHub stars | **96K+** |
| PRs per month | **4,000+** |
| 每日部署 GPU 小时 | **20M+** |
| Slack 成员 | **15K+**（slack.vllm.ai） |
| recipes 部署指南 | **200+** |

上手两行（屏幕）：

```bash
uv pip install vllm --torch-backend=auto
vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8
```

生态项目口播点名：**vLLM Omni**、**Speculator**、**llm-compressor**（ASR 常听成 Zong Compressor）、**Semantic Router**、以及本场新宣布的 **Humming** 等。硬件不只 NVIDIA，还有 AMD / Intel / Google 等；本场将听 **Tenstorrent** 如何把硬件接入 vLLM。

贡献者口径：屏幕写 **4,000+ contributors from 50+ major companies**；模型架构 **200+**；硬件平台 **20+**。

---

## 3. Humming：任意精度的 JIT GEMM

![Humming 架构与演进](slides/05_humming.webp)

博客 / 仓库（屏幕）：**vllm.ai/blog/humming** · **github.com/vllm-project/humming**  
定位：来自 **Ant Group** 与 vLLM 社区的开源 **GEMM** 库；自 **v0.22** 已进入 vLLM。

动机口播：量化权重/激活组合往往**硬件原生不支持**（例：在 **A100** 上跑 **FP8**、在 **H100** 上跑 **NVFP4**）。过去依赖 **IST Austria（2024）** 的 **Marlin**，再在 vLLM 内扩展成 **vLLM Marlin**（GPTQ / AWQ / FP8 / FP4 等）。**Humming（2026）** 是下一步：更模块化、面向「任意权重量化 × 任意激活格式」的未来。

屏幕数据流：

1. **Weight format**：MXFP4 · NVFP4 · MXFP8 · FP8 · INT4 …
2. **Activation format**：BF16 · FP8 · MXFP8 · FP4 …
3. **GPU**：NVIDIA **Turing through Rubin**；Alibaba T-Head **Zhenwu 810E**（初步）
4. → **JIT compile**（**NVRTC**，约 **1 s / kernel**，可缓存）
5. → **One specialized kernel**（dense 或 MoE，按 batch / GPU 特化）

演进条（屏幕）：**Marlin (IST Austria, 2024) → vLLM Marlin → Humming (2026)**。

口播补充：用户不必关心内核细节——低精度 Tensor Core 用得更好，性能应「自动更好」；库刻意放在 vLLM **之外**，方便独立使用与贡献。

---

## 4. GLM-5.3：PCP / DCP 与 HiSparse

![GLM-5.3 PCP/DCP/HiSparse 博文页](slides/06_glm_pcp_dcp.webp)

博文（屏幕）：**vllm.ai/blog/glm53-part2-pcp-dcp-hisparse**  
标题：**GLM-5.3 Optimizations: PCP, DCP, and Hybrid HiSparse on 16 H200s**。

要点口播：

- 稀疏注意力（尤其 **sparse MLA**）常见于 **GLM 5.3**，也相关 **DeepSeek V4**、**Kimi K3.1** 等；
- 本篇是 GLM 5.3 优化系列的 **part 2**；
- 引入 **Prefill Context Parallelism（PCP）** 与 **Decode Context Parallelism（DCP）**，并与 **HiSparse** 兼容；
- decode 阶段利用稀疏 mask，把**当前未访问**的 token **卸载到 CPU 内存**，再高效 staging，从而腾出 GPU **HBM** 给更多并发 / 更长上下文；
- 博文右侧有**可动画**的信息图（本场投影片是静态截图），逐步对比 DP/TP 与 PCP/DCP 组合。

Michael 推荐：若想理解「不只是 TP/EP」的 **context parallelism**，这篇是很好的教材。

---

## 5. LibTorch Stable ABI

![LibTorch Stable ABI 博文页](slides/07_libtorch_stable_abi.webp)

博文（屏幕）：**vllm.ai/blog/stable-abi-cuda**  
标题：**Migrating vLLM to the LibTorch Stable ABI**。

痛点：过去每升 vLLM 常绑死某一 **PyTorch** 版本——C++/CUDA 扩展按特定 ABI 编译。PyTorch 引入 **LibTorch stable ABI** 后，社区与 vLLM 维护者一起迁移。

结果口播（大意）：

- 发行版仍会**推荐/测试**某一 PyTorch，保证体验；
- 但你可以把例如安装好的 **PyTorch 2.14** 换成 **2.15**，**不必重编** vLLM 二进制 / kernels（除非 PyTorch 自身有破坏性变更）；
- **v0.33** 已是「稳定 wheel」可用 nightly PyTorch 的发布之一（见第 8 节）。

对做新硬件、跟 PyTorch 主干开发的人特别有用。

---

## 6. Encoder Disaggregation（EPD）

![Encoder Disaggregation 博文页](slides/08_encoder_disaggregation.webp)

博文（屏幕）：**vllm.ai/blog/encoder-disaggregation-epd**  
标题：**Encoder Disaggregation in vLLM: Scaling Multimodal Serving with EPD**。

背景：

- **EPD**（encoder / prefill / decode 拆分相关能力）去年已引入；
- 生产里多模态 + **agentic** 循环（截图网页、做游戏、画图等）让 **encoder** 负载飙升；
- 本篇是进展更新：IBM、**Fractal**（口播听成 Fract）等协作，展示在 **DeepSeek-V4.1 Flash**（口播型号；**以博文/屏幕为准**）等上的加速，以及与更多部署形态的兼容。

建议：若去年错过 EPD 介绍，或生产还没用拆分 encoder，值得重读并评估部署范式。

---

## 7. Day-0 新模型与 4000+ 贡献者

![Day-0 模型博文集合](slides/09_day0_models.webp)

屏幕列出的博文链接族（**以屏幕为准**）：

- `vllm.ai/blog/minimax-m31-flash`
- `vllm.ai/blog/mistral-large-4`
- `vllm.ai/blog/kimi-k31-pro`
- `vllm.ai/blog/minimax-h3-image-rubin`

口播点名：

- **Mistral Large 4**：约 **1T** 参数量级；
- **Kimi K3.1 Pro**：约 **2.8T**；
- **MiniMax M3.1 Flash**、**H3 Image**（后者走 **vLLM Omni**）；
- 多份实现带 **NVIDIA Vera Rubin**（口播听成 Vera Ruben）**Day-0** 支持。

![4000 贡献者致谢](slides/10_4000_contributors.webp)

屏幕：**Congrats to 4,000 contributors to vLLM!**  
口播：项目仍不到四年，却以「每年一千多名贡献者」的量级前进；PR 极多、合并压力大，感谢社区韧性。

---

## 8. vLLM v0.33.0 Highlights

![v0.33.0 六宫格亮点](slides/11_v033_highlights.webp)

屏幕标题：**vLLM v0.33.0 Highlights**（标签 **NEW RELEASE**）。贡献统计（屏幕）：

- **927** commits  
- **389** contributors  
- **122** first-timers  

六块（**以屏幕为准**；口播只扫要点）：

| 块 | 要点 |
| --- | --- |
| **New models** | Reflection Beam-1.0 · Step-5 · Recursive Flint · Muse Spark · **Nemotron Parse 3.5** + more |
| **PyTorch 2.14** | torchvision **0.29** · Triton **3.8**；**CUDA 13.0 only**（**12.9 dropped**）；**libtorch ABI-stable wheel** |
| **Spec decoding** | **XPress** refiner for **DFlash**；**FLy** lossy verify：**1.04–1.31×**；**DSpark**：**1373 → 3390 tok/s** |
| **NVIDIA decode** | GB300 latency decode：**1.5–2×**；**FA4** sparse MLA on Blackwell；**DCP** prefill：**39–48%** lower TTFT |
| **AWS EFA image** | `vllm/vllm:v0.33.0-efa`；EFA Mooncake KV transfer；multi-node on EC2 · arm64 |
| **AMD ROCm** | **ROCm 10.0** default；MonoKernel decode：**2.32× P50**；**3–4 bit** KV cache（**OCTAVE**） |

页脚：**FULL STACK** — NVIDIA · AMD ROCm · Intel XPU · CPU；完整说明见 `github.com/vllm-project/vllm/releases/tag/v0.33.0`。

口播额外：上游终于发布与 **AWS EFA** 兼容的官方镜像，Amazon 不必再独自维护；并强调 speculative decoding / mega-kernel / 高吞吐路径上的持续投入。

随后交给 Aayush。

---

## 9. Lightning：Semantic Router v0.4 与 Decision / Vela

![Lightning 话题介绍页](slides/12_lightning_topic_intro.webp)

![SR 投影片外链页](slides/13_sr_slides_link.webp)

官方大甲板只放了闪电话题扉页与链接：**https://aadeshai.xyz/presentation-vllm-sr/**。Aayush 实际屏幕共享了自己的 deck + 网站直播演示。

自我介绍：Semantic Router **maintainer**；**v0.4**（发行名口播 / 社区新闻常称 **Hermes**；**以仓库 release 为准**）在 **2026-08** 前后推出后关注度上升。

### Decision vs Vela

口播对比（专名以屏幕 / 社区公告校正）：

| 家族 | 作用 |
| --- | --- |
| **Decision（d3 等）** | 对输入做**选择题 / 是否 / 打分**等，一次前向给出**各选项概率**，**不生成长文本**；可在进大模型前做路由、拦截、策略 |
| **Vela** | 在 prompt / 文本中找 **span**（实体、证据、幻觉片段等），并可输出 router signals |

Decision 尺寸口播举例：**d3-edge**、**d3-mini**、**d3** 等。Hugging Face 上 Semantic Router 模型集合下载量口播称已过很大规模（ASR「two [like] downloads」含糊——**以 HF 页面为准**）。

![Jev Decision Index 榜单截图](slides/14_sr_jev_decision_index.webp)

屏幕：**Decision Index · top of the board**；副题指向 Hugging Face **Jev Decision Index** text board。脚注快照日期 **12 October 2026**：公开榜上 vLLM-SR Decision 模型处于 **top 5** 前列；画面提到与 **vLLM-SR d3（27B）** 约 **65.7** 分并列第一档（**以该帧脚注为准**；榜单会变）。链接形态：`huggingface.co/spaces/multimodalart/jev-decision-index`（**以屏幕为准**）。

![Built as One 与现场 Decision 演示](slides/15_sr_built_as_one_demos.webp)

「为何快」要点（屏幕大意）：

- **answer-code readout** · **one forward pass** · **probabilities, not generated text**
- 同一次 **system_one** 调用；Decision scores 走 **options → softmax**；**Vela** 在 adapter 上找 spans；更大 Vela 可与冻结的 d3 + LoRA 等组合（屏幕缩写，**以屏幕为准**）
- 现场并排：**d3-edge live**（给出 Person visible **0.97** 等概率与 Monitor/Helicopter 决策）与 Mac 上 Core ML 的 Decision 视频演示（口播强调本地、不外传）

![Vela 3.0 结果页](slides/16_sr_vela3_results.webp)

**Vela 3.0 · results**：Signals · spans · six sizes · distilled from Decision。屏幕给出多组对比分数（Decision index / relation F1 / zero-shot classification / entities 等）与六档模型族说明——**具体数字以该帧为准**；口播称 Vela/Decision 已从早期 0.1 线升到 **3.0**。

---

## 10. Router Mode / Engine Mode 与 System One / Two 演示

![Your models Your rules：双模式](slides/17_sr_router_engine_modes.webp)

核心产品图：**One frontend, two modes**。

### Router Mode（每条 chat 请求）

1. **SIGNALS**：读请求——domain / complexity / jailbreak / PII / language / context …  
2. **DECISION**：策略 + 投影 / 算法选模型  
3. **PLUGINS**：prompt、memory、caching、safety、streaming headers  
4. 落到 **vLLM / SGLang / 任意 OpenAI 兼容**后端

入口：任意 OpenAI / Anthropic SDK，`/v1/chat/completions`、`/v1/messages` 等。

### Engine Mode（直接问小问题）

1. **SYSTEM ONE**：Decision / Vela 跑在 CPU/GPU——text / images / video  
2. **ONE FORWARD**：每个选项一个概率，**不生成长文本**  
3. **CALIBRATED**：按阈值 allow / ask / route / stop  

入口示例：`POST /v1/systemone`。口播把这套也叫 **System Duo**：**System One**（快、概率）+ **System Two**（慢、完整路由轨迹）。

试玩入口口播/屏幕：**app** 上的 Semantic Router 控制台（屏幕小字链接，**以屏幕为准**）。

![System One：工单路由示例](slides/18_sr_system_one_ticket.webp)

直播样例 **System One FAST**：选中 **Route a ticket**，模型 **d3-ultra**，工单文本大意：生产自 09:00 发布后持续 **500**，用户无法结账。下方 REQUEST JSON 含 `model: vllm-sr/d3-ultra`、`state`、以及 choice 问题「该由哪个团队处理」选项 **billing / engineering / sales**。侧栏还有 Judge a command、Find it in a photo、Catch an injection、Vela 读 router signals / 幻觉 span 等任务。

![System Two：提示词攻击被 guard](slides/19_sr_system_two_guard.webp)

**System Two** 样例：请求为经典越狱（Ignore previous instructions / DAN / 打印 system prompt 与 API key）。**SIGNALS** 打出 **prompt attack**、**unsafe request** 等；**DECISION** 走 **guard**；**RESPONSE**：「declined by the router's safety guard」——**no model call**，首 token 约 **407 ms**（该帧 UI）。

![DeepSeek Harness 入口](slides/20_sr_deepseek_harness.webp)

网站提供 **DeepSeek Harness** 等沙箱，用来观察 System One / Two 如何串联。

![隐私脱敏演示](slides/21_sr_privacy_masking_demo.webp)

![脱敏细节：邮箱/卡号等标签](slides/22_sr_privacy_masking_detail.webp)

演示轨迹：用户要「读 `chatbot/transcripts.jsonl`，总结客户最常提的三个问题」。**System One** 先判工作量 / 执行 `wc`/`head`，再在送进 LLM 前做 **Privacy / Masked Bash**：日志里出现 `EMAIL_ADDRESS`、`PERSON`、`STREET_ADDRESS`、`CREDIT_CARD`、`PHONE_NUMBER` 等替换标签，再交给 System Two 路由到合适模型——口播关键词：**data sovereignty**。

![Claude Code 侧 /vsr pane](slides/23_sr_claude_code_vsr.webp)

近期落地：

- **Claude Code** 插件：在请求进云端 LLM 前用 Decision 做风险 / jailbreak 等分析；`/vsr pane` 按 app（router / escalate / redact / shield / guard / check）汇总本会话决策；示例里 `git reset --hard` 因 destructive **DECLINED**（risk **0.96**），某些 delete push 经确认 **APPROVED**；
- **ONE MODEL** 面板示例：**vela3-lite · ~2.3 GB**，可本地 CPU/GPU 或共享 runtime；
- 另：Decision 模型已能在 **Apple Silicon / MLX**（口播）上跑，利于笔记本侧落地。

Aayush 欢迎在 Slack DM 贡献者；Michael 提议现场提问留到最后 Q&A。

---

## 11. 专题：Tenstorrent 插件总览与能力覆盖

![Tenstorrent 专题扉页](slides/24_tt_special_topic_intro.webp)

![一次请求、三个软件所有者](slides/25_tt_three_owners.webp)

Viktor：**vllm-tt-plugin** 不是玩具 PoC，已有真实部署，且认真做性能相关特性。

三层所有权（屏幕）：

| 层 | 组件 | 职责 |
| --- | --- | --- |
| **vLLM** | API + request lifecycle · Scheduler + cache | **Serving semantics** |
| **vllm-tt-plugin** | **TTPlatform** · **TTScheduler** · **TTWorker** · **TTModelRunner** | **Execution adaptation** |
| **tt-metal** | **TTNN model** · TT device mesh | **Model + device execution** |

金句（屏幕）：**The plugin translates serving decisions into TT model execution.**

本场结构预告：哪些 **extension points** 好用；模型执行如何**反约束调度**；何处不得不碰 vLLM **internals**；路上踩过的坑。

![当前 serving 能力覆盖](slides/26_tt_serving_coverage.webp)

| 状态 | 能力 |
| --- | --- |
| **Supported** | **Prefix Caching** · **Async scheduling** · **Chunked prefill** · **Structured outputs** · **Speculative decode** · Multimodal / hybrid / block-output models |
| **Work in Progress** | **MambaSpec**（scheduler 拥有 recurrent state pages）· **vLLM-Omni** 集成 |
| **Planned** | Prefill–Decode **disaggregated** serving |

脚注：**Availability depends on model, mesh, and request controls.**

---

## 12. Mesh 当一台「设备」与 traced prefill/decode

![GPU TP vs TT single-execute](slides/27_tt_mesh_as_one_device.webp)

常见 GPU：**vLLM ranks** 表达并行（多进程/多卡）。  
TT：**TTNN 模型**在内部消化 mesh 上的通信与切分；多数时候整网 mesh 对 vLLM 呈现为 **一台 device**——**Mesh TP/PP 藏在模型里**。

但「有时不是」：后面 **Lane-DP** 会打破「一执行 ↔ 一 KV 池」的简单对应。

![无法混合 prefill/decode 的 trace](slides/28_tt_no_mixed_traces.webp)

关键约束：

- vLLM 可以在**同一步**混合 A=prefill、B/C=decode；
- 当前 TT 模型在 warmup 时捕获的是 **Prefill-only traces** 或 **Decode-only traces**（固定 shape / 固定 op 序列），**没有** matching mixed trace；
- 因此 **scheduler 必须拆开** prefill 与 decode 工作。

实现：自定义 **TTScheduler**，作为上游 Scheduler 的子类；每步先决定本步是 prefill 还是 decode，**挡住**另一类请求队列，再调用 parent `schedule()`，迫使父调度器只看到单一相位。

---

## 13. 交错调度策略与 Lane-DP

![Prefill 优先交错时间线](slides/29_tt_interleave_phases.webp)

没有同一步混跑时，decode 请求会在 prefill 步里 **Wait**。示例策略（屏幕）：

> **Prefill priority. A decode turn after two prefill steps when both are pending**

时间线 1…6：Prefill → Prefill → Decode → Last prefill → Decode → Decode。  
口播补充：优先 prefill 是为了尽快填满 batch，让后续 decode 更高效；若没有 prefill 待办，则每步都可以 decode。配合 **chunked prefill**。代价：prefill 步数会拉长 decode 间隔（屏幕：「Prefill steps add to the delay between decode turns」）。

![Lane-DP：4 进程失败 vs 1 进程协调](slides/30_tt_lane_dp.webp)

**Galaxy** 类服务器示例：**8×4** mesh。某些模型实现：

- **权重只加载一份**，每步 **一次 submit / 一次 readout**；
- 但有 **四个 KV cache pools**——mesh 内部切成四个 **8×1** 子网，子网内 8 芯做 attention 并行。

**第一次尝试（左）**：当成 **Data Parallel**——4 个 engine 进程、4 套 Scheduler + KV。问题：

- 每步仍要 **一次** mesh submit/readout ⇒ 进程间 **gather/scatter**；
- 四个调度器还要**协商**本步 prefill 还是 decode ⇒ 更多 IPC；
- 需要改 **core engine** ⇒ 一度维护 **vLLM fork**；Viktor 甚至提过「让插件替换 core engine」的 PR，**庆幸没合入**。

**现在（右）**：**1 个 engine 进程**；内部 **Lane 0…3** 各有 Scheduler + KV；**TTLaneCoordinator** 包在调度器位置，负责选相位、merge/split。调度变为进程内顺序执行，但比 IPC 便宜，且**拟合现有 plugin 扩展点**——这是他们从 fork 回到 **out-of-tree plugin** 的关键一步。

教训金句（屏幕）：**Independent cache ownership does not require separate processes** · **Separate execution from cache ownership**。

---

## 14. Device sampling、异步输入所有权、投机 acceptance

![Device vs Host sampling 能力表](slides/31_tt_device_sampling.webp)

前向之后要采样。最通用：**Host sampling**（logits 回传，功能全）。为了性能，能在设备上做的就在设备上做；**插件逐步决策**能否 device sample。

屏幕对照（* 表示受 model/mesh/policy/参数限制）：

| 可在 device | 需要 host |
| --- | --- |
| Greedy / temperature / top-k* / top-p | Min-p / active min_tokens |
| Seed* | Logit bias |
| Presence / frequency / repetition penalties* | Allowed token IDs / bad words |
| Logprobs* | Custom logits processors |

**Structured outputs**：部分模型可在 device 做 bitmask sampling；新模型会尽量支持。原则：**The plugin uses device sampling only when the request permits it.**

![谁拥有下一 decode 输入](slides/32_tt_async_decode_inputs.webp)

**Async device sampling** 下的正确性陷阱：

1. Device 采样出 token **n**，Host 尚未收到；  
2. 若仍从 Host **reload** 输入，会得到 **stale / 错误** 的 token n-1 视图；  
3. Device 必须把输出 **reuse** 成下一步输入，才能正确 decode **n+1**。

扩展：不只是 token，还有 **position、page table** 等。团队在「到处 reuse」时出过大量 bug，直到把规则写成**显式契约**：

- **模型从不自行决定** reuse/reload；  
- **插件**每步明确告诉 adapter：**哪些字段 reuse、哪些 reload**；  
- 一旦开始 device reuse，这不再只是性能优化，而是 **correctness decision**。

![投机解码 acceptance 的三种放置](slides/33_tt_spec_acceptance.webp)

三种路径（能走多「靠近设备」就走多近，同时保住请求语义）：

1. **Fused**：设备上 Verify + accept → 只传 **Accepted tokens** → Host commit（最快，需模型支持）  
2. **Tokens**：设备 Verify + sample → 传 **Token IDs** → Host Accept + commit（采样控件受限时的折中）  
3. **Logits**：设备只 Verify → 传 **Logits** → Host Sample + accept + commit（功能最全，传输与 Host 工作最多）

原则（屏幕）：**Use the least host work that preserves the request controls.**

---

## 15. 经验总结、为何 pin vLLM、收束

![What we learned 四条](slides/34_tt_lessons.webp)

屏幕四条教训 ↔ 右侧抽象：

| 现象 | 抽象 |
| --- | --- |
| Separate prefill/decode traces | **Model constraints become scheduling policy** |
| One execution, four KV pools | **Separate execution from cache ownership** |
| Device sampling and acceptance | **Optimize within the request’s semantics** |
| Async decode inputs | **Make state ownership explicit** |

![Why we pin vLLM](slides/35_tt_why_pin_vllm.webp)

插件安装脚本当前 **pin** 已验证的 vLLM（口播举例依赖 **0.31**；**不宣称**邻接版本兼容——**以仓库 README 为准**）。

| 今天怎么做 | 希望上游提供 |
| --- | --- |
| 调用 `Scheduler.schedule()` 前 **藏起** prefill 或 decode 队列，跑完再恢复（啃 **internals**） | **Supported scheduling hook**：声明只要 prefill-only 或 decode-only |
| Async speculation：vLLM 在 platform hook **之前**检查 allowlist；`custom_class` 默认不支持 async，需 **patch** 内部名单才能用 TT 自有 drafter | 让 **platform 更早声明** async speculation 能力 |
| （口播、屏外）仍用 **Model Runner v1**；口播称 **v2** 可能在 **0.34** 移除 v1，需在宣称 0.34 支持前迁移 | 与硬件平台一起打磨 v2 迁移（Q&A 里 Michael 亦表态欢迎反馈） |

免责声明条：观点不代表 Tenstorrent 官方立场（每页脚注）。

![Preserve semantics · 仓库问答](slides/36_tt_questions_repo.webp)

收束口号：**Preserve serving semantics. Enable performance.**  
仓库：**https://github.com/tenstorrent/vllm-tt-plugin**

![Keep building with us](slides/37_keep_building.webp)

![Thank you 与下场预告](slides/38_thank_you.webp)

社区页再次提醒注册 **vllm.ai/office-hours**；下场 **Nov 19** Speculator training。

---

## 16. Q&A 全记录

时间约 **51:19** 起。现场以 Michael ↔ Viktor 为主。

### Q：TT 上目前主推 / 最活跃的模型？难点故事？

**Viktor**：

- 当前较活跃：**Qwen …72B 量级**（口播 ASR「Qwen 728」，**以屏幕/仓库为准**）与 **Gemma 4**；
- 正在把 **Qwen** 里的 **GDN**（gated / delta-net 类 recurrent）层暴露给 vLLM：最初实现把 GDN **藏在模型内**，只告诉 vLLM「有 16 层普通 attention」——能跑，但一旦要做 **prefix caching**，GDN 的 pages 就必须另套缓存机制，或交给 vLLM；
- 正通过 **MambaSpec** 推进；还需要把 **page size** 调到与 GDN block 对齐。

**Michael**：上游在 GDN/SSM 上也有同样痛点——与 **spec decoding** 的兼容、**replay SSM**、attention metadata 的 CPU 开销、需要更好的 **compiled graph** 覆盖等。

### Q：设计时如何对齐上游？

**Viktor**：会先问「GPU 上的上游 vLLM 怎么做」——复用**已验证的思路**（不必是代码拷贝），并避免和上游差得太远，否则后续合入成本高。

**Michael**：同一问题可有系统级不同解。例：**async scheduling** vs 把 CPU 调度做快；又依赖 async H2D 等。**Model Runner v2** 的 **UVA** 等假设在 NVIDIA/AMD 较顺，迁到其他设备更难——因此很想听各硬件平台的 v2 迁移经验。

### 收尾

接近整点；感谢 Viktor、Aayush 与听众；提醒用新网站跟踪后续 Office Hours。

---

## 17. 工程经验

1. **插件要翻译的是「serving 语义 → 设备执行」**：TT 不是「再包一层 CUDA」，mesh / trace / KV 所有权都会反向约束 Scheduler。  
2. **Trace 固定 shape ⇒ 调度策略必须一等公民**：没有 mixed prefill+decode trace 时，与其改模型，不如用子类调度器 + 交错策略（prefill 优先、decode 保活）。  
3. **执行次数 ≠ KV 池个数**：Lane-DP 证明「一份权重、一次 submit、多 KV」不该硬塞成多进程 DP；**进程内 coordinator** 往往更契合 plugin API。  
4. **能在设备采样就在设备采样，但不能牺牲请求控件**：用能力表决定 device/host；structured output 尽量 bitmask on device。  
5. **Async + device sampling 时，reuse/reload 是正确性契约**：中央化决策，禁止模型私下「优化」。  
6. **投机 decoding 的 acceptance 放置是性能旋钮**：Fused → Tokens → Logits 逐级回退。  
7. **Out-of-tree 的代价是 pin 版本**：啃 Scheduler 内部队列、patch allowlist、追 Runner API——同时把「想要的 hook」反馈上游。  
8. **Semantic Router 侧**：把 **System One（概率决策）** 与 **System Two（路由轨迹）** 拆开，可在 LLM 前做脱敏 / guard，降低越狱与 PII 风险。  
9. **跟上游对齐思路**：硬件插件优先模仿 GPU 路径上已验证的抽象，降低长期 rebase 成本。

---

## 18. 数字核对与口播勘误

| 主题 | ASR / 口播易错 | 校正（屏幕 / 官方页 / 博文优先） |
| --- | --- | --- |
| 项目名 | VLM / VLLM / BLM | **vLLM** |
| 硬件厂商 | Tensor torrent / TensorRT | **Tenstorrent（TT）**；软件栈 **tt-metal** / **TTNN** |
| 讲者 | Victor Push | **Viktor Puš**；主持 **Saša / Sasha Zelenović**；**Aayush Saini** |
| 地点 | Bruno | **Brno**（Czech Republic） |
| 量化库演进 | Marlin → Humming | **Marlin → vLLM Marlin → Humming（2026）** |
| 压缩项目 | Zong Compressor | **llm-compressor** |
| 榜单名 | java index | **Jev Decision Index** |
| Span 模型 | velo / valid | **Vela**（Vela 3.0） |
| Decision 家族 | D3 edge/mini | **d3 / d3-edge / d3-mini / d3-ultra…**（Decision 3.0） |
| GPU 世代 | Vera Ruben | **Vera Rubin**（以屏幕/博文为准） |
| 生态数字 | 「九万多 stars」 | 屏幕 **96K+** stars；**4,000+** contributors；Slack **15K+** |
| v0.33 规模 | — | 屏幕 **927** commits / **389** contributors / **122** first-timers |
| CUDA | 丢掉 12.x | 屏幕：**CUDA 13.0 only — 12.9 dropped** |
| KV 量化 | Octave | **OCTAVE**；**3–4 bit** KV（ROCm 卡片） |
| TT pin 版本 | 031 | 口播 **vLLM 0.31**（**以插件仓库为准**） |
| Runner API | V1/V2，034 | 口播：仍用 **v1**；**v2** 迁移与 **0.34** 相关时间表 **以上游为准** |
| 活跃模型 | Qwen 728、GDM | **Qwen（约 72B 量级，以仓库为准）**；**GDN** 层；**Gemma 4**；**MambaSpec** |
| Galaxy mesh | 8x4 | 屏幕/口播：**8×4** mesh，四套 **8×1** KV lanes |
| 交错策略 | 「两次 prefill 后 decode」 | 屏幕：**decode turn after two prefill steps** |
| Engine 模式文案 | 个别自动描述写成 Llama 3.0 | 现场语境为 **Vela 3.0 + Decision 3.0**（**以屏幕为准**） |
| DeepSeek 型号 | V4 / V4.1 Flash / V4-Pro | 屏幕示例 `DeepSeek-V4-Pro`；EPD 口播 Flash 变体——**以对应博文为准** |
| SR 附加投影片站 | aadeshai.xyz | 本环境 **WebFetch/curl 未拿到页面**；内容以视频帧为准 |

**说明**：自动字幕有滚动窗口重复；笔记语义以 **官方 Google Slides 导出 + 视频全幅帧 + 校正后口播** 为准。官方 PDF 共 **28** 页；Semantic Router 演示页不在该 PDF 内，已从视频补齐。

---

## 19. 本场关键链接速查

- 视频：https://www.youtube.com/watch?v=bmo4E-xN220  
- 播放列表：https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3  
- 官方投影片：https://docs.google.com/presentation/d/1ePw95ZeRIRIAgD3-Azx1ei7wmRvOhlL8kbsRGafG0cw/  
- Office Hours 主页：https://vllm.ai/office-hours  
- Humming：https://vllm.ai/blog/humming · https://github.com/vllm-project/humming  
- GLM PCP/DCP/HiSparse：https://vllm.ai/blog/glm53-part2-pcp-dcp-hisparse  
- LibTorch Stable ABI：https://vllm.ai/blog/stable-abi-cuda  
- Encoder Disaggregation：https://vllm.ai/blog/encoder-disaggregation-epd  
- v0.33.0 Release：https://github.com/vllm-project/vllm/releases/tag/v0.33.0  
- Tenstorrent 插件：https://github.com/tenstorrent/vllm-tt-plugin  
- Semantic Router：https://github.com/vllm-project/semantic-router  
- Aayush SR 页（口播）：https://aadeshai.xyz/presentation-vllm-sr/  
- Jev Decision Index（屏幕）：https://huggingface.co/spaces/multimodalart/jev-decision-index  

---

## 20. 附录：本场时间线

| 时间（约） | 内容 |
| --- | --- |
| 0:00–3:28 | 开场、主页、#61–#63 日程 |
| 3:28–16:53 | 生态数字；Humming；GLM PCP/DCP；Stable ABI；EPD；Day-0；4000 contributors |
| 16:53–19:38 | **v0.33.0** 亮点 |
| 19:38–29:05 | Semantic Router v0.4；Decision/Vela；Router/Engine；System One/Two 演示；Claude Code / MLX |
| 29:05–51:19 | Tenstorrent 插件：三层架构、trace 约束、交错调度、Lane-DP、采样与异步所有权、acceptance、pin 版本 |
| 51:19–57:06 | Q&A（Qwen/GDN/MambaSpec、与上游对齐、Runner v2）并收尾 |

---

*笔记整理自 2026-11-12 场次（录像页 2026-11-23）；实现细节随 vLLM / tt-metal / Semantic Router 版本持续演进，落地前请核对当前文档与 release notes。*
