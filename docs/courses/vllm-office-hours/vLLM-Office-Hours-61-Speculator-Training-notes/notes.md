# vLLM Office Hours #61｜Advanced tips and tricks for speculator training（2026-11-19）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部要点——vLLM 近两周项目更新与 **v0.34**、投机解码（speculative decoding）动机与「鸭叫—牛叫」相干路径问题、六种 drafting 算法（**DSpark / XPress / LiLiCorr / DFlash 2 / DSpine / H-Spec**）、Helen 的训练 tips（**Muon**、**SWA**、hidden-states 层选择、regen-data、**D-PACE** 反例、adaptive verification）与训练优化（量化 hidden states、**Mooncake** zero-copy、fused loss），以及 lossless 并排 demo 与 Q&A。重点已用 **加粗** 标出。
>
> 关键课件与 demo 截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #61] - Advanced tips and tricks for speculator training - November 19, 2026** |
| 视频 | https://www.youtube.com/watch?v=yV6Wb9mDq8U |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（本集为列表从上往下 **第 1** 集；用户索取的 1–51 中的第 1 集） |
| 时长 | **约 59:04**（本地 `ffprobe` **3543.86 s**） |
| 上传日期 | **2026-11-23**（YouTube `upload_date` **20261123**；场次日期 **November 19, 2026**） |
| 频道 | **Red Hat** |
| 主持 / 更新 | **Saša Zelenović**（Sasha，开场主持）· **Michael Goin**（Sr. Principal Engineer / vLLM Core Maintainer，项目更新与 v0.34） |
| 专题主讲 | **Megan Flynn**（Sr. ML Engineer，Red Hat AI，投机解码研究侧；本场首次 Office Hours）· **Helen Zhao**（ML Engineer / Speculators Core Maintainer；第四次 Office Hours） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1umt4WficFSuHlhgm7La9bSwROSdeRDDAMGX0b-SWO_0)（导出 PDF **55** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| Speculators 仓库 | https://github.com/vllm-project/speculators |
| HF 模型合集 | https://huggingface.co/collections/RedHatAI/speculator-models |
| 报名 / 往期 | https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 01:52 | vLLM project update |
| 10:40 | vLLM v0.34 release |
| 14:57 | How speculative decoding works |
| 21:11 | New drafting algorithms |
| 37:25 | Tips and tricks for training speculators |
| 51:14 | Live demo |
| 53:32 | Q&A |

**字幕说明**：YouTube 列出 **en / en-orig** 自动字幕；`yt-dlp --write-auto-sub` 遇 **HTTP 429**。本笔记口播依据 **timedtext API 直下的 `en` json3**（与 `en-orig` 同内容）。专名、数字、表格以**屏幕与官方投影片**为准；口播 ASR 常见误差（**vLLM**→VLM/BLM、**llm-d**→LLMD、**FlyDSL**→Fly DSL、**Muon**→neural、**DSpark**→D Spark、**XPress**→Express、**LiLiCorr**→Lily Core、**DSpine**→D Spine、**H-Spec**→H Spec、**D-PACE**→D Pace/T-paste、**Mooncake**、**Vera Rubin**→Vera Ruben、**MI355X**→MI 355X、**Qwen**→QNN、**Inferact**→Infracct 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：幻灯片优先取官方 PDF 导出后放大的 **1920×1080** 完整 16:9 帧（未左右裁切）。并排 demo 为源视频 **1280×720** 全幅帧放大到 **1920×1080**（右侧常含讲者摄像头小窗）。

**范围**：仅本集 **#61**。不含后续 #62 llm-d 1.0、#63 2026/2027 roadmap 正文。

---

## 目录

1. [开场、日程与嘉宾](#1-开场日程与嘉宾)
2. [vLLM 项目速览与近两周博客](#2-vllm-项目速览与近两周博客)
3. [vLLM v0.34 发布要点](#3-vllm-v034-发布要点)
4. [专题交接与 Speculators 议程](#4-专题交接与-speculators-议程)
5. [投机解码怎么工作：从自回归到并行 drafting](#5-投机解码怎么工作从自回归到并行-drafting)
6. [「鸭叫—牛叫」问题与两条修复路线](#6-鸭叫牛叫问题与两条修复路线)
7. [DSpark：低秩 Markov + 置信度头](#7-dspark低秩-markov--置信度头)
8. [XPress 与 LiLiCorr：精炼 / 候选格选择器](#8-xpress-与-lilicorr精炼--候选格选择器)
9. [改 backbone：DFlash 2、DSpine、H-Spec](#9-改-backbonedflash-2dspineh-spec)
10. [算法路线图与社区号召](#10-算法路线图与社区号召)
11. [训练 tips：Muon、SWA、hidden-states、regen-data、D-PACE、adaptive](#11-训练-tipsmuonswahidden-statesregen-datad-paceadaptive)
12. [训练优化：量化状态、Mooncake、fused loss、离线小优化](#12-训练优化量化状态mooncakefused-loss离线小优化)
13. [未来工作与资源入口](#13-未来工作与资源入口)
14. [Live demo：DFlash 2 并排对照](#14-live-demodflash-2-并排对照)
15. [Q&A 全记录](#15-qa-全记录)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)
19. [附录：本场时间线](#19-附录本场时间线)

---

## 1. 开场、日程与嘉宾

![标题页：Office Hours 61 与四位嘉宾](slides/01_title.webp)

**Saša（Sasha）** 开场：这是补齐年内缺席场次的加速排期；上周刚办过一场，本周再来。下周因美国 **Thanksgiving** 休息；年内还剩两场：

| 日期 | 场次 |
| --- | --- |
| **Dec 3** | **#62**：llm-d **1.0** 深潜——面向 **agentic workloads** 的开源分布式推理 |
| **Dec 10** | **#63**：vLLM **2026** 回顾与 **2027** roadmap（**Simon Mo**，项目联合创始人之一；Sasha 自称「全年最爱」） |

![近两周更新与后续 Office Hours 一览](slides/02_whats_new_upcoming.webp)

今日嘉宾：

- **Michael Goin**：照例做 vLLM 项目更新；
- **Helen Zhao**：自称本场是她 **第四次** Office Hours（Sasha 笑称可能已排第三，仅次于 Michael 与自己）；
- **Megan Flynn**：同属 Red Hat **Speculators** 团队，**首次**上 Office Hours；专长推理优化与快速 speculator。

两人表示本场浓缩了约 **五到六个月** 的工作，内容量大，鼓励听到结束。

---

## 2. vLLM 项目速览与近两周博客

![vLLM 生态数据与两行上手命令](slides/03_vllm_ecosystem.webp)

Michael：投机解码已是生产推理里非常重要的优化，值得全员补课。先快速对齐「vLLM 是什么」：

- 高效服务 LLM 的 **开源标准**；GitHub 上 **Apache 2.0**，属 **PyTorch Foundation**；
- 屏幕数字（以幻灯片为准）：**97K+** GitHub stars、每月 **5,000+** PR、每天 **20M+** deployed GPU hours、**15K+** Slack 成员、**200+** recipes 部署指南、**4,000+** 贡献者（**50+** 大公司）、**200+** 模型架构、**20+** 硬件平台；
- 上手两行：`uv pip install vllm --torch-backend=auto`，再 `vllm serve deepseek-ai/DeepSeek-V4-Pro -tp 8`；
- 口播补充：近月约 **5,000** 个 PR 提交、合并约一半；对 **Kimi K3.1 Pro** 等 SOTA 模型有 **day-zero** 支持；硬件覆盖 NVIDIA / AMD / Google TPU，并扩展到 Intel、Huawei、IBM、Tencent、Meta 等加速器抽象。

生态不止引擎本身：组织下还有 **vLLM Omni**、**Semantic Router**、**compressed-tensors**、今日主角 **speculators**、**Humming** kernels、**LLM Compressor**、**llm-d**、Recipes、agentic-api 等，覆盖从压缩到规模化部署的生产生命周期。

### 2.1 FlyDSL MonoKernels（AMD）

![FlyDSL MonoKernels 博客封面页](slides/04_flydsl_monokernels.webp)

博客：`vllm.ai/blog/flydsl-monokernels`。

- **FlyDSL**：AMD 的新一代 **Pythonic DSL**，定位类似 NVIDIA 侧的 **CuTeDSL / CUTLASS** 一类路线——比 **Triton** 更能抠性能，仍保持接近 Python 的编写体验；
- 上游重点：**mega kernels / mono kernels**——把原先一层里「几十次 launch 再结束」的 kernel，收成 **一层一到两个 kernel**，藏掉 launch latency；
- 收益场景：低并发、推高 **tokens per second per user** 的快速 decode 节点；屏幕点名最新硬件如 **MI355X**；
- 已有 PR / 已合入的模型示例（口播）：**DeepSeek-V4.1-Flash**、**Kimi K3**、**MuSpark**、**MiniMax M3** 等，还有大量开放 PR；
- CUDA / Google TPU 侧同样在推 mega kernels；Michael 称这是近几周面向 **agentic** 负载的清晰转向。

### 2.2 DeepSeek-V4.1-Flash on Vera Rubin

![DeepSeek-V4.1-Flash on Vera Rubin 博客页](slides/05_deepseek_v41_flash_vera_rubin.webp)

博客：`vllm.ai/blog/deepseek-v41-flash-vera-rubin`。幻灯片标题写：**60× throughput over GB300**（以屏幕为准）。

口播数字与工程点：

- 硬件：**VR200 NVL72**（Vera Rubin）；
- 并发 **1** 时可到约 **1,800 tok/s/user** 量级——对这种能力的模型仍属「夸张」的速度；
- 相对上一代 **GB300（Blackwell）**「快很多倍」；谈成本效率时要沿吞吐—交互性曲线往上走，而不是只追横轴极端；
- 在仍保持约 **400–500 tok/s/user** 的交互性时，可拿到「几十倍」量级的聚合吞吐（口播量级，细节以博文为准）；
- 工程深潜：Vera Rubin 新的 locality domains、细粒度 **PDL** 与并行；右侧点到 **Ngram tables**——表很大、访问极稀疏，一般会卸到 CPU；prefill 节点更缺 **KV cache**（希望少占 GPU、多挂 prefill 以省出 decode 显存）。做法是把 Ngram 表 **按 rank 切分到各 GPU**，用 Vera Rubin 更快的 **NVLink** 按需拉取，从而 **腾出 CPU 内存** 给 KV offload，抬 **prefix cache hit rate**——属于「换抽象结构」才值得做的优化。

随后转入 **v0.34** 稳定版本身。

---

## 3. vLLM v0.34 发布要点

![v0.34.0 Highlights 六宫格](slides/06_v034_release_highlights.webp)

幻灯片头条统计（**以屏幕为准**）：

| 指标 | 数字 |
| --- | --- |
| Commits | **1,061** |
| Contributors | **412** |
| First-timers | **120** |

口播强调：约两周窗口内又刷新记录；越来越多人能自称 vLLM 贡献者。

六块亮点（屏幕）：

1. **New models**：Mistral Large 4、MiniMax-M3.1-Flash、Nemotron-3.5-Transcribe、ZAYA1、Ripple-65B、LFM3 等（口播还提到约 **10** 个新模型进稳定版）；
2. **Extensible KV cache**（默认开于 **CUDA & ROCm**）：用真实空闲内存定容量；示例 **MiniMax-M3 H200** 容量从 **433k → 672k** tokens；
3. **Model Runner V2 only**：**V1 已移除**；MRV2 上 dual-batch overlap；默认 **block size = 64**；
4. **NVIDIA Blackwell**：Step5 NVFP4 MoE **1.95×** decode；GLM-5.3-Flash MegaMoE **1.6×**；Kimi-K3 MLA decode **1.34–1.59×**；
5. **Spec decoding**：Suffix decoding on MRV2 GPU；**custom speculator plugin API**；draft 模型 CUDA graphs；
6. **AMD ROCm 10.0**：仅 ROCm 10.0；MoRI EPv2；MI355X DSpark **+35–57%**；Kimi-K3 decode on MI355X。

安装（屏幕）：`pip install vllm==0.34.0` / `docker pull vllm/vllm:v0.34.0`。

### 3.1 Extensible KV cache（口播展开）

- 用现代 NVIDIA / AMD 驱动上的 **VMM（virtual memory management）API**，以**虚拟内存**而非物理一次性占满的方式管理 KV；
- 目标：**尽量不再手设 `gpu_memory_utilization`**——自动摸到可用 KV 上限，又不过度占用、避免中途大 activation buffer 把进程 OOM；
- 请大家「先别再设这个参数」，有收益或问题都反馈——「设更少参数、拿到更多性能」是方向。

### 3.2 Model Runner V2、Blackwell / ROCm、投机解码工程

- 本版首次 **完全移除 Model Runner V1**，全面走 **V2**；
- 默认 block size 上调，减轻高吞吐与 prefix caching 开销；
- Blackwell：整合 DeepGEMM 等库的 **MegaMoE**（如 GLM-5.3-Flash、K3、Spark Open）；AMD **MI355X** 上也有 mono/mega kernels；
- Spec decoding：更好的 **out-of-tree custom speculator API**（少改上游就能试新架构）；更多 cudagraph、更多领先 draft 类型的 mega kernels——目标是让投机解码「更容易默认打开」。

Michael 交棒给 Megan / Helen。

---

## 4. 专题交接与 Speculators 议程

![今日专题：Megan Flynn 与 Helen Zhao](slides/07_special_topic_hosts.webp)

- **Megan**：研究侧，讲投机解码回顾 + 新算法；
- **Helen**：Speculators 仓库 maintainer，讲训练 tips / 优化 / demo。

![Speculators GitHub 仓库页](slides/08_speculators_repo.webp)

仓库：https://github.com/vllm-project/speculators ——训练新 speculative 模型，也可对已有 speculator 做 **任务向微调**。

![本场 Updates 议程五条](slides/09_agenda_updates.webp)

议程五条：

1. Intro to speculative decoding  
2. New algorithms  
3. Training tips and tricks  
4. Training optimizations  
5. Demo  

内容多，语速会快；欢迎聊天区随时提问。

---

## 5. 投机解码怎么工作：从自回归到并行 drafting

![过渡页](slides/10_section_break.webp)

### 5.1 动机：一次只吐一个 token，却要反复搬权重

大模型训练时按 **自回归** 生成：输入 → 出一个 token → 整串再进模型 → 再出一个。每步都要 **把大权重装回 GPU**，但有效产出只有 **1 个 token**。

**投机解码**的想法：

1. 用一个 **很小的 drafter** 一次提出一整块候选（口播例：约 **8** 个 token）；
2. 让大模型（**verifier / target**）检验：「若你自己自回归，会不会吐出这些？」；
3. 关键性质：输出分布与大模型 **同分布**（**lossless**）；
4. 用一点额外算力，换取 **少搬几次大权重**——内存移动才是瓶颈。

### 5.2 从 Eagle 3 到 DFlash

![DFlash 结构 refresher](slides/11_dflash_refresher.webp)

- 大约一年前主流仍是 **极小自回归 draft**（如 **Eagle 3**：也是小 LLM，只是便宜）；
- **DFlash** 受 **diffusion** 启发：从大 verifier 抽 context features，经小投影注入 **KV cache**；再喂入一块 **mask tokens**，走过约 **5–6** 层，**并行**吐出约 **8** 个 token；
- 因为整块并行，drafter 可以做得比 Eagle 3 **更深**，接受率略升。

---

## 6. 「鸭叫—牛叫」问题与两条修复路线

![相干路径：鸭 quack vs 牛 moo](slides/12_coherent_paths_quack_moo.webp)

并行出块的结构性问题：例如位置 **6** 能通过 **hidden states / attention**「看见」位置 **1** 在想什么，但 **不知道位置 1 最终选定了哪个离散 token**。

Megan 用 **Old MacDonald** 类比：两条几乎同样可能的路径——

- 选 **duck** → 后面应是 **quack quack**；
- 选 **cow** → 后面应是 **moo moo**。

并行采样时，若没把「前面已经选定 duck」告诉后面，就可能拼出无意义的 **「quack moo」**。

![如何修复 Quack-Moo：头 vs backbone](slides/13_fix_quack_moo.webp)

两条修复路线（屏幕）：

1. **在末端加 head**：对 logits（及可选 hidden states）做后处理，选更相干的路径；  
2. **给 drafter backbone 加更多上下文信息**：让层内就知道「前面选了谁」。

![增加 Selector Head 或 Refinement 的方法族](slides/14_selector_head_methods.webp)

先讲「末端选择器 / 精炼」一族；再讲改 backbone 一族。

---

## 7. DSpark：低秩 Markov + 置信度头

![DSpark 核心 idea](slides/15_dspark_idea.webp)

**DSpark**（已落地 **Landed**）：团队目前 **支持最好、研究最多** 的方法。

- 在相继 token 之间建 **Markov 转移矩阵**：估计「quack 后面接 moo」有多常见（一般很少；但歌里 moo 后常接 moo）；
- 解码时用转移概率 **调整 logits**，再 **greedy** 取路径，抑制不相干 continuation。

### 7.1 全矩阵太大

![词表平方参数爆炸对照表](slides/16_dspark_vocab_table.webp)

问题：完整 Markov 矩阵参数量 = **V²**。屏幕表（RedHatAI DSpark）：

| 模型 | Vocabulary (V) | Saved checkpoint | Full drafter¹ | Full matrix (V²) |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 151,936 | 1.393B | 1.393B | **23.085B** |
| GLM-5.3 | 154,880 | 1.250B | 3.153B | **23.988B** |
| GLM-5.3-Flash | 154,880 | 2.539B | 2.539B | **23.988B** |
| Qwen3.8-27B | 248,320 | 1.988B | 4.531B | **61.663B** |
| Gemma 4 31B IT | 262,144 | 2.673B | 5.492B | **68.719B** |

口播：即使小如 **Qwen3-4B**，全矩阵也约 **230 亿** 参数——约为原 draft 的 **20×**，不可接受。

### 7.2 低秩表示 + 置信度头

![低秩 Markov 示意](slides/17_dspark_low_rank_markov.webp)

![联合训练 CE + BCE](slides/18_dspark_confidence_head.webp)

机制概要：

1. **DFlash backbone** 并行出一整块 logits；  
2. 看各位置已选 token，用 **Markov head** 加 bias：「token₂ 跟在 token₁ 后有多合理？」；  
3. 在调整后的 logits 上 **arg max**；  
4. 另训一个 **confidence head**：预测该 token **被 verifier 接受的概率**；对信心很低的位置 **直接不送去 verify**——避免「草稿很差还白付 verify 算力」。

训练损失（口播）：

- 路径选择 / Markov 部分：**CE（交叉熵）**；  
- 置信度头：**BCE**；  
- backbone + Markov + confidence **联合训练**。

### 7.3 模型卡结果与合作

![DSpark 近期 mean acceptance length](slides/19_dspark_model_card_results.webp)

屏幕表是 **mean acceptance length（tokens）**，**不是 speedup**：

| Model | HumanEval | Math reasoning | RAG |
| --- | ---: | ---: | ---: |
| Nemotron 3.5 Super VL | **5.73** | **6.68** | **4.72** |
| Kimi K3 | 4.96 | 6.42 | 3.86 |
| GLM-5.3 | 4.76 | 6.13 | 3.74 |
| Gemma 4 31B IT | 4.85 | 5.24 | 3.44 |

长上下文脚注（屏幕）：

- Nemotron 3.5 Super VL **MRCR（8-needle）**：**5.72** tokens；  
- Kimi K3.1 Pro **BEAM 1M**：**2.765** tokens（700 prompts）；  
- GLM-5.3：在 **524K–1M** 桶 **4.29** tokens（MRCR 2-needle；19 requests）。

![与 Inferact 合作的 Kimi K3.1 DSpark](slides/20_dspark_kimi_k31.webp)

最近与 **Inferact** 合作，用 Speculators 为 **Kimi K3.1** 训练 DSpark（模型卡：`Inferact/Kimi-K3.1-Pro-DSpark`）；观感略优于纯 DFlash。更多模型在 Speculators / RedHatAI 合集里。

---

## 8. XPress 与 LiLiCorr：精炼 / 候选格选择器

Megan：一共要过 **六种** 方法，后面只能极短 overview；若对未覆盖的论文感兴趣，欢迎自己读并开 Speculators 训练 PR。

### 8.1 XPress（已落地）

![XPress idea：并行 refiner](slides/21_xpress_idea.webp)

![XPress 结构细节](slides/22_xpress_architecture.webp)

- 仍在 **DFlash backbone** 末端加 head；  
- 取出 base logits（即将选哪些 token）与 hidden states，经 **parallel refiner**（自有紧凑 embedding）在位置间混合，**迭代修正 logits** 走向更相干路径；  
- 细节：选中 token IDs → **re-embed** → 与 hidden 信息拼接 → down projection → **causal mixer** → logits correction；论文迭代次数口播为 **6**；  
- 好处：接受长度相对 DFlash 有提升；代价：**反复 re-embed** 不便宜；  
- **Speculators 已可开箱训练**。

### 8.2 LiLiCorr（Coming Soon）

![LiLiCorr idea](slides/23_lilicorr_idea.webp)

![LiLiCorr 候选格与 pairwise scores](slides/24_lilicorr_architecture.webp)

- 用 **小 transformer** 对 **top-k** 候选打分，选出相干路径；  
- 从 backbone 的 logits + hidden 建 **candidate lattice** → 小 transformer → **pairwise scores**（「若选了词 A，下一词 B 有多合理？」）；  
- 巧妙处：把维度从「vocab 宽」压到大约 **depth≈8** 的候选深，小 transformer 很便宜；  
- **vLLM 推理侧已支持**；**训练侧 PR 已开、仍在测**（口播致谢 Alan）。细节问答可会后展开。

到此三种都是：**不动 DFlash backbone，只在顶上加 path selector**。

---

## 9. 改 backbone：DFlash 2、DSpine、H-Spec

![改 backbone 的方法族总览](slides/25_backbone_change_methods.webp)

![再温习 DFlash：mask block + 双向注意力](slides/26_dflash_refresher_again.webp)

DFlash  refresher：target 特征注入 KV；一块 mask tokens；**双向注意力**过约五层。位置 6 能「注意」到位置 1 的表示，但 **没有直接注入最终离散选择**。

### 9.1 DFlash 2（已落地）

![DFlash 2：卷积 + 兼容性打分头](slides/27_dflash2_idea.webp)

![DFlash 2 结构](slides/28_dflash2_architecture.webp)

原 DFlash 团队迭代：

- 在 backbone 里对位置做 **convolution**：在双向注意力 / MLP 前，用可训练参数混合 **前一位置与当前位置**，强制更多跨位置混合；  
- 出 logits 后类似 LiLiCorr：取 top 候选 → 学习到的 embedding table → 结合 hidden 算 corrected scores → 在约 **top-16** 上选更相干 draft 路径；  
- **训练已落地**；团队正在发布自训的若干 DFlash 2 模型。

### 9.2 DSpine（Coming Soon）

![DSpine：用 LM head / codebook 提示将选 token](slides/29_dspine_idea.webp)

![Re-embed 太贵 → PCA 降维 codebook](slides/30_dspine_reembed_cost.webp)

- 想法：让各层「提前知道」hidden 对应哪个 token——从原 embedding 建 **codebook**，每层注入；  
- 若每层做全词表 re-embed **极贵**；他们用对全 vocab 的 **PCA** 降维 codebook，使每层查找可负担；  
- PR 进行中。

### 9.3 H-Spec（Coming Soon，Red Hat 实习产出）

![H-Spec：复用 verifier KV + Mamba-2](slides/31_hspec_idea.webp)

![H-Spec backbone 结构](slides/32_hspec_backbone.webp)

![H-Spec 吞吐—交互性曲线](slides/33_hspec_throughput.webp)

- 作者背景：Red Hat 实习生 **Wei Fan** 等工作；  
- 痛点：DFlash 系自带 **独立 KV cache**，长上下文时额外成本高；  
- 想法：**原地复用 verifier 的 KV**，降低开销；若只复用 KV、不做 DFlash 那套投影，信息不够 → 再注入 **verifier 最后一 token、跨层融合后的 last hidden state**（比 DFlash / Eagle 3 那套多路 hidden 更便宜），用来初始化 **Mamba-2**；  
- 层型大致：**Mamba-2 → MLP → Mamba-2 → Attention → MLP …**，并与 target **共享 KV**；  
- 正在合入 **vLLM + Speculators**；初步吞吐—交互性曲线好看，但口播提醒：演示基座 **Qwen3** 很小很便宜，小 speculator 会显得特别亮眼——需更大模型再验证。

---

## 10. 算法路线图与社区号召

![Roadmap：每周新方法与三份 PR](slides/34_roadmap.webp)

屏幕 / 口播：

- 新方法几乎每周都有；  
- **DSpine / H-Spec / LiLiCorr** 的 PR 已开；  
- 正在系统比较各方法：**多付一点末端算力 → 换更高接受率**，但存在不同 trade-off；  
- 团队测不完「方法 × 超参」全组合——欢迎把有趣结果发到 **Open Research Hub**；想落地某篇论文可直接联系并开 PR。

交棒 Helen：**tips、tricks，以及要避开的坑**。

---

## 11. 训练 tips：Muon、SWA、hidden-states、regen-data、D-PACE、adaptive

![Tips, Tricks & Lessons Learned 分隔页](slides/35_tips_tricks_title.webp)

### 11.1 Muon vs AdamW

![Muon 与 AdamW 在两模型上的 LR–KL 曲线](slides/36_muon_vs_adamw.webp)

- 扫描优化器后：**Muon** 在更低 **KL-loss**、更好 speculator 上整体明显优于 **AdamW**；  
- 图示 **Qwen3-8B DFlash** 与 **Laguna-XS.2 DFlash**：Muon 在更宽 LR 范围内稳住更低 loss；AdamW 常在某个 sweet spot 后回升；  
- 当前默认 LR 来自扫参；仍会针对不同 loss / 模型继续扫。

### 11.2 SWA vs Full Attention（长上下文）

![滑动窗口注意力保住长上下文接受长度](slides/37_swa_vs_full_attention.webp)

长期反馈：模型在 **超长上下文 agentic** 场景接受率掉得厉害。假设：**Sliding Window Attention（SWA）** 能缓解——实验确认。

- 图为约 **Gemma 4 31B** 系列（口播；以屏幕模型名为准）：横轴上下文 **1k→36k**，纵轴 **mean acceptance length**；  
- **Full attention** 随上下文崩塌（约 **2.45 → ~1.25**）；**SWA** 在长上下文仍稳住约 **~2.2**；  
- 更新的模型已用 **MRCR** 等评到 **百万级** 上下文，接受长度仍能维持。

### 11.3 Hidden-states 层选择

![层选择几乎无差的一组曲线](slides/38_hidden_states_layer_selection_1.webp)

![Laguna 等「怪模型」上后几层更好](slides/39_hidden_states_layer_selection_2.webp)

![层选择差异可达的显著幅度](slides/40_hidden_states_layer_selection_3.webp)

高频问题：从 verifier 抽 hidden 时 **选哪几层**？

- 长期以来更像「艺术」而非公式；  
- 有的模型：均匀抽 **5** 层、偏下层 **5** 层、均匀 **3**、偏下 **3**——基线差异很小；  
- **Laguna** 这类「怪」模型：实验里 **最后 4 层** 作输入最好；  
- 经验观察：**包含一些 full-attention 层** 通常有帮助；**中后段** hidden 往往不错；  
- 实操建议：正式烧训练算力前，先做 **30k–100k** step 量级的小 ablation，试 **3–4** 组层组合；团队也按模型个案调，并继续找更「有公式」的答案。

### 11.4 Regen-data distillation

![用更大同族模型再生数据](slides/41_regen_data_distillation_1.webp)

![在 GPT 120B / 20B 等上的类似现象](slides/42_regen_data_distillation_2.webp)

- 若小模型本身像是从同族大模型 **蒸馏** 出来的：用 **大模型重新生成（regen）的数据** 训小模型的 drafter，常能涨点；  
- 例：用更大模型（口播提到约 **35B** 一档）再生数据再训；在 **GPT 120B / GPT 20B** 组合上也看到类似；  
- 若不确信族谱关系，这是 **有风险** 的尝试——当作可选彩蛋，不是无脑默认。

### 11.5 D-PACE：不要和 DSpark 默认叠

![D-PACE 在 DSpark 上全面回归](slides/43_dpace.webp)

- **D-PACE** 在 **DFlash / DFlash 2** 上曾表现不错；  
- 与 **DSpark** 叠在一起时，**各类任务全面回归**（相对普通 CE + 相关 TV/KL 损失）；  
- **默认关闭**；不推荐在 DSpark 上开。

### 11.6 Adaptive speculative decoding / verification

![Adaptive verification 的吞吐—交互性 Pareto](slides/44_adaptive_spec_decoding.webp)

- 思想源自 DSpark **confidence head**：投机解码是用算力换速度；在 **高并发、已算力打满** 时，固定投机甚至可能 **有害**；  
- 目标：让投机解码能 **安全默认打开**；  
- **Adaptive verification** 已对团队所有算法启用：drafter 不自信时 **直接跳过 verify**；  
- 屏幕曲线：DeepSeek-V4-Pro-0813、**TP8**、cudagraph capture **4096**、**880×2048** 输出；**adaptive** 曲线整体压过各种 **fixed k** 与 **no spec**；  
- 尤其在高并发更明显——请大家实测。

---

## 12. 训练优化：量化状态、Mooncake、fused loss、离线小优化

![Training optimization 分隔页](slides/45_training_optimization_title.webp)

Helen：GPU 小时很贵，要让训练 **更省显存、更快**。

### 12.1 量化 hidden states（离线）

![INT8 等量化 hidden 几乎无损](slides/46_quantized_hidden_states_1.webp)

![存储减半的直观对比](slides/47_quantized_hidden_states_2.webp)

- 若能预先抽出 hidden 存盘：**量化 hidden states** 可大幅砍存储；  
- **INT8** 几乎 **lossless**，可视为「免费减半」；更激进量化可能有轻微损失。

### 12.2 Mooncake：跨节点给万亿 verifier 传 hidden

![Mooncake zero-copy 与 async 时序](slides/48_mooncake_zero_copy.webp)

痛点：为 **Kimi K3** 这类 **万亿参数** 训 drafter——verifier 单卡 / 单节点塞不下，需要 **多节点 serve**，trainer 在另一节点，双方要共享 hidden（drafter 以 verifier hidden 为条件）。

方案：接入与 KV 传输同款的 **Mooncake store**：

1. Trainer dataloader 向 vLLM verifier 发 **并发 HTTP** 抽 hidden；  
2. 返回 **handle + tensor manifest**；  
3. `put_from` 读 verifier **pinned buffer** 写入 Mooncake；  
4. `get_into` 填 trainer **pinned buffer**。

优化：

- **Zero-copy**：去掉 Mooncake 自己那份拷贝，省内存、降传输时间；  
- **Async**：以前串行「抽完再发下一个」，现可同批异步发出，让 vLLM 侧消化。

屏幕数字（跨节点 RDMA，**587 MB** sample）：

| 操作 | 优化前 → 后 |
| --- | --- |
| Put | **208 → 40 ms** |
| Get + delete | **253 → 38 ms** |

### 12.3 Fused-loss：别物化整表 vocab logits

![Fused-linear loss：13.9GB → 2.2GB](slides/49_fused_loss_optimization.webp)

DFlash 族训练要算巨大中间张量。口播例：约 **124** 个 anchor × block **16** → 约 **16k × V** 的矩阵，若完整物化再反传，显存爆炸。

做法：**分块**投影与打分；logits 在显存里时立刻算 KL，并把梯度留在 **hidden 空间**，随即丢掉 logits。

屏幕（DFlash KL loss head on **MI350P**）：

| Implementation | Peak | Forward + backward |
| --- | ---: | ---: |
| Fused baseline | **13.9 GB** | 101.5 ms |
| Both heads（优化后） | **2.2 GB** | 102.2 ms |

峰值暴降，前后向时间几乎不变。

### 12.4 离线小优化 + agent 循环

![Offline Optimization 页](slides/50_offline_optimization.webp)

还有一堆边角优化：团队甚至用 **agent 循环**自动抠训练效率——Helen 认为这是 agentic 工具的有趣用法。

---

## 13. 未来工作与资源入口

![Future work 三块](slides/51_future_work.webp)

1. **Modular Training**  
   - 算法爆炸且彼此共享大量组件 → 从「按算法竖井」转向 **模块化**；  
   - 例：用已有 **DFlash checkpoint warm-start** 便宜训出 DSpark；或任意组合（DFlash 2 backbone + LiLiCorr selector、DSpine backbone + XPress selector…）；  
   - 贡献者只需改一个模块，影响面覆盖各算法。  
2. **Open Research Hub**：文档站点公开 ablation / 结果，欢迎社区贴实验、提问、新算法。  
3. **Finetune Recipe**：继续加强面向 **agentic** 场景的微调配方。

![Learn More and Get Involved](slides/53_learn_more.webp)

入口汇总（屏幕）：

- Speculators：https://github.com/vllm-project/speculators/  
- Slack：`#sig-spec-decode`、`#speculators`  
- SIG：**每周四 15:30 ET**（本场 Office Hours 之后）  
- HF Collection：https://huggingface.co/collections/RedHatAI/speculator-models  

![Keep building with us](slides/54_keep_building.webp)

常规号召：评论/审 PR、参与 RFC、找 good first issue；加入 `slack.vllm.ai`；订阅 Red Hat AI Developer Newsletter；使用 Red Hat AI learning hub。

---

## 14. Live demo：DFlash 2 并排对照

![Demo 分隔页](slides/52_demo_title.webp)

Helen：Speculators 团队的 Office Hours **不会不做 demo**。

![并排解码进行中：右侧 DFlash2 已完成](slides/57_demo_side_by_side_mid.webp)

![并排接近结束时的对照](slides/58_demo_side_by_side_done.webp)

设置（口播 + 画面）：

- **左**：纯 **Qwen3.8-7B**（画面标题 WITHOUT spec-dec），vLLM 服务；  
- **右**：同模型 + **RedHat DFlash 2** 投机解码；  
- 同一 prompt（画面：**Implement malloc in C**），同时开跑。

观测：右侧很快跑完；左侧仍在缓慢吐 token。Helen 强调——与量化等 **有损** 优化不同，投机解码在正确实现下是 **完全 lossless**：两边文本应与 verifier 分布一致，拿到的是 **纯速度**。

画面中段一例指标（demo 进行中快照，**以当时屏幕为准**）：

| | WITHOUT | WITH RedHat DFlash2 |
| --- | ---: | ---: |
| time | ~9.66 s（仍在跑） | ~4.85 s（已 done） |
| tokens | 497 / 1000 | 1000 / 1000 |
| tok/s | ~51.5 | ~206.5 |
| ttft | ~87 ms | ~93 ms |

随后导向仓库：**请 star**、来 Slack 提问、周四 SIG 带结果来、试用 HF 上「可能是最多」的公开 speculator 合集。

![Thank you — see you on December 3](slides/55_thank_you.webp)

---

## 15. Q&A 全记录

### 15.1 水印（watermarking）会不会打穿接受率？训练无关方案？

听众：结构化水印场景下接受率往往上不去；有训练向与 **training-free** 两类对策。若要换多种水印，不想反复重训 speculator——有没有更优的 **training-free** 经验？是否见过水印明显伤害接受长度？

回应要点：

- Megan / Helen 建议找团队里做水印的同事（口播点名 **Simon Vetter** 一类拼写，**以 Slack / 屏幕为准**），vLLM Slack 可联系；认为相关问题「大体已有解法」；  
- 这与 **structured outputs / tool calling** 同类：水印可能在某个位置把 token 从「必须是 X」拧开；  
- Michael 补充：水印影响通常被 **摊还**——不是每个 token 都打，可能每隔 **16 / 32** 个才动一次，故对 **acceptance length** 的拖累有限。

### 15.2 有没有类似 vLLM recipes 的训练配方？

听众：有 GPU / 大集群时，训练新模型有没有像 **vLLM recipes** 一样可直接跑的配方？

Helen：

- 各算法训练的 **默认超参就是推荐设置**；  
- 若要极致调优：她在给库加 **「scale」**——让 **agent** 在正式训练前 **提示你该跑哪些 ablation**（层选择等），以拿到最佳结果。  
Michael：该组模型产出很快，自己常能直接找到关心底座上已有的 speculator。

### 15.3 想找人讨论公司内优化向 PR

**Estefania**（口播；公司 **League**）：想对接 vLLM 侧讨论公司在用的重要优化 PR。

Michael：可直接发邮件 **`mgoin@vllm.ai`**（口播字母；**以屏幕 / 其公开邮箱为准**）。

收尾致谢 Megan / Helen 与听众；下次见。

---

## 16. 工程经验

1. **投机解码换的是「少搬大权重」**：付一点 draft / verify 算力，换内存带宽；高并发已算力打满时，必须靠 **adaptive verification** 等机制才能「默认安全打开」。  
2. **并行 draft 的核心矛盾是离散选择未注入后续位置**：所有新算法本质都在修 **quack–moo**——要么末端 selector / refiner，要么改 backbone 混合与 codebook / 共享 KV。  
3. **DSpark 不要存 V²**：低秩 Markov + confidence head（CE + BCE）是可落地组合；与 **D-PACE** 默认不要叠。  
4. **训练默认先试 Muon**：同 LR 扫描下 KL 与最终接受率通常优于 AdamW；再按模型细扫 LR / loss。  
5. **长上下文 agentic：优先 SWA**：full attention 的接受长度会随上下文崩；用 MRCR 等评到百万级再发模型。  
6. **Hidden 层选择先花 30k–100k 做 3–4 组 ablation**：没有万能公式；中后段 + 少量 full-attn 层是合理先验；Laguna 类模型可能就是「最后几层」。  
7. **同族蒸馏小模型可试 regen-data**：用更大同族模型再生数据训 drafter；族谱不清时当高风险实验。  
8. **万亿 verifier 训练靠 Mooncake 传 hidden**：zero-copy + async HTTP，把 put/get 从数百毫秒打到约 **40 ms** 量级（屏幕 587 MB 样本）。  
9. **Fused-linear loss：切块、梯度留在 hidden 空间**：避免物化 `N×V` 全表；峰值可从约 **14 GB → 2 GB** 而时间几乎不变。  
10. **模块化训练是赶上算法爆炸的工程解**：warm-start、任意 backbone×selector 组合、Open Research Hub 共享 ablation——比竖井式「一算法一仓库」可持续。

---

## 17. 数字核对与口播勘误

| 主题 | ASR / 口播易错 | 校正（屏幕 / 官方页优先） |
| --- | --- | --- |
| 项目名 | VLM / BLM / dlm | **vLLM**；分布式项目 **llm-d**（口播 LLMD） |
| 主持名 | Sasha | **Saša Zelenović**（口播 Sasha） |
| 优化器 | neural | **Muon**（vs **AdamW**） |
| 算法名 | D Spark / Express / Lily Core / D Spine / H Spec / DeFlash | **DSpark / XPress / LiLiCorr / DSpine / H-Spec / DFlash / DFlash 2** |
| 损失技巧 | D Pace / T-paste | **D-PACE**（DFlash 可用；**勿默认用于 DSpark**） |
| 硬件 | Vera Ruben / MI 355X / GB 300 / VR 200 | **Vera Rubin**、**MI355X**、**GB300**、**VR200 NVL72** |
| FlyDSL | Fly DSL / Q DSL | **FlyDSL**；对照 NVIDIA 侧 CuTeDSL/CUTLASS 类 DSL（口播） |
| v0.34 统计 | — | **1,061** commits / **412** contributors / **120** first-timers（屏幕） |
| KV UX | KD/KB cache、gpu memory utilization | **Extensible KV cache**；尽量不再设 **`gpu_memory_utilization`** |
| Model Runner | V1/V2 | **本版移除 Model Runner V1**；默认 **block size 64** |
| DSpark V² 例 | 「23 billion」「20×」 | 表：**Qwen3-4B** 全矩阵 **23.085B**（屏幕） |
| Acceptance 表 | — | 表值为 **mean acceptance length**，非 speedup |
| Mooncake | VRAM extraction | **vLLM verifier** 抽 hidden + **Mooncake**；Put **208→40 ms**，Get+delete **253→38 ms**；样本 **587 MB** |
| Fused loss | 14 GB / 2.2 / 101 ms | Peak **13.9 → 2.2 GB**；**101.5 → 102.2 ms**（屏幕 MI350P） |
| Demo 模型 | QNN 3.8.7B | **Qwen3.8-7B** + **RedHat DFlash 2**（以屏幕为准） |
| 合作方 | Infracct | **Inferact**（Kimi K3.1-Pro-DSpark 模型卡） |
| 实习生 | Wei Fan | **Wei Fan**（H-Spec；口播） |
| 邮件 | mgoiin @ vlm.ai | 口播 **`mgoin@vllm.ai`**（**以本人公开邮箱为准**） |
| 水印同事 | Simon Vettner | 口播近似 **Simon Vetter**；**请在 Slack 核实拼写** |
| 投影片 | — | https://docs.google.com/presentation/d/1umt4WficFSuHlhgm7La9bSwROSdeRDDAMGX0b-SWO_0 |

**说明**：自动字幕有滑窗重复与专名幻觉；笔记语义以 **官方 55 页幻灯片 + 校正后口播 + 视频 demo 画面** 为准。幻灯片来自 Google Slides 导出 PDF 再放大至 **1920×1080**；demo 三帧来自 **1280×720** 源视频全幅放大，**未左右裁切**。

---

## 18. 本场关键链接速查

- 视频：https://www.youtube.com/watch?v=yV6Wb9mDq8U  
- 播放列表：https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3  
- 投影片：https://docs.google.com/presentation/d/1umt4WficFSuHlhgm7La9bSwROSdeRDDAMGX0b-SWO_0  
- 报名 / 往期：https://vllm.ai/office-hours  
- Speculators：https://github.com/vllm-project/speculators  
- HF 合集：https://huggingface.co/collections/RedHatAI/speculator-models  
- FlyDSL 博文：https://vllm.ai/blog/flydsl-monokernels  
- Vera Rubin / DeepSeek-V4.1-Flash 博文：https://vllm.ai/blog/deepseek-v41-flash-vera-rubin  
- Slack：https://slack.vllm.ai （`#sig-spec-decode`、`#speculators`）  
- v0.34 安装：`pip install vllm==0.34.0`  

---

## 19. 附录：本场时间线

| 时间（约） | 内容 |
| --- | --- |
| 0:00–1:52 | Sasha 开场；感恩节休整；#62 / #63 预告；介绍 Michael / Megan / Helen |
| 1:52–10:40 | vLLM 生态速览；FlyDSL mono kernels；DeepSeek-V4.1-Flash on Vera Rubin |
| 10:40–14:57 | v0.34：统计、Extensible KV、MR V2 only、Blackwell/ROCm、spec API |
| 14:57–21:11 | Speculators 议程；投机解码动机；DFlash；quack–moo；两条修复路线 |
| 21:11–37:25 | DSpark / XPress / LiLiCorr / DFlash 2 / DSpine / H-Spec；roadmap |
| 37:25–51:14 | Muon、SWA、层选择、regen-data、D-PACE、adaptive；量化 HS、Mooncake、fused loss；未来工作 |
| 51:14–53:32 | Qwen3.8-7B ± DFlash 2 并排 demo；资源入口 |
| 53:32–59:04 | Q&A：水印、recipes/ablation agent、邮件对接；收尾 |

---

*笔记整理自 2026-11-19 场次（YouTube 上传 2026-11-23）；算法实现、默认超参与 vLLM / Speculators 版本持续演进，落地前请核对当前仓库文档、模型卡与 release notes。*
