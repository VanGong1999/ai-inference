# Training Agents 2：模型蒸馏实战｜学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场 Hugging Face 直播课全部要点（蒸馏四轴、硬/软标签、白盒/黑盒、离线/在线、**off-policy logit KD** → **on-policy GKD** → **自蒸馏**，以及用 **TRL `GKDTrainer`** 在 **HF Jobs** 上复现实验）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Training Agents 2: Live tutorial on model distillation for training custom agents.** |
| 视频 | https://www.youtube.com/watch?v=GZT_oNQnLV4 |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 4**；系列 Class 2） |
| 时长 | **约 1:08:09**（本地 `ffprobe` **4088.66 s**） |
| 上传日期 | **2026-07-08**（YouTube `upload_date` **20260708**） |
| 主讲 | **Ben Burtenshaw**（口播自称 Ben；仓库 `burtenshaw/training-agents`）× **Sergio Paniego**（实验 / Trackio / HF Jobs 演示） |
| 官方投影片 | Google Slides：[Agentic Distillation](https://docs.google.com/presentation/d/1Vo1AOj1FRemm2NrC9z2RspeJC9VInflQiKeSzr11Kw4/edit?usp=sharing)（导出 PDF **34** 页，**16:9**） |
| 代码 / 教程 | https://github.com/burtenshaw/training-agents · Class 2 教程 `tutorials/02-distillation/` |
| 脚本（Hub） | https://huggingface.co/sergiopaniego/pi-mono-youtube-livestream-2-scripts |
| 数据 | https://huggingface.co/datasets/sergiopaniego/pi-mono-chat |
| 合集 | https://huggingface.co/collections/sergiopaniego/training-agents-class-2-distillation |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 01:04 | Introduction to the stream and distillation for training agents |
| 02:51 | Overview of the session’s running order（off-policy vs on-policy） |
| 04:06 | Three main phases：pre-training / mid-training / post-training |
| 05:22 | Why distillation is useful for smaller, efficient models |
| 06:01 | Recap of SFT and how it fits into distillation |
| 08:31 | Four axes：Signal, Data, Timing, Teacher |
| 09:56 | Hard labels vs Soft labels（SFT vs logit distillation） |
| 12:50 | Comparing RL, off-policy learning, and on-policy learning |
| 17:16 | Deep dive into off-policy distillation |
| 20:00 | Implementing off-policy distillation in TRL（GKD trainer） |
| 26:40 | Reproducing experiments：smaller coding agent via distillation |
| 32:01 | Deep dive into on-policy distillation and reverse KL |
| 38:49 | Setting lambda and beta for on-policy distillation in TRL |
| 48:37 | Self-distillation（Simple / SDPO / SDFT） |
| 56:52 | Limits and ceilings of distillation |
| 58:12 | Final recap；transition to future RL sessions |
| 59:51 | Q&A：multi-teacher、closed-model distillation 等 |

**字幕说明**：YouTube 自动字幕经 **yt-dlp 遇 HTTP 429**、TubeAlfred **额度不足（0 credits）**、timedtext **429** 未能直下。本笔记口播依据本地对音轨的 **faster-whisper（small.en）分块转写**（8 分钟切块 + 温和 VAD）。口播常见听写误差（**Qwen**→Quen、**GKD**→G K D、**TRL**→TRO/IT error、**Trackio**→Tracayo、**pi-mono**→Py mono、**Nemotron**→Nematron、**DeepSeek**→DeepSeq、**DAgger**→Dagger、**SDPO**→STPO、**self-distillation**→self-destination/selfbraska、**logits**→log its、**lmbda**→lambda/land 等）。术语、超参、数字与专名 **以课堂画面与[官方投影片](https://docs.google.com/presentation/d/1Vo1AOj1FRemm2NrC9z2RspeJC9VInflQiKeSzr11Kw4/edit?usp=sharing) / Hub README 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Training Agents **Class 2（蒸馏）**。不含 Class 1 的完整 SFT-on-traces 推导，也不含后续 GRPO / environments 专场正文（本场会桥接到它们）。

**画面说明**：截图优先取官方投影片导出后的 **1920×1080** 完整帧（未左右裁切、未裁白边）；开场双人摄像头与个别直播画面亦为源视频 **1920×1080** 完整帧（左侧常为讲者窗，主区为投影片）。

---

## 目录

1. [开场与本场路线](#1-开场与本场路线)
2. [训练三阶段与 Class 1 回顾](#2-训练三阶段与-class-1-回顾)
3. [什么是蒸馏](#3-什么是蒸馏)
4. [蒸馏四轴](#4-蒸馏四轴)
5. [硬标签 vs 软标签；白盒 vs 黑盒；离线 vs 在线](#5-硬标签-vs-软标签白盒-vs-黑盒离线-vs-在线)
6. [象棋类比：RL / Off-policy KD / OPD](#6-象棋类比rl--off-policy-kd--opd)
7. [Off-policy 蒸馏与 GKD 旋钮](#7-off-policy-蒸馏与-gkd-旋钮)
8. [TRL 实作与 Qwen / Gemma 实验](#8-trl-实作与-qwen--gemma-实验)
9. [On-policy 蒸馏与反向 KL](#9-on-policy-蒸馏与反向-kl)
10. [lambda / beta、MOPD / GOLD、蒸馏当 RL](#10-lambda--betamopd--gold蒸馏当-rl)
11. [自蒸馏：Earlier / Privileged / Best-samples](#11-自蒸馏earlier--privileged--best-samples)
12. [蒸馏天花板与 TRL 支持一览](#12-蒸馏天花板与-trl-支持一览)
13. [收束与 Q&A](#13-收束与-qa)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [本场关键链接速查](#16-本场关键链接速查)

---

## 1. 开场与本场路线

![Hosts intro](slides/00_hosts_intro.webp)

两位主讲：**Ben**（左）与 **Sergio Paniego**（右）。这是 **Training Agents** 系列第 **2** 场直播：用 coding agent 设计、跑、监控、复盘后训练实验，同时把模型训成更好的 agent。

![Title](slides/01_title_class2.webp)

投影片标题页：**TRAINING AGENTS · Class 2: distillation**。

![We will cover](slides/02_we_will_cover.webp)

**本场覆盖**：

- 理解 **model distillation**，以及它在「训 agent」管线里落在哪；
- **一张总地图**：从「教师数据上的 SFT」→ **on-policy** → **自蒸馏**；
- 每一种怎么用 **TRL** 跑起来。

口播补充：Ben 先给概念总览；Sergio 侧重 **off-policy** 实验复现；随后 Ben 讲 **on-policy**；再回到自蒸馏与答疑。鼓励边看边在评论区提问。系列前一集是 **SFT on agent traces**（Class 1）；本集可独立看，但建议先看 Class 1 作为「黑盒、离线、只模仿文本」的对照。

---

## 2. 训练三阶段与 Class 1 回顾

![Training phases](slides/03_training_phases.webp)

投影片把大模型生命周期画成三截：

1. **PRE-TRAINING**：通用能力——语言、推理、世界知识；
2. **MID-TRAINING**：领域知识——代码、医疗数据、内部文档等；
3. **POST-TRAINING**：定向行为——指令遵循、推理风格、聊天等。

在后训练盒子下面再挂三项：**SFT**、**distillation**（本场高亮）、**RL**。口播强调：蒸馏主要发生在 **post-training**，用来把小模型「训到会按你要的方式做事」。

![Where we are](slides/04_where_we_are.webp)

**Class 1 做到了什么**：用 agent 的 traces 做 SFT，让小模型学会 tool calls 与多轮循环。

- **Off-policy + black-box**：只看见专家写出的文本；
- **天花板是数据**：traces 里没有「学生自己犯错后再纠正」的轨迹，所以 **无法从自身错误中恢复**。

今日金句（投影片）：**Today: copy how the teacher thinks, not just what it said**——不只抄教师说了什么，还要抄教师 **怎么想**（分布 / 不确定性）。

---

## 3. 什么是蒸馏

![What's distillation](slides/05_whats_distillation.webp)

示意：**TEACHER**（大、贵、慢、强）——distill→ **STUDENT**（小、便宜、快、可本地）。

三大用途（投影片）：

1. **Compression**：更便宜但仍表现像大模型；
2. **Capability transfer**：在难任务上抬小模型；
3. **Data engine**：教师按需生成训练信号。

口播补充：教师 **不一定更大**——也可以是同尺寸的 **领域专家**；压缩、能力迁移、合成数据引擎，都落在「蒸馏」这个大帽子下。

![Distillation attacks](slides/06_distillation_attacks.webp)

投影片引用 Anthropic 公告 **Detecting and preventing distillation attacks**（画面日期 **23 Feb 2026**）。口播态度：**「蒸馏攻击」叙事偏单侧**；蒸馏是机器学习里很老的标准做法，可追溯到 **Hinton et al. 2015**（知识蒸馏 / 模型抽取相关语境）。对 API 或权重模型取 token / 输出再训另一个模型，多数时候是 **实用工程**，几乎所有实验室都会用；**不必然等于恶意**。

---

## 4. 蒸馏四轴

![Four axes](slides/07_four_axes.webp)

整场课的「坐标系」——四条双向轴（投影片手写风）：

| 轴 | 一端 | 另一端 |
| --- | --- | --- |
| **SIGNAL** | sequence（文本字符串） | logits（完整分布） |
| **DATA** | off-policy（教师状态） | on-policy（学生状态） |
| **TIMING** | offline（预先算好） | online（教师在环） |
| **TEACHER** | separate model | self（teacher = you） |

读论文标题时，几乎总是在这四轴上选点。后面所有方法（SFT / logit KD / GKD / 自蒸馏）都可以钉回这张图。

---

## 5. 硬标签 vs 软标签；白盒 vs 黑盒；离线 vs 在线

![Hard vs soft labels](slides/08_hard_vs_soft_labels.webp)

**同一份数据，每 token 的训练信号量差很多**：

- **Hard label: SFT**：目标是单个 token id；损失把全部概率压到它上，其它 token **同等错误**；
- **Soft label: distillation**：目标是教师的 **完整下一 token 分布**；学生还学到「哪些几乎对」「哪些绝不可能」——教师的 **不确定性**。多出来的那部分常称 **dark knowledge（暗知识）**。

![White-box vs black-box](slides/09_whitebox_vs_blackbox.webp)

- **SEQUENCE KD · black-box**：教师只给文本 tokens → 学生对硬标签做交叉熵。只要能拿到字符串（含闭源 API）就能做；
- **LOGIT KD · white-box**：教师给出完整 next-token 分布（例：`return` 之后 `s[::-1]` 0.55 / `reversed(s)` 0.25 / …）→ 学生匹配分布。需要 **开放权重 + 对齐的词表/tokenizer**（同家族也不保证 vocab 完全一致，见后文坑）。

![Timing](slides/10_timing_offline_online.webp)

**教师信号何时算？**

- **OFFLINE · precomputed**：训练开始前教师写好 `dataset + labels/logits`，学生只吃 **存好的信号**；
- **ONLINE · teacher in the loop**：每步学生生成新序列，教师 **现场打分**（fresh sequences / fresh signal every step）。

---

## 6. 象棋类比：RL / Off-policy KD / OPD

![RL vs off-policy vs OPD](slides/11_rl_vs_offpolicy_vs_opd.webp)

三栏类比（投影片）：

| | RL: play, no coach | Off-policy KD: study the master | OPD: coach grades your games |
| --- | --- | --- | --- |
| 在做什么 | 你自己下棋 | 看特级大师注解棋谱 | 你下，教练逐步批 |
| 信号 | 整盘只知输赢 | 每步都有讲解，但是 **你很少走到的局面** | 对你 **自己走错的步** 也有稠密反馈 |
| 标签 | **on-policy · sparse** | **off-policy · dense** | **on-policy · dense** |

![Distillation landscape](slides/12_distillation_landscape.webp)

二维地图：

- 纵轴 **SAMPLING**：下 off-policy → 上 on-policy；
- 横轴 **REWARD SIGNAL**：左 sparse → 右 dense；
- **RL** 在左上（on-policy + sparse）；**ON-POLICY DISTILLATION** 在右上（on-policy + dense）；**SFT** 在右下附近（相对 off-policy + dense）。

口播：这就是为什么训 agent 时 **蒸馏特别有吸引力**——你既想要「在自己轨迹上学习」，又想要「逐步稠密信号」，而不只是终局一个标量奖励。

---

## 7. Off-policy 蒸馏与 GKD 旋钮

![Section Off-Policy](slides/13_section_offpolicy.webp)

![Teacher writes](slides/14_offpolicy_teacher_writes.webp)

金句：**The teacher writes, the student imitates.**

流程（投影片）：**Prompts** → 冻结的 **TEACHER 4B** 写数据 → **Fixed dataset**（教师 tokens = 教师状态）→ **STUDENT 0.6B** 用 **forward KL / 每 token CE（软标签）** 学习。学生训练时 **不生成**；生成全是教师干的。

![Upgrade of Class 1 SFT](slides/15_offpolicy_upgrade_sft.webp)

**直接升级 Class 1 的 SFT**：

- **Sequence KD**：教师生成文本，学生对其 SFT（天然 off-policy）；
- **Logit KD**：在同一批数据上匹配教师全分布（**forward-KL**，`lmbda=0`）。

同一套 logit 信号若把 `lmbda>0` 挪到学生自己采样，就变成 on-policy 蒸馏。**只有黑盒访问时，你被卡在 sequence-level。**

![One recipe: GKD](slides/16_gkd_one_recipe.webp)

**Generalized Knowledge Distillation（GKD）**：一个目标扫完整谱。

- **`lmbda`（数据从哪来）**
  - `0` = 教师数据（off-policy）
  - `1` = 学生自己生成（on-policy）
- **`beta`（哪种散度）**
  - `0` = **forward-KL**（尽量盖住教师考虑过的一切）
  - `0.5` = **JSD**（折中）
  - `1` = **reverse-KL**（盯教师的 top 选择 / mode-seeking）

**同一个 `GKDTrainer`**：只拧旋钮，就能从 off-policy logit-KD 走到 on-policy GKD。

---

## 8. TRL 实作与 Qwen / Gemma 实验

![Off-policy in TRL](slides/17_offpolicy_in_trl.webp)

最小代码心智模型（投影片；`trl.experimental.gkd`）：

```python
from trl.experimental.gkd import GKDConfig, GKDTrainer
args = GKDConfig(
    lmbda=0.0,  # off-policy: fixed teacher data
    beta=0.0,   # forward-KL
)
trainer = GKDTrainer(model=student, teacher_model=teacher, args=args, ...)
trainer.train()
```

![Qwen off-policy sweep](slides/18_offpolicy_qwen_sweep.webp)

![Live sweep slide](slides/18b_live_trackio_or_code.webp)

**示例实验（说明性小跑，非冲榜）**：

| 项 | 值 |
| --- | --- |
| Student | **Qwen3-0.6B** |
| Teacher | **Qwen3-4B**（冻结） |
| 数据 | **pi-mono** coding-agent traces → `sergiopaniego/pi-mono-chat` |
| 硬件 | **1× A100**，**HF Jobs** |
| 学习率扫 | **1e-5 / 2e-5 / 5e-5** |
| 日志 | Trackio：`sergiopaniego/c2-offpolicy-trackio` |
| 产物 | `sergiopaniego/qwen3-0.6b-pimono-logit-kd-*` |

口播强调：真实场景会把 **Class 1 的 Gemma coding agent** 从更强的 **域内教师** 蒸馏下来；本场用 **同家族 Qwen3** 只是为了让白盒 logit KD 好跑（**同 vocab**）。教程 README 写明：同家族也不保证 vocab 对齐（例：Qwen2.5-0.5B 与 7B 词表可差一截）；多模态 **Gemma-4 / Qwen3.5** 的 `ForConditionalGeneration` 也不被 `GKDTrainer` 当普通 CausalLM 直接加载。

![Gemma off-policy](slides/19_offpolicy_gemma_sweep.webp)

**Gemma 变体（off-policy）**：student `gemma-4-E2B-it` ← teacher `gemma-4-31B-it`（可 4-bit）。因多模态结构需 **单独脚本**，并对 `language_model` 子模块上 LoRA；**on-policy `generate()` 在 Gemma-4 + GKDTrainer 上会崩**，故 Gemma 线只做 off-policy 机制演示。开放教师是通才而非 pi-mono 专家 → **不是**「吊打 Class 1 闭源教师 SFT」的声明，看 held-out `eval/loss`。

![HumanEval MBPP](slides/20_humaneval_mbpp.webp)

**通用代码留存（Qwen，Inspect AI pass@1）**：

| 模型 | HumanEval | MBPP |
| --- | --- | --- |
| Qwen 0.6B base | **0.457** | **0.395** |
| + off-policy KD（最佳，lr **1e-5**） | **0.427** | **0.380** |

蒸馏目标是 **pi-mono**，通用代码略漂正常；**任务内信号看 Trackio 的 `eval/loss`**，不要用这张表当「蒸馏失败」证据。另：**off-policy 与 on-policy 的 loss 绝对值不可比**（固定数据上的 forward-KL vs 学生自生成上的 JSD/RKL），所以分两个 dashboard。

---

## 9. On-policy 蒸馏与反向 KL

![Section On-Policy](slides/21_section_onpolicy.webp)

![Student writes](slides/22_onpolicy_student_writes.webp)

金句：**the student writes, the teacher grades.**

循环（投影片示意；数字以屏幕为准，口播偶说「2B / 31B」作示意）：

1. **Prompts** → **STUDENT** 采样自己的 completion（**on-policy rollout**）；
2. 轨迹是 **学生自己的 token / 真实状态（含错误）**；教师 **从不生成**，只做一次 **prefill** 打分；
3. 冻结 **TEACHER** 对每个位置出分布；
4. 每 token **reverse KL**：`KL(student ‖ teacher)`，稠密 advantage ≈ **`log π_T − log π_S`**；
5. 更新学生，闭环。

口播：prefill ≠ decode；教师侧便宜。出处谱系提到 **DAgger** 与「带教师评估的迭代 SFT」；前沿配方里 **GLM-5.2、Qwen3、DeepSeek** 等都在用 on-policy 蒸馏。TRL 当前偏 **单轮**；完整多轮 agent rollout 放到后续 **GRPO / RL envs**。

![TRL taxonomy](slides/23_trl_taxonomy.webp)

TRL 方法动物园一瞥：Online（GRPO / RLOO / OnlineDPO / …）vs Offline（SFT / DPO / ORPO / …）；知识蒸馏区有 **GKD**、**MiniLLMTrainer** 等（⚡ experimental 等标记以屏幕为准）。

![OPD core shift](slides/24_opd_core_shift.webp)

**为何对训 agent 特别有意义**：学生在 **自己的轨迹** 上学习，修复 SFT 修不了的 **复合误差**；并桥接未来 GRPO——先行动，再拿反馈。

![Reverse KL](slides/25_reverse_kl.webp)

![Live on-policy](slides/25b_live_onpolicy.webp)

- **Forward KL · cover everything（mean-seeking）**：学生为了盖住教师双峰，会在教师概率≈0 的谷底仍放质量 → 「糊」；
- **Reverse KL · commit to one mode（mode-seeking）**：学生钉住教师某一个可达峰，**尽量不在教师≈0 处泄质量** → 更适合要 **干净、可执行行为** 的 agent。

口播：off-policy logit KD 常用 forward-KL；on-policy 演示常用 reverse-KL。真正调参时两者都可扫。

![On-policy in TRL](slides/26_onpolicy_in_trl.webp)

```python
from trl.experimental.gkd import GKDConfig, GKDTrainer
args = GKDConfig(
    lmbda=1.0,  # on-policy: the student generates
    beta=1.0,   # reverse-KL
)
trainer = GKDTrainer(model=student, teacher_model=teacher, args=args, ...)
trainer.train()
```

---

## 10. lambda / beta、MOPD / GOLD、蒸馏当 RL

口播调参建议：

- **先从极端值学**（`lmbda∈{0,1}`，`beta∈{0,1}`），再读论文、再扫中间值；
- 想多暴露教师难题局面 → 可把 `lmbda` **往下拧**（混入更多 off-policy）；
- 觉得 reverse-KL 太 mode-seeking、漏掉大块轨迹 → 可把 `beta` **往下拧**（更 mean-seeking / JSD）；
- **固定数据 / 模型 / eval**，一次只动旋钮。

![On-policy Qwen sweep](slides/27_onpolicy_qwen_sweep.webp)

同一套 Qwen3-0.6B ← Qwen3-4B、pi-mono、三学习率；**`lmbda=1`**。On-policy **受生成绑定**，更慢，故用 **`max_steps` / 更小 `max_new_tokens`** 卡住单卡小时级预算。Trackio：`c2-onpolicy-trackio`；模型：`qwen3-0.6b-pimono-gkd-*`。教程示例常用 **`beta=0.5`（JSD）** 做 on-policy 扫；投影片代码示例写 **`beta=1.0`（reverse-KL）**——以你实际脚本参数为准。

![MOPD and GOLD](slides/28_mopd_gold.webp)

继续推 on-policy 的两条路：

- **MOPD**（Multi-teacher On-Policy Distillation）：多教师同时蒸——**TRL 尚未内建**；
- **GOLD**（General Online Logit Distillation）：**跨 tokenizer** 对齐文本跨度再做 logit 蒸馏——TRL 有 **`gold`**，打破白盒页「必须同 tokenizer」的硬限制。

![Distillation as RL](slides/29_distillation_as_rl.webp)

对照：

| | Distillation | GRPO（后续场） |
| --- | --- | --- |
| 信号 | KD 距离 = **稠密、每 token** 奖励 | **稀疏标量**，整次尝试一个数 |

GKD 在 off/on-policy 数据之间插值，并可选散度；reverse-KL 阻止学生在教师无质量处铺开。TRL 关键词：`gkd` / `distillation` / `minillm`。

---

## 11. 自蒸馏：Earlier / Privileged / Best-samples

![Section Self](slides/30_section_self.webp)

![Self-distillation three ways](slides/31_self_distillation_three.webp)

金句：**the teacher is you.** 投影片三列（口播曾说图左右与口头命名可能对不齐，**以屏幕三列为准**）：

1. **EARLIER**：域适应 / 持续学习后，用 **域微调前的冻结 checkpoint** 当教师，对当前自己做 **reverse KL**——**找回丢掉的行为，同时保住新知识**（个性化 / continual learning）；
2. **PRIVILEGED**：**同权重两趟**——pass A：`prompt + hint` → 教师分布；pass B：仅 `prompt` → 学生分布；KL 把 B 拉向 A。hint 可以是正确 sibling demo、环境反馈、bug list（标注 **OPSD / SDPO**；口播举例「Cursor 训 Composer」一类特权信息故事）；
3. **BEST-SAMPLES**：生成 N 条 → verify/filter → 留最好的 → 再训练（rejection-sampling 味道；TRL 侧提到 **SDFT** 等）。

口播补充：自蒸馏让你在管线里 **管理 checkpoint 能力峰**（指令遵循、代码、STEM…）再拼回来；与 RL 在 process reward 附近会 **互相渗入**——后训练变成「管多种 loss / 多种奖励计算」。推荐读 **Nemotron** 类 tech report 里后训练拼 checkpoint 的可视化。TRL 文档每个 trainer 页常挂论文与示意图，适合动手入口。

---

## 12. 蒸馏天花板与 TRL 支持一览

![Ceiling is the teacher](slides/32_ceiling_is_teacher.webp)

- **蒸馏最多对齐教师**；要超越教师，信号必须来自 **reward / 环境**，不是另一个教师；
- 蒸馏 = 每 token 稠密目标；GRPO = 每次尝试一个稀疏标量；
- 能力阶梯示意：**SFT → Distillation → GRPO → RL envs**。

口播：自蒸馏借助特权信息 / 旧 checkpoint，有时能 **恢复或超过「当前自己」的某些能力**；但经典「强教师→弱学生」仍受教师上限约束。RL 的上限则在 **环境与奖励设计**。

![Support in TRL](slides/33_support_in_trl.webp)

| Method | Trainer（投影片） |
| --- | --- |
| Sequence-level KD | `SFTTrainer` / `gkd` |
| Logit KD, off-policy | `gkd` / `distillation`（`lmbda=0`） |
| On-policy KD（GKD） | `gkd` / `distillation`（`lmbda>0`） |
| Distillation as RL | `minillm` |
| Cross-tokenizer | `gold` |
| Self-distillation | `ssd` / `sdft` / `sdpo` |

---

## 13. 收束与 Q&A

![Recap](slides/34_recap_links.webp)

![Live recap](slides/34b_live_recap.webp)

**Recap 路径**：**SFT → off-policy logit KD → on-policy GKD → self-distillation**。同一学生（coding agent），信号逐步变丰；**天花板仍是教师**。下一场：**GRPO**。

合集 / 脚本 / 数据 / 六份 Qwen 模型 / 两个 Trackio 链接见投影片与文末速查表。

### Q&A 要点（约 59:51 起）

1. **「特级大师棋风 / 轨迹长度不同，学生学得动吗？」**  
   换成仓库机器人运货：强教师总能取货送达，弱学生总撞墙 → 教师轨迹对学生 **可能几乎无关**。此时纯 SFT / 离线蒸馏信息不足；稀疏 RL 也可能永远到不了奖励。更合理的是 **on-policy 蒸馏**（在自己状态上拿稠密 KL 信号），并重新评估教师是否匹配。

2. **「TRL 里多教师？」**  
   **未直接一键支持 MOPD**；前沿常用多教师 on-policy，可多阶段配方或 **扩展 trainer**。口播确认：多教师是前沿标配思路之一。

3. **「不同算法的 checkpoint 能混吗？」**  
   **能，而且这是蒸馏的超能力**：识别管线中各能力峰（STEM / code / instruction），再拼到用例上。没有唯一固定流水线；tech report 里常见「多层阶段堆叠」。管理上把问题拆成 **checkpoint × benchmark**，降低后训练心智负担。

4. **「闭源模型当教师？」**  
   可以，但落在 **黑盒 / 离线 / sequence 级**（SFT 或合成数据管线）；**拿不到 logits 就做不了本场这种白盒 on-policy logit 打分**。闭源也可当 judge 做合成数据筛选；相关关键词：**DEITA**、**WizardLM** 等；再接到 SFT / DPO / KTO 等 **离线** TRL 算法。

---

## 14. 工程经验

1. **先钉四轴再选算法**：SIGNAL / DATA / TIMING / TEACHER 各选一端，再决定黑盒 SFT 还是白盒 GKD。
2. **Class 1 SFT = 黑盒离线 sequence KD**：升级路径通常是同一数据上的 **logit KD（`lmbda=0, beta=0`）**，再考虑 on-policy。
3. **白盒前提**：开放权重 + **词表对齐**；同家族也要查 `vocab_size`。跨 tokenizer 看 **GOLD**。
4. **一个 `GKDTrainer` 两个旋钮**：`lmbda` 管 off/on-policy，`beta` 管 forward-KL / JSD / reverse-KL；先极端值再插值。
5. **Off-policy 快、on-policy 慢**：后者 generation-bound，务实用 `max_steps` / `max_new_tokens` 控预算；loss **跨方法不可比**，分 dashboard。
6. **看对指标**：任务内看 `eval/loss`；HumanEval/MBPP 这类通用集可能因分布偏移略降，不等于蒸馏无效。
7. **Gemma-4 等多模态**：别假设能直接塞进 CausalLM GKD；off-policy 可能要自定义加载 + LoRA 到 language 子模块；on-policy generate 可能直接炸。
8. **训 agent 优先想 OPD**：学生自己的错误状态上给稠密反馈，才能修复合误差；完整多轮仍要等 RL env / GRPO。
9. **自蒸馏 = checkpoint 资产运营**：记清「谁在哪个 benchmark 上好」，用 earlier / privileged / best-of-N 把能力拼回来。
10. **蒸馏有教师天花板**：要越教师，转 **可验证奖励 / 环境**；蒸馏与 RL 在 process reward 处会交融，配方是组合拳。
11. **闭源教师**：合成数据 + 离线偏好/SFT 可以；别幻想 API 吐 logits 做本场 GKD。
12. **用 coding agent 复现实验**：本系列示范用 agent 写 HF Jobs 脚本、扫 LR、推 Hub、看 Trackio——蒸馏课本身也是 agent 工作流课。

---

## 15. 数字核对与口播勘误

| 主题 | 口播 / ASR | 以屏幕 / 官方材料为准 |
| --- | --- | --- |
| 学生尺寸（off-policy 图） | 「0.5B / 0.30.6B」等含糊 | 投影片：**Qwen3-0.6B**；教师 **Qwen3-4B** |
| On-policy 示意图尺寸 | 「2 million / 2B」「31B」等 | 投影片示例框内数字；实验复现仍以 **0.6B←4B** 脚本为准 |
| `lmbda` / `beta` 拼写 | land / lambda | TRL 参数名 **`lmbda`**、**`beta`** |
| On-policy 演示 beta | 口播常说 beta=1（RKL）；教程示例常写 **0.5 JSD** | **以你运行的脚本 / README 为准** |
| Trackio / HF Jobs | Tracayo、chapter | **Trackio**；**HF Jobs**；**1× A100** |
| pi-mono | Py mono | **pi-mono** / `sergiopaniego/pi-mono-chat` |
| HumanEval / MBPP | 数字易糊 | base **0.457 / 0.395**；KD best **0.427 / 0.380**（lr **1e-5**） |
| 学习率扫 | — | **1e-5, 2e-5, 5e-5**（Qwen）；Gemma off-policy README 另有 **5e-5 / 1e-4 / 2e-4** |
| DAgger / Qwen3 / DeepSeek / Nemotron / SDPO | Dagger、Quen、DeepSeq、Nematron、STPO | 以投影片与论文名为准 |
| TRL 模块路径 | — | 投影片：`trl.experimental.gkd`（版本演进可能迁出 experimental） |
| 自蒸馏三列命名 | 口播曾说图左右对不上 | **以投影片 EARLIER / PRIVILEGED / BEST-SAMPLES 为准** |
| 多教师 | 「IT error」等 ASR 糊 | **TRL 不直接支持 MOPD**；可扩展 / 多阶段 |
| 时长 / 页数 | — | 视频 **~4089 s**；投影片 PDF **34** 页 |
| 上传日 | — | **2026-07-08** |

不确定、且无法从画面核对的数字或从句，一律标 **「以屏幕为准」**，不臆造口播内容。

---

## 16. 本场关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=GZT_oNQnLV4 |
| 播放列表 | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| 投影片 | https://docs.google.com/presentation/d/1Vo1AOj1FRemm2NrC9z2RspeJC9VInflQiKeSzr11Kw4/edit?usp=sharing |
| 系列仓库 | https://github.com/burtenshaw/training-agents |
| Class 2 合集 | https://huggingface.co/collections/sergiopaniego/training-agents-class-2-distillation |
| 训练脚本 | https://huggingface.co/sergiopaniego/pi-mono-youtube-livestream-2-scripts |
| 数据集 | https://huggingface.co/datasets/sergiopaniego/pi-mono-chat |
| Off-policy Trackio | https://huggingface.co/spaces/sergiopaniego/c2-offpolicy-trackio |
| On-policy Trackio | https://huggingface.co/spaces/sergiopaniego/c2-onpolicy-trackio |
| Gemma off-policy Trackio | https://huggingface.co/spaces/sergiopaniego/c2-gemma-offpolicy-trackio |
| Off-policy 模型（例） | https://huggingface.co/sergiopaniego/qwen3-0.6b-pimono-logit-kd-lr1e5 |
| On-policy 模型（例） | https://huggingface.co/sergiopaniego/qwen3-0.6b-pimono-gkd-lr1e5 |
| TRL | https://huggingface.co/docs/trl |
| HF 推理基础（prefill/decode） | https://huggingface.co/learn |

---

*本笔记仅覆盖 Training Agents Class 2（蒸馏）这一集。字幕为本地英文 ASR；公式、超参与专名以官方投影片与 Hub README 为准。*
