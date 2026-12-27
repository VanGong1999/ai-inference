# Training Agents Class 1：在 Agent Traces 上做 SFT｜学习笔记

> **目标**：不看视频、只读本笔记，也能跟完这场约 **1 小时** 的直播教程——从「用 coding agent 编排整条后训练流水线」的 meta 思路，到 **pi-mono traces → Gemma 4 E2B LoRA SFT → Trackio 选跑 → Inspect AI（HumanEval / MBPP）** 的每一步配置、代码与结果解读。重点已用 **加粗** 标出。
>
> 关键课件截图与课堂画面已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Training Agents: Live tutorial on how to fine-tune a coding agent for continual learning** |
| 视频 | https://www.youtube.com/watch?v=rNgUoH7Wbv8 |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 3**；系列 **Class 1 / Episode 1: SFT on agent traces**） |
| 时长 | **约 1:00:01**（本地 `ffprobe` **3600.08 s**） |
| 上传日期 | **2026-06-22**（YouTube `upload_date` **20260622**；课件写 **JUNE 22nd**） |
| 主讲 | **Ben Burtenshaw**（Hugging Face Developer Advocacy；口播 / 画面标签 **Ben B**） |
| 共讲 / 课件 | **Sergio Paniego**（同团队 DevRel；负责投影片讲解） |
| 评论区支援 | **Quentin Gallouédec**（**TRL** maintainer；口播 *Quentin Galludec*；本场偏安静、可答 TRL 问题） |
| 官方投影片 | https://docs.google.com/presentation/d/1hcGZ4U9TjZZzcGNbH2K6wYD45qwZTyo_gosCQsnHlnc/edit?usp=sharing （导出 **16** 页 PDF，笔记内嵌 **1920×1080**） |
| 代码仓库 | https://github.com/burtenshaw/training-agents （教程目录 `tutorials/01-sft-on-traces/`） |
| 直播 Trace | https://huggingface.co/buckets/burtenshaw/sft-on-traces/tree/example.jsonl |
| Trackio | https://huggingface.co/spaces/burtenshaw/youtube-livestream-1-gemma4-pi-mono-trackio （描述链接；仓库 README 亦记 `burtenshaw/pi-mono-sft-trackio`） |
| 数据 | https://huggingface.co/datasets/badlogicgames/pi-mono （**pi** agent harness 真实会话；作者 **Mario Zechner / badlogic**） |
| 基座模型 | **`google/gemma-4-E2B-it`**（口播常说 *Gemma 4 2B*；Hub id 以屏幕 / 脚本为准） |

**章节（视频描述；秒数取自 `info.json` chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction and welcome to the first class |
| 04:42 | Meet the team: Sergio and TRL maintainers |
| 05:36 | Exploring an agent trace |
| 06:22 | Using agents to train agents（meta） |
| 08:03 | Defining the prompt and training parameters |
| 08:45 | Selecting the dataset: real-world agent traces |
| 10:19 | Deep dive into SFT for agents |
| 16:42 | Understanding the agent “contract” and planning |
| 18:42 | Why train on traces? Learning the agent language |
| 21:56 | Anatomy of a trace: multi-turn tool calls |
| 24:32 | Agent execution: skills + Hub |
| 26:05 | Exploring the repository and custom skills |
| 29:39 | Reviewing the agent-generated training script |
| 41:10 | Educational overview: SFT at code level |
| 44:34 | Data formatting: prompt / completion / masking |
| 51:39 | Monitoring with Trackio |
| 55:45 | Evaluating: benchmarks and human judgement |
| 58:00 | Summary of resources and next steps |

**字幕说明**：YouTube **自动字幕**（`en-orig` json3）可下；`yt-dlp --write-auto-sub` 遇 **HTTP 429**。本笔记口播以 **YouTube ASR** 为主，并用官方投影片 PDF、仓库 `tutorials/01-sft-on-traces/` 与课堂 **1920×1080** 画面核对。口播常见听写误差：**Trackio**→Tracelo / Trakeo / Track IO / Track your；**pi**→pie / by；**Codex**→Code X；**SFT**→SFG；**pi-share-hf**→by search HF；**held-out**→allowed / Cat Away；**LoRA**→lower；**Quentin Gallouédec**→Galludec；**Gemma-4-E2B**→Gemma 4 2B 等。术语、Hub id、超参与数字 **以屏幕、投影片与仓库 README 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 **Class 1（SFT on traces）**。不含后续 GRPO / OpenEnv RL 直播的完整配方（本场只把梯子标到 **SFT → GRPO → RL envs**）。

**画面说明**：源视频为 **1280×720** 直播画面（StreamYard；左侧摄像头小窗 + 右侧共享屏）。笔记截图一律 **放大到完整 16:9、1920×1080**（`scale=1920:1080`，**未左右裁切、未裁白边**）。干净课件页取自官方 Google Slides 导出 PDF 再缩放；直播演示（Hub、VS Code、Trackio、Inspect 作业）取自视频帧。

---

## 目录

1. [开场：系列定位与观众约定](#1-开场系列定位与观众约定)
2. [团队与直播形态](#2-团队与直播形态)
3. [Meta：用 Agent 训练 Agent](#3-meta用-agent-训练-agent)
4. [Prompt：结局合同与参数约束](#4-prompt结局合同与参数约束)
5. [数据：badlogicgames/pi-mono](#5-数据badlogicgamespi-mono)
6. [SFT 深入：人类只盯决策与产物](#6-sft-深入人类只盯决策与产物)
7. [为何在 traces 上训练](#7-为何在-traces-上训练)
8. [Trace 解剖、隐私清洗与技术栈](#8-trace-解剖隐私清洗与技术栈)
9. [现场 Agent：Skills、仓库与生成脚本](#9-现场-agentskills仓库与生成脚本)
10. [Sweep、远程 Jobs 与选跑规则](#10-sweep远程-jobs-与选跑规则)
11. [代码级 SFT：prompt / completion / masking](#11-代码级-sftprompt--completion--masking)
12. [Trackio 监控读什么](#12-trackio-监控读什么)
13. [评测：HumanEval / MBPP 能证明什么](#13-评测humaneval--mbpp-能证明什么)
14. [资源收束与下一集预告](#14-资源收束与下一集预告)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)
17. [本场关键链接速查](#17-本场关键链接速查)

---

## 1. 开场：系列定位与观众约定

![标题页：TRAINING AGENTS Class 1 finetune on traces](slides/01_title.webp)

Ben 把本场定为系列 **第一课**：目标不是「手写一整页训练脚本」，而是演示 **continual / agentic post-training 的第一级台阶——在真实 coding-agent traces 上做 SFT**。直播开场留了几分钟等人进房，并扫评论：

- 零基础「第一次训模型」也可以跟——后续会给补课材料，但 **要动手**。  
- 观众爱 **long-running agents**：Ben 称这是当前后训练「煤工作面」；系列会从零爬到 **长程环境 + 工具**，本集先打 SFT 底。  
- 节奏预期：大约 **每两周** 一场；至少规划 **三集**（本集 SFT → 基础 RL → 带 environment 的进阶 RL），按互动可能加场；录播可回看。

![直播开场画面：标题 + Ben 摄像头](slides/20_live_title.webp)

**Promise（课件）**：

![Promise：Define / Watch / Verify](slides/02_promise.webp)

> An agent runs an end-to-end ML workflow live. **The hard part isn't the code.**

人类角色收成三件事：

1. **Define the outcome**（定义结局与约束）  
2. **Watch the decisions**（盯 agent 决策）  
3. **Verify the artifacts**（核验产物：模型仓、指标、评测表）

梯子页把本集钉死在第一格：

![梯子：SFT → GRPO → RL envs](slides/03_ladder.webp)

**Episode 1 = SFT on agent traces**；后面才是 **GRPO** 与 **RL envs**。

---

## 2. 团队与直播形态

约 **04:42** 起 Ben 介绍：

| 人 | 角色 |
| --- | --- |
| **Ben Burtenshaw** | 主持；现场驱动 **Codex** 类 coding agent；共享 VS Code / Hub / Trackio |
| **Sergio Paniego** | 同 DevRel；用投影片把「抽象层上移」讲清楚 |
| **Quentin Gallouédec** | TRL maintainer；评论区答疑（开场时忙聊天未及时出镜） |

形态是 **一边让 agent 跑长任务，一边用课件解释底层在干什么**——上次同款 prompt 曾跑约 **2.5 小时**，本场做了裁剪，期望塞进约 1 小时；仍可能跑不完，但流程可完整演示。

---

## 3. Meta：用 Agent 训练 Agent

![直播：从一条 agent trace 出发](slides/21_dataset_hub.webp)

灵感起点是一条已推到 Hub、可漂亮渲染的 **agent session trace**（Hugging Face 已支持标准格式 trace 可视化）。系列输出是「更好的 agents」，但方法本身也是 **用 agents 写计划、写脚本、提 Jobs、盯指标、做 integrity review**——Ben 称之为 **meta**。

现场驱动 agent（演示用 **Codex**；强调 **不必绑定某一家 agent**，换你顺手的 harness 即可）。高阶指令不是「帮我写一段 trainer」，而是一整份 **可验收的实验合同**（下一节）。

---

## 4. Prompt：结局合同与参数约束

课件原样（**以屏幕为准**）：

![Prompt 原文](slides/04_prompt.webp)

```text
sft train gemma 4 2b model on this: badlogicgames/pi-mono

- use multiple hugging face jobs for parameter sweep
- trackio everything with trackio project `youtube-livestream-1`
- push all adapters and final selected weights to hugging face repos
- select best run by held-out eval loss
- run inspect ai evals on final weights:
  - humaneval
  - mbpp
- add eval scores table to final model repo README
- include job ids, trackio link, final repo link, and known eval limits
```

拆开看，每一条都是 **可检查产物**，不是氛围词：

| 约束 | 含义 |
| --- | --- |
| 模型 + 数据 | 自然语言 *gemma 4 2b* 必须 **解析成真实 Hub id**；数据固定 **`badlogicgames/pi-mono`** |
| **HF Jobs** 扫参 | 多机并行，不在笔记本上硬训 |
| **Trackio** 项目名 | 所有 run 进同一仪表盘，便于对比 |
| 推送 adapters + 终选权重 | 每个 variant 有仓；赢家再镜像到 final repo |
| **选跑规则预先钉死** | **held-out eval loss 最低者胜**——看完数再改规则不算数 |
| **Inspect AI** | 终权重上跑 **HumanEval** 与 **MBPP** |
| README 表 | 分数 + **job ids** + Trackio 链接 + final repo + **known eval limits** |

**Contracts in the prompt**（课件清单）：

![Contracts in the prompt](slides/05_contracts.webp)

1. **Plan**（方法草图 + 风险）  
2. **Verify the docs**（把 *gemma 4 2b* → 真 Hub id）  
3. **Implement or configure** 脚本  
4. **Smoke test + failure analysis**（auth / 格式 / **OOM** 在扫参烧钱前抓掉）  
5. **Log + track** 产物  
6. **Integrity check**（干净划分、诚实评测、写明限制）  
7. **Record lessons**

这与仓库 `program.md` 的操作环一致：`GOAL → … → VERIFY → ITERATE`，子代理分工（research-scout、training-planner、trl-implementer、script-runner、tracking-reporter、integrity-reviewer 等）。

直播里 Sergio 强调：抽象层上移后，人不再手写「每个超参的每次训练」，而是 **盯 agent 决策 + 核验产物**（模型、Trackio 曲线、评测表）。

---

## 5. 数据：badlogicgames/pi-mono

Ben 想要的是 **「自己 agent 的真实 traces」**——但当场从头采集太长。替代方案：用 **Mario Zechner（badlogic）** 公开的 **pi** harness 会话数据 **`badlogicgames/pi-mono`**。

要点：

- 内容是 **真实仓库上的真实 pi 会话**（多轮、工具调用、thinking、**树状可分支重试**）。  
- 画面可见生成侧常标 **Anthropic / Claude Opus** 一类强模型——**教师 traces**；你完全可以换成自己的 harness + 自己的模型。  
- Hub 支持把 session 当 **agent traces** 浏览；亦可用 **HF Storage Buckets** 存完整会话。

仓库脚本刻意 **不用** `datasets.load_dataset("badlogicgames/pi-mono")` 直读表：Hub 上是 **原始 `*.jsonl` session**，混杂内容会使 dataset-server 表格生成失败。正确做法是 **下载 raw jsonl → 自写转换**。

---

## 6. SFT 深入：人类只盯决策与产物

约 **10:19** Sergio 接过投影片，在 agent 后台跑的同时讲「盖子底下」。

核心论点：

- 过去：人写 Python、手推每次训练。  
- 现在：只给 prompt，定义 **多组参数的模型 + 用评测比较 + 在 SFT 数据上训练**；人是 **operator**。  
- 系列终点是 **code agent**；**本集只做 SFT 这一级**，复杂度后面再叠。

选跑逻辑再钉一次：不是人肉盯每个 Trackio 数字手选赢家，而是 **agent 按事先写死的 held-out eval loss 规则选**；最终权重再跑 **HumanEval / MBPP**，并把 job id、Trackio、repo、限制写进 model card。

---

## 7. 为何在 traces 上训练

![Why train on traces](slides/06_why_traces.webp)

**Goal：一个会说「该 agent 的语言」的小开源模型。**

| 阶段 | 能力 |
| --- | --- |
| Instruct 基座（如 Gemma 4 E2B-it） | 会聊天、跟指令；**不懂这套工具约定与多轮环** |
| **SFT on traces** | 学会 **tool calls、惯例、multi-turn loop** → **表现得像该 agent** |

课件强调三句：

1. Traces 教的是 **工具调用 + 约定 + 多轮回路**。  
2. **数据是课，超参不是课。**  
3. **只在 assistant / tool-call token 上计损失 → completion masking**；模仿的是 **agent 说了什么**，不是工具返回值本身。

![Before spending：先定向](slides/07_before_spending.webp)

烧 GPU 钱之前，agent 应：

- 读 skills / 仓库说明  
- 解析真 Hub id  
- 确认数据集存在与 **shape**  
- 确认 token / **push** 权限与 Jobs 权限  

现场 Codex 痕迹也符合这点：先声明「当真实训练请求而非纯计划」，再读 skills、核许可证与启动条件。

---

## 8. Trace 解剖、隐私清洗与技术栈

![Where do the traces come from](slides/08_where_traces.webp)

示意一轮（课件）：

1. **USER**：Fix the failing release workflow in this repo  
2. **ASSISTANT**：Let me inspect the workflow file and recent runs…  
3. **TOOL CALL**：`read_file(".github/workflows/release.yml")`  
4. **TOOL RESULT**：YAML 片段…  
5. **ASSISTANT**：The tag pattern is wrong. I’ll patch it and open a PR.

训练用的正是这种 **导出的多轮会话**，不是单轮「写个函数」语料。

![Cleaning the traces privacy](slides/09_privacy.webp)

公开前必须清洗：

- **确定性脱敏**（密钥、路径、凭证）  
- **LLM 复审**（是否关于 OSS、可否分享、有无漏网）  
- 工具名课件写 **`pi-share-hf`**（口播易糊成 *by search HF*）  

示意：`AWS_KEY=AKIA…` → `[REDACTED]`；`prod-db:5432`、`ghp_…` 同理。

![The stack used](slides/10_stack.webp)

| 层 | 组件 |
| --- | --- |
| 数据 | HF dataset / buckets ← **pi-mono traces** |
| 训练 | **TRL**（或 PyTorch）+ **HF Jobs** |
| 监控 | **Trackio** 实时指标 |
| 产物 | Hub repos：adapters、final、model card |
| 评测 | **Inspect AI + vLLM**，另开 HF Jobs |
| 底层 | **transformers（Gemma 4）**、**peft（LoRA）**… |

整条 Codex 会话 trace 也可进 **HF Storage Buckets** 供复盘。

---

## 9. 现场 Agent：Skills、仓库与生成脚本

![Agent 执行：读 skills / 准备 Jobs](slides/25_agent_running.webp)

Agent 跑在笔记本上 → **本地没有训大模型的算力** → 必须经 **HF CLI / Jobs** 租 GPU。Skills 告诉它：怎么用 TRL、怎么提 Jobs、怎么接 Trackio。

![仓库与自定义 skills](slides/26_repo_skills.webp)

仓库 https://github.com/burtenshaw/training-agents 里可见：

- `.agents/skills/`：`trl-sft`、`trl-post-training`、`trackio-observability`、`hugging-face-cli-workflows`、`openenv-agentic-rl`、`agentic-self-distillation` 等  
- 部分 skill 可从 **TRL / HF CLI** 安装；也有 **为本系列定制的 SFT 流程 skill**  
- Ben：技能是「把 agent 推到我验证过较稳的方向」；实验成熟后应改 skills，而不是永远锁死  

![Agent 生成的 train_sft.py](slides/27_train_sft_script.webp)

约 **29:39** 打开 agent 写出的脚本（与仓库 `tutorials/01-sft-on-traces/train_sft.py` 同族）。脚本很长、偏啰嗦，但内核对齐 TRL：**配置 SFT → `SFTTrainer`**。关键默认值（**以脚本为准**）：

```text
DEFAULT_MODEL_ID   = "google/gemma-4-E2B-it"
DEFAULT_DATASET_ID = "badlogicgames/pi-mono"
DEFAULT_PROJECT    = "training-agents-sft"
DEFAULT_RUN_NAME   = "gemma4-e2b-it-pi-mono-lora"
```

LoRA 默认打在 Gemma 4 **language decoder** 的注意力 / MLP 投影上（正则匹配 `q_proj|k_proj|v_proj|o_proj` 与 `gate_proj|up_proj|down_proj`）。`KNOWN_TOOL_SCHEMAS` 为 pi 工具（`bash` / `read` / `edit` / `write`…）提供 JSON schema，便于 chat template 带工具定义。

转换管线要点（读脚本可知，直播口头一带）：

- 下载 raw `*.jsonl`  
- 把可见的 user / assistant / tool-call / tool-result 转成 **prompt/completion** 行  
- **默认丢掉 hidden reasoning**（`thinking`）；图片变 `[image omitted]`  
- **completion-only loss**：user 与 tool output **不是**训练目标  
- Trackio Space、私有 adapter 仓、终选镜像、`Inspect` 评测命令都在 README 写死  

现场还能看到 agent：**列 Jobs → 建 sweep 变体 → 选硬件 flavor → 调度并行任务 → 往后接到 evals**。

---

## 10. Sweep、远程 Jobs 与选跑规则

![A sweep, not random tinkering](slides/11_sweep.webp)

Agent 扫的不是玄学，而是显式维度，例如：

- **learning rate**  
- **LoRA rank**  
- **sequence length**（traces 很长 → **上下文与截断是真抉择**）  

**Held-out loss 只是代理指标**：奖励的是 **最佳模仿者**，不等于最佳线上 agent。规则仍是：

> **select best run by held-out eval loss**

![Jobs run remote](slides/12_jobs.webp)

远程必然翻车：排队、OOM、失败重试。课件流程：

- Smoke：**QUEUED → RUNNING**  
- Sweep：多 job **并行 RUNNING**  
- **RECOVER**：取消 / 换算力 / 重提  

仓库 README 记录的一组 **已验证扫参**（2026-06-15 完成；供对照直播口径，**以仓库表为准**）：

| Variant | LR | LoRA r/α | Final eval loss | Token acc | Job（节选） |
| --- | ---: | ---: | ---: | ---: | --- |
| **`lr2e4-r16-len4k`（赢家）** | 2e-4 | 16/32 | **0.5506** | 0.8624 | `6a2becfe7c68f455eff13796` |
| `lr1e4-r16-len4k` | 1e-4 | 16/32 | 0.5805 | 0.8585 | `…798` |
| `lr2e4-r8-len4k` | 2e-4 | 8/16 | 0.5648 | 0.8594 | `…b1cd` |

数据转换（`max_length=4096` 扫参，**以 README 为准**）：

- raw files **627**；message events **33,879**  
- assistant examples 过滤前 **15,251**；长度过滤后保留 **6,727**  
- train/eval：**6,471 / 256**（seed **42**）  
- 忽略 reasoning parts **12,451**；省略 image parts **48**  

硬件示例：`hf jobs uv run --flavor l40sx1 --timeout 3h …`；本地 smoke 可用 `uv run … --max-steps 1`。

![The human owns the judgement](slides/14_human_judgement.webp)

人仍拥有：目标与 **钱** 的约束、**事先**写死的赢家规则、逐项核验产物、解释结果——不是把责任外包给曲线。

---

## 11. 代码级 SFT：prompt / completion / masking

约 **41:10** Ben 下沉两层抽象（TRL 之上还有 agent 编排；之下是裸训练循环），并指向自己的短文（描述中的 X guide）与更长 SFT 课程材料。

![SFT at code level 课堂画面](slides/30_sft_code_level.webp)

![Data format: prompts, completions, masks](slides/31_masking.webp)

必须掌握的机制：

1. 一条 SFT 样本 = **prompt（输入）** + **completion（期望输出）**；agent 场景里常捆成 **trace**。  
2. 模型要学的是 **生成 completion**，不是复述 prompt。  
3. 把两者拼成一条序列后，用 **mask** 让 loss **只落在 completion token** 上。  
4. PyTorch 交叉熵惯例：标签里用 **-100** 表示「该位置不计损失」。  
5. 典型循环：前向 → logits 与标签对齐 / shift → **cross-entropy** → **Adam** 更新。

Agent traces 上的对应关系：

- **学**：assistant 文本 + **tool_call** 参数化动作  
- **不学（mask）**：user 文本、**tool result** 原文（避免模型背工具输出）  
- 默认不把 **thinking** 当监督（除非你显式 `--include-reasoning`）

**期望管理（Ben）**：

- SFT 是 **模仿 / 蒸馏式对齐到 traces**，不是魔法变强。  
- **不能指望小模型系统性超过教师 traces**；小模型有能力天花板。  
- 可行目标：把通用强模型的行为，**聚焦到窄域**（例：只做「PR 是否与我相关」的分流）。窄域变好时，别域可能掉点——这是可接受的产品权衡。  
- 本集只做到 **开始模仿 agentic traces**；要真正在 harness 里可靠收尾任务，还需后续 **奖励 / RL / 环境** 课。

---

## 12. Trackio 监控读什么

![Trackio Space：多 run 指标](slides/32_trackio.webp)

约 **51:39**：

- **Trackio**：可本地跑的 Python + Web UI；也可部署到 **Hugging Face Space** 分享；**不必强绑账号**也能用。  
- 结构：**project → group → runs**；颜色区分各 Jobs。  
- TRL trainer 会打一套「半主观但够用」的默认指标。

怎么读（Ben 现场口径）：

| 曲线 | 期望 |
| --- | --- |
| **loss** | 下降（现场觉得平滑偏多、步数偏少，还可加长） |
| **entropy** | 总体下降 → 词表上的随机性降低 |
| **token accuracy** | 上升；应与 entropy 改善同向 |
| **learning_rate** | 按 schedule：前高后低；也可能觉得峰值不够高，值得扫 |
| **held-out / eval 同款指标** | 与 train 同趋势 → **不太像过拟合**（口播 *Cat Away* ≈ held-out） |

画面可见 run 名形如：

- `gemma4-e2b-pi-mono-sft-lr2e4-r16-len4k`  
- `…-youtube-livestream-1-lr1e4-r16-len4k`  
- `…-lr2e4-r8-len4k`  
- 以及若干 smoke / 日期戳 run  

![Trackio 续：对照多组实验](slides/32b_trackio_metrics.webp)

Ben 自评：若重来，会 **加长 steps、加大学习率扫描**；agent 已在错误上改进，但仍偏「扫得不够」。

---

## 13. 评测：HumanEval / MBPP 能证明什么

![Choosing the eval](slides/13_eval_choice.webp)

| 基准 | 测什么 |
| --- | --- |
| **HumanEval** | 按 docstring 写 Python 函数；单测 **pass@k** |
| **MBPP** | 短英文描述 → 入门级 Python；隐藏测例上 **pass@k** |

课件警告框：

> **What we trained**（多轮、用工具的 agent 行为）**≠** **HumanEval / MBPP**（单发函数补全）

所以这是 **廉价 sanity check**，不是「真 agent 质量」证明。

![Inspect 评测 Jobs 等待中](slides/33_evals.webp)

现场 agent 另开 Jobs，用 **Inspect AI** 跑两项；日志里可见 job id（例：HumanEval `6a3174ec…`、MBPP `6a317502…`，**以你当次运行为准**）。Ben：这套 eval 编排「未必最优」，甚至值得单独一集；基准可能偏饱和，但对「小开源模型有没有崩」仍有用。

产品化思路：

- 主指标应对齐 **你的域内基准**（如 PR triage 小集）看涨跌；  
- 另留 **通用 coding / terminal** 基准，防止窄域过拟合把通用能力打穿；  
- 成熟度不够时，也可以先只用域内集。

仓库 README 中 **终选 adapter** 的 Inspect 结果（完整跑、可复现；**以 README 为准**）：

| Benchmark | 设置 | Score |
| --- | --- | ---: |
| HumanEval | pass@1，`temperature=0.0`，164 samples | **0.744 ± 0.034** |
| MBPP | mean accuracy / pass@1，`temperature=0.5` | **0.651 ± 0.030** |
| MBPP | pass@2 / pass@5 | **0.653 / 0.654**（±0.030） |

最终 adapter 示例仓：`burtenshaw/gemma-4-E2B-it-pi-mono-lora`（直播结束时可能仍 private，Ben 说会后公开）。**BigCodeBench / SWE-bench** 未纳入默认例：Inspect 任务要 Docker，而标准 HF Jobs 环境未暴露 Docker daemon。

---

## 14. 资源收束与下一集预告

![Everything is public](slides/15_everything_public.webp)

应公开对齐的六件套：

1. Full **Codex** session trace  
2. **Trackio** dashboard  
3. Final model repo  
4. Winner adapter repo  
5. Dataset（pi-mono）  
6. **training-agents** repo  

![资源复盘画面](slides/34_resources.webp)

再加：Ben 的 **SFT 短文**（描述内 X link）与更长 SFT 课程材料——因为 **masking / 数据形状** 这类知识，agent 不会自动塞进你脑子；不会读数据，就很难靠「只会编排」拿到结果。

下一集预告：**RL**，并引入 **environments**；整体可当作开放 office hours 继续加场。

---

## 15. 工程经验

1. **先 SFT、再 GRPO / 环境 RL**：用 traces 教会「工具语言与多轮环」，再谈可验证奖励与环境。  
2. **把实验写成合同**：选跑规则、评测、README 必填字段写进 prompt；禁止看完曲线改赢家定义。  
3. **Completion-only / mask -100**：只学 assistant 与 tool_call；别让模型背 user 或 tool result。  
4. **长 traces → max_length 是一等公民**：4k 过滤会扔掉大量样本（本例 15k→6.7k 量级）；盲目加长又撞显存。  
5. **Smoke → Sweep**：先 1 step 验证 LoRA 打点与权限，再 `l40sx1` 一类 flavor 并行扫。  
6. **Trackio 看组合拳**：loss↓、entropy↓、token acc↑、held-out 同步；单看 train loss 不够。  
7. **HumanEval/MBPP ≠ agent 质量**：当作回归金丝雀；域内任务另备基准。  
8. **Secrets**：公开 traces 前跑确定性脱敏 + LLM 复审（`pi-share-hf`）。  
9. **Skills 是可演化的脚手架**：先复用 TRL/HF skills，实验成熟后改成你的方法偏好。  
10. **人仍负责钱与诚信**：OOM/排队/失败要会 recover；model card 写清 **known eval limits**。  
11. **窄域 SFT 的产品诚实**：接受别域掉点，换主路径上的可靠行为。  
12. **仓库不进日志与 checkpoint**：只提交可跑脚本与命令，保持可复现、仓库干净。

---

## 16. 数字核对与口播勘误

| 项目 | 口播 / ASR 易误 | 核对值（屏幕 / 课件 / 仓库） |
| --- | --- | --- |
| 时长 | — | **3600.08 s** ≈ 1:00:01 |
| 源分辨率 | — | **1280×720** 直播；笔记图 **1920×1080** 放大 |
| 课件页数 | — | Google Slides 导出 PDF **16** 页 |
| 基座 | “Gemma 4 2B” | Hub：**`google/gemma-4-E2B-it`** |
| 数据 | pie / by mono | **`badlogicgames/pi-mono`**（**pi** harness） |
| 算法台阶 | — | 本集仅 **SFT**；梯子含 **GRPO / RL envs** |
| Trackio 项目（课件 prompt） | Tracelo / Track IO | 课件写 **`youtube-livestream-1`**；Space 描述链与 README 另有 `…trackio` / `pi-mono-sft-trackio` 名——**以你实际 Space 为准** |
| 选跑规则 | allowed loss | **最低 held-out eval loss** |
| 扫参赢家（README） | — | **`lr2e4-r16-len4k`**，eval loss **0.5506** |
| 4k 数据规模（README） | — | 保留 **6727** 例；train/eval **6471/256** |
| HumanEval（README 终权重） | — | **0.744 ± 0.034** pass@1 |
| MBPP（README） | — | **0.651 ± 0.030**（pass@1 / mean） |
| 上次同 prompt 墙钟 | “2 and 1/2 hours” | 约 **2.5 h**（本场有裁剪） |
| 脱敏工具 | by search HF | 课件：**`pi-share-hf`** |
| 现场驱动 agent | Code X | **Codex**（可替换） |
| TRL 维护者 | Galludec | **Quentin Gallouédec** |
| 评测栈 | — | **Inspect AI + vLLM**，跑在 **HF Jobs** |
| 默认不训 | — | **thinking / hidden reasoning**；图 → `[image omitted]` |
| LoRA 默认 | lower rank | **r=16, α=32, dropout=0.05**（脚本默认；扫参含 r=8） |
| 学习率默认 / 赢家 | — | **2e-4** |
| 直播结束模型可见性 | — | 当时可能仍 **private**，Ben 称会后公开 |

本地曾经用 faster-whisper 试转写，遇 PyAV 兼容问题且 VAD 结果大面积空洞；**不以该失败转写为准**。

---

## 17. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=rNgUoH7Wbv8 |
| 播放列表 Post-training Agents | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| 投影片 | https://docs.google.com/presentation/d/1hcGZ4U9TjZZzcGNbH2K6wYD45qwZTyo_gosCQsnHlnc/edit?usp=sharing |
| training-agents 仓库 | https://github.com/burtenshaw/training-agents |
| 教程脚本 | `tutorials/01-sft-on-traces/train_sft.py` |
| 数据 pi-mono | https://huggingface.co/datasets/badlogicgames/pi-mono |
| 直播 session trace | https://huggingface.co/buckets/burtenshaw/sft-on-traces/tree/example.jsonl |
| Trackio（描述） | https://huggingface.co/spaces/burtenshaw/youtube-livestream-1-gemma4-pi-mono-trackio |
| Trackio（README） | https://huggingface.co/spaces/burtenshaw/pi-mono-sft-trackio |
| 终选 adapter 示例 | https://huggingface.co/burtenshaw/gemma-4-E2B-it-pi-mono-lora |
| Ben 的 SFT guide（描述） | https://x.com/ben_burtenshaw/status/2067615361428545566 |
| Inspect AI | 用于 HumanEval / MBPP 外挂评测（经 HF Jobs + vLLM） |

---

*笔记完。配图均为 1920×1080 完整帧或完整课件页；专名与数字冲突时，以屏幕、官方投影片与仓库 README 为准。*
