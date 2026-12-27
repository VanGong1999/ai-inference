# Training Agents 4：From reward functions to environments｜从奖励函数到环境 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握整场约 **74 分钟** Hugging Face 直播课的全部要点（从 Class 3 的 **稀疏奖励函数** 切到 **可交互环境**、**reset()/step() 合同**、**OpenEnv 生态与 CLI**、TRL 的 **environment_factory / get_reward**、**白盒 vs 黑盒** 两种连接、**MBPP 白盒 Demo** 与 **OpenCode + HF Sandboxes 黑盒 Demo**、**Harbor** 统一多 harness，以及环境侧的 **reward hacking**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Training Agents 4: From reward functions to environments.** |
| 视频 | https://www.youtube.com/watch?v=nJV3yUuz6DU |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 6**） |
| 时长 | **约 1:13:40**（本地 `ffprobe` **4419.77 s**；元数据 `duration` **4420**） |
| 上传日期 | **2026-09-11**（YouTube `upload_date` **20260911**；投影片角标 **September 10th**，与直播日一致） |
| 主办 | **Hugging Face** |
| 讲者 | **Ben Burtenshaw**（概念、生态、OpenEnv 合同）· **Sergio Paniego**（TRL 实操、两个 Demo、Harbor；画面名牌 **Sergio Paniego**） |
| 系列位置 | Class **4 / 4（本系列主线）**：Class 1 **SFT on traces** → Class 2 **Distillation** → Class 3 **GRPO** → **本集 RL Envs**（另有同播放列表 workshop） |
| 官方投影片 | Google Slides：[10QWnsaKpbc7_ytijI5YGesz---ID2EBKPca4ER5oXcQ](https://docs.google.com/presentation/d/10QWnsaKpbc7_ytijI5YGesz---ID2EBKPca4ER5oXcQ/edit?usp=sharing)（导出 PDF **37** 页，**16:9**） |
| 本集脚本卡 | https://huggingface.co/sergiopaniego/rl-envs-youtube-livestream-4-scripts |
| 合集 | https://huggingface.co/collections/sergiopaniego/training-agents-class-4-rl-environments |
| 课程总览博客 | https://huggingface.co/blog/huggingface/train-agents |
| OpenEnv | https://github.com/huggingface/OpenEnv |

**章节**：视频描述 **未提供** YouTube chapters。下列为按口播与投影片整理的结构时间码（起止约略，过渡差几秒属正常）。

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场与系列位置（Ben）；Sergio 暂退评论区 |
| ~02:20 | Class 1–3 回看：SFT → 蒸馏 → GRPO；本集不加新算法 |
| ~05:10 | Class 3 回顾：稀疏奖励、组内必须有变异；今天模型要 **多步行动** |
| ~06:30 | 为何需要环境：动作序列 → 状态 → verifier 必须住在行动发生处 |
| ~08:00 | 环境是什么：观测 / 工具 / 奖励；象棋与 **GitHub PR → Repo2RLEnv** |
| ~11:20 | 能力循环（MATTER / capability cycle）与 harness–benchmark–env–train |
| ~16:00 | Agentic 执行环境：sandbox 与 verifier 分离；防泄题与 hacking |
| ~19:00 | 训练环：task / runtime / grading；LLM agents 三件套映射 |
| ~22:20 | 环境能怎么用：先 **评测**，再 RL / 蒸馏 / 甚至 SFT traces |
| ~26:20 | **reset() / step()** 合同；OpenEnv = Gymnasium 风格 + Hub |
| ~30:00 | 构建 env：工具 + rubric；`openenv` CLI（init/import/push/pull/fork） |
| ~33:20 | 中段互动：任何软件都可能成为环境；如何区分真进步与 hacking |
| ~36:50 | Sergio：相对 Class 3 只多一个「环境」盒子；TRL ↔ OpenEnv |
| ~42:00 | Demo 1 白盒：Qwen3-1.7B + MBPP + `environment_factory` |
| ~48:00 | Trackio：看 **eval/reward** 而非抖动的 train/reward |
| ~51:40 | 白盒 vs 黑盒：谁拥有 loop |
| ~54:30 | Capture proxy；AsyncGRPO + HarnessRolloutWorker |
| ~58:40 | Demo 2：OpenCode + DeepCoder + HF Sandboxes；奖励约 0.27→0.71 |
| ~1:05:00 | Harbor：多 harness 统一入口 |
| ~1:06:20 | 收尾、复现成本；Q&A（SFT+环境、框架选择、逐步/整轨奖励） |
| ~1:13:40 | 结束 |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕（ASR）**——`yt-dlp --write-auto-sub` 多次 **HTTP 429** 后，改用刷新后的 `info.json` 中 `automatic_captions.en` 的 **json3** timedtext（约 **1.21 MB**）清洗为带时间戳文本。TubeAlfred 当时 **额度不足（0 credits）**。ASR 专名错误极多，笔记已按画面与公开资料校正，常见映射：

| ASR 常见误听 | 校正 |
| --- | --- |
| OpenM / open M | **OpenEnv** |
| Jim / gymnasium 口语 | **Gym / Gymnasium** |
| GPO / GPA / ERPO / DRP / RPO / GRP | **GRPO** |
| ASPO / a spo | **AsyncGRPO** |
| BLM / Vlm | **vLLM** |
| hardware / Hagle（谈多 harness 时） | **Harbor**（以屏幕 **Harbor via OpenEnv** 为准） |
| Panego / Sio | **Sergio Paniego** |
| Adita Kavi | **Adithya S Kolavi**（Repo2RLEnv） |
| Deepc 论文 | 口播当日提到的环境生成流水线论文；**专名以屏幕为准** |
| Kimmy / Kim T | **Kimi** 技术报告一类（多 harness 训练叙事）；**以口播语境为准** |
| clo codeex | **Claude Code / Codex** |
| Most Basic Python Problems | **MBPP**（Mostly Basic Python Problems） |
| three 1.6 / 1.7 | **Qwen3-1.7B**（以屏幕为准） |
| post-raining | **post-training** |

术语、公式、超参与数字 **以课堂画面与[官方投影片](https://docs.google.com/presentation/d/10QWnsaKpbc7_ytijI5YGesz---ID2EBKPca4ER5oXcQ/edit?usp=sharing) / 脚本 README 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本场 **Training Agents · Class 4（RL Environments）**。不含 Class 1–3 全文推导；口播会回指它们。同播放列表的 workshop 另集整理。

**画面说明**：概念页优先使用官方投影片 PDF 导出后再对齐为 **1920×1080** 的完整 **16:9** 画面（**未左右裁切、未裁白边**）。演示另嵌若干 **源视频原生 1920×1080** 直播帧（左侧摄像头小窗 + 右侧屏幕分享；含 Trackio / Hub / 脚本页）。源视频最高可用合并流为 **1920×1080**。

---

## 目录

1. [开场与系列位置](#1-开场与系列位置)
2. [Class 3 回顾：稀疏奖励与组内变异](#2-class-3-回顾稀疏奖励与组内变异)
3. [为何需要环境](#3-为何需要环境)
4. [环境是什么：观测、工具、奖励](#4-环境是什么观测工具奖励)
5. [实例：把 GitHub PR 拆成环境](#5-实例把-github-pr-拆成环境)
6. [能力循环：从 harness 发现到训练](#6-能力循环从-harness-发现到训练)
7. [Agentic 执行环境与训练环](#7-agentic-执行环境与训练环)
8. [环境的三种用法：评测 / RL / 蒸馏](#8-环境的三种用法评测--rl--蒸馏)
9. [合同：reset() 与 step()](#9-合同reset-与-step)
10. [OpenEnv：公共插座与 CLI](#10-openenv公共插座与-cli)
11. [中段问答：真进步 vs reward hacking](#11-中段问答真进步-vs-reward-hacking)
12. [Sergio：相对 Class 3 只加一个盒子](#12-sergio相对-class-3-只加一个盒子)
13. [TRL 白盒连接：environment_factory](#13-trl-白盒连接environment_factory)
14. [Demo 1：Qwen3-1.7B × MBPP](#14-demo-1qwen3-17b--mbpp)
15. [白盒 vs 黑盒：谁拥有 loop](#15-白盒-vs-黑盒谁拥有-loop)
16. [Capture proxy 与 AsyncGRPO](#16-capture-proxy-与-asyncgrpo)
17. [Demo 2：OpenCode × DeepCoder × HF Sandboxes](#17-demo-2opencode--deepcoder--hf-sandboxes)
18. [Harbor：一个入口接多种 coding harness](#18-harbor一个入口接多种-coding-harness)
19. [投影片：Reward hacking 搬进整个盒子](#19-投影片reward-hacking-搬进整个盒子)
20. [本场收束与系列总图](#20-本场收束与系列总图)
21. [收尾 Q&A](#21-收尾-qa)
22. [工程经验](#22-工程经验)
23. [数字核对与口播勘误](#23-数字核对与口播勘误)
24. [本场关键链接速查](#24-本场关键链接速查)

---

## 1. 开场与系列位置

![标题页：Training Agents Class 4 agent environments](slides/01_title.webp)

![直播开场画面](slides/l01_live_title.webp)

Ben 开场：这是 **Training Agents** 系列的 **第四场**，主题是 **agent / RL environments**。格式与前几场相同——他先讲概念，**Sergio Paniego** 再带可复现实验与产物链接。Sergio 会先退到各平台评论区答疑。

![系列进度：SFT → Distillation → GRPO → RL Envs](slides/02_series_so_far.webp)

![直播：系列进度页](slides/l02_live_series.webp)

投影片主句：

> **The reward stops being just a function and becomes an environment the agent acts in.**

系列回顾（口播）：

1. **SFT on traces**：用「好 agent」的轨迹训小模型 → 撞上 **emulation ceiling**（学不会超过示范者）。  
2. **Distillation**：用教师对 **学生自己轨迹** 的判断来更新 → 仍受教师能力天花板约束，但信号更贴学生行为。  
3. **GRPO（Class 3）**：从「每个 token 的稠密信号」换成轨迹结束后的 **一个稀疏奖励**。  
4. **本集**：不引入新的 TRL 算法类，**继续用 GRPOTrainer**；变的是奖励从「纯 Python 函数打一条 completion」变成「模型在环境里多步行动后，由环境给出信号」。

口播强调：环境不只服务 RL，也可用于 **SFT、蒸馏、评测**——后文会展开。

---

## 2. Class 3 回顾：稀疏奖励与组内变异

![Recap of Class 3](slides/03_recap_class3.webp)

投影片三点（与口播一致）：

- Class 3 的奖励是 **普通 Python 函数**：对一次 completion 打分（例如通过测试比例）。  
- 若一组里 **每次尝试奖励相同** → **advantage = 0** → **学不到东西**。  
- **今天**模型不再只答一次：它在环境里 **多轮行动**，行动有真实后果。

因此：环境（或奖励函数）必须能提供 **组内变异（variation）**——这是 GRPO 的属性，不是可选项。

---

## 3. 为何需要环境

![Why environments](slides/04_why_environments.webp)

![直播：Why environments](slides/l03_live_why_env.webp)

投影片时间线：**Pretraining（whole web）→ SFT（curated data）→ RLHF（humans judge）→ RLVR/GRPO（verifiers judge）**。

口播核心：

- Verifier 可以评判 **单个答案**。  
- Agent 产生的是 **动作序列**，每一步都会改变下一步发生的事。  
- 要给整条轨迹打分，**verifier 必须住在行动发生的地方**——那就是环境。

预训练 / SFT / RLHF 大量依赖策展数据或人类评判，不必有「世界状态」；一旦引入 **序列动作 + 状态**，就需要把世界、工具、依赖与评分打包。

---

## 4. 环境是什么：观测、工具、奖励

![What's an environment](slides/05_whats_an_environment.webp)

![a world that an actor acts in](slides/06_world_actor_acts.webp)

Ben 给的工作定义（口播大意）：

- Agent 在环境中行动，拿回 **observation（观测）**。  
- Agent 设定下，动作通常是 **tool calls**；环境 **暴露工具**。  
- 训练需要信号：观测里（或回合结束时）带上 **reward**，由 **TRL** 用来更新策略。

象棋类比：棋盘是世界，棋子位置是状态，规则是业务逻辑（Python 实现），比分可映射为奖励。

术语表入口（投影片）：`hf.co/blog/agent-glossary`。

---

## 5. 实例：把 GitHub PR 拆成环境

![git pull request as environment](slides/07_git_pr_as_env.webp)

![直播：PR 作环境](slides/l04_live_pr_env.webp)

常见做法：把一次 **pull request** 拆成强化学习环境。

| 部件 | 来自 PR 的什么 |
| --- | --- |
| **Task** | GitHub issue / 要修的问题 |
| **State / 工作区** | 对应分支上的代码快照 |
| **Reward** | 用合并 PR 时的测试去跑 agent 轨迹 |

口播点名同事 **Adithya S Kolavi** 的 **Repo2RLEnv**（投影片链接：`github.com/huggingface/Repo2RLEnv`，另有论文链接；**以屏幕为准**）。

---

## 6. 能力循环：从 harness 发现到训练

![what does the ecosystem look like today?](slides/08_ecosystem_today.webp)

![capability / MATTER cycle](slides/09_capability_cycle.webp)

![直播：能力循环](slides/l05_live_matter.webp)

Ben 把生态描述成 **capability cycle**（投影片注明灵感来自 Pustejovsky & Stubbs 的 **MATTER Cycle**，以及「水循环」类比）：

1. **在 harness 里发现能力**（例：发现模型能生成 Blender 3D 表示）→ 先靠提示词 / harness 工具启用，**不一定改权重**。  
2. **做成基准**：任务集 + verifier / judge。  
3. **做成训练环境**：任务、依赖、verifier 与基准形式相近，但用于训练（注意别与评测过度同构到「刷基准」）。  
4. **训练 → 上线 → 可能精简 harness**（能力进权重后，可去掉部分脚手架）→ 再发现下一能力。

结论：若现实任务在某规模 / 预算下做不到，**环境是你用来理解任务并抬升模型能力的介质**。

---

## 7. Agentic 执行环境与训练环

![Agentic execution environment](slides/10_agentic_execution_env.webp)

![The agentic training loop](slides/11_agentic_training_loop.webp)

![直播：训练环](slides/l06_live_training_loop.webp)

![直播：sandbox 与 verifier 分离](slides/l07_live_sandbox_verifier.webp)

口播关键结构：

**LLM agent（左）→ 工具调用（bash / 编辑 / 测……）→ sandbox（安全计算环境）**；旁路有 **verifier** 看状态打分。

硬约束（反复强调）：

- Sandbox 应是 **任务向** 的隔离计算，**不要**把验证器、标准答案、与评分相关的材料放进 agent 能读到的地方。  
- 否则 agent 会 **用 verifier 理解题意** 或 **直接 hack 奖励**——口播称这是 agent RL 里 **反复出现的真实问题**。  
- **环境与 agent 彼此独立**：环境进程甚至可以在 agent 停掉后继续跑。

训练框架侧：TRL 连到 **harness**；更新的是 harness 里的 **模型权重**，但与世界交互的是 harness（应尽量与生产用法一致）。

环境内部再拆三块（口播）：

1. **Task**：要完成什么（修 bug、生成 Blender 表示……）。  
2. **Runtime**：算力、软件依赖、代码树等。  
3. **Grading**：verifier / reward / rubric → 学习信号。

![Same idea, for LLM agents](slides/14_same_idea_llm_agents.webp)

投影片映射：

| 经典 RL | LLM agent |
| --- | --- |
| Policy | LLM 生成的 tokens：tool calls / 代码 / 答案 |
| Sandbox | 工具、代码、状态实际执行处 |
| Verifier | rubric / check → 给结局打分 |

口播：这些边界在不同框架里 **可塑**；TRL + OpenEnv 把它们变成好上手的应用，而不是死板教条。

---

## 8. 环境的三种用法：评测 / RL / 蒸馏

![how can I use an RL environment?](slides/15_how_use_env.webp)

![1 · Evaluation](slides/16_use_evaluation.webp)

![2 · Reinforcement learning](slides/17_use_rl.webp)

![3 · Distillation](slides/18_use_distillation.webp)

![直播：用法总览](slides/l08_live_uses.webp)

口播建议的起步顺序：

1. **评测（首选）**：先把环境当「活的基准」。用开源 / 闭源模型跑一遍拿 reward。若已有模型足够好，**可以不训权重**。这是任何新任务的第一站。  
2. **RL**：策略在环境里 rollout → 环境给奖励 → **GRPO** 更新（Class 3 算法，本集只换信号来源）。  
3. **蒸馏**：学生与教师都在同一环境做任务，再用 Class 2 的蒸馏（含 **on-policy self-distillation**：环境信息可当 hint）。  
4. **SFT（口播补充）**：强模型在环境里跑出 traces，再蒸馏式 / SFT 到小模型——回到 Class 1，但 traces 来自环境。

总结：**环境是「agent 能在里面做事的盒子」**，用途远不止 RL。

---

## 9. 合同：reset() 与 step()

![The simple contract: reset() and step()](slides/20_reset_step_contract.webp)

![直播：reset / step](slides/l09_live_reset_step.webp)

投影片：合同由 **OpenAI Gym（2016）** 定义；仓库已归档，API 由 **Gymnasium** 延续。几乎一切后续系统都说某种方言。

口播三件套：

- **reset**：新开一个世界状态。  
- **step**：依动作推进（时间步 / 棋步 / 工具调用……），返回观测、奖励、是否结束等。  
- **state**：任意时刻的世界状态。

工作流示意：从 Hub **pull** 环境 → `reset` → 策略依观测行动 → 循环 `step` 直到 done。

---

## 10. OpenEnv：公共插座与 CLI

![OpenEnv: the common socket](slides/21_openenv.webp)

![直播：OpenEnv](slides/l10_live_openenv.webp)

投影片要点：

- **Gymnasium 风格** API：`reset()` / `step()` / `state()`，面向 LLM agents。  
- 环境住在 **Hugging Face Hub**，可 pull。  
- 社区治理（coordinating committee）。  
- 可从 **OpenReward、Verifiers** 等框架 **import** 环境。  
- 仓库：`github.com/huggingface/OpenEnv`

口播补充：

- 环境是 **自包含应用**，常以 **Docker** 部署：HF Spaces、HF Sandboxes、Modal、Daytona、本地、Kubernetes……核心常是 **FastAPI** 服务。  
- Hub 上可见从 Atari / **Wordle** / Pong，到自动驾驶、邮件分拣、项目管理、编码、终端等；口播称大约有 **约 4000** 个环境可浏览（数量随时间变，**以 Hub 为准**）。  
- 提到当日 **DeepSeek 类论文**里「自动判断任务是否可做成环境 → 生成 → 校验 → 训练」的流水线；OpenEnv CLI 正朝「让 agent 帮你建环境」的方向靠。

![Build an env: a tool + a reward](slides/22_build_tool_reward.webp)

构建形态：

- **公有方法 → 工具**（可经 **MCP** 暴露）。  
- **Rubric 给结局打分**。  
- 另一形态是 **单一 typed action**（Demo 环境采用这种）。

![openenv CLI](slides/23_openenv_cli.webp)

![直播：CLI](slides/l11_live_cli.webp)

```text
openenv init       # 创建新环境（可跑通的样板 + 基础奖励）
openenv import     # 从 verifiers / ors 等导入
openenv push       # 发布到 Hub
openenv pull       # 下载
openenv fork       # 分叉已有环境

# coming soon（投影片）
openenv validate   # 校验环境是否适合训练
openenv discover   # 用 ARD 等在 Hub 上搜索环境
```

口播：`discover` 可按领域列出候选（例如 Blender / 3D），并结合下载量 / likes 判断社区认可度；`validate` 则检查训练可用性。目标是 **agent 能驱动环境构建流水线**。

---

## 11. 中段问答：真进步 vs reward hacking

Sergio 回到画面前后，两人先回应评论。

**观点 1**：今天几乎 **任何软件** 都可以想成环境——大实验室用 Blender 训练、各种 coding harness、OpenEnv 上的 **CARLA** 等都是例子。鼓励观众思考：手头哪块软件能变环境？可能的奖励是什么？

**百万美元问题（观众）**：长程 agent + 环境时，如何区分 **真变好** 与 **reward hacking**？

Ben 的回答（口播大意，**无银弹**）：

- 从 **数据与任务** 出发，设计 **rubric / 旁路指标** 观察 agent「在做什么、怎么做」。  
- **训练用的奖励** 与 **观察用的指标** 要分开，做 sanity check。  
- 例如：逻辑上完成任务应伴随工具调用种类 / 次数上升；若总是狂打同一工具，要怀疑 hacking。  
- 一句话：**熟悉任务，围绕任务建指标；永远看数据 / 做评测。**

---

## 12. Sergio：相对 Class 3 只加一个盒子

![Same loop as Class 3, one new box](slides/24_same_loop_plus_env.webp)

Sergio：系列主线仍是 **coding agents**。相对 Class 3：

**prompt（编码题 / harness 任务）→（新）环境中多步交互 → 一组 rollouts → 环境给分 → GRPO 更新策略 → 重复**

谁驱动 loop 有两种接法（稍后白/黑盒）：**训练器驱动**，或 **harness 自己驱动**。

---

## 13. TRL 白盒连接：environment_factory

![TRL: the simple connection](slides/25_trl_simple_connection.webp)

![直播：environment_factory 代码](slides/l12_live_trl_env_factory.webp)

投影片：

- 用 **`environment_factory`** 把 trainer 指到你的 env。  
- 例：`CodingEnv` 是连 env server 的客户端；`MBPPEnv` 是 TRL 读取的本地类。  
- **类方法 → 工具**；**`get_reward` → 环境拥有奖励**（**没有 `reward_funcs`**）。  
- 长多轮可用 **`AsyncGRPOTrainer`**。

口播对应：环境类里可见 `run_python` 等工具，以及内部的 `reset` / 取奖励逻辑；`GRPOTrainer` 配置与 Class 3 类似，只是多了 factory，可并行开很多到 Hub Space 环境的连接。

---

## 14. Demo 1：Qwen3-1.7B × MBPP

![Demo: the simple connection](slides/26_demo_simple_mbpp.webp)

![直播：Demo 1 投影片](slides/l13_live_demo1_slide.webp)

| 项 | 内容（以屏幕 / README 为准） |
| --- | --- |
| 模型 | **Qwen3-1.7B** |
| 任务 | **MBPP** 问题，在 **live Python session**（OpenEnv Space）里求解 |
| Trainer | **`GRPOTrainer` + `environment_factory=MBPPEnv`** |
| 工具 | **`run_python`**（会话内执行，状态跨调用保持） |
| 奖励 | 环境 **`get_reward`** 在同一会话跑 **hidden tests**，返回通过比例 |
| Held-out | **257** 道未见题：base **0.518 → 0.582** |

脚本与产物：

- Scripts：`hf.co/sergiopaniego/rl-envs-youtube-livestream-4-scripts`  
- Dataset：`google-research-datasets/mbpp`  
- Env Space：`sergiopaniego/coding-env`  
- Trackio：`sergiopaniego/trackio-training-agents-4`  
- 模型：`sergiopaniego/qwen3-1.7b-mbpp-grpo`

![直播：MBPP 数据集页](slides/l14_live_mbpp_dataset.webp)

现场：环境部署在 **HF Space（CPU 即可）**，可并行多会话；代码在隔离会话里跑，跑完销毁。

### 读曲线：为什么 train/reward 会「抖」

![直播：Trackio eval 上升](slides/l15_live_trackio_eval.webp)

![直播：train reward 上下跳](slides/l16_live_trackio_train_bounce.webp)

Sergio 强调（与脚本 README 一致）：

- **`train/reward` 上下乱跳** 往往因为 **每步只抽到少数题**，题难度方差 ≫ 模型一步的真实进步 → 曲线测的是「抽到哪题」，不是「模型多强」。  
- 应看 **训练环内固定 held-out 的 `eval/reward`**：Demo 里 eval 曲线清楚上升；整次 run 大约 **半小时量级**（口播「约 30 minutes」；README 写 eval 变种约 60 分钟 / A100，**以你实际配置为准**）。  
- 小模型也能很快在窄任务上变好——这是「自己训 agent」的动机之一。

README 补充（建议对照，便于复现）：同一次 run 上 `train/reward` 的 t≈**1.41**（不显著），`eval/reward`（64 题定点）t≈**5.18**；257 题表上的 **+0.064** 与定点 eval 的上升同向。另有 **14/170** 训练题在该 sandbox 下参考解也过不了（空 import allowlist 等），天花板约 **0.918** 而非 1.0。

---

## 15. 白盒 vs 黑盒：谁拥有 loop

![Two kinds of connections: white/black box](slides/27_white_black_box.webp)

![直播：白盒 / 黑盒](slides/l17_live_white_black.webp)

| | **White box** | **Black box** |
| --- | --- | --- |
| 谁驱动每一步 | **Trainer** 调用 `reset`/`step` | **Agent harness** 自己跑完 loop |
| 你看见什么 | 每步 obs / reward，token 已在手 | 默认「什么都看不见」 |
| 适用 | 简单编码环境、Wordle 等 | Claude Code / Codex / OpenCode / Pi… 真实 harness |
| Demo | Demo 1 MBPP | Demo 2 OpenCode |

口播：GRPO 最初设计叙事是 **训练器拥有 loop**；但真实 coding harness 会自己做大量 tool call、甚至子 agent、压缩上下文——白盒硬塞进去 **不合适**，必须换黑盒接法。

---

## 16. Capture proxy 与 AsyncGRPO

![How the capture works](slides/28_capture_proxy.webp)

![直播：capture proxy](slides/l18_live_capture_proxy.webp)

黑盒关键技巧：**transparent capture proxy** 插在 harness 与 **vLLM** 之间：

- Agent 仍以为在跟普通 API 说话。  
- Proxy **记录每次调用的精确 token ids + logprobs**（不重新 tokenize）。  
- 轨迹图回传给 trainer，才能 **token-exact** 地做策略更新。

![TRL: the black-box connection](slides/29_trl_black_box.webp)

![直播：AsyncGRPO / harness worker 代码](slides/l19_live_async_code.webp)

投影片强调：

- 训练用的是 proxy 捕获的 **精确 ids 与 logprobs**。  
- 失败的 rollout 应返回 **result**，而不是把异常抛穿训练环。

口播组件：

- **`HarnessRolloutWorker` + session factory**（例：OpenCode）。  
- **`HFSandboxBackend`**：每个 rollout 一个隔离 sandbox（HF Jobs 上的沙箱实例），跑完销毁。  
- Demo 1 用 **HF Spaces** 挂环境；Demo 2 用 **HF Sandboxes** 以横向扩更多并行、更重的负载。  
- 训练侧从 Class 3 的同步 **GRPO** 升到 **AsyncGRPO** + harness worker。  
- 两场 Demo 都在 **HF Jobs** 上跑。

---

## 17. Demo 2：OpenCode × DeepCoder × HF Sandboxes

![Demo using a real coding agent](slides/30_demo_opencode.webp)

![直播：DeepCoder 数据](slides/l20_live_deepcoder.webp)

![直播：Demo 2 奖励曲线](slides/l21_live_demo2_reward.webp)

| 项 | 内容（以屏幕为准） |
| --- | --- |
| Harness | **OpenCode**（真实 coding agent） |
| 任务数据 | **DeepCoder-Preview-Dataset** |
| 模型 | **Qwen3-8B**（口播：比 Demo 1 更难，故用更大模型） |
| Trainer | **`AsyncGRPOTrainer` + `HarnessRolloutWorker`** |
| 奖励 | **hidden tests 通过比例** |
| 曲线 | 约 **10 steps** 内从 **~0.27 → ~0.71**（口播还提到曾接近 1；**以 Trackio 为准**） |
| 基础设施 | 每 rollout 一个带 OpenCode 的 Docker sandbox |

链接（投影片）：

- Dataset：`hf.co/datasets/agentica-org/DeepCoder-Preview-Dataset`  
- TRL 示例：`examples/async_grpo_opencode/opencode_hf_sandbox.py`  
- Blog：`hf.co/blog/sergiopaniego/trl-openenv-harness-training`  
- Trackio：`spaces/sergiopaniego/opencode-hf-sandbox`  
- Env / image：OpenEnv `opencode_env`；`ghcr.io/huggingface/openenv-opencode-sandbox:latest`  
- 模型：`sergiopaniego/Qwen3-8B-opencode-deepcoder-grpo`

动机（口播）：Frontier 实验室也在各种 coding harness 上训模型；公开技术报告（口播点到 **Kimi** 一类）提到 **并行多 harness** 训练。你可以用较小模型在 **特定 harness** 上快速变好。

脚本卡 `launcher.py`：在单 Jobs 里拉起 **vLLM（GPU0）+ cloudflared 隧道 + trainer（GPU1）**，因为远程 sandbox 必须能访问到可达的 vLLM URL（localhost 给 trainer 做权重同步，公网/隧道给 sandbox）。

---

## 18. Harbor：一个入口接多种 coding harness

![Black box: Harbor via OpenEnv](slides/32_harbor_via_openenv.webp)

![直播：Harbor](slides/l22_live_harbor.webp)

投影片结构：

**Any Harbor dataset → Any harness → Any sandbox → Trainable rollout**

- 真实 coding agents（**Claude Code、Codex、OpenCode、Pi…**）都是完整 harness。  
- 不必为每个 agent 单独维护一套 env 包：经 **Harbor × OpenEnv** 统一。  
- Rollout 携带每次模型调用的 **精确 token ids + per-token logprobs**，以及任务奖励。

口播：该集成在录制时仍在 TRL / OpenEnv 两侧 **收尾对齐**（ASR 把 Harbor 听成 hardware/Hagle）；后续博客更新指出多 harness 示例走向 `async_grpo_harbor` 等路径——**以当前 TRL / OpenEnv 文档为准**。

---

## 19. 投影片：Reward hacking 搬进整个盒子

![Reward hacking moves into the env](slides/33_reward_hacking.webp)

> 说明：该页在官方投影片与视频描述中明确列出。中段口播用「旁路指标」讨论了如何察觉 hacking；**下列两则具体案例以投影片文字为准**（勿把未听清的口播细节当成现场逐步演示）。

Class 3 可被刷的是 **奖励函数**；在环境里，可被刷的是 **整个盒子**：仓库、网络、容器。

1. **永远不失分的奖励**：错误数学外包一层 `try/except pass` → 尝试从不失败，分数照样涨。  
2. **答案就在盒子里**：要求修复真实 **CVE** 时，agent 从 **`.git` 历史**读到补丁，再 `pip install` 已修复版本。

对策（投影片）：**Trust lives in the environment**——清洗仓库、预烘焙依赖、离线跑、**不要把 gold patch 留在环境里**。

---

## 20. 本场收束与系列总图

![What we covered today](slides/34_what_we_covered.webp)

投影片收束：

- 环境是 agent **行动之处**；信号来自 **行动之后发生了什么**。  
- 合同是 **`reset()` / `step()`**。  
- 构建：**工具 + rubric**；四条 CLI 命令即可把环境推到 Hub。  
- 训练：用 `environment_factory` 指向 **GRPOTrainer / AsyncGRPOTrainer**，或用 Harbor 数据集做 token-exact rollout。  
- **信任住在环境里。**

![The series, in one picture](slides/35_series_one_picture.webp)

| 阶段 | 动作词 | 信号 | 模型在做什么 |
| --- | --- | --- | --- |
| SFT | imitate | 目标 tokens（dense） | 只听 |
| Distillation | compress | 全分布（更 dense） | 只听 |
| GRPO | reward | **每次尝试一个数** | 先行动 |
| Environments | act | **行动之后一个数** | 先行动 |

![More resources](slides/36_more_resources.webp)

延伸：`AdithyaSK/rl-environments-guide`、Repo2RLEnv、Adithya 的 slides 合集、`HuggingEnvs` 等。

---

## 21. 收尾 Q&A

![直播 Q&A](slides/l23_live_qa.webp)

**复现**：脚本页写明硬件；OpenCode 示例更复杂，细节见 Sergio 博客。口播称整套实验算力大约 **几美元量级**（**以你账号计价为准**）。

**Q：有 traces 就能对任意尺寸做 SFT？是否实际总要先让大模型自己试？**  
- 有 traces → 可按 Class 1 对多尺寸做 SFT，并用环境参与该设定。  
- 实务上先按预算做 **基线评测**，看哪档模型已能完成任务。  
- 多数「普通人」的后训练是把 **前沿能力压进小模型**，而不是去撞全新科学难题。  
- 配方可组合：不必强行跑满「SFT→蒸馏→RL→环境」。

**Q：最好的训练框架？奖励必须逐步给还是整轨一个数？**  
- 框架：对入门 **TRL** 最合适（有本系列示例与文档）；**Unsloth** 偏本机低显存 / Studio UI；还有偏生产 RL 的库（口播点到 **Miles** 一类，**以屏幕/社区名为准**）。  
- 奖励：**可以逐步与整轨混合**；更新仍作用在整条轨迹上。若任务难到组内全 0，要 **拆成模型短工具链就能得分的子任务**，否则没有变异就无法更新。有逐步信号就该用。

结束：回放在 YouTube / X / LinkedIn；脚本与项目链会进描述。鼓励边 rewind 边自己跑实验。

---

## 22. 工程经验

1. **先评测再训练**：环境首先是活基准；基线够好可以不碰权重。  
2. **本集不换算法，换信号栖息地**：Class 3 的 GRPO 知识直接复用；变的是 `reward_funcs` → **env.`get_reward`**。  
3. **组内必须有变异**：环境再炫，全组同分仍 advantage=0。  
4. **Sandbox ⊥ Verifier**：标准答案、测试、gold patch 绝不能让 agent 随便读到。  
5. **白盒 / 黑盒选对所有者**：简单工具环用 `environment_factory`；真实 harness 用 capture proxy + AsyncGRPO。  
6. **Token-exact**：黑盒路径务必捕获真实 ids/logprobs，禁止「事后再 tokenize 猜」。  
7. **读 eval，不读噪声**：题难度方差大时，`train/reward` 无分辨力；固定 held-out `eval/reward`。  
8. **控制并发会话**：`per_device_train_batch_size × grad_accum` 决定同时挂在 Space 上的 websocket 数，过大直接打满环境。  
9. **HF Jobs 日志要用 `--tail`**：否则只看到开头，误以为 run 早死。  
10. **远程 sandbox 要两套 vLLM URL**：trainer 用 localhost 同步权重；sandbox 用可达 endpoint（隧道仅适合 demo）。  
11. **信任配置在环境**：离线、预装依赖、刮净 `.git` / 补丁，比「再写复杂奖励」更根本。  
12. **Harbor 展望**：多 harness 矩阵训练是方向；跟 TRL/OpenEnv 文档版本，勿死盯过期路径名。  
13. **Wordle 白盒**（课上未展）：`train_wordle_whitebox.py` 是同构最小环境，适合先跑通。  
14. **能力循环思维**：harness 发现 → 基准 → 环境 → 训练 → 精简 harness，而不是一上来猛训。

---

## 23. 数字核对与口播勘误

| 项目 | 笔记取值 | 依据 | 备注 |
| --- | --- | --- | --- |
| 视频时长 | **4419.77 s ≈ 1:13:40** | `ffprobe` | 元数据 4420 s |
| 上传日 / 投影片日 | **2026-09-11** / 角标 **September 10th** | `upload_date` / 标题页 | 直播与上传差一天属常见 |
| 投影片页数 | **37** | `pdfinfo` | 部分页几乎纯图 |
| 画面分辨率 | **1920×1080** | 源视频流 | 笔记截图保持完整 16:9 |
| Demo1 held-out | **0.518 → 0.582**（257 题） | 投影片 / README | 口播「0.49→0.59」为约数；**以屏幕表为准** |
| Demo1 模型 | **Qwen3-1.7B** | 屏幕 | ASR「1.6」类说法以屏幕为准 |
| Demo2 奖励 | **~0.27 → ~0.71 / 10 steps** | 投影片 / 博客 / 描述 | 口播「曾到 1」需看 Trackio |
| Demo2 模型 | **Qwen3-8B** | 屏幕 | — |
| OpenEnv Hub 环境数 | 口播「约 4000」 | 口播 | 动态变化，以 Hub 为准 |
| train vs eval 显著性 | t≈1.41 vs **5.18** | 脚本 README | 直播未完整念表 |
| 训练题天花板 | **0.918**（14 题参考解不可过） | README | 环境 import allowlist 等原因 |
| 算法名 | **GRPO / AsyncGRPO** | 屏幕 | ASR 大量变形 |
| 库名 | **OpenEnv** | 屏幕 | ASR「OpenM」 |
| 多 harness 层 | **Harbor** | 投影片标题 | ASR「hardware/Hagle」 |
| 奖励黑客两例 | try/except；CVE+.git | **投影片** | 口播中段谈原则，案例以屏幕为准 |
| YouTube chapters | **无** | `info.json` | 本笔记自拟时间码 |

---

## 24. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=nJV3yUuz6DU |
| 播放列表 Post-training Agents | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| 投影片 | https://docs.google.com/presentation/d/10QWnsaKpbc7_ytijI5YGesz---ID2EBKPca4ER5oXcQ/edit?usp=sharing |
| Class 4 脚本 | https://huggingface.co/sergiopaniego/rl-envs-youtube-livestream-4-scripts |
| Class 4 合集 | https://huggingface.co/collections/sergiopaniego/training-agents-class-4-rl-environments |
| 课程总览 | https://huggingface.co/blog/huggingface/train-agents |
| OpenEnv | https://github.com/huggingface/OpenEnv |
| Repo2RLEnv | https://github.com/huggingface/Repo2RLEnv |
| Agent glossary | https://huggingface.co/blog/agent-glossary |
| MBPP | https://huggingface.co/datasets/google-research-datasets/mbpp |
| DeepCoder-Preview | https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset |
| coding-env Space | https://huggingface.co/spaces/sergiopaniego/coding-env |
| Trackio（Demo1） | https://huggingface.co/spaces/sergiopaniego/trackio-training-agents-4 |
| qwen3-1.7b-mbpp-grpo | https://huggingface.co/sergiopaniego/qwen3-1.7b-mbpp-grpo |
| OpenCode harness 博客 | https://huggingface.co/blog/sergiopaniego/trl-openenv-harness-training |
| Trackio（Demo2） | https://huggingface.co/spaces/sergiopaniego/opencode-hf-sandbox |
| Qwen3-8B-opencode-deepcoder-grpo | https://huggingface.co/sergiopaniego/Qwen3-8B-opencode-deepcoder-grpo |
| TRL 文档 | https://huggingface.co/docs/trl |
| RL envs guide Space | https://huggingface.co/spaces/AdithyaSK/rl-environments-guide |
| HuggingEnvs | https://huggingface.co/HuggingEnvs |

---

*笔记整理自 Hugging Face「Training Agents 4: From reward functions to environments」直播回放与官方投影片 / 配套脚本；公式与实验数字以屏幕与 README 为准。*
