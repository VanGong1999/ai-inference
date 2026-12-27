# Training Agents 3：Reinforcement Learning｜用 GRPO 做结果导向后训练 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握整场约 **77 分钟** Hugging Face 直播课的全部要点（从 **SFT / Distillation 的模仿上限** 切到 **稀疏奖励的 RL**、**GRPO 的一轮采样—打分—相对优势—更新**、**epsilon / beta 两道护栏**、**奖励函数即合同**、**组内必须有变异**、**DPO / PPO 对照**、TRL 曲线读法，以及三组实验：**长度假奖励 → MBPP 可验证奖励 → 故意可被刷的奖励**）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Training Agents 3: Reinforcement Learning** |
| 视频 | https://www.youtube.com/watch?v=ztdTed5egrM |
| 播放列表 | [Post-training Agents](https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5)（本集为列表 **index 5**） |
| 时长 | **约 1:17:20**（本地 `ffprobe` **4639.48 s**；元数据 `duration` **4640**） |
| 上传日期 | **2026-07-28**（YouTube `upload_date` **20260728**；投影片角标 **JULY 28th**） |
| 主办 | **Hugging Face** |
| 讲者 | **Ben Burtenshaw**（主讲 GRPO 概念与流程）· **Sergio Paniego**（TRL 实验、Trackio、脚本与答疑；画面名牌 **Sergio Paniego**） |
| 系列位置 | Class **3 / 4**：Class 1 **SFT on traces** → Class 2 **Distillation** → **本集 GRPO** → Class 4 **RL Envs** |
| 官方投影片 | Google Slides：[19v5_HR5B-1CPHuoZ-RXjhgBrGFXGnBNd6TfLhsXWT1c](https://docs.google.com/presentation/d/19v5_HR5B-1CPHuoZ-RXjhgBrGFXGnBNd6TfLhsXWT1c/edit?usp=sharing)（导出 PDF **28** 页，页面尺寸 **720×405 pt**，**16:9**） |
| 代码仓库 | https://github.com/burtenshaw/training-agents |
| 本集脚本卡 | https://huggingface.co/sergiopaniego/grpo-youtube-livestream-3-scripts |
| Trackio | https://huggingface.co/spaces/sergiopaniego/trackio-training-agents-3 |
| TRL 文档 | https://huggingface.co/docs/trl/en/grpo_trainer |

**章节（视频描述 / yt-dlp `chapters`）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction and series recap (SFT and Distillation) |
| 01:38 | Introduction to GRPO (Group Relative Policy Optimization) |
| 02:57 | Understanding the learning landscape and weight updates |
| 06:36 | Deep dive into GRPO: Loop, baseline, and guardrails |
| 09:00 | The reinforcement learning loop for LLMs |
| 10:12 | Comparing RL, Off-policy, and On-policy Distillation |
| 15:05 | Anatomy of a single GRPO step |
| 17:15 | Calculating the group baseline and advantage |
| 18:58 | Guardrails: KL Divergence and Clipping |
| 20:51 | Code implementation of rewards and advantages |
| 22:33 | Designing reward functions as contracts |
| 28:22 | The importance of variation in training groups |
| 32:15 | Strategies to prevent reward hacking |
| 35:05 | Comparing GRPO with DPO and PPO |
| 38:36 | GRPO parameters in TRL |
| 40:49 | How to interpret training curves (Reward, Entropy, KL) |
| 44:36 | Experiment 1: Minimal GRPO training with dummy rewards |
| 52:01 | Experiment 2: Training a coding agent with unit tests |
| 1:01:36 | Experiment 3: Analyzing a gameable reward (Reward Hacking) |
| 1:05:12 | Q&A and final recaps |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕（ASR）**——`yt-dlp --write-auto-sub` 多次 **HTTP 429** 后，改用 `info.json` 中 `automatic_captions.en` 的 **json3** timedtext（约 **1.3 MB**）清洗为带时间戳文本。TubeAlfred 当时 **额度不足（0 credits）**。本地 `faster-whisper` 因 PyAV API 不兼容未能完成。ASR 常见听写误差：**GRPO**→*GRO / GPO / ERPO / GPA*、**SFT**→*SFD*、**distillation**→*dissolation*、**PPO**→*PO*、**DPO**→*DBO*、**vLLM**→*Vlm*、**Trackio**→*Track.io / track IO*、**Sergio Paniego**→*Panego / Sio / Shio*、**MBPP**、**Qwen3-0.6B**、**HF Jobs** 等。专名、公式、超参与数字 **以课堂画面与[官方投影片](https://docs.google.com/presentation/d/19v5_HR5B-1CPHuoZ-RXjhgBrGFXGnBNd6TfLhsXWT1c/edit?usp=sharing) / 脚本 README 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本场 **Training Agents · Class 3（GRPO / RL）**。不含 Class 1 SFT 全文、Class 2 蒸馏推导全文、Class 4 环境搭建全文；口播会回指它们。

**画面说明**：概念页优先使用官方投影片 PDF 按 **192 dpi** 导出后再对齐为 **1920×1080** 的完整 **16:9** 画面（**未左右裁切、未裁白边**）。实验演示另嵌若干 **源视频原生 1920×1080** 直播帧（左侧摄像头小窗 + 右侧屏幕分享；含 Trackio / 脚本页）。源视频最高可用合并流为 **1920×1080**。

---

## 目录

1. [开场与系列位置](#1-开场与系列位置)
2. [今天换的是什么：学习信号](#2-今天换的是什么学习信号)
3. [议程：GRPO 五块积木](#3-议程grpo-五块积木)
4. [RL 三件套与象棋类比](#4-rl-三件套与象棋类比)
5. [一轮 GRPO：采样、打分、相对信号、更新](#5-一轮-grpo采样打分相对信号更新)
6. [组均值基线与优势](#6-组均值基线与优势)
7. [两道护栏：epsilon 与 beta](#7-两道护栏epsilon-与-beta)
8. [更新式在代码里长什么样](#8-更新式在代码里长什么样)
9. [奖励函数是可测试的合同](#9-奖励函数是可测试的合同)
10. [组内必须有变异](#10-组内必须有变异)
11. [如何防 reward hacking](#11-如何防-reward-hacking)
12. [对照 DPO 与 PPO](#12-对照-dpo-与-ppo)
13. [TRL 参数如何落入循环](#13-trl-参数如何落入循环)
14. [怎么读训练曲线](#14-怎么读训练曲线)
15. [实验 1：最短可跑通的假奖励](#15-实验-1最短可跑通的假奖励)
16. [实验 2：MBPP + 单测可验证奖励](#16-实验-2mbpp--单测可验证奖励)
17. [实验 3：故意可被刷的奖励](#17-实验-3故意可被刷的奖励)
18. [Recap 与 Q&A 要点](#18-recap-与-qa-要点)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)

---

## 1. 开场与系列位置

![标题页：Training Agents Class 3 Reinforcement Learning](slides/01_title.webp)

Ben 开场：这是 **Training Agents** 直播系列的 **第三场**，主题是 **reinforcement learning**；同场搭档是同事 **Sergio Paniego**。前两场是 **SFT on traces** 与 **distillation**——它们按顺序上最好，但也可独立回看；若已熟悉 SFT，可跳过第一场，但 **做 RL 前先掌握那些技能会轻松很多**。

![系列进度：SFT → Distillation → GRPO → RL Envs](slides/02_series_position.webp)

![直播画面：系列进度页](slides/26b_live_series_overview.webp)

投影片流程图：

**SFT on traces → Distillation → GRPO（本集高亮）→ RL Envs**

要点：

- Class 1：逐 token **模仿演示者轨迹**。  
- Class 2：模仿 **教师分布**（含在线蒸馏等）。  
- **两者都是 imitation**，上限是 **demonstrator / teacher** 能教什么。  
- 第四场会把 **同一套 GRPO** 接到 **agent 所处的环境（RL Envs）**；本集可看成 **GRPO part 1**，下场是 **part 2（世界 / harness）**。  
- 也会点到 GRPO 以外的 RL 算法作定位，但 **主线仍是 GRPO**：相对好学、多数用例够用。

---

## 2. 今天换的是什么：学习信号

![信号密度：SFT / Distillation / RL](slides/03_signal_change.webp)

「学习景观」里真正变的是 **用来更新权重的信号**：

| 方法 | 信号 | 密度 |
| --- | --- | --- |
| **SFT** | 每个位置一个 **目标 token** | **dense** |
| **Distillation** | 每个位置教师的 **整分布** | **更 dense** |
| **RL（本集）** | 每次尝试末尾的 **一个奖励标量** | **sparse** |

象棋类比（承接 Class 2）：别再只研究教练棋谱，自己上场；**没人逐步教你走子，每盘只给你胜负一个数**——这已足以 **越过你能模仿的任何人**。

口播补充：

- SFT 特别擅长学 **格式 / chat 结构 / 工具调用结构**，但也有 **emulation ceiling**：数据里没有的，很难凭空学会。  
- 离线蒸馏在某种意义上仍像 SFT；**online distillation** 用教师给 **学生自己的 rollout** 打分/排序，信号更贴任务。  
- RL 信号稀疏；也可做成 **process reward** 等更密的形式，但本集聚焦的 **GRPO** 并不自带蒸馏那种逐步 dense 监督——这是 **权衡**：影响任务怎么定义，也影响 **算法流水线顺序**。  
- 许多论文会先 **SFT 把模型 bootstrap 到某天花板**，再用 **RL 往上推**。

---

## 3. 议程：GRPO 五块积木

![How GRPO works 过渡页](slides/04_how_grpo_works.webp)

![本场将覆盖的五块](slides/05_agenda.webp)

Ben 预告五块：

1. **The loop**：policy / rollout / reward / update；一轮 GRPO 实际在做什么。  
2. **The group baseline**：学习信号从哪来，**为什么不需要 value model**。  
3. **Two guardrails**：**clipping** 约束「复用的一批」；**KL** 约束「整次 run」。  
4. **The reward contract**：verifier 能看见什么，以及 **为什么必须制造变异**。  
5. **Running it**：同一循环在 **TRL** 里怎么跑，以及 **跑歪了怎么从曲线读出来**。

随后 Sergio 做三组实验；产物（脚本、模型、Trackio）可接着玩，**不必一切从零重跑**。

---

## 4. RL 三件套与象棋类比

![Policy / Rollout / Reward](slides/06_rl_three_functions.webp)

通用 RL 循环拆成三个函数：

- **Policy**：模型本身；把 prompt 映射成 completion 分布——**你要训的就是它**。  
- **Rollout**：从 policy **采样** completions——模型自己对任务的尝试。  
- **Reward**：completion → **一个数**（越高越好）。

![象棋类比：RL / Off-policy KD / On-policy distillation](slides/07_chess_rl_kd_opd.webp)

![Distillation Landscape：采样轴 × 信号轴](slides/08_distillation_landscape.webp)

投影片把方法放到二维：

| | **sparse** | **dense** |
| --- | --- | --- |
| **on-policy** | **RL**（自己下棋，赛后才知道输赢） | **On-policy distillation**（你下，教练逐步点评） |
| **off-policy** | — | **SFT / Off-policy KD**（研究大师棋谱，逐步都有讲解） |

口播类比要点：

- **纯 RL**：周周去比赛，多数输偶尔赢——能学，但 **慢**，且容易「某次碰巧赢了就死记那一手」。  
- **Off-policy KD**：狂读大师棋谱——知识极 dense，但可能 **离你真实对手面不对题**。  
- **On-policy distillation**：自己下 + 逐步反馈——dense 且贴你的棋，但仍受 **教师能力** 限制。  
- 真实后训练流水线往往 **组合**：先离线/SFT **bootstrap**，再 RL 在自己轨迹上拿稀疏结果信号，甚至循环回退。

景观图口播收束：**RL = 最 on-policy 但 sparse；SFT = dense 但 off-policy；Class 2 的 on-policy distillation 夹在中间**。

---

## 5. 一轮 GRPO：采样、打分、相对信号、更新

![一轮 GRPO 示意图](slides/09_one_grpo_round.webp)

缩到 **一个训练 step** 的核心：

1. 从数据集取一个 **prompt**（例：给定局面走棋 / 写函数）。  
2. Policy 对该 prompt **生成多条 completion**（图示为 3 条；组大小是关键超参）。  
3. 用 **奖励函数**（多数时候就是 **Python 函数**，可多条合成）给每条轨迹打分。  
4. 得到一组分数后，在组内形成 **一个相对信号**，据此 **更新 policy**。  
5. 换下一个 prompt，重复——**扫过整个数据集**。

奖励例子（象棋语境）：赢棋、将杀、是否合法；可叠加多条 `reward_funcs`。

---

## 6. 组均值基线与优势

![组即基线](slides/10_group_baseline.webp)

![分数变成优势](slides/11_scores_to_advantages.webp)

名称里的 **Group Relative**：优化相对的是 **同一 prompt 下这一组 completion**，不是单独绝对分。

示意分数：**0**（非法） / **1** / **1**（合法但不强） / **2**（将杀）。相对 **组平均** 有的高于基线、有的低于基线。

投影片公式（**以屏幕为准**）：

\[
\textbf{advantage} = \frac{\textbf{reward} - \textbf{group mean}}{\textbf{group std}}
\]

含义：

- **正优势** → 提高该 completion 的对数概率。  
- **负优势** → 压低。  
- 幅度由相对强弱决定。  

因此：**组里有什么、组里怎么打分**，几乎定义了整步的学习方向。组内信息量不足时，优势接近 0，**这一步几乎白训**。

---

## 7. 两道护栏：epsilon 与 beta

![两道护栏、两个时间尺度](slides/12_two_guardrails.webp)

防止政策 **漂得太离谱**：

| 护栏 | 时间尺度 | TRL / 论文参数 | 作用 |
| --- | --- | --- | --- |
| **KL 相对起始策略** | **整次 run** | **`beta`** | 别离开初始能力太远（别从下棋漂到写散文） |
| **Clipping / batch limit** | **复用的一小批 rollout** | **`epsilon`** | 单批内别对旧采样策略走太猛 |

投影片原句：**epsilon bounds one reused batch；beta bounds the whole run — and its default of 0.0 loads no reference model at all.**

口播强调：TRL 里二者 **默认常为 0**（`beta=0` 时 **不加载 reference**），但实验里可以调；Sergio 会在曲线语境里再提。

---

## 8. 更新式在代码里长什么样

![更新伪代码：单步 vs 复用 rollout 的 clip](slides/13_update_code.webp)

Ben 强调：这些在 **TRL 里已实现**，你通常 **不用手写**；看懂有助于调参。

**每个 rollout 只更新一步时**（概念版）：

1. `rewards = [reward(r) for r in responses]`  
2. `advantages = (rewards - mean) / (std + 1e-4)`  
3. `seq_logp = (token_logp * completion_mask).sum(dim=1)`  
4. `loss = -(advantages * seq_logp).mean()`  

**复用同一批 rollout 做多步更新时**，加上 PPO 风格 ratio + clip：

- `coef_1 = exp(per_token_logps - old_per_token_logps)`  
- `coef_2 = clamp(coef_1, 1-epsilon, 1+epsilon)`  
- `per_token_loss = -min(coef_1 * advantages, coef_2 * advantages)`  

口播：生成是慢路径，所以会 **reuse rollouts**；**在「相对采样策略尚未变」的那一步，ratio≈1，clip 几乎不起作用**。

---

## 9. 奖励函数是可测试的合同

![奖励合同表：format × accuracy](slides/14_reward_contract.webp)

把奖励看成 **合同**：**你希望模型学会什么** ↔ **Python 函数实际奖励什么**。  
象棋版合同可以是 `is_checkmate` + `is_legal`；通用 agent 版常见拆成：

- **Format**：完成任务的前置结构（合法走子 / 工具调用格式 / 代码围栏）。  
- **Accuracy / success**：任务是否真正完成（赢棋 / 测试通过 / bug 修好）。

投影片表格（答案目标为 **72**；**Format=1、Accuracy=2、Total=Format+Accuracy**，**以屏幕为准**）：

| Answer | Reasoning | Format | Accuracy | Total |
| --- | --- | --- | --- | --- |
| `<answer>72</answer>` | Sound | 1.0 | 2.0 | **3.0** |
| `<answer>72</answer>` | Faulty, lucky guess | 1.0 | 2.0 | **3.0** |
| `<answer>71</answer>` | Fluent but wrong | 1.0 | 0.0 | **1.0** |
| `"The answer is 72"` 无标签 | Sound | 0.0 | 0.0 | **0.0** |
| `<answer>72</answer>` 后面还有多余文本 | Sound | 0.0 | 0.0 | **0.0** |

投影片结论：**推导漂亮但答错 → 失败；蒙对但格式对 → 仍可通过。优化器只能改进奖励能区分的东西。**

口播延伸：

- Format 规则写得太松（例如「文本里出现过 72 就算对」）会改变整张表的分数——**合同要与真实任务一致**。  
- 观众问 coding agent：仍可有 format（反引号 / 工具调用 schema），accuracy 常用 **测试套件**；下一场会谈 **SWE-bench** 一类用 **PR 测试当环境奖励**。  
- 还可叠更多目标：能编译、更短代码等——**奖励可堆栈**，复杂度上升。  
- **主 takeaway：把时间砸在奖励函数上**——相对 prompt / 任务，它决定 run 成不成功。

---

## 10. 组内必须有变异

![太难 / 太易 / 可用：组内要有分歧](slides/15_reward_variation.webp)

因为优势相对 **组均值**：

- 全对或全错 → **advantage ≈ 0** → **没信号**。  
- 需要 **组内有人赢有人输**（投影片第三列：0 / 1 / 1 / 2）。

象棋：一直打大师或一直碾业余都学不到；要打 **能给你输赢混杂** 的对手。

可调「旋钮」（口播）：

1. **换模型强弱**——科研/教学可用，产品上常被硬件与流水线绑死。  
2. **改 prompt / 任务难度**（给更多或更少信息）。  
3. **改奖励**——例如加 **format / compile** 这类更容易先拿到的分项，即使最终任务未成功也能制造可学信号。  

目标：尽量让组里出现 **可学习的成功样本**。口播提到 DeepSeek 文中的 **「aha moment」**：学习过程中变异与能力忽然对齐、曲线起飞的阶段。

---

## 11. 如何防 reward hacking

观众高频问题：**如何防止模型靠捷径 / 蒙对刷奖励？**

Ben 的直球回答：**设计一个不允许被刷的函数**——说起来轻松，实操很难。例子：

- 开放式 regex 的 format 奖励被钻空子。  
- 象棋里发现「把对方的王掀翻就算赢」之类 **荒谬但符合字面规则** 的漏洞。

更可执行的工程做法：

1. **盯指标**：例如 **entropy 掉得很低**（行为极重复）但 **reward 仍涨** → 报警。  
2. **盯数据 / trajectory**：别只欣赏曲线；始终打开窗口看 agent 实际在干什么。资深工程师会 **大量看数据本身**。  
3. 实验 3 会故意展示：**训练奖励↑、真实测试质量↓**。

---

## 12. 对照 DPO 与 PPO

![DPO 离线偏好 vs GRPO 在线采样](slides/16_dpo_vs_grpo.webp)

![PPO 要训 critic；GRPO 用组均值代替](slides/17_ppo_drops_critic.webp)

### DPO（Direct Preference Optimization）

- **离线**：数据行是 **prompt + chosen + rejected**。  
- 用冻结 reference 比较策略概率并更新；**同一组 chosen/rejected 反复复用**。  
- 优点：更早出现、**有时更简单**；任务若能离线成对表示，可能够用。  
- 缺点：偏好对可能 **过时 / 离当前 policy 行为太远**——甚至可能把模型拉差。  
- 另有 **online DPO** 变体值得尝试；但学 LLM-RL 时，**GRPO 把整环放进 Python 函数**，是很好的入门。

### PPO

- InstructGPT / 早期 RLHF 的代表；很多属性被后续算法继承，**论文值得读**，但 **不太再是首选第一站**。  
- 相对 GRPO：**更复杂**，常要 **额外的 reward model** 给每次生成打分 → **成本更高**。  
- 优势场景：风格等 **难写成确定性函数、却适合用模型打分** 的属性。

投影片「What GRPO drops: the critic」：

- **PPO**：训 value model，给部分 completion 逐步估最终奖励；代价是 **第二套骨干 + 优化器 + 训练问题**。  
- **GRPO**：用 **组均值** 估期望奖励 → **无第二模型**；代价是 **每个 prompt 必须多样本生成** 才有信号。

---

## 13. TRL 参数如何落入循环

![GRPOTrainer 极简片段](slides/18_grpo_trainer_snippet.webp)

![Experiments 分区页](slides/20_experiments_section.webp)

![TRL 中的 GRPO 示例代码页](slides/21_grpo_in_trl.webp)

概念循环 ↔ TRL 旋钮（口播）：

| 阶段 | 参数 / 概念 |
| --- | --- |
| 采样组 | **`temperature`**、**`num_generations`（组大小）**、**`max_completion_length`**、是否 **`use_vllm`** |
| 打分 | 多个 `reward_funcs`；可用 **`reward_weights`** 缩放（防 format 压过 accuracy） |
| token loss | **`epsilon` / epsilon_high**、**loss type**（口播提到常见为 **cross entropy** 一类设定，**以屏幕/文档为准**） |
| 更新 | **`beta`（相对起始策略）**、**`learning_rate`**、每代步数 / 迭代次数（影响「有多 online」） |

极简调用形态（投影片）：

```python
trainer = GRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    reward_funcs=[format_reward, accuracy_reward],
    args=GRPOConfig(num_generations=8, beta=0.0),
    train_dataset=dataset,
)
```

文档：https://huggingface.co/docs/trl/en/grpo_trainer

---

## 14. 怎么读训练曲线

![Reading the run：healthy / stalled / collapsing](slides/19_reading_the_run.webp)

Ben 的读图启发式（直播用 **Trackio** 看）：

**Healthy**

- **Format** 类易奖励应 **较快上升**。  
- **Accuracy / 任务成功** 可更慢，但仍应改善。  
- **Entropy**：大致 **缓降、别暴涨暴跌**。  
- **Completion length**：视任务而定；**突然狂涨或狂跌** 要怀疑。  
- **Reward spread**：拟合趋势可平，但应保持 **健康分散**（有变异）。

**Stalled**

- 各奖励几乎不动；**`frac_reward_zero_std` 接近 1 / reward_std≈0**（**以屏幕曲线标签为准**）。  
- 去 probe 数据；甚至先用 **更强 API 模型** 跑同一奖励，看任务本身是否可行。

**Collapsing / hacking 嫌疑**

- Entropy **塌缩**；length **异常拉长**；某一可刷奖励独涨；**KL（beta>0 时）飙高**。

现场建议：先看 Sergio 已跑好的 Trackio，建立「正常长什么样」的直觉。

---

## 15. 实验 1：最短可跑通的假奖励

![实验 1：逼近 20 字符](slides/22_exp1_minimal.webp)

![直播：实验 1 的 reward_len 脚本](slides/28b_live_exp1_script.webp)

![直播：Trackio 项目 minimal，假奖励曲线上升](slides/28_live_trackio_exp1.webp)

Sergio：TRL 提供 **`GRPOTrainer`**；实验在 **Hugging Face Jobs** 上跑——**笔记本可提交脚本**，远程出模型与 Trackio。

**实验 1 目的**：在接真实任务前，证明 **GRPO 优化的就是你返回的那个数**。

- 奖励：completion 长度 **靠近 20 字符** → `reward = -abs(20 - len(...))`（脚本对 chat message 取 `content`；**以脚本为准**）。  
- 模型：**`Qwen/Qwen3-0.6B`**（关闭 thinking，只要答案本身）。  
- 数据：**`trl-lib/tldr`**（只要 **prompt**；GRPO **不需要标签**）。  
- 观察：Trackio 上奖励很快上去——模型在学「短到约 20 字符」，**这当然不是真实目标**，但正好衔接 reward hacking 直觉。

脚本：`train_grpo_minimal.py`（Hub：`sergiopaniego/grpo-youtube-livestream-3-scripts`）。

---

## 16. 实验 2：MBPP + 单测可验证奖励

![实验 2：MBPP，reward = 通过测试比例](slides/23_exp2_mbpp.webp)

![任务是否给信号](slides/24_task_signal_check.webp)

![扫组大小 k=2/8/16](slides/25_num_generations_sweep.webp)

![直播：可验证奖励代码讲解](slides/29_live_exp2_reward_code.webp)

这是 **RLVR（reinforcement learning with verifiable rewards）**：**无奖励模型、无人标偏好**——跑断言即可。

流程：

1. 数据：**MBPP**（`google-research-datasets/mbpp`，`full`）；短 Python 题 + **unit tests**。  
2. 模型写函数（要求放在 ```python 代码块）。  
3. `tests_reward`：抽出代码，对每条 assert 子进程执行（timeout），**reward = 通过比例**。  
4. 演示环境里用裸 subprocess；脚本注明 demo 可接受，生产应上 **Hugging Face Sandboxes / E2B** 等沙箱。

**训前探信号**（投影片 + README）：

- 对 **Qwen3-0.6B**，每题 **k=4** 采样：  
  - **mean reward ≈ 0.22**  
  - **20 个 prompt 组里约 10 组 mixed**  
- 全 0 → 太难；全 1 → 太易；**mixed → 才有优势信号**。任务要放在模型能力 **边缘**。

**旋钮：`num_generations`（组大小）** 扫 **k = 2 / 8 / 16**：

- k=2：只跟 **一个兄弟** 比。  
- k=16：跟 **一群** 比。  
- 固定 batch 时：**k 越大，每步见到的不同 prompt 越少**（README：k=16 时一步可能只有 1 个 prompt；k=2 可到 8 个）。

脚本 README 记录的 **300 step 示意结果**（**以 README / Trackio 为准**）：

| num_generations | reward（起 → 终） | 组内无方差比例 |
| --- | --- | --- |
| 2 | 0.41 → 0.58 | ~75% |
| 8 | 0.41 → **0.67** | ~40% |
| 16 | 0.39 → 0.61 | ~30% |

现场 Trackio 有时加载失败，Sergio 请观众自行打开 Space 看三组曲线。模型示例：`sergiopaniego/qwen3-0.6b-mbpp-grpo-k{2,8,16}`。

---

## 17. 实验 3：故意可被刷的奖励

![实验 3：reward hacking](slides/26_exp3_reward_hacking.webp)

![直播：gameable reward 脚本](slides/30_live_exp3_gameable.webp)

同一 MBPP + 同一模型，但训练奖励改成 **「Python 代码块数量（最多计 4 块）/4」**——**故意可刷**。  
真实 `tests_reward` 仍计算，但 **`reward_weights = [1.0, 0.0]`**：**只训练可刷项，测试奖励仅日志**。

期望现象：

- **训练奖励 ↑**  
- **真实 tests 奖励 ↓**  
- 完成长度可能顶到上限 → **length gaming + collapse** 同屏可见  

脚本：`train_grpo_pathological.py`。  
口播：这时要回去检查奖励、模型、超参与数据——**曲线好看 ≠ 任务学会**。

---

## 18. Recap 与 Q&A 要点

![Recap 六宫格](slides/27_recap.webp)

投影片 Recap：

1. **Imitation → outcomes**：SFT 抄示范；RL 训结果。  
2. **Group sampling**：每 prompt 多样本再打分。  
3. **Relative advantage**：组均值当基线；**无 RM、无 critic**。  
4. **Verifiable rewards**：普通函数检查输出。  
5. **TRL on HF Jobs**：`GRPOTrainer` 跑通环。  
6. **Read the curves**：reward / KL / length 暴露 hacking、collapse、length gaming。

**Q&A（口播节选，ASR 噪声大，细节以屏幕与常识核对）**：

- 前两场回放：Hugging Face YouTube，以及 LinkedIn / X 账号帖子。  
- 测试集该多大：教学可从 **几千** 样本起步；论文常见 **数十万+**；Sergio 示意实验大约 **数百 step** 量级也能看到信号（口播「约 200 steps」类说法，**以 Trackio / README 的 300 steps 为准**）。  
- 如何检查泛化 / 防塌缩：提高 **`num_generations`**、综合多条曲线与多组测试，而不是盯单一数字；组是「可能性地貌」，还可用温度、多奖励等制造变异，再从默认超参 **由简入繁** 迭代。

---

## 19. 工程经验

1. **先 SFT（或蒸馏）再 GRPO** 是常见顺序：dense 信号先把格式与基本能力 bootstrap 到天花板，再用稀疏结果信号往上推。  
2. **奖励函数 = 产品规格**：format 与 accuracy 拆开、可加权；写之前先 **干跑 / smoke test / 人工看轨迹**。  
3. **训前先测「组内是否 mixed」**：全 0 / 全 1 都训不动；把任务放在模型能力边缘。  
4. **`num_generations` 不是越大越好**：更大组 → 更稳基线、更少零方差，但 **每步 prompt 多样性下降**；要扫。  
5. **`beta=0` 默认不加载 reference**：省算力，但也少了整 run KL 锚；漂太远再开。  
6. **生成是瓶颈**：TRL 示例用 **vLLM colocate**；reuse rollout 时才真正需要 epsilon clip。  
7. **执行模型代码必须沙箱化**：demo 的 subprocess 在 disposable Job 里可接受，容器仍有 `HF_TOKEN`；生产用 **HF Sandboxes / E2B**。  
8. **Qwen3 关 thinking**：要 completion 直接是代码/答案时设 `chat_template_kwargs={"enable_thinking": False}`。  
9. **永远对照「真指标」**：像实验 3 那样，把不可训练的真实测试奖励 **weight=0 只打日志**，避免自欺。  
10. **曲线 + 轨迹双看**：entropy、length、KL、`frac_reward_zero_std` 与抽查 completion 一起看。  
11. **用 HF Jobs + Trackio** 做可复现实验面：脚本进 Hub，曲线进 Space，方便从别人的 run 接着玩。  
12. **下一课接环境**：本集奖励多是「函数打 completion」；Class 4 把同一 GRPO 接到 **terminal / SWE 等 agent 世界**。

---

## 20. 数字核对与口播勘误

| 项目 | 笔记取值 | 依据 | 备注 |
| --- | --- | --- | --- |
| 视频时长 | **4639.48 s ≈ 1:17:19** | `ffprobe` | 描述约 1:17:20；元数据 4640 s |
| 上传 / 投影片日期 | **2026-07-28** | `upload_date` / 标题页 JULY 28th | — |
| 投影片页数 | **28** | `pdfinfo` | 若干页以图为主、可提取文字很少 |
| 画面分辨率 | **1920×1080** | 源视频流 | 笔记截图保持完整 16:9 |
| 训前 MBPP 探查 | mean reward **0.22**；**10/20** 组 mixed（k=4） | 投影片 + 脚本 README | ASR 一致 |
| k 扫描结果 | 见 §16 表 | 脚本 README「300 steps」 | 直播口播未完整念表；**以 README/Trackio 为准** |
| 实验 step | README **`--max_steps 300`** | 脚本 | 口播有「约 200」量级说法，以配置为准 |
| 学习率等 | **`2e-6`**，temperature **0.7** 等 | README 命令 | — |
| `beta` 默认 | **0.0**（不加载 reference） | 投影片 | — |
| 算法名 | **GRPO** | 投影片 / TRL | ASR 常听成 GRO/GPO/ERPO/GPA |
| 讲者名 | **Sergio Paniego** | 画面名牌 | ASR 常听成 Panego 等 |
| 假奖励目标长度 | **20 characters** | 投影片 / `reward_len` | — |
| 可刷奖励 | 最多 **4** 个 python code block | `gameable_reward` | — |
| Trackio 现场 | 部分时段 **加载失败** | 口播 | 请直接打开 Space |
| 评论跨平台 | LinkedIn/X 评论未必打通 | Sergio 口播 | 回看以 YouTube 为主 |

---

## 21. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=ztdTed5egrM |
| 播放列表 Post-training Agents | https://www.youtube.com/playlist?list=PLo2EIpI_JMQvQZm-kVlz4wY1vWF0LBcf5 |
| 投影片 | https://docs.google.com/presentation/d/19v5_HR5B-1CPHuoZ-RXjhgBrGFXGnBNd6TfLhsXWT1c/edit?usp=sharing |
| 仓库 training-agents | https://github.com/burtenshaw/training-agents |
| Class 3 脚本 | https://huggingface.co/sergiopaniego/grpo-youtube-livestream-3-scripts |
| Trackio Space | https://huggingface.co/spaces/sergiopaniego/trackio-training-agents-3 |
| TRL GRPO 文档 | https://huggingface.co/docs/trl/en/grpo_trainer |
| 数据 trl-lib/tldr | https://huggingface.co/datasets/trl-lib/tldr |
| 数据 MBPP | https://huggingface.co/datasets/google-research-datasets/mbpp |
| 模型 Qwen3-0.6B | https://huggingface.co/Qwen/Qwen3-0.6B |
| HF Sandboxes | https://huggingface.co/docs/huggingface_hub/guides/sandbox |
| 示意产出 k2/k8/k16 | https://huggingface.co/sergiopaniego/qwen3-0.6b-mbpp-grpo-k8 （同前缀 k2 / k16） |

---

*笔记整理自 Hugging Face「Training Agents 3: Reinforcement Learning」直播回放与官方投影片 / 配套脚本；公式与实验数字以屏幕与 README 为准。*
