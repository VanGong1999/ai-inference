# RLHF Foundations：IFT、Reward Modeling、Rejection Sampling（Post-Training Course Lecture 2）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本讲全部要点——**instruction fine-tuning（IFT/SFT）与 chat templates**、**Bradley-Terry reward model 推导与变体（margin / K-wise / ORM / PRM / generative RM）**、**rejection sampling 与 Best-of-N**。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **RLHF Foundations, IFT, Reward Modeling, Rejection Sampling \| Post-Training Course Lecture 2** |
| 视频 | https://www.youtube.com/watch?v=4gIwiSPmQkU |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集约 index 4） |
| 时长 | **约 49:49**（本地 `ffprobe` **2989.011882 s**） |
| 上传/发布 | YouTube 显示约 **2026-04-14**（TubeAlfred `publish_date`） |
| 讲者 | **Nathan Lambert**（RLHF Book / Interconnects；课程站点 [rlhfbook.com/course](https://rlhfbook.com/course)） |
| 对应书章 | 屏幕与课件：**Chapters 4, 5 & 9**（IFT、Reward Models、Rejection Sampling） |
| 官方投影片 | PDF：[lec2-chap4-5-9/slides.pdf](https://rlhfbook.com/teach/course/lec2-chap4-5-9/slides.pdf) · 源码 Markdown：[GitHub `lec2-chap4-5-9.md`](https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec2-chap4-5-9.md?plain=1) |
| 课程/书 | [rlhfbook.com](https://rlhfbook.com) · [Course](https://rlhfbook.com/course) · [Code](https://rlhfbook.com/code) · Manning / Amazon 购书链接见视频描述 |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro & Lecture Overview |
| 02:24 | IFT / Chat Templates |
| 21:18 | Reward Models Overview / Derivation |
| 33:44 | Reward Model Variants |
| 43:57 | Rejection Sampling |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（经 TubeAlfred 拉取；本机 `yt-dlp` 成功下载了 **1920×1080** 视频）。ASR 常把 **Jinja**、**Tülu / Tulu**、**Olmo / OLMo**、**Plackett-Luce**、**Bradley-Terry**、专有名词听错。术语、公式、页脚页码 **以课堂画面与官方投影片 / RLHF Book 为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Lecture 2。含开场、IFT、RM 推导与变体、rejection sampling 与收尾。不含后续 RL / DPO / Reasoning 正课正文（仅预告）。Q&A 2 中提到的 **Bradley-Terry loss 勘误** 见文末提示，正文以本讲屏幕推导为主。

**画面说明**：截图均为源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）。右侧常有讲者摄像头小窗，左侧为完整幻灯片；页脚常见 **Lambert *n*/71**（**以屏幕为准**；官方 PDF/`pdfinfo` 约 74 页、Markdown 分片约 70，编号可能与录屏略有出入）。

---

## 目录

1. [开场：为何把这三章绑在一起](#1-开场为何把这三章绑在一起)
2. [Part 1：Instruction tuning 放在哪里](#2-part-1instruction-tuning-放在哪里)
3. [历史脉络：从 T5/FLAN 到 ChatGPT 后的 SFT](#3-历史脉络从-t5flan-到-chatgpt-后的-sft)
4. [Chat templates：模型真正「看见」的语言](#4-chat-templates模型真正看见的语言)
5. [Jinja 痛点与 Harmony](#5-jinja-痛点与-harmony)
6. [模型学什么：prompt masking 与 IFT 最佳实践](#6-模型学什么prompt-masking-与-ift-最佳实践)
7. [Prompt 预算、合成数据与 SFT 设计流程](#7-prompt-预算合成数据与-sft-设计流程)
8. [Part 2：Reward model 在 RLHF 里的角色](#8-part-2reward-model-在-rlhf-里的角色)
9. [经典 RL vs RLHF 与偏好对数据](#9-经典-rl-vs-rlhf-与偏好对数据)
10. [Bradley-Terry 与 RM loss 推导](#10-bradley-terry-与-rm-loss-推导)
11. [RM 架构与三行代码 loss](#11-rm-架构与三行代码-loss)
12. [变体：margin、K-wise、ORM、PRM](#12-变体margink-wiseormprm)
13. [生成式 RM 与 RM 评测](#13-生成式-rm-与-rm-评测)
14. [Part 3：Rejection sampling 与 Best-of-N](#14-part-3rejection-sampling-与-best-of-n)
15. [整条最简 pipeline 与下一讲](#15-整条最简-pipeline-与下一讲)
16. [工程经验](#16-工程经验)
17. [数字核对与口播勘误](#17-数字核对与口播勘误)
18. [本场关键链接速查](#18-本场关键链接速查)

---

## 1. 开场：为何把这三章绑在一起

![标题页：Lecture 2 IFT, Reward Models, Rejection Sampling](slides/01_title.webp)

西雅图雨天录制。本讲进入书中 **核心训练方法** 段落后的第一块：**instruction tuning（IFT，亦称 SFT）**、**reward models**、**rejection sampling**。Nathan 强调：**奖励模型一节是体量最大的部分**；IFT 本可单独开课，这里侧重 **直觉与 rough edges（尤其 chat templates）**；rejection sampling **很多正式配方在用，但公开可复现研究偏少**，希望更多人去做。

![本讲目录：高亮 Instruction tuning、Reward models、Rejection sampling](slides/02_toc.webp)

课件把全书章节地图摊开：本讲对应 **Core training pipeline** 里加粗的 **4 Instruction tuning、5 Reward models、9 Rejection Sampling**（中间的 RL / Reasoning / Direct alignment 留给后续）。课程首页与源码路径写作 **Chapters 4, 5 & 9**。

![为何把这三章合讲：最简完整路径](slides/03_why_three.webp)

**为何绑在一起（教学 + 管线）**：

1. **Instruction tuning** 教会模型 **遵循指令的格式**（chat 格式）。
2. **Reward models** 从人类偏好里学到 **可打分的质量信号**。
3. **Rejection sampling** 用这些分数 **筛更好的补全再 SFT**——一种 **还没上满血 RL** 的优化。

这是从预训练模型走到「带奖励模型的偏好调优」的 **最简单完整路径**，也是后面讲 PPO / 完整 RLHF 之前的垫脚石。

---

## 2. Part 1：Instruction tuning 放在哪里

![Part 1 Instruction tuning 分隔页](slides/04_part1_break.webp)

![IFT/SFT 在 RLHF pipeline 中的位置](slides/05_where_ift_fits.webp)

**Instruction fine-tuning（IFT）= supervised fine-tuning（SFT）**，是 post-training 的 **第一步**：

- 输入：只会 **next-token** 的 **base model**
- 目标：学会在 **对话格式** 里 **follow instructions**
- 地位：后续 preference tuning、以及数学/代码等 RL 配方的 **共同地基**

幻灯片上的经典 InstructGPT 风格 pipeline：**Base →（~10k human instructions）→ SFT Model**；再收集 **~100k human preferences** 训 **Reward Model**，并对 **SFT 模型做 PPO**（可复用偏好里的 prompts）得到 **Aligned Model**。口播补充：如今还有 **mid-training** 等阶段交叠，但「学会问答/对话格式」这一步的直觉仍然成立。

**口播金句**：IFT 极其强——很多专用模型 **只靠高质量 IFT** 就够用；**1–10K** 领域样本有时就能动；也可扩到百万级 prompts（如 OpenThoughts3）；别因为它「不花哨」就跳过——**所有 post-training 都应先问：IFT 还能挖多深？**

---

## 3. 历史脉络：从 T5/FLAN 到 ChatGPT 后的 SFT

![两条研究脉络汇合到 instruction tuning](slides/06_two_lines.webp)

两条线汇合：

1. **统一 text-to-text**：T5 等表明多种 NLP 任务可写成「文本进、文本出」。
2. **指令 + 多任务泛化**：FLAN、T0、Natural Instructions 等说明：用显式指令、多样任务训练，能提升 **zero-shot**。

**ChatGPT 之后**，Alpaca、OpenAssistant、Tulu 等把「把模型训成助手」做成可复现的开放配方；此前很多模型仍是 **单任务微调**。本讲后半对 IFT 的重点，几乎全压在被忽视的 **chat templates** 上。

---

## 4. Chat templates：模型真正「看见」的语言

![Chat templates：system / user / assistant 角色](slides/07_chat_templates.webp)

模型需要结构化格式来区分 **谁在说话**、**该从哪里开始生成**。早期模板常见三角色：

- **System**：人设 / 约束
- **User**：用户话
- **Assistant**：模型回复

示例（ChatML 风格，**以屏幕为准**）：

```text
<|im_start|>system
You are a friendly chatbot who always responds in the style of a pirate<|im_end|>
<|im_start|>user
How many helicopters can a human eat in one sitting?<|im_end|>
<|im_start|>assistant
```

模型继续生成，直到打出 **end-of-text / end-of-message** 一类特殊 token（此例为 `<|im_end|>`）。

![messages 列表如何变成模板文本](slides/08_messages_to_template.webp)

**数据侧**常见存储是与模型无关的 `messages = [{role, content}, ...]`；**模型侧**则是带特殊 token 的纯文本。Hugging Face 生态用 **`tokenizer.apply_chat_template(messages)`** 做转换。训练数据在最后一轮还要带上 **assistant 目标回复**；若只是推理 prompt，则停在 `<|im_start|>assistant` 等生成前缀。

用户在 App 里看到的是漂亮聊天气泡；模型始终只见 **token 序列**。没有结构，就无法稳定地「该答的时候答、该停的时候停」。

![Zephyr 与 Tulu 等不同特殊 token](slides/10_templates_vary.webp)

**不同模型族特殊 token 不同，但角色结构类似**。课件对比 **Zephyr**（`<|system|>` / `<|user|>` / `</s>` 等）与 **Tulu**（`<|user|>` / `<|assistant|>` / `<|endoftext|>`）。它们都写在 tokenizer 配置的 **Jinja** 里，经 `apply_chat_template` 应用。社区花了很久才在数据格式上大致收敛，方便迁移训练设置。

多轮对话就是 **user / assistant 交替**，整段历史打进 **同一条 token 序列**；生成时模型把先前轮次都当上下文。口播提醒：录制时部分代码块语法高亮可能乱——**以文本内容为准**。

---

## 5. Jinja 痛点与 Harmony

![Jinja chat templates 的工程痛点](slides/09_jinja_pain.webp)

底层实现是 tokenizer 配置里的 **Jinja 片段**：循环 `messages`、拼 role、可选 `add_generation_prompt` 再追加 assistant 前缀。Nathan 直言：**极难看、难读**；newline / `trim` / 角色交替规则与 **训练数据必须严格对齐**；修 system prompt、修 tool 边界时经常「最后一刻改模板」。**小团队做 RLHF 的大量 rough edges 就出在这里**。推理模型（thinking on/off、effort）、**tool use** 只会让模板更复杂。

![OpenAI Harmony：用 channels 替代纯 Jinja](slides/11_harmony.webp)

![Harmony 示例：analysis / commentary / final](slides/12_harmony.webp)

**OpenAI Harmony**（随 **gpt-oss** 放出）：用 **Rust 渲染器** + 库（PyPI `openai-harmony`）替代「巨型 Jinja 字符串」，并把输出拆成 **channels**：

- **`analysis`**：内部推理 / CoT（对用户隐藏）
- **`commentary`**：tool calls
- **`final`**：面向用户的最终回答

动机：Jinja 很难干净处理 tool 的 **`tojson` 转义** 与边界歧义。口播：概念更好，但 **社区迁移慢**，标准惯性很强。Python API 侧用 `render_conversation_for_completion` / `for_training` 一类接口，对应旧模板里的 `add_generation_prompt` 分叉。

---

## 6. 模型学什么：prompt masking 与 IFT 最佳实践

![Prompt masking：只在 assistant token 上算 loss](slides/13_prompt_masking.webp)

**Prompt masking**：IFT 时通常 **只让模型学习预测 assistant 回复**，system/user token **不进 loss**——学的是 **怎么答**，不是 **怎么问**。多轮有两种常见策略：

1. **只训最后一轮 assistant**
2. **训所有 assistant 轮次**（只 mask user/system）

这是影响「是否过拟合 prompt 分布、多轮是否稳」的关键实现细节。

![IFT 最佳实践：质量优先与训练超参](slides/14_best_practices.webp)

**数据质量 > 盲目堆量**：

- 补全质量关键（prompt 常被 mask，梯度主要来自回复）
- 量级上：**约 100 万 prompts** 往往已能做出很强、可接 RLHF 的模型；再加有收益但递减；**推理模型兴起后，SFT prompt 条数反而有所下降**（开放问题）
- **最好的 prompts = 对齐下游任务分布**

**相对预训练的训练差异**（课件数字，**以屏幕为准**）：

- **Batch**：小得多（例：序列 batch **256** vs 预训练 **1024–2048**）
- **学习率**：低 **1–2 个数量级**（例：**1e-5** vs **3e-4**），减轻窄分布过拟合
- **Loss**：仍是交叉熵，但 **仅 unmasked assistant tokens**

口播：工具链从「专用微调库」逐渐回到更高吞吐的统一训练栈，但超参形状与预训练仍不同。

---

## 7. Prompt 预算、合成数据与 SFT 设计流程

![IFT 数据规模演变：10K 到大规模合成](slides/15_data_scaling.webp)

规模演变：

- **ChatGPT 早期 / InstructGPT 量级**：**约 10K** 高质量人工样本即可 SOTA 档（另见 Hugging Face **No Robots** 等复现尝试）
- **当前主流**：大规模 **合成 + 严格过滤**
- 推理时代：不只「条数」，还有 **每条 token 数 / 上下文**——课件对比 **Tülu 3 SFT ~3e8 tokens** 量级 vs 约一年后 **Olmo 3 reasoning SFT ~2e10 tokens**（口播亦提到数百 M vs **10–20B** tokens 量级；**以屏幕与论文为准**）

![各 post-training 阶段的 prompt 预算示例](slides/16_prompt_budgets.webp)

**Prompts 是每一阶段的起始原料**。先有 **对准技能的评测**，再有 **代表查询的 prompts**。Tülu 3 配方量级示例（Lambert et al., 2024）：

| 阶段 | Prompt 量级（例） |
| --- | --- |
| SFT | **~100 万** |
| Preference FT | **~100 万**（可与 SFT 部分重叠） |
| RL FT | **~1万–10万**（高质量 RL 数据更稀） |

单域常常 **1K–10K** prompts 才开始看见提升；多域拼起来容易到百万。数字方差很大——关键是 **prompts 控制你优化的任务分布**。

![Self-Instruct 式合成补全流程](slides/17_synthetic_sft.webp)

![SFT 设计：data mixing 与 data curation 双轨](slides/18_sft_design.webp)

**合成补全**（Self-Instruct 脉络）：种子高质量 prompts → 强 LM 改写出更多指令 → 再生成补全 → 轻松扩 **10×**。**回复质量**相对好办（强教师模型）；**难的是 OOD / 新任务的人类数据**（录制时点名知识劳动：医疗、法律等）。

**SFT 设计双轨迭代**（Tülu / Olmo 经验）：

1. **Data mixing**：先混合现成相关数据集，看天花板；并花大量精力 **删数据仍保持性能**。
2. **Data curation**：对着落后的评测集 **定向造数据 / 过滤**。

循环：混合 → 评测 → 补洞 → 再混合。最终 recipe 背后是 **几十到上百次训练**；开发过程的算力往往大于「最后那一次」正式 post-train（相对预训练仍便宜）。口播：录制后会改网上幻灯片，**页码可能与录像略有差别**。

---

## 8. Part 2：Reward model 在 RLHF 里的角色

![Part 2 Reward models 分隔页](slides/19_part2_break.webp)

![Reward model 充当环境奖励信号](slides/20_rm_role.webp)

进入本讲 **最长、最硬** 的一块。口播前置：把 RM **训好** 仍是工业界手艺，公开文献翻译不足；他参与的 **RewardBench2** 等想搞清「什么叫对训练有用的好 RM」，答案仍不完整——**尤其数据**。本讲少谈偏好数据本身（后面章节补）。

在 RLHF 里，**reward model ≈ 环境的奖励函数**：

- 把主观、复杂的人类判断压成 **一个标量** \(r_\theta(y\mid x)\)
- 与经典 RL 不同：这个奖励 **可学、可控**，但也因此 **不精确、易过优化**
- 图中常见结构：策略生成 \(y\) → RM 打分；同时用 **冻结参考模型** 算 **KL 惩罚**，避免策略飘太远，再做 RL 更新

---

## 9. 经典 RL vs RLHF 与偏好对数据

![经典 RL：MDP 与累积回报](slides/21_classical_rl.webp)

![经典 RL 与 RLHF 设定对比](slides/22_rl_vs_rlhf.webp)

**经典 RL / MDP**：状态、动作、转移、逐步奖励、折扣，优化轨迹回报。

**RLHF 常见简化**：

- **没有真实环境**：prompt 从数据集采样
- 奖励是 **学出来的 proxy**
- 多为 **整段回复一个标量**（bandit 味，而非逐步环境奖励）
- 目标常带 **KL 正则**：\(\mathbb{E}[r_\theta(x,y)] - \beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\)

训练 RM 的数据形态：同一 prompt 下 **两条回复 side-by-side**，标注 **chosen / rejected**。好的 RM 要抓住「为何 A 优于 B」的细信号（也有明显很差的 coarse 负例）。

---

## 10. Bradley-Terry 与 RM loss 推导

![Bradley-Terry 偏好概率模型](slides/23_bradley_terry.webp)

**概率模型** = 假定真实判断服从的数学形式，再拟合参数。经典 pairwise RM 用 **Bradley-Terry（1952）**：

\[
P(i>j)=\frac{p_i}{p_i+p_j}
\]

令 \(p_i=e^{r_i}\)，得

\[
P(i>j)=\sigma(r_i-r_j)
\]

**只有分数差有意义**；全体加常数，偏好不变。这是早期 RLHF 证明好用的近似，**不是自然定律**。

![把 BT 接到 prompt 条件的 chosen/rejected](slides/24_bt_to_rm.webp)

![BT 概率：对 yc、yr 打分](slides/25_derive_loss_1.webp)

对 prompt \(x\)、chosen \(y_c\)、rejected \(y_r\)：

\[
P(y_c>y_r\mid x)=\frac{\exp(r_\theta(y_c\mid x))}{\exp(r_\theta(y_c\mid x))+\exp(r_\theta(y_r\mid x))}
\]

目标：找 \(\theta\) **最大化** 该概率 → chosen 分更高。

![推导：除以 exp(rc) 化成 sigmoid 形式](slides/26_derive_loss_2.webp)

推导要点（逐步写在课件上）：分子分母同除 \(\exp(r_\theta(y_c\mid x))\)，得到

\[
\arg\max_\theta\;\frac{1}{1+\exp(r_\theta(y_r\mid x)-r_\theta(y_c\mid x))}=\arg\max_\theta\;\sigma\big(r_\theta(y_c\mid x)-r_\theta(y_r\mid x)\big)
\]

再对数据取 **\(\log\)**（注意 \(\mathbb{E}[\log P]\neq \log\mathbb{E}[P]\)），翻成最小化，得到标准损失：

\[
\mathcal{L}(\theta)=-\log\sigma\big(r_\theta(y_c\mid x)-r_\theta(y_r\mid x)\big)
\]

![InstructGPT 与 Anthropic 两种等价 loss](slides/27_two_loss_forms.webp)

两种常见写法 **数学等价**（都是 **binary cross-entropy / 分类「谁更好」**）：

1. **InstructGPT / OpenAI 线**：\(-\log\sigma(r_c-r_r)\)
2. **Anthropic 线**：\(\log(1+e^{r_r-r_c})\)

由 \(\sigma(\Delta)=1/(1+e^{-\Delta})\) 即得 \(-\log\sigma(\Delta)=\log(1+e^{-\Delta})\)。

> 课程后续 **Q&A 2** 有条目 *Correction: the Bradley-Terry loss derivation (Lecture 2 / Ch 5)*。若你对照印刷版公式，以 **勘误视频 + 最新课件** 为准；本笔记按本讲屏幕与官方 Markdown 整理。

---

## 11. RM 架构与三行代码 loss

![RM：在 EOS 处取隐状态再接线性头](slides/28_rm_architecture.webp)

![logsigmoid(rc-rr)；常训 1 epoch](slides/29_loss_code.webp)

**训练可视化直觉**：每条 completion 只在 **EOS / 最后 token** 取一个标量；loss **只看 chosen 与 rejected 的分差**。训练必须 **成对**；推理时可对 **任意单条** 打分。

**架构**：基座 LM + **`Linear(hidden → 1)`**，用 attention mask 定位最后位置隐状态再过 head（替换原先的词表 LM head）。

**实现三行**（逻辑）：

```python
rewards_chosen = model(**inputs_chosen)
rewards_rejected = model(**inputs_rejected)
loss = -F.logsigmoid(rewards_chosen - rewards_rejected).mean()
```

**实践**：偏好数据上 RM 常只训 **1 个 epoch** 以防过拟合（口播也说这条约定在演进，RM 训练仍「messy」）。

---

## 12. 变体：margin、K-wise、ORM、PRM

![Reward model variants 分隔](slides/30_variants_break.webp)

![Llama 2 preference margin loss](slides/31_margin_loss.webp)

**Preference margin（Llama 2）**：标注若有 Likert 强度，引入 \(m(y_c,y_r)\)：

\[
\mathcal{L}=-\log\sigma\big(r_c-r_r-m\big)
\]

例如 5 vs 2 → \(m=3\)，逼模型对「强偏好」拉更大分差。**Llama 3 去掉了 margin**——规模上来后收益递减。

![InstructGPT 平衡项与 Plackett-Luce K-wise](slides/32_kwise.webp)

**InstructGPT**：同一 prompt 多条补全进同一 batch，并用 \(\binom{K}{2}\) 一类因子平衡比较次数。

**K-wise / Plackett-Luce**（如 Starling）：对 \(K\) 条完成全排序概率；**\(K=2\) 退回 Bradley-Terry**。多数现代配方仍用最简 pairwise，不一定上这些变体。

![Outcome reward models 每 token 正确率头](slides/33_orm.webp)

![BT 只取最后 token；ORM 对每个 token 打分](slides/34_bt_vs_orm.webp)

![ORM：标签广播到 completion tokens](slides/35_orm_train_infer.webp)

![ORM 不等于在正确/错误对上训 BT](slides/36_orm_confusion.webp)

**Outcome reward model（ORM，Cobbe 等）**——Nathan **反复强调防混淆**：

| | **BT preference RM** | **ORM** |
| --- | --- | --- |
| 训练输入 | **一对** completions | **一条** + 对错标签即可 |
| 输出 | **EOS 一个标量** | **每个 token 的正确概率** |
| Loss | \(-\log\sigma(r_c-r_{ic})\) | 逐 token BCE 等 |

把「用正确/错误当 chosen/rejected 的 BT」叫成 ORM，是 **架构误称**：那仍是 preference RM，只是偏好信号来自正确性。真 ORM：正确性标签 **广播到每个 completion token**；推理时看 **逐 token 正确概率曲线**（数学推导中突然暴跌等）。

![Process reward models：逐步边界三分类](slides/37_prm.webp)

![RM / ORM / PRM / Value 对比总结](slides/38_compare_types.webp)

**Process reward model（PRM）**：给 **推理步骤** 打分（常在双换行等边界），标签如错误 / 中性 / 正确（**3 类 head**），其余 token mask。Loss 只在步骤边界。

**一句话对照**：

- **RM**：整段答案有多好？→ **一个标量**
- **ORM**：这条回复是否正走向正确？→ **逐 token 结果信号**
- **PRM**：推理步骤是否靠谱？→ **逐步分数**
- **Value function**：从这里起还剩多少回报？→ **RL advantage 的基线**（与 ORM **架构像、语义与监督不同**；后续 policy gradient 讲）

---

## 13. 生成式 RM 与 RM 评测

![LLM-as-a-judge 与 RewardBench 等评测](slides/39_generative_rm.webp)

**Generative reward modeling / LLM-as-a-judge**：不训分类头，而用提示词让 LLM 当裁判（Zheng et al. 等）。衍生 **MT-Bench、AlpacaEval、Arena-Hard、WildBench** 等。口播：**合成数据过滤与监督极好用**；但在「比谁更好」的 **RM 基准** 上，生成式 RM 往往 **不如** 训好的 BT/PRM 等分类式 RM——存在 **评测效用错位**。

**RM evaluation**（他参与开创 **RewardBench**，2024）：General chat、多语、RAG、数学、PRM、Agent、多模态等榜单迅速膨胀。早期研究多在建基准、摸行为模式；**训练创新与「榜分数 ↔ 真 RLHF 效用」相关性**仍弱，欢迎接着做。

---

## 14. Part 3：Rejection sampling 与 Best-of-N

![Part 3 Rejection sampling 分隔页](slides/40_part3_break.webp)

![Rejection sampling：过滤后的监督学习](slides/41_rs_simplest.webp)

有了 RM 之后 **最简单** 的偏好微调基线：

1. 生成大量候选补全  
2. 用 RM 打分  
3. 只留最好的  
4. 再 **SFT**  

**没有 policy gradient、没有 online RL**——就是 **filtered supervised learning**。名字来自计算统计里的拒绝采样直觉（Gilks & Wild, 1992 等；页脚引用 **以屏幕为准**）。

![四阶段：选 prompt、生成、打分、再 SFT](slides/42_rs_overview.webp)

四阶段：选 prompts + RM → 每 prompt 生成 \(N\) 条 → RM 打分 → 对 top 补全做 **与 IFT 同类的 SFT loss**。出现在 **WebGPT、Anthropic HH、Llama 2 Chat** 等。本质是 **offline 数据策展**：先生成，再过滤训练。口播：实验室常用，但缺少「下一个这个数据集、跑这个脚本就涨点」的最小公开复现。

![X、Y、R 矩阵记号](slides/43_rs_math.webp)

![每 prompt 取 argmax vs 全局 Top-K](slides/44_selection.webp)

记号：\(M\) 个 prompts，每个 \(N\) 条补全，得奖励矩阵 \(R\)，\(r_{i,j}=\mathcal{R}(y_{i,j}\mid x_i)\)。

两种筛选：

1. **Top per prompt**：每行 `argmax` → **每个 prompt 恰好一条**，保持 prompt 分布。  
2. **Top overall**：把 \(R\) 展平取全局 top-\(K\) → **难/易 prompt 不均**（例：某 prompt 占两条，另一 prompt 为零）。

![采样超参、按长度排序与 Best-of-N](slides/45_impl_bon.webp)

**实现直觉**：

- Temperature 约 **0.7–1.0**（要多样性）  
- 每 prompt **10–30+** 条（太少筛选噪声大）  
- 微调：标准 SFT，但 LR 等超参未必与首轮 IFT 相同  

**实用技巧**：RM batch 推理前 **按长度排序**，减少 padding。开放问题：多阶段如何排 RS、是否混合多模型生成、最优 prompt 选择——**公开完整复现意外地少**。

**Best-of-N（BoN）**：同一套「生成 + RM 选最优」，但 **不微调**，只在 **推理时** 用。最简单的 reward-guided inference-time scaling；常作 PPO 等 online RL 的基线（含 over-optimization scaling 文献）。也可用 verifier / LLM-as-a-judge 代替传统 RM。

---

## 15. 整条最简 pipeline 与下一讲

![IFT → 偏好数据 → RM → Rejection sampling](slides/46_full_pipeline.webp)

本讲串起来的路径：

1. **IFT** 预训练模型 → 学会 chat 格式  
2. **收集偏好对** →（数据章节稍后）  
3. **训 RM** → 学会打分  
4. **Rejection sampling** → 多采样、留最好、再 SFT  

概念上应是 **强且好爬坡的基线**；但文档化不足。后面会讲 **真 RL（PPO 等）** 与 **DPO 族直接对齐**——开放配方里往往更「显眼」。

![下一讲预告：Reinforcement learning](slides/47_next_rl.webp)

![致谢：联系方式与 rlhfbook.com](slides/48_thanks.webp)

下一块：**RL**，可能拆成 **两到三讲**，再进入 reasoning 与 direct alignment。欢迎在评论/邮件提问；他计划穿插 **Q&A 视频**。幻灯片用 **Colloquium** 构建，欢迎反馈。

---

## 16. 工程经验

1. **先把 IFT 做透再谈花式 RL**：格式、mask、模板对齐错了，后面 RM/RS/PPO 都在噪音上优化。  
2. **Chat template 是一等公民**：Jinja 与数据、tokenizer、tool/reasoning 开关必须版本化；改模板要当 breaking change 回归。  
3. **Prompts 决定分布**：宁肯少而准，也不要百万条错域合成；评测驱动 curation，而不是先堆再祈福。  
4. **RM 是对比学习**：训练成对、推理可单条；EOS 标量 BT 与 per-token ORM / 逐步 PRM **不要混名**。  
5. **Loss 形式可互换，语义是 BCE**：实现用 `logsigmoid(rc-rr)` 即可；改 margin / K-wise 前先确认标注里有没有强度或全排序。  
6. **RM 易过拟合**：1 epoch、数据质量、RewardBench 类指标与 **真实 RL 效用** 可能脱节——要靠下游 ablation。  
7. **Rejection sampling = 费推理的 SFT**：温度与 \(N\) 换信号；长度排序省 RM padding；BoN 是「不写回权重」的孪生兄弟。  
8. **合成数据省得了标注员，省不了题目**：Self-Instruct 扩的是邻域；知识劳动等 OOD 仍要人/合作数据。  
9. **超参形状随阶段变**：SFT batch/LR 远小于预训练；RS 的 SFT 轮也可能要单独调。  
10. **开放复现缺口即研究机会**：尤其 **好 RM 数据配方** 与 **可复现 RS**。

---

## 17. 数字核对与口播勘误

| 主题 | 屏幕 / 课件 | 口播或他处 | 处理 |
| --- | --- | --- | --- |
| 幻灯片页数 | 页脚 **Lambert n/71** | PDF `pdfinfo` 约 **74** 页；源 Markdown 分片约 **70** | **以屏幕 71 为准**；录制后网上幻灯片可能修订 |
| 书章编号 | 标题：**Chapters 4, 5 & 9**；课程路径 `lec2-chap4-5-9` | 浏览器地址栏偶见 `lec2-chap4-5-8` / `chap4-5-6` 等旧锚点 | **以标题与课程页 chap4-5-9 为准** |
| InstructGPT 图中指令量 | 图注 **~10k** human instructions | 口播复述 10K 量级 | 一致；作历史量级理解 |
| 偏好数据量 | 图注 **~100k** human preferences | — | 经典示意图，非今日唯一标准 |
| SFT / pref / RL prompt 预算 | **~1M / ~1M / ~10–100k**（Tülu 3 例） | 「百万不是魔法数」 | 作数量级；域拼盘可解释百万 |
| SFT 超参例 | batch **256** vs **1024–2048**；LR **1e-5** vs **3e-4** | — | 示例，非普遍常数 |
| Tülu 3 vs Olmo 3 SFT tokens | 课件约 **300M** vs **~20B** | 口播「数百 M」vs「**10–20B**」 | **以屏幕/论文为准**；口播区间兼容 |
| RM 训练 epoch | 课件 **typically 1 epoch** | 「有点过时 / messy」 | 记作常见起点，需按数据重估 |
| Llama 2 margin | 有 \(m(y_c,y_r)\) | Llama 3 **去掉** | 与课件一致 |
| BT loss 两种形式 | InstructGPT vs Anthropic 等价 | 后续 Q&A 2 有 **推导勘误** 条目 | 实现用等价 BCE；印刷细节跟勘误 |
| Rejection sampling 引用 | 页脚 **Gilks & Wild, 1992** 等 | 口播「计算统计里的拒绝采样」 | 名称溯源；LM 语境=过滤 SFT |
| ASR 专名 | — | Jinja/Tulu/Olmo/Plackett-Luce 等易听错 | **以屏幕与书为准** |
| 录屏清晰度 | 部分公式页口播抱怨「发糊」 | — | 对照官方 PDF/Markdown |

---

## 18. 本场关键链接速查

| 资源 |链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=4gIwiSPmQkU |
| 课程页 | https://rlhfbook.com/course |
| 本讲 PDF | https://rlhfbook.com/teach/course/lec2-chap4-5-9/slides.pdf |
| 本讲 Markdown 源 | https://github.com/natolambert/rlhf-book/blob/main/teach/course/lec2-chap4-5-9.md |
| 书与站点 | https://rlhfbook.com |
| Colloquium | https://github.com/natolambert/colloquium |
| Harmony | https://github.com/openai/harmony |
| 播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |

---

*笔记整理自 Nathan Lambert《The Post-Training Course》Lecture 2；公式与术语已对照官方投影片与口播。仅覆盖本集。*
