# Welcome to the Post-Training Course for The RLHF Book（Nathan Lambert）学习笔记

> **目标**：不看视频、只读本笔记，也能掌握这支欢迎视频讲到的全部内容：RLHF Book 是怎么写成的、书的章节结构、配套课程会怎么发布、做幻灯片的新工具 **Colloquium**，以及配套代码仓库。重点已用 **加粗** 标出。
>
> 关键画面截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Welcome to the Post-Training Course for The RLHF Book** |
| 视频 | https://www.youtube.com/watch?v=jQPiH-KB4B0 |
| 播放列表 | [The Post-Training Course (w/ Nathan Lambert's RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)，本集是第 **1** 个（共 21 个） |
| 时长 | **约 3:35**（本地 `ffprobe` **215.141 s**；任务说明写约 3:36） |
| 上传日期 | 2026-04-14（YouTube `upload_date`） |
| 讲者 | **Nathan Lambert** |
| 书 | *Reinforcement Learning from Human Feedback: A short introduction to RLHF and post-training focused on language models*（https://rlhfbook.com） |
| 相关资源 | [课程页](https://rlhfbook.com/course) · [代码](https://rlhfbook.com/code) · [Colloquium](https://github.com/natolambert/colloquium) |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction |
| 01:48 | Building the Course |
| 02:43 | Outro |

**字幕说明**：使用 YouTube **英文自动字幕 / ASR**（yt-dlp 直接下载成功，未遇到 HTTP 429）。ASR 把 **Manning**（出版社）听成 “Banning”、把 **Nemotron**（NVIDIA 的模型系列）听成 “NeMo Tron”。术语和数字 **以画面为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：只覆盖这一支欢迎视频。它是课程介绍，**不讲具体训练方法的细节**；后续 Lecture 0–13、Q&A 和对话另有笔记。

**画面说明**：截图都是源视频的 **1920×1080 完整帧**（没有左右裁切，没有裁白边）。源视频本身是上下加了**均匀黑边**的录屏：中间一条横向画面带，左半边是讲者共享的浏览器页面，右半边是讲者摄像头。黑边属于原始画面，为了保持完整 16:9，保留不动。浏览器里的页面文字偏小，正文里把能读清的屏幕文字转写出来。

---

## 目录

1. [开场：欢迎来到 RLHF Book 课程](#1-开场欢迎来到-rlhf-book-课程)
2. [书是怎么来的：记录前沿 post-training 的直觉与方法](#2-书是怎么来的记录前沿-post-training-的直觉与方法)
3. [读法与出版：网页、PDF、Manning](#3-读法与出版网页pdfmanning)
4. [书的章节结构](#4-书的章节结构)
5. [搭建课程：幻灯片放在哪里](#5-搭建课程幻灯片放在哪里)
6. [Colloquium：面向 agent 的 Markdown 幻灯片工具](#6-colloquium面向-agent-的-markdown-幻灯片工具)
7. [收尾：代码仓库、未来计划与反馈](#7-收尾代码仓库未来计划与反馈)
8. [工程经验](#8-工程经验)
9. [数字核对与口播勘误](#9-数字核对与口播勘误)
10. [本场关键链接速查](#10-本场关键链接速查)

---

## 1. 开场：欢迎来到 RLHF Book 课程

**时间：00:00–00:14（Introduction）**

- 讲者开场：“Hey everyone, and welcome to what is going to be the **RLHF book course** that I am putting together.”
- 这一集是整套课程的**欢迎视频**，只介绍书、课程和工具，不展开技术推导。
- 视频描述补充了这套系列的定位：按章节逐章配视频，为书的内容补充更多细节（nuance）；中间穿插回答读者/观众问题的视频，以及与在业界应用这些技术的研究者的对话。

![rlhfbook.com 首页，标题 Reinforcement Learning from Human Feedback，下方是按部分分组的导航](slides/01_website.webp)

*约 00:10。左半边是 rlhfbook.com 首页：标题 “Reinforcement Learning from Human Feedback”，副标题 “A short introduction to RLHF and post-training focused on language models.”，作者 Nathan Lambert。右半边是讲者摄像头。*

屏幕上的首页导航分成几组：

| 分组 | 屏幕上的条目 |
| --- | --- |
| Links | Home / GitHub；PDF / ArXiv / EPUB / Kindle；**Pre-order now!** |
| Resources | RL Cheatsheet；Completions Library；Slides |
| Introductions | 1. Introduction；2. Key Related Works；3. Training Overview |
| Core Training Pipeline | 4. Instruction Tuning；5. Reward Models (code)；6. Reinforcement Learning (code)；7. Reasoning；8. Direct Alignment (code)；9. Rejection Sampling |
| Data & Preferences | 10. What are Preferences；11. Preference Data；12. Synthetic Data & CAI |
| Practical Considerations | 13. Tool Use；14. Over-optimization；15. Regularization；16. Evaluation；17. Product & Character |
| Appendices | A. Definitions；B. Style & Information；C. Practical Issues |

- 首页下方是 **Abstract**。开头写道：RLHF 已成为部署最新机器学习系统时重要的技术工具和叙事工具……本书是一本温和的入门（gentle introduction）……追溯 RLHF 在文献中的起源，以及经济学、哲学、最优控制等学科。

---

## 2. 书是怎么来的：记录前沿 post-training 的直觉与方法

**时间：约 00:07–00:49**

- 讲者说，很多人**并不太了解这本书的来龙去脉**（“the story of RLHF book is not super well known”）。
- **写作动机**：过去几年，他越来越接近 **post-training 的前沿**，一直在记笔记，记下**关键直觉（key intuitions）和方法**。
- **为什么要写**：有些方法在前沿模型中被广泛使用，比如 **Llama** 和 NVIDIA 的 **Nemotron**（ASR 写作 “NeMo Tron”），以及少数我们能公开了解到的模型，但**网上完全没有文档**（“had zero documentation on the web”）。
- 他举了两个例子：
  1. **Rejection sampling**（拒绝采样）这种训练方法；
  2. **Anthropic 推广的一组 character training（角色训练）技术**，用来让模型具有特定的人格。当时网上“什么都没有”。
- 所以他一直在把**自己的直觉都写进这本书**。

> 对应关系：rejection sampling 是屏幕目录里的第 **9** 章；character / personality 相关内容对应第 **17** 章 **Product & Character**。

---

## 3. 读法与出版：网页、PDF、Manning

**时间：约 00:49–01:06**

- **推荐在网页上读**：“You can read it on the web, **which I think is best**.”
- PDF 版本有**几百页**（“a couple hundred pages of a PDF”）。
- **所有格式都公开可得**（“all the formats publicly available”）。
- **印刷版**：很快会由 **Manning**（ASR 写作 “Banning”）出版，他希望是**今年夏天**，他对此很兴奋。

![PDF 阅读器打开 rlhfbook.com/book.pdf 的标题页，日期 15 March 2026](slides/02_pdf.webp)

*约 00:55。浏览器 PDF 阅读器打开 `rlhfbook.com/book.pdf`。标题页日期为 **15 March 2026**，工具栏显示第 **1 / 220** 页，与口播“几百页”一致。*

![Manning 商品页，The RLHF Book，封面带 MEAP 标志](slides/03_manning.webp)

*约 01:03。Manning 商品页：书名 “The RLHF Book”，副标题 “Reinforcement learning from human feedback, alignment, and post-training LLMs”，标题旁标注 “you own this product”，封面有 **MEAP** 标志。*

屏幕上 Manning 页面能读到的信息：

| 项目 | 屏幕内容 |
| --- | --- |
| 产品名 | **The RLHF Book** |
| 副标题 | Reinforcement learning from human feedback, alignment, and post-training LLMs |
| 作者 | Nathan Lambert |
| 出版进度 | MEAP（Manning Early Access Program）**始于 November 2025**；**最近更新 February 2026**；**预计 Summer 2026 出版**（estimated） |
| 页数 | **225 pages estimated** |
| 附带 | Includes a **Manning Online** subscription |
| 电子书价格 | **$23.99**（旁边显示原价 $24.00，标注 50% off） |
| 页面横幅 | “THIS WEEK SAVE 35% ON YOUR ENTIRE PURCHASE” |

- 页面介绍说，这本书是关于用人类反馈做强化学习、对齐和 post-training LLM 的权威指南（“The authoritative guide…”），并提到作者把哲学、经济学等视角与 RLHF 的数学和计算机科学结合起来。
- 页面要点（What you'll learn）里能看到：DPO、direct alignment、policy-gradient 方法、RLVR、character / personality training、evaluation 等。

---

## 4. 书的章节结构

**时间：约 01:06–01:46**

讲者口头梳理了书的组织方式（这段口播有点断断续续，按屏幕上的课程地图对齐理解）：

1. **Introductions（导论部分）**：背景材料（background material）和相关工作（related works）。屏幕上对应第 **1–3** 章。
2. **核心训练流水线（Core Training Pipeline）**：第 **4–9** 章，是**全书的关键**（“the key of the book”），**大部分方法、数学**，以及“让模型跑起来的东西”（“the things that make the models go tick”）都在这里。
3. **数据**：第 **10–12** 章，关于数据的一些思考。
4. **其余内容**：经常出现、也很关键，但需要**独立成章**、不适合归入某个具体训练方法的主题。他的说法是，这是**横向的想法（horizontal ideas）**，而不是某个具体工具；也就是**用核心训练流水线里学到的工具去构建的方向**。屏幕上对应 **Practical Considerations**（第 13–17 章），以及附录。

![课程幻灯片 Lecture 1: Overview，六个方框展示全书章节分组](slides/04_lecture1_overview.webp)

*约 01:52。浏览器地址为 `rlhfbook.com/teach/course/lec1-chap1-3/#64`，这是课程幻灯片 “Lecture 1: Overview”，页脚 **Lambert 64/70**。*

屏幕上的 “Lecture 1: Overview” 课程地图：

| 方框 | 章节 |
| --- | --- |
| **Lecture 1**（深蓝底，高亮） | 1. Introduction；2. Key Related Works；3. Training Overview |
| **Core Training Pipeline** | 4. Instruction Tuning；5. Reward Models；6. Reinforcement Learning；7. Reasoning；8. Direct Alignment；9. Rejection Sampling |
| **Data & Preferences** | 10. What are Preferences；11. Preference Data；12. Synthetic Data & CAI |
| **Practical Considerations** | 13. Tool Use；14. Over-optimization；15. Regularization；16. Evaluation；17. Product & Character |
| **Appendices** | A. Definitions；B. Style & Information；C. Practical Issues |
| **Course Home** | rlhfbook.com；Shared references and future lecture decks live here（共享参考资料和后续讲义都放在这里） |

- 讲者说他**今天会录 Lecture 1**（“I will be recording lecture one today”）。幻灯片上高亮的 Lecture 1 方框正是第 1–3 章。

---

## 5. 搭建课程：幻灯片放在哪里

**时间：01:48–02:14（Building the Course）**

- “So, I'm building these lectures out.”：他正在把这些讲义逐步做出来。
- 他会**用幻灯片来讲**（“I'll go through slides to do this”）。
- **课件地址**：`rlhfbook.com/slides` 或 `rlhfbook.com/course`，**两个之一**（“a URL at either … or …”），录制时他还没完全定下来。
- 他会在那里放上：
  - **可以点击翻页的幻灯片**（slides that you can click through）；
  - **PDF**；
  - **录像**；
  - 以及他以教学方式做过的**其他 RLHF 讲座**。

![rlhfbook.com/slides 页面，Course 部分列出 Lecture 1: Overview](slides/05_slides_index.webp)

*约 02:00。地址栏为 `rlhfbook.com/slides`。页面标题 “Slides”，说明文字：“Talks and lectures based on the RLHF Book. Click into a deck to navigate through the slides, or open in full screen.”*

屏幕上 Slides 页面的结构：

- **Contents**
  - **Course**：lecture slides in order（按顺序排列的课程幻灯片）
  - **Talks**：invited talks and presentations（受邀讲座和报告）
- **Course** 部分当时只有一项：**Lecture 1: Overview**，副标题 “Chapters 1-3 · Foundations of RLHF and post-training”，右侧有 **PDF** 和 **Slides** 两个按钮。

![Slides 页面下滚到 2026 年的讲座，SALA 2026 缩略图](slides/06_slides_talks.webp)

*约 02:11。同一页面往下滚，出现 **2026** 分组。*

- 2026 分组里的讲座：**“An Introduction to Reinforcement Learning from Human Feedback and Post-training”**，Nathan Lambert，**SALA 2026**，Quito, Ecuador，**11 March 2026**。
- 标签与按钮：**Invited Talk**、**PDF**、**Full Screen**。
- 页面底部有 **Citation**：“If you found this useful for your research, please cite it!”，BibTeX 键为 `@book{rlhf2026lambert, author = {Nathan Lambert}, …}`。

---

## 6. Colloquium：面向 agent 的 Markdown 幻灯片工具

**时间：约 02:14–02:43**

- “The fun thing for me for this is that I'm building **a new tool** that is a bit um **quote-unquote agent first** for building slides and course material.”
- 这个工具就是 **Colloquium**（视频描述写明：“Slides are built with Colloquium”）。
- **特点**：
  - **全部用 Markdown 写**，**显示为 HTML**；
  - 好处是**免费获得数学公式块（math blocks）和代码块（code blocks）**；
  - 他加入了 **BibTeX** 支持，用来放常用引用，还支持图表（charts）等。
- 他很期待有一个**非常轻量**、大家都能用来做幻灯片的工具。“And all of this has been going in here.”（课程的这些材料都是用它做的。）

![Colloquium GitHub 仓库 README](slides/07_colloquium_readme.webp)

*约 02:25。GitHub 仓库 `natolambert/colloquium`。*

屏幕上 README 的要点：

- 一句话介绍：**“Markdown-based slide creation tool for research talks. Git-friendly, AI-drivable, single-file HTML output.”**
- **Install**：Colloquium 用 **uv**（Python 包管理器）安装：
  - `uv tool install colloquium`
  - 或 `uv pip install colloquium`
- 右侧 About：**“A markdown native slides tool for academics building with agents.”**，网站 `natolambert.github.io/colloquium/`。
- **Releases**：**v0.2.0**。
- **Contributors**：natolambert（Nathan Lambert）和 **Claude**。

![Colloquium README 的 CLI 与 Frontmatter Reference 部分](slides/08_colloquium_cli.webp)

*约 02:39。README 往下滚到 CLI、Frontmatter Reference。*

屏幕上能看到的细节：

- **CLI**：`colloquium export` 下面注明 **“PDF export requires a Chromium-based browser”**（导出 PDF 需要基于 Chromium 的浏览器）。
- **Frontmatter Reference**：YAML frontmatter 写在 Markdown 文件顶部，配置放在 `colloquium:` 下。示例：
  - `title: "Talk Title"`，`author: "Author Name"`，`date: "2026-02-22"`
  - `theme: default`
  - `aspect_ratio: "16:9"`
  - `fonts:` `heading: "Playfair Display"`、`body: "Source Sans 3"`
  - `footer:` `left: "https://example.com/logo.png"`、`center: "My Talk Title"`、`right: "auto"`
  - `custom_css: ".slide h2 { color: red; }"`
- 键说明表列出：`title`、`author`、`date`、`theme`（默认 “default”）、`aspect_ratio`（16:9）、`fonts.heading` / `fonts.body`（Inter）、`footer.left` / `footer.center` / `footer.right`（auto）、`custom_css`。
- **页脚支持 `{n}`（幻灯片编号）和 `{N}`（总幻灯片数）**，这两个占位符**只在自定义计数器里生效**，例如 `footer: "Lambert {n}/{N}"` 会显示为 “Lambert 5/23”。前面 Lecture 1 幻灯片页脚 “Lambert 64/70” 就是这种样式。

---

## 7. 收尾：代码仓库、未来计划与反馈

**时间：02:43–03:35（Outro）**

- **未来计划**：“In the future, we might do **mini core cohorts** of online classes for people to ask questions.”（将来可能会办小型线上班级，让大家提问。）字幕写作 “mini core cohorts”，用词**不确定**，可能是 “mini cohorts” 之类。
- **现在**：“But for now, please just go hang out at the RLHF book. **Help me with the code.**”
- **代码仓库正在建设**，覆盖三类：
  1. **policy gradients**（策略梯度）；
  2. **reward modeling**（奖励建模）；
  3. **DPO-like algorithms**（类 DPO 算法）。

![GitHub 仓库 rlhf-book/code/policy_gradients 的 README，列出算法表](slides/09_code_policy_gradients.webp)

*约 02:56。`github.com/natolambert/rlhf-book/tree/main/code/policy_gradients`，README 标题 “Policy Gradient Methods”。*

屏幕上的说明：这是 RLHF Book 的策略梯度算法教学实现，数学推导见 **Chapter 6: Policy Gradient Methods**；安装、配置和显存需求见上一级 `code/` 目录的说明。

| Algorithm | Config | Key Idea（屏幕原文） |
| --- | --- | --- |
| REINFORCE | `reinforce.yaml` | Williams (1992) — vanilla policy gradient |
| RLOO | `rloo.yaml` | REINFORCE Leave-One-Out (Ahmadian et al., 2024) |
| PPO | `ppo.yaml` | Proximal Policy Optimization (Schulman et al., 2017) |
| GRPO | `grpo.yaml` | Group Relative Policy Optimization (Shao et al., 2024) |
| Dr. GRPO | `drgrpo.yaml` | Dr. GRPO — removes length and difficulty bias (Liu et al., 2025) |
| GSPO | `gspo.yaml` | Group-Sequence Policy Optimization (Zheng et al., 2025) |
| CISPO | `cispo.yaml` | Clipped Importance Sampling PO (MiniMax, 2025) |

左侧文件列表能看到 `configs/`、`README.md`、`__init__.py`、`buffer.py`、`config.py`、`loss.py`、`train.py`、`utils.py`。

![GitHub 仓库 rlhf-book 的 code 目录 README，标题 RLHF Book - Code Examples](slides/10_code_overview.webp)

*约 02:59。`code/` 目录 README，“RLHF Book - Code Examples”。*

屏幕上的要点：

- “Educational code examples accompanying RLHF Book by Nathan Lambert.”
- “I primarily run experiments on a **DGX Spark**.”（讲者主要在 DGX Spark 上跑实验。）
- **Attribution（致谢社区贡献者）**：
  - **Policy Gradients**：原始仓库 `zafstojano/policy-gradients`，作者 **Zafir Stojanovski**（以屏幕为准），许可证 **Apache 2.0**。实现了 REINFORCE、RLOO、PPO、GRPO、Dr. GRPO、GSPO、CISPO，数学公式与书中第 6 章 Policy Gradient Methods 一致。
  - **Reward Models (ORM/PRM)**：原始仓库作者 `myhott163com`，许可证 **MIT**。是 Outcome Reward Models（ORM）和 Process Reward Models（PRM）的最小实现，演示第 5 章 (Reward Models) 的概念。
- **Installation**：需要 **Python 3.12+**；`cd code/` 后 `uv sync`。
- **Platform-specific notes**：
  - **Standard x86_64 systems (recommended)**：默认安装 **Flash Attention**，训练明显加速。
  - **DGX Spark / aarch64**：Flash Attention 在 ARM64/Blackwell 上不可用，代码会**自动回退到 PyTorch SDPA**，而这些系统上 SDPA 因为原生 cuDNN 优化反而更快。
- 上方提交记录能看到 “Add Code Library (#298)”、“Improve direct-alignment logging and stabilize GRPO/SimPO (#243)”、“Add direct alignment reference runs (#237)”、“Add direct alignment algorithms (DPO, IPO, SimPO, ORPO, KTO) (#228)”，对应口播的第三类 **DPO-like algorithms**。

![代码 README 的 Weights & Biases 日志配置和 Memory requirements 表](slides/11_code_memory.webp)

*约 03:02。同一 README 继续下滚：Weights & Biases 日志、其他环境变量、显存需求表。*

屏幕上的要点：

- **Weights & Biases Logging**：训练运行记录到 Weights & Biases。
  - 必需：`export WANDB_API_KEY="your-key"`
  - 可选：`export WANDB_PROJECT="rlhf-book"`；`export WANDB_RUN_NAME="grpo_experiment_1"`
  - 官方运行记录在 `wandb.ai/natolambert/rlhf-book`，**全部公开，无需登录**即可查看训练曲线、配置和指标。
  - 关闭 W&B 日志：在配置里设 `wandb_project: null`，或 `export WANDB_MODE="disabled"`。
- **Other environment variables**：受限（gated）模型需要 `export HF_TOKEN="your-token"`。
- **Memory requirements**：

| Training | Model | GPU Memory |
| --- | --- | --- |
| Policy gradients | Qwen3-1.7B | ~16GB (single GPU) |
| Reward models | Qwen3-0.6B | ~8–16GB |
| Reward models | Qwen3-1.7B | ~16–20GB |

**口播的收尾（约 03:01–03:35）**：

- “So, there's a lot going on. I'm excited to get this out into the world.”
- **“It has been a long time coming.”** 他过去**两个寒假**大部分时间都在打磨内容（“grinding out on content”），**现在快完成了**。
- 他认为**这门课程会是锦上添花**（“the kind of cherry on top”）。
- 课程会**迭代式推出**（“rolling it out iteratively”）：一边做幻灯片，一边录讲义。
- **“please send me feedback early on when I post them.”** 发布后请尽早给他反馈。
- **“And thank you a lot for your support while getting this book done. Peace.”**

---

## 8. 工程经验

这集是课程介绍，没有技术推导。下面把视频里展示的**资源组织方式和工具选择**整理成可复用的经验：

1. **先把“网上没有文档”的方法写下来**。讲者写书的出发点是：rejection sampling、character training 这类方法在前沿模型里被广泛使用，却缺少公开文档。遇到团队内部口口相传的训练技巧，整理成文档本身就是有价值的工作。
2. **按“训练流水线 → 数据 → 横向议题”组织知识**。核心方法（第 4–9 章）放在一起讲；数据（第 10–12 章）单独成块；工具使用、过度优化、正则化、评估、产品与角色这些**不属于某一个训练方法**的主题，作为**横向议题**独立成章。读这类书或整理课程时，可以沿用这个分层。
3. **网页优先的多格式发布**。同一本书提供网页、PDF、EPUB、Kindle、ArXiv，讲者认为网页阅读体验最好；印刷版由 Manning 出版。
4. **课程资源集中到一个入口**。可点击翻页的幻灯片、PDF、录像和其他教学讲座都放在 `rlhfbook.com/slides` / `rlhfbook.com/course`，读者不用到处找。
5. **用 Markdown 做幻灯片，对 agent 友好**。Colloquium 用 Markdown 写、输出单文件 HTML，天然支持数学块、代码块和 BibTeX 引用，**Git 友好、可被 AI 驱动**。这适合需要频繁改公式、改引用、让 AI 助手协助编辑的教学材料。
6. **代码与章节一一对应**。代码仓库按主题分目录：policy gradients（第 6 章）、reward models ORM/PRM（第 5 章）、direct alignment（第 8 章），并明确标注借鉴的社区原仓库和许可证。
7. **记录可复现的运行条件**。README 写清 Python 版本（3.12+）、`uv sync` 安装、平台差异（x86_64 默认 Flash Attention，DGX Spark/aarch64 回退 SDPA）、公开的 W&B 日志链接和显存需求表（约 8–20GB），方便读者评估自己的硬件能否复现。
8. **迭代发布 + 尽早收集反馈**。讲者计划边做幻灯片边录讲义，逐步推出，并请观众尽早反馈。

---

## 9. 数字核对与口播勘误

| 时间 | 口播 / 字幕 | 画面 / 核对 | 处理 |
| --- | --- | --- | --- |
| 00:30 | “Nvidia's NeMo Tron” | NVIDIA 模型系列名 **Nemotron** | 按 Nemotron 理解 |
| 01:03 | “via Banning” | Manning 商品页 + 视频描述 “Order a copy of the book … on Manning.com” | **Manning** |
| 00:54 | “a couple hundred pages of a PDF” | PDF 阅读器显示 **1 / 220**；Manning 页面 **225 pages estimated** | 一致 |
| 01:02 | “printed soon, hopefully this summer” | Manning 页面 “Publication in Summer 2026 (estimated)”；视频上传于 2026-04-14 | 一致。“this summer” 即 2026 年夏 |
| 01:06–01:16 | “structured around the introductions … And then really chapters which are chapters 1 through 3, chapters 4 through 9 is kind of the key of the book” | Lecture 1: Overview 幻灯片：Lecture 1 = 第 1–3 章；Core Training Pipeline = 第 4–9 章 | 口播断续；按屏幕分组理解：导论（第 1–3 章）之后，第 4–9 章是核心 |
| 01:24–01:46 | “some thoughts on data, chapters 10 to 12” + 横向想法 | 屏幕：Data & Preferences 第 10–12 章；Practical Considerations 第 13–17 章 | 一致。口播没点名第 13–17 章标题 |
| 01:55–02:02 | 课件地址 “either rlhfbook.com/slides or rlhfbook.com/course” | 画面地址栏为 `rlhfbook.com/slides` | 录制时两个地址都可能。**以屏幕为准** |
| 01:52 | 页脚 | 幻灯片页脚 **Lambert 64/70** | 以屏幕为准 |
| PDF | 标题页日期 | **15 March 2026** | 以屏幕为准 |
| 02:43 | “mini core cohorts of online classes” | 无屏幕文字 | 用词不确定，可能是 “mini cohorts” |
| Colloquium | — | Releases **v0.2.0**；Contributors natolambert、Claude | 以屏幕为准 |
| 时长 | 任务说明约 3:36 | `ffprobe` **215.141 s ≈ 3:35**；YouTube 元数据 215 s | 约 3:35 |

**关于后续网页变化**：本笔记记录的是**视频录制时（2026 年 4 月）画面上的内容**。之后网站可能更新，例如 `rlhfbook.com/slides` 后来可能跳转到 `/course`，课程列表也会增加后续讲次。这些变化不影响本集内容的理解。

---

## 10. 本场关键链接速查

| 资源 | 链接 | 来源 |
| --- | --- | --- |
| 本视频 | https://www.youtube.com/watch?v=jQPiH-KB4B0 | — |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y | 视频描述 |
| RLHF Book 网站 | https://rlhfbook.com/ | 画面、描述 |
| 课程页 | https://rlhfbook.com/course | 口播、描述 |
| 幻灯片页 | https://rlhfbook.com/slides | 口播、画面地址栏 |
| Lecture 1: Overview 幻灯片 | https://rlhfbook.com/teach/course/lec1-chap1-3/ | 画面地址栏 |
| 代码 | https://rlhfbook.com/code · https://github.com/natolambert/rlhf-book/tree/main/code | 描述、画面 |
| Colloquium | https://github.com/natolambert/colloquium | 画面、描述 |
| Manning 购书 | https://hubs.la/Q03Tc3dc0 | 描述 |
| Amazon 购书 | https://amzn.to/4cwCDJQ | 描述 |
| 书的 Discord | https://discord.gg/yz5AwK4gBR | 描述 |
| 讲者主页 / Interconnects | http://natolambert.com/ · https://www.interconnects.ai/ | 描述 |
