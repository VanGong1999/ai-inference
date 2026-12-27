# From Academic Research to a Frontier LLM｜Conversation with Scott Geng 学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场对话全部要点（DPO / preference tuning 基础与算法动物园、UltraFeedback 数据管线、**Delta Learning Hypothesis**、如何把学术结果塞进 **Olmo 3** 配方、落地时的数据 / 组织 / 扩缩坑，以及学术后训练研究的未来）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **From Academic Research to a Frontier LLM: A Case Study in DPO \| Post-Training Course, Conversation 2** |
| 视频 | https://www.youtube.com/watch?v=rhA7pLVt4E0 |
| 播放列表 | [The Post-Training Course (w/ The RLHF Book)](https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y)（本集为列表 **index 16**；课程 Conversation 2） |
| 时长 | **约 1:06:30**（本地 `ffprobe` **3990.20 s**） |
| 上传日期 | **2026-07-29**（YouTube `upload_date` **20260729**；课件页脚 *Scott Geng × Nathan Lambert, July 2026*） |
| 对谈 | **Nathan Lambert**（主持 / RLHF Book · Interconnects · 前 Ai2）× **Scott Geng**（嘉宾；UW 高年级 PhD；姓氏口播读作 **「Gang」**；Ai2 / UW 合作中主导多轮 **Olmo 3 DPO**） |
| 官方投影片 | https://rlhfbook.com/teach/assets/from-research-to-practice.pdf （Keynote 导出 **22** 页，**1920×1080**） |
| 相关 | 课程 https://rlhfbook.com/course · 书 https://rlhfbook.com/ · DPO 章 https://rlhfbook.com/c/08-direct-alignment · Lecture 6 视频见描述链接 |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction |
| 04:32 | Preference Tuning Basics |
| 08:21 | The DPO-Algorithm Zoo |
| 17:06 | Scaling Preference Data |
| 21:55 | Delta Learning Hypothesis |
| 32:30 | Applying it to Olmo 3 |
| 36:08 | Challenge 1: Data Details |
| 47:17 | Challenge 2: Organization Management |
| 51:45 | Challenge 3: Scaling Issues |
| 59:15 | The Future of Academic Research |

**字幕说明**：YouTube 自动字幕经 **yt-dlp 遇 HTTP 429**、TubeAlfred **额度不足（0 credits）** 未能直下。本笔记口播依据本地 **faster-whisper（small.en）** 对视频音轨转写。口播常见听写误差（**Olmo**→Omo/almost、**Tülu**→two little / Tulu、**AIME**→Amy、**Qwen**→Quen/one、**Nemotron**→Neematron、**Ai2**→AITU、**NCCL**→nickel、**DeepSpeed**→deep seed/deep speak、**WildChat**→wild wild chat、**mechinterp**→mecha trip/tarp、**COLM**→column 等）。术语、配方阶段、数字与专名 **以课堂画面与[官方投影片 PDF](https://rlhfbook.com/teach/assets/from-research-to-practice.pdf)为准**；口播与画面不一致处见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**范围**：仅本集 Conversation 2（学术 DPO → Olmo 3 落地案例）。不含 Lecture 6 的完整公式推导正文（本场会点到目标函数，细节指向书 / Lecture 6）。

**画面说明**：截图优先取源视频 **1920×1080 完整帧**（未左右裁切、未裁白边）：左侧多为投影片，右侧为双人摄像头小窗（上 Nathan、下 Scott）。标题页与 *Part 2: The Wild* 章节分隔页取自官方 PDF 同尺寸 **16:9** 页，内容与课件一致。

---

## 目录

1. [开场：为何还要认真谈 DPO](#1-开场为何还要认真谈-dpo)
2. [Preference Tuning 基础](#2-preference-tuning-基础)
3. [DPO 算法动物园](#3-dpo-算法动物园)
4. [偏好数据规模化：UltraFeedback / Tülu](#4-偏好数据规模化ultrafeedback--tülu)
5. [Delta Learning Hypothesis](#5-delta-learning-hypothesis)
6. [从论文到 Olmo 3：怎么「进配方」](#6-从论文到-olmo-3怎么进配方)
7. [Challenge 1：未研究透的数据细节](#7-challenge-1未研究透的数据细节)
8. [Challenge 2：组织与阶段交接](#8-challenge-2组织与阶段交接)
9. [Challenge 3：扩到 32B 的基础设施地狱](#9-challenge-3扩到-32b-的基础设施地狱)
10. [未来：学术后训练还能贡献什么](#10-未来学术后训练还能贡献什么)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)
13. [本场关键链接速查](#13-本场关键链接速查)

---

## 1. 开场：为何还要认真谈 DPO

![开场：Nathan 与 Scott 双人连线](slides/01_intro_speakers.webp)

Nathan 把本场定位为课程的 **第二场研究者对话**：不是再推一遍 DPO 公式，而是讲 **「有扎实学术结果之后，怎样真正塞进接近前沿的开放模型」**。嘉宾 **Scott Geng**（姓氏口播 **Gang**）是 Nathan 在 **Ai2** 合作数年的 UW 学生，后训练尤其是 **Olmo 3 的 DPO** 上扛了很重的活。

动机两条线并排：

1. **小算力预算** 下如何从 DPO / preference tuning **榨出价值**——Ai2 侧反复觉得 DPO 的回报 **不成比例地高**，却仍惊讶 **更少实验室在用**。口播点到：仍在用的多是偏小模型 / 特化路线（如 **Liquid** 一类）、**Hugging Face**、以及一度用过、后来迁走的 **Nemotron** 等。  
2. **PhD 研究 → 真模型发布** 的交接：Ai2 × UW 协作里「魔法感」的一面，需要从 Scott 视角把 **泥泞细节** 摊开。

Scott 补一段「承诺感」来源：最初只是把已有学术工作 **砸 GPU** 好玩；某周（口播约 **八月**）spreadsheet 显示 **AIME** 上的增益，竟然 **超过整个夏天 RLVR 努力的总和**——之后才真正决定把 DPO **钉成 Olmo 后训练管线中的一阶段**。即便已知「有效」，后面仍有一长串 **事先没想到的毛刺**（身份错乱、幻觉观感、Goodfire 后来挖出的数据样本等）。

![标题页：Research in the Wild](slides/02_title_research_in_wild.webp)

屏幕标题：**Research in the Wild — What it takes to push academic work to the (open) frontier**（Scott Geng × Nathan Lambert, July 2026）。本场结构：先 **Part 1 学术**，再 **Part 2 野外落地**。

---

## 2. Preference Tuning 基础

![Preference Tuning Basics：RLHF 目标与 DPO 损失](slides/03_preference_basics.webp)

Scott 光速复习（细节指向 Nathan 的书 / Lecture 6）：

- 数据集形态：**prompt \(x\)** + **chosen \(y_c\)** + **rejected \(y_r\)**（人标或机标：chosen 优于 rejected）。  
- **InstructGPT / RLHF 目标**（屏幕公式，**以屏幕为准**）：在奖励期望与相对参考策略的 **KL 惩罚** 之间做权衡；当时常用 **PPO** 一类在线 RL。这一步把「下一词预测器」推向真正可聊的指令跟随。  
- **DPO（Rafailov et al. 2023）**：把同一类目标改写成 **闭式离线损失**（屏幕给出 \(\mathcal{L}_{\text{DPO}}\)）。核心仍是：**告诉模型 chosen 比 rejected 更好**。

为何学界瞬间爱上 DPO：

- 在线 RLHF **极脆**、工程重：PPO 常要 **多份 checkpoint 同驻显存**；大厂有基建与专队，**四卡学术实验** 很容易被基建拖垮。  
- Nathan 口播：**几乎没有学术论文把 RLHF + reward model 真正做得好**——缺 GPU、也缺「能写稳代码的人」。  
- DPO 把在线目标收成 **offline closed-form**，门槛骤降；两边目标在偏好模型假设下 **指向同一件事**。

时间线口播：DPO 论文约 **2023-05**；真正有一波模型出来大约 **四到五个月后**（**2023 秋**）。Nathan：当时觉得拖了很久，写进史书已像「同一时代」。

---

## 3. DPO 算法动物园

![Algorithm Zoo：变体名单与 margin / log-prob 曲线](slides/04_algorithm_zoo.webp)

屏幕（**以屏幕为准**）：

- 变体名单：**SimPO, ORPO, IPO, ODPO, REBEL, APO…**  
- 常见补丁：**KL resets、length normalization、NLL regularization…**  
- 右图示意：训练中 **DPO margin 上升**；**chosen / rejected 的 log-prob 都可能下降**，但 rejected 掉得更快，从而拉开相对差距。

口播要点：

- **数据往往比具体 acronym 更重要**；算法变体常用来 **补偿数据缺口**。  
- **SimPO** 一类可去掉 reference model，进一步减基建。  
- 学界常过度强调的「问题」：**chosen 概率也在下降**。经验上：对你关心的 eval **常常无所谓**（评测仍涨，说明好行为在别处变高）；但有论文给出 **有害副作用** 的特例——口播指向 Princeton / 相关组的 **likelihood displacement / unintentional unalignment** 一类工作（描述链接：[Likelihood displacement in DPO](https://arxiv.org/abs/2410.08847v3)；屏幕图为 Scott 在 Figma 重画的示意）。  
- 变体论文的精神：改 **Bradley-Terry 假设、长度、NLL** 等，让损失更贴合你的设定——**都有用**，但他们经验里 **原版 DPO 调好了仍然很强**。

Nathan 对比时代：那段 preference 文献相对健康；如今 **agentic / reasoning** 侧对「算法角色」理解更差——**如何做好 reasoning SFT、如何评昂贵 agent 行为、新 RL 算法稀缺**。成本上：在合理规模 **MoE** 上跑一步 RL，口播量级约 **千美元 / step**（含 Tinker 一类托管），控制实验极难，激励变成 **Yolo run**。

开放消融的价值：Stanford 某课（口播 Percy / Tatsu 相关）直接啃 **Olmo 技术报告附录**——「只有这里跑了这些 ablation」。实验室拿到有效台阶常 **直接往上叠砖**，不回头做全套消融。Olmo 报告发布夜的「半夜赶工 → 早上被夸 polish」也是这种公共品。

---

## 4. 偏好数据规模化：UltraFeedback / Tülu

![Tülu 3 / UltraFeedback 三阶段数据管线](slides/05_ultrafeedback.webp)

算法热之外，**同等甚至更重要的是数据侧**。当时学术侧可规模化拿偏好数据的代表管线：**UltraFeedback** + **Tülu 2/3** 一类。

Nathan：**UltraFeedback 的重要性几乎可以和 DPO 同级**——没有人人能玩的数据集，算法生态飞不起来。他自己做 Tülu 时的贡献叙事之一：社区用 UltraFeedback **约一年、约 1 万样本**；他们把同方法 **磨到约 10× 规模**，偏好样本数上去，性能曲线 **继续涨**。

管线心智模型（屏幕 / 口播）：

1. **Prompt selection**（大量 prompt；常与 SFT 用过的 prompt 有关）  
2. **Response generation**：用 **强模型池**（屏幕示意约 **22** 个模型）采样  
3. **Preference annotation**：用 **LLM judge + 分项 rubric** 打分，再二值化成 chosen / rejected  

口播校准：当年的 rubric 以今日标准 **并不精致**（「几句话」），但相对「随便问哪个更好」已经进步；常见分项如 **helpfulness** 等（**以屏幕为准**）。

普及路径互补：

- **Zephyr**（HF）：DPO 夏天打磨后发布，更像 **Alpaca/Vicuna 式破圈**——人喜欢这个模型。  
- **Tülu 2**：更像 **基准数字可严肃扩的学术配方成功**。  
- 两者前后脚、**同一数据传统**，共同把开放后训练玩法钉住。Hamish（UW）等比较多套 DPO 数据的工作也支持：**这类管线持续略胜一筹**。

Scott 个人转折：第一年偏 **CV**；**Tülu 3 前后** 开始做语言模型——「坐在一堆做这个的人中间，自然想上手」。

---

## 5. Delta Learning Hypothesis

### 5.1 被「坏 chosen」打脸的一个月

Scott 调更新、更强学生模型时，拿已经偏旧的 UltraFeedback 做实验：

- **Baseline**：对 UltraFeedback 的 **chosen** 做 **SFT**——直觉是「强模型 + 强 judge 挑出来的答案，应该不错」。  
- 结果：SFT **直接毁掉模型**。  
- 同一批 chosen，改跑 **preference tuning**，表现反而 **明显变好**。

他花了大约 **一个月** 重写 SFT 管线，怀疑是 bug；最后转向：**也许不是 bug，而是偏好学习的特征**——**chosen 本身不够好**，所以模仿它会伤模型；但 **相对对比** 仍有信号。翻数据细节后发现：chosen 来自相对 **过时 / 很弱** 的生成池，而学生已是 **Qwen 2.5** 一类更新模型。

### 5.2 假设一句话

![Delta Learning：弱数据上 SFT 伤、DPO 涨](slides/06_delta_hypothesis.webp)

屏幕核心数字（**以屏幕为准**；学生为 **Tülu3 8B**，基线 **76.0% GSM**）：

| 设定 | 结果 |
| --- | --- |
| 弱数据：Llama3 **3B** 合成（该教师约 **75.7% GSM**）上 **SFT** | **70.3%**（**−5.7**） |
| 更弱数据：Llama3 **1B**（约 **44.4% GSM**）上 **SFT** | **46.4%**（**−29.6**） |
| 用弱 vs 更弱的 **质量差（Quality Delta）** 做 **DPO** | **81.5%**（**+5.5**） |

**Hypothesis: relative gap matters more than top absolute quality.**  
扩展到更一般的 **成对正负梯度**（含部分现代带正负梯度的 RL）：关键不只是正样本有多强，而是 **正负之间的相对差距**。

Nathan 调侃：像在 DPO 设定里吃了 **GRPO 药丸**——但 DPO 对 **比什么、怎么配对** 有更强离线控制；GRPO 必须在线组 batch。口播还提到 CMU / UW 等关于 **负梯度重要性**、instruction following 控制实验的旁证。品牌问题：若把 DPO 实践理解成「可控对比学习」而非「扔一堆脏数据让模型稍微更 chatty」，观感会健康很多。损失层面：在忽略 online/offline、并假设二元奖励时，与某些 RL 目标 **重加权后非常接近**（Scott：**don't quote me** 精确常数）；batch 上 DPO 常是更干净的 **约 50/50 token 对**。

### 5.3 弱教师魔法：扔掉 22 模型池

![SOTA UltraFeedback 式强模型池管线](slides/07_delta_sota_pipeline.webp)

![仅用弱模型池 + 尺寸启发式的简单配方](slides/08_delta_weak_recipe.webp)

若相对差距才是主角，可以做「魔术」：

- **SOTA 开放配方（Tülu 3 叙事）**：强模型池（屏幕例：**Llama 3.1 70B Instruct、Qwen 2.5 72B Instruct、GPT-4o** 等约 **22** 个）→ **GPT-4o** 当 judge → chosen=最佳 / rejected=较差 → 对 **Tülu 3 8B SFT** 做 DPO。Nathan：编码 agent 普及前，把这套推理与采样设置跑稳是 **巨大工程**；点名 **LJ Miranda** 等曾维护 **几十个脚本** 的地狱。  
- **Our Simple Recipe**：只要 **Qwen 2.5 3B Instruct** vs **Qwen 2.5 1.5B Instruct**；用 **模型尺寸启发式** 当「质量」，**不跑 LM judge**；chosen=较小者中的大、rejected=更小。口播：相对 GPT 分数，该启发式大约 **70–80%** 时间成立。最终偏好数据：**chosen 绝对质量一般，但平均显著好于 rejected**。

结果：这套 **弱数据配方** 可以 **不输甚至更好于 UltraFeedback 强监督管线**——也是论文里最兴奋的一点。之后多家实验室 **收敛到类似配对叙事**（本场后半会接到 SmolLM3 / Olmo）。

论文入口：[The Delta Learning Hypothesis (arXiv:2507.06187)](https://arxiv.org/abs/2507.06187)；口播称 **COLM** 发表（转写「column」，**以论文/会议名为准**）。

---

## 6. 从论文到 Olmo 3：怎么「进配方」

![Part 2: The Wild](slides/09_part2_the_wild.webp)

![Olmo 3 模型流：Think / Instruct / RL-Zero](slides/10_olmo3_pipeline.webp)

屏幕 **Olmo 3 (Dec 2025)** 模型流（**以屏幕为准**）：

- Base：**Pretraining → Midtraining → Long context（Olmo 3 Base）**  
- **Olmo 3 Think**：**Think SFT → Think DPO → Think RLVR**  
- **Olmo 3 Instruct**：**Instruct SFT → Instruct DPO → Instruct RLVR**（与 Think SFT 有交汇）  
- **Olmo 3 RL-Zero**：从 Base 直接 **RLVR**

### 6.1 起源故事（不是一开始就规划 Think DPO）

Nathan 追问时间线：一度以为 Think 线 **不会做 DPO**——SFT 周末赶出来，RL 侧有 Hamish / Finbarr / Michael 等人猛攻，中间「丢了很多东西」。

Scott 回忆：

1. 两人最初因 **spurious rewards** 论文合作，并非一上来就进 Olmo。  
2. Nathan 招手：Olmo 3 正在发生，学生可进来玩。  
3. 先在 **Instruct** 上用 delta learning 思路 **抢几卡试**——几周后 **很好用**，但仍 **没想做 Think DPO**。  
4. 某次早会 standup，Nathan：「干嘛不直接扔到 Think 上？说不定 AIME 会疯。」  
5. **同一套配方**，把生成器换成 **可开 reasoning 的 Qwen3**（口播：`enable reasoning = true` 级别的切换）——**AIME 暴涨**，甚至口播称一度 **超过用来生成数据的 Qwen**。  

Nathan 自嘲贡献时常是 **「别挡路」**。

![Where we start：初始偏好数据设想](slides/11_olmo3_where_start.webp)

![Where we end：强制弱模型进池 + delta 启发式](slides/12_olmo3_where_end.webp)

屏幕收束（**以屏幕为准**）：最终修 DPO 的方向是 **把弱模型塞进 judge / 配对池、挑最差作 rejected，并用 delta learning 启发式配对**；并注 **SmolLM3** 收敛到类似偏好数据设定（Bakouch et al. 2025；描述链 [SmolLM3 blog](https://huggingface.co/blog/smollm3)）。

关键转折：**早期「有效」≠ 进入最终发布配方**。很多结果若停在「挺有意思」，只会进附录；真正入库要过下面三大关。

---

## 7. Challenge 1：未研究透的数据细节

![Challenge 1：身份 / 幻觉观感 / yolo_scottmix](slides/13_challenge1_data.webp)

屏幕三条（外加 Goodfire 例子页）：

1. **「My name is ChatGPT / Deepseek / Qwen」**——身份错乱  
2. **幻觉评测更好，但「幻觉 vibe」更重？** ——常与 **长度偏见** 纠缠  
3. **Prompt mixing = wtf**——屏幕嵌入 `yolo_scottmix_1` 一类 **手填到小数点后四位** 的域权重字典

### 7.1 Prompt mixing：与 SFT / mid-training 完全不同的诡异

Nathan 印象：Scott（与另一位 UW→Ai2 学生 **Victoria**）像在 **上帝保佑的搜索空间** 里扫 **海量 data mix**，结果 **极尖、难预测**。

学术里有人研究 mixing，但 **现成方法几乎都不灵**；更糟的是很多论文把「prompts」当成数据集里的黑箱字段——**「start with some prompts」到底什么意思**？

他们尝试系统化：

- 未精选的 **巨大 prompt 池**  
- 对照：均匀 / ID 采样的 general mix  
- 上调某一能力域（code / math / instruction following / chat…）看 eval  

与 SFT、mid-training 的 **anneal** 直觉相反：那边常看到「加某域 → 该域单调变好」；**DPO 的 mix 会让 10～11 个 eval 里谁涨谁跌变得不可预测**，难形成「干净的整体增益」。Nathan：**感觉我们根本不知道 DPO 在对这些模型做什么**——后训练 data mixing 仍是开放研究题。

Scott 机制猜测：DPO 更容易出现 **过拟合 / reward hacking**；**比例** 可能比「该域绝对样本量」更致命，所以 code+math 一起加 **不能** 像 SFT 那样模块化相加。

更咒的是：扫到后来 **靠 vibe 手写 mix**（四位小数是在玩梗），却 **显著好于 ID 采样**——**有效，但没有可复述的系统理论**。且他们检查过：**DPO 后再做 RL，仍比不做该 mix 更好**——不是在偷下一阶段的涨点。

### 7.2 身份与幻觉

身份：发布配方 **几乎没认真优化「我是谁」**；Nathan 想在下一阶段专门研究 **怎样做出知道自己身份的模型**——需要对模型做 **有意义的监控与清洗**，并不trivial；如今网页抓取里充满其它模型痕迹，更难。

幻觉：评测与 vibe 可能打架；Nathan 不完全确定，甚至开玩笑甩锅 **base / pretraining**（「@ Kyle @ Luca」一类口播玩笑）。

### 7.3 Fart fishing 与 WildChat 下游

![Goodfire「fart fishing」：Dolci DPO 脏样本](slides/14_challenge1_fartfishing.webp)

近期 **Goodfire**（口播：偏 **mechinterp**、想做成业务；两人整体正面印象）用可解释性手段挖失败案例：帖子标题 **#4: fart fishing**——Dolci 偏好数据里有一簇「池塘放屁熏死鱼」同人；**大模型 chosen 写得很生动，小模型 rejected 拒绝**——于是偏好学习在教 **顺从写这类内容**。

Scott：Twitter 像发现惊天丑闻；其实他们 **早就知道**——Hugging Face 上翻数据时，这大概是 **第 17 号样本** 一类随手抽到的。更大背景：大量后训练 prompt **下游自 WildChat**（Ai2 公开 API key 收集真实用量）；用户会拿公开 key 干什么，数据集就会有什么。另有口播：约 **10%** 数据曾像是 **Doki Doki Literature Club** 同人重复；还有大量 **改图 / 看图** 请求落在 **纯文本** 模型数据里——Tülu 3 可能仍带、Olmo 3 叙事上更想甩掉。

结论：**在学术里显得「辅助」的数据卫生，在真后训练里会咬人。**

---

## 8. Challenge 2：组织与阶段交接

![Challenge 2：并行管线与 SFT↔DPO 非单调](slides/15_challenge2_org.webp)

屏幕对比：

- 研究里：preference tuning 常是 **独立研究对象** 🤓  
- 实践里：只是 **更大管线 / 组织并行** 中的一块 🤯  
- 刺耳经验句：**SFT A < SFT B，但 SFT A + DPO ≫ SFT B + DPO**

口播故事：SFT 与 DPO **分属不同小队并行**。SFT 同学冲进来说新 checkpoint 全面更好；接上 DPO 后，最终却 **差过在旧 SFT 上做 DPO**。Nathan：前沿实验室的编排岗位一问都是「很糟」——**香肠工厂**；checkpoint 漫天飞。

含义：

- 并行带来 **handoff 风险**；DPO 即使算力更省，也是一个 **额外的不确定闸门**——「钻进 DPO 洞穴，等人告诉你能不能出来」。相比之下口播称 **SFT / RL 更可预期**，实验室可能 **懒得改**。  
- 还要考虑 **DPO → RL**：DPO 涨 **≠** 最终 RL checkpoint 涨。  
- **中间阶段最难受**；长上下文 RL 等「收尾岗」有时更轻松（「给我起点，我交最好终点」）。出问题时每岗都怪别人：身份问题变成 pretrain ↔ post-train 互甩。真实往往是 **整条链都脏一点**。

---

## 9. Challenge 3：扩到 32B 的基础设施地狱

![Challenge 3：train_loss 诡异上翘](slides/16_challenge3_loss.webp)

![Fix：NCCL + DeepSpeed + forward 细节 + 咖啡因](slides/17_challenge3_fix.webp)

Scott：**「我 PhD 最高压的一周」**——Olmo **32B** 是印第安纳琼斯式翻车现场。

学术舒适区常是 **≤7B、一两机**，开源栈（口播点到 DeepSpeed 等）大致够用。到 Ai2 标准的 **32B dense**，**从没想过会是问题的东西全是问题**：

- 换集群后 **NCCL 环境变量** 与物理拓扑不匹配  
- **DeepSpeed sharding** 默认配置与通信模式相克（口播：DeepSpeed 扩缩不如他们熟悉的另一套 core 干净；某些上下文长度直接 **顶死**）  
- 配方几乎只改了 **节点数 + base 尺寸**，**train_loss 却往上走**——他职业生涯第一次见  
- 时间压力：集群已整段预约给最终 Yolo；不能「花一个月慢慢修」

修复叙事（仍带不确定性，**以口播为准**）：

- 排查一切能想到的细节  
- NCCL vars 纠正 + DeepSpeed sharding 调整  
- DPO forward：通常可把 chosen/rejected **拼一次前向**提效；32B 起初因显存关掉拼接、改两次单前向——**反而触发异常**；后来 **重新打开拼接并缩短上下文** 换显存，配合 NCCL/DeepSpeed 修改，才稳住  
- 最后仍在出问题的 **Augusta** 集群上跑通；**为何某些组合有效，他们并不完全清楚**（「有点靠运气」）

Nathan：这本身就是 **DPO 难以在业界铺开的基建壁垒**；若公共侧或 **Tinker** 一类把 DPO 变简单，会很有价值。

更上层总结：Olmo 3 叠加 **reasoning、长上下文、临时放大模型**，复杂度爬坡快于组织适应速度——**组织结构 / 激励有时比具体算法或数据更决定一次 run 成败**，但不可度量，所以外界不愿听。

再次强调：以上全是 **「方法已经证明有效」之后** 仍要跨过的坎；别人模型引用你的研究时，背后多半有人做过同等级别的苦活——**不是 plug-and-play**。

---

## 10. 未来：学术后训练还能贡献什么

![The future?](slides/18_future.webp)

Scott 抛给 Nathan：DPO / 学术工作 **未来如何被产业吸收**？

Nathan 要点：

- **Preference tuning 被低估**：问题本质难「解完」；随着 **rubrics / 专家人工评分** 回潮（大量域任务不是简单「数字涨」），开放式偏好问题会回来——**deep research** 一类：局部可测、整体很脏。  
- 完整开放后训练配方（Olmo 式）仍稀缺、昂贵；另一块产业真实在做的是：**拿 agentic 模型改造成域任务**——需要 **可改装** 的开放模型与方法，文献上与「从头完整配方」有分裂。  
- 学术焦虑：小开源稠密模型很强，注意力又被 **大 MoE + agent** 吸走；像在 Terminal-Bench 上爬几点的工作 **极贵、极少数人能做**。健康方向：后训练研究向 **预训练研究那种 ladder / 动力学理解** 靠拢，能干净增量，而不是只有「delta learning 再打一场落地仗」或「纯 harness / eval 海」。  
- Scott：目标正在解耦——**「理解现象」** vs **「直接把前沿模型变强」**；后者越来越难，idea 直传产业变少。他举 DeepMind 预训练研究者口播：甚至不怎么读 **组外** 预训练论文，更遑论学术。后训练因 **试错更快** 仍可能更流通；预训练每次都像押公司很大一块。  
- Nathan：做能 **增进理解** 或提供 **未来理解平台** 的工件；后训练方法文献仍接近「零」，窗口比大家以为的 **更长**——哪怕视频里说了，也很少人立刻改研究方向。他判断 **18 个月内** 方法论文献仍不会很成熟，因为很多人靠堆料也能混，尽管把方法做对的收益很高。  
- Scott / Nathan 共识：**开放配方类工作** 降低社区起跑线——也是他们持续下注的原因。

---

## 11. 工程经验

1. **小预算仍应认真看 DPO**：Ai2 / Olmo 叙事里 DPO 阶段的涨点可以 **碾压整段 RLVR 夏日**；算力紧时优先拿 **可迭代、离线、稳** 的偏好阶段挖金。  
2. **先把数据配对想清楚，再纠结 acronym**：SimPO/ORPO/… 有用，但常是在 **补数据缺陷**；原版 DPO **调好** 仍然强。  
3. **Chosen 概率下降 ≠ 一定灾难**：看 eval 与行为；特殊失败模式再考虑 NLL 等补丁。  
4. **UltraFeedback 式管线的历史地位**：可扩偏好数据 ≈ 给算法生态修高速公路；**放大同方法数据** 本身可以是核心贡献。  
5. **记住 Delta Learning**：**相对质量差 > 绝对 chosen 质量**；弱教师 + 尺寸启发式也能打出强学生——但落地时要处理脏 prompt 与身份。  
6. **学术「有效」只是门票**：进发布配方还要过 **data mix、跨团队交接、大规模 infra** 三关。  
7. **DPO prompt mixing 别套 SFT 直觉**：域权重比例可诱发非单调 / reward hacking；**手调 vibe mix** 可能优于均匀采样，但缺乏系统理论——值得专门研究。  
8. **并行 SFT∥DPO 时验证「交接」**：更好的 SFT checkpoint **不保证** 更好的 SFT→DPO；公式记：**SFT A < SFT B 但 A+DPO 可能远好于 B+DPO**。  
9. **中间阶段要为最终 RL 负责**：DPO 涨点若伤害下游 RL，仍可能出局。  
10. **32B≠「稍大一点的 7B」**：NCCL、sharding、DPO 双前向拼接、上下文与显存权衡——**每个随机细节都会爆**；预留排障与集群切换预算。  
11. **开放数据默认很脏**：WildChat 下游会有极端同人、拒答不对齐、图文请求污染文本模型；**抽查前几条** 不够，但连前几条都可能惊悚。  
12. **组织与激励是隐藏超参**：配方复杂度上升时，先问 org 能否同步进化。  
13. **学术策略**：偏好 / rubric / 可改装后训练仍有长窗口；开放配方与可复现消融是高杠杆公共品。

---

## 12. 数字核对与口播勘误

| 项目 | 屏幕 / 官方材料 | 口播 / 转写 | 笔记采用 |
| --- | --- | --- | --- |
| 视频时长 | `ffprobe` **3990.20 s** ≈ 1:06:30 | 描述 ~1:06:31 | **3990.20 s** |
| 上传日 | YouTube **20260729** | 课件 July 2026 | **2026-07-29** |
| 播放列表序号 | 任务指定 **index 16** | — | **16** |
| 幻灯片 | PDF **22** 页，**1920×1080** | — | **22** |
| 嘉宾姓氏 | Scott **Geng** | 口播读 **Gang** | **Geng（读 Gang）** |
| Olmo | 屏幕 **Olmo 3** | 转写 Omo / almost / Alma | **Olmo 3** |
| Tülu | 屏幕 **Tülu / Tulu 3** | 转写 two little / Tilu | **Tülu 3** |
| AIME | 语境 AIME | 转写 Amy | **AIME** |
| Qwen | 屏幕 / 论文 Qwen | 转写 Quen / one 2.5 | **Qwen 2.5 / Qwen3** |
| GSM 数字 | 屏幕 76.0 / 81.5 / 70.3 / 46.4；教师 75.7 / 44.4 | — | **以屏幕为准** |
| 弱教师对 | 屏幕 **3B vs 1.5B**（Qwen 2.5 Instruct） | 口播一致 | **3B chosen / 1.5B rejected 启发式** |
| 强模型池 | 屏幕 **22 models** | — | **22** |
| 启发式准确率 | — | 口播约 **70–80%** 对齐 GPT 分 | **口播量级** |
| DPO 论文时间 | 社区 2023-05 | 口播 May 2023；「2022, 2033」为口误 | **2023-05** |
| UltraFeedback 规模 | — | 口播约 **1万 → 10×**（Tülu 叙事） | **口播量级，以论文为准** |
| RL step 成本 | — | 口播约 **\$1000 / step**（合理 MoE） | **口播量级** |
| WildChat 同人占比 | — | 口播约 **10%** DDLC 类 | **口播印象，非审计结论** |
| NCCL | 屏幕 **NCCL vars** | 转写 nickel | **NCCL** |
| DeepSpeed | 屏幕 **DeepSpeed sharding** | 转写 deep seed / deep speak | **DeepSpeed** |
| 集群名 | — | 口播 **Augusta**（亦提 Jupiter） | **以口播 Augusta 为准** |
| SmolLM3 | 屏幕 SmolLM3 | — | **SmolLM3** |
| COLM | 论文发表 venue | 转写 column | **以 arXiv/会议名为准** |
| 字幕获取 | yt-dlp 自动字幕 **429**；TubeAlfred **0 credits** | 本地 whisper | **faster-whisper small.en** |

---

## 13. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=rhA7pLVt4E0 |
| 课程播放列表 | https://www.youtube.com/playlist?list=PLL1tdVxB1CpVpEtMHxwuR4uI4Lxjw00_y |
| 本集 PDF 投影片 | https://rlhfbook.com/teach/assets/from-research-to-practice.pdf |
| 课程主页 | https://rlhfbook.com/course |
| RLHF Book | https://rlhfbook.com/ |
| DPO 章 | https://rlhfbook.com/c/08-direct-alignment |
| Lecture 6（描述链接） | https://www.youtube.com/watch?v=6g6b4gvO-y0 |
| Scott 主页 | https://www.scottgeng.com/ |
| Delta Learning 论文 | https://arxiv.org/abs/2507.06187 |
| Likelihood displacement in DPO | https://arxiv.org/abs/2410.08847v3 |
| SimPO | https://arxiv.org/abs/2405.14734 |
| UltraFeedback | https://arxiv.org/abs/2310.01377 |
| SmolLM3 | https://huggingface.co/blog/smollm3 |
| Stanford CS336（Olmo 附录课用途） | https://cs336.stanford.edu/ |
| 代码入口 | https://rlhfbook.com/code |
| Manning 纸书 | https://hubs.la/Q03Tc3dc0 |
| Discord | https://discord.gg/yz5AwK4gBR |
| 讲者站 | https://natolambert.com/ |
| Interconnects | https://www.interconnects.ai/ |

**相关模型 / 报告（便于深挖）**

| 主题 | 入口 |
| --- | --- |
| Olmo 3 论文 | https://arxiv.org/abs/2512.13961 |
| InstructGPT | https://arxiv.org/abs/2203.02155 |
| DPO 原论文 | https://arxiv.org/abs/2305.18290 |
| Tülu 3 | https://arxiv.org/abs/2411.15124 |
| Interconnects: Olmo 3 发布文 | https://www.interconnects.ai/p/olmo-3-americas-truly-open-reasoning |

---

*笔记结束。请解压后与 `slides/` 同目录打开 `notes.md`。*
