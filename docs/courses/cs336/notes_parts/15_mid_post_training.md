# 第 15 讲：Mid / Post-Training（预训练之后：SFT、中期训练与 RLHF）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和曲线已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/15/` 下，正文用相对路径 `../slides/15/文件名.jpg`。本讲是 Tatsunori Hashimoto 的 PDF 讲义加讲台投影，正文只嵌入干净的全屏幻灯片，不嵌入讲台说话镜头或带教室背景的投影画面。不要把全部抽帧塞进正文。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 15: Mid/Post-Training** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 19 分 54 秒**（Invidious `lengthSeconds=4794`；任务/介绍里常写成 1:19:55） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 27 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=2oH6PWPrYFo |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_15.pdf`。笔记以课堂口播和屏幕为准，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕有一处重复用词：*Instruction fine-tuning (SFT) works works best when...*（应为 works best）。PDF 文本提取里还有 *RLFH*、*Thins to watch out for* 等 OCR / 排版痕迹，以屏幕为准。
- 下一讲专门讲 **RLVR**（用可验证奖励做强化学习）；本讲把 SFT、中期训练和经典 RLHF（PPO / DPO）讲完。

## 1. 预训练把你送到 GPT-3，怎样走到 InstructGPT？

课上到此已经覆盖了预训练，这大致对应 GPT-3 那一代「会续写」的基座模型。今天要回答的是：怎样得到 InstructGPT 那样、能听指令、能被更紧地控制的模型。

指令跟随本身就是一种很强的控制方式。屏幕用 Bubeck et al. 2023（*Sparks of AGI*）里的例子说明：同一套模型，只要换提示，就可以在不同任务上给出结构化、看起来受控的输出。今天的目标被写成一句：**enable better, tighter controls over LM output**。

预训练数据能规模化，但并不完全是你想要的行为分布。于是问题变成：能不能收集「我们确实想要的行为」的数据，再拿去训练？课上拆成三个问题：

1. 这些数据长什么样？
2. 怎样最好地用这些数据？
3. 这一步还需要很大的规模吗？

一个重要的免责声明是：**后训练的公开信息相当稀疏。** ChatGPT 出现之前的竞争期反而写得更细，例如 Stiennon 2020（RLHF 论文）给出了标注指南，Bai 2022（Anthropic HH）写了安全标注怎么组织。到了「现代」，开源一侧大量是蒸馏、发布说明里不太公开细节；闭源一侧把数据当成秘密配方。

标准路线是：**先模仿（SFT），再强化学习（RLHF）**。本讲 Part 1 讲监督微调，Part 2 讲 RL 这一半（Ouyang 2022 的 InstructGPT 图是总地图）。

![标题：预训练之后（中期 / 后训练）](../slides/15/15-00-00-12.webp)

**图：`15-00-00-12.jpg`（00:00:12）。** 标题写成 *“AFTER PRETRAINING” (MID/POSTTRAINING)*，课程是 CS336。

![今天的目标：更紧地控制语言模型的输出](../slides/15/15-00-02-30.webp)

**图：`15-00-02-30.jpg`（00:02:30）。** 目标句和下面三个问题以屏幕为准。预训练数据「不完全是我们想要的，但能规模化」也写在这页。

![后训练的公开信息很稀疏](../slides/15/15-00-03-28.webp)

**图：`15-00-03-28.jpg`（00:03:28）。** 早期（Stiennon 2020、Bai 2022）和现代开源 / 闭源的对比以屏幕为准。这帧上沿有一点上一页的残影，正文以这一页的条目为准。

标准路线画在 InstructGPT 的三步图上：Step 1 收集示范数据并训一个监督策略（SFT）；Step 2 收集比较数据并训奖励模型；Step 3 用奖励模型、通过强化学习（PPO）优化策略。本讲 Part 1 先讲红框里的监督微调。

![本讲在 InstructGPT 流程里的位置：先做 SFT](../slides/15/15-00-06-35.webp)

**图：`15-00-06-35.jpg`（00:06:35）。** 标题 *Where today's lecture fits in*，副标题是 imitation (SFT) followed by reinforcement ('RL' HF)。红框是 Step 1。引用 Ouyang 2022。

## 2. SFT 数据里到底有什么：从 FLAN 到 Nemotron

SFT 的配料是训练数据和训练方法。数据这一侧，课上已经在前面的课见过若干指令数据；今天再问两件更细的事：这些数据集里面实际是什么？怎样才算「高性能」的指令数据？

开源世界里的 SFT 数据有一条清楚的演进： **FLAN → Self-instruct → Alpaca → ShareGPT / Vicuna → Open Assistant → WizardLM → Tulu3 → Nemotron**（再往后是工具使用等）。课上并没有把每一代的每一条样本都读完，而是各抽几个例子，让你看见风格在变。

- **FLAN**：很多样本仍然像 NLP 基准——给一封邮件写主题行、给新闻选主题（World / Sports / Business / Science/Tech）、给文章写 highlights。有效，但「不像人在聊天」。
- **Alpaca / Self-instruct**：开始变成更短、更像用户请求的指令，回复也更像助手口吻。
- **Open Assistant**：回复明显更长、更细，会主动铺开事实和结构。
- **Nemotron-SFT / OpenCode / 工具使用**：最近一两年的 SFT 明显转向工具调用、agent 式的下游应用，样本里会出现函数调用、待办 JSON、技能检查这类痕迹。

跨数据集能直接看见的差异包括：**长度和条目化（风格）**、**参考文献和复杂知识**；不那么显眼但同样重要的是 **规模** 和 **安全**。接下来就要问：这些因素会怎样改模型。

![指令微调数据要问的两件事](../slides/15/15-00-06-58.webp)

**图：`15-00-06-58.jpg`（00:06:58）。** 两个问题以屏幕为准。

![开源世界里 SFT 数据的演进](../slides/15/15-00-14-08.webp)

**图：`15-00-14-08.jpg`（00:14:08）。** 从 FLAN、Self-instruct、Alpaca、ShareGPT/Vicuna，到 Open Assistant、WizardLM、Tulu3、Nemotron（Tool use 等）的顺序以屏幕为准。

![FLAN 的随机例子：看起来仍像 NLP 基准](../slides/15/15-00-11-38.webp)

**图：`15-00-11-38.jpg`（00:11:38）。** 课上用这一页展示 FLAN 的风格。正文不必抄完整封邮件和选项；记住「有效，但不像对话」即可。

![Alpaca 的随机例子：更像用户对助手的请求](../slides/15/15-00-14-15.webp)

**图：`15-00-14-15.jpg`（00:14:15）。** 风格对照以屏幕为准。

![Open Assistant 的随机例子：更长、更细的事实展开](../slides/15/15-00-15-22.webp)

**图：`15-00-15-22.jpg`（00:15:22）。** 这类回复会把事实铺得很开，后面讲「复杂知识」时会再回到这一点。

![Nemotron SFT / OpenCode：开始出现工具使用](../slides/15/15-00-16-55.webp)

**图：`15-00-16-55.jpg`（00:16:55）。** 样本里能看到工具调用和结构化待办。以屏幕为准，不必把 JSON 逐字抄进正文。

![这些数据集到底在哪些维度上不同](../slides/15/15-00-17-50.webp)

**图：`15-00-17-50.jpg`（00:17:50）。** *Chattiness*、*Detail*、*Tool use* 三条以屏幕为准。FLAN「通常是有效数据，但人们不想跟一个 NLP 基准聊天」。

## 3. 风格、长度、事实性，以及「补知识」可能反而有害

模型在回复长度上可以差出很多（Wang+ 2023）。一旦用**偏好**来评价，风格就非常要紧：无论是人类还是基于 GPT 的评价，都有很强的**长度效应**（Dubois+ 2023）。屏幕上的两张散点图分别是「对列表的偏好（%）」和「对更长输出的偏好（%）」：不少标注者和 GPT-4 模拟的偏好都明显偏向列表和更长的回复。换句话说，你若用偏好当指标，模型很快会学会「写长一点、多列几点」，而这不一定等于更好。

这些风格因素对**其它基准**的影响通常没那么大。课上把这一点单独写成一页，避免你以为「长度效应」会同样主导所有评测。

![用偏好评价时，风格（尤其是长度）非常要紧](../slides/15/15-00-20-10.webp)

**图：`15-00-20-10.jpg`（00:20:10）。** 标题和副标题以屏幕为准。上图是 Preference for lists (%)，下图是 Preference for longer outputs (%)；图例区分 Human / Trainer / Evaluator / GPT-4 等标注者，以及 Human / Simulated / GPT4 / ChatGPT / Davinci003 等模型。引用是 Dubois+ 2023。不必把每一个点的坐标读进正文，抓住「人和 GPT 评价都偏向更长、更列表化的输出」。

复杂知识和事实性是另一条线。课上用 Open Assistant 里一条关于 **monopsony（买方垄断）** 的例子：用户请模型写一段经济学导论、结合劳动力市场、并引用相关研究；模型不仅写了定义，还给出了 Bivens & Mishel, 2013 这类参考文献，结尾甚至写「还需要更多研究」。这在教模型什么？屏幕列出两种读法：

1. 在教模型关于 Bivens, J. & Mishel, L. 的事实；
2. 在教模型「被要求时要输出引用」——但机制是什么？模型真的「知道」这些引用吗？

民间说法是：**在模型本来就不知道的事实上做微调，会让它更会幻觉**（Schulman 2023；Gekhman 2023）。课上的两条曲线用来对照「知识提取」和「行为克隆 / 对齐」。三条 takeaway 是：

1. 即便下游用例就是「要它记住冷门事实」，你也可能**不应该**在尾部知识上做微调；
2. 原则上，带正确性反馈的「RL 风格」训练可能有帮助；
3. 语言模型里的知识存储和提取是乱的、也是细致的。

![「在它不知道的事实上微调会幻觉」这条民间说法](../slides/15/15-00-23-22.webp)

**图：`15-00-23-22.jpg`（00:23:22）。** 标题 *Knowledge extraction and alignment* 与 *Folklore: Fine-tuning a model on ‘facts it doesn’t know’ makes it hallucinate* 以屏幕为准。右侧是 Schulman 2023、Gekhman 2023 的曲线，形状和标注以原图为准。

## 4. 安全 SFT：很少的数据就能改行为

语言模型已经广泛部署给终端用户，需要一定的安全控制。屏幕举了两类风险：虚假信息（Goldstein+ 2023）和诈骗 / 垃圾信息（Kang+ 2023）。野外的安全 SFT 细节同样很少；公开数字里，Llama 2 大约用了**几千条**例子。

更把流程写清楚的做法，是从真实用户里抽取场景，再写成安全标注。一个反复出现的经验是：**大约 500 条样本就能显著改善安全**。屏幕上有两组柱状图（仇恨言论、Anthropic HH）：加上 500 条 Alpaca 风格的安全例子，模型就会开始遵守安全指南。结论不是「安全已经解决」，而是：**对的行为、少量数据，就可以把开关扳过来**；长尾仍然需要更多数据。

把 SFT 数据这一侧收束成三条（屏幕原文有 *works works* 的重复，按「works best」理解）：

1. 指令微调在「提取预训练里已经有的行为、而不是灌入全新行为」时效果最好；
2. 加入（即使事实正确的！）数据，有时反而会伤害模型；
3. 少量对的行为（安全、指令跟随、风格）就能带来很大差别，但长尾仍然受益于更多数据。

![SFT 数据的三条收束](../slides/15/15-00-33-42.webp)

**图：`15-00-33-42.jpg`（00:33:42）。** 三条原文以屏幕为准。第 1 条写成 *works works best*，按 works best 理解。

![安全微调：大约 500 条就能看到明显改善](../slides/15/15-00-33-18.webp)

**图：`15-00-33-18.jpg`（00:33:18）。** 标题 *Safety-tuning with just a little data*，副标题 *Significant improvements to safety with ~500 samples.* 底下一句是 *Adding 500 Alpaca-style examples makes models follow safety guidelines*。四组柱是 I-MaliciousInstructions、I-CoNa（Hate speech）、I-Controversial、Q-Harm（Anthropic HH）；图例 *Added Safety Data* 为 0 / 100 / 300 / 500 / 1000 / 1500 / 2000。纵轴是 Mean Score，大约从 0 到 3。在 I-MaliciousInstructions 上，加到 500 条之后柱高已经接近底部；Q-Harm 上 500 条之后继续加到 1000–2000 的收益更平。具体高度以原图为准。

## 5. 怎样微调，以及「把指令数据混回预训练」：中期训练

方法一侧，学术场景里常常就是做梯度下降。但若你既有大量算力又有大量数据、想把指令微调做大规模，只在末尾做一个短 SFT 会遇到**灾难性遗忘**。于是有一个越来越流行的想法：把指令数据变成预训练的一部分——

1. 先在网页 / 预训练数据上训；
2. **把指令微调数据混进预训练**；
3. 再做一轮真正的、但更短的指令微调。

这样可以在扩大指令数据规模的同时，减轻遗忘。工业界把后一段叫 **mid-training / two-phase training**。屏幕写：这套配方在很多 LLM 公司里是常识，但很少被写成文档；今天大多数模型都在用，近期在中文圈衍生模型里被公开得比较多（课上点名 **miniCPM、jetMoE**）。

屏幕上的两张饼图给出了一个具体配比（数字全部按屏幕）：

**Stable Stage（稳定阶段）的数据混合**大致是：Code Pretrain **25.0**、CommonCrawl-Cln **25.0**、Dolma **24.0**、C4 **15.0**、Pile **8.0**，其余是 Open Web Math、Arxiv、peS2o 等小片（其中可见 **1.0**）。

**Decay Stage（衰减阶段，图上小字标了 Dolma）**则把预训练来源摊薄，并加入大量指令 / SFT 小类：Code Pretrain **19.6**、CommonCrawl-Cln **15.7**、与稳定阶段 Dolma 同色的那一块 **14.6**（屏幕没有在扇区上再写名字，按位置和配色应是 Dolma 被摊薄后的份额）、C4 **9.5**、Wikipedia **6.7**、Pile **5.1**、SFT_mixol **4.8**、Baidu Baike **4.5**、Code SFT **3.8**，再往下是 Book Chinese、Knowledge-SFT、UltraChat、Math-Synthetic、Law Pretrain、Stack Exchange QA、ShareGPT4、EvolInstruct、OssInstruct，以及更小的 SlimOrca / Math-SFT / Open Web Math / Arxiv / peS2o 等切片（可见 2.5、2.0、1.3、1.0 等）。也就是说，第二阶段不是另起一套数据，而是在同一条预训练曲线上把指令数据的比重拉高。

口播补了三点，非常影响你怎么读「基座模型」这四个字。第一，这两张饼图的例子课上认为来自 **miniCPM**，用来把配比变化看得更清楚。第二，衰减阶段仍然是**纯预训练目标**：有人问 queries 会不会被 mask 掉，讲者明确说 **No, this is pure pre-training**，提示本身也要预测；差别没有听上去那么大，因为有些 SFT 配方本来也会预测 prompt。第三，他的「pet peeve」是：今天有人把一个模型叫做 base model，在传统意义上已经有点不像实话——这些所谓基座，尾部常常已经混进了 **UltraChat** 这类专门为聊天设计的合成数据。预训练和指令微调、高质量数据之间的边界已经被故意模糊了。

![把指令数据混回预训练，以避免灾难性遗忘](../slides/15/15-00-36-55.webp)

**图：`15-00-36-55.jpg`（00:36:55）。** 三步配方和最后一句 *Lets you scale up instruction tuning w/o catastrophic forgetting* 以屏幕为准。

![中期训练 / 两阶段训练的数据配比](../slides/15/15-00-37-58.webp)

**图：`15-00-37-58.jpg`（00:37:58）。** 左图是 Data Mixture of Stable Stage，右图是 Data Mixture of Decay Stage（Dolma）。各切片百分比以屏幕为准。底部写：被今天大多数模型广泛使用，并在 miniCPM、jetMoE 等中文圈衍生模型里被公开。

## 6. 从模仿到优化：为什么需要 RLHF，以及数据从哪来

标准路线的后半段是 RLHF。SFT 是模仿：拟合 \(\hat{p}(y\mid x)\approx p^*(y\mid x)\)，这是纯生成建模的视角，并且需要来自参考策略的样本。RLHF 则是优化：找到策略 \(\hat{p}(y\mid x)\)，使得在奖励 \(R(y,x)\) 下的期望最大。此时语言模型被当成**策略**，而不是某个数据分布的模型。

为什么要优化？因为存在 **G-V gap（生成–价值差距）**：人们写下的东西，并不总是他们更偏好的 LM 输出。屏幕引用 Zhang et al. 2023（《Benchmarking Large Language Models for News Summarization》）：人写的摘要和人更喜欢的摘要不是同一回事。

本讲把 RLHF 拆成三块：数据怎么收集、算法怎么做（PPO、DPO）、以及有哪些副作用。

![模仿（SFT）与优化（RLHF）的对比](../slides/15/15-00-42-25.webp)

**图：`15-00-42-25.jpg`（00:42:25）。** 两组公式和条目以屏幕为准。优化一侧把语言模型明确写成策略，而不是某个分布的模型。

![G-V gap：人写下的摘要，并不总是他们更偏好的摘要](../slides/15/15-00-44-12.webp)

**图：`15-00-44-12.jpg`（00:44:12）。** 标题 *Why optimize? G-V gap*，副标题是 *People don’t always write the thing that they prefer in LM outputs..* 右图来自 Zhang et al. 2023 的新闻摘要评测：*Overall Preference Aggreeement α: 0.07*（屏幕把 Agreement 写成 Aggreeement）。合计一行是自由撰稿人的摘要更好 **50.4%**、Instruct Davinci 的摘要更好 **49.6%**；六位标注者的左右偏好并不一致（例如 Annotator 1 是 43.0% / 57.0%，Annotator 6 是 56.9% / 43.1%）。几乎对半、而且 α 只有 0.07，说明「人写出来的」和「人更喜欢的」不是一回事。左栏是屏幕上同时出现的 DeepSeekMath-V2 卡片，按画面如实记录。

RLHF 数据的标准形态是**成对反馈**。早期写得最细的是 InstructGPT 的标注指南，以及一份额外的 Bard 标注文档。现代标注平台很多，课上只覆盖其中之一（Outlier、ScaleAI 这一类），并展示了标注员的构成和报酬分布：专家标注在增长，但报酬差异很大。众包的复杂性包括：很难找到真正高质量、可核验的标注者；很难让他们认真检查正确性；还必须小心标注者自己使用 AI。规模化采集还涉及伦理问题。标注者的人口统计会显著改变模型行为（Santurkar+ 2023）；即便标注者很多，风格仍然可以被一小部分人带偏（Hosking, Blunsom, Bartolo 2024）——「不是所有标注者都一样重要」。

与此同时，**GPT-4 是一个出人意料地好的成对反馈系统**：在系统级上有接近完美的秩相关，一致性接近人与人之间的一致度。走在前沿的团队常常直接用 AI 反馈做 RLHF，例子包括 UltraFeedback、Zephyr 7B、Tulu 3，也被用在 OLMo、Zephyr 等模型里。再往前一步是**自我训练**，例如 Constitutional AI（Bai et al.）那套用模型给模型反馈的流程。

长度效应在 RLHF 之后会变得更显著（Chen et al. 2024；Singhal et al. 2024）。偏好训练会把「写长」进一步放大。

![现代标注力量的分布（Outlier / ScaleAI 这一类平台）](../slides/15/15-00-49-38.webp)

**图：`15-00-49-38.jpg`（00:49:38）。** 标题 *Modern worker distribution* 与「many platforms, covers only one (Outlier, ScaleAI)」以屏幕为准。柱状图和饼图的具体份额以原图为准。

![标注报酬差异很大，专家标注在增长](../slides/15/15-00-50-12.webp)

**图：`15-00-50-12.jpg`（00:50:12）。** 标题 *Large variation in compensation* 与 *Lots of growth in “expert annotation”* 以屏幕为准。引用是一篇 2025 年 12 月的 Business Insider 报道。柱高以原图为准。

![标注者会显著改变模型风格，即使标注者很多](../slides/15/15-00-54-02.webp)

**图：`15-00-54-02.jpg`（00:54:02）。** Hosking, Blunsom, Bartolo 2024。标题写 *annotators matter (a lot)*，并强调「对许多标注者成立，但不是对所有标注者」。热力图以原图为准。

![GPT-4 作为成对反馈系统：系统级秩相关接近完美](../slides/15/15-01-00-25.webp)

**图：`15-01-00-25.jpg`（01:00:25）。** *GPT4 is a surprisingly good pairwise feedback system*；左图是系统级秩相关，右图是与人类一致性的对照。以屏幕为准。

![长度效应是 RLHF 一个非常显著的结果](../slides/15/15-01-05-22.webp)

**图：`15-01-05-22.jpg`（01:05:22）。** Chen et al. 2024 与 Singhal et al. 2024 的曲线以原图为准。标题明确说 length effects are a very significant outcome of RLHF。

## 7. 算法：PPO 很娇气，DPO 更易用，但结果高度依赖设置

有了高质量的成对反馈，怎样让模型用上它？课上分两部分：PPO 是最初、也非常娇气的做法（只讲概念版）；DPO 是后来更易接近的做法。

PPO 在语言模型里的样子，来自 InstructGPT 和更早的 Stiennon《Learning to summarize from human feedback》。概念上可以看成三次逼近，公式以屏幕为准：

- **Attempt 1：策略梯度**。\(\nabla_\theta \mathbb{E}_{p_\theta}[R(z)]=\mathbb{E}_{p_\theta}[R(z)\nabla_\theta \log p_\theta(z)]\)。这就是「带权重的 SFT」，但方差往往太高，很难直接拿来训大模型。
- **Attempt 2：TRPO**。在当前策略附近把问题线性化：最大化 \(\hat{\mathbb{E}}_t\big[\frac{\pi_\theta(a_t\mid s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t\mid s_t)}\hat A_t\big]\)，同时要求 \(\hat{\mathbb{E}}_t\big[\mathrm{KL}(\pi_{\theta_{\mathrm{old}}}(\cdot\mid s_t),\pi_\theta(\cdot\mid s_t))\big]\le\delta\)。信任域约束住了每一步能走多远。
- **Attempt 3：PPO**。把重要性采样比在某个 \(\epsilon\) 处裁剪，用一阶、好实现的 clip 代替显式的 KL 约束：

\[
L(s,a,\theta_k,\theta)=\min\Big(\frac{\pi_\theta(a\mid s)}{\pi_{\theta_k}(a\mid s)}A^{\pi_{\theta_k}}(s,a),\;\mathrm{clip}\big(\tfrac{\pi_\theta(a\mid s)}{\pi_{\theta_k}(a\mid s)},1-\epsilon,1+\epsilon\big)A^{\pi_{\theta_k}}(s,a)\Big).
\]

很多人想问：能不能完全不做「强化学习」（尤其是 on-policy 算法）？课上列过几条当时看起来合理的想法：用控制 token 做 SFT（在更好的回复前加 `[GOOD]`、在更差的前加 `[BAD]`）；只在偏好的输出上训练；先训奖励模型，再只训练被选中的输出；先训奖励模型，对 1024 个输出取最好的一条。

**DPO** 想简化 PPO：去掉奖励模型，去掉所有 on-policy 的东西（rollout、外层循环等）。口播把它说成「一边对好样本做 SFT，一边对坏样本做负的 SFT」；只要把两边的权重配好，这个看起来最天真的做法其实就相当能用。推导从标准 RLHF 目标出发（公式以屏幕为准）：

\[
\max_{\pi_\theta}\;\mathbb{E}_{x\sim\mathcal{D},\,y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]-\beta\,\mathbb{D}_{\mathrm{KL}}\big(\pi_\theta(y\mid x)\Vert\pi_{\mathrm{ref}}(y\mid x)\big).
\]

第一项是策略下的期望奖励，第二项要求新策略不要离开参考策略（通常是 SFT 模型）太远。然后做本推导里**唯一的强假设**：策略类是**非参数的**，也就是 \(\pi\) 可以是「所有可能的策略」，能逼近任何分布。在这个假设下，目标有闭式解：把参考策略按奖励做指数倾斜，

\[
\pi_r(y\mid x)=\frac{1}{Z(x)}\,\pi_{\mathrm{ref}}(y\mid x)\exp\big(r(x,y)/\beta\big).
\]

奖励很好就指数上权，很差就指数下权。再把这式反解，得到「能诱导出该策略的隐含奖励」（屏幕在这一页写 \(\pi_r\)，下一页写进 Stiennon 目标时也保留 \(\pi_r\)，再代入 DPO 损失时改回 \(\pi_\theta\)）：

\[
r(x,y)=\beta\log\frac{\pi_r(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).
\]

屏幕注明：这就是 kimi-think 论文里也用到的那个等价关系。

![从 RLHF 目标推出隐含奖励](../slides/15/15-01-12-10.webp)

**图：`15-01-12-10.jpg`（01:12:10）。** 标题 *DPO – derivation from the RLHF formula*。优化目标、非参数假设下的最大化子，以及解出的 implied reward，都以屏幕为准。括号里写 *This is the equivalence also used in the kimi-think paper*。

下一步，不再单独训一个奖励模型，而是把这个隐含奖励直接塞进 **Stiennon 的成对目标**（把隐含奖励当成奖励模型来做监督）：

\[
\mathrm{loss}(r_\theta)=-\mathbb{E}_{(x,y_0,y_1,i)\sim D}\big[\log\sigma\big(r_\theta(x,y_i)-r_\theta(x,y_{1-i})\big)\big],
\]

再把 \(r\) 的闭式代进去，配分函数 \(Z(x)\) 在成对差分里消掉，就得到 DPO 目标（公式以屏幕为准）：

\[
\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\log\sigma\Big(\beta\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}-\beta\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}\Big)\Big].
\]

关键三步正好对应上面的代数：

1. 做非参数假设，从而让 \(\pi_\theta\) 和 \(r\) 有闭式联系；
2. 用策略来参数化奖励 \(r\)；
3. 用监督损失优化奖励，也就优化了策略。

概念上，这是在非参数假设和换参数化之下，对成对奖励做 MLE。

![把隐含奖励代入 Stiennon 目标，得到 DPO 损失](../slides/15/15-01-12-48.webp)

**图：`15-01-12-48.jpg`（01:12:48）。** 标题 *DPO derivation 2*。Stiennon 损失、隐含奖励和 \(\mathcal{L}_{\mathrm{DPO}}\) 以屏幕为准。底部三步和 *MLE on the pairwise rewards* 也写在这一页。

把 \(\mathcal{L}_{\mathrm{DPO}}\) 对 \(\theta\) 求导，更新仍然是「对好样本走正梯度、对坏样本走负梯度」，再乘上隐含奖励模型的预测误差：

\[
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}(\pi_\theta;\pi_{\mathrm{ref}})=-\beta\,\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}}\Big[\sigma\big(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w)\big)\big(\nabla_\theta\log\pi(y_w\mid x)-\nabla_\theta\log\pi(y_l\mid x)\big)\Big].
\]

屏幕给 \(\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))\) 的标注是 *higher weight when reward estimate is wrong*：奖励估计错得越多，这一项越大。口播把步长说得很具体：如果模型已经给赢家很高的隐含奖励，就走一小步；如果它几乎把输赢判成同样概率，就走更大的一步。不再需要 rollout，也不再需要 value model，普通的监督反传就够了。

开源实践里，LLaMA 技术报告的核心 RLHF 原语就是 DPO，外面再套一层 expert iteration / rejection sampling：SFT → DPO → 用新模型采样、筛样本、再循环。变体非常多（课上说 *too many variants*），Tulu 3 论文里值得注意的两个是 **SimPO（不要参考模型）** 和 **长度归一化的 DPO**。SimPO 把对 \(\pi_{\mathrm{ref}}\) 的对数比改成长度归一化的 \(\log\pi_\theta\)，再减一个间隔 \(\gamma\)：

\[
\mathcal{L}_{\mathrm{SimPO}}(\pi_\theta)=-\mathbb{E}\Big[\log\sigma\Big(\frac{\beta}{|y_w|}\log\pi_\theta(y_w\mid x)-\frac{\beta}{|y_l|}\log\pi_\theta(y_l\mid x)-\gamma\Big)\Big].
\]

长度归一化 DPO 则保留参考模型，只是在胜负两边都除以长度，用来缓解前面已经见过的长度黑客：

\[
\max_{\pi_\theta}\mathbb{E}_{(y_c,y_r)\sim\mathcal{D}}\Big[\log\sigma\Big(\frac{\beta}{|y_c|}\log\frac{\pi_\theta(y_c\mid x)}{\pi_{\mathrm{ref}}(y_c\mid x)}-\frac{\beta}{|y_r|}\log\frac{\pi_\theta(y_r\mid x)}{\pi_{\mathrm{ref}}(y_r\mid x)}\Big)\Big].
\]

但 PPO 有时仍然更好。课上的判断已经不再是「DPO 和 PPO 谁永远赢」：除非你在训最前沿的模型，DPO 对很多开源工作已经够用（「good enough for LLaMA, good enough for me」）；同时 Ai2 也发过「从 DPO 换成 PPO 更好」的结果，而 Tulu 2 的另一篇又未必如此。**RL 相关的实证工作非常娇气，很多结论高度依赖于具体实验设置，不能随手一般化**；这些变体本身「也许没那么要紧」。

![怎样用成对反馈：PPO 与 DPO](../slides/15/15-01-05-35.webp)

**图：`15-01-05-35.jpg`（01:05:35）。** PPO 是 *original and very finicky*，DPO 是 *new, very accessible*。以屏幕为准。

![PPO 的三次概念逼近：策略梯度、TRPO、PPO](../slides/15/15-01-07-00.webp)

**图：`15-01-07-00.jpg`（01:07:00）。** 三条 Attempt 和公式以屏幕为准。策略梯度的方差问题、TRPO 的线性化、PPO 的 ratio clipping，都按这一页理解。

![能不能去掉 PPO：几条当时看起来合理的替代](../slides/15/15-01-09-00.webp)

**图：`15-01-09-00.jpg`（01:09:00）。** 控制 token、只训偏好输出、奖励模型 + 优选、1024 条里取最好，四条以屏幕为准。

![DPO：去掉奖励模型和 on-policy 循环](../slides/15/15-01-11-15.webp)

**图：`15-01-11-15.jpg`（01:11:15）。** *DPO – RLHF without tears?* 下面的「去掉什么 / 改成什么」以屏幕为准。

![DPO 的推导：用策略参数化隐含奖励，再用监督损失优化](../slides/15/15-01-14-25.webp)

**图：`15-01-14-25.jpg`（01:14:25）。** 标题是 *DPO updates and components*，不是推导的第一页。屏幕写：在某种意义上，DPO 就是 *pos gradient on good, neg gradient on bad*；权重由隐含奖励模型的预测误差 \(\sigma(\hat r_\theta(x,y_l)-\hat r_\theta(x,y_w))\) 缩放。公式以这一帧为准。kimi-think 用到的等价关系在 `15-01-12-10.jpg`。

![Tulu 3 里两个值得注意的变体：SimPO 与长度归一化 DPO](../slides/15/15-01-15-10.webp)

**图：`15-01-15-10.jpg`（01:15:10）。** SimPO (no ref) 和 Length normalized DPO 的公式以屏幕为准。课上说变体太多，但这两个来自 Tulu 3 论文。

## 8. 必须盯住的副作用：奖励过优化与模式崩塌

RLHF 有两件特别要小心的事：**对奖励的过优化 / 过拟合**，以及**模式崩塌 / 熵下降**。

过优化在许多不同的 RLHF 风格优化器上都会出现：把奖励优化过了某个点之后，真正的质量会掉下去。屏幕上的三张图分别对应人类偏好、带噪声的 LM 偏好、以及无噪声的 LM 偏好——前两者都会过拟合，后者（无噪声）则不会。也就是说，奖励信号本身的噪声，是过优化的重要来源。

模式崩塌则是：经过 RLHF 之后，模型不再默认是一个「概率模型」，校准会变差。它更像在压一个高奖励的模式，而不是还在诚实地表达分布。课上点到早期 InstructGPT / OpenAI 工作把「RLHF 之后模型不再校准」列为尚未解决的问题之一；Anthropic 也认为这在一定程度上是自然发生的——有时可以事后再校准，但不总是可以。这一点会直接接到下一讲：在 **RLVR** 里，熵和探索对模型能不能搜到难题的解非常关键，过早把分布压扁会伤探索。

讲到收束时，讲者已经预告：PPO 尤其难，下一讲会再谈；作业用的更简单变体叫 **GRPO**。从本讲的过优化图走到下一讲的动机，就是一句：有没有一种奖励，让你不太会过优化，只管把计算砸进去、性能还能单调变好？这正是 RLVR 变得重要的原因。

本讲关于 RLHF 的三条收束是：

1. RLHF 的数据收集（同样）很难，混淆因素很多；
2. RLHF 算法比 SFT 更复杂，尤其是 PPO；
3. 要小心为了奖励而（过度）优化所带来的影响。

![过优化：人类偏好和带噪 LM 偏好都会在某一点之后掉下去](../slides/15/15-01-17-58.webp)

**图：`15-01-17-58.jpg`（01:17:58）。** 副标题写明：对人类偏好（左）和带噪 LM 偏好（中）成立，对无噪声 LM 偏好（右）不成立。曲线以原图为准。

![本讲收束：数据难、算法更复杂、小心过优化](../slides/15/15-01-18-50.webp)

**图：`15-01-18-50.jpg`（01:18:50）。** 三条 RLHF recap 以屏幕为准。SFT 和中期训练的结论在前面已经收过，这里收的是 Part 2。

## 工程经验

- **后训练的公开信息很少，不要指望能从模型卡里复现「秘密配方」。** 真正写得细的往往是 ChatGPT 之前的论文（Stiennon、Bai、Ouyang）；现在开源发布说明大量是蒸馏，闭源则把数据当配方。能做的是把公开的结构（SFT → 可选的中期混合 → RLHF）和公开的失败模式吃透。
- **SFT 最擅长的是把预训练里已经有的行为「唤出来」，而不是灌入全新事实。** 在模型不知道的尾部知识上微调，民间观察和若干论文都指向更多幻觉。Open Assistant 那种带参考文献的长回复，既可能在教引用格式，也可能在教错误的「我知道这个引用」。
- **风格会被评价方式放大。** 用偏好评价时，人和 GPT 都偏向更长、更列表化的回复；RLHF 之后长度效应会更强。如果你的奖励或评测不控制长度，模型会学会「写长」。对其它基准，这些风格因素通常没那么致命，所以要把「偏好榜」和「能力榜」分开看。
- **对的行为，很少的数据就够扳开关；长尾才需要堆量。** 安全 SFT 大约 500 条就能看到明显改善，Llama 2 公开的安全例子也只是几千条量级。指令跟随和风格同样如此。但不要由此推论「所有后训练都不需要规模」——长尾仍然受益于更多数据。
- **想把指令数据做大，就把它混回预训练，而不是只在末尾做一次短 SFT。** 这就是工业界很少写进文档、但又几乎人人都用的 mid-training / two-phase training：稳定阶段仍以网页和代码为主（屏幕上 CommonCrawl-Cln / Code / Dolma 各约占四分之一），衰减阶段再把 SFT、百科、数学和对话切片加进去，最后才做一轮短指令微调。这样可以减轻灾难性遗忘。衰减阶段往往仍是语言模型目标（prompt 不 mask）。因此不要把今天的「base model」理解成纯网页 next-token 模型——尾部可能已经见过 UltraChat。
- **读 DPO 时把三步和梯度分开记。** 非参数假设给出 \(\pi_r \propto \pi_{\mathrm{ref}}\exp(r/\beta)\)，反解出隐含奖励，再代入 Stiennon 成对损失；真正拿来更新的是带 \(\sigma(\hat r_l-\hat r_w)\) 的差分对数似然。已经分得很开的样本不必再大力踩，分不开的样本才是大步。不必上 value model，但也不要默认 DPO 在所有设置里都胜过 PPO。
- **RLHF 的数据问题不亚于算法问题。** 成对反馈难在高质量、可核验、不被标注者自己用 AI 污染；报酬和专家标注的分布在快速变化；标注者的人口统计和风格会进入模型。GPT-4 已经是很强的成对反馈器，前沿系统大量改用 AI 反馈（UltraFeedback、Tulu 3、Constitutional AI），但长度偏见和过优化并不会自动消失。
- **DPO 让 RLHF 变得可做，但不等于 PPO 已经过时，更不等于可以不盯奖励。** DPO 去掉了奖励模型和 on-policy 循环，把问题收成「对好样本走正梯度、对坏样本走负梯度」。Tulu 3 里还有 SimPO 和长度归一化 DPO。可是 PPO 有时仍然更好，而且许多对比高度依赖实验设置。无论用哪种优化器，人类偏好和带噪 LM 偏好都会出现过优化；模型也会不再默认校准。奖励不是越多越好。

## 数字核对与口播勘误

- 安全 SFT：屏幕写大约 **500** 条就能显著改善；Llama 2 公开数字大约是**几千条**。
- 中期训练稳定阶段（屏幕百分比）：Code Pretrain **25.0**、CommonCrawl-Cln **25.0**、Dolma **24.0**、C4 **15.0**、Pile **8.0**，其余为 Open Web Math / Arxiv / peS2o 等小片。
- 衰减阶段较大的几片：Code Pretrain **19.6**、CommonCrawl-Cln **15.7**、**14.6**、C4 **9.5**、Wikipedia **6.7**、Pile **5.1**、SFT_mixol **4.8**、Baidu Baike **4.5**、Code SFT **3.8**；更小的指令 / 百科 / 数学切片以原图为准。
- Dubois+ 2023：偏好评价里对列表和更长输出有很强偏向；具体点位以原图为准，不要把口播约数当成精确坐标。
- GPT-4 作为成对反馈：系统级秩相关接近完美，一致性接近人类互标水平（以屏幕图为准）。
- 衰减阶段与稳定阶段同色、未再写名字的 **14.6**，按位置解读为摊薄后的 Dolma；若只引用请写明「屏幕未单独标签」。
- 替代 PPO 的一条想法是对 **1024** 个输出取最好。DPO 目标、隐含奖励和梯度以 `15-01-12-10.jpg`、`15-01-12-48.jpg`、`15-01-14-25.jpg` 为准；变体里课上点名的是 Tulu 3 的 SimPO（无参考模型，带长度归一和间隔 \(\gamma\)）与长度归一化 DPO。
- 屏幕把 SFT 收束第 1 条写成 *works works best*，按 works best 理解。
- 口播：今天许多所谓 base model 的尾部已经混进 UltraChat 一类聊天数据；衰减阶段是纯预训练（prompt 也预测）。G-V gap 页把 Agreement 写成 *Aggreeement*，α 为 **0.07**。

## 本讲未展开、下一讲会继续的内容

- **RLVR**（用可验证的奖励做强化学习，而不是人类偏好）是第 16 讲的主题。本讲只把偏好式 RLHF 的数据、PPO / DPO 和过优化讲完；GRPO 的公式、偏差和 R1 / Kimi / Qwen 配方在第 16 讲展开。
- InstructGPT 标注指南、Bard 标注文档、以及各张柱状图 / 热力图 / 饼图里未逐格抄写的份额，以原图为准；正文已经写下课上强调的结论，以及屏幕上能稳定读出的数字和公式。
