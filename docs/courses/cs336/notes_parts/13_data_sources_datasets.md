# 第 13 讲：Data I（数据从哪来：来源、版权与公开数据集）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和数据集规模已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/13/` 下，正文用相对路径 `../slides/13/文件名.jpg`。本讲是 Percy 的可执行讲义（`lecture_13.py`，622 行）加课堂投影，正文只嵌入干净的讲义画面，不嵌入讲台说话镜头。不要把 702 张 unique 抽帧全部塞进正文。过滤、去重和混合的算法细节在第 14 讲展开。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 13: Data (Sources, Datasets)** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 22 分 01 秒**（Invidious `lengthSeconds=4921`；任务/介绍里常写成 1:22:02） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 19 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=-qm0ln33G24 |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的可执行讲义 `lecture_13.py`（622 行）。笔记以课堂口播和屏幕为准，讲义仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕上的几处拼写按原样理解即可：Lawsuits 里 *paintiff's*（应为 plaintiff's）；Nemotron 页写 *Need moar tokens*；讲义把 Steven Pruitt 写成 *Steven Pruit*；合理使用例子里写 *Reimplement an algorithm*。版权保护期口播和屏幕都说 **75 years**，这是课上采用的简化说法（美国现行规则更细），笔记按屏幕记录。
- 下一讲才讲过滤、去重、混合的算法；本讲先把「数据从哪来、能不能用、历史上有哪些公开集」讲清楚。

## 1. 为什么数据是最要紧、也最不公开的一环

到这一讲，你已经知道「给定数据之后怎么训」。上节课讲了评价，于是也知道什么叫好模型。这一周两讲要回答的是：**该在什么数据上训？** 讲者的判断是：要把语言模型做好，**数据是最需要做对的一件事**。

一个证据是公司公开什么、隐瞒什么。Llama 3（Grattafiori et al., 2024）作为开源权重模型，架构几乎完全透明，训练程序也写了不少，但对数据几乎不说——屏幕引用的 3.1 节只有一句「我们从多种含知识的来源做到 2023 年底，做了一些去重和清洗，并去掉含大量个人可识别信息的域名」。保密的理由有两条：**竞争上的秘密配方**，以及**版权责任**（你不想因为公开训了某些数据而被起诉）。

基础模型之前，数据工作主要是给监督学习做标注；现在预训练里手工标注少了，但策划和清洗仍然很多。数据本质上是长尾问题，规模跟着人力走——能做架构和系统的人有限，数据却可以一直堆人力。

训练通常分成三段，实践中界限会模糊，还可能再拆：

1. **预训练**：在大量原始文本（例如网页文档）上训；
2. **中期训练（mid-training）**：再用更高质量的数据加强能力；
3. **后训练（post-training）**：在对话记录或强化学习上训。

总趋势是：从**大量较低质量**走向**少量高质量**。术语上，**基座模型**是预训练 + 中期训练之后的模型；**指令 / 聊天模型**是后训练之后的模型。屏幕特别写：基座模型越来越不单独发布，例如 **Qwen3.5-397B-A17B** 就是一个 instruct 模型。

![数据最重要，但 Llama 3 对数据几乎不透明](../slides/13/13-00-00-45.webp)

**图：`13-00-00-45.jpg`（00:00:45）。** 黄条是 *...and even training procedures*，下一行是 *but basically no information on data*。底下引用的是 Llama 3 论文 3.1 节那句几乎不披露来源的话。

![三段训练、基座 / 指令模型，以及 OLMo 2 预训练表的开头](../slides/13/13-00-03-42.webp)

**图：`13-00-03-42.jpg`（00:03:42）。** 趋势、术语和 Qwen3.5-397B-A17B 以屏幕为准。表头已开始出现 DCLM-Baseline 与 StarCoder 的规模。

AI2 的 **OLMo 2** 是把三段都写清楚的例子。预训练配料表（*Pretraining + OLMo 2 1124 Mix*）的完整数字在下一帧：

| Source | Type | Tokens | Words | Bytes | Docs |
| --- | --- | ---: | ---: | ---: | ---: |
| DCLM-Baseline | Web pages | **3.71T** | 3.32T | 21.32T | 2.95B |
| StarCoder（从 OLMoE Mix 滤出的代码） | Code | **83.0B** | 70.0B | 459B | 78.7M |
| peS2o（来自 Dolma 1.7） | Academic papers | 58.6B | 51.1B | 413B | 38.8M |
| arXiv | STEM papers | 20.8B | 19.3B | 77.2B | 3.95M |
| OpenWebMath | Math web pages | 12.2B | 11.1B | 47.2B | 2.89M |
| Algebraic Stack | Math proofs/code | 11.8B | 10.8B | 44.0B | 2.83M |
| Wikipedia & Wikibooks（来自 Dolma 1.7） | Encyclopedic | 3.7B | 3.16B | 16.2B | 6.17M |
| **Total** |  | **3.90T** | **3.48T** | **22.38T** | **3.08B** |

屏幕把来源写成 *peS2o*。本讲后面要问的就是：这些数据集到底是什么、怎么被选出来、怎么被加工？

![OLMo 2 预训练表的完整合计：3.90T tokens](../slides/13/13-00-04-05.webp)

**图：`13-00-04-05.jpg`（00:04:05）。** 合计 **3.90T / 3.48T / 22.38T / 3.08B** 以屏幕为准。下方 *Mid-Training + Dolmino High Quality Subset* 的表头刚刚出现。

中期训练分成两块。高质量子集的末行是 **High quality total：832.6B tokens / 739.8B words / 5.09T bytes / 710.8M docs**（屏幕上还能看到 peS2o 58.6B、Wikipedia & Wikibooks 3.7B、Stack Exchange 1.26B 等行）。随后是 *Mid-training + Dolmino Math Mix*：

| Source | Type | Tokens | Words | Bytes | Docs |
| --- | --- | ---: | ---: | ---: | ---: |
| TuluMath | Synthetic math | 230M | 222M | 1.03B | 220K |
| Dolmino SynthMath | Synthetic math | 28.7M | 35.1M | 163M | 725K |
| TinyGSM-MIND | Synthetic math | 6.48B | 5.68B | 25.52B | 17M |
| MathCoder2 Synthetic | Synthetic Math | 3.87B | 3.71B | 18.4B | 2.83M |
| Metamath（OWM-filtered） | Math | 84.2M | 76.6M | 741M | 383K |
| CodeSearchNet（OWM-filtered） | Code | 1.78M | 1.41M | 29.8M | 7.27K |
| GSM8K（Train split） | Math | 2.74M | 3.00M | 25.3M | 17.6K |
| **Math total** |  | **10.7B** | **9.73B** | **45.9B** | **21.37M** |

![中期训练：高质量合计 832.6B，数学混合 10.7B](../slides/13/13-00-04-12.webp)

**图：`13-00-04-12.jpg`（00:04:12）。** High quality total 与 Math total 全部按屏幕。数学混合里最大的单项是 TinyGSM-MIND 的 6.48B tokens。

后训练用的是 **Tülu 3** 的配料表（Lambert+ 2024）。屏幕按 General、Knowledge Recall、Math Reasoning、Coding、Safety & Non-Compliance、Multilingual、Precise IF 分类，列出 Count 以及实际用于 SFT / DPO 的条数。合计一行是 **Total：23,327,961 / 939,344 / 425,145**（Count / Prompts used in SFT / Prompts used in DPO）。也就是说，原始条数可以到两千万量级，真正进 SFT 的只有约 **93.9 万**，进 DPO 的约 **42.5 万**。例如 OpenMathInstruct 2 的 Count 是 21,972,791，但 SFT 只用了 50,000、DPO 用了 26,356。

![Tülu 3 后训练表：合计 23,327,961 / 939,344 / 425,145](../slides/13/13-00-04-15.webp)

**图：`13-00-04-15.jpg`（00:04:15）。** 分类、数据集名和合计三列以屏幕为准。不必把每一格都抄进正文；记住「后训练是少量、分好用途的指令数据」。

## 2. 「训在整个互联网上」并不准确：爬虫、墙园与影子图书馆

常听人说语言模型训在「整个互联网」上。更精确一点，是公共的万维网；再精确一点，连这个也不对。网上首先是一组活着的服务器（讲义写了 `$ curl https://cs336.stanford.edu/`），你不能直接在活服务上训练，必须先有**爬虫**：从一批种子 URL 出发发现页面、再下载。但你也不能把所有页面都下下来再训。

障碍至少有四类：

- **动态内容**：很多站点已经是应用，URL 不变，要点按钮、提交表单才看得到内容。屏幕举的例子是 Discord、wandb。
- **认证 / 付费墙**：Facebook、X、LinkedIn、NYTimes 等大量内容在墙园后面，通常还要付费。
- **技术限制**：`robots.txt`（自愿遵守；屏幕给了 NYTimes 的例子链接）、Cloudflare 的机器人检测和验证码、按 IP / 国家封锁、速率限制。
- **法律限制**：服务条款（ToS）可能禁止用机器人下载；你可能没有复制这些网页（用于训练）的许可。

![动态内容、认证、技术限制与法律限制](../slides/13/13-00-08-35.webp)

**图：`13-00-08-35.jpg`（00:08:35）。** 四类障碍的条目以屏幕为准。黄条停在 `robots.txt`（自愿遵守）。

一份研究 *Decline of consent*（Longpre+ 2024）检查了 C4、RefinedWeb、Dolma 等常见数据集里的 URL 所对应的 robots.txt 和 ToS，发现限制随时间在增加。课上放了三张图：上方两张是 robots.txt 限制的构成（Fully restricted、Pattern-based、Disallow private directories、Crawl delay、Sitemap provided、No robots.txt 等），能看到 2023–2024 年 ChatGPT、GPT-4、GPTBot、G-Ext 等时间点之后，限制明显抬头；最下面一张是按组织 / Agent 划分的 ToS 限制（No Crawling & AI、No AI、Non-Commercial Use 等），对数坐标，预测线伸到 2025。

![Decline of consent：robots.txt 与 ToS 限制随时间上升](../slides/13/13-00-11-32.webp)

**图：`13-00-11-32.jpg`（00:11:32）。** 三张图的图例、年份轴和 ChatGPT / GPT-4 / GPTBot 等标注以屏幕为准。不必读出每一根线的精确百分比，抓住「限制在 2023 年之后明显变严」即可。

爬虫如果表现不好，还会违反 ToS、无视 robots.txt、把对方服务器打满——既影响服务，也让网站付钱。课堂上贴了 2024 年 7 月 24 日的两则投诉：Kyle Wiens 问 Anthropic 是否真的需要在 24 小时内打他的服务器一百万次，而且是「既不付费拿内容，还把 devops 资源占满」；Eric Holscher 说 @readthedocs 也被同样锤过，并担心这种行为会让**所有** AI 爬虫被封，原因甚至还不是版权，而是滥用。屏幕把要考虑的因素写成：ToS、robots.txt、服务器负载（降低服务质量、让网站花钱）。这些还没算版权。

![爬虫不守规矩时，站点会公开投诉](../slides/13/13-00-11-42.webp)

**图：`13-00-11-42.jpg`（00:11:42）。** 两条帖子的原文以屏幕为准。日期都是 2024 年 7 月 24 日。

**影子图书馆**在技术上属于网页的一部分：Library Genesis（LibGen）、Z-Library、Anna's Archive、Sci-Hub。它们绕过版权和付费墙（例如 Elsevier），在多个国家被下令下架、起诉或屏蔽，但通常会换服务器继续。有人认为这是在让「本该免费」的知识自由可得；从法律角度看，这就是盗版和侵权。屏幕写：LibGen 约有 **400 万**本书（2019），Sci-Hub 约有 **8800 万**篇论文（2022）。

![影子图书馆：LibGen 约 400 万本书，Sci-Hub 约 8800 万篇论文](../slides/13/13-00-13-48.webp)

**图：`13-00-13-48.jpg`（00:13:48）。** 例子名单、法律定性以及 ~4M / ~88M 以屏幕为准。

小结：互联网很大，但技术上和法律上能用的数据都受很多限制。

## 3. 版权：几乎网上的一切都受保护，训练目前只在具体案件里被当成合理使用

「哪些数据能合法地用来训练？」先回到知识产权法的目标：激励知识产品的创造。类型包括版权、专利、商标、商业秘密。版权可追溯到 1709 年英国的《安妮法令》；美国最近的一次大修是 **1976 年版权法**。保护对象是「固定在任何有形表达介质上的原创作品」——包括尚未发明的介质，只要能被感知或借助机器再现。屏幕把这条定义整段用斜体标出。

几条课上强调的边界：

- 保护的是**表达**，不是思想（例如 quicksort 这个算法本身）；
- 汇编并不自动受保护（例如电话簿），除非选择或编排里有创造性；
- 1909 年的范围是「已出版」，1976 年扩成「已固定」；
- **登记不是获得保护的前提**（和专利不同），门槛极低：你的网站通常已经受版权保护；
- 但若要起诉侵权，需要先登记，费用屏幕写 **$65**；
- 课上采用的简化期限是 **75 年**，到期进入公有领域（莎士比亚、贝多芬、Project Gutenberg 的大部分）。

结论被写成一句硬话：*basically everything on the Internet are copyrighted.* 要用受版权保护的作品，只有两条路：**拿到许可**，或主张 **合理使用（fair use，第 107 条）**。

![版权登记 65 美元，课上说保护期 75 年](../slides/13/13-00-18-00.webp)

**图：`13-00-18-00.jpg`（00:18:00）。** 黄条是 *Lasts for 75 years...*，$65 和 75 年都以屏幕为准。这是课上的简化说法。

许可在合同法里本质上是「承诺不起诉」。Creative Commons 让受版权保护的作品可以免费传播，2001 年由 Lessig 和 Eldred 设立，用来在公有领域和传统版权之间搭桥；维基百科、Open Courseware、Khan Academy 以及 Flickr 上数以亿计的图片等都用它。模型开发者也会去买许可：课上举了 Google 与 Reddit、OpenAI 与 Shutterstock、OpenAI 与 Stack Exchange 的协议。

合理使用看四个因素（美国版权法第 107 条）：

1. 使用的目的和性质（教育优于商业，转化性优于复制性）；
2. 被使用作品的性质（事实性优于虚构，非创造性优于创造性）；
3. 使用部分的数量和实质性（片段优于整部）；
4. 对原作现有或潜在市场的影响。

例子：看完电影写一篇梗概；实现算法（思想）而不是抄代码（表达）；Google Books 索引并展示片段（Authors Guild v. Google，2002–2013，审了约 11 年）。版权不只是「有没有逐字记住」：情节和角色（例如哈利·波特）也可以受保护；戏仿通常更可能是合理使用。版权关心的是语义，也是经济。

![合理使用的四个因素，以及课上举的例子](../slides/13/13-00-23-42.webp)

**图：`13-00-23-42.jpg`（00:23:42）。** 四条因素的原文以屏幕为准。屏幕把第二条例子写成 *Reimplement an algorithm*。Google Books 和「版权不是逐字记忆」那几行在这帧里还略淡，口播和后续画面都讲到了。

落到语言模型上：复制数据（训练的第一步）本身就可能已经构成侵权，即使你后来什么也没做；训练应当是转化性的，靠近「巫师」这类一般观念，而不是「哈利·波特」这种具体表达；无论版权如何判决，模型都可能影响作家和艺术家的市场。即便有许可或合理使用，**服务条款还可能另加限制**：YouTube 的 ToS 禁止下载视频，哪怕视频本身是 CC 许可。

诉讼是这一块真正落地的地方：

- **《纽约时报》诉 OpenAI（2023）**：指控为了训练并复现纽时文章。
- **作者（Bartz、Graeber 等）诉 Anthropic（2024）**：指控盗版数百万本书并在原告作品上训练。2025 年即决判决：在原告作品上**训练是合理使用**，但**盗版副本本身不合法**（即使后来不拿去训练）。Anthropic 后来也买书扫描，这同样被当成合理使用，但已经太晚。结果：Anthropic 向作者支付 **$1.5B** 和解。口播折算大约 **每本 3000 美元**。
- **作者（Kadrey、Silverman 等）诉 Meta**：指控在原告的书上训练（Llama 论文里露出了线索）。2025 年即决判决：在该案情形下，在书上训练是合理使用；**种子下载书籍的指控仍未了结**。

小结：到上课时为止，**训练在具体案件里被认定为合理使用，但不能一般化**；盗版书籍则明确违法。这仍是非常活跃、还在演变的领域。屏幕两处都把 plaintiff's 拼成 *paintiff's*，按原告理解即可。

![诉讼：训练在具体案件里是合理使用，盗版不是；Anthropic 和解 15 亿美元](../slides/13/13-00-29-20.webp)

**图：`13-00-29-20.jpg`（00:29:20）。** 三条案件和 $1.5B 以屏幕为准。口播的「每本约 3000 美元」不在这页上。

## 4. Common Crawl：从活网页到 WARC / WET

Common Crawl 是 2007 年成立的非营利组织。屏幕给出的规模是：大约每月爬 **30–50 亿**页，累计已爬约 **3000 亿**页；Google 搜索索引「至少 **100 PB**」；**2026 年 4 月**这一爬是 **2.19 billion pages (372.2 TB)**。口播把单次爬说成「大约 20 亿页、372 TB」，以屏幕的 2.19B / 372.2 TB 为准。口播还算过：每月 3–5B 乘以年数到不了 300B，因为各次爬有重叠。

![Common Crawl 的统计：累计 3000 亿页，2026 年 4 月这一爬是 2.19B / 372.2 TB](../slides/13/13-00-33-22.webp)

**图：`13-00-33-22.jpg`（00:33:22）。** 非营利、2007、每月 3–5B、累计 300B、Google 至少 100 PB、April 2026 Crawl 2.19B / 372.2 TB，全部按屏幕。

爬取用的是 Apache Nutch。结构图很清楚：万维网把网页送给多线程下载器，下载器把「文本和元数据」写入存储，同时把发现的 URL 送回队列，再由调度器把 URL 派给下载器。策略上：从至少数亿的种子 URL 出发生成队列；弹出一个 URL、下载、把超链接加回队列。还有选择策略（下哪些页）、礼貌策略（遵守 robots.txt、不要压垮服务器）、重访策略（隔多久再看页面有没有变）；难点是 URL 动态、很多不同 URL 指向几乎同一内容。

![Apache Nutch 的爬取结构：调度器、队列、多线程下载器、存储](../slides/13/13-00-33-48.webp)

**图：`13-00-33-48.jpg`（00:33:48）。** 图上仍能看到 April 2026 Crawl 的 2.19B / 372.2 TB。框图以屏幕为准。种子「至少数亿」在这帧下沿还略淡，口播和后续条目都讲到了。

发布格式有两种：**WARC** 是原始 HTTP 响应（例如 HTML），**WET** 是已经转成文本的有损结果。HTML→文本本身会改变下游准确率。Li+ 2024 的对照表（屏幕上的 CORE / EXTENDED）是：

| Text Extraction | CORE | EXTENDED |
| --- | ---: | ---: |
| resiliparse | 24.1 | **13.4** |
| trafilatura | **24.5** | 12.5 |
| WET files | 20.7 | 12.2 |

也就是说，自己从 HTML 用 trafilatura / resiliparse 抽，比直接用 WET 更好；CORE 上 trafilatura 略高，EXTENDED 上 resiliparse 略高，WET 两项都最低。常用工具就是这两类。这些加工细节第 14 讲还会再讲。

![HTML 转文本会改变下游准确率：WET 明显更差](../slides/13/13-00-36-32.webp)

**图：`13-00-36-32.jpg`（00:36:32）。** 工具名单和 CORE / EXTENDED 三行数字以屏幕为准。加粗的是 trafilatura 的 24.5 与 resiliparse 的 13.4。下方维基百科一节刚刚出现，统计数字在下一帧。

## 5. 更专门的来源：维基百科、GitHub、arXiv

**维基百科**（2001 年创立）：到 **2026 年 5 月**，有 **6700 万**篇文章、覆盖 **361** 种语言版本（英、西、德、法最多）。范围上不收录原创观点、宣传和个人主页，条目要满足显著性（来自可靠来源的显著报道）。任何人都能编辑，破坏会被管理员回滚；少数维基人贡献了大部分编辑（屏幕举 Steven Pruitt，讲义写成 *Pruit*，**500 万**次编辑）。数据不必爬，官方每隔几周就有一次 dump。

![维基百科：2026 年 5 月 6700 万篇、361 种语言](../slides/13/13-00-36-48.webp)

**图：`13-00-36-48.jpg`（00:36:48）。** 创立年份、67 million / 361 language editions 以及「不含原创观点」以屏幕为准。Steven Pruitt 的 5M 次编辑在这帧下沿还略淡，稍后的画面和口播都给出了这个数字。

一个旁注是**数据投毒**（Carlini+ 2023，以及 Wallace+ 2020）：可以赶在定期 dump、恶意编辑被回滚之前注入内容，让模型把负面情感和某个触发短语（例如 iPhone）绑在一起。启示是：即便是高质量来源，也可能含有坏内容。本笔记只记录这条研究事实，不讨论如何实施。

**GitHub**（2008，2018 年被微软收购）：到 2026 年 5 月有 **4.20 亿+** 个仓库，其中 **2800 万**是公开的。代码不仅对编程任务有用，按课堂上的「民间说法」也对推理有帮助。每个仓库包含目录结构、提交历史、issue、PR、评论等，重复极多（复制的代码、fork）。通常只应在带宽松许可（MIT、Apache 等）的公开仓库上训练。仓库本身用 git 协议下载，不要去爬 GitHub 网站；元数据（issue、PR、评论）走 GitHub API，事件流的每小时快照在 GitHub Archive。

![维基百科的投毒旁注，以及 GitHub 的 4.20 亿 / 2800 万](../slides/13/13-00-40-22.webp)

**图：`13-00-40-22.jpg`（00:40:22）。** 投毒条目（Carlini+ 2023、Wallace+ 2020）和 GitHub「420M+ repositories (28M public)」以屏幕为准。讲义把 Steven Pruitt 写成 *Steven Pruit*。下面关于重复和宽松许可的条目在这帧里还略淡，口播补全了。

**Software Heritage**（2016 年成立的非营利组织）专注保存仓库本身而不是 issue / 评论，汇集 GitHub、GitLab、Bitbucket、PyPI 等。屏幕写：到 2026 年 5 月有 **28.8M** 个源文件。以屏幕为准。

**arXiv**（1991）：物理起家，后来扩展到数学、CS、统计等，约 **300 万**份投稿。提交含元数据、PDF、可选的 LaTeX 源；审核很轻，不是同行评审。作者可选保留全部权利或采用 CC（例如 CC-BY）；标题和摘要的元数据是宽松的 **CC0**。可以从 Amazon S3 批量下载，不必爬。

![Software Heritage 的 28.8M 个源文件，以及 arXiv 约 300 万份投稿](../slides/13/13-00-42-25.webp)

**图：`13-00-42-25.jpg`（00:42:25）。** Software Heritage 的定位和 28.8M、arXiv 的 1991、领域和 ~3M submissions 以屏幕为准。许可和 S3 批量下载在这帧下沿还略淡，口播都讲到了。

## 6. 从 BERT、WebText 到 C4、GPT-3 和 The Pile

早期现代 LM 的数据选择，其实是一部「怎么从乱网页里捞出能训的文本」的简史。

**BERT**（2018/2019）训在维基百科和书上，并且强调序列是**文档**而不是句子，这和 One Billion Word Benchmark（Chelba+ 2013，翻译语料里的句子）形成对照。书来自 **BooksCorpus**：从 Smashwords 上标价 $0 的自出版书里抓来，**7000** 本书、**9.85 亿**词；后来因为违反 Smashwords 服务条款被下架。Smashwords 本身（2008 年成立）到 2024 年有约 15 万作者、50 万本书。

**GPT-2 的 WebText**：Reddit 上 karma ≥ 3 的帖子外链所指向的页面，作为质量的代理；**800 万**页、**40GB** 文本。开源复现是 OpenWebTextCorpus：从 Reddit 提交数据里抽 URL，用 Facebook 的 fastText 过滤非英语，并去掉近重复。

**CCNet**（Facebook，2019）想自动从 Common Crawl 里造出又大又干净、尤其能服务低资源语言（例如乌尔都语）的预训练集。三步：按轻度归一化做段落去重；用 fastText 做语种识别，只留目标语言；用在维基百科上训的 KenLM 五元语法模型做质量过滤，留下「看起来像维基」的文档。他们用这套数据训 BERT，发现 CCNet（来自 Common Crawl）可以超过纯维基百科。CCNet 既指工具，也指论文发布的数据集。

**C4**（Colossal Clean Crawled Corpus，T5 论文的重要副产品，Raffel et al., 2019）：观察是 Common Crawl 里大部分并不是有用的自然语言。他们从 **2019 年 4 月**的一次快照出发（**1.4 万亿** token），用一套手工规则：只保留以标点结尾且不少于 5 个词的行；去掉不足 3 句的页面；去掉含任何「bad words」的页面；去掉含 `{`（不要代码）、`lorem ipsum`、`terms of use` 等的页面；再用 langdetect 只留英语概率 ≥ 0.99 的文本。最终是 **806 GB** 文本、**1560 亿** token。Dodge+ 2021 后来分析了 C4 里的域名分布（屏幕上出现了 `.com` / `.org` 等顶级域，以及 patents.google.com、en.wikipedia.org 等具体站点的条形图）。他们另外做了一个 WebText 风格的子集：用 12 次 dump，只保留 OpenWebText 那些外链，得到 **17 GB**——而 WebText 是 40 GB，说明 Common Crawl 本身并不完整。这个子集在 GLUE、SQuAD 等上有帮助。

![C4：从 1.4T token 滤到 806 GB / 1560 亿 token](../slides/13/13-00-51-32.webp)

**图：`13-00-51-32.jpg`（00:51:32）。** 起点 1.4T、五条手工规则、*End result: 806 GB of text (156 billion tokens)* 全部按屏幕。下方 *Analysis of C4 [Dodge+ 2021]* 的域名条形图在这帧里刚出现，左图（顶级域）比右图（具体站点）更清楚。

**GPT-3**（Brown+ 2020）的数据是加工过的 Common Crawl、扩展后的 WebText2、语焉不详的互联网书籍库 Books1 / Books2，再加维基百科，一共 **570 GB、4000 亿** token。Common Crawl 的加工是：训一个质量分类器，用来区分 {WebText, Wikipedia, Books1, Books2} 和其余部分，再做文档级的模糊去重（包括与 WebText 和基准的重叠）。

![GPT-3：570 GB、4000 亿 token](../slides/13/13-00-53-25.webp)

**图：`13-00-53-25.jpg`（00:53:25）。** 黄条是 *Result: 570 GB (400 billion tokens)*。上方还能看到 C4 的 WebText 风格子集：12 次 dump 得到 17 GB，对照 WebText 的 40 GB。

**The Pile**（EleutherAI，Gao+ 2020/2021）是对 GPT-3 不公开数据的反应，由大量志愿者在 Discord 上协作，策划了 **22** 个高质量域。屏幕上的合计行是 **The Pile：825.18 GiB**（有效大小 **1254.20 GiB**，平均文档 **5.91 KiB**），正文写 **825 GB of text (~275B tokens)**。Pile-CC 用 WARC + jusText 转文本（优于 WET）；PubMed Central 有约 **500 万**篇 NIH 资助、被要求公开的论文；arXiv 用 LaTeX；还有安然邮件：**15 万**用户里 **150** 位高管的 **50 万**封邮件，调查期间被公开。表的末几行还能读到 Ubuntu IRC、BookCorpus2、EuroParl、HackerNews、YoutubeSubtitles、PhilPapers、NIH ExPorter、Enron Emails 等分量。

![The Pile：825.18 GiB，约 2750 亿 token](../slides/13/13-00-55-00.webp)

**图：`13-00-55-00.jpg`（00:55:00）。** 合计行 825.18 GiB / 1254.20 GiB / 5.91 KiB，以及黄条 *825 GB of text (~275B tokens)* 以屏幕为准。下面 Pile-CC、PubMed、arXiv、Enron 的说明在这帧里还略淡，口播都讲到了。

**Project Gutenberg**（1971，Michael Hart）只收录已通过版权清理、多数已进入公有领域的书；2025 年约 **7.5 万**本，以英语为主。PG-19 是 2019 年之前的 Gutenberg 书。

**Books3**（Presser, 2020）来自影子图书馆 Bibliotik 的 **19.6 万**本书，含史蒂芬·金、闵锦兰、扎迪·史密斯等在版权期内的作品，后来因侵权诉讼被下架。口播明确说：现在不该再用 Books3。它出现在 The Pile 里，也进了后来的 LLaMA 数据，并给 Meta 带来不少麻烦；RedPajama 最初也含 Books3，后来被剔除。

![Project Gutenberg 约 7.5 万本，Books3 是 19.6 万本来自 Bibliotik 的书](../slides/13/13-00-56-12.webp)

**图：`13-00-56-12.jpg`（00:56:12）。** Gutenberg 的 1971、~75K、公有领域清理，以及 Books3 的 196K / Bibliotik 以屏幕为准。作者例子和「因侵权被下架」在这帧下沿还略淡，口播补全了。

**Stack Exchange** 从 2008 年的 Stack Overflow 扩到数学、文学等站点，用声望和徽章激励参与；问答格式接近指令微调 / 真实应用。数据有用户、投票、评论、徽章、标签等元数据，XML dump（已匿名，含元数据）在 Internet Archive。

## 7. 规模再往上：MassiveText、LLaMA、FineWeb、Dolma、DCLM、Nemotron

**MassiveText** 是 Gopher 的训练数据（Rae+ 2021；Gopher 后来被 Chinchilla 取代，模型也从未开源，但数据描述写得清楚）：MassiveWeb、C4，以及几乎没给细节的 Books、News、GitHub、Wikipedia。MassiveWeb 的过滤是：留英语、去重、处理训练–测试重叠；质量用手工规则而不是分类器（例如 80% 的词至少含一个字母）；毒性用 Google SafeSearch 而不是词表。结果是 **10.5 TB** 文本，但 Gopher 只训了其中 **3000 亿** token（约 **12%**）。

![Gopher 的 MassiveText：10.5 TB 文本，只训了 3000 亿 token（12%）](../slides/13/13-01-01-12.webp)

**图：`13-01-01-12.jpg`（01:01:12）。** MassiveWeb 的三条过滤和 *Result: 10.5 TB of text (though Gopher only trained on 300B tokens - 12%)* 以屏幕为准。下方已经开始出现 LLaMA 的配方，1.2T 的结果行在下一帧。

**LLaMA**（Touvron+ 2023）的配方：Common Crawl 经 CCNet 处理，并分类「是否被维基百科引用」；再加更多样的 C4；GitHub 只留宽松许可并加手工规则；维基百科是 2022 年 6–8 月、20 种语言、再手工过滤；Gutenberg 和来自 The Pile 的 Books3；arXiv 去掉注释、展开宏、去掉参考文献表；Stack Exchange 取最大的 28 个站点，回答按分数排序。一共 **1.2 万亿** token。Together 的 RedPajama v1 做了复现；Cerebras 的 SlimPajama 是对 RedPajama v1 做 MinHashLSH 去重后的 **6270 亿** token 子集。

![LLaMA：1.2T tokens，配方里含 Books3](../slides/13/13-01-01-22.webp)

**图：`13-01-01-22.jpg`（01:01:22）。** 黄条是 *Result: 1.2T tokens*。配方各条以屏幕为准。RedPajama / SlimPajama 627B 在这帧下沿还略淡，口播给出了 627B 这个数字。

**RefinedWeb**（Penedo+ 2023）的论点是「网页数据就够了」：用 trafilatura 从 WARC 抽正文，过滤跟 Gopher 规则，刻意避免基于模型的过滤以免引入偏见，再用 5-gram 上的 MinHash 做模糊去重。发布了 **6000 亿** token（总共有 **5 万亿**）。Hugging Face 的 **FineWeb** 从复现 RefinedWeb 出发又做了改进：95 次 Common Crawl dump，URL 过滤，语种识别（保留 p(en) > 0.65），Gopher / C4 / 更多手工规则，MinHash 去重，并匿名化电子邮件和公网 IP，最终 **15 万亿** token。

![FineWeb：15T tokens；RefinedWeb 发布了 5T 中的 600B](../slides/13/13-01-03-22.webp)

**图：`13-01-03-22.jpg`（01:03:22）。** 上沿是 RefinedWeb 的 *Released 600B (out of 5T) tokens*；黄条是 FineWeb 的 *Result: 15T tokens*。95 次 dump、p(en) > 0.65、PII 匿名化都以屏幕为准。下方 Dolma 表刚刚出现，规模在下一节。

**Dolma**（AI2，Soldaini+ 2024）把来源铺得更开：Reddit（Pushshift，2005–2023，提交和评论分开）、PeS2o（Semantic Scholar 上约 **4000 万**篇学术论文）、C4、Gutenberg、维基百科 / Wikibooks，以及后面会讲的 The Stack。Common Crawl 一侧用 fastText 做语种识别只留英语，质量过滤跟 Gopher / C4 规则、避免基于模型的过滤，毒性用规则加 Jigsaw 分类器，去重用 Bloom filter。结果：**3 万亿** token。

**DataComp-LM（DCLM）** 的目标是给数据加工算法提供一个标准池：先把 Common Crawl 加工成 **DCLM-pool（240 万亿** token），再用质量分类器滤成 DCLM-baseline。管道图上能看到启发式清洗、去重、基于模型的过滤等阶段（例如启发式一段标了 19.9%）。分类器的正例是各 **20 万**条：OpenHermes-2.5（大多是 GPT-4 生成的指令数据）和 Reddit 的 ELI5；负例是 RefinedWeb 里的 **20 万**条。结果 **3.8 万亿** token。他们训的是 fastText，并报告这套质量分类器优于其它过滤方法。

![Dolma 的 3T，以及 DCLM-pool 的 240T](../slides/13/13-01-05-22.webp)

**图：`13-01-05-22.jpg`（01:05:22）。** Dolma *Result: 3T tokens*；DCLM-pool **240T tokens**。下方管道图的百分比以屏幕为准。口播后来说「你愿意的话可以从 Common Crawl 拿到 200 万亿 / 240 万亿」，以屏幕 240T 为准。

**Nemotron-CC**（NVIDIA，Su et al., 2024）认为 FineWebEdu 和 DCLM 过滤太狠，去掉了 **90%** 的数据，需要「更多 token，但还要保住质量」（屏幕写成 *Need moar tokens*）。HTML→文本他们改用 **jusText** 而不是 trafilatura，因为能多留 token。做法是分类器集成：用 Nemotron-340B-instruct 按教育价值给 FineWeb 文档打分，再蒸馏成更快的模型，并加上 DCLM 分类器；再加合成改写——低质量数据让 LM 复述，高质量数据让 LM 生成任务（问答、抽取要点等）。结果：**6.3 万亿** token（高质量子集 **1.1 万亿**）。参照：Llama 3 训在 **15T**，Qwen3 训在 **36T**。口播说「6 万亿」，以屏幕 **6.3T** 为准。

![Nemotron-CC：6.3T（高质量子集 1.1T），对照 Llama 3 的 15T 与 Qwen3 的 36T](../slides/13/13-01-09-08.webp)

**图：`13-01-09-08.jpg`（01:09:08）。** 90%、jusText、6.3T / 1.1T、15T / 36T 全部按屏幕。对照表的具体分数在稍晚的画面里更完整。

随后出现的下游对照表（平均分）是：

| Dataset | ARC-E | ARC-C | H | W | RACE | PIQA | SIQA | CSQA | OBQA | MMLU | **Avg** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FineWebEdu-2 | 71.9 | 44.7 | 75.4 | 67.0 | 36.8 | 79.5 | 45.2 | 25.5 | 43.8 | 42.4 | **53.2** |
| FineWebEdu | 73.6 | 48.0 | 70.7 | 64.6 | **38.0** | 76.4 | 43.5 | 30.0 | 44.4 | 42.9 | **53.2** |
| DCLM | 74.7 | 47.0 | 76.3 | 69.1 | 36.5 | 79.7 | 45.6 | 44.1 | 44.0 | 53.4 | **57.0** |
| Nemotron-CC | 75.3 | 50.7 | 75.9 | 67.8 | 37.9 | **80.5** | 45.1 | 47.7 | 44.2 | 53.0 | **57.8** |
| Nemotron-CC-HQ | **78.8** | **52.9** | **76.6** | **69.4** | 36.4 | 80.1 | **46.6** | **55.8** | **45.4** | **59.0** | **60.1** |

高质量子集的平均分最高（60.1），完整的 6.3T 版本（57.8）也略高于 DCLM（57.0）。要注意这是课上这张表的数字，不能直接外推成「更多过滤一定更好」或「更少过滤一定更好」。

![Nemotron-CC-HQ 平均 60.1；The Stack 克隆了 1.37 亿个仓库](../slides/13/13-01-11-22.webp)

**图：`13-01-11-22.jpg`（01:11:22）。** 上表全部按屏幕（加粗格子也按屏幕）。下方 The Stack：从 GitHub Archive（2015–2022）取仓库名，`git clone` 了 **1.37 亿** 个仓库、**510 亿** 个文件（其中仅 **50 亿** 个是唯一的）。宽松许可和 3.1 TB 的结果行在这帧下沿还略淡，口播补全了。

**The Stack**（Kocetkov+ 2022）在克隆之后，用 go-license-detector 只保留 MIT、Apache 等宽松许可，并用 minhash 和 Jaccard 去掉近重复，得到 **3.1 TB** 代码。

**Stack v2**（Lozhkov+ 2024）把来源扩大：GitHub Archive 的 issue / 评论 / PR、Software Heritage 的仓库、从 PyPI / npm / devdocs.io 等爬来的文档；加工上删除二进制、恶意软件、机器人活动，做去重和 PII 脱敏，并对 PR 子采样；还把源码（尤其是 Nim 这类低资源语言）和共享的低层中间语言（LLVM）配对，并纳入 GSM8K、编程竞赛、StackOverflow、arXiv、维基百科、OpenWebMath 等已有集。PR 会被线性化成 token 序列，并补上 diff 周围的文件上下文。

## 8. 只使用宽松许可：CommonPile，以及本讲收束

回到本讲开头的法律问题：网上几乎一切都受版权保护，一部分带宽松许可，合理使用尚未被一般性地结案。于是有人问：**只靠宽松许可的数据，能不能训出好模型？**

**CommonPile** 收集了 **8 TB** 带宽松许可的数据。组成上能在条形图里看到 Stack V2、政府文本、维基、新闻、peS2o、PubMed、arXiv、Stack Exchange、GitHub Archive、Project Gutenberg、CC YouTube 等许多来源。细微之处包括：

- **许可洗白**：把受版权保护的作品重新用宽松许可分发，很难检测；
- **集合级许可**（例如 Dolma 的 ODC-By）并不自动覆盖每一条内容；
- **从训在未许可数据上的 LM 生成的合成数据，地位并不清楚**。

结果图比较了 Comma v0.1-1T、LLaMA、MPT、RPJ-INCITE、Qwen3 等。结论是：可以做得还不错，但没有更多 token 就很难竞争。

![CommonPile：8 TB 宽松许可数据，以及许可上的三点微妙之处](../slides/13/13-01-18-18.webp)

**图：`13-01-18-18.jpg`（01:18:18）。** *Collected 8TB dataset of permissively licensed data* 和三条 Subtleties 以屏幕为准。上下两张条形图的来源名和模型名以原图为准，不必把每根柱子的数值都读进正文。

本讲的五条小结是：

- 关键教训：**数据不会从天上掉下来。你得自己去弄。**
- 路径是：**活服务 → 原始数据 → 加工后的数据**（变换、过滤、去重）；
- 数据是让语言模型拉开差距的关键配料；
- 这里有法律和伦理问题（例如版权和隐私）；
- 这条管道里很多步骤仍是启发式的，改进空间很大。

![本讲收束：数据不会从天上掉下来](../slides/13/13-01-20-00.webp)

**图：`13-01-20-00.jpg`（01:20:00）。** Summary 的前两条已经完整显示；后三条在这帧里还略淡，口播按上面五条讲完。上方是本讲讲过的数据集函数清单，可当作目录。

## 工程经验

- **数据是最要紧的配方，也是最不公开的配方。** 开源权重模型可以公开架构甚至训练程序，却常常对数据只写一句「多种来源、做了清洗」。竞争和版权责任都在把细节往回收。要理解一个模型，不能只看参数量。
- **你训的不是「整个互联网」，而是爬虫实际拿得到、并且你敢用的那一层。** 动态应用、付费墙、robots.txt、Cloudflare、速率限制和 ToS 都会把活网页挡在外面；同意在 2023 年之后明显下降。爬虫若把对方服务器打满，站点会公开投诉，甚至连累所有 AI 爬虫被封。影子图书馆在技术上是网页的一部分，在法律上是盗版。
- **先把复制本身当成法律问题，而不只是「模型会不会背出来」。** 课上的几起案件里，训练在具体情形下被判合理使用，但盗版副本即使不拿去训练也不合法。Anthropic 买书扫描也被认定是合理使用，可和解已经发生（$1.5B，口播约合每本 3000 美元）。许可、合理使用和 ToS 是三条独立的约束，YouTube 上的 CC 视频仍可能不能下。
- **HTML→文本、规则过滤还是分类器过滤，会决定你最后剩多少、剩多好。** WET 在 Li+ 2024 的 CORE / EXTENDED 上都低于 trafilatura 和 resiliparse。C4 用规则把 1.4T 收到 156B；Gopher 规则加 SafeSearch 做出 10.5 TB，却只训了 12%；RefinedWeb / FineWeb 坚持规则以避免偏见，FineWeb 做到 15T；DCLM 改用质量分类器，从 240T 的池子收到 3.8T；Nemotron 觉得 90% 扔得太多，用分类器集成和合成改写做到 6.3T，高质量子集平均分 60.1。工具选择也算数：WET 不如自己从 WARC 抽，Nemotron 为了多留 token 还改用了 jusText。
- **「高质量来源」不是免疫的。** 维基百科可以在 dump 前被投毒；BooksCorpus 和 Books3 都会因为服务条款或版权被下架。LLaMA / RedPajama 里的 Books3 后来成了诉讼线索。用之前要看许可、来源和是否已被撤回。
- **只使用宽松许可是一条更干净但更难走的路。** CommonPile 的 8 TB 说明这条路走得通，但也暴露了许可洗白、集合级许可不覆盖个体、以及合成数据的上游许可并不清楚。想跟 15T / 36T 的模型竞争，token 量仍然是硬约束。
- **预训练、中期训练、后训练是同一条质量坡道。** OLMo 2 预训练已经是 3.90T，中期训练的高质量部分是 832.6B、数学混合只有 10.7B，后训练进 SFT 的只有约 93.9 万条。基座模型越来越不单独发布，你看到的往往已经是 instruct 模型。
- **公开数据集的「结果规模」和「实际拿去训的规模」不一定相同。** Gopher 有 10.5 TB 却只训 12%；RefinedWeb 有 5T 只发布 600B；Tülu 的 Count 可以到 2300 万，真正进 SFT / DPO 的是 93.9 万 / 42.5 万。看论文时要把这两件事分开。

## 数字核对与口播勘误

- Common Crawl：累计 **3000 亿**页；每月约 **30–50 亿**页（有重叠）；2026 年 4 月这一爬是 **2.19 亿页 / 372.2 TB**（口播「约 20 亿、372 TB」以屏幕为准）；Google 索引至少 **100 PB**。
- 维基百科（2026 年 5 月）：**6700 万**篇、**361** 种语言；Steven Pruitt **500 万**次编辑（屏幕写成 Pruit）。GitHub：**4.20 亿+** 仓库、**2800 万**公开。arXiv：约 **300 万**份投稿。Software Heritage：屏幕写 **28.8M** 个源文件。
- LibGen 约 400 万本书（2019），Sci-Hub 约 8800 万篇论文（2022）。版权登记 **$65**，课上说保护期 **75 年**。Anthropic 和解 **$1.5B**；口播约合每本 3000 美元。
- HTML→文本（Li+ 2024）：resiliparse 24.1 / 13.4，trafilatura 24.5 / 12.5，WET 20.7 / 12.2（CORE / EXTENDED）。
- WebText：800 万页、40GB。BooksCorpus：7000 本、9.85 亿词。C4：从 1.4T 滤到 **806 GB / 1560 亿** token；WebText 风格子集 17 GB（12 次 dump）。GPT-3：**570 GB / 4000 亿** token。The Pile：屏幕合计 **825.18 GiB**（有效大小 1254.20 GiB），正文写 825 GB / 约 2750 亿 token。Gutenberg（2025）约 7.5 万本。Books3：19.6 万本。
- MassiveText **10.5 TB**，Gopher 只训 **3000 亿** token（12%）。LLaMA **1.2T**；SlimPajama **627B**。RefinedWeb 发布 600B / 共 5T；FineWeb **15T**（p(en) > 0.65，95 次 dump）。Dolma **3T**。DCLM-pool **240T**，baseline **3.8T**。Nemotron-CC **6.3T**（高质量 1.1T）；口播「6 万亿」以屏幕为准。Llama 3 **15T**，Qwen3 **36T**。Nemotron-CC-HQ 平均分 **60.1**，Nemotron-CC **57.8**，DCLM **57.0**，FineWebEdu / FineWebEdu-2 **53.2**。The Stack：1.37 亿仓库、510 亿文件、50 亿唯一、3.1 TB。CommonPile：**8 TB**。
- OLMo 2 预训练合计 **3.90T** tokens（DCLM-Baseline 3.71T，StarCoder 83.0B）。中期训练高质量合计 **832.6B**，数学混合 **10.7B**。Tülu 3 后训练合计 **23,327,961 / 939,344 / 425,145**。

## 本讲未展开、下一讲会继续的内容

- HTML→文本工具的系统对比、过滤分类器、MinHash / LSH 去重、以及数据混合的算法，都在 **第 14 讲：Data II**。
- 维基百科投毒只作为「高质量来源也会被污染」的研究事实记下，不讨论实施方法。
- 各数据集论文里的完整配料表、域名单和每张下游表的全部格子，建议对照原论文；这里记录的是课上真正讲到或屏幕上出现的规模和结论。
- CommonPile 结果图里各模型、各任务的柱高以原图为准，课上的结论是「可以做得还不错，但没有更多 token 就很难竞争」。
