# 第 14 讲：Data II（过滤、去重、混合与合成数据）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键讲义画面、公式、对照表和曲线已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/14/` 下，正文用相对路径 `../slides/14/文件名.jpg`。本讲是 Percy 的可执行讲义（`lecture_14.py`，464 行）加课堂投影，正文只嵌入干净的讲义 / inspect / 图表画面，不嵌入讲台说话镜头。不要把 663 张 unique 抽帧全部塞进正文。数据从哪来、版权和公开数据集规模在第 13 讲；本讲专讲把原始转储变成可训练语料的算法，以及后训练里的合成数据。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 14: Data** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 24 分 46 秒**（Invidious `lengthSeconds=5086`；成片 `ffprobe` 时长 5085.889887 秒，按 5086 秒理解） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 27 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=5sxHosTLPF8 |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的可执行讲义 `lecture_14.py`（464 行）。笔记以课堂口播和屏幕为准，讲义仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕上几处排版按原样理解即可：SWE-Zero 标题写成 *SWE-Zero[Ludwig+ 2026]*（缺空格）；Simulated epoching 的第二条写成 *Instiantiation*（应为 Instantiation）。LSH 示例里，代码调用是 `get_prob_collision(sim=0.8, b=5, r=10)`，inspect 框里的 `prob_collision = 0.4333` 与这次调用一致，但框里同时显示的 `b = 3`、`r = 4` 是上一格（n=12 的分带演示）留下的变量，不要和 0.4333 混成一套超参。
- 上一讲把「数据从哪来」讲完；本讲进入数据流水线的算法部分，以及 mid-training / SFT 里的合成数据。作业 4 会用到这里的过滤、去重和混合。

## 1. 上一讲把数据接到手里，今天要把它做成训练语料

上一讲的路径是：直播服务（例如 GitHub）→ 转储 / 爬取（例如 GitHub Archive）→ 处理后的数据（例如 The Stack），还要考虑服务条款和版权（许可证或合理使用）。今天要做的是把已经拿到的原始材料，变成模型真正能吃的 token：

- 数据流水线：**transformation、filtering、deduplication、mixing**；
- Mid-training + SFT：**synthetic data**。

讲义开头的 Summary 先把今天的结论写在前面，后面再逐项展开：过滤是为「好数据长什么样」训一个分类器（语言识别、质量、毒性）；去重靠哈希才能在大规模上做模糊匹配；混合是先在小规模上试配比，再外推到最优配比和大规模；后训练数据看起来像评测，并大量使用合成数据。最后一句几乎是整讲的潜台词：**很多数据工作是领域相关的，必须去看例子。**

![本讲议程：流水线四步，再加上合成数据](../slides/14/14-00-01-00.webp)

**图：`14-00-01-00.jpg`（00:01:00）。** 标题 *Lecture 14: Data II*。上一讲两条和本讲两条以屏幕为准。下面的 `transformation()` / `filtering()` / `deduplication()` / `data_mixing()` 是讲义里对应的函数入口。

## 2. Transformation：原始数据并不是文本

原始数据不是现成的纯文本。它是 HTML、PDF（arXiv）、或者目录（代码仓库）。其中最主要、也最常被低估的一步是 **HTML → text**：去掉导航、广告这类 boilerplate，抽出正文。图片、表格怎么办？这一步本质上是有损的，因为必须把二维布局线性化成一条 token 流。

常用工具是规则系统：屏幕点名 **trafilatura、resiliparse、jusText、lynx** 等。课上强调：**准确率很要紧**，并再次引用 Li+ 2024（这张 CORE / EXTENDED 对照表第 13 讲已经出现过）。本讲屏幕上的数字（表格略偏浅，但仍可读，以这一帧为准）是：

| Text Extraction | CORE | EXTENDED |
| --- | ---: | ---: |
| resiliparse | **24.1** | **13.4** |
| trafilatura | **24.5** | 12.5 |
| WET files | 20.7 | 12.2 |

也就是说，Common Crawl 自带的 WET 文本并不是「已经处理好了」；换一个抽取器，下游质量会差出一截。

![HTML 转文本的工具，以及 Li+ 2024 的准确率对照](../slides/14/14-00-03-58.webp)

**图：`14-00-03-58.jpg`（00:03:58）。** 高亮是 *Accuracy matters: [Li+ 2024]*。三条工具和 CORE / EXTENDED 数字以屏幕为准。下方 FinePDFs 示意图刚露头，下一页展开。

PDF 是另一条更硬的路。课上举 **FinePDFs**（来源是 Common Crawl）：PDF 很大，很多在爬取时被截断，所以要 **再爬一遍被截断的 PDF**；再用 VLM 做 OCR（屏幕写 **RolmOCR**）或用 **Docling**，并且得把这些东西跑快。然后是大量清理和过滤。即便如此，**很多版式信息还是丢了**。屏幕上方那张图用红框写得很直白：*WHY PARSING IS HARD*——PDF 没有显式的语义结构（没有 `<p>`、`<h1>`），只有绝对位置和「画」的命令，阅读顺序并不保证，文本是碎的，布局只能从几何关系里猜。

![FinePDFs：再爬被截断的 PDF，并用 VLM / Docling 做 OCR](../slides/14/14-00-05-20.webp)

**图：`14-00-05-20.jpg`（00:05:20）。** 高亮是 OCR（RolmOCR）using a VLM or Docling。来源、再爬、清理和「版式信息缺失」四条以屏幕为准。红框 *WHY PARSING IS HARD* 的原文也以这一帧为准。

代码仓库同样不是「一个大文本文件」：目录结构、多文件依赖、测试和 README 都在，怎样线性化成预训练语料，本身就是一套领域相关的决定。课上把这一节当作过滤之前必须先付的学费：你后面所有的分类器和配比，都建立在这一步已经损失过一次的文本上。

## 3. Filtering：从「好数据长什么样」外推到整个原始池

过滤的算法积木被写成一句：**给定一些目标数据 T，和大量原始数据 R，从 R 里找出和 T 相似的子集 T'。** 屏幕上的韦恩图把这件事画得很清楚：T 是一块单独的小椭圆，R 是一大块，T' 落在 R 里面——你要的不是把 T 原样再吃一遍，而是在 R 里长出「更像 T」的新数据。

![过滤的基本图式：从原始池 R 里长出更像目标 T 的 T'](../slides/14/14-00-07-05.webp)

**图：`14-00-07-05.jpg`（00:07:05）。** 条目 *Given some **target data** T and lots of **raw data** R, find subset T' of R similar to T* 以屏幕为准。图中三块分别标 *Raw data R*、*More data T'*、*Target data T*。

三种典型应用是：语言识别（英语对其它语言）、质量过滤（高质量对低质量）、毒性过滤（非毒对有毒）。对过滤算法的两条要求几乎互相拉扯：

1. **要从目标数据上泛化**（希望 T 和 T' 不一样——否则你只是在复制种子集）；
2. **必须极快**（要在巨大的 R 上跑得动）。

课上点到数据选择的综述 Albalak+ 2024。一般框架仍是两步：先根据 R 和 T 估一个模型、得到打分函数，再按分数从 R 里保留例子。

![过滤的应用、两条 desiderata，以及「先打分再保留」的框架](../slides/14/14-00-09-02.webp)

**图：`14-00-09-02.jpg`（00:09:02）。** Applications、Desiderata、Albalak+ 2024 和 General framework 以屏幕为准。高亮是第一步：*Estimate some model based on R and T and derive a scoring function*。

分类器主要有两类：

- **生成式模型（KenLM）**：\(\mathrm{score}(x)=p_T(x)\)，看 x 在目标分布下有多像；
- **简单分类器（fastText）**：\(\mathrm{score}(x)=p(T\mid x)\)，直接预测「是不是目标类」。

使用时：保留 \(\mathrm{score}(x)\ge\) 阈值的例子，而且可以 **随机地（stochastically）** 按分数保留——不是一刀切的硬门槛。后面 GPT-3 会给出一个具体的随机保留公式。

要不要上「模型打分」的过滤？屏幕把阵营写得很清楚：有的工作 **故意不用** 模型过滤（C4、Gopher、RefinedWeb、FineWeb、Dolma）；有的用（GPT-3、LLaMA、DCLM），而且课上注明这正在 **成为常态**。

![KenLM / fastText 两种打分，以及要不要做模型过滤](../slides/14/14-00-11-42.webp)

**图：`14-00-11-42.jpg`（00:11:42）。** 第 81–87 行以屏幕为准。语言识别和 OpenMathText 的细项在下一帧完全展开。

### 3.1 语言识别：现成的 176 语分类器

目标很单纯：找出特定语言（例如英语）的文本。课上用的是现成的 **fastText language identification**：现成分类器，支持 **176** 种语言，训练数据来自多语言站点——Wikipedia、Tatoeba（翻译）和 SETimes（东南欧新闻）。Dolma 的具体门槛是：**保留 \(p(\text{English})\ge 0.5\) 的页面**（Soldaini+ 2024）。这是一条很工程的选择：阈值不是 0.9，而是 0.5，宁可多留一点交界样本。

### 3.2 OpenMathText：规则 + KenLM + fastText，1.4B 模型超过 20 倍数据

OpenMathText（Paster+ 2023）的目标是从 Common Crawl 里策展出大规模数学文本。屏幕上的配方是三层过滤叠在一起：

- 先用规则（例如是否含有 LaTeX 命令）；
- 再在 ProofPile 上训 KenLM，只保留 **perplexity < 15000** 的文档；
- 再训一个 fastText 分类器预测「是不是数学写作」，阈值是：**若判定为数学则 0.17，若判定为非数学则 0.8**（更严地丢掉不像数学的页面）。

结果：产出 **14.7B** tokens，用来训 **1.4B** 的模型，表现好过在 20 倍数据上训出来的模型。这是本讲最硬的一条「过滤能省数据」的证据。

![OpenMathText 的三层过滤，以及 GPT-3 的正负样本定义](../slides/14/14-00-14-28.webp)

**图：`14-00-14-28.jpg`（00:14:28）。** OpenMathText 五条（含 14.7B / 1.4B / 20x）以屏幕为准。下方 GPT-3 开始出现：正样本来自 {Wikipedia, WebText2, Books1, Books2}。

### 3.3 GPT-3、LLaMA、phi-1：三种「什么算高质量」的定义

**GPT-3**（Brown+ 2020，附录 A）把正样本定义为 Wikipedia、WebText2、Books1、Books2 的抽样，负样本是 Common Crawl 的抽样，然后用词特征训一个线性分类器。保留不是硬截断，而是按分数做随机保留。屏幕上的函数是：

```python
def keep_document(score: float) -> bool:
    return np.random.pareto(9) > 1 - score
```

分数越高，被 Pareto 噪声挡住的概率越低；低分文档偶尔也会漏进来。这就是前面说的「stochastically」。

**LLaMA / RedPajama**（Touvron+ 2023）换了一种正样本定义：不是「Wikipedia 里的页面」，而是 **被 Wikipedia 引用过的页面**。负样本仍是 Common Crawl。然后保留被分类器判为正的文档。种子集的构造，本身就在定义「高质量」。

**phi-1**（Gunasekar+ 2023）把哲学写得很极端：用真正高质量的数据（教科书）去训一个小模型（屏幕写 **1.5B**）。数据里既有 GPT-3.5（后来是 GPT-4）的合成数据，也有被过滤过的数据。具体做法：R 是 The Stack 的 Python 子集；用提示 *determine its educational value for a student whose goal is to learn basic coding concepts*，让 GPT-4 在 R 的 **100K** 子集上打正样本得到 T；再在 T 上、用预训练 codegen 模型的输出嵌入，训一个 **随机森林**；最后用这个分类器从 R 里挑正例。

HumanEval 上的对照以屏幕为准（注意：结果写的是 **1.3B** 模型，和上面「哲学」里的 1.5B 不是同一个数字，两处都按屏幕记录）：

- 在 The Stack 的 Python 子集上训 1.3B：96K step 之后 **12.19%**；
- 在过滤后的新子集上训 1.3B：只要 36K step 就到 **17.68%**——更好，而且步数更少。

![phi-1 的 HumanEval 对照，以及毒性、阈值随训练长度而变](../slides/14/14-00-17-55.webp)

**图：`14-00-17-55.jpg`（00:17:55）。** 12.19% / 17.68%、Dolma 毒性过滤用的 Jigsaw 2018，以及「没有单一最优阈值」三条，都以屏幕为准。高亮是：*If training for longer, want more (lower quality) data*。

### 3.4 毒性过滤，以及「阈值随规模而变」

Dolma 的毒性过滤（Soldaini+ 2024）用的是 2018 年的 **Jigsaw Toxic Comments**：项目目标是帮助人们在网上更好地讨论；数据是 Wikipedia talk 页上的评论，标注为 {toxic, severe_toxic, obscene, threat, insult, identity_hate}。

过滤没有「放之四海皆准」的最优阈值。屏幕写得很干脆：

- 若训练得更久，你想要 **更多、质量更低** 的数据；
- 若训练得更短，你想要 **更少、质量更高** 的数据。

后面那张图把这件事画成曲线：*Method comparison at d512 (157M), N=100 WARCs vs tokens (all-epoch markers) -- expWARC_natural*。横轴是训练 token 数（对数），纵轴是 eval/lm loss。图例里能稳定读出的包括：dclm（实线在过了约 1–2B 之后明显往上翘，像是开始过拟合）、dclm 1 epoch（tokens=97.6M，竖虚线）、high_quality、high_quality 1 epoch（tokens=413.7M）、llm_curated 及其 1 epoch（1.86B）、low_quality / med_quality 以及它们的 1-epoch 标记、nemotron_full / nemotron_qhigh、resiliparse（紫线，1 epoch 标记在 4.42B，更长时间尺度上还在缓慢下降）。课上要你带走的不是每一条图例的精确坐标，而是那条原则：**短训偏高质量，长训要把门槛放宽，否则高质量子集先被 epoch 光。**

![过滤的阈值是规模依赖的：短训吃精，长训吃更多](../slides/14/14-00-18-25.webp)

**图：`14-00-18-25.jpg`（00:18:25）。** 标题、轴和各条 1-epoch 标记以屏幕为准。蓝色 dclm 实线在右侧上翘，是「高质量子集被反复 epoch」的直观例子。

过滤一节的收束就两句：**过滤对做出好模型至关重要**；配方是先定义目标数据（好数据长什么样），再外推到原始数据。

## 4. Deduplication：比较是平方级的，必须靠哈希做成线性

重复有两种。**精确重复**：镜像站、GitHub fork（屏幕链到 Gutenberg mirrors）。**近重复**：文本只差几个 token。近重复的例子包括：服务条款和许可证（MIT license 几乎到处都是）、套模板的公式化写作，以及复制粘贴时的微小格式差异。

C4 里有一段产品描述被重复了 **61,036** 次。屏幕把原文整段放出来（语法并不好，按原样记录）：*by combining fantastic ideas, interesting arrangements, and follow the current trends in the field of that make you more inspired and give artistic touches. We'd be honored if you can apply some or all of these design in your wedding. believe me, brilliant ideas would be perfect if it can be applied in real and make the people around you amazed!* 上面的对照表还展示了近重复的另一类样子：同一段度假机票文案，只是把国家、日期和目的地换掉（Canada / Switzerland 对 USA / Croatia）。

去重为什么值得做？Lee+ 2021（*Deduplicating Training Data Makes Language Models Better*）给了两条：训练更高效（token 更少）；避免记忆（有助于缓解版权和隐私问题）。

![C4 里重复 61,036 次的产品描述，以及去重的两条好处](../slides/14/14-00-26-58.webp)

**图：`14-00-26-58.jpg`（00:26:58）。** 61,036 次和 Lee+ 2021 两条以屏幕为准。上方表格是格式略有差异的近重复机票文案，以原图为准。

去重的设计空间有三问：

1. **什么算一条 item**（句子、段落、文档）？
2. **怎样算匹配**（精确匹配、是否共享子项、共享子项的比例）？
3. **匹配之后怎么办**（全删，还是只留一条）？

关键困难是：去重本质上是 item 和 item 比，朴素算法是平方级的，大规模上必须要 **线性时间** 的算法。

![去重的三问，以及必须线性时间](../slides/14/14-00-28-42.webp)

**图：`14-00-28-42.jpg`（00:28:42）。** Design space 三条和 Key challenge 两条以屏幕为准。下面进入 `hash_functions()`。

### 4.1 哈希：用 MurmurHash，不追求密码学级抗碰撞

哈希函数 \(h\) 把 item 映射到一个（短得多的）哈希值。不同 item 映到同一值叫碰撞。效率和抗碰撞是一对权衡：SHA-256 这类密码学哈希抗碰撞、慢（比特币在用）；DJB2、**MurmurHash**、CityHash 不保证抗碰撞，但快，哈希表在用。本讲用的是 MurmurHash，屏幕上的一行是 `h = mmh3.hash("hello")`。去重要的不是「绝对不会撞」，而是「足够快、在语料规模上误撞可接受」。

![SHA-256 对 MurmurHash，以及精确去重的三条设定](../slides/14/14-00-29-48.webp)

**图：`14-00-29-48.jpg`（00:29:48）。** 两类哈希和 *We will use MurmurHash* 以屏幕为准。下方精确去重的 Simple example：item 是字符串，匹配是精确匹配，动作是只留一条。

### 4.2 精确去重，以及 C4 的「三句跨度」

讲义里的小例子把字符串 `["Hello!", "hello", "hello there", "hello", "hi", "bye"]` 按 `mmh3.hash` 排序再 `groupby`，每个哈希桶只留一条。优点是语义清楚、精度高，并且按 MapReduce 的方式写，容易并行、容易规模化；缺点是 **去不掉近重复**——`Hello!` 和 `hello` 仍然会被当成两条。

**C4**（Raffel+ 2019）把 item 从「整篇文档」改成了 **三句跨度（3-sentence spans）**，匹配仍是精确匹配，动作仍是只留一条。警告写在屏幕上：当一段三句跨度从文档中间被删掉，**留下来的文档可能不再连贯**。去重不是没有副作用的。

![精确去重的小例子，以及 C4 按三句跨度去重的警告](../slides/14/14-00-30-58.webp)

**图：`14-00-30-58.jpg`（00:30:58）。** inspect 框里是去重前后的条目。C4 的三条设定和连贯性警告以屏幕为准。

### 4.3 Jaccard 与 MinHash：让碰撞概率等于相似度

要做近重复，先要有相似度。**Jaccard 相似度**定义为 \(\mathrm{Jaccard}(A,B)=|A\cap B|/|A\cup B|\)。屏幕上的例子：\(A=\{``1",``2",``3",``4"\}\)，\(B=\{``1",``2",``3",``5"\}\)，交集 3、并集 5，inspect 框给出 **jaccard = 0.6**。两个文档被定义为近重复，当且仅当它们的 Jaccard **≥ 阈值**。算法挑战仍是：要在 **线性时间** 里找出这些近重复。

**MinHash** 的关键性质是：构造一个随机哈希 \(h\)，使得

\[\Pr[h(A)=h(B)]=\mathrm{Jaccard}(A,B).\]

平常你希望不同 item 映到不同哈希；这里正好相反——你希望碰撞概率跟着相似度走。实现上，课上写的是 `return min(mmh3.hash(x, seed) for x in S)`：一个 seed 对应一次随机排列，集合的 MinHash 就是这个排列下的最小元素。

![Jaccard = 0.6 的例子，以及 MinHash 的定义](../slides/14/14-00-32-42.webp)

**图：`14-00-32-42.jpg`（00:32:42）。** inspect 框里的 0.6、近重复定义，以及高亮的 MinHash 公式以屏幕为准。

特征矩阵把这件事说成「谁先出现」。屏幕上的例子：

| item | A | B |
| --- | --- | --- |
| 1 | 1 | 1 |
| 2 | 1 | 1 |
| 3 | 1 | 1 |
| 4 | 1 | 0 |
| 5 | 0 | 1 |

随机哈希诱导元素上的一个排列。看 A 里谁第一、B 里谁第一：每个元素当第一的概率相同。若第一是 1、2 或 3，则 A、B 的第一相同（碰撞，对应交集）；若第一是 4 或 5，则不同（对应对称差）。于是 \(\Pr[\text{第一相同}]=3/5=0.6\)，正好是 Jaccard。讲义用 n=100 个随机哈希去估，断言估计值和真实 Jaccard 的差小于 0.01。

![MinHash 的特征矩阵：碰撞概率就是 Jaccard](../slides/14/14-00-35-00.webp)

**图：`14-00-35-00.jpg`（00:35:00）。** 特征矩阵和「看谁先出现」以屏幕为准。右上 inspect 框里仍是前面的 jaccard=0.6。

但只有一个 MinHash，碰撞还不能告诉你「Jaccard 是否已经超过阈值」——平均上更相似的会更常撞，但噪声很大。

### 4.4 LSH：用 b 个带、每带 r 个哈希，把阈值削锋利

Locality sensitive hashing（LSH，课上链到 Ullman 的书章节）要的是：让 A 和 B **在 Jaccard 超过阈值时发生碰撞**。做法是用 n 个哈希，拆成 **b 个 band、每个 band 里 r 个哈希**（\(n=b\cdot r\)）。屏幕上的小例子是 n=12、b=3、r=4：

`h1 h2 h3 h4 | h5 h6 h7 h8 | h9 h10 h11 h12`

关键规则：A 和 B 算碰撞，当且仅当 **存在某一个 band，它里面的全部哈希都相同**。这种「带内全同（and）、带间任一（or）」的结构，会把碰撞概率曲线在阈值附近削陡。

给定 Jaccard 相似度 \(s\)，碰撞概率是：

\[
p_{\mathrm{match}}=s^{r},\qquad p_{\mathrm{collision}}=1-(1-p_{\mathrm{match}})^{b}.
\]

屏幕上的函数 `get_prob_collision(sim, b, r)` 就是这两行。

![LSH：n 个哈希拆成 b 个带、每带 r 个](../slides/14/14-00-41-00.webp)

**图：`14-00-41-00.jpg`（00:41:00）。** n=12、b=3、r=4 和「某个 band 的全部哈希都相同才算撞」以屏幕为准。下面的概率函数在这一帧还偏浅，完整公式和下一个例子见后两帧。

示例调用是 `get_prob_collision(sim=0.8, b=5, r=10)`。inspect 框给出 **prob_collision = 0.4333**，和这次调用一致（\(0.8^{10}\approx 0.107\)，再套 \(1-(1-p)^{5}\)）。框里同时出现的 b=3、r=4 是上一格分带演示留下的变量，不要用来解释这个 0.4333。图上是一条随相似度升高、在约 0.5 附近变陡的 S 形碰撞概率曲线。

![LSH 的 S 形曲线：相似度假过阈值之后，碰撞概率迅速升到接近 1](../slides/14/14-00-42-50.webp)

**图：`14-00-42-50.jpg`（00:42:50）。** 代码示例、inspect 里的 0.4333，以及粉红 S 曲线以屏幕为准。增大 r 会把阈值削得更锋、曲线右移（更难匹配）；增大 b 会把曲线左移（更容易匹配）。

Lee+ 2021 的实际设定是：**n = 9000，b = 20，r = 450**。相位跃迁发生在

\[\mathrm{threshold}=(1/b)^{1/r}.\]

在这个阈值上，单个 band 匹配的概率正好是 \(1/b\)，于是 A、B 碰撞的概率是 \(1-(1-1/b)^{b}\)，这是一个接近 **\(1-1/e\)** 的常数。也就是说，你先选定「希望在多高的 Jaccard 上开始撞」，再解出 b、r，而不是在平方级比较里硬扫。

![Lee+ 2021 的设定：n=9000，b=20，r=450](../slides/14/14-00-47-32.webp)

**图：`14-00-47-32.jpg`（00:47:32）。** 上方是不同 (b, r) 下的碰撞概率曲线。Example setting 和 \(\mathrm{threshold}=(1/b)^{1/r}\)、\(p_{\mathrm{match}}=1/b\) 以屏幕为准。再下一行 \(p_{\mathrm{collision}}=1-(1-1/b)^{b}\approx 1-1/e\) 在这一帧偏浅，公式以讲义和口播为准。

## 5. Mixing：小规模上估配比，但要小心「高质量被 epoch 穿」

语言模型总是在多种数据源上训。课上先打开 Marin 的 token viewer：屏幕上的 **Marin Dataset Catalog** 写着 **18,085.1B tokens across 107 datasets**。左侧按类是 web、multilingual、code、math、specialized；右侧 Data Provenance 是 Organic **58.3%**（指针处的 tooltip 写 `tokens_b=10,538.84043`，约 10,538.8B，占 18,085.1B 的 58.3%）、Machine Translated **12.9%**、Synthetic **28.8%**。合成数据在「预训练配比」里已经不是边角。

![Marin 数据集目录：1.8 万 B tokens、107 个数据集](../slides/14/14-00-50-00.webp)

**图：`14-00-50-00.jpg`（00:50:00）。** 标题 *Marin Dataset Catalog*，18,085.1B / 107 datasets，以及 58.3% / 12.9% / 28.8% 以屏幕为准。这是课上打开的 Hugging Face Space 页面，不是讲台投影。

关键问题是：在这些来源上，应该用什么样的分布 \(p(s)\)？屏幕给的一个例子是 `sources = {"Wikipedia", "CC", "GitHub"}`，`p = {Wikipedia: 0.3, CC: 0.5, GitHub: 0.2}`。三条基线是：

- **Vibes**：凭直觉手动设 \(p(s)\)（相当常见）；
- **Uniform**：均匀抽，\(p(s)\propto 1\)；
- **Proportional**：按该源的 token 数抽，\(p(s)\propto \mathrm{num\_tokens}(s)\)。

直觉上应该上权高质量来源，但有两件麻烦事：一是还要保证多样性（文学、代码、论文并不好直接比质量）；二是每个源是有限的，**给小源的权重太大，就得在它上面反复 epoch**。

![三种混合基线：凭感觉、均匀、按 token 数正比](../slides/14/14-00-52-25.webp)

**图：`14-00-52-25.jpg`（00:52:25）。** 例子里的 0.3 / 0.5 / 0.2 和三条 Baselines 以屏幕为准。

课上用一个极简数字把第二点说透。低质量源有 **10T** tokens（abundance），高质量源只有 **10B**（scarce）；若天真地各取 \(p=0.5\)，再训 **1T** tokens，则

\[
\text{low\_num\_epochs}=0.05,\qquad \text{high\_num\_epochs}=50.
\]

屏幕写：**50x epochs on high quality data...can lead to overfitting!** inspect 框里的 0.05 和 50 就是这两行。

**UniMax**（Chung+ 2023）最初是为多语言模型平衡不同语言。此前常见的是均匀和正比之间的插值：\(p(s)\propto \mathrm{num\_tokens}(s)^{\alpha}\)，\(\alpha\in[0,1]\)。UniMax 的想法是：近似均匀地抽各源，但对任一源的 epoch 数加一个硬上限 **C**，要求 \(p(s)\cdot\mathrm{num\_training\_tokens}\le C\)。

![高质量源被 epoch 50 次，以及 UniMax 的 epoch 上限](../slides/14/14-00-58-32.webp)

**图：`14-00-58-32.jpg`（00:58:32）。** inspect 框里 low=0.05、high=50；UniMax 的设定和 \(p(s)\cdot\mathrm{num\_training\_tokens}\le C\) 以屏幕为准。下方开始出现 Regression-based mixing。

### 5.1 回归式混合：在小规模上拟合「配比 → 损失」

回归式混合（屏幕同时引用 Liu+ 2024 和 Chen+ 2026）把配比选择做成和缩放律类似的事：先定义配比上的分布（例如 Dirichlet），再选回归方法（线性、梯度提升树），目标则来自下游评测——屏幕特别写了 *careful not to overfit!*——还要面对小规模和大规模之间的落差（成本和精度的权衡）。

屏幕上的流程图是：① 在小规模代理模型上试许多配比；② 用配比当特征拟合回归；③ 模拟新配比并预测目标；④ 在预测最好的配比上训大规模模型。能读清的一组数字是：

| Hacker News | Github | Philpapers | Target |
| ---: | ---: | ---: | ---: |
| 9.5% | 35.9% | 54.6% | 5.46 |
| 87.7% | 12.0% | 0.3% | 5.57 |
| 24.4% | 1.4% | 74.2% | 6.07 |
| **22.8%** | **67.0%** | **10.2%** | **5.34**（Predicted Best Target，Lowest） |

最后一行是 *Simulated Best Data Mixture*。底部还列了一排方法名：RegMix（Liu et al., 2025a）、DML、AutoScale、BiMix、ADMIRE-BayesOpt（Chen et al., 2025b）、CLIMB、OlmBase 等。两个希望写在屏幕上：回归在最优点附近够准；小规模上的最优配比能迁移到大规模。两个希望旁边都打了祈祷的表情。

![回归式混合：小规模试配比，再在预测最好的配比上训大模型](../slides/14/14-01-02-22.webp)

**图：`14-01-02-22.jpg`（01:02:22）。** 第 ③、④ 步、Hacker News / Github / Philpapers 的配比和 5.34，以及 Dirichlet 那条，都以屏幕为准。

### 5.2 规模依赖：用「模拟 epoch」让小规模看起来像大规模

这两个希望至少碰到一个规模依赖效应。若在 **小模型、低 token 数** 上把质量权重大幅抬高，例如 \(p=\{\text{low}:0.1,\ \text{high}:0.9\}\)，短期看起来会很好；但若把同一配比拿到大模型、更多 token 上，高质量的那 10B 会被反复 epoch，再次过拟合。

**Simulated epoching**（Held+ 2025）的一般思想，课上说正是本课程反复出现的主题：**让小规模看起来像大规模。** 具体做法是按比例缩小所有源。屏幕上的代码是：`small_run_tokens = billion(10)`（10B），`large_run_tokens = trillion(1)`（1T），`ratio = small_run_tokens / large_run_tokens`。inspect 框给出 **ratio = 0.01**，以及缩小后的源大小：low **100,000,000,000**（100B）、high **100,000,000**（100M）——正好是原来的 10T 和 10B 各乘 0.01。在这个被缩小的混合物里，那些「会过度 epoch」的配比在小规模上就会表现变差，于是最优点会被推向更均衡的方向。屏幕给的一个更均衡例子是 \(p=\{\text{low}:0.7,\ \text{high}:0.3\}\)。

注意：同一 inspect 框里仍显示着 earlier 的 `low_num_epochs = 0.05`、`high_num_epochs = 50`，那是 0.5/0.5、训 1T 的那一格留下的结果，不要当成 0.1/0.9 或缩小之后的 epoch 数。

![模拟 epoch：把所有源按 0.01 缩小，让小规模暴露过拟合](../slides/14/14-01-08-52.webp)

**图：`14-01-08-52.jpg`（01:08:52）。** Held+ 2025、ratio=0.01，以及缩小后的 100B / 100M 以屏幕为准。0.05 / 50 是前面那组计算的残留，已在正文说明。下方 Summary 三条也开始出现。

混合一节的收束：问题是如何给 Wikipedia、通用、代码等源加权；回归式混合是在小规模上估计「配比 → 损失」再优化（类似缩放律）；必须单独考虑 epoch 和过拟合，解法是 **加上限（UniMax 的 cap）或做模拟 epoch**。

## 6. 后训练数据：环境 + 任务 + 教师模型，以及合成轨迹

后训练数据的配方被写成三步：① 定义一组环境；② 定义一组任务 / 提示；③ 从强模型（教师）收集回复。数据长得像评测，合成是常态。

### 6.1 OpenThoughts：1.2M 条，教师不一定是最强的那个

**OpenThoughts**（Guha+ 2025）：用 **QwQ-32B** 当教师，做出 **1.2M** 条例子。问题来自 **27** 个人工和合成来源（例如 StackExchange、NuminaMath、Chemistry）。屏幕上的来源清单很长，能稳定读出的包括：StackExchange CodeGolf **85.9K**、OpenCodeReasoning **459K**（文案写包含 735,255 条 Python 样本、28,319 个不重复竞赛题）、dolphin-coder **101K**、CodeFeedback-Filtered-Instruction **150K**、KodCode-V1 **384K**、glaive-code-assistant-v3 **946K**、StackExchange CodeReview **183K** 等。不必把每一条来源都背下来，关键是：种子问题本身就高度合成、而且来源很杂。

课上强调的四条发现以屏幕为准：

- 每个提示采 **多个（16 个）** 回复是有帮助的；
- **更强的模型不一定是更好的教师**：QwQ-32B 当教师，好过 DeepSeek-R1；
- **答案过滤没有帮助**；
- **更小、更高质量的来源**（例如 OpenMath-2-Math）好过又大又杂的来源。

流水线图把 1.2M 是怎么来的画出来了：先 Filter Questions，再 Deduplicate Questions，再 Randomly Sample Questions（图上采样后大约 Science 6k、Code 16k、Math 53k，合计 **75k**），然后 Generate Multiple Answers **×16**，得到 Final **1.2M**（75k × 16 = 1.2M）。

![OpenThoughts：1.2M 条，教师是 QwQ-32B](../slides/14/14-01-15-10.webp)

**图：`14-01-15-10.jpg`（01:15:10）。** 后训练三步配方和 *1.2M examples using QwQ-32B as a teacher* 以屏幕为准。27 个来源的细目在下一页的清单里。

![OpenThoughts 的四条发现，以及 ×16 得到 1.2M 的流水线](../slides/14/14-01-17-42.webp)

**图：`14-01-17-42.jpg`（01:17:42）。** 四条发现和流水线图以屏幕为准。采样后合计约 75k 再乘 16，对应最终 1.2M。

### 6.2 SWE-smith、SWE-Zero、SWE-rebench：环境很痛，还要防 git hacking

写代码智能体的数据，比数学题难在「环境」。**SWE-smith**（Yang+ 2025）的想法是：给定一个真实仓库，用 LM 生成任务（用 LM 引入 bug）。屏幕上的流水线是 Real Repositories → Environment Creation（SWE-agent 尝试安装并跑测试，Developer 据此写 Dockerfile）→ Task Gen. Strategies（Procedural Modification、LM Generated、Combine Bugs、PR Mirroring）→ New Task Instances。数字以屏幕为准：**128 个 GitHub 仓库产生 50K 个任务。**

![SWE-smith：128 个仓库做出 50K 个任务](../slides/14/14-01-19-18.webp)

**图：`14-01-19-18.jpg`（01:19:18）。** 128 / 50K 和上方流程图以屏幕为准。下方 SWE-Zero 开始出现，对照表在下一帧完全展开。

**SWE-Zero**（Ludwig+ 2026）指出：SWE 任务有很重的依赖（不像数学或编程竞赛）；要搭几千个 Docker 镜像是基础设施噩梦。但他们观察到：**强模型在很多任务上，没有执行反馈也能做对。** 屏幕上的对照表把「关执行 / 开执行」并排写出（以屏幕为准）：

| Model | Execution | SWE-bench (V) | SWE-bench (M) |
| --- | :---: | ---: | ---: |
| MiniMax-M2.5 | × / ✓ | 69.5 / **80.2** | 57.2 / **74.1** |
| Qwen3-Coder-Next | × / ✓ | 56.9 / **71.3** | 50.7 / **64.3** |
| Qwen3-Coder-480B-A35B-Instruct | × / ✓ | 59.4 / 69.6 | 44.3 / 54.7 |
| SWE-HERO-32B (Ours) | × / ✓ | 57.7 / 62.2 | 42.2 / 44.1 |

有执行当然更好，但「关掉执行」也已经不低。课上的解释是：强模型内部已经有代码语义的 **「world model」**。SWE-Zero 于是做出 **300K** 条不要求仓库级执行的智能体轨迹，来自 **150K** 个 GitHub PR；脚手架是 OpenHands，并且 **删掉未来的 git commit，以防止智能体「git hacking」**。这一条和下一讲 Agent RL 里模型靠 `git remote add` 把标准答案取回来，是同一类漏洞。他们还另做了需要执行反馈的 **SWE-Hero：13K** 条轨迹，并从 Qwen3-Coder-480B 蒸馏、再尝试执行来过滤。

![SWE-Zero：不强依赖执行，并主动防 git hacking](../slides/14/14-01-20-38.webp)

**图：`14-01-20-38.jpg`（01:20:38）。** 对照表、300K / 150K，以及 *remove future git commits to prevent "git hacking"* 以屏幕为准。

**SWE-rebench**（Badertdinov+ 2025）：从 **3.4K** 个 GitHub 仓库做出 **21K** 个可交互的 Python SWE 任务；PR 来自 GitHub 和 GitHub Archive，共 **450K**；用 **Qwen 2.5-72B-Instruct** 安装依赖并评估 PR 质量。图上还能读到若干点位，例如 SWE-Zero-7B **46.8%**（旁注 +5.9）、FrogMini-14B 45.3%、Kimi-Dev 48.6%、SWE-Logo-8B 42.2% 等，以原图为准。流水线最后一格写 *Final Dataset 21,000+ samples collected*。

再往上扩，是 **SWE-ZERO-12M-trajectories**：把 SWE-Zero 扩到 **12M** 条智能体轨迹；用的是 SWE-rebench-v2 的任务（**32K** 可执行 + **120K** 不可执行）；跑的是很小的 **mini-coder-1.7b**（屏幕写 *very small model, 50.4 pass@100*）和 mini-swe-agent 脚手架。要点是：轨迹规模可以靠弱模型 × 大量任务堆起来，不一定每条都来自最强的教师。

![SWE-rebench 的 21K 任务，以及 12M 轨迹所用的小模型](../slides/14/14-01-22-50.webp)

**图：`14-01-22-50.jpg`（01:22:50）。** 上方是 SWE-rebench 的收集流程（GitHub + GHArchive → 校验安装和测试 → LLM 标注，最终 21,000+）。SWE-ZERO-12M 的 12M / 32K+120K / mini-coder-1.7b **50.4 pass@100** 以屏幕为准。

后训练数据的收束：生成提示可以是全合成、半合成（真实环境 + 合成任务）或真实的（GitHub PR）；回复来自「会教」的强模型——但不一定是最强的那个；代码环境很痛，执行依赖要认真搭，也要把 git 这类可黑客通道堵上。

## 7. 本讲收束

讲义最后回到开头的 Summary，五条加一条「看例子」：

- **Filtering**：为「好数据长什么样」训分类器（语言识别、质量、毒性）；
- **Deduplication**：哈希才能在大规模上做模糊匹配；
- **Mixing**：先在小规模上试配比，再外推到最优配比和大规模；
- 应用就是上面这三类过滤；
- **Post-training data**：看起来像评测，使用合成数据；
- 很多数据工作是领域相关的，必须去看例子。

![本讲收束：过滤、去重、混合，以及看起来像评测的合成数据](../slides/14/14-01-24-10.webp)

**图：`14-01-24-10.jpg`（01:24:10）。** Summary 以屏幕为准。最后一条 *A lot of data work is domain-specific, looking at examples, etc.* 在这一帧偏浅，口播和讲义开头已经给出全文。

## 工程经验

- **先把 HTML / PDF 抽对，再谈过滤。** WET 不是免费的正确答案；Li+ 2024 里 trafilatura / resiliparse 的 CORE 分（24.5 / 24.1）明显高于 WET（20.7）。PDF 更糟：没有标签、阅读顺序不保证，FinePDFs 甚至要再爬被截断的文件，用 VLM OCR 或 Docling 硬转，版式信息仍会丢。后面所有分类器都建立在这一步已经有损的文本上。
- **先定义 T（好数据长什么样），再外推到 R，而且 T 和 T' 应该不一样。** 否则你只是在复制种子集。打分可以是 KenLM 的 \(p_T(x)\)，也可以是 fastText 的 \(p(T\mid x)\)；保留可以按分数随机做，不必一刀切。GPT-3 的 `pareto(9) > 1 - score` 就是这种随机保留。
- **「高质量」的定义本身就是超参。** GPT-3 用 Wikipedia / 书当正样本；LLaMA 用「被 Wikipedia 引用过的页面」；phi-1 用「对学生是否有教学价值」让 GPT-4 标 100K 条再训随机森林。同样是从 Common Crawl 里挑，种子集一变，留下的分布就变。
- **没有单一最优过滤阈值：短训吃精，长训吃更多、更粗的数据。** 高质量子集先被 epoch 光，曲线就会像屏幕上 dclm 那样在 1–2B 之后往上翘。OpenMathText 用规则 + KenLM（ppl < 15000）+ 不对称 fastText 阈值（0.17 / 0.8）从 CC 里拿出 14.7B，1.4B 模型超过 20 倍数据；phi-1 过滤后 36K step 的 17.68% 超过未过滤 96K step 的 12.19%。过滤是在省 token，不是在摆样子。
- **模型过滤正在成为常态，但不是唯一正确的宗教。** C4 / Gopher / RefinedWeb / FineWeb / Dolma 故意不用；GPT-3 / LLaMA / DCLM 在用。无论选哪边，分类器必须跑得过整个 R。
- **去重要先问三件事：item 是谁、怎么算撞、撞了留不留。** 精确去重快、准、好并行，但去不掉近重复。C4 按三句跨度精确去重时，从文档中间挖掉一段可能让上下文不再连贯。C4 里同一段产品描述出现 61,036 次，说明「不去做」的代价是模型在背广告。
- **大规模近重复只能走 MinHash + LSH，不要平方级两两比。** MinHash 让 \(\Pr[h(A)=h(B)]=\mathrm{Jaccard}(A,B)\)；LSH 用 b 个带、每带 r 个哈希，带内全同才算该带匹配，任一带匹配就算碰撞。Lee+ 2021 的实用档是 n=9000、b=20、r=450，阈值取 \((1/b)^{1/r}\)，此时碰撞概率接近 \(1-1/e\)。哈希用 MurmurHash 即可，不必上 SHA-256。
- **混合时，给小而好的源过大权重，等于在它上面 epoch 几十次。** 10T 低质量对 10B 高质量、各 50%、训 1T，高质量会被看 50 遍。UniMax 用硬上限 C 卡住 epoch 数；回归式混合（RegMix 一类）在小规模代理模型上估「配比 → 损失」，再拿到大模型上训。但小规模的最优（例如把高质量权重大到 0.9）迁到大规模会过拟合。Held+ 2025 的模拟 epoch 把所有源按 `small_tokens/large_tokens` 同比缩小（屏幕上是 0.01，10T→100B、10B→100M），让「会过度 epoch」的配比在小规模上就表现变差，最优点会被推向更均衡的方向。
- **合成后训练数据：多采样有用，最强模型不一定是最好的教师，滤答案未必有用。** OpenThoughts 用 QwQ-32B 而不是 R1 当教师，做出 1.2M 条；每个提示采 16 个回复（75k 题 × 16 = 1.2M）；更小、更干净的来源（OpenMath-2-Math）好过又大又杂的来源。配方仍是环境 + 任务 + 教师。
- **代码智能体的数据，环境和防黑客跟题目一样重要。** 给仓库装依赖、搭几千个 Docker 是噩梦；SWE-Zero 选择做 300K 条不依赖仓库级执行的轨迹，因为强模型已经有代码的 world model。但必须删掉未来的 git commit，防止模型「git hacking」——这和下一讲 Agent RL 里恢复被删 remote 是同一类漏洞。SWE-smith 用 128 个仓库合成 50K 任务；SWE-rebench 用 3.4K 仓库做出 21K 可交互任务；12M 轨迹甚至可以靠 1.7B、pass@100 只有 50.4 的小模型来滚。
- **很多数据工作没有通用公式，必须打开例子看。** 61,036 次重复的产品描述、套模板的机票文案、PDF 里被画上去的标题，都不是调一个阈值就能看见的。先看例子，再写规则和分类器。

## 数字核对与口播勘误

- 本讲时长以 Invidious / 成片为准：**5086 秒 = 1:24:46**。
- Li+ 2024 抽取对照（屏幕略浅，数字仍可读）：resiliparse CORE/EXTENDED **24.1 / 13.4**，trafilatura **24.5 / 12.5**，WET **20.7 / 12.2**，与第 13 讲同一张表。
- Dolma：\(p(\text{English})\ge 0.5\)。OpenMathText：KenLM ppl < **15000**，fastText 阈值数学 **0.17** / 非数学 **0.8**，产出 **14.7B** tokens，训 **1.4B** 模型，好过 20 倍数据。
- phi-1：哲学里写小模型 **1.5B**；HumanEval 结果写的是 **1.3B**，未过滤 **12.19%**（96K steps）、过滤后 **17.68%**（36K steps）。两处都跟屏幕，不要合成一个尺寸。
- GPT-3 随机保留：`np.random.pareto(9) > 1 - score`。
- C4 产品描述重复 **61,036** 次。Jaccard 例子 **0.6**。LSH 示例 `sim=0.8, b=5, r=10` 的碰撞概率是 **0.4333**；Lee+ 2021 用 n=**9000**、b=**20**、r=**450**。
- Marin 目录：**18,085.1B** tokens、**107** 个数据集；Organic **58.3%**、Machine Translated **12.9%**、Synthetic **28.8%**。
- 混合例子：10T / 10B 源、p=0.5/0.5、训 1T → epoch **0.05 / 50**。模拟 epoch 的 ratio=**0.01**，缩小后 100B / 100M。RegMix 屏幕上的预测最佳配比是 Hacker News **22.8%**、Github **67.0%**、Philpapers **10.2%**，预测目标 **5.34**。
- OpenThoughts：**1.2M** 条，教师 QwQ-32B，27 个来源，每题 **16** 个回复。SWE-smith： **128** 个仓库 → **50K** 任务。SWE-Zero：**300K** 轨迹、**150K** PR。SWE-rebench：**21K** 任务、**3.4K** 仓库、**450K** PR。12M 轨迹用 mini-coder-1.7b，**50.4 pass@100**。
- 屏幕拼写：*Instiantiation*、*SWE-Zero[Ludwig+ 2026]*。LSH inspect 框里的 b=3、r=4 不要和 0.4333 那次调用绑在一起。

## 本讲未展开、相邻各讲的位置

- 数据从哪来、版权、以及 C4 / The Pile / FineWeb / Dolma / Nemotron 等公开数据集的规模，在第 13 讲。
- 把指令数据混回预训练的 mid-training 配比、SFT / RLHF，在第 15 讲；用可验证奖励做强化学习、以及 Agent RL 里的 git remote 黑客，在第 16 讲。本讲已经提前出现「删掉未来 commit 以防 git hacking」。
