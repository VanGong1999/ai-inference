# 第 9 讲：Scaling Laws（基础篇：从样本复杂度到 Chinchilla）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和论文图表已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/09/` 下，正文用相对路径 `../slides/09/文件名.jpg`。本讲是讲台加投影录屏，抽帧里约 387 张 unique 帧，正文只嵌入干净的幻灯片。个别关键页（Besiroglu 重拟合图、train-optimal 代币/参数表）是按口播时间从成片补抽的干净幻灯片。Method 1 / Method 2 那两段投影机一直对着讲者，成片里没有干净全屏图，数字按口播记下，不嵌入讲台画面。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 9: Scaling Laws**（屏幕标题更短，写的是 **SCALING LAWS - BASICS**） |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 17 分 57 秒**（Invidious `lengthSeconds=4677`） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 4 月 30 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=Q15rhEWZPQ4 |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_09.pdf`（58 页）。笔记只写视频里真正讲到或屏幕上出现的内容，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。完整字幕覆盖到结尾的掌声（约 `[1:17:50]` / `t=4670`）。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 几处需要同时记下的不一致 / 口误：口播把 Cortes 说成 “Corina Cortez”，屏幕是 **Corinna Cortes**；把 McCandlish 说成 “McCandless”，屏幕论文作者是 **Sam McCandlish**；把 Tay et al. 说成 “Ek and others at Google”，屏幕是 **Tay et al 2022 / 2023**；先把 Kaplan 的指数说反，随即改正为 \(N_{\mathrm{opt}}=C^{0.73}\)、\(D_{\mathrm{opt}}=C^{0.27}\)；讲 GPT-3 的训练密度时口播说 **3 tokens / param**，屏幕列表写的是 **GPT3 – 2 tokens / param**，笔记采用屏幕的 2。Chinchilla 作者口播说 Hoffman，Besiroglu 图例写 **Hoffmann et al.**（论文常见写法是后者）。

## 1. 为什么要认真对待 scaling：一万张 B200，怎么把它用对

前几讲一直在系统栈里（GPU、kernel、并行），这一讲暂时离开系统，开始讲 **scaling law**。今天是基础篇：经典工作、以及这些「定律」和机器学习 101 里样本复杂度的关系。两讲之后（第 11 讲）会做进阶版，直接读现代开源模型的技术报告，包括 **muP**、参数初始化，以及今年新加的优化器部分。因为课表限制，下一讲会先插一节 Percy 的推理，再回来做 scaling 的第二部分。

开场的思想实验是：你有一个非常有钱的朋友，借给你 **一万张 B200、用一个月**，请你做出一个很好的开源语言模型。基础设施（作业 A2）和预训练数据（作业 A4）都先假设已经就位，真正吓人的是：**到底训练哪一个模型**。架构、超参，很多可以从文献里抄「已经被广泛采用的最佳实践」；但如果你的目标是做出比当前最好模型更好的东西，就不能只抄别人的选择。一次失败的大规模训练可能是 **数百万美元**。

![屏幕标题：Lecture 9 · SCALING LAWS - BASICS](../slides/09/09-00-00-38.webp)

**图：`09-00-00-38.jpg`（00:00:38）。** 本讲屏幕标题是 **SCALING LAWS - BASICS**，强调今天只讲基础。

![思想实验：一万张 B200 和一个开源 LM](../slides/09/09-00-01-08.webp)

**图：`09-00-01-08.jpg`（00:01:08）。** 屏幕原文：*Your friend has given you ten thousand B200s for a month, and asked you to build a good open source LM.* 下面三步里，前两步对应作业 **A2**（分布式训练框架）和 **A4**（预训练数据），本讲停在第三步：*Run a big model (but which one??)*。

朴素做法是：预算很大，就在大模型上反复调超参——非常浪费。Scaling law 的工程观点是：把优化都放在 **小规模**，再靠一条简单、稳健的规则外推到大规模。在大实验室里，这几乎是一种「生活方式」：他们相信小规模和大规模之间存在可预测的规律。他也提醒：scaling law 有时是相当棘手的对象，并不是摇一下曲柄就出答案。

![今天的方法：简单、可预测的「定律」；左边是层数缩放图](../slides/09/09-00-02-48.webp)

**图：`09-00-02-48.jpg`（00:02:48）。** 屏幕把新旧对照写得很直白：*Old and unpleasant: tune hyperparameters on big models*；*New (over?) optimism: tune on small models, extrapolate to large ones*。左侧已放了一张按层数划分的损失–参数（non-embedding）图，后面讲深度时会回到同类图。括号里的 *over?* 是他自己打的问号：这种乐观需要条件。

本讲结构大致是：

1. **历史与背景**：把数据 scaling 看成经验版的样本复杂度；
2. **数据 scaling**：log-log 线性、为什么会出现幂律、混合与重复、有限数据；
3. **模型与联合 scaling**：架构 / 优化器 / 深宽比 / 临界 batch / muP，以及 Kaplan 与 Chinchilla 的分歧。

![Part 1 提纲：经验样本复杂度，以及早期神经数据缩放](../slides/09/09-00-04-02.webp)

**图：`09-00-04-02.jpg`（00:04:02）。** Part 1 两件事：把 data scaling 看成 empirical sample complexities；再看早期用数据去理解神经缩放的尝试。

## 2. 历史：这不是 2020 年才发明的东西

理论家很早就在问「我的模型会有多好」。有限假设类上的泛化界、光滑密度的生成模型收敛速率，写出来都依赖样本数 \(n\)。它们是 **上界**，不是真实实现的损失值，但问题形式已经很接近「数据变多时损失怎么走」。

![样本复杂度与收敛速率：有限假设类与光滑密度](../slides/09/09-00-05-25.webp)

**图：`09-00-05-25.jpg`（00:05:25）。** 上面是有限 \(k\) 个假设时的经典误差界，下面是 Hall, 1989 一类光滑密度估计的多项式速率。屏幕强调：*But these are upper bounds, not actual, realized loss values.* 右下角引用了 CMU 的 VC 讲义链接。

若问「第一篇 scaling law 论文是哪篇」，他追溯到 **1993 年贝尔实验室**。口播点了 “Corina Cortez and Vladimir Vapnik”，屏幕作者是 **Corinna Cortes, L. D. Jackel, Sara A. Solla, Vladimir Vapnik, and John S. Denker**（AT&T Bell Laboratories）。他们的动机几乎就是今天的数据 scaling law：在全量数据上训练分类器太贵，先在较小样本上拟合误差衰减曲线，用来估计全量表现。屏幕上的渐近形式是

\[
E_{\mathrm{test}} = a + b n^{-\alpha},\qquad E_{\mathrm{train}} = a - b n^{-\alpha}
\]

（大训练集上，测试 / 训练误差以幂律趋近同一渐近值）。

![1993 年 Cortes、Vapnik 等人的学习曲线论文](../slides/09/09-00-05-48.webp)

**图：`09-00-05-48.jpg`（00:05:48）。** 论文标题可见 *Learning Curves: Asymptotic Values and Rate of Convergence*。图例把用于预测的点和预测出的学习曲线分开，测试误差始终高于训练误差，两者渐近靠拢。

NLP 里的经典引用是 **Banko and Brill 2001**：与其把钱花在算法上，不如去收集更多数据——因为系统表现随语料规模可预测地变好。屏幕摘了他们的原话：至少在 confusable disambiguation 上，被测的学习器在当时常用语料规模下 **都还没有进入平台**，所以应该重新考虑「算法研发 vs 语料建设」的预算分配。图是 Confusion Set Disambiguation 的学习曲线，横轴是百万词，纵轴是测试准确率，对比 Memory-Based、Winnow、Perceptron、Naive Bayes。

![Banko and Brill 2001：随语料规模的 log-linear 提升](../slides/09/09-00-07-32.webp)

**图：`09-00-07-32.jpg`（00:07:32）。** 屏幕标注 *Log-linear scaling with data [Banko and Brill '01]*。

2012 年 **Kolachina et al.** 在机器翻译上系统比较了不同函数族，问「BLEU 随训练样本量该用哪一种形式」。屏幕 Table 1 列出了六种：

| Model | Formula |
| --- | --- |
| Exp\(_3\) | \(y = c - e^{-ax+b}\) |
| Exp\(_4\) | \(y = c - e^{-ax^{\alpha}+b}\) |
| ExpP\(_3\) | \(y = c - e^{(x-b)^{\alpha}}\) |
| Pow\(_3\) | \(y = c - a x^{-\alpha}\) |
| Pow\(_4\) | \(y = c - (-ax+b)^{-\alpha}\) |
| ILog\(_2\) | \(y = c - (a/\log x)\) |

口播说他们最后仍然落到 **Pow 3 和 Pow 4**，和今天用的幂律是同一类。整讲后面会反复看到这类多项式。

![Kolachina et al. 2012：用不同函数族拟合 MT 的 BLEU 曲线](../slides/09/09-00-08-05.webp)

**图：`09-00-08-05.jpg`（00:08:05）。** 左图是 *Curve Fit using Recursive least squares*，纵轴 BLEU，横轴 Training sample size。他强调：2010 年代我们就已经知道这些函数形式对放大后的模型行为很有预测力。

他特别想给 **Hestness et al. 2017** 正名：这是他心目中「神经 scaling」的起源，而且引用得不够。他们在机器翻译、语音、语言模型等多个领域画出了随数据集大小的缩放，并假设了后来常见的三段形状（小数据区、幂律区、不可约误差区）。2017 年远早于 2020 年代 OpenAI 那些工作。论文里已经在谈今天仍在谈的事：

- **Emergence**：准确率比损失更不连续，能力会突然出现；
- **Scaling by compute**：如果系统对大数据可预测，算力就会变得极其重要；
- **Speed = accuracy**：系统优化最终会变成准确率。

口播的感慨是：如果当年认真读了这些论文，很多今天看到的系统缩放现象，2017 年其实就已经可以想到。

## 3. 数据 scaling：log-log 直线，以及它为什么会出现

![Part 2 提纲：数据、模型、超参与性能](../slides/09/09-00-09-55.webp)

**图：`09-00-09-55.jpg`（00:09:55）。** 屏幕进入 *Part 2. Neural (LLM) scaling behaviors*，三条：data vs performance、data vs model size、hyperparameters vs performance。

数据 scaling law 的定义很简单：一个把数据集大小 \(n\) 映射到误差的公式。期望它是单调的、有时像 logistic：小数据区几乎是「瞎猜」，中间是幂律，最后进入不可约误差。**Hestness+ 2017** 已经画出过这种形状。

对语言模型，经验观察更干净：在 **log-log** 图上，测试损失对数据集大小几乎是一条直线。屏幕称之为 **“Scale-free” or “Power law”**，拟合来自 **Kaplan+ 2020**：

\[
L = \bigl(D / 5.4 \cdot 10^{13}\bigr)^{-0.095}
\]

![Kaplan 2020：语言建模损失与数据量在 log-log 上近似直线](../slides/09/09-00-14-30.webp)

**图：`09-00-14-30.jpg`（00:14:30）。** 横轴 Dataset Size（tokens），大约从 \(10^8\) 到 \(10^9\) 以上；纵轴 Test Loss 从约 4.2 降到约 2.7。公式写在图例里，务必按屏幕的 \(5.4 \cdot 10^{13}\) 和指数 \(-0.095\) 记。

课堂提问澄清了一个用语：他说「模型比数据集大」时，指的是仍处在 **幂律区**，而不是一对一的「参数个数 = token 数」。当模型相对于数据已经很小、再加数据也降不了损失，就进入了 **不可约误差区**。做 scaling 时要么只看幂律区，要么显式拟合渐近值再校正。他随口举的量级是「通常大概比数据大 10 倍之类」，不是一条硬公式。

### 3.1 玩具例子：均值估计就是一条 scaling law

为什么是幂律？一个最小例子：\(x_1,\ldots,x_n \sim \mathcal{N}(\mu,\sigma^2)\)，用样本均值 \(\hat\mu = n^{-1}\sum_i x_i\) 去估 \(\mu\)。标准结果是

\[
\mathbb{E}[(\hat\mu - \mu)^2] = \frac{\sigma^2}{n}
\]

取对数就得到

\[
\log(\mathrm{Error}) = -\log n + 2\log\sigma
\]

这已经是一条 scaling law。更一般地，任何 \(1/n^{\alpha}\) 的多项式速率都是。

![均值估计：误差是 σ²/n，取对数就是一条直线](../slides/09/09-00-17-05.webp)

**图：`09-00-17-05.jpg`（00:17:05）。** 屏幕把「这就是一条 scaling law」写在公式正下方。

### 3.2 非参数学习：指数会依赖维数

神经网络可以逼近任意函数，所以再看一个非参数例子。输入在 2 维单位方盒里均匀，\(y_i = f(x_i) + \mathcal{N}(0,1)\)，任务是估计 \(f\)。做法是把空间切成边长为 \(n^{-1/4}\) 的小盒子：非正式地有 \(\sqrt{n}\) 个盒子，每盒大约 \(\sqrt{n}\) 个样本，误差大约是 \(1/\sqrt{n}\) 再加上光滑性项。推广到 \(d\) 维：

\[
\mathrm{Error} = n^{-1/d}
\]

在 log-log 上就是 \(y = -\frac{1}{d}x + C\)。要点：灵活的非参数学习，其缩放指数 **依赖于维数**。

![非参数回归：d 维下误差是 n 的 -1/d 次](../slides/09/09-00-18-15.webp)

**图：`09-00-18-15.jpg`（00:18:15）。** 2 维时盒子边长明确写的是 \(n^{-1/4}\)；\(d\) 维公式是 \(\mathrm{Error}=n^{-1/d}\)，并写出 \(y=-(1/d)x+C\)。

### 3.3 一个谜：经典模型像 1/n，神经网络不是

类似论证表明，多数经典模型（回归等）是 \(1/n\) 缩放，log-log 上应看到斜率 \(-1\) 的直线 \(y=-x+C\)。神经网络的经验指数却「非常不同」。屏幕三张图分别是机器翻译、语音和语言建模；语言建模再次给出 Kaplan 的 \(L=(D/5.4\cdot 10^{13})^{-0.095}\)，指数只有 \(-0.095\)，远缓于 \(-1\)。

![经典 1/n 预期 vs 神经缩放里更平的指数](../slides/09/09-00-19-40.webp)

**图：`09-00-19-40.jpg`（00:19:40）。** 机器翻译、语音两图上也标了 \(\varepsilon(m)\) 形式的拟合（曲线下降，指数为负）。语言建模图的公式最清楚，按屏幕的 \(-0.095\) 记。

**Bahri 2021** 的一种解释是：缩放来自 \(1/n^{\alpha}\) 的多项式学习速率，而斜率 \(\alpha\) 和数据的 **本征维数** 有关。屏幕散点画了 Teacher-Student、CIFAR-10/100、SVHN、MNIST、FashionMNIST 等。他自己并不完全买账：本征维估计很不牢靠，论据也不是无懈可击，但「指数在告诉网络学得多快」这个想法值得想想。

![Bahri 2021：把指数和本征维数联系起来（他持保留）](../slides/09/09-00-19-48.webp)

**图：`09-00-19-48.jpg`（00:19:48）。** 屏幕最后一行是 *But estimators of intrinsic dimension are sketchy, and this is not airtight..*

## 4. 数据工程：混合、重复、过滤都随尺度而变

只知道「数据变多、损失按幂律下降」，对预报有用，对工程还不够。真正要决定的是：最优数据配比是什么？该不该重复数据？要不要对高质量数据多重复、对低质量数据不重复？

若把数据 scaling 看成经验版泛化界，一个常见图景是：**斜率由模型类决定，截距才被数据组成影响。** 斜率不变的话，小规模上最好的配比，放大以后往往还是最好的。他举了两源（新闻 vs Wikipedia）的思想实验：在小模型、小数据上拟合不同混合比例的函数，再外推到完整训练。这是 *Data Mixing Laws* 一类工作的想法。

但口播立刻泼冷水：和真正做过大规模配比的人聊，现实比这理想世界嘈杂得多。很多时候最后就是——训练一批小模型，把小模型上最好的配比直接拿去放大，**根本不必再拟合一条 scaling law**。**DataDecide**（屏幕副标题 *How to Predict Best Pretraining Data with Small Experiments*）是一项大规模实证研究：不拟合定律、只取小规模最优配比，效果就很好。这和「截距变、斜率不变」是一致的。

![数据配比：理想的 scaling 外推 vs DataDecide 的「小规模取最优」](../slides/09/09-00-23-25.webp)

**图：`09-00-23-25.jpg`（00:23:25）。** 左列是 *Data Mixing Laws*（Ye, Liu, Sun, Zhan, Zhou, Qiu 等，复旦 / 上海 AI Lab）的三步外推管道；右列是 **DataDecide**。屏幕底部对照写得很清楚：*Natural idea – build data scaling laws* vs *Empirical eval – just take the best small dataset*。

重复数据是另一件越来越重要的事：算力在涨，独特数据没有同速涨。**Scaling Data-Constrained Language Models**（Muennighoff 等）的结论，口播概括为：按标准配方，大约到 **4 个 epoch** 几乎不受伤；再往上，实现曲线会明显差于「全是新鲜数据」的虚线。他们还写了一个在重复下仍然大致可预测的修正形式。屏幕公式是有效数据量

\[
D' = U_D + U_D R_D^{*}\bigl(1 - e^{-R_D / R_D^{*}}\bigr)
\]

其中 \(U_D\) 是独特 token，\(R_D\) 是重复次数，\(R_D^{*}\) 是一个常数。左图标注 *Up to ≈ 4 epochs repeating is almost as good as new data*，*At = 40 epochs, repeating is worthless*。右图是固定 \(10^{23}\) FLOPs 的分配：若把重复数据当成新数据来画有效前沿，会走到约 **8.67B 参数、176B token（7.1 epoch）、Loss 2.376**；按他们的受限定律，有效前沿是约 **6.34B 参数、242B token（9.7 epoch）、Loss 2.359**。

![有限数据下的重复：4 epoch 几乎无损，公式给出有效数据 D'](../slides/09/09-00-25-22.webp)

**图：`09-00-25-22.jpg`（00:25:22）。** 左下角论文标题 *Scaling Data-Constrained Language Models*，作者包括 Niklas Muennighoff、Alexander M. Rush 等。数字以屏幕为准：4 epoch / 40 epoch 的定性标注，以及右图两条前沿上的 **2.376 vs 2.359**。

他们甚至把问题推到极端：算力无限、允许 epoch 任意多次，最好能压榨出什么？不能只靠反复过数据或把模型堆得更大，收益会递减，于是会去 **集成（ensembling）** 等手段。这是他和 Percy 共同指导的学生近期工作。他想强调的一点是：标准数据 scaling（图上红线）很平滑；加上正则、集成之后，性能有改善，但 **斜率看起来出奇地接近**——你自己拟合时会反复学到这个课：干预常常只改截距，不改斜率。

还有一件尺度依赖的事：**数据过滤**。你我这种算力有限的人，会滤得很狠，只留最高质量的；算力很大时，你不想在那点高质量数据上重复太多次，过滤会越来越松，开始训练更低质量的数据。过滤强度和「什么叫高质量」都不是静态的，最优过滤器会随尺度改变。

课堂有人问：无限算力那张图的坐标看起来是线性的，前面却是 log-log。他承认这是 **坏坐标轴**——其实是在倍增（log 尺度），看起来像直线；纵轴范围很小，线性和对数几乎分不清，拟合的仍是多项式。顺便给出一个后面还会强调的警告：如果只覆盖很窄的一段算力，很难分辨是多项式还是指数——泰勒展开下，放大了都像直线。

![数据 scaling 小结](../slides/09/09-00-28-28.webp)

**图：`09-00-28-28.jpg`（00:28:28）。** 四条：log 数据量与 log 误差的线性关系；跨领域、跨模型成立；理论上接近泛化界 / 均值估计；应用是数据收集与筛选。

## 5. 模型工程：用小规模实验决定架构、深宽、batch 和学习率

数据 scaling 在他看来相当直接，甚至「没有争议」。更「奇特」的是用同一套思想去做模型工程：你是不是那种激进派，想用一万张 B200 去训练 LSTM，或者坚持用 SGD？资源有限时，该把算力花在更长训练、更大模型，还是更多数据？Scaling law 给出定量权衡。前提是：你得相信缩放规律，才能在自己的小规模实验上「从第一性原理」做选择，而不是只看别人怎么做。

![将在 Kaplan 经典论文的语境下讨论的超参](../slides/09/09-00-31-32.webp)

**图：`09-00-31-32.jpg`（00:31:32）。** 四项：Architecture、Optimizer、Aspect ratio / depth、Batch size。学习率（muP）是后加的第五项。

### 5.1 架构：不必先训一个 LSTM 版 GPT-3

问题：Transformer 是否真比 LSTM 好？蛮力方法是花上千万去训一个 LSTM GPT-3；scaling 方法是在一系列算力档上同时训 Transformer 和不同层数的 LSTM。Kaplan 的图显示：LSTM 的 **截距明显不同，斜率也可能不同**，整体在 Transformer 之上（损失更高）。你不会根据这张图去放大 LSTM。今天很多架构论文（Mamba、gated delta net）都会放一张这样的图：新模型和 vanilla Transformer 比斜率和截距。斜率更差尤其危险——放大之后会被超过。

![Kaplan+ 2021：Transformer 与不同层数 LSTM 的缩放](../slides/09/09-00-33-05.webp)

**图：`09-00-33-05.jpg`（00:33:05）。** 屏幕问 *Are transformers better than LSTMs?* 蛮力是 *spend tens of millions to train a LSTM GPT-3*。图的横轴是 **Parameters (non-embedding)**，纵轴 Test Loss；蓝色 Transformer 始终在 LSTM（1 / 2 / 4 layer）下方。标注 **[Kaplan+ 2021]**。

他觉得近年来真正把架构缩放做扎实、而且他仍然愿意拿出来说的，是 Google 的 **Tay et al. 2022**（口播说 “Ek and others at Google”）。他们在 T5 风格模型上扫了很多架构。有意思的是：当时已经能看到后来进入前沿模型的选择。**Performer** 这类高效注意力 **缩放不好**，今天也没在用；**gated linear unit（Transformer-GLU）** 整条趋势都更好；**Switch Transformer** 整体趋势不错（最大那次跑他调侃「不知道发生了什么」）；**mixture of softmaxes（MoS Transformer）** 今天不太做了，但从趋势看曾是有效干预。计算量比今天小很多，却已经捕捉到后来驱动前沿模型的架构方向。这也是「如果缩放图上不出现，就不是好干预」这种范式能站住的原因之一。

![Tay et al. 2022：在同一套 FLOPs 轴上比较多种架构](../slides/09/09-00-33-08.webp)

**图：`09-00-33-08.jpg`（00:33:08）。** 左图纵轴是 Negative Log-Perplexity（越高越好），横轴 FLOPS 从约 \(1.1\times 10^{12}\) 到 \(7.0\times 10^{14}\)。右图分面包括 ALBERT、DConv、Evolved、Funnel、Transformer-GLU、LConv、MLP Mixer、MoS Transformer、Performer、Switch Transformer、Universal Transformer。屏幕写 *Cross-architecture scaling in Tay et al 2022.*

### 5.2 优化器：SGD vs Adam，斜率常常几乎不变

把同样的分析用到优化器。Hestness 的图（口播：语言模型 + recurrent highway net）再次出现他觉得「每次看到都惊讶」的现象：SGD 换成 Adam 对训练的人来说是巨变，但 **截距变了、斜率几乎一样**。固定数据和模型时，斜率往往非常接近；真能改斜率的干预很少。

### 5.3 深度与宽高比：1 层和 2 层天差地别，宽高比近似尺度不变

第 2 讲里他给过一个很粗的经验（大约 4 倍一类的合理乘数）。用缩放图可以精细得多。层数 **不是** 尺度不变量：模型变大，你确实想要更多层。但 **1 层几乎走不动**，缩放趋势很差；大于 1 层之后就有竞争力得多。屏幕上的 Kaplan 图写着：

- *1 vs 2 layers makes a huge difference.*
- *More layers have diminishing returns below \(10^7\) params*

![层数：1 层明显更差，10⁷ 参数以下再加层收益递减](../slides/09/09-00-35-38.webp)

**图：`09-00-35-38.jpg`（00:35:38）。** 横轴 Parameters (non-embedding)，从 \(10^3\) 到 \(10^9\)；1 层（紫）明显高于 2 / 3 / 6 / >6 层。

**宽高比** \(d_{\mathrm{model}} / n_{\mathrm{layer}}\) 更像尺度不变量：不同模型规模下，最小值大致落在同一带。口播说最小值大约在 **每一层 100 维**（\(d_{\mathrm{model}}/n_{\mathrm{layer}}\approx 100\)），或稍小一点；更深的模型会略向更小的宽高比移动，但大体稳定。你可以据此自信地采用「固定宽高比再放大」的策略。Kaplan 还对 attention head 维度等做过类似分析。屏幕 Figure 5 三张图分别是 Feed-Forward Ratio \(d_{\mathrm{ff}}/d_{\mathrm{model}}\)、Aspect Ratio \(d_{\mathrm{model}}/n_{\mathrm{layer}}\)、Attention Head Dimension \(d_{\mathrm{model}}/n_{\mathrm{head}}\)。中间图标注 *A wide range of architectures achieve similar performance*；右侧标注 **22% additional compute compensates for 1% loss increase**。图注还写：宽高比可以差到 **40 倍**，\((n_{\mathrm{layer}}, d_{\mathrm{model}})=(6,4288)\) 的损失仍在 RWC+19 里 \((48,1600)\) 模型的 **3%** 以内。

![宽高比与其它形状超参：很大范围内损失只变一点点](../slides/09/09-00-37-22.webp)

**图：`09-00-37-22.jpg`（00:37:22）。** 数字按屏幕：22% 算力换 1% 损失、宽高比可差 40 倍、\((6,4288)\) 相对 \((48,1600)\) 的 3%。口播的「约 100d / 层」对应中间图横轴大约 \(10^2\) 附近的谷。

### 5.4 不是所有参数都等价；MoE 还要把「总参数」和「激活参数」拆开

这是「足够大的一罐虫子」，后面还会回来。Kaplan 发现：如果把 **embedding 参数** 算进深度缩放，曲线会变得很古怪，于是他们改只数 **非 embedding 参数**（可以自我辩解为「真正在做计算的参数」）。后面会看到，这种计数选择会实质性影响结论。Percy 爱强调的一点是：跨尺度的可预测性是 **被工程出来的**，不会自动发生。你要选对横轴，超参也要设对，才能在很多数量级的算力上看到规律。

![Embedding 参数和非 embedding 参数的缩放形状不同](../slides/09/09-00-39-02.webp)

**图：`09-00-39-02.jpg`（00:39:02）。** 左图 *Parameters (with embedding)*，右图 *Parameters (non-embedding)*。同一组层数曲线，左边明显更「怪」。屏幕写 *Embedding layer parameters don’t behave the same!* 这一页已经叠上 MoE 论文的淡影，下一张会正面展开。

MoE 正在变成训练大模型的主流方式，参数总量和每次前向真正用到的参数开始脱钩，必须重新问「一个参数值多少钱」。Apple / MIT 的分析（屏幕论文标题 *Parameters vs FLOPs: Scaling Laws for Optimal Sparsity for Mixture-of-Experts Language Models*，作者包括 **Samira Abnar、Harshay Shah、Dan Busbridge** 等）同时画总参数和激活参数。要点：

- 在总参数横轴上最小化损失，模型会越来越 **稀疏**（颜色越来越深）；
- 固定激活参数、增加总参数（多一些「空」专家），损失仍在下降——**未被激活的参数也在帮忙**；
- 这些量都可以写成可预测的函数形式，也可以做 IsoFLOP 曲面。

![MoE：总参数、激活参数和稀疏度的可预测权衡](../slides/09/09-00-40-35.webp)

**图：`09-00-40-35.jpg`（00:40:35）。** 左是最优总参数 \(N^*\) 随稀疏度变深；中是最优激活参数；右是 *IsoFLOP surface over sparsity and active parameters*。口播总结：在同样算力下，你仍然可以问「愿意把算力花在激活参数上，还是用更高稀疏度换更多总参数」。

多数人不会真的改去训 LSTM，更可能选一个「DeepSeek-V4 风格的 MoE」和一套被验证过的架构。真正往往要重新发明的，是 **batch size** 和 **learning rate**。

### 5.5 临界 batch：噪声受限和偏差受限之间的折中

数据并行喜欢更大的 batch。问题是：能大到什么程度才开始受伤，以及这一点如何随模型规模变。**临界 batch（critical batch size）** 是常用的经验法则。在某个点之前，增加 batch 能降低梯度噪声，这是 **噪声 / 方差受限** 区，回报接近完美（*Perfect scaling*）；过了梯度的噪声尺度，就变成 **偏差受限**：即使噪声极低，局部下降方向（图上浅蓝箭头）和全局最优仍有系统性偏差，再加大 batch 就是 *Ineffective scaling*。临界 batch 是从「完美缩放」跨到「无效缩放」附近的折中，让你在不太牺牲效率的前提下把 batch 尽量做大。

![临界 batch 的直觉：完美缩放 vs 无效缩放](../slides/09/09-00-41-02.webp)

**图：`09-00-41-02.jpg`（00:41:02）。** 论文是 OpenAI 的 *An Empirical Model of Large-Batch Training*，作者 **Sam McCandlish、Jared Kaplan、Dario Amodei** 及 OpenAI Dota 团队。口播把第一作者说成 “McCandless”，按屏幕记 **McCandlish**。左图红色虚线（小 batch）和蓝色箭头（大 batch）画在损失等高线上；右图横轴是 \(B/\mathcal{B}\)，在 1 附近从 Perfect scaling 转到 Ineffective scaling。

机械估计步骤：先选定目标损失；扫一批 batch，记录达到该损失所需的 **步数 \(S\)** 和 **样本数 \(E\)**（二者差一个 batch 因子：\(S\times B=E\)）。拟合的关系大致是

\[
\frac{S}{S_{\min}} - 1 = \left(\frac{E}{E_{\min}} - 1\right)^{-1}
\]

然后取

\[
B_{\mathrm{crit}} = \frac{E_{\min}}{S_{\min}}
\]

这会让方程两边大致平衡，步数和样本数都会比「单边最优」大约多一倍（屏幕写 *roughly 2x the steps / passes optimal*）。他们还声称，这个量和 **梯度协方差的迹 / 梯度范数平方** 接近。口播把推导细节指向原论文。

![临界 batch 的定义：B_crit = E_min / S_min](../slides/09/09-00-46-28.webp)

**图：`09-00-46-28.jpg`（00:46:28）。** 公式以屏幕为准。底下那行也写了与梯度协方差迹的关系。

经验上，**目标损失越小，临界 batch 越大**。屏幕在 WebText2 训练损失上画了 \(N=3\mathrm{M}\) 和 \(N=85\mathrm{M}\) 的经验 \(B_{\mathrm{crit}}\)，并给出拟合

\[
B_{\mathrm{crit}} = 2.1 \times 10^{8}\ \mathrm{tokens}\cdot L^{-4.8}
\]

以及当 \(B\ll B_{\mathrm{crit}}\) 时的最小算力

\[
C_{\min}(C) \equiv \frac{C}{1 + B/B_{\mathrm{crit}}(L)}
\]

![目标损失越低，临界 batch 越大；拟合是 2.1e8 · L^{-4.8}](../slides/09/09-00-47-12.webp)

**图：`09-00-47-12.jpg`（00:47:12）。** 横轴 WebText2 Train Loss 向右变小（约 10 到 3）；纵轴 Critical Batch Size（Tokens）从 \(10^3\) 升到 \(10^6\)。绿点是 Noise Scale Measurement。指数 \(-4.8\) 和前因子 \(2.1\times 10^{8}\) 以屏幕为准。

### 5.6 学习率：两条哲学——预测最低点怎么移，或改参数化让最低点不动

naive 放大时，最优学习率会随宽度跑掉。需要 **对尺度敏感的初始化与学习率规则**。屏幕左边是 **Yang et al 2022** 的对照：Standard Practice 下，宽度从 128 到 8192，最优学习率明显左移（*optimum shifts*）；Our Work（μP）下最优点对齐（*optimum stable*）。右边是 **Yao et al 2024** 的表：若 \(M'\) 的宽度是 \(M\) 的 \(r\) 倍，μP 对各类超参的缩放是

| Hyperparameter (weight) | \(M\) | \(M'\sim r\) |
| --- | --- | --- |
| AdamW learning rate (matrix-like) | \(l\) | \(l/r\) |
| AdamW learning rate (others) | \(l\) | \(l\) |
| Initialization variance (matrix-like) | \(\sigma\) | \(\sigma/r\) |
| Initialization variance (others) | \(\sigma\) | \(\sigma\) |
| Multiplier (output) | \(\tau\) | \(\tau/r\) |
| Multiplier (others) | \(\tau\) | \(\tau\) |

表注：有两个趋向无穷的维度的张量算 *matrix-like*（例如全连接隐层）；0 或 1 个则算 *others*（embedding 属于 others）。*Output* 是从无穷维映到有限维的层，在 Transformer 里是词解码层 `lm_head`。

![μP：让最优学习率不再随宽度漂移](../slides/09/09-00-48-40.webp)

**图：`09-00-48-40.jpg`（00:48:40）。** 屏幕总结：*If we naively scale up – optimal learning rate depends on scale. We need scaling aware initialization and learning rate scaling.* 两种实务哲学：一是估计这些最低点如何随规模移动，再预测大模型该用的学习率；二是重新参数化，让最低点保持不动，小规模调好就直接用。两种都在大规模训练里被用过。他的轶事判断是：最近似乎更多人偏向 **用 scaling law 去预测最低点** 那条路，但两条都可行。细节放到下一讲（第 11 讲）展开。

### 5.7 上游很干净，并不等于下游也好

到此为止，缩放在困惑度上通常很干净、主要跟参数走。但下游可以完全是另一回事。屏幕用 **Tay et al 2023** 的图：左边 Negative Log-Perplexity 几乎随参数单调变好，**NL12** 最高；右边 SuperGLUE Accuracy 上，最好的却是 **NL32-XL**（约 80），而 NL12 并不是冠军。口播说这是他见过的上游–下游相关里相当差的一次。Scaling law 你通常想做在 **困惑度** 上；从困惑度迁到下游，要谨慎得多。他挖苦：预训练的人把「困惑度很好」的模型丢给后训练，问题其实往往在预训练这边就已经埋下了。

![上游困惑度最好的模型，下游未必最好](../slides/09/09-00-50-55.webp)

**图：`09-00-50-55.jpg`（00:50:55）。** 屏幕标题 *Caution – scaling behaviors can differ downstream*。左轴 Negative Log-Perplexity，右轴 SuperGlue Accuracy，横轴 Params。标注 **Tay et al 2023**（口播只说 Yi Tay 的架构论文，年份以屏幕为准）。

在大训练之前，你不只该知道「它会不会训起来」，而应能比较精确地预测数值：换优化器会好多少。做法是：训一批小模型，在 log-log 上拟合，拟合够好就相信差距会保持，再部署到大运行。这是「朴素版」流程，但相当接近实践。他建议的哲学是：先在 **低方差度量**（困惑度）上建立规律，再另外建立或假设向下游的迁移，而不是一上来就在很吵的下游指标上外推。

问答里几个实务细节：

- **每个点要跑几次？** 他见过的绝大多数情况是 **单次（singleton）**。困惑度非常干净，重跑方差大概在小数点后第二位——训练数据均匀、量大，评估集也大。学习率或临界 batch 的缩放则会「非常难看」，有人做方差缩减，但没有应有的普遍。
- **能不能直接对下游指标做 scaling？** 可以，但会遇到和图上一样的问题。
- **用训练损失还是测试损失？** 科学上应拟合测试损失（如 Kaplan 2021）；但现实里除了无限算力、重复数据这类工作，几乎都是 **单遍 SGD**，泛化间隙很小，有的预训练代码甚至没有验证损失，所以图上 train / val 经常混用。

## 6. 联合缩放：更多数据还是更大模型？

动机问题：有人给你一定量的 FLOPs（第一讲的近似：算力大致是数据 × 参数），你该买数据还是买参数？把一个极小模型灌进海量数据，曲线会很早就走平，纯属浪费——你宁愿拿同样 token 或同样算力去训一个更大的黄线模型。

几乎同时，**Rosenfeld** 和 **Kaplan** 提出了（大致等价的）联合形式，描述模型规模和数据如何一起决定误差。Rosenfeld 很简单，就是两项倒数相加；Kaplan 稍复杂，极限行为一样：数据 → ∞ 时变成纯模型缩放，模型 → ∞ 时变成纯数据缩放。他建议：别人给你一条 scaling law 时，先对各个变量取极限，看系统行为是否讲得通。

屏幕写出的形式是：

- Rosenfeld+ 2020：\(\mathrm{Error} = n^{-\alpha} + m^{-\beta} + C\)
- Kaplan+ 2020：\(\mathrm{Error} = [m^{-\alpha} + n^{-1}]^{\beta}\)

Rosenfeld 证明：只在低算力、低数据的角落里拟合（绿点），也能相当准确地外推到高数据、高模型区。有了这张曲面，固定 FLOPs 做非线性优化，就可以解出该把算力花在哪。

![联合数据–模型定律：Rosenfeld 与 Kaplan 的函数形式](../slides/09/09-01-00-20.webp)

**图：`09-01-00-20.jpg`（01:00:20）。** 右上是不同参数量的 Loss vs Dataset Size（小模型的深紫线很早就走平）；右下是 Wiki103 交叉熵的三维景观。公式以屏幕为准。

## 7. Kaplan 对上 Chinchilla：指数为什么差这么远

Kaplan 解出的处方，屏幕写成

\[
N_{\mathrm{opt}} = C^{0.73},\qquad D_{\mathrm{opt}} = C^{0.27}
\]

含义是 **tokens per parameter 随算力 \(C\) 下降**：算力越大，越应该把资源投向更大的模型。口播先把 \(N\) 和 \(D\) 说反，马上纠正。这部分解释了 GPT-3 之后那几年人人训练「千亿、甚至万亿稠密参数」的风气。

2022 年 DeepMind 的 **Hoffman / Hoffmann et al.（Chinchilla）** 认为这些拟合差得很远：那些巨星模型太大了，应该沿一条完全不同的线走，训练相对更小、数据更多的模型。口播给出的经验倍数是 **20 tokens / parameter**。分歧本身比那个倍数更重要：它说明 scaling law 对实现细节非常敏感。

Chinchilla 给了 **三种** 拟合方法，用来抵抗模型假设。除了方法 3 略有不同，方法 1 和 2 都认为数据和模型的指数大致相当。屏幕表格（含区间）是：

| Approach | Coeff. \(a\) where \(N_{\mathrm{opt}}\propto C^{a}\) | Coeff. \(b\) where \(D_{\mathrm{opt}}\propto C^{b}\) |
| --- | --- | --- |
| 1. Minimum over training curves | 0.50 (0.488, 0.502) | 0.50 (0.501, 0.512) |
| 2. IsoFLOP profiles | 0.49 (0.462, 0.534) | 0.51 (0.483, 0.529) |
| 3. Parametric modelling of the loss | 0.46 (0.454, 0.455) | 0.54 (0.542, 0.543) |
| Kaplan et al. (2020) | 0.73 | 0.27 |

口播概括为：1 和 2 大约是 0.5/0.5 或 0.49/0.51，方法 3 是 0.46 和 0.54。方法 3 的区间在屏幕上极窄（0.454–0.455），后面会看到原始拟合本身有问题。

![Chinchilla 三种方法与 Kaplan 指数对照表](../slides/09/09-01-02-15.webp)

**图：`09-01-02-15.jpg`（01:02:15）。** 数字全部按这张表。屏幕还写：*They mostly (minus method 3) suggest similar constants.*

**方法 1：训练曲线的下包络（lower envelope / minimum over runs）。** 和 Kaplan 用过的思路类似：每条彩色线是一次训练，下包络上的点是某个 FLOP 下任何一次运行达到过的最好损失。把这些点对应的模型大小对 FLOP 做散点，得到一条近似直线，从而估计最优的 FLOP–参数权衡。口播给出他们算力预算下的答案：**应该训练一个 67B 参数的模型**。定义「什么算下包络」本身就很微妙。这一段投影一直对着讲者，成片没有干净全屏图，67B 这个数字以口播为准。

**方法 2：IsoFLOP。** 这是他个人最喜欢的方法，现在也很流行，相对稳健、好做。选定一串 FLOP 预算（屏幕 / 口播：按 3 的倍数，或 1、3、6 这种档），在每个预算下扫参数–数据权衡（数据加倍就让模型减半），终端损失扫出一条凸曲线（或拟合二次曲线），再把各条曲线的最低点连起来，对 FLOP 画参数。口播说这个预测和方法 1 非常接近：同一预算下是 **63B 参数**（字幕写成 “$63 billion”，就是 63 billion）。同样没有干净全屏投影，63B 以口播为准。

**方法 3：联合函数的最小二乘拟合。** 这是 Rosenfeld / Kaplan 也用的「最自然」思路：假设损失是模型规模和数据的函数，在 size–data 网格上跑一批模型，最小二乘估系数。表面上最直接，但曲面变量多，怎么拟合非常要紧，trickiness 不亚于方法 1。

![方法 3：在 size–data 网格上做参数化拟合](../slides/09/09-01-06-50.webp)

**图：`09-01-06-50.jpg`（01:06:50）。** 左是 IsoLoss 等高线和有效前沿（蓝线，log-log 上过每个等损失轮廓的最少 FLOP 点），右是不同 Train. FLOPs 的 IsoFLOPs slices；图注投影 Gopher 预算下最优模型约为 **40B 参数**。这一页叠了一点上一张的淡影，但不影响读图。

看起来 Chinchilla 并没有比 Kaplan「聪明出一个全新方法」，两边做的都合理，事后却普遍更认同 Chinchilla 的缩放。那为什么联合拟合会差这么远？

![分歧有多大：Kaplan 虚线远高于 Chinchilla 三条实线](../slides/09/09-01-07-30.webp)

**图：`09-01-07-30.jpg`（01:07:30）。** 再次给出 \(N_{\mathrm{opt}}=C^{0.73},\ D_{\mathrm{opt}}=C^{0.27}\)。图上虚线是 Kaplan et al (2020)，三条实线是 Approach 1/2/3。标出的星是 Chinchilla (70B)、Gopher (280B)、GPT-3 (175B)、Megatron-Turing NLG (530B)。后三个落在 Kaplan 虚线附近，远高于 Chinchilla 的线——这就是「训太大了」的那张图。

### 7.1 解释 1：一串「小决定」就能从 Kaplan 走到 Chinchilla

论文屏幕标题是 **Resolving Discrepancies in Compute-Optimal Scaling of Language Models**。可见作者包括 **Wortsman、Jenia Jitsev、Ludwig Schmidt、Yair Carmon**（第一作者名字左缘被裁掉）。口播只点了末位作者 **Yair**，称他是这里以前的学生，论文名口播是 *Resolving Discrepancy to Compute-Optimal Scaling of Language Models*（少了一个复数 s，以屏幕 *Discrepancies* 为准）。

他们先用大致 Kaplan 的设置复现 Kaplan，然后逐步改：怎么数参数、怎么做学习率 warmup、再把优化器调好，最后精确落到 Chinchilla。每一步都像小事，加起来却是巨大缺口。具体是：

1. **参数计数。** 去掉 embedding 还算常见；他们还把 **最后一层 softmax 参数** 也去掉了，理由是 embedding 和输出矩阵形状对偶（vocab × hidden 与 hidden × vocab）。包不包括这一块，会显著改变曲线形状。屏幕这一步的标题是 *Counting last layer FLOPs*。
2. **Warmup。** Kaplan 里很多模型非常小，小到 warmup 结束时都还没收敛，学习率设得次优。这更多是疏忽，而不是一种有意的立场。
3. **Batch。** Kaplan 固定了一个对小模型偏大的 batch；改成随规模变化并正确调节后，结果就和 Chinchilla 一致。屏幕上还有 *Cosine decay (no tuning)* 与 *Optimizer tuning (no decay)* 两步。口播 / 屏幕都说：如果 batch 和学习率调好，**衰减本身也许不是关键**。

图上标注的指数（屏幕，逐步向 Hoffmann 靠拢）大约是：复现 Kaplan 时 \(\alpha=0.835\)（0.82, 0.85）；计入最后一层后 \(\alpha=0.706\)（0.69, 0.72）；校正 warmup 后 \(\alpha=0.602\)（0.59, 0.62）；再往后 *Cosine decay (no tuning)* 约 \(0.571\)，*Optimizer tuning (no decay)* 约 \(0.497\)。

![解释 1：改计数、warmup 和优化器，指数从 ~0.84 走到 ~0.50](../slides/09/09-01-10-52.webp)

**图：`09-01-10-52.jpg`（01:10:52）。** 子弹三点按屏幕原文记。他的总结：scaling law 某种意义上是下界——「如果我继续这个配方并放大，就会得到这个结果」；若配方本身就不该放大（疯狂的 warmup、离谱的 batch），你会得到一条坏定律。要尽量接近你真正想跑的完整设定。

### 7.2 解释 2：不算训练，只从 Chinchilla 曲线「模拟」Kaplan

**Pearce and Song** 的论文标题是 *Reconciling Kaplan and Chinchilla Scaling Laws*（Tim Pearce, Microsoft Research；Jinyeop Song, MIT）。他们不训任何模型，只取 Chinchilla 训练曲线的隐含函数形式，生成 Kaplan 那种规模（约 1k 到 1.5B 参数）的曲线，再分别按 **总参数** 和 **非 embedding 参数** 去找计算最优前沿。屏幕上的起始拟合是

\[
\mathrm{Loss}(N_T, D) = \frac{482}{N_T^{0.35}} + \frac{2085}{D^{0.37}} + 1.82
\]

（指数以屏幕为准。）按总参数，得到接近 Chinchilla 的 \(0.51\)（对比 0.50），\(N_T^{*}\propto C_T^{0.51}\)；按非 embedding 参数，得到接近 Kaplan 的 \(0.78\)（对比 0.73）。他们的论点略有不同：Kaplan 处在低得多的算力尺度，对小变化更敏感，而忽略 embedding / 只用非 embedding 带来的轻微非线性，已经足以在那个尺度上把结果搞乱。

![解释 2：同一组 Chinchilla 曲线，换计数方式就能得到两种指数](../slides/09/09-01-11-25.webp)

**图：`09-01-11-25.jpg`（01:11:25）。** 屏幕底部总结：*Non-embedding vs total param choice + small nonlinearities*。

### 7.3 彩蛋：方法 3 本来就该和 1、2 一致

Chinchilla「扳倒」了 Kaplan，却留下一个谜：方法 3 从未和 1、2 对齐。作者显得并不在意，但含义并不小。方法 1、2 说参数和 token 应大致按固定比例一起涨，这就是 **20 倍 Chinchilla 因子** 的来源；方法 3 的指数不同，渐近地会变成「token 远多于参数」，结论完全不一样。

**Epoch AI** 的人拿不到原始数据或代码，就从论文图里把点抠出来，重新拟合那张 2D/3D 曲面。结论是：原文对数据 **拟合不足（underfit）**；重做之后损失低得多，而且几乎精确回到 **\(D/N=20\)** 的经验规则。他觉得这很好笑：作者比他们自己知道的更正确，方法其实是稳健的，只是方法 3 当初算错了。屏幕引用 **[Besiroglu et al 2024]**。左图残差：Hoffmann et al. 一侧有明显偏置，Ours 一侧更对称地贴在 0 附近；右图最优 token/参数比上，绿色虚线（Hoffmann et al. 的最优策略）随算力分开，蓝色（重拟合）贴近 *D/N = 20 rule of thumb*，Chinchilla 模型是一个黑点。

![Besiroglu et al. 2024：重拟合方法 3 后回到 20:1](../slides/09/09-01-13-30.webp)

**图：`09-01-13-30.jpg`（01:13:30）。** 这一页是按口播时间从成片补抽的干净幻灯片（unique 抽帧在换页时有叠影）。图例写 **Hoffmann et al.**。

## 8. 训练最优通常不是你要的；IsoFLOP 仍是好默认

故事还没完：你大概 **并不想要 Chinchilla 因子**。Chinchilla 回答的是「固定训练算力时哪个模型最好」；真实部署里，大部分算力在 **推理和服务**（以及研发），不在训练。你想要的是小而强、便宜好部署的模型，而不是为了省训练费而又大又臃肿的模型。所以应该 **「过训练」（overtrain）**——引号是因为他觉得这其实才是正确的训练量。

屏幕上的代币/参数列表（全部按屏幕，不按口播的 GPT-3「3 tokens」）：

- **GPT3 – 2 tokens / param**（口播说 three，屏幕是 2）
- **Chinchilla – 20 tokens / param**
- **LLaMA65B – 22 tokens / param**
- **Llama 2 70B – 29 tokens / param**
- **Mistral 7B – 110 tokens / param**
- **Llama 3 70B – 215 tokens / param**
- … etc etc

早期服务还没起来时，人们会在 20 附近停一阵；一旦大规模服务成为现实，就开始过训练，并走向 MoE，为推理做权衡。预期用得越多，越值得付这笔前置成本。Chinchilla 重要，不是因为 20:1 是黄金比例（做研究也许还算接近），而是因为它教会我们 **如何拟合、如何思考** scaling law。

![训练最优未必是部署最优：从 2 走到 215 tokens/param](../slides/09/09-01-14-55.webp)

**图：`09-01-14-55.jpg`（01:14:55）。** 补抽的干净页，没有换页叠影。标题即 *Important note – train-optimal is likely not what you want*。

最后，**IsoFLOP** 作为研究工具留了下来：固定 FLOP 预算，扫其余自由度，看曲面长什么样，通常相当可靠。他的学生把它用到扩散模型（后面换页时闪过 **Gulrajani+ 2023**）；前面的 MoE 研究也是 IsoFLOP 风格（**Abnar+ 2025**）。遇到「这么多权衡怎么决定」时，IsoFLOP 是很好的默认。

收束：资源投入和性能之间的 **log-线性规律**，可以延伸到模型参数、算力、MoE 稀疏度。它可以把许多原来「任意」的选择变成由证据驱动，让你不必先做大模型训练就能在尺度上做工程。数据缩放自然（只是指数有点怪）；模型缩放能省下大量试错；缩放本身是一种相当稳健的预测工具。

![收束：用小模型决定优化器与架构，并做资源权衡](../slides/09/09-01-16-48.webp)

**图：`09-01-16-48.jpg`（01:16:48）。** *Log-linearity extends to model parameters and compute!* 两框：基于小模型选优化器、架构和模型大小；以及在「更大模型 vs 更多数据」之间做聪明的资源权衡。

下一讲是 Percy 的推理；再下一讲回到更进阶、更「niche」的 scaling 题目。

## 工程经验

- **不要在即将花费数百万美元的大运行上调超参。** 把调参放在小规模，再靠一条被你验证过的规则外推。Scaling law 是这个工程流程的名字，不是神秘的自然法则。
- **先相信规律，再谈外推。** 规律是被工程出来的：横轴要选对（总参数还是非 embedding、是否计入最后一层）、超参要接近你真正想放大的配方（warmup、batch、学习率）。配方不对，定律就是坏的下界。
- **多数干预改的是截距，不是斜率。** 数据配比、正则、集成、甚至 SGD→Adam，常常如此。若斜率真的不变，小规模上的最优配比可以直接放大——DataDecide 支持这一点；理想化的 mixing-law 外推在实践里往往更吵。
- **困惑度上的冠军不必是下游冠军。** 把 scaling 做在低方差的上游指标上，另外论证迁移；不要只把「困惑度很好」的模型丢给后训练。
- **临界 batch 是系统问题，不只是优化问题。** 数据并行想要大 batch，但过了噪声尺度就进入偏差受限。操作上：选定目标损失，扫 batch，拟合 \(S_{\min},E_{\min}\)，取 \(B_{\mathrm{crit}}=E_{\min}/S_{\min}\)；目标损失越低，临界 batch 越大。屏幕拟合是 \(B_{\mathrm{crit}}=2.1\times 10^{8}\,L^{-4.8}\)（WebText2）。
- **学习率有两条都能工作的路：μP 把最优点钉住，或用缩放实验预测最优点如何移动。** 两种都有大规模成功案例。细节见第 11 讲。
- **Chinchilla 的 20:1 不是部署答案。** 它回答的是训练算力最优。服务主导时应该过训练（屏幕上从 GPT-3 的 2 tokens/param 走到 Llama 3 70B 的 215）。方法 1 和 2 在他们的预算上给出 67B 与 63B，彼此接近；不要单独迷信方法 3 的原始拟合。
- **IsoFLOP 是好默认：** 固定算力，扫你真正关心的自由度（模型–数据、稀疏度、甚至扩散模型）。
- **窄算力窗口里不要对函数形式过度自信。** 局部都像直线。轴如果看起来是线性的，先确认是不是已经在 log 或倍增坐标上。
- **数据过滤和「高质量」随尺度而变。** 算力小就滤得狠；算力大就松过滤、避免在过小的高质量集合上过度重复。重复方面，Muennighoff 等的图给出约 4 epoch 几乎无损、40 epoch 近似无用的定性边界，并用 \(D'\) 公式修正有效数据量。

## 数字核对与口播勘误

- 开场硬件是 **一万张 B200、一个月**，不是口误成别的代数。
- Kaplan 语言建模数据律：\(L=(D/5.4\cdot 10^{13})^{-0.095}\)。
- 均值估计：\(\mathbb{E}[(\hat\mu-\mu)^2]=\sigma^2/n\)，\(\log(\mathrm{Error})=-\log n+2\log\sigma\)。
- 非参数 \(d\) 维：\(\mathrm{Error}=n^{-1/d}\)，\(y=-(1/d)x+C\)；2 维盒子边长 \(n^{-1/4}\)。
- 层数：1 vs 2 差别巨大；\(10^7\) 参数以下再加层收益递减。宽高比约 \(d_{\mathrm{model}}/n_{\mathrm{layer}}\approx 100\)；屏幕还给出 22% 算力 ≈ 1% 损失、宽高比可差 40 倍、\((6,4288)\) 相对 \((48,1600)\) 在 3% 内。
- 临界 batch：\(B_{\mathrm{crit}}=E_{\min}/S_{\min}\)，约 2× 步数 / pass；拟合 \(2.1\times 10^{8}\ \mathrm{tokens}\cdot L^{-4.8}\)；\(C_{\min}(C)=C/(1+B/B_{\mathrm{crit}}(L))\)（当 \(B\ll B_{\mathrm{crit}}\)）。
- Kaplan 联合处方：\(N_{\mathrm{opt}}=C^{0.73}\)、\(D_{\mathrm{opt}}=C^{0.27}\)（口播曾说反，已当场纠正）。Rosenfeld：\(n^{-\alpha}+m^{-\beta}+C\)；Kaplan：\([m^{-\alpha}+n^{-1}]^{\beta}\)。
- Chinchilla 表：方法 1 的 \(a,b=0.50,0.50\)；方法 2 的 \(0.49,0.51\)；方法 3 的 \(0.46,0.54\)（区间见上表）。口播：方法 1 给出 **67B**，方法 2 给出 **63B**。方法 3 图注在 Gopher 预算上投影约 **40B**。
- 代币/参数：屏幕 GPT-3 是 **2**，口播说 3，采用 2。其后 20 / 22 / 29 / 110 / 215。
- Pearce–Song 起始拟合：\(482/N_T^{0.35}+2085/D^{0.37}+1.82\)；总参数指数约 0.51，非 embedding 约 0.78。
- 论文年份与姓名以屏幕为准：Banko and Brill '01、Kolachina 2012、Hestness 2017、Kaplan 2020/2021、Rosenfeld 2020、Yang 2022、Tay 2022/2023、Yao 2024、Besiroglu 2024、Abnar 等（MoE）、Gulrajani+ 2023（扩散 IsoFLOP）、Muennighoff 等（数据受限）。

## 本讲未展开、下一讲会继续的内容

- **muP 的推导、稳健性、以及和现代技术报告里学习率选择的对照**，明确留到第 11 讲（进阶 scaling：开源模型报告、初始化、优化器）。
- Method 1 的下包络图、Method 2 的 IsoFLOP 凸曲线：口播讲了 67B / 63B 和操作步骤，但课堂机位在那两段没有给出可嵌的干净全屏幻灯片。
- 无限算力下集成、过滤随尺度变松的具体曲线，课上有图，成片多为讲者画面，这里用口播和数据重复那一页的公式代替。
- 下一讲是 **Percy Liang，Inference**；scaling 的 case study 在第 11 讲回来。
