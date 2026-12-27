# 李宏毅 ML Next Step 专题 02：异常检测（Anomaly Detection, Part 1/7–7/7）完整学习笔记

> **课程来源**：李宏毅（Hung-yi Lee）Machine Learning Next Step 播放列表第 02–08 集（共 7 集，总时长约 76 分钟）  
> **涵盖视频**：
> - Part 1/7：[Anomaly Detection (1/7)](https://www.youtube.com/watch?v=gDp2LXGnVLQ)（13:23）—— 问题定义、应用场景、为何不能直接做二元分类、任务分类体系
> - Part 2/7：[Anomaly Detection (2/7)](https://www.youtube.com/watch?v=cYrNjLxkoXs)（14:09）—— 有标签情形（Case 1）：基于分类器信心分数的异常检测（辛普森家庭实战）
> - Part 3/7：[Anomaly Detection (3/7)](https://www.youtube.com/watch?v=ueDlm2FkCnw)（14:05）—— 完整流程（Training / Dev / Testing）、评估指标陷阱、混淆矩阵、Cost Table 与 AUC
> - Part 4/7：[Anomaly Detection (4/7)](https://www.youtube.com/watch?v=XwkHOUPbc0Q)（04:07）—— 基于分类器方法的潜在缺陷（决策边界外强特征、捷径特征）与 OOD / GAN 进阶方向
> - Part 5/7：[Anomaly Detection (5/7)](https://www.youtube.com/watch?v=Fh1xFBktRLQ)（12:18）—— 无标签情形（Case 2）：Twitch Plays Pokémon 网络小白检测与概率分布建模思路
> - Part 6/7：[Anomaly Detection (6/7)](https://www.youtube.com/watch?v=LmFWzmn2rFY)（12:20）—— 最大似然估计（Maximum Likelihood）与多元高斯分布（Gaussian Distribution）异常检测
> - Part 7/7：[Anomaly Detection (7/7)](https://www.youtube.com/watch?v=6W8FqUGYyDo)（06:02）—— 高维特征扩展（5 维玩家向量）、Auto-encoder 重建误差、One-class SVM、Isolation Forest 与全系列总结

---

## 全课知识总览

本专题围绕一个极其根本却在常规监督学习中容易被忽略的问题展开：**如何让机器学习系统“知道自己不知道”**。全系列 7 集按照“**问题定义 → 有标签方法与评估 → 缺陷与进阶 → 无标签生成式建模 → 高维扩展与经典/深度算法展望**”的脉络层层递进：

1. **核心哲学与形式化定义（Part 1）**：异常检测并非只找“坏东西”，而是寻找与训练数据分布不同的样本（亦称 Outlier / Novelty / Exception Detection）；由于异常类别无法穷举且极难收集，**不能简单视为普通二元分类**。
2. **有标签情形（Case 1：With Classifier，Part 2–4）**：当训练数据自带细粒度类别标签时，可先训练多分类器，再利用其输出的 **Confidence Score（如最大 Softmax 概率或负熵）** 与阈值 $\lambda$ 判断是否异常；这类任务也称 **Open-set Recognition（开集识别）**。同时深入剖析为何 **Accuracy 在极度类别不平衡下完全失效**，必须依赖 **Dev Set、False Alarm / Missing 权衡、Cost Table 或排序指标 AUC**；并揭示分类器方法只关注“区分已知类别特征”而带来的致命盲区。
3. **无标签情形（Case 2：Without Labels，Part 5–7）**：当手头只有一堆无标签数据（纯净 Clean 或含少量污染 Polluted）时，核心思路是估计数据的概率密度 $f_\theta(x)$。通过 **Maximum Likelihood Estimation（MLE）** 拟合 **多元高斯分布**，得到均值 $\mu^*$ 与协方差矩阵 $\Sigma^*$ 的闭式解，用等高线阈值 $\lambda$ 划分正常与异常；最后推广至高维特征，并概览 **Auto-encoder 重建误差**、**One-class SVM** 与 **Isolation Forest**。

---

## Part 1/7：问题定义、应用场景与任务分类

### 1.1 异常检测的核心思想：“知之为知之，不知为不知”

课程开篇引用《论语·为政》中孔子对子路说的话——**“知之为知之，不知为不知，是知也”**。在常规机器学习中，无论输入什么奇怪样本，模型往往都会强行输出一个预测结果；而 **Anomaly Detection（异常检测）** 的核心目标，正是**让机器有能力意识到“这个东西我没见过、我不知道”**。

![Anomaly Detection 课程封面：引用论语知之为知之不知为不知是知也](slides/p1_01_cover_anomaly_detection.webp)

### 1.2 问题形式化（Problem Formulation）

给定一组训练数据 $\{x^1, x^2, \dots, x^N\}$：
- **符号约定**：本课程习惯用**上标**（如 $x^1, x^2, \dots, x^N$）表示**完整的单个样本对象**，用**下标**（如 $x_1, x_2$）表示**该样本向量中的某一个维度/特征分量**。
- **目标函数**：机器学习本质上是寻找一个函数。在异常检测中，我们要找一个 **Anomaly Detector** 函数，当输入一个新样本 $x$ 时，判断 $x$ 是否与训练数据“相似（similar）”：
  - 若 $x$ **与训练数据相似** $\rightarrow$ 输出 **normal（正常）**；
  - 若 $x$ **与训练数据不同** $\rightarrow$ 输出 **anomaly（异常）**。

**关键术语辨析**：
虽然中文译为“异常检测”，容易让人误以为只能用来找“坏的、出错的”样本，但实际上 **Anomaly Detection 的本质只是找出“与训练数据不一样的东西”**，这个不一样的东西既可能是极坏的，也可能是极好的或全新的发现。因此在不同研究领域，同一套技术常有不同称呼：
- **Outlier Detection**（离群点检测）
- **Novelty Detection**（新奇性检测，偏正面含义，寻找新事物）
- **Exception Detection**（例外检测）

至于**“什么才叫像（similar）”**，正是异常检测领域的核心研究问题——**不同的算法本质上就是用不同的数学方式来定义“像”与“不像”**。

![Problem Formulation：输入与训练数据相似判为 normal，不同判为 anomaly](slides/p1_02_problem_formulation.webp)

### 1.3 什么是异常？（What is Anomaly?）

**“异常”并不是样本固有的绝对属性，而是完全取决于你提供给机器什么样的训练数据（Training Data）**。李宏毅老师用三组宝可梦 / 数码宝贝的对比直觉地说明了这一点：

1. **训练集全是雷丘**：如果给机器看很多只雷丘，那么出现一只**皮卡丘**时，皮卡丘就是 **anomaly**。
2. **训练集全是皮卡丘**：反过来，如果给机器看很多只皮卡丘，那么出现一只**雷丘**时，雷丘就变成了 **anomaly**。
3. **训练集是各类宝可梦（皮卡丘、雷丘、水箭龟等）**：此时只要是宝可梦都算正常，而出现一只**数码宝贝（亚古兽，外形虽像喷火龙但并非宝可梦）**或任何非宝可梦的物体，就属于 **anomaly**。

![What is Anomaly：三组宝可梦与数码宝贝案例说明异常完全取决于训练数据](slides/p1_03_what_is_anomaly.webp)

### 1.4 典型应用场景（Applications）

异常检测在工业界与科研界有大量高价值应用，PPT 给出了三个经典场景及对应公开数据集：

1. **金融欺诈检测（Fraud Detection）**
   - **训练数据**：大量正常的信用卡刷卡交易记录（通常金额较小、频率较低）。
   - **检测目标 $x$**：新交易是否为**盗刷/欺诈行为**（例如短时间内连续出现多笔极高金额消费）。
   - **公开数据集**：
     - Kaggle PaySim：`https://www.kaggle.com/ntnu-testimon/paysim1/home`
     - Kaggle Credit Card Fraud：`https://www.kaggle.com/mlg-ulb/creditcardfraud/home`
2. **网络入侵检测（Network Intrusion Detection）**
   - **训练数据**：正常的网络连接流量记录。
   - **检测目标 $x$**：新的连接是否为**网络攻击行为**。
   - **公开数据集**：
     - KDD Cup 1999：`http://kdd.ics.uci.edu/databases/kddcup99/kddcup99.html`
3. **医疗癌细胞检测（Cancer Detection）**
   - **训练数据**：正常细胞的特征数据（如细胞核大小、分裂频率等）。
   - **检测目标 $x$**：新样本是否为有问题的**癌细胞**。
   - **公开数据集**：
     - UCI / Kaggle Breast Cancer Wisconsin：`https://www.kaggle.com/uciml/breast-cancer-wisconsin-data/home`

![Applications：欺诈检测、网络入侵检测与癌细胞检测及数据集链接](slides/p1_04_applications.webp)

### 1.5 为什么不能直接当成二元分类（Binary Classification）？

一个非常自然的想法是：既然我们有正常数据 $\{x^1, x^2, \dots, x^N\}$ 作为 **Class 1**，再收集一批异常数据 $\{\tilde{x}^1, \tilde{x}^2, \dots, \tilde{x}^{\tilde{N}}\}$ 作为 **Class 2**，直接训练一个 **Binary Classifier（二元分类器）** 不就结了吗？（老师还幽默地放了一张《少林足球》“大家可以回家啦”的梗图，随即反转指出问题绝没这么简单。）

**异常检测不能简单归约为普通二元分类的两个根本原因**：

1. **异常无法被视为一个封闭、可穷举的类别（Cannot be considered as a class）**：
   - 假设正常样本 $x$ 是“宝可梦”，那么异常样本 $\tilde{x}$ 是“所有**不是宝可梦**的东西”——数码宝贝、凉宫春日、甚至随便一个茶壶全都是异常！
   - 世界上“非宝可梦”的变化范围无穷无尽，**根本无法穷举，也无法刻画整个 Class 2 的数据分布**，因此把所有异常强行归为单一类别在概念和分布上都是不成立的。
2. **现实中极难收集到足够且有代表性的异常样本（Difficult to find anomaly）**：
   - 收集正常数据通常很容易（银行每天都有海量正常刷卡记录），但收集异常数据往往非常困难。
   - 即使发生了盗刷，银行在事发当下也未必立刻知道它是欺诈（甚至很多欺诈记录混在正常数据里），导致正负样本极度匮乏且分布不完整。

因此，异常检测是一个**独立且仍在持续活跃演进的研究主题**。

![Binary Classification：为何异常检测不能直接当作普通二元分类](slides/p1_05_why_not_binary_classification.webp)

### 1.6 异常检测问题的两大分类（Categories）

根据训练数据 $\{x^1, x^2, \dots, x^N\}$ 是否附带额外标签，课程将异常检测划分为两大类场景：

1. **有标签（With labels：$\{\hat{y}^1, \hat{y}^2, \dots, \hat{y}^N\}$）**：
   - 每个正常训练样本 $x^n$ 都有其对应的细粒度类别标签 $\hat{y}^n$，因此我们可以用生成式模型、Logistic Regression 或 **Deep Learning** 等方法先训练一个多分类器 **Classifier**。
   - 注意：**训练集中没有任何样本的标签叫 `unknown`**，但我们希望训练出的分类器在测试时看到未知类别样本时，能够主动输出 `unknown`。
   - 这类问题在学术界又被称为 **Open-set Recognition（开集识别）**——模型不再是封闭世界（Closed-set）里的死板分类器，而是“开放的”，能识别自己从未见过的类别。
2. **无标签（Without labels）**：
   - 只有一堆裸数据 $\{x^1, x^2, \dots, x^N\}$，没有任何类别标注。按数据纯净度又分为两种情况：
     - **Clean（纯净）**：所有训练数据 100% 都是正常样本；
     - **Polluted（受污染）**：**更贴近真实世界的情形**——训练数据中混杂了极少量（如 1% 或 0.1%）未被察觉的异常样本（例如银行把所有交易记录当正常数据拿去训练，其中难免混入未被发现的盗刷记录）。

![Categories：有标签 Open-set Recognition 与无标签 Clean 和 Polluted 分类](slides/p1_06_categories.webp)

---

## Part 2/7：Case 1（有标签）——基于分类器信心分数的异常检测

### 2.1 实战案例：辛普森家庭角色检测

在 Case 1 中，我们的任务是：**判断一张输入图片中的人物是否来自《辛普森家庭》（The Simpsons）**。
- 正常样本 $x^1, x^2, x^3, x^4, \dots$ 是《辛普森家庭》角色图片（黄皮肤、鸭子嘴特征鲜明），且每张图都带有角色姓名标签：$\hat{y}^1 = \text{霸子（Bart）}$、$\hat{y}^2 = \text{丽莎（Lisa）}$、$\hat{y}^3 = \text{荷马（Homer）}$、$\hat{y}^4 = \text{美枝（Marge）}$ 等。
- 非辛普森人物（例如凉宫春日）则属于异常样本。

李宏毅老师直接使用 Kaggle 上由一位热心粉丝人工从动画中逐帧剪裁标注的现成数据集与预训练分类器进行真实实验（数据源：`https://www.kaggle.com/alexattia/the-simpsons-characters-dataset/`）。

![Example Application：辛普森家庭角色分类器训练数据与标签](slides/p2_01_simpsons_example_classifier.webp)

该现成模型覆盖 **18 个辛普森主要角色**，在其附带的测试集（共 **890 张**图片）上总体 **Precision 高达 0.96（96%）**（例如 Chief Wiggum 1.00、Kent Brockman 1.00、Apu 0.98、Comic Book Guy 0.98、Marge 0.98、Bart 0.94、Homer 0.94、Lisa 0.92、Ned Flanders 0.89 等）。

![Kaggle 辛普森角色分类器在 890 张测试集上的 Precision 与 Support 表](slides/p2_02_simpsons_classifier_precision.webp)

### 2.2 如何用分类器做异常检测？（How to use the Classifier）

我们不仅让分类器输出预测类别 $y$，还要让它同时输出一个**信心分数（Confidence Score）$c(x)$**，表示分类器对自己当前预测结果的把握程度。

设定一个阈值 $\lambda$（通常通过后续介绍的 Dev Set 来确定），异常检测函数 $f(x)$ 定义为：

$$f(x) = \begin{cases} \text{normal}, & c(x) > \lambda \\ \text{anomaly}, & c(x) \le \lambda \end{cases}$$

- 当 $c(x) > \lambda$ 时，分类器非常有信心，判定为**正常（来自辛普森家庭）**；
- 当 $c(x) \le \lambda$ 时，分类器很犹豫、没有信心，判定为**异常（不是辛普森家庭人物）**。

![How to use the Classifier：输出类别与信心分数及阈值判定公式](slides/p2_03_how_to_use_classifier.webp)

### 2.3 如何计算信心分数？（How to estimate Confidence）

深度学习多分类器的最后一层通常是 **Softmax Layer**，其输出是一个跨越所有已知类别的概率分布 $p = (p_1, p_2, \dots, p_K)$：
- **定性直觉**：
  - 输入**正常样本（霸子）**时，输出分布高度集中于单一类别（霸子 `0.97`、丽莎 `0.01`、荷马 `0.01`、美枝 `0.01`）$\rightarrow$ **Very Confident（Normal）**；
  - 输入**异常样本（凉宫春日）**时，模型从未见过，输出分布趋于均匀（霸子 `0.24`、丽莎 `0.26`、荷马 `0.25`、美枝 `0.25`）$\rightarrow$ **Not Confident（Anomaly）**。
- **定量化方法**：
  1. **最大概率值（Maximum Softmax Score）**：直接取输出分布中的最大值作为信心分数：
     $$c(x) = \max_k \, p(y=k \mid x)$$
     上例中霸子得分为 **0.97**，凉宫春日得分为 **0.26**。
  2. **负熵（Negative Entropy）**：利用信息熵衡量概率分布的“混乱/均匀程度”：
     $$H(p) = -\sum_{k=1}^{K} p_k \log p_k, \qquad c(x) = -H(p) = \sum_{k=1}^{K} p_k \log p_k$$
     分布越均匀，熵 $H(p)$ 越大，负熵 $-H(p)$ 越小，代表信心越低；反之分布越尖锐，熵越小，信心越高。
- **经验结论**：后续实验采用最直观的 **Maximum Score**。老师特别指出，**从文献来看，不同信心分数定义（Max Score vs Negative Entropy 等）之间的实际性能差异通常没有想象中那么大**。

![How to estimate Confidence：霸子 0.97 与凉宫春日 0.26 的输出分布对比](slides/p2_04_how_to_estimate_confidence.webp)

### 2.4 真实图片实测与“柯阿三”现象

老师从网上随机抓取了训练集以外的真实图片，直接喂给辛普森分类器观察输出：

- **正常样本（辛普森角色）**：
  - **荷马**：荷马 **1.00**（100% 确信，其余全为 0）。
  - **霸子**：霸子 **0.81**、郭董（Mr. Burns）`0.12`。
- **异常样本（非辛普森角色与真人）**：
  - **中野三玖（动漫角色）**：柯阿三（Apu）**0.34**、陈趾咸（Chief Wiggum）`0.31`、鲁肉王（Moe）`0.10`——信心分数明显偏低。
  - **李宏毅老师本人照片（真人）**：柯阿三 **0.63**、宅神/宅王（Comic Book Guy）`0.08`、小丑阿基（Krusty）`0.04`、孔龙金 `0.03`——同样显著低于正常角色。

![实测结果：荷马 1.00、霸子 0.81、三玖 0.34 与李宏毅 0.63](slides/p2_05_real_test_cases_base.webp)

- **惊人的反例与原因剖析**：
  - 当输入**凉宫春日**时，分类器竟然给出了 **柯阿三 = 0.99** 的超高信心！
  - 更有趣的是，**几乎所有非辛普森人物（三玖、李宏毅、凉宫春日），排名第一的预测类别全都是“柯阿三（Apu）”**！
  - **背后的原因**：在《辛普森家庭》里，绝大多数角色都是黄皮肤，而**柯阿三是极少数不是黄脸（棕色皮肤）的角色**；分类器看到“不是黄脸”的人，加上凉宫春日棕色的头发与柯阿三肤色相近，就极易将其归类为柯阿三。

![实测反例：凉宫春日被高信心误判为柯阿三 0.99 及原因图解](slides/p2_06_real_test_case_haruhi.webp)

### 2.5 大规模数据统计分布对比

光看个例不够严谨，老师进一步做了大规模统计实验：
- **辛普森测试集（数千张正常角色图片）**：信心分数分布呈现出**极其尖锐的峰，几乎全部紧贴在 1.0 附近**（图中细小的红点是分类错误但仍属辛普森角色的样本，其信心略低，但整体蓝柱几乎全部压在 1.0）。
- **其他动漫角色（15,000 张异常图片）**：分布平缓得多，广泛铺开在 `0.2` 到 `1.0` 之间。虽然在 `1.0` 附近仍有一根约 1,400 张的柱子，但在 15,000 张总样本中**仅占约 10%**，绝大多数异常图片的信心分数都明显低于正常样本。

**极重要的工程建议**：
很多同学觉得“拿现成分类器的最大概率做异常检测”听起来太简单、太“弱”而不屑一顾；但李宏毅老师强烈强调：**如果你手头已经有一个现成的分类器，这绝对应该是你第一个要尝试的 Baseline！它虽然极其简单，但实战效果往往远比想象中强得多。**

![大规模分布对比：辛普森角色几乎全在 1.0，15000 张动漫角色仅约 10% 接近 1.0](slides/p2_07_confidence_distributions.webp)

### 2.6 进阶展望：端到端输出信心分数的网络（Outlook: Network for Confidence Estimation）

除了“先训练普通分类器、再从 Softmax 后处理提取信心分数”之外，还可以**在训练阶段直接让神经网络同时学习输出分类概率 $p$ 和信心分数 $c \in [0, 1]$**：
- **参考文献**：Terrance DeVries, Graham W. Taylor, *Learning Confidence for Out-of-Distribution Detection in Neural Networks*, arXiv 2018.
- **核心思路（见 PPT 公式）**：网络在末端分出两个分支，分别输出类别概率分布 $p$ 与标量信心 $c$，训练时通过加权插值 $p' = c \cdot p + (1 - c)\,y$（其中 $y$ 为真实 one-hot 标签）允许网络在“没把握时向真实标签求助”，并配合对 $c$ 的惩罚项，使网络学会准确估计自身信心。

![Outlook: Network for Confidence Estimation，DeVries and Taylor 2018 架构图](slides/p2_08_outlook_confidence_network.webp)

---

## Part 3/7：完整工作流与异常检测的评估方法

### 3.1 完整数据划分与框架（Example Framework）

在实际搭建有标签异常检测系统时，**Training Set、Dev Set、Testing Set 的标签形态截然不同**，切勿混淆：

1. **Training Set（训练集）**：
   - **数据内容**：**只有正常样本**（如大量辛普森角色图片 $x$）。
   - **标签形式**：细粒度类别标签 $\hat{y}$（是辛普森里的哪一个角色）。
   - **用途**：训练多分类器，从而得到信心打分函数 $c(x)$，构建 $f(x) = \text{normal if } c(x) > \lambda \text{ else anomaly}$。
2. **Dev Set（验证集 / 开发集）**：
   - **数据内容**：**必须同时包含正常样本与异常样本**（既有辛普森人物，也有非辛普森人物），以真实模拟测试环境。
   - **标签形式**：**二元异常标签**（“是否来自辛普森家庭”），**不需要**知道具体是辛普森里的哪一个角色。
   - **用途**：在 Dev Set 上计算系统性能，并据此**调节阈值 $\lambda$ 及其他超参数**，避免在 Testing Set 上过拟合。
3. **Testing Set（测试集）**：
   - 输入未见过的图片 $x$，系统上线输出“来自辛普森家庭”或“非辛普森家庭”。

![Example Framework：Training Set、Dev Set 与 Testing Set 的分工与标签差异](slides/p3_01_example_framework.webp)

### 3.2 为什么 Accuracy（准确率）不是好指标？

老师用一组真实跑出来的模拟 Dev Set 数据演示评估过程：**100 张辛普森正常图片（蓝色） + 5 张非辛普森动漫异常图片（红色）**。

先看数据分布中的两个有趣现象：
- 100 张正常图片中，绝大多数（**75% 以上**）的信心分数都 **$> 0.998$**，几乎紧贴 `1.0`；只有 1 张（辛普森老爷爷）信心异常偏低（约 `0.3`）。
- 5 张异常图片依次是：看起来像安娜贝尔的初音（低分）、两张《库洛魔法使》小樱、凉宫春日，以及最高分的《魔法少女奈叶》（可能因为拿了黄色魔杖，信心高达 **`0.998`**）。
- **重要直觉**：很多人实战中看到异常样本拿到 `0.99` 就慌了，觉得方法失效了；但**信心分数是相对的**——只要绝大多数正常样本都在 `0.999` 或 `1.0`（超过 `0.998`），把阈值切在 `0.998` 附近依然能把两者分开！

**Accuracy 的致命陷阱**：
在异常检测中，**正常样本与异常样本的比例极度悬殊**（本例是 100:5，在金融反欺诈中甚至是 10,000:1）。
- 假设我们把阈值 $\lambda$ 设在 `0.3` 以下——此时**系统什么事都没干，把全部 105 张图一律判为“正常”**。
- 它犯了 5 个错误（漏掉全部 5 个异常），对了 100 个，准确率高达：
  $$\text{Accuracy} = \frac{100}{100 + 5} = 95.2\%$$
- **结论**：**Accuracy is not a good measurement! A system can have high accuracy, but do nothing.**（一个什么都不做的废柴系统也能刷出极高的准确率！）

![Evaluation：100 张正常图与 5 张异常图下，全判正常也有 95.2% 准确率](slides/p3_02_evaluation_accuracy_pitfall.webp)

### 3.3 两种错误（False Alarm vs Missing）与阈值移动

异常检测中存在性质截然不同的**两种错误**：
- **False Alarm（误报 / 假警报，False Positive）**：原本是**正常（Normal）**样本，却被误判为**异常（Detected）**。
- **Missing（漏报，False Negative）**：原本是**异常（Anomaly）**样本，却没被检测出来（**Not Det**）。

通过移动阈值 $\lambda$，我们在 Dev Set 上得到两个截然不同的混淆矩阵：

| 设定 | 阈值 $\lambda$ 位置 | Anomaly 被检出 (TP) | Anomaly 漏报 / Missing (FN) | Normal 误报 / False Alarm (FP) | Normal 正确放行 (TN) | 总错误数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **系统一（左表）** | $\lambda \approx 0.52$ | **1** | **4** | **1**（老爷爷） | **99** | 5 |
| **系统二（右表）** | $\lambda \approx 0.82$ | **2**（初音 + 小樱） | **3** | **6** | **94** | 9 |

直觉上左表总错误数（5 个）少于右表（9 个），左表似乎更好——但**真的如此吗？**

![移动阈值 lambda 与两个系统的 2x2 混淆矩阵对比](slides/p3_03_threshold_confusion_matrices.webp)

### 3.4 代价矩阵（Cost Table）与排序指标（AUC）

**哪个系统更好，完全取决于你的具体业务场景中“False Alarm 更严重”还是“Missing 更严重”**。因此工程上常引入 **Cost Table（代价表）** 为不同错误赋予不同罚分：

1. **Cost Table A（严惩误报：False Alarm 扣 100 分，Missing 扣 1 分）**：
   - 适用场景：例如垃圾邮件拦截或用户体验敏感的拦截，误杀正常用户代价极高。
   - 系统一总代价：$4 \times 1 + 1 \times 100 = \mathbf{104}$（**胜**）
   - 系统二总代价：$3 \times 1 + 6 \times 100 = \mathbf{603}$
2. **Cost Table B（严惩漏报：Missing 扣 100 分，False Alarm 扣 1 分）**：
   - 适用场景：例如**癌症筛查**——把健康人误报成疑似癌症（False Alarm），患者去别家医院复查即可排除，顶多几周心情不好，尚可接受；但如果把真正的癌症患者漏诊（Missing），后果极其致命，必须给极高代价！
   - 系统一总代价：$4 \times 100 + 1 \times 1 = \mathbf{401}$
   - 系统二总代价：$3 \times 100 + 6 \times 1 = \mathbf{306}$（**胜**）

**免阈值的排序评估指标（Ranking Metrics）**：
如果在模型研发阶段还不希望过早锁死单一阈值 $\lambda$，学术界和工业界常用 **AUC（Area Under ROC Curve）** 等基于排序的指标：将测试集所有样本按照模型输出的异常分数从“最可能是异常”到“最可能是正常”排序，直接评估排序质量，而无需预先指定阈值。

![Cost Table A 与 Cost Table B 下的总代价对比及 AUC 排序指标说明](slides/p3_04_cost_tables_and_auc.webp)

---

## Part 4/7：分类器方法的潜在问题与进阶方向

### 4.1 致命盲区一：远离决策边界的“强特征”异常样本

尽管直接用分类器信心分数是一个很强的 Baseline，但它并非完美。用**猫狗二元分类器**可以极清晰地看穿其几何本质：
- 分类器学到一条区分“猫特征”与“狗特征”的**决策边界（Decision Boundary）**。
- 当输入**草泥马（羊驼）**或**马来貘**时，它们既不太像猫也不太像狗，被映射到决策边界附近 $\rightarrow$ 信心分数低 $\rightarrow$ 成功检出异常。
- **但当输入老虎或狼时呢？** 老虎在“猫科特征”上甚至**比猫还像猫**，狼在“犬科特征”上甚至**比狗还像狗**！它们会落在远离决策边界的极深处，分类器反而会给出**极高的信心分数**，彻底漏报！

![Possible Issues：猫狗分类器决策边界示意图，老虎与狼远离边界反而获得高信心](slides/p4_01_possible_issues_cat_dog.webp)

### 4.2 致命盲区二：分类器只学“捷径特征”（涂黄脸实验）

分类器在训练时，只关心**能把训练集内部类别分开的判别特征**，而不会去建模正常数据的完整分布。李宏毅老师做了一个令人拍案叫绝的实证实验：
- 原图**三玖**被判为 `柯阿三 0.34`；
- 把三玖的**脸涂成黄色**后 $\rightarrow$ 信心飙升至 **`宅神 0.82`**；
- 再把三玖的**头发也涂成黄色**后 $\rightarrow$ 信心直接打满 **`丽莎 1.00`**！
- 把**李宏毅老师本人的脸和背景涂黄**后 $\rightarrow$ 分类器立刻以 **`0.88`** 的高信心认定他是 **`丽莎`**！

这充分暴露了判别式分类器的局限：**它抓住了“黄脸/黄发”这类强捷径特征，却根本没学到“画风、五官结构必须符合辛普森家庭整体分布”的约束**。

![Possible Issues：把三玖与李宏毅涂黄后，辛普森分类器信心暴增至 0.82、1.00 与 0.88](slides/p4_02_possible_issues_yellow_face.webp)

### 4.3 进阶解法：信心校准（Confidence Calibration）与 GAN 生成异常样本

如何弥补分类器对 OOD（Out-of-Distribution）样本盲目自信的缺陷？PPT 介绍了两篇 2018 年的代表性论文思路：

1. **同时训练分类与异常低信心（Confidence-calibrated Classifiers）**：
   - 若能拿到一部分异常样本，在训练目标中同时要求：看到正常样本时做准确分类且**高信心（低熵）**，看到异常样本时强制输出**低信心（高熵 / 接近均匀分布）**。
   - **参考文献**：Kimin Lee, Honglak Lee, Kibok Lee, Jinwoo Shin, *Training Confidence-calibrated Classifiers for Detecting Out-of-Distribution Samples*, ICLR 2018.
2. **用生成模型（GAN）合成“边界异常样本”**：
   - 既然真实异常样本极难收集，一个绝妙的思路是用 **GAN（Generative Adversarial Network）** 等生成模型自动制造异常数据。
   - **关键难点与约束（Constraint）**：不能直接用普通 GAN，因为普通 GAN 的目标是生成与真实正常数据一模一样的样本；必须施加特殊约束，让生成器刻意生成**“有点像正常数据、但又处在正常分布边界之外（不像真实数据）”的边界异常样本**，再拿这些生成的异常样本去教分类器输出低信心。
   - **参考文献**：Mark Kliger, Shachar Fleishman, *Novelty Detection with GAN*, arXiv 2018.

![To Learn More：Confidence-calibrated Classifiers (ICLR 2018) 与 Novelty Detection with GAN (arXiv 2018)](slides/p4_03_to_learn_more_ood_gan.webp)

---

## Part 5/7：Case 2（无标签）——Twitch Plays Pokémon 与概率建模

### 5.1 真实案例背景：Twitch Plays Pokémon（2014）

进入 **Case 2：Without Labels（无标签情形）**——我们只有一堆数据，没有类别标签，因此无法训练分类器。老师引入了一个极具趣味的真实案例：**Twitch Plays Pokémon（2014 年 2 月）**。
- 有人在 Twitch 直播间架设了一台《宝可梦》游戏，全世界观众（最高同时在线达**数万至八万人**）可以在右侧聊天室输入 `up / down / left / right / a / b / start` 等指令，共同操控同一个主角。
- 数万人同时抢手柄导致画面极度混乱、寸步难行（甚至因为大家频繁误按，主角不断打开背包掏出毫无作用的**螺旋化石 Helix Fossil**，玩家们干脆脑补出“螺旋神教”，每次卡关都说是“请示螺旋化石守护神的旨意”，还专门写了一首歌颂螺旋化石的歌）。

![Case 2 Without Labels：Twitch Plays Pokemon 直播游戏与右侧聊天室指令流](slides/p5_01_twitch_plays_pokemon.webp)

### 5.2 寻找网络小白（Troll）与有趣的社会学思考

游戏如此难以推进，大家怀疑是因为人群中混入了 **Troll（网络小白 / 捣乱者，英文原意为“山怪”）**：包括不会玩的玩家、单纯觉得乱按好玩的玩家，以及出于恶意不想让游戏通关的玩家。
- **异常检测建模假设**：假设**绝大多数玩家都是想正常通关的（Normal data）**，我们可以通过分析海量玩家的群体行为特征，找出行为偏离大众的“网络小白（Anomaly）”。
- **课上有趣的开放思考（“我们真的需要移除小白吗？”）**：
  - 也有观点认为“小白只是大家的幻想”——几万人想法本来就不统一，卡关很正常；
  - 更微妙的是，系统一次只采纳一条指令，如果你发出的指令几乎永远没被选中，正常人很快就会失去参与感而退出；**恰恰是因为大家相信“有小白在搞破坏”，才激发出团结一致用多数票抵挡小白的使命感**（“哪怕系统没选中我的指令，我至少稀释了小白被选中的概率”），游戏才得以持续下去！

![Twitch Plays Pokemon：为何游戏如此困难、Troll 定义与是否应移除小白的讨论](slides/p5_02_twitch_trolls.webp)

### 5.3 将玩家转化为特征向量（Feature Vector）

无论要不要封禁小白，我们都可以用真实数据做异常检测实验。老师从 GitHub 获取了真实开源数据集：`https://github.com/ahaque/twitch-troll-detection`（由当时尚未入读斯坦福李飞飞组的 Albert Haque 整理）。

要把每个玩家 $x$ 输入机器学习模型，首先必须把每个玩家表示为一个**特征向量（Feature Vector）** $x = [x_1, x_2]^T \in [0, 1]^2$：
- **$x_1$：说垃圾话的比例（Percent of messages that are spam）**——只有 `上下左右 / A / B / START` 等合法按键能控制游戏，发其他无关聊天内容都算垃圾话。
- **$x_2$：无政府状态下的发言比例（Percent of button inputs during anarchy mode）**——游戏有两种模式：
  - **无政府模式（Anarchy mode）**：系统不停从当前指令流中直接随机/实时抓取一条合法指令执行；
  - **民主模式（Democracy mode）**：每 20 秒统计一次得票最多的指令再执行。

![Problem Formulation：将每位 Twitch 玩家表示为二维特征向量与 GitHub 数据源](slides/p5_03_twitch_feature_vector.webp)

### 5.4 无标签异常检测的概率建模框架

没有分类器就没有 Confidence Score，那用什么来替代？答案是**概率模型 $P(x)$**：
- 假设训练数据 $\{x^1, x^2, \dots, x^N\}$ 是由某个未知的潜在概率分布 $P(x)$ 生成的（Generated from $P(x)$）。
- 如果能根据训练数据估计出 $P(x)$，那么对任何新样本 $x$：
  - **$P(x) \ge \lambda \rightarrow$ normal（正常）**（高概率区域，代表常见玩家行为）；
  - **$P(x) < \lambda \rightarrow$ anomaly（异常）**（低概率区域，代表罕见/古怪玩家行为）。
- 阈值 $\lambda$ 同样由 Dev Set 决定。

![Problem Formulation：基于概率分布 P(x) 与阈值 lambda 的无标签异常检测框图](slides/p5_04_probabilistic_formulation.webp)

### 5.5 真实二维数据分布与反直觉发现

将真实玩家按 $x = [x_1, x_2]^T$ 画成二维散点图与两个维度的边际直方图，出现了两个非常有意思的数据洞察：
1. **说垃圾话比例 $x_1$（下方直方图）**：峰值并**不是 0%**——绝大多数玩家或多或少都会发一些垃圾话，人数最多的区间落在 **`0.1–0.2`（10%–20%）** 左右。
2. **无政府状态发言比例 $x_2$（左侧直方图）**：**反直觉地，绝大多数玩家有约 80%（`0.8` 附近）的发言都在无政府模式下进行**！
   - **原因**：官方中途加入民主模式后遭到大量玩家强烈抗议，而“切换无政府/民主”本身也需要投票，最终整场游戏绝大多数时间都处于无政府模式。
   - **推论**：一个不挑时机的普通玩家，自然有 ~80% 的输入发生在无政府模式；反而那些**专门挑民主模式疯狂发言的人**更可疑——因为民主模式靠投票计数，捣乱者必须拼命刷票才能洗掉正常玩家的共识！

虽然从散点图上肉眼就能分辨左上角密集群是 **$P(x)$ large（正常）**、右侧和下方稀疏区是 **$P(x)$ small（异常）**，但遇到两个边缘玩家时——例如“60% 垃圾话 + 80% 无政府” vs “50% 垃圾话 + 20% 无政府”——肉眼无法判断谁更异常，因此**必须建立严格的数值化概率模型**。

![真实玩家二维散点图与边际直方图：标注 P(x) large 与 P(x) small 区域](slides/p5_05_2d_distribution_histograms.webp)

---

## Part 6/7：最大似然估计（MLE）与多元高斯分布建模

### 6.1 最大似然估计（Maximum Likelihood Estimation）

我们假设观测到的 $N$ 个训练样本 $\{x^1, x^2, \dots, x^N\}$ 独立采样自一个参数化的**概率密度函数（Probability Density Function, PDF）** $f_\theta(x)$：
- 参数 $\theta$ 决定了 $f_\theta(x)$ 的形状，目前未知，需要从训练数据中反推出来。
- **严谨提示**：严格来说，$f_\theta(x)$ 输出的是**概率密度（probability density）**而非离散概率，因此它的取值**并不局限于 $[0, 1]$，完全有可能大于 1**（不过在直觉上可以类比成“采样到 $x$ 的可能性大小”）。

**似然函数（Likelihood）**：衡量在给定参数 $\theta$ 下，整套训练数据集 $\{x^1, x^2, \dots, x^N\}$ 被一起生成出来的可能性：

$$L(\theta) = f_\theta(x^1)\, f_\theta(x^2) \cdots f_\theta(x^N) = \prod_{n=1}^{N} f_\theta(x^n)$$

**最大似然目标**：在所有可能的参数 $\theta$ 中，寻找能使 $L(\theta)$ 最大的那一组最优参数 $\theta^*$：

$$\theta^* = \arg\max_\theta L(\theta)$$

![Maximum Likelihood：概率密度函数、似然函数连乘与 argmax 目标](slides/p6_01_maximum_likelihood.webp)

### 6.2 多元高斯分布（Multivariate Gaussian Distribution）

实际应用中，最经典、最常用的概率密度函数假设就是**多元高斯分布（Multivariate Gaussian Distribution）**。此时未知参数 $\theta$ 具体化为**均值向量 $\mu$** 与**协方差矩阵 $\Sigma$**：

$$f_{\mu, \Sigma}(x) = \frac{1}{(2\pi)^{D/2}} \frac{1}{|\Sigma|^{1/2}} \exp\left\{ -\frac{1}{2} (x - \mu)^T \Sigma^{-1} (x - \mu) \right\}$$

其中：
- $x \in \mathbb{R}^D$ 是输入的特征向量，$D$ 是 $x$ 的维度（本例中 $D=2$）；
- $\mu \in \mathbb{R}^D$ 是均值向量，决定分布的中心位置；
- $\Sigma \in \mathbb{R}^{D \times D}$ 是协方差矩阵，决定分布的伸展方向与胖瘦；$|\Sigma|$ 表示矩阵 $\Sigma$ 的**行列式（determinant）**，是一个标量；
- 二次型 $(x - \mu)^T \Sigma^{-1} (x - \mu)$（向量 $\times$ 矩阵 $\times$ 向量）结果是一个标量，因此整个 $f_{\mu,\Sigma}(x)$ 输出一个标量密度值。

**几何直觉（Large $L$ vs Small $L$）**：
- 若 $(\mu, \Sigma)$ 的中心正好落在散点密集的左上角，每个样本点 $x^n$ 的密度值都很大，连乘得到的似然 $L(\mu, \Sigma)$ 就很大（**large $L$**）；
- 若 $(\mu, \Sigma)$ 偏离密集区落在右侧稀疏处，绝大多数数据点落在分布的远尾端，似然就会小得多（**small $L$**）。
- 因此我们的优化问题变为：
  $$\mu^*, \Sigma^* = \arg\max_{\mu, \Sigma} L(\mu, \Sigma) = \arg\max_{\mu, \Sigma} \prod_{n=1}^{N} f_{\mu, \Sigma}(x^n)$$

**为什么大家都爱用高斯分布？与它的局限性**：
- **工程现状**：高斯分布极其常用——即便数据本身受限于 $[0, 1]$ 区间、明显不是严格高斯，工程上也经常直接套用高斯；老师甚至提到 **Andrew Ng（吴恩达）** 在异常检测课程中会专门花一整节讲如何对非高斯特征做 $\log$ 或开根号变换，硬把它变成像高斯分布的样子。
- **理论局限与深度学习扩展**：高斯分布本质上是一个**非常强的假设**。如果想打破这一限制，可以让 $f_\theta(x)$ 由一个**深度神经网络**来参数化（$\theta$ 为网络权重，即各类深度生成模型，如 Normalizing Flows、Autoregressive Models、VAE 等），拥有更强的表达自由度（超出本节入门课范围）。

![Gaussian Distribution：多元高斯公式、large L 与 small L 对比及神经网络扩展说明](slides/p6_02_gaussian_distribution.webp)

### 6.3 高斯分布最大似然的闭式解（Closed-form Solution）

多元高斯分布的 MLE 优化问题拥有极其优雅的**闭式解（Closed-form Solution）**，无需迭代梯度下降，直接套公式即可算出最优 $\mu^*$ 与 $\Sigma^*$（这与课程前面用生成式模型做水系/一般系宝可梦二元分类时推导的公式完全一致）：

$$\mu^* = \frac{1}{N} \sum_{n=1}^{N} x^n, \qquad \Sigma^* = \frac{1}{N} \sum_{n=1}^{N} (x^n - \mu^*)(x^n - \mu^*)^T$$

代入 Twitch Plays Pokémon 真实玩家数据，计算得到：

$$\mu^* = \begin{bmatrix} 0.29 \\ 0.73 \end{bmatrix}, \qquad \Sigma^* = \begin{bmatrix} 0.04 & 0 \\ 0 & 0.03 \end{bmatrix}$$

这量化印证了我们的直觉：玩家平均说垃圾话比例为 **29%**，在无政府模式下发言比例平均为 **73%**，两维方差分别为 `0.04` 和 `0.03`，协方差接近 `0`。

![Gaussian MLE 闭式解：样本均值 0.29 与 0.73 及协方差矩阵 0.04 和 0.03](slides/p6_03_gaussian_mle_solution.webp)

### 6.4 二维等高线热力图与异常判定

得到 $(\mu^*, \Sigma^*)$ 后，对任意新玩家 $x$（哪怕训练集中从未出现过），代入 $f_{\mu^*, \Sigma^*}(x)$ 计算密度值，即可按阈值 $\lambda$ 进行判定：

$$f(x) = \begin{cases} \text{normal}, & f_{\mu^*, \Sigma^*}(x) > \lambda \\ \text{anomaly}, & f_{\mu^*, \Sigma^*}(x) \le \lambda \end{cases}$$

将二维平面上所有点的 $f_{\mu^*, \Sigma^*}(x)$ 绘制成热力等高线图：
- **越偏深红**代表密度值越大（越典型、越正常的玩家），**越偏浅蓝**代表密度值越小（越罕见、越异常的玩家）；
- **阈值 $\lambda$ 在几何上就是图中的某一条等高线（contour line）**（具体选哪一条由 Dev Set 决定）；
- 图中示例点：
  - 右上方黑点（**normal**）：尽管很爱说垃圾话，但绝大多数时间都在无政府模式下发言，仍在等高线内部，判为正常；
  - 左下方黑点（**anomaly**）：几乎不说垃圾话，却专门挑民主模式发言（无政府比例极低），落在等高线外部，判为异常！

![二维高斯等高线热力图：lambda 对应等高线，区分 normal 与 anomaly 样本](slides/p6_04_gaussian_contour_detection.webp)

---

## Part 7/7：高维特征扩展、深度学习与经典算法展望

### 7.1 扩展到高维特征（More Features：5 维玩家向量）

二维特征虽然可以画在平面上肉眼观察，但机器学习真正的威力在于**可以轻松扩展到任意高维特征**。在 Twitch 玩家检测中，我们可以一口气引入 5 个特征：
- $x_1$：说垃圾话的比例（Percent of messages that are spam）
- $x_2$：无政府状态发言比例（Percent of button inputs during anarchy mode）
- $x_3$：按 `START` 键的比例（Percent of button inputs that are START）——传说有一批小白专门狂按 START 键不断弹出菜单栏卡死游戏进程
- $x_4$：与多数人一致的比例（Percent of button inputs that are in the top 1 group，即过去 30 秒内与大多数人按相同指令的比例）
- $x_5$：唱反调的比例（Percent of button inputs that are in the bottom 1 group，即专按最少人按的指令的比例）

**数值稳定性技巧：取对数 $\log f_{\mu^*, \Sigma^*}(x)$**  
在高维空间下，概率密度乘积 $f_{\mu^*, \Sigma^*}(x)$ 的数值通常会非常非常小（极易浮点下溢），因此工程上统一改为计算**对数似然密度 $\log f_{\mu^*, \Sigma^*}(x)$**（因 $\log$ 单调递增，不改变大小排序）。

**三个虚拟测试玩家的反直觉对比**：

| 测试玩家 | 特征向量 $[x_1, x_2, x_3, x_4, x_5]^T$ | 行为画像 | $\log f_{\mu^*, \Sigma^*}(x)$ | 深度解读 |
| :--- | :---: | :--- | :---: | :--- |
| **玩家 1** | $[0.1, 0.9, 0.1, \mathbf{1.0}, \mathbf{0.0}]^T$ | 10% 垃圾话、90% 无政府、10% START、**100% 跟大家一样**、0% 唱反调 | **$-16$** | 看似“完美从众”，分数却不高！ |
| **玩家 2** | $[0.1, 0.9, 0.1, \mathbf{0.0}, \mathbf{0.3}]^T$ | 前三维相同，**0% 跟大家一样、30% 唱反调** | **$-22$** | 明显专唱反调，分数更低，最异常 |
| **玩家 3** | $[0.1, 0.9, 0.1, \mathbf{0.7}, \mathbf{0.0}]^T$ | 前三维相同，**70% 跟大家一样**、0% 唱反调 | **$-2$** | **分数最高，最像正常玩家！** |

**精彩洞见**：为什么“100% 跟大家一样”的玩家 1（`-16`）反而比“70% 跟大家一样”的玩家 3（`-2`）更异常？因为**在真实世界里，几乎不可能有任何一个人类玩家永远 100% 与大众决策完全一致**！反而是偶尔有 30% 和别人不同的玩家，才最符合真实正常玩家的统计分布——这恰恰体现了概率密度模型捕捉真实数据分布的能力。

![More Features：5 维玩家特征与三个测试样本的对数概率密度得分 -16、-22 与 -2](slides/p7_01_more_features_5d.webp)

### 7.2 深度学习展望：自编码器（Outlook: Auto-encoder）

除了高斯生成模型，在深度学习领域（尤其是图像等高维非结构化数据上），最经典的无标签异常检测方法之一是 **Auto-encoder（自编码器）**：
- **训练阶段（Training）**：收集全部正常样本（例如大量辛普森家庭图片），联合训练一个 **Encoder（编码器）** 和一个 **Decoder（解码器）**：
  - Encoder 将输入图片压缩成一个低维向量 **code**；
  - Decoder 将这个 code 还原（重建）回原始图片；
  - 训练目标是让**输入图片与重建输出图片尽可能接近（As close as possible）**，即最小化重建误差（Reconstruction Loss）。
- **测试阶段——正常样本（Testing: normal）**：输入一张未见过的辛普森图片，由于 Auto-encoder 训练时专门学过如何压缩和还原辛普森画风，因此**能够被高质量重建（Can be reconstructed），重建误差很小** $\rightarrow$ 判为 **normal**。

![Outlook Auto-encoder：训练阶段与正常样本成功重建示意图](slides/p7_02_autoencoder_normal.webp)

- **测试阶段——异常样本（Testing: anomaly）**：输入一张从未见过的动漫角色（如凉宫春日），Encoder 压缩后再经 Decoder 解码，**无法还原出原图（cannot be reconstructed），重建结果模糊走样，产生巨大的重建误差（Large reconstruction loss）** $\rightarrow$ 判为 **anomaly**。

![Outlook Auto-encoder：异常样本重建失败，Large reconstruction loss 判为 anomaly](slides/p7_03_autoencoder_anomaly.webp)

### 7.3 更多经典机器学习异常检测算法（More...）

在传统机器学习家族中，还有两类极其常用、在 `scikit-learn` 中开箱即用的无标签异常检测算法（图示来源：`https://scikit-learn.org/stable/modules/outlier_detection.html#outlier-detection`）：

1. **One-class SVM（单类支持向量机）**：
   - 仅需正常训练数据，即可在特征空间中学习一个紧密包裹正常样本区域的边界（learned frontier），落在边界之外的新样本即判为异常。
   - **参考文献**：Bernhard Schölkopf et al., *Support Vector Method for Novelty Detection*, NeurIPS 1999（`https://papers.nips.cc/paper/1723-support-vector-method-for-novelty-detection.pdf`）。
2. **Isolation Forest（孤立森林，PPT 写作 Isolated Forest）**：
   - 属于决策树 / 随机森林（Tree-based / Forest-based）家族的无监督异常检测算法；核心直觉是异常点稀疏且远离正常簇，随机划分树时极易在很浅的层数就被“孤立”出来。
   - **参考文献**：Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou, *Isolation Forest*, ICDM 2008（`https://cs.nju.edu.cn/zhouzh/zhouzh.files/publication/icdm08b.pdf`）。

![More：One-class SVM 与 Isolation Forest 的 scikit-learn 边界图及原始论文链接](slides/p7_04_one_class_svm_isolation_forest.webp)

### 7.4 全系列总结（Concluding Remarks）

回到最初的分类全景图，我们完整走通了异常检测的两大主线：
- **有标签（With labels / Open-set Recognition）**：利用细粒度标签训练分类器，以信心分数（Max Softmax / 负熵 / 专用信心分支）做异常检测，配合包含异常样本的 Dev Set 与 Cost Table / AUC 进行科学评估；同时警惕决策边界外强特征与捷径特征问题，可通过 OOD 校准与 GAN 合成边界异常进一步提升。
- **无标签（Without labels：Clean / Polluted）**：通过最大似然估计拟合概率密度模型（如多元高斯分布，高维取 $\log f(x)$），或采用 Auto-encoder 重建误差、One-class SVM、Isolation Forest 等方法，刻画正常数据分布并识别低概率/高重建误差的异常样本。

![Concluding Remarks：异常检测两大主线分类体系回顾](slides/p7_05_concluding_remarks.webp)

---

## 核心直觉与工程经验

1. **先问自己手上有什么数据，再选路线**：
   - 如果正常数据带有细粒度多类标签，**第一时间用现成多分类器的 Max Softmax Probability（或负熵）当 Baseline**——简单、免费、往往非常能打。
   - 如果只有无标签特征向量，先用 **多元高斯 MLE（高维计算 $\log f_{\mu^*,\Sigma^*}(x)$）** 或 **Isolation Forest / One-class SVM** 建立基线；如果是图像、语音等高维复杂分布，则考虑 **Auto-encoder 重建误差** 或深度生成模型。
2. **切忌被“绝对分数”吓到，信心分数永远是相对的**：
   - 即使异常图片拿到 `0.998` 的 Softmax 分数，只要绝大多数正常样本都在 `0.999–1.000`，依然可以有效分离。真正起作用的是**正常分布与异常分布之间的相对排序与分离度**。
3. **绝对不要用 Accuracy 评估异常检测系统**：
   - 在正负比例极度悬殊的场景下，全判正常的“哑巴模型”也能拿到 95% 甚至 99.9% 的准确率。
   - **正确做法**：构建包含真实（或代表性）异常样本的 **Dev Set**；研发调优阶段用 **AUC（ROC-AUC / PR-AUC）** 评估排序能力，上线定阈值 $\lambda$ 时必须结合业务方定义的 **Cost Table（False Alarm 与 Missing 的真实业务代价）** 来权衡。
4. **理解判别式分类器的“捷径盲区”**：
   - 分类器只学“怎么把已知类区分开”（如用黄脸区分辛普森与其他角色），而不学“什么是完整的正常分布”。一旦测试样本带有强烈的已知类捷径特征（涂黄脸、老虎/狼），分类器就会极度盲目自信。生产环境若面临此类风险，应结合特征空间距离、生成式密度或 OOD 校准训练。
5. **无标签建模中的特征工程与数值技巧**：
   - 若特征明显偏斜或非高斯，可参考吴恩达课程的做法对特征做 $\log(x+c)$ 或幂次变换后再套高斯模型；
   - 维度 $D$ 较高时，**务必对概率密度取 $\log$**，防止浮点连乘下溢。
6. **异常检测找的是“不常见”，未必等同于“直观上的坏”**：
   - 如 5 维玩家实验所示，“100% 与大众一致”虽然听起来像乖宝宝，但因违背人类真实行为统计规律，得分反而比“70% 一致”更低（`-16` vs `-2`）。上线前务必人工抽查低分样本，确认模型抓到的确实是业务关心的异常。

---

## 公式与数字核对 / 口播勘误

| 位置 | 原始口播 / 字幕 / PPT 内容 | 核对与勘误说明 |
| :--- | :--- | :--- |
| **Part 1 (10:49)** | 官方字幕写作“還講過用 **Bitnami** 來做 classification” | 字幕听写错误，老师原话应为 **Deep Learning**（深度学习）。 |
| **Part 2 (03:18–03:23)** | 官方字幕出现两处 `??` 缺失 | 上下文及 Part 3 明确说明，阈值 $\lambda$ 是通过 **Dev Set（Development Set / 验证集）** 来决定的。 |
| **Part 2 (06:24)** | 老师口误称“如果 entropy 比较大，代表机器现在输出的这个 distribution 分布比较**不平均**” | 应为分布比较**平均**（越接近均匀分布，信息熵越大、不确定性越高）；老师在 `06:05` 刚准确说过“entropy 越大，output 的 distribution 就越平均”。 |
| **Part 3 (04:59)** | 老师口播及字幕称“它这个分数特别高，有 **0.998%**……75% 以上的图片 confidence 都高于 **0.998%**” | 口误，PPT 图中标注为 **`0.998`**（即 **99.8%**），并非 `0.998%`。 |
| **Part 3 (09:42)** | 官方字幕写作“**危警報**” | 同音字误写，应为**伪警报 / 误报**（False Alarm）。 |
| **Part 4 (03:14–03:38)** | 官方字幕写作“比如說 **game** 它可以拿來生成 data”“做一些特別的 **contract**” | 听写错误，老师原话分别为 **GAN**（Generative Adversarial Network）与 **constraint**（约束）。 |
| **Part 5 (05:25)** | 官方字幕写作“一個 **intra vector**” | 听写错误，应为 **feature vector**（特征向量）。 |
| **Part 5 (09:05)** | 老师口播称“大概是 **1% 到 2%** 之间说垃圾话的玩家是最多的” | 核对 PPT 真实直方图（`slides/p5_05_2d_distribution_histograms.webp`）：横轴为 `0.0–1.0`，峰值明显位于 **`0.1–0.2`（即 10%–20%）**，与 Part 6 算出的均值 $\mu_1^* = 0.29$ 一致，口播把 `0.1–0.2` 误读成了 `1%–2%`。 |
| **Part 6 (07:59)** | 官方字幕写作“**Andrew Lin**” | 听写错误，应为 **Andrew Ng（吴恩达）**。 |
| **Part 6 (09:33)** | 官方字幕写作“**argmax notation 的 product**” | 听写错误，老师原话为 **optimization problem**（优化问题）。 |
| **Part 6 (10:33)** | PPT 协方差公式写作 $\Sigma^* = \frac{1}{N}\sum_{n=1}^{N}(x - \mu^*)(x - \mu^*)^T$ | PPT 笔误漏写了样本上标 $n$，严格写法应为 $\Sigma^* = \frac{1}{N}\sum_{n=1}^{N}(x^n - \mu^*)(x^n - \mu^*)^T$。 |
| **Part 7 (05:36)** | PPT 标题及口播均称为 **Isolated Forest** | 严格学术标准名称及 scikit-learn 类名（见图内子图标题 `IsolationForest`）均为 **Isolation Forest**（Liu, Ting, Zhou, ICDM 2008）。 |
