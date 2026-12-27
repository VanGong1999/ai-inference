# 【生成式人工智能与机器学习导论 2025】第 6 讲：一堂课搞懂训练神经网络的各种诀窍

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `mPWvAN4hzzY`](https://www.youtube.com/watch?v=mPWvAN4hzzY)（约 2:06:26；媒体时长 ≈7585.54 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)  
> **官方投影片**：[TrainingTip.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/TrainingTip.pdf)（动画／Colab 以视频截图为准）  
> **Colab 示范**：[训练技巧相关 notebook](https://colab.research.google.com/drive/1XPIU-I77dXL9W74jnevmfb8K8XoEPRso?usp=sharing)  
> **前序**：第 5 讲建立「3+1 步骤、GD、过拟合」；**本讲只整理训练神经网络时的常用诀窍**，并用「改了哪一步 × Optimization／Generalization」框架分类。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`）。专有名词、公式、表格以**课堂画面／TrainingTip.pdf**为准；冲突标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体可保留引号。英文术语、公式、代码、URL、官方名保留原文。

---

## 目录

1. [本讲怎么听：一张表问清楚](#1-本讲怎么听一张表问清楚)
2. [症状决定药方：Optimization vs Generalization](#2-症状决定药方optimization-vs-generalization)
3. [回顾 Vanilla Gradient Descent](#3-回顾-vanilla-gradient-descent)
4. [为何需要 Optimizer：Learning Rate 难调](#4-为何需要-optimizerlearning-rate-难调)
5. [Adagrad：每维不同 Learning Rate](#5-adagrad每维不同-learning-rate)
6. [RMSprop：让最近的梯度更重要](#6-rmsprop让最近的梯度更重要)
7. [Momentum：带着惯性冲过平坦与局部谷](#7-momentum带着惯性冲过平坦与局部谷)
8. [Adam = RMSprop + Momentum](#8-adam--rmsprop--momentum)
9. [Learning Rate Scheduling：Warm Up + Decay](#9-learning-rate-schedulingwarm-up--decay)
10. [Optimizer 小结：改步骤三、主打 Optimization](#10-optimizer-小结改步骤三主打-optimization)
11. [Dropout：训练加重负、测试卸负](#11-dropout训练加重负测试卸负)
12. [Initialization 与 Kaiming／He](#12-initialization-与-kaiminghe)
13. [Pre-train／Pretext Task](#13-pre-trainpretext-task)
14. [改步骤二：CNN＝更小但更好的函数集合](#14-改步骤二cnn更小但更好的函数集合)
15. [Skip Connection 与 Normalization](#15-skip-connection-与-normalization)
16. [改步骤一：分类、Softmax、Cross-Entropy](#16-改步骤一分类softmaxcross-entropy)
17. [更多资料、Data Augmentation、Mixup](#17-更多资料data-augmentationmixup)
18. [半监督：Entropy 等利用未标注资料](#18-半监督entropy-等利用未标注资料)
19. [L2 Regularization、Weight Decay、AdamW](#19-l2-regularizationweight-decayadamw)
20. [总表与课堂收束](#20-总表与课堂收束)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)

---

## 1. 本讲怎么听：一张表问清楚

![标题：训练神经网络的各种诀窍](slides/01_title.webp)

![回顾 3+1](slides/02_three_plus_one_recall.webp)

上节：机器学习 = **定 Loss → 划函数范围（Model）→ 找 Loss 最低者**；训完先 **Validation**，不好再回头改三步；神经网络 ≈ **更大的函数集合**。

本讲招数极多，时间有限，许多只会「流水账」点到，并指向往年录影。**真正要带走的能力**是：每次听到一个训练技巧，先填这张表——

![听到方法先填表：改哪一步、有何好处](slides/03_ask_which_step_table.webp)

| 方法名 | 改了哪一个步骤？ | 带来什么好处？ |
|--------|------------------|----------------|
| …… | 步骤一 Loss？步骤二 架构／范围？步骤三 搜索／优化算法？ | …… |

![两种好处：更好的 Optimization／Generalization](slides/04_opt_vs_gen_two_benefits.webp)

本讲大多数方法的「好处」落在两类：

- **Better Optimization**：把 **Training Loss** 压得更低（搜谷底更有效）。  
- **Better Generalization**：让 Train／Val Loss **更接近**，减轻 **Overfitting**。

**讲课顺序**：刻意从步骤三 → 二 → 一，先讲 Optimizer 家族。

---

## 2. 症状决定药方：Optimization vs Generalization

![先看线性下界再诊断](slides/05_choose_tip_by_symptom.webp)

**关键纠偏**：看见 Deep Learning「结果不好」就喊 Overfitting——常常是胡说。

- 若先训好 **Linear Model**，Train Loss 已经很低；再训更大的网络，**Train Loss 反而更高** → 这是 **Optimization 失败**（大集合本应至少不差于小集合）。应选强化 Optimization 的技巧（更好的 Optimizer、初始化、Skip、Norm……）。  
- 若 **Train Loss 已经够低**，但 **Validation Loss 降不下来／差距巨大** → 才是 **Overfitting**，应选强化 Generalization 的技巧（Dropout、数据增强、正则、更贴 domain 的架构如 CNN……）。

**学完本讲若只记住一件事：对症下药，不要无脑往网络上堆「听说很强」的技巧。**

---

## 3. 回顾 Vanilla Gradient Descent

![Vanilla GD 流程](slides/06_vanilla_gd.webp)

![Optimizer：用历史梯度决定方向](slides/07_optimizer_uses_history.webp)

目标：\(\boldsymbol{\theta}^{*}=\arg\min_{\boldsymbol{\theta}} L(\boldsymbol{\theta})\)。

**Vanilla**（原意香草＝「没加特别口味」）Gradient Descent：

1. 随机初值 \(\boldsymbol{\theta}^{0}\)  
2. \(\mathbf{g}^{t}=\nabla L(\boldsymbol{\theta}^{t})\)  
3. \(\boldsymbol{\theta}^{t+1}\leftarrow\boldsymbol{\theta}^{t}-\eta\,\mathbf{g}^{t}\)  
4. 重复至梯度很小／收敛  

**Vanilla 只看当下 \(\mathbf{g}^{t}\)**。若 \(\mathbf{g}^{t}=\mathbf{0}\)，就不知往哪走。

**Optimizer（本讲狭义）**：不只看 \(\mathbf{g}^{t}\)，而综合 \(\mathbf{g}^{0},\mathbf{g}^{1},\ldots,\mathbf{g}^{t}\) 决定下一步方向／有效步长。在 PyTorch 里往往「换一个英文名」就切换；本讲要讲的是**背后原理**。

---

## 4. 为何需要 Optimizer：Learning Rate 难调

![η 太大飞出地图／太小百步不到谷底](slides/08_lr_hard_to_tune.webp)

![不同方向地势不同 → 需要不同 η](slides/09_per_dim_different_lr.webp)

上节例子：\(\eta=0.001\) 一步跨谷再飞出地图；\(\eta=0.0001\) 更新一百次才刚下到谷底。

更深原因：**横轴／纵轴（不同参数维）地势陡峭程度差很多**——某维梯度常是三位数、另一维常是 0.x。固定同一个 \(\eta\)：对陡的维太大、对缓的维太小。**理想是每个维度有自己的 learning rate。**

---

## 5. Adagrad：每维不同 Learning Rate

![Adagrad 公式示意](slides/10_adagrad_formula.webp)

想法：看历史梯度，**哪一维一直很大 → 给更小的有效 η；哪一维一直很小 → 给更大的有效 η**。

对第 \(i\) 维（课堂写法，平方和再开方；是否除以步数「看你高兴」——**不平均会让 \(\sigma\) 随时间变大，等价于整体 η 逐渐变小，有时正是想要的**）：

\[
\sigma_{i}^{t}=\sqrt{\sum_{k=0}^{t}\bigl(g_{i}^{k}\bigr)^{2}}
\qquad
\theta_{i}^{t+1}\leftarrow\theta_{i}^{t}-\frac{\eta}{\sigma_{i}^{t}}\,g_{i}^{t}
\]

（实现上常对 \(\sigma\) 加 \(\varepsilon\) 防除零；以屏幕／框架为准。）

![Adagrad Colab：同问题上救回训练](slides/11_adagrad_colab_demo.webp)

课堂复用上节 **ML2021 页数→时长** 线性＋MSE：普通 GD 要么太慢要么爆炸；换成自写 **Adagrad** 后，同样问题可更稳地往谷底走（细节见 Colab）。

**局限**：同一维的梯度幅度会随位置变——香蕉形曲面上一开始某维该小 η，走远后该维梯度变小反而需要大 η。Adagrad 把**全部历史平方累加**，对「最近突然变大／变小」反应慢。

---

## 6. RMSprop：让最近的梯度更重要

![香蕉形 Loss：同一维需要时变 η](slides/12_adagrad_banana_limit.webp)

![RMSprop：指数滑动的 σ](slides/13_rmsprop_formula.webp)

**RMSprop**（Adagrad 实用变形）：用 \(\alpha\in(0,1)\) 混合「旧 \(\sigma\)」与「新 \(g^{2}\)」——**最近梯度权重大**：

\[
(\sigma_{i}^{t})^{2}=\alpha\,(\sigma_{i}^{t-1})^{2}+(1-\alpha)\,(g_{i}^{t})^{2}
\qquad
\theta_{i}^{t+1}\leftarrow\theta_{i}^{t}-\frac{\eta}{\sigma_{i}^{t}}\,g_{i}^{t}
\]

- \(\alpha\) **小** → 更听最近；**大** → 更听历史。

![Rosenbrock／香蕉函数](slides/14_rosenbrock_banana.webp)

![Adagrad 千步未到星 vs RMSprop 更好](slides/15_rmsprop_vs_adagrad.webp)

课堂改用人造 **Rosenbrock（香蕉）函数**（无真实资料，但处处可算梯度）对比：Adagrad 大力踏一步后调 η，**1000 次更新仍离红星终点有明显距离**；RMSprop 对「途中需要更大 η」反应更好（具体轨迹以屏幕动画为准）。

**注意**：RMSprop 仍按 **当前梯度方向** 更新；若 \(g=0\)（鞍点／局部谷底），再聪明的 \(\sigma\) 也动不了。

---

## 7. Momentum：带着惯性冲过平坦与局部谷

![动量直觉：冲过 saddle／小丘](slides/16_momentum_intuition.webp)

![Momentum 累加梯度（课堂写法）](slides/17_momentum_formula.webp)

直觉：参数像从坡上滚下的球——到平坦处／鞍点时，**脚底下梯度可为 0，但仍保有动量**，能继续往前；动量够大时甚至可能翻过小的 local minimum 丘陵。

课堂为了稍后直接加总成 Adam，采用与经典 Momentum 论文**略有不同**、但精神一致的写法：用 \(m\) **取代**更新式里的 \(g\)（不再「只顺着当下 g」）：

最简：\(m^{t}=\sum_{k=0}^{t}g^{k}\)，\(\theta\leftarrow\theta-\eta m\)。

带遗忘因子（贴近 Adam 的一边）：

\[
m^{t}=\beta\,m^{t-1}+(1-\beta)\,g^{t}
\qquad
\theta^{t+1}\leftarrow\theta^{t}-\eta\,m^{t}
\]

![Rastrigin：满地 local minima](slides/18_rastrigin_local_min.webp)

![Momentum 有机会穿过；RMSprop 遇 g=0 即停](slides/19_momentum_escapes.webp)

人造 **Rastrigin** 曲面：深蓝是坑（许多 local minima），全局最低在图中央。RMSprop 从角落滑下，**梯度变 0 就停**；Momentum 因惯性有机会继续，甚至翻过小丘（演示以屏幕为准）。老师强调：投影片写法是为衔接 Adam，**与最早 Momentum 公式不必逐项等同**。

---

## 8. Adam = RMSprop + Momentum

![Adam：σ 与 m 两套统计](slides/20_adam_rms_plus_mom.webp)

![简化 Adam 在香蕉函数上走到最低点](slides/21_adam_reaches_min.webp)

**Adam（约 2015）**：把 **RMSprop 的 \(\sigma\)（梯度平方滑动）** 与 **Momentum 的 \(m\)** 合用——更新时用 \(m\) 当方向，再用 \(\sigma\) 调每维步长。课堂为简化**先不展开 bias-correction**（原论文有）；演示里 \(\alpha=\beta=0.9\) 的简化版仍能在香蕉函数上 **1000 步走到最低点**，同设定下 RMSprop 未必做得到。

作业／助教范例常 **默认 Adam**。完整 Adam 另有 bias-corrected 项；「Momentum+RMSprop≈Adam」是教学压缩，**细节以论文／框架实现为准**。

---

## 9. Learning Rate Scheduling：Warm Up + Decay

![先升后降的 η 日程](slides/22_lr_warmup_decay.webp)

分子上的 \(\eta\) 也可随时间变成 \(\eta_{t}\)：

- **Learning Rate Decay**：后期逐渐减小 η，避免在峡谷两侧长期震荡、无法着陆。  
- **Warm Up**：前期先让 η **变大**——给 Optimizer「乱跑探路」的机会，更好估计 \(\sigma,m\)，常用于大模型训练。  

常见日程：**先 warm up 再 decay**。具体曲线有千百种，工程上按任务选。

![Optimizer 三件套总结](slides/23_optimizer_summary.webp)

口诀式总结：

1. 用梯度**平方统计**调每维步长（只看 magnitude）；  
2. 用 **Momentum** 综合历史方向；  
3. 用 **scheduling** 让 \(\eta\) 随时间变。

---

## 10. Optimizer 小结：改步骤三、主打 Optimization

![Adam 等：Better Optimization，通常不是为 Generalization](slides/24_opt_not_for_gen.webp)

| 项目 | 内容 |
|------|------|
| 改哪一步 | **步骤三**（如何搜索最好的函数） |
| 主要好处 | **Better Optimization**（更低 Training Loss） |
| 通常不是 | 专门为 Generalization；有人换 Adam 后 Train 降了、**Val 反而更高**（更易过拟合到训练谷） |

**适用时机**：你直觉 Train Loss「应该可以更低」（例如低于线性下界）却压不下去。  
**不适用**：问题是 Val 差、Train 已经很低——此时换 Optimizer **可能几乎没帮助**。

---

## 11. Dropout：训练加重负、测试卸负

![Dropout 概念](slides/25_dropout_intro.webp)

![Dropout：主打 Generalization；勿乱用](slides/26_dropout_train_test.webp)

**Dropout**（一页带过）：**训练时随机丢掉部分神经元**；**验证／测试时火力全开**用全部神经元。类比：练轻功绑重物，上场拿掉重物就会「飞起来」。

| 项目 | 内容 |
|------|------|
| 改哪一步 | 步骤三的训练过程（找函数时的行为）／亦可视为隐式正则 |
| 好处 | **Better Generalization**（Train／Val 更接近） |
| 对 Optimization | **无益甚至有害**：训练变难，Train Loss 常看起来更高 |

**时机**：Optimization 已经够好，但 Val 降不下来。  
**反例**：Train 都压不下去却狂开 Dropout——可能在伤口上撒盐。细节见往年 ML2016 录影（屏幕留链）。

---

## 12. Initialization 与 Kaiming／He

![初值决定滑向哪个谷](slides/27_init_matters.webp)

![Kaiming／按 fan-in 缩放](slides/28_kaiming_init.webp)

起点不同 → 可能掉进不同 local／global 谷。好的 Optimizer 能缩小差距，但 **好初始化仍可再拉开差距**。

课堂回到「预测上课时长」＋ **GenAI 导论 2024** 资料、单隐层 \(H=100\)、**完整 Adam（含 bias-correction）**：

- 朴素随机初始化：1 万 epoch 后 Train Loss 约 **7～9**，有时震荡，每次种子不同。  
- 改为按输入维缩放：乘 \(\sqrt{2/\text{fan-in}}\) 一类（**Kaiming／He 初始化**；输出侧课堂用 \(\sqrt{1/H}\) 等变体，老师说若严格按推导「这里该 1 不该 2」——**以屏幕代码为准**）→ Loss 可到 **1 点多甚至 低于 1**。

![平坦盆地 vs 尖锐峡谷的「同为全局最低」](slides/29_flat_vs_sharp_min.webp)

就算能找到 **global minimum**，初始化仍重要：MSE=0 可能有多组解。若 Train／Val 曲面整体相似但有平移：

- 落在 **平坦盆地** → Train／Val 仍接近；  
- 落在 **尖锐峡谷** → 稍有分布差，Val 就爆炸式过拟合。  

「如何保证走到好的 global min」仍是研究问题；实务有大杀招——**Pre-train**。

---

## 13. Pre-train／Pretext Task

![先做旋转预测再当分类初始化](slides/30_pretrain_pretext.webp)

![Pre-train：Optimization 与 Generalization 都可能受益](slides/31_pretrain_both_benefits.webp)

在真正任务（**downstream**，如图片动物分类）之前，先在易大量造标的任务（**pretext**，如预测图片旋转了多少度）上训练，再把权重当下游初始化。

- Pretext 要能 **轻易量产标签**（人先旋转再让模型猜）。  
- 「为何旋转有助于分类」难给完备理论；2025 年实务上 **Pre-train 往往同时改善 Optimization 与 Generalization**。  

表格归类：改步骤三的**起点**；好处两者都有。

---

## 14. 改步骤二：CNN＝更小但更好的函数集合

![彩色图 → 拉直成长向量](slides/32_cnn_image_as_vector.webp)

![MLP 全连接参数爆炸](slides/33_mlp_too_many_params.webp)

避免过拟合的根本招数之一：用 **domain knowledge** 划 **更小却仍含好函数** 的范围＝设计合适架构。经典例：**CNN**。

输入一张彩色图：RGB 三 channel，例如分辨率约 \(1000\times1000\)（口播数量级）→ 拉直成约 **\(3\times10^{6}\)** 维 feature。若第一层 1000 个全连接神经元：参数约 **\(3\times10^{9}\)**（三十亿）量级——仅一层就堪比小型语言模型，不现实。

**观察 1：浅层像 basic detector**（鸟嘴／眼睛／爪子），模式只占局部，**不必看全图** → 给每个神经元划 **receptive field**，场外连接权重 **强制为 0**。

![Receptive field／kernel](slides/34_receptive_field.webp)

![Kernel size、stride 等标准设定](slides/35_kernel_stride.webp)

人类设定：场是否重叠、每场几个 neuron、可否 multi-scale／长方形等。影像常用固定 **kernel size**（例 3×3）＋标准滑动设定（作业会用到；细节以助教／往年 CNN 课为准）。

**观察 2：同一模式可出现在图的不同位置** → 不同 receptive field 上做同一件事的神经元应 **共享同一组参数（filter）**。

![Parameter sharing](slides/36_parameter_sharing.webp)

![CNN 是更小的搜索范围 → 更好泛化](slides/37_cnn_smaller_set.webp)

- 仅 receptive field：相对 MLP **大幅减参**（课堂数量级：可到「除以 \(500^{2}\)」这类比喻，**以屏幕为准**）＝更小函数集合。  
- 再加 parameter sharing：集合 **更小**。  
- 好消息：被切掉的大多是「不适合影像」的函数；好函数仍在集合内 → **更不易过拟合**。

**重要纠偏**：CNN **不是比 MLP「更复杂」**，而是 **更简单（限制更多）** 的全连接特例。  
**改步骤二**；好处主打 **Generalization**（不是为 Optimization 设计）。语音等与影像有局部／平移相似性的模态也可借用卷积。另有「卷积运算视角」故事见 ML2021 后半录影。

典型 CNN：前几层卷积，后几层仍可能全连接；也有全卷积网络——**应用存乎一心**。

---

## 15. Skip Connection 与 Normalization

![Skip／Residual：a' = Wa + a](slides/38_skip_connection.webp)

![Normalization：限制每层输出范围](slides/39_norm_batch_layer.webp)

**Skip Connection（Residual）**：层间开「高速公路」。原 \(a'=Wa\)；加上 skip 后输出含 **\(Wa+a\)**。浅层变化可直达深层，缓解难训／梯度相关问题；Loss surface 可视化论文显示加 skip 后地形平坦许多（该文重点常是「如何画高维 Loss 的 3D 切片」，skip 是例子）。  

归类：改架构（步骤二）→ 主要 **Better Optimization**。

**Normalization**（Batch Norm、Layer Norm 等，本讲不逐一展开）：在层与层之间（或对输入资料）做规范化，**强制每维输出落在某统计范围**（例：某种 min／均值方差约束——具体变体很多）。  

- 各维数值尺度接近 → **更好调 η、更好 Optimization**（主要动机）。  
- 额外约束 ≈ 缩小函数范围 → **有时也有一点点 Generalization 好处**。  
- 对资料做标准化也属广义 normalization。细节见 2021 Batch Norm 录影。

---

## 16. 改步骤一：分类、Softmax、Cross-Entropy

![分类：从固定选项中选一个](slides/40_classification_task.webp)

![网络输出分数 → Softmax 成分布](slides/41_softmax_output.webp)

上节任务是 Regression＋MSE。生成式 AI「接下一个 token」本质是 **反复分类** → 必须会定分类 Loss。

网络最后对各类给 **未归一化分数**；取 argmax 当预测类别。若直接用 **Accuracy（0/1 对错）当训练 Loss**：

![Accuracy 当 Loss：梯度几乎恒为 0](slides/42_accuracy_as_loss_fail.webp)

多数参数微扰不改变谁最大 → Loss 不变 → **梯度为 0** → GD 无法下坡。只有「刚好越过决策边界」才有跳变。故：**不能微分的 Evaluation Metric 不能直接当训练 Loss。**

![Cross-Entropy 公式](slides/43_cross_entropy.webp)

实务：分数过 **Softmax** 成概率 \(y'\)；标签做成 one-hot \(\hat{y}\)；

\[
L_{\mathrm{CE}}=-\sum_{i}\hat{y}_{i}\log y'_{i}
\]

两分布越近 Loss 越小，且可微：偏置微调会经 Softmax 同时改各类概率，从而改 Loss，GD 可行。为何偏偏是 CE：见 ML2016 第 4–5 讲（超过 2 小时）。Hinge／SVM 等或能兼顾泛化，本讲时间不够，指向 ML2016 第 20 讲。

![训练用 CE、评测仍用 Accuracy](slides/44_ce_vs_accuracy_gap.webp)

| 阶段 | 用什么 |
|------|--------|
| 训练 | Cross-Entropy（可优化） |
| Val／Test | **仍用 Accuracy**（用户只关心对错） |

这又制造 **Train 目标 ≠ Val 度量** 的 gap（相对回归两边都用 MSE 更严重）。  

表格：改步骤一；好处是 **让 Optimization 变得可能**；对 Generalization **无益甚至有害**（凭空制造 gap）。

---

## 17. 更多资料、Data Augmentation、Mixup

![资料也是 Loss 的一部分；更多资料利泛化](slides/45_more_data_helps_gen.webp)

![合理的 Data Augmentation](slides/46_data_augmentation.webp)

Loss 由「模型输出 vs 标签」定义 → **换资料＝改步骤一**。更多、更贴近测试分布的标注资料 → 通常 **Better Generalization**。

**Data Augmentation**：用合理变换「造」更多 \((x,y)\)。

- 影像分类：翻转、模糊……鸟左右翻仍是鸟。  
- 语音识别：男女声转换、音量、时长拉伸……  

**必须合理**：若任务是「鸟头朝左还是朝右」，**不能乱左右翻转还保留原标签**；语者识别则不能把 A 的声音转换成 B 还标成 A。**哪些增强合法，取决于 domain knowledge。**

![Mixup：输入与标签同时混合](slides/47_mixup.webp)

**Mixup**：猫图与狗图按比例相加，标签也按同比例混合（如 0.5/0.5）→ 模型学「半猫半狗」输出。改的是资料／标签，从而改 Loss。

| 项目 | Data Augmentation／Mixup |
|------|---------------------------|
| 改哪一步 | **步骤一（Loss／资料）** |
| 好处 | **Better Generalization** |
| Optimization | **通常更难**（资料更杂）；Train 压不下去时做增强 **没用**，应在过拟合时用 |

---

## 18. 半监督：Entropy 等利用未标注资料

![未标注项 + λ；Entropy 最小化假设](slides/48_semi_supervised_entropy.webp)

标注贵、未标注便宜。可在 Loss 加一项只依赖未标注 \(x\) 的惩罚，与有标项用 \(\lambda\) 平衡。

例：**世界非黑即白**假设——模型对未标注样本的预测分布应 **足够尖（低 Entropy）**，不要「既像猫又像狗」。仅两条有标点时，多条分隔线 Train Loss 同为 0；加上未标注点的 Entropy 项后，会偏好「把灰点也分得干净」的那条边界。

另有基于图／相似样本同标等假设的半监督（屏幕／PDF 提及 Graph 等）——本讲点到为止。  

归类：改步骤一；**Better Generalization**。

---

## 19. L2 Regularization、Weight Decay、AdamW

![偏好更平滑的函数](slides/49_l2_regularization.webp)

![Weight Decay 与 L2 等价视角](slides/50_weight_decay_equiv.webp)

![AdamW：先缩小 θ 再 Adam 更新](slides/51_adamw.webp)

仅看资料时，穿过三点的「平滑曲线」与「剧烈震荡曲线」Loss 可同低；人类常偏好 **更简单／更平滑**（奥卡姆；或与「相近输入应近标签」一致）。实务用 **参数接近 0** 当作「简单」的代理（虽不严格等价于光滑），即 **L2 Regularization**：

\[
R(\boldsymbol{\theta})=\sum_{i}\theta_{i}^{2},\qquad
L'=L+\lambda R
\]

对 GD 推导可得：在普通更新前等效于先把 \(\theta\) 乘上接近 1 的因子 \((1-2\eta\lambda)\)——这就是 **Weight Decay**。同一操作，两种说法：改 Loss（正则）或改更新规则。

**AdamW**（[arxiv:1711.05101](https://arxiv.org/abs/1711.05101)）：强调 Weight Decay **不能随便塞进 Adam**；正确做法是在复杂的 Adam 步之前 **先把 \(\theta\) 缩小**，再做 Adam 更新。相对裸 Adam：**强化 Generalization**；相对「啥都不干」仍带 Adam 的优化能力，但 **相对 Adam 并非更强的 Optimization**（故意改方向／缩参数只会让纯优化更别扭）。

| 方法 | 步骤视角 | 相对好处 |
|------|----------|----------|
| L2／Parameter Regularization | 步骤一 | Better Generalization；Optimization 更难 |
| Weight Decay | 步骤三写法 | 同上（与 L2 等价视角） |
| AdamW vs Adam | 步骤三 | **Better Generalization**；不是更强 Optimization |

---

## 20. 总表与课堂收束

![期末总表：方法 × 步骤 × 好处](slides/52_final_summary_table.webp)

（与 TrainingTip.pdf 末页一致，便于复习；细节以屏幕为准。）

| 方法 | 改哪一步 | 主要好处 |
|------|----------|----------|
| Adagrad／RMSprop／Momentum／Adam 等 | 找最好的函数 | Better **Optimization**（通常不是为 Gen） |
| AdamW | 找最好的函数 | Better **Generalization**（相对 Adam） |
| Dropout | 找最好的函数 | Better **Generalization** |
| Weight Decay | 找最好的函数 | Better **Generalization** |
| Initialization（如 Pre-train） | 找最好的函数（起点） | Optimization **与** Generalization |
| CNN（影像等） | 改变函数搜索范围 | Better **Generalization** |
| Skip Connection | 改变架构／范围 | 主打 Better **Optimization** |
| Normalization | 改变范围／约束 | 主打 Optimization；（有时）一点 Gen |
| Cross-Entropy（替代 Accuracy） | 我要找什么（Loss） | 使 Optimization **可行**（非为 Gen） |
| 更多训练资料 | 我要找什么 | Better **Generalization** |
| Data Augmentation（如 Mixup） | 我要找什么 | Better **Generalization** |
| Semi-supervised（Entropy、Graph…） | 我要找什么 | Better **Generalization** |
| Parameter Regularization（L2） | 我要找什么 | Better **Generalization** |

**收束原话精神**：记不住表格也没关系——听到任何新方法，先问 **改了三步骤的哪一步**，再问 **为 Optimization 还是 Generalization 设计**。知道这件事，这堂课就不虚此行。

---



---

## 附录 A：自适应步长与 Adam 结构对照（课堂板书级）

**Adagrad（第 \(i\) 维）**

\[
\sigma_i^{t}=\sqrt{\sum_{k=0}^{t}(g_i^{k})^{2}},\quad
\theta_i\leftarrow\theta_i-\frac{\eta}{\sigma_i^{t}}g_i^{t}
\]

**RMSprop**

\[
(\sigma_i^{t})^{2}=\alpha(\sigma_i^{t-1})^{2}+(1-\alpha)(g_i^{t})^{2}
\]

再用 \(\eta/\sigma_i^{t}\) 缩放 \(g_i^{t}\)。

**Momentum（课堂衔接写法）**

\[
m^{t}=\beta m^{t-1}+(1-\beta)g^{t},\quad
\theta\leftarrow\theta-\eta\,m^{t}
\]

**Adam（概念）**：同时维护 \(m\)（方向）与 \(\sigma\)（或 \(v=g^{2}\) 滑动，框架里常开方后除）；完整版含 bias-correction。  
**AdamW**：在 Adam 更新前先对 \(\theta\) 做衰减（Weight Decay），以正确方式耦合正则。

**L2 → Weight Decay（标量 GD）**

\[
L'=L+\lambda\|\theta\|_{2}^{2}
\implies
\theta\leftarrow(1-2\eta\lambda)\theta-\eta\nabla L
\]

---

## 附录 B：对症速查（本讲实际教过的开关）

| 你看到的现象 | 优先尝试（本讲点名过的） | 先别乱加 |
|--------------|--------------------------|----------|
| Train ≫ 简单模型下界 | Adam／RMSprop／Momentum、更好 Init、Skip、Norm、Warmup | Dropout、猛增强、猛 L2 |
| Train 很低，Val 很高 | Dropout、Aug／Mixup、更多数据、CNN 等限范围、L2／AdamW、半监督 | 只换更猛 Optimizer |
| Accuracy 当 Loss 训不动 | 改用 Softmax＋Cross-Entropy | 硬算 Accuracy 梯度 |
| 影像 MLP 参数爆炸／过拟合 | Receptive field＋参数共享（CNN） | 无限加宽全连接 |
| Adam 仍过拟合 | AdamW、Dropout、数据侧 | 只加大 η |


## 21. 工程经验

1. **先诊断再堆技巧**：Train 相对简单模型下界过高 → 优化／初始化／架构可训性；Train 很好 Val 很差 → 正则、Dropout、数据、缩小范围。  
2. **Adam 是强默认，不是万灵药**：Val 差时换 Adam 可能更过拟合；可试 AdamW、Dropout、增强、更多数据。  
3. **每维自适应 η（Adagrad／RMS／Adam）解决「峡谷又窄又长」**；Momentum／Adam 缓解鞍点与小局部谷；仍可能失败，需配合 init／skip／norm。  
4. **Warmup+Decay** 在大模型几乎标配；小作业也值得知道「后期要着陆」。  
5. **Dropout／增强／L2 都会让 Train 更难**——Optimization 不顺时先别加。  
6. **初始化廉价却关键**：Kaiming／框架默认 init 往往比手搓 `randn` 稳；Pre-train 是 2025 年通杀起点。  
7. **CNN 是 inductive bias，不是炫技**：减参＝限范围＝抗过拟合；盲目全连接啃原图像素会先被参数量打死。  
8. **分类：Train CE、评 Accuracy**；接受目标不一致，并用 Val Accuracy 做模型选择。  
9. **Augmentation 必须任务合法**；Mixup 会改标签语义，要确认评测仍合理。  
10. **半监督靠假设**：Entropy 最小化假设「类间应分干净」；假设错了会系统性带偏。  
11. **AdamW ≠ 更强 Adam**：过拟合时再用；别指望它把 Train Loss 压得比 Adam 更低。  
12. **Colab**：https://colab.research.google.com/drive/1XPIU-I77dXL9W74jnevmfb8K8XoEPRso?usp=sharing ——对照 Adagrad／香蕉／Rastrigin／Adam／初始化演示；作业请用框架 Optimizer，课堂手写为了看清原理。

---

## 22. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 影片时长 | ≈7585.54 s（约 2:06:26） | ffprobe |
| 字幕 | YouTube `zh-TW` | 口误／简繁夹杂；公式以屏幕与 PDF 为准 |
| Adam 年份 | 口播「2015 年文章」 | 以原论文信息为准 |
| AdamW | arXiv:1711.05101（2017） | PDF 有链 |
| 初始化演示 | 朴素随机 Train≈7–9；Kaiming 类可 低于 1 | 种子未固定，每次不同 |
| 图片分辨率 | 口播「1000×1000」量级 | 用于说明参数爆炸；**以屏幕为准** |
| Bias-correction | 香蕉 Adam 演示刻意省略；时长网络演示有开 | 勿混为一谈 |
| Momentum 公式 | 课堂版为衔接到 Adam | 与最早 Momentum 论文不必逐符号相同 |
| 「韩式」等字幕 | 应为「函数」等 | 以上下文与屏幕纠正 |
| Softmax | 细节见第 3 讲 | 本讲不重复推导 |
| Colab 同一 drive 多处引用 | 同一 notebook 多段演示 | URL 如上 |

**未清晰处**：部分 Colab 远景与公式角标在 720p 下偏糊；关键式已与 TrainingTip.pdf 对照。Skip connection 的 3D Loss 图来自可视化论文截图，非本课现场手绘。

---

## 附：一句话提纲

**技巧不是收藏清单，是处方签。** 先判断病在 **Optimization** 还是 **Generalization**，再看它动的是 **Loss、函数范围、还是搜索算法**——然后才决定要不要 Adam、Dropout、CNN、增强或 AdamW。
