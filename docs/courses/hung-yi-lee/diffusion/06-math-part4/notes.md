# 【生成式AI】Diffusion Model 原理剖析 (4/4)（optional）

- 课程：李宏毅《生成式人工智能》· Diffusion Model 系列
- 学习顺序：第 6 讲（播放列表倒序中的第 1 集）
- 视频：https://www.youtube.com/watch?v=67_M2qP5ssY
- 时长：17:48
- 说明：这一讲是原理剖析四部曲的补充（optional）。老师自己说，前三讲已经把数学推导讲完，这一讲回答一个**推导本身没有给出好答案的问题**：**采样时为什么每一步都要再加随机噪声**，并由此引出 **Diffusion Model 本质上是一种 Autoregressive**，以及它在语音、文本上的延伸，最后讨论 Diffusion Model 成功的关键。

---

## 目录

1. [本讲要回答的问题：采样为什么还要加噪声](#1-本讲要回答的问题采样为什么还要加噪声)
2. [类比一：语言模型生成句子时为什么要 Sample](#2-类比一语言模型生成句子时为什么要-sample)
3. [类比二：语音合成在推理时也需要随机性](#3-类比二语音合成在推理时也需要随机性)
4. [Diffusion Model 是一种 Autoregressive：一次到位改成 N 次到位](#4-diffusion-model-是一种-autoregressive一次到位改成-n-次到位)
5. [实验验证：把采样噪声系数设为 0 会怎样](#5-实验验证把采样噪声系数设为-0-会怎样)
6. [回顾 DDPM 的训练与采样算法](#6-回顾-ddpm-的训练与采样算法)
7. [延伸到语音：WaveGrad](#7-延伸到语音wavegrad)
8. [延伸到文本：离散数据的困难与两类解法](#8-延伸到文本离散数据的困难与两类解法)
9. [Diffusion Model 为什么成功：把 Autoregressive 的优势放进 Non-Autoregressive](#9-diffusion-model-为什么成功把-autoregressive-的优势放进-non-autoregressive)
10. [Mask-Predict：文本上的迭代式生成](#10-mask-predict文本上的迭代式生成)
11. [影像上的 Mask-Predict：MVTM 与 MaskGIT](#11-影像上的-mask-predictmvtm-与-maskgit)
12. [与 Autoregressive 逐 token 生成的对比，以及结论](#12-与-autoregressive-逐-token-生成的对比以及结论)
13. [核心直觉与工程经验](#13-核心直觉与工程经验)
14. [公式与数字核对 / 口播勘误](#14-公式与数字核对--口播勘误)

---

## 1. 本讲要回答的问题：采样为什么还要加噪声

![DDPM 采样算法与“为什么不直接取 Mean”](slides/01.webp)

老师开场说：**讲到这里，还有一个问题没有解决——为什么最后还要多加一个 noise 呢？**

先看幻灯片上的 **Algorithm 2 Sampling**（DDPM 的采样过程）：

1. $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
2. **for** $t = T, \ldots, 1$ **do**
3. $\quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t > 1$, else $\mathbf{z} = \mathbf{0}$
4. $\quad \mathbf{x}_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \textcolor{red}{\sigma_t \mathbf{z}}$
5. **end for**
6. **return** $\mathbf{x}_0$

符号说明：

- $\mathbf{x}_T$：采样的起点，从标准高斯 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 中抽出的纯噪声。
- $T$：总的扩散步数；循环从 $t=T$ 一路倒推到 $t=1$。
- $\mathbf{x}_t$：第 $t$ 步时仍然带噪声的样本；$\mathbf{x}_{t-1}$：去掉一点噪声之后的样本。
- $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$：训练好的噪声预测网络（参数为 $\theta$），输入当前带噪样本 $\mathbf{x}_t$ 和时间步 $t$，输出对所加噪声的估计。
- $\alpha_t = 1-\beta_t$，$\beta_t$ 是前向过程第 $t$ 步加入的噪声强度；$\bar{\alpha}_t = \prod_{s=1}^{t}\alpha_s$ 是从第 1 步到第 $t$ 步的累积乘积。
- $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$：**每一步额外采样的随机噪声**。注意第 3 行规定 **当 $t=1$ 时 $\mathbf{z}=\mathbf{0}$**，也就是最后一步不再加噪声。
- $\sigma_t$：这一步所加随机噪声的标准差（幻灯片用红线标出 $\sigma_t\mathbf{z}$ 这一项）。

幻灯片下方的示意图把这件事画成：一个带噪声的方块进入 **Denoise** 模块，输出的是 **Mean of Gaussian**（高斯分布的均值），然后再经过 **sample** 得到带随机性的噪声图。幻灯片的问题是：**為什麼不直接取 Mean？**

老师的推理：

- 有人可能会说：既然 denoise 模块的输出本来就是一个 **Gaussian distribution**，而网络真正算出来的**只是这个 Gaussian 的 mean**，那么做 sample 时当然要加上一个 noise，这代表**把 Gaussian 的 variance 这一项考虑进去**。
- 但老师接着问：**为什么在 inference 的时候不直接取 mean 呢？** 直接取 mean，就等于取这个 Gaussian distribution 中 **probability density 最大**的那个输出，**这样不是也很合理吗？为什么一定要做 sample 呢？**
- 老师坦白：**在文献上没有找到非常好的答案，以下只是我的猜测**，大家听听就好。

> 这一讲的风格：不是严格证明，而是用**语言模型**和**语音合成**两个领域的经验现象做类比，再给出一个助教实际跑出来的实验作为佐证。

---

## 2. 类比一：语言模型生成句子时为什么要 Sample

![语言模型逐步生成，取概率最大的行不行](slides/02.webp)

老师说，同样的问题也可以问：**为什么 Language Model 在产生文句的时候，一定要做 Sample 呢？**

幻灯片展示了语言模型的自回归生成：

- 输入「甚麼是機器學習？」，模型输出下一个字的概率分布，柱状图里有「器」「好」「機」等候选。幻灯片在旁边用红字问：**取機率最大的不行嗎？**
- 把生成的字接回输入，变成「甚麼是機器學習？機」，再预测下一个字，概率最高的是「器」。
- 一直生成下去，直到模型输出 **END**：「甚麼是機器學習？機器學習是一門很深奧……。」

也就是说，语言模型每一步都先产生一个**概率分布**，再从这个分布里 **sample** 出一个字。

老师列举常见的反驳与追问：

- 有人会说，做 Sample 的好处是**每次问同一个问题，答案都不一样**，这样比较有趣（老师用开玩笑的方式说，可以拿来制造各种说法）。
- 但很多应用其实**希望模型的输出每次都是固定的**。那为什么不能固定住，每次都取概率最大的字，让模型每次都回答概率最大的句子？**为什么需要有随机性？**

### 2.1 论文观察：取概率最大会导致“跳针”

![The Curious Case of Neural Text Degeneration 的生成对比](slides/03.webp)

老师指出，这个问题过去已经有人研究过，论文是 **The Curious Case of Neural Text Degeneration**（https://arxiv.org/abs/1904.09751），当时是在 **GPT-2** 上做的研究。

论文的发现：

- 如果**每一步都取概率最大的词汇**，输出结果会是**不断重复的句子**，机器会开始**不断跳针、讲重复的话**。
- 做 sampling 时机器虽然比较会说一些奇奇怪怪的话，但**跟跳针比起来，sample 的结果比较好**。**取概率最大的，机器容易跳针。**

幻灯片上的例子，给定同一段 Context：

> **Context:** In a shocking finding, scientist discovered a herd of unicorns living in a remote, previously unexplored valley, in the Andes Mountains. Even more surprising to the researchers was the fact that the unicorns spoke perfect English.

- **Beam Search, b=32**（近似在找高概率的续写）：续写反复出现 “Universidad Nacional Autónoma de México”，例如 “The study, published in the Proceedings of the National Academy of Sciences of the United States of America (PNAS), was conducted by researchers from the Universidad Nacional Autónoma de México (UNAM) and …”，之后不断重复同样的机构名称。幻灯片把重复的部分标成蓝色。
- **Pure Sampling**：续写是 “They were cattle called Bolivian Cavalleros; they live in a remote desert uninterrupted by town, and they speak huge, beautiful, paradisiacal Bolivian linguistic thing. …” 内容虽然有些奇怪，但**不会陷入重复**，读起来更像正常的叙述。幻灯片把这部分标成红色。

### 2.2 为什么会这样：人写的文章并不总是选概率最大的词

![Beam Search 与人类文本中每个词的概率对比](slides/04.webp)

论文做了一个分析，幻灯片标题是 **Beam Search Text is Less Surprising**。

- 图的横轴是 **Timestep**（文本中的位置），纵轴是 **Probability**。
- **蓝色线是 Beam Search** 生成的文本：每个词在语言模型下的概率**几乎一直贴近 1**。
- **橙色线是人写的句子**（Human）：概率**上下剧烈起伏**，很多位置的概率很低。

老师的解读：

- 用语言模型去计算人写的文章里**每一个字**的概率，会发现**人写出来的文章，用字遣词并不是选概率最大的那一个词汇**。
- 再看机器写的文章：让机器每一次都产生概率最大的那个字，虽然**整句的概率是最大的**，但它就是一个很奇怪的句子，**不断重复同样的话**，例如一直说 “state of the art, state of the art, state of the art”，反复讲一样的话、不断跳针。
- 所以：**做生成的时候，概率最大的那个输出，未必是最好的结果。**
- 人写文章时也许并不会选概率最大的词汇。**选概率最大的词汇，可能是最常见的词汇，但也是最无聊的，而且会反复出现同样的内容。**

幻灯片下方两段文字：

- **Beam Search**：反复出现 “…to provide an overview of the current state-of-the-art in the field of computer vision and machine learning, and to provide an overview of the current state-of-the-art …”，典型的重复。
- **Human**：内容多样，例如 “…which grant increased life span and three years warranty. The Antec HCG series consists of five models with capacities spanning from 400W to 900W. …” 信息不断变化。

---

## 3. 类比二：语音合成在推理时也需要随机性

![Tacotron 语音合成模型与推理时使用 dropout](slides/05.webp)

老师说：**这是在文字上面的观察，其实在语音上也有一样的观察。**

- 语音合成的模型可以用 **end-to-end model** 来做：输入一段文字，输出直接是声音，用一个 **sequence-to-sequence model** 来训练。
- 这类 sequence-to-sequence 模型在语音上的发展也蛮早的，老师引用的是 **2017 年**的论文（幻灯片链接 https://arxiv.org/abs/1712.05884，即 **Tacotron 2**）。老师称它为**最早成功把 sequence-to-sequence 用在语音合成上的论文**之一。

老师分享实验室的经验（工程故事）：

- 当年实验室也想自己 implement 这个 sequence-to-sequence model，训练 end-to-end TTS，**有很长一段时间都做不起来**。
- 直到一位在 Google 工作的朋友告诉他一个 **tip**。这个 tip **说穿了不值钱，但是违反直觉**。
- 这个 tip 是：**要让这种语音合成的 end-to-end model 合成出好的声音，在 inference 的时候要加 dropout。**
- 这和通常的理解不一样：上课讲过，**training 的时候为了防止 overfitting 要加 dropout；照理说 testing、inference 的时候不该加 dropout**。但要得到好的语音合成结果，**testing 的时候要加 dropout**。

幻灯片引用论文原文：

> The convolutional layers in the network are regularized using dropout with probability 0.5, and LSTM layers are regularized using zoneout with probability 0.1. **In order to introduce output variation at inference time, dropout with probability 0.5 is applied only to layers in the pre-net of the autoregressive decoder.**

要点：

- 卷积层用概率 **0.5** 的 dropout 做正则化；LSTM 层用概率 **0.1** 的 **zoneout**。
- **为了在 inference 时引入输出的变化（output variation）**，在推理时对 **autoregressive decoder 的 pre-net** 中的层施加概率 **0.5** 的 dropout，**而且只加在 pre-net 上**。
- 幻灯片结构图：文字经过 **2 Layer Pre-Net**（标注 **dropout**），进入 **2 LSTM Layers**，一路经 **Linear Projection** 输出 **Stop Token**，另一路经 **Linear Projection** 和 **5 Conv Layer Post-Net** 相加，得到 **Mel Spectrogram**，再由 **WaveNet MoL** 生成 **Waveform Samples**。左下角小图是 **3 Conv Layers** 加 **Bidirectional LSTM**。
- 老师说，加上 testing 时的 dropout 之后，**结果就起飞了**。

### 3.1 试听对比

幻灯片左侧有两个喇叭图标：**with dropout** 和 **without dropout**，并注明“感謝杜濤同學提供實驗結果”。

- **有加 dropout**：虽然是比较早期的结果，今天听起来合成得没有那么好，但能听出是在说 **“To be or not to be, that is a question”**。
- **没有加 dropout**：听起来像**机关枪的声音**，根本合成不出语音。老师说，这和刚才语言模型生成句子时**选概率最大就会不断跳针**是一样的道理。

---

## 4. Diffusion Model 是一种 Autoregressive：一次到位改成 N 次到位

![Diffusion Model 是一种 Autoregressive，每一步 denoise 后都要 sample 加噪声](slides/06.webp)

老师接着问：**会不会 Diffusion Model 也是同样的道理呢？**

回顾开学时讲过的观点：**Diffusion Model 其实是一种 Autoregressive Model 与 Non-Autoregressive Model 综合妥协的结果。**

- 如果**一次到位**，通常产生出来的结果不够好。
- 所以可以把**「一次到位」改成「N 次到位」**，这就是 Diffusion Model 的概念。

幻灯片：**Diffusion Model 是一種 Autoregressive**，副标题 **「一次到位」改成「N 次到位」**。画面从一张纯噪声图开始，经过 **Denoise** 得到稍微去噪的图，再经过一次 **Denoise** 得到猫的图像，后面还有更多步。每一次 denoise 的输出下方都有向上的箭头，标注 **Sample (Add noise)**。

老师的类比推理：

- **每一次做 Denoise，就好像是 Autoregressive 里面的一个 Step。**
- 既然做 Autoregressive 的时候，**每一个 step 应该要加一点随机性，结果才会好**（语言模型要 sample，语音合成推理时要开 dropout），
- 那么**也许在做 Denoise 的时候，也应该要加一点随机性，结果才会好**。

> 这就是老师对“采样时为什么加噪声”的猜测：**把每一次去噪看成自回归生成的一步，这一步如果总是取分布的均值（相当于取概率最大的输出），就容易得到平庸、退化的结果；加入随机噪声相当于做了一次 sample。**

---

## 5. 实验验证：把采样噪声系数设为 0 会怎样

![采样实验：sigma_t 按论文设置与 sigma_t = 0 的结果对比](slides/07.webp)

老师说，为了验证这个说法，他**请助教跑了一下结果**（幻灯片：**感謝伏宇寬助教提供結果**）。

实验设置与结果：

- 如果 **$\sigma_t$ 就跟 paper 上设的一样**，从同样的 $\mathbf{x}_T$ 出发，可以生成一张**动漫人物头像**（幻灯片右上：**$\sigma_t$ as paper**）。
- 但如果从**同样的 $\mathbf{x}_T$** 出发，把 **$\sigma_t$ 设为 0**，**就生成不出图来**，生成出来的**只是一张颜色单一的图**（幻灯片：**$\sigma_t = 0$**，右下方是一张几乎均匀的浅橙色图）。

所以，**看起来加上这个 noise 是需要的**。

把 $\sigma_t = 0$ 代入第 4 行，采样更新就退化成**每一步都直接取高斯的均值**：

$$
\mathbf{x}_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right)
$$

也就是幻灯片下方示意图中“直接取 Mean of Gaussian、不做 sample”的做法。实验说明这样做无法得到正常图像。

老师小结：

- 这就是 Diffusion Model 里面的**玄机**。
- 之前已经讲过：**训练时为什么不是一次一次地加 noise，而是一步到位加一次 noise，就直接让网络去 denoise**。
- 这一讲顺便说明了：**为什么在做 Sampling 的时候需要加 noise**。

---

## 6. 回顾 DDPM 的训练与采样算法

![DDPM 原论文中的训练算法与采样算法](slides/08.webp)

幻灯片是 **Denoising Diffusion Probabilistic Models** 论文中的两个算法。

**Algorithm 1 Training**

1. **repeat**
2. $\quad \mathbf{x}_0 \sim q(\mathbf{x}_0)$
3. $\quad t \sim \mathrm{Uniform}(\{1,\ldots,T\})$
4. $\quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
5. $\quad$ Take gradient descent step on
   $$\nabla_\theta \left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\, t\right) \right\rVert^2$$
6. **until** converged

训练算法的含义：

- $\mathbf{x}_0 \sim q(\mathbf{x}_0)$：从真实数据分布中取一张干净的图。
- $t \sim \mathrm{Uniform}(\{1,\ldots,T\})$：**随机抽一个时间步**，而不是从 $T$ 一步步加噪到 1。
- $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$：采样一份要加的高斯噪声。
- $\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$：利用前向过程的闭式形式，**一步到位**把 $\mathbf{x}_0$ 变成第 $t$ 步的带噪样本 $\mathbf{x}_t$。
- 训练目标是让网络 $\boldsymbol{\epsilon}_\theta$ 预测出真正加上去的噪声 $\boldsymbol{\epsilon}$，损失是两者之差的平方范数。

**Algorithm 2 Sampling**：与第 1 节相同，从 $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 开始，反复用

$$
\mathbf{x}_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t \mathbf{z},
\qquad
\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\ \text{if } t>1,\ \text{else } \mathbf{z}=\mathbf{0}
$$

逐步去噪，最后返回 $\mathbf{x}_0$。

对比可以看出：**训练时可以一步到位地构造任意时间步的带噪输入；生成时却必须从纯噪声出发，一步一步地去噪，而且除最后一步外每一步都要加上随机噪声 $\sigma_t\mathbf{z}$。**

---

## 7. 延伸到语音：WaveGrad

![WaveGrad：在一维波形上做扩散与去噪](slides/09.webp)

老师说：**Diffusion Model 不是只能用在影像上，在语音上也可以做 Diffusion Model，文本上也可以做。**

- 把 Diffusion Model 用在语音合成上，**跟影像上就是一模一样的**。
- 本来影像的输入是 **2D** 的东西，现在把输入变成 **1D** 的东西。
- 从一个**完全是高斯噪声的样本**出发，然后**慢慢一步一步地做 Denoise**，把它变成一段声音信号，就可以做语音合成。

其中一个比较知名的方法是 **WaveGrad**（https://arxiv.org/abs/2009.00713）。

幻灯片内容：

- 上方是一排红色波形：最左边是杂乱的噪声波形，往右逐渐显现出语音的起伏结构。
- 下方是图形模型：$\mathbf{y}_N$ 由前面的噪声出发，经过 $\mathbf{y}_{n+1}$ 到 $\mathbf{y}_n$，最后到 $\mathbf{y}_0$。
- 向右的箭头标注 **Denoising**：$p_\theta(\mathbf{y}_n \mid \mathbf{y}_{n+1}, x)$，表示在条件 $x$（例如文本或声学特征）下，从 $\mathbf{y}_{n+1}$ 去噪得到 $\mathbf{y}_n$。
- 向左下方的回弯箭头标注 **Diffusion**：$q(\mathbf{y}_{n+1} \mid \mathbf{y}_n)$，表示前向加噪过程。

老师的评价：它**基本上跟 DDPM 没有什么差别**，所以没什么好讲的，**只是把输入从 2D 的 noise 换成 1D 的 noise 而已**。

---

## 8. 延伸到文本：离散数据的困难与两类解法

### 8.1 困难：文本是离散的，没法直接加高斯噪声

老师说：**把 Diffusion Model 做在文字上就很麻烦了，至少你没办法直接 apply DDPM。**

原因：

- 做 Diffusion Model 时，我们希望对输入的 image 或一段声音信号**一直加高斯 noise**，加到最后它**变成只有高斯 noise**，看不出来原来是什么。
- 但**文字是 discrete 的东西**，没办法对一个离散的东西一直加 noise，让它变成完全的高斯、看不出原来是什么。
- 所以文本上要用 Diffusion Model，**需要其他的解法**，而且已经有很多解法被提出来。老师说今天不讲细节，只讲大方向的概念。

### 8.2 解法一：把噪声加在 latent space（词向量）上

![Diffusion-LM：在连续的词向量上逐步去噪](slides/10.webp)

第一个大方向：**不要把 noise 加在文字上**。文字是离散的，没办法加 noise，那就**加在 word embedding 上**。

- 把文字对应到 **word embedding**，在 **word embedding 上面加 Gaussian noise**，就可以了。

第一篇知名论文是 **Diffusion-LM**（https://arxiv.org/abs/2205.14217）：

- 它是 **unconditional** 的：直接从高斯噪声生成文本。
- 过程是**从高斯 noise 生成 word embedding，再想办法把 word embedding 解回原来的文字**：看生成出来的 word embedding **跟哪些 word embedding 最像**，就把对应的文字取回来。

幻灯片内容：

- 上方 **Difficulty**：“你好嗎？” 经过一系列箭头 **Add noise**，最后变成橙色的噪声图，表示直接在文本上加噪的困难。
- **Solution: Noise on latent space**。
- **Diffusion-LM** 框内：从 **Gaussian Noise** $\mathbf{x}_T$ 开始，经过 **Gradually Denoising** 得到 $\mathbf{x}_{T-1}$、$\mathbf{x}_{T-2}$、…，最后得到 **Word Vectors** $\mathbf{x}_0$，再变成 **Text** $\mathbf{w}$：“Starbucks is a coffee shop.”
- 下方 **Classifier**：一个分类器给出 **Parse Tree**，并通过 **Query Classifier** 与 **Gradient Update** 影响去噪过程，用来做可控生成。

![DiffuSeq：序列到序列任务中在潜在空间做扩散](slides/11.webp)

另一篇是 **DiffuSeq**（https://arxiv.org/abs/2210.08933）：

- 它是一个 **sequence-to-sequence** 的模型。
- **概念也是一样，反正就是在 latent representation 上面做 Diffusion。**

幻灯片内容：

- 从左到右：**Partial Gaussian Noise** $\mathbf{z}_T$ → … → $\mathbf{z}_t$ → $\mathbf{z}_{t-1}$ → $\mathbf{z}_0$，再经过 **Word Embeddings** 与 **Text** 之间的转换，最后到 **Sequence to Sequence** 的例子：输入 “How long was the trip?”，输出 “It was a year.”（E.g. Open-Domain Dialogue）。
- 向左的过程是 **Reverse process** $p_\theta(\mathbf{z}_{t-1}\mid\mathbf{z}_t)$；向右的过程是 **Forward process** $q(\mathbf{z}_t\mid\mathbf{z}_{t-1})$，图中标有 **Gaussian Noise**。
- $\mathbf{z}_0$ 与文本之间有 **Embedding map** $q_\phi(\mathbf{z}_0\mid\mathbf{w})$ 和 **Rounding** $p_\theta(\mathbf{w}\mid\mathbf{z}_0)$。Rounding 就是把连续向量**取回最接近的词**。
- 图中 $\mathbf{w}^x$ 是输入序列，$\mathbf{w}^y$ 是输出序列，两者的 embedding 一起参与扩散，所以它能做条件式的 seq2seq 生成。

### 8.3 解法二：不加高斯噪声，改用其他 diffusion process

![DiffusER 与基于 MASK 的文本扩散](slides/12.webp)

另一个想法：**假设高斯 noise 不能加在文字这种离散的东西上，那能不能想一些其他种类的 noise、其他种类的 diffusion process 加到文字上呢？**

- 有另外一个系列的工作，走向就是**把其他种类的 diffusion process 加到文字上**。
- 所以它们的 **noise distribution 就不是高斯**。
- 例如幻灯片下方的例子：**noise 就是全部都是 MASK**。它们的 $\mathbf{x}_T$ 是**全部都是 MASK 的句子**，然后再**慢慢地把被 MASK 的地方填回来**。

幻灯片内容：

- **Solution: Don’t add Gaussian noise**。
- **Diffusion via Edit-based Reconstruction (DiffusER)**（https://arxiv.org/abs/2210.16886）：图中左侧向下是 **Reconstruction Process**，右侧向上是 **Corruption Process**。句子从 “filter Toronto guilty trough feel” 开始，逐步编辑成 “These model guilty named DiffusER”，再到 “These model named DiffusER uses editing procedures”，中间有插入、删除、替换等编辑操作，边上标注 $p_\theta(x_{T-1}\mid x_T)$、$q(x_T\mid x_{T-1})$ 等转移概率。
- 下方的 MASK 例子（https://arxiv.org/abs/2107.03006）：
  - $t = 128$：[MASK] [MASK] [MASK] [MASK] [MASK] [MASK] …
  - $t = 25$：In response [MASK] [MASK] the demands , [MASK] [MASK]y Workers union said [MASK] backflow fund [MASK]s would face further investigation and a fine .
  - $t = 0$：In response to the demands , the Community Workers union said the backflow fund managers would face further investigation and a fine .
- 可以看到，随着 $t$ 从 128 降到 0，**MASK 越来越少，句子越来越完整**。

---

## 9. Diffusion Model 为什么成功：把 Autoregressive 的优势放进 Non-Autoregressive

![之前上课的投影片：各个击破加一次到位](slides/13.webp)

老师提问：**到底为什么 Diffusion Model 会这么成功呢？**

- 前面有一堆很复杂的推导，**那些推导可能也没那么重要**。
- 老师认为，Diffusion Model **真正成功的关键**，就是之前上课讲的：**把「一次到位」改成「N 次到位」，把 Auto-Regressive Model 的优势加到 Non-Auto-Regressive 里面来。**

幻灯片是之前上课的投影片，标题 **各個擊破 + 一次到位**：

- 上排：一隻在雪地的貓 → **一次到位** → 一张模糊的猫 → **一次到位** → 一张清晰的黑猫 → ……
- 下排：把「一次到位」改成「N 次到位」——从模糊的猫开始，经过 **一次到位** 得到更清晰的猫。
- 幻灯片下方写着：**疑？這聽起來很像 Diffusion Model**。

为什么说这很重要？因为**过去其实也有其他方法显示出：只要把 Non-Auto-Regressive 的 model 改成带有 Auto-Regressive 的特性，就可以得到很好的结果**。这些论文的精神与 Diffusion Model 相似，**论文里并没有提到 maximize log likelihood 等等这些数学式，但它们也可以得到很好的结果**。

---

## 10. Mask-Predict：文本上的迭代式生成

其中一个方法叫做 **Mask-Predict**（https://aclanthology.org/D19-1633/）。老师说这种方法在很多地方都有用到，不一定叫这个名字，这里就叫它 Mask-Predict。

### 10.1 一次到位的 Non-Autoregressive 会遇到什么问题

![Mask-Predict 第一次并行预测，各位置概率分布互相矛盾](slides/14.webp)

例子是一个 NLP 对话问题：

- **Encoder** 读入的句子是：**「請問李宏毅的職業是甚麼？」**
- 这个问题有两个可以回答的答案：**演員** 或 **老師**（幻灯片上写着 “(可以回答演員或老師)”）。
- 之前讲过：**如果同样的输入可以有不同的答案，对 Non-Auto-Regressive 的 model 来说，可能会产生非常糟的结果。**

假设有一个 **Non-Auto-Regressive、一次到位**的 **Decoder**：

- 输入一串 **[MASK] [MASK] [MASK]**，它把这些 MASK **同时**变成文字。
- 因为它**无法决定答案应该是“演員”还是“老師”**，所以：
  - 第一个位置出现 **演** 和 **老** 的概率都很大；
  - 第二个位置出现 **員** 和 **師** 的概率都很大；
  - 第三个位置倾向于 **[END]**。
- 幻灯片上，第一次采样的结果是 **老 0.3**、**員 0.8**、**[END] 0.9**。也就是第一个字采到了“老師”的“老”，第二个字却采到了“演員”的“員”，拼起来变成 **“老員”**，是一个不存在的词。

老师说：**最后你做 sample 的时候，结果就会（出问题）。**

### 10.2 Mask-Predict 的做法：把低概率的位置重新盖住

![第一次结果中低概率的“老”被重新换成 MASK](slides/15.webp)

**怎么办呢？** Mask-Predict 的想法：

- **如果第一次出现的结果不够好，那就再做第二次。**
- 把 sample 出来的结果里**概率比较低的**部分，用 **MASK** 盖住。采样时你知道每个字原来的概率是多少，所以可以挑出概率低的位置。
- 然后**重新再做一次生成**。

幻灯片上，“老”的概率只有 **0.3**，所以第一个位置被重新换成 **[MASK]**；“員 0.8”和“[END] 0.9”概率较高，被保留下来。

![第二次解码得到“演員”](slides/16.webp)

第二次生成：

- 这时 **“員”已经给定**。
- 既然“員”已经给定，**被 MASK 的位置就比较有可能直接把“演”填进去**，因为“演”+“員”=“演員”是一致的答案。
- 幻灯片上方的第二个 Decoder 输出 **演、員、[END]**。
- 这样就可以**解决 Non-Auto-Regressive model 举棋不定的问题**。

老师总结：

- 本来**只做一次** Non-Auto-Regressive，结果是差的；
- 但是我们**在另外一个方向上做 Autoregressive**（也就是沿着迭代次数这个方向，一步步修正），**就可以解决 Non-Auto-Regressive model 的劣势**。

---

## 11. 影像上的 Mask-Predict：MVTM 与 MaskGIT

老师说：**像这样子的方法不只用在 NLP 上，也用在影像上。** 影像上的一个做法是 **MVTM**，即 **Masked Visual Token Modeling**。

### 11.1 先训练 Autoencoder，把图片变成离散 token

![MVTM：用 VQ Autoencoder 把图片变成离散视觉 token，再训练双向 Transformer 预测被遮住的 token](slides/17.webp)

- 先 **train 一个 Autoencoder**。这个技术在讲 **Stable Diffusion** 的时候也看到过。
- Autoencoder 把一张图片变成**一堆 code**，再把这些 code **还原成原来的图片**。之后的操作**都只在这些 code 上面进行**。
- 幻灯片上半部分 **Tokenization**：Input（两只企鹅）→ **Encoder** → **VQ** → **Visual Tokens**（彩色格子）→ **Decoder** → **Reconstruction**（还原出的两只企鹅）。

### 11.2 训练：遮住一部分 token，让模型预测回来

- 在 MVTM 的训练中，把一张图片的 code 中**一些地方盖住**。
- 所谓盖住，就是把这些 **discrete 的 token**（就像文字一样）中的一部分，**换成 MASK token**，也就是换成一个**特殊的符号**。
- 然后训练一个模型，**把 MASK 的地方预测回来**。
- 幻灯片下半部分 **Training / Masked Visual Token Modeling (MVTM)**：**Masked Tokens** → **Bidirectional Transformer** → **Predicted Tokens**。

幻灯片右上角列出两篇参考：https://arxiv.org/abs/2202.04200 与 https://arxiv.org/abs/2301.00704。

### 11.3 生成：从全部 MASK 开始，反复遮住低信心的位置

![MaskGIT 生成开始：全部都是 MASK](slides/18.webp)

训练完成后，**生成图片（inference）时**的做法：

- 一开始，图**全部都是 MASK**。幻灯片左上角是一个灰色格子，每个位置都是被遮住的 token。
- 下方是 **Scheduled Parallel Decoding with MaskGIT** 的原论文生成过程，上排是 token 图，下排是对应解码出的图像，从 $t=0$ 到 $t=7$。$t=0$ 时几乎全部是 MASK，图像很模糊；$t=7$ 时得到清晰的火烈鸟。

![全部 MASK 送入 Decoder，一次并行预测出所有 token](slides/19.webp)

- 把**全部都是 MASK 的图丢进 Decoder**，Decoder 就**产生一张图片**（这里是一组离散 token，幻灯片上是彩色格子）。

![把信心分数较低的 token 重新遮住](slides/20.webp)

- 但是产生出来的结果里，**一些信心分数比较低的部分，要再盖住、重新 MASK**，然后再**重新生成**。
- 幻灯片上，第一次预测出的彩色格子中，一部分位置变回了灰色，只保留了较有信心的 token。

![反复迭代：Decoder 预测、重新遮住、再交给 Decoder](slides/21.webp)

- 用这个方法 **iteratively** 地做，也可以产生很好的结果。
- 幻灯片上方画出完整循环：**全部 MASK → Decoder → 预测结果 → … → 部分重新 MASK → Decoder → …**

老师对原论文生成过程的描述：

- 一开始全部都是 MASK，丢进 Decoder 产生一个结果，但**很多地方的 confidence 都很低，所以只有非常少的地方被保留下来**。
- 没关系，**再做一次 Decode**，**更多地方被保留下来**，然后一步一步做下去，**产生出来的图片就越来越好**。

老师特别提醒：

- 这里每一步都可以把 token 丢到一个 Decoder 里面，但**那个 Decoder 跟这里的 Decoder 不是同一个**，希望大家不要误解。
- 这里的 **Decoder 是用来产生这些 Discrete Token 的**；另外还有**一个 Decoder 从 Discrete Token 产生 Image**。
- 随着迭代进行，这些 Image 会**越来越清晰**。

---

## 12. 与 Autoregressive 逐 token 生成的对比，以及结论

![MaskGIT 并行迭代解码与 Autoregressive Transformer 逐 token 解码的对比](slides/22.webp)

如果跟 **Auto-Regressive Model** 比起来：

- 文献上这些模型**都会自称是 Non-Auto-Regressive**。但所谓的 Non-Auto-Regressive，**要看是相对于谁讲**。
- **相对于**把生成这些 token 当作一个 Language Model、直接训练一个 GPT 来逐个生成 token 的做法，它们是 Non-Auto-Regressive 的（可以并行）。
- **相对于**过去**一次就把整张图片产生出来**的做法，它们**又加入了 Autoregressive 的特色**。

幻灯片对比：

- **Scheduled Parallel Decoding with MaskGIT**：$t=0$ 到 $t=7$，**每一步同时确定多个 token**，火烈鸟逐渐清晰，**8 个时刻**就能得到完整图像。
- **Sequential Decoding with Autoregressive Transformers**：$t=0$、$t=1$、…、$t=120$、$t=200$、$t=255$。**一个一个 token 生成**，前面大部分区域是黑色（尚未生成），要到很后面才看到火烈鸟的头部和颈部。

老师的评价：

- 如果做 Autoregressive model，生成图片时就是**一个一个 token 生出来**，要花**非常长的时间**才能把图产生出来，不过产生出来的图可能非常清晰。
- 这种**把 Autoregressive 的特色加入 Non-Auto-Regressive model** 的方法，可以**截长补短**，弥补 Non-Auto-Regressive 的劣势。
- 而且它**只要比较少的 iteration**，就可以产生**跟 Autoregressive 一样好的结果**，因为它**不是只产生一个 token，而是一次产生一堆 token**。

最后老师提到：

- 最近看到 **Google** 有一篇做影像生成的论文，效果比 Diffusion Model 更好，**其实就是用这样子 Mask-Predict 的方法，没有用 Diffusion Model**。
- 所以看起来，**有没有用 Diffusion Model 可能也没有那么重要**。
- **重点是把 Non-Auto-Regressive Model 加入 Auto-Regressive 的优势，这可能是 Diffusion Model 成功的关键。**

---

## 13. 核心直觉与工程经验

1. **采样噪声不是可有可无的装饰。** DDPM 采样公式最后一项 $\sigma_t\mathbf{z}$ 看起来只是“从高斯里抽样”，但把 $\sigma_t$ 设成 0、每一步都取均值，实验中只能得到一张颜色单一的图。**生成时要保留随机性。**
2. **“概率最大”不等于“最好”。** 语言模型每步取最大概率会跳针、重复；人写的文本里很多词在模型看来概率并不高。生成任务评价的是整体质量，不是单步概率。
3. **推理阶段的随机性可以是有意设计的。** Tacotron 2 论文明确写着，为了在 inference 时引入 output variation，要对 autoregressive decoder 的 pre-net 施加概率 0.5 的 dropout。**训练用的正则化技巧，在生成模型的推理阶段可能承担“注入随机性”的角色。** 遇到端到端 TTS 合成失败、输出单调或重复时，值得检查推理时是否关闭了这类随机性。
4. **把去噪的每一步看成自回归的一步。** 这是老师解释采样噪声的核心类比：自回归每一步需要 sample，去噪每一步也需要加噪声。
5. **最后一步不加噪声。** 采样算法第 3 行规定 $t=1$ 时 $\mathbf{z}=\mathbf{0}$，最终输出不再掺入随机噪声。
6. **连续信号可以直接套 DDPM，离散符号不行。** 图像是 2D 连续值，波形是 1D 连续值，都可以逐步加高斯噪声；文本是离散符号，需要改到连续的 latent（词向量）上加噪，或者换成 MASK、编辑等非高斯的破坏过程。
7. **从连续表示回到离散文本需要 rounding。** 在词向量上做扩散后，要找最接近的词向量，把文字取回来。
8. **迭代修正是共同的成功模式。** Mask-Predict、MVTM、MaskGIT 并不使用扩散的数学推导（没有 maximize log likelihood 那一套），但都采用“先并行生成，再把不可靠的部分遮住重做”的迭代方式，同样能得到好结果。
9. **并行迭代兼顾质量与速度。** 一次产生一堆 token，只重新生成低信心的部分，因此迭代次数远少于逐 token 的自回归生成。
10. **“Non-Autoregressive”要看参照对象。** 相对逐 token 的 GPT 式生成，MaskGIT 是并行的；相对一次生成整张图，它又是迭代的、带有自回归特色的。

---

## 14. 公式与数字核对 / 口播勘误

### 14.1 公式核对

| 位置 | 幻灯片原文 | 核对结果 |
|---|---|---|
| 采样第 1 行 | $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ | 正确 |
| 采样第 3 行 | $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t > 1$, else $\mathbf{z} = \mathbf{0}$ | 正确，最后一步不加噪声 |
| 采样第 4 行 | $\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t\mathbf{z}$ | 与 DDPM 论文一致 |
| 训练第 5 行 | $\nabla_\theta \left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}, t) \right\rVert^2$ | 与 DDPM 论文一致 |
| WaveGrad | $p_\theta(\mathbf{y}_n \mid \mathbf{y}_{n+1}, x)$，$q(\mathbf{y}_{n+1} \mid \mathbf{y}_n)$ | 与幻灯片一致 |
| DiffuSeq | $p_\theta(\mathbf{z}_{t-1}\mid\mathbf{z}_t)$，$q(\mathbf{z}_t\mid\mathbf{z}_{t-1})$，$q_\phi(\mathbf{z}_0\mid\mathbf{w})$，$p_\theta(\mathbf{w}\mid\mathbf{z}_0)$ | 与幻灯片一致 |

补充：DDPM 论文中常用 $\sigma_t = \sqrt{\beta_t}$ 或后验方差的平方根 $\tilde{\beta}_t^{1/2}$。本讲幻灯片只写 $\sigma_t$，没有指定具体取法，笔记保持幻灯片写法。

### 14.2 数字与名称核对

- Tacotron 2：卷积层 dropout 概率 **0.5**，LSTM 层 zoneout 概率 **0.1**，推理时只在 autoregressive decoder 的 **pre-net** 上施加概率 **0.5** 的 dropout。与幻灯片引用一致。
- 语言模型退化论文：**The Curious Case of Neural Text Degeneration**，https://arxiv.org/abs/1904.09751，例子为 **Beam Search, b=32** 与 **Pure Sampling**。
- 实验致谢：幻灯片写 **感謝伏宇寬助教提供結果**；语音实验写 **感謝杜濤同學提供實驗結果**。
- Mask-Predict 例子中的概率：**老 0.3**、**員 0.8**、**[END] 0.9**。
- 文本 MASK 例子的时间步：**t = 128**、**t = 25**、**t = 0**。
- MaskGIT 并行解码展示 $t=0$ 到 $t=7$；自回归逐 token 解码展示到 $t=255$。

### 14.3 口播勘误（依据幻灯片与上下文校正语音转写）

本视频没有人工字幕，也没有自动字幕，以下依据本地语音转写并对照幻灯片整理。

| 转写听到的内容 | 应为 | 依据 |
|---|---|---|
| 為什麼不直接取命 | 為什麼不直接取 **mean** | 幻灯片“為什麼不直接取 Mean？” |
| Neural Patch Degeneration | Neural **Text** Degeneration | 幻灯片论文标题 |
| GPTQ / GPT-Q | **GPT-2** | 论文在 GPT-2 上研究 |
| 產生文具 | 產生**文句** | 上下文 |
| 卻 GVP 的答案都不出 | 得到的答案都不一樣 | 上下文 |
| 模型的 Open | 模型的 **output** | 上下文 |
| 去激勵最大的 | 取**機率**最大的 | 上下文 |
| stay of the art | **state** of the art | 幻灯片文字 |
| N2N model | **end-to-end** model | 上下文 |
| sequent-to-sequence | **sequence**-to-sequence | 上下文 |
| influence 的時候 | **inference** 的時候 | 上下文 |
| 加抓寶 / 加抓抱 | 加 **dropout** | 幻灯片 |
| Tabletron | **Tacotron** | 论文 |
| 沒有 Dropout 的聲音…機關槍 | 沒有加 dropout 的声音像机关枪 | 上下文 |
| NLV 產生巨值 | **NLP** 產生句子 | 上下文 |
| 同樣的 x' t | 同樣的 $\mathbf{x}_T$ | 采样起点 |
| 輔宇寬助教 | **伏宇寬**助教 | 幻灯片致谢 |
| WebGrid | **WaveGrad** | 幻灯片 |
| 高弦 / 高懸 / 高選的 noise | **高斯** noise | 上下文 |
| display 的東西 | **discrete** 的東西 | 上下文 |
| woe embedding / Wall Embedding | **word embedding** | 上下文 |
| diffusion ln | **Diffusion-LM** | 幻灯片 |
| uncondition 的 | **unconditional** 的 | 上下文 |
| Diffusion Sequence | **DiffuSeq** | 幻灯片 |
| walker | **work**（工作） | 上下文 |
| 「N 次到位」換成「N 次到位」 | 「**一次到位**」改成「**N 次到位**」 | 幻灯片 |
| mass and predict / Mass and Predict | **Mask-Predict** | 幻灯片 |
| 用 Mass 格蓋住 | 用 **MASK** 蓋住 | 上下文 |
| MVPM | **MVTM**（Masked Visual Token Modeling） | 幻灯片 |
| 圖片的扣 | 圖片的 **code** | 上下文 |
| 把 mask 的地方拆回來 | 把 mask 的地方**猜**回來（預測回來） | 上下文 |
| 直接券个 GPT | 直接**訓練**個 GPT | 上下文 |
| 截长裤短 | **截長補短** | 上下文 |
| Match and Predict | **Mask-Predict** | 上下文 |
| 那浩森是比 Diffusion Model 做得更好的 | 效果比 Diffusion Model 做得更好 | 上下文，具体措辞以语义为准 |

### 14.4 说明

- 老师明确表示，关于“为什么采样要加噪声”，**文献上没有找到非常好的答案**，本讲给出的是**他的猜测**，并用助教的实验结果佐证。笔记按老师的原意呈现，不把它写成严格证明。
- 语音合成的试听片段只有声音，无法放进文档；笔记用文字记录了老师描述的听感：有 dropout 时能听出 “To be or not to be, that is a question”，没有 dropout 时像机关枪。
