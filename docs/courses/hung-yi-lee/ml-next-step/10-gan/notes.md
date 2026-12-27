# 李宏毅 ML Next Step 专题 10：GAN (Quick Review)（生成对抗网络快速复习）

- **视频**：58. GAN (Quick Review) — https://www.youtube.com/watch?v=ufcKFjdpT98
- **讲者**：李宏毅（台湾大学）
- **时长**：38:05
- **定位**：对 GAN 做一次**浓缩复习**。老师说明：课程网页上与 GAN 相关的上课录影**长达约 10 小时**，这堂课只把“你需要知道的东西”讲一遍；听完觉得有兴趣，再去看完整录影。同一天的第二堂课讲 **Transformer**。
- **主线**：老师把 GAN 分成**三种形态**——① **Typical GAN**（典型 GAN，随机向量 → 图片）；② **Conditional GAN**（条件 GAN，有配对资料）；③ **Unsupervised Conditional GAN**（无监督条件 GAN，无配对资料，代表是 **Cycle GAN**）。
- **字幕来源**：原视频没有 YouTube 官方字幕，也没有自动字幕。本文根据本地语音转写整理，并与 PPT 画面逐页核对。

---

## 目录

1. 开场：为什么要复习 GAN
2. GAN 的三种形态总览
3. 第一种形态：Typical GAN——Generator 与 Discriminator
4. Typical GAN 的训练算法
5. 生成结果，以及“GAN 很难训练”
6. 第二种形态：Conditional GAN——为什么不能直接用监督学习
7. Conditional GAN 的结构与 Discriminator 的关键设计
8. 应用一：Sound-to-Image（听声音画图）
9. 应用二：Multi-label Image Classification（图像到标签）
10. 应用三：Talking Head（让画中人开口说话）
11. 第三种形态：Unsupervised Conditional GAN 与 Cycle GAN
12. Cycle GAN 用在文字上：离散输出带来的困难
13. 文字风格转换（文句改写）的实验结果
14. 无监督语音辨识
15. 本讲小结
16. 核心直觉与工程经验
17. 公式与数字核对 / 口播勘误

---

## 1. 开场：为什么要复习 GAN（00:00–00:46）

老师开场说，第一堂课要帮大家**复习一下 GAN**：

- 上课录影里有**非常多内容与 GAN 有关**，都放在课程网页上，**大概长达 10 小时**。老师笑说“我想应该没有人要看吧”。
- **如果你对 GAN 没那么有兴趣**，这堂课会把你需要知道的东西告诉你；**如果听完觉得这个东西很棒**，再去把录影看完。
- 第二堂课要讲 **Transformer**。老师也说明自己当天有事，11 点必须离开。

![标题页：Generative Adversarial Network，李宏毅 Hung-yi Lee](slides/01_title.webp)

---

## 2. GAN 的三种形态总览（00:46–01:42）

老师说“GAN 是什么”，并**简单把 GAN 分成三种形态**，然后从第一种开始讲。

![GAN 的三种形态：Typical GAN、Conditional GAN、Unsupervised Conditional GAN](slides/02_three_categories.webp)

| 形态 | 输入 | 输出 | 训练资料 | PPT 示例 |
|---|---|---|---|---|
| **1. Typical GAN** | **random vector**（随机向量，如 $[-0.3, 0.1, 0.9]$） | image | 只有目标领域的图片（如一堆动漫头像） | 动漫头像集合 → Generator → 新的动漫头像 |
| **2. Conditional GAN** | **条件**（如文字 “Girl with red hair”） | image | **paired data**（配对资料：文字与图片一一对应） | 输入文字，输出红发女孩 |
| **3. Unsupervised Conditional GAN** | domain X 的样本（如照片 Photo） | domain Y 的样本（如梵高画作） | **unpaired data**（没有配对关系） | domain X 照片 → Generator → domain Y 梵高风格 |

三种形态的关系可以这样理解：

- **Typical GAN**：**没有条件**，只要求“生成的东西像目标领域”。
- **Conditional GAN**：有条件输入，而且**有配对资料**告诉机器“这个输入应该对应哪个输出”。
- **Unsupervised Conditional GAN**：有条件输入（来自另一个领域），但**没有配对资料**，机器要自己学会两个领域之间的转换。

---

## 3. 第一种形态：Typical GAN——Generator 与 Discriminator（01:42–04:17）

### 3.1 Generator 是一个 function

第一种形态要做的事情是**找一个 Generator（生成器）**：

- **Generator 就是一个 function**。
- 它的输入是一个 **random vector（随机向量）**，输出就是我们要 Generator 生成出来的东西。
- 例子：如果要让机器做**动漫人物生成器**，就收集很多动漫人物的头像，然后想办法让 Generator 学会产生**新的**二次元人物头像。

### 3.2 以二次元人物为例：低维向量 → 高维向量

- 输出是**一张图片**，而一张图片可以看成一个**高维度的向量**。
- 输入是一个**低维度的向量**，比如 **10 维、100 维**。
- 假设图片是 **$96 \times 96$**：它有 $96 \times 96$ 个 pixel，每个 pixel 有 **RGB 三个颜色通道**，所以一张 $96 \times 96$ 的图片可以看成一个 **$96 \times 96 \times 3$** 的向量。
- 所以 Generator 做的事就是：**由低维向量产生高维向量**。

### 3.3 Discriminator：给图片打分

**GAN 有趣的地方在于：我们不只训练一个 Generator**，训练过程中还需要一个 **Discriminator（判别器）**。

- Discriminator 的**输入是一张图片**，**输出是一个分数（score）**。
- 这个分数代表：**现在输入的这张图片，像不像我们要 Generator 产生的二次元人物头像**。
  - 像 → 给**高分**；
  - 不像 → 给**低分**。
- PPT 上写的是：**Larger score means real, smaller score means fake.**（分数越大越像真的，分数越小越像假的。）

![Typical GAN：Generator 把 vector 变成 high dimensional vector；Discriminator 吃图片输出 score](slides/03_typical_gan_g_d.webp)

### 3.4 网络架构取决于任务

- Generator 和 Discriminator **都是 neural network**。
- 架构长什么样，**取决于你要做的任务**：
  - 如果 Generator 要产生**图片**，Generator 里通常会有很多 **deconvolution layer**（反卷积层）；
  - Discriminator 要判断的是一张图片，里面可能就会有 **convolutional layer**（卷积层）；
  - 如果要生成的不是图片，比如**产生一篇文章、一个句子**，Generator 也许会用 **RNN**。
- 老师强调：**今天不讲 Generator 和 Discriminator 的架构**，因为这取决于应用；**接下来讲的内容与具体架构完全没有关系**。

---

## 4. Typical GAN 的训练算法（04:17–09:20）

### 4.1 初始化与交替训练

- Generator 和 Discriminator 都是 neural network，所以先**初始化它们的参数**。
- 之后，**在每一个 training iteration，你要做两件事**：
  1. **Step 1：固定 Generator，只训练（更新）Discriminator**；
  2. **Step 2：固定 Discriminator，只训练（更新）Generator**。

### 4.2 Step 1：固定 G，更新 D

要教 Discriminator 的东西是：**看到好的图片给高分，看到不好的图片给低分**。

- **好的图片从哪里来？** 你有一个资料库，里面都是二次元人物头像，从里面**随机取样（sample）**一些图片，这些对 Discriminator 来说就是**好的图片（real objects）**。
- **不好的图片从哪里来？** 把 Generator 拿出来。一开始 Generator 的参数几乎是随机的，给它一些随机向量，它输出的东西**根本不像二次元人物**，这些对 Discriminator 来说就是**不好的图片（generated objects / fake objects）**。
- 训练目标（PPT）：真实样本标 **1**，生成样本标 **0**。

![Step 1：固定 G，从资料库取样真实图片标 1，G 由随机向量生成假图片标 0，更新 D](slides/04_step1_train_discriminator.webp)

**两种等价的看法：**

- 有人把 Discriminator 当作 **regression** 来做：看到上面（真实）的图片输出 1，看到下面（生成）的图片输出 0。
- 也有人把它当作**分类问题**来做：真实图片是一类，生成图片是另一类。

老师说，**训练 Discriminator 的部分没有什么特别的地方**，跟一般训练 neural network、比如训练 **binary classifier（二元分类器）** 一样。**唯一不同的是**：其中一个类别的资料**不是人标注的，而是机器——也就是 Generator——自己生成的**。

### 4.3 Step 2：固定 D，更新 G——Generator 学着“骗过” Discriminator

- 一般训练 network，我们会定一个 **objective function**，让模型去优化它，或 minimize 一个**人定好的 loss function**。
- **训练 Generator 时，它学习的对象不是人定的 objective function，而是 Discriminator。**
- 也可以想象：**Discriminator 定义了某一种 loss function / objective function**，它等于是**机器自己学出来的 loss function**。
- 通俗的说法（报章杂志上常见）：**Generator 的学习目标就是为了骗过 Discriminator**。PPT 写的是：**Generator learns to "fool" the discriminator**。

![Step 2：Generator learns to fool the discriminator，vector 经过 NN Generator 与 Discriminator，目标是让分数变大](slides/05_step2_generator_fool.webp)

**具体怎么骗：**

1. 让 Generator 产生一些图片，丢给 Discriminator，Discriminator 给这些图片打分。
2. 真正训练时，把 **Generator 和 Discriminator 串在一起，看成一个巨大的 network**。
   - 老师举例：假设 Generator 有 **5 层**、Discriminator 有 **5 层**，合起来就是一个巨大的 **10 层** network（老师一开始口误说成“5 维”，随即更正为“5 层”）。
   - 这个巨大 network 的**输入是一个向量，输出是一个分数**；
   - **中间某一层 hidden layer 的输出，可以看成一张图片**。
3. 训练目标：**让整个 network 的输出（分数）越大越好**。
4. 训练方法**一样是 backpropagation**，只是**固定住对应 Discriminator 的那些层，只调整对应 Generator 的参数**。
5. 调完之后，Generator 的输出变了，新的输出能让 Discriminator 给**比较高的分数**。既然 Discriminator 看到好图片才给高分，**Generator 新产生的图片就是比较好的图片**。

![Generator 与 Discriminator 串成 large network，hidden layer 是生成的图片，固定 D，backpropagation 只更新 G](slides/06_large_network.webp)

### 4.4 交替进行

实际训练时：**训练 Discriminator 一下，再训练 Generator 一下**（训练 Generator 时固定 Discriminator）。有了新的 Generator 之后，它又会产生新的、需要被标为 0 的图片，再去调 Discriminator，再去调 Generator……**Generator 和 Discriminator 就是这样交替训练**。

![完整算法：Learning D（取样真实与生成物件更新 D，固定 G）与 Learning G（固定 D，更新 G 让分数趋近 1）](slides/07_alternating_training.webp)

**把训练过程写成公式（课堂算法的数学表述，便于复习）：**

设真实资料分布为 $p_{\text{data}}$，输入噪声分布为 $p_z$。

- **Discriminator 的目标**：真实图片给高分、生成图片给低分。若把 D 当作输出概率的二元分类器，就是最大化

$$
\max_{D}\; \mathbb{E}_{x \sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{z \sim p_z}\big[\log\big(1 - D(G(z))\big)\big]
$$

- **Generator 的目标**：让自己生成的图片被 D 打高分。老师课堂上的说法是“让输出越大越好”，对应

$$
\max_{G}\; \mathbb{E}_{z \sim p_z}\big[\log D(G(z))\big]
\quad\text{或等价地}\quad
\min_{G}\; \mathbb{E}_{z \sim p_z}\big[\log\big(1 - D(G(z))\big)\big]
$$

- 两者合起来就是原始 GAN 的 **minimax** 目标：

$$
\min_{G}\max_{D}\; V(D, G) = \mathbb{E}_{x \sim p_{\text{data}}}\big[\log D(x)\big] + \mathbb{E}_{z \sim p_z}\big[\log\big(1 - D(G(z))\big)\big]
$$

- **为什么这和“骗过判别器”是一回事**：当 G 固定时，最优判别器为

$$
D^{*}(x) = \frac{p_{\text{data}}(x)}{p_{\text{data}}(x) + p_g(x)}
$$

  把它代回 $V$，可以得到

$$
V(D^{*}, G) = -\log 4 + 2 \cdot \mathrm{JSD}\big(p_{\text{data}} \,\|\, p_g\big)
$$

  其中 $\mathrm{JSD}$ 是 **Jensen–Shannon divergence（JS 散度）**。所以**训练 Generator 相当于在缩小生成分布 $p_g$ 与真实分布 $p_{\text{data}}$ 之间的 JS 散度**；当 $p_g = p_{\text{data}}$ 时 $D^{*}(x) = \tfrac{1}{2}$，$V = -\log 4$。
  > 说明：这一段 JS 散度的推导**本视频没有展开**，老师只在后面提到 WGAN 等改进方法并请大家去看完整录影。这里作为理解“Discriminator 学出来的 loss”的补充。

---

## 5. 生成结果，以及“GAN 很难训练”（09:20–10:23）

- 用这个技术就可以做**二次元人物生成**。老师说二次元人物生成是**另外一门课的作业**。
- 老师展示了他在网络上看到的**最好的二次元人物生成结果**，并说“还蛮惊人的”。

![网上较好的二次元人物生成结果之一，来源 crypko.ai](slides/08_anime_result_1.webp)

![网上较好的二次元人物生成结果之二，猫耳角色，来源 crypko.ai](slides/09_anime_result_2.webp)

### GAN 以“很难训练”闻名

- 但是，**GAN 是以很难被训练起来而闻名的**。
- 有一句俗话：**“No pain, no GAN”**（PPT 上的玩笑图，化用 “No pain, no gain”）。

![GAN is hard to train：玩笑图 NO PAIN NO GAN](slides/10_gan_hard_to_train.webp)

- 所以有很多人提出各种让 GAN 训练得更好的方法。老师举例：
  - 比较知名的是 **WGAN**；
  - 有了 WGAN 以后，又有 **improved WGAN**（WGAN-GP）；
  - 后来还有 **improved improved WGAN**。
- 老师说这些**这里不细讲**，有兴趣可以去看上课录影。

> **补充背景（本视频未展开）**：WGAN 用 **Wasserstein（Earth-Mover）距离**代替 JS 散度来衡量两个分布的差异。当生成分布与真实分布几乎不重叠时，JS 散度接近常数 $\log 2$，梯度会消失；Wasserstein 距离在这种情况下仍能提供有意义的梯度。其目标可写为
>
> $$
> W(p_{\text{data}}, p_g) = \sup_{\|f\|_L \le 1}\; \mathbb{E}_{x \sim p_{\text{data}}}[f(x)] - \mathbb{E}_{x \sim p_g}[f(x)]
> $$
>
> 其中 $f$ 需要满足 **1-Lipschitz** 约束。原始 WGAN 用**权重裁剪（weight clipping）**来近似这个约束，improved WGAN（WGAN-GP）改用**梯度惩罚（gradient penalty）**。

---

## 6. 第二种形态：Conditional GAN——为什么不能直接用监督学习（10:23–13:31）

### 6.1 从“随机生成”到“可控生成”

- 第一种形态是让机器**随机产生**一些东西，但这**不见得是我们要的**。
- 更多时候，我们想要**控制机器产生出来的东西**。例如：能不能训练一个 Generator，**输入一段文字，输出这段文字对应的影像**？比如输入“红头发、红眼睛的女孩”，它就画出相应的图像。
- 这种**根据某一个输入来产生对应输出**的 Generator，叫做 **Conditional GAN（条件 GAN）**。这里以**文字产生影像（Text-to-Image）**为例。

### 6.2 最直觉的方法：直接用监督学习

- 假设能收集到**文字与影像之间的对应关系**：收集一堆图片，并有人标注每张图片对应的文字。
- 就可以完全套用传统的 **supervised learning**：训练一个 network，**输入一段文字，输出一张影像**，希望输出的影像与 **ground truth（正确答案）越接近越好**（PPT：as close as possible）。

![Text-to-Image：传统监督学习方法，输入文字 c 给 NN，输出 image，希望与目标图片越接近越好](slides/11_text_to_image_supervised.webp)

### 6.3 为什么监督学习的结果不好：多答案 → 平均 → 模糊

过去用这种方法训练机器“看文字产生影像”，结果**并不太好**。老师举了一个直观的例子：

- 假设要机器学会**画火车**，但训练资料里有很多不同形态的火车：**正面的火车是火车，侧面的火车也是火车**。
- 对机器来说，当 network 输入“火车”时，**正确答案有好多个**。
- 如果正确答案有好多个，network 会怎么输出？**它会产生正确答案的平均**。
- 所以用 supervised 的方法教机器产生图片，往往发现**产生出来的图片特别模糊**，因为**诸多图片的平均就是模糊的**。
- 产生正面的火车是对的，产生侧面的火车也是对的，但**正面火车与侧面火车的平均是一个“四不像”**，这不是我们要的结果。

PPT 的例子：文字 **“train”** 对应多种火车图片（正面、侧面等），NN 输出的目标（Target of NN output）落在这些图片的平均位置，结果是 **A blurry image!**（一张模糊的图片）。

![文字 train 对应多种火车，监督学习输出正确答案的平均，得到模糊图片](slides/12_blurry_average_output.webp)

**为什么是“平均”（补充推导）**：如果用均方误差训练，

$$
L(\theta) = \mathbb{E}_{(c, x)}\big[\| f_\theta(c) - x \|^2\big]
$$

对固定的条件 $c$，最优输出是

$$
f^{*}(c) = \mathbb{E}\big[x \mid c\big]
$$

也就是**该条件下所有可能正确答案的平均**。当一个条件对应多种差异很大的合理输出时，平均出来的结果就会模糊。**这正是生成问题（structured generation）需要 GAN 的原因之一**：GAN 的 Discriminator 不要求输出逼近某一个固定答案，而是判断输出“像不像真实资料、是否符合条件”，因此可以产生**清晰但多样**的结果。

### 6.4 Conditional GAN 仍然可以用配对资料

- 所以这里需要新技术，例如用 **Conditional GAN** 做根据文字的影像生成。
- 做 Conditional GAN 时，**一般也需要 paired data**，也就是 image 与文字的对应关系，所以这个训练是 **supervised** 的；**但它与一般 supervised learning 的训练目标不太一样**。
- 事实上，Conditional GAN 也可以在 **unsupervised** 的情况下训练，老师说等一下会讲。

---

## 7. Conditional GAN 的结构与 Discriminator 的关键设计（13:31–17:47）

### 7.1 Generator 有两个输入

- Generator 输入**文字**，输出**对应的影像**。
- Generator **不看 ground truth，它看的是 Discriminator**，是**跟着 Discriminator 学的**。
- PPT（引自 Scott Reed et al., ICML 2016）：Generator 的输入是条件 **c: train** 和 **Normal distribution z**，输出 **Image**，记作

$$
x = G(c, z)
$$

  其中 $z$ 是随机噪声，让同一个条件也能产生不同的合理图片。

![Conditional GAN：条件 c 与正态分布 z 一起输入 G，输出 x = G(c, z)](slides/13_conditional_gan_generator.webp)

### 7.2 如果 Discriminator 只看图片：Generator 会无视条件

在 Conditional 的情况下，和一般 GAN 不一样：

- 一般 GAN 的 Discriminator **只吃一张图片**，判断它是好还是不好。
- 在 conditional 的情况下，如果 Discriminator 只吃一张图片，会遇到问题：**对 Generator 来说，骗过 Discriminator 太容易了**。
  - 它只要**永远产生好的图片**，比如永远产生某一只很可爱的猫，就能骗过 Discriminator。
  - Generator 就会学到：**不管输入什么文字，一律无视它，都产生好的图片就好了**。
- 如果 Discriminator **只看产生出来的 image 的 quality**，Generator 是很懒惰的：“你只看 quality，那我就产生好的 image 骗过你，输入的文字一律无视。”这显然不是我们要的。

PPT 上：原始的 D (original) 只输入 $x$，判断 “x is real image or not”，真实图片标 1、生成图片标 0；旁边写着 **“Generator will learn to generate realistic images .... But completely ignore the input conditions.”**，并打了一个大红叉。

![只看图片的原始 Discriminator：Generator 会生成逼真图片，但完全无视输入条件](slides/14_original_discriminator_problem.webp)

### 7.3 正确做法：Discriminator 同时看条件与输出

老师特别强调：**做 Conditional GAN 时，这一点非常重要**。如果不熟，第一次自己做 Conditional GAN 时**往往会忘记这件事**。

- **Discriminator 应该有两个输入**：同时看 **Generator 的 input（条件）** 和 **output**，也就是**同时看文字与影像**，然后输出一个分数。
- 这个分数**同时代表两个含义**：
  1. 输入的这一对（文字与影像）**有多 match（匹配）**；
  2. 输入的这张图片**有多好（quality 多高）**。
- PPT 写的是：**x is realistic or not + c and x are matched or not**。

![更好的 Discriminator 同时输入 c 与 x，判断图片是否真实，以及 c 与 x 是否匹配](slides/15_better_discriminator.webp)

### 7.4 训练 Discriminator：好样本与两种负样本

**好的输入（给高分）**：因为有 label data，有文字与影像之间的对应关系，可以从资料库里 sample 出**文字与影像的配对**，告诉 Discriminator：看到这些配对，应该给高分。PPT：**True text-image pairs: (train, 火车图) → 1**。

**坏的输入（给低分）**：

- 按照一般 GAN 的想法，把一段文字输入 Generator，让它产生图片，**这段文字与 Generator 产生的图片**应该给低分。PPT：**(train, image) → 0**。
- **但光是这么做是不够的**：这样 Discriminator 只会学到“判断图片好不好，不用管文字部分，只管影像部分就好”，这不是我们要的。

**所以在 Conditional GAN 中，要给低分的 negative example 有两种：**

1. **和一般 GAN 一样**：文字 + **Generator 生成的图片**；
2. **额外一种**：从资料库里 sample 出**好的图片**，但给这些好图片配上**错误的、无关的文字**。PPT：**(cat, 火车图) → 0**。

这样 Discriminator 就会学到：**并不是所有好的图片都是对的；如果好的图片对应到错的文字，它也是不好的**。于是 Discriminator 学会**影像与文字之间应该有什么样的关系**。

老师提醒：**很多第一次做 Conditional GAN 的人，也会忽略这一种 negative example。**

![Conditional GAN 的训练样本：真实配对给 1，错误文字配对的真实图片给 0，文字与生成图片给 0](slides/16_negative_pairs.webp)

---

## 8. 应用一：Sound-to-Image（听声音画图）（17:47–20:41）

### 8.1 只要有 paired data，都可以试试 Conditional GAN

- 除了看文字生成影像（这类例子现在已经很多），**只要有 paired data，都可以拿 Conditional GAN 试试看**。
- 这里训练一个 Generator，**输入声音，输出对应的画面**。

### 8.2 配对资料怎么收集

- 训练 Conditional GAN 必须要有 paired data，这里是**影像与声音的对应关系**。
- 这并不难收集：找很多 **video**，把 video 里的**声音**拿出来，再把影像中的**一帧一帧**拿出来作为 image，就知道**这一小段声音讯号对应这张图片**，于是有了 paired data。
- 目标：让机器**听到一段声音，比如狗叫声，就画出一只狗**。训练方法与刚才讲的 Conditional GAN 一样。

![Sound-to-Image：声音 c 输入 G 输出 image；从 video 中切出声音片段与对应的画面帧作为训练资料](slides/17_sound_to_image_data.webp)

### 8.3 实验结果

以下是真正的实验结果（图片由 Chia-Hung Wan 与 Shun-Po Chuang 生成，来源 https://wjohsj1483.github.io/audio_to_scene/index.html）：

- 第一段声音**有点像电视机坏掉的声音**，机器觉得它“看到”了**一条小溪**。
- 另一段声音**听起来像直升机**，机器觉得它听到了**在海上奔驰的快艇**。

![Sound-to-Image 结果：不同声音生成小溪、快艇等画面](slides/18_sound_to_image_results.webp)

**老师担心的问题**：机器会不会**只是背了资料库里的图片**，根本没有学会声音与画面的关系？

- 于是**把声音调大**：结果产生了**一条瀑布**。
- 把**快艇的声音调大**：快艇在海上高速奔驰，**旁边溅出的水花越来越多**。
- PPT 上用箭头 **Louder** 表示从左到右声音越来越大，生成的画面也随之变化。

**但老师也坦白**：这其实是**稍微 cherry pick（挑选过）的结果**。很多时候机器产生的结果**整个都烂掉了**：

- 让它听**狗叫声**，其实**没有产生一只狗**；
- 让它听**钢琴的声音**，它想画一台钢琴，但**并没有特别成功**；
- 有些结果“真的是不知道在画些什么”。

![声音调大后画面变化：小溪变成瀑布、快艇水花增多；下方是失败的生成结果](slides/19_sound_louder_and_failures.webp)

---

## 9. 应用二：Multi-label Image Classification（图像到标签）（20:41–23:27）

### 9.1 反过来：用影像产生文字

刚才是产生影像，这里反过来，**用影像来产生文字**：把 GAN 用在 **multi-label image classification（多标签图像分类）** 上。

- 给机器一张图片，它要告诉我们图片里**有哪些物件**，比如有 **person, sports ball, baseball bat, baseball glove**（PPT 示例）。

![Multi-label Image Classifier：一张图片对应多个标签 person、sports ball、baseball bat、baseball glove](slides/20_multilabel_image_to_label.webp)

### 9.2 多标签分类是一种“生成问题”

- 之前课堂上讲的分类问题，**每一个输入都只属于一个类别**，每张图片只属于一个类别。
- 在 **multi-label classification** 中，**同一张图片可以同时属于多个不同的类别**。
- 老师把“一张图片同时属于多个类别”这件事**想成一个生成的问题**（转写为“深层的问题”，按上下文应为“生成的问题”）。
- 于是把 multi-label image classifier 看成一个 **conditional generator**：
  - **输入是一张图片**，图片是 **condition（input condition）**；
  - **label 是 Generator 的输出（generated output）**。
- 接下来就**直接当作 Conditional GAN 来做**：一般的 Conditional GAN 怎么做，就怎么做。

![Multi-label Image Classifier = Conditional Generator：图片作为 input condition，标签作为 generated output](slides/21_classifier_as_conditional_generator.webp)

### 9.3 实验结果：加上 GAN 在各种架构下都更好

- 评价指标用 **F1 score**，**分数越高代表分类越正确**。
- 测试了不同的 network architecture，**从 VGG 一直到 ResNet-152**，并在 **MS-COCO** 与 **NUS-WIDE** 两个数据集上比较。
- **一般的训练方法**：希望 network 的输出与 ground truth 越接近越好。
- **Conditional GAN 的方法**：再加一个 Discriminator 去训练 Generator。

结果：**在各种不同的 network 架构下，加上 GAN 的结果都比较好。**

| 分类器 | MS-COCO（F1） | NUS-WIDE（F1） |
|---|---|---|
| VGG-16 | 56.0 | 33.9 |
| **+ GAN** | **60.4** | **41.2** |
| Inception | 62.4 | 53.5 |
| **+ GAN** | **63.8** | **55.8** |
| Resnet-101 | 62.8 | 53.1 |
| **+ GAN** | **64.0** | **55.4** |
| Resnet-152 | 63.3 | 52.1 |
| **+ GAN** | **63.9** | **54.1** |
| Att-RNN | 62.1 | 54.7 |
| RLSD | 62.0 | 46.9 |

（来源：Tsai, et al., submitted to ICASSP 2019。PPT 右侧文字：The classifiers can have different architectures. / The classifiers are trained as conditional GAN.）

![多标签分类 F1 表格：VGG-16、Inception、Resnet-101、Resnet-152 加上 GAN 后在 MS-COCO 与 NUS-WIDE 上均提升](slides/22_multilabel_f1_table.webp)

### 9.4 为什么加 GAN 会比较好

- 因为加上 GAN 后，可以**考虑 label 与 label 之间的 dependency（依赖关系）**。
- 一般训练时，希望 network 输出与 ground truth 越接近越好，**每一个 label 都是分开考虑的**，不太容易考虑 label 之间的依赖。
- 加上 GAN 时，Discriminator 看到的是**整组标签**，**比较容易考虑 label 之间的 dependency**。

---

## 10. 应用三：Talking Head（让画中人开口说话）（23:27–24:20）

- Conditional GAN 还有很多不同的应用。老师说前几天看到一个“特别厉害”的：根据**一张图片**和**人脸 landmark**，去**产生另外一张人脸**。
- 可以做到：给它一张**蒙娜丽莎**的脸，再画一些人脸 landmark，就能**让蒙娜丽莎开始讲话**，让她的头摆出你要的样子，**就像《哈利·波特》里会讲话的画像一样**。
- 这是学生做的结果，PPT 右下角附有论文链接（https://arxiv.org/abs/1905.08233）。老师播放了 demo，觉得结果“还蛮惊人的”，这也是一个 GAN 的应用。

架构图（Talking Head）要点：

- **Landmarks** 输入 **Generator**，Generator 输出 **Synthesized** 图像；
- **RGB & landmarks** 输入 **Embedder**，Embedder 输出图像特征；
- **Discriminator** 同时接收合成结果与 landmark（用于判断 content 是否一致），并与 **Ground truth** 比较（match loss），输出 realism score；
- Embedder 的特征还通过 **AdaIN** 注入 Generator，并通过 **MLP** 产生 **AdaIN parameters**。

![Talking Head 架构：Landmarks 输入 Generator，RGB 与 landmarks 输入 Embedder，Discriminator 判断合成结果](slides/23_talking_head_architecture.webp)

![Talking Head 演示：同一组 landmark 驱动蒙娜丽莎等画像做出不同表情与姿态](slides/24_talking_head_demo.webp)

---

## 11. 第三种形态：Unsupervised Conditional GAN 与 Cycle GAN（24:20–29:38）

### 11.1 没有配对资料，也能学会转换

- 前面讲 Conditional GAN 时，说需要**输入与输出之间的对应关系**。
- 但事实上，我们有机会在**不知道输入和输出之间对应关系**的情况下，教机器**怎么把输入的东西转成输出的东西**。

![三种形态回顾：第 3 种 Unsupervised Conditional GAN 使用 unpaired data](slides/25_unsupervised_conditional_gan.webp)

### 11.2 最常见的应用：影像风格转换

- 这个技术最常见的应用是 **image style transfer（影像的风格转换）**：
  - 有一堆 **X domain** 的影像，假设都是**真实的照片**；
  - 有一堆 **Y domain** 的影像，假设都是**梵高的画作**；
  - **真实照片与梵高画作之间没有任何对应关系**：比如你有一张日月潭的照片，但梵高没去过日月潭，他的画作里没有日月潭，所以**根本找不出对应关系**。
- 但是我们可以训练一个 Generator，**直接输入真实照片，输出梵高风格的画作**，而且**不需要告诉它真实照片与梵高画作之间有什么对应关系**。

### 11.3 Cycle GAN 的基本思路

这里介绍的技术是 **Cycle GAN**（PPT 引用 Jun-Yan Zhu, et al., ICCV 2017）。

- 训练一个 Generator $G_{X \to Y}$：**输入 X domain 的图**（真实照片），输出 Y domain 的图。
- 还需要训练一个 Discriminator $D_Y$：**给它看很多梵高的画作**，让它学会**看到梵高画作给高分，看到不是梵高的画作给低分**（PPT：Input image belongs to domain Y or not）。

![Cycle GAN：Domain X 的照片输入 G_X→Y，输出交给 D_Y 判断是否属于 Domain Y](slides/26_cycle_gan_setup.webp)

### 11.4 只靠 Discriminator 不够：Generator 会无视输入

- Generator 为了骗过 Discriminator，会产生**看起来像梵高画作**的图片。
- **但光是这么做是不够的**：Generator 可能很快发现，Discriminator 看的只是它的输出，而 Discriminator 看到**梵高的自画像**会觉得很像梵高的画作。
- 于是 Generator 就**永远都产生梵高的自画像**，**完全无视输入**（PPT：ignore input），反正这样可以骗过 Discriminator，训练就结束了。**但这显然不是我们要的。**

![Generator 无视输入，永远输出梵高自画像来骗过 D_Y，标注 Not what we want](slides/27_cycle_gan_ignore_input.webp)

### 11.5 加入第二个 Generator：还原输入

为了解决这个问题，**需要再加上一个 Generator** $G_{Y \to X}$：

- 第二个 Generator 的任务是：看这张（转换后的）图片，**试着还原原来的输入**。
- 流程：输入一张 X domain 图片 → 第一个 Generator 把它转成 Y domain → 第二个 Generator 再把它**还原回 X domain** → 希望**输入与还原后的输出越接近越好**（PPT：as close as possible）。
- 加上这个限制后，第一个 Generator **就不能尽情地骗过 Discriminator，必须有所节制**：
  - 它**不可以**产生梵高的自画像，因为如果把这张图片转成梵高的自画像，第二个 Generator **根本无法把自画像还原**；
  - 所以第一个 Generator 会想办法把图片**改成有梵高的画风**，但**原来图片里最重要的资讯仍然要保留下来**，第二个 Generator 才有办法还原。

![加入第二个 Generator G_Y→X 把转换结果还原回原图，要求还原结果与输入越接近越好](slides/28_cycle_reconstruction.webp)

- 如果第一个 Generator 输出的是梵高自画像，就会造成 **Lack of information for reconstruction**（缺少用于还原的资讯），无法还原原图。
- “让还原的输出与输入越接近越好”这件事，叫做 **cycle consistency（循环一致性）**，这个技术因此叫做 **Cycle GAN**。

![Cycle consistency：若中间输出是自画像，就缺少还原所需的资讯](slides/29_cycle_consistency.webp)

### 11.6 Cycle GAN 是双向的

- 刚才讲的是先把 **X 转成 Y**，再把 **Y 转回 X**。
- 反过来也可以：把 **Y 先转成 X**，这时需要一个 Discriminator $D_X$，判断 **Y 转 X 的结果像不像真实的照片**（PPT：scalar: belongs to domain X or not）；再用另一个 Generator $G_{X \to Y}$ 把 **X 转回 Y**，让输入与还原结果越接近越好。
- 两个方向的 cycle consistency 一起训练。

![双向 Cycle GAN：上方 X→Y→X 配合 D_Y，下方 Y→X→Y 配合 D_X，两个方向都要求 as close as possible](slides/30_bidirectional_cycle.webp)

**Cycle GAN 的目标函数（补充，便于复习）**：

$$
\mathcal{L}_{\text{GAN}}(G_{X\to Y}, D_Y) = \mathbb{E}_{y \sim p_Y}\big[\log D_Y(y)\big] + \mathbb{E}_{x \sim p_X}\big[\log\big(1 - D_Y(G_{X\to Y}(x))\big)\big]
$$

$$
\mathcal{L}_{\text{cyc}} = \mathbb{E}_{x \sim p_X}\big[\| G_{Y\to X}(G_{X\to Y}(x)) - x \|_1\big] + \mathbb{E}_{y \sim p_Y}\big[\| G_{X\to Y}(G_{Y\to X}(y)) - y \|_1\big]
$$

总目标是对抗损失加上循环一致性损失（乘以权重 $\lambda$）。循环一致性正是老师说的“还原后的输出与输入越接近越好”。

### 11.7 同期的相似方法

文献上可能看到很多其他技术，比如 **Disco GAN**、**Dual GAN**。老师说它们与 Cycle GAN **没什么不同**，是**不同的人在同一个时间提出了几乎一模一样的做法**。

### 11.8 不只用于影像

同样的技术不只用在影像上：

- 如果 **X domain 与 Y domain 是不同人讲的语音**，就可以做**语音的风格转换**，把某个人的声音转成另一个人的声音。
- 如果 X domain 与 Y domain 是**两种不同风格的文字**，就可以做**文字的风格转换**。
- 例如：把 X domain 换成**一堆负面的句子**，把 Y domain 换成**一堆正面的句子**，用**一模一样的技术、一样的训练架构**，只是换了输入输出的资料，就可以训练一个 Generator，**把负面的句子转成正面的句子**。

---

## 12. Cycle GAN 用在文字上：离散输出带来的困难（29:38–31:34）

### 12.1 文字风格转换的架构

![文字风格转换：负面句子 It is bad. 经 G_X→Y 变成正面句子 It is good.，再由 G_Y→X 还原；D_X、D_Y 分别判断负面与正面](slides/31_text_style_transfer_cycle.webp)

- 做文字风格转换时，Generator 的**输入是一个句子，输出也是一个句子**。
- 输入输出分别是句子时，通常会选择 **sequence-to-sequence（Seq2seq）model** 作为 network 架构。

### 12.2 为什么不能直接 backpropagation

- 训练时，仍然希望用 **backpropagation**，把 Seq2seq model 与 Discriminator 串在一起，**固定 Discriminator，训练 Generator**，让输出的分数越高越好。
- **但在文字的情况下，没办法直接跑 backpropagation。** 为什么？
  - Seq2seq model 输出的是 **discrete** 的东西，是**一串 token**。
  - 之前说 Generator 的输出可以看作巨大 network 的 **hidden layer**，是因为在**影像**上，Generator 的输出是**连续的**。
  - 在**文字**上，Generator 的输出是文字、是 token，是 **discrete（离散）** 的。
  - 如果一个 network 中间有离散的东西（而不是连续的 representation），就会发现**不能微分**：中间 hidden layer 的输出是离散的文字，**整个 network 没有办法微分**，根本算不出微分。

![Discrete Issue：Seq2seq model 输出离散 token 作为 hidden layer，与 D_Y 组成 large network，反向传播遇到困难](slides/32_discrete_issue.webp)

### 12.3 三类解决方法

文献上有各式各样的做法。老师说，如果要把 GAN 直接套用到文字上，**没有那么容易**，不能直接套用影像的训练方式，必须有其他方法来训练 Generator。细节请参考上课录影。

PPT 列出 **Three Categories of Solutions**：

| 类别 | 文献 |
|---|---|
| **Gumbel-softmax** | Matt J. Kusner, et al., arXiv, 2016 |
| **Continuous Input for Discriminator** | Sai Rajeswar, et al., arXiv, 2017；Ofir Press, et al., ICML workshop, 2017；Zhen Xu, et al., EMNLP, 2017；Alex Lamb, et al., NIPS, 2016；Yizhe Zhang, et al., ICML, 2017 |
| **“Reinforcement Learning”** | Yu, et al., AAAI, 2017；Li, et al., EMNLP, 2017；Tong Che, et al., arXiv, 2017；Jiaxian Guo, et al., AAAI, 2018；Kevin Lin, et al., NIPS, 2017；William Fedus, et al., ICLR, 2018 |

![三类解决离散输出问题的方法：Gumbel-softmax、Continuous Input for Discriminator、Reinforcement Learning](slides/33_three_categories_of_solutions.webp)

---

## 13. 文字风格转换（文句改写）的实验结果（31:34–32:59）

这里做的是**文句改写**：把**负面的句子转成正面的句子**，用的就是刚才讲的 Cycle GAN 技术。（实验结果由王耀贤同学提供。）

### 13.1 英文例子

| 输入（负面） | 输出（正面） |
|---|---|
| it's a crappy day | it's a great day |
| i wish you could be here | you could be here |
| it's not a good idea | it's good idea |
| i miss you | i love you |
| i don't love you | i love you |
| i can't do that | i can do that |
| i feel so sad | i happy |
| it's a bad day | it's a good day |
| it's a dummy day | it's a great day |
| sorry for doing such a horrible thing | thanks for doing a great thing |
| my doggy is sick | my doggy is my doggy |
| my little doggy is sick | my little doggy is my little doggy |

![英文文句改写：Negative sentence to positive sentence 的多组输入输出](slides/34_sentence_rewrite_english.webp)

老师口述的例子包括：I miss you → I love you；I don't love you → I love you；I can't do that → I can do that；sorry for doing such a horrible thing → thanks for doing a great thing。

### 13.2 也会产生荒谬的结果

因为是**自己学的**，有时也会产生荒谬的结果：

- my doggy is sick → my doggy is my doggy，老师说“不知道在做些什么”。

### 13.3 中文例子

| 输入 | 输出 |
|---|---|
| 胃疼，没睡醒，各种不舒服 | 生日快乐，睡醒，超级舒服 |
| 我都想去上班了，真够贱的！ | 我都想去睡了，真帅的！ |
| 晕死了，吃烧烤、竟然遇到个变态狂 | 哈哈哈~，吃烧烤~ 竟然遇到帅狂 |
| 我肚子痛的厉害 | 我生日快乐厉害 |
| 感冒了，难受的说不出话来了！ | 感冒了，开心的说不出话来！ |

![中文文句改写：负面句子转成正面句子的例子](slides/35_sentence_rewrite_chinese.webp)

- 老师观察到：**机器显然觉得“胃部有毛病”的相反就是“生日快乐”**。它就是这样学到的，老师说“我也不知道为什么”，给它一些正面句子、一些负面句子，它就学成这样。
- 有人会问这个系统有什么用？老师开玩笑说**基本上没有什么用处**；“但是如果你的老板说话特别负面，你就可以把这个东西装在耳机里，这样你的人生就会过得特别开心。”

---

## 14. 无监督语音辨识（32:59–37:47）

### 14.1 除了风格转换，还能做什么

前面讲的都是风格转换这类 **unsupervised conditional GAN**。除了风格转换，它还可以做其他事情。例如，实验室试着用它做 **unsupervised speech recognition（无监督语音辨识）**。

### 14.2 什么是无监督语音辨识

- 一般做语音辨识通常是 **supervised** 的：给机器一大堆句子，还要告诉它**每个句子对应的文字是什么**，这样的资料要收集**上万个小时**，每个句子都有对应文字，期待机器学会语音辨识。
- 但**世界上有 7000 多种语言**，不太可能为每一种语言都收集这样的训练资料。
- 所以问题是：**语音辨识能不能是 unsupervised 的？**
  - 收集**一大堆语音**，收集**一大堆文字**；
  - 但**没有语音与文字之间的对应关系**；
  - 就像机器在路边听一大堆人讲话，然后上网自己读一些文章，期待它自己学会语音辨识。

PPT 对比：

- **Supervised Learning**：Human Teacher 告诉机器 “This utterance is good morning.”，机器学会后说 “I can do speech recognition after teaching”。
- **Unsupervised Learning**：机器 **Listening to human talking**，同时 **Reading text on the Internet**，然后 “I can automatically learn speech recognition”。

![语音辨识：监督学习由人类老师提供文字标注；无监督学习只听人说话并阅读网络文字](slides/36_speech_recognition_supervised_unsupervised.webp)

### 14.3 怎么做：把两个领域换成语音与文字

- 技术细节今天略过，其实还蛮复杂的。
- 大概念上，**其实就是 conditional GAN / conditional generator**：
  - 之前一个 domain 是风景照，另一个 domain 是梵高的画作；
  - 现在**一个 domain 是语音，另一个 domain 是文字**；
  - 看机器能不能**自动学会把语音转成文字**。如果可以，它就学会了无监督语音辨识。

PPT “Unsupervised Speech Recognition” 展示：

- 多段语音波形分别被转成音素序列，如 $p_1\ p_2\ p_3\ p_4$、$p_1\ p_3\ p_2$ 等；
- 通过 **Cycle GAN** 与另一侧的 **Phoneme sequences from Text**（如 AY L AH V Y UW、G UH D B AY、HH AW AA R Y UW 等）对应；
- 下方是 **Phone-level Acoustic Pattern Discovery**，例如发现 $p_1 = \text{“AY”}$；
- 引用：Liu, et al., INTERSPEECH, 2018；Chen, et al.

![无监督语音辨识：语音转成音素序列，通过 Cycle GAN 与文字得到的音素序列对应，并进行音素级声学模式发现](slides/37_unsupervised_speech_pipeline.webp)

### 14.4 实验结果

老师强调这是 **non-matched case**：这些语音与文字**并没有对应关系**，这些文字**不是**这些语音的人工转写（manual transcription），两边的内容是不一样的。

- **Error** 指的是**音素辨识错误率**。音素（phoneme）是什么？如果不知道，可以想成 **KK 音标**。
- 在一个基准语料库上，已经可以做到 **33% 左右的错误率**，也就是说**对的比错的还要多**。

![实验结果表：Matched 与 Nonmatched 两种设定下各方法的 FER 与 PER](slides/38_experimental_results_table.webp)

表格整理（FER / PER，单位 %；“-”表示未报告）：

| 类别 | 方法 | Matched (all 4000) FER | Matched (all 4000) PER | Nonmatched (3000/1000) FER | Nonmatched (3000/1000) PER |
|---|---|---|---|---|---|
| (I) Supervised (labeled) | (a) RNN Transducer | - | 17.7 | - | - |
| | (b) standard HMMs | - | 21.5 | - | - |
| | (c) Phoneme classifier | 27.0 | 28.9 | - | - |
| (II) Unsupervised (with oracle boundaries) | (d) Relationship mapping GAN | 40.5 | 40.2 | 43.6 | 43.4 |
| | (e) Segmental Empirical-ODM | 33.3 | 32.5 | 40.0 | 40.1 |
| | (f) Proposed: GAN | 27.6 | 28.5 | 32.7 | 34.3 |
| (III) Completely unsupervised (no label at all) | (g) Segmental Empirical-ODM | - | 36.5 | - | 41.6 |
| | Proposed iteration 1：(h) GAN | 48.3 | 48.6 | 50.3 | 50.0 |
| | Proposed iteration 1：(i) GAN/HMM | - | 30.7 | - | 39.5 |
| | Proposed iteration 2：(j) GAN | 41.0 | 41.0 | 44.3 | 44.3 |
| | Proposed iteration 2：(k) GAN/HMM | - | 27.0 | - | 35.5 |
| | Proposed iteration 3：(l) GAN | 39.7 | 38.4 | 45.0 | 44.2 |
| | Proposed iteration 3：(m) GAN/HMM | - | 26.1 | - | **33.1** |

- 表格分成三大类：**(I) Supervised (labeled)**、**(II) Unsupervised (with oracle boundaries)**、**(III) Completely unsupervised (no label at all)**。
- 老师说的“33% 左右”对应表格中 **Nonmatched、完全无监督**设定下，第 3 轮迭代 **GAN/HMM** 的 **PER 33.1**。

### 14.5 33% 算好还是不好？

- 很多人喜欢笼统地问：“语音辨识现在可以做到什么样的错误率或正确率？”老师说这个问题他**没有办法回答**。
- 这就好像问“你数学都会考几分”：要问是**哪一种数学**，是微积分还是小学数学？
- 所以问语音辨识系统的正确率，**要问拿什么样的资料去测试它**。
- 这里用的是 **benchmark corpus（基准语料库）**，世界上很多人都会拿这个资料库来评比自己的语音辨识系统，所以可以和过去的方法比较。

### 14.6 与过去监督式方法的比较

PPT 是老师在文献上找到的一张图（修改自 Lopes, C. and Perdigão, F., 2011, *Phone recognition on the TIMIT database*, Speech Technologies, Vol 1, pp. 285–302）：

- 纵轴是 **Accuracy（正确率）**，横轴是时间（1990–2012）；
- 从 1990 年代的 **HMM**、**RNN/HMM** 开始（学过数字语音处理的话一定听过 **Hidden Markov Model**），后来有了 **deep learning**，做得越来越好；
- 图中标注了 HMM、RNN/HMM、SUMMIT、MLP、TRAPs、MLP/HMM、MLP/CRF、Deep Belief Networks、Human 等里程碑；
- **但这些都是 supervised**。

**Unsupervised learning 今天可以做到哪里？** 图上用红线标出：**Unsupervised learning today (2019) is as good as supervised learning 30 years ago.**

也就是说：**在没有提供给机器任何 label、没有提供文字与语音对应关系的情况下，它已经可以和 30 年前的 supervised learning 做得一样好。**

![语音辨识正确率随时间的进展：无监督学习在 2019 年已达到 30 年前监督学习的水平](slides/39_progress_curve.webp)

### 14.7 星际大战的故事

老师由此想到一个故事：

- 《星际大战》里有一个机器人 **C-3PO**，会讲 **600 万种**银河系不同民族的语言。
- 但就算会讲 600 万种语言，银河系中还有更多种族，很多语言它不会讲。
- 有一次它碰到 **伊沃克人（Ewok）**，听不懂伊沃克语，伊沃克人要把它杀了。
- 但它听了伊沃克人的对话以后，**突然间就会说伊沃克语了**。
- 老师开玩笑说：这就是因为它用了**这种技术**。

---

## 15. 本讲小结（37:47–38:05）

- 老师说今天讲的大概就是这样，**更多相关的 GAN 资讯请见上课录影**，PPT 上放出了 QR code（To Learn More ... You can learn more from the YouTube Channel）。
- 然后**休息 10 分钟**，回来讲 **Transformer**。

![三种形态回顾：Typical GAN、Conditional GAN、Unsupervised Conditional GAN](slides/40_three_categories_recap.webp)

![结尾页：QR code 与 To Learn More，引导到 YouTube 频道看更多 GAN 内容](slides/41_learn_more_qrcode.webp)

**三种形态回顾：**

| 形态 | 条件 | 资料 | 核心难点与解法 |
|---|---|---|---|
| Typical GAN | 随机向量 | 目标领域图片 | G 与 D 交替训练；GAN 难训练，有 WGAN 等改进 |
| Conditional GAN | 文字、声音、图片等 | **paired data** | D 必须同时看条件与输出，并加入“真实输出配错误条件”的负样本 |
| Unsupervised Conditional GAN | 另一个领域的样本 | **unpaired data** | 只靠 D 会无视输入，用 **cycle consistency** 保留输入资讯 |

---

## 16. 核心直觉与工程经验

- **Generator 的 loss 是学出来的**：一般模型 minimize 人定的 loss，而 Generator 的学习对象是 Discriminator。**Discriminator 等于一个机器自己学出来的 loss function**，这是 GAN 与普通监督学习最根本的区别。
- **把 G 和 D 串成一个大网络来理解训练**：Generator 的输出是大网络中间 hidden layer 的输出；训练 G 时**固定 D 的参数**，用 backpropagation 让最终分数变大。实现时记得**冻结 D 的参数，但保留梯度通路**。
- **交替训练，而不是一次训到底**：每个 iteration 先固定 G 更新 D，再固定 D 更新 G。D 的“假样本”类别由当前 G 生成，**会随 G 一起变化**。
- **GAN 难训练是常态**：“No pain, no GAN”。遇到不稳定时，可以考虑 **WGAN、improved WGAN（WGAN-GP）** 等改进。
- **监督学习做生成会得到“平均”**：一个输入对应多个合理输出时，MSE 类目标会输出条件平均，结果模糊。**生成任务不要只看逐像素误差。**
- **Conditional GAN 的 Discriminator 必须同时看条件和输出**。只看输出质量时，Generator 会学会无视条件、永远输出好看的图片。**第一次做 Conditional GAN 最容易漏掉这一点。**
- **Conditional GAN 需要两种负样本**：① 条件 + 生成输出；② **真实输出 + 错误条件**。第二种负样本迫使 D 学会条件与输出之间的匹配关系，**也经常被忽略**。
- **结构化输出可以当成生成问题**：多标签分类中标签之间有依赖，逐标签独立训练难以建模；把分类器当作 conditional generator 并加 Discriminator，可以考虑 **label 之间的 dependency**，在 VGG-16、Inception、Resnet-101、Resnet-152 上都有提升。
- **展示生成结果时要警惕 cherry pick**：声音变大画面随之变化，说明模型可能学到了关系；但老师也承认很多样本是失败的。**评估生成模型要看随机样本，而不只是最好的样本。**
- **没有配对资料时，防止 Generator 无视输入**：Cycle GAN 用第二个 Generator 把输出还原回输入，要求还原结果接近原输入（cycle consistency），迫使转换**只改风格、保留内容**。
- **同一套领域转换框架可以换资料复用**：照片 ↔ 画作、不同人的声音、负面 ↔ 正面句子，都可以用相同的 Cycle GAN 思路。
- **离散输出会切断梯度**：文字生成的输出是离散 token，中间层不可微，不能直接 backpropagation。可选方向有 **Gumbel-softmax、让 Discriminator 接收连续输入、Reinforcement Learning**。
- **无监督文字改写可能学到荒谬的对应**：例如把“sick”改成重复原词、把“胃疼”对应到“生日快乐”。**没有配对监督时，模型学到的“相反”不一定符合语义。**
- **评价语音辨识必须说明测试资料**：错误率高低取决于 benchmark；比较无监督方法时，还要区分 **matched / nonmatched** 以及是否使用 oracle boundaries。

---

## 17. 公式与数字核对 / 口播勘误

| 项目 | PPT / 正确写法 | 转写或口播情况 | 说明 |
|---|---|---|---|
| 课程名称 | Generative Adversarial Network (GAN) | 转写常把 GAN 识别成“ge”“G”“can”“店” | 术语以 PPT 为准 |
| GAN 相关录影长度 | — | “大概长达 10 小时” | 老师口播 |
| 三种形态 | Typical GAN / Conditional GAN / Unsupervised Conditional GAN | — | PPT 标题 Three Categories of GAN |
| 随机向量示例 | $[-0.3, 0.1, 0.9]$ | — | PPT 印刷 |
| 输入维度 | — | “比如说十维，比如说 100 维” | 低维随机向量举例 |
| 图片大小 | — | “96 乘 96”，RGB 三通道 | 一张图可视为 $96 \times 96 \times 3$ 的向量 |
| 反卷积层 | deconvolution layer | 转写为 “decomvolution” | Generator 生成图片时常用 |
| Discriminator 分数含义 | Larger score means real, smaller score means fake. | — | PPT 印刷 |
| 真实 / 生成标签 | 1 / 0 | “输出一”“输出零” | Step 1 中真实样本为 1，生成样本为 0 |
| 串接网络层数 | — | “Generator 有 5 层，Discriminator 有 5 层，合起来 10 层” | 老师先口误说“5 维”，随即更正为“5 层” |
| 生成结果来源 | https://crypko.ai/ | — | 二次元人物生成示例页脚 |
| GAN 难训练 | NO PAIN NO GAN | “no pen no game” | 化用 No pain, no gain |
| 改进方法 | WGAN / improved WGAN | “W game”“improve w game” | 老师未展开细节 |
| Conditional GAN 公式 | $x = G(c, z)$ | — | PPT 印刷，引用 Scott Reed, et al, ICML, 2016 |
| 监督学习的模糊输出 | A blurry image! | — | 文字 “train” 的例子 |
| Conditional D 的判断 | x is realistic or not + c and x are matched or not | — | PPT 印刷 |
| 错误条件负样本 | (cat, 火车图) → 0 | — | 真实图片配上无关文字 |
| 声音生成图片来源 | https://wjohsj1483.github.io/audio_to_scene/index.html | — | 图片由 Chia-Hung Wan 与 Shun-Po Chuang 生成 |
| 多标签问题 | 生成的问题 | 转写为“深层的问题” | 按上下文理解为把多标签分类看成生成问题 |
| 多标签指标 | F1 | “f one score” | 越高越好 |
| 多标签数据集 | MS-COCO / NUS-WIDE | — | 表格列名 |
| VGG-16 → +GAN | 56.0 → 60.4（MS-COCO）；33.9 → 41.2（NUS-WIDE） | — | PPT 印刷数字 |
| Inception → +GAN | 62.4 → 63.8；53.5 → 55.8 | — | PPT 印刷数字 |
| Resnet-101 → +GAN | 62.8 → 64.0；53.1 → 55.4 | — | PPT 印刷数字 |
| Resnet-152 → +GAN | 63.3 → 63.9；52.1 → 54.1 | — | PPT 印刷数字 |
| 多标签结果来源 | Tsai, et al., submitted to ICASSP 2019 | — | PPT 左下角 |
| Talking Head 论文 | https://arxiv.org/abs/1905.08233 | “玄送做的结果” | 老师说是学生做的结果 |
| 风格转换领域 | domain X：照片；domain Y：梵高画作 | 转写把梵高识别为“半谷”“范古”“泛骨”等 | 以 PPT 的 Vincent van 图示为准 |
| Cycle GAN 来源 | Jun-Yan Zhu, et al., ICCV, 2017 | “cyclo game”“so game” | 术语以 PPT 为准 |
| 相似方法 | Disco GAN、Dual GAN | “dico game”“丢 again” | 老师说与 Cycle GAN 几乎一样 |
| 离散输出 | discrete | “disqui” | Seq2seq 输出 token 不可微 |
| 文句改写结果 | 王耀賢 同學提供實驗結果 | — | PPT 右上角 |
| 语言数量 | — | “7000 多种语言” | 老师口播 |
| 无监督语音设定 | Nonmatched | “nmat 的 case” | 语音与文字没有对应关系 |
| 音素 | phoneme | “因素” | 老师说可想成 KK 音标 |
| 错误率 | PER 33.1 | “33 percent 左右” | 对应 Nonmatched、完全无监督、iteration 3 的 GAN/HMM |
| 基准语料库 | benchmark corpus | “fnch mark purpose” | 用于与过去方法比较 |
| 无监督进展 | Unsupervised learning today (2019) is as good as supervised learning 30 years ago. | — | PPT 印刷 |
| 星际大战机器人 | C-3PO | “CGPO” | 会讲 600 万种语言 |
| JS 散度 / minimax 公式 | 本视频未展示 | — | 第 4.4 节与第 5 节的公式为帮助理解的补充，不是课堂板书 |

**说明**：截图保留了完整原始画面。原视频分辨率为 **640×480（4:3）**，因此输出时先用 lanczos 等比放大到 **1440×1080**，再**左右居中补对称黑边**到 **1920×1080**，没有裁切任何画面内容。
