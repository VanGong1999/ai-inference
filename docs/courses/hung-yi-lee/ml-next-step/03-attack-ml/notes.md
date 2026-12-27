# 李宏毅 ML Next Step 专题 03：Attack ML Models（1/8 – 8/8）完整学习笔记

> 课程：李宏毅《机器学习》进阶专题（ML Next Step）专题 03「Attack ML Models」，对应播放列表第 09–16 集，共 8 只视频，总时长约 67 分钟。
> 本笔记按 Part 1/8 到 Part 8/8 逐集整理老师讲的全部内容，包括概念、公式推导、算法步骤、实验数字、图示解读和课堂插话，并在对应讲解下方嵌入课堂 PPT 截图。所有截图都保留原视频的完整 16:9 画面，统一为 1920×1080。原视频是 4:3 画面，所以左右两侧补了对称黑边，没有裁切任何内容。
> 说明：本系列视频在 YouTube 上没有字幕，正文依据本地语音转写，再对照 PPT 画面逐句核对整理而成。

## 视频目录

| Part | 播放列表集数 | 标题 | 时长 | 链接 |
|---|---|---|---|---|
| Part 1/8 | 09 | Attack ML Models (1/8) | 06:05 | https://www.youtube.com/watch?v=NI6yb0WgMBM |
| Part 2/8 | 10 | Attack ML Models (2/8) | 11:42 | https://www.youtube.com/watch?v=zOdg05BwE7I |
| Part 3/8 | 11 | Attack ML Models (3/8) | 07:03 | https://www.youtube.com/watch?v=F9N5zF7N0qY |
| Part 4/8 | 12 | Attack ML Models (4/8) | 08:12 | https://www.youtube.com/watch?v=qjnMoWmn1FQ |
| Part 5/8 | 13 | Attack ML Models (5/8) | 06:38 | https://www.youtube.com/watch?v=2mgLPZJOHNk |
| Part 6/8 | 14 | Attack ML Models (6/8) | 09:27 | https://www.youtube.com/watch?v=z2nmPDLEXI0 |
| Part 7/8 | 15 | Attack ML Models (7/8) | 08:04 | https://www.youtube.com/watch?v=KH48zq2RfBA |
| Part 8/8 | 16 | Attack ML Models (8/8) | 10:11 | https://www.youtube.com/watch?v=ah_Ttx6cIVU |

## 全课主线

这门课分成**攻击（Attack）**和**防御（Defense）**两大部分，其中绝大部分时间讲攻击，因为**攻击比较容易，多数训练好的模型都很容易被各种方法攻破；防御目前仍然比较困难**。

1. **Part 1/8**：为什么要研究攻击与防御；攻击到底想做什么（给图片加一个特别的信号，让识别结果完全改变）。
2. **Part 2/8**：把攻击写成优化问题：攻击用的 Loss Function（非目标攻击 / 目标攻击），以及约束 $d(x^0, x') \le \epsilon$ 和距离的定义（L2、L-infinity）。
3. **Part 3/8**：怎么解这个优化问题：梯度下降，以及带约束的「修正版梯度下降」（投影）。
4. **Part 4/8**：实际攻击 ResNet-50 的例子（猫 → 海星、猫 → 键盘），随机噪声对照实验，以及「为什么攻击这么容易成功」的解释。
5. **Part 5/8**：攻击方法一览与 FGSM（一步攻击），以及 FGSM 为什么可以看作「学习率非常大的一次梯度下降」。
6. **Part 6/8**：白箱攻击与黑箱攻击（代理模型、迁移性）、通用对抗攻击、对抗重编程。
7. **Part 7/8**：真实物理世界中的攻击（打印图片、对抗眼镜、路牌），以及语音和文字上的攻击。
8. **Part 8/8**：防御：被动防御（平滑滤波、Feature Squeezing、推断时随机化）与主动防御（对抗训练：找出漏洞、补起来）。

---

## Part 1/8：Attack ML Models (1/8)——为什么要研究攻击与防御

![Part 1 课程标题页 Attack and Defense](slides/p1_01_title_attack_and_defense.webp)

### 1.1 开场

老师开场先开玩笑解释了一下自己的门牙：门牙裂了，就把裂掉的门牙拔掉，现在正在镶牙，「这件事一点都不重要，只要讲话不要漏风、听得懂就好」。接着进入正题：**今天要讲的是 Attack 跟 Defense**。

### 1.2 Motivation：机器学习要落地，光是「好」不够，还要能对抗恶意攻击

![Motivation 机器学习分类器需要能抵抗来自人类的恶意](slides/p1_02_motivation.webp)

- 机器学习技术今天非常流行。我们当然期待这样的技术**不只是用在写 paper 上、不只是存在实验室中，而是能够在日常生活中真正被使用**。
- 但是，如果要把机器学习技术用在日常生活中，**它光是「好」是不够的，它还要能够对抗带有恶意的攻击**。
- **带有恶意的攻击**是指：有人制造一些**特殊的输入**，制造这些输入的目的就是**为了骗过机器学习模型**。
- 我们希望机器学习模型**不只能够对抗一般的噪声**，还要能够对抗**人类恶意制造出来、要骗过机器的输入**。也就是说，我们希望机器学习模型**不只是要强，还要能够对付人类恶意的攻击**。
- 老师打了一个比方：就像**魔王**（转写里是「魔王」）虽然很强，但他不了解来自人类的恶意，最后还是被人类杀死了。所以我们希望机器不只是强，还要能够对抗来自人类的恶意。

PPT 原文（Motivation）：
- We seek to deploy machine learning classifiers not only in the labs, but also in real world.
- The classifiers that are robust to noises and work "most of the time" is not sufficient.（PPT 上标注：**光是强还不够**）
- We want the classifiers that are robust the inputs that are built to fool the classifier.（PPT 上标注：**应付来自人类的恶意**）Especially useful for spam classification, malware detection, network intrusion detection, etc.

### 1.3 真的会有人恶意攻击机器学习模型吗？

老师提问：你可能会想，真的有人会恶意攻击机器学习学出来的模型吗？**其实有可能**，因为**很多机器学习应用本身就是想要侦测带有恶意的东西**。举例来说：

- **垃圾邮件侦测**（spam classification）
- **恶意软件侦测**（malware detection）
- **网络入侵侦测**（network intrusion detection）

以垃圾邮件为例：如果我们用机器学习技术来侦测垃圾邮件，那么**编写垃圾邮件的人就会想把那些垃圾邮件进行改写，把它伪装成可以骗过机器学习模型的垃圾邮件**。所以，**只要模型存在的目的是侦测带有恶意的东西，就需要应付有人恶意改造输入、试图骗过模型的情况**。这就是为什么我们需要研究**如何攻击一个机器学习模型**，以及**如何防御一个机器学习模型**。

### 1.4 本课结构：攻击容易，防御困难

这门课分成两个部分：**先讲如何攻击一个模型，再讲如何防御一个模型**。接下来的大部分时间都会集中在攻击部分，因为：

- **攻击是比较容易的**：多数我们训练的模型其实都**相当容易被各式各样的方法攻破**；
- **防御目前仍然是比较困难的**。

![Part 1 Attack 章节页](slides/p1_03_section_attack.webp)

### 1.5 我们到底想要做什么样的攻击？

![What do we want to do 原始图片与被攻击图片](slides/p1_04_what_do_we_want_attacked_image.webp)

老师举了一个例子：

- 现在有一个**影像辨识模型**，比如说它是一个很深的网络。它本来可以做影像辨识：你给它一张图片，它就告诉你图片里是什么东西。
- 老师实际上把这张猫的图片丢进 **50 层的 ResNet**，它说这是 **tiger cat**，信心分数是 **0.64（64%）**。
- 老师的插话：他本来觉得 tiger cat 这个答案应该是正确的，后来仔细 Google 了一下，觉得好像又没有那么正确。tiger cat 的中文是「小虎斑猫」，好像是个正确的答案，因为这确实是一只猫，根据它的斑纹也许可以说它是虎斑猫。但再更仔细地查，发现「小虎斑猫」其实也不算是一种猫，比较类似某种生物。所以这个辨识结果好像没有完全正确。不过没关系，我们就当作模型得到了一个**颇为正确**的结果。如果我们看到这张图片，模型说这是 tiger cat，你其实不会觉得它是一个很笨的模型，你会觉得它做得还不错。

**攻击要做的事情：**

- 我们在图片上**加上一些噪声**，但**这些噪声不是随机生成的噪声**。随机生成的噪声并没有办法真的对网络造成太大的伤害（后面 Part 4 会用实验证明）。
- 这些噪声**不是从某个分布里随机生成的噪声，而是一些很特殊的噪声、很特殊的信号**。
- 把这些特殊信号加到一张图片上以后，得到一张**稍微有点不一样**的图片；把这张稍微不一样的图片丢进网络，网络就会得到**非常不一样的结果**。
- 符号：
  - 本来的图片叫做 $x^0$；
  - 把 $x^0$ 加上一个我们人类特别制造出来的噪声 $\Delta x$，得到一张新的图片，写作 $x'$：

$$
x' = x^0 + \Delta x
$$

  - 在 PPT 中，$\Delta x$ 画成一个向量 $[\Delta x_1, \Delta x_2, \Delta x_3, \ldots]^\top$，加到原图的像素向量 $[x_1, x_2, x_3, \ldots]^\top$ 上。
- 网络看到 $x^0$ 时说它是 tiger cat，这算是个正确的答案；但网络看到**被攻击的图片（Attacked Image）** $x'$ 时，会得到一个**截然不同的结果**（PPT 上原来的输出「Tiger Cat 0.64」被划掉，改成 **Something Else**）。PPT 上被攻击的图片看起来布满了彩色噪声。
- **这就是所谓的攻击要做的事情。**

---

## Part 2/8：Attack ML Models (2/8)——攻击的 Loss Function 与约束

接下来的问题是：**怎么找出那个特别的信号（使得 $x'$ 能骗过模型）呢？**

### 2.1 复习：一般神经网络是怎么训练的

![Loss Function for Attack 训练时的 Loss](slides/p2_01_loss_function_training.webp)

- 一个网络，它的参数用 $\theta$ 表示。
- 输入图片 $x^0$ 通过网络 $f_\theta$ 以后，得到输出 $y^0$。$y^0$ 是网络看到 $x^0$ 的输出。
- 我们希望输出 $y$ 跟**正确的答案** $y^{true}$ 越接近越好。之前的课程里多次提到：**要 minimize 输出和正确答案之间的距离**，例如 minimize $y^0$ 和 $y^{true}$ 的 **cross entropy**（假设 $y^0$ 和 $y^{true}$ 都是一个分布）。
- 训练的目标写成：

$$
L_{train}(\theta) = C(y^0, y^{true}) \quad (\text{fixed})
$$

这里 $C$ 代表 cross entropy。在正常的训练里，我们要 **minimize** 这个 loss。

### 2.2 攻击分成两种：非目标攻击与目标攻击

PPT 在「Loss Function for Attack」下列出四项：**Training、Non-targeted Attack、Targeted Attack、Constraint**。

![非目标攻击与目标攻击的 Loss Function](slides/p2_02_non_targeted_and_targeted_attack_loss.webp)

#### 非目标攻击（Non-targeted Attack）

- 非目标攻击的意思是：我们要找**另外一张新的图片**，这张图片就是我们要找的东西，现在还不知道它长什么样子，用 $x'$ 表示。
- 把 $x'$ 丢进网络 $\theta$，得到输出 $y'$。
- 我们希望 **$y'$ 跟 $y^{true}$ 的距离越远越好**，这就是非目标攻击。
- 所以，**一般训练时希望网络的输出跟正确答案越接近越好；攻击时要做的跟一般训练正好相反**，希望找到一个 $x'$，让它产生的输出 $y'$ 跟正确答案距离越远越好。
- 攻击的 loss function 写成：

$$
L(x') = -C(y', y^{true}) \quad (\text{if fixed})
$$

  它其实就是**把原来训练时的 loss function 加上一个负号**。训练时想要让这个 loss 变小；攻击时反过来，希望 $y'$ 和 $y^{true}$ 的 cross entropy **越大越好**。我们对 $L(x')$ 做 minimize，就等价于让 cross entropy 变大。

#### 训练和攻击本质上的不同

- **训练时**：输入图片是**固定的**，我们调整的是网络参数 $\theta$。调整 $\theta$ 时，输入图片不会改，我们调整 $\theta$ 让网络的输出跟正确答案越接近越好。
- **攻击时**：**参数是固定住的**。那个网络已经训练好了，摆在那边，不会去动网络的参数 $\theta$。要做的事情是**找一张输入图片**，让它得到的答案越错越好。
- 总结：**训练时调的是网络参数；攻击时网络参数固定，改的是输入。** PPT 上训练一行标注 **fixed**（输入固定），非目标攻击一行标注 **$\theta$ fixed**。

#### 目标攻击（Targeted Attack）

- 目标攻击是指：我们希望网络的输出 $y'$ **不只是跟正确答案距离越远越好，同时还希望它跟一个错误的答案距离越近越好**。
- 这个错误的答案是**你自己设计的**，看你攻击的目标想让输入图片变成什么东西、希望网络输出什么样的错误答案。例如你希望网络输出的错误答案是「鱼」，那就有一个 $y^{false}$ 代表鱼这个类别。
- 你希望 **$y'$ 跟 $y^{false}$ 越接近越好**。
- $y^{true}$ 和 $y^{false}$ 都是 **one-hot 向量**：其中一维是 1，其他都是 0。
- 所以目标攻击的 loss 是：

$$
L(x') = -C(y', y^{true}) + C(y', y^{false})
$$

  即希望 $y'$ 跟正确答案距离越远越好，同时希望 $y'$ 跟错误答案 $y^{false}$ 距离越近越好。

### 2.3 额外的限制：被攻击的图片要和原图足够接近

![Loss Function for Attack 加上 Constraint](slides/p2_03_constraint_added.webp)

- 但是今天我们会有一个**额外的限制**：找出来的图片 $x'$，**跟 $x^0$ 应该要越接近越好**。
- 为什么？假如你希望输入一张图片，而这张图片不会被辨识成猫、而会被辨识成鱼。**如果这张图片本来就长得很像鱼，那其实根本就不算是攻击**，它本来就应该被辨识成鱼。
- 我们希望达到的效果是：**找出来的图片跟猫很像、非常非常像，但是网络不知道怎么回事，会把它辨识成鱼**，这才是我们要的东西。
- 所以**不能随便找一个 $x'$ 就好**。我们希望 $x'$ 跟 $x^0$ 必须**够靠近，靠近到人类没有办法发现其中的差异**：实际上有一点点不同，但人肉眼一看会觉得「这张图片应该还是猫」，而机器会把它辨识成别的东西。
- 写成式子就是一个限制：希望 $x'$ 跟 $x^0$ 之间的**某种距离**（下一页讲是什么样的距离，这个距离其实是你自己定义的）小于等于某个值 $\epsilon$：

$$
d(x^0, x') \le \epsilon
$$

  PPT 上这一条标注：**不要被发现**。

- **$\epsilon$ 到底应该多大？** 这要问你自己：看你觉得 $\epsilon$ 到多大的时候，人才会发现。你会希望把 $\epsilon$ 设小一点，小到只要 $x^0$ 和 $x'$ 的差距没有超过 $\epsilon$，人就无法发现这两张图片之间的不同。

### 2.4 距离 $d$ 怎么定义：L2-norm 与 L-infinity

![Constraint 距离定义 L2-norm 与 L-infinity](slides/p2_04_constraint_l2_and_linf_definitions.webp)

- $d$ 有很多种不同的定义方式。我们用 $\Delta x$ 表示 $x'$ 和 $x^0$ 之间的差异：

$$
\Delta x = x' - x^0 = \begin{bmatrix} \Delta x_1 \\ \Delta x_2 \\ \Delta x_3 \\ \vdots \end{bmatrix}
$$

- 有不同的方法来算 $x^0$ 和 $x'$ 的距离，这里举两个常见的例子：**L2** 和 **L-infinity**。

**L2-norm：**

$$
d(x^0, x') = \|x^0 - x'\|_2 = \sqrt{(\Delta x_1)^2 + (\Delta x_2)^2 + (\Delta x_3)^2 + \cdots}
$$

也就是把 $\Delta x$ 里面的值**通通取平方，加起来，再开根号**。

**L-infinity：**

$$
d(x^0, x') = \|x^0 - x'\|_\infty = \max\{\Delta x_1, \Delta x_2, \Delta x_3, \cdots\}
$$

也就是把 $\Delta x$ 里面**每一个维度的数值通通拿出来，取其中最大的一个**（严格说是取绝对值最大的一个，见文末核对）。

- 这两种做法其实都可以；如果有别的需求，也可以用别的方法计算距离。
- 老师认为，**如何定义距离甚至取决于不同的任务**：例如要攻击的是文字还是语音，应该有不同的距离设计。因为这个距离牵涉到**对人来说什么叫做两张图片很像、两段声音信号很像或两段文字很像**。所以距离的定义**应该取决于人类的感知，应该根据人类的感知来定义**。
- 接下来的说明里，老师通常都用 **L-infinity**，因为老师觉得 **L-infinity 也许是一个比较适合用在影像攻击上的距离**。

### 2.5 为什么 L-infinity 可能更适合影像攻击

![L2 相同但 L-infinity 不同的四个像素图片例子](slides/p2_05_l2_vs_linf_pixel_example.webp)

- 假设有一张很小的图片，**只有 4 个 pixel**。把它拉平成向量时，它是一个 **12 维的 vector**，因为每个 pixel 用 RGB 三个颜色来表示，所以 4 个 pixel 的图片要用 12 个数值来表示。
- **上面一组**：把这张图片的每一个维度（12 个维度中的每一个）**通通加上一点点**变化，产生一张新的图片。因为变化非常小，所以根本看不出来这两张图片有什么差距。老师说，如果回去把投影片原始档拿来仔细检查，其实是有一些差距的，老师还花了一些时间把它的颜色稍微调了一下，只是现在不可能看出来。PPT 上标注：**Change every pixel a little bit**。
- **下面一组**：只改变**右下角那一个 pixel** 的颜色，但**变得比较多**，所以右下角的绿色变得比较深了。PPT 上标注：**Change one pixel much**。
- **看 L2 distance**：上面两张图片和下面两张图片的 L2 distance **其实算起来是一样的**（老师特别调了一下，让它们算起来一样）。PPT 上两组都标注 **same L2**。
- 但是**就人类的感知而言**，你会觉得上面那两张图片**其实是一样的**，而下面那两张图片**其实是不一样的**。如果是这样，**L2 distance 就没有办法很好地描述人类对两张图片差异的感觉**。
- **看 L-infinity**：L-infinity 看的是两个向量之间**差距最大有多大**。
  - 下面两张图片：虽然另外三个 pixel 的颜色完全一模一样，但右下角那个绿色 pixel 之间有很大的差距，所以算出的 L-infinity **比较大**（PPT：large $L_\infty$）。
  - 上面两张图片：差距在每个 pixel 都很小，所以算出的 L-infinity **很小**（PPT：small $L_\infty$）。
- 所以 **L-infinity 也许稍微比较适合拿来用在影像攻击上**。不过这是**见仁见智**的问题，可以针对不同的任务、不同的攻击任务设计和使用不同的距离。

---

## Part 3/8：Attack ML Models (3/8)——怎么攻击：优化问题与梯度下降

### 3.1 把攻击写成优化问题

![How to Attack 优化问题](slides/p3_01_optimization_problem.webp)

- 前面定义了 loss function $L$，也定义了距离 $d$。现在要做的事情是**解一个优化问题（optimization problem）**。
- 我们要找一个 $x'$，让 $L(x')$ 的值**越小越好**；但同时 $x'$ 要满足一个限制：**它跟 $x^0$ 的差距不可以太大**。
- 这个能让 $L$ 越小越好、同时又满足限制的 $x'$，写作 $x^*$：

$$
x^* = \arg\min_{d(x^0, x') \le \epsilon} L(x')
$$

### 3.2 先拿掉限制：用梯度下降找 $x^*$

![Gradient Descent 从原始图片出发迭代更新](slides/p3_02_gradient_descent.webp)

- 找 $x^*$ 的方法和一般训练神经网络**非常像**。一般训练神经网络时，是要找一组网络参数去 minimize 某个 loss function；现在只是改成要找一张新的图片 $x'$，让它可以 minimize 某个 loss function。
- 你可能会说：不对呀，这边有一个限制，这跟一般的训练过程不太一样。没关系，**先把这个限制拿掉**。
- 如果把限制拿掉，就可以用 **gradient descent** 来解，**只要把现在的 $x'$ 当作网络的参数来看待**。之前训练网络时，是调参数去 minimize loss function；现在把 $x'$ 当作网络的参数，而**网络原来真正的参数是固定的、不动的**。我们只调 $x'$，用 gradient descent 找到一个可以让 loss 最小的 $x^*$。PPT 右上角标注：**Just like training a neural network, but network parameter $\theta$ is replaced with input $x'$**。

**梯度下降算法：**

1. **初始化**：做 gradient descent 要先初始化要找的参数。训练网络时会随机初始化参数；这里**可以把原来的图片 $x^0$ 当作初始化的起点**。
2. **迭代更新**：用 gradient descent 的方法更新 $x$。在每一个 iteration 里，先算出上一个 iteration 得到的 $x^{t-1}$ 对 loss 的 gradient，再乘上 learning rate，然后用 $x^{t-1}$ 减掉它，得到新的 $x^t$：

$$
\text{Start from original image } x^0
$$

$$
\text{For } t = 1 \text{ to } T:
$$

$$
x^t \leftarrow x^{t-1} - \eta\, \nabla L(x^{t-1})
$$

3. 把这个过程反复迭代很多次。

### 3.3 Gradient 是什么

![Gradient 向量的定义](slides/p3_03_gradient_vector.webp)

- 梯度 $\nabla L(x)$ 就是把 loss 对输入的每一个分量求偏导，排成一个向量：

$$
\nabla L(x) = \begin{bmatrix} \partial L(x) / \partial x_1 \\ \partial L(x) / \partial x_2 \\ \partial L(x) / \partial x_3 \\ \vdots \end{bmatrix}
$$

- 老师说，这个三角形符号（$\nabla$）是什么意思就不需要再细讲，在讲 gradient 的课程录像里已经讲得非常清楚了。

### 3.4 把限制加回来：修正版梯度下降

![Gradient Descent Modified Version 修正版梯度下降](slides/p3_04_modified_gradient_descent_fix.webp)

- 接下来把刚才不知道怎么处理的**限制加回去**：我们要找的 $x'$ 不只可以 minimize loss function，$x'$ 和 $x^0$ 的距离还**不可以超过 $\epsilon$**。所以需要一个**改版的 gradient descent**。
- 一般做 gradient descent 时，对 $x$ 没有任何限制，所以跑了 $T$ 个 iteration 以后，$x$ 可能跟 $x^0$ 差很多，不满足限制条件。
- 怎么办？**修改算法：在每一个 iteration 里，都检查 $x^t$ 有没有符合限制。** 如果 $x^t$ 不符合限制，也就是 $x^t$ 跟 $x^0$ 的距离大过 $\epsilon$，就进行一个**修正**，目标是修改 $x^t$，让 $x^t$ 跟 $x^0$ 的距离小于等于 $\epsilon$。

PPT 上的修正版算法：

$$
\text{Start from original image } x^0
$$

$$
\text{For } t = 1 \text{ to } T:
$$

$$
x^t \leftarrow x^{t-1} - \eta\, \nabla L(x^{t-1})
$$

$$
\text{If } d(x^0, x^t) > \epsilon
$$

$$
x^t \leftarrow fix(x^t)
$$

- $fix$ 这个函数旁边的说明（PPT 蓝框）：**def $fix(x^t)$：For all $x$ fulfill $d(x^0, x) \le \epsilon$，Return the one closest to $x^t$**。
- 也就是说，可以想象你写了一个叫 $fix$ 的函数，$fix$ 实际上做的事情是：**穷举所有跟 $x^0$ 距离在 $\epsilon$ 以内的 $x$，再看这些符合限制的 $x$ 中，哪一个跟现在不符合限制的 $x^t$ 最接近，就用这个符合限制的 $x$ 来取代 $x^t$**。这就是把越界的点**投影**回可行区域。

### 3.5 投影（fix）在 L2 和 L-infinity 下怎么做

![L2-norm 与 L-infinity 约束下的投影示意](slides/p3_05_projection_l2_linf.webp)

**如果用 L2-norm：**

- $x^0$ 在中间，找到的 $x$ 跟 $x^0$ 的距离都不可以超过 $\epsilon$，所以找到的 $x$ 一定要落在**以 $x^0$ 为圆心、半径为 $\epsilon$ 的圆**里面。
- 如果做完一次 gradient 更新，发现 $x^t$ 跑到这个圆的外面了，怎么办？把它**抓回来**：看在这个圆的范围内，哪一个点跟 $x^t$ 的距离最近，就用那个点来取代 $x^t$。
- 实际写程序非常容易：**把 $x^0$ 和 $x^t$ 连起来，看这条线穿过圆的哪一个点，那个点就是离 $x^t$ 最近、同时又在圆内的点。** 图中蓝色的 $x^t$ 在圆外，橙色的 $x^*$ 在圆的边界上，位于 $x^0$ 与 $x^t$ 的连线上。

**如果用 L-infinity：**

- 也是一样。$x^0$ 在中间，不管往左、往右、往上、往下走，都**不可以超出 $\epsilon$ 的距离**，所以以 $x^0$ 为中心的**正方形范围**（边长为 $2\epsilon$）就是可以接受的范围。要在这个方形范围内找一个 $x'$ 来 minimize loss function。
- 如果更新以后 $x$ 跳出了方形区域，就把它**拉回来**。拉回来的方法非常简单：如果 $x^t$ 在某个坐标轴方向上超过了 $\epsilon$，就**把它在那个方向上的值设为边界值**（即把超出的分量裁剪到 $\pm\epsilon$ 以内），这样就把它拉进方形范围了。图中蓝色的 $x^t$ 在正方形外，红色的点是拉回到边界后的位置。程序上非常简单。

### 3.6 课堂问答与作业

老师问大家有没有问题要问，现场没有人提问。老师提到，**这学期有 adversarial attack 的作业**，之后大家在做作业的时候，有机会实际动手做一下这些技术。

---

## Part 4/8：Attack ML Models (4/8)——实际攻击的例子与原理解释

### 4.1 实验设置

![Example 攻击实验设置 ResNet-50 原图识别为 Tiger Cat 0.64](slides/p4_01_example_setup_tiger_cat.webp)

- 刚才讲的方法听起来还蛮简单的。这么简单的方法真的可以产生出一些图片来骗过网络吗？所以老师**实际上做了一下**。
- Loss function：

$$
L(x') = -C(y', y^{true}) + C(y', y^{false})
$$

- 设置：**True = Tiger cat，False = Star Fish**，$f$ = **ResNet-50**。也就是说，我们希望把图片丢进网络以后，它**不只不说这张图片是小虎斑猫，而且说这张图片是 starfish（海星）**。这是一个**目标攻击**。
- 用的网络是 50 层的 ResNet。它**并不是一个很弱的、随便乱训练的网络**，而是一个训练好的、现成的、网络上可以下载到的网络。
- 把这张图片丢进去，它说是小虎斑猫（Tiger Cat），信心分数是 **0.64**。

### 4.2 攻击结果：猫变成海星

![攻击后图片被识别为 Star Fish 1.00](slides/p4_02_attacked_as_starfish.webp)

- 经过一轮攻击：把这张图片当作初始化，用前面讲的算法去更新，老师如果没记错的话，更新了大约 **50 次**。
- 最后得到的被攻击图片（Attacked Image）看起来和原图**一模一样**。老师开玩笑说：你会想，左右两张图片看起来应该一模一样，我是不是根本没有做实验，只是把图片复制了一下？
- 但是把这张图片丢进 ResNet，它说这是 **Star Fish**，而且信心分数是 **1.00**。**它非常非常肯定这是一只海星。**

### 4.3 两张图片的差异：放大 50 倍才看得见

![原图与被攻击图片的差异放大 50 倍](slides/p4_03_difference_amplified_50x.webp)

- 有人可能会想，左右两张图片会不会其实是一模一样的？所以把左右两张图片的像素相减，看看它们的差。
- 但如果只是把它们相减，会发现根本看不出差别，因为这两张图片实在太像了。**要在相减以后乘上 50 倍**，才会发现得到的图片是一片彩色噪声。
- 所以这两张图片**确实有一些非常非常微小的差异，而这些微小的差异就足以骗过网络**，让它觉得右边这张图片是一只海星。

### 4.4 另一个目标：猫变成键盘

![目标攻击 把猫识别为 Keyboard 0.98](slides/p4_04_attacked_as_keyboard.webp)

- 有人可能会想，也许猫和海星还是有某些相似之处，它们都是生物。于是老师另外做了一个实验：**把猫变成键盘**。设置改为 **True = Tiger cat，False = Keyboard**，$f$ = ResNet-50。
- 结果也是一样，这只猫**轻易地就变成了键盘**，机器觉得这张图片是键盘的信心分数是 **0.98**。左右两张图片看起来根本就是一模一样的。

### 4.5 对照实验：随机噪声能骗过网络吗？

![加入小幅度随机噪声后仍识别为 Tiger cat，加大后识别为 Tabby cat](slides/p4_05_random_noise_tabby_cat.webp)

- 有人会想，会不会是这个网络很弱？课程开头就强调过：**攻击时加上去的噪声并不是一般的噪声，它是由梯度算出来的一个信号**，这个信号加上去可以让辨识结果坏掉。**如果只是随机加一些噪声，是骗不了今天的网络的。**
- **随机噪声很小**：左边是原图（tiger cat），下面一张是加了一些随机噪声的图片，这些噪声很微小，**跟做 adversarial attack 时加的噪声 scale 差不多大**。对机器来说，这张图片**仍然是一只小虎斑猫（tiger cat）**。
- **随机噪声加大一点**：现在把噪声加大一点，在图片上可以有点看出来好像加了一些噪声，和原图有点不一样。这时机器确实得到了一个不一样的辨识结果，说它是 **tabby cat**。老师解释：tabby cat 应该是虎斑猫，上面那个是小虎斑猫，这个是虎斑猫，你可能会问它们有什么不同，老师说其实也不太确定，总之猫就是有各种不同的品种。这个结果你也不会说它辨识得很差。

![随机噪声继续加大 识别为 Persian cat 直到 Fire screen](slides/p4_06_random_noise_up_to_fire_screen.webp)

- **加更多随机噪声**：加到这个地步，明显加了噪声，图片和原来不同了，看起来有点毛茸茸的。对机器来说这是一只 **Persian cat（波斯猫）**，它还是觉得这是猫，只是因为毛茸茸，所以认为是波斯猫。
- **再加更多随机噪声**：加到这个地步，已经有点看不出这是什么东西，噪声加得很大，机器**终于辨识错误**了，说这是一个 **fire screen**。
- fire screen 是什么？老师本来也不知道，Google 了一下：fire screen 是在火炉前面放的一个屏风，用来不让房间太热，放在火炉和房间中间。对机器来说，它可能觉得这些噪声就是屏风上的网子，后面这只猫就是火焰，所以觉得这是 fire screen，**其实还蛮有道理的**。
- 结论：**网络其实可以轻易地被攻击**；但随机噪声必须大到人眼已经看不清原图，才能让网络出错。

### 4.6 为什么会发生这种事？

![What happened 随机方向与特定方向上各类别分数的变化](slides/p4_07_what_happened_random_vs_specific_direction.webp)

老师这样解释这个现象：

- 想象 $x^0$ 是**高维空间中的一个点**。
- **随机方向（Random）**：如果把这个点**随机地移动**，沿着某一个随机方向移动，多数时候：
  - $y_{\text{tiger cat}}$ 代表 tiger cat 的信心分数，$y_{\text{Persian cat}}$ 是波斯猫的信心分数，$y_{\text{Egyptian cat}}$ 是埃及猫的信心分数。
  - 在 $x^0$ 附近，tiger cat 的信心分数都非常高；
  - 如果把这个点移动得多一点，它可能就会变成波斯猫的信心分数高，或者变成埃及猫的信心分数高，但它们**都仍然是猫**。
  - 图中红色的 $y_{\text{tiger cat}}$ 曲线在 $x^0$ 附近有一个**很宽的平台**。
- **特定方向（Specific Direction）**：但是这只是随机的方向。$x^0$ 是非常非常高维空间中的一个点。老师刚才的例子里，每张图片的解析度是 **225 × 225** 个 pixel，所以每张图片是在**约 4 万维**的空间中的一个点。
- 在这些非常高维的空间中，**有某一些神奇的方向**。在这些神奇的方向上，**小虎斑猫信心分数高的范围非常狭窄**：只要把 $x^0$ 稍微推一点、稍微改变一点，**另外一个完全不相干的东西（例如 keyboard）的信心分数就会突然变得很高**。图中下方红色的 $y_{\text{tiger cat}}$ 曲线在 $x^0$ 处是一个**很窄的尖峰**，蓝色的 $y_{\text{key board}}$ 在 $x^0$ 附近迅速升高。
- 这就是在解释刚才的现象：为什么**加一般的噪声攻击没有什么效果，而加由梯度算出来的噪声，会让小虎斑猫瞬间变成键盘**。
- 老师补充：也可以在文献上找到有人用 **visualize network** 的技术去分析，确实发现**在梯度算出来的那个方向上，所要攻击的那个类别的范围非常小、非常狭窄；而在其他方向上，它的范围就比较宽广**。
- 不过**这只是描述了现象而已**。这个现象究竟是怎么出现的、为什么训练一个网络以后会导致这样的现象，**目前其实还没有非常完整的解释**，所以老师不多做说明，只告诉你是这样的原因造成攻击非常容易成功；而为什么训练网络以后会出现这样的现象，**仍然是一个可以研究的方向**。
- 有人可能会认为，这会不会是因为 deep network 的原因，所以应该用一些传统的方法？其实**传统的方法，像 decision tree 和 SVM，它们也可以被攻击**，也可以和 deep learning 一样被攻击。所以**并不是只有 CNN 或 deep 的模型会被攻击，其他模型也可以做出非常类似的攻击**，因此这不见得是 deep 的原因。

---

## Part 5/8：Attack ML Models (5/8)——攻击方法与 FGSM

### 5.1 攻击方法非常多

![Attack Approaches 各种攻击方法的参考文献](slides/p5_01_attack_methods_references.webp)

- 攻击的方法非常非常多，老师列了一些给大家参考。老师说，这么多方法就算想讲，大家也不想听，所以把 reference 列在这里供参考。
- PPT 列出的方法：
  - **FGSM**（https://arxiv.org/abs/1412.6572）
  - **Basic iterative method**（https://arxiv.org/abs/1607.02533）
  - **L-BFGS**（https://arxiv.org/abs/1312.6199）
  - **DeepFool**（https://arxiv.org/abs/1511.04599）
  - **JSMA**（https://arxiv.org/abs/1511.07528）
  - **C&W**（https://arxiv.org/abs/1608.04644）
  - **Elastic net attack**（https://arxiv.org/abs/1709.04114）
  - **Spatially Transformed**（https://arxiv.org/abs/1801.02612）
  - **One Pixel Attack**（https://arxiv.org/abs/1710.08864）
  - …… only list a few
- 接下来要介绍的是 **FGSM**。我们会把 **FGSM 攻击的结果当作 simple baseline**，可以看看有没有其他方法做出来以后攻击效果更好。
- 这些攻击方法虽然五花八门、眼花缭乱，但**它们的不同之处往往只是在于：用不同的 distance 作为约束，以及用不同的优化算法来 minimize 这个 loss function，同时符合约束**。

### 5.2 FGSM：Fast Gradient Sign Method

![Attack Approaches FGSM 公式](slides/p5_02_fgsm_formula.webp)

- FGSM 可能**不是最强大的攻击方式，但它是一个非常非常简单的方法**。
- 优化问题写作：

$$
x^* = \arg\min_{d(x^0, x') \le \epsilon} L(x')
$$

  PPT 上标注：$\min$ 对应 **Different optimization methods**，约束 $d(x^0, x') \le \epsilon$ 对应 **Different constraints**。

- **FGSM 有多简单？** 找 $x^*$ 只要把 $x^0$ 减掉 $\epsilon$ 乘以 $\Delta x$ 就结束了：

$$
x^* \leftarrow x^0 - \epsilon\, \Delta x
$$

- $\Delta x$ 是什么？先把 loss 对 $x$ 的梯度算出来，然后把梯度向量里的**每一个维度拿出来：如果某一个维度是正的，就给它 $+1$；如果某一个维度是负的，就给它 $-1$**：

$$
\Delta x = \begin{bmatrix} sign(\partial L / \partial x_1) \\ sign(\partial L / \partial x_2) \\ sign(\partial L / \partial x_3) \\ \vdots \end{bmatrix}
$$

  PPT 标注：**only have +1 or -1**。

- 例如：如果 $\partial L / \partial x_1$ 是正的、大于零，那么第一维就是 $+1$；反之如果 $\partial L / \partial x_2$ 是负的，比如 $-3$，那么**不管它负多少**，第二维都放 $-1$。所以 $\Delta x$ 的每一维**要么是 $+1$，要么是 $-1$**。
- 因此，$x^0 - \epsilon \Delta x$ 就是把 $x^0$ 的**每一维要么减掉 $\epsilon$，要么加上 $\epsilon$**。减完、加完，就得到结果 $x^*$。
- FGSM **只需要攻击一次**就可以达成目标。
- 有同学可能会问：只攻击一次的方法真的是最好的吗？多攻击几次会不会结果更好？**从文献上看，多攻击几次确实结果会更好**，所以 FGSM 有一个进阶的方法叫做 **iterative FGSM（迭代式 FGSM）**。不过这个作业的 simple baseline 只要求做 FGSM 就好。

### 5.3 FGSM 的图示

![FGSM 在 L-infinity 约束下的图示](slides/p5_03_fgsm_linf_illustration.webp)

- 如果觉得 FGSM 还有点抽象，可以用图示来说明 FGSM 实际上做的事情。
- FGSM 里假设使用的距离约束是 **L-infinity**。前面讲过，如果用 L-infinity，就是把 $x^0$ 当作中心，有一个**边长是 $2\epsilon$ 的正方形**，新找出来的 $x^*$ 不可以超出这个正方形的范围。
- 先把 gradient 算出来，假设 gradient 算出来是某个方向。
- 如果**不是用 FGSM，而是用一般的 gradient descent**，就会把 gradient 乘上负号、再乘上 learning rate，用来更新 $x^0$，得到 $x'$。
- 而 FGSM 告诉你：**只需要做一次更新**，一次更新就直接把 $x^0$ 挪到 $x^*$，然后结束。
- **FGSM 不在意 gradient 的值，只在意 gradient 的方向（正负号）。**
  - 在这个例子里，假设 gradient 指向**左下角**，不管它具体怎么指（长短不同），更新后大都会跑到**右上角**；
  - 如果 gradient 指向**左上角**，不管具体怎么指，$x^*$ 通通会跑到**右下角**。
- 也就是说，FGSM 里只在意 gradient 的方向，不在意它真正的大小。

### 5.4 FGSM 的原理：非常大的学习率

![FGSM 相当于学习率非常大的一次梯度下降并投影回边界角落](slides/p5_04_fgsm_very_large_learning_rate.webp)

- FGSM 的原理是什么？可以想象，**FGSM 其实是设定了一个非常大的 learning rate**。因为给了一个非常大的 learning rate，所以也许只要一次更新就可以完成攻击。
- 怎么说：假设这是现在 gradient 的方向。如果 learning rate 设得**异常巨大**，就会往 gradient 的反方向更新；但因为 learning rate 异常巨大，**一次更新以后，$x$ 一定会超出方形的范围**：$x^0$ 马上变成方形外的一个点。
- 前面说过，如果更新 $x$ 以后发现它跑出了限制范围，就把它**拉回来**。拉回来会拉到什么地方呢？**拉到这个方形的尖角处。** PPT 上标注 **very large learning rate**，蓝色箭头表示 gradient，更新后的点落在方形外，再被拉回到方形的角上（红色的 $x^*$）。
- 所以可以想象，FGSM 的原理其实就是**设了一个非常大的 learning rate，所以只需要更新一次**。老师比喻：**就跟一拳超人一样，只要一拳就可以达到攻击的目标。**

---

## Part 6/8：Attack ML Models (6/8)——白箱、黑箱、通用攻击与对抗重编程

### 6.1 白箱攻击（White Box Attack）

![White Box v.s. Black Box](slides/p6_01_white_box_vs_black_box.webp)

- 前面讲的其实都是**白箱攻击（White Box Attack）**。在前面的攻击里，我们**需要知道网络的参数**，根据网络的参数才能计算梯度，才能够找出那个最具有攻击力的 $x'$。
- PPT 原文：
  - In the previous attack, we fix network parameters $\theta$ to find optimal $x'$.
  - To attack, we need to know network parameters $\theta$.
    - This is called **White Box Attack**.
  - Are we safe if we do not release model?（后面被激光笔挡住一部分）
    - You cannot obtain model parameters in most on-line API.
- 老师开玩笑说右边那张图「意味不明」，那是一个叫做「白箱」的动画（SHIROBAKO）的图，「不要管我」。

### 6.2 保护好参数就安全了吗？

- 有人会想：既然攻击时一定要知道网络的参数，那**只要保护好网络的参数，我们就是安全的**。
- 尤其是如果要做一个**线上服务**：多数线上服务并不会把网络参数让使用者知道，只会提供一个 **API**，能做语音辨识、影像辨识就好了，不会给你网络和网络参数。所以只要保护好网络参数、不要让它流出去，也许线上系统就是安全的。
- **但事实上并不是这样。我们可以做黑箱攻击**：就算不知道参数，也有办法对一个机器学习模型进行攻击。

### 6.3 黑箱攻击（Black Box Attack）：代理网络

![Black Box Attack 用训练资料训练代理网络](slides/p6_02_black_box_proxy_network.webp)

黑箱攻击的一种方法：

1. 现在有一个网络，它是一个**黑箱**，是网络上的一个**线上 API**。你不知道它背后的参数长什么样，甚至不知道它背后的架构长什么样，对你来说就是一个黑盒。
2. 假设你知道这个网络是用什么样的**训练资料**训练出来的。例如你可能知道这是一个影像辨识模型，是用 **ImageNet** 训练出来的。
3. 如果知道它是用 ImageNet 训练出来的，就可以用同样的训练资料**自己去训练一个网络**，这个自己训练的网络叫做 **proxy network（代理网络）**。
4. 接下来用 proxy network 去找出攻击用的图片：用 proxy network 计算梯度，找出一张可以成功攻击 proxy network 的图片。
5. 然后把这张可以成功攻击 proxy network 的图片拿去攻击那个对你来说是黑箱的网络，**往往能够成功**。

PPT 原文：
- If you have the training data of the target network
  - Train a proxy network yourself
  - Using the proxy network to generate attacked objects
- Otherwise, obtaining input-output pairs from target network

- 这听起来很神奇：要攻击的对象是黑盒网络，你不知道它的架构是什么，甚至不确定它是不是神经网络，它搞不好是 SVM、decision tree 等等。但是**用同样的 training data 训练 proxy，找出可以攻击 proxy 的图片，再去攻击黑盒子，往往是可以成功的**。

**就算保护好训练资料也没用：**

- 有人会说，那我们应该保护好训练资料，不让别人知道模型是用什么样的训练资料训练出来的。
- 但是**就算保护好训练资料，别人仍然有可能进行攻击**。因为如果这是一个线上服务，例如线上的影像辨识系统，别人只要**丢大量的图片进去，从线上系统得到这些图片的辨识结果，把这些东西收集起来，也可以当作训练资料**，同样可以训练 proxy network。
- 所以一样可以采用黑箱攻击的方式来攻击一个机器学习模型。

### 6.4 黑箱攻击的实验数据：迁移性

![Black Box Attack 代理模型与黑箱模型之间的迁移表格](slides/p6_03_black_box_transfer_table.webp)

- 有真实的实验数据佐证**黑箱攻击非常有可能成功**。
- 假设黑箱有 5 种不同的网络：三种 ResNet、VGG，还有 GoogLeNet，它们的架构都不一样。
- 老师补充：其实还可以在文献上找到有人试过，用神经网络找出来的攻击图片去攻击 SVM，**其实也会成功**，非常神奇。这里表格中的都是神经网络。
- 表格的行是 **Proxy**，列是 **Black**，数字是**辨识正确率**。例如用 ResNet-152 当 proxy 找出来、可以攻击 ResNet-152 的图片，去攻击同样的 ResNet-152（黑箱），正确率只剩 **4%**，代表多数时候攻击成功，辨识变得非常弱。用这些图片去攻击 ResNet-101、ResNet-50、VGG-16、GoogLeNet，也会让它们的正确率变得非常低。

| Proxy \ Black | ResNet-152 | ResNet-101 | ResNet-50 | VGG-16 | GoogLeNet |
|---|---|---|---|---|---|
| ResNet-152 | 4% | 13% | 13% | 20% | 12% |
| ResNet-101 | 19% | 4% | 11% | 23% | 13% |
| ResNet-50 | 25% | 19% | 5% | 25% | 14% |
| VGG-16 | 20% | 16% | 15% | 1% | 7% |
| GoogLeNet | 25% | 25% | 17% | 19% | 1% |

- 来源：https://arxiv.org/pdf/1611.02770.pdf
- 结论：**黑箱攻击也是有可能成功的。** 对抗样本具有**跨模型的迁移性**。

### 6.5 通用对抗攻击（Universal Adversarial Attack）

![Universal Adversarial Attack](slides/p6_04_universal_adversarial_attack.webp)

- 这种攻击甚至可以是 **universal（通用的）**。
- 前面讲的攻击，必须**为每一张不同的图片找不同的攻击信号**，因为不同的图片用攻击算法算出来、要加到原图上的信号通常是不一样的。所以每一张不同的图片都需要加上不同的信号来攻击它。
- 但是有人发现 **universal attack 也是有可能成功的**：可以找到一个非常神奇的攻击信号，**把它加到数据集里的所有图片上，多数时候都可以让数据集里的图片辨识错误**。
- 可以想象，如果这种攻击可能成功，有人在**监视摄影机的镜头前面贴一张这样的噪声，就可以让监视摄影机的辨识结果总是错的**。它不需要为每一张不同的影像都找不同的噪声，可以找出一个神奇的噪声，让所有影像的辨识结果几乎都是错的。
- PPT 图示：左边一列是原图的辨识结果（例如 face powder、Joystick、Grille、Thresher、Flagpole、Tibetan mastiff、Lycaenid、Balloon 等），中间是通用的噪声图案，右边是加上噪声后的辨识结果（例如 Chihuahua、Jay、Labrador、Tibetan mastiff、Brabancon griffon 等），多数都错了。
- 文献：https://arxiv.org/abs/1610.08401
- **Universal 攻击甚至也可以做黑箱攻击**：用模型 A 找出来的神奇噪声去攻击模型 B，还是有很高的几率可以成功。PPT 底部写着：**Black Box Attack is also ...**（后面被水印遮住）。

### 6.6 对抗重编程（Adversarial Reprogramming）

![Adversarial Reprogramming 让 ImageNet 分类器数方块](slides/p6_05_adversarial_reprogramming.webp)

- 有人做了 **adversarial reprogramming**。意思是：本来有一个网络，训练时是想要做 **A 任务**，但是我们给它看一些神奇的噪声，网络就「发狂」，它做的事情变成了 **B 任务**。
- 这篇 paper 是 **ICLR 2019** 的 conference paper（老师说当时甚至还没有开）。作者：Gamaleldin F. Elsayed, Ian Goodfellow, Jascha Sohl-Dickstein, "Adversarial Reprogramming of Neural Networks", ICLR 2019。
- 它想做的事情：有一个很强的影像辨识模型，希望让这个影像辨识模型**去数输入图片里有几个方块**。
  - 如果图片里有 **1 个方块**，它就说这是 **tench**（老师说不知道 tench 是什么，Google 了一下发现中文是一种鱼）；
  - **2 个方块** → **goldfish**；
  - **3 个方块** → **white shark**；
  - **4 个方块** → **tiger shark**；
  - 以此类推：5 squares → hammerhead，6 squares → electric ray，7 squares → stingray，8 squares → cock，9 squares → hen，10 squares → ostrich。
- 本来这个网络的工作是辨识各种不同的东西，比如辨识不同的动物；我们把网络「改造」一下，希望它可以辨识方块的数量。
- **改造方法并不是对网络的参数本身做任何改变。** 可以想象那个网络其实是个线上 API，你也不能够动它。
- 只要把要数方块的小图片旁边**加上这些噪声**，把这张小数方块的图片贴在噪声中间，丢进 ImageNet 分类器，它就会帮你做数方块这件事。PPT (c) 中，输出 **tiger shark, ostrich** 对应 **4 squares, 10 squares**。
- 这也非常神奇：可以改变一个网络原来想做的事。它本来是要做影像辨识，但是给它看了一些噪声以后，就改去做别的事情了。

---

## Part 7/8：Attack ML Models (7/8)——真实世界中的攻击

### 7.1 物理世界中的攻击能成功吗？

- 有人会想，这样的攻击在现实生活中、在物理世界中，到底是不是真的可以成功？
- 因为前面加的噪声都非常非常小。在**数位世界**中，那些小小的噪声当然会对影像辨识系统看到的东西造成差异；但是在**真实世界**里，机器是**透过 camera、透过镜头**去看世界的，那些微小的噪声会不会经过镜头以后根本就看不见了？这样的攻击在现实生活中也许根本不足以造成威胁。

### 7.2 打印出来的对抗图片

![Attack in the Real World 打印出来的对抗图片](slides/p7_01_printed_adversarial_images.webp)

- 所以有人真的做了实验：把攻击用的影像**直接打印出来**，然后用 camera、用手机的镜头去看那些图片，看看辨识结果。
- 这个 demo 展示的也是一个**黑箱攻击**：他们攻击的是**手机上现成的影像辨识系统**。
- 打印出来的是图片，其中有洗衣机的图片。几张图片看起来非常像，但其中有些是偷偷加了噪声的。噪声很小，和前面遇到的情况有点像，所以看不太出来；但仔细看，还是可以看出图片上有一些怪怪的花纹。
- 文献：Adversarial Examples In The Physical World, Kurakin A., Goodfellow I., Bengio S., 2016。视频：https://www.youtube.com/watch?v=zQ_uMenoBCk

![手机辨识第一张打印图片为洗衣机](slides/p7_02_phone_demo_washing_machine.webp)

- 用手机来看：**第一张图片，手机说它是洗衣机。**

![手机辨识另一张打印图片为 switch](slides/p7_03_phone_demo_switch.webp)

- **第二张图片**，手机有点不太确定它是什么，说它是一个 **switch**；**第三张图片**，它也说是 switch。
- 所以这样的攻击**确实有可能在现实生活中做到**。

### 7.3 攻击人脸辨识系统：对抗眼镜

![Attack in the Real World 人脸闪避攻击 dodging](slides/p7_04_face_dodging_attack.webp)

- 更多现实生活中攻击的例子。例如有人会想，用这样的技术可以 hack **人脸辨识系统**。人脸辨识在未来有很重要的任务，例如公司门口装了人脸辨识系统，公司员工可以进去，不是公司员工就不能进去。
- 有人会想，这样的攻击用在人脸上好像不太合理：给机器看那些噪声，机器就会辨识错误，但难道要在人脸上贴那些噪声吗？不太合理。
- 所以有人提出，**也许可以把那些噪声变成一副眼镜**，把噪声**通通集中在眼镜的镜框上**。
- PPT 左图（Figure 2）是 **dodging attack（闪避攻击）**：对整张脸加上扰动，扰动放大 20 倍后显示在右边。说明文字：Left: an original image of actress Eva Longoria. Middle: a perturbed image for dodging. Right: The applied perturbation, after multiplying the absolute value of pixels' channels ×20.

![人脸冒充攻击 戴上特制眼镜后被辨识成其他人](slides/p7_05_face_impersonation_glasses.webp)

- PPT 右图（Figure 3）是 **impersonation（冒充攻击）**：Left: Actress Reese Witherspoon. Middle: Perturbing frames to impersonate (actor) Russell Crowe. Right: The target.
- 于是，这位女性只要戴了这副眼镜，就会被辨识错误成那个男性。
- 如果只是在实验室中做，你也许会怀疑这个攻击真的有可能成功吗？因为在实验室做实验时，只是把图片拿出来，在图片上贴一个像眼镜的东西，然后希望辨识出错。
- 所以这一群作者（老师说应该是 **CMU** 的团队，paper 链接放在右上角：https://www.cs.cmu.edu/~sbhagavatula/papers/face-rec-ccs16.pdf）**真的在物理世界中实体做出了那副眼镜**。老师在网络上找到作者的演讲，演讲过程中作者还拿出眼镜说「你看我们真的做了这个眼镜」，然后实际上拿这副眼镜给人脸辨识系统看，看它会不会辨识错误。

![物理世界对抗眼镜的三个约束与成功案例](slides/p7_06_physical_constraints_for_glasses.webp)

- PPT 下方 Figure 4 是 paper 里的结果：上排是戴眼镜的人，下排是被冒充的目标。
  - (a) 是**闪避攻击**（dodging）：戴上眼镜后躲开辨识，上下两张是同一个人。
  - (b)(c)(d) 是**冒充攻击**（impersonation）：上排的人戴上眼镜后被辨识成下排的目标人物。
- 老师说，左边应该是 paper 的两位作者，其中一位作者戴上这副眼镜以后被辨识成下面的女性；其他作者戴上眼镜后被辨识成知名艺人。老师说自己对「三次元世界」不太熟，不知道他们是谁。总之，**戴眼镜的方法在现实的三次元世界中真的有可能成功**。

**从二次元带到三次元的努力：**

为了把二次元（数字图片）的东西带到三次元（物理世界），作者其实做了一些努力，老师列出了三件事：

1. **扰动要能推广到不同的角度**：人脸辨识系统不是只看人的某一个角度，人在人脸辨识系统前可能会左转一下、右转一下，所以系统会看很多个不同的角度。必须确保**所有不同角度的攻击都成功**；如果有某几个角度失败，攻击就不算成功，因为辨识系统会知道到底是谁。所以他们在做攻击时，确保人脸在 **30 到 50 个不同角度**上的攻击都成功。PPT 原文：An attacker would need to find perturbations that generalize beyond a single image.
2. **扰动不能有太剧烈的局部变化**：如果噪声信号非常弱，可能相机镜头的解析度不够高，根本看不到；或者信号非常弱，打印机根本印不出来。所以必须确保噪声**不要有非常大的变化**，例如不要只有一个 pixel 的颜色和周围不一样，这样镜头看不到，印也印不出来。因此要确保眼镜是**以色块的方式呈现**，也就是大片大片一样的颜色。PPT 原文：Extreme differences between adjacent pixels in the perturbation are unlikely to be accurately captured by cameras.
3. **颜色要能被打印机印出来**：还考虑到物理世界中打印机是有极限的，有些颜色不容易被印出来，所以要确保攻击时的噪声不要用打印机印不出来的颜色。PPT 原文：It is desirable to craft perturbations that are comprised mostly of colors reproducible by the printer.

考虑了种种物理世界的限制以后，就可以成功对人脸辨识系统进行攻击。

### 7.4 攻击路牌：Stop Sign

![物理世界中对 Stop Sign 的攻击](slides/p7_07_stop_sign_attack.webp)

- 另外一个例子是对**路边的路牌**进行攻击。这个攻击想把这些 **stop sign 通通变成「速限 45」的标志**。
- 它也对物理世界做了种种限制，就像前面讲的那样。
- 它还特别考虑到：**攻击时不能产生非常奇怪的图案**。因为如果产生非常奇怪的图案，人看到奇怪的图案贴在道路标志上，会觉得不知道在做什么，可能隔天就被清洁队员清理掉了。
- 所以要确保攻击时加上去的图案**像是一些正常的涂鸦**，例如写着 **LOVE / HATE**，或者感觉只是贴了几张贴纸上去。
- 但是它可以做到：只是贴了几张贴纸，从不同的角度看这个 stop sign，**都会被误认为是速限 45 的标志**。
- 表格列出不同距离/角度（5′ 0°、5′ 15°、10′ 0°、10′ 30°、40′ 0°）下的几种攻击方式：Subtle Poster、Subtle Poster Right Turn、Camouflage Graffiti、Camouflage Art (LISA-CNN)、Camouflage Art (GTSRB-CNN)。底部 **Targeted-Attack Success** 分别是 **100%、73.33%、66.67%、100%**（最右一列被水印部分遮住）。
- 文献：https://arxiv.org/abs/1707.08945
- 所以这在未来确实会在**自动驾驶的安全**上造成一些问题。

### 7.5 攻击不只限于图片

![Beyond Images 语音与文字攻击](slides/p7_08_beyond_images_audio_text.webp)

- 前面讲的都是攻击部分，举的例子都是图片。**其实在语音和文字上，攻击也都有成功的例子。**
- PPT：
  - You can attack audio
    - https://nicholas.carlini.com/code/audio_adversarial_examples/
    - https://adversarial-attacks.net
  - You can attack text：例子是关于 Super Bowl 50 的阅读理解文章，问题是「What is the name of the quarterback who was 38 in Super Bowl XXXIII?」，**Original Prediction: John Elway**，**Prediction under adversary: Jeff Dean**。文献：https://arxiv.org/pdf/1707.07328.pdf

---

## Part 8/8：Attack ML Models (8/8)——防御

![Part 8 Defense 章节页](slides/p8_01_section_defense.webp)

### 8.1 防御总览

![Defense 对抗攻击不能靠正则化 dropout 和模型集成防御 两类防御](slides/p8_02_defense_overview.webp)

- 接下来进入**防御**部分。
- 有人会觉得，网络之所以会被攻击，是因为它 **overfit** 了训练资料。**其实这个答案并不完全正确**：就算对网络做了种种防止 overfitting 的手段，比如 **regularization、dropout、model ensemble**，**攻击还是可以成功的**。
- 多数人会想象 model ensemble 可以挡住攻击：也许攻击只对某一个模型生效，其他模型就可以挡住。**但其实并不是这样**，因为前面已经看到，**攻击是可以跨模型的**：可以成功攻击模型 A，就可以成功攻击模型 B。所以用 model ensemble 组一个模型团队来辨识同一个东西，不见得非常有用。
- PPT 原文：Adversarial Attack cannot be defended by weight regularization, dropout and model ensemble.

**防御手段分成两大类：**

1. **被动防御（Passive defense）**：**不对网络做任何改变**。网络已经训练好，就在那边，另外帮它**加一层防护罩**，帮它阻挡来自外界的攻击。
   - 这个问题可以被看作是上周讲的 **anomaly detection（异常检测）的一个特例**：要找出那些加入了攻击效果的图片，它们是奇怪的图片，需要找出这些奇怪的图片。但它又不是一般的 anomaly detection，因为那些信号是**特别会藏起来的**，非常难被找到。
   - PPT：Passive defense: Finding the attached image without modifying the model. Special case of Anomaly Detection.
2. **主动防御（Proactive defense）**：**在训练模型的时候，就把防御这件事加到训练模型的过程中**。
   - PPT：Proactive defense: Training a model that is robust to adversarial attack.

### 8.2 被动防御：在模型前面加一个 filter

![Passive Defense 在模型前加 Filter 削弱攻击信号](slides/p8_03_passive_defense_filter.webp)

- 被动防御通常的概念是这样：现在有一个网络，它看到这张被攻击的图片，会把这只猫看作是**键盘**。
- 在网络前面加一个 **Filter**，它就是一个**防护罩**。一般的图片通过这个 Filter 不会发生什么事；但如果是带攻击噪声的图片通过这个 Filter，希望它的伤害可以被减轻。PPT 上攻击信号经过 Filter 后变成 **Less harmful**，输出不再影响分类（Do not influence classification）。
- 什么样的 Filter 可以做到这件事？**其实不需要太复杂的 Filter**。例如**把图片稍微做一下平滑化（smoothing），它就是一个有用的 Filter**。

### 8.3 平滑化实验

![Smoothing 实验 被攻击图片平滑后恢复识别为 tiger cat](slides/p8_04_smoothing_experiment.webp)

老师实际做了一下实验：

- **原来的图片**：机器认为是 tiger cat，信心 0.64。加入 Filter 做平滑化以后，机器**仍然觉得它是 tiger cat**，信心 0.45。
- **被攻击的图片**：机器认为是 Keyboard，信心 0.98。加上 Filter 平滑化以后，机器**又回去觉得它是 tiger cat**，而不觉得它是键盘。

**为什么加 Filter 可以成功？**

- 可以想象，**攻击的信号只有在某个方向上、只有某一种信号可以让攻击成功**。虽然这种信号可以同时让各种不同的模型失效，但其实只有某几个方向上的信号可以让攻击成功。
- 一旦加上一个 Filter，比如做 smoothing，**就把那个信号改变了，攻击就失效了**。
- 同时，加上 smoothing **并不会伤害原来的图片**，所以仍然可以得到正确的辨识结果。

### 8.4 Feature Squeezing

![Passive Defense Feature Squeeze](slides/p8_05_feature_squeeze.webp)

- 根据这样的想法，有一个方法叫做 **Feature Squeezing**。这里所谓的 **squeezer** 指的就是不同的 Filter，可以设计不同的 Filter 来保护模型。
- Feature Squeezing 的想法：
  1. 一张图片进来，先把图片**原封不动**地用模型做 prediction，得到第一个 prediction 结果；
  2. 把图片通过 **squeezer 1**，得到 prediction 结果；通过 **squeezer 2**，得到 prediction 结果；
  3. 比较做 squeeze 前后模型的预测：如果发现**做 squeeze 前和做 squeeze 后，模型的辨识结果差很多**，就可以知道**这张图片可能是被攻击过的**。
- PPT 中，原图和两个 squeezed 版本分别经过 Model 得到 $Prediction_0$、$Prediction_1$、$Prediction_2$，计算差异 $d_1$、$d_2$，取 $\max(d_1, d_2)$，判断是否大于阈值 $T$：大于 $T$ 判定为 **Adversarial**，否则为 **Legitimate**。
- 文献：https://arxiv.org/abs/1704.01155

### 8.5 推断时随机化（Randomization at Inference Phase）

![Randomization at Inference Phase](slides/p8_06_randomization_at_inference.webp)

- 另外一个方法也是在模型前面加一个防护罩：一张图片进来，**对这张图片做一些随机的改动**。例如把图片稍微**缩放**一下，然后在它旁边**加上一些 padding**，加上一些像噪声一样的东西、一些点。
- 但是**随机缩放的程度和旁边加的东西不能太多**：如果多到让原来的影像被辨识错误，就得不偿失了。所以希望做一些小小的缩放，旁边加上一些小小的 padding，让原来的噪声和原来不太一样。
- 前面讲过，噪声攻击**只有在某个方向上可以成功**；如果稍微做了一些缩放，那个方向就改变了，**攻击就很有可能失效**。
- PPT 流程：Input Image $X_n$ 经过 **Random Resizing Layer**、**Random Padding Layer**，得到多个 **Padded Image**，再经过 **Randomly Select One Pattern** 选出一张，送入 CNN 做 Classification。
- 文献：https://arxiv.org/pdf/1711.01991

### 8.6 被动防御的弱点：防御机制泄露

- 这些防御方法，也就是在模型前面加一个盾牌的方法，害怕的是：**如果盾牌的防御机制被泄露出去，攻击就很有可能仍然成功。**
- 以 Filter 为例：可以把 Filter 想象成**网络的第一个 layer**。如果有人知道那个 Filter 是怎么运作的，他完全可以把 Filter 想象成网络的第一个 layer，然后用传统的方法（梯度方法）去攻击，**仍然有可能会成功**。
- 或者，如果随机缩放是怎么加的、怎么做随机缩放这件事被泄露出去，攻击也可能成功。因为前面讲过可以做到 **universal attack**，所以有人可能创造出一个噪声，**对所有不同的缩放通通都成功**，仍然可以成功攻击模型。

### 8.7 主动防御：找出漏洞、补起来

![Proactive Defense 对抗训练流程](slides/p8_07_proactive_defense_find_and_fix.webp)

- 接下来讲一个**主动防御**方式。它的精神是：**在训练网络的时候，把网络的漏洞找出来，找出来以后再把它补起来。** PPT 右上角写着：**精神：找出漏洞、补起来**。

**一般训练网络的过程：**

- 有一大堆训练资料，叫做 $X$，每一笔训练资料都有一个 label：

$$
X = \{(x^1, \hat{y}^1), (x^2, \hat{y}^2), \cdots, (x^N, \hat{y}^N)\}
$$

- 用这个训练资料 $X$ 去训练模型。一般训练网络，这样子就训练完了。

**主动防御的过程：**

- 接下来要把网络的漏洞找出来，再把找出来的漏洞补起来。要再训练 $T$ 个 iteration：

$$
\text{For } t = 1 \text{ to } T
$$

$$
\text{For } n = 1 \text{ to } N \quad (\text{找出漏洞})
$$

- 对每一张图片都找出它的被攻击图片：把训练资料里的每一张图片 $x^n$ 拿出来，用某一个攻击算法，找出可以攻击现有模型的图片，写作 $\tilde{x}^n$：

$$
\text{Find adversarial input } \tilde{x}^n \text{ given } x^n \text{ by an attack algorithm}
$$

- 再把这些可以攻击成功的图片当作新的训练资料，并**标上跟原来图片一样的 label**：

$$
X' = \{(\tilde{x}^1, \hat{y}^1), (\tilde{x}^2, \hat{y}^2), \cdots, (\tilde{x}^N, \hat{y}^N)\} \quad (\text{Data Augmentation})
$$

- 然后用新旧资料一起更新模型：

$$
\text{Using both } X' \text{ to update your model} \quad (\text{把洞补起来})
$$

- 这个过程其实有点像 **data augmentation（增加资料）**：用 adversarial attack 的方法找到更多的资料，把这些资料加到训练资料里面。
- 可以想象，本来 $\tilde{x}^n$ 可能会被辨识错误，但现在把 $\tilde{x}^n$ 加到训练资料里，给它一个**正确的 label**，希望就可以**把洞补起来**。

**为什么要迭代 $T$ 次？**

- 为什么不是找出漏洞、补起来以后就结束了？因为找出这些 $\tilde{x}^n$、重新训练网络以后，**网络的参数变了；参数变了以后，它可能就会有新的漏洞**。
- 所以要重新再去找漏洞：更新参数以后，**从头再去找出漏洞**，找出新的能攻击成功的图片，再加到训练资料里，再重新训练。
- 这样「找漏洞，然后把洞补起来，但它可能会有新的洞」的过程要**反复很多次**，就像训练网络一样，要迭代地做这件事。

### 8.8 主动防御的问题：算法 A 与算法 B

![Proactive Defense 用算法 A 找出的漏洞仍可能被算法 B 攻破](slides/p8_08_proactive_defense_algorithm_a_vs_b.webp)

- 另外要注意的一点：如果找漏洞时用的攻击算法是 **A 方法**，但实际上别人采用 **B 方法**来攻击，**往往还是会防守不住**。
- 如果用 A 方法找漏洞，再用 A 方法来攻击，确实会发现可以防住 A 方法；但如果别人用 B 方法来攻击，这个防御仍然会被突破。PPT 标注：**Using algorithm A**；**This method would stop algorithm A, but is still vulnerable for algorithm B**；新的训练资料 **different in each iteration**。
- 所以问题是：如果找漏洞的方法被泄露出去，别人只要用**其他找漏洞的方法**，就可能仍然制造出成功的攻击。
- 因此，**防御仍然是一个困难而尚待解决的问题**。

---

## 核心直觉与工程经验

1. **攻击 = 固定模型、优化输入。** 训练时固定输入、调参数 $\theta$；攻击时固定参数 $\theta$、调输入 $x'$。所以攻击可以沿用训练网络的工具（反向传播、梯度下降），只是把「参数」换成「输入像素」。
2. **攻击的目标与约束要同时满足。** 目标是让 loss $L(x')$ 最小（非目标：$-C(y', y^{true})$；目标攻击：$-C(y', y^{true}) + C(y', y^{false})$）；约束是 $d(x^0, x') \le \epsilon$，保证人眼看不出差别。没有约束的「攻击」没有意义，因为把猫换成一张真正的鱼的图片，模型说是鱼并不算骗。
3. **距离度量要贴近人类感知。** L2 相同的两种改动，人看起来可能差别很大；L-infinity 关注最大单点改动，对影像往往更符合感知，但老师强调这是见仁见智的，文字、语音任务应设计不同的距离。
4. **带约束的优化用「更新 + 投影」。** 每一步梯度下降后检查是否越界，越界就用 $fix$ 投影回可行域：L2 下沿 $x^0$ 与 $x^t$ 的连线拉回球面；L-infinity 下把每个分量裁剪到 $[x^0 - \epsilon, x^0 + \epsilon]$。
5. **对抗噪声不是随机噪声。** 随机噪声要大到人眼都看不清原图才能让模型出错，而且中间只会在相近类别（虎斑猫、波斯猫）之间变化；梯度算出的微小噪声却能让猫变成海星或键盘。
6. **高维空间中存在「狭窄方向」。** 在随机方向上，正确类别的高置信区域很宽；在梯度方向上非常窄。这是对现象的描述，成因尚无完整解释；而且 decision tree、SVM 等传统模型同样会被攻击，所以不只是深度模型的问题。
7. **FGSM = 学习率非常大的一步梯度下降 + 投影到 L-infinity 边界的角。** 它只看梯度的正负号，每个像素要么 $+\epsilon$ 要么 $-\epsilon$，一步完成；多步迭代（iterative FGSM）通常效果更好。
8. **不同攻击方法的差别主要在距离约束和优化算法。** FGSM 可以作为一个 simple baseline，用来比较其他方法。
9. **隐藏模型参数并不安全。** 黑箱攻击可以利用相同训练资料训练 proxy，或者通过查询线上 API 收集输入输出对来训练 proxy，再借助对抗样本的迁移性攻击目标模型。
10. **攻击可以通用、可以改变任务。** 通用对抗扰动对大多数图片都有效；对抗重编程不改模型参数，只在输入周围加扰动，就能让分类器去做另一个任务（数方块）。
11. **物理世界攻击需要额外约束。** 扰动要经过打印、拍摄仍然有效，需要在多角度下都成功、避免相邻像素剧烈变化（以色块呈现）、使用打印机可还原的颜色，并且看起来像正常涂鸦而不引人注意。
12. **防御分被动与主动。** 被动防御不改模型，在前面加 filter（smoothing）、Feature Squeezing（比较 squeeze 前后预测差异来检测）、推断时随机缩放与 padding；主动防御是对抗训练：反复「用攻击算法找出对抗样本 → 加上正确标签 → 重新训练」。
13. **防御的共同软肋是「防御机制被知道」。** filter 可以看作网络的第一层被一起求梯度；随机化可能被对各种变换都有效的通用扰动破解；用算法 A 做对抗训练只能防住 A，算法 B 仍可能攻破。防 overfitting 的 regularization、dropout、ensemble 也不能防御对抗攻击。

## 公式与数字核对 / 口播勘误

1. **L2-norm 公式**：PPT 写的是 $d(x^0, x') = \|x^0 - x'\|_2 = \sqrt{(\Delta x_1)^2 + (\Delta x_2)^2 + (\Delta x_3)^2 + \cdots}$。口播只说「把 $\Delta x$ 里面的值通通取平方、加起来」，**漏说了开根号**，以 PPT 公式为准。
2. **L-infinity 公式**：PPT 写 $\max\{\Delta x_1, \Delta x_2, \Delta x_3, \cdots\}$。严格定义是各分量**绝对值**的最大值，即 $\|x^0 - x'\|_\infty = \max_i |\Delta x_i|$，否则负方向的大改动会被忽略。
3. **约束符号**：口播中的「X 龙」「fsh 后」等是 $\epsilon$ 的语音转写误差；约束为 $d(x^0, x') \le \epsilon$。
4. **符号 $x'$ 与 $x^*$**：$x'$ 是待优化的被攻击图片，$x^*$ 是满足约束且 loss 最小的最优解；口播中的「X 派」「X 点」都指 $x'$。
5. **猫的图片识别结果**：原图被 ResNet-50 识别为 **Tiger Cat，0.64**；目标攻击为 Star Fish 后，被攻击图片识别为 **Star Fish，1.00**；目标攻击为 Keyboard 后识别为 **Keyboard，0.98**。
6. **迭代次数**：老师说攻击时更新了「如果没记错就是 50 次」，这是老师的回忆，不是严格数字。
7. **差异放大倍数**：两张图片相减后**乘上 50 倍**才看得出差异（PPT 标注 50x）。
8. **随机噪声对照**：噪声很小时仍识别为 tiger cat；加大后依次为 tabby cat、Persian cat；噪声非常大时识别为 fire screen。
9. **维度说法**：老师说图片解析度是 225 × 225，是「约 4 万维」空间中的一个点。若按 225 × 225 = 50,625 个像素计算，灰度图约 5 万维，RGB 图约 15 万维；「4 万维」是口播的约数，不影响结论（高维空间中存在狭窄的对抗方向）。
10. **FGSM 更新式**：$x^* \leftarrow x^0 - \epsilon \Delta x$，$\Delta x$ 的每个分量是 $\operatorname{sign}(\partial L / \partial x_i) \in \{+1, -1\}$。因为是 minimize $L(x')$，所以沿梯度的反方向走。
11. **黑箱迁移表格**：对角线（proxy 与黑箱相同）为 4%、4%、5%、1%、1%，正确率最低；非对角线也普遍只有 7%–25%，说明迁移攻击有效。数值按 PPT 原表抄录。
12. **人脸对抗眼镜**：论文为 CMU 团队的 face recognition 攻击（https://www.cs.cmu.edu/~sbhagavatula/papers/face-rec-ccs16.pdf）；物理扰动放大显示为 ×20；作者确保在 30 到 50 个不同角度上攻击成功。
13. **路牌攻击**：口播「竖线 45」为「速限 45」的转写误差；「staruff side」为 stop sign。表格 Targeted-Attack Success 为 100%、73.33%、66.67%、100%，最右一列被水印部分遮住，未能完整辨认。
14. **平滑化实验数字**：原图 tiger cat 0.64，平滑后仍为 tiger cat 0.45；被攻击图片 Keyboard 0.98，平滑后恢复为 tiger cat，其信心分数被右下角水印遮住，只能看到「0.」。
15. **主动防御公式**：新资料 $X' = \{(\tilde{x}^1, \hat{y}^1), \dots, (\tilde{x}^N, \hat{y}^N)\}$，标签沿用原图的正确标签 $\hat{y}^n$；PPT 写「Using both $X'$ to update your model」，意思是用原始资料和新产生的对抗资料一起更新模型。
16. **术语统一**：本笔记中「辨识」「网络」等保留老师原意，统一写作简体「辨识」「网络」；「白箱/黑箱」对应 White Box / Black Box。
