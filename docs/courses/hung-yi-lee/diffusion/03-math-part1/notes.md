# 【生成式AI】Diffusion Model 原理剖析 (1/4)（optional）—— 李宏毅

- **课程**：李宏毅《生成式 AI》Diffusion Model 系列，学习顺序第 3 讲（「原理剖析」4 讲中的第 1 讲）
- **视频**：https://www.youtube.com/watch?v=ifCDXFdeaaM
- **时长**：13:56
- **本讲定位**：承接两周前的「Diffusion Model 概念」课，把 **DDPM 原始论文里的训练算法（Algorithm 1）与采样算法（Algorithm 2）逐行拆开**，指出它们和直觉概念之间的两处「玄机」；至于「为什么是这样」，留到后续几讲用数学推导说明。
- **字幕说明**：该视频没有人工字幕，也没有自动字幕，本文依据本地语音识别转写（SenseVoice 与 faster-whisper 交叉核对）并逐帧对照 PPT 整理。

---

## 目录

1. 开场与前情提要：Diffusion Model 的基本概念
2. Diffusion Model 与 VAE 的对应关系
3. DDPM 原始论文的两个算法：暗藏玄机
4. 训练算法 Algorithm 1（Training）逐行解读
5. 用图解重看训练流程（以及 PPT 的显示 bug）
6. 「想象中的 Diffusion」与「DDPM 实际做的事」
7. 过渡：为什么会这样？
8. 采样算法 Algorithm 2（Sampling）逐行解读
9. 用图解看一步去噪：为什么去噪时还要再加噪声？
10. 核心直觉与工程经验
11. 本讲符号表
12. 公式与数字核对 / 口播勘误

---

## 1. 开场与前情提要：Diffusion Model 的基本概念

![课程标题页 Diffusion Model 背后的数学原理](slides/01_title.webp)

老师开场：「两周前我们讲了 Diffusion Model 的概念，今天我们继续讲 **Diffusion Model 背后的数学原理**。」

![Diffusion 基本概念 Forward Process 与 Reverse Process](slides/02_basic_concept.webp)

Diffusion Model 的概念**非常直观**，由两个过程组成：

- **Forward Process（前向过程）**：把 **noise（噪声）** 一步一步加到 image 里面去，**直到你看不出来原来的图长什么样子**。PPT 上是一只猫：干净的猫图 → 加噪声 → 更模糊的噪声图 → 几乎纯噪声。
- **Reverse Process（反向过程）**：做 **denoise（去噪）**。先给模型一张**全部都是 noise 的 image**；每次 denoise 的过程中，图像都会**浮现一点点**出来，**直到最后完整的图像被产生出来**。

> **Diffusion 的核心概念**：前向过程负责「加噪、破坏」，反向过程负责「去噪、生成」。生成模型要学的，就是这个反向的去噪过程。

---

## 2. Diffusion Model 与 VAE 的对应关系

![VAE vs Diffusion Model 结构对比](slides/03_vae_vs_diffusion.webp)

老师说，等一下讲数学原理时，会**先稍微讲一下 VAE，再讲 Diffusion Model**，因为两者**非常像**。这一页先说明它们的关联：

**VAE（Variational Autoencoder）**：

- 先有一个 **Encoder**，把 image 变成 **latent representation（潜在表示）**；
- 再有一个 **Decoder**，把这个 latent representation **还原回 image**。

$$
x \xrightarrow{\ \text{Encoder}\ } z \xrightarrow{\ \text{Decoder}\ } \hat{x}
$$

**Diffusion Model**：

- 可以把**加 noise 的过程**想成在做 **encoder**；
- 只是这个 encoder **不是一个 neural network**，**不是训练出来的**。噪声加进去的过程是**已经固定好的**，**它不需要学习，是人设计的**；
- 透过加 noise 的过程，**加 $N$ 次 noise**，把一张 image 变成一个**只有噪声的东西**，完全看不出来它是什么；
- 这个**只有噪声的 image**，就相当于 VAE 里面的 **latent representation**；
- **denoise 的过程**就相当于 VAE 里面的 **decoder**，把**都是噪声的图**还原成原来的图。

| 角色 | VAE | Diffusion Model |
|---|---|---|
| Encoder | 神经网络，**学出来的** | 加噪过程 $x_0 \to x_T$，**人设计、固定、不学习** |
| 中间表示 | latent representation $z$ | 纯噪声图 $x_T$ |
| Decoder | 神经网络，**学出来的** | 去噪过程 $x_T \to x_0$，**用神经网络（Noise Predictor）学** |

> 这个对应关系是后面几讲数学推导的伏笔：Diffusion 可以看成一种「encoder 被固定成加噪过程」的特殊 VAE / 层次化隐变量模型。

---

## 3. DDPM 原始论文的两个算法：暗藏玄机

![DDPM 论文 Algorithm 1 Training 与 Algorithm 2 Sampling](slides/04_ddpm_algorithms.webp)

老师说，上次留了一个伏笔：**Diffusion Model 的算法非常简单**。在 **DDPM（Denoising Diffusion Probabilistic Models）** 这篇原始论文里面，**就是这样两张图，就是 Diffusion Model 算法的全部**：

- 左边 **Algorithm 1 Training**
- 右边 **Algorithm 2 Sampling**

![DDPM 两个算法下方标注 暗藏玄机](slides/05_hidden_mystery.webp)

但是两周前留的伏笔是：**这个算法里面其实暗藏玄机**。如果仔细读一下这个算法，会发现它**似乎跟两周前讲的概念有一些不一样的地方**。接下来就先看看这个算法里面在做什么。

PPT 上两个算法的原文如下（逐字照录）：

**Algorithm 1 Training**

$$
\begin{aligned}
&1:\ \textbf{repeat}\\
&2:\quad \mathbf{x}_0 \sim q(\mathbf{x}_0)\\
&3:\quad t \sim \text{Uniform}(\{1,\ldots,T\})\\
&4:\quad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\\
&5:\quad \text{Take gradient descent step on}\\
&\qquad \nabla_\theta \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\ t\right) \right\|^2\\
&6:\ \textbf{until converged}
\end{aligned}
$$

**Algorithm 2 Sampling**

$$
\begin{aligned}
&1:\ \mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})\\
&2:\ \textbf{for } t = T,\ldots,1 \ \textbf{do}\\
&3:\quad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \ \text{if } t > 1,\ \text{else } \mathbf{z} = \mathbf{0}\\
&4:\quad \mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left( \mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) + \sigma_t \mathbf{z}\\
&5:\ \textbf{end for}\\
&6:\ \textbf{return } \mathbf{x}_0
\end{aligned}
$$

---

## 4. 训练算法 Algorithm 1（Training）逐行解读

### 4.1 第 1 行与第 6 行：repeat … until converged

第 1 行是 **repeat**，意思是**一直重复做第 2 行到第 5 行的这些事情**，**直到 converged（收敛）为止**（第 6 行）。也就是标准的迭代训练循环。

### 4.2 第 2 行：抽一张干净的图 $\mathbf{x}_0$

![训练算法第 2 行 采样干净图像 x0](slides/06_training_x0.webp)

第 2 行：

$$
\mathbf{x}_0 \sim q(\mathbf{x}_0)
$$

- 在 Diffusion Model 的文献上，**通常把 $\mathbf{x}_0$ 当作干净的图**，就是真正的图、你要生成的图；
- $q(\mathbf{x}_0)$ 表示真实数据（训练图像）的分布；
- 所以第 2 行做的事情，就是**从你收集到的图像数据库里面抽一张图出来**，这张图就是 $\mathbf{x}_0$。PPT 上方标注「$\mathbf{x}_0$: clean image」，示例是一只站在雪地里的猫。

### 4.3 第 3 行：抽一个时间步 $t$

![训练算法第 3 行 从 1 到 T 均匀采样时间步 t](slides/07_training_t.webp)

第 3 行：

$$
t \sim \text{Uniform}(\{1,\ldots,T\})
$$

- 从 $1$ 到 $T$ 这些数字之间，**均匀地 sample 一个整数**出来；
- $T$ 是一个**比较大的数字，比如说 $1000$**；
- 例如从 1 到 1000 里面 sample 一个数字，**比如说 $968$**。

### 4.4 第 4 行：抽一个高斯噪声 $\boldsymbol{\epsilon}$

第 4 行：

$$
\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

- $\boldsymbol{\epsilon}$ 是从 **normal distribution（正态分布 / 高斯分布）** 里面 sample 出来的；
- 这个正态分布的**均值是 $0$**；**每一个维度的 variance（方差）都固定是 $1$**，即协方差为单位矩阵 $\mathbf{I}$；
- $\boldsymbol{\epsilon}$ 的**大小会跟 image 一样大**（形状相同），不过它里面**全部都是噪声**，所以**看不到任何有意义的图**。

![训练算法第 4 行 采样噪声 epsilon 并与干净图加权混合得到 noisy image](slides/08_training_noise_mixing.webp)

PPT 右上角出现噪声图，标注「$\boldsymbol{\epsilon}$: noise」「sample a noise」；第 5 行公式里的

$$
\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}
$$

被红框框起来。

### 4.5 第 5 行前半：把 $\mathbf{x}_0$ 和 $\boldsymbol{\epsilon}$ 做加权和，得到 noisy image

老师说，**第 5 行是比较复杂的**，先看第 5 行**红色框框里面**做的事情：

$$
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}
$$

- 红框里面做的事情，是**把 $\mathbf{x}_0$ 跟 $\boldsymbol{\epsilon}$ 做 weighted sum（加权和）**；
- 权重里的 $\bar{\alpha}_t$ 是什么？它来自**事先定好的一组数值**：

$$
\bar{\alpha}_1,\ \bar{\alpha}_2,\ \ldots,\ \bar{\alpha}_T
$$

- 把 $\mathbf{x}_0$ 跟 $\boldsymbol{\epsilon}$ 做加权和以后，得到的就是一个**有噪声的图（noisy image）**；也就是把 $\mathbf{x}_0$ 跟 $\boldsymbol{\epsilon}$ **按某种比例混合起来**，得到一张有噪声的图。

![训练算法 预先定义的 alpha bar 序列由大到小](slides/09_training_schedule_smaller.webp)

- $\bar{\alpha}_1$ 到 $\bar{\alpha}_T$ **通常的设计就是由大到小**（PPT 右侧 $\bar{\alpha}_1,\bar{\alpha}_2,\ldots,\bar{\alpha}_T$ 下方画了一个向右的箭头，标注 **smaller**）；
- 式子里是把 $\mathbf{x}_0$ 乘以 $\sqrt{\bar{\alpha}_t}$，加上 $\boldsymbol{\epsilon}$ 乘以 $\sqrt{1-\bar{\alpha}_t}$；
- 所以，如果 sample 到的 $t$ **越大**，就代表 $\bar{\alpha}_t$ **越小**；
- $\bar{\alpha}_t$ 越小意味着：**原来的图 $\mathbf{x}_0$ 占的比例越少，noise $\boldsymbol{\epsilon}$ 占的比例越多**；
- 因此：**$t$ sample 到的越大，代表我们 noise 加得越凶、加得越多**。

> **权重为什么要开根号？** 两个权重的平方和为
> $$
> \left(\sqrt{\bar{\alpha}_t}\right)^2 + \left(\sqrt{1-\bar{\alpha}_t}\right)^2 = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1 .
> $$
> 若干净图每个像素的方差约为 1、噪声每个维度方差为 1，则混合结果的方差约为 $\bar{\alpha}_t \cdot 1 + (1-\bar{\alpha}_t)\cdot 1 = 1$，**数值尺度在各个 $t$ 上保持稳定**。这也是为什么 $t$ 很大、$\bar{\alpha}_t \approx 0$ 时，$\mathbf{x}_t \approx \boldsymbol{\epsilon}$，接近标准正态分布——这正是采样时可以从 $\mathcal{N}(\mathbf{0},\mathbf{I})$ 出发的原因。本讲老师没有展开这一点，此处作为理解权重形式的补充。

### 4.6 第 5 行后半：Noise Predictor 与它的学习目标

![训练算法 标注 Noise Predictor 与 Target Noise 正确答案是当初采样的噪声](slides/10_training_target_noise.webp)

得到一张 noisy image 以后，接下来看式子：

$$
\nabla_\theta \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\ t\right) \right\|^2
$$

- 其中 $\boldsymbol{\epsilon}_\theta(\cdot)$ **看起来有点复杂**：它把 **noisy image** 和 **$t$** 当作这个 function 的输入；
- $\boldsymbol{\epsilon}_\theta$ 就是 **Noise Predictor**，**它就是预测 noise 的那个网络**（PPT 在红框下方用大括号标出「Noise predictor」）；
- Noise Predictor 的输入是**一张 noisy image** 和一个 **sample 到的数值 $t$**，然后**产生一个 noise**（与图像同形状的预测噪声）。

**学习目标是什么？** 老师说这个式子写得有点复杂，它的意思是：

- Noise Predictor 要逼近的目标、它的 **ground truth（正确答案）**，就是**你当初 sample 出来的那个 noise $\boldsymbol{\epsilon}$**，也就是**当初 sample 出来、跟 clean image 混在一起的那个 noise**（PPT 用虚线把损失里左侧的 $\boldsymbol{\epsilon}$ 标为「Target Noise」）。

把第 5 行写成更直白的形式：

$$
\mathcal{L}(\theta) = \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t,\ t) \right\|^2,
\qquad
\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}
$$

然后对 $\theta$ 做一步梯度下降：$\theta \leftarrow \theta - \eta \nabla_\theta \mathcal{L}(\theta)$。

**训练算法小结（伪代码，对应 Algorithm 1）**：

~~~text
Algorithm 1  Training
 1: repeat
 2:   x0 ~ q(x0)                         # 从训练集抽一张干净图
 3:   t  ~ Uniform({1, ..., T})          # 均匀抽一个时间步，例如 T=1000 时抽到 968
 4:   eps ~ N(0, I)                      # 抽一个与图像同形状的标准高斯噪声
 5:   xt = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * eps   # 一步混合出 noisy image
      对 || eps - eps_theta(xt, t) ||^2 做一步梯度下降   # 让网络预测当初混入的噪声
 6: until converged
~~~

---

## 5. 用图解重看训练流程（以及 PPT 的显示 bug）

老师说：「如果看这个算法你没有看懂的话，这边画个图跟你说明一下。」

![训练流程图解 准备 alpha bar 序列 干净图 x0 噪声 epsilon 与采样的 t](slides/11_diagram_samples.webp)

1. 先**准备好一排数值** $\bar{\alpha}_1,\bar{\alpha}_2,\ldots,\bar{\alpha}_T$；
2. 从数据库里面**抽一张图 $\mathbf{x}_0$** 出来；
3. **sample 一个 noise $\boldsymbol{\epsilon}$** 出来；
4. **sample 一个整数 $t$** 出来。

![训练流程图解 干净图与噪声按比例加权得到 noisy image](slides/12_diagram_noisy_image.webp)

5. 把 sample 到的干净图**乘一个比例**，加上噪声**乘一个比例**：

$$
\sqrt{\bar{\alpha}_t}\;\underbrace{\mathbf{x}_0}_{\text{clean}} \;+\; \sqrt{1-\bar{\alpha}_t}\;\underbrace{\boldsymbol{\epsilon}}_{\text{noise}} \;=\; \underbrace{\mathbf{x}_t}_{\text{noisy image}}
$$

得到一个**有噪声的图**。

> **PPT 显示 bug**：讲到这里时老师发现，PPT 上本应显示噪声图的位置出了问题（截图中 $\boldsymbol{\epsilon}$ 的位置显示成了 $\bar{\alpha}_1,\bar{\alpha}_2,\ldots,\bar{\alpha}_T$ 这串符号，而不是噪声图）：「我不知道为什么会这个样子，这是一个 PowerPoint 的 bug」「这边其实要画的是一张 noisy image，但我不知道为什么每次存档以后它就会变成这个样子」「所有的 noisy image，不知道为何都变成了这一串数字」「你要想象说这个就是一个 noise」。老师还说「希望等一下后面的图不要变成这样」。也就是说，**图上那些位置本来都应该是噪声图或加噪后的图**，只是显示成了别的内容；理解时把它们当作噪声图即可。

![训练流程图解 Noise Predictor 输入 noisy image 与 t 输出预测的噪声并与目标 epsilon 比较](slides/13_diagram_noise_predictor.webp)

6. 接下来**训练 Noise Predictor**：
   - 它**吃**这个**混入了噪声的图**，**加上一个数值（整数 $t$）**；
   - 它要**输出、去预测混入的噪声长什么样子**；
   - PPT 中输出画成「?????」，并用虚线双向箭头连到目标 $\boldsymbol{\epsilon}$，表示**让预测结果逼近当初混入的 $\boldsymbol{\epsilon}$**。

老师总结：「所以这个是实际上 DDPM Diffusion 的算法真正做的事情。」

---

## 6. 「想象中的 Diffusion」与「DDPM 实际做的事」

老师说：「如果你回忆起我们上次上课讲的东西，你会发现其实是**有点不太一样**。上次讲的是一个**概念中的讲法**。」

![想象中与实际上的对比 干净图逐步加噪声 Step 1 Step 2](slides/14_imagine_vs_actual.webp)

### 6.1 想象中（上次课的概念讲法）

在我们的想象中，Diffusion Model 的运作应该是这样子的：

- 有一张最干净的 image，**加点噪声**，变得有一点杂；**再加多一点噪声**，变得更杂；……（PPT 上排：$\mathbf{x}_0$ → Step 1 → Step 2 → ……，每一步都标着「Random sample」加进来的噪声）
- 每一次训练 Noise Predictor 的时候，它把**有噪声的 image 当作输入**，再给它一个数值 $t$，**预测的是混入的噪声**；
- 但是**还原的结果**，是要把**有噪声的图还原成「没有那么多噪声」的图**——**它还是有噪声的**，只是少了一点。

![想象中的逐步加噪 标出 Step 2 的 input 与该步加入噪声的 ground truth](slides/15_imagine_input_groundtruth.webp)

PPT 在上排用**蓝框**标出 Step 2 之后的噪声图是 Noise Predictor 的 **input**，用**红框**标出 Step 2 加入的那一份随机噪声是 **ground truth**：也就是「想象中」每一步只预测**这一步新加入的那一点噪声**，去掉它之后得到上一步的、噪声稍少的图。

### 6.2 实际上（DDPM 算法）

![实际上的一步加噪 干净图直接加权混入噪声 噪声为 ground truth 噪声图为 input](slides/16_actual_input_groundtruth.webp)

- 实际上，DDPM 的算法做的事情是：**干净的图直接混入一个噪声**；
- 这个噪声的大小，**透过 $\bar{\alpha}_t$ 决定**；
- 直接混入一个噪声，得到有噪声的图；
- 训练的时候，把**有噪声的图**和 **$t$** 当作输入，**直接预测混入的噪声**。PPT 下排用红框标出 $\boldsymbol{\epsilon}$ 是 **ground truth**，蓝框标出混合结果（noisy image）是 **input**。

### 6.3 对比

| 对比点 | 想象中（概念讲法） | 实际上（DDPM 算法） |
|---|---|---|
| 加噪方式 | 噪声**一点一点**加进去，分很多步 | 噪声**并没有一步一步**加进去，**没有加多次噪声**，**一次就把噪声 $\boldsymbol{\epsilon}$ 加进去** |
| 训练目标 | 预测这一步加入的噪声，把图还原成「噪声少一点」的图 | 把 noisy image 和 $t$ 当输入，**直接预测混入的整个噪声 $\boldsymbol{\epsilon}$** |
| 去噪方式 | 去噪时把噪声**一点一点**抹去 | 去噪时也是**一次就要把 $\boldsymbol{\epsilon}$ 预测出来** |

老师的原话要点：「你发现实际上做的事情跟我们想象中做的事情其实是有点不一样。在我们想象中，噪声是一点一点加进去的，denoise 的时候也是把噪声一点一点地抹去。但是实际上我们真正做的事情，噪声并没有一步一步地加进去……一次就把噪声 $\boldsymbol{\epsilon}$ 直接加进去。然后在 denoise 的时候，也是一次就要把 $\boldsymbol{\epsilon}$ denoise 出来。DDPM 的算法就是这个样子。」

> **这是本讲的第一处「玄机」**：训练时并不模拟逐步加噪的链条，而是用闭式公式 $\mathbf{x}_t = \sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$ 一步得到任意噪声程度的 $\mathbf{x}_t$，并让网络预测从 $\mathbf{x}_0$ 到 $\mathbf{x}_t$ 累积混入的总噪声。

---

## 7. 过渡：为什么会这样？

老师坦言：「我上次其实很犹豫，到底应该告诉你为什么是这样，还是就蒙混过去，说反正就是这样子、你不要想太多。那我现在决定，我们来讲一下**为什么是这个样子**。」

- 「**等一下的数学推导非常的长**。你等一下听完这堂课，你就知道为什么我要讲这个东西之前会如此犹豫。」
- 「等一下的东西如果你听不懂的话**也无所谓**，你就记得：**DDPM 其实就是这个样子的，跟你想象的有一点不一样**。」

（推导本身在后续几讲展开，本讲到此只提出问题。）

---

## 8. 采样算法 Algorithm 2（Sampling）逐行解读

![采样算法 Algorithm 2 从纯噪声 xT 开始](slides/17_sampling_algorithm.webp)

接下来看**产生图的过程**。

### 8.1 第 1 行：从纯噪声 $\mathbf{x}_T$ 开始

$$
\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})
$$

- 一开始，先 **sample 一张全部都是 noise 的图**，叫做 $\mathbf{x}_T$；
- 在 Diffusion Model 的文献里面，**通常把 $\mathbf{x}_T$ 代表一个纯粹都是噪声的图**。

### 8.2 第 2 行：反向循环 $T$ 次

$$
\textbf{for } t = T,\ldots,1 \ \textbf{do}
$$

- 接下来就开始跑 **reverse process**，开始把图产生出来；
- 它**总共要跑 $T$ 次**，所以 $t = T,\ldots,1$。

### 8.3 第 3 行：每一步又 sample 一个噪声 $\mathbf{z}$（第二处玄机）

![采样算法第 3 行 红框标出再次采样噪声 z 旁边标注 sample a noise](slides/18_sampling_extra_noise.webp)

$$
\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}) \ \text{if } t > 1,\ \text{else } \mathbf{z} = \mathbf{0}
$$

- 你会发现，**每次产生图的时候，首先都要先 sample 一个 noise 出来**，这边**又再 sample 了一次 noise**；
- 「这边已经 sample 过一次 noise 得到 $\mathbf{x}_T$ 了，这边不知道为什么居然要再 sample 一次，得到 $\mathbf{z}$」；
- PPT 在这一行旁边标注 **「sample a noise?!」**，并用红框框住 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$；
- 注意条件：**只有当 $t > 1$ 时才采样 $\mathbf{z}$；当 $t = 1$ 时 $\mathbf{z} = \mathbf{0}$**，也就是最后一步不再加噪声。

### 8.4 第 4 行：由 $\mathbf{x}_t$ 计算 $\mathbf{x}_{t-1}$

$$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left( \mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) + \sigma_t \mathbf{z}
$$

老师逐项解释：

1. $\mathbf{x}_t$ 是**在上一个步骤中已经产生出来的图**。一开始 $t = T$ 的时候，$\mathbf{x}_t$ 就是一个纯粹的噪声；但整个过程是**迭代地、不断循环地跑**的，所以 $\mathbf{x}_t$ 是上个步骤产生出来的图。
2. 把 $\mathbf{x}_t$ **减掉**一项：$\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)$，这是 **denoise 的那个 Noise Predictor 预测出来的 noise**。
3. Noise Predictor 预测出来的 noise，要**乘上** $\dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}$。
4. 相减的结果再**乘上** $\dfrac{1}{\sqrt{\alpha_t}}$。
5. 然后**还要再加上一个 noise $\mathbf{z}$**，这个 noise 前面**乘一个系数叫做 $\sigma_t$**。
6. 得到 denoise 的结果，叫做 $\mathbf{x}_{t-1}$。

第 5、6 行：**end for**，循环结束后 **return $\mathbf{x}_0$**，即最终生成的图。

**采样算法小结（伪代码，对应 Algorithm 2）**：

~~~text
Algorithm 2  Sampling
 1: xT ~ N(0, I)                                  # 从纯噪声开始
 2: for t = T, ..., 1 do
 3:   z ~ N(0, I)  if t > 1,  else  z = 0         # 除最后一步外，再采样一个新噪声
 4:   x_{t-1} = 1/sqrt(alpha_t) * ( x_t - (1 - alpha_t)/sqrt(1 - alpha_bar_t) * eps_theta(x_t, t) ) + sigma_t * z
 5: end for
 6: return x0
~~~

---

## 9. 用图解看一步去噪：为什么去噪时还要再加噪声？

老师说：「如果这个式子你看得有点模糊的话，下面就用图的方式来呈现它。」

![采样图解 上一步产生的 xt 为噪声图](slides/19_sampling_xt.webp)

- 上一个 iteration 产生出来的图叫 $\mathbf{x}_t$（PPT 左下画出一张噪声很多的图）；
- 你要**准备好两组数值序列**：$\bar{\alpha}_1,\bar{\alpha}_2,\ldots,\bar{\alpha}_T$ 和 $\alpha_1,\alpha_2,\ldots,\alpha_T$（PPT 右侧列出）。

![采样图解 xt 与 t 输入 Noise Predictor 预测噪声 乘以系数后从 xt 中减去](slides/20_sampling_predict_subtract.webp)

- **Noise Predictor** 以 $\mathbf{x}_t$ 这张图和 $t$ 作为输入，产生一个 **noise prediction** 的结果，也就是**预测出一个 noise**；
- 然后把这个（加权后的）noise 从 $\mathbf{x}_t$ 中**减掉**（图中的「$-$」节点）；
- 减之前，这个预测出来的 noise 要**乘上一个常数** $\dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}$；
- **这一项的大小取决于现在在第几个 step**（取决于 $t$）。

![采样图解 相减结果乘以 1 除以根号 alpha t 得到较干净的图](slides/21_sampling_rescale.webp)

- 相减完之后，要**乘上** $\dfrac{1}{\sqrt{\alpha_t}}$，得到一张看起来更清楚的猫图；
- **但是这居然不是我们最终的结果。**

![采样图解 再采样一个噪声 z 加到图像上](slides/22_sampling_add_z.webp)

- 本来在我们的想象里面，我们就是把 noise 预测出来，然后把有噪声的图**减掉噪声**，就应该得到**更干净的图**；照理说应该就是这个样子就结束了；
- 但这边有个奇怪的玄机：**不知道为什么还要再 sample 一个噪声 $\mathbf{z}$**，把这个噪声**再加到图像里面去**（图中的「$+$」节点），得到最终的输出。

![采样图解完整一步 xt 减预测噪声 缩放 再加 sigma t 乘 z 得到 x t-1](slides/23_sampling_full_diagram.webp)

- 老师评价：「**这个也是一个令人匪夷所思的操作。**」
- 「所以我就说，这个 DDPM 其实它的算法里面是**暗藏玄机**的。」
- 「我们也可以不深究这件事情，你就直接按照这个算法来**实做你的作业**。但是我们现在就是来告诉大家**为什么是这个样子**。」

> **这是本讲的第二处「玄机」**：采样（去噪）的每一步，除了减掉预测的噪声之外，**还要再加回一个新采样的噪声 $\sigma_t \mathbf{z}$**（最后一步 $t=1$ 除外）。为什么去噪时还要加噪，留到后续几讲解释。

---

## 10. 核心直觉与工程经验

1. **Diffusion = 固定的加噪 encoder + 学出来的去噪 decoder。** 加噪过程是人为设计的、不需要学习；唯一要训练的是 Noise Predictor。
2. **训练只需要三样随机量**：一张干净图 $\mathbf{x}_0$、一个时间步 $t$、一个噪声 $\boldsymbol{\epsilon}$。三者组合出训练样本，目标就是 $\boldsymbol{\epsilon}$ 本身。
3. **一步到位的加噪**：利用 $\bar{\alpha}_t$ 的闭式加权，任意噪声程度的 $\mathbf{x}_t$ 都能从 $\mathbf{x}_0$ 直接算出来，**不需要真的循环加噪 $t$ 次**，训练非常高效。
4. **$t$ 越大噪声越多**：$\bar{\alpha}_1,\ldots,\bar{\alpha}_T$ 设计为由大到小，所以 $t$ 越大 $\bar{\alpha}_t$ 越小，干净图占比越少、噪声占比越多。
5. **网络输入包含 $t$**：同一张 noisy image 在不同噪声程度下含义不同，Noise Predictor 需要知道当前是第几步，才能判断噪声占多少。
6. **训练目标是「预测噪声」而不是「直接输出干净图」**：损失函数是预测噪声与真实噪声之间的平方误差 $\left\|\boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\right\|^2$。
7. **采样要跑 $T$ 步**：$T$ 常取 1000 之类的大数，所以原始 DDPM 采样很慢；但这是算法定义本身。
8. **采样时「去噪后又加噪」不是 bug**：除最后一步外，每步都加 $\sigma_t\mathbf{z}$，这是 DDPM 的设计，照算法实现作业即可。
9. **最后一步不加噪声**：$t=1$ 时 $\mathbf{z}=\mathbf{0}$，保证最终输出 $\mathbf{x}_0$ 不被额外噪声污染。
10. **两处玄机**：(1) 训练时噪声一次加到位、预测的是累积噪声，而不是逐步加噪；(2) 采样去噪时还要再加随机噪声。老师明确表示可以不深究、按算法实现；想知道原因则看后续数学推导。
11. **听不懂推导也没关系**：老师建议至少记住「DDPM 实际做的事情跟想象中的有一点不一样」。

---

## 11. 本讲符号表

| 符号 | 含义 |
|---|---|
| $\mathbf{x}_0$ | 干净图像，从数据分布 $q(\mathbf{x}_0)$ 中采样 |
| $q(\mathbf{x}_0)$ | 真实训练图像的分布 |
| $t$ | 时间步（噪声程度），从 $\{1,\ldots,T\}$ 均匀采样 |
| $T$ | 总步数，较大的数，例如 $1000$ |
| $\mathbf{x}_t$ | 第 $t$ 步的 noisy image；采样时也表示上一步迭代产生的图 |
| $\mathbf{x}_T$ | 纯噪声图，采样的起点，$\mathbf{x}_T \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ |
| $\boldsymbol{\epsilon}$ | 训练时采样的标准高斯噪声，$\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$，也是 Noise Predictor 的目标 |
| $\boldsymbol{\epsilon}_\theta$ | Noise Predictor，参数为 $\theta$，输入 noisy image 与 $t$，输出预测的噪声 |
| $\bar{\alpha}_1,\ldots,\bar{\alpha}_T$ | 事先定好的序列，通常由大到小，决定干净图与噪声的混合比例 |
| $\alpha_1,\ldots,\alpha_T$ | 采样公式中使用的另一组事先定好的序列 |
| $\mathbf{z}$ | 采样每一步额外采样的噪声，$t>1$ 时 $\mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$，$t=1$ 时 $\mathbf{z}=\mathbf{0}$ |
| $\sigma_t$ | 采样时加回噪声 $\mathbf{z}$ 前面的系数 |
| $\theta$ | Noise Predictor 的参数 |
| $\nabla_\theta$ | 对参数 $\theta$ 求梯度 |

---

## 12. 公式与数字核对 / 口播勘误

以下公式均已**逐帧对照 PPT 原文**核对：

1. **训练第 2 行**：$\mathbf{x}_0 \sim q(\mathbf{x}_0)$ —— 与 PPT 一致。
2. **训练第 3 行**：$t \sim \text{Uniform}(\{1,\ldots,T\})$ —— 与 PPT 一致。老师举例 $T=1000$，抽到 $968$。
3. **训练第 4 行**：$\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ —— 与 PPT 一致。均值 $0$，每个维度方差 $1$。
4. **训练第 5 行**：$\nabla_\theta \left\| \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_\theta\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\ t\right) \right\|^2$ —— 与 PPT 一致；红框内为 $\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$。
5. **采样第 1 行**：$\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ —— 与 PPT 一致。
6. **采样第 3 行**：$\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t>1$, else $\mathbf{z}=\mathbf{0}$ —— 与 PPT 一致。
7. **采样第 4 行**：$\mathbf{x}_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\left( \mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\, \boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t) \right) + \sigma_t \mathbf{z}$ —— 与 PPT 一致。注意分子是 $1-\alpha_t$（**没有横线**的 $\alpha_t$），分母是 $\sqrt{1-\bar{\alpha}_t}$（**有横线**的 $\bar{\alpha}_t$），外层是 $\dfrac{1}{\sqrt{\alpha_t}}$。

**口播勘误 / 转写说明**：

- 语音识别常把「DDPM」识别成「DDPN」「DDP验」，本文统一写作 **DDPM**。
- 口播「阿尔法 T 霸」「阿法提吧」等指的是 $\bar{\alpha}_t$；「阿法 T」指 $\alpha_t$。
- 约 12:43 处，老师口播「把这个 noise 呢减掉 XT」，按 PPT 图解与公式，实际顺序是 **从 $\mathbf{x}_t$ 中减掉（加权后的）预测噪声**，即 $\mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)$，本文按公式书写。
- 约 12:52 处，老师口播「一减阿尔法 T 除以根号一减阿尔法 T 吧」，对应 PPT 上的 $\dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}$。
- 约 12:00 处，老师口播「sigma P」，对应 PPT 上的 $\sigma_t$。
- 老师提到上次课是「两周前」，个别地方口播成「上周」，均为指代概念课，不影响内容。
- PPT 中噪声图曾因 PowerPoint 显示 bug 变成一串符号（如 $\bar{\alpha}_1,\bar{\alpha}_2,\ldots,\bar{\alpha}_T$），老师说明这些位置本应是噪声图或 noisy image。
