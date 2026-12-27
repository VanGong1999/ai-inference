# 李宏毅 Diffusion Model 系列第 1 讲：浅谈图像生成模型 Diffusion Model 原理

- **视频**：【生成式AI】淺談圖像生成模型 Diffusion Model 原理
- **链接**：https://www.youtube.com/watch?v=azBugJzmz-o
- **时长**：约 13 分 54 秒
- **定位**：Diffusion Model 系列（学习顺序第 1 讲）。本讲只讲**基本概念与整体流程**，不展开公式推导；原论文算法里的“玄机”留到下一讲。
- **说明**：本文为简体中文学习笔记，截图均取自原视频完整画面（源 1280×720，等比放大到 1920×1080，无裁切）。

---

## 目录

1. 开场：本讲讲什么，依据哪篇论文
2. Diffusion Model 是如何运作的：从一张纯噪声图开始
3. 逐步去噪与步骤编号：Reverse Process
4. 米开朗基罗的比喻：雕像本来就在大理石里
5. 同一个 Denoise 模型反复使用，并额外输入步骤编号
6. Denoise 模组内部：Noise Predictor 与“减掉噪声”
7. 为什么预测噪声，而不是直接输出去噪后的图片
8. 如何训练 Noise Predictor：训练需要成对资料
9. Forward Process（Diffusion Process）：人为加噪制造训练资料
10. 训练资料的构造：输入与 ground truth
11. 加入文字：Text-to-Image 需要图文成对资料
12. 训练资料规模：HW6、ImageNet 与 LAION
13. LAION 搜索平台：多语言与名人照片
14. 文字条件的去噪过程
15. Denoise 模组内部如何加入文字
16. 文字条件下的训练
17. DDPM 原论文的完整算法
18. 核心直觉与工程经验
19. 数字与术语核对 / 口播勘误

---

## 1. 开场：本讲讲什么，依据哪篇论文

![课程标题页 Diffusion Model，标注 DDPM 论文](slides/slide_01.webp)

老师开场说明：这堂课**简略介绍 Diffusion Model 的基本概念**。

- **Diffusion Model 有很多不同的变形**。本讲的说明**主要来自最知名的 Denoising Diffusion Probabilistic Model**，也就是大家常说的 **DDPM**。标题页左下角给出了论文名与链接：
  - Denoising Diffusion Probabilistic Models (DDPM)
  - https://arxiv.org/abs/2006.11239
- 老师指出，**目前比较成功的、用 Diffusion Model 做影像生成的系统**，例如 **DALL·E**、**Google 的 Imagen**、**Stable Diffusion**，**基本上都是用差不多的方法**来作为它们的 Diffusion Model。所以理解 DDPM 的基本流程，就能理解这些系统背后的共同骨架。

---

## 2. Diffusion Model 是如何运作的：从一张纯噪声图开始

![Diffusion Model 是如何运作的：先采样一张全是噪声的图片](slides/slide_02.webp)

老师接着问：**Diffusion Model 是怎么运作的？** 他从“它怎么生成一张图片”讲起。

**生成图片的第一步：采样一张全部是噪声的图片。**

- 具体做法是**从 Gaussian Distribution（高斯分布）里采样出一个向量（Vector）**。
- **这个向量的维度（Dimension）与要生成的图片大小一模一样。**
- 例子：假设要生成一张 **$256 \times 256$** 的图片，那么从正态分布（Normal Distribution）采样出来的向量，维度就要有 $256 \times 256$ 那么多（若是彩色图还要乘上通道数，老师这里只按图片大小来讲）。
- 然后把采样到的这个 $256 \times 256$ 的向量**排成一张图片的样子**，就得到幻灯片左边那张彩色噪点图。

> **直觉**：一开始什么内容都没有，只有随机噪声。生成过程就是从这个“随机起点”出发。

---

## 3. 逐步去噪与步骤编号：Reverse Process

![第一步去噪：纯噪声经过 Denoise 后出现猫的轮廓](slides/slide_03.webp)

接下来引入一个 **Denoise 的 Module（去噪模组）**，也叫 **Denoise 的 Network**。老师说稍后会讲这个 Network 内部长什么样。

- 从名字就能知道它的作用：**输入一张全是噪声的图，输出时把噪声滤掉一点**。
- 第一次去噪后，就能看到**一个猫的形状**（轮廓）。
- **再做一次 Denoise，猫的形状就逐渐出来。**
- **Denoise 做得越多，期待最终看到一张清晰的图片。**

![完整的 Reverse Process：Step 1000、Step 999 …… Step 2、Step 1](slides/slide_04.webp)

**Denoise 的次数是事先定好的。** 通常会给每一个去噪步骤一个编号：

- **产生最终图片的那个编号比较小**；
- **一开始从完全是噪声的输入开始做 Denoise 的编号比较大**。

所以幻灯片上从 **Step 1000**、**Step 999** 开始，经过中间省略的步骤，一直到 **Step 2**、**Step 1**，最后输出清晰的雪地里的猫。图中第一行是起点的两步去噪，虚线折返到第二行，表示中间还有很多步，最后两步得到清晰图像。

**这个从噪声到图片的过程，叫做 Reverse Process（反向过程）。**

---

## 4. 米开朗基罗的比喻：雕像本来就在大理石里

![米开朗基罗名言与 Midjourney 生成的雕塑半成品](slides/slide_05.webp)

老师用一个概念上的比喻来说明 Reverse Process。幻灯片引用米开朗基罗的话：

> The sculpture is already complete within the marble block, before I start my work. It is already there, I just have to chisel away the superfluous material. — Michelangelo

意思是：**雕像其实本来就已经在大理石里面，他只是把不要的部分拿掉。**

**Diffusion Model 做的事情是一样的：本来图片就已经在噪声里面，它只是把噪声的部分滤掉，就产生一张图片。**

### 老师的小插曲：用 Midjourney 表现这句话的意境

老师说，他本来想用 **Midjourney** 把这句话的意境呈现出来，后来发现有点困难：

1. 他直接把这句话丢进 Midjourney，结果画出了一些**雕像的半成品**。
2. 他又用 **ChatGPT** 里一个专门把 prompt 改成 Midjourney 能用的 prompt 的“咒语”来生成，结果看起来“不太行”。
3. 后来他决定自己手动输入，输入的句子类似“**有一个大卫像在石头里面**”，但 Midjourney 还是没能理解这个意境，画不出“大卫像在石头里面”的感觉。他原本期待的是一块**有点透明的石头，里面有一个大卫像**。
4. 老师自嘲自己 prompt 的功力很弱；他看 Midjourney 的 Discord，里面大家画出来的图让他叹为观止，觉得每个人都是“咏唱大师”，而自己的“咏唱技巧”还不纯熟，没办法把心中想表达的意境画出来。

幻灯片下方就是这些 Midjourney 生成的图片：左边和中间是正在从石块中被雕出来的抽象或人物雕塑，右边是完成的古典雕像与大卫像风格的作品，底部标注 “Powered by Midjourney”。

---

## 5. 同一个 Denoise 模型反复使用，并额外输入步骤编号

![同一个 Denoise 模型在 Step 1000 和 Step 1 分别额外输入 1000 和 1](slides/slide_06.webp)

老师提出问题：**从图上看，这些 Denoise 的 Model 是不是同一个？是不是同一个 Denoise Model 反复用很多次？**

**答案是：是的，这里是把同一个 Denoise Model 反复使用。**

但问题在于，**每一步输入的图片差异非常大**：

- 在开始时，输入的是**纯噪声**；
- 在快结束时，输入的**噪声非常小，已经非常接近完整的图**。

所以如果是同一个模型，**它不一定能真的做得很好**。

**解决办法：Denoise Model 除了吃要被去噪的那张图片以外，还会多吃一个输入，这个输入代表现在噪声的严重程度。**

- **1000 代表刚开始 Denoise 的时候**，这时噪声很严重；
- **1 代表 Denoise 快结束了，是最后一步 Denoise**，这时噪声显然很小。

Denoise Model 就可以**根据当前处于第几个 Step 的信息，做出不同的回应**。

**结论：确实只用一个 Denoise Model，但这个模型会吃一个额外的数字，告诉它现在是在去噪的哪一个 Step。** 幻灯片下方左边展示：纯噪声图 + 数字 **1000** 输入 Denoise，输出带猫轮廓的噪声图；右边展示：接近清晰的猫图 + 数字 **1** 输入同一个 Denoise，输出更清晰的猫图。

---

## 6. Denoise 模组内部：Noise Predictor 与“减掉噪声”

![Denoise 模组内部完全展开：Noise Predictor 预测噪声，再从输入图片中减去](slides/slide_07.webp)

老师接着讲 **Denoise Model 内部实际做的事情**。

**Denoise 模组里面实际上有一个 Noise Predictor（噪声预测器）。**

- Noise Predictor 做的事情，是**预测这张图片里面的噪声长什么样子**。
- 它的输入有两个：
  1. **要被去噪的图片**；
  2. **噪声现在的严重程度**，也就是**当前进行到去噪第几个步骤的代号**（图中是 **999**）。
- 输出是**一张噪声图**，也就是它预测的“这张图片里的噪声应该长什么样”。

然后，**把预测出来的噪声，从要被去噪的输入图片中减掉**，就得到去噪以后的结果。图中上方的输入图片沿着一条线向右走，在圆圈 “−” 处减去下方 Noise Predictor 输出的噪声图，右边输出噪声更少、猫更清楚的图片。

用式子表示这个直觉（老师没有写公式，这里按图示整理）：

$$
\text{Denoise 的输出} = \text{输入的带噪图片} - \text{Noise Predictor 预测的噪声}
$$

**所以 Denoise Model 并不是“输入一张有噪声的图片，直接输出去噪后的图片”。它其实是先产生输入图片中的噪声，再把噪声从输入图片中扣掉，从而达到去噪的效果。**

---

## 7. 为什么预测噪声，而不是直接输出去噪后的图片

老师提出一个自然的疑问：**为什么要这么麻烦？为什么不直接训练一个 End-to-End 的 Model，输入要被去噪的图片，输出直接就是去噪的结果？**

- **可以这么做。** 老师说他在文献上也看过有人这么做。
- 不过**现在多数的论文还是选择训练一个 Noise Predictor**。

**原因：产生一张图片，和产生噪声，难度是不一样的。**

- 如果 Denoise Model 能产生一只有噪声的猫，那几乎就等于说它**已经会画一只猫了**。
- 所以“产生一张带噪声的猫”和“产生一张图片里面的噪声”，难度不同。
- **直接训练一个 Noise Predictor 可能比较简单**；训练一个 End-to-End 的 Model 直接产生去噪结果**比较困难**。

---

## 8. 如何训练 Noise Predictor：训练需要成对资料

![如何训练 Noise Predictor：输出应该是噪声，但 ground truth 是问号](slides/slide_08.webp)

接下来的问题是：**怎么训练这个 Noise Predictor？**

老师先回顾：

- Denoise Model 的输入是一张 **Noisy Image** 和一个 **Step ID**（当前去噪步骤的编号），输出是去噪的结果（幻灯片上半部分）。
- 但 Denoise Model 里面其实是一个 **Noise Predictor**：它吃这张图片和一个 ID，产生**预测出来的噪声**（幻灯片下半部分）。

**问题在于：要让网络产生预测的噪声，就必须有 ground truth。**

- 训练 Network 时，**需要 Pair Data（成对资料）才能训练**。
- 需要告诉 Noise Predictor：**这张图片里面的噪声长什么样子**，它才能学会把噪声输出出来。
- 幻灯片上 Noise Predictor 的输出是 “?????”，右边虽然画着一张噪声图并标为 **Ground truth**，但这个 ground truth 从哪里来，还是未知的。

**那么，怎么制造出这样的资料呢？**

---

## 9. Forward Process（Diffusion Process）：人为加噪制造训练资料

![Forward Process / Diffusion Process：对猫和人像逐步加噪](slides/slide_09.webp)

**Noise Predictor 的训练资料是我们人为创造出来的。**

创造方法：

1. **从 Database 里拿出一张图片**；
2. **自己往里面加噪声**：从 Gaussian Distribution 里随机采样一组噪声加上去，得到**有点 Noise 的 Image**；
3. **再采样一次噪声加上去**，得到**更 Noisy 的 Image**，以此类推；
4. 最后**整张图片就看不出原来是什么东西**。

**把手上所有的照片都做这样的处理。**

**这个加噪声的过程叫做 Forward Process（前向过程），又叫做 Diffusion Process（扩散过程）。**

幻灯片展示了两个例子：

- 上排是雪地里的猫：从清晰的猫开始，加一次随机噪声（Step 1）、再加一次（Step 2），……，到 Step 1000 时几乎只剩噪声。
- 下排是一张人物照片：同样逐步加噪，到最后变成一片灰色噪声。右下角标注 **Forward Process (Diffusion Process)**。

注意编号方向：**Forward Process 的编号从小到大（Step 1 → Step 1000），图片越来越噪；Reverse Process 的编号从大到小（Step 1000 → Step 1），图片越来越清晰。**

---

## 10. 训练资料的构造：输入与 ground truth

![训练资料构造：加噪后的图片与 Step 2 是输入，加入的噪声是 ground truth](slides/slide_10.webp)

**做完 Diffusion Process 以后，就有了 Noise Predictor 的训练资料。**

对 Noise Predictor 来说，它的训练资料是这样对应的：

| 角色 | 内容 |
|---|---|
| **输入 1** | **加完噪声的图片** |
| **输入 2** | **现在是第几次加噪声**（Step ID） |
| **ground truth（应该预测的输出）** | **这一步加入的噪声** |

幻灯片用颜色标出：第 2 次加噪后的猫图用蓝框标为 **input**；“Step 2”用蓝框标为 **input**；第 2 步加入的那张随机噪声图用红框标为 **ground truth**。下方展示：把这张加噪后的猫图和数字 **2** 输入 Noise Predictor，它的输出应该接近右边那张噪声图。

老师的说法是：告诉 Noise Predictor，“看到这张图，看到第二个 Step，输入 2 这个数字，你要输出的 ground truth 就是长这个样子的 Noise”。

**接下来就跟训练一般的 Network 一样，训练下去就结束了。**

> **关键点**：因为噪声是我们自己加进去的，所以**我们知道每一步加了什么噪声**，ground truth 是免费得到的。这就是 Diffusion Model 能用普通的监督学习训练起来的原因。

---

## 11. 加入文字：Text-to-Image 需要图文成对资料

![Text-to-Image：输入 A cat in the snow，输出雪地里的猫](slides/slide_11.webp)

老师转折：**我们要的不只是生成图片而已。** 刚才讲的好像只是从噪声里生成图片，**还没有把文字考虑进来**。

在讲怎么把文字考虑进来之前，老师先说明一件事：

**如果要训练一个吃文字、产生图片的影像生成模型，仍然需要成对的资料，也就是图片和文字成对的资料。**

幻灯片标题为 **Text-to-Image**，图示为：文字 **“A cat in the snow”** 输入 **Text-to-Image Generator**，输出雪地里的猫。左下角给出 LAION 的链接：https://laion.ai/blog/laion-5b/

---

## 12. 训练资料规模：HW6、ImageNet 与 LAION

![资料规模对比：HW6 70k、ImageNet 1M、LAION 5.85B](slides/slide_12.webp)

**需要多少成对的资料呢？** 老师用圆圈大小来代表图片数量：

| 资料集 | 图片数量 | 说明 |
|---|---|---|
| **课程作业 6（HW6）** | **7 万张（70k）** | 作业并没有要求从文字生成图片，只是直接生成图片；7 万张当然非常少 |
| **ImageNet** | **100 万张（1M）** | 每张图片有一个**类别标记**，不是图片描述（不是像 “A cat in the snow” 这样的描述），只是每张图有一个标记 |
| **LAION** | **58.5 亿张（5.85 Billion）** | 网上看到的很厉害的模型，如 **Midjourney、Stable Diffusion、DALL·E**，资料往往来自 LAION |

幻灯片上用彩色圆圈表示规模：HW6 是一个很小的点，ImageNet 是一个小圆，而 **LAION 的圆大到只露出右下角的一大片蓝色弧形**。

老师说：**ImageNet 你可能以为已经很大了，但 LAION 有这么多图片，所以难怪这些模型可以产生这么好的结果。**

---

## 13. LAION 搜索平台：多语言与名人照片

![LAION 搜索 Demo：搜索 french cat 得到的结果，包含中文说明的图片](slides/slide_13.webp)

**LAION 有一个搜索 Demo 平台**，可以进去看看里面有什么样的图片。老师说里面**真的什么都有**。

- 幻灯片右侧是 LAION 的搜索界面，搜索框里是 **“french cat”**，下面是检索到的猫的图片，其中有戴帽子、围围巾的猫等。
- 例如猫的图片，**不只是猫的图片和英文文字的对应，还有和中文的对应，以及和日文的对应**。截图右下角就能看到一张带中文说明的图片。
- 这就解释了：**为什么这些影像生成模型不只看得懂英文，中文八成也看得懂**——因为训练资料里也有中文和其他语言。

老师还建议大家可以试试看**能不能在里面找到自己的照片**。他自己试了一下，找不到自己的照片。但**很多名人的照片，比如特朗普（川普），随便一找就一大堆**。所以不用意外为什么 Midjourney 画得出特朗普——**因为它就是知道特朗普长什么样子**。

**以上就是需要准备的训练资料。**

---

## 14. 文字条件的去噪过程

![文字条件的 Reverse Process：每个 Denoise 都额外输入 A cat in the snow](slides/slide_14.webp)

有了文字和影像成对的资料以后，先看**去噪的时候怎么做**。

**做法非常简单：把文字加到 Denoise 模组里就结束了。**

- 现在 Denoise 模组**不是只看输入的图片来做去噪**，而是**根据输入的图片，加上一段文字叙述，去把噪声拿掉**。
- 所以**在每一个 Step，Denoise 模组都会有一个额外的输入**，这个额外输入就是**希望它根据这段文字叙述生成什么样的图片**。

幻灯片中，从纯噪声开始，每一步的 Denoise 上方都输入 **“A cat in the snow”**，逐步得到轮廓、带噪的猫，最后得到雪地里清晰的猫。

---

## 15. Denoise 模组内部如何加入文字

![文字条件的 Denoise 模组内部：Noise Predictor 额外接收 A cat in the snow](slides/slide_15.webp)

**Denoise Module 里面的 Noise Predictor 要怎么改？**

**直接把这段文字给 Noise Predictor 就结束了。** 也就是让 Noise Predictor **多一个额外的输入，也就是这段文字**。

幻灯片展示：带噪的猫图和步骤编号 **999** 之外，**“A cat in the snow”** 也作为第三个输入进入 Noise Predictor；Noise Predictor 输出预测的噪声，再从输入图片中减去，得到去噪结果。整体结构和第 6 节完全一样，只是多了文字输入。

---

## 16. 文字条件下的训练

![文字条件的训练：原图带有文字 A cat in the snow，Noise Predictor 接收图片、文字和步骤 2](slides/slide_16.webp)

**训练的部分要怎么改？**

- 现在**每一张图片都有一段文字**（幻灯片左上角原图上方标出 **“A cat in the snow”**，并标注为 input）。
- 先把这张图片做完 **Diffusion Process**（逐步加噪）。
- 训练时，不只给 Noise Predictor **加入噪声后的图片**和**当前 Step 的 ID**，**还要多给一个文字输入**。
- **Noise Predictor 会根据这三样东西，产生适当的噪声**，也就是**要去掉的噪声**。

幻灯片下方：加噪后的猫图、文字 “A cat in the snow”、数字 **2** 一起输入 Noise Predictor，输出与第 2 步加入的噪声（红框 ground truth）比较。

---

## 17. DDPM 原论文的完整算法

![DDPM 原论文算法：Algorithm 1 Training 与 Algorithm 2 Sampling](slides/slide_17.webp)

老师说：**这就是 DDPM 完整的算法，直接从原始论文里截出来的，就这样，没有更多东西了。** 但是**这两个 Algorithm 里其实还暗藏一些玄机，留到下次再讲**。

下面把幻灯片上的两个算法完整写成公式，便于对照本讲内容理解。

### Algorithm 1 Training（训练）

1. **repeat**
2. $\mathbf{x}_0 \sim q(\mathbf{x}_0)$
3. $t \sim \mathrm{Uniform}(\{1,\ldots,T\})$
4. $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
5. Take gradient descent step on
$$
\nabla_{\theta}\left\lVert \boldsymbol{\epsilon} - \boldsymbol{\epsilon}_{\theta}\!\left(\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon},\, t\right)\right\rVert^{2}
$$
6. **until** converged

**与本讲内容的对应：**

- 第 2 行：从资料分布 $q(\mathbf{x}_0)$ 中取一张真实图片 $\mathbf{x}_0$，对应第 9 节“从 Database 里拿一张图片”。
- 第 3 行：随机抽一个步骤 $t$，对应训练时告诉模型“现在是第几步”。
- 第 4 行：从标准正态分布采样噪声 $\boldsymbol{\epsilon}$，对应“从 Gaussian Distribution 里随机采样一组噪声”。
- 第 5 行括号里的 $\sqrt{\bar{\alpha}_t}\,\mathbf{x}_0 + \sqrt{1-\bar{\alpha}_t}\,\boldsymbol{\epsilon}$ 就是**加噪后的图片**；网络 $\boldsymbol{\epsilon}_{\theta}$ 接收这张加噪图片和 $t$，输出预测的噪声；损失是**预测噪声与真实加入噪声 $\boldsymbol{\epsilon}$ 之间的平方误差**。这正是第 10 节讲的训练资料构造。

### Algorithm 2 Sampling（采样 / 生成）

1. $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
2. **for** $t = T, \ldots, 1$ **do**
3. $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ if $t > 1$, else $\mathbf{z} = \mathbf{0}$
4. $$
\mathbf{x}_{t-1} = \frac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t, t)\right) + \sigma_t \mathbf{z}
$$
5. **end for**
6. **return** $\mathbf{x}_0$

**与本讲内容的对应：**

- 第 1 行：从标准正态分布采样 $\mathbf{x}_T$，对应第 2 节“采样一张全是噪声的图片”。
- 第 2 行：$t$ 从 $T$ 递减到 1，对应第 3 节“从 Step 1000 一直到 Step 1”的 Reverse Process。
- 第 4 行：括号里是“当前图片 $\mathbf{x}_t$ 减去一个按系数缩放的预测噪声 $\boldsymbol{\epsilon}_{\theta}(\mathbf{x}_t,t)$”，对应第 6 节“预测噪声再减掉”；另外还加上 $\sigma_t \mathbf{z}$ 这一项随机噪声，而当 $t=1$ 时 $\mathbf{z}=\mathbf{0}$，最后一步不再加噪声。
- 第 6 行：返回 $\mathbf{x}_0$，即最终生成的图片。

这些系数 $\alpha_t$、$\bar{\alpha}_t$、$\sigma_t$ 的含义，老师在本讲没有展开，并说明下一讲再讲。

---

## 18. 核心直觉与工程经验

- **生成 = 从纯噪声出发，反复去噪。** 起点是从高斯分布采样、维度与目标图片一致的随机向量；终点是清晰图片。这个方向叫 **Reverse Process**。
- **一个模型走完全部步骤。** 所有去噪步骤共用**同一个 Denoise Model**，靠额外输入的 **Step ID** 区分“现在噪声有多严重”，让模型在纯噪声阶段和接近完成阶段做出不同处理。
- **去噪的实现方式是“预测噪声再减掉”。** Denoise 模组内部是 **Noise Predictor**，输出噪声图，再从输入图片中减去。直接端到端输出去噪图片也可以，但**预测噪声通常更容易**，因为能画出带噪的猫几乎等于已经会画猫。
- **训练资料是自己造的。** 真实图片没有“里面的噪声”这种标注，于是通过 **Forward Process / Diffusion Process** 人为逐步加噪；**加噪后的图片 + 步骤编号**作为输入，**这一步加入的噪声**作为 ground truth。因为噪声是自己加的，标注是免费的。
- **Forward 与 Reverse 的编号方向相反。** 加噪从 Step 1 到 Step 1000，越来越噪；去噪从 Step 1000 到 Step 1，越来越清晰。
- **文字生成图片仍然需要成对资料，而且规模极大。** 课程作业 6 只有 7 万张图；ImageNet 有 100 万张，但只有类别标签；LAION 有 58.5 亿张图文对，是 Midjourney、Stable Diffusion、DALL·E 等模型常用的资料来源。
- **多语言能力来自资料。** LAION 中同一类图片有英文、中文、日文等多种文字对应，所以模型往往也能理解中文。名人照片在资料中大量存在，所以模型能画出名人。
- **加入文字条件的改动很小。** 生成时每个去噪步骤把文字作为额外输入给 Denoise 模组，也就是给内部的 Noise Predictor；训练时给 Noise Predictor 三个输入：**加噪图片、文字、Step ID**。
- **Prompt 本身是一门技术。** 老师用 Midjourney 尝试表现“雕像本来就在石头里”的意境，多次尝试都不理想，说明文字生成图片的效果也取决于 prompt 的写法。

---

## 19. 数字与术语核对 / 口播勘误

| 项目 | 视频 / 字幕中的情况 | 核对结果 |
|---|---|---|
| 步骤编号 | 字幕在 02:14 写作“从1999一直排到2,排到1” | **幻灯片明确是 Step 1000、Step 999 …… Step 2、Step 1**，应为“从 1000 一直排到 2，排到 1”。字幕识别错误 |
| DDPM | 字幕写作 Denoising Diffusion Probabilistic Model | 论文标题为 **Denoising Diffusion Probabilistic Models**，缩写 DDPM，正确 |
| DALL·E | 字幕写作 “DALY”“Dali” | 应为 **DALL·E** |
| Imagen | 字幕写作 “ImageN” | 应为 Google 的 **Imagen** |
| Midjourney | 字幕写作 “Meet Journey”“Mijohnny” | 应为 **Midjourney** |
| ChatGPT | 字幕写作 “ChangeBT” | 应为 **ChatGPT** |
| prompt | 字幕写作 “Pump” | 应为 **prompt** |
| ground truth | 字幕写作 “光Truth”“光学”“光处” | 应为 **ground truth** |
| 训练 | 字幕写作 “Tread下去” | 应为 **train 下去** |
| LAION | 字幕写作 “Lion” | 应为 **LAION**；LAION-5B 为 58.5 亿张，与幻灯片 “5.85B” 一致 |
| “Quantum” | 字幕在 13:30 写作“产生这个Quantum” | 结合上下文，应为“产生这个 ground truth”或类似表述，指要去掉的噪声 |
| 图片尺寸例子 | $256 \times 256$ | 与口播一致 |
| 作业 6 资料量 | 7 万张 | 与幻灯片 “HW6 70k” 一致 |
| ImageNet 资料量 | 100 万张 | 与幻灯片 “1M” 一致 |
| 步骤数 | 1000 步 | 与幻灯片 Step 1000 一致；DDPM 论文中 $T=1000$ |
