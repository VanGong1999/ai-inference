# 第 2 章 神经网络分类（Neural Network Classification）

> 时间范围：`[8:40:30]` – `[14:14:02]`  
> 对应课程材料：https://www.learnpytorch.io/02_pytorch_neural_network_classification/  
> 对应笔记本：`02_pytorch_classification.ipynb`

上一章是 **回归（regression）：预测一个数**。这一章是 **分类（classification）：预测一个「东西」（类别）**。把这两类问题合在一起，就覆盖了机器学习里最大的两类任务。

---

## 分类问题是什么 `[8:40:30]` – `[8:50:21]`

![课堂课件：分类问题是什么](../slides/02_08-41-31.webp)

*课堂课件截图，时间戳 `[8:41:31]`。对应讲解：「分类问题是什么」。*

求助方式和以前一样：跟着写代码；**If in doubt, run the code**；读 docstring（Mac：Shift + Command + Space；Windows 可能是 Control）；把报错贴进 Google（Stack Overflow、PyTorch 文档）；再不行到课程仓库 Discussions 提问，写上 **视频编号和时间戳**。本笔记本基于书版第 2 章，材料都在 `mrdbourke/pytorch-deep-learning`。他强调第一要务仍是：**跟着写，自己写。**

### 三种常见分类 `[8:43:12]`

![课堂代码或演示界面：三种常见分类](../slides/02_08-47-12.webp)

*课堂代码或演示界面截图，时间戳 `[8:47:12]`。对应讲解：「三种常见分类」。*

你会在日常生活里经常碰到由机器学习驱动的分类（不一定是神经网络）。

**1. 二分类（binary classification）**：只能是「这个或那个」。例如邮件是不是垃圾邮件。他举了一个写给 `daniel@mrdbourke.com`（这是他的真实邮箱）的夸张「汇款」垃圾邮件——虽然金额很大，但拼写很差，邮件服务把它判成垃圾邮件。可以编码成 **0 或 1**。再如：狗还是猫。他准备了自己两只狗（一只叫 **Seven**，一只叫 **Bella**）和他们救助的一只还没起名的猫的照片：若用大约 1 万张狗照片和 1 万张猫照片训练，再拿网上的随机图问「狗还是猫」，就是二分类。

**2. 多分类（multiclass classification）**：类别 **多于两个**。例如相册里搜「这张是寿司、牛排还是披萨」——三类。也可以是 10 种、100 种、1000 种食物。著名的计算机视觉数据集 **ImageNet 1K** 有 **1000** 个物体类别，就是多分类。若在狗 / 猫模型里再加入鸡的照片，问题就变成多分类。

**3. 多标签分类（multi-label classification）**：他刚入门时经常把这个和多分类搞混。

- 多分类：有多个类别，但 **每个样本只赋一个标签**（这张图是寿司，那张是牛排）。
- 多标签：每个样本可以有 **多个标签**。例如给一篇维基百科文章打标签：Deep learning 那一页的类别可能同时有 deep learning、artificial neural networks、artificial intelligence、emerging technologies 等好几个。模型读完全文后，给出最相关的若干类别。

这几种已经能带你在分类领域走相当远。

### 本章会覆盖什么 `[8:48:36]`

架构；分类模型的输入 / 输出形状（特征和标签——模型喜欢数值输入，常常是形状随数据而变的张量）；创建可查看、拟合、预测的自定义数据；建模步骤（和上一章相近，但分类略有不同）；分类用的损失和优化器；训练 / 测试循环；保存和加载；**非线性（non-linearity）** 的力量（直线是 linear，弯的就是 nonlinear）；以及分类评估方法。他还是那句：既是厨师、化学家、艺术家，也是科学——他本人更喜欢当厨师，因为要「烹」很多代码。下一节先看分类的输入和输出。

---

## 分类的输入和输出长什么样 `[8:50:21]` – `[8:59:38]`

假设要做一款叫 **Food Vision** 的应用：看照片里是什么食物。流程仍是：输入 → 某种机器学习算法 → 输出。输入要把图像变成数值表示；算法可以是已有的（迁移学习后面会讲），也可以用 PyTorch 自己建；输出要变成「寿司 / 牛排 / 披萨」这种人能懂的标签。这里先做 **单标签多分类**。

### 怎样把照片变成数字 `[8:51:32]`

一种常见做法：应用里每张拍照自动裁成正方形，宽和高都是 **224**——这是计算机视觉里很常见的尺寸。再加一个 **C：颜色通道（color channels）**，通常是红、绿、蓝（RGB），每个像素在三个通道上各有数值。这就是图像的一种数值编码。把像素送进算法，算法在这些数字里找模式。

### 输出是预测概率，不是「绝对就是披萨」 `[8:53:03]`

![课堂课件：输出是预测概率，不是「绝对就是披萨」](../slides/02_08-53-37.webp)

*课堂课件截图，时间戳 `[8:53:37]`。对应讲解：「输出是预测概率，不是「绝对就是披萨」 ``」。*

机器学习模型的输出 **往往不是离散的「它一定是披萨」**，而是 **0 到 1 之间的预测概率（prediction probabilities）**：越接近 1，模型越有把握；越接近 0，越不认为是那个类。例如对一张披萨图，寿司和牛排的概率很低，披萨很高。也可能判错；通过调整算法和数据、再训练，可以改进预测——这就是机器学习的基本想法。最后再写代码，把这些概率转成「寿司」这种标签。可以不断循环：找出错的样本、加图、再训练、把应用做得更好。

### 张量形状、通道顺序和 batch size `[8:54:51]`

以图像分类为例，一张图可能表示成类似：

- **`[batch_size, color_channels, width, height]`**
- 宽高也可以是 300×300 等，由你决定。
- **batch size** 那一维有时先写成 `None`（空着），训练时 PyTorch 会在幕后填上。
- 颜色通道是 3，宽 224，高 224。

领域里对维度顺序有过争论：有人用 **高、宽、通道（HWC）**，宽高通常挨在一起；通道有时在 batch 之后（最前），有时在最后。**PyTorch 目前的默认是通道在前：color channels, width, height（CHW）。** 张量很灵活，你可以写代码改顺序。

一个非常常见的 batch size 是 **32**，形状就像 `[32, 3, 224, 224]`。他引用 **Yann LeCun** 的一条推文（大意）：用太大的 mini-batch 对健康不好，更重要的是对测试误差不好；朋友之间别用大于 32 的 mini-batch。这是一条比较老的推文，录课时是 **2022 年**，现在也有人用比 32 大得多的 batch，但 **32 对很多问题仍然相当好用。** 为什么要分批？因为计算机没有无限算力，理想中一次看几千张图并不现实。另外，**8 的倍数往往比较高效。** batch size 为 32 表示算法一次看 32 张图。

输出形状取决于类别数：寿司 / 牛排 / 披萨是 **3**；若只判断猫或狗，图像编码可以相同，输出形状可能是 **2**，二分类时也可以是 **1**。形状随问题而变，不必现在全部搞懂，后面会动手。请记住：**输入要做成数值表示，这个原则不变；输出常常是各类别的预测概率。** `[8:58:56]`

![课堂课件：张量形状、通道顺序和 batch size](../slides/02_08-59-17.webp)

*课堂课件截图，时间戳 `[8:59:17]`。对应讲解：「张量形状、通道顺序和 batch size」。*

---

## 分类神经网络的典型架构 `[8:59:38]` – `[9:06:19]`

![课堂代码或演示界面：分类神经网络的典型架构](../slides/02_09-00-47.webp)

*课堂代码或演示界面截图，时间戳 `[9:00:47]`。对应讲解：「分类神经网络的典型架构」。*

输入应是数值表示，输出常常是预测概率。下面这张表来自书版第 2 章（也是屏幕上的架构表），比较了二分类和多分类。很多是超参数，因为由我们决定。名字先混个脸，用到再细讲。

| 项目 | 二分类 | 多分类 | 说明 |
| --- | --- | --- | --- |
| **输入层形状（`in_features`）** | 等于特征个数 | 同左 | 例如预测是否有心脏病，可能有 5 个输入：年龄（他举例 28）、性别、身高（他说 180 cm，其实更接近 177）、体重（大约 75 kg，看吃了多少）、是否吸烟（0/1）。性别也可编成 0=男、1=女。做图像时，`in_features` 也可以是 **3**（颜色通道）。可多可少，很灵活 |
| **隐藏层** | 若干层，如 `nn.Linear`、`nn.ReLU`、`nn.Linear`…… | 同左 | PyTorch 里一层的写法往往是 **`nn.某层`**。`torch.nn` 里几乎都是某种层。隐藏层想要多少都可以。**ResNet** 一类架构有的有 50 层；他展示过 34 层版本，还有 **ResNet-152（152 层）**。现在还不到那一步，但工具在往那边走 |
| **每层神经元数（`out_features`）** | 例如 100 | 同左 | 每个神经元里是某种数学运算；PyTorch 会在幕后帮你创建这些「小圆圈」 |
| **输出层形状** | 通常 **1**（一类或另一类） | **一类一个**，例如食物 / 人 / 狗共 3 个 | |
| **隐藏层激活** | 常用 **ReLU（rectified linear unit，修正线性单元）**，也可以是其它 | 同左 | PyTorch 有很多 **非线性激活**。直线我们已经见过；非线性将是分类问题里的一种「超能力」，后面会讲 |
| **输出激活** | 一般用 **Sigmoid** | 一般用 **Softmax** | 用到再细讲 |
| **损失函数** | **二元交叉熵（binary cross entropy）** | **交叉熵（cross entropy）** | 损失衡量预测相对理想输出有多错。名字里的 binary 对上二分类 |
| **优化器** | **SGD** 或 **Adam** 等 | 同左 | 都在 `torch.optim`，还有更多选择 |

他还展示了用 **`nn.Sequential`** 串起来的例子（sequential 就是按顺序走每一步）。若输出特征是 3（食物 / 人 / 狗，或寿司 / 牛排 / 披萨），就是多分类：每个类别一个预测概率。文字和幻灯片到此够了，下一节去 Colab 写代码。`[9:06:07]`

![课堂课件：分类神经网络的典型架构](../slides/02_09-06-13.webp)

*课堂课件截图，时间戳 `[9:06:13]`。对应讲解：「分类神经网络的典型架构」。*

---


## 用 `make_circles` 做一份玩具分类数据 `[9:06:19]` – `[9:18:47]`

理论够了，去 https://colab.research.google.com/ 新建笔记本，标题类似 **02 neural network classification with pytorch**（视频笔记本带 `_video` 后缀，代码会进仓库的 `video_notebooks`；带漂亮图片的参考笔记本在主目录）。开头 Markdown 写上：分类是预测某物是这个还是那个，选项也可以有多个（垃圾邮件、狗/猫、披萨/寿司/牛排）。链到书版、GitHub 资源和 Discussions。

工作流第一步仍是 **数据**：没有数据，就无法让算法学习模式。现在先自己造一份自定义数据，把概念走通；以后你也可以用已有数据。

### 用 scikit-learn 生成两个圆环 `[9:09:29]`

![课堂代码或演示界面：用 scikit-learn 生成两个圆环](../slides/02_09-10-08.webp)

*课堂代码或演示界面截图，时间戳 `[9:10:08]`。对应讲解：「用 scikit-learn 生成两个圆环」。*

Colab 已预装 **scikit-learn（sklearn）**：非常流行的机器学习库。PyTorch 主要面向深度学习，sklearn 覆盖机器学习周边的很多事。

```python
from sklearn.datasets import make_circles

n_samples = 1000
X, y = make_circles(
    n_samples,
    noise=0.03,       # 加一点随机性；他觉得 0.03 对本例比较合适，你可以调大
    random_state=42,  # 相当于随机种子，给随机性「调味」
)
```

`len(X)`、`len(y)` 都是 1000。大写 X 是特征矩阵，y 是标签。看前 5 个样本：数据已经是数值（这也是自己造数据的好处；非数值数据如何变成数字后面再讲）。每个样本有 **两个 X 特征，对应一个 y 标签**。看全部 y，只有 **0 和 1**，所以是 **二分类**；若出现 0、1、2，就是多分类。

### 用表格和散点图探索 `[9:13:05]`

![课堂代码或演示界面：用表格和散点图探索](../slides/02_09-17-08.webp)

*课堂代码或演示界面截图，时间戳 `[9:17:08]`。对应讲解：「用表格和散点图探索」。*

没有唯一「正确」的探索方式。他喜欢多种可视化，大数据（图像、文本，甚至上千万样本）也可以看随机样本。用 pandas 做成表：

```python
import pandas as pd
circles = pd.DataFrame({"X1": X[:, 0], "X2": X[:, 1], "label": y})
circles.head(10)
```

光看数字，他看不出模式（你或许能，他不能）。于是 **visualize, visualize, visualize**：

```python
import matplotlib.pyplot as plt
plt.scatter(x=X[:, 0], y=X[:, 1], c=y, cmap=plt.cm.RdYlBu)  # 红-黄-蓝，他喜欢的配色之一
```

画面上是两个圆环。任务是：**给定坐标 (X1, X2)，预测是蓝点还是红点，把两个圆分开。** 这是二分类。

这份数据常被称为 **玩具数据集（toy dataset）**：足够小，方便实验，又足够大，能练习分类的基本功。本笔记本的目标正是练基本功。数据来自 sklearn；sklearn 还有一个「玩具盒」里的其它分类数据集，值得看看。sklearn 和 PyTorch、matplotlib、pandas 在机器学习世界里经常配合使用。

思考题：这个问题的输入 / 输出形状是什么？该怎么划分训练 / 测试？下一节一起做。`[9:18:17]`

---

## 查看形状、变成张量，并用 `train_test_split` 划分 `[9:18:47]` – `[9:30:53]`

![课堂代码或演示界面：查看形状、变成张量，并用 `train_test_split` 划分](../slides/02_09-22-09.webp)

*课堂代码或演示界面截图，时间戳 `[9:22:09]`。对应讲解：「查看形状、变成张量，并用 `train_test_split` 划分」。*

数据还要变成张量。之所以反复看输入 / 输出形状，是因为机器学习大量和张量打交道，**层与层之间、输出层形状对不上，是最常见的报错来源之一。** 先熟悉你的数据：想要的输入形状和输出形状分别是什么。

```python
X.shape, y.shape
# make_circles 给出的是 NumPy 数组：1000 个样本，X 有 2 个特征，y 是标量（没有特征那一维）
# 两个 X 特征对应一个 y 标签。特征个数很灵活：也可以是 128、10……
```

看一个样本：两个 X 数字（他读出过类似 0.754... 和 0.231... 这类值，请以屏幕为准）对应标签 1；X 的形状是 `(2,)`，y 作为标量几乎没有形状。用他的话说：**用 X 的两个特征，去预测 y 的一个数。**

### 转成 PyTorch 默认的 `float32` `[9:22:47]`

无论是玩具数据还是真实数据，**变成张量 + 划分训练 / 测试** 这两步几乎总会用到。需要 **PyTorch ≥ 1.10**（他是 1.10+cu111；更新版本一般也能跑）。

```python
import torch

X = torch.from_numpy(X).type(torch.float)  # torch.float 是 float32 的别名
y = torch.from_numpy(y).type(torch.float)
```

NumPy 默认常常是 **float64**，PyTorch 默认是 **float32**。若不转换，张量会带着 float64，**后面可能报错**。转换后检查前 5 个值、`dtype` 和 `type(X)`，应是 `torch.Tensor`、`float32`。

### 随机划分：`sklearn.model_selection.train_test_split` `[9:25:33]`

![课堂代码或演示界面：随机划分：`sklearn.model_selection.train_test_split`](../slides/02_09-27-04.webp)

*课堂代码或演示界面截图，时间戳 `[9:27:04]`。对应讲解：「随机划分：`sklearn.model_selection.train_test_split`」。*

![课堂代码或演示界面：随机划分：`sklearn.model_selection.train_test_split`](../slides/02_09-29-09.webp)

*课堂代码或演示界面截图，时间戳 `[9:29:09]`。对应讲解：「随机划分：`sklearn.model_selection.train_test_split`」。*

这些点散落各处，适合 **随机划分**。sklearn 正好有这个函数（Colab 自动补全有时会帮倒忙）。返回顺序要想一会儿才能记熟，用多了就记住了：**先特征后标签，先训练后测试。**

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,      # 20% 测试，80% 训练。0.5 是对半分，通常较少见
    random_state=42,    # 相当于随机种子
)
```

`random_state` 很像 `torch.manual_seed`，但 **`torch.manual_seed` 只影响 PyTorch 代码，不影响 sklearn。** 要让你的划分和视频里一样，需要给 sklearn 单独设种子。1000 个样本的 20% 是 200，80% 是 800。自己造数据的好处是：总数改成 10000 或 100 都可以。

数据已就绪、已是张量、已划分。下一步：建或选模型。`[9:30:32]`

---


## 建模前的步骤与设备无关代码 `[9:30:53]` – `[9:35:22]`

800 个训练样本用来学红/蓝圆的模式，200 个测试样本用来评估这些模式。Colab 若断开，可用 **Runtime → Run before** 重跑当前格之前的所有格子（现在计算量还不大）。

第 2 步：建一个能给蓝点和红点分类的模型。要做的事上一章都见过：

1. 写好 **与设备无关的代码**，有加速器（GPU）就用；
2. 通过 **子类化 `nn.Module`** 构造模型（几乎所有 PyTorch 模型都这样）；
3. 定义损失和优化器；
4. 创建训练 / 测试循环（循环可能放到后面一节，这里先聚焦建模）。

这些对应工作流里的：建或选适合问题的模型（也可以是预训练）、选损失和优化器、写训练循环。

```python
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
# 没有 GPU 时默认 CPU
```

他还没开 GPU 的话，可 **Runtime → Change runtime type → GPU**。改完会重启运行时，再 **Run all** 或 **Run before**，确认 `X_train` 等仍然定义好。`[9:34:26]`

![课堂代码或演示界面：建模前的步骤与设备无关代码](../slides/02_09-34-34.webp)

*课堂代码或演示界面截图，时间戳 `[9:34:34]`。对应讲解：「建模前的步骤与设备无关代码」。*

---

## 搭一个很小的两层网络 `CircleModelV0` `[9:35:22]` – `[9:46:29]`

![课堂代码或演示界面：搭一个很小的两层网络 `CircleModelV0](../slides/02_09-40-00.webp)

*课堂代码或演示界面截图，时间戳 `[9:40:00]`。对应讲解：「搭一个很小的两层网络 `CircleModelV0」。*

![课堂代码或演示界面：搭一个很小的两层网络 `CircleModelV0](../slides/02_09-43-40.webp)

*课堂代码或演示界面截图，时间戳 `[9:43:40]`。对应讲解：「搭一个很小的两层网络 `CircleModelV0」。*

与设备无关很重要：别人或你自己以后再跑时，没加速器就走 CPU，有 GPU 则可能更快。模型和数据都要送到目标设备。

计划：

1. 子类化 `nn.Module`（它在幕后帮你做很多事）；
2. 创建 **两层 `nn.Linear`**，要能接住数据的形状；
3. 定义 **`forward`**，写出前向计算；
4. 实例化模型，并 `.to(device)`。

```python
class CircleModelV0(nn.Module):  # 名字来自：要用网络把红蓝两个圆分开
    def __init__(self):
        super().__init__()
        # 看 X_train：800 个训练样本，每个 2 个数。特征长度随数据集而变，也可以是 100 维向量，甚至数百万——原则不变：层必须接得住输入特征。
        self.layer_1 = nn.Linear(in_features=2, out_features=5)
        # 若只有一层，out_features 可以是 1（一个 X 样本映射到一个 y；y 是标量，仍写 1）。
        # 这里先升到 5，再接第二层。5 是任意的，也可以 128、256、64。
        # 经验规则：隐藏单元数常用 8 的倍数，和计算效率有关（他并不完全清楚底层硬件原因，只当作经验）。
        # 下一层的 in_features 必须等于上一层的 out_features，否则会形状不匹配。
        self.layer_2 = nn.Linear(in_features=5, out_features=1)
        # 第二层当作输出层：吃进上一层的 5 个数，输出 1 个数，形状与 y 一致。

    def forward(self, x):
        # x 进入 layer_1，其输出再进入 layer_2
        return self.layer_2(self.layer_1(x))

model_0 = CircleModelV0().to(device)
```

`nn.Linear` 会对输入做文档里的线性公式，并把 2 维 **升维（upscale）到 5 个特征**。这 5 个也叫 **隐藏单元（hidden units）** 或隐藏神经元。经验规则：**隐藏特征越多，模型从数据里学习模式的机会通常越大**——一开始只有 2 个数，升到 5 就有 5 个数可学。那为什么不直接升到 10000？收益会有 **上限，超过之后好处开始变平**。这里用 5 只是为了简单。

实例化时他漏写了 `self`，改掉即可。类的好处是：以后可以放进例如 `model.py`，不必每次重写，直接调用。检查目标设备（若开了 GPU 应是 CUDA）以及 `next(model_0.parameters()).device`，参数应在同一设备上。下一节会把这个结构画得更直观。`[9:46:03]`

---


## 把网络画出来：TensorFlow Playground 和白板 `[9:46:29]` – `[9:53:37]`

多层网络的代码，其实就是大多数用 PyTorch 建模的样子：创建若干层（可简可繁），再在 `forward` 里把它们组合起来。为了更直观，他打开 **https://playground.tensorflow.org/** 。TensorFlow 是和 PyTorch 类似的另一套深度学习框架；这个网站可以在浏览器里训练一个小网络。数据也是环形的，和他的 circles 够像。调成：两个输入特征 X1、X2，一层 5 个隐藏神经元，激活先保持 **Linear**（其它激活后面再讲），学习率 **0.01**，任务是分类。这正好对应 `in_features=2, out_features=5` 再接到 `in_features=5, out_features=1`。

拟合很久（他试了大约 **3000** 个 epoch）后，测试损失仍停在大约 **0.5**（约 50%）。若完美损失是 0、最差是 1，对两类问题 0.5 意味着什么？**在两类样本数量差不多时，随机猜大约就是 50%，像抛硬币。** 长期来看大约一半对一半错。这给后面埋了伏笔：他们自己的线性网络会不会也这样？

他又在浏览器白板（他说是 **FigJam**，后来也提到 **Figma**）上画：绿色输入 X1、X2，连到 5 个隐藏单元，再汇到橙色的一个输出 y。前向就是数据从输入经过所有隐藏单元走到输出。输入特征数随数据变（10 个特征就 10 个输入）；隐藏单元数可以增加；**进入下一层的形状必须对得上上一层的输出。** 他们只有一个输出。

挑战：到 Playground 复现这个网络，也可以试五个隐藏层、每层五个神经元，看能不能拟合这种数据。下一节用更少的代码再搭一遍同一网络。`[9:53:04]`

![课堂代码或演示界面：把网络画出来：TensorFlow Playground 和白板](../slides/02_09-52-46.webp)

*课堂代码或演示界面截图，时间戳 `[9:52:46]`。对应讲解：「把网络画出来：TensorFlow Playground 和白板」。*

---

## 用 `nn.Sequential` 更简单地搭同一模型 `[9:53:37]` – `[10:07:04]`

![课堂代码或演示界面：用 `nn.Sequential` 更简单地搭同一模型](../slides/02_09-58-21.webp)

*课堂代码或演示界面截图，时间戳 `[9:58:21]`。对应讲解：「用 `nn.Sequential` 更简单地搭同一模型」。*

网络只有两层、且只是按顺序往下走时，可以用 **`nn.Sequential`**：

```python
model_0 = nn.Sequential(
    nn.Linear(in_features=2, out_features=5),  # 仍可改成 10、100、128；这里保持 5
    nn.Linear(in_features=5, out_features=1),
).to(device)
```

这会覆盖之前的 `model_0`。结构与 `CircleModelV0` 相同，只是名字变成 Sequential：它在幕后按顺序依次走过每一层，不必自己写 `forward`。那为什么不一开始就讲这个更简单的方法？因为 **当你需要更复杂的构造或更复杂的前向时，必须会自己子类化 `nn.Module`。** 只是一层层顺序往下走时，`nn.Sequential` 更省事。也可以把 Sequential 放进类里，例如 `self.two_linear_layers = nn.Sequential(...)`，`forward` 里 `return self.two_linear_layers(x)`。这就是 PyTorch 的灵活之处：最简单往往是 Sequential，子类化能扩展到更复杂的网络。

### 打开 `state_dict`：参数都是 PyTorch 帮你建的随机数 `[9:59:30]`

`model_0.state_dict()` 里会看到第 0 层的 `weight` / `bias` 和第 1 层的 `weight` / `bias`。第一层 `out_features=5`，所以偏置有 5 个数；权重有 **2×5=10** 个数。小小两层已经有大约 20 个数。上一章他们用手写 `nn.Parameter`；现在这些随机值都是框架在幕后创建的（还没设种子，你的数字不必和视频完全一样）。训练时，优化器会轻轻改这些数，好更好地表示数据、分开两个圆。若改成很多层、每层 128 维，参数会迅速「失控」到不想手算的程度——让 PyTorch 去管。

### 用未训练模型做预测 `[10:01:45]`

![课堂代码或演示界面：用未训练模型做预测](../slides/02_10-04-11.webp)

*课堂代码或演示界面截图，时间戳 `[10:04:11]`。对应讲解：「用未训练模型做预测」。*

随机数初始化，预测不会好。测试数据也必须放到同一设备，否则会报错。

他打印预测的长度和形状、测试样本的长度和形状：都是 **200** 个。第一次忘了 `inference_mode`，张量上还有梯度跟踪——这是不好的习惯，加上之后跟踪就没了。前 10 个预测和前 10 个标签对不上：标签是 **0 或 1 的整数**，预测却是 **0 到 1 附近的浮点数**。若 `torch.round` 一下，他这边全变成 0，模型大概只能有约 **50%** 准确率（相当于总猜同一面，两类里对一半）。**评估时，希望预测和标签是同一格式。** 如何转换，下一节会讲。

要点：`nn.Sequential` 更简单，但只能按层顺序走；子类化可以任意设计计算。层里的权重和偏置由 PyTorch 按你设的形状随机创建。因为数是随机的，现在的预测很差；接下来要选损失、优化器，写训练循环去拟合数据。`[10:06:09]`

---

## 分类的损失、优化器和准确率 `[10:07:04]` – `[10:22:05]`

![课堂代码或演示界面：分类的损失、优化器和准确率](../slides/02_10-07-26.webp)

*课堂代码或演示界面截图，时间戳 `[10:07:26]`。对应讲解：「分类的损失、优化器和准确率」。*

`nn.Linear` 是 PyTorch 里最简单的层之一。两个 X 特征升到 5 个隐藏单元，再输出 1 个数，对齐「两个 X 预测一个 y」。模型已经建好，该选损失和优化器了。

上一章回归用的 **`nn.L1Loss`（MAE）不一定适合分类。** 选哪一个仍是问题相关，练多了会有感觉。看起来我们在预测一个数，但这个数对应的是 **类别**：

- **回归**（预测一个数）：常用 MAE 或 MSE；
- **分类**：常用 **二元交叉熵（binary cross entropy, BCE）** 或 **分类交叉熵（categorical cross entropy，有时就叫 cross entropy）**。

课外可读 **Daniel Godoy** 的 *Understanding binary cross-entropy / log loss*（自动字幕把姓氏念得不太清楚，请以屏幕链接为准）。书版第 2 章也有损失和优化器对照表。最常见的几个就能解决不少问题。他们做的是二分类，所以看 **`torch.nn.BCEWithLogitsLoss`** 和 **`BCELoss`**。他刚学 PyTorch 时也被「为什么有两个」搞晕过。

### 什么是 logit？`[10:11:14]`

![课堂代码或演示界面：什么是 logit？](../slides/02_10-14-52.webp)

*课堂代码或演示界面截图，时间戳 `[10:14:52]`。对应讲解：「什么是 logit？」。*

在统计学里搜 logit，会看到 log-odds 公式，值得有空读。在深度学习里，这个词的用法常常不太一样——深度学习有时会跟纯数学 / 统计「唱反调」，名词用得更随意。一个他比较喜欢的说法： **logits 层是喂给 Softmax（或其它归一化）的那一层**；Softmax 的输出才是分类概率。这些先当名字记着，后面会动手。

优化器里最常见、也好用的两个仍是 **SGD 和 Adam**。`torch.optim` 里还有十来种（Adadelta、Adagrad、AdamW 等），一开始不必全会；先掌握 SGD 和 Adam，就能走相当远，其它的以后再捡。

### 为什么用 `BCEWithLogitsLoss` `[10:15:32]`

![课堂代码或演示界面：为什么用 `BCEWithLogitsLoss`](../slides/02_10-17-22.webp)

*课堂代码或演示界面截图，时间戳 `[10:17:22]`。对应讲解：「为什么用 `BCEWithLogitsLoss`」。*

```python
loss_fn = nn.BCEWithLogitsLoss()
# 内部已包含 Sigmoid 激活。二分类的输出激活在架构表里就是 Sigmoid（torch.sigmoid）；
# 多分类则是 Softmax。
```

也存在 **`nn.BCELoss`**，但它要求输入 **已经先经过 Sigmoid**。文档：`BCEWithLogitsLoss` 把 Sigmoid 层和 BCE 合成一个类。若写成 `nn.Sequential(nn.Sigmoid(), nn.BCELoss())`，效果类似，但文档指出：**合成在一层里更数值稳定，因为利用了 log-sum-exp 技巧。** 所以他们用带 logits 的这一版。Sigmoid 本身后面会看到。

```python
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.1)
# 请 SGD 按损失更新模型参数，把损失压下去。即使以后有 100 层、上百万参数，原则也一样。
```

学习率这里设为 **0.1**，先看效果。

### 再加一个分类常用的评估指标：准确率 `[10:19:58]`

分类里 **准确率（accuracy）** 很有用：100 个例子里模型对了百分之多少。例如抛硬币 100 次，模型猜对 99 次，准确率就是 99%。评估 / 损失都是拿预测和真实标签比。他实现的是（用纯 PyTorch）：

```python
def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()  # 有多少个预测等于真实值，并取出 Python 数值
    acc = (correct / len(y_pred)) * 100
    return acc
```

（他查「准确率公式」时口头念到过一种不太完整的写法；**以他实际写下的代码为准**：正确个数除以样本数再乘 100。）

损失、优化器、准确率都有了，接下来写训练循环时会把三者用上。但在那之前，还要搞清楚：**如何从 logits 走到和标签同一格式的预测。** `[10:21:44]`

![课堂代码或演示界面：再加一个分类常用的评估指标：准确率](../slides/02_10-22-02.webp)

*课堂代码或演示界面截图，时间戳 `[10:22:02]`。对应讲解：「再加一个分类常用的评估指标：准确率」。*

---


## 从原始 logits 走到预测标签 `[10:22:05]` – `[10:38:21]`

损失衡量模型有多错，优化器负责改参数让损失下降。准确率是损失之外的另一种评估。要训练，就要写训练循环（步骤和歌与第 1 章相同）。但在写循环之前，先把模型输出的格式理清。

### 三条转换 `[10:25:31]`

![课堂代码或演示界面：三条转换](../slides/02_10-27-38.webp)

*课堂代码或演示界面截图，时间戳 `[10:27:38]`。对应讲解：「三条转换」。*

![课堂代码或演示界面：三条转换](../slides/02_10-33-18.webp)

*课堂代码或演示界面截图，时间戳 `[10:33:18]`。对应讲解：「三条转换」。*

![课堂代码或演示界面：三条转换](../slides/02_10-35-38.webp)

*课堂代码或演示界面截图，时间戳 `[10:35:38]`。对应讲解：「三条转换」。*

对本课而言，**logits 就是模型的原始输出**（还没经过激活函数）。要评估模型，必须把输出变成和标签同一格式（苹果对苹果）：

1. **原始 logits**（`model_0` 直接吐出来的东西）；
2. 经过某种 **激活函数**，变成 **预测概率**：二分类用 **Sigmoid**，多分类用 **Softmax**（后面再讲 Softmax）；
3. 再变成 **预测标签**：二分类常常 **四舍五入（round）**；多分类对 Softmax 的输出取 **`argmax`**。

激活函数和层是分开的概念：网络由层和激活函数组成，都可以看成某种数学运算。数据走过两层 `nn.Linear` 时，每一层都在做 \( y = x A^{T} + b \)（`state_dict` 里的 weight 和 bias）。得到的原始输出格式和 `y_test`（0/1）对不上，所以不能直接比。

```python
# 做预测时应 model.eval() + torch.inference_mode()（他第一次演示时忘了，后来补上）
y_logits = model_0(X_test.to(device))          # 原始 logits；数据和模型要在同一设备
y_pred_probs = torch.sigmoid(y_logits)         # 变成 0 到 1 的预测概率
y_preds = torch.round(y_pred_probs)            # 再变成 0 或 1 的标签
```

**不能对原始 logits 直接 `torch.round`**，必须先经过 Sigmoid 得到预测概率。预测概率表示模型认为属于某一类的可能性，通常在 0 和 1 之间。

二分类里要对概率做一种「范围式」的取整，也就是 **决策边界（decision boundary）**：

- 概率 **≥ 0.5** → \( y = 1 \)（类别 1，红点或蓝点）；
- 概率 **< 0.5** → \( y = 0 \)（类别 0）。

边界也可以改，例如 0.7 以上才算 1；**最常见的是 0.5。** `torch.round` 做的就是：≥0.5 变 1，<0.5 变 0。

也可以一行写完：

```python
y_pred_labels = torch.round(torch.sigmoid(model_0(X_test.to(device))))
# 应用 squeeze，去掉多出来的那一维，才能和标签比
torch.eq(y_preds.squeeze(), y_pred_labels.squeeze())
```

现在标签格式已经和 `y_test` 一样了，但数值对不上，因为权重还是随机的。弄清这条链路，是因为 **`BCEWithLogitsLoss` 要的输入是 logits**——下一节写循环时会用到。你可以先自己试着写训练 / 测试循环。`[10:37:12]`

---

## 写下分类的训练和测试循环 `[10:38:21]` – `[10:53:58]`

![课堂代码或演示界面：写下分类的训练和测试循环](../slides/02_10-40-13.webp)

*课堂代码或演示界面截图，时间戳 `[10:40:13]`。对应讲解：「写下分类的训练和测试循环」。*

![课堂代码或演示界面：写下分类的训练和测试循环](../slides/02_10-46-19.webp)

*课堂代码或演示界面截图，时间戳 `[10:46:19]`。对应讲解：「写下分类的训练和测试循环」。*

![课堂代码或演示界面：写下分类的训练和测试循环](../slides/02_10-50-19.webp)

*课堂代码或演示界面截图，时间戳 `[10:50:19]`。对应讲解：「写下分类的训练和测试循环」。*

Colab 若又断开：Run before。改过 runtime 到 GPU 后，一般会记住这个设置。可用 `device` 和 **`nvidia-smi`** 确认；他当时是 **Tesla P100**。

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)  # 若在 CUDA 上做运算，也给 CUDA 设种子，尽量可复现
# 不必非设不可；数字不必和视频完全一致，方向更重要

epochs = 100

# 数据也要到目标设备（与设备无关）
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

for epoch in range(epochs):
    ### 训练
    model_0.train()

    # 前向：原始 logits。squeeze 去掉多出来的一维（可自己对比不加 squeeze 的形状）
    y_logits = model_0(X_train).squeeze()
    # logits → 预测概率 → 预测标签
    y_pred = torch.round(torch.sigmoid(y_logits))

    # BCEWithLogitsLoss 期望「原始 logits」；预测在前，真实标签在后
    loss = loss_fn(y_logits, y_train)
    acc = accuracy_fn(y_true=y_train, y_pred=y_pred)  # 训练时也可以看准确率，不一定只看损失

    # 若用的是 nn.BCELoss（没有 WithLogits），则期望预测概率：
    # loss = loss_fn(torch.sigmoid(y_logits), y_train)
    # 在外面的代码里看到 BCELoss 配 torch.sigmoid，或报「损失输入不符合预期」，就是这个原因。
    # 他们仍用更数值稳定的 BCEWithLogitsLoss。

    optimizer.zero_grad()
    loss.backward()          # 反向传播：算各参数对损失的梯度
    optimizer.step()         # 梯度下降：更新参数以减小梯度

    ### 测试
    model_0.eval()
    with torch.inference_mode():
        test_logits = model_0(X_test).squeeze()
        test_pred = torch.round(torch.sigmoid(test_logits))  # ≥0.5 → 1，<0.5 → 0

        test_loss = loss_fn(test_logits, y_test)  # 同样传入 logits
        test_acc = accuracy_fn(y_true=y_test, y_pred=test_pred)

    if epoch % 10 == 0:
        print(f"Epoch: {epoch} | Loss: {loss:.5f}, Acc: {acc:.2f}% | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%")
```

注意 **参数顺序**：PyTorch 的损失函数一般是 **预测在前、真实标签在后**；他写的 `accuracy_fn` 却是 **`y_true` 在前、`y_pred` 在后**，因为许多结构他按 **sklearn** 来，`sklearn.metrics.accuracy_score` 就是 `y_true, y_pred`。两种库顺序相反，对不上就会出错。他也不确定官方为什么要这样排。

循环以后可以函数化；接下来几章仍会先完整手写。挑战：先自己跑这段代码，有报错就试着修。下一节一起训练第一个分类模型。`[10:53:20]`

---


## 第一次训练分类模型：损失几乎不降 `[10:53:58]` – `[11:08:21]`

![课堂代码或演示界面：第一次训练分类模型：损失几乎不降](../slides/02_10-55-34.webp)

*课堂代码或演示界面截图，时间戳 `[10:55:34]`。对应讲解：「第一次训练分类模型：损失几乎不降」。*

再次分清：`BCELoss` 要预测概率（logits 先过 `torch.sigmoid`）；`BCEWithLogitsLoss` 顾名思义，要原始 logits。自定义准确率比的是标签对标签，所以才需要 logits → 概率 → 标签。

一起跑 100 个 epoch。他这边第一次就跑通了（没有偷偷改代码）。因为用了 GPU，加上数据和网络都很小，100 个 epoch 大约 1 秒——以后更大的网络不会总这么快。

但结果不对：损失大约从 **0.699** 这档几乎不怎么往下走（他读到类似 0.69973，以屏幕为准）；准确率甚至一开始偏高，后来还往下掉。理想准确率是 **100%**，理想损失是 **0**（越小越好）。模型好像什么都没学到。

再查数据：`circles["label"].value_counts()` 是 **500 个类别 1、500 个类别 0**，平衡数据集。训练集 800 里大约每类 400，测试集 200 里大约每类 100。准确率约 50%（或略低，四舍五入也是 50%）等于 **抛硬币乱猜**。训练代码的结构本身没问题（和第 1 章能训成功的循环是同一套），问题更可能出在模型怎么搭、或数据和模型是否匹配。该把预测画出来。

### 编程下载 `helper_functions.py`，画出决策边界 `[10:58:46]`

![课堂代码或演示界面：编程下载 `helper_functions.py`，画出决策边界](../slides/02_11-00-40.webp)

*课堂代码或演示界面截图，时间戳 `[11:00:40]`。对应讲解：「编程下载 `helper_functions.py`，画出决策边界」。*

![课堂代码或演示界面：编程下载 `helper_functions.py`，画出决策边界](../slides/02_11-05-50.webp)

*课堂代码或演示界面截图，时间戳 `[11:05:50]`。对应讲解：「编程下载 `helper_functions.py`，画出决策边界」。*

他事先准备了一道「料理」——仓库里的 **`helper_functions.py`**，里面有 **`plot_decision_boundary`**（受 **madewithml.com / Goku Mohandas** 启发，略有修改；他强烈推荐这个讲神经网络基础和 MLOps 的资源。自动字幕把姓氏念成 mandz，请以屏幕为准）。也可以把函数复制进笔记本，他选择用代码下载，方便以后再用里面的其它函数（包括上一章的 `plot_predictions`）。

```python
import requests
from pathlib import Path

# 若本地还没有，就从课程仓库的 raw 地址下载
if Path("helper_functions.py").is_file():
    print("helper_functions.py already exists, skipping download")
else:
    print("Downloading helper_functions.py")
    request = requests.get(
        "https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/helper_functions.py"
    )
    with open("helper_functions.py", "wb") as f:  # wb：写入二进制
        f.write(request.content)

from helper_functions import plot_predictions, plot_decision_boundary
```

`requests` 用来向网址要内容；`pathlib` 用来处理路径。下载成功后，Colab 文件栏里会出现这个脚本。函数会演进，但都是普通 Python，没有秘密，鼓励自己读一遍 `plot_decision_boundary`。

```python
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)  # 1 行 2 列，第 1 个位置
plt.title("Train")
plot_decision_boundary(model_0, X_train, y_train)
plt.subplot(1, 2, 2)
plt.title("Test")
plot_decision_boundary(model_0, X_test, y_test)
```

画出来就清楚了：模型试图在数据中间画一条 **直线** 把两类切开。数据却是环形的，所以准确率大约 50%、损失下不去，一点都不奇怪。为什么是直线？因为模型 **只由线性层组成**。线性线就是直线。即使你完全是深度学习新手也可以想一想：**单靠直线，能不能分开这种环形数据？** 也许能折很多段直线再弯过去，但后面有更简单的办法。挑战：把训练加到 **1000** 个 epoch，看结果会不会变好；若不会，想一想为什么。`[11:07:07]`

---

## 从模型角度，有哪些改进办法 `[11:08:21]` – `[11:16:34]`

![课堂代码或演示界面：从模型角度，有哪些改进办法](../slides/02_11-09-35.webp)

*课堂代码或演示界面截图，时间戳 `[11:09:35]`。对应讲解：「从模型角度，有哪些改进办法」。*

![课堂课件：从模型角度，有哪些改进办法](../slides/02_11-14-30.webp)

*课堂课件截图，时间戳 `[11:14:30]`。对应讲解：「从模型角度，有哪些改进办法」。*

把常用函数放进 Python 脚本再 import，以后会变成常态。PyTorch 本身也可以理解为许许多多这样的脚本。当前模型只会画直线。1000 个 epoch 的挑战若准确率没有明显提高，也不意外。

工作流来到第 5 步：**通过实验改进模型**（先从「模型本身」的角度）。结果不满意时，常见选项包括：

1. **加更多层**：给模型更多机会学模式。现在大约 20 个参数（两层）；若有 10 层，参数大约变成 10 倍。
2. **加更多隐藏单元**：例如从 5 改到 10。原则类似：参数越多，通常越有能力表示数据。但要注意「潜在地」——**不一定总有效**。数据很简单时，层或隐藏单元太多，模型可能在调过多的数、学得过复杂。
3. **训练更久**：每个 epoch 是把数据走一遍；看 100 次也许不够，可以看 1000 次。
4. **改激活函数**：输出用 Sigmoid 对二分类很常见；**还可以在模型内部放激活**——这里先卖个关子。
5. **改学习率**：太小学不到东西（参数变得极慢）；太大更新过猛，模型可能 **爆炸**。机器学习里有 **梯度爆炸（exploding gradient）**，也有 **梯度消失（vanishing gradient，梯度过快变成几乎为 0）**。
6. **改损失函数**：目前 Sigmoid + 二元交叉熵是比较标准的选择，暂时不动。

评估先靠可视化，先不用 TensorBoard（它是 PyTorch 里用来监视实验的工具，后面再讲）。模型不满意之前，先不保存。

彩色幻灯片还演示了：层数变多；隐藏单元 100→128→256（又是 **8 的倍数** 的经验）；在线性层之间插入 **`nn.ReLU`**（先别剧透它是什么，可以自己搜）；优化器可从 SGD 换成 **Adam**（很多问题上也不错）；学习率除以 10；epoch 从 10 加到 100。

神经网络按理说几乎什么都能学，现在连红蓝点都分不开，这不能让人满意。下一节会动手试其中几项，看能不能改进。`[11:15:55]`

---


## 加大模型：`CircleModelV1`（更多隐藏单元和层） `[11:16:34]` – `[11:25:50]`

![课堂代码或演示界面：加大模型：`CircleModelV1`（更多隐藏单元和层）](../slides/02_11-18-31.webp)

*课堂代码或演示界面截图，时间戳 `[11:18:31]`。对应讲解：「加大模型：`CircleModelV1`（更多隐藏单元和层）」。*

![课堂代码或演示界面：加大模型：`CircleModelV1`（更多隐藏单元和层）](../slides/02_11-25-36.webp)

*课堂代码或演示界面截图，时间戳 `[11:25:36]`。对应讲解：「加大模型：`CircleModelV1`（更多隐藏单元和层）」。*

再分清： **参数** 是模型里那些权重、偏置，由模型自己更新；**超参数** 是我们（机器学习工程师 / 数据科学家）可以改的，例如层数、隐藏单元数、训练多久、激活函数、学习率、损失函数。现在来改一些超参数，做 **`CircleModelV1`**。也可以用 `nn.Sequential`，但为了练习仍子类化 `nn.Module`（实际工作里两种都会大量用到）。

主要改动：隐藏单元从 **5 增到 10**，并 **再加一层**（变成三层），输出仍是 1，对齐 y 的形状。

```python
class CircleModelV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)
        self.layer_2 = nn.Linear(in_features=10, out_features=10)
        self.layer_3 = nn.Linear(in_features=10, out_features=1)

    def forward(self, x):
        # 写成一层套一层，有助于 PyTorch 在可能的地方做加速
        return self.layer_3(self.layer_2(self.layer_1(x)))

model_1 = CircleModelV1().to(device)
```

数据仍走过这些线性层。下一节要再配损失、优化器，并训练更久。提示：损失和优化器与之前同类。

---

## 把 V1 训 1000 个 epoch：还是一条直线 `[11:25:50]` – `[11:38:45]`

![课堂代码或演示界面：把 V1 训 1000 个 epoch：还是一条直线](../slides/02_11-30-46.webp)

*课堂代码或演示界面截图，时间戳 `[11:30:46]`。对应讲解：「把 V1 训 1000 个 epoch：还是一条直线」。*

![课堂代码或演示界面：把 V1 训 1000 个 epoch：还是一条直线](../slides/02_11-33-27.webp)

*课堂代码或演示界面截图，时间戳 `[11:33:27]`。对应讲解：「把 V1 训 1000 个 epoch：还是一条直线」。*

数据没改。加神经元、加层，只是给模型 **更多可以调整的数字**，从而理论上有更多机会表示目标数据。对比 `model_0.state_dict()` 和 `model_1.state_dict()`，参数明显变多。

仍用 **`nn.BCEWithLogitsLoss`** 和 **`torch.optim.SGD`**。注意：新模型必须把 **`model_1.parameters()`** 传给优化器。学习率仍是 **0.1**（他怀疑也许偏大，但为了尽量只改变想实验的那几项，先保持不变）。

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)
# 数字不必完全一致，方向更重要

epochs = 1000  # 三项改进一起上：更多隐藏单元、更多层、更久训练（把数据看 1000 遍）

# 再次把数据放到目标设备（基础阶段多练，以后再函数化；希望你能闭着眼写）
X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)
```

训练 / 测试循环与之前相同：logits → 概率 → 标签；**损失是必须的，准确率是可选的**；`BCEWithLogitsLoss` 吃的是 logits 而不是已经 round 过的标签。顺序仍然是：损失用「预测在前、标签在后」，准确率按 sklearn 用「`y_true` 在前」。每 100 个 epoch 打印一次（5 位小数即可）。看打印时，不必和视频里的数字咬死。

结果：模型 **基本上仍是 50% 的抛硬币**。把 `plot_decision_boundary` 里的模型换成 `model_1` 再画：它还是想用 **一条直线** 去切开环形数据。原因再清楚不过——模型仍然全是线性层。数据会不会是 **非线性** 的？他已经开始泄露这个秘密。

挑战：拿第 1 章那条直线数据（可以原样复现），看看这个线性模型 **能不能在直线上学到东西**。`[11:36:43]`

![课堂代码或演示界面：把 V1 训 1000 个 epoch：还是一条直线](../slides/02_11-38-02.webp)

*课堂代码或演示界面截图，时间戳 `[11:38:02]`。对应讲解：「把 V1 训 1000 个 epoch：还是一条直线」。*

---

## 排障技巧：先在更小、已知能做的问题上试 `[11:38:45]` – `[12:02:47]`

他喜欢的排障办法：**把大问题缩小成一个已经证明能工作的小问题。** 以后面对很大的数据集，往往先取一小部分；面对很大的模型，也往往先从小组件开始。第 1 章的线性模型已经能拟合直线，所以先复现那份数据，看本章这个模型到底「会不会学习」，还是只能对圆环抛硬币。

### 复现直线数据，并改输入形状 `[11:40:53]`

![课堂代码或演示界面：复现直线数据，并改输入形状](../slides/02_11-42-42.webp)

*课堂代码或演示界面截图，时间戳 `[11:42:42]`。对应讲解：「复现直线数据，并改输入形状」。*

![课堂代码或演示界面：复现直线数据，并改输入形状](../slides/02_11-47-47.webp)

*课堂代码或演示界面截图，时间戳 `[11:47:47]`。对应讲解：「复现直线数据，并改输入形状」。*

和笔记本 01 一样：

```python
weight = 0.7
bias = 0.3
# start, end, step 与第 1 章相同，记得 unsqueeze（他写的时候漏过，改掉即可）
# 再划分训练 / 测试
```

机器学习里数据极其重要，口诀仍是 visualize。每个训练特征对应一个标签。原来模型的 `in_features=2`，这里每条样本只有 **1** 个特征，必须改成 **`in_features=1`**（输出仍可以是 1）。**输入 / 输出形状是最基本的事之一，他本人至今仍会弄错，所以才反复强调。** 他用 `nn.Sequential` 搭一个相应的小模型：数据依次走过各层。

### 回归用 L1，学习率可以再调 `[11:51:01]`

![课堂代码或演示界面：回归用 L1，学习率可以再调](../slides/02_11-51-48.webp)

*课堂代码或演示界面截图，时间戳 `[11:51:48]`。对应讲解：「回归用 L1，学习率可以再调」。*

这是回归而不是分类，损失改回 **`nn.L1Loss`（MAE）**。优化器仍可用 SGD，学习率先 **0.1**（每步按这个倍率调参数）。种子同样设 CPU 和 CUDA。epoch 仍 **1000**，每 100 步打印一次。

一跑，**损失开始下降**——模型确实在学。他把学习率改成 **0.01** 再试，测试损失降得更低。请你用 `plot_predictions` 确认：记得开 **`inference_mode`**，红点应相当靠近绿点。`[11:56:11]`

![课堂代码或演示界面：回归用 L1，学习率可以再调](../slides/02_11-56-18.webp)

*课堂代码或演示界面截图，时间戳 `[11:56:18]`。对应讲解：「回归用 L1，学习率可以再调」。*

### 结论：模型能学直线，学不会圆环是因为数据非线性 `[11:57:14]`

![课堂代码或演示界面：结论：模型能学直线，学不会圆环是因为数据非线性](../slides/02_12-01-28.webp)

*课堂代码或演示界面截图，时间戳 `[12:01:28]`。对应讲解：「结论：模型能学直线，学不会圆环是因为数据非线性」。*

换了数据集就成功了。那么，是这份环形数据模型学不会，还是模型本身坏了？模型只由线性函数组成，线性就是直线；而圆环明显带有 **非线性**。他一直藏着的秘密，下一节揭开。想抢先看，可以去 `torch.nn` 文档里找 **非线性激活（nonlinear activations）**。剧透：本笔记本里其实已经见过其中一种（就是 Sigmoid）。`[12:02:10]`

---

## 引入非线性：`ReLU` 和 `CircleModelV2` `[12:02:47]` – `[12:23:32]`

![课堂代码或演示界面：引入非线性：`ReLU` 和 `CircleModelV2](../slides/02_12-09-09.webp)

*课堂代码或演示界面截图，时间戳 `[12:09:09]`。对应讲解：「引入非线性：`ReLU` 和 `CircleModelV2」。*

![课堂代码或演示界面：引入非线性：`ReLU` 和 `CircleModelV2](../slides/02_12-11-29.webp)

*课堂代码或演示界面截图，时间戳 `[12:11:29]`。对应讲解：「引入非线性：`ReLU` 和 `CircleModelV2」。*

![课堂课件：引入非线性：`ReLU` 和 `CircleModelV2](../slides/02_12-16-59.webp)

*课堂课件截图，时间戳 `[12:16:59]`。对应讲解：「引入非线性：`ReLU` 和 `CircleModelV2」。*

![课堂代码或演示界面：引入非线性：`ReLU` 和 `CircleModelV2](../slides/02_12-22-19.webp)

*课堂代码或演示界面截图，时间戳 `[12:22:19]`。对应讲解：「引入非线性：`ReLU` 和 `CircleModelV2」。*

（「什么是非线性、为什么需要它」在这一段讲解里展开；核心是：只用直线拼不出圆环的边界，需要弯折。）他们搭第一个带非线性激活的网络 **`CircleModelV2`**，结构与 V1 很像，但多了一样东西：

```python
class CircleModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=10)  # 两个 X 特征；若有三个特征就改 in_features
        self.layer_2 = nn.Linear(in_features=10, out_features=10)  # 这些都是可调的超参数，层与层要对齐
        self.layer_3 = nn.Linear(in_features=10, out_features=1)   # 输出层，一个数
        self.relu = nn.ReLU()  # 非线性激活；torch.nn 里已有很多现成的，不必自己从零实现

    def forward(self, x):
        # 在各线性层之间插入 ReLU（从外往里写）
        # 最后一层后面不加 ReLU：原始输出仍是 logits，稍后用 Sigmoid
        # 也可以在模型里写 self.sigmoid = nn.Sigmoid()，他们选择之后再作用于 logits
        return self.layer_3(self.relu(self.layer_2(self.relu(self.layer_1(x)))))

model_3 = CircleModelV2().to(device)  # 编号有点绕：这是第三个模型实例，类名却是 V2
```

**`nn.ReLU`（rectified linear unit，修正线性单元）** 对输入张量 **逐元素（element-wise）** 作用： **负数变成 0，正数保持不变。** 图像不是一条贯穿的直线（虽然每一段看起来是直的），因此是一种非线性激活。数据先走 `layer_1` 的线性运算，再经 ReLU 把负输出清零、正的留下，再同样经过 `layer_2` + ReLU，最后进 `layer_3`。打印 `model_3` 时不一定能看出 ReLU 插在哪，主要显示带参数的层。下一节训练它，看非线性是否真能改进结果。

---

## 训练并评估带 ReLU 的模型 `[12:23:32]` – `[12:44:52]`

![课堂代码或演示界面：训练并评估带 ReLU 的模型](../slides/02_12-24-50.webp)

*课堂代码或演示界面截图，时间戳 `[12:24:50]`。对应讲解：「训练并评估带 ReLU 的模型」。*

![课堂代码或演示界面：训练并评估带 ReLU 的模型](../slides/02_12-30-00.webp)

*课堂代码或演示界面截图，时间戳 `[12:30:00]`。对应讲解：「训练并评估带 ReLU 的模型」。*

![课堂代码或演示界面：训练并评估带 ReLU 的模型](../slides/02_12-34-15.webp)

*课堂代码或演示界面截图，时间戳 `[12:34:15]`。对应讲解：「训练并评估带 ReLU 的模型」。*

![课堂代码或演示界面：训练并评估带 ReLU 的模型](../slides/02_12-40-26.webp)

*课堂代码或演示界面截图，时间戳 `[12:40:26]`。对应讲解：「训练并评估带 ReLU 的模型」。*

训练循环与之前的分类循环相同（同一套损失、优化器，学习率仍可能是 **0.1**；数据放到目标设备；logits → Sigmoid → round）。训练后用 `plot_decision_boundary` 看训练 / 测试划分。这一次边界可以弯了——这就是 **非线性（或「直线加上非直线」）的力量**。他屏幕上测试准确率大约 **79%**。挑战：把 `model_3` 再改进，让测试准确率 **超过 80%**。可以回到「改进模型」清单：加层、加隐藏单元、训更久、新层上也加 ReLU、把学习率从 0.1 降下去等。下一节会用代码把这些非线性激活函数本身复现、画出来。`[12:43:40]`

![课堂代码或演示界面：训练并评估带 ReLU 的模型](../slides/02_12-44-51.webp)

*课堂代码或演示界面截图，时间戳 `[12:44:51]`。对应讲解：「训练并评估带 ReLU 的模型」。*

---


## 自己复现 ReLU 和 Sigmoid，并理解「线性 + 非线性」 `[12:44:52]` – `[12:54:37]`

![课堂代码或演示界面：自己复现 ReLU 和 Sigmoid，并理解「线性 + 非线性」](../slides/02_12-48-51.webp)

*课堂代码或演示界面截图，时间戳 `[12:48:51]`。对应讲解：「自己复现 ReLU 和 Sigmoid，并理解「线性 + 非线性」」。*

改进 `model_3`、测试准确率超过 80% 的挑战，希望你试过。他可能会加层、加隐藏单元等。这一节把激活函数本身画出来。

**神经网络本质上就是一堆线性函数和非线性函数叠在一起。** 他们现在只有四五层左右，网络可以大得多，但前提不变：对数据做某种线性与非线性的变换。把二者结合起来，模型才更能学习、把损失压下去、把准确率提上去。

他们用一组输入（包含负数）分别画出：

- **ReLU**：把所有负数变成 0，正数保持不变；
- **Sigmoid**：公式是 \( \sigma(x) = 1 / (1 + e^{-x}) \)。

也可以自己写一个版本，再和 PyTorch 的对照：

```python
def relu(x):
    # 与「负数变 0」同一思想；课上也用可视化对照 torch.relu
    return torch.maximum(torch.tensor(0), x)  # 若他写的是其它等价实现，以屏幕为准

def sigmoid(x):
    return 1 / (1 + torch.exp(-x))

# 把 torch.sigmoid(X) 和自己的 sigmoid(X) 画在一起，曲线应对得上
```

Sigmoid 是一条弯曲线。自己复现这些函数是很好的练习。下一节用同样的「线性 + 非线性」思路，做一个 **多分类** 的完整例子。`[12:52:53]`

---

## 用 `make_blobs` 做多分类数据 `[12:54:37]` – `[13:06:11]`

![课堂代码或演示界面：用 `make_blobs` 做多分类数据](../slides/02_12-55-01.webp)

*课堂代码或演示界面截图，时间戳 `[12:55:01]`。对应讲解：「用 `make_blobs` 做多分类数据」。*

![课堂代码或演示界面：用 `make_blobs` 做多分类数据](../slides/02_12-59-52.webp)

*课堂代码或演示界面截图，时间戳 `[12:59:52]`。对应讲解：「用 `make_blobs` 做多分类数据」。*

![课堂代码或演示界面：用 `make_blobs` 做多分类数据](../slides/02_13-03-27.webp)

*课堂代码或演示界面截图，时间戳 `[13:03:27]`。对应讲解：「用 `make_blobs` 做多分类数据」。*

二分类是「这个或那个」；多分类是超过两类。架构上的重要差别包括：输出激活从 **Sigmoid 换成 Softmax**，损失从 **BCE 换成交叉熵（cross entropy）**。

用 sklearn 的 **`make_blobs`**（toy 分类数据集之一，他觉得 blobs 这个词很好玩）造数据。超参数大致是：

```python
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

NUM_CLASSES = 4
NUM_FEATURES = 2   # 两个轴上画点；请与屏幕代码核对
RANDOM_SEED = 42

X_blob, y_blob = make_blobs(
    n_samples=1000,              # 也可以看成超参数
    n_features=NUM_FEATURES,
    centers=NUM_CLASSES,         # 四个类 / 四个簇
    cluster_std=1.5,             # 给簇一点抖动，增加难度；参数名是 cluster_std（他一开始拼错过）
    random_state=RANDOM_SEED,    # 不是 random_seed，是 random_state
)
```

若把 `cluster_std` 设为 **0**，各簇会缩成几乎没有空隙的紧点子。设为 1.5 时，四个颜色的点大致可分，但不会完美——有的红点会进到蓝点区域，模型后面也不可能 100% 毫无困难。

与之前一样：sklearn 给出 NumPy（常为 float64），要用 `torch.from_numpy(...).type(torch.float)` 变成 PyTorch 喜欢的 float32，再用 `train_test_split` 划分（常见仍是 80/20）。画出来是四个簇。下一步：搭多分类模型，在两个轴上为四个类画分界线。`[13:05:31]`

---

## 搭建多分类模型 `BlobModel`（作为 `model_4`） `[13:06:11]` – `[13:18:49]`

![课堂代码或演示界面：搭建多分类模型 `BlobModel`（作为 `model_4`）](../slides/02_13-13-33.webp)

*课堂代码或演示界面截图，时间戳 `[13:13:33]`。对应讲解：「搭建多分类模型 `BlobModel`（作为 `model_4`）」。*

![课堂代码或演示界面：搭建多分类模型 `BlobModel`（作为 `model_4`）](../slides/02_13-17-48.webp)

*课堂代码或演示界面截图，时间戳 `[13:17:48]`。对应讲解：「搭建多分类模型 `BlobModel`（作为 `model_4`）」。*

输入形状由特征数决定；隐藏层神经元数可自定，数据不大（1000 个点、四类），先保持简单，但这些都是超参数。输出层要 **一类一个特征**，所以是 **4**。输出激活将是 Softmax，损失将是交叉熵而不是二元交叉熵。

这次他把输入特征数、输出特征数、隐藏单元数做成 **构造函数参数**，实例化时再传入——别人用你的类时更清楚：

```python
class BlobModel(nn.Module):
    def __init__(self, input_features, output_features, hidden_units=8):
        # 他先从 8 个隐藏单元起步；想改成 128 也可以
        super().__init__()
        self.linear_layer_stack = nn.Sequential(
            nn.Linear(in_features=input_features, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_features),
        )  # 层的具体写法以屏幕为准；核心是线性层 + ReLU，最后输出类别个数个 logit

    def forward(self, x):
        return self.linear_layer_stack(x)

model_4 = BlobModel(
    input_features=2,      # 或 NUM_FEATURES
    output_features=4,     # 或 NUM_CLASSES
    hidden_units=8,
).to(device)
```

他第一次把参数写成 `output_features` 传给 `nn.Linear`，报了 **unexpected keyword argument**——正确参数名是 **`out_features`**，不是 `output_features`。改对后再实例化并送到目标设备。

---

## 多分类的损失：`nn.CrossEntropyLoss` `[13:18:49]` – `[13:25:39]`

![课堂截图：多分类的损失：`nn.CrossEntropyLoss](../slides/02_13-23-08.webp)

*课堂截图截图，时间戳 `[13:23:08]`。对应讲解：「多分类的损失：`nn.CrossEntropyLoss」。*

按工作流，该选损失和优化器了。`torch.nn` 里：L1 / MSE 用于回归；分类里，二分类用过 BCE，多分类用 **交叉熵损失 `nn.CrossEntropyLoss`**。其它损失可自行探索。

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model_4.parameters(), lr=0.1)
# 已经是第四个模型了。学习率是超参数，鼓励你改改看会发生什么。
```

（文档中该损失通常直接吃原始 logits，并在内部做 log-softmax 一类计算；若课上屏幕还有对标签数据类型的要求，请以文档和报错为准。）

---

## 多分类：logits → Softmax 概率 → `argmax` 标签 `[13:25:39]` – `[13:36:51]`

![课堂截图：多分类：logits → Softmax 概率 → `argmax` 标签](../slides/02_13-29-34.webp)

*课堂截图截图，时间戳 `[13:29:34]`。对应讲解：「多分类：logits → Softmax 概率 → `argmax` 标签」。*

![课堂代码或演示界面：多分类：logits → Softmax 概率 → `argmax` 标签](../slides/02_13-31-29.webp)

*课堂代码或演示界面截图，时间戳 `[13:31:29]`。对应讲解：「多分类：logits → Softmax 概率 → `argmax` 标签」。*

二分类用 Sigmoid + `round`；多分类用 **Softmax**，再用 **`argmax`**。多写几次就会熟。

- **Softmax** 把一组 logits 变成和为 1 的预测概率。公式大意是：对输入做指数，再除以各指数之和（可用 `torch.exp` 自己复现，工具已经够了）。
- 在 PyTorch 里要指定 **沿着哪一维做 Softmax**。他对 `y_logits` 使用 **`dim=1`**（他称为 first dimension 的那一维，以张量形状为准）。

```python
y_logits = model_4(X_blob_test.to(device))          # 原始 logits
y_pred_probs = torch.softmax(y_logits, dim=1)        # 预测概率
y_preds = torch.argmax(y_pred_probs, dim=1)          # 概率最大的那一类，作为预测标签
```

这样得到的标签才能和整数类别标签比较。下一节把这套转换写进训练循环。

---

## 训练多分类模型 `[13:36:51]` – `[13:53:18]`

![课堂代码或演示界面：训练多分类模型](../slides/02_13-38-04.webp)

*课堂代码或演示界面截图，时间戳 `[13:38:04]`。对应讲解：「训练多分类模型」。*

![课堂代码或演示界面：训练多分类模型](../slides/02_13-43-19.webp)

*课堂代码或演示界面截图，时间戳 `[13:43:19]`。对应讲解：「训练多分类模型」。*

![课堂代码或演示界面：训练多分类模型](../slides/02_13-47-25.webp)

*课堂代码或演示界面截图，时间戳 `[13:47:25]`。对应讲解：「训练多分类模型」。*

![课堂代码或演示界面：训练多分类模型](../slides/02_13-50-25.webp)

*课堂代码或演示界面截图，时间戳 `[13:50:25]`。对应讲解：「训练多分类模型」。*

种子仍尽量设上；方向比精确数字更重要。epoch 先设 **100**，不够再加到 1000。循环结构与二分类相同：`train()`，前向得到 logits，算损失和准确率，`zero_grad` / `backward` / `step`；测试时 `eval()` + `inference_mode`，Softmax + `argmax` 得到标签后再算准确率。分类问题里，准确率和损失都值得看。数据放到目标设备。

---

## 评估：决策边界和接近满分的准确率 `[13:53:18]` – `[14:01:27]`

![课堂代码或演示界面：评估：决策边界和接近满分的准确率](../slides/02_13-57-00.webp)

*课堂代码或演示界面截图，时间戳 `[13:57:00]`。对应讲解：「评估：决策边界和接近满分的准确率」。*

损失下降、准确率上升，说明模型学到了东西。再用 `plot_decision_boundary(model_4, X_blob_test, y_blob_test)`（训练也画一张）看分界。测试准确率可以到 **接近 100%**，但不会完美——簇与簇有重叠（红点进蓝区），那些点本来就很难。

---

## 更多分类评估指标 `[14:01:27]` – `[14:10:54]`

![课堂课件：更多分类评估指标](../slides/02_14-04-16.webp)

*课堂课件截图，时间戳 `[14:04:16]`。对应讲解：「更多分类评估指标」。*

![课堂代码或演示界面：更多分类评估指标](../slides/02_14-06-51.webp)

*课堂代码或演示界面截图，时间戳 `[14:06:51]`。对应讲解：「更多分类评估指标」。*

准确率是分类最主要的评估方法之一：100 个样本里对了多少。他们的测试准确率已经接近满分。但还有其它指标，他会演示如何取用，并留给你当课外作业试每一个：

- **精确率（precision）** 和 **召回率（recall）**：类别数量不均衡时尤其重要。
- **F1 分数**：把精确率和召回率合在一起。
- **混淆矩阵（confusion matrix）**。
- **分类报告（classification report）**。

**准确率在类别平衡时比较好用**；若例如一类有 1000 个样本、另一类只有 10 个，准确率可能看起来很高却靠不住，这时更该看精确率、召回率。还会碰到 **假阳性（false positive, FP）**、**假阴性（false negative, FN）** 这些词。

他用 **`torchmetrics`** 的 Accuracy 算多分类准确率，得到大约 **99.5%**，和他们自己写的 `accuracy_fn` 一致。若想用大量现成指标，可查 `torchmetrics`。课外还有一篇「何时使用精确率和召回率」的文章，以及花约 10 分钟浏览 `torchmetrics` 模块。给自己一点鼓励：分类这一整章已经走了很远。然后去做练习。`[14:08:54]`

![课堂代码或演示界面：更多分类评估指标](../slides/02_14-10-51.webp)

*课堂代码或演示界面截图，时间戳 `[14:10:51]`。对应讲解：「更多分类评估指标」。*

---

## 第 2 章练习与课外资料 `[14:10:54]` – `[14:14:02]`

练习在 **https://www.learnpytorch.io/02_pytorch_neural_network_classification/** 章节末尾，用来练习本节代码。大约有 **7** 道题，要写不少代码；同一页也有 Extra curriculum，汇总了本节提到的延伸阅读。GitHub 仓库 **`extras/exercises`** 里有 `02_pytorch_classification_exercises` 模板（骨架代码），解答在 **`extras/solutions`**。**请先自己做，再看解答。** 开头通常包括导入 PyTorch、设种子等。

第 2 章到此结束。下一章进入 **PyTorch 计算机视觉（Computer Vision）**。
