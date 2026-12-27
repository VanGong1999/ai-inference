# 第 3 章 计算机视觉（Computer Vision）

> 时间范围：`[14:14:02]` – `[19:46:34]`  
> 对应课程材料：https://www.learnpytorch.io/03_pytorch_computer_vision/  
> 对应笔记本：`03_pytorch_computer_vision.ipynb`（仓库根目录还有带课堂实况的 `video_notebooks/03_pytorch_computer_vision_video.ipynb`）

计算机视觉是他最喜欢的深度学习主题之一。这一章会用 PyTorch 写大量视觉代码，并引入 **卷积神经网络（convolutional neural network, CNN）**。下面按课堂顺序把步骤、代码、关键数字和常见坑写全；涉及准确率、损失和训练时间时，会同时给出 **课堂上口播/屏幕上的数字** 和 **官方配套笔记本里一次保存的运行结果**（二者因随机种子、硬件和当时现场改码可能略有差别，方向一致）。

---

## 什么是计算机视觉问题 `[14:14:02]` – `[14:26:01]`

![课堂课件：什么是计算机视觉问题](../slides/03_14-15-01.webp)

*课堂课件截图，时间戳 `[14:15:01]`。对应讲解：「什么是计算机视觉问题」。*

求助方式依旧：跟着写代码；**If in doubt, run the code**，看输入输出；读 docstring（Mac：Shift + Command + Space；Windows 可能是 Control）；搜索、看文档和 Stack Overflow；再不行到课程仓库 Discussions 提问。提问时写 **section 03**、把代码用反引号格式化成代码块，并选 **Q&A** 分类，方便检索和回答。参考笔记本（注释和图片很多）在仓库第 3 章；书版在 learnpytorch.io 的 PyTorch Computer Vision 一节，链接和课外资料也在那里。

### 「只要你能看见，就可能被表述成一个计算机视觉问题」 `[14:17:10]`

![课堂课件：「只要你能看见，就可能被表述成一个计算机视觉问题」](../slides/03_14-20-02.webp)

*课堂课件截图，时间戳 `[14:20:02]`。对应讲解：「「只要你能看见，就可能被表述成一个计算机视觉问题」 ``」。*

例子：

- **二分类**：这张图是牛排还是披萨？（他做的那盘菜，以及和爸爸在咖啡馆吃披萨的照片。）模型从像素里自己学模式，**我们不会手把手告诉它该学什么**，而是给很多示例图。
- **多分类**：寿司、牛排还是披萨；也可以是 100 类。他正在做的应用 **Nutrify**（nutrify.app，当时还很简陋）能识别大约 **100** 种食物：上传鸡翅会得到 chicken wings；上传不是食物的图（例如赛博卡车）会提示没找到食物。背后先判断是不是食物，再判断是哪一种。目标是拍照了解营养信息。各类表现水平不同。
- **目标检测（object detection）**：东西在哪里。他举了自己的车被橙色皮卡（ute）挂车撞了又逃逸的事：邻居监控是黑白的，或许可以训练模型识别这类车。他最终没找到肇事者。
- **分割（segmentation）**：图里不同区域分别是什么。Apple 在 iPhone / iPad 上用类似技术区分人物、肤色、头发、天空等，再分别增强，属于 **计算摄影（computational photography）**。课外可读 Apple 机器学习研究博客（他提到 semantic 相关文章）。这些处理可以在设备上完成。很多公司会公开机器学习研究网站。

### Tesla 也在用 PyTorch 做视觉 `[14:21:48]`

Tesla AI Day 视频很长（约 3 小时），他看过并很喜欢。大约在 **2 小时 1 分 31 秒** 处，能看到类似他们写过的 **与设备无关的代码**，以及 Tesla 自定义的 **Dojo** 芯片。Tesla 用 **PyTorch** 训练支撑自动驾驶软件的模型——当然会按自己的问题来写，但和本课是同一套框架。车上摄像头理解环境，变成抬头显示上的图形（离旁边的车有多近），再用这种感知去规划下一步；例如识别停车标志、两个人、横向驶过的车。想了解视觉还能做什么，可以搜 “what can computer vision be used for” 之类的综述。下一节看典型的输入和输出。

---

## 视觉问题的输入和输出形状 `[14:26:01]` – `[14:36:19]`

![课堂课件：视觉问题的输入和输出形状](../slides/03_14-26-22.webp)

*课堂课件截图，时间戳 `[14:26:22]`。对应讲解：「视觉问题的输入和输出形状」。*

能看见的东西，往往都能变成视觉问题。以 Nutrify 那种「拍照认食物」的多分类为例：图常常是 **宽 224 × 高 224**，再加 **3 个颜色通道（RGB）**。数字图像每个像素通常有红、绿、蓝三个值（24-bit RGB）；偏橙的像素可能红多、蓝绿少。机器学习仍然是把数据表示成数字，典型做法是用 **高、宽、颜色通道** 的张量作为模型输入。许多热门视觉问题已有现成算法；没有就可以自己建。输出要做成问题需要的形状：三类就三个预测概率（寿司、牛排、披萨）。模型也可能判错（他举例第二张图把 **0.81** 的概率给了错误的寿司类）。类别数随问题而定，可以是 5、100、1000。应用再把概率变成「这是寿司，这是相关信息」。机器学习是概率性的，不会永远对；改进办法包括给模型看更多图，让它形成更好的内部表示，以便在没见过的图上表现更好。

无论做分类、检测还是分割，过程都类似：数值编码 → 能拟合该任务的模型 → 把输出做成适合问题的形式。做这件事常用的模型是 **卷积神经网络（CNN）**；其它算法也能用，只是 CNN 通常在图像上表现最好。近年来 **Transformer** 一类架构在图像上也很强。本章先聚焦 CNN。

### 形状必须对齐，通道顺序会惹祸 `[14:30:40]`

![课堂课件：形状必须对齐，通道顺序会惹祸](../slides/03_14-30-52.webp)

*课堂课件截图，时间戳 `[14:30:52]`。对应讲解：「形状必须对齐，通道顺序会惹祸」。*

机器学习的一大问题就是张量形状要对齐。编码后的牛排图可能是 **`[batch_size, height, width, color_channels]`**，例如 `[None, 224, 224, 3]`。`None` 表示 batch size 可设，常见是 **32**；高宽也可改成 512×512（像素更多，信息更多，计算也更重）。**224×224 是常见起点，32 是很常见的 batch size**，也可按硬件和模型改成 64、512 等，一切问题相关。输出形状等于类别数。

还会看到另一种顺序：**通道在前 `[batch, color_channels, height, width]`（CHW / NCHW）**。很多库期望 **通道在后（HWC / NHWC）**；**录制本课时，PyTorch 默认是通道在前**（将来也许会变）。顺序错了就会报错。两种格式表示同一份数据，可以互相转换。长期来看，通道在后可能更高效、更占上风，但这超出本课范围。记住：形状随问题而变。接下来按工作流准备数据、变成张量，会用到 **`torchvision.transforms`**。`[14:34:06]`

![课堂代码或演示界面：形状必须对齐，通道顺序会惹祸](../slides/03_14-35-42.webp)

*课堂代码或演示界面截图，时间戳 `[14:35:42]`。对应讲解：「形状必须对齐，通道顺序会惹祸」。*

一张常见对照可以记成：

| 约定 | 形状示例 | 谁常用 |
| --- | --- | --- |
| **NHWC / 通道在后** | `[N, 224, 224, 3]` | 很多其他库、部分可视化 |
| **NCHW / 通道在前** | `[N, 3, 224, 224]` | **本课时的 PyTorch 默认** |

---

## CNN 是什么：一层层对张量做运算 `[14:36:19]` – `[14:41:32]`

CNN 很擅长从图像里认模式。网上资料很多（例如 Code Basics 的讲解），**最好的资料是你最能懂的那一份**。本课仍是代码优先：他作为机器学习工程师，大约 **99%** 的时间在写代码。注意：这里说的 **CNN 不是那家新闻台，而是卷积网络架构**。

一张「典型、尽量基础」的 CNN 架构表（架构一直在变，这只是一种例子）大致包括：

- **输入层**：`in_channels`、输入形状——输入输出形状必须对齐；
- **卷积层（convolutional layer）**：在图像 / 张量上做 **滑动窗口式的卷积运算**，用权重和偏置发现模式。对应 **`nn.Conv2d`**（处理 2D 数据，例如图像；还有 `Conv1d`、`Conv3d`）。文档里有带偏置项和权重矩阵的公式；原理仍是：每一层都对输入做某种数学运算，一层层走下去，直到变成可用的输出。超参数后面会调到适合他们的问题；
- **隐藏 / 非线性激活**：数据不是直线时，需要直线和非直线一起来建模，常见是 **`nn.ReLU`**；
- **池化层（pooling layer）**：例如 **`nn.MaxPool2d`**，在一个小窗口里取最大值，缩小空间尺寸、保留显著特征；
- **输出层 / 线性层**：把结果压平后再接到 **`nn.Linear`**，变成想要的输出形状（例如 10 类就是 10 个 logit）。

用 `nn.Sequential` 把图像送进这些层，`forward` 返回可再转成类名、接到应用里的张量。**叠 CNN 的方式几乎无限，这张幻灯片只演示一种。** 最好的练习不是盯着纸看，而是 **If in doubt, code it out**。下一节去 Colab 写代码，并先认识视觉相关的库。`[14:41:06]`

![课堂课件：CNN 是什么：一层层对张量做运算](../slides/03_14-41-23.webp)

*课堂课件截图，时间戳 `[14:41:23]`。对应讲解：「CNN 是什么：一层层对张量做运算」。*

---

## PyTorch 里的计算机视觉库 `[14:41:32]` – `[14:51:02]`

![课堂代码或演示界面：PyTorch 里的计算机视觉库](../slides/03_14-44-38.webp)

*课堂代码或演示界面截图，时间戳 `[14:44:38]`。对应讲解：「PyTorch 里的计算机视觉库」。*

![课堂代码或演示界面：PyTorch 里的计算机视觉库](../slides/03_14-48-48.webp)

*课堂代码或演示界面截图，时间戳 `[14:48:48]`。对应讲解：「PyTorch 里的计算机视觉库」。*

去 Colab 新建笔记本，标题类似 **03_pytorch_computer_vision**（视频版带 `_video` 后缀，存在仓库的 `video_notebooks`）。开始写代码前，先认识领域库。核心是 **`torchvision`**，以及从它分出来的模块，再加上通用的数据工具：

- **`torchvision`**：PyTorch 的计算机视觉工具包（数据集、模型、变换等）；
- **`torchvision.datasets`**：现成视觉数据集，以及可自定义数据集的基类；
- **`torchvision.models`**：预训练权重和现成模型——已有模型能解决的问题，可以直接用（迁移学习后面会讲）；
- **`torchvision.transforms`**：把图像变成张量、做数据增强等变换；
- **`torch.utils.data.Dataset`**：PyTorch 数据集的基类；
- **`torch.utils.data.DataLoader`**：在数据集上创建 Python 可迭代对象，便于按批取出数据。

他顺带提到 PyTorch 领域生态里还有 **`torchaudio`**（音频）、**`torchtext`**（文本）、**`torchrec`**（推荐系统，字幕里听成 “torch wre”）、**`torchdata`**（数据管道）、**`torchserve`**（模型服务）以及 **PyTorch XLA**（Accelerated Linear Algebra，面向 TPU 一类设备）。本章只深入 `torchvision`。

课外作业：把这些包各读大约 **10 分钟**（加起来大约一小时），以后会很有帮助。

课堂上他打印了当时的版本：录制时 Colab 大约是 **PyTorch 1.10 或 1.11**，加上对应的 `torchvision`。你现在看到的版本会更新；若官方示例和你的环境不兼容，以报错信息和当前文档为准，并可以到 Discussions 反馈。下一节用这些工具拿一份数据集。

```python
import torch
from torch import nn
import torchvision
from torchvision import datasets
from torchvision.transforms import ToTensor
import matplotlib.pyplot as plt

print(f"PyTorch version: {torch.__version__}\ntorchvision version: {torchvision.__version__}")
```

---

## Fashion-MNIST：用衣服图片练视觉分类 `[14:51:02]` – `[15:15:45]`

![课堂代码或演示界面：Fashion-MNIST：用衣服图片练视觉分类](../slides/03_14-56-14.webp)

*课堂代码或演示界面截图，时间戳 `[14:56:14]`。对应讲解：「Fashion-MNIST：用衣服图片练视觉分类」。*

![课堂代码或演示界面：Fashion-MNIST：用衣服图片练视觉分类](../slides/03_14-57-59.webp)

*课堂代码或演示界面截图，时间戳 `[14:57:59]`。对应讲解：「Fashion-MNIST：用衣服图片练视觉分类」。*

![课堂课件：Fashion-MNIST：用衣服图片练视觉分类](../slides/03_15-05-19.webp)

*课堂课件截图，时间戳 `[15:05:19]`。对应讲解：「Fashion-MNIST：用衣服图片练视觉分类」。*

多数机器学习项目从 **获取数据** 开始。用来演示视觉技术的是 **Fashion-MNIST**：对经典 **MNIST**（手写数字的灰度图，最早常被用来试「计算机能不能认数字」）的一次「翻拍」，改成 **衣服** 的灰度图。来源是 **Zalando Research**。目标：把衣服图像变成数字，再训练模型认出不同款式。MNIST 已经被练得太熟，Fashion-MNIST 稍难一点，但仍是一份适合入门的标准数据。

在 `torchvision.datasets` 里可以直接下载（文档里还有 ImageNet 等，以及自定义数据集的基类）。大致写法：

```python
# Setup training data
train_data = datasets.FashionMNIST(
    root="data",        # 存放位置
    train=True,         # 训练集
    download=True,      # 本地没有就下载
    transform=ToTensor(),       # 图像 → 张量
    target_transform=None,      # 标签暂时不做变换
)

# Setup testing data
test_data = datasets.FashionMNIST(
    root="data",
    train=False,
    download=True,
    transform=ToTensor(),
)
```

### 输入输出形状，以及 10 个类别名 `[15:05:43]` 之前

图像是 **28×28** 的灰度图（**1** 个颜色通道）。`ToTensor()` 会把像素从通常的 **0–255** 缩放到 **0.0–1.0** 的 `float32`，并且按 PyTorch 习惯排成 **通道在前**，单张形状是 **`[1, 28, 28]`**。10 个类别，所以模型输出形状是 **10**。

训练集 **60,000** 张，测试集 **10,000** 张。可以用 `len(train_data)`、`len(test_data)`、`train_data[0]`、`train_data.classes` / `train_data.class_to_idx` 确认。官方笔记本和课堂上用的类别名是：

```python
class_names = [
    "T-shirt/top",  # 0
    "Trouser",      # 1
    "Pullover",     # 2
    "Dress",        # 3
    "Coat",         # 4
    "Sandal",       # 5
    "Shirt",        # 6
    "Sneaker",      # 7
    "Bag",          # 8
    "Ankle boot",   # 9
]
```

`class_to_idx` 就是上面这些名字到整数标签的字典。成为「和数据做朋友」的一部分，就是检查输入输出形状，并 **visualize**。

### 可视化时最常见的形状坑 `[15:05:43]` – `[15:15:45]`

![课堂课件：可视化时最常见的形状坑](../slides/03_15-07-14.webp)

*课堂课件截图，时间戳 `[15:07:14]`。对应讲解：「可视化时最常见的形状坑」。*

![课堂代码或演示界面：可视化时最常见的形状坑](../slides/03_15-13-30.webp)

*课堂代码或演示界面截图，时间戳 `[15:13:30]`。对应讲解：「可视化时最常见的形状坑」。*

取 `train_data[0]` 会得到 `(image, label)`。如果直接 `plt.imshow(image)`，matplotlib 不接受通道在前的 `[1, 28, 28]`（课堂上报过类似 **invalid shape** 的错——这又是机器学习里最常见的形状问题）。处理办法：

- 用 **`image.squeeze()`** 去掉通道维，得到 `[28, 28]`，再 `plt.imshow(..., cmap="gray")`；或
- 用 **`image.permute(1, 2, 0)`** 变成通道在后（彩色图时更常用）。

建议再随机画一个 **4×4** 或类似网格，多看几张样本。他现场注意到 **Pullover（套头衫）和 Shirt（衬衫）看起来很像**，后面混淆矩阵里这两类也确实容易互相认错——先用眼睛发现难点，再让数字验证。

输入形状写成带 batch 的话，类似 **`[N, 1, 28, 28]`（NCHW）**，N 是可设的 batch size。

---

## 为什么要用 DataLoader，以及怎样按 batch 取数据 `[15:15:45]` – `[15:35:46]`

![课堂代码或演示界面：为什么要用 DataLoader，以及怎样按 batch 取数据](../slides/03_15-20-25.webp)

*课堂代码或演示界面截图，时间戳 `[15:20:25]`。对应讲解：「为什么要用 DataLoader，以及怎样按 batch 取数据」。*

![课堂课件：为什么要用 DataLoader，以及怎样按 batch 取数据](../slides/03_15-22-00.webp)

*课堂课件截图，时间戳 `[15:22:00]`。对应讲解：「为什么要用 DataLoader，以及怎样按 batch 取数据」。*

6 万张图、10 类。先想一个和第 2 章有关的问题：这些衣服能不能只用直线（纯线性模型）建模，还是需要非线性？不必现在回答，后面可以做实验，也可以自己先跳去搭模型。

现在数据还是 PyTorch `Dataset`。下一步往往是把数据变成 **batch / mini-batch**。不一定非要一次看完全部 6 万张——算力（例如一块大约 10GB 显存的 GPU）可能一次装不下那么多图。这份数据其实算小的（28×28，6 万张在深度学习尺度上并不大），也许能一次装下，但他们仍按惯例拆开。

两个主要理由：

1. **计算更高效**：一次只看一批，例如 **32** 张（batch size 可改，**32 是很好的起点**，也很常见）；
2. 每个 epoch 里会 **更频繁地更新梯度**（写训练循环时会更有体会）：60000 张若一次吃完，一个 epoch 只更新 1 次；按 32 张一批，一个 epoch 大约更新 **1875** 次。

训练数据常设 **`shuffle=True`**，以免数据按某种顺序排列时模型学到错误的顺序模式。测试集通常 **`shuffle=False`**（评估时顺序稳定、可复现）。还有 `num_workers`、sampler 等参数，先用起来再深入。

```python
from torch.utils.data import DataLoader

BATCH_SIZE = 32

train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              shuffle=True)
test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             shuffle=False)

print(f"DataLoaders: {train_dataloader, test_dataloader}")
print(f"Length of train_dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
print(f"Length of test_dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")
```

计算可以对上：

- **60,000 / 32 = 1,875**，所以训练 DataLoader 长度是 **1875** 个 batch（自动字幕里曾听成 “18875”，以除法和屏幕为准，就是 **1875**）；
- **10,000 / 32 = 312.5**，不能整除，最后一个 batch 不足 32 张，所以测试 DataLoader 长度是 **313** 个 batch。

取出一个 batch，检查形状：

```python
train_features_batch, train_labels_batch = next(iter(train_dataloader))
# 图像: [32, 1, 28, 28] ；标签: [32]
print(train_features_batch.shape, train_labels_batch.shape)
```

下一步：搭一个基准模型（baseline）。`[15:23:13]` / `[15:35:46]`

![课堂代码或演示界面：为什么要用 DataLoader，以及怎样按 batch 取数据](../slides/03_15-26-41.webp)

*课堂代码或演示界面截图，时间戳 `[15:26:41]`。对应讲解：「为什么要用 DataLoader，以及怎样按 batch 取数据」。*

![课堂代码或演示界面：为什么要用 DataLoader，以及怎样按 batch 取数据](../slides/03_15-31-51.webp)

*课堂代码或演示界面截图，时间戳 `[15:31:51]`。对应讲解：「为什么要用 DataLoader，以及怎样按 batch 取数据」。*

![课堂代码或演示界面：为什么要用 DataLoader，以及怎样按 batch 取数据](../slides/03_15-35-31.webp)

*课堂代码或演示界面截图，时间戳 `[15:35:31]`。对应讲解：「为什么要用 DataLoader，以及怎样按 batch 取数据」。*

---

## 搭建基准模型：先压平再接线性层 `[15:35:46]` – `[15:50:35]`

![课堂代码或演示界面：搭建基准模型：先压平再接线性层](../slides/03_15-41-01.webp)

*课堂代码或演示界面截图，时间戳 `[15:41:01]`。对应讲解：「搭建基准模型：先压平再接线性层」。*

![课堂代码或演示界面：搭建基准模型：先压平再接线性层](../slides/03_15-45-12.webp)

*课堂代码或演示界面截图，时间戳 `[15:45:12]`。对应讲解：「搭建基准模型：先压平再接线性层」。*

机器学习工作流里，先做一个 **尽量简单、但还能工作的基准（baseline）**，再通过实验去改进。一上来就上很深的网络，既难调试，也容易 **过拟合（overfitting）**——把训练数据记得太死，到没见过的测试数据上反而差。

图像是 `[N, 1, 28, 28]` 的 2D（再加通道），而 **`nn.Linear` 期望得到特征向量**。所以基准模型的第一步是 **`nn.Flatten()`**：把每张图压成长度为 **28×28=784** 的向量。可以先用一个小例子验证：

```python
flatten_model = nn.Flatten()
x = train_features_batch[0]          # [1, 28, 28]
output = flatten_model(x)            # [1, 784]
print(x.shape, output.shape)
```

然后把压平后的向量送进两层线性层。完整的基准模型（官方笔记本里的名字是 **`FashionMNISTModelV0`**）：

```python
class FashionMNISTModelV0(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),  # [N, 1, 28, 28] → [N, 784]
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
        )

    def forward(self, x):
        return self.layer_stack(x)

torch.manual_seed(42)
model_0 = FashionMNISTModelV0(
    input_shape=784,          # 28*28
    hidden_units=10,          # 先用很小的隐藏单元，保持基准简单
    output_shape=len(class_names),  # 10
)
# 第一个实验刻意放在 CPU 上，方便后面和 GPU 比速度
model_0.to("cpu")
```

注意：这个基准 **没有非线性（没有 ReLU）**，就是两层线性变换。他后来说，这份衣服数据上，纯线性已经能到八十多的准确率，说明问题没有圆环数据那么「非直线不可」。

可以用 `model_0` 直接对一个 batch 做一次前向，确认输出形状是 **`[32, 10]`**（每张图 10 个 logit）。如果这里就报错，多半是 `in_features` 不是 784，或者忘了 `Flatten`。

---

## 多分类损失、优化器和准确率 `[15:50:35]` – `[16:01:14]`

![课堂代码或演示界面：多分类损失、优化器和准确率](../slides/03_15-51-37.webp)

*课堂代码或演示界面截图，时间戳 `[15:51:37]`。对应讲解：「多分类损失、优化器和准确率」。*

![课堂代码或演示界面：多分类损失、优化器和准确率](../slides/03_15-57-27.webp)

*课堂代码或演示界面截图，时间戳 `[15:57:27]`。对应讲解：「多分类损失、优化器和准确率」。*

![课堂代码或演示界面：多分类损失、优化器和准确率](../slides/03_16-00-18.webp)

*课堂代码或演示界面截图，时间戳 `[16:00:18]`。对应讲解：「多分类损失、优化器和准确率」。*

这是 **10 类分类**，损失用 **`nn.CrossEntropyLoss()`**（内部会把 logit 做 softmax 再算负对数似然，所以模型输出保持为 **原始 logit**，不要在 `forward` 里先 softmax）。优化器先用入门级的 **`torch.optim.SGD`**，学习率 **`lr=0.1`**（比第 1 章线性回归里常用的 0.01 更大，因为这是不同的问题和模型）。

评估指标用 **准确率（accuracy）**：预测对的比例。第 2 章写过 `accuracy_fn`，也可以从课程仓库的 **`helper_functions.py`** 里取，或使用 **`torchmetrics`**。课堂上他演示了文档链接有时会失效（“torch metrics 的链接怎么打不开了”），但库本身还在。自己写的版本通常是：

```python
def accuracy_fn(y_true, y_pred):
    """计算预测标签和真实标签相等的百分比。"""
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100
    return acc

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model_0.parameters(), lr=0.1)
```

注意：`accuracy_fn` 期望的是 **标签**（0–9 的整数），不是 logit。所以评估时要先 **`y_pred.argmax(dim=1)`**，在类别维上取最大 logit 的下标。

---

## 计时：比较以后在 CPU / GPU 上跑得有多快 `[16:01:14]` – `[16:06:59]`

![课堂代码或演示界面：计时：比较以后在 CPU / GPU 上跑得有多快](../slides/03_16-05-13.webp)

*课堂代码或演示界面截图，时间戳 `[16:05:13]`。对应讲解：「计时：比较以后在 CPU / GPU 上跑得有多快」。*

后面会在不同设备上训练不同模型，所以先写一个小计时函数。用 Python 的 **`timeit.default_timer()`**（比 `time.time()` 更适合测量代码片段）：

```python
from timeit import default_timer as timer

def print_train_time(start: float, end: float, device: torch.device = None):
    """打印并返回一段计算的耗时（秒）。"""
    total_time = end - start
    print(f"Train time on {device}: {total_time:.3f} seconds")
    return total_time
```

可以先拿两行连续的 `timer()` 试一下：间隔极短，打印出来会是一个很小的数，用来确认函数工作。真正计时要把 **`start` 放在训练循环前，`end` 放在循环后**。

他还提醒：训练时间 **强依赖硬件**。你屏幕上的秒数不必和他一模一样；要比的是 **同一台机器上不同实验的相对快慢**。

---

## 写下训练 / 测试循环并评估基准 `[16:06:59]` – `[16:41:43]`

数据已经按 batch 来了，所以训练循环比第 1、2 章多一层：**外层走 epoch，内层走 DataLoader 里的每一个 batch**。损失和准确率是 **按 batch 累加，再除以 batch 个数**，得到这个 epoch 的平均值。

他建议先只训练 **3 个 epoch**：如果 30 秒到一分钟内就能跑完，出了问题也不会浪费太多时间；以后再改成 100 个 epoch 不迟。进度条用 **`tqdm.auto` 的 `tqdm`**。为了可复现，循环前设 **`torch.manual_seed(42)`**。

### 训练循环逐步拆开 `[16:06:59]` – `[16:28:35]`

![课堂代码或演示界面：训练循环逐步拆开](../slides/03_16-09-03.webp)

*课堂代码或演示界面截图，时间戳 `[16:09:03]`。对应讲解：「训练循环逐步拆开」。*

![课堂代码或演示界面：训练循环逐步拆开](../slides/03_16-13-28.webp)

*课堂代码或演示界面截图，时间戳 `[16:13:28]`。对应讲解：「训练循环逐步拆开」。*

![课堂代码或演示界面：训练循环逐步拆开](../slides/03_16-22-44.webp)

*课堂代码或演示界面截图，时间戳 `[16:22:44]`。对应讲解：「训练循环逐步拆开」。*

![课堂代码或演示界面：训练循环逐步拆开](../slides/03_16-24-49.webp)

*课堂代码或演示界面截图，时间戳 `[16:24:49]`。对应讲解：「训练循环逐步拆开」。*

课堂上按这个骨架写（和官方笔记本一致）：

```python
from tqdm.auto import tqdm

torch.manual_seed(42)
train_time_start_on_cpu = timer()

epochs = 3

for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n-------")
    ### 训练
    train_loss = 0
    for batch, (X, y) in enumerate(train_dataloader):
        model_0.train()
        # 1. 前向传播（得到 logit）
        y_pred = model_0(X)
        # 2. 计算这个 batch 的损失，并累加
        loss = loss_fn(y_pred, y)
        train_loss += loss
        # 3. 优化器清梯度
        optimizer.zero_grad()
        # 4. 反向传播
        loss.backward()
        # 5. 更新参数
        optimizer.step()

        if batch % 400 == 0:
            print(f"Looked at {batch * len(X)}/{len(train_dataloader.dataset)} samples")

    # 这个 epoch 上，平均每个 batch 的训练损失
    train_loss /= len(train_dataloader)

    ### 测试
    test_loss, test_acc = 0, 0
    model_0.eval()
    with torch.inference_mode():
        for X, y in test_dataloader:
            test_pred = model_0(X)
            test_loss += loss_fn(test_pred, y)
            test_acc += accuracy_fn(y_true=y, y_pred=test_pred.argmax(dim=1))
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)

    print(f"\nTrain loss: {train_loss:.5f} | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%\n")

train_time_end_on_cpu = timer()
total_train_time_model_0 = print_train_time(
    start=train_time_start_on_cpu,
    end=train_time_end_on_cpu,
    device=str(next(model_0.parameters()).device),
)
```

几个要点：

- **`model_0.train()` / `model_0.eval()`**：训练时打开 dropout、batch norm 等训练行为（这个基准模型其实还没有这些层，但养成习惯）；评估时关掉。
- **测试要用 `torch.inference_mode()`**（或旧的 `torch.no_grad()`），不追踪梯度，更快、更省内存。
- 每 400 个 batch 打印一次「已经看过多少张」：0 / 12800 / 25600 / 38400 / 51200（都是 `400*32` 的倍数），直到 60000。
- 用 `next(model_0.parameters()).device` 可以查参数现在在 CPU 还是 CUDA，作为计时函数的 `device` 参数。

### 基准模型在课堂上的数字 `[16:28:35]` – `[16:32:13]`

三个 epoch 跑完后，他对照屏幕说：

- 打印里会看到「先看了 0/60000 张，再看了约 12,000/60,000 张……」；
- 最后一个 epoch（零起始的 Epoch 2）训练损失大约是 **0.455**，测试损失大约是 **0.4766**；
- 测试准确率「已经相当不错」，口播里他说过 **83.5%**，也顺口对过 **83.4**、**83.6**。他打比方：如果准确率是 **25%** 而不是 **83%**，那就大概写错了；**83** 左右作为基准可以接受；
- 训练时间「大约 **20 秒**出头」，并强调 **强依赖硬件**——你的机器可能更快或更慢，不必追同一个秒数。

官方配套笔记本里，同结构、同样 3 个 epoch、`manual_seed(42)`、在 **CPU** 上保存的一次运行结果是：

| Epoch | Train loss | Test loss | Test acc |
| --- | ---: | ---: | ---: |
| 0 | 0.59039 | 0.50954 | **82.04%** |
| 1 | 0.47633 | 0.47989 | **83.20%** |
| 2 | 0.45503 | 0.47664 | **83.43%** |

训练时间：**Train time on cpu: 32.349 seconds**。和课堂上「大约 20 秒、约 83.5%」同一量级；秒数不同是硬件差异，损失和准确率应非常接近（若你得到的是 25% 而不是 83%，优先查损失、argmax 和 `train()`/`eval()`）。

这个结果就是后面所有实验要试着超越的 **baseline**。

### 写成评估函数 `eval_model` `[16:28:35]` 后段

![课堂代码或演示界面：写成评估函数 `eval_model` `` 后段](../slides/03_16-30-19.webp)

*课堂代码或演示界面截图，时间戳 `[16:30:19]`。对应讲解：「写成评估函数 `eval_model` `` 后段」。*

![课堂代码或演示界面：写成评估函数 `eval_model` `` 后段](../slides/03_16-32-50.webp)

*课堂代码或演示界面截图，时间戳 `[16:32:50]`。对应讲解：「写成评估函数 `eval_model` `` 后段」。*

![课堂代码或演示界面：写成评估函数 `eval_model` `` 后段](../slides/03_16-38-50.webp)

*课堂代码或演示界面截图，时间戳 `[16:38:50]`。对应讲解：「写成评估函数 `eval_model` `` 后段」。*

为了以后比较多个模型，他把「在某个 DataLoader 上算平均损失和准确率」收成函数，返回一个字典：

```python
def eval_model(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               accuracy_fn):
    """返回模型在 data_loader 上的结果字典。"""
    loss, acc = 0, 0
    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            y_pred = model(X)
            loss += loss_fn(y_pred, y)
            acc += accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))
        loss /= len(data_loader)
        acc /= len(data_loader)
    return {
        "model_name": model.__class__.__name__,
        "model_loss": loss.item(),
        "model_acc": acc,
    }

model_0_results = eval_model(
    model=model_0,
    data_loader=test_dataloader,
    loss_fn=loss_fn,
    accuracy_fn=accuracy_fn,
)
```

官方笔记本这次调用的结果是：

```text
{'model_name': 'FashionMNISTModelV0',
 'model_loss': 0.47663894295692444,
 'model_acc': 83.42651757188499}
```

课堂上他读到的是：**准确率 83.4%，损失约 0.47**。这个字典后面会和 `model_1`、`model_2` 的结果拼成一张表。

---

## 把评估函数写成与设备无关，并加上非线性（`model_1`） `[16:41:43]` – `[17:29:54]`

### 设备无关代码，以及 `eval_model` 的一个坑 `[16:41:43]` – `[16:45:40]`

![课堂代码或演示界面：设备无关代码，以及 `eval_model` 的一个坑](../slides/03_16-43-00.webp)

*课堂代码或演示界面截图，时间戳 `[16:43:00]`。对应讲解：「设备无关代码，以及 `eval_model` 的一个坑」。*

从这里开始写 **device-agnostic code**：

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

第一个 `eval_model` **没有把 `X`、`y` 搬到模型所在设备**。基准模型在 CPU 上时看不出来；一旦模型在 GPU、数据还在 CPU，前向就会报设备不匹配。修复方式是给函数加 `device` 参数，并在循环里写 `X, y = X.to(device), y.to(device)`，同时 `model.to(device)`。这是本章一个非常具体的工程坑：评估函数也必须和训练循环一样搬数据。

### 带非线性的 FashionMNISTModelV1 `[16:45:40]` – `[16:54:53]`

![课堂代码或演示界面：带非线性的 FashionMNISTModelV1](../slides/03_16-48-30.webp)

*课堂代码或演示界面截图，时间戳 `[16:48:30]`。对应讲解：「带非线性的 FashionMNISTModelV1」。*

![课堂代码或演示界面：带非线性的 FashionMNISTModelV1](../slides/03_16-53-01.webp)

*课堂代码或演示界面截图，时间戳 `[16:53:01]`。对应讲解：「带非线性的 FashionMNISTModelV1」。*

他问：衬衫、包、鞋子是不是一定要非线性才能建模？基准模型没有非线性，已经能在 100 张里大约对 **83** 张，说明纯线性也不差。但他们仍做第二个实验：加上 **ReLU**，并且把模型放到 **GPU** 上（如果有的话）。

```python
class FashionMNISTModelV1(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU(),  # 课堂上 / 官方笔记本里，最后一层后面也跟了一个 ReLU
        )

    def forward(self, x: torch.Tensor):
        return self.layer_stack(x)

torch.manual_seed(42)
model_1 = FashionMNISTModelV1(
    input_shape=784,
    hidden_units=10,
    output_shape=len(class_names),
).to(device)
```

损失和优化器与基准相同：`CrossEntropyLoss` + `SGD(lr=0.1)`，但 **`optimizer` 必须绑在 `model_1.parameters()` 上**，不要复用 `model_0` 的优化器。

关于最后那个 ReLU：它会出现在官方笔记本和课堂代码里。ReLU 会把负数变成 0，而 CrossEntropy 需要的是可以为负的 **logit**。这可能是这个模型后来 **往往赢不过基准** 的原因之一；课堂上他的结论是「加上非线性、放到 GPU，并不自动等于更好」，并没有把责任单独钉在这一个 ReLU 上。笔记里保留代码原样，解释仅作提醒。

### 把训练 / 测试循环收成 `train_step` 和 `test_step` `[16:54:53]` – `[17:13:32]`

![课堂代码或演示界面：把训练 / 测试循环收成 `train_step` 和 `test_step](../slides/03_16-56-26.webp)

*课堂代码或演示界面截图，时间戳 `[16:56:26]`。对应讲解：「把训练 / 测试循环收成 `train_step` 和 `test_step」。*

![课堂代码或演示界面：把训练 / 测试循环收成 `train_step` 和 `test_step](../slides/03_17-00-46.webp)

*课堂代码或演示界面截图，时间戳 `[17:00:46]`。对应讲解：「把训练 / 测试循环收成 `train_step` 和 `test_step」。*

![课堂代码或演示界面：把训练 / 测试循环收成 `train_step` 和 `test_step](../slides/03_17-06-07.webp)

*课堂代码或演示界面截图，时间戳 `[17:06:07]`。对应讲解：「把训练 / 测试循环收成 `train_step` 和 `test_step」。*

![课堂代码或演示界面：把训练 / 测试循环收成 `train_step` 和 `test_step](../slides/03_17-11-37.webp)

*课堂代码或演示界面截图，时间戳 `[17:11:37]`。对应讲解：「把训练 / 测试循环收成 `train_step` 和 `test_step」。*

写第三个模型之前，先把循环函数化，避免复制粘贴。两个函数都接收 `model`、`data_loader`、`loss_fn`、`accuracy_fn` 和 `device`；`train_step` 还要 `optimizer`。

```python
def train_step(model: torch.nn.Module,
               data_loader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer: torch.optim.Optimizer,
               accuracy_fn,
               device: torch.device = device):
    train_loss, train_acc = 0, 0
    model.to(device)
    model.train()
    for batch, (X, y) in enumerate(data_loader):
        X, y = X.to(device), y.to(device)
        y_pred = model(X)
        loss = loss_fn(y_pred, y)
        train_loss += loss
        train_acc += accuracy_fn(y_true=y, y_pred=y_pred.argmax(dim=1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    train_loss /= len(data_loader)
    train_acc /= len(data_loader)
    print(f"Train loss: {train_loss:.5f} | Train accuracy: {train_acc:.2f}%")

def test_step(data_loader: torch.utils.data.DataLoader,
              model: torch.nn.Module,
              loss_fn: torch.nn.Module,
              accuracy_fn,
              device: torch.device = device):
    test_loss, test_acc = 0, 0
    model.to(device)
    model.eval()
    with torch.inference_mode():
        for X, y in data_loader:
            X, y = X.to(device), y.to(device)
            test_pred = model(X)
            test_loss += loss_fn(test_pred, y)
            test_acc += accuracy_fn(y_true=y, y_pred=test_pred.argmax(dim=1))
        test_loss /= len(data_loader)
        test_acc /= len(data_loader)
        print(f"Test loss: {test_loss:.5f} | Test accuracy: {test_acc:.2f}%\n")
```

注意与基准循环的两个差别：**每一步都把 batch 搬到 `device`**；训练循环也开始累加并打印 **train accuracy**。测试不必每个 epoch 都做，有人每隔 5 或 10 个 epoch 测一次；本课为了演示，每个 epoch 都测。

### 在 GPU 上训练 `model_1`，结果往往赢不过基准 `[17:13:32]` – `[17:29:54]`

![课堂代码或演示界面：在 GPU 上训练 `model_1`，结果往往赢不过基准](../slides/03_17-17-32.webp)

*课堂代码或演示界面截图，时间戳 `[17:17:32]`。对应讲解：「在 GPU 上训练 `model_1`，结果往往赢不过基准」。*

![课堂代码或演示界面：在 GPU 上训练 `model_1`，结果往往赢不过基准](../slides/03_17-20-42.webp)

*课堂代码或演示界面截图，时间戳 `[17:20:42]`。对应讲解：「在 GPU 上训练 `model_1`，结果往往赢不过基准」。*

![课堂代码或演示界面：在 GPU 上训练 `model_1`，结果往往赢不过基准](../slides/03_17-24-48.webp)

*课堂代码或演示界面截图，时间戳 `[17:24:48]`。对应讲解：「在 GPU 上训练 `model_1`，结果往往赢不过基准」。*

![课堂代码或演示界面：在 GPU 上训练 `model_1`，结果往往赢不过基准](../slides/03_17-29-08.webp)

*课堂代码或演示界面截图，时间戳 `[17:29:08]`。对应讲解：「在 GPU 上训练 `model_1`，结果往往赢不过基准」。*

同样 **3 个 epoch**、同样 `tqdm`、同样在循环外包计时。他现场第一次跑漏了 `loss_fn` 参数，报错后补上再跑。

```python
torch.manual_seed(42)
train_time_start_on_gpu = timer()

epochs = 3
for epoch in tqdm(range(epochs)):
    print(f"Epoch: {epoch}\n---------")
    train_step(data_loader=train_dataloader,
               model=model_1,
               loss_fn=loss_fn,
               optimizer=optimizer,
               accuracy_fn=accuracy_fn)
    test_step(data_loader=test_dataloader,
              model=model_1,
              loss_fn=loss_fn,
              accuracy_fn=accuracy_fn)

train_time_end_on_gpu = timer()
total_train_time_model_1 = print_train_time(
    start=train_time_start_on_gpu,
    end=train_time_end_on_gpu,
    device=device,
)
```

官方配套笔记本在 **CUDA** 上保存的一次运行：

| Epoch | Train loss | Train acc | Test loss | Test acc |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.09199 | 61.34% | 0.95636 | **65.00%** |
| 1 | 0.78101 | 71.93% | 0.72227 | **73.91%** |
| 2 | 0.67027 | 75.94% | 0.68500 | **75.02%** |

- 用修复后的 `eval_model` 汇总：**`FashionMNISTModelV1`，loss 0.6850009，acc 75.01997%**；
- 训练时间：**Train time on cuda: 36.878 seconds**。

课堂上的结论与此一致：**加上 ReLU、放到 GPU，这个第二实验常常并没有打败基准（约 83%）**，测试准确率大概落在 **七十出头**。时间也不一定更快——模型参数量、数据规模、以及 CPU↔GPU 的搬运都会影响；Fashion-MNIST 这种小图，搬运开销有时会把 GPU 的计算优势吃掉。他借此强调：**实验是为了比较，不是为了预设「更复杂就更好」**。下一个实验改用真正为图像设计的 CNN。

（若要在 GPU 模型上重跑 `eval_model`，记得用带 `device` 参数的版本，否则会再踩设备不匹配的坑。）

---

## 第三个实验：改用卷积神经网络 `[17:29:54]` – `[17:38:28]`

![课堂代码或演示界面：第三个实验：改用卷积神经网络](../slides/03_17-34-48.webp)

*课堂代码或演示界面截图，时间戳 `[17:34:48]`。对应讲解：「第三个实验：改用卷积神经网络」。*

前面两个模型都是「先 `Flatten` 再线性层」，把图像当成一长串像素。CNN 的想法不同：用 **卷积核（kernel / filter）** 在高和宽上滑动，就地寻找局部模式（边缘、纹理、更复杂的形状）。

推荐课外打开 **CNN Explainer**：https://poloclub.github.io/cnn-explainer/ 。这是一个可以在浏览器里点的 TinyVGG 演示，能看见每层的激活。本课第三个模型就是 **尽量复现 CNN Explainer 上的 TinyVGG 结构**，再应用到 Fashion-MNIST（Explainer 用的是彩色小图，这里是 28×28 灰度，只需改输入通道和类别数）。

选模型时可以记一条经验（课上幻灯片也有类似的「What model should I use?」思路）：

- 结构化数据：往往先试类似 XGBoost 的算法，或简单的线性 / MLP；
- 非结构化数据（图像、音频、文本）：深度学习、尤其是针对该模态的架构（图像上就是 CNN，后来还有 Vision Transformer）通常更合适。

本章的第三个实验就是：同一份 Fashion-MNIST，换上 CNN，看它能不能既超过基准准确率，又在可接受的时间内训完。

---

## 按「块」搭建 TinyVGG 风格的 CNN（`model_2`） `[17:38:28]` – `[18:27:32]`

### 搭建 `FashionMNISTModelV2` `[17:38:28]` – `[17:58:26]`

![课堂代码或演示界面：搭建 `FashionMNISTModelV2](../slides/03_17-40-39.webp)

*课堂代码或演示界面截图，时间戳 `[17:40:39]`。对应讲解：「搭建 `FashionMNISTModelV2」。*

![课堂代码或演示界面：搭建 `FashionMNISTModelV2](../slides/03_17-44-39.webp)

*课堂代码或演示界面截图，时间戳 `[17:44:39]`。对应讲解：「搭建 `FashionMNISTModelV2」。*

![课堂代码或演示界面：搭建 `FashionMNISTModelV2](../slides/03_17-49-49.webp)

*课堂代码或演示界面截图，时间戳 `[17:49:49]`。对应讲解：「搭建 `FashionMNISTModelV2」。*

![课堂代码或演示界面：搭建 `FashionMNISTModelV2](../slides/03_17-53-49.webp)

*课堂代码或演示界面截图，时间戳 `[17:53:49]`。对应讲解：「搭建 `FashionMNISTModelV2」。*

![课堂代码或演示界面：搭建 `FashionMNISTModelV2](../slides/03_17-58-20.webp)

*课堂代码或演示界面截图，时间戳 `[17:58:20]`。对应讲解：「搭建 `FashionMNISTModelV2」。*

结构拆成两个 **卷积块（conv block）** 再加分类头：

- 每个块里：`Conv2d → ReLU → Conv2d → ReLU → MaxPool2d`；
- 输入通道：Fashion-MNIST 是灰度，**`in_channels=1`**；隐藏通道数继续用 **`hidden_units=10`**，保持和前面实验同一量级，便于比较；
- 卷积核 **`kernel_size=3`**（3×3 的小正方形在图上滑），**`stride=1`**，**`padding=1`**（`same` 填充，卷积后高宽不变；`padding=0` 即 `valid` 会缩小）；
- 池化 **`MaxPool2d(kernel_size=2, stride=2)`**，高宽大约减半：28→14→7；
- 分类头：`Flatten` 之后接 `Linear`。两个块各减半一次，特征图是 **10 × 7 × 7**，所以线性层的 `in_features=hidden_units*7*7`。这个数字 **不要硬背**，下面会用假数据一步步打印形状得出来——这是本章最重要的形状调试习惯。

```python
class FashionMNISTModelV2(nn.Module):
    """复现 CNN Explainer 的 TinyVGG：https://poloclub.github.io/cnn-explainer/"""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_units,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, out_channels=hidden_units,
                      kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 7 * 7,
                      out_features=output_shape),
        )

    def forward(self, x: torch.Tensor):
        x = self.block_1(x)
        # print(x.shape)  # 调试时打开
        x = self.block_2(x)
        # print(x.shape)
        x = self.classifier(x)
        return x

torch.manual_seed(42)
model_2 = FashionMNISTModelV2(
    input_shape=1,
    hidden_units=10,
    output_shape=len(class_names),
).to(device)
```

### 逐步看懂 `nn.Conv2d` `[17:58:26]` – `[18:13:36]`

![课堂代码或演示界面：逐步看懂 `nn.Conv2d](../slides/03_18-02-40.webp)

*课堂代码或演示界面截图，时间戳 `[18:02:40]`。对应讲解：「逐步看懂 `nn.Conv2d」。*

![课堂代码或演示界面：逐步看懂 `nn.Conv2d](../slides/03_18-10-10.webp)

*课堂代码或演示界面截图，时间戳 `[18:10:10]`。对应讲解：「逐步看懂 `nn.Conv2d」。*

![课堂代码或演示界面：逐步看懂 `nn.Conv2d](../slides/03_18-12-10.webp)

*课堂代码或演示界面截图，时间戳 `[18:12:10]`。对应讲解：「逐步看懂 `nn.Conv2d」。*

不要只把卷积当成黑盒。课堂上他单独建一个 `nn.Conv2d`，用随机张量喂进去看形状怎么变。关键超参数：

- **`in_channels`**：输入的颜色/特征通道。灰度图是 1，RGB 是 3；上一层如果已经是 10 个特征图，这里就是 10；
- **`out_channels`**：这一层要学多少个卷积核（也就是输出多少张特征图）；
- **`kernel_size`**：滑动窗口边长，3 表示 3×3。也可以写成元组 `(3, 3)`；
- **`stride`**：每次滑动的步长，默认 1；
- **`padding`**：在边缘补零，好让输出高宽和输入相同（`padding=1` 配 `kernel_size=3` 时通常如此）。

可以自己试：

```python
torch.manual_seed(42)
# 一张假的灰度图：[batch, channels, H, W]
random_image = torch.randn(size=(1, 1, 28, 28))
conv_layer = nn.Conv2d(in_channels=1, out_channels=10, kernel_size=3, stride=1, padding=1)
conv_output = conv_layer(random_image)
print(conv_output.shape)  # 常见结果：[1, 10, 28, 28]（padding=1 时高宽不变）
```

把 `padding` 改成 0，高宽会变小（28→26，因为 3×3 核在没有填充时「吃掉」边缘）。把 `stride` 改成 2，高宽大约减半。这些都是后面调试 `in_features` 对不上时要回来查的东西。

内部的权重形状大致是 **`[out_channels, in_channels, kernel_H, kernel_W]`**，可以用 `conv_layer.weight.shape`、`conv_layer.bias.shape` 查看。每个输出通道有一个偏置。

### 逐步看懂 `nn.MaxPool2d`，以及 7×7 从哪来 `[18:13:36]` – `[18:27:32]`

![课堂代码或演示界面：逐步看懂 `nn.MaxPool2d`，以及 7×7 从哪来](../slides/03_18-16-51.webp)

*课堂代码或演示界面截图，时间戳 `[18:16:51]`。对应讲解：「逐步看懂 `nn.MaxPool2d`，以及 7×7 从哪来」。*

![课堂代码或演示界面：逐步看懂 `nn.MaxPool2d`，以及 7×7 从哪来](../slides/03_18-24-26.webp)

*课堂代码或演示界面截图，时间戳 `[18:24:26]`。对应讲解：「逐步看懂 `nn.MaxPool2d`，以及 7×7 从哪来」。*

```python
max_pool_layer = nn.MaxPool2d(kernel_size=2)
# 接在上面的卷积输出之后，高宽大约减半
print(max_pool_layer(conv_output).shape)
```

`MaxPool2d(2)` 在 2×2 窗口里取最大值，默认 `stride` 等于 `kernel_size`，所以 28×28 → 14×14。再经过第二个卷积块的池化：14×14 → **7×7**。通道数仍是 `hidden_units`（10）。于是压平后的向量长度是 **10×7×7=490**，这就是分类头 `nn.Linear` 的 `in_features`。

调试建议（他也在 `forward` 里留了注释掉的 `print`）：

1. 做一张和真实数据同形状的假输入，例如 `torch.randn(1, 1, 28, 28).to(device)`；
2. 逐步通过 `block_1`、`block_2`，打印形状；
3. 最后通过 `classifier`。如果这里报 `mat1 and mat2 shapes cannot be multiplied`，几乎一定是 `hidden_units*7*7` 写错了——可能是 `padding` 不同导致不是 7×7，按打印出的形状改 `in_features` 即可。

对 Fashion-MNIST、上述 `padding=1` + 两次 `MaxPool2d(2)` 的设置，空间尺寸就是 **7×7**，官方笔记本也写死 `hidden_units*7*7`。

---

## 训练 CNN，比较三个模型，并看最佳模型的预测 `[18:27:32]` – `[19:06:09]`

### 损失、优化器，以及复用 `train_step` / `test_step` `[18:27:32]` – `[18:30:21]`

![课堂课件：损失、优化器，以及复用 `train_step` / `test_step](../slides/03_18-28-31.webp)

*课堂课件截图，时间戳 `[18:28:31]`。对应讲解：「损失、优化器，以及复用 `train_step` / `test_step」。*

CNN 仍然是 10 类分类，损失还是 **`nn.CrossEntropyLoss()`**，优化器还是 **`SGD(lr=0.1)`**，但要绑到 **`model_2.parameters()`**。直接复用刚才写好的 `train_step` 和 `test_step`——这就是把循环函数化的好处。

```python
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params=model_2.parameters(), lr=0.1)
```

### 训练 `model_2` 的课堂上数字 `[18:30:21]` – `[18:38:25]`

![课堂代码或演示界面：训练 `model_2` 的课堂上数字](../slides/03_18-30-47.webp)

*课堂代码或演示界面截图，时间戳 `[18:30:47]`。对应讲解：「训练 `model_2` 的课堂上数字」。*

![课堂代码或演示界面：训练 `model_2` 的课堂上数字](../slides/03_18-36-47.webp)

*课堂代码或演示界面截图，时间戳 `[18:36:47]`。对应讲解：「训练 `model_2` 的课堂上数字」。*

同样 3 个 epoch、同样 `manual_seed(42)`、同样计时。课堂上他看到：**第一个 epoch 的测试准确率就已经不错，而且在往上爬，看起来已经超过基准**；训练时间口播约为 **41.979747 秒**（「41.979747 thereabout seconds」），并再次说明「你屏幕上不必完全一样，硬件不同很正常」。

官方配套笔记本在 **CUDA** 上保存的一次运行：

| Epoch | Train loss | Train acc | Test loss | Test acc |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.59302 | 78.41% | 0.39771 | **86.01%** |
| 1 | 0.36149 | 87.00% | 0.35713 | **87.00%** |
| 2 | 0.32354 | 88.28% | 0.32857 | **88.38%** |

- `eval_model` 汇总：**`FashionMNISTModelV2`，loss 0.3285697，acc 88.37859%**；
- 训练时间：**Train time on cuda: 44.250 seconds**（和课堂上约 **41.98 秒**同一量级）。

也就是说，只训练 3 个 epoch，TinyVGG 风格的 CNN 测试准确率已经大约 **88%**，明显高于基准的约 **83%**，也明显高于带 ReLU 的线性模型约 **75%**。

### 三张表放在一起比较 `[18:38:25]` – `[18:45:59]`

![课堂代码或演示界面：三张表放在一起比较](../slides/03_18-41-17.webp)

*课堂代码或演示界面截图，时间戳 `[18:41:17]`。对应讲解：「三张表放在一起比较」。*

![课堂代码或演示界面：三张表放在一起比较](../slides/03_18-45-42.webp)

*课堂代码或演示界面截图，时间戳 `[18:45:42]`。对应讲解：「三张表放在一起比较」。*

他把三个结果字典收进 pandas `DataFrame`，再加一列训练时间：

```python
import pandas as pd

compare_results = pd.DataFrame([model_0_results, model_1_results, model_2_results])
compare_results["training_time"] = [
    total_train_time_model_0,
    total_train_time_model_1,
    total_train_time_model_2,
]
```

官方笔记本保存的对照表是：

| model_name | model_loss | model_acc | training_time（秒） |
| --- | ---: | ---: | ---: |
| FashionMNISTModelV0 | 0.476639 | **83.426518** | 32.349（CPU） |
| FashionMNISTModelV1 | 0.685001 | **75.019968** | 36.878（CUDA） |
| FashionMNISTModelV2 | 0.328570 | **88.378594** | 44.250（CUDA） |

课堂上他做的权衡是：CNN 大约多花 **10 秒**，换来大约 **5 个百分点** 的准确率（83% → 88%）。在这份相对简单的「玩具」数据上，这点时间完全值得；换成更大的图像、更深的网，就要重新权衡。也可以把准确率画成条形图，更直观。

记住比较时的公平性：三个实验都是 **3 个 epoch、hidden_units=10、同一份 DataLoader、同类损失和 SGD(lr=0.1)**。V0 在 CPU，V1/V2 在 GPU，所以时间不能当成「架构本身慢多少」的纯净测量，只能当作「这一次实验墙钟时间」。

### 用最佳模型做随机预测并画图 `[18:45:59]` – `[19:06:09]`

![课堂代码或演示界面：用最佳模型做随机预测并画图](../slides/03_18-51-18.webp)

*课堂代码或演示界面截图，时间戳 `[18:51:18]`。对应讲解：「用最佳模型做随机预测并画图」。*

![课堂代码或演示界面：用最佳模型做随机预测并画图](../slides/03_18-56-08.webp)

*课堂代码或演示界面截图，时间戳 `[18:56:08]`。对应讲解：「用最佳模型做随机预测并画图」。*

![课堂代码或演示界面：用最佳模型做随机预测并画图](../slides/03_18-59-13.webp)

*课堂代码或演示界面截图，时间戳 `[18:59:13]`。对应讲解：「用最佳模型做随机预测并画图」。*

![课堂代码或演示界面：用最佳模型做随机预测并画图](../slides/03_19-04-14.webp)

*课堂代码或演示界面截图，时间戳 `[19:04:14]`。对应讲解：「用最佳模型做随机预测并画图」。*

`model_2` 胜出。写一个 `make_predictions`：对一组单张样本做前向，把 logit 变成概率。

```python
def make_predictions(model: torch.nn.Module, data: list, device: torch.device = device):
    pred_probs = []
    model.eval()
    with torch.inference_mode():
        for sample in data:
            sample = torch.unsqueeze(sample, dim=0).to(device)  # [1, 1, 28, 28]
            pred_logit = model(sample)
            # 单张图时 softmax 在 dim=0；有 batch 维时通常在类别维 dim=1
            pred_prob = torch.softmax(pred_logit.squeeze(), dim=0)
            pred_probs.append(pred_prob.cpu())
    return torch.stack(pred_probs)
```

然后用 `random.seed(42)` 从 `test_data` 抽 **9** 张，画 3×3 网格：真标签和预测标签写在标题里，预测错的用不同颜色标出。官方笔记本里第一张抽到的是标签 **5（Sandal）**，形状 `[1, 28, 28]`。你会看到大多数是对的，偶尔有一张把 Shirt 认成 Pullover（或相反）——和前面用眼睛看数据时的直觉一致。

预测标签由 `pred_probs.argmax(dim=1)` 得到（这里 `pred_probs` 的形状是 `[9, 10]`）。

---

## 混淆矩阵，以及保存最好的模型 `[19:06:09]` – `[19:40:22]`

![课堂代码或演示界面：混淆矩阵，以及保存最好的模型](../slides/03_19-25-50.webp)

*课堂代码或演示界面截图，时间戳 `[19:25:50]`。对应讲解：「混淆矩阵，以及保存最好的模型」。*

### 准备 `torchmetrics` 和 `mlxtend` `[19:06:09]` – `[19:21:40]`

![课堂代码或演示界面：准备 `torchmetrics` 和 `mlxtend](../slides/03_19-09-04.webp)

*课堂代码或演示界面截图，时间戳 `[19:09:04]`。对应讲解：「准备 `torchmetrics` 和 `mlxtend」。*

![课堂代码或演示界面：准备 `torchmetrics` 和 `mlxtend](../slides/03_19-17-19.webp)

*课堂代码或演示界面截图，时间戳 `[19:17:19]`。对应讲解：「准备 `torchmetrics` 和 `mlxtend」。*

![课堂代码或演示界面：准备 `torchmetrics` 和 `mlxtend](../slides/03_19-19-09.webp)

*课堂代码或演示界面截图，时间戳 `[19:19:09]`。对应讲解：「准备 `torchmetrics` 和 `mlxtend」。*

**混淆矩阵（confusion matrix）** 是一张「真类别 × 预测类别」的表，能看出哪两类最容易互相认错，比单独一个准确率更有信息。课堂上用 **`torchmetrics`** 算矩阵，用 **`mlxtend.plotting.plot_confusion_matrix`** 画得更漂亮。

安装时他特别叮嘱版本：`mlxtend` 要装他用的那一档（口播里提到过 **0.19.0 / 0.21.0** 附近的版本；他现场还说过要确认 **0.1.0**，更像是口误或指其中某一依赖，**以当时屏幕上的 `pip install` 和能成功画图为准**）。如果运行时重启了 Colab，**Run all 可能在中途停下**，需要把安装单元格放到前面，或再手动跑一遍后面的单元格。

做法大纲：

1. 用 `model_2` 对 **整个测试集** 做预测，得到与真实标签同长度的一维预测标签（注意搬到同一设备，最后 `.cpu()`）；
2. `torchmetrics.ConfusionMatrix`（任务是 `multiclass`，`num_classes=10`）算出 10×10 矩阵；
3. `plot_confusion_matrix` 画出来，并把 `class_names` 作为坐标刻度。

对角线上的数字是预测正确的数量；偏离对角线的格子就是混淆。Fashion-MNIST 上，**Shirt / T-shirt/top / Pullover / Coat** 这类「上衣」经常互相认错，鞋子类之间有时也会混，而 **Trouser、Bag** 通常比较干净——和抽查可视化时的感觉一致。

若不想用这两个库，也可以自己用 `sklearn.metrics.confusion_matrix` 或纯 PyTorch 统计，原理相同。

### 保存并加载 `model_2` `[19:28:45]` – `[19:40:22]`

![课堂代码或演示界面：保存并加载 `model_2](../slides/03_19-30-10.webp)

*课堂代码或演示界面截图，时间戳 `[19:30:10]`。对应讲解：「保存并加载 `model_2」。*

![课堂代码或演示界面：保存并加载 `model_2](../slides/03_19-32-40.webp)

*课堂代码或演示界面截图，时间戳 `[19:32:40]`。对应讲解：「保存并加载 `model_2」。*

![课堂代码或演示界面：保存并加载 `model_2](../slides/03_19-38-36.webp)

*课堂代码或演示界面截图，时间戳 `[19:38:36]`。对应讲解：「保存并加载 `model_2」。*

确认 `model_2` 最好之后，按第 1 章的方式保存 **`state_dict`**（只存参数，不存整个 pickle 对象，更安全、也更灵活）：

```python
from pathlib import Path

MODEL_PATH = Path("models")
MODEL_PATH.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "03_pytorch_computer_vision_model_2.pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

print(f"Saving model to: {MODEL_SAVE_PATH}")
torch.save(obj=model_2.state_dict(), f=MODEL_SAVE_PATH)
```

加载时：新建一个 **同样结构** 的 `FashionMNISTModelV2` 实例，再 `load_state_dict`，然后搬到目标设备：

```python
loaded_model_2 = FashionMNISTModelV2(input_shape=1, hidden_units=10, output_shape=10)
loaded_model_2.load_state_dict(torch.load(f=MODEL_SAVE_PATH))
loaded_model_2.to(device)
```

用同一个 `eval_model` 在测试集上评估，确认 **加载后的 `model_loss` / `model_acc` 和保存前几乎一样**（官方笔记本里两次都是 loss **0.3285697**、acc **88.37859%**）。如果对不上，多半是：建模型时超参数写错、忘了 `to(device)`、或加载了别的文件。

较新的 PyTorch 对 `torch.load` 会建议设置 `weights_only=True`（默认行为在变）。这是版本差异，课录制时可能还没有这条警告；功能上加载 `state_dict` 即可。

---

## 第 3 章小结、练习与课外资料 `[19:40:22]` – `[19:46:34]`

![课堂代码或演示界面：第 3 章小结、练习与课外资料](../slides/03_19-42-56.webp)

*课堂代码或演示界面截图，时间戳 `[19:42:56]`。对应讲解：「第 3 章小结、练习与课外资料」。*

一起写了很多视觉代码，可以按这条清单自查是否都亲手跑过：

- 参考笔记本和 learnpytorch.io 第 3 章书版；
- 认识 `torchvision`、`datasets`、`transforms`、`DataLoader`；
- 下载 **Fashion-MNIST**（60,000 / 10,000，28×28 灰度，10 类），处理 **通道在前** 的可视化坑；
- 用 **batch size = 32** 得到 **1875 / 313** 个 batch；
- 基准模型：`Flatten` + 两层线性，CPU 上 3 个 epoch，测试准确率约 **83.4%–83.5%**（官方保存值 **83.43%**，损失 **0.4766**）；
- 计时函数、带 batch 的训练/测试循环、`eval_model` 以及它的 **设备坑**；
- `model_1`：加上 ReLU 并放到 GPU，往往 **赢不过基准**（官方保存值约 **75.02%**）；
- 把循环收成 `train_step` / `test_step`；
- 复现 CNN Explainer 的 **TinyVGG**：`Conv2d` + `ReLU` + `MaxPool2d` 两个块，用假数据打印出 **10×7×7**；
- `model_2` 测试准确率约 **88.4%**（官方保存值 **88.38%**，损失 **0.3286**），大约多花 10 秒换大约 5 个百分点；
- 随机 9 张预测图、混淆矩阵、保存并加载 `state_dict`，加载后指标与保存前一致。

请再花时间点 CNN Explainer，把卷积在浏览器里看懂。他提到这一段课外大约再花 **20 分钟** 很值得。

练习和 Extra curriculum 在 **https://www.learnpytorch.io/03_pytorch_computer_vision/** 末尾，仓库 `extras/exercises` 与 `extras/solutions` 里也有模板。练习里常见的方向包括：再训练更长时间、调整 `hidden_units`、在 GPU 上重训基准模型做公平比较、自己写混淆矩阵等。**先自己做再看解答。**

第 3 章到此结束。下一章进入 **自定义数据集（Custom Datasets）**，不再用内置的 Fashion-MNIST，而是加载自己的图片文件夹。

---

