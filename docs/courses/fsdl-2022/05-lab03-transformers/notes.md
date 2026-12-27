# FSDL 2022｜Lab 03: Transformers and Paragraphs 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——如何从 GitHub / Colab 或本地机器打开 **Lab 03**，文字识别模型 **ResnetTransformer** 的 **`forward`** 如何用 **ResNet 编码图像**、再用 **Transformer 解码器自回归地逐个生成字符**，包装它的 **TransformerLitModel** 在训练时为什么不用 `forward` 而调用 **`teacher_forward`**（**teacher forcing**），以及这种“**一次解码整段序列**”为什么是 Transformer 可扩展的关键；随后看 **IAM Paragraphs** 手写段落数据，理解为什么需要**固定尺寸输入、可变长度输出**；最后在 GPU 上用 **自动混合精度** 和 **限制 batch 数** 跑一次短训练，读懂模型摘要、进度条、**character error rate（CER）** 和 checkpoint，并了解两道练习：**梯度累积** 与 **过拟合单个 batch**。重点已用**加粗**标出。
>
> 关键 notebook、代码、数据样例和训练输出截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 03: Transformers and Paragraphs (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=lsWLgQyaeik |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表中的 **第 5** 集） |
| 时长 | **10:43**（**643.1** 秒） |
| 上传 | **2022-08-11**；频道 **The Full Stack** |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 配套 notebook | [Lab 03 Colab](https://fsdl.me/lab03-colab)（屏幕上的 notebook 名 **lab03_transformers.ipynb**） |
| 代码仓库 | https://fsdl.me/2022-repo-labs （屏幕上的仓库名 **full-stack-deep-learning/fsdl-text-recognizer-2022-labs**） |
| 本地安装说明 | http://fsdl.me/2022-local-setup |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Getting started with Lab 03 |
| 01:43 | The Resnet Transformer and the Transformer LitModel |
| 04:31 | Training the Resnet Transformer to read paragraphs of text |
| 09:17 | Exercises |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。字幕从 **00:00** 连续覆盖到约 **10:40**，口播过程没有缺段。专名和数字以**屏幕为准**；口播与屏幕不一致的地方见文末「数字核对与口播勘误」。

**画面说明**：截图均为源视频**完整 16:9** 帧，**1920×1080**，没有裁切。右下角圆形讲者摄像头属于原画面，予以保留。约 **05:36** 页面向下快速滚过构造模型和查看 ResNet 编码的几个单元，随后又回到数据样例；这一小段按它停留时能看到的单元记录。

---

## 目录

1. [开场：进入 Lab 03](#1-开场进入-lab-03)
2. [ResnetTransformer 的 forward：推理时的自回归解码](#2-resnettransformer-的-forward推理时的自回归解码)
3. [TransformerLitModel：训练时的 teacher_forward](#3-transformerlitmodel训练时的-teacher_forward)
4. [用 Transformer 读段落：IAM Paragraphs 数据](#4-用-transformer-读段落iam-paragraphs-数据)
5. [训练 ResNetTransformer](#5-训练-resnettransformer)
6. [Exercises：梯度累积与过拟合单个 batch](#6-exercises梯度累积与过拟合单个-batch)
7. [工程经验](#7-工程经验)
8. [数字核对与口播勘误](#8-数字核对与口播勘误)
9. [本集关键链接速查](#9-本集关键链接速查)
10. [附录：本集时间线](#10-附录本集时间线)

---

## 1. 开场：进入 Lab 03

![开场：讲者在终端监控画面前介绍 Lab 03](slides/01_intro_speaker.webp)

**00:00** 讲者开场：**大家好，欢迎回到 Full Stack Deep Learning 2022 版的实验课。我们现在来到第三个实验（lab three）。** 这一节要介绍 **Transformer 架构**，以及文字识别系统里会用到的 **ResNet Transformer 模型**，并把它应用到**手写文本段落**上。

开场画面是讲者的圆形摄像头叠在终端壁纸上。壁纸里能看到 `htop` 进程列表和 `nvidia-smi` 等监控输出。这只是背景，不是本集讲解内容。

![GitHub 仓库页，左下角叠加大号链接 fsdl.me/2022-repo-labs](slides/02_github_repo_link_overlay.webp)

和之前的实验一样，**从 labs 的 GitHub 仓库开始**。屏幕左下角叠加大号橙色链接 **fsdl.me/2022-repo-labs**。仓库页面上能看到：

- **full-stack-deep-learning/fsdl-text-recognizer-2022-labs**，标记 **Public**
- 分支 **main**，**1 branch**，**0 tags**
- 最近一次提交是 **charlesfrye** 的 **updates pre-labs, speeds up colab install**，共 **35 commits**
- 右侧 About：**Complete deep learning project developed in Full Stack Deep Learning 2022 edition. Generated automatically from** https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022
- **43 stars**，**3 watching**，**11 forks**
- Languages：**Jupyter Notebook 77.6%**，**Python 22.1%**，**Makefile 0.3%**
- 根目录可见 `.github`、`data/raw`、`lab01`、`lab02`、`lab03`、`requirements`、`setup`，以及 `README.md` 等
- README 标题：**Full Stack Deep Learning Fall 2022 Labs**

![README 底部的 Colab 徽章，红色箭头指向 Lab 03 的 Open in Colab](slides/03_readme_colab_badges.webp)

讲者说：如果在 **Colab** 上运行实验，**滚动到页面底部，点击这个打开 Colab 的链接**。README 底部写着 **Click the badges below to access individual lab notebooks on Colab**，列出的实验是：

| 行 | 实验 |
| --- | --- |
| Lab 00 | Overview |
| Lab 01 | Deep Neural Networks in PyTorch |
| Lab 02a | PyTorch Lightning |
| Lab 02b | Training a CNN on Synthetic Handwriting Data |
| Lab 03 | Transformers and Paragraphs |

屏幕上的**红色箭头指向 Lab 03 那一行的 Open in Colab 徽章**。

![本地终端，提示符 ~/fsdl/fsdl-text-recognizer-2022-labs，已执行 conda activate fsdl-text-recognizer-2022](slides/04_conda_activate.webp)

讲者接着说，他也想展示**在自己的机器上运行实验**是什么样子。画面切到一台**带 GPU 的 Linux 机器**上的终端：提示符是 **`~/fsdl/fsdl-text-recognizer-2022-labs`**，tmux 状态栏显示会话 **[lab03]**。已经执行：

```bash
conda activate fsdl-text-recognizer-2022
```

讲者说已经**激活了课程的 conda 环境 fsdl-text-recognizer-2022**，并提醒：**确保你已经按本地安装说明（local setup instructions）准备好**。

![Jupyter 启动日志：Serving notebooks from local directory，运行在 http://0.0.0.0:11701/](slides/05_jupyter_launch.webp)

然后**启动 Jupyter 服务**。讲者说：如果机器连着屏幕，浏览器应该会自动打开；否则同样去看本地开发环境的安装说明，了解怎样把 Jupyter 跑起来。终端里输入的命令和日志是：

```text
$ jupyter notebook --port 11701 --ip 0.0.0.0
[I ... ] Serving notebooks from local directory: /home/charles/fsdl/fsdl-text-recognizer-2022-labs
[I ... ] 0 active kernels
[I ... ] The Jupyter Notebook is running at:
[I ... ] http://0.0.0.0:11701/
[I ... ] No web browser found: could not locate runnable browser.
```

![Jupyter 文件浏览器根目录：data、lab01、lab02、lab03、requirements、setup](slides/06_jupyter_file_browser.webp)

浏览器打开 Jupyter 文件列表，地址栏是 **73.162.106.180:11701/tree**。根目录下的文件夹有 **data**、**lab01**、**lab02**、**lab03**、**requirements**、**setup**。

![lab03/notebooks 目录：lab01_pytorch.ipynb、lab02a_lightning.ipynb、lab02b_cnn.ipynb、lab03_transformers.ipynb、bootstrap.py](slides/07_lab03_notebooks.webp)

讲者说：**从仓库根目录进入 lab 3 的 notebooks，打开 transformers notebook**，也就是这次新增的 **Lab 3 notebook**。目录 `lab03/notebooks` 里能看到：

- `lab01_pytorch.ipynb`
- `lab02a_lightning.ipynb`
- `lab02b_cnn.ipynb`
- **`lab03_transformers.ipynb`**
- `bootstrap.py`

![notebook 顶部：Lab 03: Transformers and Paragraphs，What You Will Learn，Setup 与 In [1] 安装单元](slides/08_notebook_title_setup.webp)

打开后是 notebook 顶部。标题 **Lab 03: Transformers and Paragraphs**，**What You Will Learn** 列出三点：

- **The fundamental reasons why the Transformer is such a powerful and popular architecture**
- **Core intuitions for the behavior of Transformer architectures**
- **How to use a convolutional encoder and a Transformer decoder to recognize entire paragraphs of text**

**Setup** 部分写着：如果在 Google Colab 上运行，下面的单元会完成完整的环境安装，**大约需要三分钟**。安装单元 **In [1]** 开头是 `lab_idx = 3`，其中会下载 `https://fsdl.me/gist-bootstrap` 到 `bootstrap.py`，再切换到对应实验目录，并打开 `%autoreload 2` 和 `%matplotlib inline`。

![安装单元执行后的输出，路径末尾是 lab3，下面是 Why Transformers? 标题](slides/09_setup_cell_executed.webp)

讲者强调：**一定要先运行第一个安装单元（setup cell），并且在通读 notebook 时总体上从上到下依次运行各个单元。** 安装单元执行后，`!pwd` 的输出路径末尾是 **lab3**。下面就是 **Why Transformers?** 标题和它的开头几段。

讲者说明本实验的范围：

- 这个实验会讲 **Transformer 架构用于序列建模的一些核心思想**，包括**为什么在过去几年里，Transformer 在序列建模上已经在很大程度上取代了循环神经网络（RNN）**。
- 但和之前的概览视频一样，**他会把重点放在这个实验中涉及 FSDL text recognizer 代码库的部分**，尤其是**后续实验会用到的组件**。

notebook 里 “Why Transformers?” 之后关于为什么不用卷积、为什么不用 RNN 等理论小节，**视频没有逐段讲解**，而是直接跳到了模型代码。

---

## 2. ResnetTransformer 的 forward：推理时的自回归解码

**01:43** 讲者说：这个实验引入的最重要的东西之一，是一个新模型——**Resnet Transformer**。它用一个**小的 ResNet 编码输入图像**，再用一个 **Transformer 把图像解码成一个序列**。

![forward 之前的说明：编码器一次性产生编码，解码器使用 softmax 和 argmax 之后的输出](slides/10_forward_explanation.webp)

notebook 在展示 `forward` 之前先对照 Transformer 结构图：

- 页脚说明：原始 Transformer 是 **encoder/decoder** 结构；很多大语言模型（例如 **GPT**）是 **decoder only**；这个实验跨模态使用 Transformer，所以需要一个显式的编码器。
- **先看编码器（图的左侧）**：**某个位置的编码是之前所有输入的函数，但不是之前那些编码的函数**；编码是**“一次性全部”产生的（all at once）**。
- **解码器（图的右侧）使用的是经过 `softmax` 和 `argmax` 之后处理过的输出。** notebook 说：我们可以得到那些输出，再把它们处理成 embedding，就像在循环架构中那样。事实上，**这种单向地运行 Transformer 的方式**，正是**识别字符的模型 `ResnetTransformer` 的 `.forward` 方法里发生的事情**。

接着 notebook 写着 **Let's look at that forward method and connect it to the diagram**，并运行：

```python
from text_recognizer.models import ResnetTransformer

ResnetTransformer.forward??
```

讲解输出框里的说明：

- **`.encode` 最先发生**——这是图的左侧。
- 编码器原则上可以是任何能产生定长向量序列的东西，但这里是一个来自 **torchvision** 的 **ResNet** 实现。
- 然后**开始迭代地在序列上向前走**。
- **把注意力集中在代码的前几行。我们应用 `.decode`**——也就是图的右侧——作用在目前为止的输出上。
- 一旦得到新的 `output`，就对 `output` 应用 **`.argmax`**，把它变成对某个具体 token 的预测。
- 这个预测的 token **被加到目前为止的输出 token 末尾**，然后循环继续。
- **这样运行时，模型看起来很像循环架构**：我们把模型自己的输出再喂回模型，用来生成下一个值。这类模型也称为 **autoregressive models（自回归模型）**，因为我们会预测（就像在我们自己的输出上做 auto）输出。
- **但 Transformer 被设计成在训练时比 RNN 更可扩展地训练**，不一定是在推理时运行得更可扩展；而我们这个案例里，**模型的 `.forward` 是在推理时调用的**。
- **我们来看看训练时会发生什么**，查看用来训练 Transformer 模型的 `LightningModule` **`TransformerLitModel`** 的 `training_step`。

讲者的口播：**来看看这个 Resnet Transformer 的 forward 方法。如果你直接调用模型，被调用的就是它。** `forward` 方法**以图像为输入**，**返回一串类别标签**，这些标签**可以解释为输入图像中的一串字符**。

![ResnetTransformer.forward 源码上半部分：签名、encode、初始化 start token、解码循环](slides/11_forward_pager_top.webp)

分页器里 `forward` 的上半部分：

```python
Signature: ResnetTransformer.forward(self, x: torch.Tensor) -> torch.Tensor
Source:
def forward(self, x: torch.Tensor) -> torch.Tensor:
    """Autoregressively produce sequences of labels from input images.

    Parameters
    ----------
    x
        (B, Ch, H, W) image, where Ch == 1 or Ch == 3

    Returns
    -------
    output_tokens
        (B, Sy) with elements in [0, C-1] where C is num_classes
    """
    B = x.shape[0]
    S = self.max_output_length
    x = self.encode(x)  # (Sx, B, E)

    output_tokens = (torch.ones((B, S)) * self.padding_token).type_as(x).long()  # (B, Sy)
    output_tokens[:, 0] = self.start_token  # Set start token
    for Sy in range(1, S):
        y = output_tokens[:, :Sy]  # (B, Sy)
        output = self.decode(x, y)  # (Sy, B, C)
        output = torch.argmax(output, dim=-1)  # (Sy, B)
        output_tokens[:, Sy] = output[-1]  # Set the last output token
```

![ResnetTransformer.forward 源码下半部分：提前停止、把结束符之后的位置设为 padding、返回](slides/12_forward_pager_bottom.webp)

下半部分：

```python
        # Early stopping of prediction loop to speed up prediction
        if ((output_tokens[:, Sy] == self.end_token) | (output_tokens[:, Sy] == self.padding_token)).all():
            break

    # Set all tokens after end or padding token to be padding
    for Sy in range(1, S):
        ind = (output_tokens[:, Sy - 1] == self.end_token) | (output_tokens[:, Sy - 1] == self.padding_token)
        output_tokens[ind, Sy] = self.padding_token

    return output_tokens  # (B, Sy)
File:      ~/fsdl/fsdl-text-recognizer-2022-labs/lab03/text_recognizer/models/resnet_transformer.py
Type:      function
```

讲者说，他只看这段代码里**最重要的部分**：

1. **在这里编码输入**，这一步**由 ResNet 完成**。想了解细节，可以去看 `encode` 方法。
2. **然后开始一个循环**：沿着序列长度循环，**把当前的输出和编码后的输入一起送进 Transformer 解码器**，也就是这里的 **`self.decode`** 调用。
3. 其余代码只是**一边生成一边把输出追加进去**，并在 **batch 中所有序列都到达结尾时停止**。

**这就是 Transformer 模型在推理（inference）期间的运行方式。** 但 Transformer 最重要的特点之一是：**它们在推理时和训练时的运行方式不同。** 这个差异可以从 **transformer lit model** 看出来。

代码里的形状标注值得记住：

- 输入图像 `x` 是 **(B, Ch, H, W)**，通道数 **Ch == 1 或 Ch == 3**。
- `self.encode(x)` 之后，`x` 变成 **(Sx, B, E)**：序列长度在前，batch 在中间，embedding 维度在后。
- `output_tokens` 是 **(B, Sy)**，先全部填成 **padding_token**，第 0 个位置设为 **start_token**。
- `self.decode(x, y)` 返回 **(Sy, B, C)**，再沿最后一维 `argmax` 得到 **(Sy, B)**，只取**最后一个位置** `output[-1]` 写入 `output_tokens[:, Sy]`。
- 当 batch 中**每个样本**在当前位置都是 **end_token 或 padding_token** 时，提前 `break`。
- 循环结束后，再把**结束符或 padding 之后的所有位置**统一设为 **padding_token**，保证输出整齐。

---

## 3. TransformerLitModel：训练时的 teacher_forward

讲者说：**transformer lit model 是包在我们基础 PyTorch 模块外面的 Lightning 模块，让我们能够训练它。**

![training_step 分页器：截断反向传播说明，以及调用 teacher_forward 的源码](slides/13_training_step_source.webp)

notebook 运行：

```python
from text_recognizer.lit_models import TransformerLitModel

TransformerLitModel.training_step??
```

讲者提醒：**这个 `training_step` 方法，就是 PyTorch Lightning 在训练的每一步会调用的方法。** 分页器向下滚到 `training_step` 的实际源码。在源码上方，分页器还显示了 Lightning 文档里关于截断反向传播（truncated back-propagation through time）的说明：

```python
# Truncated back-propagation through time
def training_step(self, batch, batch_idx, hiddens):
    # hiddens are the hidden states from the previous truncated backprop step
    out, hiddens = self.lstm(data, hiddens)
    loss = ...
    return {"loss": loss, "hiddens": hiddens}
```

`training_step` 自己的源码是：

```python
def training_step(self, batch, batch_idx):
    x, y = batch
    logits = self.teacher_forward(x, y[:, :-1])
    loss = self.loss_fn(logits, y[:, 1:])
    self.log("train/loss", loss)
    outputs = {"loss": loss}
    return outputs
File:      ~/fsdl/fsdl-text-recognizer-2022-labs/lab03/text_recognizer/lit_models/transformer.py
Type:      function
```

讲者指出：**它取出同时包含输入图像和真实标签（ground truth labels）的那个 batch，把这两样东西都传给 `teacher_forward` 方法。** 也就是说，**这里用的不是普通的 `forward` 方法。**

对应的切片含义：

- **`y[:, :-1]`**：真实序列**去掉最后一个 token**，作为解码器的输入。
- **`y[:, 1:]`**：真实序列**去掉第一个 token**，作为预测目标。
- 这样每个位置预测的是**下一个** token，损失是 **`self.loss_fn(logits, y[:, 1:])`**，并记录为 **`train/loss`**。

notebook 在单元格下面写着：**Notice that we call `.teacher_forward` on the inputs, instead of `model.forward`.**

![teacher_forward 源码：encode、用 y 做一次 decode、permute 成 (B, C, Sy)](slides/14_teacher_forward_source.webp)

接着 notebook 说 **Let's look at `.teacher_forward`**，并运行 `TransformerLitModel.teacher_forward??`。源码是：

```python
Signature: TransformerLitModel.teacher_forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor
Source:
def teacher_forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Uses provided sequence y as guide for non-autoregressive encoding-decoding of x.

    Parameters
    ----------
    x
        Batch of images to be encoded. See self.model.encode for shape information.
    y
        Batch of ground truth output sequences.

    Returns
    -------
    torch.Tensor
        (B, C, Sy) logits
    """
    x = self.model.encode(x)
    output = self.model.decode(x, y)  # (Sy, B, C)
    return output.permute(1, 2, 0)  # (B, C, Sy)
File:      ~/fsdl/fsdl-text-recognizer-2022-labs/lab03/text_recognizer/lit_models/transformer.py
Type:      function
```

讲者说：**看看 `teacher_forward` 有什么不同。最重要的区别是，`teacher_forward` 的签名里同时有输入和真实标签。**

- **这显然是推理时做不到的**，因为推理时**没有真实标签**。
- **但当我们有真实标签时，运行 Transformer 的过程就简单得多**：只要**编码输入**，然后在解码这一步**用真实标签代替模型自己的输出去解码**。

这就是所谓的 **teacher forcing**。文档字符串直接写明：它**用提供的序列 `y` 作为引导，对 `x` 做非自回归（non-autoregressive）的编码—解码**。notebook 还注明 **Teacher forcing was originally developed for RNNs**。

讲者把这一点称为 Transformer 的**“秘方”（secret sauce）**，或者说**让 Transformer 架构真正可扩展的最重要因素之一**：

- 这里的 **`decode` 调用是一次性全部完成的**，**没有被展开成一个 for 循环**。
- 因此它**非常适合并行化**。
- 而且这是**沿着一个序列的长度方向做并行**，**不只是跨 batch 的并行，也不只是模型计算本身的并行**。

对比一下两种运行方式：

| | 推理：`ResnetTransformer.forward` | 训练：`TransformerLitModel.teacher_forward` |
| --- | --- | --- |
| 解码器输入 | **模型自己之前生成的输出** | **真实标签 `y`** |
| 生成方式 | **for 循环逐个位置生成** | **一次 `decode` 得到所有位置** |
| 是否需要真实标签 | 不需要 | **需要** |
| 并行性 | 序列位置之间有先后依赖 | **可以沿序列长度并行** |

---

## 4. 用 Transformer 读段落：IAM Paragraphs 数据

**04:31** 讲者说：这个实验里还有**更多关于 Transformer 架构的信息**，以及一些关于它如何工作、它和循环架构关系的直觉。他想聚焦的是：**怎样用这个架构来训练我们的文字识别系统。**

**在这里使用这种架构的主要原因，是我们希望对固定尺寸的输入得到可变长度的输出。** 我们希望**把输入有多大**和**输出有多大****解耦**。之前看过的**多层感知机（全连接）架构**和**卷积架构**都**做不到这一点**。

![Using Transformers to read paragraphs of text：LineCNNSimple 回顾、IAMParagraphs 加载与数据集统计](slides/15_iam_paragraphs_dataset.webp)

notebook 标题是 **Using Transformers to read paragraphs of text**。文字说明：

- **Lab 02b 里用于文本识别的简单卷积模型，只能处理清晰分隔的字符。** 它的做法是**滑动一个 LeNet 风格的 CNN 经过图像，每一步预测一个字符**。
- 对应单元：

```python
import text_recognizer.data

emnist_lines = text_recognizer.data.EMNISTLines()
line_cnn = text_recognizer.models.LineCNNSimple(emnist_lines.config())
# for sliding, see the for loop over range(S)
line_cnn.forward??
```

- **但不幸的是，手写文本并不是由大小相同、整齐分隔的字符组成的**，所以我们训练的模型应该是为这种数据设计的。
- **现在我们有了更好的模型，就可以用更好的数据**：来自 **IAM Handwriting database** 的**段落**。
- 这个单元用 **`LightningDataModule`** 下载并预处理数据，把结果写入磁盘，然后启动 `DataLoader` 给我们提供 batch。
- **在普通机器上第一次运行可能要花几分钟**，大部分时间花在解压数据上。之后再运行时，这些耗时操作不会重复。

加载数据的单元 **In [18]**：

```python
iam_paragraphs = text_recognizer.data.IAMParagraphs()
iam_paragraphs.prepare_data()
iam_paragraphs.setup()
xs, ys = next(iter(iam_paragraphs.val_dataloader()))
iam_paragraphs
```

运行时打印警告 **IAMParagraphs.setup(None): Loading IAM paragraph regions and lines...**，输出 **Out[18]**：

```text
IAM Paragraphs Dataset
Num classes: 84
Input dims : (1, 576, 640)
Output dims: (682, 1)
Train/val/test sizes: 1087, 220, 232
Train Batch x stats: (torch.Size([128, 1, 576, 640]), torch.float32, tensor(0.), tensor(0.0373), tensor(0.1005), tensor(1.))
Train Batch y stats: (torch.Size([128, 682]), torch.int64, tensor(1), tensor(83))
```

逐项对照：

| 项目 | 屏幕上的值 | 含义 |
| --- | --- | --- |
| Num classes | **84** | 类别数，包括字符和特殊 token |
| Input dims | **(1, 576, 640)** | 单通道图像，高 **576**、宽 **640** |
| Output dims | **(682, 1)** | 输出序列最长 **682** 个位置 |
| Train/val/test sizes | **1087, 220, 232** | 训练、验证、测试样本数 |
| Train Batch x | **[128, 1, 576, 640]**，**float32** | 一个训练 batch 有 **128** 张图；像素最小 **0.**，均值 **0.0373**，标准差 **0.1005**，最大 **1.** |
| Train Batch y | **[128, 682]**，**int64** | 标签最小 **1**，最大 **83** |

**输入图像的尺寸是固定的 (1, 576, 640)**，而**输出序列的长度可以变化**，最长到 **682**。这正是讲者说的“固定尺寸输入、可变长度输出”。

![第一条段落样例：Some thought that the result would be all sorts of horrible illnesses … Box Tunnel](slides/16_paragraph_sample_1.webp)

讲者说：**来看看我们的一些数据，就知道为什么需要这一点。这个单元从 batch 里随机抽取元素并展示出来。** 展示单元 **In [19]**：

```python
import random
import numpy as np
import wandb

def show(y):
    y = y.detach().cpu()  # bring back from accelerator if it's being used
    return "".join(np.array(iam_paragraphs.mapping)[y]).replace("<P>", "")

idx = random.randint(0, len(xs))

print(show(ys[idx]))
wandb.Image(xs[idx]).image
```

`show` 先把标签张量**从加速器搬回 CPU**，再用 `iam_paragraphs.mapping` 把整数标签映射成字符，拼成字符串，并**去掉填充符 `<P>`**。

第一条样例的文字是：

```text
<S>Some thought that the result would be all
sorts of horrible illnesses brought on by the
confined atmosphere. "The shareholders who travel
by it will be so heartily sick, what with the
foul air, smoke and sulphur, that the mention
of a railway will be worse than Ipecacuanha,"
wrote an anti-railway industrialist when it was
proposed to build the Box Tunnel.<E>
```

下面的图像 **Out[19]** 是同一段文字的手写版本，黑底白字，共八行。序列以 **`<S>`** 开头、以 **`<E>`** 结尾，分别是开始符和结束符。

讲者读了其中一部分：*some thought the result would be all sorts of horrible illnesses brought on by the confined atmosphere. the shareholders who travel by it will be so heartily sick, etc.* 他说：**这张图像里有这一整段文字。**

![第二条段落样例：One of the greatest steps forward that has been made this century … the twentieth century](slides/17_paragraph_sample_2.webp)

**如果再次运行这个单元，得到一个新的输入，可以看到图像尺寸相同，但段落的长度不同。** 第二次抽到的样例（这一次输出编号是 **Out[35]**）：

```text
<S>One of the greatest steps forward that has been
made this century is the way in which illness
of the mind is no longer feared or shunned,
but in fact so differently regarded than
physical illness. There is, nevertheless, a
great deal of tiredness which comes from
no major complication but results from an
inability to deal with life, especially under
the diverse pattern which is the twentieth
century.<E>
```

![第三次段落样例：The most convenient one for the authors has been the text of A. Souter … which text is used](slides/18_paragraph_sample_3.webp)

**再运行一次。** 第三次抽到的样例（输出编号 **Out[36]**）：

```text
<S>The most convenient one for the authors
has been the text of A. Souter. In this
version of the text the fourth Gospel is
printed as just over 1,000 different nouns,
verbs, and other parts of speech occurring
15,695 times in their different grammatical
forms. There are other texts which could
have been used, and (as shown in Table 1)
it is not a matter of the greatest importance
which text is used.<E>
```

![快速滚过的模型构造单元：ResnetTransformer、搬到 GPU、ResNet 编码的一个通道热力图](slides/20_resnet_embedding_channel.webp)

在第三次和第四次样例之间，**约 05:36**，页面向下快速滚过一段构造模型的单元，然后又回到样例。这一小段能看到的内容是：

```python
import text_recognizer.models
rnt = text_recognizer.models.ResnetTransformer(data_config=iam_paragraphs.config())
```

上面的说明写着：**The ResnestTransformer model can run on this data if passed the `.config`**（屏幕上的拼写是 **ResnestTransformer**）。

```python
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
rnt.to(device); xs = xs.to(device); ys = ys.to(device);
```

说明写着：**我们的模型现在已经足够大，即使处理单个输入，也要尽可能利用 GPU 加速，所以如果有 GPU，就把它放到 GPU 上。**

```python
resnet_embedding, = rnt.resnet(xs[idx:idx+1].repeat(1, 3, 1, 1))
# resnet is designed for RGB images, so we replicate the input across channels 3 times
```

说明写着：**首先，只把它送过 ResNet 编码器。** 注释说明：**ResNet 是为 RGB 图像设计的，所以把输入沿通道方向复制 3 次。**

```python
resnet_idx = random.randint(0, len(resnet_embedding))  # re-execute to view a different channel
plt.matshow(resnet_embedding[resnet_idx].detach().cpu(), cmap="Greys_r");
plt.axis("off"); plt.colorbar(fraction=0.05);
```

输出是一张灰度热力图，显示 ResNet 编码的**某一个通道**；右侧色条刻度从 **0** 到 **5**，依次标出 **0、1、2、3、4、5**。注释说**重新执行可以查看另一个通道**。视频在这里没有停留讲解，随后回到数据样例。

![第四条段落样例：Then the whole earth will be His Altar … there is something deficient](slides/19_paragraph_sample_4.webp)

第四次抽到的样例（输出编号 **Out[37]**）：

```text
<S>Then the whole earth will be His Altar. "And it
shall come to pass, if lye shall Hearken
diligently unto my commandments, which I command
you this day, to love the Lord your God, and to
serve Him with all your heart and with all
your soul." This may seem very good, but there
is something deficient.<E>
```

讲者总结：**每次执行这个单元，这些段落的长度都在变化，尽管输入图像的尺寸是相同的。** 因此，**我们的 Transformer 解码器可以从这个编码后的输入产生可变长度的序列。**

---

## 5. 训练 ResNetTransformer

讲者说：**现在我们已经具备了训练一个模型所需的全部部件：输入多行文本的图像，输出这张图像的内容。**

**这个模型比之前用过的模型大不少。** 我们使用的 **ResNet 比之前用过的卷积网络大得多**，**现在又在上面接了一个 Transformer**。**从现在开始，我们肯定需要 GPU 加速**，而且**需要一些技巧，确保训练和实验能足够快地完成**。

![Training the ResNetTransformer：混合精度说明、In [29] 的 nvidia-smi 输出](slides/21_training_section_nvidia_smi.webp)

notebook 标题是 **Training the ResNetTransformer**，文字说明：

- **We're finally ready to train this model on full paragraphs of handwritten text!**
- **这是一个更严肃的模型**——它是已部署的 **TextRecognizer** 应用（http://fsdl.me/app）中使用的模型。它**比目前见过的模型大得多**，所以在**容易获得的算力资源（例如 Colab 提供的 GPU 显存）**上可能放不下。
- 为了解决这个问题，使用**自动混合精度（automatic mixed precision）**，它**把大多数浮点数的大小缩小一半**，从而**减少显存占用并加快计算**。
- **如果你的 GPU 显存少于 8GB**，可能会遇到 **`CUDA out of memory` `RuntimeError`**，这在 ML 中很常见。可以通过**减小 `--batch_size`** 来解决。

硬件检查单元 **In [29]**：

```python
import torch
gpus = int(torch.cuda.is_available())
if gpus:
    !nvidia-smi
else:
    print("watch out! working with this model on a typical CPU is not feasible")
```

`nvidia-smi` 输出：

```text
Sat Aug  6 12:18:09 2022
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 470.86       Driver Version: 470.86       CUDA Version: 11.4     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  NVIDIA GeForce ...  Off  | 00000000:01:00.0 Off |                  N/A |
| N/A   42C    P2    17W /  N/A |   1723MiB /  8119MiB |     10%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
|    0   N/A  N/A   2345231      C   ...ecognizer-2022/bin/python     1715MiB |
+-----------------------------------------------------------------------------+
```

也就是说，这张卡是 **NVIDIA GeForce**，温度 **42C**，功耗 **17W**，显存已用 **1723MiB / 8119MiB**，总显存约 **8 GB**，GPU 利用率 **10%**，进程 **2345231** 的 `python` 占用 **1715MiB**。

下面还有说明：**即使在 Tesla P100 这样的 GPU 上，训练一个 epoch 也可能超过 10 分钟。** 因此可以使用 **`--limit_{train/val/test}_batches`** 标志。

![训练单元 In [*] 运行前：run_experiment 命令，下面是 Exercises 标题](slides/22_training_cell_before_run.webp)

讲者说：**这就是运行训练的单元，它给我们的 run experiment 脚本传了一些标志，用来让训练更快。** 我先让它开始运行，然后开始解释这些标志。

训练单元之前的页脚说明：**在 2022 年中，用这个代码库里的数据集训练模型以达到不错性能的最便宜选择，大约是 10 美元**，使用 Lambda Labs GPU Cloud 上的 **8 块 V100**。

训练单元：

```python
%%time
# above %%magic times the cell, useful as a poor man's profiler
%run training/run_experiment.py --data_class IAMParagraphs --model_class ResnetTransformer --loss transformer \
  --gpus={gpus} --batch_size 16 --precision 16 \
  --limit_train_batches 10 --limit_test_batches 1 --limit_val_batches 2
```

**`%%time`** 会给这个单元计时，notebook 注释说它**可以当作一个简易的性能分析器（poor man's profiler）**。

各个标志的含义，按讲者的解释：

| 标志 | 讲者的解释 |
| --- | --- |
| **`--data_class IAMParagraphs`** | 新的数据类：**IAM paragraphs**，手写文本段落数据集 |
| **`--model_class ResnetTransformer`** | 新的模型类：**ResnetTransformer** |
| **`--loss transformer`** | 用 loss 标志说明**想用哪个 Lightning 模型、哪个训练包装器**；这里要用 **transformer** 那一个 |
| **`--gpus={gpus}`** | 和以前一样使用 GPU 加速 |
| **`--batch_size 16`** | **减小 batch size**。如果遇到显存不足，可能需要进一步减小 batch size 才能在你的机器上运行。**如果 batch size 已经是 1，仍然跑不起来，那你的 GPU 就不够大，跑不了这个模型** |
| **`--precision 16`** | 设置所用浮点数的大小，也就是精度。**Python 里通常是 64 位浮点数**；**多年来深度学习常用单精度，也就是 32 位浮点数**，这从一开始就内置在 PyTorch 里。**有了 PyTorch Lightning，很容易把精度和浮点数大小进一步降到 16 位** |
| **`--limit_train_batches 10`** | 不抽取训练集的全部 batch，**只抽 10 个** |
| **`--limit_test_batches 1`** | **只在 1 个 batch 上测试** |
| **`--limit_val_batches 2`** | **只在 2 个 batch 上验证** |

讲者特别指出：**注意第一行输出写的不是 16-bit precision，而是 16-bit automatic mixed precision。** 因为**有时我们仍然需要更高精度的单精度浮点数，而不是半精度浮点数**。幸运的是，PyTorch Lightning 和 PyTorch 现在内置了很好的工具，**只要一个小标志就能切换，而不用自己写代码**。

限制 batch 数的目的：让我们**先摆弄一下这个模型和这些标志，熟悉它们**，再在后续实验中启动完整的长时间训练任务。

![训练开始后的输出：Using 16bit native Automatic Mixed Precision (AMP)，以及模型摘要上半部分](slides/23_training_startup_logs.webp)

训练启动后，输出开头是：

```text
Using 16bit native Automatic Mixed Precision (AMP)
Trainer already configured with model summary callbacks: [<class 'pytorch_lightning.callbacks.model_summary.ModelSummary'>]. Skipping setting a default `ModelSummary` callback.
GPU available: True, used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
HPU available: False, using: 0 HPUs
Trainer(limit_test_batches=1) was configured so 1 batch will be used.
IAMParagraphs.setup(fit): Loading IAM paragraph regions and lines...
```

第一行正是讲者提到的 **Using 16bit native Automatic Mixed Precision (AMP)**。**GPU available: True, used: True**；TPU、IPU、HPU 都不可用。

![模型摘要：ResnetTransformer 共 14.0 M 参数，resnet 占 11.2 M，transformer_decoder 占 2.6 M](slides/24_model_summary.webp)

模型摘要：

```text
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
  | Name                        | Type                    | Params
------------------------------------------------------------------------
0 | model                       | ResnetTransformer       | 14.0 M
1 | model.resnet                | Sequential              | 11.2 M
2 | model.encoder_projection    | Conv2d                  | 131 K
3 | model.enc_pos_encoder       | PositionalEncodingImage | 0
4 | model.embedding             | Embedding               | 21.5 K
5 | model.fc                    | Linear                  | 21.5 K
6 | model.dec_pos_encoder       | PositionalEncoding      | 0
7 | model.transformer_decoder   | TransformerDecoder      | 2.6 M
8 | train_acc                   | Accuracy                | 0
9 | val_acc                     | Accuracy                | 0
10| test_acc                    | Accuracy                | 0
11| val_cer                     | CharacterErrorRate      | 0
12| test_cer                    | CharacterErrorRate      | 0
13| loss_fn                     | CrossEntropyLoss        | 0
------------------------------------------------------------------------
14.0 M    Trainable params
0         Non-trainable params
14.0 M    Total params
27.978    Total estimated model params size (MB)
```

可以看到：

- **参数主要在 ResNet 编码器里**：`model.resnet` 有 **11.2 M**，而 **Transformer 解码器只有 2.6 M**。
- `encoder_projection` 是 **131 K**；输出端的 `embedding` 和 `fc` 各 **21.5 K**。
- 两个位置编码 `enc_pos_encoder`、`dec_pos_encoder` 的参数都是 **0**。
- 指标里除了 accuracy，还有 **`val_cer`** 和 **`test_cer`**，类型是 **CharacterErrorRate**。
- 整个模型 **14.0 M** 参数全部可训练，估计大小 **27.978 MB**。

![epoch 结束与验证：12/12，validation/loss=3.360，validation/cer=1.790，测试 DataLoader 开始](slides/25_epoch_and_validation_progress.webp)

训练跑完一个 epoch 后，进度条显示：

```text
Epoch 0: 100%  12/12 [01:10<00:00,  5.86s/it, loss=3.61, v_num=5, validation/loss=3.360, validation/cer=1.790]
IAMParagraphs.setup(test): Loading IAM paragraph regions and lines...
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
Testing DataLoader 0:   0%
```

这一轮共 **12** 个 step（训练 **10** 个 batch 加验证 **2** 个 batch），用时 **01:10**，速度 **5.86s/it**，训练 **loss=3.61**，日志版本 **v_num=5**。验证结果是 **validation/loss=3.360**、**validation/cer=1.790**。

讲者说：**可以看到，我们已经进入了验证阶段。即使只有两个……验证也花了相当长的时间**，并且**可以看到测试的 DataLoader 已经开始运行**。

原因是：**在验证和测试期间，我们按照模型在生产环境推理时的方式运行模型。我们不用 `teacher_forward` 方法，而是用普通的 `forward` 方法。所以验证和测试跑得更慢。**

![测试完成：Testing DataLoader 1/1，test/cer 1.7388653755187988，test/loss 3.285749673843384，红色箭头指向测试表](slides/26_test_metrics.webp)

测试结束后：

```text
Testing DataLoader 0: 100%  1/1 [00:30<00:00, 30.64s/it]
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃        Test metric        ┃       DataLoader 0        ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│         test/cer          │    1.7388653755187988     │
│         test/loss         │     3.285749673843384     │
└───────────────────────────┴───────────────────────────┘
```

**测试只跑了 1 个 batch**，却用了 **00:30**，**30.64s/it**，比训练时的 **5.86s/it** 慢得多，和讲者说的“验证和测试更慢”一致。屏幕上的红色箭头指向这张测试指标表。

![测试指标与保存的最佳模型 checkpoint 路径](slides/27_test_metrics_and_checkpoint.webp)

最后打印 checkpoint 路径：

```text
Best model saved at: /home/charles/fsdl/fsdl-text-recognizer-2022-labs/lab03/training/logs/lightning_logs/version_5/epoch=0000-validation.loss=3.382-validation.cer=1.788.ckpt
```

保存在 **version_5**，和进度条里的 **v_num=5** 一致。文件名里记录的是 **epoch=0000**、**validation.loss=3.382**、**validation.cer=1.788**。

讲者解释指标：**完成后，我们得到一些指标，告诉我们模型表现如何：一个 loss 和一个 character error rate（字符错误率）。**

- **字符错误率是一种编辑距离（edit distance）**：相对于真实序列中的字符数，**我们需要删掉多少字符、再加回多少字符，才能得到正确的结果**，这个比例就是 CER。
- **我们希望字符错误率降到 5% 到 15% 这个较低的区间。**
- **而我们现在接近 200%**，所以**还需要多得多的训练**。

屏幕上的 CER 是 **validation/cer=1.790** 和 **test/cer ≈ 1.739**，也就是约 **179%** 和约 **174%**，确实远高于 5% 到 15% 的目标。只训练了 **10** 个训练 batch、**1** 个 epoch，模型基本还没有学会读段落。

---

## 6. Exercises：梯度累积与过拟合单个 batch

![Exercises：梯度累积与训练技巧，以及找出仍能拟合单个 16 样本 batch 的最小模型](slides/28_exercises.webp)

**09:17** 讲者说：**这一节的练习并不要求你真的去训练这个模型**，那会花相当多的时间。我们要开始学习的是：**用 PyTorch Lightning 训练模型**，通过**命令行标志**试用 **PyTorch Lightning Trainer 内置的一些训练技巧**，以及试用机器学习工程中一个**非常重要的技巧或工作流程：过拟合单个 batch（overfitting a single batch）**，也就是**让模型只对一个 batch 的输出做出完美预测**。

### 6.1 🌟 Try out gradient accumulation and other "training tricks"

notebook 原文要点：

- **更大的 batch 不仅有助于提高并行度、摊薄固定开销，也有助于得到更可靠的梯度。** 更大的 batch 给出的**梯度噪声更小**，而在一定程度上，**梯度噪声越小，收敛越快**。
- **但更大的 batch 会产生更大的张量**，占用更多 GPU 显存，而**显存是一种受到严格限制、并且依赖设备的资源**。
- 那么，**我们的梯度质量是不是受限于机器的大小？**
- **不完全是**：去查一下 `pl.Trainer` 的 **`--accumulate_grad_batches`** 参数。你应该能理解，**为什么它能让一台最多只能运行大小为 `N` 的 batch 的机器，计算出和大小为 `k * N` 的 batch 相同的梯度**。
- **跨 batch 累积梯度**是 [Lightning 支持的高级训练技巧](https://pytorch-lightning.readthedocs.io/en/1.6.3/advanced/training_tricks.html)之一。**试一试其中的一些！**
- **保留 `--limit_{blah}_batches` 标志**，这样可以快速实验。

### 6.2 🌟🌟 Find the smallest model that can still fit a single batch of 16 examples

- **在普通硬件上，把这个模型训练到真正拟合整个数据集，作为短练习是不可行的**；但**训练这个模型去记住一个 16 个样本的 batch 是实际可行的**。
- 传入 **`--overfit_batches 1`** 标志，会**把训练 batch 的数量限制为 1**，并**关闭 `DataLoader` 的 shuffle**，这样**每个 epoch 模型看到的都是同一个 batch，一遍又一遍**。
- **先尝试把模型训练到 loss 为 `2.5`**——这应该能在 **100 个 epoch 以内**做到，在普通 GPU 上**只需要几分钟**。
- **一旦做到了，就把 epoch 数增大 10 倍**，**确认 loss 继续下降**。

一些提示：

- 用 **`--limit_test_batches 0`** **关闭测试**。不需要测试，因为**我们不关心泛化**，而且测试**相对较慢，因为它以自回归方式运行模型**。
- 用 **`--help`**，并查看**模型类的参数**，找出**用来减小模型大小的参数**。
- **默认情况下有很多正则化，用来防止过拟合。** 查看**模型类和数据类的参数**，找出**可以关闭或调低的正则化旋钮**。

讲者说：**之后我们会更多地讨论为什么要过拟合单个 batch，以及它如何融入整体的机器学习工程工作流和模型开发实践**，但现在先试着让它跑起来。这里有一些建议：怎样**在仅仅几分钟的训练内**让模型开始拟合单个 batch，然后调优，使得在**大约一千次前向传播之后**，得到一个对单个 batch 拟合得非常好、**字符错误率很低、loss 很低**的模型。

最后讲者预告后续实验：

- 在这些**更真实的手写数据集**上训练模型；
- **在训练周围加入更多的 instrumentation（监测与记录）**，让迭代更容易，能够**跟踪正在发生什么、可视化正在发生什么**；
- 然后**把通过训练过程构建出来的模型，交给生产部署流程**。

这些都会在后续实验中看到。视频停在 Exercises 这一页结束。

---

## 7. 工程经验

1. **notebook 先跑安装单元，再从上到下运行。** 后面的模型、数据和训练单元依赖前面准备好的路径、模块和变量。Colab 上的安装单元大约需要三分钟。

2. **同一个序列模型，推理和训练要走不同的前向过程。** 推理时没有真实标签，只能用 `forward` 把模型自己的输出逐步喂回解码器；训练时有真实标签，用 `teacher_forward` 一次解码整段序列。读代码时先看函数签名里有没有 `y`，就能分清它属于哪种模式。

3. **Transformer 的训练可扩展性来自沿序列长度的并行。** 自回归循环让每个位置依赖前一个位置；teacher forcing 把循环去掉，一次 `decode` 算出所有位置，因此可以沿序列长度并行，而不只是跨 batch 并行。

4. **需要“固定尺寸输入、可变长度输出”时，选编码器—解码器结构。** 全连接网络和卷积网络的输出大小和输入大小绑在一起。IAM 段落图像固定为 **(1, 576, 640)**，文字长度却随样本变化，所以用 ResNet 编码图像、用 Transformer 解码成文本序列。

5. **先看数据的形状和样例，再看模型。** `IAMParagraphs` 的摘要直接给出类别数 **84**、输入尺寸、输出长度 **682** 和划分大小 **1087 / 220 / 232**。反复随机抽样，能直观看到“图像一样大、段落长度不同”。

6. **灰度图送进为 RGB 设计的骨干网络时，要复制通道。** 这里用 `xs[idx:idx+1].repeat(1, 3, 1, 1)` 把单通道复制成 3 通道，再送进 ResNet。

7. **模型变大以后，显存和速度要一起规划。** 这个模型有 **14.0 M** 参数，其中 ResNet 占 **11.2 M**。显存小于 **8GB** 可能遇到 `CUDA out of memory`，先减小 `--batch_size`；如果降到 **1** 仍然放不下，说明 GPU 不够大。

8. **混合精度用标志打开，但不要以为全程都是 16 位。** `--precision 16` 启用的是 **16bit native Automatic Mixed Precision (AMP)**：大多数计算用半精度节省显存、加快计算，必要时仍保留单精度。

9. **调试和熟悉流程时，用 `--limit_*_batches` 缩短每一轮。** 完整训练一个 epoch 即使在 Tesla P100 上也可能超过 10 分钟。先只跑 **10** 个训练 batch、**2** 个验证 batch、**1** 个测试 batch，确认流程和标志都对，再启动长训练。`%%time` 可以顺手记录单元耗时。

10. **验证和测试比训练慢是正常的。** 它们按生产推理的方式调用普通 `forward`，逐个位置自回归生成，而不是 `teacher_forward`。这次测试 **1** 个 batch 用了 **30** 秒。

11. **CER 要和业务目标对照着看。** CER 是按真实字符数归一化的编辑距离。目标是 **5% 到 15%**，这次短训练的测试 CER 约 **174%**，说明模型还远没有学会任务，不能因为训练跑完了就认为模型可用。

12. **梯度累积是在显存不够时获得大 batch 梯度的办法。** 大 batch 的梯度噪声更小，但张量更大。`--accumulate_grad_batches` 让每次只算大小为 `N` 的 batch，累积 `k` 次后再更新，得到相当于大小为 `k * N` 的 batch 的梯度。

13. **过拟合单个 batch 是检查模型和训练流程的快速手段。** `--overfit_batches 1` 固定同一个 batch 并关闭 shuffle。先在 **100** 个 epoch 内把 loss 降到 **2.5**，再把 epoch 数乘以 **10**，看 loss 是否继续下降。为了让模型能记住这一个 batch，可以关闭测试、减小模型、调低或关闭正则化。这比直接在整个数据集上训练便宜得多。

---

## 8. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或说明 |
| --- | --- | --- |
| 片长 | **643.1** 秒，约 **10:43** | — |
| 实验序号 | 口播 “we're on lab three” | 播放列表中的第 5 集；Lab 03 本身是第三个实验 |
| 仓库链接 | 屏幕叠字 **fsdl.me/2022-repo-labs** | — |
| 仓库 | **full-stack-deep-learning/fsdl-text-recognizer-2022-labs**，**35 commits** | — |
| Star / fork | **43 stars**，**3 watching**，**11 forks** | — |
| 语言占比 | **Jupyter Notebook 77.6%**，**Python 22.1%**，**Makefile 0.3%** | — |
| conda 环境 | **fsdl-text-recognizer-2022** | — |
| Jupyter | 端口 **11701**，**http://0.0.0.0:11701/**，浏览器地址 **73.162.106.180:11701/tree** | — |
| 安装单元 | **lab_idx = 3**；Colab 安装**约三分钟** | — |
| forward 形状 | 输入 **(B, Ch, H, W)**；编码 **(Sx, B, E)**；解码输出 **(Sy, B, C)**；返回 **(B, Sy)** | — |
| teacher_forward 形状 | `decode` 得到 **(Sy, B, C)**，`permute` 后 **(B, C, Sy)** | — |
| training_step | `teacher_forward(x, y[:, :-1])`，损失对 **`y[:, 1:]`** | — |
| IAM 类别数 | **Num classes: 84** | — |
| IAM 输入 | **Input dims : (1, 576, 640)** | — |
| IAM 输出 | **Output dims: (682, 1)** | — |
| IAM 划分 | **Train/val/test sizes: 1087, 220, 232** | — |
| 训练 batch | x 为 **[128, 1, 576, 640]**，均值 **tensor(0.0373)**，标准差 **tensor(0.1005)**；y 为 **[128, 682]**，最小 **1**，最大 **83** | — |
| 第一条段落 | 结尾是 **proposed to build the Box Tunnel.** | — |
| 模型名拼写 | 数据说明里屏幕写作 **ResnestTransformer**；类名和训练参数是 **ResnetTransformer** | 讲者口播是 resnet transformer |
| ResNet 通道图 | 色条刻度 **0、1、2、3、4、5** | 视频快速滚过，没有讲解 |
| nvidia-smi | **Sat Aug 6 12:18:09 2022**；Driver **470.86**；CUDA **11.4**；**42C**；**17W**；**1723MiB / 8119MiB**；**10%**；进程 **2345231** 占 **1715MiB** | — |
| 显存门槛 | notebook：少于 **8GB** 可能 **CUDA out of memory** | — |
| 单 epoch 时间 | notebook：**Tesla P100** 上一个 epoch 可能**超过 10 分钟** | — |
| 训练成本 | 页脚：2022 年中约 **10 美元**，Lambda Labs 的 **8xV100** | — |
| 训练命令 | **--batch_size 16 --precision 16 --limit_train_batches 10 --limit_test_batches 1 --limit_val_batches 2** | — |
| 精度输出 | **Using 16bit native Automatic Mixed Precision (AMP)** | 讲者强调它写的是 automatic mixed precision，而不是单纯的 16-bit |
| 浮点位数 | — | 口播：Python 通常 **64 位**，深度学习常用 **32 位**，Lightning 可以降到 **16 位** |
| 参数量 | 整体 **14.0 M**；resnet **11.2 M**；encoder_projection **131 K**；embedding **21.5 K**；fc **21.5 K**；transformer_decoder **2.6 M** | — |
| 参数合计 | **14.0 M** trainable，**0** non-trainable，**14.0 M** total，**27.978 MB** | — |
| epoch 进度 | **12/12 [01:10<00:00, 5.86s/it, loss=3.61, v_num=5, validation/loss=3.360, validation/cer=1.790]** | 口播说验证“只有两个”，对应的是 **2 个验证 batch**，不是 2 个样本 |
| 测试进度 | **1/1 [00:30<00:00, 30.64s/it]** | — |
| 测试指标 | **test/cer 1.7388653755187988**；**test/loss 3.285749673843384** | — |
| checkpoint | **version_5/epoch=0000-validation.loss=3.382-validation.cer=1.788.ckpt** | — |
| CER 目标 | 屏幕验证 CER **1.790**，测试 CER 约 **1.739** | 口播：希望 CER 在 **5% 到 15%**，现在**接近 200%**。口播是概括说法，屏幕上的比例约为 **179%** 和 **174%** |
| 练习 | loss 目标 **2.5**，**100** 个 epoch 以内；再把 epoch 数**乘以 10** | 口播：大约**一千次前向传播**后，对单个 batch 得到很低的 CER 和 loss |
| 专名 | **ResnetTransformer**、**TransformerLitModel**、**IAMParagraphs**、**IAM Handwriting database**、**PyTorch Lightning** | 自动字幕把 Colab 写成 “collab”，把 FSDL text recognizer 写成 “fsdl tax recognizer”，把 IAM 写成 “i am paragraphs”；正文按屏幕拼写 |

---

## 9. 本集关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=lsWLgQyaeik |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| Lab 03 Colab | https://fsdl.me/lab03-colab |
| 实验代码仓库 | https://fsdl.me/2022-repo-labs |
| 本地安装 | http://fsdl.me/2022-local-setup |
| Lightning 训练技巧 | https://pytorch-lightning.readthedocs.io/en/1.6.3/advanced/training_tricks.html |

---

## 10. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:43 | 开场；GitHub 仓库与 Colab 徽章；本地 conda 环境、启动 Jupyter；打开 `lab03_transformers.ipynb` 并运行安装单元；说明视频聚焦代码库组件 |
| 01:43–03:00 | ResnetTransformer：编码器与解码器的说明；`forward` 自回归循环；推理方式 |
| 03:00–04:31 | TransformerLitModel 的 `training_step`；`teacher_forward` 与 teacher forcing；沿序列长度并行 |
| 04:31–05:52 | 为什么需要固定尺寸输入、可变长度输出；IAM Paragraphs 数据统计；四次随机段落样例；快速滚过 ResNet 编码通道 |
| 05:52–09:17 | 训练 ResNetTransformer：GPU、混合精度、nvidia-smi；训练命令与各标志；模型摘要；验证与测试；CER 与 checkpoint |
| 09:17–10:43 | Exercises：梯度累积等训练技巧；过拟合单个 16 样本 batch；后续实验预告 |
