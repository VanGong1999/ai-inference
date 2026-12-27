# FSDL 2022｜Lab 01: Neural networks in PyTorch 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——**Charles Frye** 带你认识 FSDL 2022 实验仓库、在 Colab 打开 **Lab 01: Deep Neural Networks in PyTorch**、跑通 **Setup** 单元格、在 notebook 里自由加单元格（shell 命令 `!find`、`??` 查看源码），理解本实验的设计思路（**先用纯 PyTorch 的 Tensor 与数学运算手写完整训练，再逐步换成 `torch.nn` 等高层抽象**），以及两条使用要点：**按从上到下顺序执行**、**结尾练习按星级选做**。重点已用**加粗**标出。
>
> 讲者在视频里说明：这些视频**不会逐行讲 notebook**，notebook 里的文字已经解释了全部内容。为了让本笔记能替代「看视频 + 读 notebook」，第 6 节把视频画面左侧目录中列出的 **Lab 01 notebook 正文（讲解文字与代码）** 按顺序完整整理出来，代码以视频中打开的 `lab01_pytorch.ipynb` 为准。
>
> 关键画面截图已嵌在对应讲解下方。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 01: Neural networks in PyTorch (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=9w8CVuHUk8U |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表中 **第 3** 集） |
| 时长 | **7:09**（428.96 秒） |
| 上传日期 | **2022-08-11** |
| 频道 | **The Full Stack** |
| 讲者 | **Charles Frye**（GitHub 用户名 **charlesfrye**；自称「I am Charles and I helped revamp the labs for this year」） |
| 源视频分辨率 | **1920×1080**（30 fps）；截图为原视频完整画面，右下角讲者摄像头圆窗保留 |
| 配套 Colab | https://fsdl.me/lab01-colab |
| 实验仓库 | https://fsdl.me/2022-repo-labs （GitHub：**full-stack-deep-learning/fsdl-text-recognizer-2022-labs**） |
| 本地环境配置 | http://fsdl.me/2022-local-setup |

**章节（视频描述 Outline）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Getting started with the labs |
| 02:02 | Getting our bearings in a lab notebook |
| 03:59 | Goal of the lab - train NNs in pure PyTorch |
| 04:50 | Running notebooks and doing exercises |

**字幕说明**：本笔记口播依据视频音轨的本地语音转写。专名、路径、数字与代码以**屏幕为准**；转写误差见文末「数字核对与口播勘误」。

**画面说明**：截图为源视频 **1920×1080 完整 16:9 画面**，不裁切，右下角圆形讲者摄像头保留。

---

## 目录

1. [开场：第一个正式实验](#1-开场第一个正式实验)
2. [实验仓库结构：lab01 → lab02 的演进](#2-实验仓库结构lab01--lab02-的演进)
3. [本地开发 vs Google Colab，从 README 打开 Lab 01](#3-本地开发-vs-google-colab从-readme-打开-lab-01)
4. [认识 lab notebook：Setup 单元格与自由编辑](#4-认识-lab-notebooksetup-单元格与自由编辑)
5. [本实验的目标：用纯 PyTorch 训练神经网络](#5-本实验的目标用纯-pytorch-训练神经网络)
6. [Lab 01 notebook 全文精读（画面目录对应的正文）](#6-lab-01-notebook-全文精读画面目录对应的正文)
7. [运行 notebook 与做练习](#7-运行-notebook-与做练习)
8. [工程经验](#8-工程经验)
9. [数字核对与口播勘误](#9-数字核对与口播勘误)
10. [本集关键链接速查](#10-本集关键链接速查)
11. [附录：本集时间线](#11-附录本集时间线)

---

## 1. 开场：第一个正式实验

![开场：讲者 Charles 出镜，背景是终端监控界面](slides/01_intro_speaker.webp)

- **00:00** 讲者开场：**「Hey friends, welcome to the first official lab of the Full Stack Deep Learning 2022 edition.」**
- 自我介绍：**「I am Charles and I helped revamp the labs for this year」**，并表示很高兴把今年的实验分享给大家。
- **00:16** 「So let's dive in.」随后切到 GitHub 上的实验仓库。

开场画面背景是讲者的终端监控界面，上面能看到 `NVIDIA-SMI 470.86`、`Driver Version: 470.86`、`CUDA Version: 11.4`，GPU 一行显示 **NVIDIA GeForce ... Off**，日期 **Thu Aug 4 19:51:32 2022**，用户 `charles`。这些是背景信息，视频没有讲解。

## 2. 实验仓库结构：lab01 → lab02 的演进

![GitHub 仓库首页，底部橙色字幕叠加 fsdl.me/2022-repo-labs](slides/02_repo_root_overlay.webp)

**00:17** 「This is the repository for the labs this year on GitHub, where all the information for the labs lives.」画面底部叠加橙色短链 **`fsdl.me/2022-repo-labs`**。

屏幕上的仓库信息：

| 项目 | 屏幕内容 |
| --- | --- |
| 仓库 | **full-stack-deep-learning / fsdl-text-recognizer-2022-labs**（Public） |
| 最新提交 | **charlesfrye** · *updates pre-labs, speeds up colab install* · `0d7e713` · 4 days ago · **35 commits** |
| 分支 | **main** · **1 branch** · **0 tags** |
| About | Complete deep learning project developed in Full Stack Deep Learning 2022 edition. Generated automatically from https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022 |
| 链接 / 标签 | fullstackdeeplearning.com/course；topics：**machine-learning**、**deep-neural-networks**、**mlops** |
| 统计 | MIT license · **41 stars** · **3 watching** · **9 forks** |
| Languages | **Jupyter Notebook 77.6%** · **Makefile 0.3%** |

根目录文件列表（屏幕）：`.github`、`data/raw`、**`lab01`**、**`lab02`**、**`lab03`**、`requirements`、`setup`、`.flake8`、`.gitignore`、`LICENSE.txt`、`Makefile`、`environment.yml`、`overview.ipynb`、`pyproject.toml`。

- **00:23** 此时已经有 **lab01、lab02、lab03** 三个文件夹；**随着课程推进会继续添加更多 lab 文件夹**。
- **00:32** 整个系列实验的目的：

> **We're going to iteratively build a deep learning code base for training our text recognition system.**

也就是**一步步迭代地搭建一个用于训练文本识别系统的深度学习代码库**。

![lab01/text_recognizer 目录：data、metadata、models、__init__.py、util.py](slides/03_lab01_text_recognizer.webp)

**00:39** 看 **lab01** 时的样子「it's pretty simple」：只有一个库 **`text_recognizer`**。进入 `lab01/text_recognizer/`，屏幕列出：

```text
data/
metadata/
models/
__init__.py
util.py
```

讲者总结：`text_recognizer` **基本上只有两块——处理数据（data）和处理模型（models）**。

![lab02 目录：notebooks、text_recognizer、training](slides/04_lab02_folder.webp)

**00:52** 再看 **lab02** 目录，屏幕上多了一个文件夹：

```text
notebooks/
text_recognizer/
training/
```

- 现在**多了一个用于训练的库 `training`**；
- `text_recognizer` 仍然在，但**变得更复杂、加了更多模块**。

![lab02/text_recognizer 目录：新增 lit_models](slides/05_lab02_text_recognizer_lit_models.webp)

进入 `lab02/text_recognizer/`，屏幕列出：

```text
data/
lit_models/
metadata/
models/
stems/
__init__.py
util.py
```

讲者举例：**「We've added lightning models, for example」**——新增的 **`lit_models`** 就是 **PyTorch Lightning 模型**所在的模块（下一个实验 Lab 02a 的主题就是 PyTorch Lightning）。

![橙色叠加字幕「clone it again」与「*pull it」](slides/06_clone_again_or_pull.webp)

**01:03** 本地开发的获取方式：

- **如果你跟着课程做本地开发**：clone 这个仓库；**每周发布新实验时，可以再 clone 一次**。画面叠加橙色字 **「clone it again」**，下面还有一行 **「\*pull it」**——也就是已经 clone 过的话，也可以用 **`git pull`** 拉取更新。
- **如果你是在课程结束后观看**：只 clone 一次就能拿到全部实验。
- 做某个实验时：**进入对应的 lab 文件夹 → 查看 `notebooks` → 在命令行用 Jupyter 打开这个 notebook**。

![lab01 目录：notebooks 与 text_recognizer](slides/07_lab01_folder.webp)

`lab01/` 目录下只有两个文件夹：**`notebooks/`**（实验 notebook）和 **`text_recognizer/`**（实验代码库）。

**01:28** 本地开发的更多细节，可以看「getting local development set up」那一集视频。**本地开发需要一台带 GPU 的 Linux 机器**，可以是本地的，也可以在云上搭一台。**最简单的上手方式是直接用 Google Colab。**

## 3. 本地开发 vs Google Colab，从 README 打开 Lab 01

![README 中的 Colab 入口表格](slides/08_readme_colab_table.webp)

**01:46** 回到仓库主页的 **README**（`readme.md`）并向下滚动，找到列出所有实验的表格。屏幕上 README 的内容：

> We will manage our experiments using what we believe to be the best tool for the job: **Weights & Biases**.
>
> We will set up a quality assurance and continuous integration system for our codebase using **pre-commit** and **GitHub Actions**.
>
> We will package up the prediction system as a REST API and deploy it as a **Docker** container on **AWS Lambda**.
>
> We will wrap that prediction system in a frontend written in Python using **Gradio**.
>
> We will set up monitoring that alerts us to potential issues in our model using **Gantry**.

标题：**Click the badges below to access individual lab notebooks on Colab**

| Notebook | Link |
| --- | --- |
| Lab 00: Overview | Open in Colab |
| **Lab 01: Deep Neural Networks in PyTorch** | **Open in Colab** |
| Lab 02a: PyTorch Lightning | Open in Colab |
| Lab 02b: Training a CNN on Synthetic Handwriting Data | Open in Colab |
| Lab 03: Transformers and Paragraphs | Open in Colab |

![红色箭头指向 Lab 01 的 Open in Colab 徽章](slides/09_click_lab01_badge.webp)

**01:53** 表格旁边是可以点击的 **Open in Colab** 徽章，点击后会在 Colab 中打开对应 notebook。**01:57** 讲者点击 **Lab 01: Deep Neural Networks in PyTorch** 那一行的徽章（画面用红色大箭头指向它）。

## 4. 认识 lab notebook：Setup 单元格与自由编辑

![Colab 中打开的 lab01_pytorch.ipynb 开头与左侧目录](slides/10_notebook_intro_toc.webp)

**02:02** 进入 notebook。讲者先说明这些视频的讲法：

> **「In these videos, I'm not going to go line by line through these labs. There's lots of text and content in there that explains everything that's going on in them. So what I'm going to do in these videos is give you an overview of how to use each lab and hit on some of the highlights.」**

也就是：**视频只给每个实验的使用概览并讲重点**，逐行内容要读 notebook 本身。

打开的文件是 **`lab01_pytorch.ipynb`**，顶部是 FSDL logo。notebook 开头（屏幕）：

> **# Lab 01: Deep Neural Networks in PyTorch**
>
> **What You Will Learn**
> - How to write a basic neural network from scratch in PyTorch
> - How the submodules of `torch`, like `torch.nn` and `torch.utils.data`, make writing performant neural network training and inference code easier
>
> At its core, PyTorch is a library for
> - doing math on arrays
> - with automatic calculation of gradients
> - that is easy to accelerate with GPUs and distribute over nodes.
>
> Much of the time, we work at a remove from the core features of PyTorch, using abstractions from `torch.nn` or from frameworks on top of PyTorch.
>
> This tutorial builds those abstractions up from core PyTorch, showing how to go from basic iterated gradient computation and application to a solid training and validation loop. It is adapted from the PyTorch tutorial **What is `torch.nn` really?**
>
> We assume familiarity with the fundamentals of ML and DNNs here, like gradient-based optimization and statistical learning. For refreshing on those, we recommend **3Blue1Brown's videos** or **the NYU course on deep learning by Le Cun and Canziani**.

左侧 **Table of contents** 列出了 notebook 的结构：

```text
Lab 01: Deep Neural Networks in PyTorch
  What You Will Learn
  Setup
  Getting data and making Tensors
  Building a DNN using only torch.Tensor methods and Python
    Defining the model
    Defining the loss and metrics
    Defining and running the fitting loop
  Refactoring with core torch.nn components
    Using torch.nn.functional for stateless computation
    Using torch.nn.Module to define functions whose state is given by torch.nn.Parameters
  Refactoring intermediate torch.nn components: network layers, optimizers, and data handling
    Using torch.nn.Linear for the model definition
    Applying gradients with torch.optim.Optimizer
    Organizing data with torch.utils.data.Dataset
    Batching up data with torch.utils.data.DataLoader
    Swapping in another model
  Extra goodies: data organization, validation, and acceleration
    Making the GPU go brrrr
    Adding validation data and organizing data code with a DataModule
  Exercises
```

### 4.1 Setup 单元格

![Setup 单元格代码](slides/11_setup_cell.webp)

**02:18** 「To start off, we got to get our bearings here in these notebooks.」第一个要讲的是 **Setup 单元格**：**每个实验开头都要先运行它**。

屏幕文字：**If you're running this notebook on Google Colab, the cell below will run full environment setup. It should take about three minutes to run.**

```python
lab_idx = 1

if "bootstrap" not in locals() or bootstrap.run:
    # path management for Python
    pythonpath, = !echo $PYTHONPATH
    if "." not in pythonpath.split(":"):
        pythonpath = ".:" + pythonpath
        %env PYTHONPATH={pythonpath}
        !echo $PYTHONPATH

    # get both Colab and local notebooks into the same state
    !wget --quiet https://fsdl.me/gist-bootstrap -O bootstrap.py
    import bootstrap

    # change into the lab directory
    bootstrap.change_to_lab_dir(lab_idx=lab_idx)

    # allow "hot-reloading" of modules
    %load_ext autoreload
    %autoreload 2

    bootstrap.run = False  # change to True re-run setup

!pwd
%ls
```

要点：

- **`lab_idx = 1`** 表示这是第 1 个实验，`bootstrap.change_to_lab_dir(lab_idx=lab_idx)` 据此切到对应目录。
- 把 **`.`** 加到 `PYTHONPATH`，这样当前目录下的 `text_recognizer` 库才能被 `import`。
- 下载并导入 **`bootstrap.py`**，让 Colab 和本地 notebook 进入同一状态。
- **`%autoreload 2`**：修改库文件后自动重新加载模块，不用重启内核。
- **`bootstrap.run = False`**：之后重复运行该单元格不会重复安装；要重跑安装就改成 `True`。

![Setup 单元格运行中，底部显示安装依赖的调用栈](slides/12_setup_running.webp)

**02:31** 讲者运行 Setup。底部状态栏显示 `Executing (14s)`，调用链为 `Cell > <module> > _go() > _install_dependencies_colab() > run() > communicate() > wait() > _wait() > _try_...`，说明此时正在 **Colab 上安装依赖**。

- **在 Colab 上**：它会 **clone 仓库并配置环境**。
- **在本地运行**：不需要 clone，也不需要配置环境，**它只是把我们带到正确的目录**，准备好开始。

![Setup 完成后的输出，箭头指向工作目录与目录内容](slides/13_setup_output.webp)

**02:42** 运行完成后，它会打印当前所在目录（**Lab 1 的目录**）以及目录内容。屏幕输出（画面用两个红色箭头标出）：

```text
env: PYTHONPATH=.:/env/python
.:/env/python
/content/fsdl-text-recognizer-2022-labs/lab01
notebooks/  text_recognizer/
```

状态栏：**52s completed at 7:58 PM**——这次 Setup 用了 **52 秒**。目录里有 **`text_recognizer`** 库。

**02:50** 「So from there, we can just keep going and go through the lab if you want.」之后就可以继续往下做实验。

### 4.2 notebook 不是静态的：自己加单元格

![在 Setup 输出下方插入了一个新的空单元格](slides/14_new_cell.webp)

**02:55** 「But a heads up that **these notebooks are not static**. You can edit them and change them as you need.」

举例：讲者好奇那个文件夹里有什么，于是**新增一个单元格**，在里面写自己的 Python 代码或 **shell 命令**。

![新单元格中的 !find text_recognizer 及其输出](slides/15_find_text_recognizer.webp)

**03:12** 执行 shell 命令 `find`，只看 `text_recognizer` 目录里面的内容：

```bash
! find text_recognizer
```

屏幕输出：

```text
text_recognizer/
text_recognizer/__init__.py
text_recognizer/models
text_recognizer/models/mlp.py
text_recognizer/models/__init__.py
text_recognizer/data
text_recognizer/data/util.py
text_recognizer/util.py
text_recognizer/metadata
text_recognizer/metadata/mnist.py
text_recognizer/metadata/shared.py
```

输出显示了 **`models` 文件夹、`data` 文件夹、`metadata` 文件夹和所有 Python 文件**。

### 4.3 用 `??` 查看库代码

![新单元格中输入 import text_recognizer.data.util](slides/16_import_util.webp)

**03:25** 「I can also run Python code.」先导入：

```python
import text_recognizer.data.util as util
```

![单元格中写 util?? ，箭头指向 ??](slides/17_util_double_question.webp)

**03:33** 「one thing we'll do a lot in the labs is use this **double question mark** to examine an object.」

```python
import text_recognizer.data.util as util

util??
```

**03:38** 运行后，它会**在 notebook 内打开某个 Python 对象的源代码和文档**。讲者补充：你也可以用 `print` 或 display 来看对象，那可能更熟悉，但 **`??` 是查看实际代码的好办法**。

![右侧 Help 面板显示 text_recognizer.data.util 模块源码与 BaseDataset 文档](slides/18_help_panel_basedataset.webp)

右侧 **Help** 面板显示的内容（屏幕）：

```text
Type:        module
String form: <module 'text_recognizer.data.util' from
             '/content/fsdl-text-recognizer-2022-
             labs/lab01/text_recognizer/data/util.py'>
File:        /content/fsdl-text-recognizer-2022-
             labs/lab01/text_recognizer/data/util.py
Source:
"""Base Dataset class."""
from typing import Any, Callable, Dict, Sequence, Tuple, Union

from PIL import Image
import torch
from torchvision import transforms

SequenceOrTensor = Union[Sequence, torch.Tensor]

class BaseDataset(torch.utils.data.Dataset):
    """Base Dataset class that simply processes data and
    targets through optional transforms.

    Read more:
    https://pytorch.org/docs/stable/data.html#torch.utils.data.Dataset

    Parameters
    ----------
    data
        commonly these are torch tensors, numpy arrays, or PIL Images
    targets
        commonly these are torch tensors or numpy arrays
    transform
        function that takes a datum and returns the same
    target_transform
        function that takes a target and returns the same
    """

    def __init__(
        self,
        ...
```

**03:52** 「Here we can see that this utilities library contains this **BaseDataset** class.」

## 5. 本实验的目标：用纯 PyTorch 训练神经网络

**03:59** 讲者概述本实验接下来要做的事：

- 在本实验剩下的部分，我们会**逐步做到理解 `BaseDataset` 类在做什么**，以及 **`text_recognizer` 库中 models 部分的各个组件在做什么**；
- 并且**在这个过程中学习整个 PyTorch 库**。

**04:16** 这个 lab notebook 的工作方式：

1. **先只用 PyTorch 最基础的部分，构建一个神经网络的完整训练过程**——也就是 **`torch.Tensor` 以及对它们的数学运算**；
2. 然后**逐步把其中的部分替换成 Torch 内部更高层的抽象**；
3. 再往后**换成 `text_recognizer` 库里的组件**；
4. 最终得到一种**更干净、更整洁的方式来拟合神经网络，并尝试不同的数据集、不同的模型**；
5. 在后续实验中，会在这个基础上继续扩展。

> **核心思路**：**先手写、再抽象**。先看清训练循环里每一步（前向、损失、反向、更新参数、清零梯度、切 batch）到底做了什么，再理解 `torch.nn`、`torch.optim`、`torch.utils.data` 分别替你接管了哪一步。

## 6. Lab 01 notebook 全文精读（画面目录对应的正文）

> 视频本身只演示到 notebook 的开头和结尾练习，中间部分讲者留给读者自己读。下面按视频左侧目录的顺序，把 `lab01_pytorch.ipynb` 的讲解与代码完整整理出来，方便不打开 notebook 也能学完 Lab 01。

### 6.1 Getting data and making `Tensor`s

在构建模型之前，先要有数据。下面的代码用 Python 标准库从网上下载 **MNIST 手写数字数据集**。如今训练 SOTA 模型用的数据通常大到**单台机器的硬盘都放不下（更别说内存）**，所以**通过网络获取数据是模型训练常见的第一步**。

```python
from pathlib import Path
import requests


def download_mnist(path):
    url = "https://github.com/pytorch/tutorials/raw/master/_static/"
    filename = "mnist.pkl.gz"

    if not (path / filename).exists():
        content = requests.get(url + filename).content
        (path / filename).open("wb").write(content)

    return path / filename


data_path = Path("data") if Path("data").exists() else Path("../data")
path = data_path / "downloaded" / "vector-mnist"
path.mkdir(parents=True, exist_ok=True)

datafile = download_mnist(path)
```

- 数据越大，读写和网络传输消耗的资源越多，所以数据集是**压缩**的（**`.gz`** 扩展名）。
- 数据集的每一部分（训练 / 验证的输入与输出）都是一个 Python 对象（具体来说是数组）。把 Python 对象存到磁盘叫**序列化（serialization）**，读回来叫**反序列化（deserialization）**，用的是 **`pickle`** 库（**`.pkl`** 扩展名）。

```python
import gzip
import pickle


def read_mnist(path):
    with gzip.open(path, "rb") as f:
        ((x_train, y_train), (x_valid, y_valid), _) = pickle.load(f, encoding="latin-1")
    return x_train, y_train, x_valid, y_valid

x_train, y_train, x_valid, y_valid = read_mnist(datafile)
```

PyTorch 有自己的数组类型 **`torch.Tensor`**。粗略地说，ML 里的「tensor」就相当于计算机科学其他领域里的「array」；这个词在物理、数学和计算领域含义不同，但这里它指的是**可能超过二维的数组**。

```python
import torch


x_train, y_train, x_valid, y_valid = map(
    torch.tensor, (x_train, y_train, x_valid, y_valid)
)
```

Tensor 由其内容定义：它们是一大块矩形的数字。

```python
print(x_train, y_train, sep="\n")
```

访问 Tensor 的内容叫**索引（indexing）**，语法与一般 Python 索引相同，**总是返回一个新的 Tensor**：

```python
y_train[0], x_train[0, ::2]
```

**最重要的元数据是维度（dimension）和形状（shape）**。维度表示要从数组里取出一个数需要几个索引：

```python
x_train.ndim, y_train.ndim
```

```python
x_train[0, 0], y_train[0]
```

对一维 Tensor（如 `y_train`），shape 告诉你有多少个元素；对二维 Tensor（如 `x_train`），shape 告诉你有多少行、多少列。

```python
n, c = x_train.shape
print(x_train.shape)
print(y_train.shape)
```

这些元数据对 Tensor 的作用，类似于类型信息对 Python 其他对象的作用：很多 Tensor 函数（索引、矩阵乘法等）**只接受特定 shape 和维度的输入，并返回特定 shape 和维度的输出**。所以**打印 `ndim` 和 `shape` 来追踪计算过程中 Tensor 的变化，是调试工具箱里的重要一环**。

notebook 还给出两个延伸阅读：想练 PyTorch 写法可以做 **Sasha Rush 的 "Tensor Puzzles"**；想了解 PyTorch 内部实现可以读 **Edward Yang 的博客**。

![随机样本单元格：打印标签并显示图片](slides/19_sample_cell.webp)

`x_train` 里的内容不是随便的数字块，而是**手写数字的图像**；`y_train` 里是这些数字的身份（标签）。看一个随机样本：

```python
# re-execute this cell for more samples
import random

import wandb  # just for some convenience methods that convert tensors to human-friendly datatypes

import text_recognizer.metadata.mnist as metadata # metadata module holds metadata separate from data

idx = random.randint(0, len(x_train))
example = x_train[idx]

print(y_train[idx])  # the label of the image
wandb.Image(example.reshape(*metadata.DIMS)).image  # the image itself
```

目标是构建一个深度网络：**输入一张图像，返回图像中的数字**，通过在 `x_train` 和 `y_train` 上拟合来得到它。先只用基本的 `torch` 组件和 Python 来拟合，再逐步加入其他 `torch` 工具，直到得到更接近实际的训练循环；后面的实验会用 PyTorch 之上的库更快地构建更强大、更稳健的训练循环。

### 6.2 Building a DNN using only `torch.Tensor` methods and Python

PyTorch 的一大优点是：**写 PyTorch 代码的感觉和写普通 Python 代码非常像**，不像有些深度学习框架像是另一种语言或编程范式。用了很多库代码时这一点容易被掩盖，所以先只用 `Tensor` 和 Python 标准库。

#### Defining the model

做最简单的神经网络：**单层，做矩阵乘法并加上偏置向量**。矩阵元素随机生成；还要告诉 PyTorch 之后会对这些 Tensor 求梯度，所以用 **`requires_grad`**。

```python
import math

import torch


weights = torch.randn(784, 10) / math.sqrt(784)
weights.requires_grad_()
bias = torch.zeros(10, requires_grad=True)
```

用 Python 运算符 `+`、`*`、`@` 和索引来定义模型：

```python
def linear(x: torch.Tensor) -> torch.Tensor:
    return x @ weights + bias
```

需要用 **`softmax`** 把输出归一化成概率分布——网络给图像每个标签分配的概率。为此用到 `torch.sum`、`torch.exp`。计算 softmax 的**对数**，一部分是为了**数值稳定**，一部分是因为直接处理概率的对数更自然。

```python
def log_softmax(x: torch.Tensor) -> torch.Tensor:
    return x - torch.log(torch.sum(torch.exp(x), axis=1))[:, None]

def model(xb: torch.Tensor) -> torch.Tensor:
    return log_softmax(linear(xb))
```

通常把数据集切成小的 **batch**，一次对一个 batch 应用模型。数据集本身就是 Tensor，所以用索引就能做到：

```python
bs = 64  # batch size

xb = x_train[0:bs]  # a batch of inputs
outs = model(xb)  # outputs on that batch

print(outs[0], outs.shape)  # outputs on the first element of the batch
```

#### Defining the loss and metrics

权重是随机的，所以模型输出基本是错的。模型输出的是概率分布，而标签只是数字。取**概率最高的标签**（每个输入最大输出的索引，即在 `dim` 1 上的 **`argmax`**）作为模型对图像中数字的预测：

```python
def accuracy(out: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    preds = torch.argmax(out, dim=1)
    return (preds == yb).float().mean()
```

随机模型表现不好——预期大约**十分之一**的预测是正确的：

```python
yb = y_train[0:bs]

acc = accuracy(outs, yb)

print(acc)
```

能不能直接用优化让准确率变好？**还不行。** 训练神经网络用的是**梯度（导数）**，所以所有函数都要**可微**——输入的小变化只能引起输出的小变化。`argmax` 违反了这一点（如果索引 `0` 和索引 `N` 的值非常接近，极小的变化就能让输出改变 `N`），所以不能用。尝试反向传播求梯度会得到 **`RuntimeError`**：

```python
try:
    acc.backward()
except RuntimeError as e:
    print(e)
```

所以需要一个**可微的函数，模型越好它越小**，也就是 **`loss`**。通常的选择是最大化网络分配给正确标签的概率；更一般地，希望模型输出的概率分布与我们提供的分布一致（这里我们声称对每个标签 100% 确定，但一般情况下允许不确定性），用**交叉熵（cross entropy）**来衡量这种一致程度。交叉熵衍生出大多数损失函数，包括更熟悉的均方误差和平均绝对误差。

```python
def cross_entropy(output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -output[range(target.shape[0]), target].mean()

loss_func = cross_entropy
```

在 10 个等可能选项上随机猜测时，损失应接近 **1/10 的负对数**，即均匀随机数字的熵：

```python
print(loss_func(outs, yb), -torch.log(torch.tensor(1 / 10)))
```

现在调用 `.backward` 不会再报错：

```python
loss = loss_func(outs, yb)

loss.backward()
```

梯度去哪了？它们**被存在模型参数 `weights` 和 `bias` 的 `.grad` 属性里**：

```python
bias.grad
```

#### Defining and running the fitting loop

现在已经具备拟合神经网络所需的全部要素：数据（`x_train`、`y_train`）、带参数的网络结构（`model`、`weights`、`bias`）、支持 `.backward` 求梯度的 `loss_func`（`cross_entropy`）。用普通 Python 的 `for` 循环、索引和函数调用就能写成训练循环：

```python
lr = 0.5  # learning rate hyperparameter
epochs = 2  # how many epochs to train for

for epoch in range(epochs):  # loop over the data repeatedly
    for ii in range((n - 1) // bs + 1):  # in batches of size bs, so roughly n / bs of them
        start_idx = ii * bs  # we are ii batches in, each of size bs
        end_idx = start_idx + bs  # and we want the next bs entires

        # pull batches from x and from y
        xb = x_train[start_idx:end_idx]
        yb = y_train[start_idx:end_idx]

        # run model
        pred = model(xb)

        # get loss
        loss = loss_func(pred, yb)

        # calculate the gradients with a backwards pass
        loss.backward()

        # update the parameters
        with torch.no_grad():  # we don't want to track gradients through this part!
            # SGD learning rule: update with negative gradient scaled by lr
            weights -= weights.grad * lr
            bias -= bias.grad * lr

            # ACHTUNG: PyTorch doesn't assume you're done with gradients
            #          until you say so -- by explicitly "deleting" them,
            #          i.e. setting the gradients to 0.
            weights.grad.zero_()
            bias.grad.zero_()
```

检查是否有效：确认 **`loss` 下降、`accuracy` 上升**：

```python
print(loss_func(model(xb), yb), accuracy(model(xb), yb))
```

也可以在几个样本上跑一下模型，直观看看效果——**这对发现评估指标里的 bug 总是有帮助的**：

```python
# re-execute this cell for more samples
idx = random.randint(0, len(x_train))
example = x_train[idx:idx+1]

out = model(example)

print(out.argmax())
wandb.Image(example.reshape(28, 28)).image
```

### 6.3 Refactoring with core `torch.nn` components

这样能跑，但很繁琐、很手工：要自己追踪模型参数、逐个手动更新参数、直接遍历数据集等。而且写得很「死」：很多关于问题的假设被硬编码在循环里。比如数据存在 CSV 文件里、大到放不进内存，就得重写大部分训练代码。接下来几节用 PyTorch 的子库 **`torch.nn`、`torch.optim`、`torch.utils.data`** 逐步重构，让代码更短、更干净、更可扩展。

#### Using `torch.nn.functional` for stateless computation

先丢掉自己实现的 `cross_entropy` 和 `log_softmax`——**当你发现自己在要上生产的 PyTorch 代码里实现基础数学运算时，先花点时间看看库里是不是已经有了。这样 bug 更少、代码更快、花的力气更少。**

这两个函数都只对输入做运算、不依赖任何全局变量，所以它们的实现在 **`torch.nn.functional`** 里——**无状态（stateless）计算**所在的地方。

```python
import torch.nn.functional as F

loss_func = F.cross_entropy

def model(xb):
    return xb @ weights + bias
```

```python
print(loss_func(model(xb), yb), accuracy(model(xb), yb))  # should be unchanged from above!
```

注意 **`F.cross_entropy` 内部已经包含 log-softmax**，所以 `model` 不再需要自己做 `log_softmax`。

#### Using `torch.nn.Module` to define functions whose state is given by `torch.nn.Parameter`s

当前最大的问题之一是**状态的处理**。`model` 函数引用两个全局变量 `weights` 和 `bias`，它们对运行至关重要，却定义在函数之外，被其他操作随意修改。这源于深度神经网络的一个根本矛盾：**我们想把它们当函数用**——生产中做预测时输入进去、输出出来，和任何函数一样；**但神经网络本质上是有状态的**，因为它是**带参数的函数**，而调整这些参数正是优化的目的。

PyTorch 的解决方案是 **`nn.Module`** 类：**一个可以像函数一样调用、又像对象一样追踪状态的 Python 类**。希望 PyTorch 替我们追踪的状态 Tensor，要定义为 **`nn.Parameter`** 并作为属性挂到模型上。

```python
from torch import nn


class MNISTLogistic(nn.Module):
    def __init__(self):
        super().__init__()  # the nn.Module.__init__ method does import setup, so this is mandatory
        self.weights = nn.Parameter(torch.randn(784, 10) / math.sqrt(784))
        self.bias = nn.Parameter(torch.zeros(10))
```

使用这些状态的计算定义在 **`.forward`** 方法里。借助幕后机制，当我们把实例化的 `nn.Module` 当函数调用、传入参数时，就会调用这个方法。你也可以给自己的类定义 `__call__` 来获得类似能力。

> notebook 小字说明：这里把 `.forward` 的定义与上面的类定义分开，再手动挂到类上，只是为了在 notebook 里更容易阅读；**正常情况下应该一次性定义整个 `nn.Module`**。

```python
def forward(self, xb: torch.Tensor) -> torch.Tensor:
    return xb @ self.weights + self.bias

MNISTLogistic.forward = forward

model = MNISTLogistic()  # instantiated as an object
print(model(xb)[:4])  # callable like a function
loss = loss_func(model(xb), yb)  # composable like a function
loss.backward()  # we can still take gradients through it
print(model.weights.grad[::17,::2])  # and they show up in the .grad attribute
```

怎么应用更新？不需要像第一次实现那样访问 `model.weights.grad` 和 `model.weights`：可以通过 **`.parameters`** 方法遍历模型的所有 `torch.nn.Parameter`：

```python
print(*list(model.parameters()), sep="\n")
```

这样更新时**不再需要知道模型参数的名字**，同一个循环可以复用于不同模型。把这些包装成一个 `fit` 函数：

```python
def fit():
    for epoch in range(epochs):
        for ii in range((n - 1) // bs + 1):
            start_idx = ii * bs
            end_idx = start_idx + bs
            xb = x_train[start_idx:end_idx]
            yb = y_train[start_idx:end_idx]
            pred = model(xb)
            loss = loss_func(pred, yb)

            loss.backward()
            with torch.no_grad():
                for p in model.parameters():  # finds params automatically
                    p -= p.grad * lr
                model.zero_grad()

fit()
```

检查没把东西弄坏，即准确率仍远高于 10%：

```python
print(accuracy(model(xb), yb))
```

### 6.4 Refactoring intermediate `torch.nn` components: network layers, optimizers, and data handling

模型状态的处理已经像样了，拟合循环缩短了一半，也可以训练不同的模型。但还没完：上面很多手动步骤 `torch` 已经内置了。

#### Using `torch.nn.Linear` for the model definition

就像手写的 `cross_entropy` 可以换成工业级的 `nn.functional.cross_entropy`，也应该把自制的线性层换成专家写的版本。可以不把 `nn.Parameter`（本质上是原始 Tensor）作为属性，而是**把其他 `nn.Module` 作为属性**。PyTorch 会**递归地**把子 `nn.Module` 的 `nn.Parameter` 归到父模块上。这些 `nn.Module` 可以复用，而且已经有很多现成的：

```python
import textwrap

print("torch.nn.Modules:", *textwrap.wrap(", ".join(torch.nn.modules.__all__)), sep="\n\t")
```

我们要的是朴素的 **`nn.Linear`**，它做同样的矩阵乘法和加偏置：

```python
class MNISTLogistic(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(784, 10)  # pytorch finds the nn.Parameters inside this nn.Module

    def forward(self, xb):
        return self.lin(xb)  # call nn.Linear.forward here
```

```python
model = MNISTLogistic()
print(loss_func(model(xb), yb))  # loss is still close to 2.3
```

可以看到 `nn.Linear` 是 `model` 的「子模块」，这里看不到权重矩阵和偏置向量：

```python
print(*list(model.children()))
```

但如果查看模型的 `.parameters`，就能找到它们：

```python
print(*list(model.parameters()), sep="\n")
```

#### Applying gradients with `torch.optim.Optimizer`

用梯度优化参数、再把梯度清零是非常常见的操作，没必要手写。既然模型已经是使用 `torch.nn.Parameter` 的 `torch.nn.Module`，只需把一个 **`torch.optim.Optimizer`** 指向模型参数。顺便换成更复杂的优化器——**`Adam` 是常见的首选**。

```python
from torch import optim


def configure_optimizer(model: nn.Module) -> optim.Optimizer:
    return optim.Adam(model.parameters(), lr=3e-4)
```

```python
model = MNISTLogistic()
opt = configure_optimizer(model)

print("before training:", loss_func(model(xb), yb), sep="\n\t")

for epoch in range(epochs):
    for ii in range((n - 1) // bs + 1):
        start_idx = ii * bs
        end_idx = start_idx + bs
        xb = x_train[start_idx:end_idx]
        yb = y_train[start_idx:end_idx]
        pred = model(xb)
        loss = loss_func(pred, yb)

        loss.backward()
        opt.step()
        opt.zero_grad()

print("after training:", loss_func(model(xb), yb), sep="\n\t")
```

#### Organizing data with `torch.utils.data.Dataset`

数据也还在手动处理：输入 `x_train` 和输出 `y_train` 是分开手动对齐的。**数据对齐在 ML 中很重要**，我们需要一种把多个数据源组合起来、同时对它们索引的方法。这由 **`torch.utils.data.Dataset`** 完成：继承它并实现两个支持索引的方法 **`__getitem__`** 和 **`__len__`**。

这里稍微「偷个懒」，直接用 `text_recognizer` 库里的 **`BaseDataset`**，順便开始接触实验代码库：

```python
from text_recognizer.data.util import BaseDataset


train_ds = BaseDataset(x_train, y_train)
```

下面的单元格会打开这个类的文档，它本质上就是**同时索引两个 Tensor**，还可以对输入和目标应用变换（后面会看到）：

```python
BaseDataset??
```

代码稍微干净了一点：

```python
model = MNISTLogistic()
opt = configure_optimizer(model)


for epoch in range(epochs):
    for ii in range((n - 1) // bs + 1):
        xb, yb = train_ds[ii * bs: ii * bs + bs]  # xb and yb in one line!
        pred = model(xb)
        loss = loss_func(pred, yb)

        loss.backward()
        opt.step()
        opt.zero_grad()

print(loss_func(model(xb), yb))
```

#### Batching up data with `torch.utils.data.DataLoader`

batch 也还是手动构造的。从数据集生成 batch 是当代深度学习训练流程的核心组件，PyTorch 提供了 **`DataLoader`**：把 `Dataset` 交给它并选择 `batch_size`。可以调节 `batch_size` 以及其他参数，如 **`num_workers`** 和 **`pin_memory`**，来提升训练循环的性能。

```python
from torch.utils.data import DataLoader


train_ds = BaseDataset(x_train, y_train)
train_dataloader = DataLoader(train_ds, batch_size=bs)
```

```python
def fit(self: nn.Module, train_dataloader: DataLoader):
    opt = configure_optimizer(model)

    for epoch in range(epochs):
        for xb, yb in train_dataloader:
            pred = self(xb)
            loss = loss_func(pred, yb)

            loss.backward()
            opt.step()
            opt.zero_grad()

MNISTLogistic.fit = fit
```

```python
model = MNISTLogistic()

model.fit(train_dataloader)

print(loss_func(model(xb), yb))
```

把这个**十行的 `fit`** 与最初的训练循环对比——**更干净，而且更强大**。

#### Swapping in another model

为了说明新的 `.fit` 更强大，换一个不同的模型：从代码库 `text_recognizer` 中引入 **`MLP`（多层感知机）**：

```python
from text_recognizer.models.mlp import MLP


MLP.fit = fit  # attach our fitting loop
```

查看 `MLP` 的 `.forward`，会看到一些还没见过的模块和函数，如 **`nn.Dropout`** 和 **`F.relu`**，但它符合训练循环的接口：**`MLP` 可调用，接收 `x`，返回对 `y` 标签的猜测**。

```python
MLP.forward??
```

查看构造函数 `__init__`，可以看到 `nn.Module`（`fc` 和 `dropout`）被初始化并作为属性挂上：

```python
MLP.__init__??
```

还必须提供一个 **`data_config`** 字典，并可选地用 **`args`** 配置模块。这里只指定 `data_config` 的内容：`x` 的 **`input_dims`**，以及 `y` 中类别索引到类别标签的 **`mapping`**：

```python
digits_to_9 = list(range(10))
data_config = {"input_dims": (784,), "mapping": {digit: str(digit) for digit in digits_to_9}}
data_config
```

```python
model = MLP(data_config)
model
```

得到的 `MLP` 比 `MNISTLogistic` 稍大：

```python
model.fc1.weight
```

但这不影响拟合循环，它照样在 `train_dataloader` 的 batch 上优化这个模型，只是稍微慢一点：

```python
%%time

print("before training:", loss_func(model(xb), yb))

train_ds = BaseDataset(x_train, y_train)
train_dataloader = DataLoader(train_ds, batch_size=bs)
fit(model, train_dataloader)

print("after training:", loss_func(model(xb), yb))
```

参考：`text_recognizer/models/mlp.py` 中 `MLP` 的默认超参数为 **`FC1_DIM = 1024`、`FC2_DIM = 128`、`FC_DROPOUT = 0.5`**，结构是 `fc1 → relu → dropout → fc2 → relu → dropout → fc3`，可通过 `args` 里的 `fc1`、`fc2`、`fc_dropout` 覆盖。

### 6.5 Extra goodies: data organization, validation, and acceleration

要得到一个「拿得出手」的 DNN 拟合循环，还需要三个特性：**有组织的数据加载代码、验证、GPU 加速**。

#### Making the GPU go brrrrr

到目前为止一切都在 **CPU** 上运行。这对中小规模神经网络没问题，但计算很快会成为瓶颈。通用 CPU 太慢的问题，一般通过更专用的加速芯片解决，极端情况是只能做单一任务的 **ASIC**。幸运的是，优秀的深度学习加速芯片已经是消费级产品：**GPU**，它被设计用来并行执行大规模矩阵乘法，名字来源于它最初在游戏和 CGI 图形引擎中对形状和纹理做大规模矩阵乘法。

```python
if torch.cuda.is_available():
    !nvidia-smi
else:
    print("☹️")
```

PyTorch 允许计算在 CPU 和 GPU 上进行，甚至同时进行，这对高性能很关键。开始使用加速后，需要更精确地知道 Tensor 里的数据在哪个物理 **`torch.device`** 上。下面的单元格把模型的所有参数 **`.to`** 到 GPU（**这也是使用 `torch.nn.Parameter` 而不是自己管理参数的好理由**），再把一个 batch 的输入和目标也移过去，然后应用模型并计算损失。确认是否成功，看输出中 loss Tensor 旁边的设备名。

```python
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

model.to(device)

loss_func(model(xb.to(device)), yb.to(device))
```

不重写整个 `.fit`，而是利用 `BaseDataset` 的特性：可以提供一个作用在输入上的 **`transform`** 和一个作用在标签上的 **`target_transform`**。在 FSDL 代码库中，这个特性用于 reshape、resize、归一化等数据准备；这里用它把 Tensor 放到合适的设备上。

```python
def push_to_device(tensor):
    return tensor.to(device)

train_ds = BaseDataset(x_train, y_train, transform=push_to_device, target_transform=push_to_device)
train_dataloader = DataLoader(train_ds, batch_size=bs)
```

**不需要改动拟合代码就能在 GPU 上运行。** 注意：由于这个模型和数据很小，加速有时比较有限（比如 **2x**）；对更大的模型，GPU 加速很容易让迭代快 **50–100x**。

```python
%%time

model = MLP(data_config)
model.to(device)

model.fit(train_dataloader)

print(loss_func(model(push_to_device(xb)), push_to_device(yb)))
```

编写高性能 GPU 加速的神经网络代码很有挑战，坑很多，所以默认策略是**模仿（基于已验证的优质代码）**，并对改动保持近乎偏执的保守。入门可以读 **Horace He 的博客**。

#### Adding validation data and organizing data code with a `DataModule`

只在见过的数据上表现好并不了不起——网络完全可以记住每个输入数字的标签。需要在**没有直接用于优化模型的数据**上检查性能，通常叫**验证集（validation set）**。

开头已经下载了验证集，但数据加载代码（ML 代码库里常被忽视的部分）很容易变乱、失去同步。一个合适的 **`DataModule`** 把在机器上准备数据所需的全部代码收集起来，组织成一组 `Dataset`，再把这些 `Dataset` 变成 `DataLoader`：

```python
class MNISTDataModule:
    url = "https://github.com/pytorch/tutorials/raw/master/_static/"
    filename = "mnist.pkl.gz"
    
    def __init__(self, dir, bs=32):
        self.dir = dir
        self.bs = bs
        self.path = self.dir / self.filename

    def prepare_data(self):
        if not (self.path).exists():
            content = requests.get(self.url + self.filename).content
            self.path.open("wb").write(content)

    def setup(self):
        with gzip.open(self.path, "rb") as f:
            ((x_train, y_train), (x_valid, y_valid), _) = pickle.load(f, encoding="latin-1")

        x_train, y_train, x_valid, y_valid = map(
            torch.tensor, (x_train, y_train, x_valid, y_valid)
            )
        
        self.train_ds = BaseDataset(x_train, y_train, transform=push_to_device, target_transform=push_to_device)
        self.valid_ds = BaseDataset(x_valid, y_valid, transform=push_to_device, target_transform=push_to_device)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train_ds, batch_size=self.bs, shuffle=True)
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.valid_ds, batch_size=2 * self.bs, shuffle=False)
```

把 `DataModule` 接进拟合流程，按需调用它的方法：

```python
def fit(self: nn.Module, datamodule):
    datamodule.prepare_data()
    datamodule.setup()

    val_dataloader = datamodule.val_dataloader()
    
    self.eval()
    with torch.no_grad():
        valid_loss = sum(loss_func(self(xb), yb) for xb, yb in val_dataloader)

    print("before start of training:", valid_loss / len(val_dataloader))

    opt = configure_optimizer(model)
    train_dataloader = datamodule.train_dataloader()
    for epoch in range(epochs):
        self.train()
        for xb, yb in train_dataloader:
            pred = self(xb)
            loss = loss_func(pred, yb)

            loss.backward()
            opt.step()
            opt.zero_grad()

        self.eval()
        with torch.no_grad():
            valid_loss = sum(loss_func(self(xb), yb) for xb, yb in val_dataloader)

        print(epoch, valid_loss / len(val_dataloader))


MNISTLogistic.fit = fit
MLP.fit = fit
```

现在拟合代码里的「隐藏状态」大大减少：只要定义好 `MNISTLogistic` 和 `MNISTDataModule`，用下面的单元格就能训练网络：

```python
model = MLP(data_config)
model.to(device)

datamodule = MNISTDataModule(dir=path, bs=32)

model.fit(datamodule=datamodule)
```

`.fit` 里还有两处变化：

- **`self.eval` vs `self.train`**：有些神经网络组件在训练和生产 / 评估时行为不同，最常见的是 **Dropout** 和 **BatchNorm**。有了验证循环后必须考虑这一点。
- **`torch.no_grad` 的回归**：前几种实现里用 `torch.no_grad` 避免在更新参数时追踪梯度；现在用它**避免在验证时追踪梯度**。

代码又开始变复杂了：又回到大约 **30 行**，和一开始差不多（但功能多得多！）。就像 `torch.nn` 为定义网络、遍历 batch、计算梯度提供工具和接口一样，PyTorch 之上的框架，如 **PyTorch Lightning**，在更高的抽象层次上为神经网络训练提供工具和接口。**严肃的深度学习代码库应该使用这一层抽象的框架**，无论是流行的开源框架还是内部自研的。但大多数这类框架仍然需要你熟悉核心 PyTorch：**至少要会定义模型，通常也要会定义数据流水线。**

## 7. 运行 notebook 与做练习

**04:50** 「So just two last things that I want to cover at a meta level about these labs and notebooks.」

### 7.1 按从上到下的顺序执行

**第一点：要线性地运行这些 notebook，也就是从上到下。**

![随机样本单元格执行后报错 NameError: name 'x_train' is not defined](slides/20_nameerror_x_train.webp)

演示：如果一路往下滚动阅读、没有执行单元格，碰到一个感兴趣的单元格就直接运行，会得到错误。屏幕上的报错：

```text
NameError                                 Traceback (most recent call last)
<ipython-input-6-3e17bf3a54bb> in <module>()
      5 
      6 import text_recognizer.metadata.mnist as metadata # metadata module holds metadata separate from data
      7 
----> 8 idx = random.randint(0, len(x_train))
      9 example = x_train[idx]
     10 

NameError: name 'x_train' is not defined
```

原因：**运行到这个单元格时，默认你已经运行了它之前的所有单元格。**

![向上滚动到定义 x_train 的 torch.tensor 转换单元格](slides/21_where_x_train_defined.webp)

**05:17** 讲者向上滚动，指出 **`x_train` 是在前面构建数据集时定义的**。屏幕上这一段：

```python
import torch


x_train, y_train, x_valid, y_valid = map(
    torch.tensor, (x_train, y_train, x_valid, y_valid)
)
```

下面依次是 `print(x_train, y_train, sep="\n")`、索引 `y_train[0], x_train[0, ::2]`、`x_train.ndim, y_train.ndim` 等单元格。

![Runtime 菜单展开，列出 Run before 等选项](slides/22_runtime_menu.webp)

**05:22** 遇到这种情况，可以**运行当前单元格之前的所有单元格**。在 Colab 中的做法是 **Runtime → Run before**。屏幕上 Runtime 菜单的选项：

| 菜单项 | 快捷键 |
| --- | --- |
| Run all | Ctrl/⌘F9 |
| Run before | Ctrl/⌘F8 |
| Run the focused cell | Ctrl+Enter |
| Run selection | Ctrl+Shift+Enter |
| Run after | Ctrl+F10 |
| Interrupt execution | Ctrl+M I |
| Restart runtime | Ctrl+M . |
| Restart and run all | — |
| Disconnect and delete runtime | — |
| Change runtime type | — |
| Manage sessions | — |
| View runtime logs | — |

其他类型的 notebook 也应该有类似的功能。

![执行 Run before 后，随机样本单元格成功输出 tensor(8) 和手写数字 8 的图片](slides/23_run_before_success_digit8.webp)

**05:35** 再执行这个单元格，就能正常运行：它里面的变量都已定义、库都已导入、环境都已设置好。屏幕输出 **`tensor(8)`**，下方显示一张手写数字 **8** 的图片。

![Runtime 菜单中光标停在 Restart runtime](slides/24_restart_runtime.webp)

**05:42** 如果这样做也没用，就**从头开始 notebook**：在 Colab 中是 **Runtime → Restart runtime**，这样会回到起点。

### 7.2 结尾的练习与星级

![Exercises：一星题 Try out different hyperparameters for the MLP and for training](slides/25_exercise_one_star.webp)

**05:55** 最后一点：lab notebook 结尾的 **Exercises**。

- 这些练习是为了让你**在技术栈的这个特定组件上深入学习**；
- **不以任何方式强制**，是为了你的学习收益而设置的；
- 比如这次你不想多学 PyTorch，没关系；也许之后你会想多学 **AWS Lambda**。

**06:18** 练习用小星星标记，**星星表示完成练习的难度，或者说需要投入的精力**。

- **一星**：通常只是**修改一个已经实现好的函数的参数**，看看它们的作用；或者**把已经讲过的某个库组件用在稍有不同的地方**。

屏幕上的一星题 **🌟 Try out different hyperparameters for the `MLP` and for training.**：

> The `MLP` class is configured via the `args` argument to its constructor, which can set the values of hyperparameters like the width of layers and the degree of dropout.

```python
MLP.__init__??
```

> As the type signature indicates, `args` is an `argparse.Namespace`. `argparse` is used to build command line interfaces in Python, and later on we'll see how to configure models and launch training jobs from the command line in the FSDL codebase.
>
> For now, we'll do it by hand, by passing a dictionary to `Namespace`.
>
> Edit the cell below to change the `args`, `epochs`, and `b`atch `s`ize.
>
> Can you get a final `valid`ation `acc`uracy of 98%? Can you get to 95% 2x faster than the baseline `MLP`?

```python
%%time 
from argparse import Namespace  # you'll need this

args = None  # edit this

epochs = 2  # used in fit
bs = 32  # used by the DataModule


# used in fit, play around with this if you'd like
def configure_optimizer(model: nn.Module) -> optim.Optimizer:
    return optim.Adam(model.parameters(), lr=3e-4)


model = MLP(data_config, args=args)
model.to(device)

datamodule = MNISTDataModule(dir=path, bs=bs)

model.fit(datamodule=datamodule)
```

评估验证准确率的单元格：

```python
val_dataloader = datamodule.val_dataloader()
valid_acc = sum(accuracy(model(xb), yb) for xb, yb in val_dataloader) / len(val_dataloader)
valid_acc
```

![三星题 Write your own nn.Module 的说明与起始代码](slides/26_exercise_three_star.webp)

- **其他练习最多标三星**。**三星练习**需要你**阅读所用某个库的文档，并扩展我们做过的内容**：添加新的部分、实现新的功能。
- 还会有一些**二星练习，介于两者之间**。

屏幕上的三星题 **🌟🌟🌟 Write your own `nn.Module`.**：

> Designing new models is one of the most fun aspects of building an ML-powered application.
>
> Can you make an `nn.Module` that looks different from the standard `MLP` but still gets 98% validation accuracy or higher? You might start from the `MLP` and add more layers to it while adding more bells and whistles. Take care to keep the shapes of the `Tensor`s aligned as you go.
>
> Here's some tricks you can try that are especially helpful with deeper networks:
> - Add `BatchNorm` layers, which can improve training stability and loss conditioning
> - Add a linear "skip connection" layer that is applied to the inputs and whose outputs are added directly to the last layer's outputs
> - Use other activation functions, like `selu` or `mish`
>
> If you want to make an `nn.Module` that can have different depths, check out the `nn.Sequential` class.

```python
class YourModel(nn.Module):
    def __init__(self):  # add args and kwargs here as you like
        super().__init__()
        # use those args and kwargs to set up the submodules
        self.ps = nn.Parameter(torch.zeros(10))

    def forward(self, xb):  # overwrite this to use your nn.Modules from above
        xb = torch.stack([self.ps for ii in range(len(xb))])
        return xb
    
    
YourModel.fit = fit  # don't forget this!
```

```python
model = YourModel()
model.to(device)

datamodule = MNISTDataModule(dir=path, bs=bs)

model.fit(datamodule=datamodule)
```

```python
val_dataloader = datamodule.val_dataloader()
valid_acc = sum(accuracy(model(xb), yb) for xb, yb in val_dataloader) / len(val_dataloader)
valid_acc
```

### 7.3 收尾

**06:55** 「That's all I have to say about this lab, so go ahead dive right in, start learning about PyTorch and `torch.nn`. And I will see you in the next lab on **PyTorch Lightning and convolutional networks**.」

---

## 8. 工程经验

1. **每个实验先跑 Setup 单元格。** Colab 上它负责 clone 仓库、安装依赖；本地它只负责切到正确目录。重复运行不会重复安装（`bootstrap.run = False`），需要重装时改成 `True`。跑完看 `!pwd` 输出确认在 `.../lab01`，`%ls` 输出里有 `notebooks/` 和 `text_recognizer/`。
2. **把 notebook 当可编辑的工作台，而不是只读文档。** 随时插入单元格运行 `!find`、`!ls` 等 shell 命令查看目录结构，或写 Python 代码做实验。
3. **用 `??` 读库源码。** `obj??` 会在 notebook 内展示对象的源码和文档，比只看输出更能理解库在做什么。本集用它看到了 `text_recognizer.data.util` 里的 `BaseDataset`。
4. **notebook 必须从上到下执行。** 跳着运行常见报错是 `NameError: name 'x_train' is not defined`。先用 **Runtime → Run before** 补跑前面的单元格；仍不行就 **Runtime → Restart runtime** 从头开始。
5. **先手写再抽象地学框架。** 先用 `torch.Tensor` + 数学运算 + Python 循环写出完整训练，再依次换成 `torch.nn.functional`（无状态函数）、`nn.Module`/`nn.Parameter`（状态）、`nn.Linear`（层）、`torch.optim`（更新与清零梯度）、`Dataset`/`DataLoader`（数据与 batch），最后加上 GPU、验证集和 `DataModule`。这样每引入一个抽象，都知道它替你做了哪一步。
6. **不要重复造基础数学轮子。** 生产代码里要写基础数学运算时，先查库里有没有现成实现，bug 更少、速度更快。
7. **梯度要显式清零。** 手写循环里参数更新要放在 `torch.no_grad()` 中，并在更新后调用 `.grad.zero_()`；PyTorch 会累积梯度，不会自动清零。
8. **准确率不可微，训练要用 loss。** `argmax` 不可微，不能直接对 accuracy 反向传播；分类任务用交叉熵。
9. **上 GPU 时模型和数据都要在同一设备。** `model.to(device)` 加数据 `.to(device)`；可以借助 `BaseDataset` 的 `transform`/`target_transform` 在取数据时搬到设备上，而不改训练循环。小模型加速可能只有约 2x，大模型可达 50–100x。
10. **验证要切到 `eval()` 并关闭梯度。** 验证循环里用 `self.eval()` + `torch.no_grad()`，训练前切回 `self.train()`，因为 Dropout、BatchNorm 在两种模式下行为不同。
11. **练习按星级选做。** 一星改参数，三星读文档并扩展功能，二星居中；不强制，但一星题给出了明确目标：最终验证准确率 **98%**，或比基线 MLP **快 2x** 达到 **95%**。
12. **课程代码库是迭代增长的。** lab01 只有 `text_recognizer`（data + models），lab02 新增 `training`，`text_recognizer` 里新增 `lit_models`；本地开发每周可重新 clone 或 `git pull`。

---

## 9. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或转写 |
| --- | --- | --- |
| 课程年份 | 标题 **(FSDL 2022)**；开场「2022 edition」 | 一次转写误作「2021」 |
| 片长 | **7:09**（428.96 秒） | — |
| 讲者 | **Charles**（GitHub **charlesfrye**） | 一致 |
| 仓库短链 | 叠加字幕 **fsdl.me/2022-repo-labs** | — |
| 仓库提交数 | **35 commits** | — |
| 仓库统计 | **41 stars** · **3 watching** · **9 forks** | — |
| 语言占比 | **Jupyter Notebook 77.6%** · **Makefile 0.3%** | — |
| 已有实验文件夹 | **lab01、lab02、lab03** | 一次转写「Labs 1, 3」漏掉 2 |
| lab01 库 | 只有 **text_recognizer**（data、models 两块） | 一致 |
| lab02 新增 | 目录新增 **training**；`text_recognizer` 新增 **lit_models** | 口播「lightning models」 |
| 更新方式 | 叠加字幕 **clone it again** / **\*pull it** | 口播只说 clone again |
| Setup 预计时长 | notebook 文字 **about three minutes** | — |
| Setup 实际用时 | 状态栏 **52s**，completed at 7:58 PM | — |
| Setup 输出目录 | **/content/fsdl-text-recognizer-2022-labs/lab01**；`notebooks/  text_recognizer/` | — |
| `find` 输出 | models、data、metadata 三个文件夹及 `.py` 文件 | 口播只提 models 和 data |
| 跳跑报错 | **NameError: name 'x_train' is not defined**（`<ipython-input-6-...>`） | 一致 |
| Run before 后输出 | **tensor(8)** 与手写数字 **8** 图片 | — |
| 快捷键 | Run before **Ctrl/⌘F8**；Restart runtime **Ctrl+M .** | — |
| 一星目标 | 验证准确率 **98%**；或 **2x** 更快达到 **95%** | — |
| 练习默认值 | `epochs = 2`，`bs = 32`，Adam `lr=3e-4` | — |
| 三星目标 | 与标准 MLP 不同的 `nn.Module`，验证准确率 **98%** 或更高 | — |
| 下一集 | **PyTorch Lightning and convolutional networks** | — |
| 专名转写 | **Colab**→CoLab/Coab；**Jupyter**→Jupiter；**PyTorch**；**BaseDataset**；**AWS Lambda** | 正文已按屏幕校正 |

---

## 10. 本集关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=9w8CVuHUk8U |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| Lab 01 Colab | https://fsdl.me/lab01-colab |
| 实验仓库 | https://fsdl.me/2022-repo-labs |
| 本地环境配置 | http://fsdl.me/2022-local-setup |
| 课程主页 | https://fullstackdeeplearning.com/course/2022/ |

---

## 11. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:17 | 开场：第一个正式实验，讲者 Charles 自我介绍 |
| 00:17–00:39 | GitHub 实验仓库首页，lab01/lab02/lab03，迭代搭建文本识别代码库 |
| 00:39–01:03 | lab01 的 `text_recognizer`（data + models）；lab02 新增 `training` 与 `lit_models` |
| 01:03–01:46 | 本地开发：clone / pull、进入 lab 文件夹用 Jupyter 打开；本地需要带 GPU 的 Linux；最简单是 Colab |
| 01:46–02:02 | README 的 Colab 表格，点击 Lab 01 的 Open in Colab |
| 02:02–02:55 | notebook 开头与目录；运行 Setup 单元格；输出 lab01 目录 |
| 02:55–03:59 | notebook 可编辑：新增单元格、`!find text_recognizer`、`import ... as util`、`util??` 看到 `BaseDataset` |
| 03:59–04:50 | 实验目标：先用纯 PyTorch 的 Tensor 与数学运算完成训练，再逐步换成高层抽象 |
| 04:50–05:55 | 从上到下运行；跳跑导致 `x_train` 未定义；Runtime → Run before；Restart runtime |
| 05:55–06:55 | 结尾 Exercises 与星级含义（一星 / 二星 / 三星） |
| 06:55–07:09 | 收尾：开始学 PyTorch 与 `torch.nn`，下个实验是 PyTorch Lightning 与卷积网络 |
