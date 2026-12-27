# FSDL 2022｜Lab 02: PyTorch Lightning and Convolutional NNs 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——如何从 GitHub / Colab 打开 **Lab 02a** 与 **Lab 02b**，**为什么要用 PyTorch Lightning**，Lightning 的四个关键部件（**LightningModule**、**LightningDataModule**、**Trainer**、**Callbacks**），FSDL 代码库里新增的 **`text_recognizer/lit_models`** 与 **`training/run_experiment.py`**，用 `run_experiment` 在 **EMNIST** 上训练 **CNN** 时屏幕上出现的硬件信息、模型摘要、epoch 进度、验证、测试指标和 checkpoint，如何**从 checkpoint 重载模型并交互式看预测**，以及为什么单字符识别会遇到 **0 / O / o** 歧义，最后如何用 **Brown corpus** 句子和 EMNIST 手写字符**合成文本行**（**EMNISTLines**）。重点已用**加粗**标出。
>
> 关键 notebook、代码、训练输出和合成数据截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 02: PyTorch Lightning and Convolutional NNs (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=6fSd8RdtDBs |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表中的 **第 4** 集） |
| 时长 | **8:36**（**516.3** 秒） |
| 上传 | **2022-08-11**；频道 **The Full Stack** |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 配套 notebook | [Lab 02a Colab](https://fsdl.me/lab02a-colab)、[Lab 02b Colab](https://fsdl.me/lab02b-colab) |
| 代码仓库 | https://fsdl.me/2022-repo-labs （屏幕上的仓库名 **full-stack-deep-learning/fsdl-text-recognizer-2022-labs**） |
| 本地安装说明 | http://fsdl.me/2022-local-setup |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Getting started with Lab 02 |
| 00:56 | Why Lightning? |
| 02:28 | Using training/run_experiment.py |
| 05:12 | Loading checkpoints and interacting with models |
| 06:43 | Training a CNN on synthetic data |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名和数字以**屏幕为准**；口播与屏幕不一致的地方见文末「数字核对与口播勘误」。

**画面说明**：截图均为源视频**完整 16:9** 帧，**1920×1080**，没有裁切。右下角圆形讲者摄像头属于原画面，予以保留。讲者提到进度条右侧的指标被自己的头像挡住，这一点在对应小节按屏幕上能读到的部分记录。

---

## 目录

1. [开场：Lab 02 的两个 notebook](#1-开场lab-02-的两个-notebook)
2. [Why Lightning?：手写训练循环的局限](#2-why-lightning手写训练循环的局限)
3. [Lightning 的四个关键部件](#3-lightning-的四个关键部件)
4. [FSDL 代码库里的 Lightning：lit_models 与 run_experiment.py](#4-fsdl-代码库里的-lightninglit_models-与-run_experimentpy)
5. [切到 Lab 02b：卷积内容留给 notebook，视频聚焦训练脚本](#5-切到-lab-02b卷积内容留给-notebook视频聚焦训练脚本)
6. [用 run_experiment 在 EMNIST 上训练 CNN](#6-用-run_experiment-在-emnist-上训练-cnn)
7. [从 checkpoint 重载模型，并交互式看预测](#7-从-checkpoint-重载模型并交互式看预测)
8. [合成文本行：EMNISTLines](#8-合成文本行emnistlines)
9. [工程经验](#9-工程经验)
10. [数字核对与口播勘误](#10-数字核对与口播勘误)
11. [本集关键链接速查](#11-本集关键链接速查)
12. [附录：本集时间线](#12-附录本集时间线)

---

## 1. 开场：Lab 02 的两个 notebook

![开场：讲者在终端监控画面前介绍 Lab 02](slides/01_intro_speaker.webp)

**00:00** 讲者开场：欢迎来到 **FSDL 2022 的第二个实验（the second lab）**。今天覆盖两块内容：**PyTorch Lightning** 和 **卷积神经网络（convolutional neural networks）**。

开场画面是讲者的圆形摄像头叠在终端壁纸上。壁纸里能看到 `htop` 进程列表、`nvidia-smi`（日期 **Fri Aug 5 18:05:03 2022**，Driver Version **470.86**）等监控输出。这只是背景，不是本集讲解内容。

![GitHub 仓库根目录：full-stack-deep-learning/fsdl-text-recognizer-2022-labs](slides/02_github_repo_root.webp)

和上一集一样，从 **labs 的 GitHub 仓库**开始。屏幕上的仓库是：

- **full-stack-deep-learning/fsdl-text-recognizer-2022-labs**，标记 **Public**
- 分支 **main**，**1 branch**，**0 tags**
- 右侧 About：**Complete deep learning project developed in Full Stack Deep Learning 2022 edition.**
- **41 stars**，**3 watching**，**9 forks**
- Languages：**Jupyter Notebook 77.6%**，**Makefile 0.3%**
- 根目录可见 `.github`、`data/raw`、`lab01`、`lab02`、`lab03`、`requirements`、`setup`，以及 `Makefile`、`environment.yml`、`overview.ipynb` 等

讲者说：无论是在 GitHub 上看，还是已经 clone 到本地，进入 **lab02** 文件夹。

![lab02/notebooks 目录：lab01_pytorch.ipynb、lab02a_lightning.ipynb、lab02b_cnn.ipynb](slides/03_lab02_notebooks.webp)

**lab02** 里有三个子目录：

| 目录 | 屏幕上的最近提交说明 |
| --- | --- |
| **notebooks** | updates pre-labs, speeds up colab install |
| **text_recognizer** | adds smarter handling of num_workers in DDP settings |
| **training** | applies black formatting |

进入 **notebooks** 后，这一次有**两个**实验 notebook，外加上一集的 notebook：

- `lab01_pytorch.ipynb`
- **`lab02a_lightning.ipynb`**
- **`lab02b_cnn.ipynb`**

讲者说明：一个讲 **PyTorch Lightning**，一个讲 **卷积神经网络**。他再次通过 **Colab** 使用这些 notebook。

![README 底部的 Colab 徽章，箭头指向 Lab 02a 和 Lab 02b](slides/04_readme_colab_badges.webp)

回到仓库主页，向下滚到 README 底部。标题是：

**Click the badges below to access individual lab notebooks on Colab**

表格列出：

| Notebook | Link |
| --- | --- |
| Lab 00: Overview | Open in Colab |
| Lab 01: Deep Neural Networks in PyTorch | Open in Colab |
| **Lab 02a: PyTorch Lightning** | Open in Colab |
| **Lab 02b: Training a CNN on Synthetic Handwriting Data** | Open in Colab |
| Lab 03: Transformers and Paragraphs | Open in Colab |

屏幕上有红色箭头指向 **Lab 02a** 和 **Lab 02b** 的徽章。README 上方还能看到课程后续安排的几句话，例如用 Weights & Biases 管理实验、用 pre-commit 和 GitHub Actions 做质量保障和持续集成、把预测系统做成 REST API 并用 Docker 部署到 AWS Lambda、用 Gradio 做前端、用 Gantry 做监控告警。这些是仓库 README 的课程路线，不是本集展开的内容。

讲者点击徽章，在 Colab 中打开 notebook。

---

## 2. Why Lightning?：手写训练循环的局限

![lab02a 的 Why Lightning?：训练循环伪代码，损失写成 some_loss_function(inputs, outputs)](slides/05_why_lightning_pseudocode.webp)

**约 00:42** 打开第一个 notebook：**Lab 02a: PyTorch Lightning**。它介绍 **PyTorch Lightning**，也就是架在 PyTorch 之上的**训练框架**。

左侧目录在这一段一直可见：

- Lab 02a: PyTorch Lightning
  - What You Will Learn
  - Setup
- **Why Lightning?**
- **The pl.LightningModule**
  - training_step
  - configure_optimizers
- **The pl.Trainer**
- **Training with PyTorch Lightning in the FSDL Codebase**
- **Extra Goodies**
  - pl.LightningDataModule
  - pl.Callback
  - torchmetrics
- **Exercises**
  - Add a validation_step to the LinearRegression class.
  - Add a test_step to the LinearRegression class and a test_dataloader to the CorrelatedDataModule.
  - Make a version of the LinearRegression class that calculates the ExplainedVariance metric during training and validation.

屏幕正文 **Why Lightning?** 写道：

> PyTorch is a powerful library for executing differentiable tensor operations with hardware acceleration and includes many neural network primitives, but it has no concept of "training". At a high level, an `nn.Module` is a stateful function with gradients and a `torch.optim.Optimizer` can update that state using gradients, but there's no pre-built tools in PyTorch to iteratively generate those gradients from data.

也就是说：**PyTorch 能做可微张量运算和硬件加速，也提供神经网络基本组件，但 PyTorch 本身没有“训练”这个概念。** `nn.Module` 是带梯度的有状态函数，`torch.optim.Optimizer` 能用梯度更新状态，但**没有现成工具**负责从数据里一轮一轮地产生这些梯度。

所以很多人用 PyTorch 时，第一件事就是自己写一个**训练循环**，遍历 `DataLoader`。屏幕上的伪代码是：

```python
for batch in dataloader:
    inputs, targets = batch

    outputs = model(inputs)
    loss = some_loss_function(inputs, outputs)

    optimizer.zero_gradients()
    loss.backward()

    optimizer.step()
```

屏幕上损失那一行印的是 **`some_loss_function(inputs, outputs)`**。按屏幕记录。

伪代码下面的 notebook 文字继续说：这是一个可靠的起点，但马上会冒出别的需求。

- 要在**验证集和测试集**上跑模型，它们需要各自的 `DataLoader`。
- 训练结束后要**保存模型**；长时间任务还希望保存**checkpoint**，崩溃后能恢复。
- 许多领域要追求更好的效果，就需要把训练**分布到多台机器、多个节点，以及节点内的多块 GPU**。
- 这还只是冰山一角，而且这些功能要能服务于**很多模型和很多数据集**，而不只是眼下正在写的这一个。

讲者的口播把这段和 **Lab 1** 连起来：

- Lab 1 只用 **torch 的组件**写训练循环：从 **torch tensors** 开始，再加上 **`torch.nn`** 和 PyTorch 里的其他库，最后得到类似屏幕上这段伪代码的东西。
- 对当时那个 notebook 里的问题，这套写法**效果不错**：**固定数据集、相当简单的模型**。
- 一旦开始加更多功能，例如 **GPU 加速**，就会发现它**不够灵活**，处理不了想处理的全部问题。
- 一般来说，自己写的 PyTorch 训练循环**很难复用**，除非你已经写过足够多次，知道将来会想做哪些事。
- 而且这是很多人都会做的事：用 PyTorch，通常就是为了训练神经网络，于是会反复碰到 **DataLoader**、**在 GPU 之间来回搬数据**、**应用梯度**。这些是**共享的样板代码（shared boilerplate）**，而且有很多**尖锐的边角（sharp edges）**：难处理的地方、出人意料的行为。
- 这是典型的应该**用库或框架，而不是自己从头造**的场景。**PyTorch Lightning** 是 PyTorch 训练框架里最流行的之一。

---

## 3. Lightning 的四个关键部件

![目录中的红色箭头指向 The pl.Trainer](slides/06_toc_lightning_trainer.webp)

![目录中的红色箭头指向 Extra Goodies 下的 pl.Callback](slides/07_toc_lightning_callback.webp)

**约 01:55** 讲者说：PyTorch Lightning 是一个**功能非常丰富**的库，组件很多。本集聚焦其中**最重要的几个**：

1. **Lightning modules（`pl.LightningModule`）**  
   架在 **torch modules** 之上，把模型和**训练过程**接起来。

2. **Lightning data modules（`pl.LightningDataModule`）**  
   用来组织 **torch 的 DataLoader 和 Dataset**。

3. **PyTorch Lightning Trainer（`pl.Trainer`）**  
   把上面这些东西放到一起，执行真正的**训练循环、验证循环和测试循环**。

4. **Lightning callbacks**  
   用来给训练**添加功能**。讲者举的例子是：可以**打开 model checkpointing**，也可以**关掉 model checkpointing**，而**不必改写代码**。

讲者接着说明本视频的取舍：**notebook 会带着你走一遍 PyTorch Lightning 及其组件，但他不打算把视频花在那一部分。** 他要聚焦的是：**Lightning 怎样用在正在搭建的 Full Stack Deep Learning 代码库里**，这个代码库的目标是做出文本识别系统。

他还交代了整门实验课的推进方式：**每个 lab 都会往这个代码库里加新组件**，慢慢地、迭代地，把它建成一个能够**训练模型、部署模型、监控模型**的代码库。**上一个 lab 里只有 models 和 data。**

---

## 4. FSDL 代码库里的 Lightning：lit_models 与 run_experiment.py

![Training with PyTorch Lightning in the FSDL Codebase：lit_models 与 training 目录的代码单元](slides/08_fsdl_codebase_training.webp)

**约 02:32** 画面进入 **Training with PyTorch Lightning in the FSDL Codebase**。屏幕文字：

> The `LightningModule`s in the FSDL codebase are stored in the `lit_models` submodule of the `text_recognizer` module.
>
> For now, we've just got some basic models. We'll add more as we go.

口播对应：现在 `text_recognizer` 库多了一个新组件 **`lit_models`**，里面放 **PyTorch Lightning modules**。目前只有一个**基线版本（baseline）**，后续实验会继续往里加。

![列出 text_recognizer/lit_models 与 training 目录](slides/09_lit_models_and_training_ls.webp)

屏幕上的单元和输出：

同一组列表单元在较早画面上的执行编号是 **[48]** 和 **[49]**；后面重新执行后，编号变成 **[80]** 和 **[81]**。下面按列出输出的那一帧记录：

```text
[80] !ls text_recognizer/lit_models

    base.py    __init__.py    __pycache__
```

更大的新增是：现在在 text recognizer 之上多了一个库 **`training`**。它包含训练模型所需的东西，其中最重要的是脚本 **`run_experiment.py`**。之后会用这个脚本训练模型。

> We also have a folder called `training` now.
>
> This contains a script, `run_experiment.py`, that is used for running training jobs.
>
> In case you want to play around with the training code in a notebook, you can also load it as a module:

```text
[81] !ls training

    __init__.py    __pycache__    run_experiment.py    util.py
```

讲者说：这个脚本可以在 Jupyter notebook 里运行。notebook 里有示例命令，展示如何拿到脚本的帮助文档。但**不一定只能把它当脚本用**：它也是 `training` 里**可导入的模块**，可以把它带进 Jupyter notebook，查看它的组成部分，动态地试用。

![run_experiment 的文档字符串：示例命令与 --help](slides/10_run_experiment_docstring.webp)

导入并打印文档：

```python
import training.run_experiment

print(training.run_experiment.__doc__, training.run_experiment.main.__doc__)
```

屏幕打印出的文档是：

```text
Experiment-running framework.
Run an experiment.

Sample command:
```
python training/run_experiment.py --max_epochs=3 --gpus='0,' --num_workers=20 --model_class=MLP --data_class=MNIST
```

For basic help documentation, run the command
```
python training/run_experiment.py --help
```

The available command line args differ depending on some of the arguments, including --model_class and --data_class.

To see which command line args are available and read their documentation, provide values for those arguments
before invoking --help, like so:
```
python training/run_experiment.py --model_class=MLP --data_class=MNIST --help
```
```

要点：

- 示例命令同时指定了 **`--max_epochs=3`**、**`--gpus='0,'`**、**`--num_workers=20`**、**`--model_class=MLP`**、**`--data_class=MNIST`**。
- **可用的命令行参数会随 `--model_class` 和 `--data_class` 变化。**
- 想看某个模型和数据集组合下有哪些参数、以及它们的文档，要**先给出这些参数，再加 `--help`**。

后面的单元说明 Trainer 是怎样接进来的：

> We build the `Trainer` from command line arguments:

```python
# how the trainer is initialized in the training script
!grep "pl.Trainer.from" training/run_experiment.py
```

> so all the configuration flexibility and complexity of the `Trainer` is available via the command line.
>
> Docs for the command line arguments for the trainer are accessible with `--help`:

```python
# displays the first few flags for controlling the Trainer from the command line
!python training/run_experiment.py --help | grep "pl.Trainer" -A 24
```

也就是说：**Trainer 由命令行参数构建**，因此 Trainer 的配置灵活性和复杂性都可以通过命令行使用。这两个 grep / help 单元在画面上主要展示代码本身。

> We'll use `run_experiment` in Lab 02b to train convolutional neural networks.

讲者说：**这个训练脚本真正被用起来，是在第二个实验里训练卷积神经网络。** 于是切到 Lab 02b。

![Extra Goodies：LightningDataModule、Callback、torchmetrics](slides/11_extra_goodies.webp)

在切走之前，画面下方露出 **Extra Goodies**：

> The `LightningModule` and the `Trainer` are the minimum amount you need to get started with PyTorch Lightning.
>
> But they aren't all you need.
>
> There are many more features built into Lightning and its ecosystem.
>
> We'll cover three more here:
>
> - `pl.LightningDataModule`s, for organizing dataloaders and handling data in distributed settings
> - `pl.Callback`s, for adding "optional" extra features to model training
> - `torchmetrics`, for efficiently computing and logging

**`LightningModule` 和 `Trainer` 是上手 Lightning 的最小集合，但不是全部。** notebook 还会再讲三个：

- **`pl.LightningDataModule`**：组织 dataloader，并处理分布式场景下的数据。
- **`pl.Callback`**：给模型训练加上“可选”的额外功能。
- **`torchmetrics`**：高效地计算和记录指标。屏幕这一行在底部被截断，可见部分到 “computing and logging”。

目录里的练习是 notebook 留给读者的，视频没有做这些练习：给 `LinearRegression` 加 `validation_step`；加 `test_step` 并给 `CorrelatedDataModule` 加 `test_dataloader`；以及在训练和验证中计算 `ExplainedVariance`。

---

## 5. 切到 Lab 02b：卷积内容留给 notebook，视频聚焦训练脚本

![lab02b：Training a CNN on EMNIST with the Lightning Trainer and run_experiment](slides/12_lab02b_training_section.webp)

**约 03:56** 打开 **lab02b_cnn.ipynb**。讲者说：第二个实验 **Lab 02b** 讲卷积神经网络。关于**卷积是什么、为什么用卷积**，以及**怎样设计卷积神经网络**，notebook 里材料很多。**请自己把 notebook 读一遍来获取这些信息。** 这个视频里，他想聚焦的是**使用 `run_experiment` 脚本**，也就是屏幕上的这一节：

**Training a `CNN` on `EMNIST` with the Lightning `Trainer` and `run_experiment`**

左侧目录能看到 Lab 02b 的结构：

- What You Will Learn
- Setup
- **Why convolutions?**
  - Convolutions are the local, translation-equivariant linear transforms.
  - We apply two-dimensional convolutions to images.
  - Convolutional neural networks build up visual understanding layer by layer.
- **Applying convolutions to handwritten characters: CNNs on EMNIST**
  - The EMNIST Handwritten Character Dataset
  - Putting convolutions in a torch.nn.Module
  - Design considerations for CNNs
    - Shapes and padding
    - Parameters, computation, and bottlenecks
- **Training a CNN on EMNIST with the Lightning Trainer and run_experiment**
- **Creating lines of text from handwritten characters: EMNISTLines**
- **Applying CNNs to handwritten text: LineCNNSimple**
- **Exercises**
  - Research a pl.Trainer argument and try it out.

这一节开头的屏幕文字：

> We have a model and we have data, so we could just go ahead and start training in raw PyTorch, as we did in Lab 01.
>
> But as we saw in that lab, there are good reasons to use a framework to organize training and provide fixed interfaces and abstractions. So we're going to use PyTorch Lightning, which is covered in detail in Lab 02a.
>
> We provide a simple script that implements a command line interface to training with PyTorch Lightning using the models and datasets in this repository: `training/run_experiment.py`.

```python
[28] %run training/run_experiment.py --help
```

> The `pl.Trainer` arguments come first and there are a lot of them, so if we want to see what's configurable for our `Model` or our `LitModel`, we want the last few dozen lines of the help message:

```python
[29] !python training/run_experiment.py --help --model_class CNN --data_class EMNIST  | tail -n 25
```

> The `run_experiment.py` file is also importable as a module, so that you can inspect its contents and play with its component functions in a notebook.

```python
[30] import training.run_experiment

print(training.run_experiment.main.__doc__)
```

**`pl.Trainer` 的参数排在帮助信息前面，而且非常多。** 如果想看自己的 `Model` 或 `LitModel` 能配置什么，要看帮助信息的**最后几十行**，所以这里用 `tail -n 25`，并且先指定 **`--model_class CNN --data_class EMNIST`**。

讲者提醒：他**已经把 notebook 从上到下跑到了这一节**。**notebook 要从上到下运行，否则下面的单元跑不起来。**

---

## 6. 用 run_experiment 在 EMNIST 上训练 CNN

![启动训练前的单元：有 GPU 就用 GPU，模型 CNN，数据 EMNIST](slides/13_training_cell_before_run.webp)

**Let's run training!**

> Execute the cell below to launch a training job for a CNN on EMNIST with default arguments.
>
> This will take several minutes on commodity hardware, so feel free to keep reading while it runs.

屏幕上的训练单元：

```python
gpus = int(torch.cuda.is_available())  # use GPUs if they're available

%run training/run_experiment.py --model_class CNN --data_class EMNIST --gpus {gpus}
```

讲者说：这个单元会运行训练，**如果有 GPU 就使用 GPU**。他运行它，并带着看随后出现的输出。

单元下面、训练开始前就能读到 notebook 对输出的说明：

> The first thing you'll see are a few logger messages from Lightning, then some info about the hardware you have available and are using.
>
> Then you'll see a summary of your model, including module names, parameter counts, and information about model disk size.
>
> `torchmetrics` show up here as well, since they are also `nn.Module`s. See Lab 02a for details. We're tracking accuracy on training, validation, and test sets.
>
> You may also see a quick message in the terminal referencing a "validation sanity check".

也就是：先是 Lightning 的日志和硬件信息，然后是模型摘要（模块名、参数量、模型磁盘大小）。**`torchmetrics` 也会出现在摘要里，因为它们本身也是 `nn.Module`。** 这里跟踪的是**训练、验证和测试**上的准确率。还可能看到 **validation sanity check**：Lightning 会在第一个训练 epoch 之前，先拿几批验证数据过一遍模型，目的是避免训练跑到第一个 epoch 末尾才因为验证循环崩溃——那时有时已经训练了几个小时。若要关掉这项检查，用 **`--num_sanity_val_steps=0`**。

![训练输出：硬件信息与 CNN 模型摘要，进度 6%，140/2542](slides/14_hardware_and_model_summary.webp)

**约 04:31** 讲者按输出顺序讲解。

**第一步：PyTorch Lightning 关于可用硬件的信息，以及一些日志。** 屏幕上能读到：

```text
Trainer already configured with model summary callbacks: [<class 'pytorch_lightning.callbacks.model_summary.ModelSummary'>]. Skipping setting a default `ModelSummary` callb...
GPU available: True, used: True
TPU available: False, using: 0 TPU cores
IPU available: False, using: 0 IPUs
HPU available: False, using: 0 HPUs
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

- **GPU available: True, used: True**：这次确实在用 GPU。
- TPU、IPU、HPU 都是 **False**，使用数量都是 **0**。
- **LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]**

**第二步：模型摘要**，包括可训练参数数量和有哪些层。

```text
  | Name            | Type      | Params
---------------------------------------------
0 | model           | CNN       | 1.7 M
1 | model.conv1     | ConvBlock | 640
2 | model.conv2     | ConvBlock | 36.9 K
3 | model.dropout   | Dropout   | 0
4 | model.max_pool  | MaxPool2d | 0
5 | model.fc1       | Linear    | 1.6 M
6 | model.fc2       | Linear    | 10.7 K
7 | train_acc       | Accuracy  | 0
8 | val_acc         | Accuracy  | 0
9 | test_acc        | Accuracy  | 0
---------------------------------------------
1.7 M     Trainable params
0         Non-trainable params
1.7 M     Total params
6.616     Total estimated model params size (MB)
```

读这张表时注意：

- 整个 **CNN** 是 **1.7 M** 参数。
- 两个卷积块：**`model.conv1` / ConvBlock / 640**，**`model.conv2` / ConvBlock / 36.9 K**。
- **Dropout** 和 **MaxPool2d** 的参数是 **0**。
- 全连接层里 **`model.fc1` / Linear / 1.6 M** 占了绝大部分参数，**`model.fc2` / Linear / 10.7 K**。
- **`train_acc`、`val_acc`、`test_acc`** 都是 **Accuracy**，参数为 **0**。这就是 notebook 说的：torchmetrics 也会出现在摘要中。
- **1.7 M Trainable params**，**0 Non-trainable params**，**1.7 M Total params**。
- 估计模型参数大小 **6.616 MB**。

![epoch 进度条推进到 41%，1040/2542，箭头指向进度条](slides/15_epoch_progress_bar.webp)

**第三步：进度条。** 讲者说，这个进度条显示的是**一个训练 epoch 的进度**。随着 batch 往前走，进度条不断填满。他还说，**还有一些指标报告发生在他的头像后面**。

屏幕上能直接读到的进度包括：

| 画面时刻附近 | 进度 |
| --- | --- |
| 模型摘要刚出现、进度条刚开始 | **Epoch 0: 6%**，**140/2542** |
| 随后 | **12%**，**303/2542** |
| 随后 | **23%**，**580/2542** |
| 随后 | **31%**，**780/2542** |
| 箭头指向进度条时 | **Epoch 0: 41%**，**1040/2542** |
| 随后 | **53%**，**1340/2542** |
| 随后 | **61%**，**1560/2542** |
| 随后 | **71%**，**1800/2542** |
| 接近 epoch 末尾 | **79%**，**2020/2542** |
| 随后 | **90%**，**2280/2542** |

一个 epoch 一共 **2542** 个 batch。

![epoch 接近结束：Epoch 0 90%，下面出现 Validation Dataloader 0 47%](slides/16_validation_progress.webp)

**第四步：epoch 快结束时，验证开始。** 讲者说 “you can see the validation started there”。屏幕上训练条到了 **85%（2160/2542）**、**90%（2280/2542）** 一带时，下面出现：

```text
Validation Dataloader 0: 24%
Validation Dataloader 0: 47%
Validation Dataloader 0: 90%
```

![训练结束：Epoch 0 100%，测试指标 test/acc 与 test/loss，以及保存的 checkpoint 路径](slides/17_test_metrics_and_checkpoint.webp)

**第五步：验证结束后，在测试集上跑模型。** 讲者说，会得到训练、验证和测试上的性能指标，并且能看到模型被存成了 **checkpoint**。

epoch 结束时进度条变成绿色：

```text
Epoch 0: 100%    2542/2542 [00:35<00:00, 71.56it/s, loss=0.609, v_num=...
LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
Testing Dataloader 0: 100%
Best model saved at: /content/fsdl-text-recognizer-2022-labs/lab02/training/logs/lightning_logs/version_3/epoch=0000-validation.loss=0.573
```

进度条右侧的后缀里，能读到 **`loss=0.609`**、**`v_num=3`**，以及 **`validation/los`** 的开头。再往右被讲者头像挡住，和讲者说的“指标在我头后面”一致；头像右侧还能看到进度条后缀的结尾 **`]`**。能读到的训练 loss 是 **0.609**，吞吐是 **71.56 it/s**，这一 epoch 用时显示为 **00:35**。

测试结果表：

```text
       Test metric             Dataloader 0
─────────────────────────────────────────────
        test/acc            0.7850633263587952
       test/loss            0.5766865015029907
```

- **test/acc = 0.7850633263587952**，大约 **78.5%**。
- **test/loss = 0.5766865015029907**。

checkpoint 落在 **`version_3`**，文件名里的验证损失是 **`validation.loss=0.573`**，epoch 是 **`0000`**。路径前缀是 Colab 上的 **`/content/fsdl-text-recognizer-2022-labs/lab02/...`**。

notebook 对这一段的说明是：第一个也是唯一一个 epoch 结束时，模型在验证集上运行，聚合的 loss 和 accuracy 会报告到控制台；训练结束时调用 **`Trainer.test`** 检查测试集；**通常测试准确率大约在 75–80%**。这次屏幕上的 **0.785** 落在这个区间里。

---

## 7. 从 checkpoint 重载模型，并交互式看预测

![查找最新 checkpoint：输出 training/logs/lightning_logs/version_3/epoch=0000-validation.loss=0.573.ckpt](slides/18_find_latest_checkpoint.webp)

**约 05:12**，描述章节是 **Loading checkpoints and interacting with models**。讲者说：下面这一组单元会带着你**从 checkpoint 重新加载模型**，然后在 notebook 里运行它们、摆弄它们。

屏幕上先说明 checkpoint 的用途：

> These checkpoints contain the model weights. We can use them to los the model in the notebook and play around with it.

句子里印的是 **“los the model”**，按屏幕原样。意思是用 checkpoint 里的权重，在 notebook 里把模型加载回来并试用。

查找最新 checkpoint 的单元：

```bash
# we use a sequence of bash commands to get the latest checkpoint's filename
#  by hand, you can just copy and paste it

list_all_log_files = "find training/logs/lightning_logs"  # find avoids issues with \\n in filenames
filter_to_ckpts = "grep \\.ckpt$"  # regex match on end of line
sort_version_descending = "sort -Vr"  # uses "version" sorting (-V) and reverses (-r)
take_first = "head -n 1"  # the first n elements, n=1

latest_ckpt, = ! {list_all_log_files} | {filter_to_ckpts} | {sort_version_descending} | {take_first}
latest_ckpt
```

输出：

```text
'training/logs/lightning_logs/version_3/epoch=0000-validation.loss=0.573.ckpt'
```

这串命令的分工：

- **`find training/logs/lightning_logs`**：找出日志文件。注释说用 find 是为了避免文件名里的换行带来的问题。
- **`grep \\.ckpt$`**：只保留以 `.ckpt` 结尾的文件。
- **`sort -Vr`**：按 version 排序并反转，让较新的 version 排在前面。
- **`head -n 1`**：取第一条，也就是最新的 checkpoint。
- 手动操作时，直接复制粘贴文件名也可以。

重建模型之前，notebook 提醒要注意 `run_experiment` 的实现细节：

> To rebuild the model, we need to consider some implementation details of the `run_experiment` script.
>
> We use the parsed command line arguments, the `args`, to build the data and model, then use all three to build the `LightningModule`.
>
> Any `LightningModule` can be reinstantiated from a checkpoint using the `load_from_checkpoint` method, but we'll need to recreate and pass the `args` in order to reload the model. (We'll see how this can be automated later).

**任何 `LightningModule` 都可以用 `load_from_checkpoint` 从 checkpoint 重建**，但这里还要**重新创建并传入 `args`**，因为脚本是用解析后的命令行参数来构建数据和模型，再用这三者构建 `LightningModule` 的。

```python
import training.util
from argparse import Namespace

# if you change around model/data args in the command above, add them here
#  tip: define the arguments as variables, like we've done for gpus
#       and then add those variables to this dict so you don't need to
#       remember to update/copy+paste

args = Namespace(**{
    "model_class": "CNN",
    "data_class": "EMNIST"})

_, cnn = training.util.setup_data_and_model_from_args(args)

reloaded_model = text_recognizer.lit_models.BaseLitModel.load_from_checkpoint(
   latest_ckpt, args=args, model=cnn)
```

如果训练命令里改过 model/data 参数，这里也要改。建议像 `gpus` 那样把参数定义成变量，再放进这个字典，就不用记得手动同步或复制粘贴。

![重载后的预测：打印 output: N，并显示对应手写字符图像](slides/19_reload_and_predict_N.webp)

模型重载之后，就可以在样本上跑，看它表现如何：

> With the model reloads, we can run it on some sample data and see how it's doing:

```python
idx = random.randint(0, len(xs) - 1)
outs = reloaded_model(xs[idx:idx+1])

print("output:", emnist.mapping[torch.argmax(outs)])
wandb.Image(xs[idx]).image
```

屏幕上这次运行打印：

```text
output: N
```

下面显示一张黑底白字的手写字符图。

notebook 接着写道：

> I generally see subjectively good performance -- without seeing the labels, I tend to agree with the model's output more often than the accuracy would suggest, since some classes, like c and C or o, O, and 0, are essentially indistinguishable.

主观上看效果往往不错：不看标签时，同意模型输出的次数，往往比准确率数字让人以为的更多。原因是有些类别几乎无法区分，例如 **c 和 C**，或者 **o、O 和 0**。

讲者强调交互的重要性：

- **他认为始终和自己的模型、自己的数据交互，对于更好地理解问题非常重要。**
- 很容易只盯着**指标和图表**，看着数字下降或上升，**失去和真正要解决的问题之间的联系**。
- 这样做的结果，往往是一个**纸面上看起来很好、但作为机器学习产品的组件却彻底失败**的模型。
- 他喜欢**尽快**把模型放回一个**可以交互的环境**里去玩。这个单元做的就是这件事：**把不同的输入送进模型**。

然后他讲到这个数据集里的歧义：

- 这样做很快会发现，数据集里有一些**困难的、有歧义的输入**。
- 模型说某一个输入**大概是数字 0**，这是一个不错的猜测，但它**也可能是大写 O 或小写 o**，甚至可能是**有点倾斜的 d**。
- 数据集里有一些困难样本，有些类别**彼此非常容易混淆**。
- 这意味着，**在单个字符的层面上做字符识别，大概是个坏主意**。因为通常会用**上下文**来区分：这到底是 **0**，还是大写或小写的 **o**，取决于它周围是什么字母。
- 但这个模型**一次只看一个字符**，所以没法真正区分这些情况。
- **这是看数据才能发现的事情，指标里不一定看得到。**

屏幕上这次交互单元打印的是 **`output: N`**，并没有在画面上换成一个被判成 0 的样本。讲者说的“这个输入大概是数字 0”，是在讲交互时会遇到的歧义例子。

预测单元下方，画面底部露出了下一段 notebook 文字，讲者没有往下滚去运行它：

> We can continue a promising training run from the checkpoint. Run the cell below to train the model just trained above for another epoch. Note that the training loss starts out close to where it ended in the previous run.
>
> Paired with cloud storage of checkpoints, this makes it possible to use a cheaper type of cloud instance that can be pre-empted by someone willing to pay more, which terminates your job. It's also helpful when using Google Colab for more serious projects -- your training runs are no longer bound by the maximum uptime of a Colab notebook.

意思是：可以从 checkpoint **继续一次有希望的训练**，再训练一个 epoch；新一轮的训练 loss 会从上一轮结束时附近开始。配合把 checkpoint 存到云端，就可以使用**更便宜、但可能被出价更高的人抢占**的云实例。在 Google Colab 上做更正式的项目时也有用：训练不再受 Colab notebook **最长运行时间**限制。对应命令在这段文字下面，画面没有展示出来。

---

## 8. 合成文本行：EMNISTLines

![Creating lines of text from handwritten characters: EMNISTLines](slides/20_synthetic_emnist_lines_intro.webp)

**约 06:43**，描述章节是 **Training a CNN on synthetic data**。讲者说，这个 lab 最后要做的，是尝试解决**单字符歧义**这个问题。

- 最终我们并不关心识别单个字符。
- 我们关心的是处理**人们提交给我们的文本**。
- 没有人会坐在那里，**一次只提交一个字符**给模型。

屏幕上的 notebook 文字把动机写得更完整：

> We've got a training pipeline for our model and our data, and we can use that to make the loss go down and get better at the task. But the problem we're solving not obviously useful: the model is just learning how to handle centered, high-contrast, isolated characters.
>
> To make this work in a text recognition application, we would need a component to first pull out characters like that from images. That task is probably harder than the one we're currently learning. Plus, splitting into two separate components is against the ethos of deep learning, which operates "end-to-end".
>
> Let's kick the realism up one notch by building lines of text out of our characters: synthesizing data for our model.
>
> Synthetic data is generally useful for augmenting limited real data. By construction we know the labels, since we created the data. Often, we can track covariates, like lighting features or subclass membership, that aren't always available in our labels.
>
> To build fake handwriting, we'll combine two things: real handwritten letters and real text.
>
> We generate our fake text by drawing from the Brown corpus provided by the nltk library.
>
> First, we download that corpus.

要点：

- 训练流水线已经能让 loss 下降，但当前问题**并不显然有用**：模型只是在学习处理**居中、高对比度、孤立的字符**。
- 若要做成文本识别应用，还得先有一个组件从图像里把这样的字符切出来。**那个任务可能比现在学的更难。** 而且拆成两个组件违背深度学习 **end-to-end** 的思路。
- 所以把真实程度提高一档：用已有字符**拼出文本行**，也就是为模型**合成数据**。
- **合成数据通常用来扩充有限的真实数据。** 因为数据是自己造的，**标签天然已知**。还常常能追踪一些标签里不一定有的协变量，例如光照特征或子类归属。
- 假手写由两样东西组成：**真实的手写字母**和**真实的文本**。
- 假文本从 **Brown corpus** 抽取，语料由 **nltk**（natural language toolkit）提供。

讲者说：下一步想做的是处理**手写文本行**，但现有数据集只有单个字符。你可能会以为必须回去收集新数据才能继续。但**避免昂贵而复杂的数据收集过程**的一个最重要技巧，是**用数据合成来启动（bootstrap）已有数据**：先训练一个能拿出去用的基础模型，再开始收集真正想用来训练的数据。

他们用一个句子数据集 **Brown corpus**，再加上这些手写字符和数字，构造一种**假的手写文本行**数据集。

代码：

```python
[36] from text_recognizer.data.sentence_generator import SentenceGenerator

sentence_generator = SentenceGenerator()

SentenceGenerator.__doc__
```

> We can generate short snippets of text from the corpus with the `SentenceGenerator`:

```python
[37] print(*[sentence_generator.generate(max_length=16) for _ in range(4)], sep="\\n")
```

> We use another `DataModule` to pick out the needed handwritten characters from `EMNIST` and glue them together into images containing the generated text.

```python
emnist_lines = text_recognizer.data.EMNISTLines()  # configure
emnist_lines.__doc__
```

> This can take several minutes when first run, but afterwards data is persisted to disk.

```python
emnist_lines.prepare_data()  # download, save to disk
emnist_lines.setup()  # create torch.utils.data.Datasets, do train/val split
emnist_lines
```

> Again, we're using the `LightningDataModule` interface to organize our data prep, so we can now fetch a batch and take a look at some data.

```python
line_xs, line_ys = next(iter(emnist_lines.val_dataloader()))
line_xs.shape, line_ys.shape
```

第一次运行可能要几分钟，之后数据会持久化到磁盘。数据准备仍然走 **LightningDataModule** 接口，所以可以取一个 batch 来看。

![合成行样例：标签 n-o-t- -u-s- -t-h-a-t- -k-i-l-l-e-d- 后接填充 <P>，图像为 not US that killed](slides/21_synthetic_line_not_us.webp)

展示一行合成数据的单元：

```python
def read_line_labels(labels):
    return [emnist_lines.mapping[label] for label in labels]

idx = random.randint(0, len(line_xs) - 1)

print("-".join(read_line_labels(line_ys[idx])))
wandb.Image(line_xs[idx]).image
```

讲者说：我们只是把那些**单个手写字符图像并排放在一起**，组成这一行文本。

第一次显示的标签是：

```text
n-o-t- -u-s- -t-h-a-t- -k-i-l-l-e-d-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>
```

图像内容是 **not US that killed**。字符之间用 `-` 连接；空格在标签里显示为空；行尾不够长的位置用填充符 **`<P>`** 补齐。

![合成行样例：标签 c-o-u-r-s-e-s 后接大量 <P>，图像为 courses](slides/22_synthetic_line_courses.webp)

讲者重新运行这个随机抽样单元，又看到几条合成行。其中一条标签是：

```text
c-o-u-r-s-e-s-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>
```

图像内容是 **courses**。这一行比上一行短，所以后面的 **`<P>`** 更多。

![合成行样例：feet He hovered over her，标签末尾带 <P>](slides/23_synthetic_line_feet_hovered.webp)

再一条标签是：

```text
f-e-e-t- -H-e- -h-o-v-e-r-e-d- -o-v-e-r- -h-e-r-<P>-<P>-<P>-<P>-<P>-<P>-<P>-<P>
```

图像内容是 **feet He hovered over her**。

讲者对合成数据的评价：

- 这种合成行数据**并不完美**。
- 再看几条之后：它们**并不完全像现实世界里会遇到的文本**。
- **笔迹风格不一致**，看起来有点像把文字剪下来贴在一起的**勒索信（ransom note）**。
- **但这是一个开始。**

notebook 对这个比喻的补充是：结果看起来有点像勒索信，即使只看单行也还远不真实——**字母不会重叠**；如果同一个字符在片段里出现多次，**会重复使用完全相同的那张手写字母图**。但它是一个起点。

讲者最后说明这种合成数据为什么仍然有用：

- 它非常适合**代码开发**和**产生想法**：至少先有一些更接近真实数据的东西。
- 它会带出**真正拿到真实数据时也会遇到的问题**。
- 可以用它尝试更复杂的**建模方法**和**数据处理方法**。
- 也可以把它和**真实数据一起放进训练**，提升模型表现，把模型推过线，从而能够把它发布出去。

视频在合成行样例这一页结束。目录里后面的 **Applying CNNs to handwritten text: LineCNNSimple** 和练习 **Research a pl.Trainer argument and try it out** 没有在本视频里展开。

---

## 9. 工程经验

1. **训练循环是共享样板，而且边角很多。** 自己写的循环在固定数据集和简单模型上够用，但一加上 GPU、验证/测试、保存与恢复、多机多卡，就很难复用。这类重复且容易出错的流程，优先交给 **PyTorch Lightning** 这类训练框架。

2. **把框架拆成四个职责来记。** **LightningModule** 把 `torch.nn.Module` 接到训练行为上；**LightningDataModule** 组织 Dataset 和 DataLoader；**Trainer** 负责训练、验证和测试循环；**Callback** 用来开关可选功能，例如 checkpoint，而不改训练代码。

3. **实验代码库要能从命令行驱动，也要能在 notebook 里导入。** FSDL 把 LightningModule 放进 `text_recognizer/lit_models`，把训练入口放进 `training/run_experiment.py`。脚本既能 `%run`，也能 `import` 后查看文档和内部组件。

4. **`--help` 要带着模型和数据参数一起看。** 可用参数取决于 **`--model_class`** 和 **`--data_class`**。Trainer 参数排在帮助信息前面且很多，看模型或 LitModel 的配置时看帮助的末尾，例如 `--model_class CNN --data_class EMNIST` 再 `tail`。

5. **notebook 必须从上到下运行。** 后面的训练、重载和可视化依赖前面已经准备好的数据、变量和模块。

6. **先看训练输出的结构，再看最终数字。** 这次输出依次是硬件信息、模型摘要、epoch 进度、验证进度、测试表和 checkpoint 路径。摘要里还能看到 **fc1 占 1.6 M**，而两个卷积块分别只有 **640** 和 **36.9 K**，参数主要堆在全连接层。

7. **checkpoint 是训练产物，不只是备份。** 文件名里带有 **`epoch=0000-validation.loss=0.573`**，可以直接看出这是按验证损失保存的最佳模型。重载时要同时恢复 **`args`**（这里是 `model_class=CNN`、`data_class=EMNIST`）和模型结构，再调用 **`BaseLitModel.load_from_checkpoint`**。

8. **指标不能代替看数据和看预测。** 只盯着 loss 和 accuracy，容易得到纸面好看、产品里失败的模型。把 checkpoint 加载回 notebook，随机抽输入看预测，才能发现 **0 / O / o / 倾斜的 d** 这类单字符歧义。这类问题要靠上下文解决，单字符分类器一次只看一个字符，指标不一定会把它暴露出来。

9. **任务定义要贴近真实使用。** 用户不会一次提交一个居中的孤立字符。若先做字符切分再识别，切分本身可能更难，也违背 end-to-end。更合理的下一步是直接处理文本行。

10. **没有目标数据时，先用合成数据启动。** 用 **Brown corpus** 的真实句子加上 **EMNIST** 的真实手写字符，就能拼出文本行。它看起来像笔迹不一致的勒索信，字母不重叠，重复字符会复用同一张图，但足以支持代码开发、发现问题、尝试更复杂的模型和数据处理，并且可以和真实数据混合训练。

11. **合成数据的标签是构造出来的，所以是已知的。** 还可以顺便记录真实标签里不一定有的协变量。它适合扩充有限的真实数据，而不是假装它已经等于真实分布。

---

## 10. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或说明 |
| --- | --- | --- |
| 片长 | **516.3** 秒，约 **8:36** | — |
| 实验序号 | 口播 “the second lab of fsdl2022” | 播放列表中的第 4 集；Lab 02 本身是第二个实验 |
| 仓库 | **full-stack-deep-learning/fsdl-text-recognizer-2022-labs** | — |
| Star / fork | **Star 41**，**9 forks**，**3 watching** | — |
| 语言占比 | **Jupyter Notebook 77.6%** | **Makefile 0.3%** |
| notebook | **lab02a_lightning.ipynb**、**lab02b_cnn.ipynb**，目录里还有 **lab01_pytorch.ipynb** | — |
| 伪代码损失 | 屏幕印 **`some_loss_function(inputs, outputs)`** | 常见写法是 `targets`；以屏幕为准 |
| lit_models 列表 | **[80]**：`base.py`、`__init__.py`、`__pycache__` | — |
| training 列表 | **[81]**：`__init__.py`、`__pycache__`、`run_experiment.py`、`util.py` | — |
| 示例命令 | **`--max_epochs=3 --gpus='0,' --num_workers=20 --model_class=MLP --data_class=MNIST`** | — |
| 训练命令 | **`--model_class CNN --data_class EMNIST --gpus {gpus}`**，训练单元 | — |
| GPU | **GPU available: True, used: True** | 口播：有 GPU 就使用 GPU |
| 其他加速器 | **TPU / IPU / HPU available: False**，使用数都是 **0** | — |
| 设备 | **LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]** | — |
| CNN 参数 | 整体 **1.7 M**；**conv1 640**；**conv2 36.9 K**；**dropout 0**；**max_pool 0**；**fc1 1.6 M**；**fc2 10.7 K** | — |
| 参数合计 | **1.7 M** trainable，**0** non-trainable，**1.7 M** total，**6.616 MB** | — |
| epoch 长度 | 分母 **2542** | — |
| epoch 结束 | **2542/2542**，**[00:35<00:00, 71.56it/s, loss=0.609, v_num=...]** | 右侧被讲者头像挡住；能读到的 loss 是 **0.609** |
| 测试准确率 | **test/acc 0.7850633263587952** | notebook 文字说通常约 **75–80%** |
| 测试损失 | **test/loss 0.5766865015029907** | — |
| checkpoint | **version_3/epoch=0000-validation.loss=0.573**；notebook 中的相对路径带 **`.ckpt`** | — |
| 交互输出 | 屏幕打印 **`output: N`** | 口播举例的是模型把某个输入判为数字 **0**，并可能与 **O / o / 倾斜的 d** 混淆；画面没有切到那个 0 的样本 |
| 句子长度 | `generate(max_length=16)`，生成 **4** 条 | 该单元的文本输出没有出现在画面上 |
| 合成行 1 | **n-o-t- -u-s- -t-h-a-t- -k-i-l-l-e-d-**，图像 **not US that killed** | — |
| 合成行 2 | **c-o-u-r-s-e-s**，图像 **courses** | — |
| 合成行 3 | **f-e-e-t- -H-e- -h-o-v-e-r-e-d- -o-v-e-r- -h-e-r-**，图像 **feet He hovered over her** | — |
| 填充符 | 行尾标签为 **`<P>`** | — |
| 专名 | **PyTorch Lightning**、**EMNIST**、**EMNISTLines**、**Brown corpus**、**nltk**、**LineCNNSimple** | 自动字幕有 “pi torch”“collab” 等听写；正文按屏幕写作 PyTorch、Colab |

---

## 11. 本集关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=6fSd8RdtDBs |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| Lab 02a Colab | https://fsdl.me/lab02a-colab |
| Lab 02b Colab | https://fsdl.me/lab02b-colab |
| 实验代码仓库 | https://fsdl.me/2022-repo-labs |
| 本地安装 | http://fsdl.me/2022-local-setup |

---

## 12. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:42 | 开场；GitHub 仓库；`lab02/notebooks` 中的两个 notebook；README 的 Colab 徽章 |
| 00:42–01:55 | Lab 02a **Why Lightning?**；Lab 1 手写训练循环；共享样板与 sharp edges |
| 01:55–02:28 | 四个部件：LightningModule、LightningDataModule、Trainer、Callbacks |
| 02:28–03:55 | FSDL 代码库：`lit_models`、`training/run_experiment.py`、文档字符串与命令行 Trainer |
| 03:55–04:21 | 切到 Lab 02b；卷积与 CNN 设计留给 notebook；聚焦 `run_experiment` |
| 04:21–05:12 | 训练 CNN on EMNIST：硬件、模型摘要、epoch 进度、验证、测试指标、checkpoint |
| 05:12–06:43 | 查找并重载 checkpoint；交互预测；单字符歧义；指标看不到的数据问题 |
| 06:43–08:36 | 合成文本行 EMNISTLines；Brown corpus + EMNIST 字符；三条样例；合成数据的用途 |
