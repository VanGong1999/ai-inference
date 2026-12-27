# FSDL 2022 第 2 讲｜Development Infrastructure & Tooling 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Sergey Karayev** 这一讲的全部内容：机器学习开发的**软件工程基础**（语言、编辑器、lint 与类型检查、Notebook、Streamlit、环境管理）、**深度学习框架与模型库**、**分布式训练**（数据并行、ZeRO 分片、流水线并行、张量并行）、**GPU 与算力成本**、**计算资源管理**，以及**实验管理与超参数搜索**。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、代码、演示页面和图表截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 02: Development Infrastructure & Tooling (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=BPYOsDCZbno |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（从上往下**第 6** 集） |
| 时长 | **51:52**（3111 秒） |
| 主讲 | **Sergey Karayev**（开场介绍自己，并提到助手 Mishka） |
| 频道 / 上传 | **The Full Stack**；YouTube 上传日期 **2022-08-16**；标题页标注 **AUGUST 15, 2022** |
| 源视频分辨率 | **1670×1080**（30 fps）；笔记截图把**完整画面**居中放到 **1920×1080** 画布上，左右各留约 125 像素黑边，**不裁切** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-2-development-infrastructure-and-tooling/ |
| 官方课件 | https://fsdl.me/2022-lecture-02-slides |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Development Infrastructure & Tooling |
| 01:39 | Software Engineering |
| 09:02 | Deep Learning Frameworks |
| 14:47 | Meta-frameworks and model zoos |
| 16:52 | Distributed Training |
| 28:32 | GPUs |
| 39:09 | Compute Resource Management |
| 46:35 | Experiment Management |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、代码和图表以**屏幕为准**；口播与屏幕不一致的地方见文末「数字核对与口播勘误」。本讲是 Sergey 一人讲授，没有单独的观众问答环节。

**画面说明**：源画面为 1670×1080。截图保留完整帧，居中放入 1920×1080，左右黑边对称。讲者圆形摄像头位于左下角，一并保留；个别幻灯片左下角的文字会被摄像头挡住，正文按屏幕上的文字和课件记录，并在勘误中说明。

---

## 目录

1. [开场：机器学习开发的梦想与现实](#1-开场机器学习开发的梦想与现实)
2. [基础设施全景：本讲只讲开发](#2-基础设施全景本讲只讲开发)
3. [编程语言与编辑器](#3-编程语言与编辑器)
4. [Linter 与类型提示](#4-linter-与类型提示)
5. [Jupyter Notebook：优点、问题与 nbdev](#5-jupyter-notebook优点问题与-nbdev)
6. [FSDL 推荐：VS Code 里的 Notebook、模块化与调试（演示）](#6-fsdl-推荐vs-code-里的-notebook模块化与调试演示)
7. [Streamlit：可分享的交互小应用](#7-streamlit可分享的交互小应用)
8. [Python 环境管理：conda + pip-tools + Makefile](#8-python-环境管理conda--pip-tools--makefile)
9. [Labs 1–3 与软件工程小结](#9-labs-13-与软件工程小结)
10. [为什么需要深度学习框架](#10-为什么需要深度学习框架)
11. [选哪个框架：PyTorch 的统治地位](#11-选哪个框架pytorch-的统治地位)
12. [PyTorch 与 PyTorch Lightning](#12-pytorch-与-pytorch-lightning)
13. [fastai、TensorFlow 与 JAX](#13-fastaitensorflow-与-jax)
14. [元框架与模型库：PyTorch Hub、ONNX、Hugging Face、TIMM](#14-元框架与模型库pytorch-hubonnxhugging-facetimm)
15. [分布式训练的场景与平凡并行](#15-分布式训练的场景与平凡并行)
16. [数据并行：原理、互连与加速比](#16-数据并行原理互连与加速比)
17. [数据并行的实现：DDP、Horovod 与 Lightning](#17-数据并行的实现ddphorovod-与-lightning)
18. [模型放不下一张卡：分片数据并行与 ZeRO](#18-模型放不下一张卡分片数据并行与-zero)
19. [ZeRO-3 的实现与 ZeRO-Offload](#19-zero-3-的实现与-zero-offload)
20. [流水线模型并行与张量并行](#20-流水线模型并行与张量并行)
21. [BLOOM 的 3D 并行与分布式训练小结](#21-bloom-的-3d-并行与分布式训练小结)
22. [其他加速手段：DeepSpeed 技巧、MosaicML Composer、Explorer、FFCV](#22-其他加速手段deepspeed-技巧mosaicml-composerexplorerffcv)
23. [为什么算力重要，以及 GPU 基础](#23-为什么算力重要以及-gpu-基础)
24. [GPU 对比表与基准测试](#24-gpu-对比表与基准测试)
25. [云厂商与 TPU](#25-云厂商与-tpu)
26. [云 GPU 价格对比工具（演示）](#26-云-gpu-价格对比工具演示)
27. [每小时贵 ≠ 每次实验贵](#27-每小时贵--每次实验贵)
28. [自建与预装机器，以及算力建议](#28-自建与预装机器以及算力建议)
29. [计算资源管理：手动、Slurm、Docker、Kubernetes](#29-计算资源管理手动slurmdockerkubernetes)
30. [面向 ML 的托管方案：SageMaker、Anyscale、Grid.ai、Determined](#30-面向-ml-的托管方案sagemakeranyscalegridaidetermined)
31. [实验管理：TensorBoard、MLflow、Weights & Biases](#31-实验管理tensorboardmlflowweights--biases)
32. [超参数优化与 W&B Sweeps](#32-超参数优化与-wb-sweeps)
33. [一体化方案与本讲收尾](#33-一体化方案与本讲收尾)
34. [工程经验](#34-工程经验)
35. [数字核对与口播勘误](#35-数字核对与口播勘误)
36. [本讲关键链接速查](#36-本讲关键链接速查)
37. [附录：本讲时间线](#37-附录本讲时间线)

---

## 1. 开场：机器学习开发的梦想与现实

![标题页：Development Infrastructure & Tooling，Sergey Karayev，AUGUST 15, 2022](slides/01_title.webp)

标题页写着 **FSDL 2022**、**Development Infrastructure & Tooling**、**Sergey Karayev**、**AUGUST 15, 2022**。Sergey 欢迎大家来到 Full Stack Deep Learning 2022 的第二周，介绍今天的主题是开发基础设施与工具，并说助手 Mishka 就在旁边。

![梦想与现实：提供项目说明和样本数据，得到持续改进并规模化部署的系统；现实要先处理数据](slides/02_dream_vs_reality.webp)

**机器学习开发的梦想**是：你提供一份项目说明（project spec）和一些样本数据，比如“要识别鸟，这些是鸟的样子，这是我想看到的结果”，然后就得到一个**持续改进、并且已经规模化部署**的预测系统。屏幕左侧 **Dream** 只有一条向下的箭头：

- **Provide project spec and some sample data**
- ↓
- **Get a continually improving prediction system, deployed at scale**（左下角被摄像头挡住一部分）

**现实**则复杂得多。右侧 **Reality** 先列出两步：

- **Aggregate, process, clean, label, and version data**：不只是给一些样本数据，而是要**找到数据、汇总、处理、清洗、标注，并做版本管理**。
- **Find model arch and weights / Write and debug model code**：找到模型架构，可能还要找预训练权重，然后看模型代码、修改、调试。

![现实流程：数据（红）→ 开发（黄，带回环）→ 部署与监控（绿，回到数据）](slides/03_reality_flow.webp)

完整的现实流程有五个框，并带有回环：

| 颜色 | 步骤 | 含义 |
| --- | --- | --- |
| 红 | **Aggregate, process, clean, label, and version data** | 数据 |
| 黄 | **Find model arch and weights / Write and debug model code** | 开发 |
| 黄 | **Run and review training experiments** | 运行并检查训练实验；结果会反馈回去，可能换新架构、继续调试代码（右侧有回到上一框的箭头） |
| 绿 | **Deploy model** | 部署模型 |
| 绿 | **Monitor predictions and close data flywheel loop** | 监控预测，并**闭合数据飞轮**：用户不断产生新数据，你再把它加进数据集（右侧有回到最上面数据框的箭头） |

Sergey 总结：这个现实大致有三部分，课程把它们分成**数据（红色）**、**开发（黄色）**和**部署（绿色）**。

## 2. 基础设施全景：本讲只讲开发

![基础设施全景：Data / Development / Deployment 三列上的大量工具 logo](slides/04_landscape_overview.webp)

基础设施的工具版图非常大，课程用**三讲**来覆盖。这一页把各种工具按三列摆出来，顶部还有 **“All-in-one”** 一类横跨多列的平台（SageMaker、Azure、Paperspace gradient、Domino 等）：

- **Data**：Processing、Labeling、Data Lake / Warehouse 等。
- **Development**：Distributed Training、Frameworks & Distributed Training、Resource Management、Experiment and Model Management、Software Engineering。
- **Deployment**：Edge、Monitoring、Serving、CI / Testing 等。

![高亮 Development 列：今天聚焦中间的开发部分](slides/05_landscape_development.webp)

今天集中讲**中间的开发部分**，这大概也是大家在以前的课程里最熟悉的部分：大部分时间都花在模型开发上。不过 Sergey 想**再往前一点**，先讲软件工程。

## 3. 编程语言与编辑器

![Programming Language：Python；竞争者 Julia (Jupyter)、C/C++](slides/06_programming_language.webp)

- **Python, because of the libraries**：机器学习用 Python，原因是围绕它开发出来的各种库，它是**科学计算和数据计算的赢家**。
- **Contenders**：**Julia (Jupyter)**、**C/C++**。口播补充：**Jupyter 这个名字里的 “Ju” 就来自 Julia**。

![Editors：Vim、Emacs、Jupyter、VS Code、PyCharm](slides/07_editors.webp)

要写 Python 代码，需要一个编辑器。可以老派地用 **Vim** 或 **Emacs**；很多人直接在 **Jupyter Notebook** 或 **JupyterLab** 里写，后者也提供代码编辑窗口；**VS Code** 是非常流行的文本编辑器；专门面向 Python 的 **PyCharm** 也很好。

![VS Code：Built-in git staging and diffing](slides/08_vscode.webp)

**FSDL 推荐 VS Code**，它有很多好用的功能。屏幕上的手写标注 **“Built-in git staging and diffing”** 指向左侧源代码管理面板。口播列出的优点：

- 除了编辑功能，**内置 git 版本控制**：可以看到提交，也可以**逐行暂存（stage line by line）**。
- 写代码时可以**查看文档**。
- 可以**远程打开项目**：屏幕上这个窗口其实是通过 SSH 连到一台远程机器上的。
- 写代码的同时可以做 **lint**（字幕里的 “lend code” 是 lint 的听写误差）。

## 4. Linter 与类型提示

![Linters and Type Hints：代码风格、静态分析、静态类型检查；Problems 面板三条报错](slides/09_linters_type_hints.webp)

左侧三条要点：

- **Whatever code style rules can be codified, should be**：**凡是能写成规则的代码风格，都应该写成规则**，比如缩进用几个空格。决定好之后就固化下来，不用每次自己想、手动调整，让工具替你做。
- **Static analysis can catch some bugs**：让一个工具一直检查你的代码，做一点静态分析。例如**连续两个逗号**会导致文件无法运行，或者你用了一个**从未定义的变量**。
- **Static type checking both documents code and catches bugs**：Python 现在有**类型提示**，可以声明某个变量应该是整数；如果把它传给一个期望浮点数的函数，静态类型检查器会在运行之前发现并告诉你。

右侧上方是编辑器里的代码，悬停提示框显示 **“Base class, to be subclassed by predictors for specific type of data.”** 以及 **“Train model.”**。可见的代码片段（第 87–99 行附近，代码被故意改坏）：

~~~python
    train_model(
        model,
        dataset,
        epochs=experiment_config['train_args']['epochs'],
    batch_s
    gpu_inc train_model(model: Model, dataset: Dataset, epochs:
                        int, batch_size: int, gpu_ind: Optional[int]=None,
    use_war             use_wandb: bool=False) -> Model
)
score = mo
verbose=Tru
print(f"Ter
train_model(
~~~

下方 **PROBLEMS** 面板标题为 **run_experiment.py training 3**，列出三条问题：

| 问题 | 来源 |
| --- | --- |
| missing whitespace after ',' | pycodestyle(E231) [89, 16] |
| invalid syntax (<unknown>, line 89) | pylint(syntax-error) [89, 18] |
| invalid syntax | mypy(error) [89, 19] |

Sergey 说这些都会在实验课里配置好，到时候能看到效果，这是实验课里很好的一部分。

## 5. Jupyter Notebook：优点、问题与 nbdev

![Jupyter Notebooks：数据科学的基础，适合项目的 first draft](slides/10_jupyter.webp)

很多人在 Jupyter Notebook 里开发。Notebook **已经成为数据科学的基础**，而且理由充分：它很适合作为**项目的第一稿（first draft）**。打开 notebook 就可以开始写代码，开始之前几乎不用考虑什么，而且能马上看到输出，这种**快速反馈循环**非常好。右侧截图是 Vega 的示例 notebook **“Faceted Scatter Plot with Linked Brushing”**。口播提到 **Jeremy Howard** 是很好的实践者，看 fast.ai 课程视频就能看到他把 notebook 用到极致。

![Problems with notebooks：编辑器原始、乱序执行、难以版本管理；5 reasons why jupyter notebooks suck](slides/11_notebook_problems.webp)

但 notebook 也有问题：

- **Notebook editor is primitive**：编辑器相当原始，**没有重构支持**，**不能方便地查看文档**，也**没有 Copilot**（Sergey 说他已经习惯了在 VS Code 里用 Copilot）。
- **Out-of-order execution artifacts**：**乱序执行的副作用**。如果按不同顺序运行单元格，结果可能和从上到下依次运行不一样。
- **Hard to version**：**难以做版本管理**。要么去掉每个单元格的输出，但这样就失去一部分好处，因为有时你想保存 notebook 里产生的结果；要么文件很大而且一直在变。
- 口播还补充：**难以测试**，因为它不太适合单元测试框架和人们积累下来的最佳实践。

右侧是一篇文章截图，标题 **“5 reasons why jupyter notebooks suck”**，作者 Alexander Mueller，日期 **Mar 24, 2018**，配图说明 “How it feels like managing jupyter notebooks (Complexity © https://www.flickr.com/photos/bitterjug/7676055210)”。底部链接：https://towardsdatascience.com/5-reasons-why-jupyter-notebooks-suck-4dc201e27086

![Counterpoint: nbdev：一个 notebook 同时产出 GitHub、quarto 文档、conda 包和 pip 包](slides/12_nbdev.webp)

对上面所有问题的反方观点是：这些其实都可以修好，**Jeremy Howard 正在用 nbdev 做这件事**。nbdev 让你可以**在 notebook 里同时写文档、代码和代码的测试**。图中央是一个 deck of cards 的 notebook，箭头分别指向 GitHub 上的 pages 构建、quarto 文档（Deck.pop）、Anaconda 上的 **fastai / packages / cards-deck 0.0.3**，以及 pip 上的 **cards-deck 0.0.3**。底部链接 https://nbdev.fast.ai

## 6. FSDL 推荐：VS Code 里的 Notebook、模块化与调试（演示）

![FSDL Recommendation：Write code in modules imported into notebooks](slides/13_fsdl_recommendation.webp)

**FSDL 的推荐**是：照样使用 notebook，而且使用 **VS Code 内置的 notebook 支持**。Sergey 说他基本不在浏览器里写，一直在 VS Code 里，但以 notebook 的风格编码。同时，他通常**把代码写在模块里，再导入到 notebook 中**（屏幕：**Write code in modules imported into notebooks**）。配合**自动重载（live reload / autoreload）**，修改模块里的代码后重新运行 notebook，就能拿到更新后的代码。另外还有终端、文件浏览等方便的功能。页面顶部链接：https://github.com/full-stack-deep-learning/sample-repo

屏幕上的 sample-repo 项目结构：

- `.vscode`
- `notebooks`
  - `.github_checks.py`
  - `00-sample_notebook.ipynb`
- `sample_package`
  - `__pycache__`
  - `sample_module.py`
- `.gitignore`
- `readme.md`

右侧 `sample_module.py`：

~~~python
class SampleClass:
    def __init__(self):
        self.x = 42

    def sample_method(self):
        return self.x
~~~

中间的 `00-sample_notebook.ipynb`（解释器显示 **Python 3.9.13 64-bit**）：

~~~python
# Live-reload of imported modules
%load_ext autoreload
%autoreload 2

# Ensure that sample_package is importable
import os
import sys
REPO_DIRNAME = os.path.abspath('..')
if REPO_DIRNAME not in sys.path:
    sys.path.append(REPO_DIRNAME)

# Import away!
from sample_package.sample_module import SampleClass
~~~

下一个单元格：

~~~python
sc = SampleClass()
sc.sample_method()
~~~

输出 **42**。底部终端显示 `(base) sample-repo git:(main)`。

![调试：sample_module.py 第 6 行打断点，单元格上的 Debug Cell，输出 42](slides/14_debugging_notebook.webp)

这种做法还能带来**非常好的调试体验**（屏幕：**Enables awesome debugging**）。要调试代码时，在右侧 `sample_module.py` 的 `return self.x` 一行打断点（红色圆点），然后用单元格上的 **Debug Cell** 命令启动，就会在断点处进入调试器。输出仍然是 **42**。Sergey 强调：不用离开编辑器，就能完成很多事情。

## 7. Streamlit：可分享的交互小应用

![Streamlit：Decorate Python code / Get interactive applets](slides/15_streamlit.webp)

Notebook 很好，但有时你想要更交互的东西，或者想分享给全世界的东西。**Streamlit** 让你**给 Python 代码加“装饰”**：写一个 Python 脚本，加上控件和数据加载之类的组件，就能得到**交互式小应用**。比如某个变量由滑块控制，整个脚本会被高效地重新运行。满意之后可以把应用发布到网上，把 Streamlit 地址分享给受众。

屏幕上的示例脚本 **MyApp.py**：

~~~python
import streamlit as st
import pandas as pd

st.write("""
# My first app
Hello *world!*
""")

df = pd.read_csv("my_data.csv")
st.line_chart(df)
~~~

旁边的页面 **My App • Streamlit** 显示标题 **My first app** 和 **Hello world!** 下面的折线图。左下角还有其他控件示例：**Pick a number** 滑块、柱状图、**Pick a pet**：Dog / Cat / Bird 单选框，以及 **August 2022** 的日期选择器。底部链接 https://streamlit.io

## 8. Python 环境管理：conda + pip-tools + Makefile

![Environment：目标与实现方式](slides/16_environment.webp)

搭建 Python 环境其实可能相当麻烦。深度学习通常要用 GPU，GPU 需要 **CUDA** 库；Python 有版本；每个依赖（比如 PyTorch、NumPy）也有自己的特定版本。另外有些依赖是生产用的（比如 **torch**），有些只在开发时用（比如代码格式化工具 **black**，或静态分析工具 **mypy**），最好把两者分开。

**Our goals:**

- **Easily specify the exact Python, CUDA, CUDNN environment**：**方便地指定精确的 Python、CUDA、CUDNN 环境**。
- **Humans should specify minimal constraints ( torch >= 1.7 and numpy ), computer should figure out exact, mutually compatible versions ( torch==1.7.1; numpy==1.19.5 )**：**人只写最少的约束，由计算机找出精确且相互兼容的版本**。
- **Separate production ( torch ) from development ( black ) dependencies**：**把生产依赖和开发依赖分开**。

**We achieve this by:**

- 在 `environment.yml` 中指定 Python 和 CUDA 版本。
- 用 **conda** 包管理器根据这个文件创建环境。
- 在 `requirements/prod.in` 和 `requirements/dev.in` 中写依赖要求。
- 用 **pip-tools** 锁定所有依赖中相互兼容的版本。
- 加一个 **Makefile**，以后直接运行 `make` 就能更新所有东西（最后一行左端被摄像头挡住，可见 “We add a Makefile so we can simply run make to update everything”）。

口播解释：其他依赖只写很宽松的约束，比如 torch 版本大于 1.7，或者 numpy 不加约束；pip-tools 会分析你给的约束以及依赖之间的相互约束，找到一组互相兼容的版本并**锁定**，这样以后回到项目时，所有东西的版本都和当时完全一致。这部分也会在实验课里演示。

## 9. Labs 1–3 与软件工程小结

![Go through Labs 1-3!：Labs 1-3: CNNs, Transformers, Pytorch Lightning](slides/17_labs_1_3.webp)

Sergey 请大家完成 **Labs 1–3**，它们已经发布了。页面标题是 **Labs 1-3: CNNs, Transformers, Pytorch Lightning**，说明写道：作为 FSDL 2022 的一部分，我们将逐步开发一个完整的深度学习代码库，创建并部署一个能够理解手写段落内容的模型。

页面上的 notebook 列表：

| Notebook |
| --- |
| Lab 00: Overview |
| Lab 01: Deep Neural Networks in PyTorch |
| Lab 02a: PyTorch Lightning |
| Lab 02b: Training a CNN on Synthetic Handwriting Data |
| Lab 03: Transformers and Paraphrases |

每个都有 **Open in Colab** 按钮。链接：https://fullstackdeeplearning.com/course/2022/labs-1-3-cnns-transformers-pytorch-lightning/

软件工程部分到此结束。接下来讲**深度学习框架**和**分布式训练**。

## 10. 为什么需要深度学习框架

![Why do we need frameworks?：Numpy 写的 Linear 类](slides/18_why_frameworks.webp)

- **Deep Learning is not lot of code with a matrix math library (Numpy)**：如果有像 NumPy 这样的矩阵数学库，深度学习本身**代码并不多**。fast.ai 课程在这方面做得很好，让你自己从头构建一个深度学习库，你会发现代码量很少。
- **BUT: auto-differentiation and CUDA are a lot of work**：**但是自动微分和 CUDA 是大量工作**。要把东西部署到 CUDA 上利用 GPU，还要考虑自己写的奇怪层该怎么求导，这些维护起来会很多。再加上文献里发表的各种层（比如卷积层）和各种优化器，代码量就很大了，这时就需要框架。

右侧是一个只用 NumPy 实现的线性层：

~~~python
class Linear:
    def __init__(self, input_dim: int, num_hidden: int = 1):
        self.weights = np.random.randn(input_dim, num_hidden) * np.sqrt(2. / input_dim)
        self.bias = np.zeros(num_hidden)

    def __call__(self, x):
        self.x = x
        output = x @ self.weights + self.bias
        return output

    def backward(self, gradient):
        self.weights_gradient = self.x.T @ gradient
        self.bias_gradient = gradient.sum(axis=0)
        self.x_gradient = gradient @ self.weights.T
        return self.x_gradient

    def update(self, lr):
        self.weights = self.weights - lr * self.weights_gradient
        self.bias = self.bias - lr * self.bias_gradient
~~~

可以看到：前向计算只需一行矩阵乘法；但要自己写 `backward`（权重梯度、偏置梯度、传回上一层的输入梯度）和 `update`。层一多、要上 GPU，这些都得自己维护。

## 11. 选哪个框架：PyTorch 的统治地位

![Which to use?：Josh Tobin 推文 jax for researchers / pytorch for engineers / tensorflow for boomers](slides/19_which_framework_tweet.webp)

该用哪个框架？Sergey 说 Josh 大约一年前回答得很简洁。推文内容：

> **Why do people always ask what ML framework to use? It's easy:**
>
> - **jax is for researchers**
> - **pytorch is for engineers**
> - **tensorflow for boomers**

作者 **Josh Tobin @josh_tobin_**，时间 **6:24 PM · Mar 11, 2021**，互动数 **263 Retweets、65 Quote Tweets、2,884 Likes**。**PyTorch 是 Full Stack Deep Learning 的选择。**

![But seriously：Hugging Face 模型数量柱状图与论文中 PyTorch 对 TensorFlow 的占比](slides/20_pytorch_dominance.webp)

不过认真地说：

- **Pytorch / Tensorflow / Jax** 都很相似：
  - **Define model by running Python code**：通过编写并运行 Python 代码来定义模型。
  - **Optimized execution graph for CPU, GPU, TPU, mobile**：得到一个优化过的执行图，可以面向 CPU、GPU、TPU 和移动端部署。
- **Pytorch**：**Absolutely dominant (by # models, # papers, # competition winners)**。
- **Tensorflow**：**Tensorflow.js and Keras are pretty cool**。

右上角 **Number of Models on HuggingFace**：Hugging Face 是最大的模型库。纵轴刻度 **0、5000、10000、15000、20000**。**PyTorch Only** 的柱子高于 15000、低于 20000；**TensorFlow Only** 和 **PyTorch and TensorFlow** 的柱子都很矮，在 5000 以下。口播还提到有一些 JAX 模型。来源 https://www.assemblyai.com/blog/pytorch-vs-tensorflow-in-2022/

右下角 **Fraction of Papers Using PyTorch vs. TensorFlow**，横轴 **2017–2021**，纵轴 **0%、25%、50%、75%、100%**。PyTorch 的份额从 2017 年不到 10% 一路上升，到 2020–2021 年略高于 75%。口播：跟踪学术会议的论文投稿，**大约 75% 以上**的研究论文实现用的是 PyTorch。

左下角一行字被摄像头挡住前半部分，可见 **“21 ML competition winners used Pytorch”**。课件原文是 **“77% of 2021 ML competition winners used Pytorch”**。口播也说他的脸挡住了这个统计，大概是 2022 年 **75%** 左右的机器学习竞赛获胜者使用 PyTorch。链接 g.mlcontests.com/p/winning-at-competitive-ml-in-2022?s=w

关于 TensorFlow 的优点，口播补充：**TensorFlow.js 可以在浏览器里运行深度学习模型**，PyTorch 没有这个能力；而 **Keras 的开发体验**在轻松堆叠层、训练模型方面几乎无可匹敌。

## 12. PyTorch 与 PyTorch Lightning

![PyTorch：Excellent dev experience；FashionMNIST 与 NeuralNetwork 代码](slides/21_pytorch.webp)

- **Excellent dev experience**：**开发体验极好**。
- **Production-ready as is, and even faster with TorchScript**：**本身就可以用于生产**，用 **TorchScript** 编译模型还能更快。人们以前说它可能有点慢，但它本身已经可以用于生产。

口播还提到：PyTorch 有很棒的**分布式训练生态**，有视觉、音频、3D 数据等方向的库，也有移动端部署目标。

右侧代码：

~~~python
training_data = datasets.FashionMNIST(
    root='data',
    train=True,
    download=True,
    transform=ToTensor()
)

train_dataloader = DataLoader(training_data, batch_size=64)
test_dataloader = DataLoader(test_data, batch_size=64)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork()
~~~

![+ Pytorch Lightning：LitAutoEncoder 与 Trainer(gpus=4, precision=16)](slides/22_pytorch_lightning.webp)

**PyTorch Lightning** 是实验课里使用的框架（底部：**What we use in labs!**）。它给代码提供清晰的结构：模型代码放哪、优化器代码放哪、训练代码和评估代码放哪、数据加载器应该长什么样。只要按 Lightning 期望的方式组织代码，就可以在 CPU、GPU、任意数量的 GPU 或 TPU 上运行，**只需要改几个字符**。

右侧要点：

- **Run your code on any hardware**
- **Performance & bottleneck profiler**
- **Model checkpointing**
- **16-bit precision**
- **Run distributed training**

左侧模型代码：

~~~python
class LitAutoEncoder(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 64),
            nn.ReLU(),
            nn.Linear(64, 3))
        self.decoder = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(),
            nn.Linear(64, 28 * 28))

    def forward(self, x):
        embedding = self.encoder(x)
        return embedding

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=1e-3)
        return optimizer

    def training_step(self, train_batch, batch_idx):
        x, y = train_batch
        x = x.view(x.size(0), -1)
        z = self.encoder(x)
        x_hat = self.decoder(z)
        loss = F.mse_loss(x_hat, x)
        self.log('train_loss', loss)
        return loss
~~~

`training_step` 的最后几行左端被摄像头挡住，这里按 Lightning 的写法补全为 `loss = F.mse_loss(x_hat, x)`、`self.log('train_loss', loss)`、`return loss`；屏幕上能看到的部分是 `F.mse_loss(x_hat, x)`、`'train_loss', loss` 和末尾的 `oss`。

右侧训练脚本：

~~~python
# data
dataset = MNIST('', train=True, download=True,
                transform=transforms.ToTensor())
mnist_train, mnist_val = random_split(dataset, [55000, 5000])
train_loader = DataLoader(mnist_train, batch_size=32)
val_loader = DataLoader(mnist_val, batch_size=32)

# model
model = LitAutoEncoder()

# training
trainer = pl.Trainer(gpus=4, precision=16, limit_train_batches=0.5)
trainer.fit(model, train_loader, val_loader)
~~~

## 13. fastai、TensorFlow 与 JAX

![Another possibility: FastAI：Applications / High level API / Mid level API / Low level API](slides/23_fastai.webp)

另一个选择是 **fastai** 软件，它和 fast.ai 课程一起开发：

- **Software developed alongside the fast.ai course**
- **Provides many advanced tricks (data augmentations, better initializations, learning rate scheduling)**：提供很多高级技巧，比如数据增强、更好的初始化、学习率调度。
- **Code style is quite different from mainstream Python**：代码风格和主流 Python 差别很大。

它有模块化的分层结构，右侧图从上到下：

| 层级 | 内容 |
| --- | --- |
| **Applications** | Vision、Text、Tabular、Collab |
| **High level API** | Learner、DataBlock |
| **Mid level API** | Callbacks、Generic Optimizer、General Metric、Data Core |
| **Low level API** | Pipeline、Reversible Transforms、OO Tensors、Optimized ops |

Sergey 认为它的主要问题是代码风格很不一样，整体上和主流 PyTorch 有点不同；如果全身心投入，它可以非常强大。**FSDL 推荐 PyTorch Lightning。** 链接 https://docs.fast.ai

![TensorFlow：Keras 的 MNIST 示例](slides/24_tensorflow.webp)

**TensorFlow 不只是给 “boomers” 用的**：

- **FSDL prefers PyTorch, as the ecosystem is now unquestionably stronger.**：FSDL 偏好 PyTorch，因为生态现在毫无疑问更强。
- **But if you have a specific reason to prefer TensorFlow, could still make sense.**：如果你有特定理由偏好 TensorFlow，比如雇主在用，那仍然合理，你会用得很开心。

~~~python
import tensorflow as tf
mnist = tf.keras.datasets.mnist

(x_train, y_train),(x_test, y_test) = mnist.load_data()
x_train, x_test = x_train / 255.0, x_test / 255.0

model = tf.keras.models.Sequential([
  tf.keras.layers.Flatten(input_shape=(28, 28)),
  tf.keras.layers.Dense(128, activation='relu'),
  tf.keras.layers.Dropout(0.2),
  tf.keras.layers.Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.fit(x_train, y_train, epochs=5)
model.evaluate(x_test, y_test)
~~~

![Jax：General vectorization, auto-differentiation, and compilation to GPU/TPU code](slides/25_jax.webp)

**JAX** 是 Google 较新的项目，屏幕上只有一条：**General vectorization, auto-differentiation, and compilation to GPU/TPU code**。口播解释：它其实**不专门针对深度学习**，而是关于**各种代码的通用向量化和自动微分**，包括物理模拟之类的代码；凡是能用 JAX 表达的，都会被编译成 GPU 或 TPU 代码，而且非常快。做深度学习时，还有单独的框架，比如 **Flax** 或 **Haiku**。FSDL 的态度是：**有特定需求时再用**，比如你在研究某种比较奇怪的东西；或者你在 Google 工作、不允许用 PyTorch，这也是用 JAX 的好理由。

## 14. 元框架与模型库：PyTorch Hub、ONNX、Hugging Face、TIMM

Sergey 接着讲**元框架和模型库（model zoos）**。模型库的意思是：你当然可以从空白的 PyTorch 开始，但大多数时候你会从别人开发并发布的**模型架构**开始，很多时候还会从**预训练模型**开始。也就是别人在特定数据上训练了这个架构，保存了权重并上传到 hub，你可以下载下来，**不从零开始**，而是从预训练模型开始。

![PYTORCH HUB：预训练模型仓库，分类 All / Audio / Generative / Nlp / Scriptable / Vision](slides/26_pytorch_hub.webp)

**PyTorch Hub** 页面写着：**Discover and publish models to a pre-trained model repository designed for research exploration. Check out the models for Researchers, or learn How it Works.** 并注明 **This is a beta release**。分类标签有 **All、Audio、Generative、Nlp、Scriptable、Vision**。下方展示 **HybridNets**（296，Reworked - End2End Perception Network）、**3D ResNet**（66，Resnet Style Video classification networks pretrained on the Kinetics 400 dataset）等模型卡片。

![Interoperability ONNX：Open standard for saving deep learning models；Can convert PyTorch → TF](slides/27_onnx.webp)

- **Open standard for saving deep learning models**：**保存深度学习模型的开放标准**。
- **Can convert PyTorch -> TF, etc.**

ONNX 的想法是：深度学习模型其实都差不多，我们知道 MLP 层是什么、CNN 层是什么，不管它是用 PyTorch、TensorFlow 还是 Caffe 写的，都应该能在不同代码库之间移植，因为真正关心的是**权重，而权重只是数字**。ONNX 这种格式可以在 PyTorch 和 TensorFlow 之间互相转换。它**可能效果很好，也可能不太好**，会遇到一些边界情况；如果你需要做这件事，值得一试，但不一定对所有类型的模型都有效。右侧 **Frameworks & Converters** 列出 Caffe2、Yandex CatBoost、Chainer、Cognitive Toolkit、CoreML、Transformers、Keras、LibSVM、MATLAB、MindSpore、mxnet、MyCaffe、NCNN、NeoML、PaddlePaddle、PyTorch、SAS、SIEMENS、SciKit Learn、TensorFlow、XGBoost、WOLFRAM 等。

![Hugging Face：60K 预训练模型，7.5K 数据集](slides/28_huggingface.webp)

- **The most popular Model Zoo: 60K pre-trained models**：**最流行的模型库，6 万个预训练模型**。从 NLP 起步，后来扩展到音频分类、图像分类、目标检测等各种任务。
- **Transformers library that works with PyTorch, TF, Jax**：有一个 Transformers 库，支持 PyTorch、TensorFlow、JAX。
- **And 7.5K Datasets**：**7500 个数据集**。
- **Plus Spaces, hosted Inference, and more**：还有 Spaces、托管推理等。

页面顶部的任务及模型数：**Audio Classification 142 models、Image Classification 539 models、Object Detection 31 models、Question Answering 2045 models、Summarization 488 models、Text Classification 8302 models、Translation 1407 models**。Sergey 认为这是很棒的资源，值得去看看。

![TIMM：SOTA 计算机视觉模型集合，作者 Ross Wightman](slides/29_timm.webp)

- **Collection of SOTA computer vision models + related code**：**最先进计算机视觉模型及相关代码的集合**。
- **By Ross Wightman**。

右侧是模型表，列为 **Model、Acc@1 (Err)、Acc@5 (Err)、Param # (M)、Interpolation、Image Size**。可读的行包括：

| Model | Acc@1 (Err) | Acc@5 (Err) | Param # (M) | Interpolation | Image Size |
| --- | --- | --- | --- | --- | --- |
| efficientnet_b3a | 82.242 (17.758) | 96.114 (3.886) | 12.23 | bicubic | 320 (1.0 crop) |
| efficientnet_b3 | 82.076 (17.924) | 96.020 (3.980) | 12.23 | bicubic | 300 |
| regnet_32 | 82.002 (17.998) | 95.906 (4.094) | 19.44 | bicubic | 224 |
| skresnet50d_32x4d | 81.278 (18.722) | 95.366 (4.634) | 27.5 | bicubic | 288 (1.0 crop) |
| seresnet50d_32x4d | 81.266 (18.734) | 95.620 (4.380) | 27.6 | bicubic | 224 |
| efficientnet_b2a | 80.608 (19.392) | 95.310 (4.690) | 9.11 | bicubic | 288 (1.0 crop) |
| resnet50d | 80.530 (19.470) | 95.160 (4.840) | 25.6 | bicubic | 224 |
| mixnet_xl | 80.478 (19.522) | 94.932 (5.068) | 11.90 | bicubic | 224 |
| efficientnet_b2 | 80.402 (19.598) | 95.076 (4.924) | 9.11 | bicubic | 260 |

左下角代码被摄像头挡住一部分，可见：

~~~python
import timm
import torch
    create_model('resnet34', num_classes=10)
    randn(1, 3, 224, 224)
    10])
~~~

口播建议：最先进的计算机视觉模型可以在 TIMM 上找到，搜索 “timm github” 即可。

## 15. 分布式训练的场景与平凡并行

![Scenarios：多台机器、每台多张 GPU；数据批和模型参数是否能放进单张 GPU](slides/30_scenarios.webp)

分布式训练的场景：

- **Multiple machines, with multiple GPUs**：多台机器，每台机器上有多张 GPU（图中四个方框，每个方框里四张 GPU）。
- **Data batch may: Fit on a single GPU / Or not**：**一个数据批**可能放得进单张 GPU，也可能放不进。
- **Model parameters may: Fit on a single GPU / Or not**：**模型参数**可能放得进单张 GPU，也可能放不进。

![Trivial Parallelism：在其他 GPU 和/或机器上启动更多独立实验](slides/31_trivial_parallelism.webp)

最简单的情况是**数据批和模型参数都能放进单张 GPU**，这叫**平凡并行（Trivial Parallelism）**：

- **Either launch more independent experiments on other GPUs and/or machines**：**在其他 GPU 和/或机器上启动更多独立实验**，比如做超参数搜索；或者不断增大 batch size，直到一张 GPU 放不下，这时就要另想办法。

## 16. 数据并行：原理、互连与加速比

![Data Parallelism：把一个 batch 分到多张 GPU，再平均梯度；需要 NVLink 等快速互连](slides/32_data_parallelism.webp)

接下来的情况是：**模型仍然能放进单张 GPU，但数据放不下**。通常的做法是**数据并行（Data Parallelism）**：

- **Distribute a single batch of data across GPUs, then average gradients across them**：**把一个数据批分布到多张 GPU 上，然后在所有 GPU 之间平均梯度**。每张 GPU 上是**同一个模型，但不同的数据**。
- **Extra work is cross-GPU, so make sure that GPUs have fast interconnects (NVLink, etc)**：额外的工作发生在 GPU 之间，所以要确保 GPU 之间有**快速互连**。

口播解释：GPU 通常通过 **PCI** 接口连到计算机，如果没有其他连接，所有数据都得一直走 PCI 总线；如果 GPU 之间有 **NVLink** 这样更快的互连，数据就可以不走 PCI 总线，直接通过快速互连传输。

![Speedup：服务器卡线性加速；消费级 Titan V 为 1.00、1.62、3.25、5.18](slides/33_speedup.webp)

- **Expect a linear speedup for server cards**：**服务器卡（A100、A6000、V100）可以期待线性加速**。
- **But a sublinear speedup for consumer cards (2-3x for 4 GPUs)**：**消费级卡是次线性加速（4 张 GPU 约 2–3 倍）**。

右上角折线图，图例为 **A100 80GB SXM4 (TF32)、V100 32GB (FP32)、RTX A6000 (TF32)、RTX 8000 (FP32)**，横轴 GPU 数 1 到 8，纵轴加速比 0 到 10。四条曲线几乎重合，从 1 张卡的 1 倍左右近似直线上升到 8 张卡的 8 倍左右。来源 https://lambdalabs.com/blog/best-gpu-2022-sofar/

左下角是 Lambda 的 **Titan V** 消费级卡柱状图，纵轴刻度 0 到 10.00，柱顶印着数字：

| GPU 数 | 加速比 |
| --- | --- |
| 1 GPU | **1.00** |
| 2 GPUs | **1.62** |
| 4 GPUs | **3.25** |
| 8 GPUs | **5.18** |

图注 **This is average over different convnets**。来源 https://lambdalabs.com/blog/titan-v-deep-learning-benchmarks/

口播：如果用 2080、3080 这样的消费级卡，加速是次线性的，**4 张 GPU 大概 3 倍，8 张 GPU 大概 5 倍**，原因是消费级卡的互连没那么快。

## 17. 数据并行的实现：DDP、Horovod 与 Lightning

![Data Parallelism 实现：Lightning 的 ddp、horovod 启动命令，以及 V100 训练时间表](slides/34_data_parallelism_impl.webp)

- **PyTorch has a robust DistributedDataParallel library**：PyTorch 有完善的 **DistributedDataParallel（DDP）** 库。
- **Horovod is a third-party library for the same (and more)**：**Horovod** 是做同样事情（而且更多）的第三方库。
- **Lightning makes either one dead-simple to use**：**Lightning 让两者都非常容易使用**。
- **Speedup seems to be the same**：**加速看起来一样**。

Lightning 代码：

~~~python
# train on 8 GPUs (same machine (ie: node))
trainer = Trainer(accelerator='gpu', devices=8, strategy='ddp')
# train on 32 GPUs (4 nodes)
trainer = Trainer(accelerator='gpu', devices=8, strategy='ddp', num_nodes=4)
~~~

Horovod 启动命令：

~~~bash
# train Horovod on GPU (number of GPUs / machines provided on command-line)
trainex = Trainer(strategy="horovod", accelerator='gpu', devices=1)

# run training with 4 GPUs on a single machine
horovodrun -np 4 python train.py

# run training with 8 GPUs on two machines (4 GPUs each)
horovodrun -np 8 -H hostname1:4,hostname2:4 python train.py
~~~

训练时间对比表：

| Train Mode | V100x1 | V100x4 | V100x8 |
| --- | --- | --- | --- |
| Vanilla | **32m 58s** | - | - |
| DistributedDataParallel | - | **11m 16s** | **9m 8s** |
| Horovod | - | **10m 23s** | **7m 50s** |

来源 https://www.reddit.com/r/MachineLearning/comments/hmgr9g/d_pytorch_distributeddataparallel_and_horovod/

口播：不指定 strategy 就是单 GPU；strategy 为 `ddp` 时用 PyTorch 的 DistributedDataParallel，为 `horovod` 时用 Horovod。两者加速差不多，没有特别理由选 Horovod 而不选 DDP，但在某些特定情况下它可能更方便，所以值得知道；**首先应该尝试的是 DistributedDataParallel**。

## 18. 模型放不下一张卡：分片数据并行与 ZeRO

![Going beyond simple data-parallel：Sharded data-parallelism、Pipelined model-parallelism、Tensor-parallelism](slides/35_going_beyond.webp)

更高级的场景是**模型本身也放不进一张 GPU**：模型有数十亿参数。这时不仅要分散数据，还要把**模型**分散到多张 GPU 上。有三种主要方案：

- **Sharded data-parallelism**（分片数据并行）
- **Pipelined model-parallelism**（流水线模型并行）
- **Tensor-parallelism**（张量并行）

![Sharded Data-Parallelism：GPU 显存构成与 ZeRO 各阶段，120GB → 31.4GB → 16.6GB → 1.9GB](slides/36_sharded_memory.webp)

分片数据并行从这个问题开始：**GPU 显存里到底装了什么？** 左侧列出：

- **Model Parameters**：模型参数，构成各层的浮点数。
- **Gradients**：梯度，反向传播时要平均的就是梯度。
- **Optimizer States**：**优化器状态**，这部分数据其实很多。最常用的 **Adam** 优化器要保存关于梯度的统计量；如果做 float16 训练，模型参数和梯度可能是 float16，但优化器还会保留一份 **float32** 的副本，所以数据量更大。
- **Batch of data**：再加上送进去的数据批。

问题是：**这些东西真的必须在每张 GPU 上都放一份吗？**

表格条件：**K=12，Ψ=7.5B，N_d=64**。

| 阶段 | 每张 GPU 的显存公式 | 显存 |
| --- | --- | --- |
| **Baseline** | (2 + 2 + K) · Ψ | **120GB** |
| **P_os**（分片优化器状态） | 2Ψ + 2Ψ + K · Ψ / N_d | **31.4GB** |
| **P_os+g**（再分片梯度） | 2Ψ + (2 + K) · Ψ / N_d | **16.6GB** |
| **P_os+g+p**（再分片参数） | (2 + 2 + K) · Ψ / N_d | **1.9GB** |

手写标注：**ZeRO-3: 10x reduction in memory use!** 来源论文 **ZeRO: Optimizations Toward Training Trillion Parameter Models**，作者 Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He（samyamr, jeffra, olruwase, yuxhe），链接 https://arxiv.org/pdf/1910.02054.pdf

口播：基线是把所有这些都发给每张 GPU，在这个例子里大约占 **129 GB**（屏幕写的是 **120GB**）。**分片（sharding）** 是数据库里的概念：把一个数据源拆成多个分片，分布式系统里每个节点只保存其中一片。第一阶段只分片**优化器状态**；第二阶段同样处理**梯度**，叫 **ZeRO-2**；更进一步，连**模型参数本身**也分片，叫 **ZeRO-3**。这能带来**一个数量级的显存降低**，意味着 **batch size 可以大 10 倍**。

![Sharded Data-Parallelism 动画：GPU2 broadcasts the parameters for M2](slides/37_zero3_video.webp)

Sergey 推荐观看链接里的讲解视频。动画展示四张 GPU（GPU_0 到 GPU_3），各有一份数据 Data_0 到 Data_3，模型被分成 M_0、M_1、M_2、M_3 等块。这一帧的字幕是 **GPU_2 broadcasts the parameters for M_2**。底部文字：**Literally pass around model params between GPUs as computation is proceeding!** 视频链接：https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/

口播讲解过程：GPU 0 持有模型第一部分的参数，把它**广播**给其他三张 GPU，大家一起完成这部分计算；计算完成后，其他 GPU 可以**删掉**这部分参数；接着 GPU 1 持有下一部分的参数，再广播给其他 GPU，继续下一段计算。这是前向过程；反向过程中对梯度和优化器状态做同样的事情。

## 19. ZeRO-3 的实现与 ZeRO-Offload

![Sharded Data-Parallel：DeepSpeed、FairScale；trainer = Trainer(strategy="ddp_sharded")](slides/38_sharded_impl.webp)

- **Implemented by Deepspeed library from Microsoft, as well as Fairscale library from Facebook. And recently, natively by PyTorch.**：由微软的 **DeepSpeed**、Facebook 的 **FairScale** 实现，最近 PyTorch 也原生实现了。
  - **ZeRO-3 is called Fully-sharded DataParallel by Fairscale and PyTorch.**：在 FairScale 和 PyTorch 里，ZeRO-3 叫 **Fully-sharded DataParallel（FSDP）**。
- **Try for a massive memory reduction without changing model code!**：**不用改模型代码，就能尝试获得大幅显存降低**。

~~~python
# train using Sharded DDP
trainer = Trainer(strategy="ddp_sharded")
~~~

口播：用 PyTorch Lightning，只需很小的改动就能尝试 sharded DDP；试试看能不能看到大幅显存降低，这可能对应训练加速。

![ZeRO-Offload：只在当下把 GPU 需要的参数发给它；同样的原则可用于单张 GPU](slides/39_zero_offload.webp)

- **ZeRO-3 principle: only send the GPU the params it needs in the moment**：**ZeRO-3 的原则是：只在当下把 GPU 需要的参数发给它**。
- **Same principle can be applied to a single GPU**：**同样的原则可以应用到单张 GPU**。

口播：可以把 **130 亿参数**的模型放到 GPU 上训练，在一张本身装不下它的 **V100** 上训练 130 亿参数模型；FairScale 也实现了这一点，叫 **CPU offloading**。

## 20. 流水线模型并行与张量并行

![Pipelined Model-Parallelism：朴素实现只有一张 GPU 在工作；流水线提高利用率](slides/40_pipelined.webp)

- **Trivial to implement naively, but results in only one GPU being active at a time**：**朴素实现很简单，但同一时刻只有一张 GPU 在工作**。比如模型有三层、有三张 GPU，可以把每层放到一张 GPU 上，在 PyTorch 里很容易写。
- **Libraries like DeepSpeed and FairScale (and native PyTorch) make it better.**

右侧图 **Pipeline Parallelism** 把模型的三段放到三张 GPU 上。中间的时间图里，Worker 4 到 Worker 1 依次执行前向 F_0 到 F_3，再反向 B_3 到 B_0，中间有一段 **“Bubble” of idle time**（空闲气泡）。下方的流水线图把 batch 切成多个 micro-batch，让各 Worker 交错执行 F 和 B，大部分时间都在工作。口播：需要**调节流水线程度、batch size，以及如何把模型切到各 GPU 上**，所以它不像分片数据并行那样“设置好就不用管”。

![Tensor Parallelism：矩阵乘法本身可以分布到多张 GPU；NVIDIA Megatron-LM](slides/41_tensor_parallelism.webp)

- **Matrix multiplication itself can be distributed over GPUs**：**矩阵乘法本身就可以分布到多张 GPU 上**，因为矩阵乘法并不要求整个矩阵都在一张 GPU 上。
- **NVIDIA published Megatron-LM repo which does this for the Transformer**：NVIDIA 发布了 **Megatron-LM** 仓库，为 Transformer 实现了这一点，并且被广泛使用。

右侧图把每一层沿横向切成四份，分别放到四张 GPU 上。

## 21. BLOOM 的 3D 并行与分布式训练小结

![BLOOM (GPT-3 sized LM)：组件来自 DeepSpeed 与 Megatron-LM；BUT 段落](slides/42_bloom.webp)

如果真的需要扩展，可以**把这些方法全部用上**。真正需要扩展的是 GPT-3 规模的语言模型，比如最近训练完成的 **BLOOM**。

| Component | DeepSpeed | Megatron-LM |
| --- | --- | --- |
| ZeRO Data Parallelism | V | |
| Tensor Parallelism | | V |
| Pipeline Parallelism | V | |
| BF16Optimizer | V | |
| Fused CUDA Kernels | | V |
| DataLoader | | V |

右侧 3D 图标注三个方向：**ZeRO Data Parallel**、**Pipeline Parallel**、**Tensor Parallel**，方块上标着 **GPU 0、GPU 4、GPU 8、GPU 12、GPU 16、GPU 20、GPU 24、GPU 28**。他们把这种组合叫 **3D 并行**。

下方 **BUT:** 段落：

> ZeRO stage 3 can also be used to train models at this scale, however, it requires more communication than the DeepSpeed 3D parallel implementation. After careful evaluation in our environment which happened a year ago we found Megatron-DeepSpeed 3D parallelism performed best. Since then ZeRO stage 3 performance has dramatically improved and if we were to evaluate it today perhaps we would have chosen stage 3 instead.

旁边手写 **July 2022**。链接 https://huggingface.co/blog/bloom-megatron-deepspeed

口播：他们也写道，自从开始这项工作以来，**ZeRO stage 3 的性能已经大幅提升**，如果今天重新开始，也许**只用分片数据并行就够了**。

![Conclusion：模型+数据放得进一张 GPU 就很好；否则尝试 DistributedDataParallel](slides/43_conclusion_distributed.webp)

屏幕上这一页显示两条：

- **If model+data fits on one GPU, great.**
- **If not, or you want to speed up training, try DistributedDataParallel.**

课件还有第三条：**If model still doesn't fit, try ZeRO-3 / Fully-Sharded Data Parallel.** 口播也说到：如果模型仍然放不下，应该尝试 **ZeRO-3 或 Fully Sharded Data Parallel**。

## 22. 其他加速手段：DeepSpeed 技巧、MosaicML Composer、Explorer、FFCV

![Other ways to speed up：DeepSpeed 和 Fairscale 提供的其他技巧](slides/44_other_speedups.webp)

**DeepSpeed and Fairscale (and Lightning) provide other tricks...** 右侧列表：

- **Distributed Training with Mixed Precision**：16-bit mixed precision；Single-GPU/Multi-GPU/Multi-Node。
- **Ultra-fast dense transformer kernels**
- **Sparse attention**：Memory- and compute-efficient sparse kernels；Support 10x long sequences than dense；Flexible support to different sparse structures。
- **1-bit Adam, 0/1 Adam and 1-bit LAMB**：Custom communication collective；**Up to 26x communication volume saving**。
- **Additional Memory and Bandwidth Optimizations**：Smart Gradient Accumulation；Communication/Computation Overlap。

左下角写着 **Speed**。链接 https://www.deepspeed.ai/training/

![Even More Training Tricks：NLP 的 Alibi 与序列长度 warmup；视觉的图像尺寸 warmup](slides/45_even_more_tricks.webp)

- **There are things that can improve convergence speed**：有一些方法能**提高收敛速度**。
- **For NLP, can use Alibi instead of position encoding and train on shorter sequences, and use sequence length warmup.**：NLP 中可以用 **Alibi** 代替位置编码，它能扩展到几乎任意长度的序列，因此可以**先在较短序列上训练**，再用**序列长度 warmup** 逐步加长，而不会破坏位置信息。
- **For vision, can use image size warmup, smooth labels, use special optimizer, and more.**：视觉中可以用**图像尺寸 warmup**（逐步增大图像尺寸）、标签平滑、特殊优化器等。

![MosaicML Composer：成本对比 GPT-2 125M $255/$150，ResNet-50 $116/$15，DeepLab-v3 $110/$36](slides/46_mosaic_composer.webp)

这些技巧由 **MosaicML Composer** 库实现，他们报告了一些很不错的加速，而且实现起来很容易。

左上角 **Cost comparison: Vanilla PyTorch vs. Composer**，柱顶印着成本：

| 模型 | Vanilla PyTorch | Composer |
| --- | --- | --- |
| **GPT-2 125M** | **$255** | **$150** |
| **ResNet-50** | **$116** | **$15** |
| **DeepLab-v3** | **$110** | **$36** |

右侧表格列出各种方法的加速：

| Name | Attribution | 作用 | Example Benchmark | Speed Up* |
| --- | --- | --- | --- | --- |
| Alibi | Press et al, 2021 | Replace attention with Alibi. | GPT-2 | **1.6x** |
| BlurPool | Zhang, 2019 | Applies an anti-aliasing filter before every downsampling operation. | ResNet-101 | **1.2x** |
| ChannelsLast | PyTorch | Uses channels last memory format (NHWC). | ResNet-101 | **1.5x** |
| CutOut | DeVries et al, 2017 | Randomly erases rectangular blocks from the image. | ResNet-101 | **1.2x** |
| LabelSmoothing | Szegedy et al, 2016 | Smooths the labels with a uniform prior. | ResNet-101 | **1.6x** |
| MixUp | Zhang et al, 2017 | Blends pairs of examples and labels. | ResNet-101 | **1.5x** |
| RandAugment | Cubuk et al, 2020 | Applies a series of random augmentations to each image. | ResNet-101 | **1.3x** |
| SAM | Foret et al, 2021 | An optimization strategy that seeks flatter minima. | ResNet-101 | **1.4x** |
| SeqLengthWarmup | Li et al, 2021 | Progressively increase sequence length. | GPT-2 | **1.2x** |
| Stochastic Depth | Huang et al, 2016 | Replaces a specified layer with a stochastic version that randomly drops the layer or samples during training. | ResNet-101 | **1.1x** |

表注：**\* = time-to-train to the same quality as the baseline**（达到与基线相同质量所需训练时间）。

左下角代码片段：

~~~python
import composer.functional as cf
from torchvision import models

my_model = models.resnet18()

# add blurpool and squeeze excite layers
my_model = cf.apply_blurpool(my_model)
my_model = cf.apply_squeeze_excite(my_model)
# train my_model with training code starts here
~~~

链接 https://www.mosaicml.com

![MosaicML Explorer：MosaicML Mild，成本 $11.04，top-1 准确率 76.64%，时间 27m 09s](slides/47_mosaic_explorer.webp)

MosaicML 还有一个网页工具 **MosaicML Explorer**，可以看训练模型在**时间与成本**上的**效率前沿（efficient frontier）**。链接 https://explorer.mosaicml.com

左侧筛选项：

- Dataset：ADE20k val（Semantic Segmentation）、BraTS（Semantic Segmentation）、**ImageNet**（Image Classification，选中）、OpenWebText（Language Modeling）。
- Baseline：**ResNet-50, 16-bit Optimized (AWS A100)**。
- Model：ResNet。
- Recipe：**MosaicML Mild**（选中，48 runs）、MosaicML Medium（63 runs）、MosaicML Hot（48 runs）、MosaicML Baseline（40 runs）、FFCV（4 runs）、Pytorch Blog（2 runs）、Timm A1（6 runs）、Timm A2（6 runs）、Timm A3（6 runs）。
- Cloud：Amazon Web Services（18 runs）。

中间是 **Training efficiency frontier**，左图横轴 Time，右图横轴 Cost，纵轴都是 Top-1 accuracy。提示框显示 **$11.04**、**80% cheaper**、**76%**。

下方四张卡片：

| 卡片 | 数值 |
| --- | --- |
| **Cheapest**（Same quality） | **$11.04**，**76.64%** |
| **Highest quality**（Same speed） | **79.51%**，**3h 21m** |
| **Highest quality**（Same cost） | **79.86%**，**$111.49** |
| **Fastest**（Same quality） | **25m 15s**，**76.64%** |

底部选中的 recipe：**MosaicML Mild**，Cost **$11.04**，Top-1 accuracy **76.64%**，Time **27m 09s**。

![FFCV：Loader 代码与 Training Performance 柱状图](slides/48_ffcv.webp)

还有一些研究性质的库，比如 **FFCV**，专门优化**数据流**，一些简单的技巧就能大幅加速。这些东西以后可能会进入主流 PyTorch，但值得一试，尤其是训练视觉模型时。链接 https://ffcv.io

~~~python
train_loader = Loader('/pth/to/data.beton', batch_size=512,
    num_workers=8, order=OrderOption.RANDOM,
    pipelines={'image': [
        RandomResizedCropRGBImageDecoder((224, 224)),
        ToTensor(),
        # Move to GPU asynchronously as uint8:
        ToDevice(ch.device('cuda:0')),
        # Automatically channels-last:
        ToTorchImage(),
        Convert(ch.float16),
        # Standard torchvision transforms still work!
        tv.transforms.Normalize(MEAN, STDEV)
    ]})

# Prefetching, caching, move to GPU, all handled!
for ims, labs in train_loader:
    out = training (FAST!)
~~~

右侧 **Training Performance** 柱状图，纵轴 **Time for one epoch (xFFCV)**，刻度 0 到 8，图例 FFCV、PyTorch、PyTorch Lightning：

| Setup | FFCV | PyTorch | PyTorch Lightning |
| --- | --- | --- | --- |
| **1x ResNet-50 (8 xA100)** | 约 **1** | 约 **3** | 约 **3** |
| **8x ResNet-18 (1 xA100 each)** | 约 **1** | 约 **7** | 略高于 **7** |

FFCV 的一个 epoch 时间被当作基准 1，左边配置下 PyTorch 和 Lightning 大约是它的 3 倍，右边配置下大约 7 倍。

## 23. 为什么算力重要，以及 GPU 基础

![Why compute matters：AlexNet to AlphaGo Zero: A 300,000x Increase in Compute；大语言模型参数规模](slides/49_why_compute.webp)

接下来讲深度学习需要的算力。左图来自 OpenAI，标题 **AlexNet to AlphaGo Zero: A 300,000x Increase in Compute**，纵轴 **Petaflop/s-day (Training)** 为对数刻度，从 0.00001 到 10,000，横轴从 2012 年起。图上标出 AlexNet、Dropout、DQN、Visualizing and Understanding Conv Nets、GoogleNet、VGG、Seq2Seq、DeepSpeech2、ResNets、Xception、Neural Architecture Search、Neural Machine Translation、AlphaZero、AlphaGo Zero 等。来源 https://openai.com/blog/ai-and-compute/

右图纵轴 **Model Size (in billions of parameters)**，对数刻度 0.01 到 1000，横轴 2018 到 2022。标注：**ELMo (94M)、BERT-Large (340M)、GPT-2 (1.5B)、Megatron-LM (8.3B)、T5 (11B)、Turing-NLG (17.2B)、GPT-3 (175B)、Megatron-Turing NLG (530B)**。来源 https://huggingface.co/blog/large-language-models

口播：这些图展示了顶级模型所需算力在对数尺度上增长了多少，一直延伸到 2022 年的 GPT-3 等大语言模型，它们非常大，训练需要巨量的 petaflops。

![GPU Basics：NVIDIA 一直是唯一选择；Google TPU 也很好（仅在 GCP 云上）](slides/50_gpu_basics.webp)

- **NVIDIA has been the only choice for a while**
- **Google TPUs are also very nice (only in the GCP cloud)**

课件还列出**三个主要因素**：

- **Amount of data that fits on the GPU**：GPU 能装下多少数据。
- **Speed of crunching through data on GPU (different speeds for 32bit data and 16bit data)**：GPU 处理数据的速度，32 位和 16 位数据速度不同。
- **Speed of communicating between CPU and GPU, and between GPUs**：CPU 与 GPU 之间、GPU 与 GPU 之间的通信速度。

## 24. GPU 对比表与基准测试

![GPU Comparison：K80 到 A6000 的架构、显存、TFLOPS 与 16bit 支持](slides/51_gpu_comparison.webp)

| Card | Release | Arch | Use-case | RAM (Gb) | 32bit TFlops | Tensor TFlops | 16bit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K80 | 2014 | Kepler | Server | 24 | 5 | N/A | No |
| P100 | 2016 | Pascal | Server | 16 | 10 | N/A | Yes |
| V100 | 2017 | Volta | Server | 16 or 32 | 14 | 120 | Yes |
| RTX 2080 Ti | 2018 | Turing | PC | 11 | 13 | 107 | Yes |
| RTX 3090 | 2021 | Ampere | PC | 24 | 35 | 285 | Yes |
| A100 | 2020 | Ampere | Server | 40 or 80 | 19.5 | 312 | Yes |
| A6000 | 2022 | Ampere | Server | 48 | 38 | ? | Yes |

- **RAM: should fit your model + meaningful batch of data**：**显存应该能放下你的模型和一个有意义的数据批**。

口播：基本上每隔一两年就有新架构，从 2014 年 Kepler 的 K80、K40 一直到 2020 年起的 Ampere。有些卡用于服务器，有些用于消费级；**如果是商业用途，按规定只能用服务器卡**。显存越大越好。**Tensor TFlops** 一列是 NVIDIA 专门为深度学习设计的 **Tensor Core** 的算力，用于 float32 和 float16 的混合精度，比单纯的 32 位 TFLOPS 高得多。**使用 16 位训练，显存容量实际上大约翻倍。** 这些 TFLOPS 是理论值。

![Benchmarks：Lambda PyTorch Training GPU Benchmarks，相对 1x V100 32GB 的吞吐](slides/52_lambda_benchmarks.webp)

- **A100 is >2.5x faster than V100**

口播：Lambda Labs 大概是最好的基准数据来源。图表标题 **Relative Training Throughput w.r.t 1xV100 32GB (All Models)**，设置 Visualization: chart、Metric: throughput、Precision: fp32/tf32、Number of GPUs: 1x、Model: All Models。横轴刻度 **0.0、0.5、1.0、1.5、2.0、2.5、3.0、3.5、4.0**。从上到下依次是 A100 80GB SXM4（接近 4.0）、A100 80GB PCIe、A100 40GB SXM4、A100 40GB PCIe、RTX A6000、Lambda Cloud — RTX A6000、RTX A5000、RTX 3090、RTX A40、RTX A5000、RTX A4500、**V100 32GB（在 1.0）**、Quadro RTX 8000、RTX 3080、Titan RTX、Quadro RTX 6000、RTX A4000、RTX 2080Ti、RTX 2080 Max-Q、Quadro RTX 5000、GTX 1080Ti、RTX 3070、RTX 2080 SUPER MAX-Q、RTX 2080 MAX-Q、RTX 2070 MAX-Q。

口播：A100 有几种型号，**PCIe 和 SXM4 的区别在于数据送进 GPU 的速度**，**40 GB 和 80 GB 的区别在于 GPU 能装多少数据**。最近的 RTX A4000、A5000、A6000 以及 A40 都比 V100 好。链接 https://lambdalabs.com/gpu-benchmarks

![Benchmarks：AIME，ResNet-50 跑完 1.4M 图像的时间](slides/53_aime_benchmarks.webp)

- **Time for ResNet-50 to go through 1.4M images**
- **4xA100 vs 4xV100:**

| Configuration | float 32 training | float 16 training |
| --- | --- | --- |
| CPU(32 cores) | 27 hours | 27 hours |
| Single RTX 2080 TI | 69 minutes | 29 minutes |
| Single RTX 3080 | 53 minutes | 22 minutes |
| Single RTX 3080 TI | 45 minutes | 21 minutes |
| Single RTX 3090 | 41 minutes | 18 minutes |
| Single RTX A6000 | 41 minutes | 16 minutes |
| Single NVIDIA A100 | 23 minutes | 8.5 minutes |
| 4 x RTX 2080TI | 19 minutes | 8 minutes |
| 4 x Tesla V100 | 15 minutes | 4,5 minutes |
| 4 x RTX 3090 | 11.5 minutes | 5 minutes |
| 4 x NVIDIA A100 | 6.5 minutes | 3 minutes |

来源 https://www.aime.info/en/blog/deep-learning-gpu-benchmarks-2021/

口播：4 张 A100 对比 4 张 V100，在 **float32 下快 3 倍**，在 **float16 下只快 1.5 倍**。表里还有很多可以注意的地方，但这是他想强调的。

## 25. 云厂商与 TPU

![Cloud Providers：AWS、GCP、Microsoft Azure 是重量级厂商](slides/54_cloud_providers.webp)

我们可以买这些 GPU，也可以在云上使用。屏幕上：**Amazon Web Services, Google Cloud Platform, Microsoft Azure are the heavyweights.**

课件还写着：

- **GCP is special because it also has TPU's**：三家里 GCP 的特别之处是还有 TPU。
- **Startups are Lambda Labs, Paperspace, Coreweave, and others**：创业公司有 Lambda Labs、Paperspace、CoreWeave 等。口播还提到 Datacrunch、Jarvis 等。

![TPUs：MLPerf 1.0 对比；A100、TPU v2、TPU v3 的 TFLOPS 与价格](slides/55_tpus.webp)

- **TPU v4 are fastest, but not quite in GA yet**：**TPU v4 最快，但还没有完全正式发布**。
- **TPU v3 are quite fast and excel at scaling (fast interconnect)**：**TPU v3 也很快，擅长扩展（快速互连）**。

|  | TFLOPS (bf16) | Cost (Google Cloud) | TFLOPS / $ |
| --- | --- | --- | --- |
| A100 + a2-1g instance | 312 | $2.90 + $1.01 | 79.8 |
| TPU v2 - 8 cores | 180* | $4.50 | 40.0 |
| TPU v3 - 8 cores | 420* | $8.00 | 52.5 |

链接 https://eng.snap.com/training-models-with-tpus

| TPU type (v3) | TPU v3 cores | Total TPU memory |
| --- | --- | --- |
| | 8 | 128 GiB |

链接 https://cloud.google.com/tpu/docs/tpus

右侧图 **Comparison of MLPerf 1.0 Top Line Results**，副标题 **Taller bars are better; results are normalized to fastest Nvidia submission**。灰色为 **Nvidia A100**，蓝色为 **Google TPU v4 (Preview)**，蓝色柱顶标着相对最快 NVIDIA 提交的加速比：

| 任务 | Google TPU v4 (Preview) 相对 Nvidia A100 |
| --- | --- |
| BERT | **1.10x** |
| ResNet | **1.74x** |
| DLRM | **1.55x** |
| SSD | **1.41x** |
| Mask R-CNN | **0.84x** |
| Unet3D | **0.49x** |

口播：TPU 一共有四代；如果模型大到要用多个节点和 TPU 的所有核心，TPU 扩展会很快；每个 TPU 有 **128 GB** 显存。

## 26. 云 GPU 价格对比工具（演示）

![Cloud GPUs 网页：筛选 A100 (80 GB) 并按 Per-GPU 排序后的价格表](slides/56_cloud_comparison.webp)

云很多，比较价格有点让人不知所措，所以课程做了一个**云 GPU 对比工具**。Sergey 在浏览器中打开 https://fullstackdeeplearning.com/cloud-gpus/ 页面 **Cloud GPUs**，署名 **By Sergey Karayev. Updated August 5, 2022**，说明 **All prices are in $/hr.**

他先展示表格可以筛选：表里有 AWS、GCP 等的 A100、V100、T4、K80、P100 等实例，列为 Cloud、GPU Type、GPU Arch、GPUs、GPU RAM、vCPUs、RAM、On-demand、Per-GPU、Spot、Name。比如 AWS A100 (80 GB) 8 卡 p4de.24xlarge 的 On-demand 为 **$40.97**、Per-GPU **$5.12**；A100 (40 GB) 8 卡 p4d.24xlarge 为 **$32.77**、**$4.10**。

上面这张截图取自筛选完成之后，已经只剩 **A100 (80 GB)** 并按 **Per-GPU** 排序：

| Cloud | GPU Type | GPUs | GPU RAM | vCPUs | RAM | On-demand | Per-GPU | Spot | Name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Datacrunch | A100 (80 GB) | 4 | 320 | 88 | 960 | 9.09 | **2.25** | | 4A100.88V |
| Datacrunch | A100 (80 GB) | 8 | 640 | 176 | 960 | 18.00 | **2.25** | | 8A100.176V |
| Paperspace | A100 (80 GB) | 4 | 320 | 48 | 360 | 12.72 | **3.18** | | |
| Paperspace | A100 (80 GB) | 8 | 640 | 96 | 720 | 25.44 | **3.18** | | |
| Azure | A100 (80 GB) | 4 | 320 | 96 | 880 | 14.69 | **3.67** | 5.88 | NCDMas A100 v4 |
| Azure | A100 (80 GB) | 8 | 640 | 96 | 880 | 37.18 | **4.64** | | ND96amsr A100 v4 |
| AWS | A100 (80 GB) | 8 | 640 | 96 | 1152 | 40.97 | **5.12** | | p4de.24xlarge |

页面下方 **Notes**：

- GCP does not have GPU "instances" in the same way that AWS and Azure do. Instead, any suitable machine can be connected to a configuration of GPUs. We have selected machines that are roughly equivalent to AWS options.
- Regions were set to be the west or central parts of the United States. GPU availability depends on the region.
- Raw data can be found in a Google sheet.

再往下是 **GPUs** 部分：**Below are the TFLOPs of the different GPUs available from cloud providers.**

| Model | Arch | FP32 | Mixed-precision | FP16 | Source |
| --- | --- | --- | --- | --- | --- |
| A100 | Ampere | 19.5 | 156 | 312 | Datasheet |
| A10G | Ampere | 35 | 35 | 70 | Datasheet |
| A6000 | Ampere | 38 | ? | ? | Datasheet |
| V100 | Volta | 14 | 112 | 28 | Datasheet |

口播演示过程：表里有 AWS、GCP、Azure、Lambda Labs、Paperspace、Jarvis Labs、Datacrunch，课程欢迎大家提交 pull request，比如补充 CoreWeave。他依次筛选：只看最新一代 GPU、只看 4 卡或 8 卡机器、只看 A100、再只看 80 GB 版本；然后按每 GPU 价格或总价排序；还可以比较各厂商提供多少 vCPU 和机器内存。

## 27. 每小时贵 ≠ 每次实验贵

![Expensive per-hour ≠ Expensive per-experiment：4xV100 72 小时 $1750；8xA100 8 小时 $250；下方为 CNN 图](slides/57_cost_transformers.webp)

把成本数据和基准数据结合起来，会发现**每小时贵的机器不一定每次实验贵**。

- **A Transformers experiment that takes 72 hours on 4xV100 (p3.8xlarge) will cost $1750 to run.**
- **But it will take only 8 hours and cost only $250 on 8xA100 (p4d.24xlarge)!**

右上图横轴 **Experiment length (hours)** 0 到 100，纵轴 **Cost ($)** 0 到 1000。**p4d.24xlarge** 在约 8 小时、约 $250 处；**p3.16xlarge** 在约 37 小时、约 $900 处；**p3.8xlarge** 在约 72 小时、约 $880 处。

口播：用 Lambda Labs 的基准数据，如果用每小时最便宜的 **4x V100** 机器跑一个需要 **72 小时**的 Transformer 实验，要花 **$1750**；而用 **8x A100** 机器只需要 **8 小时**，只花 **$250**。

![Expensive per-hour ≠ Expensive per-experiment：Similar story for CNN's，下方 CNN 散点图](slides/58_cost_lambda.webp)

文件名 `58_cost_lambda.jpg` 对应的画面是同一页加上第三条 **Similar story for CNN's.** 以及下方的 CNN 散点图。CNN 图上三个点：**p4d.24xlarge** 在约 18 小时、约 $570；**p3.16xlarge** 在约 36 小时、约 $890；**p3.8xlarge** 在约 72 小时、约 $880。

口播：CNN 也类似，只是没那么夸张，但 **8x A100 机器既最快又最便宜**。这有点反直觉。课件第 77 页写着：**On Lambda Labs cloud, story is similar；8xV100 takes 2x longer and is 2x more expensive (Transformers)；Similar story for CNN's.**

![MosaicML benchmarking ResNet-50：8xA100 比 8xV100 快 1.5 倍、便宜 15%](slides/59_mosaic_resnet.webp)

Sergey 又找了更多基准。MosaicML 在 AWS 上对 **ResNet-50** 做基准：

- **8xA100 is 1.5x faster and 15% cheaper than 8xV100**

| Recipe | Model | Cloud | Instance | Cost | Top-1 accuracy | Time | Scale Schedule Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MosaicML Baseline | ResNet-50 | Amazon Web Services | **p4d.24xlarge** | **$113.09** | **76.59%** | **3h 27m** | 1.00 |
| MosaicML Baseline | ResNet-50 | Amazon Web Services | **p3.16xlarge** | **$130.29** | **76.59%** | **5h 19m** | 1.00 |

链接 https://explorer.mosaicml.com

![MosaicML benchmarking GPT-2 (125M)：8xA100 比 8xV100 快约 2 倍、便宜 25%；比 8xT4 快约 3 倍、便宜 30%](slides/60_mosaic_gpt2.webp)

Transformer 实验用 **GPT-2 (125M)**：

- **8xA100 is ~2x faster and 25% cheaper than 8xV100**
- **And ~3x faster and 30% cheaper than 8xT4**

| Recipe | Model | Cloud | Instance | Cost | Perplexity | Time | Scale Schedule Ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 Methods | GPT-2 (125M) | Amazon Web Services | **p4d.24xlarge** | **$255.18** | **24.11** | **7h 47m** | 1.00 |
| 1 Methods | GPT-2 (125M) | Amazon Web Services | **p3.16xlarge** | **$337.17** | **24.11** | **13h 46m** | 1.00 |
| 1 Methods | GPT-2 (125M) | Amazon Web Services | **g4dn.metal** | **$352.18** | **24.11** | **1d 21h** | 1.00 |

口播：T4 是 Turing 一代的 GPU。

![Conclusions：用最贵的按小时 GPU（4x 或 8x A100）放在最便宜的云上；创业公司便宜得多](slides/61_conclusions_cost.webp)

- **Good heuristic: use the most expensive per-hour GPUs (4x or 8x A100's) in the least-expensive cloud**：**好的经验法则：在最便宜的云上，使用每小时最贵的 GPU（4 张或 8 张 A100）**。
- **The startups are much cheaper than the big boys**：**创业公司比大厂便宜得多**。

表格按 A100 筛选：

| Cloud | GPU Type | GPUs | GPU RAM | vCPUs | RAM | On-demand | Per-GPU | Spot | Name |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Lambda | A100 (40 GB) | 4 | 160 | 120 | 800 | 4.40 | **1.10** | | |
| Jarvislabs | A100 (40 GB) | 4 | 160 | 28 | 128 | 4.4 | **1.1** | 2.76 | |
| Jarvislabs | A100 (40 GB) | 8 | 320 | 56 | 256 | 8.8 | **1.1** | 5.52 | |
| Datacrunch | A100 (80 GB) | 4 | 320 | 88 | 480 | 9.00 | **2.25** | | 4A100.88V |
| Datacrunch | A100 (80 GB) | 8 | 640 | 176 | 960 | 18.00 | **2.25** | | 8A100.176V |
| Paperspace | A100 (40 GB) | 4 | 160 | 48 | 360 | 12.36 | **3.09** | | |
| Paperspace | A100 (40 GB) | 8 | 320 | 96 | 720 | 24.72 | **3.09** | | |
| Paperspace | A100 (80 GB) | 4 | 320 | 48 | 360 | 12.72 | **3.18** | | |
| Paperspace | A100 (80 GB) | 8 | 640 | 96 | 880 | 25.44 | **3.18** | | |
| Azure | A100 (80 GB) | 4 | 320 | 48 | 340 | 14.69 | **3.67** | 5.88 | NC96ads A100 v4 |
| GCP | A100 (40 GB) | 4 | 160 | 48 | 340 | 14.68 | **3.67** | 4.41 | a2-highgpu-4g |
| GCP | A100 (40 GB) | 8 | 320 | 96 | 680 | 29.36 | **3.67** | 8.81 | a2-highgpu-8g |
| GCP | A100 (40 GB) | 8 | 320 | 96 | 1152 | 32.77 | **4.10** | 9.83 | p4d.24xlarge |
| | A100 (80 GB) | 8 | 640 | 96 | 1000 | 37.18 | **4.64** | | ND96amsr A100 v4 |
| | A100 (80 GB) | 8 | 640 | 96 | 1152 | 40.97 | **5.12** | | p4de.24xlarge |

链接 https://fullstackdeeplearning.com/cloud-gpus/

口播：从这张表可以看出，**Lambda Labs 上每 GPU 每小时只要 1.10 美元**，而 GCP、Azure、AWS **至少 3.67 美元**左右。

## 28. 自建与预装机器，以及算力建议

如果不想用云，有两个选择：**自己组装**（Sergey 认为容易），或者**买预装机器**（肯定更容易）。课件列出：Build your own —— **Up to 4 Turing or 2 Ampere GPUs is easy**；Buy pre-built —— Lambda Labs、NVIDIA，以及 Supermicro、Cirrascale 等整机厂商。

![Building your own：128GB RAM、2x RTX 3090，约 $7000](slides/62_building_own.webp)

- **Decently quiet PC with 128GB RAM and 2x RTX 3090's: ~$7000**
  - **One day to build and set up**

照片里的机箱装着多张 **GEFORCE GTX** 显卡。口播：可以组装一台相当安静、内存很大的电脑，比如两张 3090 或 2080 Ti，**大约五千到八千美元**，花一天组装和配置，这也许是深度学习从业者的一种“成人礼”。如果超过四张 2000 系列（如 2080）或两张 3000 系列（如 3090），就会比较痛苦，因为功耗大、发热多，这时预装机器可能更好。

![Pre-built: Lambda Labs 工作站：2x RTX A5000，总价 $12,034.00](slides/63_prebuilt_workstation.webp)

预装工作站配置：**Ubuntu 20.04**、**Lambda Stack pre-installed**；**Threadripper Pro 3955WX**，**16 cores, 3.90 GHz**；**2x RTX A5000**，**NVLinked, 24 GB VRAM each**；**128 GB System memory**；**1 TB NVMe OS Drive**；**0 TB Extra storage**。总价 **$12,034.00**。

右侧可选配置及价格：2x RTX 3080 $4,197；2x RTX 3080 Ti $5,101；2x RTX 3090 $5,909；2x RTX A4000 $6,022；2x RTX A4500 with NVLink $12,112；2x RTX A5000 with NVLink $13,738；2x RTX A6000 with NVLink $16,683；2x RTX 3080 $12,762；2x RTX 3090 with NVLink $15,199；3x RTX A4000 $12,940；3x RTX A4500 with NVLink $14,447；3x RTX A5000 with NVLink $15,616；3x RTX A5500 with NVLink $19,221；3x RTX A6000 with NVLink $23,830；4x RTX A4000 $991（列表底部被截断）。

口播：这是一台 **12,000 美元**的机器，两张 **A5000**，每张 **24 GB** 显存，会非常快。

![Pre-built: Lambda Labs 服务器：8x NVIDIA RTX A6000，总价 $61,121.00](slides/64_prebuilt_server.webp)

预装服务器配置：**Ubuntu 20.04**、Lambda Stack pre-installed；**2x AMD EPYC 7513**，**32 cores, 2.60 GHz**；**8x NVIDIA RTX A6000**，**NVLinked, 48 GB VRAM per GPU**；**512 GB Memory**；**1.92 TB SSD (NVMe) OS Drive**；**0 TB Extra storage**。总价 **$61,121.00**。

右侧选项：4x NVIDIA RTX A4500 $38,290；8x NVIDIA RTX A4500 $39,240；4x NVIDIA RTX A5000 $34,650；8x NVIDIA RTX A5500 $42,960；4x NVIDIA RTX A5500 $28,210；8x NVIDIA RTX A6000 $16,080；4x NVIDIA RTX A6000 $23,120；**8x NVIDIA RTX A6000**（选中）；4x NVIDIA A40 $20,510；8x NVIDIA A40 $31,320；4x NVIDIA A30 $22,330。

口播：如果想要 8 张 GPU，这台会很吵，需要放在专门的机房（colo），Lambda Labs 也可以帮你托管在他们的 colo；**8 张 A6000 大约六万美元**，是非常快的服务器。Lambda Labs 还提供选择具体 GPU 的实用建议；另外有一篇 **Tim Dettmers** 的知名文章，现在稍微过时了（因为当时还没有 Ampere 卡），但仍然不错，他不仅讲 GPU，也讲 CPU 和内存。

![Recommendations：自己的 GPU 机器值得拥有，因为思维方式会从最小化成本转向最大化利用](slides/65_recommendations.webp)

屏幕上这一页显示：

- **Your own GPU machine is worth it just for the mindset shift of maximizing utility vs minimizing cost.**

课件上还有：

- **To scale out experiments, use the most expensive per-hour machines in the least expensive cloud.**
  - **TPUs are worth experimenting with for large-scale training**
- **Lambda Labs is a sponsor of the FSDL projects this year, and an excellent choice for both!**

口播：拥有自己的 GPU 机器很有用，它会让你的思维从“最小化云上运行成本”转变为“既然已经付了钱，就最大化利用它”。但要扩展实验，大概还是需要上云，并且**在最便宜的云上使用最贵的机器**。如果做大规模训练，TPU 值得尝试。Lambda Labs 是今年 FSDL 学生项目的赞助商，无论是自己买机器，还是作为 A100 最便宜的云，都是很好的选择。

## 29. 计算资源管理：手动、Slurm、Docker、Kubernetes

![Resource Management：每个实验需要机器+GPU、环境、数据；方案有手动、SLURM、Docker+Kubernetes、ML 专用软件](slides/66_resource_management.webp)

- **We want to launch an experiment or set of experiments**
- **Each experiment needs**
  - **Machine(s) + GPU(s)**
  - **Setup (Python+CUDA version, Python requirements)**：口播补充还有 NVIDIA 驱动。
  - **Data**
- **Solutions**
  - **Manual**
  - **SLURM**
  - **Docker + Kubernetes**
  - **Software specialized for ML use cases**（这一行左端被摄像头挡住）

![Manual：conda + pip-tools；conda activate myproject；python run_experiment.py --gpus=0,1,2](slides/67_manual.webp)

- **Follow best practices for specifying dependencies (e.g. conda + pip-tools)**
- **Log in to machine, launch experiment**

~~~bash
conda activate myproject
python run_experiment.py --gpus=0,1,2
~~~

口播：如果遵循前面讲的依赖管理最佳实践，你只需要登录机器、激活环境、启动实验，并说明需要多少 GPU。课件还写着 **This works just fine for one machine**。

![Slurm：BigScience 训练 176B 模型的作业脚本](slides/68_slurm.webp)

- **What if you have a cluster of machines?**
- **Slurm is an old-school solution to workload management that is still widely used**：**Slurm 是一种老派但仍被广泛使用的工作负载管理方案**。
- **A job defines necessary resources, gets queued**：**一个作业定义所需资源，然后进入队列**。
- **FSDL 🙂**

右侧是 BigScience 仓库中的 `tr11-176B-ml.slurm`。屏幕上能看到的高亮部分是 `nodes=24`、`ntasks-per-node=1`（注释 crucial - only 1 task per dist per node!）、`cpus-per-task=64`、`hint=nomultithread`、`gres=gpu:8`。脚本开头：

~~~bash
#!/bin/bash
#SBATCH --job-name=tr11-176B-ml
#SBATCH --partition=gpu_p5
#SBATCH --constraint=a100
#SBATCH --reservation=hug
#SBATCH --qos=qos_gpu-gc             # up to 100h
#SBATCH --nodes=24
#SBATCH --ntasks-per-node=1          # crucial - only 1 task per dist per node!
#SBATCH --cpus-per-task=64           # number of cores per tasks
#SBATCH --hint=nomultithread         # we get physical cores not logical
#SBATCH --gres=gpu:8                 # number of gpus
#SBATCH --time 100:00:00             # maximum execution time (HH:MM:SS)
#SBATCH --output=%x-%j.out           # output file name
#SBATCH --account=six@a100
~~~

链接 https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/tr11-176B-ml.slurm

口播：这是 BigScience 训练 GPT-3 规模语言模型的一个作业，他们有 **24 个节点，每个节点 64 个 CPU 和 8 张 GPU**，用 Slurm 在集群上启动。

![Docker：把整个依赖栈打包成比虚拟机更轻的包](slides/69_docker.webp)

- **Docker is a way to package up an entire dependency stack in a lighter-than-a-VM package**

图中对比：左边是多个 **App / Bins/Libs** 叠在 **Docker Engine、Host OS、Server** 上；右边 **Container** 里是多个 App 和 Bins/Libs。口播：还需要安装 **NVIDIA Docker** 才能使用 GPU，实验课里会用到 Docker，之后再详细讲。

![Kubernetes + Kubeflow：在集群上运行大量 Docker 容器；Kubeflow 管理 Notebook 和多步 ML 工作流](slides/70_kubernetes.webp)

- **Kubernetes is a way to run many Docker containers on top of a cluster**：**Kubernetes 是在集群上运行大量 Docker 容器的方式**。
- **Kubeflow is an open source project from Google**
- **Spawn and manage Jupyter notebooks, and manage multi-step ML workflows**

口播：Kubernetes 已经成为在集群上运行大量 Docker 容器最流行的方式，Kubeflow 是专门面向机器学习的项目。两者都源于 Google 的开源项目，但现在已不再由 Google 控制。Kubeflow 可以启动和管理 Jupyter Notebook，管理多步工作流，与 PyTorch、TensorFlow 对接，可以运行在 GCP、AWS、Azure 或自己的集群上。它可能有用，但**东西很多**；可能适合你，但**我们认为大概率不适合**。

## 30. 面向 ML 的托管方案：SageMaker、Anyscale、Grid.ai、Determined

口播：Slurm 和 Kubeflow 适合你**已经有一个运行中的集群**的情况，但集群一开始是怎么搭起来的？Sergey 说他尽量不提**不公开价格**的 SaaS：网站上写着“联系我们”或“联系我们获取演示”的，不适合 FSDL 社区。他们喜欢开源；如果不是开源，至少要**价格透明**。

![AWS SageMaker：AWS 的 ML 方案集合；Typical SageMaker workflow 五步](slides/71_sagemaker.webp)

- **Set of ML-focused solutions from AWS**
- **Notebooks are a key feature**
- **Could make sense to adopt if already using AWS for everything**

右侧 **Typical SageMaker workflow**：

1. **Label data**：Set up and manage labeling jobs for highly accurate training datasets within Amazon SageMaker, using active learning and human labeling.
2. **Build**：Connect to other AWS services and transform data in Amazon SageMaker notebooks.
3. **Train**：Use Amazon SageMaker's algorithms and frameworks, or bring your own, for distributed training.
4. **Tune**：Amazon SageMaker automatically tunes your model by adjusting multiple combinations of algorithm parameters.
5. **Deploy**：After training is completed, models can be deployed to Amazon SageMaker endpoints, for real-time predictions.

口播：SageMaker 覆盖从数据标注、启动 Notebook、训练、部署到监控的全部环节，Notebook 是核心范式，叫 **SageMaker Studio**。如果你已经在所有事情上都用 AWS，采用它完全合理；如果不是，它并没有好到值得专门采用，但如果是，绝对值得看看。

![AWS SageMaker for Training：PyTorch estimator，instance_type='ml.p4d.24xlarge'，instance_count=1](slides/72_sagemaker_training.webp)

- **But increasing support for PyTorch**

~~~python
[3]: from sagemaker.pytorch import PyTorch

     estimator = PyTorch(
         base_job_name="pytorch-smdataparallel-mnist",
         source_dir="code",
         entry_point="train_pytorch_smdataparallel_mnist.py",
         role=role,
         framework_version="1.11.0",
         py_version="py38",
         # For training with multinode distributed training, set this count. Example: 2
         instance_count=1,
         # For training with p3dn instance use - ml.p3dn.24xlarge, with p4dn instance use - ml.p
         instance_type="ml.p4d.24xlarge",
         sagemaker_session=sagemaker_session,
         # Training using SMDataParallel Distributed Training Framework
         distribution={"smdistributed": {"dataparallel": {"enabled": True}}},
         debugger_hook_config=False,
     )

[ ]: estimator.fit()
~~~

链接 https://sagemaker-examples.readthedocs.io/en/latest/training/distributed_training/pytorch/data_parallel/mnist/pytorch_sm_datap_mnist_demo.html

口播：SageMaker 有一些预置算法，而且相当老派，但也可以接入自己的算法，只是更复杂一些。一开始就要配置很多 **IAM 角色和安全组**之类的东西，如果你只是想训练一个模型，可能会不知所措。不过它对 PyTorch 的支持在增加。用 SageMaker 启动训练，要支付大约 **15% 到 20% 的加价**：有专门的 SageMaker 实例对应普通的 AWS GPU 实例，但更贵。它支持 **spot 实例**，这可能让它变得值得。

![Anyscale：一行代码启动集群；Ray Train 比 SageMaker 快，spot 实例支持更好](slides/73_anyscale.webp)

屏幕代码：

~~~python
trainer = Trainer(backend="torch", num_workers=100, use_gpu=True)
~~~

- **Ray Train is a new project from Ray**
  - **Faster than SageMaker**
  - **Intelligent spot instance support**

右侧图表标题 **Duration (mins)**，图例 **Run Code**、**Startup**，横轴 **Ray Train** 与 **SageMaker**，纵轴刻度 0、10、20、40、50。Ray Train 的柱子很矮，SageMaker 的柱子高得多。链接 https://docs.ray.io/en/latest/train/train.html

口播：**Anyscale** 来自 **Ray** 的开发者，Ray 是伯克利的开源项目。Ray Train 声称比 SageMaker 快，同样可以把训练扩展到多节点多 GPU，而且 **spot 实例支持更好**：训练中 spot 实例被回收时能智能恢复。Anyscale 的 SaaS 让配置算力非常简单，**一行代码就能启动任意规模的集群**，但这种易用性相对 AWS 有**明显的加价**。

![Grid.ai：From the makers of PyTorch Lightning；grid run 命令](slides/74_grid.webp)

屏幕上的命令：

~~~bash
(flash) ~ dcam git:(master) # grid run --g_instance_type 4_v100_16gb --g_gpus 2 --g_use_spot trai
n.py --dataset_cifar10 --lr 0.0002 --dataroot . --ngpu 2 --cuda
~~~

标语：**SEAMLESSLY TRAIN 100s OF MACHINE LEARNING MODELS ON THE CLOUD FROM YOUR LAPTOP**，**With zero code changes**。页面上还有 Estimated costs by run、Estimated costs、Runs、Active Sessions 等面板。链接 https://www.grid.ai

口播：如果有一个能在笔记本或本地机器上运行训练的 `main.py`，只要在前面加上 `grid run`，并指定实例类型、GPU 数量、是否用 spot 实例等，就能扩展到一组实例上。可以用他们的实例，也可以在底层用 AWS。它会展示你正在运行的所有实验。Sergey 说他不太确定 Grid.ai 的长期计划，因为 PyTorch Lightning 的开发者也在改名为 **Lightning.ai**，并且有自己的定价；但如果它继续存在，看起来是很酷的方案。

![Non-ML specific solutions：SPOTTY，Simplify training of deep learning models on AWS and GCP](slides/75_non_ml.webp)

- **You don't need SageMaker to provision training job compute on AWS**
- **Can write your own scripts, or use some libraries**

图中是 **SPOTTY**，说明 **Simplify training of deep learning models on AWS and GCP**，链接 lamb.com/spotty-cloud/spotty。口播：不需要 SageMaker 也能在 AWS 上配置算力，可以写自己的脚本、用 Kubernetes，或者用一些 spot 实例库，但**没有特别容易用、值得推荐的方案**。

![Determined.ai：开源方案，管理本地或云上的集群；被 HP 收购](slides/76_determined.webp)

- **Great open-source solution that lets you manage a cluster either on-prem or in the cloud**
- **Cluster management + distributed training + extra stuff**
- **Acquired by HP, but still in active development**

右侧架构图按 **Data Prep → Model development & training → Model Deployment** 划分，包含 TensorBoard、PyTorch、Keras、distributed training、experiment tracking、hyperparameter tuning 等模块，下方有训练曲线。口播：Determined.ai 是面向机器学习的开源方案，包括集群管理、分布式训练、**实验跟踪、超参数搜索**等很多额外功能。它也是伯克利出来的创业公司，被 HP 收购，但仍在积极开发。使用很容易：安装 Determined，把集群跑起来，也可以在 AWS 或 GCP 上启动。不过 Sergey 认为，**在很多云实例上启动训练的真正简单方案仍然不存在**，这是一个有改进空间的领域。实验管理和模型管理则不同，那里已经有很好的方案。

## 31. 实验管理：TensorBoard、MLflow、Weights & Biases

![Experiment Management：手工记录的实验表格](slides/77_experiment_management.webp)

- **Even running one experiment at a time, can lose track of which code, parameters, and dataset which trained model.**：**即使一次只跑一个实验，也可能搞不清是哪份代码、哪些参数和哪个数据集训练出了哪个模型。**
- **When running multiple experiments, problem is much worse.**：**同时跑多个实验时，问题会严重得多。**

右侧是一张手工维护的实验表格截图，链接 https://towardsdatascience.com/tracking-ml-experiments-using-mlflow-7910197d51bb 。口播：这时就得开始用电子表格记录所有跑过的实验和结果。

![Tensorboard：来自 Google，但不限于 TensorFlow；适合单个实验](slides/78_tensorboard.webp)

- **From Google, but not exclusive to Tensorflow**
- **A fine solution for single experiments**

截图里有 SCALARS 曲线、runs 列表，以及底部的实验列表（Name、Description、Start Time、Time、Relative）。口播：它提供一组页面，可以跟踪 loss，查看模型保存的位置。进入几十个实验的规模后，管理多个实验就会变得笨重。

![MLFlow tracking：开源的实验与模型管理方案；需要自己托管](slides/79_mlflow.webp)

- **Open-source solution for experiment and model management**
- **Need to host yourself**

截图是一次 grid search 的实验列表和指标图表。链接 https://towardsdatascience.com/tracking-ml-experiments-using-mlflow-7910197d51bb 。口播：MLflow 来自 **Databricks**，但不限于 Databricks；它不只做实验管理，也做模型打包等，实验管理部分很完善，但**需要自己托管**。

![Weights & Biases：非常流行、极易使用；公开项目免费托管](slides/80_wandb.webp)

- **Really popular, super easy-to-use solution**
- **Hosted free for public projects**

截图左侧是散点图和 parallel coordinates 图，右侧是实验列表。口播：它**对私有项目收费**。它会展示你跑过的所有实验，可以随意切片分析；对每个实验，不仅记录你 log 的 loss，还记录系统信息，比如 **GPU 利用率**，这很重要。使用时只需用实验配置初始化它，然后 log 任何你想记录的东西，包括图片。这些会在本周的 **Lab 4** 中看到。

![Weights & Biases Reports and Tables：分享项目结果；探索数据与预测](slides/81_wandb_reports.webp)

- **Share results of your project**
- **Explore data/predictions**

截图是两篇报告：**“Interactively Exploring Training Metrics of our Wildfire Smoke Detection Model”** 和 **“Visualising Model Predictions on Validation data with W&B Tables”**。口播：还可以托管报告；**Tables** 是较新的产品，可以用很酷的方式分析数据和预测。

口播补充：**Determined.ai** 也有实验跟踪方案，同样很好；还有 **Neptune**、**Comet** 等其他方案。

## 32. 超参数优化与 W&B Sweeps

![Hyperparameter Optimization：命令行传入学习率和层宽范围](slides/82_hpo.webp)

- **Useful to have software that helps you search over hyper parameter settings.**：**有能帮你搜索超参数设置的软件很有用。**
- **Could be as simple as being able to provide --lr=(0.0001, 0.1) --num_layers=[128, 256, 512] to training script**

口播：我们常常想以编程方式启动实验，这叫**超参数优化**。比如不想固定某个学习率，而是在 **0.0001 到 0.1** 之间搜索。更好的是智能地搜索：多个运行并行时，**表现不好的运行会被提前停止**，从而能搜索更大的超参数空间。

![W&B Sweeps：central sweep server 与 agent；YAML 配置 hyperband；并行坐标图](slides/83_sweeps.webp)

Weights & Biases 有一个非常实用、易用的方案，叫 **Sweeps**。左上图：中央 **central sweep server**，下面是 **agent 1、agent 2、agent 3**。

右侧 YAML：

~~~yaml
program: training/run_experiment.py
method: bayes
metric:
  goal: minimize
  name: val_cer
early_terminate:
  type: hyperband
  min_iter: 20
parameters:
  early_conv_dim:
    values: [32, 64]
  late_conv_dim:
    values: [64, 128]
  window_width:
    values: [18, 24, 30]
  window_stride:
~~~

下方是并行坐标图，各轴为 `window_stride`（刻度 4.0 到 8.0）、`window_width`（18 到 30）、**val_cer**（0.42 到 0.74）、**test_cer**（0.26 到 0.38），颜色对应 test_cer。

口播：在项目里加一个 YAML 文件，指定要搜索的参数和搜索方式；这里用的是 **Hyperband**，一种先进的超参数优化算法。然后在你控制的机器上启动 agent，agent 向 sweep 服务器请求一组参数，运行实验，汇报结果，再请求更多参数，如此反复。超参数搜索几乎是标配：SageMaker 有，Determined.ai 也有。Sergey 认为它是**训练框架的一部分**：已经在用 W&B 就用 Sweeps，已经在用 Determined 就用它的超参数搜索，不值得为此使用专门的软件。

## 33. 一体化方案与本讲收尾

![All-in-one Solutions：单一系统覆盖开发与扩展实验](slides/84_all_in_one.webp)

- **Single system for everything**
  - **development (hosted notebook)**
  - **scaling experiments to many machines (sometimes even provisioning)**

口播：最后是**一体化方案**，覆盖从数据、开发到部署的所有环节。开发通常是托管的 Notebook 界面；可以把训练实验扩展到多台机器，有时甚至替你配置算力；还能跟踪实验、给模型做版本管理、部署模型、监控性能、管理数据。

![Amazon SageMaker：Prepare → Build → Train & tune → Deploy & manage，底部 SageMaker Studio](slides/85_sagemaker_allinone.webp)

SageMaker 是这里的典型方案。图中四列：

- **Prepare**：SageMaker Ground Truth、SageMaker Data Wrangler、SageMaker Feature Store。
- **Build**：SageMaker Studio Notebooks、Built-in and Bring-your-own Algorithms、SageMaker Autopilot。
- **Train & tune**：SageMaker Experiments、Distributed Training Libraries、SageMaker Training Compiler、SageMaker Managed Spot Training。
- **Deploy & manage**：SageMaker Model Monitor、SageMaker Pipelines、SageMaker Edge Manager、SageMaker Model Dashboard。

底部：**SageMaker Studio — Integrated development environment (IDE) for ML**。

![gradient by Paperspace：Develop、Train、Deploy、Scale](slides/86_gradient.webp)

**Paperspace Gradient** 页面列出 Notebooks、Experiments、Datasets、Models、Inference，并展示 Develop（Local Jupyter Notebooks and Workflows，Run anywhere）、Train（Run single or multi-node distributed training jobs，Unlimited GPU compute）、Deploy（ML models, APIs）、Scale（Managed Compute，Auto-scaling、Monitoring、CB 标为 Beta，AutoML 标为 Coming soon）、Interface 与 CLI、GitHub。口播：看看这些功能：notebooks、experiments、datasets、models 和 inference。

![DOMINO：One place for your data science tools, apps, results, models, and knowledge.](slides/87_domino.webp)

**Domino Data Labs** 页面标语：**One place for your data science tools, apps, results, models, and knowledge.** 页面有 Workspaces、Projects、Provision compute 等区域。口播：可以配置算力、跟踪实验、通过 REST API 部署模型、监控 API 做出的预测、发布类似 Streamlit 的数据小应用，还可以监控花费，在一个地方看到所有项目。Domino 更多面向非深度学习的机器学习，但 Sergey 展示它是因为它很好地体现了一体化功能。

![These could be good! But let's wait to learn more about Data Management and Deployment in the weeks ahead.](slides/88_wait_data_deployment.webp)

这些一体化方案**可能很好**，但在决定深入使用其中某一个之前，**先等后面几周更多地了解数据管理和部署**。最后 Sergey 说：这就是开发基础设施与工具这一讲的全部内容，谢谢大家。

---

## 34. 工程经验

1. **把能固化的规范交给工具。** 代码风格规则、静态分析和类型检查应该配置进编辑器和 CI，而不是靠人每次记住。
2. **Notebook 用来探索，模块用来沉淀。** 在 VS Code 里用 notebook 做交互，把可复用代码写进模块再导入，配合 `%autoreload 2`，既保留快速反馈，又能版本管理、测试和调试。
3. **模块路径要显式加入。** 示例 notebook 用 `REPO_DIRNAME = os.path.abspath('..')` 把仓库根目录加入 `sys.path`，保证从 `notebooks/` 目录也能导入 `sample_package`。
4. **人写宽松约束，机器锁定精确版本。** `environment.yml` 管 Python/CUDA，`requirements/*.in` 写最少约束，pip-tools 解析并锁定兼容版本，再用 Makefile 一条命令更新；生产和开发依赖分开。
5. **默认选生态最强的框架。** 2022 年 PyTorch 在模型数量、论文和竞赛中占主导；Lightning 在其上提供结构化和多硬件运行。TensorFlow、JAX 在有明确理由时仍然合适。
6. **优先从预训练模型开始。** 用 Hugging Face、TIMM、PyTorch Hub 找架构和权重；跨框架迁移可以试 ONNX，但要预留处理边界情况的时间。
7. **先判断瓶颈在数据还是模型。** 数据和模型都放得进一张卡时做平凡并行；模型放得下但想用更大 batch 或加速时用 DDP；模型放不下时再考虑 ZeRO-3/FSDP、流水线并行或张量并行。
8. **多卡加速取决于互连。** 服务器卡数据并行接近线性加速；消费级卡缺少 NVLink 等快速互连，加速是次线性的。
9. **先试最省事的分布式方案。** Lightning 里 `strategy="ddp"` 就能用 DDP；`strategy="ddp_sharded"` 可以在不改模型代码的情况下尝试大幅省显存。
10. **分布式方案不是越复杂越好。** BLOOM 当时选了 3D 并行，但他们自己也说 ZeRO-3 后来进步很大，今天可能会只选 ZeRO-3。
11. **加速不只靠并行。** 混合精度、融合 kernel、稀疏注意力、Alibi + 序列长度 warmup、图像尺寸 warmup、FFCV 数据加载等都能降低达到同样质量的训练时间和成本。
12. **按每次实验的成本选机器，而不是按每小时价格。** 8x A100 每小时更贵，但 Transformer 实验从 72 小时、$1750 降到 8 小时、$250。
13. **在最便宜的云上用每小时最贵的 GPU。** 创业云的 A100 每 GPU 每小时约 $1.10，大厂至少约 $3.67。
14. **自有机器改变心态。** 买了机器之后，关注点会从省钱变成把已付出的成本用足；扩展实验再上云。
15. **单机手动启动即可，集群才需要调度。** 依赖管理做好后，单机只需激活环境并启动；多机集群用 Slurm 或 Kubernetes，但它们不会替你把集群搭起来。
16. **优先开源或价格透明的服务。** 托管训练服务可能比基础云实例贵 15%–20%，要用它的便利功能和 spot 支持来衡量是否值得。
17. **从一开始就记录实验。** 用 W&B、MLflow 等记录代码、参数、数据和指标，同时记录 GPU 利用率；超参数搜索直接用已有实验平台自带的功能。
18. **一体化平台先别急着绑定。** 在了解数据管理和部署需求之前，不要急着把整个流程押在某一个一体化平台上。

---

## 35. 数字核对与口播勘误

| 项目 | 屏幕 / 课件 | 口播或字幕 | 采用 |
| --- | --- | --- | --- |
| 竞赛获胜者使用 PyTorch | 左下角被摄像头挡住，可见 “21 ML competition winners used Pytorch”；课件为 **77% of 2021** ML competition winners used Pytorch | 脸挡住了统计，大约 **75%** 的 ML 竞赛获胜者在 **2022** 年使用 PyTorch | 以课件 **77% of 2021** 为准，并记录口播说法 |
| 论文中 PyTorch 占比 | 曲线 2020–2021 略高于 75% | about 75 plus percent | 一致 |
| Hugging Face 模型数 | PyTorch Only 柱高于 15000、低于 20000 | a lot of models just for PyTorch | 按图 |
| 消费级卡加速 | Titan V：**1.00、1.62、3.25、5.18**；文字 2-3x for 4 GPUs | 4 张约 3 倍，8 张约 5 倍 | 按屏幕数字 |
| ZeRO 基线显存 | **120GB** | **129 gigabytes** | 以屏幕 **120GB** 为准 |
| ZeRO 各阶段 | 31.4GB、16.6GB、1.9GB；ZeRO-3: 10x reduction | 数量级降低，batch size 可大 10 倍 | 按屏幕 |
| AIME 数据量 | **1.4M images** | 字幕 “1.4 images” | 以屏幕 **1.4M** 为准 |
| AIME 4x V100 fp16 | **4,5 minutes**（原文如此，逗号作小数点） | — | 照录，即 4.5 分钟 |
| Transformer 成本 | 4xV100 72 小时 **$1750**；8xA100 **8 小时、$250** | 与屏幕一致 | 按屏幕 |
| Lambda 每 GPU 价格 | Lambda **1.10**；大厂 **3.67** 起 | one dollar and 10 cents；at least 3.67 | 一致 |
| 自建机器价格 | **~$7000**，128GB RAM，2x RTX 3090 | five to eight thousand dollars | 以屏幕约 $7000 为准，口播范围一并记录 |
| 预装工作站 | **$12,034.00**，2x RTX A5000 | 12,000 美元，两张 A5000，各 24 GB | 一致 |
| 预装服务器 | **$61,121.00**，8x NVIDIA RTX A6000 | 大约六万美元，8 张 A6000 | 以屏幕 $61,121 为准 |
| Slurm 作业 | nodes=24，cpus-per-task=64，gres=gpu:8 | 24 个节点，每节点 64 CPU、8 GPU | 一致 |
| SageMaker 加价 | 讲的是口播中的比例 | 约 15% 到 20% | 按口播 |
| 分布式小结第三条 | 视频画面只显示前两条；课件有 If model still doesn't fit, try ZeRO-3 / Fully-Sharded Data Parallel | 口播提到 ZeRO-3 / Fully Sharded Data Parallel | 补上课件第三条 |
| GPU 对比 A6000 Tensor TFlops | **?** | — | 照录 |
| 字幕专名 | — | “lame the labs”“lameda labs”为 Lambda Labs；“horivon”“horowat”为 Horovod；“jacks”为 JAX；“onyx”为 ONNX；“tim”为 TIMM | 按屏幕拼写 |

## 36. 本讲关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本讲视频 | https://www.youtube.com/watch?v=BPYOsDCZbno |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| 课程页 | https://fullstackdeeplearning.com/course/2022/lecture-2-development-infrastructure-and-tooling/ |
| 课件 | https://fsdl.me/2022-lecture-02-slides |
| sample-repo | https://github.com/full-stack-deep-learning/sample-repo |
| conda + pip-tools | https://github.com/full-stack-deep-learning/conda-piptools |
| Labs 1–3 | https://fullstackdeeplearning.com/course/2022/labs-1-3-cnns-transformers-pytorch-lightning/ |
| Notebook 问题文章 | https://towardsdatascience.com/5-reasons-why-jupyter-notebooks-suck-4dc201e27086 |
| nbdev | https://nbdev.fast.ai |
| Streamlit | https://streamlit.io |
| fastai 文档 | https://docs.fast.ai |
| 云 GPU 对比 | https://fullstackdeeplearning.com/cloud-gpus/ |
| Lambda GPU 基准 | https://lambdalabs.com/gpu-benchmarks |
| AIME 基准 | https://www.aime.info/en/blog/deep-learning-gpu-benchmarks-2021/ |
| MosaicML Explorer | https://explorer.mosaicml.com |
| FFCV | https://ffcv.io |
| ZeRO 论文 | https://arxiv.org/pdf/1910.02054.pdf |
| DeepSpeed ZeRO 博客 | https://www.microsoft.com/en-us/research/blog/zero-deepspeed-new-system-optimizations-enable-training-models-with-over-100-billion-parameters/ |
| BLOOM Megatron-DeepSpeed | https://huggingface.co/blog/bloom-megatron-deepspeed |
| BigScience Slurm 脚本 | https://github.com/bigscience-workshop/bigscience/blob/master/train/tr11-176B-ml/tr11-176B-ml.slurm |

## 37. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场，标题页 |
| 00:13 | 机器学习开发的梦想与现实，数据 / 开发 / 部署 |
| 01:20 | 基础设施全景，本讲聚焦开发 |
| 01:39 | 软件工程：编程语言 Python |
| 02:05 | 编辑器，推荐 VS Code |
| 02:54 | Linter 与类型提示 |
| 03:52 | Jupyter Notebook 的优点 |
| 04:27 | Notebook 的问题 |
| 05:18 | nbdev |
| 05:35 | FSDL 推荐：VS Code notebook + 模块，调试演示 |
| 06:35 | Streamlit |
| 07:09 | Python 环境管理 |
| 08:39 | Labs 1–3 |
| 09:02 | 为什么需要框架 |
| 10:01 | 选哪个框架，PyTorch 的统治地位 |
| 11:25 | TensorFlow 的优点 |
| 11:44 | PyTorch 细节 |
| 12:16 | PyTorch Lightning |
| 12:58 | fastai |
| 13:41 | TensorFlow |
| 14:01 | JAX |
| 14:47 | 模型库：PyTorch Hub |
| 15:18 | ONNX |
| 16:03 | Hugging Face |
| 16:42 | TIMM |
| 16:52 | 分布式训练场景与平凡并行 |
| 17:50 | 数据并行、互连与加速比 |
| 19:27 | DDP、Horovod 与 Lightning |
| 20:13 | 分片数据并行与 ZeRO |
| 22:44 | ZeRO-3 动画 |
| 23:36 | ZeRO-3 的实现 |
| 24:10 | ZeRO-Offload |
| 24:39 | 流水线模型并行 |
| 25:24 | 张量并行 |
| 25:46 | BLOOM 3D 并行 |
| 26:28 | 分布式训练小结 |
| 26:46 | 其他加速手段 |
| 27:06 | MosaicML Composer 与 Explorer |
| 28:08 | FFCV |
| 28:32 | 算力增长与 GPU 基础 |
| 29:35 | GPU 对比表 |
| 30:42 | Lambda 与 AIME 基准 |
| 32:04 | 云厂商 |
| 32:31 | TPU |
| 33:13 | 云 GPU 价格对比演示 |
| 34:31 | 每小时贵不等于每次实验贵 |
| 35:26 | MosaicML 基准 |
| 36:06 | 成本结论 |
| 36:41 | 自建与预装机器 |
| 38:20 | 算力建议 |
| 39:09 | 计算资源管理：手动、Slurm |
| 40:31 | Docker、Kubernetes 与 Kubeflow |
| 41:39 | SageMaker |
| 43:30 | Anyscale |
| 44:19 | Grid.ai |
| 45:17 | 非 ML 专用方案 |
| 45:43 | Determined.ai |
| 46:35 | 实验管理：TensorBoard、MLflow、W&B |
| 48:33 | 超参数优化与 Sweeps |
| 50:22 | 一体化方案 |
| 51:34 | 等待后续的数据管理与部署课程，结束 |
