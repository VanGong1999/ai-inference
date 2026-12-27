# FSDL 2022｜Lab Intro and Overview（Lab 00：The 🥞 Full Stack 🥞 of the Text Recognizer Application）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 FSDL 2022 播放列表第 2 集（实验课导览）的全部内容：如何从 **GitHub 实验仓库** 用 **Open in Colab** 打开 notebook、**Jupyter / Colab** 的基本操作，以及贯穿整门实验课的 **Text Recognizer（手写段落 OCR）** 应用的 **全栈架构**——**Gradio** 前端、**AWS Lambda + Docker** 后端、**Gantry** 监控与用户反馈、**GPU / PyTorch / PyTorch Lightning** 训练、**Weights & Biases** 实验与制品追踪、**TorchScript** 生产制品与血缘（lineage）。重点已用 **加粗** 标出。
>
> 关键画面（GitHub README、Colab notebook、Gradio 演示、后端请求代码、Miro 架构图、nvidia-smi、PyTorch 代码、W&B 实验页 / 仪表盘 / 制品页）已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab Intro and Overview (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=hltjXcaxExY |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（**第 2** 集） |
| 时长 | **13:17**（797 秒） |
| 上传日期 | **2022-08-11** |
| 频道 | **The Full Stack** |
| 讲者 | 课程讲师 **Charles Frye**（片中未口头自我介绍；W&B 仪表盘作者栏显示 **Charles Frye**，仓库最近提交作者为 **charlesfrye**） |
| 源视频分辨率 | **1920×1080**（30 fps）；截图为完整原始画面，统一 **1920×1080**，右下角讲者圆形摄像头保留 |
| 配套 notebook | Lab 00 - Overview.ipynb（仓库 `overview.ipynb`） |
| Colab | https://fsdl.me/lab00-colab |
| 实验仓库 | https://fsdl.me/2022-repo-labs |
| 本地安装说明 | http://fsdl.me/2022-local-setup |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Accessing the labs |
| 00:56 | Jupyter notebooks on Colab |
| 02:31 | Using the Text Recognizer |
| 03:44 | Model backend |
| 06:02 | Application architecture |
| 07:14 | Model training infrastructure |
| 10:18 | Experiment tracking and artifact management |
| 12:48 | Conclusion and next steps |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、代码与界面文字以**屏幕为准**；自动字幕的听写误差见文末「数字核对与口播勘误」。讲者说明 notebook 里的文字比他口头讲的更详细，并推荐大家自己通读 notebook 与其中链接，因此本笔记在口播之外，也把**屏幕上出现的 notebook 正文、代码与界面数字**一并整理进来。

**画面说明**：截图均为源视频 **1920×1080 完整画面**，不做裁切，右下角讲者摄像头保留。

---

## 目录

1. [开场：实验课部分要做什么](#1-开场实验课部分要做什么)
2. [从 GitHub 仓库进入实验：README 与 Open in Colab](#2-从-github-仓库进入实验readme-与-open-in-colab)
3. [在 Colab 上使用 Jupyter notebook](#3-在-colab-上使用-jupyter-notebook)
4. [使用 Text Recognizer：Gradio 前端演示](#4-使用-text-recognizergradio-前端演示)
5. [前端与后端：用 Python 直接请求模型后端](#5-前端与后端用-python-直接请求模型后端)
6. [应用架构图：Miro 交互图中的线上服务部分](#6-应用架构图miro-交互图中的线上服务部分)
7. [模型训练基础设施：GPU、Python、PyTorch 与 PyTorch Lightning](#7-模型训练基础设施gpupythonpytorch-与-pytorch-lightning)
8. [实验追踪与制品管理：Weights & Biases](#8-实验追踪与制品管理weights--biases)
9. [从训练交接给生产：checkpoint、TorchScript 与制品血缘](#9-从训练交接给生产checkpointtorchscript-与制品血缘)
10. [总结与后续实验](#10-总结与后续实验)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)
13. [本集关键链接速查](#13-本集关键链接速查)
14. [附录：本集时间线](#14-附录本集时间线)

---

## 1. 开场：实验课部分要做什么

![00:10 开场：讲者在终端风格背景前介绍实验课部分](slides/01_intro_speaker.webp)

讲者开场：“欢迎来到 **Full Stack Deep Learning 2022** 课程的**实验课（lab）部分**。”本视频会做三件事：

- **从高层次过一遍**后续实验中要一步步构建的 **Text Recognizer（文本识别器）应用**；
- 演示如何在 **Google Colab** 上**开始做实验**；
- 让大家熟悉实验课全程使用的 **Jupyter notebook** 格式。

---

## 2. 从 GitHub 仓库进入实验：README 与 Open in Colab

![00:28 GitHub 仓库 full-stack-deep-learning/fsdl-text-recognizer-2022-labs 的文件列表](slides/02_github_repo.webp)

讲者从**实验课的 GitHub 仓库**开始，链接在视频描述里。**所有实验材料都保存在这个仓库**。屏幕上的仓库是：

- 仓库名：**full-stack-deep-learning / fsdl-text-recognizer-2022-labs**，标记 **Public**；
- 顶部计数：**Watch 2**、**Fork 8**、**Star 37**；
- 目录：`.github`、`data/raw`、`lab01`、`lab02`、`lab03`、`requirements`、`setup`；
- 文件：`.flake8`、`.gitignore`、`LICENSE.txt`、`Makefile`、`environment.yml`、`overview.ipynb`（另有被截断的 `pyproject.toml`）；
- 最近一次提交：**charlesfrye updates pre-labs, speeds up colab install**（**0d7e713**，**2 days ago**，**35 commits**）；
- 右侧 About：**Complete deep learning project developed in Full Stack Deep Learning 2022 edition. Generated automatically from https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022**；链接 **fullstackdeeplearning.com/course**；标签 **machine learning**、**deep-neural-networks**、**mlops**；**37 stars**、**2 watching**、**8 forks**；
- Languages：**Jupyter Notebook 77.6%**、**Makefile 0.3%**。

![00:50 README：技术栈列表、Open in Colab 徽章与各实验 notebook 表格](slides/03_readme_colab_badges.webp)

往下滚到 **README**：

- **Welcome!** “As part of Full Stack Deep Learning 2022, we will incrementally develop a complete deep learning codebase to create and deploy a model that understands the content of **hand-written paragraphs**.”（在 FSDL 2022 中，我们会逐步开发一个完整的深度学习代码库，创建并部署一个能理解**手写段落**内容的模型。）
- “For an overview of the Text Recognizer application architecture, click the badge below to open an interactive Jupyter notebook on Google Colab.” 下面是一个 **Open in Colab** 徽章。
- 技术栈列表（README 原文要点）：
  - 使用现代技术栈 **PyTorch** 和 **PyTorch Lightning**；
  - 使用当今深度学习的主力模型：**CNNs** 和 **Transformers**；
  - 用他们认为这项工作最好的工具管理实验：**Weights & Biases**；
  - 用 **pre-commit** 和 **GitHub Actions** 为代码库搭建质量保证与持续集成系统；
  - 把预测系统封装成 **REST API**，并以 **Docker 容器**部署到 **AWS Lambda**；
  - 用 **Python** 的 **Gradio** 给预测系统套一个前端；
  - 用 **Gantry** 建立监控，在模型可能出问题时告警。
- 表格标题：**Click the badges below to access individual lab notebooks on Colab**。屏幕上可见：

| Notebook | Link |
| --- | --- |
| **Lab 00: Overview** | Open in Colab |
| **Lab 01: Deep Neural Networks in PyTorch** | Open in Colab |
| **Lab 02a: PyTorch Lightning** | Open in Colab |
| **Lab 02b: Training a CNN on Synthetic Handwriting Data** | Open in Colab |

讲者说明：README 里这些写着 **Open in Colab** 的徽章，就是开始做实验时要点的东西。他点击**第一个实验**的徽章——这个实验只是对**将要构建的应用架构做概览**。

---

## 3. 在 Colab 上使用 Jupyter notebook

![01:00 Colab 中打开的 Lab 00 - Overview.ipynb：标题、课程目标与嵌入应用的 IFrame 代码](slides/04_colab_lab00_title.webp)

点击后进入由 **Google 托管的 Jupyter notebook 环境**。讲者强调：

- Colab **完全免费**，**只需要一个 Google 账号**；如果没有，可能会被要求登录或创建 Google 账号；
- 完成后，你就拥有一个**能替你运行 Python 的 Jupyter notebook**。

屏幕上的 notebook 标题：**Lab 00: The 🥞 Full Stack 🥞 of the Text Recognizer Application**。开头文字：

> In the course of these labs, you will build an optical character recognition (OCR) application that is powered by a neural network: the "**FSDL Text Recognizer**".
>
> We use this application to
> - demonstrate **general principles** for engineering an ML-powered application,
> - provide a "**worked example**" that includes all of the juicy details, and
> - introduce you to tools, libraries, and practices that we consider **best-in-class or best for independent ML engineers working across the full stack**.
>
> You can try it out inside this notebook below, or you can simply navigate to the `app_url` in your browser.

也就是说，这门实验课要构建一个由神经网络驱动的 **OCR（光学字符识别）应用**，用它来：① 展示构建 ML 应用的**通用工程原则**；② 提供一个包含全部细节的**完整范例**；③ 介绍他们认为**对独立的全栈 ML 工程师而言一流或最合适**的工具、库与实践。

第一个代码单元：

```python
from IPython.display import IFrame

app_url = "https://fsdl-text-recognizer.ngrok.io/"

IFrame(app_url, width=1024, height=896)
```

讲者演示运行代码：点击该单元，然后按单元左侧的**播放按钮**，或按 **Shift+Enter**。等它连接一会儿后，代码执行，把**应用拉进来并显示在 notebook 内部**。

![01:50 运行后 notebook 中嵌入的 Text Recognizer 界面](slides/05_embedded_text_recognizer.webp)

随后讲者用**方向键上下移动**，演示**高亮框在 notebook 的不同单元之间移动**。他解释 Jupyter notebook 的结构：

- notebook 由**混合的不同单元**组成；
- 每个单元要么是 **Markdown 单元**，里面有文本（自动字幕误写成 “paxton media”，应为 text / media）用来**说明代码在做什么**；要么就是**纯代码**；
- 单元**下方可以看到输出**。

刚才这个单元**引入了 IFrame 类**，并用它把要构建的应用——它的网页——**直接嵌入 notebook**。

讲者总结 notebook 的价值：

- notebook 非常适合把**说明、代码以及由代码构建的交互组件**混合在一起；
- 它非常适合这类**教学场景**，也能做成**很棒的文档**；
- **有些人甚至完全在 notebook 里做开发**，以便随时拥有这种丰富的交互体验。

---

## 4. 使用 Text Recognizer：Gradio 前端演示

![02:55 独立网页上的 Text Recognizer：提交示例手写段落后的识别结果，其中 standard 被识别成 standerd](slides/06_gradio_prediction_error.webp)

notebook 里嵌入应用是用 iframe，但为了强调“**我们在构建一个 Web 应用**”，讲者**打开应用链接**，进入独立网页（地址栏 **fsdl-text-recognizer/gradio.io**）。“这就是我们要构建的网页，一个长这样的网页。”

界面要素：

- 标题 **Text Recognizer**，说明文字 “**Provide an image of handwritten text and get back out a string**”（提供一张手写文字图片，返回一个字符串）；
- **左侧**是放置图片的区域：**Drop Image Here - or - Click to Upload**，下方有 **Clear** 和 **Submit**；
- 左下 **Examples** 提供 **4 张**示例缩略图；
- **右侧**是 **output** 输出框，下面有三个反馈按钮：**Flag as incorrect**、**Flag as offensive**、**Flag as other**；
- 下方说明：
  - **Full-Paragraph Optical Character Recognition**；
  - “For more on how this application works, check out the GitHub repo.”；
  - **Flagging**：“If the model outputs in the top-right are wrong in some way, let us know by clicking the ‘flagging’ buttons underneath.” “We'll analyze the results with **Gantry** and use them to improve the model!”
- 页脚：**view api · built with gradio**。

演示过程：

1. 讲者从下方示例图里**选一张**并点击 **Submit**，“等一会儿，让我们的张量流动起来（**wait a bit for our tensors to flow**）”，得到输出。
2. 他读左侧手写内容：“We believe that a comprehensive medical service, free to the patient at the point of need and with one standard for all sick people, etc.”
3. 再看输出。这是文本识别系统返回的一个 **Python 字符串**，屏幕上显示为：

```text
We believe that a comprehensive medical service, free to the patient
at the point of need and with one standerd for all sick
people, is good and attainable. "We remain for it. But the Tories
never were." Interrupted by angry Tories, Mr. Brown retorted:
"The jackals bay when there is nothing better they can do."
```

4. 讲者指出：“**there is an e there**”（那里多了一个 / 写成了 e）——即 **standard** 被识别成了 **standerd**。所以**模型并不完美，会犯一些错误**，但**对这个输入来说做得还不错**。
5. 下面还有其他样例；如果愿意，也可以**上传自己的输入**，或**编辑现有输入**。

![03:28 用 Gradio 图片编辑器裁剪输入，只保留含出错位置的上半部分](slides/07_crop_input_editor.webp)

讲者接着问：“如果我们**放大（裁剪）之前出错的那一段**会怎样？”他用图片右上角的编辑工具，把图片裁成只剩上面两行左右。

![03:36 裁剪后重新提交：输出只剩两行，standard 拼写正确](slides/08_cropped_prediction.webp)

重新提交后，输出变为：

```text
We believe that a comprehensive medical service, free to the patient
at the point of need and with one standard for all sick
```

讲者：“看起来**错误消失了**。这里存在某种**上下文的影响**，导致网络在那里出错。”

他由此得出一个观点：**带有嵌入模型的交互式应用，即使在模型开发阶段也很有帮助**——因为可以像这样通过修改输入、观察输出变化来理解模型的行为。

---

## 5. 前端与后端：用 Python 直接请求模型后端

![03:52 Frontend and Backend 小节：Gradio 前端、Gantry 反馈、JSON API 分隔的 AWS Lambda + Docker 后端](slides/09_frontend_backend_text.webp)

回到 Jupyter notebook 继续往下，看这个应用是怎么构建的。讲者提醒：

- notebook 里有**大量文字**，对他在视频中高层次讲的内容做了**更详细**的说明，并讨论了构建这个应用的**其他可选方案**；
- 他**只讲重点**，并**强烈建议大家自己去看 notebook、通读文字、查看其中的一些链接**。

屏幕上此段有三支红色箭头，指向三个段落。

**前端（Frontend）**：刚才看到的是应用的**前端**，即**面向用户的组件**。notebook 原文要点：

- 前端 Web 开发通常用 **JavaScript**；而**大多数 ML 用 Python**，所以这里改用 Python 库 **Gradio** 来构建前端。
- 小字备注：另一个很好的纯 Python Web 开发选择可能是 **Streamlit**，或者在不久的将来，围绕 **PyScript** 构建的工具。
- 讲者补充原因：全部用 Python 构建，是为了**尽可能简单**，让**一个人就能构建整个应用，并自己理解整个应用**。
- 注意“**flag**”模型输出的选项。这些**用户反馈会发送到 Gantry**，在那里可以**监控模型表现、生成告警、做探索性数据分析（EDA）**。

**后端（Backend）**：

- 讲者：前端**不是全部**，前端只是渲染出来给人们看、让人们与应用交互的东西。**模型不必和前端在同一个地方**——那个**接收图片、吐出文本**的机器学习算法 / 模型，不必与前端同处一地。
- notebook：读取图片并产生文本的模型**不在前端所在的地方运行**。**模型就是应用的“后端”**。两者通过一个 **JSON API** 分隔。
- 模型以 **serverless（无服务器）** 方式部署到 **Amazon Web Services**，使用 **AWS Lambda**，后者运行一个包裹模型的 **Docker 容器**。
- 小字备注：Docker 是虚拟化 / 容器化的首选工具。容器化应用变复杂后，**容器编排（container orchestration）**变得重要；编排 Docker 容器的主流工具是 **Kubernetes（k8s）**。对云基础设施不熟悉的人，应使用云厂商的托管 k8s 服务，例如 **AWS EKS** 或 **Google Kubernetes Engine**。
- 容器镜像存放在 **Elastic Container Registry（ECR）**中，它相当于 **AWS 上的“Docker 版 GitHub”**。
- 选择 serverless 使得模型可以**轻松扩展多个数量级**；选择容器化则**减少模型从开发迁移到生产时的摩擦和错误**。
- 小字备注：同样的事也可以在其他云上完成，例如 **Google Cloud Platform** 或 **Microsoft Azure**，它们分别通过 **Google Cloud Functions** 和 **Azure Functions** 提供 serverless 部署。
- 讲者：我们把后端放在 **AWS Lambda**，这是构建 serverless 应用的工具；**它意味着什么、为什么为机器学习模型选择它**，后面会详细讲。

**前后端相互独立**：

- 讲者：前后端区分中**最重要的一点**是——**前端和后端彼此独立**。所以，虽然我们做了一个刚才那样的 Python 前端，**并不意味着只能在那个场景下使用模型**。
- notebook：“The backend operates completely independently of the frontend, which means it can be used in multiple contexts.” 下面运行单元，**直接向后端的模型发送一个查询**。

![05:28 后端请求代码单元与打印出的预测文本](slides/10_backend_request_code_output.webp)

请求后端的代码（屏幕与 notebook 一致）：

```python
import json  # JavaScript Object Notation is the lingua franca of the web

from IPython.display import Image
import requests  # requests is the preferred library for web requests in Python

lambda_url = "https://3akxma777p53w57mmdika3sflu0fvazm.lambda-url.us-west-1.on.aws/"
image_url = "https://fsdl-public-assets.s3-us-west-2.amazonaws.com/paragraphs/a01-077.png"

headers = {"Content-type": "application/json"}  # headers ensure our request is handled correctly
payload = json.dumps({"image_url": image_url})  # the request content is a string representation of JSON data

if "pred" not in locals():  # a poor man's cache: if we've defined the variable pred, skip the request
  response = requests.post(  # we POST the image to the URL, expecting a prediction as a response
      lambda_url, data=payload, headers=headers)
  pred = response.json()["pred"]  # the response is also json

print(pred)

Image(url=image_url, width=512)
```

代码注释逐条解释：

- `json`：JavaScript Object Notation 是 **Web 的通用语言（lingua franca）**；
- `requests`：Python 中做 Web 请求的首选库；
- **headers** 确保请求被正确处理；
- **payload** 是 JSON 数据的字符串表示，即请求内容；
- `if "pred" not in locals()`：一个“**穷人的缓存**”——如果变量 `pred` 已经定义过，就**跳过请求**；
- 用 **POST** 把请求发到 Lambda URL，期望得到预测作为响应；**响应也是 JSON**，取其中的 `["pred"]`。

讲者：这个单元**向后端模型快速 ping 一下**，（通过 URL）**发送一张图片**，然后**等待返回预测文本**。这里用了一些**为 Web 服务设计的 Python 库**，细节可以看代码里的注释。**我们发送一个图片 URL，取回图片中的文本。**

![05:34 后端返回的预测字符串与对应的手写图片 a01-077.png](slides/11_backend_prediction_and_image.webp)

打印出的预测（屏幕原文）：

```text
And, since this is election year in West
Germany, Dr. Adenauer is in a tough
spot. Joyce Egginton cables: President
Kennedy at his Washington Press con-
ference admitted he did not know
whether America was lagging behind
Russia in missile power. He said he
was waiting for his senior military
aides to come up with the answer on
February 20.
```

下方显示输入的手写图片（德式手写体的信件段落）。讲者读道：“And, since this is election year in West Germany, Dr. Adenauer is in a tough spot. Joyce Egginton cables”，并说**上面的 Python 字符串就是这么写的**，所以**模型正确地识别出了文本**。

讲者总结：我们拿到了这个**原始字符串**，可以用 **Python 代码**与它交互，所以可以把它**放到别处**：也可以从**命令行**交互，或者用 **JavaScript** 做前端。于是我们有了**两个相互分离的部分**。

---

## 6. 应用架构图：Miro 交互图中的线上服务部分

notebook 的 **Application Diagram** 小节写道：“We're only halfway through describing how the Text Recognizer works and it's already getting hard to hold the whole thing in-memory.”（描述 Text Recognizer 工作方式才到一半，就已经很难把整体记在脑子里了。）运行下面的单元，显示一张涵盖**创建和运行 Text Recognizer 全过程——从训练到反馈收集**的图。

```python
diagram_url = "https://miro.com/app/live-embed/uXjVOrOHcOg=/?moveToViewport=-1210,-1439,2575,1999"

IFrame(diagram_url, width=1024, height=512)
```

![06:16 Miro 架构图全览（17%）：Experiment Tracking、GPU Cloud、Monitoring、Model Serving](slides/12_miro_diagram_overview.webp)

讲者：为了看这些部分如何组合、如何与应用其余部分关联，我们调出一张图。这是用 **Miro** 构建的**交互式图表**，Miro 是一个很好的可视化工具，能清楚地展示各部分如何组合。它**嵌入在这个 Jupyter notebook 里**，**甚至不用跳到另一个网页**。

全览图的四个大区块：**Experiment Tracking**（左上，含 **W&B**）、**GPU Cloud**（左下，标有 **Lambda**）、**Monitoring**（右上，**Gantry**）、**Model Serving**（右下，**AWS**）。当前缩放 **17%**。

![06:22 Miro 放大到 58%：User Session、Gantry 中的 User Feedback 与 Model Behavior、左侧 Generic Developer Infra 的 Model Deployment](slides/13_miro_user_frontend_gantry.webp)

讲者**从 User Session 开始**：这是**与模型交互的人**。图上有一支粉色箭头从左侧指向 **User Session**。User Session 与**用 Python 和 Gradio 库构建的前端服务器（Frontend Server）**通信。

![06:46 Miro 58%：Frontend Server、AWS 中的 Container Registry 与 Serverless Prediction Backend、Gantry 的 User Feedback 与 Model Behavior，左侧 Generic Developer Infra 下的 Model Deployment](slides/14_miro_aws_serving.webp)

讲者继续讲解：

- 前端服务器做几件事：把请求**发送给在 AWS Lambda 上做预测的后端**；
- 大家可能注意到了那些 **flag 按钮**，它们让用户**对模型表现给出反馈**；我们会用一个叫 **Gantry** 的工具**接收这些反馈、分析它，并用它来改进模型**。图中 Gantry 云里有 **User Feedback** 和 **Model Behavior** 两个数据库图标；
- **如何运行我们的服务器、如何运行后端**的信息，存放在 **Amazon Web Services 上的容器注册表（Container Registry）**中；**容器用 Docker 构建**；
- 这是**构建模型的方式**与**模型最终进入生产、与用户交互的方式**之间的**交接（handoff）点**。

图中 AWS 区块内可见：**Container Registry** → **Serverless Prediction Backend**（Lambda 图标）→ 向上连到 **Frontend Server**；Frontend Server 再分别连向 **User Session** 与 **Gantry**；左侧 **Generic Developer Infra** 里的 **Model Deployment** 连到 Container Registry。

![07:28 Miro 52%：训练侧 GPU Cloud 中的 Model Training、Model Staging、Generic Developer Infra、Model Deployment 与上方 W&B](slides/15_miro_training_side.webp)

随后讲者把视角移到图的**训练一侧**：Lambda **GPU Cloud** 中的 **Model Training**（周围有 nvidia、PyTorch、Lightning 等工具图标），输出到 **Model Staging**，再经 **Generic Developer Infra** 到 **Model Deployment**；上方 **W&B** 所在的 Experiment Tracking 与训练过程相连。

---

## 7. 模型训练基础设施：GPU、Python、PyTorch 与 PyTorch Lightning

![07:40 Model Training 小节：ResNet 编码器 + Transformer 解码器、GPU、Lambda Labs GPU Cloud、Colab](slides/16_model_training_text.webp)

讲者：此时最好**停下来、缩小视角、从头再来**——从**模型训练**开始。如果你上过讲深度学习、用 PyTorch 构建模型、在 GPU 上训练的课，这部分会很熟悉；然后经历**迭代构建模型**的过程，直到准备好把它投入生产。“我们从另一个方向来处理这个交接。”

notebook 原文：“Let's start back at the beginning -- developing a model. We'll then make our way back to where we left off above, the handoff from model development/training to the actual application.”

- 我们从训练一个神经网络开始：**ResNet 编码器**处理图像，**Transformer 解码器**产生输出文本。

**为什么需要 GPU**：

- 神经网络通过执行一系列**非常大的矩阵乘法**和**其他数组运算**来工作；
- 这些运算**在 GPU 上比在 CPU 上快得多**，并且**相对容易跨 GPU 并行**；
- 训练时尤其如此，因为很多输入被并行处理，也就是“**批处理（batched）**”；
- 讲者：这就是我们用 **Google Colab** 来交付实验的原因之一——**Colab 自带免费 GPU**。

**在哪里训练**：

- 购买 GPU 并正确搭建多 GPU 机器**很困难，前期成本高**，所以我们通过云厂商运行训练，具体是 **Lambda Labs GPU Cloud**；
- 小字备注：其他云厂商也提供 GPU 加速计算，但**截至 2022 年 8 月**，Lambda Labs 的价格最低。较大的组织可能受益于 AWS 或 GCP 等大型云厂商集成带来的额外功能（例如统一的授权与控制平面）。独立的全栈开发者往往对价格非常敏感，所以我们推荐 Lambda Labs——更进一步，我们建议**查看当前和历史的实例价格**；
- 讲者：如果想获得比自己家用机器或 Colab 免费额度**更多的算力**，可以了解一下 Lambda Labs；
- 对**较小的工作**，如调试和快速实验，可以用 **Google Colaboratory**，它在一个**临时（ephemeral）环境**中提供**有限的免费 GPU（和 TPU）**算力；
- 小字备注：对中小规模深度学习任务，**Colab Pro（\$10/mo.）**和 **Colab Pro+（\$50/mo.）**可以与大型云厂商竞争。

![08:09 Colab Notebook settings：Hardware accelerator 设为 GPU](slides/17_colab_gpu_settings.webp)

讲者演示如何在 Colab 中设置 GPU：**Runtime → Change runtime type → 选择硬件加速器 → 选 GPU**。这个实验应该已经默认如此。屏幕上的对话框标题是 **Notebook settings**：

- **Hardware accelerator**：**GPU**；提示 “To get the most out of Colab Pro, avoid using a GPU unless you need one.” 和 “Learn more”；
- **Runtime shape**：**Standard**；
- **Background execution**：未勾选；
- **Omit code cell output when saving this notebook**：未勾选；
- 按钮 **Cancel** / **Save**。

![08:25 !nvidia-smi 输出：Tesla P100-PCIE，CUDA 11.2，0MiB / 16280MiB，No running processes found](slides/18_nvidia_smi.webp)

notebook：“If you're running this notebook on a machine with a GPU, e.g. on Colab, running the cell below will show some basic information on the GPU's state.” 代码：

```python
!nvidia-smi
```

讲者：要检查**确实有 GPU**，可以运行 **nvidia-smi**，它有点像 **top** 命令，或者查看正在运行的进程，只不过**只针对 GPU**。

屏幕上的输出：

```text
Tue Aug  2 23:59:29 2022
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 460.32.03    Driver Version: 460.32.03    CUDA Version: 11.2     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  Tesla P100-PCIE...  Off  | 00000000:00:04.0 Off |                    0 |
| N/A   38C    P0    27W / 250W |      0MiB / 16280MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+

+-----------------------------------------------------------------------------+
| Processes:                                                                  |
|  GPU   GI   CI        PID   Type   Process name                  GPU Memory |
|        ID   ID                                                   Usage      |
|=============================================================================|
|  No running processes found                                                 |
+-----------------------------------------------------------------------------+
```

讲者：可以看到我们有一块 GPU，**恰好是 Tesla P100**，**你可能会分到别的型号**；而且**上面还没有运行任何东西**，因为我们还什么都没做。

**为什么用 Python**：

- notebook：因为繁重的工作由 GPU 用**更底层的库**完成，我们**不需要**用 C/C++ 或 Rust 这类高性能语言来写大部分模型开发代码；可以用更舒适但更慢的语言——**开 F1 赛车去机场赶国际航班是没有意义的**；
- 深度学习的首选语言是 **Python**；
- 讲者：既然所有繁重工作都在 GPU 上做，我们其实不需要用某种快速语言写大部分模型开发代码，反正最终都是用底层库在 GPU 上运行。所以用**更容易编写**的语言很合理，即使它稍慢一些，因为**性能瓶颈是 GPU 上用 C++ 发生的那些计算**。深度学习中人们使用的语言是 Python。

![09:29 import this 输出 The Zen of Python, by Tim Peters](slides/19_zen_of_python.webp)

notebook 在这里放了一个单元：

```python
import this  # The Zen of Python
```

输出为 **The Zen of Python, by Tim Peters**，全文：

```text
Beautiful is better than ugly.
Explicit is better than implicit.
Simple is better than complex.
Complex is better than complicated.
Flat is better than nested.
Sparse is better than dense.
Readability counts.
Special cases aren't special enough to break the rules.
Although practicality beats purity.
Errors should never pass silently.
Unless explicitly silenced.
In the face of ambiguity, refuse the temptation to guess.
There should be one-- and preferably only one --obvious way to do it.
Although that way may not be obvious at first unless you're Dutch.
Now is better than never.
Although never is often better than *right* now.
If the implementation is hard to explain, it's a bad idea.
If the implementation is easy to explain, it may be a good idea.
Namespaces are one honking great idea -- let's do more of those!
```

**PyTorch**：

- 讲者：Python 有非常好的神经网络开发库，这些库能**从 Python 进行 GPU 加速**，并且具备训练神经网络所需的东西，比如**自动微分（automatic differentiation）**，这样就能轻松运行**梯度下降**；
- **PyTorch** 这个库**在 Python 和 C++ 之间架起桥梁**，提供所需的 **GPU 加速数组运算**，以及大量**神经网络基本组件和架构**；
- notebook：我们不想从零写自己的 Python GPU 加速库，尤其因为我们还需要自动微分——即**对神经网络求导**的能力。Python/C++ 库 **PyTorch** 提供带自动微分的 GPU 加速数组运算，以及专门的神经网络基本组件和架构；
- 小字备注：PyTorch 在提供加速、可微数组运算方面有两个主要替代品，**都来自 Google**：早期进入者 **TensorFlow** 和较新的 **JAX**。前者在某些较大、较老的企业环境中更常见，后者在某些前沿研究环境中更常见。我们选择 PyTorch 来**取两者之中**，但可以自信地推荐这三者。

![09:45 PyTorch 张量、计算图与 autograd 求梯度，输出 tensor([3.], device='cuda:0')](slides/20_pytorch_autograd.webp)

讲者：这个单元演示与 torch 交互的基本方式——**创建张量（即数组）**、**对它们做数学运算**，然后**请求梯度**。

```python
import torch


device = "cuda" if torch.cuda.is_available() else "cpu"  # run on GPU if available

# create an array/tensor and track its gradients during calculations
a = torch.tensor([1.], requires_grad=True) \
  .to(device)  # store the array data on GPU (if available)
b = torch.tensor([2.]).to(device)

# calculate new values, building up a "compute graph"
c = a * b + a

# compute gradient of c with respect to a by "tracing the graph backwards"
g, = torch.autograd.grad(outputs=c, inputs=a)

g
```

输出：

```text
tensor([3.], device='cuda:0')
```

理解：`a = 1`、`b = 2`，`c = a*b + a = 3`，`dc/da = b + 1 = 3`，所以梯度为 **3**。计算过程会**建立一张“计算图”**，求梯度时**沿图反向追踪**。数据存放在 `cuda:0` 上，说明当前确实在 GPU 上运行。

**PyTorch Lightning**：

- 讲者：即使是 PyTorch，在开发神经网络时也**有点太底层**；它**不包含用于训练神经网络的高层框架**，也不包含其他工程类任务，例如**在模型训练过程中保存工作成果**；
- 所以我们使用 **PyTorch Lightning** 作为**高层训练工程框架**；
- notebook：PyTorch 提供了创建深度神经网络所需的许多功能，但不包含用于训练的高层框架，也不包含许多相关工程任务，如**指标计算**或**模型 checkpoint**；
- 小字备注：PyTorch Lightning 是 PyTorch 中通用深度学习的首选框架，但在**自然语言处理**中，很多人改用 **Hugging Face** 的库。**Keras** 是 TensorFlow 的首选框架。在某些方面，**Flax** 对 JAX 也是如此；在另一些方面，**截至 2022 年 7 月**，JAX 还没有高层训练框架。

![10:09 嵌入的 PyTorch Lightning 视频 “Converting from PyTorch to PyTo...”](slides/21_lightning_video.webp)

```python
from IPython.display import YouTubeVideo

lit_video_id = "QHww1JH7IDU"
YouTubeVideo(lit_video_id, modestbranding=True, rel=False, width=512)
```

讲者：PyTorch Lightning 有**非常好的文档**，包括像这个**嵌入在 notebook 里的视频**。屏幕上视频标题显示为 **“Converting from PyTorch to PyTo...”**。**如何使用 PyTorch 和 PyTorch Lightning**，会在**后续实验**中详细讲。

---

## 8. 实验追踪与制品管理：Weights & Biases

![10:49 Experiment and Artifact Tracking 小节文字与嵌入 W&B 实验页、仪表盘的代码](slides/22_experiment_tracking_text.webp)

讲者：现在我们有了构建模型所需的库，**缺少的是围绕模型构建的开发者工具**。

- 创建机器学习模型**有点像写代码**：我们想创建一个能做某件事的计算机程序，接收输入、返回输出；只不过这个程序恰好是**张量里的一大堆数字**；
- 因为它与一般软件开发**相似**，我们需要开发者工具；又因为它**如此不同**，我们需要**略有不同**的开发者工具；
- 最重要的需求之一，是在我们做改动时**追踪发生了什么**，而**基础的 git 版本控制在这方面做得不够好**。

notebook 原文要点：

- **ML 模型很难调试**：它们的输入和输出对人类来说往往容易理解，但传统软件程序很难理解；
- **ML 模型也很难设计**：有许多需要调节的旋钮和要设定的常数，像一堆挑剔的**编译器标志**。这些被称为“**超参数（hyperparameters）**”；
- 所以构建 ML 模型往往**不太像工程，而更像实验**。这些实验需要被追踪，实验过程中产生的**大二进制文件（artifacts）**——比如**模型权重**——也需要被追踪；
- 我们选择 **Weights & Biases** 作为**实验与制品追踪平台**。

替代方案（notebook 小字备注）：

| 工具 | 说明 |
| --- | --- |
| **MLFlow** | 开源库，提供与 W&B 类似的功能，但实验与制品追踪服务器**必须自托管**，对已经不堪重负的全栈 ML 开发者来说可能很麻烦 |
| **Tensorboard** / **tensorboard.dev** | 可做基础实验追踪并分享，但 Tensorboard **不提供制品追踪** |
| **Git LFS** | 可做制品追踪与版本管理，但通过 GitHub 存储和分发**可能很贵**，且**不提供实验追踪** |
| **Hugging Face Spaces** | Hugging Face 运行另一个 git 服务器，可以展示 Tensorboard 实验，并要求大文件使用 Git LFS（大文件指 **>10MB**） |

讲者：我们用这个工具来追踪实验——当我们尝试不同的**配置值**时——并追踪实验中生成的**制品，即大的二进制文件**，我们选择 **Weights & Biases**。

notebook：由此得到的实验日志可以**非常丰富**，对**调试**（例如沿 git 历史追踪 bug）以及**团队内部和跨团队沟通结果**都非常宝贵。运行下面的单元，显示在设计和调试 Text Recognizer 模型时运行的一次实验的日志。

```python
experiment_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/runs/lfjjnxw8"

IFrame(experiment_url, width=1024, height=768)
```

![11:21 W&B 实验页：Loss over Wall Time、Loss over Epochs、Log-Loss over Wall Time、Log-Loss over Epochs](slides/23_wandb_loss_curves.webp)

讲者把一个 W&B 页面拉下来，像嵌入应用那样嵌入 notebook。页面标题 **Weights & Biases**，分区 **Performance Metrics over Training**（**6** 个面板），右上 **Add Panel**。可见四张图：

- **Loss over Wall Time**：横轴 **Time (minutes)**，刻度 **0, 2, 4, 6, 8, 10, 12, 14**；纵轴 **0, 1, 2, 3, 4**；曲线从约 **2.7** 开始下降，约 6 分钟后趋近 0；
- **Loss over Epochs**：横轴 **epoch**，刻度 **200, 400, 600, 800, 1k, 1.2k, 1.4k**；纵轴 **0–4**；
- **Log-Loss over Wall Time**：纵轴为对数刻度 **0.01, 0.1, 1**；
- **Log-Loss over Epochs**：同样为对数刻度。

讲者：可以看到这里有大量信息，有图表说明模型**随时间**和**跨 epoch** 的表现。

![11:29 W&B Latest Predictions：train/predictions 表格中的 input_image、ground_truth_string、predicted_string，2 of 16](slides/24_wandb_predictions_table.webp)

继续向下滚动，分区 **Latest Predictions**（**2** 个面板）：

- 表格 **runs.summary["train/predictions"]**，列：**input_image**、**ground_truth_string**、**predicted_string**；
- 分页显示 **2**，**- 2 of 16 -**；右下 **Export as CSV**、**Columns...**、**Reset Table**；
- 下方还有 **runs.summary["validation/predictions"]** 表格。

屏幕上第 2 条样本的 ground truth 与 prediction 文字一致：

```text
Nor is this to be wondered at, for even today, in
the 1960s, no cure has been found for the 6tic
douloureux. As early as 1830, when Anglesey
believed himself to be on the point of death, the
new German curative method known as
homoeopathy had been brought to his notice.
```

讲者：这里有模型的**输入和输出**、**真实标签（ground truth）**。

![11:37 W&B 系统指标：Process Memory In Use (non-swap) (MB) 与 Process Memory In Use (non-swap) (%)](slides/25_wandb_process_memory.webp)

再往下是系统指标图：

- **Process Memory In Use (non-swap) (MB)**：纵轴 **120, 140, 160**，横轴 **Time (minutes)** 刻度 **2, 4, 6, 8, 10, 12, 14**；内存从约 100 MB 多快速上升到 150 MB 左右后波动；
- **Process Memory In Use (non-swap) (%)**：纵轴 **20, 40, 60, 80, 100**。

讲者：还有各种其他信息，比如**系统指标**。大量丰富的信息都由 Weights & Biases 工具为我们记录下来。

**仪表盘（Dashboard）**：

- notebook：“Logged **data** is inert. It becomes usable, actionable **information** when it is given context and form.”（记录下来的**数据**是惰性的；只有被赋予**上下文和形式**，它才变成可用、可行动的**信息**。）运行下面的单元，查看一个在 W&B 中构建的、报告某次训练结果的仪表盘。

```python
dashboard_url= "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Training-Run-2022-06-02--VmlldzoyMTAyOTkw"

IFrame(dashboard_url, width=1024, height=768)
```

![11:45 W&B 报告 Training Run - 2022-06-02：tl;dr、Optimization Progress、Current Epoch 1500](slides/26_wandb_dashboard_header.webp)

仪表盘内容：

- 标题 **Training Run - 2022-06-02**，作者 **Charles Frye**；
- **tl;dr**：“**We can now train an acceptable ParagraphTextRecognizer in about 90 minutes.**”（现在我们可以在**大约 90 分钟**内训练出一个可接受的 ParagraphTextRecognizer。）
- **Dashboard** → **Optimization Progress**：
  - **Best Final Validation CER**，对应运行 **training-run-2022-06-02-lambda-8xV100**；
  - **Current Epoch**，同一运行名，大字 **1500**。

![11:55 仪表盘向下滚动后完整显示 Best Final Validation CER = 0.02471](slides/27_wandb_dashboard_cer.webp)

继续滚动后，**Best Final Validation CER** 的数值完整显示为 **0.02471**。

![12:01 仪表盘中的 CER 曲线与 CER - log scale 曲线，悬停显示 baseline 与当前运行的数值](slides/28_wandb_cer_log_scale.webp)

再往下：

- 上方一张线性刻度的曲线图，纵轴 **0, 0.2, 0.4, 0.6, 0.8**，横轴 **Time (minutes)** 刻度 **0, 100, 200, 300, 400, 500**；当前运行（黄色）快速下降到接近 0，baseline（紫色）缓慢下降到约 0.35；
- **CER - log scale**：图例 **validation/cer**、**validation/cer - baseline**；纵轴 **0.01, 0.1, 1**；悬停提示显示 **validation/cer - baseline 95.617: 0.7501** 与 **validation/cer 96.967: 0.1285**；
- **loss - log scaled**：图例 **train/loss**、**train/loss - baseline**、**validation/loss**、**validation/loss - baseline**；底部提示显示 **train/loss - baseline 98.8: 1.433** 与 **validation/loss - baseline 95.617: 1.142**。

讲者：我们还可以把这些信息变成**漂亮的仪表盘**，用来**向他人传达结果**：放到 **pull request** 上、作为**博客文章**分享工作、用于**内部沟通**、用来**检查长时间运行的训练任务**，等等。我们把这些信息整合起来，并**加入注释和额外信息**，让人更容易**得出洞见**。

---

## 9. 从训练交接给生产：checkpoint、TorchScript 与制品血缘

![12:09 The Handoff to Production 小节：Lightning checkpoints、TorchScript、制品元数据](slides/29_handoff_to_production_text.webp)

讲者：训练并开发好模型、跑完实验之后，需要把它变成**能在生产中使用的东西**。

- **PyTorch Lightning** 会在训练过程中持续把模型权重的当前值**保存到磁盘**；
- 我们把它们**存储在 Weights & Biases 云端**；
- 当它们准备好部署到生产时，把它们**编译成一个更独立的制品**，**不需要我们所有的开发代码**。

notebook 原文要点：

- PyTorch Lightning 产生称为 “**checkpoints**” 的大型制品，可在训练停止或中断时用来**重新开始模型训练**（这使得可以使用**便宜得多的“preemptible”（可抢占）云实例**）；
- 我们把这些制品存储在 **Weights & Biases** 上；
- 准备好部署到生产时，我们把这些模型 checkpoint **编译成 Torch 的一种方言——torchscript**，它**更可移植**：它**去掉了训练工程代码**，产生一个**可在 C++ 或 Python 中执行**的制品。为了简单，我们**继续使用 Python 环境**；
- 小字备注：TensorFlow 也有类似的模型交付工具，包括 **tensorflow.js** 和 **TensorFlow Extended (TFX)**。还有许多其他可移植的 ML 模型运行时，包括 **ONNX RT**；
- 这些**可部署模型也存储在 Weights & Biases 上**，W&B 把它们与丰富的元数据关联起来，包括**产生它们所源自的 checkpoint 的实验和训练运行**。

运行下面的单元，查看 Text Recognizer 模型某个可部署版本的元数据：

```python
artifact_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/artifacts/prod-ready/paragraph-text-recognizer/v8"

IFrame(artifact_url, width=1024, height=768)
```

![12:33 W&B 制品页 paragraph-text-recognizer Version 8 的 Overview：类型 prod-ready，大小 436.2MB](slides/30_artifact_overview.webp)

讲者：因为我们把制品存在 Weights & Biases 上，所以可以查看它。**模型文件与大量非常有用的元数据和其他信息一起保存。**

屏幕上的制品页：左侧 **Artifacts** → **Model Registry**，**MODEL** 下列出 model-uvjepvcm、model-3o4sk0lq、model-1mxegr3v、model-1hs3zviv、model-1qe7qtzs、model-zmcwlix1、model-swi1jigx、model-2qhzraog、model-11g9314y、model-2rz2v49c，分页 **1 - 10 of 56**；**PROD-READY** 下有 **test-dummy** 与 **paragraph-text-reco...**（版本 v9、**v8** 带 **ci-test** 和 **latest**、v7）。

右侧 **paragraph-text-recognizer**，**Version 8**，标签页 **Overview**、**Metadata**、**Usage**、**Files**、**Lineage**。

| 字段 | 值 |
| --- | --- |
| Type | **prod-ready** |
| Alias Count | **2** |
| Owner Entity | **cfrye59** |
| Owner Project | **fsdl-text-recognizer-2021-trai...** |
| Created At（Artifact） | **May 30th, 2022** |
| Description | Add a markdown description... |
| Full Name | **cfrye59/fsdl-text-recog...** |
| Created At（Version） | **June 7th, 2022 12:47:38** |
| Aliases | **ci-test**、**latest**、**v8** |
| Num Consumers | **0** |
| Digest | **311f26bc61d668aa2b79121b...** |
| Num Files | **1** |
| Created By | **glad-glitter-429** |
| Size | **436.2MB** |
| Upstream Artifacts | **model-1vrnrd8p:v41** |
| Description（Version） | What changed in this version? |

![12:41 制品 Lineage：train (1) → model (60) → stage (2) → prod-ready (2)](slides/31_artifact_lineage.webp)

讲者：我们可以看到这个制品的**血缘（lineage）**——创建它的过程中**沿途生成了哪些其他制品**，以及为了创建它们**运行了哪些作业**。

Lineage 视图中的链路：**train (1)** → **model (60)** → **stage (2)** → **prod-ready (2)**。右上有 **Explode** 开关和 **Include generated Artifacts** 开关。

![12:49 展开后的血缘图：training-run-2022-06-02-lambda-8xV100 连接到 model:model-1vrnrd8p:v24、v25 等](slides/32_lineage_training_run.webp)

展开后可以看到训练运行 **training-run-2022-06-02-lambda-8xV100**，它与多个模型制品相连，屏幕上可读的有 **model:model-1vrnrd8p:v24**、**model:model-1vrnrd8p:v25**。

notebook 接着说明部署路径：“We can pull this file down, package it into a Docker container via a small Python script, and ship it off to a container registry, like AWS ECR or Docker Hub, so that it can be used to provide the backend to our application.”（我们可以把这个文件拉取下来，通过一个小的 Python 脚本**打包进 Docker 容器**，再发送到 **AWS ECR** 或 **Docker Hub** 这样的容器注册表，用它来为应用提供后端。）这正好接上前面架构图中“容器注册表 → Serverless Prediction Backend”的部分。

---

## 10. 总结与后续实验

![13:05 Application Diagram, Redux：再次显示 Miro 架构图全览（26%）](slides/33_diagram_redux.webp)

讲者：现在我们已经走完了**整个应用**——从**训练模型**，一直到**把它投入生产**，并以**用户身份与它交互**。所以我们**再看一次那张图**。

notebook 的 **Application Diagram, Redux** 小节：“Now that we have made it through the 🥞 full stack 🥞 of the Text Recognizer application, let's take a look at the application diagram again.”

```python
IFrame(diagram_url, width=1024, height=512)
```

此时图的缩放为 **26%**，四个区块 **Experiment Tracking**、**GPU Cloud**、**Monitoring**、**Model Serving** 再次完整出现。

讲者：在这个短视频里我们已经看过所有这些部分；在**接下来的实验中**，我们会看到**这些部分如何被组合起来**，构成一个**能工作、并且持续改进的机器学习应用**。

notebook 结尾：“Over the remainder of the labs, we will put all of these pieces together, learning more about the problems they solve, the tradeoffs they make, and how they are best used.”（在其余实验中，我们会把所有这些部分组合起来，进一步了解它们解决的问题、所做的权衡，以及如何最好地使用它们。）

---

## 11. 工程经验

1. **先做能用的交互界面，再深入模型**：讲者在模型开发阶段就通过 Gradio 界面试输入、裁剪输入、观察输出变化，发现错误来自**上下文影响**。交互式 demo 是模型调试工具，不只是交付物。
2. **前端、后端分离，用 JSON API 作为边界**：模型不依赖某个具体前端。后端独立后，可以从 Python、命令行或 JavaScript 前端调用同一模型。
3. **全栈尽量用一种语言**：前端选 Gradio 而不是 JavaScript，是为了让**一个人能构建并理解整个应用**，降低上下文切换成本。
4. **用容器封装模型，降低开发到生产的摩擦**：Docker 镜像放在 ECR 这类注册表中；serverless（Lambda）让推理服务可以跨多个数量级扩缩。
5. **把用户反馈纳入闭环**：界面上的 flag 按钮把错误 / 冒犯 / 其他反馈送到 Gantry，用于监控、告警、EDA 和改进模型。
6. **按工作规模选择算力**：调试和快速实验用 Colab 免费 GPU；完整训练用 Lambda Labs 等 GPU 云。选云时要看**当前和历史价格**，而不是只看厂商品牌。
7. **性能瓶颈在 GPU 的底层计算，所以开发语言优先考虑易用性**：Python 慢一些没关系，重活交给 GPU 上的 C++ 库。
8. **框架分层**：PyTorch 负责张量、GPU 加速和自动微分；训练工程（指标、checkpoint、保存进度）交给 PyTorch Lightning 这类高层框架。
9. **ML 开发更像实验，需要专门的实验与制品追踪**：git 擅长代码，不擅长记录超参数、指标、系统指标和模型权重这类大二进制文件。
10. **记录的数据要变成有上下文的信息**：W&B 仪表盘加入注释和说明，用于 PR、博客、内部沟通和监控长时间训练。
11. **checkpoint 支持中断恢复，从而使用更便宜的可抢占实例**。
12. **生产制品应脱离训练代码**：把 checkpoint 编译为 TorchScript，得到更可移植、可在 C++ 或 Python 执行的制品。
13. **保留制品血缘**：制品与产生它的实验、训练运行、上游制品关联，便于追溯“这个线上模型是怎么来的”。
14. **notebook 适合教学与文档**：Markdown、代码和 iframe 嵌入的应用、图表、视频放在一起，便于跟随。

---

## 12. 数字核对与口播勘误

| 项目 | 屏幕 / 资料 | 口播或字幕 | 处理 |
| --- | --- | --- | --- |
| 视频时长 | **13:17**（797 秒） | — | 记为 13:17 |
| GitHub 计数 | **Watch 2**、**Fork 8**、**Star 37**；**37 stars**、**2 watching**、**8 forks** | 未提及 | 按屏幕记录 |
| 语言占比 | **Jupyter Notebook 77.6%**、**Makefile 0.3%** | 未提及 | 按屏幕记录 |
| Markdown 单元内容 | 讲者说 Markdown 单元含文本 | 自动字幕写成 “paxton media” | 理解为 text / media，不采用字幕拼写 |
| Colab | 讲者说 Colab 完全免费，只需 Google 账号 | 字幕 “co-lab” | 统一写 **Colab** |
| 第一次识别输出 | **one standerd** | 讲者说 “there's an e there” | 错误是 **standard → standerd** |
| 裁剪后输出 | **one standard** | 讲者说错误消失 | 一致 |
| 后端预测中的人名 | 屏幕 **Joyce Egginton** | 自动字幕 “joyce eggenton” | 以屏幕 **Egginton** 为准 |
| Miro 缩放 | 全览 **17%**；服务侧 **58%**；训练侧 **52%**；结尾 **26%** | 未提及 | 按屏幕记录 |
| nvidia-smi 时间 | **Tue Aug 2 23:59:29 2022** | — | 按屏幕记录 |
| nvidia-smi 版本 | **NVIDIA-SMI 460.32.03**、**Driver Version: 460.32.03**、**CUDA Version: 11.2** | — | 按屏幕记录 |
| GPU | **Tesla P100-PCIE...**，**38C**，**P0**，**27W / 250W**，**0MiB / 16280MiB**，**0%**，**Default**，**No running processes found** | 讲者说 Tesla P100，可能分到别的 | 一致 |
| Colab 价格 | **Colab Pro (\$10/mo.)**、**Colab Pro+ (\$50/mo.)** | 未提及 | 按 notebook 屏幕记录 |
| Lambda Labs 价格说明 | **as of August 2022** | 未提及 | 按屏幕记录 |
| JAX 高层框架 | **as of July 2022** 尚无 | 未提及 | 按屏幕记录 |
| PyTorch 输出 | **tensor([3.], device='cuda:0')** | 未读出 | 按屏幕记录；对应 dc/da = 3 |
| Lightning 视频 | ID **QHww1JH7IDU**，标题 **Converting from PyTorch to PyTo...** | 未提及 | 按屏幕记录 |
| Hugging Face 大文件 | **>10MB** | 未提及 | 按屏幕记录 |
| W&B 面板数 | Performance Metrics over Training **6**；Latest Predictions **2**；预测表 **- 2 of 16 -** | 未提及 | 按屏幕记录 |
| 仪表盘 | **Current Epoch 1500**；**Best Final Validation CER 0.02471**；tl;dr **about 90 minutes** | 未读出 | 按屏幕记录 |
| CER log 悬停 | **validation/cer - baseline 95.617: 0.7501**；**validation/cer 96.967: 0.1285** | 未提及 | 按屏幕记录 |
| loss 悬停 | **train/loss - baseline 98.8: 1.433**；**validation/loss - baseline 95.617: 1.142** | 未提及 | 按屏幕记录 |
| 制品 | **Version 8**；**Alias Count 2**；**Num Consumers 0**；**Num Files 1**；**Size 436.2MB**；**Created At May 30th, 2022** / **June 7th, 2022 12:47:38** | 未读出 | 按屏幕记录 |
| 制品列表 | MODEL 分页 **1 - 10 of 56** | 未提及 | 按屏幕记录 |
| 血缘 | **train (1)** → **model (60)** → **stage (2)** → **prod-ready (2)** | 讲者描述血缘概念 | 数字按屏幕记录 |

---

## 13. 本集关键链接速查

| 名称 | 链接 |
| --- | --- |
| 视频 | https://www.youtube.com/watch?v=hltjXcaxExY |
| Lab 00 Colab | https://fsdl.me/lab00-colab |
| 实验仓库 | https://fsdl.me/2022-repo-labs |
| 本地安装 | http://fsdl.me/2022-local-setup |
| Text Recognizer 应用 | https://fsdl-text-recognizer.ngrok.io/ |
| 后端 Lambda URL | https://3akxma777p53w57mmdika3sflu0fvazm.lambda-url.us-west-1.on.aws/ |
| 后端示例图片 | https://fsdl-public-assets.s3-us-west-2.amazonaws.com/paragraphs/a01-077.png |
| Miro 架构图 | https://miro.com/app/live-embed/uXjVOrOHcOg=/?moveToViewport=-1210,-1439,2575,1999 |
| W&B 实验 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/runs/lfjjnxw8 |
| W&B 仪表盘 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Training-Run-2022-06-02--VmlldzoyMTAyOTkw |
| W&B 生产制品 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/artifacts/prod-ready/paragraph-text-recognizer/v8 |
| Lightning 视频 | https://www.youtube.com/watch?v=QHww1JH7IDU |
| 课程页 | https://fullstackdeeplearning.com/course/2022/ |

---

## 14. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:02 | 欢迎来到 FSDL 2022 实验课部分，介绍本视频目标 |
| 00:23 | 打开实验 GitHub 仓库 |
| 00:33 | 滚到 README，介绍 Open in Colab 徽章 |
| 00:50 | 点击 Lab 00 概览的 Open in Colab |
| 00:53 | 进入 Colab，介绍免费与 Google 账号 |
| 01:10 | 运行第一个单元，嵌入应用 |
| 01:26 | 方向键在单元间移动，讲解 Markdown 与代码单元 |
| 01:58 | notebook 适合教学、文档与交互开发 |
| 02:19 | 打开应用独立网页 |
| 02:41 | 选择示例图片并提交 |
| 02:53 | 读取输出，指出 standard 被写成 standerd |
| 03:21 | 其他样例、上传与编辑输入 |
| 03:27 | 裁剪出错区域后重新提交，错误消失，归因于上下文 |
| 03:46 | 回到 notebook，建议通读 notebook 文字与链接 |
| 03:52 | 前端：Gradio，全部用 Python |
| 04:35 | 后端：模型不必与前端同处，AWS Lambda serverless |
| 05:03 | 前后端独立 |
| 05:18 | 运行后端请求代码 |
| 05:39 | 读取后端返回文本，模型识别正确 |
| 05:53 | 原始字符串可用于 Python、命令行或 JavaScript 前端 |
| 06:03 | 打开 Miro 架构图 |
| 06:22 | 从 User Session、Gradio 前端讲起 |
| 06:35 | Lambda 后端、flag 反馈与 Gantry |
| 06:56 | 容器注册表与 Docker，模型开发到生产的交接 |
| 07:14 | 缩小视角，从训练重新开始 |
| 07:39 | 为什么需要 GPU，Colab 免费 GPU |
| 08:09 | Colab 设置 GPU |
| 08:17 | nvidia-smi，Tesla P100 |
| 08:36 | Lambda Labs GPU Cloud |
| 08:48 | 为什么用 Python |
| 09:30 | PyTorch 连接 Python 与 C++ |
| 09:41 | 张量、运算与梯度演示 |
| 09:50 | PyTorch Lightning 作为高层训练工程框架 |
| 10:19 | 围绕模型构建的开发者工具 |
| 10:50 | git 不足以追踪实验 |
| 11:01 | 选择 Weights & Biases |
| 11:16 | W&B 实验页：曲线、输入输出、系统指标 |
| 11:42 | W&B 仪表盘与用途 |
| 12:04 | 训练后交接生产 |
| 12:31 | 制品元数据与血缘 |
| 12:49 | 总结整个应用流程，再看架构图 |
| 13:07 | 后续实验会把各部分组合起来 |
