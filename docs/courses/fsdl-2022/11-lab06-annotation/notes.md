# Lab 06: Data Annotation（数据标注实战）— FSDL 2022 第 11 集完整学习笔记

> **课程来源**：Full Stack Deep Learning (FSDL) 2022（YouTube 频道：The Full Stack，播放列表第 11 集）
> **视频标题**：Lab 06: Data Annotation (FSDL 2022)
> **讲师**：Charles Frye
> **视频链接**：https://www.youtube.com/watch?v=zoS5Fx2Ou1Y
> **视频时长**：15:16（916 秒）｜**发布日期**：2022-09-01｜**视频分辨率**：1920×1080（30 fps）
> **配套 Notebook**：`full-stack-deep-learning/fsdl-text-recognizer-2022-labs` 仓库 `lab06/notebooks/lab06_data.ipynb`
> **字幕来源**：YouTube 自动英文字幕（`en-orig.vtt`），所有代码、命令、文件路径、专有名词与数字均以视频画面和配套 Notebook 为准。

---

## 目录

1. [课程总览与实验定位（00:00–00:36）](#1-课程总览与实验定位00000036)
2. [已标注数据加载与合成数据生成（00:36–02:39）](#2-已标注数据加载与合成数据生成00360239)
3. [FSDL Handwriting 原始数据集与标注系统架构（02:39–04:16）](#3-fsdl-handwriting-原始数据集与标注系统架构02390416)
4. [搭建 Label Studio 标注服务与 ngrok 内网穿透（04:16–07:20）](#4-搭建-label-studio-标注服务与-ngrok-内网穿透04160720)
5. [准备 manifest.csv 并导入标注任务（07:20–09:15）](#5-准备-manifestcsv-并导入标注任务07200915)
6. [构建与使用 Label Studio 标注界面（09:15–13:17）](#6-构建与使用-label-studio-标注界面09151317)
7. [课后练习与实验环境清理（13:17–15:16）](#7-课后练习与实验环境清理13171516)
8. [工程经验总结](#8-工程经验总结)
9. [数字核对与口播勘误](#9-数字核对与口播勘误)

---

## 1. 课程总览与实验定位（00:00–00:36）

本节实验是 FSDL 2022 课程的 **Lab 06: Data Annotation（数据标注）**，承接数据管理理论课，完整演示了从「已有标注数据集加载与合成」到「从零搭建真实数据标注系统」的全流程。

整节实验分为两大主线：
1. **已有标注数据的加载与合成数据生成（`IAMParagraphs` & `IAMSyntheticParagraphs`）**：回顾课程一直使用的 **IAM 手写体数据集（IAM Handwriting Database）** 在磁盘上的目录组织方式、XML 标注解析与 PyTorch `Dataset` 封装流程，并重点介绍如何将**细粒度的单行手写体数据**在运行时即时拼接为**合成段落数据（Synthetic Data）**，从而低成本扩充训练样本。
2. **从无标注原始图像搭建完整数据标注流水线（FSDL Handwriting Dataset + AWS S3 + Label Studio）**：面对 2019 年 FSDL 课程采集的真实手写表单扫描件（存放在 Amazon S3），演示如何在 Google Colab 中配置并启动开源标注平台 **Label Studio**，借助 **ngrok** 建立公网 HTTPS 隧道，通过轻量 `manifest.csv` 批量导入 117 条标注任务，使用 Visual 与 Code 双模式设计并反复迭代标注界面，最后通过亲自试标发现界面隐患并完善标注规范（Instructions）。

![Lab 06 数据标注开场标题与课程目录](slides/01_title_overview.webp)

从 Colab 左侧目录可以看到本实验 Notebook 的完整章节结构：
- **Setup**（环境准备与 YouTube 演示视频链接）
- **`IAMParagraphs`：From annotated data to a PyTorch `Dataset`**
  - Dataset structure on disk
  - Extracting paragraphs from raw data
  - Structuring into a PyTorch dataset
  - Synthesizing handwritten paragraphs from handwritten lines
- **FSDL Handwriting Dataset：From images to an annotated dataset**
  - Handling Data with AWS S3
  - Annotation with Label Studio（Configuring and connecting to the web server / Uploading data）
- **Exercises**（两道分级练习题）
- **Teardown**（环境恢复与清理）

---

## 2. 已标注数据加载与合成数据生成（00:36–02:39）

### 2.1 IAM 数据集磁盘结构与 PyTorch 数据管线回顾

讲师首先简要回顾了 Notebook 的前半部分（`IAMParagraphs`）。由于前面的实验已经多次使用过 IAM 数据集（及其 PyTorch Lightning 的 `LightningDataModule`：`IAMLines` 与 `IAMParagraphs`），讲师没有逐行演示，但建议想深入了解「如何把磁盘上的原始标注文件整理成 ML 友好的 PyTorch `Dataset`」的同学认真通读这一节。

![IAM 数据集目录结构与单张表单及 XML 标注加载说明](slides/02_iam_dataset_structure.webp)

核心处理步骤如下：
1. 调用 `IAM()` 下载并解压原始压缩包，在本地形成 `iamdb/` 目录，其中包含：
   - **`forms/`**：每条原始数据样本是一张完整的手写体扫描表单（form）图片。
   - **`xml/`**：与表单一一对应的 XML 标注文件，记录了段落与每一行的边界框（bounding box）坐标以及人工核对后的文本转录（ground truth）。
2. **Extracting paragraphs from raw data**：解析 XML，将每张表单中的手写段落裁剪出来并与段落文本标签配对。
3. **Structuring into a PyTorch dataset**：封装成标准的 PyTorch `Dataset` 与 `IAMParagraphs` 数据模块，供 `DataLoader` 按批次读取。

### 2.2 用手写单行即时合成手写段落：`IAMSyntheticParagraphs`

讲师在这一小节停下来重点讲解**合成数据（Synthetic Data）**的工程威力。

**为什么需要合成数据？**
- **细粒度标注越精细，数据的复用价值越高**。
- IAM 数据集本身规模非常小：表单总数（也就是真实段落总数）只有 **约 1500（~1500）** 张，直接训练复杂的端到端段落识别模型很容易过拟合。
- 但我们知道，**每个手写段落本质上就是由多行手写文字在垂直方向按顺序拼起来的**。既然 IAM 已经提供了大量切分好的单行手写图像及其真值文本，我们就可以**跨表单、不限顺序地随机抽取多行手写图像拼接成全新的「合成段落」**，从而获得**几乎无限量（functionally infinite）**的训练样本！

**工程实现技巧：在 `__getitem__` 中按需即时生成（On-the-fly Generation）**
- 因为 PyTorch `Dataset` 的 `__getitem__` 方法运行在 `DataLoader` 的独立工作进程（worker process）中，且本身就允许执行数据变换（transforms），所以**不必提前在磁盘上生成并存储海量合成图片**，只需小心设计，直接在 `__getitem__` 内部**即时动态拼接（generate on the fly）**即可！

![合成手写段落 IAMSyntheticParagraphs 类与数据准备代码](slides/03_synthetic_paragraphs_code.webp)

屏幕上展示的关键代码如下：

```python
from text_recognizer.data.iam_synthetic_paragraphs import IAMSyntheticParagraphsDataset

IAMSyntheticParagraphsDataset.__getitem__??
```

以及加载并可视化单个合成段落样本的代码（借助 `wandb.Image` 方便地将 PyTorch Tensor 转为可显示的图像）：

```python
import wandb  # for the convenient method to visualize Tensors as images

from text_recognizer.data import IAMSyntheticParagraphs

iam_synthetic_paragraphs = IAMSyntheticParagraphs()

iam_synthetic_paragraphs.prepare_data()
iam_synthetic_paragraphs.setup()

wandb.Image(iam_synthetic_paragraphs.data_train[0][0]).image
```

运行后在 Notebook 中展示出的随机合成段落图像如下：

![合成手写段落样本图像与视觉特征展示](slides/04_synthetic_paragraph_example.webp)

讲师结合这张合成样本图给出了非常透彻的判断：
- **优点**：一眼看过去它确实具备真实手写段落的基本版面结构（多行排列、行间距、手写笔画），能够极大地丰富模型见过的行组合、字迹风格与排版变化。
- **局限（Domain Gap）**：仔细看会发现上下不同行的笔迹粗细、倾斜度、书写风格并不一致，语义也不连贯——**它既不完全等同于生产环境中会见到的真实数据，也不是与真实数据毫不相干的噪声**。
- **结论**：即便并不完美，这类合成数据已经**足以显著帮助模型学得更好**；但在实际项目中，仍需将其与真实采集并人工标注的数据配合使用。

---

## 3. FSDL Handwriting 原始数据集与标注系统架构（02:39–04:16）

### 3.1 新数据集：FSDL Handwriting Dataset 与 AWS S3 对象存储

现实世界的机器学习项目极少一开始就给你现成整理好的图像和标注文件。大多数时候，**模型输入（图像、文本、音频）是从真实世界采集或测量得到的，而标签则需要组织人工进行标注**。

实验的第二部分使用的数据集称为 **FSDL Handwriting Dataset**——这是 2019 年 FSDL 课程期间，由学员在纸质表单上按印刷提示词手写抄录并扫描数字化得到的真实数据集。

![FSDL Handwriting Dataset 与 AWS S3 对象存储介绍](slides/05_fsdl_handwriting_s3_intro.webp)

这些数字化扫描表单存放在 **Amazon Web Services (AWS) 的 Simple Storage Service（简称 S3）** 中。讲师借此普及了对象存储（Object Storage）的基础概念：
- **存储桶（Buckets）与扁平结构**：在 S3 中，文件以「对象（Object）」形式存放在「存储桶（Bucket）」里。与传统文件系统的树状目录不同，**S3 的存储桶在底层是完全扁平的（flat）——桶里不能再嵌套桶，只能存放对象**。
- **逻辑文件夹与互联网原生 URL**：不过我们可以通过对象键名（Key）中的路径前缀模拟「文件夹（folders）」结构，既保留类似传统文件系统的组织体验，又天生支持**互联网原生（internet-native）的 HTTP/HTTPS URL 直接访问**。

### 3.2 Label Studio 标注系统的整体架构

在动手写代码前，讲师用一张架构图清晰展示了**现代数据标注系统的核心拓扑**：

![Label Studio 标注系统架构图：S3 对象存储、Label Studio 服务端、ngrok 隧道与浏览器前端](slides/06_label_studio_architecture.webp)

整套系统由以下部分协同工作：
1. **云端对象存储（AWS S3）**：持久化存放原始、未标注的大体积图像文件，供外部通过 HTTPS URL 直接读取。
2. **标注服务端（Label Studio Server，本次运行在 Colab 虚拟机内）**：负责管理**用户认证凭据（user authentication credentials）**、**标注任务定义（annotation task definitions）**、**历史标注信息（past annotation information）**以及**哪些数据仍有待标注（which data still requires annotation）**。
3. **公网穿透隧道（ngrok）**：由于标注服务端运行在 Colab 内网虚拟机中，通过 ngrok 在本地服务与 `ngrok.io` 服务器之间打通隧道，暴露出一个公网可访问的 HTTPS URL。
4. **客户端浏览器（Browser）**：标注员在浏览器中打开标注界面，**直接与视觉交互界面点击、框选、输入文本完成标注**，而提交回服务端保存的只是**轻量的结构化文本（如 JSON）**。

### 3.3 拼接 S3 公开 URL 并预览原始手写表单

因为 FSDL 公开存储桶（`fsdl-public-assets`）配置为公开可读，我们可以直接拼出 URL 在 Notebook 里显示单张原始表单图像：

![拼接 S3 公开图像 URL 的 Notebook 代码单元](slides/07_s3_url_code.webp)

屏幕上的完整代码如下：

```python
s3_bucket_name = "fsdl-public-assets"  # objects are placed into buckets
s3_directory_path = "fsdl_handwriting_20190302"  # buckets can contain "folders" for organization
# we combine this information into a base URL format for the data:
s3_url = f"https://{s3_bucket_name}.s3.us-west-2.amazonaws.com/{s3_directory_path}"
s3_url
```

输出结果：
`'https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302'`

接着使用 `IPython.display.Image` 直接通过 URL 预览第 117 张表单（`page-117.jpg`）：

![通过 S3 URL 直接预览第 117 张原始手写表单 page-117.jpg](slides/08_s3_raw_form_preview.webp)

屏幕上的完整代码：

```python
from IPython.display import Image

idx = 117
img_url = f"{s3_url}/page-{str(idx).zfill(3)}.jpg"
print(img_url)
Image(url=img_url, width=360)
```

打印出的图像链接为：
`https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-117.jpg`

从渲染出的表单图像可以看到真实的页面布局：
- 顶部印有标题：**"Full Stack Deep Learning - March 2019 / Handwriting Data Collection"**；
- 提示语：*"Please write the following paragraph by hand in the space below. Do not sign your name."*；
- 上半部分是一段印刷体英文段落（关于语音识别技术发展史：*"From the technology perspective, speech recognition has a long history with several waves of major innovations..."*）；
- 下半部分是参与者在空白处亲手抄写的对应手写体段落。

> **补充说明**：直接拼 URL 适合快速查看单张文件；如果需要以编程方式批量列出或下载 S3 中的大量文件，Notebook 中紧接着介绍了使用 AWS 官方 Python SDK **`boto3`**（对公开存储桶使用 `Config(signature_version=UNSIGNED)` 免认证访问）。

---

## 4. 搭建 Label Studio 标注服务与 ngrok 内网穿透（04:16–07:20）

### 4.1 通过环境变量配置管理员凭据（12-Factor App 实践）

启动 Label Studio Web 服务之前，先解决第一个问题：**配置管理员账号与密码**。

![使用 %env 魔法命令设置 Label Studio 用户名和密码环境变量](slides/09_label_studio_credentials.webp)

屏幕上的完整代码如下：

```python
username = "fsdl@localhost"
password = "pancakes"

%env LABEL_STUDIO_USERNAME={username}
%env LABEL_STUDIO_PASSWORD={password}
```

- **工程设计模式（Twelve-Factor App）**：这里使用 Jupyter 的 **`%env`** 魔法命令将凭据写入环境变量，而不是把配置写死在服务代码或配置文件中。讲师特别指出，**通过环境变量配置 Web 服务参数是现代云原生应用的经典最佳实践（参考 12factor.net/config）**。

### 4.2 配置 ngrok Authtoken 解决内网访问问题

由于 Label Studio 运行在远端 Colab 虚拟机（或处于防火墙后的本地机器）上，默认无法直接从公网浏览器访问。手动配置防火墙和端口转发（port-forwarding）既繁琐又高度依赖具体平台。

因此本实验采用 **`ngrok`**（后续部署模型服务实验也会再次用到它）：只需注册一个免费的 ngrok 账号，获取个人 **Authtoken**，然后在 Notebook 中安全写入配置：

![检查并配置 ngrok authtoken 的 Notebook 代码单元](slides/10_ngrok_authtoken_code.webp)

屏幕上的完整代码如下：

```python
import os
import getpass

from pyngrok import ngrok

config_file = ngrok.conf.DEFAULT_NGROK_CONFIG_PATH
config_file_exists = os.path.exists(config_file)
config_file_contents = !cat {config_file}

auth_token_found = config_file_exists \
    and config_file_contents \
    and "authtoken" in config_file_contents[0] \
    and ": exit" not in config_file_contents  # state if interrupted

if not auth_token_found:
    print("Enter your ngrok auth token, which can be copied from https://dashboard.ngrok.com/auth")
    !ngrok authtoken {getpass.getpass()}
```

- **安全细节**：利用 `getpass.getpass()` 弹出掩码输入框来接收 Authtoken，避免敏感 token 明文留在 Notebook 单元格中；同时先检查默认配置文件是否已存在有效 token，避免重复输入。

### 4.3 建立指向 8081 端口的 HTTPS 隧道

接下来在本地端口 **`8081`** 上建立一条启用 TLS 加密的 HTTPS 隧道：

![配置端口 8081 并调用 ngrok.connect 创建 HTTPS 隧道](slides/11_ngrok_tunnel_and_install_note.webp)

屏幕上的完整代码如下：

```python
LABEL_STUDIO_PORT = 8081
%env LABEL_STUDIO_PORT={LABEL_STUDIO_PORT}

https_tunnel = ngrok.connect(LABEL_STUDIO_PORT, bind_tls=True)
print(https_tunnel)
```

- `bind_tls=True` 确保 ngrok 仅绑定加密的 **HTTPS** 隧道（而不是明文 HTTP）。

### 4.4 为什么不在主开发环境预装 Label Studio？

在执行安装前，讲师专门解释了一个**非常重要且真实的 Python 依赖管理工程经验**：
- **Label Studio 没有被包含在课程默认的开发环境中**，因为它对底层依赖包有极其严格的版本约束，与课程原有的很多 ML 库存在版本冲突。
- **库（Library）与应用程序（Application）的本质区别**：PyTorch、NumPy 等工具是作为「多个库之一」共存于同一个开发环境中；而 **Label Studio 的定位是一个独立的「应用程序（Application）」**，在生产环境中通常**单独运行在独立服务器或专用容器（Container）里**，不和模型训练代码混用同一个 Python 环境。
- 因此在本次实验中，我们只在 Notebook 里临时安装一次 `label-studio`，实验结束后再通过文末的 Teardown 单元重新运行 `make pip-tools` 将本地环境恢复原状。

![使用 pip install -qqq label-studio 静默安装 Label Studio](slides/12_pip_install_label_studio.webp)

安装命令：

```bash
!pip install -qqq label-studio
```

### 4.5 在后台启动 Label Studio 服务并获取登录地址

安装完毕后，使用 Jupyter 的 **`%%script bash --bg`** 在后台拉起 Label Studio Web 服务，并打印公网访问链接与登录凭据：

![使用 %%script bash --bg --proc label_studio_proc 后台启动服务并打印公网 URL 与凭据](slides/13_launch_label_studio_cell.webp)

屏幕上的完整启动单元格与打印单元格代码：

```bash
%%script bash --bg --proc label_studio_proc

label-studio start --port=$LABEL_STUDIO_PORT
```

```python
print(https_tunnel.public_url)
print("u:", username)
print("p:", password)
```

屏幕输出示例：

```text
https://e42ab151c5ad.ngrok.io
u: fsdl@localhost
p: pancakes
```

- **`%%script bash --bg --proc label_studio_proc`**：在后台非阻塞运行 `label-studio start`，并将进程对象句柄绑定到变量 `label_studio_proc`，这样既不卡死后续单元格的执行，又方便后续管理进程。服务启动最多需要约 **30 秒**。

### 4.6 在浏览器中登录 Label Studio

点击打印出的 ngrok 公网 HTTPS 链接，进入 Label Studio 登录页：

![Label Studio 登录界面](slides/14_label_studio_login.webp)

输入环境变量配置的账号和密码：
- Email Address：`fsdl@localhost`
- Password：`pancakes`

点击 **Log in** 登录后，进入初始空项目首页：

![首次登录后的 Label Studio 空项目首页](slides/15_label_studio_empty_home.webp)

页面中央显示 Label Studio 的负鼠吉祥物 **Heidi**，提示 **"Heidi doesn't see any projects here. Create one and start labeling your data."**，点击下方的蓝色 **Create Project** 按钮即可开始创建标注项目。

---

## 5. 准备 manifest.csv 并导入标注任务（07:20–09:15）

### 5.1 检查 manifest.csv 清单文件格式

回到 Notebook 的 **Uploading data** 小节。Label Studio 接受的最简单的数据导入格式是一个 **CSV 清单文件**，其中**每一行代表一条独立的数据样本**。

![Notebook 中打印 manifest.csv 路径和前 10 行内容的代码与输出](slides/16_manifest_csv_notebook.webp)

屏幕上的完整代码与输出如下：

```python
print(FSDL_RAW_DATA_DIRNAME / "manifest.csv")
!cat {FSDL_RAW_DATA_DIRNAME}/manifest.csv | head -n 10
```

输出内容：

```text
/content/fsdl-text-recognizer-2022-labs/data/raw/fsdl_handwriting/manifest.csv
form
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-001.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-002.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-003.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-004.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-005.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-006.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-007.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-008.jpg
https://fsdl-public-assets.s3.us-west-2.amazonaws.com/fsdl_handwriting_20190302/page-009.jpg
```

关键结构说明：
- **表头（第 1 行）是 `form`**：这一列名会自动映射为 Label Studio 中的数据字段变量 **`$form`**。
- **数据行（第 2 行起）全是 S3 公开图像 URL**：只传递轻量的链接清单，完全不需要把大量图片本体重复上传到 Label Studio。

### 5.2 从 Colab 文件浏览器下载 manifest.csv 到本地

讲师提醒了一个非常容易踩坑的细节：**Label Studio 网页中的「Import Data」弹出的是你本地电脑（运行浏览器的那台机器）的文件对话框，而不是远端执行 Notebook 的 Colab 虚拟机的文件系统**。

因此必须先点开 Colab 左侧的 **Files** 图标，依次展开 `fsdl-text-recognizer-2022-labs → data → raw → fsdl_handwriting`，找到 `manifest.csv`，点击右侧三点菜单选择 **Download** 下载到本地电脑。

![在 Colab 左侧 Files 面板中定位并下载 manifest.csv](slides/17_colab_files_download_manifest.webp)

### 5.3 创建项目并选择「List of tasks」导入 CSV

切回 Label Studio 网页端，点击 **Create Project**，切换到 **Data Import** 标签页：

![Label Studio 新建项目向导的 Data Import 页面](slides/18_create_project_data_import.webp)

点击 **Upload Files** 上传刚才下载到本地的 `manifest.csv`。文件上传后，右侧会出现解析方式单选框：

![上传 manifest.csv 后选择按 List of tasks 解析导入](slides/19_import_csv_list_of_tasks.webp)

- **必须保持选中 `List of tasks`（任务列表）**，而不是下方的 `Time Series or Whole Text File`（时间序列或整篇文本文件）。这样 CSV 的每一行才会被解析成一条独立的图像标注任务。
- 确认后点击右上角蓝色 **Save** 按钮完成创建。

### 5.4 验证任务导入结果

保存后自动跳转到项目的数据管理页（Data Manager，项目名默认为 `New Project #1`）：

![成功导入 117 条标注任务后的项目数据列表页](slides/20_imported_tasks_list.webp)

核对画面上的关键信息：
- 右上角清晰显示：**`Tasks: 117 / 117`**、**`Annotations: 0`**、**`Predictions: 0`** —— 共成功导入 **117 张**手写表单任务。
- 表格中自动出现了 **`form`** 列，但此时类型标注为 **`str`**，单元格里只显示了截断的纯文本 URL 字符串。这是因为**尚未配置标注界面（Labeling Setup）**，Label Studio 还不知道该把 `form` 列当作图片来渲染。

---

## 6. 构建与使用 Label Studio 标注界面（09:15–13:17）

### 6.1 进入标注界面配置并选用官方模板

此时直接点击任务列表中的任意一行，会弹出引导提示框：**"You're almost there! Before you can annotate the data, set up labeling configuration"**。

![尚未配置标注界面时弹出的 You're almost there 提示弹窗](slides/21_setup_prompt_modal.webp)

点击蓝色的 **Go to setup** 按钮，进入 **Settings → Labeling Interface** 页面：

![空的 Labeling Interface 配置页与默认代码编辑器](slides/22_labeling_interface_empty_dsl.webp)

Label Studio 的标注界面由一套类似 HTML/XML 的声明式配置语言定义，支持在 **Code（代码模式）** 和 **Visual（可视化模式）** 之间自由切换。与其从空白开始手写，不如点击左上角的 **Browse Templates（浏览模板）** 从官方模板出发改造：

![Label Studio 模板库：在 Computer Vision 分类中选择 Optical Character Recognition 模板](slides/23_browse_templates_ocr.webp)

模板库涵盖了 Computer Vision、Natural Language Processing、Audio/Speech Processing、Conversational AI、Ranking & Scoring、Structured Data Parsing、Time Series Analysis、Videos 等丰富场景。我们在 **Computer Vision** 下选择 **Optical Character Recognition（光学字符识别）** 模板。

### 6.2 在 Visual 模式下定制标签与缩放旋转控件

加载模板后，界面切换到 **Visual** 编辑视图，右侧实时呈现带有示例航空照片的 **UI Preview**：

![加载 Optical Character Recognition 默认模板后的 Visual 配置与预览界面](slides/24_ocr_default_template.webp)

讲师对照我们的手写表单任务，依次进行了三项关键定制：
1. **确认图像字段绑定**：**`Use image from field`** 已自动选中 **`$form`**（与 CSV 列名一致）。
2. **精简并替换标签**：模板默认自带 `Text` 和 `Handwriting` 两个标签；由于我们的表单任务只需要框选并转录每一行手写文字，讲师删掉了这两个默认标签，在 `Add label names` 中添加单个标签 **`Line`**。

![将默认标签替换为单个 Line 标签并在右侧预览区测试框选](slides/25_custom_line_label.webp)

3. **在预览区测试交互，开启缩放与旋转控件**：
   - 在右侧预览区尝试拉框并查看下方出现的 **`Recognized Text`** 转录框后，讲师注意到手写扫描表单字迹可能偏小或存在旋转/倒置，因此必须给标注员提供顺手的画布操作工具。

![预览区查看框选后的转录输入框与下方未开启的缩放旋转设置](slides/26_preview_zoom_and_transcription.webp)

   - 向下滚动到 **Configure settings**，勾选全部三项画布控制选项：
     - **`Allow image zoom (ctrl+wheel)`**（允许 Ctrl + 滚轮缩放）
     - **`Show controls to zoom in and out`**（显示放大/缩小按钮）
     - **`Show controls to rotate image`**（显示图像旋转按钮）
   - 保持 `Width of region borders: 1` 与 `Display labels: bottom`，然后点击右下角蓝色 **Save** 保存配置！

![勾选缩放与旋转控件后点击 Save 保存标注界面配置](slides/27_configure_zoom_rotate_save.webp)

### 6.3 验证缩略图渲染并进入真实试标

保存后返回任务列表页，立刻看到显著变化：

![配置界面后任务列表中的 form 列自动渲染为图像缩略图](slides/28_tasks_with_thumbnails.webp)

- **`form` 列的类型标签从 `str` 变成了 `img`**，每一条任务都直接渲染出了对应手写表单的高清缩略图！

讲师点开 **Task #4**（这是一张来自维基百科 `Information` 词条的手写表单）进行真实试标（Dogfooding）：

![进入任务 4 的标注工作台，完整显示手写表单](slides/29_annotation_ui_blank_form.webp)

**第一步：使用矩形框（Rectangle）框选第一行手写文字**
- 点击底部 **`Line`** 标签（或直接按快捷键 **`1`**），在第一行手写文字 *"Information is the resolution of uncertainty; it is that"* 外围拉出一个紧贴笔画的红色矩形框：

![为第一行手写文字绘制矩形边界框](slides/30_draw_first_line_bbox.webp)

**第二步：在右侧转录框中输入该行对应的文本**
- 框选完成后，右侧 **`Regions 1`** 面板中立刻出现第 1 个区域的 **`Recognized Text`** 输入框，标注员可以在此逐字录入该行手写内容（注意这里也会立刻遇到真实标注的细微抉择，例如印刷提示里是分号 `;`，手写者写得更像逗号 `,`，到底该怎么标？）：

![在右侧文本框中准备输入第一行手写内容的转录文本](slides/31_enter_line_transcription.webp)

**第三步：试标过程中暴露隐患——默认模板竟包含多边形工具（Polygon）！**
- 讲师在画布右侧工具栏中注意到了矩形工具下方的**多边形工具（Polygon）**，并亲自用多边形工具框选了第三行手写文字（*"is thus that which specifies the nature of that entity,"*）做演示：

![试标过程中发现默认模板同时开启了矩形和多边形标注工具](slides/32_polygon_tool_discovered.webp)

- 此时右侧面板显示 **`Regions 2`**：第 1 个区域图标是矩形，第 2 个区域图标是多边形！
- **为什么这是一个严重的数据工程隐患？**
  - 如果下游模型训练代码（例如裁剪矩形行图像送入识别网络）只预期矩形框坐标，一旦标注员误点或混用了多边形工具，导出的标注 JSON 就会混杂不同几何结构的数据，导致下游数据管线崩溃或标注标准不统一。
  - **最好的解决方法不是口头叮嘱标注员「别点多边形」，而是直接从标注界面中彻底删掉多边形工具！**

讲师立刻点击右上角的 **Settings** 按钮，回去迭代改进标注界面：

![完成多行试标后点击右上角 Settings 准备迭代优化标注界面](slides/33_multiline_annotated_go_settings.webp)

### 6.4 切入 Code 模式删除多余工具，并编写标注规范（Instructions）

回到 **Settings → Labeling Interface**，将顶部切换为 **Code** 模式，查看底层完整的 XML 配置：

![切换到 Code 模式查看底层 Label Studio XML 配置代码](slides/34_labeling_interface_xml_code.webp)

屏幕上的完整 XML 配置如下：

```xml
<View>
  <Image name="image" value="$form" zoom="true" zoomControl="true" rotateControl="true"/>

  <Labels name="label" toName="image">


    <Label value="Line" background="#FFA39E"/>
  </Labels>

  <Rectangle name="bbox" toName="image" strokeWidth="3"/>
  <Polygon name="poly" toName="image" strokeWidth="3"/>

  <TextArea name="transcription" toName="image" editable="true" perRegion="true" required="true" maxSubmissions="1" rows="5" placeholder="Recognized Text" displayMode="region-list"/>
</View>
```

逐行解析这份配置的关键属性：
- `<Image name="image" value="$form" zoom="true" zoomControl="true" rotateControl="true"/>`：读取 `$form` 图像并启用缩放、缩放控件与旋转控件。
- `<Labels name="label" toName="image">`：定义绑定到 `image` 的标签 `Line`（背景色 `#FFA39E`）。
- `<Rectangle name="bbox" toName="image" strokeWidth="3"/>`：矩形框工具（边框线宽 3）。
- `<Polygon name="poly" toName="image" strokeWidth="3"/>`：**罪魁祸首——多边形工具**！
- `<TextArea name="transcription" toName="image" editable="true" perRegion="true" required="true" maxSubmissions="1" rows="5" placeholder="Recognized Text" displayMode="region-list"/>`：与每个标注区域一一绑定（`perRegion="true"`）、必填（`required="true"`）、最多提交 1 条转录（`maxSubmissions="1"`）且显示在右侧区域列表（`displayMode="region-list"`）的文本框。

在 Code 模式中，**直接高亮选中第 10 行 `<Polygon name="poly" toName="image" strokeWidth="3"/>` 并删除**，点击 **Save** 后，画布工具栏里的多边形按钮就会彻底消失：

![在 Code 模式中高亮选中准备删除的 Polygon 标签行](slides/35_highlight_delete_polygon_line.webp)

紧接着，讲师点击左侧菜单中的 **Instructions** 标签页，展示如何给标注员编写清晰的标注规范：

![Settings 下的 Instructions 标签页：开启 Show before labeling 并填写标注指南](slides/36_labeling_instructions_tab.webp)

- 打开 **`Show before labeling`** 开关，在下方文本框写明操作准则与边界情况处理规则（如：只框选手写段落而不框顶部印刷体提示词、遇到拼写错误或涂改词是按原样抄写还是按印刷体纠正、标点符号如何处理、上下行笔画交叉时如何拉框等）。
- 这样每次标注员开始任务前都会看到这份指南，显著提升多人协作时的标注一致性（Inter-annotator Agreement）。

---

## 7. 课后练习与实验环境清理（13:17–15:16）

### 7.1 两道分级课后练习（Exercises）

回到 Notebook，讲师布置了两道由浅入深的课后练习：

![Notebook 中的 Exercises 课后练习页面](slides/37_exercises_notebook.webp)

1. **🌟 练习一：在 Label Studio 中至少亲手标注 5 页数据（Label at least five pages of data in Label Studio）**
   - 按照视频演示完成标注界面搭建，并亲手标完至少 **5 张**表单。
   - **核心考察点**：在亲手标注的过程中密切观察数据本身——**有哪些意料之外的歧义或边界情况（edge cases）？你会如何制定规则解决它们？** 决策时要始终结合**下游模型的预期行为**以及**生产环境中真实输入数据的分布**来权衡。
   - 讲师特别点名了三页极具代表性的样本供大家重点观察（问题从非常明显到非常微妙）：**#24、#35、#97**。

2. **🌟🌟 练习二：将 Amazon S3 直接接入 Label Studio（Hook up S3 directly to Label Studio）**
   - 除了通过上传 `manifest.csv` 导入外，Label Studio 原生支持在 **Settings → Cloud Storage** 中直接对接 S3 存储桶实现云端数据同步。
   - 虽然需要注册一个 AWS 账号（本练习不会产生任何付费），但因为 FSDL 数据桶是公开可读的，**无需配置 IAM 权限、预签名 URL（pre-signed URLs）或 Session Token**。
   - 关键配置参数：
     - Region：**`us-west-2`**
     - Bucket Name：**`fsdl-public-assets`**
     - Bucket Prefix：**`fsdl_handwriting_20190302`**
     - File Filter Regex：匹配所有以 **`.jpg`** 结尾的文件。

### 7.2 实验环境清理（Teardown）

最后是 **Teardown** 单元格，用于将本地开发环境从临时安装的 Label Studio 恢复为课程标准依赖状态：

![Notebook 中的 Teardown 环境清理代码单元](slides/38_teardown_notebook.webp)

屏幕上的完整代码：

```python
import os
import sys

in_colab = "google.colab" in sys.modules
done_with_label_studio = True

if done_with_label_studio:
    if not in_colab:  # colab environments are ephemeral, no need to clean up
        if "Makefile" in os.listdir():
            !make pip-tools-lint
        else:
            !cd ../ && make pip-tools
```

- **Colab vs 本地环境**：如果在 Google Colab 中运行（`in_colab == True`），由于 Colab 虚拟机本身是临时销毁的（ephemeral），无需手动清理依赖；如果是在本地机器上运行，则执行 `make pip-tools`（或 `make pip-tools-lint`）将依赖恢复到默认状态，以免 Label Studio 的严苛依赖影响后续实验。
- **数据备份提醒**：正因为 Colab 环境是临时的，**在关闭或重置 Colab 前，务必先在 Label Studio 中点击 Export 将标注结果导出保存到本地**！

---

## 8. 工程经验总结

1. **原始大文件与标注元数据彻底解耦（S3 + Manifest 模式）**
   - 原始图像/音视频始终留在 S3 等持久化对象存储中，标注平台只导入轻量的 URL 清单（`manifest.csv`）或通过 Cloud Storage 直连。标注结果以轻量结构化文本（JSON）保存，避免大文件在多系统间冗余拷贝。

2. **用细粒度标注驱动合成数据，低成本突破小样本瓶颈**
   - 当真实标注数据稀缺（如 IAM 仅约 1500 张表单）时，利用已有的细粒度行级标注，在 PyTorch `Dataset.__getitem__` 中**按需即时（on-the-fly）拼接合成段落**，既不占用额外磁盘空间，又能为模型提供近乎无限的排版与笔迹组合。同时要牢记合成数据与真实分布之间存在差距，不可完全替代真实标注与真实评估集。

3. **把标注工具当成独立「应用（Application）」而非普通 Python「库（Library）」部署**
   - 像 Label Studio 这类自带复杂 Web 后端与严苛依赖版本的平台，**生产中应当隔离部署在独立容器或服务器上**，不要和模型训练环境混装；配置账号密码与端口时，遵循 **12-Factor App** 规范使用环境变量注入。

4. **算法工程师必须亲自下场试标（Dogfooding）**
   - 永远不要没标过一张图就把界面丢给标注团队。亲自标完几行，就能立刻暴露「缺少缩放旋转控件」「默认模板多出 `<Polygon>` 工具」「手写标点与印刷提示词不一致」等真实痛点。

5. **用界面硬约束代替文档软要求**
   - 如果下游代码只接受矩形边界框，就直接进入 Label Studio 的 **Code 模式删掉 `<Polygon>` 标签**，从根源上杜绝混用几何类型的脏数据，比在规范里写十遍「请不要使用多边形工具」有效得多。

6. **标注规范（Instructions）要在真实数据边缘案例中迭代成型**
   - 结合真实样本中的疑难页面（如本课提到的 #24、#35、#97），把每一个模糊边界情况的判定原则写进 **Instructions** 并开启 **`Show before labeling`**，让标注决策始终服务于下游模型的最终生产表现。

---

## 9. 数字核对与口播勘误

以下关键数字、路径、标识符及字幕勘误均以视频画面与配套 Notebook 为准：

| 项目 | 核对结果（以屏幕为准） | 说明与出处 |
| :--- | :--- | :--- |
| **视频时长与分辨率** | 15:16（916 秒），1920×1080，30 fps | 视频源文件与元数据 |
| **IAM 原始表单总数** | 约 **1500（~1500）** 张 | Notebook 合成段落小节文字说明 |
| **S3 存储桶与目录前缀** | Bucket：`fsdl-public-assets`，Prefix：`fsdl_handwriting_20190302`，Region：`us-west-2` | 代码单元与练习二配置参数 |
| **Notebook 预览表单编号** | **`idx = 117`**（`page-117.jpg`，显示宽度 `width=360`） | 画面 `08_s3_raw_form_preview.jpg` |
| **Label Studio 端口与凭据** | 端口 **`8081`**，用户名 `fsdl@localhost`，密码 `pancakes` | 画面 `09`、`11`、`13` |
| **演示中的 ngrok 公网域名** | Notebook 启动单元打印 `https://e42ab151c5ad.ngrok.io`；浏览器已打开标签页地址栏为 `https://ad9aacae92d3.ngrok.io` | 讲师在剪辑录屏时使用了提前启动好的 Label Studio 会话标签页 |
| **导入的任务总数** | **117**（界面显示 `Tasks: 117 / 117`，`Annotations: 0`，`Predictions: 0`） | 画面 `20_imported_tasks_list.jpg` |
| **试标演示的任务编号** | **Task #4**（地址栏 `task=4`，文本源自维基百科 `Information` 词条） | 画面 `29`–`33` |
| **XML 与 Visual 关键数值** | Visual 默认边框宽 `1`；Code XML 中 `strokeWidth="3"`、`maxSubmissions="1"`、`rows="5"`、`background="#FFA39E"` | 画面 `25`–`27`、`34`–`35` |
| **练习一要求与重点样本号** | 至少标注 **5** 页；重点观察页面 **#24、#35、#97** | 画面 `37_exercises_notebook.jpg` |
| **自动字幕专名勘误** | 自动字幕常将 `ngrok` 识别为 `n grok`/`enrock`、`IAM` 识别为 `I am`、`boto3` 识别为 `photo 3`、`pyngrok` 拆分误拼 | 正文所有专名与代码均已按屏幕画面与 Notebook 统一修正 |
