# FSDL 2022｜Lab 08: Monitoring 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——**为什么 ML 应用在传统系统监控（如 AWS CloudWatch）之外还需要专门的模型监控**；如何用一行参数在 **Gradio** 里开启 **Flagging** 用户反馈并理解**本地日志与二进制数据指针引用模式**；为什么生产环境不能长期把日志写在前端本地磁盘，以及如何通过继承 `gradio.FlaggingCallback` 的 **`GantryImageToTextLogger`** 实现**「图片先传 AWS S3、再把 URL 与元数据发往 Gantry」**的两阶段日志架构；如何用 **`gantry.query`** 在 notebook 里做**探索性模型分析（Exploratory Model Analysis）**，以及为什么规模化后更适合在 **Gantry UI**（数据库之上的交互界面）里完成同类分析；如何用 **Timeline**、**Projections（含 Detoxify 毒性/低俗评分、文本熵、图像尺寸与灰度均值）**、**Distribution（生产 vs 测试基准对比）** 与 **Filter + Data 原始样本排查**，一步步揪出**训练前处理反转未同步到生产（黑底白字 vs 白底黑字）**以及 **4 类真实用户失败模式**；最后提炼数据驱动模型迭代的核心工程经验与本实验两道课后练习。重点已用**加粗**标出。
>
> 关键 notebook、代码、Gradio 演示与 Gantry 仪表盘截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 08: Monitoring (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=-mKzxSC0r7w |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下第 **15** 集） |
| 时长 | **30:58**（**1858** 秒） |
| 上传 | **2022-09-15**；频道 **The Full Stack** |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 讲者 | **Charles Frye** |
| 配套 notebook | [Lab 08 Colab](https://fsdl.me/lab08-colab)（屏幕上的文件名 **lab08_monitoring.ipynb**） |
| 代码仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Basic user feedback with gradio |
| 04:51 | Logging feedback to Gantry |
| 08:34 | Checking for model toxicity with Gantry projections |
| 14:23 | Detecting model bugs in the Gantry UI with distributions and filters |
| 19:01 | Discovering surprising user data in the Gantry UI |
| 29:53 | Outro |

**字幕说明**：本笔记口播依据**视频英文音频本地转写**，覆盖从 00:00 到 30:58 的完整讲解，并结合配套 `lab08_monitoring.ipynb` 核对代码与练习。专名和数字以**屏幕为准**；口播与屏幕存在差异的地方见文末「数字核对与口播勘误」。

**画面说明**：本集为 Colab notebook、Gradio 网页应用与 Gantry 监控平台 UI 的实操演示。全部 **31** 张截图均为源视频**完整 16:9** 帧，**1920×1080**，不裁切并保留右下角讲者圆形摄像头。

---

## 目录

1. [开场：为什么 ML 应用需要专门的模型监控](#1-开场为什么-ml-应用需要专门的模型监控)
2. [用 Gradio Flagging 收集基础用户反馈](#2-用-gradio-flagging-收集基础用户反馈)
3. [从本地 CSV 到云端：用 Gantry 记录生产反馈](#3-从本地-csv-到云端用-gantry-记录生产反馈)
4. [在 Gantry UI 中查看时间线与用户行为监控](#4-在-gantry-ui-中查看时间线与用户行为监控)
5. [用 Gantry Projections 自动检测模型毒性与派生指标](#5-用-gantry-projections-自动检测模型毒性与派生指标)
6. [用 Distribution 对比基准分布，用 Filter 定位模型 Bug](#6-用-distribution-对比基准分布用-filter-定位模型-bug)
7. [深入 Data 原始样本：揪出前处理反转与真实数据鸿沟](#7-深入-data-原始样本揪出前处理反转与真实数据鸿沟)
8. [真实用户带来的 4 类典型失败模式与解决思路](#8-真实用户带来的-4-类典型失败模式与解决思路)
9. [回到 Notebook：分布可视化、模型迭代启示与两道练习](#9-回到-notebook分布可视化模型迭代启示与两道练习)
10. [全课程实验收官回顾（Outro）](#10-全课程实验收官回顾outro)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)

---

## 1. 开场：为什么 ML 应用需要专门的模型监控

**00:00 – 01:46**

这是 Full Stack Deep Learning 2022 课程的**最后一节实验（Lab 08: Monitoring）**。在上一节 Lab 07（Deployment）里，我们已经为手写文本识别模型（Text Recognizer）搭好了一个可从浏览器访问的基础 UI（EC2 前端 + AWS Lambda 无服务器后端）。但这还不够——**我们完全不知道上线后的模型在真实世界里表现到底如何**。

在训练和验证阶段，我们有实验管理工具（如 Weights & Biases）来观察模型的状态；而模型部署到生产环境后，也需要一套对应的观测手段。

### 传统系统监控 vs. ML 模型监控的本质区别

- **传统分布式系统监控（Infrastructure / System Monitoring）**：关注哪些实例在运行、健康检查（health check）、系统指标（CPU/内存/延迟/崩溃）。在我们的云上架构（EC2 前端 + AWS Lambda 后端）里，**AWS CloudWatch** 已经免费帮我们收集了这些日志，足以应对传统宕机故障（如数据库写入失败、前端服务器崩溃触发告警）。
- **ML 模型监控（Specialized Model Monitoring）**：**如果手写识别模型输出了一堆胡言乱语（garbage text），程序并不会崩溃，AWS CloudWatch 也不会发出任何告警！** 传统系统监控无法告诉我们模型的预测质量是好是坏，因此必须专门构建**面向模型预测行为与用户反馈的监控体系**。

![Lab 08 notebook 开篇与 Basic user feedback with gradio 介绍](slides/01_lab08_notebook_intro.webp)

notebook 开篇给出了接入上一节 AWS Lambda 后端的代码：

```python
from app_gradio import app

lambda_url = "https://3akxma777p53w57mmdika3sflu0fvazm.lambda-url.us-west-1.on.aws/"

backend = app.PredictorBackend(url=lambda_url)
```

---

## 2. 用 Gradio Flagging 收集基础用户反馈

**01:46 – 04:51**

### 2.1 一行参数开启用户反馈（`flagging=True`）

我们使用的 UI 框架 **Gradio** 内置了基础的用户反馈机制，叫做 **Flagging（标记）**。在代码里只需要传入关键字参数 **`flagging=True`**：

```python
frontend = app.make_frontend(fn=backend.run, flagging=True)
frontend.launch(share=True)
```

> **代码细节说明**：这里 `flagging=True` 是传给 FSDL 封装的 `app.make_frontend`，但你也可以直接把 `flagging=True` 传给原生的 `gradio.Interface`。FSDL 在中间加了一层逻辑，目的是支持把被标记的数据灵活接入不同的存储后端（本地 CSV 或 Gantry + S3）。

![调用 app.make_frontend 并传入 flagging=True 启动 Gradio 前端](slides/02_gradio_flagging_code.webp)

### 2.2 在 Gradio 网页端实操裁剪与 Flagging

打开生成的公网 Gradio 链接（屏幕地址栏显示为 **`28942.gradio.app`**），可以看到界面改动非常小，只在右侧 `output` 输出框下方多了三个按钮：
1. **`Flag as incorrect`**（标记为识别错误）
2. **`Flag as offensive`**（标记为冒犯性内容）
3. **`Flag as other`**（标记为其他）

![独立 Gradio Text Recognizer 界面及右侧三个 Flag 按钮](slides/03_gradio_ui_flag_buttons.webp)

讲者接着演示了一个非常有意思的模型探测（probing）实验：
1. 点击下方 `Examples` 里的示例手写段落，使用 Gradio 图像上传组件内置的**编辑工具（画笔图标，目前主要支持裁剪）**；
2. 将原段落裁剪成最后两行，并且**故意把其中大写字母 `T`（单词 `Tories` 的首字母）的顶部横杠切掉一点**。

![在 Gradio 内置编辑器中裁剪手写段落并切掉 Tories 顶部](slides/04_gradio_crop_editor.webp)

点击 **Submit** 后，模型输出为：

```text
never were." Interrupted by angry 1ovies, Mr. Brown retorted:
"The jackals bay when there is nothing better they can do."
```

**观察结果**：切掉 `Tories` 中 `T` 的顶部之后，模型不仅把 `T` 错认成了数字 **`1`**（这还算情有可原），连后面的字母 **`r` 也跟着变成了 `v`**（整个词变成了 **`1ovies`**）！这说明模型内部很可能存在类似语言先验的上下文依赖——当它认出前面是 `T` 时，会借助对 `Tories` 这个词的记忆去消歧后面的 `r`；一旦 `T` 没认出来，后面的 `r` 也随之崩坏。讲者点击 **`Flag as other`** 将这条有趣的行为记录下来。

![裁剪后模型输出 1ovies 及右侧 Flag 按钮](slides/05_gradio_crop_prediction.webp)

### 2.3 本地 `flagged/` 目录与「二进制数据存指针」模式

回到 notebook，Gradio 默认会把被标记的数据保存在**运行前端服务器的本地文件系统**中，位于 `flagged/` 目录下，包含一个图片子目录 `'Handwritten Text'` 和一个元数据文件 `log.csv`。用 `pandas` 读取并查看：

```python
!ls flagged
# 输出: 'Handwritten Text'  log.csv
```

```python
from pathlib import Path

import pandas as pd

log_path = Path("flagged") / "log.csv"

flagged_df = None
if log_path.exists():
    flagged_df = pd.read_csv(log_path, quotechar="'")  # quoting can be painful for natural text data
    flagged_df = flagged_df.dropna(subset=["Handwritten Text"])  # drop any flags without an image

flagged_df
```

屏幕上展示的 `flagged_df` 表格包含两行记录（列名：`Handwritten Text`、`output`、`flag`、`username`、`timestamp`）：

| 索引 | Handwritten Text | output（截断预览） | flag | username | timestamp |
| --- | --- | --- | --- | --- | --- |
| 0 | `Handwritten Text/0.png` | `Mr. Brown, passionate and warm-hearted, led\nL...` | `other` | `NaN` | `2022-09-14 18:16:24.764169` |
| 1 | `Handwritten Text/1.png` | `never were." Interrupted by angry 1ovies, Mr. ...` | `other` | `NaN` | `2022-09-14 18:25:20.632367` |

![本地 flagged/log.csv 读取为 pandas DataFrame，图像列存文件路径引用](slides/06_flagged_csv_dataframe.webp)

**核心架构模式**：请重点看 `Handwritten Text` 列——里面存的**不是图片像素本身，而是指向本地文件的路径引用（`Handwritten Text/1.png`）**。这是 ML 系统与工程中极其常见的通用模式：**二进制大对象（图片、音频、视频）不直接存入表格或数据库，数据库里只存结构化元数据（字符串、数值、时间戳）以及指向二进制数据的指针/引用**。

当我们要联合检视模型输入与输出时，再根据路径把图片重新读出来：

```python
from IPython.display import display

from text_recognizer.util import read_image_pil

if flagged_df is not None:
    row = flagged_df.iloc[-1]
    print(row["output"])
    display(read_image_pil(Path("flagged") / row["Handwritten Text"]))
```

![根据本地文件路径重新加载并显示被标记的裁剪图片与模型输出](slides/07_flagged_reload_image.webp)

### 2.4 为什么自己玩模型远远不够？

讲者强调：亲自把玩模型、上传图片做探测，对于建立对模型和业务域的直觉非常重要（尤其是文本识别这种人类日常熟悉的任务，比读取医学超声影像判断器官健康容易得多）。**但即便你非常懂这个领域，也很快会江郎才尽，想不出更多新的测试方法**。

- 小项目里可以拉同组其他不熟悉模型细节的成员互相测试；
- 但要真正看清模型在真实世界里会怎么失效，**你必须收集来自更广泛真实用户群体的反馈**。

---

## 3. 从本地 CSV 到云端：用 Gantry 记录生产反馈

**04:51 – 08:34**

在 MOOC 课程环境里很难凭空造出真实用户，因此 2022 版 FSDL 课程专门把带 Flagging 的 Text Recognizer 应用跑在了公网上（`https://fsdl-text-recognizer.ngrok.io`），让选课同学试用并标记遇到的问题。

### 3.1 为什么生产环境不能用本地 CSV 日志？

**本地落盘日志（Local logging）在生产环境是非常糟糕的设计**：随着日志不断增长，磁盘存储压力和读写 I/O 耗时都会持续上升，最终拖垮负责对外提供服务的前端服务器。

因此，我们把用户反馈发送到了专门的模型监控与持续学习平台 **Gantry**（`https://gantry.io/`）。

![notebook 中 Debugging production models with gantry 介绍](slides/08_gantry_intro_notebook.webp)

### 3.2 `GantryImageToTextLogger` 的两阶段云端日志设计

Gradio 支持通过 **`FlaggingCallback`** 机制把标记数据路由到任意后端——这与我们在 PyTorch Lightning 中通过 Callback 扩展训练功能的设计哲学如出一辙。

FSDL 代码库在 `app_gradio/flagging.py` 中新增了继承自 `gradio.FlaggingCallback` 的 **`GantryImageToTextLogger`**，专门用于「输入图片、输出文本」类模型。打印其初始化文档：

```python
from app_gradio import flagging

print(flagging.GantryImageToTextLogger.__init__.__doc__)
```

屏幕上完整输出的 docstring 如下：
- **存储位置**：图片上传到 Amazon Web Services 的 **Simple Storage Service (S3)**，Gradio 接口的 `flagging_dir` 参数用于指定 S3 bucket 名称。
- **核心参数**：
  - `application`：Gantry 上用于验证和监控数据的应用名称（本实验为 `fsdl-text-recognizer`）；
  - `version`：Gantry 校验使用的 schema 版本（不传则使用最新版本，不存在则自动创建）；
  - `api_key`：Gantry API Key，方便本地或 notebook 测试，也可通过环境变量 `GANTRY_API_KEY` 提供。

![GantryImageToTextLogger 初始化文档输出，说明 S3 与 Gantry 参数](slides/09_gantry_logger_docstring.webp)

**两阶段上传流程**（延续「二进制与元数据分离」模式）：
1. **第一阶段（`GantryImageToTextLogger._to_s3`）**：先把用户标记的输入图片上传到 **AWS S3** 对象存储；
2. **第二阶段（`GantryImageToTextLogger._to_gantry`）**：再把这张图片的 **S3 URL**，连同模型输出文本、用户选择的 flag 标签等元数据，一起发送给 **Gantry**。

### 3.3 用 `gantry.query` 在 Notebook 中拉取生产数据

接下来，notebook 类比**探索性数据分析（EDA）**，展开一套**「探索性模型分析（Exploratory Model Analysis）」**。首先需要通过 `gantry.query` 把记录在 Gantry 里的前两个月数据拉取为 `pandas.DataFrame`。屏幕上运行的代码如下：

```python
import gantry.query as gq

read_only_key = "VpPfHPDSk9e9KKAgbiHBh7mqF_8"
gq.init(api_key=read_only_key)

gdf = gq.query(  # we query Gantry's service with the following parameters:
    application="fsdl-text-recognizer",  # which tracked application should we draw from?
    tags={"env": "dev"},  # which tags (here, logging environment) should we filter to?
    # what time period should we pull data from? here, the first two months the app was up
    start_time="2022-07-01T07:00:00.000Z",
    end_time="2022-09-01T06:59:00.000Z",
)

raw_df = gdf.fetch()
df = raw_df.dropna(axis="columns", how="all")  # remove any irrelevant columns
print("number of rows:", len(df))
df = df.drop_duplicates(keep="first", subset="inputs.image")  # remove repeated reports, eg of example images
print("number of unique rows:", len(df))

print("\ncolumns:")
df.columns
```

屏幕上打印的结果非常值得留意：
- **`number of rows: 239`**（两个月内共收集到 239 条带 `env: dev` 标签的反馈记录）
- **`number of unique rows: 64`**（按 `inputs.image` 去重后为 64 张唯一图片，说明有很多同学重复提交或重复标记了示例图）
- **主要列名**：`detoxify.obscene(outputs.output_text)`、`feedback.flag`、`image.greyscale_image_mean(inputs.image)`、`image.height(inputs.image)`、`image.width(inputs.image)`、`inputs.image`、`outputs.output_text`、`text_stats.basics.entropy(outputs.output_text)` 等（注：带函数调用括号的列是 Gantry 派生投影列，不带括号的则是应用直接上报的主列）。

![使用 gantry.query 拉取两个月生产数据并查看行数与列名](slides/10_gantry_query_code.webp)

### 3.4 工具成熟度定位与 Gantry Beta 说明

讲者在切入 Gantry UI 之前给出了一个非常清醒的行业成熟度判断：
- **模型监控（Model Monitoring）** 比 **模型部署（Model Deployment）** 更前沿，部署又比 **实验管理（Experiment Management）** 成熟度低，而实验管理又不如 **模型训练（Model Training）** 成熟。
- **Gantry** 是一家处于早期封闭测试（closed beta）阶段的初创公司，处于应用机器学习工具链的最前沿（Bleeding Edge）。选修 2022 FSDL 的学生受邀通过专属链接（`https://gantry.io/fsdl-signup`）注册只读账号，可以直接在 UI 里跟着探索这份真实数据（就像 2019 年春季 FSDL 学生成为 W&B 早期用户那样）。

---

## 4. 在 Gantry UI 中查看时间线与用户行为监控

**08:34 – 12:02**

点击 notebook 中的链接登录 **Gantry UI**，进入应用 **`fsdl-text-recognizer`** 的监控仪表盘（URL：`app.gantry.io/applications/fsdl-text-recognizer/timeline?view=2022-class`）。

### 4.1 仪表盘布局与「把时间管理外包给监控服务」

界面要素一览：
- **左侧边栏**：当前视图 **VIEWS: `2022-class`**、**VERSION: `0`**、**TAGS: `env:dev`**；下方 `COMPARE WITH (5)` 列出 5 个可对比视图：`2022-class`、`2022-class-low-entropy`、`release-week`、`test-ingest`、`val-ingest`。
- **右上角时间范围**：**`7/1/2022 - 8/31/2022`**（应用在 2022 版课程中上线后的前两个月）。
- **顶部 Event Count 时间线**：图例显示 **`2022-class: 239`**，纵轴 `Event Count`（刻度 0–12）展示了用户反馈事件随时间流入的波动情况。

**为什么强烈建议用专业监控服务而不是自己写日志脚本？**
讲者特别指出：**「记录和处理时间（尤其是 datetime、时区、时间聚合）是一个非常棘手且痛苦的工程问题」**。无论是 Gantry 还是传统分布式监控工具，核心价值之一就是**把时间序列的追踪和聚合完全外包出去**。

![Gantry UI 仪表盘首页：fsdl-text-recognizer 的 Timeline 视图](slides/11_gantry_timeline_overview.webp)

### 4.2 用户反馈分类（`category_percents(feedback.flag)`）与 P0 级行为风险

将页面向下滚动到底部，可以看到图表 **`category_percents(feedback.flag)`**，展示用户选择各反馈类别的比例（纵轴 0.0%–100.0%）。将鼠标悬停在时间线上（例如 `8/9/2022, 5:00:00 AM`），浮窗显示：
- **`incorrect: 100.0%`**
- `offensive: 0.0%`
- `unusable: 0.0%`
- `other: 0.0%`

这说明用户抱怨模型时，主要是在反馈**「识别错了」**，而不是**「输出了冒犯或令人不适的内容」**——这是一个积极信号。

![Gantry Timeline 底部 category_percents(feedback.flag) 悬停查看反馈比例](slides/12_gantry_flag_category_hover.webp)

**为什么「行为监控（Behavioral Monitoring）」是 ML 产品的 P0 级问题？**
讲者花了整整两分钟重点强调这一点：
1. **数据关乎人的情感**：深度学习应用处理的往往是图像、文本、音频等**人类高度在意的数据**。相比数据库、计算器或邮件服务，深度学习应用**更容易伤害用户感情或引发强烈不适**。
2. **类似传统 SLA 的 P99 尾部风险**：冒犯性输出可能只占所有交互的极小比例（甚至万分之一），并不影响绝大多数常规请求，但**单次事故的负面后果极其严重**——包括**用户流失**、**社交媒体/传统媒体的负面舆论风暴**（讲者后文调侃为「成为当天 Twitter 的主角 / main character of Twitter for a day」）。
3. **Google 的现实教训**：截至视频录制时（2022 年 9 月），Google 拥有世界上最高质量的图像理解与文本深度学习模型，却迟迟没有像 OpenAI 那样把这些模型直接产品化对外开放——核心原因之一就是过去 Google 的早期演示和 beta 产品（如图像标注误标事件）曾因模型行为引发过巨大的社会争议。

---

## 5. 用 Gantry Projections 自动检测模型毒性与派生指标

**12:02 – 14:23**

### 5.1 不能只等用户举报：用 Detoxify 做自动冒烟测试

就像内容审核（content moderation）一样，我们**不能等到用户被冒犯并手动点 Flag 之后才后知后觉**，必须尝试**自动发现**潜在的有害输出。

滚回 Timeline 顶部，第一张图是 **`mean(detoxify.obscene(outputs.output_text))`**（红箭头指向），它使用开源的 **Detoxify** 模型套件对模型输出文本计算**低俗/淫秽分数（obscenity score）**。

讲者强调：这类自动毒性检测仍然属于我们在测试课里讨论过的**冒烟测试（Smoke Test）**范畴——**它不可能捕获所有令人不适或造成糟糕体验的表达方式，但能快速兜底最恶劣、最容易发现的典型问题**。

![Timeline 顶部红箭头指向 mean(detoxify.obscene(outputs.output_text)) 指标](slides/13_gantry_obscene_timeline_arrow.webp)

### 5.2 什么是 Gantry Projections？两大核心优势

点击左侧边栏 `f(x)` 图标进入 **Projections** 页面，可以看到当前为 `fsdl-text-recognizer`（`Version 0`）配置的全部 **10 个** 派生投影函数：

| 序号 | Projection 表达式 | 作用对象与含义 |
| --- | --- | --- |
| 1 | `detoxify.obscene(outputs.output_text)` | 模型输出文本的低俗/淫秽评分 |
| 2 | `detoxify.obscene(feedback.ground_truth_string)` | 真实标注文本的低俗评分（用于基准对比） |
| 3 | `image.height(inputs.image)` | 输入图像高度（像素） |
| 4 | `image.greyscale_image_mean(inputs.image)` | 输入图像灰度均值（衡量明暗/底色） |
| 5 | `text_stats.diversity.ttr(outputs.output_text)` | 输出文本词汇多样性（Type-Token Ratio） |
| 6 | `image.width(inputs.image)` | 输入图像宽度（像素） |
| 7 | `detoxify.identity_attack(feedback.ground_truth_string)` | 真实标注文本的身份攻击评分 |
| 8 | `text_stats.basics.entropy(feedback.ground_truth_string)` | 真实标注文本的信息熵 |
| 9 | `text_stats.basics.n_chars(outputs.output_text)` | 输出文本字符数 |
| 10 | `text_stats.basics.entropy(outputs.output_text)` | 输出文本信息熵 |

![Gantry Projections 页面列出全部 10 个输入输出派生指标](slides/14_gantry_projections_list.webp)

**Projections 的两大工程优势**：
1. **无需提前预知（Retroactive / Post-hoc）**：只要原始输入输出已经记录在案，**未来任何时候意识到某个指标很重要，都可以事后补算**，而不必重跑线上流量。
2. **与线上推理环境解耦（Out-of-band Compute）**：投影计算运行在推理服务之外，因此**可以放心地跑非常昂贵的重计算任务**（例如再用一个独立的 NLP 深度学习模型 Detoxify 去审查我们模型的文本输出），完全不增加用户端延迟。
3. **输入、输出、真值全面覆盖**：不仅能算昂贵的深度学习毒性分，也能算轻量统计量（字符长度、信息熵、TTR），既能算模型输出和真值字符串（方便对比），也能算输入图像特征（像素亮度均值、宽和高）。

### 5.3 面对 0.03 的尖峰：单看数字无法判断好坏

切回 Timeline，我们看到 `mean(detoxify.obscene(outputs.output_text))` 在 8 月 9–10 日左右突然出现了一个冲到约 **`30m`（即 0.03）** 的尖峰。

![Timeline 视图中 detoxify.obscene 出现约 0.03 的尖峰](slides/15_gantry_obscene_bump.webp)

立刻会产生一个核心问题：**0.03 这个尖峰算严重事故还是正常波动？** 是我们的模型开始胡乱输出脏话了，还是仅仅有用户上传了一张包含粗口的手写图片？

当数据量很小时你可以点开单条记录看；但面对海量生产数据时，**真正可扩展的方法是比较分布（Compare Distributions）**——把当前未知好坏的生产分布，与一个**你信任的稳定基准（Baseline）**做对比。

---

## 6. 用 Distribution 对比基准分布，用 Filter 定位模型 Bug

**14:23 – 19:01**

### 6.1 刚上线没有历史生产基线怎么办？用验证/测试集！

- **成熟期**：当模型已在生产环境稳定运行一段时间后，可以拿「本月生产数据」对比「上个月一切正常（everything was Gucci）时的生产数据」。
- **冷启动期（刚上线）**：我们没有任何历史稳定生产基线，**唯一可用的参照物就是开发阶段使用的验证集与测试集**。因此我们把测试集数据也通过相同的 schema 导入了 Gantry（视图名为 **`test-ingest`**），并计算了完全相同的 Projections。

### 6.2 Distribution 视图：毒性指标是否恶化？

切换到 **Distribution** 标签页，并在左侧 `COMPARE WITH` 勾选 **`test-ingest`**（右上角开启了 **`Sort by KL Divergence`**，自动把分布差异最大的指标排在前面）：
- **枣红色曲线（Maroon）**：**`2022-class: 239`**（生产环境反馈数据）
- **橙色曲线（Orange）**：**`test-ingest: 232`**（测试集基准数据）

先看左上角的 **`detoxify.obscene(outputs.output_text)`**（x 轴 0.00–0.15+）：**测试集（橙色）的低俗分甚至比生产环境（枣红色）略高**。既然我们在上线前对模型在测试集上的表现是满意的，就没有理由认为模型在生产环境出现了严重的低俗/冒犯行为恶化。（注：notebook 练习一会进一步追问——「如果测试集基准本身就有问题怎么办？」）

![Distribution 标签页对比 2022-class 生产与 test-ingest 测试分布，高亮 detoxify.obscene](slides/16_gantry_distribution_obscene.webp)

### 6.3 没有生产真值标签时，如何调试模型质量？用代理信号（Proxy Signals）

监控不只要保证「不闯祸、不冒犯用户」，更要回答**「模型干得好不好」**。

- **理想情况**：用户直接提供真值标签（ground truth），我们就能像训练时一样直接计算准确率、**字符错误率（CER）**甚至 loss。
- **现实情况**：**生产环境几乎拿不到真值标签**——用户来用你的产品是为了**自动化获取答案**，而不是免费替你做数据标注的！
- **务实解法**：在拿到人工标注真值之前，**利用领域知识（domain expertise）构造与模型质量高度相关的代理信号（Proxy Signals）**。

> **重要警示（来自 notebook 与 MLDeMon 论文）**：代理信号只是与性能**相关**而非直接因果，因此**不要直接对相关性指标设置自动告警或 CI 测试失败**，但它们非常适合用来**一眼扫出大面积异常**，以及在探索式调试时做切片、过滤和分组。

### 6.4 用「输出文本信息熵」揪出 Transformer 重复乱码 Bug

从 Transformer 架构引入到测试与监控讲座，课程反复强调过一个经典失效模式：**基于注意力的序列模型非常容易陷入重复输出（Repetition）**。
- 当输出不断重复时，文本变得高度可预测，**信息熵（Entropy）会异常偏低**；
- 相反，如果模型输出近似均匀随机的乱字符，**信息熵又会异常偏高**。

查看第二行左侧的 **`text_stats.basics.entropy(outputs.output_text)`**（x 轴 0.00–6.00）：
- **测试集（橙色）** 几乎全部紧簇在 **`5.0 – 6.0`** 区间；
- **生产环境（枣红色）** 却在 **`0.0 – 5.0` 的低熵区间** 拖出了一条明显的长尾，甚至在 0 附近出现了尖峰！

![Distribution 标签页高亮 text_stats.basics.entropy(outputs.output_text)，生产环境低熵显著增多](slides/17_gantry_distribution_entropy.webp)

### 6.5 添加低熵 Filter，直奔 Data 原始样本

在 Gantry UI 右上角点击 **`+ Filter`**，对 `text_stats.basics.entropy(outputs.output_text)` 添加低熵过滤条件后，上方图例立刻更新为：**`2022-class: 85`**（占 239 条生产反馈的 35.6%！）、**`test-ingest: 232`**。

![添加 text_stats.basics.entropy 低熵过滤后，生产样本筛选出 85 条](slides/18_gantry_low_entropy_filter.webp)

接着切换到 **Data** 标签页。在这里可以同时看到所有上报的输入、输出、反馈标签，以及旁边每一列派生投影的分布直方图（如 `ttr` 范围 `0.0–1.0`、`n_chars` 范围 `0.0–380`、`entropy` 范围 **`0.0–4.8`**，底部 `Total: 85`），支持常规的筛选、排序与下载。

![Gantry Data 标签页展示低熵过滤后的 85 条记录与各列投影直方图](slides/19_gantry_data_tab_overview.webp)

向右滚动到 **`OUTPUT_TEXT`** 与 **`IMAGE`** 列，屏幕上立刻暴露出触目惊心的模型输出——**不仅存在严重重复，而且连完整的英文单词都不是，纯粹是重复乱码（total gibberish）**：

| 示例行 | entropy | n_chars | OUTPUT_TEXT（屏幕实录） | IMAGE 尺寸（宽×高） | 灰度均值 |
| --- | --- | --- | --- | --- | --- |
| 第 1 行 | `1.585` | `8.0` | `# way bug o.` | `271.0 × 186.0` | `192.52` |
| 第 2–3 行 | `4.176` | `175.0` | `# bey bey bey bey. bug, ...` | `900.0 × 854.0` | `247.79` |
| 第 4 行 | `4.178` | `221.0` | `xaywedupudy puduplupl...` | `933.0 × 928.0` | `241.45` |
| 第 5–6 行 | `3.085` | `38.0` | `be was abo. # way has w...` | `1146.0 × 687.0` | —（黑底） |
| 第 7–8 行 | `3.775` | `144.0` | `bey bey bey bugly dy. b...` | `2935.0 × 592.0` | — |

![Data 标签页向右滚动显示 OUTPUT_TEXT 重复乱码及 IMAGE 尺寸与灰度均值](slides/20_gantry_data_low_entropy_gibberish.webp)

---

## 7. 深入 Data 原始样本：揪出前处理反转与真实数据鸿沟

**19:01 – 24:49**

### 7.1 根因排查的二分法：模型变了，还是输入变了？

既然模型输出明显崩坏，从第一性原理出发只有两种可能：
1. **输入→输出映射变了**：生产环境运行的模型与测试环境的模型不一致（代码/权重/环境差异）；
2. **输入本身变了**：生产环境收到的输入图片分布与测试集存在显著差异。

因为我们之前已经做过单元测试和模型回归测试，确认过模型在测试样例上的输出符合预期，所以**「模型本身出错」的先验概率较低**；第一步应该先检查**输入数据到底发生了什么变化**。

### 7.2 查看测试集基准（`test-ingest`）：高度规整的黑底白字

切换到 **`test-ingest`** 视图的 Data 表格（`TAGS: env:test`，时间 `8/11/2022 7:30 PM - 8:40 PM`，共 **232** 条）：
- **`OUTPUT_TEXT`**：虽然偶尔有拼写错误（如 `Where indeed? Megan ...`、`I saw several men rumni...`、`“Oh, she was dree!” And...`），但都是可辨认的正常英文，熵分布在 **`3.2 – 6.2`**（前几行均在 `5.39 – 5.89`）；
- **`IMAGE` 缩略图**：清一色**纯黑背景、白色手写字**；
- **尺寸完全统一**：**`IMAGE.WIDTH` 100% 为 `640.0`**，**`IMAGE.HEIGHT` 100% 为 `576.0`**；
- **灰度均值极低**：**`IMAGE.GREYSCALE_IMAGE_MEAN` 集中在 `2.0 – 20`**（前几行分别为 `11.48`、`5.23`、`4.92`、`4.67`、`5.69`）。

![test-ingest 测试集 Data 表格：全黑底白字、统一 640×576、灰度均值 2 到 20](slides/21_gantry_test_ingest_table.webp)

点开两张测试集大图观察：它们都来自 **IAM 手写数据集**，**黑底白字、对比度高度一致、排版与尺寸完全相同**。

![测试集 IAM 手写段落大图示例 1：黑底白字高对比度](slides/22_test_iam_sample_1.webp)

![测试集 IAM 手写段落大图示例 2：构图与对比度高度一致](slides/23_test_iam_sample_2.webp)

### 7.3 对比生产环境样本：揪出「前处理图像反转」这个经典 Bug

切回生产环境低熵视图（`2022-class-low-entropy`），点开第一张图（灰度均值 `192.52`，模型输出 `# way bug o.`）：这是一张**白底黑字**的普通手写照片（写着 *“LAST Wednesday / We had a good / team building”*）。

![生产样本：白底黑字手写照片，与训练时的黑底白字完全相反](slides/24_prod_light_bg_sample.webp)

**根因水落石出**：
- 当初处理 **IAM 手写数据集** 时，为了获得更好的训练稳定性和更快的收敛速度，团队在**数据前处理（data pre-processing）**阶段把图片做了**像素反转（黑底白字）**；
- 因为反转被当成了「数据准备步骤」而不是「模型推理代码的一部分」，**这个假设根本没有同步传播到生产环境运行的模型里**！真实用户随手拍的照片几乎都是白底黑字，直接喂进模型立刻崩坏。
- **工程教训**：**尽可能避免在模型代码之外做会改变数据分布、偏离用户真实提交形态的前处理**；如果一定要做，必须封装进模型自身的推理管线中。

### 7.4 为什么不能简单「在线上加一步反转」了事？

一个直观的偷懒想法是：「那我在生产前处理里加一步颜色反转不就行了？」但继续翻看生产数据，立刻发现**也有不少用户上传的是黑底白字**（例如屏幕上展示的手机黑板/暗色模式笔记：*“4) Eating abits / - 3 meals per day / - no carbs dinner / - vegetables”*）。

![生产样本：深色背景浅色文字，说明简单在线反转也会误伤用户](slides/25_prod_dark_bg_sample.webp)

**更深层的本质**：
1. **文字的本质是高对比度，而不是固定底色**：我们需要的是能同时处理各种底色与亮度的模型，而不是硬编码一次反转。在训练时加入**亮度/颜色反转数据增强（brightness inversion augmentation）**比线上硬反转合理得多。
2. **灰度化局限与超参数连锁反应**：当前模型只吃**灰度图（grayscale）**——如果一张图是**等亮度的红字蓝底**，转灰度后文字会直接消失！此外，扩大训练数据的像素分布后，像素数值变化剧烈，很可能会影响**优化稳定性、权重初始化以及超参数选择**，需要重新调优。
3. **哪怕是黑底白字的生产图，模型表现依然很差**：原因在于 IAM 数据集是在**同一时间、同一地点、使用相似纸笔和统一光照条件**采集的；而我们绝不可能强迫真实用户按实验室条件拍照。

### 7.5 为什么「刷榜 Demo」常常做不成「好产品」？

讲者借此点出了机器学习落地中最核心的痛点之一：
- 通过调模型、加复杂度，我们把基准测试集上的指标刷得很低，得到了一个在**同分布基准（Benchmark）**上表现极佳的模型；
- 像 **ImageNet 竞赛、Kaggle、Papers with Code** 这种「在固定留出集上追逐 SOTA」的文化，在过去十年极大推动了 ML 研究与社区发展；
- **但这种文化与直觉在构建真实 ML 产品时往往会失效**——没有任何用户关心你在某个静态基准上的 SOTA。正因如此，**搭建一套能捕获「未知问题（unknown unknowns）」的丰富日志系统，记录海量原始输入输出，并配以方便工程师和业务方排查的 UI**，才是打通真实产品闭环的关键。

---

## 8. 真实用户带来的 4 类典型失败模式与解决思路

**24:49 – 28:29**

讲者亲自翻看了生产环境中的原始图片，总结出 **4 类（连同前文白底黑字共 5 类）极具代表性的真实用户失败模式**，并逐一拆解「该怎么修」，示范了如何从真实失败样本构建**回归测试集（Regression Testing Suite）**。

### 失败模式 1：用户上传打印体 / 数字渲染文字（Printed / Rendered Text）

- **现象**：大量用户上传的不是手写体，而是电脑渲染或打印出来的文字（屏幕示例：白底黑字印刷体 *“I am curious about area-filling text rendering options”*）。
- **工程师的错误直觉**：很多工程师的第一反应是甩锅——「我输入框都写了 *Handwritten Text*，我只承诺识别手写字，去读说明书吧（RTFM）！」
- **正确的产品思维**：对于人类来说，能读懂潦草手写字的人不可能读不懂工整印刷体；**一个能认手写却认不出印刷体的工具会严重违背用户直觉**。
- **解决思路（数据合成极易解决）**：获取带标注的真实扫描印刷体或许麻烦，但**用代码渲染数字文本（Text Rendering）几乎是所有编程语言的看家本领**，可以极其廉价地合成海量高质量、自带完美真值标注的渲染文字数据。

![失败模式 1：用户上传的数字渲染文字 I am curious about area-filling text rendering options](slides/26_failure_mode_printed_text.webp)

### 失败模式 2：非段落的复杂空间排布（Architecture Diagram / 多区域排版）

- **现象**：我们的训练数据集是 **IAM Paragraphs**（规整的段落文本），但真实用户希望从各种复杂空间布局中提取文字——屏幕示例甚至有人直接上传了 **FSDL Text Recognizer 自己的系统架构图**（里面散落着 Weights & Biases、Lambda、AWS 等框图与连线）！
- **解决思路（架构重设 + 数据改造）**：这类问题**棘手得多**，单靠加数据不够，很可能需要**较大幅度地重构模型架构与任务定义**（支持多区域文本检测与识别），同时既要收集复杂版面数据，也可以通过对现有的单行/段落数据进行空间拼接与变换来合成新布局。

![失败模式 2：用户上传 FSDL 系统架构图，文字呈非段落复杂空间排布](slides/27_failure_mode_spatial_diagram.webp)

### 失败模式 3：超出 ASCII 字符集的特殊符号（Out-of-Vocabulary Symbols）

- **现象**：为了图省事，模型目前只支持基本 **ASCII 字符集**，但真实手写笔记里经常出现**勾选符号（✓）、箭头（→）、数学或列表标记**（屏幕示例为一张横格纸手写会议/调试笔记，包含大量 `✓` 和 `→`）。
- **解决思路（小幅扩展输出层 + 补充数据）**：需要**小幅修改模型输出词表/解码头**以支持更广的字符集，并收集或合成包含这些新符号的训练样本。

![失败模式 3：白纸横格手写笔记包含勾选符号和箭头等 ASCII 字符集外符号](slides/28_failure_mode_out_of_vocab_symbols.webp)

### 失败模式 4：复杂异质背景（Heterogeneous Backgrounds）

- **现象**：训练数据全是纯色背景，但真实用户上传的图片背景千奇百怪——屏幕示例是一张**小黄人表情包（Meme）**，上面是卡通画面，下方叠着一条推文截图（*“used to hate minions then i gru up 😈”*）。
- **解决思路（纯数据合成可解）**：这是一个**几乎完全靠数据就能解决**的问题——直接从网上抓取海量通用自然图片，把我们的手写文本或渲染文本叠加到随机背景图之上，即可迅速缩小训练与生产的背景分布鸿沟。

![失败模式 4：复杂异质背景的小黄人配文图片](slides/29_failure_mode_heterogeneous_bg.webp)

### 贯穿全部失败模式的底层规律：数据驱动一切

把上述 5 种失败模式的解法放在一起看，会发现一个压倒性的共同主题：**解决模型问题的手段，几乎全都是改数据（收集更多数据或合成数据）！**

- **数据对模型质量的决定作用，远大于改模型架构，更远大于改基础设施与工程框架**。
- 因此在项目冷启动阶段，最划算的两招是：
  1. **尽可能复用预训练模型**（例如在我们的 ResNet-Transformer 里换用预训练的 ResNet 骨干网络）；
  2. **善用数据合成（Data Synthesis）与数据增强**，把少量数据撬动（bootstrap）成覆盖真实场景的大规模数据集。

---

## 9. 回到 Notebook：分布可视化、模型迭代启示与两道练习

**28:29 – 29:53**

切回 Colab notebook，可以看到 notebook 用 `pandas` + `seaborn` 复现了与 Gantry UI 相同的分布对比流程。屏幕展示的正是对比测试集与生产集灰度均值的代码与图表：

```python
sns.displot(
    data=comparison_df,
    x="image.greyscale_image_mean(inputs.image)",
    hue="environment"
);
```

图表一目了然：**`test`（橙色）全部堆叠在横轴 `0–20` 极暗区间（Count 峰值接近 70）**，而 **`prod`（蓝色）横跨 `0–250` 全亮度区间**，大量集中在 `150–250` 的亮背景区域。

![回到 notebook：使用 seaborn displot 对比 test 与 prod 的灰度均值分布](slides/30_notebook_greyscale_plot.webp)

### 9.1 为什么说「Notebook + DataFrame」不是模型监控的终极工具？

讲者点出了在 notebook 里手写探索性模型分析的三大硬伤：
1. **代码脆弱且样板化（Brittle & Boilerplate）**：为了操作 DataFrame、画各种对比图，需要写大量一次性胶水代码，极难沉淀为可版本化、可共享的脚本（比如：你怎么对着一张图触发自动告警？）。
2. **内存不可扩展（Doesn't Scale）**：notebook 里是把整个数据集一次性拉进内存作为一个 `pandas.DataFrame`，面对真正的生产级大规模流量根本跑不动。
3. **正确工具形态**：**「数据库之上的交互式 UI」**——正如实验管理的正确工具不是一堆散落的 DataFrame，而是 **TensorBoard、MLflow 或 Weights & Biases**；模型监控与持续学习的正确工具也是像 **Gantry** 这样的数据库驱动 UI。（注：如果要在自己的应用上使用 Gantry，需要加入完整 Beta 候补名单 `https://gantry.io/waitlist/`。）

### 9.2 课后两道练习（Exercises）

![notebook 结尾的 Take-aways for exploratory model analysis 与 Exercises](slides/31_notebook_takeaways_exercises.webp)

notebook 底部布置了两道循序渐进的实战练习：

1. **🌟 练习一：审查测试集原始文本（输出与真值）**
   - 前文我们把生产环境的 `detoxify.obscene` 与测试集基线对比，发现没有变差就觉得「没问题」。**但如果测试集基线本身就有问题呢？**
   - 操作：在 Gantry 的 `test-ingest` 视图或 `test_df` 中，按 **`detoxify.identity_attack(feedback.ground_truth_string)`** 排序或筛选高分样本，逐条检视 `feedback.ground_truth_string`。
   - 思考：这真的是我们希望模型学习的那部分英语文本吗？内容可能引发什么争议？同时也可以找出 Detoxify 模型**误判语义**的案例（比如某个常见敏感词在无害语境下的正常使用）。

2. **🌟🌟 练习二：通过错误分析构建「回归测试集（Regression Testing Suites）」**
   - 操作：在 Gantry（`2022-class-low-entropy` 视图）或 notebook 中，**逐张人工检视**生产反馈的图像/文本对（可以对照训练数据的 W&B Artifact 预览增强后的训练样本长什么样），在表格或纸上记下核心问题：**「这张生产样本与训练数据到底有什么不同？」**
   - 沉淀：将笔记归纳成若干明确的**失败模式（Failure Modes）**；如果要完整闭环，可结合 Lab 06 搭建 **Label Studio**，让标注员为每条样本打上「失败类型标签」并补充正确文本真值。

---

## 10. 全课程实验收官回顾（Outro）

**29:53 – 30:58**

Lab 08 是 FSDL 2022 全部 8 节实验的收官之作。讲者快速串联了整套课程从零到一走过的**全栈深度学习（Full Stack Deep Learning）闭环**：
1. 用 **PyTorch** 编写神经网络与模型架构；
2. 用 **PyTorch Lightning** 规范训练流程并接入**实验管理（Experiment Management）**；
3. 数据标注、存储与处理（Data Annotation & Management）；
4. 将训练好的模型封装部署成**非机器学习工程师也能直接使用的 Web 应用**；
5. 最后迈出**闭环（Closing the Loop）**的关键一步——收集真实应用中的反馈与数据，反过来用更好的数据驱动模型持续迭代。

---

## 11. 工程经验

1. **传统监控管宕机，模型监控管「静默垃圾输出」**：AWS CloudWatch 能抓服务器崩溃和数据库报错，但模型输出乱码时 HTTP 仍是 200 OK；上线任何 ML 应用前，至少要挂上最基础的用户反馈入口（如 Gradio `flagging=True`）。
2. **严禁生产日志长期写前端本地盘，坚持「二进制与元数据分离」**：前端本地 CSV 会随流量膨胀拖垮服务；正确架构是图片/音视频先落对象存储（如 AWS S3），监控库只存 URL 指针与结构化元数据（如 `GantryImageToTextLogger` 的 `_to_s3` + `_to_gantry` 两阶段回调）。
3. **把时间序列管理外包给专业平台**：手写 datetime、时区与时间窗口聚合极易踩坑，使用现成监控服务能省下大量无意义的工程内耗。
4. **把「冒犯性行为」当作 P0 级尾部风险来防**：ML 产品直面人类最在意的图文音内容，哪怕发生率只有万分之一，一次出格输出就可能导致舆论灾难或用户流失；上线初期就要配好自动毒性冒烟测试（如 Detoxify）。
5. **善用离线 Projections 解耦昂贵监控计算**：只要原始输入输出留存完整，就可以在推理链路之外事后补算昂贵的 NLP/CV 评估模型或统计指标，既不影响线上延迟，也不必在上线第一天就猜全所有指标。
6. **没有生产真值时，用领域知识造 Proxy Signal，但切忌拿它设硬告警**：例如用输出文本熵捕捉 Transformer 重复乱码、用灰度均值捕捉底色漂移；它们是极佳的切片与排查线索，但因只是相关性指标，不宜直接触发自动告警或卡死 CI。
7. **数据前处理必须与模型推理代码绑定**：像「IAM 图像反转成黑底白字」这种会改变输入分布的步骤，若只留在离线数据脚本里而未放进模型推理代码，上线必炸。
8. **警惕「静态 Benchmark SOTA 陷阱」，优先用数据解决失败模式**：真实用户的输入（白底黑字、打印体、架构图、非 ASCII 符号、复杂背景）远比学术数据集异质；排查出失败模式后，优先考虑**数据合成、数据增强与预训练模型**，其投入产出比远高于魔改网络结构或基建。
9. **排查完分布一定要看原始样本，并把失败模式沉淀成回归测试集**：统计图只能告诉你「哪里不对劲」，只有亲眼点开原始图片和输出文本，才能定位真因，并用 Label Studio 标注成回归测试集完成数据飞轮闭环。

---

## 12. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或说明 |
| --- | --- | --- |
| 片长 | **1858** 秒，**30:58**（1920×1080，30 fps） | — |
| 播放列表序号 | 第 **15** 集（**Lab 08: Monitoring (FSDL 2022)**） | 全课程第 8 节也是最后一节 Lab |
| Gradio 演示网址 | `28942.gradio.app` | 演示右侧三个按钮：`Flag as incorrect` / `Flag as offensive` / `Flag as other` |
| 裁剪识别实验 | 原词 `Tories` 被识别为 **`1ovies`**（`never were." Interrupted by angry 1ovies, Mr. Brown retorted:`） | 口播提到 `T` 变 `1`、`r` 变 `v`，与屏幕完全一致 |
| 本地 `flagged_df` | 共 **2** 行：`Handwritten Text/0.png`（`2022-09-14 18:16:24.764169`）与 `Handwritten Text/1.png`（`2022-09-14 18:25:20.632367`），`flag` 均为 `other` | — |
| `gq.query` 查询范围 | `application="fsdl-text-recognizer"`，`tags={"env": "dev"}`，`2022-07-01T07:00:00.000Z` 至 `2022-09-01T06:59:00.000Z` | 屏幕代码直接在 `gq.query` 中传入 `tags={"env": "dev"}`；GitHub 后续版 notebook 改为 fetch 后用 `df[df["tags.env"] == "dev"]` 过滤 |
| `gq.query` 行数 | **`number of rows: 239`**，去重后 **`number of unique rows: 64`** | 与 Gantry UI 顶部 `2022-class: 239` 一致 |
| Gantry 时间范围与视图 | `7/1/2022 - 8/31/2022`；`VERSION: 0`；`TAGS: env:dev`；5 个对比视图：`2022-class`、`2022-class-low-entropy`、`release-week`、`test-ingest`、`val-ingest` | — |
| 反馈类别悬停 | `8/9/2022, 5:00:00 AM`：**`incorrect 100.0%`**、`offensive 0.0%`、`unusable 0.0%`、`other 0.0%` | 口播主要提及 incorrect / offensive / other，屏幕另显示第 4 个标签 `unusable` |
| Projections 总数 | 共 **10** 个投影函数（含 3 个 detoxify、3 个 image、4 个 text_stats） | Distribution 页开启 `Sort by KL Divergence`，默认展示 7 个，`3 Hidden` |
| Obscenity 尖峰 | Timeline 纵轴刻度 `0`、`10m`、`20m`、`30m`，尖峰略超 **`30m`（0.03）** | 口播提到「a bump up here to 0.03 obscenity」，与屏幕吻合 |
| Distribution 样本数 | 生产 **`2022-class: 239`**（枣红色）vs 测试 **`test-ingest: 232`**（橙色） | — |
| 低熵 Filter 结果 | 筛选后 **`2022-class: 85`**（底部 `Total: 85`），`entropy` 范围 **`0.0–4.8`**，`width` **`120–2.9k`**，`height` **`58–2.3k`**，`greyscale_image_mean` **`0.0–250`** | — |
| `test-ingest` 图像尺寸 | **`640.0 × 576.0`**（100% 统一；时间 `8/11/2022 7:30 PM - 8:40 PM`，灰度均值 **`2.0–20`**，熵 **`3.2–6.2`**） | 屏幕明确显示宽度 `640.0`、高度 `576.0` |
| 白底黑字样本数值 | 尺寸 `271.0 × 186.0`，灰度均值 **`192.52`**，输出 `# way bug o.`（熵 `1.585`） | 另两条白底样本灰度均值分别为 `247.79` 与 `241.45` |
| notebook 灰度均值图 | `test` 峰值 Count 约 **70**（集中在 `0–20`），`prod` 分布在 `0–250` 全区间 | — |
| 口播专名勘误 | **AWS CloudWatch**、**Text Recognizer**、**Detoxify**、**Weights & Biases**、**IAM handwriting** | 本地语音转写中偶见误拼（如 cloud wash、Hex Recognizer、detox the five、weight suppiases、IM handwriting），正文已全部按屏幕和权威专名修正 |
