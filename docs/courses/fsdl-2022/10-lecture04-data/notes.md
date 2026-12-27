# FSDL 2022 第 4 讲｜Data Management 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Sergey Karayev** 这一讲的全部内容：机器学习项目里**数据从哪里来、存在哪里**（文件系统、对象存储、数据库、数据仓库、数据湖）、**怎样探索和处理数据**（SQL、pandas、Dask、RAPIDS、Airflow / Prefect / Dagster）、**特征存储**（Feature Store）、**公开数据集与数据集平台**（Hugging Face Datasets、Activeloop）、**标注与减少标注**（自监督学习、数据增强、合成数据、标注工具与外包），以及**数据版本控制**的四个层级和隐私相关研究。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、代码、图表和架构图截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 04: Data Management (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=Jlm4oqW41vY |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下**第 10** 集） |
| 时长 | **34:52**（2092 秒） |
| 主讲 | **Sergey Karayev** |
| 频道 / 上传 | **The Full Stack**；课程页标注 **August 29, 2022**，YouTube 上传日期 2022-08-30 |
| 源视频分辨率 | **1670×1080**（30 fps）；笔记截图把**完整画面**居中放到 **1920×1080** 画布上，左右各留黑边，**不裁切** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-4-data-management/ |
| 官方课件 | https://drive.google.com/file/d/17Ak9mxNBIAv_FHUZsneqSWSud9Dh7F3i/view?usp=sharing |
| 课程页署名 | 主讲 Sergey Karayev；笔记整理 James Le、Vishnu Rachakonda |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Key points |
| 01:18 | Sources of data: filesystems, latency numbers, object stores, databases, data warehouses |
| 10:48 | Exploring data |
| 12:08 | Processing data |
| 15:50 | Feature stores |
| 17:17 | Summary of best practices and some sample datasets |
| 20:31 | Self-supervised learning and data labeling |
| 29:52 | Data versioning |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（原始英文识别轨）。专名、数字、列表以**屏幕为准**；自动字幕的听写误差见文末「数字核对与口播勘误」。字幕从 00:00 连续覆盖到 34:49 的结尾句 “thank you”，中间没有缺口。本讲是 Sergey 一人讲授，没有单独的观众问答环节。

**画面说明**：源画面为 1670×1080，内容本身带有上下黑边。截图保留完整帧，居中放入 1920×1080，左右黑边各约 125 像素。讲者圆形摄像头位于**左下角**，一并保留；个别幻灯片左下角的文字被摄像头遮住，正文按能读到的文字并参照口播说明。

---

## 目录

1. [开场：机器学习有一半是在处理数据](#1-开场机器学习有一半是在处理数据)
2. [本讲三个要点](#2-本讲三个要点)
3. [数据来源多种多样，终点都是本地文件系统加 GPU](#3-数据来源多种多样终点都是本地文件系统加-gpu)
4. [基础存储之一：文件系统与磁盘速度](#4-基础存储之一文件系统与磁盘速度)
5. [你应该知道的延迟数字](#5-你应该知道的延迟数字)
6. [本地数据格式](#6-本地数据格式)
7. [基础存储之二：对象存储](#7-基础存储之二对象存储)
8. [基础存储之三：数据库](#8-基础存储之三数据库)
9. [你大概应该用数据库](#9-你大概应该用数据库)
10. [数据仓库：OLAP 与 OLTP、ETL](#10-数据仓库olap-与-oltpetl)
11. [数据湖：ELT，以及湖仓合一的趋势](#11-数据湖elt以及湖仓合一的趋势)
12. [探索数据：SQL 与 DataFrame](#12-探索数据sql-与-dataframe)
13. [pandas、Dask 与 RAPIDS](#13-pandasdask-与-rapids)
14. [处理数据：每晚训练照片流行度预测器](#14-处理数据每晚训练照片流行度预测器)
15. [任务依赖与工作流编排：Airflow、Prefect、Dagster](#15-任务依赖与工作流编排airflowprefectdagster)
16. [尽量保持简单：命令行工具比 Hadoop 集群快 235 倍](#16-尽量保持简单命令行工具比-hadoop-集群快-235-倍)
17. [特征存储：为什么需要，有哪些方案](#17-特征存储为什么需要有哪些方案)
18. [存储与处理的最佳实践小结](#18-存储与处理的最佳实践小结)
19. [机器学习数据集：Hugging Face Datasets 与 Activeloop](#19-机器学习数据集hugging-face-datasets-与-activeloop)
20. [标注之前：也许不必标注——自监督学习](#20-标注之前也许不必标注自监督学习)
21. [数据增强、合成数据与让用户帮你标注](#21-数据增强合成数据与让用户帮你标注)
22. [通常仍要标注：标注界面、规则与质量保证](#22-通常仍要标注标注界面规则与质量保证)
23. [标注劳动力：全服务公司、自雇标注员与众包](#23-标注劳动力全服务公司自雇标注员与众包)
24. [标注工具：Scale.ai、Labelbox、Supervisely、Label Studio、Diffgram](#24-标注工具scaleailabelboxsuperviselylabel-studiodiffgram)
25. [数据探索与弱监督：Aquarium、Scale Nucleus、Snorkel](#25-数据探索与弱监督aquariumscale-nucleussnorkel)
26. [标注结论](#26-标注结论)
27. [数据版本控制的四个层级](#27-数据版本控制的四个层级)
28. [版本控制方案对比与 DVC](#28-版本控制方案对比与-dvc)
29. [研究领域：隐私](#29-研究领域隐私)
30. [工程经验](#30-工程经验)
31. [数字核对与口播勘误](#31-数字核对与口播勘误)
32. [本讲关键链接速查](#32-本讲关键链接速查)
33. [附录：本讲时间线](#33-附录本讲时间线)

---

## 1. 开场：机器学习有一半是在处理数据

![标题页：FSDL 2022 · Data Management · Sergey Karayev](slides/01_title.webp)

00:00 Sergey 开场：欢迎来到 Full Stack Deep Learning 第四周，今天讲 **数据管理（data management）**。他介绍了坐在旁边的助手 Mishka（画面里能看到）。标题页日期被左下角摄像头遮住，只能看到 **2022**。

他先点出一个很多人进入机器学习领域后才意识到的事实：**机器学习的很大一部分其实就是在和数据打交道**——整理数据集、查看数据、清洗和加工数据。**“这差不多是问题的一半”**，而且对很多人来说，这占了工作的一半以上。但与此同时，**这并不是人们愿意做的事**。

![两条关于数据工作的推文与 Vicki Boykis 的投票](slides/02_why_data_matters_tweets.webp)

幻灯片用三条推文说明这一点：

- **Katherine Scott（@kscottz）**：“One of the biggest failures I see in junior ML/CV engineers is a complete lack of interest in building data sets. While it is boring grunt work I think there is so much to be learned in putting together a dataset. **It is like half the problem.**”（我在初级 ML/CV 工程师身上看到的最大失败之一，是对构建数据集完全没有兴趣。虽然这是无聊的苦差，但我认为整理数据集能学到很多东西。它就像问题的一半。）——**571** 个赞，**11:50 AM - Feb 1, 2019**。
- **abhishek（@abhi1thakur）**：“**Everyone wants to train models, no one wants to create data.** When was the last time you labeled/collected data yourself to train a model? :)”（人人都想训练模型，没人想创建数据。你上一次亲自标注或收集数据来训练模型是什么时候？）——**3:36 AM · Dec 17, 2021 · Twitter Web App**；**149** Retweets、**56** Quote Tweets、**1,523** Likes。
- **Vicki Boykis（@vboykis）** 的投票：“As someone titled 'data scientist' in 2019, I spend most of (**60%+**) my time.”（作为一个 2019 年头衔是“数据科学家”的人，我把大部分（60% 以上）时间花在……）她补充 “(”Other“) also welcome, add it in the replies.” 结果：

| 选项 | 比例 |
| --- | --- |
| Picking features/models（挑选特征/模型） | **6%** |
| **Cleaning data/Moving data（清洗数据/搬运数据）** | **67%** |
| Deploying models in prod（在生产中部署模型） | **4%** |
| Analyzing/presenting data（分析/展示数据） | **23%** |

  投票信息：**2,116 votes · Final results**，**8:17 AM - Jan 28, 2019**。也就是说，**三分之二的“数据科学家”大部分时间在清洗和搬运数据**。

幻灯片底部链接：https://veekaybee.github.io/2019/02/13/data-science-is-different/

## 2. 本讲三个要点

![Key Points](slides/03_key_points.webp)

00:36 Sergey 给出本讲的要点：

1. **Spend 10x as much time exploring the data as you would like to**（在探索数据上花的时间，要比你愿意花的多 10 倍）。旁边配了一个梗图，文字是 **“Let the data flow through you”**（让数据流过你）。意思是要真正沉浸到数据里去看。
2. **Fixing/adding/augmenting data is usually the best way to improve performance**（修复数据、增加数据、增强数据，通常是提升模型性能的最好办法）。
3. **Keep it simple!**（保持简单！）你可能会被各种名词淹没，尤其是以前没接触过这些东西的话——不同公司有很多术语。**你不必全都采用**，事实上尽量保持简单反而可能让你受益。

## 3. 数据来源多种多样，终点都是本地文件系统加 GPU

![MLOps 全景图，高亮 Data 一列](slides/04_mlops_landscape_data.webp)

01:18 课程的 MLOps 全景图中，本讲关注左侧 **Data** 一列：Sources（数据来源）、Datasets（数据集）、Processing（处理）、Exploration（探索）、Labeling（标注）、Versioning（版本控制）。

![Many possibilities：数据来源到训练](slides/05_many_possibilities.webp)

01:28 **数据来源有很多可能**：Images（图像）、Text Corpus（文本语料）、Logs（日志）、DB records（数据库记录）。但在深度学习中，**最终都要把数据放到 GPU 旁边的某种本地文件系统磁盘上**（右侧 **Local Filesystem** + **GPU**），才能把数据送进 GPU 训练。**具体怎么做，每个项目、每家公司都不一样**（箭头上写着 “Different for every project / company!”）。

![图像：Simply Download](slides/06_images_simply_download.webp)

01:53 如果训练图像，可能**直接下载（Simply Download）**就行，比如从 S3 下载。

![文本语料：Spark 处理，pandas 分析并选子集](slides/07_text_corpus_spark_pandas.webp)

01:59 如果有大量文本，可能需要用 **Spark** 以分布式方式**处理（Process）**，再用 **pandas** **分析并选出子集（Analyze and select subset）**，放到本地机器上。

![日志和数据库记录：snowflake 聚合并处理](slides/08_logs_db_snowflake.webp)

02:09 如果有一套完善的流程，用数据湖接收日志和数据库记录，再从中**聚合并处理（Aggregate and process）**，图中用 **snowflake** 表示这一步。

![The Basics：Filesystem、Object Storage、Databases](slides/09_the_basics.webp)

02:20 路径总是不同，但**基础总是一样的**，涉及三样东西：**Filesystem（文件系统）**、**Object Storage（对象存储）**、**Databases（数据库）**。

## 4. 基础存储之一：文件系统与磁盘速度

![Filesystem](slides/10_filesystem.webp)

02:28 **文件系统是最基础的抽象**。它的基本单位是 **file（文件）**：

- **Fundamental unit is a "file", which can be text or binary, is not versioned, and is easily overwritten.**（基本单位是“文件”，可以是文本或二进制，**没有版本控制**，**容易被覆盖**。）讲者补充：也容易被删除。
- **On a disk that's connected to your machine**（位于连接到你机器的磁盘上）。

02:42 磁盘可能是本地物理连接，也可能是云端挂载，甚至可能是分布式文件系统（现在较少见）。本讲讨论的是**直接连接的磁盘**。

![Local Disk Speeds](slides/11_local_disk_speeds.webp)

02:59 关于磁盘，首先要知道的是：**磁盘的速度和带宽差距很大**，从通常是旋转磁性盘片的**机械硬盘**，到通过 **SATA** 或 **NVMe** 协议连接的**固态硬盘**。

图中三类磁盘（浅色为 **Read**，深色为 **Write**），横轴 **Speed (MB/s)**，刻度 **0、500、1000、1500、2000、2500、3000、3500**：

| 类型 | 型号 | 读/写速度（对照横轴刻度） |
| --- | --- | --- |
| **HDD**（机械硬盘） | Western Digital Black 7200RPM HDD | 读写都在 0 与 500 之间，约一百多 MB/s |
| **SATA SSD** | Samsung 850 EVO SATA III SSD | 读写都在 500 附近 |
| **NVMe SSD** | Samsung 980 Pro NVMe M.2 SSD | 读略高于 3000，写在 3000 与 3500 之间、靠近 3300 |

03:21 讲者的结论：**最慢的和最快的之间相差两个数量级**。来源：https://voltcave.com/ssd-vs-hdd/

## 5. 你应该知道的延迟数字

![Latency numbers you should know (with human-scale numbers in parens)](slides/12_latency_numbers.webp)

03:32 讲者说，做这页幻灯片时意识到还有一些**应该知道的延迟数字**。网上有一份著名的文档，最初归功于 **Jeff Dean**，而 Jeff Dean 似乎又把它归功于 Google 的 **Peter Norvig**。讲者**在括号里加上了换算到人类尺度的数字**。

纵轴从上到下是时间尺度：(Seconds)、(Days)、(Weeks)、(Months)、Years)。

| 操作 | 屏幕上的耗时（括号内为人类尺度） | 说明 |
| --- | --- | --- |
| **L1/L2 Cache Access** | **1 ns (1s)** | CPU 的 L1/L2 甚至 L3 缓存容量很小但极快，只要 1 纳秒；按人类尺度相当于 1 秒 |
| **RAM Access** | **100ns (~1.5m)** | 访问内存大约慢 **100 倍**，但仍极快；相当于约 1.5 分钟 |
| **Read 1MB from RAM** | **250 μs (~2.5 days)** | 从内存顺序读 1MB，相当于两天半 |
| **Seek + Read 1MB from SATA SSD** | **1 ms (~1.5 weeks)** | 从 SATA 固态硬盘读 1MB，相当于一周半 |
| **Seek + Read 1MB from spinning disk** | **20 ms (~7 months)** | 从机械硬盘读 1MB，相当于 7 个月 |
| **Send packet California -> Netherlands -> California** | **150 ms (~5 years)** | 从加州跨洋到欧洲再回来发一个数据包，人类尺度上是若干年 |

图中还有较短的对比条：SATA SSD 那一行上方有一根标 **250 μs** 的短橙色条，机械硬盘那一行上方有一个标 **1** 的小方块，网络那一行上方有一根标 **20 ms** 的短紫色条，用来和上一档的耗时对比。

05:08 讲者补充：如果有人有 **GPU 的时序信息**，他很想加到这张图里，欢迎发给 Full Stack。

## 6. 本地数据格式

![Local Data Format](slides/13_local_data_format.webp)

05:15 数据在本地磁盘上应该用什么格式存？

- **Binary data (images, audio)**：**Just use standard formats (e.g. JPEG)**。图像或音频直接用它们原本的标准格式，比如 JPEG 或 MP3。它们**本来就是压缩过的**，很难做得更好。
- **For metadata (labels) / tabular data / text data**（标签等元数据、表格数据、文本数据）：
  - **Compressed json/txt file(s) are just fine**（压缩的 json/txt 文件完全够用）；
  - **Parquet is a table format that's fast, compact, and widely used**（Parquet 是一种表格格式，快、紧凑、使用广泛）。讲者补充：Parquet **在写入和读取时默认就是压缩的**。

## 7. 基础存储之二：对象存储

![Object Storage](slides/14_object_storage.webp)

05:48 **对象存储可以理解为文件系统之上的一层 API**。右上角列出 **S3**、**ceph**、**Google Cloud Storage**。

- **An API over the filesystem.**
- 基本单位是 **object（对象）**，**通常是二进制**：图像、声音文件等，也可以是文本。
- **Versioning, redundancy can be built into the service**（版本控制和冗余可以内建在服务里）。与容易被覆盖、没有版本的文件不同，对象每次更新时，实际上是**更新它的版本**。
- 示例路径：**e.g. s3://my-bucket-name/my-file-name.jpg**。
- 06:21 **S3 是最常见的例子**。它**没有本地文件那么快，但足够快**，尤其是在云内部访问时。

## 8. 基础存储之三：数据库

![Database](slides/15_database.webp)

06:34 **数据库是对结构化数据进行持久、快速、可扩展的存储和检索的系统**。右上角是 **MongoDB**、**PostgreSQL**、**MySQL** 的标志。

- **Persistent, fast, scalable storage and retrieval of structured data**
- **Mental model: everything is actually in RAM, but software ensures that everything is persisted to disk.**（思维模型：数据其实都在内存里，但软件保证一切都会持久化到磁盘。）讲者解释：即使关机，数据库软件也会保证一切安全地写入磁盘；如果数据多到内存放不下，它会扩展到磁盘，但仍然很高效。
- **Not for binary data! Store object-store URLs instead.**（**不要把二进制数据存进数据库！** 应该在数据库里存二进制数据的对象存储 URL。）
- **Postgres is the right choice most of the time. Supports unstructured JSON.**（大多数时候 Postgres 是正确选择；它是开源数据库，支持非结构化 JSON 以及对这些 JSON 的查询。）
  - **SQLite is perfectly good for small projects.**（小项目用 SQLite 完全没问题。）它是一个自包含的程序，每种语言都有接口，连浏览器里都有。

## 9. 你大概应该用数据库

![You should probably be using a database](slides/16_probably_use_database.webp)

07:38 讲者强调：**你大概应该使用数据库**。

- **Code that deals with collections of objects that reference each other (e.g. a Text is from a Document, which has an Author) will eventually implement a crappy database**（处理相互引用的对象集合的代码——比如一段 Text 来自某个 Document，而 Document 有 Author，作者又可能属于某个公司——**最终会实现一个糟糕的数据库**）。
- **Using a database from the beginning will likely save time**（一开始就用数据库，很可能节省时间，还能获得更好的性能）。
- **Many MLOps tools are databases at their core**（许多 MLOps 工具的核心就是数据库）：**W&B 是实验的数据库，HuggingFace Hub 是模型的数据库，Label Studio 是标签的数据库**——当然再加上生成标签、上传模型等的用户界面。

08:32 讲者说，他自己来自学术背景，认为**充分重视数据库**很重要。

## 10. 数据仓库：OLAP 与 OLTP、ETL

![Data Warehouse：OLAP、OLTP 与 ETL 架构图](slides/17_data_warehouse_olap_oltp.webp)

08:40 **数据仓库是用于在线分析处理（Online Analytical Processing，OLAP）的存储**，与之相对的是用于**在线事务处理（Online Transaction Processing，OLTP）**的数据库。右上角是 **Google Cloud BigQuery**、**snowflake**、**amazon REDSHIFT**。

- 数据进入数据仓库的方式叫 **ETL（Extract-Transform-Load，抽取—转换—加载）**。图中数据源包括 **Cloud**、**OLTP Database**、**Flat File**，经过 **ETL** 后进入 **Enterprise DWH**：其中有 **ODS**、**Data Warehouse** 以及 **Data mart 1、Data mart 2、Data mart 3**，最后供 **BI Tools** 生成 **Reports**。
- 过程：从多个数据源**抽取**数据，**转换成统一的模式（schema）**，再**加载**进数据仓库；之后可以在仓库上运行商业智能查询，并且知道数据是已归档的。

09:26 为什么 OLAP 和 OLTP 是不同的软件平台，而不是什么都用 Postgres？

- **OLAPs: usually column-oriented, for queries like mean length of comments.text over last 30 days**（OLAP 通常是**列式存储**，适合“过去 30 天评论正文的平均长度”这类查询）。按列存储还能**把整列压缩**，所以更紧凑。
- **OLTPs: usually row-oriented, for queries like …**（OLTP 通常是**行式存储**）。这一行下面的示例句被左下角讲者摄像头遮住一部分，能读到的是 “…**omments where**…”。讲者口播的例子是：**选出某个给定用户的所有评论**（select all the comments for this given user）。

图来源：https://addepto.com/implement-data-warehouse-business-intelligence/

## 11. 数据湖：ELT，以及湖仓合一的趋势

![Data Lake](slides/18_data_lake_elt.webp)

10:02 **数据湖是来自多个来源的数据的非结构化聚合**，例如数据库、日志、昂贵的数据转换结果。

- **Unstructured aggregation of data from multiple sources, e.g. databases, logs, expensive data transformations.**
- **ELT: dump everything in, then transform for specific needs later.**（ELT：先把所有东西倒进去，之后再按具体需要转换。）
- 与数据仓库的主要区别：**数据仓库是 ETL，数据湖是 ELT**——先抽取、加载进湖里，之后再转换。

来源：https://medium.com/data-ops/throw-your-data-in-a-lake-32cd21b6de02

![Trend: both Lake and House](slides/19_trend_lakehouse.webp)

10:24 **趋势是把两者统一起来**：结构化和非结构化数据应该能放在一起。幻灯片写着 **Both structured and unstructured data together**。两个大平台是 **Snowflake** 和 **Databricks**。

- 左图 Snowflake：左侧 DATA 分为 Unstructured、Semi-Structured、Structured、Streaming；上层包括 **DATA WAREHOUSE**、**DATA LAKE**、**UNISTORE**，再往上是 **COLLABORATION**、**DATA ENGINEERING**、**CYBERSECURITY**、**DATA SCIENCE & ML**、**APPLICATIONS**；底层是 **INTELLIGENT INFRASTRUCTURE**、**ELASTIC PERFORMANCE ENGINE**、**OPTIMIZED STORAGE**，以及 **CROSS-CLOUD SNOWGRID**。
- 右图 **databricks Lakehouse Platform**：自下而上是 **Cloud Data Lake**（All structured and unstructured data，支持 Microsoft Azure、aws、Google Cloud）、**Delta Lake**（Data reliability and performance）、**Unity Catalog**（Fine-grained governance for data and AI），顶层是 **Data Warehousing**、**Data Engineering**、**Data Streaming**、**Data Science and ML**。

![If you're interested in this stuff：Designing Data-Intensive Applications](slides/20_ddia_book.webp)

10:37 如果你对这些内容感兴趣，讲者推荐一本**很好的书**，它从第一性原理出发讲解这些内容：**Designing Data-Intensive Applications**，作者 **Martin Kleppmann**，副标题 “THE BIG IDEAS BEHIND RELIABLE, SCALABLE, AND MAINTAINABLE SYSTEMS”，O'REILLY。链接：https://dataintensive.net

## 12. 探索数据：SQL 与 DataFrame

![SQL and DataFrames：SQL 与 pandas 对 tips 数据做同样的分组聚合](slides/21_sql_and_dataframes.webp)

10:48 数据存好之后，如果想探索它，就得**说数据的语言**，而**数据的语言主要是 SQL**，并且越来越多地是 **DataFrame**。

- **Most data solutions use SQL. Some, like Databricks, use DataFrames.**（大多数数据方案使用 SQL；有些如 Databricks 使用 DataFrame。）
- **SQL is the standard interface for structured data.**（SQL 是结构化数据的标准接口。）它已经存在了几十年，不会消失；**至少要能读懂，最好能写**。
- **Pandas is the main DataFrame in the Python ecosystem.**（Pandas 是 Python 生态中主要的 DataFrame。）它让你在代码里做类似 SQL 的事情，而不用真的写 SQL。

幻灯片右侧对比了同一个查询的两种写法。SQL：

~~~sql
SELECT smoker, day, COUNT(*), AVG(tip)
FROM tips
GROUP BY smoker, day;
~~~

| smoker | day | COUNT(*) | AVG(tip) |
| --- | --- | --- | --- |
| No | Fri | 4 | 2.812500 |
| No | Sat | 45 | 3.102889 |
| No | Sun | 57 | 3.167895 |
| No | Thur | 45 | 2.673778 |
| Yes | Fri | 15 | 2.714000 |
| Yes | Sat | 42 | 2.875476 |
| Yes | Sun | 19 | 3.516842 |
| Yes | Thur | 17 | 3.030000 |

pandas 写法：

~~~python
In [22]: tips.groupby(["smoker", "day"]).agg({"tip": [np.size, np.mean]})
~~~

~~~text
Out[22]:
                      tip
                     size      mean
smoker day
No     Fri    4.0  2.812500
       Sat   45.0  3.102889
       Sun   57.0  3.167895
       Thur  45.0  2.673778
Yes    Fri   15.0  2.714000
       Sat   42.0  2.875476
       Sun   19.0  3.516842
       Thur  17.0  3.030000
~~~

两种写法得到**同样的结果**。讲者的建议：**两者都要熟练**，因为这是你与事务型数据库以及分析型仓库和数据湖交互的方式。

底部链接左侧被摄像头遮住，能读到 **pydata.org/docs/getting_started/comparison/comparison_with_sql.html**，即 https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html

## 13. pandas、Dask 与 RAPIDS

![Pandas：散点图示例，Dask 与 RAPIDS](slides/22_pandas_dask_rapids.webp)

11:35 **pandas 是 Python 数据科学的主力工具（workhorse）**。示例代码读取 tips.csv 并画散点图：

~~~python
In [12]: import numpy as np
         import pandas as pd
         import matplotlib.pyplot as plt

         tips = pd.read_csv("tips.csv")
         tips.plot.scatter(x="total_bill", y="tip", c="Blue")
~~~

~~~text
Out[12]: <matplotlib.axes._subplots.AxesSubplot at 0xc5120b0>
~~~

散点图横轴 **total_bill**（刻度 10、20、30、40、50），纵轴 **tip**（刻度 2、4、6、8、10）。

讲者给了两个提速建议：

- **+ DASK DataFrames parallelize Pandas operations over cores**（如果 pandas 在某些任务上慢，值得试试 Dask DataFrame：接口相同，但能把操作并行到多个核心上，配置好的话甚至能跨多台机器）。
- **+ RAPIDS to do Pandas operations on GPUs**（如果有 GPU，值得试试 NVIDIA RAPIDS：它能在 GPU 上完成 pandas 的一部分操作，对很多类型的数据明显更快）。标志为 **dask** 与 **RAPIDS Open GPU Data Science**。

来源：https://projectcodeed.blogspot.com/2019/08/setting-up-jupyter-notebooks-for-data.html

## 14. 处理数据：每晚训练照片流行度预测器

![Motivational Example](slides/23_processing_motivational_example.webp)

12:10 讲数据处理时，先看一个启发性的例子：

- **We have to train a photo popularity predictor every night.**（我们每晚都要训练一个照片流行度预测器。）
- **For each photo, training data must include:**（每张照片的训练数据必须包括：）
  - **Metadata such as posting time, title, location**（发布时间、标题、位置等元数据）——幻灯片用绿色手写标注 **In database**，即这些在数据库里；
  - **Some features of the user, such as how many times they logged in today.**（用户的一些特征，比如今天登录了多少次）——可能需要**从日志中计算**；
  - **Outputs of photo classifiers (content, style)**（照片分类器的输出，如内容、风格）——需要**运行这些分类器**。

12:50 于是产生了**依赖关系**：最终任务是训练照片预测模型，但在此之前要从数据库导出数据、从日志计算特征、运行分类器得到预测。

## 15. 任务依赖与工作流编排：Airflow、Prefect、Dagster

![Task Dependencies](slides/24_task_dependencies.webp)

- **Some tasks can't start until others are finished.**（有些任务必须等其他任务完成后才能开始。）
- **Finishing a task should kick off its dependencies.**（一个任务完成后，应该启动依赖它的任务。）

图中是一个有向依赖图：A → B；B → C、B → D、B → E；G → D；C → E、D → E；E → F。

![Ideally](slides/25_ideally_workflow.webp)

理想情况下：

- **Dependencies are not always files, but programs and databases**（依赖不总是文件，也可以是程序和数据库）；
- **Work needs to be spread over many machines**（工作需要分散到多台机器上）；
- **Many dependency graphs are executing all at once**（很多依赖图同时在执行）——不只是我们在跑这个任务，机器上也不只这一个任务，那么如何调度多个这样的任务？

![Airflow：用 Python 指定任务 DAG](slides/26_airflow_dag_python.webp)

13:32 **Airflow** 是 Python 中相当标准的解决方案：

- **Specify the DAG of tasks using Python**（用 Python 代码指定任务的**有向无环图（DAG）**）。
- 图中的 operator 可以是 **SQL 操作**、**Python 函数**，以及 Airflow 的其他插件。

左侧示意图：A、B 在上，C 居中，D、E 在下，连线表示依赖。右侧代码：

~~~python
# Airflow
dag = DAG(schedule_interval=
              timedelta(days=1),
          start_date=
              datetime(2015,10,6))

a =   PythonOperator(
          task_id="A",
          python_callable=ClassA,
          dag=dag)

c =   MySQLOperator(
          task_id="B",
          sql="DROP TABLE hello",
          dag=dag)

c.set_upstream(a)
~~~

来源：https://www.slideshare.net/PyData/how-i-learned-to-time-travel-or-data-pipelining-and-scheduling-with-airflow-67650418

![Distributing work](slides/27_distributing_work.webp)

13:55 为了分发这些任务：

- **The workflow manager has a queue for the tasks, and manages workers that pull from it, restarting jobs if they fail.**（工作流管理器有一个任务队列，并管理从队列中拉取任务的 worker；任务失败时会重启。）讲者补充：任务完成时它还会通知你。

架构图中有 **User**、**WebServer UI**、**Scheduler**、**Worker Node (1)**、**Worker Node (2)**、**Worker Node (N)**（各有 **Executor (Celery)**）、**Master Node (1)** 与 **Master Node (2)**，以及上下两个队列/结果数据库。

来源：http://site.clairvoyantsoft.com/making-apache-airflow-highly-available/

![Prefect](slides/28_prefect.webp)

14:09 **Prefect**：**Improvements over Airflow**（对 Airflow 的改进），更现代。代码示例：

~~~python
1  from prefect import task, Flow
2
3  @task
4  def say_hello():
5      print("Hello, world!")
6
7
8  with Flow("My First Flow") as flow:
9      say_hello()
10
11
12 flow.run() # "Hello, world!"
~~~

右侧是 **PREFECT CORE** 的 “**Focus on Your Code**” / “**Execution in Your Cloud; Orchestration in Ours**”：STEP 01 - CORE **Build Your Flow**；STEP 02 - CLOUD **Register Your Flow**；STEP 03 - CORE **Run the Flow**；STEP 04 - CLOUD **Monitor and Manage**。

![Dagster](slides/29_dagster.webp)

14:15 **Dagster**：**Another contender**（另一个竞争者），是另一个旨在替代 Airflow 的方案。页面文字：**Dagster is a data orchestrator for machine learning, analytics, and ETL**。三个特点：**Implement components in any tool, such as Pandas, Spark, SQL, or DBT.**；**Define your pipelines in terms of the data flow between reusable, logical components.**；**Test locally and run anywhere with a unified view of data pipelines and assets.**

## 16. 尽量保持简单：命令行工具比 Hadoop 集群快 235 倍

![Keep things simple whenever possible](slides/30_keep_things_simple_unix.webp)

14:21 这一部分最主要的建议是：**不要过度设计**。

- **Don't overengineer**
- **We have many CPU cores and a lot of RAM nowadays**（现在的机器有很多 CPU 核心和大量内存）
- **For example, UNIX has powerful parallelism, streaming, highly optimized tools**（例如 UNIX 有强大的并行、流式处理和高度优化的工具）

14:41 讲者举了一个十年前有点刻意的例子：2014 年 **Hadoop** 风靡一时，它是一个分布式数据处理框架。文章标题是 **“Command-line Tools can be 235x Faster than your Hadoop Cluster”**，日期 **January 18, 2014**。

- 作者为一个聚合大量文本文件并计算统计量的任务搭建了 Hadoop 作业，耗时 **26 minutes**。
- 写一个简单的 UNIX 命令，读取所有文件、grep 字符串、排序并输出唯一项，只要 **70 seconds**。讲者在管道符上画圈并标注 **in parallel**，说明这个管道其实是并行执行的：

~~~bash
cat *.pgn | grep "Result" | sort | uniq -c
~~~

- 部分原因是这整个过程**其实是并行发生的**，比较高效地利用了核心；用 **parallel** 命令或 xargs 的并行参数还能更充分地利用核心。下面这个命令耗时 **18 seconds**，讲者圈出了其中的 **-P4**，并标注 **in parallel**：

~~~bash
find . -type f -name '*.pgn' -print0 \
  | xargs -0 -n4 -P4 mawk '/Result/ { split($0, a, "-"); res = substr(a[1], length(a[1]), 1); if (
    res == 1) white++; if (res == 0) black++; if (res == 2) draw++ } END { print white+black+draw,
    white, black, draw }' \
  | mawk '{games += $1; white += $2; black += $3; draw += $4; } END { print games, white, black,
~~~

这段命令左侧开头被左下角摄像头压住一点，最后一行在截图里的代码块右端以 “white, black,” 结束。

15:33 这并不是说什么都该用 UNIX 做，而是说：**一个方案存在，并不意味着它适合你**。也许你用**一个 Python 脚本在 32 核的电脑上**就能跑完。

来源：https://adamdrake.com/command-line-tools-can-be-235x-faster-than-your-hadoop-cluster.html

## 17. 特征存储：为什么需要，有哪些方案

![MLOps 全景图，Feature Store 在 Deployment 一栏](slides/31_landscape_feature_store.webp)

15:50 你可能听说过**特征存储（feature store）**。全景图中 Feature Store 位于 Deployment 一栏，旁边是 Monitoring。

![Why feature stores?](slides/32_why_feature_stores.webp)

- **All the data processing generates artifacts for training**（所有数据处理都会生成训练时需要的产物）。
- **How do we**
  - **Make sure that in production, the same processing takes place?**（如何确保生产环境中模型看到的数据经过了和训练时相同的处理？）讲者补充第二个问题：**重新训练时，如何避免重复计算不需要重算的东西？**

16:20 **特征存储是解决这个问题的方案——但你可能并不需要它。**

![Meet Michelangelo: Uber's Machine Learning Platform](slides/33_uber_michelangelo.webp)

16:26 讲者第一次看到特征存储，是在 **Uber** 介绍其机器学习平台 **Michelangelo** 的博客里。他们有**离线训练**流程和**在线预测**流程，并且**两者各有特征存储，必须保持同步**。

图中流程分为 **GET DATA**、**TRAIN MODELS**、**EVAL MODELS**、**DEPLOY, PREDICT & MONITOR** 四个阶段：

- **ONLINE**：Kafka → Stream Engine → **Cassandra Feature Store** → **Realtime Predict Service**（Trained Model）↔ Client Service（<< Features / Prediction >>）。
- **OFFLINE**：Data Lake → Data Prep Job（Spark / SQL）→ **Hive Feature Store**，同时 Stream Engine 也写入 Hive Feature Store；→ Batch Training Job（Training Algo）→ **Cassandra Model Repo**；Cassandra Model Repo 部署到在线的 Realtime Predict Service，以及 **Batch Predict Job (Spark)**（Trained Model），后者输出 Predictions 到 **Hive & Kafka**。左下角 ONLINE / OFFLINE 标签被摄像头部分遮住。

来源：https://eng.uber.com/michelangelo-machine-learning-platform/

![Tecton：The Enterprise Feature Store for Machine Learning](slides/34_tecton.webp)

16:50 **Tecton** 大概是特征存储领域领先的 **SaaS** 方案。页面标题：“**The Enterprise Feature Store for Machine Learning**”，副标题 “Build a library of great features. Serve them in production. Do it at scale.” 图中 **Real-Time Data** 与 **Batch Data** 以 **Raw Data** 进入 **Feature Store**，经过 **Transform**、**Store**、**Serve**，输出 **Feature Data**，供 **Online and Offline Predictions** 和 **Model Training** 使用。链接：https://www.tecton.ai

![Feast：An open source feature store for machine learning](slides/35_feast.webp)

16:58 开源方案中，**Feast** 是常见的一个。页面介绍：Feast is the bridge between your data and your machine learning models. It allows teams to register, ingest, serve, and monitor features in production. 代码示例：

~~~python
customer_features = [
    'credit_score', 'balance', 'total_purchases', 'last_active'
]

# Fetch historical features
historical_features_df = fs.get_historical_features(customer_ids, customer_features)

# Train model
my_model = ml.fit(historical_features_df)

# Fetch online features
online_features = fs.get_online_features(customer_ids, customer_features)

# Predict using online features
prediction = my_model.predict(online_features)
~~~

页面下方四块：**Register**（注册表，供协作、开发）、**Ingest**（从批量和流式来源导入数据）、**Serve**（一致的特征读取接口，同时服务训练数据和在线低延迟 API）、**Monitor**（发布运行指标、统计信息，并接入现有监控基础设施）。

![Featureform：What is Featureform](slides/36_featureform.webp)

17:03 讲者最近还看到 **Featureform**，看起来也不错。页面写道：Featureform is a **virtual feature store**. It enables data scientists to define, manage, and serve their ML model's features. Featureform sits atop your existing infrastructure and orchestrates it to work like a traditional feature store. 图中包含 **Data Scientist**、**Feature Repository**、**Online Store Features**、**Models**、**Offline Store Training Sets**、**Batch Sources**、**Real-time Sources**、**Feature Governance**、**Feature Monitoring**、**Compute & Storage**。

17:09 讲者总结：**如果需要，就去了解这些方案；如果不需要，不必觉得非用不可。**

## 18. 存储与处理的最佳实践小结

![In summary](slides/37_in_summary_storage.webp)

17:16 小结：

- **Binary data (images, sound files, compressed texts) is stored as objects.**（二进制数据——图像、声音文件、压缩文本——以**对象**形式存储。）
- **Metadata (labels, user activity) is stored in database.**（元数据——标签、用户活动——存在**数据库**里。）
- **Don't be afraid of SQL, and know there are accelerated DataFrames**（不要害怕 SQL，也要知道有加速版的 DataFrame）
- **If dealing with logs and other sources of data, set up data lake**（如果要处理日志和其他分散的数据来源，建立**数据湖**把它们聚合到一处）
- **Set up a repeatable process to aggregate data needed for training.**（建立**可重复的流程**来聚合训练所需的数据，可能涉及 Airflow 之类的工具。）
  - **Depending on expense and complexity of processing, a feature store could be useful**（视处理的成本和复杂度而定，**特征存储**可能有用）
- **At training time, copy the data that is needed to a filesystem on a fast**，下一行开头被左下角摄像头遮住，能读到 “**e, and optimize GPU transfer.**”（训练时，把所需数据复制到快速本地磁盘上的文件系统，并优化 GPU 传输。）口播是 “a really fast **local drive**”。

## 19. 机器学习数据集：Hugging Face Datasets 与 Activeloop

![MLOps 全景图，高亮 Datasets](slides/38_landscape_datasets.webp)

18:16 那么专门为机器学习训练准备的**数据集**呢？

![Huggingface Datasets](slides/39_huggingface_datasets.webp)

18:22 **Hugging Face Datasets** 是一个很好的数据中心：

- **Over 8K datasets for vision, NLP, etc**（视觉、NLP、语音等方向有 8000 多个数据集）。页面截图上写着 **Datasets 8,721**，列出的数据集包括 red_caps、super_glue、GEM/wiki_lingua、codeparrot/github-code-clean、CodedotAI/code_clippy_github、sil-ai/bloom-lm 等。

![Example Dataset：Github-Code，底层为 Parquet 分片](slides/40_github_code_parquet.webp)

18:33 示例数据集 **Github-Code**：

- **Github-Code: >1TB of text**（超过 1TB 的文本）
- **Library allows you to stream it**（数据集库允许你**流式读取**，不必先下载 1TB 数据才能看样本）
- **Underlying format: Parquet**（底层格式是 Parquet）

数据集卡片：**The GitHub Code dataset consists of 115M code files from GitHub in 32 programming languages with 60 extensions totaling in 1TB of data.** The dataset was created from the public GitHub dataset on Google BigQuery.（GitHub Code 数据集包含来自 GitHub 的 **1.15 亿**个代码文件，涵盖 **32** 种编程语言、**60** 种扩展名，总计 **1TB** 数据。）

使用说明：**The GitHub Code dataset is a very large dataset so for most use cases it is recommended to make use of the streaming API of datasets. You can load and iterate through the dataset with the following two lines of code:**

~~~python
from datasets import load_dataset

ds = load_dataset("codeparrot/github-code", streaming=True, s
print(next(iter(ds)))

#OUTPUT:
{
  'code': "import mod189 from './mod189';\nvar value=mod189+1;
  'repo_name': 'MirekSz/webpack-es6-ts',
  'path': 'app/mods/mod190.js',
  'language': 'JavaScript',
~~~

load_dataset 这一行的数据集名中间和行尾被红圈以及卡片右边缘挡住，能读到的是 `ds = load_dataset("codeparrot/github-code", streaming=True, s`，红圈强调的是 **streaming=True**。

文件列表 github-code/data 显示大量 Parquet 分片，文件名形如 **train-00000-of-01126.parquet**、**train-00001-of-01126.parquet** 等，都以 **LFS** 存储，前几行大小为 **286 MB、289 MB、291 MB、287 MB、291 MB、288 MB、289 MB、288 MB**；提交信息 **fix dedup and add scala/typescript**，提交号 **d1387b6**，提示 **This view is limited to 50 entries.** 讲者口播：有**几千个 Parquet 表，每个大约半个 GB**，可以一块一块下载。

![RedCaps：12M 图文对](slides/41_redcaps.webp)

19:07 另一个示例数据集 **RedCaps**，讲者说它是最近发布的：

- **RedCaps: 12M image-text pairs**（1200 万图文对）
- **Need to download images yourself (multi-threaded!)**（需要自己下载图像，记得用多线程！数据集提供了示例代码）
- **Underlying format: images + JSON files**（底层格式是图像加 JSON 文件，JSON 里是标签或随图像附带的文本）

卡片：**RedCaps is a large-scale dataset of 12M image-text pairs collected from Reddit.**（RedCaps 是从 Reddit 收集的大规模数据集，包含 1200 万图文对。）卡片预处理说明：**This dataset doesn't download the images locally by default. Instead, it exposes URLs to the images.**（该数据集默认不把图像下载到本地，而是提供图像的 URL。）JSON 文件如 abandoned_2017.json、abandoned_2018.json、abandoned_2019.json、abandoned_2020.json、abandonedporn_2017.json 等。讲者说：**数据真正的基础格式就是 JSON 文件**，里面是指向对象的 URL，可以再去下载。

![CommonVoice：14K 小时语音](slides/42_common_voice.webp)

19:45 另一个示例数据集 **CommonVoice**：

- **CommonVoice: 14K hours of speech**（1.4 万小时语音）

卡片 common_voice_8_0：**The dataset currently consists of 14122 validated hours in 87 languages**（目前包含 **87** 种语言、**14122** 小时经过验证的语音）。格式是 **MP3 文件加记录转录文本的文本文件**。

![Activeloop](slides/43_activeloop.webp)

20:00 **Another interesting dataset-focused solution**（另一个有趣的以数据集为中心的方案）：**Activeloop**。

- **Explore, stream, and transform data without saving it all locally**（可以探索、流式传输和转换数据，而不必全部保存到本地）。

网站写着 **Database for AI**、**AI-native way of working with data. No boilerplate code.** 统计：**4.8k GITHUB STARS (TRENDING #1 IN PYTHON)**、**75+ CONTRIBUTORS (+10%)**、**1K+ COMMUNITY MEMBERS (+31%)**。

![Activeloop 的 COCO Training 数据集查看器](slides/44_activeloop_coco_viewer.webp)

20:13 Activeloop 有一个很酷的数据查看器，这里展示的是微软 **COCO** 计算机视觉数据集（“**COCO Training**”）。标签：**object detection**、**image**、**pose estimation**、**segmentation**；**Created by activeloop**；**Last updated 11/02/2021**；**Size of dataset Not Available**；**Number of tensors Not Available**；说明 “COCO is large-scale object detection, segmentation, and captioning dataset.”，基于 COCO 2017。右侧是分割结果缩略图。讲者说，要把数据拿到本地，只需一个简单的 **hub.load**。

## 20. 标注之前：也许不必标注——自监督学习

![May not have to label data!](slides/45_may_not_have_to_label.webp)

20:31 接下来讲**标注**。关于标注，首先要说的是：**也许我们不必标注数据！**

![Self-supervised learning](slides/46_self_supervised_learning.webp)

20:41 **自监督学习（self-supervised learning）是一个非常重要的想法：用数据的一部分去标注数据的另一部分**。幻灯片右侧写着 **Very important idea: Use parts of data to label other parts**。

左侧列出几种构造自监督任务的方式：

- **Predict any part of the input from any other part**（用输入的任意部分预测任意其他部分）
- **Predict the future from the past**（用过去预测未来）
- **Predict the future from the recent past**（用最近的过去预测未来）
- **Predict the past from the present**（用现在预测过去）
- **Predict the top from the bottom**（用下半部分预测上半部分）
- **Predict the occluded from the visible**（用可见部分预测被遮挡部分）
- **Pretend there is a part of the input you don't know and predict that.**（假装输入中有一部分你不知道，然后去预测它。）

图注：**Fig. 1: A great summary of how self-supervised learning tasks can be constructed (Image source: LeCun's talk)**，示意图按时间分为 Past、Present、Future →、← Past、Present、Future，标注 **Slide: LeCun**。

20:48 在自然语言中这非常普遍，后面的基础模型讲座会详细讲。比如给定一个句子，可以遮住句尾、用前半句预测结尾；也可以遮住句子中间、用整个句子预测中间；甚至可以遮住句首、用后面的部分预测开头。

21:16 在视觉中，可以提取图像块（patch），然后预测这些块之间的关系。图中一张猫的照片被分成编号 **1–8** 的块，右侧有 **Example**、**Question 1:**、**Question 2:**，并写出 **X = (…), Y = 3**。图注：**Fig. 4: Illustration of self-supervised learning by predicting the relative position of two random patches. (Image source: Doersch et al., 2015)**

参考：https://ai.facebook.com/blog/self-supervised-learning-the-dark-matter-of-intelligence 与 https://lilianweng.github.io/lil-log/2019/11/10/self-supervised-learning.html

![CLIP: (1) Contrastive pre-training](slides/47_clip_contrastive.webp)

21:23 甚至可以**跨模态**进行：

- **Works across modalities, too**
- **Note the "contrastive" training:**（注意这是“对比式”训练）
- **Minimize distance between image and its text**（最小化图像与其对应文本之间的距离）
- **Maximize distance between image and other texts**（最大化图像与其他文本之间的距离）

21:26 OpenAI 的 **CLIP**（之后几周会讲）就是这样以对比方式训练的：给模型一批图像和一批文本描述，学习目标是拉近图像嵌入与其对应文本嵌入的距离，推远图像嵌入与其他文本嵌入的距离。**这带来了很好的结果，是目前许多任务上最好的视觉模型之一。** 图中是 CLIP 的 “(1) Contrastive pre-training”：Text Encoder 与 Image Encoder 输出后计算相似度矩阵，文字包括 **Text Encoder**、**Image Encoder**、**I₁·T₁** 等。链接：https://github.com/openai/CLIP

## 21. 数据增强、合成数据与让用户帮你标注

![Image data augmentation](slides/48_image_data_augmentation.webp)

22:08 **Image data augmentation**：

- **Must do for training vision models**（训练视觉模型时**必须做**数据增强）。
- **Frameworks (e.g. torchvision) provide functions that do this**（torchvision 等框架提供了相应函数）。
- 增强包括改变亮度、对比度、裁剪、倾斜、翻转等各种变换，**基本不改变图像的含义，但改变了图像的像素**。右侧是同一批物体经过不同变换的网格图。
- 增强**通常在 CPU 上与 GPU 训练并行进行**。

链接：https://towardsdatascience.com/1000x-faster-data-augmentation-b91bafee896c

![Augmentation can replace labels：SimCLR](slides/49_simclr_augmentation_replaces_labels.webp)

22:36 有意思的是，**增强甚至可以替代标签**：

- **SimCLR: learning objective is to –**
  - **a) maximize agreement between augmented views of the same image**（最大化同一图像不同增强视图之间的一致性）
  - **b) minimize agreement between different images**（最小化不同图像之间的一致性）

图中 SimCLR 的流程标有 **augmentation**、**representation** 和 **repel**，结构是 **CNN** 加 **MLP**。讲者说：不使用标签，只靠数据增强和一个巧妙的学习目标，就能学到一个在监督任务上表现也很好的模型。

链接：https://ai.googleblog.com/2020/04/advancing-self-supervised-and-semi.html

![Other data augmentation](slides/50_other_data_augmentation.webp)

23:18 非视觉数据的增强：

- **Tabular**：**Delete some cells to simulate missing data**（删除一些单元格，模拟缺失数据）
- **Text**：**No well established techniques, but replace words with synonyms, change order of things.**（没有公认成熟的技术，但可以删除词、用同义词替换、改变顺序。）
- **Speech**：**Change speed, insert pauses, add audio effects**（改变速度、插入停顿、删除片段、加回声等音效、去掉某些频段）。图中四个波形标题：**Cropping out a portion**、**Changing Speed**、**Injecting Noise**、**Masking Frequency**。

链接：https://github.com/makcedward/nlpaug

![Synthetic data](slides/51_synthetic_data_ocr.webp)

23:54 **合成数据**也能让你免费得到标签：因为你是**用标签生成数据**，所以你知道标签是什么。

- **Underrated idea that is often worth starting with**（一个被低估的想法，常常值得从它开始）。课程实验里也会这么做。

幻灯片引用 Dropbox 博客 **“Creating a Modern OCR Pipeline Using Computer Vision and Deep Learning”**（Brad Neuberg | April 12, 2017），图为 **Synthetically generated word images**（合成生成的单词图像）。链接：https://blogs.dropbox.com/tech/2017/04/creating-a-modern-ocr-pipeline-using-computer-vision-and-deep-learning/

![This can get pretty deep!](slides/52_synthetic_receipts_deep.webp)

24:10 但这件事**可以做得很深**：甚至可以用 **3D 渲染引擎**生成非常逼真的视觉数据，并且**确切知道图像中每个东西的标签**。幻灯片展示了一个收据识别项目，列出需要模拟的因素：

- Receipt crinkliness
- Receipt curvature
- Receipt alignment with camera
- Receipt ink fadedness
- Receipt paper glossiness
- Table material
- Camera flash
- Camera location
- Camera direction
- Camera exposure
- Camera focal distance
- Camera aperture size
- Environment ambient brightness
- Primary light location

署名：**Andrew Moffat - https://github.com/amoffat/metabrite-receipt-tests**

![Ask your users to label data for you!](slides/53_ask_users_to_label.webp)

24:25 如果你有用户，也可以**请用户帮你标注数据**：

- **Enables rapid improvement with user labels**（用用户标签实现快速改进）

讲者很喜欢 Google Photos 的做法：它总是问 “**Same or different person?**”（是同一个人还是不同的人？），按钮为 **Same**、**Different**、**Not sure**。这有时被称为**数据飞轮（data flywheel）**：用户有动力回答，因为这能改善自己使用产品的体验，同时也帮助 Google 训练模型，因为用户在不断生成数据。

## 22. 通常仍要标注：标注界面、规则与质量保证

![But usually: label data...](slides/54_usually_label_data.webp)

24:48 **但通常你还是得标注一些数据。** 幻灯片是一张卫星图像及其语义分割结果，图例：**Buildings、Misc.、Roads、Tracks、Trees、Crops、Standing Water、Large Vehicles、Small Vehicles**。

![标注界面：HIVE](slides/55_annotation_ui_hive.webp)

24:54 **数据标注总有一套标准功能**：

- **Standard set of features:**
  - **bounding boxes, segmentations, keypoints, cuboids**
  - **set of applicable classes**

  讲者补充：文本可以做词性标注，还有类别、描述文字等。

界面左上角是 **HIVE**，导航为 Home、Products、Documentation、About。下方工具：**Categorization**、**Bounding Box**、**Semantic Segmentation**、**Line Annotation**、**Keypoint Annotation**、**Cuboid Annotation**、**Contour Annotation**、**Poly Mask Annotation**、**Polygonal Annotation**。图中车辆标注为 **Car - Sedan**、**Car - Hatchback**。

![Training the annotators is crucial](slides/56_training_annotators_quality.webp)

25:06 **更重要的是训练标注员**。无论谁来标注，都要确保他们有一本**完整的规则手册**，因为对任务可以有多种合理的理解。

- **Rule 1: Include all visible part and draw as tightly as possible.**（规则 1：包含所有可见部分，并尽可能贴合地画。）

狐狸的例子：

| 示例 | 判定 |
| --- | --- |
| 框住狐狸所有可见部分且贴合 | **CORRECT** |
| 框太大 | **WRONG: must be as tight as possible!** |
| 漏掉部分可见区域 | **WRONG: must include all visible parts!** |
| 两只狐狸在石头上，框住可见部分 | **CORRECT** |
| 框得过宽 | **WRONG: occluded parts do not matter as long as all visible parts are included.** |

来源：**Source: cs.stanford.edu**。讲者口头举例：如果只看到狐狸的头，应该只标头，还是标出石头后面整只狐狸的推测位置？这并不清楚，所以需要规则。

右侧质量图 **Training Data Quality**：**90% Reviewed**、**12,544** 个踩、**1,250** 个赞；纵轴 **Consensus**；横轴分箱 **10-20、20-30、30-40、40-50、50-60、60-70、70-80、80-90、90-100**；一条水平线标注 **80% of labels**。图注 **Quality assurance is key**。

25:33 **质量保证是标注工作的关键**，因为不同的人遵守规则的能力不同。

## 23. 标注劳动力：全服务公司、自雇标注员与众包

![Sources of Labor](slides/57_sources_of_labor.webp)

25:46 从哪里找人来标注？

- **Full-service data labeling**（全服务数据标注公司）
- **Hire own annotators, promote best ones to quality control**（自己雇标注员，通常是兼职，把最能干的人提升到质量控制岗位）
- 也可以**众包**，过去流行用 **Mechanical Turk**。

![Full Service Companies](slides/58_full_service_companies.webp)

26:06 **Data labeling requires separate software stack, temporary labor, and quality assurance. Makes sense to outsource.**（数据标注需要单独的软件栈、临时劳动力和质量保证，所以外包是合理的。）讲者口播：全服务公司为你提供软件栈、完成标注的劳动力和质量保证，使用它们大概是合理的。

- **Dedicate several days to selecting the best one for you:**（花几天时间挑选最适合你的那一家：）
  - **Label gold standard data yourself**（先自己标注一些**金标准**数据，确保理解任务，并有可以用来评估各家公司的基准）
  - **Sales calls with several contenders, ask for work sample on same data**（和几家候选公司通话，或者如果对方允许在线试用就直接试用，并索要在同一数据上的工作样本）
  - **Ensure agreement with your gold standard, and evaluate on value**（确保样本与你的金标准一致，再比较标注价格，按价值评估）

## 24. 标注工具：Scale.ai、Labelbox、Supervisely、Label Studio、Diffgram

![Scale.ai is a dominant data labeling solution](slides/59_scale_ai.webp)

26:46 **Scale.ai 大概是当今占主导地位的数据标注方案**。它采用 **API 方式**：你为他们创建任务，然后接收结果。

页面标签：SELF DRIVING CARS、DRONES、ROBOTICS、AR & VR、RETAIL；标注类型：Sensor Fusion、Video、Semantic Segmentation、Cuboids、Polygons、2D Boxes、Lines & Splines。说明文字：**"Please label all cars, pedestrians, and cyclists in each frame."** 下方有 **RUN CODE**、**READ MORE**。

~~~javascript
client.createLidarAnnotationTask({
  'instruction': 'Please label all cars, pedestrians, and
cyclists in each frame.',
  'labels': ['car', 'pedestrian', 'cyclist'],
  'meters_per_unit': 2.3,
  'max_distance_meters': 30
}, (err, task) => {
  // do something with task
});
~~~

![And there are many others：Labelbox 与 Supervisely](slides/60_labelbox_supervisely.webp)

27:00 **还有很多其他标注工具**，比如 **Labelbox** 和 **SUPERVISELY**，还有许许多多。Labelbox 页面写着 “The best way to … manage training d…”。Supervisely 的标签页包括 BOUNDING BOX、POLYGON、PIXELWISE、TAG、HOTKEYS、LABELING HISTORY，提示 “Leverage best in class annotation platform”；图中框的标签有 plant_size: medium、macbook pro 2016、lamp_color: black。

![Label Studio](slides/61_label_studio.webp)

27:06 **Label Studio** 是一个开源方案：

- **Open-source edition to run yourself**（开源版可以自己运行，比如在自己机器的 Docker 容器里）
- **Enterprise edition for managed hosting**（企业版提供托管）
- **Using in lab!**（实验课会用！）

界面截图包括 “2. Edit Labeling config”、“3. Inspect Interface preview”、“Label the image with polygons”、“Classify the text”，以及任务网格 **Tasks 14/14**、**Image / Grid**、**Unlabeled**。它有很多针对文本、图像的界面，可以自定义界面，**甚至可以接入模型，用主动学习来辅助标注**。

![Diffgram](slides/62_diffgram.webp)

27:33 **Another open-source solution may be even better**（另一个开源方案也许更好）。讲者说自己没有亲自用过 Diffgram，但对方声称比 Label Studio 更好，看起来也不错。对比标题 **Overall Diffgram has:**，条目包括：Easier UI based customization；More extensive automations；Similar media type coverage；Greater depth of image features；Greater depth of video features；Greater depth of text features；3D Support (Missing in Labelstudio)；Feature Store – Ingest, Store, Query, Stream (Missing in Labelstudio)；Better Scale；Overall Richness of Features；Ease of use, with everything available on the UI；All in one product, truly open source。横幅：**Open Source Data Labeling Platform**。

## 25. 数据探索与弱监督：Aquarium、Scale Nucleus、Snorkel

![Aquarium 与 Scale Nucleus](slides/63_aquarium_scale_nucleus.webp)

27:44 讲者见过一些软件提供一个有意思的功能：

- **Key feature: see where your current model performs poorly, and label that data**（关键功能：看当前模型在哪里表现差，然后去标注那部分数据）。

具体做法是用当前模型在你的数据上评估，然后探索它的表现，从而方便地选出需要进一步标注的数据子集，或者发现标注中的错误，并理解模型在数据上的表现。**Aquarium Learning** 和 **Scale Nucleus** 都是这类方案。链接：https://scale.com/nucleus 与 https://www.aquariumlearning.com

![Weak supervision：Snorkel](slides/64_weak_supervision_snorkel.webp)

28:16 你可能听说过 **Snorkel**，它使用**弱监督（weak supervision）**的思想。

- **Snorkel**
  - **Open-source project snorkel.org**
  - **Commercial platform snorkel.ai**
- **Rubrix: open-source solution**（讲者最近看到的 Rubrix，思路非常相似，完全开源）

28:23 如果你有大量数据要标注，其中一部分可能很容易标。比如标注文本情感时，如果文本里用了 “wonderful”，那大概是正面的。于是可以写一条规则：如果文本包含 “wonderful”，就打上正面标签。写若干个这样的**标注函数（labeling function）**，软件会**智能地把它们组合起来**，这可能是快速处理大量数据的办法。

页面文字：**Label, augment, and build training data programmatically**。代码示例是垃圾评论检测，与口播的情感例子不同：

~~~python
from snorkel.labeling import labeling_function

@labeling_function()
def lf_contains_link(x):
    # Return a label of SPAM if "http" in comment text, otherwise ABSTAIN
    return SPAM if "http" in x.text.lower() else ABSTAIN
~~~

## 26. 标注结论

![Conclusions](slides/65_labeling_conclusions.webp)

29:08 标注部分的结论：

- **Think of how you can do self-supervised learning**（先想想怎样做自监督学习，从而避免标注）
- **Use labeling software and get to know your data by labeling it yourself for a while**（如果需要标注——你很可能需要——就使用标注软件，并亲自标注一段时间，真正了解你的数据）
- **Write out detailed rules and outsource to full-service company if you can afford it**（之后写出详细规则，如果负担得起就外包给全服务公司）
- **Else, hiring part-time makes more sense than trying to make crowdsourcing work**（否则，雇兼职比设法让众包奏效更合理）。讲者说，如果不想外包或负担不起，就雇一些兼职承包商，不要试图众包：众包有大量质量保证的开销；**找一个你信任的好人，让他来标注要好得多**。

## 27. 数据版本控制的四个层级

![MLOps 全景图，高亮 Versioning](slides/66_landscape_versioning.webp)

29:52 本讲最后一部分是**版本控制**。

![Data Versioning 的四个层级](slides/67_data_versioning_levels.webp)

29:56 讲者把数据版本控制看作一个**谱系**：

- **Level 0: unversioned**（未版本化）
- **Level 1: versioned via snapshot at training time**（训练时通过快照版本化）
- **Level 2: versioned as a mix of assets and code**（作为资产与代码的混合来版本化）
- **Level 3: specialized data versioning solution**（专门的数据版本控制方案）

![Level 0](slides/68_versioning_level0.webp)

30:06 **Level 0 是不好的**，标有红色叉：

- **Data lives on filesystem/S3 and database**（数据就放在文件系统、S3 或数据库里），没有版本。
- **Problem: Deployed machine learning models are part code, part data. If data is not versioned, deployed models are not versioned.**（问题：部署的机器学习模型一部分是代码，一部分是数据。如果数据没有版本，部署的模型实际上也没有版本。）
- **Problem you will face: inability to get back to a previous level of performance**（你会遇到的问题：性能某天下降时，无法回到之前的高性能水平）。

![Level 1](slides/69_versioning_level1.webp)

30:44 **Level 1**（红色叉）：

- **Data is versioned by storing a snapshot of everything at training time**（每次训练时保存所有数据的快照，存在某处）。
- **This kind of works, but would be far better to be able to version data just as easily as code.**（这样勉强可行，因为可以通过重新训练回到那个性能；但如果能像版本化代码一样轻松地版本化数据，而不用单独的流程，会好得多。）

![Level 2](slides/70_versioning_level2.webp)

31:03 **Level 2**（绿色勾）：

- **Data is versioned as a mix of assets and code.**（数据作为资产与代码的混合来版本化，和代码完全一样地版本化。）
- **Heavy files stored in S3, with unique ids. Training data is stored as JSON or Parquet, referring to these ids and include relevant metadata (labels, user activity, etc).**（大文件存在 S3，带唯一 id；训练数据存成 JSON 或 Parquet，引用这些 id，并包含标签、用户活动等相关元数据。）

讲者举例：一个由音频文件和文本转录组成的数据集。把音频文件上传到 S3（它们大概本来就在那里），标签存成 Parquet 或 JSON 文件，内容是 S3 URL 和对应的转录。

- **Data files can get big, but using git-lfs lets us store them just as easily as code.**（数据文件可能很大，但用 **git-lfs**（Large File Storage）就能像存代码一样轻松地存它们。）git add 会像版本化代码文件一样版本化数据文件。**这完全可行。**

![Level 3](slides/71_versioning_level3.webp)

31:55 **Level 3** 同时标有绿色勾和红色叉：

- **Specialized solutions for versioning data, usually helping you store large files.**（专门用于数据版本控制的方案，通常帮助你直接存储大文件。）
- **Could totally make sense, but don't assume you need it right away!**（完全可能有意义，但不要假设你一开始就需要它！）

32:09 讲者说：**如果能用 git lfs 解决，这就是 FSDL 的推荐**。如果开始撑不住了，Level 3 版本控制的领先方案是 **DVC**。

## 28. 版本控制方案对比与 DVC

![Data Versioning Solutions](slides/72_versioning_solutions_table.webp)

32:22 幻灯片比较了不同的版本控制方案。列：**Open Source**、**Data Format Agnostic**、**Cloud/Storage Agnostic\***（脚注：Supports most common cloud and storage types）、**Simple to Use**、**Easy Support for BIG Data**。

| 方案 | Open Source | Data Format Agnostic | Cloud/Storage Agnostic* | Simple to Use | Easy Support for BIG Data |
| --- | --- | --- | --- | --- | --- |
| **DVC** | ✓ (Apache 2.0) | ✓ | ✓ | ✓ | ✗ |
| **DELTA LAKE** | ✓ (Apache 2.0) | ✗ | ✓ | ✗ | ✓ |
| **Git Large File Storage** | ✓ (MIT) | ✓ | ✗ | ✓ | ✗ |
| **Pachyderm** | ✓ ⚠ (Non-standard license) | ✓ | ✓ | ✗ | ✓ |
| **DOLT** | ✓ (Apache 2.0) | ✗ | ✗ | ✗ | ✗ |
| **lakeFS** | ✓ (Apache 2.0) | ✓ | ✗ | ✗ | ✓ |

底部红字：**Warning: This is biased toward DVC**（警告：这张表偏向 DVC），因为表格出自一个相当于 “DVC 的 GitHub” 的方案 **DAGsHub**。来源：https://dagshub.com/blog/data-version-control-tools/

![DVC：Open-source Version Control System for Machine Learning Projects](slides/73_dvc_pipeline.webp)

32:35 **DVC 的工作方式**：左侧标题 **Open-source Version Control System for Machine Learning Projects**。

1. 添加数据文件。说明文字：**DVC stores information about your data file in a special .dvc file, that has a human-readable description and can be committed to Git to track versions of your file.**

~~~bash
$ dvc add data.xml
$ git add .gitignore data.xml.dvc
$ git commit -m "add source data to DVC"
~~~

   它最基本的功能是上传到 S3、Google Cloud Storage 或你配置的其他网络存储。**每次提交时，它会把数据上传到某处并确保有版本**，所以像是 git lfs 的替代品，但还能做得更多。

2. 记录数据处理步骤：

~~~bash
$ dvc run \
    -d prepare.py -d data.xml \
    -o data.tsv -o data-test.tsv \
    python prepare.py data.xml
~~~

3. 记录流水线的血缘：

~~~text
The first stage, feature extraction:
~~~

~~~bash
$ dvc run -d featurization.py -d data.tsv \
    -o matrix.pkl \
    python featurization.py data.tsv matrix.pkl
~~~

~~~text
The second stage, training:
~~~

~~~bash
$ dvc run -d train.py -d matrix.pkl \
    -o model.pkl \
    python train.py matrix.pkl model.pkl
~~~

~~~text
Let's commit meta-files that describe our pipeline:
~~~

~~~bash
$ git add .gitignore matrix.pkl.dvc model.pkl.dvc
$ git commit -m "add featurization and train steps to the pipe
~~~

   最后这条提交信息在屏幕上显示到 “to the pipe” 为止。

4. 查看流水线：

~~~bash
$ dvc pipeline show --ascii model.pkl.dvc --outs
~~~

   图中依赖关系：data.xml 分成 data.tsv 和 data-test.tsv，data.tsv 生成 matrix.pkl，matrix.pkl 生成 model.pkl。

33:03 DVC 还能**记录数据的血缘**：这份数据究竟是怎样生成的，这个模型产物是怎样生成的。可以用 dvc run 标记，再用 DVC 重建流水线。

## 29. 研究领域：隐私

![Research Area: Privacy](slides/74_privacy_federated_differential.webp)

33:20 最后一件事：FSDL 经常收到关于**隐私敏感数据**的问题。**这仍然是一个研究领域，没有可以真正推荐的现成方案。**

- **Federated Learning: training a global model from data on local devices, without ever having access to the data**（联邦学习：用本地设备上的数据训练全局模型，而训练过程从不直接接触这些数据）。图中 **Federated Server** 持有 **Global Model**，与 **Community Hospital**、**Research Medical Center**、**Cancer Treatment Center** 通信，每个机构都有 **Privacy Preserving** 和 **Local Model**，以及 **Private Data**。服务器告诉本地模型该做什么，再把结果同步回来。挑战：**Expensive Communication**、**Systems Heterogeneity**、**Statistical Heterogeneity**、**Privacy Concerns**。
- **Differential privacy: aggregating data such that individual points cannot be identified**（差分隐私：以无法识别单个数据点的方式聚合数据）。即使你拥有数据，聚合后也无法了解单个数据点，因此在敏感数据上训练应当是安全的。
- **Another topic: Learning on encrypted data**（另一个同类话题：在加密数据上学习）。数据是加密的、你无法解密，但能否仍然在上面做机器学习并得到有用的模型？

链接：https://blog.ml.cmu.edu/2019/11/12/federated-learning-challenges-methods-and-future-directions/ 与 https://blogs.nvidia.com/blog/2019/10/13/what-is-federated-learning/

34:36 这三件事都是研究领域，讲者不知道有真正好用的现成方案。

34:45 讲者结束：that's concludes our lecture on data management, thank you.

---

## 30. 工程经验

1. **把时间花在数据上。** 在探索数据上花的时间要比你愿意花的多 10 倍；修复、增加或增强数据通常是提升性能的最好办法。
2. **保持简单。** 数据工具名词很多，不必全部采用；一台多核、大内存的机器加一个脚本或 UNIX 管道，常常比分布式框架更快、更省事。命令行例子里 Hadoop 用了 **26 minutes**，UNIX 管道 **70 seconds**，并行版本 **18 seconds**。
3. **按数据类型选存储。** 图像、声音、压缩文本等二进制数据作为对象放在对象存储；标签、用户活动等元数据放在数据库；**不要把二进制数据存进数据库**，只存对象存储 URL。
4. **记住数量级。** NVMe SSD 比机械硬盘快约两个数量级；训练时把数据复制到 GPU 旁边的快速本地磁盘，并优化 GPU 传输。延迟尺度上，L1/L2 缓存访问是 **1 ns**，内存访问是 **100ns**，从机械硬盘读 1MB 是 **20 ms**。
5. **一开始就用数据库。** 处理相互引用的对象集合时，自己写的代码最终会变成一个糟糕的数据库；多数情况下选 Postgres，小项目 SQLite 足够。
6. **SQL 和 DataFrame 都要会。** SQL 是结构化数据的标准接口；pandas 慢时试 Dask，有 GPU 时试 RAPIDS。
7. **表格数据优先考虑 Parquet。** 它快、紧凑、默认压缩、使用广泛；元数据也可以用压缩的 JSON/文本。
8. **日志等分散来源先汇入数据湖（ELT）**，再建立可重复的流程聚合训练数据；流程复杂时再考虑 Airflow、Prefect、Dagster。
9. **特征存储只在需要时引入。** 它解决训练与生产处理不一致、重训练重复计算的问题，但不是必需品。
10. **先想办法不标注。** 自监督学习、数据增强（SimCLR）、合成数据、用户反馈飞轮都能减少标注量。
11. **必须标注时，先自己标一段时间**，写出完整规则手册，再决定外包；训练标注员和质量保证比选哪种标注界面更重要。
12. **外包前做金标准对比**：自己标金标准，找几家候选要同一数据上的样本，看与金标准的一致性，再比较价格。雇得起就用全服务公司，否则雇兼职，比众包更容易保证质量。
13. **数据版本至少做到 Level 2。** 模型一部分是代码、一部分是数据，数据没有版本，模型就无法回退。大文件放 S3，元数据用 JSON/Parquet 引用 id，再用 git-lfs 和代码一起版本化；git-lfs 不够用时再考虑 DVC。
14. **隐私保护训练仍是研究问题**：联邦学习、差分隐私、加密数据上的学习目前没有可直接推荐的现成方案。

## 31. 数字核对与口播勘误

| 位置 | 屏幕 / 依据 | 口播或易错点 | 笔记采用 |
| --- | --- | --- | --- |
| Vicki Boykis 投票 | **6%** Picking features/models；**67%** Cleaning data/Moving data；**4%** Deploying models in prod；**23%** Analyzing/presenting data；**2,116 votes** | — | 按屏幕 |
| 推文互动 | Katherine Scott **571** 赞；abhishek **149** Retweets、**56** Quote Tweets、**1,523** Likes | — | 按屏幕 |
| 探索数据时间 | **Spend 10x as much time exploring the data** | 口播 **about 10 times** | 按屏幕 |
| 磁盘速度 | 横轴 **Speed (MB/s)** 刻度 **0、500、1000、1500、2000、2500、3000、3500** | 口播最慢与最快相差 **two orders of magnitude**；口播把最慢的一类说成 “sata spinning disks” | 柱子位置对照刻度描述；差距按口播两个数量级 |
| 延迟数字 | **1 ns (1s)**；**100ns (~1.5m)**；**250 μs (~2.5 days)**；**1 ms (~1.5 weeks)**；**20 ms (~7 months)**；**150 ms (~5 years)**；对比短条 **250 μs**、**1**、**20 ms** | 口播把机械硬盘一项说成 “one megabit”，屏幕是 **Read 1MB**；口播把 1 纳秒说成 “a name a second” | 按屏幕 |
| OLTP 示例 | 能读到 “…omments where…” | 口播 **select all the comments for this given user** | 能读到的文字照屏幕，完整例子按口播 |
| SQL / pandas 结果 | **4 / 2.812500**、**45 / 3.102889**、**57 / 3.167895**、**45 / 2.673778**、**15 / 2.714000**、**42 / 2.875476**、**19 / 3.516842**、**17 / 3.030000** | — | 按屏幕 |
| 命令行对比 | 标题 **235x**；文章日期 **January 18, 2014**；**26 minutes**；**70 seconds**；**18 seconds** | 与口播一致；**32 core pc** 为口播 | 按屏幕 |
| Hugging Face | 标题 **Over 8K datasets**；页面 **Datasets 8,721** | 口播 **over 8,000** | 按屏幕 |
| Github-Code | **>1TB of text**；**115M code files**、**32 programming languages**、**60 extensions**、**1TB**；分片名 **train-00000-of-01126.parquet**，前几行 **286 MB、289 MB、291 MB、287 MB、291 MB、288 MB、289 MB、288 MB** | 口播 **115 million**；**thousands of parquet tables, each about half a gig** | 按屏幕，分片数量与单片大小的口播另行记录 |
| RedCaps | **12M image-text pairs** | 口播 **12 million** | 按屏幕 |
| Common Voice | **14K hours**；卡片 **14122 validated hours in 87 languages** | 口播 **14,000 hours**、**87 languages**；口播说 “common voice from wikipedia” | 数字按屏幕；Common Voice 是 Mozilla 的语音项目，口播中的 “from wikipedia” 不作为数据来源 |
| Activeloop | **4.8k GITHUB STARS**、**75+ CONTRIBUTORS (+10%)**、**1K+ COMMUNITY MEMBERS (+31%)**；COCO **Last updated 11/02/2021** | — | 按屏幕 |
| 标注质量图 | **90% Reviewed**、**12,544** 踩、**1,250** 赞、**80% of labels**；分箱 **10-20 … 90-100** | — | 按屏幕 |
| Scale.ai 代码 | **'meters_per_unit': 2.3**、**'max_distance_meters': 30** | — | 按屏幕 |
| 小结最后一条 | “…filesystem on a fast”，换行后能读到 “e, and optimize GPU transfer.” | 口播 **really fast local drive** | 按口播补为 local drive |
| 专名听写 | 屏幕 **Sergey Karayev**、**Michelangelo**、**Tecton**、**Feast**、**Featureform**、**Dagster**、**RedCaps**、**Supervisely**、**Diffgram**、**Rubrix**、**Pachyderm**、**lakeFS**、**DAGsHub** | 字幕写成 “sergey”、“michelangelo”、“tecton”、“dagster”、“red caps”、“supervisedly”、“diff gram”、“rubrics”、“dags hub” 等小写或拆写 | 专名按屏幕 |
| 其他听写 | 屏幕 **MLOps**、**OLAP**、**OLTP**、**DASK**、**SimCLR** | 字幕写成 “ammo ops / mo ops”、“all laps / olaps”、“otps / otp”、“das”、“simclear” | 按屏幕 |

## 32. 本讲关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本讲视频 | https://www.youtube.com/watch?v=Jlm4oqW41vY |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| 课程页 | https://fullstackdeeplearning.com/course/2022/lecture-4-data-management/ |
| 课件 | https://drive.google.com/file/d/17Ak9mxNBIAv_FHUZsneqSWSud9Dh7F3i/view?usp=sharing |
| Data Science is Different（Vicki Boykis） | https://veekaybee.github.io/2019/02/13/data-science-is-different/ |
| SSD vs HDD 速度 | https://voltcave.com/ssd-vs-hdd/ |
| 数据仓库与 ETL 图 | https://addepto.com/implement-data-warehouse-business-intelligence/ |
| Throw your data in a lake | https://medium.com/data-ops/throw-your-data-in-a-lake-32cd21b6de02 |
| Designing Data-Intensive Applications | https://dataintensive.net |
| pandas 与 SQL 对照 | https://pandas.pydata.org/docs/getting_started/comparison/comparison_with_sql.html |
| 命令行比 Hadoop 快 235 倍 | https://adamdrake.com/command-line-tools-can-be-235x-faster-than-your-hadoop-cluster.html |
| Uber Michelangelo | https://eng.uber.com/michelangelo-machine-learning-platform/ |
| Tecton | https://www.tecton.ai |
| 自监督学习：智能的暗物质 | https://ai.facebook.com/blog/self-supervised-learning-the-dark-matter-of-intelligence |
| Lilian Weng 自监督学习综述 | https://lilianweng.github.io/lil-log/2019/11/10/self-supervised-learning.html |
| CLIP | https://github.com/openai/CLIP |
| SimCLR | https://ai.googleblog.com/2020/04/advancing-self-supervised-and-semi.html |
| nlpaug | https://github.com/makcedward/nlpaug |
| Dropbox OCR 合成数据 | https://blogs.dropbox.com/tech/2017/04/creating-a-modern-ocr-pipeline-using-computer-vision-and-deep-learning/ |
| 合成收据测试 | https://github.com/amoffat/metabrite-receipt-tests |
| Scale Nucleus | https://scale.com/nucleus |
| Aquarium | https://www.aquariumlearning.com |
| 数据版本控制工具对比 | https://dagshub.com/blog/data-version-control-tools/ |
| 联邦学习：挑战、方法与未来 | https://blog.ml.cmu.edu/2019/11/12/federated-learning-challenges-methods-and-future-directions/ |
| 什么是联邦学习（NVIDIA） | https://blogs.nvidia.com/blog/2019/10/13/what-is-federated-learning/ |

## 33. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场：机器学习有一半是在处理数据 |
| 00:36 | 本讲三个要点 |
| 01:18 | MLOps 全景图中的 Data；数据来源的多种可能 |
| 02:20 | 基础：文件系统、对象存储、数据库 |
| 02:28 | 文件系统与磁盘速度 |
| 03:32 | 你应该知道的延迟数字 |
| 05:15 | 本地数据格式 |
| 05:48 | 对象存储 |
| 06:34 | 数据库 |
| 07:38 | 你大概应该用数据库 |
| 08:40 | 数据仓库、OLAP 与 OLTP、ETL |
| 10:02 | 数据湖与 ELT |
| 10:24 | 湖仓合一趋势；Designing Data-Intensive Applications |
| 10:48 | 探索数据：SQL 与 DataFrame |
| 11:35 | pandas、Dask、RAPIDS |
| 12:08 | 处理数据：照片流行度预测器 |
| 12:50 | 任务依赖与理想的工作流 |
| 13:32 | Airflow、分发任务、Prefect、Dagster |
| 14:21 | 保持简单：命令行与 Hadoop 对比 |
| 15:50 | 特征存储：Uber Michelangelo、Tecton、Feast、Featureform |
| 17:16 | 存储与处理小结 |
| 18:16 | Hugging Face Datasets；Github-Code、RedCaps、Common Voice；Activeloop |
| 20:31 | 也许不必标注；自监督学习与 CLIP |
| 22:08 | 图像增强、SimCLR、其他数据增强 |
| 23:54 | 合成数据 |
| 24:25 | 让用户标注 |
| 24:48 | 标注界面、训练标注员、质量保证 |
| 25:46 | 标注劳动力与全服务公司的选择 |
| 26:46 | Scale.ai、Labelbox、Supervisely、Label Studio、Diffgram |
| 27:44 | Aquarium、Scale Nucleus、Snorkel 弱监督 |
| 29:08 | 标注结论 |
| 29:52 | 数据版本控制四个层级 |
| 32:22 | 版本控制方案对比与 DVC |
| 33:20 | 研究领域：隐私 |
| 34:45 | 结束 |
