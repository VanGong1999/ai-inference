# FSDL 2022 第 1 讲｜When to Use ML and Course Vision 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Josh Tobin** 这一讲的全部内容：FSDL 2022 的**课程愿景**（为什么 ML 产品走向主流、为什么“会训练模型”不等于“会做 ML 产品”）、**什么时候该用机器学习**（失败率、复杂度、高影响 / 低成本的选题框架、可行性评估、三类产品原型）、以及贯穿全课的 **ML 项目生命周期**（以机器人位姿估计为贯穿案例）。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、图表和架构图截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 01: When to Use ML and Course Vision (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=-Iob-FW5jVM |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（**第 1** 集） |
| 时长 | **53:33**（3213 秒） |
| 主讲 | **Josh Tobin**（Gantry 联合创始人兼 CEO；此前为 OpenAI 研究科学家；UC Berkeley AI 博士） |
| 频道 / 上传 | **The Full Stack**；课程页标注 **August 8, 2022** |
| 源视频分辨率 | **1664×1080**（30 fps，画面比例 208:135）；笔记截图把**完整画面**居中放到 **1920×1080** 画布上，左右各留黑边，**不裁切** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-1-course-vision-and-when-to-use-ml/ |
| 官方课件 | https://fsdl.me/2022-lecture-01-slides |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Intro |
| 00:34 | Course Vision |
| 12:06 | Course Logistics |
| 14:12 | When to use machine learning |
| 20:06 | How to pick problems to solve with ML |
| 47:24 | Lifecycle of a ML project |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、列表以**屏幕为准**；口播听写误差见文末「数字核对与口播勘误」。本讲是 Josh 一人讲授，没有单独的观众问答环节。

**画面说明**：源画面为 1664×1080，内容铺满整个宽度。截图保留完整帧，居中放入 1920×1080，左右黑边各约 128 像素。讲者圆形摄像头位于左下角，一并保留；个别幻灯片左下角的来源链接或柱状图左侧刻度会被摄像头挡住，正文按画面上能读到的内容记录，并在必要时补全被挡住的来源文字。

---

## 目录

1. [开场与本讲议程](#1-开场与本讲议程)
2. [课程愿景：FSDL 是给谁的](#2-课程愿景fsdl-是给谁的)
3. [从 2018 到 2022：ML 走向主流](#3-从-2018-到-2022ml-走向主流)
4. [为什么变了：模型训练的商品化](#4-为什么变了模型训练的商品化)
5. [2020 年代会怎样：AI 冬天与课程猜想](#5-2020-年代会怎样ai-冬天与课程猜想)
6. [“Flat-earth” ML 与 ML 产品工程的外环](#6-flat-earth-ml-与-ml-产品工程的外环)
7. [本课定位、目标与非目标](#7-本课定位目标与非目标)
8. [ML-powered products 与 MLOps](#8-ml-powered-products-与-mlops)
9. [讲师、课程历史与开发方式](#9-讲师课程历史与开发方式)
10. [课程安排：Discord、课程项目与 Labs](#10-课程安排discord课程项目与-labs)
11. [课程愿景小结](#11-课程愿景小结)
12. [什么时候用 ML：本节要点与失败率](#12-什么时候用-ml本节要点与失败率)
13. [项目为什么失败，以及价值必须盖过复杂度](#13-项目为什么失败以及价值必须盖过复杂度)
14. [开工前的三个问题](#14-开工前的三个问题)
15. [如何挑选 ML 问题：高影响、低成本](#15-如何挑选-ml-问题高影响低成本)
16. [高影响的四个心智模型](#16-高影响的四个心智模型)
17. [别人在做什么：Netflix、Algorithmia、论文与案例](#17-别人在做什么netflixalgorithmia论文与案例)
18. [可行性的三个成本驱动](#18-可行性的三个成本驱动)
19. [准确率要求为什么特别贵](#19-准确率要求为什么特别贵)
20. [可行性很难判断：漫画、围棋与“1 秒规则”](#20-可行性很难判断漫画围棋与1-秒规则)
21. [现在仍然难的问题，以及难题的类型](#21-现在仍然难的问题以及难题的类型)
22. [如何做一次 ML 可行性评估](#22-如何做一次-ml-可行性评估)
23. [三类产品原型：定义、例子与关键问题](#23-三类产品原型定义例子与关键问题)
24. [数据飞轮](#24-数据飞轮)
25. [原型在影响–可行性矩阵上的位置，以及如何移动](#25-原型在影响可行性矩阵上的位置以及如何移动)
26. [避免工具崇拜：合理规模的 MLOps](#26-避免工具崇拜合理规模的-mlops)
27. [贯穿案例：位姿估计与抓取](#27-贯穿案例位姿估计与抓取)
28. [ML 项目生命周期](#28-ml-项目生命周期)
29. [收尾](#29-收尾)
30. [工程经验](#30-工程经验)
31. [数字核对与口播勘误](#31-数字核对与口播勘误)
32. [本讲关键链接速查](#32-本讲关键链接速查)
33. [附录：本讲时间线](#33-附录本讲时间线)

---

## 1. 开场与本讲议程

![标题页：Introduction to the Course，Josh Tobin，AUGUST 8, 2022](slides/01_title.webp)

标题页写着 **FSDL 2022**、**Introduction to the Course**、**Josh Tobin**、**AUGUST 8, 2022**。Josh 欢迎大家来到 2022 版 Full Stack Deep Learning，说这一版做了很多改进，而且现在讨论这些话题正当时。

![议程：00 Course Vision / 01 When to Use ML / 02 Lifecycle](slides/02_agenda.webp)

议程分三块：

| 编号 | 标题 | 屏幕副标题 |
| --- | --- | --- |
| **00** | **COURSE VISION** | Why ML-powered products and why this course |
| **01** | **WHEN TO USE ML** | Should you use ML? How do you know if you’re ready? |
| **02** | **LIFECYCLE** | What are the steps to a ML project? |

口播对应三件事：这门课为什么存在、你能从中带走什么；开始一个新 ML 项目时首先该问的问题——**这件事到底该不该用 ML**；以及一个典型 ML 项目生命周期的高层概览，它同时也是后面课程的概念提纲。

## 2. 课程愿景：FSDL 是给谁的

![课程定义：The course (and community) for people building ML-powered products](slides/03_course_definition.webp)

Josh 的定义：**Full Stack Deep Learning 是面向“正在构建由机器学习驱动的产品的人”的课程（和社区）**。屏幕原文：**The course (and community) for people building ML-powered products**。

## 3. 从 2018 到 2022：ML 走向主流

![ML is becoming a mainstream technology：语言 AI 创业、LinkedIn 职位、企业预算](slides/04_ml_mainstream.webp)

他认为现在谈 ML 产品很令人兴奋，因为**机器学习正在迅速成为主流技术**，可以从三处看出来：

- **创业融资**：屏幕新闻标题 **“A Wave Of Billion-Dollar Language AI Startups Is Coming”**。
- **职位发布**：LinkedIn 搜索 **“Machine learning in United States”**，结果数 **179,177 results**。
- **大公司持续投入**：屏幕标题 **“76% Of Enterprises Prioritize AI & Machine Learning In 2021 IT Budgets”**。

![ML in 2018 (the first FSDL class)：Tesla、87% 失败、GPT-1、Duplex、代码](slides/05_ml_in_2018.webp)

接着对比 2018 年第一次开课时的样子。屏幕标题 **ML in 2018 (the first FSDL class)**。

- 左上是 **Tesla** 车内视角：双手握方向盘，中控是导航地图，代表当时开始显出希望的自动驾驶。
- 中间是 Transform 2019 演讲画面，标题 **“Why do 87% of data science projects never make it into production?”**，日期 **San Francisco, July 10 & 11, 2019**。
- 右上是论文 **Improving Language Understanding by Generative Pre-Training**，作者 **Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever**（OpenAI），即 **GPT-1**。
- 左下是 **Google Assistant** 与 **Google Duplex** 的通话示意：User 说 “Get me an appointment at…”，Assistant 回 “You’re all set!”，再连到 Business。
- 右下是一大段代码截图，用来说明当时做出这类系统要写的代码很复杂，标准化还不够。

口播：2018 年最令人兴奋的 ML 产品多半出自最大的公司——自动驾驶开始显出希望，Google 等大公司的翻译系统开始真正有效地进入市场。但更广的叙事是**很少有公司能从这项技术里拿到价值**。研究侧也一样：现在 GPT-3 正在成为主流，而 2018 年 GPT-1 才是语言模型的先进代表之一；构建这类系统所需的代码和围绕它的标准化都还没到位，**技术仍然很难落地**。

![ML in 2022：DALL·E 柯基、TikTok、Descript、邮件生成、Software Is Eating the World、MLOps 韦恩图](slides/06_ml_in_2022.webp)

屏幕标题 **ML in 2022**。画面包括：

- **DALL·E** 生成的海边柯基。图下小字说明这是按提示生成的图，大意是一只柯基在海滩上，照片写实、景深浅，画面里有胶片颗粒。
- **TikTok** 标志。
- 文章 **“Software Is Eating the World, Machine Learning is Eating Software and NLP is Eating Machine Learning”**，作者 **Jesus Rodriguez**。右上配图是 **NLP → Machine Learning → Software** 的咬合圆环。
- 左下是 **Descript** 一类的编辑界面。
- 中间偏下是邮件撰写界面，对应创业公司在做的邮件生成。
- 右下是 **MLOps** 韦恩图：**Machine Learning**、**DevOps**、**Data Engineering** 三圆相交，交集标为 **MLOps**。

口播：现在有更宽的一批强大 ML 产品。**DALL·E 2** 是图像生成的好例子；消费侧 **TikTok** 很有代表性。而且**不再只有巨头**能做 ML 产品：**Descript** 是 FSDL 团队经常用的应用，这段视频大概也会用它来剪；创业公司也在做邮件生成。产品在扩散，叙事也变了：以前这些技术很难用，现在**标准化正在出现**——技术栈上 **Transformer** 和 NLP 渗入越来越多的用例，实践上也出现了如何把技术用到真实世界的方法。过去四年领域里最大的变化之一，是出现了 **MLOps** 这个词，课上会讲很多。

## 4. 为什么变了：模型训练的商品化

![Why? Commoditization of model training：Hugging Face 推文、Ludwig、OpenAI API、PyTorch Lightning、pipeline 两行代码](slides/07_commoditization_of_model_training.webp)

屏幕标题 **Why? Commoditization of model training**。

- 左上推文，**Charlie You @CharlieYouAI · Jan 18**：**“Literally half of my modeling work is just figuring out how to leverage a pre-trained @huggingface transformer”**。互动数：**5** 回复、**17** 转发、**222** 喜欢。
- 右上 **LUDWIG** 标志，对应 AutoML / 声明式训练工具。
- 中间左侧 OpenAI 页面：**OpenAI technology, just an HTTPS call away**，按钮 **Join the waitlist**。
- 右侧 **Andrej Karpathy @karpathy · Oct 21, 2020** 转发 PyTorch Lightning：**“PyTorch Lightning 1.0.0 is now available. This is the final stable API to train and deploy models at scale, without the boilerplate…”**。互动数：**15**、**140**、**1K**。
- 底部两行代码：

```python
>>> from transformers import pipeline
>>> classifier = pipeline("sentiment-analysis")
```

口播：变化这么快，除了领域成熟和研究继续推进，**最大的原因之一是模型训练开始商品化**。几页前 GPT-1 的代码很复杂；现在用 **Hugging Face** 这类工具，**一两行代码**就能部署先进的 NLP 或计算机视觉模型。**AutoML** 对很多应用也开始真正有用：四年前他们相当怀疑，现在它是很多问题很好的起点。公司开始把模型做成服务，不必下载开源包，**发一个网络请求**就能拿到先进模型的预测。软件侧，框架开始围绕 **Keras** 和 **PyTorch Lightning** 标准化，以前写那些系统必须写的意大利面代码不再必要。

## 5. 2020 年代会怎样：AI 冬天与课程猜想

![2020s: ?：曲线标注 1975、1990 的 A.I. “Winters”，2017，以及三条未来分支](slides/08_ai_hype_cycles_2020s.webp)

屏幕标题 **2020s: ?**。横轴是时间，纵轴是 **Buzz, impact & pervasiveness**（热度、影响与普及程度）。曲线在 **1975** 和 **1990** 附近标出两次 **A.I. “Winters”**，然后在 **2017** 再次上升。右侧三条分支：

- **A.I. gains scary effectiveness and pervasiveness**（AI 获得惊人的有效性和普及度）
- **Excitement fades, certain applications benefit hugely**（兴奋消退，但某些应用受益巨大）
- **Bubble bursts, next A.I. winter arrives**（泡沫破裂，下一个 AI 冬天到来）
- 旁边注明 **Many are betting on this outcome**（很多人押注这个结果），箭头指向中间那条“兴奋消退、部分应用受益”的分支。

口播：ML 的历史是公众对这项技术的看法起起落落，由几次 **AI 冬天**推动——技术没有兑现承诺，人们变得怀疑。展望未来，很多人认为**这次不一样**：已经有真实的 ML 应用在创造大量价值，所以真正的 AI 冬天、人们对 AI 作为技术变得怀疑，感觉可能性更低，但仍然可能。稍微更可能的结果是：技术整体的光环开始褪去，但**某些应用**仍从中获得巨大价值。上行情形是 AI 继续快速加速，变得无处不在且极其有效，很多人也相信会这样。

![猜想：Conjecture: we avoid an AI winter by translating research progress to real-world products](slides/09_conjecture_avoid_ai_winter.webp)

Josh 的猜想：**我们这个领域避免 AI 冬天的方式，不只是继续做研究，还要确保研究进展被转化成真实世界的产品。** 这样才能避免重蹈过去让领域失去光环的覆辙。

## 6. “Flat-earth” ML 与 ML 产品工程的外环

![“Flat-earth” ML：Select problem → Collect data → Clean & label → Develop model → Evaluate → Report](slides/10_flat_earth_ml.webp)

挑战在于：**构建 ML 产品，在很多方面需要和学术里做 ML 系统完全不同的流程。** Josh 把学术环境里开发模型的流程叫做 **“Flat-earth” ML（平地机器学习）**：

1. **Select problem**
2. **Collect data**
3. **Clean & label**
4. **Develop model** —— 在收集到的数据上迭代，直到模型表现良好
5. **Evaluate** —— 按指标评估
6. **Report** —— 写报告、Jupyter notebook、论文或幻灯片，然后结束

![ML product engineering：在上述流程外加上 Deploy、Monitor 和 User 构成的外环](slides/11_ml_product_engineering_outer_loop.webp)

真实世界的问题是：把模型部署到生产之后，它**不一定能长期在真实世界里表现良好**。所以 ML 产品需要一个**外环（outer loop）**，屏幕上多出来的部分标为 **ML product engineering**：

- **Deploy**：把模型部署到生产
- **Monitor**：衡量模型与真实用户交互时的表现
- **User**：真实用户
- 用真实世界的数据建立 **data flywheel**，并作为外环持续下去

Josh 打比方：有人认为地球不是圆的；**你看不见 ML 系统里的外环，不代表它不存在。**

## 7. 本课定位、目标与非目标

![This course：Theory / Math / CS → Training Models → Building ML-Powered Products，右侧标出 FSDL](slides/12_this_course_scope.webp)

这门课讲的是**如何走完构建 ML 产品的这套流程**。屏幕把能力分成三层：

- **Theory / Math / CS**：课上不会重点覆盖深度学习或更广义机器学习背后的理论、数学和计算机科学。有很多很好的课可以学这些。
- **Training Models**：会讲一点训练模型以及其中的实践问题，但**这不是你的第一门训练模型的课**。屏幕上这一层旁边有 fast.ai 等课程标志。
- **Building ML-Powered Products**：本课所在层，右侧标 **FSDL**。要学的是**训练模型之外**、做出优秀 ML 产品所需要的独特部分。

底部列出可补前置的资源：**fast.ai**、**cds.nyu.edu/deep-learning**、**developers.google.com/machine-learning/**。

![Our goals：通才技能、够用的 MLOps、最佳实践、面试、社区](slides/13_our_goals.webp)

**Our goals**

- 建立**通才技能**，并理解 ML 产品（以及更一般的 ML 项目）的各个组成部分如何拼在一起。
- **教你足够把事情做成的 MLOps**。会讲一点 MLOps，但**这不是一门 MLOps 课**，目标不是覆盖 MLOps 的全部深度。
- 分享在真实世界里见过有效的**最佳实践**，并解释背后的动机。
- 如果你在找工作或考虑转入机器学习岗位，也会教一些**可能有助于 ML 工程面试**的内容。
- **形成一个社区**，一起学、互相学。

关于社区：讲师用 ML 解决过很多问题，但很可能没有解决过和你正在做的那个很像的问题。在更大的 FSDL 社区里，他打赌大概有人做过类似的事。希望这里既是向讲师学习的地方，也是彼此学习真实世界里什么有效、什么无效的地方。

![NOT our goals：不从零教 ML 或软件工程，不覆盖全部技术，不培养单点专家，不做研究，不覆盖全部 MLOps](slides/14_not_our_goals.webp)

**NOT our goals**

- **不从零教你 ML 或软件工程。** 如果你有学术 ML 背景但从没写过生产代码，或者是软件工程师但从没上过 ML 课，可以跟着听，但他强烈建议先补前置，学完各领域基础后再来会收获更多。
- **不覆盖深度学习或更广义 ML 技术的全部广度。** 会讲很多实践中用到的技术，但很可能不会讲到你那个用例所用的具体模型。
- **不把你变成某一个 ML 方面的专家。** 课程有项目和一组 labs，可以花时间做一个具体应用，但重点不是成为计算机视觉、NLP 或其他单一分支的专家。
- **不帮助你做深度学习或其他 ML 领域的研究。**
- **不覆盖 MLOps 的全部光谱。** MLOps 很宽，从基础设施和工具到组织实践都包括。

这门课的目标是**端到端**展示构建一个 ML 产品需要什么，并指出针对你的具体问题，可能还需要往哪些方向深入。

![How to refresh your prerequisites：Andrew Ng、Google ML Crash Course、The Missing Semester](slides/15_refresh_prerequisites.webp)

如果前置有点生疏但仍想开始，推荐：

- **ML**
  - Andrew Ng：https://www.coursera.org/collections/machine-learning
  - Google ML：https://developers.google.com/machine-learning/crash-course
- **Software engineering**
  - The Missing Semester：https://missing.csail.mit.edu/

## 8. ML-powered products 与 MLOps

![ML-powered products vs MLOps 韦恩图](slides/16_products_vs_mlops.webp)

**MLOps** 是过去几年出现的学科，关注在生产中**部署、维护和运营**机器学习模型，以及生成这些模型的系统。很多 MLOps 问题是：怎样搭起基础设施，让建模可重复、可治理；怎样规模化；怎样作为团队协作；怎样在可能很高规模的生产环境里运行这些系统。若目标是让 ML 在真实世界里work，这非常重要，并且和本课有大量重叠。

但他们把 **ML-powered products** 看成**不同但重叠**的学科。做出优秀 ML 产品，很多工作超出基础设施、可重复性和自动化，还包括**如何把 ML 放进你正在做的产品或应用的语境里**。

屏幕韦恩图：

| 偏 ML-powered products | 交集 | 偏 MLOps |
| --- | --- | --- |
| Understanding users | Evaluation | Scaling infra |
| ML teams & orgs | Deployment | ML platforms |
| ML product management | Monitoring | Kubernetes |
| Design for ML | Reproducibility | Reporting & BI |
| Labeling | Basic infra | Data engineering for ML |
| Best practices for user feedback | Etc | ML for analytics |
| Etc | | ML for decision support |
| | | Etc |

口播点到的产品侧题目包括：如何理解用户怎样和模型交互、他们需要什么样的模型；如何组建能有效协作做 ML 系统的团队或组织；ML 语境下如何做产品管理；设计使用 ML 的产品有哪些最佳实践，例如数据标注、收集用户反馈等。本课聚焦端到端把一个使用 ML 的产品送到世界上，并覆盖为此最关键的 MLOps 部分。

## 9. 讲师、课程历史与开发方式

![About us：Charles Frye、Sergey Karayev、Josh Tobin](slides/17_about_us.webp)

- **Charles Frye** teaches people on the internet. He worked in education and growth at Weights & Biases after getting a PhD in Neuroscience at UC Berkeley.
- **Sergey Karayev** is Co-founder of Volition. He co-founded Gradescope after getting a PhD in Computer Vision at UC Berkeley.
- **Josh Tobin** is Co-founder and CEO of **Gantry**. He worked as a Research Scientist at OpenAI and received a PhD in AI at UC Berkeley.

口播里 Josh 介绍自己是机器学习基础设施创业公司 **Gantry** 的联合创始人兼 CEO，此前是 OpenAI 研究科学家，在 Berkeley 读机器学习博士。Charles 和 Sergey 是共同讲师，后面几周会听到他们。

![FSDL started as a Bootcamp：Aug 2018、Mar 2019、Nov 2019](slides/18_bootcamp_history.webp)

FSDL 从 **2018** 年的训练营开始。Sergey、Josh，以及 Josh 的研究生导师、密切合作者 **Peter Abbeel** 共同意识到：他们在让 ML 在真实世界里work 时发现的很多东西，其他课程并没有很好覆盖，也不知道别人会不会对这个题目感兴趣，于是做成了一次周末训练营。屏幕三张合影分别标 **Aug 2018**、**Mar 2019**、**Nov 2019**。后来反馈不错，就继续做下去。**2021** 年第一次把课放到线上。

![We got good feedback, so we kept going：推文、推荐意愿柱状图、Slack 反馈](slides/19_bootcamp_feedback.webp)

反馈页上的内容包括：

- Josh Tobin 转述 Julio Amador：**“Attended batch 1, totally recommend it!!!”**（Jan 23, 2019）。Josh 回复正在期待 2019 年春季在 NYC 和 Berkeley 再办第 2、第 3 期。
- Alexander Fred-Ojala（Mar 3, 2019）：度过了一个精彩周末，结识了业界和学界在 Deep Learning 领域有丰富经验的人，感谢 Full Stack。
- Chip Huyen（Jul 30, 2019）：课程只教如何训练模型，这门课展示如何设计、训练和部署模型，并提供视频；也有关于 ML 系统设计的问答。下方链接卡片是 **Full Stack Deep Learning**，**Hands-on program for software developers familiar with the basics of deep learning seeking to expand.** 互动约 **6** 回复、**261** 转发、**1K** 喜欢。
- 柱状图标题 **How likely are you to recommend the bootcamp to a friend or colleague?**，**73 responses**。横轴是推荐意愿分数 **0 到 10**。各分数上印出的人数和占比：

| 分数 | 柱顶标注 |
| --- | --- |
| 3 | 左侧被讲者圆窗挡住，能看到的结尾是 **(0%)** |
| 4 | **1 (1.4%)** |
| 5 | **0 (0%)** |
| 6 | **2 (2.7%)** |
| 7 | **7 (9.6%)** |
| 8 | **12 (16.4%)** |
| 9 | **22 (30.1%)** |
| 10 | **29 (39.7%)** |

横轴刻度从能看见的 **3** 一直到 **10**。0、1、2 分一侧被左下角讲者圆窗挡住。能读到的人数是 1 + 2 + 7 + 12 + 22 + 29 = **73**，正好等于 **73 responses**，因此被挡住的几档人数为 **0**。分布明显集中在高分：9 分 **22 (30.1%)**，10 分 **29 (39.7%)**。

- 右侧还有 Slack 留言，例如 Paula Martinez：**Thanks for organizing this excellent bootcamp! Nice to meet you all!**；Suzana Ilic 感谢精彩的讲座、labs 和嘉宾演讲；Servando Torres：**Thank you guys for such a wonderful weekend.**

![How we developed this course：个人经验、从业者访谈、文章论文与产品演示](slides/20_how_course_developed.webp)

课程开发来源：

- **Personal experience and study**
- **Interviews with practitioners from these companies and more**
- **Posts, papers, product demos**

屏幕上的公司标志包括 **SYMB.IO、AIRSPACE、Facebook、Google、Determined AI、Forethought、DEEPSCALE、ancestry、Lambda、Weights & Biases、RENT THE RUNWAY、magic leap、OpenAI、Uber、Dropbox、TESLA**。口播：他们持续和正在构建 ML 产品的人交谈，把这些视角折进教学内容；受访公司的名单现在比幻灯片上的更长。

## 10. 课程安排：Discord、课程项目与 Labs

![Some logistics：Discord、Course project、Labs](slides/21_some_logistics.webp)

进入今天其余内容之前的安排：

- **Discord**：同步班（synchronous cohort）的沟通都在 Discord。如果还没加入，联系讲师，他们会拉你进去。不在 Discord 或不常看，很可能错过同步课程的一部分价值。
- **Course project**：同步选项的学员会有课程项目，细节会在之后几周发到 Discord。
- **Labs**：他认为这是本课最有价值的部分之一，这一次做了很大改版。

![Labs - the problem：Text Recognizer Pro、Web Backend、Compiled Prediction Model、Model training](slides/22_labs_problem.webp)

Labs 要做的应用：拍一张**手写页面**的照片，再把它转写成文本。屏幕是手机应用 **Text Recognizer Pro**，有 **Submit** 按钮。

数据流：

1. **Web Backend**
   - **‘POST’ request**：`('image': b'%\\xa63L...', 'x6r<\\x1b\\xdc\\x0c \\x11\\xfb\\xd9\\xeb ...)`
   - **Decode image**
   - **Encode response**：`('pred': 'Full Stack Deep Learning'...., 'conf': 0.01)`
2. **Compiled Prediction Model**
   - **LineDetector**：检测文本行
   - **LineTextRecognizer**：识别每一行，示例输出 **“Full stack deep learning is a”**
3. **Model training**
   - **Dataset**：Text pages、Line labels、Line images、Decoded text
   - **Training code**
   - **Model weights**：`*.h5`

右侧说明：**Full stack deep learning is a weekend program for people who already have some deep learning experience but want to learn about the rest of the “stack”.**

口播：Web 后端接收请求、解码图像，送给他们会开发的 OCR 预测模型，转写成文本。这些模型由课上也会教你搭建的模型训练系统产生。

![Labs — architecture：Experiment Tracking、GPU Cloud、Model Serving、Monitoring，fsdl.me/app-diagram](slides/23_labs_architecture.webp)

架构图分成四块：

- **Experiment Tracking**：可见 **W&B**（Weights & Biases）
- **GPU Cloud**：可见 **Lambda** 标志，以及 Model Training、镜像等
- **Model Serving**：在 **aws** 上，可见 S3、**Serverless Prediction Service** 等
- **Monitoring**：可见 **GANTRY**

底部链接 **fsdl.me/app-diagram**。口播：会使用他们认为能在“有原则地构建这类系统”和“不引入过多复杂度”之间取得平衡的先进工具。

## 11. 课程愿景小结

![Summary：ML 产品因建模民主化走向主流；做好产品需要不同于建模的流程；FSDL 在这里帮忙](slides/24_summary_course_vision.webp)

- **ML-powered products are going mainstream thanks to the democratization of modeling**
- **However, building great ones requires a different process vs building models**
- **FSDL is here to help!**

口播：ML 产品走向主流，很大程度上因为今天构建机器学习模型比四五年前容易得多。接下来的挑战是：既然模型已经比较容易做出来，**怎样用这些模型做出优秀的产品**。根本挑战不只是需要不同的工具，还需要**不同的流程和心态**。这也是 FSDL 想做的事，并希望帮助创造下一代 ML 产品。

## 12. 什么时候用 ML：本节要点与失败率

![Key points in this section：ML 引入复杂度；没准备好不要做；先穷尽其他选项；但不需要完美基础设施；优先可行且有影响的项目](slides/25_key_points_when_to_use_ml.webp)

**Key points in this section**

- **ML introduces complexity**
  - **Don’t do it before you’re ready**
  - **Exhaust your other options first**
  - **BUT: you don’t need perfect infrastructure to start**
- **Prioritize projects you know are feasible and will have an impact**

口播：接下来讨论到底什么时候该用机器学习、这项技术适合解决什么问题。要点是：ML 引入大量复杂度，所以**没准备好就不要做**，并且在把它引入技术栈之前，应当**先穷尽其他选项**。另一方面，这不意味着开始之前必须有完美的基础设施。然后会讲哪类项目往往适合用 ML，以及如何判断项目是否可行、是否会对组织产生影响。

![Lots of ML projects fail：常见说法 87%；73% of all statistics are made up on the spot；经验上更像 25%](slides/26_lots_of_ml_projects_fail.webp)

**Lots of ML projects fail**

- **Commonly quoted statistic: 87%**
  - **However, 73% of all statistics are made up on the spot**
- **Anecdotally, probably more like 25%**

底部来源链接：https://mtszkw.medium.com/why-do-87-of-data-science-projects-fail-and-are-we-sure-that-it-is-true-fe8b5ba1404c（左下角被摄像头挡住一部分）。

口播：首先要知道，**机器学习项目的失败率高于一般软件产品**。博客和厂商推介里最常被引用的数字是 **87%**，一个非常精确的数字。他也提醒：**73% 的统计数字是当场编出来的**，这一个尤其值得怀疑是否有效。按他见到的情况，**经验上大概更像 25%**。这仍然很高，但也许不是人们常说的九成左右。

## 13. 项目为什么失败，以及价值必须盖过复杂度

![Why?：ML 仍是研究，不应以 100% 成功为目标；许多项目注定失败的四种原因](slides/27_why_projects_fail.webp)

**Why?**

- **ML is still research — shouldn’t aim for 100% success**
- **But, many are doomed to fail:**
  - **Technically infeasible or poorly scoped**
  - **Never make the leap to prod**
  - **Unclear success criteria**
  - **Works, but doesn’t solve a big enough problem to be worth the complexity**

口播逐条展开：

- 对很多应用来说，机器学习**本质上仍是研究**，所以 **100% 成功率**大概不该是目标。但许多 ML 项目**在开始之前就注定失败**。
- **技术上不可行或范围定得不好**：第一版模型都很难做出来，项目因为太久看不到价值而失败。
- **从未跨进生产**：这种失败正在变少。擅长开发模型的团队，未必是适合把模型部署到生产的团队。模型在 Jupyter notebook 里看起来有希望，却**从未进入生产**。希望这门课能帮你避开这一类。
- **成功标准不清楚**：更大的组织没有就“什么算成功”达成一致。模型你觉得还行，也知道怎么部署，但组织其他人无法接受它真的在跑、在给用户提供预测。于是问题变成：我们怎么知道何时可以部署？
- **最令人沮丧的一种**：模型确实有效，也解决了你设定的问题，但**问题不够大**。组织认为这不值得为把它纳入技术栈而承担额外复杂度。

![The value of your project must outweigh its complexity：Vicki 的推文](slides/28_value_must_outweigh_complexity.webp)

屏幕标题：**The value of your project must outweigh its complexity**。

推文作者 **Vicki @vboykis**，时间 **5:04 PM · Apr 15, 2022**：

> You’re gonna spend 200 hours developing a deep learning algorithm and 10 serendipitous minutes in a meeting could kill it entirely

互动：**2 Retweets、1 Quote Tweet、94 Likes**。

Josh 强调：**ML 项目的门槛应当是，项目的价值不仅要盖过开发成本，还要盖过机器学习系统引入软件的额外复杂度。**

![…and ML introduces a lot of complexity：边界侵蚀、昂贵的数据依赖、设计反模式、外部世界不稳定](slides/29_ml_introduces_complexity.webp)

**…and ML introduces a lot of complexity**

- **Erodes the boundaries between systems**
- **Relies on expensive data dependencies**
- **Commonly plagued by system design anti-patterns**
- **Subject to the instability of the external world**

右侧论文封面：**Machine Learning: The High-Interest Credit Card of Technical Debt**。

口播推荐这篇经典论文。论点是：机器学习作为技术，往往比大多数其他软件**更快地引入技术债**。作者指出的原因：

1. **系统之间的边界被侵蚀。** ML 系统的预测会影响与它交互的其他系统。例如给用户推荐某类内容会改变用户行为，因此很难把 ML 当成系统里一个孤立的组件。
2. **依赖昂贵的数据依赖。** 如果 ML 系统依赖系统另一部分生成的特征，作者发现这类依赖维护起来可能非常昂贵。
3. **常见设计反模式。** 有些本可避免，但实践中非常常见。
4. **受外部世界不稳定的影响。** 用户行为变化会显著影响模型表现，传统软件通常不会这样。

## 14. 开工前的三个问题

![So before starting an ML project, ask yourself：准备好了吗，及其三个子问题](slides/30_ask_yourself_readiness.webp)

**So before starting an ML project, ask yourself:**

- **Are we ready to use ML?**
  - **Do we have a product?**
  - **Are we collecting data and storing it in a sane way?**
  - **Do we have the right people?**
- **Do we really need ML to solve this problem?**
- **Is it ethical?**

判断是否准备好，可以问：我们到底有没有产品？有没有可以用来收集数据、判断这件事是否有效的东西？我们是否已经在收集这些数据，并以合理的方式存储？如果现在没有做数据收集，做出第一个 ML 系统会很难。我们是否有能做成这件事的团队？

![同一页后续：是否真的需要 ML；是否需要解决这个问题；是否试过规则或简单统计](slides/31_ask_yourself_rules_or_stats.webp)

第二个问题 **Do we really need ML to solve this problem?** 下有两个子问题：

- **Do we need to solve the problem?**
- **Have we tried using rules or simple stats?**

口播：首先问，**我们到底需不需要解决这个问题**，还是因为对技术兴奋而发明一个使用 ML 的理由。然后问，**有没有试过用规则或简单统计**来解决。除少数例外，一个最终会用 ML 的系统，**第一版通常应该是简单的基于规则或基于统计的系统**，因为很多时候简单规则就能拿到复杂 ML 系统 **80%** 的收益。例外是 NLP 或计算机视觉系统，规则通常表现不好。但作为一般原则，如果连“能不能用规则系统达到同样结果”都没想过，也许还没准备好用 ML。

最后是 **Is it ethical?** 这里不展开，课程后面有一整讲伦理。

## 15. 如何挑选 ML 问题：高影响、低成本

![TL/DR: High impact, low-cost：高影响来自摩擦、复杂流水线、便宜预测有价值之处、同行在做什么；低成本是数据可得且错误预测不太有害](slides/32_tldr_high_impact_low_cost.webp)

如果组织已经准备好用 ML，怎样知道手上的问题适不适合用 ML？

**TL/DR: High impact, low-cost**

- **High impact problems are likely to be those that address**
  - **Friction in your product**
  - **Complex parts of your pipeline**
  - **Places where cheap prediction is valuable**
  - **What other people in your industry are doing**
- **Low-cost projects are those with data available, and where bad predictions aren’t too harmful**

口播：和其他项目排序一样，要找**高影响、低成本**的用例。判断高影响的启发式包括：产品里的摩擦、流水线里复杂的部分、降低预测成本很有价值的地方，以及**看同行业其他人在做什么**——这是一个被严重低估的选题方法。低成本则看数据是否可得，以及错误预测是否不太有害。后面还会讲如何从成本角度评估可行性。

![A (general) prioritization framework：纵轴 Impact，横轴 Feasibility (e.g., cost)，右上 High priority](slides/33_prioritization_framework.webp)

总体排序框架：要选的项目是**可行的**（因此成本低）并且**影响高**的。图的纵轴是 **Impact**（Low / High），横轴是 **Feasibility (e.g., cost)**（Low / High），右上角橙色区域标 **High priority**。

## 16. 高影响的四个心智模型

![Mental models for high-impact ML projects：便宜预测、产品摩擦、复杂手工流程、别人在做什么](slides/34_mental_models_high_impact.webp)

**Mental models for high-impact ML projects**

- **Where can you take advantage of cheap prediction?**
- **Where is there friction in your product?**
- **Where can you automate complicated manual processes?**
- **What are other people doing?**

![What does ML make economically feasible?：The economics of AI (Agrawal, Gans, Goldfarb)](slides/35_economics_of_ai_cheap_prediction.webp)

第一个心智模型来自书 **The economics of AI (Agrawal, Gans, Goldfarb)**，书名全称在页脚：**Prediction Machines: The Simple Economics of Artificial Intelligence (Agrawal, Gans, Goldfarb)**。问题是：机器学习让哪些过去不可行的问题，在经济上变得可行？

屏幕要点：

- **AI reduces cost of prediction**
- **Prediction is central for decision making**
- **Cheap prediction means**
  - **Prediction will be everywhere**
  - **Even in problems where it was too expensive before (e.g., for most people, hiring a driver)**
- **Implication:** Look for projects where cheap prediction will have a huge business impact

口播：这本书的核心观察是，AI 在根本上**降低了预测的成本**。以前可能需要一个人花五分钟做出一个预测，又贵又有运营复杂度；AI 可以在一秒的若干分之一内完成，成本基本上就是运行机器或 GPU 的成本。预测变便宜，意味着更多地方会出现预测，甚至出现在以前贵到做不了的问题上。对选题的含义是：**找那些便宜预测会带来巨大商业影响的项目**——哪里你会雇很多人去做预测，而现在这样做并不可行。

![What does your product need?：Spotify Discover Weekly 引文，Three Principles for Designing ML-Powered Products，October 2019](slides/36_what_your_product_needs.webp)

第二个心智模型是想清楚**你的产品需要什么**。Josh 很喜欢 Spotify 的文章 **Three Principles for Designing ML-Powered Products**（**October 2019**）。文章谈他们开发 **Discover Weekly** 时用的原则，他认为这是 Spotify 最有力的功能之一。

引文：

> “Discover Weekly removed the friction of chasing everything down yourself and instead brought the music to you in a neat little package every Monday morning.”

他们的想法是：这**减少了用户的摩擦**——不用自己到处去找，而是每周一早上把音乐装在一个整齐的小包裹里送到你面前。这让产品好很多，也是想 ML 项目点子的一种容易办法。

![What is ML good at? Software 2.0 (Andrej Karpathy)：Gradient descent can write code better than you. I'm sorry.](slides/37_software_2_0_karpathy.webp)

第三个角度是：机器学习特别擅长哪类问题。代表文章是 **Andrej Karpathy** 的 **Software 2.0**。屏幕推文：

> Gradient descent can write code better than you. I'm sorry.

时间 **1:56 PM - 4 Aug 2017**，互动 **358 Retweets、1,183 Likes**。底部链接：Software 2.0 (Andrej Karpathy): https://medium.com/@karpathy/software-2-0-a64152b37c35

口播：这篇文章的主旨是，当你能拿出现有软件系统里**非常复杂的一部分**——一堆很乱的手写规则——并用机器学习、用**梯度下降**替换它时，ML 就非常有用。如果系统里有一部分是复杂的、人工定义的规则，它就可能是用 ML 自动化的好候选。

## 17. 别人在做什么：Netflix、Algorithmia、论文与案例

第四个心智模型是看**同行业其他人在用 ML 做什么**。有不少资源可以用来找别人的成功故事。

![What are other people doing? Netflix Research 用例词云](slides/38_netflix_use_cases.webp)

Josh 很喜欢这篇覆盖 Netflix 机器学习用例光谱的材料。来源：**Human-Centric Machine Learning Infrastructure @Netflix (Ville Tuulos, InfoQ 2019)**。词云可读标签包括：

- Content Valuation
- Optimize Production Schedules
- Screenplay Analysis Using NLP
- Predict Quality of Network
- Intelligent Infrastructure
- Machine Translation
- Predict Churn
- Classify Support Tickets
- Fraud Detection
- Content Tagging
- Incremental Impact of Marketing
- Title Portfolio Optimization
- Estimate Word-of-Mouth Effects
- Cluster Tweets
- Optimal CDN Caching

![What are other people doing? 2020 state of enterprise machine learning (Algorithmia, 2020) 气泡图](slides/39_algorithmia_use_case_frequency.webp)

还有各类行业报告。这张是 **2020 state of enterprise machine learning (Algorithmia, 2020)** 的摘要，标题 **Machine learning use case frequency**。气泡上印出的比例：

| 用例 | 比例 |
| --- | --- |
| Reducing costs | **38%** |
| Generating customer insights/intelligence | **37%** |
| Improving customer experience | **34%** |
| Internal processing automation | **30%** |
| Retaining customers | **29%** |
| Interacting with customers | **28%** |
| Detecting fraud | **27%** |
| Recommender systems | **27%** |
| Incr. customer satisfaction | **26%** |
| Acquiring new customers | **26%** |
| Reducing customer churn | **26%** |
| Predicting demand fluctuations | **25%** |
| Incr. customer loyalty | **20%** |
| Incr. long-term customer engagement | **19%** |
| Incr. conversion rates | **17%** |
| Other | **15%** |
| Filtering assets and content | **14%** |
| Building brand awareness | **14%** |

![What are other people doing?：大公司论文，以及早期阶段公司的博客](slides/40_papers_and_blog_posts.webp)

更一般地：

- **Papers from Google, Facebook, Nvidia, Netflix, etc**
- **Blog posts from top earlier-stage companies (Uber, Lyft, Spotify, Stripe, etc)**

口播：看最大科技公司的论文，通常能了解这些公司想用 ML 构建什么、怎么做。仍然相当重视 ML 的早期科技公司，更可能把这些洞见写成博客，而不是论文。

![Case studies：Airbnb、Netflix、Booking.com、Lyft、Instacart、Dropbox、Uber、Spotify 等案例](slides/41_case_studies.webp)

Josh 说这份清单不是他编的，但很有价值，想找选题和做法上的灵感时值得过一遍。屏幕列表：

- Using Machine Learning to Predict Value of Homes On Airbnb (Robert Chang, Airbnb Engineering & Data Science, 2017)
- Using Machine Learning to Improve Streaming Quality at Netflix (Chaitanya Ekanadham, Netflix Technology Blog, 2018)
- 150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com (Bernardi et al., KDD, 2019)**Asdf**
- How we grew from 0 to 4 million women on our fashion app, with a vertical machine learning approach (Gabriel Aldamiz, HackerNoon, 2018)
- Machine Learning-Powered Search Ranking of Airbnb Experiences (Mihajlo Grbovic, Airbnb Engineering & Data Science, 2019)
- From shallow to deep learning in fraud (Hao Yi Ong, Lyft Engineering, 2018)
- Space, Time and Groceries (Jeremy Stanley, Tech at Instacart, 2017)
- Creating a Modern OCR Pipeline Using Computer Vision and Deep Learning (Brad Neuberg, Dropbox Engineering, 2017)
- Scaling Machine Learning at Uber with Michelangelo (Jeremy Hermann and Mike Del Balso, Uber Engineering, 2019)
- Spotify’s Discover Weekly: How machine learning finds your new music (Umesh .A Bhat, 2017)

页脚：**Credit for compiling this list: Chip Huyen (Machine Learning Systems Design Lecture 2 note)**。

Booking.com 那一条末尾在屏幕上多了 **Asdf**，是幻灯片上的残留字符。最后一条 Spotify 的开头被左下角摄像头挡住，完整标题按该条在课件中的文字是 **Spotify’s Discover Weekly: How machine learning finds your new music (Umesh .A Bhat, 2017)**。

## 18. 可行性的三个成本驱动

回到排序框架：前面讲了哪些 ML 项目可能高影响，接下来评估正在考虑的项目的**成本**。

![Assessing feasibility of ML projects：成本金字塔 Problem difficulty / Accuracy requirement / Data availability，以及右侧 Main considerations](slides/42_feasibility_cost_drivers.webp)

Josh 认为 ML 产品项目的成本主要有三个驱动因素，按他给出的重要性：

1. **Data availability**（最重要）：拿到解决问题所需数据有多容易。
2. **Accuracy requirement**（第二重要）：问题对准确率的要求。
3. **Problem difficulty**：问题本身的内在难度。

金字塔从下到上是 **Data availability → Accuracy requirement → Problem difficulty**。本帧用橙色虚线框标出中间的 **Accuracy requirement**。右侧 **Main considerations**：

**Problem difficulty**

- **Is the problem well-defined?**
- **Good published work on similar problems?** (newer problems mean more risk & more technical effort)
- **Compute requirements?**
- **Can a human do it?**

**Accuracy requirement**

- **How costly are wrong predictions?**
- **How frequently does the system need to be right to be useful?**
- **Ethical implications?**

**Data availability**

- **How hard is it to acquire data?**
- **How expensive is data labeling?**
- **How much data will be needed?**
- **How stable is the data?**
- **Data security requirements?**

口播补充：

**数据可得性。** 我们是否已经有这些数据？如果没有，获取有多难、多贵？不只是获取，标注有多贵？如果标注员很贵，要拿到足够数据把问题做得很好就可能很难。总共需要多少数据？事先很难估计，但如果能猜是 **5,000、10,000 还是 100,000** 个数据点，这是重要输入。数据有多稳定？如果底层数据随时间不太会变，项目会比数据每天都在变的问题可行得多。对很多 ML 产品项目，数据可得性大概是最重要的成本驱动，因为数据往往很贵。深度学习之外这一点稍弱一些；在深度学习里尤其成立，因为常常需要人工标注。但也适用于许多其他 ML 应用，只要数据收集很贵。最后是数据安全要求：如果能从用户收集数据并用来重新训练，对项目总成本是好兆头；如果连用户产生的数据都不能看，项目会更贵，因为更难调试，也更难建立数据飞轮。

**准确率要求。** 一次错误预测有多贵？一个极端是自动驾驶，错误预测极其昂贵，因为后果非常可怕。另一个极端可能是推荐系统：用户偶尔看到一个差推荐，大概不会那么糟；长期可能影响体验并导致流失，但肯定不如自动驾驶里的错误预测严重。还要问：系统要多经常正确才有用？**DALL·E 2** 是正面例子：如果只是把它当创作补充，可以生成成千上万张图，再挑最喜欢的一张，系统不必每次都对，**大约每 n 次对一次**用户就能获得价值。反过来，如果系统必须 **100% 可靠**、永远不能错才有用，构建就会更贵。模型做错预测的伦理含义也要考虑。

**问题难度。** 问题是否定义得足够清楚，可以用 ML 解决？别人是否在做类似的事？不必是完全相同的问题，但如果是从没人用 ML 解决过的全新问题，会引入很多技术风险。看类似工作时，值得看他们花了多少算力，**训练和推理两边都要看**：训练可行，但做一次预测要 **5 秒**，对有些应用够用，对有些不够。最弱但仍可能有用的启发式是：**人能不能做这个问题？** 人能解决，是 ML 系统也可能解决的不错迹象，但不是完美迹象，后面会回来讲。

## 19. 准确率要求为什么特别贵

![Why are accuracy requirements so important?：Project cost 随 Required accuracy 50%、90%、99%、99.9% 超线性上升](slides/43_accuracy_requirement_cost_curve.webp)

屏幕标题 **Why are accuracy requirements so important?** 纵轴 **Project cost**，横轴 **Required accuracy**，刻度 **50%、90%、99%、99.9%、…**。曲线向上加速。旁注：

> **ML project costs tend to scale super-linearly in the accuracy requirement**

口播：按他的观察，项目成本往往随准确率要求**超线性**增长。非常粗的经验法则是：**每给所需准确率再加一个 9**，例如从 **99.9%** 到 **99.99%**，项目成本可能增加大约 **10 倍**。原因是你可能至少需要 **10 倍**的数据，甚至更多，才能达到那个准确率；还可能需要大量额外的基础设施和监控支持，来确保模型真的达到那么高的准确率。

## 20. 可行性很难判断：漫画、围棋与“1 秒规则”

![It’s hard to reason about what’s feasible in ML：xkcd 风格漫画，GIS 查找与识别鸟](slides/44_hard_to_reason_feasibility_comic.webp)

漫画对话：

- “WHEN A USER TAKES A PHOTO, THE APP SHOULD CHECK WHETHER THEY’RE IN A NATIONAL PARK…”
- “SURE, EASY GIS LOOKUP. GIMME A FEW HOURS.”
- “… AND CHECK WHETHER THE PHOTO IS OF A BIRD.”
- “I’LL NEED A RESEARCH TEAM AND FIVE YEARS.”

底部：**IN CS, IT CAN BE HARD TO EXPLAIN THE DIFFERENCE BETWEEN THE EASY AND THE VIRTUALLY IMPOSSIBLE.**

Josh 喜欢这张漫画有两个原因。第一，它点出 ML 系统的核心性质：**哪些问题对计算机容易、哪些难，并不总是直观的。** 在 **2010** 年，做 GIS 查找超级容易，而判断一张照片是不是鸟，是“一个研究团队加五年”那种难度。第二，评估 ML 可行性的另一个挑战是**领域变化太快**：如果不跟上最新进展，你对什么可行的理解很快就会过时。做一个判断照片是不是鸟的应用，已经不再是研究团队五年的问题，而是**一次 API 调用加 15 分钟**那种问题。所以他对后面所说的内容请大家有所保留，因为 ML 项目的可行性出了名地难以预测。

![What’s still hard in machine learning?：1997 年纽约时报关于围棋的引文，圈出 July 1997](slides/45_go_hundred_years_quote.webp)

另一个例子。屏幕引文：

> "It may be a hundred years before a computer beats humans at Go -- maybe even longer," said Dr. Piet Hut, an astrophysicist at the Institute for Advanced Study in Princeton, N.J., and a fan of the game. "If a reasonably intelligent person learned to play Go, in a few months he could beat all existing computer programs. You don’t have to be a Kasparov."

出处被圈出：**New York Times, July 1997**。

口播：90 年代末，《纽约时报》在谈 AI 系统在国际象棋上击败人类时，预测计算机要 **一百年** 才能在围棋上击败人类，甚至更久。不到 **20 年**后，DeepMind 的机器学习系统在围棋上击败了世界上最好的人类。这类预测出了名地难做，但仍然值得讨论。

![AlphaGo 对局现场照片](slides/46_alphago_match.webp)

随后画面是 AlphaGo 对局：棋手隔着棋盘对坐，背景屏幕写着 **Google DeepMind Challenge Match**。对应口播里 DeepMind 系统击败顶尖人类棋手。

![What’s still hard in machine learning? Andrew Ng 的 1 秒规则，以及例子与反例](slides/47_one_second_rule_counterexamples.webp)

一个常听到的可行性启发式来自 **Andrew Ng**。推文原文：

> Pretty much anything that a normal person can do in <1 sec, we can now automate with AI.

Josh 认为这**其实不是判断 AI 能做什么的好启发式**，但因为经常听到，所以还是讲一下。

| Examples | Counter-examples? |
| --- | --- |
| Recognize content of images | Understand humor / sarcasm |
| Understand speech | In-hand robotic manipulation |
| Translate speech | Generalize to new scenarios |
| Grasp objects | etc. |
| etc. | |

有些例子支持这句话：识别图像内容、理解语音、也许翻译语音、机器人抓取物体等。也有很明显的反例：机器学习系统仍然不擅长很多人很擅长的事，例如理解人类幽默或讽刺、复杂的手内物体操作、泛化到从未见过的全新场景。你会看到这个启发式，但他**不建议认真用它**来评估项目是否可行。

## 21. 现在仍然难的问题，以及难题的类型

![What’s still hard in machine learning? Unsupervised learning 被划掉；Reinforcement learning；有限领域中在大量数据和算力下显出希望](slides/48_reinforcement_learning_still_hard.webp)

有几件事可以说**肯定仍然很难**。幻灯片里保留了 2018 年开课时被认为非常难、但他现在不再认为特别难的内容，**无监督学习（Unsupervised learning）**就是其中之一，屏幕上被划掉。

- **Reinforcement learning**
- **Showing promise in limited domains where tons of data and compute are available**

口播：强化学习问题对真实世界用例来说，往往仍然不太可行；不过在有大量数据和算力的有限领域，强化学习可以用来解决真实世界问题。

![What’s still hard in supervised learning? 九项清单，右侧 Example of a Bongard Problem](slides/49_still_hard_supervised_learning.webp)

在监督学习内部，仍有难题。屏幕列表：

- Answering questions
- Summarizing text
- Predicting video
- Building 3D models
- Real-world speech recognition
- Resisting adversarial examples
- Doing math
- Solving word puzzles
- Bongard problems

右侧 **Example of a Bongard Problem**：左右两组图形用箭头对应，是一种视觉类比题。

口播：问答在过去几年进步很大，但系统仍不完美。文本摘要、视频预测也在列。构建 3D 模型是他会说很难的例子，但有了 **NeRF** 及其衍生，比以往更可行。真实世界语音识别指的是：离开干净数据集，在嘈杂房间里能否识别人们在说什么。还有抵抗对抗样本。做数学也在列，尽管过去几个月这个问题也有很多进展。还有解字谜和 **Bongard problems**，后者是视觉类比问题。这是一份即使在监督学习里仍然困难的清单。

![What types of problems are hard? 输出复杂、需要可靠性、需要泛化](slides/50_what_types_of_problems_are_hard.webp)

能否更有条理地判断哪类问题仍然难？

| 类型 | Instances | Examples |
| --- | --- | --- |
| **Output is complex** | High-dimensional output；Ambiguous output | 3D reconstruction；Video prediction；Dialog systems；Open-ended recommender systems |
| **Reliability is required** | High precision is required；Robustness is required | Failing safely out-of-distribution；Robustness to adversarial attacks；High-precision pose estimation |
| **Generalization is required** | Out of distribution data；Reasoning, planning, causality | Self-driving: edge cases；Self-driving: control；Small data |

口播：

- **输出复杂**：难的不是模型的输入，而是模型做出的预测、模型的输出，它是复杂或高维的结构，或者是有歧义的。例如 3D 重建，输出的 3D 模型维度很高。视频预测不仅高维，而且有歧义：知道视频过去五秒发生了什么，之后仍可能有无穷多种样子。对话系统同样非常有歧义、非常开放。还有开放式推荐系统。
- **需要可靠性**：ML 系统会以各种出人意料、难以推理的方式失败，所以任何需要很高精度或鲁棒性的地方，用 ML 都会更难。安全地处理分布外情况仍然难，对对抗攻击的鲁棒性仍然难。即使是低精度下较容易的事，例如估计物体在 3D 空间中的位置和旋转，如果精度要求很高，也会变得很难。
- **需要泛化**：需要系统很好地泛化到从未见过的数据。可以是分布外数据，也可以是需要看起来像推理、规划或理解因果的任务。这些今天更多仍在研究领域。自动驾驶里处理边缘情况非常难；控制问题也是。感知和计算机视觉部分很早就采用了机器学习，控制部分则更长时间使用传统方法，尽管这些栈正在纳入越来越多的 ML。数据很少时也难：广义地看机器学习，小数据常常可行，但尤其在深度学习语境下，小数据仍然带来很多挑战。

## 22. 如何做一次 ML 可行性评估

![How to run a ML feasibility assessment：A 到 G](slides/51_feasibility_assessment.webp)

**How to run a ML feasibility assessment**

- **A. Are you sure you need ML at all?**
- **B. Put in the work up-front to define success criteria with all of the stakeholders**
- **C. Consider the ethics of using ML**
- **D. Do a literature review**
- **E. Try to rapidly build a labeled benchmark dataset**
- **F. Build a \*minimum\* viable model (e.g., manual rules)**
- **G. Are you sure you need ML at all?**

G 的开头被左下角摄像头挡住，画面上能看到 **you sure you need ML at all?**，与 A 一样是再次确认到底需不需要 ML。

口播：先问是否真的需要用 ML 解决这个问题。建议**提前投入工作**，和最终需要为项目签字的**所有干系人**一起定义成功标准，而不只是 ML 团队。避免 ML 团队孤立地做问题，最后因为其实没人需要解决它，或因为解决方案的价值不值得它给产品增加的复杂度，项目被砍掉。然后考虑用 ML 解决这个问题的伦理，课程末尾的伦理讲会再谈。接着做文献综述，确认有人在做类似问题。尽量快速建立一个**带标签的基准数据集**，开始判断模型表现好不好。**然后，也只有然后**，再构建一个**最小可行模型**——甚至可以只是人工规则或简单线性回归。如果可行就部署到生产，或者至少在现有问题上跑起来，从而有一个基线。最后再问一次：这个最小可行模型——它甚至可能没用 ML——**现在是否已经够好**，还是值得再投入，把它变成复杂的 ML 系统。

## 23. 三类产品原型：定义、例子与关键问题

下一点：并不是所有 ML 项目都有相同的特征，所以**不应该用同一种方式规划所有 ML 项目**。Josh 按它们**如何与真实用户交互**，讲三类原型，以及这对可行性和如何有效推进项目的含义。

![Machine learning product archetypes：Definition，Software 2.0、Human-in-the-loop、Autonomous systems](slides/52_archetypes_definition.webp)

**Definition**

| 原型 | 定义 |
| --- | --- |
| **Software 2.0** | Taking something software does today and doing it better with ML |
| **Human-in-the-loop** | Helping humans do their jobs better by complementing them with ML-based tools |
| **Autonomous systems** | Taking something humans do today and automating it with ML |

口播：

- **Software 2.0**：拿软件今天已经在做的事，也就是产品里已有的一部分，用 ML 做得更好、更准或更高效。它是把已经自动化或已经部分自动化的部分，用机器学习加上更多自动化，或更高效的自动化。
- **Human-in-the-loop**：拿系统里目前没有自动化、但人类正在做或可以做的事，用基于 ML 的工具补充他们的判断，帮助他们把工作做得更好、更高效或更准确；通过给出建议，让他们不必对每一个数据点都从头做，从而在很多地方抄近路。这类系统是让最终做决定的人更高效或更有效。
- **Autonomous systems**：拿人类今天在做的事，或者今天根本没人在做的事，用 ML 完全自动化，直到判断这一步完全不需要人。

![Machine learning product archetypes：Examples](slides/53_archetypes_examples.webp)

**Examples**

| 原型 | 例子 |
| --- | --- |
| **Software 2.0** | Improve code completion in an IDE；Build a customized recommendation system；Build a better video game AI |
| **Human-in-the-loop** | Turn sketches into slides；Email auto-completion；Help a radiologist do their job faster |
| **Autonomous systems** | Full self-driving；Automated customer support；Automated website design |

口播：

- Software 2.0：IDE 已有代码补全，能否用 ML 做得更好；推荐系统最初用简单规则，能否做得更个性化；电子游戏 AI 用基于规则的系统，能否用机器学习做得更好。
- Human-in-the-loop：把手绘草图变成幻灯片。另一端仍有人在评估这些草图的质量，然后才拿到客户或干系人面前，所以是人在环中，但可能给这个人省很多时间。邮件自动补全：用过 Gmail 的人见过它建议对收到的邮件做简短回复；你决定这封邮件是否真的发出去，所以它不是自动化系统，而是人在环中。还有帮助放射科医生更快完成工作。
- Autonomous systems：完全自动驾驶。车里甚至可能没有方向盘，即使想打断系统接管，也可能做不到，或者系统并不是设计成让你经常这样做。完全自动化的客户支持：在公司网站上和客服交互，却没有和人工坐席说话的选项，或者很难转到人工。还有把网站设计完全自动化，让不是设计专家的人点一个按钮就能得到为他们设计的网站。

![Machine learning product archetypes：Key questions，虚线框标出 data flywheel](slides/54_archetypes_key_questions.webp)

**Key questions**

| 原型 | 关键问题 |
| --- | --- |
| **Software 2.0** | Do your models truly improve performance?；Does performance improvement generate business value?；Do performance improvements lead to a data flywheel? |
| **Human-in-the-loop** | How good does the system need to be to be useful?；How can you collect enough data to make it that good? |
| **Autonomous systems** | What is an acceptable failure rate for the system?；How can you guarantee that it won’t exceed that failure rate?；How inexpensively can you label data from the system? |

口播：开工前要问的关键问题，会因原型不同而不同。

- Software 2.0：怎样知道模型相对已有基线**真的提升了性能**？这种性能提升是否真的会给业务创造价值？如果只是好了 **1%**，是否值得这个成本？这些性能提升是否通向所谓的**数据飞轮**？
- Human-in-the-loop：系统要好到什么程度才有用？如果系统能自动化最终做决定或产出成品的那个人 **10%** 的工作，这对他们有用，还是只会拖慢他们？怎样收集足够的数据，让它好到那个程度？是否可能建出一个能达到有用门槛的数据集？
- Autonomous systems：可接受的失败率是多少？性能门槛需要几个 9，才不至于在世界上造成伤害？怎样保证、怎样非常有信心它不会超过这个失败率？自动驾驶团队会投入大量精力建设仿真和测试系统，以便有信心不会超过这类系统可接受的非常低的失败率。

## 24. 数据飞轮

![Data flywheels：More users → More data → Better model；Do you have a data loop? Automatically collect data (and ideally labels) from your users](slides/55_data_flywheel_data_loop.webp)

数据飞轮是一个**良性循环**：模型变好，就能用更好的模型做出更好的产品，从而获得更多用户；用户更多，就会产生更多数据，用来做出更好的模型。循环上的三个节点是 **More users**、**More data**、**Better model**。

每一步之间的连接也重要。要让更多用户变成更多数据，需要有一个**数据回路**：

> **Do you have a data loop? Automatically collect data (and ideally labels) from your users**

也就是自动从用户那里收集数据，并决定标注哪些数据点，或者至少有做这些事的流程。

![Data flywheels：Your job as ML practitioner 指向从 More data 到 Better model](slides/56_data_flywheel_ml_practitioner.webp)

要让更多数据变成更好的模型，这是 **ML 从业者的工作**：**Your job as ML practitioner**。你需要能把更多数据、更细粒度的数据、更多标签，转化成对用户表现更好的模型。

![Data flywheels：Do better predictions make the product better?](slides/57_data_flywheel_better_predictions.webp)

要让更好的模型带来更多用户，需要确认：**更好的预测是否真的让产品变得更好？** 屏幕原文：**Do better predictions make the product better?**

## 25. 原型在影响–可行性矩阵上的位置，以及如何移动

![Machine learning project archetypes：Autonomous systems 在左上，Human-in-the-loop 居中，Software 2.0 在右下](slides/58_archetypes_impact_feasibility.webp)

三类原型在前面的可行性与影响矩阵上有不同取舍。横轴 **Feasibility (e.g., cost)**，纵轴 **Impact**。

- **Software 2.0** 在右下：更可行，但影响较低。因为它们只是把已经知道能自动化的事做得更好，而且对它们要回答的问题，你已经有一个答案。
- **Autonomous systems** 在左上：很难构建，因为准确率要求通常很高；但影响可以很高，因为你在替换一个实际上还不存在的东西。
- **Human-in-the-loop** 在中间：可以用这种 ML 产品范式做出以前不可能存在的东西，但影响没有那么高，因为仍然需要人在环中，用他们的判断来补充机器学习模型。

![Software 2.0 向右上移动：Implement a data loop that allows you to improve on this task and future ones](slides/59_software20_implement_data_loop.webp)

可以在矩阵上移动这些项目，让它们更可能成功。

对 Software 2.0，可以通过实现数据回路来提高影响：**Implement a data loop that allows you to improve on this task and future ones**。这样可以建立前面说的持续改进的数据飞轮，并可能用用户与系统交互时收集的数据，在未来自动化更多任务。例如前面的 IDE 代码补全：如果在做类似 **GitHub Copilot** 的东西，想想从中收集的数据未来还能用来构建什么。

![Human-in-the-loop 向右移动：Good product design. Release a ‘good enough’ version](slides/60_hitl_product_design_good_enough.webp)

人在环中的系统可以通过**好的产品设计**变得更可行：**Good product design. Release a ‘good enough’ version**。产品里的设计范式可以降低这类系统的准确率要求，后面的课会再讲。另一种办法是换一种心态：**先把系统做到够好，再发布到真实世界**，开始看真实用户如何与它交互，并用环中人类给的反馈把模型做得更好。

![Autonomous systems 向右移动：Add humans in the loop. Add guardrails and/or limit initial scope.](slides/61_autonomous_guardrails_humans.webp)

自主系统可以通过加护栏、或者在某些情况下把人加回环中，变得更可行：**Add humans in the loop. Add guardrails and/or limit initial scope.** 可以把它想成自动驾驶的做法：项目早期让安全员在环中，或者引入远程操作，在看起来要出问题时由人接管。

## 26. 避免工具崇拜：合理规模的 MLOps

尽管讲了这么多可行性，以及 ML 引入的复杂度，Josh 并不是说在开始用 ML 之前必须做大量规划。**确认你做的是对的项目，然后直接开始。**

![Avoiding tool fetishization：不需要完美模型，也不需要完美基础设施](slides/62_avoiding_tool_fetishization.webp)

他看到过去几年越来越多的一种失败模式是掉进**工具崇拜（tool fetishization）**。过去几年 ML 里很好的一件事是 MLOps 的兴起，随之市场上出现了大量帮助 ML 流程不同部分的工具。他注意到，这让很多人觉得开始之前必须有完美的工具。

- **You don’t need a perfect model to get started**
- **You don’t need perfect infrastructure, either**
  - **Just because Google or Uber does it, doesn’t mean you need to**
  - **For many use cases, just running your model every day and storing the predictions in a database is hard to beat**
  - **That’s why FSDL is a ML-powered product class, not an MLOps class**

口播：不需要完美工具，也不需要完美模型。Google 或 Uber 在做某件事，比如技术栈里有特征存储，或者用某种方式提供模型，**不代表你也需要**。这门课会试着讲中间地带：从生产角度看把事情做对，但不要在项目早期引入过多复杂度。这也是为什么 FSDL 是一门关于**务实地构建 ML 产品**的课，而不是一门关注最先进、最好基础设施的 MLOps 课。

![MLOps at reasonable scale：The “reasonable” scale (RS)](slides/63_mlops_at_reasonable_scale.webp)

他推荐一场关于 **MLOps at reasonable scale** 的演讲，以及配套的博客和相关材料。屏幕标题 **The “reasonable” scale (RS)**：

- **Computing:** RS companies have a finite amount of computing budget, not an entire cloud.
- **Team Size:** RS companies have **dozens** of engineers, not hundreds.
- **Revenues:** RS companies make **hundreds of million USD/year**, not billions.
- **Data:** RS companies deal in **terabytes**-sized dataset, not petabytes.

署名：**MLOps at Reasonable Scale, Jacopo Tagliabue, Ciro Greco, and Andrea Poloniolo.** Stanford MLSys Seminar, https://www.youtube.com/watch?v=Ndxpo4PeEms

口播：中心论点是**你不是 Google**。你大概有有限的算力预算，而不是整个云；团队人数有限；预算不是无限的；数据也有限。你和 Uber 或 Google 的这些差别，会影响什么技术栈适合你要解决的问题，所以值得把这些情况分开想。如果想了解一家公司在不做 Uber 规模的前提下，做了什么、推荐什么 ML 技术栈，可以看这个演讲。

![Summary：ML 增加复杂度，要考虑是否真的需要；确保所做的事影响高，否则可能被砍](slides/64_summary_when_to_use_ml.webp)

这一部分的小结：

- **ML adds complexity. Consider whether you really need it**
- **Make sure what you’re working on is high impact, or else it might get killed**

口播：机器学习极其强大，但确实增加大量复杂度。开始一个 ML 项目之前，要仔细想是否真的需要 ML 来解决这个问题，以及考虑到它增加的复杂度，这个问题是否值得解决。避免成为这样的 ML 团队：因为做的事对所在业务并不真正重要，项目被砍掉。

## 27. 贯穿案例：位姿估计与抓取

最后一个主题：决定开始一个 ML 项目之后，执行时会经过哪些步骤。这也给出课程其他内容的提纲。

![Running case study - pose estimation：(x, y, z) Position (L2 loss)；(φ, θ, ψ) Orientation (L2 loss)](slides/65_case_study_pose_estimation.webp)

贯穿案例是 Josh 在 OpenAI 时做过的问题的修改版：**位姿估计（pose estimation）**。目标是做一个运行在机器人上的系统，用机器人的摄像头画面，估计场景中每个物体在 3D 空间中的**位置**和**朝向 / 旋转**，供下游任务使用，特别是喂给另一个模型，告诉机器人怎样抓取场景中的不同物体。

屏幕输出：

- **(x, y, z) Position (L2 loss)**
- **(φ, θ, ψ) Orientation (L2 loss)**

来源：**Xiang, Yu, et al. "PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation in Cluttered Scenes." arXiv preprint arXiv:1711.00199 (2017).**

![Full Stack Robotics works on grasping：位姿输入 Grasp model，输出 Motor commands](slides/66_grasping_system.webp)

**Full Stack Robotics works on grasping**。位置 `(x, y, z)` 和朝向 `(φ, θ, ψ)` 进入 **Grasp model**，输出 **Motor commands**。下方是机械臂抓取物体的连续画面。

## 28. ML 项目生命周期

![Lifecycle of a ML project：Planning & project setup 的活动](slides/67_lifecycle_planning.webp)

ML 项目和其他项目一样，从 **Planning & project setup** 开始。对位姿估计，这一阶段的活动是：

- **Decide to work on pose estimation**
- **Determine requirements & goals**
- **Allocate resources**
- **Consider the ethical implications**
- **Etc.**

口播：包括决定到底要不要做位姿估计、这件事要花多少钱、需要分配什么资源、考虑伦理影响等。这一讲前面谈的很多内容都属于这里。

![Lifecycle：Data collection & labeling 的活动](slides/68_lifecycle_data_collection.webp)

规划之后进入 **Data collection & labeling**：

- **Collect training objects**
- **Set up sensors (e.g., cameras)**
- **Capture images of objects**
- **Annotate with ground truth (how?)**

口播：收集要用来训练模型的物体集合；架设相机等传感器，捕捉这些物体的信息；实际拍摄这些物体；并想办法用真值标注图像，例如图像中物体的位姿。

![Lifecycle：数据收集反馈到规划。Too hard to get data；更容易标注另一个任务](slides/69_lifecycle_data_feedback_to_planning.webp)

Josh 强调：这**不是一条直线**。ML 项目往往非常迭代，随着对问题了解更多，每个阶段都可以反馈到它之前的任何阶段。

从数据阶段回到规划：

- **Too hard to get data.**
- **Easier to label a different task (e.g., hard to annotate pose, easier to annotate per-pixel segmentation)**

例如发现获取数据实在太难；或者很难标注物体在 3D 空间中的位姿，但标注逐像素分割便宜得多。于是可以用对数据收集和标注的认识，重新规划一个更好的项目。

![Lifecycle：Training & debugging 的活动](slides/70_lifecycle_training_debugging.webp)

有了一些数据之后，进入 **Training & debugging**：

- **Implement baseline in OpenCV**
- **Find SoTA model & reproduce**
- **Debug our implementation**
- **Improve model for our task**

口播：先实现一个不用复杂神经网络的基线，只用一些 **OpenCV** 函数。基线能工作之后，再找一个先进模型并复现它，调试自己的实现，针对任务迭代模型，做超参数搜索，直到在任务上表现良好。

![Lifecycle：训练反馈到数据。Collect more data；Realize data labeling is unreliable](slides/71_lifecycle_training_back_to_data.webp)

训练可以回到数据收集和标注：

- **Collect more data**
- **Realize data labeling is unreliable**

可能发现其实需要更多数据，或者发现一直用来标注数据的流程有问题，标注流程需要重做。

![Lifecycle：训练一路回到规划。Realize task is too hard；需求互相取舍](slides/72_lifecycle_training_back_to_planning.webp)

也可以一路回到项目规划：

- **Realize task is too hard**
- **Requirements trade off with each other - revisit which are most important**

可能发现任务比想象的难得多，或者规划阶段定下的需求互相取舍，需要重新看哪些最重要。例如，位姿估计的准确率要求是 **0.1 厘米**（十分之一厘米），同时推理延迟要求是在机器人硬件上 **0.01 秒**（百分之一秒）跑完。后来可能发现：可以达到很紧的准确率，或者可以做到很快的推理，但两者同时做到很难。能不能放松其中一个假设？

![Lifecycle：Deploying & testing 的活动](slides/73_lifecycle_deploying_testing.webp)

离线把模型训练到还不错之后，目标是部署它、在真实世界里测试，再用这些信息决定下一步。**Deploying & testing**：

- **Pilot in grasping system in the lab**
- **Write tests to prevent regressions and evaluate for biases**
- **Roll out in production**

口播：在推给真实用户之前，先在实验室里试点抓取系统，在接近真实的场景里测试。也可能写测试来防止回归，并评估模型偏差。然后最终上线到生产，监控它，并持续改进。

![Lifecycle：部署回到训练。Doesn’t work in the lab - keep improving accuracy of model](slides/74_lifecycle_deploy_back_to_training.webp)

部署可以回到训练和调试：

- **Doesn’t work in the lab - keep improving accuracy of model**

常常会发现，在离线数据集上表现很好的模型，到了真实世界并不像想的那么好。可能是当初的准确率要求不对，实际需要比想象的更准；也可能是所看的准确率指标，并不是下游任务成功真正重要的指标。这会让你回到训练阶段。

![Lifecycle：部署回到数据。修复训练与部署的数据不匹配；收集更多数据；挖掘难例](slides/75_lifecycle_deploy_back_to_data.webp)

也可以回到数据收集和标注。在真实世界里常见的问题是，收集的训练数据和测试时实际看到的数据之间存在不匹配：

- **Fix data mismatch between training data and data seen in deployment**
- **Collect more data**
- **Mine hard cases**

可以用这些认识去收集更多数据，或者挖掘生产中发现的失败案例。

![Lifecycle：部署一路回到规划。指标没有驱动下游行为；真实世界表现不好则重看需求](slides/76_lifecycle_deploy_back_to_planning.webp)

最后，也可以一路回到项目规划：

- **The metric you picked doesn’t actually drive downstream user behavior. Revisit the metric.**
- **Performance in the real world isn’t great - revisit requirements (e.g., do we need to be faster or more accurate?)**

抓取模型准确，不代表机器人真的能成功抓住物体，所以可能需要换一个指标才能真正解决这个任务。也可能发现真实世界表现不够好，需要给模型增加额外要求，例如它必须更快，才能在真实机器人上运行。

![Lifecycle：Cross-project infrastructure（Team & hiring、Infra & tooling）与 Per-project activities](slides/77_lifecycle_cross_project_infrastructure.webp)

以上是任何一个具体 ML 项目里会做的活动。要成功，还有一些**跨项目**的东西：

- **Cross-project infrastructure**
  - **Team & hiring**
  - **Infra & tooling**
- **Per-project activities**
  - Planning & project setup
  - Data collection & labeling
  - Training & debugging
  - Deploying & testing

需要能作为团队一起做这些问题，也需要合适的基础设施和工具，让这些流程更可重复。这些也是课上会覆盖的题目。这就是本课不同主题的一个宽的概念提纲。

## 29. 收尾

![Wrapping up：ML 复杂，要用是因为需要它并且它会创造价值，它不是万能药；尽管如此，开始不需要完美设置；一起走项目生命周期](slides/78_wrapping_up.webp)

**Wrapping up**

- **ML is complex, so use it because you need it and it will generate value. It’s not a cure-all**
- **In spite of this, you don’t need a perfect setup to get started**
- **Let’s walk through the project lifecycle and learn how to build ML-powered products together!**

口播：今天覆盖的是，机器学习是一项复杂技术，所以应当因为需要它、或者因为认为它会创造很多价值而使用它。它**不是万能药**，不能解决所有问题，也不会自动化你想自动化的每一件事。要挑选会有价值的项目。尽管如此，**开始并不需要完美的设置**。课程接下来会走过项目生命周期，学习每个阶段，以及如何用它们构建优秀的 ML 产品。

## 30. 工程经验

1. **先问该不该用 ML，再问用什么模型。** 没准备好、问题本身不值得解决、或者规则和简单统计已经够用时，不要把 ML 引进技术栈。
2. **第一版常常应该是规则或简单统计。** 很多时候简单规则能拿到复杂 ML 系统约 **80%** 的收益。NLP 和计算机视觉是常见例外，但至少要认真想过规则方案。
3. **项目价值必须盖过开发成本，加上 ML 带来的额外复杂度。** 模型有效但问题不够大，是最令人沮丧的失败之一：组织会认为不值得为它承担复杂度。
4. **把 87% 失败率当作需要打折的流行说法。** 幻灯片自己写了“73% 的统计是当场编的”；讲者的经验估计大约是 **25%**，仍然很高。
5. **成功标准要和所有最终签字的干系人一起提前定义。** 模型在 notebook 里好看、团队也会部署，组织其他人仍可能无法接受它给用户提供预测。
6. **选题看高影响、低成本。** 高影响的线索：产品摩擦、流水线里的复杂手工规则、便宜预测会带来巨大业务影响的地方、同行业已经做成的事。低成本的线索：数据可得，且错误预测不太有害。
7. **成本的第一驱动通常是数据。** 问清是否已有数据、获取和标注多贵、大约需要 5 千、1 万还是 10 万条、数据是否稳定、安全要求是否允许查看和复用用户数据。
8. **准确率要求每多一个 9，成本可能大约增加 10 倍。** 既因为数据可能至少要多 10 倍，也因为要更多基础设施和监控来维持那么高的准确率。不要在产品并不需要时追求更多个 9。
9. **错误的代价决定准确率门槛。** 自动驾驶一次错预测的代价，和推荐系统偶尔给出差推荐，不是一个量级。像 DALL·E 2 这种可以生成很多结果再挑选的系统，不必每次都对。
10. **推理延迟和训练算力一样要看。** 训练得起但一次预测要 5 秒，对有的应用够用，对有的不够。位姿估计案例里，**0.1 厘米**的精度和机器人上 **0.01 秒**的推理可能互相冲突，要决定放松哪一个。
11. **不要用“人一秒内能做的事都能自动化”来判断可行性。** 幽默、讽刺、手内操作、泛化到新场景都是反例。领域变化很快：2010 年识别鸟要研究团队五年，后来变成一次 API 调用加大约 15 分钟。
12. **可行性评估的顺序：再确认需不需要 ML → 和干系人定义成功标准 → 伦理 → 文献综述 → 快速做带标签的基准集 → 最小可行模型（可以是规则或线性回归）→ 再问一次现在是否已经够好。**
13. **按原型规划，不要用同一套标准要求所有 ML 项目。** Software 2.0 要证明相对基线的提升真的有业务价值，并争取数据飞轮。人在环中要问系统好到什么程度才有用，例如只自动化人 **10%** 的工作是否反而添乱。自主系统要先定义可接受失败率，并准备仿真、测试、护栏或人在环中。
14. **数据飞轮的三段连接都要成立。** 用户增加要能自动收集数据和标签；更多数据要能被做成更好的模型；更好的预测要真的让产品更好、从而带来更多用户。任何一段断了，飞轮就不转。
15. **不要工具崇拜。** 不需要完美模型或完美基础设施才能开始。Google 或 Uber 有特征存储，不代表你也需要。很多用例里，每天跑一次模型、把预测存进数据库，已经很难被打败。
16. **合理规模的团队不是 Google。** 算力预算有限、工程师是几十人而不是几百人、收入是每年数亿美元而不是数十亿、数据是 TB 级而不是 PB 级。技术栈要按这个规模选。
17. **生命周期是带反馈的环，不是瀑布。** 数据太难拿、标注太贵时，可以改任务，例如位姿难标就改标逐像素分割。训练中发现标注不可靠或数据不够，要回到数据阶段。部署后发现实验室效果在真实世界不成立，要修训练–部署数据不匹配、补数据、挖掘难例，或者回到规划阶段改指标和需求。
18. **离线指标不等于下游成功。** 位姿或抓取模型的准确率高，不代表机器人真的抓住了物体。指标选错了，要回到规划阶段重选指标。
19. **跨项目的团队、招聘、基础设施和工具，和单个项目的四个阶段同样需要被设计。** 单个项目做完，这些能力要能复用到下一个项目。

## 31. 数字核对与口播勘误

| 位置 | 屏幕 / 依据 | 口播或易错点 | 笔记采用 |
| --- | --- | --- | --- |
| 主流技术页 | 标题印 **179,177 results**；**76% Of Enterprises Prioritize AI & Machine Learning In 2021 IT Budgets** | 口播只说创业融资、职位和大公司投入 | 以屏幕数字为准 |
| 失败率 | **Commonly quoted statistic: 87%**；**73% of all statistics are made up on the spot**；**Anecdotally, probably more like 25%** | 口播后来说 “maybe not the 90-ish percent”，是对 87% 的约数说法 | 精确数字按屏幕：**87%**、**73%**、**25%** |
| 推荐意愿图 | **73 responses**。4 分 **1 (1.4%)**；5 分 **0 (0%)**；6 分 **2 (2.7%)**；7 分 **7 (9.6%)**；8 分 **12 (16.4%)**；9 分 **22 (30.1%)**；10 分 **29 (39.7%)**；3 分能看到 **(0%)** | 左下摄像头挡住 0–2 分，以及 3 分标注的左侧 | 按柱顶与横轴刻度对齐；可见人数合计已是 73，被挡住的档为 0 |
| Hugging Face 推文 | **5**、**17**、**222** | — | 按屏幕 |
| PyTorch Lightning 推文 | **15**、**140**、**1K**；日期 **Oct 21, 2020** | — | 按屏幕 |
| Vicki 推文 | **200 hours**、**10 serendipitous minutes**；**5:04 PM · Apr 15, 2022**；**2 Retweets、1 Quote Tweet、94 Likes** | — | 按屏幕 |
| Karpathy Software 2.0 推文 | **1:56 PM - 4 Aug 2017**；**358 Retweets、1,183 Likes** | 口播把 Karpathy 的姓说得接近 carpathi | 专名按屏幕 **Andrej Karpathy** |
| 规则基线 | 口播 **80%** of the benefit | 幻灯片这一页没有印 80% | 作为口播数字记录 |
| 数据量级 | 口播 **5,000 or 10,000 or 100,000** | — | 按口播 |
| 推理时间例子 | 口播 **five seconds** | — | 按口播 |
| 准确率曲线 | 横轴 **50%、90%、99%、99.9%、…**；旁注 super-linearly | 口播：从 **99.9%** 到 **99.99%** 可能约 **10x** 成本，并至少约 **10** 倍数据 | 曲线刻度按屏幕；10 倍是口播的粗略经验法则 |
| 漫画年代 | 口播 **2010** 年 GIS 容易、识别鸟很难；后来是 API call 和 **15 minutes** | 漫画本身没有印 2010 | 年代按口播 |
| 围棋 | 出处 **New York Times, July 1997**；引文 **a hundred years**；口播不到 **20** 年后 DeepMind 击败顶尖人类 | 口播把 go 听成 echo | 按屏幕 **Go** |
| 1 秒规则 | 推文 **<1 sec** | — | 按屏幕 |
| Software 2.0 提升 | 口播 **one percent** | — | 按口播 |
| 人在环中 | 口播自动化 **10%** 的工作 | — | 按口播 |
| Algorithmia | 气泡印 **38%、37%、34%、30%、29%、28%、27%、27%、26%、26%、26%、25%、20%、19%、17%、15%、14%、14%** | — | 按气泡和引出标签 |
| Booking.com 案例 | 行末多出 **Asdf** | — | 照录屏幕上的残留字符 |
| 合理规模 | **dozens** of engineers, not hundreds；**hundreds of million USD/year**, not billions；**terabytes**, not petabytes | 口播里的机构名听写不清，不作为依据 | 数字按屏幕；演讲署名 **Jacopo Tagliabue, Ciro Greco, and Andrea Poloniolo** |
| 位姿损失 | **(x, y, z) Position (L2 loss)**；**(φ, θ, ψ) Orientation (L2 loss)** | — | 按屏幕 |
| 精度与延迟 | 口播 **one tenth of one centimeter**；**1 100th of a second** | — | 记为 **0.1 厘米** 与 **0.01 秒** |
| Labs 响应 | 屏幕 **'conf': 0.01** | — | 按屏幕 |
| 课程日期 | 标题页 **AUGUST 8, 2022** | — | 按屏幕 |
| 可行性评估 G | 摄像头挡住 **G. Are** | — | 可见部分是 **you sure you need ML at all?**，与条目 G 一致 |

## 32. 本讲关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本讲视频 | https://www.youtube.com/watch?v=-Iob-FW5jVM |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| 课程页 | https://fullstackdeeplearning.com/course/2022/lecture-1-course-vision-and-when-to-use-ml/ |
| 课件 | https://fsdl.me/2022-lecture-01-slides |
| Labs 架构图 | https://fsdl.me/app-diagram |
| Andrew Ng ML | https://www.coursera.org/collections/machine-learning |
| Google ML Crash Course | https://developers.google.com/machine-learning/crash-course |
| The Missing Semester | https://missing.csail.mit.edu/ |
| 87% 失败率文章 | https://mtszkw.medium.com/why-do-87-of-data-science-projects-fail-and-are-we-sure-that-it-is-true-fe8b5ba1404c |
| Software 2.0 | https://medium.com/@karpathy/software-2-0-a64152b37c35 |
| MLOps at Reasonable Scale | https://www.youtube.com/watch?v=Ndxpo4PeEms |
| Jesus Rodriguez 文章 | https://jrodthoughts.medium.com/software-is-eating-the-world-machine-learning-is-eating-software-and-nlp-is-eating-machine-bcb49d770938 |

## 33. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场，介绍 2022 版课程与今天的三部分 |
| 00:34 | 课程愿景：为构建 ML 产品的人而设 |
| 00:45 | ML 成为主流：融资、职位、企业投入 |
| 00:56 | 2018 与 2022 的对比 |
| 02:28 | MLOps 这个词的出现；模型训练商品化 |
| 03:31 | AI 冬天与 2020 年代的几条路径 |
| 04:31 | 猜想：把研究进展变成真实产品，以避免 AI 冬天 |
| 04:48 | Flat-earth ML 与 ML 产品工程外环 |
| 05:54 | 本课范围、目标、非目标、前置课 |
| 09:14 | ML-powered products 与 MLOps 的区别 |
| 10:55 | 讲师介绍与课程历史 |
| 12:06 | Discord、课程项目、Labs 与手写识别架构 |
| 13:34 | 课程愿景小结 |
| 14:12 | 什么时候用 ML；87% 与约 25% |
| 15:27 | 失败原因；价值必须盖过复杂度；技术债论文 |
| 18:44 | 开工前三问：准备好了吗、真的需要吗、是否合乎伦理 |
| 20:06 | 高影响、低成本；排序矩阵 |
| 21:02 | 四个高影响心智模型：便宜预测、产品摩擦、Software 2.0、别人在做什么 |
| 24:14 | 可行性成本：数据、准确率、问题难度 |
| 28:28 | 准确率要求与超线性成本 |
| 29:14 | 可行性难判断：漫画、围棋、1 秒规则 |
| 31:45 | 仍然难的学习设定、监督学习和难题类型 |
| 35:13 | 可行性评估 A–G |
| 36:31 | 三类产品原型 |
| 41:04 | 数据飞轮 |
| 42:09 | 原型矩阵与如何移动 |
| 44:36 | 直接开始；避免工具崇拜；合理规模的 MLOps |
| 46:57 | 何时使用 ML 的小结 |
| 47:24 | 生命周期与位姿估计案例 |
| 53:03 | Wrapping up |
