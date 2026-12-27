# FSDL 2022 第 6 讲｜Continual Learning 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Josh Tobin** 这一讲的全部内容：为什么生产环境的机器学习不是“训完一个静态模型就结束”，而是要构建**持续学习系统（Continual Learning System）**；如何用**重训练策略（Retraining Strategy）**统一理解日志采集、数据策展、重训练触发、数据集构建、离线测试、在线测试六个阶段；如何以**可观测性思维（Observability Mindset）**做好模型监控与排障（从用户反馈、模型性能、代理指标、数据质量、分布漂移到系统指标）；以及如何在工程上循序渐进地把这套闭环落到生产中。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、图表、架构图与论文截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 06: Continual Learning (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=nra0Tt3a-Oc |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下**第 14** 集） |
| 时长 | **1:05:17**（3917 秒） |
| 主讲 | **Josh Tobin** |
| 频道 / 上传 | **The Full Stack**；课程页标注 **September 12, 2022**，YouTube 上传日期 **2022-09-13** |
| 源视频分辨率 | **1280×720**（16:9，30 fps）；笔记截图保留完整画面，无裁切放大至 **1920×1080** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-6-continual-learning/ |
| 官方课件 | https://drive.google.com/file/d/10fDYIEELIeT3Nju001GTAxM_YYUDFMpB/view?usp=sharing |
| 课程页署名 | 主讲 Josh Tobin；笔记整理 James Le、Vishnu Rachakonda |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 0:00:00 | Overview |
| 0:03:38 | How to think about continual learning |
| 0:07:35 | Periodic retraining |
| 0:10:24 | Iterating on your retraining strategy |
| 0:12:34 | Metrics for monitoring ML models |
| 0:31:06 | Tools and tests for metric monitoring |
| 0:34:47 | Retraining strategy: logging |
| 0:37:24 | Retraining strategy: data curation |
| 0:47:06 | Retraining strategy: training triggers |
| 0:51:43 | Retraining strategy: dataset formation |
| 0:55:34 | Retraining strategy: offline testing |
| 0:59:46 | Retraining strategy: online testing |
| 1:00:21 | A concrete continual learning workflow |
| 1:03:53 | Take-aways |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（原始英文识别轨）。专名、数字、列表、引用与图表数据均以**屏幕为准**；自动字幕的听写误差及个别口播与幻灯片差异见文末「数字核对与口播勘误」。字幕从 00:01 连续覆盖到 65:16 结尾句，全片无缺口；本讲为 Josh Tobin 单人录播讲授，无现场观众问答环节。

**画面说明**：源视频为标准 16:9 全屏幻灯片，讲者圆形摄像头位于**右下角**，所有截图均完整保留原画面与讲者镜头，不做任何裁切。少数页面右下角链接或小字被讲者摄像头轻微遮挡，正文已结合上下文与口播准确补全说明。

---

## 目录

1. [概览：理想中的“数据飞轮”与残酷现实](#1-概览理想中的数据飞轮与残酷现实)
2. [如何思考持续学习：重训练策略的六步闭环](#2-如何思考持续学习重训练策略的六步闭环)
3. [基线方案：定期重训练（Periodic Retraining）及其六大失效场景](#3-基线方案定期重训练periodic-retraining及其六大失效场景)
4. [迭代重训练策略的总原则：监控排障与重训练是一体两面](#4-迭代重训练策略的总原则监控排障与重训练是一体两面)
5. [生产模型监控的核心信号（上）：用户反馈、模型性能与代理指标](#5-生产模型监控的核心信号上用户反馈模型性能与代理指标)
6. [生产模型监控的核心信号（中）：数据质量测试与线上故障真相](#6-生产模型监控的核心信号中数据质量测试与线上故障真相)
7. [生产模型监控的核心信号（下）：分布漂移的定义、类型、窗口与距离度量](#7-生产模型监控的核心信号下分布漂移的定义类型窗口与距离度量)
8. [高维数据漂移、投影（Projections）与漂移监控的局限](#8-高维数据漂移投影projections与漂移监控的局限)
9. [到底该监控什么：价值-可行性矩阵、可观测性思维与子群切片](#9-到底该监控什么价值-可行性矩阵可观测性思维与子群切片)
10. [如何判断指标“变坏”以及监控工具选型](#10-如何判断指标变坏以及监控工具选型)
11. [重训练策略第 1 步：日志采集（Logging）——全量、剖析与采样](#11-重训练策略第-1-步日志采集logging全量剖析与采样)
12. [重训练策略第 2 步：数据策展（Data Curation）——从随机采样到主动学习与工业界实践](#12-重训练策略第-2-步数据策展data-curation从随机采样到主动学习与工业界实践)
13. [重训练策略第 3 步：重训练触发器（Retraining Triggers）与在线自适应](#13-重训练策略第-3-步重训练触发器retraining-triggers与在线自适应)
14. [重训练策略第 4 步：数据集构建（Dataset Formation）——全量、滑窗、在线批选择与持续微调](#14-重训练策略第-4-步数据集构建dataset-formation全量滑窗在线批选择与持续微调)
15. [重训练策略第 5 步：离线测试（Offline Testing）与动态评估集](#15-重训练策略第-5-步离线测试offline-testing与动态评估集)
16. [重训练策略第 6 步：在线测试（Online Testing）](#16-重训练策略第-6-步在线测试online-testing)
17. [串起全流程：一个具体的持续改进工作流（Emoji 故障实战）](#17-串起全流程一个具体的持续改进工作流emoji-故障实战)
18. [本讲核心总结（Take-aways）](#18-本讲核心总结take-aways)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)

---

## 1. 概览：理想中的“数据飞轮”与残酷现实

00:01 Josh Tobin 开场指出，**持续学习（Continual Learning）**是他认为整门课程中最令人兴奋的主题之一。它描述的是**模型上线生产之后的持续迭代过程**——利用生产数据重训练模型，服务于两个核心目的：

1. **适应现实世界的变化**：模型训练完成之后，真实世界随时在变化，需要通过生产数据让模型跟上新分布；
2. **持续提升模型本身**：即使分布没剧变，也能利用真实世界源源不断的数据把模型越做越好。

![第 6 讲封面 Continual Learning Josh Tobin](slides/01_cover.webp)

00:28 持续学习的根本理由非常直白：与学术界不同，**真实世界的数据分布几乎从来不是静态的（In the real world, data distributions are almost never static）**。因此，如果你想把机器学习用到生产环境、做出好的 ML 驱动产品，**你的目标应当是构建一台“持续学习机器”（continual learning machine / system），而不仅仅是训练一个静态模型（static model）**。

![Josh Tobin 关于非静态数据分布与持续学习机器的推文](slides/02_non_static_distributions_tweet.webp)

00:47 理想中的运转方式，就是课程前面反复提到的**数据飞轮（Data Flywheel）**：

- **更多用户（More users）** → 带来**更多数据（More data）** → 训出**更好的模型（Better model）** → 吸引**更多用户**，周而复始。

01:01 这套飞轮最乐观、最自动化的愿景，被 Andrej Karpathy 戏称为 **“假期行动（Operation Vacation）”**：只要把持续学习系统做得足够好，模型就会在无人干预下自动越变越好，ML 工程师可以直接去海滩度假，回来时模型已经自动升级了。

![理想中的数据飞轮与 Operation vacation 愿景](slides/03_dream_data_flywheel_operation_vacation.webp)

01:19 **但现实完全不是这么回事**。真实团队的经历通常分为四个阶段（见下方流程图中的 0 → 1 → 2 → 3）：

- **0. 构建第一个模型（Build the first model）**：开头一切都很顺利——收集数据（Gather data）→ 清洗与标注（Clean & Label）→ 训练模型（Train model）→ 评估模型（Evaluate model），在训练与评估之间循环打磨，直到做出最小可行模型（Minimum Viable Model），将其**部署上线（Deploy）**。
- **1. 上线后的盲区**：真正的问题从部署后开始。团队通常**没有好办法衡量模型在生产环境的真实表现**（“Wait, I can't tell if it works”）。大家往往只是**人工抽查几条预测结果（Spot check some predictions）**，看着好像没毛病，就转去做别的项目了。
- **2. 第一个线上故障（The first issue）**：坏消息来临（“Uh oh”）时，**最先发现问题的往往不是 ML 工程师本人**，而是业务方或产品经理（PM）注意到**核心指标下跌或收到用户投诉（Metric dips / user complains）**。产品/业务团队不得不先介入排查（**Product / business team investigates**），这一步就已经在烧公司的钱（图中标注 `$`）。
- **3. 临时救火式修复（The fix）**：业务方排查半天终于定位到“似乎是模型出了问题（Seems to be the model）”，把锅甩回给几周甚至几个月没碰过这个模型的 ML 工程师。工程师只能做大量**临时分析（Ad-hoc analysis，`$$`）**——写一堆 SQL、东拼西凑几个 Jupyter Notebook 猜测原因，然后匆忙重训并重新部署（“I think I fixed it! Let's redeploy”，`$$`）；如果运气好能跑个 A/B 测试（“AB test looks good!”，`$`），测试通过后全量上线——结果又回到了原点：**依然没有持续的生产反馈（No ongoing feedback from prod）**，静待下一次爆雷。

![现实中模型上线后的故障发现与临时救火流程](slides/04_reality_first_issue_and_fix.webp)

02:51 由此得出的现状判断是：

- **持续学习是目前生产级机器学习生命周期中最缺乏共识、最不被理解的环节**；
- **今天真正在生产中把这件事做好的公司寥寥无几**。

因此，本讲的风格会与前几讲略有不同，会带有更多讲者的**鲜明观点（opinionated take）**，目标有三点：

1. 提供一套**思考持续学习的系统框架**；
2. 给出深入学习每个环节的**路标与参考指针**；
3. 给出务实、**循序渐进落地（adopt gradually）**的工程建议。

![现实总结与本讲三个核心目标](slides/05_reality_and_lecture_goals.webp)

---

## 2. 如何思考持续学习：重训练策略的六步闭环

03:38 Josh 给持续学习下了一个工程化的定义：

> **持续学习（Continual Learning）：训练一系列模型，以适应持续不断涌入的数据流（training a sequence of models to adapt to a continuous data stream）。**

![持续学习的工程定义](slides/06_continual_learning_definition.webp)

03:52 你可以把持续学习看作套在常规训练流程外部的一个**外层循环（outer loop）**：

- 循环的一端是你的**应用（App）**，包含模型及其他业务代码；**用户（User）**向应用发送请求（Request）、获得预测（Prediction），并返回反馈（Feedback）。
- 外层循环依次经过 **6 个阶段**：
  1. **日志采集（1. Logging）**
  2. **数据策展（2. Curation）**
  3. **重训练触发（3. Retraining trigger）**
  4. **数据集构建（4. Dataset formation）** → 进入内部小循环 **（Training）**
  5. **离线测试（5. Offline testing）**
  6. **部署与在线测试（6. Deployment / online testing）** → 将新版模型送回生产 App，开启下一轮循环。

04:36 每个阶段都会把某种产物交给下一个阶段，而决定每个阶段“怎么干、产出什么”的一整套规则，合在一起就叫做 **重训练策略（Retraining Strategy）**。下面逐一拆解每个阶段需要回答的核心问题与产出物：

| 阶段 | 重训练策略要回答的核心问题 | 阶段产出物 |
| --- | --- | --- |
| **1. Logging（日志采集）** | **应该存哪些数据？（What data to store?）** | 一条来自生产的、潜在未标注数据的**“无限数据流”（An "infinite stream" of potentially unlabeled data）** |
| **2. Curation（数据策展）** | **优先挑选哪些数据做标注和潜在重训练？（What data to prioritize for labeling & potential retraining?）** | 一个包含有限条、已标注且随时可用于训练的**候选数据蓄水池（A reservoir of candidate training points）** |
| **3. Retraining trigger（重训练触发）** | **什么时候重训练？（When to retrain?）** | 一个**启动重训练任务的信号（A signal to kick off retraining）** |
| **4. Dataset formation（数据集构建）** | **这一次训练具体用蓄水池里的哪些数据？（What specific data to train on?）** | 指向候选数据蓄水池的一个**视图（A view into the reservoir of candidate data points）**，精确定义本次训练样本 |
| **5. Offline testing（离线测试）** | **对所有利益相关方而言，“足够好”的标准是什么？（What does "good enough" look like for all stakeholders?）** | 一份类似代码 PR 的**模型“成绩单”与明确签核流程（A "pull request" report card with clear sign-off process）** |
| **6. Deployment / online testing（部署与在线测试）** | **我们怎么知道这次上线真的奏效了？（How do we know if it worked?）** | 一个**全量放量的决策信号（Signal to roll out fully）** |

![重训练策略循环示意图之日志采集与无限数据流](slides/07_retraining_strategy_logging_stream.webp)

06:24 在理想世界里，**一旦第一个版本的模型部署上线，ML 工程师的日常职责不再是直接手动训练模型，而是站在“重训练策略”之上，看护并持续优化这套策略本身**：

- 从策略中接收**监控指标（Monitor metrics）**，判断策略适应现实变化的效果；
- 向策略输出**规则调整（Tune the strategy）**，让策略越来越擅长自动提升模型。

![完整的持续学习六步闭环与 ML 工程师调控策略的角色定位](slides/08_retraining_strategy_full_loop.webp)

07:01 回到现实：今天绝大多数团队最简单的重训练策略其实是 **“什么时候想起来就什么时候手动重训（retraining whenever you feel like it）”**——也就是 **Ad-hoc 重训练**。Josh 强调，**这其实并没有听上去那么糟糕**，在很多早期项目里，临时手动重训也能拿到很好的效果。

那么，**什么时候才应该告别 Ad-hoc 重训练、开始引入自动化？**满足以下条件时值得动手：

- **每次在新数据上重训练都能稳定复现相似的结果（can consistently achieve similar results when retraining on new data）**，并且满足以下二者之一：
  1. **已经没有人全职持续迭代这个模型了（No one is actively working on the model anymore）**；或者
  2. **数据变化足够快，以至于重训练频率高于约每月 1 次（more than ~1x / month）就能带来明显收益**（口播中提到如每周一次甚至更频繁时，自动化能省下大量人力）。

![何时从临时手动重训练过渡到自动化重训练](slides/09_when_to_move_on_from_adhoc.webp)

---

## 3. 基线方案：定期重训练（Periodic Retraining）及其六大失效场景

07:35 当你准备走出 Ad-hoc 阶段时，**第一个应该考虑的基线重训练策略就是：定期重训练（Periodic Retraining）**。这也是目前绝大多数做自动化重训的公司在生产中实际采用的形态。把它映射到六步闭环里，每一步都非常朴素：

| 阶段 | 定期重训练基线做法 |
| --- | --- |
| **1. Logging** | **全量记录（Log everything）** |
| **2. Curation** | **均匀随机采样（Sample uniformly at random）**直到达到团队能处理/标注/训练的上限；需要标注时用工具（如 Scale）外包标注 |
| **3. Trigger** | **按固定周期触发**（例如每周一次，`once a week`） |
| **4. Dataset formation** | 使用**滚动时间窗口（rolling window）**的数据（例如过去一个月策展出的全部数据） |
| **5. Offline testing** | 每次训练完计算**测试集准确率（test-set accuracy）**；要么设一个阈值，要么每次人工审核并抽查预测 |
| **6. Online testing** | 对已部署的模型做**抽样评估（spot evaluations）**，确认看起来健康即可 |

![定期重训练基线策略的六步对照表](slides/10_baseline_periodic_retraining.webp)

08:30 定期重训练是非常好的起点，但**它会在六类场景下失效（Where will this fail?）**，大致可归为三大痛点：

1. **数据量与标注瓶颈**：
   - **高流量（High volume）**：数据量太大，根本存不下也训不完所有数据。
   - **长尾分布（Long tail）**：均匀随机采样会漏掉占比极低但极其关键的**高信号边界样本（"high signal" data like edge cases）**。
   - **人在回路（Human-in-the-loop）**：标注太贵；需要领域定制的标注规则（例如医疗）；或者标注本身就是产品体验的一部分（例如内容审核）。
2. **重训练成本与数据变化速度的矛盾**：
   - **重训练成本高（High cost of retraining）**：每次在滚动窗口上全量重训会浪费大量算力与资金（leaves `$$` on the table）。
   - **数据快速演变（Rapidly-evolving data）**：比如数据每天都在剧变，你却每周才训一次，就会损失大量线上性能；如果强行把频率提到几小时一次，又会陷入**算力成本与评估负担（cost and evaluation burden）**的剧烈权衡。
3. **错误预测的代价极高（High cost of bad predictions）**：
   - **每一次重训练都会引入风险**——新数据可能损坏、遭受对抗攻击，或不再代表核心场景。**你重训得越频繁、业务对模型出错越敏感，你就必须在评估（eval）上越审慎**。

![定期重训练基线策略的六大失效场景](slides/11_where_periodic_retraining_fails.webp)

---

## 4. 迭代重训练策略的总原则：监控排障与重训练是一体两面

10:24 当定期重训练不够用、需要开始迭代升级你的重训练策略时，接下来整讲会提供一个庞大的“工具箱”。你不需要一开始就精通所有工具，但要牢记三条核心原则（TL/DR）：

1. **监控真正重要的指标，其余指标用于排障（Monitor metrics that actually matter, use the rest for debugging）**；
2. **排障调查的结果应当直接转化为对重训练策略的改动**：包括修改重训练触发器、离线测试、采样策略、可观测性指标等；
3. **随着你对监控体系越来越有信心（确信出了问题一定抓得住），再逐步引入更多自动化**——先手动跑通，再逐步自动化。

> 一句话总结：**监控/排障与重训练是一枚硬币的两面（monitoring / debugging and retraining are two sides of the same coin）**。

![核心原则 监控排障与重训练是一体两面](slides/12_tldr_monitoring_and_retraining.webp)

11:36 进入第 0 块基石：**生产环境中的模型监控与排障（0. Monitoring & debugging machine learning models in production）**。

关于监控的 **TL/DR**：

- 这一领域目前**还没有真正的行业标准或统一最佳实践**，而且市面上充斥着大量糟糕建议（a lot of bad advice out there）；
- 核心原则是：**只对真正重要、且在实践中确实会出故障的信号做监控告警（Monitor what matters & what breaks empirically）**；
- 至于数据漂移（data drift）等其他信号，**照样计算，但主要把它们用于可观测性与排障（observability & debugging）**，而不是动辄发告警。

![模型监控核心原则 TLDR](slides/13_monitoring_tldr.webp)

12:04 **什么是监控问题（The monitoring problem）？**本质上就是：你有一个衡量模型质量的指标（比如准确率），它在时间轴上形成一条时间序列；你要回答的问题只有一个——**“现在这样是坏了，还是正常？（Is this bad, or ok?）”**。

![监控问题的本质 判断时间序列指标是否异常](slides/14_the_monitoring_problem.webp)

接下来我们将围绕三个问题展开：
1. **监控什么指标（What metric(s) to monitor）**；
2. **怎么判断这些指标“变坏了”（How to tell if those metrics are "bad"）**；
3. **有哪些监控工具可用（Tools for monitoring）**。

---

## 5. 生产模型监控的核心信号（上）：用户反馈、模型性能与代理指标

12:38 选择正确的监控指标是整个过程里最重要的一步。Josh 把可以监控的信号按**信息价值从高到低**排成一个倒金字塔（共 6 层）：

1. **用户结果与反馈（Outcomes and feedback from users）** —— 价值最高
2. **模型性能指标（Model performance metrics）**
3. **代理指标（Proxy metrics）**
4. **数据质量（Data quality）**
5. **分布漂移（Distribution drift）**
6. **系统指标（System metrics）** —— 最底层

![最具价值的六层监控信号倒金字塔](slides/15_most_valuable_signals_funnel.webp)

### 5.1 第 1 层：用户结果与反馈（Outcomes & user feedback）

12:50 **用户结果与反馈是迄今为止最有用的监控信号（by far most useful signal to look at）**。但没有放之四海而皆准的采集方式，完全取决于你在做什么产品：

- **点击推荐结果**（Clicking on a recommendation）
- **用户流失**（Churning from the product）
- **给生成结果点赞**（Giving a generation a "thumbs up"）
- **将生成结果举报为冒犯性内容**（Flagging a generation as "offensive"）
- **用户手动修改分类结果**（Correcting a classification by changing）
- **确认照片里的两个人是否为同一人**（Verifying if two people in a photo are the same）
- **接管自动驾驶方向盘**（Intervening with autopilot）

如何把用户反馈自然地嵌入产品体验中，本质上更偏向 **ML 产品管理（ML product management）** 问题。页面脚注引用了 **Lina Weichbrodt** 的演讲 *What I learned from monitoring more than 30 Machine Learning Use Cases*（https://www.youtube.com/watch?v=wWxqnZb-LSk）。

![采集用户结果与反馈的典型产品信号](slides/16_capturing_outcomes_and_feedback.webp)

### 5.2 第 2 层：模型性能指标（Model performance metrics）

13:34 如果拿不到直接的用户反馈，次优选择是**模型性能指标**（即离线评估指标，如 Accuracy、F1 等）。

- **为什么它不如用户反馈？**因为存在 **损失错配（loss mismatch）**：很多 ML 从业者都有过这样的惨痛经历——花了一个月把离线准确率提高了 1~2 个百分点，结果一上线，用户完全无感，甚至业务指标反而变差了。
- **就算标签延迟，也没理由完全不监控准确率！**屏幕引用了 **Shreya Shankar**（`@sh_reya`，2022-05-04，93 Likes）的著名推文：很多人拿“我们标签有延迟”当借口干脆不监控准确率；其实完全可以建一个**值班轮换（on-call rotation）**，每天人工标注一小批线上预测，跑个定时任务更新指标——**“有一点信息 > 毫无信息（Some info > no info）”**。
- Josh 补充：不必标很多，可以和团队每天开个 30 分钟的 **“标注派对（label party）”**，每人标 10~20 条线上数据，就足以看出模型性能随时间的变化趋势。

![监控模型性能指标 损失错配与每日小批量标注派对](slides/17_monitoring_model_performance_metrics.webp)

### 5.3 第 3 层：代理指标（Proxy metrics）

14:23 如果连真实标签都拿不到，第三层是 **代理指标（Proxy metrics）**——即**与糟糕模型表现高度相关的指标**。目前代理指标大多是**强领域相关（domain-specific）**的：

- 对语言模型而言：**重复输出**（如不断输出 `"hi hi hi hi"`，常见但很糟）以及**有毒输出（Toxic outputs）**；
- 对个性化推荐算法而言：**个性化响应的占比（Share of personalized responses）**（引自 Lina Weichbrodt 的 30+ ML 用例监控演讲）——如果系统退化到总推热门兜底，占比就会下降；
- **已知边界案例（Edge cases）**的出现频率本身也可以作为很好的代理指标（后文会回到这一点）。

![代理指标的典型领域案例](slides/18_proxy_metrics.webp)

15:03 **学术前沿插播：走向通用的代理指标（Toward universal proxy metrics）**。目前代理指标要么靠领域巧思、要么没有，但学术界正兴起一个令人兴奋的方向：**能否在未见过的无标签数据上，直接估计任意关心指标（如准确率）的表现？**屏幕展示了 5 篇代表性论文：

1. ***To Annotate or Not? Predicting Performance Drop under Domain Shift***（Hady Elsahar & Matthias Gallé, NAVER LABS Europe）：用域偏移检测指标直接回归预测准确率下降幅度；
2. ***Learning Prediction Intervals for Model Performance***（Benjamin Elder, Matthew Arnold, Anupama Murthi, Jiri Navratil, IBM Research）：先用元模型（meta-modeling）预测黑盒分类器在无标签池上的准确率，再用预训练不确定性模型给出准确率的**预测区间（prediction interval）**；
3. ***Leveraging Unlabeled Data to Predict Out-of-Distribution Performance***（Saurabh Garg, Sivaraman Balakrishnan, Zachary C. Lipton @ CMU；Behnam Neyshabur, Hanie Sedghi @ Google Research）：提出 **ATC（Average Thresholded Confidence）阈值法**——在源域（ImageNet，Accuracy **89.3%**）学一个分数阈值使高于阈值的样本比例等于准确率，部署到目标域（ImageNet-R，真实 OOD Accuracy **37.1%**）时，直接统计高于阈值的无标签样本比例，预测准确率为 **38.6%**；
4. ***Learning to Validate the Predictions of Black Box Classifiers on Unseen Data***（Sebastian Schelter @ NYU, Tammo Rukat @ Amazon Research, Felix Biessmann @ Beuth University Berlin）：用合成数据损坏生成样本训练辅助的性能预测器，在未见过的线上服务数据上估计得分（示例 **0.69**）；
5. ***MANDOLINE: Model Evaluation under Distribution Shift***（Mayee Chen, Karan Goel, Nimit Sohoni, Fait Poms, Kayvon Fatahalian, Christopher Ré）：结合人工定义的切片（如 negation、male pronoun、strong sentiment）在源域验证集（Source Accuracy **91%**）与目标无标签测试集之间加权估计目标域准确率（Target Accuracy **84%**）。

![走向通用代理指标的五篇代表性论文](slides/19_toward_universal_proxy_metrics.webp)

15:43 **但是，存在一个理论天花板**：在同一篇 Garg 等人的论文中，**推论 1（Corollary 1）**明确证明：

> *Absent assumptions on the classifier $f$, no method of estimating accuracy will work in all scenarios, i.e., for different nature of distribution shifts.*
> （如果不对分类器 $f$ 做额外假设，**没有任何一种准确率估计方法能在所有分布偏移场景下都奏效**。）

直觉上也很容易理解：如果你只看输入数据 $X$ 来猜测模型准不准，万一现实世界的标签分布 $P(Y|X)$ 变了，光看 $X$ 是绝对不可能察觉的。

![分布外性能估计的不可能性推论 Corollary 1](slides/20_ood_performance_impossibility_corollary.webp)

---

## 6. 生产模型监控的核心信号（中）：数据质量测试与线上故障真相

16:17 回到务实的工程话题。第 4 层信号是 **数据质量（Data quality）**。

**数据质量测试（Data quality testing）**就是用一组明确规则衡量数据质量，覆盖 6 个维度（来源：https://lakefs.io/data-quality-testing/）：

- **准确性（Accuracy）**：信息有多真实地反映现实？
- **完整性（Completeness）**：是否满足预期的全面程度？
- **一致性（Consistency）**：一处存储的信息是否与别处的相关数据匹配？
- **时效性（Timeliness）**：需要用数据时它是否及时可用？
- **有效性 / 合规性（Validity, aka Conformity）**：信息是否符合特定格式、类型、大小以及业务规则/最佳实践？
- **关联完整性（Integrity）**：不同数据集能否正确关联（join）以反映更大图景？表间关系是否定义并实现良好？

![数据质量测试的六个核心维度](slides/21_data_quality_testing_dimensions.webp)

16:33 常见的数据质量测试分为两大类：

- **元数据测试（Metadata testing）**：例如数据是否具有正确的 **Schema**？
- **准确性测试（Accuracy testing）**：
  - **事实核查（Fact-checking）**：例如这些名称是否存在于字典中？
  - **集合级合理性检查（Set-level sanity）**：例如大多数数据是否落在预期范围内？
  - **基于历史的集合级合理性检查（History-based set-level sanity）**：例如今天的记录总数是否相对历史出现异常？

![数据质量测试的具体检查示例](slides/22_data_quality_testing_examples.webp)

16:45 **为什么数据质量测试如此值得做？因为数据问题才是实践中最常见的故障！**

屏幕展示了 Google 的报告 ***How ML Breaks: Fifteen years of ML production pipeline outages and insight***（`dannyp@google.com, tmu@google.com`）：

- **发现 #1（Finding #1）：大多数线上故障及其根因都不是 ML 问题（Most outages and their causes aren't ML）**。图中横轴把故障根因按“ML 属性程度”从 **0（完全不是 ML）** 打分到 **4（纯粹是 ML）**，蓝柱为独立根因数，红柱为对应故障次数——绝大多数故障集中在 **0 分（约 60+ 次故障、10+ 个独立根因）**，其次是 **4 分（约 24 次故障）**，中间地带（1、2、3 分）极少。
- **一个无聊但极其常见的真实案例（Another Example）**：数据输入流水线需要 join 一个结构化数据源；为了节省原位置资源，团队把该数据源复制到了新位置；结果流水线**缺少读取新位置的权限**，join 失败，导致**整条流水线彻底丧失处理新数据的能力**。

这类平平无奇的数据与权限事故，恰恰是生产中让模型“惨烈挂掉”的头号杀手。

![Google 十五年 ML 故障报告 How ML Breaks 多数故障与数据及系统相关](slides/23_how_ml_breaks_data_problems.webp)

---

## 7. 生产模型监控的核心信号（下）：分布漂移的定义、类型、窗口与距离度量

17:27 第 5 层信号是 **分布漂移（Distribution drift）**。虽然它排在用户反馈、模型性能、代理指标、数据质量之后，但理解它依然非常重要。我们依次回答 6 个子问题：为什么测、有哪些类型、怎么测、用什么距离指标、高维数据怎么办、以及它有什么缺点。

### 7.1 为什么测分布漂移？

17:37 根本原因只有一句话：**你的模型性能只有在评估数据与训练数据采样自同一分布时才有保证（Your model's performance is only guaranteed on data sampled from the same distribution as it was trained on）**。

![为什么要测量分布漂移](slides/24_why_measure_distribution_drift.webp)

17:46 现实中的业务代价可能极其巨大：

- **疫情期间行为剧变**：MIT Technology Review 报道（Will Douglas Heaven, May 11, 2020）*“Our weird behavior during the pandemic is messing with AI models”*——像 “corona” 这样的词突然有了全新含义，疫情前的正常行为模型纷纷失灵，迫使人类紧急接管纠偏；
- **某全球电商公司的真实故事**：重训练流水线里一个 bug 导致**新用户的推荐结果不再更新**，新用户连续几周看到的都是同一批过时推荐，直到很久后才被发现，**估计造成了数百万美元（`$Ms`）的营收损失**。

![分布漂移在现实中造成的巨大业务影响](slides/25_distribution_drift_business_impact.webp)

### 7.2 数据漂移的四种类型（Types of data drift）

18:06 真实世界里的数据漂移表现形式各不相同，需要用略有不同的方式来捕捉：

1. **瞬时漂移（Instantaneous / Sudden drift）**：数值在某一时刻突然阶跃跳变。典型场景：模型部署到了新领域、预处理流水线引入了 bug、或发生新冠疫情这类重大外部冲击。

![数据漂移类型一 瞬时阶跃漂移](slides/26_data_drift_instantaneous.webp)

2. **渐进漂移（Gradual drift）**：数值随时间缓慢单调演进。典型场景：用户偏好随时间推移改变、语料库不断引入新概念。

![数据漂移类型二 渐进漂移](slides/27_data_drift_gradual.webp)

3. **周期性漂移（Periodic / Seasonal drift）**：呈现规律的波峰波谷循环。典型场景：用户偏好具有季节性或周期性（如工作日 vs 周末、节假日）。

![数据漂移类型三 周期性季节漂移](slides/28_data_drift_periodic.webp)

4. **临时性漂移（Temporary drift）**：短暂突起后又恢复原状。典型场景：恶意用户攻击模型、某批不同画像的新用户试用后很快流失、或有人以非预期方式使用产品。

![数据漂移类型四 临时性异常漂移](slides/29_data_drift_temporary.webp)

### 7.3 如何测量分布变化：三步法与窗口选择

18:40 测量分布漂移遵循标准三步流程：

1. **第一步：选一个“健康数据”窗口作为参考基线（Reference window）**。有三种选法：
   - 选一段你确信健康的固定生产数据窗口（如月初）；
   - 部分论文（如 Pinto et al., *Automatic Model Monitoring for Data Streams*, https://arxiv.org/abs/1908.04240）主张用生产数据的**滑动窗口**作参考；
   - **实践中最常用的做法**：直接拿**验证集（validation data）**作为参考窗口。

![如何选择分布漂移的参考窗口](slides/30_selecting_reference_window.webp)

2. **第二步：选一段新的生产数据作为测量窗口（Measurement window）**。
   - 目前**没有特别有理论原则的通用选法**，高度依赖具体问题；
   - **务实方案**：挑选**一个或几个**包含合理样本量（不至于噪声太大）的窗口大小，然后沿时间轴**滑动它们**。

![如何选择分布漂移的测量窗口](slides/31_selecting_measurement_window.webp)

3. **第三步：用某种分布距离度量（distance metric）比较两个窗口**。

![使用距离度量比较参考窗口与测量窗口](slides/32_comparing_windows_distance_metric.webp)

### 7.4 一维情形下的分布距离度量

19:42 先看最简单的 **1D 情形**：单个特征在参考窗口与生产窗口各有一条概率密度曲线（横轴 0~30，纵轴 Probability Density 0~0.2），要量化两条曲线之间的距离。

![一维情形下的分布漂移密度对比图](slides/33_measuring_drift_1d_case.webp)

20:02 常见距离度量的优劣对比（详见 https://gantry.io/blog/youre-probably-monitoring-your-models-wrong/）：

- **不太好的选择（Not-so-good options，虽然经常被推荐）**：
  - **KL 散度（Kullback-Leibler divergence）**
  - **KS 检验（Kolmogorov-Smirnov test）**
- **有时更好的选择（Sometimes-better options）**：
  - **类别概率差的无穷范数（$L_\infty$ norm）或 1-范数（$L_1$ norm）**——Google 内部推荐的做法；
  - **推土机距离（Earth-mover's distance / Wasserstein distance）**——在统计学上更有原则性。

![一维分布距离度量的推荐与避坑清单](slides/34_distribution_distance_metrics.webp)

---

## 8. 高维数据漂移、投影（Projections）与漂移监控的局限

20:30 真实模型往往有大量输入特征，甚至是图像、文本这类超高维非结构化数据。怎么办？

### 8.1 多特征情形的三种思路

1. **对每个特征独立测漂移？**
   - 必须小心**多重假设检验（multiple hypothesis testing）**陷阱（特征越多，误报越多；参考 Stitch Fix 博客）；
   - **无法捕捉特征间的交叉相关性（cross-correlation）**——哪怕两个特征各自的边缘分布都没变，它们之间的联合相关性可能已经完全变了。
2. **只对“重要特征”测漂移**：
   - **核心启发式经验：监控模型输出（outputs）通常比监控输入（inputs）更有用**！因为输入天天在变、模型本身对输入有一定鲁棒性，但一旦输出分布变了，往往更直接预示出了问题；而且大多数模型的输出维度更低，更容易监控；
   - 也可以按领域经验或**特征重要性（feature importance）**排序，只盯最重要的几个输入特征（参考 Christoph Molnar *Interpretable ML Book*）。
3. **直接用多维分布距离度量**：
   - 如 **最大均值差异（Maximum Mean Discrepancy, MMD）**（Gretton et al., JMLR 2012）或**近似推土机距离（approximate earth-mover's distance）**（https://arxiv.org/abs/1904.05877）；
   - **最大硬伤：极难解释（Hard to interpret）**——MMD 报警了，你根本不知道是哪个维度、什么原因坏了。

![多特征高维情形下的分布漂移处理思路](slides/35_drift_many_features.webp)

### 8.2 更高维与非结构化数据：投影（Projections）

22:13 Josh 认为处理高维与非结构化数据漂移**更有原则、最值得推荐的方法是：投影（Projections）**。

核心流程：把源域样本 $x_{\text{source}}$ 和目标域样本 $x_{\text{target}}$（图像、文本或超高维特征向量）送入一个**降维/投影函数（Dimensionality Reduction）**，得到低维表示后，再对其做双样本检验/距离比较（Two-Sample Test(s)）与综合偏移检测（Combined Test Statistic & Shift Detection）。

- **通吃任何数据类型**：图像、文本、音视频、大特征向量都适用。
- **三类投影函数**：
  1. **解析投影（Analytical projections）**：人为编写的确定性函数，例如图像的**平均像素值（mean pixel value）**、文本的**句子长度（length of sentence）**等——**高度可定制、可解释性极强**，实践中常能直接抓出真实故障；
  2. **随机投影（Random projections）**：例如线性随机投影；
  3. **统计投影（Statistical projections）**：例如 **自编码器（Autoencoder）**、其他密度模型或 **t-SNE**。

> **重点提示**：请记住 **Projections（投影）** 这个概念，它不仅用于监控，后面在**手动数据策展**和**持续改进闭环**中还会反复出现！

![使用投影将高维与非结构化数据降维后检测分布漂移](slides/36_higher_dimensions_projections.webp)

### 8.3 为什么分布漂移在价值榜上排得这么靠后？

24:03 很多人一提“模型监控”就只想到“监控数据漂移”，但 Josh 刻意把分布漂移排在第 5 层。原因有二：

1. **根本原因：模型天生对某些分布偏移具有鲁棒性（Models are robust to some distribution shift）**。
   - **左图玩具示例**（来自 https://gantry.io/blog/youre-probably-monitoring-your-models-wrong/）：二分类器的数据从左上角（红）整体平移到右下角（蓝），两个坐标轴的边缘分布差异巨大——横轴 **Wasserstein distance = 3.00**，纵轴 **Wasserstein distance = 3.10**；但因为偏移方向正好**平行于分类决策边界**，验证集准确率 **Val accuracy: 0.98**，生产集准确率依然高达 **Prod accuracy: 0.97**！分布大变不等于模型变差。
   - **右图真实科研案例**：Josh 读博期间做机器人仿真到现实迁移（Domain Randomization）——训练数据全是物理仿真器生成的花花绿绿、低保真随机纹理图像（Training），测试数据是真实世界桌面方块照片（Test），直观上分布偏移极大，但模型依然成功泛化到了真实机器人上。
2. **实践痛点**：要挑窗口大小、保留历史数据、选距离度量、写高维投影，工程成本不低且信号并不可靠。因此，**分布漂移更适合用来辅助排障（debugging），而不是作为首选告警信号**。

![模型对某些分布偏移具有鲁棒性 二维决策边界与域随机化示例](slides/37_models_robust_to_some_shift.webp)

---

## 9. 到底该监控什么：价值-可行性矩阵、可观测性思维与子群切片

25:57 最底层第 6 层是常规的**系统指标（System metrics）**——例如 CPU 利用率、GPU 显存占用、延迟等。它们不能直接告诉你模型预测准不准，但能在系统基础设施出故障时第一时间报警。

26:27 光按“价值”排序还不够，落地时必须同时考虑**测量可行性（Feasibility of measurement）**。把六类信号放到“纵轴：价值（Value）× 横轴：可行性（Feasibility of measurement）”二维象限中，规律一目了然：

- **Outcomes / feedback（用户结果/反馈）**：价值最高，可行性跨度极宽（完全取决于产品形态和业务设计）；
- **Model performance（模型性能）**：价值次高，但可行性偏低（因为需要获取真实标签）；
- **Proxy metrics（代理指标）**：价值与可行性居中（无需标签，但需领域设计）；
- **Data quality（数据质量）**：价值中等，但**可行性极高**（有成熟开源工具，不依赖任何 ML 特殊逻辑）；
- **Distribution shift（分布偏移）**：价值偏低，可行性中等；
- **System metrics（系统指标）**：价值最低，可行性极高。

![监控信号的价值与测量可行性二维矩阵](slides/38_what_to_monitor_value_vs_feasibility.webp)

27:06 基于这张矩阵，Josh 给出四条**极其务实的落地建议**：

1. **基础数据质量检查是“零后悔”投资（zero-regret）**，尤其当你频繁重训模型时——实现极简单，却能拦住生产中最常见的故障；
2. **想尽一切办法测量用户反馈、模型性能，实在不行也要测代理指标**——哪怕方案很“土”（hacky）或不可扩展（例如每天人工标 20 条），这依然是唯一能可靠告诉你模型是否正常工作的信号；
3. **如果你的模型输出是低维的**（如二分类打分），**顺手监控输出分布的漂移**也是性价比很高的好主意；
4. **随着系统演进，践行“可观测性思维（observability mindset）”**。

![该监控什么的四条务实落地建议](slides/39_what_to_monitor_recommendations.webp)

28:14 **什么是可观测性思维（Observability mindset）？**（参考 Honeycomb 经典文章：https://www.honeycomb.io/blog/observability-a-manifesto/）

- **监控（Monitoring）处理的是“已知的未知（known-unknowns）”**：比如你事先知道自己关心准确率、延迟、用户反馈这几个关键指标，于是对它们设告警；
- **可观测性（Observability）处理的是“未知的未知（unknown-unknowns）”**：当系统真正坏掉时，你能够**随时对系统提出任意临时问题（ask arbitrary questions）**——例如“我的准确率在不同国家/地区分别是多少？”“昨天到底哪几个特征分布变了？”

践行可观测性思维带来两个直接的工程推论：

1. **保留上下文与原始数据（Keep around the context / raw data）**：不能只存聚合后的折线图，必须能一路下钻（drill down）到导致指标下跌的具体样本本身（顺便也为重训练保留了数据）；
2. **大胆测量你能想到的一切，但不要对所有东西都设告警（Measure everything you can think of, but don't necessarily alert on it）**：防止告警疲劳（alert fatigue）。**分布漂移就是典型例子——用来排障极好，用来告警则差得多**（例如昨天准确率突然掉了，你可以立刻去查昨天相对本月其余日子，哪些输入字段或投影发生了漂移）。

![可观测性思维 监控已知未知与排障未知未知](slides/40_observability_mindset.webp)

30:19 **关于监控的最后一条核心忠告：永远不要只看全局聚合指标（Go beyond aggregate metrics）**。

> 思考题：**如果你的模型总体准确率高达 99%，但在你最重要的大客户身上准确率只有 50%，它还算“好模型”吗？**

正确做法是：**显式标记重要的子群 / 人群队列（subgroups / cohorts），并按子群拆分监控甚至单独告警**，典型包括：

- **不希望模型产生偏见的群体**（如性别、年龄、族裔等敏感类别）；
- **对业务特别重要的用户群**（如核心付费大客户、新注册用户）；
- **预期模型表现会天然存在差异的维度**（如不同语言、国家/地区、设备类型等）。

![超越全局聚合指标 按重要子群与队列拆分监控](slides/41_go_beyond_aggregate_metrics.webp)

---

## 10. 如何判断指标“变坏”以及监控工具选型

31:07 选好指标后，第二个问题是：**如何判断一条指标曲线“变坏了”（How to tell if your metrics are "bad"）？**

- **不推荐的方法：双样本统计检验（如 KS-Test）**。它们返回的是“两个分布不相同的可能性”的 $p$-value。**一旦你的数据量很大，哪怕极其微小的分布波动也会算出极小的 $p$-value**，导致疯狂误报；而模型对微小漂移本来就是鲁棒的，这不是我们关心的事。
- **更好的四类方法**（引自 Anomalo 博客：https://blog.anomalo.com/dynamic-data-testing-f831435dba90）：
  1. **固定规则（1. Fixed rule）**：例如“这一列绝不允许出现任何 NULL 值”，不满足即告警；
  2. **指定区间（2. Specified range）**：例如“NULL 值比例必须在 97% 到 98% 之间”（或口播举例：准确率必须在 90% 到 95% 之间），越界即告警；
  3. **预测区间（3. Predicted range）**：用自动化异常检测模型（特别适合带**季节性**的数据）动态预测合理区间，超出预测带即告警；
  4. **无监督检测（4. Unsupervised detection）**：用无监督 ML 算法自动发现数据中全新的异常模式。

图中橙色虚线框明确标出：**实践中用得最多的是前两种——固定规则与指定区间（Used most in practice）**，而在存在明显周期/季节性时，第 3 种预测区间也很有用。

![如何判断指标异常 四种规则与异常检测方法对比](slides/42_how_to_tell_metrics_are_bad.webp)

32:32 第三个问题：**有哪些监控工具可选？**分为三大阵营：

1. **传统软件系统监控工具（System monitoring tools）**：如 **Datadog**、**Honeycomb**、**New Relic**、**Amazon CloudWatch**。这类工具非常成熟，各大云厂商也自带不错的基础方案，几乎任何能打日志的指标都能接进去告警。

![传统系统监控工具 Datadog Honeycomb New Relic CloudWatch](slides/43_system_monitoring_tools.webp)

2. **能否直接拿传统系统监控工具来监控 ML 指标？**
   - 结论：**可行，但极其痛苦（feasible but highly painful）**。
   - 屏幕引用了 **Shreya Shankar** 的深度博客 *The Modern ML Monitoring Mess: Failure Modes in Extending Prometheus (3/4)*（https://www.shreya-shankar.com/rethinking-ml-monitoring-3/），指出诸多技术障碍：例如**缺乏灵活的滑动窗口支持**、**难以处理跨组件数据关联**（如把推理时的预测结果与滞后到达的用户反馈/真实标签 join 起来）等。

![使用传统系统监控工具监控 ML 指标的痛点](slides/44_system_tools_for_ml_metrics.webp)

3. **开源 ML 监控工具（OSS ML monitoring）**：最流行的两个是 **Evidently AI** 和 **WhyLogs**（幻灯片标题写作 `Why logs`）：
   - **Evidently AI**：能生成非常漂亮的漂移与数据质量报告（图中展示了 `worst concave points`、`worst perimeter`、`mean concave points` 等特征的参考/当前分布直方图与相似度检验 p-value）；但**它不解决数据基础设施和规模化问题**——你依然得自己把数据集搬运整理好喂给它，而且对非结构化数据和可观测性排障支持较弱。
   - **WhyLogs**：与 Evidently 类似，但更侧重解决**生产数据采集/日志侧**的难题——通过在推理端实时聚合**统计剖析（statistical profiles）**，不必把全量原始数据回传云端；对非结构化数据有一定支持，但在深度排障上同样受限。

![开源 ML 监控工具 Evidently AI 与 WhyLogs 对比](slides/45_oss_ml_monitoring_evidently_whylogs.webp)

4. **商业 ML 监控 / 可观测性 SaaS 厂商（ML monitoring / observability vendors）**：包括 Josh 自己的创业公司 **Gantry**，以及 **Aporia**、**Arize**、**Fiddler**、**Superwise**（图中左下六边形 `S` 标志）、**Arthur** 等。

![商业 ML 监控与可观测性厂商生态](slides/46_ml_monitoring_vendors.webp)

---

## 11. 重训练策略第 1 步：日志采集（Logging）——全量、剖析与采样

34:18 讲完监控与可观测性后，我们回到持续学习六步闭环，逐一拆解如何超越基线、升级每一个环节。

首先是 **第 1 步：日志采集（1. Logging）**——目标是把数据从模型搬运到一个可以分析的地方，核心问题是 **“应该记录哪些数据？（What data to log?）”**。

- **对绝大多数团队而言：直接全量记录（just log all of the data）**！因为存储非常便宜，有数据总比没数据好。
- **什么时候不能全量记录？**只有三种情况：
  1. **流量极大（Massive traffic volume）**：全量落盘成本太高；
  2. **数据隐私合规限制（Data privacy concerns）**：法律或协议不允许直接查看用户原始数据；
  3. **数据传输代价高昂（Expensive data transfer）**：例如部署在边缘设备（edge）上，网络带宽受限。

![日志采集阶段 什么时候全量记录以及何时受限](slides/47_logging_what_data_to_log.webp)

35:23 当无法全量记录时，有两种替代策略：

| 策略 | 做法（What is it?） | 优势（Advantages） | 适用场景（Use it for...） |
| --- | --- | --- | --- |
| **剖析（Profiling）** | 在边缘侧计算描述数据分布的**统计剖析（statistical profiles）**再回传 | • **数据安全**（不回传原始数据）<br>• **存储成本极低**<br>• **不会漏掉长尾分布里发生的事** | **安全/隐私高度敏感的应用**（Security-critical applications） |
| **采样（Sampling）** | 挑选部分原始数据点回传“老家”（send back "home"） | • **对推理算力几乎无影响**<br>• **拿到真实原始数据**，可用于深度排障与重训练 | **绝大多数其他应用**（Most applications） |

![无法全量记录时的两种策略 剖析与采样对比](slides/48_profiling_vs_sampling.webp)

36:24 **统计剖析（Statistical profiles）是如何工作的？**假设线上不断流入 “Cat” 和 “Dog” 两类样本：与其存下每一条原始记录，不如在边缘维护一个**直方图（histogram）**——每来一条 “Cat” 或 “Dog” 就把对应计数加 1（图中最终累计为 **7 条 "Cat"、7 条 "Dog"**）。计算机科学里有一类专门的紧凑数据结构叫做 **草图（Sketches）**，能用极小的内存空间高精度近似分位数、均值、准确率等大量统计量，非常值得延伸了解。

![统计剖析与直方图草图的工作原理示例](slides/49_statistical_profiles_example.webp)

---

## 12. 重训练策略第 2 步：数据策展（Data Curation）——从随机采样到主动学习与工业界实践

37:25 **第 2 步：数据策展（2. Curation）**——把来自生产的、潜在未标注的**“无限数据流”**，转化为一个有限的、经过信息丰富化（如打好标签）的**“候选数据蓄水池（finite reservoir）”**。核心问题是：**选哪些数据拿去标注/丰富化？**

### 12.1 三个层级的挑选策略（L1 → L2 → L3）

- **L1：直接随机采样（just sample randomly）**
  - 缺点：随着模型越来越好，大部分随机样本对提升模型毫无帮助；而且极易漏掉**稀有类别或长尾事件**（例如万分之一概率的罕见事件，随机采很可能一条都采不到）。
- **L2：分层采样（Stratified sampling）**
  - 做法：按指定比例从不同子群中采样（例如在不同类别间保持均衡，或在性别等需要防偏见的群体间保持均衡）。
- **L3：策展“有意思的”数据（curate "interesting" data）**，包含三大流派：
  1. **用户驱动策展（User-driven curation）**——即**反馈闭环（feedback loops）**；
  2. **手动策展（Manual curation）**——即**错误分析（error analysis）**；
  3. **自动策展（Automatic curation）**——即**主动学习（active learning）**。

![数据策展的三个层级策略 L1 随机采样 L2 分层采样 L3 精选高价值数据](slides/50_curation_strategies_l1_l2_l3.webp)

### 12.2 流派一：用户驱动策展（Feedback loops）

39:05 如果你的产品里已经建好了用户反馈闭环，这是**最简单、往往也最有效**的策展方式：专门挑出**用户对预测“不满意”的信号对应的数据**，例如：

- 用户流失了（User churned）；
- 用户提交了客服工单（User filed a support ticket）；
- 用户点了“踩”（User clicked "thumbs down"）；
- 用户手动改了模型给出的标签（User changed the label）；
- 用户接管了自动化系统（User "intervened" with automatic system，如接管自动驾驶）。

![通过用户反馈闭环进行数据策展](slides/51_user_driven_curation_feedback_loops.webp)

### 12.3 流派二：基于错误分析的手动策展（Manual curation via error analysis）

39:44 如果没有用户反馈、或者想进一步挖掘高价值样本，第二有效的是**手动错误分析**：查看模型的错题 → 推理总结失败模式（failure modes）→ 编写函数从海量数据流里捞出代表这些失败模式的更多样本。具体分两种手段：

1. **基于相似度的策展（Similarity-based curation）**：
   - 做法：挑出一条或几条出错样本（例如图中右下角夜间骑自行车横穿马路的行人），直接跑**最近邻相似度搜索（Nearest neighbors）**捞出长相最接近的样本；
   - 特点：**简单、快速**，得益于向量检索数据库的普及已在工业界广泛使用；非常适合**罕见但视觉/表层特征容易辨认的事件**（例如自动驾驶中“羊驼横穿马路”）。
2. **基于投影的策展（Projection-based curation）**：
   - 做法：专门**写一个启发式函数或训练一个专门的小模型**，精准识别这种失败模式（图中橙框），同时排除掉表面相似但不会出错的场景（图中蓝框）；
   - 特点：**需要领域知识**，开发成本更高，但擅长捕捉**更微妙、更深层的错误模式**（相似度搜索太粗糙，容易捞出表面像但其实不会让模型出错的样本）。

![基于错误分析的手动数据策展 相似度检索与投影检测对比](slides/52_manual_curation_error_analysis.webp)

### 12.4 流派三：基于主动学习的自动策展（Active learning）

42:01 第三种是让算法自动挑样本，即**主动学习（Active learning）**：面对海量无标签数据，判断**如果下一步拿去标注，哪些数据点最能提升模型性能**。核心机制是定义一个**采样/查询策略（sampling / query strategy）**，用**打分函数 $U(x)$** 对所有无标签样本排序，把得分最高的送去标注（参考 Lilian Weng 综述：https://lilianweng.github.io/posts/2022-02-20-active-learning/）。

![使用主动学习与打分函数自动策展数据](slides/53_automatic_curation_active_learning.webp)

42:31 五类经典打分函数速览：

1. **最不确定（Most uncertain）**：挑模型置信度最低 / 预测熵最高，或集成模型（ensemble）内部意见分歧最大的样本——**实践中见得最多，因为实现极简单且效果不错**；
2. **预测损失最高（Highest predicted loss）**：单独训练一个辅助模型预测无标签样本的 loss，挑预测 loss 最高的；
3. **与已标注数据差异最大（Most different from labels）**：训练一个判别器（如 GAN）区分“已标注”和“未标注”数据，挑最容易被认出来是未标注的样本；
4. **最具代表性（Most representative）**：挑出一小组点，使得整个数据集里没有任何点离这组已采样本太远；
5. **对训练影响最大（Big impact on training）**：挑预期梯度（expected gradient）最大、或在训练过程中模型预测“摇摆最剧烈”的样本。

![主动学习五类经典打分函数速览](slides/54_active_learning_scoring_functions.webp)

### 12.5 关键洞察：数据策展 ≈ 监控（data curation ~= monitoring）

43:38 细心的读者可能已经发现了——**数据策展与模型监控几乎完全一一对应**！它们本质上都在解决同一个问题：**找出模型表现不好、或我们对模型表现不确定的数据点**。

| 数据策展技术（Data curation technique） | 等价监控技术（Equivalent monitoring technique） | 实例（Example） |
| --- | --- | --- |
| **用户驱动策展（User-driven curation）** | **监控用户反馈指标（Monitoring user feedback metrics）** | 基于驾驶员接管事件同时做监控与策展 |
| **分层采样（Stratified sampling）** | **子群 / 队列分析（Subgroup / cohort analysis）** | 按年龄层监控性能，并策展数据以平衡各年龄段 |
| **基于投影的策展（Projection-based curation）** | **基于投影的监控（Projection-based monitoring）** | 写一个语言检测投影，对表现差的语种同时告警和策展 |
| **基于预测损失的主动学习** | **预测分布外性能（Predicted OOD performance）** | 训练一个损失预测器，同时用于告警和策展 |
| **基于不确定性的主动学习** | **将不确定性作为代理指标（Uncertainty as a proxy metric）** | 捕捉图像分类器的不确定度，同时监控和采样本 |

![数据策展与模型监控一一对应关系总表](slides/55_curation_equals_monitoring_table.webp)

### 12.6 工业界案例、工具与落地建议

44:40 **三家一线公司的真实数据策展实践**：

- **OpenAI（DALL·E 2 预训练安全缓解，https://openai.com/blog/dall-e-2-pre-training-mitigations/）**：在恶意输入检测任务上，用**主动学习（不确定性采样）减少误报（false-positives）**，用**手动策展（相似度搜索）减少漏报（false-negatives）**；
- **Tesla（Andrej Karpathy 在 ScaledML 2020 分享的 Data Engine，https://www.youtube.com/watch?v=hx7BXih7zx8）**：一方面靠**反馈闭环**（驾驶员接管），另一方面把**基于投影的边界案例检测器直接部署到真实车队（deployed on the fleet!）**——一旦工程师发现新 corner case，就写个检测器推到车上，既自动策展又决定哪些样本值得回传；
- **Cruise（Continuous Learning Machine）**：主要依托**反馈闭环**驱动持续学习机器。

![OpenAI Tesla 与 Cruise 的数据策展工业实践](slides/56_data_curation_in_practice.webp)

45:55 **数据策展工具**：计算机视觉领域有 **Scale Nucleus** 和 **Aquarium**（非常擅长最近邻相似度采样），**Gantry** 也在做面向更广泛应用的策展工具。

![数据策展工具 Scale Nucleus Aquarium 与 Gantry](slides/57_tools_for_data_curation.webp)

46:12 **数据策展落地建议**：

1. **随机采样是不错的起点**；但如果涉及防偏见或存在稀有类别，尽早换成**分层采样**；
2. **只要有反馈闭环，用户驱动策展是“闭眼必选（no-brainer）”**，早期提效最强；
3. 如果没有反馈闭环，**基于置信度/不确定性的主动学习**实现门槛低、性价比高；
4. **随着模型精度越来越高，找难样本会越来越费劲——手动看数据、做错误分析是不可避免的，应当拥抱它：“了解你的数据！（Know your data!）”**

![数据策展的四条实用落地建议](slides/58_data_curation_recommendations.webp)

---

## 13. 重训练策略第 3 步：重训练触发器（Retraining Triggers）与在线自适应

47:06 经过策展，我们手里已经有了一个带标签的候选数据蓄水池。接下来是 **第 3 步：重训练触发器（3. Retraining triggers）**——决定**什么时候触发模型重训练**。

Josh 再次强调：**从手动重训转向自动重训并非总是必须的**，但它可以**帮你省时间**并**带来更好的模型表现**。

![重训练触发器概述 何时需要自动化重训练](slides/59_retraining_triggers_intro.webp)

47:33 **什么时候该切到自动化重训练？**前提是**你已经能稳定复现重训练后的模型性能**，并且满足以下之一：
- 你打算转去做别的项目了（It's time to move on to other projects）；或者
- 你发现自己不得不**每月重训练超过约 1 次（more than ~1x / month）**。

![切换到自动化重训练的判断条件](slides/60_when_to_move_to_automated_retraining.webp)

47:52 **核心建议：保持简单，直接定期重训练（just retrain periodically）**，比如每周一次。

**关键问题：怎么选定重训练频率（例如 1 天一次还是 1 周一次）？**用数据算账：

1. **测量模型性能随时间的衰减曲线**；
2. **对比不同重训练周期下的性能曲线**（右图 `Comparing retraining performance`：红线 `More frequent` 每次重训后迅速拉回 ~0.90，蓝线 `Less frequent` 持续衰减到 ~0.50）；
3. **两条曲线之间的阴影面积 = 机会成本（Opportunity cost）**——也就是“因为没有更频繁重训而白白损失的模型性能”；
4. **画出不同重训练周期的机会成本散点图**（右下图 `Performance degrades after a day or so`，纵轴 `Opportunity cost over 1 month`）：可以看到从 `15 minutes`、`60 minutes`、`4 hours` 到 `1 day`，机会成本都维持在 **0.01~0.03** 的极低水平，但一拉长到 `1 week` 就猛增到 **0.15**、`1 month` 飙升到 **0.19**——这说明在这个例子里，**性能大概在一天后显著退化，每天重训一次就是性能衰减与重训练/运维评估成本之间的最佳平衡点**。

![定期重训练频率选择 通过衰减曲线与机会成本图权衡](slides/61_retrain_periodically_opportunity_cost.webp)

49:03 **给学术界的研究倡议（Request for research）**：目前每次都要手动做这套数据分析来拍脑袋选周期，但其实完全可以研究出一种自动化方法，综合**性能衰减速度（Performance decay）**、**业务对性能的敏感度（Sensitivity to performance）**、**运维成本（Operational costs）**和**重训练成本（Retraining costs）**，自动求解最优重训练策略。

![研究倡议 自动求解最优重训练触发策略](slides/62_request_for_research_triggers.webp)

49:26 **进阶方案：基于性能指标的触发器（retrain based on performance triggers）**——例如设定规则“一旦准确率低于 **90%** 就自动触发重训练”。

- **优点（Pros）**：能对计划之外的突发变化做出**更快响应**；**成本更优**（如果重训带不来提升就能直接跳过）。
- **缺点（Cons）**：需要非常完善的**埋点与度量基础设施**来保证触发理由可靠且新模型确实变好；目前**缺乏扎实的理论支撑**；最重要的是**大幅增加运维复杂度**——不再是“每天早上 8 点准时上线我可以盯着”，而是随时可能半夜触发自动训练和发布，整套系统都得扛住这种不可预测性。

![进阶触发方案 基于性能阈值的触发器优缺点对比](slides/63_performance_based_triggers.webp)

50:30 **再往前沿看：在线学习（Online learning）与在线自适应（Online adaptation）**：

- **在线学习（Online learning）**：每进来一条新数据就立刻更新模型权重。**实践中很少用**，因为极度复杂且极易出错。
- **实践中更常见的折中方案：在线自适应（Online adaptation）**——不是在线重训底层模型本身，而是**在线调整架在模型之上的“策略（Policies）”**：
  - 所谓**策略（Policy）**，就是把模型原始预测结果转化为用户最终所见内容的规则，例如**分类阈值（classification threshold）**、**集成模型权重（ensemble weights）**，或者流量路由到哪一版模型；
  - 用 **多臂老虎机（multi-arm bandits）** 等算法随新数据流入实时微调策略权重，就能在数据剧烈变化、底层模型来不及频繁重训时快速适应。

![在线学习与更实用的在线自适应策略调整](slides/64_online_learning_and_adaptation.webp)

---

## 14. 重训练策略第 4 步：数据集构建（Dataset Formation）——全量、滑窗、在线批选择与持续微调

51:43 触发器发出重训练信号后，进入 **第 4 步：数据集构建（4. Dataset formation）**——从候选数据蓄水池里，精确挑选本次训练要用的数据点。

总体决策树非常清晰：
- **在深度学习中，绝大多数时候直接用全部可用数据训练（train on all available data）**；
- 如果数据实在太多、全量训不动：
  - 若数据**时效性（recency）很重要**（分布变化快）→ 用**滑动窗口（sliding window）**；
  - 若数据**时效性不那么重要** → 用**采样或在线批选择（sampling or online batch selection）**；
- 更前沿但目前**尚不推荐**的做法：**持续微调（continual fine-tuning）**。

![数据集构建总览与四种方案选择指南](slides/65_dataset_formation_overview.webp)

### 14.1 方案 1：全量可用数据训练（Option 1: train on all available data）

52:28 把上次训练的旧数据集（Old data）与两次训练之间新策展出来的数据合并，形成新的全量训练集（New data）。两个工程要点：

1. **必须做好数据版本控制（version controlled）**（例如使用 **W&B** 或 **DVC**），精确记录每次训练加了什么数据；
2. **必须记录策展新增数据时所用的规则（curation "rules"）**——如果你不是均匀采样，后面做离线评估时必须知道采样偏差来自哪条规则，才能正确纠偏。

![数据集构建方案一 使用全部可用数据并做好版本与策展规则记录](slides/66_dataset_option1_all_data.webp)

### 14.2 方案 2：滑动窗口（Option 2: sliding window）

53:08 每次训练时只取截至当前的一段最近数据窗口；下次训练时把窗口向前滑动，纳入最新数据、丢弃最老数据（新旧数据集间有重叠）。两个要点：

1. **对比新旧数据集的统计分布差异**，这是抓出数据流水线新 bug 的绝佳手段；
2. **评估对比是个挑战**：因为新旧模型训练所用的数据不完全相同，比较两者时既要看**总体聚合指标（in aggregate）**，也要看它们在**交集数据（on the intersection）**上的表现。

![数据集构建方案二 滑动时间窗口及新旧统计对比](slides/67_dataset_option2_sliding_window.webp)

### 14.3 方案 3：在线批选择（Option 3: online batch selection）

53:58 如果数据太多训不完，但新数据并不比旧数据更有价值，目前最有前景的技术是 **在线批选择（online batch selection）**。

- 常规 SGD：在算力预算耗尽前，反复随机采样小批量（mini-batch）直接训练；
- **在线批选择**：在每一个训练步（training step）之前：
  1. 先采样一个**更大的候选批次（larger batch）**；
  2. 用一个 **标签感知选择函数（"label-aware selection function", LASF）** 为批次里的每个样本打分排序；
  3. 只挑出**得分最高的 top $n$ 个样本**真正做前向与反向传播。

屏幕重点推荐了牛津团队的代表作 ***Prioritized Training on Points that are learnable, Worth Learning, and Not Yet Learnt***（Sören Mindermann, Jan Brauner, Muhammed Razzak, Mrinank Sharma, Andreas Kirsch, Winnie Xu, Benedikt Höltgen, Aidan N. Gomez, Adrien Morisot, Sebastian Farquhar, Yarin Gal），提出了 **可约留出损失选择（Reducible Holdout Loss Selection, RHO-LOSS）**：

$$
\arg\max_{(x, y) \in B_t} \Big( \underbrace{L[y \mid x; \mathcal{D}_t]}_{\text{training loss}} - \underbrace{L[y \mid x; \mathcal{D}_{\text{ho}}]}_{\text{irreducible holdout loss (IL)}} \Big)
$$

右图（Figure 1，Clothing-1M 大规模网络抓取图像分类）显示，在 ResNet-50、MobileNet v2、DenseNet121、Inception v3、GoogleNet 多种架构上，**RHO-LOSS 相比均匀随机数据选择实现了高达 18 倍加速（`18x speedup`）**，且最终测试准确率更高（突破 71%，而均匀随机最高约 69%）。

![数据集构建方案三 在线批选择与 RHO-LOSS 18 倍加速论文](slides/68_dataset_option3_online_batch_selection.webp)

### 14.4 方案 4：持续微调（Option 4: continual fine-tuning）

54:53 与每次从头重训不同，**持续微调**是直接拿现有模型权重，只在新采样的数据上继续微调（Stateful 增量更新）。

- **巨大诱惑：极度省钱**！屏幕引用了 **Alex Egg** 的经典文章 ***Online Learning for Recommendations at Grubhub***，对比了 `(a) Stateless`（4 天滑动窗口 + 第 5 天留出测试）与 `(b) Stateful`（仅在新数据上按天增量微调，甚至可缩短到 10 分钟级）——**Grubhub 借此实现了 45 倍成本效益提升（45x more cost-effective）**。
- **致命风险：灾难性遗忘（model may "forget" what it learned before）**。因此除非你已经在**离线评估体系上投入了极深的基础设施**、确信能测出所有历史能力的退化，否则今天不建议轻易采用持续微调。

![数据集构建方案四 持续微调与 Grubhub 45 倍省钱案例](slides/69_dataset_option4_continual_finetuning.webp)

---

## 15. 重训练策略第 5 步：离线测试（Offline Testing）与动态评估集

55:34 模型重训完毕（并做完必要的超参搜索）后，得到一个候选新模型。进入 **第 5 步：离线测试（5. Offline testing）**——目标产出是一份可供团队签核的**对比报告（report）**，明确回答“新模型是否真的比旧模型更好”。

### 15.1 上线前对比报告应该包含什么？

56:00 把**当前候选模型**与**上一版线上模型**按四个维度全面对比：

1. **所有关心的指标（All metrics）**（如 Accuracy、Precision、Recall 等）；
2. **所有重要的数据切片（All important "slices" of data）**；
3. **所有已知的边界/错误案例（All "edge cases"）**；
4. **对策展引入的采样偏差进行校正（Adjusted to account for sampling bias）**。

![离线测试上线前对比的四个核心维度](slides/70_offline_testing_before_deployment.webp)

56:19 屏幕给出一份极其直观的**模型对比报告示例（A comparison report）**，绿色代表提升，浅红/深红代表退步：

| 数据集 / 切片（Datasets） | Accuracy | Precision | Recall |
| --- | --- | --- | --- |
| **Main validation set (adjusted for sampling)** | **0.94 (+0.01)** 🟢 | **0.91 (+0.00)** | **0.92 (+0.01)** 🟢 |
| *...User age（用户年龄）* | | | |
| 0-18 | **0.90 (-0.05)** 🔴 | **0.89 (+0.00)** | **0.89 (-0.06)** 🔴 |
| 18-35 | **0.93 (+0.01)** 🟢 | **0.90 (+0.00)** | **0.92 (+0.01)** 🟢 |
| 35-60 | **0.94 (+0.01)** 🟢 | **0.91 (+0.00)** | **0.93 (+0.02)** 🟢 |
| 60+ | **0.94 (+0.01)** 🟢 | **0.91 (+0.00)** | **0.91 (+0.01)** 🟢 |
| *...Account age（账号注册时长）* | | | |
| <1 week | **0.94 (+0.01)** 🟢 | **0.91 (+0.00)** | **0.92 (+0.01)** 🟢 |
| 1-4 weeks | **0.90 (-0.01)** 🔴 | **0.88 (+0.00)** | **0.90 (-0.01)** 🔴 |
| 4-12 weeks | **0.91 (+0.01)** 🟢 | **0.90 (+0.00)** | **0.91 (+0.01)** 🟢 |
| 12+ weeks | **0.93 (+0.01)** | **0.93 (+0.00)** | **0.90 (+0.00)** |
| *Error cases（专项错误用例集）* | | | |
| Copypasta（复制粘贴水贴） | **0.80 (+0.01)** 🟢 | **0.91 (+0.00)** | **0.85 (+0.00)** |
| Poor grammar（糟糕语法） | **0.83 (+0.01)** 🟢 | **0.91 (+0.02)** 🟢 | **0.82 (+0.01)** 🟢 |
| **Gen Z slang（Z 世代俚语）** | **0.72 (-0.09)** 🔴 | **0.74 (-0.08)** 🔴 | **0.71 (-0.10)** 🔴 |

看这张表就能瞬间体会切片评估的威力：**主验证集整体还涨了 +0.01，但如果一展开，立刻就会发现模型在 `0-18` 岁用户（Recall `-0.06`）和 `Gen Z slang`（Accuracy `-0.09`、Precision `-0.08`、Recall `-0.10`）上发生了严重退步！**如果只看全局平均分，这个隐患就会被直接放上线。

![离线测试模型对比报告完整示例表](slides/71_offline_testing_comparison_report.webp)

### 15.2 评估集也是动态的（Evaluation sets are dynamic）

57:14 在持续学习中，不仅训练集是动态的，**评估集同样必须动态演进**：每当你策展出新数据时，**既要把一部分加进训练集，也要留出一部分加进评估集**。

- 例如：改了采样策略 → 把新采的数据也分一部分进评估集，保证评估分布跟上变化；
- 例如：发现一个新边界案例 → 不要全塞进训练集，务必**留出一小批作为永久“单元测试（test case）”**放进离线评估套件。

由此引出两条重要推论：
1. **推论 1**：**必须像版本控制训练集一样，版本控制你的评估集（version control your evaluation sets）**；
2. **推论 2**：**如果数据演变极快，评估集里必须始终留出一块“最新鲜的数据”（most recent data，如过去一天或过去一小时）**，专门检验模型对最新分布的泛化能力。

![评估集也是动态的 两大推论与版本控制原则](slides/72_evaluation_sets_are_dynamic.webp)

### 15.3 进阶测试：期望测试（Expectation tests）

58:05 基础打牢后，非常值得引入**期望测试 / 行为测试（expectation tests / behavioral testing）**——构造**具有固定逻辑关系的样本对**，测试模型是否以可预测的方式泛化：

- 口播示例（情感分析）：如果句子 1 是 *"My brother is good"*，句子 2 把褒义词升级为 *"My brother is great"*，那么我们**期望模型对句子 2 的正向情感得分高于句子 1**。
- 屏幕展示了 NLP 与推荐系统领域的两篇里程碑论文：
  1. ***Beyond Accuracy: Behavioral Testing of NLP Models with CheckList***（Marco Tulio Ribeiro @ Microsoft Research, Tongshuang Wu & Carlos Guestrin @ Univ. of Washington, Sameer Singh @ UC Irvine）：通过 **MFT（Minimum Functionality Test）**、**INV（Invariance，如替换城市名 `Chicago -> Dallas` 预测应不变）**、**DIR（Directional，方向性期望测试）** 测出商用模型惊人的失败率——Vocabulary（MFT **15.0%**、INV **16.2%**、DIR **34.6%**）、NER（MFT **0.0%**、INV **20.8%**）、Negation（MFT 高达 **76.4%**！如 *"I can't say I recommend the food."* 被误判为 positive）；
  2. ***Beyond NDCG: behavioral testing of recommender systems with RecList***（Patrick John Chia & Jacopo Tagliabue @ Coveo, Federico Bianchi @ Bocconi Univ., Chloe He @ Stanford, Brian Ko @ KOSA AI）：如买电视推荐 HDMI 线合理，但买 HDMI 线反过来推荐电视就不合理（非对称期望）。

![进阶离线测试 基于 CheckList 与 RecList 的期望行为测试](slides/73_expectation_tests_checklist_reclist.webp)

### 15.4 再次印证：离线测试 ≈ 监控（testing ~= monitoring）

58:50 就像数据策展 ≈ 监控一样，**离线测试同样与在线监控高度同构**——两者都要跨重要数据子群和边界用例观察指标，应当尽量共享同一套切片与边界定义。

两者最大的摩擦点在于**可用指标不同**：
- **离线阶段**更有可能拥有**真实标签（labels）**（因为训练本来就需要标签）；
- **在线阶段**更有可能拥有**用户反馈（feedback）**。

因此 Josh 提出第二个**研究倡议（Request for research）**：**如何用离线指标（如准确率）去准确预测在线指标（如用户留存/参与度）**？

![离线测试与在线监控的同构性及指标鸿沟](slides/74_testing_equals_monitoring.webp)

---

## 16. 重训练策略第 6 步：在线测试（Online Testing）

59:47 候选模型通过离线测试后，进入 **第 6 步：在线测试（6. Online testing）**。上一讲（部署与上线）已详细讲过，本讲只做快速回顾——只要基础设施允许，应当遵循四步渐进发布：

1. **影子模式运行（Run in shadow mode）**：先接真实流量但不返回给用户，检验稳定性与延迟；
2. **运行 A/B 测试（Run an AB test）**：验证真实用户对新模型的反馈确实优于旧模型；
3. **灰度逐步放量（Roll out gradually）**：按比例慢慢切流，而非一把全切；
4. **发现问题立刻回滚（Roll back if you see issues during rollout）**：第一时间切回旧版再慢慢排查。

![在线测试四步标准流程 影子模式 AB 测试 灰度放量与回滚](slides/75_online_testing_recap.webp)

---

## 17. 串起全流程：一个具体的持续改进工作流（Emoji 故障实战）

60:22 前面我们不断发现：监控、策展、测试在底层共享着同一批核心原语（用户反馈、投影、子群切片、不确定性等）——因为**监控与持续学习本就是一枚硬币的两面**。最后，Josh 用一个完整的端到端案例，展示理想状态下的**持续改进工作流（continual improvement workflow）**是如何运转的。（注：这代表一种理想目标态，需要较强的基础设施支撑才能如此丝滑。）

### 17.1 前置条件：有一个集中存储并版本化“重训练策略”的地方

61:28 要让整套闭环丝滑运转，必须先能把**重训练策略的 6 大要素**统一存储并做版本管理：

1. **指标定义（Metric definitions）**：同时服务监控、可观测性与离线测试；
2. **性能阈值（Performance thresholds）**：服务监控告警与离线签核；
3. **投影定义（Projection definitions）**：同时服务监控与手动数据策展；
4. **关注的子群 / 队列（Subgroups / cohorts of interest）**：同时服务监控与离线测试切片；
5. **数据策展逻辑（Data curation logic）**：采样与筛选规则；
6. **数据集（Datasets）**：每次训练和评估具体使用的数据集版本。

![持续改进闭环的前置条件 统一存储与版本化重训练策略六要素](slides/76_store_and_version_strategy.webp)

### 17.2 端到端实战：一个 Emoji 导致反馈下跌的完整闭环

62:04 下图用**蓝色**表示**排障调查动作（Investigation）**，用**橙色**表示**对重训练策略的永久性改动（Changes to retraining strategy）**，完整走完一圈闭环：

1. 🔵 **告警触发**：监控发出告警——*“今天用户反馈指标下跌了！（Alert! User feedback declined today）”*；
2. 🔵 **可观测性下钻调查**：用可观测性工具做子群拆分并翻看原始数据，发现**问题主要集中在新用户（new users）身上**；
3. 🔵 **错误分析（Error analysis）**：仔细翻看新用户提交的文本样本，发现原本模型是按“人们写正式邮件”训练的，但**新用户提交的文本里夹杂了大量表情符号（emojis）**，把模型搞懵了；
   - 🟠 **策略改动 1**：把 **“新用户（new users）”正式定义为关注子群（cohort of interest）**，确保以后新用户表现再跌时能直接收到专属告警；
4. 🔵 **编写投影函数**：定义一个 **“表情符号检测投影（emoji detection projection）”**；
   - 🟠 **策略改动 2**：把这个投影**加入可观测性指标库**，以后任何排查都能随时一键对比“带 emoji vs 不带 emoji”的样本表现，无需重写；
5. 🔵 **回溯检索蓄水池**：用这个 emoji 投影去**搜索历史候选数据蓄水池（Search the reservoir for historical examples）**，捞出所有带 emoji 的历史样本；
   - 🟠 **策略改动 3**：切出一部分样本，**新增为永久的离线测试专项用例（Add a subset as a new test case）**，以后每次发版都必测 emoji 场景；
6. 🟠 **策略改动 4（策展并重训）**：把其余带 emoji 的样本策展标注后**加入训练集并触发重训练（Curate those examples, add to data, & retrain）**；
7. 🔵 **审阅新版模型对比报告**：拿到新的离线对比报告，此时报告里已经自动包含了刚新增的 **新用户子群** 和 **emoji 专项测试集**，确认全面达标；
8. 🟠 **部署上线（Deploy）**：将新模型发布到生产，完成一轮完整的持续改进闭环！

![完整的持续改进闭环流程图 蓝色排障调查与橙色策略演进交替推进](slides/77_continual_improvement_loop.webp)

---

## 18. 本讲核心总结（Take-aways）

63:53 Josh 用四点收尾整堂课：

1. **持续学习是一个复杂、高速演进、且目前仍未被充分理解的前沿领域**——如果你想紧跟生产级机器学习的最前沿，这是一个值得持续关注的方向；
2. **本讲把“重训练策略（retraining strategy）”拆解成了六个可管理的组成要素**：指标定义（Metric definitions）、关注子群（subgroups of interest）、投影定义（projection definitions）、性能阈值（performance thresholds）、数据策展逻辑（data curation logic），以及用于训练和评估的数据集（datasets for training / evaluation）；
3. **作为 ML 工程师，在第一个最小可行模型上线之后，你的核心工作就是利用监控与可观测性体系，不断迭代优化这套重训练策略本身**；
4. **和 ML 生命周期里的所有其他环节一样：从简单开始，随需求演进逐步增加复杂度（start simple, and add complexity as you go）**——早期手动重训完全没问题，等模型稳定、痛点显现后，再逐步引入自动化重训练与更智能的数据采样策展。

![第 6 讲核心总结 Continual Learning Take-aways](slides/78_continual_learning_takeaways.webp)

---

## 19. 工程经验

1. **把持续学习当成“系统”而非“一次性训练”**：真实世界的数据分布几乎从不静态，上线第一个模型只是起点；在早期做 Ad-hoc 手动重训完全合理，等你能稳定复现重训效果、且重训频率超过约每月 1 次或无人全职维护时，再引入自动化。
2. **先做“零后悔”的数据质量检查**：Google 15 年线上故障复盘表明，绝大多数 ML 线上事故（60+ 次）根因根本不是 ML 算法本身，而是 Schema 变更、权限丢失、表 join 失败等数据与工程问题。
3. **监控信号按价值排优先级，别迷信数据漂移告警**：优先千方百计拿**用户反馈**，其次哪怕每天拉队友开 30 分钟“标注派对”标 10~20 条线上样本监控**模型性能**，再其次用领域**代理指标**；**分布漂移**（以及高维投影漂移）应主要用于**排障而非告警**，因为模型本身对许多分布偏移具备鲁棒性（例如二维示例中 Wasserstein 距离高达 3.00 / 3.10，准确率仍从 0.98 仅微调到 0.97）。
4. **告警远离双样本 p-value 检验**：大样本下 KS-Test 等双样本检验会对极微小的无害波动给出极小 p-value 造成告警风暴；生产中最实用的是**固定规则**与**指定区间**，有强季节性时再引入**预测区间异常检测**。
5. **用“可观测性思维”保留原始数据并按子群切片**：永远不要只看全局平均准确率（总体 99% 可能掩盖核心大客户 50%，或主验证集 +0.01 掩盖 Gen Z 俚语暴跌 -0.09）。保留原始样本上下文以便随时下钻排障。
6. **日志能全量就全量**：存储便宜，有原始数据就能既排障又重训；实在受限于流量或带宽时，大多数应用选**采样（Sampling）**，只有强隐私/安全场景才在边缘做**统计剖析（Profiling / Sketches）**。
7. **数据策展遵循“反馈闭环 → 分层/置信度主动学习 → 人工错误分析”的演进路线**：有用户反馈闭环就直接做用户驱动策展；罕见但表层明显的问题用**向量相似度搜索**，隐蔽的深层失败模式用**领域投影函数**；模型越强，越逃不开亲自看数据（Know your data!）。
8. **用“机会成本曲线”科学定重训练周期**：先测性能随时间的衰减曲线，算出不同重训频率与高频重训之间的曲线夹角面积（机会成本），把性能损失和算力/人工评估成本放在同一张图上找拐点，比盲目上复杂的性能触发器或在线学习更稳妥。
9. **数据集构建优先全量，慎用持续微调**：深度学习绝大多数场景直接全量重训最稳；数据太大且重时效用滑动窗口，不重时效可试 RHO-LOSS 等在线批选择（Clothing-1M 可达 18 倍加速）；持续微调虽能极度省钱（Grubhub 省 45 倍），但灾难性遗忘风险极高，没有极成熟的离线评估套件不要轻易上。
10. **把每一次线上排障沉淀为策略资产**：修 bug 不能止步于“临时跑个 SQL 重训一把”，而要把新发现的子群、投影检测器、边界测试用例全部固化进版本化的重训练策略中，确保同一种坑永不踩第二次。

---

## 20. 数字核对与口播勘误

| 位置 | 屏幕 / 依据 | 口播或自动字幕常见误差 | 笔记采用 |
| --- | --- | --- | --- |
| 00:46 Josh Tobin 推文 | **May 8, 2021**；**81 Retweets**、**4 Quote Tweets**、**585 Likes**；原文为 `continual learning machine` | 口播说成 `continual learning system` | 正文两处表述均保留并对照屏幕原词 |
| 07:30 何时告别 Ad-hoc 重训练 | 幻灯片 #023 / #104 均写 **more than ~1x / month**（约每月超过 1 次） | 07:25 口播举例说成 `once a week or even more frequently` | 明确按屏幕写 **约每月 1 次（~1x / month）**，并括号说明口播举例 |
| 14:22 Shreya Shankar 推文 | **May 4, 2022**，**93 Likes**，`Some info > no info` | 口播补充了“每天 30 分钟、每人标 10~20 条”的 label party 经验 | 二者互补完整收录 |
| 15:42 通用代理指标 5 篇论文 | Garg et al. 图中 Source ImageNet **89.3%**、Target ImageNet-R OOD **37.1%**、Pred. **38.6%**；Schelter et al. 图中示例 **0.69**；MANDOLINE 图中 Source **91%**、Target **84%** | 口播未逐一念出图内数字 | 按屏幕完整抄录 |
| 17:24 Google *How ML Breaks* | 15 年故障复盘，横轴 MLness 0~4，0 分红柱约 60+ 次、4 分红柱约 24 次 | 口播概述为“多数故障与 ML 无关” | 按屏幕图表与结论准确记录 |
| 25:56 模型对分布偏移的鲁棒性 | 屏幕左图印有 **Val accuracy: 0.98**、**Prod accuracy: 0.97**、横轴 **Wasserstein distance = 3.00**、纵轴 **Wasserstein distance = 3.10** | 口播仅称“边缘分布距离很大、准确率几乎一样” | 按屏幕精确抄录四项数值 |
| 31:06 超越全局聚合指标 | 屏幕示例 **99%** aggregate vs **50%** for most important user | 自动字幕将 `model` 误听为 `mobs` | 修正为 **model** |
| 32:31 判断指标是否异常 | 屏幕 4 格示例：Specified range 为 `within 97% and 98%`；口播举准确率例子为 `90% and 95%`；自动字幕将 `a KS test` 误听为 `aks test` | 自动字幕听写误差 | 修正为 **KS-Test**，并同时记录屏幕与口播示例 |
| 34:07 开源 ML 监控工具 | 屏幕为 **Evidently AI** 与 **Why logs**（即 **WhyLogs**） | 自动字幕将 `WhyLogs` 误听为 `y logs` | 按标准专名写作 **WhyLogs** |
| 37:24 统计剖析示例 | 屏幕直方图柱顶印有 **7**（"Cat"）与 **7**（"Dog"） | 口播前段先以“3 条狗、2 条猫”起步演示累加 | 正文兼顾演示过程与最终柱顶数字 **7 / 7** |
| 44:50 工业界实践专名 | 屏幕为 **DALL·E 2**、**Tesla**（Andrej Karpathy）、**Cruise** | 自动字幕分别误听为 `dolly2`、`andre carpathi`、`cruz` | 全部按屏幕修正为 **DALL·E 2**、**Andrej Karpathy**、**Cruise** |
| 49:02 机会成本散点图 | 纵轴 `Opportunity cost over 1 month`，横轴 6 个周期点（15m / 60m / 4h / 1d / 1w / 1m）对应约 0.01 / 0.01 / 0.02 / 0.03 / 0.15 / 0.19 | 口播仅定性描述“在一天左右后性能明显退化” | 按屏幕图表精确补充各周期点读数 |
| 54:52 在线批选择 RHO-LOSS | 论文图表标注 **18x speedup**（Clothing-1M），公式 (3) 为训练损失减不可约留出损失 | 口播仅称“在大数据集上表现很好” | 按屏幕抄录 **18x speedup** 与完整公式 |
| 55:33 持续微调 Grubhub | 屏幕标注 **45x more for Grubhub**，作者 **Alex Egg** | 口播同步提及 `45x` | 屏幕与口播一致，均记录 **45x** |
| 57:13 离线对比报告表 | 主验证集、4 个年龄切片、4 个账号时长切片、3 个错误用例切片共 12 行 × 3 指标完整数值（含 `0-18` 退步 `-0.05/-0.06` 与 `Gen Z slang` 暴跌 `-0.09/-0.08/-0.10`） | 口播仅概括讲解结构 | 全部 12 行数值逐一抄录进 Markdown 表格 |
| 58:49 CheckList 行为测试 | 屏幕表格印有 Vocabulary（**15.0% / 16.2% / 34.6%**）、NER（**0.0% / 20.8%**）、Negation（**76.4%**）失败率 | 口播仅口头举了情感分析例子 | 按屏幕完整抄录表内失败率 |
