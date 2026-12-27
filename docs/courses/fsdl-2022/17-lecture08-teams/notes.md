# FSDL 2022 第 8 讲｜ML Teams and Project Management 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Josh Tobin** 这一讲的全部内容：为什么构建和管理机器学习产品比传统软件工程难得多；生产级 ML 团队中的**五大核心角色**（ML PM、MLOps / ML Platform、MLE、MLR、Data Scientist）的职责与技能矩阵，以及 **Task MLE vs Platform MLE** 的分化；如何避开“独角兽招聘陷阱”、科学地**招募、吸引与面试** ML 人才，以及求职者如何从零突围；ML 组织成熟度的**五级演进山峰**（从 Ad-Hoc 到 ML-First）及三大团队设计抉择；如何用**概率化项目规划（Probabilistic Project Planning）**、向上管理与 **Task / Platform ML PM** 管好 ML 项目；以及如何从零设计贴合 ML 特性的产品体验（管理预期、Human-in-the-loop 优雅降级、六类用户反馈闭环）。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、技能矩阵、组织架构图、项目规划图与产品交互示例截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 08: ML Teams and Project Management (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=a54xH6nT4Sw |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下**第 17** 集） |
| 时长 | **1:04:00**（3840 秒） |
| 主讲 | **Josh Tobin** |
| 频道 / 上传 | **The Full Stack**；课件封面与课程页标注 **September 26, 2022**，YouTube 上传日期 **2022-09-27** |
| 源视频分辨率 | **1920×1080**（16:9，30 fps）；笔记截图保留完整 1920×1080 画面，无裁切 |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-8-teams-and-pm |
| 官方课件 | https://drive.google.com/file/d/1o2x8ywivp555__AEbLLI28BsiQmHobOh/view?usp=sharing |
| 课程页署名 | 主讲 Josh Tobin；笔记整理 James Le、Vishnu Rachakonda |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 0:00:00 | Why managing ML products is hard |
| 0:02:52 | Roles in ML teams: MLEs, MLRs, DSs |
| 0:10:01 | Hiring and getting hired in ML |
| 0:25:56 | Organizational archetypes: from ad hoc ML to ML-first |
| 0:33:34 | Building ML teams |
| 0:36:31 | Managing ML teams and products |
| 0:39:12 | How to manage ML projects better |
| 0:42:54 | "Managing up" in ML |
| 0:45:12 | ML PMs are well-positioned to educate the org |
| 0:47:57 | What is the "Agile for ML"? |
| 0:49:34 | Best practices for ML product design |
| 1:02:30 | Summary |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（原始英文识别轨）。专名、数字、列表、引用与图表数据均以**屏幕为准**；自动字幕的听写误差及个别口播与幻灯片图表差异见文末「数字核对与口播勘误」。字幕从 00:00 连续覆盖到 63:59 结尾句，全片无缺口；本讲为 Josh Tobin 单人录播讲授，无现场观众问答环节。

**画面说明**：源视频为标准 16:9（1920×1080）全屏幻灯片，讲者圆形摄像头位于**右下角**，所有截图均完整保留原画面与讲者镜头，不做任何裁切。少数页面右下角末尾几个字母被讲者摄像头轻微遮挡，正文已结合口播完整补全。

---

## 目录

1. [为什么管理 ML 产品如此困难与本讲概览](#1-为什么管理-ml-产品如此困难与本讲概览)
2. [ML 团队中的核心角色与技能矩阵](#2-ml-团队中的核心角色与技能矩阵)
3. [ML 招聘与求职指南](#3-ml-招聘与求职指南)
4. [ML 组织架构的五级演进山峰](#4-ml-组织架构的五级演进山峰)
5. [搭建 ML 团队的三大核心设计抉择](#5-搭建-ml-团队的三大核心设计抉择)
6. [管理 ML 团队与产品：挑战与破局之道](#6-管理-ml-团队与产品挑战与破局之道)
7. [向上管理、ML PM 的组织布道与“ML 界的敏捷开发”](#7-向上管理ml-pm-的组织布道与ml-界的敏捷开发)
8. [ML 产品设计最佳实践：弥合用户预期与现实的鸿沟](#8-ml-产品设计最佳实践弥合用户预期与现实的鸿沟)
9. [全讲总结（Conclusion）](#9-全讲总结conclusion)
10. [工程经验](#10-工程经验)
11. [数字核对与口播勘误](#11-数字核对与口播勘误)

---

## 1. 为什么管理 ML 产品如此困难与本讲概览

00:00 往周课程聚焦于构建机器学习产品的具体技术细节，而本讲转向同样决定成败的**组织、团队与产品管理**问题——如何在一个跨学科团队中协同把 ML 驱动的产品真正做出来。

![FSDL 2022 第 8 讲封面 ML products and orgs 主讲 Josh Tobin](slides/01_title_ml_products_orgs.webp)

### 1.1 叠加在传统软件之上的双重复杂度

00:20 **做好任何一款软件产品本来就很难**（Building any product is hard...）：

- **招聘优秀人才**（Hiring great people）；
- **管理并培养这些人才**，激发他们的最大潜能（Managing and developing those people）；
- **管理团队产出并确保大家合力方向一致**（Managing your team's output and making sure your vectors are aligned）；
- **做出合理的长期技术选型并管控技术债**（Making good long-term technical choices & managing technical debt）；
- **管理来自管理层的预期**，而不仅仅是管理团队内部（Managing expectations from leadership）；
- **与各利益相关方定义、对齐需求并持续同步进展**（Defining and communicating requirements with stakeholders）。

01:03 **而机器学习（ML）在此基础上又叠加了六层额外复杂度**（... And ML adds complexity）：

1. **ML 人才昂贵且稀缺**（ML talent is expensive and scarce）；
2. **ML 团队由高度跨学科的多元角色构成**，并非单一工种，管理协同难度显著上升（ML teams have a diverse set of roles）；
3. **项目时间线模糊且充满高度不确定性**（Projects have unclear timelines and high uncertainty）；
4. **领域演进极快，且 ML 堪称“高息信用卡式的技术债”**（The field is moving fast and ML is the "high-interest credit card of technical debt"），长期技术决策与控债极其困难；
5. **公司管理层往往并不真正理解 ML**（Leadership often doesn't understand ML），不清楚 ML 与传统软件的本质差异；
6. **ML 产品的失效方式让外行极难理解**（ML products fail in ways that are hard for laypeople to understand），导致很难让非技术利益相关方建立合理预期。

![为什么构建 ML 产品如此困难 传统产品挑战与 ML 额外复杂度对照](slides/02_building_ml_products.webp)

### 1.2 本讲五大模块总览

02:20 本讲围绕以下五大模块展开：

1. **Roles（角色）**：ML 相关岗位及其所需技能；
2. **Hiring（招聘与求职）**：如何招聘 ML 工程师，以及求职者如何拿到 ML 岗位；
3. **Orgs（组织架构）**：ML 团队如何搭建、如何嵌入公司整体组织；
4. **Managing（团队与项目管理）**：如何管理 ML 团队与 ML 产品；
5. **Design（产品设计）**：ML 产品的专属设计原则与交互考量。

![本讲五大模块总览 Roles Hiring Orgs Managing Design](slides/03_module_overview.webp)

---

## 2. ML 团队中的核心角色与技能矩阵

### 2.1 五类最常见的 ML 岗位

02:52 在生产级 ML 产品的构建过程中，最常见的五类角色为：

- **ML Product Manager（ML 产品经理）**
- **MLOps / ML Platform / ML Infra（ML 运维 / 平台 / 基础设施工程师）**
- **ML Engineer（机器学习工程师，MLE）**
- **ML Researcher / ML Scientist（机器学习研究员 / 科学家，MLR）**
- **Data Scientist（数据科学家，DS）**

核心问题是：**它们之间到底有什么区别？**

![最常见的五类 ML 角色清单](slides/04_most_common_ml_roles.webp)

### 2.2 按角色拆解职责、交付物与常用工具

03:16 Josh 通过一张完整的对照表，拆解了五个岗位在构建 ML 产品中的具体分工：

| 角色（Role） | 核心职责（Job Function） | 核心交付物（Work product） | 常用工具（Commonly used tools） |
| --- | --- | --- | --- |
| **ML product manager** | 与 ML 团队、业务方、终端用户、数据所有者协作，完成项目优先级排序与落地执行 | 设计文档（Design docs）、线框图（wireframes）、工作计划（work plans） | Jira、Notion 等 |
| **MLOps / ML platform** | 构建基础设施与共享工具，使模型更易于部署、更具可扩展性，减轻一线建模人员负担 | ML 基础设施（ML infrastructure） | AWS、Kafka、各类 ML 工具厂商（ML tooling vendors）等 |
| **ML engineer** | **训练、部署并持续维护**预测模型（不只是训完就甩给别人，还要负责上线与线上运维） | **运行在生产环境真实数据上的预测系统**（Prediction system running on real data in production） | TensorFlow、Docker |
| **ML researcher** | 训练预测模型，通常是**前瞻性或非生产关键型（forward looking or not production-critical）**的原型验证，职责通常止步于模型训练完成 | 训练好的预测模型及描述该模型（用法与复现方式）的报告/代码库（Prediction model & report describing it） | TensorFlow、PyTorch、Jupyter |
| **Data scientist** | **宽泛的统称（Blanket term）**，在不同公司可指代上述任意角色；在部分组织中特指用数据分析回答业务问题的独立职能（此时 ML 工作由专门的 ML 团队负责） | 预测模型或分析报告（Prediction model or report） | SQL、Excel、Jupyter、Pandas、SKLearn、TensorFlow |

> **关键区分**：MLR 的交付物往往只需“**跑通一次（work once）**”以证明某条技术路线可行，随后移交其他团队工程化；而 MLE 是“全栈兜底角色”，既要懂训练，也要懂用 Docker 等工具打包并在生产环境真实数据上长期维护运行。

![按角色拆解职责、交付物与常用工具对照表](slides/05_job_function_breakdown.webp)

### 2.3 五大角色的技能二维气泡图

06:17 为了更直观地展示各角色的能力画像，Josh 用一张三维信息图（横轴 **Machine learning 技能**，纵轴 **Software engineering 技能**，**气泡大小 = 沟通与技术写作能力要求**）逐一点评：

1. **MLOps / ML Platform（高 SWE、低 ML、小气泡）**：
   - **本质上是一个软件工程岗位**（Primarily a software engineering role）。
   - 常见来源：传统的软件工程或数据工程招聘管道、公司内部从数据工程转岗，或**原本负责单个模型的一线 MLE 因受够了缺乏工具链而主动转型做平台**。

![技能矩阵 MLOps 定位与来源说明](slides/06_skills_matrix_mlops.webp)

2. **ML Engineer（较高 SWE、中高 ML、小气泡）**：
   - **ML 技能与软件工程技能的稀缺组合**（Rare mix of ML skills and SWE skills）。
   - 两条典型成长路径：**大量自学 ML 的软件工程师**，或**理工科 PhD 毕业后先去做传统 SWE、再把两种技能融合起来的人**。

![技能矩阵 ML Engineer 定位与成长路径](slides/07_skills_matrix_mle.webp)

3. **ML Researcher（高 ML、中低 SWE、中等气泡）**：
   - **纯粹的 ML 专家**（ML experts）。
   - 这是五个岗位中**唯一仍普遍看重研究生学历（CS 或统计学 MS/PhD）**的岗位；另一条常见路径是**工业界研究项目（industrial fellowship program，如 Google Brain Residency）**，专门培养无 PhD 者的研究能力。因为需要写论文和报告，技术写作气泡大于 MLE/MLOps。

![技能矩阵 ML Researcher 定位与背景要求](slides/08_skills_matrix_mlr.webp)

4. **Data Scientist（中等 ML、中低 SWE、较大气泡）**：
   - 由于定义宽泛，**背景跨度极大，从纯本科学历（如数据科学专业）到转行工业界的理科 PhD 都有**（Wide range of backgrounds from undergrad-only to science PhD）。需要频繁向业务方解读结论，因此沟通气泡较大。

![技能矩阵 Data Scientist 定位与背景跨度](slides/09_skills_matrix_ds.webp)

5. **ML PM（低 SWE、中低 ML、最大气泡）**：
   - **沟通与写作要求最高**（气泡最大）。
   - 通常是**深度理解 ML 开发流程与思维方式的传统产品经理**，或者是**由 DS / MLE 转岗而来的产品经理**（因懂技术而在管理 ML 项目时极为高效）。

![技能矩阵 ML PM 定位与背景来源](slides/10_skills_matrix_mlpm.webp)

### 2.4 两种 ML 工程师：Task MLE vs Platform MLE

08:55 Josh 引用了 **Shreya Shankar** 的博文（`https://www.shreya-shankar.com/phd-year-one/`），进一步区分了行业里常被混称的**两种 MLE**：

- **Task MLEs（任务型机器学习工程师）**：**负责维护一条或少数几条具体的 ML 流水线**，日复一日地保障模型健康、高频迭代更新并兜底各类线上故障。这一岗位往往**负担极重（very overburdened）**，因为既要训模型、又要部署、还要排查为什么坏了。
- **Platform MLEs（平台型机器学习工程师）**：跨团队工作，**帮助 Task MLE 自动化那些繁琐重复的工作**——也就是本课程体系中所说的 **ML Platform / MLOps 工程师**，但在很多公司对外依然挂着 ML Engineer 的头衔。

![两种机器学习工程师 Task MLEs 与 Platform MLEs 的区分](slides/11_two_kinds_of_mles.webp)

---

## 3. ML 招聘与求职指南

10:01 本章从**招聘方**与**求职方**双重视角，拆解四大主题：**AI 人才缺口（The AI Talent Gap）**、**寻才（Sourcing）**、**面试（Interviewing）**与**求职（Finding a job）**。

![ML 招聘与求职章节大纲](slides/12_hiring_outline.webp)

### 3.1 四年过去，AI 人才缺口依然存在，但性质变了

10:29 四年前（2018 年）FSDL 刚开课时，Bloomberg 报道称企业对 AI 人才的争夺已把原本沉闷的学术会议变成了招聘方的疯狂“相亲市场（frenzied meet markets）”，顶尖研究员年薪被推高至七位数（seven-figures）。到了 2022 年，类似新闻每隔几个月仍在出现（如 *Eye on A.I.* 2022 年 4 月 26 日 Jonathan Vanian 所写 *Here's one way to deal with the A.I. talent shortage*，以及 *Forbes* 2022 年 2 月 17 日 Sameer Maskey 所写 *Steps Enterprises Can Take To Build A Dependable AI Talent Pool*）。

10:55 但 Josh 的一线观察是：**如今的人才缺口已不再像四年前那样成为绝对卡点**——经过四年积累，大批工程师转行进入 ML，且如今多数计算机本科毕业生在校都修过至少一两门 ML 课程。**当下真正的稀缺缺口，在于既懂底层技术、又有真实生产部署经验（见过模型在生产中如何失败、知道如何让它稳定跑起来）的人**。

![四年过去 AI 人才缺口依然存在 2022 年与 2018 年媒体报道对照](slides/13_ai_talent_gap.webp)

### 3.2 招聘重点：PM / MLOps 看生产交互经验，本节聚焦 MLE / MLR

11:41 如果你要招 **ML PM** 或 **ML Platform / MLOps**：核心考察的仍是其底层本职技能（产品管理、数据工程或平台工程），但**拥有与生产级 ML 团队协作的实战经验至关重要**（Experience working with production ML systems is key）。Josh 见过一个高频踩坑：**纯软件背景出身的平台工程师往往无法真正理解“用户”（即一线 Task MLE）的痛点与需求，做出来的工具根本解决不了实际问题**。

![招聘 ML PM 与 MLOps 的核心要点 生产级 ML 系统协作经验是关键](slides/14_hiring_roles_pm_mlops.webp)

接下来本节重点聚焦 **ML Engineer** 与 **ML Researcher / ML Scientist** 这两类核心技术岗位的招聘。

![本节招聘重点聚焦 ML Engineer 与 ML Researcher](slides/15_hiring_roles_focus.webp)

### 3.3 招聘 MLE 的错误示范：寻找“独角兽（Unicorn MLE）”

12:28 很多公司写出的 MLE 职位描述（JD）是典型的反面教材——试图招一个无所不能的“独角兽”：

- **职责（Duties）**：紧跟 SOTA 前沿；从零复现新模型；深厚数学功底并能发明新模型；为 ML 团队开发工具与基础设施；搭建数据流水线；将模型部署上线并做生产监控。
- **要求（Requirements）**：PhD 学位；至少 4 年 TensorFlow 经验；至少 4 年软件工程师经验；顶会（如 NeurIPS）发表论文；具备大规模分布式系统搭建经验。

**问题在于：同时满足这些条件的人在市场上几乎不存在**。

![招聘 MLE 的错误示范 独角兽机器学习工程师 JD](slides/16_hire_mles_wrong_way.webp)

### 3.4 招聘 MLE 的正确姿势

13:38 破局之道是**极度明确你真正需要什么**，具体有三条务实策略：

1. **优先按软件工程能力招聘，再内部培养 ML 能力**（Hire for software engineering skills, interest in ML, and desire to learn. Train to do ML）：只要对方具备扎实的工程功底、懂 ML 基础且有强烈学习意愿，在岗学 ML 远比反过来容易；
2. **放宽资历要求，多招初级人才（Go more junior）**：如今绝大多数 CS 本科毕业生都自带 ML 课程与理论基础，已经具备同时成长为优秀 SWE 与 MLE 的种子；
3. **精准界定当前岗位的真实需求（Be more specific about what you need）**：并非每个 MLE 都要懂 DevOps，也并非每个 MLE 都要从零手写最新论文；大多数业务岗位真正需要的是**拿成熟的现成模型或稳健框架完成训练并可靠部署到生产环境**——围绕真实刚需招人，砍掉华而不实的愿望清单。

![招聘 MLE 的正确姿势 三大务实策略](slides/17_hire_mles_right_way.webp)

### 3.5 如何招聘 ML 研究员（MLRs）

15:06 招聘研究员时，Josh 给出五条核心建议：

1. **看论文质量而非数量（Look for quality of publications, not quantity）**：考察想法的原创性与执行质量。与其招发了 20 篇“挤牙膏式微调 SOTA”论文的人，不如招只有 1~2 篇极具创造力、结果扎实或高度贴合你所在领域论文的人（前提是团队内得有人具备识货的学术判断力）；
2. **寻找具备“独立问题品味”的研究员（Look for researchers with an eye for working on important problems）**：学术界激励机制容易让人盲目追热点（大家发 RL 就发 RL，大家发生成模型就做微改进），但进入公司后没人会告诉你今年该追什么热点，必须能独立判断什么问题真正重要；
3. **优先关注有学术界之外经历的候选人（Look for researchers with experience outside of academia）**：虽然非必需，但是判断其能否立足现实问题的良好代理信号；
4. **考虑从相邻硬核学科跨界挖人（Consider hiring talented people from adjacent fields: physics, statistics, math）**：OpenAI 曾大量从物理、统计、数学领域招揽顶尖聪明人再内部培养 ML，效果极佳——**前提是团队里已有资深研究员能带教，绝不要拿零 ML 经验者当公司第一位研究员**；
5. **破除 PhD 唯学历论（Consider hiring people without PhDs）**：如今很多优秀本硕生、Google / Facebook / OpenAI 等工业界 Fellowship 项目毕业生，以及深度自学者都已熟练掌握科研基本功。

![如何招聘 ML 研究员 五大筛选原则](slides/18_hire_mlrs.webp)

### 3.6 如何主动寻才（Sourcing）与吸引人才（Attracting）

17:29 **四大寻才渠道**：
1. 常规渠道：LinkedIn、猎头、校招等；
2. **紧盯 arXiv 新论文与顶会，重点标记你欣赏论文的“第一作者（first authors）”**：一作往往是干最多实活的人，且处于职业早期、更容易被招募；
3. **关注热门论文的高质量开源复现者（good reimplementations）**：如果一篇顶会热文发出不到一周，有人写出了代码整洁且复现出核心指标的实现，作者大概率非常厉害，值得直接联系；
4. **亲赴顶级 ML 学术会议（NeurIPS、ICLR、ICML）**现场交流，或在互联网上直接精准触达。

![寻找 MLE 与 MLR 候选人的四大渠道](slides/19_find_candidates.webp)

18:44 在人才稀缺的买方市场里，光找到人不够，还必须知道**ML 从业者真正看重什么**，并针对性打造雇主吸引力：

| ML 从业者想要什么（What practitioners want） | 公司如何脱颖而出（How to make your company stand out） |
| --- | --- |
| **使用前沿工具与技术**（Work with cutting edge tools & techniques） | 做具有一定研究导向的项目并**对外公开宣传**（含开源库）；**舍得为团队投资工具链**并鼓励尝试新工具 |
| **在激动人心的领域增长技能与知识**（Build skills / knowledge in an exciting field） | 打造**学习型团队文化**：论文精读会（reading groups）、学习日（learning days，如 OpenAI 早期曾每周留出一天专供学习新东西）、职业发展预算与参会预算（对招 junior/SWE 转 ML 尤其有吸引力） |
| **与顶尖牛人共事**（Work with excellent people） | 招揽高影响力标杆人物以“以才引才”；若暂无大牛，则**大力扶持现有骨干写技术博客、发论文**，帮他们建立行业声望 |
| **接触独特有趣的数据集**（Work on interesting datasets） | ML 人的施展空间极大受限于数据——在招聘材料里**重点兜售公司独一无二的数据资产**（如某法律或医疗细分领域的最全数据集） |
| **做真正有意义的事**（Do work that matters） | 讲清公司使命与 ML 能带来的实质影响，让团队做**当下就能产生可见影响力（tangible impact today）**的项目 |

![如何吸引 MLR 与 MLE 候选人 从业者诉求与雇主策略对照表](slides/20_attract_candidates.webp)

### 3.7 ML 面试考什么、怎么考

21:14 **核心面试哲学**（避免掉入独角兽陷阱）：
- **为长板而招（Hire for strengths）**
- **其余维度达最低及格线即可（Meet a minimum bar for everything else）**

![ML 面试核心原则 为长板而招 其余达底线即可](slides/21_what_to_test_principle.webp)

21:27 具体落地时，分两步验证：
1. **验证核心长板假设（Validate your hypotheses of candidate's strengths）**：
   - **研究员（Researchers）**：确认他们能否对新 ML 问题进行**创造性思考**，深度追问其过往项目中的思考是否周密；
   - **工程师（Engineers / MLEs）**：确认他们首先是**极其扎实的通用软件工程师（great generalist SWEs）**。
2. **确保短板跨过最低门槛（Make sure candidates meet a minimum bar on weaker areas）**：
   - **研究员**：必须考察基础软件工程知识与写出**像样、可协作代码**的能力（未必需要顶级生产级代码，但在工业界别人必须能看懂并复用他们的代码，这是很多读博期间没练过的技能）；
   - **软件工程师**：必须考察基础 ML 知识——核心是验证对方是否真的有热情并主动投入时间打好了基础，这是其入职后能否快速成长的重要风向标。

![ML 面试具体考察要点 长板验证与短板底线](slides/22_what_to_test_details.webp)

22:28 **ML 面试的九种常见考核形式**（整体不如传统 SWE 面试标准化）：
- 背景与文化匹配（Background & culture fit）
- 白板写码（Whiteboard coding，类似 SWE 面试）
- 结对编程（Pair coding，类似 SWE 面试）
- **结对调试（Pair debugging，通常是 ML 专属代码）**：面试官与候选人一起跑一段有 bug 的 ML 代码并定位修复——因为在 ML 中大家花在找 bug 上的时间最多
- 数学谜题（Math puzzles，例如线性代数相关）
- 居家实战项目（Take-home ML project）
- **应用 ML 系统设计（Applied ML）**：给出具体业务场景，请候选人讲清高层解法、算法选型与配套系统架构
- **过往 ML 项目深挖（Previous ML projects）**：追问试过什么、什么有效、什么失效、个人真实角色以及是否充分思考过替代方案
- ML 理论基础（ML theory，如偏差-方差权衡、过拟合、欠拟合、特定算法原理）

> **推荐免费参考书**：**Chip Huyen** 编写的 ***Introduction to Machine Learning Interviews Book***（`https://huyenchip.com/ml-interviews-book/`）。

![ML 面试的九种常见考核形式与 Chip Huyen 免费面试指南](slides/23_what_happens_in_interview.webp)

### 3.8 求职者视角：去哪找工作、如何脱颖而出

24:15 **三大求职渠道**：
1. 常规渠道：LinkedIn、猎头、校招；
2. **ML 顶会（NeurIPS、ICLR、ICML）**：直接去展位（booths）找招聘团队聊天；
3. **直接海投官网（Apply directly）**：虽然传统岗位常说直接投递石沉大海，但别忘了 **ML 存在人才缺口**，直接申请往往比想象中有效得多。

![寻找 ML 工作的三大渠道](slides/24_where_to_look_for_job.webp)

24:39 **求职简历的五级竞争力阶梯（由低到高，越往下越具杀伤力 / More impressive）**：

1. **展现对 ML 的兴趣**：参加会议、修读网课（入门敲门砖）；
2. **展示扎实的软件工程能力**：例如在知名科技公司做过软件开发（很多 ML 团队看重工程胜过纯 ML）；
3. **展现广博的 ML 知识面**：撰写高质量技术博客，系统综述某个研究方向，或用清晰有创意的方式讲透一个算法；
4. **证明你能把 ML 项目真正做完上线**：如果目前还没全职做 ML，最好的方式是做 **Side Projects**——可以是自己的创意、论文复现，或本课程的结课项目；
5. **证明你在 ML 上具备独立创造性思维**（简历登顶加分项，非入行必需）：例如**赢得 Kaggle 竞赛**或**发表学术论文**。

![求职 ML 岗位的五级竞争力阶梯](slides/25_how_to_stand_out.webp)

---

## 4. ML 组织架构的五级演进山峰

25:56 由于 ML 工程化仍处于早期，业界对“如何搭建 ML 团队”**尚未形成统一共识**。Josh 提出了一套按**组织成熟度**从低到高攀登的“**ML 组织山峰（The ML Organization Mountain）**”分类法，帮助判断不同阶段的最佳实践与利弊。

![ML 组织架构核心前提 尚无统一共识 按成熟度分类](slides/26_org_lessons_learned.webp)

### 第一级：初创 / 临时零散型（Nascent / Ad-Hoc ML）

26:32
- **组织形态**：没人专门做 ML，或仅由数据分析团队/某个产品团队临时顺手做一点；内部几乎没有 ML 专业积累。
- **典型企业**：绝大多数中小企业，以及数字化程度较低的大型传统企业（教育、物流等）。
- **优势**：遍地都是**唾手可得的低垂果实（low-hanging fruit）**，稍微用点 ML 就能出效果。
- **劣势**：项目缺乏支持与基础设施，很难招到并留住优秀 ML 人才，管理层往往也尚未认可 ML 价值。

![ML 组织架构第一级 Nascent Ad-Hoc ML](slides/27_org_archetype_1_nascent.webp)

### 第二级：ML 研发部门型（ML R&D）

27:24
- **组织形态**：把 ML 集中放在公司的研发（R&D）部门，通常招聘研究员或 PhD 做内部原型或对外发论文。
- **典型企业**：大型油气、制造、电信企业（几年前尤为常见，部分正逐步向更高级演进）。
- **优势**：能招到有经验的研究员（或对纯业务落地压力小），可以专注**长期战略目标与大突破（big wins）**。
- **劣势**：由于与业务线隔离成孤岛，**极难拿到生产数据**（业务方没动力配合供数）；更致命的是**很少能真正转化为实际商业价值**，导致公司长期只给小预算、团队永远陷在“投入少→没产出→更不敢加码”的死循环。

![ML 组织架构第二级 ML R and D](slides/28_org_archetype_2_rd.webp)

### 第三级：业务/产品线嵌入式（ML embedded into business / product teams）

29:02
- **组织形态**：部分产品团队或业务单元在软件/分析人员旁边直接配备几名 ML 人才，**汇报给该产品线的工程主管或技术负责人**。
- **典型企业**：软件/科技公司、金融服务公司。
- **优势**：**ML 改进极易直接转化为商业价值**；模型人员与产品团队坐在一起，**从想法到产品落地的反馈闭环极短**。
- **劣势**：分散的团队很难吸引和培养顶尖 ML 人才（牛人想和牛人一起工作）；缺乏直通高层的中心团队，**数据与算力资源获取滞后**；**ML 的高风险迭代节奏常与传统软件工程排期产生冲突**（工程团队嫌 ML 交付慢或无法承诺确定排期）；长期项目极难立项。

![ML 组织架构第三级 ML embedded into business product teams](slides/29_org_archetype_3_embedded.webp)

### 第四级：独立 ML 职能部门（Independent ML Function）

30:56
- **组织形态**：成立独立的 ML 事业部，**直接向高层（通常是 CEO 或 CTO）汇报**（这是与被边缘化的 ML R&D 的本质区别，代表公司真正下重注）；开始出现 **ML PM** 协同 MLR、MLE 与内部客户把 ML 做到产品里；团队有时也会发表长期研究。
- **典型企业**：大型金融服务企业等。
- **优势**：**人才密度高**，便于招募和内部培养顶尖从业者；高层背书能够**强势调动全公司的数据与算力资源**；集中化使得公司值得持续投资工具链、工程实践与 ML 文化。
- **劣势**：**模型向业务线移交（handoffs）阻力大**——业务用户必须被说服认可并接受使用培训；**跨部门反馈周期可能变慢**。

![ML 组织架构第四级 Independent ML Function](slides/30_org_archetype_4_independent.webp)

### 第五级：ML 优先型组织（ML-First Organizations）

32:20 处于山峰顶端、也是所有立志做好 ML 的企业的终极目标态：
- **组织形态**：**自上而下获得 CEO 坚定支持**；既有中心化的 ML 部门攻克最难的长期项目并建设统一数据/算力基建，**同时每条业务线内都具备 ML 专业力量**，专注快速见效（quick wins）并与中心团队紧密联动。
- **典型企业**：大型科技巨头（如 Google、Facebook）、以 ML 为核心基因创立的创业公司（以及近四五年持续深耕 ML 的进阶科技公司）。
- **优势**：**最佳的数据可达性**（数据思维渗透全公司）；**招聘最容易**（能提供最硬核的问题）；**部署落地最顺畅**（因为产品团队本身就懂 ML）。
- **劣势**：**落地门槛极高**，对于非天生 ML-First 的公司而言，招齐足够多顶尖人才并把 ML 思维植入全员文化既昂贵又漫长。

![ML 组织架构第五级 ML-First Organizations](slides/31_org_archetype_5_ml_first.webp)

---

## 5. 搭建 ML 团队的三大核心设计抉择

33:34 无论公司处于哪一级，搭建 ML 团队时都必须明确回答三个核心架构问题：

1. **软件工程 vs 研究（Software engineering vs research）**：ML 团队在多大程度上负责构建或集成软件？团队对 SWE 技能的重视程度有多高？
2. **数据所有权（Data ownership）**：ML 团队对数据采集、数仓、标注与数据流水线有多大控制权？还是只能被动消费其他团队的数据？
3. **模型所有权（Model ownership）**：ML 团队自己负责把模型部署上线并运维吗，还是交给别的团队？

![搭建 ML 团队的三大核心设计问题](slides/32_team_design_choices_questions.webp)

34:16 这三个问题的答案高度取决于公司所处的组织原型，Josh 将四类主要原型的落地方案汇总为一张完整矩阵：

| 维度 | ML R&D | Embedded ML（嵌入式） | ML Function（独立职能） | ML First（ML 优先） |
| --- | --- | --- | --- | --- |
| **软件工程 vs 研究** | 研究优先于 SWE 技能；研究员与 SWE 缺乏协作 | **SWE 技能优先于研究技能**；通常连研究员也必须具备强 SWE 能力，因为**人人负责部署** | 每个团队都拥有 **SWE 与研究技能的强组合**（最小配置如 1 DE + 1 MLE + 可选 Platform/DevOps + PM）；SWE 与研究员在同团队紧密协作 | 无一刀切标准，不同团队研究导向各异；但研究团队与 SWE 团队高度协同 |
| **数据所有权** | 对数据无控制权；通常没有数据工程职能 | 通常不拥有数据生产/管理权；与公司其他部门的数据工程师协作搭流水线 | **在公司数据治理讨论中拥有话语权**；内部建有强大的数据工程职能 | **ML 团队往往直接掌管全公司级的数据基础设施** |
| **模型所有权** | 模型极少真正部署到生产环境 | **MLE 自己对部署到生产的模型全权负责（训练+上线+维护）** | 将模型移交给业务用户，但 **ML 团队通常仍负责模型维护**（实践中边界常较模糊） | 将模型移交给懂 ML 的业务用户，**由业务侧团队负责运行与维护** |

![四大组织原型在三大设计抉择上的完整对比矩阵](slides/33_team_design_choices_matrix.webp)

---

## 6. 管理 ML 团队与产品：挑战与破局之道

### 6.1 为什么 ML 产品管理极具挑战性

36:31 Josh 指出了管理 ML 团队与产品的四大根本难点：

1. **事前极难判断一件事到底有多难（It's hard to tell in advance how easy or hard something is）**：
   - Josh 引用了 **Lukas Biewald**（Weights & Biases 联合创始人）博文中的真实 Kaggle 竞赛案例（见下图三张曲线）：
     - **第一周（左图）**：最佳模型准确率从 Baseline（约 32%）和 5 月 12 日（约 35%）迅速拉升，到 5 月 15 日飙至约 **63%**，让人误以为很快就能冲上 95%；
     - **拉长到三个月（中图）**：5 月 15 日之后曲线几乎陷入停滞，直到 7 月 7 日也仅勉强达到约 **71%**——绝大多数收益其实在第一周就拿完了；
     - **投入度（右图）**：这绝不是因为大家不努力——参赛队伍数在同一时期从接近 0 一路暴涨至超过 **1300 支**（纵轴上限 1400）。
   - **教训**：在 ML 中，“前期进展神速”是一个极具误导性的信号。

![ML 产品管理难点一 真实竞赛三张曲线图说明前期进展极具误导性](slides/34_pm_challenging_curves.webp)

2. **ML 的进展是高度非线性的（ML progress is nonlinear）**：
   - 项目因为想法失效或遇到意料之外的数据坑而**停滞数周甚至更久**是家常便饭；
   - 在项目早期，由于根本不知道哪种方法能训出够用的模型，几乎无法做出准确排期；
   - 归根结底，**生产级 ML 依然处于“科研”与“工程”的中间地带**。

![ML 产品管理难点二 非线性进展导致排期极难估算](slides/35_pm_challenging_nonlinear.webp)

3. **研究与工程之间存在文化鸿沟（Cultural gaps between research and engineering）**：
   - 双方背景、训练、价值观、目标与工作规范迥异——刻板印象中，研究员看重**新颖性与方法是否酷炫**，工程师看重**东西到底能不能跑通上线**；
   - 在有毒的团队文化中，双方容易互相轻视甚至直接冲突，而实际上产品成功缺一不可。

![ML 产品管理难点三 研究与工程之间的文化鸿沟](slides/36_pm_challenging_cultural_gaps.webp)

4. **管理层往往不懂 ML（Leaders often don't understand it）**：管理者不仅要管好下属，还要花大量精力“向上管理”帮领导建立正确认知。

![ML 产品管理四大核心挑战总览](slides/37_pm_challenging_summary.webp)

### 6.2 破局核心：概率化项目规划（Probabilistic Project Planning）

39:12 传统软件项目常用**确定性瀑布流（Waterfall）**排期（如 Week 1 做 A/E → Week 2 做 C/F → Week 3 做 D/F → Week 4 做 G），但在 ML 中每个子任务都有很高失败率，硬套瀑布流必然导致排期频频跳票、全员挫败。

39:55 **OpenAI 的实战做法——概率化项目规划**：不再假设每个任务必成，而是**为每条探索路径赋予成功概率，并针对同一关键依赖并行押注多条备选路径**。

- **初始规划**：并行启动 `Task A (50%)`、`Task B (25%)`、`Task C (50%)`（其中 B 和 C 是解锁下游 `Task D (75%)` 的两条互斥备选路线）。

![概率化项目规划第一步 并行探索并赋予成功概率](slides/38_probabilistic_planning_1.webp)

- **动态感知**：执行中很快发现 `Task C` 失败（标红）、`Task B` 耗时超预期拖进第 2 周（标黄），于是立刻将依赖它们的 `Task D (75%)` 顺延至第 3–4 周。

![概率化项目规划第二步 根据实时成败信号动态调整下游排期](slides/39_probabilistic_planning_2.webp)

- **重排下一波探索**：最终 `Task A` 成功（标绿），`Task B` 和 `Task C` 双双失败（标红）；团队立即在第 3 周开启新一轮并行探索——`Task E (50%)`、`Task F (50%)` 以及一条低概率但高上限的 `Task G (10%)`，同时把 `Task D (75%)` 移到第 4 周。

![概率化项目规划第三步 失败后迅速重排下一波并行实验](slides/40_probabilistic_planning_3.webp)

> **关键推论**：**绝不要让纯研究性质的项目卡在关键路径（path-critical）上**，因为科研任务的失败率极高。

### 6.3 管好 ML 团队的六大实操原则

40:40 在概率化规划的基础上，Josh 总结了六条核心管理准则：

1. **采用概率化项目规划（Do ML Project planning probabilistically）**；
2. **押注方法组合而非单押一宝（Attempt a portfolio of approaches）**：可以营造良性的“方案内部赛马”氛围，前提是文化上奖励团队共同找到正解，而非只嘉奖碰巧押中那一个人；
3. **短期按“投入与执行质量”考核，而非仅按“结果成败”考核（Measure progress based on inputs, not results）**：长期（数月乃至数年）看如果一个人做什么都不成，说明选题或执行有问题；但在**以周或季度为单位的单个项目上**，由于很多好想法天生就会失败，绩效管理必须看**执行得多扎实**，而不能只看这个想法碰巧成没成；
4. **让研究员与工程师“亲密到略感不适”地并肩作战（Have researchers and engineers work together）**：切忌在文化上隐性抬高一方贬低另一方（重工程轻研究会导致模型卡壳、重研究轻工程会导致产出无用），最好让他们**在同一个项目、同一个代码库上紧密协作**；
5. **尽快跑通端到端流水线以交付“快速胜利”（Get end-to-end pipelines together quickly to demonstrate quick wins）**：别憋完美模型，先快速上线证明可行再迭代；
6. **主动投入精力向管理层普及 ML 认知（Educate leadership on ML）**：这项工作的权重往往远超你的预期。

![管好 ML 团队的六大实操原则](slides/41_manage_ml_teams_principles.webp)

---

## 7. 向上管理、ML PM 的组织布道与“ML 界的敏捷开发”

### 7.1 “向上管理”：公司其他部门最常误解 ML 的四件事

42:54 如果所在组织引入 ML 不久，高管与业务方大概率对以下四件事存在认知盲区：

1. **ML 到底能用在哪、不能用在哪（Where it can (and can't!) be used）**：对非 ML 背景的人来说，ML 的可行边界往往反直觉——他们可能提出根本做不到的需求，却漏掉其实很容易见效的好场景；
2. **如何衡量模型是否真的有效（How to measure if it's working）**：让工程师兴奋的 F1 Score 或准确率并不能说服业务方，必须翻译成他们关心的业务指标；
3. **ML 本质上是概率性的，用户可见的失败不可避免（That it's probabilistic: user-visible failures are inevitable）**：很多当初力推项目的业务赞助人，在模型上线后一旦看到用户遇到预测错误就会陷入恐慌并叫停项目——必须提前打好预防针；
4. **ML 项目需要用不同于传统软件项目的方式来管理（That it needs to be managed differently than other software projects）**：提前讲清概率排期逻辑，否则领导会因“总说不清准确交付日期”而对 ML 团队大失所望。

![公司其他部门最常误解 ML 的四个核心认知盲区](slides/42_org_misunderstandings.webp)

44:53 **推荐给高管的科普学习资源**：
- **Pieter Abbeel 的 AI 战略课（UC Berkeley 商学院）**：`https://emeritus-executive.berkeley.edu/artificial-intelligence/`
- **Google 的 People + AI Guidebook**：`https://pair.withgoogle.com/guidebook`

![推荐给管理层的两份 ML 科普与战略资源](slides/43_resources_educating_execs.webp)

### 7.2 组织布道的最佳枢纽：两类 ML PM

45:12 类比 Task MLE 与 Platform MLE，Josh 将行业里的 ML 产品经理也划分为两种典型形态：

- **Task ML PMs（任务型 ML PM，目前最常见）**：
  - 负责某一个具体的 ML 驱动产品或核心功能（例如信任与安全 Trust & Safety PM、推荐系统 PM）；
  - 需要具备该细分领域深度垂直的 ML 专业知识。
- **Platform ML PMs（平台型 ML PM，新兴但影响巨大的角色）**：
  - 在公司建立**中心化 ML 团队**或向 **ML-First** 过渡时尤为关键；
  - **负责管理进出中心 ML 团队的需求工作流与优先级沟通**：一边过滤掉低价值或不适合用 ML 的伪需求，一边主动深入各产品线挖掘高价值 ML 场景；
  - 需要**广博的 ML 知识面**（判断全公司范围内哪里该用、哪里不该用 ML）；
  - **在全组织传播 ML 知识与文化**：不只是被动收需求，而是主动启发各业务线 PM 建立对 ML 能力边界的直觉；
  - **促成利益相关方对模型的信任与买单（get "bought in"）**：提前明确清晰的验收标准并主动透明地沟通模型表现，消除“模型做出来了但业务方不敢用”的落地风险。

![两类 ML 产品经理 Task ML PMs 与 Platform ML PMs 对比](slides/44_two_types_of_ml_pms.webp)

### 7.3 ML 界有“敏捷开发（Agile）”吗？CRISP-DM 与 TDSP 评析

47:57 业界常问：ML 有没有像软件工程 Agile 那样拿来即用的项目管理方法论？目前最受关注的两个原生数据科学流程框架是：

- **CRISP-DM（CRoss Industry Standard Process for Data Mining）**：历史较久，源自数据挖掘（IBM 等广泛使用），把项目抽象为围绕数据的六步循环：**Business Understanding ↔ Data Understanding → Data Preparation ↔ Modeling → Evaluation → Deployment（或回退至 Business Understanding）**。
- **TDSP（Team Data Science Process）**：由 **Microsoft** 提出，包含四个核心节点的双向迭代闭环：**Start → Business Understanding ↔ Data Acquisition & Understanding ↔ Modeling ↔ Deployment → End**。

（图示参考来源：`https://www.datascience-pm.com/`）

![两大 ML 项目管理方法论流程图 CRISP-DM 与 TDSP](slides/45_crisp_dm_tdsp_diagrams.webp)

48:44 **Josh 的务实评价与选型建议**：
- **为什么用**：为项目阶段、角色职责和交付物提供标准化术语与模板；
- **二选一怎么选**：**TDSP 更结构化、粒度更细**（提供具体角色清单与模板），CRISP-DM 更偏高层抽象——**如果你确实需要一个可落地的项目管理框架，优先试 TDSP**；
- **到底该不该用**：**只有当你面临大规模跨团队协同难题（例如首次组织大型 ML 团队协作）时才值得引入；否则直接跳过！** 因为这两套框架仍偏向“传统数据科学/数据挖掘”，对现代快速迭代的深度学习产品团队反而可能拖慢速度。

![CRISP-DM 与 TDSP 的适用场景与慎用建议](slides/46_crisp_dm_tdsp_eval.webp)

---

## 8. ML 产品设计最佳实践：弥合用户预期与现实的鸿沟

### 8.1 用户以为的 AI vs 实际拿到的 ML

49:34 设计 ML 产品的根本难题，在于**用户心智模型与技术现实之间的巨大落差**：

- **当用户听到“AI 驱动的产品”时，他们以为拿到的是“硅基超人智慧”**：
  - 读遍互联网、真正**理解世界**（Understands the world）；
  - **比我更懂我自己**（Knows me better than I do）；
  - **能从错误中自动吸取教训**（Learns from its mistakes）；
  - **能举一反三泛化到全新问题**（Generalizes to new problems）；
  - 像人一样做事且**比人做得更好**（Superhuman - does it like I do, but better）。

![用户听到 AI 驱动产品时的理想化心智预期](slides/47_what_users_think_ai.webp)

50:21 **但他们实际拿到的，更像是一只受过训练会解谜的小狗（柴犬比喻）**：
- **古怪的小家伙（Weird little guys）**：会以人类意想不到的离奇方式犯错；
- **极易分心（Get distracted easily）**：出了狭窄训练域（比如把屋里会解谜的狗带到户外）就立刻不会了，**缺乏跨领域泛化能力**；
- **老狗难学新把戏（Can't teach an old one new tricks）**：很难把已有知识迁移到新任务或新上下文；
- **没零食就不学习（No learning without treats）**：没有明确的反馈/奖励机制，系统根本不会自己变聪明；
- **无人看管就会捣乱（May misbehave if left unattended）**：缺乏监控与护栏就会在生产中出岔子。

![用户实际拿到的 ML 产品 如同受训解谜的小狗](slides/48_what_they_actually_get.webp)

### 8.2 优秀 ML 产品设计的三大支柱

51:30 因此，优秀 ML 产品设计的核心目标就是**弥合用户预期与现实的鸿沟**，围绕三大支柱展开：

1. **帮助用户理解模型的真实收益与能力边界**（Help users understand the benefits & limitations of the model）；
2. **优雅地处理失败：不过度迷信全自动化，在必要时回退到人机协同（Human-in-the-loop）**（Handle failures gracefully: don't over-rely on automation and fall back to human-in-the-loop）；
3. **内置用户反馈闭环以持续改进系统**（Build feedback loops to improve the system）。

![优秀 ML 产品设计的三大核心支柱](slides/49_good_ml_product_design.webp)

### 8.3 实践一：讲清系统收益与局限，并把限制做成“护栏”

52:02 具体落地有三条铁律（右侧配图均出自 Google People + AI Guidebook 等经典案例）：

1. **聚焦产品为用户带来的实际收益，而非吹嘘“AI 驱动”**：
   - 如右上方跑步 App `RUN` 对比：正面示范（4.5 星，1,348,231 条评价）写的是*“适应你的体能水平、定制个性化训练计划帮你跑得更好”*；反面示范（2.1 星，4,651 条评价）则大谈*“采用尖端深度神经网络机器学习”*——过度强调 AI 只会徒增错误预期。
2. **你把系统做得越“像人”（无约束自由输入、拟人化回复），用户就越会真把它当人看**，从而迅速暴露各种失败模式：
   - 经典案例：**Amazon Alexa** 早期顶着争议刻意**将交互限制在特定指令集**（而非做成开放域自由对话），主动训练用户以系统听得懂的方式下达命令，大幅提升了可用性。
3. **坦诚说明模型局限，并尽量将预期用途固化为输入“护栏（guardrails）”**：
   - 如右下方识植物 App `Plant pal` 对比：正面示范明确写清*“可识别美国本土 400+ 种植物并判断是否对成人、猫狗安全”*；反面示范夸口*“口袋里的植物学家，识别任何植物”*（在高风险场景下极其危险）。
   - 工程上可直接做输入拦截：例如只擅长英文的 NLP 模型，检测到用户输入其他语种时直接提示警告或拒绝处理。

![实践一 讲清系统收益与局限并将约束做成输入护栏](slides/50_explain_benefits_limitations.webp)

### 8.4 实践二：通过人机协同（Human-in-the-loop）优雅兜底失败

53:31 核心信条：**自动化很棒，但失败的自动化比完全没有自动化更糟糕**（Automation is great, but failed automation is worse than no automation at all）。

1. **用极低摩擦的方式让用户“确认”模型预测，或同时提供多个候选选项**：
   - 经典案例：**Facebook 人脸自动标记**当年明明几乎每次都能认准，但并未直接替用户打标签（因为万一标错人体验极差），而是弹出极轻量的 **`Want to tag yourself? Yes / No`** 确认框；
   - 推荐场景（如 Netflix、Amazon、DALL·E 等多图生成）尽量**一次性展示多个选项**而非只给唯一答案，把最终选择权交给人。
2. **主动降低错误预测的代价（Mitigate the cost of bad predictions）**：
   - **基于模型置信度（model confidence）动态决定响应策略**：只对高置信度结果直接展示或自动执行；低置信度时回退到**基于规则的系统（rules-based system）**，或干脆坦诚告知用户“没有好答案”；
   - **永远允许用户在出错时“接管方向盘”（Let users "take the wheel"）**：就像自动驾驶汽车一样，随时保留清晰的人工接管入口。

![实践二 通过人机协同与置信度分级优雅处理模型失败](slides/51_handle_failures_hitl.webp)

### 8.5 实践三：六类用户反馈信号全解析

55:03 如何在产品里构建用户反馈闭环？Josh 用一张二维象限图（横轴：**对模型改进的有用程度 Usefulness for model improvement**；纵轴：**用户提供反馈的难度 Difficulty for users，越往上越容易**）系统梳理了六类用户反馈——**中线以上属于隐式反馈（不改变用户原有行为），中线右侧属于可直接用于训练模型的信号**：

1. **间接隐式反馈（Indirect implicit feedback）** — *用户最容易，模型改进价值最低*
   - 作为模型性能代理的用户行为信号（例如“用户是否流失 / did the user churn”）；
   - 极易采集（产品通常已埋点），且对应重要业务结果；但**极难归因**——很难判断究竟是不是模型导致了流失。

![用户反馈类型一 间接隐式反馈](slides/52_feedback_1_indirect_implicit.webp)

2. **直接隐式反馈（Direct implicit feedback）** — *较容易，模型改进价值中高*
   - 直接衡量某次预测是否有用的产品内行为信号，通常形式为“**用户是否采取了下一步动作**”（如：点击了推荐项、发送了建议邮件、复制了我们的建议文本）；
   - **可以直接拿来训练模型**；挑战在于并非所有产品形态天生支持这种埋点，有时需要**重新设计产品流程**才能采集到。

![用户反馈类型二 直接隐式反馈](slides/53_feedback_2_direct_implicit.webp)

3. **二元显式反馈（Binary explicit feedback）** — *难度适中，模型改进价值较高*
   - 点赞/点踩按钮（Thumbs up / thumbs down）或“二选一（this vs that）”；
   - 对用户门槛低（点一下即可），且是**相当不错的训练信号**（经典文献：*Fine-Tuning Language Models from Human Preferences*, Ziegler et al. — OpenAI 2019）。

![用户反馈类型三 二元显式反馈](slides/54_feedback_3_binary_explicit.webp)

4. **分类显式反馈（Categorical explicit feedback）** — *较难，模型改进价值中等*
   - 让用户帮着给坏预测打分类标签（例如 `incorrect`、`irrelevant`、`offensive`、`not useful` 等）；
   - 非常适合做成**二元反馈之后的“第二步”可选弹窗**（不愿细填的用户至少已贡献了点踩信号）；**很难直接拿来训练，但对排障和错误分析（debugging）极有价值**。

![用户反馈类型四 分类显式反馈](slides/55_feedback_4_categorical_explicit.webp)

5. **自由文本反馈（Free text feedback）** — *很难，直接训练价值低，但排障含金量高*
   - 开放文本框、客服工单（support tickets / support requests）；
   - 用户填写成本高、模型开发者解析非结构化文本也极难；但**在实战中往往非常有用——正因为反馈门槛高，愿意花时间写小作文吐槽的往往暴露了“摩擦度最高（highest friction）”的严重坏预测**。

![用户反馈类型五 自由文本反馈](slides/56_feedback_5_free_text.webp)

6. **用户直接纠错（Corrections）** — *用户操作成本最高，但对模型改进价值最高（黄金标准）*
   - 如果能让用户在正常使用过程中**直接替你标数据**，堪称梦寐以求的黄金标准；
   - **何时可行？** 当模型预测的结果**在同一个产品的下游工作流中对用户自己有用**时（而不是复制去别的 App 用）；
   - **经典案例——Gradescope**（FSDL 联合主讲 Sergey Karayev 创办，见图顶示例 `Introduction to Gradescope` / `Fall 2018 Midterm`）：学生交卷后模型自动把试卷上手写姓名匹配到花名册（如将手写匹配为 `Darlene Pearson` / `238425545`）；若模型低置信度或匹配错误，老师本来就必须手动改对学生名字才能录入成绩，**这一步既完成了老师自己的任务，又给模型送上了最精准的监督标签，一举两得**。

![用户反馈类型六 用户直接纠错与 Gradescope 实战案例](slides/57_feedback_6_corrections.webp)

### 8.6 如何激励用户真正愿意给反馈

59:47 千万不要指望用户出于“利他主义”或“热心帮你改模型”而花时间点反馈！三大激励原则：

1. **把反馈采集无缝融入用户既有工作流（Gather feedback as part of an existing user workflow）**（最稳妥，如上述 Gradescope）；
2. **明确告知用户：你的反馈将如何改善你自己的体验**——**解释越直白、生效时间越短（最好立竿见影），用户越愿意反馈**；
   - 右图跑步 App（`Run paused 12:24.67`）正反示例对比：当用户反馈喜欢跑坡道时，正面示范（Aim for）立刻响应 **`Got it! Found you another hill in 1.2 km.`**（即时调整路线，让用户立刻尝到甜头）；反面示范（Avoid）只冷冰冰地回复 **`Thanks for your feedback`**，用户完全不知道反馈有没有用，下次自然懒得再点。
3. **尽量避免依赖用户的利他心态（Try to avoid relying on users' altruism and desire to help you）**。

![激励用户提供反馈的三大原则与跑步 App 正反示例](slides/58_encouraging_user_feedback.webp)

### 8.7 伟大的 ML 产品体验必须“从零设计”与延伸阅读

61:16 本节核心收尾：伟大的 ML 产品体验绝不是“拿一个传统产品硬贴一层 AI 外壳”，而是**从零开始围绕 ML 的独特性来设计**：
1. **ML 不是硅基超人智慧**；
2. **产品体验必须帮用户认清这一点**；
3. **通过人机协同（human-in-the-loop）与护栏（guardrails），帮用户安全地与不完美的系统交互**；
4. **伟大的 ML 产品由反馈闭环驱动**——因为第一版上线模型绝不可能完美，必须思考“如何让用户帮你把产品越用越好”。

![伟大的 ML 产品体验必须从零设计 四大核心认知](slides/59_great_ml_product_experiences.webp)

62:15 **ML 产品设计四大延伸阅读资源**：
- **Google's People + AI Guidebook**（入门首选）：`https://pair.withgoogle.com/guidebook`
- **Guidelines for Human-AI Interaction**（Amershi et al., 2019）：`https://dl.acm.org/doi/abs/10.1145/3290605.3300233`
- **Agency plus automation: Designing artificial intelligence into interactive systems**（Jeffrey Heer, 2018）：`http://idl.cs.washington.edu/files/2019-AgencyPlusAutomation-PNAS.pdf`
- **Designing Collaborative AI**（Ben Reinhardt）：`https://medium.com/@Ben_Reinhardt/designing-collaborative-ai-5c1e8dbc8810`

![ML 产品设计四大延伸阅读资源](slides/60_learn_more_ml_product_design.webp)

---

## 9. 全讲总结（Conclusion）

62:31 Josh 用五句话收束整堂课的五大模块：

1. **Roles（角色）**：生产级 ML 涉及高度多元的跨学科技能，不同背景的人都有丰富的切入与贡献机会；
2. **Hiring（招聘与求职）**：稀缺人才背景下，招聘方必须极度明确“什么是刚需”；作为圈外人入行虽有门槛，但**用扎实的项目打造个人影响力与可见度**是最有效的破冰武器；
3. **Orgs（组织）**：ML 团队正变得越来越独立自主，也因此越来越跨学科；
4. **Managing（管理）**：管好 ML 团队没有银弹，但**转向概率化项目规划**能显著缓解研发不确定性带来的排期困境；
5. **Design（设计）**：当下的 ML 系统仍有诸多局限（并非 AGI），务必让用户认清这些局限，并善用交互设计与反馈闭环来化解它们。

![第 8 讲全篇总结 Conclusion](slides/61_conclusion.webp)

---

## 10. 工程经验

1. **招聘 MLE 切忌写“独角兽 JD”**：多数业务团队真正需要的是扎实软件工程能力 + 能拿成熟框架训练并稳定部署的人；与其苦等不存在的全能 PhD，不如优先招强 SWE 内部培养 ML，或招带 ML 基础的 CS 本科生，并对具体岗位精准砍需求。
2. **招平台工程师（MLOps / ML Platform）必须看重对“一线 MLE 痛点”的理解**：纯传统软件背景出身、从未与生产 ML 团队合作过的平台工程师，极易闭门造车做出一线 Task MLE 根本不想用的工具。
3. **研究与工程切忌在组织文化上分高低**：让研究员与工程师“亲密到略感不适”地共用同一个代码库、共担同一个项目目标；且工业界招研究员必须设软件工程与可协作代码质量的最低底线。
4. **绝不把纯研究项目放在关键路径上，改用概率化项目规划**：把每个探索方向标注成功概率，对同一关键依赖并行押注多条备选方案，失败立刻止损重排；绩效考核在周/季度粒度上看“执行质量（inputs）”而非单次押注成败，长期再看产出转化。
5. **警惕 ML 项目早期“进展神速”的假象**：正如 Kaggle 竞赛案例所示，第一周准确率就能拿到绝大部分收益，随后即使投入翻百倍（上千支队伍）也只剩边际微增——切勿用第一周斜率线性外推最终上线指标或排期。
6. **引入 CRISP-DM / TDSP 前先三思**：中小团队或现代深度学习迭代团队硬套传统数据科学重型流程只会拖慢速度；只有面临大规模跨部门协调难题时再考虑以 TDSP 作为标准化参考。
7. **把“向上管理与内部布道”当成正事，必要时设 Platform ML PM**：提前帮高管与业务方建立“ML 是概率性的、上线必有用户可见错误”的心理预期，把技术指标（F1/Acc）翻译成业务收益，避免模型上线一出错就被业务方叫停。
8. **产品交互遵循“低预期 + 强护栏 + 低摩擦确认 + 置信度降级”**：别用“AI 驱动”拔高预期，别在能力未成熟时做无约束开放输入；高置信才自动展示，低置信回退规则或拒答，始终保留用户“接管方向盘”的通道。
9. **别指望用户发善心帮你标数据**：把反馈嵌进用户自己的下游工作流（如 Gradescope 改学生姓名顺手完成标注），或给用户“立竿见影”的体验回馈（如立刻调整跑步路线），比冷冰冰的一句 `Thanks for your feedback` 有效十倍。

---

## 11. 数字核对与口播勘误

| 位置 | 屏幕 / 依据 | 口播或自动字幕常见误差 | 笔记采用 |
| --- | --- | --- | --- |
| 00:00 封面与课程页日期 | 封面页左下角标注 **SEPTEMBER 26, 2022**，课程页标注 **Published September 26, 2022**，YouTube 上传日期 **2022-09-27** | 口播未提及日期 | 元信息同时准确标注三者 |
| 03:20 / 04:40 / 09:30 常见术语 | 屏幕为 **ML team**、**ML-powered product**、**ML engineers** | 自动字幕分别误听为 `NL team`、`mlpark product`、`mlgiers` | 按屏幕与标准术语修正 |
| 11:35 AI 人才缺口新闻 | 左图两篇 2022 年报道：*Eye on A.I.* **April 26, 2022**（Jonathan Vanian）与 *Forbes* **Feb 17, 2022**（Sameer Maskey）；右图 2018 年引自 **Bloomberg**（提及 `seven-figures`） | 口播未逐一念出日期与作者 | 按屏幕完整抄录 |
| 13:10 / 17:45 顶会与预印本专名 | 屏幕为 **arXiv**、**NeurIPS**、**ICLR**、**ICML**；独角兽 JD 要求 **At least 4 years tensorflow experience**、**At least 4 years as a software engineer** | 自动字幕将 `arXiv` 误听为 `archive`，`NeurIPS` 误听为 `nurips` | 全部按屏幕标准专名与数字记录 |
| 24:00 ML 面试书作者 | 屏幕底部为 **Introduction to Machine Learning Interviews Book**（`https://huyenchip.com/ml-interviews-book/`），作者 **Chip Huyen** | 自动字幕将 `Chip Huyen` 误听为 `chipwin` | 按标准拼写写作 **Chip Huyen** |
| 26:21 / 27:24 组织成熟度与原型名 | 屏幕为 **organizational maturity levels**、**ML R&D** | 自动字幕误听为 `security levels of organizations`、`mlr D` | 按屏幕修正为 **组织成熟度** 与 **ML R&D** |
| 36:50 Kaggle 竞赛三张曲线图 | 作者为 **Lukas Biewald**；左图（第一周 12-May 至 15-May）纵轴 0%–70%，Baseline 约 **32%**、12-May 约 **35%**、15-May 约 **63%**；中图（三个月 13-May 至 7-Jul）纵轴 0%–80%，最终 7-Jul 约 **71%**；右图（参赛队伍数）纵轴 0–1400，峰值超过 **1300 支** | 自动字幕将 `Lukas Biewald` 误听为 `Lucas B Walt`、`Kaggle` 误听为 `kago`；且口播称第一周内 `went from 35 to 70 accuracy within one week`，实际左图第一周（15-May）约为 **63%**，接近 **70%** 是在三个月后的中图终点（约 **71%**） | 正文严格按屏幕曲线如实记录，并在此处明确勘误 |
| 40:10 概率化项目规划图 | 第一步并行任务为 **Task A (50%)**、**Task B (25%)**、**Task C (50%)**，下游 **Task D (75%)**；第三步新增 **Task E (50%)**、**Task F (50%)**、**Task G (10%)** | 自动字幕将 `Task B` 误听为 `task fee` | 按屏幕精确抄录所有任务名与百分比 |
| 45:00 高管学习资源 | 屏幕为 **Pieter Abbeel's AI Strategy class**（`https://emeritus-executive.berkeley.edu/artificial-intelligence/`）与 **Google's People + AI Guidebook**（`https://pair.withgoogle.com/guidebook`） | 自动字幕将 `Pieter Abbeel` 误听为 `Peter beale` | 按屏幕修正为 **Pieter Abbeel** |
| 48:15 项目管理方法论专名 | 屏幕为 **CRoss Industry Standard Process for Data Mining (CRISP-DM)** 与 **Team Data Science Process (TDSP)** | 自动字幕将 `CRISP-DM` 误听为 `Chris DM` | 按屏幕写作 **CRISP-DM** 与 **TDSP** |
| 52:02 产品设计示例数字 | `RUN` 正面示范 **4.5 星（1,348,231）** vs 反面示范 **2.1 星（4,651）**；`Plant pal` 标注 **400+ plant types native to the United States** | 口播未念出这些卡片内的具体数字 | 按屏幕完整抄录 |
| 59:10 用户纠错案例专名 | 屏幕顶部截图为 **Gradescope**（`Introduction to Gradescope` / `Fall 2018 Midterm` / `Darlene Pearson` / `238425545`） | 自动字幕将 `Gradescope` 误听为 `great scope` | 按屏幕修正为 **Gradescope** |
| 60:35 跑步 App 反馈示例 | 屏幕显示 `Run paused 12:24.67`，正面提示为 `Got it! Found you another hill in 1.2 km.` | 自动字幕将 `another hill` 误听为 `another hell` | 按屏幕修正为 **another hill in 1.2 km** |
