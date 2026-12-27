# Lecture 05: Deployment（FSDL 2022）完整学习笔记

| 项目 | 信息 |
| --- | --- |
| 课程 | **Full Stack Deep Learning (FSDL) 2022** — 第 5 讲（播放列表第 12 集） |
| 视频链接 | https://www.youtube.com/watch?v=W3hKjXg7fXM |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| 时长 | **57:28**（3448 秒） |
| 主讲 | **Josh Tobin** |
| 频道 / 上传 | **The Full Stack**；课程页标注 **Published September 5, 2022**，YouTube 上传日期 2022-09-06 |
| 源视频分辨率 | **1920×1080**（30 fps）；全部 73 张截图保留原视频完整 16:9 画面，**不裁切** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-5-deployment/ |
| 官方课件 | https://drive.google.com/file/d/1ABdEgVHvOIBtJhfmzy5ps_dMrwFKlgwd/view?usp=sharing |
| 课程页署名 | 主讲 Josh Tobin；官方笔记整理 James Le、Vishnu Rachakonda |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Overview |
| 01:59 | First, deploy a prototype with gradio or streamlit |
| 04:32 | Model-in-server architecture |
| 07:44 | Model-in-database architecture |
| 11:42 | Model-as-a-service architecture |
| 14:03 | REST APIs for model services |
| 16:05 | Dependency management for model services |
| 18:26 | Containerization for model services with Docker |
| 24:40 | Performance optimization: to GPU or not to GPU? |
| 26:56 | Optimization for CPUs: distillation, quantization, and caching |
| 29:58 | Optimization for GPUs: Batching and GPU sharing |
| 32:35 | Libraries for model serving on GPUs |
| 33:18 | Horizontal scaling |
| 34:18 | Horizontal scaling with container orchestration (k8s) |
| 35:38 | Horizontal scaling with serverless services |
| 38:53 | Rollouts: shadows and canaries |
| 40:46 | Managed options for model serving (AWS Sagemaker) |
| 43:28 | Takeaways on model services |
| 44:33 | Moving to edge |
| 48:00 | Frameworks for edge deployment |
| 50:45 | Making efficient models for the edge |
| 52:05 | Mindsets and takeaways for edge deployment |
| 56:15 | Takeways for deploying ML models |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（原始英文识别轨）。专名、数字、代码、链接与列表以**屏幕画面为准**；自动字幕的听写误差与讲者口误见文末「数字核对与口播勘误」。字幕从 00:00:09 连续覆盖到 00:57:25 结尾句，全片为 Josh Tobin 单人录播讲授，没有单独的观众问答环节。

**画面说明**：源视频为原生 1920×1080 录屏，讲者圆形摄像头位于**左下角**，左侧边缘带有录屏计时器图标，截图均保留完整原始画面。个别幻灯片左下角文字或代码被讲者摄像头部分遮挡（如 Dockerfile 最后一行、Cog `predict.py` 左下侧、Apache TVM 页面底部标题及 MobileNets 底部链接前缀），正文已对照上下文与口播补全说明。

---

## 目录

1. [开场与总览：为什么部署是让模型变好的关键一环](#1-开场与总览为什么部署是让模型变好的关键一环)
2. [第一步：搭建可供交互的原型（Prototype）](#2-第一步搭建可供交互的原型prototype)
3. [应用架构定位：Model-in-service 模式](#3-应用架构定位model-in-service-模式)
4. [第二步：把模型与 UI 分离——批处理预测（Batch Prediction）](#4-第二步把模型与-ui-分离批处理预测batch-prediction)
5. [第二步（续）：模型即服务（Model-as-service）](#5-第二步续模型即服务model-as-service)
6. [构建模型服务（一）：REST API 与请求格式](#6-构建模型服务一rest-api-与请求格式)
7. [构建模型服务（二）：依赖管理与 ONNX](#7-构建模型服务二依赖管理与-onnx)
8. [构建模型服务（三）：容器化（Docker）与 ML 封装工具](#8-构建模型服务三容器化docker与-ml-封装工具)
9. [构建模型服务（四）：单机推理性能优化](#9-构建模型服务四单机推理性能优化)
10. [构建模型服务（五）：水平扩展——Kubernetes 与 Serverless](#10-构建模型服务五水平扩展kubernetes-与-serverless)
11. [构建模型服务（六）：模型发布（Rollouts）与托管方案（SageMaker 等）](#11-构建模型服务六模型发布rollouts与托管方案sagemaker-等)
12. [构建模型服务核心结论](#12-构建模型服务核心结论)
13. [第三步：是否迁移到边缘端（Edge Deployment）？](#13-第三步是否迁移到边缘端edge-deployment)
14. [边缘部署框架全景](#14-边缘部署框架全景)
15. [构建面向边缘的高效模型：MobileNets 与 DistilBERT](#15-构建面向边缘的高效模型mobilenets-与-distilbert)
16. [边缘部署的核心思维方式与结论](#16-边缘部署的核心思维方式与结论)
17. [全讲总结：部署机器学习模型的渐进路线](#17-全讲总结部署机器学习模型的渐进路线)
18. [工程经验](#18-工程经验)
19. [数字核对与口播勘误](#19-数字核对与口播勘误)

---

## 1. 开场与总览：为什么部署是让模型变好的关键一环

（00:00 – 01:59）

![Lecture 05 Deployment 封面页，主讲 Josh Tobin](slides/01_title_deployment.webp)

本讲位于 FSDL 2022 机器学习全栈生命周期全景图的右侧 **Deployment** 板块，核心聚焦在 **Edge（边缘端）** 与 **Web（服务端）** 两类模型部署方式（图中黄色高亮框内包含 CoreML、OctoML、NVIDIA TensorRT、TensorFlow Lite、ONNX 以及 Algorithmia、Seldon、AWS Lambda、AWS ECS/EC2、Kubernetes 等工具）。

![FSDL 2022 全栈生命周期全景图，高亮 Deployment 区域的 Edge 与 Web](slides/02_ml_lifecycle_deployment.webp)

Josh 首先回答了一个看似显而易见、实则有深层含义的问题：**为什么要专门花一整周讲模型部署？**

1. **显而易见的原因**：如果要做机器学习驱动的产品，就必须有办法把模型真正上线到生产环境。
2. **更微妙、更核心的原因**：**部署本身是“把模型做好”的关键环节**。仅做离线评估（offline evaluation）时，很容易漏掉模型在真实场景中的微妙缺陷——模型在离线指标上表现很好，却并没有真正解决用户需要解决的问题。往往只有在第一次把模型部署上线后，团队才能看清模型到底好不好用。

![梗图对比：训练完的模型（影子手势）与部署后的模型（真实狗头伸出手指）](slides/03_model_trained_vs_deployed_meme.webp)

然而现实中，很多数据科学家和机器学习工程师把模型部署当成**事后补救（afterthought）**，重视程度远不如训练、调参等环节。甚至很多数据科学家写了一个最简单的 Flask 应用，就觉得自己已经完成了软件工程（屏幕上用经典梗图调侃："DATA SCIENTIST AFTER WRITING A FLASK APP — You know, I'm something of a software engineer myself"）。

![梗图：数据科学家写完一个 Flask 应用后的自我感觉](slides/04_data_scientist_flask_meme.webp)

Josh 坦承，模型部署本身极其宽广且深入，足以单独开一整门课，他本人也不是这一领域的终极专家。因此本讲的目标非常务实：**给出覆盖绝大多数常见场景（约 80% 用例）的几条“快乐路径（happy paths）”，带你把第一个模型成功推上生产；同时对超出常规 80% 需求的高阶技术做一次全景巡礼，告诉你遇到瓶颈时该往哪个方向深入。**

本讲的核心哲学与课程其他环节一脉相承：
- **只有在真实世界（IRL, In Real Life）里，你才能看到模型到底怎么工作。**
- **尽早部署、频繁部署（Deploy early, deploy often）**：尽快上线最小可行模型（Minimum Viable Model / MVP），尽早拿到真实世界反馈。
- **保持简单，按需增加复杂度（Keep it simple, and add complexity later）**：遵循以下四步渐进路线：
  1. **搭建一个原型（Build a prototype）**
  2. **把模型与 UI 分离（Separate your model and UI）**
  3. **学习扩展技巧（Learn the tricks to scale）**
  4. **只有在真的需要极致速度时，才考虑把模型移到边缘端（Consider moving your model to the edge when you *really* need to go fast ⚡）**

![总览页：只有在真实世界里才能看清模型表现，尽早部署、保持简单并分四步演进](slides/05_only_irl_overview.webp)

---

## 2. 第一步：搭建可供交互的原型（Prototype）

（01:59 – 04:32）

![第一步章节页：搭建一个你自己和朋友/同事都能交互的原型](slides/06_step1_prototype_section.webp)

第一步的目标非常纯粹：**做出一个你自己可以试玩、也能随手发给朋友或同事体验并收集反馈的原型**。

幸运的是，相比 FSDL 最初开课的年代，2022 年已经有一批非常优秀的原型部署工具：

![原型部署工具示例：Hugging Face Hosted Inference API、Gradio 草图识别与 Streamlit NER](slides/07_prototype_tools.webp)

屏幕展示了三个代表性工具的真实界面与代码：

1. **Hugging Face（Playground / Hosted Inference API 与 Spaces）**：图中展示了 `gpt2` 的模型卡页面（标注 `Downloads last month: 11,110,149`），右侧黄色高亮的 **Hosted inference API** 可以直接输入文本（如 `My name is Lewis and I like to`）点击 Compute 在线体验推理。
2. **Gradio**（已被 Hugging Face 收购，也是本课程 Lab 使用的工具）：往往只需要**几行 Python 代码**就能给模型套上一个简单交互界面。屏幕右上角给出的草图识别（Sketch Recognition）示例代码如下：
```python
import gradio as gr
def sketch_recognition(img):
    pass# Implement your sketch recognition model here...

gr.Interface(fn=sketch_recognition, inputs="sketchpad", outputs="label").launch()
```
   下方界面左侧为手绘板（画了一个苹果），右侧直接输出分类置信度排行：`apple 23%`、`diving_board 22%`、`suitcase 9%`、`dumbbell 8%`、`hat 6%`。
3. **Streamlit**：定位比 Gradio 和 Hugging Face Spaces 更灵活、更有野心，允许你**纯用 Python 搭建相当复杂的交互式 UI**（图中展示了运行在 `localhost:8501` 的 Named Entity Recognizer 命名实体识别应用，左侧带实体标签过滤侧边栏，右侧为高亮实体标注结果）。代价是需要你稍微多花一点心思设计 UI 的组织方式，但对 Python 开发者依然非常友好。

### 原型部署最佳实践（Best Practices）

![原型部署最佳实践：提供基础 UI、放到 Web URL 后、不要过度焦虑](slides/08_prototype_best_practices.webp)

Josh 总结了三条非常落地的原型阶段原则：
1. **一定要配一个基础 UI，不要只暴露一个 API（Have a basic UI）**：
   - 这个阶段的核心目标是试玩模型、从自己和朋友/同事那里拿到真实反馈，有界面会让别人测试起来容易得多。
   - **Gradio 和 Streamlit 是这个阶段最好的帮手**。
2. **不要只跑在自己笔记本电脑上，要挂到一个公网 Web URL 后面（Put it behind a web URL）**：
   - **更容易分享**给他人试用。
   - 更早促使你思考未来复杂部署时会遇到的权衡，比如**模型真实的推理延迟到底是多少**。
   - Streamlit Cloud 和 Hugging Face Spaces 等云托管版本让“上线一个可分享链接”几乎零门槛，现在已经没什么借口不挂到 URL 后面了。
3. **不要在这个阶段过度焦虑（Don't stress too much）**：
   - 这只是一个原型。**第一次做最多花一天时间；熟练之后做同类模型原型，甚至只需要几个小时**。

### 原型方案会在哪里失效？（Where will this fail?）

![原型方案的局限：前端灵活性受限、无法扩展到高并发请求](slides/09_prototype_where_fail.webp)

虽然原型工具很好用，但它们通常不能作为最终的生产部署方案，原因有二：
1. **前端灵活性受限（Limited frontend flexibility）**：即便 Streamlit 比 Gradio 灵活得多，但仍然无法像定制前端那样自由设计复杂交互；最终你往往还是需要完全自定义的产品 UI。
2. **无法扩展到大量并发请求（They don't scale to many concurrent requests）**：模型会迅速成为瓶颈。只有你自己或几个朋友试用时完全没问题，但一旦真正有了外部用户，很快就会撞上并发扩展的天花板。

---

## 3. 应用架构定位：Model-in-service 模式

（04:32 – 07:44）

从原型的局限出发，Josh 引入了一张抽象的 Web 应用架构图，用来分析**模型到底应该放在应用架构的什么位置**。

![抽象应用架构图：Client、Server、Database 与 Local/Remote 边界](slides/10_architecture_client_server_db.webp)

图中有三个核心组件：
- **Client（客户端，Local 侧）**：用户用来与应用交互的终端设备，可以是浏览器、手机，也可以是汽车等硬件设备。
- **Server（服务器，Remote 侧）**：客户端通过网络向服务器发起 Request 并接收 Response；对于 Web 应用，绝大多数业务逻辑代码都运行在这里。
- **Database（数据库，Remote 侧）**：服务器与数据库交互，读写驱动应用所需的数据。

### Model-in-service（模型内嵌在应用服务器中）

![Model-in-service 架构图：模型直接打包运行在应用 Server 内部](slides/11_model_in_service_arch.webp)

前面讲的原型部署方式（以及把模型直接塞进现有 Web 后端的做法）基本都属于 **Model-in-service**（视频章节标题写作 Model-in-server）：**把模型直接打包加载在 Web 应用服务器进程内部**。比如写一个 Streamlit 或 Gradio 脚本，脚本里既负责渲染 UI，又在同一个进程里加载并运行模型。

![Model-in-service 优缺点对比表](slides/12_model_in_service_pros_cons.webp)

**优点（Pros）**：
- **复用现有基础设施（Re-uses your existing infrastructure）**：用原型工具时上手极快；即使放在公司现有的 Web 服务里，模型开发者也不需要从零搭建新服务就能把模型跑起来试效果。

**缺点（Cons）**（非常突出）：
1. **语言栈不一致**：真实生产 Web 服务器往往不是 Python 写的，可能是 Ruby、JavaScript 等其他语言，要把 Python 训练好的模型塞进另一种语言运行时非常困难。
2. **更新频率不同**：尤其在项目早期，**模型的迭代频率往往远高于服务端业务代码**（可能每天甚至一天更新多次）。你肯定不希望每次更新模型权重，都要把整个稳定的主站 Web 应用重新部署一遍。
3. **大模型会吞噬 Web 服务器资源**：加载一个体积庞大的模型会吃掉大量内存和 CPU，导致即使用户只是在浏览普通页面、根本没触发模型功能，整体 Web 体验也会变差。
4. **普通 Web 服务器硬件没有为 ML 优化**：绝大多数 Web 服务器或移动端宿主环境**并没有 GPU**（是否必须用 GPU 后面会专门讨论）。
5. **模型与 Web 服务的扩缩容特性完全不同**：UI 层通常非常轻量，扩缩容很容易；而大型复杂模型可能需要 GPU 与复杂的推理优化。你不应该把模型扩展的复杂度强加给普通 Web 服务器，**关注点分离（separation of concerns）**至关重要。

---

## 4. 第二步：把模型与 UI 分离——批处理预测（Batch Prediction）

（07:44 – 11:42）

![第二步章节页：把模型与 UI 分离](slides/13_step2_separate_model_ui.webp)

为了解决 Model-in-service 的诸多痛点，第二步的核心动作就是**把模型从 UI / Web 服务器中剥离出来**。这里有两种主流架构模式：
1. **Option 1：批处理预测（Batch prediction / Model-in-database）**
2. **Option 2：模型即服务（Model-as-service）**

### Option 1：Batch prediction 的架构与工作方式

![Option 1 Batch prediction 架构图：模型离线运行，直接与 Database 交互](slides/14_batch_prediction_arch.webp)

批处理预测把模型从在线请求链路里彻底拿出来，让模型**离线直接与数据库交互**：
- **周期性运行（Periodically run）**：按固定频率（每小时、每天或每周）拉取新数据，批量运行模型推理，把预测结果直接写回应用数据库。
- **适用前提——输入空间有限（Universe of inputs is relatively small）**：比如每个用户一条预测、每个客户一条预测，能够提前全部枚举算完。
- **典型应用场景**：
  - **推荐系统（Recommender systems）**（尤其是早期版本）。
  - **营销自动化（Marketing automation）**，例如**销售线索打分/分层（lead segmentation）**：线索池是有限集合，提前给每条线索打好分写入数据库，销售团队打开后台直接读表即可。

![Batch prediction 定义与适用场景：推荐系统与营销线索打分](slides/15_batch_prediction_what.webp)

### 实现工具：数据处理与工作流编排工具

![Batch prediction 工作流步骤与编排工具：Dagster、Airflow、AWS Step Functions、Metaflow、Prefect](slides/16_batch_prediction_workflow_tools.webp)

定时跑批处理预测的四个标准步骤正好构成一个 **DAG（有向无环图，Directed Acyclic Graph）**：
1. 重新运行数据预处理（Re-run preprocessing）
2. 加载模型（Load the model）
3. 执行批量预测（Run predictions）
4. 将预测结果存入数据库（Store predictions）

上一讲（Lecture 4: Data Management）介绍的数据工作流工具在这里天然适用：
- **通用工作流编排**：**Dagster**、**Apache Airflow**、**Prefect**、**AWS Step Functions**。
- **偏 ML / 数据科学友好**：**Metaflow**，专为机器学习和数据科学场景设计，上手可能更容易。

### Batch prediction 的优缺点

![Batch prediction 优缺点对比表](slides/17_batch_prediction_pros_cons.webp)

**优点（Pros）**：
- **实现简单（Simple to implement）**：直接复用训练阶段已有的数据批处理工具，**无需新搭建任何在线 Web 服务器**，结果直接写进现有产品数据库。
- **易于扩展（Scales easily）**：数据库经过数十年工程打磨，高并发读取扩展非常成熟。
- **久经大规模生产检验**：虽然听起来简单，但大公司的大规模推荐系统已经用这种模式稳定运行了很多年，是非常可靠（tried and true）的方案。
- **读取延迟极低（Fast to retrieve the prediction）**：在线请求只是查数据库，低延迟问题由数据库替你解决了。

**缺点（Cons）**：
- **无法处理复杂/开放式输入**：只要输入空间是用户自由指定的查询（user-specified queries），无法提前枚举，批处理就完全行不通。
- **用户拿不到最新预测（Not up-to-date）**：如果特征每小时、每分钟甚至亚秒级变化，而批处理任务每天才跑一次，结果就会滞后。例如推荐系统若一天只跑一次，用户今天刚看过的电影/剧集不会反映在当天的模型推荐里（虽然可以用非 ML 的规则过滤掉“不要重复推荐刚看过的电影”）。
- **模型结果容易“变陈旧（stale）”且极难察觉**：如果某天上游数据预处理超时导致批处理任务静默失败，新预测没写进库，用户就会一直看到越来越旧的结果；这类静默故障很难发现（需要配合数据质量监控工具来兜底）。

---

## 5. 第二步（续）：模型即服务（Model-as-service）

（11:42 – 14:03）

![Model-as-service 架构图：模型作为独立在线服务，Server 或 Client 通过网络调用](slides/18_model_as_service_arch.webp)

如果不跑离线批处理，另一种分离方式就是把模型部署为**独立运行的在线服务（Model-as-service）**：
- **模型运行在自己专属的 Web 服务器上**（Run your model on its own web server）。
- **主应用后端（Server）或者客户端（Client）本身**通过网络向模型服务发起请求（“这个输入的预测结果是什么？”），模型服务实时返回预测结果。

![Model-as-service 核心定义](slides/19_model_as_service_what.webp)

### Model-as-service 的优缺点

![Model-as-service 优缺点对比表，标注为大多数 ML 产品的甜蜜点](slides/20_model_as_service_pros_cons.webp)

**优点（Pros）**：
- **高可靠性（Dependability）**：模型代码出现 bug 时，**不太可能把主站 Web 应用一起拖垮崩溃**。
- **独立可扩展性（Scalability）**：可以为模型单独挑选最合适的硬件（比如是否配 GPU）与基础设施，独立按需扩缩容，互不干扰主业务。
- **高灵活性（Flexibility）**：同一个模型服务搭好之后，可以被公司内多个应用或多个业务模块轻松复用。

**缺点（Cons）**：
- **可能增加延迟（Can add latency）**：每次调用多了一跳网络请求与响应。
- **增加基础设施复杂度（Adds infrastructural complexity）**：相比前两种方案，现在你必须负责运维一个独立的线上服务。对很多擅长训练模型但不熟悉 Web 服务运维的 ML 团队而言，这正是最大挑战。

**Josh 的核心判断**（屏幕上用大号蓝色五角星标注）：**Model-as-service 是绝大多数机器学习驱动产品的“甜蜜点（Sweet spot for most ML-powered products!）”**。因为多数有趣且复杂的 ML 应用都无法枚举所有输入，必须支持用户随时发来任意请求并实时返回定制结果，同时还需要让模型与主应用独立扩缩容。

---

## 6. 构建模型服务（一）：REST API 与请求格式

（14:03 – 16:05）

![构建模型服务的基础模块总览：REST APIs、依赖管理、性能优化、水平扩展](slides/21_model_service_basics_agenda.webp)

接下来 Josh 系统拆解**构建一个生产级模型服务需要掌握的核心基础模块**：
1. **REST APIs**（服务对外通信的语言）
2. **Dependency management**（依赖管理，解决 PyTorch/TensorFlow 版本地狱）
3. **Performance optimization**（单机性能优化，让推理跑得更快）
4. **Horizontal scaling**（水平扩展，支撑高并发流量）
5. **Rollout**（模型灰度发布、回滚与影子流量）
6. **Managed options**（云厂商与创业公司的托管方案）

### 什么是 REST API？

![REST APIs 概述与 gRPC、GraphQL 对比](slides/22_rest_apis_overview.webp)

- **定义**：通过标准格式化的 **HTTP 请求**来返回模型预测结果（Serving predictions in response to canonically-formatted HTTP requests）。
- **替代协议**：
  - **gRPC**：ML 领域最常见的替代协议，广泛用于 Google 系产品（例如 **TensorFlow Serving** 实际就使用 gRPC）。
  - **GraphQL**：Web 开发中非常流行，但**对模型服务来说并不怎么相关（not terribly relevant to model services）**。

### REST API 调用示例

![REST API 示例：使用 curl 发送 POST JSON 请求](slides/23_rest_api_example_curl.webp)

屏幕展示了通过终端向模型服务发送 HTTP `POST` 请求、携带 JSON 负载（payload）的典型形式：

```bash
josh@Joshs-MacBook-Pro ~ % curl -X POST --url https://api.fullstackdeeplearning.com/predict -d '{"name": "josh", "year":2021, "subject": "ml", "pages": 20}'
```

其中 `-X POST` 指定 HTTP 方法，`--url` 指定模型服务的预测端点，`-d` 后面紧跟代表模型输入特征的 JSON 对象。

### 请求与响应的格式标准：遗憾的是尚无统一标准

![三大云厂商模型服务 REST API 请求格式对比：Google Cloud、Azure、AWS Sagemaker](slides/24_rest_api_formats_clouds.webp)

屏幕对比了三大主流云平台对模型推理请求体的 JSON 格式要求，各自互不兼容：

- **Google Cloud**：要求把批量输入放在 `instances` 数组中，每个元素包含 `values` 和 `key`：
```json
{"instances": [
  {"values": [1, 2, 3, 4], "key": 1},
  {"values": [5, 6, 7, 8], "key": 2}
]}
```
- **Azure**：要求顶层字段名为 `data`，内部结构随模型架构而变：
```json
{
  "data": [
    <model-specific-data-structure>
  ]
}
```
- **AWS Sagemaker**：虽然顶层也叫 `instances`，但内部元素格式与 Google Cloud 不同（按输入槽位 `in0`、`in1` 组织）：
```json
{
  "instances": [
    {"in0": [863], "in1": [882]},
    {"in0": [278], "in1": [311]},
    {"in0": [705], "in1": [578]},
    ...
  ]
}
```

Josh 表示，由于发给 ML 服务的输入数据类型本身相对受限，非常希望行业未来能演进出一套统一的 ML REST API 标准。

---

## 7. 构建模型服务（二）：依赖管理与 ONNX

（16:05 – 18:26）

![模型服务器的依赖管理：痛点与两种策略](slides/25_dependency_management.webp)

模型预测的结果不仅仅取决于**模型权重（model weights）**，还同时取决于**推理与预处理代码（code）**以及**软件依赖（dependencies）**——比如训练时 Jupyter Notebook 里装的 TensorFlow、PyTorch、scikit-learn、NumPy 的精确版本号。这三者必须全部准确存在于线上 Web 服务器上。

**为什么依赖管理在 ML 里尤其棘手？**
1. **极难保证环境一致（Hard to make consistent）**：开发环境和线上服务器的库版本很容易出现偏差。
2. **极难同步更新（Hard to update）**：升级一个环境的依赖，就必须同步更新所有环境。
3. **ML 框架迭代极快，小版本变动都可能改变模型行为**：甚至仅仅切换一个 TensorFlow 小版本，就可能改变模型输出。

**两大应对策略**：
1. **约束模型本身的依赖（Constrain the dependencies for your model）**：把模型导出成与框架无关的标准格式（如 ONNX）。
2. **使用容器（Use containers）**：把整个推理程序连同所有依赖打包进容器（如 Docker）。

### 策略一：开放神经网络交换格式 ONNX

![ONNX 的愿景与现实局限](slides/26_onnx_promise_reality.webp)

- **愿景（The promise）**：**ONNX（Open Neural Network Exchange）**希望成为神经网络的通用互操作标准——“用任何语言/框架定义网络，在任何推理框架和硬件上一致运行”。（页底引用链接：`https://git.github.com/sayakpaul/ml-deployment-k8s-fastapi/`）
- **现实（The reality）**：由于底层深度学习框架更新太快，**转换层（translation layer）经常出现 bug**，很多时候反而制造了比解决的更多的问题。
- **另一大未解难题——非框架代码（non-library code）**：机器学习推理里往往包含大量特征变换、图像预处理等逻辑，它们很多时候是以普通 Python 函数写在 PyTorch/TensorFlow 计算图外面的。**ONNX 这类纯计算图标准并不擅长处理这些外部预处理代码**。

---

## 8. 构建模型服务（三）：容器化（Docker）与 ML 封装工具

（18:26 – 24:40）

![使用容器 Docker 管理依赖的四部分内容](slides/27_docker_overview.webp)

于是我们进入第二种、也是目前最主流的依赖管理策略：**使用容器（Docker）**。Josh 分四步讲清 Docker 的核心概念：
1. **Docker vs 虚拟机（VM）**
2. **Dockerfile 与分层镜像（layer-based images）**
3. **DockerHub 与生态体系**
4. **面向 ML 的 Docker 简化封装工具**

### Docker vs 虚拟机（VM）：去掉 Guest OS，实现轻量化

![VM 与 Docker Container 架构对比图：去掉 Guest OS 变得轻量](slides/28_docker_vs_vm.webp)

- **虚拟机（VM）**：在物理服务器（Server）和宿主机操作系统（Host OS）之上运行 Hypervisor，每个应用都必须打包一整套完整的**客户机操作系统（Guest OS）**加上 Bins/Libs 和 App。因为操作系统本身代码量庞大、运行开销极高，所以 VM 非常笨重。
- **容器（Container / Docker）**：**直接去掉了每个实例里重复的 Guest OS**！在 Host OS 上运行轻量级的 **Docker Engine**，每个容器只打包应用自身及其必需的二进制文件与依赖库（Bins/Libs + App）。（页底参考：`https://medium.freecodecamp.org/a-beginner-friendly-introduction-to-containers-vms-and-docker-79a9e3e119b`）

### 轻量化带来的架构范式转变：按离散任务拆分容器

![轻量带来重度使用：一个 Web 应用拆分为四个独立容器](slides/29_docker_lightweight_heavy_use.webp)

因为容器足够轻，工程实践不再像 VM 时代那样把所有东西塞进一台机器，而是**为每一个离散任务单独起一个容器**。例如一个典型的 Web 应用可能会拆成 **4 个独立容器**（全部共享底层 Kernel）：
- **Web server**（如 Debian + Java + Tomcat）
- **Database**（如 Ubuntu + MySQL + PHP）
- **Job queue**（任务队列）
- **Worker**（后台工作进程，如 Alpine + Static Binary）

每个模块职责不同、依赖不同、未来扩缩容策略也不同，拆成独立容器后，再交由容器编排系统协同调度。（页底参考：`https://www.docker.com/what-container`）

### Dockerfile、镜像分层与 docker run 流程

![Dockerfile 代码示例、Build/Push/Pull 流程与 docker run 终端输出](slides/30_dockerfile_and_docker_run.webp)

Docker 容器通过编写 **Dockerfile** 来定义构建步骤。屏幕左侧展示了完整的官方示例 Dockerfile（注：最后一行左下角被讲者摄像头部分遮挡，完整命令为 `CMD ["python", "app.py"]`）：

```dockerfile
# Use an official Python runtime as a parent image
FROM python:2.7-slim

# Set the working directory to /app
WORKDIR /app

# Copy the current directory contents into the container at /app
ADD . /app

# Install any needed packages specified in requirements.txt
RUN pip install --trusted-host pypi.python.org -r requirements.txt

# Make port 80 available to the world outside this container
EXPOSE 80

# Define environment variable
ENV NAME World

# Run app.py when the container launches
CMD ["python", "app.py"]
```

Josh 顺口调侃了一句“希望你现在已经不用 Python 2.7 了”，但步骤非常清晰：基于父镜像（`FROM`）、设置工作目录（`WORKDIR`）、拷贝代码（`ADD`）、安装依赖（`RUN pip install`）、暴露端口（`EXPOSE`）、设置环境变量（`ENV`）、指定启动命令（`CMD`）。

屏幕右侧展示了 **Build Image → Push Image → Docker Registry/Hub → Pull Image** 的流转过程，以及运行容器的典型终端输出：

```bash
$ docker run -p 4000:80 gordon/get-started:part2
Unable to find image 'gordon/get-started:part2' locally
part2: Pulling from gordon/get-started
10a267c67f42: Already exists
f68a39a6a5e4: Already exists
9beaffc0cf19: Already exists
3c1fe835fb6b: Already exists
4c9f1fa8fcb8: Already exists
ee7d8f576a14: Already exists
fbccdcced46e: Already exists
Digest: sha256:0601c866aab2adcc6498200efd0f754037e909e5fd42069adeff72d1e2439068
Status: Downloaded newer image for gordon/get-started:part2
 * Running on http://0.0.0.0:80/ (Press CTRL+C to quit)
```

如果本地没有该镜像，`docker run` 会自动从连接的镜像仓库（Docker Hub 或云厂商私有仓库）拉取各层（已有层直接复用 `Already exists`）并在本地以**与线上服务器完全一致的环境**运行起来。

### Docker 架构分离与强大生态

![Docker 生态架构图：Client、DOCKER_HOST 与 Registry 三层分离](slides/31_docker_ecosystem.webp)

Docker 由三个解耦的组件构成（参考 `https://docs.docker.com/engine/docker-overview`）：
1. **Client（客户端）**：运行在开发者笔记本上，负责发出 `docker build`、`docker pull`、`docker run` 指令。
2. **DOCKER_HOST（宿主机，运行 Docker daemon）**：实际执行镜像构建与容器运行；它可以在你本机，也可以部署在算力和存储更强的远程服务器上。
3. **Registry（镜像仓库）**：集中存放公有或私有镜像（如 DockerHub）。

这种分离让你既不受限于笔记本算力，又能直接复用全球社区维护的现成基础镜像——很多时候入门甚至不需要自己从头写镜像，直接拉一个现成镜像改改就能用；私有镜像也同样可以存放在仓库中。

![Docker 流行度增长曲线：2014 年 1M 到 2017 年 12B 次拉取](slides/32_docker_pulls_popularity.webp)

凭借轻量与生态优势，Docker 已成为事实上的行业标准（near ubiquitous）。屏幕上的官方增长曲线展示了 2013–2017 年容器镜像拉取量（Pulls）的爆发式增长（纵轴 1,000,000,000 至 12,000,000,000）：
- **2014**：**1M PULLS**（伴随 `libcontainer`）
- **2015**：**1B PULLS**（伴随 `libnetwork`、`Notary`、`runC`）
- **2016**：**6B PULLS**（伴随 `HyperKit, VPNKit, DataKit`、`SwarmKit`、`InfraKit`）
- **2017**：**12B PULLS**（伴随 `containerd`、`LinuxKit`）
- 来源：`https://www.docker.com/what-container#/package_software`

### 面向 ML 的 Docker 简化封装工具：Cog、BentoML、Truss

![简化 ML 容器打包的三个开源工具：Cog、BentoML 与 Truss 的配置与代码示例](slides/33_docker_ml_wrappers.webp)

虽然 Docker 入门并不像听起来那么难，但仍有一定学习曲线。如果只做 ML 部署，有没有更省事的办法？Josh 重点推荐了三个开源工具：**Cog**、**BentoML** 和 **Truss**。它们都由模型托管服务商开源，既能无缝对接各自平台，也能把你的模型与依赖**打包成标准 Docker 容器**，让你部署到任何地方。

它们的共同设计模式都包含两部分：**（1）标准化封装 `model.predict` 推理接口**；**（2）用一份简洁的 YAML 文件声明系统与 Python 依赖**，替代手写繁琐的 Dockerfile。屏幕展示的三份真实配置与代码如下：

1. **Cog（Containers for machine learning，Replicate 开源）**
   - `cog.yaml`：
```yaml
build:
  gpu: true
  system_packages:
    - "libgl1-mesa-glx"
    - "libglib2.0-0"
  python_version: "3.8"
  python_packages:
    - "torch==1.8.1"
predict: "predict.py:Predictor"
```
   - `predict.py`（注：左下角局部被讲者摄像头遮挡，结构为继承 `BasePredictor` 并实现 `setup` 与 `predict`）：
```python
from cog import BasePredictor, Input, Path
import torch

class Predictor(BasePredictor):
    def setup(self):
        """Load the model into memory to make running multiple predictions efficient"""
        self.model = torch.load("./weights.pth")

    # The arguments and types the model takes as input
    def predict(self,
          image: Path = Input(title="Grayscale input image")
    ) -> Path:
        """Run a single prediction on the model"""
        processed_image = preprocess(image)
        output = self.model(processed_image)
        return postprocess(output)
```

2. **BentoML（Building a Bento）**
   - 通过 `bentofile.yaml` 将源码、模型与依赖打成自包含的 `bento` 归档：
```yaml
service: "service:svc"  # Same as the argument passed to `bentoml serve`
labels:
    owner: bentoml-team
    stage: dev
include:
- "*.py"  # A pattern for matching which files to include in the bento
python:
    packages:  # Additional pip packages required by the service
    - scikit-learn
    - pandas
```

3. **Truss（Baseten 开源）**
   - Python 一键序列化打包并测试推理：
```python
!pip install --upgrade scikit-learn truss

import truss
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

# Load the iris data set
iris = load_iris()
data_x = iris['data']
data_y = iris['target']

# Train the model
rfc = RandomForestClassifier()
rfc.fit(data_x, data_y)

# Create the Truss (serializing & packaging model)
tr = truss.mk_truss(rfc, target_directory="iris_rfc_truss")

# Serve a prediction from the model
tr.server_predict({"inputs": [[0, 0, 0, 0]]})
```
   - 自动生成的依赖描述 YAML：
```yaml
model_framework: sklearn
model_metadata:
  model_binary_dir: model
  supports_predict_proba: true
python_version: py39
requirements:
- scikit-learn==1.0.2
- threadpoolctl==3.0.0
- joblib==1.1.0
- numpy==1.20.3
- scipy==1.7.3
```

---

## 9. 构建模型服务（四）：单机推理性能优化

（24:40 – 33:18）

![单机推理性能优化的 8 个核心主题](slides/34_single_machine_perf_agenda.webp)

解决完接口和依赖后，下一步是**如何让单台机器上的模型推理更快、更高效**。Josh 对 8 个核心主题做了一次“旋风式巡礼”：
1. GPU or no GPU?
2. Concurrency（并发）
3. Model distillation（模型蒸馏）
4. Quantization（量化）
5. Caching（缓存）
6. Batching（批处理）
7. Sharing the GPU（多模型共享 GPU）
8. Libraries（专业推理服务库）

### 9.1 GPU 还是 CPU？（GPU or no GPU?）

![GPU 推理的优缺点对比](slides/35_gpu_or_no_gpu.webp)

- **GPU 的优点（GPU pros）**：
  - 很可能与训练阶段使用的硬件一致，避免跨硬件转换带来的意外。
  - 在模型极大、batch size 调优充分、流量极高的极限情况下，**通常能达到更高的吞吐量（throughput）**。
- **GPU 的缺点（GPU cons）**：
  - **部署配置更复杂（More complex to set up）**：Web 服务界在 CPU 上已经摸索出极成熟的路径，GPU 推理则远没那么顺畅。
  - **几乎总是更贵（Often more expensive）**。

![核心强调页：模型在 GPU 上训练，绝不意味着推理必须用 GPU](slides/36_trained_on_gpu_not_serve_on_gpu.webp)

Josh 用整页蓝底大字强调了一个业界最常见的误区：**“Just because your model was trained on a GPU, it does not mean you need to serve it on a GPU.”（仅仅因为你的模型是在 GPU 上训练的，绝不意味着你必须把它部署在 GPU 上做推理。）** 尤其是早期版本，务必认真评估是否真的需要 GPU，**很多时候 CPU 就能以低得多的成本跑出极高吞吐**。

### 9.2 并发（Concurrency）与线程调优

![并发推理与 Roblox 博客代码示例：torch.set_num_threads(1)](slides/37_concurrency_roblox_bert.webp)

- **是什么（What?）**：在同一台宿主机上，不是只跑一个模型副本，而是**在不同的 CPU 或 CPU 核心上并行运行多个模型副本**。
- **怎么做（How?）**：**务必小心线程调优（Be careful about thread tuning）**！必须明确告诉 PyTorch 每个副本只使用多少线程，否则多个 PyTorch 进程/副本会在同一台机器上疯狂争抢 CPU 线程，导致性能暴跌。
- **经典案例**：**Roblox 工程博客**（`https://blog.roblox.com/2020/05/scaled-bert-serve-1-billion-daily-requests-cpus/`）详细介绍了他们如何**仅靠 CPU 就把 BERT 扩展到每天服务 10 亿次请求（1 billion daily requests）**，且发现比用 GPU 更简单、更具性价比。屏幕摘录的核心代码片段：
```python
import torch

class BertModelInference:
    def __init__(self, model_path, do_quantize=False):

        # Omitting code that loads the Bert model, for clarity

        torch.set_num_threads(1)

    def predict(self, message: str) -> List[float]:
        # Omitting code that calls the Bert model, for clarity
        ...
```

### 9.3 模型蒸馏（Model Distillation）

![模型蒸馏定义、实践现状与 DistilBERT 例外](slides/38_model_distillation.webp)

- **是什么（What?）**：当你训练出一个体积庞大、效果出色但推理昂贵的大模型（教师模型）后，**训练一个小模型（学生模型）去模仿大模型的输出行为**，把大模型的知识压缩进小模型——通常小模型从头训练很难达到同等精度，但通过模仿教师模型却能做到。
- **怎么做（How?）**：
  - 课件推荐参考指南：`https://heartbeat.fritz.ai/research-guide-model-distillation-techniques-for-deep-learning-4a1008f1c0eb`。
  - **实践忠告**：自己从头做蒸馏往往非常挑剔难调（finicky），在生产中**实际自己动手做的并不频繁**。
  - **重要例外**：直接使用社区已经预训练好的**现成蒸馏版热门模型**，例如 **DistilBERT**，只需付出极小的精度代价就能换来大幅速度与体积优势。

### 9.4 量化（Quantization）与 Hugging Face Optimum

![量化定义、PyTorch/TFLite 内置支持与量化感知训练 QAT](slides/39_quantization.webp)

- **是什么（What?）**：不再用训练时的全精度 64-bit 或 32-bit 浮点数（FP64/FP32）执行所有矩阵乘法，而是将部分或全部算子降到更低精度的数值表示——例如 **16-bit 浮点数（FP16）**甚至 **8-bit 整数（INT8）**。
- **权衡**：会带来一定的精度损失（accuracy tradeoffs），但实践中往往**精度损失极小而性能收益巨大**，非常划算。
- **怎么做（How?）**：
  - **不要自己造轮子**，直接使用 **PyTorch**、**Hugging Face** 和 **TensorFlow Lite** 内置的量化工具（参考 `https://pytorch.org/blog/introduction-to-quantization-on-pytorch/`）。
  - **尽早在训练阶段就考虑量化**：使用**量化感知训练（Quantization-Aware Training, QAT）**，在训练时就模拟量化误差，通常比训练完再做训练后量化（PTQ）精度更高。

![量化工具：Hugging Face Optimum 对 ONNX Runtime 与 Intel Neural Compressor 的支持矩阵](slides/40_quantization_optimum_tools.webp)

Josh 特别点名推荐了 Hugging Face 较新推出的 **🤗 Optimum** 扩展库（如果你本来就在用 Hugging Face 模型，几乎没有不试的理由）。屏幕上的功能支持对照表如下：

| Features | ONNX Runtime | Intel Neural Compressor |
| --- | --- | --- |
| Post-training Dynamic Quantization（训练后动态量化） | ✅ | ✅ |
| Post-training Static Quantization（训练后静态量化） | ✅ | ✅ |
| Quantization Aware Training (QAT)（量化感知训练） | Stay tuned! 🌟 | ✅ |
| Pruning（剪枝） | N/A | ✅ |

### 9.5 缓存（Caching）

![缓存定义与 Python functools.cache 文档示例](slides/41_caching_functools.webp)

- **是什么（What?）**：对于很多 ML 模型，用户请求的输入分布极度不均匀，**某些高频输入会反复出现**。与其每次都昂贵地跑一遍神经网络前向传播，不如**先查缓存，命中直接返回**。
- **怎么做（How?）**：
  - 缓存系统可以做得非常复杂精巧，但**最基础的用法极其简单**——直接用 Python 标准库的 `functools` 给预测函数加一个装饰器。
  - **Roblox 每天 10 亿次 BERT CPU 推理的博客里，缓存也是极其关键的一环**。
  - 屏幕展示了 Python 3.9 新增的 `@functools.cache(user_function)`（等价于 `lru_cache(maxsize=None)`，因无需淘汰旧值而比限容的 `lru_cache()` 更小更快）官方文档示例：
```python
@cache
def factorial(n):
    return n * factorial(n-1) if n else 1

>>> factorial(10)      # no previously cached result, makes 11 recursive calls
3628800
>>> factorial(5)       # just looks up cached value result
120
>>> factorial(12)      # makes two new recursive calls, the other 10 are cached
479001600
```

### 9.6 动态批处理（Batching）

![Batching 原理与工程难点：吞吐/延迟权衡与超时截断](slides/42_batching.webp)

- **为什么单条推理时 GPU 往往没比 CPU 快多少？**：与训练阶段动辄大 batch 不同，在线推理默认是 **`batch_size = 1`**（来一个请求算一个），根本喂不饱 GPU 的并行算力。
- **是什么（What?）**：**把并发到达的多个独立用户请求攒成一个 batch**，一次性喂给模型（尤其是 GPU）并行算完，再把结果拆分分别返回给对应用户，从而大幅提升吞吐量。
- **工程难点（How?）**：
  1. **需要精调 batch size**：batch 越大吞吐越高，但攒够一个 batch 的等待时间越长、用户端延迟越高，必须在吞吐与延迟之间做权衡。
  2. **必须有超时短路机制（shortcut if latency becomes too long）**：比如平时流量高，0.1 秒就能攒够 128 条输入；但流量低谷时可能等满 1 秒还攒不够。绝不能让用户干等其他用户发请求，必须设定最大等待时间强行提前触发推理。
  3. **结论**：自己从头写一套动态批处理非常复杂，**不要自己实现**，直接用现成的 GPU 推理服务库。

### 9.7 多模型共享 GPU（Sharing the GPU）

![Sharing the GPU：单模型吃不满显存与算力时在同一张 GPU 上运行多个模型](slides/43_sharing_gpu.webp)

- **是什么（What?）**：在在线推理的 batch size 下，单个模型往往用不完一整张 GPU 的显存或算力（或者系统大部分时间都在等网络请求）。既然如此，何不**在同一张 GPU 上同时部署多个模型服务**？
- **怎么做（How?）**：自己手写 GPU 共享极难，同样**应该直接选用开箱即用支持多模型共享的推理服务框架**。

### 9.8 GPU 模型推理服务库（Model Serving Libraries）

![四大 GPU 模型推理服务库架构图：TensorFlow Serving、NVIDIA Triton、Ray Serve、TorchServe](slides/44_model_serving_libraries.webp)

上面提到的动态批处理、GPU 共享等脏活累活，都已经被成熟的推理服务库封装好了。屏幕展示了四个核心工具的架构图：
1. **TensorFlow Serving**（Client ↔ Servable handler ↔ Model manager with version policies ↔ Model loader ↔ Model source）：与 Google Cloud 生态深度集成。
2. **TorchServe**（Frontend 含 Management API、Inference API、Optional request batching；Backend 含多个 Worker process 与 Model store）：PyTorch 官方方案。
3. **NVIDIA Triton Inference Server**（支持 HTTP/gRPC、Per-Model Scheduler Queues、多框架后端 TensorRT / TensorFlow / ONNX / PyTorch / Custom、多 GPU + CPU）：**功能最强大**，追求极致高吞吐的企业最常用，但**上手门槛也最高**。
4. **Ray Serve**（Anyscale / Ray 生态）：**如果想动手试验，建议从 Ray Serve 或你所用深度学习框架对应的官方 Serving 工具（TF Serving / TorchServe）开始**，门槛低得多。

---

## 10. 构建模型服务（五）：水平扩展——Kubernetes 与 Serverless

（33:18 – 38:53）

单机优化到极致后，只要用户量足够大，一台机器终究扛不住。这时就需要**水平扩展（Horizontal scaling）**。

![水平扩展定义与两种主流实现方式：容器编排与 Serverless](slides/45_horizontal_scaling.webp)

- **是什么（What?）**：单机流量过载时，把流量拆分到多台机器上处理。
- **怎么做（How?）**：在多台机器上运行多个相同的模型服务副本，前端架设**负载均衡器（load balancer）**分发流量。
- **实践中的两种主流方案**：
  1. **容器编排（Container orchestration，即 Kubernetes / k8s）**
  2. **无服务器架构（Serverless，如 AWS Lambda）**

### 10.1 容器编排：Kubernetes 与 ML 部署框架

![从传统部署、虚拟化、单机容器到 Kubernetes 集群编排的演进](slides/46_container_orchestration_k8s.webp)

前面讲 Docker 时，单个 Docker Host 负责管理单台服务器上的容器；但当你要跨多台机器水平扩展成百上千个容器时，就需要 **Kubernetes（k8s）** 来跨机协调调度（屏幕上展示了从 Traditional Deployment → Virtualized Deployment → Container Deployment → Kubernetes Deployment 的四代架构演进）。

Josh 给出了非常实在的建议：**如果你对分布式基础设施感兴趣，k8s 非常值得学；但如果你的唯一目标只是把 ML 模型部署上线，从零深啃 k8s 往往属于过度设计（overkill）。**

![构建在 Kubernetes 之上的 ML 部署框架：KFServing 与 Seldon Core](slides/47_k8s_ml_frameworks.webp)

业界有两个主流的、架在 k8s 之上的 ML 专用部署框架，能大幅降低 k8s 上部署模型的难度：
- **KFServing（Kubeflow Serving，后演进为 KServe）**：底层基于 Kubernetes + Istio + Knative，支持 PyTorch、TensorFlow、XGBoost、ONNX、scikit-learn 等框架。
- **Seldon Core**：支持编排简单或复杂的推理图（Inference Graph，如 Router → Model / Combiner / Transformer）。

但即便用了 KFServing 或 Seldon Core，你依然要自己承担大量底层基础设施运维工作。

### 10.2 无服务器架构（Serverless）：模型服务的推荐起点

![Serverless 工作原理：打包为 zip 或 Docker 容器部署到 AWS Lambda，标注 Start here!](slides/48_serverless_how_start_here.webp)

**Serverless（无服务器函数）**拿掉了绝大部分基础设施运维负担，**极其适合机器学习模型服务**：
- **工作方式**：把应用代码和依赖打包成 `.zip` 文件或 **Docker 容器**，暴露**单个入口函数（single entry point function）**——在 ML 场景里几乎就是 `model.predict`。
- **全托管扩缩容**：部署到 **AWS Lambda**（或 Google Cloud Functions、Azure Functions）后，云平台接管一切——**瞬时扩展到 10,000+ requests/sec**、负载均衡、容错全部自动完成。
- **按实际计算时长计费（Only pay for compute-time）**：传统 Web 服务器只要开着就要 24 小时付费；而 Serverless 只在真正执行推理时计费。如果你的模型每天只在白天 8 小时有流量，剩下 16 小时零费用。
- **Josh 的强烈推荐**（屏幕上用大号蓝色五角星标注 **Start here!**）：**一旦走出原型阶段，如果你不是基础设施专家、想快速上线生产级模型服务，Serverless 是首选起点！**

![梗图：如果你压根没有服务器，你的服务器就永远不会宕机](slides/49_serverless_meme.webp)

（屏幕配了一张经典梗图：“YOUR SERVERS CAN'T GO DOWN IF YOU DON'T HAVE ANY”。）

### Serverless 的六大局限（Cons）

![Serverless 的六个缺点列表](slides/50_serverless_cons.webp)

Serverless 并非银弹，存在 6 个明显短板：
1. **部署包体积受限（Limited size of deployment package）**：虽然近年上限有所放宽，但超大模型依然可能撞上限额。
2. **冷启动延迟（Cold start）**：因为 Serverless 会缩容到 0 实例以省钱，长期无流量后突然来第一个请求时，拉起容器加载模型可能需要**数秒甚至数分钟**（热起来之后后续请求就快了）。
3. **难以构建复杂模型流水线（Can be challenging to build pipelines of models）**：多模型串联编排在 Serverless 上写起来很别扭。
4. **几乎没有状态管理（Little to no state management）**：例如需要内存缓存（caching）时，无状态函数很难直接维护。
5. **部署与发布工具链较弱（Limited deployment tooling）**：灰度发布、版本回滚等配套不如成熟容器平台完备。
6. **仅支持 CPU 且执行时间受限（CPU-only, limited execution time）**：单次调用通常限制在几秒到几分钟内，且传统 Serverless 平台（如 AWS Lambda）**不提供 GPU**。

### 离 Serverless GPU 还有多远？

![两家 Serverless GPU 推理创业公司：Banana 与 Pipeline](slides/51_serverless_gpus.webp)

Josh 指出，“Serverless 只能跑 CPU”这个限制不会永远存在，2022 年已经出现主打 **Serverless GPU 推理**的早期创业公司，如果你需要 GPU 推理又不想自己管 GPU 机器，值得关注：
- **Banana**：主打 “Serverless GPUs for Inference — Host your machine learning models on serverless GPUs with ease”。
- **Pipeline**：主打 “Serverless GPU inference for ML models — Pay-per-millisecond API to run ML in production”（按毫秒计费）。

---

## 11. 构建模型服务（六）：模型发布（Rollouts）与托管方案（SageMaker 等）

（38:53 – 43:28）

### 11.1 模型发布（Model Rollouts）：灰度、回滚、分流与影子流量

![Model rollouts 核心定义与四项关键能力](slides/52_model_rollouts.webp)

- **Serving vs Rollouts 的区分**：**Serving（服务化）**解决的是“如何让模型能响应线上请求”；**Rollouts（发布）**解决的是“如何安全地管理和更新这些线上服务”。
- **生产发布必备的四项能力**：
  1. **渐进式灰度发布（Roll out gradually / Canary 金丝雀发布）**：用 v(n+1) 替换 v(n) 时，不要一把全切流量，而是先切 **1% → 10% → 50% → 100%**，确认无误再全量。
  2. **瞬时回滚（Roll back instantly）**：一旦在 10% 灰度流量上发现报错激增或用户体验变差，能立刻一键切回旧版本。
  3. **多版本流量切分（Split traffic between versions）**：既是灰度前提，也是做 **A/B 测试**的基础。
  4. **部署模型流水线与影子流量（Shadow deployment）**：让新模型接收与主模型相同的线上真实输入并算出预测，但**不把结果返回给用户**，先在后台观察输出是否合理，验证通过再放量。

Josh 提醒：模型发布是一个极具挑战性的基础设施难题，超出本讲深入展开的范围；好消息是，**你用的托管服务（managed options）或公司基础设施团队往往已经帮你把这一层包圆了**。

### 11.2 托管方案全景（Managed Options）

![托管模型服务全景分类：云厂商、端到端 ML 平台与创业公司](slides/53_managed_options.webp)

如果你不想自己折腾扩展与发布，托管服务分为三大阵营：
1. **云厂商（Cloud providers）**：**Google AI（Vertex AI）**、**Amazon SageMaker**、**Azure Machine Learning**。如果你本来就深度绑定某家云，优先考察自家方案。
2. **端到端 ML 平台（End-to-end ML platforms）**：**Databricks**、**DataRobot**。
3. **专注 ML 部署的创业公司（Startups）**：
   - 偏**开发者体验（DX）**：**Cortex**（Josh 提到近期已被 **Databricks 收购**，未来会融入 Databricks 体系）、**BentoML**（如果你讨厌 SageMaker 的开发体验，值得一看）。
   - 兼顾易用与**极致推理性能**：**Banana**、**Seldon**、**Neural Magic**。

### 11.3 深入剖析 AWS SageMaker（Double-click on Sagemaker）

![SageMaker 部署 Hugging Face 模型的代码示例](slides/54_sagemaker_deploy_code.webp)

作为最流行的托管方案，Josh 专门拆解了 **Amazon SageMaker**。它的**快乐路径（happy path）**是你的模型属于主流支持格式（如 Hugging Face 或 scikit-learn）——此时甚至**不需要自己写 Dockerfile**，只需把普通类换成 SageMaker 封装类，一行 `.deploy()` 即可上线：

```python
from sagemaker.huggingface import HuggingFace

############ pseudo code start ############

# create Hugging Face Estimator for training
huggingface_estimator = HuggingFace(....)

# start the train job with our uploaded datasets as input
huggingface_estimator.fit(...)

############ pseudo code end ############

# deploy model to SageMaker Inference
predictor = hf_estimator.deploy(initial_instance_count=1, instance_type="ml.m5.xlarge")

# example request: you always need to define "inputs"
data = {
   "inputs": "Camera - You are awarded a SiPix Digital Camera! call 09061221066 fromm landline. Delive..."
}

# request
predictor.predict(data)
```

（注：页面顶部提示，若使用 Hugging Face `Trainer`，需把 `tokenizer` 传给 `Trainer`，这样调用 `trainer.save_model()` 时会自动连同 tokenizer 一起保存，确保训练后能直接部署。）

Josh 对 SageMaker 的客观评价：
- **过去口碑不佳，但现在做推理其实很好用**：既支持部署到**常驻独立实例**（如上面的 `ml.m5.xlarge`），也支持部署到 **Serverless 实例**。
- **主要短板一（自定义容器不够友好）**：一旦超出标准 Hugging Face / scikit-learn 范式，你还是得自己打包容器，而 SageMaker 部署自定义容器的接口体验没那么直觉。
- **主要短板二（价格溢价）**：

![SageMaker 成本对比：比裸 EC2 贵约 50-100%，Serverless 版仅比 Lambda 贵约 20%](slides/55_sagemaker_cost.webp)

- **常驻实例**：视机型而定，**比裸租 AWS EC2 贵约 50%–100%**。
- **Serverless 实例划算得多**：**只比原生 AWS Lambda 贵约 20%**。如果你本来就打算走 Serverless，又已经在 AWS 上，多付 20% 溢价换取顺畅得多的 ML 部署体验非常值得考虑。

---

## 12. 构建模型服务核心结论

（43:28 – 44:33）

![构建模型服务的四条核心总结](slides/56_model_service_takeaways.webp)

Josh 把整个云端模型服务章节浓缩为 **4 条黄金结论**：
1. **如果用 CPU 推理，靠多起几台服务器水平扩展或直接用 Serverless 通常就完全够用**（而且你大概率并不需要 GPU 推理）。
2. **只要能用 CPU 扛住，且流量呈波峰波谷状（spiky，如白天忙晚上闲）或总流量不高（low-volume），Serverless 就是首选**。
3. **如果你已经在 AWS 上，SageMaker 是非常稳妥的起步方案**；虽然规模上来后会变贵，但等成本真的成为痛点时再迁移也来得及。
4. **如果确实必须上 GPU 推理，千万别自己手搓，直接用 TensorFlow Serving、NVIDIA Triton 或 TorchServe**，既省时间性能又好；同时持续关注 Serverless / 按需 GPU 推理创业公司，它们可能会彻底改写 GPU 推理的性价比公式。

---

## 13. 第三步：是否迁移到边缘端（Edge Deployment）？

（44:33 – 48:00）

![第三步章节页：是否迁移到边缘端？](slides/57_step3_move_to_edge.webp)

如果连云端模型服务都满足不了需求，才进入第三步：**把模型彻底从 Web 服务器移出去，推到用户手边的终端设备（Edge）上运行**。

### 什么时候才应该考虑边缘部署？

![何时考虑边缘部署：刚性场景与延迟/精度权衡](slides/58_when_consider_edge.webp)

1. **显而易见的刚性需求（Sometimes, it's obvious）**：
   - **没有可靠的网络连接**：例如在沙漠里行驶的自动驾驶汽车、离线机器人。
   - **极其严格的数据安全与隐私要求**：例如在 Apple 设备上运行，用户数据绝对不能离开终端上传到云端服务器。
2. **非刚性场景下的权衡（Otherwise）**：
   - 终端用户体验同时受**模型精度（accuracy）**和**响应延迟（latency）**影响。
   - 总延迟由两部分构成：**网络往返耗时（network roundtrip） + 模型推理耗时（model prediction time）**。
   - **只有当你把优化云端模型推理耗时的所有手段都用尽了**（或者延迟 SLA 严苛到光网络往返就超标了），才应该考虑迁移到边缘端——因为边缘部署会引入大量 Web 开发中完全不存在的复杂度。

### 边缘预测的架构与优缺点

![Edge prediction 架构图：模型直接运行在 Client 设备本地](slides/59_edge_prediction_arch.webp)

在 **Edge prediction** 架构中，模型直接跑在 **Client（本地客户端）** 上：**先把模型权重下发到客户端设备，由客户端直接加载并在本地执行推理**。

![Edge deployment 优缺点对比表](slides/60_edge_deployment_pros_cons.webp)

**优点（Pros）**：
1. **最低延迟（Lowest-latency）**：彻底省去网络往返，带来极致交互响应。
2. **无需联网（Does not require an internet connection）**：适合机器人、车载等离线设备。
3. **极高的数据安全性（Data security）**：推理所需数据永远不离开用户设备。
4. **“免费”扩展（Scale comes "for free"）**：每个用户都自带算力硬件来跑推理，服务端几乎不用为并发推理扩缩容发愁。

**缺点（Cons）**（同样极其沉重）：
1. **硬件资源极度受限**：习惯了在多卡 GPU 服务器上跑模型的人，第一次把模型往手机或嵌入式芯片上塞时往往会大受震撼。
2. **工具链不成熟、功能残缺**：移动端和嵌入式框架远不如云端 TensorFlow / PyTorch 完整，更难用、更容易踩 bug。
3. **模型更新极难（Difficult to update models）**：Web 部署你可以秒级全量修复 bug；而边缘端权重散落在百万用户的设备上，用户未必及时升级，版本管理非常棘手。
4. **监控与排障极难（Difficult to monitor and debug when things go wrong）**：因为用户原始输入数据留在终端没传回服务器，模型线上出错时你连复现数据都看不到。

---

## 14. 边缘部署框架全景

（48:00 – 50:45）

选择哪个边缘框架，同时取决于**你用什么框架训练模型**以及**你要部署到什么目标硬件**。Josh 按目标设备类型快速梳理了主流选项：

### 1. NVIDIA 设备 → TensorRT

![边缘部署工具：NVIDIA TensorRT 架构图](slides/61_edge_tool_tensorrt.webp)

- 只要目标硬件是 **NVIDIA GPU** 或 **NVIDIA 边缘计算设备（如 Jetson）**，**NVIDIA TensorRT** 基本就是标准答案（课件注：Model optimizer and inference runtime for TensorFlow + NVIDIA devices，图展示了从 CNN/Transformer/RNN 经过水平/垂直算子融合、混合精度、逐点融合、内核自动调优到 Graph Runtime 的优化流水线）。

### 2. 手机单平台 → CoreML（iOS）与 ML Kit（Android）

![边缘部署工具：Apple CoreML 与 Google ML Kit](slides/62_edge_tool_coreml_mlkit.webp)

如果你明确只面向单一手机操作系统，优先用平台原厂方案：
- **Apple CoreML**：发布于 Apple WWDC 2017，**仅支持推理（Inference only）**，深度整合 Apple 生态（Vision、Natural Language、GameplayKit，底层调用 Accelerate/BNNS 与 Metal Performance Shaders），参考 `https://coreml.store/`。
- **Google ML Kit**：发布于 Google I/O 2018，支持云端 API 或端侧运行，内置常用预训练模型，也支持上传自定义 **TensorFlow Lite** 模型。

### 3. 跨 iOS & Android 的 PyTorch 方案 → PyTorch Mobile

![边缘部署工具：PyTorch Mobile 工作流](slides/63_edge_tool_pytorch_mobile.webp)

- 如果你用 PyTorch 训练，又希望同时覆盖 **iOS 和 Android**，可以采用 **PyTorch Mobile**（通过 TorchScript 序列化并优化，分别集成到 Android JNI/Java 或 iOS Objective-C/C++ 运行时）。

### 4. 跨手机与通用嵌入式设备的 TensorFlow 方案 → TensorFlow Lite（TFLite）

![边缘部署工具：TFLite 面向手机与边缘设备](slides/64_edge_tool_tflite.webp)

- **TFLite** 不仅支持手机（iOS/Android），还广泛支持既非手机也非 NVIDIA 的各类嵌入式/微控制器边缘设备（工作流：Pick a model → Convert via TFLite Converter → Deploy → Optimize）。

### 5. 浏览器端推理 → TensorFlow.js

![边缘部署工具：TensorFlow.js 浏览器端推理](slides/65_edge_tool_tfjs.webp)

- 如果出于性能、零服务端成本或隐私考虑，想把模型直接跑在**用户浏览器**里，**TensorFlow.js** 是主力选择（Josh 表示截至 2022 年尚未看到特别成熟的 PyTorch 浏览器端部署方案）。

### 6. 跨框架、跨硬件的统一编译运行时 → Apache TVM

![边缘部署工具：Apache TVM 统一中间表示与多后端运行时架构](slides/66_edge_tool_apache_tvm.webp)

面对上面碎片化的“训练框架 × 目标硬件”矩阵（甚至有些格子根本没现成工具，比如把 PyTorch 跑到非手机的嵌入式芯片上），**Apache TVM** 试图打造一个**既不绑定训练框架、也不绑定目标硬件的统一推理编译运行时**（“一次构建，到处运行”）：
- 上层接各类框架模型，经由 **Unified IR（`IRModule` 高层可微函数 + `TensorIR`）** 与 **Learning-based AutoScheduling（基于学习的自动调度）**，下层编译到 LLVM、C、CUDA/Metal/OpenCL/Vulkan/ROCm、WASM/WebGPU 或自定义后端，在 CPU、DSP、微控制器、GPU、浏览器 WASM VM、VTA 及自定义 NPU 上以极小可移植运行时（C/Java/Rust/Go/JS/C++）执行。
- 现状：已有一定采用度，但距成为全行业标准还有相当距离；如果你的业务必须覆盖五花八门的异构硬件，值得深入考察。

### 7. 值得持续关注的新兴生态（Watch this space）

![边缘编译与部署新兴生态：MLIR、TinyML 与 Modular](slides/67_edge_watch_this_space.webp)

边缘编译优化是创业与开源极其活跃的前沿方向，Josh 点名了四个值得盯紧的名字：
- **OctoML**（围绕 Apache TVM 成立的商业化创业公司）
- **MLIR**（更底层的编译器中间表示基础设施）
- **Modular**（由 MLIR 核心开发者创立的新锐公司，旨在解决底层部署与算子编译难题）
- **TinyML**（源自 Google 的超低功耗微控制器 ML 生态项目）

---

## 15. 构建面向边缘的高效模型：MobileNets 与 DistilBERT

（50:45 – 52:05）

再好的边缘推理框架，也救不了一个体积庞大到根本塞不进终端设备的模型。因此必须在模型本身下功夫：除了前面讲的**量化（Quantization）**和**蒸馏（Distillation）**，还需要**专门为移动端/边缘端设计的轻量化网络架构**。

### 案例一：MobileNets（视觉端侧经典架构）

![MobileNets 核心结构对比：标准卷积、1x1 卷积、Inception 与深度可分离卷积](slides/68_efficient_models_mobilenets_arch.webp)

- **核心思想**：把传统卷积神经网络（CNN）里计算极其昂贵的大核标准卷积（Standard `3×3 Conv`，同时耦合空间维度 spatial 与通道维度 channel），拆解替换为廉价得多的**深度可分离卷积（Depthwise Separable Convolution = `3×3 Depthwise Conv + BN + ReLU` + `1×1 Pointwise Conv + BN + ReLU`）**，从而大幅削减计算量与参数量。（参考博客：`https://medium.com/@yu4u/why-mobilenet-and-its-variants-e-g-shufflenet-are-fast-1c7048b9618d`）

![MobileNets 与 AlexNet、GoogleNet、VGG 16 在 ImageNet Top-1 精度与 MACs 计算量上的对比散点图](slides/69_mobilenets_accuracy_macs.webp)

屏幕上的散点图（横轴对数刻度 **MACs (M)**，范围 `10^1` 至 `10^4`；纵轴 **ImageNet Top-1 Accuracy %**，范围 `40%` 至 `75%`；圆点面积代表参数量大小）直观展示了 MobileNet 家族的碾压级效率：
- **VGG 16**（深灰大圆点）：精度约 71%–72%，但计算量超过 `10^4` M MACs，体积极其庞大。
- **GoogleNet**（紫点）：精度约 70%，计算量在 `10^3`–`2×10^3` M MACs 附近。
- **AlexNet**（黄点）：精度约 57%，计算量接近 `10^3` M MACs。
- **MobileNet 家族**（绿色系列点）：沿着帕累托前沿从左下方（约 `15` M MACs、精度 ~41%）一路攀升到右上方（约 `500–600` M MACs、精度 **> 70%**），**用比 VGG 16 少一个多数量级的计算量与极小模型体积，就达到了与其接近的 ImageNet Top-1 精度**。

### 案例二：DistilBERT（NLP 蒸馏标杆）

![推荐案例研究 DistilBERT：参数减半，保留 95% GLUE 基准性能](slides/70_case_study_distilbert.webp)

屏幕摘录了 Hugging Face 官方 DistilBERT 博客的核心段落（`https://medium.com/huggingface/distilbert-8cf3380435b5`）：
- 以英文 `bert-base-uncased` 作为教师模型，遵循 Hinton 等人的方法，采用**蒸馏损失（distillation loss）与掩码语言模型损失（masked language modeling loss）的线性组合**进行训练。
- 学生架构移除了 `token-type embeddings` 和 `pooler`（原用于下一句预测任务），保持其余结构不变并将**层数减半（factor of two）**。
- **最终效果**：**参数量约为 BERT-base 的一半（half the total number of parameters），同时在 GLUE 语言理解基准上保留了 95% 的性能（retains 95% of BERT's performances on GLUE）**，体积更小、推理更快。

---

## 16. 边缘部署的核心思维方式与结论

（52:05 – 56:15）

![边缘部署的四条核心工程思维](slides/71_edge_mindsets.webp)

Josh 总结了他向多位资深边缘部署一线实践者请教后沉淀出的 **4 条核心思维方式（Mindsets）**：

1. **选架构时就把目标硬件装在脑子里（Choose your architecture with your target hardware in mind）**
   - 做 Web 部署时，你可以先挑效果最好的巨型架构，事后再靠多加服务器水平扩展硬扛；但在边缘端绝对不行。
   - **重要经验法则（Rule of thumb）**：靠蒸馏、量化等工程技巧，你通常能榨出 **2× 到 10×（一个数量级）** 的速度或体积优化，**但几乎不可能超过 10×**。因此，如果某个架构离目标设备要求差了 **100 倍**，连考虑都不要考虑，直接换架构！
2. **一旦跑通第一个端侧可用版本，就可以在本地快速迭代，但必须把模型大小和延迟纳入自动化指标与测试**
   - 端侧真机部署测试既麻烦又昂贵。只要基准版已经在目标设备上跑通，后续迭代可以在本地完成——**前提是只渐进增加体积/延迟，并给 model size 和 latency 加上回归测试（avoid regressions）**。这样万一你在本地改嗨了把模型搞大了两三倍，自动化测试会立刻拉响警报，提醒你回真机复核。
3. **把“面向设备的模型调优/转换”视为部署周期中的独立风险项，并针对性测试**
   - **永远在真实生产硬件上测过再发布（always test your models on production hardware before deploying）**。新手常常因为麻烦跳过这一步，但由于边缘推理库尚不成熟，模型在端侧芯片上的数值行为往往与训练机/笔记本存在细微差异。必须拿基准数据集在目标硬件上**同时验证延迟和精度**，否则线上可能出现意料之外的报错或精度雪崩。
4. **在应用里内置降级兜底机制（Build fallback mechanisms）**
   - 机器学习模型在端侧很容易“闹脾气”（finicky）——可能跑太慢、可能报错、可能不小心推送了坏版本。
   - 务必准备好退路：**更早的稳定旧模型、更小更快的轻量备份模型，甚至纯基于规则的函数（rule-based functions）**。一旦主模型超时或崩溃，应用依然能给用户返回合理结果。

### 边缘部署总结

![边缘部署的三条核心结论](slides/72_edge_conclusion.webp)

1. **Web 部署比边缘部署容易得多，能用 Web 就别上边缘**（注：课件原文笔误写作 "so use it if you need to"，口播明确强调的是“只有在真的需要时才用边缘部署”，详见文末勘误）。
2. **根据可用硬件和训练框架挑选对应的边缘框架**；如果需要跨多类设备的高灵活性，可以尝试 **Apache TVM**。
3. **从项目第一天（day one）就开始考虑硬件约束并据此选型架构与训练方式**，千万不要先埋头花三个月训完一个完美模型，最后才发现根本塞不进目标设备。

---

## 17. 全讲总结：部署机器学习模型的渐进路线

（56:15 – 57:28）

![全讲结尾总结：尽早部署、保持简单、按四步渐进演进](slides/73_final_takeaways.webp)

回到开场的核心命题：**部署不仅是做出 ML 产品的必经之路，更是让模型真正变好的关键——只有在真实世界（IRL）里，你才能看到模型到底能不能解决用户问题。**

记住两条总纲与四步路线：
- **Deploy early, deploy often**：尽早上线，尽快拿到真实世界反馈。
- **Keep it simple, and add complexity later**：部署是一个极深的兔子洞，只在真的遇到瓶颈时再引入复杂度：
  1. **Build a prototype**（用 Gradio / Streamlit + 云链接快速搭出可分享原型）
  2. **Separate your model and UI**（用 Batch prediction 批处理写库，或 Model-as-service 独立服务化）
  3. **Learn the tricks to scale**（先 CPU 并发/缓存/量化 + Serverless，或用 SageMaker 等托管方案；真上 GPU 则用 TF Serving / Triton / TorchServe）
  4. **Consider moving your model to the edge when you *really* need to go fast ⚡**（仅在无网、硬隐私合规或极致低延迟刚需时迁移到边缘，且做好面对不成熟工具链的准备）

---

## 18. 工程经验

以下是本讲提炼出的、可直接指导生产落地的核心工程经验：

1. **原型阶段用 1 天（熟练后数小时）挂到公网 URL**：不要沉迷本地 Notebook 或只写裸 API。用 Gradio / Streamlit 配基础 UI 并托管到 Hugging Face Spaces 或 Streamlit Cloud，既能第一时间拿真实用户反馈，又能提前暴露真实延迟问题。
2. **不要把大模型塞进主站 Web 进程**：除非还在原型阶段，否则一旦模型更新频率高于主站代码、模型吃资源或语言栈不一致，立即把模型拆成独立服务（Model-as-service）或离线批处理（Batch prediction）。
3. **输入空间可枚举时，优先用批处理写库（Batch prediction）**：推荐系统早期、线索打分等场景直接用 Dagster / Airflow / Prefect / Metaflow 定时跑完写回业务数据库，零在线服务运维、低延迟且扩展性极强；但**务必配数据质量与任务超时告警**，防止批处理静默失败导致数据陈旧。
4. **切忌迷信 GPU 推理，先榨干 CPU 潜力**：在 GPU 上训练的模型完全可以在 CPU 上服务。参考 Roblox 每日 10 亿次 BERT CPU 推理的实战经验：**多进程副本并发 + 显式设置 `torch.set_num_threads(1)` 防线程争抢 + 缓存高频输入（如 `@functools.cache`） + INT8/FP16 量化**，往往比 GPU 更便宜、更好运维。
5. **ONNX 并非万能胶，生产优先选 Docker（或 ML 容器封装）**：ONNX 转换层易出 bug 且不管 Python 预处理代码；Docker 能把权重、代码和全部依赖锁死在同一镜像里。不想手写 Dockerfile 可直接用 **Cog / BentoML / Truss**。
6. **走出原型后的默认起点：Serverless（CPU）或 SageMaker**：如果流量有波峰波谷或总流量不大，直接上 AWS Lambda（或 SageMaker Serverless，仅比 Lambda 贵约 20%，但省去大量配置），避免在早期陷入 Kubernetes 运维泥潭。
7. **不要手写 GPU 动态批处理与多模型共享**：攒 batch 的超时短路与显存调度极难写对，真上 GPU 推理直接选 **Ray Serve / TorchServe / TensorFlow Serving**（入门友好）或 **NVIDIA Triton**（极致吞吐）。
8. **边缘部署的“10 倍红线”与真机铁律**：量化+蒸馏等优化最多帮你赚回 **2×–10×** 性能；差 100 倍的架构从第一天就该淘汰。本地迭代必须加**模型体积与延迟的自动化回归测试**，上线前**必须在真实目标硬件上同时跑通精度和延迟基准**，并在客户端内置旧模型或规则兜底（fallback）。

---

## 19. 数字核对与口播勘误

### 关键屏幕数字核对

| 出现位置 | 屏幕呈现内容 | 核对结果 |
| --- | --- | --- |
| Slide 7（`0150s`） | Hugging Face `gpt2` 模型卡与 Gradio 草图识别界面 | `gpt2` 月下载量 **11,110,149**；Gradio 识别结果 `apple` **23%**、`diving_board` **22%**、`suitcase` **9%**、`dumbbell` **8%**、`hat` **6%**；Streamlit 本地端口 `localhost:8501` |
| Slide 24（`0905s`） | REST API `curl` 示例 | JSON 负载 `"year":2021`、`"pages": 20` |
| Slide 36（`1370s`） | Docker 镜像拉取量增长曲线（2013–2017） | 2014 **1M PULLS**、2015 **1B PULLS**、2016 **6B PULLS**、2017 **12B PULLS**（纵轴上限 12,000,000,000） |
| Slide 42（`1610s`） | Roblox CPU 推理 BERT 案例 | 博客 URL 标注每日 **1 billion**（10 亿）次请求；代码中显式设 `torch.set_num_threads(1)` |
| Slide 54（`2215s`） | Serverless 扩展能力 | 屏幕文字标注 AWS Lambda 可瞬时扩展至 **10,000+ requests per second** |
| Slide 63（`2595s`） | AWS SageMaker 成本溢价 | 常驻实例比裸 EC2 贵 **~50–100%**；Serverless 版比 AWS Lambda 贵 **~20%** |
| Slide 81（`3100s`） | MobileNets 效率散点图 | 横轴 **MACs (M)**（`10^1`–`10^4`），纵轴 **ImageNet Top-1 Accuracy %**（40%–75%）；MobileNet 最高点在 ~500–600M MACs 下超过 70% 精度 |
| Slide 82（`3120s`） | DistilBERT 性能指标 | 参数量约为 BERT-base 的**一半（half）**，保留 GLUE 基准性能的 **95%** |
| Slide 83（`3320s`） | 边缘优化幅度经验法则 | 通过蒸馏、量化等技巧可弥补 **2–10×**（口播补充：差 **100×** 的架构不要考虑） |

### 字幕听写误差与讲者/课件勘误

| 时间点 | 自动字幕 / 原始表述 | 屏幕 / 正确专名与含义 |
| --- | --- | --- |
| 01:39 | `adding to bluxy later` | **adding complexity later**（字幕听写误差） |
| 02:29 / 02:39 / 03:49 | `streamlight` / `radio` / `hub and face` / `extremely` | **Streamlit** / **Gradio** / **Hugging Face** / **Streamlit**（字幕听写误差） |
| 09:19 | `prefix` | **Prefect**（工作流编排工具，见 Slide 16 图标） |
| 12:39 | `concierge` | **Cons here**（此处为缺点，字幕听写误差） |
| 17:39 / 18:28 | `onyx` | **ONNX**（Open Neural Network Exchange） |
| 20:49 | `hip installing packages` | **pip installing packages**（字幕听写误差） |
| 25:29 | `the second big con is that ... maximum throughput` | 讲者口误把“第二个优点（pro）”说成了 `con`，屏幕 Slide 40 明确归类在 **GPU pros** 下 |
| 27:49 | `the stilbert` | **DistilBERT**（字幕听写误差；另 Slide 82 标题拼写为 `DistillBERT`，正文引文为正确官方拼写 **DistilBERT**） |
| 30:09 / 31:38 | `bat shy as equals one` / `put into a bash` | **`batch_size = 1`** / **put into a batch**（字幕听写误差） |
| 35:38 | `selden` | **Seldon**（Seldon Core，见 Slide 53、61 图标） |
| 38:39 | `gpus for imprints` | **GPUs for inference**（字幕听写误差） |
| 40:09 | `running an av test` | **running an A/B test**（字幕听写误差） |
| 41:59–43:09 | `hogging face` / `huggy face` / `psychic learn` | **Hugging Face** / **scikit-learn**（字幕听写误差） |
| 47:08 | `beefy modern agpu machine` | **beefy modern 8-GPU machine**（字幕听写误差） |
| 50:19 / 50:28 | `patrick tvm` / `patchy tvm` | **Apache TVM**（字幕听写误差） |
| 51:18 / 51:38 | `typical comp net` / `mobile desks` | **typical convnet** / **MobileNets**（字幕听写误差） |
| 55:38 | Slide 84 屏幕文字：`Web deployment is easier, so use it if you need to` | 课件笔误，Josh 口播原话为“**Web deployment is truly much easier than edge deployment, so only use edge deployment if you really need to**”（能用 Web 就用 Web，只在真的必要时才用边缘部署） |
| 56:58 | `bath predictions` | **batch predictions**（字幕听写误差） |
