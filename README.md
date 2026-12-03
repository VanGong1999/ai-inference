# AI 推理工程学习仓库

> 系统性学习 **LLM Inference Engineering**（大语言模型推理工程）的中文导航仓库。英文原文完整保留，中文导读层叠加其上。

本仓库将 Vizuara 的《Inference Engineering》课程与书籍重新整理为统一结构：从 KV Cache、注意力变体（MHA/MQA/GQA/MLA）、FlashAttention，一路深入到 vLLM 的一步解剖、量化、投机解码、并行策略与生产级推理系统设计。

## 这个仓库有什么

| 内容 | 位置 | 说明 |
|---|---|---|
| 📖 推理工程书籍（中文） | [`docs/vizuara/book.zh.html`](docs/vizuara/book.zh.html) | 中文译本（由 `_part_01`–`_part_07` 拼合）；第 0–26 章均为中文 |
| 📖 推理工程书籍（英文） | [`docs/vizuara/book.html`](docs/vizuara/book.html) | 27 章英文原著 + 4 个 Breadcrumb |
| 📖 高效 LLM 推理（面试口袋笔记） | [`docs/llm-notes/README.md`](docs/llm-notes/README.md) · [站点](https://vangong1999.github.io/ai-inference/md.html?src=llm-notes/README.md) | 《Efficient LLM Inference》中文全译本（14 章 + 4 附录 + 约 70 道面试问答） |
| 📖 推理工程（Philip Kiely） | [`docs/inference-engineering/README.md`](docs/inference-engineering/README.md) · [站点](https://vangong1999.github.io/ai-inference/md.html?src=inference-engineering/README.md) | 《Inference Engineering》中文全译本（8 章 + 2 附录，含多模态与生产工程） |
| 📖 Modelplane 开放指南 | [`docs/modelplane-inference-guide-zh/README.md`](docs/modelplane-inference-guide-zh/README.md) · [站点](https://vangong1999.github.io/ai-inference/md.html?src=modelplane-inference-guide-zh/README.md) | 面向平台工程师的推理落地指南（7 章：概念 / 生产 / 工具 / 职业） |
| 📖 小语言模型工程 2026 | [`docs/small-llms-2026-zh/README.md`](docs/small-llms-2026-zh/README.md) · [站点](https://vangong1999.github.io/ai-inference/md.html?src=small-llms-2026-zh/README.md) | Andrej Karpathy 相关材料的中文综述（13 章，含训练、蒸馏、成本与智能体） |
| 📖 CUDA 编程指南 13.5 | [`docs/cuda-programming-guide-zh/README.md`](docs/cuda-programming-guide-zh/README.md) · [站点](https://vangong1999.github.io/ai-inference/md.html?src=cuda-programming-guide-zh/README.md) | NVIDIA CUDA Programming Guide Release 13.5 中文译本（6 章、57 张插图，含中英对照素材） |
| 🧩 GPU Glossary 可视化工作台 | [`/gpu`](https://vangong1999.github.io/ai-inference/gpu) · [`原文与覆盖清单`](docs/gpu-glossary/coverage.json) | 85 篇完整中文词条、79 个逐词条补充讲解、12 个核心实验与软件栈、知识图谱、11 组 AI Infra 扩展 |
| 🎬 可视化 Walkthrough | [`docs/vizuara/visual-walkthroughs.html`](docs/vizuara/visual-walkthroughs.html) | 全部交互式可视化讲解索引（FFT、Mamba、FlashAttention 等 20+ 篇） |
| 🗺️ 中文学习路径 | [`docs/vizuara/guides/README.md`](docs/vizuara/guides/README.md) | 学习路线总览 + 章节对照表（站点内用 [`md.html`](docs/md.html?src=vizuara/guides/README.md) 渲染） |
| 📚 中英术语表 | [`docs/vizuara/guides/00-术语表.md`](docs/vizuara/guides/00-术语表.md) | KV Cache、PagedAttention、roofline 等关键术语 |
| 🛠️ 环境搭建 | [`docs/vizuara/guides/00-环境搭建.md`](docs/vizuara/guides/00-环境搭建.md) | notebook、benchmark、Capstone、本地预览 |
| 📝 每讲中文导读 | [`docs/vizuara/guides/lectures/`](docs/vizuara/guides/lectures/) | 11 讲中文导读（本讲讲了什么 + 资源 + 作业） |
| 📄 生产系统笔记 | [`docs/vizuara/lecture-notes/`](docs/vizuara/lecture-notes/) | 4 篇生产推理笔记 + 中文翻译 |
| 🗂 原始讲座资料 | [`lectures/`](lectures/) | 13 个原始讲座目录（PDF、notebook、代码，原样保留） |
| 🎬 CUDA 编程课程笔记 | [`docs/courses/cuda-programming/`](docs/courses/cuda-programming/) · [YouTube](https://www.youtube.com/watch?v=86FAWCzIe_4) | 11 小时 55 分钟完整中文笔记与全部课堂截图 |
| 🎬 Stanford MLSys #88 AI 硬件 | [`docs/courses/stanford-mlsys-88/`](docs/courses/stanford-mlsys-88/) · [YouTube](https://www.youtube.com/live/PlraH57ey4k) | H100、Roofline、芯片设计与制造的完整中文笔记 |
| 🎬 PyTorch 101 速成课 | [`docs/courses/pytorch101/`](docs/courses/pytorch101/) · [YouTube](https://www.youtube.com/watch?v=LyJtbe__2i0) | 27 小时 23 分钟完整中文笔记、8 个章节与 355 张课堂截图 |
| 🎬 vLLM 小课堂学习笔记合集 | [`docs/courses/vllm-class/`](docs/courses/vllm-class/) · [Bilibili](https://space.bilibili.com/189708420) | 27 期 vLLM 学习笔记、29 个章节与 591 张课堂截图 |
| 🎬 月亮大叔 vLLM 学习笔记 | [`docs/courses/moon-uncle/`](docs/courses/moon-uncle/) · [YouTube](https://www.youtube.com/@uncle_moon_x) | 4 期 vLLM 部署、PD 分离、源码与 Prefix Caching 笔记 |
| 🎬 Build A Reasoning Model | [`docs/courses/build-reasoning-model/`](docs/courses/build-reasoning-model/) · [YouTube 播放列表](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs) | 8 集推理模型、RLVR、GRPO 与蒸馏学习笔记 |
| 🎬 Stanford CS336 | [`docs/courses/cs336/`](docs/courses/cs336/) · [YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) | 18 讲从零构建语言模型的完整中文学习笔记与 514 张课堂截图 |

## GPU Glossary 交互式学习

从门户的「GPU 图解」或首页入口进入 `/gpu`。左侧可以搜索全部中文/英文词条、收藏和最近记录；右侧「完整原文」保留原始正文、代码、表格、图片、引用和作者署名。「我已理解」显式记录掌握进度，保存在本地浏览器。

12 个核心实验覆盖架构逐层探索、Kernel、Warp 分歧、内存层级、合并访存、Bank Conflict、调度与延迟隐藏、Occupancy、Roofline、矩阵乘加、CUDA 编译和 CUDA Graphs，另有主机软件栈。支持参数调节、播放/暂停、前后单步、重放、时间轴、速度、缩放/平移/全屏、亮暗主题与移动端分区。

每个场景都标注适用架构和简化假设。数值是教学模型的计算结果，不是实时 GPU 性能采集，也不能替代 CUDA occupancy API 或 profiler。AI Infra 扩展与原始词条分开标记，并链接一手来源和仓库相关文章。

```bash
cd web
npm install
npm run dev          # http://localhost:5173/gpu
npm test             # 内容覆盖与模拟模型回归测试
npm run build        # 自动重建全文索引和 coverage.json，写入 docs/
```

原始知识内容采用 CC BY 4.0，上游其余基础软件采用 MIT，作者和中文翻译来源见 [`署名与修改说明`](docs/gpu-glossary/ATTRIBUTION.txt)。`coverage.json` 记录每篇原文的 SHA-256、页面、子标题、代码示例和共享交互场景，原文文件保持不变。

## 姊妹知识库

本库与另外两个专题库互补，可按方向跳转：

| 知识库 | 侧重 | 仓库 |
|--------|------|------|
| **FDE 知识库**（本库） | 前线部署角色、交付方法论、企业 AI 落地、面试通关 | [VanGong1999/FDE](https://github.com/VanGong1999/FDE) |
| **AI 推理工程知识库** | 推理 Serving、GPU/显存、批处理、KV Cache、性能与成本 | [VanGong1999/ai-inference](https://github.com/VanGong1999/ai-inference) |
| **AI Agent 知识库** | LLM Agent 面试与系统设计、工具调用、多 Agent、护栏 | [VanGong1999/llm-agents-interview](https://github.com/VanGong1999/llm-agents-interview) |

## 快速开始

**在线阅读（推荐）**：直接打开 [站点门户](https://vangong1999.github.io/ai-inference/)（部署后生效），或先阅读 [中文学习路径](https://vangong1999.github.io/ai-inference/md.html?src=vizuara/guides/README.md)。

**本地预览**：

```bash
# 门户壳（霓虹总控台 + 资源库 + 实验室）
cd web
npm install
npm run dev          # 开发：http://localhost:5173/
# 改完后发布前：
npm run build        # 写入 docs/index.html + portal-assets + 404.html
npm run preview      # 带 /ai-inference/ 前缀的生产预览

# 仅静态正文（书籍 / md / walkthrough）
cd docs
python3 -m http.server 8000
# 中文书：http://localhost:8000/vizuara/book.zh.html
# 导读：http://localhost:8000/md.html?src=vizuara/guides/lectures/06-vLLM-Step-的解剖.md
```

部署细节见 [`DEPLOY.md`](DEPLOY.md)。

## 目录结构

```
ai-inference/
├── README.md / DEPLOY.md
├── web/                         # React/Vite 应用与构建脚本
│   ├── src/gpu/                 # GPU 教学内容、实验与数值模型
│   └── docs/development/        # 开发设计与实现记录
├── docs/                        # GitHub Pages 根目录
│   ├── vizuara/                 # 第一本：Vizuara 全书、配图、导读与 walkthrough
│   ├── inference-engineering/   # 第二本：Philip Kiely
│   ├── llm-notes/               # 第三本：Efficient LLM Inference
│   ├── modelplane-inference-guide-zh/ # 第四本：Modelplane
│   ├── gpu-glossary/            # 第五本：GPU Glossary 全文、图像与覆盖清单
│   ├── small-llms-2026-zh/      # 第六本：小语言模型工程 2026
│   ├── cuda-programming-guide-zh/ # 第七本：CUDA 编程指南 13.5
│   ├── courses/cuda-programming/ # YouTube：CUDA 编程课程完整笔记与截图
│   ├── courses/stanford-mlsys-88/ # YouTube：Stanford MLSys #88 AI 硬件
│   ├── courses/pytorch101/      # YouTube：PyTorch 101 完整学习笔记与截图
│   ├── courses/vllm-class/      # Bilibili：vLLM 小课堂学习笔记与截图
│   ├── courses/moon-uncle/      # YouTube：月亮大叔 vLLM 学习笔记
│   ├── courses/build-reasoning-model/ # YouTube：从零构建推理模型
│   ├── courses/cs336/           # YouTube：Stanford CS336 完整笔记与截图
│   ├── portal-assets/           # 十本资料共用的自动构建资源
│   └── index.html / 404.html / md.html # 站点与 Markdown 阅读器
└── lectures/                    # 原始讲座资料
```

## 学习路线（简版）

1. **打基础**：读 [`00-学习路径.md`](docs/vizuara/guides/00-学习路径.md) 与 [`00-术语表.md`](docs/vizuara/guides/00-术语表.md)，然后读书籍 ch0–ch4（推理工程师的世界、三层架构、五个关键指标、Roofline、预训练一页）。
2. **KV Cache 与注意力**：书籍 ch5–ch9 + 讲座 02/03/04 导读。
3. **FlashAttention 与 PagedAttention**：书籍 ch10–ch12 + 讲座 05/06 导读。
4. **服务优化**：量化、连续批处理、投机解码、并行（书籍 ch13–ch16 + 讲座 07/08）。
5. **生产与系统设计**：书籍 ch17–ch20 + 生产系统笔记。
6. **前沿与实战**：书籍 ch21–ch26 + 讲座 10/11（硬件实验、Capstone）。

完整对照表见 [`docs/vizuara/guides/00-学习路径.md`](docs/vizuara/guides/00-学习路径.md)。

## 部署

见 [`DEPLOY.md`](DEPLOY.md)。仓库 `origin` 已指向 `https://github.com/VanGong1999/ai-inference.git`，在 GitHub 设置 Pages → Deploy from branch → `main` → `/docs` 后即可访问。

---

> 本仓库所有英文原文（`book.html`、walkthrough、英文笔记、PDF）均原样保留；中文化仅通过**新增**中文导读层实现，不改写原文。关键英文术语统一采用「中文（English）」格式标注。
