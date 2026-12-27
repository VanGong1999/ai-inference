# AI Inference Engineering 中文学习中心

> 从 GPU、CUDA 和 Transformer，到 KV Cache、vLLM、LLM Serving 与生产级推理系统设计。
>
> 这是一个面向 AI Infra 工程师、算法工程师和正在准备 LLM 系统面试的中文资源库：保留英文原文，叠加结构化中文笔记、课程索引、可视化实验和一条可以照着走的学习路线。

<p>
  <a href="https://vangong1999.github.io/ai-inference/"><strong>🌐 打开在线门户</strong></a>
  ·
  <a href="https://vangong1999.github.io/hung-yi-lee-learning-notes/">李宏毅课程笔记</a>
  ·
  <a href="https://vangong1999.github.io/ai-inference/gpu">GPU Glossary 实验室</a>
  ·
  <a href="https://vangong1999.github.io/ai-inference/md.html?src=vizuara%2Fguides%2FREADME.md">中文学习路径</a>
</p>

![GitHub stars](https://img.shields.io/github/stars/VanGong1999/ai-inference?style=flat-square&logo=github)
![GitHub forks](https://img.shields.io/github/forks/VanGong1999/ai-inference?style=flat-square&logo=github)
![GitHub last commit](https://img.shields.io/github/last-commit/VanGong1999/ai-inference?style=flat-square)
![License](https://img.shields.io/github/license/VanGong1999/ai-inference?style=flat-square)

我在 [**X @huahua11022**](https://x.com/huahua11022) 分享 AI 前沿资讯、AI Agent 开发和 AI Infra 实践，也聊大模型实测和推理优化。欢迎关注！

**适合谁：** 想系统学习 LLM 推理、GPU 性能、Serving、vLLM、CUDA 和大模型系统设计的人。
**一句话概括：** 一套可以在线阅读、可以动手实验、也可以用于面试复习的 AI Inference Engineering 中文知识库。

## 🚀 先从这里开始

| 你想做什么 | 直接入口 |
|---|---|
| 快速理解整个仓库 | [在线门户](https://vangong1999.github.io/ai-inference/) |
| 从基础开始系统学习 | [中文学习路径](https://vangong1999.github.io/ai-inference/md.html?src=vizuara%2Fguides%2FREADME.md) |
| 交互式理解 GPU 与 CUDA | [GPU Glossary 实验室](https://vangong1999.github.io/ai-inference/gpu) |
| 学完整的语言模型课程 | [Stanford CS336](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fcs336%2Fnotes.md) |
| 学 vLLM 和推理 Serving | [vLLM 小课堂](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fvllm-class%2FREADME.md) · [月亮大叔](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fmoon-uncle%2Fep00%2Fnotes.md) |
| 准备 LLM 系统面试 | [高效 LLM 推理笔记](https://vangong1999.github.io/ai-inference/md.html?src=llm-notes%2FREADME.md) |

## ⭐ 精选内容

这些是最适合第一次访问时打开的几个入口：

| 资源 | 亮点 |
|---|---|
| [GPU Glossary](https://vangong1999.github.io/ai-inference/gpu) | 85 篇中文 GPU 词条、79 篇补充讲解、12 个可调参数实验、知识图谱与主机软件栈 |
| [Stanford CS336](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fcs336%2Fnotes.md) | 18 讲 Language Modeling from Scratch，覆盖分词、架构、GPU/TPU、并行、Scaling Laws、数据、RLVR、对齐与多模态，含 514 张课堂截图 |
| [vLLM 小课堂](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fvllm-class%2FREADME.md) | 27 期中文学习笔记，覆盖 KV Cache、PagedAttention、调度、量化和推理部署，含 591 张课堂截图 |
| [vLLM Office Hours](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fvllm-office-hours%2FvLLM-Office-Hours-2024-06-05-Neural-Magic-notes%2Fnotes.md) | vLLM 社区 Office Hours，覆盖多模态、硬件、量化、FP8、Prefix Caching、推理系统与现场问答，已收录 48 场 |
| [Post-Training Research Directions](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fpost-training%2Fmost-impactful-research-directions%2Fnotes.md) | Nathan Lambert 后训练研究方向专题，覆盖 RL、推理效率、多智能体与研究自动化 |
| [Post-Training Course（RLHF Book）](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fpost-training%2Fpost-training-course%2FPost-Training-Course-01-Welcome-notes%2Fnotes.md) | 21 讲后训练课程，覆盖 RLHF、DPO、RLVR、推理模型、工具与 Agent、评测与角色训练，含 721 张课堂截图 |
| [CUDA 编程课程](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fcuda-programming%2FREADME.md) | 从 CUDA 基础到 Kernel、内存、并行与性能分析的完整课程笔记 |
| [沐曦 GPU 编程与性能优化](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fmxmaca-training%2Fnotes.md) | 5 讲 MXMACA GPU 编程、Kernel 优化与系统调优，含 235 张课堂截图 |
| [Full Stack Deep Learning 2022](https://vangong1999.github.io/ai-inference/books/fsdl-2022) | 9 讲课程与 9 个实验，跟着手写文本识别应用学习如何训练、测试、部署和监控模型。 |
| [李宏毅 · 深度强化学习 DRL](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/drl/) | 从策略梯度和价值估计出发，学习连续动作控制、稀疏奖励与模仿学习。 |
| [李宏毅 · 机器学习进阶 ML Next Step](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/ml-next-step/) | 13 个专题，从识别异常、解释模型预测到网络压缩、生成模型和预训练语言模型。 |
| [李宏毅 · 扩散模型 Diffusion Model](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/diffusion/) | 先对照三种文生图系统，再分四讲推导 DDPM 的训练目标与采样过程。 |
| [李宏毅：加快语言模型生成速度](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/speed-up-llm-generation/) | Flash Attention 与 KV Cache 两讲，覆盖推理加速、注意力变体、长上下文与 Prompt Caching，含 101 张课堂截图 |
| [李宏毅：生成式人工智能与机器学习导论（2025）](https://vangong1999.github.io/hung-yi-lee-learning-notes/courses/generative-ai-ml-2025/) | 11 讲生成式 AI、机器学习、LLM、多模态与语音课程笔记 |
| [Build A Reasoning Model](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fbuild-reasoning-model%2Fnotes.md) | 从生成、KV Cache、Verifier 到 GRPO、RLVR 与蒸馏的 8 集课程 |
| [Vizuara Inference Engineering](https://vangong1999.github.io/ai-inference/vizuara/book.zh.html) | 从 Roofline、注意力变体、FlashAttention、PagedAttention，一路到 vLLM 与生产推理系统 |

## 🧭 选择你的学习路线

### 路线 A：从零建立推理工程全景

1. [术语表与环境搭建](docs/vizuara/guides/00-术语表.md)
2. [中文学习路径](docs/vizuara/guides/00-学习路径.md)
3. Vizuara 书籍 ch0–ch4：指标、Roofline、预训练与三层架构
4. GPU Glossary：设备硬件 → CUDA 编程模型 → 性能实验
5. vLLM、CUDA 和生产系统课程

### 路线 B：目标是 LLM Serving / vLLM

1. [高效 LLM 推理面试笔记](https://vangong1999.github.io/ai-inference/md.html?src=llm-notes%2FREADME.md)
2. Vizuara ch5–ch16：KV Cache、注意力压缩、FlashAttention、PagedAttention、量化、批处理与并行
3. [vLLM 小课堂](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fvllm-class%2FREADME.md)
4. [月亮大叔 vLLM 笔记](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fmoon-uncle%2Fep00%2Fnotes.md)
5. [vLLM 一步的解剖](https://vangong1999.github.io/ai-inference/vizuara/book.zh.html#ch19-anatomy-of-vllm)

### 路线 C：目标是训练系统 / GPU 性能

1. [Stanford CS336](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fcs336%2Fnotes.md)
2. [CUDA Programming Guide 中文版](https://vangong1999.github.io/ai-inference/md.html?src=cuda-programming-guide-zh%2FREADME.md)
3. [CUDA 编程课程](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fcuda-programming%2FREADME.md)
4. [沐曦 GPU 编程与性能优化](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fmxmaca-training%2Fnotes.md)
5. GPU Glossary 的 Kernel、访存、Warp、Occupancy、Roofline 和 CUDA Graphs 实验
6. [Stanford MLSys #88](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fstanford-mlsys-88%2FREADME.md)

### 路线 D：目标是推理模型 / Post-Training

1. [Build A Reasoning Model](https://vangong1999.github.io/ai-inference/md.html?src=courses%2Fbuild-reasoning-model%2Fnotes.md)
2. [Small LLMs 2026](https://vangong1999.github.io/ai-inference/md.html?src=small-llms-2026-zh%2FREADME.md)
3. CS336 的 Data、Mid/Post-Training、RLVR、Alignment 与 Multimodality 章节

## 📚 完整资料目录

### 书籍、指南与面试笔记

| 内容 | 位置 | 说明 |
|---|---|---|
| Inference Engineering（Vizuara） | [`docs/vizuara/`](docs/vizuara/) | 中英文全书、27 章、中文导读、原始资料与可视化 walkthrough |
| Efficient LLM Inference | [`docs/llm-notes/`](docs/llm-notes/) | 14 章、4 个附录与约 70 道面试问答 |
| Inference Engineering（Philip Kiely） | [`docs/inference-engineering/`](docs/inference-engineering/) | 8 章、2 个附录，覆盖多模态与生产工程 |
| Modelplane Inference Guide | [`docs/modelplane-inference-guide-zh/`](docs/modelplane-inference-guide-zh/) | 概念、生产、工具与职业路线 |
| Small LLMs 2026 | [`docs/small-llms-2026-zh/`](docs/small-llms-2026-zh/) | 训练、蒸馏、成本与智能体 |
| CUDA Programming Guide 13.5 | [`docs/cuda-programming-guide-zh/`](docs/cuda-programming-guide-zh/) | NVIDIA CUDA Programming Guide 中文译本，含 57 张插图 |
| GPU Glossary | [`docs/gpu-glossary/`](docs/gpu-glossary/) | 原文、中文覆盖清单、署名和交互实验内容 |

### 课程与学习笔记

| 内容 | 位置 | 来源与规模 |
|---|---|---|
| Stanford CS336 | [`docs/courses/cs336/`](docs/courses/cs336/) | [YouTube 播放列表](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) · 18 讲 · 514 张课堂截图 |
| CUDA 编程课程 | [`docs/courses/cuda-programming/`](docs/courses/cuda-programming/) | [YouTube](https://www.youtube.com/watch?v=86FAWCzIe_4) · 11 小时 55 分钟 |
| 沐曦 GPU 编程与性能优化 | [`docs/courses/mxmaca-training/`](docs/courses/mxmaca-training/) | [启悟微课程](https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b) · 5 讲 · 235 张课堂截图 |
| Full Stack Deep Learning 2022 | [`docs/courses/fsdl-2022/`](docs/courses/fsdl-2022/) | 18 篇 · ML 工程 · PyTorch · 部署与监控 |
| 李宏毅 · 深度强化学习 DRL | [独立课程仓库](https://github.com/VanGong1999/hung-yi-lee-learning-notes/tree/main/courses/drl) | 8 篇 · 策略梯度 · PPO · Q-learning |
| 李宏毅 · 机器学习进阶 ML Next Step | [独立课程仓库](https://github.com/VanGong1999/hung-yi-lee-learning-notes/tree/main/courses/ml-next-step) | 13 篇 · 元学习 · 模型压缩 · 生成模型 |
| 李宏毅 · 扩散模型 Diffusion Model | [独立课程仓库](https://github.com/VanGong1999/hung-yi-lee-learning-notes/tree/main/courses/diffusion) | 6 篇 · 图像生成 · DDPM · 概率推导 |
| 李宏毅：加快语言模型生成速度 | [独立课程仓库](https://github.com/VanGong1999/hung-yi-lee-learning-notes/tree/main/courses/speed-up-llm-generation) | [NTU ML 2026 Spring](https://speech.ee.ntu.edu.tw/~hylee/ml/2026-spring.php) · Flash Attention / KV Cache · 101 张课堂截图 |
| 李宏毅：生成式人工智能与机器学习导论（2025） | [独立课程仓库](https://github.com/VanGong1999/hung-yi-lee-learning-notes/tree/main/courses/generative-ai-ml-2025) | [NTU GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php) · 11 讲中文笔记 |
| Stanford MLSys #88 | [`docs/courses/stanford-mlsys-88/`](docs/courses/stanford-mlsys-88/) | [YouTube](https://www.youtube.com/live/PlraH57ey4k) · H100、Roofline、芯片设计与制造 |
| PyTorch 101 | [`docs/courses/pytorch101/`](docs/courses/pytorch101/) | [YouTube](https://www.youtube.com/watch?v=LyJtbe__2i0) · 27 小时 23 分钟 · 355 张课堂截图 |
| vLLM 小课堂 | [`docs/courses/vllm-class/`](docs/courses/vllm-class/) | [Bilibili](https://space.bilibili.com/189708420) · 27 期 · 591 张课堂截图 |
| vLLM Office Hours | [`docs/courses/vllm-office-hours/`](docs/courses/vllm-office-hours/) | [vLLM Office Hours](https://vllm.ai/office-hours) · 48 场 |
| Post-Training Research Directions | [`docs/courses/post-training/`](docs/courses/post-training/) | [Nathan Lambert](https://natolambert.com/cornell-2026) · 1 场专题讲座 |
| Post-Training Course（RLHF Book） | [`docs/courses/post-training/post-training-course/`](docs/courses/post-training/post-training-course/) | [RLHF Book Course](https://rlhfbook.com/course) · 21 讲 · 721 张课堂截图 |
| 月亮大叔 vLLM | [`docs/courses/moon-uncle/`](docs/courses/moon-uncle/) | [YouTube](https://www.youtube.com/@uncle_moon_x) · 部署、PD 分离、源码与 Prefix Caching |
| Build A Reasoning Model | [`docs/courses/build-reasoning-model/`](docs/courses/build-reasoning-model/) | [YouTube 播放列表](https://www.youtube.com/playlist?list=PLfrHAQCRxtUs) · 8 集 |

## 🧪 GPU Glossary 交互式实验室

进入 [GPU Glossary](https://vangong1999.github.io/ai-inference/gpu) 后，可以搜索中英文词条、收藏内容、记录学习进度，并打开完整原文。实验室包含：

- 架构逐层探索、Kernel、Warp 分歧、内存层级、合并访存、Bank Conflict。
- 调度与延迟隐藏、Occupancy、Roofline、矩阵乘加、CUDA 编译和 CUDA Graphs。
- 参数调节、播放/暂停、单步、时间轴、速度、缩放/平移、全屏、亮暗主题和移动端布局。

实验中的数值是教学模型计算结果，不是实时 GPU 性能采集，也不能替代 CUDA occupancy API 或 profiler。每个场景都会标注适用架构和简化假设。

## 🛠️ 本地开发

```bash
cd web
npm install
npm test             # 内容覆盖与模拟模型回归测试
npm run dev          # http://localhost:5173/
npm run build        # 重建站点并写入 docs/
npm run preview      # 预览带 /ai-inference/ 前缀的生产构建
```

只想浏览静态正文时：

```bash
cd docs
python3 -m http.server 8000
# http://localhost:8000/md.html?src=vizuara/guides/lectures/06-vLLM-Step-的解剖.md
```

部署细节见 [`DEPLOY.md`](DEPLOY.md)。站点源码在 [`web/`](web/)，GitHub Pages 发布目录为 [`docs/`](docs/)。

## 🤝 参与和支持

如果这个仓库对你的学习、面试或项目有帮助，欢迎：

- 点一个 **Star**，方便之后回来复习，也让更多 AI Infra 学习者发现它。
- Fork 后添加你的实验、勘误、学习路径或课程笔记。
- 通过 Issue 报告失效链接、图片缺失、术语问题或内容建议。
- 通过 Pull Request 提交可验证的改进，并尽量保留原文与来源信息。

本仓库不追求把内容做成零散链接集合，而是持续维护“可读、可查、可运行”的学习入口。

## 📄 版权与许可证

仓库代码与站点工程采用 [MIT License](LICENSE)。各课程、书籍、图片和原始资料的版权与许可可能不同；使用前请查看对应目录中的署名、来源和许可证说明。GPU Glossary 的原文与中文覆盖清单见 [`docs/gpu-glossary/ATTRIBUTION.txt`](docs/gpu-glossary/ATTRIBUTION.txt)。

英文原文、PDF、notebook、代码和课堂图片尽量原样保留；中文内容以新增导读、翻译和学习笔记的形式叠加，不替换上游原文。

## 🗂️ 目录结构

```text
ai-inference/
├── README.md / LICENSE / DEPLOY.md
├── web/                         # React/Vite 门户、GPU 实验与构建脚本
├── docs/                        # GitHub Pages 根目录
│   ├── vizuara/                 # Vizuara 全书、导读与 walkthrough
│   ├── gpu-glossary/            # GPU Glossary 原文、清单与实验内容
│   ├── courses/                 # CS336、vLLM、CUDA、PyTorch等课程笔记
│   ├── llm-notes/               # Efficient LLM Inference 面试笔记
│   ├── inference-engineering/   # Philip Kiely 生产推理工程
│   └── portal-assets/           # 门户共用构建资源
└── lectures/                    # 原始讲座资料
```

## 🔎 GitHub Topics

`llm-inference` · `inference-engineering` · `gpu` · `cuda` · `vllm` · `llm-serving` · `kv-cache` · `flashattention` · `transformer` · `pytorch` · `deep-learning` · `chinese-learning-resources`

## 姊妹知识库

| 知识库 | 侧重 | 仓库 |
|---|---|---|
| **FDE 知识库** | 前线部署角色、交付方法论、企业 AI 落地、面试通关 | [VanGong1999/FDE](https://github.com/VanGong1999/FDE) |
| **AI 推理工程知识库** | 推理 Serving、GPU/显存、批处理、KV Cache、性能与成本 | [VanGong1999/ai-inference](https://github.com/VanGong1999/ai-inference) |
| **AI Agent 知识库** | LLM Agent 面试与系统设计、工具调用、多 Agent、护栏 | [VanGong1999/llm-agents-interview](https://github.com/VanGong1999/llm-agents-interview) |
