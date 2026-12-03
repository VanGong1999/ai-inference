# Stanford CS336: Language Modeling from Scratch（Spring 2026）学习笔记

> Stanford Online 公开课完整中文学习笔记。目标是：**不看视频，只靠这些文档，也能学到课堂上讲到的全部内容。** 重点已用 Markdown **加粗**，不用彩色高亮。
>
> 每讲正文在 `notes_parts/` 下，课件和演示截图在 `slides/01/` 等到 `slides/18/` 下，用相对路径嵌入对应讲解处。课程网站（https://cs336.stanford.edu/）只作辅助对照，笔记以视频口播和屏幕为准。

## 系列信息

| 项目 | 内容 |
| --- | --- |
| 课程名 | **CS336: Language Modeling from Scratch**（Spring 2026，第 3 次开设） |
| 播放列表 | https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 课程网站 | https://cs336.stanford.edu/ |
| 讲者 | **Percy Liang**、**Tatsunori Hashimoto**（Tatsu）；助教 Herman Brunborg、Marcel Rød、Steven Cao |
| 讲数 / 总时长 | 播放列表 **18 讲**（课站日程另有 Memorial Day 停课及 Daniel Selsam 嘉宾课；本笔记覆盖播放列表中的 18 个视频），约 **24 小时 10 分** |
| 上课时间 | 2026 年春季：周一 / 周三 15:00–16:20（课站；地点 Skilling Auditorium） |
| 字幕 | 优先使用通过 Invidious 下载的 YouTube **官方英文字幕轨 English (United States)**（不是自动转写）。能判断的术语、函数名和数字已按口播与屏幕校正；不确定处标明「以屏幕为准」或「口播未说清」。 |

## 课程结构

整门课按五次作业分成五段（第 1 讲大纲）：

1. **Basics（作业 1）**：分词、Transformer 架构、优化器与训练。
2. **Systems（作业 2）**：资源核算、kernel / Triton、并行、推理。
3. **Scaling laws（作业 3）**：缩放律与模型缩放。
4. **Data（作业 4）**：评估、数据来源、过滤、去重、混合。
5. **Alignment / post-training（作业 5）**：SFT、RLHF、RLVR、对齐与多模态。

第 18 讲为嘉宾课（播放列表为 **Dan Fu**）。

## 分讲目录

- [第 1 讲：Overview, Tokenization](notes_parts/01_overview_tokenization.md)（[1:19:22](https://www.youtube.com/watch?v=JuoVZkPBiKk)，Percy Liang）
- [第 2 讲：PyTorch (einops)](notes_parts/02_pytorch_einops.md)（[1:17:25](https://www.youtube.com/watch?v=kuYAsz7zspQ)，Percy Liang；课站副标题还包含 resource accounting）
- [第 3 讲：Architectures](notes_parts/03_architectures.md)（[1:29:14](https://www.youtube.com/watch?v=lVynu4bo1rY)，Tatsunori Hashimoto）
- [第 4 讲：Attention Alternatives](notes_parts/04_attention_alternatives.md)（[1:26:20](https://www.youtube.com/watch?v=cKSwj_qZ8Jg)，Tatsunori Hashimoto；课站还写了 mixture of experts；屏幕标题是 Attention Alternatives and Mixtures of Experts）
- [第 5 讲：GPUs, TPUs](notes_parts/05_gpus_tpus.md)（[1:18:39](https://www.youtube.com/watch?v=izZba4UA7iY)，Tatsunori Hashimoto）
- [第 6 讲：Kernels, Triton, XLA](notes_parts/06_kernels_triton_xla.md)（[1:26:41](https://www.youtube.com/watch?v=xnDHaNUvHBg)，Percy Liang）
- [第 7 讲：Parallelism](notes_parts/07_parallelism.md)（[1:21:02](https://www.youtube.com/watch?v=SzpOcwdIL0Y)，Percy Liang）
- [第 8 讲：Parallelism](notes_parts/08_parallelism.md)（[1:20:10](https://www.youtube.com/watch?v=6-cXp-aOmdg)，Tatsunori Hashimoto）
- [第 9 讲：Scaling Laws](notes_parts/09_scaling_laws.md)（[1:17:57](https://www.youtube.com/watch?v=Q15rhEWZPQ4)，Tatsunori Hashimoto）
- [第 10 讲：Inference](notes_parts/10_inference.md)（[1:25:30](https://www.youtube.com/watch?v=EfM546A79aM)，Percy Liang）
- [第 11 讲：Scaling Laws](notes_parts/11_scaling_laws.md)（[1:17:04](https://www.youtube.com/watch?v=vTfEyOyzV9E)，Tatsunori Hashimoto）
- [第 12 讲：Evaluation](notes_parts/12_evaluation.md)（[1:18:34](https://www.youtube.com/watch?v=JpAxdTWQJxM)，Percy Liang）
- [第 13 讲：Data (Sources, Datasets)](notes_parts/13_data_sources_datasets.md)（[1:22:02](https://www.youtube.com/watch?v=-qm0ln33G24)，Percy Liang）
- [第 14 讲：Data](notes_parts/14_data.md)（[1:24:46](https://www.youtube.com/watch?v=5sxHosTLPF8)，Percy Liang；课站副标题：filtering, deduplication, mixing, synthetic data）
- [第 15 讲：Mid/Post-Training](notes_parts/15_mid_post_training.md)（[1:19:55](https://www.youtube.com/watch?v=2oH6PWPrYFo)，Tatsunori Hashimoto；课站副标题：SFT/RLHF）
- [第 16 讲：Post-Training - RLVR](notes_parts/16_post_training_rlvr.md)（[1:15:51](https://www.youtube.com/watch?v=dIFAi87Ws4E)，Tatsunori Hashimoto）
- [第 17 讲：Alignment - Multimodality](notes_parts/17_alignment_multimodality.md)（[1:17:40](https://www.youtube.com/watch?v=26FtD08ZpOU)，Percy Liang）
- [第 18 讲：Guest Lecture: Dan Fu](notes_parts/18_guest_dan_fu.md)（[1:11:41](https://www.youtube.com/watch?v=9EEm4iMAF5s)）

> **本包是第 13–16 讲。** 请解压到和第 1–12 讲相同的文件夹里（如提示文件已存在就跳过），然后打开本文件按讲阅读。第 17–18 讲还在整理，会随后分批打包发来。

## 全系列工程经验汇总

第 1–16 讲的工程经验见各讲文末。全系列汇总会在 18 讲都写完后补上，这里不提前编造。

## 使用说明

- 每讲文首有标题、讲者、时长、链接和字幕来源。正文按时间线展开，关键图下有说明和时间戳 `[时:分:秒]`。
- 公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 课站或讲义源码（`lecture_XX.py` / `lecture_XX.pdf`）仅用于核对屏幕上出现过的内容，不把视频里没讲的材料补进正文。
