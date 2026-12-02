# vLLM 小课堂：完整学习笔记

> 目标：不看视频、只看这份笔记，也能学会合集里讲到的全部内容。重点已用 **加粗** 标出。
>
> 请从本文件的目录进入各期。`notes.md` 是从头学到尾的入口。
>
> 课堂上的关键课件、代码和架构图截图已经嵌在各期对应讲解旁边，打开章节文件即可对照。图片存放在同级目录 `slides/` 下，按「期数_时-分-秒.jpg」命名；各期正文用相对路径 `../slides/文件名.jpg`（`notes_parts/` 与 `slides/` 是兄弟目录）。请把 `notes.md`、`notes_parts/` 和 `slides/` 放在同一课程文件夹里打开。

## 系列信息

| 项目 | 内容 |
| --- | --- |
| 合集名称 | **vLLM小课堂** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420)（mid=189708420） |
| 合集链接 | https://space.bilibili.com/189708420/lists?sid=8336139 |
| 空间 | https://space.bilibili.com/189708420/upload/video |
| 规模 | 正篇 **24** 期 + 附篇 **3** 期，共 **27** 集；总时长 **36 小时 2 分 57 秒**（以各集元数据时长合计） |
| 课件总目录 | [Google Drive 课件总目录](https://drive.google.com/drive/folders/1YQ3C025p5DzNPLaxa_dQ10P7hnfcqcp8) |
| 资料仓库 | https://github.com/princepride/live-streaming-tools |

这门系列课由 vLLM 社区维护者与一线贡献者主讲，面向要把大模型真正跑进生产环境的工程师。内容从「怎样把一个模型接到 vLLM」讲起，经过请求生命周期、上下文并行、前端重构、国产芯片与量化部署，再进入强化学习、投机解码、KV 传输、多模态与全双工、生产级推理架构等专题。

## 字幕与笔记说明

- B 站官方字幕 / AI 字幕在未登录时无法下载，本次未能取得官方字幕。笔记主要依据 **本地语音转写**（Sherpa-ONNX SenseVoice int8 中文模型）对照课堂画面（PPT / 代码 / 架构图 / 演示）整理，并用能公开获取的课件核对屏幕上的文字。转写会有识别错误（中英文术语、数字、专有名词尤其容易错），文中对能明确判断的术语已改正；**无法确定的地方会明确标出**。
- 笔记只写视频里真正讲到或屏幕上出现的内容，不额外编造知识点。
- 时间戳格式为 `[时:分:秒]`，便于回到原视频核对该段讲解。
- 标题、时长以各集视频页元数据为准。合集官方期数与部分外部索引的编号并不完全一致，本笔记按 **小课堂正篇（一）到（二十四）** 排列，附篇放在最后。
- 画面多数是讲者共享的桌面：课件放映、VS Code / 终端演示、浏览器文档。有些帧带有桌面任务栏或播放器边框，不影响阅读正文。

- **27 集正文均已按 SenseVoice 口播加厚**（正篇 01–24 与附篇 A/B/C，含现场问答），并于 2026-12-02（Asia/Shanghai）回写 [工程经验汇总](notes_parts/98_engineering_tips.md) 与 [重点回顾](notes_parts/99_review.md)。转写仍可能把术语听错，正文已按课件和画面纠正；不确定处在各期里标明，不编造。

## 如何使用这份笔记

- 如果你完全没有推理框架或 AI Infra 基础，建议先看附篇 **《AI Infra 新手答疑》**，再从正篇第 1 期「如何在 vLLM 中接入一个模型」和第 3 期「一个 Request 的完整旅程」建立整体图像。
- 各期相对独立：做模型接入、并行、量化、RL、Omni、投机解码或 KV 传输时，也可以直接进入对应那一期。
- 文中的代码、配置和数字以课堂上实际讲过、屏幕上出现过的为准。重点、坑和取舍已加粗；全系列末尾有「工程经验汇总」与「重点回顾」。

## 目录

### 正篇

- [vLLM小课堂（一）：如何在vLLM中接入一个模型](notes_parts/01_access_model.md) ｜ `1:12:23` ｜ [视频](https://www.bilibili.com/video/BV1gYL965ERP)
- [vLLM小课堂（二）：大家一起来学DeepSeek-v4](notes_parts/02_deepseek_v4.md) ｜ `1:32:31` ｜ [视频](https://www.bilibili.com/video/BV17iJF67EaY)
- [vLLM小课堂（三）：一个Request的完整旅程](notes_parts/03_request_journey.md) ｜ `1:55:26` ｜ [视频](https://www.bilibili.com/video/BV1yrJH6pEFQ)
- [vLLM小课堂（四）：PCP与DCP详解](notes_parts/04_pcp_dcp.md) ｜ `1:29:48` ｜ [视频](https://www.bilibili.com/video/BV1W1L96KEf5)
- [vLLM小课堂（五）：Rust前端重构](notes_parts/05_rust_frontend.md) ｜ `1:13:12` ｜ [视频](https://www.bilibili.com/video/BV19fJJ6AE6W)
- [vLLM小课堂（六）：昇腾部署GLM5指南](notes_parts/06_ascend_glm5.md) ｜ `1:39:27` ｜ [视频](https://www.bilibili.com/video/BV1eoJJ6eEUv)
- [vLLM小课堂（七）：Auto Round加速LLM/VLM低比特量化部署](notes_parts/07_auto_round.md) ｜ `1:16:37` ｜ [视频](https://www.bilibili.com/video/BV1etjE69Efx)
- [vLLM小课堂（八）：veRL-Omni，多模态大语言模型也能强化学习！？](notes_parts/08_verl_omni.md) ｜ `37:08` ｜ [视频](https://www.bilibili.com/video/BV1qd7n6TEZk)
- [vLLM小课堂（九）：当vLLM遇见slime](notes_parts/09_vllm_slime.md) ｜ `1:03:53` ｜ [视频](https://www.bilibili.com/video/BV1LGMP6FEQa)
- [vLLM小课堂（十）：kv connector的前世今生](notes_parts/10_kv_connector.md) ｜ `2:05:11` ｜ [视频](https://www.bilibili.com/video/BV1gRNF6PEc3)
- [vLLM小课堂（十一）：让长序列 MoE RL训练更好调](notes_parts/11_long_seq_moe_rl.md) ｜ `1:13:32` ｜ [视频](https://www.bilibili.com/video/BV1WLKw6aEDq)
- [vLLM小课堂（十二）：DSpark，当下最强投机解码详解](notes_parts/12_dspark.md) ｜ `1:12:56` ｜ [视频](https://www.bilibili.com/video/BV18E3u63EdR)
- [vLLM小课堂（十三）：将系统效率推向极致，Attention FFN分离详解](notes_parts/13_attention_ffn.md) ｜ `1:28:08` ｜ [视频](https://www.bilibili.com/video/BV14Jgg6iEhN)
- [vLLM小课堂（十四）：Diffusion模型也能continuous batching？！vLLM-Omni中的Diffusion CB详解](notes_parts/14_diffusion_cb.md) ｜ `1:03:13` ｜ [视频](https://www.bilibili.com/video/BV189816ZE9C)
- [vLLM小课堂（十五）：基于vLLM的Kimi K3智能体生产级推理服务](notes_parts/15_kimi_k3_serving.md) ｜ `1:55:40` ｜ [视频](https://www.bilibili.com/video/BV1Wv4k6YEdB)
- [vLLM小课堂（十六）：基于VeRL-Omni的MiniMax-H3 RL后训练实践](notes_parts/16_minimax_h3_rl.md) ｜ `1:03:29` ｜ [视频](https://www.bilibili.com/video/BV1skYQ63EPW)
- [vLLM小课堂（十七）：vLLM语义路由器-探索多模型系统智能的边界](notes_parts/17_semantic_router.md) ｜ `1:25:12` ｜ [视频](https://www.bilibili.com/video/BV13Jeh68Eam)
- [vLLM小课堂（十八）：RL-Kernel，大模型RL后训练中的训推一致性实践](notes_parts/18_rl_kernel.md) ｜ `1:16:19` ｜ [视频](https://www.bilibili.com/video/BV1Ech96cEzW)
- [vLLM小课堂（十九）：让MiniMax H3又快，又强](notes_parts/19_minimax_h3_fast.md) ｜ `1:26:38` ｜ [视频](https://www.bilibili.com/video/BV115HY6tEmQ)
- [vLLM小课堂（二十）：SI的下一个拐点，vLLM-Omni如何让模型边听边说](notes_parts/20_omni_full_duplex.md) ｜ `1:26:56` ｜ [视频](https://www.bilibili.com/video/BV1zRpg6REeh)
- [vLLM小课堂（二十一）：拆解DeepSeek生产推理架构，从DeepInfer源码到技术报告](notes_parts/21_deepseek_prod_infer.md) ｜ `1:09:09` ｜ [视频](https://www.bilibili.com/video/BV1cgHP6BEp1)
- [vLLM小课堂（二十二）：显存不够模型也能跑得起来？！loader/offloader/HWR 重构](notes_parts/22_loader_offloader_hwr.md) ｜ `1:17:32` ｜ [视频](https://www.bilibili.com/video/BV11mxk6hE3F)
- [vLLM小课堂(二十三) : InferRSI × vLLM-Omni 用 Agent App 加速模型接入与性能优化](notes_parts/23_inferrsi_omni.md) ｜ `1:24:31` ｜ [视频](https://www.bilibili.com/video/BV1Mwy8z8Ese)
- [vLLM小课堂 ( 二十四 ) : vLLM-GR, 低时延生成式推荐系统实践](notes_parts/24_vllm_gr.md) ｜ `1:22:01` ｜ [视频](https://www.bilibili.com/video/BV1wc1TzRE95)

### 附篇（合集其他）

- [AI Infra新手答疑-vLLM从入门到精通](notes_parts/A_beginner_qa.md) ｜ `1:05:12` ｜ [视频](https://www.bilibili.com/video/BV1nEYv6XE15)
- [vLLM-Omni day-0 MiniMax H3支持：探索最强视频生成模型推理的极限](notes_parts/B_omni_minimax_h3.md) ｜ `34:22` ｜ [视频](https://www.bilibili.com/video/BV1xmuT6dE1M)
- [vLLM day-0 Kimi K3支持：探索智能新前沿的推理边界](notes_parts/C_day0_kimi_k3.md) ｜ `1:32:31` ｜ [视频](https://www.bilibili.com/video/BV11z3m63ECo)

- [工程经验汇总](notes_parts/98_engineering_tips.md)
- [重点回顾](notes_parts/99_review.md)

## 各期一览

| 期数 | 标题 | 时长 | 上传日期（Asia/Shanghai） |
| --- | --- | --- | --- |
| 01 | [vLLM小课堂（一）：如何在vLLM中接入一个模型](notes_parts/01_access_model.md) | 1:12:23 | 2026 年 6 月 17 日 |
| 02 | [vLLM小课堂（二）：大家一起来学DeepSeek-v4](notes_parts/02_deepseek_v4.md) | 1:32:31 | 2026 年 6 月 14 日 |
| 03 | [vLLM小课堂（三）：一个Request的完整旅程](notes_parts/03_request_journey.md) | 1:55:26 | 2026 年 6 月 13 日 |
| 04 | [vLLM小课堂（四）：PCP与DCP详解](notes_parts/04_pcp_dcp.md) | 1:29:48 | 2026 年 6 月 17 日 |
| 05 | [vLLM小课堂（五）：Rust前端重构](notes_parts/05_rust_frontend.md) | 1:13:12 | 2026 年 6 月 13 日 |
| 06 | [vLLM小课堂（六）：昇腾部署GLM5指南](notes_parts/06_ascend_glm5.md) | 1:39:27 | 2026 年 6 月 13 日 |
| 07 | [vLLM小课堂（七）：Auto Round加速LLM/VLM低比特量化部署](notes_parts/07_auto_round.md) | 1:16:37 | 2026 年 6 月 20 日 |
| 08 | [vLLM小课堂（八）：veRL-Omni，多模态大语言模型也能强化学习！？](notes_parts/08_verl_omni.md) | 37:08 | 2026 年 6 月 27 日 |
| 09 | [vLLM小课堂（九）：当vLLM遇见slime](notes_parts/09_vllm_slime.md) | 1:03:53 | 2026 年 7 月 5 日 |
| 10 | [vLLM小课堂（十）：kv connector的前世今生](notes_parts/10_kv_connector.md) | 2:05:11 | 2026 年 7 月 11 日 |
| 11 | [vLLM小课堂（十一）：让长序列 MoE RL训练更好调](notes_parts/11_long_seq_moe_rl.md) | 1:13:32 | 2026 年 7 月 18 日 |
| 12 | [vLLM小课堂（十二）：DSpark，当下最强投机解码详解](notes_parts/12_dspark.md) | 1:12:56 | 2026 年 7 月 25 日 |
| 13 | [vLLM小课堂（十三）：将系统效率推向极致，Attention FFN分离详解](notes_parts/13_attention_ffn.md) | 1:28:08 | 2026 年 8 月 15 日 |
| 14 | [vLLM小课堂（十四）：Diffusion模型也能continuous batching？！vLLM-Omni中的Diffusion CB详解](notes_parts/14_diffusion_cb.md) | 1:03:13 | 2026 年 8 月 22 日 |
| 15 | [vLLM小课堂（十五）：基于vLLM的Kimi K3智能体生产级推理服务](notes_parts/15_kimi_k3_serving.md) | 1:55:40 | 2026 年 8 月 29 日 |
| 16 | [vLLM小课堂（十六）：基于VeRL-Omni的MiniMax-H3 RL后训练实践](notes_parts/16_minimax_h3_rl.md) | 1:03:29 | 2026 年 9 月 12 日 |
| 17 | [vLLM小课堂（十七）：vLLM语义路由器-探索多模型系统智能的边界](notes_parts/17_semantic_router.md) | 1:25:12 | 2026 年 9 月 19 日 |
| 18 | [vLLM小课堂（十八）：RL-Kernel，大模型RL后训练中的训推一致性实践](notes_parts/18_rl_kernel.md) | 1:16:19 | 2026 年 9 月 26 日 |
| 19 | [vLLM小课堂（十九）：让MiniMax H3又快，又强](notes_parts/19_minimax_h3_fast.md) | 1:26:38 | 2026 年 10 月 3 日 |
| 20 | [vLLM小课堂（二十）：SI的下一个拐点，vLLM-Omni如何让模型边听边说](notes_parts/20_omni_full_duplex.md) | 1:26:56 | 2026 年 10 月 10 日 |
| 21 | [vLLM小课堂（二十一）：拆解DeepSeek生产推理架构，从DeepInfer源码到技术报告](notes_parts/21_deepseek_prod_infer.md) | 1:09:09 | 2026 年 10 月 24 日 |
| 22 | [vLLM小课堂（二十二）：显存不够模型也能跑得起来？！loader/offloader/HWR 重构](notes_parts/22_loader_offloader_hwr.md) | 1:17:32 | 2026 年 10 月 31 日 |
| 23 | [vLLM小课堂(二十三) : InferRSI × vLLM-Omni 用 Agent App 加速模型接入与性能优化](notes_parts/23_inferrsi_omni.md) | 1:24:31 | 2026 年 11 月 21 日 |
| 24 | [vLLM小课堂 ( 二十四 ) : vLLM-GR, 低时延生成式推荐系统实践](notes_parts/24_vllm_gr.md) | 1:22:01 | 2026 年 11 月 28 日 |
| A | [AI Infra新手答疑-vLLM从入门到精通](notes_parts/A_beginner_qa.md) | 1:05:12 | 2026 年 9 月 13 日 |
| B | [vLLM-Omni day-0 MiniMax H3支持：探索最强视频生成模型推理的极限](notes_parts/B_omni_minimax_h3.md) | 34:22 | 2026 年 8 月 8 日 |
| C | [vLLM day-0 Kimi K3支持：探索智能新前沿的推理边界](notes_parts/C_day0_kimi_k3.md) | 1:32:31 | 2026 年 8 月 2 日 |
