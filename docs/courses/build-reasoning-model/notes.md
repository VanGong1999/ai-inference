# Build A Reasoning Model (From Scratch) 学习笔记

> Sebastian Raschka 的八集视频系列完整中文学习笔记。目标是：**不看视频，只靠这些文档，也能学到课堂上讲到的全部内容。** 重点已用 Markdown **加粗**，不用彩色高亮。
>
> 每集正文在 `notes_parts/` 下，课件和演示截图在 `slides/` 下，用相对路径嵌入对应讲解处。

## 系列信息

| 项目 | 内容 |
| --- | --- |
| 系列名 | **Build A Reasoning Model (From Scratch)** |
| 播放列表 | https://www.youtube.com/playlist?list=PLfrHAQCRxtUs |
| 频道 | [Sebastian Raschka](https://www.youtube.com/@SebastianRaschka)（@SebastianRaschka，UC_CzsS7UTjcxJ-xXp1ftxtA） |
| 集数 / 总时长 | 8 集，约 **11 小时 7 分** |
| 配套代码 | https://github.com/rasbt/reasoning-from-scratch |
| 配套书 | *Build a Reasoning Model (From Scratch)*（Manning；购买链接 https://amzn.to/4aAKiFY）。笔记只写视频里真正讲到或屏幕上出现的内容，不从书里补未讲章节。 |
| 字幕 | 八集均使用 YouTube **官方英文字幕轨 English (United States)**（不是自动转写）。能判断的术语、函数名和数字已按口播与屏幕校正；不确定处标明「以屏幕为准」或「口播未说清」。 |

发布日期（按 Invidious 的日期理解，Asia/Shanghai）：2026-08-30、09-06、09-13、09-19、09-26、10-03、10-10、10-17。

## 课程结构

整条主线可以看成四段：

1. **常规 LLM 基础**（第 1–2 集）：动机、环境（`uv` / pip、CUDA / MPS）、加载 Qwen3 0.6B、文本生成、KV cache。
2. **评估**（第 3 集）：四种评估方法里深挖数学 **verifier**，在 MATH-500 上给出基座约 15.6% / 15.2%、官方推理版约 50.8% / 48.2% 的参照（两次运行略有波动），并为后面的 **RLVR** 铺路。
3. **推理期缩放**（第 4–5 集）：思维链提示、温度、top-p、self-consistency（多数投票）、log-probability 打分、self-refinement。不更新权重，只用更多算力挤准确率。
4. **训练**（第 6–8 集）：为 RLVR 实现 **GRPO**（第 6 集先不含 KL）、训练监控与 KL / clip 等稳定项（第 7 集）、以及用教师轨迹做 **蒸馏**（第 8 集）。

## 分集目录

- [第 1 集：Motivation & Code Setup](notes_parts/01_motivation_setup.md)（[43:27](https://www.youtube.com/watch?v=Kh9mqTzjuEQ)）
- [第 2 集：Loading a Base Model, Text Generation, and KV Caching](notes_parts/02_loading_generation_kvcache.md)（[1:36:42](https://www.youtube.com/watch?v=BJua0yjO5dk)）
- [第 3 集：The Verifier for Evaluation and RL with Verifiable Rewards](notes_parts/03_verifier_evaluation_rlvr.md)（[1:26:47](https://www.youtube.com/watch?v=JQJ_8_jSAoY)）
- [第 4 集：Inference Scaling 1 (Temperature, Top-p, Self-Consistency)](notes_parts/04_temperature_topp_self_consistency.md)（[1:37:12](https://www.youtube.com/watch?v=t5y-kS9nNxU)）
- [第 5 集：Inference Scaling 2 (Logprob Scoring, Self-Refinement)](notes_parts/05_logprob_self_refinement.md)（[1:08:40](https://www.youtube.com/watch?v=TVMyOJ_3Gxo)）
- [第 6 集：Reinforcement Learning 1 (Implementing GRPO for RLVR)](notes_parts/06_grpo_rlvr.md)（[1:26:54](https://www.youtube.com/watch?v=237Hf7Q3lgg)）
- [第 7 集：Reinforcement Learning 2 (Tracking, KL Terms, And More)](notes_parts/07_rl_tracking_kl.md)（[1:46:08](https://www.youtube.com/watch?v=VxfUrUrrczs)）
- [第 8 集：Distillation](notes_parts/08_distillation.md)（[1:21:18](https://www.youtube.com/watch?v=msp69FR5NZs)）

## 全系列工程经验汇总

下面只汇总跨集反复出现、或后面会直接用到的实践建议。各集文末还有更细的「工程经验」专节。

1. **先评估，再谈改进。** 用同一套 MATH-500 verifier 比较基座、官方推理版、以及你加的推理期技巧或训练。重复跑会有几个百分点的波动（第 3 集 15.6% / 50.8%，第 4 集再跑是 15.2% / 48.2%），重要结论应多跑几次取平均。
2. **设备和复现：** 想精确复现采样相关实验，优先 CPU（MPS 上 multinomial / 个别 token 可能不同，且会连锁改变整段答案）。CUDA 通常更接近 CPU。流程跑通后再换 GPU。输入张量和模型必须在同一设备。
3. **版本：** 打印 `torch`、`reasoning_from_scratch`、`tokenizers`、`sympy` 等版本。他常用 2.10，并在 2.11–2.13（及 CI 里的 2.14）上测过；出现莫名差异时先对齐版本。第 3 集对照表注明在 **PyTorch 2.8** 下测得，换版本可能不同。
4. **提示很脆。** 基座上「explain / let's think step by step」可以大幅提升 MATH-500（约 15% → 约 40%）；不用模板时分数也可能因背题而乱跳。真正重要的业务评估请用从不外传的私有题集，并尽量在本地用开权模型。
5. **解析要抗差。** 抽最后一个 `\boxed{}`，没有盒子要有退路；用 raw string；先写测试再跑全量；结果写成 JSONL，便于发现「人看是对的、grader 判错」。训练时的奖励可以比评估 parser 更严（不装箱直接 0 分）。
6. **采样与打分：** 温度常用约 0.3–0.7；温度为 0 退回贪心。Top-p 切掉低概率尾巴，通常包含刚刚越过阈值的那个 token。序列概率用 **`torch.log_softmax` 再求和 / 平均**，不要连乘原始概率。多数投票适合短数值答案；自由文本更适合打分或 best-of-N。
7. **不要把昂贵技巧当成日常默认。** Self-consistency、多轮 self-refinement、超长推理链都能加分，但也更贵、有延迟。只在真正在乎准确率、且没有严格时限时再开到最大。
8. **训练要隔离评测集、要监控、不要训太久不管。** 用约 12,000 道不在 MATH-500 里的 MATH 题做 RLVR / 蒸馏。跟踪平均奖励、长度、优势（均值≈0、标准差≈1）、熵和检查点准确率。第 6 集在 8 rollout × 512 token 上训到约 47%，接近官方 48.2%，但 step 过多会崩溃到 44%、再跌到约 30%。保存检查点；4×512 大约 15 GB，建议至少 4 条 rollout。
9. **大模型用 RLVR，小模型往往先蒸馏。** 硬、离策略蒸馏几乎就是带教师轨迹的监督微调。R1 教师在训练题上 **90.6%（10871/12000）**、MATH-500 上 **91.2%（456/500）**；轨迹按 2048 token 过滤后剩 **6,670 / 25**。0.6B 基座（15.2%）用 R1 轨迹 1/2/3 个 epoch 到 **30.6% / 32.4% / 33.6%**，用同家族 Qwen3 235B-A22B 教师则到 **45.0% / 43.8% / 44.2%**，接近官方推理版 48.2% 和第 6 集 GRPO（无 KL、50 步）的 47.4%，墙钟往往更短。
10. **工具：** 环境可用 `uv sync`；自己写进度条以减少依赖；Windows 文件名要避开非法字符；GitHub CI 覆盖 Windows。从仓库下载脚本后先看一眼再执行。

## 使用说明

- 每集文首有标题、讲者、时长、链接和字幕来源。正文按时间线展开，关键图下有说明和时间戳 `[时:分:秒]`。
- 第 3 集口播曾说 MATH 全集大约「80 万」道；第 6、8 集屏幕与口播则是约 **12,500** 道中使用 **12,000** 道。笔记以能与 MATH-500 划分对得上的后一数字为准，并把第 3 集那处标为可能的口误。
