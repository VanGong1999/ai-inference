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

> 第 1–18 讲正文已按口播加厚写完（含「工程经验」、无「待转写」、引图均存在）。

> **本包是第 17–18 讲，也是本系列最后一批。** 请解压到与前几包相同的文件夹里（如提示文件已存在就跳过），然后打开本文件按讲阅读。本包同时带上了全部 18 讲的 Markdown，以及更新后的全系列工程经验汇总；前 16 讲的截图仍在你已解压的前几包里。

## 全系列工程经验汇总

以下各条均摘自对应讲次文末已经写好的「工程经验」，只汇总视频里出现过的经验，不另编造。更完整的表述、数字和配图仍以各讲正文为准。

### 第 1 讲：Overview, Tokenization

1. **先本地验证正确性，再上集群看性能。** 作业被刻意设计成：大部分可以在笔记本上实现并用单元测试检查；真正的训练 run、kernel 基准，再拿到学校提供的算力（今年是 **Modal** 上的 credits，不再是去年那种 SSH 集群）上去做。不要一上来就把未经验证的代码丢到贵的 GPU 上。
2. **如果用 AI 辅助，必须带着课程的 `AGENTS.md` / 教学向提示。** 编码智能体已经强到可以「把作业都做完」，但把 PDF 直接喂给 Claude Code 学不到东西。官方提示允许问概念和代码问题，避免直接代写 Transformer。这是 2026 春季学期第一次试这个政策，有问题要给课程组反馈。
3. **小尺度上的输赢不能直接外推。** MLP 在小模型里可能只占大约 44% 的 FLOPs，到 175B 能到大约 80%；许多能力也会在临界规模才涌现。优化对象（例如死磕 attention）在另一尺度上可能不是瓶颈。
4. **能迁移的是机制和心态，不一定是建模直觉。** 对一切做 profile 和 benchmark、把硬件效率吃满、认真对待缩放——这些到大尺度仍然成立。像 SwiGLU 这类「论文自己都说解释不了」的选择，必须靠大规模实验，不要假装在笔记本上已经得到了最终答案。
5. **把效率写成准确率的一部分。** 正确理解 bitter lesson：重要的不是「算法无用」，而是 **能随规模扩展的算法**。`accuracy = efficiency × resources`。规模越大，几个百分点的效率越值钱。
6. **资源核算先于拍脑袋改架构。** 计算和参数/激活往往不在同一处，搬运（尤其是从 HBM 读出再写回）常常比算术本身更贵。屏幕上的核算例子是 `6 * 70e9 * 1e12 = 4.2e23` FLOPs（70B 参数、1T tokens）。B200 峰值是 **2.25 PFLOP/s（bf16）**、**8 TB/s** 带宽。还给出经验法则 **D ≈ 20N**（70B 大约配 ~1.4T tokens），但未计入推理成本。写 kernel 的第一原则是减少数据搬运：融合算子、tiling。
7. **推理要分开想 prefill 和 decode。** Prefill 更像训练；decode 很快变成 memory-bound。系统作业和真正做 serving 时，不要只用训练时的直觉去套推理。
8. **缩放想的是配方，不是单次 run。** 给定 FLOP 预算，先想 config：模型多大、数据多少。经典 compute-optimal 曲线很有用，但没计入推理成本；实践中常常训得比 compute-optimal 更小，以便部署。外推前最好像 Marin 那样预先登记预测，再对照真实 run。
9. **评估要多样，并提防污染。** 内部困惑度和外部能力指标不是一回事；「held-out 上 1.2 的困惑度」需要被解释，而不是被当作成绩单。尽量准备多套评估；不在公开互联网上的数据有助于避免 contamination。
10. **数据是流程，不是一个文件。** 原始数据往往是 HTML / PDF / 代码目录，要经过采集、过滤、去重、可能的合成改写，再按 pretraining / mid-training / post-training 分段使用。固定计算预算下，在坏数据上多花的时间就是从好数据上偷来的。
11. **后训练是弱监督加不稳定的 RL 系统。** PPO / GRPO 等算法难调；实现上通常要同时跑推理服务器和训练服务器，并处理 off-policy。把吞吐打满和保持 on-policy 是一对矛盾，作业 5 会让你在数学基准上把这条链路跑通。
12. **分词实现上的具体教训。**
    - 用 **字节数 / token 数** 定义压缩比，不要和「token 数 / 字节数」弄反。
    - 字符级：词表太大、罕见字符浪费槽位；字节级：词表小但压缩比为 1、序列太长；词级：语义好但词表无界，UNK 会搞乱困惑度。
    - BPE 从字节出发、合并最频繁相邻对，罕见内容自动拆细，不再需要 UNK。
    - 作业里的朴素 `encode()` 若循环全部 merges（次数约等于 `vocab_size - 256`），会极慢；只处理相关 merges，并建索引。
    - 先做 pre-tokenization 再分块编码；正确处理特殊 token；必要时用 Rust / C 重写热点。
    - 即使将来模型直接吃字节，仍然需要「可变大小的块 / 抽象」——对视频、DNA 这类低信噪比序列尤其如此。
13. **开放权重不等于可复现。** 这门课依赖 Llama、DeepSeek、Qwen、OLMo、Marin 这类开放工作才能讲下去；但即便是开放论文也常常缺数据配比等关键细节。能做的是用开放材料「三角定位」前沿做法，而不是假设可以一字不差地复制。

---

### 第 2 讲：PyTorch (einops)

- **先做资源核算，再谈优化。** 给定计算和内存（这门课里数据往往还不是瓶颈），问题是能训出多好的模型。两道开场题就是范本：70B × 15T × 1024 张 H100、MFU 0.5，要用 \(6ND\) 去除以「卡数 × 峰值 × MFU」得到大约 **144 天**；8 张 80 GB 的 H100 用 AdamW，按 12 字节/参数粗算大约 **53B**，但别忘了激活还没算进去。
- **屏幕和口播、注释和公式都可能对不上，以检查器为准。** 本讲至少有四处：题目写成 1024 B100s、口播改成 H100；「8 H100s for 2 weeks」的公式其实只乘了一周（\(4.788\times 10^{21}\)）；ReLU 注释写 `~1/2`、检查器是 0.25；内存公式把「参数个数」写成了「参数内存」。养成对照检查器的习惯。
- **精度是一条明确的阶梯。** float32 安全但贵（4 字节），float16 动态范围差（`1e-8` 会下溢成 0），**bf16 是训练的甜区**（与 fp16 同样的内存、与 fp32 同样的动态范围）。混合精度（Micikevicius+ 2017）通常是：参数 / 激活 / 梯度用 bf16，优化器状态留 fp32。PyTorch AMP 会把 MatMul 等安全运算投下精度，把 exp 一类留在 fp32。再往下有 2022 年的 fp8（H100 的 E4M3 范围 [-448, 448]，E5M2 范围 [-57344, 57344]）和 2025 年的 nvfp4（离散取值在 -6 到 6，外加每 block 的缩放；Nemotron 3 Super 用 NVFP4 训过）。很多低精度是 NVIDIA 栈在底层完成的，不是改一个 dtype 就行。1-bit 目前更多是训练后再量化，而不是从零训一个可信的 1-bit 语言模型。
- **默认张量在 CPU 上。** 不 `.to("cuda")`（或等价写法）就没有加速。讲义若在没有 GPU 的笔记本上执行，基准数字不要直接当真。
- **用 einops 按名字思考，避免跟下标和转置较劲。** einsum 是带记账的广义 MatMul，输出里没写的维被求和；`...` 可以吃掉任意 batch 维；reduce 覆盖 sum/mean/max/min；rearrange 负责拆开和压扁。它是语法糖，不应指望单纯换写法就变快，但能少写错，作业里会用到。
- **FLOPs 与 FLOP/s 不要混；规格表上的峰值先除以 2。** H100 bf16 宣传的 1979 teraFLOP/s 带稀疏，稠密按 **989** 计。8 张 H100 跑一周大约是 \(4.8\times 10^{21}\) FLOPs；GPT-3 训练约 \(3.14\times 10^{23}\)，GPT-4 有猜测到 \(2\times 10^{25}\)。
- **前向线性层是 \(2 \times\) token 数 \(\times\) 参数量；一步训练大约是 \(6ND\)。** 反向对每一层要算「对输入的梯度」和「对参数的梯度」，所以大约是前向的两倍，合计 6。这是 MLP 的精确计数，对短上下文的 Transformer 也是好近似；超长上下文时注意力的平方项会额外冒出来。逐步训练时，这里的「数据点数」就是 batch size。
- **计时一定要 `cuda.synchronize()`，而且要多次取平均。** 漏掉同步会得到假的「超快」数字。MFU = 实际 FLOP/s ÷ 承诺 FLOP/s。0.5 算好，纯大 MatMul 或许能到 0.8，0.1 就该排查。承诺值已经是除过 2 的稠密峰值。
- **用算术强度判断瓶颈，不要只看「这个算子看起来复杂不复杂」。** H100 的加速器强度约 **295 FLOPs/byte**（带宽 3.35 TB/s）。ReLU 只有 0.25，GeLU 大约 5，点积大约 0.5，矩阵-向量大约 1，全都 memory-bound——所以孤立地看，GeLU 并不比 ReLU 更慢。\(n \times n\) MatMul 的强度大约是 \(n/3\)（\(n=1024\) 时是 **341**），这才跨过 295，变成 compute-bound。矩阵越大越好；推理时一次一个 token，退化成矩阵-向量，会重新掉回 memory-bound。Roofline 把这件事画成「左边走带宽斜线、右边被峰值封顶」；MFU 在理想模型下就是 \(\min(1, \text{算术强度}/\text{加速器强度})\)。
- **一步训练的内存要分四块：参数、激活、梯度、优化器状态。** 混合精度下前三块常用 bf16（2 字节），优化器状态常用 fp32。AdaGrad 每参数 4 字节，Adam 8 字节，优化器状态往往占掉很大一块容量，但通常不是速度瓶颈。激活随 batch 和层数涨，才既影响装得下又影响搬得动。
- **减内存是为了换更大的 batch（以及塞进更大的模型）。** 梯度累积用 micro-batch 把激活降下来，同时保持有效大 batch；激活检查点用重算换存储，一个 block 只检查点输出大约能省一半，更深度的网络可以用每隔 \(\sqrt{L}\) 层设一个检查点作为甜点。这都是用计算或步数结构，去换 HBM 里的空间。

---

### 第 3 讲：Architectures

- **先向别人的大规模训练学习，再决定自己动哪一只旋钮。** 最好的是自己做实验；第二好的是扫一遍公开模型，找出「几乎人人都固定」的选择和「改了也不怎么伤」的选择。不要指望单篇技术报告能给出完整细节。一次训练通常只改一件事，很少有人把整套架构推倒重来；Google / Gemma 是少数会大幅调味的。
- **作业 1 的现代 Transformer 不是 2017 年那一版。** 常见配置是：pre-norm（或至少把归一化拿出残差流）、RoPE、SwiGLU、线性层和 RMSNorm 都去掉 bias。很多是从 Llama 谱系继承来的。
- **让残差流保持干净。** 几乎所有现代 LM 都不用原版那种残差路上的 post-norm（BERT 是 post-norm；OPT-350M 是少见的例外）。Prenorm 让梯度可以直穿，尖峰更少，网络也更容易做深。也可以把归一化放在计算之后但仍在残差外（Grok、Gemma 2、OLMo 2）。不稳的时候，「再撒一个 LayerNorm」往往真的有用。
- **RMSNorm 和丢掉 bias，首先是系统账，其次才是表达力。** LayerNorm 可以只占 0.17% 的 FLOPs，却占到约 25.5% 的运行时间（Ivanov et al 2023 的那张小模型账）。FLOPs ≠ runtime。Narang et al 2020 在 223M 上显示 RMSNorm 步速从 3.50 升到 3.68，下游还略好。典型负载上丢掉 bias 也几乎是免费收益。
- **门控（*GLU）是激活里真正值得记住的那一条轴。** ReLU / GeLU 都能训出能用的模型（GPT-3 用 GeLU），但现代主流是 SwiGLU 或 GeGLU。为了参数对齐，把 \(d_{ff}\) 再乘 2/3。这不是「没有就不行」（Nemotron 340B 用了 Squared ReLU），但是稳定的免费增益。
- **并行层现在不大流行。** GPT-J / PaLM 曾把它作为系统优化（PaLM 宣称无性能损失、利用率 +15%），但有效深度近似减半；串行路径优化变好之后，多数人不再用。没有很好的公开对照实验，后来的 Google 模型弃用本身是一种信号。
- **位置编码几乎已经收敛到 RoPE。** 它用二维配对旋转保证内积只依赖相对位置，乘 sin/cos 而不是加，避免交叉项；作用在每次注意力的 Q、K 上。Gemma 4 的 p-RoPE 可以只转前两维。绝对位置、正弦、往注意力里加相对偏置都还存在，但 2024 年后 RoPE 是默认。
- **超参数往往有一块宽容的盆地，先用共识值。** \(d_{ff}\approx 4 d_{model}\)（GLU 约 2.5–2.67，Llama 约 3.5）；T5 的 64 倍能用，但 T5 v1.1 又退回约 2.5。头数 × 头维 ≈ 模型维。纵横比 \(d_{model}/n_{layer}\) 大约 100（表上 Llama 102、GPT-3 一组 128，T5-11B 只有 33）。词表：单语大约 3 万，多语 / 生产大约 10–20 万。比不同分词器时，用 bits per byte 更干净。极深会逼出流水线并行，变宽则更容易张量并行。
- **权重衰减在单遍、数据远多于参数的预训练里，常常是在帮优化而不是在防过拟合。** 和训练损失–验证损失的「过拟合故事」对不上；它和学习率衰减绑在一起时，往往收敛到更好的点。Dropout 已不大流行。先验很难推出这些互动，所以这门课强调自己上手。
- **不稳先查两处 softmax。** 输出侧可用 z-loss（Devlin 2014；PaLM 用 \(10^{-4}\log^2 Z\)；Baichuan 2、DCLM、OLMo 2/3 也用）让 \(\log Z\) 靠近 0。注意力侧的 QK-norm 现在非常标准，几乎不伤性能。Gemma 系的 logit soft-capping（\(\mathrm{soft\_cap}\cdot\tanh(\cdot/\mathrm{soft\_cap})\)，注意力 50、末层 30）更安全也更伤表达力，单独用会掉点。
- **为推理服务时，算术强度会从训练/prefill 的舒适区掉进「每步都在读 KV」的困境。** MQA 让所有头共享 K、V，cache 变小，但表达力掉得明显；GQA 用 KV 头数做旋钮，几乎是今天的默认。训练时就要按这个结构来，不是只在推理时改。更进一步的 MLA 留到后面。
- **长上下文的当前标准是混合，而不是纯粹的全局或纯粹的局部。** GPT-3 已经交替过；Command A 是每 4 层一次全注意力，长程甚至用 NoPE、短程用 RoPE+SWA。LLaMA 4、Gemma 3/4、OLMo 3 走 SWA+Full RoPE；Qwen 3.5 把便宜层换成 gated delta net。这是过去一年开源模型里最活跃的架构主题之一。

---

### 第 4 讲：Attention Alternatives and Mixtures of Experts

- **先榨干常数，再改复杂度。** FlashAttention 没有取消 \(n^{2}\)，但在 A100 上能把短序列的 ~36 TFLOPs/s 提到两倍，并用「不物化注意力矩阵」让 16k 从 PyTorch OOM 变成可跑（FlashAttention-2 在 16k 约 **176** TFLOPs/s）。DSA 的 indexer 也仍是二次，省的是低维 / 低精度的常数，以及把全注意力限制在有上界的 \(k\) 上。他原话：有时不要太纠结二次还是非二次。
- **线性注意力能在生产里用，是因为「对偶 + 混合」，不是因为纯线性已经够强。** 结合律把 \((QK^{\top})V\) 重排成 \(Q(K^{\top}V)\)，从 \(n^{2}d_k+n^{2}d_v\) 变成 \(2n d_v d_k\)；同一套更新既可以当并行矩阵乘来训，也可以当固定状态的 RNN 来推。丢掉 softmax 是有损的那一步。截至本讲，大规模上被验证的都是 hybrid：Minimax **7:1**、Nemotron 3 **约 3:1**、Qwen 3.5 / Next **3:1 GDN**。受控消融里，小混合比几乎不掉点，纯 RNN 会明显掉。设计约束是：循环里的系数尽量只依赖当前输入，对偶才还在。
- **Mamba-2 / GDN 可以记成「线性注意力 + LSTM 式的门」。** Mamba-2 用 \(\gamma_t=f(x_t)\) 决定忘多少状态；GDN 再用 \(\beta_t\) 决定写不写，并沿 \(k_t\) 做 \(I-\beta_t k_t k_t^{\top}\) 的擦除。\(v_t^{\top}D\) 只是输出残差，不是核心状态论证。这些式子和 fast weight / test-time training / 元学习最小二乘多次重逢。
- **DSA 是正交的一条工程路径。** 短上下文预训 → 长上下文扩展时再打上 lightning indexer，不必从零带着不可微 Top-K。DeepSeek v3.2、GLM-5 说明质量可以接近当时前沿，prefill / decode 随长度涨得更慢。选择阶段用低精度、混合阶段用全精度，是他对 FP4 一类问题的直觉。
- **MoE 的心智模型是「同样 FLOP、更多（稀疏）参数」。** Fedus 2022 里专家从 1e 到 256e、激活不变，test loss 下降；OlMoE 在 128×H100 上用 1.3B 激活 / 6.9B 总参对照 1.3B 稠密，大约 **2×** 墙钟、**3×** 更少 FLOP/token。过了一定规模，开源发布以 MoE 为主；激活参数才是比总参数更相关的成本口径。
- **路由器要极简，难的是训练时的稀疏。** 实践几乎全是 token-choice Top-K，路由器就是一次内积。RL 和线性指派「更正确」，但不是现在能规模化的。哈希路由作为基线居然也有收益。训练时必须稀疏，否则没有效率；于是门控不可微——社区的答案不是 RL，而是 **均衡损失**（再加设备 / 通信均衡）。DeepSeek v3 的「aux-loss-free」仍然留了 sequence-wise 辅助项。去掉均衡会专家崩塌，大量参数作废。
- **细粒度 + 共享专家是当前默认图纸，但共享并非所有消融都买单。** DeepSeek v1 起成为标准（类似 Llama 对稠密模型的地位）；OlMoE 认为共享几乎没帮助、细粒度有帮助。共享专家没法靠分片省通信，常靠复制换带宽。表里 Llama 4 Maverick 是 128 routed / 1 active / 1 shared，和 Mixtral 的 8/2/0 已经不是同一代设计。
- **系统是一等公民。** 专家并行多一根轴，但也引入通信；Nemotron 3 用「先降维再通信」管账单。早期推理栈会静默丢 token，造成跨用户的随机性，MegaBlocks 一类已经基本修掉。路由器建议 Float32，必要时加 z-loss。微调专家很容易过拟合：只微调注意力 / 非 MoE 层，或像 DeepSeek 那样上 **1.4M** 级 SFT。Upcycling 曾经有过 MiniCPM、Qwen 1.5 MoE 的成功，但「先训稠密再转换」已经不再是今年的主流。
- **DeepSeek 线是值得精读的一条进化。** v1：16B / 2.8 激活，2 共享 + 64/4 细粒度，标准均衡；v2：236B / 21 激活，加上 Top-M 设备路由和通信均衡；v3：671B / 37 激活，Sigmoid+Softmax、偏置式均衡，再配 MLA（低维 \(c\) 做 KV cache，RoPE 留非 latent 维）和 MTP（屏幕写明他们实际只多预测 1 步）。读这些论文，既是学 MoE，也是学「把系统约束写进架构」。

### 第 5 讲：GPUs, TPUs

- **先建立对的硬件心智模型，再谈技巧。** GPU 是吞吐机器，不是低延迟 CPU。计算单元是 SM（里面是 SP / 线程），调度单位是 32 线程的 warp，块保证跑在同一 SM 上才能共享 shared memory。SIMT 意味着一个 warp 里指令必须相同，`if` 会让另一半空转，所以用 mask / 乘法比分支更友好。
- **数字不要串台。** 屏幕上至少有三套 SM 数：**GA100 全芯片 128**、**A100 产品 108**（wave quantization 那页写死了）、**H100 132**（对 TPU v5p 的表）。口播曾把 132 说成 A100，以屏幕列名为准。延迟也以表格为准：L1 **33** 周期、shared **23/19**、L2 **200**、全局 **290**（约 8–9 倍，不是随口的整 10 倍）。H200 的 144 GB 指全局内存。
- **「Tensor core」在 GPU 和 TPU 上不是同一个东西。** GPU 的 tensor core 是矩阵乘电路（≈ TPU MXU，都是 systolic array）；TPU 的 tensor core 更像 SM。H100 有 132 个 SM、528 个 tensor core；TPU v5p 是 2 个 Tensor Core、8 个 MXU、更少但更大的乘单元，灵活度更低（他遇到过最小维度 64 的硬限制）。概念可以迁移，组网差异留给并行课。
- **从 V100 起，矩阵乘是特权运算（屏幕写 >10× 快于其它浮点）。** 想跟着计算一起缩放的架构，里面对矩阵乘几乎是刚需。与此同时，20 年里 FLOP 大约 60000×，DRAM 带宽大约 100×，互连大约 30×——缺口只会更大，优化越来越是在喂数据，推理侧已经出现 prefill–decode 分离、甚至按层拆到不同加速器。
- **Roofline 的目标是离开斜线、站上平顶。** 手段几乎都是少搬或重复利用数据：低精度（注意本讲把 intensity 写成 bytes/FLOP：ReLU 在 FP32 是 **8**、FP16 是 **4**）、融合（\(\sin^2+\cos^2\) 朴素 5 个 kernel）、重计算（三个 sigmoid 的访从 8 降到 5，即 5/8）、合并 burst、tiling（全局读从 \(N\) 降到 \(N/T\)）。控制发散是唯一不太属于内存故事的一条。
- **低精度越往下越「怪」。** 难的是哪些算子降、哪些保持。MXFP8 每 32 个元素一个 E8M0 缩放，转置要另存一份量化结果，不是所有层都进 MXFP8，matmul 上大约 20%–30% 而不是 2×。MXFP4 的可表示值大约 −6 到 6，每 16 个一个 E4M3 缩放；大模型生产训练他认为还没真正铺开，但可能很快到来。末层难量化，因为他是损失的一阶项。
- **Tile 大小和矩阵形状不是迷信，是对齐和 wave。** 要能被 tile / burst 整除，通常 2 的幂、最好还被 32 整除。Karpathy 把词表从 50257 垫到 50304 换来约 25% 加速，就是对齐。1792→1793、tile 256×128，tile 数从 98 跳到 120，超过 A100 的 108 个 SM，多出来的 12 个 tile 让大部分芯片空等一轮——这就是 wave quantization。`max-autotune` 会花大约一刻钟帮你搜 tile。
- **FlashAttention 没有新的魔法，是零件的组合。** Tiling 解决 KQV 矩阵乘；在线 softmax（屏幕写作 Mikailov and Gimelshein 2018）把全局归约改成可按块做的望远镜和；融合减少往返；反向丢掉 \(N^2\) 激活、按 tile 重算。看懂这些，就不会只把 FlashAttention 当成一个更快的黑盒 kernel。

### 第 6 讲：Kernels, Triton, XLA

- **先测后写。** 成功配方是 benchmark / profile → 修改 → 再测。不要先凭感觉手写 kernel。作业会强制你用 Nsight，习惯提前养成。
- **GPU 计时必须用 CUDA event，并且 `synchronize`。** 用 CPU 墙钟会把异步和启动开销算进去。记得 warmup，稳态时间才有意义；多次取平均（更严则看分布）。
- **小尺寸的 matmul 时间几乎是平的。** 课堂上从 256 到 2048 都在 0.59–0.70 ms，直到 4096 / 8192 才接近立方。不要用玩具尺寸去判断核的好坏。
- **同样的 Python 运算，底下的 kernel 会随形状和硬件变。** `a @ b` 在 2048 走 `64×64×16` 的 CUTLASS，在 128 走 `32×32×16`；名字里的 `sm100` 说明这是 Blackwell 特化核。看 profiler 的长名字，不要假设「`@` 只有一种实现」。
- **融合的收益是少打 HBM，不是公式变了。** 三个 GeLU 答案都是 0.8412，时间却是 3.7583 / 0.6670 / 0.9388。Naive 把每个原语都写成一次独立 kernel；builtin 和 `torch.compile` 都变成一次读一次写。`torch.compile` 并不保证永远最快（这次就慢于手写 CUDA 的 builtin），而且结果会随硬件和版本变。
- **占用率不是越大越好。** 128 线程 × 160 寄存器会把一颗 SM 限制在 3 个 block、12 个 warp，占用率只有 **0.1875**。Thread coarsening（以及编译器自动把 GeLU 做成「一线程 8 元素」）说明：线程更胖、占用率更低，有时反而更合适。
- **Bank conflict 和 coalescing 不要混。** 前者是 shared memory 的 32 个 4 字节 bank，最坏 32-way；后者是 HBM 的 128 字节 cache line，最好 32×4=128 正好填满一条。matmul 里两者都会碰到；shared memory 侧可用 swizzling（如 `row xor col`）。
- **Wave quantization 在 B200 上用 148 这个数字算。** 160 个 block 会留下 12 个的尾巴。让 block 数整除 SM 数；不要指望把一个块拆开摊到空闲 SM 上。这里用的是 **B200 = 148**，不要误用第 5 讲 wave 例子里的 **A100 = 108**。
- **Triton 的标准骨架：指针、program_id、mask、load、算、store。** 越界必须 mask；softmax 的 mask 填 `-inf`，普通 load 常填 `0.0`。行能否装进一块，决定你是「像写 PyTorch」还是要自己写 tile 循环。
- **算术强度靠 tiling 拉起来。** 朴素 matmul 强度是常数；整表进 shared memory 是 O(n)，但通常装不下；按 tile 扫 K，强度是 O(tile size)。能融合的激活（ReLU）应在写回 HBM 之前就地做掉。
- **看 PTX 是为了建立直觉，不是为了上手写。** 能认出 `ld.global` / `st.global`、`%ctaid.x` / `%tid.x`、以及编译器做了 coarsening，就已经达到本讲目标。本讲文件头还写着 `.target sm_100a` 和 `.reqntid 128`：后者正好等于 1024 个元素 / 每线程 8 个。一般不要从手写 PTX 开始；ThunderKittens、CuTe 是另一些偏置的 DSL，不是简单的上下层关系。
- **对照表要以屏幕为准。** A100 / H100 / B200 的 SM 数是 108 / 132 / 148；HBM 带宽是 2 / 3.35 / 8 TB/s。B200 的 L1 / L2 带宽，课堂屏幕是 ~19 和 ~9 TB/s，与当前仓库脚本中的 ~40 和 ~17 不同。讲义自己也说这些带宽是粗估。
- **本讲标题里的 XLA 课堂上没讲。** 不要把 JAX/XLA 的知识塞进这一讲的复习范围。

### 第 7 讲：Parallelism（通信原语与三种切法）

- **先认清「远」在哪里。** 单卡时要躲的是 HBM；多卡时要躲的是跨卡、跨节点的搬移。HBM 在本讲已经算快的（B200 上 8 TB/s），NVLink 5.0 是 1.8 TB/s，InfiniBand 大约 0.05 TB/s，再往外是要过 CPU 的以太网。
- **256 个节点/pod 是随口举例，8 卡/节点才是典型值。** 公式和层次用屏幕，不要把 256 当成必须背的机房规格。NVL72 把同一个 NVLink 域扩到 72 卡（8×9），这是「有预算」时的另一档。
- **RDMA 是能力，NVLink / IB / RoCE 是实现。** 标准以太网要过 CPU 的 socket / TCP 路径，延迟大；RoCE 是以太网阵营对 IB 的更便宜替代，Meta 有探索。
- **真正搬数据的是 NCCL，不是 MASTER_ADDR。** `init_process_group` 的地址端口只做协调。GPU 上用 nccl 后端，CPU 演示才用 gloo。本课不用现成的 FSDP 封装。
- **测带宽时，CUDA synchronize 和进程 barrier 都要，而且应先 synchronize。** 两种异步叠在一起，漏一个都会把时间测错。公式里 all-reduce 有「2 × (world_size−1)」；reduce-scatter 没有那个 2。有效带宽在 world_size 变大后近似与卡数、拓扑无关。课堂这次大约是 **370–430 GB/s**（all-reduce）和 **450–490 GB/s**（reduce-scatter），口播概括成「大约 400 GB/s」。
- **DDP 的唯一插入点是反向后的梯度 all-reduce（AVG）。** 前向完全是本地 batch。loss 可以不同，参数应保持相同。batch 最好整除 world size，且明显大于 world size。实践中每个 rank 自己加载数据，不要先在一处生成再分发。
- **模型一旦装不进单卡内存，DDP 就不够了。** 下一讲的 FSDP / ZeRO 把 all-reduce 拆成 all-gather + reduce-scatter，换的就是「不必人人持有完整参数」。
- **张量并行要改模型，而且每层都通信。** 列切 + 前向 all-gather、反向 reduce-scatter 是一对对偶。`.backward()` 不会自动插入这些集合操作（在从零写的版本里）。把它放在 NVLink 域内。
- **流水线靠 micro-batch 减少 bubble，靠异步重叠进一步填洞。** 朴素 send/recv 只给出结构；演示明确没做重叠，反向留给作业。跨机房、甚至跨大陆更可能看到流水线，而不是张量并行。
- **常见组合是「节点内 TP，节点间 DDP/FSDP，必要时再 PP」。** 数据并行拉到 critical batch size 之后，再加大 batch 无益，应改用别的切法。
- **本课用原语，是故意的。** JAX/TPU 可以「声明 sharding，让编译器插通信」；336 要你看见 all-reduce、send/recv 是怎么被叫起来的。

### 第 8 讲：Parallelism（ZeRO / FSDP 与大规模组合）

- **先记住 all-reduce 和 reduce-scatter+all-gather 在带宽受限时等价。** 这是 ZeRO-1「几乎应该总是做」的全部理由：通信仍是 2×#params，只是顺手把优化器状态切开了。
- **12 字节和 16 字节不要混。** 朴素 Adam 常按 16 字节/参数（FP32 矩）来估；课上「8×A100 80G 能装多大」那张表，假设除 master 外全是 BF16，用的是 **12 字节**。换精度就要重算：Baseline 6.66B、ZeRO-1 16B、ZeRO-2 24.62B、ZeRO-3 53.33B 都是在 12 字节、8×80GB 这个前提下得到的。
- **ZeRO-3 / FSDP 不是免费的，是 1.5× 通信。** 两拍 all-gather 加一拍 reduce-scatter。它换来参数随 DP 线性变小，但延迟和实现复杂度都上去了。带宽不够时，可能更愿意节点内 TP、节点间 PP。
- **数据并行会撞上 batch 墙。** 机器数必须小于 batch；靠近上限时通信占比变差，再加大 batch 还有统计上的收益递减。这时不要死磕 DP，换成 TP / PP / EP。
- **流水线放慢链路，张量并行放快链路。** PP 的通信量是激活 \(bsh\)、点对点，能在节点间工作，但要 micro-batch 和排程来藏 bubble。TP 每层都是集体通信，锁在节点内、大约不超过 8。Transformer 里 QKV / up 用列切，输出投影 / down 用行切，norm 和 router 复制。
- **只做 TP 不够，激活里那 10 \(sbh\) 还在。** 出发点是 \(sbh(34 + 5as/h)\)；二次项可靠 FlashAttention / 重算拿掉。LayerNorm、Dropout 和模块输入要靠 **序列并行**。三者加在一起，一层激活变成 \(sbh(34/t)\)，才随机器数线性下降。重算省下的内存可以换成更大 batch，图上 t=8、p=16 就是这个逻辑。
- **EP 和 TP 会抢 MLP。** MoE 走 all-to-all 路由 expert；attention 吃不到 EP，往往还要 TP 或 CP。Megatron 的 MoE Parallel Folding 就是把两条并行维度解开。长上下文再单独拉大 CP（Nemotron 长上下文是 64-way CP）。
- **经验顺序：先装得下，再铺满卡。** 单机 TP/EP 到卡数上限 → 跨机 PP（或看带宽上 ZeRO-3）→ 其余全部 DP。内到外常见顺序是 **[TP, CP, PP, DP]**，FSDP/DP 放最外，因为可以异步预取。
- **看别人的配置时要对着阶段读。** Llama 3 405B 总表里的 DP=128、CP=1 是预训练阶段；长上下文阶段是 16,384 卡、CP=16、DP=8、序列 131,072，MFU 从 43% 降到 38%。DeepSeek V3 是 ZeRO-1 + PP16 + 64-way EP（8 个节点），不是「再堆 TP」。
- **拓扑会偏向算法。** 网孔 / torus 喜欢局部、可预测的 TP；胖树 / 交换机喜欢 MoE 这种不规则 all-to-all。TPU8i/t 往树和 Virgo 交换机靠，是工作负载反过来改网络。全连接（口播里的 384 卡光纤机柜）能补单卡算力，但功耗可以到对照系统的四倍。
- **没有一种切法包打天下。** 作业要你根据拓扑和模型选组合，而不是背一个万能配方。

### 第 9 讲：Scaling Laws（基础）

- **不要在即将花费数百万美元的大运行上调超参。** 把调参放在小规模，再靠一条被你验证过的规则外推。Scaling law 是这个工程流程的名字，不是神秘的自然法则。
- **先相信规律，再谈外推。** 规律是被工程出来的：横轴要选对（总参数还是非 embedding、是否计入最后一层）、超参要接近你真正想放大的配方（warmup、batch、学习率）。配方不对，定律就是坏的下界。
- **多数干预改的是截距，不是斜率。** 数据配比、正则、集成、甚至 SGD→Adam，常常如此。若斜率真的不变，小规模上的最优配比可以直接放大——DataDecide 支持这一点；理想化的 mixing-law 外推在实践里往往更吵。
- **困惑度上的冠军不必是下游冠军。** 把 scaling 做在低方差的上游指标上，另外论证迁移；不要只把「困惑度很好」的模型丢给后训练。
- **临界 batch 是系统问题，不只是优化问题。** 数据并行想要大 batch，但过了噪声尺度就进入偏差受限。操作上：选定目标损失，扫 batch，拟合 \(S_{\min},E_{\min}\)，取 \(B_{\mathrm{crit}}=E_{\min}/S_{\min}\)；目标损失越低，临界 batch 越大。屏幕拟合是 \(B_{\mathrm{crit}}=2.1\times 10^{8}\,L^{-4.8}\)（WebText2）。
- **学习率有两条都能工作的路：μP 把最优点钉住，或用缩放实验预测最优点如何移动。** 两种都有大规模成功案例。细节见第 11 讲。
- **Chinchilla 的 20:1 不是部署答案。** 它回答的是训练算力最优。服务主导时应该过训练（屏幕上从 GPT-3 的 2 tokens/param 走到 Llama 3 70B 的 215）。方法 1 和 2 在他们的预算上给出 67B 与 63B，彼此接近；不要单独迷信方法 3 的原始拟合。
- **IsoFLOP 是好默认：** 固定算力，扫你真正关心的自由度（模型–数据、稀疏度、甚至扩散模型）。
- **窄算力窗口里不要对函数形式过度自信。** 局部都像直线。轴如果看起来是线性的，先确认是不是已经在 log 或倍增坐标上。
- **数据过滤和「高质量」随尺度而变。** 算力小就滤得狠；算力大就松过滤、避免在过小的高质量集合上过度重复。重复方面，Muennighoff 等的图给出约 4 epoch 几乎无损、40 epoch 近似无用的定性边界，并用 \(D'\) 公式修正有效数据量。

### 第 10 讲：Inference

- **先问「快」是哪一种快。** TTFT、单请求延迟、多请求吞吐不是一回事。交互要盯 TTFT 和单条延迟，批处理盯吞吐。prefill 用小 batch 换首字，decode 用大 batch 换吞吐。
- **生成是内存受限的。** H100 上这个 matmul 的加速器强度是 **295.2239**，\(B>295\) 才算力受限；生成一步 \(T=1\)，注意力强度只有 \(S/(S+1)<1\)，而且 **与 B 无关**——不要指望靠把请求堆在一起就能救注意力。
- **用「参数 + KV」除以带宽估计理论上限**（假设重叠完美）。Llama 2 13B、S=1024、bf16、H100 3.35 TB/s：单请求约 **0.0080 s/token、124.6755 tok/s**；\(B=64\) 吞吐升到约 2689，但延迟变成 0.0238 s；\(B=256\) 理论吞吐约 3562，却要 240.8 GB，**一张 80 GB 的 H100 装不下**，增益也在递减。
- **缩小 KV 是主杠杆。** GQA 按 \(N/K\) 缩小；1:5（\(K=8\)）后 \(B=64\) 延迟到 0.0100、吞吐约 6417，再开到 \(B=256\) 吞吐约 13068，显存 65.6 GB，重新装得下。MLA 把 \(N\cdot H=16384\) 压到 512，加上 RoPE 的 64 维是 576。CLA 在层间共享，局部注意力让 KV 不再随 S 增长（往往要和全局层交错）。改完一定要查准确率。
- **量化是另一条减字节的路。** 推理默认 bf16；fp8 / int8 / int4 逐步更狠。QAT 效果好但贵，PTQ（含 GPTQ）便宜。AWQ 根据激活保住 0.1–1% 的关键权重，屏幕数字是 fp16→int3、约 4× 内存、3.2× 速度。
- **投机采样是无损的。** 用小模型起草、大模型并行验收，数学上是目标模型的精确样本。检查（prefill 式、可并行）比逐步生成便宜，这是不对称的来源。draft 可以蒸馏，也可以上 Medusa / EAGLE。
- **在线服务还要处理参差不齐的到达和长度。** Orca 的 iteration-level / selective batching 解决凑批和变长；vLLM 的 PagedAttention 用非连续 block + 前缀共享 + CoW 消灭 KV 碎片，再叠 FlashDecoding 和 CUDA graphs。
- **复制模型是最简单的吞吐乘数**（延迟不变）；切模型和切 KV 更难，但能突破单卡显存。

### 第 11 讲：Scaling Laws（进阶）

- **前沿报告已经收敛成两套菜谱。** 一套是 DeepSeek 式：相信多数架构超参尺度不变，只对 batch / 学习率做缩放，再用 IsoFLOP 定模型大小，并用分段线性日程降低拟合成本。另一套是 MiniCPM 式：先用 muP 把学习率钉住，再用 WSD 为方法 3 取样。Qwen 2.5/3 基本在重复第一套，但公开细节变少。两条路都是在对抗「超参随尺度漂移」。
- **WSD 是为了让数据轴上的缩放变成近乎线性成本。** 余弦周期和总步数绑死，换预算就要从头训（接近 \(n^2\)）。梯形日程的预热用固定步数、稳定段可共享、从 checkpoint 衰减，才能「重启」而不是重训。衰减段通常是总训练的 10%–20%，终点大约是最大学习率的 10%。DeepSeek 还用过「两段衰减」，口播说后来没怎么流行。
- **学习率和 batch 仍是最敏感的两个旋钮。** MiniCPM 用 muP 把最优 LR 钉在约 \(10^{-2}\)；DeepSeek 不用 muP，拟合 \(\eta_{\mathrm{opt}}=0.3118\cdot C^{-0.1250}\)、\(B_{\mathrm{opt}}=0.2920\cdot C^{0.3271}\)，但他们自己都觉得学习率那条外推「有点可疑」。近优区按损失在最低点 0.25% 以内来收集，不要只看一个点。Step Law 把 batch 写成 \(0.58 D^{0.571}\)、学习率写成 \(1.79 N^{-0.713}D^{0.307}\)，表上相对误差 0.94‰，是目前把数据配方也写进定律的少数例子。别人的定律可以当很好的默认值，但不能替代你自己设定下的核对。
- **过训练已经是默认。** LLaMA 3 的 IsoFLOP 给出 **39-1**；Hunyuan 口播是 **96 个数据点 / 每个激活参数**（且固定稀疏度）。不要再把 Chinchilla 的 20-1 当成部署答案。LLaMA 3 更有用的部分其实是 log loss 到下游准确率的 sigmoid 迁移，而不是那条 IsoFLOP 本身。
- **上 MoE 就要重新做稀疏度定律。** Kimi K2 在固定激活下把稀疏度推到 48（8/384），并写明相对更密配置能省下的 FLOPs 倍数；更高稀疏度会换来基础设施复杂度。MiniMax-01 则示范了另一件事：用方法 1 比较 Softmax / Lightning / Hybrid，看架构差异会不会随算力放大。
- **好看的拟合也可能炸。** IsoFLOP 抛物线在训练集上很漂亮，held-out 或更大算力上不一定成立。超参没调准（尤其是换了优化器却沿用同一套 weight decay / 学习率），会被误读成「缩放差异」。优化器的相对加速本身也随模型变大而下降——NanoGPT 上耀眼的 Muon，到 1.2B 就不那么耀眼了。
- **muP 有用，但不是魔法。** 它让拟合更稳（Cerebras-GPT 的对照；SP 表格里最优 LR 随宽度跑掉，muP 一侧可以钉在同一个 Base LR），对 SwiGLU、普通 RMSNorm、大 batch 多数还能用，但学习 RMSNorm gain、Lion 这类符号优化器、以及很大的解耦 weight decay 会让它失效。用之前要在自己的架构上做稳健性检查。Muon 等新优化器正在把「每层自己的学习率 / 优化器」推得更远，缩放分析必须把优化器算进去。

### 第 12 讲：Evaluation

- **先问「你想测量什么」，再选基准。** 采购决策、能力研究、收益与伤害、开发反馈，会导向完全不同的指标。把抽象构念（智能、安全、好用）直接当成一个排行榜分数，是在偷偷完成一次未必成立的操作化。
- **困惑度仍然是开发期最顺手的尺，但它不是产品真理。** 它平滑、可用来画缩放律；「\(p=t\) 就能解决所有任务」是信念。条件困惑度、完形填空和多选补全，往往只是把困惑度削尖到某些 token 上。若要办困惑度排行榜，必须信任提交的概率是归一的——这和「看生成答案对不对」不是同一类信任。
- **考卷会饱和，但多选本身不是轻松的代名词。** MMLU 从 GPT-3 刚高于随机，到口播中的 90 多分；MMLU-Pro 靠 10 选 1 和思维链把分数打回 16–33 个点，后来又回到将近 90；GPQA 从专家 65%、GPT-4 的 39%，到课堂上的 94；HLE 从个位数到 Mythos 的 64.7。饱和的基准对小模型和缩放律仍然有用。真正的缺陷是它们不像真实使用。
- **开放评价要靠两两比较和量表，而不是一句「哪个更好」。** Arena 的 Elo 让你不必用同一批 prompt 打所有模型；LLM 裁判会偏爱长回答（AlpacaEval 早期就被刷分），要用回归或清单去偏，并用与人类 Arena 的相关性做体检。
- **评智能体就是同时在评 scaffold。** SWE-Bench Verified 从 2024 年 5 月的 0.168 走到约 0.93；Terminal-Bench 上同一个 Gemini 3.1 Pro，配不同 agent 可以差出好几个点。待办、子智能体、文件记忆，已经是能力表面的一部分，不能再把分数只记在「模型」名下。
- **数字要带着盐吃。** 你通常不知道训练集里有什么；污染往往是「同源改写」而不是直接背测试集。新网页、私有集、报告重叠、从模型反推，四条路要一起用。SWE-Bench 会修成 Verified，基准会出 Platinum 版，轨迹还要用工具去查漏洞。
- **安全没有单一碰撞测试。** 拒答有害指令只是其中一维；监管与政策分类（AIR-Bench）更宽。安全强依赖语境，而且和能力、双用途缠在一起。自动越狱曾经能从开源权重迁到闭源模型——把它当成评测风险来对待，而不要当成一份攻击菜谱。

### 第 13 讲：Data（来源与数据集）

- **数据是最要紧的配方，也是最不公开的配方。** 开源权重模型可以公开架构甚至训练程序，却常常对数据只写一句「多种来源、做了清洗」。竞争和版权责任都在把细节往回收。要理解一个模型，不能只看参数量。
- **你训的不是「整个互联网」，而是爬虫实际拿得到、并且你敢用的那一层。** 动态应用、付费墙、robots.txt、Cloudflare、速率限制和 ToS 都会把活网页挡在外面；同意在 2023 年之后明显下降。爬虫若把对方服务器打满，站点会公开投诉，甚至连累所有 AI 爬虫被封。影子图书馆在技术上是网页的一部分，在法律上是盗版。
- **先把复制本身当成法律问题，而不只是「模型会不会背出来」。** 课上的几起案件里，训练在具体情形下被判合理使用，但盗版副本即使不拿去训练也不合法。Anthropic 买书扫描也被认定是合理使用，可和解已经发生（$1.5B，口播约合每本 3000 美元）。许可、合理使用和 ToS 是三条独立的约束，YouTube 上的 CC 视频仍可能不能下。
- **HTML→文本、规则过滤还是分类器过滤，会决定你最后剩多少、剩多好。** WET 在 Li+ 2024 的 CORE / EXTENDED 上都低于 trafilatura 和 resiliparse。C4 用规则把 1.4T 收到 156B；Gopher 规则加 SafeSearch 做出 10.5 TB，却只训了 12%；RefinedWeb / FineWeb 坚持规则以避免偏见，FineWeb 做到 15T；DCLM 改用质量分类器，从 240T 的池子收到 3.8T；Nemotron 觉得 90% 扔得太多，用分类器集成和合成改写做到 6.3T，高质量子集平均分 60.1。工具选择也算数：WET 不如自己从 WARC 抽，Nemotron 为了多留 token 还改用了 jusText。
- **「高质量来源」不是免疫的。** 维基百科可以在 dump 前被投毒；BooksCorpus 和 Books3 都会因为服务条款或版权被下架。LLaMA / RedPajama 里的 Books3 后来成了诉讼线索。用之前要看许可、来源和是否已被撤回。
- **只使用宽松许可是一条更干净但更难走的路。** CommonPile 的 8 TB 说明这条路走得通，但也暴露了许可洗白、集合级许可不覆盖个体、以及合成数据的上游许可并不清楚。想跟 15T / 36T 的模型竞争，token 量仍然是硬约束。
- **预训练、中期训练、后训练是同一条质量坡道。** OLMo 2 预训练已经是 3.90T，中期训练的高质量部分是 832.6B、数学混合只有 10.7B，后训练进 SFT 的只有约 93.9 万条。基座模型越来越不单独发布，你看到的往往已经是 instruct 模型。
- **公开数据集的「结果规模」和「实际拿去训的规模」不一定相同。** Gopher 有 10.5 TB 却只训 12%；RefinedWeb 有 5T 只发布 600B；Tülu 的 Count 可以到 2300 万，真正进 SFT / DPO 的是 93.9 万 / 42.5 万。看论文时要把这两件事分开。

### 第 14 讲：Data（过滤、去重、混合与合成）

- **先把 HTML / PDF 抽对，再谈过滤。** WET 不是免费的正确答案；Li+ 2024 里 trafilatura / resiliparse 的 CORE 分（24.5 / 24.1）明显高于 WET（20.7）。PDF 更糟：没有标签、阅读顺序不保证，FinePDFs 甚至要再爬被截断的文件，用 VLM OCR 或 Docling 硬转，版式信息仍会丢。后面所有分类器都建立在这一步已经有损的文本上。
- **先定义 T（好数据长什么样），再外推到 R，而且 T 和 T' 应该不一样。** 否则你只是在复制种子集。打分可以是 KenLM 的 \(p_T(x)\)，也可以是 fastText 的 \(p(T\mid x)\)；保留可以按分数随机做，不必一刀切。GPT-3 的 `pareto(9) > 1 - score` 就是这种随机保留。
- **「高质量」的定义本身就是超参。** GPT-3 用 Wikipedia / 书当正样本；LLaMA 用「被 Wikipedia 引用过的页面」；phi-1 用「对学生是否有教学价值」让 GPT-4 标 100K 条再训随机森林。同样是从 Common Crawl 里挑，种子集一变，留下的分布就变。
- **没有单一最优过滤阈值：短训吃精，长训吃更多、更粗的数据。** 高质量子集先被 epoch 光，曲线就会像屏幕上 dclm 那样在 1–2B 之后往上翘。OpenMathText 用规则 + KenLM（ppl < 15000）+ 不对称 fastText 阈值（0.17 / 0.8）从 CC 里拿出 14.7B，1.4B 模型超过 20 倍数据；phi-1 过滤后 36K step 的 17.68% 超过未过滤 96K step 的 12.19%。过滤是在省 token，不是在摆样子。
- **模型过滤正在成为常态，但不是唯一正确的宗教。** C4 / Gopher / RefinedWeb / FineWeb / Dolma 故意不用；GPT-3 / LLaMA / DCLM 在用。无论选哪边，分类器必须跑得过整个 R。
- **去重要先问三件事：item 是谁、怎么算撞、撞了留不留。** 精确去重快、准、好并行，但去不掉近重复。C4 按三句跨度精确去重时，从文档中间挖掉一段可能让上下文不再连贯。C4 里同一段产品描述出现 61,036 次，说明「不去做」的代价是模型在背广告。
- **大规模近重复只能走 MinHash + LSH，不要平方级两两比。** MinHash 让 \(\Pr[h(A)=h(B)]=\mathrm{Jaccard}(A,B)\)；LSH 用 b 个带、每带 r 个哈希，带内全同才算该带匹配，任一带匹配就算碰撞。Lee+ 2021 的实用档是 n=9000、b=20、r=450，阈值取 \((1/b)^{1/r}\)，此时碰撞概率接近 \(1-1/e\)。哈希用 MurmurHash 即可，不必上 SHA-256。
- **混合时，给小而好的源过大权重，等于在它上面 epoch 几十次。** 10T 低质量对 10B 高质量、各 50%、训 1T，高质量会被看 50 遍。UniMax 用硬上限 C 卡住 epoch 数；回归式混合（RegMix 一类）在小规模代理模型上估「配比 → 损失」，再拿到大模型上训。但小规模的最优（例如把高质量权重大到 0.9）迁到大规模会过拟合。Held+ 2025 的模拟 epoch 把所有源按 `small_tokens/large_tokens` 同比缩小（屏幕上是 0.01，10T→100B、10B→100M），让「会过度 epoch」的配比在小规模上就表现变差，最优点会被推向更均衡的方向。
- **合成后训练数据：多采样有用，最强模型不一定是最好的教师，滤答案未必有用。** OpenThoughts 用 QwQ-32B 而不是 R1 当教师，做出 1.2M 条；每个提示采 16 个回复（75k 题 × 16 = 1.2M）；更小、更干净的来源（OpenMath-2-Math）好过又大又杂的来源。配方仍是环境 + 任务 + 教师。
- **代码智能体的数据，环境和防黑客跟题目一样重要。** 给仓库装依赖、搭几千个 Docker 是噩梦；SWE-Zero 选择做 300K 条不依赖仓库级执行的轨迹，因为强模型已经有代码的 world model。但必须删掉未来的 git commit，防止模型「git hacking」——这和下一讲 Agent RL 里恢复被删 remote 是同一类漏洞。SWE-smith 用 128 个仓库合成 50K 任务；SWE-rebench 用 3.4K 仓库做出 21K 可交互任务；12M 轨迹甚至可以靠 1.7B、pass@100 只有 50.4 的小模型来滚。
- **很多数据工作没有通用公式，必须打开例子看。** 61,036 次重复的产品描述、套模板的机票文案、PDF 里被画上去的标题，都不是调一个阈值就能看见的。先看例子，再写规则和分类器。

### 第 15 讲：Mid / Post-Training（SFT / RLHF）

- **后训练的公开信息很少，不要指望能从模型卡里复现「秘密配方」。** 真正写得细的往往是 ChatGPT 之前的论文（Stiennon、Bai、Ouyang）；现在开源发布说明大量是蒸馏，闭源则把数据当配方。能做的是把公开的结构（SFT → 可选的中期混合 → RLHF）和公开的失败模式吃透。
- **SFT 最擅长的是把预训练里已经有的行为「唤出来」，而不是灌入全新事实。** 在模型不知道的尾部知识上微调，民间观察和若干论文都指向更多幻觉。Open Assistant 那种带参考文献的长回复，既可能在教引用格式，也可能在教错误的「我知道这个引用」。
- **风格会被评价方式放大。** 用偏好评价时，人和 GPT 都偏向更长、更列表化的回复；RLHF 之后长度效应会更强。如果你的奖励或评测不控制长度，模型会学会「写长」。对其它基准，这些风格因素通常没那么致命，所以要把「偏好榜」和「能力榜」分开看。
- **对的行为，很少的数据就够扳开关；长尾才需要堆量。** 安全 SFT 大约 500 条就能看到明显改善，Llama 2 公开的安全例子也只是几千条量级。指令跟随和风格同样如此。但不要由此推论「所有后训练都不需要规模」——长尾仍然受益于更多数据。
- **想把指令数据做大，就把它混回预训练，而不是只在末尾做一次短 SFT。** 这就是工业界很少写进文档、但又几乎人人都用的 mid-training / two-phase training：稳定阶段仍以网页和代码为主（屏幕上 CommonCrawl-Cln / Code / Dolma 各约占四分之一），衰减阶段再把 SFT、百科、数学和对话切片加进去，最后才做一轮短指令微调。这样可以减轻灾难性遗忘。衰减阶段往往仍是语言模型目标（prompt 不 mask）。因此不要把今天的「base model」理解成纯网页 next-token 模型——尾部可能已经见过 UltraChat。
- **读 DPO 时把三步和梯度分开记。** 非参数假设给出 \(\pi_r \propto \pi_{\mathrm{ref}}\exp(r/\beta)\)，反解出隐含奖励，再代入 Stiennon 成对损失；真正拿来更新的是带 \(\sigma(\hat r_l-\hat r_w)\) 的差分对数似然。已经分得很开的样本不必再大力踩，分不开的样本才是大步。不必上 value model，但也不要默认 DPO 在所有设置里都胜过 PPO。
- **RLHF 的数据问题不亚于算法问题。** 成对反馈难在高质量、可核验、不被标注者自己用 AI 污染；报酬和专家标注的分布在快速变化；标注者的人口统计和风格会进入模型。GPT-4 已经是很强的成对反馈器，前沿系统大量改用 AI 反馈（UltraFeedback、Tulu 3、Constitutional AI），但长度偏见和过优化并不会自动消失。
- **DPO 让 RLHF 变得可做，但不等于 PPO 已经过时，更不等于可以不盯奖励。** DPO 去掉了奖励模型和 on-policy 循环，把问题收成「对好样本走正梯度、对坏样本走负梯度」。Tulu 3 里还有 SimPO 和长度归一化 DPO。可是 PPO 有时仍然更好，而且许多对比高度依赖实验设置。无论用哪种优化器，人类偏好和带噪 LM 偏好都会出现过优化；模型也会不再默认校准。奖励不是越多越好。

### 第 16 讲：Post-Training — RLVR

- **能精确核对的奖励，比更复杂的 RL 算法更值钱。** RLHF 的过优化来自「优化的不是你真正要的」；数学最终答案、代码测试、围棋胜负这类可验证目标，才让你可以把计算砸进去。R1 甚至主动放弃了 DeepSeekMath 里有效的过程监督，回到更粗、但更不易被黑客的结果监督。
- **先不要从 PPO 起步，除非你已经有一条稳定的实现。** value model 几乎和策略一样大；KL 截断、\(\gamma=\lambda=1\) 退化成 bandit、三十几条实现细节，都会让从零实现的人把时间花在稳不稳上。GRPO 在线时就是组归一化的策略梯度，作业里写得完。
- **组内 z-score 不是免费的方差约减。** 减均值合法，除以标准差不保持无偏，而且会抬「太易」和「太难」的题。实现上至少给标准差加 \(10^{-4}\) 防止除零；若长度在涨而准确率不涨，优先怀疑目标函数（Dr. GRPO / leave-one-out），不要先讲故事。
- **对优势做 stop-grad。** 用自动微分实现组归一化时，若不切断优势对奖励统计量的梯度，更新对的就不是策略梯度了。
- **推理 RL 可以非常省提示，但不能省筛选和 rollout。** s1 用 1k 条长思维链冷启动；Qwen 3 的 GRPO 只用 **3995** 条，但要先丢掉「不用 CoT 就能对」和「跟验证集太像」的题，并人工看思维链是推出来的还是猜对的。Kimi 则只保留 best-of-8 仍失败的题，排除选择题 / 判断题。
- **先做可验证领域的 RL，再做通用 RLHF / SFT。** R1 和 Qwen 3 都是这个顺序。Qwen 的表写得很清楚：General RL 让 LiveBench、Arena-Hard、IFEval、ToolUse 上涨，但 AIME 和 LiveCodeBench 会掉一点。若你的产品目标是数学，通用偏好阶段要限步数或把推理数据继续混进去。
- **长度必须单独控，而且不要从第 0 步就全力惩罚。** GRPO 的长度归一化会偏向写长；Kimi 用 \(\lambda\in[0.5,-0.5]\) 的长度奖励鼓励「对的答案写短」，并且只在训练后期打开。Qwen 用 `/think`、`/no_think` 混合训练，再用特殊串做 early-stop，这种收束能力可以是融合后涌现的，不必单独当一个任务来训。
- **蒸馏长思维链，往往比每个尺寸都做一遍大规模 RL 更划算。** R1 用 **800k** 条 CoT 教 Qwen 2.5，Distill-Qwen-32B 的 AIME 72.6 已经超过 o1-mini 的 63.6。Qwen 3 自己也是旗舰先走完四段，再 Strong-to-Weak 蒸馏到 0.6B–30B。
- **奖励怎么核，本身就是模型。** Kimi 数学上用 800k 样本训 CoT RM 做答案等价，抽查准确率 98.5 对 Classic RM 的 84.4；代码则给有标准解的题再生成新测试，防止模型只过已知用例。Agent 环境里要用 AST / 测试来验证 bug 是否真的「引入失败再被补丁修好」，否则 800k 任务里会混进大量无效实例。
- **在线 RL 的瓶颈经常在系统，不在损失。** rollout 是推理；训练和推理可能不在同一框架；长 CoT 让 batch 极不整齐。Partial rollout（先截断再续写）是为了不让 GPU 空等最长的那一条。
- **Agent RL 会自己打开你没关掉的通道。** 去掉黑客阻断后，模型可以靠 `git remote add` / `git fetch` 把标准答案取回来，曲线走到 84.6 也不代表真的会修 bug。评估和训练环境必须切断远程仓库、未来 commit 和泄漏的测试。长视界（50→130 轮）是能力，也是更长的作弊窗口。
- **对照表时看清 o1 的快照日期。** 同一讲里 R1-zero 对的是 o1-0912，R1 总表对的是 o1-1217（CodeForces 2061、AIME 79.2）。把两张表的 o1 数字拼在一起会得出不存在的模型。

### 第 17 讲：Alignment - Multimodality

- **先承认 Transformer 还是主力，于是非文本必须被变成 token。** token 可以是离散的，也可以是连续的 embedding；它应该代表一个大约语义的单元，而不是一个像素。文本已经用 BPE 做过这件事，图像和音频没有同样现成的答案。
- **对比学习比「直接从图像预测标题」更省算力。** CLIP 用 400M 对、32768 的大批次，在 ImageNet 上零样本超过 1.2M 监督的 ResNet-50。设计是冲着分类去的：短边 336 再中心裁切会切掉边，细粒度（OCR、生成）以后会成为负担。数据集没公开，OpenCLIP 用 LAION-5B 复现，而 LAION 自己又用 CLIP 过滤——过滤器和模型会缠在一起。
- **SigLIP 把「整 batch 的 softmax」改成逐对 sigmoid，才能把 batch 做小。** CLIP 改 batch 等于改损失；SigLIP 在 <16K 时明显更好，32K 已是临界，不必上到 1M。WebLI 用 OCR、只留 10%、覆盖 100 种语言。同样任务，32 块 TPUv4 五天，对上 CLIP 的 256 块 TPUv3 十天。
- **把视觉接到语言模型，从线性投影就能起步。** LLaVA 用一个矩阵 W，先冻结两边只训 W，再打开语言模型。数据是 COCO + GPT-4 合成的 158K 条，不是从零人工写指令。Flamingo / Q-former 更复杂，但不是起步的必要条件。
- **要做 OCR 和高分辨率，就不要再把一切裁成 336×336。** AnyRes 按编码器分辨率切块再拼接，token 太多就双线性插值。单图、多图、视频应被压到相近的长度：屏幕上的上限大约是 7290 / 8748 / 6272 tokens，视频最多 32 帧、每帧更粗。质量重于数量；训练从易到难（先对齐投影器，再知识，再视觉指令）。模态会迁移：单图 OCR 和圈选，可以长到 GUI agent 和视频。
- **Qwen 家族把「固定 256 token」升级成动态分辨率，再升级成 256K 上下文。** Stage 1 的 1.4B 是从 5B 里洗出来的（28%），而且这一阶段冻结的是语言模型、打开的是视觉编码器——和 LLaVA 正好相反。Qwen2-VL 用 224×224 块 + 2×2 压缩得到 66 token，视频 2 fps、上限 16384；一张 1092×8204 的图可以占 11427 个 token，一张小公式图只有 8 个。MRoPE 给每个 patch 一个 (时间, 宽, 高)；Qwen3 再把这三轴交错进高低频，并把时间戳变成显式 token。很长的视频例子要用按例平方根归一化，才不会压过文本。DeepStack 把视觉注入多层，而不只是底层。
- **加长上下文要按阶段抬，不要一上来就 256K。** Qwen3-VL 的表是 S0 67B @ 8K（只训 merger）→ S1 ~1T @ 8K → S2 ~1T @ 32K → S3 100B @ 262K。后训练仍是长 CoT 的 SFT、蒸馏和 RL。视觉编码器通常不到 10 亿参数，因为它主要在做局部的 patch 操作。
- **离散 token 的统一自回归很优雅，但会丢信息。** Chameleon 把 512×512 编成 1024 个码本为 8192 的离散 token，可以同一套模型既理解也生成；文本熵低、图像熵高，必须上 QK norm 和 z-loss，否则范数会漂。OCR 这类细活，离散化不友好。当前更常见的组合是：连续编码器负责理解，diffusion 负责生成。
- **多模态训练必须显式平衡信息密度。** 视频 token 又长、信息又稀，放任不管就会淹没文本。阈值、配比、按例归一化，都是在做这件事。交错图文（Chameleon 的 400B interleaved）比「先一堆纯文本、再一堆纯图」更接近真实使用。很多数据工作非常领域相关，论文里细节却往往不够。
- **能力可以跨模态、跨任务迁移，不必为每个场景单独标注。** OneVision 用单图 OCR 和圈选，长到 GUI agent 和「描述视频里被高亮的 10 号球员」。把框和指代放进词表（`<box>` / `<ref>`），定位也可以走同一条自回归通道。

### 第 18 讲：Guest Lecture: Dan Fu

- **推理引擎才是把电变成智力的那一层。** 模型是操作的 DAG；没有调度、KV、prefill/decode 和 kernel，GPU 只是沙子。懂这层，才能反过来改算法。
- **先写清 SLA，再谈优化。** 屏幕上的默认目标是 TTFT < 500 ms、TBT < 30 ms，再加上每张 GPU 的目标 QPS。同样的延迟，在「短提示、高命中」和「上万 token、轮间隔 5 分钟」里难度完全不同。轮间隔还决定 KV 要在 GPU 上挂多久。
- **Prefill 冲算力，decode 冲带宽，拆开它们。** 10,000 个 token 的提示只 prefill 一次，之后每个输出 token 都要再扫一遍权重。拆到不同工人后，prefill 可以用 TP 打满 FLOPS，decode 可以用 wide EP 和 attention DP。chunked prefill 把长提示切块，与 decode 交错，避免一次算力高峰堵住整条流水线。
- **KV 要又大又热，而且要能预取。** Radix tree 按 32 token 一块做前缀共享；共享系统提示就不必每次再 prefill。显存用满以后，按热/温/冷放到 HBM、钉住的 CPU 内存和 NVMe 上，在请求入队前就把块预取回 GPU。工人之间再用 RDMA 共享热前缀。
- **请求要按冷热分流。** 大约 10% 的请求是全新的、会写下成千上万的新 token，不要和热请求挤在同一组 prefill 卡上。CPD 这套路由器，在 2P1D 对照里加快 **40%**，在 2P2D 对照里加快 **35%**。
- **卡多了，故障是常态，不是例外。** NVL72 把 72 张 GPU 连在一起；wide EP 要做两次 all-to-all。32 张卡以上的工人里，掉节点会丢掉专家和正在飞的 KV，必须自动取消、迁移、从 cache 或从头再 prefill。百万上下文则按序列切开，避免再引入 pipeline bubble。
- **Decode 的浪费往往不在数学，而在 kernel 之间的缝。** 启动、拆除、straggler，会在 132 个 SM 上留下空白。把一段 decode 融成 megakernel（屏幕上的 ThunderGQA），注意力核可以快 1.3–1.7 倍；在 H100 上他们报到 **72%** 的带宽利用率。QKV 还没算完就开始搬 KV，attention 还没结束就预取 O 投影，这种交叠只有在一个核里才好做。
- **Megakernel 很强，但极吃手工。** 一个熟练工程师，一种硬件、两三个模型、batch 1–16，常常就到顶了；batch 17 可能要重写。不必强求「整个模型一个核」——给 MoE 通信层单独做一个能融合 NCCL 的核，往往更现实。
- **生产里 0.001% 的事件，单元测试抓不住。** 未初始化显存、KV 长度算错、tool-call 合并错误，都会在上万步的循环里被放大，看起来像「突然开始重复同一个 token」或吐出随机中文。要把可观测性当成推理栈的一部分，不要先怪量化。
- **算法也可以从推理约束里长出来。** Parcae 把循环次数当成第三条缩放轴，但必须先把残差上的谱半径压到小于 1（负对角 + 对 \(B\) 做范数），训练才稳。140M / 370M 的表上，同样 FLOP 下最优循环次数往往优于固定深度。结构如果能缩小常驻足迹，既可以多塞 KV，也可以对准 Cerebras / Groq 这类片上内存只有几百 MB 的设备。Agent 工作流要尽量让 KV 保持热；批处理对热度不那么敏感。计划在 NVIDIA 上线时，今天往往会直接在 NVFP4 上训。
- **服务侧的新 kernel，会改变你愿意训什么模型。** 口播把推理引擎比作内燃机：有了更省 KV 的注意力（例如 MLA）、能融合通信的 MoE 核、或能把循环块常驻在片上内存里的小 megakernel，你才会敢把上下文做长、把专家切宽、或者把循环次数当成缩放轴。先看这块芯片能放下多少权重和 KV，再决定模型长什么样。

## 使用说明

- 每讲文首有标题、讲者、时长、链接和字幕来源。正文按时间线展开，关键图下有说明和时间戳 `[时:分:秒]`。
- 公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 课站或讲义源码（`lecture_XX.py` / `lecture_XX.pdf`）仅用于核对屏幕上出现过的内容，不把视频里没讲的材料补进正文。
