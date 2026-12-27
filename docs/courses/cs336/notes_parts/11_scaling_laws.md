# 第 11 讲：Scaling Laws（进阶篇：从 MiniCPM、DeepSeek 到 muP 与 Muon）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和论文图表已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/11/` 下，正文用相对路径 `../slides/11/文件名.jpg`。本讲是讲台加投影录屏，正文只嵌入干净的幻灯片。不要把 245 张 unique 抽帧全部塞进正文。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 11: Scaling Laws**（标题里 Scaling 前有一个多余空格） |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 17 分 03 秒**（Invidious `lengthSeconds=4623`；任务/课程介绍里常写成 1:17:04） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 19 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=vTfEyOyzV9E |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_11.pdf`（59 页）。笔记只写视频里真正讲到或屏幕上出现的内容，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。官方最后一条 cue 约在 `t=4615`。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕标题有一处拼写：*Techique 1*（Technique）。Newton–Schulz 在算法框里写成 **NewtonSchulz5**，同一页底部说明写成 *NewtonSchultz*。口播里的 “sparsity city” 是 sparsity；Hestness 被说成 “Hestnes”；Gemma 有一处被说成 “Jemma”。
- DeepSeek 自己的拟合页写 \(\eta_{\mathrm{opt}}=0.3118\cdot C^{-0.1250}\)；后面 StepFun 对照表把同一条写成 \(0.3188 C^{-0.1250}\)。两处都以各自屏幕为准，并在文中标明差异。

## 1. 这一讲要回答什么：Chinchilla 之后，前沿是怎么「速通」的

第 9 讲把经典 scaling law（Kaplan、Chinchilla、临界 batch、muP 的存在）讲完了，大致停在 2022 年。这一讲是「进阶抓包」：打开一份现代开源模型的技术报告，里面的缩放和超参选择到底长什么样？你若想从 Chinchilla「速通」到最近还公开了缩放细节的 **Kimi K2**，要关心和担心什么？

屏幕上的动机有三条：

- Chinchilla 那套做法在后来的模型里是否真的好用？
- 拟合这些定律时能不能少花算力？
- 要不要选更容易放大的架构 / 参数化（尤其是 muP）？

![今天的动机：最佳实践、省算力、以及为缩放而选的参数化](../slides/11/11-00-01-18.webp)

**图：`11-00-01-18.jpg`（00:01:18）。** 三条问题按屏幕原文记。口播补充：近年详细的缩放报告变少，多数来自中国开源社区。

他特别挑了两篇「不一定最新、但细节密度刚好、而且对关键问题走了相反路线」的报告做主线：**MiniCPM（2024，清华）** 和 **DeepSeek**。即使到 2026 年，他认为 CPM 当时做的许多选择仍然有信息量——后来的报告往往默认你会这些步骤，反而不再写细。

同时要先记住一个贯穿后半讲的事实：初始化、优化器、学习率和 batch，都会随尺度变敏感。屏幕把这一页放在开头：不同宽度的损失–学习率曲线会平移；同一张图的下半还对比了 **Muon / AdamW / NAdamW / SOAP** 在 1.2B 与 300M 上、按 Chinchilla 倍数拉长数据时的损失。后面会回到优化器，但结论先埋在这里——小规模上很大的优化器优势，放大以后不一定还在。

![初始化、优化器和学习率 / batch 都对尺度敏感](../slides/11/11-00-02-15.webp)

**图：`11-00-02-15.jpg`（00:02:15）。** 上半是不同 \(N\)（59M 到 1B）的学习率扫描；下半是 C4/EN 上 AdamW 与 Muon 等对照。图例里的模型规模按屏幕。

## 2. MiniCPM：用 muP 把学习率钉住，用 WSD 把 Chinchilla 拟合变便宜

MiniCPM 是清华组 2024 年的小而强语言模型，论文标题 *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*。屏幕评价：仔细、大量的缩放计算，加上 muP 来稳定并简化放大；即使在 2024 年也称不上 SOTA，但缩放课很多。口播补充：它发布时基本是 1–2B 档的最强之一，现在同档的 Gemma 等已经更强，但方法仍然值得读。

![MiniCPM：2024 年清华组的小模型缩放案例](../slides/11/11-00-03-48.webp)

**图：`11-00-03-48.jpg`（00:03:48）。** 屏幕写 *Careful, extensive scaling computations + muP to stabilize and simplify scaling*。

1.2B / 2.4B 的模型在多项中文和代码 / 数学基准上能打过大多数当时的 2B、并接近许多 7B。屏幕给了一张完整对照表，加粗的是该列较优的数。按屏幕摘几行（全部小数以图为准，不要用 OCR 猜小数点）：

| Model | C-Eval | CMMLU | MMLU | HumanEval | MBPP | GSM8K | MATH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mistral-7B | 46.12 | 42.96 | 62.69 | 27.44 | 45.20 | 33.13 | 5.00 |
| Gemma-7B | 42.57 | 44.20 | 60.83 | 38.41 | 50.12 | 47.31 | 6.18 |
| Phi-2 (2B) | 23.37 | 24.18 | 52.66 | 47.56 | **55.04** | **57.16** | 3.50 |
| MiniCPM-1.2B | 49.14 | 46.81 | 49.63 | 44.51 | 32.75 | 31.77 | 10.60 |
| MiniCPM-2.4B | 51.13 | **51.07** | **53.46** | **50.00** | 47.31 | 53.83 | **10.24** |

Qwen1.5-1.8B 的 C-Eval 是 **55.00**（该列加粗）。完整表看下图，不要只记这两行。

![MiniCPM-1.2B / 2.4B 与当时 2B–7B 的对照表](../slides/11/11-00-05-00.webp)

**图：`11-00-05-00.jpg`（00:05:00）。** 标题写 *These models beat most out 2Bs and match many modern 7B models.* 数字全部按屏幕，加粗是原表就有的。

### 2.1 Technique 1（屏幕写成 Techique）：muP 配方

屏幕给出一组具体超参：

**Scale_emb = 12，scale_depth = 1.4，init_std = 0.1，lr = 0.01**

以及 Table 7 的操作清单：

| Name | Specific Operation |
| --- | --- |
| Embedding Output Scaling | 把 embedding 输出乘以 `scale_emb` |
| Residual Connection Scaling | 每一层残差增量乘以 `scale_depth / √num_layers` |
| Initialization of Tensors | 二维张量的初始化标准差设为 `init_std / √(d_m / d_base)`，其余参数初始化为 0.1 |
| Learning Rate Scaling of Tensors | 二维张量的学习率调成其它部分（或整体学习率）的 `1/(d_m / d_base)` |
| LM Head Scaling | 输出 logits 乘以 `1/(d_m / d_base)` |

口播概括：缩放 embedding 输出；残差按层数的平方根来缩放；二维张量的初始化和学习率按宽度比缩放。目的是让最优学习率不再随模型大小跑掉——「不是要暴力扫几百个 1.5B，而是希望第一次就把超参调对」。

![MiniCPM 的 muP 操作表和四个具体数字](../slides/11/11-00-06-30.webp)

**图：`11-00-06-30.jpg`（00:06:30）。** 标题拼写是 *Techique 1*。四个常量和表格全部按屏幕。

他们在不同模型宽度上扫学习率：除了最小的那条略有偏移，最低点几乎都落在 **\(10^{-2}\)** 附近。口播说「非常干净」，这是 muP 的一次成功案例——如果你能得到这样的图，就不必再为每个规模重调学习率。其它模型也会用 muP，但这不是唯一的路。

![muP 之后，最优学习率几乎不再随宽度移动](../slides/11/11-00-07-48.webp)

**图：`11-00-07-48.jpg`（00:07:48）。** 图注 *After applying for the Tensor Program, the learning rate shift becomes minimal.* 图例里能看到约 0.04B 等宽度。

### 2.2 最优 batch：随数据和最终损失一起变

他们在三个模型规模（**9M、30M、170M**）上，把数据量、batch 和损失画在一起：竖列是固定 batch 的一条训练曲线，红线试图标出每个数据量下的最低损失点，也就是该「模型规模 × 数据量」组合的最优 batch。

![三个规模上，最优 batch 随数据量和损失变化](../slides/11/11-00-08-35.webp)

**图：`11-00-08-35.jpg`（00:08:35）。** 屏幕说明：*Vertical columns of points represent a single training curve (fixed batch)*；红线是每个 y（数据量）上的最优 batch。

再按 Kaplan 2020 的方式，把最优 batch 对最终损失作图，得到相当干净的趋势：**损失越低，最优 batch 按多项式变大**。学习率和 batch 的缩放，会在后面的报告里反复出现，是他认为最要紧、也最敏感的两个量。

![最优 batch 对最终损失：随损失下降而多项式增大](../slides/11/11-00-09-45.webp)

**图：`11-00-09-45.jpg`（00:09:45）。** 屏幕原文：*Fairly clean trend - polynomially increase the batch size as loss decreases.*

### 2.3 WSD：不必为每一个 token 预算都从头再训

做 Chinchilla / IsoFLOP 的一个痛点是：余弦调度的周期和总步数绑在一起，换一个数据预算往往要 **从头再训**。口播举例：想训 8 million sequences，不能从 4 million 的终点接着走，因为日程根本不同。屏幕用余弦周期拉到 5×、10× 步数的图说明：只做 early stop 不够，必须按完整日程训完。于是拟合成本从「\(n\) 次运行」变成接近 **\(n^2\)**。

![余弦日程把拟合成本从 n 变成接近 n²](../slides/11/11-00-11-05.webp)

**图：`11-00-11-05.jpg`（00:11:05）。** 标题 *From chinchilla - to fit a scaling law, we need to train from scratch, not just early stop*。图例是 *Cosine Cycle Length* 的 5.0× / 10× num. steps。最后一行：*This turns the cost of fitting a scaling law from n to n^2.. Can we avoid this?*

MiniCPM 的（部分）解法是现在常说的 **WSD（Warmup–Stable–Decay）**：学习率不是一条余弦，而是梯形。口播把三段讲得很具体：

- **预热**通常是 **固定步数**，不是总日程的一个分数，因而和训练地平线解耦；
- **稳定段**占绝大部分，学习率保持常数；
- **衰减段**一般是总训练的 **10%–20%**，快速衰减，通常降到最大学习率的约 **10%**（口播先说 “down to 0”，紧接着又改成更精确的 “usually about 10% of your maximum learning rate”）。

屏幕对照 Cosine(40N) 与 WSD(40N, 4N)、WSD(80N, 8N)：不同结束步数可以共享同一段稳定训练，从稳定段的 checkpoint 衰减，就能量到接近余弦日程的最优损失。于是沿数据轴测缩放变成近似线性成本 \(O(mC)\)。他们训 6 个规模（约 **0.04B 到 2B**），每个在稳定段的 **10N–60N** 数据处做衰减，并按 **字节**而不是 token 平均损失（跟随 Achiam et al., 2023），以便跨分词器比较。

![WSD：预热–稳定–衰减，让不同数据预算共享稳定段](../slides/11/11-00-12-38.webp)

**图：`11-00-12-38.jpg`（00:12:38）。** 屏幕写 *For chinchilla-style analysis, can restart the run at the end of the stable phase.* 以及 *explore the scaling law with linear cost (O(mC))*。

有了 WSD，他们按 Hoffmann et al. (2022) 用 `scipy.curvefit` 拟合

\[
L(N,D)=C_N N^{-\alpha}+C_D D^{-\beta}+L_0
\]

并在固定算力 \(C=6ND\)（Rae et al., 2021）下求 \(N_{\mathrm{opt}},D_{\mathrm{opt}}\)。屏幕写明：MiniCPM 作者选了 **方法 1（下包络）** 和 **方法 3（联合拟合）**。口播：方法 1 的下包络看起来大体线性；方法 3 在算力–非嵌入参数权衡上整体也光滑。

![用 WSD 做完之后，再做 Chinchilla 式的联合拟合](../slides/11/11-00-14-38.webp)

**图：`11-00-14-38.jpg`（00:14:38）。** 函数形式和 \(C=6ND\) 以屏幕为准。最后一行是方法选择。

## 3. DeepSeek：不用 muP，直接估计最优 batch / 学习率，再用 IsoFLOP 定模型大小

DeepSeek 走了另一条哲学（和第 9 讲说的「预测最低点怎么移」一致）：**不用 muP**，在小规模上直接估计最优 batch 和学习率。他们先在算力预算 **1e17**（屏幕还写了某个宽度是 **177M FLOPs/token**）上做 batch × 学习率的网格，发现泛化误差在相当宽的范围内都稳定，近优区间很大；再在 **1e20**（**2.94B FLOPs/token**）上重复。

![DeepSeek：在 1e17 和 1e20 上扫 batch × 学习率](../slides/11/11-00-16-32.webp)

**图：`11-00-16-32.jpg`（00:16:32）。** 屏幕原文：*Scaling strategy: don’t use any muP, directly estimate optimal batch / LR*。两张热力图分别是 (a) 1e17 FLOPs (177M FLOPs/token) 和 (b) 1e20 FLOPs (2.94B FLOPs/token)。

然后他们收集「接近最优」（损失在最低点的 **0.25%** 以内）的小规模点，拟合

\[
\eta_{\mathrm{opt}}=0.3118\cdot C^{-0.1250},\qquad
B_{\mathrm{opt}}=0.2920\cdot C^{0.3271}
\]

图上还标了后来真正跑的两点：**7B MHA 2T token**，batch 约 **9.2M** tokens，学习率 **\(4.2\times 10^{-4}\)**；**67B GQA 2T token**，batch 约 **19.7M** tokens，学习率 **\(3.2\times 10^{-4}\)**。横轴是 Non-Embedding Training FLOPs。屏幕自己打了问号：*Learning rate fit looks a bit questionable..*——batch 那条线还像一条线，学习率随算力下降的那条，口播说「算不上我这辈子见过最好的线性拟合」。他担心：网格如果没放对位置，量化误差会让拟合看起来像一条随便画的直线。

![DeepSeek：近优点拟合出的 η_opt 与 B_opt](../slides/11/11-00-18-05.webp)

**图：`11-00-18-05.jpg`（00:18:05）。** 公式、0.25% 阈值、9.2M / 19.7M、\(4.2\times 10^{-4}\) / \(3.2\times 10^{-4}\)，以及「学习率拟合有点可疑」这行，全部按屏幕。

他们也用类似 WSD 的分段线性日程来复制 Chinchilla，但有一个「有点怪、后来也没怎么流行」的变体：**两段衰减而不是一段**。口播认为 DeepSeek 的 IsoFLOP 曲线比 MiniCPM 更干净，因为他们明确选择了方法 2。拟合出的缩放模型大体能预测最终损失：灰点是小模型上的幂律，蓝星是真正训出来的 7B / 67B，度量是验证集上的 **bits-per-byte**（图注写 \(C=MD\)）。口播评价「可以更好，但已经不差」——这才是缩放工作真正的 punchline：用一堆小而精的模型画出幂律，放大后还能落在附近。

![小规模拟合大致能预测 DeepSeek 7B / 67B 的最终损失](../slides/11/11-00-21-15.webp)

**图：`11-00-21-15.jpg`（00:21:15）。** *The metric is the bits-per-byte on the validation set.* 虚线是小模型（灰圈）的幂律，蓝星是 7B MHA 2T 与 67B GQA 2T。

一句话对照：面对敏感超参，你可以像 MiniCPM 那样 **把它们稳住**，也可以像 DeepSeek 那样 **直接拟合它们怎么随尺度走**。DeepSeek 代表后一条路。

## 4. 后来的报告在收敛成一套菜谱

到 2024 年底之后，很多报告写得更短，因为「大家都知道该做这些」。屏幕把菜谱收成两套，再点名几家写得较粗的：

**DeepSeek 菜谱**

- 假定大多数 Transformer 超参对尺度不变；
- 对 batch / 学习率做缩放分析，找出最优缩放；
- 用 IsoFLOP 决定模型大小；
- 用分段线性日程，让 Chinchilla 分析变便宜。

**miniCPM 菜谱**

- 用 muP 让 Transformer 和学习率对尺度不变；
- 用分段线性日程，为 Chinchilla 方法 3（曲面拟合）取样。

**更晚、细节更少的：**

- **Qwen**：口播说 Qwen 2.5 几乎就是 DeepSeek 那套（扫 batch / 学习率，再预测最优，MoE 上也做）；Qwen 3 则写「2.5 已经搞清楚了，我们照做」。屏幕评价是 *Lr/batch (very few details..)*。
- **Kimi K2**：MoE / 稀疏度缩放。
- **LLaMA 3 / Hunyuan**：只做 IsoFLOP，其它缩放细节不多。Hunyuan 作为开源 MoE，口播给出他们落到 **96 个数据点 / 每个激活参数** 的比例，并且 **固定稀疏度、不再搜这个轴**。
- **MiniMax**：做架构选择 / 决策上的缩放。

![两套详细菜谱，以及写得更短的几家](../slides/11/11-00-29-15.webp)

**图：`11-00-29-15.jpg`（00:29:15）。** 分类以这页为准。

### 4.1 Kimi K2 的稀疏度定律

Kimi K2 为 MoE 家族写了稀疏度缩放：稀疏度定义为专家总数 / 激活专家数，优化器侧用 **Muon**。在固定 FLOPs（从而固定激活参数）下，增加专家总数（提高稀疏度）会同时降低训练和验证损失。屏幕引文：稀疏度 48 相对 8、16、32，分别把 FLOPs 降到约 **1.69×、1.39×、1.15×** 才能达到同样的验证损失 1.5；稀疏度再高，基础设施更复杂。他们最终采用稀疏度 **48**，每步激活 **384 个专家里的 8 个**。图注还写：把激活专家固定为 8、共享专家固定为 1，再改变专家总数，得到不同稀疏度。旁边还有一条次要观察：把注意力头数加倍，验证损失大约再降 **0.5%–1.2%**。

![Kimi K2：在固定激活量下提高稀疏度仍能降损失](../slides/11/11-00-24-08.webp)

**图：`11-00-24-08.jpg`（00:24:08）。** 数字按屏幕引文：48 的稀疏度、8/384、以及 1.69× / 1.39× / 1.15×。Figure 6 的「头数加倍」是同一页的附带结果。

### 4.2 LLaMA 3：IsoFLOP 给出 39-1，以及算力到下游的迁移

LLaMA 3（2024）的 IsoFLOP 扫了 **\(6\times 10^{18}\) 到 \(10^{22}\)** FLOPs，在每个算力档上用二次多项式近似；损失是 held-out 验证集上的负对数似然。屏幕底部写 **Isoflops-style scaling (39-1 ratio)**，右边再把归一化的每字符 NLL 连到下游准确率（图例含 Llama 2、Scaling Law Prediction、Llama 3 405B）。口播评价这些缩放「不是特别有用」——主要是 IsoFLOP，token–模型比只是「略有不同但类似」；他认为更有信息量的是右边：更好的 log loss 通过一条 sigmoid 映到下游准确率。曲线并非完美（有系统偏差），但说明很多时候 **log loss 和下游准确率是紧耦合的**。比例 **39-1** 以屏幕为准。

![LLaMA 3 的 IsoFLOP（39-1）以及算力到下游](../slides/11/11-00-25-38.webp)

**图：`11-00-25-38.jpg`（00:25:38）。** 左图横轴是 Training Tokens，颜色是不同 Compute 档；右两图是 *Compute-to-downstream scaling*。

### 4.3 MiniMax-01（2025）：架构缩放加 Chinchilla 方法 1

MiniMax-01 把架构选择放进缩放里：对照 **Softmax Attention、Lightning Attention（一种线性注意力）和 Hybrid-lightning**，看放大以后会不会有某一支明显掉队。他们用 Chinchilla 方法 1（下包络）画损失–算力、模型大小–算力、token–算力。图注写训练曲线覆盖 **70M 到 7B**，最优模型大小和训练 token 由给定算力预算导出。这正是第 9 讲说的「缩放的一个有用用法：比较架构」。

![MiniMax-01：三种注意力架构的方法 1 曲线](../slides/11/11-00-28-02.webp)

**图：`11-00-28-02.jpg`（00:28:02）。** 标题即 *Architecture scaling laws + Chinchilla method 1*。三条曲线的图例按屏幕：Softmax Attention / Lightning Attention / Hybrid-lightning。横轴是 PFLOP/s-days。

## 5. StepFun：batch / 学习率该是哪些变量的什么函数？

StepFun 的 *Predictable Scale / Step Law* 把问题推回到：学习率和 batch 到底该是哪些变量、什么函数形式？这是「DeepSeek / Qwen 路线」在更大规模上的一个新版本。核心问题写在屏幕底部：*how did we set LR / batch params as we scale?*

![StepFun 的 Predictable Scale / Step Law 论文页](../slides/11/11-00-31-10.webp)

**图：`11-00-31-10.jpg`（00:31:10）。** 标题 *Optimizer scaling* / *Optimizers choices and tuning can be tricky and scale sensitive*。下半仍是前面见过的优化器对照，用来引出「LR / batch 该怎么随尺度走」。

对照表按屏幕逐行抄（相对误差的单位是 **‰**，不是 %）：

| Name | Data Recipe | Model Sparsity | Learning Rate | Batch Size | Relative Error |
| --- | :---: | :---: | --- | --- | ---: |
| OpenAI Law | × | × | \(3.239\times 10^{-3}+(-1.395\times 10^{-4})\log(N)\) | \(2\mathrm{e}18\,\mathcal{L}^{-4.76190}\) | 9.51‰ |
| Microsoft Law | × | × | \(1.3192\mathrm{e}^{-5}N^{-0.23}D^{-0.32}\) | — | 9.25‰ |
| DeepSeek Law | × | × | \(0.3188 C^{-0.1250}\) | \(0.2920 C^{0.3271}\) | 9.26‰ |
| Porian Law | × | × | \(3.7 N^{-0.36}\) | \(0.7576 N^{0.703}\) | 3.71‰ |
| MiniCPM Law | × | × | — | \(\dfrac{2\mathrm{e}18}{L^{6.21}}\) | — |
| MeiTuan Law | × | ✓ | \(\lambda\mathcal{L}^{-\alpha}\) | \(\lambda_B\mathcal{L}^{-\alpha_B^{-1}}\) | — |
| **Ours (Step Law)** | ✓ | ✓ | \(1.79 N^{-0.713}D^{0.307}\) | \(0.58 D^{0.571}\) | **0.94‰** |

注意：这里 DeepSeek 的学习率系数写成 **0.3188**，与 18:05 那页的 **0.3118** 不同，各自以所在屏幕为准。Step Law 是表上唯一同时勾了 Data Recipe 和给出 0.94‰ 误差的一行。屏幕把不同观点收成三句：OpenAI 把临界 batch 写成损失的函数；DeepSeek 写成算力的幂律；或者「别的什么」。

![各家 LR / batch 函数形式对照，以及 Step Law 的 0.94‰](../slides/11/11-00-33-28.webp)

**图：`11-00-33-28.jpg`（00:33:28）。** 表中所有系数、勾叉和 ‰ 都以这张图为准。

口播把 Step Law 的形状说成人话：batch 大致随数据量的平方根走（屏幕指数是 **0.571**，接近 \(1/2\)）；学习率随数据量上升、随模型变大而下降。若你按 Chinchilla 同时放大 \(N\) 和 \(D\)，两项会部分抵消，整体上学习率仍随算力下降——和 DeepSeek 律同方向，只是指数不同。

课上还有两个观察。其一，损失对 batch / 学习率的曲面看起来是 **凸的**，在相当宽的范围内都能干净地找到极小值。其二是推广：不同稀疏度的 MoE（屏幕图注写 \(N_a/N=0.27\) 与 \(0.58\)，以及 \(D=8.0\mathrm{B}\)）以及不同数据配比（Bilingual / Code Integration / Code-Dominante）下，验证损失景观仍然类似，他们的拟合能靠近全局最小。口播也提醒：有些结论可能比你以为的更依赖数据。

![损失对 batch / 学习率的曲面是凸的](../slides/11/11-00-34-40.webp)

**图：`11-00-34-40.jpg`（00:34:40）。** 标题 *Observation 1: loss over batch/LR are convex*。各面板是不同学习率下损失对 batch 的切片。

![Step Law 推到 MoE 稀疏度和其它数据配比](../slides/11/11-00-36-42.webp)

**图：`11-00-36-42.jpg`（00:36:42）。** 图注 *Our method consistently approximates global minima across sparsity regimes.*

被问到「能不能直接拿别人的定律、省掉自己的网格」时，他的回答是：取决于你的算力预算、以及你需要钉得多准。若你就在 StepFun 做网格的那个算力附近，这些默认值大概比拍脑袋强；但如果你自己要做一次大预训练，架构或 weight decay 的细微差别就可能让定律不能直接搬，所以很多报告才又把 Chinchilla 整套重做一遍。「缩放看起来很科学，但很大一部分仍然是 vibe：我是否相信他们的设定跟我的足够像？」

## 6. 优化器本身也随尺度变：Muon、NanoGPT speedrun，以及「好看的拟合也会炸」

优化器是前几讲架构课没来得及讲、但又高度依赖尺度的部分。屏幕用 **NanoGPT speedrun**（也是本课作业 1 的灵感来源）的墙钟对比：

| 优化器 | 屏幕标注的步时 |
| --- | --- |
| Adam | **139 ms/step** |
| Muon | **142 ms/step** |
| DistributedShampoo (UpdateFreq=32) | **154 ms/step** |
| DistributedShampoo (UpdateFreq=10) | **179 ms/step** |
| SOAP* | **301 ms/step**（脚注：仍在积极开发，后续版本会明显改善墙钟开销） |

横轴是 8×H100 上的墙钟。小规模上 Muon（紫）相对 Adam（蓝）的损失下降非常醒目，而且并不明显更慢。但右图 *Speedup vs Model Size (8× Chinchilla)* 写得很清楚：**相对 AdamW 的加速随模型变大而下降**（130M → 300M → 520M → 1.2B）。口播的方法论提醒是：小规模实验看到大收益之后，对尺度敏感的东西（优化器尤其如此）必须再做缩放研究，不能直接宣布「大规模也一样」。他提到 Jeremy Bernstein 一类工作甚至主张 **每一层自己的学习率，乃至自己的优化器**。

![Muon 在小规模 speedrun 上很强，但相对加速随模型变大而下降](../slides/11/11-00-39-52.webp)

**图：`11-00-39-52.jpg`（00:39:52）。** 左图步时按屏幕图例；右图标题就是 *Optimizers' speedup w.r.t. AdamW decreases with model size*。

同时要小心两件事。一是超参往往调得不够准：看起来像缩放差异的东西，其实是没给每个优化器它该有的学习率 / weight decay。屏幕写 *Different optimizers can require different hyperparameters! (and likely have different optimal hyperparameter scaling)*，以及 *always check scaling with respect to compute and chinchilla*。

二是「建立一条看起来很好的缩放」并不平凡。有时拟合在 IsoFLOP 抛物线上很漂亮，一放到 held-out 验证或更大算力就会炸掉——屏幕标了 *Run Diverged* / *worse*。来源是 William Held 的 Delphi 博客。同一页的补丁说明是：*Cautious AdamC + Sqrt batch-size scaling of learning rates*，并写 *Fixed with some more careful parametrization / scaling / optimizer changes*。

![「好看」的缩放在 held-out 上也可能炸开](../slides/11/11-00-49-00.webp)

**图：`11-00-49-00.jpg`（00:49:00）。** 标题 *Problem 2.5 — establishing scaling is nontrivial!* / *Sometimes, a good looking scaling can blow up*。左是各算力桶的 IsoFLOP 抛物线，右是定律加 held-out 验证。来源按屏幕：`https://oa.williamheld.com/blog/delphi/`。

### 6.1 Muon 算法本身

Muon 是给 **矩阵值参数**用的优化器。屏幕给出 Algorithm 2：

- 需要学习率 \(\eta\) 和动量 \(\mu\)；
- 初始化 \(B_0\leftarrow 0\)；
- 每步算梯度 \(G_t\leftarrow\nabla_\theta\mathcal{L}_t(\theta_{t-1})\)，做动量 \(B_t\leftarrow \mu B_{t-1}+G_t\)；
- 用 **NewtonSchulz5**（五步 Newton–Schulz）得到 \(O_t\)；
- 更新 \(\theta_t\leftarrow\theta_{t-1}-\eta O_t\)。

底部说明：Newton–Schulz **近似地把矩阵正交化**，\(B_t=USV^\top\to UV^\top\)。同一行的拼写是 *NewtonSchultz*，与算法框里的 *NewtonSchulz5* 不一致，按框内函数名记，并保留屏幕拼写。

![Muon 的伪代码：动量之后做 Newton–Schulz 正交化](../slides/11/11-00-53-05.webp)

**图：`11-00-53-05.jpg`（00:53:05）。** 算法与右侧 NanoGPT 步时以屏幕为准。

## 7. muP 到底是什么：从 Cerebras 的实践到 A1 / A2

回到第 9 讲那张「最大更新参数化」表：理想状态是最优学习率不随宽度移动。可调的旋钮是：按层改初始化、按参数改学习率、有时按模型大小缩放残差。它在实践里好不好用？Cerebras（芯片公司，也有语言模型团队，由 scaling 论文里的 **Hestness** 主持；口播说 “Hestnes”）在 Cerebras-GPT 上训了约 **0.1B 到 13B**，用常规 Chinchilla 配方，并加了 muP 变体以便调超参：先在一个小的 **40M** muP 模型上调参，再沿 muP 定律迁到 **2.7B**。屏幕原文：muP 需要的改动包括逐元素的激活张量缩放、受影响层的初始化，以及某些层的逐层学习率缩放。他们的主张是：用了 muP，缩放拟合更稳，外推几乎贴在真实模型上；不用 muP 的损失预测波动大得多。这是「在尺度上被验证过」的一条证据，和 MiniCPM 等互相补充。

![Cerebras-GPT：muP 让缩放拟合更稳](../slides/11/11-00-59-15.webp)

**图：`11-00-59-15.jpg`（00:59:15）。** 屏幕底部 *Core finding - using muP parametrization makes scaling more stable*。右图是相对 Cerebras-GPT 缩放律的百分比损失增量。

概念上，他推荐一篇更可读的 *A Spectral Condition for Feature Learning*（Greg Yang, James B. Simon, Jeremy Bernstein；屏幕调侃为 *muP for babies*）。推导从两条条件走，都是关于网络宽度 \(n_l\) 的：

- **A1**：初始化时激活应保持 \(\Theta(1)\)；
- **A2**：走一步梯度之后，激活的变化也应是 \(\Theta(1)\)。

注记：若单个激活是 \(\Theta(1)\)，则范数应是 \(\Theta(\sqrt{n_l})\)。

![muP 的两条谱条件 A1 / A2](../slides/11/11-01-00-12.webp)

**图：`11-01-00-12.jpg`（01:00:12）。** 论文标题和 A1 / A2 的表述以屏幕为准。

**由 A1 推初始化。** 对深层线性网络 \(h_l=W_l h_{l-1}\)，若 \(W_l\sim\mathcal{N}(0,\sigma^2 I)\)，矩阵浓度给出谱范数随宽高变化：\(\|W_l\|_*\) 大约是 \(\sigma(\sqrt{n_{l-1}}+\sqrt{n_l})\) 这一量级，从而 \(\|h_l\|_2=\|W_l\|_*\|h_{l-1}\|_2\)。要让激活在层间保持合适的尺度，就得按宽度来设 \(\sigma\)（二维权重大约按 \(1/(\sqrt{n_l}+\sqrt{n_{l-1}})\)，也就是 \(\Theta(\min(1,\cdot))\) 一类规则）。屏幕强调这是最坏情形的上界推导。精确式见下图，不要只靠 OCR。

![由 A1 推导初始化标准差应随宽度缩放](../slides/11/11-01-02-58.webp)

**图：`11-01-02-58.jpg`（01:02:58）。** 底部注释：*this is a kind of ‘worst case’ derivation - the \(\asymp\) is an upper bound*。

**由 A2 推学习率。** 还要管 \(\Delta W\)。SGD 下线性层的更新是损失与激活的外积（秩一）。关键是选学习率，使得

\[
\|\Delta W_l\|_*\sqrt{n_{l-1}}=\Theta(\sqrt{n_l}).
\]

若损失更新本身也是 \(O(1)\)，并利用 \(\Delta W_l=-\eta\nabla_{W_l}\ell\)，屏幕逐步得到

\[
\|\nabla_{W_l}\ell\|_*=\Theta\Bigl(\frac{\sqrt{n_{l-1}}}{\sqrt{n_l}}\Bigr),\qquad
\eta_l=\Theta\Bigl(\frac{n_l}{n_{l-1}}\Bigr).
\]

同一页脚注还写：对 Adam，目标仍是 \(\|\Delta W_l\|_*\sqrt{n_{l-1}}=\Theta(\sqrt{n_l})\)——这正是第 9 讲那张「matrix-like 的 LR 除以 \(r\)」表的来源。迷你回顾：baby muP 要控制的是激活和激活的变化，手段是设 \(W\) 和 \(\Delta W\) 的尺度。初始化标准差和学习率（尤其 Adam）对 embedding、矩阵、输出层有不同的规则；和标准参数化（SP）的主要差别是 Adam 的学习率，以及 fan-out \(<\) fan-in 时的初始化。

![由 A2 推出 SGD 学习率应是 Θ(n_l / n_{l-1})](../slides/11/11-01-09-20.webp)

**图：`11-01-09-20.jpg`（01:09:20）。** 中间那行内积和范数等价、以及最后的 \(\eta_l=\Theta(n_l/n_{l-1})\)，全部按屏幕。

### 7.1 muP 对什么稳健、对什么不稳健

现代 LM 有许多地方偏离 muP 的理论假设。屏幕列出：激活是 **SwiGLU** 和 squared ReLU；batch 可大可小；初始化有零初始等变体；**RMSNorm 的 gain**；像 **Lion** 这样的「奇异」优化器；以及正则。口播的结论更细：这些东西多数「理论上不合法」，但实践里大多还能和 muP 一起用。真正会打破它的包括：

- **学习 RMSNorm 的 gain**（很多时候可以拿掉而不伤效果，但这确实破坏 muP）；
- **基于符号的优化器**（Lion；口播还说符号梯度在精神上接近 Muon，所以后面可能还有别的东西会破）；
- 最让他担心的：**很大的解耦 weight decay** 会让 muP 明显失效，这是它没通过的压力测试。

尽管如此，整体上 muP 仍然有用——至少相对标准参数化（SP），SP 明显更不稳。最后一页用不同宽度和学习率的网格对比：SP 的最优学习率随宽度明显左移，宽模型在大学习率上直接炸到 7 点多；右侧大尺度实验（2M 到 10B）的最优 Base LR 几乎都落在 \(2^{-6}\) 附近（128 宽是 3.766，512 是 2.983，2048 是 2.459，8192 是 2.167）。屏幕结论：*Current evidence suggests that muP parametrization / initialization may be easier to tune.* 它不是「唯一正确的做法」，但是控制超参漂移的工具箱里很有希望的一块；另一块则是直接拟合缩放律。

![muP 对现代构件并不全部自动成立](../slides/11/11-01-14-22.webp)

**图：`11-01-14-22.jpg`（01:14:22）。** 屏幕标题 *What is muP robust to?* 第一条就是 *Activations – SwiGLU and squared relu*。

![SP 的最优学习率随宽度移动，muP 一侧更稳](../slides/11/11-01-15-50.webp)

**图：`11-01-15-50.jpg`（01:15:50）。** 左是 Table 3（SP），右是 Table 4（大尺度 / muP 实验）。加粗的是各行较优的验证损失，数字全部按屏幕。

## 工程经验

- **前沿报告已经收敛成两套菜谱。** 一套是 DeepSeek 式：相信多数架构超参尺度不变，只对 batch / 学习率做缩放，再用 IsoFLOP 定模型大小，并用分段线性日程降低拟合成本。另一套是 MiniCPM 式：先用 muP 把学习率钉住，再用 WSD 为方法 3 取样。Qwen 2.5/3 基本在重复第一套，但公开细节变少。两条路都是在对抗「超参随尺度漂移」。
- **WSD 是为了让数据轴上的缩放变成近乎线性成本。** 余弦周期和总步数绑死，换预算就要从头训（接近 \(n^2\)）。梯形日程的预热用固定步数、稳定段可共享、从 checkpoint 衰减，才能「重启」而不是重训。衰减段通常是总训练的 10%–20%，终点大约是最大学习率的 10%。DeepSeek 还用过「两段衰减」，口播说后来没怎么流行。
- **学习率和 batch 仍是最敏感的两个旋钮。** MiniCPM 用 muP 把最优 LR 钉在约 \(10^{-2}\)；DeepSeek 不用 muP，拟合 \(\eta_{\mathrm{opt}}=0.3118\cdot C^{-0.1250}\)、\(B_{\mathrm{opt}}=0.2920\cdot C^{0.3271}\)，但他们自己都觉得学习率那条外推「有点可疑」。近优区按损失在最低点 0.25% 以内来收集，不要只看一个点。Step Law 把 batch 写成 \(0.58 D^{0.571}\)、学习率写成 \(1.79 N^{-0.713}D^{0.307}\)，表上相对误差 0.94‰，是目前把数据配方也写进定律的少数例子。别人的定律可以当很好的默认值，但不能替代你自己设定下的核对。
- **过训练已经是默认。** LLaMA 3 的 IsoFLOP 给出 **39-1**；Hunyuan 口播是 **96 个数据点 / 每个激活参数**（且固定稀疏度）。不要再把 Chinchilla 的 20-1 当成部署答案。LLaMA 3 更有用的部分其实是 log loss 到下游准确率的 sigmoid 迁移，而不是那条 IsoFLOP 本身。
- **上 MoE 就要重新做稀疏度定律。** Kimi K2 在固定激活下把稀疏度推到 48（8/384），并写明相对更密配置能省下的 FLOPs 倍数；更高稀疏度会换来基础设施复杂度。MiniMax-01 则示范了另一件事：用方法 1 比较 Softmax / Lightning / Hybrid，看架构差异会不会随算力放大。
- **好看的拟合也可能炸。** IsoFLOP 抛物线在训练集上很漂亮，held-out 或更大算力上不一定成立。超参没调准（尤其是换了优化器却沿用同一套 weight decay / 学习率），会被误读成「缩放差异」。优化器的相对加速本身也随模型变大而下降——NanoGPT 上耀眼的 Muon，到 1.2B 就不那么耀眼了。
- **muP 有用，但不是魔法。** 它让拟合更稳（Cerebras-GPT 的对照；SP 表格里最优 LR 随宽度跑掉，muP 一侧可以钉在同一个 Base LR），对 SwiGLU、普通 RMSNorm、大 batch 多数还能用，但学习 RMSNorm gain、Lion 这类符号优化器、以及很大的解耦 weight decay 会让它失效。用之前要在自己的架构上做稳健性检查。Muon 等新优化器正在把「每层自己的学习率 / 优化器」推得更远，缩放分析必须把优化器算进去。

## 数字核对与口播勘误

- MiniCPM：Scale_emb=12，scale_depth=1.4，init_std=0.1，lr=0.01；残差系数是 `scale_depth / √num_layers`；最优 LR 约 \(10^{-2}\)；模型扫描 9M/30M/170M，以及 0.04B–2B、10N–60N 衰减。表上 MiniCPM-2.4B 的 HumanEval **50.00**、CMMLU **51.07**、MMLU **53.46**、MATH **10.24**。
- DeepSeek：网格在 1e17（177M FLOPs/token）和 1e20（2.94B FLOPs/token）；近优阈 0.25%；本讲 18:05 页是 \(\eta_{\mathrm{opt}}=0.3118\cdot C^{-0.1250}\)，\(B_{\mathrm{opt}}=0.2920\cdot C^{0.3271}\)；7B / 67B 对应 9.2M / 19.7M tokens 与 \(4.2\times 10^{-4}\) / \(3.2\times 10^{-4}\)。StepFun 对照表把 DeepSeek 学习率系数写成 **0.3188**，不要和 0.3118 混成一个数。
- LLaMA 3：IsoFLOP 从 \(6\times 10^{18}\) 到 \(10^{22}\)，屏幕写 **39-1**。Hunyuan 的 **96-1** 来自口播（按激活参数，且固定稀疏度）。
- Kimi K2：稀疏度 48，激活 8/384；相对稀疏度 8/16/32 的 FLOPs 倍数约 1.69× / 1.39× / 1.15×（达到同样验证损失 1.5）。头数加倍大约再降 0.5%–1.2% 验证损失。
- Step Law：\(\eta=1.79 N^{-0.713}D^{0.307}\)，\(B=0.58 D^{0.571}\)，相对误差 **0.94‰**（是千分比）。OpenAI 的 batch 是 \(2\mathrm{e}18\,\mathcal{L}^{-4.76190}\)，MiniCPM 的 batch 是 \(2\mathrm{e}18/L^{6.21}\)。
- Muon 步时：Adam 139、Muon 142、Shampoo 154/179、SOAP 301，单位 ms/step，平台 8×H100。
- 屏幕标题 *Techique 1*、底部 *NewtonSchultz* 保留原拼写；方法编号沿用第 9 讲的 Chinchilla 1/2/3。口播 “Hestnes” 按 Hestness 记；“sparsity city” 按 sparsity 记。

## 本讲未展开、下一讲会继续的内容

- muP 的完整谱条件证明里，A1 那页的 \(\sigma\) 精确式和归纳步骤以屏幕为准，这里按口播和屏幕条目记下了条件和结论，没有把每一行线性代数都抄成可独立验算的证明。
- StepFun 对照表已按屏幕逐行抄系数；Muon 的 Newton–Schulz 迭代内部、以及各优化器在 8× Chinchilla 上的逐点加速，建议对照原论文和讲义 PDF。
- 下一讲是 **Percy Liang，Evaluation**。
