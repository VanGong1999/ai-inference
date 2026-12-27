# 第 17 讲：Alignment - Multimodality（多模态模型）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键讲义画面、公式、对照表和曲线已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/17/` 下，正文用相对路径 `../slides/17/文件名.jpg`。本讲是 Percy 的可执行讲义（`lecture_17.py`，302 行）加课堂投影，正文只嵌入干净的讲义 / 图表画面，不嵌入讲台说话镜头。不要把 661 张 unique 抽帧全部塞进正文。本讲原计划还可以再讲强化学习，Percy 改成了多模态总览，因为前沿模型几乎都已经是 multimodal / omni。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 17: Alignment - Multimodality** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Percy Liang** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 17 分 39 秒**（成片 `ffprobe` 时长 4659.292880 秒，视频流 4659.233333 秒；Invidious `lengthSeconds=4659`。课站 / 目录常写成 **1:17:40**） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 6 月 4 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=26FtD08ZpOU |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的可执行讲义 `lecture_17.py`（302 行）。笔记以课堂口播和屏幕为准，讲义仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 口播与屏幕的几处对照：CLIP 批次口播说 “32,000” / “like 30,000”，屏幕写 **32768**；SigLIP 训练时间口播第二次仍说成 “CLIP was five days on 32v4s”，屏幕写的是 **SigLIP: 5 days on 32 TPUv4**；Chameleon 码本口播说 “8,000”，屏幕写 **8192**；Qwen2-VL 视频上限口播说 “16,000”，屏幕写 **16384**。口播把 BPE 说成 “BP tokenizer”，把 Qwen-3 说成 “Gwen-3”，把 SOTA 开玩笑说成 *Save Our Performance*。Qwen-VL 的 Special tokens 一行，屏幕上尖括号标签被讲义渲染吃掉，看起来像空的 `, ,`；口播和 `lecture_17.py` 写的是 `<img>`、`<box>`、`<ref>`。
- 本讲没有配套作业。Percy 鼓励有兴趣的同学自己去训一训这类模型。

## 1. 北辰是 omni model：任意模态进、任意模态出

到目前为止，这门课几乎只在讲语言模型：任意文本进、任意文本出（可以是自然语言、代码、诗，甚至 DNA）。但世界是多模态的：文本、图像、音频、视频。北辰（North Star）是人们说的 **omni model**：输入任意模态组合（理解），输出任意模态组合（生成）。例如同时给一张图和一段视频再提问，或把音频转成图像。

今天不会从零做出一个完整的 omni model，而是把「至少能把图像吃进去」的积木讲清楚。现实约束写得很干脆：**Transformer 仍然最好用，所以必须用它们。** Transformer 说的是 token——不必只是文本里那种离散 token，也可以是连续 token（可以想成 embedding）。关键是：一个 token 应代表某个大约语义的信息单元。自然语言里是子词；单个像素本身没有语义。所以必须把音频、图像等，变成离散或连续的 token。文本已经做过这件事（第 1 讲的 BPE）；非文本模态要困难得多。

于是有两个问题：

1. 怎样把非文本数据输进 Transformer（例如理解图像）？
2. 怎样从 Transformer 里输出非文本数据（例如生成音频）？

今天主要回答第一个问题，生成一侧会点到 diffusion，但不展开成单独一节。

![本讲开场：语言模型不够，世界是多模态的](../slides/17/17-00-00-58.webp)

**图：`17-00-00-58.jpg`（00:00:58）。** 标题 *Lecture 17: multimodal models*。高亮是 *The world is multimodal:*。下方 Text / Images 示意图刚露头。

![两条问题：如何输入、如何输出非文本](../slides/17/17-00-04-10.webp)

**图：`17-00-04-10.jpg`（00:04:10）。** omni model 的定义、*Where we are today* 五条，以及两条 Questions，以屏幕为准。下面的 `clip()` / `siglip()` / `llava()` 等是讲义里的函数入口。

## 2. CLIP：用（图像，标题）对做对比学习

时钟拨回 2021。那时 GPT-3 已经出现，计算机视觉的主流仍是在 ImageNet 这类带标注的数据集上训 ResNet。问题是：能不能用规模大得多的 **（image, caption）** 对？这就是 **CLIP**（Contrastive Language-Image Pre-Training，Radford+ 2021）。

方法可以画成三步：① 对比预训练：一批图像和一批文本各自编码，对齐的（Iᵢ, Tᵢ）点积要大于错配；② 用类别名套模板（*A photo of a {object}*）做成数据集分类器；③ 零样本预测时，把测试图和所有类别文本比相似度。

屏幕上的算法积木是：取一批（image, text），例如 **32768**（口播说 32,000 / like 30,000，以屏幕为准）；分别编码每张图和每段文本；对每张图，偏好它对齐的文本、而不是其它文本；对每段文本反过来也一样。实现上，图像和文本先映到同一维度、做 L2 归一化，再算缩放余弦相似度 `logits = I_e @ T_e.T * exp(t)`，然后在两个方向上各做一次 cross-entropy，再平均。屏幕上的伪代码把 “symmetric” 一度拼成 *svymmetric*，下一屏改回 *symmetric*。

![CLIP 的对比预训练与零样本分类](../slides/17/17-00-05-55.webp)

**图：`17-00-05-55.jpg`（00:05:55）。** 左是 (1) Contrastive pre-training 的 N×N 相似度矩阵，右是 (2)(3) 用标签文本做零样本分类。底部 Method 行开始出现 *e.g., 32768*。

![CLIP 的目标：32768 的批次，双向偏好对齐对](../slides/17/17-00-07-32.webp)

**图：`17-00-07-32.jpg`（00:07:32）。** Method 四条和伪代码以屏幕为准。批次大小是 **32768**。伪代码里 *svymmetric* 是屏幕拼写。

### 2.1 数据与预处理：400M 对，短边 336 再中心裁切

数据配方：搜 **500K** 个查询，每个查询大约拿到 **20K** 个（image, text）对，共训 **400M** 对。数据集没有公开。后来的 **OpenCLIP**（Cherti+ 2022）用 **LAION-5B**（口播说 50 亿张图）复现并扩展了 CLIP；有意思的是，LAION 的过滤本身就用了 CLIP，再拿去训 OpenCLIP。

图像分辨率五花八门。处理以屏幕为准：用 bicubic 把短边缩到 **336** 像素（也可以是 224），再 **中心裁切** 成 336×336——边会被切掉。设计决策明显是冲着 ImageNet 分类去的，不是细粒度理解。

![CLIP 的 400M 对，以及 336×336 的缩放与中心裁切](../slides/17/17-00-10-35.webp)

**图：`17-00-10-35.jpg`（00:10:35）。** 500K / ~20K / 400M、OpenCLIP + LAION-5B，以及 Data processing 三条以屏幕为准。高亮是短边 336。

### 2.2 视觉编码器与文本编码器

视觉编码器试过 ResNet-50 和刚出现的 Vision Transformer（Dosovitskiy+ 2020）。人们说 CLIP 时，通常指 ViT 版：图像切成 patch，CLIP 用 **14×14**（原始 ViT 论文是 16×16）。每个 patch 是一个 token。他们还用了 attention pooling：QKV 里的 query 取 activations 的全局平均。最好的模型是 **ViT-L/14@336px**（Large，14×14 patch，3 通道，在 336×336 上训）。口播补充 “大约 24 层”，屏幕没有写层数。

文本编码器是 **GPT-2 风格 Transformer：63M 参数、12 层**。编码 `[BOS] … [EOS]`，取最高层的 `[EOS]` 激活。

![ViT 结构，以及最好的 ViT-L/14@336px](../slides/17/17-00-14-45.webp)

**图：`17-00-14-45.jpg`（00:14:45）。** 高亮是 Best model: ViT-L/14@336px。Attention pooling 一条也在屏幕上。文本编码器在下一帧完全展开。

### 2.3 头条结果与消融：对比学习比「直接预测标题」更省算力

2021 年让很多人兴奋的结果：在 ImageNet 上，**零样本 CLIP 超过了在 1.2M 张 ImageNet 图上训出来的 ResNet-50**。零样本的做法是：把类别名填进提示，和图像比相似度，取最高的那个。

消融：另一种做法是直接从图像预测标题文本。屏幕上的效率图（横轴是处理过的图像数，从 2M 到 400M；纵轴是零样本 ImageNet 准确率）把三条曲线并排画出：绿线 *Bag of Words Contrastive (CLIP)*，橙线 *Bag of Words Prediction*，蓝线 *Transformer Language Model*。图上标了 **4X efficiency** 和 **3X efficiency**——对比学习明显更省。课上的解释是：目标其实是分类准确率，不必把标题的精确 token 序列都建模出来。

CLIP 的收束：图像编码捕捉的是（嘈杂）文本给的语义；设计是冲着分类去的，不够细粒度；技术上需要很大的 batch（「像 30,000」），softmax 在整个 batch 上做。batch=1 或 10 时这个目标几乎没意义。

![零样本 ImageNet 结果，以及对比学习对直接预测的效率优势](../slides/17/17-00-20-15.webp)

**图：`17-00-20-15.jpg`（00:20:15）。** 文本编码器 63M / 12 层，以及 *zero-shot CLIP outperformed ResNet-50 trained on 1.2M ImageNet images*，以屏幕为准。消融图在下一帧完整露出图例。

![CLIP 效率图与三条 Summary](../slides/17/17-00-22-00.webp)

**图：`17-00-22-00.jpg`（00:22:00）。** 图例和 4X / 3X、Summary 前两条以屏幕为准。第三条 *requires large batch sizes, softmax operation over full batch* 在这一帧偏浅，口播和下一节开头会再强调。下方 `siglip()` 开始出现。

## 3. SigLIP：把对比损失改成逐对 sigmoid，从而解开 batch 大小

**SigLIP**（Sigmoid Loss for Language Image Pre-Training，Zhai+ 2023）的核心差别：CLIP 是「这段文本对所有图像」的多类分类；SigLIP 是「这对（text, image）对齐还是没对齐」的二分类。伪代码里先做 L2 归一化，`logits = dot(zimg, ztxt.T) * t + b`，标签是 `2*eye(n)-ones(n)`（对角 +1、其它 -1），再对 `log_sigmoid(labels * logits)` 求和。因为每对独立，损失不再和「整个 batch 的 softmax」绑在一起。

数据是 **WebLI**（Chen+ 2022）：量级是 **O(billion)** 的（image, text）对，从网上爬，用自动 OCR 从图像里抽文字，只留 **质量最高的 10%**，支持 **100** 种语言。

效率对照以屏幕为准（口播第二次把 SigLIP 说成 CLIP，跟屏幕）：

- CLIP：**10 days on 256 TPUv3**
- SigLIP：**5 days on 32 TPUv4**（屏幕注明 TPUv4 的 FLOP/s 低于 TPUv3）——快得多。口播还补充：v4 的每秒浮点大约比 v3 **慢 60% 左右**，所以这个对比更惊人。

他们还展示了如何把这个损失跨设备并行（屏幕上是 3 个 device、12 个文本的分块示意，从只算本地对角，到交换文本块把 off-diagonal 补齐，再到跨设备求和）。

Batch size：SigLIP **把 batch 大小和损失解耦**。在 **小于 16K** 的 batch 上明显好过 CLIP；也可以把 batch 拉到 **1M**，但 **32K 已经够**（他们的临界 batch）。CLIP 改 batch 等于改了损失函数，小 batch 方差更大。

![SigLIP：二分类目标，对齐还是没对齐](../slides/17/17-00-23-18.webp)

**图：`17-00-23-18.jpg`（00:23:18）。** CLIP 与 SigLIP 的 Objective 两条以屏幕为准。下方开始出现 sigmoid loss 伪代码。

![SigLIP 更快，并且可以跨设备把对比矩阵补全](../slides/17/17-00-26-12.webp)

**图：`17-00-26-12.jpg`（00:26:12）。** Efficiency 两条（10 days / 5 days）和跨设备示意以屏幕为准。WebLI 的 O(billion)、OCR、10%、100 languages 在上一帧已经写全。

![SigLIP 把 batch 与损失解耦：小于 16K 时明显更好](../slides/17/17-00-27-58.webp)

**图：`17-00-27-58.jpg`（00:27:58）。** Batch size 前两条以屏幕为准。第三条 *Go up to 1M batch size, but 32K is enough* 在这一帧偏浅，与讲义和口播一致。下方 `llava()` 开始出现。

到这里，CLIP / SigLIP 给出的是一个**固定大小**（例如 336×336）的图像向量，里面是语义。下一步是把它注入语言模型。课上讲两个家族：**LLaVA** 和 **Qwen**。

## 4. LLaVA：线性投影把 CLIP 接到 Vicuna 上

**LLaVA**（Large Language and Vision Assistant，Liu+ 2023）用 CLIP 做视觉编码器，文本解码器是 **Vicuna**（LLaMA 在 ShareGPT 对话上微调）。数据：MS COCO 带框和 Mechanical Turk 标题；用标题或检测到的物体去提示 **GPT-4**，让它生成问题或对话（屏幕上的三类：Captions、detailed description、complex reasoning），再和原图配对，共 **158K** 条例子（口播说 158,000）。这是合成指令数据，不是人工逐条写的。

模型很简单：用 CLIP 的 **ViT-L/14** 编码图像，再乘一个矩阵 **W**，把视觉特征投进语言模型的 embedding 空间。屏幕注明 Flamingo 和 Q-former 更复杂。训练分两阶段：

- **Stage 1（alignment）**：冻结视觉编码器和语言模型，**只训 W**，让视觉向量看起来像自然语言 token；
- **Stage 2（fine-tuning）**：仍然冻结视觉编码器，训 W 和语言模型。

屏幕上的例子是那张「在车顶上熨衣」的怪图：LLaVA 能说出这不寻常；GPT-4 的描述也被并排放出；BLIP-2 和 OpenFlamingo 则明显说错（「坐在黄色出租车后面」「在引擎盖上晾衣服」）。

![LLaVA 的数据：COCO + GPT-4 合成的 158K 例](../slides/17/17-00-30-55.webp)

**图：`17-00-30-55.jpg`（00:30:55）。** CLIP + Vicuna（LLaMA + ShareGPT）以屏幕为准。158K 和 GPT-4 提示三条在这一帧偏浅，但数字可读；与口播 158,000 一致。

![LLaVA 的结构：线性 W，以及两阶段训练](../slides/17/17-00-34-12.webp)

**图：`17-00-34-12.jpg`（00:34:12）。** 线性投影 W、以及 Stage 1 / Stage 2 以屏幕为准。图中 Zᵥ、Hᵥ、H_q、Xᵥ Image、X_q Language Instruction 的接法以原图为准。

## 5. LLaVA OneVision：AnyRes、三种模态对齐长度，以及模态间迁移

**LLaVA OneVision**（Li+ 2024）是 LLaVA 1.5、LLaVA-Next 之后的版本，要处理多图和视频。视觉编码器升级为 **SigLIP**（用最后一层 Transformer 前后的 grid features），文本解码器换成 **Qwen-2 72B**，投影器从线性变成 **两层 MLP**。

关键工程问题是 OCR：CLIP 那种缩放到 336×336 再裁切，文件和图表会看不清。解法是 LLaVA 1.5 就提出的 **AnyRes**：按视觉编码器的分辨率，把图切成 a×b 块，分别编码再拼接；若原图分辨率太高、token 太多，再用 **双线性插值** 降 token。图像于是可以是任意分辨率，长度可变，Transformer 本来就吃得动。

三种输入要产生大致相当的长度：

- 单图：用更高分辨率，最多约 **(1+9)×729 = 7290** tokens（屏幕写 729 + N×729，例子是最多 9 个 crop）；
- 多图：每张用基础分辨率，例子是 **12×729 = 8748** tokens；
- 视频：每帧更低分辨率，最多 **32 帧 × 196 = 6272** tokens。

课上强调：视频帧不必看得像单图那么细，因为时间上有冗余。

![OneVision：SigLIP + 两层 MLP + Qwen-2 72B](../slides/17/17-00-37-02.webp)

**图：`17-00-37-02.jpg`（00:37:02）。** 视觉 / 文本 / 投影器三条，以及单图、多图、视频的结构示意图，以屏幕为准。

![AnyRes：切块编码，token 太多再插值](../slides/17/17-00-38-55.webp)

**图：`17-00-38-55.jpg`（00:38:55）。** Data processing 五条以屏幕为准。图中 split / encode / bilinear interpolation / flatten 进 LLM，另有一条 resize 后整图编码的旁路。

![三种模态尽量对齐到相近的 token 长度](../slides/17/17-00-40-08.webp)

**图：`17-00-40-08.jpg`（00:40:08）。** 7290 / 8748 / 6272 三个 Max Tokens 以屏幕为准。下方「单图更高分辨率、多图用基础分辨率、视频每帧更低」三条在这一帧偏浅，与口播一致。

数据哲学是 **质量重于数量**，大量任务来自对 GPT-4 的蒸馏（课上说「这并不理想，但能把性能做上去」）。训练哲学是 **从易到难**：Stage-1 做 Language-Image Alignment（只训投影器），Stage-1.5 做 High-Quality Knowledge Learning，Stage-2 做 Visual Instruction Tuning（再分成单图和 OneVision）。屏幕表上能稳定读出的样本量是：Stage-1 **558K**，Stage-1.5 **4M**，Stage-2 单图 **3.2M**、OneVision **1.6M**；72.7B 这一档在后两阶段写成 73.2B 的 Full Model。其它学习率和 batch 以原表为准，不要口算。

更有意思的是 **模态之间会迁移**。课上举了三类：只在单图上学过图表和 OCR，可以泛化到多图；单图 OCR + 多图关系推理，可以支撑 GUI agent（屏幕上是连续四张手机界面，类似在应用里搜索）；单图上的视觉提示（例如在图上画一个圈）可以泛化到视频——屏幕上的例子是提示 *Describe the player highlighted in the video.*，LLaVA-OV 回答说被高亮的球员穿白色球衣、背后是 **10 号**，在球场中央控球过人，周围是红衣对手，可能是组织型或进攻型中场。换句话说，圈选、OCR、关系推理这些能力，不必为每一个下游场景单独标注。

![从易到难的三阶段训练](../slides/17/17-00-42-38.webp)

**图：`17-00-42-38.jpg`（00:42:38）。** Stage-1 / 1.5 / 2 的名称，以及 558K / 4M / 3.2M / 1.6M 以屏幕为准。其余格子以原表为准。

![单图 OCR 与多图关系，迁移到 GUI agent](../slides/17/17-00-44-22.webp)

**图：`17-00-44-22.jpg`（00:44:22）。** 高亮条目 *OCR on single image data, relational reasoning from multi-image data, generalize to GUI-based agents*。示例是连续四张手机界面。

![把单图上的圈选，迁移到视频里「描述被高亮的球员」](../slides/17/17-00-45-28.webp)

**图：`17-00-45-28.jpg`（00:45:28）。** 用户提示 *Describe the player highlighted in the video.*，LLaVA-OV 的回答以屏幕为准（白衣、10 号、中场控球）。下方 OneVision Summary 三条在这一帧偏浅，正文已按讲义和口播写全：标准模板是视觉编码器 + 投影器 + 语言模型；大部分工作花在数据策展（大量合成、任务相关）；并且开源了权重和数据。

OneVision 的收束：标准 VLM 模板就是 **视觉编码器 + 投影器 + 语言模型**；大部分工作花在数据策展上（大量合成、任务相关的数据）；并且开源了权重和数据。

## 6. Qwen-VL 家族：从固定 256 token，到动态分辨率，再到 256K 上下文

### 6.1 Qwen-VL：交叉注意力压到固定 256，并引入框和指代标签

**Qwen-VL**（Bai+ 2023）的视觉编码器是 OpenCLIP 的 **ViT-bigC（14×14 patch）**。Adaptor 是一层交叉注意力，加上 2D 位置编码，映到固定长度 **256**。特殊 token 口播和讲义是 `<img>`、`<box>`（边界框）、`<ref>`（指代描述）；屏幕上尖括号被渲染吃掉，看起来像空的 `, ,`。

训练同样是三阶段，但和 LLaVA 不完全一样：

- **Stage 1**：大规模、低质量数据；**冻结语言模型**，训视觉编码器 + adaptor。屏幕上的配料表合计 **Original 5B → Cleaned 1.4B（Remaining 28%）**——口播说的「1.4 billion examples」是清洗后的数字，原始是 5B。表里还能读到 LAION-en 2B→280M（14%）、LAION-zh 108M→105M（97%）等，以原表为准。
- **Stage 2**：更高质量、任务相关的数据，提高分辨率，**训所有参数**。
- **Stage 3**：指令微调；冻结视觉编码器，训 adaptor + LM。

能力上，Qwen-VL 可以写代码式的回答，也可以直接输出边界框，并做 OCR——把 `<box>` / `<ref>` 放进词表，模型就能在同一个自回归通道里既描述又定位。Stage 2 不再只用网页噪声图文对，而是更高质量、任务相关的数据，并提高分辨率，这一阶段训练全部参数。Stage 3 才把视觉编码器冻住，专门做指令微调。

![Qwen-VL：OpenCLIP ViT-bigC，交叉注意力压到 256](../slides/17/17-00-47-12.webp)

**图：`17-00-47-12.jpg`（00:47:12）。** 视觉编码器、adaptor（固定长度 256）以屏幕为准。Special tokens 一行被渲染吃掉，正文已说明，以口播 `<img>` / `<box>` / `<ref>` 为准。下方三阶段示意图在下一帧的表里展开。

![Stage 1 的配料：5B 原始，清洗后 1.4B](../slides/17/17-00-47-55.webp)

**图：`17-00-47-55.jpg`（00:47:55）。** *Stage 1: large-scale low quality data; freeze LM, train vision encoder + adaptor*，以及 Total **5B / 1.4B / 28%**，以屏幕为准。Stage 2 的任务表在这一帧偏浅。

### 6.2 Qwen2-VL：动态分辨率、2×2 压缩成 66 token，以及 MRoPE

**Qwen2-VL**（屏幕结构图标题就是 Qwen2-VL）把视觉编码器换成更大的 ViT（讲义写 **675M**），并做 **动态分辨率**：不再先裁成正方形。屏幕上的例子把不同尺寸的图和视频编成不同长度——图上能读到 **11427 / 8 / 1125 / 2208** tokens（口播把大图约成「11,000」、小公式图「8 tokens」）。实现上：每个 **224×224** 的块用 ViT/14 编码，再把每 **2×2** 压成 **66** 个 token；视频按 **2 帧/秒** 采样，最多 **16384** tokens（口播说 16,000）。

位置编码换成 **MRoPE**（Multimodal Rotary Position Embedding）：把一维 RoPE 扩展成时间 / 宽 / 高的三元组。语言模型用 Qwen2 初始化，视觉编码器来自 **DFN**（Fang+ 2023）。训练仍是三阶段：先只训视觉编码器，再训全部参数，最后在指令数据上训语言模型。

![Qwen2-VL：原生分辨率输入，2×2 压缩为 66 个 token](../slides/17/17-00-50-58.webp)

**图：`17-00-50-58.jpg`（00:50:58）。** 图上 11427 / 8 / 1125 / 2208，以及 224×224、2×2⇒66、2 fps / max **16384**，以屏幕为准。左侧例子图的像素是 1092×8204。

![MRoPE：给每个 patch 一个 (时间, 宽, 高) 位置](../slides/17/17-00-52-08.webp)

**图：`17-00-52-08.jpg`（00:52:08）。** MRoPE 示意图，以及 *Initialize LM with Qwen2 and vision encoder from DFN [Fang+ 2023]* 以屏幕为准。三阶段训练在这一帧偏浅，与讲义一致。

### 6.3 Qwen3-VL：交错 MRoPE、显式时间戳、DeepStack，以及 8K→32K→256K

**Qwen3-VL** 的语言模型换成 Qwen-3，包括 dense 和 MoE，最大 **235B-A22B**，上下文到 **256K**。视觉编码器换成 **SigLIP-2**（Tschannen+ 2025，结构和 SigLIP 相同）。MRoPE 改成 **交错** 分配：不是 `[t t t t w w w w h h h h]`，而是 `[t w h t w h t w h t w h]`，让时间、宽、高都能用到低频和高频。视频时间戳变成 **单独的 token**（例如 “zero seconds”），不再只藏在位置编码里。为了不让很长的视频例子主导损失，他们用 **按例平方根归一化的逐 token 损失**。

Adapter 换成 **DeepStack**（Meng+ 2024，DeepSeek 团队的工作）：跨层融合，把视觉信息注入到语言模型的多层，而不只是最底下一层。课上回顾了投影器的演变：LLaVA 的线性 → MLP → 交叉注意力 → DeepStack。

预训练是 **四阶段**（屏幕表，数字以这一帧为准）：

| Stage | Objective | Training | Token Budget | Sequence Length |
| --- | --- | --- | ---: | ---: |
| S0 | Vision-Language Alignment | Merger | **67B** | 8,192 |
| S1 | Multimodal Pre-Training | All | **~1T** | 8,192 |
| S2 | Long-Context Pre-Training | All | **~1T** | 32,768 |
| S3 | Ultra-Long-Context Adaptation | All | **100B** | 262,144 |

口播和问答里提到的 「token budget, 67 billion tokens」就是表上的 **S0 = 67B**。屏幕写 *Most of the tokens are in the stages 2 and 3*（对应 S1/S2 的约 1T 量级）。后训练是：长思维链 SFT、知识蒸馏、RL。对照表把 Qwen3-VL 235B-A22B 和 Gemini 2.5 Pro、OpenAI GPT-5、Claude Opus 4.1 放在一起；具体格子以原表为准，课上的结论是 Qwen 已经相当强，能和闭源模型比。

关于「视觉编码器为什么通常不到 10 亿参数」的课堂问答：投影器更小，ViT 一般不到 10 亿，因为 patch 级操作相当局部，并不在做长程推理。另一个问答确认：屏幕上的「token budget, 67 billion tokens」就是表上 S0 的 **67B**，不是全流程的总量；后面 S1 / S2 才各到大约 1T。Qwen3 的 recap 是：SOTA（Percy 开玩笑把 SOTA 说成 *Save Our Performance*）；数据工作很多但细节不多；架构改动不大但可能关键；以及把规模做上去。开源权重让这一路线可以复现和接着训，而不必只盯着闭源的 GPT-4 类多模态接口。

![Qwen3-VL：交错 MRoPE 与按例平方根归一化损失](../slides/17/17-00-56-12.webp)

**图：`17-00-56-12.jpg`（00:56:12）。** 235B-A22B、256K、SigLIP-2、交错 `[t w h …]` 与显式时间戳、平方根归一化损失，以屏幕为准。DeepStack 和四阶段表在下一帧完全展开。

![四阶段预训练：S0 的 67B，S1/S2 各约 1T](../slides/17/17-00-58-40.webp)

**图：`17-00-58-40.jpg`（00:58:40）。** 四行 Token Budget / Sequence Length，以及 *Post-training: SFT on long CoT data, knowledge distillation, RL*，以屏幕为准。下方对照表偏浅，列名在这一帧可见：Qwen3-VL 235B-A22B、Gemini 2.5 Pro、OpenAI GPT-5、Claude Opus 4.1。

## 7. Chameleon：把一切映成离散 token，以便既能理解也能生成

到目前为止的 VLM，都是用 CLIP / SigLIP 把图像编成连续向量再注入 LM。代价是：**不能生成图像**（通常还要再接一个 diffusion 头）。**Chameleon**（Chameleon Team 2024，Meta）走另一条路：把一切都映成离散 token，用统一的自回归目标既分析也生成图像。这更接近 omni 的愿景，也更像「语言人」会喜欢的方案。

视觉编码器必须输出离散 token。他们用 **VQ-VAE**（Oord+ 2017）：编码器把图像变成连续潜变量，再在码本里找最近的离散编号，解码回图像，最小化重建损失（重建项 + 向量量化 / commitment 项）。屏幕上的规格是：把 **512×512** 的图编成 **1024** 个 token，码本大小 **8192**（口播说 “8,000”，以屏幕为准）。因为词表里现在既有文本也有图像代码，他们重新训了一个 BPE（口播说成 “BP tokenizer”）。没有 adaptor——就是普通的语言模型训练。交错数据（像网页一样图文混排，屏幕上的 400B interleaved tokens）特别重要，否则模型很难学会在一段话中间插入或理解一张图。

训练仍分两段：Stage 1 占 **80%**，大规模无监督，**2.9T** 文本 token、**1.5T** 文本/图像 token、**400B** 文本/图像交错 token；Stage 2 占 **20%**，一半是 Stage 1 的数据，一半是高质量数据。

稳定性是新问题：文本 token 熵低（多数词可预测），图像 token 熵高（「这块蓝究竟是哪一种蓝」几乎不可预测），会带来 **参数范数增长和 logit drift**。修复是 **QK norm** 和 **z-loss** 正则，用来管住范数。

收束很坦白：方案优雅（就是离散 token 上的自回归）；性能不如连续编码器（离散化会丢信息，想想 OCR）；多模态一起训很棘手。VQ-VAE 热闹过一阵，后来 diffusion 在生成上更强，因为它能精细优化高低频细节。

![Chameleon：连续编码器的局限是不能生成图像](../slides/17/17-01-08-00.webp)

**图：`17-01-08-00.jpg`（01:08:00）。** Qwen3-VL 的四条 Summary，以及 Chameleon 的动机以屏幕为准。*map everything into discrete tokens* 在这一帧偏浅，下一节图中会再出现。

![VQ-VAE：连续潜变量再量化进码本](../slides/17/17-01-09-55.webp)

**图：`17-01-09-55.jpg`（01:09:55）。** VQ-VAE 结构图和损失以屏幕为准。512×512 → 1024 tokens、码本 8192 在下一帧完全变黑。

![512×512 变成 1024 个离散 token，码本 8192](../slides/17/17-01-12-20.webp)

**图：`17-01-12-20.jpg`（01:12:20）。** 1024 / 8192，以及 Stage 1 的 2.9T / 1.5T / 400B 和 Stage 2 的 50%/50%，以屏幕为准。稳定性那条在这一帧被裁到 *logit*，完整表述和 QK norm / z-loss 见下一帧。

![用 QK norm 和 z-loss 管住范数增长](../slides/17/17-01-13-22.webp)

**图：`17-01-13-22.jpg`（01:13:22）。** *Fixes: QK norm, z-loss regularization* 以屏幕为准。Summary 第一条已变黑；后两条（离散化掉信息、多模态难训）在这一帧偏浅，与讲义一致。

## 8. 本讲收束

讲义最后回到开场的 Summary：

- 前沿模型被期待是多模态的（原生多模态，omni）；
- 根本挑战是：怎样编码非文本模态？
- 理解和生成要的东西可能不一样（语义 vs 更细的细节）；
- 要在图像 / 视频（信息密度更低）和文本之间做好加权，才能训得稳；
- 当前较好的组合是：**连续编码器 + Transformer + 用于生成的 diffusion**。

CLIP 虽然已经五年，类似思路仍是捕捉图像语义的主流；Transformer 仍在；diffusion 很适合生成，本讲没有展开。Percy 的判断是：理解一侧不要过早离散化以免丢信息（尤其是 OCR），生成一侧再交给能微调高低频的模型。

![本讲收束：连续编码器做理解，diffusion 做生成](../slides/17/17-01-16-30.webp)

**图：`17-01-16-30.jpg`（01:16:30）。** Summary 前四条以屏幕为准（高亮是 *Balance images + video (lower information density) and text for training stability*）。最后一条 *Continuous encoders + Transformer + diffusion models for generation* 在这一帧仍偏浅，口播和讲义已经给出全文。

## 工程经验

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

## 数字核对与口播勘误

- 时长以成片为准：**4659.292880 秒 ≈ 1:17:39**（目录常写成 1:17:40）。
- CLIP 批次屏幕是 **32768**，口播 32,000 / 30,000。数据：500K 查询、每查询 ~20K 对、共 **400M**。预处理短边 **336**，中心裁切 336×336。最好模型 **ViT-L/14@336px**。文本编码器 **63M、12 层**。零样本 ImageNet 超过在 **1.2M** 张上训的 ResNet-50。
- SigLIP：WebLI **O(billion)**，留 10%，100 种语言。CLIP 10 days / 256 TPUv3；SigLIP 5 days / 32 TPUv4。口播第二次把后者说成 CLIP，以屏幕为准。临界 batch **32K**，也可到 1M；小于 16K 时明显好过 CLIP。
- LLaVA：**158K** 例；编码器 ViT-L/14；投影是线性 W。OneVision：Qwen-2 **72B**，两层 MLP，SigLIP。单图 / 多图 / 视频上限 **7290 / 8748 / 6272** tokens，视频最多 **32** 帧。训练样本量 558K / 4M / 3.2M / 1.6M。
- Qwen-VL Stage 1：**5B → 1.4B（28%）**，固定 **256** token。Qwen2-VL：图上 11427 / 8 / 1125 / 2208 tokens；224×224、2×2⇒**66**；视频 2 fps、上限 **16384**。Qwen3-VL：最大 **235B-A22B**，上下文 **256K**；S0 token budget **67B** @ 8192，S1/S2 各约 1T，S3 100B @ 262,144。
- Chameleon：512×512 → **1024** tokens，码本 **8192**（口播 8,000）。Stage 1：2.9T 文本、1.5T 文本/图像、400B 交错。修复：QK norm、z-loss。
- 屏幕渲染：Qwen-VL 的 `<img>` / `<box>` / `<ref>` 被吃成空尖括号。CLIP 伪代码一度写成 *svymmetric*。

## 本讲未展开、相邻各讲的位置

- 文本的 BPE 与「为什么要做 tokenization」，在第 1 讲。后训练里的 SFT / RLHF / RLVR，以及可验证奖励，在第 15、16 讲；本讲没有再往下讲强化学习。
- Diffusion 作为生成头，课上只作为对比点到，没有展开算法。音频和其它模态的编码器也几乎没有细讲，重点始终是图像。
