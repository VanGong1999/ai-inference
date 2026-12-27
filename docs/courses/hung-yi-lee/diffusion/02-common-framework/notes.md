# 【生成式AI】Stable Diffusion、DALL-E、Imagen 背後共同的套路

- **课程**：李宏毅《生成式人工智能》Diffusion Model 系列 · 学习顺序第 2 讲（播放列表倒序第 5 集）
- **视频**：https://www.youtube.com/watch?v=JbfcAaBT66U
- **时长**：19:48
- **主题**：当前最强的文字生成图像（Text-to-Image）模型——**Stable Diffusion、DALL-E 系列、Google Imagen**——背后共用的同一套框架：**Text Encoder（文字编码器）→ Generation Model（生成模型）→ Decoder（解码器）**，以及每个组件的作用、训练方式和评估指标（FID、CLIP Score）。

> 说明：本笔记按视频讲授顺序整理，截图均取自课堂画面的完整 16:9 画面（源视频 1280×720，等比放大为 1920×1080，未裁切）。

---

## 目录

1. [开场：为什么讲"共同的套路"](#1-开场为什么讲共同的套路)
2. [共同框架总览：三个组件](#2-共同框架总览三个组件)
3. [三大模型对照：Stable Diffusion、DALL-E 系列、Imagen](#3-三大模型对照stable-diffusiondall-e-系列imagen)
4. [组件一：Text Encoder（文字编码器）](#4-组件一text-encoder文字编码器)
5. [评估指标一：FID（Fréchet Inception Distance）](#5-评估指标一fidfréchet-inception-distance)
6. [评估指标二：CLIP Score](#6-评估指标二clip-score)
7. [组件三：Decoder（解码器）及其训练](#7-组件三decoder解码器及其训练)
8. [组件二：Generation Model（生成模型）——在 Latent 上做 Diffusion](#8-组件二generation-model生成模型在-latent-上做-diffusion)
9. [生成过程与 Midjourney 中间画面之谜](#9-生成过程与-midjourney-中间画面之谜)
10. [课程小结](#10-课程小结)
11. [核心直觉与工程经验](#11-核心直觉与工程经验)
12. [数字与术语核对 / 口播勘误](#12-数字与术语核对--口播勘误)

---

## 1. 开场：为什么讲"共同的套路"

![课程标题页 Stable Diffusion](slides/slide_01.webp)

老师开场说："我们来讲一下今天鼎鼎大名的 **Stable Diffusion** 吧。" 但随即指出：

- 今天比较好的图像生成模型，**就算它不是 Stable Diffusion，它的套路其实也跟 Stable Diffusion 差不多**。
- 所以这一讲真正要介绍的是：**今天最好的（State of the Art）图像生成模型背后的套路长什么样子**。

换句话说，本讲不是只讲某一个模型的实现细节，而是抽象出 **Stable Diffusion、DALL-E、Imagen 这些顶级文字生成图像模型共同遵循的框架**，理解了这个框架，再去看任何一个新模型都能迅速对号入座。

---

## 2. 共同框架总览：三个组件

### 2.1 从一个黑盒开始

![文字生成图像的黑盒 Text-to-image Generator](slides/slide_02.webp)

最上层是任务本身：输入一段文字描述，例如 **"A cat in the snow"**，经过一个 **Text-to-image Generator**（文字生成图像生成器），输出一张雪地里的猫的图片。接下来要做的，就是**把这个黑盒拆开**，看看里面到底由哪些模块组成。

### 2.2 拆开黑盒：Text Encoder → Generation Model → Decoder

![共同框架的三个组件完全展开](slides/slide_03.webp)

今天最好的图像生成模型，内部基本上都有**三个元件（组件）**：

1. **Text Encoder（文字编码器）**
   - 一个**好的文字编码器**，把一段文字叙述变成**一个一个的向量**（图中蓝色的一排竖条）。
   - 这一步负责"理解文字"。

2. **Generation Model（生成模型）**
   - **今天大家都用 Diffusion Model**，但**用别的模型也是可以的**（例如自回归模型）。
   - 它的输入有两个：
     - **文字编码器输出的向量**；
     - **一个噪声**：图中用**粉红色的矩阵（格子）**表示输入的噪声。
   - 它输出一个**中间产物（"中間產物"）**，也就是**图片的压缩版本（圖片的壓縮版本）**。
   - 这个中间产物的形态有两种可能：
     - 可以是**人看得懂的、只是比较小、比较模糊的图片**；
     - 也可以是**人根本看不懂的东西**（某种 Latent Representation）。
   - 总之，**这个中间产物是一张图片被压缩以后的结果**。

3. **Decoder（解码器）**
   - 直接接在生成模型后面，作用是**从压缩后的版本还原回原始图片**。

**训练方式上的关键特点**：**通常这三个模块是分开训练，然后再组合起来的**。

> **一句话记忆**：**文字编码器理解文字 → 生成模型（多为 Diffusion）根据文字和噪声生成"图片的压缩版本" → 解码器把压缩版本还原成最终大图。**

---

## 3. 三大模型对照：Stable Diffusion、DALL-E 系列、Imagen

老师接着说明：**今天你看到的比较好的文字生成图像模型，都是差不多的套路**，并逐一用论文原图对照。

### 3.1 Stable Diffusion

![Stable Diffusion 架构图与三个组件标注](slides/slide_04.webp)

这是 **Stable Diffusion 论文**（https://arxiv.org/abs/2112.10752）里面的一张图。老师在图上标出了 ①②③，对应三个组件：

| 标注 | 图中位置 | 对应组件 | 说明 |
|---|---|---|---|
| **①** | 右侧 **Conditioning** 区域的 **$\tau_\theta$** | **文字编码器（输入编码器）** | 先有一个 encoder 处理输入。老师特别说明：**它的输入不是只有文字**，还可能有别的输入；但只要输入文字，就需要一个 encoder 来处理它。 |
| **②** | 中间绿色的 **Latent Space** 区域 | **生成模型** | Stable Diffusion 内部用的当然就是 **Diffusion Model**，在 Latent Space 中完成 Diffusion Process 与 Denoising U-Net $\epsilon_\theta$ 的去噪。 |
| **③** | 左侧粉色的 **Pixel Space** 区域 | **解码器** | 把 Diffusion Model 生成出来的中间产物（图片压缩后的版本）还原回原来的图片。 |

图中各部分的印刷标注（按原图抄录）：

- **Pixel Space（像素空间）**：输入图像 $x$ 经过编码器 $\mathcal{E}$ 得到 $z$；生成结束后，latent $z$ 经过解码器 $\mathcal{D}$ 得到重建图像 $\tilde{x}$。
- **Latent Space（潜在空间）**：
  - 上方标注 **Diffusion Process**，从 $z$ 指向 $z_T$；
  - 内部是 **Denoising U-Net $\epsilon_\theta$**，图中画出了 U 形结构，内部有多个 **$Q$、$K$、$V$** 模块（即 **crossattention，交叉注意力**）；
  - 从 $z_T$ 开始，经过去噪得到 $z_{T-1}$，再逐步得到 $z$；
  - 左侧输入处标有 $z$ 与 $\times(T-1)$，表示去噪步骤重复 $T-1$ 次。
- **Conditioning（条件）**：右侧列出可作为条件的输入类型：**Semantic Map（语义分割图）、Text（文字）、Representations（表示）、Images（图像）**，它们经过 $\tau_\theta$ 编码后，通过箭头送入 U-Net 的 $Q,K,V$ 交叉注意力模块。
- 底部图例：**denoising step（去噪步骤）、crossattention（交叉注意力）、switch（切换）、skip connection（跳跃连接）、concat（拼接）**。

> 对应关系：**$\tau_\theta$ = 组件① Text Encoder；Latent Space 中的 Diffusion Process + Denoising U-Net = 组件② Generation Model；$\mathcal{D}$ = 组件③ Decoder；$\mathcal{E}$ 是训练时把图片压成 latent 的编码器（见第 7 节 Auto-encoder）。**

### 3.2 DALL-E 系列

![DALL-E 系列架构图与三个组件标注](slides/slide_05.webp)

**DALL-E 系列其实从一开始就也是用同样的套路**。幻灯片标题为 **DALL-E series**，列出两篇论文链接：

- https://arxiv.org/abs/2204.06125
- https://arxiv.org/abs/2102.12092

图中示例文字是：**"a corgi playing a flame throwing trumpet"**（一只柯基站在吹喷火的小号）。

| 标注 | 图中位置 | 对应组件 | 说明 |
|---|---|---|---|
| **①** | 左侧蓝色三角形 **text encoder** | **文字编码器** | 先对文字进行理解，输出文字的向量表示。 |
| **②** | 中间虚线框 **prior**，内部有 **Autoregressive** 和 **Diffusion** 两种 | **生成模型** | 实际上 **DALL-E 里面有两个生成模型（两种选择）**：**可以用 Auto Regressive 的 model，也可以用 Diffusion model**。 |
| **③** | 右侧虚线框 **decoder** | **解码器** | 把生成出来的图片压缩版本还原回原来的图片。 |

图中上半部分还有一条 **CLIP objective** 的路径：文字经过 text encoder 得到的向量，与图片经过 **img encoder** 得到的向量，通过 **CLIP objective** 对齐（这是 CLIP 的训练目标，用于学习文字与图像之间的对应关系）。

**为什么 DALL-E 可以用自回归模型？** 老师解释：

- 因为**已经先做了一些处理**，现在要生成的**并不是一张完整的图片**，而是图片的压缩版本。
- 如果要生成完整的图片，**Auto Regressive 模型的运算量太大了**；
- 但如果生成的**只是一个图片的压缩版本**，那么**用 Auto Regressive 的方法也许还可以**。
- 所以 DALL-E 的 prior **可以用 Auto Regressive，也可以用 Diffusion model**，生成图片压缩的版本后，再用 decoder 还原回原来的图片。

### 3.3 Google Imagen

![Imagen 架构图与三个组件标注](slides/slide_06.webp)

**Google 也有一个图像生成模型叫 Imagen**，同样是吃一段文字叙述、产生一张图片，**套路也是一样的**。幻灯片给出：

- 项目页：https://imagen.research.google/
- 论文：https://arxiv.org/abs/2205.11487

图中示例文字：**"A Golden Retriever dog wearing a blue checkered beret and red dotted turtleneck."**（一只戴着蓝色格子贝雷帽、穿着红色圆点高领毛衣的金毛犬。）

| 标注 | 图中模块 | 对应组件 |
|---|---|---|
| **①** | **Frozen Text Encoder**（冻结的文字编码器），输入 **Text**，输出 **Text Embedding** | **文字编码器** |
| **②** | **Text-to-Image Diffusion Model**，输出 **64 × 64 Image** | **生成模型** |
| **③** | 虚线框内的两个 **Super-Resolution Diffusion Model**（超分辨率扩散模型） | **解码器** |

流程与分辨率（按图中印刷数字）：

1. **Text → Frozen Text Encoder → Text Embedding**；
2. Text Embedding 进入 **Text-to-Image Diffusion Model**，生成一张 **64 × 64 Image**（小图）；
3. 第一个 **Super-Resolution Diffusion Model** 把 64 × 64 放大为 **256 × 256 Image**；
4. 第二个 **Super-Resolution Diffusion Model** 把 256 × 256 放大为 **1024 × 1024 Image**。

老师讲解的要点：

- 先有一个**好的文字编码器**，然后要有一个**图像生成模型**，从文字生成**图片压缩后的版本**。
- **在 Imagen 里面，它生成出来的东西就是人看得懂的东西——就是一张比较小的图片**。
- **最终目标是生成 1024 × 1024 的大图**，但 **Diffusion Model 只先帮我们生成 64 × 64 的小图**。
- 接下来有一个 decoder，**不过 Imagen 的 decoder 也是 Diffusion Model**（超分辨率扩散模型），**它的 decoder 把小图再生成大图**。

### 3.4 三大模型对比表

| 维度 | **Stable Diffusion** | **DALL-E 系列** | **Imagen** |
|---|---|---|---|
| ① Text Encoder | 条件编码器 $\tau_\theta$（可处理文字，也可处理语义图、图像等其他条件） | text encoder（配合 CLIP objective 与 img encoder） | **Frozen Text Encoder**（冻结的文字编码器，使用 T5 系列） |
| ② Generation Model | **Diffusion Model**（Latent Space 中的 Denoising U-Net） | **Autoregressive 或 Diffusion**（prior） | **Text-to-Image Diffusion Model** |
| 中间产物形态 | **Latent Representation**（人看不懂） | **Latent Representation**（图像 token / 压缩表示） | **人看得懂的小图：64 × 64** |
| ③ Decoder | 解码器 $\mathcal{D}$（来自 Auto-encoder） | decoder | **两个 Super-Resolution Diffusion Model**：64×64 → 256×256 → 1024×1024 |
| 最终输出 | 原始分辨率图片 | 原始图片 | **1024 × 1024** 大图 |

> 老师在后面（第 7 节）总结：**Imagen 用的是"把小图当中间产物"的方案；Stable Diffusion 和 DALL-E 用的是"把 Latent Representation 当中间产物"的方案。**

---

## 4. 组件一：Text Encoder（文字编码器）

老师说：**接下来介绍整个 framework 里面的三个 component，介绍完就下课了。** 第一个介绍的是**文字编码器**。

### 4.1 文字编码器可以是什么

- 文字编码器其实不用再多做介绍，就是之前几堂课讲过的那些东西。
- 例如可以拿 **GPT** 当作 encoder；
- 更早的时代也可以拿 **BERT** 当作 encoder。

### 4.2 实验：文字编码器对结果影响非常大

![Imagen 论文中编码器大小与 U-Net 大小对生成质量的影响](slides/slide_07.webp)

老师展示的实验结果来自 **Google 的 Imagen 论文**（图右下角链接 https://arxiv.org/abs/2205.11487）。

**Google 在 Imagen 中使用的 encoder 是一个叫做 T5 的 encoder**，总之就是一个文字编码器。他们尝试了**不同大小的版本，由小到大**。

图中用**两个不同的 measure（指标）**来衡量图片好坏：

- **FID**：**FID 的值越小，代表图片生成得越好**（下一页幻灯片解释 FID 是什么）。纵轴标注为 **FID-10K**，刻度为 **10、15、20、25**。
- **CLIP Score**：**CLIP Score 的值越大越好**（下下页幻灯片解释 CLIP Score 是什么）。横轴刻度在左图为 **0.22、0.24、0.26、0.28**，右图为 **0.24、0.25、0.26、0.27、0.28、0.29**。
- 因此，在这两张图上，**越往右下角越好**（CLIP Score 大、FID 小）。

**(a) Impact of encoder size.（编码器大小的影响）** 图例从小到大：

| 曲线颜色 | 编码器 |
|---|---|
| 黄色 | **T5-Small** |
| 绿色 | **T-Large**（即 T5-Large） |
| 红色 | **T5-XL** |
| 蓝色 | **T5-XXL** |

观察：随着编码器从 T5-Small → T-Large → T5-XL → T5-XXL **越来越大，曲线整体向右下方移动**，也就是 CLIP Score 更高、FID 更低，**图片生成的品质越来越高**。所以**文字编码器对结果其实是非常重要的**。

**(b) Impact of U-Net size.（U-Net 大小的影响）** 图例：

| 曲线颜色 | U-Net 大小 |
|---|---|
| 蓝色 | **300M** |
| 红色 | **500M** |
| 绿色 | **1B** |
| 黄色 | **2B** |

观察：四条曲线**几乎重叠在一起**，说明改变 U-Net 大小对结果的影响很小。

### 4.3 为什么文字编码器这么重要：直觉解释

- 对于图像生成模型而言，**如果没有用额外的文字编码器，它读过的文字就只是那 50 亿张图片所带有的 caption（图说文字）**。
- 这些 caption 的**文字量还是很有限**，可能有很多奇奇怪怪的东西它不知道是什么。
- 所以，**一个好的文字编码器可以帮助它处理那些在"图像—文字成对数据"中没有见过的东西，比如新的词汇**。
- 因此，文字编码器对结果的影响其实很大。

### 4.4 相对而言，Diffusion Model 的大小没那么重要

- 图 (b) 中的 **U-Net size 其实指的是 Diffusion Model 里面那个 Noise Predictor（噪声预测器）的大小**。
- Imagen 论文尝试了**不同大小的 Diffusion Model**，发现**增大 Diffusion Model 对结果的帮助比较有限**。
- 所以看起来，**文字编码器对于今天这些模型能有这么好的表现，其实是非常重要的**。

---

## 5. 评估指标一：FID（Fréchet Inception Distance）

![FID 计算示意图完全展开](slides/slide_08.webp)

### 5.1 为什么需要特别的评估方法

- **怎么衡量一张图片的好坏？** 做图像生成时的一个难题就是：**怎么评估图像生成模型做得好还是不好**。
- 对于每一段文字，**根本没有标准答案**；
- 或者说，就算准备了标准答案，**能因为模型产生的结果和标准答案不一样，就说它是错的吗？也不能这么说**。（同一段文字可以对应很多合理的图片。）
- 所以需要一些**特别的方法**来评估图像生成模型的好坏，其中一个今天很常用的就是 **FID**。

### 5.2 FID 的计算步骤

幻灯片标题 **Fréchet Inception Distance (FID)**，链接 https://arxiv.org/abs/1706.08500。

1. **先有一个 Pre-trained（预训练）好的 CNN Model**，也就是一个**预训练好的图像分类模型**。
2. 把手上的图片——**不管是机器生成的，还是真实的图片**——**通通丢到这个 CNN 里面**，得到 **CNN 的 Latent Representation**。
   - 老师联系课程作业：这其实就是大家在**作业三**的时候拿出来的那个 Representation。
   - 图中 CNN 输出的是一个竖条向量；CNN 原本后面接的是分类输出 **softmax**，这里取的是 softmax 之前的中间表示。
3. 把**真实图像的 Representation** 和**生成图像的 Representation** 画出来：
   - 图中标注：**red points: real images**（红点：真实图片）；
   - **blue points: generated images**（蓝点：生成图片）。
   - （老师口播时说"蓝色的点代表生成的图片……红色的图片（点）代表真实的影像"，与图中标注一致。）
4. **判断两组 Representation 的接近程度**：
   - 如果**这两组 Representation 越接近**，就代表**生成出来的图像和真实图像越接近**；
   - 如果**这两组分得很远**，就代表真实图像和生成图像**非常不像**。

### 5.3 怎么算两组 Representation 之间的距离

- FID 用的是一个**其实很粗糙、但是有用的方法**。
- 它的假设很简单：**假设这两组 Representation 都服从 Gaussian Distribution（高斯分布）**。
  - 老师笑说："我知道这边有一万个可以吐槽的地方"，但反正就是假设它们是高斯分布。
- 然后**计算这两个高斯分布之间的距离**，这个距离叫做 **Fréchet Distance（Fréchet 距离）**。
- 图中标注：**FID = Fréchet distance ??? between the two Gaussians**，并画出了蓝色椭圆（生成图片的分布）和红色椭圆（真实图片的分布）。

### 5.4 FID 的特点

- **虽然方法看起来有点粗糙，但结果看起来是好的，和人类的评估相当一致**，所以 **FID 现在仍然是非常常用的做法**。
- **就算是 Imagen 这么新的模型，还是用 FID 作为评估基准之一**。
- 因为 FID 算的是**两组分布之间的距离**，所以**这个分数越小越好**（图中蓝色标注 **Smaller is better**）。**距离越小，代表模型生成出来的结果越好。**
- **FID 的一个问题**：需要**采样很多图像**，**不能只采样几张图像就去量 FID**，要采样**大量**图像才能量 FID。
  - 图中蓝色标注：**A lot of samples is needed.**（需要大量样本。）
  - 老师解释：前面那页图纵轴的 **10K** 是什么意思？**10K 就是采样了 10K（一万）张图像来量 FID 的意思**，所以写作 **FID-10K**。

---

## 6. 评估指标二：CLIP Score

![CLIP 对比式图文预训练示意](slides/slide_09.webp)

### 6.1 CLIP 是什么

- **CLIP** 是 **Contrastive Language-Image Pre-Training**（对比式语言—图像预训练）的缩写。幻灯片链接：https://arxiv.org/abs/2103.00020。
- **CLIP 是用 4 亿（400 million）个图像与文字配对（image-text pairs）的数据训练出来的模型**（图右上角标注 **400 million image-text pairs**）。

### 6.2 CLIP 的结构与训练目标

CLIP 内部有两个编码器：

- **Text Encoder（文字编码器）**：读入一段文字，产生一个向量；
- **Image Encoder（图像编码器）**：读入一张图片，产生一个向量。

训练规则：

- **如果图片和文字是成对的**（这段文字是在描述这张图片；哪些文字描述哪些图片是**由人标注好的**），那么**这两个向量要越近越好**。
  - 图左半部分：文字 **"A cat in the snow"** 与雪地里的猫的图片，两个向量之间标注 **close（近）**。
- **如果它们不是成对的**，那么**这两个向量要越远越好**。
  - 图右半部分：文字 **"A dog is running."** 与雪地里的猫的图片（不匹配），两个向量之间标注 **far（远）**。

### 6.3 CLIP Score 怎么算

- **CLIP Score** 简单来说就是：
  1. 把**机器生成出来的图片**丢进 CLIP 的 Image Encoder；
  2. 把**当时让机器生成图片所用的那段文字描述**丢进 CLIP 的 Text Encoder；
  3. 看 CLIP 算出来的**两个向量有多相似**（距离/相似度）。
- **如果很像，就代表分数高**，说明**模型生成出来的图和那段文字是有对应关系的**。
- 因此 **CLIP Score 越大越好**，它衡量的是**生成图像与输入文字的一致性**；而 FID 衡量的是**生成图像整体分布与真实图像分布的接近程度（图像质量/真实性）**。

---

## 7. 组件三：Decoder（解码器）及其训练

老师说：刚才讲的是 Text Encoder，**接下来先讲 Decoder**（虽然它在流程中排第三）。

### 7.1 Decoder 的训练不需要图文配对数据

![Decoder 可以在没有标注数据的情况下训练](slides/slide_10.webp)

图中用红框圈出 **Decoder ③**，并用红字标注：**Decoder can be trained without labelled data.**（Decoder 可以在没有标注数据的情况下训练。）

- Decoder 一般在训练时**不需要图像与文字成对的数据**。
- 要训练中间的 **Generation Model**（例如 Diffusion Model），让它**根据文字的 Embedding 产生中间产物**，这**需要 Pair 的 Data（成对数据）**，需要图像与文字的对应关系。
- 图像与文字对应的数据，虽然今天可以收集到很多，比如 **50 亿（5 个 billion）** 张图文成对数据，**但是没有和文字成对的图像更多、更多**。
- **额外加一个 Decoder 的好处就是：它的训练不需要文字数据**，**可以单凭大量的图像数据，就自动把这个 Decoder 训练出来**。

### 7.2 情况一：中间产物是一张比较小的图

![中间产物为小图时 Decoder 的训练数据构造](slides/slide_11.webp)

幻灯片标题：**「中間產物」為小圖**（中间产物为小图）。上方示意：小图 → **Decoder** → 大图。下方展示了四组由 **Midjourney** 生成的示例（左下角注明 *Images are generated by Midjourney*）：每一组左边是一张很小的缩略图，右边是对应的高清大图（树、白色小猫、小鸟、黑色狗）。

如果 Decoder 的输入（中间产物）是**一张比较小的图**，Decoder 的训练**非常简单**：

1. 把**手上能找到的图像都拿出来**；
2. 把它们做 **Downsampling（下采样）变成小图**；
3. 这样就有了**成对的数据**（小图，大图）；
4. 就可以训练 Decoder **把小图变成大图**，结束。

> 这就是 **Imagen** 的做法：中间产物是 64 × 64 的小图，Decoder 是超分辨率模型。

### 7.3 情况二：中间产物是某种 Latent Representation

![中间产物为 Latent Representation 时用 Auto-encoder 训练 Decoder](slides/slide_12.webp)

幻灯片标题：**「中間產物」為「Latent Representation」**。

如果中间产物**不是小图，而是某种 Latent Representation**，要怎么训练一个能把 Latent Representation 还原成图片的 Decoder？答案是**训练一个 Auto-encoder（自动编码器）**：

1. **Encoder** 输入一张图片，把它变成一个 **Latent Representation**；
2. 把 Latent Representation 通过 **Decoder** 还原成原来的图片；
3. 训练目标是**让输入和输出越接近越好**（图中底部虚线箭头从输入图片连到输出图片，表示两者应一致）。
4. 老师提到：**这样的套路在前一堂课已经讲过了**。
5. 训练完 Encoder 和 Decoder 以后，**把 Decoder 拿出来用**；这个 Decoder 就可以**吃一个 Latent Representation，还原出一张图片**。

**两种方案的归属**：

- **Imagen 用的是前面那种"把小图当中间产物"的方案**；
- **Stable Diffusion 和 DALL-E 用的是"把 Latent Representation 当作中间产物"的方案**。

### 7.4 Latent Representation 通常长什么样

图中标出了尺寸：

- 输入图片：**$H \times W \times 3$**
  - $H$ 是图片的**高**；
  - $W$ 是图片的**宽**；
  - **3** 表示每个像素由 **RGB 三个数字**表示。
- Latent Representation：**$h \times w \times c$**
  - 可以把它看作**一张小图**，只是这张小图是**人类看不懂的小图**；
  - 小的 $h$ 和 $w$ 是大的 $H$ 和 $W$ **做 Downsampling（下采样）的结果**，例如**小 $h$ 可能是大 $H$ 除以 10，小 $w$ 可能是大 $W$ 除以 10** 等等；
  - **$c$ 代表 Channel（通道数）**，表示这张"小图"上**每一个位置用多少个数字来表示**；**如果 $c$ 设为 10，就代表每一个位置用 10 个数字来表示**。

---

## 8. 组件二：Generation Model（生成模型）——在 Latent 上做 Diffusion

![回顾上一讲在图片像素上逐步加噪声的 Diffusion 过程](slides/slide_13.webp)

最后进入 **Generation Model** 部分。

- **Generation Model 的作用**：吃**文字的 Representation**，产生一个**压缩的结果**，即**中间产物——图片压缩的结果**。
- 老师先回顾上一讲的 Diffusion 概念（上图）：一张 **"A cat in the snow"** 的图片，从左到右依次加上噪声：**Step 1、Step 2、……、Step 1000**，图片越来越噪，最后变成纯噪声。图中下方的 **Encoder** 把图片变成一个彩色格子表示。

### 8.1 与上一讲唯一不同的地方：噪声加在哪里

- 之前做 Diffusion Model 时，**Noise 是加到图片上的**，在 Diffusion Process 中噪声直接加在图片上。
- 但现在要让 Diffusion Model 产生的东西**已经不是图片了**（而是中间产物），怎么办？
- **噪声要加在中间产物上，或者说加在 Latent Representation 上。**

### 8.2 训练：在 Latent Representation 上加噪并训练 Noise Predictor

![Latent 空间中的加噪过程与 Noise Predictor 的三个输入和 ground truth](slides/slide_14.webp)

以"拿 Latent Representation 当作中间产物"为例，做法如下：

1. **先拿一个 Encoder 出来**：Encoder 吃一张图片（"A cat in the snow"），产生 **Latent Representation**（下方彩色格子）。
2. **在 Latent Representation 上加噪声**：
   - 采样一个噪声，**这个噪声的维度（Dimension）和 Latent Representation 的维度一样**（图中 Latent 下方的浅橙色格子）；
   - 把噪声加到 Latent Representation 上（**Step 1**）；
   - 再稍微变一点，再采样一些噪声，又再变一点（**Step 2**）；
   - 以此类推，直到加了足够多的噪声，**Latent Representation 变成纯粹从噪声中采样出来的样子**（**Step 1000**，接近空白的格子）。
3. **训练一个 Noise Predictor（噪声预测器）**，这和一般的 Diffusion Model **完全一模一样**。Noise Predictor 有**三个输入**（图中右上角）：
   - **加入噪声以后的 Latent Representation**（图中用蓝框标出某一步加噪后的 latent，标注 **input**）；
   - **现在是第几个 Step**（图中蓝框标出 **Step 2**，标注 **input**，旁边写着数字 **2**）；
   - **文字**：文字用**一排向量**来表示，也就是**文字编码器理解这段文字以后的结果**（图左上角蓝框 **"A cat in the snow"** 及其旁边的蓝色竖条，标注 **input**）。
4. **训练目标**：希望 Noise Predictor 能**把加入的噪声预测出来**。图中用红框标出 **Step 2** 对应加入的那个噪声格子，标注 **ground truth**，即 Noise Predictor 要预测的目标。

> 注：老师口播中说"通过文字 Decoder 得出来的……"，结合上下文与画面，这里指的是**文字 Encoder** 理解文字后得到的向量表示（见第 12 节勘误）。

---

## 9. 生成过程与 Midjourney 中间画面之谜

![生成时从纯噪声 latent 反复去噪再交给 Decoder](slides/slide_15.webp)

### 9.1 生成（采样）过程

生成图片时的做法：

1. 从一个**纯粹由 Normal Distribution（正态分布）中采样出来的 Latent Representation** 开始。它的大小**像一张小图**，但它是从正态分布中采样出来的（图左上角接近空白的格子）。
2. 把这个东西**加上这段文字**（"A cat in the snow" 的向量表示），**丢给一个 Denoise 模块**；Denoise 模块**去掉一些噪声**。
3. **这个步骤反复继续下去**：再通过 Denoise 模块，再去掉一些噪声……
4. 直到**经过一定次数的去噪之后，产生出来的结果够好了**；
5. 把最终的 latent **丢给 Decoder，就可以生成图片了**（图右下角最后一个彩色格子 → **Decoder**）。

图中流程分两行展示：第一行从纯噪声格子开始，经过两个 Denoise（每个都接收 "A cat in the snow" 的文字向量），latent 的颜色逐渐变得有结构；虚线折返到第二行，再经过两个 Denoise，最后输出给 Decoder。

### 9.2 为什么 Midjourney 的中间画面不像白噪声

老师提出一个观察：

- **如果是 Diffusion Model，你应该看到的是：一开始是完全 Random 的噪声，也就是白噪声，跟电视机坏掉一样；然后白噪声越来越少、越来越少，图才生成出来。**
- **但是用 Midjourney 的时候，它生成图片不是这个样子**：你会发现它的图是**从一张模糊的图、只看得出轮廓**开始，然后**越来越清楚、越来越清楚**；而且中间有时候**本来生成了某个物件，画到最后还会不见**。
- **为什么会这样？** 因为 **Midjourney 其实是把这个过程中每一次产生出来的 Latent Representation，通过 Decoder 以后，拿出来给你看**。
- 所以，虽然 latent 本身是**从 Gaussian Distribution 采样出来的东西**，但**通过 Decoder 以后，它看起来就是一张比较模糊的图**，不会看起来像是有 Gaussian 噪声加在上面。
- 这就是为什么 **Midjourney 的中间产物其实也是人看得出来是什么东西的图**：它把中间产生的 Latent Representation 丢给 Decoder，再把产生出来的结果给你看。

---

## 10. 课程小结

老师回到开头的框架图（与第 2 节的 slide_03 相同）做总结：

- **这就是今天 State of the Art 的文字生成图像 framework**，一共**三个步骤**：
  1. **文字的 Encoder**；
  2. **一个 Image Generation Model**，生成一个**中间产物**；
  3. **Decoder** 再做最后的处理（把中间产物还原成图片）。
- **你会发现最好的图像生成模型，基本上都是这样子的套路。**

---

## 11. 核心直觉与工程经验

1. **三件套是通用抽象**：**Text Encoder + Generation Model + Decoder**。看任何新的文字生成图像模型，先问三个问题：文字用什么编码？中间的压缩表示用什么模型生成？压缩表示如何还原成大图？
2. **把"生成"和"还原"分开，降低生成难度**：生成模型只需要生成**压缩后的中间产物**（小图或 latent），维度远小于原始图片，因此计算量大幅下降。这也是 **DALL-E 能用自回归模型**的原因——直接自回归生成完整图片运算量太大，但生成压缩版本尚可。
3. **三个模块通常分开训练再组合**：
   - **Decoder / Auto-encoder 不需要图文配对数据**，只用大量纯图像就能训练（小图方案：下采样构造配对；latent 方案：Auto-encoder 重建）；
   - **Generation Model 需要图文配对数据**，才能学会根据文字生成对应的中间产物；
   - 工程上这意味着可以**用海量无标注图像提升解码质量**，把昂贵的配对数据留给生成模型。
4. **文字编码器往往比生成模型本身更关键**：Imagen 的实验显示，**T5 编码器越大（T5-Small → T-Large → T5-XL → T5-XXL），FID 与 CLIP Score 越好**；而 **U-Net（Noise Predictor）从 300M 增大到 2B，曲线几乎重合**。原因是配对数据中的 caption 文字量有限，强大的预训练语言模型能带来对**新词汇、未见概念**的理解能力。**工程启示：在算力有限时，优先升级文字编码器，而不是盲目加大去噪网络。**
5. **中间产物的两种形态**：
   - **人看得懂的小图**（Imagen：64 × 64，再用超分辨率扩散模型逐级放大到 256 × 256、1024 × 1024）；
   - **人看不懂的 Latent Representation**（Stable Diffusion、DALL-E：$H \times W \times 3$ 压缩为 $h \times w \times c$）。
6. **Latent Diffusion 的本质**：把上一讲"在像素上加噪、去噪"的流程，**搬到 latent 空间**进行；噪声的维度必须与 latent 一致；Noise Predictor 的输入仍然是"**加噪后的表示 + 当前步数 + 文字条件**"三件套。
7. **评估要同时看"像不像真图"和"符不符合文字"**：
   - **FID**：越小越好，衡量生成分布与真实分布的距离，**需要大量样本**（如 10K 张）；
   - **CLIP Score**：越大越好，衡量生成图与输入文字的一致性。
   - 两者常画在同一张图上（横轴 CLIP Score、纵轴 FID），**右下角最优**。
8. **产品界面里的"逐步清晰"不等于像素空间去噪**：Midjourney 展示的中间画面是**中间 latent 经过 Decoder 解码后的结果**，所以看起来是"从模糊轮廓到清晰"，而不是"从白噪声到图像"。分析生成过程时要区分**latent 本身**与**latent 解码后的可视化**。
9. **条件输入不限于文字**：Stable Diffusion 架构图的 Conditioning 区域列出了 Semantic Map、Text、Representations、Images，说明同一框架可以接受多种条件。

---

## 12. 数字与术语核对 / 口播勘误

### 12.1 屏幕印刷信息核对

| 位置 | 屏幕内容 | 核对结果 |
|---|---|---|
| Stable Diffusion 页 | https://arxiv.org/abs/2112.10752；Pixel Space、Latent Space、Conditioning；$\mathcal{E}$、$\mathcal{D}$、$\tau_\theta$；Denoising U-Net $\epsilon_\theta$；$z$、$z_T$、$z_{T-1}$、$\times(T-1)$；Semantic Map / Text / Representations / Images | 已核对并写入正文 |
| DALL-E series 页 | https://arxiv.org/abs/2204.06125、https://arxiv.org/abs/2102.12092；"a corgi playing a flame throwing trumpet"；text encoder、CLIP objective、img encoder、prior（Autoregressive / Diffusion）、decoder | 已核对 |
| Imagen 页 | https://imagen.research.google/、https://arxiv.org/abs/2205.11487；Frozen Text Encoder → Text-to-Image Diffusion Model → **64 × 64 Image** → Super-Resolution Diffusion Model → **256 × 256 Image** → Super-Resolution Diffusion Model → **1024 × 1024 Image** | 已核对 |
| 编码器/U-Net 大小实验图 | (a) T5-Small、T-Large、T5-XL、T5-XXL；(b) 300M、500M、1B、2B；纵轴 **FID-10K**（10/15/20/25）；横轴 **CLIP Score** | 已核对 |
| FID 页 | Fréchet Inception Distance (FID)，https://arxiv.org/abs/1706.08500；red points: real images；blue points: generated images；FID = Fréchet distance ??? between the two Gaussians；Smaller is better；A lot of samples is needed. | 已核对 |
| CLIP 页 | Contrastive Language-Image Pre-Training (CLIP)，https://arxiv.org/abs/2103.00020；**400 million image-text pairs**；close / far；"A cat in the snow"、"A dog is running." | 已核对 |
| Decoder 页 | Decoder can be trained without labelled data. | 已核对 |
| 小图 Decoder 页 | 「中間產物」為小圖；(Images are generated by Midjourney) | 已核对 |
| Latent Decoder 页 | 「中間產物」為「Latent Representation」；Auto-encoder；$H \times W \times 3$；$h \times w \times c$ | 已核对 |
| 加噪过程页 | Step 1、Step 2、……、Step 1000 | 已核对 |
| Noise Predictor 训练页 | input（加噪 latent、Step 2、文字 "A cat in the snow"）；ground truth（Step 2 加入的噪声） | 已核对 |

### 12.2 口播勘误与说明

1. **Imagen 最终分辨率**：老师口播说"最终目标是要生成 **1024x1022** 的大图"，但幻灯片印刷为 **1024 × 1024 Image**，应以屏幕为准，即 **1024 × 1024**。
2. **"Crit Score"**：自动字幕/口播识别为 "Crit Score"，实际是 **CLIP Score**。
3. **"Fresh Height 的 Distance"**：口播识别为 "Fresh Height"，实际是 **Fréchet Distance（Fréchet 距离）**。
4. **"前一夜头影片"**：口播识别错误，老师原意是"前面那页投影片"中的 **10K**，即 **FID-10K** 表示用 10K 张图像计算 FID。
5. **"Paceful 高"**：口播识别错误，原意应为"分数高"，即 CLIP Score 高。
6. **"通过文字 Decoder 得出来的"**：老师随后自己补充"这个文字的 Encoder"，正确含义是**文字 Encoder** 对文字的理解结果。
7. **"Meet Journey / Me Journey"**：字幕识别不一致，均指 **Midjourney**。
8. **"StaleDR"**：结尾字幕识别错误，指 **State of the Art**。
9. **"DARLIE"、"Dali"、"Imagent"**：字幕识别错误，分别指 **DALL-E** 与 **Imagen**。
10. **"Dunsampling"**：字幕识别错误，指 **Downsampling（下采样）**。
11. **"五个 Billion"、"50 亿张图片"**：指约 **50 亿（5 billion）** 张图文配对数据。
12. 图 (a) 图例中第二项印刷为 **T-Large**（原文如此），对应 T5-Large。
