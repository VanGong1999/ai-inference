# 【生成式人工智能与机器学习导论 2025】第 9 讲：影像和声音上的生成策略 — Diffusion/Flow-matching 系列和接龙（Autoregressive）这两条世界线的交会

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `ccqCDD9LqCA`](https://www.youtube.com/watch?v=ccqCDD9LqCA)  
> **官方标题**：【生成式人工智慧與機器學習導論2025】第 9 講：影像和聲音上的生成策略 — Diffusion/Flow-matching 系列和接龍 (Autoregressive) 這兩條世界線的交會  
> **时长**：约 2:03:16（媒体 ≈7395.44 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)（12/12：影像生成策略）  
> **官方投影片**：[Generation.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/Generation.pdf)／Generation.pptx  
> **前序**：此前主轴是文字接龙；**本讲讲图像／视频／语音如何生成**，并以 **Autoregressive（接龙）** 为主轴，说明其如何与 **Diffusion／Flow Matching** 另一条线在 2025 交会。Diffusion 细节多指向 2024 导论／往年 ML 录影。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`）。公式与专名以课堂画面／Generation.pdf 为准；冲突标「以屏幕为准」。

**语言**：全文 **简体中文**；屏幕繁体／英文可保留引号。术语、公式、URL、论文名保留原文。

**分册**：若需要拆分阅读，见同目录 `notes_parts/part1_intro_tokens.md`、`part2_order_continuous.md`、`part3_flow_head.md`（分册中的图片路径为 `../slides/`，请与 `notes.md`、`slides/` 放在同一套目录结构下打开）。

---

## 目录

1. [开场演示与本讲定位](#1-开场演示与本讲定位)
2. [两条世界线：Diffusion／Flow vs Autoregressive](#2-两条世界线diffusionflow-vs-autoregressive)
3. [像素／取样点接龙及其效率问题](#3-像素取样点接龙及其效率问题)
4. [离散 Token：Tokenizer／Detokenizer 与 VQ-VAE／RVQ](#4-离散-tokentokenizerdetokenizer-与-vq-vaervq)
5. [「像」的三种定义与 GAN 式对抗](#5-像的三种定义与-gan-式对抗)
6. [接龙顺序：Raster、MaskGIT、Next-Scale、VAR](#6-接龙顺序rastermaskgitnext-scalevar)
7. [离散 Token 的天花板与 Continuous Token](#7-离散-token-的天花板与-continuous-token)
8. [连续目标为何难接龙：MSE 对不上分布](#8-连续目标为何难接龙mse-对不上分布)
9. [生成模型家族与 Flow Matching 运作](#9-生成模型家族与-flow-matching-运作)
10. [两条世界线交会：Generation Head](#10-两条世界线交会generation-head)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)

---

## 1. 开场演示与本讲定位

![标题：影像与声音上的生成策略](slides/01_title_two_worldlines.webp)

![文生图／语音／配音演示](slides/02_demos_image_audio.webp)

此前几乎都在谈 **语言模型＝文字接龙**。本讲问：**图像、视频、语音（甚至唱歌）怎么生成**，技术上与文字有何不同。

课堂演示（平台会变，重点是能力边界）：

- **文生图**（Gemini 上的 Nano Banana 等）：「PTT 八卦版截图」——看板名、鲁蛇昵称、涨价文与推文 ID 都像真的；放大可见生成痕迹（模糊、`0` 斜线不一致），较像直接渲图像而非贴字。是否「世界模型」存疑：讲者惊讶模型知道「李宏毅是台大电机系教授」——若背后有文字模型做 **RAG／Memory** 再交给图像模型，则没那么神。线性代数考卷「填完」同理：演算看起来对，字迹歪斜像生成；QR Code 扫了什么都没有。  
- **语音**：不止 Google 小姐式 TTS；常再输入参考语音做 **音色／风格控制**（女声英文 Goodbye → 用该音色说中文「你好」）→ AI 配音。**IndexTTS2** 等可用原片音色念另一语言台词（「臣妾做不到」／MyGO 名场面等）。  
- **音乐**：**Suno** 作曲唱词；可用 Gemini 写「没算力训练模型的痛苦」歌词再丢给 Suno。  
- **视频**：文／图条件短片（屏幕另有演示）。

技术课重点不是玩产品，而是 **生成策略**。

## 2. 两条世界线：Diffusion／Flow vs Autoregressive

![本讲不是 Diffusion 精讲](slides/03_not_only_diffusion.webp)

![AR 主轴如何与 Flow／Diffusion 汇合](slides/04_ar_meets_flow.webp)

| 世界线 | 代表 | 本讲态度 |
|--------|------|----------|
| **Diffusion／Flow Matching** | Stable Diffusion、Flux（F≈Flow）、Movie Gen 等 | Diffusion 细节见 **2024 导论**；本讲略讲 **Flow Matching**（有取代／并行 Diffusion 之势） |
| **Autoregressive（接龙）** | PixelRNN、WaveNet、离散 Token AR、LlamaGen、VAR… | **本讲主轴** |

2025 前沿之一：两条线 **交会**——接龙输出 **continuous token** 时，用 Diffusion／Flow Matching 的 **Generation Head** 建模分布。

第一堂课精神：生成＝选定 **基本单位（Token）** → **一个一个接出来**。声音／影像的基本单位是什么？

## 3. 像素／取样点接龙及其效率问题

![像素与取样点](slides/05_pixels_samples_units.webp)

![PixelRNN／WaveNet：最细单位接龙](slides/06_pixel_rnn_wavenet.webp)

- **图像**：像素；彩色常 RGB 三通道，每通道约 0–255（256 种）。  
- **声音**：取样点；一秒点数＝**sampling rate**（如 16 kHz → 16000 点／秒）。影片≈一串帧；帧内仍是像素。

理论上可 **像素／取样点接龙**（条件＝文字）：

- **PixelRNN**（约 2016，「寒武纪」）：像素级 AR。  
- **WaveNet**：取样点级 AR；当年相对拼接式合成听感跃升，甚至能「弹钢琴」；但推文抱怨：**生成 1 秒音频要约 90 分钟**——单位太细。

![单位太细 → 需要更大的 Token](slides/07_too_fine_need_tokens.webp)

类比：万物底层是原子，谈人体却用 **细胞**。声音里类似的 `/b/` 波形、影像里类似的「猫眼」区块，可用 **同一离散 Token ID** 概括（有损）。于是：**适合生成的 Token 是什么？如何自动找出来？**

## 4. 离散 Token：Tokenizer／Detokenizer 与 VQ-VAE／RVQ

![VQ-VAE 等量化编码](slides/08_vqvae_tokenizer.webp)

![离散 Token 上的接龙＝类语言模型](slides/09_discrete_token_ar.webp)

标准流程：

1. **Tokenizer**：波形／图像 → Token 序列（或 2D token 网格）。语音 tokenization **远难于**文字切词，通常是可训练模型。  
2. **Detokenizer**：Token → 波形／图像。因量化丢信息，**往返必有失真**；文字可无损，音视频不行。  
3. 有离散 Token 后：**语音／图像生成 ≈ Token 接龙**（条件＝文字等），再 detokenize。

经典找码本思路含 **VQ-VAE**（向量量化 VAE；课堂声明「示意为上课简化，真作法见论文」）。

### 语音常用：Residual Vector Quantization（RVQ）

只用一组码本常撑不住复杂语音。**RVQ** 用多组 Tokenizer：

1. 第一组先表示；残差再交给第二组……可训 8 组、32 组等。  
2. 各组 Token **一起**进 Detokenizer；Tokenizer／Detokenizer **联合训练**。  
3. 代表：**SoundStream、EnCodec、Mimi** 等。作业十会玩 **Mimi**，感受每组 Token 学到什么。

**进位类比**：两组各 200 种可能，合起来不是 \(200+200\)，而是 \(200^2\)——像个位／十位扩展表示空间。声音 Token 变形极多，课堂指向讲者参与的 **audio token overview paper**。

![「AR 打赢 Diffusion」「Tokenizer is Key」等论文](slides/10_ar_beats_diffusion_papers.webp)

离散 Token AR 很强势：*Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation*、*Language Model Beats Diffusion — Tokenizer is Key…*、Video GPT／Open-Sora 相关等——精神是 **接龙＋好 tokenizer 也能做大规模图像／视频**。

![一图 32 Token：非固定空间网格](slides/11_image_worth_32_tokens.webp)

Token **不必**固定 2D 网格：Transformer tokenizer 可读整图，输出固定长度（如 **32**）一维语义级 token，再 Transformer detokenize（*An Image is Worth 32 Tokens…*）。相对 16×16＝256 的 2D token：32 token 有时更「清晰」但更易改构图（水花消失、熊脸角度变）——token 在描述「有什么」而非精确像素布局。

## 5. 「像」的三种定义与 GAN 式对抗

![表面上的像／感知上的像／模型难分辨的像](slides/12_three_kinds_of_alike.webp)

![Discriminator 与 Adversarial Loss](slides/13_gan_adversarial.webp)

训练 tokenizer／detokenizer 的核心是：**还原前后有多「像」**。三种方向（语音例，图像套路相同）：

1. **表面上的像（Regression）**：取样点／像素上算差距（MSE 等）。问题：整段波形平移 1 个取样点，人耳几乎无感，Regression Loss 却可以炸裂。  
2. **感知上的像（Perceptual）**：用「已对齐人类」的模型（语者／情绪识别等）的 hidden representation 比距离 → **Perceptual Loss**。  
3. **模型难以分辨的像（Adversarial）**：训 **Discriminator** 分辨真信号 vs 还原信号；分不出＝还原好。编解码可把 **Adversarial Loss** 当目标，与判别器对抗升级——即 **GAN** 精神嵌在训练里。

三者常组合使用。

---

## 6. 接龙顺序：Raster、MaskGIT、Next-Scale、VAR

![人画画不是严格左到右上到下](slides/14_raster_order_limit.webp)

文字／经典图像 AR 常 **Raster order**（左→右、上→下）。人画画不是这样；图像可换生成顺序，甚至让机器自己决定顺序。

### MaskGIT（Masked Generative Image Transformer）

![MaskGIT 训练：随机遮罩再还原](slides/15_maskgit_train.webp)

![推理：全 mask → 保留高置信少数 → 迭代](slides/16_maskgit_inference.webp)

**训练**：

- 文字＋图像；图像描述成一串 Token（2D 可拉直）。  
- **随机 mask** 掉部分位置（mask 数量也随机）。  
- Transformer（常 full attention）根据可见 token＋条件还原被遮位置——像 BERT，但是生成向。

**推理**：

1. 已知目标分辨率 → 先放满 mask。  
2. 一次预测所有位置往往很糟（人人都想画火烈鸟的头 → 多头怪）。  
3. 多数预测 **盖回去**，只留 **K 个**（常取各位置「第一名」分数最高的前 K；实验室经验：**随机留 K 个**有时也差不多）。  
4. 迭代：已有少数 token 约束下补全其余。

精神：一步仍 AR，但 **每步生成 K 个 token**（并行更多）。较适合 **长度／分辨率已知** 的图像；语音长度不定需额外处理。

### Next-Scale／MUSE／VAR

![先小图再放大：另一层 AR](slides/17_next_scale_muse.webp)

![VAR：同一模型跨尺度接龙](slides/18_var_visual_ar.webp)

- **Next-scale prediction**：先低分辨率 token 图，再据此生成更高清——「草图→细节」（猫下围棋／西洋棋逐步变清）。**MUSE** 等可在 256 再用 MaskGIT 扩到 512。  
- **VAR（Visual Autoregressive Modeling）**：跨尺度也用 **同一组参数** end-to-end——尺度间 AR × 尺度内 AR。  
- 视频类似：先少帧／模糊，再变清晰（课堂提 Nano Banana Video 等）。

## 7. 离散 Token 的天花板与 Continuous Token

![离散量化限制画质上限](slides/19_discrete_token_ceiling.webp)

![Continuous Token：向量值 Token](slides/20_continuous_tokens.webp)

画质要求升高后，离散码本成瓶颈：失真来自 **Token 表示力**，不是接龙模型不够大。蒙娜丽莎经某 16×16、8192 码本 tokenizer 还原：脸歪、皱纹怪——「一两年前可接受，今天不行」。

**Continuous Token**：每个 token 是 **实数向量**（如 16 维），不再是整数 ID。表示力大增，往返可近乎保真。近期文献说「Token」时，**常已默认 continuous**。

**FID** 曲线（越小越好，一种 perceptual 指标）：离散线随模型变大易饱和；连续线（红／黄）可继续降。同文常显示 **Random／MaskGIT 顺序优于纯 Raster**。

## 8. 连续目标为何难接龙：MSE 对不上分布

![MSE 把分布压成单点均值](slides/21_mse_fails_for_distribution.webp)

离散时：输出词表分布，与 one-hot 真值算 **Cross-Entropy**——天然对齐 **分布**。

连续时：若只用 **MSE** 贴近「某一个」连续 token 真值——假设答案唯一。真实世界同一文字条件对应 **整团可能向量（分布）**。

**双头狗直觉**：有时真值是「绿向量狗」、有时是「红向量狗」。MSE 最优常是绿红 **均值**——画出双头怪；绿对、红对，混合却错。

**为何文字模型没事？** 「李宏毅是」后面有时教「演」、有时教「教」。CE 最优是两者各约 0.5 的 **混合分布**；推理时 **按分布取样**，仍得到合法离散 Token，不会吐出一个「演＋教的中间字」。连续空间的「中间」却常是非法／糊图。

因此需要：**让接龙每一步也能输出／对齐一个分布**——这正是 VAE／GAN／Diffusion／Flow 等 **生成模型** 擅长的事。

---

## 9. 生成模型家族与 Flow Matching 运作

![VAE／GAN／Diffusion／Flow：同一类问题](slides/22_generative_model_family.webp)

![Flow Matching 被 SD3／Flux／Movie Gen 采用](slides/23_flow_matching_intro.webp)

把「正确答案」看成 **Target distribution**，易采样噪声（常高斯）看成 **Source distribution**。VAE、GAN、Diffusion、Flow 等外表不同，**问题同类**：学会把 source 样本变成 target 样本。红极一时节点见往年 ML 课（2016 VAE、2018 GAN、2019 Flow、2023 Diffusion 等）。

**Flow Matching**：现常用；**Stable Diffusion 3** 名含 Diffusion 却是 Flow Matching；**Flux** 的 F、**Movie Gen** 等亦然。与 Diffusion **一体两面**（深挖见 NTU 学期课／[MIT Diffusion/Flow 课](https://diffusion.csail.mit.edu/2025/index.html)）。

![指定步数，每步网络输出速度向量](slides/24_flow_matching_steps.webp)

![网络定义随时间变化的向量场](slides/25_vector_field_training.webp)

### 推理直觉（课堂四步例）

1. 自定步数 \(N\)（超参）。  
2. 从 source sample \(\mathbf{x}_0\)；网络吃 \((\mathbf{x}_t, t)\)，输出速度 \(\mathbf{v}_t\)。  
3. \(\mathbf{x}_{t+\Delta}\leftarrow\mathbf{x}_t+\Delta\cdot\mathbf{v}_t\)（四步则 \(\Delta=0.25\)）。  
4. 重复到 \(t=1\)：点云从「圆团高斯」变成「变形虫」目标形状。

网络＝**vector field**（位置×时间 → 下一步往哪）。**难在训练这个场**。

### 训练直觉（课堂简化版）

对每一对 \((\mathbf{x}_0,\mathbf{x}_1)\)（source 点与 target 点）：

1. 采样时间 \(t\sim U[0,1]\)。  
2. 在 \(\mathbf{x}_0\)–\(\mathbf{x}_1\) 连线上取插值点 \(\mathbf{x}_t\)（\(t\) 近 1 靠 target，近 0 靠 source）。  
3. 目标速度 \(\mathbf{v}^\star=\mathbf{x}_1-\mathbf{x}_0\)。  
4. 教网络：在 \((\mathbf{x}_t,t)\) 处输出接近 \(\mathbf{v}^\star\) 的方向。  
5. 多样本、多连线重复 → 学出整场「向导」。

Colab：https://colab.research.google.com/drive/162Z6c_3d3GCRBeRwCjS7N_mrIonccEgz?usp=sharing  

![Colab：螺旋目标分布](slides/26_flow_matching_colab.webp)

![50 步后蓝点→黄点贴合螺线；场随时间变](slides/27_spiral_demo_result.webp)

课堂演示：先定义 source＝原点附近高斯；target＝两高斯混合或螺旋。Loss 降到约 **2.x～3** 量级通常可用；设 **50 步** 生成，蓝点变成贴合螺线的黄点；动画显示场先「往内吸」再往外旋开——**vector field 随时间变**。

![也可单独用生成模型整图／整组 continuous token](slides/28_latent_diffusion_standalone.webp)

生成模型 **可单独** 用：整图当超高维向量一次生成（2022 前主流）；或先压成一包 continuous token 再 Diffusion／Flow（**Latent Diffusion**＝Stable Diffusion 核心；细节见 2023 ML 录影）。经 Detokenizer 亦可出图——不一定非要 AR。

## 10. 两条世界线交会：Generation Head

![AR × Generative Model](slides/29_two_lines_converge.webp)

![每步从噪声采样再经生成式损失对齐分布](slides/30_ar_plus_gen_model.webp)

接龙要输出 continuous token 时：每步可从 Normal **sample**，再经模型变成「控制目标分布」的量，用 **Diffusion／Flow-matching loss** 让输出分布靠近数据——**AR 骨架＋生成模型损失**。

![大 Transformer 逐步积分太贵](slides/31_inference_many_iters.webp)

![Generation Head：小网络多步，大模型少调用](slides/32_generation_head.webp)

**推理痛点**：Flow／Diffusion 要多 iteration。若把庞大 Transformer 本身当 Flow 网络，每出一个 continuous token 就要跑 Transformer **数十～上百次**——不可接受。

**Generation Head**：把「接龙」与「生成式多步积分」拆开——

1. 大 AR 根据已生成结果＋条件输出一个 **条件向量**（不是直接当速度场）。  
2. 从 Normal sample；**小型 head**（几层）在该条件下做 Diffusion／Flow 多步，吐出一个 continuous token。  
3. 该 token 作为下一步 AR 输入；再 sample、再跑 head……

例：*Autoregressive Image Generation Without Vector Quantization*（标题强调：**不再需要 VQ**）用 **Diffusion Head**。到去年年中，「怎么 continuous 接龙」仍是开放问题。

**仍贵**：每个 continuous token 要跑 head **多轮**；整图＝许多 continuous token × 每 token 多 iteration。下一阶段课题：减少 head iteration——关键词 **Rectified Flow、Energy Model** 等，目标甚至 **一步生成**。

![Head 可搭配 MaskGIT 等 AR 技巧](slides/33_flow_matching_head_maskgit.webp)

**Flow Matching Head**：如年中 **NextStep-1（Next Step One）**——图与文字接龙骨架与课堂观念一致，head 换成 Flow Matching。

Head 可与 **MaskGIT** 等并行／掩码技巧组合。更多应用（屏幕）：

- Generative Audio Language Modeling with Continuous-valued Tokens…  
- Efficient Speech Language Modeling via Energy Distance in Continuous…  
- **VideoMAR**：Autoregressive Video Generation with Continuous Tokens  

![结语：两条线交会](slides/34_concluding_remarks.webp)

**结语**：影像声音生成＝选单位（像素→离散 token→连续 token）＋选策略（纯 AR／纯 Diffusion-Flow／**二者交会的 Generation Head**）。2025 的交会点，是在保持接龙规划能力的同时，用生成模型正确处理 **连续分布**。

## 11. 工程经验

1. **先定 Token 粒度**：像素／取样点理论通、工程慢；离散 token 快但有画质天花板；continuous token 更保真但训练要用分布损失。  
2. **Tokenizer 质量常常比「把 AR 做大」更致命**——离散路线论文标题不骗人；语音考虑 **RVQ／多码本（进位式容量）**。  
3. **「像」不要只靠 MSE**：平移敏感；加上 perceptual／adversarial。  
4. **生成顺序是设计自由度**：Raster 简单；MaskGIT／随机保留 K；多尺度／VAR 像「先构图再细化」。  
5. **连续 AR 不要天真 MSE**：会对均值糊图／双头怪；上 Diffusion／Flow loss 或生成头。  
6. **Flow Matching 步数是超参**：步太少糊／偏，太多贵；课堂螺旋例约 50 步好看。训练可用「连线插值＋教 \(\mathbf{x}_1-\mathbf{x}_0\)」的简化目标起步。  
7. **Inference 成本**：别让大 Transformer 当每步 ODE 求解器——用 **Generation Head** 把多步关在小网里；再研究少 iteration／一步法。  
8. **条件生成**（文字／参考音色）是额外条件输入；课堂 Flow 动画可先忽略条件。  
9. **玩到的产品能力≠单一模型**：Gemini＋图像模型可能有隐藏规划／RAG。  
10. **两条世界线都要懂一点**：纯 Latent Diffusion 仍强；纯离散 AR 仍强；交会路线是连续 token 时代的务实答案。  
11. **作业提示**：第十作业会碰 **Mimi** 语音 Token——趁机看各组 RVQ 学到什么。

## 12. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 官方标题 | 见文首（含 Diffusion/Flow-matching 与 Autoregressive 交会） | yt-dlp |
| 时长 | ≈7395.44 s（约 2:03:16） | ffprobe |
| 字幕 | YouTube `zh-TW` | 「NanoBanana」等产品名以屏幕／口播为准 |
| WaveNet 1s≈90 min | 口播推文抱怨 | 历史数量级 |
| 32 tokens／16×16＝256／8192 码本 | 论文／屏幕示例 | 以屏幕为准 |
| FID 曲线饱和 | 屏幕红黄＝continuous | 指标细节略讲 |
| Flow 演示 Loss≈2.x–3、50 步 | Colab 课堂跑法 | 种子／超参会变 |
| 训练目标 \(\mathbf{v}=\mathbf{x}_1-\mathbf{x}_0\) | 课堂简化 | 完整条件流／论文目标见 Colab 与专题课 |
| SD3／Flux＝Flow Matching | 口播 | 实现细节以各模型报告为准 |
| Diffusion Head／NextStep-1 | 屏幕论文名 | 以屏幕为准 |
| Diffusion 精讲 | 指向 2024 导论／2023 ML／MIT 课 | 本讲不重复长推导 |

**未清晰处**：部分论文对比曲线、正式 Flow Matching 条件速度场公式在 720p／口播中从简；完整训练目标见 Colab 与 Flow Matching 专题课。MaskGIT「随机留 K」为实验室经验补充，以屏幕「关键是只留一小部分」为主。Generation Head 内部网络层数／具体采样日程以各论文为准。

## 附录：Flow Matching 四步符号小结

Source \(\mathbf{x}_0\sim p_{\mathrm{src}}\)（常为正态）。网络 \(f(\mathbf{x},t)\mapsto\mathbf{v}\)。若 \(N=4\)，\(\Delta=1/4\)：

\[
\mathbf{x}_{(k+1)\Delta}=\mathbf{x}_{k\Delta}+\Delta\,f(\mathbf{x}_{k\Delta},\,k\Delta),\quad k=0,1,2,3
\]

得到 \(\mathbf{x}_1\) 近似 Target。训练使 \(f\) 学到合适的向量场（具体损失以 Colab／论文为准）。

## 附：一句话

**音视频生成先选「多粗的 Token」，再在接龙与 Diffusion／Flow 两条世界线里选路——2025 的交会点是：大模型负责接龙规划，生成式 Head 负责把每一步连续 token 的分布做对。**
