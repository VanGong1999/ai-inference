# 第 1–5 部分：定位、单位、离散 Token、「像」、接龙顺序

## 1. 开场演示与本讲定位

![标题：影像与声音上的生成策略](../slides/01_title_two_worldlines.webp)

![文生图／语音／配音演示](../slides/02_demos_image_audio.webp)

此前几乎都在谈 **语言模型＝文字接龙**。本讲问：**图像、视频、语音（甚至唱歌）怎么生成**，技术上与文字有何不同。

课堂演示（平台会变，重点是能力边界）：

- **文生图**（Gemini 上的 Nano Banana 等）：「PTT 八卦版截图」——看板名、鲁蛇昵称、涨价文与推文 ID 都像真的；放大可见生成痕迹（模糊、`0` 斜线不一致），较像直接渲图像而非贴字。是否「世界模型」存疑：讲者惊讶模型知道「李宏毅是台大电机系教授」——若背后有文字模型做 **RAG／Memory** 再交给图像模型，则没那么神。线性代数考卷「填完」同理：演算看起来对，字迹歪斜像生成；QR Code 扫了什么都没有。  
- **语音**：不止 Google 小姐式 TTS；常再输入参考语音做 **音色／风格控制**（女声英文 Goodbye → 用该音色说中文「你好」）→ AI 配音。**IndexTTS2** 等可用原片音色念另一语言台词（「臣妾做不到」／MyGO 名场面等）。  
- **音乐**：**Suno** 作曲唱词；可用 Gemini 写「没算力训练模型的痛苦」歌词再丢给 Suno。  
- **视频**：文／图条件短片（屏幕另有演示）。

技术课重点不是玩产品，而是 **生成策略**。

## 2. 两条世界线：Diffusion／Flow vs Autoregressive

![本讲不是 Diffusion 精讲](../slides/03_not_only_diffusion.webp)

![AR 主轴如何与 Flow／Diffusion 汇合](../slides/04_ar_meets_flow.webp)

| 世界线 | 代表 | 本讲态度 |
|--------|------|----------|
| **Diffusion／Flow Matching** | Stable Diffusion、Flux（F≈Flow）、Movie Gen 等 | Diffusion 细节见 **2024 导论**；本讲略讲 **Flow Matching**（有取代／并行 Diffusion 之势） |
| **Autoregressive（接龙）** | PixelRNN、WaveNet、离散 Token AR、LlamaGen、VAR… | **本讲主轴** |

2025 前沿之一：两条线 **交会**——接龙输出 **continuous token** 时，用 Diffusion／Flow Matching 的 **Generation Head** 建模分布。

第一堂课精神：生成＝选定 **基本单位（Token）** → **一个一个接出来**。声音／影像的基本单位是什么？

## 3. 像素／取样点接龙及其效率问题

![像素与取样点](../slides/05_pixels_samples_units.webp)

![PixelRNN／WaveNet：最细单位接龙](../slides/06_pixel_rnn_wavenet.webp)

- **图像**：像素；彩色常 RGB 三通道，每通道约 0–255（256 种）。  
- **声音**：取样点；一秒点数＝**sampling rate**（如 16 kHz → 16000 点／秒）。影片≈一串帧；帧内仍是像素。

理论上可 **像素／取样点接龙**（条件＝文字）：

- **PixelRNN**（约 2016，「寒武纪」）：像素级 AR。  
- **WaveNet**：取样点级 AR；当年相对拼接式合成听感跃升，甚至能「弹钢琴」；但推文抱怨：**生成 1 秒音频要约 90 分钟**——单位太细。

![单位太细 → 需要更大的 Token](../slides/07_too_fine_need_tokens.webp)

类比：万物底层是原子，谈人体却用 **细胞**。声音里类似的 `/b/` 波形、影像里类似的「猫眼」区块，可用 **同一离散 Token ID** 概括（有损）。于是：**适合生成的 Token 是什么？如何自动找出来？**

## 4. 离散 Token：Tokenizer／Detokenizer 与 VQ-VAE／RVQ

![VQ-VAE 等量化编码](../slides/08_vqvae_tokenizer.webp)

![离散 Token 上的接龙＝类语言模型](../slides/09_discrete_token_ar.webp)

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

![「AR 打赢 Diffusion」「Tokenizer is Key」等论文](../slides/10_ar_beats_diffusion_papers.webp)

离散 Token AR 很强势：*Autoregressive Model Beats Diffusion: Llama for Scalable Image Generation*、*Language Model Beats Diffusion — Tokenizer is Key…*、Video GPT／Open-Sora 相关等——精神是 **接龙＋好 tokenizer 也能做大规模图像／视频**。

![一图 32 Token：非固定空间网格](../slides/11_image_worth_32_tokens.webp)

Token **不必**固定 2D 网格：Transformer tokenizer 可读整图，输出固定长度（如 **32**）一维语义级 token，再 Transformer detokenize（*An Image is Worth 32 Tokens…*）。相对 16×16＝256 的 2D token：32 token 有时更「清晰」但更易改构图（水花消失、熊脸角度变）——token 在描述「有什么」而非精确像素布局。

## 5. 「像」的三种定义与 GAN 式对抗

![表面上的像／感知上的像／模型难分辨的像](../slides/12_three_kinds_of_alike.webp)

![Discriminator 与 Adversarial Loss](../slides/13_gan_adversarial.webp)

训练 tokenizer／detokenizer 的核心是：**还原前后有多「像」**。三种方向（语音例，图像套路相同）：

1. **表面上的像（Regression）**：取样点／像素上算差距（MSE 等）。问题：整段波形平移 1 个取样点，人耳几乎无感，Regression Loss 却可以炸裂。  
2. **感知上的像（Perceptual）**：用「已对齐人类」的模型（语者／情绪识别等）的 hidden representation 比距离 → **Perceptual Loss**。  
3. **模型难以分辨的像（Adversarial）**：训 **Discriminator** 分辨真信号 vs 还原信号；分不出＝还原好。编解码可把 **Adversarial Loss** 当目标，与判别器对抗升级——即 **GAN** 精神嵌在训练里。

三者常组合使用。
