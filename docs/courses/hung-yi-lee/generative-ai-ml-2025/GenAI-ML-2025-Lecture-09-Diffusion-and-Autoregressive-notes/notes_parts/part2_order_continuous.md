# 第 6–8 部分：接龙顺序、离散天花板、连续目标与 MSE

## 6. 接龙顺序：Raster、MaskGIT、Next-Scale、VAR

![人画画不是严格左到右上到下](../slides/14_raster_order_limit.webp)

文字／经典图像 AR 常 **Raster order**（左→右、上→下）。人画画不是这样；图像可换生成顺序，甚至让机器自己决定顺序。

### MaskGIT（Masked Generative Image Transformer）

![MaskGIT 训练：随机遮罩再还原](../slides/15_maskgit_train.webp)

![推理：全 mask → 保留高置信少数 → 迭代](../slides/16_maskgit_inference.webp)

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

![先小图再放大：另一层 AR](../slides/17_next_scale_muse.webp)

![VAR：同一模型跨尺度接龙](../slides/18_var_visual_ar.webp)

- **Next-scale prediction**：先低分辨率 token 图，再据此生成更高清——「草图→细节」（猫下围棋／西洋棋逐步变清）。**MUSE** 等可在 256 再用 MaskGIT 扩到 512。  
- **VAR（Visual Autoregressive Modeling）**：跨尺度也用 **同一组参数** end-to-end——尺度间 AR × 尺度内 AR。  
- 视频类似：先少帧／模糊，再变清晰（课堂提 Nano Banana Video 等）。

## 7. 离散 Token 的天花板与 Continuous Token

![离散量化限制画质上限](../slides/19_discrete_token_ceiling.webp)

![Continuous Token：向量值 Token](../slides/20_continuous_tokens.webp)

画质要求升高后，离散码本成瓶颈：失真来自 **Token 表示力**，不是接龙模型不够大。蒙娜丽莎经某 16×16、8192 码本 tokenizer 还原：脸歪、皱纹怪——「一两年前可接受，今天不行」。

**Continuous Token**：每个 token 是 **实数向量**（如 16 维），不再是整数 ID。表示力大增，往返可近乎保真。近期文献说「Token」时，**常已默认 continuous**。

**FID** 曲线（越小越好，一种 perceptual 指标）：离散线随模型变大易饱和；连续线（红／黄）可继续降。同文常显示 **Random／MaskGIT 顺序优于纯 Raster**。

## 8. 连续目标为何难接龙：MSE 对不上分布

![MSE 把分布压成单点均值](../slides/21_mse_fails_for_distribution.webp)

离散时：输出词表分布，与 one-hot 真值算 **Cross-Entropy**——天然对齐 **分布**。

连续时：若只用 **MSE** 贴近「某一个」连续 token 真值——假设答案唯一。真实世界同一文字条件对应 **整团可能向量（分布）**。

**双头狗直觉**：有时真值是「绿向量狗」、有时是「红向量狗」。MSE 最优常是绿红 **均值**——画出双头怪；绿对、红对，混合却错。

**为何文字模型没事？** 「李宏毅是」后面有时教「演」、有时教「教」。CE 最优是两者各约 0.5 的 **混合分布**；推理时 **按分布取样**，仍得到合法离散 Token，不会吐出一个「演＋教的中间字」。连续空间的「中间」却常是非法／糊图。

因此需要：**让接龙每一步也能输出／对齐一个分布**——这正是 VAE／GAN／Diffusion／Flow 等 **生成模型** 擅长的事。
