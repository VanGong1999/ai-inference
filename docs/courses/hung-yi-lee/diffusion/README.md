# 李宏毅 · 扩散模型 Diffusion Model

先对照三种文生图系统，再分四讲推导 DDPM 的训练目标与采样过程。

1. [扩散模型如何生成图像](01-intro/notes.md) · 逐步去噪与噪声预测
2. [文生图的共同框架](02-common-framework/notes.md) · Stable Diffusion、DALL-E 与 Imagen
3. [DDPM 的训练与生成](03-math-part1/notes.md) · 原理 1/4 · 从 VAE 到扩散模型
4. [最大似然与变分下界](04-math-part2/notes.md) · 原理 2/4 · KL 散度与 ELBO
5. [前向加噪与反向去噪](05-math-part3/notes.md) · 原理 3/4 · 高斯后验与损失函数
6. [采样时为什么还要加噪声](06-math-part4/notes.md) · 原理 4/4 · 随机性与生成结果
