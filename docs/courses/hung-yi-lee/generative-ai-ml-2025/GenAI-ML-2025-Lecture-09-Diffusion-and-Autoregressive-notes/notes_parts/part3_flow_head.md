# 第 9–12 部分：Flow Matching、Generation Head、工程经验、勘误

## 9. 生成模型家族与 Flow Matching 运作

![VAE／GAN／Diffusion／Flow：同一类问题](../slides/22_generative_model_family.webp)

![Flow Matching 被 SD3／Flux／Movie Gen 采用](../slides/23_flow_matching_intro.webp)

把「正确答案」看成 **Target distribution**，易采样噪声（常高斯）看成 **Source distribution**。VAE、GAN、Diffusion、Flow 等外表不同，**问题同类**：学会把 source 样本变成 target 样本。红极一时节点见往年 ML 课（2016 VAE、2018 GAN、2019 Flow、2023 Diffusion 等）。

**Flow Matching**：现常用；**Stable Diffusion 3** 名含 Diffusion 却是 Flow Matching；**Flux** 的 F、**Movie Gen** 等亦然。与 Diffusion **一体两面**（深挖见 NTU 学期课／[MIT Diffusion/Flow 课](https://diffusion.csail.mit.edu/2025/index.html)）。

![指定步数，每步网络输出速度向量](../slides/24_flow_matching_steps.webp)

![网络定义随时间变化的向量场](../slides/25_vector_field_training.webp)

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

![Colab：螺旋目标分布](../slides/26_flow_matching_colab.webp)

![50 步后蓝点→黄点贴合螺线；场随时间变](../slides/27_spiral_demo_result.webp)

课堂演示：先定义 source＝原点附近高斯；target＝两高斯混合或螺旋。Loss 降到约 **2.x～3** 量级通常可用；设 **50 步** 生成，蓝点变成贴合螺线的黄点；动画显示场先「往内吸」再往外旋开——**vector field 随时间变**。

![也可单独用生成模型整图／整组 continuous token](../slides/28_latent_diffusion_standalone.webp)

生成模型 **可单独** 用：整图当超高维向量一次生成（2022 前主流）；或先压成一包 continuous token 再 Diffusion／Flow（**Latent Diffusion**＝Stable Diffusion 核心；细节见 2023 ML 录影）。经 Detokenizer 亦可出图——不一定非要 AR。

## 10. 两条世界线交会：Generation Head

![AR × Generative Model](../slides/29_two_lines_converge.webp)

![每步从噪声采样再经生成式损失对齐分布](../slides/30_ar_plus_gen_model.webp)

接龙要输出 continuous token 时：每步可从 Normal **sample**，再经模型变成「控制目标分布」的量，用 **Diffusion／Flow-matching loss** 让输出分布靠近数据——**AR 骨架＋生成模型损失**。

![大 Transformer 逐步积分太贵](../slides/31_inference_many_iters.webp)

![Generation Head：小网络多步，大模型少调用](../slides/32_generation_head.webp)

**推理痛点**：Flow／Diffusion 要多 iteration。若把庞大 Transformer 本身当 Flow 网络，每出一个 continuous token 就要跑 Transformer **数十～上百次**——不可接受。

**Generation Head**：把「接龙」与「生成式多步积分」拆开——

1. 大 AR 根据已生成结果＋条件输出一个 **条件向量**（不是直接当速度场）。  
2. 从 Normal sample；**小型 head**（几层）在该条件下做 Diffusion／Flow 多步，吐出一个 continuous token。  
3. 该 token 作为下一步 AR 输入；再 sample、再跑 head……

例：*Autoregressive Image Generation Without Vector Quantization*（标题强调：**不再需要 VQ**）用 **Diffusion Head**。到去年年中，「怎么 continuous 接龙」仍是开放问题。

**仍贵**：每个 continuous token 要跑 head **多轮**；整图＝许多 continuous token × 每 token 多 iteration。下一阶段课题：减少 head iteration——关键词 **Rectified Flow、Energy Model** 等，目标甚至 **一步生成**。

![Head 可搭配 MaskGIT 等 AR 技巧](../slides/33_flow_matching_head_maskgit.webp)

**Flow Matching Head**：如年中 **NextStep-1（Next Step One）**——图与文字接龙骨架与课堂观念一致，head 换成 Flow Matching。

Head 可与 **MaskGIT** 等并行／掩码技巧组合。更多应用（屏幕）：

- Generative Audio Language Modeling with Continuous-valued Tokens…  
- Efficient Speech Language Modeling via Energy Distance in Continuous…  
- **VideoMAR**：Autoregressive Video Generation with Continuous Tokens  

![结语：两条线交会](../slides/34_concluding_remarks.webp)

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
