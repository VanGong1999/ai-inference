# 李宏毅 ML Next Step 专题 11：Flow-based Generative Model（基于流的生成模型）

> **课程来源**：李宏毅（Hung-yi Lee）《Machine Learning Next Step》播放列表第 59 集  
> **原视频链接**：https://www.youtube.com/watch?v=uXY18nzdSsM  
> **视频时长**：01:07:52  
> **核心主题**：生成模型四大流派对比、最大似然估计与 KL 散度、雅可比矩阵（Jacobian）与行列式（Determinant）几何直觉、变量代换定理（Change of Variable Theorem）完整推导、Flow-based Model 目标函数与多层串联、Coupling Layer（NICE / Real NVP）、1×1 可逆卷积（GLOW）、人脸潜空间插值与属性操控、Parallel WaveNet / WaveGlow 语音合成应用。

![课程封面 Flow-based Generative Model](slides/01_title_flow_based_generative_model.webp)

---

## 一、课程背景与生成模型四大流派对比

**Flow** 的英文原意是“流动、流”。**Flow-based Generative Model（基于流的生成模型）** 与 GAN、VAE、自回归模型一样，都属于深度生成模型（Generative Model）。虽然它不像 GAN 那么家喻户晓，但在精确密度估计、可逆特征映射以及高质量并行语音合成等领域具有不可替代的优势。

在李宏毅此前的课程录影中，已经介绍过三种主流的生成模型流派（PPT 附参考录影链接：`https://youtu.be/YNUek8ioAJk` 与 `https://youtu.be/8zomhgKrsmQ`）：

1. **Component-by-component Generation（逐元素生成）**，学术界更通用的名称是 **Auto-regressive Model（自回归模型）**，例如逐像素生成宝可梦图片（PixelRNN / PixelCNN）或逐采样点生成语音（WaveNet）。
2. **Variational Auto-encoder（VAE，变分自编码器）**。
3. **Generative Adversarial Network（GAN，生成对抗网络）**。

而本节课介绍的 **Flow-based Model** 正是**第四大类生成模型**。

![生成模型三大既有流派总览](slides/02_generative_models_overview.webp)

### 既有三大生成模型的核心痛点

1. **Auto-regressive Model（自回归模型）的两大缺陷**：
   - **不知道什么是最佳的生成顺序（What is the best order for the components?）**：对于图像这类高维对象，通常只能人为规定从左上角第一个像素开始一行一行（row by row）往右下角生成。但像素之间存在全局依赖关系，为什么一定要从左上角开始、而不是从右下角开始？并没有令人信服的理论答案（而 GAN 是一次性生成整张图，不存在顺序问题）。
   - **串行生成极度缓慢（Slow generation）**：即使对于顺序天然明确的对象（例如语音信号，按时间顺序依次生成第 1、2、3 个采样点），为了让人耳觉得音质真实自然，一秒钟的音频需要数以万计的采样点。以著名的自回归语音模型 **WaveNet** 为例，尽管它合成的声音可以以假乱真，但逐点串行生成慢到无法实用——PPT 引用了研究者 `@hardmaru`（2016 年 9 月 8 日）的推文吐槽：**合成 1 秒钟的音频竟然需要耗时 90 分钟**。
2. **Variational Auto-encoder（VAE）的核心缺陷**：
   - **只优化了对数似然的下界（Optimizing a lower bound）**：VAE 无法直接优化真实的 $\log P_G(x)$，只能转而优化它的一个下界（ELBO）。我们并不知道这个下界与真正想要最大化的目标之间究竟有多大差距。
   - **对比优势**：接下来要讲的 **Flow-based Model 不做任何近似，直接优化真实概率密度的本体**。
3. **Generative Adversarial Network（GAN）的核心缺陷**：
   - **训练极不稳定（Unstable training）**：虽然在图像生成画质上，**GAN 依然是目前（2019 年视角）画质最强的王者**（李宏毅幽默地表示：用别的模型生成图片，“GAN 就笑了”，Flow 在图像质量上还没能真正打败 GAN），但 GAN 的 Generator 与 Discriminator 处于对抗博弈中、优化目标不一致，训练过程非常容易崩坏。
   - **对比优势**：Flow-based Model 没有对抗训练的不稳定性，但它会引入另一类代价——**对网络架构的严格可逆与行列式约束**。

![三大既有生成模型的局限性对比](slides/03_generative_models_limitations.webp)

---

## 二、生成器的概率视角与最大似然目标

回到生成问题的本质：**一个生成器 $G$（Generator）就是一个神经网络，而这个神经网络定义了一个概率分布 $p_G(x)$**。

具体过程如下：
- 从一个极其简单的已知分布 $\pi(z)$（例如标准正态分布 Normal Distribution）中采样一个随机向量 $z$。
- 将 $z$ 输入神经网络 $G$，输出一个高维向量 $x = G(z)$（以人脸生成为例，$x$ 的每一维就是图像的一个像素值）。
- 虽然输入 $z$ 服从简单的正态分布，但经过非线性网络 $G$ 的变换后，输出 $x$ 就会在数据空间中形成一个极其复杂的概率分布 $p_G(x)$。

### 如何衡量 $G$ 的好坏？Maximum Likelihood 与 KL Divergence

假设真实世界的所有人脸图片构成了真实数据分布 $p_{\text{data}}(x)$。直觉上，一个好的生成器应当让 **$p_G(x)$ 与 $p_{\text{data}}(x)$ 越接近越好（as close as possible）**。

常见的训练准则是**最大似然估计（Maximum Likelihood Estimation, MLE）**：
1. 从真实数据分布 $p_{\text{data}}(x)$ 中采样 $m$ 笔真实样本 $\{x^1, x^2, \dots, x^m\}$（例如 $m$ 张真实人脸照片）。
2. 寻找最优生成器 $G^*$，使得这 $m$ 个真实样本在模型分布 $p_G$ 下出现的对数似然总和最大化：

$$G^* = \arg\max_G \sum_{i=1}^{m} \log p_G(x^i) \approx \arg\min_G \mathrm{KL}\!\left(p_{\text{data}} \,\|\, p_G\right)$$

**核心等价结论**：**最大化真实样本的对数似然（Maximum Likelihood），在数学上近似等价于最小化 $p_{\text{data}}$ 与 $p_G$ 之间的 KL 散度（KL Divergence）**，也就是把两个分布拉得尽可能接近。

**问题来了**：因为 $G$ 是一个复杂的深度神经网络，通常我们根本写不出 $p_G(x)$ 的解析表达式，也就无从直接最大化 $\sum_{i=1}^m \log p_G(x^i)$。而 **Flow-based Model 的核心威力，就在于它提供了一套严密的数学方法，可以直接写出并直接优化这个最大似然目标函数**。

![Generator 概率分布与最大似然及 KL 散度目标](slides/04_generator_mle_kl_objective.webp)

---

## 三、数学基础（Math Background）

Flow-based Model 之所以不如其他生成模型流行，很大程度上是因为它不像 GAN 或 Autoencoder 那样可以仅凭纯直觉理解，而是**高度依赖三个核心数学工具**：
1. **Jacobian Matrix（雅可比矩阵）**
2. **Determinant（行列式）**
3. **Change of Variable Theorem（变量代换定理）**

### 3.1 Jacobian Matrix（雅可比矩阵）

假设有一个函数 $f$，输入向量 $z = \begin{bmatrix} z_1 \\ z_2 \end{bmatrix}$，输出向量 $x = \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$，满足 $x = f(z)$。（一般情形下输入输出维度可以不同，但为后续可逆生成模型铺垫，这里先假设维度相同，可把 $f$ 直接想象成生成器 $G$。）

**定义**：函数 $f$ 的 **Jacobian 矩阵 $J_f$**，就是将**所有输出分量对所有输入分量两两求偏微分**后收集组成的矩阵。排列规则为：
- **不同的行（row）对应不同的输出变量**（分子为 $x_1, x_2, \dots$）；
- **不同的列（column）对应不同的输入变量**（分母为 $z_1, z_2, \dots$）。

$$J_f = \begin{bmatrix} \dfrac{\partial x_1}{\partial z_1} & \dfrac{\partial x_1}{\partial z_2} \\[8pt] \dfrac{\partial x_2}{\partial z_1} & \dfrac{\partial x_2}{\partial z_2} \end{bmatrix}$$

#### 具体例子与互逆性质

假设正向映射 $x = f(z)$ 为：

$$\begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} z_1 + z_2 \\ 2 z_1 \end{bmatrix} = f\!\left(\begin{bmatrix} z_1 \\ z_2 \end{bmatrix}\right)$$

逐项求偏导即可得到正向 Jacobian：

$$J_f = \begin{bmatrix} \dfrac{\partial (z_1+z_2)}{\partial z_1} & \dfrac{\partial (z_1+z_2)}{\partial z_2} \\[8pt] \dfrac{\partial (2z_1)}{\partial z_1} & \dfrac{\partial (2z_1)}{\partial z_2} \end{bmatrix} = \begin{bmatrix} 1 & 1 \\ 2 & 0 \end{bmatrix}$$

现在考虑其**逆函数** $z = f^{-1}(x)$，输入变为 $x$、输出变为 $z$：

$$\begin{bmatrix} z_1 \\ z_2 \end{bmatrix} = \begin{bmatrix} x_2 / 2 \\ x_1 - x_2 / 2 \end{bmatrix} = f^{-1}\!\left(\begin{bmatrix} x_1 \\ x_2 \end{bmatrix}\right)$$

同理，逆函数的 Jacobian 矩阵 $J_{f^{-1}}$ 为：

$$J_{f^{-1}} = \begin{bmatrix} \dfrac{\partial z_1}{\partial x_1} & \dfrac{\partial z_1}{\partial x_2} \\[8pt] \dfrac{\partial z_2}{\partial x_1} & \dfrac{\partial z_2}{\partial x_2} \end{bmatrix} = \begin{bmatrix} 0 & 1/2 \\ 1 & -1/2 \end{bmatrix}$$

将两者相乘验证：

$$J_f \cdot J_{f^{-1}} = \begin{bmatrix} 1 & 1 \\ 2 & 0 \end{bmatrix} \begin{bmatrix} 0 & 1/2 \\ 1 & -1/2 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = I$$

**关键结论**：**如果 $f$ 与 $f^{-1}$ 互为逆函数，那么它们的雅可比矩阵 $J_f$ 与 $J_{f^{-1}}$ 也互为逆矩阵**，即 $J_f \cdot J_{f^{-1}} = I$（$J_{f^{-1}} = (J_f)^{-1}$）。

![Jacobian Matrix 定义、正逆函数示例与互逆性质](slides/05_jacobian_matrix_and_inverse.webp)

---

### 3.2 Determinant（行列式）的代数性质与几何意义

**Determinant（行列式）** 是作用在**方阵（square matrix）**上的一种运算，输出一个**标量（scalar）**，用来刻画矩阵的关键信息：

- **$2 \times 2$ 矩阵**：对于 $A = \begin{bmatrix} a & b \\ c & d \end{bmatrix}$，有 $\det(A) = ad - bc$。
- **$3 \times 3$ 矩阵**：对于 $A = \begin{bmatrix} a_1 & a_2 & a_3 \\ a_4 & a_5 & a_6 \\ a_7 & a_8 & a_9 \end{bmatrix}$，有

$$\det(A) = a_1 a_5 a_9 + a_2 a_6 a_7 + a_3 a_4 a_8 - a_3 a_5 a_7 - a_2 a_4 a_9 - a_1 a_6 a_8$$

#### 关键代数性质（互逆矩阵行列式互为倒数）

对任意可逆方阵 $A$，有：

$$\det(A) = \frac{1}{\det(A^{-1})}$$

结合前面 $J_f$ 与 $J_{f^{-1}}$ 互为逆矩阵的结论，立刻得到 Flow 模型中反复使用的核心等式：

$$\det(J_f) = \frac{1}{\det(J_{f^{-1}})}$$

![Determinant 代数公式与互逆矩阵行列式倒数性质](slides/06_determinant_formula_and_inverse_property.webp)

#### 关键几何意义：高维空间中的“体积（面积）”

许多线性代数教科书只给行列式的计算公式而不讲几何意义，但**理解其几何意义是看懂变量代换定理的关键**：

- **2D（$2\times 2$ 矩阵）**：把矩阵的两行 $(a, b)$ 和 $(c, d)$ 看作二维平面上的两个向量，**$|\det(A)|$ 就是这两个向量所张成的平行四边形的面积**。
- **3D（$3\times 3$ 矩阵）**：把矩阵的三行 $(a_1, a_2, a_3)$、$(a_4, a_5, a_6)$、$(a_7, a_8, a_9)$ 看作三维空间中的三个向量，**$|\det(A)|$ 就是这三个向量所张成的平行六面体的体积**。
- **高维推广**：对于 $N \times N$ 矩阵，**$|\det(A)|$ 代表 $N$ 个行向量在高维空间中所张成的超平行多面体的“高维体积”**。之所以必须加**绝对值**，是因为行列式计算结果本身可正可负，而面积与体积必须为非负数。

![Determinant 的几何意义：平行四边形面积与平行六面体体积](slides/07_determinant_geometric_meaning.webp)

---

### 3.3 Change of Variable Theorem（变量代换定理）

**核心问题**：已知随机变量 $z$ 服从分布 $\pi(z)$，经过确定性可逆函数 $x = f(z)$ 映射后得到新的随机变量 $x$（其分布记为 $p(x)$）。对于输入空间中的某一点 $z'$ 及其映射后的对应点 $x' = f(z')$，**概率密度值 $\pi(z')$ 与 $p(x')$ 之间究竟存在什么精确关系？**

只要能写出这种关系，我们就能从已知的生成器输入分布 $\pi(z)$ 和网络 $G$，直接解析算出生成器输出分布 $p_G(x)$！

![Change of Variable Theorem 问题定义](slides/08_change_of_variable_problem.webp)

#### 第一步：1D 均匀分布直觉示例

设 $\pi(z)$ 是区间 $[0, 1]$ 上的均匀分布（Uniform Distribution）：在 $[0,1]$ 内概率密度恒为常数，其余位置为 $0$。因为概率密度函数（PDF）的总积分必须等于 $1$（$\int \pi(z)\,dz = 1$），底边长为 $1$，所以高度必为 $1$。

现在施加线性变换 $x = f(z) = 2z + 1$：
- 原来 $z=0$ 映射到 $x=1$，$z=1$ 映射到 $x=3$，分布范围从 $[0, 1]$ 被拉伸为 $[1, 3]$。
- 变换后仍然是均匀分布，且总积分仍必须满足 $\int p(x)\,dx = 1$。
- 因为**底边长度变为原来的 2 倍**（从 $1$ 变为 $2$），为了保持矩形面积恒等于 $1$，**高度必然缩小为原来的 $\frac{1}{2}$**（从 $1$ 变为 $0.5$）。

因此，任意对应点都满足：$p(x') = \frac{1}{2}\pi(z')$。

![1D 均匀分布线性变换示例](slides/09_change_of_variable_1d_uniform.webp)

#### 第二步：1D 一般分布的微元推导

现在考虑任意形状的 1D 分布 $\pi(z)$ 与任意一般可逆函数 $x = f(z)$：
1. 在 $z'$ 附近取一个极小的区间 $[z', z' + \Delta z]$，经过 $f$ 映射到 $x'$ 附近的微元区间 $[x', x' + \Delta x]$。
2. 当 $\Delta z$ 足够小时，两段极窄区间内的概率密度都可以近似看作**均匀分布**（常数高度分别为 $\pi(z')$ 和 $p(x')$）。
3. 落入蓝色区间 $[z', z'+\Delta z]$ 的所有概率质量，经过映射后全部落入绿色区间 $[x', x'+\Delta x]$，因此**蓝色方块与绿色方块必须具有完全相同的面积（概率质量守恒）**：

$$p(x')\,\Delta x = \pi(z')\,\Delta z \implies p(x') = \pi(z')\,\frac{\Delta z}{\Delta x}$$

4. 令 $\Delta z, \Delta x \to 0$，差分比化为导数：

$$p(x') = \pi(z')\,\frac{dz}{dx}$$

5. **为什么必须加绝对值？**  
   导数 $\frac{dz}{dx}$ 可正可负：如果 $f$ 是单调递增的（$z$ 增大时 $x$ 也增大），则 $\frac{dz}{dx} > 0$；但如果 $f$ 是单调递减的（$z$ 增大时 $x$ 反而减小，即区间左右翻转），则 $\frac{dz}{dx} < 0$。然而无论区间是否翻转，概率密度高度的缩放比例只与区间长度比有关，且概率密度不能为负。因此必须加上绝对值：

$$p(x') = \pi(z')\left|\frac{dz}{dx}\right|$$

![1D 一般分布微元推导与加绝对值的原因](slides/10_change_of_variable_1d_general.webp)

#### 第三步：2D 几何直觉与完整代数推导（可自然推广至任意 $D$ 维）

现在假设 $z = (z_1, z_2)^T$ 和 $x = (x_1, x_2)^T$ 都是二维向量，$x = f(z)$：

1. **微元映射**：在 $z'$ 附近取一个边长为 $\Delta z_1$、$\Delta z_2$ 的微小蓝色正方形（面积为 $\Delta z_1 \Delta z_2$），其内部密度近似恒为 $\pi(z')$。经过 $f$ 映射后，该蓝色正方形在 $x$ 空间中变成一个绿色平行四边形（内部密度近似恒为 $p(x')$）。
2. **用偏增量表示平行四边形两条邻边向量**：
   - 当 $z_1$ 变动 $\Delta z_1$（$z_2$ 不变）时，映射到 $x$ 空间产生的位移向量记为 $(\Delta x_{11}, \Delta x_{21})$，其中 $\Delta x_{11}$ 表示 $z_1$ 改变引起的 $x_1$ 改变量，$\Delta x_{21}$ 表示 $z_1$ 改变引起的 $x_2$ 改变量。
   - 当 $z_2$ 变动 $\Delta z_2$（$z_1$ 不变）时，映射到 $x$ 空间产生的位移向量记为 $(\Delta x_{12}, \Delta x_{22})$，其中 $\Delta x_{12}$ 表示 $z_2$ 改变引起的 $x_1$ 改变量，$\Delta x_{22}$ 表示 $z_2$ 改变引起的 $x_2$ 改变量。
3. **利用行列式几何意义写出概率质量守恒**：  
   绿色平行四边形的面积正好等于这两条邻边向量作为行所构成矩阵的行列式绝对值 $\left|\det\begin{bmatrix} \Delta x_{11} & \Delta x_{21} \\ \Delta x_{12} & \Delta x_{22} \end{bmatrix}\right|$。在第三维（垂直于纸面方向）上乘以各自的概率密度高度，两侧“体积（概率质量）”必须相等：

$$p(x') \left|\det\begin{bmatrix} \Delta x_{11} & \Delta x_{21} \\ \Delta x_{12} & \Delta x_{22} \end{bmatrix}\right| = \pi(z')\,\Delta z_1 \Delta z_2$$

![2D 变量代换定理的几何映射与面积守恒](slides/11_change_of_variable_2d_geometry.webp)

4. **五步代数化简（极其严谨的线性代数步骤）**：
   - **Step 1**：将 $\Delta z_1 \Delta z_2$ 除到等式左边：
     $$p(x') \left|\frac{1}{\Delta z_1 \Delta z_2} \det\begin{bmatrix} \Delta x_{11} & \Delta x_{21} \\ \Delta x_{12} & \Delta x_{22} \end{bmatrix}\right| = \pi(z')$$
   - **Step 2**：根据行列式按行线性性质（**注意：把标量乘进 $N\times N$ 矩阵的每一行会让行列式变为 $c^N$ 倍，而不是 $c$ 倍！因此这里是将 $\Delta z_1$ 只除进第一行、将 $\Delta z_2$ 只除进第二行**，不能上下两行都同时除 $\Delta z_1 \Delta z_2$）：
     $$p(x') \left|\det\begin{bmatrix} \Delta x_{11}/\Delta z_1 & \Delta x_{21}/\Delta z_1 \\ \Delta x_{12}/\Delta z_2 & \Delta x_{22}/\Delta z_2 \end{bmatrix}\right| = \pi(z')$$
   - **Step 3**：令 $\Delta z_1, \Delta z_2 \to 0$，各项比值变为偏微分：
     $$p(x') \left|\det\begin{bmatrix} \partial x_1/\partial z_1 & \partial x_2/\partial z_1 \\ \partial x_1/\partial z_2 & \partial x_2/\partial z_2 \end{bmatrix}\right| = \pi(z')$$
   - **Step 4**：利用线性代数性质**“矩阵转置（Transpose）不改变其行列式的值”**，对矩阵取转置，使其正好化为标准 Jacobian 矩阵 $J_f$ 的形式：
     $$p(x') \left|\det\begin{bmatrix} \partial x_1/\partial z_1 & \partial x_1/\partial z_2 \\ \partial x_2/\partial z_1 & \partial x_2/\partial z_2 \end{bmatrix}\right| = \pi(z')$$
   - **Step 5**：将 $\left|\det(J_f)\right|$ 移到右边，并利用前文性质 $\det(J_{f^{-1}}) = \frac{1}{\det(J_f)}$，得到 **Change of Variable Theorem 的两个等价核心公式**：

$$\boxed{p(x') \left|\det(J_f)\right| = \pi(z')} \iff \boxed{p(x') = \pi(z') \left|\frac{1}{\det(J_f)}\right| = \pi(z') \left|\det(J_{f^{-1}})\right|}$$

李宏毅总结道：即便前面细节一时没消化完，**也务必牢记这两个核心公式**——只要 $z$ 经过函数 $f$ 变为 $x$，两者的概率密度之间就恰好相差一个 Jacobian 行列式的绝对值。

![2D 变量代换定理完整五步代数推导](slides/12_change_of_variable_2d_derivation.webp)

---

## 四、Flow-based Model 的核心公式、两大约束与多层串联

### 4.1 将变量代换定理套入 Generator 与两大刚性约束

回到生成模型：我们要最大化真实数据 $\{x^1, \dots, x^m\}$ 的对数似然 $G^* = \arg\max_G \sum_{i=1}^m \log p_G(x^i)$。把变量代换定理直接套在生成器 $x = G(z)$ 上，立即得到单样本 $x^i$ 的精确概率密度：

$$p_G(x^i) = \pi(z^i) \left|\det(J_{G^{-1}})\right|, \qquad \text{其中 } z^i = G^{-1}(x^i)$$

两边同时取对数，得到 **Flow-based Model 的核心训练目标**：

$$\log p_G(x^i) = \log \pi\!\left(G^{-1}(x^i)\right) + \log \left|\det\!\left(J_{G^{-1}}\right)\right|$$

为了能够用梯度上升法直接最大化这个目标函数，网络 $G$ 必须同时满足**两大极其严格的架构约束**：

1. **必须能够高效计算 $\det(J_G)$（或 $\det(J_{G^{-1}})$）**：如果输入输出是 $1000$ 维向量，Jacobian 矩阵就是 $1000 \times 1000$ 的方阵，一般方阵求行列式的计算复杂度高达 $O(D^3)$，直接算根本算不动。因此必须精心设计网络，使其 Jacobian 行列式非常容易计算。
2. **必须存在且能够容易计算逆函数 $G^{-1}$**：正向算 $G(z)$ 很容易，但一般深度神经网络（如含激活函数、池化、降维层）根本不可逆。
   - **重要推论（维度强制相等）**：**为了使 $G$ 可逆，输入隐变量 $z$ 与输出数据 $x$ 的维度必须完全一致！** 例如要生成 $100 \times 100 \times 3$ 的 RGB 图像，输入噪声 $z$ 也必须是 $100 \times 100 \times 3$（维度相同是可逆的必要条件，虽然不是充分条件）。
   - **与 GAN / VAE 的本质差异**：GAN 和 VAE 通常输入一个低维潜向量 $z$（如 100 维），再解码成高维图像 $x$；而 Flow-based Model 的 $z$ 与 $x$ 必须同维，李宏毅也坦言这在表示压缩角度看“有点奇怪”，是换取精确可逆性的固有代价。

![Flow-based Model 目标函数与两大刚性架构约束](slides/13_flow_based_model_objective_and_constraints.webp)

---

### 4.2 多层串联：“一個 G 不夠，你有加第二個嗎？”

既然必须对 $G$ 的网络架构施加如此苛刻的限制（既要容易求逆又要容易算行列式），那么**单个 $G$ 的表达能力必然非常有限**，无法一步把简单的正态分布 $\pi(z)$ 扭曲成复杂的人脸分布 $p_{\text{data}}(x)$。

解决办法非常直接：**把 $K$ 个可逆生成器串联起来！**
- 简单先验分布 $\pi(z)$ 经过 $G_1$ 变为稍微复杂一点的分布 $p_1(x)$；
- $p_1(x)$ 再经过 $G_2$ 变为更复杂的 $p_2(x)$；
- 如此一路串联 $G_1 \to G_2 \to \dots \to G_K$，就像**一条流动的河流（Flow）**一样逐步将简单分布流变成复杂分布——这正是 **Flow-based Model** 名字的由来！

反复应用变量代换定理与链式法则，各阶段的概率密度依次为：

$$p_1(x^i) = \pi(z^i)\left|\det\!\left(J_{G_1^{-1}}\right)\right|$$

$$p_2(x^i) = \pi(z^i)\left|\det\!\left(J_{G_1^{-1}}\right)\right|\left|\det\!\left(J_{G_2^{-1}}\right)\right|$$

$$\vdots$$

$$p_K(x^i) = \pi(z^i)\prod_{h=1}^{K}\left|\det\!\left(J_{G_h^{-1}}\right)\right|, \qquad \text{其中 } z^i = G_1^{-1}\!\left(G_2^{-1}\!\left(\cdots G_K^{-1}(x^i)\right)\right)$$

两边取对数，乘法变为加法，得到 **$K$ 层 Flow 模型的完整最大化目标**：

$$\log p_K(x^i) = \log \pi(z^i) + \sum_{h=1}^{K} \log \left|\det\!\left(J_{G_h^{-1}}\right)\right| \quad \longrightarrow \quad \textbf{Maximize}$$

![多层可逆生成器串联与对数似然累加公式](slides/14_stacking_multiple_generators.webp)

---

### 4.3 实际训练机制与两项之间的博弈制衡（What you actually do?）

仔细观察目标函数 $\log p_G(x^i) = \log\pi(G^{-1}(x^i)) + \log|\det(J_{G^{-1}})|$，会发现公式里**从头到尾只出现了 $G^{-1}$，根本没有出现 $G$**！

因此，**Flow-based Model 的实际工作方式是：训练阶段我们实际训练的是 $G^{-1}$（从真实数据 $x^i$ 映射到隐变量 $z^i$）；训练完成后，在生成（推理）阶段把 $G^{-1}$ 倒过来变成 $G$，从标准正态分布采样 $z$ 输入 $G$ 即可生成新样本 $x$。**

#### 目标函数两项之间的核心制衡机制（极其重要的直觉！）

为什么要同时存在这两项？少掉第二项会发生什么灾难？

1. **第一项 $\log\pi(G^{-1}(x^i))$ 的拉扯（向原点坍缩）**：  
   因为先验 $\pi(z)$ 是标准正态分布（均值为 $0$），密度在零向量 $z = \mathbf{0}$ 处达到全局最大。如果只最大化第一项，$G^{-1}$ 就会偷懒把所有输入样本 $x^i$ 通通映射成零向量（$z^i \equiv \mathbf{0}$），模型彻底退化坍缩。
2. **第二项 $\log|\det(J_{G^{-1}})|$ 的反制（防止坍缩、维持体积）**：  
   如果 $G^{-1}$ 真的把所有输入 $x^i$ 都恒定映射为零向量，那么无论输入 $x^i$ 怎么变化，输出 $z^i$ 都纹丝不动——这意味着输出对输入的全部偏导数都为 $0$，即 **$J_{G^{-1}}$ 变成零矩阵**！于是 $\det(J_{G^{-1}}) = 0$，代入对数得到：
   $$\log\left|\det(J_{G^{-1}})\right| = \log 0 = -\infty$$
   这会给最大化目标带来**负无穷大的毁灭性惩罚**！

因此，**第一项把所有真实样本的隐编码往高斯分布高密度区域（原点附近）拉拢，而第二项则强迫映射保持局部空间体积、禁止把不同样本压扁到同一点**。两项相互博弈制衡，最终迫使 $G^{-1}$ 将真实数据分布精确地“铺平”成标准正态分布。

![实际训练 G^-1 的流程与两项制衡机制](slides/15_actual_training_g_inverse_and_tradeoff.webp)

---

## 五、可逆网络结构设计（一）：Coupling Layer（NICE / Real NVP）

既然 $G$ 必须同时满足“容易求逆”和“容易算 Jacobian 行列式”，具体该怎么设计网络层？第一个最经典的基石结构是 **Coupling Layer（耦合层）**，先后被提出并应用于两篇里程碑论文：**NICE**（`https://arxiv.org/abs/1410.8516`）与 **Real NVP**（`https://arxiv.org/abs/1605.08803`）。

### 5.1 正向变换结构

将 $D$ 维输入向量 $z$ 拆分为前半段（前 $d$ 维，$i \le d$）与后半段（后 $D - d$ 维，$i > d$），对应输出向量 $x$ 也同样分为两段：

1. **前半段（$i \le d$）直接原样复制（Copy）**：
   $$x_i = z_i \qquad (i = 1, \dots, d)$$
2. **用前半段生成仿射变换参数 $\beta, \gamma$**：  
   把前 $d$ 维向量 $z_{1:d}$ 分别送入两个神经网络 $F$ 和 $H$，输出两个维度均为 $D - d$ 的向量：
   - 缩放系数 $\beta_{d+1}, \dots, \beta_D = F(z_{1:d})$
   - 平移系数 $\gamma_{d+1}, \dots, \gamma_D = H(z_{1:d})$
   - **极其关键的自由度**：**这里的 $F$ 和 $H$ 可以是任意复杂的神经网络（“要多複雜都可以”）——可以叠十层八层深层网络、可以用 CNN、完全不需要可逆！**
3. **后半段（$i > d$）做逐元素仿射变换**：  
   将后半段输入 $z_{d+1:D}$ 与 $\beta$ 做逐元素相乘（$\odot$），再加上 $\gamma$：
   $$x_i = \beta_i z_i + \gamma_i \qquad (i = d+1, \dots, D)$$

![Coupling Layer 正向计算结构（NICE / Real NVP）](slides/16_coupling_layer_forward.webp)

---

### 5.2 逆向计算（无需对 $F, H$ 求逆！）

现在假设已知输出 $x$，要反推出输入 $z = G^{-1}(x)$：

1. **前半段直接复制**：因为正向是直接 copy，所以逆向也直接复制：
   $$z_i = x_i \qquad (i \le d)$$
2. **正向运行同一个 $F$ 和 $H$**：既然 $z_{1:d}$ 已经完全还原出来了，直接把它**正向**送入 $F$ 和 $H$，就能重新算出完全相同的 $\beta_{d+1:D}$ 与 $\gamma_{d+1:D}$——**全程完全不需要计算 $F^{-1}$ 或 $H^{-1}$**！这就是为什么 $F$ 和 $H$ 可以任意复杂的原因。
3. **后半段直接解一元一次方程**：
   $$z_i = \frac{x_i - \gamma_i}{\beta_i} \qquad (i > d)$$

![Coupling Layer 逆向计算流程](slides/17_coupling_layer_inverse.webp)

---

### 5.3 Jacobian 矩阵与行列式的高效计算

写出整个 Coupling Layer 的 $D \times D$ Jacobian 矩阵 $J_G$，按前 $d$ 维和后 $D-d$ 维分成四个子块：

$$J_G = \begin{bmatrix} \dfrac{\partial x_{1:d}}{\partial z_{1:d}} & \dfrac{\partial x_{1:d}}{\partial z_{d+1:D}} \\[10pt] \dfrac{\partial x_{d+1:D}}{\partial z_{1:d}} & \dfrac{\partial x_{d+1:D}}{\partial z_{d+1:D}} \end{bmatrix} = \begin{bmatrix} I_{d\times d} & \mathbf{0} \\[6pt] \text{I don't care} & \mathrm{diag}(\beta_{d+1}, \dots, \beta_D) \end{bmatrix}$$

逐块剖析：
- **左上角（$I$，单位矩阵）**：因为 $x_1 = z_1, \dots, x_d = z_d$，只有主对角线偏导为 $1$，其余全为 $0$。
- **右上角（$\mathbf{0}$，零矩阵）**：因为 $x_{1:d}$ 完全由 $z_{1:d}$ 复制而来，改变后半段 $z_{d+1:D}$ 丝毫不会影响 $x_{1:d}$，偏导全为 $0$。
- **左下角（I don't care）**：因为 $F$ 和 $H$ 可以极其复杂，改变 $z_{1:d}$ 会通过 $F, H$ 极其复杂地影响 $x_{d+1:D}$。**但我们根本不在乎它长什么样！** 因为根据线性代数分块三角矩阵性质：当左上角是单位阵 $I$ 且右上角是零矩阵 $\mathbf{0}$ 时，**整个大矩阵的行列式恒等于右下角子块的行列式**，左下角压根不参与行列式计算！
- **右下角（Diagonal，对角矩阵）**：因为 $x_i = \beta_i z_i + \gamma_i$（$i > d$），且 $\beta_i, \gamma_i$ 仅依赖前半段 $z_{1:d}$，所以 $x_{d+1}$ 只与 $z_{d+1}$ 有关、$x_D$ 只与 $z_D$ 有关，非对角线偏导全为 $0$，主对角线元素恰好就是 $\frac{\partial x_i}{\partial z_i} = \beta_i$。

而对角矩阵的行列式就是**主对角线元素直接连乘**：

$$\det(J_G) = \frac{\partial x_{d+1}}{\partial z_{d+1}} \cdot \frac{\partial x_{d+2}}{\partial z_{d+2}} \cdots \frac{\partial x_D}{\partial z_D} = \beta_{d+1}\beta_{d+2}\cdots\beta_D = \prod_{i=d+1}^{D} \beta_i$$

计算复杂度瞬间从一般矩阵的 $O(D^3)$ 降到了极速的 **$O(D)$**！

![Coupling Layer 分块 Jacobian 矩阵与行列式计算](slides/18_coupling_layer_jacobian_and_det.webp)

---

### 5.4 多层交替堆叠（Stacking）与图像划分策略

#### 为什么必须交替翻转 Copy 方向？

如果把多个 Coupling Layer 简单顺次堆叠，每一层都固定把上半部分直接复制过去，就会出现一个荒谬的后果：**第一层复制、第二层复制、第三层还复制……最终输出图像的前半部分从头到尾什么变换都没做，直接就是原始输入的高斯白噪声！**

**正确做法（Stacking 技巧）**：**在相邻层之间交替交换“复制”与“变换”的两半**——第 1 层复制上半段、变换下半段；第 2 层改为复制下半段、变换上半段；第 3 层再复制上半段、变换下半段……这样原始高斯噪声在每一层之后都会经历非线性变换，所有维度都能充分交互。

![Coupling Layer 交替堆叠示意图](slides/19_coupling_layer_stacking.webp)

#### 针对图像的两种维度拆分方式

在图像生成任务中，如何把一张图片拆成“一半 copy、一半 transform”？Real NVP 提出了两种经典划分方式，**实战中通常交替使用**：
1. **棋盘格空间划分（Checkerboard Splitting）**：按像素的纵轴索引与横轴索引之和的奇偶性划分——例如某层对“横+纵=偶数”的像素做 copy、“奇数”像素做变换，下一层反过来对“奇数”像素做 copy、“偶数”像素做变换。
2. **通道划分（Channel-wise Splitting）**：一张彩色图像通常有 RGB 三个通道（或特征图多通道），直接挑选其中一部分通道做 copy、另一部分通道做变换，各层轮换不同通道。

![Coupling Layer 图像棋盘格与通道划分策略](slides/20_coupling_layer_image_splitting.webp)

---

## 六、可逆网络结构设计（二）：1×1 Invertible Convolution（GLOW）

NICE（2014）与 Real NVP（2016）在深度学习快速迭代的社区里已经算是“上古时代”的工作，真正让 Flow-based Model 在 2018 年重新引爆关注的，是 OpenAI 提出的 **GLOW**（`https://arxiv.org/abs/1807.03039`）。尽管 GLOW 的图像生成画质仍略逊于同期最强的 GAN，但它证明了**“不用 GAN 居然也能生成如此逼真清晰的高分辨率人脸”**。

除了 Coupling Layer 之外，GLOW 引入了另一个极其巧妙的可逆层：**1×1 Invertible Convolution（$1\times 1$ 可逆卷积）**。

### 6.1 原理与自动通道置乱（Channel Shuffle）

对于一张由许多像素组成的图像，每个像素位置都有 RGB 3 个通道值（一个 3 维向量）。**$1\times 1$ 卷积的做法是：用一个共享的 $3\times 3$ 矩阵 $W$，分别乘以每个像素位置上的 3 维向量，输出对应位置上新的 3 维向量**（所有像素共享同一个 $W$）。

#### $W$ 的核心作用：可学习的通道排列组合

相比 Real NVP 手工规定每层怎么翻转通道，GLOW 中的 $W$ 是**自动学习出来的**。它天然包含了“通道置乱（Channel Shuffle）”的能力：例如，假设学出来的 $W$ 是一个置换矩阵：

$$\begin{bmatrix} 3 \\ 1 \\ 2 \end{bmatrix} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix} \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}$$

这等价于把原来的第 3 通道换到第 1 通道、第 1 通道换到第 2 通道、第 2 通道换到第 3 通道。有了可学习的 $1\times 1$ 卷积后，**Coupling Layer 就可以固定每次都 copy 前几个通道，把“如何交换与混合通道”的决策完全交给 $W$ 自己去学**。

#### 可逆性讨论

只要 $3\times 3$ 矩阵 $W$ 本身可逆，整个 $1\times 1$ 卷积层就是可逆的（每个像素乘 $W^{-1}$ 即可还原），且 $3\times 3$ 矩阵的逆有现成的解析公式，极易计算。

- **课堂细节（李宏毅的思考）**：既然 $W$ 是梯度训练出来的，怎么保证它训练完依然可逆？GLOW 论文在初始化时特意用随机正交（可逆）矩阵初始化 $W$，但未强制约束训练中永不奇异。李宏毅指出一个很直观的事实：**随机矩阵不可逆的概率几乎为零**——因为矩阵不可逆的唯一条件是 $\det(W)$ 恰好精确等于 $0$，而只要 $\det(W)$ 是任何非零实数都可逆，因此在连续参数空间中梯度更新极难正好踩到 $\det(W)=0$（且目标函数里的 $\log|\det(W)|$ 在 $\det(W)\to 0$ 时也会趋向 $-\infty$ 自动排斥奇异点）。

![1x1 Convolution 原理与通道置乱示例（GLOW）](slides/21_1x1_convolution_glow_channel_shuffle.webp)

---

### 6.2 单像素 Jacobian 推导

先看单个像素位置的映射 $x = f(z) = Wz$，展开为：

$$\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} = \begin{bmatrix} w_{11} & w_{12} & w_{13} \\ w_{21} & w_{22} & w_{23} \\ w_{31} & w_{32} & w_{33} \end{bmatrix} \begin{bmatrix} z_1 \\ z_2 \\ z_3 \end{bmatrix}$$

逐项求偏导（例如 $\frac{\partial x_1}{\partial z_1} = w_{11}, \frac{\partial x_1}{\partial z_2} = w_{12}, \dots$），立刻得出：**单像素 $1\times 1$ 卷积的 Jacobian 矩阵就是 $W$ 本身**！

$$J_f = \begin{bmatrix} \partial x_1/\partial z_1 & \partial x_1/\partial z_2 & \partial x_1/\partial z_3 \\ \partial x_2/\partial z_1 & \partial x_2/\partial z_2 & \partial x_2/\partial z_3 \\ \partial x_3/\partial z_1 & \partial x_3/\partial z_2 & \partial x_3/\partial z_3 \end{bmatrix} = W$$

![1x1 Convolution 单像素 Jacobian 推导](slides/22_1x1_convolution_pixel_jacobian.webp)

---

### 6.3 整图块对角 Jacobian 与行列式计算

现在把视角扩大到分辨率为 $d \times d$（共 $d \times d$ 个像素位置）的整张 3 通道图像：
- 因为 $1\times 1$ 卷积只在**同一个空间位置**的 3 个通道内部做线性变换，**第 $a$ 个像素的输入与第 $b$ 个像素（$a \neq b$）的输出之间毫无关系，偏导全为 $0$**。
- 因此，整张图像的超大 $(3d^2) \times (3d^2)$ Jacobian 矩阵是一个极其稀疏的**块对角矩阵（Block Diagonal Matrix）**：主对角线上依次排列着 $d \times d$ 个完全相同的 $3\times 3$ 矩阵 $W$，其余非对角块全为 $0$！

根据线性代数块对角矩阵的行列式性质，整层 $1\times 1$ 卷积的 Jacobian 行列式直接等于各对角块行列式的乘积：

$$\det(J_G) = \big(\det(W)\big)^{d \times d}$$

取对数后甚至更简单：$\log|\det(J_G)| = (d \times d) \cdot \log|\det(W)|$。由于 $W$ 只是 $3\times 3$ 的小矩阵（一般情形为 $C\times C$ 通道数），计算 $\det(W)$ 轻而易举！

![1x1 Convolution 整图块对角 Jacobian 与行列式公式](slides/23_1x1_convolution_full_block_diagonal_det.webp)

---

## 七、经典应用与实验演示：OpenAI GLOW 与语音合成

### 7.1 OpenAI GLOW Demo —— 人脸潜在空间插值

OpenAI 为 GLOW 制作了交互式网页 Demo（`https://openai.com/blog/glow/`）。利用 Flow 模型**天然同时拥有精确的 $G^{-1}$（编码）与 $G$（生成）**这一独特优势，可以直接对任意真实人脸做潜空间编辑（而普通 GAN 没有现成的精确 $G^{-1}$）：

1. 取两张真实人脸照片（课堂中以林志玲与她的日本丈夫 AKIRA 为例）：
   - 将第一张人脸输入 $G^{-1}$，得到精确隐向量 $z_1 = G^{-1}(x_1)$；
   - 将第二张人脸输入 $G^{-1}$，得到精确隐向量 $z_2 = G^{-1}(x_2)$。
2. 在隐空间中取两者的线性插值中点：$z_{\text{mid}} = 0.5 z_1 + 0.5 z_2$。
3. 将 $z_{\text{mid}}$ 送入生成器 $G$，生成融合后的中间人脸（“他们的小孩可能长什么样”）。

**令人惊艳的语义一致性**：李宏毅特意挑了一张**朝左边看**的脸和一张**朝右边看**的脸，模型在隐空间取平均后，**生成的融合人脸自动变成朝正前方看**（虽然背景一半黑一半白略显奇怪，但人脸朝向与五官结构在隐空间中实现了平滑连续的语义过渡）。

![OpenAI GLOW Demo 人脸潜在空间插值](slides/24_openai_glow_demo_interpolation.webp)

---

### 7.2 OpenAI GLOW Demo —— 属性向量操控：“如何让人笑起来”

如何用 GLOW 把一张表情严肃或“皮笑肉不笑”的脸编辑成自然大笑，或者把黑发变成金发？方法同样依赖精确可逆的 $G^{-1}$ 与 $G$：

1. **计算属性方向向量 $z_{\text{smile}}$**（需要人工标注的数据集）：
   - 收集一批标注为“不笑”的人脸，全部经 $G^{-1}$ 映射到隐空间并求平均向量 $\bar{z}_{\text{no-smile}}$；
   - 收集一批标注为“大笑”的人脸，全部经 $G^{-1}$ 映射到隐空间并求平均向量 $\bar{z}_{\text{smile}}$；
   - 两者相减，得到隐空间中代表“变笑”的语义方向向量：
     $$z_{\text{smile}} = \bar{z}_{\text{smile}} - \bar{z}_{\text{no-smile}}$$
2. **编辑目标人脸**：
   - 将一张待编辑的人脸送入 $G^{-1}$ 得到其隐向量 $z$；
   - 沿微笑方向平移得到新隐向量 $z' = z + z_{\text{smile}}$；
   - 送入 $G(z')$ 生成编辑后的人脸——可以看到原本略显僵硬的表情明显绽放出露齿大笑，牙齿变得洁白清晰。

![OpenAI GLOW Demo 属性操控：如何让人笑起来](slides/25_openai_glow_demo_smile_manipulation.webp)

---

### 7.3 杀手级落地领域：并行高保真语音合成（Parallel WaveNet & WaveGlow）

在课程最后，李宏毅点出了 **Flow-based Model 在工业界最成功、最具实用价值的应用领域——语音合成（Speech Synthesis / Neural Vocoder）**：

- **为什么不用 GAN？** 到课程录制时（2019 年），不知道什么原因，用 GAN 做语音波形合成效果一直非常惨烈、远不如图像领域。
- **为什么不用原始 WaveNet？** 自回归 WaveNet 音质极好，但逐采样点串行生成太慢（1 秒音频需 90 分钟），根本无法线上部署。
- **Flow 模型的破局**：将 Flow 的并行生成能力引入语音合成，诞生了两大经典模型：
  1. **Parallel WaveNet**（`https://arxiv.org/abs/1711.10433`）：利用已训好的自回归 WaveNet 作为 Teacher，通过概率密度蒸馏训练基于 Flow 的并行 WaveNet Student，一次并行将输入噪声 $z_i$ 映射为整段高保真语音波形。
  2. **WaveGlow**（`https://arxiv.org/abs/1811.00002`）：直接结合 GLOW 的核心组件（**Affine Coupling Layer + Invertible 1×1 Convolution**），以上采样后的梅尔频谱图（upsampled mel-spectrogram）作为条件输入，无需 Teacher-Student 蒸馏，直接通过最大似然训练即可实现高质量实时语音合成。

![To Learn More：Parallel WaveNet 与 WaveGlow 架构对比](slides/26_to_learn_more_parallel_wavenet_waveglow.webp)

---

## 八、核心直觉与工程经验

1. **精确最大似然的代价与权衡**：Flow-based Model 解决了 VAE 的下界近似问题和 GAN 的训练不稳定问题，但付出的结构代价是**必须严格可逆且行列式可算**，导致隐变量 $z$ 与输出 $x$ 必须完全同维、参数量与显存开销偏大，且在纯图像生成画质上通常仍略逊于同代 SOTA GAN。选型时应明确需求：**若需要精确概率密度估计（如异常检测、无损压缩）、精确无损反演编码（$x \leftrightarrow z$），或语音波形并行生成，Flow 模型极具优势**。
2. **理解 $\log|\det(J_{G^{-1}})|$ 的“防坍缩体积守恒”直觉**：写代码或调试 Flow 模型时，可以随时监控两项 loss 的动态平衡——$\log\pi(z)$ 把数据往标准高斯分布中心拉，而 $\log|\det(J_{G^{-1}})|$ 防止映射发生奇异坍缩（一旦某个耦合层的缩放系数 $\beta_i \to 0$，log-det 就会炸到 $-\infty$）。因此在工程实现中，**Real NVP / GLOW 通常让网络 $F$ 预测 $\log\beta$（记作 $s$），再取 $\beta = \exp(s)$**，这样既保证了 $\beta_i > 0$ 永不为零、可逆除法绝对安全，又让 $\log|\det(J_G)| = \sum_{i>d} s_i$ 直接相加，数值极其稳定！
3. **Coupling Layer 的灵活性红利**：因为 $F$ 和 $H$ 在正向与逆向中都只需要做前向传播、绝不需要求逆，工程中可以放心地把 ResNet、WaveNet 空洞卷积块（WaveGlow 的 `WN` 模块）、甚至 Transformer / Attention 塞进 $F$ 和 $H$ 中，极大地补偿单层结构限制。
4. **交替拆分与可学习通道混合缺一不可**：单层 Coupling Layer 有一半维度完全恒等透传，必须多层交替翻转划分（Checkerboard / Channel-wise）或插入 $1\times 1$ 可逆卷积进行通道混合，否则网络深处仍会有大量维度停留在原始噪声状态。
5. **用精确可逆性做语义编辑**：相比 GAN 需要额外训练 Encoder 或做耗时的 GAN Inversion 才能编辑真实图片，Flow 模型直接一次前向通过 $G^{-1}(x)$ 就能得到无损重建的隐向量 $z$，非常适合做潜空间插值与线性属性向量编辑。

---

## 九、公式与数字核对 / 口播勘误

| 核对项 | 课堂口播 / PPT 原始表述 | 核对与说明 |
| :--- | :--- | :--- |
| **语音采样率口播** | 03:20 处口播称“一秒钟至少要生成 **20 万个** sample point” | **口播小误差**：常见高质量语音合成采样率为 **16 kHz、22.05 kHz 或 44.1 kHz**（即每秒 1.6 万～4.41 万个采样点，而非 20 万个；应为将 2 万 / 20k 误说为 20 万）。PPT 截图引用的 `@hardmaru` 推文原话为“it takes 90 minutes to synthesize one second of audio”。 |
| **样本数符号** | 07:55 处口播有时说“sample $N$ 笔 data / $N$ 张照片” | PPT（Slide 04、13）中统一写作 **$m$** 笔样本 $\{x^1, x^2, \dots, x^m\}$，求和符号为 $\sum_{i=1}^m$。本文严格遵循 PPT 记号 $m$。 |
| **Slide 14 先验分布笔误** | Slide 14《一個 G 不夠，你有加第二個嗎？》最左侧圆圈上方标注为 $\pi(x)$ | **PPT 小笔误**：应为 **$\pi(z)$**，该页下方的全部推导公式中均正确写作 $\pi(z^i)$。 |
| **NICE 与 Real NVP 发表年份** | 56:15 处口播称“NICE、Real NVP 都是 14 年、15 年的东西” | 核对 PPT 右上角 arXiv 编号：**NICE** 为 `1410.8516`（2014 年 10 月），**Real NVP** 为 `1605.08803`（2016 年 5 月）；**GLOW** 为 `1807.03039`（2018 年 7 月，录制于 2019 年故称“去年”）。 |
| **“倒数”语音识别同音词** | 16:05 处 $\det(A) = 1/\det(A^{-1})$ 口语读作“倒数（dào shù）” | 数学含义明确为 **倒数（reciprocal）**，而非微积分中的“导数（derivative）”。 |
| **1×1 卷积可逆性与 LU 分解补充** | 60:00 处李宏毅提到 GLOW 用可逆矩阵初始化 $W$，未强制训练中永不奇异 | 核对 GLOW 原论文：原论文除直接用随机正交矩阵初始化 $W$ 外，还提出了基于 **LU 分解**（$W = P L (U + \mathrm{diag}(s))$）的参数化加速方案，把计算 $\det(W)$ 的复杂度从 $O(c^3)$ 降至 $O(c)$；在 RGB $c=3$ 时直接算 $3\times 3$ 行列式已足够快。 |
