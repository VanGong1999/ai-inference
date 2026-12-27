# 【生成式AI】Diffusion Model 原理剖析 (2/4)（optional）

> 讲师：李宏毅（国立台湾大学）
> 视频：https://www.youtube.com/watch?v=73qwu77ZsTM
> 时长：27:07
> 说明：本讲属于系列中的 **optional** 数学推导课。它从影像生成模型的共同目标出发，说明 **Maximum Likelihood Estimation（最大似然估计）为什么等价于最小化 KL divergence**，再完整推导 **VAE 的 log 似然下界（ELBO）**，最后把 VAE 的下界通过**符号代换**直接搬到 **DDPM** 上，指出 DDPM 里的 $q$ 就是加噪的 forward process（diffusion process）。
> 资料来源：视频没有提供字幕，本笔记依据画面中的全部 PPT 公式，并对照完整的课程口播文稿逐段整理。

---

## 目录

1. 影像生成模型本质上的共同目标
2. 加上文字条件（Condition）的情况
3. Maximum Likelihood Estimation
4. 为什么 Maximum Likelihood 等价于最小化 KL Divergence
5. VAE：如何计算 $P_\theta(x)$
6. VAE：$\log P(x)$ 的 Lower Bound（ELBO）推导
7. DDPM：如何计算 $P_\theta(x_0)$
8. 课堂问答：大 $T$ 与小 $t$、高斯假设、参数 $\theta$ 的下标
9. DDPM：$\log P(x_0)$ 的 Lower Bound 与 Forward Process
10. 核心直觉与工程经验
11. 本讲小结
12. 公式与数字核对 / 口播勘误

---

## 1. 影像生成模型本质上的共同目标（约 00:00–02:30）

老师开场说「这边又要话说从头」，先回到**所有影像生成模型本质上共同的目标**。

![影像生成模型的共同目标：从简单分布采样 z 经过 Network 生成图片 x](slides/s_01.webp)

- 输入端有一个**简单的 distribution**，而且是**你知道怎么采样**的分布。通常就是 **Gaussian distribution**，一般设成 **mean 为 0、每一个 dimension 的 variance 为 1**。
- 从这个简单分布里 **sample 出一个 vector**，记作 $z$，再把 $z$ 丢进一个 network。
- 这个 network 用 $G$ 表示，输入是 $z$，输出是 $x$：

$$
G(z) = x
$$

  其中 **$x$ 就是一张图片**。
- 每 sample 一个 vector，经过 network 就变成一张图片。不断重复这个过程，就会得到很多张图片。
- **关键点**：即使输入是一个非常简单的 Gaussian distribution，经过 network 的转换以后，输出的一堆图片也会组成一个**非常复杂的 distribution**（图中右侧的绿色不规则形状）。
- **我们期待的事情**：找到一个 network，使它产生出来的 distribution **跟真正图片所形成的 distribution 越接近越好**。
- **这是各种不同的影像生成方法都在努力的目标。**

---

## 2. 加上文字条件（Condition）的情况（约 02:30–04:00）

![加上文字 Condition 的影像生成：目标仍然是一个 distribution](slides/s_02.webp)

- 实际做影像生成时，不只是「生成图」而已；**更常见的应用是直接给一段文字，让模型把图生成出来**。
- 但这在原理上**和刚才讲的共同目标没有什么不同**。多加的这段文字通常叫做 **condition**。
- 加上 condition 以后，生成出来的是**根据这个 condition 所产生的图片**，但它**仍然是一个 distribution**。
- 原因（上一讲已经讲过）：当你说「一只正在奔跑的狗」时，虽然文字只有这一句，影像却可以千变万化，因为**一张图片胜过千言万语**，只拿一个句子没办法完整描述一张图。
- 所以只输入一段文字让机器生成图片时，它的目标其实是**产生一个 distribution**，也就是产生**各种各样正在奔跑的狗**。
- 目标依然是：让产生出来的 distribution **跟真正的 distribution（图中右侧标为 Real Image 的蓝色分布）越接近越好**。
- **结论**：影像生成模型加上文字 condition 时，**没有本质上的理论差异**。
- 因此接下来的课程**都假设没有 condition**，这样数学式更简洁；实际应用时加上文字 condition，**对算法不会有太多影响**。

---

## 3. Maximum Likelihood Estimation（约 04:00–07:30）

上一节说目标是让 network 产生的 distribution 跟目标 distribution 越接近越好。问题是：**什么叫做「越接近越好」？怎么衡量两个 distribution 的接近程度？**

**多数影像生成模型采取的都是 Maximum Likelihood Estimation（最大似然估计）。**

![Maximum Likelihood Estimation：模型分布 P_theta 与真实分布 P_data](slides/s_03.webp)

### 3.1 符号定义

- **$\theta$**：network 的**参数**。
- **$P_\theta(x)$**：由这个参数为 $\theta$ 的 network 产生出来的 distribution（图中绿色）。
- **$P_{\text{data}}(x)$**：**真正的**图片 distribution（图中蓝色）。
- 两个分布之间的虚线箭头和「???」表示：我们要回答的问题是，**怎样让这两个分布接近**。

![从 P_data 中采样训练图片 x^1 到 x^m](slides/s_04.webp)

### 3.2 操作步骤

1. 从 $P_{\text{data}}$ 里面 **sample 出一堆 image**：$\{x^1, x^2, \dots, x^m\}$。
   - 这个步骤其实就是训练模型时**准备训练资料**：可能是从网络上搜集的，也可能是买来的。
   - **搜集训练资料的过程，就是从全世界所有可能的图（也就是 $P_{\text{data}}$）里取样出一些 image。**
2. **假设我们能够计算 $P_\theta$ 产生某一张图的概率。** 也就是说，随便给一张图 $x^i$，都可以算出这个由参数 $\theta$ 的 network 产生的分布 $P_\theta$ 生成 $x^i$ 的概率 $P_\theta(x^i)$。

![Maximum Likelihood 目标：让训练图片的似然乘积最大；P_theta 的概率难以直接计算](slides/s_05.webp)

- 老师特别说明：这件事情**实际上可能做不到**。因为 $P_\theta$ 非常复杂，**它不是一个 Gaussian distribution**，而是一个难以想象的复杂分布。随便给你一张图，你可能算不出这张图由这个 distribution 产生的概率。
- 但没有关系，**先假设我们可以做到这件事**（画面中 "We can compute $P_\theta(x^i)$" 下面标了红色「???」，意思就是这一步其实并不容易，后面会用 lower bound 来处理）。

### 3.3 目标函数

- 既然能算出概率，接下来要找什么样的 $\theta$？**要找能让我们 sample 到的这些图被产生出来的概率最高的那个 $\theta$。**
- 要 maximize 的 objective function 写成：

$$
\theta^* = \arg\max_{\theta}\ \prod_{i=1}^{m} P_\theta(x^i)
$$

- 含义：**对 sample 到的每一张图 $x^1,\dots,x^m$，都用 $P_\theta$ 计算它被产生出来的概率，然后全部乘起来**；找一个 $\theta$，让这些图被产生出来的概率的乘积**越大越好**。
- 这个能让乘积最大的 $\theta$ 叫做 **$\theta^*$**，就是学习时要找出来的结果。
- **不同的影像生成模型，用的都是这种 Maximum Likelihood Estimation**：想办法让产生 sample 出来的 image $x^1$ 到 $x^m$ 的概率越大越好。

---

## 4. 为什么 Maximum Likelihood 等价于最小化 KL Divergence（约 07:30–11:30）

如果你熟悉 Maximum Likelihood，这个操作可能很自然。但有人会问：**「让这些 $x^1$ 到 $x^m$ 产生出来的概率越大越好」是什么意思？它和「让 $P_\theta$ 与 $P_{\text{data}}$ 越接近越好」有什么关系？** 老师专门用一页投影片说明这个关联。

### 4.1 取 log：乘积变求和

![取 log 后，似然乘积变成 log 似然之和](slides/s_06.webp)

- 在乘积 $\prod_{i=1}^{m} P_\theta(x^i)$ 前面**取一个 log**。**取 log 不会影响最终找出来的结果**，因为 log 是单调递增函数。
- **log 把相乘变成相加**：

$$
\theta^* = \arg\max_{\theta}\ \prod_{i=1}^{m} P_\theta(x^i)
= \arg\max_{\theta}\ \log \prod_{i=1}^{m} P_\theta(x^i)
= \arg\max_{\theta}\ \sum_{i=1}^{m} \log P_\theta(x^i)
$$

- 也就是：把 sample 到的图 $x^1$ 到 $x^m$ 的概率都算出来、取 log，然后加起来。这就是想要 maximize 的目标。

### 4.2 求和近似为期望，再写成积分

![求和近似为期望并写成积分，减去与 theta 无关的常数项](slides/s_07.webp)

- 上式可以**近似**为：从 $P_{\text{data}}$ 中取 $x$，计算 $\log P_\theta(x)$，再取期望：

$$
\arg\max_{\theta}\ \sum_{i=1}^{m} \log P_\theta(x^i)
\ \approx\
\arg\max_{\theta}\ \mathbb{E}_{x \sim P_{\text{data}}}\big[\log P_\theta(x)\big]
$$

- 之所以写成 summation，是因为**一般操作中这些 image 已经先 sample 好了**。但这件事实际上近似于：假设你不断从 $P_{\text{data}}$（比如网络上所有的图）里找图、爬图，希望**所有爬到的图的 $\log P_\theta(x)$ 都越大越好**。
- 按期望的定义，把期望写成积分：

$$
\mathbb{E}_{x \sim P_{\text{data}}}\big[\log P_\theta(x)\big]
= \int_x P_{\text{data}}(x)\, \log P_\theta(x)\, dx
$$

### 4.3 「匪夷所思」的操作：减去一个与 $\theta$ 无关的项

- 接下来做一个看起来匪夷所思的操作：直接**减去**

$$
\int_x P_{\text{data}}(x)\, \log P_{\text{data}}(x)\, dx
$$

- 这一项**有什么用？毫无用处，因为它不会影响结果**。
- 原因：我们要找的是 **network 的参数 $\theta$**；而这一项**只跟 data 本身有关**，只跟世界上的 image 长什么样子有关，**跟 $\theta$ 半点关系都没有**（画面标注 "(not related to $\theta$)"）。所以加上或减去这一项，**完全不改变最优的 $\theta$**。

$$
\arg\max_{\theta}\ \int_x P_{\text{data}}(x)\, \log P_\theta(x)\, dx
=
\arg\max_{\theta}\ \left[
\int_x P_{\text{data}}(x)\, \log P_\theta(x)\, dx
-
\int_x P_{\text{data}}(x)\, \log P_{\text{data}}(x)\, dx
\right]
$$

### 4.4 合并两项，得到 KL Divergence

![Maximum Likelihood 等于 Minimize KL Divergence](slides/s_08.webp)

- 减去这一项的好处：两项都含有 $P_{\text{data}}(x)$，可以**合并在一起**。利用 $\log a - \log b = \log \frac{a}{b}$：

$$
\int_x P_{\text{data}}(x)\, \log P_\theta(x)\, dx
-
\int_x P_{\text{data}}(x)\, \log P_{\text{data}}(x)\, dx
=
\int_x P_{\text{data}}(x)\, \log \frac{P_\theta(x)}{P_{\text{data}}(x)}\, dx
$$

- 于是：

$$
\theta^*
= \arg\max_{\theta}\ \int_x P_{\text{data}}(x)\, \log \frac{P_\theta(x)}{P_{\text{data}}(x)}\, dx
= \arg\min_{\theta}\ \mathrm{KL}\big(P_{\text{data}} \,\|\, P_\theta\big)
$$

- **KL divergence 的定义**（注意方向和 log 里分子分母的位置）：

$$
\mathrm{KL}\big(P_{\text{data}} \,\|\, P_\theta\big)
= \int_x P_{\text{data}}(x)\, \log \frac{P_{\text{data}}(x)}{P_\theta(x)}\, dx
= - \int_x P_{\text{data}}(x)\, \log \frac{P_\theta(x)}{P_{\text{data}}(x)}\, dx
$$

  所以**最大化** $\int_x P_{\text{data}}(x)\, \log \frac{P_\theta(x)}{P_{\text{data}}(x)}\, dx$，就等于**最小化** $\mathrm{KL}(P_{\text{data}} \,\|\, P_\theta)$。
- 关于 KL divergence 的直觉：研究生通常知道它；大学生不知道也没关系。**KL divergence 就是衡量两个 distribution 不一样程度的一种方式。**
  - **KL divergence 越大，代表两个分布差异越大；**
  - **KL divergence 越小，代表 $P_{\text{data}}$ 与 $P_\theta$ 越接近。**
- **结论（画面底部）：Maximum Likelihood = Minimize KL Divergence。**
- 如果不能接受 Maximum Likelihood 的概念，也可以这样理解：Maximum Likelihood 等价于让 $P_{\text{data}}$ 和 $P_\theta$ 之间的 KL divergence 越小越好，也就是**用某一种 divergence 来衡量差异，并让差异越小越好**。

### 4.5 不同生成模型优化的目标

| 模型 | 优化目标 |
|---|---|
| VAE | 试图 **maximize likelihood** |
| Diffusion Model | 试图 **maximize likelihood** |
| Flow-based Model | 试图 **maximize likelihood** |
| 原始 GAN | **minimize JS divergence**（另一种 divergence） |
| WGAN | **minimize Wasserstein distance** |

- GAN 是 minimize 某一个 divergence，但**通常不是 KL divergence**。
- 其实也可以修改 GAN 的 formulation，让它变成 minimize KL divergence，**只是做出来不会更好**。
- **总结：所有影像生成模型共同的目标，就是 maximize likelihood 或 minimize 某一种 divergence；而 maximize likelihood 等同于 minimize KL divergence。**

---

## 5. VAE：如何计算 $P_\theta(x)$（约 11:30–16:30）

- 接下来先看 **VAE**。VAE 是之前课程录影里讲过的内容，老师希望你看过那段录影。
- 下面几页投影片**就是从之前的投影片稍微改一下**。
- **之所以先讲 VAE，是要让你知道 VAE 和 Diffusion Model 非常类似**，所以很多在 VAE 里推导过的东西，**对 Diffusion Model 来说不需要再推导一次**。

### 5.1 $P_\theta(x)$ 的定义

![VAE 中 P_theta(x) 等于对 z 积分 P(z) P_theta(x|z)](slides/s_09.webp)

- $P_\theta(x)$ 是什么？就是把从 Gaussian distribution sample 出来的 vector $z$，通过 network 所形成的 distribution。
- 照理说，$P_\theta(x)$ 应该写成：

$$
P_\theta(x) = \int_z P(z)\, P_\theta(x \mid z)\, dz
$$

- 含义：**要算 $x$ 被产生出来的概率，就看每一个 $z$ 被产生出来的概率，再看每一个 $z$ 产生 $x$ 的概率，然后对所有的 $z$ 做积分。**
- **$P(z)$ 没有问题**：因为 $z$ 是从一个简单、你会采样的 distribution 产生的，比如 Gaussian distribution。
- 问题在于：**$P_\theta(x \mid z)$ 是怎么回事？**

### 5.2 第一种定义：完全相同为 1，否则为 0

![确定性定义：G(z) 等于 x 时概率为 1，否则为 0](slides/s_10.webp)

- 你可以这样定义：如果给一个 $z$，通过 network 以后产生出来的**正好**就是要计算概率的那个 $x$，就说 $z$ 产生 $x$ 的概率是 1；反之是 0：

$$
P_\theta(x \mid z) =
\begin{cases}
1, & G(z) = x \\
0, & G(z) \neq x
\end{cases}
$$

![这种定义下，算出来的概率可能会几乎都是 0](slides/s_11.webp)

- **这样定义的坏处**：算出来的概率**可能几乎都是 0**。
- 原因：从 Gaussian distribution 里不管怎么 sample，sample 出来经过 network 的结果，都很难和某张 image **完完全全一模一样**。
- 按照这个定义，**只要一两个 pixel 有点差异，就要算它的概率是 0**，那么每一张图算出来的概率可能通通都是 0，**这会在实作时造成计算上的困难**。

### 5.3 VAE 的假设：network 输出是 Gaussian 的 mean

![VAE 假设 G(z) 是 Gaussian 的 mean，P_theta(x|z) 正比于 exp 负的 L2 距离](slides/s_12.webp)

- 怎么办？**VAE 是这样假设的**：输入一个 $z$，输出 $G(z)$，**这个 $G(z)$ 代表一个 Gaussian distribution 的 mean**（画面标注 "Mean of Gaussian"）。
- 于是 $P_\theta(x \mid z)$ 的 probability density 满足：

$$
P_\theta(x \mid z) \propto \exp\big(-\|G(z) - x\|_2\big)
$$

- 老师没有把 Gaussian 完整的 probability density function 写出来；但如果修过概率统计就知道：**假设 $G(z)$ 代表 Gaussian 的 mean，那么 $P_\theta(x \mid z)$ 的概率密度就和 $\exp$ 负的 $G(z)$ 与 $x$ 的距离成正比。**
- **直觉**：如果某一张 image $x$ 和 $G(z)$ **越接近**，它的概率就**越大**；如果 $x$ 距离 $G(z)$ **越远**，它的概率就**越小**。
- 这样即使 $G(z)$ 和 $x$ 不完全相同，只要足够接近，概率也不会直接变成 0。

---

## 6. VAE：$\log P(x)$ 的 Lower Bound（ELBO）推导（约 16:30–20:30）

- 做 VAE 时，**通常没办法直接 maximize $P_\theta(x)$**（这里老师口误说成 minimize，见文末勘误）。
- **通常真正 maximize 的，是 $P_\theta(x)$ 的一个 lower bound（下界）。**

### 6.1 关于下标 $\theta$ 的省略

- 老师提醒：接下来的投影片里，**$\theta$ 通常会被省略掉**。
- 有些概率需要 network 的参数才能算出来，理论上应该加一个下标 $\theta$，表示这个概率是通过 network 算出来的。但投影片中多处直接省略了 $\theta$，**大家知道意思就好**。

### 6.2 第 1 步：引入任意分布 $q(z \mid x)$

![log P_theta(x) 写成对 z 积分 q(z|x) log P(x)，其中 q(z|x) 可以是任意分布](slides/s_13.webp)

$$
\log P_\theta(x) = \int_z q(z \mid x)\, \log P(x)\, dz
\qquad
\text{（$q(z \mid x)$ can be any distribution）}
$$

- 这又是一个看起来匪夷所思的操作。
- **$q(z \mid x)$ 是谁？不重要。不管 $q(z \mid x)$ 是谁，这个等式都成立。**
- 原因（补充说明）：$\log P(x)$ 与 $z$ 无关，而 $q(z \mid x)$ 作为关于 $z$ 的分布，对 $z$ 积分等于 1，所以

$$
\int_z q(z \mid x)\, \log P(x)\, dz
= \log P(x) \int_z q(z \mid x)\, dz
= \log P(x) \cdot 1
= \log P(x)
$$

### 6.3 第 2 步：用贝叶斯定理改写 $P(x)$

- $P(x)$ 可以写成 **$z$ 与 $x$ 的 joint probability 除以 $P(z \mid x)$**：

$$
P(x) = \frac{P(z, x)}{P(z \mid x)}
$$

- 这是因为由条件概率定义 $P(z \mid x) = \dfrac{P(z, x)}{P(x)}$，**用贝叶斯定理（条件概率的定义）展开就知道这个式子是对的**。
- 代入得到：

$$
\log P_\theta(x)
= \int_z q(z \mid x)\, \log \left( \frac{P(z, x)}{P(z \mid x)} \right) dz
$$

### 6.4 第 3 步：分子分母同时乘上 $q(z \mid x)$

- 又一个匪夷所思的操作：**在分子、分母的地方同时乘上 $q(z \mid x)$**：

$$
\frac{P(z, x)}{P(z \mid x)}
= \frac{P(z, x)\, q(z \mid x)}{q(z \mid x)\, P(z \mid x)}
$$

$$
\log P_\theta(x)
= \int_z q(z \mid x)\, \log \left( \frac{P(z, x)\, q(z \mid x)}{q(z \mid x)\, P(z \mid x)} \right) dz
$$

### 6.5 第 4 步：log 把乘除拆成相加

![拆成两项，第二项是 q(z|x) 与 P(z|x) 之间的 KL divergence](slides/s_14.webp)

- **log 里面的相乘可以拆成相加**，所以拆成两项：

$$
\log \left( \frac{P(z, x)\, q(z \mid x)}{q(z \mid x)\, P(z \mid x)} \right)
=
\log \left( \frac{P(z, x)}{q(z \mid x)} \right)
+
\log \left( \frac{q(z \mid x)}{P(z \mid x)} \right)
$$

$$
\log P_\theta(x)
=
\int_z q(z \mid x)\, \log \left( \frac{P(z, x)}{q(z \mid x)} \right) dz
+
\int_z q(z \mid x)\, \log \left( \frac{q(z \mid x)}{P(z \mid x)} \right) dz
$$

- **第二项是什么？** 它就是 **$q(z \mid x)$ 与 $P(z \mid x)$ 这两个 distribution 的 KL divergence**：

$$
\int_z q(z \mid x)\, \log \left( \frac{q(z \mid x)}{P(z \mid x)} \right) dz
= \mathrm{KL}\big(q(z \mid x) \,\|\, P(z \mid x)\big)
$$

### 6.6 第 5 步：利用 KL divergence 非负得到下界

![KL 项大于等于 0，因此 log P_theta(x) 大于等于第一项，即 lower bound](slides/s_15.webp)

- 说它是 KL divergence 有什么重要性？**KL divergence 永远大于等于 0。**
- 两个 distribution 一模一样时，KL divergence 等于 0；两个 distribution 不一样时，KL divergence 大于 0。所以这一项**永远 $\ge 0$**（画面橙色标注 "$\ge 0$"）。
- 因此：

$$
\log P_\theta(x)
=
\int_z q(z \mid x)\, \log \left( \frac{P(z, x)}{q(z \mid x)} \right) dz
+
\underbrace{\mathrm{KL}\big(q(z \mid x) \,\|\, P(z \mid x)\big)}_{\ge 0}
$$

$$
\log P_\theta(x)
\ \ge\
\int_z q(z \mid x)\, \log \left( \frac{P(z, x)}{q(z \mid x)} \right) dz
$$

### 6.7 第 6 步：写成期望形式

![VAE 的 lower bound，q(z|x) 就是 Encoder](slides/s_16.webp)

- 因为是用 $q(z \mid x)$ 加权后对 $z$ 积分，所以这一项其实就是**对 $q(z \mid x)$ 这个 distribution 取期望值**：

$$
\int_z q(z \mid x)\, \log \left( \frac{P(z, x)}{q(z \mid x)} \right) dz
=
\mathbb{E}_{q(z \mid x)}\left[ \log \left( \frac{P(x, z)}{q(z \mid x)} \right) \right]
$$

- （注意画面中联合概率的写法从 $P(z,x)$ 换成了 $P(x,z)$，两者是同一个联合概率。）
- **这一项就是这个 log 概率的 lower bound**（画面蓝色标注 "lower bound"）：

$$
\log P_\theta(x)
\ \ge\
\mathbb{E}_{q(z \mid x)}\left[ \log \left( \frac{P(x, z)}{q(z \mid x)} \right) \right]
$$

- 做 VAE 时，实际上有好的方法可以去 **maximize 这个 lower bound**。
- 它比 $\log P_\theta(x)$ 还要小；我们期待通过 **maximize 这个 lower bound**，让 $\log P_\theta(x)$（也就是 $P_\theta(x)$）得到比较大的值。
- **在 VAE 里面，$q(z \mid x)$ 是什么？$q(z \mid x)$ 就是我们的 Encoder**（画面红色标注 "Encoder"）。

---

## 7. DDPM：如何计算 $P_\theta(x_0)$（约 20:30–23:30）

![DDPM 的逐步去噪过程，以及 denoise model 输出作为 Gaussian 的 mean](slides/s_17.webp)

### 7.1 生成过程

- 做 DDPM 时，生成图片的过程是：
  1. 先产生 $x_T$（纯噪声）；
  2. 做 denoise，产生 $x_{T-1}$；
  3. 再做 denoise；
  4. **一直产生到 $x_0$**（干净的图片，图中的猫）。

### 7.2 每一步 denoise 也看成产生一个 Gaussian

- **可以把 denoise 的过程也想成产生了一个 Gaussian distribution。**
- 把 $x_t$ 丢进 denoise model，它会 output 一个结果 $G(x_t)$；**把这个 output 想成 Gaussian 的 mean**（画面标注 "Mean of Gaussian"）。
- 如果 $x_{t-1}$ 和这个 output 正好一模一样，就是**概率最大**的情况。
- 如果 $x_{t-1}$ 和这个 Gaussian 的 mean **差很远**，概率就**小很多**。
- **投影片笔误**：画面上写的是

$$
P_\theta(x_{t-1} \mid x_t) \propto \exp\big(\|G(x_t) - x_{t-1}\|_2\big)
$$

  老师当场指出：**「这边我应该加一个负号，这边都写错，这边要加一个负号。」** 正确写法是：

$$
P_\theta(x_{t-1} \mid x_t) \propto \exp\big(-\|G(x_t) - x_{t-1}\|_2\big)
$$

  这样才能符合「距离越近概率越大」的直觉，也与前面 VAE 的 $P_\theta(x \mid z) \propto \exp(-\|G(z) - x\|_2)$ 一致。

### 7.3 整条生成链的概率

![DDPM 中 P_theta(x_0) 是对所有中间变量 x_1 到 x_T 的积分](slides/s_18.webp)

- 整个 DDPM 产生某一张 image $x_0$ 的概率，可以写成下面这个**看起来非常复杂的式子**：

$$
P_\theta(x_0)
=
\int_{x_1 : x_T}
P(x_T)\,
P_\theta(x_{T-1} \mid x_T)
\cdots
P_\theta(x_{t-1} \mid x_t)
\cdots
P_\theta(x_0 \mid x_1)
\, dx_1 : x_T
$$

- **符号说明**：$x_1 : x_T$ 代表 $x_1, x_2, \dots, x_T$。
- 含义：对**所有可能的** $x_T$ 到 $x_1$ 做积分；积分的内容是
  - $x_T$ 被产生出来的概率 $P(x_T)$，
  - 乘上 $x_T$ 产生 $x_{T-1}$ 的概率，
  - ……一直乘下去，
  - 乘到 $x_t$ 产生 $x_{t-1}$ 的概率，
  - ……直到 $x_1$ 产生 $x_0$ 的概率。
- 把所有可能的中间路径都积分起来，就是 $x_0$ 产生的概率。**这和 VAE 的 $P_\theta(x) = \int_z P(z) P_\theta(x \mid z)\, dz$ 是同一个思路，只是 VAE 只有一个潜变量 $z$，DDPM 有一整串潜变量 $x_1, \dots, x_T$。**
- 和 VAE 一样，**DDPM 真正要 maximize 的也是一个 lower bound**。

---

## 8. 课堂问答（约 23:30–25:00）

![回答问题：大 T 与小 t 的区别，以及参数下标 theta 的含义](slides/s_19.webp)

### 8.1 大 $T$ 和小 $t$ 差在哪里？

- **大 $T$** 是**一开始 sample 到的东西**所对应的步数，也就是整个过程的**最后一步**（总步数）。
- **小 $t$** 是整个 sample（生成）过程中的**其中一步**。

### 8.2 距离比较近，但概率不一定大？

- 学生提问：可能距离比较近，但它表示出来的概率并不是很大。
- 老师：**有可能。这个假设只是一个假设而已，它并不完全合理。**
- 也许应该弄一个更复杂的 distribution，不一定假设输出是 Gaussian distribution，可以考虑更复杂的东西。
- 而且这里**只考虑了 mean，还没有考虑 variance**。

### 8.3 为什么固定 variance？为什么用 Gaussian？

- 这里都**假设 Gaussian 每一个 dimension 的 variance 是固定的**。
- 能不能把 variance 也考虑进来？**可以**。但是**过去的文献告诉你，做出来不会比较好**。
- 所以多数模型，**VAE、DDPM 都用这个假设**：直接假设输出是一个 Gaussian 的 mean。
- **它确实太简单了，但用比较复杂的 model 做出来不会比较好。**
- 很多人会问：**为什么是 Gaussian，为什么不是别的？** 老师回答：如果你当初假设别的东西，你也会问同样的问题。
- **用 Gaussian 还是有理由的**：中间有一些推导，如果不是 Gaussian，可能就搞不定它。

### 8.4 参数 $\theta$ 的下标

- 学生问到大 $T$ 和 $P$ 的下标。
- 老师解释：**当有下标 $\theta$ 的时候，就代表这个 distribution 是通过 $\theta$ 定义的，也就是通过 network 的参数定义的。**
- 式子里 $P_\theta(x_{T-1} \mid x_T)$ 这些，是通过 **denoise 的过程**来的，而 denoise 过程是通过一个 **neural network**，所以这些 distribution 由 $\theta$ 决定。
- **只有 $P(x_T)$ 跟 $\theta$ 没有关系**：它和 denoise 过程无关，是一开始就 sample 的（标准高斯噪声），所以它没有加下标。
- 不过**接下来的投影片里，大 $P$ 应该都没有加下标**。所以有的 $P$ 和 $\theta$ 有关，有的 $P$ 和 $\theta$ 无关，要自己在脑中判断：**这个概率算出来的时候，到底用不用得上这个 neural network，用不用得上这个 denoise model。**

---

## 9. DDPM：$\log P(x_0)$ 的 Lower Bound 与 Forward Process（约 25:00–27:07）

### 9.1 VAE 与 DDPM 的 lower bound 对照

![VAE 与 DDPM 的 lower bound 形式对照](slides/s_20.webp)

- 上一页是 VAE 的 lower bound。
- **DDPM 有一个和 VAE 形式上几乎一模一样、其实就是一模一样的 lower bound。**
- **推导过程跟 VAE 完全一样，在此不赘述**；唯一的不同是**把一些符号代换一下**。

| VAE | DDPM | 说明 |
|---|---|---|
| $x$ | $x_0$ | 同一个东西。文献习惯上，DDPM 里一张干净的 image 叫 $x_0$，而不是直接写作 $x$，**只是习惯而已** |
| $z$ | $x_1 : x_T$ | VAE 的潜变量 $z$，换成 DDPM 的整条中间变量 $x_1$ 到 $x_T$ |
| $(x, z)$ | $x_0 : x_T$ | $x$ 换成 $x_0$，$z$ 换成 $x_1:x_T$，合起来就是 $x_0 : x_T$ |
| $q(z \mid x)$ | $q(x_1 : x_T \mid x_0)$ | VAE 中是 Encoder；DDPM 中是 Forward Process |

- VAE：

$$
\text{Maximize } \log P_\theta(x)
\quad\longrightarrow\quad
\text{Maximize } \mathbb{E}_{q(z \mid x)}\left[ \log \left( \frac{P(x, z)}{q(z \mid x)} \right) \right]
$$

- DDPM：

$$
\text{Maximize } \log P_\theta(x_0)
\quad\longrightarrow\quad
\text{Maximize } \mathbb{E}_{q(x_1 : x_T \mid x_0)}\left[ \log \left( \frac{P(x_0 : x_T)}{q(x_1 : x_T \mid x_0)} \right) \right]
$$

### 9.2 补充：DDPM 下界的完整推导（与 VAE 逐步对应）

老师说推导和 VAE 完全一样，这里按同样的步骤把代换后的推导完整写出来，方便对照。

**第 1 步：引入任意分布 $q(x_1 : x_T \mid x_0)$**

$$
\log P_\theta(x_0)
=
\int_{x_1 : x_T}
q(x_1 : x_T \mid x_0)\,
\log P_\theta(x_0)
\, dx_1 : x_T
$$

因为 $\int_{x_1:x_T} q(x_1:x_T \mid x_0)\, dx_1:x_T = 1$。

**第 2 步：用条件概率定义改写**

$$
P_\theta(x_0)
=
\frac{P_\theta(x_0 : x_T)}{P_\theta(x_1 : x_T \mid x_0)}
$$

$$
\log P_\theta(x_0)
=
\int_{x_1 : x_T}
q(x_1 : x_T \mid x_0)\,
\log \left( \frac{P_\theta(x_0 : x_T)}{P_\theta(x_1 : x_T \mid x_0)} \right)
\, dx_1 : x_T
$$

**第 3 步：分子分母同时乘上 $q(x_1 : x_T \mid x_0)$**

$$
\frac{P_\theta(x_0 : x_T)}{P_\theta(x_1 : x_T \mid x_0)}
=
\frac{P_\theta(x_0 : x_T)\, q(x_1 : x_T \mid x_0)}{q(x_1 : x_T \mid x_0)\, P_\theta(x_1 : x_T \mid x_0)}
$$

**第 4 步：log 拆成两项**

$$
\log P_\theta(x_0)
=
\int_{x_1 : x_T}
q(x_1 : x_T \mid x_0)\,
\log \left( \frac{P_\theta(x_0 : x_T)}{q(x_1 : x_T \mid x_0)} \right)
\, dx_1 : x_T
+
\int_{x_1 : x_T}
q(x_1 : x_T \mid x_0)\,
\log \left( \frac{q(x_1 : x_T \mid x_0)}{P_\theta(x_1 : x_T \mid x_0)} \right)
\, dx_1 : x_T
$$

第二项就是 KL divergence：

$$
\mathrm{KL}\big(q(x_1 : x_T \mid x_0) \,\|\, P_\theta(x_1 : x_T \mid x_0)\big) \ge 0
$$

**第 5 步：丢掉非负的 KL 项，得到下界**

$$
\log P_\theta(x_0)
\ \ge\
\int_{x_1 : x_T}
q(x_1 : x_T \mid x_0)\,
\log \left( \frac{P_\theta(x_0 : x_T)}{q(x_1 : x_T \mid x_0)} \right)
\, dx_1 : x_T
=
\mathbb{E}_{q(x_1 : x_T \mid x_0)}
\left[
\log \left( \frac{P(x_0 : x_T)}{q(x_1 : x_T \mid x_0)} \right)
\right]
$$

这就是 DDPM 的 ELBO。

### 9.3 $q$ 在 DDPM 中的含义：Forward Process

![DDPM 中 q(x_1:x_T|x_0) 是 Forward Process，即 Diffusion Process](slides/s_21.webp)

- **在 VAE 里面，$q(z \mid x)$ 是 Encoder。**
- **在 DDPM 里面，$q(x_1 : x_T \mid x_0)$ 就是 diffusion process，也就是加 noise 的过程，即 forward process**（画面红色标注 "Forward Process (Diffusion Process)"）。
- 对比理解：
  - VAE 的 Encoder 把图片 $x$ **编码**成潜变量 $z$；
  - DDPM 的 forward process 把干净图片 $x_0$ **逐步加噪**，得到 $x_1, x_2, \dots, x_T$。
  - **两者在 lower bound 中扮演完全相同的角色。**

### 9.4 Forward process 的联合分布如何计算

![Forward process 的联合分布分解为逐步加噪条件概率的乘积](slides/s_22.webp)

- 如果想算 $q(x_1 : x_T \mid x_0)$，它长这个样子：

$$
q(x_1 : x_T \mid x_0)
=
q(x_1 \mid x_0)\,
q(x_2 \mid x_1)
\cdots
q(x_T \mid x_{T-1})
$$

- 也就是：先计算 $q(x_1 \mid x_0)$，再乘上 $q(x_2 \mid x_1)$，一直乘到 $q(x_T \mid x_{T-1})$。
- 老师口播时把第一项说成了「$q$ of $x_0$ given $x_1$」，**以投影片为准，第一项是 $q(x_1 \mid x_0)$**（见文末勘误）。
- 课程在这里结束，老师留下问题：像 $q(x_2 \mid x_1)$ 这样的式子要怎么算出来？因为 lower bound 里面有 $q$，所以要知道 $q$ 怎么算。**这个问题留到下一讲继续。**

---

## 10. 核心直觉与工程经验

1. **所有影像生成模型都在做同一件事**：把一个简单、可采样的分布（通常是标准高斯）通过 network 变成复杂的图片分布，并让生成分布尽量接近真实数据分布。
2. **「接近」需要一个可优化的度量**：Maximum Likelihood 看起来只是让训练图片的概率乘积最大，但它等价于最小化 $\mathrm{KL}(P_{\text{data}} \,\|\, P_\theta)$。取 log 是为了数值稳定并把乘积变求和；减去与参数无关的数据熵，是为了把目标写成 KL 的形式。
3. **条件生成不改变理论**：文字 condition 只是让目标变成条件分布，后面的推导都省略 condition，实际算法也不受太大影响。
4. **不能把生成概率定义成「完全相等为 1」**：高维图片几乎不可能被精确命中，概率几乎全为 0，会导致计算困难。**把 network 输出当作 Gaussian 的 mean**，用距离的指数衰减来定义概率，是 VAE 和 DDPM 共同的做法。
5. **似然算不出来，就优化下界**：$\log P_\theta(x)$ 需要对所有潜变量积分，难以直接计算。引入任意分布 $q$，利用 $\mathrm{KL} \ge 0$，就得到可以优化的 lower bound（ELBO）。
6. **$q$ 可以是任意分布，但选得好不好决定下界有多紧**：下界与真实 log 似然之间的差距正是 $\mathrm{KL}(q(z \mid x) \,\|\, P(z \mid x))$。VAE 用 Encoder 来充当 $q$；DDPM 用固定的加噪过程来充当 $q$。
7. **DDPM 就是「潜变量是一整条加噪链」的 VAE**：VAE 的 $z$ 对应 DDPM 的 $x_1:x_T$，$x$ 对应 $x_0$，Encoder 对应 forward process。因此 VAE 推导过的 lower bound 可以直接搬过来。
8. **高斯假设与固定 variance 是工程上的取舍**：它们不完全合理，也确实太简单，但文献表明把 variance 学出来或换成更复杂的分布，效果并不会更好；而且 Gaussian 让后续推导可以进行下去。
9. **看公式时要判断哪些概率依赖参数**：有 $\theta$ 下标的概率由 denoise network 决定；$P(x_T)$ 是固定的初始噪声分布，与 $\theta$ 无关。课程后半部分投影片省略了 $\theta$，需要自己判断。

---

## 11. 本讲小结

- 影像生成模型的共同目标：让生成分布接近真实分布；多数方法用 **Maximum Likelihood**，而 **Maximum Likelihood = Minimize KL Divergence**。
- VAE 中 $P_\theta(x) = \int_z P(z) P_\theta(x \mid z)\, dz$，其中假设 $P_\theta(x \mid z) \propto \exp(-\|G(z) - x\|_2)$。
- VAE 优化的是 lower bound：

$$
\log P_\theta(x) \ge \mathbb{E}_{q(z \mid x)}\left[ \log \left( \frac{P(x, z)}{q(z \mid x)} \right) \right]
$$

- DDPM 的生成概率是对整条去噪链的积分：

$$
P_\theta(x_0)
=
\int_{x_1 : x_T}
P(x_T)\,
P_\theta(x_{T-1} \mid x_T)
\cdots
P_\theta(x_0 \mid x_1)
\, dx_1 : x_T
$$

- DDPM 的 lower bound 由 VAE 符号代换得到：

$$
\log P_\theta(x_0) \ge
\mathbb{E}_{q(x_1 : x_T \mid x_0)}
\left[
\log \left( \frac{P(x_0 : x_T)}{q(x_1 : x_T \mid x_0)} \right)
\right]
$$

- DDPM 的 $q(x_1:x_T \mid x_0)$ 是 **Forward Process（Diffusion Process）**，可分解为 $q(x_1 \mid x_0) q(x_2 \mid x_1) \cdots q(x_T \mid x_{T-1})$。

---

## 12. 公式与数字核对 / 口播勘误

| 位置 | 画面 / 口播内容 | 核对结果 |
|---|---|---|
| 第 3 节 | 训练样本写作 $\{x^1, x^2, \dots, x^m\}$，目标为 $\prod_{i=1}^{m} P_\theta(x^i)$ | 与画面一致。上标 $i$ 是样本编号，不是次方 |
| 第 4 节 | $\arg\max_\theta \int_x P_{\text{data}}(x) \log \frac{P_\theta(x)}{P_{\text{data}}(x)} dx = \arg\min_\theta \mathrm{KL}(P_{\text{data}} \,\|\, P_\theta)$ | 正确。左边的积分等于 $-\mathrm{KL}(P_{\text{data}} \,\|\, P_\theta)$，所以最大化它等价于最小化 KL |
| 第 4 节 | 画面中被减去的项标注 "(not related to $\theta$)" | 正确，该项只依赖 $P_{\text{data}}$ |
| 第 5 节 | $P_\theta(x \mid z) \propto \exp(-\|G(z) - x\|_2)$ | 与画面一致，带负号 |
| 第 6 节 | 老师口播「我们通常真正 **minimize** 的是 $P$ of $X$ 的一个 lower bound」 | **口误**。结合上下文和后面「可以去 maximize 这一个 lower bound」，这里应为 **maximize** |
| 第 6 节 | 标题为 "Lower bound of $\log P(x)$"，式子左边为 $\log P_\theta(x)$ | 下界是针对 **log 似然**，不是 $P(x)$ 本身 |
| 第 6 节 | 投影片中多处省略下标 $\theta$ | 老师说明：理论上依赖 network 参数的概率应带 $\theta$，省略不影响含义 |
| 第 6 节 | 联合概率在同一页中写作 $P(z,x)$ 和 $P(x,z)$ | 两者相同 |
| 第 7 节 | 画面 $P_\theta(x_{t-1} \mid x_t) \propto \exp(\|G(x_t) - x_{t-1}\|_2)$ | **投影片漏写负号**。老师当场指出「这边要加一个负号」，正确为 $\propto \exp(-\|G(x_t) - x_{t-1}\|_2)$ |
| 第 7 节 | $P_\theta(x_0) = \int_{x_1:x_T} P(x_T) P_\theta(x_{T-1} \mid x_T) \cdots P_\theta(x_0 \mid x_1)\, dx_1:x_T$ | 与画面一致；$P(x_T)$ 没有下标 $\theta$ |
| 第 8 节 | 大 $T$ 是一开始 sample 的那一步（总步数），小 $t$ 是过程中的某一步 | 与口播一致 |
| 第 9 节 | DDPM lower bound：$\mathbb{E}_{q(x_1:x_T \mid x_0)}\left[\log \frac{P(x_0:x_T)}{q(x_1:x_T \mid x_0)}\right]$ | 与画面一致 |
| 第 9 节 | 老师口播「先计算 $Q$ of $X_0$ given $X_1$ 的概率，再乘上 $Q$ of $X_2$ given $X_1$」 | **口误**。画面为 $q(x_1:x_T \mid x_0) = q(x_1 \mid x_0) q(x_2 \mid x_1) \cdots q(x_T \mid x_{T-1})$，第一项是 $q(x_1 \mid x_0)$ |
| 全片 | 源视频分辨率 1280×720，时长 27:07 | 截图等比放大为 1920×1080，保留完整 16:9 画面，没有裁切 |
