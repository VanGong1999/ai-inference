# 【生成式AI】Diffusion Model 原理剖析 (3/4)（optional）——李宏毅 Diffusion Model 系列第 5 讲学习笔记

- 视频链接：https://www.youtube.com/watch?v=m6QchXTx6wA
- 时长：约 25:00
- 系列位置：学习顺序第 5 讲（本讲接着上一讲推导出来的变分下界，继续把它化成可以训练的形式）
- 本讲主题：**前向过程的闭式分布 $q(x_t\mid x_0)$**、**变分下界的三项分解**、**后验分布 $q(x_{t-1}\mid x_t, x_0)$ 的推导**、**两个高斯之间 KL 散度的最小化**、**把“预测均值”化成“预测噪声”**，最后与 DDPM 的采样算法（Algorithm 2）对照，并讨论 $\alpha$（$\beta$）能否学习。

> 阅读说明：本讲数学较多。老师在课上**跳过了两段“太繁琐”的推导**（下界的整体整理、后验高斯的整理），只展示了综述论文 *Understanding Diffusion Models: A Unified Perspective*（https://arxiv.org/pdf/2208.11970.pdf）中的推导页。为了让本文可以替代看视频，下面把这两段跳过的推导也**逐步补全**，并标明哪些是老师口播内容、哪些是补充推导。

---

## 目录

1. 前向过程单步分布 $q(x_t\mid x_{t-1})$
2. 从 $x_0$ 一步到位得到 $x_t$：$q(x_t\mid x_0)$ 的闭式推导
3. 变分下界的整体整理（综述论文推导页）
4. 下界的三项：重建项、先验匹配项、去噪匹配项
5. 后验分布 $q(x_{t-1}\mid x_t, x_0)$：含义与贝叶斯公式
6. 后验分布仍然是高斯：均值与方差的完整推导
7. 最小化 KL 散度：让两个高斯的均值相等
8. 训练时如何采样 $x_0$ 与 $x_t$
9. 从“预测 $x_0$”到“预测噪声 $\epsilon$”
10. 与采样算法 Algorithm 2 对照
11. 学生提问：$\alpha$ 能不能学？$\beta$ 的 schedule
12. 核心直觉与工程经验
13. 公式与数字核对 / 口播勘误

---

## 1. 前向过程单步分布 $q(x_t\mid x_{t-1})$（00:00–01:31）

老师开场直接问：“**这个 $q$ 怎么算呢？**”先看 $q(x_t\mid x_{t-1})$ 怎么算。

![前向过程单步加噪：x(t-1) 乘根号 1 减 beta(t)，加上根号 beta(t) 乘标准高斯噪声](slides/slide_01.webp)

- 在 **DDPM** 里，$x_t$ 与 $x_{t-1}$ 的关系是：

$$
x_t = \sqrt{1-\beta_t}\, x_{t-1} + \sqrt{\beta_t}\, \epsilon,\qquad \epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

- 其中 $\beta_t$ 是**事先准备好的值**。你会先定一串值 $\beta_1,\beta_2,\ldots,\beta_T$，**必须事先定好**。
- **它有点像 hyperparameter（超参数），可以调**：就像网络有几层、learning rate 一样可以调，调了也会影响结果。
- $\beta_t$ 代表**在第 $t$ 步要加多大的噪声**。
- 噪声 $\epsilon$ 从**均值是 0、方差是 1 的高斯分布**中 sample 出来，前面乘上 $\sqrt{\beta_t}$ 就决定了噪声的大小。

**分布形式**：因为 $x_t$ 是“常数（给定 $x_{t-1}$ 时）乘以 $x_{t-1}$，再加上一个高斯噪声的线性变换”，所以 $q(x_t\mid x_{t-1})$ **仍然是一个高斯分布**：

$$
q(x_t\mid x_{t-1}) = \mathcal{N}\!\left(x_t;\; \sqrt{1-\beta_t}\, x_{t-1},\; \beta_t \mathbf{I}\right)
$$

- **均值**是 $\sqrt{1-\beta_t}\, x_{t-1}$；
- **方差**是 $\beta_t$，而且**每一个维度的方差都一样**（各向同性）。

---

## 2. 从 $x_0$ 一步到位得到 $x_t$：$q(x_t\mid x_0)$ 的闭式推导（01:31–08:00）

### 2.1 问题：逐步加噪 vs. 一步到位

![从 x0 逐步加噪得到 xt 的过程，引出 q(xt|x0)](slides/slide_02.webp)

- 接下来要算 $q(x_t\mid x_0)$。
- 直觉上的做法是：先产生 $x_0$，再产生 $x_1$，再产生 $x_2$，一直产生到 $x_t$，这样才能算出 $q(x_t\mid x_0)$ 的几率。
- **但是，$q(x_t\mid x_0)$ 的几率其实可以直接被算出来**。下面看怎么直接算。

### 2.2 前两步的关系，以及两次采样相互独立

![x1 与 x0、x2 与 x1 的关系，两次噪声采样相互独立 Ind.](slides/slide_03.webp)

$$
x_1 = \sqrt{1-\beta_1}\, x_0 + \sqrt{\beta_1}\, \epsilon_1,\qquad \epsilon_1\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

$$
x_2 = \sqrt{1-\beta_2}\, x_1 + \sqrt{\beta_2}\, \epsilon_2,\qquad \epsilon_2\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

- **这两个噪声 sample 的过程是 independent（独立）的**：虽然它们来自同一个分布，但这两次 sample 是独立的，**没有关系**。

### 2.3 代入：把 $x_1$ 带进 $x_2$ 的式子

![把 x1 的表达式代入 x2，得到 x2 与 x0 的关系，噪声仍是两项](slides/slide_04.webp)

把 $x_1$（画面中红色虚线框里的东西）带入 $x_2$ 的式子，就能得到 $x_2$ 与 $x_0$ 之间的关系：

$$
\begin{aligned}
x_2 &= \sqrt{1-\beta_2}\, x_1 + \sqrt{\beta_2}\, \epsilon_2 \\
&= \sqrt{1-\beta_2}\left(\sqrt{1-\beta_1}\, x_0 + \sqrt{\beta_1}\, \epsilon_1\right) + \sqrt{\beta_2}\, \epsilon_2 \\
&= \sqrt{1-\beta_2}\,\sqrt{1-\beta_1}\, x_0 + \sqrt{1-\beta_2}\,\sqrt{\beta_1}\, \epsilon_1 + \sqrt{\beta_2}\, \epsilon_2
\end{aligned}
$$

也就是：$x_2$ 等于 $x_0$ 乘上 $\sqrt{1-\beta_2}\sqrt{1-\beta_1}$，加上**某一个**从高斯分布 sample 出来的噪声乘 $\sqrt{\beta_1}\sqrt{1-\beta_2}$，再加上**另外一个**从同一个高斯分布 sample 出来的噪声乘 $\sqrt{\beta_2}$（两次 sample 独立）。

### 2.4 合并两个独立高斯噪声：两次采样等价于一次采样

![两个独立高斯噪声的加权和可以合并成一个高斯噪声，只 sample 一次](slides/slide_05.webp)

**关键事实**：从同一个高斯分布 sample 两次，分别乘上两个不同的权重再加起来，得到的分布，**可以简化成只 sample 一次**，前面乘上另外一个不同的权重。

原因：若 $\epsilon_1,\epsilon_2\stackrel{iid}{\sim}\mathcal{N}(\mathbf{0},\mathbf{I})$，则 $a\epsilon_1 + b\epsilon_2$ 仍是零均值高斯，其方差为

$$
\operatorname{Var}(a\epsilon_1 + b\epsilon_2) = a^2 + b^2 .
$$

这里 $a=\sqrt{1-\beta_2}\sqrt{\beta_1}$，$b=\sqrt{\beta_2}$，所以

$$
a^2+b^2 = (1-\beta_2)\beta_1 + \beta_2 = \beta_1 - \beta_1\beta_2 + \beta_2 = 1-(1-\beta_1)(1-\beta_2).
$$

因此

$$
\sqrt{1-\beta_2}\,\sqrt{\beta_1}\, \epsilon_1 + \sqrt{\beta_2}\, \epsilon_2 \;\overset{d}{=}\; \sqrt{1-(1-\beta_2)(1-\beta_1)}\;\bar{\epsilon},\qquad \bar{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I}).
$$

于是

$$
x_2 = \sqrt{(1-\beta_2)(1-\beta_1)}\, x_0 + \sqrt{1-(1-\beta_2)(1-\beta_1)}\;\bar{\epsilon}.
$$

- 本来从 $x_0$ 到 $x_2$ 的产生过程应该 **sample 两次**，但 **sample 两次得到的分布等同于 sample 一次**，只是前面乘的权重变成 $\sqrt{1-(1-\beta_2)(1-\beta_1)}$。

### 2.5 以此类推到第 $t$ 步，并引入 $\alpha_t$、$\bar{\alpha}_t$

![一般情形 q(xt|x0)：xt 等于 x0 乘连乘系数，加上合并后的噪声，并用 alpha 简化符号](slides/slide_06.webp)

以此类推，从 $x_0$ 到 $x_1$、$x_1$ 到 $x_2$，一直到 $x_{t-1}$ 到 $x_t$ 的整个过程可以全部合起来：

$$
x_t = \sqrt{1-\beta_1}\cdots\sqrt{1-\beta_t}\; x_0 + \sqrt{1-(1-\beta_1)\cdots(1-\beta_t)}\;\epsilon .
$$

为了简化接下来的符号，定义：

$$
\alpha_t = 1-\beta_t,\qquad \bar{\alpha}_t = \alpha_1\alpha_2\cdots\alpha_t = \prod_{s=1}^{t}\alpha_s .
$$

替换后：

- $\sqrt{1-\beta_1}\cdots\sqrt{1-\beta_t} = \sqrt{\bar{\alpha}_t}$；
- $\sqrt{1-(1-\beta_1)\cdots(1-\beta_t)} = \sqrt{1-\bar{\alpha}_t}$。

所以**闭式分布**为：

$$
\boxed{\;x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\qquad \epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})\;}
$$

$$
q(x_t\mid x_0) = \mathcal{N}\!\left(x_t;\; \sqrt{\bar{\alpha}_t}\, x_0,\; (1-\bar{\alpha}_t)\mathbf{I}\right)
$$

### 2.6 学生提问：合并后的那一次采样，和原来的两次采样有关系吗？

- 学生问：合并后 sample 到的结果，跟原来两次 sample 到的结果是不是有关系？
- 老师：**对，它们会是有关系的**。如果你在这边已经做了两次 sample 得到一个结果，然后要在那边产生一个一模一样的结果，那这个分布当然会跟这两个 sample 出来的结果有关系。
- **但是我们现在已经不需要前面这两次 sample 了**。我们要表达的意思是：**做两次独立 sample 得到的分布，跟做一次 sample 得到的分布是一模一样的**。那两次 sample 根本就不存在，没有“每一次都 sample”这件事情。
- 因为当你要**直接产生 $x_t$** 时，它是**一步到位**的。本来以为从 $x_0$ 到 $x_t$ 要做一次、再做一次……总共做 $t$ 次 sample 才会得到它；其实**整个过程一步到位，做一次 sample 就可以产生 $x_t$**，而且这样得到的 $x_t$ 的分布，跟透过整个逐步过程得到的 $x_t$ 的分布**一模一样**。
- 我们**只需要最后那个分布**：只要我们在意的是给定干净图片 $x_0$ 时 $x_t$ 的分布，就不必经过逐步过程，一次 sample 就能得到一模一样的分布。

### 2.7 这个结论有什么用？

- 老师说：你可能会想“讲这个做什么？”**等一下它才会展现它的用处**，现在看起来略为“鸡肋”。
- 一个直接的好处是**节省 sample 的时间**：本来要 sample 1000 步很花时间，现在**一次就可以到位**。
- 老师提醒大家把这个当作一个**技巧**记住，接下来继续。

---

## 3. 变分下界的整体整理（综述论文推导页）（08:00–09:01）

![综述论文中变分下界从 ELBO 整理到三项的完整推导，式 (47) 到 (58)](slides/slide_07.webp)

- 老师指出：这一项（上一讲得到的下界）是我们**真正要 maximize 的 lower bound**，接下来要**经过一番整理，变成可以算的样子**。
- 老师本来想把这个过程做成投影片，但做到一半觉得**实在太烦**，于是决定**直接截一篇 overview paper 里的计算过程**，并说“我们就不计算它了……这个太复杂了，不适合在上课的时候讲”，把链接放在投影片上：*Understanding Diffusion Models: A Unified Perspective*，https://arxiv.org/pdf/2208.11970.pdf 。
- 经过一番推导之后，最下面一行就是我们真正要去 minimize/maximize 的东西。
- 老师强调：**这里面其实没有什么高深的数学，就是不断的换符号而已，这边都是等号，不断的换符号。**

### 3.1 补充：把综述论文推导页逐步写出来

上一讲已经通过 Jensen 不等式得到（对应画面式 (47)、(50)）：

$$
\log p(\boldsymbol{x}) \ge \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_{0:T})}{q(x_{1:T}\mid x_0)}\right],
$$

因此要 **maximize**

$$
\mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{P(x_0:x_T)}{q(x_1:x_T\mid x_0)}\right].
$$

**第 1 步：按马尔可夫链展开联合分布。** 逆向过程 $p_\theta(x_{0:T}) = p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1}\mid x_t)$，前向过程 $q(x_{1:T}\mid x_0) = \prod_{t=1}^{T} q(x_t\mid x_{t-1})$：

$$
= \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_T)\prod_{t=1}^{T} p_\theta(x_{t-1}\mid x_t)}{\prod_{t=1}^{T} q(x_t\mid x_{t-1})}\right]
$$

**第 2 步：把 $t=1$ 那一项单独拆出来**（因为 $p_\theta(x_0\mid x_1)$ 对应重建）：

$$
= \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_T)\,p_\theta(x_0\mid x_1)\prod_{t=2}^{T} p_\theta(x_{t-1}\mid x_t)}{q(x_1\mid x_0)\prod_{t=2}^{T} q(x_t\mid x_{t-1})}\right]
$$

**第 3 步：关键技巧——在分母中引入 $x_0$，改写成后验。** 由马尔可夫性与贝叶斯公式，

$$
q(x_t\mid x_{t-1}) = q(x_t\mid x_{t-1}, x_0) = \frac{q(x_{t-1}\mid x_t, x_0)\, q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)} ,
$$

所以

$$
\prod_{t=2}^{T} q(x_t\mid x_{t-1}) = \prod_{t=2}^{T} \frac{q(x_{t-1}\mid x_t, x_0)\, q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)} ,
$$

代入得到

$$
= \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_T)\,p_\theta(x_0\mid x_1)\prod_{t=2}^{T} p_\theta(x_{t-1}\mid x_t)}{q(x_1\mid x_0)\prod_{t=2}^{T} q(x_t\mid x_{t-1}, x_0)}\right].
$$

**第 4 步：把乘积的对数拆成对数之和**：

$$
= \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_T)\,p_\theta(x_0\mid x_1)}{q(x_1\mid x_0)} + \log \prod_{t=2}^{T} \frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t, x_0)}\right]
$$

**第 5 步：对分母中的连乘做“望远镜”约分。** 上式分母里的连乘展开为

$$
\prod_{t=2}^{T} \frac{q(x_{t-1}\mid x_t, x_0)\, q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)} = \frac{q(x_T\mid x_0)}{q(x_1\mid x_0)} \prod_{t=2}^{T} q(x_{t-1}\mid x_t, x_0),
$$

因为中间的 $q(x_t\mid x_0)$ 与 $q(x_t\mid x_0)$ 逐项相消，只剩 $q(x_T\mid x_0)$ 和 $q(x_1\mid x_0)$。于是

$$
= \mathbb{E}_{q(x_{1:T}\mid x_0)}\left[\log \frac{p(x_T)\,p_\theta(x_0\mid x_1)}{q(x_T\mid x_0)} + \log \prod_{t=2}^{T} \frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t, x_0)} \right. \\
\left. {} + \log\frac{q(x_1\mid x_0)}{q(x_1\mid x_0)}\right]
$$

（这一步在论文中以等价的中间形式呈现：$q(x_1\mid x_0)$ 先被约掉，再把 $q(x_T\mid x_0)$ 放到第一项分母。）

**第 6 步：把第一项拆成两项**：

$$
\log \frac{p(x_T)\,p_\theta(x_0\mid x_1)}{q(x_T\mid x_0)} = \log p_\theta(x_0\mid x_1) + \log \frac{p(x_T)}{q(x_T\mid x_0)},
$$

并且

$$
\log \prod_{t=2}^{T} \frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t, x_0)} = \sum_{t=2}^{T} \log \frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t, x_0)} .
$$

**第 7 步：把期望分配到每一项，并利用边缘化**：

$$
\begin{aligned}
=&\ \mathbb{E}_{q(x_1\mid x_0)}\left[\log p_\theta(x_0\mid x_1)\right] + \mathbb{E}_{q(x_T\mid x_0)}\left[\log \frac{p(x_T)}{q(x_T\mid x_0)}\right] \\
&+ \sum_{t=2}^{T} \mathbb{E}_{q(x_t, x_{t-1}\mid x_0)}\left[\log \frac{p_\theta(x_{t-1}\mid x_t)}{q(x_{t-1}\mid x_t, x_0)}\right]
\end{aligned}
$$

**第 8 步：写成 KL 散度。** 利用 $\mathbb{E}_{q}\!\left[\log\frac{p}{q}\right] = -D_{\mathrm{KL}}(q\,\|\,p)$：

$$
\boxed{\begin{aligned}
\log p(x)\ \ge\ &\underbrace{\mathbb{E}_{q(x_1\mid x_0)}\left[\log p_\theta(x_0\mid x_1)\right]}_{\text{reconstruction term}}
- \underbrace{D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\,\|\,p(x_T)\right)}_{\text{prior matching term}} \\
&- \underbrace{\sum_{t=2}^{T} \mathbb{E}_{q(x_t\mid x_0)}\left[D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t, x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)\right]}_{\text{denoising matching term}}
\end{aligned}}
$$

---

## 4. 下界的三项：重建项、先验匹配项、去噪匹配项（09:01–12:14）

![DDPM 的 log P(x) 下界，由重建项、先验匹配项和去噪匹配项三项组成](slides/slide_08.webp)

老师把最后一项放大来看，里面**总共有三项**。

### 4.1 第一项：重建项

$$
\mathbb{E}_{q(x_1\mid x_0)}\left[\log p_\theta(x_0\mid x_1)\right]
$$

- 几率分布是 $q(x_1\mid x_0)$，对 $\log p_\theta(x_0\mid x_1)$ 取**期望值**。
- 含义：$x_1$ 只加了很少的噪声，从 $x_1$ 还原出 $x_0$ 的对数似然。

### 4.2 第二项：先验匹配项——与网络参数无关，可以不管

$$
- D_{\mathrm{KL}}\!\left(q(x_T\mid x_0)\,\|\,p(x_T)\right)
$$

- 这一项**其实不需要去管**。为什么？**它跟网络的参数没有关系**。
- 我们现在的目标是**找一组网络参数 $\theta$，去 maximize 这一个式子**（等价地 minimize 它的相反数）。
- $p(x_T)$ 是什么？它就是**从高斯分布 sample 出来的、全部都是杂讯的 image**，网络根本没办法影响这一项。
- $q(x_T\mid x_0)$ 呢？这个 $q$ 跟网络**完全没有关系**：$q$ 就是 diffusion process（前向过程），是**人工定好的**，跟网络的训练也没有关系。
- 所以这一项**无视它，可以直接拿掉**。

### 4.3 第三项：去噪匹配项——真正要在意的部分

![红框标出下界第三项去噪匹配项，蓝框标出其中的后验 q(x(t-1)|xt,x0)](slides/slide_09.webp)

$$
- \sum_{t=2}^{T} \mathbb{E}_{q(x_t\mid x_0)}\left[D_{\mathrm{KL}}\!\left(q(x_{t-1}\mid x_t, x_0)\,\|\,p_\theta(x_{t-1}\mid x_t)\right)\right]
$$

- 这一项看起来很复杂，外面有一个对 $t=2$ 到 $T$ 的 summation。老师先不管 summation，只看 summation 里面的东西。
- 期望所依据的分布是 $q(x_t\mid x_0)$；期望的内容是**两个分布之间的 KL divergence**。
- KL 里的第二个分布是 $p_\theta(x_{t-1}\mid x_t)$，即**由 $x_t$ 产生 $x_{t-1}$ 的分布**。**这一项是你可以操控的**，所以**确实要好好在意**，因为它跟网络有关。
- KL 里的第一个分布是 $q(x_{t-1}\mid x_t, x_0)$，**这是等一下要想办法算出来的**；然后想办法 minimize 这两个分布的 KL divergence。
- **第一项（重建项）与第三项的处理方法非常像**，所以老师接下来不讲第一项，有兴趣可以自己去翻原始论文；接下来只讲怎么 minimize 第三项。

老师小结：经过一番很恐怖的推导之后，现在要 maximize 的目标就是这个玩意；其中 KL 那一项（先验匹配项）不需要考虑，接下来示范第三项怎么做。

---

## 5. 后验分布 $q(x_{t-1}\mid x_t, x_0)$：含义与贝叶斯公式（12:15–15:35）

### 5.1 我们会算的三个分布

![列出已知的三个高斯分布：q(xt|x0)、q(x(t-1)|x0) 与 q(xt|x(t-1))](slides/slide_10.webp)

在第三项里，先看 $q(x_{t-1}\mid x_t, x_0)$ 这一项。**你会算吗？乍看之下还真不知道怎么算。** 因为之前学到的是：

- 知道怎么计算 $q(x_t\mid x_0)$：

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon
$$

- 知道怎么计算 $q(x_{t-1}\mid x_0)$：

$$
x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\, x_0 + \sqrt{1-\bar{\alpha}_{t-1}}\,\epsilon
$$

- 也知道怎么计算 $q(x_t\mid x_{t-1})$；
- **但是并不会算 $q(x_{t-1}\mid x_t, x_0)$**。怎么办？

### 5.2 这一项的含义

![示意图：给定 x0，经过扩散得到 xt-1 再到 xt，中间过程未观察到](slides/slide_11.webp)

- 假设我们已经看到 $x_0$ 和 $x_t$：先给了一张 image $x_0$，做了 $t$ 次 diffusion 得到了 $x_t$，也已经看到 $x_t$ 了，**但是中间的过程你没有看见**，然后问你：**$x_{t-1}$ 的分布应该长什么样子？**
- 所以它**不是**单纯“给你 $x_0$，问你 $x_{t-1}$ 的分布”——那是 $q(x_{t-1}\mid x_0)$，是会算的；给你 $x_0$ 问 $x_t$ 的分布也是会算的。
- 这个问题是：**给你 $x_0$，最后你也观察到产生了 $x_t$**；$x_0$ 经过一连串 diffusion process，中间你没有看，但知道 diffusion 完产生了 $x_t$，问你**中间的 $x_{t-1}$ 的分布长什么样子**。这就是 $q(x_{t-1}\mid x_t, x_0)$。

### 5.3 用贝叶斯公式改写成三个已知分布

![写出后验 q(x(t-1)|xt,x0) 的贝叶斯公式及分子分母展开](slides/slide_12.webp)

- 好在上面那**三项倒是我们会算的东西**，所以目标就是把这个东西**经过一番拆解化简，变成我们会算的东西**。
- 事实上：

$$
q(x_{t-1}\mid x_t, x_0) = \frac{q(x_t\mid x_{t-1})\, q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)} .
$$

**化简过程（老师说这个可以讲，因为它非常直觉）：**

1. 由条件概率定义，$q(x_{t-1}\mid x_t, x_0)$ 的**分子**是联合概率 $q(x_{t-1}, x_t, x_0)$，**分母**是 $q(x_t, x_0)$：

$$
q(x_{t-1}\mid x_t, x_0) = \frac{q(x_{t-1}, x_t, x_0)}{q(x_t, x_0)} .
$$

2. 分子按链式法则、并利用前向过程的马尔可夫性（给定 $x_{t-1}$ 后 $x_t$ 与 $x_0$ 无关）拆开：

$$
q(x_{t-1}, x_t, x_0) = q(x_0)\, q(x_{t-1}\mid x_0)\, q(x_t\mid x_{t-1}) .
$$

3. 分母拆开：

$$
q(x_t, x_0) = q(x_t\mid x_0)\, q(x_0) .
$$

4. 于是

$$
q(x_{t-1}\mid x_t, x_0) = \frac{q(x_t\mid x_{t-1})\, q(x_{t-1}\mid x_0)\, q(x_0)}{q(x_t\mid x_0)\, q(x_0)} .
$$

5. **分子分母的 $q(x_0)$ 可以消掉**（sample 到 $x_0$ 的几率在分子分母都有）：

$$
q(x_{t-1}\mid x_t, x_0) = \frac{q(x_t\mid x_{t-1})\, q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)} .
$$

![后验展开式中分子分母的三个分布都标注为已知 Gaussian](slides/slide_13.webp)

- **这三项都是高斯分布**，它们的**均值和方差也都知道**。
- 但是，**把两个分布相乘，再除以一个东西，到底长什么样子呢？**

---

## 6. 后验分布仍然是高斯：均值与方差的完整推导（15:35–16:41）

![综述论文中后验 q(x(t-1)|xt,x0) 从贝叶斯公式整理成高斯的完整推导，式 (71) 到 (84)](slides/slide_14.webp)

- 老师说：接下来这一段**也不适合做成投影片**，于是再看 overview paper：经过一番疯狂的推导以后，因为这三个 distribution 都是知道的，知道它们的 probability density function 长什么样子，**带进去硬推**，推完以后的结果是：**它仍然是一个高斯分布**，这个高斯分布的均值和方差分别长成下面的样子。
- 老师看均值：均值是 **$x_0$ 前面乘一些东西，加上 $x_t$ 前面乘一些东西，再除以一个东西**，也就是**把 $x_0$ 跟 $x_t$ 做 interpolation（插值）**。
- 老师评价：**这个答案也还蛮合理的**——$x_{t-1}$ 的分布，应该就是 $x_0$ 跟 $x_t$ 做某种 interpolation，权重就写在这里。
- 于是我们知道了 $q(x_{t-1}\mid x_t, x_0)$ 长什么样子。

### 6.1 补充：逐步推导后验高斯

**第 1 步（式 71）**：贝叶斯公式

$$
q(x_{t-1}\mid x_t, x_0) = \frac{q(x_t\mid x_{t-1}, x_0)\, q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)} .
$$

**第 2 步（式 72）**：代入三个高斯的密度

$$
\begin{aligned}
q(x_t\mid x_{t-1}) &= \mathcal{N}\!\left(x_t;\ \sqrt{\alpha_t}\, x_{t-1},\ (1-\alpha_t)\mathbf{I}\right),\\
q(x_{t-1}\mid x_0) &= \mathcal{N}\!\left(x_{t-1};\ \sqrt{\bar{\alpha}_{t-1}}\, x_0,\ (1-\bar{\alpha}_{t-1})\mathbf{I}\right),\\
q(x_t\mid x_0) &= \mathcal{N}\!\left(x_t;\ \sqrt{\bar{\alpha}_t}\, x_0,\ (1-\bar{\alpha}_t)\mathbf{I}\right).
\end{aligned}
$$

**第 3 步（式 73）**：只保留与 $x_{t-1}$ 有关的部分（$\propto$ 表示相差一个与 $x_{t-1}$ 无关的常数因子）

$$
q(x_{t-1}\mid x_t, x_0) \propto \exp\left\{-\frac{1}{2}\left[\frac{(x_t-\sqrt{\alpha_t}\,x_{t-1})^2}{1-\alpha_t} + \frac{(x_{t-1}-\sqrt{\bar{\alpha}_{t-1}}\,x_0)^2}{1-\bar{\alpha}_{t-1}} - \frac{(x_t-\sqrt{\bar{\alpha}_t}\,x_0)^2}{1-\bar{\alpha}_t}\right]\right\}.
$$

**第 4 步（式 74）**：第三项与 $x_{t-1}$ 无关，可以并入常数：

$$
\propto \exp\left\{-\frac{1}{2}\left[\frac{(x_t-\sqrt{\alpha_t}\,x_{t-1})^2}{1-\alpha_t} + \frac{(x_{t-1}-\sqrt{\bar{\alpha}_{t-1}}\,x_0)^2}{1-\bar{\alpha}_{t-1}}\right]\right\}.
$$

**第 5 步（式 75）**：展开平方

$$
= \exp\left\{-\frac{1}{2}\left[\frac{x_t^2 - 2\sqrt{\alpha_t}\,x_t x_{t-1} + \alpha_t x_{t-1}^2}{1-\alpha_t} + \frac{x_{t-1}^2 - 2\sqrt{\bar{\alpha}_{t-1}}\,x_{t-1}x_0 + \bar{\alpha}_{t-1}x_0^2}{1-\bar{\alpha}_{t-1}}\right]\right\}.
$$

**第 6 步（式 76）**：把不含 $x_{t-1}$ 的项（$x_t^2$、$\bar{\alpha}_{t-1}x_0^2$）并入常数 $C(x_t,x_0)$，只留下

$$
\propto \exp\left\{-\frac{1}{2}\left[\frac{\alpha_t}{1-\alpha_t}x_{t-1}^2 + \frac{1}{1-\bar{\alpha}_{t-1}}x_{t-1}^2 - \frac{2\sqrt{\alpha_t}\,x_t}{1-\alpha_t}x_{t-1} - \frac{2\sqrt{\bar{\alpha}_{t-1}}\,x_0}{1-\bar{\alpha}_{t-1}}x_{t-1}\right]\right\}.
$$

**第 7 步（式 77–78）**：按 $x_{t-1}^2$ 与 $x_{t-1}$ 合并同类项

$$
= \exp\left\{-\frac{1}{2}\left[\left(\frac{\alpha_t}{1-\alpha_t} + \frac{1}{1-\bar{\alpha}_{t-1}}\right)x_{t-1}^2 - 2\left(\frac{\sqrt{\alpha_t}\,x_t}{1-\alpha_t} + \frac{\sqrt{\bar{\alpha}_{t-1}}\,x_0}{1-\bar{\alpha}_{t-1}}\right)x_{t-1}\right]\right\}.
$$

**第 8 步（式 79）**：$x_{t-1}^2$ 的系数通分

$$
\frac{\alpha_t}{1-\alpha_t} + \frac{1}{1-\bar{\alpha}_{t-1}} = \frac{\alpha_t(1-\bar{\alpha}_{t-1}) + 1-\alpha_t}{(1-\alpha_t)(1-\bar{\alpha}_{t-1})} = \frac{\alpha_t - \bar{\alpha}_t + 1 - \alpha_t}{(1-\alpha_t)(1-\bar{\alpha}_{t-1})} = \frac{1-\bar{\alpha}_t}{(1-\alpha_t)(1-\bar{\alpha}_{t-1})},
$$

其中用到 $\bar{\alpha}_t = \alpha_t\bar{\alpha}_{t-1}$。

**第 9 步（式 80）**：$x_{t-1}$ 的系数通分

$$
\frac{\sqrt{\alpha_t}\,x_t}{1-\alpha_t} + \frac{\sqrt{\bar{\alpha}_{t-1}}\,x_0}{1-\bar{\alpha}_{t-1}} = \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})\,x_t + \sqrt{\bar{\alpha}_{t-1}}(1-\alpha_t)\,x_0}{(1-\alpha_t)(1-\bar{\alpha}_{t-1})} .
$$

**第 10 步（式 81）**：提出 $x_{t-1}^2$ 的系数

$$
= \exp\left\{-\frac{1}{2}\left(\frac{1-\bar{\alpha}_t}{(1-\alpha_t)(1-\bar{\alpha}_{t-1})}\right)\left[x_{t-1}^2 - 2\,\frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})\,x_t + \sqrt{\bar{\alpha}_{t-1}}(1-\alpha_t)\,x_0}{1-\bar{\alpha}_t}\, x_{t-1}\right]\right\}.
$$

**第 11 步（式 82–83）**：配方成 $\frac{1}{2\sigma^2}(x_{t-1}-\mu)^2$ 的形式，读出方差与均值：

$$
\boxed{\;q(x_{t-1}\mid x_t, x_0) = \mathcal{N}\!\left(x_{t-1};\ \tilde{\mu}_t(x_t, x_0),\ \tilde{\beta}_t\,\mathbf{I}\right)\;}
$$

$$
\tilde{\mu}_t(x_t, x_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\, x_0 + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})\, x_t}{1-\bar{\alpha}_t},
\qquad
\tilde{\beta}_t = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t .
$$

（其中 $1-\alpha_t = \beta_t$。）

![后验 q(x(t-1)|xt,x0) 是高斯，均值是 x0 与 xt 的插值，方差为固定值](slides/slide_15.webp)

画面上给出的均值与方差正是：

$$
\text{Mean} = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\, x_0 + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})\, x_t}{1-\bar{\alpha}_t},
\qquad
\text{Variance} = \frac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\,\beta_t\, \mathbf{I}.
$$

---

## 7. 最小化 KL 散度：让两个高斯的均值相等（16:41–19:41）

### 7.1 两个高斯的 KL 散度有公式解，但不必真的算出来

![两个高斯之间 KL 散度的公式，以及左边分布固定、右边分布均值可调方差固定的示意图](slides/slide_16.webp)

- 接下来进一步看这个 KL divergence 要怎么算：要计算的是 $q(x_{t-1}\mid x_t, x_0)$ 与 $p_\theta(x_{t-1}\mid x_t)$ 两个分布的 KL divergence。
- **两个高斯分布的 KL divergence 是有公式解的**，画面下方给出：

$$
D_{\mathrm{KL}}\!\left(\mathcal{N}(\boldsymbol{x};\boldsymbol{\mu}_x,\boldsymbol{\Sigma}_x)\,\|\,\mathcal{N}(\boldsymbol{y};\boldsymbol{\mu}_y,\boldsymbol{\Sigma}_y)\right)
= \frac{1}{2}\left[\log\frac{|\boldsymbol{\Sigma}_y|}{|\boldsymbol{\Sigma}_x|} - d + \operatorname{tr}\!\left(\boldsymbol{\Sigma}_y^{-1}\boldsymbol{\Sigma}_x\right) + (\boldsymbol{\mu}_y-\boldsymbol{\mu}_x)^{T}\boldsymbol{\Sigma}_y^{-1}(\boldsymbol{\mu}_y-\boldsymbol{\mu}_x)\right]
$$

- 理论上，这两个高斯分布的均值和方差都知道，**套一下公式就可以计算**。
- **但是，其实可以用更简单的方法**，或者说**并不需要实际把 KL divergence 计算出来**，因为目标只是**minimize 这个 KL divergence**。

### 7.2 固定的一边 vs. 可调的一边

- $q(x_{t-1}\mid x_t, x_0)$ 是一个高斯分布，**它的均值和方差是固定住的**：它跟网络**没有半毛钱的关系**，这个 diffusion 过程是人工设定好的；一旦设定好，均值和方差就固定了。
- $p_\theta(x_{t-1}\mid x_t)$ 是**由网络决定的**，由 denoise model 决定。
- **但它的方差也是固定住的**：我们根本不考虑 denoise model 的 variance，**假设它输出的高斯分布每个维度的方差都是一个定值**，不讨论它。
- 其实**也有文献试图讨论（学习）方差，但好不了多少**，所以不讨论它的 variance，**只考虑它的均值**。
- 它的**均值倒是可以动的**，因为它取决于 denoise model。

### 7.3 最小化 KL 的唯一方法：让均值越接近越好

- 如果不知道 KL divergence 是什么，总之就是**让这两个分布越接近越好**。
- 其中一个分布**完全固定不能动**；另一个分布**可以动它的均值，但是“圈圈的大小”（方差）不能动**。
- 那唯一让它们越接近越好的方法，**就是让它们两个的均值越接近越好**：把右边这个分布的均值，想办法挪到跟左边这个分布一模一样。
- 也就是：让 $p_\theta(x_{t-1}\mid x_t)$ 的均值与 $q(x_{t-1}\mid x_t, x_0)$ 的均值越接近越好。

### 7.4 方差固定时的 KL 展开（补充）

设 $q = \mathcal{N}(\tilde{\mu}_t, \tilde{\beta}_t\mathbf{I})$，$p_\theta = \mathcal{N}(\mu_\theta(x_t,t), \sigma_t^2\mathbf{I})$，且 $\sigma_t^2$ 固定。代入上面的公式，$d$ 为数据维度：

$$
D_{\mathrm{KL}}(q\,\|\,p_\theta) = \frac{1}{2}\left[d\log\frac{\sigma_t^2}{\tilde{\beta}_t} - d + d\,\frac{\tilde{\beta}_t}{\sigma_t^2} + \frac{1}{\sigma_t^2}\left\|\mu_\theta(x_t,t) - \tilde{\mu}_t(x_t, x_0)\right\|^2\right].
$$

前三项都与 $\theta$ 无关，所以

$$
D_{\mathrm{KL}}(q\,\|\,p_\theta) = \frac{1}{2\sigma_t^2}\left\|\mu_\theta(x_t,t) - \tilde{\mu}_t(x_t, x_0)\right\|^2 + C,
$$

**最小化 KL 散度就等价于最小化两个均值之间的平方距离（MSE）**。

### 7.5 实际操作

- 左边 $q$ 的均值已知，长成上面那个样子。
- 右边的均值是**从 denoise model 跑出来的**：把 $x_t$ 丢进去，看它输出什么，输出的东西就是 $p_\theta(x_{t-1}\mid x_t)$ 的均值。
- 要让这两个均值越接近越好，左边是固定的，所以**实际上做的事情就是训练（tune）这个 denoise model，让它们越接近越好**。

---

## 8. 训练时如何采样 $x_0$ 与 $x_t$（19:41–20:53）

![从数据集 sample x0，再按闭式公式加上噪声得到 xt](slides/slide_17.webp)

- 因为前面的期望是对 $q(x_t\mid x_0)$ 取的，$x_0$ 是先给定的：
  1. **先从数据集（training data）里面拿一张 $x_0$ 出来**；
  2. 在给定 $x_0$ 的状态下，**把 $x_t$ sample 出来**。给定 $x_0$ 时 $x_t$ 是一个分布：把 $x_0$ 乘一个系数，加上噪声乘一个系数，得到 $x_t$。

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\qquad \epsilon\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$

- 这里正是第 2 节闭式结果的用处：**不必逐步加噪 $t$ 次，一次就能从 $x_0$ 得到任意时刻的 $x_t$**，而且训练时 $t$ 可以随机抽取。

---

## 9. 从“预测 $x_0$”到“预测噪声 $\epsilon$”（20:53–23:23）

### 9.1 denoise model 的目标

![denoise model 输入 xt 与 t，输出应逼近后验均值，均值是 x0 与 xt 的插值](slides/slide_18.webp)

- 接下来 denoise model 要做的事情就是：**吃一个 $x_t$、吃一个 $t$**，它输出的结果要跟 $q(x_{t-1}\mid x_t, x_0)$ 的均值越接近越好。
- 这个均值是 **$x_0$ 跟 $x_t$ 的某种 interpolation**：

$$
\tilde{\mu}_t(x_t, x_0) = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\, x_0 + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})\, x_t}{1-\bar{\alpha}_t}.
$$

- 所以 denoise model 的输入是 $x_t$ 和 $t$。
- 老师说：这一项其实也是 $x_{t-1}$ 的分布，所以也可以说，给了 $x_t$，我们希望它输出 $x_{t-1}$，**跟上次讲概念的时候是一样的**。
- **但实际上这一项里面没有 $x_{t-1}$，只有 $x_t$ 和 $x_0$**，所以**根本就不需要 involve $x_{t-1}$ 进来**；要做的事情是**用 $x_t$ 去 predict 这一项（均值）**。

### 9.2 把 $x_0$ 用 $x_t$ 和 $\epsilon$ 表示

![把 x0 用 xt 和噪声 epsilon 表示并代入后验均值，化简为只含 xt 与 epsilon 的形式](slides/slide_19.webp)

这一项还可以再做化简。$x_0$ 与 $x_t$ 的关系是已知的：

$$
x_t = \sqrt{\bar{\alpha}_t}\, x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon .
$$

移项：

$$
x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon = \sqrt{\bar{\alpha}_t}\, x_0
\qquad\Longrightarrow\qquad
x_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon}{\sqrt{\bar{\alpha}_t}} .
$$

把这一项带进去：

$$
\tilde{\mu}_t = \frac{\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\,\dfrac{x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon}{\sqrt{\bar{\alpha}_t}} + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})\, x_t}{1-\bar{\alpha}_t}.
$$

### 9.3 化简过程（老师说比较繁琐，没有放出来，这里补全）

利用 $\bar{\alpha}_t = \alpha_t\bar{\alpha}_{t-1}$，即 $\dfrac{\sqrt{\bar{\alpha}_{t-1}}}{\sqrt{\bar{\alpha}_t}} = \dfrac{1}{\sqrt{\alpha_t}}$：

$$
\sqrt{\bar{\alpha}_{t-1}}\,\beta_t\,\frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon}{\sqrt{\bar{\alpha}_t}} = \frac{\beta_t}{\sqrt{\alpha_t}}\left(x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon\right).
$$

所以

$$
\tilde{\mu}_t = \frac{\dfrac{\beta_t}{\sqrt{\alpha_t}}\left(x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon\right) + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})\, x_t}{1-\bar{\alpha}_t}.
$$

把含 $x_t$ 的两项合并。分子中 $x_t$ 的系数为

$$
\frac{\beta_t}{\sqrt{\alpha_t}} + \sqrt{\alpha_t}\,(1-\bar{\alpha}_{t-1})
= \frac{\beta_t + \alpha_t(1-\bar{\alpha}_{t-1})}{\sqrt{\alpha_t}}
= \frac{1-\alpha_t + \alpha_t - \alpha_t\bar{\alpha}_{t-1}}{\sqrt{\alpha_t}}
= \frac{1-\bar{\alpha}_t}{\sqrt{\alpha_t}} .
$$

所以 $x_t$ 部分为

$$
\frac{1}{1-\bar{\alpha}_t}\cdot\frac{1-\bar{\alpha}_t}{\sqrt{\alpha_t}}\,x_t = \frac{1}{\sqrt{\alpha_t}}\,x_t .
$$

噪声部分为

$$
-\frac{1}{1-\bar{\alpha}_t}\cdot\frac{\beta_t}{\sqrt{\alpha_t}}\sqrt{1-\bar{\alpha}_t}\,\epsilon = -\frac{1}{\sqrt{\alpha_t}}\cdot\frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon = -\frac{1}{\sqrt{\alpha_t}}\cdot\frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon .
$$

合并得到

$$
\boxed{\;\tilde{\mu}_t(x_t, x_0) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon\right)\;}
$$

![化简结果：后验均值等于 1 除以根号 alpha(t) 乘以 xt 减去系数乘噪声，噪声是实际需要网络预测的部分](slides/slide_20.webp)

### 9.4 结论：网络真正需要预测的只有噪声

- 所以 denoise model 需要输出的是

$$
\frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\epsilon\right).
$$

- 在这个要输出的目标里面，**其实只有 $\epsilon$ 是真正需要去 predict 的**。为什么？
  - **$\alpha_t$、$\bar{\alpha}_t$ 这些都是常数**：它们在训练之前早就设定好了，只要把它们算出来就好；
  - **$x_t$ 没什么好算的**：它就是输入，早就知道了；
  - **唯一我们不知道、需要网络帮我们算出来的，就只有 $\epsilon$**。
- 所以**唯一需要预测的，就是加到 $x_t$ 里面的那个 noise**。
- 于是你会发现：**这个式子跟 sampling 的时候的那个式子是一模一样的**，denoise model 要输出的就是这一项。

---

## 10. 与采样算法 Algorithm 2 对照（23:06–23:23）

![DDPM 采样算法 Algorithm 2，更新式中使用网络预测的噪声 epsilon_theta](slides/slide_21.webp)

画面中的 **Algorithm 2 Sampling**：

1. $\mathbf{x}_T \sim \mathcal{N}(\mathbf{0},\mathbf{I})$
2. **for** $t = T,\ldots,1$ **do**
3. $\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0},\mathbf{I})$ if $t>1$, else $\mathbf{z}=\mathbf{0}$
4. $\qquad \mathbf{x}_{t-1} = \dfrac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t - \dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\,\boldsymbol{\epsilon}_\theta(\mathbf{x}_t, t)\right) + \sigma_t \mathbf{z}$
5. **end for**
6. **return** $\mathbf{x}_0$

- 第 4 行括号里的部分，正是第 9 节推出来的后验均值：把真实噪声 $\epsilon$ 换成网络预测的噪声 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)$。
- 再加上 $\sigma_t\mathbf{z}$，对应从该高斯分布中采样（最后一步 $t=1$ 时不加噪声）。
- 画面左侧同时列出了 $x_0$ 的反解：

$$
x_t = \sqrt{\bar{\alpha}_t}\,x_0 + \sqrt{1-\bar{\alpha}_t}\,\epsilon,\quad
x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon = \sqrt{\bar{\alpha}_t}\,x_0,\quad
\frac{x_t - \sqrt{1-\bar{\alpha}_t}\,\epsilon}{\sqrt{\bar{\alpha}_t}} = x_0 .
$$

---

## 11. 学生提问：$\alpha$ 能不能学？$\beta$ 的 schedule（23:23–24:59）

- 学生问：**为什么不学 $\alpha$？**
- 老师：在 diffusion model 里面，**$\alpha$ 就当作是一个事先设好的 parameter**。
- 如果你心情好，想要训练一下 $\alpha$，可不可以？**其实 DDPM 一开始有写，他们试图训练了一下 $\alpha$，结果没有比较好，之后都不要管这个 $\alpha$ 了。**
- 可能也不是设任意值效果都差不多：DDPM 里面有一个 **schedule**。
- $\alpha$ 是谁决定的？记得前面讲的：

$$
\alpha_t = 1-\beta_t,\qquad \bar{\alpha}_t = \alpha_1\alpha_2\cdots\alpha_t .
$$

所以**真正需要决定的是 $\beta_t$**。
- $\beta_t$ 能不能 learn？**可以 learn，但是 DDPM 论文一开始就说，learn 了没有比较好**，所以他们就不 learn，**要用手设**。
- 手设怎么样比较好？论文里给的一个建议是：**$\beta$ 由小到大**，一开始是比较小的值，后来越来越大。
- 但增加的过程应该怎么设比较好？其实不知道，他们就设了一个 **linear（线性）增加**的过程。
- 后来有另外一篇 paper，老师记得标题应该就叫 **Improved DDPM**，他们试了别的 $\beta$ 的 schedule 会不会比较好，**试出了一个比较好的 schedule**。
- 所以这有点像是**需要调的超参数**。

---

## 12. 核心直觉与工程经验

1. **前向加噪可以一步到位**：多次独立高斯噪声的加权和仍是高斯，方差相加，因此 $x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$。**训练时随机抽 $t$，直接构造 $x_t$，不需要循环 $t$ 步**，这是 DDPM 训练高效的关键。
2. **$\beta_t$ 是事先定好的超参数**，类似层数、learning rate；$\alpha_t = 1-\beta_t$，$\bar{\alpha}_t$ 是累乘。
3. **变分下界的整理“没有高深数学，只是不断换符号”**，核心技巧是把 $q(x_t\mid x_{t-1})$ 改写成含 $x_0$ 的后验 $q(x_{t-1}\mid x_t,x_0)$，再望远镜约分。
4. **下界三项中，先验匹配项与网络无关，可以丢掉**；重建项与去噪匹配项处理方式类似，重点处理去噪匹配项。
5. **$q(x_{t-1}\mid x_t,x_0)$ 的含义**：已知起点 $x_0$ 和终点 $x_t$，推断中间 $x_{t-1}$ 的分布。它可由贝叶斯公式写成三个已知高斯的组合，**结果仍是高斯**，均值为 $x_0$ 与 $x_t$ 的插值。
6. **训练时 $x_0$ 已知**，所以后验可以算出来，作为“标准答案”；生成时 $x_0$ 未知，才需要网络去逼近。
7. **方差固定时，最小化两个高斯的 KL 散度等价于最小化均值的平方误差**。DDPM 把逆向方差设为固定值；有文献尝试学习方差，但提升不大。
8. **预测均值可以等价改写为预测 $x_0$，再改写为预测噪声 $\epsilon$**。目标式中 $\alpha_t,\bar{\alpha}_t$ 是常数、$x_t$ 是输入，**网络唯一需要预测的是加进去的噪声**。
9. **训练目标与采样公式一致**：采样时用 $\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)$ 替换真实噪声，再加 $\sigma_t\mathbf{z}$。
10. **$\beta$ schedule 需要调**：DDPM 尝试学习 $\beta$ 没有变好，采用从小到大的线性 schedule；Improved DDPM 提出了更好的 schedule（余弦 schedule）。

---

## 13. 公式与数字核对 / 口播勘误

| 项目 | 核对结果 |
|---|---|
| 单步前向 | $x_t=\sqrt{1-\beta_t}x_{t-1}+\sqrt{\beta_t}\epsilon$，均值 $\sqrt{1-\beta_t}x_{t-1}$，方差 $\beta_t$，各维相同。与画面一致。 |
| 两步合并 | $(1-\beta_2)\beta_1+\beta_2 = 1-(1-\beta_1)(1-\beta_2)$，合并噪声系数为 $\sqrt{1-(1-\beta_2)(1-\beta_1)}$。与画面一致。 |
| 闭式 | $x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon$，$\alpha_t=1-\beta_t$，$\bar{\alpha}_t=\prod_{s\le t}\alpha_s$。与画面一致。 |
| 下界 | 重建项 $+\,\mathbb{E}[\log p_\theta(x_0\mid x_1)]$，先验匹配项 $-\mathrm{KL}(q(x_T\mid x_0)\|p(x_T))$，去噪匹配项 $-\sum_{t=2}^{T}\mathbb{E}_{q(x_t\mid x_0)}[\mathrm{KL}(q(x_{t-1}\mid x_t,x_0)\|p_\theta(x_{t-1}\mid x_t))]$。与画面一致。 |
| 后验贝叶斯 | $q(x_{t-1}\mid x_t,x_0)=\dfrac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}$，中间的 $q(x_0)$ 约掉。与画面一致。 |
| 后验均值 | $\dfrac{\sqrt{\bar{\alpha}_{t-1}}\beta_t x_0+\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})x_t}{1-\bar{\alpha}_t}$。与画面一致。 |
| 后验方差 | $\dfrac{1-\bar{\alpha}_{t-1}}{1-\bar{\alpha}_t}\beta_t$。与画面一致。 |
| 噪声形式 | $\tilde{\mu}_t=\dfrac{1}{\sqrt{\alpha_t}}\left(x_t-\dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon\right)$。与画面及 Algorithm 2 一致。 |
| 采样 | $\mathbf{x}_{t-1}=\dfrac{1}{\sqrt{\alpha_t}}\left(\mathbf{x}_t-\dfrac{1-\alpha_t}{\sqrt{1-\bar{\alpha}_t}}\boldsymbol{\epsilon}_\theta(\mathbf{x}_t,t)\right)+\sigma_t\mathbf{z}$，$t=1$ 时 $\mathbf{z}=\mathbf{0}$。与画面一致。 |
| 口播勘误 1 | 转写/口播中多次出现“minimize 这个 lower bound”。下界是对 $\log p(x)$ 的下界，**训练目标是 maximize 下界**；等价地 minimize 其负值（各项 KL）。老师在 11:51 处也说“要 maximize 的目标”。 |
| 口播勘误 2 | 老师说第一项“跟这一项（第三项）的处理方法非常像”，因此略过；本文同样只展开第三项。 |
| 口播勘误 3 | 口播提到“Improved DDPM”，对应论文为 *Improved Denoising Diffusion Probabilistic Models*，提出 cosine schedule。 |
| 说明 | 本视频没有中文字幕（人工与自动字幕均无），讲稿依据本地语音转写并对照画面公式整理；转写中的同音错误已按画面公式校正。 |
