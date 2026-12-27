# 李宏毅 DRL｜Lecture 2: Proximal Policy Optimization (PPO) 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握李宏毅深度强化学习（DRL）课程第 2 讲的全部内容：**on-policy 与 off-policy** 的区别、为什么要把 on-policy 的 policy gradient 改成 off-policy（**同一批经验重复使用多次**）、**Importance Sampling** 的一般形式与推导、Importance Sampling 的**方差问题**、把 Importance Sampling 用到 **trajectory** 与 **state-action pair** 层面的 policy gradient、从 gradient 反推 off-policy 目标函数、**PPO（KL penalty 版本，课上称 PPO1）** 与 **TRPO** 的对比、KL 是**行为上的距离而不是参数上的距离**、**PPO algorithm** 与 **Adaptive KL Penalty**、**PPO2（clipped surrogate objective）** 的公式与逐步图解，以及 PPO 论文中的 **MuJoCo 实验结果**。重点已用**加粗**标出。
>
> 关键 PPT 画面（含动画逐步展开后的完整页、讲者用激光笔/画笔标注的推导）已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **DRL Lecture 2: Proximal Policy Optimization (PPO)** |
| 视频 | https://www.youtube.com/watch?v=OAKAZhFmYoI |
| 播放列表 | [李宏毅 DRL](https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_)（**第 2** 集） |
| 时长 | **41:33**（约 2493 秒） |
| 上传日期 | **2018-06-09** |
| 频道 | **Hung-yi Lee** |
| 讲者 | **李宏毅（Hung-yi Lee）**，台湾大学 |
| 源视频分辨率 | **640×480**（4:3，28.33 fps）；截图把**完整原始画面**等比放大到 1440×1080 后**居中**放进 **1920×1080**，左右各留黑边，不裁切 |
| 相关论文 | PPO 论文：https://arxiv.org/abs/1707.06347 （屏幕右上角印出） |

**章节（视频自带章节）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | （开场：From on-policy to off-policy） |
| 08:30 | Issue of Importance Sampling |
| 25:50 | PPO / TRPO |
| 31:34 | PPO algorithm |
| 40:43 | Experimental Results |

**字幕说明**：本笔记口播依据 **YouTube 的繁体中文（zh-TW）字幕轨**，正文统一转写为简体中文。视频中有两段字幕缺失：**16:24–16:51** 与 **34:36–35:11**（后者字幕里直接写着「以下部分省略因為收音關係」）。这两段的内容根据**屏幕上的幻灯片与标注**补写，并在对应位置注明。专名、符号与数字以**屏幕为准**。

**画面说明**：截图均为源视频**完整画面**，统一 **1920×1080**。源画面是 4:3，因此左右有黑边，这不是裁切。画面右下角有录屏软件的 “Created with EverCam” 水印，TRPO 约束那一行被这个水印部分遮住（见第 8 节）。幻灯片是动画课件，同一页会逐步出现内容；截图取的是该页内容完整的那一帧，正文写全逐步出现的要点。

**符号约定**：屏幕上策略参数写作 $\theta$、示范策略写作 $\theta'$、第 $k$ 轮迭代的策略写作 $\theta^k$；轨迹写作 $\tau$（口播读作 tao）；策略写作 $\pi_\theta$。

---

## 目录

1. [开场与本节定位：从 on-policy 到 off-policy](#1-开场与本节定位从-on-policy-到-off-policy)
2. [On-policy vs. Off-policy](#2-on-policy-vs-off-policy)
3. [为什么 policy gradient 是 on-policy，以及它的问题](#3-为什么-policy-gradient-是-on-policy以及它的问题)
4. [Importance Sampling（重要性采样）的一般形式](#4-importance-sampling重要性采样的一般形式)
5. [Importance Sampling 的问题：期望相同，方差不同](#5-importance-sampling-的问题期望相同方差不同)
6. [把 Importance Sampling 用到 policy gradient：trajectory 层面](#6-把-importance-sampling-用到-policy-gradienttrajectory-层面)
7. [state-action 层面的 off-policy 梯度与目标函数](#7-state-action-层面的-off-policy-梯度与目标函数)
8. [PPO / TRPO：用 KL 约束让 θ 不要离 θ′ 太远](#8-ppo--trpo用-kl-约束让-θ-不要离-θ-太远)
9. [PPO algorithm（PPO1）与 Adaptive KL Penalty](#9-ppo-algorithmppo1与-adaptive-kl-penalty)
10. [PPO2：clipped surrogate objective](#10-ppo2clipped-surrogate-objective)
11. [实验结果：PPO 与其他方法在 MuJoCo 上的比较](#11-实验结果ppo-与其他方法在-mujoco-上的比较)
12. [工程经验](#12-工程经验)
13. [数字核对与口播勘误](#13-数字核对与口播勘误)
14. [附录：本讲时间线](#14-附录本讲时间线)

---

## 1. 开场与本节定位：从 on-policy 到 off-policy

![00:20 本节标题页：From on-policy to off-policy / Using the experience more than once](slides/01_title_from_on_policy_to_off_policy.webp)

开场先交代今天的课程安排（00:12–00:25）：

- **先讲 PPO**：**PPO 是作业 4-1 会用到的东西**；
- **接下来讲 Q-learning**：**Q-learning 是作业 4-2 用到的东西**；
- **最后由助教讲一下作业 4-2**。

> 本视频本身只包含 PPO 部分，讲到实验结果就结束；Q-learning 与作业说明在后续视频中。

回顾与引入（00:25–00:41）：

- 上周做的事情是**复习 policy gradient**；
- 今天要讲的是 **policy gradient 的一个变形：PPO**；
- 上周已经讲过：**PPO 是现在 OpenAI default 的 reinforcement learning algorithm**。

标题页写着 **“From on-policy to off-policy”**，副标题 **“Using the experience more than once”**。这两行点明了本讲的主线：**PPO 的出发点，是把 on-policy 的训练改成 off-policy，让同一批经验（experience）可以被用不止一次。**

---

## 2. On-policy vs. Off-policy

![01:20 On-policy vs. Off-policy 的定义](slides/02_on_policy_vs_off_policy.webp)

讲 PPO 之前，先讲 **on-policy 与 off-policy 这两种 training 方法的区别**（00:41）。屏幕上的定义：

- **On-policy: The agent learned and the agent interacting with the environment is the same.**
- **Off-policy: The agent learned and the agent interacting with the environment is different.**

也就是：

- **On-policy**：**要 learn 的 agent** 与 **拿去跟环境互动的 agent** 是**同一个**；
- **Off-policy**：**要 learn 的 agent** 与 **和环境互动的 agent** **不是同一个**。

![01:35 用《棋魂》类比：左图「阿光下棋」，右图「佐为下棋、阿光在旁边看」](slides/03_hikaru_go_on_off_policy_analogy.webp)

讲者用**比较拟人化的讲法**和动画《棋魂》里的画面作比喻：

- **左边图，字幕「阿光下棋」**：要学习的那个 agent **一边跟环境互动，一边做学习**——这叫 **on-policy**；
- **右边图，字幕「佐為下棋、阿光在旁邊看」**：要学习的 agent **在旁边看别人玩，通过看别人玩来学习**——这叫 **off-policy**。

> 记忆法：**on-policy = 自己下场玩、自己学；off-policy = 看别人（另一个 policy）玩、从别人的经验里学。**

---

## 3. 为什么 policy gradient 是 on-policy，以及它的问题

### 3.1 之前讲的 policy gradient 是 on-policy

![02:40 On-policy → Off-policy：policy gradient 的梯度式，以及 on-policy 的问题](slides/04_pg_on_policy_resample.webp)

为什么要考虑 off-policy？先回想已经讲过的 **policy gradient**。它是 **on-policy** 的做法，原因是：

- 做 policy gradient 时需要一个 agent、一个 policy、一个 **actor**；
- 这个 actor **先去跟环境互动、收集数据**，收集很多条 **trajectory τ**；
- 再根据收集到的数据，按照 policy gradient 的式子去 **update policy 的参数**。

屏幕上的式子：

$$
\nabla \bar{R}_\theta = E_{\tau \sim p_\theta(\tau)}\big[R(\tau)\,\nabla \log p_\theta(\tau)\big]
$$

第一条要点（逐步出现）：

- **Use $\pi_\theta$ to collect data. When $\theta$ is updated, we have to sample training data again.**

所以 **拿去跟环境互动的 policy，和要 learn 的 policy 是同一个**，这就是 on-policy。

### 3.2 on-policy 的问题：每次更新参数后数据就作废

问题在于（02:35–03:33）：

- 更新式里的 **expectation 是对“现在的 policy $\theta$”所 sample 出来的 trajectory $\tau$** 做的；
- 所以一旦参数被 update，**从 $\theta$ 变成 $\theta'$，这个概率就不对了**，之前 sample 出来的 data 就**不能用了**；
- 因此 **policy gradient 是一个会花很多时间 sample data 的 algorithm**：大多数时间都在 sample data、让 agent 跟环境互动，之后才能 update 参数；
- **每次 update 完参数只能 update 一次**（只能做一次 gradient 更新），接下来就要**重新 collect data**，才能再次 update 参数。**这显然非常花时间。**

### 3.3 目标：用另一个 policy 收集的数据训练 θ，重复使用

![03:35 目标：用 π_θ′ 的样本训练 θ，θ′ 固定，因此可以重复使用样本](slides/05_goal_reuse_sample_data.webp)

第二条要点（逐步出现）：

- **Goal: Using the sample from $\pi_{\theta'}$ to train $\theta$. $\theta'$ is fixed, so we can re-use the sample data.**

从 on-policy 变成 off-policy 的好处（03:36–04:32）：

- 用**另外一个 policy、另外一个 actor $\theta'$** 去跟环境互动，用 **$\theta'$ collect 到的 data 去训练 $\theta$**；
- 如果能做到这一点，**$\theta'$ collect 到的 data 就可以用非常多次**；
- 讲者顺带纠正用词：做 gradient 更新时严格说是 **gradient ascent**，因为要 **maximize** 某个数值（口播先说 gradient descent，随即改口）；
- 于是可以**执行 gradient ascent 好几次、update 参数好几次，都只用同一笔 data**；
- **$\theta'$ 只要 sample 一次**，也许 sample 多一点 data，让 $\theta$ update 很多次，**这样会比较有效率**。

那怎么做呢？这就需要 **Importance Sampling（重要性采样）**。

---

## 4. Importance Sampling（重要性采样）的一般形式

### 4.1 能从 p 采样时：样本平均近似期望

![05:30 Importance Sampling：$E_{x\sim p}[f(x)] \approx \frac{1}{N}\sum_{i=1}^{N} f(x^i)$，$x^i$ 从 $p(x)$ 采样](slides/06_importance_sampling_expectation.webp)

**Importance Sampling 不是只能用在 RL 上，它是一个 general 的想法**，可以用在很多地方。先介绍这个一般想法（04:44）：

- 假设有一个函数 $f(x)$，要计算**从分布 $p$ sample $x$、再把 $x$ 代入 $f$ 得到的 $f(x)$ 的期望值**；
- 如果没有办法对分布 $p$ 做积分，可以从 $p$ 中 sample 一些数据 $x^i$；
- 这个期望值**约等于**把 sample 到的 $x^i$ 代入 $f$ 后取平均。

屏幕（下半部分 “Importance Sampling”）：

$$
E_{x\sim p}[f(x)] \approx \frac{1}{N}\sum_{i=1}^{N} f(x^i)
\qquad\text{（}x^i \text{ is sampled from } p(x)\text{）}
$$

**只要知道怎么从 $p$ sample，要算这个期望值，只需要从 $p$ sample 就好了。**

### 4.2 不能从 p 采样、只能从 q 采样时

![07:50 Importance Sampling 推导完成：上下同乘 q(x)，改写成对 q 的期望，乘上权重 p(x)/q(x)](slides/07_importance_sampling_derivation.webp)

现在的问题是：**没有办法从 $p$ sample data，只能从另外一个分布 $q$ sample data**。$q$ 可以是任何分布（在多数情况下成立）。

- 从 $q$ sample 出来的 $x^i$ **不能直接套上面的式子**，因为那个式子假设 $x^i$ 都是从 $p$ sample 出来的；直接套不会等于左边的期望值。

**修正方法**（06:26–07:20）：

1. 期望值本身就是积分：$\displaystyle E_{x\sim p}[f(x)] = \int f(x)\,p(x)\,dx$；
2. **上下同乘 $q(x)$**，不会改变任何东西：$\displaystyle = \int f(x)\,\frac{p(x)}{q(x)}\,q(x)\,dx$；
3. 这就变成**对从 $q$ 中 sample 出来的 $x$** 取期望：从 $q$ sample $x$，计算 $f(x)\cdot \frac{p(x)}{q(x)}$，再取期望。

屏幕上完整的一行（原来的样本平均被红色划掉，旁边红字写 **“We only have $x^i$ sampled from $q(x)$”**）：

$$
E_{x\sim p}[f(x)] = \int f(x)p(x)\,dx = \int f(x)\frac{p(x)}{q(x)}q(x)\,dx = E_{x\sim q}\!\left[f(x)\frac{p(x)}{q(x)}\right]
$$

### 4.3 importance weight 与适用条件

![08:25 蓝框标出 importance weight p(x)/q(x)](slides/08_importance_weight.webp)

- 左右两边**唯一不同的地方**是：左边从 $p$ sample，右边从 $q$ sample；
- 因为是从 $q$ sample，**每一笔 sample 出来的 data 需要乘上一个 weight**，用来**修正两个分布的差异**；
- 这个 weight 就是 **$\dfrac{p(x)}{q(x)}$**，屏幕上用蓝框标出，称为 **importance weight**。

**唯一的限制**：$q$ 不能在 $p$ 不为 0 的地方为 0，否则 $p/q$ 没有定义。只要 **$q(x)=0$ 时 $p(x)$ 也为 0**，$p/q$ 就有定义，就可以 apply Importance Sampling，把“从 $p$ sample”换成“从 $q$ sample”。

---

## 5. Importance Sampling 的问题：期望相同，方差不同

### 5.1 问题：p 和 q 不能差太多

![10:00 Issue of Importance Sampling：比较两个随机变量的方差，右上角方差公式](slides/09_issue_variance_question.webp)

进入章节 “Issue of Importance Sampling”。

- **理论上**可以把 $p$ 换成任何的 $q$，**但在实作上并没有那么容易**；
- **实作上 $p$ 和 $q$ 还是不能差太多**，差太多会有问题。

屏幕：

$$
E_{x\sim p}[f(x)] = E_{x\sim q}\!\left[f(x)\frac{p(x)}{q(x)}\right]
$$

$$
Var_{x\sim p}[f(x)] \qquad Var_{x\sim q}\!\left[f(x)\frac{p(x)}{q(x)}\right]
$$

右上角黄框给出方差公式：

$$
VAR[X] = E[X^2] - (E[X])^2
$$

**课堂提问**（09:11）：左边是 $f(x)$（$x$ 服从 $p$），右边是 $f(x)\frac{p(x)}{q(x)}$（$x$ 服从 $q$），两者**期望值相等**；如果**不算期望值而是算方差**，这两个方差会一样吗？讲者停顿让同学思考，然后说：**多数同学都觉得不会一样，没错，它们确实不一样。**

> **两个随机变量的 mean 一样，并不代表它们的 variance 一样。**

### 5.2 方差推导

![11:35 方差推导完成：右边随机变量的方差第一项多了 p(x)/q(x)](slides/10_variance_derivation.webp)

套用方差公式：

$$
Var_{x\sim p}[f(x)] = E_{x\sim p}[f(x)^2] - \big(E_{x\sim p}[f(x)]\big)^2
$$

$$
Var_{x\sim q}\!\left[f(x)\frac{p(x)}{q(x)}\right]
= E_{x\sim q}\!\left[\left(f(x)\frac{p(x)}{q(x)}\right)^2\right]
- \left(E_{x\sim q}\!\left[f(x)\frac{p(x)}{q(x)}\right]\right)^2
$$

对第二行做整理（讲者逐步指出）：

- 第一项里有 $f(x)^2$、有 $p(x)^2$、分母有 $q(x)^2$，而前面是**对 $q$ 取期望**；
- 写成积分时会把 $q$ 乘到前面，于是**分母的一个 $q$ 被消掉**；
- 再把 $p^2$ 拆成 $p\cdot p$，就可以改写成**对 $p$ 取期望**：

$$
= E_{x\sim p}\!\left[f(x)^2\frac{p(x)}{q(x)}\right] - \big(E_{x\sim p}[f(x)]\big)^2
$$

**比较两个方差**：

- 两者的**第二项相同**（因为两个期望值本来就相等，平方后也相等）；
- **差别在第一项**：off-policy（从 $q$ 采样）那一侧的第一项**多乘了 $\dfrac{p(x)}{q(x)}$**，从 $p$ 采样那一侧没有乘。

结论：

- 如果 **$p/q$ 差距很大**，这一项的**方差就会很大**；
- 虽然理论上期望一样——只要从 $p$、$q$ sample **够多次**，得到的结果会一样；
- 但如果 **sample 的次数不够多**，因为方差差距很大，**就有可能得到非常大的差别**。

### 5.3 具体例子：p 与 q 差距很大时会发生什么

![12:25 例子：蓝色 p(x) 集中在左侧，绿色 q(x) 集中在右侧，红色 f(x) 左负右正](slides/11_issue_example_distributions.webp)

如果前面的推导听不太懂也没关系，讲者举一个**具体例子**说明 $p$ 与 $q$ 差距很大时的问题。图中：

- **蓝色曲线**是 $p(x)$，**高峰在左侧**；
- **绿色曲线**是 $q(x)$，**高峰在右侧**；
- **红色曲线**是 $f(x)$：**左侧为负，经过中间后在右侧变为正并趋于平坦**。

![13:20 从 p 采样的期望是负的；只从 q 右侧采到少量样本时，估计值看起来是正的](slides/12_issue_few_samples_positive.webp)

- 要计算 $E_{x\sim p}[f(x)]$：因为在 $p(x)$ 概率很高的**左侧区域**，$f(x)$ 是**负的**，所以**这一项算出来是负的**（屏幕：**“$E_{x\sim p}[f(x)]$ is negative”**）；
- 改成从 $q$ sample：因为 $q$ 在**右侧**概率比较高，**如果 sample 的点不够多，可能都只 sample 到右侧**（图中右侧横轴上的三个绿点）；
- 这些点的 $f(x)\frac{p(x)}{q(x)}$ **都是正的**，取平均以后也是正的（屏幕：**“$E_{x\sim p}[f(x)]$ is positive?”**，这里左边的下标仍写成 $p$，意思是用 $q$ 的样本去估计这个量）。

![14:05 左侧偶尔采到的点带有 Very large weight，最终把估计拉回 negative](slides/13_issue_very_large_weight.webp)

为什么会这样？**因为 sample 的次数不够多。**

- sample 次数很少时，只能 sample 到右边；
- 左边虽然概率很低，但**不是没有可能**被 sample 到；
- 一旦好不容易 sample 到左边的点，因为左边 **$p$ 与 $q$ 差很多**（这里按图中右侧 $q$ 大、$p$ 小的对比，讲者口播说“这边 $p$ 很小，$q$ 很大”；对**左侧**而言则是 $p$ 大、$q$ 小，见文末勘误），这个好不容易 sample 到的**负值**会**被乘上一个非常巨大的 weight**（屏幕左侧绿点标注 **“Very large weight”**）；
- 这个巨大的权重可以**平衡掉**之前一直 sample 到 positive value 的情况；
- **eventually**，算出来的期望值**终究还是负的**（屏幕把 “positive?” 划掉，改写成 **“negative”**）。

但前提是**要 sample 够多次**；sample 不够时，左右两式就可能有很大的差距。**这就是 Importance Sampling 的问题。**

---

## 6. 把 Importance Sampling 用到 policy gradient：trajectory 层面

![15:30 回到 On-policy → Off-policy：梯度中加入 p_θ(τ)/p_θ′(τ)](slides/14_off_policy_trajectory_gradient.webp)

现在要把 Importance Sampling **用在 off-policy 的 case**，把 **on-policy training 的 algorithm 改成 off-policy training 的 algorithm**。

- 之前：拿 **$\theta$** 这个 policy 去跟环境互动，sample 出 trajectory $\tau$，再计算中括号里的那一项；
- 现在：**不用 $\theta$ 去跟环境互动**，而是假设有**另外一个 policy**，参数为 **$\theta'$**，它是**另外一个 actor**；
- **$\theta'$ 的工作是做 demonstration**，示范给 $\theta$ 看：它去跟环境互动，告诉 $\theta$ 互动会发生什么事，**借此来训练 $\theta$**；
- **要训练的是 $\theta$ 这个 model，$\theta'$ 只负责做 demo、负责跟环境互动。**

问题是：现在的 $\tau$ 是**从 $\theta'$ sample 出来的**，不是从 $\theta$ sample 出来的，但原来要求的式子是对 $\theta$ 的分布取期望。两个分布不一样，**没有关系**：本来从 $p$ sample，不能从 $p$ sample 时，**永远可以把 $p$ 换成另外一个 $q$，再补上一个 importance weight**。

于是把 $\theta$ 换成 $\theta'$ 以后，在中括号里补上 importance weight：

$$
\nabla \bar{R}_\theta = E_{\tau \sim p_{\theta'}(\tau)}\left[\frac{p_\theta(\tau)}{p_{\theta'}(\tau)} R(\tau)\,\nabla \log p_\theta(\tau)\right]
$$

- importance weight 就是：**某一个 trajectory $\tau$ 用 $\theta$ 算出来的概率，除以这个 trajectory 用 $\theta'$ 算出来的概率**。

这一项很重要：要 learn 的 actor $\theta$ 和 $\theta'$ 不太一样，**$\theta'$ 会遇到的状况、见到的情形，跟 $\theta$ 见到的不见得一样**，所以中间要有一个修正项。

> 16:24–16:51 这一段字幕缺失。画面停留在上面这页，讲者用激光笔依次指向期望下标的 $p_{\theta'}$ 和分母的 $p_{\theta'}(\tau)$，内容是在解释这个修正项。16:51 字幕恢复时说“所以我们做了一下修正”。

![17:20 修正后的要点：Sample the data from θ′；Use the data to train θ many times](slides/15_off_policy_sample_and_reuse.webp)

逐步出现的两条要点：

- **Sample the data from $\theta'$.**
- **Use the data to train $\theta$ many times.**

> 字幕 16:53–16:55 写的是“现在的 data 不是从 theta prime sample 出来的，是从 theta sample 出来的”，与屏幕和上下文相反，应为字幕识别错误，见文末勘误。

**从 $\theta$ 换成 $\theta'$ 的好处**（16:58–17:23）：

- 现在跟环境互动的是 $\theta'$ 而不是 $\theta$，所以 **sample 出来的东西跟 $\theta$ 本身没有关系**；
- 可以让 **$\theta'$ 互动、sample 一大堆 data** 以后，**$\theta$ update 参数很多次**；
- 直到 $\theta$ train 到一定程度、update 很多次以后，**$\theta'$ 再重新去做 sample**；
- **这就是 on-policy 换成 off-policy 的妙用。**

---

## 7. state-action 层面的 off-policy 梯度与目标函数

### 7.1 实际的 policy gradient 是按 state-action pair 计算的

![17:50 Gradient for update：按 (s_t, a_t) 计算的 policy gradient，右上角公式 ∇f(x) = f(x)∇log f(x)](slides/16_gradient_state_action_advantage.webp)

上周讲过：**实际做 policy gradient 时，并不是给一整条 trajectory $\tau$ 都一样的分数，而是每一个 state/action pair 分开计算。** 实际 update 用的 gradient 是：

$$
\text{Gradient for update}
= E_{(s_t,a_t)\sim \pi_\theta}\big[A^\theta(s_t,a_t)\,\nabla \log p_\theta(a_t^n\,|\,s_t^n)\big]
$$

右上角蓝框给出后面要用的公式：

$$
\nabla f(x) = f(x)\,\nabla \log f(x)
$$

- 用 $\theta$ 这个 actor sample 出 $s_t$ 和 $a_t$（state 和 action 的 pair）；
- 计算这个 state-action pair 的 **advantage**，也就是**它有多好**；
- 上周讲过，这一项是 **accumulated reward 减掉 bias**；忘了也没关系，反正它是估测出来的，**估测在 state $s_t$ 采取 action $a_t$ 是好还是不好**；
- 后面乘上 $\nabla \log p_\theta(a_t^n|s_t^n)$：**advantage 为正就增加这个 action 的概率，为负就减少它的概率**。

### 7.2 换成 θ′ 采样，并补上 importance weight

![19:50 换成从 π_θ′ 采样，并乘上 P_θ(s_t,a_t)/P_θ′(s_t,a_t)](slides/17_importance_weight_state_action.webp)

用 Importance Sampling 把 on-policy 变成 off-policy，从 $\theta$ 变成 $\theta'$：

- 现在的 $s_t, a_t$ **不是 $\theta$ 与环境互动 sample 到的 data**，而是**另一个 actor $\theta'$** 与环境互动 sample 到的，但拿来训练要调整参数的 model $\theta$；
- 因为 $\theta'$ 与 $\theta$ 是不同的 model，要做修正，修正项就是 importance weight：**$(s_t,a_t)$ 用 $\theta$ sample 出来的概率，除以用 $\theta'$ sample 出来的概率**。

$$
= E_{(s_t,a_t)\sim \pi_{\theta'}}\!\left[\frac{P_\theta(s_t,a_t)}{P_{\theta'}(s_t,a_t)} A^{\theta}(s_t,a_t)\,\nabla \log p_\theta(a_t^n\,|\,s_t^n)\right]
$$

### 7.3 advantage 的上标：实际来自采样数据

![20:40 A^θ′(s_t,a_t) 被划掉，旁边写 “This term is from sampled data.”，并展开联合概率](slides/18_advantage_from_sampled_data.webp)

需要注意 advantage 的上标：

- $A$ 有上标 $\theta$，代表这是 **actor $\theta$ 跟环境互动时计算出来的 $A$**；
- 但从 $\theta$ 换到 $\theta'$ 时，**这一项其实应该改成 $\theta'$，而不是 $\theta$**；
- 原因：$A$ 估测的是**在某个 state 采取某个 action 之后得到的 accumulated reward 减掉 baseline**。估 advantage 时，看的是在 $s_t$ 采取 $a_t$ 之后得到的 reward 总和再减 baseline；
- 之前是 $\theta$ 在跟环境互动，观察到的是 $\theta$ 能得到的 reward；**现在是 $\theta'$ 在跟环境互动，所以得到的 advantage 其实是根据 $\theta'$ estimate 出来的**。

屏幕上先把 $A^\theta$ 的上标圈出、旁边写出 $A^{\theta'}(s_t,a_t)$，随后把 $A^{\theta'}$ **划掉**，并注明 **“This term is from sampled data.”**

- 讲者说：**先不要管那么多，假设这两项可能是差不多的**；实际计算时，advantage 就是从采样到的数据中估出来的。

同一页接着把联合概率拆开（第三行）：

$$
= E_{(s_t,a_t)\sim \pi_{\theta'}}\!\left[\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta'}(a_t\,|\,s_t)}\frac{p_\theta(s_t)}{p_{\theta'}(s_t)} A^{\theta'}(s_t,a_t)\,\nabla \log p_\theta(a_t^n\,|\,s_t^n)\right]
$$

即 $P(s_t,a_t)$ 拆成 **$s_t$ 的概率乘上 given $s_t$ 时 $a_t$ 的概率**。

### 7.4 丢掉状态概率比 p_θ(s_t)/p_θ′(s_t)

![21:25 状态概率比 p_θ(s_t)/p_θ′(s_t) 被红线划掉](slides/19_drop_state_probability_ratio.webp)

接下来做一个假设：**model 是 $\theta$ 时看到 $s_t$ 的概率，与 model 是 $\theta'$ 时看到 $s_t$ 的概率差不多**，于是把 $\dfrac{p_\theta(s_t)}{p_{\theta'}(s_t)}$ **删掉**（屏幕上用红线划掉）。

为什么可以这样假设？

- **一个理由**：会看到什么 state，往往跟会采取什么 action 没有太大关系。例如玩不同的策略时（讲者举例 Atari 游戏），看到的游戏画面都差不多，所以也许不同的 $\theta$ 对 $s_t$ 没有影响；
- **更直觉的理由**：**这一项真的要算，你算得出来吗？** 要拿参数 $\theta$ 去跟环境互动，算 $s_t$ 出现的概率，这根本很难算；**尤其 input 是 image 时，同样的 $s_t$ 根本不会出现第二次**，所以没有办法估这一项，**干脆就无视这个问题**。

而 **given $s_t$ 产生 $a_t$ 的概率是会算的，而且很好算**：

- 手上有参数 $\theta$，它就是一个 network；把 $s_t$（游戏画面）带进去，它就会告诉你各个 action 的概率；
- 所以只要知道 $\theta$ 和 $\theta'$ 的参数，$\dfrac{p_\theta(a_t|s_t)}{p_{\theta'}(a_t|s_t)}$ 就可以算；
- 状态概率比不好算，就说服自己它不太会有影响，**只看 action 概率这一部分**。

### 7.5 从 gradient 反推目标函数

![22:50 反推出的 off-policy 目标函数 J^θ′(θ)](slides/20_off_policy_objective.webp)

现在得到一个新的 gradient。可以**从 gradient 反推原来的 objective function**，用右上角的公式：

$$
\nabla f(x) = f(x)\,\nabla \log f(x)
$$

- 梯度里有 $p_\theta$、下面有 $p_{\theta'}$、有 $A$、还有 $\nabla \log p_\theta$；
- 把 **$p_\theta$ 当作 $f(x)$**，则 $p_\theta \cdot \nabla \log p_\theta$ 合起来就是 $\nabla p_\theta$；
- 要还原没取 gradient 的样子，**把 gradient 拿掉**，就得到下面的式子：

$$
J^{\theta'}(\theta) = E_{(s_t,a_t)\sim \pi_{\theta'}}\!\left[\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta'}(a_t\,|\,s_t)} A^{\theta'}(s_t,a_t)\right]
$$

**记号的含义**（24:23–24:42）：

- **括号里的 $\theta$**：我们要 optimize 的参数；
- **上标 $\theta'$**：拿 $\theta'$ 去做 demonstration，**现在真正在跟环境互动的是 $\theta'$**，$\theta$ 不跟环境互动。

计算方式：用 $\theta'$ 与环境互动 sample 出 $s_t, a_t$，计算它们的 advantage，再乘上 $\dfrac{p_\theta(a_t|s_t)}{p_{\theta'}(a_t|s_t)}$。**这两个概率都好算**，advantage 可以从 sample 的结果中估测出来，所以**这一整项都可以算**。实际 update 参数时，就按照这个式子（的梯度）update。

![25:30 目标函数旁出现红字 “When to stop?”](slides/21_when_to_stop.webp)

屏幕在目标函数右边加上红字 **“When to stop?”**。现在虽然可以把 on-policy 换成 off-policy，但会遇到前面讲的 Importance Sampling 的 issue：

- **$p_\theta$ 与 $p_{\theta'}$ 不能差太多**，差太多 Importance Sampling 的结果就不好；
- 也就是说，**同一批数据不能无限次地拿来更新 $\theta$**：$\theta$ 更新得离采样用的 $\theta'$ 越来越远，importance weight 就越不可靠。**什么时候该停止用这批数据继续更新**，正是接下来 PPO 要解决的问题。

---

## 8. PPO / TRPO：用 KL 约束让 θ 不要离 θ′ 太远

### 8.1 PPO：把 KL 当作 penalty 放进目标函数

![27:20 Proximal Policy Optimization (PPO)：J^θ′_PPO(θ) = J^θ′(θ) − β KL(θ, θ′)](slides/22_ppo_objective.webp)

- PPO 的原始 paper，或它的前身 **TRPO** 的原始 paper，里面写了很多数学式，但**实际上做的事情**就是下面这样；
- off-policy 方法要 optimize 的是 $J^{\theta'}(\theta)$，但它牵涉到 Importance Sampling，而做 Importance Sampling 时 **$p_\theta$ 不能跟 $p_{\theta'}$ 差太多**：**做 demonstration 的 model 不能跟真正的 model 差太多**；
- 所以在 training 时**多加一个 constraint**：$\theta$ 与 $\theta'$ 这两个 model **output 的 action 的 KL divergence**。简单来说，这一项**衡量 $\theta$ 与 $\theta'$ 有多像**；
- 希望在 training 过程中，learn 出来的 $\theta$ 与 $\theta'$ **越像越好**，因为不像的话最后结果会不好。

屏幕（章节标题 **PPO / TRPO**）：

**Proximal Policy Optimization (PPO)**

$$
J^{\theta'}_{PPO}(\theta) = J^{\theta'}(\theta) - \beta\, KL(\theta, \theta')
$$

$$
J^{\theta'}(\theta) = E_{(s_t,a_t)\sim \pi_{\theta'}}\!\left[\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta'}(a_t\,|\,s_t)} A^{\theta'}(s_t,a_t)\right]
$$

- PPO 一方面 optimize 本来要 optimize 的东西，**再减去一个 constraint 项**；
- 这个 constraint **好像 regularization term 一样**，就像 machine learning 里的 **L1/L2 regularization**；它做的事情就是希望最后 learn 出来的 $\theta$ **不要跟 $\theta'$ 太不一样**。

### 8.2 TRPO：把 KL 当作硬约束

![28:40 PPO 与 TRPO 的式子同页对比](slides/23_ppo_trpo_comparison.webp)

**PPO 有一个前身叫做 TRPO**（Trust Region Policy Optimization）。屏幕下半部分：

**TRPO (Trust Region Policy Optimization)**

$$
J^{\theta'}_{TRPO}(\theta) = E_{(s_t,a_t)\sim \pi_{\theta'}}\!\left[\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta'}(a_t\,|\,s_t)} A^{\theta'}(s_t,a_t)\right]
$$

$$
KL(\theta,\theta') < \delta
$$

> TRPO 的约束那一行位于画面右下角，被录屏水印 “Created with EverCam” 部分遮住；结合可见的 “KL(θ, θ′) <” 与右边缘的 δ，以及口播“希望 theta 跟 theta prime 的 KL divergence 小於一個 delta”，约束为 $KL(\theta,\theta')<\delta$。

- TRPO 的目标函数与前面的 off-policy 目标**一样**；
- **唯一不一样的地方是 constraint 摆的位置不同**：PPO **直接把 constraint 放到要 optimize 的式子里面**，然后就可以用 gradient ascent 去 maximize；
- TRPO 则**把 KL divergence 当作 constraint**，希望 $KL(\theta,\theta') < \delta$；
- 用 gradient based optimization 时，**有 constraint 是很难处理的**。讲者提到上次助教讲了很多（TRPO 的推导），“我相信大家应该都没有听懂”，那个很难处理；
- 因为 TRPO 把 KL 约束当作**额外的 constraint**，没有放进 objective 里面，所以很难算。讲者的建议：**“如果你不想搬石头砸自己的脚的话，你就用 PPO 不要用 TRPO”**；
- **文献上的结果：PPO 跟 TRPO 可能 performance 差不多，但是 PPO 在实作上比 TRPO 容易得多。**

### 8.3 KL 衡量的是行为上的距离，不是参数上的距离

![31:10 右上角标注：“θ cannot be very different from θ′” 与 “Constraint on behavior not parameters”](slides/24_constraint_on_behavior.webp)

屏幕右上角逐步出现两行字：

- **θ cannot be very different from θ′**
- **Constraint on behavior not parameters**

要注意所谓的 KL divergence 到底指什么（28:35–31:30）：

- 讲者直接把 KL divergence 当作一个函数，input 是 $\theta$ 和 $\theta'$，但**意思并不是把 $\theta$、$\theta'$ 当作分布，去算这两个“参数分布”之间的距离**；
- **$\theta$ 与 $\theta'$ 的距离，不是参数上的距离，而是它们 behavior（行为）上的距离。**

区别：

- 有一个 actor 参数为 $\theta$，另一个 actor 参数为 $\theta'$；
- **参数上的距离**：算这两组参数有多像；
- **行为上的距离**：先输入一个 state $s$，actor 会对 **action space output 一个 distribution**；假设有 **3 个 actions**，就 output **3 个值**；
- 这里的 distance 是 **behavior distance**：给同样的 state 时，它们 output 的 **action 分布之间的差距**。两个 action 分布都是概率分布，所以可以计算它们的 **KL divergence**；
- **把不同 state 下 output 的两个分布的 KL divergence 平均起来**，才是这里所指的两个 actor 之间的 KL divergence。

为什么不直接算 $\theta$ 与 $\theta'$ 参数之间的距离？甚至不用 KL，用 **L1 或 L2 norm** 也可以保证 $\theta$ 与 $\theta'$ 很接近啊？

- 在 reinforcement learning 中考虑的**不是参数上的距离，而是 action 上的距离**；
- 因为对 actor 来说，**参数的变化跟 action 的变化不一定完全一致**：有时**参数小小变一下，output 的行为就差很多**；有时**参数变很多，output 的行为却没什么改变**；
- **真正在意的是 actor 行为上的差距，而不是参数上的差距。**
- 所以在做 PPO 时，**KL divergence 不是参数的距离，而是 action 的距离**。

---

## 9. PPO algorithm（PPO1）与 Adaptive KL Penalty

如果上面没听得很懂也没关系，后面还有 **PPO2**；这里讲的是 **PPO1**，它略为复杂。

### 9.1 算法步骤

![32:00 PPO algorithm：初始化 θ⁰，每轮用 θᵏ 收集数据并计算 advantage](slides/25_ppo_algorithm_collect_data.webp)

![32:40 PPO algorithm：目标 J^θᵏ(θ) 与 J^θᵏ_PPO(θ)，右侧 “Update parameters several times”](slides/26_ppo_algorithm_update_several_times.webp)

屏幕 **PPO algorithm** 逐步出现：

- **Initial policy parameters $\theta^0$**
- **In each iteration**
  - **Using $\theta^k$ to interact with the environment to collect $\{s_t, a_t\}$ and compute advantage $A^{\theta^k}(s_t, a_t)$**
  - **Find $\theta$ optimizing $J_{PPO}(\theta)$**

右上角蓝框：

$$
J^{\theta^k}(\theta) \approx \sum_{(s_t,a_t)} \frac{p_\theta(a_t\,|\,s_t)}{p_{\theta^k}(a_t\,|\,s_t)} A^{\theta^k}(s_t,a_t)
$$

要 optimize 的 PPO 目标，右侧橙色框 **“Update parameters several times”**：

$$
J^{\theta^k}_{PPO}(\theta) = J^{\theta^k}(\theta) - \beta\, KL(\theta, \theta^k)
$$

讲解（31:44–32:53）：

- 先 **initial 一个 policy 的参数 $\theta^0$**；
- 每一个 iteration 中，用参数 **$\theta^k$**——也就是**前一个 training iteration 得到的 actor 参数**——去跟环境互动，sample 到一大堆 **state/action pair**；
- 根据 $\theta^k$ 互动的结果，估测每个 $(s_t, a_t)$ 的 **advantage**；
- 然后 apply PPO 的 optimization formulation；
- **与原来的 policy gradient 不一样**：原来的 policy gradient **只能 update 一次参数**，update 完就要重新 sample data；
- 现在不用：拿 $\theta^k$ 互动 sample 到这组 data 以后，就**努力地训练 $\theta$，让 $\theta$ update 很多次**，想办法 maximize objective function；
- update 很多次没有关系，因为**已经做了 Importance Sampling**，这些 experience（state/action pair）从 $\theta^k$ sample 出来也没关系；$\theta$ 即使 update 多次后与 $\theta^k$ 变得不太一样，也照样可以训练（但由 KL penalty 约束不要差太多）。

### 9.2 Adaptive KL Penalty：动态调整 β

![34:40 PPO algorithm 完整页：底部 Adaptive KL Penalty 的两条规则](slides/27_adaptive_kl_penalty.webp)

PPO 的 paper 里还有 **adaptive KL penalty**。遇到的问题是：**$\beta$ 要设多少？**

- 就像 regularization 前面要乘一个 weight 一样，KL divergence 前面也要乘一个 weight $\beta$；
- 有一个**动态调整 $\beta$** 的方法，很直观。

屏幕底部蓝框与右侧 **“Adaptive KL Penalty”**：

- **If $KL(\theta, \theta^k) > KL_{max}$, increase $\beta$**
- **If $KL(\theta, \theta^k) < KL_{min}$, decrease $\beta$**

讲解（33:29–34:10）：

- 先设一个**可以接受的 KL divergence 最大值** $KL_{max}$；
- 如果 optimize 完这个式子以后，**KL divergence 太大**，代表后面的 penalize term **没有发挥作用**，就把 **$\beta$ 调大**；
- 另外定一个 **KL divergence 的最小值** $KL_{min}$；如果 optimize 完以后 **KL 比最小值还要小**，代表后面这一项**效果太强了**；
- 这时会担心模型都只顾后面这一项，导致 $\theta$ 与 $\theta^k$ 都一样，这不是想要的，所以要**减少 $\beta$**；
- 因此 $\beta$ 可以动态调整，这叫做 **adaptive KL penalty**。

> 34:26 起讲者说“实际上你在算这个 KL 的时候，也是有点麻烦的……因为这个 KL 理论上你应该 sample 一大堆不同的 state……”。**34:36–35:11 字幕标注“以下部分省略因為收音關係”**，画面一直停留在这一页 PPO algorithm。35:11 恢复后讲者说：“如果你觉得这个很复杂，为什么还要算 KL divergence 很复杂”，于是引出 PPO2。

---

## 10. PPO2：clipped surrogate objective

### 10.1 PPO2 的目标函数

![35:40 PPO2 algorithm 的 clipped 目标函数](slides/28_ppo2_clipped_objective.webp)

如果觉得算 KL divergence 很复杂，可以用 **PPO2**。屏幕上半部分保留 PPO1 的式子，下半部分是 **PPO2 algorithm**：

$$
J^{\theta^k}_{PPO}(\theta) = J^{\theta^k}(\theta) - \beta\, KL(\theta, \theta^k)
\qquad
J^{\theta^k}(\theta) \approx \sum_{(s_t,a_t)} \frac{p_\theta(a_t\,|\,s_t)}{p_{\theta^k}(a_t\,|\,s_t)} A^{\theta^k}(s_t,a_t)
$$

$$
J^{\theta^k}_{PPO2}(\theta) \approx \sum_{(s_t,a_t)} \min\Bigg(
\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta^k}(a_t\,|\,s_t)} A^{\theta^k}(s_t,a_t),\;
clip\!\left(\frac{p_\theta(a_t\,|\,s_t)}{p_{\theta^k}(a_t\,|\,s_t)},\, 1-\varepsilon,\, 1+\varepsilon\right) A^{\theta^k}(s_t,a_t)
\Bigg)
$$

- PPO2 的式子里**没有 KL 了**；
- **这个式子看起来有点复杂，但实际 implement 很简单。**

逐项解释（35:37–36:39）：

- 前面是 **summation over state/action pair**，没有问题；
- **$\min$**：大括号里有两项，**第一项**是 $\dfrac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}A^{\theta^k}(s_t,a_t)$，**第二项**是 clip 那一项；min 做的事情是**在第一项和第二项中选比较小的那个**；
- 第一项比较单纯，第二项比较复杂，前面有一个 **clip function**；
- **clip 的意思**：括号里有 3 项（比值、$1-\varepsilon$、$1+\varepsilon$）：
  - 如果**第一项小于第二项**（比值 $< 1-\varepsilon$），就 **output $1-\varepsilon$**；
  - 如果**第一项大于第三项**（比值 $> 1+\varepsilon$），就 **output $1+\varepsilon$**；
  - 否则输出比值本身；
- **$\varepsilon$ 是一个 hyperparameter，需要 tune**，例如设 **0.1** 或 **0.2**；
- 如果设 **0.2**：比值**小于 0.8 就当作 0.8**，**大于 1.2 就当作 1.2**。

### 10.2 clip 函数的图形

![37:38 clip 函数（蓝色虚线）与未裁剪的比值（绿色对角线）](slides/29_clip_function_and_diagonal.webp)

看第二项到底是什么（动画先只显示求和号与 clip 项，再画出坐标图，然后补回 min 与第一项）：

- **横轴**是 $\dfrac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}$，刻度依次为 **$1-\varepsilon$、$1$、$1+\varepsilon$**；
- **纵轴**是 clip function 的实际输出，刻度依次为 **$1-\varepsilon$、$1$、$1+\varepsilon$**；
- 比值 **大于 $1+\varepsilon$** 时，输出 **$1+\varepsilon$**；**小于 $1-\varepsilon$** 时，输出 **$1-\varepsilon$**；**介于两者之间**时，**输入等于输出**；
- 所以蓝色虚线是：左侧在 $1-\varepsilon$ 处水平，中间沿对角线上升，右侧在 $1+\varepsilon$ 处水平。

![37:50 clip 曲线（蓝）与对角线（绿）](slides/30_clip_and_unclipped_lines.webp)

接着加入前面那一项：

- **第一项 $\dfrac{p_\theta}{p_{\theta^k}}A$** 中的比值部分，就是**绿色的那条对角线**；
- 在第一项（绿色线）和第二项（蓝色线）之间**取最小**；
- 如果前面乘的 **$A > 0$**，取最小的结果是**红色的那条线**；
- 如果 **$A < 0$**，取最小以后得到的是**另一条红色的线**。

### 10.3 A > 0 与 A < 0 时的红色目标曲线

![39:30 左图 A > 0、右图 A < 0 时 min 之后的红色目标曲线](slides/31_ppo2_min_positive_negative_advantage.webp)

两张图：

- **左图 “A > 0”**：红色线从左下方沿对角线上升，到横轴 **$1+\varepsilon$** 之后**变成水平**，停在纵轴 $1+\varepsilon$；
- **右图 “A < 0”**：红色线在横轴 **$1-\varepsilon$** 左侧**保持水平**（纵轴 $1-\varepsilon$），之后沿对角线上升。

这个结果非常直观。式子虽然看起来复杂，implement 起来简单，想法也非常直观：**它想让 $p_\theta$ 与 $p_{\theta^k}$——也就是拿来做 demonstration 的 model 与实际 learn 的 model——在 optimize 以后不要差距太大。**

怎么做到的（横轴是 $p_\theta / p_{\theta^k}$）：

**当 $A > 0$**（某个 state/action pair 是好的）：

- 想要**增加这个 state/action pair 的概率**，也就是希望 **$p_\theta$ 越大越好**；
- 但 $p_\theta$ 与 $\theta^k$ 的**比值不可以超过 $1+\varepsilon$**，**超过 $1+\varepsilon$ 就没有 benefit 了**；
- **红色的线就是 objective function**，希望 objective 越大越好；
- 所以训练时，$p_\theta$ **只会被 train 到与 $p_{\theta^k}$ 的比值达到 $1+\varepsilon$，就会停止**；
- 如果不幸 $p_\theta$ 比 $p_{\theta^k}$ 还小，而这个 action 是好的，就**尽量把它挪大**，但**只要大到 $1+\varepsilon$ 就好**。

**当 $A < 0$**（某个 state/action pair 是不好的）：

- 希望把 $p_\theta$ **减小**；
- 如果 $p_\theta$ 比 $p_{\theta^k}$ 还大，就要赶快尽量把它压小；
- 压到 **$p_\theta / p_{\theta^k} = 1-\varepsilon$** 时**就停了**，**不要再压得更小**。

**好处：不会让 $p_\theta$ 与 $p_{\theta^k}$ 差距太大。** 讲者说，implement 这个东西对大家来说可能不是太困难的事情。

---

## 11. 实验结果：PPO 与其他方法在 MuJoCo 上的比较

![41:10 Experimental Results：PPO 论文 Figure 3，多个 MuJoCo 环境上的算法比较](slides/32_experimental_results_mujoco.webp)

最后一页投影片展示**文献上 PPO 与其他方法的比较**。屏幕右上角印出论文链接 **https://arxiv.org/abs/1707.06347**。

图注：**“Figure 3: Comparison of several algorithms on several MuJoCo environments, training for one million timesteps.”**

- 图例（右侧）依次为：**A2C**、**A2C + Trust Region**、**CEM**、**PPO (Clip)**、**Vanilla PG, Adaptive**、**TRPO**；
- 讲者说明：这里展示的有 **Actor-Critic** 方法、**A2C + Trust Region**，它们都是 **actor-critic based** 的方法，**Actor-Critic 之后会讲到**；还有 **PPO** 与 **TRPO**；
- **PPO 是紫色线**；
- **每张图就是某一个 RL 任务**；
- 结论：**在多数的 task 里面，PPO 都是不错的，不是最好的，就是第二好的。**

图中共有 **7 个子图**，横轴都是训练步数，从 **0** 到 **1000000**（对应图注的 one million timesteps）。按图上曲线颜色与纵轴刻度读出的大致情况如下（曲线终点为近似读数）：

| 环境 | 纵轴刻度（从上到下） | 曲线的大致表现 |
| --- | --- | --- |
| **HalfCheetah-v1** | 2000、1500、1000、500、0、-500 | **紫色 PPO (Clip)** 从约 -500 起步，上升最快，终点约 **1800**；A2C 与 A2C + Trust Region 终点约 **1000**；Vanilla PG, Adaptive 约 **600**；TRPO 与 CEM 接近 **-500～0**，明显偏低 |
| **Hopper-v1** | 2500、2000、1500、1000、500、0 | 紫色 PPO、Vanilla PG, Adaptive、TRPO 后期都在约 **2000** 附近；A2C 类约 **700–1000**；CEM 约 **500** |
| **InvertedDoublePendulum-v1** | 8000、6000、4000、2000、0 | 紫色 PPO **最早**升到约 **7000–8000** 并保持振荡；A2C、A2C + Trust Region、TRPO 稍后也升到约 **6000–8000**；其余曲线贴近 **0** |
| **InvertedPendulum-v1** | 1000、800、600、400、200、0 | 多数方法最终接近 **1000**；CEM（红）约 **550–600**；图中可见部分曲线中途下探 |
| **Reacher-v1** | -20、-40、-60、-80、-100、-120 | 紫色 PPO 很快接近 **-10**；Vanilla PG, Adaptive 约 **-12**；A2C 与 A2C + Trust Region 约 **-25**；CEM 先升到约 **-55** 后回落到约 **-78**；TRPO 约 **-115** |
| **Swimmer-v1** | 120、100、80、60、40、20、0 | TRPO 最高，约 **120**；紫色 PPO 约 **105**；Vanilla PG, Adaptive 后期升到约 **60**；A2C 类约 **35**；CEM 在 **0–10** 附近 |
| **Walker2d-v1** | 3000、2000、1000、0 | 紫色 PPO 明显领先，终点约 **3000**；其余方法约 **700–1300** |

这与讲者的口头总结一致：**多数任务上 PPO (Clip) 是最好或第二好的**。例如 Swimmer-v1 上 TRPO 略高于 PPO，而在 HalfCheetah-v1、Walker2d-v1 上 PPO 明显领先。

视频在实验结果页之后结束（片尾是台大人工智慧中心的字幕页）。

---

## 12. 工程经验

1. **先判断算法是 on-policy 还是 off-policy。** on-policy 的 policy gradient 每次更新参数后，旧数据的分布就不再匹配，**一批数据只能更新一次**，大部分时间耗在采样上。off-policy 的目标是**让同一批经验被重复使用多次**。
2. **用旧策略 $\theta^k$ 采样、更新新策略 $\theta$ 时，必须乘 importance weight $\dfrac{p_\theta(a_t|s_t)}{p_{\theta^k}(a_t|s_t)}$。** 实现时通常保存采样时的 log probability，更新时用 $\exp(\log p_\theta - \log p_{\theta^k})$ 计算比值，数值上更稳定。
3. **Importance Sampling 在期望上无偏，但方差可能很大。** 采样策略与目标策略差得越多，importance weight 越极端，样本不够时估计会严重偏离。**所以 off-policy 更新必须限制新旧策略的差距。**
4. **状态分布比 $\dfrac{p_\theta(s_t)}{p_{\theta'}(s_t)}$ 在实践中被忽略。** 图像输入下同一个状态几乎不会重复出现，无法估计；常用做法是假设不同策略下的状态分布接近，只保留动作概率比。
5. **advantage 用采样数据估计。** 屏幕上把 $A^{\theta'}$ 划掉并注明 “This term is from sampled data.”，实现中 advantage 来自 rollout 数据（配合 baseline / critic），不依赖当前正在更新的 $\theta$。
6. **约束“行为”而不是“参数”。** PPO/TRPO 的 KL 是在相同 state 下比较两个策略输出的 **action 分布**，再对 state 平均；参数距离（L1/L2）不能反映行为变化，因为参数小改动可能让行为大变，反之亦然。
7. **优先用 PPO 而不是 TRPO。** 文献上两者 performance 差不多，但 TRPO 把 KL 作为硬约束，需要较复杂的优化；PPO 把 KL 作为 penalty 放进目标，可以直接用 gradient ascent，**实现容易得多**。
8. **KL penalty 版本需要调 $\beta$，可用 Adaptive KL Penalty：** 更新后 $KL > KL_{max}$ 就增大 $\beta$，$KL < KL_{min}$ 就减小 $\beta$。
9. **PPO2（clip）不需要计算 KL，实现简单。** 目标是 $\min(r_t A_t,\ clip(r_t, 1-\varepsilon, 1+\varepsilon)A_t)$；$\varepsilon$ 是需要调的超参数，课上举例 **0.1 或 0.2**，取 0.2 时比值被限制在 **[0.8, 1.2]**。
10. **理解 clip 的“停止”机制：** $A>0$ 时，概率比超过 $1+\varepsilon$ 后目标不再增加；$A<0$ 时，概率比低于 $1-\varepsilon$ 后目标不再变化。这样避免一次更新把策略推得离采样策略太远。注意 min 与优势符号的配合：只有在“朝错误方向”或“已经走得太远”时，clip 才会截断梯度。
11. **同一批数据更新多次（several epochs / multiple minibatch updates）** 是 PPO 的核心效率来源，对应屏幕上的 “Update parameters several times”；但仍要监控新旧策略差距，避免更新过多导致性能崩溃。
12. **评估时看多任务曲线。** PPO 论文 Figure 3 在 7 个 MuJoCo 环境、**one million timesteps** 上比较；PPO 多数情况下最好或第二好，但并非每个环境都第一（如 Swimmer-v1 上 TRPO 略高）。

---

## 13. 数字核对与口播勘误

| 位置 | 字幕/口播 | 屏幕或正确内容 | 说明 |
| --- | --- | --- | --- |
| 全片 | 字幕多次写作 “important sampling” | 屏幕为 **Importance Sampling** | 术语统一为 Importance Sampling |
| 04:03 | 口播先说 gradient decent | 讲者随即改口为 **gradient ascent** | 因为要 maximize 目标 |
| 04:53 | 口播“从 t 这个 distribution” | 屏幕为 **$p$** 分布 | 以屏幕 $p$ 为准 |
| 05:03 | 口播“没有办法对 p 这个 distribution 做积分” | 与上下文一致 | — |
| 09:13 起 | 字幕写作 “various” | 应为 **variance（方差）** | 屏幕为 $Var$ |
| 13:40 | 口播“这边 p 很小，q 很大” | 指的是需要大权重修正的区域；图中**左侧**是 $p$ 大、$q$ 小（$q$ 在左侧接近 0），左侧样本的权重 $p/q$ 很大 | 口播方位描述容易混淆，按图理解：左侧样本权重非常大 |
| 13:10 | 屏幕 “$E_{x\sim p}[f(x)]$ is positive?” | 实际是用 $q$ 的少量样本得到的估计 | 下标仍写作 $p$，表示要估计的目标量 |
| 16:24–16:51 | 字幕缺失 | 画面为 trajectory 层面的 importance weight 式子 | 按屏幕补写 |
| 16:53–16:55 | “现在的 data 不是从 theta prime sample 出来的，是从 theta sample 出来的” | 屏幕：**Sample the data from $\theta'$** | 字幕识别错误，off-policy 时数据来自 $\theta'$ |
| 22:00 | 口播中出现 “你ˋ把游戏画面带进去” | 无影响 | 字幕多余字符 |
| 27:10 | 口播 “KL diversions” | 屏幕为 **KL** | 应为 KL divergence |
| 27:57 | 口播“KL divergence 小于一个 delta” | 屏幕 TRPO 约束 $KL(\theta,\theta')<\delta$，部分被水印遮住 | 口播与可见字符一致 |
| 30:46 | 口播 “L1 跟 L2 的 node” | 应为 **L1 / L2 norm** | — |
| 34:36–35:11 | 字幕“以下部分省略因為收音關係” | 画面停留在 PPO algorithm 页（含 Adaptive KL Penalty） | 这段讲解无法从字幕恢复，前后内容为 KL 计算的麻烦与引出 PPO2 |
| 41:29 | 片尾字幕 “http://aintu.tw” | 开场字幕为 http://ai.ntu.edu.tw/ | 片尾网址少了点号 |
| 实验图 | — | 图注：**Figure 3**，**one million timesteps**；横轴 0 到 **1000000** | 7 个子图：HalfCheetah-v1、Hopper-v1、InvertedDoublePendulum-v1、InvertedPendulum-v1、Reacher-v1、Swimmer-v1、Walker2d-v1 |

**屏幕数字汇总**

- 作业编号：**作业 4-1**（PPO）、**作业 4-2**（Q-learning）；
- clip 超参数举例：**$\varepsilon = 0.1$ 或 $0.2$**；$\varepsilon = 0.2$ 时裁剪区间 **[0.8, 1.2]**；
- 行为距离举例：**3 个 actions** 输出 **3 个值**；
- 实验：**one million timesteps**，横轴 **0** 到 **1000000**；
- 各子图纵轴刻度：HalfCheetah-v1（2000、1500、1000、500、0、-500）、Hopper-v1（2500、2000、1500、1000、500、0）、InvertedDoublePendulum-v1（8000、6000、4000、2000、0）、InvertedPendulum-v1（1000、800、600、400、200、0）、Reacher-v1（-20、-40、-60、-80、-100、-120）、Swimmer-v1（120、100、80、60、40、20、0）、Walker2d-v1（3000、2000、1000、0）。

---

## 14. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:12 | 今日安排：PPO（作业 4-1）、Q-learning（作业 4-2）、助教讲作业 4-2 |
| 00:25 | 回顾 policy gradient；PPO 是其变形，是 OpenAI default RL algorithm |
| 00:41 | on-policy 与 off-policy 的定义 |
| 01:14 | 《棋魂》比喻：阿光下棋 vs. 佐为下棋、阿光在旁边看 |
| 01:48 | policy gradient 是 on-policy |
| 02:35 | on-policy 的问题：更新后数据作废，采样耗时 |
| 03:36 | 改成 off-policy 的好处：同一批数据更新多次 |
| 04:33 | 引入 Importance Sampling |
| 05:03 | 从 $p$ 采样的样本平均 |
| 05:37 | 只能从 $q$ 采样时的修正与推导 |
| 08:03 | importance weight 的限制 |
| 08:37 | Issue of Importance Sampling：方差不同 |
| 09:53 | 方差公式与推导 |
| 12:12 | $p$、$q$ 差距很大的具体例子 |
| 14:18 | 把 Importance Sampling 用于 trajectory 层面的 policy gradient |
| 16:58 | off-policy 的好处：$\theta$ 可更新多次 |
| 17:29 | state-action 层面的 policy gradient 与 advantage |
| 18:37 | 换成 $\theta'$ 采样并加 importance weight |
| 19:13 | advantage 上标与 “from sampled data” |
| 20:32 | 拆开联合概率，丢掉状态概率比 |
| 22:25 | 从 gradient 反推目标函数 $J^{\theta'}(\theta)$ |
| 25:17 | “When to stop?”：新旧策略不能差太多 |
| 25:49 | PPO / TRPO：加入 KL |
| 27:21 | TRPO 把 KL 作为约束 |
| 28:35 | KL 是行为距离而非参数距离 |
| 31:39 | PPO algorithm（PPO1） |
| 33:03 | Adaptive KL Penalty |
| 35:11 | PPO2 clipped objective |
| 36:42 | clip 函数图解 |
| 38:00 | $A>0$ 与 $A<0$ 的红色目标曲线 |
| 40:46 | Experimental Results（PPO 论文 Figure 3） |
