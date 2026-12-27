# 李宏毅 DRL 第 6 讲：Actor-Critic

> **讲者**：Hung-yi Lee（李宏毅）  
> **视频**：[DRL Lecture 6: Actor-Critic](https://www.youtube.com/watch?v=j82QLgfhFiY)（约 34:15）  
> **播放列表**：[Deep Reinforcement Learning](https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_)  
> **本讲主线**：Advantage Actor-Critic（A2C）→ Asynchronous Advantage Actor-Critic（A3C）→ Pathwise Derivative Policy Gradient（DPG / DDPG）

**字幕来源**：YouTube 提供的中文（繁体，zh-TW）字幕轨。**专有名词、公式、论文信息和图上的数字以课堂画面为准**；字幕里的误识别已在文末「数字核对与口播勘误」中列出。

**截图说明**：原视频画面为 640×480（4:3）。每张截图都保留完整画面，等比放大后居中放进 1920×1080，左右留黑边，没有裁切。画面里的红色圆点是讲者的激光笔。

---

## 目录

1. [开场：Actor-Critic 与 A3C / A2C](#1-开场actor-critic-与-a3c--a2c)
2. [复习 Policy Gradient：梯度公式逐项解读](#2-复习-policy-gradient梯度公式逐项解读)
3. [问题：累计奖励 G 是随机变量，非常不稳定](#3-问题累计奖励-g-是随机变量非常不稳定)
4. [复习 Q-Learning：两种 Critic](#4-复习-q-learning两种-critic)
5. [Actor-Critic 的想法：用 Q 代替 G，用 V 当 baseline](#5-actor-critic-的想法用-q-代替-g用-v-当-baseline)
6. [Advantage Actor-Critic：只估计一个 V 网络](#6-advantage-actor-critic只估计一个-v-网络)
7. [Advantage Actor-Critic 的完整流程](#7-advantage-actor-critic-的完整流程)
8. [两个几乎一定会用的技巧：共享参数与熵正则](#8-两个几乎一定会用的技巧共享参数与熵正则)
9. [A3C：影分身式的异步并行](#9-a3c影分身式的异步并行)
10. [Pathwise Derivative Policy Gradient：棋灵王的比喻](#10-pathwise-derivative-policy-gradient棋灵王的比喻)
11. [连续动作：让 Actor 充当 arg max 的求解器](#11-连续动作让-actor-充当-arg-max-的求解器)
12. [Pathwise Derivative Policy Gradient 的算法循环](#12-pathwise-derivative-policy-gradient-的算法循环)
13. [从 Q-Learning 算法到 Pathwise Derivative Policy Gradient：四处改动](#13-从-q-learning-算法到-pathwise-derivative-policy-gradient四处改动)
14. [与 GAN 的联系](#14-与-gan-的联系)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)

---

## 1. 开场：Actor-Critic 与 A3C / A2C

![标题页：Actor-Critic，Hung-yi Lee](slides/01_title_actor_critic.webp)

![A3C 标题页与论文出处](slides/02_a3c_title_paper.webp)

这一讲讲 **Actor-Critic**。在 Actor-Critic 方法里，**最知名的就是 A3C**，全称 **Asynchronous Advantage Actor-Critic**。

- 去掉前面的 **Asynchronous**（异步），只剩 **Advantage Actor-Critic**，就叫 **A2C**。
- 前面加上 **Asynchronous**，变成 Asynchronous Advantage Actor-Critic，就是 **A3C**。

标题页下方给出 A3C 的论文出处（屏幕原文）：

> Volodymyr Mnih, Adrià Puigdomènech Badia, Mehdi Mirza, Alex Graves, Timothy P. Lillicrap, Tim Harley, David Silver, Koray Kavukcuoglu, “Asynchronous Methods for Deep Reinforcement Learning”, ICML, 2016

---

## 2. 复习 Policy Gradient：梯度公式逐项解读

![复习 Policy Gradient：梯度公式](slides/03_pg_review_formula.webp)

![复习 Policy Gradient：标出 G 与 baseline](slides/04_pg_g_baseline.webp)

先很快复习一下 **policy gradient**。更新 policy 的参数 θ 时，用下面这个式子计算梯度：

$$
\nabla \bar{R}_\theta \approx \frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_n}\left(\sum_{t'=t}^{T_n}\gamma^{t'-t}r_{t'}^n - b\right)\nabla \log p_\theta(a_t^n|s_t^n)
$$

讲者说这个式子其实很直觉，逐项解释如下：

1. **先让 agent 与环境互动**，收集到轨迹。
2. 我们知道在某个 state $s$ 采取了某个 action $a$，于是可以计算**在 state $s$ 采取 action $a$ 的概率** $p_\theta(a_t^n|s_t^n)$，再对它取对数、求梯度，得到 $\nabla \log p_\theta(a_t^n|s_t^n)$。
3. 然后计算**从这个 state 采取 action $a$ 之后的 accumulated reward（累计奖励）**有多大：从这一时间点开始，一直到游戏结束（互动结束）为止，一共收集了多少 reward。也就是把**从时间 $t$ 到时间 $T$ 的 reward 全部加起来**。
4. 有时候会在 reward 前面乘上一个 **discount factor** $\gamma$（屏幕上写作 $\gamma^{t'-t}$）。原因是：**离现在这个时间点比较久远的 reward，可能和现在这个 action 比较没有关系**，所以要乘上折扣。折扣因子**可能设 0.9 或 0.99**。
5. 再**减掉一个 baseline $b$**。减掉 $b$ 的目的，是希望**括号里这一项有正有负**：
   - 括号里是**正的** → **增加**在这个 state 采取这个 action 的概率；
   - 括号里是**负的** → **减少**在这个 state 采取这个 action 的概率。

动画逐步出现的标注（见上图）：

- 内层求和 $\sum_{t'=t}^{T_n}\gamma^{t'-t}r_{t'}^n$ 下方用蓝色下划线标出，写着 **“$G_t^n$ : obtained via interaction”**——即从第 $n$ 条轨迹、时间 $t$ 开始的累计奖励，**由与环境互动得到**。
- $b$ 上方标注 **“baseline”**。

---

## 3. 问题：累计奖励 G 是随机变量，非常不稳定

![G 被标为 Very unstable，并画出同一 (s, a) 的多条可能轨迹](slides/05_pg_g_very_unstable.webp)

![同一 (s, a) 多次采样得到 G = 100, 3, 1, 2, −10](slides/06_pg_sampling_branches.webp)

问题在于：**$G$ 这个值非常 unstable（不稳定）**。屏幕上在 $G_t^n$ 下方用红字标出 **“Very unstable”**。

为什么？因为**互动的过程本身有随机性**。在同一个 state $s$ 采取同一个 action $a$，再计算累计奖励，**每次算出来的结果都不一样**。所以：

- **$G$ 其实是一个 random variable（随机变量）**；
- 给定同样的 state $s$、同样的 action $a$，$G$ 可能服从一个固定的 distribution，但我们是用 **sample（采样）** 的方式得到它：在 $s$ 采取 $a$，然后玩到底，看得到多少 reward，把这个数当作 $G$；
- 实际上做的事情，就是对 $G$ 做一些采样，再拿采样结果去更新参数。

这个随机变量的 **variance（方差）可能非常巨大**：在同一个 state 采取同一个 action，最后得到的结果**可能天差地远**。

屏幕下方的示意图：从蓝色圆点 $s$ 出发，沿箭头 $a$ 前进，然后分叉出多条可能的轨迹，每条轨迹末端对应一个累计奖励。图上印出的数值是：

| 轨迹 | 累计奖励 |
| --- | --- |
| 第 1 条 | **G = 100** |
| 第 2 条 | **G = 3** |
| 第 3 条 | **G = 1** |
| 第 4 条 | **G = 2** |
| 第 5 条 | **G = −10** |

如果每次更新参数之前都能**采样足够多次**，其实没什么问题。但每次做 policy gradient、每次更新参数之前能做的采样次数**不可能太多，只能做非常少量的采样**。如果正好采样到差的结果，比如正好采到 **G = 100**，或者正好采到 **G = −10**，那更新结果显然会很差。

![用期望值代替采样值：Can we estimate the expected value of G?](slides/07_pg_estimate_expectation.webp)

接下来要问的问题是：**能不能让整个 training process 变得比较 stable？能不能直接估测 G 这个随机变量的期望值？**

也就是：在 state $s$ 采取 action $a$ 时，**直接想办法用一个 network 去估测 G 的期望值**。如果可行，之后训练时就**用期望值代替采样值**，这样训练会比较稳定。

屏幕上逐步出现的文字：

- **“With sufficient samples, approximate the expectation of G.”**（有足够多的采样，就可以近似 G 的期望值。）五个 G 值被蓝色方框圈起来。
- 一个蓝色箭头指向 $s$–$a$ 的分叉点，旁边写 **“Can we estimate the expected value of G?”**（我们能不能估测 G 的期望值？）

---

## 4. 复习 Q-Learning：两种 Critic

![复习 Q-Learning：状态价值函数 V 与状态-动作价值函数 Q](slides/08_q_learning_review_critics.webp)

要拿期望值代替采样值，就需要引入 **value based 的方法**，也就是之前介绍过的 **Q-learning**。讲 Q-learning 时说过，有**两种 function，也就是两种 critic**：

屏幕原文：

- **State value function $V^\pi(s)$**  
  When using actor $\pi$, the *cumulated reward* expects to be obtained after visiting state $s$  
  （使用 actor $\pi$ 时，访问 state $s$ 之后期望得到的累计奖励。）
- **State-action value function $Q^\pi(s,a)$**  
  When using actor $\pi$, the *cumulated reward* expects to be obtained after taking $a$ at state $s$  
  （使用 actor $\pi$ 时，在 state $s$ 采取 $a$ 之后期望得到的累计奖励。）

口播补充：

- 假设现在 actor 是 $\pi$，拿 $\pi$ 去跟环境互动。$V$ 的意思是：**看到 state $s$ 的时候，接下来累计奖励的期望值有多少**。
- 另一个 critic（口播里字幕误作 “pi”，实际指 **Q**）**吃 $s$ 和 $a$ 当作 input**，意思是：**在 state $s$ 采取 action $a$，接下来都用 actor $\pi$ 与环境互动，累计奖励的期望值是多少**。

图示：

- $V^\pi$：**input $s$，output 一个 scalar** $V^\pi(s)$。
- $Q^\pi$：input $s$，**为每一个 $a$ 都分配一个 Q value**。图中输出三个动作：**$Q^\pi(s, a=left)$、$Q^\pi(s, a=right)$、$Q^\pi(s, a=fire)$**。
- 右侧红字 **“for discrete action only”**：这种「每个动作输出一个 Q 值」的形式只适用于离散动作。
- 底部黄条 **“Estimated by TD or MC”**：这些 critic 可以用 **TD** 或 **MC** 来估计。**TD 会比较稳，MC 比较精确。**

---

## 5. Actor-Critic 的想法：用 Q 代替 G，用 V 当 baseline

![Actor-Critic：E[G] = Q](slides/09_ac_expected_g_equals_q.webp)

接下来要做的事情其实完全可以想见：**随机变量 G 的期望值是什么？正好就是 Q**，因为这就是 Q 的定义。

$$
E[G_t^n] = Q^{\pi_\theta}(s_t^n, a_t^n)
$$

Q 的定义就是：**在 policy 为 $\pi$ 的情况下，在某个 state $s$ 采取某个 action $a$，会得到的累计奖励的期望值**。而这正是 G 的期望值。所以，如果要用期望值来代表 G 这一项，**把 Q function 套进去就结束了**。这样就把 **Actor 和 Critic 两种方法结合起来**。

讲到这里讲者问：「大家有问题要问的吗？这个其实很直觉，就是应该要这么做。」

![baseline 用 value function V 表示](slides/10_ac_baseline_value.webp)

**baseline 怎么办？** baseline 有很多不同的加法和选择，但**一个常见的做法是用 value function 来表示 baseline**：

- $V$ 的意思是：假设现在 policy 是 $\pi$，在某个 state $s$ 一直互动到游戏结束，**期望的 reward 有多大**。
- **$V$ 不涉及 action，$Q$ 涉及 action**。
- 实际上 **$V$ 是 Q（对动作）的期望值**。

所以把 $Q$ 减掉 $V$，**括号里这一项就会有正有负**。屏幕上 baseline $b$ 上方用蓝色箭头指向 **$V^{\pi_\theta}(s_t^n)$**。

![把括号内整项替换为 Q − V](slides/11_ac_q_minus_v.webp)

于是很直觉地，把原来 policy gradient 里括号中的那一项，换成 **Q function 的值减去 V function 的值**：

$$
Q^{\pi_\theta}(s_t^n, a_t^n) - V^{\pi_\theta}(s_t^n)
$$

屏幕上：括号整项被红框框住，红色箭头指向左上方的 **$Q^{\pi_\theta}(s_t^n, a_t^n) - V^{\pi_\theta}(s_t^n)$**。

---

## 6. Advantage Actor-Critic：只估计一个 V 网络

![Advantage Actor-Critic：Estimate two networks? We can only estimate one.](slides/12_aac_estimate_two_networks.webp)

可以直接这样实现，但有一个缺点：**要估计 2 个 network，而不是一个**——既要估计 Q 这个 network，也要估计 V 这个 network。这样一来，**估测不准的风险就变成两倍**。

那么，能不能**只估测一个 network**？事实上，在 Actor-Critic 方法里**可以只估测 V 这个 network**，因为 **Q 的值可以用 V 的值来表示**。

![Q = E[r + V(s')] 与近似式 Q ≈ r + V(s')](slides/13_aac_q_equals_r_plus_v.webp)

屏幕上的两行式子：

$$
Q^\pi(s_t^n, a_t^n) = E\left[r_t^n + V^\pi(s_{t+1}^n)\right]
$$

$$
Q^\pi(s_t^n, a_t^n) \approx r_t^n + V^\pi(s_{t+1}^n)
$$

推导过程（口播）：

1. 在 state $s_t$ 采取 action $a_t$ 之后，接下来会发生的事是：**得到 reward $r_t$，然后跳到 state $s_{t+1}$**。
2. 在 $s_t$ 采取 $a_t$ 得到的累计奖励 = **接下来得到的 reward $r_t$** + **从 $s_{t+1}$ 开始接下来所有 reward 的总和**。
3. 而「从 $s_{t+1}$ 开始接下来所有 reward 的总和」就是 **$V(s_{t+1})$**。所以两项加起来等于 Q function。
4. **为什么前面要取期望值？** 因为在 $s_t$ 采取 $a_t$ 之后，会得到什么样的 reward、会跳到什么样的 state，**本身有随机性，不见得是你的 model 可以控制的**。小 $r$ 本身是一个 random variable。为了把这种随机性考虑进去，前面必须加上期望值，左边才等于右边。
5. 现在**把期望值去掉，就当作左式等于右式**，即 $Q \approx r_t^n + V^\pi(s_{t+1}^n)$。

![用 r + V(s') − V(s) 代替 Q − V](slides/14_aac_advantage_r_v_v.webp)

把这个式子代入，用 $r + V$ 取代 Q：

$$
Q^\pi(s_t^n, a_t^n) - V^\pi(s_t^n)\;\Longrightarrow\; r_t^n + V^\pi(s_{t+1}^n) - V^\pi(s_t^n)
$$

屏幕上：橙色框 $Q^\pi(s_t^n,a_t^n) - V^\pi(s_t^n)$ 经黑色向下箭头变成蓝色框 **$r_t^n + V^\pi(s_{t+1}^n) - V^\pi(s_t^n)$**。

**好处**：**不需要再 estimate Q，只需要 estimate V 就够了**，只需要估测一个 network，而不是 2 个。

**坏处**：引入了一个随机的东西——$r$ 现在是有随机性的 random variable。但是，这个随机变量**相较于 G 来说还好**：

- $r$ 只是**某一个 step** 会得到的 reward；
- $G$ 是**所有未来 step** 会得到的 reward 的总和。

（讲者这里口误说成「Q 是所有未来的 step 会得到的 reward 的总和」，随即自己纠正：「说错，不是 Q，是 G」。）

所以 **G 的 variance 比较大，$r$ 虽然也有一些 variance，但它的 variance 会比 G 小**。把原来 variance 比较大的 G，换成 variance 比较小的 $r$，是合理的。屏幕右侧对应的两行标注：

- **“Only estimate state value”**（只需估计状态价值）
- **“A little bit variance”**（只引入一点方差）

讲者补充：如果你不相信「把期望值拿掉」这件事，**原始的 A3C 论文试了各式各样的方法，最后做出来就是这个最好**。你也许会说，搞不好同时估计 Q 和 V 也能估计得很好——答案是**做实验时最后结果就是这个最好**，所以后来大家都用这个。

**为什么叫 Advantage Actor-Critic？** 因为括号里这一项（$Q - V$，或者 $r + V(s_{t+1}) - V(s_t)$）叫做 **Advantage function（优势函数）**，所以整个方法叫 **Advantage Actor-Critic**。

---

## 7. Advantage Actor-Critic 的完整流程

![Advantage Actor-Critic 算法循环](slides/15_aac_algorithm_loop.webp)

整个流程如下：

1. 一开始有一个初始的 actor $\pi$。
2. $\pi$ 去**与环境互动，收集资料**（屏幕顶部黄色框：**“$\pi$ interacts with the environment”**）。
3. 在一般的 policy gradient 里，收集资料以后就直接拿去 update policy；但在 actor-critic 里，**不是直接拿这些资料去 update policy**，而是**先拿这些资料去 estimate value function**（屏幕右侧绿色框：**“Learning $V^\pi(s)$”**，箭头旁标注 **“TD or MC”**）。如果用别的做法，有时可能也需要 estimate Q function；但这里是 Advantage Actor-Critic，**只需要 value function，不需要 Q function**。
4. 有了 value function 以后，**based on value function，套用下面的式子去 update $\pi$**（屏幕左侧蓝色框：**“Update actor from $\pi \to \pi'$ based on $V^\pi(s)$”**）。
5. 有了新的 $\pi$ 以后（屏幕左侧 **“$\pi = \pi'$”**），再去与环境互动，收集新的资料，估计 value function，再用新的 value function 更新 actor。如此循环。

更新公式（屏幕底部）：

$$
\nabla \bar{R}_\theta \approx \frac{1}{N}\sum_{n=1}^{N}\sum_{t=1}^{T_n}\left(r_t^n + V^\pi(s_{t+1}^n) - V^\pi(s_t^n)\right)\nabla \log p_\theta(a_t^n|s_t^n)
$$

---

## 8. 两个几乎一定会用的技巧：共享参数与熵正则

### 8.1 技巧一：Actor 与 Critic 共享前面几层参数

![Tips：actor 与 critic 共享参数](slides/16_tips_shared_parameters.webp)

实现 Actor-Critic 时，有**两个几乎一定会用的 tip**。

屏幕：**“The parameters of actor $\pi(s)$ and critic $V^\pi(s)$ can be shared”**。

现在需要估测的 network 有两个（不再需要估测 Q）：

- **V（critic）**：input 一个 state，**output 一个 scalar** $V^\pi(s)$；
- **policy（actor）**：input 一个 state，**output 一个 action 的 distribution**。屏幕例子是离散动作 **left、right、fire**。如果是 continuous 的情况也一样，只是 output 一个 continuous 的 vector。

**这两个 network 的 input 都是 $s$**，所以**前面几个 layer 可以 share**。尤其是玩 **Atari 游戏**或 **3D 游戏**时，input 是 image，而且 image 非常复杂、很大张，通常前面都会用 **CNN** 处理，把 pixel 抽成 high-level 的 information。**从 pixel level 到 high-level information 这件事，对 actor 和 critic 来说可能是可以共用的。**

所以通常会让 actor 和 critic 的前面几个 layer **共用同一组参数**（可能是 CNN），先把 input 的 pixel 变成比较 high-level 的资讯，再分别交给：

- actor：决定要采取什么样的行为；
- critic（value function）：计算 expected return，也就是 expected reward。

图示结构：$s$ → 绿色共享 **Network** → 分两路：蓝色 **Network** 输出 left / right / fire；橙色 **Network** 输出 $V^\pi(s)$。

### 8.2 技巧二：用输出分布的熵做正则，鼓励探索

![Tips：Use output entropy as regularization for π(s)](slides/17_tips_entropy_regularization.webp)

第二个技巧与 **exploration** 有关。讲 Q-learning 时已经说过，exploration 很重要。在 Actor-Critic 里，一个常见的 exploration 方法是：

> **对 $\pi$ 输出的 distribution 下一个 constraint，希望这个 distribution 的 entropy 不要太小，可以大一点。**

屏幕：

- **“Use output entropy as regularization for $\pi(s)$”**
- **“Larger entropy is preferred → exploration”**

也就是希望**不同 action 被采用的概率平均一点**。这样 agent 才会多尝试各种不同的 action，把环境探索得比较好，从而得到比较好的结果。（口播这里说「在 testing 的时候」，结合上下文指的是 agent 实际与环境互动、采取动作的时候。）

---

## 9. A3C：影分身式的异步并行

![A3C：The idea is from 火影忍者](slides/18_a3c_naruto_idea.webp)

![鸣人的影分身一起修行](slides/19_a3c_naruto_shadow_clones.webp)

讲完 Advantage Actor-Critic，接下来讲什么是 **A3C**。

Reinforcement learning 的一个问题是**很慢**。怎么增加训练速度？讲者用**火影忍者**来比喻（屏幕左上写着 **“The idea is from 火影忍者”**）：

- 有一次鸣人说，他想要**在一周之内打败晓**，所以要加快修行的速度。
- 老师教他一个方法：**用影分身进行同样的修行**。
- 两个一起修行的话，**经验值累积的速度就会变成 2 倍**。
- 于是**鸣人开了 1000 个影分身**开始修行。

漫画右上格的对白（竖排，从右往左读）：

> 也就是说：只要用影分身进行同样的修行，那么两个人一起修行，经验值就会变成两倍

这就是 **Asynchronous Advantage Actor-Critic（A3C）的精神**：**同时开很多个 worker，每一个 worker 就是一个影分身，最后这些影分身把所有的经验通通集合在一起。**

讲者说明：自己实作的时候，如果没有很多个 CPU，可能也不好做；**作业没有强制一定要做 A3C，可以 implement A2C 就好**。

![A3C 架构：Global Network 与多个 Worker](slides/20_a3c_global_network_workers.webp)

A3C 的架构（屏幕标题 **“Asynchronous”**，图片来源标注）：

> Source of image: https://medium.com/emergent-future/simple-reinforcement-learning-with-tensorflow-part-8-asynchronous-actor-critic-agents-a3c-c88f72a5e9f2#.68x6na7o9

- 顶部是 **Global Network**：底部 **Input (s)** → 中间共享的 **Network** → 上面分成 **Policy π(s)** 和 **V(s)** 两个头。讲者提醒，前面讲过 policy network 和 value network 的前几个 layer 会 tie 在一起。假设它的参数是 **$\theta^1$**。
- 下面有很多个 worker：**Worker 1、Worker 2、Worker 3、…、Worker n**，每个 worker 都有一份和 Global Network 结构相同的网络。
- 每个 worker 与自己的环境互动：**Environment 1、Environment 2、Environment 3、…、Environment n**。
- **每个 worker 用一颗 CPU 去跑**。比如开 **8 个 worker**，就至少要 **8 颗 CPU**。

![Worker 1：复制参数、采样、计算梯度](slides/21_a3c_copy_sample_gradient.webp)

每个 worker 的工作步骤（屏幕逐步出现）：

1. **Copy global parameters**：每个 worker 开始工作前，先去 Global Network 把它的参数 copy 过来。图中 Worker 1 的参数标为 **$\theta^1$**。
2. **Sampling some data**：worker 去和自己的环境互动、收集资料。为了 **collect 到比较 diverse 的 data**，举例来说如果是走迷宫，**每个 actor 出生的起始位置都会不一样**，这样才能收集到比较多样的资料。
3. **Compute gradients**：互动完之后计算 gradient，图中 Worker 1 旁标出 **$\Delta\theta$**。

讲者看到这里说：「我在想说，这个 gradient 的三角形方向怎么好像怪怪的，这个应该是倒三角形（∇）啦。不过没有关系，大家知道我的意思就好。」——屏幕上写的是 **Δθ**。

![Worker 1 把梯度送回 Global Network，但全局参数可能已被其他 worker 改成 θ²](slides/22_a3c_asynchronous_update.webp)

4. **Update global models**：worker 算出 gradient 以后，把 gradient 传回中央的控制中心，中央控制中心拿这个 gradient 去 update 原来的参数。图中 Global Network 旁写出 **$\theta^1 + \eta\Delta\theta$**。

**关键点：所有 actor 都是平行跑的，各做各的，互相之间不管彼此。** 所以：

- 当第一个 worker 做完、想把 gradient 传回去时，**它当初拿到的参数是 $\theta^1$**；
- 等它要把 gradient 传回去时，**可能别人已经把原来的参数覆盖掉，变成 $\theta^2$ 了**。

屏幕上：$\theta^1 + \eta\Delta\theta$ 被红线划掉，下面写出 **$\theta^2$**，旁边注明 **“(other workers also update models)”**。讲者说：**「但是没有关系，就不要在意这种细节」**，它一样会把这个 gradient 应用上去。这就是 **Asynchronous** 的做法。

---

## 10. Pathwise Derivative Policy Gradient：棋灵王的比喻

![Pathwise Derivative Policy Gradient 标题页与论文出处](slides/23_pathwise_title_papers.webp)

讲完 A3C 之后，讲另一个方法：**Pathwise Derivative Policy Gradient**。这个方法很神奇：

- 它可以想成是 **Q-learning 解 continuous action 的一种特别的方法**；
- 也可以想成是一种**特别的 Actor-Critic 方法**。

标题页列出两篇论文（屏幕原文）：

> David Silver, Guy Lever, Nicolas Heess, Thomas Degris, Daan Wierstra, Martin Riedmiller, “Deterministic Policy Gradient Algorithms”, ICML, 2014  
> Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, Daan Wierstra, “CONTINUOUS CONTROL WITH DEEP REINFORCEMENT LEARNING”, ICLR, 2016

![棋灵王：Original Actor-critic 的 critic 只指出这一步不对](slides/24_hikaru_original_actor_critic.webp)

![棋灵王：Pathwise derivative policy gradient 的 critic 还指出应该怎么下](slides/25_hikaru_pathwise_vs_original.webp)

用**棋灵王**来比喻：左边是 **Actor**（阿光在下棋），右边是 **Critic**（佐为）。图片来源：`http://www.cartomad.com/comic/1090000811040111.html`。

佐为对白（竖排）：「阿光，這時不要下小馬步飛。不，你是要大馬步飛。」

- **一般的 Actor-Critic**（红色箭头指向右侧文字，动画先出现）：阿光落某一子以后，佐为会告诉他**「这时候不应该下小馬步飞」**——也就是告诉你，**你现在采取的这一步算出来的 value 到底是好还是不好**，然后就结束了，**只告诉你好还是不好**。因为一般 Actor-Critic 里的 critic 是 **input state，或 input state 与 action 的 pair，然后给你一个 value**。所以对 actor 来说，它只知道自己现在做的这个行为到底是好还是不好。
- **Pathwise derivative policy gradient**（蓝色箭头指向左侧文字，随后出现）：critic 会**直接告诉 actor，采取什么样的 action 才是好的**。所以佐为**不只告诉阿光「这时候不要下小馬步飞」，同时还告诉他「这时候应该要下大馬步飞」**。

---

## 11. 连续动作：让 Actor 充当 arg max 的求解器

![连续动作：Actor as the solver of this optimization problem](slides/26_continuous_action_actor_solver.webp)

从 **Q-learning 的观点**来看：

- 之前说过，Q-learning 的一个问题是，**用 Q-learning 时不容易考虑 continuous vector**——其实也不是完全没办法，只是比较麻烦，**比较没有 general solution**。
- 现在可以换个问法：**怎么解这个 optimization problem？用一个 actor 来解。**

屏幕下半部分：

> **Action $a$ is a *continuous vector***  
> $a = \arg\max_a Q(s,a)$  
> **Actor as the solver of this optimization problem**

图示：$s$ → **Actor π** → $a$。

也就是说，**把 actor 假设成一个 solver**：它的工作就是，给你 state $s$，然后去求解，告诉我们**哪一个 action 可以给出最大的 Q value**。

这个说法和 **GAN** 很像：

- 讲 GAN 时说过，我们 learn 一个 **discriminator** 来 evaluate 东西好不好；但如果要让 discriminator 自己生东西，就非常困难，因为要解一个 **arg max** problem。怎么办？**用 generator 来生。**
- 今天的概念一样：**Q 就是那个 discriminator**；根据这个 discriminator 决定 action 非常困难，所以**另外 learn 一个 network 来解这个 optimization problem，这个 network 就是 actor**。

讲者总结，这是**从两个不同观点看同一件事**：

1. **观点一**：原来的 Q-learning 可以加以改进——**learn 一个 actor 来决定 action，以解决 arg max 不好解的问题**。
2. **观点二**：原来 Actor-Critic 的问题是，**critic 并没有给 actor 足够的资讯，它只告诉 actor 好或不好，没有告诉它什么样叫好**；现在有新的方法可以**直接告诉 actor 什么样叫做做好**。

![π'(s) = arg max Q(s, a)，a 是 actor 的输出](slides/27_pathwise_actor_output.webp)

算法本身很直觉。屏幕：

$$
\pi'(s) = \arg\max_a Q^\pi(s,a) \qquad \text{a is the output of an actor}
$$

- 假设我们已经 learn 了一个 **Q function**：input $s$ 和 $a$，output $Q^\pi(s,a)$。
- 接下来要 learn 一个 **actor**，它的工作就是**解这个 arg max problem**：input 一个 state $s$，希望 output 一个 action $a$，这个 $a$ 被丢到 Q function 以后，**能让 $Q^\pi(s,a)$ 的值越大越好**。
- 图中左侧写 **“Update $\pi \to \pi'$”**。

![把 actor 与 Q 接成一个大网络，固定 Q，用 gradient ascent 更新 actor](slides/28_pathwise_gradient_ascent_large_network.webp)

实际训练时：

- **把 Q 和 actor 接起来，变成一个比较大的 network**（屏幕底部括号：**“This is a large network”**）。
- Q 是一个 network，input $s$ 和 $a$，output 一个 value；actor 在训练时 input $s$，output $a$，把 $a$ 丢进 Q，希望 output 的值越大越好。
- **固定住 Q 的参数**（屏幕上 Q 上方红字 **“Fixed”**），**只调 actor 的参数**，用 **gradient ascent** 去 **maximize Q 的 output**（右侧蓝色向上箭头）。

屏幕上的更新式（红字 **“Gradient ascent:”**）：

$$
\theta^{\pi'} \leftarrow \theta^{\pi} + \eta\,\nabla_{\theta^{\pi}} Q^{\pi}(s,a)
$$

讲者说：「这个东西你有没有觉得很熟悉呢？这其实就是一个 GAN，这就是 **conditional GAN**。**Q 就是 discriminator**，但在 reinforcement learning 里就是 **critic**；**actor 在 GAN 里就是 generator**。其实他们就是同一件事情。」

---

## 12. Pathwise Derivative Policy Gradient 的算法循环

![Pathwise Derivative Policy Gradient 算法循环](slides/29_pathwise_algorithm_loop.webp)

1. 一开始有一个 actor $\pi$，它去**与环境互动**（顶部黄色框 **“$\pi$ interacts with the environment”**）。
2. 用互动得到的资料去 **estimate Q value**（右侧绿色框 **“Learning $Q^\pi(s,a)$”**，标注 **“TD or MC”**）。
3. estimate 完 Q value 以后，**把 Q value 固定**，只去更新 actor。actor learning 的方向，就是希望：假设这个 Q 估得很准，它真的知道在某个 state 采取什么样的 action 会得到很大的 value，那么 actor 在 given $s$ 时所采取的 $a$，要能**让最后 Q function 算出来的 value 越大越好**。用这个 criteria 去 update actor $\pi$（左侧蓝色框 **“Find a new actor $\pi'$ “better” than $\pi$”**，下方是更新式 $\theta^{\pi'} \leftarrow \theta^{\pi} + \eta\,\nabla_{\theta^{\pi}} Q^{\pi}(s,a)$ 和 actor–Q 串联的图）。
4. 有了新的 $\pi$（左侧 **“$\pi = \pi'$”**）再去与环境互动，再 estimate Q，再得到新的 $\pi$ 去 maximize Q 的 output。

![循环中加入 Replay Buffer 与 Exploration](slides/30_pathwise_replay_buffer_exploration.webp)

**本来在 Q-learning 里用得上的技巧，在这里也几乎都用得上**，比如 **replay buffer、exploration** 等等。屏幕上新增：

- 右上角 **“Replay Buffer”**：互动得到的资料先存进 replay buffer，再从中取样来学习 $Q^\pi(s,a)$；
- 左侧红字 **“Exploration”**：互动时要加入探索。

---

## 13. 从 Q-Learning 算法到 Pathwise Derivative Policy Gradient：四处改动

![Q-Learning Algorithm](slides/31_q_learning_algorithm.webp)

先看原来的 **Q-learning 算法**（讲者说是「上週看過的」）。屏幕原文：

```text
Q-Learning Algorithm

• Initialize Q-function Q, target Q-function Q̂ = Q

• In each episode
  • For each time step t
    • Given state s_t, take action a_t based on Q
      (exploration)
    • Obtain reward r_t, and reach new state s_{t+1}
    • Store (s_t, a_t, r_t, s_{t+1}) into buffer
    • Sample (s_i, a_i, r_i, s_{i+1}) from buffer (usually a batch)
    • Target y = r_i + max_a Q̂(s_{i+1}, a)
    • Update the parameters of Q to make Q(s_i, a_i) close
      to y (regression)

  • Every C steps reset Q̂ = Q
```

口播解释：

- 有一个 Q function $Q$，还有**另外一个 target 的 Q function，叫做 $\hat{Q}$**。
- 在每一个 episode、每一个 time step：看到 state $s_t$，采取某个 action $a_t$。**采取哪个 action 由 Q function 决定**，因为要解一个 arg max problem；如果是离散的就没问题，看哪一个 $a$ 让 Q 的 value 最大，就采取那个 action。**需要加一些 exploration，performance 才会好。**
- 得到 reward $r_t$，跳到新的 state $s_{t+1}$，把 $(s_t, a_t, r_t, s_{t+1})$ 塞进 buffer。
- 从 buffer 里 sample 一个 batch 的 data，其中某一笔是 $(s_i, a_i, r_i, s_{i+1})$。
- 计算 target $y$：$y = r_i$ 加上 target Q function 在 $s_{i+1}$ 上、对使它最大的 $a$ 算出的 Q value。
- 学习 Q：希望 $Q(s_i, a_i)$ 与 $y$ 越接近越好，这是一个 **regression** problem。
- 最后，**每 $C$ 个 step，把 $\hat{Q}$ 用 $Q$ 替代掉**（屏幕写 “Every C steps reset $\hat{Q} = Q$”；口播说「每 t 個 step」，以屏幕的 $C$ 为准）。

![Q-Learning Algorithm → Pathwise Derivative Policy Gradient，标出 1–4 四处改动](slides/32_q_learning_to_pathwise_four_changes.webp)

把它改成 **Pathwise Derivative Policy Gradient**，**只要做四个改变**。屏幕原文：

```text
Q-Learning Algorithm ➜ Pathwise Derivative Policy Gradient

• Initialize Q-function Q, target Q-function Q̂ = Q, actor π,
  target actor π̂ = π

• In each episode
  • For each time step t
    ❶ • Given state s_t, take action a_t based on Q  π
         (exploration)
       • Obtain reward r_t, and reach new state s_{t+1}
       • Store (s_t, a_t, r_t, s_{t+1}) into buffer
       • Sample (s_i, a_i, r_i, s_{i+1}) from buffer (usually a batch)
    ❷ • Target y = r_i + max_a Q̂(s_{i+1}, a)   Q̂(s_{i+1}, π̂(s_{i+1}))
       • Update the parameters of Q to make Q(s_i, a_i) close
         to y (regression)
    ❸ • Update the parameters of π to maximize Q(s_i, π(s_i))
       • Every C steps reset Q̂ = Q
    ❹ • Every C steps reset π̂ = π
```

（屏幕上被替换掉的 “Q” 和 “$\max_a \hat{Q}(s_{i+1},a)$” 都用删除线划掉。）

**初始化的变化**：除了 Q 和 target Q $\hat{Q}=Q$ 之外，还要初始化 **actor $\pi$** 和 **target actor $\hat{\pi}=\pi$**。

**改动 1：把 Q 换成 π（决定动作的方式）**

- 本来是用 Q 来决定在 state $s_t$ 产生哪一个 action $a_t$；现在**直接用 π**。
- 我们 learn 了一个 actor，**不用再解 arg max problem**：actor input $s_t$，就会告诉我们该采取哪一个 $a_t$。

**改动 2：target 里的 max 用 target actor 代替**

- 本来这里要计算：在 $s_{t+1}$，采取哪一个 action $a$ 会得到最大的 Q value——看哪一个 $a$ 让 $\hat{Q}$ 最大，就采取那个 $a$，所以式子写成 $\max_a \hat{Q}(s_{i+1}, a)$。
- 现在 arg max problem 不好解，**由 policy 来解**：直接把 $s_{t+1}$ 带进 policy，就知道 given $s_{t+1}$ 时哪一个 action 会给出最大的 Q value。
- **为什么用 $\hat{\pi}$ 而不是 $\pi$？** 原来的 Q-learning 有两个 Q network：真正的 Q network 和 **target Q network**。实际 implement 这个算法时，**也会有两个 actor**：一个是真正要 learn 的 actor $\pi$，一个是 **target actor $\hat{\pi}$**。原理和 target Q network 一样：**计算 target value 时，不希望它一直变动**，所以 target actor 和 target Q function 平常的参数是固定住的，让 target 的 value 不会一直变化。
- 因此，要知道哪一个 $a$ 让 $\hat{Q}$ 最大，就**直接把 state 带进 $\hat{\pi}$，看它得到哪一个 $a$，就用那一个 $a$**。target 变成：

$$
y = r_i + \hat{Q}\left(s_{i+1}, \hat{\pi}(s_{i+1})\right)
$$

讲者：「其实跟原来的 Q-learning 也没什么不同，只是原来你要解 arg max 的地方，如果有一个 max over $a$ 的地方，**通通都用 policy 取代掉**就是了。」

**改动 3：多学一个 π**

- 之前只要 learn Q，现在**多 learn 一个 π**。
- learn π 的方向，就是 **maximize Q function**：希望得到的 actor 能让 Q function 的 output 越大越好。屏幕：**“Update the parameters of π to maximize $Q(s_i, \pi(s_i))$”**。
- 这和 learn GAN 里的 generator 的概念是一样的。

**改动 4：同步更新 target actor**

- 和原来一样，每 $C$ 步要把 target Q network 取代掉（reset $\hat{Q}=Q$）；
- 现在**也要把 target policy 取代掉**：屏幕新增 **“Every C steps reset $\hat{\pi} = \pi$”**。

---

## 14. 与 GAN 的联系

![Connection with GAN：GANs 与 AC 使用的技巧对照表](slides/33_connection_with_gan_table.webp)

**GAN 和 Actor-Critic 的方法确实非常类似。** 讲者说这里不细讲，可以去找一篇 paper：

> David Pfau, Oriol Vinyals, “Connecting Generative Adversarial Networks and Actor-Critic Methods”, arXiv preprint, 2016

屏幕上的对照表（**按行对齐抄录**）：

| Method | GANs | AC |
| --- | --- | --- |
| Freezing learning | yes | yes |
| Label smoothing | yes | no |
| Historical averaging | yes | no |
| Minibatch discrimination | yes | no |
| Batch normalization | yes | yes |
| Target networks | n/a | yes |
| Replay buffers | no | yes |
| Entropy regularization | no | yes |
| Compatibility | no | yes |

**知道 GAN 和 Actor-Critic 非常像有什么帮助？**

- 一个很大的帮助是：**GAN 和 Actor-Critic 都以难 train 而闻名**。
- 文献上各自发展了各种各样的方法，告诉你怎样把 GAN train 起来、怎样把 Actor-Critic train 起来。
- 但**做 GAN 和做 Actor-Critic 的其实是两群人**。这篇 paper 列出了 GAN 上有哪些技术有人做过、Actor-Critic 上有哪些技术有人做过。
- 也许 **GAN 上试过的技术，可以试着 apply 在 Actor-Critic 上**；**Actor-Critic 上做过的技术，也可以试着 apply 在 GAN 上**，看看 work 不 work。

这就是 Actor-Critic 与 GAN 之间的关系能带给我们的一个好处。讲者最后说：「这其实就是 Actor-Critic。讲到这里大家有没有问题要问的？」

---

## 15. 工程经验

1. **用期望代替单次采样来稳定 policy gradient**：累计回报 $G$ 是高方差随机变量，每次更新只能采很少的样本，偶尔抽到极端值（如 $G=100$ 或 $G=-10$）会让更新方向失真。用 critic 估计的期望值代替采样的 $G$，是 Actor-Critic 降低方差的核心思路。
2. **baseline 选 value function $V(s)$**：让优势项 $Q-V$ 有正有负，好的动作被加强、差的动作被削弱。
3. **优先只学一个 V 网络**：$Q(s_t,a_t)\approx r_t+V(s_{t+1})$，于是优势写成 $r_t+V(s_{t+1})-V(s_t)$。少估一个网络就少一份估计误差；引入的随机性只有单步 reward $r$，方差远小于整条轨迹的 $G$。A3C 原论文的实验也表明这样做效果最好。
4. **一步 TD 形式的优势可以直接在线计算**：只需要 $(s_t, a_t, r_t, s_{t+1})$，不必等整条 episode 结束才得到回报，适合多步展开（n-step）或持续交互的训练。
5. **Actor 与 Critic 共享底层特征提取层**：两者输入都是 state；图像输入（Atari、3D 游戏）时前几层 CNN 提取的 high-level 特征可以共用，减少参数量和重复计算。注意两个 loss 会同时更新共享层，需要平衡两者的 loss 权重。
6. **给 policy 输出加熵正则**：鼓励输出分布的熵更大，让各动作概率更平均，从而促进探索；熵权重过大会让策略过于随机，需要调参。
7. **并行采样提升吞吐，A2C 往往就够用**：A3C 用多个 worker 各自与环境互动、把梯度汇总到 global network，相当于「影分身一起修行」。讲者指出作业不强制做 A3C，**实现 A2C 即可**；没有多核 CPU 时异步实现也不方便。
8. **让各 worker 的数据尽量多样**：例如迷宫中给不同 worker 不同的起始位置，避免所有 worker 收集到相似的轨迹。
9. **异步更新会用到「过期」的参数**：worker 拿 $\theta^1$ 算梯度，回传时全局参数可能已被别的 worker 改成 $\theta^2$；A3C 接受这种不一致。若对稳定性要求高，可以考虑同步版本（A2C），每轮等所有 worker 完成后再统一更新。
10. **连续动作空间用确定性策略 + Q 的梯度**：动作是连续向量时，$\arg\max_a Q(s,a)$ 难以求解，改由 actor 直接输出动作，通过把 actor 和 Q 串成一个大网络、固定 Q、对 actor 做 gradient ascent 来最大化 $Q(s,\pi(s))$。
11. **DPG/DDPG 可以沿用 DQN 的技巧**：replay buffer、target network、exploration 都可以继续使用；并且要同时维护 **target Q** 和 **target actor**，每 $C$ 步同步一次，保证 target 稳定。
12. **确定性策略本身不探索**：连续控制中通常要在 actor 输出的动作上额外加噪声（例如探索噪声）来收集多样数据，这对应屏幕上标注的 “Exploration”。
13. **借鉴 GAN 的训练技巧**：GAN 与 Actor-Critic 结构相似且都难训练，对照表显示 GAN 侧的 label smoothing、historical averaging、minibatch discrimination 尚未在 AC 中使用，可以尝试迁移；反过来 AC 侧的 target networks、replay buffers、entropy regularization 等也可为 GAN 提供思路。

---

## 16. 数字核对与口播勘误

| 项目 | 字幕／口播 | 屏幕 | 笔记采纳 |
| --- | --- | --- | --- |
| 视频时长 | — | 约 2055 秒（34:15） | 约 34:15 |
| A3C 论文作者 | — | Volodymyr Mnih 等，ICML 2016 | 以屏幕为准 |
| discount factor | 0.9 或 0.99 | 公式中写 $\gamma^{t'-t}$ | 0.9 或 0.99 |
| 采样得到的 G | 口播只举例 G = 100、G = −10 | 图上五个值：**G = 100、G = 3、G = 1、G = 2、G = −10** | 五个值全部列出 |
| 「另一个 critic 叫做 pi」 | 字幕作「pi」 | 屏幕为 State-action value function $Q^\pi(s,a)$ | 指 Q |
| 「一个是 D」 | 字幕「一个是 D，就不用 estimate Q 了」 | 屏幕为 critic $V^\pi(s)$ | 应为 V |
| 「Q 是所有未来 step 的 reward 总和」 | 讲者随即纠正「说错，不是 Q，是 G」 | — | G |
| Q 与 V 的关系式 | 口播「r + V」 | $Q^\pi(s_t^n,a_t^n)=E[r_t^n+V^\pi(s_{t+1}^n)]$；屏幕未写出 $\gamma$ | 按屏幕书写，实际实现若使用折扣回报需补上 $\gamma$ |
| A3C worker 数 | 8 个 worker 至少 8 颗 CPU | 图中 Worker 1、2、3、…、n | 8 |
| 影分身数量 | 1000 个 | 漫画画面为大量影分身 | 1000（口播） |
| A3C 梯度符号 | 讲者说图上的三角形方向怪，应为 ∇ | 图中写 $\Delta\theta$，更新式 $\theta^1+\eta\Delta\theta$ | 按屏幕写 $\Delta\theta$ |
| A3C 图来源 | — | medium.com/emergent-future/…a3c-c88f72a5e9f2 | 以屏幕为准 |
| 棋灵王对白 | 小馬步飞 / 大馬步飞 | 漫画：「不要下小馬步飛」「你是要大馬步飛」 | 一致 |
| target 更新周期 | 口播「每 t 个 step」 | 屏幕 “Every C steps” | C |
| Pathwise 论文 | — | DPG：ICML 2014；DDPG：ICLR 2016 | 以屏幕为准 |
| GAN 对照表 | — | Freezing learning yes/yes；Label smoothing yes/no；Historical averaging yes/no；Minibatch discrimination yes/no；Batch normalization yes/yes；Target networks n/a/yes；Replay buffers no/yes；Entropy regularization no/yes；Compatibility no/yes | 按行对齐抄录 |
| GAN 论文 | “Connecting Generative Adversarial Network and Actor-Critic Method” | “Connecting Generative Adversarial Networks and Actor-Critic Methods”, arXiv preprint, 2016，作者 David Pfau, Oriol Vinyals | 以屏幕为准 |
| 结尾网址 | 字幕 “http://aintu.tw” | 片头片尾字幕中的网址 | 应为 http://ai.ntu.edu.tw/ |

---

## 本讲收束

读完应能：

1. 说明 policy gradient 中 $G$ 的高方差问题，以及为什么要用 critic 的期望估计代替采样；
2. 写出 Actor-Critic 的优势项 $Q-V$，并推导 Advantage Actor-Critic 的一步形式 $r_t + V(s_{t+1}) - V(s_t)$，说清只估一个 V 网络的好处与代价；
3. 画出 Advantage Actor-Critic 的「互动 → 学 V → 更新 actor」循环，并说出共享参数、熵正则两个技巧；
4. 描述 A3C 的 global network + 多 worker 异步更新流程，以及参数可能过期的特点；
5. 从「critic 告诉 actor 该怎么做」和「actor 充当 arg max 求解器」两个角度理解 Pathwise Derivative Policy Gradient；
6. 把 Q-learning 算法改写成 Pathwise Derivative Policy Gradient，说清四处改动；
7. 对照 GAN 与 Actor-Critic 的技巧表，理解两者可以互相借鉴。

*课堂截图取自 YouTube 视频画面；本压缩包只包含 notes.md 与 slides/ 截图。*
