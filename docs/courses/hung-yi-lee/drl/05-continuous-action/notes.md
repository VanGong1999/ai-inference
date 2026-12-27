# DRL Lecture 5: Q-learning (Continuous Action)

- 课程：李宏毅（Hung-yi Lee）Deep Reinforcement Learning
- 视频：[DRL Lecture 5: Q-learning (Continuous Action)](https://www.youtube.com/watch?v=tnPVcec22cg)
- 播放列表：[DRL 课程播放列表](https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_)
- 本讲主题：**Q-learning 怎样处理连续动作**。核心困难是每一步都要解 \(a=\arg\max_a Q(s,a)\)，而连续动作无法穷举。
- 字幕来源：YouTube 提供的繁体中文字幕，正文整理为简体中文。课中插入的机械臂演示片段（约 11:47–14:32）没有对应字幕，这一段按**画面上的英文字幕和标注**整理，讲者的口头评论只在能听清时补充。
- 专名和数字以屏幕为准。课件是英文，口播是中文。

## 目录

1. [开场与本讲在课程中的位置](#1-开场与本讲在课程中的位置)
2. [为什么 Q-learning 比 policy gradient 稳](#2-为什么-q-learning-比-policy-gradient-稳)
3. [连续动作带来的困难](#3-连续动作带来的困难)
4. [Solution 1：采样一批动作，挑 Q 最大的](#4-solution-1采样一批动作挑-q-最大的)
5. [Solution 2：把动作当参数，用梯度上升](#5-solution-2把动作当参数用梯度上升)
6. [Solution 3：专门设计网络，让 arg max 变得容易](#6-solution-3专门设计网络让-arg-max-变得容易)
7. [课堂提问：Σ 必须是正定的](#7-课堂提问σ-必须是正定的)
8. [演示：用 Q-learning 训练机械臂开门](#8-演示用-q-learning-训练机械臂开门)
9. [Solution 4：不用 Q-learning，走向 Actor-Critic](#9-solution-4不用-q-learning走向-actor-critic)
10. [工程经验](#10-工程经验)
11. [数字核对与口播勘误](#11-数字核对与口播勘误)

---

## 1. 开场与本讲在课程中的位置

![课程大纲，红框标出本讲主题 Q-Learning for Continuous Actions](slides/01_00m12s.webp)

开场画面就是 **Outline**，三项依次是：

- **Introduction of Q-Learning**（黄色条）
- **Tips of Q-Learning**（绿色条）
- **Q-Learning for Continuous Actions**（蓝色条，**红框圈出，表示本讲内容**）

讲者先交代今天的安排：

- 把剩下的一点 **Q-learning** 讲完。
- 接下来讲 **Actor-Critic**。
- 再往后讲：如果强化学习里碰到 **reward 非常 sparse（稀疏）** 的情况怎么办。
- 最后讲：**完全没有 reward** 时怎么办。完全没有 reward 的情况叫做 **Imitation Learning（模仿学习）**。

然后进入本讲：“今天首先跟大家继续讲一下 Q-learning。”

---

## 2. 为什么 Q-learning 比 policy gradient 稳

讲者先比较两类方法，说明为什么值得把 Q-learning 讲完，再讨论它的局限。

- **和 policy gradient based 方法比起来，Q-learning 其实比较稳。**
- policy gradient **没有太多游戏是玩得起来的**。
- 课程作业的例子：
  - **作业 4-1 是 Pong**；
  - **作业 4-2 是 Breakout**（字幕写成 “Breaking”，屏幕与课程作业对应的是 Breakout）。
- 为什么 4-1 不用 Breakout？因为 **policy gradient 在 Breakout 上做不太起来**。
- **policy gradient 比较不稳，尤其是在没有 PPO 之前**，很难用 policy gradient 做成什么事情。
- **Q-learning 相对而言比较稳。** 最早让大家注意到 deep reinforcement learning 的工作，是 **DeepMind 用 deep reinforcement learning 玩 Atari 游戏**的论文，**用的就是 Q-learning**。

讲者给出他认为 Q-learning **比较容易、比较好 train** 的理由：

1. 在 Q-learning 里，**只要能够 estimate 出 Q-function，就保证一定可以找到一个比较好的 policy**。也就是说，只要估出 Q-function，就保证可以 **improve 你的 policy**。
2. **estimate Q-function 比较容易，因为它就是一个 regression problem（回归问题）。**
3. 回归问题里，**看 regression 的 loss 有没有下降，就知道 model 现在 learn 得是不是越来越好**。训练进度是可以直接观察的。
4. 所以 **estimate Q-function 比直接 learn 一个 policy 更容易**；而且只要估出了 Q-function，就保证能得到更好的 policy。
5. 结论：**一般而言 Q-learning 比较容易操作。**

接着转折：**Q-learning 最大的问题，是它不太容易处理 continuous action（连续动作）。**

---

## 3. 连续动作带来的困难

什么时候动作是连续的？

- 作业里只玩 Atari 游戏，agent 只需要决定**上下左右**这类动作，这些动作是 **discrete（离散）** 的。
- 很多时候动作是连续的。例子一：**开自驾车**。agent 要决定方向盘**左转几度、右转几度**，这是连续的。
- 例子二：**机器人**。假设机器人身上有 **50 个关节**，它的每一个 action 就对应这 **50 个关节的角度**，而这些角度也是连续的。

所以很多时候，**action 不是一个离散的东西，而是一个 vector（向量）**。这个向量的**每一个 dimension 都有一个对应的 value，而且都是 real number（实数）**，因此是连续的。

![Continuous Actions：动作是连续向量，关键一步是解 arg max](slides/02_03m22s.webp)

这一页标题是 **Continuous Actions**，屏幕上写出：

- **Action \(a\) is a continuous vector**
- \(a = \arg\max_a Q(s,a)\)
- 下方先列出标题 **Solution 1** 和 **Solution 2**，具体内容随后逐步出现。

为什么连续动作让 Q-learning 变难？

- 做 Q-learning 时，**很重要的一步是要解这个 optimization problem**：估出 Q-function \(Q(s,a)\) 以后，**必须找到一个 \(a\)，让 \(Q(s,a)\) 最大**。
- 如果 \(a\) 是离散的，**可能性是有限的**。例如 Atari 小游戏里，\(a\) 就是**上、下、左、右和开火**，数量有限，**可以把每一个可能的 action 都代入 Q，算出它的 Q value**，再取最大。
- 如果 \(a\) 是连续的，就很麻烦：**无法穷举所有可能的 continuous action**，去试哪一个能让 Q 最大。

于是问题变成：概念上反正就是要解 \(a=\arg\max_a Q(s,a)\)，**但怎么解？** 讲者给出几种不同的 solution。

---

## 4. Solution 1：采样一批动作，挑 Q 最大的

![Solution 1：采样 N 个动作，看哪个得到最大的 Q value](slides/03_04m12s.webp)

屏幕在 Solution 1 下逐步写出两行：

- **Sample a set of actions: \(\{a_1, a_2, \cdots, a_N\}\)**
- **See which action can obtain the largest Q value**

讲解过程：

- 如果不知道怎么解，因为 \(a\) 很多、**没有办法穷举**，那就**用 sample 的**：采样出 **\(N\) 个**可能的 \(a\)。
- 把这 \(N\) 个动作**一个一个代入 Q-function**，看谁的 Q value 最大。（口播里有一句“看谁最快”，按上下文意思是**看谁的 Q 最大**。）
- 这个方法**其实也不会太不 efficient**：真正运算时会用 **GPU**，所以可以**一次把 \(N\) 个 continuous action 都丢进 Q-function，一次得到 \(N\) 个 Q value**，再看谁最大。
- 局限：**这不是一个非常精确的做法**。因为实际上**没有办法做太多的 sample**，所以最后决定的 action **可能不是非常精确**。

这是第一个 solution。

---

## 5. Solution 2：把动作当参数，用梯度上升

![Solution 2：用 gradient ascent 解这个优化问题](slides/04_05m42s.webp)

屏幕在 Solution 2 下写出：

- **Using gradient ascent to solve the optimization problem.**

讲解过程：

- 既然要解的是一个 **optimization problem**，就可以用梯度方法来解。
- 讲者口误说成 “gradient descent”，随即更正：**现在是要 maximize objective function，所以这是 gradient ascent，不是 descent**。“我的意思是一样的，我相信大家都很清楚。”屏幕上写的也是 **gradient ascent**。
- 做法：**把 \(a\) 当作 parameter**，找一组 \(a\) 去 **maximize Q-function**。用 **gradient ascent 去 update \(a\) 的 value**，看最后能不能找到一个让 Q 最大的 \(a\)。这里 Q-function 就是要最大化的 objective function。

两个问题：

1. **global maximum 的问题**：梯度上升**不见得能真的找到最 optimal 的结果**，可能停在局部最优。
2. **运算量显然很大**，因为要 **iterative 地 update \(a\)**。讲者的类比是：**train 一个 network 就已经很花时间了**；如果用 gradient ascent 处理连续动作，**等于每次要决定 take 哪一个 action 时，都还要再做一次类似 train network 的过程**。运算量很大。

这是第二个 solution。

---

## 6. Solution 3：专门设计网络，让 arg max 变得容易

讲者说第三个 solution **有点神奇**：

- **特别 design 一个 network 的架构，特别 design 你的 Q-function，使得解那个 arg max 的 problem 变得非常容易。**
- 也就是说，这里的 Q-function **不是一个 general 的 Q-function**，而是**特别设计它的样子**，让“找哪一个 \(a\) 能让 Q 最大”这件事变得非常容易。

![Solution 3：网络由状态输出 μ(s)、Σ(s)、V(s)，再与动作合成 Q](slides/05_06m42s.webp)

这一页的标题仍是 **Continuous Actions**，小节是：

- **Solution 3　Design a network to make the optimization easy.**

动画逐步展开的结构：

- 左边输入 **\(s\)**，粗箭头进入橙色方块 **\(Q^\pi\)**。
- 网络分出三个输出：
  - **\(\mu(s)\)**，旁边标注 **vector**（黄色竖条）；
  - **\(\Sigma(s)\)**，旁边标注 **matrix**（绿色方块）；
  - **\(V(s)\)**，旁边标注 **scalar**（蓝色小方块）。
- 底部公式：

\[
Q(s,a)=-(a-\mu(s))^{T}\Sigma(s)(a-\mu(s))+V(s)
\]

讲解：

- 输入的 state \(s\) **通常是一个 image**，也可以用**一个向量或一个 matrix** 来表示。
- 输入 \(s\) 以后，这个 Q-function **output 3 个东西**：
  - **\(\mu(s)\)，是一个 vector**；
  - **\(\Sigma(s)\)，是一个 matrix**；
  - **\(V(s)\)，是一个 scalar**。
- Q-function 本来是**吃一个 \(s\) 和一个 \(a\)，再决定一个 value**：在某一个 state take 某一个 action 时，**expected reward 有多大**。
- **到目前为止，这个网络只吃 \(s\)，还没有把 \(a\) 吃进来。** \(a\) 是在网络吐出 \(\mu\)、\(\Sigma\) 和 \(V\) 之后才引入的，**用 \(a\) 和这 3 个东西互相作用**，才算出最终的 Q value。
- 实际运作顺序：**先 input \(s\)，得到 \(\mu\)、\(\Sigma\)、\(V\)；然后再 input \(a\)**，按底部公式计算。

![写出 Q(s,a) 的二次型公式](slides/06_07m22s.webp)

这一帧公式已经完整出现，讲者开始解释 \(a\) 怎样和三个输出相互作用。

### 6.1 公式里每一项的形状

![用色块标出动作向量、转置后的行向量和矩阵](slides/07_07m52s.webp)

动画用色块标出各项的形状：

- 公式最左边的 **\(a\)** 上方有一根**蓝色竖条**，表示动作是**竖着的 column vector**。
- 第一个括号 \((a-\mu(s))\) 下面，是**横放的蓝色条和黄色条**，对应 \((a-\mu(s))^{T}\)：讲者说它是**一个横的 vector，是倒下来的 vector**。
- 第二个括号 \((a-\mu(s))\) 里，**蓝色竖条和黄色竖条**分别对应 \(a\) 和 \(\mu(s)\)，两者都是竖的 vector。
- 下一帧还会在 **\(\Sigma(s)\)** 下面补上**绿色方块**，表示它是 matrix。

讲解：

- \(a\) 现在是 continuous action，所以 **\(a\) 也是一个 vector**。如果是操作机器人，**这个 vector 的每一个 dimension 可能对应机器人某一个关节，数值就是那个关节的角度**。
- 把 **\(a\) 这个 vector 减掉 \(\mu\) 这个 vector**，再**取 transpose**，所以得到一个横的 vector。
- **\(\Sigma\) 是一个 matrix。**
- \(a\) 和 \(\mu(s)\) **都是 vector，相减以后还是一个竖的 vector**。
- 接着把这个（横的）vector **乘上 matrix \(\Sigma\)，再乘上那个竖的 vector**，得到的是**一个 scalar**。
- 把这个 scalar **再加上 \(V(s)\)**，得到另一个 scalar。**这个数值就是 \(Q(s,a)\)，就是 Q value。**

形状可以记成：

| 量 | 形状 | 作用 |
|---|---|---|
| \(a\) | vector | 连续动作，例如各关节角度 |
| \(\mu(s)\) | vector | 网络根据状态输出，后面会看到它就是最优动作 |
| \((a-\mu(s))^{T}\) | 行向量 | 差值取转置后变成横的 |
| \(\Sigma(s)\) | matrix | 夹在两个向量中间 |
| \((a-\mu(s))^{T}\Sigma(s)(a-\mu(s))\) | scalar | 二次型 |
| \(V(s)\) | scalar | 加到二次型上 |
| \(Q(s,a)\) | scalar | 最终的 Q value |

### 6.2 为什么最优动作就是 \(\mu(s)\)

![结论：μ(s) 就是使 Q(s,a) 最大的动作](slides/08_08m52s.webp)

这一帧补全了：

- \(\Sigma(s)\) 下方的**绿色方块**，表示 matrix；
- 右侧红色结论：

\[
\mu(s)=\arg\max_a Q(s,a)
\]

推导过程：

- Q 被定义成这个样子以后，要找一个 \(a\) 去 maximize 这个 Q value。**这个 solution 非常简单。**
- 关键在中间这一项：\((a-\mu)\) 乘上 \(\Sigma\) 再乘上 \((a-\mu)\)，**这一项一定是正的**（正定条件见下一节）。
- **前面再乘上一个负号。**
- 所以，如果不看这个负号，**第一项的值越小，最终的 Q value 就越大**。因为整体是 **用 \(V\) 减去第一项**（第一项带着负号）。
- 怎样让第一项最小？**直接把 \(a\) 设成 \(\mu\)**，让 \(a-\mu=0\)，这一项就变成 0，也就是最小。
- 因此 **\(a=\mu(s)\) 时 Q 最大**，也就是 \(\mu(s)=\arg\max_a Q(s,a)\)。

---

## 7. 课堂提问：Σ 必须是正定的

讲到“这一项一定是正的”时，有同学提问。讲者回应：

- “你这个问题问得很好。”
- 问题是：**如果 \(\Sigma\) 不是正定的呢？** 如果它不是正定的，**这个二次型有可能出现 negative 的 value**。
- 讲者承认：**其实有假设它是正定的，这边少讲一个东西。**
- 原因：这个结构和 **Gaussian distribution** 类似。**\(\mu\) 就是 Gaussian 的 mean，\(\Sigma\) 就是 Gaussian 的 variance / covariance**。而 covariance **是一个 positive definite 的 matrix**。
- 怎样保证 \(\Sigma\) 一定是 positive definite？
  - 在这个网络 \(Q^\pi\) 里，**它不是直接 output \(\Sigma\)**。
  - 如果直接 output 一个 \(\Sigma\)，**它可能不见得是 positive definite**。
  - 网络其实是 **output 一个 matrix，再把那个 matrix 和它的 transpose 相乘**，这样可以确保结果是 positive definite 的。
- 讲者说：**这边确实漏讲了一块，感谢你特别提出来。** 并建议**去那篇 paper 里面 check 一下这个 trick**，它能保证 \(\Sigma\) 是 positive definite 的。

补上这个条件之后：

- 前面这一项因为 **\(\Sigma\) 是 positive definite，所以一定是正的**。
- 要让这一项最小，就把 **\(a\) 设成 \(\mu(s)\)**。设成 \(\mu(s)\) 以后，**Q 的值最大**。
- 于是这个问题就解了。一般而言，如果 Q 是一个 general function，arg max 很难算；但这里 **specifically design 了 Q 这个 function**，所以 **\(a\) 只要设成 \(\mu(s)\)，就得到 maximum 的 value**。解 arg max 变得非常容易。

小结（约 11:41）：

- **Q-learning 不是不能用在 continuous 的情况，是可以用的。**
- **只是有一些局限：Q-function 不能随便乱设，它必须有一些限制。**

---

## 8. 演示：用 Q-learning 训练机械臂开门

讲完 Solution 3 后，课程插入一段文献中的演示视频。讲者说：刚才那个方法用在 **robotic** 上面，看起来可以得到一些不错的结果；这是**文献上的例子，用 Q-learning 来训练机械手臂**。

演示片信息（画面标题与作者）：

- 标题：**Deep Reinforcement Learning for Robotic Manipulation**
- 作者：**Shixiang Gu, Ethan Holly, Timothy Lillicrap, Sergey Levine**
- 链接一直显示在画面下方：**https://www.youtube.com/watch?v=ZhsEKTo7V04**

![演示片标题 Deep Reinforcement Learning for Robotic Manipulation](slides/09_12m07s.webp)

### 8.1 任务：用一个或两个机器人学习开门

![用一个或两个 robot workers 训练开门策略](slides/10_12m10s.webp)

画面文字：

> **We train door opening policies using one or two robot workers.**

也就是训练**开门策略**，比较 **1 个 robot worker** 和 **2 个 robot workers**。

### 8.2 学习曲线：两个 worker 学得更快

![test reward 随训练小时数变化，蓝线为 1 worker，绿线为 2 workers](slides/11_12m17s.webp)

坐标轴上印出的刻度：

- 纵轴 **test reward**：**0.4、0.3、0.2、0.1、0.0、−0.1、−0.2、−0.3**
- 横轴 **hours**：**0.5、1.0、1.5、2.0、2.5、3.0、3.5、4.0**
- 图例：**蓝色 = 1 worker**，**绿色 = 2 workers**

下面的曲线高度是按曲线和网格线的相对位置读出的近似值。坐标轴刻度是屏幕上印出的：

| 训练时间 | 1 worker（蓝） | 2 workers（绿） |
|---|---|---|
| 曲线左端，约 0.1 h | 约 −0.16 | 约 −0.08 |
| 0.5 h | 约 0.00 | 约 0.04 |
| 1.0 h | 约 0.05 | 约 0.07 |
| 1.5 h | 约 0.07 | 约 0.19 |
| 2.0 h | 约 0.08 | 约 0.27 |
| 2.5 h | 约 0.08 | 约 0.39 |
| 3.0 h | 约 0.11 | 约 0.33 |
| 3.5 h | 约 0.11 | 约 0.34 |
| 4.0 h | 约 0.19 | 约 0.42 |
| 曲线右端，约 4.1 h 附近 | 约 0.20 | 绿色最高约 0.44 |

读图要点：

- 两条曲线都从负的 test reward 开始上升。
- **1 worker 在大约 1.5 h 到 2.8 h 之间几乎停在略高于 0 的位置**，大约 0.08，之后才继续升到约 0.2。
- **2 workers 从大约 1.2 h 起明显超过 1 worker**，在 2.5 h 前后已经到约 0.3–0.4，之后在约 0.22 到 0.44 之间波动，整体明显高于蓝线。
- 讲者在这一段说，后面还有另外一个机器人，**两个机器人一起学**；两个一起学比单独一个更快。画面上的曲线支持这一点：**同样的训练小时数下，2 workers 的 test reward 更高。**

### 8.3 单个 worker 训练 4 小时

![红圈标在 1 worker 曲线约 4.0 小时处](slides/12_12m21s.webp)

红色圆圈和向上的箭头标在**蓝色 1 worker 曲线、约 4.0 hours** 的位置，该处 test reward **大约 0.1，略高于 0.1 刻度线**。接着播放这个策略的实际表现。

![Single Worker - 4 hours，播放速度 1.5x](slides/13_12m28s.webp)

画面标注：

- **Single Worker - 4 hours**
- 右下角播放速度 **1.5x**

机械臂伸向门，抓住并转动门上的机构，把门打开。讲者前面说这是在学习开门。

![单个 worker 仍然不够鲁棒，成功率低于 20%](slides/14_12m36s.webp)

随后出现黑底字幕：

> **However, it is still not robust (<20% success rate).**

意思是：单个 worker 训练 4 小时后虽然能开门，**但仍然不够鲁棒，成功率低于 20%**。

### 8.4 两个 worker 训练 2.5 小时

![Two Workers - 2.5 hours - Ep1，1.5x](slides/15_12m46s.webp)

标注：**Two Workers - 2.5 hours - Ep1　1.5x**。前景机械臂在开门，门后还能看到另一台机械臂。

![Two Workers - 2.5 hours - Ep2，1.5x](slides/16_12m56s.webp)

标注：**Two Workers - 2.5 hours - Ep2　1.5x**。这是两个 worker、训练 2.5 小时后的第二次演示。

### 8.5 单个 worker 训练 2.5 小时作为对照

![红圈标在 1 worker 曲线的 2.5 小时处](slides/17_13m00s.webp)

红色圆圈标在**蓝色 1 worker 曲线、2.5 hours** 处。该处略低于 **0.0** 刻度线，test reward **大约 −0.02**。

![Single Worker - 2.5 hours，1.5x](slides/18_13m10s.webp)

标注：**Single Worker - 2.5 hours　1.5x**。这一段用来对照：同样训练 2.5 小时，单个 worker 的表现还停留在较低的 test reward。

### 8.6 加入噪声后的训练阶段

![接下来看加入噪声后的训练阶段](slides/19_13m24s.webp)

黑底字幕：

> **Next, we will look at the stages of training with added noise.**

接下来看**加入噪声（added noise）之后，训练的各个阶段**。

![曲线早期，约 0.5 小时处的红圈](slides/20_13m28s.webp)

红色箭头指向曲线左侧的红圈，位置在 **0.5 hours** 附近、两条曲线刚分开之后。红圈落在略低于 **0.0** 的位置，test reward **大约 −0.06**。这对应训练很早的阶段。

![Training - 30 minutes，1.5x](slides/21_13m32s.webp)

标注：**Training - 30 minutes**，左侧速度 **1.5x**。机械臂在门前摸索，动作还不成形。

![Training - 1 hour，1.5x](slides/22_13m48s.webp)

标注：**Training - 1 hour**，左侧速度 **1.5x**。机械臂的末端靠近门把手一带，仍在尝试。

![红圈标在 2 workers 曲线约 2.5 小时处](slides/23_13m54s.webp)

红色圆圈和向上箭头标在**绿色 2 workers 曲线、约 2.5 hours** 的位置，test reward **大约 0.29，略低于 0.3 刻度线**。

![Training - 2.5 hours，1.5x](slides/24_13m58s.webp)

标注：**Training - 2.5 hours**，左侧速度 **1.5x**。对应上面绿线在 2.5 小时附近的阶段，机械臂已经能把手伸到门上操作。

### 8.7 扰动测试与多台机械臂

![Disturbance - Held Door，1x](slides/25_14m08s.webp)

标注：**Disturbance - Held Door**，左侧速度 **1x**。测试扰动：门被按住（held door）时，机械臂仍尝试开门。

![Disturbance - Pushed Arm，1x](slides/26_14m18s.webp)

标注：**Disturbance - Pushed Arm**，左侧速度 **1x**。测试扰动：机械臂被推动（pushed arm）时的表现。这一段讲者有口头评论，大意是在看外界干扰策略，但这段没有字幕，具体措辞无法可靠还原；画面标注本身是清楚的。

![一排机械臂，Reaching Up，3x](slides/27_14m24s.webp)

标注：**Reaching Up**，左侧速度 **3x**。画面是**一排机械臂**同时做向上够取的动作。讲者说：看起来蛮强的，有一大堆机器手臂；**所以看起来用这招还是可以用**。

演示的结论，对应讲者的收束：前面特别设计的 Q-learning 方法**可以用在连续动作的机器人控制上**，但下一节会说明，处理连续动作时 Q-learning 仍然比较麻烦。

---

## 9. Solution 4：不用 Q-learning，走向 Actor-Critic

![Solution 4：Don't use Q-learning](slides/28_14m32s.webp)

屏幕：

- **Solution 4　Don't use Q-learning**

讲者：

- **第四招就是不要用 Q-learning。**
- **用 Q-learning 处理 continuous 的 action 还是比较麻烦。**

![先出现 Policy-based](slides/29_14m44s.webp)

动画先画出左边的圆，里面写 **Policy-based**。

![Policy-based 与 Value-based 两个圆相交](slides/30_14m48s.webp)

随后画出右边的圆 **Value-based**，两个圆相交。

![交集是 Actor + Critic，下一讲讲解](slides/31_14m53s.webp)

最后补上三个箭头和文字：

- 左边 **Policy-based** → **Learning an Actor**
- 中间交集 → **Actor + Critic**，下面红字 **(Next Lecture)**
- 右边 **Value-based** → **Learning a Critic**

讲解：

- 到目前为止，课程讲过 **policy-based 的方法**，也讲过 **PPO**，这是**上上周**讲的。
- **上周**讲了 **value-based 的方法，也就是 Q-learning**。
- **这两者其实可以结合在一起，也就是 Actor-Critic 的方法。**
- 图上用红字标明，Actor + Critic 是 **Next Lecture（下一讲）** 的内容。

本讲到这里结束：连续动作下，Q-learning 可以用采样、对动作做梯度上升，或把 Q 设计成二次型，使最优动作直接等于 \(\mu(s)\)；如果仍嫌麻烦，就把 policy-based 和 value-based 结合起来，进入 Actor-Critic。

---

## 10. 工程经验

- **先判断动作空间是离散还是连续。** Atari 的上下左右和开火可以逐个代入 Q 再取最大；自驾车的方向盘角度、机器人 **50 个关节**的角度是连续向量，**不能穷举**。动作空间一旦连续，\(\arg\max_a Q(s,a)\) 本身就变成一个优化问题。
- **Q-learning 通常比早期的 policy gradient 稳，是因为估 Q 是回归。** 只要 Q 估得准，就能改进 policy；回归的 **loss 是否下降**可以直接当作训练是否在进步的信号。policy gradient 在没有 PPO 之前更不稳定，课程用 Pong 和 Breakout 的作业安排说明了这一点。
- **采样法适合先做基线，但精度受采样数限制。** 采 \(N\) 个动作，用 GPU **一次 batch 算出 \(N\) 个 Q**，实现简单。\(N\) 不够大时，选中的动作只是样本里最好的，不一定接近真正的最大值。
- **对动作做梯度上升，代价接近“每选一次动作就训练一次”。** 它能处理连续动作，但可能只到局部最优，而且每次决策都要迭代更新 \(a\)。如果控制频率高，这个开销很难接受。
- **把 Q 设计成关于动作的二次型，可以把 arg max 变成直接读网络输出。** 网络只输入 \(s\)，输出 \(\mu(s)\)、\(\Sigma(s)\)、\(V(s)\)，再和候选 \(a\) 合成 Q。执行时不必搜索动作，**直接取 \(a=\mu(s)\)**。
- **二次型前面的负号和 \(\Sigma\) 的正定性必须同时成立。** 只有 \(\Sigma\) 正定，\((a-\mu)^T\Sigma(a-\mu)\) 才对所有 \(a\neq\mu\) 为正，再乘负号后，\(a=\mu\) 才是最大值。若 \(\Sigma\) 不正定，二次型可能为负，最优动作就不再是 \(\mu(s)\)。
- **不要让网络直接吐出 \(\Sigma\)。** 直接输出的矩阵不一定正定。常见做法是让网络输出一个矩阵，再与它的转置相乘，得到正定矩阵。实现时要检查这一步，讲者也提醒去对应论文里核对这个 trick。
- **连续动作可以用 Q-learning，但 Q 的形式必须受限制。** Solution 3 的代价是放弃任意形状的 Q-function，换来容易求解的 arg max。
- **并行多个机器人采集经验，可以加快学习。** 演示曲线上，2 workers 大约从 1.2 小时之后就明显高于 1 worker；单个 worker 训练 4 小时仍被标注为成功率低于 20%，说明能完成任务不等于鲁棒。
- **评估连续控制策略时，要看扰动，而不只看顺利情况下的一次成功。** 演示专门展示了 **Held Door** 和 **Pushed Arm**。成功率、训练时长和扰动下的表现要分开看。
- **连续动作仍然麻烦时，可以不用纯 Q-learning。** policy-based 直接学 actor，value-based 学 critic，两者结合就是 Actor-Critic，适合连续动作。

---

## 11. 数字核对与口播勘误

| 项目 | 屏幕或讲解中的内容 | 说明 |
|---|---|---|
| 作业编号 | 作业 **4-1** 是 **Pong**，作业 **4-2** 是 Breakout | 字幕把 Breakout 写成 “Breaking”，按课程作业名称应为 Breakout |
| 机器人关节数 | 口播 **50 个关节** | 数字来自口播 |
| 采样个数 | 屏幕写作 \(\{a_1,a_2,\cdots,a_N\}\) | \(N\) 是采样动作的个数 |
| 梯度方向 | 屏幕：**gradient ascent** | 口播先说 gradient descent，随即更正为 ascent，因为目标是 maximize Q |
| 网络输出 | \(\mu(s)\) **vector**，\(\Sigma(s)\) **matrix**，\(V(s)\) **scalar** | 与屏幕标注一致 |
| Q 的公式 | \(Q(s,a)=-(a-\mu(s))^{T}\Sigma(s)(a-\mu(s))+V(s)\) | 与屏幕一致 |
| 最优动作 | \(\mu(s)=\arg\max_a Q(s,a)\) | 屏幕用红字写出 |
| 正定条件 | \(\Sigma\) 必须 positive definite | 讲者承认课件上漏讲，并说明用矩阵乘自身转置来保证正定 |
| 演示链接 | https://www.youtube.com/watch?v=ZhsEKTo7V04 | 演示画面下方一直显示这个链接 |
| 演示作者 | Shixiang Gu, Ethan Holly, Timothy Lillicrap, Sergey Levine | 与标题页一致 |
| 学习曲线纵轴 | test reward：0.4, 0.3, 0.2, 0.1, 0.0, −0.1, −0.2, −0.3 | 屏幕刻度 |
| 学习曲线横轴 | hours：0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 | 屏幕刻度 |
| 图例 | 蓝线 1 worker，绿线 2 workers | 屏幕图例 |
| 曲线上的点值 | 正文表格中的 reward 是按网格位置读出的近似值 | 这些是读图得到的近似高度 |
| 单 worker 4 小时标记 | 红圈在蓝线约 4.0 h，reward 约 0.1 | 随后画面写 Single Worker - 4 hours |
| 鲁棒性 | **(<20% success rate)** | 屏幕原文 |
| 两个 worker | Two Workers - 2.5 hours - Ep1 / Ep2 | 速度标注 **1.5x** |
| 单 worker 2.5 小时标记 | 红圈在蓝线 2.5 h，reward 略低于 0.0 | 随后画面写 Single Worker - 2.5 hours |
| 训练阶段 | Training - 30 minutes；Training - 1 hour；Training - 2.5 hours | 左侧速度均为 **1.5x** |
| 扰动 | Disturbance - Held Door；Disturbance - Pushed Arm | 左侧速度均为 **1x** |
| 多臂画面 | Reaching Up | 左侧速度 **3x** |
| 下一讲 | 红字 **(Next Lecture)** 标在 Actor + Critic 下 | 与口播“两者结合就是 Actor-Critic”一致 |
| 课程时间 | policy-based 与 PPO 是**上上周**；value-based / Q-learning 是**上周** | 口播 |

口播勘误与用词：

- “看谁最快”按上下文是“看谁的 Q 最大”。
- “gradient descent”已由讲者自己改口为 **gradient ascent**。
- 口播 “Q(pi)” 指屏幕上的网络 **\(Q^\pi\)**。
- 口播 “various” 指 Gaussian 的 **variance**。
- 口播 “continuous path” 指 continuous 的情况，不是另一条路径。
- 字幕 “Breaking” 指 **Breakout**。
