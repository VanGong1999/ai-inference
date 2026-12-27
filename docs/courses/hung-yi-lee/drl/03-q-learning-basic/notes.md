# DRL Lecture 3：Q-learning (Basic Idea)

| 项目 | 内容 |
|---|---|
| 课程 | 李宏毅（Hung-yi Lee）Deep Reinforcement Learning |
| 本节 | Lecture 3：Q-learning (Basic Idea) |
| 视频 | https://www.youtube.com/watch?v=o_g9JUMw1Oc |
| 播放列表 | https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_ |
| 时长 | 约 49 分 43 秒 |
| 讲者 | Hung-yi Lee（画面标题页署名） |

**字幕说明**：讲解内容依据视频自带的繁体中文字幕整理，已转为简体中文；字幕缺漏的片段（主要是漫画页的讲解）结合音频内容与画面板书补全。**专有名词、公式和数字以屏幕上的幻灯片为准。**

**截图说明**：源视频画面为 640×480（4:3）。每张截图都保留完整原始画面，等比放大后居中放到 1920×1080 画布上，左右各留黑边，没有裁切。画面中的红色激光笔光点和右下角的录屏水印属于原始画面，予以保留。

## 目录

1. 开场与课程大纲
2. Critic 与状态价值函数 $V^\pi(s)$
3. 漫画例子：《棋魂》中的阿光与“大马步飞”
4. 如何估计 $V^\pi(s)$：Monte-Carlo（MC）方法
5. 如何估计 $V^\pi(s)$：Temporal-difference（TD）方法
6. MC 与 TD 的比较
7. MC 与 TD 的例子（Sutton, Example 6.4）
8. 另一种 Critic：状态-动作价值函数 $Q^\pi(s,a)$
9. Pong 例子：不同状态下各动作的 Q 值
10. Q-learning 的基本循环
11. “更好”的定义与 $\pi'(s)=\arg\max_a Q^\pi(s,a)$
12. 证明：$\pi'$ 一定比 $\pi$ 好
13. Tip 1：Target Network
14. Tip 2：Exploration（$\varepsilon$-greedy 与 Boltzmann Exploration）
15. Tip 3：Replay Buffer 与 Off-policy
16. Typical Q-Learning Algorithm
17. 工程经验
18. 数字核对与口播勘误

---

## 1. 开场与课程大纲

![标题页：Q-Learning, Hung-yi Lee](slides/01_title.webp)

老师开场说明：**Q-learning 是什么**。在 machine learning 那门课里其实已经简单介绍过 Q-learning，今天先**很快地复习一下**，接下来会讲一些**之前没有讲过的 Q-learning tips**，最后讲 **Q-learning 怎么用在 continuous 的 action 上**。

![课程大纲 Outline](slides/02_outline.webp)

大纲页列出三部分：

- **Introduction of Q-Learning**（黄色）
- **Tips of Q-Learning**（绿色）
- **Q-Learning for Continuous Actions**（蓝色）

本节课讲前两部分：Q-learning 的简介，以及 Q-learning 的三个 tips（Target Network、Exploration、Replay Buffer）。第三部分在后续课程中讲。

---

## 2. Critic 与状态价值函数 $V^\pi(s)$

![Critic：V^π 的定义与 Space Invaders 例子，右上角橙色提示框](slides/03_critic_space_invaders.webp)

### 2.1 Q-learning 是 value-based 的方法

老师从 Q-learning 的简介开始：**Q-learning 这种方法是 value-based 的方法**。在 value-based 的方法里，**我们 learn 的并不是 policy，而是一个 critic**。

### 2.2 Critic 不直接决定动作，而是评价 actor

幻灯片要点：

- **A critic does not directly determine the action.**（critic 不直接决定动作。）
- **Given an actor $\pi$, it evaluates how good the actor is**（给定一个 actor $\pi$，critic 评价这个 actor 有多好。）
- **State value function $V^\pi(s)$**
  - **When using actor $\pi$, the cumulated reward expects to be obtained after visiting state s**（使用 actor $\pi$ 时，在访问状态 $s$ 之后，预期能获得的累积奖励。）

老师解释：假设有一个 actor $\pi$，critic 的工作就是**评价这个 actor $\pi$ 做得有多好或者有多不好**。

### 2.3 状态价值函数 $V^\pi(s)$ 的含义

$V^\pi(s)$ 的意思是：拿 $\pi$ 去跟环境互动，当 actor $\pi$ **看到某一个 state $s$**（如果玩 Atari 游戏，state $s$ 就是某一个画面），**接下来一直玩到游戏结束，累积的 reward 的期望值有多大**（accumulated reward 的 expectation）。

图示：$s \rightarrow V^\pi \rightarrow V^\pi(s)$，输出是一个 **scalar**。所以 $V^\pi$ 是一个 function，**输入一个 state，输出一个 scalar**，这个 scalar 代表 actor $\pi$ 看到 state $s$ 后，预期到游戏结束能得到多大的 value。

### 2.4 Space Invaders 例子

右侧两张 Space Invaders 截图：

- 左图：**$V^\pi(s)$ is large**。画面上还有很多外星人，底部有三个红色防护罩。老师说：接下来还有很多怪可以杀，所以会得到很大的分数，一直到游戏结束仍然有很多分数可以拿。
- 右图：**$V^\pi(s)$ is smaller**。剩下的外星人不多，红色防护罩已经消失。老师说：一方面剩下的怪不多，另一方面防护罩消失了，可能很快就会死掉，所以接下来预期得到的 reward 不会太大。

### 2.5 关键点：critic 总是绑定一个 actor

幻灯片右上角出现橙色提示框：**The output values of a critic depend on the actor evaluated.**（critic 的输出值取决于它所评价的 actor。）

老师强调：

- **讲 critic 的时候，一定要注意 critic 都是绑定一个 actor 的。**
- critic **没有办法凭空评价一个 state 的好坏**；它评价的是：在给定某一个 state 时，如果接下来互动的 actor 是 $\pi$，会得到多少 reward。
- **就算是同一个 state，接下来的 $\pi$ 不一样，得到的 reward 也不一样。** 例如左图这种局面，如果是一个正常的 $\pi$，可以杀掉很多怪；如果是一个很弱的 $\pi$，它站在原地不动，马上就被射死了，得到的 $V$ 还是很小。
- 所以 **critic 输出值的大小取决于两件事：一个是 state，另一个是 actor**。critic 衡量的是**某一个 actor 的好坏**，而不是 generally 衡量一个 state 的好坏。

---

## 3. 漫画例子：《棋魂》中的阿光与“大马步飞”

![Critic 漫画页：左侧板书两行 V(大马步飞) = bad / good](slides/04_critic_hikaru_no_go.webp)

老师接着用《棋魂》的一段漫画来说明“critic 的输出和 actor 有关”。（这一段约 03:31–04:40，字幕没有收录，以下根据音频和画面整理。）

漫画内容（从右往左读）：

- 右上格：老师说“**阿光，這時候 不要下小馬步 飛，而是要下 大馬步飛。**”
- 中间格（棋盘特写）：“**要是大馬步飛有100 手的話，小馬步飛 就只有99手。**”
- 右下格：“**之前走小馬步 是對的。**”
- 左下格：小男孩问“**我覺得小 馬也不錯 啊！**”，另一个气泡“**大馬？**”。旁边还有关于小馬步飛的说明：因为小馬步飛比较容易推测，也不容易露出破綻。

老师的讲解思路：

- 这个例子是阿光与人对弈的情节。在某个局面，老师告诉阿光：**这个时候不要下小馬步飛，而是要下大馬步飛**。
- 漫画里的解释是：如果**大馬步飛有 100 手**，**小馬步飛就只有 99 手**；但**以前**阿光还不够强的时候，下小馬步飛是对的，因为小馬步飛比较容易推测，也不容易露出破綻。
- 左侧板书逐步写出两行：
  - **$V^{\text{以前的阿光}}(\text{大馬步飛}) = \text{bad}$**：如果 actor 是**以前的阿光**，因为他比较弱，在这个局面下“大馬步飛”的价值是 **bad**。
  - **$V^{\text{變強的阿光}}(\text{大馬步飛}) = \text{good}$**：如果 actor 是**变强的阿光**，同样的“大馬步飛”价值变成 **good**。

**这个例子想强调的是：state value 其实 depend on 你的 actor。当 actor 改变的时候，state value function 的输出也会跟着改变。** 同一个局面、同一个动作，对弱的阿光是坏棋，对强的阿光是好棋。

> 注：板书位于画面最左侧，源视频中每行开头的 “V” 紧贴画面左边缘，上标文字从“以前的阿光”“變強的阿光”开始可见。

---

## 4. 如何估计 $V^\pi(s)$：Monte-Carlo（MC）方法

![How to estimate V^π(s)：Monte-Carlo (MC) based approach](slides/05_estimate_v_monte_carlo.webp)

老师提出问题：**怎么衡量这个 state value function？怎么衡量 $V^\pi(s)$？有两种不同的做法。** 他还预告：这种 critic 怎么演变成可以真的拿来采取 action，是等一下要讲的内容；现在先问**怎么 estimate 这些 critic**。

第一种：**Monte-Carlo (MC) based approach**。幻灯片写着 **The critic watches $\pi$ playing the game**（critic 观看 $\pi$ 玩游戏）。

- MC 方法**非常直觉**：要衡量 actor 好不好，就**让 actor 去跟环境互动，给 critic 看**。
- critic 统计：
  - **After seeing $s_a$, Until the end of the episode, the cumulated reward is $G_a$**。图示 $s_a \rightarrow V^\pi \rightarrow V^\pi(s_a) \longleftrightarrow G_a$。
  - **After seeing $s_b$, Until the end of the episode, the cumulated reward is $G_b$**。图示 $s_b \rightarrow V^\pi \rightarrow V^\pi(s_b) \longleftrightarrow G_b$。
- **但实际上不可能把所有的 state 都扫过**：如果玩 Atari 游戏，**state 是 image**，没办法穷举所有 state。
- 所以实际上 **$V^\pi(s)$ 是一个 network**。对 network 来说，**就算输入的 state 从来没有看过，它也可以想办法估测一个 value**。
- 训练方式：已知在 $s_a$ 之后的累积 reward 是 $G_a$，那么对 value function 来说，**输入 $s_a$ 时正确的输出应该是 $G_a$**；输入 $s_b$ 时正确的输出应该是 $G_b$。所以训练时**这就是一个 regression problem**：希望输入 $s_a$ 时输出的 value 与 $G_a$ 越接近越好，输入 $s_b$ 时与 $G_b$ 越接近越好，然后把 network 训练下去即可。

---

## 5. 如何估计 $V^\pi(s)$：Temporal-difference（TD）方法

![How to estimate V^π(s)：Temporal-difference (TD) approach](slides/06_estimate_v_td.webp)

第二种：**Temporal-difference (TD) approach**。

### 5.1 为什么需要 TD

- MC 方法每次都要算累积 reward，也就是从某个 state $s_a$ 一直玩到游戏结束所得到的所有 reward 的总和（上一页写成 $G_a$ 或 $G_b$）。
- 所以 **要 apply MC，必须至少把游戏玩到结束**。
- **但有些游戏非常长**，要玩到结束才能 update network，可能收集不到太多资料，花的时间太长。
- **TD 方法不需要把游戏玩到底**：只要在游戏的某个 state $s_t$，采取 action $a_t$，得到 reward $r_t$，跳到 state $s_{t+1}$，就可以 apply TD。幻灯片上方写出序列 **$\cdots s_t, a_t, r_t, s_{t+1} \cdots$**。

### 5.2 TD 依据的式子

幻灯片右上：

$$V^\pi(s_t) = V^\pi(s_{t+1}) + r_t$$

老师解释：假设现在用的是某个 policy $\pi$，在 state $s_t$ 它采取 action $a_t$，得到 reward $r_t$，进入 $s_{t+1}$。那么 $s_{t+1}$ 的 value 和 $s_t$ 的 value 之间**差了一项 $r_t$**：**$s_t$ 的 value 就是 $r_t$ 加上 $s_{t+1}$ 的 value**。

### 5.3 训练方式

图示：上面 $s_t \rightarrow V^\pi \rightarrow V^\pi(s_t)$，下面 $s_{t+1} \rightarrow V^\pi \rightarrow V^\pi(s_{t+1})$，两者进入一个减法节点（蓝色圆圈中的 “−”），得到：

$$V^\pi(s_t) - V^\pi(s_{t+1}) \longleftrightarrow r_t$$

- 训练时要做的**不是直接去估测 $V$**，而是**希望得到的 $V$ 能满足这个式子**。
- 把 $s_t$ 丢进 network 得到 $V(s_t)$，把 $s_{t+1}$ 丢进 value network 得到 $V(s_{t+1})$。式子告诉我们 **$V(s_t)$ 减 $V(s_{t+1})$ 应该等于 $r_t$**。
- 按照这个 loss，**希望两者相减与 $r_t$ 越接近越好**，训练下去、update $V$ 的参数，就可以把 $V$ function learn 出来。

幻灯片底部的英文说明（右端被水印遮住一部分）：**Some applications have very long episodes, so that delaying all learning until an episode's end is …**（有些应用的 episode 非常长，因此把所有学习都推迟到 episode 结束是……）

---

## 6. MC 与 TD 的比较

![MC v.s. TD：Larger variance / Smaller variance / May be inaccurate](slides/07_mc_vs_td.webp)

### 6.1 MC 的问题：方差大

- MC 最大的问题是 **variance 很大**。
- 玩游戏本身有随机性，所以 **$G_a$ 可以看成一个 random variable**：每次同样走到 $s_a$，最后得到的 $G_a$ 其实不一样。游戏本身有随机性，玩游戏的 model 本身也可能有随机性。
- **为什么差别会很大？因为 $G_a$ 是很多个不同 step 的 reward 的和**：$G_a$ 是从 $s_a$ 开始一直玩到游戏结束，每个 timestamp 的 reward 之和。
- 右上角列出式子：**$\mathrm{Var}[kX] = k^2 \mathrm{Var}[X]$**。把某个变量乘上 $k$ 倍，它的 variance 会变成原来的 $k^2$ 倍。所以 **$G_a$ 的 variance 相对于单个 step 的 reward 的 variance 是比较大的**。
- 幻灯片 MC 一行标注：**Larger variance**，**$G_a$ is the summation of many steps**。

### 6.2 TD：方差小，但可能不准

- 用 TD 时，要 minimize 图中的式子：$V^\pi(s_t)$ 与 $r + V^\pi(s_{t+1})$ 接近，其中 $V^\pi(s_{t+1})$ 由 $s_{t+1}$ 经过 $V^\pi$ 得到。
- 这里有随机性的是 **$r$**：在 $s_t$ 就算采取同一个 action，得到的 reward 也不见得一样，所以 $r$ 也是 random variable。
- **但 $r$ 的 variance 比 $G_a$ 小**，因为 $G_a$ 是很多 $r$ 合起来的，这里只是某一个 $r$。幻灯片标注 **Smaller variance**。
- **TD 的问题**：**$V$ 不见得估得准**。如果这个 $V$ 估得不准，用这个式子 learn 出来的结果也会不准。幻灯片用蓝色标注 **May be inaccurate**，箭头指向 $V^\pi(s_{t+1})$。

### 6.3 小结

**MC 和 TD 各有优劣。** 老师提到等一下会讲一个 MC 和 TD 综合的版本。**今天 TD 的方法比较常见，MC 的方法比较少用。**

---

## 7. MC 与 TD 的例子（Sutton, Example 6.4）

![MC v.s. TD 例子：[Sutton, v2, Example 6.4]](slides/08_mc_vs_td_sutton_example.webp)

这张图用来说明 TD 和 MC 的差异。右上角标注 **[Sutton, v2, Example 6.4]**。

### 7.1 数据

**The critic has the following 8 episodes**（critic 观察到以下 8 个 episode）：

| 序号 | episode |
|---|---|
| 1 | $s_a,\ r=0,\ s_b,\ r=0,\ \text{END}$ |
| 2 | $s_b,\ r=1,\ \text{END}$ |
| 3 | $s_b,\ r=1,\ \text{END}$ |
| 4 | $s_b,\ r=1,\ \text{END}$ |
| 5 | $s_b,\ r=1,\ \text{END}$ |
| 6 | $s_b,\ r=1,\ \text{END}$ |
| 7 | $s_b,\ r=1,\ \text{END}$ |
| 8 | $s_b,\ r=0,\ \text{END}$ |

左下角注明：**(The actions are ignored here.)**（这里忽略动作。）

也就是：一个 actor $\pi$ 跟环境互动了 **8 次**，得到 8 场游戏结果。critic 要据此估测 state 的 value。

### 7.2 $V^\pi(s_b) = 3/4$

$s_b$ 在 **8 场游戏里都出现过**，其中 **6 场得到 reward 1**，**2 场得到 reward 0**。所以看到 $s_b$ 以后直到游戏结束的累积 reward 期望值是 **$V^\pi(s_b) = 3/4$**，这非常直觉。

### 7.3 $V^\pi(s_a)$ 是多少？

幻灯片手写：**$V^\pi(s_a) = ?$　$0?$　$3/4?$**。有两个可能的答案，**一个是 0，一个是 3/4**，**取决于用 MC 还是 TD**，两者算出来的结果不一样。

- **Monte-Carlo：$V^\pi(s_a) = 0$**。$s_a$ 只出现过一次，看到 $s_a$ 后的累积 reward 是 $0 + 0 = 0$，所以 $s_a$ 的 expected reward 就是 0。
- **Temporal-difference：$V^\pi(s_a) = V^\pi(s_b) + r$**。在 $s_a$ 得到 reward $r = 0$ 后跳到 $s_b$，所以 $s_a$ 的 value 等于 $s_b$ 的 value 加上从 $s_a$ 跳到 $s_b$ 得到的 reward $r$。手写数值依次为 **$3/4$（左）、$3/4$（中）、$0$（右）**：$r = 0$，$V^\pi(s_b) = 3/4$，所以 **$V^\pi(s_a) = 3/4$**。

老师口播时有一句说成“state $s_b$ 的 reward 会等于 state $s_b$ 的 reward 加上……”，按上下文应为“**state $s_a$ 的 value 等于 state $s_b$ 的 value 加上……**”，与幻灯片公式 $V^\pi(s_a) = V^\pi(s_b) + r$ 一致。

### 7.4 哪个比较对？

有趣的是，**就算 critic 观察到同样的 training data，用 MC 和 TD 估出来的结果也很可能不一样**。

老师的解释：**其实都对**，因为它们基于不同的假设。在第一个 trajectory 中，$s_a$ 得到 reward 0 后跳到 $s_b$，$s_b$ 也得到 reward 0，这里有两种可能：

1. **$s_a$ 是一个“带賽”的 state**：只要看到 $s_a$ 以后，$s_b$ 就拿不到 reward，$s_a$ 影响了 $s_b$。**MC 的算法会考虑这件事**，所以看到 $s_a$ 以后期望 reward 是 0。
2. **只是巧合**：看到 $s_a$ 以后 $s_b$ 得到 reward 0，并不是 $s_a$ 造成的，而是 $s_b$ 有时候就是会得到 reward 0，纯粹是运气问题；平常 $s_b$ 得到 reward 的期望值是 3/4，与 $s_a$ 完全无关。**按 TD 来算**，$s_a$ 之后会跳到 $s_b$，得到的 reward 应该是 3/4。

**所以不同的方法考虑了不同的假设，最后会得到不同的运算结果。**

---

## 8. 另一种 Critic：状态-动作价值函数 $Q^\pi(s,a)$

![Another Critic：Q^π(s,a) 的两种网络写法](slides/09_another_critic_q_function.webp)

### 8.1 定义

- **State-action value function $Q^\pi(s,a)$**
- **When using actor $\pi$, the cumulated reward expects to be obtained after taking a at state s**（使用 actor $\pi$ 时，在状态 $s$ 采取动作 $a$ 之后，预期能获得的累积奖励。）

对比：之前的 state value function 输入是**一个 state**，计算看到这个 state 以后的 expected accumulated reward；**state-action value function 的输入是一个 state 和 action 的 pair**，意思是**在某一个 state 采取某一个 action，之后都使用 actor $\pi$，得到的累积 reward 的期望值有多大**。

### 8.2 非常需要注意的一点

老师特别强调：**actor $\pi$ 在看到 state $s$ 时采取的 action，不一定是 $a$**。

- Q function 的假设是：**在 state $s$ 强制采取 action $a$**，不管 $\pi$ 会不会采取 $a$；
- **接下来都用 actor $\pi$ 继续玩下去**，得到的 expected reward 才是 $Q(s,a)$；
- **只有在 state $s$ 才强制一定要采取 action $a$**，接下来就进入“自动模式”，让 actor $\pi$ 继续玩下去。

### 8.3 Q function 的两种写法

- **左边写法**：输入 **state 和 action**，输出一个 **scalar**，跟 value function 一样：$s, a \rightarrow Q^\pi \rightarrow Q^\pi(s,a)$，标注 **scalar**。
- **右边写法**（也许是比较常见的写法）：输入一个 state $s$，**输出好几个 value**。假设 action 是 discrete 的，只有 3 个可能：**往左、往右或开火**，那么输出的 3 个 value 分别代表 $a$ 是向左、向右、开火时的 Q value：$s \rightarrow Q^\pi \rightarrow Q^\pi(s, a=\text{left})$、$Q^\pi(s, a=\text{right})$、$Q^\pi(s, a=\text{fire})$。
- 红色标注：**for discrete action only**。**这种写法只有 discrete action 才能使用**；如果 action 无法穷举，**只能用左边的写法，不能用右边的写法**。

---

## 9. Pong 例子：不同状态下各动作的 Q 值

![State-action value function：Pong 四个画面与 Action-Values (Q) 柱状图](slides/10_pong_state_action_value.webp)

老师说这是文献上的结果。关于作业他提到：**作业 4-1 是 Pong 这个游戏**，并更正说**作业 4-2 不是玩这个，是玩打砖块**。如果在作业 4-1 的 Pong 游戏里 estimate Q function，看到的结果可能就像这张图。

图的内容：

- 上方是 **4 个 Pong 画面**，编号 **1、2、3、4**。每个画面顶部的比分都是 **0 : 2**。
- 下方是 **Action-Values (Q)** 柱状图，纵轴刻度为 **1、0.5、0、−0.5、−1**。
- 图例：**NO-OP**（浅蓝）、**UP**（紫色）、**DOWN**（粉红）。老师对应解释为三个 action：**原地不动、向上、向下**。
- 图下方来源：**https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf**

各画面的柱状图读数（按纵轴刻度对齐读取的近似值）：

| 画面 | 球的位置 | NO-OP | UP | DOWN | 含义 |
|---|---|---|---|---|---|
| 1 | 球离己方挡板较远 | 约 0.8 | 约 0.75 | 约 0.8 | 三个动作的 Q 值都是正的，而且差不多 |
| 2 | 球反弹到接近边缘 | 约 −0.9 | 约 0.7 | 约 −0.9 | 只有向上能接到球 |
| 3 | 球很接近己方挡板 | 约 −1.0 | 约 0.8 | 约 −1.0 | 只有向上能接到球 |
| 4 | 球被反弹回去 | 约 1.0 | 约 1.0 | 约 1.0 | 三个动作都差不多 |

老师的讲解：

- **画面 1**：在这个 state，不管采取哪个 action，最后到游戏结束得到的 expected reward **都差不了多少**。因为球在这个地方，就算你向下，接下来其实还来得及救，所以采取哪个 action 差别不大。
- **画面 2**：乒乓球已经反弹到很接近边缘的地方。**这时采取向上，才能得到 positive 的 reward，才接得到球**；如果站在原地不动或向下，接下来都会 miss 掉这个球，**得到的 reward 就会是负的**。
- **画面 3**：球很近了，所以也要向上。
- **画面 4**：球被反弹回去，这时采取哪个 action 又都没有差别了。

老师补充：这是 deep reinforcement learning 最早受到大家重视的一篇 paper 上的图，也就是 **DeepMind 发表在 Nature 上的 paper**，用 **DQN** 玩 Atari 游戏。

---

## 10. Q-learning 的基本循环

![Another Way to use Critic: Q-Learning 循环图](slides/11_q_learning_cycle.webp)

虽然表面上 learn 一个 Q function 只能拿来评估某个 actor $\pi$ 的好坏，**但实际上只要有了这个 Q function，就可以做 reinforcement learning，就可以决定要采取哪一个 action**。

大原则（循环图）：

1. **$\pi$ interacts with the environment**：假设有一个初始 actor $\pi$，**也许一开始很烂，随机的也没关系**。$\pi$ 跟环境互动，collect data。
2. 通过 **TD or MC**，进入 **Learning $Q^\pi(s,a)$**：learn 出 actor $\pi$ 的 Q value，即衡量 $\pi$ 在某个 state 强制采取某个 action、之后用 $\pi$ 会得到的 expected reward。**用 TD 或 MC 都可以。**
3. **Find a new actor $\pi'$ “better” than $\pi$**：learn 出一个 Q function 以后，有一个神奇的地方——**只要知道某个 policy $\pi$ 的 Q function，就保证可以找到一个新的 policy $\pi'$，它一定比原来的 $\pi$ 还要好**。“好”的定义等一下讲。图中蓝色框下方有一个 **?**。
4. **$\pi = \pi'$**：找到更好的 $\pi'$ 后，用 $\pi'$ 取代原来的 $\pi$，再去找它的 Q，再找更好的 policy。**这个循环一直下去，policy 就会越来越好。**

老师在这一页结束后说“讲完这一页我们就下课”，课程中间休息。

---

## 11. “更好”的定义与 $\pi'(s)=\arg\max_a Q^\pi(s,a)$

![Q-Learning：更好的定义、argmax 公式与两条补充说明](slides/12_q_learning_better_policy.webp)

休息后继续讲这一页。

### 11.1 “更好”的定义

幻灯片：

- **Given $Q^\pi(s,a)$, find a new actor $\pi'$ “better” than $\pi$**
- **“Better”: $V^{\pi'}(s) \ge V^\pi(s)$, for all state $s$**

**所谓“好”，是指对所有可能的 state $s$ 而言，同一个 state $s$ 上 $\pi'$ 的 value function 一定大于等于 $\pi$ 的 value function。** 也就是走到同一个 state $s$ 时，如果拿 $\pi$ 继续跟环境互动得到的 reward，一定不大于用 $\pi'$ 互动得到的 reward。**不管在哪一个 state，用 $\pi'$ 做 interaction 得到的 expected reward 都一定比较大（不小于）**，所以 $\pi'$ 是比 $\pi$ 好的 policy。

### 11.2 怎么找 $\pi'$

$$\pi'(s) = \arg\max_a Q^\pi(s,a)$$

- 构想非常简单：如果根据上面这个式子决定 action 的策略叫做 $\pi'$，那么 **$\pi'$ 一定比 $\pi$ 好**，下一页会证明。
- 意思是：已经 learn 出 $\pi$ 的 Q function 后，在某个 state $s$，**把所有可能的 action $a$ 一一代入 Q function，看哪一个 $a$ 能让 Q 值最大，这个 action 就是 $\pi'$ 会采取的 action**。
- 老师再次强调 Q function 的定义：给定 state $s$，policy $\pi$ **不一定**会采取 action $a$；是在 state $s$ **强制**采取 action $a$、之后用 $\pi$ 继续互动得到的 expected reward，才是 Q function。“在 state $s$ 里面，不一定会采取 action $a$。” $\pi'$ 在 state $s$ 采取的 action 与 $\pi$ 采取的 action 不一定一样，而 **$\pi'$ 采取的 action 会让它得到比较大的 reward**。

### 11.3 两条补充

- **$\pi'$ does not have extra parameters. It depends on $Q$**：实际上**根本没有另外一个 policy 叫 $\pi'$**，$\pi'$ 是用 Q function 推出来的，**没有另外一个 network 决定 $\pi'$ 怎么互动**。只要有 Q，就可以找出 $\pi'$。
- **Not suitable for continuous action $a$ (solve it later)**：这里要解一个 **arg max** problem。如果 $a$ 是 discrete 的，比如只有 3 个选项，一个一个代进去看谁的 Q 最大，没有问题；**但如果是 continuous，要解 arg max problem 就会有问题**，这个问题之后才解决。

---

## 12. 证明：$\pi'$ 一定比 $\pi$ 好

![Q-Learning 证明页（完整）](slides/13_q_learning_proof.webp)

老师先说明：下一页要证明**为什么用 Q function 决定出来的 $\pi'$ 一定比 $\pi$ 好**。**如果觉得没办法 follow，也没关系，只要记得这个结果。**

要证明的是：$\pi'$ 由 $Q^\pi$ 决定，**对所有 state $s$，$V^{\pi'}(s) \ge V^\pi(s)$**。

### 12.1 第一步：只改第一步

板书（左上）：$\pi'(s) = \arg\max_a Q^\pi(s,a)$；（右上）$V^{\pi'}(s) \ge V^\pi(s)$, for all state $s$。

$$V^\pi(s) = Q^\pi(s, \pi(s))$$

- 在 state $s$ follow actor $\pi$，它会采取的 action 是 $\pi(s)$，这时算出的 $Q^\pi$ 等于 $V^\pi$。
- 之前说一般而言 $Q^\pi$ 不见得等于 $V^\pi$，是因为那个 action 不见得是 $\pi(s)$；**如果这个 action 就是 $\pi(s)$，$Q^\pi$ 就等于 $V^\pi$**。

$$\le \max_a Q^\pi(s,a) = Q^\pi(s, \pi'(s))$$

- $Q^\pi(s, \pi(s))$ 一定小于等于所有 action 中让 $Q^\pi(s,a)$ 最大的那个值。
- 而让 Q 最大的 action 就是 $\pi'(s)$ 输出的 action，所以可以写成 $Q^\pi(s, \pi'(s))$。

$$V^\pi(s) \le Q^\pi(s, \pi'(s))$$

直觉解释：在某个 state，如果按照 policy $\pi$ 一直做下去，得到的 reward 一定小于等于——**在当前 state $s$ 故意不按 $\pi$ 的指示，而按 $\pi'$ 的方向走一步，之后再按 $\pi$ 走**——所得到的 reward。**只有第一步按照 $\pi'$**，虽然只有一步之差，得到的 reward 也一定不小于完全 follow $\pi$ 得到的 reward。

### 12.2 第二步：把“一步”推广到“每一步”

接下来要证的是 **$Q^\pi(s, \pi'(s)) \le V^{\pi'}(s)$**：只有一步不同会得到比较大的 reward，那么**如果每一步都 follow $\pi'$ 而不是 $\pi$，得到的 reward 一定更大**。直觉上是这样，数学式写出来比较繁琐，但也不难。

$$= E[r_{t+1} + V^\pi(s_{t+1}) \mid s_t = s,\ a_t = \pi'(s_t)]$$

- $Q^\pi(s, \pi'(s))$ 的意思是：在 state $s_t$ 采取 action $a_t$，得到 reward $r_{t+1}$，跳到 $s_{t+1}$，再加上 $s_{t+1}$ 按 actor $\pi$ 估出的 value。
- 老师插话：**“这边有一个地方我写得不太好，应该写成 $r_t$，跟我之前的 notation 比较一致，但这里写成了 $r_{t+1}$。”** 两种写法都可以，文献上有人写 $r_{t+1}$，有人写 $r_t$，意思一样。
- **要取期望值**，因为在同样的 state 采取同样的 action，得到的 reward 和跳到的 state 不见得一样。

$$\le E[r_{t+1} + Q^\pi(s_{t+1}, \pi'(s_{t+1})) \mid s_t = s,\ a_t = \pi'(s_t)]$$

- 因为前面已经证明 $V^\pi(s) \le Q^\pi(s, \pi'(s))$，所以 $V^\pi(s_{t+1}) \le Q^\pi(s_{t+1}, \pi'(s_{t+1}))$。一直 follow $\pi$，与某一步 follow $\pi'$、之后都 follow $\pi$ 相比，后者得到的 reward 比较大（不小于）。

$$= E[r_{t+1} + r_{t+2} + V^\pi(s_{t+2}) \mid \cdots]$$

- $Q^\pi(s_{t+1}, \pi'(s_{t+1}))$ 又可以写成 $r_{t+2}$ 加上 $s_{t+2}$ 的 value（老师口播时说成 “$r_{t+2}$ + $s_{t+2}$ 的 value”）。

$$\le E[r_{t+1} + r_{t+2} + Q^\pi(s_{t+2}, \pi'(s_{t+2})) \mid \cdots]\ \cdots\ \le V^{\pi'}(s)$$

- 再把 $V^\pi \le Q^\pi(s, \pi'(s))$ 代进去，**一直算到 episode 结束**，就得到 $V^\pi(s) \le V^{\pi'}(s)$。

### 12.3 结论

**只要能 estimate 某一个 policy 的 Q function，就一定能找到另一个 policy $\pi'$，它一定比原来的 policy 更好。**

---

## 13. Tip 1：Target Network

![Target Network：左边 Q 更新，右边 target network 固定](slides/14_target_network.webp)

老师开始讲 Q-learning 中 **typically 一定会用到的 tips**，第一个是 **target network**。

### 13.1 用 TD 学 Q function

右上角方框：序列 **$\cdots s_t, a_t, r_t, s_{t+1} \cdots$**，以及

$$Q^\pi(s_t, a_t) = r_t + Q^\pi(s_{t+1}, \pi(s_{t+1}))$$

learn Q function 时也会用到 TD 的概念：收集到一笔 data，在 $s_t$ 采取 $a_t$，得到 $r_t$，跳到 $s_{t+1}$。根据 Q function，$Q^\pi(s_t, a_t)$ 与 $Q^\pi(s_{t+1}, \pi(s_{t+1}))$ 之间**差了一项 $r_t$**。所以希望 Q function 输入 $s_t, a_t$ 得到的值，与输入 $s_{t+1}, \pi(s_{t+1})$ 得到的值之间差一个 $r_t$。

### 13.2 问题：target 会动

- 图中左边：$s_t, a_t \rightarrow Q^\pi \rightarrow Q^\pi(s_t, a_t)$；右边：$s_{t+1}, \pi(s_{t+1}) \rightarrow Q^\pi \rightarrow r_t + Q^\pi(s_{t+1}, \pi(s_{t+1}))$，中间用双向箭头连接。
- 实际上这样的 function **并不好 learn**。如果把它看成 regression problem，左边是 network 的 output，右边是 target，**你会发现 target 是会动的**。
- 当然这样 implement 也没有问题：做 backpropagation 时，因为是同一个 model，两边的参数都会被 update，**两个 update 的结果会加在一起**。
- **但 training 会变得不太稳定**：要 fit 的 target 一直在变，这种 target 一直在变的 training 不太好 train。

### 13.3 做法：固定 target network

- 把其中一个 Q，**通常选右边这个 Q，固定住**：training 时不 update 它的参数，**只 update 左边这个 Q 的参数**。
- 右边这个 Q 叫做 **Target Network**，因为它**负责产生 target**。图中右边标注 **Target Network** 和 **fixed**。
- 因为 target network 固定，target 即 $r_t + Q^\pi(s_{t+1}, \pi(s_{t+1}))$ 也是固定的，图中标注 **fixed value**。
- 只调左边 network 的参数，这就变成一个 **regression** problem（图中标注 **regression**）：希望 model 的 output 与目标越接近越好，**minimize mean square error**，也就是 **minimize 它们的 L2 distance**。

### 13.4 定期同步

- 实作上，把左边的 Q **update 好几次以后**，再用 update 过的 Q 把 target network 替换掉。
- **两者不要一起动，一起动的话结果很容易坏掉。**
- 一开始这两个 network 是一样的；training 时把右边 fix 住，做 gradient descent 时只调左边。**可能 update 100 次以后**，才把左边的参数复制到右边盖过去。
- 盖过去以后，target 的 value 就变了。就像本来在做一个 regression problem，把 loss 压下去以后，把参数 copy 过去，target 就变掉了，接下来要重新再 train。图中蓝色箭头从左边指向右边，标注 **After updating N times**。

### 13.5 loss 不会变成 0

老师说明这个 loss **其实不会变成 0**：

- 首先两边的 **input 不一样**：同样的 function，左边输入是 $s_t$ 和 $a_t$，右边输入是 $s_{t+1}$ 和在 $s_{t+1}$ 会采取的 action $\pi(s_{t+1})$。input 不一样，output 也不一样。
- 再加上 $r_t$，两边的值就更不一样。
- 但训练的目标是**把这两项的值拉近**。

---

## 14. Tip 2：Exploration（$\varepsilon$-greedy 与 Boltzmann Exploration）

![Exploration：a1/a2/a3 的 Q 值示意、Epsilon Greedy 与 Boltzmann Exploration](slides/15_exploration.webp)

### 14.1 Q function 的 policy 是确定性的

- 使用 Q function 时，**policy 完全 depend on Q function**：给定某个 state，穷举所有 $a$，看哪个 $a$ 让 Q value 最大，就采取哪个 action。幻灯片：**The policy is based on Q-function**，$a = \arg\max_a Q(s,a)$。
- 这与 **policy gradient** 不一样：policy gradient 的 output 是 **stochastic** 的，输出一个 action 的 distribution，再根据 distribution sample，所以每次采取的 action 有随机性。

### 14.2 总是采取固定动作的问题

如果采取的 action 总是固定的，**这不是一个好的收集 data 的方式**（幻灯片黄色框：**This is not a good way for data collection.**）。

- 要估测在某个 state 采取某个 action 的 Q value，**一定要在那个 state 采取过那个 action**，否则估不出它的 value。
- 如果 Q function 是一个 **table**，没看过的 state-action pair 就估不出值；**如果 Q function 是 deep network，这个问题可能没那么严重，但也会有同样的问题**。
- 老师补充：树上的三个分支“我这边应该写 $a_1, a_2, a_3$，但我忘了加”。

树状图逐步展示：

1. 初始时，在 state $s$ 可以采取 $a_1, a_2, a_3$，都没采取过，估出的 Q value 可能都一样，是初始值，例如 **$Q(s,a) = 0$**。
2. 后来在 state $s$ sample 过 $a_2$，得到 **positive 的 reward**，于是 $Q(s, a_2)$ 变得比其他 action 好。
3. 最终状态如图：**$a_1$：$Q(s,a) = 0$，Never explore**；**$a_2$：$Q(s,a) = 1$，Always sampled**；**$a_3$：$Q(s,a) = 0$，Never explore**。因为采取 action 时总选 Q 最大的，**之后永远只会 sample 到 $a_2$**，其他 action 再也不会被做。

**餐厅比喻**：进餐厅时菜单上很难选；点了某样东西，比如**椒麻鸡**，觉得还可以，之后每次去都点椒麻鸡，再也不点别的，就不知道别的东西是不是比椒麻鸡好吃。没有好的 exploration，training 时就会遇到这种问题。

**slither.io 例子**：用 Q-learning 玩 slither.io，蛇在环境里走来走去，吃到星星就加分。假设游戏一开始它往上走，吃到星星得到分数，知道往上走是 positive，**之后就再也不采取往上以外的 action**，结果每次游戏一开始就往上冲，然后死掉。

所以需要 exploration 机制：让 machine 知道，虽然根据之前 sample 的结果 $a_2$ 好像不错，**但至少偶尔也试一下 $a_1$ 和 $a_3$，搞不好它们更好**。

### 14.3 Epsilon Greedy

$$
a = \begin{cases} \arg\max_a Q(s,a), & \text{with probability } 1-\varepsilon \\ \text{random}, & \text{otherwise} \end{cases}
$$

- 有 **$1-\varepsilon$** 的概率完全按照 Q function 决定 action，通常 $\varepsilon$ 设一个很小的值，**$1-\varepsilon$ 可能是 90%**，也就是 **90% 的概率按 Q function，10% 的概率随机**。
- 灰色标注：**$\varepsilon$ would decay during learning**。实作上 **$\varepsilon$ 通常随时间递减**：最开始还不知道哪个 action 比较好，所以花比较大力气做 exploration；随着 training 次数增多，已经比较确定哪个 Q 比较好，就减小 $\varepsilon$，主要根据 Q function 决定 action，比较少做 random。

### 14.4 Boltzmann Exploration

$$P(a \mid s) = \frac{\exp(Q(s,a))}{\sum_a \exp(Q(s,a))}$$

- 这个方法**比较像 policy gradient**：policy gradient 中 network 输出 action space 上的 probability distribution，再据此 sample。
- 也可以根据 Q value 定一个 probability distribution：**某个 action 的 Q value 越大，代表它越好，采取它的概率就越高**；但 Q value 小不代表不能试试看，所以有时也要试试 Q value 比较差的 action。
- **Q value 有正有负**，要变成概率，就**先取 exponential，再做 normalize**，把 normalize 后的概率作为决定 action 时 sample 的概率。

### 14.5 学生提问

**学生问：“Q 一开始吗？”**（意思是一开始 Q 的值是怎样的）

老师回答：

- 实作上 Q 是一个 network，很难知道一开始 network 的 output 长什么样。
- 但可以猜测：一开始没有任何 training data，参数是随机的，那么给定某个 state $s$，**不同 $a$ 的输出值可能差不多**，所以一开始 $Q(s,a)$ 应该倾向于 **uniform**，算出的 probability distribution 可能比较 uniform。
- 另外，**如果值通通都是 1，通通都是 2，或通通都是 100，用这个式子算出来的结果都是一样的**，因为各个动作的 Q 值相等时，softmax 给出的就是均匀分布。

---

## 15. Tip 3：Replay Buffer 与 Off-policy

![Replay Buffer：Buffer 中的 exp，Sample a batch，Off-policy](slides/16_replay_buffer.webp)

### 15.1 做法

第三个 tip 叫 **replay buffer**：

- 某个 policy $\pi$ 去跟环境互动、收集 data，**把所有 data 放到一个 buffer 里面**。图中箭头标注 **Put the experience into buffer.**，Buffer 里排着若干条 **exp**。
- 老师举例：**buffer 设 5 万，可以存 5 万笔资料**。
- **每一笔资料**记录：之前在某个 state $s_t$，采取某个 action $a_t$，得到 reward $r_t$，跳到 state $s_{t+1}$。图中标出 **$s_t, a_t, r_t, s_{t+1}$**。
- 用 $\pi$ 跟环境互动很多次，把收集到的资料都放进 replay buffer。

### 15.2 buffer 里的经验来自不同的 policy

- **replay buffer 里的 experience 可能来自不同的 policy**。每次拿 $\pi$ 跟环境互动，**可能只互动 10,000 次**，然后就更新 $\pi$；但 buffer 可以放 **5 万笔**资料，所以这 5 万笔可能来自不同的 policy。
- **buffer 只有在装满的时候才会把旧资料丢掉。**

### 15.3 如何训练

有了 buffer 以后，iterative 地 train Q function。每一次 iteration：

1. **Sample a batch**：从 buffer 里随机挑一个 batch，跟一般 network training 从 training data set 挑 batch 一样，里面有一批 experiences。
2. **Update Q-function**：根据这批 experiences update Q function，和前面讲的 TD learning 需要 target network 一样。

### 15.4 Off-policy

老师请大家稍微想一下：**这么做会变成一个 off-policy 的做法**（图右下蓝色标注 **Off-policy**）。因为本来 Q 是要观察 $\pi$ 的 value，但 replay buffer 里的 experiences **不是全部来自 $\pi$**，有些是过去其他 $\pi$ 留下来的 experience。不会拿某一个 $\pi$ 把整个 buffer 装满再去测 Q function；这个 $\pi$ 只是 sample 一些 data 塞进 buffer，然后让 Q 去 train，所以 Q sample 时会 sample 到过去的资料。

### 15.5 两个好处

1. **提高样本利用率**：做 reinforcement learning 时，**最花时间的 step 往往是跟环境互动**，train network 反而比较快，因为用 GPU train 很快。用 replay buffer 可以减少与环境互动的次数，因为 training 的 experience 不需要全部来自某一个 policy，**过去 policy 的 experience 可以放在 buffer 里被使用很多次、反复再利用**，这样 experience 的利用比较 efficient。
2. **batch 更 diverse**：train network 时希望一个 batch 里的 data 越 diverse 越好；**如果 batch 里的 data 都是同样性质的，train 下去容易坏掉**，performance 会比较差。如果 buffer 里的 experience 来自不同的 policy，sample 到的一个 batch 会比较 diverse。

### 15.6 混入不是 $\pi$ 的 experience 有没有关系？

学生可能会问：明明要观察的是 $\pi$ 的 value，里面混杂了一些不是 $\pi$ 的 experience，到底有没有关系？

- 一个简单的解释是：这些不同的 $\pi$ 也许没差那么多，所以没关系。
- 但老师说，仔细想，**这件事其实没有关系，而且并不是因为过去的 $\pi$ 跟现在的 $\pi$ 很像；就算过去的 $\pi$ 没有很像，也没有关系**。
- **老师把“为什么”留给大家回去想。** 他给出主要原因：**我们并不是去 sample 一个 trajectory，只 sample 了一笔 experience**，所以与是不是 off-policy 没有关系。**就算是 off-policy，就算这些 experience 不是来自 $\pi$，也可以拿这些 experience 来估测 $Q^\pi(s,a)$。**
- 这件事有点难解释，但记住：**replay buffer 这招在理论上也是没有问题的。**

---

## 16. Typical Q-Learning Algorithm

![Typical Q-Learning Algorithm](slides/17_typical_q_learning_algorithm.webp)

幻灯片原文：

```text
Typical Q-Learning Algorithm

• Initialize Q-function Q, target Q-function Q̂ = Q
• In each episode
  • For each time step t
    • Given state s_t, take action a_t based on Q (epsilon greedy)
    • Obtain reward r_t, and reach new state s_{t+1}
    • Store (s_t, a_t, r_t, s_{t+1}) into butter
    • Sample (s_i, a_i, r_i, s_{i+1}) from butter (usually a batch)
    • Target y = r_i + max_a Q̂(s_{i+1}, a)
    • Update the parameters of Q to make Q(s_i, a_i) close to y (regression)
    • Every C steps reset Q̂ = Q
```

（幻灯片中 **butter** 是 **buffer** 的拼写错误，见勘误。）

老师逐步讲解：

1. **初始化**：需要 target network，所以一开始 **initialize 2 个 network，一个是 $Q$，一个是 $\hat Q$**，并且 **$\hat Q = Q$**，一开始 target Q-network 与原来的 Q network 一样。
2. **每个 episode**：拿 agent（actor）去跟环境互动。
3. **每个 time step $t$**：
   - 得到 state $s_t$（一个游戏画面），采取 action $a_t$。**根据现在的 Q-function 决定，但记得要有 exploration 机制**，例如 Boltzmann exploration 或 $\varepsilon$-greedy。
   - 得到 reward $r_t$，跳到 state $s_{t+1}$，于是收集到一笔 data $(s_t, a_t, r_t, s_{t+1})$。
   - **把这笔 data 塞进 buffer**；如果 buffer 满了，就把一些旧资料丢掉。
   - **从 buffer 里 sample data**，sample 到的是 $(s_i, a_i, r_i, s_{i+1})$。**这笔 data 跟刚放进去的不见得是同一笔**：塞进 buffer 后再从 buffer 抽 data，抽出来的可能是旧的资料。
   - 老师说明 notation：这里**其实 sample 出来的不是一笔 data，而是一个 batch 的 data**，一批 experiences。
   - **计算 target**：target 要用 target network $\hat Q$ 来算。
     $$y = r_i + \max_a \hat Q(s_{i+1}, a)$$
     其中 $a$ 是让 $\hat Q$ 值最大的那个 action，因为在 state $s_{i+1}$ 会采取的 action 就是让 Q value 最大的那个。
   - **更新 $Q$**：当作 regression problem，希望 $Q(s_i, a_i)$ 与 target $y$ 越接近越好。
   - **每 $C$ 步 reset $\hat Q = Q$**：当 update 了某个数目的次数，例如老师说“**你就设一个 100，$C = 100$**”，就把 $\hat Q$ 设成 $Q$。

---

## 17. 工程经验

1. **Critic 必须绑定 actor。** 同一个 state 在不同 policy 下的价值可能完全不同（正常玩家 vs. 站着不动被射死的弱玩家；以前的阿光 vs. 变强的阿光）。实现或分析 value 网络时，要明确它评估的是哪个 policy 产生的回报。
2. **状态空间很大时用网络近似价值函数。** Atari 的 state 是 image，无法穷举；用 network 表示 $V$ 或 $Q$，没见过的 state 也能估出 value。
3. **MC 需要完整 episode，TD 只需要一步转移。** episode 很长时，MC 要等到结束才能更新，收集资料慢；TD 用 $(s_t, a_t, r_t, s_{t+1})$ 就能更新。
4. **MC 方差大，TD 方差小但依赖估计值的准确性。** $G_a$ 是多步 reward 之和，方差大；TD 只用单步 $r$，方差小，但 bootstrap 用的 $V(s_{t+1})$ 不准时结果也会不准。实践中 TD 更常用。
5. **同样的数据，MC 和 TD 可能给出不同估计。** Sutton 例子中 $V(s_a)$ 用 MC 得 0，用 TD 得 3/4；两者对应不同假设，调试价值估计时不要以为只有一个“正确答案”。
6. **Q 网络的两种输出形式**：输入 $(s,a)$ 输出一个 scalar，适用于任意动作空间；输入 $s$ 输出每个离散动作的 Q 值，**只适用于 discrete action**。DQN 玩 Atari 用的是后者。
7. **Q-learning 的策略改进不需要额外的 policy 网络。** $\pi'(s)=\arg\max_a Q^\pi(s,a)$ 直接由 Q 推出，$\pi'$ 没有额外参数；但 arg max 在连续动作上很难解，需要另外的方法。
8. **用 target network 稳定训练。** 如果 TD target 和输出由同一个网络计算，target 会随参数更新而移动，训练不稳定。固定右边的 target network，只更新左边；每隔 $N$ 次（例如 100 次，算法页写作每 $C$ 步）把左边参数复制到 target。**两个网络不要一起动，否则结果容易坏掉。**
9. **TD 回归的 loss 不会降到 0。** 两边输入不同（$(s_t,a_t)$ 与 $(s_{t+1},\pi(s_{t+1}))$），还加了 $r_t$，所以 loss 不为 0 是正常的。
10. **确定性的 arg max 策略不利于收集数据。** 一旦某个动作偶然得到正 reward，就会一直被选中，其他动作永远不被探索（椒麻鸡、slither.io 一直往上冲）。
11. **$\varepsilon$-greedy**：以 $1-\varepsilon$（例如 90%）概率选 arg max，否则随机；$\varepsilon$ 随训练递减，前期多探索、后期多利用。
12. **Boltzmann Exploration**：对 Q 值做 softmax 得到动作概率，$P(a\mid s)=\exp(Q(s,a))/\sum_a\exp(Q(s,a))$。随机初始化且没有数据时，各动作 Q 值相近，初始分布接近均匀。
13. **Replay buffer**：存储 $(s_t,a_t,r_t,s_{t+1})$，容量例如 5 万；一个 policy 可能只互动 10,000 次就更新，所以 buffer 混合了多个 policy 的经验；满了才丢弃旧数据；每次迭代随机 sample 一个 batch 更新 Q。
14. **Replay buffer 的收益**：环境交互通常比 GPU 训练慢，旧经验可重复利用，提高 sample efficiency；不同 policy 的经验混合后 batch 更 diverse，避免 batch 内数据性质单一导致训练变差。
15. **从 buffer sample 的数据不一定是刚存入的那一笔**，而且实际 sample 的是一个 batch，不是单笔。
16. **计算 target 时用 target network**：算法页写作 $y = r_i + \max_a \hat Q(s_{i+1}, a)$，即在下一个状态对所有动作取 target 网络输出的最大值。

---

## 18. 数字核对与口播勘误

| 位置 | 屏幕内容 | 说明 |
|---|---|---|
| 漫画页 | “要是大馬步飛有100手的話，小馬步飛就只有99手。” | 漫画中印出 **100** 和 **99**。 |
| Sutton 例子 | 8 episodes；$V^\pi(s_b) = 3/4$；$V^\pi(s_a)=?$ 0? 3/4?；MC：$V^\pi(s_a)=0$；TD：$V^\pi(s_a)=V^\pi(s_b)+r$，手写 3/4、3/4、0 | $s_b$ 出现在全部 8 场，6 场 reward 1，2 场 reward 0。 |
| Pong 图 | 四个画面顶部比分均为 **0 : 2**；纵轴刻度 1、0.5、0、−0.5、−1 | 画面编号 1–4。正文按刻度读取近似高度。 |
| Pong 图来源 | https://web.stanford.edu/class/psych209/Readings/MnihEtAlHassibis15NatureControlDeepRL.pdf | 屏幕原文照录。 |
| Target Network | “After updating N times” | 老师口播举例“update 100 次”。 |
| Exploration | $a_1$：$Q(s,a)=0$；$a_2$：$Q(s,a)=1$；$a_3$：$Q(s,a)=0$ | 初始三者都是 0。 |
| $\varepsilon$-greedy | $1-\varepsilon$ | 老师举例 $1-\varepsilon$ 可能是 90%，即 10% 随机。 |
| Replay Buffer | 图中只有 exp 条目 | 老师口播 buffer 容量 **5 万**，一个 policy 互动约 **10,000** 次后更新。 |
| 算法页 | Every C steps reset $\hat Q = Q$ | 老师举例 **$C = 100$**。 |
| 算法页 | “Store … into butter”、“Sample … from butter” | 幻灯片把 **buffer** 误拼为 **butter**，应为 buffer。 |
| 证明页 | reward 写作 $r_{t+1}$、$r_{t+2}$ | 老师自己指出与之前的 $r_t$ 记号不一致，两种写法在文献中都有。 |
| 约 14:17 口播 | “state $s_b$ 的 reward 会等于 state $s_b$ 的 reward 加上……” | 按上下文和公式应为“$s_a$ 的 value 等于 $s_b$ 的 value 加上从 $s_a$ 到 $s_b$ 的 reward”。 |
| 约 18:33 口播 | 作业编号 | 老师先说作业 4-1，随后更正：作业 4-2 玩的是打砖块，作业 4-1 才是 Pong。 |
| 约 30:04 口播 | “$r_{t+2}$ + $s_{t+2}$ 的 value” | 应为 $r_{t+2}$ 加上 $s_{t+2}$ 的 **value**，即 $V^\pi(s_{t+2})$。 |
| TD 页底部 | “Some applications have very long episodes, so that delaying all learning until an episode's end is …” | 句尾被右下角水印遮住。 |
