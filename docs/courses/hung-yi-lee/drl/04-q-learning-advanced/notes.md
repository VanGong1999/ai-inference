# DRL Lecture 4: Q-learning (Advanced Tips)

- 课程：李宏毅 深度强化学习（Deep Reinforcement Learning）
- 视频：https://www.youtube.com/watch?v=2-zGCx4iv_k
- 播放列表：https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_
- 时长：约 38 分 30 秒
- 语言：中文口播，英文幻灯片
- 字幕来源：YouTube 自动生成的繁体中文字幕，正文已转写为简体中文；专有名词、公式和数字以屏幕画面为准。
- 画面说明：源视频为 640×480（4:3）。截图保留完整画面，等比放大到 1440×1080 后居中放到 1920×1080，左右各留黑边，没有裁切。

## 本集在讲什么

上一集介绍了典型的 Q-learning / DQN 算法。本集是 Q-learning 的进阶技巧，老师开头说作业会要求实现其中某一个 tip，可以边听边挑一个自己觉得最简单的。

本集依次讲：

1. **Double DQN**：解决 Q value 被高估的问题。
2. **Dueling DQN**：只改网络结构，把 Q 拆成状态价值 V 和优势 A。
3. **Prioritized Replay**：按 TD error 给经验加权采样。
4. **Multi-step**：在 Monte Carlo 与 TD 之间折中。
5. **Noisy Net**：在参数上加噪声，做有系统的探索。
6. **Distributional Q-function**：不只学期望，而是学回报的分布。
7. **Rainbow**：把上述方法合在一起，并做消融。

## 0. 回顾：Typical Q-Learning Algorithm

![Typical Q-Learning Algorithm](slides/01_typical_q_learning_algorithm.webp)

屏幕上的算法如下（幻灯片把 buffer 拼成了 butter，正文按 buffer 理解）：

- Initialize Q-function \(Q\)，target Q-function \(\hat{Q} = Q\)
- In each episode
  - For each time step \(t\)
    - Given state \(s_t\)，take action \(a_t\) based on \(Q\)（epsilon greedy）
    - Obtain reward \(r_t\)，and reach new state \(s_{t+1}\)
    - Store \((s_t, a_t, r_t, s_{t+1})\) into buffer
    - Sample \((s_i, a_i, r_i, s_{i+1})\) from buffer (usually a batch)
    - Target \(y = r_i + \max_a \hat{Q}(s_{i+1}, a)\)
    - Update the parameters of \(Q\) to make \(Q(s_i, a_i)\) close to \(y\) (regression)
    - Every \(C\) steps reset \(\hat{Q} = Q\)

本集的几个 tip，分别改动其中不同的部分：**target 的算法**（Double DQN、Multi-step）、**网络结构**（Dueling DQN、Distributional）、**采样方式**（Prioritized Replay）、**探索方式**（Noisy Net）。

![Outline](slides/02_outline_tips.webp)

课程大纲有三块：Introduction of Q-Learning、**Tips of Q-Learning**（红框标出，本集内容）、Q-Learning for Continuous Actions。

## 1. Double DQN

### 1.1 Q value 往往被高估

![Double DQN：四个游戏上的估测与真实值](slides/03_double_dqn_overestimation_curves.webp)

为什么要有 Double DQN？因为**在实作上，Q value 往往是被高估的**。这几张图来自 Double DQN 的原始论文，用来显示这一点。

- 四个游戏：**Alien、Space Invaders、Time Pilot、Zaxxon**。
- 横轴：**Training steps (in millions)**，刻度 0、50、100、150、200。
- 纵轴：**Value estimates**。
- 图例：**DQN estimate**（橙色锯齿）、**Double DQN estimate**（蓝色锯齿）、**Double DQN true value**（蓝色水平线）、**DQN true value**（橙色水平线）。

老师的读图过程：

- 橙色锯齿线是 **DQN 的 Q function 对不同 state 估出来的平均 Q value**：sample 很多不同的 state，算它们的 Q value 再平均。它在训练中会变，但总体上不断上升。原因是 **Q function 依赖于 policy**：训练中 policy 越来越强，同一个 state 能得到的 expected reward 越来越大。
- 真实值怎么算：拿这个 policy 真的去玩游戏，**玩很多次（口播说“玩个 1 百万次”）**，统计在某个 state 采取某个 action 之后得到的 accumulated reward 总和。
- 结果是：**估测出来的值远比实际的值大，而且每个游戏都是这样，都大很多。**

各图纵轴刻度与大致位置（按坐标轴对齐读取）：

| 游戏 | 纵轴刻度 | DQN estimate | DQN true value | Double DQN estimate | Double DQN true value |
|---|---|---|---|---|---|
| Alien | 10、15、20 | 早期冲到约 20，之后回落到约 14～15 | 略低于 10，约 8.5 | 稳定在 10 附近略高，约 10.5 | 正好在 10 的刻度线上 |
| Space Invaders | 4、6、8 | 持续上升，末期接近 9 | 略高于 4，约 4.8 | 约 5.5～6 | 与 DQN true value 几乎重合，约 4.9 |
| Time Pilot | 1.0、1.5、2.0、2.5 | 在约 2.0～2.4 之间抖动 | 略低于 1.0，约 0.9 | 从低处逐渐升到约 1.3 | 约 1.3 |
| Zaxxon | 0、2、4、6、8 | 升到约 7～8 | 略高于 0，约 0.7 | 前期接近 0，约 100 百万步后上升，末期约 3 | 约 1.2 |

Double DQN 想做的，就是**让估测的值和实际的值比较接近**。老师先看结果再讲方法：蓝色锯齿线是 **Double DQN 的 Q network 估测出来的 Q value**，它和对应的真实值比较接近。

另一个观察点：**不要看 network 估出来的值**，那没有太大参考价值；看**真正的 accumulated reward**。在这些 case 里，**用 Double DQN 得到的真正 accumulated reward 比原来的 DQN 高**（口播说“在这 3 个 case”），代表 **Double DQN 学出来的 policy 更强**。一般 DQN 的 Q network 是在**虚张声势**：高估了自己会得到的 reward，实际得到的 reward 反而比较低。从图上也能看到，在 Alien、Time Pilot、Zaxxon 上，蓝色的 Double DQN true value 水平线都高于橙色的 DQN true value 水平线。

### 1.2 为什么 Q value 总是被高估

![高估的 action 会被 max 选中](slides/04_double_dqn_overestimated_action_selected.webp)

训练时要让左边的 \(Q(s_t, a_t)\) 和右边的 target

\[
r_t + \max_a Q(s_{t+1}, a)
\]

越接近越好。**target 很容易一不小心就被设得太高**，原因是算 target 时要**看哪一个 a 的 Q value 最大，把它加上去**。

动画逐步展开：

1. 先出现两组柱状图，纵轴是 \(Q(s_{t+1}, a)\)，每组 4 个 action，蓝柱高度差不多。
2. 出现文字：**Tend to select the action that is over-estimated**。
3. 柱子上出现绿色部分，**绿色代表被高估的量**。
4. 左边一组：第 1 个 action 被高估（顶部多了一截绿色），于是 max 选它，上方出现红色对勾。
5. 右边一组：第 4 个 action 被高估，于是 max 选第 4 个，上方也有红色对勾。

老师的解释：本来 4 个 action 的真实值差不多，但 network 的估计有误差。**总是会选那个 Q value 被高估的 action 当作 max 的结果，再加 \(r_t\) 当作 target**。所以 **target 总是太大**。这就是一种最大化偏差（maximization bias）：对带噪声的估计取 max，结果偏向正误差。

### 1.3 Double DQN 的做法

![Double DQN：两个函数 Q 和 Q′](slides/05_double_dqn_two_functions.webp)

**Double DQN 里，选 action 的 Q function 和算 value 的 Q function 不是同一个。**

原来的 DQN：

\[
Q(s_t, a_t) \leftrightarrow r_t + \max_a Q(s_{t+1}, a)
\]

Double DQN（two functions \(Q\) and \(Q'\)）：

\[
Q(s_t, a_t) \leftrightarrow r_t + Q'\left(s_{t+1}, \arg\max_a Q(s_{t+1}, a)\right)
\]

也就是：**第一个 Q network 决定哪一个 action 的 Q value 最大；决定 action 之后，这个 action 的 Q value 改由 \(Q'\) 来算。**

为什么这样能避免 over-estimate：

- 屏幕文字：**If Q over-estimate a, so it is selected. Q′ would give it proper value.** 如果第一个 Q 高估了它选出来的 action a，只要第二个 \(Q'\) 没有高估这个 a，算出来的仍是正常的值。
- 屏幕文字：**How about Q′ overestimate? The action will not be selected by Q.** 反过来，如果 \(Q'\) 高估了某个 action，只要前面的 Q 不选它，就没有影响。

老师的类比：**这和行政与立法分立的概念一样。** Q 只能**提案**，负责选 a，不能执行；**\(Q'\) 负责执行**，负责算出 Q value。前面的 Q 即使提出了不好的提案（选了被高估的 a），只要后面的 \(Q'\) 不高估它就好；\(Q'\) 即使会高估某个 a，只要前面的 Q 不提案那个 a，结果也不会被高估。

屏幕上 \(Q'\) 旁边标着 **Target Network**。哪来两个 network？**实作上本来就有两个 Q network**：一个是真正在 update 参数的 Q，另一个是 target Q network。所以实作方法是：

- 用**真正会 update 参数的 Q network 去选 action**；
- 用**固定不动的 target network 去算 value**。

原来 DQN 在找最大的 a 时，是用 target network 同时选 a 并给出它的值；现在**选 a 改用会 update 的 Q network**。**Double DQN 相对于原来 DQN 的改动最少，几乎不增加运算量，连新的 network 都不用，改一行代码就可以。** 老师说：**如果只选一个 tip，正常人都 implement Double DQN。**

论文：

- Hado V. Hasselt, “Double Q-learning”, NIPS 2010
- Hado van Hasselt, Arthur Guez, David Silver, “Deep Reinforcement Learning with Double Q-learning”, AAAI 2016

## 2. Dueling DQN

### 2.1 只改网络结构

![Dueling DQN 架构](slides/06_dueling_dqn_architecture.webp)

Dueling DQN 也很好做。老师强调：**如果觉得跟不上，只要记住一件事：Dueling DQN 唯一做的事情是改 network 的架构，其他算法都不要动。** 屏幕蓝字：**Only change the network structure**。

- 上面是原来的 DQN：input state \(s\)，经过卷积层，**直接 output \(Q(s, a)\)**。
- 下面是 Dueling DQN：特征分成**两条 path**：
  - 一条算出一个 **scalar**，叫 \(V(s)\)，因为它和 input \(s\) 有关；
  - 另一条 output 一个 **vector**，叫 \(A(s, a)\)，**每一个 action 都有一个 value**；
  - 两者加起来得到 \(Q(s, a) = A(s, a) + V(s)\)。

论文：Ziyu Wang, Tom Schaul, Matteo Hessel, Hado van Hasselt, Marc Lanctot, Nando de Freitas, “Dueling Network Architectures for Deep Reinforcement Learning”, arXiv preprint, 2015。

### 2.2 用表格理解 Q = V + A

字幕在这里写“以下为白板解说”，实际画面是一张表格幻灯片，不是实体白板。

![Q、V、A 表格](slides/07_dueling_q_v_a_tables.webp)

假设原来的 \(Q(s, a)\) 是一个 table。实际上 state 不是 discrete 的，**为了说明方便，假设只有 4 个不同的 state、3 个不同的 action**。列是 state，行是 action。

\(Q(s, a)\)：

| | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| a1 | 3 | 3 | 3 | 1 |
| a2 | 1 | -1 | 6 | 1 |
| a3 | 2 | -2 | 3 | 1 |

\(V(s)\)：

| s1 | s2 | s3 | s4 |
|---|---|---|---|
| 2 | 0 | 4 | 1 |

\(A(s, a)\)：

| | s1 | s2 | s3 | s4 |
|---|---|---|---|---|
| a1 | 1 | 3 | -1 | 0 |
| a2 | -1 | -1 | 2 | 0 |
| a3 | 0 | -2 | -1 | 0 |

\(Q(s, a) = V(s) + A(s, a)\)。**V 对每个 state 有一个值，A 对每个 state、每个 action 有一个值；把 V 的值加到 A 的每一个 column，就得到 Q。** 以第 1 列为例：\(2+1=3\)，\(2+(-1)=1\)，\(2+0=2\)，得到 Q 的 3、1、2，其余列同理。

### 2.3 好处：更新一个 V，整列 Q 一起变

![目标：第 2 列的 3 变 4、-1 变 0](slides/08_dueling_target_changes_two_actions.webp)

假设训练时 target 希望第 2 列的 **3 变成 4**、**-1 变成 0**（画面把 3 划掉写 4，把 -1 划掉写 0）。但**网络实际能改动的不是 Q，而是 V 和 A**：V 和 A 由网络参数输出后直接相加。

![只把 V 从 0 改成 1，第三个 action 也跟着变](slides/09_dueling_update_v_affects_third_action.webp)

这两个目标都相当于让对应的 Q **增加 1**。网络可能选择**不动 A，只动 V，把第 2 列的 V 从 0 变成 1**（画面划掉 0 写 1）。结果是：本来只想改前两个值，**第三个值 -2 也变成了 -1**（画面划掉 -2 写 -1）。

所以，**即使在某个 state 只 sample 到两个 action、没有 sample 到第三个 action，也能更动第三个 action 的 Q value。** 好处是：**不需要把所有 state-action pair 都 sample 过，可以用更 efficient 的方式估计 Q value。** 有时更新的不是 A 这张表，而是只更新 \(V(s)\)，**V 一改，这个 state 下所有 action 的 Q 都跟着改**。这是更有效率地使用数据的方法。

### 2.4 约束：A 每一列的和为 0

![V 是列平均，A 的列和为 0](slides/10_dueling_constraint_column_sum_zero.webp)

有人会问：会不会最后学出来 **V 永远是 0、A 就等于 Q**？那样就得不到 Dueling 的好处，**和原来的 DQN 一模一样**。

为了避免这一点，**要给 A 加一些 constrain，让更新 A 比较麻烦，让 network 倾向于用 V 来解决问题。** 原始文献里有不同的 constrain，**最直觉的一个是：A 的每一列的和都是 0**。例子里每一列确实和为 0：

- 第 1 列：\(1 + (-1) + 0 = 0\)
- 第 2 列：\(3 + (-1) + (-2) = 0\)
- 第 3 列：\(-1 + 2 + (-1) = 0\)
- 第 4 列：\(0 + 0 + 0 = 0\)

此时 **V(s) 可以看成上面 Q 每一列的平均值**（屏幕标注 **Average of column**），A 标注 **sum of column = 0**。例如第 1 列 Q 为 3、1、2，平均是 2；第 3 列 Q 为 3、6、3，平均是 4。

如果更新时想让一整列一起变大，就不能靠 A：**A 每一列的和必须是 0，所以不能把这一列的值通通 +1**。这样就**强迫 network 去 update V**，从而更有效率地使用数据。

### 2.5 实作：相加前先 normalize A

![Normalize A(s,a) before adding with V(s)](slides/11_dueling_normalize_advantage.webp)

屏幕文字：**Normalize A(s,a) before adding with V(s)**。

动画例子：假设有 3 个 action，A 这一路的输出是 **7、3、2**。在把 A 和 V 加起来之前，先加一个 normalization，老师说**好像做 layer normalization 一样**：

- \(7 + 3 + 2 = 12\)，\(12 / 3 = 4\)；
- 三个值都减去 4，屏幕上的结果是 **3、-1、-2**；
- V(s) = **1.0**，与归一化后的 A 相加，得到最终 Q：

\[
Q = (3,\ -1,\ -2) + 1.0 = (4,\ 0,\ -1)
\]

这个 normalization **是 network 的一部分**：训练时梯度会一路 back propagate 回来；**它没有参数**，只是一个 normalization operation，可以放进 network，**和 network 的其他部分 jointly trained**。这样 A 受到更强的约束，network 会倾向于去 update V。

## 3. Prioritized Replay

![Prioritized Replay](slides/12_prioritized_replay.webp)

链接：https://arxiv.org/abs/1511.05952?context=cs

原来从 experience buffer **uniformly** 地 sample data，每一笔 data 被抽到的机会一样。这不见得最好，**因为有些 data 比较重要**。

屏幕文字：**The data with larger TD error in previous training has higher probability to be sampled.**

- **TD error** 就是 **network 的 output 与 target 之间的差距**。
- 图中：左边 \(s_t\)、\(a_t\) 进入 Q，得到 \(Q(s_t, a_t)\)；右边 \(s_{t+1}\)、\(a_{t+1}\) 进入 \(\hat{Q}\)，得到 target

\[
r_t + \hat{Q}(s_{t+1}, a_{t+1}), \qquad a_{t+1} = \arg\max_a \hat{Q}(s_{t+1}, a)
\]

- 如果某笔之前 sample 过的 data 的 TD error 特别大，代表网络在这笔 data 上**比较 train 不好**，就应该**给它比较大的被 sample 到的概率**，让训练多考虑这些 train 不好的 data。老师说这非常直觉。

后来画面出现红字：**Parameter update procedure is also modified.** 老师说明：实际做 Prioritized Replay 时，**不只更改 sampling 的 process；因为改了 sampling 的 distribution，还会更改 update 参数的方法**。详细式子看 paper，参数更新的细节留给助教讲。

## 4. Multi-step：Balance between MC and TD

![Multi-step：buffer 里存 N 步](slides/13_multi_step_buffer.webp)

MC 和 TD 各有优劣，怎样在两者之间取得平衡？

- TD 只需要存 \((s_t, a_t, r_t, s_{t+1})\)。
- 现在**不要只存一个 step，而是存大 N 个 step 的 data**：从 \(s_t\) 采取 \(a_t\)、得到 \(r_t\)，一直记到第 N 个 step 之后，在 \(s_{t+N}\) 采取 \(a_{t+N}\)、得到 \(r_{t+N}\)、跳到 \(s_{t+N+1}\)。

屏幕上原来的 \((s_t, a_t, r_t, s_{t+1})\) 被划掉，换成：

\[
(s_t, a_t, r_t, \cdots, s_{t+N}, a_{t+N}, r_{t+N}, s_{t+N+1})
\]

![Multi-step 的 target](slides/14_multi_step_target.webp)

更新时让 \(Q(s_t, a_t)\) 和 target 越接近越好，target 是：

\[
\sum_{t'=t}^{t+N} r_{t'} + \hat{Q}(s_{t+N+1}, a_{t+N+1}), \qquad a_{t+N+1} = \arg\max_a \hat{Q}(s_{t+N+1}, a)
\]

\(\hat{Q}\) 现在吃进去的**不是 \(s_{t+1}\)，而是 \(s_{t+N+1}\)**：把 N 个 step 以后的 state 丢进去，估计 N 个 step 以后的价值，再加上这几步真实的 reward。

这个方法是 **MC 与 TD 的结合**，既有 MC 的好处和坏处，也有 TD 的好处和坏处：

- **好处**：以前只 sample 一个 step，只有这一步的 reward 是真实的，之后全靠 Q value 估计；现在 **sample 比较多步之后才用估计值，估计部分造成的影响就比较轻微**。
- **坏处**：**和 MC 的坏处一样**。reward 的项数变多，把多项 r 加起来，**variance 会比较大**。
- **N 是 hyperparameter**：可以调 N，在 variance 和不精确的 Q 之间取得平衡。口播举例：多 sample 三步，还是多 sample 五步？这和 network structure 一样，需要自己调。

## 5. Noisy Net

### 5.1 在参数上加噪声

![Noisy Net](slides/15_noisy_net_noise_on_parameters.webp)

链接：

- https://arxiv.org/abs/1706.01905
- https://arxiv.org/abs/1706.10295

这是改进 exploration 的技术。

**Noise on Action (Epsilon Greedy)**：在 action 的 space 上加噪声。

\[
a =
\begin{cases}
\arg\max_a Q(s, a), & \text{with probability } 1 - \varepsilon \\
\text{random}, & \text{otherwise}
\end{cases}
\]

**Noise on Parameters**：

\[
a = \arg\max_a \tilde{Q}(s, a)
\]

屏幕文字：**Inject noise into the parameters of Q-function at the beginning of each episode**。原来的 \(Q(s, a)\) 经过 **Add noise** 变成 \(\tilde{Q}(s, a)\)。

做法：每个 episode 开始、要和环境互动之前，把 Q function 的 network 拿出来，**在参数上加上 Gaussian noise**，得到新的 network \(\tilde{Q}\)。之所以写成 \(\tilde{Q}\)，是因为 **\(\hat{Q}\) 已经用来表示 target network**。

**采样时机很重要：每个 episode 开始时才 sample 一次 noise**，之后用这个**固定住的 noisy network** 玩到游戏结束，才重新 sample 新的 noise。

老师提到：这个方法很神奇，**OpenAI 和 DeepMind 在同一时间提出几乎一样的方法，都发表在 ICLR 2018**。不同之处在于加 noise 的方式：

- **OpenAI 的方法比较简单**：直接给每一个参数、每一个 weight 加一个 Gaussian noise。
- **DeepMind 的做法比较复杂**：**noise 由一组参数控制**，network 可以自己决定 noise 要加多大。

概念一样：把 Q function 里的 network 加上一些 noise，让它和原来的 Q function 有点不一样，再拿去和环境互动。两篇 paper 都强调：**同一个 episode 里参数是固定的，换到下一场游戏才重新 sample noise。**

### 5.2 State-dependent Exploration

![参数噪声带来一致的探索](slides/16_noisy_net_state_dependent_exploration.webp)

为什么“同一 episode 参数固定”很重要？这造成了 Noisy Net 和 Epsilon Greedy 等在 action 上采样的方法的**本质差异**。

**Noise on Action：**

- Given the same state, the agent may takes different actions.
- No real policy works in this way.
- 旁注：**隨機亂試**（随机乱试）。

Epsilon Greedy 下，即使给同样的 state，agent 采取的 action 也不一定一样：sample 到按 Q function 走，得到一个 action；sample 到 random，得到另一个 action。但真实世界的 policy，**给同样的 state 应该有同样的回应**，而不是有时听 Q function、有时随机。

**Noise on Parameters：**

- Given the same (similar) state, the agent takes the same action.
- → **State-dependent Exploration**
- Explore in a *consistent* way
- 旁注：**有系統地試**（有系统地试）。

在参数上加 noise 时，同一个 episode 里 network 参数固定，所以**看到同样或相似的 state，就会采取同样的 action**，这比较正常。paper 称之为 **state-dependent exploration**：虽然在探索，但探索方式和 state 有关，看到同样的 state 就用同样的探索方式，**用比较一致（consistent）的方式测试环境**。

例子：在某个 state，这一场都向左试试看；下一场再玩同样的游戏、看到同样的 state 时，再向右试试看。**这是有系统地在 explore 环境。**

### 5.3 Demo

![Noisy Net Demo](slides/17_noisy_net_demo.webp)

Demo 页面给出链接 https://blog.openai.com/better-exploration-with-parameter-noise/ 。画面并排两个模拟机器人视频：左边是黑白棋盘地面上的多足/双足角色，右边是深色背景里的杆状角色。这一段基本没有口播讲解，用来展示 parameter noise 下的探索效果。

## 6. Distributional Q-function

老师说这部分**不讲细节，只讲大概念**。他觉得这个想法很有道理，但**没有红起来**，实际用的人不多，可能因为不好实作。

### 6.1 Q 是 accumulated reward 的期望

![Q 是期望](slides/18_distributional_q_is_expectation.webp)

屏幕定义：

- State-action value function \(Q^\pi(s, a)\)
- When using actor \(\pi\), the *cumulated* reward **expects** to be obtained after seeing observation \(s\) and taking \(a\).

**expects** 被红框标出。**Q function 是 accumulated reward 的期望值。**

环境有随机性，在某个 state 采取某个 action 后，把玩到游戏结束的 reward 统计起来，得到的是一个**distribution**：例如 reward 为 0 的概率很高，-10 和 +10 的概率比较低。图中是一个单峰直方图，横轴标 **-10** 和 **10**，箭头指向 \(Q^\pi(s, a)\)。**对这个 distribution 算 mean，才是 Q value**，即 expected accumulated reward。

### 6.2 不同的 distribution 可以有相同的 mean

![Different distributions can have the same values.](slides/19_different_distributions_same_value.webp)

左图是中间高的单峰分布，右图是两端高、中间低的分布，两者都指向同一个 \(Q^\pi(s, a)\)。底部蓝字：**Different distributions can have the same values.**

所以**如果只用一个 expected 的 Q value 代表整个 reward，可能会丢失信息**，没办法 model reward 的 distribution。Distributional Q function 想做的就是 **model distribution**。

### 6.3 网络直接输出分布

![普通 Q 网络 3 个输出，Distributional 网络 15 个输出](slides/20_distributional_15_outputs.webp)

- 原来的 Q function：假设只有 \(a_1, a_2, a_3\) 三个 action，**input 一个 state，output 3 个 value**，分别是三个 action 的 Q value。这些 Q value 是 distribution 的期望值。屏幕：**A network with 3 outputs**。
- Distributional Q function：**何不直接 output 那个 distribution？** 直接输出一个连续分布不知道怎么做，实际做法是假设 distribution 落在某个 range 里，例如 **-10 到 10**，把这个范围**拆成一个一个 bin**（一个一个长条）。例子里**每个 action 把 reward space 拆成 5 个 bin**。
- 屏幕：**A network with 15 outputs**，下一行 “each action has … bins” 被右下角水印挡住一部分，结合 15 个输出、3 个 action，以及口播“拆成 5 个 bin”，可知**每个 action 5 个 bin**。

输出的含义：预测在某个 state 采取某个 action 时，得到的 reward **落在某一个 bin 里的概率**。因此：

- **绿色的 bar 代表 action 1，红色代表 action 2，蓝色代表 action 3**；
- 每个 action 那一组 bar 的概率**和应该是 1**；
- 每个 bar 的高度是落在该 bin 的概率。

图中三组分布形状不同：绿色一组从左向右递减；橙色一组右侧较高；蓝色一组最右端最高。

**testing 时仍然选 mean 最大的那个 action 去执行。** 但如果能 model distribution，以后可以有更多用法：例如 **distribution 的 variance 很大**，代表这个 action 平均而言可能不错，但**风险很高**。可以训练一个会规避风险的 network，**在两个 action 的 mean 差不多时，选风险比较小的 action**。这是 Distributional Q function 的好处。

细节上怎么 train 这样的 Q network，课上不讲；只要记住 **Q network 有办法 output 一个 distribution**，不只估测期望 reward，而是估测整个分布。

### 6.4 Demo

![Distributional Demo：Space Invaders 与各 action 的回报分布](slides/21_distributional_demo_space_invaders.webp)

Demo 是 **Space Invaders**。右上角小图带有图例，大图是当前状态下各 action 的回报分布：

- 纵轴 **Probability**，刻度 **0.0** 和 **0.5**；
- 横轴 **Return**，刻度 **0、2、4、6、8、10**；
- 图例共 6 个 action：**Laser**（紫）、**Left+Laser**（青）、**Right+Laser**（灰）、**Right**（黄）、**Left**（橙）、**Noop**（绿）。

开局画面里敌人还很多，分布在 Return = 0 处有一根较高的柱，大约到 0.3 多，由 Laser、Left+Laser、Right+Laser、Noop 等颜色堆叠而成；其余概率质量主要分布在 Return 约 4 到 10 之间，峰值大约在 7～8，主体是绿色的 Noop，顶端夹有其他 action 的颜色。

![敌人被大量消灭后，分布集中在高回报](slides/22_distributional_demo_high_return.webp)

敌人被大量消灭后，概率质量移到右侧：**集中在 Return 约 8 到 10**，峰值接近 10，主体仍是绿色，顶部有黄色等其他颜色。

![只剩少量敌人时，分布集中在低回报](slides/23_distributional_demo_low_return.webp)

画面只剩两个敌人和少量掩体时，分布明显移到左侧：**Return = 0 处是一根接近 0.5 的高柱**，另外在 Return 约 1～2 有几根柱，Return 4 以后只剩很低的尾巴。可以看到，**同一个网络输出的分布会随局面变化**：局面有利时分布偏向高回报，局面不利时大量概率落在低回报。

## 7. Rainbow

![Rainbow：各方法与全部组合](slides/24_rainbow_all_methods.webp)

最后讲 **Rainbow**：**把前面所有方法综合起来就是 Rainbow**。每个方法有自己的颜色，所有颜色合起来就是彩虹。老师数了一下：**前面讲了 6 种方法，为什么图是 7 色？也许它把原来的 DQN 也算成一种方法。**

论文链接：https://arxiv.org/abs/1710.02298

第一张图：

- 横轴：**Millions of frames**，刻度 **7、44、100、200**。
- 纵轴：**Median human-normalized score**，刻度 **0%、100%、200%**。
- 图例：**DQN**（灰）、**DDQN**（紫）、**Prioritized DDQN**（蓝）、**Dueling DDQN**（绿）、**A3C**（黄）、**Distributional DQN**（橙）、**Noisy DQN**（棕红）、**Rainbow**（彩色）。

纵轴是玩了十几个 Atari 游戏的分数。老师口播先说“平均的分数”，随即纠正：**取的是 median**。原因是**每个游戏的分数差很多，取平均的话，某几个游戏会 dominate 结果**，所以取 median。

读图：

- 灰色的一般 DQN **没有很强**，大致停在 50% 以下。
- 换成 Noisy DQN，强很多（棕色线在 DQN 之上）。
- 每条单一颜色的线代表只用某一个方法。紫色是 **DDQN（Double DQN）**，还蛮有效，从灰色跳到紫色，末期接近 100%。
- **Prioritized DQN、Dueling DQN、Distributional DQN 都蛮强，而且差不多强**，末期大约在 120%～140%。
- **A3C** 是 Actor-Critic 的方法，下周会讲；单纯的 A3C 看起来比 DQN 强，但明显低于上面几条改进曲线。
- 老师发现图里**没有 Multi-step**（balance TD 和 MC 的方法）。他猜是因为 **A3C 本身内部就有做 Multi-step**，所以可能认为 implement 了 A3C 就算 implement 了 Multi-step，**可以把 A3C 的结果想成 Multi-step 的方法**。
- 这些方法之间**没有冲突**，全部用上去就是七彩的 Rainbow，**曲线最高**，末期超过 200%。
- 图上还有竖直虚线标在 7 和 44 百万帧处，以及两条水平虚线，一条在 50% 以下，一条略高于 100%。

### 7.1 消融：每次拿掉一个技术

![Rainbow 消融](slides/25_rainbow_ablation.webp)

第二张图问的是：**在 Rainbow 里每次拿掉其中一个技术，到底差多少？** 全部合在一起进步很多，但会不会有些方法其实没用？

- 横轴 **Millions of frames**，刻度 **50、100、150、200**；纵轴仍是 **Median human-normalized score**，刻度 **0%、100%、200%**。
- 图例：**DQN**（灰）、**no double**（紫虚线）、**no priority**（蓝虚线）、**no dueling**（绿虚线）、**no multi-step**（黄虚线）、**no distribution**（橙虚线）、**no noisy**（红虚线）、**Rainbow**（彩色实线）。
- **虚线就是拿掉某一种方法以后的结果。**

老师的结论：

- 拿掉 **Multi time step**，掉很多；
- 拿掉 **Prioritized replay**，也马上掉下来；
- 拿掉 **distribution**，也掉下来。有趣的是：**开始时 distribution 的训练速度和其他方法差不多，拿掉 distribution 后训练不会变慢，但最后会收敛在比较差的地方。**
- 拿掉 **Noisy Net**，performance 也差一点；
- 拿掉 **Dueling**，也差一点；
- **拿掉 Double 没什么差**。全部合在一起时，Double 的影响比较小。

从图上看，末期 Rainbow 和 no double 都在 200% 以上并几乎重叠；no dueling 略低；no noisy 大约在 170%～180%；no distribution 大约在 150%；no multi-step 和 no priority 最低，大约在 140%。

为什么合在一起后 Double 没用？paper 给了一个合理的解释：

- 用 Double 的理由是害怕 **over-estimate** reward。
- **用了 Distributional DQN 之后，本质上就不太会 over-estimate reward**；paper 实际算过，**多数情况下它反而是 under-estimate reward**，所以 Double DQN 就没有用了。
- 为什么 Distributional 不会 over-estimate、反而倾向 under-estimate：它输出的 distribution 有一个 range，**range 不可能无限宽**，必须设定，例如最大就是 **-10 到 10**。如果 reward 超过 10，比如是 **100**，就当作没看到。**极端大的 reward 会被丢掉**，所以用 Distributional DQN 时不会有 over-estimate 的现象，反而有 under-estimate 的倾向。

## 工程经验

- **优先加 Double DQN。** 它复用已有的 online network 和 target network，不增加网络，几乎不增加计算，通常只改 target 的一行：用 online network 选 \(\arg\max_a Q(s', a)\)，再用 target network 评估这个 action。
- **Double DQN 的分工要写对**：选动作的是正在更新的 Q，算值的是 target \(Q'\)。如果反过来用 target 选动作、用 online 算值，就不是这个算法。
- **Dueling DQN 只改输出头。** 共享特征后分成 V 头（输出 1 维）和 A 头（输出 \(|A|\) 维），组合时对 A 做去均值：\(Q(s,a) = V(s) + A(s,a) - \frac{1}{|\mathcal{A}|}\sum_{a'} A(s,a')\)。这个运算没有参数，要留在计算图里一起反传。
- **不要让 V 退化成 0。** 如果不约束 A，网络可能把全部信息塞进 A，Dueling 就退化成普通 DQN。减去均值就是课上“列和为 0”的实现。
- **Prioritized Replay 不只改采样。** 改变采样分布后，参数更新通常还要配合重要性采样权重；课上把这部分留给助教，实现时要看论文或助教材料，不能只把 uniform sample 换成按 TD error 采样。
- **Multi-step 的 N 要调。** N 越大，真实 reward 越多、bootstrap 偏差越小，但方差越大。课上举例 N 为 3 或 5。存经验时要存连续 N 步，并注意 episode 结束时不足 N 步的截断。
- **注意求和范围。** 幻灯片写 \(\sum_{t'=t}^{t+N} r_{t'}\)，上下限都包含，共 N+1 个 reward；口播说“N 个 reward”。实现前先固定自己采用的步数定义，并让 bootstrap 的状态与 reward 的截止位置一致。
- **Noisy Net 每个 episode 只采样一次参数噪声。** 同一局内保持同一个 noisy network，才能得到一致的、依赖状态的探索；如果每一步都重新采样，就失去了和在 action 上加噪声的本质区别。
- **Distributional 输出要按 action 分组做归一化。** 每个 action 的各 bin 概率和为 1。测试时仍按分布的期望选 action；若关心风险，可以在期望接近时偏向方差更小的 action。
- **分布的支撑范围要覆盖回报尺度。** 范围太窄会截掉极端大的回报，带来低估。Rainbow 的消融里，用了 Distributional 之后 Double DQN 的额外收益变小，和这种低估倾向有关。
- **组合技巧时要做消融。** Rainbow 显示各方法大体可以叠加，但贡献不均：去掉 multi-step 或 prioritized replay 掉得最多，去掉 Double 几乎不变。不要默认每个 tip 在组合里都同样有用。
- **比较多个 Atari 游戏时用 median，而不是 mean。** 各游戏分数尺度差很多，平均数容易被少数游戏主导。

## 数字核对与口播勘误

- Dueling 归一化：屏幕上 A 的输出 **7、3、2**，减去均值 4 之后是 **3、-1、-2**。口播/字幕说“变成 3, -1, 2”，并接着说“再把 3, -1, 2 加上 1.0”。**以屏幕为准，第三个值是 -2**。加上 V = 1.0 后，Q 为 **4、0、-1**。
- Dueling 表格：Q 第 1 列为 3、1、2，V 为 2，A 为 1、-1、0；第 2 列 Q 为 3、-1、-2，V 为 0，A 为 3、-1、-2；第 3 列 Q 为 3、6、3，V 为 4；第 4 列 Q 为 1、1、1，V 为 1，A 全为 0。更新示例把第 2 列的 3 改成 4、-1 改成 0，V 从 0 改成 1 后，-2 变成 -1。
- Double DQN 结果图：四个游戏 Alien、Space Invaders、Time Pilot、Zaxxon；横轴 Training steps (in millions) 为 0、50、100、150、200。Alien 纵轴 10、15、20；Space Invaders 4、6、8；Time Pilot 1.0、1.5、2.0、2.5；Zaxxon 0、2、4、6、8。曲线高度是按刻度读的近似位置，不是图上印刷的数值。
- 口播说 Double DQN 的真正 accumulated reward “在这 3 个 case”高于原来的 DQN，而图上有 4 个游戏。正文保留口播的说法；图上 Alien、Time Pilot、Zaxxon 的 Double DQN true value 明显高于 DQN true value，Space Invaders 两条真实值水平线几乎重合。
- Multi-step：屏幕求和为 \(\sum_{t'=t}^{t+N} r_{t'}\)，含两端，共 N+1 项；口播说“N 个 reward”，后面又说“把大 N 项的 r 加起来”。
- Distributional：口播说每个 action 拆成 5 个 bin；屏幕写 “A network with 3 outputs” 和 “A network with 15 outputs”，15 = 3 × 5。“each action has … bins” 的数字被水印挡住。
- Distributional Demo：Probability 刻度 0.0、0.5；Return 刻度 0、2、4、6、8、10；6 个 action 为 Laser、Left+Laser、Right+Laser、Right、Left、Noop。
- Rainbow：横轴第一张图标 7、44、100、200，第二张图标 50、100、150、200；纵轴 Median human-normalized score 为 0%、100%、200%。口播先说平均分数，随后说明取的是 median。老师数出 6 种方法、图为多种颜色，并猜测把原来的 DQN 也算进去。
- 幻灯片把 buffer 拼成 butter，正文按 buffer 理解。
- 字幕“以下为白板解说”对应的画面是 Q、V、A 表格幻灯片。
