# DRL Lecture 8: Imitation Learning（李宏毅 深度强化学习）

## 元信息

| 项目 | 内容 |
|---|---|
| 课程 | 李宏毅（Hung-yi Lee）Deep Reinforcement Learning |
| 讲次 | Lecture 8: Imitation Learning |
| 视频 | https://www.youtube.com/watch?v=rl_ozvqQUU8 |
| 播放列表 | https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_ |
| 时长 | 约 34 分 01 秒 |
| 语言 | 中文口播，英文幻灯片 |
| 字幕来源 | YouTube 提供的繁体中文字幕（zh-TW），正文整理为简体中文；两段《生活大爆炸》片段没有课程字幕，按片段画面上烧录的中英字幕和老师前后的讲解整理 |
| 截图 | 原视频为 640×480（4:3），每张截图保留完整画面，等比放大到 1440×1080 后左右各补 240 像素黑边，统一为 1920×1080，没有裁切 |

## 目录

1. [Introduction：没有 reward 时怎么学](#1-introduction没有-reward-时怎么学)
2. [Behavior Cloning：把模仿当作监督学习](#2-behavior-cloning把模仿当作监督学习)
3. [Behavior Cloning 的问题一：专家只采样到有限的状态](#3-behavior-cloning-的问题一专家只采样到有限的状态)
4. [Dataset Aggregation（数据聚合）](#4-dataset-aggregation数据聚合)
5. [Behavior Cloning 的问题二：连无关的行为也照抄](#5-behavior-cloning-的问题二连无关的行为也照抄)
6. [Behavior Cloning 的问题三：训练与测试的分布不匹配](#6-behavior-cloning-的问题三训练与测试的分布不匹配)
7. [Inverse Reinforcement Learning：从示范反推 reward](#7-inverse-reinforcement-learning从示范反推-reward)
8. [Framework of IRL：专家永远是最好的](#8-framework-of-irl专家永远是最好的)
9. [IRL 与 GAN 的对应关系](#9-irl-与-gan-的对应关系)
10. [应用一：Parking Lot Navigation（停车场导航与驾驶风格）](#10-应用一parking-lot-navigation停车场导航与驾驶风格)
11. [应用二：Robot（用示范教机器人）](#11-应用二robot用示范教机器人)
12. [Third Person Imitation Learning（第三人称模仿学习）](#12-third-person-imitation-learning第三人称模仿学习)
13. [Recap：Sentence Generation 与 Chat-bot 也是模仿学习](#13-recapsentence-generation-与-chat-bot-也是模仿学习)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [关键链接](#16-关键链接)
17. [时间线](#17-时间线)

---

## 1. Introduction：没有 reward 时怎么学

（00:00–02:49）

开场先接上一讲：**上一讲讨论的是 reward 非常 sparse（稀疏）的情况，这一讲更进一步，讨论连 reward 都没有的时候怎么办**。这个问题就是 **Imitation Learning（模仿学习）**。

![Introduction 完整内容](slides/01_introduction.webp)

幻灯片逐步出现的要点：

- **Imitation Learning**
  - **Also known as learning by demonstration, apprenticeship learning**（也叫「从示范中学习」「学徒学习」；老师解释 apprenticeship 就是「学徒」的意思）
- **An expert demonstrates how to solve the task**（由专家示范如何解决任务）
  - **Machine can also interact with the environment, but cannot explicitly obtain reward.**（机器也可以和环境互动，但**无法明确地从环境获得 reward**）
  - **It is hard to define reward in some tasks.**（有些任务很难定义 reward）
  - **Hand-crafted rewards can lead to uncontrolled behavior**（人工设计的 reward 可能导致无法控制的行为）
- **Two approaches:**（两种方法）
  - **Behavior Cloning**（行为克隆）
  - **Inverse Reinforcement Learning (inverse optimal control)**（逆向强化学习，也叫逆向最优控制）

老师的讲解：

- 多数任务其实都**没有明确的 reward**。棋类游戏、电玩有非常明确的 reward，但多数任务没有。
- **自驾车**：大家都知道撞到人不好，但「撞到人应该扣多少分」订不出来；撞到人和撞到一只动物的分数显然不一样，却不知道该怎么订。
- **Chat-bot**：机器和人聊天，聊到什么程度算好、什么程度算不好，也无法决定。
- 虽然订不出 reward，**收集专家的示范往往是可行的**：自驾车可以收集很多人类开车的记录；chat-bot 可以收集很多人的对话当作范例。
- **所以 Imitation Learning 的适用性非常高**：当你不知道怎么定义 reward，但能收集到专家示范（厉害的 agent，比如人，与环境实际互动的记录）时，就可以考虑模仿学习。

---

## 2. Behavior Cloning：把模仿当作监督学习

（02:49–04:03）

![Behavior Cloning：自驾车例子与训练数据](slides/02_behavior_cloning_self_driving.webp)

幻灯片内容：

- 标题 **Behavior Cloning**，副标题 **Self-driving cars as example**（以自驾车为例）。
- 左侧 **observation**：一张行车记录器画面，画面上印着时间 **2013/07/15 16:46:47**。
- 右侧：**Expert (Human driver): 向前**，**Machine: 向前**。
- 下方 **Training data:** $(s_1,\hat a_1)$、$(s_2,\hat a_2)$、$(s_3,\hat a_3)$、……；然后 $s_i$ → **NN (Actor)** → $a_i$，并且 $a_i$ 与 $\hat a_i$ 之间用红色双向箭头比较。

讲解过程：

- **Behavior Cloning 和 Supervised Learning（监督学习）一模一样。**
- 以自驾车为例：收集人类驾驶的行车记录器画面。当人看到这样的 observation 时，人决定「向前」；机器就采取和人一样的行为，也「向前」，踩一下油门就结束了。
- **Expert 做什么，机器就做一模一样的事**，这就是 Behavior Cloning。（老师口误说成「人就做一模一样的事」，随即改正为「机器就做一模一样的事」。）
- 怎么让机器学会？**把它当作监督学习问题**：收集很多行车记录器画面，再记录人在那个情境下采取的行为，得到 $(s_1,\hat a_1),(s_2,\hat a_2),(s_3,\hat a_3),\dots$。
- 然后学习一个 network，这个 network 就是 **actor**：输入 $s_i$，希望输出 $a_i$ 接近专家的 $\hat a_i$。**这是一个非常单纯的监督学习问题。**

---

## 3. Behavior Cloning 的问题一：专家只采样到有限的状态

（04:03–05:16）

![Behavior Cloning 的问题：专家只采样有限的状态](slides/03_behavior_cloning_problem_curve.webp)

幻灯片 **Problem**，逐步出现：

- **Expert only samples limited observation (states)**（专家只采样到有限的 observation / 状态）
- 弯道图：红色轨迹沿弯道转弯，标 **Expert**；弯道外侧有一辆车偏离到路边，旁边一个红色 **?**。
- **Let the expert in the states seem by machine**（让专家处在机器所见到的状态中；幻灯片原文如此，seem 应为 seen）
- **Dataset Aggregation**

讲解：

- Behavior Cloning 虽然简单，但问题是：**如果只收集专家的数据，能看到的 observation 非常有限。**
- 自驾车例子：要过弯道。不管找多少人来，专家都是顺着红线把车开过去。
- 但如果 agent 很笨，开着开着不知道怎么回事开到要撞墙，它**永远不知道撞墙这种状况要怎么处理**，因为 training data 里从来没有撞过墙。
- 玩电玩也一样：让人玩 Mario，专家非常强，**从来不会跳不上水管**，所以机器不知道跳不上水管时该怎么处理。
- 结论：**只观察专家的行为是不够的**，光做 Behavior Cloning 不够，需要一个招数：**Data Aggregation（数据聚合）**。

---

## 4. Dataset Aggregation（数据聚合）

（05:16–06:58）

![Dataset Aggregation 的流程](slides/04_dataset_aggregation.webp)

幻灯片 **Dataset Aggregation**，逐步出现的四步：

1. **Get actor $\pi_1$ by behavior cloning**（先用 behavior cloning 得到 actor $\pi_1$）
2. **Using $\pi_1$ to interact with the environment**（让 $\pi_1$ 去和环境互动）
3. **Ask the expert to label the observation of $\pi_1$**（请专家给 $\pi_1$ 看到的 observation 标注）
4. **Using new data to train $\pi_2$**（用新数据训练 $\pi_2$）

图中：绿色轨迹标 **$\pi_1$**，车沿弯道外侧直冲；两个位置上专家用红色箭头指示 **Expert**（应该右转）；车上坐着表情痛苦的乘客，车撞上障碍时冒出撞击符号。

讲解：

- 目标是**收集更多样的数据**，而不是只收集专家看到的 observation；希望收集专家在**各种极端情况**下会采取什么行为。
- 自驾车的做法：一开始的 actor 叫 $\pi_1$，让 $\pi_1$ 真的去开车，但**车上坐着一个专家**。专家不断记录：如果是我，在这个情境里会怎么开。
- $\pi_1$ 自己开自己的；专家不断表示意见，比如这时说往前走，那时说往右转。**但 $\pi_1$ 不管专家的指令**，继续撞墙；专家一直说要往右转也没有用，$\pi_1$ 自己做自己的事。
- 要记录的是：**专家在 $\pi_1$ 看到的这种 observation 下会做什么反应。**
- 老师开玩笑：**这个方法显然有些问题，因为每开一次自驾车都会牺牲一个人。**
- 牺牲一个专家以后，就得到「人在快要撞墙这种 state 下会采取什么反应」，再拿这些数据训练新的 $\pi_2$。**这个过程反复继续下去，就叫 Data Aggregation。**

---

## 5. Behavior Cloning 的问题二：连无关的行为也照抄

（06:58–10:51）

### 5.1 《生活大爆炸》片段：Sheldon 学普通话

幻灯片右上角写着：**The agent will copy every behavior, even irrelevant actions.**（agent 会复制每一个行为，即使是无关的动作。）幻灯片中嵌入视频，链接为 https://www.youtube.com/watch?v=j2FSB3bseek 。老师播放片段前，画面上出现过右键菜单。

![Sheldon 认为手势也是语句的一部分](slides/05_irrelevant_behavior_clip_gesture.webp)

![Penny 说 Sheldon 又多了十几亿人可以烦](slides/06_irrelevant_behavior_clip_penny.webp)

片段内容（按画面烧录字幕整理）：

- Howard 拿着《Modern Chinese MANDARIN》课本教 Sheldon。Sheldon 先说「我的字是谢尔顿」（Wo de zing shi sheldon），被纠正后改成「我的名字是谢尔顿」（Wo de ming zi shi sheldon），同时做了一个手势。
- Howard：「这算什么？」（What's this?）Sheldon：「你不是这么做的嘛」（That's what you did.）「我以为在某些语言里」（I assumed, as in a number of languages.）「手势也是表达的一部分」（That the gesture was part of the phrase.）Howard：「不是」（Well, it's not.）
- Sheldon：「我又怎么知道？作为老师，你有义务……」（How am I supposed to know that? as the teacher, it's your obligation…），并说「把个人习惯从教学过程中排除」（To separate your personal idiosyncrasies from the subject matter.）
- Penny 走过来说：「你知道，我真的很高兴你决定学习普通话」（You know, I'm really glad you decided to learn mandarin.）「为什么？一旦你学得溜了」（-why? -once you're fluent）「你就又多了十几亿的人去烦，我就解放了」（You'll have a billion more people to annoy instead of me.）
- 片尾字幕出现 starring **Johnny Galecki**、**Kaley Cuoco**、**Simon Helberg**。

老师在片段后说「其实这是 Big Bang Theory 的一段」，然后回到主题。

### 5.2 机器容量有限，可能抄错行为

![容量有限时可能选择错误的行为来复制](slides/07_limited_capacity_wrong_behavior.webp)

幻灯片逐步出现：

- **Major problem: If machine has limited capacity, it may choose the wrong behavior to copy.**（主要问题：如果机器容量有限，它可能选择错误的行为来复制。）
- 两个 actor：都是 $s_i$ → **NN (Actor)** → $a_i$，$a_i$ 分成 **speech** 和 **gesture** 两部分。
  - 左边：gesture 下方是**大拇指向上**（学到了语音，手势可以不学，结果好）。
  - 右边：speech 被打叉，gesture 下方是**大拇指向下**（只学到了手势，结果不好）。
- **Some behavior must copy, but some can be ignored.**（有些行为必须复制，有些可以忽略。）
  - **Supervised learning takes all errors equally**（监督学习对所有误差一视同仁）

讲解：

- 机器会**完全复制专家的行为**，不管专家的行为有没有道理；就算没道理、没用，只是专家本身的习惯，机器也会硬记下来。**你教它什么，它就硬学起来，不管那个东西值不值得学。**
- 如果机器真的能记住专家的所有行为，那也许还好：即使有些行为多余，只要能完全仿造专家，它就和专家一样好，只是做一些多余的事。
- **但 network 的 capacity 是有限的**。就算给了 training data，network 在 training data 上的正确率往往也不是 100，有些事情学不起来。**这时什么该学、什么不该学就变得很重要。**
- 刚才的例子：学中文时，老师有语音、有行为（手势）、有知识，但**只有语音部分是重要的**，知识部分不重要。如果机器只能学一件事：只学到语音没问题；**只学到手势就有问题了。**
- **让机器知道什么需要 copy、什么不需要 copy 很重要，而单纯的 Behavior Cloning 没有做到这一点**，因为它只是复制专家所有的行为，不知道哪些行为重要、对后续有影响，哪些不重要。
- 贾伯斯的例子：有人想变得和贾伯斯一样厉害，读了传记后统计贾伯斯的人格特质：**勤奋、创造力、穿得很邋遢、脾气很暴躁**。他觉得太多了，没办法每件都学，就学其中一件，比如「脾气很暴躁」，结果什么都做不成。**Behavior Cloning 就是这个道理。**

---

## 6. Behavior Cloning 的问题三：训练与测试的分布不匹配

（10:51–13:16）

![Mismatch：训练与测试分布](slides/08_mismatch_train_test_distribution.webp)

幻灯片标题 **Mismatch**，右上角 $s_i$ → **Actor** → $a_i$。逐步出现：

- **In supervised learning, we expect training and testing data have the same distribution.**（在监督学习中，我们期望训练数据和测试数据有相同的分布。）
- **In behavior cloning:**
  - **Training: $(s, a) \sim \hat\pi$ (expert)**（训练数据来自专家 $\hat\pi$）
    - **Action $a$ taken by actor influences the distribution of $s$**（actor 采取的动作 $a$ 会影响 $s$ 的分布）
  - **Testing: $(s', a') \sim \pi^*$ (actor cloning expert)**（测试时的数据来自模仿专家的 actor $\pi^*$）
    - **If $\hat\pi = \pi^*$, $(s, a)$ and $(s', a')$ from the same distribution**（如果两者相同，训练和测试来自同一分布）
    - **If $\hat\pi$ and $\pi^*$ have difference, the distribution of $s$ and $s'$ can be very different.**（如果两者有差异，$s$ 和 $s'$ 的分布可能非常不同。）

讲解：

- 做 Behavior Cloning 时，**training data 和 testing data 是 mismatch 的**。前面讲过这个问题，可以用 Data Aggregation 稍微解决。
- **Reinforcement learning 的一个特色是：你采取的 action 会影响接下来看到的 state。** 先有 state $s_1$，再采取 action $a_1$，$a_1$ 决定接下来看到什么 $s_2$。
- 做 Behavior Cloning 时只能观察到专家的一堆 state-action pair，希望学出一个 $\pi^*$，让它和专家的 $\hat\pi$ 越接近越好。
- 如果 $\pi^*$ 确实和 $\hat\pi$ 一模一样，那么训练时看到的 state 和测试时看到的 state 会一样：虽然 action 会影响 state，但两个 policy 在同一个 state 都采取同样的 action，接下来看到的 state 就一样。
- **问题是很难让学出来的 $\pi$ 和专家的 $\pi$ 一模一样**——专家是人，network 要和人一模一样很难。
- 如果 $\pi^*$ 和 $\hat\pi$ 有一点误差：在一般监督学习里，每个 example 相互独立，也许还好；**但在强化学习问题里，可能在某个地方失之毫厘，差之千里**。机器没有完全复制专家的行为，只差了一点点，最后的结果可能差很多。
- 结论：**Behavior Cloning 不能完全解决 Imitation Learning。** 接下来介绍另一个比较好的做法：**Inverse Reinforcement Learning**。

---

## 7. Inverse Reinforcement Learning：从示范反推 reward

（13:16–16:17）

### 7.1 为什么叫「逆向」

![一般强化学习：由 reward 找 optimal actor](slides/09_reinforcement_learning_diagram.webp)

这张幻灯片标题是 **Inverse Reinforcement Learning**，但先画的是一般强化学习：**Environment** 向下指向 **Reinforcement Learning**；**Reward Function** 指向 **Reinforcement Learning**；Reinforcement Learning 输出 **Optimal Actor**。

- 原来的 Reinforcement Learning：有一个与你互动的环境，有一个 reward function，根据环境和 reward function，通过 RL 学出 **optimal actor**。

![逆向强化学习：由专家示范反推 reward function](slides/10_inverse_reinforcement_learning_diagram.webp)

逐步变化后：右侧的 Optimal Actor 换成 **Expert**，Expert 上方是圆柱体 **demonstration of the expert** $\{\hat\tau_1,\hat\tau_2,\dots,\hat\tau_N\}$；箭头方向反过来，由 Expert 指向 **Inverse Reinforcement Learning**，再由它指向 **Reward Function**。底部：

- **Using the reward function to find the optimal actor.**（用 reward function 找出最优 actor。）
- **Modeling reward can be easier. Simple reward function can lead to complex policy.**（建模 reward 可能更容易。简单的 reward function 可以导致复杂的 policy。）

### 7.2 讲解

- IRL 刚好相反：**没有 reward function，只有一堆专家的示范**，但仍然有环境。
- $\hat\tau$ 代表专家的 demonstration。玩电玩时，每个 $\tau$ 是一个很会玩的人玩一局游戏的记录；自驾车时，就是人开车的记录。**每一个 $\tau$ 是一个 trajectory。**
- 做 IRL 时**机器可以和环境互动，但得不到 reward，reward 必须从专家那边推论出来**。
- 思路：有了环境和专家示范，反推 reward function 长什么样。以前 RL 是由 reward function 推出什么样的 actor 最好；**IRL 反过来，相信专家的示范是不错的，反推专家是因为什么样的 reward function 才会采取这些行为。**
- 有了 reward function 以后，就可以套用一般的 RL 找出 optimal actor。**所以 IRL 是先找出 reward function，再用 RL 找出 optimal actor。**
- 好处：**也许 reward function 比较简单**。专家的行为非常复杂，但简单的 reward function 就可以导致非常复杂的行为。例子：人类本身的 reward function 也许就只有「活着」——**每多活一秒，就加一分**，但人类有非常复杂的行为，这些复杂行为都围绕着从这个 reward function 得到分数。

---

## 8. Framework of IRL：专家永远是最好的

（16:17–21:25）

![Framework of IRL](slides/11_framework_of_irl_reward.webp)

幻灯片 **Framework of IRL**，右上角红字 **The expert is always the best.**（专家永远是最好的。）结构：

- **Expert $\hat\pi$** → $\{\hat\tau_1,\hat\tau_2,\dots,\hat\tau_N\}$ → **Obtain Reward Function R**
- **Actor $\pi$** → $\{\tau_1,\tau_2,\dots,\tau_N\}$ → **Obtain Reward Function R**
- 公式：$$\sum_{n=1}^{N} R(\hat\tau_n) > \sum_{n=1}^{N} R(\tau_n)$$
- **Obtain Reward Function R** → **Reward Function R** → **Find an actor based on reward function R**，下方标注 **By Reinforcement learning**。

讲解过程：

1. 有一个专家 $\hat\pi$，去和环境互动，给出很多 $\hat\tau_1$ 到 $\hat\tau_N$。玩游戏的话，就是让电玩高手玩 $N$ 场，把 $N$ 场的 state 和 action 序列都记录下来。
2. 有一个 actor $\pi$，一开始很烂，也去和环境互动、玩 $N$ 场，得到 $N$ 场记录。
3. 反推 reward function 的原则就是：**专家永远是最棒的**。老师称之为**「先射箭，再画靶」**：定一个 reward function，使**专家得到的分数比 actor 得到的分数高**。
4. 有了新的 reward function，就用一般的 RL 学一个 actor，让它针对这个 reward function **maximize reward**。
5. 这个 actor 虽然能在这个 reward function 下拿到高分，但接下来**就改 reward function**，仍然让专家比 actor 得到更高的分数。老师说：**这个 actor 会很生气**——它已经能拿高分了，reward function 却被改掉了。
6. 有新的 reward function 后得到新的 actor，新 actor 再去和环境互动，然后又重新定义 reward function，让专家的 reward 大于 actor 的 reward。如此循环。
7. 老师说明这里没有讲算法细节。至于怎么让专家的分数大于 actor：**reward function 也许就是一个 neural network**，输入一个 $\tau$，输出这个 $\tau$ 应该得多少分；如果觉得输入整个 $\tau$ 太难（$\tau$ 是 $s$ 和 $a$ 的很长序列），也可以**输入一个 $(s,a)$ pair，输出一个实数，把整个 $\tau$ 中每一步得到的实数加起来，得到 total $R$**。训练时，希望专家那组数据输出的 $R$ 越大越好，actor 那组数据的 $R$ 越小越好。

### 8.1 课堂问答

- **问：怎么定义最好的 reward function？** 老师：我们假设专家就是最好的。最后学出来的 reward function，应该让专家和专家（不同的专家示范）都得到一样高的分数；**最终的 reward function 没有办法分辨谁应该得到更高的分数。**
- **问：会不会收敛？** 老师：训练时当然是 iterative（迭代）地做。**最早的 IRL 对 $R$ 的形式有限制，假设它是 linear；如果是 linear，可以证明算法会 converge；如果不是 linear，就没办法证明会 converge。**
- 老师提示：**这个东西看起来很熟悉**——只要换个名字，**actor 就是 generator，reward function 就是 discriminator，它就是 GAN。** 所以问它会不会收敛，就等于问 GAN 会不会收敛；做过作业三的同学应该知道这也很麻烦，**不见得会收敛**。除非对 $R$ 下一个非常严格的限制；如果 $R$ 是一个 general 的 network，就会有很大的麻烦。

![Framework of IRL 的循环与 GAN 对应](slides/12_framework_of_irl_loop_gan_analogy.webp)

这一帧是完整状态：从 **Find an actor based on reward function R** 有一条箭头回到 **Actor $\pi$**，形成循环；左下角写出对应关系：

- **Actor → Generator**
- **Reward function → Discriminator**

---

## 9. IRL 与 GAN 的对应关系

（21:25–22:51）

![GAN 与 IRL 的对比](slides/13_gan_vs_irl_comparison.webp)

幻灯片上半部分 **GAN**：

- 上面一排是清晰的动漫人物脸（真实图），下面一排是模糊的生成图；两者都指向 **High score for real, low score for generated**（真实图高分，生成图低分）。
- → **D** → **Find a G whose output obtains large score from D**（找一个输出能从 D 得到高分的 G）→ **G** → 生成图。

下半部分 **IRL**：

- **Expert** → $\{\hat\tau_1,\hat\tau_2,\dots,\hat\tau_N\}$，以及 **Actor** → $\{\tau_1,\tau_2,\dots,\tau_N\}$，都指向 **Larger reward for $\hat\tau_n$, Lower reward for $\tau$**（专家轨迹给较大 reward，actor 轨迹给较小 reward）。
- → **Reward Function** → **Find a Actor obtains large reward**（找一个能获得大 reward 的 actor；右下角部分被 EverCam 水印遮住）→ **Actor**。

讲解：

- GAN 里有一堆很好的图；generator 一开始不知道要产生什么图，就乱画。discriminator 的工作是：**人（专家）画的图给高分，generator 画的图给低分。**
- 有了 discriminator 以后，generator 会想办法骗过它，希望自己产生的图也被给高分。
- **整个过程和 IRL 一模一样，只是把同样的东西换个名字：**
  - 人画的图 ↔ 专家的 demonstration；
  - generator ↔ actor；
  - generator 画的很多图 ↔ actor 与环境互动产生的很多 trajectory（游戏记录）；
  - reward function ↔ discriminator：给专家示范高分，给 actor 互动结果低分；
  - actor 想办法从学出来的 reward function 里得到高分，然后迭代循环。
- **IRL 其实就是一种 GAN 的技术。**

---

## 10. 应用一：Parking Lot Navigation（停车场导航与驾驶风格）

（22:51–25:21）

![Parking Lot Navigation 的 reward function 特征](slides/14_parking_lot_reward_features.webp)

幻灯片 **Parking Lot Navigation**，上方是一辆蓝色自动驾驶车的照片（车身可见数字 **5**、**MDV** 字样）。**Reward function:** 下列特征：

- **Forward vs. reverse driving**（前进还是倒车）
- **Amount of switching between forward and reverse**（前进与倒车之间切换的次数）
- **Lane keeping**（保持车道）
- **On-road vs. off-road**（在道路上还是道路外）
- **Curvature of paths**（路径的曲率）

![停车场示范与学到的驾驶风格](slides/15_parking_lot_demonstrations_and_styles.webp)

停车场俯瞰图排成 **3 行 × 4 列**，蓝色线是轨迹；右侧还露出第 5 列的一部分，画的是**红色**轨迹。

讲解：

- IRL 有很多应用，比如自驾车。有人用这个技术**学习自驾车的不同风格**：每个人开车风格不同，比如能不能压线、能不能倒车、要不要遵守交通规则。用 IRL 可以让自驾车学会各种不同的开车风格。
- **IRL 有一个有趣的地方：通常不需要太多 training data，往往只有个位数。** 因为示范只是范例，机器仍然可以实际和环境互动非常多次。所以 IRL 文献中常看到只用几笔数据就训练出有趣的结果。
- 这个例子是让自驾车学会在停车场里开车。老师先说蓝色方形是一部车，随即更正：**蓝色是终点**。车从某处开始开，开到终点停下；不同示范从不同位置出发，开到终点停车。
- **只给机器看一行的四个 demonstration**，让它学怎么开车，最后它就能学出在某个位置要停车时会怎么开。
- **给机器看不同的 demonstration，学出来的开车风格就不太一样：**
  - 一种是**不守规矩的开车方式**：会开到道路之外、**穿过其他的车**再开进去，于是机器学到不一定要走在道路上，可以走非道路的地方。
  - 另一种例子里，示范中的车**可以倒退**，于是机器也学会可以倒退。

---

## 11. 应用二：Robot（用示范教机器人）

（25:21–29:41）

![How to teach robots?](slides/16_robot_how_to_teach_clip.webp)

幻灯片 **Robot**：**How to teach robots?**，链接 https://www.youtube.com/watch?v=DEGbtjTOIB0 。嵌入的是《生活大爆炸》中 Sheldon 用笔记本操控机械手臂的片段，**这段没有字幕**，老师说「这个没有字幕」「我开大声一点好了」。画面中出现演员名 **Jim Parsons**、**Kaley Cuoco**、**Simon Helberg**、**Kunal Nayyar**。

片段之后老师总结：**过去要操控机器手臂，要花很多力气写程序，才能让机器做一件很简单的事；有了 Imitation Learning，可以让人做一下示范，机器就跟着人的示范学习。**

### 11.1 Guided Cost Learning

引用：**Chelsea Finn, Sergey Levine, Pieter Abbeel, "Guided Cost Learning: Deep Inverse Optimal Control via Policy Optimization", ICML, 2016**，http://rll.berkeley.edu/gcl/ 。视频片段开头的标题画面为：

> Guided Cost Learning: Deep Inverse Optimal Control via Policy Optimization
> Chelsea Finn, Sergey Levine, Pieter Abbeel
> UC Berkeley

![PR2 摆盘子示范](slides/17_robot_guided_cost_learning_dish_demo.webp)

**摆盘子**：人拉着 **PR2** 机器人的手去摆盘子。画面标注 **Demo 1 (of 20)**、**Demo 2 (of 20)**，盘子架位置标 **goal**。随后展示自主执行的对比，右下角标签依次出现：

- **learned from hand-coded cost**（用人工编写的 cost 学出来的）
- **RelEnt IRL** / **minimizing learned cost**
- **our method** / **IOC samples from q(u_t|x_t)**
- **our method** / **minimizing learned cost**

![倒水任务：our method，IOC samples from q(u_t|x_t)，96% overall](slides/18_robot_pouring_our_method_ioc.webp)

![倒水任务：RelEnt IRL 0% overall](slides/19_robot_pouring_relent_irl.webp)

**倒水（Pouring task using visual features）**：示范标注 **Demo 1 (of 20)**、**Demo 2 (of 20)**、**Demo 3 (of 20)**。老师说：**他只教它 20 次，杯子每次放的位置不太一样。** 自主执行画面左上角标 **autonomous execution 1x real-time**（自主执行，1 倍实时速度）。画面左下角印出的成功率：

| 方法（右下角标签） | 画面左下角的 overall 成功率 |
|---|---|
| RelEnt IRL / minimizing learned cost | **0% overall** → **20% overall** |
| our method / IOC samples from q(u_t\|x_t) | **73% overall** → **96% overall** |
| our method / minimizing learned cost | **68% overall** → **0% overall** |

最后黑底画面写着 **For more results, see the paper:**，下面有四张小图。老师：用这种方法教机械手臂，还有很多相关研究。

---

## 12. Third Person Imitation Learning（第三人称模仿学习）

（29:41–31:44）

![第一人称与第三人称示范](slides/20_third_person_first_vs_third_person.webp)

- 引用：**Ref: Bradly C. Stadie, Pieter Abbeel, Ilya Sutskever, "Third-Person Imitation Learning", arXiv preprint, 2017**
- 左图 **First Person**：人握着机器人手臂引导它操作。图片下方网址 **http://lasa.epfl.ch/research_new/ML/index.php**。
- 右图 **Third Person**：高尔夫球场上一个人在挥杆，旁边一个机器人（WALL-E 造型）在旁观。图片下方网址 **https://kknews.cc/sports/q5kbb&.html**，下一行是一长串图片地址。

讲解：

- 教机械手臂时要注意：**机器看到的视野和人看到的视野可能不一样。**
- 刚才的例子里，人和机器的动作是一样的（人拉着机器人的手臂）。假设要让机器学会打高尔夫球，刚才的做法是人拉着机器人手臂去打。
- 未来有没有可能：**机器只是看着人打高尔夫球，自己就学会了？**
- 这时要注意：**机器作为第三人称观察别人打高尔夫球时看到的视野，和它自己去打高尔夫球时看到的视野显然不一样。** 它必须把第三人称观察到的经验，**generalize 到第一人称视角下采取的行为**。这需要 **Third Person Imitation Learning**。
- 细节不细讲。这个技术不只用到 Imitation Learning，还用到 **Domain-Adversarial Training**。之前讲过，这也是一种 **GAN 的技术**：希望有一个 extractor，让两个不同 domain 的 image 通过它以后，**无法分辨来自哪一个 domain**。
- 第一人称和第三人称的模仿学习也一样：**希望学一个 Feature Extractor，使机器在第三人称和第一人称时看到的视野（特征）是一样的，把最重要的东西抽出来就好。**

![Third Person Imitation Learning 架构图](slides/21_third_person_architecture.webp)

架构图（论文中的图，分辨率较低，按可辨认的部分说明）：

- 左侧两个输入：**Input $o_{t+4}$** 和 **Input $o_t$**，分别送入共享的 **Feature Extractor F**。
- 特征提取部分标为 **Feature Extractor F**；两帧特征经过合并（图中标 **concat**），再经过后续网络，输出 **Expert vs Non-expert Label E**（判断示范来自专家还是非专家），并连到黄色框 **TRPO**。
- 特征另一路向下进入紫色的 **Domain Label D**（判断输入来自哪个视角 domain）。
- 图上的梯度箭头：**Loss $L_E$**（绿色云朵）一侧标有 $\partial L_E$ 对参数的梯度；**Loss $L_D$**（紫色云朵）一侧底部标有带负号的 $-\partial L_D$ 梯度，表示对 Feature Extractor 做对抗式更新，使特征无法区分视角来源。
- 图中文字很小，正文只写能辨认的模块名，细节以老师口播为准：学一个 Feature Extractor，让第三人称和第一人称看到的特征一样。
---

## 13. Recap：Sentence Generation 与 Chat-bot 也是模仿学习

（31:44–33:57）

![Recap：句子生成与聊天机器人](slides/22_recap_sentence_generation_chatbot.webp)

幻灯片 **Recap: Sentence Generation & Chat-bot**，逐步出现：

**Sentence Generation**

- Expert trajectory: **床前明月光**

| | |
|---|---|
| $(s_1,a_1)$: | ("\<BOS\>","床") |
| $(s_2,a_2)$: | ("床","前") |
| $(s_3,a_3)$: | ("床前","明") |
| ⋮ | ⋮ |

**Chat-bot**

- Expert trajectory:
- Input: how are you
- Output: I am fine

| | |
|---|---|
| $(s_1,a_1)$: | ("input, \<BOS\>","I") |
| $(s_2,a_2)$: | ("input, I","am") |
| $(s_3,a_3)$: | ("input, I am","fine") |
| ⋮ | ⋮ |

底部：**Maximum likelihood is behavior cloning. Now we have better approach like SeqGAN.**（最大似然就是 behavior cloning。现在有像 SeqGAN 这样更好的方法。）

讲解：

- 之前讲 Sequence GAN 时讲过 Sentence Generation 和 Chat-bot。**Sentence Generation 或 Chat-bot 也可以想成 Imitation Learning**：机器在模仿人写的句子。
- **写句子时写下的每一个 word 都想成一个 action，所有 word 合起来就是一个 episode。**
- 句子生成：给机器看很多人类写的文字；要让机器学会写诗，就给它看**唐诗 300 首**。这些人类写的文字就是专家的 demonstration，**每一个词汇就是一个 action**。让机器做句子生成，就是在模仿专家的 trajectory。
- Chat-bot 也一样：收集到的很多人互动对话的记录，就是专家的 demonstration。
- **如果单纯用 Maximum likelihood，这其实就是 behavior cloning。** Behavior cloning 是看到一个 state，预测会得到什么 action，并有 ground truth 告诉机器什么 action 最好；做 likelihood 时也一样，**given 句子已经产生的部分，机器要预测接下来写哪一个 word 最好**。所以在 sequence generation 中，**Maximum likelihood 对应模仿学习里的 behavior cloning**。
- **光 Maximum likelihood 是不够的**，想用 Sequence GAN。**Sequence GAN 对应 Inverse Reinforcement Learning**：IRL 就是一种 GAN 技术，把 IRL 放到句子生成、chat-bot 里，**就是 Sequence GAN 和它的种种变形**。

课程在 33:57 结束，最后是赞助单位画面（臺灣大學人工智慧中心、科技部人工智慧技術暨全幅健康照護聯合研究中心）。

---

## 14. 工程经验

- **reward 难以定义、但专家示范容易收集时，优先考虑模仿学习。** 自驾车的事故代价、对话质量都很难写成 reward，但人类驾驶记录和对话记录可以大量收集。
- **Behavior Cloning 本质是监督学习**：收集 $(s,\hat a)$，训练 actor 使输出接近专家动作。实现简单，但有三个固有问题：状态覆盖有限、会复制无关行为、训练与测试分布不匹配。
- **只靠专家轨迹训练的策略，一旦偏离专家轨迹就进入没见过的状态，错误会累积。** 强化学习中动作会改变后续状态分布，小误差可能「失之毫厘，差之千里」。
- **Dataset Aggregation（DAgger 类方法）用学习到的策略去跑，再请专家给这些状态标注正确动作**，把专家没访问过的状态补进数据。代价是需要专家在线标注；在真实自驾场景中，让策略自己开并让专家随车标注有安全风险。
- **专家标注不应干预学习策略的执行**：记录的是「专家在机器所处状态下会怎么做」，而不是让专家接管。
- **容量有限的模型会在多个可模仿的行为之间取舍**，监督学习对所有误差一视同仁，可能学到无关的手势而丢掉关键的语音。设计示范和损失时要考虑哪些行为真正影响任务。
- **IRL 先学 reward，再用 RL 学策略。** 适合行为复杂但背后目标简单的情况：简单 reward 可以产生复杂 policy。
- **IRL 的核心假设是「专家永远最好」**：reward 要让专家轨迹的总回报高于当前 actor 轨迹的总回报；actor 变强后再更新 reward，循环进行。
- **reward 可以是吃整条轨迹的网络，也可以是吃 $(s,a)$ 输出实数、再沿轨迹求和**，后者更容易处理长序列。
- **IRL 与 GAN 同构**：actor 对应 generator，reward function 对应 discriminator。因此 GAN 的训练不稳定、不收敛问题也会出现在 IRL；只有对 reward 加严格限制（如最早 IRL 的线性假设）才能证明收敛。
- **IRL 所需的示范数量可以很少（个位数）**，因为机器可以大量与环境交互；示范主要用于告诉机器「什么样的行为好」，包括驾驶风格。
- **把 reward 写成若干可解释特征**（前进/倒车、切换次数、保持车道、是否在路上、曲率），不同示范会学出不同的特征权重，从而得到不同风格。
- **机器人教学用示范代替编程**：人拉着机械臂示范约 20 次，且每次物体位置不同，机器就能自主完成摆盘子、倒水。
- **示范视角和执行视角不同时，需要视角不变的特征**：第三人称模仿学习借助 Domain-Adversarial Training，让第一人称和第三人称输入经过同一个 Feature Extractor 后无法区分来源。
- **序列生成可以统一到模仿学习框架**：每个 token 是一个 action，整句是一个 episode；最大似然训练对应 behavior cloning，SeqGAN 及其变形对应 IRL。

---

## 15. 数字核对与口播勘误

| 位置 | 屏幕内容 | 说明 |
|---|---|---|
| 02:40 左右 | 行车记录器时间 **2013/07/15 16:46:47** | 画面印出的时间 |
| 05:00 左右 | 幻灯片文字 **states seem by machine** | 幻灯片拼写，应为 seen |
| 16:00 左右 | 每多活一秒加一分 | 老师口播举例 |
| 23:05 左右 | 车身数字 **5**、**MDV** | 停车场导航幻灯片的车辆照片 |
| 24:10 左右 | 停车场图 **3 行 × 4 列**蓝色轨迹，右侧露出第 5 列红色轨迹 | 老师说「只看一个 row 的四個 demonstration」 |
| 28:11–29:32 | **Demo 1 (of 20)**、**Demo 2 (of 20)**、**Demo 3 (of 20)** | 老师说只教 20 次 |
| 倒水对比 | RelEnt IRL：**0% overall**、**20% overall** | 按画面左下角数字 |
| 倒水对比 | our method, IOC samples from q(u_t\|x_t)：**73% overall**、**96% overall** | 按画面左下角数字 |
| 倒水对比 | our method, minimizing learned cost：**68% overall**、**0% overall** | 按画面左下角数字；0% 出现在该片段末尾 |
| 口播 | 「expert 做甚麼，人就做一模一樣的事」 | 老师随即改正为「机器就做一模一样的事」 |
| 口播 | 「藍色的方形是一部車。不，藍色是終點」 | 老师自我更正，蓝色表示终点 |
| 口播 | 「Imatation learning」 | 字幕拼写，应为 Imitation |
| 片段 | 「你就又多了十幾億的人去煩」/ "a billion more people" | 中文字幕写十几亿，英文字幕写 a billion |

---

## 16. 关键链接

- 本讲视频：https://www.youtube.com/watch?v=rl_ozvqQUU8
- 播放列表：https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_
- Sheldon 学普通话片段：https://www.youtube.com/watch?v=j2FSB3bseek
- How to teach robots 片段：https://www.youtube.com/watch?v=DEGbtjTOIB0
- Guided Cost Learning：http://rll.berkeley.edu/gcl/

---

## 17. 时间线

| 时间 | 内容 |
|---|---|
| 00:00–02:49 | Introduction：没有 reward 的模仿学习，两种方法 |
| 02:49–04:03 | Behavior Cloning 等同监督学习 |
| 04:03–05:16 | 问题：专家只采样有限状态 |
| 05:16–06:58 | Dataset Aggregation |
| 06:58–10:51 | 复制无关行为；《生活大爆炸》片段；容量有限；贾伯斯例子 |
| 10:51–13:16 | Mismatch：训练与测试分布 |
| 13:16–16:17 | Inverse Reinforcement Learning 的概念 |
| 16:17–21:25 | Framework of IRL、问答、与 GAN 的对应 |
| 21:25–22:51 | GAN 与 IRL 对比图 |
| 22:51–25:21 | Parking Lot Navigation |
| 25:21–29:41 | Robot：教学片段与 Guided Cost Learning |
| 29:41–31:44 | Third Person Imitation Learning |
| 31:44–33:57 | Recap：Sentence Generation 与 Chat-bot |
