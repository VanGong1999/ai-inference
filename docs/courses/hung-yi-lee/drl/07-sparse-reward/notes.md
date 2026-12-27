# 李宏毅 DRL Lecture 7｜Sparse Reward（稀疏奖励）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握李宏毅 **DRL Lecture 7: Sparse Reward** 的全部内容：**什么是 sparse reward、为什么它让 RL 很难训练**，以及本讲介绍的处理方向：**Reward Shaping**（人工设计奖励，含 VizDoom 奖励表与机械臂套板子的失败案例，以及 **Curiosity-driven reward / ICM**）、**Curriculum Learning**（含 **Reverse Curriculum Generation**）、**Hierarchical RL**（分层强化学习，含目标重标记技巧）。重点已用**加粗**标出。
>
> 课堂上的关键 PPT、动画和示意图截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **DRL Lecture 7: Sparse Reward** |
| 视频 | https://www.youtube.com/watch?v=-5cCWhu0OaM |
| 播放列表 | [DRL 系列](https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_)（**第 7** 集） |
| 时长 | **30:16**（1816 秒） |
| 主讲 | **Hung-yi Lee（李宏毅）**，国立台湾大学 |
| 频道 / 上传 | **Hung-yi Lee**；**2018-06-18** |
| 源视频分辨率 | **640×480**（4:3）；笔记截图把**完整画面**等比放大后居中放到 **1920×1080** 画布上，左右各留约 240 像素黑边，**不裁切** |
| 录制 | 课件右下角有 **Created with EverCam** 水印，部分页面右下角的来源链接被它挡住一部分 |

**章节（YouTube 章节）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场：什么是 Sparse Reward、作业 4-3 要求、三个解决方向 |
| 03:24 | Reward Shaping |
| 12:58 | Intrinsic Curiosity Module |
| 18:17 | Curriculum Learning |
| 20:05 | Reverse Curriculum Generation |
| 24:58 | Hierarchical RL |

**字幕说明**：本笔记口播主要依据 **YouTube 繁体中文（zh-TW）字幕**，整理时转为简体中文。约 **05:17–09:00** 这一段（VizDoom 奖励表讲解与机械臂套板子的例子）字幕只写了 “Example demo”，没有逐句字幕，这一段的口播内容根据**音频内容与画面**整理。约 **16:38–17:06** 是课间休息（老师说先休息一下，10 分钟以后再回来）。专名、数字以**屏幕为准**；口播与屏幕不一致之处见文末「数字核对与口播勘误」。

**画面说明**：录屏中有一个红色圆点（激光笔）和一个铅笔形光标，属于原画面，截图中一并保留。本讲画面中没有讲者摄像头小窗。

---

## 目录

1. [开场：什么是 Sparse Reward](#1-开场什么是-sparse-reward)
2. [作业 4-3 的要求与解决方向](#2-作业-4-3-的要求与解决方向)
3. [Reward Shaping：孩子读书与棒棒糖](#3-reward-shaping孩子读书与棒棒糖)
4. [Reward Shaping 实例一：VizDoom 的人工奖励](#4-reward-shaping-实例一vizdoom-的人工奖励)
5. [Reward Shaping 实例二：机械臂把板子套上柱子](#5-reward-shaping-实例二机械臂把板子套上柱子)
6. [Curiosity-driven Reward：加上 ICM](#6-curiosity-driven-reward加上-icm)
7. [ICM 的原始设计：预测误差即好奇心](#7-icm-的原始设计预测误差即好奇心)
8. [原始 ICM 的问题：难预测不等于重要](#8-原始-icm-的问题难预测不等于重要)
9. [改进的 ICM：特征提取器与 Network 2](#9-改进的-icm特征提取器与-network-2)
10. [Curriculum Learning：由简到难](#10-curriculum-learning由简到难)
11. [Reverse Curriculum Generation](#11-reverse-curriculum-generation)
12. [Hierarchical RL：分层强化学习](#12-hierarchical-rl分层强化学习)
13. [Hierarchical RL 的真实例子：迷宫与单摆](#13-hierarchical-rl-的真实例子迷宫与单摆)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [本讲关键链接速查](#16-本讲关键链接速查)
17. [附录：本讲时间线](#17-附录本讲时间线)

---

## 1. 开场：什么是 Sparse Reward

![标题页：Sparse Reward，Hung-yi Lee](slides/01_title.webp)

老师开场说“我们稍微讲一下 sparse reward problem，然后再下课”。

**Sparse reward（稀疏奖励）是什么意思？** 实际上用 reinforcement learning 训练 agent 时，**多数时候 agent 都没有办法得到 reward**。在没有办法得到 reward 的情况下，**对 agent 来说训练是非常困难的**。

**例子：机械臂拧螺丝。** 假设要训练一个机械臂，桌上有一个螺丝钉和一把螺丝起子，要训练它用螺丝起子把螺丝钉拧进去。为什么难？因为一开始 agent **什么都不知道**，它唯一能够做不同 action 的原因是 **exploration（探索）**：例如做 Q-learning 时会有一些随机性，让它去采取一些过去没有采取过的 action。要随机到“它把螺丝起子捡起来，再把螺丝拧进去，然后得到 **reward 1**”，**这件事情是永远不可能发生的**。

所以会发现：不管 actor 做了什么事情，**它得到的 reward 永远都是 0**。对它来说，采取什么样的 action 都是一样糟或者一样好，所以**它最后什么都不会学到**。因此，**如果环境中的 reward 非常 sparse，这个 reinforcement learning 问题就会变得非常困难**。

**人类的对比：** 人类很厉害，可以在非常 sparse 的 reward 上学习。人生多数时候只是“活在那里”，都没有得到什么 reward 或者 penalty，但人还是可以采取各种各样的行为。所以**一个真正厉害的人工智能，应该能够在 sparse reward 的情况下，也学到要怎么跟环境互动**。

---

## 2. 作业 4-3 的要求与解决方向

老师说接下来要很快、很简单地介绍一些 handle sparse reward 的方法，并说明**作业 4-3**：

- 作业 4-3 除了要做 **Actor-Critic** 以外，还要求比较：现在的 Actor-Critic 如果做在**作业 4-2** 上，有没有比较好；如果做在**作业 4-1** 上，有没有比较好。老师说当然是希望应该要有比较好。
- 接下来希望大家 **implement 某一个方法来 improve 自己的 model**，方法是什么由自己决定，**不一定要 implement 很难的方法**，看自己想做什么。
- 例如接下来会讲一些 handle sparse reward 的方法，可以看看里面有没有用得上的；也会讲 **imitation 类**的方法，看要不要做一下 **imitation learning**：**可以给 agent 一些示范**，看看它能不能学得比较好。总之想一个自己喜欢的方法来 improve 模型。

**怎么解决 sparse reward？** 老师说等一下会讲**三个方向**，先讲第一个：**Reward Shaping**。之后讲 **Curriculum Learning**（包括 Reverse Curriculum Generation），最后讲 **Hierarchical Reinforcement Learning**。

---

## 3. Reward Shaping：孩子读书与棒棒糖

![分节页：Sparse Reward / Reward Shaping](slides/02_section_reward_shaping.webp)

**第一个方向 reward shaping** 是最容易理解的。它的意思是：**环境有一个固定的 reward，它是真正的 reward**；但是为了引导 machine、引导 agent，让它学出来的结果是我们要的样子，**developer（就是我们人类）刻意去设计了一些 reward** 来引导 agent。

![Reward Shaping：把孩子当作 agent](slides/03_reward_shaping_child.webp)

举例来说，把**小孩当作一个 agent**，小孩可以 take 两个 actions。

![小孩选择“玩”的后果：r_{t+1} = 1，r_{t+100} = -100](slides/04_child_play.webp)

- 一个 action 是**出去玩（Play）**：在下一秒钟会得到 **reward 1**，但是他可能在月考时成绩很差，所以在 **100 个小时之后**会得到 **reward -100**。屏幕写作：Take “Play”, $r_{t+1} = 1, r_{t+100} = -100$。

![小孩选择“读书”的后果：r_{t+1} = -1，r_{t+100} = 100](slides/05_child_play_study.webp)

- 他也可以决定**读书（Study）**：在下一个时间，因为没有出去玩，所以觉得很不爽，得到 **reward -1**；但是在 **100 个小时后**可以得到 **reward 100**。屏幕写作：Take “Study”, $r_{t+1} = -1, r_{t+100} = 100$。

**但是对一个小孩来说，他可能就会想要 take play，而不是 take study。** 因为虽然我们计算的是 **accumulated reward（累积奖励）**，但是：

- 对小孩来说，他的 **discount factor** 让他**不太在意未来的 reward**（口播原话是“discount factor 很大”，见文末勘误）；
- 也许因为他是小孩，**还没有很多 experience**，所以他的 **Q function estimate 非常不精准**，要他去 estimate 很遥远以后会得到的 accumulated reward，他其实是预测不出来的。

![大人引导：把读书的即时奖励改成 r_{t+1} = 1，并画上棒棒糖](slides/06_child_lollipop_shaping.webp)

**怎么办？这时候大人就要引导他。** 怎么引导？就骗他说：“如果你坐下来读书，我就给你吃一个棒棒糖。” 所以对他来说，下一个时间点会得到的 reward 就变成是 **positive** 的（屏幕上把 $r_{t+1} = -1$ 划掉，改成 $r_{t+1} = 1$），他就觉得也许 take study 比 play 好。

虽然实际上**这并不是真正的 reward，而是其他人去骗他的 reward**，告诉他采取这个 action 是好的，所以给他一个 reward，但这个不是环境真正的 reward。

**Reward shaping 的概念是一样的**：简单来说，就是自己想办法 **design 一些 reward**，它不是环境真正的 reward。例如在玩 **Atari** 游戏时，真正的 reward 是游戏主机给的 reward；但是你可以自己去设一些 reward，来引导 machine 做你想要它做的事情。

---

## 4. Reward Shaping 实例一：VizDoom 的人工奖励

![Reward Shaping：VizDoom 的人工奖励参数表](slides/07_vizdoom_reward_table.webp)

> 本段（约 05:17–09:00）字幕只标注 “Example demo”，以下口播依据音频与画面整理。

老师说这个例子是 **Facebook 玩 VizDoom** 的 agent。**VizDoom 是一个第一人称射击游戏**。在这个游戏里，基本上**杀了敌人就得到 positive reward，被杀就得到 negative reward**。但是如果看他们的 paper，会发现他们**小心地设计了一些新的 reward**，用这些新的 reward 引导他们的 agent 做得更好；**这些并不是游戏中真正的 reward**。

屏幕右上角给出论文链接：`https://openreview.net/forum?id=Hk3mPK5gg&noteId=Hk3mPK5gg`（页面底部还有一行 `https://openreview.ne…`，后半部分被 EverCam 水印遮住）。

**屏幕上的表格（逐字抄录）：**

| Parameters | Description | FlatMap \| CIGTrack1 |
| --- | --- | --- |
| living | Penalize agent who just lives | **-0.008 / action** |
| health_loss | Penalize health decrement | **-0.05 / unit** |
| ammo_loss | Penalize ammunition decrement | **-0.04 / unit** |
| health_pickup | Reward for medkit pickup | **0.04 / unit** |
| ammo_pickup | Reward for ammunition pickup | **0.15 / unit** |
| dist_penalty | Penalize the agent when it stays | **-0.03 / action** |
| dist_reward | Reward the agent when it moves | **9e-5 / unit distance** |

老师逐项讲解（他说先跳过第一项）：

- **health_loss（掉血扣分）**：掉血就扣 **0.05** 分。为什么要加这个？因为如果**等到死了才得到 negative reward，就太晚了**；而**掉血就扣分**，可以让 agent 学到**尽量不要掉血**。
- **ammo_loss（弹药减少扣分）**：弹药减少就扣分。
- **health_pickup / ammo_pickup（捡补给加分）**：捡到医疗包或弹药就加分。如果只有活下来才有 reward，agent 可能要很久以后才会发现捡补给和之后的存活有没有关系；**直接告诉 agent 捡到补给包有加分**，就能引导它。
- **dist_penalty（待在原地扣分）**：agent 一直待在原地就扣分，因为它什么事都没做。其实待在原地某种程度上看起来“有用”：**随便走走可能会被敌人杀死，躲在角落反而比较安全**。所以为了让 agent 主动去寻找敌人，一直待在原地就扣分。
- **dist_reward（移动加分）**：agent 移动的话也给一个很小的奖励，屏幕上是 **9e-5 / unit distance**。
- **living（活着扣分）**：每执行一个 action、只要活着，就会被扣一个很小的分数（**-0.008 / action**）。为什么活着要扣分？如果 agent 只想活着，它就会躲避敌人，一直躲在角落不出去；所以**对活着扣分，可以强迫 agent 变得比较好战一点**。

**这些数字怎么来的？** 老师问：“为什么是 0.05，为什么不是 0.053 呢？” 然后说：**这显然是调出来的**。这些系数都要自己调，让 agent 做出来的事情是你想要的样子。

---

## 5. Reward Shaping 实例二：机械臂把板子套上柱子

![机械臂拿着蓝色的杆状物体，柱子旁边打红叉](slides/08_robot_plate_fail.webp)

老师说另外一个例子是 **OpenAI** 的例子。想让机器人学会的事情是：**把蓝色的板子套到柱子上**。机器人怎么学都学不会，**这个很难**。

![蓝色板子斜靠在柱子旁，仍然失败](slides/09_robot_plate_side.webp)

接下来可能会做一些 **reward shaping**。一个乍听之下很合理的 reward shaping 方式是：**蓝色板子越靠近柱子，得到的 reward 就越大**。

![右侧出现“Get reward, when closer”：靠近柱子就给奖励，但两个姿势都打了红叉](slides/10_get_reward_when_closer.webp)

![左边的机械臂把板子横着拿，右边的板子卡在柱子侧面](slides/11_plate_hits_pole_side.webp)

**问题在于**：machine 可能确实学到把蓝色板子靠近柱子，但它靠近的方式是**拿蓝色板子去撞柱子的侧面**。可是要把蓝色板子**拿到柱子上面**，才能让板子**从上面滑下来**套进去。所以把 reward 设成“蓝色板子越接近柱子越好”，**这种 reward shaping 是没有帮助的**。

![最终画面：“Get reward, when closer” 与 “Need domain knowledge”，两种做法都失败](slides/12_need_domain_knowledge.webp)

至于什么样的 reward shaping 有帮助、什么样的没有帮助，这就变成一个 **domain knowledge（领域知识）** 的问题，**需要你自己去调**。

> 动画过程：画面先后出现机械臂从侧面把板子推向柱子、板子斜靠或卡在柱子侧面，以及机械臂把板子横着顶向柱子的姿势。两个画面都标了红色 ✗，说明“靠近就给奖励”会让机器学到错误的接近方式。注意这一页上方仍然保留着 VizDoom 的奖励表。

---

## 6. Curiosity-driven Reward：加上 ICM

![Curiosity：Actor-Critic 互动图，R(τ) = Σ r_t](slides/13_curiosity_actor_critic.webp)

老师说接下来介绍各种**你可以自己加进去、而且 in general 看起来是有用的 reward**。例如一个技术是**给 machine 加上 curiosity（好奇心）**，所以叫 **curiosity-driven reward**。

屏幕右上角给出论文链接：**`https://arxiv.org/abs/1705.05363`**，左下角写着 **ICM = intrinsic curiosity module**。

这是之前讲 Actor-Critic 时看过的图：

- 环境 **Env** 给出状态 $s_1$，**Actor** 根据 $s_1$ 输出动作 $a_1$，动作进入下一个 Env 得到 $s_2$，依此类推（$s_2, a_2, s_3, \dots$）。
- 每个 Actor 上方有一个 **updated** 标记，表示 Actor 会被更新。
- $s_1$ 和 $a_1$ 一起进入 **Reward**，得到 $r_1$；$s_2$ 和 $a_2$ 进入 Reward 得到 $r_2$。Reward function 输入某一个 state 和某一个 action，就评断在这个 state 采取这个 action 得到多少 reward。
- 我们当然希望 **total reward 越大越好**，图中写为

$$R(\tau) = \sum_{t=1}^{T} r_t$$

![加入 ICM 后：每一步多了橙色 ICM，输出 r_1^i、r_2^i，R(τ) = Σ r_t + r_t^i](slides/14_curiosity_icm_added.webp)

在 curiosity-driven 的技术里，会**加上一个新的 reward function，叫做 ICM（Intrinsic Curiosity Module，内在好奇心模块）**，它就是要给机器加上好奇心的。

- 这个 ICM **会吃 3 个东西**：state $s_1$、action $a_1$ 和下一个 state $s_2$。图中第二个 ICM 则吃 $s_2, a_2, s_3$。（口播这里说成“根据 $s_1, a_1, a_2$”，见勘误。）
- 根据这些输入，它会 **output 另外一个 reward**，这里叫做 $r^i$，图中分别是 $r_1^i$ 和 $r_2^i$。
- 对 machine 来说，最后的 total reward **并不是只有 $r$ 而已，还有 $r^i$**：

$$R(\tau) = \sum_{t=1}^{T} r_t + r_t^i$$

所以它在跟环境互动的时候，**不是只希望 $r$ 越大越好，还同时希望 $r^i$ 越大越好**，希望从 ICM module 里面得到的 reward 越大越好。

---

## 7. ICM 的原始设计：预测误差即好奇心

![Intrinsic Curiosity Module 原始结构：Network 1 由 a_t、s_t 预测 ŝ_{t+1}，与 s_{t+1} 经 diff 比较后得到 r_t^i](slides/15_icm_network1.webp)

这个 ICM 代表了一种 curiosity。**怎么设计 ICM，让它有类似好奇心的功能呢？** 这是**最原始的设计**：

- curiosity module **input 3 个东西**：现在的 state $s_t$、在这个 state 采取的 action $a_t$，以及下一个 state $s_{t+1}$；
- 然后 **output 一个 reward** $r_t^i$。

$r_t^i$ 怎么算出来？ICM 里面有一个 **Network 1**，它 take $a_t$ 跟 $s_t$，然后 output $\hat{s}_{t+1}$。也就是说，这个 network 做的事情是根据 $a_t$ 跟 $s_t$，去 **predict 接下来会看到的** $\hat{s}_{t+1}$：根据现在的 state 和在现在这个 state 采取的 action，预测接下来会发生什么事。

接下来再看 machine（这个 network）自己的预测**跟真实的情况像不像**：**越不像，得到的 reward 就越大**。

![标注“鼓勵冒險”和“Large reward if s_{t+1} is hard to predict”](slides/16_icm_large_reward_hard_to_predict.webp)

屏幕右上角写着 **“鼓勵冒險”**（鼓励冒险），旁边写着 **“Large reward if $s_{t+1}$ is hard to predict”**。

所以这个 reward 的意思是：**如果未来的 state 越难被预测，得到的 reward 就越大**。这就是**鼓励 machine 去冒险**：现在采取这个 action，未来会发生什么事越没有办法预测，这个 action 的 reward 就越大。

因此，如果 machine 有这样的 ICM，它就**会倾向于采取一些风险比较大的 action**，它想要**去探索未知的世界**。如果某一个 state 是它没有办法预测未来会发生什么事的，它会特别想去采取那种 action，这样可以**增加 machine exploration 的能力**。

**这里的 Network 1 其实是另外 train 出来的。** 在 training 的时候，会给 Network 1 $a_t, s_t, s_{t+1}$，让它去学“given $a_t, s_t$，怎么 predict $\hat{s}_{t+1}$”。而在 agent 与环境互动、用 ICM 的时候，**这个 ICM module 要把它 fix 住（固定）**。

---

## 8. 原始 ICM 的问题：难预测不等于重要

![绿色框：“Some states is hard to predict, but not important.”，下方黄色标签“樹葉飄動”](slides/17_icm_unimportant_states.webp)

老师说，这整个想法里面**是有一个问题的**：**某些 state 很难被预测，并不代表它就是好的、就应该要去被尝试。** 举例来说，**俄罗斯轮盘**的结果也是没有办法预测的，但并不代表人们应该每天去玩俄罗斯轮盘。

所以**光是鼓励 machine 去冒险是不够的**。如果光是只有这个 network 的架构，machine 只知道什么东西它无法预测；如果在某一个 state 采取某一个 action，它无法预测接下来的结果，它就会采取那个 action，但并不代表这样的结果一定是好的。

**例子：树叶飘动。** 可能在某个游戏里面，背景会有风吹草动、会有树叶飘动，而树叶飘动这件事情也许很难被预测。对 machine 来说，它在某一个 state 什么都不做、看着树叶飘动，然后发现树叶飘动没有办法预测，接下来它就**会一直站在那边看树叶飘动**（屏幕下方黄色标签写着 **“樹葉飄動”**，绿色框写着 **“Some states is hard to predict, but not important.”**）。

所以说，**光是有好奇心是不够的，还要让它知道什么事情是真正重要的**。

---

## 9. 改进的 ICM：特征提取器与 Network 2

![完整 ICM：Feature Ext 提取 φ(s_t)、φ(s_{t+1})，Network 1 预测 φ̂(s_{t+1})，Network 2 根据两个特征预测动作](slides/18_icm_feature_extractor_network2.webp)

怎么让 machine 真正知道什么事情是真正重要的，而不是让它只是一直看树叶飘动？要**加上另外一个 module：learn 一个 feature extractor（特征提取器）**。屏幕上黄色的格子 **Feature Ext** 代表 feature extractor，它 **input 一个 state，output 一个 feature vector** 来代表这个 state。

**现在期待 feature extractor 做到的事情**，是把 state 里面**没有意义的东西滤掉**，比如说风吹草动、白云的飘动、树叶的飘动这种没有意义的东西，直接把它滤掉。

**假设这个 feature extractor 真的可以把无关紧要的东西滤掉**，那么 **Network 1 实际上做的事情**是：

- 给它一个 action $a_t$ 和一个 state 的 feature representation $\phi(s_t)$；
- 让它预测 state $s_{t+1}$ 的 feature representation，即 $\hat{\phi}(s_{t+1})$；
- 再看这个预测的结果跟真正的 $s_{t+1}$ 的 feature representation $\phi(s_{t+1})$ 像不像（图中的 **diff**），**越不像，reward 就越大**。

屏幕右上绿色框写着：**“$\phi$ is useful features related to actions”**。

**接下来的问题是：怎么 learn 这个 feature extractor，让它把无关紧要的事情滤掉？** 这里的 learn 法是 **learn 另外一个 Network 2**：

- Network 2 **吃这两个 vector** $\phi(s_t)$ 和 $\phi(s_{t+1})$ 当作 input；
- 接下来它要 **predict action $a$ 是什么**，并且希望预测出来的 action 跟真正的 action **越接近越好**；
- Network 2 会根据 state $s_t$ 的 feature 跟 state $s_{t+1}$ 的 feature，output “从 state $s_t$ 跳到 state $s_{t+1}$ 要采取哪一个 action 才能够做到”。

**老师当场指出幻灯片标注有误**：他说“我突然发现我这个地方其实写得没有很对，你有发现吗？这里这个 $a$ 跟 $a$ hat，我应该要反过来吧。预测出来的东西我们用 hat 来表示，真正的东西没有 hat，应该是这样感觉比较对。所以 $a_t$ 跟 $a_t$ hat 应该是反过来的。” 画面上 Network 2 往下的箭头先指向 $a_t$，再通过双向箭头连到下方的 $\hat{a}_t$，所以按老师的意思，这两个标签应该对调。

**加上这个 network 的好处**：因为这两个 feature 要拿去预测 action，所以抽出来的 feature 就会变成**跟 action、跟预测 action 这件事情有关**的。那些无聊的、跟 machine 本身采取的 action 无关的东西（风吹草动或白云飘过去），就会**被滤掉**，不会被放在抽出来的 vector representation 里面。

> 之后老师说先休息一下，课间休息后继续讲。

---

## 10. Curriculum Learning：由简到难

![分节页：Sparse Reward / Curriculum Learning](slides/19_section_curriculum_learning.webp)

老师说刚才讲的是 reward shaping 的方法，接下来讲 **Curriculum learning（课程学习）**。

**Curriculum learning 不是 reinforcement learning 所独有的概念**，其实在很多 machine learning、尤其是 deep learning 里面，都会用到 Curriculum learning 的概念。

**所谓 Curriculum learning 的意思**：为机器的学习做规划，**给它喂 training data 的时候是有顺序的**，通常都是**由简单到难**。好比说要教一个小朋友做微积分，他做错就打他一巴掌，可是他永远都不会做对，因为太难了；要**先教他九九乘法，然后才教他微积分**，否则打死他都学不起来。所以 Curriculum learning 的意思就是在教机器的时候，**从简单的题目教到难的题目**。

**如果不是 reinforcement learning**：一般在 train deep network 的时候有时候也会这么做。例如在 **train RNN** 的时候，已经有很多文献 report 说：**给机器先看短的 sequence，再慢慢给它长的 sequence，通常可以学得比较好**。

![Curriculum Learning：VizDoom 的 Class 0 到 Class 7，Speed 与 Health 逐级提高](slides/20_curriculum_vizdoom_classes.webp)

用在 reinforcement learning 里面，就是要帮机器规划一下它的课程，从最简单的到最难的。举例来说，**Facebook 玩 VizDoom 的 agent** 据说蛮强的，他们参加机器的 VizDoom 比赛**得了第一名**。他们**有为机器规划课程**，**先从课程 0 一直上到课程 7**。

屏幕上的要点：**“Starting from simple training examples, and then becoming harder and harder.”**

**VizDoom 课程表（逐字抄录）：**

| | Class 0 | Class 1 | Class 2 | Class 3 | Class 4 | Class 5 | Class 6 | Class 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Speed | **0.2** | **0.2** | **0.4** | **0.4** | **0.6** | **0.8** | **0.8** | **1.0** |
| Health | **40** | **40** | **40** | **60** | **60** | **60** | **80** | **100** |

在这个课程里面，怪物有不同的 **speed 跟 health**，怪物的速度跟血量是不一样的。**在越进阶的课程里面，怪物的速度越快，血量越多。** Paper 里面也有讲：如果**直接上课程 7，machine 是学不起来的**；要从课程 0 一路玩上去，machine 才学得起来。

![最简单的课程：蓝色板子一开始就已经套在柱子底部，机械臂只需往下压](slides/21_curriculum_plate_easy_start.webp)

**再拿刚才把蓝色板子放到柱子上的例子**，怎么让机器一直从简单学到难呢？也许一开始让机器初始时的板子**已经套在柱子上（在柱子底部）**，这个时候机器要做的事情**只有把蓝色的板子压下去**就结束了。这比较简单，它应该很快就学得会：它**只有往上跟往下这两个选择**，往下就得到 reward 就结束了。（字幕这里写成“板子就已经不在柱子上了”，与画面不符，见勘误。）

![中间难度：板子位置稍高一些](slides/22_curriculum_plate_middle.webp)

这边是**把板子挪高一点**。因为挪高了一点，所以它有时候会很笨地往上拉，就把板子拿出来了。如果它前面这个学得会，这个也**比较有机会学得会**。

![更难的课程：一开始板子离柱子更远，需要先移到柱子上方再压下](slides/23_curriculum_plate_hard.webp)

假设它现在已经学到“**只要板子接近柱子，它就可以把板子压下去**”，接下来再让它学**更 general 的 case**：**一开始让板子离柱子远一点**，然后当板子放到柱子上面的时候，它就会知道把板子压下去。**这个就是 Curriculum Learning 的概念。**

---

## 11. Reverse Curriculum Generation

老师说当然 Curriculum learning 这边**有点 ad hoc**：需要人当作老师，去为机器设计它的课程。有一个**比较 general 的方法叫做 Reverse Curriculum Generation**，可以用一个比较通用的方法来帮机器设计课程。

![Reverse Curriculum Generation：Given a goal state s_g](slides/24_reverse_goal_state.webp)

**第一步：给定目标状态。** 假设一开始有一个 state $s_g$，这是 **goal state**，也就是**最后最理想的结果**。屏幕：**“Given a goal state $s_g$.”**

- 如果是拿刚才那个板子和柱子的例子，**把板子放到柱子里面**就叫做 goal state，这样就已经完成了；
- 或者训练一个机械臂抓东西，**抓到东西以后**叫做 goal state。

![在 s_g 周围采样若干黑色的 s_1](slides/25_reverse_sample_s1.webp)

**第二步：根据 goal state 去找其他 state。** 这些其他的 state 跟 goal state 是**比较接近的**。图中绿色点是 $s_g$，周围的黑色点是采样出来的状态，其中一个标为 $s_1$。屏幕：**“Sample some states $s_1$ ‘close’ to $s_g$”**。

举例来说，如果是让机器抓东西的例子，机械臂可能还没有抓到东西，但是它离 goal state 很近，这些跟 goal state 很近的 state 叫做 $s_1$。

**至于什么叫做“近”，这个就麻烦了：这是 case dependent 的**，要根据 task 来 design 怎么从 $s_g$ sample 出 $s_1$。如果是机械臂的例子，可能就比较好想；其他例子可能就比较难想。

![从各个 s_1 出发的蓝色轨迹汇向 s_g](slides/26_reverse_trajectories_reward.webp)

**第三步：从这些 $s_1$ 开始做互动**，看它能不能够达到 goal state $s_g$。图中蓝色曲线是从周围各个黑色起点出发、最终到达绿色 $s_g$ 的轨迹。每一个起始 state 跟环境做互动的时候，都会得到一个 reward $R$。讲义中这一步的说明是：**“Start from states $s_1$, each trajectory has reward $R(s_1)$”**。

![删除 reward 过大或过小的 s_1](slides/27_reverse_delete_extremes.webp)

**第四步：把 reward 特别极端的 case 去掉。** 屏幕：**“Delete $s_1$ whose reward is too large (already learned) or too small (too difficult at this moment)”**。

reward 特别极端的 case，意思是那些 case **太简单，或者是太难**：

- **reward 如果很大**，代表这个 case **太简单了**，就不用学了，因为机器已经会了，它可以得到很大的 reward；
- **reward 如果太小**，代表这个 case **太难了**，依照机器现在的能力，这个课程太难了，它学不会，所以就不要学这个。

所以**只找一些 reward 适中的 case**。当然，**什么叫做适中，这个就是要调的参数**。

![在保留下来的 s_1 周围采样橙色的 s_2，并从 s_2 出发](slides/28_reverse_sample_s2.webp)

**第五步：再根据这些 reward 适中的 case，去 sample 出更多的 state。** 屏幕：**“Sample $s_2$ from $s_1$, start from $s_2$”**。图中橙色点是新采样出来的状态，其中右侧一个标为 $s_2$；蓝色轨迹从更远的起点出发到达 $s_g$。

假设一开始东西在这里、机械臂在这边，可以抓得到以后，接下来**就再离远一点**，看看能不能抓得到；又抓得到以后，**再离远一点**，看看能不能抓得到。**这个方法很直觉，但是它是一个有用的方法。**

老师口播称它为 **Reverse Curriculum learning**。约 23:00 有人提问为什么叫 reverse，老师回答：**因为它是从 goal state 去反推**，原来的目标是长这个样子，我们从目标去反推，所以这个叫做 reverse。

---

## 12. Hierarchical RL：分层强化学习

![分节页：Sparse Reward / Hierarchical Reinforcement Learning](slides/29_section_hierarchical_rl.webp)

老师说刚才讲的是 Curriculum learning，就是要为机器规划它学习的顺序。最后要讲的一个 tip 叫做 **Hierarchical Reinforcement Learning**，也就是**有阶层式的 reinforcement learning（分层强化学习）**。

**所谓阶层式的 reinforcement learning**：**我们有好几个 agent**，有一些 agent 负责比较 **high-level** 的东西，**它负责订目标**；订完目标以后，**再分配给其他的 agent 去把它执行完成**。

**这样的想法其实也是很合理的**，因为人在一生之中，**并不是时时刻刻都在做决定**。举例来说，假设想要写一篇 paper：先想个点子，想完以后还要跑实验，跑完实验以后还要写，写完以后还要去发表。

**每一个动作下面又还会再细分**：例如怎么跑实验？要先 collect data，collect 完 data 以后要再 label，要弄一个 network，然后又 train 不起来，要 train 很多次，重新 design network 架构好几次，最后才把 network train 起来。

所以要完成一个很大的 task 的时候，**我们并不是从非常底层的那些 action 开始想起**，**我们其实是有个 plan**：先想如果要完成这个最大的任务，接下来要拆解成哪些小任务，每一个小任务要再怎么拆解成小小的任务。**这是人类做事情的方法。**

**写书的例子**：叫你直接写一本书可能很困难；但叫你先把一本书拆成好几个章节，每个章节拆成好几段，每一段又拆成好几个句子，每一个句子又拆成好几个词汇，这样可能就比较写得出来。**这个就是阶层式的 reinforcement learning 的概念。**

![Hierarchical RL：校長 provide goal，教授 provide subgoal，菸酒生 action；右上角“下面這個例子純屬虛構，跟真實的狀況完全不同”](slides/30_hrl_three_agents.webp)

这里老师随便举一个“好像可能不恰当”的例子：**假设校长跟教授跟研究生通通都是 agent**。屏幕右上角注明：**“下面這個例子純屬虛構，跟真實的狀況完全不同”**。三个方块分别写着：**校長 — provide goal**，**教授 — provide subgoal**，**菸酒生 — action**（屏幕写“菸酒生”，口播说“研究生”）。

假设 reward 是**只要进入百大就可以得到 reward**。

![校长提出目标（笔记本与论文图），教授提出子目标（实验装置图），最底层执行 action](slides/31_hrl_goal_subgoal_flow.webp)

- 假设要进入百大，**校长就要提出愿景**，告诉其他的 agent 现在要达到什么样的目标。校长的愿景可能是：**教授每年都要发三篇期刊**。
- 这些 agent 都是有阶层式的，所以上面的 agent **不真的做事，它的动作就是提出愿景**，然后把愿景传给下一层的 agent。
- 下一层的 agent 把这个愿景吃下去；如果它下面还有其他人，它就会**提出新的愿景**。例如校长要教授发期刊，但是其实教授自己也是不做实验的，所以教授也只能叫下面的“苦命研究生”做实验：**教授就提出愿景、做出实验的规划，研究生才是真的去执行这个实验的人**。
- 然后真的把实验做出来，**最后大家就可以得到 reward**。

老师自己说这个例子其实有点差：因为真实的情况是，**校长其实不会管这些事情**，校长并不会管教授有没有发期刊；而且**发期刊跟进入百大其实关系也不大**；更退一步说，“我们现在是没有校长的”，所以显然这不是指台大。**这是一个虚构的故事**，老师说是随便乱编的，没有很恰当。

![下层 agent 达不到目标时，上层 agent 会得到 penalty](slides/32_hrl_penalty.webp)

**学习的时候，其实每一个 agent 都会 learn**，它们整体的目标就是要达到最后的 reward。前面这些 agent 提出来的 actions 就是愿景；如果是玩游戏的话，它提出来的就是“我现在想要产生这样的游戏画面”，然后看下面的能不能做到这件事情。

上面的人就是提出愿景，但是**假设它提出来的愿景是下面的 agent 达不到的，那就会“被讨厌”**。举例来说，教授一直逼迫研究生做一些很困难的实验，研究生都做不出来的话，研究生就会跑掉，所以教授就会得到一个 **penalty**。

屏幕第一条：**“If lower agent cannot achieve the goal, the upper agent would get penalty.”**

所以，**如果下层的 agent 没有办法达到上层 agent 所提出来的 goal，上层的 agent 就会得到一个 negative reward**，因此它要**避免提出那些底下的 agent 做不到的愿景**。

**每一个 agent 都是吃上层 agent 所提出来的愿景当作输入**，然后决定它自己要产生什么输出。

![目标重标记：教授最后成了 YouTubers，就把上层给的原始目标也改成 YouTubers](slides/33_hrl_hindsight_youtuber.webp)

但是，**就算看到上面的愿景叫你做这件事情，最后也不见得做得到**。假设本来教授的目标是要写期刊，但是不知道怎么回事，他变成了一个 **YouTuber**（图中教授上方出现了两张 “YouTubers” 图片，红色箭头从教授指向其中一张）。

**这个 paper 里面的 solution，老师觉得非常有趣**，给大家做参考：本来的目标是要写期刊，但却变成 YouTuber，怎么办呢？**把原来的愿景改成“变成 YouTuber”就结束了**。Paper 里面就是这么做的。

**为什么这么做？** 因为虽然本来的愿景是要写期刊，但是后来变成 YouTube，**难道这些动作都浪费了吗？不是，这些动作是没有被浪费的**。我们就假设**本来的愿景其实就是要成为 YouTuber**，这样就知道成为 YouTuber 要怎么做了。

屏幕第二条：**“If an agent get to the wrong goal, assume the original goal is the wrong one.”**（如果 agent 到达了错误的目标，就假设原来的目标就是那个“错误”的目标。）

老师说细节就不讲了，让大家自己去研究一下 paper。**这是阶层式 RL 可以做得起来的 tip。** 右下角论文链接以 `https://arxiv.` 开头，后半部分被 EverCam 水印遮住。

---

## 13. Hierarchical RL 的真实例子：迷宫与单摆

![Hierarchical RL 实例：High-Level / Low-Level 时间线、迷宫格子与单摆](slides/34_hrl_examples_maze_pendulum.webp)

最后老师说这是真实的例子，给大家参考一下。实际上这里面做了一些比较简单的游戏。

**顶部示意图：High-Level 与 Low-Level 的时间尺度。**

- **High-Level**：下方标着时间步 **1、2、3、4、5**，第 1 格是蓝色，第 5 格是黄色；一支黑色箭头从第 1 格出发，跨过第 2、3 格指向第 4 格附近，另一支箭头从第 4 格指向黄色的第 5 格。
- **Low-Level**：分成两段，第一段标 **1、2、3**，第二段标 **3、4、5**；每段都是蓝色起点、灰色中间格、黄色目标，箭头逐步向右推进。
- 合起来看：**上层在较长的时间跨度上提出目标，下层在每个子目标之内逐步执行动作**。

**走迷宫（中间一排四格）：** 这是走迷宫，**蓝色是 agent**，蓝色的 agent 要走、走、走，走到**黄色的目标**。黑色十字形是墙。图中还有紫色和粉色的方块。

**单摆（下方一排三格）：** **单摆要碰到黄色的球**。

**愿景是什么？** 在这个 task 里面，**它只有两个 agent**：最底层的 agent 负责执行，决定要怎么走；还有一个**上层的 agent，负责提出愿景**。虽然实际上 general 而言可以用很多层，但是老师看 paper 的实验，主要是这样两层。

- 迷宫的例子里，**粉红色的点代表愿景**：上面这个 agent 告诉蓝色的 agent，“你现在的第一个目标是先走到这个地方”；蓝色的 agent 走到以后，再说新的目标是走到这里；走到以后，新的目标又在这里，接下来又跑到这边；**最后希望蓝色的 agent 就可以走到黄色的位置**。四格从左到右显示蓝色 agent 和粉色目标在迷宫不同位置的变化。
- 单摆这边也是一样：**粉红色的点代表目标，代表上层 agent 所提出来的愿景**。这个 agent 先摆到这边；接下来新的愿景又跑到这边，所以它又摆到这里；然后新的愿景又跑到上面，它又摆到上面；**最后就走到黄色的位置了**。三格从左到右显示单摆先斜向上、再摆向右侧，最后摆到上方靠近黄色球，粉色点是当时的目标。

**这个就是 hierarchical 的 Reinforcement Learning。**

---

## 14. 工程经验

1. **先判断 reward 是否 sparse。** 如果随机探索几乎不可能碰到成功状态（如机械臂拧螺丝、套板子），普通 RL 会一直拿到 0，学不到东西。先确认问题属于 sparse reward，再考虑本讲的技巧。
2. **Reward shaping 要小步引导，但要警惕“刷分”。** 人工奖励是引导手段，不是最终目标。机械臂套板子的例子说明，“离目标越近奖励越大”可能让机器学会从侧面撞柱子，而不是从上方套入。设计 shaping 后要**观察 agent 实际行为**，确认它没有钻奖励的空子。
3. **Shaping 系数需要调参，而且依赖领域知识。** VizDoom 表中的 -0.008、-0.05、9e-5 等都是调出来的；老师也说哪种 shaping 有用取决于 domain knowledge。建议把每个 shaping 项做成可配置参数，逐项比较它对最终任务成功率的影响。
4. **惩罚项可以塑造行为倾向。** “活着扣分”逼 agent 主动进攻，“待在原地扣分”逼 agent 出门找敌人，“掉血扣分”把远期的死亡惩罚提前。设计时要想清楚：不加这一项，agent 会钻什么空子？
5. **好奇心奖励要过滤无关的新奇。** 直接用“下一状态预测误差”当内在奖励，会让 agent 盯着树叶等不可预测但无意义的东西。ICM 的做法是在**与动作相关的特征空间**里算预测误差，用预测动作的 Network 2 训练特征提取器。
6. **ICM 单独训练、使用时固定。** Network 1 用交互数据另外训练；给 agent 计算内在奖励时把 ICM 固定住。实现时注意区分 ICM 的训练目标和 policy 的奖励信号。
7. **由简到难安排课程。** VizDoom 从 Class 0 到 Class 7，直接上 Class 7 学不起来；套板子任务可以从“板子已在柱子上，只需压下”开始，逐步把初始位置挪远。课程难度可以体现在敌人速度、血量，也可以体现在初始状态与目标的距离。
8. **Reverse Curriculum 自动筛选难度合适的起点。** 从目标状态出发反向扩展起始状态，丢掉 reward 过大（太简单）和过小（太难）的起点，只保留“适中”的；“近”的定义和“适中”的阈值都是需要按任务设计、调节的参数。
9. **分层结构把长任务拆成子目标。** 上层提出子目标，下层执行；下层达不到上层目标时给上层 penalty，避免上层提出不切实际的目标。
10. **目标重标记能利用“走错”的经验。** 下层实际到达了别的状态时，把原来的目标替换成实际到达的目标，这段经验仍然可以用来训练“如何到达某个目标”，不浪费数据。
11. **作业思路：先做基线再加技巧。** 作业 4-3 要求先实现 Actor-Critic，与作业 4-1、4-2 的结果比较，再自己选一个方法（例如 imitation learning 给示范，或本讲的 shaping、curiosity、curriculum）改进模型。

---

## 15. 数字核对与口播勘误

| 位置 | 屏幕内容 | 口播 / 说明 | 处理 |
| --- | --- | --- | --- |
| 孩子读书例子 | Take “Play”, $r_{t+1}=1, r_{t+100}=-100$；Take “Study”, $r_{t+1}=-1, r_{t+100}=100$ | 口播说“100 个小时之后” | 一致，按屏幕记录 |
| 孩子的 discount | 幻灯片无相关文字 | 口播说小孩“discount factor 很大”，所以不太在意未来的 reward | 按标准定义，折扣因子 $\gamma$ 越大越重视未来；这里口播的意思是小孩对未来的奖励打折很厉害 |
| 棒棒糖 | 划掉 $r_{t+1}=-1$，改为 $r_{t+1}=1$ | 读书的即时奖励变成 positive | 一致 |
| 机械臂拧螺丝 | 无数字 | 成功得到 **reward 1**，否则一直是 **0** | 按口播 |
| VizDoom 奖励表 | living **-0.008 / action**；health_loss **-0.05 / unit**；ammo_loss **-0.04 / unit**；health_pickup **0.04 / unit**；ammo_pickup **0.15 / unit**；dist_penalty **-0.03 / action**；dist_reward **9e-5 / unit distance**；列名 **FlatMap \| CIGTrack1** | 口播明确提到掉血扣 0.05 | 以屏幕为准，全部抄录 |
| 套板子课程起点 | 画面中蓝色板子已经套在柱子底部 | 字幕写成“板子就已经不在柱子上了” | 按画面与后续“只要往下压”的讲解，理解为板子已经在柱子上；字幕中的“不在”应为识别错误 |
| VizDoom 课程表 | Speed：0.2, 0.2, 0.4, 0.4, 0.6, 0.8, 0.8, 1.0；Health：40, 40, 40, 60, 60, 60, 80, 100（Class 0–7） | 课程 0 到课程 7 | 一致 |
| ICM 总奖励 | 加 ICM 前 $R(\tau)=\sum_{t=1}^{T} r_t$；加 ICM 后 $R(\tau)=\sum_{t=1}^{T} r_t + r_t^i$ | 口播说 total reward 不只是 $r$，还有 $r^i$ | 一致 |
| ICM 输入 | 屏幕第一个 ICM 接收 $s_1, a_1, s_2$ | 口播一度说“根据 $s_1, a_1, a_2$” | 口误，应为 $s_1, a_1, s_2$ |
| ICM Network 2 标注 | Network 2 下方箭头先指向 $a_t$，再经双向箭头连到下方的 $\hat{a}_t$ | 老师说 $a_t$ 和 $\hat{a}_t$ 应该反过来：预测出来的用 hat，真正的没有 hat | **幻灯片标注写反**，按老师口播理解 |
| Reverse curriculum | 口播说“gold state” | 屏幕写作 $s_g$，goal state | 以屏幕为准写 goal state |
| Hierarchical RL 人物 | 屏幕第三个方块写 **菸酒生** | 口播说“研究生” | 以屏幕为准记录为“菸酒生”，并注明口播为“研究生” |
| Hierarchical RL 链接 | 右下角 `https://arxiv.` 之后被 EverCam 水印遮住 | — | 只记录可见部分 |
| VizDoom 链接 | 右上 `https://openreview.net/forum?id=Hk3mPK5gg&noteId=Hk3mPK5gg` | — | 完整可见 |
| Curiosity 链接 | `https://arxiv.org/abs/1705.05363` | — | 完整可见 |

---

## 16. 本讲关键链接速查

| 内容 | 链接 |
| --- | --- |
| 本讲视频 | https://www.youtube.com/watch?v=-5cCWhu0OaM |
| VizDoom reward shaping / curriculum 论文（OpenReview） | https://openreview.net/forum?id=Hk3mPK5gg&noteId=Hk3mPK5gg |
| Curiosity-driven Exploration（ICM） | https://arxiv.org/abs/1705.05363 |
| Hierarchical RL 论文 | 屏幕只显示 `https://arxiv.` 开头，其余被水印遮住 |

---

## 17. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 标题页，引入 sparse reward |
| 00:28 | 机械臂拧螺丝例子：随机探索几乎不可能成功 |
| 01:27 | 人类能在 sparse reward 下学习 |
| 01:59 | 作业 4-3：Actor-Critic 比较，并自选方法改进 |
| 02:50 | 三个方向，先讲 reward shaping |
| 03:24 | Reward Shaping 分节 |
| 03:26 | 孩子玩与读书的例子，棒棒糖 |
| 05:12 | VizDoom 人工奖励表 |
| 约 07:50 | 机械臂套板子：“靠近就给奖励”失败，需要 domain knowledge |
| 09:00 | Curiosity-driven reward，ICM |
| 10:26 | ICM 原始设计：预测误差 |
| 12:56 | 原始 ICM 的问题：俄罗斯轮盘、树叶飘动 |
| 14:05 | 特征提取器与 Network 2 |
| 15:36 | 老师指出 $a_t$ 与 $\hat{a}_t$ 标注应互换 |
| 16:38 | 课间休息 |
| 17:06 | Curriculum Learning |
| 18:23 | VizDoom Class 0–7 课程表 |
| 19:03 | 套板子任务的由简到难 |
| 20:05 | Reverse Curriculum Generation |
| 23:06 | 为什么叫 reverse：从 goal state 反推 |
| 23:18 | Hierarchical RL |
| 24:58 | 校长、教授、研究生的虚构例子 |
| 26:41 | 下层达不到目标时上层得到 penalty |
| 27:58 | 目标重标记：变成 YouTuber |
| 28:48 | 迷宫与单摆实例 |
| 30:11 | 结束 |
