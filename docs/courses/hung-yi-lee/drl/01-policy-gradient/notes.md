# DRL Lecture 1: Policy Gradient (Review)

| 项目 | 内容 |
| --- | --- |
| 课程 | 李宏毅（Hung-yi Lee）深度强化学习 DRL |
| 视频 | [DRL Lecture 1: Policy Gradient (Review)](https://www.youtube.com/watch?v=z95ZYgPgXOY) |
| 播放列表 | [DRL](https://www.youtube.com/playlist?list=PLJV_el3uVTsODxQFgzMzPLa16h6B8kWM_) |
| 时长 | 约 45 分 49 秒 |
| 语言 | 中文口播，英文幻灯片 |
| 字幕来源 | YouTube 上的繁体中文字幕轨（zh-TW），本文整理为简体中文；专有名词与数字以屏幕画面为准 |

本集是 PPO（Proximal Policy Optimization，近端策略优化）这一系列讲解的开场：**先复习 Policy Gradient（策略梯度）**，把后面从 on-policy 改成 off-policy、再加约束得到 PPO 所需要的公式、实现方式和两个技巧（baseline、合适的 credit）讲清楚。

## 目录

1. [课程定位：从 Policy Gradient 到 PPO](#1-课程定位从-policy-gradient-到-ppo)
2. [两个演示：DeepMind 与 OpenAI](#2-两个演示deepmind-与-openai)
3. [强化学习的三个组成部分](#3-强化学习的三个组成部分)
4. [Actor 的策略：策略网络](#4-actor-的策略策略网络)
5. [例子：玩电子游戏，episode 与 total reward](#5-例子玩电子游戏episode-与-total-reward)
6. [Trajectory 及其概率](#6-trajectory-及其概率)
7. [奖励函数与期望奖励](#7-奖励函数与期望奖励)
8. [Policy Gradient 的推导](#8-policy-gradient-的推导)
9. [采样、更新与训练循环](#9-采样更新与训练循环)
10. [实现：把强化学习当成分类问题](#10-实现把强化学习当成分类问题)
11. [Tip 1：加一个 baseline](#11-tip-1加一个-baseline)
12. [Tip 2：给每个动作合适的 credit](#12-tip-2给每个动作合适的-credit)
13. [折扣因子与 Advantage Function](#13-折扣因子与-advantage-function)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)

---

## 1. 课程定位：从 Policy Gradient 到 PPO

片头是台湾大学人工智能中心的标题卡，随后老师开场。

![PPO 标题页与本系列路线：Policy Gradient → On-policy → Off-policy → Add constraint](slides/01_ppo_title_roadmap.webp)

- **[00:36]** 这一堂要讲的是 **policy gradient 的进阶版**，技术名称是 **Proximal Policy Optimization (PPO)**。
- **[00:47]** 老师强调 PPO 的地位：幻灯片副标题写着 **“default reinforcement learning algorithm at OpenAI”**，也就是 OpenAI 把这个方法当作他们的**默认强化学习算法**。所以**如果要自己实现强化学习，PPO 也许是第一个可以尝试的方法**。
- **[01:06]** 本集先帮大家**复习 Policy Gradient**。老师提醒这部分可能讲得比较快，**有问题可以直接举手打断**。
- **[01:16]** 后面的路线：原来的 policy gradient 是 **on-policy** 的方法；之后讲怎么从 on-policy 变成 **off-policy**，以及 on-policy、off-policy 分别是什么；**从 on-policy 变成 off-policy 以后，再加一些约束（constraint），就变成了 PPO**。
- 幻灯片底部用三个方框画出这条路线：**Policy Gradient** → **On-policy → Off-policy** → **Add constraint**。

**[01:33]** 老师先放两个演示，一个来自 **DeepMind**，一个来自 **OpenAI**，两家**都有一篇 PPO 的 paper**。老师说 **DeepMind 先发表**，时间他记得是**前一年的 7 月初**；他补充一个典故：John Schulman 在写 paper 之前，曾在一个 Nice 的 tutorial 里提到 PPO，DeepMind 的文章引用了这个 Nice tutorial 的视频链接；**几天之后**，OpenAI 放出了自己的 PPO paper。

## 2. 两个演示：DeepMind 与 OpenAI

### 2.1 DeepMind：教自己学会走路

幻灯片标题 **DeepMind**，右上角链接 **https://youtu.be/gn4nRCC9TwQ**。视频来自 TECH INSIDER，画面是仿真环境里的人形、多足等模型。

![DeepMind 演示开头，字幕 “It might look goofy …”](slides/02_deepmind_demo_goofy.webp)

演示中依次出现的字幕（按出现顺序整理）：

- “It might look goofy …” / “… but this animation shows something pretty amazing”
- “This is Google's DeepMind AI teaching itself how to walk”
- “Every motion the stick figure is making …” / “… it taught itself”
- “The model was given virtual sensors” / “Which tell it information about its orientation” / “Along with info about other objects around it”
- “Programmers incentivised it to go from point A to point B” / “But that's it”
- “The AI was never shown what walking looks like” / “This is what it came up with”
- “It can run over rough terrain” / “Hoist itself up and over obstacles” / “And keep its balance while being pushed around”
- “It doesn't always work out” / “But mistakes help it learn”
- “The AI worked with three different models” / “The four-legged model was especially efficient at jumping” / “The humanoid model had an interesting take on walking” / “Maybe it knows something we don't!”
- 片尾字幕：Producer David Anderson @DavidAndersonTV；Sources DeepMind。

![DeepMind 演示：模型获得关于周围其他物体的信息](slides/03_deepmind_demo_objects_around.webp)

![DeepMind 演示：摔倒等失误帮助它学习](slides/04_deepmind_demo_mistakes_help_it_learn.webp)

要点：**模型只被给予虚拟传感器**（告诉它自身朝向，以及周围其他物体的信息），程序员**只奖励它从 A 点走到 B 点**，**从来没有给它看过走路是什么样子**，步态是它自己摸索出来的。它能在崎岖地面奔跑、翻越障碍、被推时保持平衡；失败的动作也帮助它学习。演示用了**三种不同的模型**。

**[04:40]** 老师评价：要让机器人学会走路是很难的，这个结果很厉害。

### 2.2 OpenAI：在球场上找红球

幻灯片标题 **OpenAI**，右上角链接 **https://blog.openai.com/openai-baselines-ppo/**（画面上换行显示为 “o / penai-baselines-ppo/”）。

![OpenAI 演示：人形机器人在绿色球场上奔跑](slides/05_openai_demo_kick_and_defend.webp)

![OpenAI 演示：机器人被撞倒在地](slides/06_openai_demo_fallen.jpg)

**[04:50]** 老师讲解 OpenAI 的演示：机器人在球场上**寻找并吃掉红球**，同时**白球会来攻击它**；它**被撞倒之后，会学会自己站起来**，然后继续去找红球。老师开玩笑说这个演示讲的也是人生（字幕在此处标注“以下部分省略”）。

## 3. 强化学习的三个组成部分

![章节页：Policy Gradient (Review)](slides/07_policy_gradient_review_title.webp)

**[06:00]** 进入正题：**复习 policy gradient**，PPO 是它的一个变体。

![Basic Components：Actor、Env、Reward Function；Env 与 Reward Function 上方标注 “You cannot control”](slides/08_basic_components_cannot_control.webp)

**[06:09]** 强化学习有 **3 个组成部分**：**Actor**、**Environment（Env）**、**Reward Function**。

| 场景 | Actor | Env | Reward Function |
| --- | --- | --- | --- |
| Video Game | 摇杆（控制左、右、开火） | 游戏主机（控制画面、怪兽移动） | **Get 20 scores when killing a monster**（打死一只怪兽得 20 分） |
| Go | **AlphaGo**（决定下在哪里） | 对手 | **The rule of GO**（围棋规则） |

- **电子游戏（对应作业 HW 4-1）**：Actor 负责控制摇杆，决定向左、向右或开火；Environment 是游戏主机，决定画面怎么变、怪兽怎么移动；Reward Function 给出分数，例如打死一只怪兽得 **20 分**。
- **围棋**：Actor 是 AlphaGo，决定下一步下在哪里；Environment 是对手；Reward 由围棋规则决定，**赢了 +1，输了 −1**。

**[07:06]** 幻灯片在 **Env** 和 **Reward Function** 上方括起来写 **“You cannot control”**，Actor 上方是一个带问号的机器人。老师强调：**环境和奖励函数在学习开始之前就已经固定**，你**不能控制**它们；**唯一能调整的是 Actor（也就是 policy）**，目标是让得到的 reward 越大越好。

## 4. Actor 的策略：策略网络

![Policy of Actor：策略 π 是带参数 θ 的网络](slides/09_policy_of_actor.webp)

**[07:33]** 策略（policy）是**把外部输入映射到动作**的东西。幻灯片要点：

- **Policy π is a network with parameter θ**：用深度学习时，策略 π 是一个**神经网络**，参数记为 **θ**。
- **Input: the observation of machine represented as a vector or a matrix**：输入是机器看到的观测，表示成向量或矩阵，例如游戏画面的像素。
- **Output: each action corresponds to a neuron in output layer**：输出层中**每个动作对应一个神经元**。

老师补充：**策略能看到什么，会影响它好不好训练**。比如可以只看当前画面，也可以用 RNN 把从游戏开始到现在的所有画面都当作输入，后者更难。作业 HW 4-1 中助教会给出哪些观测有用的提示。

![策略网络输出各动作的分数：left 0.7、right 0.2、fire 0.1](slides/10_policy_network_action_scores.webp)

**[08:57]** 具体例子：输入是 **pixels**，经过网络后输出三个动作的分数：

| 动作 | 分数（当作概率） |
| --- | --- |
| left | **0.7** |
| right | **0.2** |
| fire | **0.1** |

幻灯片把这些输出标为 **“Score of an action”**，并写 **“Take the action based on the probability.”**。也就是说，**网络输出的分数被当作概率，Actor 按这个概率分布去采样动作**：有 70% 的概率向左，20% 的概率向右，10% 的概率开火。**策略是随机的，不是每次都选分数最高的动作。**

## 5. 例子：玩电子游戏，episode 与 total reward

![开始观测 s1，动作 a1 为 “right”，得到 reward r1 = 0](slides/11_game_start_s1_right_r1.webp)

**[09:59]** 交互过程：

1. 游戏开始时看到画面 **s₁**（Start with observation s₁）。
2. Actor 选择动作 **a₁：“right”**。
3. 得到奖励 **Obtain reward r₁ = 0**。

**[10:53]** 老师说明记号：有的文献把第一次得到的奖励叫 r₂，**叫 r₁ 或 r₂ 都可以**。

![观测 s2，动作 a2 为 “fire”，得到 reward r2 = 5（kill an alien）](slides/12_game_s2_fire_r2.webp)

4. 画面变成 **Observation s₂**。
5. Actor 选择 **Action a₂：“fire”**，可能打死一只外星人，幻灯片标注 **(kill an alien)**。
6. 得到 **Obtain reward r₂ = 5**。

![多回合后 Game Over，一个 episode 的 total reward R = Σ r_t](slides/13_game_episode_total_reward.webp)

**[11:30]** 游戏一直进行下去，直到**环境决定游戏结束**，例如飞船被摧毁（**Game Over (spaceship destroyed)**），或者所有怪兽都被消灭。最后一步有 **Action a_T**、**Obtain reward r_T**。

- **一整场游戏叫做一个 Episode**：幻灯片写 **“This is an episode.”**
- **Total reward**：**R = Σ_{t=1}^{T} r_t**，即把这一场里每一步得到的奖励加起来。
- 右下角橙色框写着 “We want the total reward …”，后半句被录像水印遮住；结合老师的口播，**Actor 存在的目的，就是想办法让它能得到的 reward 越大越好**。

## 6. Trajectory 及其概率

![Actor、Environment 的交互链与 Trajectory 定义](slides/14_actor_env_trajectory.webp)

**[11:52]** 用图形看交互：

- **Environment 可以看成一个函数**（游戏主机可能是基于规则的程序）。
- 环境给出 **s₁**；Actor 看到 s₁ 后输出 **a₁**；环境根据 a₁ 给出 **s₂**；Actor 输出 **a₂**；环境给出 **s₃**……一直到停止。
- 这一串 s 和 a 组成的序列叫做 **Trajectory（轨迹）**：

$$
\tau = \{s_1, a_1, s_2, a_2, \cdots, s_T, a_T\}
$$

![给定 θ 时轨迹 τ 的概率](slides/15_trajectory_probability.webp)

**[12:54]** **给定参数 θ，可以计算某一条轨迹出现的概率**：

$$
p_\theta(\tau) = p(s_1)\, p_\theta(a_1 \mid s_1)\, p(s_2 \mid s_1, a_1)\, p_\theta(a_2 \mid s_2)\, p(s_3 \mid s_2, a_2) \cdots
$$

$$
= p(s_1) \prod_{t=1}^{T} p_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
$$

逐步理解：

- **p(s₁)**：初始画面出现的概率。
- **p_θ(a₁ | s₁)**：在 s₁ 下采取 a₁ 的概率，**由策略 θ 决定**，因为策略的输出是一个分布，Actor 从中采样。
- **p(s₂ | s₁, a₁)**：在 s₁ 采取 a₁ 之后出现 s₂ 的概率。老师特别说明：**幻灯片写的条件里有 a₁，但实际上 s₂ 同时取决于 a₁ 和 s₁**，因为前后画面是相关的。
- 这个状态转移**可能是随机的，也可能不是，取决于环境**。如果环境是确定的，找到一条路径就能赢，游戏会很无聊；**游戏通常带有随机性**，即使上一个画面和动作相同，下一个画面也可能不同。

**[14:50]** 因此轨迹概率由两部分组成：

- **环境的行为 p(s_{t+1} | s_t, a_t)**：**不受我们控制**；
- **Actor 的行为 p_θ(a_t | s_t)**：**可以控制**。

**Actor 的行为不同，各条轨迹出现的概率就不同。**

## 7. 奖励函数与期望奖励

![奖励函数：由 (s, a) 得到 r，总奖励 R(τ) = Σ r_t](slides/16_reward_function_total_reward.webp)

**[15:49]** 第三个角色是 **Reward Function**：给定状态和动作，返回一个分数。

- (s₁, a₁) → **r₁**
- (s₂, a₂) → **r₂**

把这些小写的 r 加起来，就是大写的 R，写成轨迹的函数：

$$
R(\tau) = \sum_{t=1}^{T} r_t
$$

![Actor 被标注 “updated”，期望奖励的定义](slides/17_expected_reward.webp)

**[16:27]** 我们要**调整 θ，让 R 变大**。幻灯片在两个 Actor 上标了 **“updated”**。但 **R 是随机变量**：Actor 在给定状态下采取的动作是随机采样的，环境给出的观测也可能是随机的。所以要计算的是**给定 θ 时 R 的期望**：

$$
\bar{R}_\theta = \sum_\tau R(\tau)\, p_\theta(\tau) = E_{\tau \sim p_\theta(\tau)}[R(\tau)]
$$

- 第一种写法：**枚举所有可能的轨迹 τ**，把每条轨迹的总奖励 R(τ) 乘以它出现的概率 p_θ(τ)，再求和。
- 第二种写法：从 p_θ(τ) 中采样 τ，求 R(τ) 的期望。

幻灯片右下角有一个向上的箭头，表示希望把期望奖励往上推。

## 8. Policy Gradient 的推导

**[18:16]** 要**最大化期望奖励**，用的是 **gradient ascent（梯度上升）**，不是梯度下降：**更新时是加上梯度，而不是减去梯度**。因此需要求 R̄_θ 的梯度。老师说这部分和之前讲 GAN 生成序列时的推导一样，所以讲得比较快。

![Policy Gradient：对期望奖励求导，并指出 R(τ) 不必可微](slides/18_gradient_of_expected_reward.webp)

$$
\bar{R}_\theta = \sum_\tau R(\tau) p_\theta(\tau), \qquad \nabla \bar{R}_\theta = ?
$$

$$
\nabla \bar{R}_\theta = \sum_\tau R(\tau)\, \nabla p_\theta(\tau) = \sum_\tau R(\tau)\, p_\theta(\tau)\, \frac{\nabla p_\theta(\tau)}{p_\theta(\tau)}
$$

**[18:51]** **只有 p_θ(τ) 与 θ 有关**，所以梯度只作用在 p_θ 上；**R(τ) 不需要对 θ 求导**。幻灯片写：**“R(τ) do not have to be differentiable. It can even be a black box.”** 老师举例：在 GAN 里，R 相当于 discriminator，它也可以是不可微的。

第二步是**在分子和分母上同时乘以 p_θ(τ)**，这样就把 ∇p_θ(τ) 变成了 ∇p_θ(τ)/p_θ(τ)。

![Policy Gradient 完整推导：log 技巧、期望、采样近似，以及按时间步展开](slides/19_policy_gradient_derivation.webp)

**[19:21]** 利用 **∇p_θ(τ)/p_θ(τ) = ∇ log p_θ(τ)**。幻灯片右侧蓝框给出要记住的恒等式：

$$
\nabla f(x) = f(x)\, \nabla \log f(x)
$$

于是：

$$
\nabla \bar{R}_\theta = \sum_\tau R(\tau)\, p_\theta(\tau)\, \nabla \log p_\theta(\tau) = E_{\tau \sim p_\theta(\tau)}[R(\tau)\, \nabla \log p_\theta(\tau)]
$$

前面的 p_θ(τ) 把求和变成了对 τ ∼ p_θ(τ) 的期望。

**[20:29]** **期望无法精确计算**，所以**采样 N 条轨迹**，算出每一条的值再平均：

$$
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} R(\tau^n)\, \nabla \log p_\theta(\tau^n)
$$

**[20:50]** 再把 log p_θ(τ) 展开。由第 6 节，p_θ(τ) 里有**环境项**和 **agent 项**；**环境项与 θ 无关，求导后为 0**，取对数后只剩下各步动作的对数概率：

$$
\nabla \bar{R}_\theta = \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n)\, \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

其中上标 n 表示第 n 条轨迹，T_n 是第 n 条轨迹的长度。

**[21:27]** 直觉：**如果在状态 s_t 执行动作 a_t 之后，整条轨迹得到的奖励是正的，就提高在 s_t 采取 a_t 的概率；如果是负的，就降低这个概率。** R(τ^n) 就是乘在 ∇log 概率前面的权重。

## 9. 采样、更新与训练循环

![Gradient ascent 更新公式](slides/20_gradient_ascent_update.webp)

**[22:12]** 实现时用梯度上升更新参数：

$$
\theta \leftarrow \theta + \eta\, \nabla \bar{R}_\theta
$$

- **η 是 learning rate**，需要自己调整；
- 优化器可以用 **ADAM、RMSprop** 等。

这一页上半部分就是上面的更新式和采样梯度，下半部分开始画实现图。

![训练循环：在给定策略下收集数据，再更新模型](slides/21_pg_training_loop.webp)

**[22:41]** 数据怎么来：

1. 用**当前的 agent θ** 去玩游戏（左侧框标题 **“Given policy π_θ”**）。
2. 记录第 1 场游戏 τ¹ 的 (s₁¹, a₁¹)、(s₂¹, a₂¹)……以及这一场最后的分数 **R(τ¹)**。因为有随机性，**同样是 s₁，不一定每次都采取 a₁**。
3. 再玩第 2 场 τ²，得到 (s₁², a₁²)、(s₂², a₂²)……和 **R(τ²)**。
4. 收集到很多 **(s, a) 对以及对应游戏的奖励**后，代入梯度：每一对的 **log p_θ(a | s)** 求梯度，**乘以那一场游戏的奖励 R**。
5. 更新模型（**Update Model**），然后**重新收集数据（Data Collection）**，如此循环。图上两个弧形箭头把左边的数据框和右边的更新框连成一个环。

注意幻灯片数据框里，同一条轨迹的每一个 (s, a) 后面写的都是**同一场游戏的总奖励** R(τ¹) 或 R(τ²)，这正是后面 Tip 2 要改进的地方。

![数据框下出现红色标注 “only used once”](slides/22_data_only_used_once.webp)

**[25:05]** 老师指出：**一般的 policy gradient 中，采样到的数据只用一次**，幻灯片用红字写 **“only used once”**。更新之后这批数据就丢掉，要再更新就得重新采样。**这个问题会在后面解决**：把 on-policy 变成 off-policy，进而得到 PPO。

## 10. 实现：把强化学习当成分类问题

![Implementation：把强化学习看作分类问题，目标动作为 left，目标 1、0、0](slides/23_implementation_as_classification.webp)

**[25:22]** 实现细节：**把强化学习当成分类问题（Consider as classification problem）**。老师说大家都会用 TensorFlow 实现 MNIST 分类（提到电机营）。分类问题是：输入一张图片，输出 10 个类别之一，需要输入和输出的配对数据。

**[26:17]** 对应到强化学习：

- **状态 s_t^n 就是分类器的输入**，和图像分类的输入一样；
- **类别就是动作**：第 1 类 left，第 2 类 right，第 3 类 fire；
- **训练数据来自采样**。如果在某个状态下采样到的动作是 a，就**把 a 当作正确答案（ground truth）**。
- 图中采样到的动作是 **a_t^n = left**，所以三个输出的目标分别是 **left → 1，right → 0，fire → 0**。
- 注意：**采样到 left，并不代表 left 当时的概率是最高的**。训练相当于告诉网络：看到这个状态，就往左走。
- 右上角黄色标签 **s_t^n  a_t^n  R(τ^n)** 表示一条训练样本由状态、动作和该场游戏的总奖励组成。

![分类目标与强化学习目标的对比，两者都经 TF、pyTorch 得到梯度](slides/24_classification_vs_rl_objective.webp)

**[27:33]** 分类问题的目标是**最小化交叉熵，等价于最大化对数似然**。在 TensorFlow 里有现成的 loss，调用一个函数即可，然后由框架算梯度。分类目标写成最大化形式：

$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \log p_\theta(a_t^n \mid s_t^n)
\;\xrightarrow{\text{TF, pyTorch}\ \cdots}\;
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

**[28:38]** 强化学习与分类的差别：**把原来的 loss 乘上一个权重，这个权重就是 reward**。而且**不是 (s, a) 当时立刻得到的奖励，而是整场游戏的总奖励 R**。每一个训练样本都乘上它所在那一场的 R：

$$
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n)\, \log p_\theta(a_t^n \mid s_t^n)
\;\longrightarrow\;
\frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} R(\tau^n)\, \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

然后交给 **TensorFlow 或 PyTorch** 自动计算梯度。页面顶部同时列出了更新式 θ ← θ + η ∇R̄_θ 和采样梯度。

本集画面上没有出现代码文件，实现部分是用上面这组“分类目标 vs. 加权目标”的公式说明的。

## 11. Tip 1：加一个 baseline

![Tip 1：奖励可能总是正的；理想情况下各动作的概率都上升但幅度不同](slides/25_baseline_ideal_case.webp)

**[29:36]** 第一个技巧：**Add a Baseline**。

直觉上，整场游戏的奖励为正，就提高相应动作的概率；为负，就降低。但**很多游戏的奖励总是正的**。幻灯片框中写：**“It is possible that R(τ^n) is always positive.”**

老师举例：作业 HW 4-1 是一个类似乒乓球的简单游戏，**分数在 0 到 21 之间，不会是负的**，所以 **R 总是正的**。如果直接套公式，就会告诉模型**把每一个被采样到的动作的概率都提高**，这听起来很奇怪。

**[30:49]** **理想情况下这不一定是问题**，因为虽然都是正的，**大小不同**：有时得 20 分，有时得 0 分。假设有三个动作 a、b、c，图上标为 **Ideal case**：

- 三根蓝色柱子表示当前概率，**b 最高，a 居中，c 最矮**；
- 三根柱子上都有绿色向上箭头，**b 的箭头最高，a 次之，c 最低**，表示三个动作的 log 概率都被提高，但权重 R 不同：**权重小的上升得少，权重大的上升得多**。

![采样情况下，没被采样到的动作 a 的概率反而下降](slides/26_baseline_sampling_problem.webp)

因为输出是概率（右侧写 **“It is probability …”**），概率之和为 1，归一化之后，**上升得少的动作实际上会下降，上升得多的动作仍然上升**。理想情况下右图中 a、b 的柱子较高且接近，c 较矮。

**[31:58]** 但**实际是采样，不是完整的期望**。有些动作可能**从来没有被采样到**。在某个状态下有 a、b、c 三个动作，可能只采样到 b 或 c，**没有采样到 a**（图上 a 标红 **“Not sampled”**）。如果奖励全是正的，被采样到的 b、c 概率上升，归一化后**没被采样到的 a 的概率就会下降**，即使 a 并不差，**只是运气不好没被采样到**。这就是问题。

![baseline 公式：权重改为 R(τ^n) − b，b ≈ E[R(τ)]](slides/27_baseline_formula.webp)

黄色框总结：**“The probability of the actions not sampled will decrease.”**

**[33:06]** 解决办法：**希望奖励不要总是正的**。从奖励中**减去一个 baseline b**，让 **(R − b)** 可正可负：

$$
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \big(R(\tau^n) - b\big)\, \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

- 如果 **R(τ^n) > b**，提高该状态采取该动作的概率；
- 如果 **R(τ^n) < b**，**即使 R 是正的，只要它比较小**，也**降低**该状态采取该动作的概率。

**[33:58]** b 怎么设：**可以自己定**。最简单的方法是**取奖励的期望（平均）作为 b**，幻灯片写：

$$
b \approx E[R(\tau)]
$$

也可以用其他方法。实现时**持续记录每次得到的 R(τ)，计算目前为止的平均值作为 b**，这样 ∇log 概率前面的权重**有时为正、有时为负**。

## 12. Tip 2：给每个动作合适的 credit

![Tip 2：同一场游戏中的每个 (s, a) 都乘上相同的整场总奖励](slides/28_credit_whole_episode_reward.webp)

**[34:51]** 第二个技巧 **Assign Suitable Credit**，老师说这个在之前的机器学习课程里没有讲，前面的内容讲过。

原来的权重是 (R(τ) − b)。**同一场 episode 里所有的 state-action pair 都乘上同一个权重**，这是**不公平的**：一场游戏里有的动作好、有的动作坏。**最后结果好，不代表每一个动作都是对的；结果不好，也不代表每一个动作都是错的。** 我们希望**不同的动作有不同的权重，反映各自的好坏**。

**[36:25]** 例子：两场很短的游戏，各有 3 次交互。

| 左场 | 即时奖励 | 原权重 | 右场 | 即时奖励 | 原权重 |
| --- | --- | --- | --- | --- | --- |
| (s_a, a₁) | **+5** | **×3** | (s_a, a₂) | **−5** | **×−7** |
| (s_b, a₂) | **+0** | **×3** | (s_b, a₂) | **+0** | **×−7** |
| (s_c, a₃) | **−2** | **×3** | (s_c, a₃) | **−2** | **×−7** |
| 整场 | **R = +3** | | 整场 | **R = −7** | |

左场：在 s_a 执行 a₁ 得到 **5** 分，在 s_b 执行 a₂ 得到 **0** 分，在 s_c 执行 a₃ 得到 **−2** 分，整场 **+3**。**+3 不一定说明 (s_b, a₂) 是好的**：正分主要来自 (s_a, a₁)；(s_b, a₂) 可能是坏的，因为它把游戏带到 s_c，随后 a₃ 被扣分。按原来的方法，每一对都被乘上 **+3**。

**[37:31]** 理想情况下，**采样次数足够多就能解决这个问题**。假设 (s_b, a₂) 被采样了很多次：一场得到 +3，另一场得到 −7。−7 是因为在 (s_b, a₂) 之前，在 s_a 执行了 a₂，得到 **−5**。**这个 −5 不一定是 (s_b, a₂) 的错，因为它发生在更早的时候**；(s_b, a₂) 可能只造成了后面的 **−2**，与前面的 −5 无关。如果采样够多，把所有出现 (s_b, a₂) 的情况加总，可能就不是问题。**但现在采样次数不够多**，所以需要给每个 state-action pair **合理的 credit**，让大家知道它对这些分数的**实际贡献**有多大。

![合适的 credit：动作之后的奖励才算它的贡献，(s_b, a₂) 与 (s_c, a₃) 的权重改为 ×−2](slides/29_credit_reward_after_action.webp)

**[38:57]** 做法：**计算某个 pair 真正的 reward 时，不把整场游戏的 reward 全部加起来，只计算从这个 action 执行以后得到的 reward**。因为**在执行这个动作之前发生的事情，与这个动作无关**，前面的事情已经发生了，之前得到多少 reward **都不能算作这个动作的功劳**；**与这个动作有关的，只有执行它之后发生的所有 reward**，把它们加起来，才比较可能是它真正的贡献。

在例子里：

- 左场在 s_b 执行 a₂，**真正的分数应该是 −2，而不是 +3**，因为前面的 +5 不是 a₂ 的功劳，执行 a₂ 之后到游戏结束只被扣了 2 分。
- 右场在 s_b 执行 a₂，**也不应该是 −7**，因为前面的 −5 与它无关，它真正导致的结果只是接下来被扣 2 分。

于是权重变为：

| 左场 | 合适的权重 | 右场 | 合适的权重 |
| --- | --- | --- | --- |
| (s_a, a₁) | **×3** | (s_a, a₂) | **×−7** |
| (s_b, a₂) | **×−2** | (s_b, a₂) | **×−2** |
| (s_c, a₃) | **×−2** | (s_c, a₃) | **×−2** |

每场的第一个动作发生在游戏开始，之后的奖励之和就是整场总分，所以权重不变；后面的动作只累计它之后的奖励。

![公式：划掉 R(τ^n)，改为从时间 t 到结束的奖励之和](slides/30_reward_to_go_formula.webp)

**[40:24]** 写成式子：原来的权重 R(τ^n) 是整场游戏奖励的总和，现在把它**划掉**，改成**从该动作执行的时间 t 开始，一直到游戏结束的所有奖励之和**：

$$
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} \left( \sum_{t'=t}^{T_n} r_{t'}^n - b \right) \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

老师在这里问：**“这样大家了解我的意思吗？”**

## 13. 折扣因子与 Advantage Function

![加入折扣因子 γ < 1，越往后的奖励乘上越多的 γ](slides/31_discount_factor.webp)

**[41:06]** 再进一步：**把比较未来的 reward 做一个 discount（折扣）**。

- 虽然某个时间点执行的动作会影响之后所有的结果，但**在比较真实的情况下，时间拖得越长，影响力就越小**。
- 例如在第 2 个时间点执行某个动作，第 3 个时间点得到的 reward 可能是它的功劳；但 **100 个 timestamp 之后**得到的 reward，**可能就不是**第 2 个时间点那个动作的功劳。
- 所以在 R 前面**乘上一个叫做 γ（gamma）的项**，**γ < 1**，通常设为 **0.9 或 0.99**。
- **越往后的 timestamp，t′ 越大，前面乘上的 γ 次数越多。**

幻灯片写 **“Add discount factor”**、**“γ < 1”**，把从 t 开始的奖励和进一步改成：

$$
\sum_{t'=t}^{T_n} r_{t'}^n \;\longrightarrow\; \sum_{t'=t}^{T_n} \gamma^{\,t'-t}\, r_{t'}^n
$$

**[42:39]** 具体例子：把时间看成游戏的**第 1、2、3、4 回合**，在**第 2 回合**的某个 s_t 执行 a_t。假设之后得到的奖励依次是 **+1、+3、−5**，那么它真正的 credit 是：

$$
1 + \gamma \times 3 + \gamma^2 \times (-5)
$$

字幕在 **[43:16]–[43:38]** 标注这一段老师声音不清楚、内容省略。

**[43:38]** 老师说，如果大家能接受这样的做法，**实际实现就是这样实现的**。关于 **b**，它**可以是 state-dependent（依赖于状态）的**；**事实上 b 通常是由一个网络估计出来的**，是网络的输出，比较复杂，之后再讲。

![Advantage Function A^θ(s_t, a_t)，b 可以依赖于状态](slides/32_advantage_function.webp)

**[43:59]** 把“折扣后的回报减去 b”这一项合起来，统称为 **Advantage Function（优势函数）**，用 **A** 表示，幻灯片框中写 **A^θ(s_t, a_t)**：

$$
A^\theta(s_t, a_t) = \sum_{t'=t}^{T_n} \gamma^{\,t'-t}\, r_{t'}^n - b
$$

$$
\nabla \bar{R}_\theta \approx \frac{1}{N} \sum_{n=1}^{N} \sum_{t=1}^{T_n} A^\theta(s_t^n, a_t^n)\, \nabla \log p_\theta(a_t^n \mid s_t^n)
$$

- **A 依赖于 s 和 a**：要计算在某个状态 s 采取某个动作 a 时，优势函数有多大。
- **上标 θ** 的含义：计算这个求和时，需要一个 model 与环境交互，才知道接下来会得到多少 reward；**θ 表示现在是用参数为 θ 的 model 与环境交互**，从而算出从时间 t 到游戏结束的奖励和，再减去 b。
- **意义**：在状态 s_t 执行动作 a_t，**相较于其他可能的动作有多好**。它关心的**不是绝对的好，而是相对的好**，因为**减去了一个 baseline**。幻灯片原文：**“How good it is if we take a_t other than other actions at s_t.”**
- 绿色箭头指向 b，标注 **“Can be state-dependent”**。
- **A 通常可以由一个网络估计出来，这个网络叫做 critic**，幻灯片写 **“Estimated by ‘critic’ (later)”**；等到讲 **Actor-Critic** 方法时再讲。

**[45:45]** 课程以片头同样的中心标题卡结束。

## 14. 工程经验

- **先把 PPO 当作默认起点。** 老师的建议是：要自己实现强化学习时，PPO 可以作为第一个尝试的方法，因为它是 OpenAI 的默认强化学习算法。但要理解 PPO，必须先掌握本集复习的 policy gradient。
- **分清哪些东西不能改。** 环境和奖励函数在训练前固定，**唯一能学习的是策略参数 θ**。调试时如果奖励信号本身设计错了，改优化器没有用。
- **观测的选择影响训练难度。** 只给当前画面和把历史画面全部输入（例如用 RNN）难度不同；做游戏类任务时，先确认给策略的 observation 是否包含决策所需的信息。
- **策略输出是概率分布，要按概率采样。** 输出层每个动作一个神经元，分数当作概率；采样带来探索，也带来后面 baseline 一节所说的“没被采样的动作被压低”的问题。
- **奖励函数不需要可微。** 推导中梯度只经过 log p_θ，R(τ) 甚至可以是黑盒，所以可以用规则、模拟器或人工打分作为奖励。
- **用分类框架实现 policy gradient。** 把状态当输入、采样到的动作当标签，用现成的交叉熵 / 对数似然，再把每个样本的 loss 乘上权重 R（或 A）。TensorFlow、PyTorch 会自动求梯度。更新是**梯度上升**：θ ← θ + η ∇R̄_θ，学习率要调，可以用 ADAM、RMSprop。
- **权重用整场回报，不是即时奖励。** 最原始的 policy gradient 给同一场游戏中的每个 (s, a) 都乘上该场的总奖励 R(τ)。
- **奖励恒为正时要减 baseline。** 例如分数在 0 到 21 之间的乒乓球类游戏，所有权重都为正，没被采样到的动作会被间接压低。减去 b ≈ E[R(τ)]，实现上可以维护一个**回报的滑动平均**。
- **给每个动作合适的 credit。** 用从当前时刻到结束的奖励和（reward-to-go）代替整场总分，避免把动作之前已经发生的奖惩算到它头上；样本少时这一点尤其重要。
- **对远期奖励打折。** 乘上 γ^{t′−t}，γ < 1，常用 **0.9 或 0.99**，表示越远的奖励越不一定是当前动作造成的。
- **baseline 可以依赖状态。** 更进一步时 b 由网络估计；折扣回报减 baseline 就是 advantage，可由 critic 网络估计。
- **原始 policy gradient 的数据只用一次。** 采样、更新、丢弃、再采样，样本效率低；这是后续改成 off-policy 并引出 PPO 的动机。

## 15. 数字核对与口播勘误

| 位置 | 屏幕内容 | 说明 |
| --- | --- | --- |
| 标题页 | “default reinforcement learning algorithm at OpenAI”；路线 Policy Gradient → On-policy → Off-policy → Add constraint | 与口播一致。 |
| DeepMind 演示 | https://youtu.be/gn4nRCC9TwQ | 口播说 DeepMind 先发表 PPO 相关工作，时间是前一年 7 月初，是老师的回忆。 |
| OpenAI 演示 | https://blog.openai.com/openai-baselines-ppo/ | 画面右上角链接换行显示。 |
| Basic Components | “Get 20 scores when killing a monster” | 打死一只怪兽得 20 分。 |
| Policy of Actor | left **0.7**，right **0.2**，fire **0.1** | 三个分数之和为 1，对应口播的 70%、20%、10%。 |
| 游戏例子 | r₁ = **0**；r₂ = **5**（kill an alien） | 第一次向右没有得分；开火打死外星人得 5 分。 |
| 游戏例子 | R = Σ_{t=1}^{T} r_t | 橙色框 “We want the total reward …” 的后半句被右下角水印遮住，正文按口播理解为希望总奖励越大越好。 |
| 实现页 | 目标 left **1**、right **0**、fire **0** | 采样到的动作 left 作为正确答案。 |
| Tip 2 左场 | +5、+0、−2，R = **+3** | 5 + 0 − 2 = 3。 |
| Tip 2 右场 | −5、+0、−2，R = **−7** | −5 + 0 − 2 = −7。 |
| 合适的 credit | 左场权重 ×3、×−2、×−2；右场权重 ×−7、×−2、×−2 | 第一个动作之后的奖励和等于整场总分；后两个动作之后的奖励和都是 0 + (−2) = −2。 |
| 折扣 | γ < 1；口播 0.9 或 0.99；例子 1 + γ×3 + γ²×(−5) | 例子中的三个奖励数值来自口播，屏幕上没有画出这组数字。 |

口播与字幕中的表述：

- **[10:53]** 第一次奖励记为 r₁，有的文献记为 r₂，老师说都可以。本笔记按屏幕使用 r₁。
- **[13:55]** 老师指出，屏幕上 s₂ 的条件写作 p(s₂ | s₁, a₁)；老师说明 s₂ 取决于 a₁ 和 s₁。屏幕公式写作 p(s₂ | s₁, a₁)，已经把 s₁ 放进条件。
- **[30:20]** 字幕作“就是说最高都是 0，比如说打乒乓球”，按上下文应理解为分数最低是 0。随后说明作业 4-1 是很简单的乒乓球（碰）游戏，分数介于 **0–21** 分之间，不会得到负分。
- **[30:49]** 老师说三个动作的变化“总和是 0”，意思是**概率的变化量**加起来为 0，因为三个概率之和恒为 1；不是说三个概率本身之和为 0。
- **[33:58]** 老师说到 baseline 最简单的取法时，先提到绝对值，随后改口为取奖励的**期望（平均）**。屏幕写的是 **b ≈ E[R(τ)]**，正文采用期望。
- **[43:16]–[43:38]** 字幕标注这一段老师声音不清楚，内容被省略；前后内容分别是折扣 credit 的数值例子和“实际实现就是这样实现”。
- 片尾字幕把中心网址写成 http://aintu.tw，片头字幕为 http://ai.ntu.edu.tw/，以片头为准。
- 开场路线中字幕把 constraint 写成 constrains，屏幕方框写的是 **“Add constraint”**。
