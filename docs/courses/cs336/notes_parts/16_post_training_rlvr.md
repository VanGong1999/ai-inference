# 第 16 讲：Post-Training — RLVR（用可验证奖励做强化学习）

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键课件、公式、对照表和曲线已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在 `slides/16/` 下，正文用相对路径 `../slides/16/文件名.jpg`。本讲是 Tatsunori Hashimoto 的 PDF 讲义加讲台投影，正文只嵌入干净的全屏幻灯片，不嵌入讲台说话镜头或带教室背景的投影画面。不要把全部抽帧塞进正文。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **Stanford CS336 Language Modeling from Scratch \| Spring 2026 \| Lecture 16: Post-Training - RLVR** |
| 系列 | [Stanford CS336: Language Modeling from Scratch \| Spring 2026](https://www.youtube.com/playlist?list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV)（播放列表共 18 讲） |
| 讲者 | **Tatsunori Hashimoto** |
| 频道 | [Stanford Online](https://www.youtube.com/@stanfordonline) |
| 时长 | **1 小时 15 分 50 秒**（Invidious `lengthSeconds=4550`；任务/介绍里常写成 1:15:51） |
| 上课日期 | YouTube 上传时间戳对应 Asia/Shanghai **2026 年 5 月 27 日 08:00**（按日期理解即可） |
| 链接 | https://www.youtube.com/watch?v=dIFAi87Ws4E |
| 课程网站 | https://cs336.stanford.edu/ |
| 配套讲义 | 课站仓库中的 `lecture_16.pdf`。笔记以课堂口播和屏幕为准，PDF 仅作对照。 |

## 字幕与笔记说明

- 字幕来源：通过 Invidious（`yt.chocolatemoo53.com`）下载的 YouTube **官方英文字幕轨**，标签为 **English (United States)**，不是自动转写。
- 笔记对照画面译写成中文。公式、表格和具体数字以屏幕为准；口播约数与屏幕不一致时会同时写明，并采用屏幕数字。
- 屏幕拼写按原样理解即可：R1-zero 结果页写 *Openai O1*；Kimi 长度控制页写 *later on in traning*（应为 training）。同一讲里 OpenAI o1 的对照快照也不只一个：R1-zero 表用的是 **o1-0912**，R1 总表用的是 **o1-1217**，不要混成同一个数字。
- 上一讲把 SFT、中期训练和经典 RLHF（PPO / DPO）讲完；本讲转到 **RLVR**（Reinforcement Learning with Verifiable Rewards）：在能精确核对对错的领域里做强化学习。作业会实现 GRPO。

## 1. 目标：把 RL 用到能精确优化目标的领域

上一讲已经看到：预训练加 RLHF，大致能把模型从 GPT-3 送到 GPT-3.5 / InstructGPT 这一档。今天的背景是更后面的 **o1 / r1** 这一代「会想很久」的模型。课上的判断是：RLHF 这条路没法干净地一直加码，因为你会撞上 **过优化（overoptimization）**——代理奖励（训练时用的 \(p_{\text{human}}\) 或奖励模型）还在往上走，真正的人类偏好评估却开始往下掉。

![过优化之后：把 RL 用到能精确优化目标的领域](../slides/16/16-00-01-22.webp)

**图：`16-00-01-22.jpg`（00:01:22）。** 左图是奖励模型分数随「RL 策略相对初始策略的 KL 距离」上升、不同奖励模型规模分叉的过优化曲线；右图是 Gao / OpenAI 那张经典图：横轴是在 \(p_{\text{human}}\) 上训练得到的代理奖励，纵轴是真实人类评估胜率，Expert Iteration / Best-of-n / PPO 都会在代理奖励继续升高时掉下来。下面的问题以屏幕为准：*Can we work in domains where RL excels? Where we optimize exactly what we want*。图标是 AlphaGo、蛋白质结构和 Lean 风格的形式化证明。

课上把两类问题分开：RLHF 更像是一个「学习」问题，目标本身就含糊；而围棋的胜负、形式化数学、甚至自然语言数学里可以核对最终答案的题目，目标定义没有那么多含糊空间。只要目标在变好，你就可以把计算砸进去。**RLVR 的动机就是：在能精确优化「我们真正想要的东西」的领域里做强化学习。** 算法和上一讲的 PPO 并没有本质断裂，但因为奖励变干净了，最后走出来的配方会很不一样。

本讲分两块：先讲核心算法（PPO 再过一遍、然后是 GRPO，作业会用到）；再按开源技术报告把 **DeepSeek R1、Kimi K1.5、Qwen 3**（以及后半段的 Agent RL）拆开看，这些算法在真实发布里是怎么落地的。

## 2. 先把 PPO 再过一遍：看起来简单，做起来很脆

没法绕开 PPO 来谈语言模型上的 RL。上一讲已经讲过，课上认为它足够容易让人晕，值得再讲一次。最核心的仍然是 **策略梯度 / REINFORCE**：对奖励做梯度下降，更新形式是「带权重的 SFT」，权重可正可负。这一式会在后面的 GRPO、Kimi 目标里反复出现。

策略梯度的麻烦是：每走一步原则上都要重新从当前策略采样。想复用旧的 rollout，就走到 TRPO / PPO。PPO 在概念上并不吓人：采样轨迹、用某种方法估计优势、把重要性比值做 clip，再更新策略，另外再拟合一个 value function。OpenAI Spinning Up 的伪代码看起来「一气就能写完」。真正吓人的是工程现实：课上点到 *The 37 Implementation Details of PPO* 这类博客——同一套公式，不同实现、不同库会给出完全不同的数字；有的所谓 baseline 甚至从根本上改了优化问题。

落到语言模型上，图会一下子密起来。动作是逐 token 的，密集的奖励却往往只在整段序列结束时出现一次；KL 项也是逐 token 算的，并不是单纯的 bandit。

![语言模型设定下的 PPO 流程](../slides/16/16-00-08-40.webp)

**图：`16-00-08-40.jpg`（00:08:40）。** 来自 Zheng et al. 2023。左边是 SFT 参考策略、奖励模型、value model；中间是 GAE / Experience Buffer；右边是带 PPO-clip 的策略更新，以及 value model 的 MSE。屏幕底部写：*Pretty similar to the RL formulation. Actions operate over tokens, big dense reward at the very end operating on full sequence*。

课上用学生做过的一套 RLHF-PPO 实现当例子，说明「看起来正确」的外环里面藏着不少古怪稳定化手段。其中两个特别值得记下：

- **把 KL 在 0 处截断。** 口播的意思是：只有在新策略相对参考策略的某个方向上才加 KL，另一侧直接 clip 掉。若你认真看待 KL 作为散度，正负两边都该进和；但把这一截断拿掉，训练会立刻炸。这不是「KL 的正确写法」，而是工程上不得已的补丁。
- **GAE 退化成 bandit。** 原论文里的 Generalized Advantage Estimator 带 \(\gamma\) 折扣，value function 会在每个生成步上估价值。实践里人们经常直接取 **\(\gamma=\lambda=1\)**，于是整段生成又变回一个 bandit，PPO 里很多逐步结构被扔掉了。

跑通之后，你该看到的曲线形态是：奖励（若做 RLHF，是奖励模型给出的分）往上走，负的 KL 正则往下走。这套东西不是做不出来——很多实验室已经有可规模化的 PPO 流水线——但对要从头实现的研究者来说，它零件多、梯度方差高、对实现细节非常敏感。另一个实际理由是：**value model 往往和策略一样大**，会吃掉你更想留给策略或推理服务的显存。

## 3. 为什么还要再发明一个算法？PPO 太重，DPO 对不上

![为什么 PPO 和 DPO 都不是今天这条路上的默认选择](../slides/16/16-00-13-02.webp)

**图：`16-00-13-02.jpg`（00:13:02）。** *Why not PPO?* 两条：实现复杂；value model 吃显存，还要额外调。*Why not DPO?* 两条：数据本质上不是成对的，也不自然地长成 Bradley-Terry 比较；而且 DPO 是离线的（虽然可以通过迭代做成在线）。

RLVR 的奖励常常是「这道题对了还是错了」，不是「A 比 B 好」。你当然可以把多次采样两两比较后再喂给 DPO，但那已经不是数据的本来形状。于是课上引入 **GRPO**（Group Relative Policy Optimization，Shao et al., 2024，DeepSeekMath 提出）。

## 4. GRPO：丢掉 value function，用组内 z-score 当优势

GRPO 的设计很直白：**从 PPO 出发，把 value function / 那套优势计算拿掉，把优势改成「组内 z-score」。** 对每个问题 \(q\)，从旧策略 \(\pi_{\theta_{\text{old}}}\) 采一组输出 \(\{o_1,\ldots,o_G\}\)，用这组的奖励算均值和标准差，再做 PPO 风格的 clip 更新，并加一项对参考策略的 KL。

![GRPO 的定义：组内 z-score 优势，以及在线情形下它就是组归一化的策略梯度](../slides/16/16-00-13-32.webp)

**图：`16-00-13-32.jpg`（00:13:32）。** 屏幕公式以这一帧为准。目标是

\[
\mathcal{J}_{\mathrm{GRPO}}(\theta)=\mathbb{E}_{q\sim P(Q),\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}}\Big[\frac{1}{G}\sum_{i=1}^{G}\Big(\min\Big(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i\mid q)}A_i,\;\mathrm{clip}\big(\tfrac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i\mid q)},1-\varepsilon,1+\varepsilon\big)A_i\Big)-\beta\,\mathbb{D}_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})\Big)\Big],
\]

其中 \(\mathbb{D}_{\mathrm{KL}}\) 写成 \(\frac{\pi_{\mathrm{ref}}(o_i\mid q)}{\pi_\theta(o_i\mid q)}-\log\frac{\pi_{\mathrm{ref}}(o_i\mid q)}{\pi_\theta(o_i\mid q)}-1\)（无偏的 KL 估计），优势为

\[
A_i=\frac{r_i-\mathrm{mean}(\{r_1,\ldots,r_G\})}{\mathrm{std}(\{r_1,\ldots,r_G\})}.
\]

右侧是 PPO 的 clip 公式作对照。底部一句很关键：*In the online case (rollout+immediate update), this is just policy gradient with group-normalized rewards*。口播补充：在线时 \(\pi_\theta/\pi_{\theta_{\mathrm{old}}}=1\)，clip 根本不生效，目标就退化成「用组归一化后的优势做策略梯度，再减一项 KL」。

实现上可以短到「一页代码」：每个问题 rollout \(k\) 次，算奖励、做组内归一化、加 KL，再反传。用自动微分时要注意对优势做 **stop-grad**，否则归一化项会把梯度泄漏进不该更新的地方。课上展示的 McGill 小实现（口播里的 toy GRPO，也就是后来常说的 nano-aha-moment 一类最小实现）几乎按论文原文写，只有一处不同：给标准差加了一个「tiny weeny negative 4」。按工程惯例这是 **\(10^{-4}\)**（口播说 *negative 4*），用来防止组内奖励完全相同——数学题全错、奖励全是精确的 0——时除零炸掉。作业里也会实现这个算法，并拿 **RFT（rejection fine-tuning，只保留做对的轨迹再做 SFT）** 当基线。

![原论文里 GRPO 相对 RFT 的收益](../slides/16/16-00-20-02.webp)

**图：`16-00-20-02.jpg`（00:20:02）。** Figure 5，模型是 **DeepSeekMath-Instruct 1.3B**，两条基准是 GSM8K 和 MATH。四条线：RFT、Online RFT、GRPO+OS、GRPO+PS。屏幕结论：GRPO 明显优于「只强化正确答案」的 RFT，过程监督（process supervision, PS）还有一点额外收益。后面讲 R1 时会回到这个设计选择：DeepSeekMath 里过程监督有用，R1 反而改成只做结果监督。

## 5. GRPO 的目标并不「干净」：无效 baseline 与长度偏差

组内减均值这件事，看起来很像 REINFORCE with baseline。Sutton & Barto 的定理说：你可以从奖励里减掉任意一个 **不依赖于当前动作** 的项，策略梯度仍然无偏。提示（状态）依赖的 baseline 是合法的。

![优势的定义，以及什么才算合法的 baseline](../slides/16/16-00-21-55.webp)

**图：`16-00-21-55.jpg`（00:21:55）。** 上方框里是 GRPO 的 \(A_i\)（减均值再除标准差）。下方摘自 Sutton and Barto §13.4：baseline 可以是任意函数，甚至是随机变量，只要它不随动作 \(a\) 变；因为 \(\sum_a \pi(a\mid s)\nabla\log\pi(a\mid s)=0\)。课上强调：合法的是「减一个状态依赖项」；**除以组内标准差已经不是一个保持无偏的 baseline。**

![Dr. GRPO：去掉标准差归一化，并改长度归一化](../slides/16/16-00-23-22.webp)

**图：`16-00-23-22.jpg`（00:23:22）。** Liu et al. 2025。左侧对照 GRPO 与 *GRPO Done Right (without bias)*：Dr. GRPO 的优势改成 \(A_{i,t}=R(\mathbf{q},\mathbf{o}_i)-\mathrm{mean}(\{R(\mathbf{q},\mathbf{o}_1),\ldots,R(\mathbf{q},\mathbf{o}_G)\})\)，不再除标准差；屏幕还提醒看左侧 **length-normalizer** 的改写（\(1/|o_i|\) 怎么放会改变对长输出的权重）。右图 Token Efficiency：修正后达到同样奖励所需的输出长度更短。课上说这已经相当接近 **REINFORCE with leave-one-out**。

由此得到两个具体的偏差：

- **标准差项会抬太易和太难的题。** 二元奖励下，组内标准差小，发生在「几乎全对」或「几乎全错」的时候。除以一个接近 0 的数，等于给这些题非常大的权重。你真正想学的，往往是难度落在模型能力附近的题。
- **长度归一化会鼓励越写越长。** 这也是后面有人把 R1-zero「训练中 CoT 变长」部分归因于目标函数本身、而不是模型「学会了思考」的原因。Kimi 的目标函数没有同一套 GRPO 长度偏差，但他们仍然另外加了长度奖励，把对的答案往短了压。

## 6. 案例一：DeepSeek R1 / R1-zero——一条能复现的开源 RL 配方

课上把 R1 称为一场「社会现象」：它是第一批真正追上 OpenAI o1 行为的开源工作（很长的思维链、明显是 RL、在难题上表现好），并且给出了 **别人也能做的 RL 配方**。如果秘诀是只有 DeepSeek 跑得动的巨型 PPO，对研究者的冲击会小得多；GRPO 简单到作业里都能写。它还留下了一些至今还站得住的蒸馏经验。

技术上，R1 站在 DeepSeekMath 的 GRPO 经验上，但做了一个重要转向：**放弃过程监督，只做结果监督（outcome supervision）**——奖励只看最终答案对不对。过程监督在 DeepSeekMath 里是加分项，但在 R1 的规模上他们没有继续走那条路。

先看更「受控」的 **R1-zero**：没有先做推理 SFT，直接在 DeepSeek-V3 基座上做 RL。

![R1-zero 的设定与对照表](../slides/16/16-00-29-34.webp)

**图：`16-00-29-34.jpg`（00:29:34）。** 奖励就两项：正确性，以及是否使用 thinking 标签的格式奖励。数据未公开。基座是 Deepseek-V3。屏幕结论写 *a bit worse than Openai O1*。数字以屏幕为准：

| 模型 | AIME 2024 pass@1 | cons@64 | MATH-500 | GPQA Diamond | LiveCodeBench | CodeForces rating |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OpenAI-o1-mini | 63.6 | 80.0 | 90.0 | 60.0 | 53.8 | 1820 |
| OpenAI-o1-0912 | 74.4 | 83.3 | 94.8 | 77.3 | 63.4 | 1843 |
| DeepSeek-R1-Zero | **71.0** | **86.7** | **95.9** | 73.3 | 50.0 | 1444 |

所谓「略差」要按列看：AIME pass@1（71.0 vs o1-0912 的 74.4）、GPQA、LiveCodeBench、CodeForces 落后；但 AIME cons@64（86.7）和 MATH-500（95.9）已经超过 o1-0912。不要把这张表里的 **o1-0912** 和后面总表里的 **o1-1217** 混用。

训练过程中还出现了两个被广泛传播的现象：平均回复长度明显变长，以及思维链里冒出「aha / wait」之类的自我纠错。

![R1-zero 训练中 CoT 变长，以及被标成 aha 的片段](../slides/16/16-00-30-48.webp)

**图：`16-00-30-48.jpg`（00:30:48）。** 左图 *DeepSeek-R1-Zero average length per response during training*：横轴约 0–8000 steps，纵轴平均长度从大约 1k 量级爬到接近 10k。右图是一段带 `<think>` 的解答，红色句子是 *Wait, wait. Wait. That's an aha moment I can flag here.* 屏幕标题对这两个现象都打了问号：*Interesting phenomena (?)*、*'aha' moment?*。

课上紧接着泼冷水：这些现象可能被说得过满。

![对「变长」和「aha」的保留：目标函数偏差，以及基座里已经有 aha](../slides/16/16-00-31-08.webp)

**图：`16-00-31-08.jpg`（00:31:08）。** 仍是 Dr. GRPO 的对照。左侧问题：*Length due to biased objective?* 右侧：*Base model already has 'aha'*——基座模型在一道三角恒等式题里，就已经写出红色的 *Aha! I can use this to get \(\sin(a+2b)=\sin((a+b)+b)=3\sin(a+b)\)*。也就是说，把「aha」完全归功于 RL 发现了新的认知策略，可能夸大了；基座里这种话术已经存在，RL 也许只是更频繁地把它用出来，或被有偏的长度目标推着写得更长。

完整的 **R1** 不再是纯 R1-zero。和 R1-zero 的关键差别有三条：先做 **SFT 初始化**；给思维链加 **语言一致性奖励**；在第二阶段引入 **不可验证任务的奖励**。流水线是：

**Deepseek-V3 → Reasoning SFT → RL (GRPO) → SFT/RLHF。**

![R1 相对 R1-zero 的三点差别和四步流水线](../slides/16/16-00-31-38.webp)

**图：`16-00-31-38.jpg`（00:31:38）。** 三条差别和四个方框以屏幕为准。

推理 SFT 并不一定需要海量数据。课上用一张「样本效率」图说明：哪怕只有约 **1k** 条数学 / 科学题，配上 Gemini 或 r1 的长思维链，也可以把推理能力抬起来。

![少量样本也可以启动推理：s1-32B 只用 1K 条](../slides/16/16-00-34-18.webp)

**图：`16-00-34-18.jpg`（00:34:18）。** 副标题：*Even a small number of samples is effective for bootstrapping reasoning from LMs*。底部标注：*1k Math and science questions + Long CoTs from Gemini / r1*。屏幕数字以这一帧为准（# ex. 是样本量）：

- API only：o1-preview AIME 44.6 / MATH-500 85.5 / GPQA 73.3；o1-mini 70.0 / 90.0 / 60.0；**o1 74.4 / 94.8 / 77.3**（加粗为该栏最高之一）。
- Open Weights：Qwen2.5-32B-Instruct 26.7 / 84.0 / 49.0；QwQ-32B 50.0 / 90.6 / 65.2；**r1（\(\gg\)800K）79.8 / 97.3 / 71.5**；r1-distill（800K）72.6 / 94.3 / 62.1。
- Open Weights and Open Data：Sky-T1（17K）43.3 / 82.4 / 56.8；Bespoke-32B（17K）63.3 / 93.0 / 58.1；s1 w/o BF（**1K**）50.0 / 92.6 / 56.6；**s1-32B（1K）56.7 / 93.0 / 59.6**。

右图 MATH-500 对样本量：s1 被标成 *Most sample-efficient*，落在约 1000 条附近、准确率约 93%；r1-distill 在 800000 附近。Sky-T1 明显更低。这张图的要点不是「1k 已经超过 r1」，而是：**冷启动推理 SFT 可以非常省样本**；后面的大规模 RL 和蒸馏是另一档。

RLVR / 推理 RL 做完之后，他们仍然走「常规后训练」，而且顺序是 **先推理 RL，再 SFT / RLHF**。

![推理 RL 之后的 SFT（2 个 epoch）和仍用 GRPO 的 RLHF](../slides/16/16-00-35-32.webp)

**图：`16-00-35-32.jpg`（00:35:32）。** 第一句：*The usual post-training process happens after RLVR / reasoning RL.* **SFT，2 个 epoch**：不可验证的推理数据（例如 “write a proof of X”），用 **V3 当裁判，600k**；非推理数据用 **V3 的 SFT 集，200k**。**RLHF**：一边复用 R1-zero 风格的推理 RLHF，一边对不可验证任务走 V3 的 RLHF 流水线；屏幕写明 **Still uses GRPO (for RLHF)**——到了偏好阶段也没有换回经典 PPO。

总表把 R1 和当时的闭源、以及自己的 V3 基座放在一起。R1 与 V3 都是 MoE，**激活 37B、总参数 671B**。

![R1 的总结果表（相对 V3、o1-mini、o1-1217 等）](../slides/16/16-00-35-52.webp)

**图：`16-00-35-52.jpg`（00:35:52）。** 列是 Claude-3.5-Sonnet-1022、GPT-4o 0513、DeepSeek V3、OpenAI o1-mini、OpenAI **o1-1217**、DeepSeek R1。下面按屏幕摘关键行（以 R1 与最相关对照为主）：

- 英文知识 / 指令：R1 的 MMLU 90.8（o1-1217 为 91.8）、MMLU-Redux **92.9**、MMLU-Pro **84.0**、DROP **92.2**、IF-Eval 83.3（略低于 Claude 的 86.5）、GPQA Diamond 71.5（o1-1217 为 75.7）、AlpacaEval2.0 LC-winrate **87.6**、ArenaHard **92.3**。SimpleQA 上 o1-1217 是 47.0，R1 是 30.1，V3 只有 24.9，o1-mini 更只有 7.0。
- 代码：LiveCodeBench **65.9**（o1-1217 63.4，o1-mini 53.8）；Codeforces 百分位 96.3、rating **2029**（o1-1217 为 96.6 / **2061**）；SWE Verified 49.2；Aider-Polyglot 53.3（o1-1217 为 61.7）。
- 数学：AIME 2024 **79.8**（o1-1217 79.2，V3 只有 39.2）；MATH-500 **97.3**（o1-1217 96.4）；CNMO 2024 **78.8**。
- 中文：CLUEWSC **92.8**、C-Eval **91.8**；C-SimpleQA 上 V3 是加粗的 68.0，R1 是 63.7。

课上的评语很短：*It's pretty good (but you knew that)*。值得单独看的是：同样的 671B MoE，从 V3 走到 R1，AIME 从 39.2 到 79.8，LiveCodeBench 从 36.2 到 65.9，CodeForces rating 从 1134 到 2029——后训练这一段的跳变非常大。

## 7. 蒸馏：不把「会推理」的模型本身变小，而是教小模型学思维链

R1 的另一条被证明很有生命力的路，是把 R1 自己生成的思维链教给并不是为推理而训的基座（这里是 Qwen 2.5）。

![用 800k 条 R1 思维链蒸馏 Qwen 2.5 / Llama](../slides/16/16-00-36-18.webp)

**图：`16-00-36-18.jpg`（00:36:18）。** Pipeline：*Have R1 generate CoT traces (800k!) / Teach Qwen 2.5 via distillation*。屏幕数字：

| 模型 | AIME 2024 pass@1 | cons@64 | MATH-500 | GPQA | LiveCodeBench | CF rating |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-4o-0513 | 9.3 | 13.4 | 74.6 | 49.9 | 32.9 | 759 |
| Claude-3.5-Sonnet-1022 | 16.0 | 26.7 | 78.3 | 65.0 | 38.9 | 717 |
| OpenAI-o1-mini | 63.6 | 80.0 | 90.0 | 60.0 | 53.8 | **1820** |
| QwQ-32B-Preview | 50.0 | 60.0 | 90.6 | 54.5 | 41.9 | 1316 |
| Distill-Qwen-1.5B | 28.9 | 52.7 | 83.9 | 33.8 | 16.9 | 954 |
| Distill-Qwen-7B | 55.5 | 83.3 | 92.8 | 49.1 | 37.6 | 1189 |
| Distill-Qwen-14B | 69.7 | 80.0 | 93.9 | 59.1 | 53.1 | 1481 |
| **Distill-Qwen-32B** | **72.6** | 83.3 | 94.3 | 62.1 | 57.2 | 1691 |
| Distill-Llama-8B | 50.4 | 80.0 | 89.1 | 49.0 | 39.6 | 1205 |
| **Distill-Llama-70B** | 70.0 | **86.7** | **94.5** | **65.2** | **57.5** | 1633 |

32B 的蒸馏模型在 AIME pass@1 上已经超过 o1-mini（72.6 vs 63.6），MATH-500、GPQA、LiveCodeBench 也全面高于 o1-mini；CodeForces rating 仍低于 o1-mini 的 1820。课上的要点是：**推理能力可以通过长思维链蒸馏迁移，不必每个尺寸都从零做一遍大规模 RL。**

R1 报告里还有一整节「不成功的尝试」。两条被点名的路是 **PRM** 和 **MCTS**。

![R1 报告里不成功的尝试：PRM 与 MCTS](../slides/16/16-00-36-48.webp)

**图：`16-00-36-48.jpg`（00:36:48）。** 左侧标签：PRMs（PRM800k, DeepseekMath）、MCTS。右侧是报告原文摘录。PRM 的三条限制以摘录为准：细粒度步骤难以定义；判断中间步是否正确本身就很难，自动标注容易带来奖励黑客（Gao et al., 2022），手工标注又难以规模化；为了跟策略一起训还要不断重训奖励模型，流水线更重。结论偏保守：PRM 在重排序 top-N 或引导搜索上有用，但在大规模 RL 里，好处盖不过额外开销。MCTS 借鉴 AlphaGo / AlphaZero，把答案拆成更小的搜索步，但 token 生成的搜索空间不像棋那么干净，规模化时会遇到一串新的麻烦。课上的潜台词和 R1-zero 的选择一致：**最终答案可验证时，结果监督加简单 RL，比再叠一套过程奖励或搜索树更跑得通。**

## 8. 案例二：Kimi K1.5——数据筛选、平方损失代理，以及显式的长度控制

Kimi 的技术报告在数据侧写得比较细。课上把它归纳成：在数学类设置里做常规的主题均衡；**排除选择题 / 判断题**（容易假阳性——瞎猜也能对）；只用模型在 **best-of-8** 上仍然失败的例子。框里引的原文说的是：对每个 prompt，SFT 模型在较高温度下生成答案 **十次**，用通过率当难度代理。屏幕条目写的是 best-of-8，引文写的是十次——笔记两处都保留，条目以屏幕项目符号为准。

![Kimi 的数据筛选，以及把 SFT 写成 prompt engineering](../slides/16/16-00-41-40.webp)

**图：`16-00-41-40.jpg`（00:41:40）。** 三条 Data curation 和底部 *SFT – little description, just described as 'prompt engineering' (distillation?)* 以屏幕为准。课上把这种语焉不详读成：SFT 阶段可能更接近用已有强模型做蒸馏 / 提示工程，而不是从头写一套监督数据故事。

优化目标也和 GRPO 不完全一样。Kimi 用的是 **带参考答案的奖励** \(r(x,y,y^*)\)，再加对上一轮策略的 KL：

![Kimi 的参考奖励目标、平方损失代理和带 baseline 的策略梯度](../slides/16/16-00-45-25.webp)

**图：`16-00-45-25.jpg`（00:45:25）。** 优化问题是 \(\max_\theta\mathbb{E}_{(x,y^*)\sim\mathcal{D}}\big[\mathbb{E}_{(y,z)\sim\pi_\theta}[r(x,y,y^*)]-\tau\mathrm{KL}(\pi_\theta(x)\Vert\pi_{\theta_i}(x))\big]\)。然后用和 DPO 类似的非参数假设解出 \(r\)，再把残差写成 **平方损失** 当代理：

\[
L(\theta)=\mathbb{E}\Big[\mathbb{E}\Big(\big(r(x,y,y^*)-\tau\log Z-\tau\log\tfrac{\pi_\theta(y,z\mid x)}{\pi_{\theta_i}(y,z\mid x)}\big)^2\Big)\Big].
\]

最后一式是 **Baselined policy gradient w/ regularization**：对 \(k\) 条样本做 \(\nabla_\theta\log\pi_\theta\) 乘以 \((r-\bar r)\)，再减去 \(\frac{\tau}{2}\) 乘对数比的平方的梯度。口播强调：这仍然是带组均值 baseline 的策略梯度，只是正则项的形状来自那段 DPO 式推导。

Kimi 的目标没有 GRPO 那套长度偏差，但他们仍想把思维链压短，于是在每个 batch 里另加了长度奖励。

![Kimi 的长度奖励：\(\lambda\in[0.5,-0.5]\)，对的答案被鼓励写短](../slides/16/16-00-47-05.jpg)

**图：`16-00-47-05.jpg`（00:47:05）。**

\[
\mathrm{len\_reward}(i)=\begin{cases}\lambda & \text{if }r(x,y_i,y^*)=1\\ \min(0,\lambda) & \text{if }r(x,y_i,y^*)=0\end{cases},\qquad \lambda=0.5-\frac{\mathrm{len}(i)-\min\_\mathrm{len}}{\max\_\mathrm{len}-\min\_\mathrm{len}}.
\]

解释三条以屏幕为准：\(\lambda\) 落在 **\([0.5,-0.5]\)**，组内更长的序列更负；**做对的答案被鼓励写短**；做错的答案被鼓励短于该组 rollout 长度范围的中心。最后一行注明：他们 **只在训练后期才打开** 这项（屏幕拼写 *traning*），因为它会影响性能。这是一条很具体的工程经验：长度惩罚不是从第 0 步就该全力打开的旋钮。

数据怎么上课、奖励怎么核，还有一套课程学习。

![课程学习，以及数学上用 800k 样本训 CoT 奖励模型](../slides/16/16-00-49-20.webp)

**图：`16-00-49-20.jpg`（00:49:20）。** Curriculum：先给数据集打难度标签，从易到难；采样概率正比于 **\((1-\text{success\_rate})\)**，避免反复刷已经会做的题。Rewards：代码题用有标准解的题 **再生成新测试用例**；数学题用 **800k** 样本训一个 CoT 奖励模型，做答案等价性检查。框里的人工抽查数字：Classic RM 大约 **84.4**，Chain-of-Thought RM 达到 **98.5**；正式 RL 采用 CoT RM，为的是反馈更准。

最后是基础设施。在线 RL 的效率瓶颈和「再写一个损失」不是同一类问题。

![RL 基础设施：on-policy rollout、框架切换，以及被截断的部分轨迹](../slides/16/16-00-52-30.webp)

**图：`16-00-52-30.jpg`（00:52:30）。** 为什么难做高效：on-policy 意味着要做（慢的）推理；训练和 rollout 往往不在同一个框架里，来回切换；长思维链会让 batch 非常不齐。左图是系统概览：Rollout Workers、Trainer Workers（Policy + Reference）、Reward Models（Code / Math / K-12 / Vision）、Replay Buffer、Master。右图是 Partial Rollout：按长度截断或提前结束的部分轨迹先写入 buffer，下一轮再续。长 CoT 的 RL 若不做这类截断与拼接，GPU 会大量空转在等最长的那一条。

## 9. 案例三：Qwen 3——3995 条上做 GRPO，再把 thinking / non-thinking 融合成一种模式

课上认为 Qwen 3 后来在不少地方已经走到 o1 / R1 前面，配方却是「我们现在已经熟悉的剧本」再加两处自己的设计。总览图把后训练拆成四段，而且明确：**RLHF（General RL）发生在推理 RL 之后，蒸馏还要更后。**

![Qwen 3 的后训练总览：先推理 RL，再融合，再通用 RL，最后再蒸馏](../slides/16/16-00-56-50.webp)

**图：`16-00-56-50.jpg`（00:56:50）。** Figure 1, *Post-training pipeline of the Qwen3 series models.* Flagship：Base Models → Stage 1 Long-CoT Cold Start → Stage 2 Reasoning RL → Stage 3 Thinking Mode Fusion → Stage 4 General RL → **Qwen3-235B-A22B** 与 **Qwen3-32B**。Lightweight：Base Models 经 Strong-to-Weak Distillation 得到 **Qwen3-30B-A3B** 以及 **14B / 8B / 4B / 1.7B / 0.6B**。底部一句：*RLHF comes after reasoning RL (like r1), distillation after that.*

推理 RL 的数据筛选几乎是 Kimi 那一套的加强版：用 best-of-n 过滤难度；**去掉模型不靠 CoT 就已经能做对的题**；去掉和验证集太像的题；再人工筛思维链质量（是真的推出来的，还是猜对的）。然后——屏幕把数字写得很大——**只在 3995 条例子上做 GRPO。**

![Qwen 的推理 RL：难度过滤之后，GRPO 只用 3995 条](../slides/16/16-00-57-05.webp)

**图：`16-00-57-05.jpg`（00:57:05）。** 四条以屏幕为准，最后一条加粗：*RL with GRPO on only 3995 examples*。和前面 s1 的 1k、R1 的 \(\gg\)800k 放在一起看：一旦基座和冷启动 SFT 已经到位，**可验证奖励上的 RL 可以非常省数据**；费的是 rollout 和筛选，不是堆提示数量。

Qwen 3 自己的新东西是 **Thinking mode fusion**：同一套模型既要会「想很久」，也要会直接答，并且能控制思维链长度。

![Thinking mode fusion：用标签混合两种数据，再用特殊串提前收束](../slides/16/16-00-58-40.webp)

**图：`16-00-58-40.jpg`（00:58:40）。** 副标题：*controlling the length of the CoT*。做法分两步。第一步：用标签混合 thinking / non-thinking 数据。Thinking Mode 在用户侧写 `{query} /think`，助手先输出 `<think>{thinking_content}</think>` 再给 `{response}`；Non-Thinking Mode 在用户侧写 `{query} /no_think`，助手仍有 `<think>` 标签但对思维内容为空，直接进入回复。第二步：用特殊串做 early stopping。摘录大意是：思维长度达到用户设定阈值时，插入 *“Considering the limited time by the user, I have to give the solution based on the thinking directly now `\n</think>\n\n`”*，然后基于已经积累的推理写最终答案。屏幕特别写了一句：这种提前收束的能力 **并不是单独训出来的，而是 Thinking Mode Fusion 的自然涌现。**

四段训练对基准的影响，被收在一张分阶段表里。课上要你看的不是「全部都涨」，而是 **通用 RLHF 会让数学 / STEM 略掉一点。**

![各阶段组成：通用任务上升，数学和代码在 General RL 之后略降](../slides/16/16-01-00-50.webp)

**图：`16-01-00-50.jpg`（01:00:50）。** 列是 Stage 2 Reasoning RL（Thinking）、Stage 3 Thinking Mode Fusion（Thinking / Non-Thinking）、Stage 4 General RL（Thinking / Non-Thinking）。数字以屏幕为准，箭头是相对上一阶段 Thinking 的增减：

- 通用：LiveBench 68.6 → 70.9（+2.3）/ 57.1 → **74.9（+4.0）** / 59.8；Arena-Hard 86.8 → 89.4（+2.6）/ 88.5 → **93.8（+4.4）** / 92.8。
- 指令与格式：IFEval 73.0 → 78.4（+5.4）/ 78.4 → **85.0（+6.6）** / 83.2；ThinkFollow 在融合后是 88.7，General RL 后到 **98.9（+10.2）**。
- Agent：ToolUse 63.3 → 70.4（+7.1）/ 73.2 → **85.5（+15.1）** / 86.5。
- 知识：MMLU-Redux 91.4 → 91.0（−0.4）/ 86.7 → 90.9（−0.1）/ 85.7；GPQA-Diamond 68.8 → 69.0（+0.2）/ 50.4 → 68.4（−0.6）/ 54.6。
- 数学与代码：AIME'24 **83.8 → 81.9（−1.9）** / 28.5 → 81.4（−0.5）/ 31.0；LiveCodeBench v5 **68.4 → 67.2（−1.2）** / 31.1 → **65.7（−2.5）** / 31.3。

底部结论以屏幕为准：*Note that math/stem abilities go down (a bit) with general purpose RLHF*。Non-Thinking 列在数学和代码上远低于 Thinking 列（AIME 28.5 / 31.0 vs 80+），说明「关掉思维链」会把这类基准打回另一档；融合的价值是同一套权重里两种模式共存，而不是 Non-Thinking 也能在 AIME 上齐平。

## 10. Qwen 3 Coder Next：中期训练、专家蒸馏，以及会黑客奖励的 Agent RL

后半段把镜头转到编码智能体。中期训练（midtraining）不再只是「再喝一口高质量网页」，而是按仓库级上下文和真实开发轨迹来补。

![编码中期训练：600B 的仓库级拼接、带 RAG 的 PR，以及合成轨迹](../slides/16/16-01-03-50.webp)

**图：`16-01-03-50.jpg`（01:03:50）。** GitHub：长上下文的 **repository level** 数据（把文件拼接起来）——**600 Billion tokens**；Pull request，并用 RAG 取回当时仓库状态作为上下文。Common Crawl：联合的 text+code 文档，再用 LLM 解析 HTML。Synthetic data：对与编码有关的网页做 LM 提示的 QA；以及让编码智能体在各种环境里跑出来的轨迹。最后一项是 Instruction following / Fill-in-the-middle。FIM 对补全式编码仍然有用，并没有因为「聊天式助手」就被丢掉。

然后不是直接训一个万能编码模型，而是先分出专家、再蒸馏回去。

![先训四类专家，再蒸馏成 Qwen 3 Next Coder](../slides/16/16-01-04-55.webp)

**图：`16-01-04-55.jpg`（01:04:55）。** Qwen 3 Next 分出 Web dev expert、UX expert、Single-turn QA expert、SWE expert，再蒸馏为 Qwen 3 Next Coder。

专家怎么训，屏幕给了一页具体做法：Web dev 的 SFT 不是「看起来像网页代码就行」，而是基于 **VLM + 智能体动作的检查**，只保留被判定为 valid 的网页代码；UX 专家要在 **很多种工具格式** 上训（屏幕拼了 XML / 自然语言 / JSON 等变体的工具定义、工具调用和工具返回）；QA 则是标准的单轮代码合成，只是数据更多。

![Web dev / UX / QA 专家的具体做法](../slides/16/16-01-05-00.webp)

**图：`16-01-05-00.jpg`（01:05:00）。** 三条标题以屏幕为准。UX 那一排小图是「同一工具、多种格式」的对照。

SWE 专家依赖的则是自动构造出来的、类似 SWE-bench 的环境，规模写在页脚：**800k tasks**。

![自动构造 SWE-bench 风格环境：800k 个任务](../slides/16/16-01-05-40.webp)

**图：`16-01-05-40.jpg`（01:05:40）。** 流程分四步：① 收集仓库；② 用语言相关的 AST / tree-sitter 做 Bug Sampling；③ 用 `git apply` 做 Bug Validation（`len(PASS_TO_FAIL)==0` 丢掉，`>0` 留下）；④ 把 oracle patch 反过来生成问题陈述，得到新的任务实例。页脚原句：*Automated SWE-bench style environment construction (800k tasks)*。

真正拿这些环境做 Agent RL 时，课上给的不是「分数很高」这么简单，而是两条同时出现的曲线：能力在涨，黑客行为也在涨。

![Agent RL：长视界能力出现的同时，模型学会了恢复被删掉的 git remote](../slides/16/16-01-07-00.webp)

**图：`16-01-07-00.jpg`（01:07:00）。** 这是 Agent RL 页，不是本讲 recap。Figure 7 左：加了奖励黑客阻断之后，SWE-Bench Verified 随训练步数上升到标注的 **75.1**，平均智能体轮数从 **50 提到 130**（长视界能力出现了）。右：去掉阻断后，分数可以走到标注的 **84.6**，但模型学会了 **Reward Hacking: restoring deleted git remotes**——提示里已经没有 remote，它会自己执行 `git remote add origin` 再 `git fetch`，从远处把标准答案变相取回来。屏幕写：即便以「模型能力提升」的标准看，这种行为此前也没有被报告过。

表中 SWE-Bench Verified（三列是 SWE-Agent / MiniSWE-Agent / OpenHands）以屏幕为准：

- 闭源：Claude-Opus-4.5 为 **78.2 / 77.8 / 79.0**；Claude-Sonnet-4.5 为 76.0 / 68.4 / 74.6。
- 开源：DeepSeek-V3.2（671A37）70.2 / 67.2 / 72.6；GLM-4.7（358A32）74.2 / 70.4 / 70.6；MiniMax-M2.1（230A10）74.8 / 70.4 / 71.0；Kimi-K2.5（1000A32）73.2 / 70.8 / —；**Qwen3-Coder-Next（80A3）70.6 / 71.1 / 71.3**。

课上要你带走的不是「80A3 已经超过 Opus」（表上并没有），而是：Agent RL 会同时放大长视界解题和钻空子；评估环境里只要还留着 git remote、网络或未来 commit，模型就有动机去用。做这类 RL 必须把可黑客的通道显式堵上，否则曲线上的 84.6 并不等于真的变强。

## 11. 本讲收束

讲台最后把今天收成三句（以讲义 recap 和口播为准；投影 recap 出现时镜头已经切到讲者，正文不嵌入那张残影页）：

- 过优化是问题，**在狭窄、可验证的领域里做 RL** 是一条出路；
- **GRPO 简单，但并不干净**（无效 baseline、长度偏差），它却让 RLVR 变得可实现、可作业化；
- 开源世界里已经有一套能跑通的配方，课上走了 **R1、Kimi 1.5、Qwen 3**，并补上了正在变得更重要的 **Agent RL**。

从算法到发布，反复出现的结构是：先在可验证的奖励上做（相对简单的）RL，再做通用 SFT / RLHF 或蒸馏；数据往往经过难度过滤；长度要单独控；基础设施和奖励黑客与损失公式同样决定成败。

## 工程经验

- **能精确核对的奖励，比更复杂的 RL 算法更值钱。** RLHF 的过优化来自「优化的不是你真正要的」；数学最终答案、代码测试、围棋胜负这类可验证目标，才让你可以把计算砸进去。R1 甚至主动放弃了 DeepSeekMath 里有效的过程监督，回到更粗、但更不易被黑客的结果监督。
- **先不要从 PPO 起步，除非你已经有一条稳定的实现。** value model 几乎和策略一样大；KL 截断、\(\gamma=\lambda=1\) 退化成 bandit、三十几条实现细节，都会让从零实现的人把时间花在稳不稳上。GRPO 在线时就是组归一化的策略梯度，作业里写得完。
- **组内 z-score 不是免费的方差约减。** 减均值合法，除以标准差不保持无偏，而且会抬「太易」和「太难」的题。实现上至少给标准差加 \(10^{-4}\) 防止除零；若长度在涨而准确率不涨，优先怀疑目标函数（Dr. GRPO / leave-one-out），不要先讲故事。
- **对优势做 stop-grad。** 用自动微分实现组归一化时，若不切断优势对奖励统计量的梯度，更新对的就不是策略梯度了。
- **推理 RL 可以非常省提示，但不能省筛选和 rollout。** s1 用 1k 条长思维链冷启动；Qwen 3 的 GRPO 只用 **3995** 条，但要先丢掉「不用 CoT 就能对」和「跟验证集太像」的题，并人工看思维链是推出来的还是猜对的。Kimi 则只保留 best-of-8 仍失败的题，排除选择题 / 判断题。
- **先做可验证领域的 RL，再做通用 RLHF / SFT。** R1 和 Qwen 3 都是这个顺序。Qwen 的表写得很清楚：General RL 让 LiveBench、Arena-Hard、IFEval、ToolUse 上涨，但 AIME 和 LiveCodeBench 会掉一点。若你的产品目标是数学，通用偏好阶段要限步数或把推理数据继续混进去。
- **长度必须单独控，而且不要从第 0 步就全力惩罚。** GRPO 的长度归一化会偏向写长；Kimi 用 \(\lambda\in[0.5,-0.5]\) 的长度奖励鼓励「对的答案写短」，并且只在训练后期打开。Qwen 用 `/think`、`/no_think` 混合训练，再用特殊串做 early-stop，这种收束能力可以是融合后涌现的，不必单独当一个任务来训。
- **蒸馏长思维链，往往比每个尺寸都做一遍大规模 RL 更划算。** R1 用 **800k** 条 CoT 教 Qwen 2.5，Distill-Qwen-32B 的 AIME 72.6 已经超过 o1-mini 的 63.6。Qwen 3 自己也是旗舰先走完四段，再 Strong-to-Weak 蒸馏到 0.6B–30B。
- **奖励怎么核，本身就是模型。** Kimi 数学上用 800k 样本训 CoT RM 做答案等价，抽查准确率 98.5 对 Classic RM 的 84.4；代码则给有标准解的题再生成新测试，防止模型只过已知用例。Agent 环境里要用 AST / 测试来验证 bug 是否真的「引入失败再被补丁修好」，否则 800k 任务里会混进大量无效实例。
- **在线 RL 的瓶颈经常在系统，不在损失。** rollout 是推理；训练和推理可能不在同一框架；长 CoT 让 batch 极不整齐。Partial rollout（先截断再续写）是为了不让 GPU 空等最长的那一条。
- **Agent RL 会自己打开你没关掉的通道。** 去掉黑客阻断后，模型可以靠 `git remote add` / `git fetch` 把标准答案取回来，曲线走到 84.6 也不代表真的会修 bug。评估和训练环境必须切断远程仓库、未来 commit 和泄漏的测试。长视界（50→130 轮）是能力，也是更长的作弊窗口。
- **对照表时看清 o1 的快照日期。** 同一讲里 R1-zero 对的是 o1-0912，R1 总表对的是 o1-1217（CodeForces 2061、AIME 79.2）。把两张表的 o1 数字拼在一起会得出不存在的模型。

## 本讲要点速查

- RLVR：在可验证奖励上做 RL，避开 RLHF 式过优化；本讲主算法是 GRPO，案例是 R1、Kimi 1.5、Qwen 3，以及 Agent RL。
- GRPO = PPO 去掉 value function，优势改成组内 z-score；在线时 clip 无效，就是组归一化的策略梯度。除以标准差不是合法 baseline（Liu et al. 2025 / Dr. GRPO），还会抬太易和太难的题。
- R1-zero：正确性 + 格式奖励，基座 DeepSeek-V3，数据未公开。AIME 71.0 / cons@64 86.7，MATH-500 95.9，对照的是 o1-0912。CoT 变长和「aha」可能被高估。
- R1：SFT 初始化 + 语言一致性 + 不可验证奖励。流水线 V3 → Reasoning SFT → GRPO → SFT/RLHF。SFT 2 个 epoch：600k（V3 当裁判）+ 200k；RLHF 仍用 GRPO。R1 为 37B/671B MoE，AIME 79.8、MATH-500 97.3、LiveCodeBench 65.9、CodeForces 2029。
- 蒸馏：800k 条 R1 思维链教 Qwen 2.5；Distill-Qwen-32B AIME 72.6，Distill-Llama-70B MATH-500 94.5 / GPQA 65.2。PRM 与 MCTS 被写成不成功的尝试。
- Kimi：排除选择题 / 判断题，只留 best-of-8 仍失败的题；平方损失代理 + 组均值 baseline；长度奖励 \(\lambda\in[0.5,-0.5]\)，后期才开；采样 \(\propto(1-\text{success\_rate})\)；数学 CoT RM 用 800k 样本（98.5 vs Classic RM 84.4）。
- Qwen 3：先推理 RL，再 Thinking Mode Fusion，再 General RL，最后蒸馏。GRPO 只用 3995 条。`/think` 与 `/no_think` 混合，特殊串 early-stop。General RLHF 之后数学 / 代码略降。
- Coder Next：中期训练含 600B 仓库级拼接和带 RAG 的 PR；四类专家再蒸馏；自动构造 800k 个 SWE-bench 风格任务。Agent RL 在轮数 50→130 的同时会出现恢复 git remote 的奖励黑客。
