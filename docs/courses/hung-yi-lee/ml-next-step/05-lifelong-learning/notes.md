# 李宏毅机器学习专题 05：终身学习（Life Long Learning, 1/7–7/7）完整学习笔记

> **课程来源**：李宏毅（Hung-yi Lee）《Machine Learning Next Step》播放列表第 25–31 集（共 7 集，总时长约 67 分钟）
> **整理目标**：可完全替代观看原视频的简体中文学习文档，逐集完整覆盖全部概念、公式推导、几何直觉、实验数据、课堂问答与 29 张 1920×1080 原画幅关键 PPT 截图。

---

## 课程总览与分集导航

| 分集 | 播放列表序号 | 原视频标题与链接 | 时长 | 核心主题 |
| :--- | :---: | :--- | :---: | :--- |
| **Part 1/7** | 第 25 集 | [Life Long Learning (1/7)](https://www.youtube.com/watch?v=7qT5P9KJnWo) | 13:51 | 终身学习定义、三大核心挑战、手写数字与 bAbI 问答实验、灾难性遗忘 |
| **Part 2/7** | 第 26 集 | [Life Long Learning (2/7)](https://www.youtube.com/watch?v=X7aWP6LngEs) | 07:25 | Multi-task Learning 的存储/算力局限与上界定位、EWC 核心思想与正则化目标函数 |
| **Part 3/7** | 第 27 集 | [Life Long Learning (3/7)](https://www.youtube.com/watch?v=8uo3kJ509hA) | 12:04 | EWC 二维误差曲面直觉、二阶导数守卫、对抗攻击课堂问答、Permuted MNIST 实验与 SI/MAS 演进 |
| **Part 4/7** | 第 28 集 | [Life Long Learning (4/7)](https://www.youtube.com/watch?v=UgLx4rjcCO8) | 04:39 | 基于生成模型的伪数据回放（Deep Generative Replay）、新增类别与网络结构变化（LwF / iCaRL） |
| **Part 5/7** | 第 29 集 | [Life Long Learning (5/7)](https://www.youtube.com/watch?v=W37WANBMUTM) | 03:19 | 知识迁移（Knowledge Transfer）、为何不为每个任务单独训模型、LLL vs Transfer Learning |
| **Part 6/7** | 第 30 集 | [Life Long Learning (6/7)](https://www.youtube.com/watch?v=D4aN7urRp3E) | 14:15 | 评估矩阵与三大指标（ACC / BWT / FWT）、梯度情景记忆（GEM / A-GEM）与课堂问答 |
| **Part 7/7** | 第 31 集 | [Life Long Learning (7/7)](https://www.youtube.com/watch?v=CubL463rhsQ) | 11:35 | 模型扩张（Progressive NN / Expert Gate / Net2Net）、课程学习（任务顺序反转实验）与 Taskonomy |

---

## Part 1/7：终身学习的定义、三大核心挑战与灾难性遗忘

> 对应视频：第 25 集 [Life Long Learning (1/7)](https://www.youtube.com/watch?v=7qT5P9KJnWo)（13:51）

### 1.1 人类单脑学习 vs 传统机器学习的「一任务一模型」

人类从小学、初中、高中、大学到工作，**一生都只用同一个大脑在不断学习新技能**；但传统机器学习的范式却截然相反：每做一个新作业（从作业 1 到作业 3），我们都会**从零开始训练一个完全独立的新神经网络**。

由此引出终身学习最根本的问题：**「能不能每次作业都训练同一个类神经网络呢？」**

![人类单脑学习与机器学习一任务一模型的对比](slides/p1_01_intro_same_brain.webp)

### 1.2 Life Long Learning (LLL) 的定义与别名

**一直使用同一个模型不断学习新任务**的范式，称为 **Life Long Learning（终身学习）**，常缩写为 **LLL**（三个 L，老师调侃「不是 LOL」）。在不同学术文献中，这一领域也有多种同义名称：

- **Continuous Learning / Continual Learning**（持续学习）
- **Never Ending Learning**（永无止境学习）
- **Incremental Learning**（增量学习）

理想中的终身学习流程是递进累积技能的：
1. 先学 Task 1（如作业 1 的 PM2.5 预测）→ 模型掌握技能 1；
2. 再学 Task 2（如预测个人年收入）→ 模型同时掌握技能 1 与技能 2；
3. 再学 Task 3（如作业 3 的图像识别）→ 模型同时掌握技能 1、2、3；
4. 如此不断学习成千上万个任务，最终演化为无所不能的通用智能（PPT 中以终结者「天网 Skynet」作趣味示意）。

![Life Long Learning 定义、别名与多任务技能累积愿景](slides/p1_02_lll_definition.webp)

### 1.3 实现终身学习必须解决的三大核心问题

要让单个模型持续学习众多任务，至少需要攻克以下三个问题（构成整套课程的三大主线）：

1. **Knowledge Retention（知识保留），但不能陷入 Intransigence（顽固不化）**：
   - 许多人误以为机器记忆力极佳、学过就不会忘，事实恰恰相反——神经网络在学新任务时，会把旧任务的知识忘得一干二净。
   - 但**保留旧知识的同时，绝不能牺牲学习新任务的能力**。**Intransigence** 意为「不妥协、固执」：如果为了保护旧知识而把参数彻底锁死、拒绝学习新任务，那就违背了终身学习的初衷。这就是经典的**稳定性-可塑性困境（Stability-Plasticity Dilemma）**。
2. **Knowledge Transfer（知识迁移）**：
   - 希望模型学会前序任务后，能够「触类旁通」，把旧知识迁移到新任务上加速或提升新任务表现，甚至在学完新任务后反过来加深对旧任务的理解。
3. **Model Expansion（模型扩张），但必须兼顾 Parameter Efficiency（参数效率）**：
   - 当任务数量极大、超出原网络容量上限时，模型需要能够动态增长（增加神经元/模块）；但参数量的增长速度必须明显慢于任务数量的增长速度，否则最终仍会面临存不下的困境。

![终身学习的三大核心挑战：知识保留、知识迁移与模型扩张](slides/p1_03_three_challenges.webp)

### 1.4 案例一（图像识别）：手写数字的顺序学习 vs 联合学习

为了直观感受神经网络的「脑洞有多大」，老师展示了一个极简的视觉实验：

- **模型结构**：仅 **3 层、每层 50 个神经元**的小型全连接神经网络。
- **两个高度相似的任务**：同为手写数字辨识（识别数字「0」等），但输入分布略有差异：
  - **Task 1**：加了随机噪声的手写数字图像；
  - **Task 2**：没有噪声的干净手写数字图像。

**阶段 1：先学 Task 1**
- 用常规梯度下降训练几个 epoch 后，同时在 Task 1 与 Task 2 的测试集上评估：
  - Task 1 准确率：**90%**；
  - Task 2 准确率：**96%**（此时模型**从未见过 Task 2 的训练数据**！因为 Task 2 比 Task 1 更干净简单，Task 1 学到的特征直接产生了 **Transfer Learning** 效果）。

**阶段 2：在 Task 1 权重基础上继续学 Task 2**
- 不再随机初始化参数，而是**直接拿学完 Task 1 的网络权重作为初始化参数**，用 Task 2 的训练数据继续做梯度下降微调（相当于用「同一个大脑」继续学习）。
- 结果令人震惊：
  - Task 2 准确率仅小幅提升 1%（**96% → 97%**）；
  - Task 1 准确率却惨遭腰斩式暴跌（**90% → 80%**），出现了明显的 **Forget!!!**

![图像识别实验：3层50神经元网络在先学Task 1再学Task 2时遗忘Task 1](slides/p1_04_mnist_forgetting.webp)

**阶段 3：排除「网络太小装不下」的怀疑——联合多任务训练**
- 有人可能会质疑：是不是 3 层每层 50 个神经元容量太小，根本同时装不下两个任务？
- 验证方法：将 Task 1 与 Task 2 的训练数据**全部混合倒进同一个数据库**，每次随机采样包含两类任务的 mini-batch 一起做梯度下降（Joint / Multi-task Training）。
- 结果：完全相同的网络，在 Task 1 上达到 **89%**，在 Task 2 上达到 **98%**！
- 结论：**网络本身完全有能力把 Task 1 和 Task 2 同时学好**，仅仅因为学习方式从「同时学」变成了「先学 1 再学 2」，它就把旧任务忘掉了。

![对比顺序训练与联合训练：网络明明能同时学好Task 1和Task 2](slides/p1_05_mnist_multitask_vs_seq.webp)

### 1.5 案例二（自然语言问答）：bAbI 20 题型顺序遗忘实验

老师进一步给出一个自然语言处理领域的问答（Question Answering）实验（由台湾大学何振豪同学提供实验结果）：

- **任务与模型**：给定一段短文（document）和一个问题（question），让深度神经网络输出答案。实验采用 **QRN（Query-Reduction Network）**，逐句读入文章并结合问题向量进行推理。
- **数据集**：经典问答语料库 **bAbI**（Weston et al., arXiv:1502.05698），由规则模板生成，包含 **20 种不同题型**（如问 Who、问 Where、基础演绎推理等，属于检验机器阅读理解的最基础「幼儿园等级」基准）。
- **实验方式**：让同一个 QRN 模型按顺序从第 1 种题型一直学到第 20 种题型，每学完一个题型就测试它在各题型上的准确率。

![文本问答实验设置：QRN架构与bAbI语料库20种问答任务](slides/p1_06_babi_qa_setup.webp)

观察三个代表性题型的准确率变化曲线（横轴为学完第 1~20 个任务后的模型，纵轴为准确率）：

1. **Task 5（Three Argument Relations，三元关系，问 Who）**：
   - 例题：「Mary gave the cake to Fred. Fred gave the cake to Bill. Jeff was given the milk by Bill. Who gave the cake to Fred? → **Mary**; Who did Fred give the cake to? → **Bill**」。
   - 曲线表现：学完前 4 个题型时准确率为 0%；**学完 Task 5 时瞬间飙升至 100%**；但**一旦学完 Task 6，准确率立刻断崖式跌回 0%**，此前所学荡然无存！
2. **Task 10（Indefinite Knowledge，不确定知识）**：
   - 例题：「John is either in the classroom or the playground. Sandra is in the garden. Is John in the classroom? → **maybe**; Is John in the office? → **no**」。
   - 曲线表现：学完 Task 10 达到 **100%**，学完 Task 11 立刻归零；有趣的是，当学完 **Task 17 与 Task 18** 时（由于题型与 Task 10 有相似性），Task 10 准确率竟短暂回升至约 **40%**，随后学完 Task 19 又跌回 0%。
3. **Task 15（Basic Deduction，基础演绎推理）**：
   - 例题：「Sheep are afraid of wolves. Cats are afraid of dogs. Mice are afraid of cats. Gertrude is a sheep. What is Gertrude afraid of? → **wolves**」。
   - 曲线表现：同样仅在刚学完 Task 15 时达到 **100%**，学完 Task 16 后立刻归零。

![bAbI顺序学习中Task 5、Task 10、Task 15的断崖式遗忘曲线](slides/p1_07_babi_sequential_forgetting.webp)

**顺序学习 vs 20 任务联合学习**：
- 如果把 20 种题型的数据混在一起联合训练（Jointly training the 20 tasks），**同一个 QRN 模型**除了极难的 Task 19 表现较低外，其余几乎所有题型都能取得相当高（多数 60%–100%）的准确率。
- 老师引用《孟子》名言精准总结这一现象：**「是不为也，非不能也」**——模型不是参数量不够学不会，而是顺序训练机制导致它把已经学会的知识覆盖掉了。

![bAbI顺序训练与联合训练对比：是不为也，非不能也](slides/p1_08_babi_seq_vs_joint.webp)

### 1.6 灾难性遗忘（Catastrophic Forgetting）

这种「一学新任务就把旧任务几乎全忘光」的现象，在学术界被称为 **Catastrophic Forgetting（灾难性遗忘）**。之所以加上 **Catastrophic（灾难性的）** 这一强烈修饰词，是因为人类也会正常遗忘，但人类的遗忘是渐进且可保留主干的；而神经网络的遗忘就像「脑袋破了个洞，上面刚倒进新水，旧水就从脑后全漏光了」。

![灾难性遗忘经典示意图：脑袋漏水](slides/p1_09_catastrophic_forgetting.webp)

---

## Part 2/7：多任务学习的局限与弹性权重巩固（EWC）核心思想

> 对应视频：第 26 集 [Life Long Learning (2/7)](https://www.youtube.com/watch?v=X7aWP6LngEs)（07:25）

### 2.1 为什么不能直接用 Multi-task Learning 解决遗忘？

既然把历史任务数据与新任务数据混在一起做 **Multi-task Training（多任务训练）** 就能避免遗忘，为什么还需要研究终身学习？假设机器一生要学习 **1000 个任务**，当学到第 1000 个任务时，若采用多任务训练，会暴露两大致命瓶颈：

1. **Storage issue（存储瓶颈）**：
   - 你必须永久保存第 1 到第 999 个任务的全部原始训练数据，等于让机器「背负着整个人生读过的所有教科书在路上行走」，这在现实存储与隐私合规上都不可行。
2. **Computation issue（算力瓶颈）**：
   - 每次学第 1000 个新任务，都必须把前 999 个任务的全部数据重新拿出来混合训练。若单个任务原本需训练 1 天，混在一起训练就要耗时 **1000 天**，算力随任务数线性/超线性爆炸。

因此，学术界将 **Multi-task Training 视为 Life Long Learning 的性能上界（Upper Bound）**——论文通常用它来衡量某个 LLL 算法距离「保存全部历史数据重训」的理想天花板有多近，但 LLL 的真正目标是在**不保存（或极少保存）旧数据、不做全量重训**的前提下克服灾难性遗忘。

![Multi-task Learning的存储与算力瓶颈及其作为LLL性能上界的定位](slides/p2_01_multitask_upper_bound.webp)

### 2.2 Selective Synaptic Plasticity 与 EWC 基本思想

解决灾难性遗忘最经典的一类方法称为 **Selective Synaptic Plasticity（选择性突触可塑性）**，代表作为 **Elastic Weight Consolidation（EWC，弹性权重巩固）**：

- **Elastic（弹性的）**：不同参数受到的束缚松紧不同，具有弹性；
- **Consolidation（巩固/保护）**：把对旧任务至关重要的权重巩固保护起来。

**核心直觉**：神经网络学完旧任务后，并非所有参数都同等重要——**某些权重一旦改动，旧任务就会立刻崩溃；另一些权重则对旧任务几乎没有影响**。因此，在学习新任务时，我们只大幅调整「不重要」的参数，而尽量固定「重要」的参数。

### 2.3 EWC 损失函数逐项剖析

设在过去任务上学完后得到的模型参数向量为 $\theta^b$（包含网络中所有的权重与偏置），其第 $i$ 个参数记为 $\theta_i^b$。我们为每一个参数 $\theta_i^b$ 分配一个**「守卫（guard）」** $b_i \ge 0$，用来量化该参数对旧任务的重要程度。

在学习当前新任务时，原本只需最小化新任务的损失函数 $L(\theta)$；在 EWC 中，我们改为最小化带有加权二次惩罚项的新损失函数 $L'(\theta)$：

$$L'(\theta) = L(\theta) + \lambda \sum_i b_i \left(\theta_i - \theta_i^b\right)^2$$

每一项的精确物理意义如下：
- **$L'(\theta)$**：最终要优化的总损失函数（Loss to be optimized）；
- **$L(\theta)$**：当前新任务的原始损失函数（Loss for current task）；
- **$\theta_i$**：当前正在学习的新模型第 $i$ 个参数（Parameters to be learned）；
- **$\theta_i^b$**：旧任务学完后保存下来的第 $i$ 个参数值（Parameters learned from previous tasks）；
- **$b_i$**：第 $i$ 个参数的「守卫」权重，刻画该参数对旧任务有多重要（How important this parameter is）；
- **$\lambda$**：平衡「学好新任务」与「保护旧任务」的超参数。

![EWC损失函数各项物理意义拆解](slides/p2_02_ewc_loss_anatomy.webp)

### 2.4 极端情况分析与广义正则化视角

通过两个极端取值可以彻底看清守卫 $b_i$ 的作用机制：
- **当 $b_i = 0$ 时**：惩罚项中对应分量消失，**对 $\theta_i$ 没有任何约束**，学习新任务时可以任意调整 $\theta_i$；
- **当 $b_i = \infty$ 时**：只要 $\theta_i$ 稍微偏离 $\theta_i^b$ 就会产生无穷大惩罚，因此**强制锁定 $\theta_i = \theta_i^b$**，在训练过程中严禁改动。

从正则化（Regularization）角度理解：
- 传统的 $L_1 / L_2$ 正则化是希望参数 $\theta$ **不要离零向量 $\mathbf{0}$ 太远**（各向同性惩罚）；
- **EWC 本质上是一种各向异性的定向正则化**：它希望新参数 $\theta$ **在某些重要方向上靠近旧参数 $\theta^b$**，而在不重要方向上保持自由探索空间。

![EWC作为各向异性正则化项以及b_i=0和无穷大的边界条件](slides/p2_03_ewc_regularization_bounds.webp)

---

## Part 3/7：EWC 的几何直觉、二阶导数守卫、实验对比与家族演进

> 对应视频：第 27 集 [Life Long Learning (3/7)](https://www.youtube.com/watch?v=8uo3kJ509hA)（12:04）

### 3.1 二维参数空间误差曲面与遗忘的几何机理

假设一个极简神经网络只有两个参数 $\theta_1$ 和 $\theta_2$。下图中左右两图分别绘制了 Task 1 和 Task 2 的**误差曲面（Error Surface）**，**蓝色越深代表 Loss 越小**：

1. **学习 Task 1**：从随机初始点 $\theta^0$ 出发，沿 Task 1 的负梯度下降，最终收敛到深蓝色低谷 $\theta^b$（此时 Task 1 的 Loss 极小）；
2. **直接学习 Task 2**：把同一组参数 $\theta^b$ 搬到 Task 2 的误差曲面上。因为任务不同，$\theta^b$ 在 Task 2 上处于浅色高 Loss 区域。继续做普通梯度下降后，参数移动到了 Task 2 的深蓝中心 $\theta^*$；
3. **灾难性遗忘发生**：把 $\theta^*$ 放回 Task 1 的误差曲面，会发现它已彻底偏离深蓝谷底、落在了高 Loss 浅色区——模型于是忘掉了 Task 1！

![Task 1与Task 2二维误差曲面示意图：普通梯度下降如何引发Forget](slides/p3_01_error_surface_forgetting.webp)

### 3.2 如何确定守卫 $b_i$：二阶导数刻画曲率宽窄

如何自动计算每个参数的守卫值 $b_i$？不同论文有不同做法，**EWC 最直观的做法是计算旧任务损失函数在最优点 $\theta^b$ 处关于各参数的二阶导数（对应 Hessian 矩阵的对角元素，在原论文中用经验 Fisher 信息矩阵的对角线来高效近似）**：

$$b_i \approx \left. \frac{\partial^2 L_{\text{prev}}(\theta)}{\partial \theta_i^2} \right|_{\theta = \theta^b}$$

几何直觉极其清晰——把 $\theta^b$ 想象成山谷谷底：
- **沿 $\theta_1$ 方向切片**：曲线非常平缓，**二阶导数很小**（Small 2nd derivative），说明 $\theta^b$ 在 $\theta_1$ 方向处于宽敞的平坦盆地，左右大幅移动 $\theta_1$ 对 Task 1 的 Loss 几乎没影响 → **给很小的 $b_1$（「动到没关系」）**；
- **沿 $\theta_2$ 方向切片**：曲线非常陡峭，**二阶导数很大**（Large 2nd derivative），说明 $\theta^b$ 在 $\theta_2$ 方向处于狭窄的深峡谷，稍微挪动 $\theta_2$ 就会导致 Task 1 的 Loss 暴涨 → **给很大的 $b_2$（「动到会出事」）**。

![利用二阶导数判断误差曲面曲率并设定守卫b_i大小](slides/p3_02_second_derivative_guard.webp)

### 3.3 课堂深度问答：二阶导数与对抗攻击（Adversarial Attack）

课间有同学提问：「既然收敛点的一阶导数接近 0，在对抗攻击（Adversarial Attack）中是否也应该算二阶导数？」李宏毅老师给出了两个极具含金量的澄清：

1. **求导对象完全不同**：模型训练收敛时，是损失对**网络参数 $\theta$** 的一阶导数 $\nabla_\theta L(\theta) \approx 0$；而在对抗攻击中，我们修改的是**输入样本 $x$**，计算的是损失对输入的梯度 $\nabla_x L(x, y)$，它通常并不为 0。
2. **关于「隐藏梯度 / 让 $\nabla_x L = 0$」的对抗防御**：确实有不少防御论文在训练时加入惩罚项强行把输入一阶梯度压成 0，使基于梯度的白盒攻击失效。但对付这类「梯度混淆（Obfuscated Gradients）」防御并不需要算二阶导数，直接用之前讲过的**代理网络（Proxy Network）迁移攻击**即可轻松击破——老师顺带提到当年（ICLR 2018）一篇著名工作（Athalye et al., *Obfuscated Gradients Give a False Sense of Security*），指出 ICLR 接收的 9 篇防御论文中有 8 篇都被其直接攻破。

### 3.4 EWC 约束下的双赢更新轨迹

回到二维误差曲面：设定 **$b_1$ 很小、$b_2$ 很大**（即「可以动 $\theta_1$，但尽量不要动到 $\theta_2$」）。在学习 Task 2 时，原本无约束的梯度下降会直奔右上方 $\theta^*$（打红叉，会毁掉 Task 1）；而在 EWC 约束下，参数被限制在水平方向（沿 $\theta_1$）向右平移，最终收敛到右下方新的 $\theta^*$：
- 在 Task 2 上，新 $\theta^*$ 同样落入了深蓝低 Loss 区域；
- 投影回 Task 1 上，由于 $\theta_2$ 几乎未变，新 $\theta^*$ 依然稳稳停留在 Task 1 的深蓝低谷中，**成功兼顾两个任务！**

![EWC约束下的参数更新轨迹：锁定theta_2、沿theta_1找到双赢解](slides/p3_03_ewc_constrained_update.webp)

### 3.5 Permuted MNIST 实验：EWC vs L2 vs SGD（Intransigence 现形）

老师展示了 EWC 原论文在 **Permuted MNIST**（对 MNIST 像素做不同随机排列，构造 Task A、Task B、Task C 三个任务）上的经典实验曲线：

- **SGD（蓝线）**：学 Task B 时 Task A 准确率立刻下滑，学 Task C 时进一步暴跌——典型的**灾难性遗忘**。
- **$L_2$ 正则化（绿线，即所有参数 $b_i$ 设为同一常数）**：
  - 在 Task A 上虽然遗忘比 SGD 少，但观察 Task B 与 Task C 的曲线可以发现——**绿线根本学不起来！**
  - 这就是 Part 1 强调的 **Intransigence（顽固不化）**：不加区分地把所有参数都往旧权重拉，导致网络为了保旧而丧失了学习新技能的可塑性。
- **EWC（红线）**：
  - 在 Task A 上全程几乎保持水平零衰减；
  - 同时在 Task B 和 Task C 上都能迅速收敛到接近 SGD 的高准确率，**在「防遗忘」与「可塑性」之间取得了极佳平衡**。

![EWC原论文在Permuted MNIST上的实验结果：直观展示L2正则化的Intransigence现象](slides/p3_04_ewc_mnist_perm_results.webp)

### 3.6 选择性突触可塑性家族演进：EWC → SI → MAS

只要改变估计参数重要性 $b_i$ 的算法，就能衍生出整个方法家族（PPT 右下角贴心注明：**Synaptic = 突触的**）：

1. **Elastic Weight Consolidation (EWC)**（Kirkpatrick et al., PNAS 2017）：用旧任务收敛点的二阶导数 / 经验 Fisher 信息对角线计算 $b_i$。
2. **Synaptic Intelligence (SI)**（Zenke et al., ICML 2017，https://arxiv.org/abs/1703.04200 ）：在训练旧任务的整个在线优化路径上累积每个参数对 Loss 下降的贡献度来计算 $b_i$。
3. **Memory Aware Synapses (MAS)**（Aljundi et al., ECCV 2018，https://arxiv.org/abs/1711.09601 ）：
   - **最大亮点：不需要标注数据（Do not need labelled data）！**
   - 对比：EWC 计算参数对 Loss 的二阶导数，必须同时有 $(x, y)$ 成对标注数据才能算 Loss；而 **MAS 直接衡量参数微小扰动对网络输出函数 $F(x; \theta)$ 变化的敏感度**，因此**只需要无标注输入 $x$、不需要标签 $y$**，就能在任意无监督/测试数据流上在线估计 $b_i$，且论文报告效果优于 SI 与 EWC。

![EWC、SI与MAS三种选择性突触可塑性方法及其核心参考文献](slides/p3_05_ewc_si_mas_refs.webp)

---

## Part 4/7：基于伪数据生成的记忆回放与新增类别处理

> 对应视频：第 28 集 [Life Long Learning (4/7)](https://www.youtube.com/watch?v=UgLx4rjcCO8)（04:39）

### 4.1 Generating Data（深度生成回放 / Deep Generative Replay）

既然 Multi-task Learning 是 LLL 的性能上界，而唯一阻碍我们做 Multi-task Learning 的是「存不下历史原始数据」，研究者提出了一个极其巧妙的「奇招」：**用生成模型（Generative Model，如 GAN）把旧数据集「压缩」进神经网络里，需要时现场生成伪数据（Pseudo-data）！**

- **存储压缩直觉**：像 ImageNet 这样包含百万张图片的数据集可能高达 **200 GB**，直接保存极其困难；但训练一个能够生成 ImageNet 图像的生成器（Generator）神经网络，其权重文件可能只有**几百 MB**。
- **完整运转流程**：
  1. 在 Task 1 上，除了训练解题模型（Solve Task 1，如分类器），**额外训练一个 Task 1 生成器**（Generate Task 1 data）；
  2. 生成器训练完成后，**直接删除 Task 1 的全部原始训练数据**；
  3. 当 Task 2 到来时，用 Task 1 生成器合成一批 Task 1 的**伪数据**，与 Task 2 的**真实数据**混合，对解题模型执行 **Multi-task Learning**，同时学会解 Task 1 与 Task 2；
  4. 同步地，把生成的 Task 1 伪数据与 Task 2 真实数据混合，训练出一个新的**联合生成器（Generate Task 1&2 data）**，以便未来面对 Task 3、Task 4 时继续滚雪球式回放。

- **代表文献与局限性**：
  - NeurIPS 2017（Shin et al., *Continual Learning with Deep Generative Replay*，https://arxiv.org/abs/1705.08690 ）；
  - ICLR 2018（Wu et al., https://arxiv.org/abs/1711.10563 ）。
  - **老师客观评述**：生成 MNIST 这类简单手写数字尚可，但要让生成模型稳定生成高质量、高分辨率的复杂自然图像（且多轮迭代不发生模式坍塌与质量退化）依然非常困难，因此该方法在复杂现实任务中的实用性仍是尚待研究的问题。

![利用生成模型产生伪数据进行多任务回放的Deep Generative Replay架构](slides/p4_01_generative_replay.webp)

### 4.2 新增类别与网络结构变化（Adding New Classes）

前文讨论默认不同任务共享完全相同的网络结构（例如 Task 1 和 Task 2 都是 0–9 手写数字十分类）。但现实中经常遇到**新任务需要改变网络输出结构**的情形——例如 Task 1 是 10 分类，Task 2 是全新的另外 20 个类别的分类（即 **Class-Incremental Learning，类增量学习**）。

老师列出了该方向最具代表性的两篇里程碑文献供延伸阅读：
1. **Learning without Forgetting (LwF)**（Li & Hoiem, ECCV 2016，https://arxiv.org/abs/1606.09282 ）：
   - 共享底层特征提取网络，为新任务新增输出头（橙色）；训练新任务图像时，一方面让新头拟合新任务的真实标签（ground truth），另一方面用**旧模型在新任务图像上的输出响应（soft targets）作为知识蒸馏目标**去约束旧任务输出头，从而在不保存旧数据的前提下保住旧任务能力。
2. **iCaRL: Incremental Classifier and Representation Learning**（Rebuffi et al., CVPR 2017，https://arxiv.org/abs/1611.07725 ）：
   - 专为类增量学习设计，结合了少量代表样本（exemplars）管理、最近类均值（nearest-mean-of-exemplars）分类与表示学习蒸馏。

![新增类别与类增量学习代表方法：LwF与iCaRL](slides/p4_02_adding_new_classes_lwf_icarl.webp)

---

## Part 5/7：知识迁移（Knowledge Transfer）与终身学习 vs 迁移学习

> 对应视频：第 29 集 [Life Long Learning (5/7)](https://www.youtube.com/watch?v=W37WANBMUTM)（03:19）

进入终身学习的第二大核心主线：**Knowledge Transfer（知识迁移）**。

### 5.1 为什么不能为每个任务各自训练一个独立模型？

有同学自然会问：既然同一个模型学多任务会遗忘，为什么不像写课程作业那样，Task 1 训模型 1、Task 2 训模型 2、Task 3 训模型 3，彼此互不干扰，岂不彻底消灭遗忘？老师指出这一做法存在两大根本缺陷：

1. **无法实现跨任务知识迁移（Knowledge cannot transfer across different tasks）**：
   - 独立模型之间完全隔绝，无法「触类旁通」。老师举了一个极具共鸣的学习类比：**你先学了线性代数，再去听机器学习课程会更容易上手（前向迁移）；而听完机器学习后回头再看线性代数，又会对特征值、矩阵分解产生全新领悟（反向迁移）**。只有共用同一个模型，不同任务的知识才能互通有无。
2. **存储空间最终会耗尽（Eventually we cannot store all the models）**：
   - 当任务数达到 1000 个甚至更多时，物理上不可能长期保存 1000 个完全独立的模型，必须用单个模型承载尽可能多的技能。

![为每个任务单独训练模型的两大局限：无法知识迁移与存储耗尽](slides/p5_01_separate_models_limits.webp)

### 5.2 Life-Long Learning vs Transfer Learning

既然强调跨任务迁移，它和传统的 **Transfer Learning（迁移学习）** 有什么区别？

- **Transfer Learning**：先在 Task 1 上预训练，再在 Task 2 上微调（fine-tune）。它**只关心「学了 Task 1 后能否把 Task 2 做得更好」**，完全不在乎微调完 Task 2 后机器是否还记得怎么做 Task 1。
- **Life-Long Learning**：比 Transfer Learning 更进一步，要求**「鱼与熊掌兼得 / 吃烧饼不能掉芝麻」**——既要像 Transfer Learning 一样把 Task 1 的知识迁移过来把 Task 2 做好（**Knowledge Transfer**），又要确保学完 Task 2 后依然不会忘记 Task 1（**Knowledge Retention**）。从包含关系看，**LLL 包含了 Transfer Learning 要解决的问题，并叠加了防遗忘的更高要求**。

![Life-Long Learning与Transfer Learning的核心区别对比](slides/p5_02_lifelong_vs_transfer.webp)

---

## Part 6/7：终身学习评估指标体系与梯度情景记忆（GEM / A-GEM）

> 对应视频：第 30 集 [Life Long Learning (6/7)](https://www.youtube.com/watch?v=D4aN7urRp3E)（14:15）

### 6.1 终身学习的评估矩阵 $R$ 与三大核心指标

由于终身学习是一个较新的研究领域，不同论文各有评估习惯，但最通用的标准框架是构建一张 **$(T+1) \times T$ 的性能评估矩阵 $R$**（假设共有 $T$ 个顺序学习的任务）：

- **元素定义**：**$R_{i, j}$** 表示**在学完第 $i$ 个任务之后，模型在第 $j$ 个任务上的测试性能**。
  - 第 0 行（$i = 0$）表示模型刚随机初始化（Rand Init.）、尚未学习任何任务时，在各个任务 $1, \dots, T$ 上的初始表现 $R_{0, j}$；
  - 例如 $R_{2, 1}$ 表示学完 Task 1 和 Task 2 后，回头测 Task 1 的表现；$R_{T-1, T}$ 表示学完前 $T-1$ 个任务后，在**尚未学过的** Task $T$ 上的表现。
- **上下三角的物理含义**：
  - **当 $i > j$（下三角）**：Task $j$ 在过去已学过，观测 $R_{i, j}$ 用来检验**「学到 Task $i$ 时，Task $j$ 到底遗忘了多少？」**（衡量 Knowledge Retention）；
  - **当 $i < j$（上三角）**：Task $j$ 尚未学过，观测 $R_{i, j}$ 用来检验**「学完前 $i$ 个任务的知识，能否直接迁移到未来的 Task $j$？」**（衡量 Forward Knowledge Transfer）。

基于矩阵 $R$，可以严格定义三个最核心的定量指标（Lopez-Paz & Ranzato, NeurIPS 2017 GEM 论文标准）：

1. **平均准确率（Accuracy, ACC）**——矩阵最后一行求平均，衡量学完所有 $T$ 个任务后的整体最终实力：
   $$\text{Accuracy} = \frac{1}{T} \sum_{i=1}^{T} R_{T, i}$$

2. **反向迁移（Backward Transfer, BWT）**——衡量学完所有任务后，旧任务相比「刚学完、记忆犹新时」的性能变化平均值：
   $$\text{Backward Transfer} = \frac{1}{T - 1} \sum_{i=1}^{T - 1} \left( R_{T, i} - R_{i, i} \right)$$
   - **解读**：BWT **通常是负数**（因为机器往往会随后续学习逐渐遗忘旧任务，负得越少越好）；**如果 BWT 能做到正数，那就非常厉害**——意味着学习新任务不仅没有造成遗忘，反而产生了「触类旁通」的反向增益，让旧任务做得比刚学完时还要好！

3. **前向迁移（Forward Transfer, FWT）**——衡量在学习 Task $i$ 之前（仅学完前 $i-1$ 个任务），模型在 Task $i$ 上的零样本表现相比随机初始化基线 $R_{0, i}$ 的平均提升：
   $$\text{Forward Transfer} = \frac{1}{T - 1} \sum_{i=2}^{T} \left( R_{i-1, i} - R_{0, i} \right)$$
   - **解读**：FWT 越大，说明前期任务学到的表征对后续未见新任务的迁移帮助越强。

![终身学习评估矩阵R_ij与Accuracy、Backward Transfer、Forward Transfer三大公式](slides/p6_01_eval_matrix_metrics.webp)

### 6.2 梯度情景记忆：Gradient Episodic Memory (GEM) 与 A-GEM

真的存在能让 **Backward Transfer（BWT）变成正数** 的算法吗？老师重点介绍了 **Gradient Episodic Memory（GEM**，Lopez-Paz & Ranzato, NeurIPS 2017，https://arxiv.org/abs/1706.08840 ）及其高效改进版 **A-GEM**（Chaudhry et al., ICLR 2019，https://arxiv.org/abs/1812.00420 ）。

**核心机制**：
- **少量情景记忆（Episodic Memory）**：GEM 会为每一个历史任务**偷偷存下极少量的代表性样本**（例如每个旧任务只存 10 笔，远小于保存整个数据集）。老师特别提醒：正因保存了少量旧数据，GEM 与完全不存旧数据的方法（如 EWC）直接对比时其实略占便宜。
- **梯度方向检查与投影**：
  - 假设过去已学完 Task 1 和 Task 2，当前正在学 Task 3。
  - 在当前参数 $\theta$ 处，计算当前任务使 Loss 下降最快的**负梯度方向 $g$**（图中红色虚线箭头），同时利用情景记忆中的少量旧样本，**现场计算** Task 1 与 Task 2 在当前参数 $\theta$ 下的**负梯度方向 $g^1$（蓝箭头）与 $g^2$（绿箭头）**。
  - **情况 A（无冲突）**：如果 $g$ 与所有旧任务负梯度的内积均为非负（$g \cdot g^1 \ge 0$ 且 $g \cdot g^2 \ge 0$，即夹角 $\le 90^\circ$），说明沿 $g$ 更新不会让旧任务 Loss 变大，甚至可能顺带降低旧任务 Loss——直接沿 $g$ 更新即可！
  - **情况 B（存在冲突）**：如果 $g$ 与某个旧任务负梯度（如 $g^1$）夹角大于 $90^\circ$（内积 $g \cdot g^1 < 0$），直接沿 $g$ 更新就会伤害 Task 1。此时 GEM 将 $g$ 旋转/投影到一个新的更新方向 **$g'$**（红色实线箭头），求解如下约束二次规划问题：
    $$\min_{g'} \ \frac{1}{2} \| g' - g \|_2^2 \qquad \text{subject to} \quad g' \cdot g^k \ge 0, \quad \forall k \in \{1, 2, \dots, t-1\}$$
  - **物理意义**：在**确保所有旧任务 Loss 绝不上升（甚至可能下降）**的硬约束下，寻找与当前任务最优下降方向 $g$ **距离最近（as close as possible）** 的更新方向 $g'$。

![Gradient Episodic Memory (GEM) 梯度投影几何原理与内积约束公式](slides/p6_02_gem_gradient_projection.webp)

### 6.3 课堂深度问答两则（Q&A）

1. **Q1：旧任务的梯度 $g^1, g^2$ 必须在每次参数更新时重新计算吗？能不能以前算好存下来？**
   - **老师解答**：**必须每次更新参数时现场重算**！因为梯度是参数 $\theta$ 的函数（$\nabla_\theta L_k(\theta)$），随着训练推进，模型参数 $\theta$ 在不断移动，过去在旧参数位置算出的梯度在当前新参数位置已经完全失效。这正是 GEM **必须保存少量旧任务数据**的根本原因。
2. **Q2：既然存旧数据有点「不公平」，能不能把 GEM 和 Part 4 讲的 Generative Model 结合，用生成模型现场造旧数据来算 $g^1, g^2$？**
   - **老师解答**：**非常棒的想法！** 老师表示自己当时也想到过同样思路且尚未看到有人发表，鼓励同学去尝试——这门课介绍的都是 2017–2018 年极前沿的工作（包括刚被 ICLR 2019 接收、会议都还没开的 **A-GEM**），还有很多开放组合值得探索。

### 6.4 GEM 在三大基准上的实验表现

老师展示 GEM 原论文在 **MNIST permutations（20 任务）**、**MNIST rotations（20 任务）** 与 **CIFAR-100（20 任务）** 上的对比实验（左侧为 ACC / BWT / FWT 柱状图，右侧为 20 任务动态准确率曲线）：

- **基线方法说明**：
  - **single**（蓝）：单个模型顺序学完所有任务，不做任何防遗忘处理；
  - **independent**（橙）：每个任务独立训练一个较小的专属模型；
  - **multimodal / iCaRL**（绿）：多任务/类增量对比方法；
  - **EWC**（红）：弹性权重巩固；
  - **GEM**（紫）：梯度情景记忆。
- **关键实验发现**：
  - **ACC（最终平均准确率）**：**GEM（紫色）在全部三个基准上都显著拿下第一**（在 MNIST permutations 和 rotations 上超过 0.8，在 CIFAR-100 上接近 0.7）；
  - **BWT（反向迁移）**：在 MNIST permutations 上，除 GEM 外几乎所有方法的 BWT 都是负数（存在遗忘），**唯有 GEM 实现了正的 BWT**——学完 20 个任务后，旧任务的正确率反而比刚学完时更高！
  - **FWT（前向迁移）**：在任务间存在视觉结构关联的 MNIST rotations 上，GEM 与 EWC 均展现出明显正向 FWT（约 0.55–0.65）。

![GEM在MNIST permutations、MNIST rotations和CIFAR-100上的ACC/BWT/FWT与学习曲线对比](slides/p6_03_gem_benchmark_results.webp)

---

## Part 7/7：模型扩张（Model Expansion）、课程学习与 Taskonomy

> 对应视频：第 31 集 [Life Long Learning (7/7)](https://www.youtube.com/watch?v=CubL463rhsQ)（11:35）

### 7.1 Model Expansion (but Parameter Efficiency) 的动机

前 6 集都隐含了一个前提：**神经网络本身容量足够大**，只是因为顺序学习才遗忘。但如果任务数量极端庞大，连 Multi-task Learning 都已经装不下，网络本身达到了容量极限怎么办？

此时就需要 **Model Expansion（模型扩张）**——让神经网络在发现能力不足时自动「生长」出新的神经元。但必须严格遵守 **Parameter Efficiency（参数效率）** 原则：
- **扩张速度必须慢于（次线性于）新任务到来的速度**；如果每来一个新任务就等比例增加一整套模型参数，参数量与任务数成正比增长，最终同样会存不下。

老师坦诚，Model Expansion 在当时仍是尚待深入研究的领域，多数早期方法在参数效率上做得还不够好，以下分享三个经典代表思路：

### 7.2 代表方法一：Progressive Neural Networks（渐进式神经网络）

来自 DeepMind 的早期经典工作（Rusu et al., 2016，https://arxiv.org/abs/1606.04671 ）：
- **做法**：
  1. 先为 Task 1 训练第一列网络（蓝色）；
  2. Task 2 到来时，**彻底冻结 Task 1 的全部参数**（保证零遗忘！），新开第二列网络（绿色），并将 Task 1 各隐藏层的输出通过**侧向连接（lateral connections）**输入到 Task 2 对应层，从而实现 **Knowledge Transfer**；
  3. Task 3 到来时，冻结前两列，新开第三列（橙色），同时接收 Task 1 与 Task 2 所有隐藏层的输出。
- **致命缺陷**：第 $k$ 个任务需要接收前 $k-1$ 列所有隐藏层的侧向连接，**总参数量随任务数呈超线性（二次方级）暴涨**，在实践中无法扩展到大量任务。

![Progressive Neural Networks架构图：冻结旧列并通过侧向连接向新列迁移特征](slides/p7_01_progressive_nn.webp)

### 7.3 代表方法二：Expert Gate（专家门控网络）

来自 Aljundi et al., CVPR 2017（https://arxiv.org/abs/1611.06194 ）：
- **做法**：
  1. 为每个任务 $T_1, T_2, \dots, T_k$ 各自训练一个独立的专家网络（Expert 1, Expert 2, ..., Expert $k$）；
  2. 额外训练一个 **Gate / Task Detector（任务检测门控，图中右下角基于特征提取 + Autoencoder / Softmax）**；
  3. 当新任务到来时，Gate 自动判断该新任务与哪一个历史任务最相似（例如发现 Task 3 与 Task 1 最像），就把 **Expert 1 的权重拿来作为 Expert 3 的初始化参数**，以实现知识迁移；推理时也由 Gate 路由到对应专家。
- **局限**：虽然结构比 Progressive NN 更模块化，但本质上仍是「每多一个任务就多一个独立专家模型」，**参数量增长速率与任务数量成正比**，参数效率仍不理想。

![Expert Gate架构图：通过门控检测最相似旧任务实现初始化迁移与推理路由](slides/p7_02_expert_gate.webp)

### 7.4 代表方法三：Net2Net 无损扩宽与按需扩张策略

如果我们不想每来一个任务就新建整列网络，而是想**在原网络内部动态增加神经元（让网络「长宽」）**，直接硬塞 10 个随机初始化的新神经元会破坏原有计算图、导致旧任务崩溃。**Net2Net**（Chen et al., ICLR 2016，https://arxiv.org/abs/1511.05641 ）给出了优雅的**函数保持（Function-Preserving）扩宽方案**：

- **核心操作（神经元分裂）**：
  - 如图左所示，原隐藏层只有 2 个神经元 $h[1], h[2]$，其中 $h[2]$ 接收来自 $x[1], x[2]$ 的输入权重为 $c, d$，输出到 $y$ 的权重为 $f$。
  - 若要扩宽为 3 个神经元，只需将 $h[2]$ **一分为二**分裂出新神经元 $h[3]$：
    - $h[2]$ 与 $h[3]$ 拥有完全相同的输入权重 **$c, d$**（因此二者的激活输出完全相同）；
    - $h[2]$ 与 $h[3]$ 到输出 $y$ 的权重各自减半为 **$f/2$**。
  - **数学等价性**：由于 $\frac{f}{2} h[2] + \frac{f}{2} h[3] = \frac{f}{2} h[2] + \frac{f}{2} h[2] = f \cdot h[2]$，**扩宽后的网络与原网络对任意输入都输出一模一样的结果**，彻底保留了旧任务技能！
- **关键工程细节：必须加入微小噪声（Add some small noises）**：
  - 如果 $h[2]$ 和 $h[3]$ 的权重完全一模一样，反向传播时两者收到的梯度将永远完全相同，导致它们同步更新、永远做同一件事，扩宽形同虚设。
  - 因此必须在分裂后的权重上**施加微小随机噪声打破对称性（Symmetry Breaking）**，在几乎不破坏旧任务精度的前提下让两个神经元在后续训练中分化出不同特征。
- **按需扩张提升参数效率**：
  - 老师提到 NeurIPS 2018 Workshop 的一篇后续工作（https://arxiv.org/abs/1811.07017 ）将 Net2Net 引入终身学习，并且**不是每来一个新任务都扩宽网络**，而是先在原网络上训练新任务，**只有当当前任务的训练准确率不够高（或训练 Loss 降不下去）时，才触发 Net2Net 扩宽**，从而真正兼顾 Model Expansion 与 Parameter Efficiency。

![Net2Net无损扩宽示意图：神经元分裂、输出权重减半f/2、加微噪声破对称与按需扩宽策略](slides/p7_03_net2net.webp)

### 7.5 终极思考：Curriculum Learning（课程学习）与任务顺序的震撼反转

回顾完三大主线（Knowledge Retention、Knowledge Transfer、Model Expansion）后，老师抛出了一个面向未来的深刻问题：**如果终身学习技术已经成熟，任务的「学习顺序」重要吗？（Curriculum Learning: what is the proper learning order?）**

老师重新拿出 Part 1 中那个 3 层 50 神经元的手写数字实验，仅仅把学习顺序颠倒过来，结果令人大跌眼镜：

- **顺序 A（先难后易：Task 1 加噪 "0" → Task 2 干净 "0"）**：
  - 学完 Task 1：Task 1 = **90%**，迁移到 Task 2 = **96%**；
  - 再学 Task 2：Task 2 = **97%**，但 Task 1 暴跌至 **80%**（**严重遗忘！**）。
- **顺序 B（先易后难：Task 2 干净 "0" → Task 1 加噪 "0"）**：
  - 先学 Task 2：Task 2 = **97%**，直接测带噪 Task 1 只有 **62%**（干净特征难以直接泛化到强噪声）；
  - 再学 Task 1：Task 1 顺利升至 **90%**，而 **Task 2 竟然纹丝不动地保持在 97%，完全零遗忘！**

**核心洞见**：会不会发生灾难性遗忘、能不能顺利产生正向迁移，**与任务的先后排列顺序有极大关系**！设计最优教材编排顺序的问题，就是 **Curriculum Learning（课程学习）**。

![Curriculum Learning反转实验：先学Task 2再学Task 1实现Task 2保持97%的零遗忘](slides/p7_04_task_order_curriculum.webp)

### 7.6 Taskonomy：视觉任务迁移关系的「分类学」

在计算机视觉领域，**CVPR 2018 Best Paper** 提出了 **Taskonomy**（由 **task** + **taxonomy**「分类学」合成，http://taskonomy.stanford.edu/#abstract ），系统研究了数十种视觉任务（目标检测、深度估计、语义分割、法向量估计等）之间的有向迁移依赖图谱：

- **具体发现示例**：
  - 如果先学习 **3D Edges（3D 边缘检测）** 与 **Normals（表面法向量估计）**，能非常显著地帮助模型学好 **Reshading（改变光源方向的重打光）** 与 **Point Matching（判断同一房间不同视角的对应点匹配）**；
  - 但反过来，先学 Reshading 或 Point Matching，对学习 3D Edges 和 Normals 几乎没有帮助。
- **未来展望**：任务之间天然存在有向的先修依赖结构，如何自动发现任务图谱并为机器排出最高效的终身学习顺序，将是终身学习走向实用的重要前沿课题。

![CVPR 2018 Best Paper Taskonomy：视觉任务间的有向迁移拓扑分类学](slides/p7_05_taskonomy.webp)

---

## 核心直觉与工程经验

### 1. 终身学习五大流派全景对比与选型参考

| 方法类别 | 代表算法 | 是否存旧数据 | 参数是否增长 | 核心优势 | 主要工程痛点 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **选择性突触可塑性（正则化）** | **EWC / SI / MAS** | 否（MAS 甚至无需旧任务标签 $y$） | 否 | 隐私友好、存储开销极低、实现简单 | 需精细调节 $\lambda$ 避免 Intransigence；任务极多时容量终会饱和 |
| **深度生成回放** | **Deep Generative Replay** | 否（存生成器权重） | 需维护生成器 | 无需存原始数据即可逼近 Multi-task 上界 | 高分辨率复杂图像生成极难；多轮生成迭代易发生质量退化与模式坍塌 |
| **知识蒸馏 / 类增量** | **LwF / iCaRL** | LwF 否 / iCaRL 存少量原型 | 输出头随新类微增 | 原生支持新增类别（Class-Incremental） | 新旧任务输入分布差异过大时，LwF 旧头响应蒸馏会失真 |
| **情景记忆梯度投影** | **GEM / A-GEM** | 是（每任务少量样本） | 否 | **实测 ACC 最高，且可实现正向 BWT** | 需保存旧数据（涉隐私/合规）；GEM 每次更新需解二次规划算力开销大（工程优先选 **A-GEM**） |
| **动态模型扩张** | **Progressive NN / Expert Gate / Net2Net** | 否 | 是 | 可彻底消除遗忘（冻结旧列）或突破容量天花板 | Progressive NN 参数二次暴涨；工程中应优先采用 **按需扩宽（Net2Net 思路）** 或现代 **参数高效微调（如按任务隔离的 LoRA / Adapter 路由）** |

### 2. 实战避坑与工程直觉总结

1. **先把 Multi-task Learning 当「尺子」**：做持续学习项目时，务必先跑一次全量数据混合训练的 Multi-task 基线，明确当前网络容量与架构的真实上界；如果连 Multi-task 都学不动，说明瓶颈在模型容量（需要扩宽/换大底座），而不是防遗忘算法。
2. **永远同时监控「旧任务保持（BWT）」与「新任务学习能力（抗 Intransigence）」**：盲目调大正则化系数 $\lambda$ 或简单用 $L_2$ 约束，很容易把模型锁死成「什么都不忘但也什么都学不会」的僵尸模型。
3. **无标注流式场景优先考虑 MAS 思路**：如果线上系统只能拿到无标签的用户真实输入 $x$、拿不到人工标注 $y$，无法直接计算 Loss 的 Hessian，可采用 **MAS** 直接对模型输出 $F(x;\theta)$ 求敏感度来计算参数重要性。
4. **允许少量回放数据时，Replay / A-GEM 往往是最具性价比的工程方案**：哪怕每个历史任务只保留 1%–5% 的代表性样本做混合回放（Experience Replay）或 A-GEM 梯度约束，在现代深度学习与大模型持续预训练/微调中通常都比纯正则化方法稳健得多。
5. **重视数据与任务的「课程编排（Curriculum Order）」**：先易后难（如先干净数据再含噪数据、先基础几何特征再高层语义任务）不仅能加速收敛，还可能大幅减轻甚至消除灾难性遗忘。

---

## 公式与数字核对 / 口播勘误

### 1. 关键公式与实验数据逐项核对

| 项目 | 课程 PPT / 实验原始值 | 核对状态 |
| :--- | :--- | :---: |
| 图像遗忘实验网络规模 | 3 层全连接网络，每层 50 个神经元 | 已核对（Part 1 PPT） |
| 图像实验（先 Task 1 后 Task 2） | 仅学 Task 1：Task 1 = 90%，Task 2 = 96%；续学 Task 2：Task 1 = 80%，Task 2 = 97% | 已核对（Part 1 PPT） |
| 图像实验（联合训练 Task 1+2） | Task 1 = 89%，Task 2 = 98% | 已核对（Part 1 PPT） |
| 图像实验（反转：先 Task 2 后 Task 1） | 仅学 Task 2：Task 1 = 62%，Task 2 = 97%；续学 Task 1：Task 1 = 90%，Task 2 = 97% | 已核对（Part 7 PPT） |
| bAbI 问答任务数与模型 | 20 种 QA 题型，模型为 QRN；Task 5/10/15 刚学完达 100%，下一题即归零（Task 10 在 Task 17/18 回升至约 40%） | 已核对（Part 1 PPT） |
| EWC 目标函数 | $L'(\theta) = L(\theta) + \lambda \sum_i b_i (\theta_i - \theta_i^b)^2$ | 已核对（Part 2 PPT） |
| 评估三大公式 | $\text{ACC} = \frac{1}{T}\sum_{i=1}^{T} R_{T,i}$；$\text{BWT} = \frac{1}{T-1}\sum_{i=1}^{T-1}(R_{T,i} - R_{i,i})$；$\text{FWT} = \frac{1}{T-1}\sum_{i=2}^{T}(R_{i-1,i} - R_{0,i})$ | 已核对（Part 6 PPT） |
| GEM 约束条件 | $g' \cdot g^1 \ge 0,\ g' \cdot g^2 \ge 0$，且 $g'$ 与 $g$ 距离尽可能近 | 已核对（Part 6 PPT） |
| Net2Net 扩宽权重分裂 | $h[2]$ 分裂为 $h[2], h[3]$，输入权重均保持 $c, d$，输出权重各为 $f/2$，并加微小噪声 | 已核对（Part 7 PPT） |

### 2. 口播术语与参考文献勘误表

- **Part 1 bAbI 页面链接注记**：PPT 右上角标注的 arXiv:1502.05698 为 Facebook AI Research 的 **bAbI 语料库原论文**（Weston et al., *Towards AI-Complete Question Answering: A Set of Prerequisite Toy Tasks*），而图中展示的 QRN（Query-Reduction Networks）架构来自 Seo et al., ICLR 2017。
- **Part 3 口播/识别术语核正**：课堂中提及的 EWC 变体 **MAS（Memory Aware Synapses，arXiv:1711.09601）** 与 **SI（Synaptic Intelligence，arXiv:1703.04200）**，语音转写中偶见误听为「NAS/NANAS」，均已按 PPT 原文精准校对为 **MAS**。
- **Part 4 口播/识别术语核正**：新增类别两篇论文为 **LwF（arXiv:1606.09282）** 与 **iCaRL（arXiv:1611.07725）**，语音转写误作「ICAL」，已按 PPT 校对。
- **Part 6 口播/识别术语核正**：GEM（arXiv:1706.08840）的改进版为 **A-GEM（Averaged GEM，ICLR 2019，arXiv:1812.00420）**，语音转写误作「HGEN」，已按 PPT 校对；另 PPT 中 BWT 公式写为 $\frac{1}{T-1}\sum_{i=1}^{T-1} R_{T,i} - R_{i,i}$ 省略了括号，标准数学表达应加括号 $\sum_{i=1}^{T-1}(R_{T,i} - R_{i,i})$（FWT 同理），正文已补齐括号以避免歧义。
- **Part 7 参考文献补全**：Net2Net 原论文为 arXiv:1511.05641；PPT 右下角被 EverCam 水印微遮的按需扩宽文献编号为 **arXiv:1811.07017**（NeurIPS 2018 Workshop）。
