# 李宏毅机器学习专题 09：网络压缩（Network Compression, 1/6–6/6）完整学习笔记

> **课程来源**：李宏毅（Hung-yi Lee）《Machine Learning Next Step》播放列表第 52–57 集（共 6 集，总时长约 61 分钟）
> **整理目标**：可完全替代观看原视频的简体中文学习文档，按 Part 1/6 到 Part 6/6 逐集完整覆盖老师讲的全部概念、流程、公式推导、数值例子、实验结果、工程经验、课堂问答，并嵌入 31 张 1920×1080 完整画幅关键 PPT 截图（源视频为 640×480 的 4:3 画面，已等比放大后左右对称补黑边，未裁切任何画面）。

---

## 课程总览与分集导航

| 分集 | 播放列表序号 | 原视频标题与链接 | 时长 | 核心主题 |
| :--- | :---: | :--- | :---: | :--- |
| **Part 1/6** | 第 52 集 | [Network Compression (1/6)](https://www.youtube.com/watch?v=dPp8rCAnU_A) | 08:23 | 为什么需要网络压缩、五大方向总览、Network Pruning 的动机与迭代式剪枝流程 |
| **Part 2/6** | 第 53 集 | [Network Compression (2/6)](https://www.youtube.com/watch?v=7B8Cx7woQk4) | 12:43 | 为什么要剪枝而不直接训练小网络、Lottery Ticket Hypothesis、Rethinking the Value of Network Pruning、Weight Pruning 与 Neuron Pruning 的实作差异 |
| **Part 3/6** | 第 54 集 | [Network Compression (3/6)](https://www.youtube.com/watch?v=mzZzn8fBvEs) | 08:33 | Knowledge Distillation：Teacher–Student、交叉熵问答、软标签的信息量、Ensemble 压缩、Temperature Softmax |
| **Part 4/6** | 第 55 集 | [Network Compression (4/6)](https://www.youtube.com/watch?v=fMsNf0ufYnY) | 06:37 | Parameter Quantization：降低位宽、Weight Clustering、Huffman Coding、Binary Weights 与 Binary Connect |
| **Part 5/6** | 第 56 集 | [Network Compression (5/6)](https://www.youtube.com/watch?v=L0TOXlNpCJ8) | 11:52 | Architecture Design：全连接层的 Low Rank Approximation、标准卷积回顾、Depthwise Separable Convolution |
| **Part 6/6** | 第 57 集 | [Network Compression (6/6)](https://www.youtube.com/watch?v=f0rOMyZSZi4) | 13:08 | 深度可分离卷积的「拆成两层 + 参数共享」直觉、参数量公式推导、MobileNet 等延伸阅读、Dynamic Computation、MSDNet、全课总结 |

**五大方向一览**（贯穿全课）：

1. **Network Pruning（网络剪枝）**：Part 1–2
2. **Knowledge Distillation（知识蒸馏）**：Part 3
3. **Parameter Quantization（参数量化）**：Part 4
4. **Architecture Design（架构设计）**：Part 5–6
5. **Dynamic Computation（动态计算）**：Part 6

---

## Part 1/6：为什么需要网络压缩、五大方向与 Network Pruning 流程

> 对应视频：第 52 集 [Network Compression (1/6)](https://www.youtube.com/watch?v=dPp8rCAnU_A)（08:23）

### 1.1 为什么我们会在意 Network Compression？

- 未来我们会希望把 **Deep Model（深度模型）** 放到很多 **mobile device（移动设备）** 上。
- 但很多设备上的 **资源是有限的**：
  - **储存空间有限**：所以不能存太深、太巨大的 network；
  - **Computing power（运算能力）有限**：所以 network 不能太多层、不能有太多参数，**否则设备可能无法做出 real-time（实时）的回应**。
- PPT 图中列举的资源受限设备：**智能手表、手机、智能眼镜、无人机（drone），以及未来的机器人**等。它们都只有有限的储存空间与有限的运算能力。
- 如果我们希望把深度学习技术放到这些设备上，就需要**把 network 缩小，让它可以 fit（适配）这些设备上有限的运算资源**。

![资源受限的移动设备：储存空间与运算能力有限](slides/p1_01_resource_limited_devices.webp)

### 1.2 本课大纲：让 Network 变小的五个方向

这一堂课讲的就是**可以让 network 变小的方式**，共讲 **5 个方向**：

1. Network Pruning
2. Knowledge Distillation
3. Parameter Quantization
4. Architecture Design
5. Dynamic Computation

另外还有一个可能的方向是**重新设计硬件架构**：例如针对特定的 network 特制化硬件架构，做一些 **ASIC（专用集成电路）**，就可以让运算比较快。不过老师说明这**不是他的专长**，所以本课**不会讲到任何与硬件有关的内容**（PPT 上写着 “We will not talk about hard-ware solution today.”）。

![课程大纲：五个方向，且不讨论硬件方案](slides/p1_02_outline_five_directions.webp)

### 1.3 Network Pruning 的基本想法与「过度参数化」

- 第一个方法叫做 **Network Pruning（网络剪枝）**。从名字就可以猜想：把一个**大的 network** 里的**一些 weight 或一些 neuron 剪掉**，让它变得比较小。
- 为什么可以做 pruning？因为我们通常相信，训练出来的 network 是 **over-parameterized（过度参数化）** 的：
  - 里面有很多参数**没有用**；
  - 我们其实**并不需要那么多参数**就能解决当前的问题，是给了 network **过多的参数**。
- 如果分析 network 的参数、分析 neuron 的输出，会发现：
  - 很多 neuron **根本没有被用到**，它的**输出总是 0**；
  - 有些 weight 的值**非常接近 0**，对 network 输出什么**根本没有影响**。
- 所以很多 weight 或 neuron 根本没有派上用场，可以把它们**从 network 中移除**，得到比较小的 network。

### 1.4 古老的概念：Optimal Brain Damage 与人脑的突触修剪

- Network pruning 是一个**非常古老的概念，至少在 90 年代就已经有了**。
- 例如 **Yann LeCun** 在 90 年代发表了一篇 paper，做的就是 network pruning。它的标题开头很有趣：**Optimal Brain Damage（最佳脑损伤）**。
  - 他把 network pruning 看成 **brain damage（脑部受损）**；
  - 但我们希望这个损伤是 **optimal（最佳的）**，**伤在最好的地方**，让损伤造成的影响**最小**。
- **人脑其实也有这种 pruning 机制**。老师提到这张图是他高三上生物课时就看过的：
  - **刚出生时**：婴儿的神经元之间的连结**非常稀疏**；
  - **6 岁时**：有非常非常多的连结；
  - **随着年纪增长**：很多连结又**慢慢消失**了。
  - 所以人脑好像也在做 pruning 这件事。

![Network can be pruned：过度参数化、Optimal Brain Damage 与人脑突触密度随年龄的变化](slides/p1_03_networks_over_parameterized_obd_brain.webp)

### 1.5 Network Pruning 的标准流程

文献上一般的 pruning 做法如下（对应右侧流程图）：

1. **先训练一个大的 network**：用手上的训练资料先训练好一个大的 network（流程图：**Pre-trained Network**，标注 **large**）。
2. **评估重要性（Evaluate the Importance）**：评估大 network 中**每一个 weight 或每一个 neuron 的重要程度**。
   - **怎么评估一个 weight 重不重要？** 文献上有非常多不同的做法。例如**直接看这个 weight 的数值**：
     - 如果 weight 的值**很接近 0**，它可能是比较**不重要**的 weight；
     - 如果 weight 的值**非常正或非常负（绝对值很大）**，它可能是**重要**的 weight；
     - 所以可以计算一个 weight 的 **L1 或 L2** 数值，看看它重要还是不重要。
   - **怎么看一个 neuron 重不重要？** 如果给定一个 data set，某个 neuron 的**输出几乎都是 0**，那它可能就是一个不重要的 neuron（PPT：*the number of times it wasn't zero on a given data set*，即统计它在给定数据集上输出不为 0 的次数）。
   - 老师说明这里不细讲各种衡量方法，文献上有各式各样有创意的方法来衡量 weight 或 neuron 的重要性。
3. **排序并移除（Remove）**：把所有 weight 或 neuron 按重要性排序，然后**移除不重要的 weight 或不重要的 neuron**。移除之后，原本比较大的 network 就变得比较小（标注 **smaller**）。
4. **准确率下降**：因为移除了一些 weight 或 neuron，network 与原来不一样，**performance 会掉一点**。但由于移除的是**最不重要**的东西，所以希望 performance **不会掉太多**（PPT：*After pruning, the accuracy will drop (hopefully not too much)*）。
5. **Fine-tune 恢复损伤**：把剪枝后的新 network 放到**原来的训练资料**上**再 fine-tune 一下**、再 update 一次参数，往往就可以把刚才的损伤 **recover（复原）** 回来（PPT：*Fine-tuning on training data for recover*）。
6. **判断是否满意（Are you happy?）**：看当前 network 的大小是否让人满意。
   - 如果满意（**yes**）→ 结束，得到一个比较小的 network（**Smaller Network**）；
   - 如果不满意（**no**）→ 回到「评估重要性」这一步。

### 1.6 为什么要迭代式剪枝：不要一次剪太多

- 做 remove 时，**通常不会一次 remove 掉太多东西**。一次移除太多，**损伤可能太严重，之后就 recover 不回来**。
- **剪掉一点点，往往可以 recover 回来；剪掉太多，就 recover 不回来**（PPT：*Don't prune too much at once, or the network won't recover.*）。
- 所以常见做法是 **iterative（迭代式）地做 pruning**：
  1. 先剪掉一点点 → recover 回来 → 看剪掉的量够不够；
  2. 如果觉得剪掉的量不够，就**回头重新计算一次**每个 neuron 或 weight 的重要性——因为中间做了 fine-tune，network 的参数、weight 都变了，所以要**重新评估**；
  3. 再剪掉最不重要的 → 再 fine-tune → 得到新的 network → 再重新评估重要性 → 再 remove 一些 → 再 fine-tune；
  4. 这样走几个循环，直到觉得 network **够小**，输出一个小的 network。

![Network Pruning 的迭代流程：预训练大网络、评估重要性、移除、fine-tune、判断是否满意](slides/p1_04_pruning_iterative_procedure.webp)

### 1.7 本集结尾的伏笔

老师说：这些都很简单，一听就懂；其实 network pruning **讲到这一页就可以结束了**。但是 deep learning 神奇的地方在于，这些都是**还在发展中的技术**。于是引出下一集的问题：「你有没有想过一个问题……」

---

## Part 2/6：为什么要剪枝、Lottery Ticket Hypothesis 与剪枝的实作问题

> 对应视频：第 53 集 [Network Compression (2/6)](https://www.youtube.com/watch?v=7B8Cx7woQk4)（12:43）

### 2.1 为什么要先训练大网络再剪枝？为什么不直接训练小网络？

承接上一集：有没有想过一个问题——**为什么我们要做 pruning？**

- 既然你要的就是一个**比较小的 network**，**为什么不一开始就训练一个比较小的 network？**
- 为什么要训练一个比较大的 network 再砍掉一些 weight？为什么不直接训练那个小的 network？为什么要**舍本逐末、舍近求远**，先训练大的再把它变小？

**常见的说法**：**小的 network 比较难训练**。老师补充：在实作上他也感觉小的 network 比较难训练，「不知道大家觉得怎么样」。

**为什么小的 network 比较难训练？** 一个可能的原因是：**大的 network 比较容易 optimize**。
- 老师给出他之前上课录影的 YouTube 链接（https://www.youtube.com/watch?v=_VuWvVQUMoVk），解释为什么大的 network 可能比较容易 optimize。
- 训练 network 时会有 **local minima（局部最小值）** 的问题，会有 **saddle point（鞍点）** 的问题；但**如果 network 够大，这种问题就会比较不严重**。
- 现在已有越来越多文献甚至可以证明：**只要 network 够大，就可以用 gradient descent 直接找到 global optimum（全局最优）**。
- 我们常常批评 deep learning 会卡在 local minima 或 saddle point、找不到 global minimum；但事实上已有不少 paper 证明，只要 network 够大，用 gradient descent 可以找到 global optimum 的 solution。
- 这也许就是**为什么小的 network 比较不好训练、大的 network 比较好训练**：**先训练一个好训练的大 network，再把它变小**，也许是一个好的方式。

### 2.2 Lottery Ticket Hypothesis（大乐透假设）

当年的 ICLR 有一篇很有趣的 paper，提出了 **Lottery Ticket Hypothesis**（老师称为「**大乐透假设**」），试图解释**为什么我们需要 pruning**（https://arxiv.org/abs/1803.03635）。

![Why Pruning：小网络难训练、大网络更易优化，以及 Lottery Ticket Hypothesis](slides/p2_01_why_pruning_large_easier.webp)

作者观察到以下现象（PPT 图例：**红色箭头 = Random init weights**，**紫色箭头 = Trained weight**，**绿色箭头 = Another random init weights**）：

1. **一般的 pruning 流程**：先 **random initialize** 一个大 network 的参数，然后训练下去，训练完后**剪掉一些不要的 weight**。
   - 红色参数代表 random initialize 大 network 时的参数；训练完后变成**紫色**的 weight；剪枝后得到一个**小的 network**。
2. **直接训练这个小 network**：把剪枝后的小 network 架构拿出来，**重新 random initialize**。重新初始化的参数当然不会和紫色或红色的一样，是另一组**绿色**的 weight。训练下去，**发现训练不起来**——这符合多数人的常识：**小的 network 不好训练**。
3. **惊人的发现**：如果同样拿一组 random 的 initialized weight，但这组 random initialized weight **「不是真正的 random」**（老师：「这听起来很奇怪，什么叫做不是真正的 random？」）：
   - 用**大 network 最初 random initialize 的那组红色 weight** 来初始化这个比较小的 network；
   - 也就是说，原来大 network 中某个 weight 是多少，就直接 **copy** 过来；
   - 因为小 network 是剪枝后的结果，它是**原来大 network 的一个 subnetwork（子网络）**；大 network 初始化时给这个子网络的值是什么，现在就给它**一样的值**；
   - 把红色的 weight 直接 copy 过来再训练，发现——**训练得起来了！**

**Lottery Ticket Hypothesis 的解释**：

- **训练 network 就像买乐透一样**：买的彩票越多，中奖的几率就越高。
- 不同的 random initialized weight，**有时候训练得起来，有时候训练不起来**。
- 一个巨大的 network 可以想象成**由很多小的 network 组成**；network 越巨大，里面的小 network 就越多。**每一个小 network 就是一种可能的 initialization 参数**，这些小 network 有的训练得起来，有的训练不起来。
- 所以大 network 比较容易训练起来，是因为**只要其中某一个小 network 训练起来，整个大 network 就训练起来了**。
- 再对大 network 做 pruning，就是把那个**训练得起来的小 network 取出来**。这个小 network 训练得起来，代表当初 random initialize 它的参数是**好的 initialization**。用这种好的 initialization 去训练，就训练得起来了。

![Lottery Ticket Hypothesis：大网络随机初始化（红）→训练（紫）→剪枝；小网络重新随机初始化（绿）训练失败；用原始随机初始化训练成功](slides/p2_02_lottery_ticket_hypothesis.webp)

### 2.3 课堂问答：训练大网络与小网络时 shuffle 次序要一样吗？

- **学生提问**（大意）：训练这个大 network 时和训练这个小 network 时，**需不需要用同样的 training data shuffle 次序**？
- **老师回答**：
  - 这个问题问得很好。老师**没有真的做过这个实验**，所以没办法回答，建议仔细看看 paper 是不是这样。
  - 就老师的印象，**作者可能没有要求 shuffle 的次序必须一样**；但这也许是一个好的 research problem。
  - 这篇 paper 其实很长，**有三十几页在讲调参数**，参数不好调。作者想告诉大家，这**不是特别挑了某一个结果**，他认为这个现象是很 **general（普遍）** 的现象。可以自己再仔细 check 一下 paper。

### 2.4 反例：Rethinking the Value of Network Pruning

- 讲到这里，大家可能会觉得「人生是很美好的」，我们知道了为什么要 pruning。Lottery Ticket Hypothesis 是 **ICLR 2019** 的 paper。
- 但是在 **ICLR 2019** 还有**另外一篇 paper**，叫做 **Rethinking the Value of Network Pruning**（https://arxiv.org/abs/1810.05270），它想讲的是：**其实小的 network 就是训练得起来**。
- 作者在不同 data set 上，用不同的大 model，把它们剪小一点，比较：
  - **Fine-tuned**：剪枝后 fine-tune 得到的结果；
  - **Scratch-E / Scratch-B（train from scratch）**：**直接 random initialize 开始训练**。
- 结论：**from scratch 其实比 fine-tune 还要好**。
- 注意：这里 scratch 的 random initialize 是**真正的 random initialize**，**不是**像 Lottery Ticket Hypothesis 那样把之前的 random initialize copy 过来。
- **Scratch-E 与 Scratch-B 的差别**：只是 **Scratch-B 训练比较多的 epoch** 而已。
- 于是又回到原点：这篇 paper 告诉我们，**不需要什么大乐透假设，小网络直接训练其实就训练得起来**。

**PPT 表格数据**（准确率 %）：

| Dataset | Model | Unpruned | Pruned Model | Fine-tuned | Scratch-E | Scratch-B |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| CIFAR-10 | VGG-16 | 93.63 (±0.16) | VGG-16-A | 93.41 (±0.12) | 93.62 (±0.11) | **93.78** (±0.15) |
| CIFAR-10 | ResNet-56 | 93.14 (±0.12) | ResNet-56-A | 92.97 (±0.17) | 92.96 (±0.26) | **93.09** (±0.14) |
| CIFAR-10 | ResNet-56 | 93.14 (±0.12) | ResNet-56-B | 92.67 (±0.14) | 92.54 (±0.19) | **93.05** (±0.18) |
| CIFAR-10 | ResNet-110 | 93.14 (±0.24) | ResNet-110-A | 93.14 (±0.16) | **93.25** (±0.29) | 93.22 (±0.22) |
| CIFAR-10 | ResNet-110 | 93.14 (±0.24) | ResNet-110-B | 92.69 (±0.09) | 92.89 (±0.43) | **93.60** (±0.25) |
| ImageNet | ResNet-34 | 73.31 | ResNet-34-A | 72.56 | 72.77 | **73.03** |
| ImageNet | ResNet-34 | 73.31 | ResNet-34-B | 72.29 | 72.55 | **72.91** |

PPT 下方的两点结论：
- **Real random initialization, not original random initialization in "Lottery Ticket Hypothesis"**（这里用的是真正的随机初始化，而不是大乐透假设中的原始随机初始化）；
- **Pruning algorithms could be seen as performing network architecture search**（剪枝算法可以被看作是在做网络架构搜索）。

**两篇 paper 矛盾吗？**
- 你可能会说：这篇 paper 的结论不就跟前面那篇矛盾了吗？老师回答：**对，就是矛盾的**。
- ICLR 的 paper 是 **open review** 的，review 意见和作者的回复都可以在网络上公开找到。
- 在这两篇 paper 的 review comment 里，都有 reviewer 提到：**你和另外一篇 paper 得到的结论是矛盾的，要不要解释一下？** 两篇 paper 的作者都做了一些回复，可以自己去看看。

![Rethinking the Value of Network Pruning：Fine-tuned 与 Scratch-E、Scratch-B 的准确率对比](slides/p2_03_rethinking_value_of_pruning.webp)

### 2.5 实作问题：Weight Pruning 让网络结构变得不规则

Network pruning 有一些**实作上需要注意的问题**。前面说过，可以衡量 weight 的重要性来剪 weight，也可以衡量 neuron 的重要性来剪 neuron。那么 **prune weight 和 prune neuron 哪一个比较好？**

**Weight pruning 的问题**：
- 剪枝前的 network 是规则的；剪掉一些 weight 之后，network 会变得**不规则（irregular）**。
- 不规则的意思是：在同一层里，**有些 neuron 接收 2 个 input，有些接收 3 个、4 个 input**。
- 这样在实作上就有问题。更具体地说：这样的 network **你能用程序 implement 出来吗？** 不知道怎么 implement，实作上有点难。
- 即使想办法 implement 出来了，**GPU 也不好加速**：GPU 能加速是因为它做的是**矩阵运算**；如果是这种不规则的形状，不能当作矩阵运算，就不好用 GPU 加速。

![Weight pruning 后网络结构变得不规则：难以实作、难以加速](slides/p2_04_weight_pruning_irregular.webp)

**常见的「假剪枝」做法**：
- 如果要写 paper、做 weight pruning，比较常见的实作方法是：**其实并没有把这些 weight 剪掉，只是把要剪的 weight 的值设成 0**。
- 这样 network 的架构**仍然是规则的**，实作时比较方便，**仍然可以用 GPU 加速**。
- 问题是：你可以在脑中想象「设成 0 的那些 weight 已经从 network 中剪掉了、不存在了」，也可以得到数据；但**实际上你并没有把那些 weight 移除**。
- **作业相关的具体例子**：作业怎么评估 network 的大小？是**直接算你训练出来的 network 那个 file（模型文件）的大小**。如果只是补零、并不是真的移除，那**只是在自嗨而已**，算出来的 network 大小**仍然一样**。
- 所以在实作上，**weight pruning 比较麻烦**。

### 2.6 文献结果：Weight Pruning 的稀疏度与实际加速

文献上真正的结果（https://arxiv.org/pdf/1608.03665.pdf）：有人试了 weight pruning 会遇到什么问题。

- 图中**紫色曲线**是剪掉的量（右轴 **Sparsity**），横轴是 AlexNet 的 **conv1–conv5** 各层。
- 剪掉的比例很大，大约到 **95%** 左右，**多数的 weight 都被丢掉了**；但 performance **没有掉很多**。
- 所以 **weight pruning 这招很强**：可以把 network 剪到**只剩原来的十分之一**，accuracy 往往只差**一两个百分点**。
- 老师说如果没记错，这个实验应该是 AlexNet **剪掉 95% 的参数以后，accuracy 只掉 2% 左右**。
- 但他发现：实际上用**各种不同的 GPU**（图中 **Quadro K600、Tesla K40c、GTX Titan**）做加速时，**并没有真的加速太多**；在很多 case 里，**speedup（加速比）居然小于 1**——加速小于 1 就是**变得更慢**。
- 原因：剪枝后的 network **不再是 regular（规则）的**，实作上不好做，GPU 加速没有效率。结果以为剪了 weight 会比较快，**结果没有比较快，反而是更慢**。

![Weight pruning 的稀疏度与三种 GPU 上各卷积层的实际加速比](slides/p2_05_weight_pruning_speedup.webp)

### 2.7 Neuron Pruning：结构保持规则

- 所以 **neuron pruning 也许是比较好的方法**。
- 例如知道某个 neuron 不重要、想把它剪掉，就把这个 neuron **前面连接的 weight 和后面连接的 weight 整个拿掉**。
- 于是原本 hidden layer 有 **4 个 neuron**，变成 **3 个 neuron**。
- 这样网络结构**仍然是规则的（The network architecture is regular）**，**比较容易实作，也比较容易加速**（**Easy to implement, easy to speedup**）。

![Neuron pruning：整颗神经元及其前后连接一起移除，结构保持规则](slides/p2_06_neuron_pruning_regular.webp)

---

## Part 3/6：Knowledge Distillation（知识蒸馏）

> 对应视频：第 54 集 [Network Compression (3/6)](https://www.youtube.com/watch?v=mzZzn8fBvEs)（08:33）

### 3.1 Knowledge Distillation 是什么？

下一个技术叫做 **Knowledge Distillation（知识蒸馏）**。意思是：**先训练一个大的 network，再训练一个小的 network 去学习大的 network 的行为**。

流程：
1. 先训练一个很大的 network（**Teacher Net (Large)**），把训练资料都丢进大 network，得到一些输出。
2. 大 network 的输出**不会完全正确**。例如给它一张手写数字「1」的图片，它可能认为：
   - 有 **0.7** 的信心分数是 **1**；
   - 有 **0.2** 的信心分数是 **7**；
   - 有 **0.1** 的信心分数是 **9**。
   - 它不会认为完全是 1，因为 1、7、9 长得有点像，所以它觉得很像 1，但也有一点点可能是 7 和 9。
3. 接下来用一个 **Student Net**（比较小的 network）去**模仿大 network 的 output**。
   - Student 不是跟正确的 data（label）学习；**不是直接教 student「这个是 1」**；
   - 而是告诉它：**去看大 network 的 output 是什么，你输出跟它一模一样的东西**。
   - 即 student 看到同一张图片，要输出它有 **70%** 的 confidence 是 1、**20%** 的 confidence 是 7、**10%** 的 confidence 是 9。
4. 训练时通过 **cross-entropy minimization（交叉熵最小化）**，让 student 的输出分布逼近 teacher 的输出分布（learning target：1: 0.7, 7: 0.2, 9: 0.1）。

**过去的看法**：过去人们相信，或在文献上看到很多例子，**小的 network 直接训练训练不起来，要跟着大的 network 训练才训练得起来**。当然前面（Part 2）也看到很多反例，这**目前仍然是尚待研究的问题**。相关论文：
- Knowledge Distillation：https://arxiv.org/pdf/1503.02531.pdf
- Do Deep Nets Really Need to be Deep?：https://arxiv.org/pdf/1312.6184.pdf

![Knowledge Distillation：Teacher Net 输出软目标，Student Net 通过交叉熵最小化模仿](slides/p3_01_kd_teacher_student.webp)

### 3.2 课堂问答：为什么用交叉熵，能不能用均方误差？

- **学生提问**（大意）：这里的损失是怎么算的？是不是在算交叉熵？
- **老师回答**：
  - 计算交叉熵时，是计算**两个分布之间**的交叉熵。如果是 one-hot 的情况，那只是一个 **special case（特例）**。
  - 在这个 case 中，**当然也可以用 mean square error（均方误差）**；但在这里用交叉熵**完全没有问题**，因为这里的 output 也是一个 **distribution（分布）**，我们希望 student network 输出的分布与 teacher 输出的分布**越接近越好**。
  - 老师认为这里**用 cross-entropy 还是会比较好**；用 mean square error 在 **output 经过 sigmoid 或 softmax** 的时候**会有问题**。

### 3.3 为什么跟 Teacher 学可能更好：软标签提供更丰富的信息

直观解释为什么 student 跟着 teacher 学可能会有比较好的结果：**teacher 提供了比 labeled data 更丰富的资料**。

- 如果 student 直接跟 labeled data 学，它**只会知道这张图片是 1**。
- 但老师在教 student 时，**不只告诉它这张图片是 1，还顺便告诉它：1 跟 7 长得很像，1 跟 9 长得很像**（PPT 红字：*Providing the information that "1" is similar to "7"*）。
- 所以 student 跟老师学时，**学到的东西更多**。

**神奇的例子**：看 knowledge distillation 那篇 paper，甚至可以做到——训练时**把某些数字直接 remove 掉**。例如**从来没有给 student 看过数字 7**，但 student 仍然**可能正确辨识 7**：
- 因为它跟老师学时，学过 **7 长得跟 1 很像**，也学过 **7 长得跟 9 很像**；
- 所以即使训练时从来没看过 7，测试时有 7 进来，它**也可能得到正确的辨识结果**。

### 3.4 妙用：把 Ensemble 压缩成一个 Model

- 做 machine learning 时往往会做 **ensemble**。打 Kaggle 比赛时，最终的大绝招就是**疯狂地 ensemble**，最后比的就是**谁 ensemble 比较多 model** 就赢了：别人用 8 个你用 16 个就赢了，别人用 16 个你用 32 个就赢了。
- 但这种 ensemble 虽然能在 Kaggle 上进步一些，**在实用上没有效率**：训练了 1000 个 model 进步了 1%，那又怎样？**真的能在设备上放 1000 个 model、跑 1000 个 model 吗？**
- Knowledge distillation 有用的地方：**可以把 ensemble 的 model 全部并起来，变成一个 model**。
  - 做 ensemble 时有一大堆 network，把这些 network 的输出**做平均**得到答案（**Average of a set of models**，N Networks）；
  - 接下来让 student 去学这个 **ensemble network 的 output**，希望 student network 的 output 与 ensemble 的结果一样；
  - 这样就可以把 ensemble 学进 student，之后**只需要一个 model**，就能达到**类似 ensemble 的效果与 performance**。

![Knowledge Distillation 用于 Ensemble：Student 学习多个网络输出的平均](slides/p3_02_kd_ensemble.webp)

### 3.5 Temperature Softmax：让 Teacher 的分布更平滑

实作 knowledge distillation 时有一个常用的 trick。一般做 classification 时，最后会有一个 **softmax layer**。假设 network 最后一层输出的值叫做 $x$，softmax 会把 $x$ 取 exponential 再做 normalize，得到最终输出 $y$：

$$
y_i = \frac{\exp(x_i)}{\sum_j \exp(x_j)}
$$

做 distillation 时，在取 exponential **之前**，可以把这些值都**除以一个 $T$**，$T$ 叫做 **temperature（温度）**，**通常是一个大于 1 的值**：

$$
y_i = \frac{\exp(x_i/T)}{\sum_j \exp(x_j/T)}
$$

**例子**（PPT 中 $x_1 = 100$，语音中说成「1、10、1」，以 PPT 为准）：假设

$$
x_1 = 100,\quad x_2 = 10,\quad x_3 = 1
$$

做完 softmax 以后：

$$
y_1 = 1,\quad y_2 \approx 0,\quad y_3 \approx 0
$$

**为什么需要 temperature？**
- Distillation 有用，是因为 teacher 告诉 student 更多讯息，例如「1 跟 7 很像」。
- 但如果 teacher 的 output 跟 **one-hot** 一样、跟 labeled data 一样——teacher 只会输出某一个 label 是 1、其他都是 0——那其实**就跟直接跟正确答案学一样**。
- 为了让 teacher 输出的分布**更容易让 student 学到**，要让**不同 label 之间的分数拉近一点**，方法就是**除以 temperature**。

这里假设 $T = 100$：

$$
\frac{x_1}{T} = 1,\quad \frac{x_2}{T} = 0.1,\quad \frac{x_3}{T} = 0.01
$$

再经过 softmax，得到：

$$
y_1 = 0.56,\quad y_2 = 0.23,\quad y_3 = 0.21
$$

- $y_1$ **仍然是最大的**；
- 这时 student 就会知道 $y_2$ 和 $y_3$ **也有一些值**，student 跟 teacher 学时，就和跟真正的 data 学**不一样**。
- **$T$ 是一个需要调的超参数**。

![Temperature Softmax：T = 100 时把接近 one-hot 的输出变为 0.56、0.23、0.21](slides/p3_03_temperature_softmax.webp)

**作业经验**：老师提到，在实作上以及作业上，**助教自己实作的结果发现 knowledge distillation 没有特别有用**。

---

## Part 4/6：Parameter Quantization（参数量化）、Weight Clustering 与 Binary Weights

> 对应视频：第 55 集 [Network Compression (4/6)](https://www.youtube.com/watch?v=fMsNf0ufYnY)（06:37）

### 4.1 方法一：用更少的 bit 表示一个数值

- 例如本来都用 **32 个 bit** 来存一个参数，现在改成用 **16 个 bit** 来存一个参数，**整个 network 的 size 就直接变成二分之一**。

![Parameter Quantization 的两个方向：用更少的 bit 表示数值、Weight clustering](slides/p4_01_less_bits_per_value.webp)

### 4.2 方法二：Weight Clustering（权重分群）

- 假设 network 的 weight 是一个 4×4 的矩阵，共 **16 个 weight**：

| | | | |
| :---: | :---: | :---: | :---: |
| 0.5 | 1.3 | 4.3 | -0.1 |
| 0.1 | -0.2 | -1.2 | 0.3 |
| 1.0 | 3.0 | -0.4 | 0.1 |
| -0.5 | -0.1 | -3.4 | -5.0 |

- 把这些 weight **进行分群**，可以用任何喜欢的分群方法，例如 **K-means**。假设分成 **4 群**，每一群用不同颜色表示。
- 之后储存这个 network 时，**不需要存真正的数值，只要存 cluster ID（所属群的编号）**。
- 分成 4 群时，记录每个参数属于哪一群**只需要 2 个 bit**：2 个 bit 有 00、01、10、11 共四组可能，可以表示 4 个 cluster（PPT：*Only needs 2 bits*）。
- 每一群用什么数值代表？另外存一个 **table（对照表）**：

| Cluster 颜色 | 代表数值 |
| :---: | :---: |
| 黄色 | -0.4 |
| 蓝色 | 0.4 |
| 绿色 | 2.9 |
| 橘色（红） | -4.2 |

- 例如看到橘色这个 cluster，就当作它的数值是 **-4.2**。为什么是 -4.2？因为橘色这一群里面有 **-3.4** 和 **-5.0**，取它们的**平均值 -4.2** 来代表。
- 这样做会有一些**不精准**的地方：把 -3.4 和 -5.0 都用 -4.2 取代，**performance 可能会稍微掉一点**；但这个方法可以让 network **变得比原来小很多**。

![Weight clustering：16 个权重分成 4 群，每个权重只需 2 bit 的 cluster ID，加一张代表值对照表](slides/p4_02_weight_clustering.webp)

### 4.3 进一步压缩：Huffman Coding

- 如果对通讯的编码比较熟悉，可能学过 **Huffman coding（霍夫曼编码）**。
- Huffman coding 做的事情：**比较常出现的 token 用比较少的 bit 表示，比较少出现的 token 用比较多的 bit 表示**。
- 所以可以把**比较常出现的 cluster 用比较少的 bit 表示，比较少出现的 cluster 用比较长的 bit 表示**（PPT：*Represent frequent clusters by less bits, represent rare clusters by more bits, e.g. Huffman encoding*），network 的大小又可以进一步压缩。

![Weight clustering 加上 Huffman encoding：常见 cluster 用较少 bit，罕见 cluster 用较多 bit](slides/p4_03_cluster_table_huffman.webp)

### 4.4 量化的极致：Binary Weights 与 Binary Connect

- 这种 quantization 方法的**极致**是：**能不能只用 +1 和 -1 来表示一个 weight**（PPT：*Your weights are always +1 or -1*）。
- 文献上有不少工作试图 develop 能**直接训练 binary weight network** 的方法，其中**最早的一篇**是 **Binary Connect**。
- 相关文献（PPT 右上角）：
  - Binary Connect：https://arxiv.org/abs/1511.00363
  - Binary Network：https://arxiv.org/abs/1602.02830
  - XNOR-net：https://arxiv.org/abs/1603.05279

**Binary Connect 的做法**：

- PPT 上的平面代表**参数空间（parameter space）**，平面上**每一点代表某一组参数**。
- **灰色的点**代表这一组参数里的**每一个数值都是二元化的**，都是 **+1 或 -1**（*network with binary weights*）。
- Binary Connect 的精神：**在寻找 binary 参数的同时，保留（keep）一组 real value 的参数**。
- 训练过程与一般 network 很像：
  1. 先 **random initialize** 一组参数，这组参数可以是 real value 的，没关系（蓝色点，*network with real value weights*）。
  2. 一般训练时是根据这一组参数计算 gradient；但 Binary Connect **不是**拿这一组参数去计算 gradient，而是**找与这组参数最接近的一个 binary weight network**，**根据这个 binary weight network 计算 gradient**（红色箭头：**Negative gradient, compute on binary weights**）。
  3. 然后**用这个 gradient 去更新那组 real value 的参数**（蓝色箭头：**Update direction, compute on real weights**）。
  4. 参数移动到新位置后，再找最接近的 binary weight，根据 binary weight 算出的 gradient 去 update 蓝色的 real value 参数；再找最接近的、再计算 gradient、再 update……不断重复。
  5. 想停下来时，看当前停的位置**最接近的 binary weight 是哪一个**，**把这个 binary weight 拿出来作为最后使用的 network**。

![Binary Connect：在 binary 权重上计算梯度（红），沿该方向更新实数权重（蓝）](slides/p4_04_binary_connect_training.webp)

### 4.5 Binary Connect 的实验结果

根据文献上的结果，Binary Connect **结果还不错**。这是在 **MNIST、CIFAR-10、SVHN** 三个 corpus 上的结果（错误率）：

| Method | MNIST | CIFAR-10 | SVHN |
| :--- | :---: | :---: | :---: |
| No regularizer | 1.30 ± 0.04% | 10.64% | 2.44% |
| BinaryConnect (det.) | 1.29 ± 0.08% | 9.90% | 2.30% |
| BinaryConnect (stoch.) | **1.18 ± 0.04%** | **8.27%** | **2.15%** |
| 50% Dropout | **1.01 ± 0.04%** | – | – |

- 正常的 network（No regularizer）在 MNIST 上的错误率是 **1.30%**；Binary Connect 的错误率是 **1.29%**（det.），**居然比原来的 network 还要强**，比正常 network 的 performance 还好一点。
- 为什么？可以把 Binary Connect 想象成一种 **regularization（正则化）**：它给 network 一些限制，**参数的值只能是 +1 和 -1**。所以相较于完全没有做 regularization 的 network，把参数二元化以后结果居然还好一点。
- 本来可能会期待把 weight 变成只有 +1 和 -1 会整个垮掉，结果**居然还好一点点**。
- 不过它**赢不过有 dropout 的结果**，**dropout 还是更好**（50% Dropout 在 MNIST 上为 1.01%）。

![Binary Connect 在 MNIST、CIFAR-10、SVHN 上的错误率，以及学到的滤波器可视化](slides/p4_05_binary_connect_results.webp)

---

## Part 5/6：Architecture Design（架构设计）——Low Rank Approximation 与 Depthwise Separable Convolution

> 对应视频：第 56 集 [Network Compression (5/6)](https://www.youtube.com/watch?v=L0TOXlNpCJ8)（11:52）

### 5.1 通过调整架构减少参数

下一个方向是**调整 network 的架构设计，让它只需要比较少的参数**。老师说：**这也许是今天在实作上最有效的做法**。

### 5.2 全连接网络：Low Rank Approximation（低秩近似）

先看 **fully connected network** 可以怎么做：

- 前一层有 $N$ 个 neuron，下一层有 $M$ 个 neuron，中间的 weight matrix 为 $W$。
- 在这两层之间**再插入一个 hidden layer**，这个 hidden layer 有 $K$ 个 neuron。
- 这个 hidden layer 的 neuron **没有 activation function，是 linear（线性）的**。
- 于是原来只有一层 $W$，变成两层：前一层到中间层的 $V$，以及中间层到下一层的 $U$。

**多加一层，参数反而变少？**

- $W$ 的参数量：前一层 $N$ 个、下一层 $M$ 个，所以是

$$
|W| = M \times N
$$

- $V$ 连接 $N$ 个输入与 $K$ 个中间 neuron，参数量为 $K \times N$；$U$ 连接 $K$ 个中间 neuron 与 $M$ 个输出，参数量为 $M \times K$。我们希望 $U$ 与 $V$ 相乘能做到原来 $W$ 能做的事：

$$
W \approx U V
$$

- 设计架构时，特别让 $K$ **不要太大**。例如本来 $N = 1000$、$M = 2000$，$K$ 可以给一个比较小的值，比如 **100**。
- $U$ 和 $V$ 的参数总和为：

$$
|U| + |V| = M \times K + K \times N = K(M + N)
$$

- 如果 $N$ 和 $M$ 都很大，$M \times N$ 会非常大；只要 $K$ 不大且满足 $K(M+N) < MN$，即

$$
K < \frac{MN}{M+N}
$$

就可以**减少参数量**（PPT 标注 $K < M, N$，**Less parameters**）。

**结论**：如果一个 fully connected network 的 layer 非常大，一个可以减少参数量的 trick 就是**插入一个 linear layer，并且这个 linear layer 的 neuron 不要太多**，这样可以减少参数量，同时做到的事情**可能仍然和原来非常类似**。

**代价：限制了模型容量**
- 插入这样的 layer，会给 network 一个比较大的限制。原本的 $W$ 可以做到 $U$、$V$ 相乘**做不到**的事情。
- 由线性代数可知，$U$ 与 $V$ 两个矩阵相乘，结果的 **rank（秩）一定小于等于 $K$**：

$$
\operatorname{rank}(UV) \le K
$$

- 而 $W$ **没有任何限制**。所以插入 linear layer 后，会**限制 network 的 capacity**，限制 network 能训练出来的参数，限制 network 原来可以做到的事情。

![Low rank approximation：在两层之间插入 K 维 linear 层，用 U、V 代替 W，参数更少](slides/p5_01_low_rank_approximation.webp)

### 5.3 复习：标准卷积（Standard CNN）

- 假设 input feature map 有 **2 个 channel**，每个 channel 是 **6×6** 的矩阵。
- input 有 2 个 channel 时，**filter 就会变成立体的**：input feature map 的「高度」（channel 数）是 2，filter 的高度也必须是 2。
- filter 的 size 可以自己定，这里定为 **3×3**；但因为 input 有 2 个 channel，filter 的 channel 也必须是 2。
- 把这个 filter 与 feature map 做 convolution（之前的影片讲过，这里不细讲），得到一个 **4×4** 的矩阵。
- filter 通常不止一个，这个例子有 **4 个 filter**，得到 **4 个 4×4 的矩阵**，叠在一起就是新的 feature map，交给下一个 convolutional layer。

**参数量**：
- 每个 filter 有 $3 \times 3 \times 2$ 个参数，共 4 个 filter，所以

$$
3 \times 3 \times 2 \times 4 = 72
$$

- 总共 **72 个参数**。要记住 72 这个值，因为等一下要把 convolutional layer 做简化，看看能从 72 减少到多少。

![Review: Standard CNN：2 个 6×6 输入、4 个 3×3×2 滤波器，共 72 个参数](slides/p5_02_standard_convolution_72.webp)

### 5.4 Depthwise Separable Convolution：拆成两个步骤

- 接下来介绍 **Depthwise Separable Convolution（深度可分离卷积）**，它把本来的 convolution **拆成两个步骤**。虽然拆成两步，但**只需要比较少的参数**，就能和原来的 convolution 做到**差不多的效果**。
- 一般的 convolution：input feature map 有 $N$ 个 channel，filter 就是立体的，也应该有 $N$ 个 channel。

**第一步：Depthwise Convolution（逐通道卷积）**
- 这里的 filter **不是立体的**，仍然是一个**矩阵，是 2D 的，不是 3D 的**。
- 限制：**input 有几个 channel，就设几个 filter**。例子中 input 是 2 个 channel，就设 2 个 filter。
- **每个 filter 只负责一个 channel**：浅蓝色 filter 对付浅灰色 input，深蓝色 filter 对付深灰色 input。
- filter 的 kernel size 都是 $k \times k$，但不是立体的。
- 每个 filter 各自处理它负责的 channel：浅蓝色 filter 扫过浅灰色 input，得到右边一个 **4×4** 的 feature map；深蓝色 filter 同理。
- 与一般 CNN 不同：一般 CNN **一个 filter 要处理所有 channel**，所以 filter 是立体的；在 depthwise convolution 中，**每个 filter 只管一个 channel**。
- 第一步中，**不同 channel 之间没有交集**，各做各的，**没有互相影响**。

PPT 要点：
- Filter number = Input channel number
- Each filter only considers one channel.
- The filters are $k \times k$ matrices
- There is no interaction between channels.

![Depthwise Convolution：filter 数量等于输入通道数，每个 filter 只处理一个通道，通道之间没有交互](slides/p5_03_depthwise_convolution.webp)

**第二步：Pointwise Convolution（逐点卷积）**
- 因为第一步各做各的，第二步就要把**channel 之间的关系**考虑进来。
- Pointwise convolution 用 **1×1 的 filter** 来处理不同 channel 之间的关系。
- 例如一个 1×1 的 filter，因为 input 现在有 2 个矩阵（2 个 channel），所以它有**两个参数**。
- 第一步的 output：input 是几个 channel，output 也一定是几个 channel（例子中都是 2）。
- 第二步其实**和一般的 convolution 一样**，不同之处只是：一般 convolution 的 filter 有大小，而这里 filter 的大小**固定为 1×1**。
- 用 1×1 filter 扫过 input feature map，得到一个 **4×4** 矩阵；**有几个 1×1 filter，就得到几个 4×4 矩阵**。这里有 **4 个 1×1 filter**，得到 4 个 4×4 矩阵。

**参数量对比**：
- 输入输出与前面标准卷积的例子一样：input 是 2 个 6×6，output 是 4 个 4×4。
- 第一步：2 个 3×3 矩阵，

$$
3 \times 3 \times 2 = 18
$$

- 第二步：4 个 1×1 filter，每个有 2 个参数，

$$
2 \times 4 = 8
$$

- 总共

$$
18 + 8 = 26
$$

- 原来需要 **72 个参数**，拆成两步后**只用了 26 个参数**。

![Pointwise Convolution：4 个 1×1 滤波器混合通道信息，总参数 18 + 8 = 26](slides/p5_04_pointwise_convolution_26.webp)

---

## Part 6/6：深度可分离卷积的直觉与参数量推导、Dynamic Computation 与课程总结

> 对应视频：第 57 集 [Network Compression (6/6)](https://www.youtube.com/watch?v=f0rOMyZSZi4)（13:08）

### 6.1 标准卷积的视角：一个 filter 吃 18 个输入

- 更直观地解释原来的 convolution 与 depthwise separable convolution 的关系。
- 标准 convolution 中，输出**左上角的值**怎么算出来？有一个 **3×3×2** 的 filter，把它放在 input feature map 的左上角，与左上角的 **3×3×2 个值**做内积（点乘相加），就得到左上角这个值。
- 所以可以想象：**filter 吃 18 个输入，得到一个输出**，放在左上角。
- 同理，黄色矩阵**左下角的值**：把另外一个 filter 放在左下角，这个 filter 也是**吃 18 个值作为 input，得到一个输出**。

![标准卷积：一个 3×3×2 的立体 filter 读取 18 个输入，产生一个输出](slides/p6_01_standard_conv_18_inputs.webp)

### 6.2 深度可分离卷积：在中间插入一个 feature map

- Depthwise separable convolution 的输出左上角的值，来自一个**中间产物**。
- 这个概念和最开始讲的 fully connected 很像：**在中间插入一个 linear hidden layer 就能让参数量变少**；这里也是**在中间再插入一个 feature map**。
- 这个中间 feature map 的 **channel 数与 input feature map 的 channel 数一样**。
- 输出左上角的值，是从**中间产物的左上角**、根据 **1×1 的 filter** 得到的。
- 中间产物左上角的值，是根据前面讲的**没有深度的 filter** 得到的：**每个 filter 只处理自己的 channel，完全不管其他 channel**。
- 所以可以想成：第一步 input 有 2 个 channel，就有 2 个 filter，**这两个 filter 各自只处理 9 个 input**；它们的 output 再由**另外一个（红色的）neuron** 吃进去，得到最终输出。
- 在这种图像中，**每一个 filter 其实可以看作拆成两层**，中间还有一层：原来一个 filter 是 **18 个 input 得到 1 个 output**，现在把 18 个 input **拆成 9 个 input 和 9 个 input**，分别用**两个 neuron** 处理，最后把这两个 neuron 的输出丢给红色 neuron，得到最终输出。

![深度可分离卷积拆成两层：两个各读 9 个输入的单元，再由一个单元合并输出](slides/p6_02_depthwise_separable_two_layers.webp)

### 6.3 关键直觉：不同 filter 之间共享第一层参数

- 黄色矩阵的**左下角**：来自**中间产物的左下角**，而中间产物的左下角来自**原来 feature map 的左下角**。
- 处理这个 feature map 时，用的**都是同样那两个蓝色的 neuron**；同样这两个蓝色 neuron 对不同位置的 input 产生输出，再丢给**黄色的 neuron** 得到输出。
- 所以在 depthwise separable convolution 中，**不同的（输出）filter 之间，前面有部分参数是共用的**：
  - 把原来的 filter 拆解成两层；
  - **第一层参数是共用的**；
  - **第二层采用不同的参数**。
- 这就是为什么 depthwise convolution **可以用比较少的参数做到类似的事情**：**不同 filter 之间共用同样的参数**。

![不同输出 filter 共享第一层的两个蓝色单元，只在第二层使用不同参数](slides/p6_03_shared_first_layer_params.webp)

### 6.4 参数量的一般公式推导

设：
- $I$：input channel 的数目（例子中 $I = 2$）；
- $O$：output channel 的数目（例子中 $O = 4$）；
- $k \times k$：kernel size（例子中为 3×3）。

**一般的 convolution**：
- 每个 filter 的参数量是 $k \times k \times I$，因为每个 filter 都是立体的，深度是 input channel 数 $I$；
- 有几个 output channel，就有几个 filter，即 $O$ 个 filter；
- 所以参数量为：

$$
k \times k \times I \times O
$$

**Depthwise separable convolution**：
- 第一步：filter 没有深度，每个 filter 只管自己的事，参数量为 $k \times k$；input 有 $I$ 个 channel，就需要 $I$ 个 filter，所以为

$$
k \times k \times I
$$

- 第二步：用 1×1 的 filter；input channel 是 $I$，每个 1×1 filter 有 $I$ 个参数；output channel 有多少，就需要多少个 1×1 filter，所以为

$$
I \times O
$$

- 总参数量：

$$
k \times k \times I + I \times O
$$

**两者相除**：把 depthwise separable convolution 的参数放在分子，一般 convolution 的参数放在分母：

$$
\frac{k \times k \times I + I \times O}{k \times k \times I \times O} = \frac{1}{O} + \frac{1}{k \times k}
$$

- 通常 $O$ 很大（output channel 数目，例如 512、128），$1/O$ 可以忽略，**只考虑 $1/(k \times k)$ 这一项**。
- $k$ 通常设为 3，**3×3 的 filter 很常见**。若 $k = 3$，则

$$
\frac{1}{k \times k} = \frac{1}{9}
$$

- 也就是说，**network 的参数量大约变成原来的九分之一**。

![参数量比较：一般卷积为 k×k×I×O，深度可分离卷积为 k×k×I + I×O，比值约为 1/(k×k)](slides/p6_04_parameter_count_ratio.webp)

### 6.5 延伸阅读：SqueezeNet、MobileNet、ShuffleNet、Xception

- 这样的设计被广泛用在各种号称比较小的 network 中，例如 **SqueezeNet、MobileNet**，还有 **ShuffleNet、Xception**。
- 其中最知名的是 **MobileNet**：从名字就知道，它是**为了把 network 放到手机上而设计的**。

To learn more（PPT 链接）：
- SqueezeNet：https://arxiv.org/abs/1602.07360
- MobileNet：https://arxiv.org/abs/1704.04861
- ShuffleNet：https://arxiv.org/abs/1707.01083
- Xception：https://arxiv.org/abs/1610.02357

![To learn more：SqueezeNet、MobileNet、ShuffleNet、Xception](slides/p6_05_to_learn_more_mobilenet.webp)

### 6.6 Dynamic Computation（动态计算）

最后一个主题非常简短，叫做 **Dynamic Computation**。

- 问题：**Can network adjust the computation power it need?**（network 能不能调整它所需要的运算量？）
- 例如手机**电量很不够**时，network 能不能**自动知道要减少运算量**，**先求有再求好**；但虽然先求有再求好，也希望在现有运算资源上**尽量做到最好**（PPT：减少运算量，先求有再求好，但也不要太差）。
- 另一方面，如果**运算资源很充足**，network 就**使尽全力**，把力量发挥出来，做到最好。

![Dynamic Computation：资源充足时做到最好，资源不足时减少运算量但也不要太差](slides/p6_06_dynamic_computation_motivation.webp)

**方案一：训练多个 classifier（Train multiple classifiers）**
- 最 trivial、最简单的 solution：训练**一大把 network**，从**最深到最浅**、从**参数最多到参数最少**；
- 再根据 device 当前的 computing power，**选择一个适当的 network**。
- 坏处：**需要存一大堆 network**，非常占储存空间。尤其设备上储存空间不太够，可能没办法存一打 network 来根据不同状况选择。

**方案二：在中间层接 classifier（Classifiers at the intermediate layer）**
- 能不能**只训练一个 network**，但给它不同的限制时，它都能做不同的应对？
- 例如在 network **每一个中间 hidden layer 都拉出一个 classifier** 做 classification。
- 一般的 network 有很多层，**一直要到最后一层才知道结果**；现在训练一些 classifier，把中间层的输出拿出来，**根据中间层就决定结果**。
- 使用时，可以根据运算资源调整：是**跑完第一层就得到结果**，还是**跑完第一、二层才得到结果**，从而**自由调整 network 需要的运算量**。

**直接这样做的问题一：浅层 classifier 效果差**
- network 前面几层的 filter 抽取的只是**很简单的 pattern**，一直到**后面的 layer**，CNN 抽出来的才是比较有用的 feature。
- 所以前面几层接出来的 classifier，performance **可能不太好**，实作上确实如此。
- 左图「Relative accuracy of the intermediate classifier」：纵轴是相对正确率，横轴是中间 classifier 的位置（相对于完整深度），从最浅到最深。**先忽略黑色的 MSDNet 曲线**。红色 DenseNet 与蓝色 ResNet 加上中间 classifier 后，**在很浅的地方拉出 classifier 时，结果都不太好**，因为 CNN 在靠近 input 处抽出来的特征很简单。

**直接这样做的问题二：中间 classifier 会伤害原来 network 的 performance**
- 这些中间 classifier 是与 network **jointly trained（联合训练）** 的，它们会**伤害原来 network 的 performance**。
- 原因：讲 CNN 时说过，比较底层的 filter 抽取**简单的 pattern**，简单 pattern 组合起来才能侦测**复杂的 pattern**。
- 但如果在第一层就加了一个 classifier，这个 classifier 也想得到好的正确率，就会**强迫前面的 filter 抽取一些能让它得到正确答案的（复杂）pattern**，**破坏原来 CNN 的布局**：本来前面只需要抽简单的东西，再组成复杂的东西；现在被强迫抽复杂 pattern。
- 右图「Relative accuracy of the final classifier」：蓝色线是 **ResNet** 的结果，纵轴是相对正确率，横轴是在不同 layer 加上 classifier 的位置。**在很接近 input 的地方加 classifier，整个 performance 会暴跌**；在**比较接近 output** 的地方加 classifier，影响比较小。

![Possible Solutions：训练多个分类器，或在中间层接分类器；中间分类器的相对准确率与对最终分类器的影响](slides/p6_07_possible_solutions_classifiers.webp)

**解决方法：MSDNet**
- 有没有方法解决这个问题？有。这些图都来自 **MSDNet（Multi-Scale Dense Networks）** 这篇 paper。
- 如果想知道 dynamic computation 怎么做，**MSDNet 是一个可以参考的方向**。老师说时间有限，就讲到这里。
- MSDNet 的特点（图中）：多尺度特征（不同尺度的 feature map）、dense connectivity、在不同深度设置 classifier，并可根据运算预算提前输出（early exit）。

![Multi-Scale Dense Networks（MSDNet）的多尺度结构与中间分类器](slides/p6_08_msdnet_multi_scale_dense.webp)

### 6.7 Concluding Remarks（全课总结）

本课介绍了让 network 变小的五个方向：

1. Network Pruning
2. Knowledge Distillation
3. Parameter Quantization
4. Architecture Design
5. Dynamic Computation

之后由助教讲解作业。

![Concluding Remarks：五个网络压缩方向](slides/p6_09_concluding_remarks.webp)

---

## 核心直觉与工程经验

### 1. 五大方向的核心直觉

| 方向 | 核心直觉 | 关键代价 / 风险 |
| :--- | :--- | :--- |
| **Network Pruning** | 网络是过度参数化的，移除不重要的 weight 或 neuron，再 fine-tune 恢复 | 一次剪太多会无法恢复，需迭代剪枝；weight pruning 造成不规则结构 |
| **Knowledge Distillation** | 小网络模仿大网络（或 ensemble）的软输出，软标签包含类别相似性信息 | 需要调 temperature；老师提到助教在作业上实作时效果并不特别明显 |
| **Parameter Quantization** | 用更少 bit 存参数：降位宽、分群共享代表值、Huffman 编码、二值化 | 量化带来精度损失；Binary Connect 类似正则化，但仍不如 dropout |
| **Architecture Design** | 用低秩分解或拆分卷积，在结构上减少参数 | 低秩近似限制 rank，从而限制容量 |
| **Dynamic Computation** | 根据设备当前资源决定用多少运算量 | 存多个模型占空间；中间 classifier 浅层效果差且可能伤害最终性能 |

### 2. 实战避坑与工程经验

1. **剪枝要小步迭代**：剪一点 → fine-tune → 重新评估重要性 → 再剪。一次剪太多，损伤无法恢复。fine-tune 后参数变了，**重要性必须重新计算**。
2. **评估模型大小要看真实文件大小**：把 weight 设为 0 但保留稠密结构，只是「自嗨」，模型文件大小不变，GPU 也不会因此加速。若目标是部署，优先考虑能真正改变结构的 **neuron / channel / filter 级别的结构化剪枝**。
3. **Weight pruning 的稀疏度不等于速度**：文献中 AlexNet 剪掉约 95% 参数、accuracy 只掉约 2%，但在多种 GPU 上 speedup 常常小于 1。**参数量、FLOPs 和实际延迟是三个不同指标**，必须在目标硬件上实测。
4. **「小网络能不能直接训练」没有定论**：Lottery Ticket 认为好的初始化（中奖彩票）是关键；Rethinking 则表明用真正随机初始化、训练足够多 epoch，from scratch 也能追平甚至超过 fine-tune。工程上两者都值得尝试，并注意训练 epoch 数的公平性。
5. **蒸馏的价值在软标签**：temperature 让 teacher 输出不再接近 one-hot，student 才能学到类别之间的相似性。输出经过 softmax/sigmoid 时，老师建议优先用 cross-entropy 而不是 MSE。蒸馏还可以把 ensemble 压成单模型，适合部署。
6. **量化压缩要算总账**：weight clustering 除了每个权重的 cluster ID，还要存代表值对照表；Huffman 编码能进一步压缩，但需要额外的解码逻辑。
7. **架构设计往往最有效**：老师认为调整架构是实作上最有效的做法。全连接层插入窄的 linear 层相当于低秩分解；卷积层用 depthwise + pointwise 分解，参数量约为原来的 $1/O + 1/k^2$，3×3 卷积时约为原来的 1/9。
8. **动态计算的难点在浅层**：浅层特征简单，中间 classifier 准确率低；并且联合训练会迫使浅层学习复杂 pattern，破坏 CNN 的层次结构。需要参考 MSDNet 这类专门设计。

---

## 公式与数字核对 / 口播勘误

### 1. 关键公式与数字逐项核对

| 项目 | 课程内容 / PPT 原始值 | 核对状态 |
| :--- | :--- | :---: |
| 五大方向 | Network Pruning、Knowledge Distillation、Parameter Quantization、Architecture Design、Dynamic Computation | 已核对（Part 1 Outline、Part 6 Concluding Remarks） |
| 剪枝流程 | Pre-trained Network (large) → Evaluate the Importance → Remove → Fine-tune → Are you happy? → 否回到评估，是得到 Smaller Network | 已核对（Part 1 PPT） |
| Lottery Ticket | ICLR 2019，https://arxiv.org/abs/1803.03635 | 已核对（Part 2 PPT） |
| Rethinking 表格 | 见 2.4 节表格，Scratch-B 多数情况下最高 | 已核对（Part 2 PPT） |
| Weight pruning 加速图 | AlexNet conv1–conv5；GPU：Quadro K600、Tesla K40c、GTX Titan；https://arxiv.org/pdf/1608.03665.pdf | 已核对（Part 2 PPT） |
| KD 软目标 | 1: 0.7，7: 0.2，9: 0.1 | 已核对（Part 3 PPT） |
| Temperature softmax | $y_i = \dfrac{\exp(x_i)}{\sum_j \exp(x_j)} \rightarrow y_i = \dfrac{\exp(x_i/T)}{\sum_j \exp(x_j/T)}$，$T = 100$；$x = (100, 10, 1)$，$y \approx (1, 0, 0)$；$x/T = (1, 0.1, 0.01)$，$y = (0.56, 0.23, 0.21)$ | 已核对（Part 3 PPT） |
| 降位宽 | 32 bit → 16 bit，模型大小变为 1/2 | 已核对（Part 4 口播） |
| Weight clustering | 16 个 weight 分 4 群，每个 2 bit；对照表 -0.4、0.4、2.9、-4.2；(-3.4 + -5.0)/2 = -4.2 | 已核对（Part 4 PPT） |
| Binary Connect 结果 | 见 4.5 节表格 | 已核对（Part 4 PPT） |
| 低秩近似参数量 | $W$：$M \times N$；$U$、$V$：$K(M+N)$；$\operatorname{rank}(UV) \le K$ | 已核对（Part 5 PPT 与口播） |
| 标准卷积参数量 | $3 \times 3 \times 2 \times 4 = 72$ | 已核对（Part 5 PPT） |
| 深度可分离卷积参数量 | $3 \times 3 \times 2 = 18$，$2 \times 4 = 8$，共 26 | 已核对（Part 5 PPT） |
| 一般参数量比值 | $\dfrac{k \times k \times I + I \times O}{k \times k \times I \times O} = \dfrac{1}{O} + \dfrac{1}{k \times k} \approx \dfrac{1}{k^2}$，$k = 3$ 时约 1/9 | 已核对（Part 6 PPT） |

### 2. 口播术语与内容勘误表

- **Part 1 人名**：语音转写为「央马克」，按 PPT 应为 **Yann Le Cun（Yann LeCun）**，论文标题 *Optimal Brain Damage*（AT&T Bell Laboratories）。
- **Part 1 口播**：「第五概念技术」应为「**深度学习技术**」；「重金设计硬体」应为「**重新设计硬件**」。
- **Part 2 Lottery Ticket 链接**：PPT 链接 https://arxiv.org/abs/1803.03635；老师口播称其为 ICLR 2019 的 paper。
- **Part 3 Temperature 例子**：语音转写为「X 有三个分别是 1、10、1」，但 **PPT 明确写 $x_1 = 100,\ x_2 = 10,\ x_3 = 1$**，且 $T = 100$ 时 $x_1/T = 1$，正文以 PPT 为准。
- **Part 3 术语**：语音中的「knowledge destination / installation」均为 **Knowledge Distillation**；「asseemble / uns sampleble」均为 **ensemble**。
- **Part 3 输出概率**：口播中「10 percent confidence 是 9」对应 PPT 的 0.1。
- **Part 4 位宽**：语音转写「30 个 bit」应为 **32 个 bit**。
- **Part 4 dropout**：语音「抓爆」为 **dropout**。
- **Part 4 XNOR-Net**：任务列出的 XNOR-Net 在本课 6 集口播中**没有展开讲解**，只在 Binary Weights 页右上角的参考文献中列出（https://arxiv.org/abs/1603.05279），与 Binary Connect、Binary Network 并列；笔记仅如实记录该参考文献。
- **Part 5 标题**：语音中的「face wise / dewise / thats why separ」均为 **depthwise separable convolution**。
- **Part 5 变量**：「前一层有 N 个、下一层有 and 个」对应 PPT 中的 $N$ 与 $M$。
- **Part 6 MSDNet**：语音「MSSE 内 / NSD 内」均为 **MSDNet（Multi-Scale Dense Networks）**。
- **Part 6 结尾**：课程结束后由助教讲解作业，作业讲解部分不在本集内容中。
