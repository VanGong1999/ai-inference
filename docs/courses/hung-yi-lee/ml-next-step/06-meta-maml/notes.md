# 李宏毅 ML Next Step · 专题 06：Meta Learning – MAML (1/9–9/9)

> 播放列表第 32–40 集，共 9 只视频，总时长约 72 分钟。本文按 Part 1/9 到 Part 9/9 逐集整理，目标是**只看这篇文档就能学到视频里的全部内容**。重点用 **黑色加粗** 标出。截图均保留原始完整画面（源视频为 640×480 的 4:3 画面，已等比放大并在左右补对称黑边，输出 1920×1080，没有裁切）。

| Part | 播放列表集数 | 视频 | 时长 | 主要内容 |
|---|---|---|---|---|
| 1/9 | 32 | [Meta Learning – MAML (1/9)](https://www.youtube.com/watch?v=EkAqYbpCYAc) | 07:41 | Meta Learning = Learn to Learn；与 Life Long Learning 的区别；把学习算法看作函数 $F$；三个步骤 |
| 2/9 | 33 | [Meta Learning – MAML (2/9)](https://www.youtube.com/watch?v=9k4ND-xjcgM) | 07:52 | 梯度下降学习算法里的人为设计部分；用初始化参数定义 learning algorithm set；定义 $F$ 的好坏 |
| 3/9 | 34 | [Meta Learning – MAML (3/9)](https://www.youtube.com/watch?v=PznN0w7dYc0) | 10:22 | 训练任务 / 测试任务 / 验证任务；课堂问答；Few-shot 与 Support / Query Set；$F^*$ 与测试流程 |
| 4/9 | 35 | [Meta Learning – MAML (4/9)](https://www.youtube.com/watch?v=knaAdp5uWRg) | 05:14 | Omniglot；N-way K-shot；20-way 1-shot 例子；按字符划分任务 |
| 5/9 | 36 | [Meta Learning – MAML (5/9)](https://www.youtube.com/watch?v=vUwOA3SNb_E) | 13:23 | 问答；MAML 与 Reptile 简介；MAML 的 loss $L(\phi)$；MAML vs Model Pre-training；只更新一次的原因 |
| 6/9 | 37 | [Meta Learning – MAML (6/9)](https://www.youtube.com/watch?v=dV-Crj8hsJM) | 06:33 | 正弦回归 toy example；Omniglot 与 Mini-ImageNet 结果表 |
| 7/9 | 38 | [Meta Learning – MAML (7/9)](https://www.youtube.com/watch?v=mxqzGwP_Qys) | 08:54 | 元梯度推导（链式法则、二阶项）；First-Order Approximation |
| 8/9 | 39 | [Meta Learning – MAML (8/9)](https://www.youtube.com/watch?v=3z997JhL9Oo) | 05:11 | MAML 的实际实现轨迹；与 pre-training 轨迹对比；机器翻译 MetaNMT 应用 |
| 9/9 | 40 | [Meta Learning – MAML (9/9)](https://www.youtube.com/watch?v=9jJe2AD35P8) | 06:53 | Reptile；Reptile 与 pre-training、MAML 的关系；学习架构与更新规则；乌龟背上的乌龟；疯狂的想法 |

---

## Part 1/9：Meta Learning 是什么（第 32 集）

![Meta Learning Part 1 标题页](slides/p1_01_title.webp)

### 1.1 Meta Learning = Learn to Learn

- 对多数人来说，**Meta Learning** 是一个新概念。它其实就是 **Learn to Learn（学会学习）**。
- 今天我们已经可以让机器去做学习；**下一步要让机器做的，不只是「学习」，而是「学习如何去学习」**。
- 期待的效果是：机器**学过一大堆任务以后，根据在过去任务上汲取的经验，变成一个更厉害的学习者**；往后遇到一个新任务时，**它可以学得更快**，因为它从过去的任务中学到了新的学习技巧。

![Introduction：学过 Task 1、Task 2 … Task 100 后成为更好的学习者](slides/p1_02_intro_better_learner.webp)

- 例子：过去教机器做了**语音辨识**，又教它做了**影像辨识**，之后再教它做**文字分类**时，它可能会做得更好。
- 虽然文字分类与影像、语音没有太直接的关系，但机器在过去的任务里**学到了怎么学习**。它**并不是**因为更会做语音辨识或影像辨识，才让文字辨识做得更好；而是它从这些任务里**不只学到了怎么做某些特定任务，而是学习到了「学习」这件事情**，所以未来遇到新任务就可以学得更快。

### 1.2 Meta Learning 与 Life Long Learning 的区别

有人可能觉得这和之前讲过的 **Life Long Learning** 有点像。确实，Life Long Learning 也是让机器先看过一大堆过去的任务，希望它在新的任务上仍然做得到。但两者着眼点不同：

![Meta Learning 的设定：Training Data 经过 Designed by Developers 的 Learning Algorithm 得到 f](slides/p1_03_lifelong_vs_meta.webp)

- **Life Long Learning**：**不断用同一个模型来做学习**，期待**同一个模型可以同时学会很多技能**。
- **Meta Learning**：**不同的任务仍然有不同的模型**，每一个任务有自己的模型；但期待机器能从过去的学习经验中学到一些东西，使得**未来要训练一个新模型时，可以训练得更快、更好**。这就是 Meta Learning 的精神。

### 1.3 回顾 Machine Learning：学习算法把训练资料变成函数

- **Learning Algorithm（学习算法）是人设计的**。它把训练资料当作输入。
- 例如要做一个猫狗辨识器，就给它一堆图片，每张图片都标注是猫还是狗；丢给学习算法，它就**吐出一个 function $f$**。
- 如果用 CNN，它吐出的就是 **CNN 的参数**，也就是用 gradient descent 这个算法训练下去得到的参数。有了参数就得到了一个 function，可以拿来辨识新的影像。

![Machine Learning：Training Data 输入 Learning Algorithm，输出 f，用于 Testing Data](slides/p1_04_ml_learning_algorithm.webp)

### 1.4 把学习算法也看成一个函数 $F$

- 在 Meta Learning 里，把 **learning algorithm 也想成一个函数**，用**大写的 $F$** 表示。
- 这个函数 $F$ **吃进去的是训练资料，吐出来的是另外一个函数** $f$；在例子里 $f$ 可以拿来做猫狗的影像辨识。
- 听起来很神奇：learning algorithm 可以想成一个函数，输入资料，输出就是要找的、能做影像辨识的函数。
- **Meta Learning 要做的，就是让机器自动找出这个 learning algorithm**，自动找出这个「能够吐出另外一个函数的函数」。

![Learning Algorithm 本身也是一个函数 F](slides/p1_05_learning_algorithm_as_function_F.webp)

### 1.5 一句话概括

- **Machine Learning**：让机器具备**根据资料找出某一个函数 $f$** 的能力（第一堂课就讲过）。
- **Meta Learning**：让机器**根据资料找一个「找函数 $f$ 的函数 $F$」** 的能力。
- 文法剖析：外面一层是「有能力去找一个函数 $F$」；这个大写的 $F$ 的能力是**找出小写的 $f$**，$f$ 可以用在想做的事情上，例如影像辨识。
- 更具体地说：$F$ 的**输入是训练资料，输出是训练后的模型**。如果用 neural network 当模型，输出就是一个 neural network（更具体地说是 neural network 里的参数），再把这些参数拿去做各种事情。
- 所以 Machine Learning 和 Meta Learning **都是要叫机器去找一个函数，只是要找的函数所做的事情不一样**。

![Machine Learning 找 f，Meta Learning 找 F](slides/p1_06_ml_vs_meta_definition.webp)

![F 的输入是训练资料，输出是训练后的模型](slides/p1_07_F_maps_data_to_model.webp)

### 1.6 机器学习的三个步骤，换成 learning algorithm

机器学习就是三个步骤（开学第一周就看过）：

1. **定义一个 function set**；
2. **定义一个衡量 function 好坏的指标，也就是 loss function**；
3. **找出最好的 function**（例如用 gradient descent）。

**Meta Learning 也一样，只要把这三个步骤里的「function」全部换成「learning algorithm $F$」**：

1. **定义一个 learning algorithm set**：定义一组 learning algorithm，事先不知道哪一个比较好；
2. **定义 learning algorithm 的 loss function**：告诉你哪些 algorithm 比较好、哪些比较不好；
3. **找出最好的 learning algorithm**。

接下来就按这三个步骤一步一步讲 Meta Learning 怎么做。

![Meta Learning 的三个步骤：Define a set of learning algorithm / goodness of function / pick the best function，红色圈出换成 learning algorithm](slides/p1_08_three_steps_meta.webp)

---

## Part 2/9：定义 learning algorithm set 与 $F$ 的好坏（第 33 集）

### 2.1 什么叫做「一组 learning algorithm」

- 在 Machine Learning 里，「准备一个 function set」通常指**神经网络的架构**：定出网络架构，就有了一个 function set。
- 那什么叫做一组 learning algorithm？先看常用的学习算法 **gradient descent** 怎么做：
  1. 先定义一个 **network 的架构**（人为定的）；
  2. **初始化参数**：从某一个 distribution 里 sample 出数值作为初始参数；
  3. 根据初始参数和训练资料**计算 gradient**，用 $g$ 表示；
  4. **更新参数**：把 gradient 乘上一个小小的 learning rate，从当前参数中减掉，得到新的参数；
  5. 根据新的参数再计算一次 gradient（老师特别说明：这里两次都写 $g$ 不太精确，因为参数不同，算出来的 gradient 应该不同），再更新参数；
  6. **反复很多次**，最后输出最终的训练结果，最终参数记为 $\hat{\theta}$。
- **整个训练过程可以看作一个函数**：输入是训练资料，输出是最终训练后的结果。

![Gradient descent 学习算法：Network Structure → 初始化 → Compute Gradient → Update → … → 输出最终参数](slides/p2_01_gradient_descent_algorithm.webp)

### 2.2 红色方块：人为设计的部分

训练过程中有很多步骤是**人手去设计**的：

- **network 架构**长什么样子，是人设计的；
- **初始参数怎么来**，也是人想办法设计出来的，**不是学出来的，是设计出来的**；
- **得到 gradient 以后怎么更新参数**也是人 design 的：可以调整 learning rate，可以调整 learning rate 的设定方式，选择不同的 optimizer（老师口播提到 Adam 等）就有不同的更新方式。

这些在图中用**红色方块**标出。红色方块里**选择不同的设计，就等于得到了不同的 learning algorithm**。

![红色方块标出人为设计的部分：network 架构、初始化、更新方式](slides/p2_02_human_designed_red_boxes.webp)

- Meta Learning 要做的，就是看看红色方块里**有没有一些部分不要人来设计，而是让机器自己来学**。
- 例如放宽**参数初始化**的设计：**每次用不同的初始化值，就会得到不同的学习结果**，所以**不同的初始化值可以想成不同的 learning algorithm**。
- 能不能不用人为定义的方法找初始化值，而是**让机器自己学出什么样的初始参数对训练而言最好**？如果能做到，就算达成了 Meta Learning 的其中一块。
- 因此：**不同的 initial 参数 = 不同的 learning algorithm**；不预设 initial 参数怎么找出来、应该长什么样子，就等于有了一个 **learning algorithm set**。

（老师在这里问大家有没有问题，没有就继续。）

### 2.3 如何评量一个 learning algorithm $F$ 的好坏

- 原来的 Machine Learning 会定义一个 loss function 来评价一个 function 的好坏；这里要评价 learning algorithm $F$ 的好坏，**一样可以定义一个 loss function**。
- 怎么知道一个 learning algorithm 是好还是不好？**实际拿它来学一些 task 看看**。
- **Task 1**：猫和狗的分类。准备训练资料，把训练资料丢给要评估的 learning algorithm $F$，学出一个训练结果，记为 $f^1$。
- 学习结果好不好，要有 testing set 来评量：把 Task 1 的 testing data 丢到 $f^1$ 里，看得到什么结果，记为 $l^1$。

![Task 1：训练资料经 Learning Algorithm F 得到 f^1](slides/p2_03_evaluate_task1.webp)

![Task 1 的测试资料送入 f^1，得到 loss l^1](slides/p2_04_evaluate_task1_loss.webp)

- **只有一个任务是不够的**：也许这个 algorithm 只是特别会解任务一，不会解别的任务。所以要**准备一把任务**来衡量 learning algorithm 的好坏。
- 类比：在 Machine Learning 里，要知道一个 function 好不好，要准备一个 training set 去评量；这里要评量 learning algorithm 好不好，就要准备**一个任务的集合**，一大堆任务。
- **Task 2**：与任务一不太一样，可能是分类苹果和橘子。learning algorithm 找出另外一个 function $f^2$；把任务二的测试资料放到 $f^2$ 里，得到在 task 2 上的表现，用 $l^2$ 表示。
- 所以 $l^1$ 是 $F$ 产生的函数在第一个任务 testing set 上的 loss，$l^2$ 是在 task 2 的 testing set 上的 loss。

![Task 2：苹果与橘子分类，得到 f^2 与 l^2](slides/p2_05_evaluate_task2.webp)

### 2.4 把所有任务的 loss 加起来

- 假设手上有 **$N$ 个 task**，让一个 learning algorithm 去学这 $N$ 个 task，每个 task 都可以算出一个 loss 值。
- 这个 loss 用**小写的 $l$** 表示，**上标 $n$ 代表第几个 task**。
- 把所有任务上「用这个 learning algorithm 得到函数后再测试」得到的 loss **全部加起来**，得到 **$L$**，用这个 $L$ 评估 learning algorithm 的好坏：

$$
L(F)=\sum_{n=1}^{N} l^n
$$

- 把 learning algorithm 丢进大写的 $L$，**$L$ 的值越小，就代表这个 learning algorithm 越好**。
- 这是第二步：有办法定义出一个 learning algorithm 是好的还是不好的。

![L(F) 等于所有 N 个 task 的 testing loss 之和](slides/p2_06_loss_sum_tasks.webp)

---

## Part 3/9：训练任务、测试任务、验证任务与 Few-shot（第 34 集）

### 3.1 训练资料的不同：训练任务与测试任务

- Meta Learning 和 Machine Learning **光是在训练资料上就非常不同**。
- Machine Learning 的训练资料：例如猫狗分类，要准备一大堆训练 image 和一大堆测试 image。
- Meta Learning 里，要准备的**不是训练资料和测试资料，而是训练的任务和测试的任务**；**每一个任务里面都有训练资料和测试资料**。
- 幻灯片上虽然只画了任务一和任务二，但**要训练得好，可能要准备上百、上千个训练任务**；每一个训练任务就是一个范例（example），所以要准备很多训练任务。

![Training Tasks：Task 1 猫狗、Task 2 苹果橘子，每个任务都有 Train 与 Test](slides/p3_01_training_tasks.webp)

- 有了训练任务，还要有**测试任务**；测试任务当然要和训练任务**不太一样**（图中是自行车和汽车的分类）。

### 3.2 验证任务

- 有时候也需要 **validation 的任务**，或者叫做 development 的任务。
- 回忆：做训练时为了避免 overfitting，选参数时要把 training set 切出一个 validation set。
- 如果 Meta Learning 里**也有参数要调**，就把**训练任务里切一些任务出来当作 validation 的任务**，用这些 validation 任务决定参数怎么调整。

![Testing Tasks 与训练任务不同；Sometimes you need validation tasks](slides/p3_03_validation_tasks.webp)

### 3.3 课堂问答

**问题 1（训练任务和测试任务是否必须是同类任务）**：老师回答，**这取决于使用的 Meta Learning algorithm**。

- 接下来要讲的技术叫 **MAML**。MAML 限制的是：**所有任务的 model，也就是 network 的 structure，必须是一样的**；但这**并不是一定要这样限制**。
- 有一些更 general 的 algorithm，例如**可以学怎么 update 参数**的算法。怎么 update 参数、怎么设 learning rate，**和 model 本身完全没有关系**。
- 所以有人试过：训练时全部都是影像分类任务，但测试任务是**语音辨识和翻译**，看看做不做得起来——**好像还是有一些成果**。
- 结论：取决于 Meta Learning 的方法长什么样；有的方法要求训练任务和测试任务的模型一样，有的可以不一样。

**问题 2**：老师补充，MAML 的 learning algorithm **仍然是 gradient descent**，整个流程就是做 gradient descent。MAML 做的事情是**自动找出一个它认为对所有任务都最好的初始参数**；接下来怎么 update 初始参数，用的仍然是 gradient descent，和一般的 gradient descent 一模一样。

- 也有一些**疯狂的做法**：直接训练一个 network，**输入是训练资料，输出是现在 model 的参数**，至于这个 network 是什么就不知道，它就是一个 network structure，吐出另一个 model 的参数。

**问题 3（不同任务的 loss function 是否可以不同）**：老师回答，**不需要这样限制**。就算是 MAML，虽然不同 task 的 network 架构都一样，**但如果 loss function 不一样，其实也可以跑**。虽然文献上没有看到有人做过这样的测试，但在 MAML 里，就算不同 task 的 loss function 定义不一样（有的是 cross entropy，有的是别的），也没有问题。

**问题 4（学到的是速度还是最终效果）**：老师回答，**这取决于训练目标，也就是大 $L$ 怎么定**：

- 如果 $L$ 定义为：**固定 update 参数的次数**，例如只允许 update 三次，看 loss 可以下降多少，那么**速度**就是可能学到的东西。
- 如果和 update 参数多少次没有关系，而取决于**最后参数收敛时小 $l$ 有多低**，那学到的就是一个能让训练完以后 loss 比较低的 algorithm；它可能是**比 gradient descent 更厉害的 algorithm**，可能胜过 SGD、momentum、Adam 等，因此最后得到比较小的 loss。

### 3.4 为什么 Meta Learning 常和 Few-shot Learning 一起讨论

- 老师说，讲到这里大家可能觉得很神奇、非常抽象，等一下讲实际例子会更清楚。方法非常多，所以 Meta Learning **不会只讲一堂课，可能会讲两周以上**；今天只先介绍最知名的方法 **MAML**，以及 MAML 的一个变形 **Reptile**，其他东西下周再讲。
- Meta Learning 常常和 **Few-shot Learning** 一起搭配使用。Few-shot Learning 的意思是：做某个任务（例如分类）时，**每一种类别只给非常非常少的资料**。例如做猫狗辨识时，只给一张猫的图、一张狗的图，希望机器看一个例子就知道怎么分辨猫和狗。
- 为什么常搭配？因为要检查一个 algorithm 好不好，**要跑过一整个训练流程才知道**。如果每次跑一个训练流程要一天（资料多时训练一天也不奇怪），那这个事情没办法做。
- 所以做 Meta Learning 时，往往假设是 **Few-shot Learning**：**这些 task 的训练资料都非常少，可以非常快地跑完训练**。
- 老师提到课程网站上今天的内容有时写 Few-shot Learning、有时写 Meta Learning，是因为犹豫过以哪个为主轴，最后决定**以 Meta Learning 为主轴**。

### 3.5 Support Set 与 Query Set

![Meta Learning 常在 few-shot learning 中讨论；任务内 Train/Test 的命名](slides/p3_04_few_shot_support_query.webp)

- 在 Few-shot Learning 里，通常**不把一个 task 里面的训练资料和测试资料叫做训练资料和测试资料**，而往往把**训练资料叫做 Support Set，把测试资料叫做 Query Set**。
- 为什么要取别的名字？因为**每一个 task 的 training set，这些 task 合起来又是 Meta Learning 的 training set**，它们都叫 training set，写文章或讲课时就会整个乱掉。
- 所以文献上很多人把 task 里的 training set 改叫 **support set**，testing set 改叫 **query set**。
- 老师说明自己的讲法：每一个 task 里仍然有 train 和 test；但**不把这些 task 叫做 training set 或 training data**，而是说它们是 **training tasks 和 testing tasks（训练的任务和测试的任务）**。

### 3.6 找出最好的 learning algorithm $F^*$

- 定义好 loss function 后，就可以找最好的 learning algorithm $F^*$：**代入大 $L$ 算出来 loss 最小的那个 learning algorithm**。
- 怎么找？要解一个 optimization 问题，找一个 $F$ 让 $L(F)$ 最小：

$$
F^*=\arg\min_F L(F)
$$

![定义 L(F) 并找出 F* = arg min L(F)](slides/p3_05_find_best_F_star.webp)

### 3.7 测试流程

有了 $F^*$ 就训练完毕，接下来在测试任务上测试：

1. 测试任务里一样有训练资料；把这些训练资料丢进 $F^*$，$F^*$ 会**找出一个 function $f^*$**；
2. 把测试任务里的**测试资料**用 $f^*$ 进行测试，看看结果怎么样；
3. **这个结果就是 Meta Learning 整个方法的好坏**。

![测试任务：训练资料进入 F* 得到 f*，再用测试资料评估](slides/p3_06_testing_new_task.webp)

---

## Part 4/9：Omniglot 与 N-way K-shot（第 35 集）

### 4.1 Omniglot 数据集

- 要做这些东西，总要有 benchmark 的 corpus。做影像辨识时很多人拿 MNIST 当 benchmark；Meta Learning 里很多人拿一个叫做 **Omniglot** 的 corpus（老师特别去看了别人怎么念这个名字）。
- Omniglot 里是一大堆奇怪的符号，**总共有 1623 个不同的符号**，**每一个符号有 20 个范例**：每个符号都请 **20 个不同的人**来写，所以每个符号有 20 个不同的范例。右上角就是某一个符号由 20 个不同的人写出来的 20 个不同样子。
- 资料来源：https://github.com/brendenlake/omniglot

![Omniglot：1623 characters，Each has 20 examples](slides/p4_01_omniglot_dataset.webp)

### 4.2 N-way K-shot

- Omniglot 往往被设计成一个 **few-shot classification** 的测试。使用时要先决定分类任务里有多少 **way** 和多少 **shot**：
  - **way**：分类任务里有**多少个 class**；
  - **shot**：**每一个 class 有多少个 example**。
- 所以 **N-way K-shot classification** 就是：**每一个任务里有 N 个 class，每个 class 有 K 个 example**。

![N-ways K-shot classification：N 个 class，每个 class K 个 example](slides/p4_02_n_way_k_shot.webp)

- 例子：**20 ways 1 shot**。分类问题总共有 **20 个不同的类别**，**每一个类别只提供一张训练资料**。
- 训练资料看起来就是 20 个不同的符号，每个符号代表一个类别，每个类别只给一个 example，希望机器学出一个 20 类的分类器。
- **如果直接拿这 20 张图片用普通的方法去训练，应该会惨掉**。但希望 Meta Learning 能学出一个很厉害的 learning algorithm，厉害到每个类别只要看一张 example 就能做得很好。

### 4.3 测试与课堂互动

- 测试时和一般测试一样：丢一张图片进来，问这张图片是这 20 个类别中的哪一个。图中 Testing set 标注为 **Query set**，Training set 标注为 **Support set**。

![测试图片：属于 20 个类别中的哪一个；Testing set 即 Query set](slides/p4_03_testing_set_query.webp)

- 老师说听说人做 few-shot learning 真的非常强，请大家试一下这个 one-shot，给 3 秒钟。
- 老师和同学都认为答案是**中间下面那一个**；有同学说它看起来有点像「豌豆射手」，也有同学提到藏文、梵文符号。老师说大家都很厉害，认得一大堆符号，并同意这应该是正确答案。

### 4.4 划分字符、制造任务

- 实际训练时，要把这些符号分成两类：**训练组**和**测试组**。
- 常见做法：在 **1623** 个符号里选 **1200 个**做训练组，剩下的当作测试组；如果想的话，可以从训练组里再分一些出来当作 **validation 组**。
- **制造训练任务**：假设要做一个 N-way K-shot 的 task，就从训练组里**随机抽出 N 个 character**，然后**每个 character 随机抽出 K 个 example**，就制造出一个训练任务。
- 要制造出**很多很多训练任务**才能做 Meta Learning。
- **测试任务**的产生方法与训练任务一样，**唯一不同**的是：测试时符号要**从测试组里选**，这样训练和测试用的符号**不会重叠**。

![Split characters into training and testing characters；Sample N training characters, sample K examples from each sampled characters → one training task](slides/p4_04_split_characters_tasks.webp)

- 为了让大家对每个任务长什么样有更具体的感觉，老师提到网络上有一个 demo 可以看（幻灯片右上角：Demo of Reptile，https://openai.com/blog/reptile/ ）。

---

## Part 5/9：MAML —— 学习初始化参数（第 36 集）

### 5.1 开头问答：直接用少量样本训练分类器？

- 有同学问：能不能直接用三个 example 训练一个 classifier？老师回答，**这样通常会掉（效果很差）**。
- 老师说自己没有非常懂同学说的 one-shot learning 方法是什么，但**那些 one-shot learning 的方法往往就是 Meta Learning 方法的其中一种**。例如很多 one-shot 做得非常强的 model，比如 **Matching Network** 或 **Prototypical Network**，仔细想想都可以算是**放在 Meta Learning 框架下学习的其中一种方法**。

### 5.2 今天介绍的两个方法

![Techniques Today：MAML 与 Reptile](slides/p5_01_techniques_today.webp)

- 今天介绍两个方法，下周再讲更多其他方法，包括刚才提到的 Matching Network、Prototypical Network 等。
- **MAML**：ICML 2017 的 paper，Chelsea Finn, Pieter Abbeel, and Sergey Levine, *Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks*。
- **Reptile**：Alex Nichol, Joshua Achiam, John Schulman, *On First-Order Meta-Learning Algorithms*, arXiv 2018（老师说还不知道投到哪个 conference）。
- MAML 听起来像**哺乳类**动物，Reptile 是**爬虫类**，所以幻灯片上放了一只猫和一只蜥蜴。
- MAML 为什么叫 MAML，从 title 就能看出来：**Model-Agnostic Meta-Learning**，model-agnostic 意思是**与 model 无关**，可以跨 model，不受 model 限制。
- Reptile 为什么叫 Reptile，老师读完 paper 还是不知道，怀疑是不是为了玩梗——MAML 是哺乳类，硬凑一个爬虫类叫 Reptile；看不出它是什么的缩写，欢迎知道的同学告诉老师。

### 5.3 MAML 做什么：学习最好的初始化参数

- **MAML 做的事情是：学一个最好的 initialization parameter**。过去 initialization parameter 是从某一个 distribution 里 sample 出来的，现在要**学**出来。
- 定义一个 loss function，它的**自变量是初始化参数**，告诉我们这组初始化参数是好还是不好。
- 怎么知道？**拿这组初始化参数去各个不同的 task 上做训练**。虽然初始化参数一样，但在不同 task 上最终学出来的 model 会不一样。
- 记号：
  - $\phi$：初始化参数；
  - $\hat{\theta}$：learning algorithm 最终学出来的 model；
  - $\hat{\theta}^n$：在第 $n$ 个 task 上学出来的 model。$\hat{\theta}^n$ 显然和初始化参数 $\phi$ 有关系：给不同的初始化参数，就算 gradient descent 方法都一样，最后学出来的 $\hat{\theta}$ 也会不一样。
  - $l^n(\hat{\theta}^n)$：把 $\hat{\theta}^n$ 这组参数拿去 task $n$ 的 testing set 上测试得到的 loss。
- 有 $N$ 个 task，都用 $\phi$ 做初始化参数训练出 $\hat{\theta}^n$，把它们在 $N$ 个 task 上的 loss 全部加起来，就是 $\phi$ 的 loss：

$$
L(\phi)=\sum_{n=1}^{N} l^n(\hat{\theta}^n),\qquad
\hat{\theta}^n=\phi-\epsilon\nabla_{\phi} l^n(\phi)
$$

（第二个式子是一步更新的写法，后面会讲到。）

![Loss Function: L(φ) = Σ l^n(θ̂^n)；Only focus on initialization parameter φ](slides/p5_02_only_focus_initialization.webp)

**课堂问答**：
- 同学问是不是所有 task 都用同一个 initialization。老师确认：**所有 task 都用一样的 initialization**，所以 MAML 的限制是**所有 task 的 model structure 必须一样**。
- 另一位同学确认理解：每一个小任务都是一个训练过程，每个小任务都要拿 $\phi$ 再去做训练。老师确认没错。

### 5.4 如何最小化 $L(\phi)$

- 用 **gradient descent**：只要有办法算出 $\phi$ 对 $L(\phi)$ 的 gradient 就结束了。
- 算出 gradient 后乘上一个 learning rate $\eta$（需要调），就可以 update：

$$
\phi \leftarrow \phi - \eta \nabla_{\phi} L(\phi)
$$

![How to minimize L(φ)：Gradient Descent，φ ← φ − η∇_φ L(φ)](slides/p5_03_loss_of_phi.webp)

### 5.5 MAML 与 Model Pre-training 的区别

- 要强调 **MAML 和 Model Pre-training 不太一样**。
- **Model Pre-training**：某个任务的 data 很少，但另一个任务的 data 很多，就把 model **pre-train 在有大量资料的任务上**，再 **fine-tune 到只有少量资料的任务上**。
- 差别在 loss function：
  - **MAML**：$l^n$ 是用 $\phi$ **训练完以后的 model $\hat{\theta}^n$** 算出来的，是**训练过后**的 model；
  - **Model Pre-training**：拿**现在手上的 model $\phi$ 直接**去衡量它在拿来做 pre-training 的那些 task 上表现怎么样。

![MAML：Find φ achieving good performance after training；Model Pre-training (widely used in transfer learning)：Find φ achieving good performance，L(φ)=Σ l^n(φ)](slides/p5_04_maml_vs_pretraining_loss.webp)

| | MAML | Model Pre-training |
|---|---|---|
| Loss | $L(\phi)=\sum_{n=1}^{N} l^n(\hat{\theta}^n)$ | $L(\phi)=\sum_{n=1}^{N} l^n(\phi)$ |
| 评估对象 | $\phi$ **训练之后**得到的 $\hat{\theta}^n$ | $\phi$ **本身** |
| 目标 | 找**训练之后**表现好的 $\phi$ | 找**现在**表现好的 $\phi$ |
| 老师的说法 | 看 model 的**潜力** | 看 model 的**现在** |

### 5.6 用 loss 地形理解

- 横轴是 model parameter 的变化（model 其实是高维的，这里假设一维）。深绿色线和浅绿色线代表两个不同的 task（task 1 和 task 2）的 loss 与 model parameter 之间的关系。
- **MAML**：**不在意初始参数 $\phi$ 在 training task 上表现如何**，这不是重点；**真正在意的是 $\phi$ 经过训练以后的表现**。
- 图中 $\phi$ 在 task 1 上表现不是很好，在 task 2 上可能也不是很好，但它可能是一个很不错的 $\phi$：
  - 拿它当初始参数，在 task 1 上顺着 gradient 方向一路滚下去，可以走到最好的参数 $\hat{\theta}$，loss 很小；
  - 在 task 2 上，顺着 task 2 的 gradient 方向走下去，也可以找到 task 2 最好的参数。
- 所以虽然 $\phi$ 本身拿去做 task 1、task 2 都没有很强，但**用 task 1、task 2 的 data 训练以后可以变得很强**，它就是一个好的 $\phi$。

![MAML：我们不在意 φ 在 training task 上表现如何；我们在意用 φ 训练出来的 θ̂^n 表现如何](slides/p5_05_maml_landscape_potential.webp)

- **Model Pre-training**：**在意现在这个 model 表现得怎么样**。对它来说，一个好的 $\phi$ 可能在某个位置，在 task 1 上表现很好，在 task 2 上也表现不错；要找的是**同时在两个任务上都表现好**的 $\phi$。
- 但它训练以后好不好就不知道：**虽然现在很好，训练以后不一定很好**。例如把这个位置当初始值，在第二个 task 上训练时，最后会**卡在一个 local minimum**，loss 并没有很小（旁边有更好的 minimum）。
- 这个 $\phi$ 对 Meta Learning 来说不是好的 $\phi$，但 Model Pre-training **没有把训练这件事考虑进去**。

![Model Pre-training：找在所有 task 都最好的 φ](slides/p5_06_pretraining_landscape.webp)

- 总结：**Model Pre-training 想找一个在训练任务上得到好结果的 $\phi$；MAML 要找一个在这些任务上经过训练以后可以得到好结果的 $\phi$**。
- Model Pre-training 看的是**现在**这个 model 表现怎么样；MAML 看的是这个 model 的**潜力**，也就是经过训练以后表现怎么样。
- 类比：毕业以后要去工作还是去念博士？去工作是现在马上去工作马上有钱赚，这是 Model Pre-training 的想法；念博士是知道念完博士以后人生道路会更加宽广，这是 MAML 的想法。（老师笑说现在好像没什么人要念博士，上课时会忍不住帮念博士这件事宣传一下。）

![After Training（MAML）vs Now（Model Pre-training）](slides/p5_07_after_training_vs_now.webp)

### 5.7 实作：假设只 update 一次参数

- MAML 实作时，假设 training algorithm **只会做一次 update**。
- 一般做 gradient descent 时 update 不止一次，可能成千上万次；但在 MAML 训练时，**假设参数只会被 update 一次**：初始参数 $\phi$ 是训练出来、自己找出来的，计算一次 gradient、被 update 一次后得到 $\hat{\theta}$，就当作最终的模型训练结果。
- 所以 $\phi$ 和 $\hat{\theta}$ 之间的关系很直觉：

$$
\hat{\theta}=\phi-\epsilon\nabla_{\phi} l(\phi)
$$

这里省略了上标 $n$，$l$ 代表某一个 task 的 loss function：把 $\phi$ 对某一个 task 的 loss function 算 gradient，从 $\phi$ 中减掉，就得到在那个 task 上训练出来的结果 $\hat{\theta}$。

![MAML 一步更新：θ̂ = φ − ε∇_φ l(φ)](slides/p5_08_one_step_update.webp)

### 5.8 为什么只 update 一次

老师给出几个理由：

1. **计算量**：Meta Learning 的训练计算量往往非常大。如果要 update 几千次，每次训练都要一个小时，怎么可能支撑得住？所以只 update 一次，这样才快。
2. **目标本身**：训练目标就是希望训练以后得到好结果。如果能训练出一个超强的 initialization，强到**只要 update 一次参数结果就很好**，那不是很棒吗？所以 MAML 把这当作目标，希望只 update 一次之后就要很好。
3. **测试时可以多 update 几次**：训练 MAML 时假设只 update 一次参数，但**测试时可以 update 很多次**。训练时期待这个 initialization update 一次以后结果就很好；如果实际只 update 一次结果不好，没关系，在 testing task 上多 update 几次，得到比较好的结果。
4. **Few-shot 资料少**：如果是 few-shot learning 的 task，data 很少；data 很少时 update 很多次不是很容易 **overfitting** 吗？所以把 update 次数限制在只 update 一次。

总之，**MAML 训练时通常假设只 update 一次参数**。

![只 update 一次的理由：计算快、目标是一步就好、few-shot 资料少时多次更新容易 overfitting](slides/p5_09_one_step_reasons.webp)

---

## Part 6/9：正弦回归 toy example 与 benchmark 结果（第 37 集）

### 6.1 Toy example 设定

- 原始 paper 里有这个实验，但这里的图来自一篇博客，老师觉得比原来 paper 讲得更清楚：
  https://towardsdatascience.com/paper-repro-deep-metalearning-using-maml-and-reptile-fd1df1cc81b0

![Toy Example：每个任务是一条正弦函数 y = a sin(x + b)](slides/p6_01_toy_example_setup.webp)

- 每一个训练任务和测试任务是什么？先假设有一个 function：

$$
y = a\sin(x+b)
$$

  其中 $a$ 是 **amplitude（振幅）**，$b$ 是 **phase（相位）**。
- 从这个 sine function 里**随机 sample 出 K 笔资料**，作为某一个任务里的训练资料；再用这些训练资料估测出一个 function，希望估测出来的 function 和原来用来 sample 的那个 sine function 越接近越好。
- 每个任务，不管是训练任务还是测试任务，要做的都是一样的事情。
- 怎么制造各式各样不同的任务？**只要 sample 不同的 $a$ 和 $b$**。用一组 $a$、$b$ 可以制造出一堆训练任务，用另外一组 $a$、$b$ 制造出一些测试任务，然后就可以跑 Meta Learning。

### 6.2 Model Pre-training 的结果：一条水平线

![Model Pre-training：训练 0、1、10 步后仍接近水平线](slides/p6_02_pretraining_flat_line.webp)

- 图中**橙色线**是测试 task 的 true function（假设只有一个测试 task）。从这个测试 task 里 sample 出几笔资料（图中蓝色三角形 Training Points），拿这些资料训练出一个 function，希望它和橙色线越接近越好。
- Model Pre-training 训练出来的 initialization 参数 $\phi$，做出来的 function 是**一条水平的线**（绿色：还没有 training 时初始参数的结果；它和红色线有点重叠，红色也是水平线）。
- 为什么是水平线？Model Pre-training 希望找出一个**在所有 training task 上表现都好**的初始参数。所有 training task 是一大堆 sine function，振幅和相位都不一样；**把一大堆不同的 sine function 叠起来，就只是一条水平线**，因为有的地方是波峰，有的地方是波谷。所以 transfer learning（pre-training）学到的就是一条水平线。
- 这条水平线可能是**很不好的初始参数**：拿它去 fine-tune，训练一个 step 得到的仍然是水平线；训练 10 个 step，也只是把水平线平移而已，结果仍然很差。

### 6.3 MAML 的结果

![MAML：0 步、1 步、10 步后逐渐逼近正弦曲线](slides/p6_03_maml_sine_fit.webp)

- MAML 在还没有做任何 training 时是**绿色线**，它和目标橙色线有一段差距。
- 从橙色线上 sample 出几个点，用绿色线作为初始值 **update 一次参数**，得到**红色线**。红色线和橙色线已经有些接近，至少知道波峰在哪里、哪里像波谷。
- 之前讲过，MAML 训练时期待在 training task 上只 update 一次就可以做好，但**在测试任务上仍然可以 update 多次**。在测试任务上多 update 一些，例如 update 到 10 步，得到的**紫色线**和橙色线更接近。
- 这个 example 显示 Model Pre-training 和 MAML 是有差别的。

### 6.4 Omniglot 与 Mini-ImageNet 结果

![Omniglot & Mini-ImageNet 准确率表](slides/p6_04_omniglot_miniimagenet_table.webp)

- MAML 原始 paper 也把这个技术用在 Omniglot 和 Mini-ImageNet 上。
- Omniglot 前面介绍过：要决定 few-shot 分类任务有几个 way（几个类别），可以做 5 个类别，也可以做 20 个类别；每个类别可以做 1-shot 或 5-shot。
- 表中把 MAML 和其他 Meta Learning 类方法比较，**MAML 的表现是最好的**。

**Omniglot（Lake et al., 2011）**

| 方法 | 5-way 1-shot | 5-way 5-shot | 20-way 1-shot | 20-way 5-shot |
|---|---|---|---|---|
| MANN, no conv (Santoro et al., 2016) | 82.8% | 94.9% | – | – |
| **MAML, no conv (ours)** | **89.7 ± 1.1%** | **97.5 ± 0.6%** | – | – |
| Siamese nets (Koch, 2015) | 97.3% | 98.4% | 88.2% | 97.0% |
| matching nets (Vinyals et al., 2016) | 98.1% | 98.9% | 93.8% | 98.5% |
| neural statistician (Edwards & Storkey, 2017) | 98.1% | 99.5% | 93.2% | 98.1% |
| memory mod. (Kaiser et al., 2017) | 98.4% | 99.6% | 95.0% | 98.6% |
| **MAML (ours)** | **98.7 ± 0.4%** | **99.9 ± 0.1%** | **95.8 ± 0.3%** | **98.9 ± 0.2%** |

- **Mini-ImageNet** 的设定和 Omniglot 很像：从 ImageNet 里挑一些 class 当 training class，再挑一些当 validation class，再挑一些当 testing class；其他设定和 Omniglot 一样，每个 class sample 出一些 image。
- 这里做的是 **5-way classification**：few-shot task 有 5 个 class，每个 class 有 1 张或 5 张图片，图片来自 ImageNet，所以叫 Mini-ImageNet。

**Mini-ImageNet（Ravi & Larochelle, 2017），5-way Accuracy**

| 方法 | 1-shot | 5-shot |
|---|---|---|
| fine-tuning baseline | 28.86 ± 0.54% | 49.79 ± 0.79% |
| nearest neighbor baseline | 41.08 ± 0.70% | 51.04 ± 0.65% |
| matching nets (Vinyals et al., 2016) | 43.56 ± 0.84% | 55.31 ± 0.73% |
| meta-learner LSTM (Ravi & Larochelle, 2017) | 43.44 ± 0.77% | 60.60 ± 0.71% |
| **MAML, first order approx. (ours)** | **48.07 ± 1.75%** | **63.15 ± 0.91%** |
| **MAML (ours)** | **48.70 ± 1.84%** | **63.11 ± 0.92%** |

- MAML 在 Mini-ImageNet 上的表现也是最好的。
- MAML 有两个变形：一个是 **first order approximation**，另一个是**没有 approximation**。两者表现**其实都差不多**。
- first order approximation 是什么意思？下一集讲。
- Paper：https://arxiv.org/abs/1703.03400

---

## Part 7/9：MAML 的梯度推导与一阶近似（第 38 集）

![Warning of Math：老师说明这段推导是在飞机上、乱流中做的，可能有符号错误](slides/p7_01_warning_of_math.webp)

- 接下来会用到一些数学，不想听的人可以休息一下。
- 老师说自己今天早上刚从美国回到台湾，这一段是**在飞机上、乱流中做的**，所以一定有很多错误，**大家可以找找看能不能找到错误的符号**。

### 7.1 要算的 gradient

- MAML 的训练过程用 gradient descent：用 $\phi$ 对大 $L$ 算 gradient。
- 大 $L$ 是所有手上 task 的小 $l$ 之和，每个小 $l$ 用 $\hat{\theta}$ 算出来；$\hat{\theta}$ 是把 $\phi$ 做一次 update 以后得到的 model 参数：

$$
\phi \leftarrow \phi - \eta \nabla_{\phi} L(\phi),\qquad
L(\phi)=\sum_{n=1}^{N} l^n(\hat{\theta}^n),\qquad
\hat{\theta}=\phi-\epsilon\nabla_{\phi} l(\phi)
$$

- 把 $L$ 用对小 $l$ 的求和替代；gradient 本来放在求和外面，可以拿到求和里面：

$$
\nabla_{\phi} L(\phi)=\nabla_{\phi}\sum_{n=1}^{N} l^n(\hat{\theta}^n)=\sum_{n=1}^{N}\nabla_{\phi} l^n(\hat{\theta}^n)
$$

- 所以接下来只要计算 $\phi$ 对某一个 task 的 loss 的 gradient，而这个 loss 是用 $\hat{\theta}$ 算出来的。

![梯度可以移到求和里面](slides/p7_02_gradient_components.webp)

### 7.2 gradient 的每一个分量

- gradient 的每一个 dimension 代表**某一个参数对 loss function 的偏微分**。
- $\phi$ 对小 $l$ 做 gradient 得到一个 vector。$\phi$ 是 neural network 的初始参数，就是一大堆 weight 和 bias 的值，拿出来拼成一个 vector。vector 的第一维是第一个参数对 loss 的偏微分，第二维是第二个参数对 loss 的偏微分，一直到第 $i$ 个参数对 loss 的偏微分。
- 拿其中一项来算；会算一项，也就会算其他项。

### 7.3 链式法则

- 要算 $\phi_i$ 对 $l(\hat{\theta})$ 的偏微分。偏微分的意思是：**如果 $\phi_i$ 做一下小小的变化，$l(\hat{\theta})$ 会产生什么样的变化**。
- $\phi_i$ 是训练时的初始参数，它会影响最终训练出来的结果 $\hat{\theta}$；最终训练出来的 model 会影响最终算出来的 loss $l$。所以 **$\phi_i$ 是透过 $\hat{\theta}$ 里的每一个参数去影响最终的 loss**。
- 根据链式法则，把每一条路径上的偏微分全部加起来：对 $\hat{\theta}$ 里所有参数求和，把 $\hat{\theta}$ 的第 $j$ 个参数对 $l(\hat{\theta})$ 做偏微分，再乘上 $\phi_i$ 对 $\hat{\theta}_j$ 的偏微分：

$$
\frac{\partial l(\hat{\theta})}{\partial \phi_i}
=\sum_{j}\frac{\partial l(\hat{\theta})}{\partial \hat{\theta}_j}\frac{\partial \hat{\theta}_j}{\partial \phi_i}
$$

![链式法则：φ_i 通过 θ̂ 的每个参数影响 loss](slides/p7_03_chain_rule.webp)

### 7.4 计算 $\partial \hat{\theta}_j/\partial \phi_i$

- 前面一项 $\partial l(\hat{\theta})/\partial \hat{\theta}_j$ 没有问题，它取决于 $l$ 长什么样子（例如是 cross entropy 还是 regression），也取决于 testing 资料——根据训练任务里的测试资料和这些训练任务的 loss function 就能算出来。
- 真正需要算的是 $\phi$ 的第 $i$ 个参数对 $\hat{\theta}$ 的第 $j$ 个参数的微分，可以**分成两个 case**。
- $\hat{\theta}$、$\phi$ 和 gradient 都是向量，向量减向量得到向量。取第 $j$ 维来看：

$$
\hat{\theta}_j=\phi_j-\epsilon\frac{\partial l(\phi)}{\partial \phi_j}
$$

- 这里的 $\epsilon$ 也是一个 learning rate。**MAML 里有两个 learning rate**：一个是每个 task 训练时自己的 learning rate $\epsilon$，另一个是训练初始化参数的 learning rate $\eta$；两者**不需要一样**，也没有理由一样，而且都需要调。

![θ̂ 依赖 φ：按第 j 维写出更新式](slides/p7_04_theta_hat_dependency.webp)

- **Case $i\neq j$**：拿 $\phi_i$ 对上式做偏微分，第一项 $\phi_j$ 直接消失（$\phi_j$ 和 $\phi_i$ 没有关系），只剩后面一项：

$$
i\neq j:\quad
\frac{\partial \hat{\theta}_j}{\partial \phi_i}
=-\epsilon\frac{\partial l(\phi)}{\partial \phi_i\,\partial \phi_j}
$$

- **Case $i=j$**：前面多了一项 1，因为 $\partial \phi_j/\partial \phi_i = 1$：

$$
i=j:\quad
\frac{\partial \hat{\theta}_j}{\partial \phi_i}
=1-\epsilon\frac{\partial l(\phi)}{\partial \phi_i\,\partial \phi_i}
$$

- 把这些全部代进去，就可以把微分算出来。但这样**显然还要做二次微分，很花时间**。

![两个 case：i ≠ j 与 i = j](slides/p7_05_inner_gradient_cases.webp)

### 7.5 First-Order Approximation

- MAML 原始 paper 提出一个想法：**可不可以不算二次微分，假装没看到那个二次微分的项**。
- 如果没看到二次微分项，式子变得非常简单：
  - $i\neq j$ 时，这一项就是 **0**；
  - $i=j$ 时，这一项就是 **1**。

![忽略二次微分项：i ≠ j 近似为 0，i = j 近似为 1](slides/p7_06_first_order_drop.webp)

- 这样在对所有 $j$ 求和时，**只需要考虑 $i=j$ 那一项**，因为 $i\neq j$ 时红框里那一项（假装）是 0。于是得到近似式：

$$
\frac{\partial l(\hat{\theta})}{\partial \phi_i}
=\sum_{j}\frac{\partial l(\hat{\theta})}{\partial \hat{\theta}_j}\frac{\partial \hat{\theta}_j}{\partial \phi_i}
\approx
\frac{\partial l(\hat{\theta})}{\partial \hat{\theta}_i}
$$

- paper 里只轻描淡写地提了一句用了 first order approximation，刚才解释了这句话的意思；老师说这是根据后人的推测，其实就是这个意思。paper 原文：*…using a first-order approximation, which we discuss in Section 5.2.*

![First-order approximation 与 paper 原文](slides/p7_07_first_order_approx.webp)

- 每一项都可以做近似：本来算 $\phi$ 对 $l(\hat{\theta})$ 的偏微分，现在可以改成 $\hat{\theta}$ 对 $l(\hat{\theta})$ 的偏微分，也就是把式子里的 $\phi$ 用 $\hat{\theta}$ 取代：

$$
\nabla_{\phi} l(\hat{\theta})
=
\begin{bmatrix}
\partial l(\hat{\theta})/\partial \phi_1\\
\partial l(\hat{\theta})/\partial \phi_2\\
\vdots\\
\partial l(\hat{\theta})/\partial \phi_i\\
\vdots
\end{bmatrix}
\approx
\begin{bmatrix}
\partial l(\hat{\theta})/\partial \hat{\theta}_1\\
\partial l(\hat{\theta})/\partial \hat{\theta}_2\\
\vdots\\
\partial l(\hat{\theta})/\partial \hat{\theta}_i\\
\vdots
\end{bmatrix}
=
\nabla_{\hat{\theta}} l(\hat{\theta})
$$

- 实际运算时，不是拿 $\phi$ 对 $l(\hat{\theta})$ 做偏微分（这项运算有点麻烦），而是**拿 $\hat{\theta}$ 去对 $l(\hat{\theta})$ 直接做偏微分，简单很多**。
- 老师说如果没听懂也算了，下一集讲 MAML 实际上怎么 implement。

---

## Part 8/9：MAML 的实际实现与翻译应用（第 39 集）

### 8.1 MAML 实际上怎么 implement

- 实际上很简单。$\phi$ 也有一个初始值，叫做 $\phi^0$，接下来要训练这个 $\phi^0$。
- **每一个任务就是一笔训练资料**。一般训练时会选 mini-batch，MAML 也可以 sample 一个 batch 的训练 task（task batch）来 update 参数。这里假设做 **stochastic gradient descent**，一次只 sample 一个 training task。
- sample 一个 task，假设是 task $m$。用它做训练：MAML 只 update 一次参数，初始参数 $\phi^0$ update 一次后变成 $\hat{\theta}^m$。
- 然后再计算一次 $\hat{\theta}^m$ 对它的 loss function 的偏微分：**虽然只要 update 一次参数就可以得到最终的 model，但现在故意 update 两次参数**。
- **第二次 update 得到的参数用来更新 $\phi^0$**：$\phi^0$ 变成 $\phi^1$ 的移动方向，和第二次 gradient 算出来的方向一样；大小可能不一样，因为 learning rate 不太一样，但方向一样。
- 再 sample 一个 task，假设是 task $n$：从 $\phi^1$ update 一次参数得到 $\hat{\theta}^n$，再 update 第二次参数，把第二次算出的方向拿去 update $\phi^1$，变成 $\phi^2$。
- 实际的 MAML 可以这样 implement。

![MAML – Real Implementation：φ^0 在 task m 上走到 θ̂^m，再沿第二步方向移动到 φ^1；再在 task n 上重复](slides/p8_01_maml_trajectory.webp)

### 8.2 实作上与 Model Pre-training 的不同

- 之前从精神上讲了 MAML 和 Model Pre-training 的不同，这里讲实作上的不同。
- 用 Model Pre-training 的方法 update 初始参数：从 $\phi^0$ 出发，拿出 task $m$，计算 $\phi^0$ 对 task $m$ 的偏微分，往这个方向走一下得到 $\phi^1$；再 sample 另外一个 task，顺着 $\phi^1$ 对另一个 task 的 gradient 再走一下。
- 所以：**Model Pre-training 看的是现在的 $\phi$ 在每个 task 上算出来的 gradient 是怎样，就往那个方向走；MAML 是先走一步（task 内更新），拿第二步的 gradient 来 update 初始化参数**。

![MAML 与 Model Pre-training 的参数轨迹对比](slides/p8_02_maml_vs_pretraining_trajectory.webp)

（老师问大家有没有问题，没有就继续。）

### 8.3 应用：机器翻译 MetaNMT

- 之前讲 MAML 时都用在一些好像不太实际的 task 上。MAML 能不能用在实际 task 上？老师在文献上找到一些例子，虽然不多。这里的例子是把 MAML 用在 **translation（机器自动翻译）** 上。
- 训练资料有 **18 个训练任务**，就是 **18 种不同的语言翻译成英文**：例如中文翻译成英文是一个任务，德文翻译成英文是一个任务。
- 另外准备了 **2 个 validation 任务**：两种不同的语言翻译成英文；当然还要准备一些测试任务。
- 实验结果：
  - **Romanian（Ro）在 validation 任务里**，所以罗马尼亚语翻译成英文算是 validation 任务的结果；
  - **Finnish（Fi）在 test set 里**，不在训练资料也不在 validation 资料里，所以芬兰语是测试任务上的结果。
- 横轴代表每个 task 用的训练资料量（0、4K、16K、40K、160K）；训练资料量越多，结果当然越好。纵轴是 BLEU。
- 图中上面那条线 **MetaNMT** 是用 MAML 跑出来的结果，下面那条线 **MultiNMT** 是做 Model Pre-training 的结果。
- **所有情况下 MAML 的 performance 都比 Model Pre-training 好**；**尤其当资料少的时候，Meta Learning 特别能显示出它比 pre-training 更好**。

![Translation：Ro-En 与 Fi-En 的 MetaNMT 与 MultiNMT BLEU 曲线](slides/p8_03_translation_meta_nmt.webp)

| 任务 | 方法 | 0 | 4K | 16K | 40K | 160K |
|---|---|---|---|---|---|---|
| Ro-En（validation） | MetaNMT | 16.13 | 18.53 | 19.84 | 21.33 | 23.95 |
| Ro-En（validation） | MultiNMT | 11.55 | 16.61 | 18.06 | 20.70 | 23.16 |
| Fi-En（testing） | MetaNMT | 7.89 | 8.58 | 9.14 | 10.17 | 11.78 |
| Fi-En（testing） | MultiNMT | 5.41 | 7.28 | 7.79 | 9.41 | 11.32 |

- 论文：https://arxiv.org/abs/1808.08437

---

## Part 9/9：Reptile 与更进一步的 Meta Learning（第 40 集）

### 9.1 Reptile 的想法

![Reptile：从 φ^0 出发，在 task m 上训练多次得到 θ̂^m，再把 φ 往 θ̂^m 方向移动](slides/p9_01_reptile_intro.webp)

- 第二个方法是 **Reptile**，它非常简单，**比 MAML 更简单**。
- $\phi^0$ 是初始参数的初始值。先 sample 一个 task，第 $m$ 个 task，用 $\phi$ 来训练第 $m$ 个 task。**没有限制只能 update 一次参数，可以 update 很多次**，最后找出 $\hat{\theta}^m$。
- 接下来看 $\phi$ 和 $\hat{\theta}^m$ 之间的差距，$\phi$ 要挪动到 $\hat{\theta}^m$ 走哪一个方向，就**往那个方向走过去**，得到 $\phi^1$。
- 得到 $\phi^1$ 后，再 sample 一个 task，这里是 task $n$；把 $\phi^1$ 当作初始参数去训练 task $n$，训练很多步，得到 $\hat{\theta}^n$；再看 $\phi^1$ 和 $\hat{\theta}^n$ 之间的差距，往那个方向走，得到 $\phi^2$。
- 这就是 Reptile，感觉非常简单。可以写成：

$$
\phi \leftarrow \phi + \epsilon\,(\hat{\theta}-\phi)
$$

### 9.2 Reptile 和 pre-training 很像？论文里的愚人节玩笑

![Reptile 论文原文：isn't this the same as training on the expected loss … checking if the date is April 1st](slides/p9_03_reptile_april_fools_quote.webp)

- 同学可能觉得这和 Model Pre-training 也蛮像的：Model Pre-training 要找一个让每一个 task 都最好的初始化参数，没有考虑训练以后会不会好。
- Reptile 作者自己也知道这件事，所以在 paper 里加了这句话：

> You might be thinking “isn't this the same as training on the expected loss $\mathbb{E}_{\tau}\left[L_{\tau}\right]$?” and then checking if the date is April 1st. Indeed, if the partial minimization consists of a single gradient step, then this algorithm corresponds to minimizing the expected loss:

- 意思是：「你可能在想，这不是跟在期望 loss 上训练（pre-training）一样吗？」后面还加了一句很有趣的话：「然后检查一下今天是不是 4 月 1 号」。
- 有趣的是：**第一个放到 arXiv 的版本有这句，后来的版本把这句拿掉了**（幻灯片下方注明 this sentence is removed in later versions）。老师猜，第一个版本是在 3 月底放上去的，希望读者看到文章时是 4 月 1 号，所以这句话非常应景。老师确认论文里真的有这样写。

### 9.3 Reptile、Pre-training 与 MAML 的方向比较

![Pre-train: g1；MAML: g2 (simplified)；Reptile: g1 + g2](slides/p9_03_reptile_vs_maml.webp)

- 假设初始化参数 $\phi$ 在某一个 task 上训练：第一次 update 走的方向是 $g_1$，第二次 update 走的方向是 $g_2$。
- **Pre-training**：参数 update 的方向是 $g_1$。
- **MAML**（做了 first order approximation、简化过的 MAML）：走的方向是 $g_2$。
- **Reptile**：走的方向是 $g_1+g_2$。
- 所以 **Reptile 有点像是把 pre-training 和 MAML 的方向加起来**；而且 Reptile **没有限制只能走两步**，如果走更多步，也许可以考虑到原来 pre-training 和 MAML 都没办法考虑到的东西。

### 9.4 Omniglot 上的实验结果

![Reptile 在 Omniglot 上的曲线：Pre-train 明显较差](slides/p9_04_reptile_pretrain_curve.webp)

- 纵轴是 Accuracy，越高越好；横轴是 Iteration。
- 图例包括：$g_1$、$\frac12*(g_1+g_2)$、$g_1+g_2$、$g_2$、$\frac12*(g_1+g_2+g_3)$、$g_1+g_2+g_3$、$g_3$、$\frac12*(g_1+g_2+g_3+g_4)$、$g_1+g_2+g_3+g_4$、$g_4$。
- 从这个图上**很难看出 MAML 和 Reptile 的差别**，但可以很明显看到**蓝色那条线特别惨**：它一直用 $g_1$ 去 update 参数，也就是 **Model Pre-training**。
- 所以 pre-training 和 Meta Learning 比起来，performance 确实有一段差距。

### 9.5 不只学初始化：架构、activation 与更新规则

![可以学习 network architecture、activation 或 how to update](slides/p9_05_learn_architecture_update.webp)

- 刚才讲的 MAML 或 Reptile，都只帮我们找出了 **network 的初始参数**。能不能找更多？
- 其实可以，有一整个系列的方法试着去找：
  - **network 的 architecture**：训练一个 network，它输出另外一个 network 的 architecture；
  - **network 的 activation function**；
  - **如何 update 参数的规则**：怎么调整 learning rate 的规则，例如可以自动输出 Adam 之类的 optimizer。
- 如果用 network 来生成 network，显然**没有办法微分**，所以这时必须用 **Reinforcement Learning 或遗传算法**来训练那个生成 network 的 network。
- 相关内容老师在过去的课堂上讲过，把录影留作参考；一些之前没有讲过的新东西，下周上课再讲。

### 9.6 乌龟背上的乌龟：初始化的初始化

![Turtles all the way down](slides/p9_06_turtles_all_the_way_down.webp)

- 老师觉得这些 Meta Learning 方法都有一个**本质上的问题**：例如 MAML 帮我们学习了初始化参数，**但它本身也需要初始化参数**。所以需要找「初始化参数的初始化参数」。
- 这就像有人问世界从哪里来，印度神话说世界在乌龟的背上；乌龟在什么东西的背上？在更大的乌龟的背上；更大的乌龟又在更大的乌龟的背上，无穷无尽，永远没有止境。
- 所以从 learning 变成 learn to learn，未来还要 learn to learn to learn。

### 9.7 Crazy Idea：不用 gradient descent 的学习算法

![Crazy Idea：Learning Algorithm F 是一个 network，甚至把训练和测试都包进去](slides/p9_07_crazy_idea.webp)

- 刚才讲的方法，算法基本上都还是 gradient descent。**能不能做比 gradient descent 更厉害的做法？**
- 能不能让 **learning algorithm 就是一个 network**，不管它做的是不是 gradient descent：把一堆训练资料丢到 network 里，它直接给出要训练的 model 的参数。是不是 gradient descent 训练出来的不重要，**设计了一个 network 架构，这个架构怎么设计就决定了算法长什么样**。
- 甚至可以更疯狂：得到参数以后，反正也要拿它在测试资料上测试，看看结果怎么样。**能不能训练一个更大的函数，把训练和测试这两件事情都包在里面**：它吃训练资料和测试资料，**直接输出测试资料的结果**，连训练出来的 model 长什么样子都不知道，训练和测试都顺便做好了。有没有可能做到？
- 这些留待下周讲。今天上课到这里，休息几分钟，助教来换场。

---

## 核心直觉与工程经验

1. **Meta Learning 学的是学习算法本身**。Machine Learning 找 $f$：资料 → 模型；Meta Learning 找 $F$：资料 → 学习算法。三个步骤（定义集合、定义好坏、找最好的）完全对应，只是把 function 换成 learning algorithm。
2. **和 Life Long Learning 的区别**：Life Long Learning 用同一个模型学会很多技能；Meta Learning 每个任务仍有自己的模型，目标是让新任务的模型训练得更快更好。
3. **学习算法里有很多人为设计的红色方块**：网络架构、初始化、更新规则（learning rate、optimizer）。Meta Learning 可以让机器学其中一部分。MAML 和 Reptile 只学初始化参数。
4. **评估一个学习算法要看它在多个任务上训练后的测试表现**：$L(F)=\sum_n l^n$。一个任务不够，因为算法可能只擅长某一个任务。
5. **任务的划分**：训练任务、验证任务、测试任务；每个任务内部又有训练资料和测试资料。为避免混淆，few-shot 文献把任务内训练资料叫 Support Set，测试资料叫 Query Set。
6. **Few-shot 是 Meta Learning 的常见实验场景**，因为评估一个学习算法必须完整跑一遍训练流程，任务资料少才能快速完成。
7. **MAML 的核心：$L(\phi)=\sum_n l^n(\hat{\theta}^n)$**，评估的是初始化参数**训练之后**的表现，而不是它本身的表现。Model Pre-training 用 $L(\phi)=\sum_n l^n(\phi)$，找的是现在就好的参数，可能训练后卡在 local minimum。
8. **MAML 要求所有任务的模型结构相同**，因为所有任务共用同一个初始化 $\phi$；但不同任务的 loss 定义不同在原理上也可以。
9. **训练时一步，测试时可以多步**：MAML 训练时通常只做一次 task 内更新，原因是计算量、目标是一步就好、few-shot 下多次更新容易 overfitting；测试任务上可以多更新几次提升效果。
10. **两个 learning rate**：task 内更新的 $\epsilon$ 和 meta 更新的 $\eta$ 不需要相同，都需要调。
11. **一阶近似**：忽略 $\partial\hat{\theta}_j/\partial\phi_i$ 中的二阶导数项后，$\nabla_{\phi}l(\hat{\theta})\approx\nabla_{\hat{\theta}}l(\hat{\theta})$，实现上只要在更新后的参数处做一次普通反向传播。Mini-ImageNet 上 first-order 与完整 MAML 表现差不多。
12. **实现直觉**：MAML 在一个任务上走两步，用第二步的方向更新初始化；Pre-training 直接用当前参数在任务上的 gradient。
13. **Reptile 更简单**：在任务上训练多步得到 $\hat{\theta}$，然后把 $\phi$ 往 $\hat{\theta}$ 方向挪。两步情形下，方向约为 $g_1+g_2$，介于 pre-training 的 $g_1$ 和简化 MAML 的 $g_2$ 之间；它可以走更多步。
14. **正弦回归的直觉**：pre-training 把许多相位不同的正弦平均成水平线，水平线再怎么 fine-tune 也只是平移；MAML 学到的初始化本身不像目标，但一步更新后就能出现波峰波谷。
15. **资料越少，Meta Learning 相对 pre-training 的优势越明显**（翻译实验中低资源端差距最大）。
16. **Meta Learning 还能学架构、activation、更新规则**，但用 network 生成 network 时不可微，需要 RL 或遗传算法；也存在「初始化的初始化」这种无穷递归问题。

---

## 公式与数字核对 / 口播勘误

1. **MAML 论文会议**：老师口播说「ICML 2017」，幻灯片引用为 *Chelsea Finn, Pieter Abbeel, and Sergey Levine, “Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks”, ICML, 2017*，一致。
2. **Reptile 论文**：幻灯片为 *Alex Nichol, Joshua Achiam, John Schulman, “On First-Order Meta-Learning Algorithms”, arXiv, 2018*。
3. **Omniglot**：**1623 个字符，每个字符 20 个范例**；常见划分是取 **1200 个字符做训练**，其余做测试。
4. **N-way K-shot**：N 是类别数，K 是每类训练样本数。20-way 1-shot 即 20 类、每类 1 张训练图。
5. **损失记号**：任务内损失用小写 $l^n$，所有任务之和用大写 $L$。$l^n$ 是在该任务 testing set（query set）上计算的。
6. **MAML 与 pre-training**：$L(\phi)=\sum_n l^n(\hat{\theta}^n)$ 对比 $L(\phi)=\sum_n l^n(\phi)$。
7. **一步更新**：$\hat{\theta}=\phi-\epsilon\nabla_{\phi}l(\phi)$；meta 更新 $\phi\leftarrow\phi-\eta\nabla_{\phi}L(\phi)$。
8. **链式法则**：$\dfrac{\partial l(\hat{\theta})}{\partial\phi_i}=\sum_j\dfrac{\partial l(\hat{\theta})}{\partial\hat{\theta}_j}\dfrac{\partial\hat{\theta}_j}{\partial\phi_i}$。
9. **二阶项**：$i\neq j$ 时 $\partial\hat{\theta}_j/\partial\phi_i=-\epsilon\,\partial^2 l(\phi)/\partial\phi_i\partial\phi_j$；$i=j$ 时为 $1-\epsilon\,\partial^2 l(\phi)/\partial\phi_i^2$。幻灯片写成分母 $\partial\phi_i\partial\phi_j$ 的形式，含义是二阶偏导。一阶近似后分别为 0 和 1，得到 $\nabla_{\phi}l(\hat{\theta})\approx\nabla_{\hat{\theta}}l(\hat{\theta})$。
10. **老师自己提示推导可能有符号错误**（在飞机乱流中制作）。正文按幻灯片内容整理；理解时以「忽略二阶项后 meta gradient 等于更新后参数处的普通 gradient」为准。
11. **正弦例子的步数**：口播转写在「update 多一点」处不够清楚，但图例明确标出 After 0 Steps、After 1 Steps、After 10 Steps，正文按图例写 10 步。
12. **翻译实验数字**（BLEU）：
    - Ro-En MetaNMT：16.13、18.53、19.84、21.33、23.95；MultiNMT：11.55、16.61、18.06、20.70、23.16。
    - Fi-En MetaNMT：7.89、8.58、9.14、10.17、11.78；MultiNMT：5.41、7.28、7.79、9.41、11.32。
    - 横轴资料量：0、4K、16K、40K、160K。Ro 属 validation，Fi 属 testing。
13. **benchmark 表**：Omniglot 5-way 1-shot MAML 98.7 ± 0.4%，5-way 5-shot 99.9 ± 0.1%，20-way 1-shot 95.8 ± 0.3%，20-way 5-shot 98.9 ± 0.2%；Mini-ImageNet 5-way 1-shot MAML 48.70 ± 1.84%，first order 48.07 ± 1.75%；5-shot MAML 63.11 ± 0.92%，first order 63.15 ± 0.91%。注意 5-shot 时 first order 略高于完整 MAML，老师的说法是「差不多」。
14. **Reptile 引文**：幻灯片原文为 “isn't this the same as training on the expected loss … checking if the date is April 1st”，并注明 later versions 删除了这句。口播中「愚人节」的解释是老师的推测。
15. **Reptile 方向**：Pre-train 为 $g_1$，简化 MAML 为 $g_2$，Reptile 为 $g_1+g_2$（两步情形）。
16. **语音转写中的常见误识别**：ma learning / me learning = Meta Learning；liphone / lifeon = Life Long Learning；memo / NAML / NN / meow = MAML；reile / rapile / retail = Reptile；fu learning / fu shot = few-shot；supose = support；pery / query；on尼 = Omniglot；规定 descent / 规点 = gradient descent；塞拉 / 谢达 / chead = $\theta$；fin / 翻 / 欢 = $\phi$。正文已按语义还原。
