# 李宏毅 ML Next Step · 专题 04：Explainable ML（可解释机器学习，1/8–8/8）

> 课程：李宏毅《机器学习》系列 · ML Next Step 播放列表第 17–24 集，共 8 讲，总时长约 72 分钟。
> 本文是「可替代看视频」的学习文档：按 Part 1/8 → Part 8/8 的顺序完整整理老师的讲解、公式、例子、课堂互动与问答，并把课堂上的关键 PPT 截图嵌在对应讲解下面。
> 视频源分辨率为 640×480（4:3），截图按要求等比放大到高度 1080 后左右居中补对称黑边，得到完整的 1920×1080 画面，没有裁切。

| Part | 播放列表集数 | 视频 | 时长 | 主题 |
|---|---|---|---|---|
| Part 1/8 | 17 | [Explainable ML (1/8)](https://www.youtube.com/watch?v=lnjrn3bF9lA) | 13:51 | 什么是可解释机器学习、为什么需要它、老师的个人观点、可解释与强大之间的取舍 |
| Part 2/8 | 18 | [Explainable ML (2/8)](https://www.youtube.com/watch?v=pNpk6DPYUh8) | 14:08 | Local Explanation：遮挡法、Saliency Map、梯度饱和、对解释的攻击 |
| Part 3/8 | 19 | [Explainable ML (3/8)](https://www.youtube.com/watch?v=K6TpPWLc52c) | 06:07 | 案例研究：宝可梦 vs 数码宝贝（Saliency Map 发现模型在看背景） |
| Part 4/8 | 20 | [Explainable ML (4/8)](https://www.youtube.com/watch?v=yORbWn7UsBs) | 07:15 | Global Explanation：Activation Maximization 与正则化 |
| Part 5/8 | 21 | [Explainable ML (5/8)](https://www.youtube.com/watch?v=1xnhQbAV1m0) | 08:12 | 用生成器（Generator）做正则化，以及课堂问答 |
| Part 6/8 | 22 | [Explainable ML (6/8)](https://www.youtube.com/watch?v=K1mWgthGS-A) | 07:27 | 用一个模型解释另一个模型、LIME 的基本概念 |
| Part 7/8 | 23 | [Explainable ML (7/8)](https://www.youtube.com/watch?v=OjqIVSwly4k) | 08:03 | LIME 用于图像：segment、0/1 向量、权重解读、实验袍与和服的例子 |
| Part 8/8 | 24 | [Explainable ML (8/8)](https://www.youtube.com/watch?v=gotiBlOu18I) | 07:16 | 用 Decision Tree 模仿黑盒子、Tree Regularization |

**全课主线**：机器不只给出答案，还要说出**理由**。解释分两大类：**Local Explanation**（为什么这张图被判成猫）和 **Global Explanation**（在机器心里，一只典型的猫长什么样）。方法上有三条路线：① 扰动输入看输出变化（遮挡、Saliency Map）；② 直接生成「机器心中的理想样本」（Activation Maximization、Generator）；③ 用可解释模型模仿黑盒子（LIME、Decision Tree）。每一条路线都有需要调的参数，参数不同，解释结果也会不同。

---

## Part 1/8：什么是 Explainable ML，为什么需要它

### 1.1 开场：机器不只是「知道」，还要告诉我们「为什么知道」

![Explainable Machine Learning 课程标题页](slides/p1_01_title.webp)

老师开场说，今天要讲的是 **Explainable Machine Learning（可解释机器学习）**。我们期待做到的事情是：**机器不只是「知道」，还要告诉我们它「为什么知道」**。

大家在之前的课程里已经做过 **classification（分类）** 任务，知道怎么训练一个 classifier。给机器一张图片，它能告诉你图片里有什么，比如「这张图片里有一只猫」。但是今天我们**不只要机器告诉我们图片里有一只猫，还要它告诉我们：它判断图片里有一只猫的理由**。这就是 Explainable ML：**它不只给出答案，还要提供解释**。

![分类器输出 This is a cat，并给出 Because 的理由](slides/p1_03_because_reason.webp)

![Local Explanation 问 Why do you think this image is a cat，Global Explanation 问 What do you think a cat looks like](slides/p1_04_local_global_explanation.webp)

PPT 上：一张猫的图片输入 Classifier，机器回答 “This is a “cat”.”，Explainable ML 进一步要求机器补上一句 **“Because …”**。

### 1.2 解释的两大类：Local Explanation 与 Global Explanation

解释（explanation）分成两大类：

- **Local Explanation（局部解释）**：已经给机器一张图片，要它告诉我们**为什么它觉得这张图片里有一只猫**。对应的问题是：**“Why do you think *this image* is a cat?”**
- **Global Explanation（全局解释）**：机器**不是针对某一张图片**来解释，而是要告诉我们：**在它的心里，一只猫长得是什么样**。对应的问题是：**“What do you think a “cat” looks like?”**

### 1.3 为什么需要 Explainable ML：公平、法律与合规

![Why we need Explainable ML：履历判读、假释判断、金融决策理由与模型诊断](slides/p1_06_why_need_explainable_ml_full.webp)

老师举了几个现实场景：

1. **用机器协助判读履历**。现在很多公司想用机器协助筛选履历，我们期待机器是**公平**的。怎么让人类知道机器是不是公平的？也许需要机器在判读履历的同时，告诉我们**它筛选履历的理由**。这样我们就能知道：机器到底是**真的根据一个人的能力**来决定要不要录取，**还是只看他的性别**就决定要不要录取。PPT：**「能力？還是性別？」**
2. **法律应用：判断罪犯是否可以假释**。我们需要知道机器到底是**真的有具体的事证**来判断一个罪犯是否可以假释，**还是看他的肤色**就判断他能不能假释。PPT：**「具體事證？還是膚色？」**
3. **金融决策需要附上理由**。有些决策，尤其是金融相关的决策，**依照法律的规定，需要附上决策的理由**。例如银行要拒绝给某人贷款，不能只说「我不想给你贷款」，而需要附上拒绝贷款的理由。假设未来银行判断是否贷款都使用我们训练的模型，那么就需要这个模型**具有提供理由的能力**。

### 1.4 模型诊断：正确率高不代表学到了东西

有了 Explainable ML，我们就可以做**模型的诊断（model diagnosis）**，知道机器到底学到了些什么。

有同学可能会问：**为什么不能只看正确率，就知道机器学到了什么？难道正确率高，不就代表学到很多东西、是一个很强的模型吗？** 老师回答：**不一定**。第一堂课讲过「**汉斯的故事**」（聪明汉斯，Clever Hans：一匹马看起来会算术，其实只是在观察人的反应）：**一个机器学习模型很有可能正确率很高，但实际上什么都没有学到。**

如果我们能做模型诊断，未来也许就能更进一步，**根据诊断的结果，指出如何继续改进机器学习模型的方向**。

![xkcd 机器学习漫画：把数据倒进一大堆线性代数里，答案错了就搅拌一下](slides/p1_07_ml_comics_stir_pile.webp)

老师展示了一张很多人可能都看过的漫画（xkcd）：

- 左边的人问：**“THIS IS YOUR MACHINE LEARNING SYSTEM?”**（这就是你的机器学习系统？）
- 右边的人站在一大堆数学、一大堆数据上回答：**“YUP! YOU POUR THE DATA INTO THIS BIG PILE OF LINEAR ALGEBRA, THEN COLLECT THE ANSWERS ON THE OTHER SIDE.”**（对啊，你把数据倒进这一大堆线性代数里，然后在另一边收集答案。）
- 左边的人问：**“WHAT IF THE ANSWERS ARE WRONG?”**（如果答案是错的怎么办？）
- 右边的人回答：**“JUST STIR THE PILE UNTIL THEY START LOOKING RIGHT.”**（就把这堆东西搅拌一下，直到答案看起来对了为止。）

老师问同学：如果答案错了怎么办？大家已经做过机器学习作业，答案就是**「调一波参数」**。没做过机器学习的人听了会大吃一惊：「原来你们都是这样搞的」。但其实我们今天就是这么搞的：**训练一个 model 结果不太好，就调一下参数、调一下 learning rate、调一下网络架构，看看结果会不会好一点**。

我们期待的是：如果让机器有解释的能力，它可以**自动做模型诊断**，告诉我们它哪里学得好、哪里学得不好；借由模型诊断的结果，给我们一些指示、一些 guideline，知道未来该怎么继续改进模型。PPT 左侧文字：**“We can improve ML model based on explanation.”**；漫画里加的对话框：**“I know why the answer are wrong, so I can fix it.”**，下面标注 **“With explainable ML”**。

### 1.5 老师的个人观点：解释的目标是「让人觉得舒服」

老师强调，下面是**他个人的观点**，不一定是对的，提供给大家参考。

- 有些人觉得，所谓 Explainable ML 就是要做到**完全了解**一个机器学习模型如何做判断、到底做了什么事情。
- 但在老师看来，**Explainable ML 并不等于我们完全了解了一个模型**，甚至他认为**完全了解一个模型未必是必要的**（PPT：**Goal of ML Explanation ≠ you completely know how the ML model work → Not necessary**）。
- 很多人说 deep learning 很 powerful，但不能相信它，因为它是一个**黑盒子（Black Box）**：不知道里面发生了什么，输入丢进去，不知道怎么回事答案就出来了（PPT：**Some people don't trust deep learning because they think it is a Black Box.**）。
- 但老师反问：**人类其实也是黑盒子**。路上有这么多「黑盒子」走来走去，你一点都不觉得紧张，反而觉得很安心（PPT：**Human brain is also a Black Box!**）。
- 所以老师认为：**机器学习解释的目标，其实就是「让人高兴」**。这里的「人」指的是这些机器学习技术的**被服务者**，比如你的**客户**、你的**老板**，或者**你自己**（PPT：**Make people (your customers, your boss, yourself) comfortable.**）。
- Explainable ML 是**为了人而存在的**。解释提供出来以后，让人看了觉得「嗯，很有道理，我相信这个机器学习真的学到了东西，我可以放心」。讲得更直白一点，就是**「让人觉得爽」**（PPT 蓝底：**「讓人覺得爽」**）。

### 1.6 没有唯一正确的解释：未来的解释应该是个性化的

![My Point of View 与 Personalized explanation in the future：解释的目标是让人觉得舒服、让人觉得爽，未来的解释应该因人而异](slides/p1_10_personalized_explanation.webp)

什么才是「正确的解释」？老师认为**并没有所谓「正确的解释」这种东西**，而是**针对不同的人，也许应该有不同的解释**。他相信未来的 Explainable ML 会是 **personalized（个性化的）**：针对不同的人，提供不同的解释（PPT：**Personalized explanation in the future**）。

老师讲了一个例子：政府正在大力推广 AI，不只大学，每个科系要有 AI 课，高中也要教 AI，甚至**国小（小学）也要教 AI**。他看到科技部拍的一个短片，是部长和一个 5 岁小孩对话，小孩一边玩一边和部长讲话。具体内容他几乎都忘了，但记得结尾是：小孩问部长「你觉得我们应该几岁开始学 AI？」，部长说「**越早越好，像你现在就应该开始学 AI**」。

以后要想办法教小学生学 AI。如果小学生问「什么是训练？为什么机器会学习？」，老师可能会说「因为机器跟你一样很聪明，所以它会学习」，这样对小学生也许可以；但**对大学生来说显然是不够的**。所以**面对不同的对象，应该要有不同的解释**。

### 1.7 可解释 vs 强大：线性模型、深度网络与黑盒子

![Interpretable v.s. Powerful：线性模型容易解释但不强大；深度网络难解释但更强大](slides/p1_12_deep_network_black_box.webp)

其实有一些 model **本质上就很容易被解释**，对它们不需要提出新的解释技术，因为它们一眼就能被看穿，非常单纯。

- **线性模型（linear model）** 一眼就能被看穿。线性模型里就是一组 **weight**，每一个 weight 对应一个 **feature**。根据这些 weight 的**大小**和**正负号**，就能知道某个 feature 是否重要。当然如果 feature 很多，weight 也很多，会比较难解释；但**相较于 deep learning，线性模型比较容易被了解**。
- 但是线性模型**不如 deep learning 那么好**（PPT：**But …… not very powerful.**）。
- 反过来，**deep learning 的 model 是一个黑盒子**，很难解释模型里到底发生了什么：参数太多，一层一层叠起来、互相影响，我们不知道一个深度网络里到底做了什么（PPT：**Deep network is difficult to interpret.**）。
- 有人就说：**因为 deep learning 是黑盒子，所以我们不该使用它**（PPT 蓝框：**Because deep network is a black box, we don't use it.**，旁边老师批注：**「削足適履 ☹」**）。
- 但另一方面，deep learning 相较于线性模型是**更 powerful** 的 model。老师认为，对于 deep learning 无法解释这件事，态度应该是：**想办法让 deep model 变得可以解释**。仅仅因为 deep model 是黑盒子就认为不应该用它，根本是**削足适履**（PPT：**Let's make deep network explainable.**）。

![路灯下找钥匙的笑话：可解释模型就像路灯，不应该因为有光就只在路灯下找](slides/p1_13_streetlight_joke.webp)

这让老师想到一个故事。他听 **Yann LeCun**（口播为「亚马克」，即提出 CNN 的人）的演讲时，LeCun 分享了一个大家都听过的老梗笑话：

> 有一个人在**路灯下**找他的车钥匙。旁边的人问：「你的车钥匙掉在路灯下吗？」他说：「不是，我的车钥匙掉在那个阴暗的角落。」「那为什么在路灯下找呢？」「**因为这里有光。**」

这个隐喻是：**路灯就是 interpretable model（可解释模型）**。可解释模型不是人工智能最终的首选，它不是特别 powerful 的 model。只是因为它可解释，就一直坚持用它，而不愿意用比较 powerful 的 model，**这就跟坚持在路灯下找车钥匙、明明钥匙并没有掉在那里一样**。你应该**拿着手电筒去暗处找**。

我们今天要做的事情，就是**希望一个本来没办法解释的黑盒子模型，可以被解释**，至少它能提供一些理由，让我们知道它是怎么做判断的。

### 1.8 有没有既可解释又强大的模型？Decision Tree 的局限

![决策树示例：根据是否用鳃呼吸、是否下蛋，把生物分成鱼、鸟、哺乳类](slides/p1_14_decision_tree_example.webp)

有人会问：有没有一些 model **既可以被解释，同时又非常强大**？也许 **Decision Tree（决策树）** 是一个可能的选项。在机器学习比赛中，往往最强的就是 decision tree based 的方法，比如 **Random Forest、Gradient Boosting** 等等。

- Decision Tree 很容易被解释。你可以打开一棵 decision tree，马上知道它怎么判断。例如 PPT 上是一棵**生物分类**的 decision tree：
  - 根节点：**“Does the animal breathe air?”**（这种动物用空气呼吸吗？）→ **No** → **Fish**；→ **Yes** → 下一个节点。
  - 下一个节点：**“Does the animal lay eggs?”**（这种动物会下蛋吗？）→ **Yes** → **Bird**；→ **No** → **Mammal**。
  - 所以机器把某个生物分类成鸟，是因为：它**可以在空气中呼吸**，而且**会下蛋**。
- 那是不是应该改用 decision tree，这堂课就是在浪费时间？老师说：**事实上并不完全是这样**。
  - **Decision Tree 也可以很难被解释。** 刚才的例子让你觉得它容易解释，是因为那棵树很简单。如果要解决很困难的问题，一棵树可能非常复杂，你完全看不懂它在做什么。
  - 网络上有人发问：「我有一棵这么复杂的 decision tree，有没有人可以告诉我有什么方法可以让它变得比较 interpretable 呢？」**半年都没有人回他。**

![一棵非常大的决策树，以及森林：实际使用的往往是一片森林](slides/p1_15_tree_terrible_forest.webp)

- 再进一步想：**我们从来不是用单一的 decision tree 得到很好的结果。** 单一的 decision tree 根本没办法得到很好的结果，你可能需要 **500 棵**去做 **Random Forest**，或者做 **Gradient Boosting**，才会得到好的结果。
- 所以我们手上有的**并不是一棵树，而是一片森林**；而当它是一片森林的时候，它就是「**黑暗森林**」，很黑暗。**我们其实没办法完全了解一片森林里面发生了什么事情。**
- PPT：**“A tree can still be terrible!”**（来源：StackExchange 上 2016-08-18 的提问 “decision tree too large to interpret”）；**“We use a forest!”**

---

## Part 2/8：Local Explanation（局部解释）

### 2.1 Local Explanation 要回答的问题

![Local Explanation: Explain the Decision —— Why do you think this image is a cat?](slides/p2_01_section_local_explanation.webp)

老师说，接下来分别讲 Local Explanation 和 Global Explanation，先从 **Local Explanation** 开始。假设机器看到一张图片，判断它是一只猫，那么**它到底是看到图片中的什么部分，才觉得看到了一只猫？**

### 2.2 基本想法：对象由很多 component 组成

![Basic Idea：把对象拆成 component，移除或修改 component 的值，观察决策的变化](slides/p2_03_removing_modifying_components.webp)

Local Explanation 的基本精神：

- 现在有一个 **object**，记作 $x$。这个 object 里有很多小的 **component**，用 $x_1, \dots, x_n, \dots, x_N$ 表示（PPT：**Object $x$ → Components: $\{x_1, \cdots, x_n, \cdots, x_N\}$**）。
- 我们想知道：这 $N$ 个 component 里，**哪些对于机器判断这个 object $x$ 属于什么类别比较重要**。
- **component 指的是什么**，取决于分析对象：
  - 如果是**影像**，每个 component $x_n$ 可能是一个 **pixel**；如果觉得一个 pixel 太小，也有人用一个 **segment**（先用工具把 image 切成一小块一小块）来表示 image 里的 component。
  - **什么算一个 component，取决于你想分析到多细**：想以 pixel 为单位分析，component 就是 pixel；想以 segment 为单位分析，component 就是 segment。
- 这堂课讲 Explainable ML 时，**所有例子都是影像**，但这些技术**不只用在影像上**，也可以用在其他领域。例如要让机器理解人类语言，一个 object 是一个**句子**，那么它的每一个 component 可能就是一个**词汇**（PPT：**Image: pixel, segment, etc. / Text: a word**）。
- 目标：**让机器告诉我们，在这个输入里，哪个 component 对它判断出当前结果是重要的，哪个 component 其实不重要**（PPT：**We want to know the importance of each components for making the decision.**）。

**怎么知道一个 component 重要还是不重要？** 背后的观念非常简单：

> **把某一个 component 拿掉，或者对它做一些改动。如果拿掉或改动以后，对机器的判断、对它分类的结果造成非常大的影响，那显然这个 component 就是重要的。**

PPT：**Idea: Removing or modifying the values of the components, observing the change of decision. → Large decision change**。

### 2.3 遮挡法（Occlusion）：用灰色方块扫描图片

举例：有一张图片，丢进 network，它告诉你图片里有一只**博美狗（Pomeranian）**。接下来在图片上贴一个**灰色的方块**，这个灰色方块可以贴在图片上所有的位置。

- 可以想象：如果把灰色方块移到狗的脸上，机器可能就无法判断它是博美狗，会产生其他的结果。
- 下面的热图：**蓝色**代表机器认为是博美狗的几率很低，给博美狗的 confidence 很低；**红色**代表机器很确定图片里是博美狗。
- 灰色方块放在**周围**时，机器很确定看到的是博美狗；挪到狗脸的位置时，机器就无法判断、不觉得这张图是博美狗。所以对机器来说，**这个蓝色区域**对判断这张图是不是博美狗很重要。借此可以知道机器在想什么。

另外两个例子：

- **车轮（Car Wheel）**：机器说看到一个车轮。把车轮的位置用灰色方块挡起来，机器就觉得没有看到车轮。显然机器是**看到这个区域**才觉得有车轮。
- **阿富汗猎犬（Afghan Hound）**：机器看到这张图，觉得看到一只狗。老师说这种狗他也不知道叫什么。问题是：机器是看到狗才觉得是狗，还是看到旁边的人、把人误认为狗？（把人当成狗，真的有可能。）把灰色方块在图上移动，看挪到哪里时机器觉得没有看到狗。结果是：方块挪到**狗**的地方时，机器才觉得没有看到狗。所以它**并不是把这两个人误认为狗，它是真的看到了狗**。

![遮挡法三个例子与灰色方块大小的影响：博美狗、车轮、阿富汗猎犬](slides/p2_06_gray_box_size.webp)

来源：Zeiler, M. D., & Fergus, R. (2014). *Visualizing and understanding convolutional networks*. ECCV 2014。

**使用这种技术时要小心的地方：灰色方块的大小与颜色。**

- **方块太小**：比如只有一个 pixel，你会发现不管挪到哪里，结果可能都一样，classifier 的输出都不会改变，于是得出「所有 pixel 都不重要」的结论，但其实不是这样。
- **方块太大**：跟整张图片一样大，那不管放在哪里都无法得到正确的辨识结果，这也不是我们要的。
- 所以必须注意方块到底应该多大。PPT 标题：**“The size of the gray box can be crucial ……”**
- **为什么方块一定是灰色的，而不是白色、黑色？** 用别的颜色也可以，但到底用哪个颜色也需要决定，**不同的颜色可能得到不同的解释结果**。
- 老师总结：**使用 Explainable AI 的技术时，里面往往有一些参数要调，调那些参数会带来不同的解释结果**，所以要小心：选择不同的参数，会得到不同的解释。

### 2.4 Saliency Map：用梯度衡量每个 pixel 的重要性

刚才讲的是直接把灰色方块贴到图片上，看机器的辨识结果有什么不同。接下来是另一个方法。

- 一张图片里的 pixel 记为 $x_1, \dots, x_N$。把图片丢进影像辨识系统，它会给我们一个答案，例如「看到一只狗」。
- 影像辨识系统的输出其实是一个**向量**、一个 **distribution**，会给每一个类别一个几率。假设图片被辨识成狗，把**狗的几率**拿出来，写作 $y_k$。$y_k$ 就是**模型预测类别的几率**（PPT：**$y_k$: the prob. of the predicted class of the model**）。
- 想知道对机器而言这张图片为什么是一只狗，就**把输入的某一个 pixel $x_n$ 加上一个很小的扰动 $\Delta x$**，看这个小扰动对输出 $y_k$ 造成多大的影响：

$$
\{x_1, \cdots, x_n, \cdots, x_N\} \;\longrightarrow\; \{x_1, \cdots, x_n + \Delta x, \cdots, x_N\}, \qquad y_k \;\longrightarrow\; y_k + \Delta y
$$

- 如果这个小小的扰动 $\Delta x$ 对输出造成的变化 $\Delta y$ 很大，就知道被扰动的 pixel $x_n$ 是一个**很重要的 pixel**，对判断图片里是不是一只狗起着关键作用。
- 怎么计算一个小扰动对输出造成的影响？**其实就是计算梯度**：计算 $y_k$ 对 pixel $x_n$ 的**偏微分**，再**取绝对值**，得到偏微分的大小，由此判断 pixel $x_n$ 对判断 $y_k$ 是重要还是不重要：

$$
\left|\frac{\Delta y}{\Delta x}\right| \;\longrightarrow\; \left|\frac{\partial y_k}{\partial x_n}\right|
$$

![Saliency Map：对每个 pixel 计算偏微分的绝对值，亮度越大代表越重要；狗、猴子、牛的例子](slides/p2_08_saliency_map_examples.webp)

有了这个技术，就可以画一张 **Saliency Map**（PPT 下方蓝字 **Saliency Map**）：

- Saliency Map 上**每一个点的亮度**，代表 $\left|\partial y_k / \partial x_n\right|$，**亮度越大，代表这个绝对值越大**。
- 例子：
  - **狗**：机器是**看到狗的位置**才觉得看到一只狗。
  - **猴子**：它并不是因为看到旁边的绿叶才觉得有猴子，而是**真的看到这只猴子所在的位置**。
  - **牛**：牛在哪里？并不是旁边的树，机器知道牛落在图片的这个位置。
- 所以：计算每个 pixel 对 network 输出的梯度，就能画出 Saliency Map；根据 Saliency Map，就知道图片里哪些 pixel 对机器的判断结果是重要的。
- 来源：Karen Simonyan, Andrea Vedaldi, Andrew Zisserman, *“Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps”*。

### 2.5 延伸阅读：其他基于梯度的方法与作业

![To Learn More：Grad-CAM、SmoothGrad、Layer-wise Relevance Propagation、Guided Backpropagation](slides/p2_09_to_learn_more_references.webp)

用梯度判断哪些 pixel 重要的方法有很多不同的变体，老师列出 reference 给大家参考：

| 方法 | 链接 |
|---|---|
| Grad-CAM | https://arxiv.org/abs/1610.02391 |
| SmoothGrad | https://arxiv.org/abs/1706.03825 |
| Layer-wise Relevance Propagation | https://arxiv.org/abs/1604.00825 |
| Guided Backpropagation | https://arxiv.org/abs/1412.6806 |

老师说，**作业就是要做 Explainable ML**，其中指定要做的一件事就是**画 Saliency Map**；题目里也提示可以自由发挥，拿任何你喜欢的方法自己做分析，可以从这些 reference 里挑一个你感兴趣的方法。

### 2.6 基于梯度方法的局限：Gradient Saturation（梯度饱和）

![基于梯度方法的局限：梯度饱和，大象鼻子长度到一定程度后偏微分约为 0](slides/p2_10_gradient_saturation_curve.webp)

用梯度的方法有一个潜在的问题：**Gradient Saturation（梯度饱和）**。

- 举一个很简单的例子：**横轴**代表图片中那只生物的**鼻子长度**，**纵轴**代表 classifier 判断这只生物是**大象**的几率。
- 大象有长鼻子，但**只要鼻子长到一定程度，我们就很肯定它是大象**；鼻子再长，觉得它是大象的信心分数也不会再增加。鼻子长到一定程度，信心分数就**封顶了**，比如接近 1。鼻子再继续长，也不会觉得它更像大象。
- 现在有一只大象进来，计算**鼻子长度**对「是大象的信心分数」的**偏微分**，会发现在信心分数已经封顶的区域，算出来的偏微分**可能接近 0**：

$$
\frac{\partial \text{大象}}{\partial \text{鼻子長度}} \approx 0\,?
$$

- 这和我们想要的结果不一样：**鼻子长度显然是判断它是不是大象的很重要的关键指标**；但计算鼻子长度的变化对大象信心分数的影响，会发现没有影响。所以用刚才那种基于梯度的方法，得到的结论可能是「鼻子长度对判断是不是大象没有影响」，但实际上很有可能是有影响的。

![Attack Interpretation 原始图片：Vanilla Gradient 与 Deep LIFT 的卡车 Saliency Map](slides/p2_12_integrated_gradient_deeplift.webp)

怎么解决这个问题？老师说不细讲，给一些 reference 参考，例如 **Integrated Gradient** 或 **DeepLIFT** 就是解决这种问题的方法。除了用梯度以外，还有其他方法可以知道图片里每个 pixel 的重要性。

### 2.7 解释本身也可以被攻击：Attack Interpretation

![Attack Interpretation：加上人眼看不出的噪声后，分类结果不变，但 Saliency Map 改变](slides/p2_14_attack_interpretation_perturbed.webp)

**Interpretation（解释）这件事情居然也可以被攻击。** 上周讲过怎么 attack 一张图片，让机器完全做出误判；其实也可以让机器做出**错误的 explanation**。

- 给机器看一张图片，机器正确判断它看到一台**卡车**。用不同的方法画 Saliency Map，让人知道图片里哪些地方重要。图中左右两组分别是 **Vanilla Gradient** 和 **Deep LIFT** 两种画 Saliency Map 的方法。对这两种方法而言，重要的都大概是**卡车侧面**的区域。机器确实看到了卡车的位置，知道自己看到了一台卡车。
- 但是可以加上一些**神奇的 noise**：这些 noise **人看不出来**；加上以后丢进 network，**分类的结果也没有不同**；**但是 interpretation 的结果却变了**。
- 你可以加一些神奇的 noise，让机器的解释看起来像是「**因为看到这朵云**，才觉得看到卡车」。但分类结果并没有变，人也看得出来图片没变。
- 所以未来使用 explanation 技术时要小心：**explanation 技术也有可能被恶意攻击**。
- PPT 下方：**“The noise is small, and do not change the classification results.”**；来源：https://arxiv.org/abs/1710.10547

---

## Part 3/8：案例研究——宝可梦 vs 数码宝贝

### 3.1 任务介绍

![Case Study: Pokémon v.s. Digimon](slides/p3_01_case_study_pokemon_digimon.webp)

老师举一个实际的例子，看看 Saliency Map 可以带来什么帮助。他想训练一个 image classifier，分辨输入的图片是**神奇宝贝（宝可梦）**还是**数码宝贝**。

老师解释两者的差别：它们其实非常类似，都是一些奇怪的生物，都会进化。但还是不太一样：

- **神奇宝贝（左边）**：基本上都是野生动物，跟人类存在于同一个世界，在路上走一走就会碰到，把它抓起来关在宝贝球里。
- **数码宝贝**：老师说数码宝贝的世界里有一群被选中的孩子，会被吸进数码世界，遇到很多数码宝贝；数码宝贝也可以到人类世界来。老师开玩笑说他自己也不懂，数码的东西为什么还能到人类世界来，「实在非常令我困惑」，「你肯定懂我在说什么，其实我也不知道自己在说什么」。

总之，它们是两群不同的生物，训练 classifier 判断这两种不同的生物就对了。

![Task：宝可梦与数码宝贝的训练数据来源，以及三张测试图片](slides/p3_03_testing_images.webp)

- 网络上有宝可梦图片的 database，也有数码宝贝图片的 database。把数据切成 training set 和 testing set，给机器看很多宝可梦，教它这些是宝可梦（老师说现在应该叫它**宝可梦**了，不叫神奇宝贝了，并自嘲暴露了年龄）。
- 数据来源（PPT）：
  - Pokémon images: https://www.kaggle.com/kvpratama/pokemon-images-dataset/data
  - Digimon images: https://github.com/DeathReaper0965/Digimon-Generator-GAN

### 3.2 课堂互动：人类能不能分辨？

老师从 testing set 里拿出几张图片，看人类有没有办法判断它是宝可梦还是数码宝贝：

1. **第一张**（举着双手的怪物）：老师问「你觉得这一只是宝可梦还是数码宝贝？觉得是宝可梦的同学举手……觉得是数码宝贝的同学举手」。结果**大概一半一半**，觉得是宝可梦的稍微多一点。答案：**它是宝可梦**。老师说，如果是皮卡丘这种大家都认得；这种奇奇怪怪的东西就比较难认。有同学说可以看它的边界。
2. **第二张**（黄色、紫色尾巴的小怪物）：觉得是宝可梦的举手，觉得是数码宝贝的举手。多数人觉得是数码宝贝。有同学说是根据**画的风格**判断它是数码宝贝，老师说「太厉害了」。
3. **第三张**（红色的怪物）：觉得是宝可梦的比较多。答案：**确实这只是宝可梦**。

老师总结：**这证明人类还蛮强的**，只看了一些特征，好像就可以判断它是数码宝贝还是宝可梦。

### 3.3 机器的实验结果：正确率高得「太神啦」

![Experimental Results：Keras 堆叠的 CNN，Training Accuracy 98.9%，Testing Accuracy 98.4%](slides/p3_04_experimental_results.webp)

那么机器能不能做到一样的事情？老师真的训练了一个 model，用 Keras 随便叠了几层 CNN，跑了几个 epoch，正确率就很高。

PPT 上的网络结构（Keras Sequential）：

- 输入 $120 \times 120$；
- Conv2D(32, 3×3, padding='same') → relu → Conv2D(32, 3×3) → relu → MaxPooling2D(2×2)；
- Conv2D(64, 3×3, padding='same') → relu → Conv2D(64, 3×3) → relu → MaxPooling2D(2×2)；
- Conv2D(256, 3×3, padding='same') → relu → Conv2D(256, 3×3) → relu → MaxPooling2D(2×2)；
- Flatten → Dense(1024) → relu → Dense(2) → softmax。

结果：

- **Training Accuracy: 98.9%**
- **Testing Accuracy: 98.4%**
- PPT 右下：**「太神啦!!!!!!」**

老师提醒：**不要高兴得太早**。在 testing set 上得到这么高的正确率可能是 **overfitting**？图片没有很多张，才几千张而已。（口播此处转写不清，意思是数据量不大。）但 testing 有 98.4% 的正确率，机器完全可以判断一张图片是宝可梦还是数码宝贝，老师觉得「太神啦」。

### 3.4 用 Saliency Map 分析：机器到底凭什么判断

![Saliency Map：数码宝贝与宝可梦的显著区域落在生物边缘和背景，而不是本体](slides/p3_05_saliency_map_digimon_pokemon.webp)

于是老师用 Saliency Map 来分析：机器到底是不是真的可以认出宝可梦或数码宝贝？它凭什么理由看出一个动物是宝可梦还是数码宝贝？

- 随机 sample 一些**数码宝贝**，看它们的 Saliency Map。结果让老师**隐隐觉得不安**：对机器来说，重要的 pixel **并没有落在那些生物的本体上，而是落在生物的边缘**。感觉有点怪怪的。
- 再拿一些**宝可梦**来看，**更明显**：机器真正在意的是**边缘的部分，而不是宝可梦的本体**。

![What Happened? 宝可梦图片是 PNG，数码宝贝多为 JPEG；PNG 透明背景读档后变成黑底](slides/p3_06_what_happened_background.webp)

为什么呢？老师发现：

- **所有的宝可梦图片都是 PNG，而大多数数码宝贝图片是 JPEG。**
- PNG 是**透明背景**；读档以后，**背景是黑的**！（PPT：**PNG 檔透明背景 → 讀檔後背景是黑的!**）
- 所以机器**只要看背景**，就可以知道它是宝可梦还是数码宝贝。背景其实什么都不是，机器什么（有意义的东西）都没学到。
- PPT：**“Machine discriminate Pokémon and Digimon based on Background color.”**

老师总结：这个例子告诉我们 **Explainable ML 的重要性**——正确率 98% 以上的模型，实际上可能只是在看背景颜色。

---

## Part 4/8：Global Explanation（全局解释）——Activation Maximization

### 4.1 Global Explanation 要回答的问题

![GLOBAL EXPLANATION: EXPLAIN THE WHOLE MODEL —— What do you think a "cat" looks like?](slides/p4_01_section_global_explanation.webp)

讲完 Local Explanation，接下来讲 **Global Explanation**：假设机器说它看到了猫，那么**对机器来说，它心里一只 typical（典型）的猫到底长什么样？**

老师说这部分在之前课堂的录音里提过，假设大家看过，所以会稍微讲快一点。

### 4.2 Activation Maximization 的定义

![Activation Maximization (review)：手写数字辨识网络，输出层对应某个数字的神经元 y_i](slides/p4_02_activation_maximization_network.webp)

录音里提到一个技术：找一张图片，让某一个（输出层的）**neuron 的输出被最大化**。这个技术叫做 **Activation Maximization**。

- 例如有一个**手写数字辨识**的 network：把一张图片丢进去，它告诉你这张图片是数字 0 到 9 中的哪一个。网络结构（PPT 右侧）：input → Convolution → Max Pooling → Convolution → Max Pooling → flatten → 全连接层 → 输出。
- 我们想知道：对机器来说，它心里理想的「1」长什么样，理想的「2」长什么样。
- 做法：把 **output layer** 里的某一个 neuron 拿出来。假设现在想知道机器心里理想的「5」长什么样，就把 output layer 里**对应到 5 的那个 neuron** 的输出拿出来，记作 $y_i$。
- 然后找一张输入图片 $x$，使 $y_i$ 的值**越大越好**：

$$
x^* = \arg\max_{x} \; y_i
$$

- 期待借此看到：对机器而言，心里理想的「5」长什么样。

### 4.3 直接最大化的结果：像坏掉的电视一样的噪声

![直接做 Activation Maximization 得到的是噪声图，Can we see digits? 深度网络很容易被愚弄](slides/p4_03_activation_maximization_noise.webp)

之前的录音里说过，画出来的结果**大概像坏掉的电视一样，都是一片杂讯**（PPT：0–8 九张噪声图，标题 **“Can we see digits?”**）。

- 之前讲过 **adversarial attack**，所以这个结果可能不会让你特别意外。讲 attack 时说过，可以加上一些人根本看不出来的扰动，就让机器说它看到了键盘、看到了别的东西。
- 这里意思一样：**给机器看一个杂讯，它很有可能会觉得这个杂讯就是 0、就是 1、就是 2、就是 3** 等等。
- 所以，光是找到一张**让机器觉得它是某一个类别**的图片，**并不能让我们知道机器心里理想的数字到底长什么样**。PPT 下方引用：**“Deep Neural Networks are Easily Fooled”**（https://www.youtube.com/watch?v=M2IebCN9Ht4）。

### 4.4 加上正则化：让图片「看起来像一个数字」

![加上正则化前后对比：左为噪声，右为加上 R(x) 后出现类似 6、8 的数字形状](slides/p4_04_regularization_digit.webp)

我们需要加一些**额外的限制**。本来是找一张图片，让某一个 class 的输出几率越大越好；现在不只如此，**同时希望那张图片看起来像一个数字**。

- 定义一个函数 $R(x)$：把 $x$ 代入，输出一个数值，代表**现在这个 $x$ 看起来有多像一个数字**。
- $R$ 可以用各种不同的方法定义。之前上课录音里，老师采取一个非常简单的方法：**把 $x$ 里所有 pixel 的强度通通加起来**（取负号作为奖励）：

$$
x^* = \arg\max_{x} \; y_i \qquad\Longrightarrow\qquad x^* = \arg\max_{x} \; y_i + R(x), \qquad R(x) = -\sum_{i,j} |x_{ij}|
$$

- 为什么这样定义？因为我们相信：**在一个数字图片里，多数的区域都没有笔迹**。比如在图片上写个「1」，只有画了一笔的地方沾到墨水、显示出颜色，其他地方应该都是黑的。
- 所以一个看起来像数字的东西，**不可能像左边那样有很多白色的点点、很多白色的花纹**，只能够有很少数的 pixel 是有值的。因此可以根据**所有 pixel 强度的总和**来判断一张图片看起来像不像一个数字。PPT 标注：$R(x)$ 表示 **“How likely $x$ is a digit”**。
- 加上这个限制后，结果如右图：比如有一张看起来**有点像 6**，有一张看起来**有点像 8**。
- 老师说，你可能会问为什么用这样的函数判断是不是数字；也许这个函数不是最好的，**你永远可以自己想想看，有没有什么函数可以帮助判断一张图片看起来像不像数字**。

### 4.5 推广到一般图像：需要更复杂的正则化并调参数

![一般图像上的 Activation Maximization 结果：Flamingo、Pelican、Hartebeest、Billiard Table、Ground Beetle、Indian Cobra、Station Wagon、Black Swan](slides/p4_05_regularization_general_images.webp)

同样的技术用在更 **general** 的情况，比如不只是手写数字辨识，而是一般的影像辨识，例如用 ImageNet 训练出来的 network：

- 如果**不加限制**，得到的结果也会**像杂讯**一样。
- 你可能会在文献上看到很漂亮的图：让机器「告诉我你心里的红鹤（flamingo）长什么样子」，它画出很多红鹤。要得到这种图，**必须加上很多 regularization**，加上很复杂的 function，告诉机器什么样的图片看起来才像正常的、现实生活中会出现的图片；然后还要**调一波参数**：如果有很多 regularization term，每个 term 前面都有一个权重，要给它们不同的权重、调一波参数，才能得到比较好的结果。
- 老师提醒：**并没有那么容易做出这么好看的结果，这是要调一波参数才能得到的**。详情可以看这篇 paper。
- 不过作者做出了很多很厉害的结果：让机器画红鹤，看起来真的像红鹤；还有 **撞球桌（Billiard Table）**、**黑天鹅（Black Swan）**、**眼镜蛇（Indian Cobra，老师说就算不知道 cobra 是什么，它其实就是眼镜蛇）**、**甲虫（Ground Beetle）** 等等。PPT 上还有 **Pelican、Hartebeest、Station Wagon**。
- 结论：当我们叫机器画出它心里理想的某种物件、某种类别的物件时，它确实可以画出来。PPT：**“With several regularization terms, and hyperparameter tuning …..”**

---

## Part 5/8：用生成器（Generator）做正则化

### 5.1 训练一个图像生成器

刚才是用**人想出来的**一些 regularization function，告诉机器什么样的东西看起来像一张正常的 image。事实上现在可以做得更好，因为我们知道有一些 **generative model** 可以训练，比如 **image generator**。事先收集好一大堆图片，就可以教机器怎么产生图片。

- Image generator 做的事情：给它一个 **low-dimensional vector（低维度向量）** $z$，它把这个低维度向量变成一张图片 $x$。
- 这个低维度向量通常是从某一个事先定好的 distribution 里 sample 出来的，比如**高斯分布（Gaussian distribution）**或均匀分布。把 $z$ 丢进 image generator，它就会画出一张图片。
- 怎么根据训练资料训练出 image generator？可以用 **GAN** 或 **VAE** 的方法。老师说这些之后才会讲到，没关系，只要知道有一些方法可以训练出一个 generator：输入是一个向量，输出是一张图片。
- Generator 可以看成一个函数 $G$，输出的 image $x$ 就是 $G$ 作用在输入的低维度向量 $z$ 上：

$$
x = G(z)
$$

### 5.2 把生成器当作约束：从找最好的 x 变成找最好的 z

![“Regularization” from Generator（简化版）：训练生成器，把 x* = arg max y_i 改成 z* = arg max y_i，再由 x* = G(z*) 得到图片](slides/p5_02_generator_pipeline.webp)

怎么把 image generator 用来**限制**机器画出来的图片？PPT 标注 **(Simplified Version)**。

- 把 image generator 产生的 image $x$ 丢进 image classifier，它会输出 $y$。
- 原来想知道对机器来说某一个 class $i$ 理想的图片长什么样，是去找一张 image，让 $y_i$ 越大越好：

$$
x^* = \arg\max_{x} \; y_i
$$

- 加上 generator 以后，**不再找一个最好的 $x$，而是找一个最好的 $z$**：希望找到某个 $z$，它通过 image generator 产生一张图片，再把这张图片丢进 image classifier 以后，能让某一个类别的信心分数越大越好：

$$
z^* = \arg\max_{z} \; y_i
$$

- 这个方法也可以用**梯度上升**来解。因为把 image generator 和 image classifier **串在一起，就变成一个巨大的、很深的 network**：$z$ 是这个很深网络的 input，$y$ 是输出，所以可以用梯度的方法调整 $z$，得到理想的 $y_i$。
- 得到最好的 $z^*$ 后，把它丢进 generator，画出 $x^*$：

$$
x^* = G(z^*)
$$

- 总结：本来直接找一个 $x^*$ 让 $y_i$ 越大越好；现在变成找一个 $z^*$ 让 $y_i$ 越大越好，再把 $z^*$ 丢进 generator 产生 image $x^*$。

**为什么这么做？** Generator 其实提供了一个**限制**：

- Generator 画出来的东西，看起来都像是**正常的图片**。
- 如果让机器自己随便找一个 $x$，找出来的 $x^*$ 可能完全不像人可以解释、看得懂的 image。
- 但 generator 产生出来的都是人看得懂的 image，看起来像一般会出现的 image。现在把搜寻范围**缩减**到只能找一个 $z$：不同的 $z$ 会产生不同的图片，但只要 $z$ 丢进 generator，通常就会产生一张好的 image。
- 把搜寻范围限制在找一个最好的 $z$，就可以确保找出来的 $x^*$ 看起来像正常的图片。

### 5.3 结果与课堂问答

![用生成器做正则化的结果：redshank、ant、monastery、volcano](slides/p5_03_generator_results.webp)

用这样的方法可以得到什么结果？老师说在文献上看到最好的结果是这样的：问机器「你心里的**蚂蚁（ant）**长什么样子」，它画出一堆蚂蚁；「你心里的**修道院（monastery）**长什么样子」，画出一堆修道院；「心里的**火山（volcano）**长什么样子」，画出一堆火山。PPT 上还有 **redshank（红脚鹬）**。

老师提醒：**实际上要真的得到这么好的结果，还要动一些手脚**，具体方法列在左下角的 reference 里给大家参考：https://arxiv.org/abs/1612.00005

以上就是 Global Explanation 的部分。老师问大家有没有问题。

**问答 1**：学生提问（关于生成）。

- 老师：可以这么说，生成一张图片。可以这样解释：generator 本来没办法控制它生成什么东西，它随机生成；但现在要求 generator 生成一张图片，丢到 classifier 以后，让 classifier 觉得那张图片是个火山或者蚂蚁等等，也就是**控制 generator 生成什么类别的图片**。
- 学生追问（似乎把它和 GAN 的 discriminator 类比）。
- 老师：也可以这么解释，但这个 **image classifier 和 discriminator 不一样**。Discriminator 是判断好或坏；这个 image classifier 是判断不同的类别。而且和 GAN 不一样的地方是：**这个 image classifier 是固定住的**，它并没有和 generator 一起训练；**generator 其实也是固定住的**。它不一定要用 GAN 训练出来，反正它就是不知道从哪里来的、一个可以产生图片的 generator，不管是用 GAN 还是用 VAE 都可以，把它固定住放在这里。因为 classifier 是事先训练好的，我们现在只想**解释它**，想知道它心里某种图片长什么样。**所以只有 $z$ 会被调整，其他地方都不会改。**

**问答 2**：学生提问（generator 能产生什么）。

- 老师：它可以产生所有的图片，但我们本来没办法控制它产生什么样的图片。本来随机抽一个向量丢进去，它可能产生猫、可能产生狗、可能产生任何东西，你可以产生各式各样的图片，但没办法控制它。
- 有些 $z$ 代表狗，有些 $z$ 代表猫，但我们并不知道哪些 $z$ 是狗、哪些 $z$ 是猫。加上 classifier 以后，如果我们把目标 $y_i$ 设成狗，就能找到一个 $z$，这个 $z$ 丢进 generator 后可以产生狗的图片，从而知道机器心里的狗长什么样。
- 老师补充：这里的目标**并不是要训练 generator 来做 generation**，而是希望**透过 generation 给我们的约束**，知道对机器来说，会被它辨识成狗的图片长什么样、辨识成猫的图片长什么样。

---

## Part 6/8：用一个模型解释另一个模型——LIME 的基本概念

### 6.1 用可解释模型模仿不可解释模型

![Using a Model to Explain Another：有些模型更容易解释，用可解释模型模仿不可解释模型](slides/p6_01_section_using_model.webp)

老师接下来分享的是：**用一个机器学习模型去解释另外一个机器学习模型**。

- 这堂课开头说过，有些 model 比较容易被解释，比如 **linear model**、**decision tree**。
- 那么，能不能**用一个可以被解释的 model 去解释另外一个不能被解释的 model**？
- 概念是：用一个**可解释的 model 去模拟、模仿那个不可解释的 model 的行为**。然后假设有解释能力的 model 和不可解释的 model 做的事情是一样的；因为前者可解释，就可以直接分析它，从而知道不可解释的 model 做的事情是什么。PPT：**Some models are easier to interpret. / Using interpretable model to mimic uninterpretable model.**

![用 Linear Model 模仿 Black Box，问题是线性模型无法模仿神经网络](slides/p6_03_linear_model_problem.webp)

具体做法：

- 假设有一个 **black box**，可能是 neural network，也可能是其他方法，比如 SVM 等。
- 现在要训练另外一个 model，让它和这个 black box 有**同样的行为**。
- 把一堆输入 $x^1, x^2, \dots, x^N$ 丢进 black box，看它输出什么 $y^1, y^2, \dots, y^N$。
- 再把同样的 $x^1, x^2, \dots, x^N$ 丢进想要训练的、具有解释性的 model（蓝色），得到 $\tilde{y}^1, \tilde{y}^2, \dots, \tilde{y}^N$。训练目标是让它的输出和黑盒子的输出**越接近越好**（PPT：**as close as possible**）。
- 也就是用蓝色的 model 去**模仿**黑盒子的行为。如果蓝色 model 能完全模仿黑盒子，再去分析蓝色的盒子（它比黑色的盒子容易分析），看看它到底学到了什么。

### 6.2 线性模型的问题：能力差距太大

蓝色的盒子可以是什么？之前说过 linear model 比较容易分析。假设蓝色的 model 是 linear model，会发生什么？

- Linear model 相较于黑盒子，**capacity（能力）可能相差太大**，所以 linear model **没有办法做到跟黑盒子一样的行为**。
- 之前课堂上讲过，linear model 有很多限制，有很多 data 是它没办法处理的，所以才引入了 deep learning。
- 如果黑盒子是一个 deep model，linear model 很可能没办法跟它做到一模一样的事。**如果 linear model 没办法和黑盒子做一样的事，那分析 linear model 就没有什么意义了。**
- PPT：**Problem: Linear model cannot mimic neural network …**

但是 linear model 还有用途：**如果不分析黑盒子的全貌，而只专注在黑盒子的其中一小块**，我们还是很有可能用 linear model 来分析黑盒子的其中一部分。

### 6.3 LIME 的四个步骤

![LIME 四个步骤：给定要解释的数据点、在附近采样、用线性模型拟合、解释线性模型](slides/p6_05_lime_wide_neighborhood.webp)

这就是 **LIME（Local Interpretable Model-Agnostic Explanations）**。老师说作业四里有一题要大家实做 LIME；LIME 有现成的 Python package，其实就是跑那个 package 而已。

假设分析的对象是一个黑盒子，它的输入是一维的 $x$，输出是一维的 $y$，$x$ 和 $y$ 之间有比较复杂的关系（PPT 上蓝色曲线）。显然无法用 linear model 完全模拟黑盒子的行为，但可以用 linear model 模仿黑盒子**一部分区域**的行为。

LIME 的步骤：

1. **Given a data point you want to explain**：决定你想要分析的 data point，假设它落在图中的位置。
2. **Sample at the nearby**：在想要分析的点附近做 sample，sample 出更多的点；把这些点丢进黑盒子，得到对应的输出 $y$。
3. **Fit with linear model (or other interpretable models)**：用这些点训练一个 linear model（不一定要是 linear model，其他比较容易解释的 model 都可以），用它模仿黑盒子在这个区域内的行为。
4. **Interpret the linear model**：分析这个 linear model，就可以知道在这个区域附近，**$x$ 的值变大时，$y$ 的值会变小**（图中拟合的红线斜率为负）。

这就是 LIME 的基本概念。

### 6.4 「附近」的定义会影响解释结果；LIME 与梯度的区别

- 第 2 步说要在感兴趣的点**附近**进行 sample。但**什么叫做「附近」？对附近的定义不同，得到的结果就会不一样。**
- 这和开头讲的遮挡法一样：可以在图上放一个方块，看辨识结果受影响有多大，借此知道 image 上每个区域的重要性；但方块大小对解释结果有很大影响。LIME 也一样：**所谓的 nearby 区域取得大小不同，得到的结果会非常不一样。**
- 有人可能觉得 LIME 听起来好像是在**算梯度**，但它和计算梯度有一些不同：
  - 如果在图中曲线的某个点计算梯度，可能会得到**梯度为 0**，于是认为 $x$ 对 $y$ 没有影响。
  - LIME 不是单纯在这个点计算梯度，而是**在这个点的周围做一些 sample，再用一条直线去 fit 这些 sample**，得到的结论会和直接算梯度不同。
- 如果「附近」取得**非常宽**，得到的解释结果就会截然不同（PPT 展示了较宽邻域中的采样点和另一条拟合直线）。
- 所以使用这种技术时要小心：**有很多参数可以挑，会得到不同的解释结果**。做作业时需要调一下参数，自己体验一下怎么调出比较满意的结果。

---

## Part 7/8：LIME 用于图像

### 7.1 第一步：给定要解释的图片

![LIME — Image：给定要解释的数据点（树蛙图片），并在附近采样](slides/p7_01_lime_image_input.webp)

接下来举例说明，如果把 LIME 实际用来解释一个 **image classifier**，要怎么用。

- 首先要有一张**想要被解释的图片**。
- LIME 通常**只能用在 Local Explanation 上**，因为 linear model 没有办法 fit 整个 network，只能做 local 的解释。
- 给一张图片，就要解释：**为什么 classifier 会觉得它是一只树蛙**。

### 7.2 第二步：如何在图片附近采样

要怎么 sample？可以把图片加上一些杂讯，或者把图片里的一些 pixel 拿掉。老师强调：**用不同的方法做 sample，得到的结果会非常不一样。**

- 如果 sample 的方法是**把图片里的 pixel 随机拿掉**，每次随机拿掉 pixel 得到一张新图片，作为附近的 sample，**通常不会得到太好的结果**，因为之前说过，拿掉一个 pixel 对 classifier 的输出可能没有什么影响。
- 所以使用 LIME 时比较常见的做法是：**先把影像做 segmentation**，把影像切成一小块一小块的区块，用这些小区块作为单位来做接下来的分析。
- 常见的 sample 方法：**随机丢掉一些 segment**，随机把图片上的一些区块丢掉，产生不同的 image。
  - 例如某张图里很大的区块都被丢掉，丢掉的部分涂成灰色；
  - 另一张图只有两个区块被丢掉；
  - 还有一张图很多区块都被丢掉。
- 把这些丢掉区块的图片当作 sample 的结果。

![LIME 在图像上：原图分割成 segment，随机去掉一些 segment 得到扰动图，黑盒子给出 0.85、0.52、0.01](slides/p7_02_lime_sample_segments.webp)

PPT 右上：原图 → 分割后的图（黄色边界标出 segment）。下方三张扰动图，黑盒子给出的分数分别是 **0.85、0.52、0.01**（树蛙类别的几率）。保留树蛙主体较多的扰动图分数高（0.85），主体几乎被去掉的扰动图分数接近 0（0.01）。

### 7.3 第三步：把扰动图转成可解释的低维表示

![把每张扰动图 Extract 成 0/1 向量：segment 被删除为 0，存在为 1，M 是 segment 的数目](slides/p7_04_lime_extract_linear.webp)

把这些 nearby 的 sample 丢进黑盒子，得到黑盒子输出的分数以后，接下来要找一个**可以解释的 model**（linear 或其他可解释 model），去 fit 输入和输出的关系：让这个可解释 model 输入这些图片时，也能得到这样的分数；再分析可解释 model，就希望能知道黑盒子在做什么。

**但是**，如果直接把图片丢进 linear model 让它输出分数，可能很难：

- 让 linear model 直接吃一张图片算出分数，它的输入参数量会**太多**（所有 pixel 都是输入），到时候分析也不太容易。
- 所以一般来说，用什么表示来让 linear model fit 这些 data，是可以**自己设计**的。
- 把 LIME 用在影像处理上，比较常见的做法是先做 **feature extraction**：把 pixel 表示成一些**比较低维的向量**，再把这些低维向量丢进 linear model，希望它 fit 原来 deep model（黑盒子）输出的结果。

**怎么把一张图片变成一个向量？** 常用做法：

- 开一个向量，维度是 $M$（segment 的数目），有几个 segment，向量就有多长。如果有 **100 个 segment**，向量长度就是 **100 维**。
- 向量里每个 dimension 的值**要么是 1，要么是 0**：

$$
x_m = \begin{cases} 0 & \text{Segment } m \text{ is deleted.} \\ 1 & \text{Segment } m \text{ exists.} \end{cases}
$$

  第 $m$ 个 segment 被丢掉，那一维就是 0；没有被丢掉、仍然存在，那一维就是 1。PPT：**$M$ is the number of segments.**
- 这样就把一张本来很复杂的图片，用一个 $M$ 维的向量来表示。$M$ 取决于把 image 切成多少小块。
- 如果切得很碎，比如 **1000 个 segment**，向量就是 **1000 维**，小碎块太多可能不好分析。**切多少个 segment 会让你觉得比较好分析，是需要调的一个参数**，可以调一下，看看能不能得到比较满意的分析结果。

### 7.4 第四步：训练线性模型并解读权重

有了 feature extraction 和 linear model，就可以训练下去。Linear model 的形式：输出 $y$，输入是 $x_1, \dots, x_M$，每个输入乘上一个权重 $w_1, \dots, w_M$，再加上 bias：

$$
y = \sum_{m=1}^{M} w_m x_m + b
$$

其中 $x_m = 0$ 代表那个 segment 不见了，$x_m = 1$ 代表那个 segment 仍然存在。

从 linear model 的权重就可以知道**每个 segment 的重要性**：

- 如果第 $m$ 个 segment 的权重 $w_m$ **趋近于 0**：这个 segment 对于判断这张图片是不是青蛙**不太重要**。
- 如果 $w_m$ 是**正的**：这个 segment 对判断图片是不是青蛙有**正向**的影响，它是某种提示，告诉我们这张图片是青蛙。
- 如果 $w_m$ 是**负的**：看到这个 segment 反而告诉我们这张图片**不是**一只青蛙。

### 7.5 实际例子：实验袍与和服

![LIME 实例：和服 0.25、实验袍 0.05；实验袍对应白色衣服，和服对应窗户上的倒影](slides/p7_06_lime_result_labcoat_kimono.webp)

老师实际跑了一下 LIME，说其实很简单，作业就是要做类似的事情。

- 他把一张**自己的照片**丢进 classifier，不知道为什么**没有得到正确的结果**：机器认为看到了**和服（kimono）**，也看到了**实验袍（lab coat）**。
- 信心分数：**和服 0.25，实验袍 0.05**。
- 老师想知道和服跟实验袍在哪里，就用 LIME 分析：
  - **实验袍**：对机器来说，它觉得老师**身上穿的白色衣服**就是实验袍。这听起来还蛮合理的。由此知道：**这个 model 虽然得到的答案不是很正确，但至少它的想法没有很奇怪，它的想法是正常的。**
  - **和服**：老师发现，**他在窗户上的倒影就是和服**——机器觉得他在窗户上的倒影、那件衣服，就是它看到的和服。
- 所以有了 LIME 这个技术，就可以知道对一个 image classifier 而言，哪些 segment 是重要的，哪些 segment 对结果没有影响。

---

## Part 8/8：用 Decision Tree 模仿黑盒子与 Tree Regularization

### 8.1 用 Decision Tree 模仿黑盒子

![Decision Tree：用决策树模仿黑盒子，问题是我们不希望树太大；O(T_θ) 表示树的复杂度，例如平均深度](slides/p8_02_tree_too_large_problem.webp)

刚才讲的是用 **linear model** 来分析黑盒子。黑盒子不一定是 neural network，也可以是其他东西。可解释的 model 除了 linear model 以外还有其他选择，例如 **Decision Tree**。

如果用 decision tree 来模拟一个黑盒子，会遇到什么问题？

- Decision tree 有很强的能力，所以它确实很有可能**完全模仿黑盒子的行为**：只要把 decision tree 的深度不断加深，它**最终一定可以跟黑盒子的行为完全一模一样**。
- 但是，如果为了让 decision tree 完全模仿黑盒子而训练出一棵**非常非常深**的 decision tree，那就是**搬石头砸自己的脚**，老师用梁静茹的一首歌作比喻（口播歌词不清），意思是得不偿失。
- 怎么办？我们**不希望训练出太过巨大的 decision tree**，希望训练出来的 decision tree **深度是有限制的**。PPT：**Problem: We don't want the tree to be too large.**

### 8.2 符号定义

- 假设黑盒子的参数是 $\theta$；如果黑盒子是 neural network，那么 $\theta$ 就是 neural network 的参数。
- 根据这个黑盒子，训练出一棵 decision tree 来模拟它的行为，记作 $T_\theta$，表示这棵 decision tree 想要模仿的是以 $\theta$ 为参数的黑盒子。PPT：**$T_\theta$: tree mimicking network with parameters $\theta$**。
- 定义一个函数 $O$，它以一棵 decision tree 为输入，输出一个数值：$O(T_\theta)$ 代表这棵 decision tree $T_\theta$ **有多复杂**。PPT：**$O(T_\theta)$: how complex $T_\theta$ is, e.g. average depth of $T_\theta$**。
- 怎么定义 decision tree 的复杂程度，由你自己决定。例如可以说 **decision tree 的平均深度**代表它的复杂度；如果用平均深度，$O$ 计算的就是 $T_\theta$ 的平均深度。
- 目标：希望 $O(T_\theta)$ 的输出**不要太大**。

### 8.3 Tree Regularization：训练一棵容易被决策树解释的网络

![Tree regularization：目标函数 = 原始损失 + λ 乘以树的复杂度；该目标函数不可微](slides/p8_04_tree_regularization_not_differentiable.webp)

老师看到一个非常有趣的想法：**训练一个特别的 network**。假设要分析的对象是 neural network，我们训练的这个 network 在被训练的时候，**就已经考虑到它之后要被 decision tree 分析**。它考虑到接下来很多步，不只想把当前的任务（比如影像分类）做好，还考虑到训练完以后会被 decision tree 分析。

也就是说，训练 network 时，希望训练出来的参数是**容易被 decision tree 分析的**：把这个 network 转成 decision tree 时，那棵 decision tree 是一棵**简单的** decision tree。PPT：**Train a network that is easy to be interpreted by decision tree.**

- 一般训练 network，就是定一个 **loss function** $L(\theta)$，用 gradient descent 找一个 $\theta$ 来 minimize loss：

$$
\theta^* = \arg\min_{\theta} \; L(\theta)
$$

  这个 loss 可能和影像辨识的正确率有关，loss 越低代表正确率越高。
- 现在不只满足于 minimize 这个 loss，而是**再加另外一项 regularization**，这一项代表把 $\theta$ 用 decision tree 模仿以后，那棵 decision tree 的复杂程度：

$$
\theta^* = \arg\min_{\theta} \; L(\theta) + \lambda \, O(T_\theta)
$$

- 我们希望用 gradient descent 找到的参数 $\theta$，**转成 decision tree 并计算复杂度以后也要越小越好**。Network 不只可以做好当前的任务（minimize 左边的 loss），同时它转成的 decision tree 的复杂度也要越小越好。
- 这有点像 regularization：一般做 regularization 时，用 **L1 或 L2 regularization**，要求参数的 norm 不能离原点太远；这里是希望**参数转成 decision tree 以后不可以太复杂**，所以叫做 **Tree Regularization**。PPT：$L(\theta)$ 标注为 **Original loss function for training network**；$\lambda O(T_\theta)$ 标注为 **Preference for network parameters → Tree Regularization**。
- 来源：https://arxiv.org/pdf/1711.06178.pdf

### 8.4 问题：Tree Regularization 项不可微

讲到这里你可能觉得有点匪夷所思：找 $\theta$ 用的是 **gradient descent**，但右边第二项**可以微分吗**？做 gradient descent 必须能够微分。**右边第二项确实没有办法微分。** 那怎么用 gradient descent 来 minimize 这个函数、解这个 optimization problem？PPT：**Is the objective function with tree regularization differentiable? No! Check the reference for solution.**

这就是这篇 paper 神奇的地方。它提出了一个非常神奇的想法，老师说他觉得有点匪夷所思：

- 作者**另外训练了一个神奇的 neural network**：给它一个 network 的参数，它可以**预测这个 network 的参数转成 decision tree 以后，decision tree 的平均深度有多少**。
- 老师感叹 neural network 太强大了：这个 network **吃的是另外一个 network 的参数，输出一个数值**，这个数值代表把那个 network 转成 decision tree 以后的平均深度。
- 然后就把 $O(T_\theta)$ 换成那一个 neural network。
- 老师看到 paper 里那个 network **没有很复杂，只是一个非常简单的 network**，但根据 paper 的结果，它还可以**蛮准确地预测** network 转成 decision tree 后的深度。
- 那个 network 怎么来？自己随机 sample 一些 neural network，把每一个都转成 decision tree，再把 decision tree 的平均深度算出来，这样就有了 input 和 output，收集几百、几千笔 data，训练这个 network 学会「计算一棵树的深度」，然后把它套在这里。
- 这个 neural network 是**可以微分的**，于是就可以做 gradient descent 了。
- 老师说细节可以自己去看这篇 paper，他觉得这个结果还蛮匪夷所思的。

这个部分讲到这里。老师说接下来要讲作业三和作业四，然后宣布**休息 5 分钟**。

---

## 核心直觉与工程经验

1. **解释是给人看的，不是为了「完全打开黑盒子」。** 老师的个人观点是：Explainable ML 的目标是让客户、老板或自己觉得可信、舒服；不同对象需要不同的解释，未来的解释会是个性化的。工程上做解释功能时，先想清楚**解释给谁看、要支撑什么决策**。
2. **正确率高 ≠ 学到了正确的东西。** 宝可梦 vs 数码宝贝的模型 testing accuracy 高达 **98.4%**，但 Saliency Map 显示重要 pixel 落在边缘和背景：宝可梦全是 PNG（透明背景读档后变黑），数码宝贝多为 JPEG。**上线前一定要检查模型依赖的是不是「捷径特征」。**
3. **Local 与 Global 回答不同的问题。** Local：「为什么**这张**图被判成猫」；Global：「机器心里**典型的**猫长什么样」。方法选型先看问题属于哪一类。
4. **扰动思想是 Local Explanation 的共同底层。** 遮挡、Saliency Map 都是「改动某个 component，看决策变化多大」。Saliency Map 用梯度近似：$\left|\partial y_k / \partial x_n\right|$ 越大越重要。
5. **解释方法几乎都有超参数，参数会改变解释。** 遮挡方块的大小和颜色、LIME 的邻域宽度与 segment 数量、Activation Maximization 的正则项与权重，都会带来不同的解释结果。**报告解释结果时应说明参数设置，并做敏感性检查。**
6. **梯度会饱和。** 特征已经让类别信心封顶时，梯度接近 0，会误判该特征不重要。可考虑 Integrated Gradient、DeepLIFT 等方法。
7. **解释本身也会被攻击。** 加入人眼不可见、且不改变分类结果的噪声，就能改变 Saliency Map。**不要把解释图当作绝对可信的证据**，尤其在有对抗风险的场景。
8. **Global Explanation 直接优化输入会得到噪声。** 需要加正则化让图片「像真实图片」：手写数字可用像素强度总和；一般图像需要多个正则项并调权重；更好的办法是用 GAN/VAE 训练的 generator 把搜索限制在 $z$ 空间，保证输出是正常图片。注意此时 **classifier 和 generator 都固定，只优化 $z$**。
9. **全局模仿做不到，就局部模仿。** 线性模型能力不足以模仿整个神经网络，但在一个数据点附近，黑盒子的行为可以被线性模型近似，这就是 LIME 的核心。
10. **LIME 在图像上的标准流程**：分割成 segment → 随机开关 segment 生成扰动图 → 黑盒子打分 → 用 0/1 向量表示每张扰动图 → 拟合线性模型 → 按权重正负和大小解读 segment 的重要性。老师的例子中，模型把白色衣服当作实验袍、把窗户倒影当作和服，说明**即使预测错了，也能看出模型的依据是否合理**。
11. **可解释模型也可能不可解释。** 单棵决策树很深时就难以阅读，而实际常用的是 Random Forest、Gradient Boosting 这样的「森林」。
12. **让模型天生容易被解释。** Tree Regularization 在训练目标里加入「模仿树的复杂度」，但由于该项不可微，用一个可微的辅助网络来预测树的平均深度，从而可以继续用梯度下降。

---

## 公式与数字核对 / 口播勘误

### 公式汇总

| 主题 | 公式 | 说明 |
|---|---|---|
| 对象分解 | $x \to \{x_1, \dots, x_n, \dots, x_N\}$ | component 可以是 pixel、segment 或词 |
| 扰动 | $x_n \to x_n + \Delta x,\quad y_k \to y_k + \Delta y$ | $y_k$ 是预测类别的几率 |
| Saliency Map | $\left|\dfrac{\Delta y}{\Delta x}\right| \to \left|\dfrac{\partial y_k}{\partial x_n}\right|$ | 亮度 = 偏微分绝对值 |
| 梯度饱和 | $\dfrac{\partial \text{大象}}{\partial \text{鼻子長度}} \approx 0\,?$ | 信心封顶区梯度接近 0 |
| Activation Maximization | $x^* = \arg\max_{x} y_i$ | 直接优化得到噪声 |
| 加正则化 | $x^* = \arg\max_{x} y_i + R(x),\quad R(x) = -\sum_{i,j}\lvert x_{ij}\rvert$ | 手写数字的简单正则 |
| 生成器 | $x = G(z)$ | $z$ 为低维向量 |
| 生成器正则化 | $x^* = \arg\max_{x} y_i \;\Rightarrow\; z^* = \arg\max_{z} y_i,\quad x^* = G(z^*)$ | 只优化 $z$ |
| LIME 图像表示 | $x_m = 0$（segment 被删除），$x_m = 1$（segment 存在） | $M$ 为 segment 数 |
| LIME 线性模型 | $y = \sum_{m=1}^{M} w_m x_m + b$ | 按 $w_m$ 的符号与大小解读 |
| 普通训练 | $\theta^* = \arg\min_{\theta} L(\theta)$ | |
| Tree Regularization | $\theta^* = \arg\min_{\theta} L(\theta) + \lambda O(T_\theta)$ | $O(T_\theta)$ 例如树的平均深度，不可微 |

### 数字核对

- 宝可梦 vs 数码宝贝：**Training Accuracy 98.9%，Testing Accuracy 98.4%**；输入 $120\times120$；卷积通道 32 → 64 → 256；Dense(1024) → Dense(2) → softmax。
- LIME 树蛙扰动图的黑盒子分数：**0.85、0.52、0.01**。
- 老师照片的分类分数：**和服 0.25，实验袍 0.05**。
- 森林：**可能需要 500 棵** decision tree 做 Random Forest 或 Gradient Boosting。
- 复杂决策树的提问：**半年都没有人回复**。

### 口播勘误（语音转写与口误的修正）

- 「explainable 的 machineine 而已」→ Explainable Machine Learning。
- 「马汉斯的故事」→ **聪明汉斯（Clever Hans）** 的故事。
- 「亚马克」→ **Yann LeCun**（杨立昆）。
- 「履历」「假设假释」等 → 履历判读、假释判断。
- 「Saliency」在口播中多次被转写成「CDNCm」「sience」等 → **Saliency Map**。
- 「line」「赖」「烂」→ **LIME**。
- 「inegrated gradient 或 live」→ **Integrated Gradient** 或 **DeepLIFT**。
- 「他看到一台卡车……解释结果居然没有变」：后半句口播疑为口误，结合上下文与 PPT，意思是**分类结果没有变，但解释结果变了**。
- 「数码宝贝跟人类存活的是不同的时空」与前文「神奇宝贝与人类存在不同的时空」表述混乱，按常识整理为：神奇宝贝与人类生活在同一世界，数码宝贝来自数码世界。
- Part 3 正确率口播「8.9%」为转写缺字，PPT 为 **98.9%**。
- Part 4 「理想的鼓」→ 理想的「**5**」。
- Part 5 「VNE」「can」→ **VAE**、**GAN**。
- Part 8「梁静茹唱的那首歌」为老师的比喻，歌词口播不清，按「得不偿失」理解。
- 「作业三跟作业四」：Part 2 口播提到作业要画 Saliency Map，Part 6 提到作业四有一题实做 LIME，以课程实际作业说明为准。
- 课程中**没有讲到 Probing**；本专题涉及的方法为遮挡法、Saliency Map、Activation Maximization、Generator 正则化、LIME 与 Decision Tree / Tree Regularization。SmoothGrad 仅在 Part 2 的延伸阅读列表中出现。
