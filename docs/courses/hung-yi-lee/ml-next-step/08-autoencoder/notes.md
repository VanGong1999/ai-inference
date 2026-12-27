# 李宏毅《More about Auto-encoder》完整学习笔记（播放列表第 48–51 集，Part 1/4–4/4）

> 课程：李宏毅（Hung-yi Lee）《Machine Learning》延伸专题 "More about Auto-encoder"
> 视频：
> - Part 1/4（第 48 集）：https://www.youtube.com/watch?v=6ZWu4L7XOiQ （13:39）
> - Part 2/4（第 49 集）：https://www.youtube.com/watch?v=hhsfEaVaeQU （06:11）
> - Part 3/4（第 50 集）：https://www.youtube.com/watch?v=ZRyoCBCFMOs （12:29）
> - Part 4/4（第 51 集）：https://www.youtube.com/watch?v=DRLsw4CshqU （14:52）
>
> 本笔记按 Part 1/4 → Part 4/4 逐集整理老师讲的全部内容，包含每一个知识点、公式、例子、课堂插话与问答，并把关键 PPT 截图（完整 16:9 画面，1920×1080）嵌在对应讲解下方，目标是**不看视频也能学到这堂课的全部内容**。

## 全课脉络

这堂课是配合第七个作业（Unsupervised Learning）的补充课，主题是 Auto-encoder 的进阶内容。老师把内容分成两大部分：

1. **为什么一定要 minimize reconstruction error？有没有其他做法？**（Part 1/4、Part 2/4）
   - 用 **Discriminator（二元分类器）** 来评估 encoder 的好坏，进而用它来训练 encoder（Deep InfoMax 的想法）。
   - 说明**一般的 Auto-encoder 其实是这个框架的一个特例（special case）**。
   - 当资料是**有顺序的序列资料**时，可以利用上下文来训练 encoder：**Skip-thought**、**Quick-thought**、**Contrastive Predictive Coding（CPC）**。
2. **怎么让 embedding 更容易被解读（More interpretable embedding）？**（Part 3/4、Part 4/4）
   - **Feature Disentangle（特征解耦）**：把语音中的内容资讯与语者资讯分开，应用在 **Voice Conversion（变声）**；做法有 **Adversarial Training** 与 **设计网络架构（Instance Normalization / Adaptive Instance Normalization）**。
   - **Discrete Representation（离散表示）**：**One-hot**、**Binary vector**，以及 **VQ-VAE**。
   - **Discrete and Structured**：**Sequence as Embedding（seq2seq2seq Auto-encoder）** 做无监督摘要，以及 **Tree as Embedding**。

---

## Part 1/4（第 48 集）：Auto-encoder 复习、用 Discriminator 评估与训练 Encoder、Auto-encoder 是特例

![Part 1 标题页：More about Auto-encoder，Hung-yi Lee 李宏毅](slides/p1_01_title.webp)

### 1.1 课程引入

- 第七个作业要做的是 **Unsupervised Learning（无监督学习）**，其中很重要的一个技术就是 **Auto-encoder**。
- 上课录音里老师已经讲过 Auto-encoder，**今天这堂课要讲的是 Auto-encoder 接下来的一些过去没有讲过的新技术**。

### 1.2 Auto-encoder 复习

![Auto-encoder 基本结构：输入图片经 NN Encoder 得到 vector，再经 NN Decoder 还原，要求 As close as possible](slides/p1_02_autoencoder_review.webp)

- Auto-encoder 里面有一个 **Encoder**，Encoder 吃一个输入（例如一张图片），**输出一个 vector**。
- 这个 vector 有几种叫法：**Embedding**、**Latent Representation**、**Latent Code**。
- 接着有一个 **Decoder**，它把这个 vector 吃进去，**试图还原原来的输入**。
- 训练时要 **minimize reconstruction error（最小化重建误差）**，也就是**让 Encoder 的输入跟 Decoder 的输出越接近越好**（图上标为 "As close as possible"）。

### 1.3 今天的两个主题

![课程大纲：More than minimizing reconstruction error 与 More interpretable embedding](slides/p1_03_outline_two_parts.webp)

1. **More than minimizing reconstruction error**：为什么一定是 minimize reconstruction error？有没有其他的做法？
2. **More interpretable embedding**：通常 Encoder 的输出就是一个 vector，我们不知道里面发生了什么事，希望能让自动输出的东西**更容易被解读**。

### 1.4 第一部分：为什么是 minimize reconstruction error？

#### 1.4.1 回到初衷：什么是好的 embedding？

![What is good embedding：An embedding should represent the object，耳机与角色配对，标为“是一對”](slides/p1_04_good_embedding_represents_object.webp)

![耳机与三玖配对为“是一對”，耳机与一花配对为“不是一對”](slides/p1_05_embedding_pair_and_mismatch.webp)

- 老师先回归一开始的初衷：**为什么我们要做这个 embedding？我们期待这个 embedding 可以做到什么样的事情？**
- **我们期待这个 embedding 是具有代表性的（An embedding should represent the object）**：它可以代表原来 Encoder 输入的那个 object，**看到那个 embedding，你就可以想到原来的 object**。
- 举例（老师的比喻）：如果你看到耳机，你就会想到三玖，不会想到其他人。你可以到商店跟店员说「我要买三玖的耳机」，他就知道要拿哪一款给你。所以耳机跟三玖是一对的。
  - 老师顺带解释三玖：三玖最近在学做面包，后来也学做了披萨，然后开了一个披萨店，电话就是 3939889。所以三玖跟耳机是一对，**看到耳机你就不会想到一花**（PPT 上左边标「是一對」，右边耳机配一花标「不是一對」）。
- 对应到 Encoder：Encoder 吃一张图片就输出一个 embedding。比如吃三玖的图片，输出一个**蓝色**的 embedding；吃另一位角色的图片，输出一个**黄色**的 embedding。
  - 老师的解释：三玖的耳机是蓝色的，所以用蓝色代表她的 embedding；另一位角色的发带是黄色的，所以用黄色代表她的 embedding。

#### 1.4.2 如何评估一个 Encoder 的好坏：训练一个 Discriminator

![Beyond Reconstruction - How to evaluate an encoder：两个角色图片分别经过 NN Encoder 得到蓝色与黄色 embedding](slides/p1_06_how_to_evaluate_encoder.webp)

- 现在有一个 Encoder，给它 image 就可以产生 embedding。**我们如何知道一个 Encoder 是好还是不好的？如何知道它输出的 embedding 对这张图片是有代表性的，还是没有代表性的？**
- 做法：**训练一个 Discriminator**。
- 老师说明：这堂课还没有讲过 GAN（Generative Adversarial Network），如果你不熟悉这个技术，Discriminator 这个词可能有点陌生，但这里就把它想成**我们训练了一个 binary classifier（二元分类器）**，跟课堂上讲过的 logistic regression 一样。
- **这个 binary classifier 的输入是一张图片和一个 embedding，输出是：这张图片跟这个 embedding 是一对的，还是不是一对的（y/n）。**

#### 1.4.3 Discriminator 的训练资料：正例与负例

![Discriminator 训练的正例：图片与它自己的 embedding 配对，告诉 binary classifier 说 Say “Yes”](slides/p1_07_discriminator_positive_pairs.webp)

![Discriminator 训练的负例：图片与其他图片的 embedding 交换配对，告诉 binary classifier 说 “No”](slides/p1_08_discriminator_negative_pairs.webp)

- 既然是 binary classifier，就要提供训练资料来训练它。
- **正例（positive examples）**：把原来的图片跟它自己经过 Encoder 输出的 embedding 凑起来，告诉 binary classifier：看到图片跟它原来的 embedding 这样一组东西，**你就要回答 Yes，它们是一对**。
- **负例（negative examples）**：把图片任意配上**其他图片**的 embedding。例如三玖本来输出的 embedding 是蓝色的，现在故意给它配上另一个角色的黄色 embedding；另一个角色也故意配上三玖的蓝色 embedding。告诉机器这些是 negative example，**看到这些东西你就要说 No，它们不是一对**。
- 有了这些训练资料，就可以训练一个 binary classifier：看到一张图片和一个 embedding，它告诉你它们是一对还是不是一对。
- 训练 binary classifier 要定一个 loss function，**binary classifier 常用的 loss function 就是 binary cross entropy（二元交叉熵）**。有了训练资料就能写出 loss function，然后训练 binary classifier 去 minimize 这个 loss function。

#### 1.4.4 用训练后的最小损失 $L_D^*$ 衡量 embedding 的代表性

![好的 Encoder：embedding 有区分度，Small $L_D^*$ 代表 embeddings are representative，Large $L_D^*$ 代表 Not representative](slides/p1_09_ld_star_small_or_large.webp)

![差的 Encoder：两张图片输出的 embedding 都是灰色，几乎一样](slides/p1_10_bad_encoder_grey_embeddings.webp)

- 设 binary classifier（Discriminator）的参数为 $\phi$。
  - 课堂插话：老师这时说「也许有同学会突然想到一个不相干的问题，为什么我突然有牙齿了呢？」——因为老师装了一个临时的假牙，并开玩笑说装了临时假牙讲话比较不方便，希望它等一下不要掉下来。
- 训练 classifier 做的事：先定好一个 loss function，这里写作 $L_D$，然后调整 $\phi$，希望 minimize 这个 loss function：

$$
\phi^{*}=\arg\min_{\phi} L_D
$$

- 训练完之后，最好的 $\phi$ 能达到的**最低的 loss** 叫做 $L_D^{*}$：

$$
L_D^{*}=\min_{\phi} L_D
$$

- **如果 $L_D^{*}$ 很小**（训练结果很好），代表 embedding **非常具有代表性**：可以轻易判断出哪些 image 与 embedding 是一对、哪些不该是一对。这个任务非常容易，所以 binary classifier 轻易就能得到很低的 loss。**这就是一个好的 Encoder。**
- **反过来说，如果有一个很差的 Encoder**，它输出的 vector 都是灰色的，三玖的 embedding 跟另一位角色的 embedding 看起来没有什么不同。把两者的 embedding 交换以后，对 Discriminator（binary classifier）来说，正例和负例看起来根本没有什么不同。训练以后机器会发现这个问题非常难，**loss 很大，所以 $L_D^{*}$ 很大**。
- **$L_D^{*}$ 很大意味着：产生出来的 embedding 不具有代表性**，机器很难判断一个 embedding 跟一张 image 到底应该是一对还是不是一对。

#### 1.4.5 用 $L_D^{*}$ 来训练 Encoder

![训练 Encoder 与 Discriminator：$\theta^{*}=\arg\min_{\theta} L_D^{*}=\arg\min_{\theta}\min_{\phi} L_D$，Train the encoder $\theta$ and discriminator $\phi$ to minimize $L_D$，Deep InfoMax (DIM)](slides/p1_11_train_encoder_and_discriminator_dim.webp)

- 有了这样的想法，就可以得到一个**新的训练 Encoder 的方法**。
- 过去训练 Encoder 是 minimize reconstruction error；现在我们知道可以训练一个 binary classifier 来评估 Encoder 好还是不好。接下来要做的就是**调整 Encoder 的参数，让 Encoder 在这个评估标准下得到好的结果**。
- 评估标准是看 $L_D^{*}$，**$L_D^{*}$ 越小代表 Encoder 越好**，所以训练 Encoder 的目标变成 **minimize $L_D^{*}$**。设 Encoder 的参数为 $\theta$：

$$
\theta^{*}=\arg\min_{\theta} L_D^{*}
$$

- $L_D^{*}$ 本身是「先定义好 loss function $L_D$，再找一个 $\phi$ 看能让 $L_D$ 小到什么程度」的结果，即 $L_D^{*}=\min_{\phi} L_D$。把这一项代进去：

$$
\theta^{*}=\arg\min_{\theta} L_D^{*}=\arg\min_{\theta}\min_{\phi} L_D
$$

- 也就是说，**我们要同时找出一个最好的 Encoder $\theta$ 和一个最好的 Discriminator $\phi$，让它们一起去 minimize $L_D$ 这个 loss function**（PPT：Train the encoder $\theta$ and discriminator $\phi$ to minimize $L_D$）。
- 这一招被用在 **Deep InfoMax（DIM）** 这篇 paper 里，DIM 是 **2019 年**的一篇 paper。
- **这个 Discriminator 可以任意设计**；给 Discriminator 不同的 loss function，训练出来的结果会不太一样。

#### 1.4.6 一般的 Auto-encoder 是这个框架的特例

![Typical auto-encoder is a special case：Discriminator 内部是 NN Decoder 把 vector 还原成图片，与原图比较，输出 score（reconstruction error）](slides/p1_12_autoencoder_special_case.webp)

- 训练 Encoder 时，我们是一起训练 Encoder 跟 Discriminator 去 minimize $L_D$。**这件事其实就好像一般训练 Auto-encoder 时，同时训练 Encoder 跟 Decoder 去 minimize reconstruction error。**
- 所以，**我们所熟悉的 Auto-encoder，其实就是刚才讲的框架的一个特例（special case）**。
- 为什么是特例？在一般的 Auto-encoder 里，Discriminator 在哪里？Discriminator（binary classifier）吃一张图片和一个向量，输出一个分数，代表这个图片跟这个向量应不应该是一组的。
- 如果对 Discriminator 内部的网络架构、运作过程做一下设计，就可以说过去的 Auto-encoder 是这个训练 binary classifier 方法的一种特例。具体来说，假设 Discriminator 这样运作：
  1. 里面有一个 network，我们把它叫做 **Decoder**，它先把 vector 吃进去，**输出一张跟原 image 大小一样的 image**；
  2. 然后把这两张图片做比较（相减），**计算它们之间的差异**。
- 这样 Discriminator 的输出**其实就是 reconstruction error**。所以在原来 typical 的 Auto-encoder 里，可以把这一段当做一个 binary classifier，**reconstruction error 就是这个 binary classifier 输出的数值**。
- 训练时，把 image 和它的 embedding 丢进去，希望这个组合输出的 reconstruction error 越小越好。
- **差别在于：在刚才讲的 general 的模式里，有 positive example 也有 negative example；而在 typical 的 Auto-encoder 里，只考虑 positive example**，只希望 positive example 丢进这个特别的 Discriminator 后输出的分数（也就是 reconstruction error）越小越好。
- 老师问大家有没有问题，然后小结：这就是 Auto-encoder 在这个面向上的一些新想法。

---

## Part 2/4（第 49 集）：序列资料上的 Encoder 训练——Skip-thought、Quick-thought、CPC

### 2.1 序列资料可以做更多变化

- 如果资料是 **sequential（有顺序性）** 的，做 Auto-encoder 时可以有更多变化。一般训练 Auto-encoder 是**自己当做输入，然后预测自己**。
- 举例：资料是一篇文章，文章里面有一堆句子，这些句子按照某种顺序排列。这时除了训练一个 Auto-encoder 输入自己、预测自己以外，**可以训练一个 model，输入一个句子，但预测的是前一个句子跟下一个句子**。

### 2.2 Skip-thought

![Sequential Data：Skip thought 由 current 句子预测 previous 与 next 句子；Quick thought 用 classifier 从候选句子中挑出 next](slides/p2_01_skip_thought.webp)

- 这个概念叫做 **Skip-thought**（PPT 链接：https://papers.nips.cc/paper/5950-skip-thought-vectors.pdf ）。图上标注 "A document is a sequence of sentences."，Encoder 读入 current 句子，Decoder 分别生成 previous 句子和 next 句子。
- **这个概念跟训练 word embedding 非常像**。上课录音里讲过训练 word embedding：如果两个不同的词汇，它们的上下文都很像，那么这两个词汇的语义应该是接近的。
- **Skip-thought 的概念一样，只是扩展到句子的层级**：**两个不同的句子，如果它们的上下文都很像，那么这两个句子应该有同样的意思。**
- 例子：有人问「这个东西要多少钱」，另一个人回答「要 10 块」；有人问「这个东西有多贵」，另一个人也回答「要 10 块」。训练 Skip-thought 之后，model 可以自动知道「有多贵」跟「多少钱」后面接的答案都一样，所以**这两个问题的语义、意思应该是一样的**。

### 2.3 Quick-thought

![Quick thought 细节：current、next、random 句子分别经 Enc(f)、Enc(g) 得到向量，送入 Classifier 选出编号 2 的 next 句子](slides/p2_02_quick_thought.webp)

- 后来 Skip-thought 有一个延伸的想法叫做 **Quick-thought**（PPT 链接：https://arxiv.org/pdf/1803.02893 ），**从名字就知道它训练比较快**。
- **Skip-thought 训练往往比较花时间**：不只要训练 Encoder，还要训练 Decoder，要叫机器去预测未来的句子、产生前一句跟后一句，effort 很大。
- **Quick-thought 只训练 Encoder，不训练 Decoder。**
- Quick-thought 的想法：把每一个句子都丢到 Encoder 里面，输出一个 embedding vector。训练概念是：
  - **每一个句子跟它的下一个句子，输出的 embedding vector 越接近越好**；
  - **如果是随机的、不知道从哪里找来的句子，它与当前句子的 embedding 距离要越远越好。**
- 论文里讲得更 general：**什么叫做一个好的 embedding？** 就是训练一个 classifier：
  - 它吃当前考虑的句子的 embedding 作为输入；
  - 再吃这个句子的**下一个句子**的 embedding，以及**随机 sample 几个句子**的 embedding 作为输入；
  - classifier 要能**正确判断哪一个句子是下一个句子**。
  - **这个 classifier 跟 Encoder 是共同训练的**，这样训练出来的 Encoder 就是好的 Encoder。
- **实际实现时非常简单**：classifier 做的事情就是把当前句子 Encoder 的输出跟其他句子 Encoder 的输出算 **inner product（内积）**。**inner product 越大，代表 classifier 觉得它是下一个句子的几率越高。** 所以实际上就是计算 current sentence 的 embedding vector 与 next sentence 的 embedding vector，希望它们越接近越好；而当前句子的 embedding 与随机 sample 的句子的 embedding，距离要越大越好。
- 图示例子：current 是 "Spring had come."，候选包括 random "They were so black, ..."、next "And yet his crops didn't grow, ..."、random "He had blue eyes."，分别经 $Enc(f)$、$Enc(g)$ 得到向量，Classifier 输出 **2**，即选出 next 句子。

### 2.4 为什么一定要随机 sample 句子

- 训练 Quick-thought 时，**一定要 random sample 一些句子**。
- 如果没有 random sample，只要求当前句子的 embedding 跟下一个句子的 embedding 越接近越好，**训练出来的结果就是所有句子都给一模一样的 embedding**——这样当前句子当然就跟下一个句子越像越好了。
- 为了避免这个问题，要加另一个条件：**不止跟下一个句子的 embedding 越像越好，还要跟随机不知道从哪里找来的句子的 embedding 越不像越好。**

### 2.5 Contrastive Predictive Coding（CPC）

![Contrastive Predictive Coding (CPC)：音频片段 $x_{t-3}$ 到 $x_{t+4}$ 经 $g_{enc}$ 得到 $z$，再经 $g_{ar}$ 得到 $c_t$，$c_t$ 用来预测未来的 $z_{t+1}$ 到 $z_{t+4}$](slides/p2_03_contrastive_predictive_coding.webp)

- 类似的概念在其他地方也出现过，例如 **Contrastive Predictive Coding（CPC）**（PPT 链接：https://arxiv.org/pdf/1807.03748.pdf ）。老师说不用细讲，光看这个图大概就可以猜到它要做的事情。
- CPC 训练一个 Encoder。在这个例子里，**Encoder 的输入是一段声音讯号**，老师相信在别的 application 上也可以做很类似的事情。
- 把声音讯号的每一小段都用 Encoder 得到一个 embedding，图中用 $z$ 表示（例如 $z_{t-3},\dots,z_{t+4}$），再经过自回归模型 $g_{ar}$ 汇总成上下文表示 $c_t$。
- **训练目标：希望 Encoder 输出的 embedding（上下文表示）可以拿去预测接下来同一个 Encoder 会输出的 embedding**（图中 Predictions 指向未来的 $z_{t+1},\dots,z_{t+4}$）。**这跟 Quick-thought 的概念很像。**

---

## Part 3/4（第 50 集）：Feature Disentangle（特征解耦）与 Voice Conversion

### 3.1 进入第二个主题：让 embedding 更容易被解释

- 进入下一个主题：**怎么让 Encoder 的输出更容易被解释。** 第一个要讲的概念叫做 **Feature Disentangle**。
- **Disentangle** 翻译成中文是「**解开**」的意思：本来一大堆东西纠缠在一起，想要把它解开，这就叫 disentangle。

### 3.2 为什么需要解耦

![Feature Disentangle：input audio 经 Encoder 得到向量，向量分为 phonetic information 与 speaker information，再经 Decoder 得到 reconstructed](slides/p3_01_feature_disentangle_phonetic_speaker.webp)

- 一般训练 Encoder 时，要被 encode 的 object 可能是影像、声音或一段文字。这些 object 里面包含了各式各样复杂的资讯：
  - **一段声音**：不只包含语音内容的资讯，还包含**说话人声音的特质**、**环境里的噪音**等等。
  - **一段文字**：有**语义**的资讯，也有**文法**的资讯。
  - **一张图片**：有图片**风格**的资讯，也有里面**什么样的物件**的资讯。
- 但是我们只用**一个 vector** 来表示输入的 object。以语音为例，输入一段声音讯号通过 Encoder，之后要用 Decoder 解回来；这个向量里可能包含声音的**内容资讯**（讲了什么话）和**语者资讯**（说话的人是男生、女生、小孩还是老人等等）。**但我们不知道向量里哪些维度是语者的资讯，哪些维度是内容的资讯。**
- 要做的事情：**希望 Encoder 可以自动告诉我们哪些维度是语者的资讯、哪些维度是内容的资讯。**

### 3.3 期待达到的效果与变形

![Feature Disentangle 的变形：Encoder 1 抽出 phonetic information，Encoder 2 抽出 speaker information，两者拼在一起交给 Decoder](slides/p3_02_two_encoders_variant.webp)

- 期待做到的事情：Encoder 输出一个 vector，假设本来是 **200 维**：
  - **前 100 维**代表**内容的资讯**，即这句话里说了什么；
  - **第 101 到 200 维**代表**语者的资讯**。
  - 这样就可以轻易知道向量里哪些部分是语者资讯、哪些部分是内容资讯。
- 这个想法也可以有一个变形，意思差不多：**用两个 Encoder，一个 Encoder 专门抽出内容的资讯，另一个 Encoder 专门抽出语者的资讯**；把内容资讯跟语者资讯拼在一起丢给 Decoder，才能还原原来的讯号。
- 老师提醒：这里**简化了问题**。声音讯号里除了内容资讯、语者资讯以外，还有其他资讯，例如杂讯、背景噪音、麦克风的资讯等等。这里假设只有语者和内容这两个资讯。

### 3.4 应用：Voice Conversion（变声）

![Voice Conversion：女生说 How are you 的内容向量与男生说 Hello 的语者向量结合，Decoder 输出男生声音的 How are you](slides/p3_03_voice_conversion_swap.webp)

![Voice Conversion 的动机：The same sentence has different impact when it is said by different people；教授问 Do you want to study a PhD? 学生回答 Go away!](slides/p3_04_voice_conversion_motivation.webp)

- 有人可能会问这样的东西有什么用。**这个技术不是只能用在语音上**，虽然今天拿语音做例子，但完全可以用在影像上、文字上。
- 语音上的应用：假设训练一个 Encoder，可以把声音的内容资讯跟语者资讯切开：
  - 把某一个女生说 "How are you" 丢进 Encoder，"How are you" 的内容放在**绿色**的向量里，女生的资讯放在**黄色**的向量里；
  - 男生说 "Hello"，"Hello" 的内容放在绿色向量里，男生的资讯放在黄色向量里；
  - 把 "How are you" 的内容向量跟**男生**的语者向量结合起来丢进 Decoder，就可以**用这个男生的声音说 "How are you"**。
- 这样就可以做一个「**领结变身器**」。有人可能会问：我又不是柯南，为什么会需要领结变身器？
- 老师解释：**变声是非常有用的**，因为同一个句子，不同人说出来效果就不太一样（PPT：The same sentence has different impact when it is said by different people.）。
  - 玩笑例子：这门课就是要「猝不及防地说服大家念博班」。教授跟你说「你要不要念个博班」（Do you want to study a PhD?），通常你根本不想理老师，讲话听下去通常都不愿意（学生回答 Go away!）。
  - 但如果把老师的声音转成**新垣结衣**的声音，新垣结衣叫你「要不要签下去」，你可能就签下去了。所以**对人的声音做变声是非常有用的**。

### 3.5 做法一：Adversarial Training（对抗训练）

![Feature Disentangle - Adversarial Training：Speaker Classifier 看内容部分的向量判断语者，Encoder 要 Learn to fool the speaker classifier](slides/p3_05_adversarial_training_speaker_classifier.webp)

- 怎么训练一个 Encoder，让它输出的**前 100 维是声音内容的资讯，后 100 维是语者的资讯**？一个可能的做法是用 **GAN 的概念、adversarial training 的概念**。
- 做法：
  1. **训练一个语者的 classifier（Speaker Classifier）**：它把 Encoder 输出的向量吃进去，根据这个向量判断这个向量来源的语者到底是哪一个人，即**根据 embedding 判断原来的声音讯号来自哪个语者**。
  2. **Encoder 要想办法骗过这个语者 classifier**：让语者 classifier 的正确率越低越好，最好通通都猜错，猜出来的结果跟随机一样。
- 如果 Encoder 成功骗过了 Speaker Classifier，而 Speaker Classifier 看的是 **Encoder 输出的前 100 维**，那么 Encoder 就会学到：**有关 speaker 的任何资讯都不可以放在前 100 维里面，要把它藏在后 100 维**。因为如果把语者资讯放在前 100 维，Speaker Classifier 就可以从中判断是哪一个 speaker。为了骗过 Speaker Classifier，它会把所有语者资讯放在后 100 维，**前 100 维可能就只剩下 content（内容）的资讯**。
- **实际训练时通常用 GAN 的 scenario**：Speaker Classifier 就是 Discriminator，Encoder 就是 Generator。**Speaker Classifier 和 Encoder 是 iterative（交替）训练的**：先训练 Speaker Classifier，再训练 Encoder，再训练 Speaker Classifier，再训练 Encoder。

### 3.6 做法二：设计网络架构

#### 3.6.1 用 Instance Normalization 抹掉语者资讯

![Feature Disentangle - Designed Network Architecture：Encoder 1 末端加 IN，IN = instance normalization (remove global information)](slides/p3_06_instance_normalization.webp)

- 如果代表不同资讯的 embedding 是由不同的 Encoder 输出的，还可以用更简洁的方式：**直接修改 Encoder 的架构，抹掉我们不希望它出现的资讯**。老师说这部分不深入细讲，但可以自己想想看：**有没有办法设计 network 的架构，设计出来以后就把不要的资讯滤掉，只包含我们要的资讯。**
- 例如有一种 layer 叫做 **Instance Normalization layer**。因为这堂课还没有讲过 normalization（例如 Batch Normalization、Layer Normalization 之类），所以老师不解释 Instance Normalization 是什么，只把它想成：**在 network 架构里做一些特别的设计，设计一种特别的 layer，它可以抹掉 global 的资讯——抹掉整个 object 每一个小部分都有的资讯。**
- 在语音讯号里，**一整个句子中每一个片段都有的 global 资讯，可能就是说这句话的人（语者）的资讯**。所以把一整个句子通过 Encoder 以后，就会**抹掉语者的资讯，只保留跟内容有关的资讯**。
- 因此，如果 Encoder 1 加了 Instance Normalization，它的输出**只剩下内容的资讯，不包含语者的资讯**。

#### 3.6.2 用 Adaptive Instance Normalization 约束 Encoder 2

![Feature Disentangle - Designed Network Architecture：Encoder 1 加 IN，Decoder 末端加 AdaIN，Encoder 2 的输出接入 AdaIN；AdaIN = adaptive instance normalization (only influence global information)](slides/p3_07_adaptive_instance_normalization.webp)

- 但是光这么做可能不够：**虽然 Encoder 1 的输出没有包含任何语者资讯，但不代表 Encoder 2 就不会包含内容的资讯。**
- 一个可能的设计是**在 Decoder 上加一个特别的 layer，叫做 Adaptive Instance Normalization（AdaIN）**。
- 原来的做法是把两个 Encoder 的输出直接接在一起丢给 Decoder，让 Decoder 还原声音讯号。现在 Decoder 吃 Encoder 1 和 Encoder 2 的输出时，**用不同的方法对待它们**：
  - **Encoder 1 的资讯直接输进去**；
  - **Encoder 2 的资讯被加在 Adaptive Instance Normalization 这个 layer 里面**。
- **Adaptive Instance Normalization 会调整输出的 global information**：这个 layer 一变，**整个句子的每一个片段都会改变，而不是只改一小部分**。
- 所以 Encoder 2 的输出会改变整个句子，**它就不能在输出向量里放语音内容的资讯**——否则内容资讯会改变一整个句子，这样就不对了。它会放的是**语者的资讯**，因为语者资讯决定了整个句子每一个部分，是一个 global 的资讯。
- 于是把 Encoder 2 的输出接到 Decoder 的（Adaptive Instance）Normalization 里，Decoder 把 Encoder 1 当做一般的输入、对 Encoder 2 的输出做特别的处理，然后还原声音讯号。
- **也可以用这种设计 network 的方法把不同的资讯分开。**
- 小结：这里提供了两个不同的想法，没有讲细节，都是尚待研究的结果，还有很多东西可以尝试。**你永远可以去想想看：在你想要做 disentangle 的问题里，怎么做 network 架构的设计，去抹掉或保留你想要抹掉或保留的资讯。**

### 3.7 实验结果展示

![Feature Disentangle - Adversarial Training 结果：Target Speaker、Source Speaker (Never seen during training!) 为 Me 的四段语音、Source to Target 转换结果](slides/p3_08_voice_conversion_demo_results.webp)

- 这是用 adversarial training 做的结果，由**周儒杰（Ju-chieh Chou）同学**提供（PPT：Thanks Ju-chieh Chou for providing the results. 链接：https://jjery2243542.github.io/voice_conversion_demo ）。
- 结果可以把一个人的声音转成另外一个人的声音。PPT 列出 Target Speaker、Source Speaker（标注 **Never seen during training!**）的四段 "Me" 语音，以及 Source to Target 的转换结果。
- 被转换的对象是老师自己的声音，例如「欢迎加入台大语音处理实验室」。
- 老师强调：**机器在训练的时候从来没有听过老师的声音，甚至从来没有听过中文，训练时只给它英文的资料。**
- 转换的目标是随便一个**外国女性**的声音，她从来没有说过中文。机器要想象：如果这个外国女性勉强说一句中文，听起来是什么样子。
- 播放结果后，老师说听起来是有口音的——她是外国人，说中文本来就应该有口音。之后又播放了试着唱一首歌的结果（「你想不想念个博班」）。

---

## Part 4/4（第 51 集）：Discrete Representation、VQ-VAE、Sequence as Embedding、Tree as Embedding

### 4.1 为什么要离散表示

![Discrete Representation：Easier to interpret or clustering；One-hot 路径 0.9/0.3/0.1/0.7 变成 0/0/0/1，Binary 路径变成 1/0/0/1，标注 non differentiable](slides/p4_01_discrete_onehot_binary.webp)

- 过去训练 Auto-encoder 时，embedding 都是一个 **continuous vector（连续向量）**。它不一定是低维的，可能是 50 维、100 维的向量，而且是 continuous 的。**一般给你这样一个向量，它到底在干什么，你也搞不清楚。**
- 所以更进一步期待：**Encoder 能不能输出 discrete（离散）的东西？** 如果 Encoder 可以输出 discrete 的东西，就**更容易解读输出代表什么意思，甚至更容易做分群**。
- 过去如果要把 Encoder 拿来做 clustering，通常的做法是：Encoder 把每张图片变成一个向量，然后还要用 clustering 的方法把这些向量分成好几群。
- 但如果 Encoder 直接输出 discrete 的东西，直接告诉你这张图片的 code 是 1、另一张是 2、再一张是 3，你就直接知道：**code 是 1 的图片是一群，code 是 2 的是一群，code 是 3 的是一群。**
- 举例：能不能让 Encoder 的输出是 **one-hot vector**，只有一维是 1，其他都是 0？**只要看哪一个维度是 1，就知道这个维度是 1 的 object 通通属于同一类**，不需要再对 embedding 做 clustering，它已经自动分好群了。

### 4.2 One-hot 与 Binary 的做法

- 实际上有办法做到。在训练 Encoder 跟 Decoder 时，**在 Encoder 跟 Decoder 之间再加一个东西**：
  - Encoder 本来的输出是一个 continuous vector，**看这个 continuous vector 的哪一维最大**，就把那一维改成 1，其他维都改成 0，得到 **one-hot vector**；
  - 把这个 one-hot vector 丢给 Decoder，让 Decoder 还原原来的图片。
  - 图中 Encoder 输出 $0.9, 0.3, 0.1, 0.7$，最大值 0.9 在第一维，所以 one-hot 变成 $1,0,0,0$。
- 如果不喜欢 one-hot vector，喜欢 **binary vector**，也可以做一样的事情：Encoder 一样输出一个 vector，**如果某一维的值大于 0.5，binary vector 对应位置给 1；如果小于 0.5，就给 0**；再把 binary vector 丢给 Decoder 还原原来的图片。图中 $0.9,0.1,0.1,0.7$ 变成 $1,0,0,1$。

### 4.3 不可微分的问题与 Gumbel-Softmax

- 问题：**怎么训练？** 这些步骤显然没有办法微分：取最大值变成 1、其他变成 0，或者大于 0.5 变 1、小于 0.5 变 0，都不可微分。那怎么把这个步骤放到 Auto-encoder 里面做训练？
- 有一些技巧可以做到，老师把 reference 列出来给大家参考。**一个常用的技巧叫做 Gumbel-Softmax**（PPT 右上角：non differentiable，https://arxiv.org/pdf/1611.01144.pdf ）。
- 老师不细讲，总之要知道：**就算有一些步骤看起来不能微分，今天也有办法训练。**

### 4.4 One-hot 与 Binary 的比较

- 老师认为 **binary vector 也许是更好的选择**，原因有两个：
  1. **参数（维度）更少**：假设 database 里的东西可以分成 **1024 类**，one-hot vector 就要有 **1024 维**；但如果是 binary vector，**只要 10 维就够了**（$2^{10}=1024$）。所以要让 network 做到同样的事情，用 binary vector 表示需要的维度比较少。
  2. **有机会处理训练资料里从来没有看过的类别**：例如训练资料里看到的是 1001 跟 0110，但测试资料里可能看到其他组合，所以它可能可以处理训练时从来没有看过的东西。
- 所以老师觉得相对于 one-hot vector，**binary vector 也许更好用**。

### 4.5 VQ-VAE（Vector Quantized Variational Auto-encoder）

![Vector Quantized Variational Auto-encoder (VQVAE)：Encoder 输出 vector，与 Codebook 中的 vector 1 到 vector 5 计算相似度，最相似的黄色 vector 作为 Decoder 的输入；For speech, the codebook represents phonetic information](slides/p4_02_vqvae_codebook.webp)

- 这类做法在文献上一个非常知名的方法叫做 **VQ-VAE**，即 **Vector Quantized Variational Auto-encoder**（PPT 链接：https://arxiv.org/abs/1711.00937 ）。
- VQ-VAE 的做法：
  - 有一个 Encoder 和一个 Decoder，**除此之外还有一个 Codebook**。
  - Codebook 里面是一排向量（图中 vector 1 到 vector 5）。**Codebook 不是人设定的，也是学出来的**：这些向量也是 network 的参数。假设这些向量都是 10 维，里面有 5 个向量，就总共有 **50 个参数**，它们是被学出来的。
  - 一张图片进来时，Encoder 输出一个向量，这个向量是 continuous 的。
  - 拿这个向量去跟 Codebook 里的每一个向量（这 5 个向量）**计算相似度**，看谁的相似度最高。
  - 假设 Encoder 输出的红色 vector 跟 Codebook 里的**黄色** vector 相似度最高，就把**黄色的 vector 拿出来当做 Decoder 的输入**。
  - 训练时还是 **minimize reconstruction error**。
- 因为 Codebook 里只有 5 种向量，**丢给 Decoder 的输入就只有 5 种选择**。所以等于把 latent representation（embedding）做了量化，让它变成 discrete，而且只有 5 种不同的 token。**Codebook 的 size 多大，可以选择的 token 就有多少。**

### 4.6 课堂问答：VQ-VAE 可以微分吗？

- 有同学可能会问：计算相似度、再看谁最像并把它拿出来，好像也不能微分？
- 老师回答：**对，也不能微分。Encoder 加 Codebook 合起来是没有办法微分的。** 怎么训练？老师请大家自己去读文献，**还是有一些技巧可以训练这种没有办法微分的 network**。

### 4.7 离散表示的用途

- 如果用 VQ-VAE 或其他 discrete representation 的方法来 encode 语音讯号，**强迫 latent representation（embedding）必须是 discrete 的**，那么学出来的 discrete embedding 里包含的就会是**声音内容的讯号**。
- 也就是说，声音里**有关文字的部分**才会被放到 embedding 里面，**有关语者、有关环境杂讯的部分会被滤掉**。
- 为什么？因为 embedding 如果是 discrete 的，就比较容易存这种 discrete 的资讯；**声音里有关文字的部分是 discrete 的**，文字本身就是一个一个 token、一个一个符号组成的，是 discrete 的。所以 discrete 的资讯会被放到 embedding 里，而不是 discrete 的资讯（例如语者资讯、噪音资讯）可能就会被滤掉。
- 应用：如果目标是做**语音辨识**，先把声音讯号通过这个 Encoder，就比较容易保留要被辨识的语音内容资讯，把其他杂讯滤掉。这是 VQ-VAE 一个可能的应用。老师把 reference 留在这里给大家参考，并问大家有没有问题。

### 4.8 Sequence as Embedding：seq2seq2seq Auto-encoder

![Sequence as Embedding：document 经 Seq2seq 模型 G 得到 word sequence，再经 Seq2seq 模型 R 还原 document；Only need a lot of documents to train the model](slides/p4_03_seq2seq2seq_autoencoder.webp)

![This is a seq2seq2seq auto-encoder. Using a sequence of words as latent representation.](slides/p4_04_word_sequence_summary.webp)

- 刚才让 latent representation 变成 discrete，使它比较容易被解读。**我们甚至可以让 embedding（latent representation）不再是一个向量**，例如让它是**一个句子**。
- 假设要 encode 的对象是一大堆文章，可以训练一个 **sequence-to-sequence Auto-encoder**。这个 seq2seq 的 Auto-encoder 中，**Encoder 输入一篇文章，输出不是一个向量，而是一个 sequence——一串文字**。Decoder 把这串文字吃进去，**试图还原原来的文章**。
- PPT 标注：这是一个 **seq2seq2seq auto-encoder**，**Using a sequence of words as latent representation**；并且 **Only need a lot of documents to train the model**（只需要大量文章就能训练，右上角画了一堆书）。PPT 链接：https://arxiv.org/abs/1810.02851 。
- 期待：Encoder 把一篇长文章变成一段文字，Decoder 读完这段文字后能还原原来的文章，**那么这段文字可能就是原来那篇文章的摘要**，是原文精简后的结果。

### 4.9 问题：Encoder 和 Decoder 会发明自己的暗号

- **如果只是直接训练一个 seq2seq2seq Auto-encoder，其实训练不出好的结果。**
- 为什么？因为 Encoder 跟 Decoder 都是机器，**它们会发明自己的暗号**。比如「台湾大学」并不会被缩写成「台大」，可能会被缩写成「弯学」，反正只要 Decoder 可以把「弯学」解回「台湾大学」就结束了。
- 所以 Encoder 输出的这串文字虽然确实是一串文字，但**只是由人类的词汇拼凑起来的句子，人是看不懂的**。

### 4.10 用 Discriminator 让摘要像人写的

![Sequence as Embedding：Human written summaries 与 Encoder 输出的 word sequence 一起交给 Discriminator 判断 Real or not；Encoder 被告知 Let Discriminator considers my output as real，中间输出标注 Readable、Summary?](slides/p4_05_discriminator_readable_summary.webp)

- 怎么让 Encoder 输出的 sequence 是人看得懂的？**需要用到 GAN 的概念。** 这堂课还没有讲过 GAN，但不难理解。
- 训练一个 **Discriminator**，可以想成训练一个 binary classifier。它的工作是看句子，**判断这个句子是人写的还是不是人写的**：给它很多人类写的摘要（Human written summaries），看到人写的句子它要说对（Real），看到机器写的句子它要说错。
- **Encoder 要学习骗过 Discriminator**：输出一串文字，让 Discriminator 觉得看得懂、像是人写的句子（Let Discriminator considers my output as real）。
- 同时，Encoder 输出的句子还要让 Decoder 可以还原回原来的文章。**这样 Encoder 输出的句子可能就保留了文章里最重要的资讯。**

### 4.11 不可微分：用 Reinforcement Learning 训练

- 有人可能会说：这也没有办法微分啊，中间的 latent representation 是一个句子，也是 discrete 的东西，整个 network 合起来能微分吗？
- **确实不能微分。实际上是用 Reinforcement Learning（强化学习）去训练 Encoder 跟 Decoder。**
- 如果不熟悉 Reinforcement Learning 也没有关系，记住一个口诀：**如果有一个 loss（目标）不能微分，就用 Reinforcement Learning 硬做。** 把目标当做 reward，把 network 当做 agent，然后训练就结束了。

### 4.12 真实摘要例子

![摘要例子：澳大利亚与 13 国签署反兴奋剂协议的文章，Human 摘要与 Unsupervised 摘要](slides/p4_06_summary_example_australia.webp)

![摘要例子：中华民国奥林匹克委员会接到冬季奥运邀请函，Unsupervised 输出“奧委會接獲冬季奧運邀請函”](slides/p4_07_summary_example_olympic.webp)

![失败例子：印度尼西亚苏门答腊岛连降暴雨，Unsupervised 输出“印尼門洪水泛濫導致塌兩”](slides/p4_08_summary_example_failure.webp)

![失败例子：安徽省合肥市报导，Unsupervised 输出看不懂的句子](slides/p4_09_summary_example_unreadable.webp)

- 实验结果由**王耀贤同学**提供（PPT：感謝 王耀賢 同學提供實驗結果）。以下是真正的例子（保留 PPT 原文）：

| 例子 | Document（原文） | Human（人写的摘要） | Unsupervised（机器输出） |
|---|---|---|---|
| 1 | 澳大利亞今天與13個國家簽署了反興奮劑雙邊協議,旨在加強體育競賽之外的藥品檢查並共享研究成果 ...... | 澳大利亞與13國簽署反興奮劑協議 | 澳大利亞加強體育競賽之外的藥品檢查 |
| 2 | 中華民國奧林匹克委員會今天接到一九九二年冬季奧運會邀請函,由於主席張豐緒目前正在中南美洲進行友好訪問,因此尚未決定是否派隊赴賽 ...... | 一九九二年冬季奧運會函邀我參加 | 奧委會接獲冬季奧運邀請函 |
| 3 | 據此間媒體27日報道,印度尼西亞蘇門答臘島的兩個省近日來連降暴雨,洪水泛濫導致塌方,到26日為止至少已有60人喪生,100多人失蹤 ...... | 印尼水災造成60人死亡 | 印尼門洪水泛濫導致塌兩 |
| 4 | 安徽省合肥市最近為領導幹部下基層做了新規定:一律輕車簡從,不準搞迎來送往、不準搞層層陪同 ...... | 合肥規定領導幹部下基層活動從簡 | 合肥領導幹部下基層做搞迎來送往規定一律簡 |

- **例子 1**：机器输出的句子是看得懂的。不过老师发现，**机器其实很喜欢直接从文章里抄一个片段出来**，因为它后来可能学到：从文章里抄片段出来很容易骗过 Discriminator。
- **例子 2（比较强的例子）**：机器自己把「奧林匹克委員會」缩写成「奧委會」。可能是因为 Discriminator 知道很多人写的句子里都有什么 A 委会、B 委会、C 委会，所以把奥林匹克委员会缩写成奥委会，**看起来真的像是人写的句子**。
- **例子 3（机器犯错）**：「印尼門」是什么？它是「印度尼西亞蘇門（答臘）」的缩写。机器看过很多「通俄門」「羅生門」之类的词，所以觉得「印度尼西亞蘇門」应该可以缩写成「印尼門」。
- **例子 4（看不懂的结果）**：机器输出「合肥領導幹部下基層做搞迎來送往規定一律簡」，不知道在说些什么。
- 用这个技术，就可以**让机器自动学会怎么对一篇文章做摘要**。

### 4.13 Tree as Embedding

![Tree as Embedding：Structured Latent Semantic Space (MRs) 的 Inference Model 与 Reconstruction Model、The hungry cat sleeps 的语法树，以及 REDUCE / SHIFT 的 Generative Model](slides/p4_10_tree_as_embedding.webp)

- 文献上还有更多例子：latent representation 刚才说可以是一个 sequence，**现在还可以直接输出一个 syntactic parsing tree（句法分析树）或者 semantic parsing tree**，然后再把它解回原来的句子。这些都是很新的研究成果，老师把文献留在这里给大家参考。
- PPT 展示了 Structured Latent Semantic Space，包含 Inference Model $q_{\theta}(\mathbf{z}|\mathbf{x})$ 与 Reconstruction Model $p_{\theta}(\mathbf{x}|\mathbf{z})$（https://arxiv.org/abs/1806.07832 ）；"The hungry cat sleeps." 的树结构（https://arxiv.org/abs/1504.03246 ）；以及带 REDUCE / SHIFT 操作的 Generative Model $p_{\theta}(\mathbf{x}, \mathbf{z})$。

### 4.14 全课总结

![Concluding Remarks：More than minimizing reconstruction error（Using Discriminator、Sequential Data）与 More interpretable embedding（Feature Disentangle、Discrete and Structured）](slides/p4_11_concluding_remarks.webp)

- 今天讲的内容：
  - **第一部分**：除了 reconstruction error 以外，有没有别的做法？——**Using Discriminator**、**Sequential Data**。
  - **第二部分**：有没有什么技术可以让机器的 embedding 更容易被解读？——**Feature Disentangle**、**Discrete and Structured**。
- 老师说这部分就讲到这边，接下来请助教讲作业。

---

## 核心直觉与工程经验

1. **评估 embedding 的本质是「能不能区分」**：好的 embedding 要能代表原来的 object。用一个 binary classifier 判断「图片与 embedding 是否配对」，它训练后的最小损失 $L_D^{*}$ 越小，说明 embedding 越有代表性。这把「重建得好不好」换成了「表示有没有区分度」。
2. **Auto-encoder 是判别式表示学习的特例**：把 Decoder 加重建误差看成 Discriminator，reconstruction error 就是判别分数；但一般 Auto-encoder 只用正例，而 Discriminator 框架同时使用正例与负例。**工程上，负例（对比样本）是学到有区分度表示的关键。**
3. **对比学习一定要有负样本**：Quick-thought 如果只拉近当前句子与下一句的 embedding，所有句子会塌缩成同一个 embedding。必须同时把随机句子推远。CPC 也是同样的「预测未来 + 对比」思路。
4. **序列资料要善用上下文**：Skip-thought 用「上下文相似 ⇒ 语义相似」把 word embedding 的思想扩展到句子；Quick-thought 去掉 Decoder、改用 embedding 内积做分类，训练更快。
5. **解耦的两条路线**：一是对抗训练，让 speaker classifier 无法从内容部分判断语者，迫使 Encoder 把语者资讯藏到另一部分；二是架构设计，用 Instance Normalization 抹掉 global（语者）资讯，用 Adaptive Instance Normalization 让另一路只能影响 global 资讯。**核心是根据资讯的性质（局部/内容 vs 全局/语者）设计约束。**
6. **对抗训练要交替更新**：Speaker Classifier 与 Encoder 像 GAN 中的 Discriminator 与 Generator 一样 iterative 地交替训练。
7. **解耦可以跨说话人、跨语言泛化**：demo 中源语者在训练中从未出现，训练资料只有英文，模型仍能把中文语音转成目标外国女性的声音并带有合理口音。
8. **离散表示便于解读与分群**：one-hot / binary / codebook 索引直接给出类别。binary 比 one-hot 更省维度（1024 类只需 10 位），还可能表示训练中没见过的组合。
9. **VQ-VAE 的 Codebook 是学出来的参数**：Encoder 输出与 codebook 向量比较相似度，取最相似者给 Decoder；codebook 大小决定离散 token 的数量。离散瓶颈会倾向保留文字这类离散内容，滤掉语者、噪音等连续变化。
10. **不可微分不等于不能训练**：argmax、阈值化、离散采样、输出句子等步骤不可微，可用 Gumbel-Softmax、VQ-VAE 的技巧或 Reinforcement Learning（目标当 reward，网络当 agent）。
11. **只用重建目标，文字 latent 会变成暗号**：seq2seq2seq Auto-encoder 的 Encoder 与 Decoder 会自创人类看不懂的编码，需要 Discriminator 约束中间句子像人写的摘要；但模型也可能学会「直接抄原文片段」来骗过 Discriminator，或产生错误缩写、不通顺的句子。

---

## 公式与数字核对 / 口播勘误

- **判别器最优参数**：$\phi^{*}=\arg\min_{\phi} L_D$。
- **判别器最小损失**：$L_D^{*}=\min_{\phi} L_D$。$L_D^{*}$ 小代表 embedding 有代表性，$L_D^{*}$ 大代表没有代表性。
- **训练 Encoder**：$\theta^{*}=\arg\min_{\theta} L_D^{*}=\arg\min_{\theta}\min_{\phi} L_D$，即 Encoder $\theta$ 与 Discriminator $\phi$ 一起 minimize $L_D$。对应论文为 Deep InfoMax（DIM），2019。
- **解耦维度举例**：向量共 200 维，前 100 维为内容资讯，第 101–200 维为语者资讯。这是老师的举例，不是固定设置。
- **Binary 阈值**：某一维大于 0.5 设为 1，小于 0.5 设为 0。
- **One-hot 与 Binary 维度**：1024 类时 one-hot 需 1024 维，binary 只需 10 维。
- **VQ-VAE codebook 参数量举例**：5 个 10 维向量，共 50 个参数。
- **口播/转写勘误**：
  - 语音转写中 "auto ender / autoenr" 均为 Auto-encoder；"lant representation / lant code" 为 latent representation / latent code；"ined / inbedding" 为 embedding。
  - "disriminator / finary classify" 为 Discriminator / binary classifier；"fin" 指 Discriminator 参数 $\phi$。
  - Part 1 中 "三角" 为「三玖」，"梁光春 / 两公春" 为另一位角色（PPT 上与耳机配对标「不是一對」的角色，即一花）；"一花" 为老师口中的另一角色名。
  - "d inform / 带" 为 Deep InfoMax（DIM）。
  - "sixel / skil" 为 Skip-thought；"quisl / quiixl" 为 Quick-thought；"in quarter" 为 inner product。
  - Part 3 中 "dientangle / d天狗" 为 disentangle；"余者 / 愚者 / 余泽 / 娱乐" 均为「语者（speaker）」；"领结变身器" 为柯南的领结变声器；"新人结一 / 新元结一" 为新垣结衣。
  - "inst normalization / inson normalization" 为 Instance Normalization；"adapive instant normalization / adive instant" 为 Adaptive Instance Normalization；"bech no / lay no" 为 Batch Normalization / Layer Normalization。
  - Part 4 中 "one paper / one hard vector" 为 one-hot（vector）；"finary vector / fin vector / finny vector" 为 binary vector；"comp feel so max" 为 Gumbel-Softmax；"BQBAE / VQBAE / bector contact variationational" 为 VQ-VAE（Vector Quantized Variational Auto-encoder）。
  - "语音面视 / 被电视" 为语音辨识；"离散" 在转写中多次作 "disquiet / disqui"，均指 discrete。
  - "report learning / re learning" 为 Reinforcement Learning；"synthetictatic passing tree" 为 syntactic parsing tree。
  - 转写稿中的部分中文例句（如苏门达腊、合肥）有识别误差，笔记中的摘要例子以 PPT 画面原文为准。
