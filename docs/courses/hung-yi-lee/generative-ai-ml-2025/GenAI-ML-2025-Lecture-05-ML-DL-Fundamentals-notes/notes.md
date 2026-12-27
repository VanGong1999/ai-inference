# 【生成式人工智能与机器学习导论 2025】第 5 讲：一堂课搞懂机器学习与深度学习的基本原理（案例：老师什么时候要下课）

> **讲者**：Hung-yi Lee（李宏毅）  
> **影片**：[YouTube `Taj1eHmZyWw`](https://www.youtube.com/watch?v=Taj1eHmZyWw)（约 2:24:08；媒体时长 ≈8647.55 s）  
> **课程页**：[GenAI-ML 2025 Fall](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall.php)  
> **官方投影片**：[BasicML.pdf](https://speech.ee.ntu.edu.tw/~hylee/GenAI-ML/2025-fall-course-data/BasicML.pdf)（课堂动画／板书以视频截图为准）  
> **Colab 范例**：[预测上课时长](https://colab.research.google.com/drive/1SFtkeDL9jp5LtaVsj-2JApsGpOltILi9?usp=sharing)  
> **前序**：第 0–4 讲讲过生成式 AI 的函数 \(f\)、结构与评估；**本讲只整理「如何用资料找出 \(f\)」的机器学习／深度学习基本原理**，贯穿案例是「根据李宏毅投影片预测这堂课要讲多久」。

**字幕说明**：YouTube **`zh-TW`**（`raw/lecture.zh-TW.srt`，课堂口播字幕）。专有名词、公式、数字以**课堂画面／官方 BasicML.pdf**为准；冲突标「以屏幕为准」。口播笔误与字幕错字见文末「数字核对与口播勘误」。

**语言**：全文 **简体中文**；屏幕繁体可保留引号或统一改写。英文术语、公式、代码、URL、官方名保留原文。

---

## 目录

1. [开场：机器学习和「老师什么时候下课」](#1-开场机器学习和老师什么时候下课)
2. [机器学习的 3+1 步骤总览](#2-机器学习的-31-步骤总览)
3. [步骤一：定义目标——Loss／MSE](#3-步骤一定义目标lossmse)
4. [步骤二：划定函数范围——Feature、Linear Model、Model](#4-步骤二划定函数范围featurelinear-modelmodel)
5. [步骤三：找 Loss 最低的函数——闭式解与 Loss Surface](#5-步骤三找-loss-最低的函数闭式解与-loss-surface)
6. [通用优化：Gradient Descent（梯度下降）](#6-通用优化gradient-descent梯度下降)
7. [Learning Rate、Batch、Epoch 与 SGD](#7-learning-ratebatchepoch-与-sgd)
8. [线性回归结果与「+1」Validation](#8-线性回归结果与1validation)
9. [诊断步骤一：训练／验证分布不匹配](#9-诊断步骤一训练验证分布不匹配)
10. [扩大函数集合：Piecewise Linear → ReLU → Neural Network](#10-扩大函数集合piecewise-linear--relu--neural-network)
11. [Optimization 失败：Local Minima、Saddle、从简单模型起步](#11-optimization-失败local-minimasaddle从简单模型起步)
12. [Overfitting：Lazy 函数、驾训班故事、范围不能太大](#12-overfittinglazy-函数驾训班故事范围不能太大)
13. [Test／Public／Private 与 Benchmark 幻觉](#13-testpublicprivate-与-benchmark-幻觉)
14. [Colab 实作全程：从 MSE 到 NN 预测本讲时长](#14-colab-实作全程从-mse-到-nn-预测本讲时长)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)

---

## 1. 开场：机器学习和「老师什么时候下课」

![标题与课程定位](slides/01_title.webp)

![机器学习：从资料找出函数](slides/02_ml_find_function.webp)

到第 4 讲为止，课程已经说明：**生成式 AI 的核心是一个函数 \(f\)**——输入未完成句子 \(x\)，输出下一个 Token \(f(x)\)。结构讲了很多，但**一直没讲 \(f\) 是怎么被找出来的**。

**透过资料找出一个函数的技术，统称为机器学习（Machine Learning）**。本讲分两段：先讲原理，再 Colab 实作。

虽然生成式 AI 要找的是语言模型，但同样技术可用在各式各样的函数上。本讲**故意不用语言模型当例子**，改用一个「莫名其妙」却人人关心的任务：

- **输入 \(x\)**：李宏毅老师做的一份投影片  
- **输出 \(y = f(x)\)**：若用这份投影片上课，老师会讲多久（分钟，一个数字）

![回归任务：预测上课时长](slides/04_regression_duration.webp)

输出是连续数字的任务，在机器学习里叫 **Regression（回归）**。有了这个函数，就可以把「现在这份投影片」丢进去，回答关键问题：**老师什么时候要下课？**

---

## 2. 机器学习的 3+1 步骤总览

![3+1 步骤示意图](slides/03_three_plus_one.webp)

老师把找函数的流程整理成 **三个主步骤 + 一个额外步骤（3+1）**：

1. **定义目标**：你要什么样的函数？用 **Loss（损失）** 把「好不好」写成可计算的量；越低越好。  
2. **划定候选范围**：不可能在「全世界所有函数」里搜；人类用 **Model（模型）** 划出一族带未知参数的函数。  
3. **在范围内挑最好的**：找使 Loss 最低的那组参数（**Optimization**；本讲主角是 **Gradient Descent**）。  
4. **（+1）Validation（验证）**：在真正 Test 之前，用模拟考资料检查是否真的泛化；不好就回头改前三步。

后文按课堂顺序，用「投影片 → 上课分钟」把每一步走完，并在 Validation 失败时逐项诊断。

---

## 3. 步骤一：定义目标——Loss／MSE

![用 ML 2021 各讲页数与时长算 MSE](slides/05_mse_on_ml2021.webp)

![Loss、Cost、Objective、Evaluation](slides/06_loss_objective.webp)

**怎么知道一个函数好不好？** 需要有标注资料：已知若干「投影片 → 真实上课时长」对。课堂先用 **机器学习 2021** 各讲：每讲有投影片页数与真实时长。

对第 \(i\) 堂课：模型预测 \(y^{(i)}\)，真实答案记为 \(\hat{y}^{(i)}\)（老师约定：**真实值加 hat**；教科书有时反过来，**符号只要自洽即可**）。希望预测接近真实，常用：

\[
L = \frac{1}{N}\sum_{i=1}^{N}\bigl(y^{(i)}-\hat{y}^{(i)}\bigr)^{2}
\]

这就是 **Mean Square Error（MSE，均方误差）**。课堂强调：

- 这是 **平方** 后再平均，所以数值「240」大约对应 \(\sqrt{240}\approx 15\) 分钟量级的误差，而不是「差 240 分钟」。  
- **Loss／Cost／Objective** 在训练语境常互换：都是「要压低的目标」。  
- **Evaluation Metric** 是最后评好坏的量；理想情况与训练 Loss 一致，但 Validation／Test 上也可能用别的 metric——若训练目标与真正评价不一致，步骤一会出问题（后文案例）。

**步骤一的工程含义**：你在训练资料上写下的目标，必须尽量贴近「你真正在乎、将来会用来验收」的目标；否则后面优化得再漂亮也是缘木求鱼。

---

## 4. 步骤二：划定函数范围——Feature、Linear Model、Model

![从投影片抽出 Feature](slides/07_features.webp)

![线性模型 y = w1 x1 + b](slides/08_linear_regression.webp)

机器不能直接「看懂」整份 PPT，人类要先把输入压成数字，叫 **Feature（特征）**。课堂举例：

| 符号 | 含义（课堂举例） |
|------|------------------|
| \(x_1\) | 投影片**页数** |
| \(x_2\) | 投影片**总字数**（后文发现应改成「每页平均字数」更好训） |
| \(x_3\) | 标题长度等 |
| \(x_4\) | 是否出现 "Learning" 等（0/1） |

最简模型（**Linear Regression**）：

\[
y = w_1 x_1 + b
\]

- \(w_1\)：**weight（权重）**，页数对时长的斜率  
- \(b\)：**bias（偏置）**，截距  

![函数集合：w1-b 平面上每一点是一个函数](slides/09_function_set.webp)

![更多 Feature／更复杂式子仍是「划范围」](slides/10_domain_knowledge_model.webp)

因为 \(w_1,b\) 未知，上式其实代表**一整族函数**。可画成二维平面：横轴 \(w_1\)、纵轴 \(b\)，**平面上每一点 = 一个具体函数**；整片区域 = **Function Set（函数集合）**。

你当然可以划别的范围，例如：

- \(y = w_1 x_1 + w_2 x_2 + b\)（再加总字数）  
- 甚至 \(y = w_1 x_1 + w_2 x_2 x_4 + w_3 x_3^2 + \cdots\)（交互项、平方等）  

**划哪一种，来自人类对任务的理解（domain knowledge）**。老师准备投影片时，常假设「大约一页讲一分钟」，因此相信页数与时长近似线性——这就是把先验放进**步骤二**。

**「Model」一词在 ML 里很混**：有时指「带未知参数的函数族（范围）」，有时指「已经定好参数的单个函数」。本讲多数时候 **Model = 你划定的函数范围**。真实世界的 \(x\!-\!y\) 关系可能极复杂，模型是人类选的「够用简化版」。

---

## 5. 步骤三：找 Loss 最低的函数——闭式解与 Loss Surface

![把各讲 x1 送进 f 再算 MSE](slides/11_loss_math.webp)

![argmin：找使 L 最小的 w1,b](slides/12_argmin.webp)

记号约定（课堂）：上标 \(i\) 表示第 \(i\) 堂课；\(x_1^{(i)}\) 为该讲页数；\(\hat{y}^{(i)}\) 为真实时长。把线性模型代入 MSE：

\[
L(w_1,b)=\frac{1}{N}\sum_{i=1}^{N}\bigl(w_1 x_1^{(i)}+b-\hat{y}^{(i)}\bigr)^{2}
\]

目标：

\[
w_1^{*},\,b^{*}=\arg\min_{w_1,b}\,L(w_1,b)
\]

![Loss Surface 谷底](slides/13_loss_surface.webp)

![Closed-form：w1≈1.67, b≈4.85](slides/14_closed_form_167.webp)

对只有两个参数的线性＋MSE，可画 **Loss Surface（误差曲面／等高线）**：谷底即最小 Loss。课堂／Colab 用网格暴力搜（或闭式解）得到约：

- \(w_1^{*}\approx 1.67\)，\(b^{*}\approx 4.85\)（口播／部分画面亦出现 \(b\approx 4.88\)，见勘误）  
- 训练资料上 \(L\approx 240\)  
- 即 \(y=1.67\,x_1+4.85\)；\(\sqrt{240}\approx 15\) → **大约 15 分钟量级的 RMSE**

**Closed-form Solution**：部分简单模型有解析解。但真实深度学习参数可达数十亿，**几乎都没有可用的闭式解**，需要通用数值法——**Gradient Descent**。

---

## 6. 通用优化：Gradient Descent（梯度下降）

![Gradient Descent 标题](slides/15_gradient_descent.webp)

![饿狼下坡：local vs global minimum](slides/16_gd_gaolan_local.webp)

精神（一维科普版，只看 \(w_1\)）：

1. 随机选起点 \(w_1^{(0)}\)。  
2. 左右各「试探一小步」，看哪边 Loss 下降；或更实际地：**算切线斜率**。  
3. 沿下降方向迈「一大步」，得到 \(w_1^{(1)},w_1^{(2)},\ldots\)。  
4. 当左右都不降／斜率≈0 时停下。

**缺陷立刻可见**：可能停在 **local minimum（局部最小）**，到不了 **global minimum（全局最小）**。课堂用「饿狼下坡」（一拳超人梗）画在 Loss 曲线上。

**真正实作不是左右踏步**，而是算：

\[
\frac{\partial L}{\partial w_1}
\]

- 斜率 **负** → 右低 → 往右走  
- 斜率 **正** → 左低 → 往左走  
- 斜率 **≈0** → 停  

![偏微分即切线斜率](slides/17_partial_derivative.webp)

![Learning rate 更新一步](slides/18_learning_rate_update.webp)

更新（一维）：

\[
w_1^{(t+1)}=w_1^{(t)}-\eta\,\frac{\partial L}{\partial w_1}\Big|_{w_1^{(t)}}
\]

**\(\eta\)：learning rate（学习率）**——步长系数。坡越陡（偏导越大）步越大；\(\eta\) 越大学得越「快」，但也越容易冲过头。

![两个参数同时更新](slides/19_two_params_gd.webp)

![Theta：把海量参数收成一个向量](slides/20_theta_billion.webp)

实际有 \(w_1\) 与 \(b\)：在 \((w_1^{(0)},b^{(0)})\) 算两者的偏导，合称 **gradient \(\mathbf{g}\)**，再

\[
w_1\leftarrow w_1-\eta\,g_{w_1},\qquad b\leftarrow b-\eta\,g_{b}
\]

更一般：把全部参数收成巨大向量 \(\boldsymbol{\theta}\)（语言模型可达十亿、百亿维），要解

\[
\boldsymbol{\theta}^{*}=\arg\min_{\boldsymbol{\theta}} L(\boldsymbol{\theta}),\qquad
\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\,\nabla L(\boldsymbol{\theta})
\]

**你通常不必手算梯度**：PyTorch／TensorFlow 等框架 **一行自动微分**。作业会示范；本讲原理课强调「会定 Loss、会定 Model、会跑 GD」即可。

---

## 7. Learning Rate、Batch、Epoch 与 SGD

![Learning rate 过大冲出地图／NaN](slides/21_lr_demo_nan.webp)

课堂在 Loss Surface 上演示（初始例如 \(w_1=1,\,b=15\)）：

- \(\eta\) **太大**：一步跨过山谷甚至飞出地图 → 参数爆炸 → **NaN**，训练毁坏。  
- \(\eta\) **太小**：谷底附近梯度本就小，再乘小 \(\eta\) → 几乎不动；可能误以为已收敛。  
- 同一问题：大了暴走、小了龟速——**learning rate 是最难调的超参数之一**。下周课会讲更好的优化技巧；本周结论是：**训练很难，别指望随手一个 \(\eta\) 就完美**。

### 为何引入 Batch？

全资料 Loss（记大 \(N\)）每次都要扫完全部样本才能算一次梯度。资料少（本例 ML2021 二十多堂课）还行；若是「整网爬下来的语料」则 **算一次真·全资料 \(L\) 不可行**。

![把资料切成一个个 Batch](slides/22_batch_split.webp)

![Epoch：看过所有 Batch 一次](slides/23_epoch_definition.webp)

做法：把 \(N\) 笔切成多个 **batch**，每批 \(B\) 笔（\(B\ll N\)）。用该 batch 的小 Loss \(L_k\) 估梯度并立刻更新参数，再换下一批。

- **1 Epoch** = 所有 batch 都看过一轮。  
- 一个 Epoch 内更新次数 ≈ \(N/B\)。  
  例：\(N=1000,\,B=100\) → 每 Epoch 更新 10 次。

![Full Batch vs Batch Size=1（SGD）](slides/24_full_vs_sgd.webp)

![Shuffle 后再切 Batch](slides/25_shuffle_batch.webp)

术语：

| 名称 | Batch size | 含义 |
|------|------------|------|
| **Full Batch** | \(B=N\) | 每 Epoch 只更新 1 次；梯度稳但慢 |
| **SGD（狭义）** | \(B=1\) | 每笔都更新；噪声大、路径歪斜，但同 Epoch 步数多 |
| **Mini-batch** | 中间值 | 实务最常见 |

课堂强调：**每个 Epoch 开始常 Random Shuffle**，避免「同一批资料永远绑在同一 batch」。路径会歪歪斜斜，但有时同样 Epoch 预算下能走到更低 Loss。**\(B\) 多大最好？没有万能答案，要自己试。**

---

## 8. 线性回归结果与「+1」Validation

![训练结果 MSE≈240 的散点](slides/26_result_linear_mse240.webp)

![Validation = 模拟考；Test = 大考](slides/27_validation_mock_exam.webp)

三步走完得到 \(y=1.67x_1+4.85\)，训练 MSE≈240（约 15 分钟误差）。**能不能直接拿去测「今天第五讲」？还不行。**

**+1：Validation（验证）**

- **Test**：真正大考（指考／会考）——机会少、不能乱试。  
- **Validation**：学校模拟考——考坏了可以回去重念、改策略。

课堂把 **本门课第 0–4 讲**（已上完、有真实页数与时长）当作 Validation Set，检验「用 ML2021 训出的直线」是否泛化。

![Validation 上 MSE 飙到约 1143](slides/28_val_mse_1143.webp)

把验证集页数（口播举例 27、35、97 等）代入，预测约 50、63、167……相对真实时长**系统性高估**；Validation MSE ≈ **1143**（约训练的 5 倍）。预期今天正式测试也会惨。**验证不好 → 必须回头检视步骤 1／2／3。**

---

## 9. 诊断步骤一：训练／验证分布不匹配

![蓝点 ML2021 vs 绿点本门课：分布不同](slides/29_blue_green_mismatch.webp)

![导论课页数多、单页时长短](slides/30_intro_vs_advanced.webp)

先怀疑步骤一：训练上优化的目标，是否等于验证上真正要的？

把 **ML 2021**（蓝）与 **GenAI-ML 2025**（绿）的「页数–时长」画在一起：**同样页数，绿点时长明显更短**——或说导论课要做更多页才能上到同样时长。

原因（课堂）：进阶课可「一页定理讲半小时」；**导论**怕放太多公式，必须多做页把观念讲清楚 → **单页分钟数更短**。在错误分布上做 optimization = 缘木求鱼。

![改用 GenAI 导论 2024 当训练资料](slides/31_switch_genai2024.webp)

![新直线 y=0.78x1+12.85；Val≈122](slides/32_result_078_122.webp)

**改训练资料**：改用名称也带「导论」的 **生成式 AI 导论 2024**，再训：

- \(y = 0.78\,x_1 + 12.85\)（导论课约 **0.78 分钟／页**）  
- Train Loss ≈ **71**  
- Validation Loss ≈ **122**（\(\sqrt{122}\approx 11\) 分钟量级）  

相较 ML2021→Val 上千，**train／val 已接近许多**。步骤一修好后，再问步骤二：函数范围是否太小？

---

## 10. 扩大函数集合：Piecewise Linear → ReLU → Neural Network

![想扩大 Function Set](slides/33_expand_function_set.webp)

![任意曲线可用分段线性逼近](slides/34_piecewise_linear.webp)

线性 \(y=w_1x_1+b\) 只是平面里一条直线族。若真实关系更弯，需要**更大的函数集合**。

课堂推导要点（一维）：

1. **任意曲线**可用 **Piecewise Linear（分段线性）** 逼近。  
2. 分段线性 = **一个常数** + 许多「山坡形」蓝色片段相加。  
3. 每个蓝色山坡 = 两个「只有一个转折」的绿色函数之组合。  
4. 绿色函数可写成：

\[
c\cdot\max(0,\,w_1 x_1+b)
\]

![ReLU：max(0, ·)](slides/35_relu_max0.webp)

![H 个 ReLU 加权求和](slides/36_nn_sum_relu.webp)

\(\max(0,z)\) 即 **ReLU（Rectified Linear Unit）**。于是：

\[
y = b + \sum_{i=1}^{H} c_i\,\max\bigl(0,\,w_{i1}x_1+b_i\bigr)
\]

只要 \(H\) 够大、参数合适，即可逼近任意（合理的）一维曲线——这是「神经网可以很强」的直观来源之一。

![多 Feature 进入同一套 ReLU](slides/37_multi_input_nn.webp)

![矩阵形式：x → Wx+b → σ → …](slides/38_matrix_nn.webp)

![Neuron、Hidden Layer、更深的网络](slides/39_neuron_layer.webp)

多 Feature（如再加 \(x_2\)）：每个 ReLU 前对 \(x_1,x_2\) 各乘不同权重再相加。向量／矩阵写法：

\[
\mathbf{a}=\sigma(W\mathbf{x}+\mathbf{b}),\qquad y=\mathbf{c}^{\top}\mathbf{a}+b'
\]

其中 \(\sigma\) 为逐元 ReLU。图上每个「圆」是一个 **Neuron**；一排是一个 **(Hidden) Layer**；叠很多层就是 **Deep Neural Network / Deep Learning**。

![Backpropagation 指针（细节留给往年录影）](slides/40_backprop_pointer.webp)

训练时要对所有参数算梯度——经典算法是 **Backpropagation**。本讲不展开公式：现代框架已内建；想推导可看老师往年录影（投影片留链，例如 `https://youtu.be/ibJpTrp5mcE` 等，以屏幕为准）。

---

## 11. Optimization 失败：Local Minima、Saddle、从简单模型起步

![NN 训练曲线：Train Loss 卡在 80](slides/41_nn_train_loss80.webp)

换「一个 Hidden Layer、\(H=100\)」的网络后，参数多到无法画 Loss Surface，只能画 **Loss Curve**（每个 Epoch／每次更新后的训练 Loss）。课堂 full-batch 跑上万 Epoch 后得到 Train Loss ≈ **80**。

**这不合理**：线性模型已能把 Train Loss 压到 ≈71，而线性函数族 **⊂** 该 NN 能表达的集合。更大集合上最优 Loss **不应高于** 小集合上的最优。出现 80 > 71 → **不是范围不够，而是步骤三 Optimization 没找好**。

![Local minima 与 Saddle Point](slides/42_saddle_point.webp)

GD 常见坑：

- **Local minima**  
- **Saddle point（鞍点）**：梯度≈0 但不是谷底（像马鞍／平台），不知往哪走  
- **梯度太小**：Loss 降极慢，你以为收敛就停了，也许再训几天会突然下降——**永远难以判断该停还是该等**

![先做小模型建立 Loss 下界直觉](slides/43_start_small_model.webp)

![暴调 learning rate／epoch／batch size](slides/44_tune_hyperparams.webp)

**实务建议（课堂）**：

1. **先从简单模型做起**（如线性）。线性容易优化，Train Loss≈71 变成「大模型至少该打到的下界」。  
2. 若 NN 的 Train Loss **高于** 该下界 → 先修 Optimization（调 \(\eta\)、epoch、batch、初始化……），**不要急着把网络再加大**。  
3. 「范围不够」vs「优化失败」要靠对问题的理解与对照实验分辨。  
4. 改进优化 ≈ **暴调 hyperparameters**（learning rate、epoch 数、batch size 等）。

另：直接把「总字数」当 feature 可能尺度怪异、难训；改成 **每页平均字数** 后 Train Loss 可显著下降（课堂提到可到约 **22**）——见下一节与 Overfitting。

![平均字数 Feature](slides/45_avg_chars_feature.webp)

---

## 12. Overfitting：Lazy 函数、驾训班故事、范围不能太大

![Train 22 但 Val≈1300：Overfitting](slides/46_overfit_val1300.webp)

线性：Train≈71，Val≈122。NN＋更好 feature：Train≈22，**Val≈1300**——训练越好、验证越炸。

**当 Training Loss 与 Validation Loss 出现巨大鸿沟时，称为 Overfitting（过拟合）。**

![Lazy 函数：训练集答对、别处输出 0](slides/47_lazy_function.webp)

思想实验：若 Function Set =「世界上一切函数」，训练点只有三笔时长 10／20／30。可构造 **\(f_{\text{lazy}}\)**：

- 输入恰好是这三份训练投影片 → 输出正确时长  
- 其它从未见过的投影片 → 一律输出 0  

训练集 Loss=0，完全合法；验证集则灾难。范围越大，越容易选到这种「死记训练资料」的函数。理论分析老师指向 **ML 2022** 录影（投影片链，以屏幕为准）。

![驾训班贴纸：只在同一场地有效](slides/48_overfit_driving.webp)

![范围不能太小也不能太大](slides/49_range_not_too_big.webp)

类比：驾训班倒车入库，有人看后照镜对齐场边**贴纸**打方向——同一场地验证很准，换场地就不会开。这就是过拟合。

因此步骤二的范围：

- **太小**：好函数不在集合内，Train／Val 都差  
- **太大**：易过拟合，Train 很好、Val 很差  

怎么划？需要在「训练三步 ↔ Validation」之间**反复迭代**；下周课再深入。也可能在训练过程中监控 Val Loss，在 Val 最低点早停（见 Colab）。

![每个 Epoch 结束量 Validation Loss](slides/50_early_stop_val_curve.webp)

---

## 13. Test／Public／Private 与 Benchmark 幻觉

![Testing vs Validation](slides/51_test_vs_validation.webp)

![SQuAD：模型分数超过人类？](slides/52_benchmark_squad.webp)

真正的 **Test** 应尽量只测极少次。但公开 **Benchmark** 往往存在很久，社群可反复提交 → 实质变成「可多次验证」，终究可能 **overfit 到测试集**。课堂举 **SQuAD**（约 2019）：BERT Exact Match ~87%，人类 ~86.8%——不等于当时模型真比人会阅读，而是榜上数字被刷出来。

![Public Set / Private Set](slides/53_public_private.webp)

竞赛／本课作业常见设计：

- 自训资料中切 **Validation**（你爱跑多少次都行，但可能 overfit 自己的 val）  
- 官方测试再拆 **Public**／**Private**  
  - Public：可见分数，但**每日上传次数有限**（有限期作业 → 有限次验证）  
  - Private：最终见真章，通常只能选少数模型测 → **接近真实一次机会的 Test**

口播类比：鬼灭里鬼可无限再生、人类一刀致命——模型可反复试错，人类榜上分数常是「只考一次」。

---

## 14. Colab 实作全程：从 MSE 到 NN 预测本讲时长

![进入实作：任务重申](slides/54_colab_task.webp)

![资料：ML2021、GenAI2024、本课 0–4 讲](slides/55_colab_data.webp)

官方范例：  
https://colab.research.google.com/drive/1SFtkeDL9jp5LtaVsj-2JApsGpOltILi9?usp=sharing  

资料（老师**人工**统计；曾试 ChatGPT agent 但答案乱，最后手标）：

- **ML 2021**：各讲页数、时长、（后文）字数  
- **生成式 AI 导论 2024**：同上  
- **本门 2025 第 0–4 讲**：当 Validation（后正式用「今天」当 Test）

### 14.1 定义 MSE 与烂模型基线

![MSE 函数代码](slides/56_colab_mse.webp)

```text
MSE(y_pred, y_true) = mean( (y_pred - y_true)^2 )
```

先用随机预测当「烂模型」算 MSE，确认函数可跑。

### 14.2 暴力搜 Loss Surface

![网格搜索 Closed-form／谷底](slides/57_colab_closed_form.webp)

在凭直觉的网格上穷举（例：\(w_1\in[0,3]\) 取 100 点，\(b\in[0,20]\) 取 300 点），画 3D／等高线。谷底约 **\(w_1=1.67,\,b=4.88\)（或 4.85），Loss≈240**——与原理段一致。曲面像深峡谷，谷底仍有缓坡。

### 14.3 手写 Gradient Descent（Full Batch）

![GD 循环：算梯度、更新、记 history](slides/58_colab_gd.webp)

要点（课堂代码逻辑）：

1. 初始如 \(w_1=1,\,b=15\)；记录 `w1_history / b_history / loss_history`。  
2. 设 \(\eta\)（例先试 0.0018）、`epochs`（先试 100）。  
3. 每 Epoch：先用当前参数算 \(y_{\text{pred}}\)，再

\[
g_{w_1}=\frac{2}{N}\sum_i (y_{\text{pred}}^{(i)}-\hat{y}^{(i)})\,x_1^{(i)},\quad
g_{b}=\frac{2}{N}\sum_i (y_{\text{pred}}^{(i)}-\hat{y}^{(i)})
\]

（具体系数以屏幕／你实作的推导为准；框架里通常对 `mean` 自动反传。）  
4. \(w_1\leftarrow w_1-\eta g_{w_1}\)，\(b\leftarrow b-\eta g_{b}\)。  

观察：

- \(\eta=0.001\) 量级偏大 → 参数与 Loss **爆炸／NaN**  
- 改小到 \(10^{-4}\) → 能跑，但 100 Epoch 可能只到 Loss≈263（距 240 仍有距离）  
- 加 Epoch 到 1e4：缓慢靠近，但大 \(\eta\) 又会飞——呼应原理段「又急又怕」

### 14.4 Mini-batch + Shuffle

![Batch 训练路径歪斜但同 Epoch 步数多](slides/59_colab_batch.webp)

内层按 batch 累加梯度（sum 只在 batch 内，\(N\to n_{\text{batch}}\)）；Epoch 外层先 shuffle。Batch 小时路径歪，但同一 Epoch 更新多次；课堂示例可较快把 Loss 压到 100 以下（相对 full-batch 单次更新后仍约 450 的对比）。

Validation（ML2021 训练 → 2025 val）：Loss 仍可到约 **1000** 量级 → 换 **2024 导论** 再训 → Val 约 **350** 量级，好转但仍不理想。

再试 **两输入线性**（页数＋总字数）：\(\eta\) 需再降，否则 NaN；总字数尺度差，训很慢。改 **平均字数** 后稳定许多，Train 再降一点。

### 14.5 手写浅层 NN + Adam + 早停 → 测试本讲

![NN 与最终测试](slides/60_colab_nn_end.webp)

- 定义含 ReLU 的网络；`cache` 供反传（测试推理可不需）。  
- Hidden size 例：**100**；\(W\in\mathbb{R}^{100\times 2}\) 等由形状决定。  
- 纯 GD + 随意初始化：Train Loss 常卡在 85／200+，**每次随机初始化结果不同**。  
- 课堂被迫提早用 **Adam**（动态、按参数的学习率；细节留下周）＋较好初始化 → Train 可到约 **21**。  
- 直接 Val → 又到 **~1300（过拟合）**。  
- 训练中同时记 Val Loss：曲线 **先降后升**；最低约在 **Epoch 23**，Val Loss ≈ **11.x**（约 3 分钟量级误差）。  
- **早停**：只训到该 Epoch，再进 Test。

**今日课堂作为 Test（口播数字，以屏幕为准）**：

| 项目 | 数值 |
|------|------|
| 第一段上课 | 约 14:23–15:25 叙事中整理为 **62 分钟**（不计休息／跑 Colab） |
| 第二段 | 15:35–16:20 → **45 分钟** |
| 合计真实时长 | **107 分钟** |
| 投影片页数 | **84** |
| 总字数 | **3388** |

把 \((84,\,3388)\)（或平均字数特征，以 Colab 为准）送入早停后的网络：**预测恰好 107**。老师说**没有作弊塞答案，纯粹运气好**，然后下课。

---



---

## 附录 A：Loss 代入与两参数 Gradient 公式（课堂板书级）

设训练资料 \(\{(x_1^{(i)},\hat{y}^{(i)})\}_{i=1}^{N}\)，模型 \(y^{(i)}=w_1 x_1^{(i)}+b\)。

\[
L(w_1,b)=\frac{1}{N}\sum_{i=1}^{N}\bigl(w_1 x_1^{(i)}+b-\hat{y}^{(i)}\bigr)^{2}
\]

对 \(w_1\)、\(b\) 求偏导（把平方打开或用链式法则；系数因「先 mean 再平方」或「先平方再 mean」以及是否写成 \(\frac{1}{2N}\) 会差常数倍，**实作以你的 Loss 定义为准**，自动微分会一致）：

\[
\frac{\partial L}{\partial w_1}
=\frac{2}{N}\sum_{i=1}^{N}\bigl(y^{(i)}-\hat{y}^{(i)}\bigr)\,x_1^{(i)},
\qquad
\frac{\partial L}{\partial b}
=\frac{2}{N}\sum_{i=1}^{N}\bigl(y^{(i)}-\hat{y}^{(i)}\bigr)
\]

更新：

\[
w_1\leftarrow w_1-\eta\frac{\partial L}{\partial w_1},\qquad
b\leftarrow b-\eta\frac{\partial L}{\partial b}
\]

**Mini-batch**：把上面的 \(N\) 换成当前 batch 大小 \(n_B\)，求和只对该 batch。这就是课堂「式子几乎一样，只是 summation 范围变了」的全部差别。

**多参数 \(\boldsymbol{\theta}\)**：\(\boldsymbol{\theta}\leftarrow\boldsymbol{\theta}-\eta\nabla_{\boldsymbol{\theta}}L\)；\(\nabla L\) 由框架反传得到。

---

## 附录 B：Piecewise Linear → 两个 ReLU → 网络的拼装步骤

课堂板书顺序（一维 \(x_1\)）：

1. 目标曲线（红）用折线逼近。  
2. 每一段斜线，用一个「先平、再斜、再平」的蓝色山坡去对齐：**转折点落在该段两端，斜率等于该段斜率**。  
3. 若干蓝色山坡 **加一个常数** = 整条分段线性。  
4. 每个蓝色山坡 = **两个绿色单转折函数** 的加减组合。  
5. 绿色函数通式：\(c\cdot\max(0, w x_1+b)\)。  
   - \(w,b\) 决定转折位置与斜率；  
   - \(c\) 的正负决定往上折还是往下折。  
6. 于是任意（可逼近的）曲线 ≈  

\[
y=b+\sum_{i=1}^{H}c_i\max(0,w_{i1}x_1+b_i)
\]

7. 图像化：每个 \(\max(0,\cdot)\) 砖块叫 **ReLU neuron**；\(H\) 个并排是一层 Hidden Layer；输出再线性组合成 \(y\)。  
8. 输入改为向量 \(\mathbf{x}=(x_1,x_2,\ldots)\)：第一层变成矩阵乘 \(W\mathbf{x}+\mathbf{b}\) 再逐元 ReLU——**没有新魔法，只是把「人类想加的 feature」接进同一套加权求和**。  
9. **Feature Selection**：作业里常要自己选哪些输入；课堂提醒「标题长度」未必与上课时长有关，而「页数」「每页信息密度（平均字数）」更合理。

**深度**：把一层的输出再送入下一层同样的「线性＋ReLU」，函数集合更大，也更难优化、更容易过拟合——这就是 deep learning 的能力与代价。

---

## 附录 C：Validation 诊断树（本讲实际走过的路）

```text
Val 很差？
├─ 查步骤一：Train 目标 / 资料分布 是否等于 Val 上真正要的？
│    └─ 本讲：ML2021（专业课）≠ GenAI 导论 → 换 2024 导论资料
├─ 查步骤二：范围太小？（Train 也高）或太大？（Train 很低 Val 爆炸）
│    ├─ 太小：加 feature、换 NN／更大 H
│    └─ 太大／过拟合：缩小模型、早停、正则、更多资料、别死盯 Val 暴搜
└─ 查步骤三：Train 相对「简单模型下界」是否异常偏高？
     └─ 本讲：NN Train 80 > 线性 71 → 先调优化／Adam／初始化，而非再加大
```

**模拟考隐喻再强调一次**：Val 可以考很多次；每次根据 Val 改模型，都在消耗「泛化信誉」。Public 限次、Private 一次，是把这件事情制度化。

---

## 附录 D：Colab 超参数与现象速查（口播／演示）

| 阶段 | 设定／现象 | 结果意向 |
|------|------------|----------|
| 网格搜 | \(w_1\in[0,3]\times100\)，\(b\in[0,20]\times300\) | 最小约 240 @ (1.67, 4.88) |
| GD | 初值 (1, 15)；\(\eta\sim10^{-3}\) | 易爆炸 |
| GD | \(\eta\sim10^{-4}\)，epochs 100→1e4 | 缓慢接近 240，仍可能停在缓坡 |
| Mini-batch | shuffle + 较小 \(B\) | 路径歪，同 Epoch 更多更新，示例可 <100 Loss |
| 换 2024 资料 | 同代码换 X_train | Train≈78 量级；Val 从 ~1000 → ~350 |
| 双特征总字数 | 需更小 \(\eta\) | 易 NaN；平均字数后稳定 |
| NN H=100 | 裸 GD | Train 常 80–200+，依赖初始化 |
| +Adam 等 | 动态 \(\eta\) | Train≈21；Val≈1300（过拟合） |
| 监控 Val | 每 Epoch 记 Val | 最低约 Epoch 23，Val≈11 |
| Test | (84 页, 3388 字) | 预测 107＝当场真值 |

老师强调：作业请用 **PyTorch 等框架**；课堂手写 NN／反传「不值得当范本」，只为让你看见 GD 与过拟合长什么样。


## 15. 工程经验

1. **先写清 3+1，再写代码**：Loss 是否真是你要的？Feature／Model 是否嵌入了可靠的 domain knowledge？优化失败时有没有更简单模型的 Train Loss 当下界？Val 不好时按 1→2→3 逐项排查，而不是只加深网络。  
2. **资料分布匹配优先于模型炫技**：ML2021→导论课是经典 train／test mismatch；同名「导论」的 2024 资料立刻让 Val 从上千掉到百级。  
3. **Feature 工程仍关键**：总字数 vs **每页平均字数**——尺度与语义都更合理，既利 GD 稳定，也常降 Train Loss；但更强模型＋更好特征也可能 **更过拟合**，必须看 Val。  
4. **Learning rate 与数值稳定**：过大 → NaN；过小 → 假收敛。多特征／NN 时旧 \(\eta\) 往往直接失效，要重新搜；进阶用 Adam 等自适应方法（下讲）。  
5. **Batch／Shuffle 是算力与方差的折中**：Full batch 稳但每 Epoch 一步；小 batch 噪声大但步数多。没有万能 \(B\)。  
6. **从可优化的小模型建立「信仰下界」**：线性 71 说明 NN 若 Train>71 先修优化，而非加宽加深。  
7. **Overfitting 的操作定义**：Train≪Val 且差距离谱时，缩小范围、加资料、正则／早停、减少暴搜 Val 的次数。  
8. **Benchmark／Public 榜会被刷**：作业用 Public 限次 + Private 一次，降低「测到过拟合」。  
9. **框架自动微分 ≠ 理解 Loss／Model**：手写一次 MSE 线性 GD／浅层反传，有助于 debug「为什么是 NaN／为什么降不动」。  
10. **测试集洁癖**：真正 Test（本讲末 107 分钟那场）尽量少碰；调参只看 Val；早停的 Epoch 也是在 Val 上选的，仍有轻微偏置——Private 思想要记住。

---

## 16. 数字核对与口播勘误

| 项目 | 记录 | 说明 |
|------|------|------|
| 影片时长 | 约 2:24:08（≈8647.55 s） | `yt-dlp`／`ffprobe` |
| 字幕 | YouTube `zh-TW` | 非课程方单独发布的专业校对稿；口误／同音字多 |
| \(b^{*}\) | 投影片常见 **4.85**；Colab 口播网格搜 **4.88** | 网格分辨率导致；**以你复现 Colab／闭式解为准** |
| 训练 MSE（ML2021 线性） | ≈**240** | 与 \(\sqrt{240}\approx15\) 分钟叙述一致 |
| Val MSE（ML2021→本课） | ≈**1143** | 口播「超过一千／五倍」 |
| 2024 导论线性 | \(y=0.78x_1+12.85\)；Train≈71；Val≈122 | 屏幕公式为准 |
| NN Train 失败例 | ≈80（>71） | 用来论证优化失败 |
| Overfit 例 | Train≈22，Val≈1300 | 数量级以口播／画面为准 |
| 早停 | Epoch≈23，Val≈11.x | Colab 段 |
| Test | 页数 84、字数 3388、真值 107、预测 107 | 老师称运气好 |
| 字幕错字例 | 「Turning the loss」→ Training Loss；「座位」→ 作业；「神经／神经」混用；「爆条」→ 爆调 | **以屏幕与上下文纠正** |
| 时间口播 | 「2 点 25／3 点 35／4 点 20」等 | 现场墙钟；整理成 62+45=107；若与录影墙钟差几分，**以老师当场宣布的 107 为准** |
| Backprop／Adam 细节 | 本讲只点名 | 完整推导见往年链与「下週」优化课 |

**未清晰处**：部分远景 Colab 字体偏糊；关键数字已与 BasicML.pdf 及口播交叉核对。动画过程（GD 轨迹、饿狼、分段线性叠加）以 `slides/` 中视频截帧为准，**不要用 PDF 静态页替换理解动画**。

---

## 附：本讲一张图记住

**机器学习 = 用资料找函数 \(f\)**。  
**3 步**：定 Loss → 定 Model（函数集合）→ Optimize（多为 GD）。  
**+1**：Validation；失败则改资料／特征／范围／优化，并提防 **Overfitting**。  
**贯穿案例**：投影片特征 → 预测李宏毅下课时间；Colab 最终「运气好」猜中 107 分钟。

