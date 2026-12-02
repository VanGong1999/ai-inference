# 重点回顾

按章节把整门课的主线收束如下。细节、代码和截图见各章笔记；实践建议见 [工程经验汇总](06_engineering_tips.md)。

## 第 0 章 基础

- 机器学习 / 深度学习把数据变成张量，用模型学模式。PyTorch 是面向这种工作的深度学习框架。
- 张量有 `shape`、`dtype`、`device`、`requires_grad`。默认常是 `float32`。常见错误：类型、形状、设备。
- 矩阵乘法要内维对齐；`reshape` / `view`、`squeeze` / `unsqueeze`、`permute` 和索引会反复用到。
- 可复现性靠 `torch.manual_seed`（注意：它不管 sklearn）。与设备无关：有 CUDA 用 GPU，否则 CPU；和 NumPy 交互时张量要先在 CPU 上。

## 第 1 章 工作流

- 数据 → 模型（`nn.Module` + `forward`）→ 损失和优化器 → 训练 / 测试循环 → 评估 → 保存 / 加载。
- 线性回归例子里，真实参数是 weight=0.7、bias=0.3；模型从随机值出发，靠梯度下降和反向传播靠近它们。
- 训练：`train()`，前向，算损失，`zero_grad`，`backward`，`step`。测试：`eval()` + `inference_mode()`。
- 推荐保存 `state_dict`。V2 用 `nn.Linear` 代替手写参数，是更常见的写法。模型和数据必须在同一设备上。

## 第 2 章 分类

- 二分类 / 多分类 / 多标签不同。输出是概率，不是「绝对就是某类」。
- 二分类：logits → Sigmoid → 0.5 为界变成标签，损失常用 `BCEWithLogitsLoss`。多分类：Softmax + `argmax`，损失常用 `CrossEntropyLoss`。
- 只有线性层分不开圆环（决策边界是直线，约 50%）。加上 ReLU 等非线性后，边界可以弯曲。排障时先在已知能做的小问题（直线回归）上试。
- 准确率适合类别较平衡的情况；否则看精确率、召回率、F1、混淆矩阵。

## 第 3 章 计算机视觉

- `torchvision` + Fashion-MNIST + `DataLoader`（batch 常 32）。
- 基准：`Flatten` + 线性层。加上 ReLU 的 MLP **不一定**赢过基准。
- CNN（TinyVGG 风格：卷积块 + 池化）更能利用空间结构，通常更好。用 dummy 输入核对形状。混淆矩阵看易混类别。保存最好模型并验证加载结果。

## 第 4 章 自定义数据集

- Food Vision Mini：披萨 / 牛排 / 寿司。目录按 `train/类名` 排好就用 `ImageFolder`，否则自己写 `Dataset`。
- 训练可做数据增强，测试一般不做随机增强。数据少时要画损失曲线，警惕过拟合。
- 对真实照片预测时，预处理、形状和设备必须与训练一致。

## 第 5 章 走向模块化

- 把稳定的笔记本代码拆成 `data_setup.py`、`model_builder.py`、`engine.py`、`utils.py`、`train.py`，用 `python going_modular/train.py` 训练。
- 先探索，再模块化。可用 `%%writefile` 和（课外）`argparse`。

## 建议你怎么用这份笔记

1. 按章节顺序读，遇到加粗的先记牢，再看周围的过程和代码。
2. 打开对应时间戳的 `slides/` 截图对照。
3. 自己在 Colab 里把代码跑一遍（If in doubt, run the code）。
4. 做 learnpytorch.io 和仓库 `extras/exercises` 里的练习，先不看 `solutions`。
5. 工程经验章可以当作「上工前速查」。
