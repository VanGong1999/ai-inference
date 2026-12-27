# 从莎士比亚文本搭出 GPT

**要做的模型**　输入一串字符，输出下一个字符的概率分布。把抽出的字符接回输入，重复这个过程，就能写出有角色名、换行和台词格式的文本。连续两次用同一提示得到不同回答，在抽样生成下是正常现象。先把字符模型搭对，再考虑对话助手所需的后训练。[Andrej Karpathy 原课](https://www.youtube.com/watch?v=kCc8FmEb1nY)

## 1. 从一行文本得到多个训练问题

Tiny Shakespeare 是约一百万个字符的单一文本流。把所有字符去重并排序，得到 65 项词表，空格、换行、标点和大小写都各占位置。用两张互逆的表把字符映射到整数、把整数映射回字符。第一项验收是原文经 encode 再 decode 后逐字符相同。字符词表小、好调试，但相同内容占更长的序列；子词分词把常见片段并为一个 token，代价是词表和输出层变大。不同粒度下的每 token 损失不可直接横比。[读数据与分词 07:57](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=477s)

先将 token 流按先后分为约 90% 的训练段和 10% 的验证段，再分别取窗口。若先产生大量相邻滑窗再随机分组，两个集合可能有几乎相同的样本。假设取到连续四个字符 A B A C，令 T=3，输入是 A B A，标签整体右移一格，为 B A C。一行就提供三个监督信号：

| 输出位置 | 模型此处可见的输入 | 正确的下一个字符 |
| --- | --- | --- |
| 0 | A | B |
| 1 | A B | A |
| 2 | A B A | C |

训练时三个位置可以并行计算，各自的信息边界由掩码保证。B 个随机起点给出形状均为 (B,T) 的输入和标签，一步有 B×T 个分类问题。要构造最后一个标签，每个起点需留出 T+1 个 token。生成时后一个字符尚未出现，只能把本轮抽到的结果追加后再走一步。[取窗口与组批 14:32](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=872s)

## 2. 先跑通一个只能看上一个字符的基线

Bigram 模型是一张 V×V 的可训练表。用当前字符 ID 查一行，得到下一字符的 V 个分数（logits）。同一个 A 出现在上表第 0 和第 2 个位置，Bigram 会给出完全相同的分布。开发时先用这个局限明确、容易检查的模型联通读取、损失、优化和生成四个环节。

| 步骤 | 输入 → 输出 | 检查方法 |
| --- | --- | --- |
| 查表 | (B,T) → (B,T,V) | 最后一个轴覆盖所有可能的下一个字符 |
| 算交叉熵 | logits 展为 (B×T,V)，标签展为 (B×T) | 直接传未归一化分数。若 65 类严格均匀，平均负对数概率为 ln(65)≈4.17；随机初始化可偏离此值 |
| 更新 | 清梯度 → 反向传播 → AdamW 更新 | 在固定小样本上反复训练应能下降。换到独立验证段再判断泛化 |
| 生成 | 最后位置的 logits → softmax → 按概率抽样一个 ID → 拼回输入 | 只取最后一个时间位置；若总取最大值，观察到的是贪心解码的行为 |

讲者先在 Notebook 打印切片和形状，再迁移到脚本，将超参数、设备和随机种子集中管理。估计 train/val loss 时切换到 eval 模式、关闭梯度、平均多个批次，然后切回 train。eval 负责改变 dropout 等模块的行为，关闭梯度负责减少计算图开销，两者各有用途。[基线与生成 22:16](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=1336s) · [训练脚本 38:02](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2282s)

## 3. 手算一次注意力，再把均匀权重变成可学习权重

若每个字符能读取之前位置的向量，两个 A 就可能获得不同的上下文。先不用任何学习参数，令单通道输入是 2、4、9。每个位置取“截至自己”的平均，得到 2、3、5。嵌套循环可以逐位置求均值，也可以用下图的一次矩阵乘法算完：

    可见位置的等权重          各位置的值      输出
    [  1     0    0  ]        [ 2 ]         [ 2 ]
    [ 1/2   1/2   0  ]    ×   [ 4 ]     =   [ 3 ]
    [ 1/3   1/3  1/3 ]        [ 9 ]         [ 5 ]

得到这个权重矩阵有两条等价路径。其一是全 1 矩阵取下三角，除以各行的行和。其二是从全 0 分数开始，把严格上三角填成负无穷，再沿最后一维做 softmax。后者给学习留下了入口：把可见位置原本的零分替换成内容相关分数即可。若先 softmax 再简单清零，被删掉的位置已经占去了概率质量。[平均与矩阵乘法 42:13](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=2533s) · [引入 softmax 54:48](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3288s)

**单个头的计算**　从同一批隐藏向量 X 分别投影出 Q、K、V。Q 表示当前位置想找什么，K 表示候选位置用什么特征被找到，V 表示该位置实际提供的信息。形状和方向比记住缩写更重要：

    X (B,T,C)
      ├─ Q (B,T,d) ─┐
      ├─ K (B,T,d) ─┴─ Q @ Kᵀ / √d → (B,T,T)
      │                    ↓ 屏蔽未来，逐行 softmax
      └─ V (B,T,d) ───── 权重 @ V → (B,T,d)

转置只交换 K 的时间轴与通道轴，批内不同样本之间没有通信。若 Q、K 的各分量近似独立、零均值、单位方差，d 项点积之和的方差约为 d。除以 √d 可让初始化时分数的尺度稳定，避免 softmax 过早接近独热、梯度很小。注意力还需要位置线索：本课给每个位置学习一个向量，加到 token embedding 上，才能在内容之外区分相对输入顺序中的位置。[位置嵌入 1:00:19](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3619s) · [自注意力 1:02:03](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=3723s) · [缩放原因 1:16:57](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=4617s)

## 4. 组装完整的 decoder-only Transformer

    字符 ID → 字符嵌入 + 位置嵌入 → 重复 L 个 Block → LayerNorm → 线性层 → 词表分数
                                      │
                                      ├─ x ← x + 多头因果注意力(LayerNorm(x))
                                      └─ x ← x + 前馈网络(LayerNorm(x))

| 部件 | 怎样实现 | 解决的问题 |
| --- | --- | --- |
| 多头注意力 | 每个头单独计算注意力；拼接输出，再线性投影回 C。H 个等宽头要求 C 能整除 H | 同一位置能够沿不同的权重分布读取历史内容 |
| 前馈网络 | 对每个位置独立做 C → 4C → C 的 MLP，中间用 ReLU | 注意力在位置之间交换信息，MLP 在一个位置的通道内处理信息 |
| 残差 | 两个子层各自将输出加回输入，前后形状相同 | 深层网络能沿加法路径传递信号和梯度，子层只需学习对已有表示的修改 |
| LayerNorm | 对每个样本、每个 token 的 C 个通道归一化，再用可学习缩放和平移；本课放在子层入口 | 保持各层输入尺度稳定。BatchNorm 的统计维度不同 |
| Dropout | 训练时随机丢弃部分注意力或投影、前馈支路输出，评估时关闭 | 模型扩大后训练和验证损失开始拉开，可用来抑制过拟合 |

原 Transformer 为翻译设计：编码器能看完整源句，解码器对目标句使用因果自注意力，还能通过交叉注意力读取编码器输出（Q 来自解码端，K/V 来自源端）。莎士比亚续写只用因果解码器。nanoGPT 把多个头并到 (B,H,T,d) 里一次计算，数学上等价于课堂逐头循环后拼接。它使用 GELU 等细节以适配 GPT 权重。[多头和前馈 1:22:01](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=4921s) · [残差与归一化 1:26:51](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=5211s) · [编码器与解码器 1:42:45](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=6165s)

## 5. 看损失也要读样本

课堂中 Bigram 的损失约 2.5，单头注意力约 2.4，继续加入多头、前馈与残差后验证损失约 2.08。最终配置 B=64、T=256、C=384、6 头、每头 64 维、6 层、dropout=0.2，约一千万参数，验证损失约 1.48。讲者报告在 A100 上跑了约 15 分钟。多项设置和训练时长同时变化，这些数字能说明实现逐步变得有效，不能用于精确归因每个模块的收益。生成样本学会了角色名和台词形式，长段语义仍不连贯。[扩模与样本 1:37:51](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=5871s)

预训练的目标是续写文档。要得到助手行为，讲者以当时公开的 InstructGPT 路线说明后续步骤：人写指令及理想回答做监督微调；对同一提示下的多个回答收集人工偏好，用排序数据训练奖励模型；再以奖励信号优化策略，课程提到 PPO。这些数据和目标决定了“按要求回答”的行为，字符级预训练没有提供这些监督。[预训练与后训练 1:48:59](https://www.youtube.com/watch?v=kCc8FmEb1nY&t=6539s)

## 6. CPU 小实验：给模型两个完全相同的 A，看它能否预测不同的后继

以下是整理者编写的缩小实验。在装有 PyTorch 的 Python 环境中整段运行。训练文本反复出现 ABAC。只看前一个字符时，两个 A 无法区分；看到历史后，B 后面的 A 应接 C，C 后面的 A 应接 B。代码同时检查因果边界和学习效果。重复语料只用来验证机制。

```python
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(7)
torch.set_num_threads(1)
alphabet = "ABC"
stream = torch.tensor([alphabet.index(ch) for ch in "ABAC" * 64])
T, C = 8, 16

class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(3, C)
        self.position = nn.Embedding(T, C)
        self.norm1 = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.norm2 = nn.LayerNorm(C)
        self.ff = nn.Sequential(nn.Linear(C, 4*C), nn.ReLU(), nn.Linear(4*C, C))
        self.readout = nn.Sequential(nn.LayerNorm(C), nn.Linear(C, 3))
        self.register_buffer("visible", torch.ones(T, T, dtype=torch.bool).tril())

    def forward(self, ids):
        n = ids.size(1)
        x = self.token(ids) + self.position(torch.arange(n, device=ids.device))
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        scores = (q @ k.transpose(-1, -2)) / (C ** 0.5)
        weights = scores.masked_fill(~self.visible[:n, :n], float("-inf")).softmax(-1)
        x = x + weights @ v
        x = x + self.ff(self.norm2(x))
        return self.readout(x)

model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
for step in range(200):
    indices = torch.randint(len(stream) - T, (16, 1)) + torch.arange(T)
    logits = model(stream[indices])
    loss = F.cross_entropy(logits.flatten(0, 1), stream[indices + 1].flatten())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    # ABAC 与 ABAB 只在末位不同。前 3 个位置的全部分数应一致。
    a, b = torch.tensor([[0, 1, 0, 2]]), torch.tensor([[0, 1, 0, 1]])
    torch.testing.assert_close(model(a)[:, :3], model(b)[:, :3])
    for prompt, expected in [("ABA", "C"), ("ACA", "B")]:
        ids = torch.tensor([[alphabet.index(ch) for ch in prompt]])
        answer = alphabet[model(ids)[0, -1].argmax().item()]
        print(prompt, "→", answer)
        assert answer == expected
```

这里用贪心选择使检查可重复。要观察课堂的随机生成，把最后一步改成对最后一行做 softmax 后用 multinomial 抽一个 ID，追加到序列，下一次仅送入最后 T 个 token。再想一步：即使模型学会了周期，窗口第一个位置碰到 A 时也不知道前一个字符是 B 还是 C，所以整批交叉熵不一定降为零。
