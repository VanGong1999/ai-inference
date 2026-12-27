# 第 5 章 走向模块化（Going Modular）

> 时间范围：`[25:48:17]` – `[27:23:12]`  
> 对应课程材料：https://www.learnpytorch.io/05_pytorch_going_modular/  
> 对应代码：仓库 `going_modular/`（其中 `going_modular/going_modular/` 下放着最终的 `.py` 脚本）  
> 说明：官方文档里还提到 `going_modular/05_pytorch_going_modular_cell_mode.ipynb` 和 `..._script_mode.ipynb` 两份对照笔记本；若某个直链 404，请从仓库的 `going_modular/` 目录进入，不要把路径写错。

前四章几乎都在 **Jupyter / Colab 笔记本** 里工作：交互方便，适合探索。但真实项目里，训练常常是一条命令、一个脚本、一次实验。这一章把第 4 章已经跑通的 Food Vision Mini 代码，拆成可以互相导入的 Python 文件，最后做到在命令行里用 **一行 `python train.py`** 完成「建 DataLoader → 建模型 → 训练 → 保存」。

---

## 为什么要走向模块化 `[25:48:17]` – `[26:00:02]`

![课堂课件：为什么要走向模块化](../slides/05_25-49-08.webp)

*课堂课件截图，时间戳 `[25:49:08]`。对应讲解：「为什么要走向模块化」。*

![课堂课件：为什么要走向模块化](../slides/05_25-52-23.webp)

*课堂课件截图，时间戳 `[25:52:23]`。对应讲解：「为什么要走向模块化」。*

![课堂代码或演示界面：为什么要走向模块化](../slides/05_25-55-18.webp)

*课堂代码或演示界面截图，时间戳 `[25:55:18]`。对应讲解：「为什么要走向模块化」。*

![课堂截图：为什么要走向模块化](../slides/05_25-58-33.webp)

*课堂截图截图，时间戳 `[25:58:33]`。对应讲解：「为什么要走向模块化」。*

**Going modular** 的意思：把笔记本里反复出现、已经验证能用的单元格，改写成 **`.py` 脚本**（一个文件做一件事），再由一个入口脚本把它们串起来。

### 笔记本 vs 脚本

| | 笔记本（cell mode） | 脚本（script mode） |
| --- | --- | --- |
| 优点 | 交互、即时看图、适合探索和讲课 | 可复用、可版本管理、可在服务器/命令行跑、方便做一系列实验 |
| 缺点 | 单元格顺序乱了就难复现；很长的训练循环复制来复制去容易改漏 | 少了「改一行马上看图」的快感，探索阶段没那么爽 |

他的个人工作流是：**先在 Google Colab 里探索**，确认某段代码能工作，再 **把它提炼成脚本**。两者不是对立，是前后两步。

野外的 PyTorch 项目（他举了 Meta 的 **Detectron2** 文档）也常常是「一条带很多参数的命令行」去启动训练，例如 batch size、learning rate、学习率调度、warmup 等。本课不把 Detectron2 的全部超参数讲完，但原则相同：把会变的东西变成参数，把不会变的训练步骤写成函数和模块。

一个将来会用到的例子（本章先写下，练习里再实现）：

```bash
python train.py --model TINYVGG --batch_size 32 --lr 0.001 --num_epochs 10
```

课堂上口播过 `batch_size=32`、`lr=0.001`（字幕里随后一处听成 0.01，以他先给出的 **0.001** 和官方 `train.py` 里的 `LEARNING_RATE = 0.001` 为准）、`num_epochs=10`。参数当然可以再加 hidden units、层数等，可多可少。

### 这一章的目标产物

把第 4 章的有用代码拆成大约五个脚本（都放在 `going_modular/` 一类目录里）：

| 脚本 | 职责 |
| --- | --- |
| **`data_setup.py`** | 由训练/测试目录创建 DataLoader，返回 `class_names` |
| **`model_builder.py`** | 定义 `TinyVGG` |
| **`engine.py`** | `train_step`、`test_step` 和把它们串起来的 `train` |
| **`utils.py`** | 例如 `save_model` |
| **`train.py`** | 入口：超参数、拼装上面四份脚本、训练并保存 |

另外，练习里还会让你考虑：把「下载数据」也写成脚本，以及写一个 **`predict.py`**，对任意图片路径做预测。仓库里后来收录的 `predictions.py` 就是这一方向的参考实现。

---

## 在笔记本里对照着写：cell mode 与 `%%writefile` `[26:00:02]` – `[26:12:52]`

![课堂代码或演示界面：在笔记本里对照着写：cell mode 与 `%%writefile](../slides/05_26-01-09.webp)

*课堂代码或演示界面截图，时间戳 `[26:01:09]`。对应讲解：「在笔记本里对照着写：cell mode 与 `%%writefile」。*

![课堂代码或演示界面：在笔记本里对照着写：cell mode 与 `%%writefile](../slides/05_26-06-04.webp)

*课堂代码或演示界面截图，时间戳 `[26:06:04]`。对应讲解：「在笔记本里对照着写：cell mode 与 `%%writefile」。*

![课堂代码或演示界面：在笔记本里对照着写：cell mode 与 `%%writefile](../slides/05_26-07-24.webp)

*课堂代码或演示界面截图，时间戳 `[26:07:24]`。对应讲解：「在笔记本里对照着写：cell mode 与 `%%writefile」。*

他建议开一份新的 Colab 笔记本（标题类似 going modular），**先按「单元格模式」把第 4 章的关键代码再跑一遍**（下载数据、建 DataLoader、建模型、训练函数、保存），确认环境没问题；然后再逐段用 Colab 魔法命令 **`%%writefile path/to/script.py`**，把单元格内容写到磁盘上的 `.py` 文件里。

`%%writefile` 必须放在单元格的 **第一行**。运行该单元格不会在笔记本里执行那些 `import` / `def`（除非你另写一个单元格去导入），而是把下面的文本存成文件。之后：

```python
import data_setup
# 或
from going_modular import data_setup, engine, model_builder, utils
```

就可以在后续单元格里调用刚刚写出的函数——这就是「一边写脚本，一边在笔记本里验收」的方法。若文件已存在还要覆盖，用 `%%writefile -a` 是追加；覆盖则再跑一次不带 `-a` 的 `%%writefile`（他现场就覆盖过 `train.py`）。

目录建议先建好，例如：

```text
going_modular/
    data_setup.py
    model_builder.py
    engine.py
    utils.py
    train.py
data/
    pizza_steak_sushi/
        train/...
        test/...
models/
    05_going_modular_script_mode_tinyvgg_model.pth
```

仓库里实际多包了一层 `going_modular/going_modular/`，是为了让「包名」和导入路径更清楚；你自己练习时，只要导入路径和文件位置一致即可。

---

## 下载数据（与第 4 章相同） `[26:07:52]` – `[26:12:52]`

![课堂代码或演示界面：下载数据（与第 4 章相同）](../slides/05_26-10-14.webp)

*课堂代码或演示界面截图，时间戳 `[26:10:14]`。对应讲解：「下载数据（与第 4 章相同）」。*

![课堂代码或演示界面：下载数据（与第 4 章相同）](../slides/05_26-12-44.webp)

*课堂代码或演示界面截图，时间戳 `[26:12:44]`。对应讲解：「下载数据（与第 4 章相同）」。*

为了强调「这些脚本是自包含的」，他甚至可以先删掉已有的 `data/` 和 `models/`，再在笔记本里用和第 4 章相同的 `requests` + `zipfile` 代码重新下载 **`pizza_steak_sushi.zip`**，解压到 `data/pizza_steak_sushi/`。张数仍然是 **训练 225、测试 75**，三类还是 pizza / steak / sushi。

下载这一步本章 **没有** 强制做成脚本；练习里把它提炼成 `get_data.py` 之类是加分项。

---

## `data_setup.py`：一处创建 DataLoader `[26:12:52]` – `[26:37:40]`

![课堂代码或演示界面：`data_setup.py`：一处创建 DataLoader](../slides/05_26-15-29.webp)

*课堂代码或演示界面截图，时间戳 `[26:15:29]`。对应讲解：「`data_setup.py`：一处创建 DataLoader」。*

![课堂代码或演示界面：`data_setup.py`：一处创建 DataLoader](../slides/05_26-18-30.webp)

*课堂代码或演示界面截图，时间戳 `[26:18:30]`。对应讲解：「`data_setup.py`：一处创建 DataLoader」。*

![课堂代码或演示界面：`data_setup.py`：一处创建 DataLoader](../slides/05_26-22-20.webp)

*课堂代码或演示界面截图，时间戳 `[26:22:20]`。对应讲解：「`data_setup.py`：一处创建 DataLoader」。*

![课堂代码或演示界面：`data_setup.py`：一处创建 DataLoader](../slides/05_26-26-15.webp)

*课堂代码或演示界面截图，时间戳 `[26:26:15]`。对应讲解：「`data_setup.py`：一处创建 DataLoader」。*

把「`ImageFolder` + `DataLoader」收成一个函数，避免每个实验都复制粘贴。官方实现的核心是：

```python
"""
Contains functionality for creating PyTorch DataLoaders for
image classification data.
"""
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

NUM_WORKERS = os.cpu_count()

def create_dataloaders(
    train_dir: str,
    test_dir: str,
    transform: transforms.Compose,
    batch_size: int,
    num_workers: int = NUM_WORKERS,
):
    """由训练/测试目录创建 DataLoader，并返回类别名列表。"""
    train_data = datasets.ImageFolder(train_dir, transform=transform)
    test_data = datasets.ImageFolder(test_dir, transform=transform)
    class_names = train_data.classes

    train_dataloader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_dataloader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_dataloader, test_dataloader, class_names
```

几个要点：

- **`pin_memory=True`**：当后面要用 GPU 时，锁页内存可以让 host→device 的拷贝更快。这是本章明确加进来的工程细节，第 4 章的 DataLoader 不一定写了它；
- 训练 `shuffle=True`，测试 `shuffle=False`，与前面各章一致；
- **`num_workers` 默认 `os.cpu_count()`**，也可以传入别的值；
- 这个版本里训练和测试共用 **同一个 `transform`**（`train.py` 里是 `Resize((64, 64))` + `ToTensor()`）。若你想只对训练做增强，可以把函数改成接受 `train_transform` / `test_transform` 两个参数——官方迷你版为了简单没有拆开；
- 返回值是 **`(train_dataloader, test_dataloader, class_names)`**，`class_names` 来自 `ImageFolder.classes`（字母序：`['pizza', 'steak', 'sushi']`）。

在笔记本里验收：

```python
from going_modular import data_setup
from torchvision import transforms

data_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])
train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir="data/pizza_steak_sushi/train",
    test_dir="data/pizza_steak_sushi/test",
    transform=data_transform,
    batch_size=32,
)
```

---

## `model_builder.py`：把 TinyVGG 放到可导入的类里 `[26:37:40]` – `[26:53:35]`

和第 4 章同一个 `TinyVGG`：两个卷积块（`Conv2d` + `ReLU` + `Conv2d` + `ReLU` + `MaxPool2d`），分类头 `Flatten` + `Linear(hidden_units*16*16, output_shape)`，默认用在 **3 通道、64×64** 的输入上。把类连同 docstring 一起 `%%writefile` 进 `model_builder.py`。

用法：

```python
import model_builder
model = model_builder.TinyVGG(
    input_shape=3,
    hidden_units=10,
    output_shape=len(class_names),
).to(device)
```

超参数不要写死在类内部：`hidden_units`、`input_shape`、`output_shape` 都由调用方传入，这样 `train.py` 或命令行以后才能改。

---

## `engine.py`：训练引擎 `[26:26:53]` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-28-15.webp)

*课堂代码或演示界面截图，时间戳 `[26:28:15]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-31-15.webp)

*课堂代码或演示界面截图，时间戳 `[26:31:15]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-34-56.webp)

*课堂代码或演示界面截图，时间戳 `[26:34:56]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-37-31.webp)

*课堂代码或演示界面截图，时间戳 `[26:37:31]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-40-26.webp)

*课堂代码或演示界面截图，时间戳 `[26:40:26]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-42-06.webp)

*课堂代码或演示界面截图，时间戳 `[26:42:06]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-46-26.webp)

*课堂代码或演示界面截图，时间戳 `[26:46:26]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-48-41.webp)

*课堂代码或演示界面截图，时间戳 `[26:48:41]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-50-32.webp)

*课堂代码或演示界面截图，时间戳 `[26:50:32]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

![课堂代码或演示界面：`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前](../slides/05_26-53-27.webp)

*课堂代码或演示界面截图，时间戳 `[26:53:27]`。对应讲解：「`engine.py`：训练引擎 `` 之后的配套，课堂在模型脚本前后都有涉及，完整收口在训练脚本之前」。*

把第 4 章的循环搬过来，分成三个函数。官方 `engine.py` 的约定是：

- **`train_step(model, dataloader, loss_fn, optimizer, device) -> (train_loss, train_acc)`**  
  `model.train()`，逐 batch：搬到 `device` → 前向 → 损失 → `zero_grad` → `backward` → `step`。准确率用 `softmax` 之后在类别维 `argmax`，再和 `y` 比较，得到 0–1 的比例。损失用 **`loss.item()`** 累加（取出 Python 浮点数，避免计算图越堆越大）。最后都除以 `len(dataloader)` 做平均。
- **`test_step(model, dataloader, loss_fn, device) -> (test_loss, test_acc)`**  
  `model.eval()` + `torch.inference_mode()`，**没有 optimizer**。同样搬设备、累加、取平均。
- **`train(model, train_dataloader, test_dataloader, optimizer, loss_fn, epochs, device) -> results`**  
  先 `model.to(device)`，再对每个 epoch 依次调用 `train_step` 和 `test_step`，用 `tqdm` 包一层，打印：

  ```text
  Epoch: 1 | train_loss: ... | train_acc: ... | test_loss: ... | test_acc: ...
  ```

  并把四个指标追加进字典返回。docstring 里举的示例（**这是函数说明用的示意数字，不是课堂上那一次 `train.py` 跑出来的结果**）：

  ```text
  {train_loss: [2.0616, 1.0537],
   train_acc:  [0.3945, 0.3945],
   test_loss:  [1.2641, 1.5706],
   test_acc:   [0.3400, 0.2973]}
  ```

把这些函数写进 `engine.py` 之后，训练主循环在 `train.py` 里就只剩一次调用。

---

## `utils.py`：保存模型 `[26:53:35]` – `[26:59:52]`

![课堂代码或演示界面：`utils.py`：保存模型](../slides/05_26-56-17.webp)

*课堂代码或演示界面截图，时间戳 `[26:56:17]`。对应讲解：「`utils.py`：保存模型」。*

![课堂代码或演示界面：`utils.py`：保存模型](../slides/05_26-59-37.webp)

*课堂代码或演示界面截图，时间戳 `[26:59:37]`。对应讲解：「`utils.py`：保存模型」。*

```python
"""
Contains various utility functions for PyTorch model training and saving.
"""
from pathlib import Path
import torch

def save_model(model: torch.nn.Module, target_dir: str, model_name: str):
    """把模型的 state_dict 保存到 target_dir/model_name。"""
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True, exist_ok=True)
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name
    print(f"[INFO] Saving model to: {model_save_path}")
    torch.save(obj=model.state_dict(), f=model_save_path)
```

要点：只存 **`state_dict`**（和第 1、3 章同一原则）；目录不存在就创建；扩展名限制为 **`.pth` 或 `.pt`**。官方 `train.py` 保存的文件名是 **`05_going_modular_script_mode_tinyvgg_model.pth`**，目录是 **`models/`**。

---

## `train.py`：一行命令跑完整个实验 `[26:59:52]` – `[27:15:49]`

![课堂代码或演示界面：`train.py`：一行命令跑完整个实验](../slides/05_27-04-07.webp)

*课堂代码或演示界面截图，时间戳 `[27:04:07]`。对应讲解：「`train.py`：一行命令跑完整个实验」。*

![课堂代码或演示界面：`train.py`：一行命令跑完整个实验](../slides/05_27-06-38.webp)

*课堂代码或演示界面截图，时间戳 `[27:06:38]`。对应讲解：「`train.py`：一行命令跑完整个实验」。*

![课堂代码或演示界面：`train.py`：一行命令跑完整个实验](../slides/05_27-09-08.webp)

*课堂代码或演示界面截图，时间戳 `[27:09:08]`。对应讲解：「`train.py`：一行命令跑完整个实验」。*

![课堂代码或演示界面：`train.py`：一行命令跑完整个实验](../slides/05_27-11-08.webp)

*课堂代码或演示界面截图，时间戳 `[27:11:08]`。对应讲解：「`train.py`：一行命令跑完整个实验」。*

![课堂代码或演示界面：`train.py`：一行命令跑完整个实验](../slides/05_27-15-18.webp)

*课堂代码或演示界面截图，时间戳 `[27:15:18]`。对应讲解：「`train.py`：一行命令跑完整个实验」。*

这是入口脚本，把前面四份模块拼起来。官方版本的超参数和步骤如下（与仓库 `going_modular/going_modular/train.py` 一致）：

```python
"""
Trains a PyTorch image classification model using device-agnostic code.
"""
import os
import torch
import data_setup, engine, model_builder, utils
from torchvision import transforms

# 超参数（练习里可以改成 argparse）
NUM_EPOCHS = 5
BATCH_SIZE = 32
HIDDEN_UNITS = 10
LEARNING_RATE = 0.001

train_dir = "data/pizza_steak_sushi/train"
test_dir = "data/pizza_steak_sushi/test"

device = "cuda" if torch.cuda.is_available() else "cpu"

data_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])

train_dataloader, test_dataloader, class_names = data_setup.create_dataloaders(
    train_dir=train_dir,
    test_dir=test_dir,
    transform=data_transform,
    batch_size=BATCH_SIZE,
)

model = model_builder.TinyVGG(
    input_shape=3,
    hidden_units=HIDDEN_UNITS,
    output_shape=len(class_names),
).to(device)

loss_fn = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 课堂上还会在这里包一层计时器（start / end）
engine.train(
    model=model,
    train_dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    loss_fn=loss_fn,
    optimizer=optimizer,
    epochs=NUM_EPOCHS,
    device=device,
)

utils.save_model(
    model=model,
    target_dir="models",
    model_name="05_going_modular_script_mode_tinyvgg_model.pth",
)
```

在 Colab 里，若脚本和模块都在 `going_modular/` 下，可能需要先 `cd` 到该目录，或把该目录加入 `sys.path`，保证 `import data_setup` 能找到文件。在本地终端则进入脚本所在目录后运行：

```bash
python train.py
```

课堂上他写完后倒数「3、2、1」，**一次跑通、没有报错**，进度里依次出现 **Epoch 1、2、……**（自动字幕写成 “EOG number one”），最后刷新文件浏览器能看到新建的 **`models/`** 目录和保存好的 `.pth`。这就是本章开头许诺的「一行命令训练模型」。

关于准确率：他 **没有在收尾时把每一个 epoch 的损失和准确率再读一遍**。结合第 4 章同一设定（5 epoch、Adam 0.001、64×64 TinyVGG、225/75 张图）的结果，以及他在小结里说的 **「our model's not performing very well」**，可以判断这次脚本跑出来的模型 **仍然很可能欠拟合、远未达到可用水平**。具体到小数的 `train_acc` / `test_acc`，请以你自己运行 `python train.py` 时屏幕打印、或仓库里 cell-mode / script-mode 笔记本的输出为准，**不要把第 4 章那一次保存的 0.1979 / 0.2604 当成这一次脚本的官方成绩单**（种子、增强、DataLoader 是否 `pin_memory`、当时硬件都可能让数字略有出入）。下一阶段（视频结束后的迁移学习等章节）才是把成绩拉上去的正题。

写 `train.py` 时他还现场设定过：`BATCH_SIZE=32`、`HIDDEN_UNITS=10`、学习率与官方文件中的 **0.001** 对齐、`input_shape=3`、`output_shape=len(class_names)`（3）、损失 **CrossEntropyLoss**、优化器 **Adam**。目录是 `data/pizza_steak_sushi/train` 与 `.../test`。

---

## 第 5 章小结、练习与课外资料 `[27:15:49]` – `[27:21:58]`

![课堂课件：第 5 章小结、练习与课外资料](../slides/05_27-17-18.webp)

*课堂课件截图，时间戳 `[27:17:18]`。对应讲解：「第 5 章小结、练习与课外资料」。*

![课堂代码或演示界面：第 5 章小结、练习与课外资料](../slides/05_27-20-38.webp)

*课堂代码或演示界面截图，时间戳 `[27:20:38]`。对应讲解：「第 5 章小结、练习与课外资料」。*

已经从「能跑的笔记本代码」走到「能跑的 Python 脚本」。可以把 cell-mode 笔记本和 `going_modular/` 里的脚本对照着看：功能相同，形式不同。他强调这正是自己日常的工作流。

练习（书版第 5 章末尾，以及仓库 `extras/exercises/05_pytorch_going_modular_exercise_template.ipynb`，解答在 `extras/solutions/`；另有完整解题视频可在 YouTube 搜）：

1. 把「下载并解压数据」也做成脚本；
2. 用 Python 的 **`argparse`** 给 `train.py` 加命令行参数，使得可以这样跑（官方练习示例）：

   ```bash
   python train.py --learning_rate 0.003 --batch_size 64 --num_epochs 20
   ```

   推荐先读 Python 官方 `argparse` 文档，以及一篇「How to build command line interfaces with Python」的指南（他口头推荐，具体标题以屏幕 / 书版链接为准）；
3. 把第 4 章「对自定义图片预测」的代码做成 **`predict.py`**（或 `predictions.py`）：给定保存好的模型路径和一张图片路径，打印或画出预测结果。

课外阅读：如何组织 Python 项目目录（为什么仓库里会有 `going_modular/going_modular/` 这种套层）；以及 **Igor Susmelj** 的 **PyTorch Style Guide**（他承认自己可能把姓氏读不准；课上的代码风格受这份指南启发）。`train.py` 里还有很多「真正冲 SOTA 的训练脚本会有、本课还没写」的东西（日志、调度器、分布式等），先把模块化这条脊柱立住。

他最后预告：现在模型表现还不好，下一节会把它「升一个档次」——在完整课程 / 书里，那就是后面的 **迁移学习、实验跟踪、模型部署** 以及把 Food Vision 一直做到上线。**本支 YouTube 视频在第 5 章收尾处结束**，这些后续章节不在本笔记范围内，可以到 learnpytorch.io 继续。

---

## 全课程收尾 `[27:21:58]` – `[27:23:12]`

恭喜走完掌握 PyTorch 的第一步。他说很多人中途就放弃了，而你没有，可以给自己一点鼓励——但也不要骄傲得太早。片尾是 Zero To Mastery 的邀请：可以继续参加 Daniel 的完整 bootcamp，覆盖实验跟踪、把模型部署到网上，以及把已经开始的 Food Vision 做成 capstone；还有私有 Discord 和教师（包括 Daniel 本人）支持。具体招生、价格和抽奖信息以视频画面和 **zerotomastery.io** 为准。

免费公开课到此结束。书、仓库、练习和你自己改过的脚本，仍然可以反复复习。若要把 Food Vision Mini 从「能跑但不准」做成「能用」，下一步通常是：**更多数据、训更久、或换预训练模型做迁移学习**——那正是课程后续章节的主题。

---

