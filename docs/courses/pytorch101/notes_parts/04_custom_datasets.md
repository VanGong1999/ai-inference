# 第 4 章 自定义数据集（Custom Datasets）

> 时间范围：`[19:46:34]` – `[25:48:17]`  
> 对应课程材料：https://www.learnpytorch.io/04_pytorch_custom_datasets/  
> 对应笔记本：`04_pytorch_custom_datasets.ipynb`（另有 `video_notebooks/04_pytorch_custom_datasets_video.ipynb`）

前三章用的都是 PyTorch / `torchvision` 里已经打包好的数据（线性回归自己造的数、`make_circles` / `make_blobs`、Fashion-MNIST）。真正做项目时，数据几乎总是 **自己的图片、自己的文件夹**。这一章把工作流接到自定义数据上：下载一份小的食物图片集，弄清标准的图像分类目录格式，用 `ImageFolder` 和自己写的 `Dataset` 两种方式加载，做变换和数据增强，再把第 3 章的 TinyVGG 改成吃 **RGB、64×64、3 类** 的图，画出损失曲线，判断过拟合 / 欠拟合，最后对一张「课堂之外」的照片做预测。

和上一章一样：准确率、损失、张数和训练时间，能对上官方配套笔记本保存的运行结果就写死数字；课堂上口播的秒数若因硬件不同，会一并注明。

---

## 这一章要做什么：Food Vision Mini `[19:46:34]` – `[19:56:38]`

![课堂课件：这一章要做什么：Food Vision Mini](../slides/04_19-47-41.webp)

*课堂课件截图，时间戳 `[19:47:41]`。对应讲解：「这一章要做什么：Food Vision Mini」。*

![课堂代码或演示界面：这一章要做什么：Food Vision Mini](../slides/04_19-49-06.webp)

*课堂代码或演示界面截图，时间戳 `[19:49:06]`。对应讲解：「这一章要做什么：Food Vision Mini」。*

![课堂课件：这一章要做什么：Food Vision Mini](../slides/04_19-50-21.webp)

*课堂课件截图，时间戳 `[19:50:21]`。对应讲解：「这一章要做什么：Food Vision Mini」。*

![课堂课件：这一章要做什么：Food Vision Mini](../slides/04_19-56-32.webp)

*课堂课件截图，时间戳 `[19:56:32]`。对应讲解：「这一章要做什么：Food Vision Mini」。*

他把整个课程往后的一条线叫做 **Food Vision**：最终希望能做到「拍一张食物照片，模型告诉你那是什么」。完整版会用到 **Food-101**（101 种食物；自动字幕里有时会被听成 “1001”，以 Food-101 为准）。本章先做缩小版 **Food Vision Mini**：只保留 **pizza、steak、sushi** 三类，而且每类只用一小部分图片——数据量小，才能在几秒到几十秒里完成一次实验，把「自定义数据集」的流程跑通。数据量小的代价是：模型很容易 **学不够（欠拟合）**，这正好用来讲损失曲线。

工作流仍然是：把数据变成张量 → 搭模型 → 训练 → 做预测 → 评估 → 改进。新内容集中在 **「变成张量」这一步要自己写**。

求助方式不变：跑代码、读文档、看 learnpytorch.io 第 4 章、到仓库 Discussions 用 **section 04** 提问。

---

## 与设备无关的代码，以及导入 `[19:56:38]` – `[20:02:43]`

![课堂代码或演示界面：与设备无关的代码，以及导入](../slides/04_19-59-47.webp)

*课堂代码或演示界面截图，时间戳 `[19:59:47]`。对应讲解：「与设备无关的代码，以及导入」。*

一开篇先写好设备：

```python
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
device
```

官方笔记本这次运行在 **`'cuda'`**。后面所有模型、数据都要能搬到这个 `device` 上。另外会用到 `pathlib.Path`、`requests`、`zipfile`、`os`、`random`、`PIL.Image`、`matplotlib.pyplot`，以及 `torchvision.datasets` / `transforms` / `DataLoader`。

---

## 下载披萨 / 牛排 / 寿司图片 `[20:02:43]` – `[20:16:58]`

![课堂代码或演示界面：下载披萨 / 牛排 / 寿司图片](../slides/04_20-05-17.webp)

*课堂代码或演示界面截图，时间戳 `[20:05:17]`。对应讲解：「下载披萨 / 牛排 / 寿司图片」。*

![课堂代码或演示界面：下载披萨 / 牛排 / 寿司图片](../slides/04_20-10-08.webp)

*课堂代码或演示界面截图，时间戳 `[20:10:08]`。对应讲解：「下载披萨 / 牛排 / 寿司图片」。*

![课堂代码或演示界面：下载披萨 / 牛排 / 寿司图片](../slides/04_20-15-33.webp)

*课堂代码或演示界面截图，时间戳 `[20:15:33]`。对应讲解：「下载披萨 / 牛排 / 寿司图片」。*

数据是从完整 Food-101 里抽出来的一个 zip，放在课程仓库：

`https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip`

标准做法：若本地还没有 `data/pizza_steak_sushi/` 就下载并解压；已经有了就跳过，避免重复下载。

```python
import requests
import zipfile
from pathlib import Path

data_path = Path("data/")
image_path = data_path / "pizza_steak_sushi"

if image_path.is_dir():
    print(f"{image_path} directory exists.")
else:
    print(f"Did not find {image_path} directory, creating one...")
    image_path.mkdir(parents=True, exist_ok=True)
    with open(data_path / "pizza_steak_sushi.zip", "wb") as f:
        request = requests.get(
            "https://github.com/mrdbourke/pytorch-deep-learning/raw/main/data/pizza_steak_sushi.zip"
        )
        print("Downloading pizza, steak, sushi data...")
        f.write(request.content)
    with zipfile.ZipFile(data_path / "pizza_steak_sushi.zip", "r") as zip_ref:
        print("Unzipping pizza, steak, sushi data...")
        zip_ref.extractall(image_path)
```

解压后用 `os.walk` 把目录树走一遍，既确认下载成功，也开始「和数据做朋友」。官方笔记本里这次 walk 的结果是：

| 路径 | 子目录数 | 图片数 |
| --- | ---: | ---: |
| `data/pizza_steak_sushi` | 2（`train/`、`test/`） | 另有 **1** 个落在根目录的文件（可能是多余文件，不必当作训练样本） |
| `.../train/pizza` | 0 | **78** |
| `.../train/steak` | 0 | **75** |
| `.../train/sushi` | 0 | **72** |
| `.../test/pizza` | 0 | **25** |
| `.../test/steak` | 0 | **19** |
| `.../test/sushi` | 0 | **31** |

合计：**训练集 225 张，测试集 75 张**。他口头概括成「大约每类训练 75 张、测试 25 张」——这是大概数，精确值以这张表为准（测试集三类并不均匀，寿司 31、牛排只有 19）。

这和 Fashion-MNIST 的 60,000 / 10,000 完全不是一个量级。数据少，模型容易欠拟合，也更容易在几秒内训完——正是 Mini 实验想要的。

---

## 标准图像分类文件夹格式 `[20:16:58]` – `[20:25:50]`

![课堂代码或演示界面：标准图像分类文件夹格式](../slides/04_20-21-38.webp)

*课堂代码或演示界面截图，时间戳 `[20:21:38]`。对应讲解：「标准图像分类文件夹格式」。*

PyTorch 的 `torchvision.datasets.ImageFolder` 期望一种非常常见的布局：**顶层按 `train/` 和 `test/`（或 `val/`）拆分，下一层用「类别名」做文件夹名，文件夹里才是该类别的图片**。

```text
data/pizza_steak_sushi/
    train/
        pizza/
            xxx.jpg
            ...
        steak/
            ...
        sushi/
            ...
    test/
        pizza/
        steak/
        sushi/
```

类别名来自文件夹名，而不是文件名。只要你的数据能整理成这种格式，后面几乎可以直接用 `ImageFolder`，不必先写自定义 `Dataset`。自己收集数据时，花时间把目录整理对，往往比一上来写加载代码更重要。

```python
train_dir = image_path / "train"
test_dir = image_path / "test"
```

---

## 先用 PIL 把图片画出来 `[20:25:50]` – `[20:37:40]`

![课堂代码或演示界面：先用 PIL 把图片画出来](../slides/04_20-29-09.webp)

*课堂代码或演示界面截图，时间戳 `[20:29:09]`。对应讲解：「先用 PIL 把图片画出来」。*

![课堂代码或演示界面：先用 PIL 把图片画出来](../slides/04_20-33-14.webp)

*课堂代码或演示界面截图，时间戳 `[20:33:14]`。对应讲解：「先用 PIL 把图片画出来」。*

加载之前先随机看几张原图。常见写法：用 `pathlib` 把所有 `jpg` 收集成列表，`random.choice` 抽一张，`PIL.Image.open` 打开，打印路径、类别（父文件夹名）、高宽、以及 `img.mode`（RGB 还是 L）。

要点：

- 这些是 **彩色图**，和 Fashion-MNIST 的单通道灰度不同，后面模型的 **`in_channels` 必须是 3**；
- 原图尺寸 **并不统一**，有的很大、有的较小，所以后面一定要 **Resize** 到模型能接受的固定大小；
- 建议多看几张，建立「披萨、牛排、寿司在这份数据里长什么样」的直觉。

---

## 把图像变成张量：`torchvision.transforms` `[20:37:40]` – `[20:42:38]`

![课堂代码或演示界面：把图像变成张量：`torchvision.transforms](../slides/04_20-38-59.webp)

*课堂代码或演示界面截图，时间戳 `[20:38:59]`。对应讲解：「把图像变成张量：`torchvision.transforms」。*

模型吃的是张量，不是 PIL 图像。`torchvision.transforms` 可以把「打开图片 → 改尺寸 → 做成张量 →（可选）做数据增强」串成一条管道，通常用 **`transforms.Compose`**。

先写一个最小管道，并可视化「变换前 vs 变换后」：

```python
from torchvision import transforms

data_transform = transforms.Compose([
    transforms.Resize(size=(64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),  # 50% 概率水平翻转
    transforms.ToTensor(),  # 像素从 0–255 缩放到 0.0–1.0，并排成 [C, H, W]
])
```

为什么是 **64×64**？这是一个为了让实验跑得快而做的选择。原图可能是几百像素见方；缩到 64×64 会 **丢掉很多细节**（官方说明里算过：一张 `[256, 256, 3]` 的图像像素数是 `[64, 64, 3]` 的 **16 倍**）。后面用自定义照片预测时，也能明显看到画质变差。若你的问题需要更细的纹理，可以把尺寸改成 128 或 224，代价是计算更重。

`ToTensor()` 之后形状是 **`[3, 64, 64]`**。用 matplotlib 画的时候记住它要 **通道在后**，需要 **`permute(1, 2, 0)`**，这和第 3 章 Fashion-MNIST 的形状坑是同一类问题。

他写了一个 `plot_transformed_images(..., n=3, seed=42)`：并排画原图和变换后的图，标题带上类别名和尺寸。建议你改一改 `Compose` 里的步骤，再跑一遍这个函数，看翻转、缩放各自做了什么。

---

## 数据增强是什么，以及为什么通常只做在训练集上 `[20:42:38]` – `[21:03:23]`

![课堂代码或演示界面：数据增强是什么，以及为什么通常只做在训练集上](../slides/04_20-46-50.webp)

*课堂代码或演示界面截图，时间戳 `[20:46:50]`。对应讲解：「数据增强是什么，以及为什么通常只做在训练集上」。*

![课堂代码或演示界面：数据增强是什么，以及为什么通常只做在训练集上](../slides/04_20-49-00.webp)

*课堂代码或演示界面截图，时间戳 `[20:49:00]`。对应讲解：「数据增强是什么，以及为什么通常只做在训练集上」。*

![课堂代码或演示界面：数据增强是什么，以及为什么通常只做在训练集上](../slides/04_20-58-10.webp)

*课堂代码或演示界面截图，时间戳 `[20:58:10]`。对应讲解：「数据增强是什么，以及为什么通常只做在训练集上」。*

![课堂代码或演示界面：数据增强是什么，以及为什么通常只做在训练集上](../slides/04_20-59-48.webp)

*课堂代码或演示界面截图，时间戳 `[20:59:48]`。对应讲解：「数据增强是什么，以及为什么通常只做在训练集上」。*

**数据增强（data augmentation）** 是在训练时对图像做一些随机但合理的变换（翻转、轻微旋转、改色彩、裁剪等），让模型看到「同一张图的许多变体」，从而学到更稳定的特征，也常常用来 **减轻过拟合**。

课堂上的原则：

- **训练集可以增强，测试集一般只做必须的预处理**（例如 Resize + ToTensor），不要做随机翻转或随机增强——否则每次评估的数据都在变，指标不稳定，也不符合「用真实、未动手脚的样本来检验」的目的；
- 早期演示里，他可能先把带 `RandomHorizontalFlip` 的 `data_transform` 同时丢给训练和测试的 `ImageFolder` 看效果；真正训练基准模型时，会改回 **简单变换**（见后文 `simple_transform`）；
- 增强不能取代「更多、更好的数据」，它只是让已有数据被更充分地用起来。

---

## 用 `ImageFolder` 加载数据 `[21:03:23]` – `[21:12:51]`

![课堂代码或演示界面：用 `ImageFolder` 加载数据](../slides/04_21-06-51.webp)

*课堂代码或演示界面截图，时间戳 `[21:06:51]`。对应讲解：「用 `ImageFolder` 加载数据」。*

![课堂代码或演示界面：用 `ImageFolder` 加载数据](../slides/04_21-11-16.webp)

*课堂代码或演示界面截图，时间戳 `[21:11:16]`。对应讲解：「用 `ImageFolder` 加载数据」。*

只要目录格式正确，一行就能得到 `Dataset`：

```python
from torchvision import datasets

train_data = datasets.ImageFolder(root=train_dir, transform=data_transform)
test_data = datasets.ImageFolder(root=test_dir, transform=data_transform)

print(train_data, test_data)
print(len(train_data), len(test_data))          # 225, 75
print(train_data.classes)                       # ['pizza', 'steak', 'sushi']
print(train_data.class_to_idx)                  # {'pizza': 0, 'steak': 1, 'sushi': 2}
```

官方笔记本里，这一次 `ImageFolder` 打印出来的是 **225 / 75** 条数据，根路径分别是 `data/pizza_steak_sushi/train` 和 `.../test`，变换是 `Resize(64, 64)` + `RandomHorizontalFlip(p=0.5)` + `ToTensor()`。类别顺序是按 **文件夹名字母序**：pizza=0、steak=1、sushi=2。这个映射后面预测时要保持一致，不能自己随便重排。

取 `train_data[0]` 会得到 `(image_tensor, label)`，图像形状 **`[3, 64, 64]`**，标签是整数。画图时再 `permute(1, 2, 0)`。`[21:12:51]`

![课堂代码或演示界面：用 `ImageFolder` 加载数据](../slides/04_21-18-07.webp)

*课堂代码或演示界面截图，时间戳 `[21:18:07]`。对应讲解：「用 `ImageFolder` 加载数据」。*

---

## 把 `Dataset` 放进 `DataLoader` `[21:20:20]` – `[21:29:33]`

![课堂代码或演示界面：把 `Dataset` 放进 `DataLoader](../slides/04_21-25-02.webp)

*课堂代码或演示界面截图，时间戳 `[21:25:02]`。对应讲解：「把 `Dataset` 放进 `DataLoader」。*

![课堂代码或演示界面：把 `Dataset` 放进 `DataLoader](../slides/04_21-29-12.webp)

*课堂代码或演示界面截图，时间戳 `[21:29:12]`。对应讲解：「把 `Dataset` 放进 `DataLoader」。*

```python
from torch.utils.data import DataLoader
import os

BATCH_SIZE = 1  # 课堂上先用 1，方便一次看清一张图；后面训练改成 32
NUM_WORKERS = 1  # 也可以用 os.cpu_count()，让加载并行

train_dataloader = DataLoader(dataset=train_data,
                              batch_size=BATCH_SIZE,
                              num_workers=NUM_WORKERS,
                              shuffle=True)
test_dataloader = DataLoader(dataset=test_data,
                             batch_size=BATCH_SIZE,
                             num_workers=NUM_WORKERS,
                             shuffle=False)

img, label = next(iter(train_dataloader))
print(f"Image shape: {img.shape} -> [batch_size, color_channels, height, width]")
print(f"Label shape: {label.shape}")
```

`batch_size=1` 时图像形状是 **`[1, 3, 64, 64]`**。`num_workers` 大于 0 时，数据加载会走子进程，在大数据集上能加快喂数据；在 Colab 上有时设太大反而出问题，可以从 1 或 `os.cpu_count()` 试起。训练真正的模型时，他们改用 **`BATCH_SIZE = 32`**。

---

## 自己写一个和 `ImageFolder` 对等的 `Dataset` `[21:29:33]` – `[22:04:57]`

![课堂代码或演示界面：自己写一个和 `ImageFolder` 对等的 `Dataset](../slides/04_21-33-41.webp)

*课堂代码或演示界面截图，时间戳 `[21:33:41]`。对应讲解：「自己写一个和 `ImageFolder` 对等的 `Dataset」。*

为什么还要自己写？因为真实项目里，数据不一定正好是「一个类别一个文件夹的 jpg」。可能是从 CSV 读路径、可能是医学影像的特殊格式、可能要在 `__getitem__` 里做额外处理。学会自定义 `Dataset`，以后遇到任何数据源都可以套这套模板。

PyTorch 的约定：继承 **`torch.utils.data.Dataset`**，至少实现：

- **`__init__`**：把路径、变换、类别映射存成属性；
- **`__len__`**：返回样本总数（可选但强烈建议，DataLoader 和进度条都要用）；
- **`__getitem__`**：给定整数索引，返回 **`(X, y)`**，也就是（特征，标签）。这是必须的。

### 辅助函数 `find_classes` `[21:37:43]`

![课堂代码或演示界面：辅助函数 `find_classes`](../slides/04_21-39-13.webp)

*课堂代码或演示界面截图，时间戳 `[21:39:13]`。对应讲解：「辅助函数 `find_classes`」。*

![课堂代码或演示界面：辅助函数 `find_classes`](../slides/04_21-44-08.webp)

*课堂代码或演示界面截图，时间戳 `[21:44:08]`。对应讲解：「辅助函数 `find_classes`」。*

先写一个扫描目标目录、得到类别列表和 `class_to_idx` 的函数。类别名按 **字母序排序**，才能和 `ImageFolder` 的映射一致：

```python
def find_classes(directory: str) -> Tuple[List[str], Dict[str, int]]:
    """在标准图像分类目录里找出类别名。"""
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())
    if not classes:
        raise FileNotFoundError(f"Couldn't find any classes in {directory}.")
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    return classes, class_to_idx
```

在 `train_dir` 上调用，应得到 `(['pizza', 'steak', 'sushi'], {'pizza': 0, 'steak': 1, 'sushi': 2})`。如果目录是空的或结构不对，就主动抛 `FileNotFoundError`，比到训练时才失败更好查。

### 类 `ImageFolderCustom` `[21:47:01]` – `[22:04:57]`

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_21-51-44.webp)

*课堂代码或演示界面截图，时间戳 `[21:51:44]`。对应讲解：「类 `ImageFolderCustom」。*

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_21-58-09.webp)

*课堂代码或演示界面截图，时间戳 `[21:58:09]`。对应讲解：「类 `ImageFolderCustom」。*

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-02-19.webp)

*课堂代码或演示界面截图，时间戳 `[22:02:19]`。对应讲解：「类 `ImageFolderCustom」。*

```python
from torch.utils.data import Dataset
import pathlib
from PIL import Image
from typing import Tuple, List, Dict

class ImageFolderCustom(Dataset):
    def __init__(self, targ_dir: str, transform=None) -> None:
        # 只收集 jpg；若你有 png / jpeg，要改 glob 模式
        self.paths = list(pathlib.Path(targ_dir).glob("*/*.jpg"))
        self.transform = transform
        self.classes, self.class_to_idx = find_classes(targ_dir)

    def load_image(self, index: int) -> Image.Image:
        return Image.open(self.paths[index])

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        img = self.load_image(index)
        class_name = self.paths[index].parent.name  # .../class_name/xxx.jpg
        class_idx = self.class_to_idx[class_name]
        if self.transform:
            return self.transform(img), class_idx
        return img, class_idx
```

几个坑：

- **`glob("*/*.jpg")` 大小写和后缀都敏感**。如果数据是 `.JPG`、`.png` 或 `.jpeg`，这里会漏掉样本，`__len__` 会对不上；
- 标签来自 **父文件夹名**，不是文件名；
- 有 `transform` 时返回张量，没有时返回 PIL 图像——和 `ImageFolder` 的习惯一致。

用同一套 `train_transforms` / `test_transforms`（训练可带翻转，测试只 Resize + ToTensor）实例化后，**`len` 应该仍是 225 和 75**，`classes` / `class_to_idx` 应与 `ImageFolder` 完全相同。这就是「对等」的检验。`[22:04:57]`

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-06-14.webp)

*课堂代码或演示界面截图，时间戳 `[22:06:14]`。对应讲解：「类 `ImageFolderCustom」。*

可以再写一个 `display_random_images`，从自定义 Dataset 里随机抽图显示，确认标签没对错。然后同样用 `DataLoader` 包起来，`batch_size=32`、`shuffle=True`（训练）、`num_workers=os.cpu_count()`。`[22:12:21]` – `[22:26:50]`

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-14-15.webp)

*课堂代码或演示界面截图，时间戳 `[22:14:15]`。对应讲解：「类 `ImageFolderCustom」。*

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-18-50.webp)

*课堂代码或演示界面截图，时间戳 `[22:18:50]`。对应讲解：「类 `ImageFolderCustom」。*

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-24-01.webp)

*课堂代码或演示界面截图，时间戳 `[22:24:01]`。对应讲解：「类 `ImageFolderCustom」。*

![课堂代码或演示界面：类 `ImageFolderCustom](../slides/04_22-28-41.webp)

*课堂代码或演示界面截图，时间戳 `[22:28:41]`。对应讲解：「类 `ImageFolderCustom」。*

---

## 更强的增强：`TrivialAugmentWide` `[22:33:59]` – `[22:48:33]`

![课堂课件：更强的增强：`TrivialAugmentWide](../slides/04_22-38-26.webp)

*课堂课件截图，时间戳 `[22:38:26]`。对应讲解：「更强的增强：`TrivialAugmentWide」。*

![课堂代码或演示界面：更强的增强：`TrivialAugmentWide](../slides/04_22-42-02.webp)

*课堂代码或演示界面截图，时间戳 `[22:42:02]`。对应讲解：「更强的增强：`TrivialAugmentWide」。*

![课堂代码或演示界面：更强的增强：`TrivialAugmentWide](../slides/04_22-48-22.webp)

*课堂代码或演示界面截图，时间戳 `[22:48:22]`。对应讲解：「更强的增强：`TrivialAugmentWide」。*

`torchvision` 还内置了一些「一条变换里随机挑多种增强」的接口。课堂上重点介绍 **`transforms.TrivialAugmentWide`**：它会从一大组增强里随机抽一种，并用一个强度参数控制幅度。`num_magnitude_bins=31` 是常用设定（强度分 31 档，实际每次用哪一档是随机的）。

他先用 **224×224** 做演示（更接近常见预训练模型的输入，细节保留得多一些），把增强前后并排画出来，让你看到同一张披萨可能被调色、旋转或裁剪得认得出又不完全一样。演示代码类似：

```python
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor(),  # 放在最后，保证输出在 0–1
])
test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])
```

注意：**测试集仍然不做 TrivialAugment**。真正训练 Mini 模型时，他们会把尺寸改回 **64×64**，以保持实验轻量。数据增强通常是对付 **过拟合** 的工具；如果模型其实还在 **欠拟合**，先增强不一定能提高测试准确率——后面两个实验会验证这一点。

---

## 基准模型：把 TinyVGG 接到彩色自定义数据上 `[22:48:33]` – `[23:16:54]`

![课堂代码或演示界面：基准模型：把 TinyVGG 接到彩色自定义数据上](../slides/04_22-51-37.webp)

*课堂代码或演示界面截图，时间戳 `[22:51:37]`。对应讲解：「基准模型：把 TinyVGG 接到彩色自定义数据上」。*

![课堂代码或演示界面：基准模型：把 TinyVGG 接到彩色自定义数据上](../slides/04_22-56-48.webp)

*课堂代码或演示界面截图，时间戳 `[22:56:48]`。对应讲解：「基准模型：把 TinyVGG 接到彩色自定义数据上」。*

模型架构和第 3 章的 CNN Explainer TinyVGG **几乎一样**，只有三处必须改：

1. **`in_channels=3`**（RGB），不是 1；
2. **`output_shape=3`**（pizza / steak / sushi），不是 10；
3. 输入是 **64×64**，两次 `MaxPool2d(2)` 之后空间尺寸是 **16×16**（64/2/2=16），所以分类头是 **`hidden_units*16*16`**，不是第 3 章的 `*7*7`。`hidden_units` 仍先用 **10**。

### 搭建 `TinyVGG` `[22:56:59]`

![课堂代码或演示界面：搭建 `TinyVGG`](../slides/04_23-03-13.webp)

*课堂代码或演示界面截图，时间戳 `[23:03:13]`。对应讲解：「搭建 `TinyVGG`」。*

![课堂代码或演示界面：搭建 `TinyVGG`](../slides/04_23-08-28.webp)

*课堂代码或演示界面截图，时间戳 `[23:08:28]`。对应讲解：「搭建 `TinyVGG`」。*

```python
class TinyVGG(nn.Module):
    """复现 CNN Explainer 的 TinyVGG，用于 3 通道、64×64、3 类。"""
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(input_shape, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_units, hidden_units, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=hidden_units * 16 * 16,
                      out_features=output_shape),
        )

    def forward(self, x: torch.Tensor):
        x = self.conv_block_1(x)
        # print(x.shape)  # 调试形状时打开
        x = self.conv_block_2(x)
        # print(x.shape)
        x = self.classifier(x)
        return x
        # 也可以写成一行：return self.classifier(self.conv_block_2(self.conv_block_1(x)))
        # 这种写法有时能享受到算子融合（operator fusion）的一点好处
```

训练基准模型用的数据变换是 **简单变换**（不做随机增强），以免把「模型本身能不能学」和「增强有没有用」两件事混在一起：

```python
simple_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
])
train_data_simple = datasets.ImageFolder(root=train_dir, transform=simple_transform)
test_data_simple = datasets.ImageFolder(root=test_dir, transform=simple_transform)

BATCH_SIZE = 32
NUM_WORKERS = os.cpu_count()
train_dataloader_simple = DataLoader(train_data_simple, batch_size=BATCH_SIZE,
                                     shuffle=True, num_workers=NUM_WORKERS)
test_dataloader_simple = DataLoader(test_data_simple, batch_size=BATCH_SIZE,
                                    shuffle=False, num_workers=NUM_WORKERS)
```

```python
torch.manual_seed(42)
model_0 = TinyVGG(input_shape=3,
                  hidden_units=10,
                  output_shape=len(train_data_simple.classes)).to(device)
```

把模型 `.to(device)` 时，若网很大，搬到 GPU 会花一点时间；这个 Mini 模型很小，但仍值得养成「先搬再训练」的习惯。

### 用假数据做一次前向，确认 16×16 `[23:08:34]`

![课堂代码或演示界面：用假数据做一次前向，确认 16×16](../slides/04_23-13-39.webp)

*课堂代码或演示界面截图，时间戳 `[23:13:39]`。对应讲解：「用假数据做一次前向，确认 16×16」。*

从 DataLoader 里取一个 batch（形状 `[32, 3, 64, 64]`），或自己造 `torch.randn(1, 3, 64, 64)`，在 `forward` 里打印：

- `conv_block_1` 之后：大约 **`[N, 10, 32, 32]`**；
- `conv_block_2` 之后：大约 **`[N, 10, 16, 16]`**；
- `classifier` 之后：**`[N, 3]`**。

如果线性层报形状不能相乘，按打印出的 `10 * H * W` 改 `in_features`。这里 H=W=16，所以是 **2560**。官方笔记本打印模型时，分类头正是 `Linear(in_features=2560, out_features=3)`。

### 用 `torchinfo.summary` 看每层形状和参数量 `[23:16:54]` – `[23:23:41]`

![课堂代码或演示界面：用 `torchinfo.summary` 看每层形状和参数量](../slides/04_23-18-29.webp)

*课堂代码或演示界面截图，时间戳 `[23:18:29]`。对应讲解：「用 `torchinfo.summary` 看每层形状和参数量」。*

`print(model)` 只能看到层的定义，看不到张量在每层之后的形状。**`torchinfo`** 的 `summary(model, input_size=...)` 会做一次假前向并制表。Colab 上若没装，需要先 `pip install torchinfo`。

```python
from torchinfo import summary
summary(model_0, input_size=[1, 3, 64, 64])
```

官方笔记本这次保存的摘要（节选）：

| 层 | 输出形状 | 参数量 |
| --- | --- | ---: |
| Conv2d（第一层，3→10） | `[1, 10, 64, 64]` | 280 |
| Conv2d | `[1, 10, 64, 64]` | 910 |
| MaxPool2d | `[1, 10, 32, 32]` | 0 |
| 第二块的两层 Conv2d | `[1, 10, 32, 32]` | 910 + 910 |
| MaxPool2d | `[1, 10, 16, 16]` | 0 |
| Flatten | `[1, 2560]` | 0 |
| Linear | `[1, 3]` | 7,683 |

汇总：**Total params: 10,693**（全部可训练），**Total mult-adds: 6.75 M**，估计总占用约 **0.91 MB**。这是一个非常小的 CNN，和后来用的大预训练模型完全不是一个量级——这也是它在 225 张图、5 个 epoch 里不一定能学充分的原因之一。

---

## 训练和测试函数，以及第一次训练 `model_0` `[23:23:41]` – `[23:47:19]`

### 函数化的 `train_step` / `test_step` / `train` `[23:23:41]`

![课堂代码或演示界面：函数化的 `train_step` / `test_step` / `train`](../slides/04_23-23-54.webp)

*课堂代码或演示界面截图，时间戳 `[23:23:54]`。对应讲解：「函数化的 `train_step` / `test_step` / `train`」。*

![课堂代码或演示界面：函数化的 `train_step` / `test_step` / `train`](../slides/04_23-31-40.webp)

*课堂代码或演示界面截图，时间戳 `[23:31:40]`。对应讲解：「函数化的 `train_step` / `test_step` / `train`」。*

![课堂代码或演示界面：函数化的 `train_step` / `test_step` / `train`](../slides/04_23-35-50.webp)

*课堂代码或演示界面截图，时间戳 `[23:35:50]`。对应讲解：「函数化的 `train_step` / `test_step` / `train`」。*

和第 3 章非常像，但准确率这里按 **0–1 的比例** 累加（`(pred == y).sum().item() / len(y)`），打印时也是小数而不是百分数。损失仍然是 **`nn.CrossEntropyLoss()`**。优化器这一章改用 **`torch.optim.Adam`，`lr=0.001`（也就是 `1e-3`）**——不再用第 3 章的 SGD(0.1)。Adam 往往更「开箱即用」，学习率 0.001 是常见起点。

他还会把多个 epoch 包成一个 `train(...)` 函数，返回类似这样的结果字典，方便后面画曲线：

```text
{"train_loss": [...], "train_acc": [...], "test_loss": [...], "test_acc": [...]}
```

每个 epoch 往四个列表里各追加一个平均值。计时用 `timeit.default_timer()`，最后打印 `Total training time: x.xxx seconds`。

### `model_0` 的数字：5 个 epoch，几乎还在瞎猜 `[23:36:55]`

![课堂代码或演示界面：`model_0` 的数字：5 个 epoch，几乎还在瞎猜](../slides/04_23-40-45.webp)

*课堂代码或演示界面截图，时间戳 `[23:40:45]`。对应讲解：「`model_0` 的数字：5 个 epoch，几乎还在瞎猜」。*

![课堂代码或演示界面：`model_0` 的数字：5 个 epoch，几乎还在瞎猜](../slides/04_23-47-01.webp)

*课堂代码或演示界面截图，时间戳 `[23:47:01]`。对应讲解：「`model_0` 的数字：5 个 epoch，几乎还在瞎猜」。*

```python
torch.manual_seed(42)
torch.cuda.manual_seed(42)
NUM_EPOCHS = 5
model_0 = TinyVGG(input_shape=3, hidden_units=10,
                  output_shape=len(train_data_simple.classes)).to(device)
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(params=model_0.parameters(), lr=0.001)
# 再调用 train(...)
```

三类问题如果完全乱猜（或永远猜同一类），准确率基线大约是 **1/3 ≈ 33%**。课堂上他强调：就算你每张都猜 pizza，因为三类大致均衡，也大概能到 **33%**；模型必须稳定超过这条线，才算真正学到了东西。

官方配套笔记本里，`model_0`（简单变换、无 TrivialAugment）一次保存的运行结果是：

| Epoch | train_loss | train_acc | test_loss | test_acc |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1078 | 0.2578 | 1.1360 | **0.2604** |
| 2 | 1.0847 | 0.4258 | 1.1620 | **0.1979** |
| 3 | 1.1157 | 0.2930 | 1.1697 | **0.1979** |
| 4 | 1.0956 | 0.4141 | 1.1384 | **0.1979** |
| 5 | 1.0985 | 0.2930 | 1.1426 | **0.1979** |

- 训练准确率在 **25.8%–42.6%** 之间晃，没有稳定爬升；
- 测试准确率从 **26.04%** 掉到 **19.79%**，低于 33% 的乱猜线；
- 训练和测试损失都在 **1.08–1.17** 附近（三类交叉熵，乱猜时的理论值大约是 `ln(3) ≈ 1.099`），几乎没降下去；
- **Total training time: 4.935 seconds**。课堂上他口播是「大约 **7 秒**出头」——同一段代码，秒数随 GPU / Colab 当时分配的机器而变，**4.9 秒和约 7 秒都说得通**，不必对到小数点。

结论：这个基准在 5 个 epoch、225 张小图、64×64、1 万个参数的设定下，**基本还没有拟合数据**。这不是「代码一定写错了」（损失能算、循环能跑、准确率在随机附近），而是实验设定太轻、训练太短。后面会用损失曲线把「没学到」这件事看清楚，再试数据增强。

---

## 画损失曲线，并讲清过拟合与欠拟合 `[23:47:19]` – `[24:20:59]`

### `plot_loss_curves` `[23:47:19]`

![课堂代码或演示界面：`plot_loss_curves`](../slides/04_23-53-26.webp)

*课堂代码或演示界面截图，时间戳 `[23:53:26]`。对应讲解：「`plot_loss_curves`」。*

![课堂代码或演示界面：`plot_loss_curves`](../slides/04_23-58-01.webp)

*课堂代码或演示界面截图，时间戳 `[23:58:01]`。对应讲解：「`plot_loss_curves`」。*

![课堂代码或演示界面：`plot_loss_curves`](../slides/04_24-03-27.webp)

*课堂代码或演示界面截图，时间戳 `[24:03:27]`。对应讲解：「`plot_loss_curves`」。*

```python
def plot_loss_curves(results: Dict[str, List[float]]):
    loss, test_loss = results["train_loss"], results["test_loss"]
    accuracy, test_accuracy = results["train_acc"], results["test_acc"]
    epochs = range(len(loss))
    plt.figure(figsize=(15, 7))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, loss, label="train_loss")
    plt.plot(epochs, test_loss, label="test_loss")
    plt.title("Loss"); plt.xlabel("Epochs"); plt.legend()
    plt.subplot(1, 2, 2)
    plt.plot(epochs, accuracy, label="train_accuracy")
    plt.plot(epochs, test_accuracy, label="test_accuracy")
    plt.title("Accuracy"); plt.xlabel("Epochs"); plt.legend()
```

理想情况：损失随 epoch **下降**（训练、测试一起降），准确率 **上升** 并逐渐靠拢。`model_0` 的曲线几乎是平的或来回抖，测试准确率没有往 33% 以上走——从图形上就能判断模型还没工作起来。

### 过拟合 vs 欠拟合 `[24:06:36]`

![课堂代码或演示界面：过拟合 vs 欠拟合](../slides/04_24-13-02.webp)

*课堂代码或演示界面截图，时间戳 `[24:13:02]`。对应讲解：「过拟合 vs 欠拟合」。*

![课堂代码或演示界面：过拟合 vs 欠拟合](../slides/04_24-14-52.webp)

*课堂代码或演示界面截图，时间戳 `[24:14:52]`。对应讲解：「过拟合 vs 欠拟合」。*

![课堂代码或演示界面：过拟合 vs 欠拟合](../slides/04_24-20-30.webp)

*课堂代码或演示界面截图，时间戳 `[24:20:30]`。对应讲解：「过拟合 vs 欠拟合」。*

这是本章概念上最重要的一段，后面选改进手段都靠它。

- **过拟合（overfitting）**：训练损失很低、训练准确率很高，但测试损失上升、测试准确率明显更差。模型把训练集「记住了」，泛化不好。曲线上典型的是：训练损失持续下降，测试损失降了一段又翘起来，两条线分开。
- **欠拟合（underfitting）**：训练和测试都表现不好，损失降不下去，准确率在随机附近。模型还没学到足够的模式。曲线上两条线可能都很高、或只是缓慢下降。
- 有时二者的迹象会同时出现，需要结合绝对水平（有没有超过 33%）和相对水平（训练是不是远好于测试）一起看。

针对过拟合，常见手段包括：更多（或更多样）的训练数据、**数据增强**、简化模型、Dropout / 权重衰减、早停、换预训练模型等。针对欠拟合： **训练更长时间**、换更合适 / 更大的模型、减少过度的正则或增强、检查标签和变换有没有写错、用预训练特征（迁移学习，后面章节会讲）等。

课堂上他对 `model_0` 的判断是：**当前更像欠拟合**——损失「还可以更低」，还没有出现「训练很好、测试变差」的分叉。所以下一步试数据增强，本身是对付过拟合的工具，**用在欠拟合的模型上不一定会变好**；他们仍然做这个实验，是为了练习对比，并亲口验证「增强不是万能药」。

---

## 带 `TrivialAugmentWide` 的 `model_1`，以及两条曲线的对比 `[24:20:59]` – `[24:54:12]`

### 准备增强后的 DataLoader `[24:20:59]`

![课堂代码或演示界面：准备增强后的 DataLoader](../slides/04_24-25-03.webp)

*课堂代码或演示界面截图，时间戳 `[24:25:03]`。对应讲解：「准备增强后的 DataLoader」。*

![课堂代码或演示界面：准备增强后的 DataLoader](../slides/04_24-30-53.webp)

*课堂代码或演示界面截图，时间戳 `[24:30:53]`。对应讲解：「准备增强后的 DataLoader」。*

```python
train_transform_trivial_augment = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.TrivialAugmentWide(num_magnitude_bins=31),
    transforms.ToTensor(),
])
test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),  # 测试不做增强
])

train_data_augmented = datasets.ImageFolder(train_dir, transform=train_transform_trivial_augment)
test_data_simple = datasets.ImageFolder(test_dir, transform=test_transform)

BATCH_SIZE = 32
NUM_WORKERS = os.cpu_count()
torch.manual_seed(42)
train_dataloader_augmented = DataLoader(train_data_augmented, batch_size=BATCH_SIZE,
                                        shuffle=True, num_workers=NUM_WORKERS)
test_dataloader_simple = DataLoader(test_data_simple, batch_size=BATCH_SIZE,
                                    shuffle=False, num_workers=NUM_WORKERS)
```

注意测试集继续用简单变换；比较两个模型时，**测试数据应尽量一致**。

### 训练 `model_1` 的数字 `[24:32:13]`

![课堂代码或演示界面：训练 `model_1` 的数字](../slides/04_24-37-19.webp)

*课堂代码或演示界面截图，时间戳 `[24:37:19]`。对应讲解：「训练 `model_1` 的数字」。*

![课堂代码或演示界面：训练 `model_1` 的数字](../slides/04_24-41-54.webp)

*课堂代码或演示界面截图，时间戳 `[24:41:54]`。对应讲解：「训练 `model_1` 的数字」。*

![课堂代码或演示界面：训练 `model_1` 的数字](../slides/04_24-48-59.webp)

*课堂代码或演示界面截图，时间戳 `[24:48:59]`。对应讲解：「训练 `model_1` 的数字」。*

同样的 `TinyVGG`、同样 5 个 epoch、同样 Adam(`lr=0.001`)、同样 `CrossEntropyLoss`，只换训练 DataLoader。官方笔记本保存的一次运行：

| Epoch | train_loss | train_acc | test_loss | test_acc |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.1074 | 0.2500 | 1.1058 | **0.2604** |
| 2 | 1.0791 | 0.4258 | 1.1382 | **0.2604** |
| 3 | 1.0803 | 0.4258 | 1.1685 | **0.2604** |
| 4 | 1.1285 | 0.3047 | 1.1623 | **0.2604** |
| 5 | 1.0880 | 0.4258 | 1.1472 | **0.2604** |

- 测试准确率卡在 **26.04%**，没有超过乱猜线；
- 训练准确率最高到 **42.58%**，但不稳定；
- **Total training time: 4.924 seconds**。课堂上口播两个模型都是「大约 **7 秒**出头」，和官方保存的约 **4.9 秒**同属「几秒钟跑完」的量级。

他当场的判断：**带数据增强的 `model_1` 并没有优于不带增强的 `model_0`**（在他屏幕上，反而是 `model_0` 的训练/测试指标看起来更好一些）。原因和他预先暗示的一样：当时模型还没有过拟合，增强不是最对症的下一步。更值得试的，可能是 **把 `model_0` 训得更久**、或换更大的模型 / 迁移学习。他们仍然把两条损失曲线画在同一张图上，练习「用图形比较实验」。

把两个 `results` 字典画在一起时，关注：损失有没有往下走、准确率有没有从左下往右上走。课堂上他看到两条线都「好像往对的方向走了一点点」，但绝对值仍不够好。**不要指望 5 个 epoch、225 张 64×64 的图，就能得到一个能上线的食物分类器**——这一章的目标是把流程和诊断方法练会。

---

## 对一张自定义照片做预测 `[24:54:12]` – `[25:38:56]`

![课堂截图：对一张自定义照片做预测](../slides/04_24-57-58.webp)

*课堂截图截图，时间戳 `[24:57:58]`。对应讲解：「对一张自定义照片做预测」。*

![课堂代码或演示界面：对一张自定义照片做预测](../slides/04_25-09-45.webp)

*课堂代码或演示界面截图，时间戳 `[25:09:45]`。对应讲解：「对一张自定义照片做预测」。*

![课堂代码或演示界面：对一张自定义照片做预测](../slides/04_25-15-16.webp)

*课堂代码或演示界面截图，时间戳 `[25:15:16]`。对应讲解：「对一张自定义照片做预测」。*

![课堂代码或演示界面：对一张自定义照片做预测](../slides/04_25-20-41.webp)

*课堂代码或演示界面截图，时间戳 `[25:20:41]`。对应讲解：「对一张自定义照片做预测」。*

![课堂代码或演示界面：对一张自定义照片做预测](../slides/04_25-29-17.webp)

*课堂代码或演示界面截图，时间戳 `[25:29:17]`。对应讲解：「对一张自定义照片做预测」。*

![课堂代码或演示界面：对一张自定义照片做预测](../slides/04_25-37-22.webp)

*课堂代码或演示界面截图，时间戳 `[25:37:22]`。对应讲解：「对一张自定义照片做预测」。*

模型再弱，也要会走完整的「训练之外的一张图 → 预测」流程，因为这才是应用时会发生的事。

典型步骤：

1. **准备一张模型没在训练集里见过的图**（官方示例会从仓库下载一张自定义食物图，保存到 `data/` 或类似路径）；
2. 用 `PIL` 或 `torchvision.io.read_image` 读进来。若得到的是 **`uint8`、0–255** 的张量，需要除以 255，变成和训练时 `ToTensor()` 一样的 **0.0–1.0、float32**；
3. 用 **和测试集相同的形状变换**（这里是 `Resize(64, 64)`，必要时再 `ToTensor`），得到 `[3, 64, 64]`；
4. **补上 batch 维**：`unsqueeze(dim=0)` → `[1, 3, 64, 64]`，再 `.to(device)`；
5. `model.eval()` + `torch.inference_mode()` 做前向，得到 3 个 logit，再 `softmax` 得到概率，`argmax` 得到类别下标；
6. 用 `class_names[idx]` 还原成 `pizza` / `steak` / `sushi`。把下标从 GPU 拿回 CPU 再索引列表，否则可能报错；
7. 把原图（或 resize 后的图）和预测标签画出来。

官方笔记本里，对那张自定义图、用训练过的模型做前向，一次保存的输出是：

```text
Prediction logits:        tensor([[ 0.1172,  0.0160, -0.1425]], device='cuda:0')
Prediction probabilities: tensor([[0.3738, 0.3378, 0.2883]], device='cuda:0')
Prediction label:         tensor([0], device='cuda:0')   → 'pizza'
```

三个概率是 **0.3738 / 0.3378 / 0.2883**，非常接近均匀的 1/3，只是略偏向 pizza。模型「选了 pizza」，但 **几乎没有自信**——这和前面测试准确率仍在 20%–26% 是一致的。课上他也指出：从高分辨率原图硬缩到 64×64 后，肉眼都不好认，这会进一步伤害准确率。

他把这套步骤收成 `pred_and_plot_image(model, image_path, class_names, transform, device)`，以后对任意路径只要调一次函数。常见坑：

- 忘了把 **0–255 转成 0–1**，分布和训练时不一致；
- 忘了 **unsqueeze batch 维**，或通道顺序不对；
- 模型和图像不在同一设备；
- 用训练时的随机增强来做推理（推理应使用确定的预处理）。

---

## 第 4 章小结、练习与课外资料 `[25:38:56]` – `[25:48:17]`

![课堂代码或演示界面：第 4 章小结、练习与课外资料](../slides/04_25-44-38.webp)

*课堂代码或演示界面截图，时间戳 `[25:44:38]`。对应讲解：「第 4 章小结、练习与课外资料」。*

自查清单：

- 从 GitHub 下载并解压 `pizza_steak_sushi.zip`，确认 **训练 225 张**（pizza 78、steak 75、sushi 72）、**测试 75 张**（pizza 25、steak 19、sushi 31）；
- 理解并使用标准图像分类目录格式；
- 用 `transforms.Compose` 做 `Resize(64, 64)` + `ToTensor`（以及演示用的翻转、`TrivialAugmentWide`）；记住 **增强通常只做在训练集**；
- 用 **`ImageFolder`** 和自己写的 **`ImageFolderCustom`**（`find_classes` + `__len__` + `__getitem__`）加载同一份数据，长度和 `class_to_idx` 一致；
- DataLoader：`batch_size=32`，`num_workers=os.cpu_count()`，训练 `shuffle=True`；
- 把 TinyVGG 改成 **3 通道、64×64、3 类**，用打印形状和 **`torchinfo`** 确认分类头是 **2560→3**，全模型 **10,693** 个参数；
- 损失 `CrossEntropyLoss`，优化器 **`Adam(lr=0.001)`**，训练 **5** 个 epoch；
- `model_0` 官方保存结果：测试准确率落到 **0.1979**，总时间 **4.935 秒**（课堂口播约 7 秒）；`model_1`（训练带 TrivialAugment）测试准确率停在 **0.2604**，时间 **4.924 秒**，**并没有优于 `model_0`**；
- 乱猜基线约 **33%**；当前更像 **欠拟合**，所以增强不是最对症的改进；
- 会画损失曲线，能区分过拟合 / 欠拟合；
- 会把一张自定义图变成正确形状的张量并预测；官方示例概率约 **[0.3738, 0.3378, 0.2883]**，标签是 pizza，但几乎没有把握。

练习和 Extra curriculum 在 **https://www.learnpytorch.io/04_pytorch_custom_datasets/** 末尾，仓库 `extras/exercises` 与 `extras/solutions` 有模板。练习里会问：模型表现不好时你能想出哪 **3** 种改进；以及把 hidden units 加倍、训 **20** 个 epoch 会发生什么等。**先自己做再看解答。** 下一章会把这一章的代码拆成 Python 脚本，走向模块化。

---

