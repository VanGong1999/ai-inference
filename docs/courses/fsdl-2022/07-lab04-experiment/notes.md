# FSDL 2022｜Lab 04: Experiment Management 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——**为什么机器学习模型开发需要实验管理**，终端输出为什么会丢失，**TensorBoard** 作为本地实验跟踪工具能做什么、在哪里开始不够用，**Weights & Biases（W&B）** 如何用很少的代码接入训练脚本，W&B 单次运行页面的各个标签页（**Overview**、**Charts**、**System**、**Model**、**Logs**、**Files**、**Artifacts**），用 **W&B Tables** 对模型输入输出做探索性数据分析，用 **Projects** 组织、过滤和比较大量实验，用 **Artifacts** 给 checkpoint 和表格做版本管理，用 **wandb API** 以编程方式取回指标和 artifact，用 **Reports** 把记录下来的数据整理成仪表盘、PR 文档和博客式报告，用 **Sweeps** 做超参数搜索，以及本实验的四个练习。重点已用**加粗**标出。
>
> 关键 notebook、代码、训练输出和 W&B 界面截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 04: Experiment Management (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=NEGDJuINE9E |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下第 **7** 集） |
| 时长 | **32:10**（**1930** 秒） |
| 上传 | **2022-08-18**；频道 **The Full Stack** |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 讲者 | **Charles Frye**（屏幕上的 W&B 账号 **cfrye59**，PR 报告署名 Charles Frye） |
| 配套 notebook | [Lab 04 Colab](https://fsdl.me/lab04-colab)（屏幕上的文件名 **lab04_experiments.ipynb**） |
| 代码仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Why do we need experiment management? |
| 02:24 | Tracking experiments with TensorBoard |
| 04:16 | Experiment management with Weights & Biases |
| 06:48 | A guided tour of the W&B run interface |
| 12:12 | Exploratory data analysis with W&B Tables |
| 14:00 | Project management with W&B |
| 16:27 | Artifact versioning with W&B |
| 18:52 | Programmatic API access to W&B |
| 20:14 | Collaboration tools in W&B |
| 25:00 | Hyperparameter sweeps in W&B |
| 28:15 | Overview of exercises |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**，字幕覆盖从 00:00 到约 32:05 的完整讲解。notebook 里有、但视频快速滚过或没有逐条讲解的文字，按 notebook 内容补充，并在正文标明。专名和数字以**屏幕为准**；口播与屏幕不一致的地方见文末「数字核对与口播勘误」。

**画面说明**：本集是 Colab notebook 和 W&B 网页的演示。截图均为源视频**完整 16:9** 帧，**1920×1080**，没有裁切。讲者的圆形摄像头属于原画面，予以保留。Colab 顶部横幅写着 “This notebook is open with private outputs. Outputs will not be saved.”

---

## 目录

1. [开场：Lab 04 与 Experiment Management](#1-开场lab-04-与-experiment-management)
2. [为什么需要实验管理：终端输出会丢什么](#2-为什么需要实验管理终端输出会丢什么)
3. [用 TensorBoard 做本地实验跟踪](#3-用-tensorboard-做本地实验跟踪)
4. [用 Weights & Biases 做实验管理](#4-用-weights--biases-做实验管理)
5. [W&B 单次运行界面导览](#5-wb-单次运行界面导览)
6. [运行结束：notebook 里的摘要，以及把 W&B 页面嵌进 notebook](#6-运行结束notebook-里的摘要以及把-wb-页面嵌进-notebook)
7. [用 W&B Tables 做探索性数据分析](#7-用-wb-tables-做探索性数据分析)
8. [用 W&B Projects 管理大量实验](#8-用-wb-projects-管理大量实验)
9. [用 W&B Artifacts 做版本管理](#9-用-wb-artifacts-做版本管理)
10. [用 API 以编程方式访问 W&B](#10-用-api-以编程方式访问-wb)
11. [协作工具：W&B Reports](#11-协作工具wb-reports)
12. [用 W&B Sweeps 做超参数搜索](#12-用-wb-sweeps-做超参数搜索)
13. [练习概览](#13-练习概览)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [本集关键链接速查](#16-本集关键链接速查)
17. [附录：本集时间线](#17-附录本集时间线)

---

## 1. 开场：Lab 04 与 Experiment Management

![开场：讲者在终端监控画面前介绍 Lab 04](slides/01_intro_speaker.webp)

**00:00** 讲者开场：欢迎回到 **Full Stack Deep Learning**，现在进入 **Lab 4：实验管理（experiment management）**。

开场画面是讲者的圆形摄像头叠在终端壁纸上。壁纸里能看到 `htop` 进程列表，以及 `nvidia-smi`：日期 **Tue Aug 16 14:50:05 2022**，**NVIDIA-SMI 470.86**，GPU **NVIDIA GeForce**。这只是背景。

本集要学三件事：

- **为什么实验管理对机器学习模型开发如此重要**；
- 在开发**文本识别器（text recognizer）**时，课程是**怎样使用实验管理**的；
- 最后详细走过用 **Weights & Biases** 做机器学习模型开发实验管理的**工作流程**。

![Lab 04: Experiment Management 的标题页与 What You Will Learn](slides/02_lab04_title_what_you_will_learn.webp)

notebook 标题是 **Lab 04: Experiment Management**。**What You Will Learn** 列出：

- 实验管理如何给机器学习模型开发带来**可观测性（observability）**；
- 开发 Text Recognizer 时用到了实验管理的**哪些功能**；
- 使用 **Weights & Biases** 做实验管理的工作流，包括**指标记录（metric logging）**、**artifact 版本管理（artifact versioning）**和**超参数优化（hyperparameter optimization）**。

下面的 **Setup** 说明：如果在 Google Colab 上运行，下面的单元会完成完整的环境设置，大约需要**三分钟**。设置单元里 `lab_idx = 4`。notebook 还说明：本 lab 有大量嵌入的 iframe，窗口宽一些效果更好；下面的单元在 `full_width` 为 `True` 时把 notebook 拉到浏览器窗口那么宽，其中 `frame_height = 720`。

---

## 2. 为什么需要实验管理：终端输出会丢什么

![第一个训练单元：用 LineCNNTransformer 在 IAMLines 上训练两个 epoch](slides/03_first_training_cell.webp)

**约 00:27** 为了理解为什么实验管理对机器学习模型开发很重要，先**启动一个实验**。这个单元用 **Lab 02a** 引入的训练脚本 `training/run_experiment.py`，在**一种新的数据**上训练**一种新的模型**。

notebook 说明：这里用的是 **Lab 03** 那样的 **CNN 编码器 + Transformer 解码器**，但做了一些改动以便更快迭代——和 **Lab 02b** 一样，每次只处理**单行文本**（`IAMLines`），并且使用更小的 CNN（`LineCNNTransformer`）。

屏幕文字：**The cell below will train a model on 10% of the data for two epochs.** 在普通硬件上最多需要几分钟（包括数据下载和预处理），运行期间可以继续往下读。

```python
%%time
import torch

gpus = int(torch.cuda.is_available())

%run training/run_experiment.py --model_class LineCNNTransformer --data_class IAMLines \
  --loss transformer --batch_size 32 --gpus {gpus} --max_epochs 2 \
  --limit_train_batches 0.1 --limit_val_batches 0.1 --limit_test_batches 0.1 --log_every_n_steps 10
```

也就是：`--batch_size 32`、`--max_epochs 2`，训练、验证、测试都只取 **0.1**（10%）的 batch，每 **10** 步记录一次。

![训练输出：硬件信息、LineCNNTransformer 的模型摘要与 epoch 进度条](slides/04_training_output_model_summary.webp)

模型一开始训练，命令行就立刻打印出大量信息：**机器上在跑什么**、**模型的信息**，然后是**训练集和验证集上的性能指标**。这些信息对了解模型训练、从数据中学习的过程都很重要。

屏幕上的输出依次是：

```text
INFO:pytorch_lightning.utilities.rank_zero:GPU available: True, used: True
INFO:pytorch_lightning.utilities.rank_zero:TPU available: False, using: 0 TPU cores
INFO:pytorch_lightning.utilities.rank_zero:IPU available: False, using: 0 IPUs
INFO:pytorch_lightning.utilities.rank_zero:HPU available: False, using: 0 HPUs
   | Name                        | Type               | Params
------------------------------------------------------------------
0  | model                       | LineCNNTransformer | 4.3 M
1  | model.line_cnn              | LineCNN            | 1.6 M
2  | model.embedding             | Embedding          | 21.2 K
3  | model.fc                    | Linear             | 21.3 K
4  | model.pos_encoder           | PositionalEncoding | 0
5  | model.transformer_decoder   | TransformerDecoder | 2.6 M
6  | train_acc                   | Accuracy           | 0
7  | val_acc                     | Accuracy           | 0
8  | test_acc                    | Accuracy           | 0
9  | val_cer                     | CharacterErrorRate | 0
10 | test_cer                    | CharacterErrorRate | 0
11 | loss_fn                     | CrossEntropyLoss   | 0
------------------------------------------------------------------
4.3 M     Trainable params
0         Non-trainable params
4.3 M     Total params
17.189    Total estimated model params size (MB)
Model State Dict Disk Size: 17.23 MB
```

- 模型整体 **4.3 M** 参数；其中 `line_cnn` **1.6 M**，`transformer_decoder` **2.6 M**，`embedding` **21.2 K**，`fc` **21.3 K**。
- **4.3 M** 可训练参数，**0** 不可训练参数；估计模型参数大小 **17.189 MB**，state dict 磁盘大小 **17.23 MB**。
- 输出最上方有一行提示：`INFO:pytorch_lightning.utilities.rank_zero:Trainer already configured with model summary callbacks: [<class 'pytorch_lightning.callbacks.model_summary.ModelSummary'>]. Skipping setting ...`，说明 Trainer 已经配置了 ModelSummary callback。

进度条显示 `Epoch 1: 100%`、`35/35 [00:13<00:00, 2.67it/s, loss=3.21, v_num=1, val...`，进度条右侧被讲者摄像头挡住；下面一行是 `INFO:pytorch_lightning.accelerators.gpu:LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]`，再下面是 `Testing DataLoader 0: 0%`。这个训练单元最后显示 **42s completed at 3:03 PM**。

![为什么需要实验管理：自己写日志代码的四个难点](slides/05_why_experiment_management.webp)

notebook 接着说明：**模型训练时会计算很多指标**——训练集和验证集上的 loss、**字符错误率（character error rate, CER）**——并打印到终端。这是由 `LightningModule` 内置的 `.log` 方法完成的，是一种**不离开运行环境**就能获得实验基本信息的直接方式。学会阅读命令行里流动的数字，是机器学习工程师的一种**必经之路（rite of passage）**，但要看看这里**看不到什么**：

- **只能看到最近的指标值。** 指标在流动时能看到，但**不断被覆盖**；也无法把它们和**时间戳、step 或 epoch** 对应起来。
- **看不到系统指标。** 不另开进程，就看不到 GPU 利用率、CPU RAM 还剩多少、I/O 带宽是否饱和；即使另开了进程，这些值也**不会被保存和时间戳化**，无法和训练中的其他事情关联。
- **随着实验越来越多、改代码、开新终端，现在能看到或能查到的信息也会消失。** 比如训练中看到一条奇怪的错误信息，会话结束后 stdout 没了，错误还能复现吗？当时在哪个 git 分支、哪个 commit？有没有未提交的修改？传了哪些参数？
- **checkpoint 已经保存到磁盘**，但能不能把 checkpoint 和它的指标（准确率方面的，以及性能方面的）关联起来？实验越来越多时，会想要筛选和切分，比如看带 `--lr 0.001` 的模型是否普遍好于或差于 `--lr 0.0001` 的模型。

所以需要**保存并记录所有这些信息**，让模型训练变得**可观测（observable）**：通过看日志和源码来理解、做决定、调试模型训练，而**不必重新跑一遍**。

讲者的口播补充：

- 如果**不对训练过程做进一步的记录（instrumentation）**，所有这些信息都会丢失。已经能看到 loss 这类指标的打印值在训练中**被覆盖**。
- 如果**重启 notebook**，输出会消失；如果在命令行里运行，**关掉窗口**输出就没了，而且可能**无法重建**传给训练脚本的参数。
- 真正需要的是把这些信息**保存、记录下来**，并给日志附上**额外的元数据**，例如 **git 仓库的状态**和**数值被测量时的时间戳**，这样就能把各项测量相互关联、长期保存，保留实验过程的记录。
- **在过去**，人们会用 **Google Sheets** 或别的临时方案，甚至自己写一个。这要花很多时间和精力在一件**并非模型开发核心**的事情上：它对模型开发很重要，但不是直接的模型开发工作。
- 这正是应该**使用已经包含大量最佳实践和扎实工程的框架和库**的场景，它们还能让代码更容易在项目之间迁移。

如果必须自己写保存这些信息的日志代码，会遇到很多麻烦。notebook 列了四点：

1. **代码量很大，而且不是构建 ML 系统的核心。** 要可靠地保存版本控制信息，就得非常精通所用的版本控制系统，这会挤占掌握数据、模型和问题领域的时间。
2. **很容易忘记记录自己还没意识到会很关键的东西。** 网络流量、磁盘 I/O、GPU/CPU 同步的数据平时不重要，直到训练进行了 **12 小时**后突然变得很慢，却找不到瓶颈在哪里。
3. **一旦开始记录所有必要信息，可能会发现它性能不够好**——为了调试性能问题写的代码本身**拖垮了性能**。
4. **只记录还不够。** 这些字节数据必须能在 **GUI** 里让人看懂，并且能通过 **API** 搜索，否则太难使用。

---

## 3. 用 TensorBoard 做本地实验跟踪

![Local Experiment Tracking with Tensorboard：用 bash 命令找到最新的日志目录](slides/06_find_latest_tensorboard_log.webp)

**02:24** 跟踪机器学习实验过程的**经典工具是 TensorBoard**。实际上，之前的训练运行**一直在用它**：记录的各种信息都可以通过 TensorBoard 访问，只是还没有去看。

notebook 标题是 **Local Experiment Tracking with Tensorboard**：

> Luckily, we don't have to. PyTorch Lightning integrates with other libraries for additional logging features, and it makes logging very easy.
>
> The `.log` method of the `LightningModule` isn't just for logging to the terminal.
>
> It can also use a logger to push information elsewhere.
>
> By default, we use TensorBoard via the Lightning `TensorBoardLogger`, which has been saving results to the local disk.

也就是说：**LightningModule 的 `.log` 不只往终端写**，它还可以用 logger 把信息推到别处。默认使用 Lightning 的 `TensorBoardLogger`，结果一直保存在本地磁盘。

找到最新日志目录的单元：

```python
# we use a sequence of bash commands to get the latest experiment's directory
#  by hand, you can just copy and paste it from the terminal

list_all_log_files = "find training/logs/lightning_logs/"  # find avoids issues ls has with \n in filenames
filter_to_folders = "grep '_[0-9]*$'"  # regex match on end of line
sort_version_descending = "sort -Vr"  # uses "version" sorting (-V) and reverses (-r)
take_first = "head -n 1"  # the first n elements, n=1
```

```python
latest_log, = ! {list_all_log_files} | {filter_to_folders} | {sort_version_descending} | {take_first}
latest_log
```

```python
!ls -lh {latest_log}
```

讲者说明 TensorBoard **像 Jupyter 一样**，是一个**独立运行的服务**：启动它，然后从另一个进程里查看。可以在 notebook 里用一点 **notebook magic** 启动，同样的命令在终端里也能用，只是要打开浏览器，指向相应的 host 和 port。

notebook 里启动 TensorBoard 的代码：

```python
%load_ext tensorboard
```

```python
# same command works in terminal, with "{arguments}" replaced with values or "$VARIABLES"

port = 11717  # pick an open port on your machine
host = "0.0.0.0" # allow connections from the internet
                 #   watch out! make sure you turn TensorBoard off

%tensorboard --logdir {latest_log} --port {port} --host {host}
```

如果这台机器上跑过很多实验，可以把 TensorBoard 指向整个 `lightning_logs` 目录，而不是单个实验：

```python
%tensorboard --logdir training/logs/lightning_logs --port {port + 1} --host "0.0.0.0"
```

![TensorBoard：epoch 曲线，Smoothing 0.6，横轴为 STEP](slides/07_tensorboard_epoch_chart.webp)

**约 03:10** 运行这些单元，查看 TensorBoard。界面顶部提示：

```text
Reusing TensorBoard on port 11717 (pid 377), started 0:23:19 ago. (Use 'kill 377' to kill it.)
```

- 标签页：**SCALARS**、**TIME SERIES**。
- 左侧控制：**Smoothing 0.6**；**Horizontal Axis** 选中 **STEP**；**Runs** 里是 `training/logs/lightning_logs/version_0`。
- **epoch** 曲线：横轴刻度 **10、15、20、25、30、35、40、45、50、55**，纵轴刻度 **0、0.2、0.4、0.6、0.8**。step **28** 之前保持为 0，然后跳到约 **0.45**，再上升到 step **55** 附近的约 **0.9**。
- 下方是 **optimizer** 分组下的 `optimizer/lr-Adam`。

TensorBoard 会把随时间记录的所有指标**画成图表**。这个 TensorBoard 单元显示 **0s completed at 3:07 PM**。

![TensorBoard 的 train/loss：纵轴刻度在 3.24 到 3.25 之间](slides/08_tensorboard_train_loss.webp)

展开 **train** 分组后看到 **train/loss**。纵轴刻度从上到下是 **3.25、3.25、3.24、3.24、3.24**，曲线先上升、再下降。可见这段训练里训练损失的变化幅度很小。

![TensorBoard 的 validation 分组：validation/cer 接近 2，validation/loss 的绘图区为空](slides/09_tensorboard_validation_cer_loss.webp)

展开 **validation** 分组：

- **validation/cer**：纵轴刻度 **0.5、1、1.5、2、2.5、3、3.5**，曲线是一条略低于 **2** 的水平线，横轴从约 **30** 到 **55**。两个 epoch、只用 10% 数据的短训练，字符错误率还很高。
- **validation/loss**：纵轴刻度 **0.1、0.3、0.5、0.7、0.9**，绘图区里看不到曲线。此时左侧勾选了 **Ignore outliers in chart scaling**，坐标范围被压在 1 以下，而后面 W&B 里同类训练的 validation/loss 在 3 左右，曲线落在了显示范围之外。

讲者说：在这里可以找到**训练集和验证集上的性能**在模型拟合过程中的变化。

![TensorBoard 的清理单元，以及 Experiment Management with Weights & Biases 的标题](slides/10_tensorboard_cleanup_cell.webp)

**TensorBoard 对查看单个实验的结果效果不错**，但一旦要**跨多个实验比较**，或者**跨实验分组**，使用体验就开始变差。notebook 补充：实验数量很多时很难从图表中的一条线跳到该实验或该指标的元数据；切换不同类型的实验、比较不同机器上的实验、与他人协作都尤其困难，而这些正是应用成熟、团队成长后的重要工作流。

另外，因为它是**独立服务**，需要做很多管理工作，例如这个专门**清理之前启动的 TensorBoard 进程**的单元。notebook 说明：用完后要关掉 TensorBoard，把 `done_with_tensorboard` 改成 `True` 即可；如果上面的单元启动失败，尤其是在多次运行本 lab 之后，就运行这个单元。

```python
import tensorboard.manager

# get the process IDs for all tensorboard instances
pids = [tb.pid for tb in tensorboard.manager.get_all()]

done_with_tensorboard = False

if done_with_tensorboard:
    # kill processes
    for pid in pids:
        !kill {pid} 2> /dev/null

    # remove the temporary files that sometimes persist, see https://stackoverflow.com/a/59582163
    !rm -rf {tensorboard.manager._get_info_dir()}
```

讲者的判断：**用 TensorBoard，实际上是在运行一个数据库来记录信息，再在上面运行一个带图形界面的 Web 应用。** 这对 Web 开发者是很常见的工作流，但**超出了大多数机器学习工程师的技能范围**，最后会分散注意力——真正想做的是做出好的机器学习产品和应用。

---

## 4. 用 Weights & Biases 做实验管理

**04:16** 从本地运行的 TensorBoard 走向实验管理，有很多种方式。notebook 这一节详细讨论了一些选项及其优缺点。讲者说 notebook 这一节详细走过这些选项和它们的优缺点，但视频里直接转到推荐的工具；下面按 notebook 文字补充：

- **tensorboard.dev**：运行 `tensorboard dev upload` 指向日志目录即可。但免费服务有严格限制：**1GB** 张量数据和 **1GB** 二进制数据。单个 Text Recognizer 模型 checkpoint 约 **100MB**，对有用的模型来说并不算大。而且**所有数据都是公开的**，如果上传模型的输入输出，任何找到链接的人都能看到。它很适合某些学术和开源项目，但不适合工业界的机器学习。
- **git LFS**：可以用它跟踪二进制数据和张量数据，这些数据往往比指标更敏感。Hugging Face 生态使用 TensorBoard 和 git LFS，其中 **Hugging Face Hub** 是类似 GitHub、但首先为模型和数据集协作设计的 git 服务器，可以和模型一起托管 TensorBoard，官方没有存储上限，也避免了 GitHub 上 git LFS 的带宽和存储费用。但课程**不希望把软件版本控制和实验管理混在一起**：一是使用 Hub 需要维护额外的 git remote，对很多工程团队要求太高；二是 git 式版本管理不适合日志——一边实时看着训练，一边每次记录事件都创建一个 commit，并不合理。课程更倾向于**用数据库解决实验管理**的系统。
- 主要的**开放治理（open governance）**工具是 **MLflow**，此外还有一些封闭治理和/或闭源的工具。这些工具一般不需要操心托管（除非数据治理规定要求自托管）。

**Full Stack Deep Learning 推荐的是 Weights & Biases。** 课程认为 W&B 提供：

- **最好的用户体验**：无论是 Python SDK，还是查看实验的图形界面；
- **与其他工具最好的一些集成**：如 **PyTorch Lightning**、**Keras**、**Jupyter**，甚至 **TensorBoard**；
- **最好的协作工具**。

notebook 还说明：下面会注意区分哪些日志和管理功能来自 Lightning 的通用接口，哪些是 W&B 特有的。

![W&B 集成代码：把 logger 换成 WandbLogger，并调用 watch 和 log_hyperparams](slides/11_wandb_integration_code.webp)

**最大的好处之一**：如果使用 **PyTorch Lightning**、**Hugging Face** 或 **Keras** 这类框架，把 W&B 加进现有的实验运行代码**非常容易**，相对于得到的大量额外功能而言。

notebook：**We get most of our new experiment management features just by changing a single variable, `logger`, from `TensorboardLogger` to `WandbLogger` and adding two lines of code.**

屏幕上用 grep 展示的集成代码被橙色框标出：

```python
!grep "args.wandb" -A 5 training/run_experiment.py | head -n 6
```

```text
    if args.wandb:
        logger = pl.loggers.WandbLogger(log_model="all", save_dir=str(log_dir), job_type="train")
        logger.watch(model, log_freq=max(100, args.log_every_n_steps))
        logger.log_hyperparams(vars(args))
        experiment_dir = logger.experiment.dir
        callbacks += [cb.ModelSizeLogger(), cb.LearningRateMonitor()]
```

讲者说：这四五行代码就是 W&B 集成进实验运行脚本的主体，后面会在一个被记录的实验里看到每一行代码带来了什么。notebook 还指出：**这个 logger 由 PyTorch Lightning 内置并维护**，下面的单元可以查看它的文档：

```python
from pytorch_lightning.loggers import WandbLogger

WandbLogger??
```

![用 W&B 跟踪的训练单元：加了 --wandb，训练 10 个 epoch](slides/12_wandb_training_cell.webp)

要完成 notebook 的其余部分，**需要一个 Weights & Biases 账号**。notebook 写的是：和 GitHub 一样，对**个人、学术和开源**工作，免费额度非常慷慨，Text Recognizer 项目能很舒服地放进免费额度。讲者补充：对于**私有**工作，限制可能多得多，**学术账号除外**，这一点也和 GitHub 类似。如果不愿意使用封闭治理、部分闭源的工具，上面也推荐了其他实验跟踪工具，包括**完全开放治理的开源项目 MLflow**。

讲者的建议：对一个要做全栈深度学习项目的人来说，W&B 的易用性对于**保持开发速度**、不被日志细节拖住非常重要，所以建议至少创建一个账号试一试。运行 `!wandb login` 单元可以获得创建账号的说明，或者提供已有的 API key。

下一个单元启动一个和刚才 TensorBoard 那次类似的实验，只是把信息记录到 W&B：

> The experiment can take between 3 and 10 minutes to run. In that time, continue reading below.

```python
%%time
%run training/run_experiment.py --model_class LineCNNTransformer --data_class IAMLines \
  --loss transformer --batch_size 32 --gpus {gpus} --max_epochs 10 \
  --log_every_n_steps 10 --wandb --limit_test_batches 0.1 \
  --limit_train_batches 0.1 --limit_val_batches 0.1

last_expt = wandb.run

wandb.finish()  # necessary in this style of in-notebook experiment running, not necessary in CLI
```

和第一次训练相比，这次 **`--max_epochs 10`**，并加上 **`--wandb`**。训练结束后把 `wandb.run` 存到 `last_expt`，再调用 `wandb.finish()`；注释说明：在 notebook 里这样运行实验时这一步是必要的，在命令行里则不需要。

notebook 说明输出里会出现新东西：`wandb` 会提示数据**保存在本地，同时也同步到他们的服务器**；会有一个查看记录数据的网页链接，以及实验的名字——notebook 举例 **`dandy-sunset-1`**。本地记录和云端同步对性能影响很小，因为 `wandb` 会**另起一个进程**监听事件并上传。这对日志框架是基本要求，但自己用 Python 写并不轻松。

![W&B 训练开始：Syncing run noble-sunset-28，以及模型和硬件信息](slides/13_wandb_run_started_output.webp)

屏幕上实际的输出：

```text
wandb: Currently logged in as: cfrye59. Use `wandb login --relogin` to force relogin
wandb: wandb version 0.13.1 is available! To upgrade, please run: $ pip install wandb --upgrade
Tracking run with wandb version 0.12.17
Run data is saved locally in training/logs/wandb/run-20220816_221609-274xepns
Syncing run noble-sunset-28 to Weights & Biases (docs)
wandb: logging graph, to disable use `wandb.watch(log_graph=False)`
INFO:pytorch_lightning.utilities.rank_zero:GPU available: True, used: True
INFO:pytorch_lightning.utilities.rank_zero:TPU available: False, using: 0 TPU cores
INFO:pytorch_lightning.utilities.rank_zero:IPU available: False, using: 0 IPUs
INFO:pytorch_lightning.utilities.rank_zero:HPU available: False, using: 0 HPUs
INFO:pytorch_lightning.accelerators.gpu:LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
```

- 屏幕上这次运行的名字是 **noble-sunset-28**，运行 ID **274xepns**。
- 使用的 wandb 版本是 **0.12.17**，提示可升级到 **0.13.1**。
- 模型摘要与第一次训练相同：`LineCNNTransformer` **4.3 M**，`line_cnn` **1.6 M**，`embedding` **21.2 K**，`fc` **21.3 K**，`transformer_decoder` **2.6 M**。

讲者说：输出里出现了 W&B 的信息，特别是一个链接，可以找到这次运行记录到 W&B 的信息。接下来去看看。

---

## 5. W&B 单次运行界面导览

![W&B Charts 标签页（训练早期）：validation 预测表、validation/cer、validation/loss](slides/14_wandb_charts_tab_early.webp)

**06:48** notebook 的 **Runs** 一节说明：查看结果时，去 notebook 输出里形如 “Syncing run **{adjective}-{noun}-{number}**” 的链接，**不必等训练结束**。

至少完成一个 epoch 的训练和验证后，就能看到这些图表。页面面包屑是 **cfrye59 / Projects / fsdl-text-recognizer-2022 / Runs / noble-sunset-28**。训练早期的 Charts 页：

- **validation 3** 分组：
  - 表 `runs.summary["validation/predictions"]`，列 **input_image**、**ground_truth_string**、**predicted_string**；可见第 **31** 行，真实文本 **Calais, Cherbourg, Brest, Bordeaux and Bayonne,**；分页 **31 - 31 of 32**。
  - **validation/cer**：一条接近 **2** 的水平线。
  - **validation/loss**：纵轴刻度 **3.1195、3.119、3.1185、3.118、3.1175**，曲线缓慢下降；横轴是 `trainer/global_step`。
- 下方有 **optimizer 1**、**size 2**、**train 2** 分组，以及表 `runs.summary["train/predictions"]` 和 **train/loss** 曲线。

讲者说：这里记录了**验证指标、训练指标，以及模型的输入和输出**。这些信息是**实时流动**的，实验运行时可以在这个面板里看到它更新。**单个实验的信息有多个不同的标签页**，接下来逐个走过。

notebook 对 Charts 标签页的说明：它的图标像折线图，也是打开 W&B run 时默认进入的页面。**从 PyTorch Lightning `.log` 记录的所有内容都会生成图表**；图表可交互、可编辑，修改会保留。展开 **Gradients** 分组可以查看**梯度直方图**，对调试训练不稳定的问题有用；只要对模型调用 `wandb.watch` 就能记录这些，这是 W&B 特有的功能。

![训练后期的 Charts 页：左侧红色箭头指向各个标签页图标，预测变成重复的 the](slides/15_wandb_run_tabs_arrows.webp)

训练继续推进后，Charts 页更新：

- 预测表显示第 **1** 行（**1 - 1 of 32**），`predicted_string` 是重复的 **the the the the the the the**；`ground_truth_string` 可见 **When all seemed to be going** 和 **well, a sortie surprised**。
- **validation/cer**：纵轴刻度 **1.9、1.85、1.8、1.75**，曲线先保持高位，在 step 约 120 之后明显下降。
- **validation/loss**：纵轴刻度 **3.1、3、2.9、2.8、2.7、2.6**。
- 分组计数：**validation 3**、**gradients 97**、**optimizer 1**、**size 2**、**train 2**。

左侧一列红色箭头指向页面左边栏的各个图标，讲者接下来逐个打开这些标签页。

### 5.1 Overview 标签页

![Overview 标签页：运行时间、系统、Python、Git 信息](slides/16_overview_tab_metadata.webp)

**约 07:16** 虽然落在 Charts 标签页上，但运行的**高层信息在 Overview 标签页**。它包含元数据：

- **运行何时开始、持续多久**；
- **使用的操作系统和 Python 版本**；
- **哪个 git 仓库，以及该仓库当时的状态**。

屏幕上的 Overview：

| 字段 | 屏幕上的值 |
| --- | --- |
| Privacy | **PRIVATE** |
| Author | **cfrye59** |
| State | **running** |
| Start time | **August 16th, 2022 at 3:16:10 pm** |
| Duration | **2m 29s** |
| Run path | **cfrye59/fsdl-text-recognizer-2022/274xepns** |
| Hostname | **6b2846ce90df** |
| OS | **Linux-5.4.188+-x86_64-with-Ubuntu-18.04-bionic** |
| Python version | **3.7.13** |
| Python executable | **/usr/bin/python3** |
| Git repository | `git clone https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022` |
| Git state | `git checkout -b "noble-sunset-28" d7ff5d916747a106d0802afeaecfa98b510c73eb` |
| Command | **lab04_experiments.ipynb** |
| System Hardware | CPU count **2**；GPU count **1**；GPU type **Tesla P100-PCIE-16GB** |
| W&B CLI Version | **0.12.17** |
| Job Type | **train** |

notebook 说明：Overview 顶部的这些信息是**自动收集并记录**的；底部是**配置信息**（这里包括所有命令行参数或其默认值）和**摘要指标**。配置信息在 Lightning 中由 `.log_hyperparams` 收集，否则由 `wandb.config` 收集。

![Overview 底部：Artifact Outputs、Config 与 Summary](slides/17_overview_config_and_summary.webp)

**约 07:37** 向下滚到底部，可以看到 **Artifact Outputs**、**Config** 和 **Summary**。

**Artifact Outputs**（当时的版本）：

| 类型 | 名称 |
| --- | --- |
| run_table | `run-274xepns-validationpredictions:v4` |
| model | `model-274xepns:v3` |

**Config**（配置参数描述模型的输入）：

| Key | Value |
| --- | --- |
| accelerator | "None" |
| accumulate_grad_batches | "None" |
| amp_backend | "native" |
| amp_level | "None" |
| augment_data | "true" |
| auto_lr_find | false |
| auto_scale_batch_size | false |
| auto_select_gpus | false |
| batch_size | **32** |
| benchmark | "None" |
| check_val_every_n_epoch | **1** |
| checkpoint_callback | "None" |
| conv_dim | **32** |
| data_class | "IAMLines" |
| default_root_dir | "None" |
| detect_anomaly | false |
| deterministic | false |

讲者说：配置信息包括传入的**所有命令行参数**，其中有**模型超参数**和 **trainer 参数**。

**Summary**（摘要指标描述结果，此时训练仍在进行）：

| Key | Value |
| --- | --- |
| epoch | **9** |
| graph_0 / path | "media/graph/graph_0_summary_99d88300f3ae46f423e.graph.json" |
| graph_0 / size | **10205** |
| optimizer / lr-Adam | **0.001** |
| size / mb_disk | **17.22701** |
| size / nparams | **4297331** |
| train / loss | **2.5039007663726807** |
| train / predictions | "table-file" |
| trainer / global_step | **289** |

也就是最近或运行结束时的指标摘要。

### 5.2 System 标签页

![System 标签页：CPU 利用率、系统内存、进程内存和线程数，箭头指向 System 图标](slides/18_system_tab_cpu_memory.webp)

**约 07:52** 还有一个记录**系统指标**的标签页。它记录的不是模型本身的指标，比如准确率或在某个数据集上的表现，而是**训练所运行的系统**的指标，例如 **CPU 利用率**或**内存使用量**。

屏幕上 CPU 相关的图表：

- **CPU Utilization (%)**：纵轴 **0、20、40、60、80、100**，曲线在 **60** 到 **70** 之间，末尾下降。
- **System Memory Utilization (%)**：纵轴 **0、20、40、60、80、100**，曲线在 **30** 附近。
- **Process Memory In Use (non-swap) (MB)**：纵轴刻度 **530、545、560、570**，从约 530 上升到 570 以上。
- **Process Memory In Use (non-swap) (%)**：纵轴 **0、20、40、60、80、100**，曲线贴近底部。
- **Process Memory Available (non-swap) (MB)**：纵轴刻度 **8900、8950、9000**。
- **Process CPU Threads In Use**：纵轴刻度 **20、25、30**，曲线在 25 到 30 之间。

横轴单位都是 **Seconds**，刻度 **50、100、150**。

![System 标签页：GPU 利用率、GPU 温度、显存访问时间和已分配显存](slides/19_system_tab_gpu.webp)

**对加速深度学习最重要的**是大量关于 **GPU 使用情况**的统计。屏幕上的 GPU 图表：

- **GPU Utilization (%)**：纵轴 **0、20、40、60、80、100**。
- **GPU Temp (°C)**：纵轴刻度 **40、41、42、43、44**，从约 40 上升到接近 44。
- **GPU Time Spent Accessing Memory (%)**：纵轴 **0、20、40、60、80、100**。
- **GPU Memory Allocated (%)**：纵轴 **0、20、40、60、80、100**，曲线在 **20** 以下。
- **GPU Power Usage (%)**。

讲者说：**这台系统只有一块 GPU**，所以这里只看到一条线；如果是多 GPU 系统，会**同时看到所有 GPU 的利用率、温度、显存分配等指标**。这对于**快速发现性能回退（performance regressions）非常有用**。

notebook 列出 System 标签页的内容：所有 GPU 的温度、利用率和显存分配；CPU 的内存使用、利用率和线程数；磁盘和网络 I/O 水平。

### 5.3 Model 标签页

![Model 标签页：graph_0 表列出各层的类型、参数量和输出形状](slides/20_model_tab_graph.webp)

**约 08:37** 下一个是 **Model 标签页**，包含模型的信息。

讲者强调：**Overview 和系统指标，只要用 W&B 做日志就能免费得到**；而 **Model 标签页是通过加一行 `wandb.watch` 得到的**。

屏幕上的表 **graph_0**，列为 **Name / Type / # Parameters / Output Shape**：

| Name | Type | # Parameters | Output Shape |
| --- | --- | --- | --- |
| line_cnn | LineCNN [(convs): Sequential( (0): ConvBlock( (conv): Con… | 288, 32, 9216, 32, 9216, 32, 9216, 32, 18432, 64, 36864, 64, … | 32,256,191 |
| pos_encoder | PositionalEncoding( (dropout): Dropout(p=0.1, inplace=Fa… | （空） | 191,32,256 |
| embedding | Embedding(83, 256) | **21248** | 88,32,256 |
| transformer_decoder | TransformerDecoder( (layers): ModuleList( (0): Transforme… | 196608, 768, 65536, 256, 196608, 768, 65536, 256, 65536, 2… | 88,32,256 |
| fc | Linear(in_features=256, out_features=83, bias=True) | 21248, 83 | 88,32,83 |

notebook：这里的信息同样来自 `wandb.watch`，包括**所有层的参数量和输入/输出形状**。

### 5.4 Logs 标签页

![Logs 标签页：终端输出、测试指标和最佳模型保存路径](slides/21_logs_tab_stdout_test_metrics.webp)

**约 08:53** **Logs 标签页**捕获**终端里的输出**。这对于捕捉**错误信息或警告信息**很有用，否则它们可能会在训练日志不断刷屏时一闪而过。notebook 补充：它很适合判断某条警告或错误信息**究竟从什么时候开始出现**。

讲者说：从这里他能看出 **Colab notebook 里的训练运行已经结束了**，因为**测试指标已经被记录**。

屏幕上 Logs 的开头和 notebook 输出相同：`wandb: logging graph, to disable use `wandb.watch(log_graph=False)``，硬件信息，以及模型摘要（`LineCNNTransformer` **4.3 M**，**17.189** MB，**Model State Dict Disk Size: 17.23 MB**）。末尾是测试结果：

```text
Test metric             DataLoader 0
────────────────────────────────────────
     test/cer        1.7564423084259033
    test/loss        2.518328905105591
INFO:pytorch_lightning.utilities.rank_zero:Best model saved at: /content/fsdl-text-recognizer-2022/training/logs/lightning_logs/version_2/epoch=0006-validation_loss=2.510-validation_cer=1.711.ckpt
INFO:pytorch_lightning.utilities.rank_zero:Best model also uploaded to W&B
```

- **test/cer 1.7564423084259033**，**test/loss 2.518328905105591**。
- 最佳模型保存在 `version_2/epoch=0006-validation_loss=2.510-validation_cer=1.711.ckpt`，并且**也上传到了 W&B**。

notebook：模型摘要信息打印在这里，是通过名为 **`ModelSummary`** 的 Lightning **Callback** 实现的；Lightning Callback 给训练加上额外的“锦上添花”的工程功能，更多内容见 Lab 02a。

### 5.5 Files 标签页

![Files 标签页：artifact、code、media 目录和配置、日志、依赖文件](slides/22_files_tab.webp)

**约 09:17** **Files 标签页**包含一些有用的文件，例如 `requirements.txt`。

屏幕上的 `> root`：

| 名称 | 说明 | 大小 |
| --- | --- | --- |
| `artifact /` | **50 subfolders, 0 files** | |
| `code /` | **1 file** | |
| `media /` | **2 subfolders, 0 files** | |
| `config.yaml` | 3 minutes ago | **35.2KB** |
| `output.log` | 3 minutes ago | **3.4KB** |
| `requirements.txt` | 3 minutes ago | **8.3KB** |
| `wandb-metadata.json` | 6 minutes ago | **811.0B** |
| `wandb-summary.json` | 3 minutes ago | **192.2KB** |

讲者补充：

- 如果在**本地**运行，还会看到一个 **conda 环境 yaml 文件**；
- 如果**相对于 git 仓库修改过 labs**，还会看到 **`diff.patch`**，它表示你的 git 状态和已提交到版本控制系统的内容之间的差异。
- 这对于发现**在开发模型过程中、在创建 commit 或 pull request 过程中引入的 bug** 非常有帮助，讲者说这**不止一次救了他**。

notebook：这个标签页可以查看用 `wandb.save` 保存的文件；对大多数用途，这种方式已被 `wandb.log_artifact` 取代。W&B 自动收集的一些信息也会出现在这里，包括更详细的环境信息 `conda-environment.yaml` 和 `requirements.txt`，以及 `diff.patch`——它表示 Overview 中记录的 git commit 里的文件与磁盘上实际状态之间的差异。

讲者总结：**logs、files、system metrics 和 overview 都是在实验运行脚本中加入 W&B 就完全免费得到的东西**；还有一些需要**额外加一点东西**才能得到。

### 5.6 Artifacts 标签页

![Artifacts 标签页：Output artifacts 列表，1-20 of 32](slides/23_artifacts_tab_output_artifacts.webp)

**约 10:04** **Artifacts 标签页**就是其中之一。它包含训练过程中生成的**所有二进制文件**，包括：

- **模型 checkpoint**；
- **模型的输入和输出**，也就是文本识别系统的**图像输入和文本输出**。

这些都存放在该实验的 W&B 页面的 artifacts 中。

屏幕上 **Output artifacts**，分页 **1-20 of 32**，列 **Type / Name / Consumer count**，所有 Consumer count 都是 **0**：

| Type | Name |
| --- | --- |
| run_table | `run-274xepns-validationpredictions:v0` |
| run_table | `run-274xepns-trainpredictions:v0` |
| run_table | `run-274xepns-trainpredictions:v1` |
| run_table | `run-274xepns-validationpredictions:v1` |
| model | `model-274xepns:v0` |
| run_table | `run-274xepns-trainpredictions:v2` |
| run_table | `run-274xepns-trainpredictions:v3` |
| run_table | `run-274xepns-trainpredictions:v4` |
| run_table | `run-274xepns-validationpredictions:v2` |
| model | `model-274xepns:v1` |
| run_table | `run-274xepns-trainpredictions:v5` |
| run_table | `run-274xepns-trainpredictions:v6` |
| run_table | `run-274xepns-trainpredictions:v7` |
| run_table | `run-274xepns-validationpredictions:v3` |
| model | `model-274xepns:v2` |
| run_table | `run-274xepns-trainpredictions:v8` |
| run_table | `run-274xepns-trainpredictions:v9` |

可以看出：**训练预测表的版本比验证预测表多**，模型 checkpoint 则按 `v0`、`v1`、`v2` 递增。

notebook：这里存储两类二进制文件——模型输入输出的 **`run_table`** 和 **`model` checkpoint**。模型 checkpoint 来自内置的 Lightning **`ModelCheckpoint`** callback，它并不是 W&B 特有的。

---

## 6. 运行结束：notebook 里的摘要，以及把 W&B 页面嵌进 notebook

![notebook 中训练结束的输出：测试指标、Run history 和 Run summary](slides/24_run_history_and_summary.webp)

**约 10:28** 回到运行 lab 的 notebook，看最后一组输出：

- 最前面几行是 **W&B 新记录的信息**；
- 然后是之前见过的大量信息；
- 底部是**简短的摘要**，以及运行期间指标的**历史**，全部在标准输出里。

屏幕上的输出：

```text
Epoch 9: 100% ... 35/35 [00:10<00:00, 2.74it/s, v_num=2, train...
INFO:pytorch_lightning.accelerators.gpu:LOCAL_RANK: 0 - CUDA_VISIBLE_DEVICES: [0]
Testing DataLoader 0: 100% ... 6/6 [00:06<00:00, 1.04s/it]
               Test metric             DataLoader 0
          ────────────────────────────────────────
               test/cer        1.7564423084259033
              test/loss        2.518328905105591
INFO:pytorch_lightning.utilities.rank_zero:Best model saved at: /content/fsdl-text-recognizer-2022/training/logs/lightning_logs/version_2/epoch=0006-validation_loss=2.510-validation...
INFO:pytorch_lightning.utilities.rank_zero:Best model also uploaded to W&B
Waiting for W&B process to finish...
```

下面是 **Run history**（左侧是每个指标随时间变化的小条形图）和 **Run summary**：

```text
Run summary:

epoch                 10
optimizer/lr-Adam     0.001
size/mb_disk          17.22701
size/nparams          4297331
test/cer              1.75644
test/loss             2.51833
train/loss            2.5039
trainer/global_step   290
validation/cer        1.71211
validation/loss       2.41672

Synced noble-sunset-28: https://wandb.ai/cfrye59/fsdl-text-recognizer-2022/runs/274xepns
Synced 5 W&B file(s), 41 media file(s), 1331 artifact file(s) and 1 other file(s)
Find logs at: training/logs/wandb/run-20220816_221609-274xepns/logs
CPU times: user 2min 19s, sys: 7.25 s, total: 2min 27s
Wall time: 3min 21s
```

- **Run summary**：epoch **10**；optimizer/lr-Adam **0.001**；size/mb_disk **17.22701**；size/nparams **4297331**；test/cer **1.75644**；test/loss **2.51833**；train/loss **2.5039**；trainer/global_step **290**；validation/cer **1.71211**；validation/loss **2.41672**。
- Run history 里，`validation/cer` 和 `validation/loss` 的条形图前半段很高，后半段明显变低；`optimizer/lr-Adam` 一直不变。
- 同步了 **5** 个 W&B 文件、**41** 个媒体文件、**1331** 个 artifact 文件和 **1** 个其他文件。
- 这个单元 **3m 21s completed at 3:19 PM**。

讲者说：如果在终端里运行，也会看到这些，只是没那么精致；还能看到另一个链接，回到浏览器里查看实验结果的页面。

随后 notebook 有一节按顺序讲刚才在 W&B 界面里展示的内容：各个标签页、为了得到它们加了哪些代码、它们有什么用。

![notebook 内嵌的 W&B run 页面：test 2、validation 3，以及 validation/cer 和 validation/loss](slides/25_embedded_run_iframe.webp)

**约 11:17** 讲者指出：除了在 W&B 界面里查看这些信息，还可以**不离开 notebook** 查看。**几乎任何 W&B 页面都可以用 iframe 嵌进 notebook。**

```python
print(last_expt.url)
IFrame(last_expt.url, width="100%", height=frame_height)
```

屏幕上打印的链接是 `https://wandb.ai/cfrye59/fsdl-text-recognizer-2022/runs/274xepns`，嵌入的页面标题是 **noble-sunset-28**。这就是刚才看的同一个 run 页面，只是现在在 Colab notebook 里面：

- 分组：**test 2**、**validation 3**。
- 表 `runs.summary["validation/predictions"]` 第 **1** 行，共 **32** 行（**- 1 of 32**）；预测是重复的 **the the the the...**，真实文本可见 **When all seemed to** 和 **s going well, a sortie su...**。
- **validation/cer**：纵轴刻度 **1.9、1.85、1.8、1.75**，先保持高位，在 step 约 **140** 附近骤降，之后在 **1.7** 附近变平。
- **validation/loss**：纵轴刻度 **3.1、3、2.9、2.8、2.7、2.6、2.5**；横轴刻度 **50、100、150、200、250**。

讲者说：这对于**用程序分享信息**、用 Python 调整要看的内容很有好处，看结果时**不必从 notebook 切换到 Web 应用**。

- 任何时候都可以点击右上角的 **Open page**，在完整的浏览器窗口里查看。
- 另一个导航提示：这些标签页都可以点击，点击后会**再次在 Jupyter notebook 里打开**；也可以用顶部的两个箭头**前进和后退**。

在嵌入的 Files 标签页里，文件大小与之前相同，但时间变成 **8 minutes ago**（`config.yaml`、`output.log`、`requirements.txt`、`wandb-summary.json`）和 **11 minutes ago**（`wandb-metadata.json`）。

---

## 7. 用 W&B Tables 做探索性数据分析

![W&B Tables：run-274xepns-trainpredictions Version 0，输入图像、真实文本与预测文本](slides/26_train_predictions_table.webp)

**12:12** 这一节更仔细地看保存到 W&B 的**输入和输出**。它们**不只是作为原始媒体记录**，而是以**表格**的形式记录，把**输入图像**、**真实标签**和**模型输出**关联起来。

notebook：回到 Charts 标签页，可以看到模型的输入和输出以**结构化表格**的形式记录在 train、validation 和 test 分组下。这些表格也是交互式的，支持基本的探索性数据分析，并兼容 W&B 的协作功能；除了 run 页面里的图表，这些表格在 W&B Web 应用里也有自己的页面。

```python
table_versions_url = last_expt.url.split("runs")[0] + f"artifacts/run_table/run-{last_expt.id}-trainpredictions/"
table_data_url = table_versions_url + "v0/files/train/predictions.table.json"

print(table_data_url)
IFrame(src=table_data_url, width="100%", height=frame_height)
```

打印出的 URL：

```text
https://wandb.ai/cfrye59/fsdl-text-recognizer-2022/artifacts/run_table/run-274xepns-trainpredictions/v0/files/train/predictions.table.json
```

嵌入页面的标题是 **run-274xepns-trainpredictions**，**Version 0**，标签页 **Overview / Metadata / Usage / Files / Lineage**，路径 `root / train / predictions.table.json`，视图下拉框为 **Table**。左侧版本列表里有 **v28 latest**，下面是 v27、v25、v24、v23、v22、v21、v20、v19、v18、v17、v16、v15。

表格有**三列**：**input_image**、**ground_truth_string**、**predicted_string**：

| # | ground_truth_string | predicted_string |
| --- | --- | --- |
| 1 | Terrible indiscretions - the writing of Don Juan, | steeeeee |
| 2 | …or in part, those confidences which never | eeiieeieiees |
| 3 | …but the Queen and the Duke have pleased millions by | eeteeetettieee |
| 4 | …Given by Lady Dorothy Macmillan with Mrs. Kennedy and other | eeeetet |
| 5 | …commit suicide" at the TUC'S | eetteeeteeieeet |

分页为 **1 - 5 of 32**。

讲者说：**这个模型训练时间不长，所以预测不太好。**

- 可以调整表格的外观，比如**把图像放大**；
- 可以点开一张图像**看得更仔细**。讲者读出其中一行：**“this is a pretty hard line to read, terrible indiscretions the writing of don juan”**，这确实就是真实字符串，而预测字符串并不是那样。

![表格中对 ground_truth_string 取长度，结果为 49、41、51、59、29](slides/27_table_string_length.webp)

**约 13:00** 还可以在这个界面里做一些**探索性数据分析（exploratory data analysis）**。例如，可以拿 `ground_truth_string` **计算它的长度**。屏幕上打开了列设置菜单，包含 **Insert 1 right**、**Insert 1 left**、**Pin**、**Remove**，以及 `input_image`、`ground_truth_string`、`predicted_string` 的显示开关。

应用之后，`ground_truth_string` 列显示为长度：**49、41、51、59、29**。

![新增列 predicted_string.split("")：每行的字符频率直方图](slides/28_table_character_histogram.webp)

**约 13:09** 也可以**创建全新的列**，例如计算**模型输出中各个字母出现的频率**。新增的列名是 **`predicted_string.split("")`**，每一行显示一个字符直方图，横轴 **value_count** 刻度为 **0、10、20、30、40、50、60、70、80**。

第一行的直方图被橙色框标出，最长的柱子延伸到接近 **80**；第二行的最长柱子也接近 **80**。

讲者说：看起来模型的输出里**字母 e、字母 t 和空格相当多**，也许模型只是**抓住了输入文本的单字母统计规律**。

![表格功能的实现：自定义 callback ImageToTextTableLogger 与 add_on_logged_batches](slides/29_table_logger_implementation.webp)

**约 13:39** 让这些表格工作起来，需要**多写一点代码**，而且是更多 W&B 特有的代码。在此之前看到的功能都使用 **PyTorch Lightning 内置的功能**，也就是 PyTorch Lightning 与 W&B 的集成。notebook 这一节引入相关的类和方法：

```python
from text_recognizer.callbacks.imtotext import ImageToTextTableLogger

ImageToTextTableLogger??
```

- 使用了一个**自定义的 Lightning Callback**。
- 默认情况下，Lightning **每个 batch 返回记录的信息**，这些输出会在一个 epoch 中累积。
- 然后按 `pl.Trainer` 参数 **`--log_every_n_batches`** 决定的频率聚合这些值。
- 对指标来说这很合理，因为开销低；但对**媒体**来说不太合适，媒体更适合**抽样**，避免保留太多信息。
- 所以另外用 **`add_on_logged_batches`** 这类方法控制何时把媒体包含进输出；媒体记录的频率同样由 `--log_every_n_batches` 控制。

```python
from text_recognizer.lit_models.base import BaseImageToTextLitModel

BaseImageToTextLitModel.add_on_logged_batches??
```

---

## 8. 用 W&B Projects 管理大量实验

![项目页：Runs (443)，9 个可视化的长训练运行，Top-level metrics 6](slides/30_project_page_runs.webp)

**14:00** 到目前为止看到的都是**单个 run 或实验**。**实验管理真正开始大放异彩，是在能够一次性组织、过滤和分组许多实验的时候。** 相对于 TensorBoard 这类工具，实验管理工具的优势在于：当有**大量与某个项目相关的实验**（比如训练这个文本识别系统）时，需要能够**筛选、切分、比较**它们，**长期跟踪信息**，并**与他人分享结果**。

notebook：运行被组织成 **projects**，在 W&B 的 **project page** 上查看。在 Lightning 集成中，项目名默认由**目录信息**决定；可以在创建 `WandbLogger` 时覆盖，但更简单的做法是在命令行设置环境变量 **`WANDB_PROJECT`**。

这一节不只看在 Colab 里几分钟跑完的一个实验，而是看一个**运行时间长得多的项目**，其中的训练运行在**多 GPU 系统上持续数小时**。这个项目是把 FSDL 课程从 **2021 更新到 2022** 时调试和添加功能的工作的一部分。

```python
project_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/workspace"

print(project_url)
IFrame(src=project_url, width="100%", height=720)
```

左侧标题显示项目共有 **Runs (443)**；过滤后的列表显示 **Name (9 visualized)**，分页 **1-9 of 9**。讲者说：**已经用过滤工具把它们筛到只剩较长的训练运行**。

- training-run-2022-06-02-lambda-8xV100
- training-run-2022-06-01-lambda-8xV100
- serious-training-run-lambda-8xV100
- candidate-training-run-g4dn12xlarge-tesla-t4-4x
- OOM-training-run-g4dn12xlarge-tesla-t4-4x
- restarted-training-run-s76-1070-MaxQ
- serious-training-run-s76-1070-MaxQ
- serious-training-run-colab-tesla-p100
- overnight-training-run-s76-1070-MaxQ

右侧是 **Top-level metrics 6** 分组，里面有 `test/cer`（横轴刻度 **0.2、0.4、0.6、0.8**）和 `test/loss`（横轴刻度 **0.0、1.0、2.0**）的条形图，以及 **Best Test CER** 面板。

![项目页的顶层指标：Best Test CER 0.1293，Fastest Examples / Second 972.089，Best Validation Loss 0.02081](slides/31_project_top_level_metrics.webp)

他们**定制了这里的图表**，提取重要信息，例如**哪个模型在测试集上的字符错误率最好**，以及**所有模型在测试集上的字符错误率和 loss**。

| 面板 | 运行 | 屏幕上的数值 |
| --- | --- | --- |
| Best Test CER | training-run-2022-06-02-lambda-8xV100 | **0.1293**，范围 **(0.1293, 0.9479)** |
| Fastest Examples / Second (Approximate) | training-run-2022-06-01-lambda-8xV100 | **972.089** |
| Best Validation Loss | training-run-2022-06-02-lambda-8xV100 | **0.02081**，范围 **(0.02081, 2.111)** |
| 右侧下一个面板（标题和运行名被摄像头挡住） | training-run-…8xV100 | 大字以 **0.0** 开头，范围 **(0.02471, 0.885)**；范围下界与后面仪表盘里的 Best Final Validation CER **0.02471** 相同 |

![Metrics over time during training：train/loss 曲线与被橙框标出的 Generalization Gap](slides/32_generalization_gap.webp)

**约 15:08** 继续向下滚动，可以看到**训练过程中随时间变化的指标**，例如训练 loss。分组标题是 **Metrics over time during training 4**。

- **train/loss**：纵轴刻度 **0、0.5、1、1.5、2、2.5**；横轴 **Time (hours)**，刻度 **20、40、60、80**。图例包括 training-run-2022-06-02-lambda-8xV100、training-run-2022-06-01-lambda-8xV100、serious-training-run-lambda-8xV100 等。
- **Generalization Gap**：纵轴刻度 **0.2、0、-0.2、-0.4、-0.6、-0.8**，横轴刻度 **20、40**。

此外还做了**自定义图表**，从记录的内容中**派生出新指标**，例如这个 **generalization gap** 图表。讲者解释：**它看的是训练 loss 和验证 loss 之间的差；当这个差强烈为负时，说明模型严重过拟合**。可以看到有些运行**严重过拟合了训练集**。屏幕上 Generalization Gap 被橙色框标出，有的曲线向下掉到 **-0.6**，甚至低于 **-0.8**。

![训练结束时训练集上的输入输出：predicted_string 与 ground_truth_string 几乎一致](slides/33_project_train_predictions.webp)

**约 15:33** 还可以查看和比较**训练结束时**模型在**训练集**和**验证集**上的输入输出。

表 `runs.summary["train/predictions"]`，分页 **- 1 of 256**。这一行的文本开头是：

> There have been many conflicting tendencies in psychology in its search for ultimate units and …

`predicted_string` 与 `ground_truth_string` 几乎逐字相同。讲者说：可以看到**最终的文本识别器在训练集上表现相当好**，预测字符串和真实字符串**非常接近**。

![验证集上的输入输出：predicted_string 与 ground_truth_string 也基本一致](slides/34_project_validation_predictions.webp)

**约 15:50** 继续向下看**验证数据**，表 `runs.summary["validation/predictions"]`，分页 **- 1 of 256**。这一行的文本开头是：

> A shudder, more mental than physical, ran through him, and his mind seemed to melt away into emptiness. …

预测与真实文本同样基本一致。讲者说：它在验证集上**也能较好地迁移**。

![从项目页点进单个运行 training-run-2022-06-01-lambda-8xV100 的图表](slides/35_single_run_from_project.webp)

**约 15:57** 在这个界面里浏览时，**任何时候都可以点进去查看某个具体的 run**。屏幕上打开的是 **training-run-2022-06-01-lambda-8xV100**，分组 **Latest Performance Metrics 5** 和 **Performance Metrics over Training 6**：

- **Loss over Wall Time**：纵轴 **0、1、2、3、4**；横轴 **Time (minutes)**，刻度 **0、100、200、300、400、500**。
- **Loss over Epochs**：横轴 **200、400、600、800、1k**。
- **Log Loss over Wall Time**、**Log Loss over Epochs**。

现在看到的是这个单独运行的指标、图表以及之前走过的其他信息。讲者说：**在查看一个 run、查看多个 run 之间切换非常容易**，也可以进去**修改过滤条件**，查看不同类型的 run。欢迎大家在这个项目里随意探索，看看记录了哪些东西，以及这些 W&B 最佳实践的实际效果。

![项目页的过滤面板：profile、overfit_batches、gpus、Hostname、Runtime、validation/cer](slides/36_project_filters.webp)

过滤面板中的条件：

| 字段 | 运算 | 值 |
| --- | --- | --- |
| profile | = | true |
| overfit_batches | NOT IN | 0 and null |
| gpus | = | 8 |
| Hostname | IN | "ip-172-31-46-240.us-west-2.computei…" |
| Runtime | ≥ | 2 Hours |
| validation/cer | ≤ | 1 |

面板下方有 **+ Add filter** 和 **Show only my work**。

---

## 9. 用 W&B Artifacts 做版本管理

![模型 artifact model-274xepns 的 Overview：v0 被选中，箭头指向 v0](slides/37_model_artifact_overview.webp)

**16:27** 这一节更详细地讲如何在 W&B 中**存储和版本管理大型二进制文件**，包括那些输入图像之类的**媒体**和**模型 checkpoint**。

```python
IFrame(src=last_expt.url + "/artifacts", width="100%", height=frame_height)
```

打开刚才那个快速实验的 artifacts 页面，查看其中一个模型 checkpoint。讲者说**具体哪个版本关系不大**。

像这样一个单独的 artifact 页面，包含了记录到 W&B 的**某个文件集合的某一个版本**的各种信息。

- **artifact 更像一个目录，而不是单个文件。** 对模型 checkpoint 来说，实际上只保存了一个文件；但一般来说，artifact 可以存储**由目录和文件组成的整个目录树**。
- 它们是**线性版本化**的：从 **version 0**（第一个记录的版本）开始，一直到**最新版本**。
- 借助 PyTorch Lightning 集成，它们还会得到一些有用的**标签**，例如 **`best`**，用来标识在所跟踪指标上表现最好的模型。这只是使用了一个**通用于各种实验管理系统**的 PyTorch Lightning callback——**model checkpoint callback**。

屏幕上：

- 页面标题 **model-274xepns**，ID **59d59bdd7bf00de1b2e4**。
- 左侧 **MODEL / model-274xepns** 下列出版本：**v8 latest**、v7、**v6 best**、v5、v4、v3、v2、v1、**v0**（当前选中）。其他集合：**model-1hpza4jo**、**model-3946wh8e**、**model-3tzin89xl**、**model-24xjnwbc**。
- 查看单个 artifact 版本时，可以看到很多额外的元数据和数据，例如**谁创建的、什么时候创建的、哪个被跟踪的实验与这个 artifact 的创建相关联**。这些都在 **Overview** 标签页上。

Overview 中 v0 的信息：

| 字段 | 值 |
| --- | --- |
| Type | **model** |
| Alias Count | **2** |
| Owner Entity | **cfrye59** |
| Owner Project | **fsdl-text-recognizer-2022** |
| Created At（集合） | **August 16th, 2022** |
| Full Name | **cfrye59/fsdl-text-recognizer-2022/model-274xepns:v0** |
| Created At（版本） | **August 16th, 2022 15:16:38** |
| Digest | **5143287affe682dcabe3f93e72d43e6b** |
| Num Consumers | **0** |
| Num Files | **1** |
| Created By | **noble-sunset-28** |
| Size | **51.7MB** |
| Description | What changed in this version? |
| 按钮 | **Link to Registry** |

![artifact 的 Metadata 标签页：Run Config 中的超参数](slides/38_artifact_metadata_run_config.webp)

**Metadata 标签页**里可以自定义随 artifact 记录的元数据。**默认情况下，PyTorch Lightning 会附上命令行里的所有超参数和指标值。** notebook 说明这里的元数据包括超参数和 `validation/cer` 这类指标，由 `WandbLogger` 默认添加。屏幕上 **Run Config** 中可见 `amp_backend` "native"、`augment_data` "true"、`batch_size` **32** 等，右上角 **Ignore underscore keys** 开关打开。

![artifact 的 Files 标签页：root / model.ckpt，51.7MB](slides/39_artifact_files_model_ckpt.webp)

**Files 标签页**可以检查与这个 artifact 关联的**具体文件和文件夹**。屏幕上 `root / model.ckpt`，大小 **51.7MB**。

![artifact 的 Lineage 标签页：train:noble-sunset-28 指向 model:model-274xepns:v0](slides/40_artifact_lineage.webp)

还可以查看**哪些 run 创建了哪些 artifact、哪些 run 使用了哪些 artifact** 的元数据，这就是 **Lineage（血缘）视图**的图。屏幕上 **Style** 为 **Direct Lineage**，**Include generated Artifacts** 关闭。图中方块 **train:noble-sunset-28** 通过一条线连到圆点 **model:model-274xepns:v0**。

notebook 建议：如果对这个工具特别感兴趣，可以比较 `validation-predictions` artifact 的两个版本，从 Files 标签页开始，点进 `validation/predictions.table.json`。

![Artifact 存储说明与 Programmatic Access 的开头](slides/41_artifact_storage_and_api.webp)

**Artifact 存储是 W&B 免费额度的一部分。** 截至 **2022 年 8 月**，存储上限覆盖 **100GB** 的 Artifacts 和实验数据。其中前者足以存储 Text Recognizer 的约 **700** 个模型 checkpoint。

讲者补充：数据**可以删除**，所以如果有良好的实验卫生习惯，写一些脚本，就可以**移除不用的 artifact**，让这 **100GB** 用得很久。W&B 还有一个界面，可以查看存了多少数据，并与上限比较。

```python
storage_tracker_url = f"https://wandb.ai/usage/{last_expt.entity}"

print(storage_tracker_url)
```

---

## 10. 用 API 以编程方式访问 W&B

![Programmatic Access：通过 wandb.Api 取回 run 的历史数据](slides/42_programmatic_access_code.webp)

**18:52** 除了在浏览器界面里查看，或者在 notebook 里通过嵌入的 iframe 查看，还可以**以编程方式访问**存储在 W&B 中的信息。为此要使用 **`wandb` API**。这是一个**非常强大而灵活**的 API。

```python
wb_api = wandb.Api()
```

例如，可以通过 API 获取 run，把刚刚记录的指标作为 `pandas.DataFrame` 访问：

```python
run = wb_api.run("/".join( # fetch a run given
    [last_expt.entity,     # the user or org it was logged to
     last_expt.project,    # the "project", usually one of several per repo/application
     last_expt.id]         # and a unique ID
))

hist = run.history()  # and pull down a sample of the data as a pandas DataFrame

hist.head(5)
```

```python
hist.groupby("epoch")["train/loss"].mean()
```

notebook：**Note that this includes the artifacts:**

```python
# which artifacts where created and logged?
artifacts = run.logged_artifacts()

for artifact in artifacts:
    print(f"artifact of type {artifact.type}: {artifact.name}")
```

屏幕上的输出：

```text
artifact of type run_table: run-274xepns-trainpredictions:v29
artifact of type run_table: run-274xepns-validationpredictions:v10
artifact of type code: source-274xepns:v0
```

讲者说：lab 里有一整节演示如何用这个 API 做一种 **MLOps 工作流**——**从生产环境中运行的模型，一路追溯到最终进入该模型的训练数据**。但它也可以用于简单的事情，比如把刚刚记录的数据作为 **pandas dataframe** 拉下来，自己计算一些值，也许再画出来。

API 还能以编程方式访问那张**哪些 run 创建了哪些 artifact、哪些 run 使用了其他 run 创建的 artifact** 的图。

![下载 latest 训练预测 artifact，并随机显示一张图像：from various levels in the firm. In due course](slides/43_download_training_image.webp)

notebook：**Thanks to our `ImageToTextTableLogger`, we can easily recreate training or validation data that came out of our `DataLoader`s, which is normally ephemeral:**

```python
from pathlib import Path

artifact = wb_api.artifact(f"{last_expt.entity}/{last_expt.project}/run-{last_expt.id}-trainpredictions:latest")
artifact_dir = Path(artifact.download(root="training/logs"))
image_dir = artifact_dir / "media" / "images"

images = [path for path in image_dir.iterdir()]
```

```python
import random

from IPython.display import Image

Image(str(random.choice(images)))
```

输出图像上的手写文字是 **“from various levels in the firm. In due course”**。

讲者说：因为记录了训练期间从 PyTorch DataLoader 出来的数据，**原本转瞬即逝的信息**，例如**某个数据点经过增强后的版本**，也被跟踪和存储下来，并且可以编程访问。这对于**发现数据处理流水线和数据增强中的问题**、**快速解决这些问题**非常有用。

**Advanced W&B API Usage: MLOps。** 约 20:10，画面从下载图像的输出很快滚到 Reports。这一节在视频里没有展开讲解，讲者只提到了“从生产模型追溯到训练数据”的 MLOps 工作流。下面按 notebook 内容补充：

- 一个良好记录的实验跟踪系统的优势之一，是能够**自动关联信息**：这个模型的梯度尖峰出现时输入是什么？哪些模型在这个数据集上训练过，它们的表现如何？能够访问这些信息并对其自动化，是 **MLOps** 所必需的，MLOps 把当代 DevOps 原则应用到 ML 项目。
- 下面的单元拉取**当前运行 FSDL Text Recognizer 应用的模型**的训练数据，只是演示可能性，不必理解每一处，可以跳过。notebook 指出 MLOps 仍是新兴领域，这些工具和工作流很可能变化；课程发布前不久，W&B 在 artifact 日志之上发布了 **Model Registry** 层，目的是改善这类工作流的开发体验。
- 流程：从项目 `fsdl-text-recognizer-2021-training`（entity `cfrye59`）出发，在 artifact 类型中找到 `prod-ready`，取集合 `paragraph-text-recognizer` 的各个版本，再找带 `ci-test` 别名的那个；通过 `logged_by()` 找到把它“stage”到生产的 run，从它使用的 artifact 中找类型为 `model` 的训练 checkpoint，再通过 `logged_by()` 找到训练这个模型的 run；然后用 `history(samples=10000)` 拉下训练结果，按 epoch 分组画 `train/loss`，并用对数纵轴画 `validation/loss`。

```python
text_recognizer_project = wb_api.project("fsdl-text-recognizer-2021-training", entity="cfrye59")
```

```python
# collect all versions of the text-recognizer ever put into production by...

for art_type in text_recognizer_project.artifacts_types(): # looking through all artifact types
    if art_type.name == "prod-ready":  # for the prod-ready type
        # and grabbing the text-recognizer
        production_text_recognizers = art_type.collection("paragraph-text-recognizer").versions()

# and then get the one that's currently being tested in CI by...
for text_recognizer in production_text_recognizers:
    if "ci-test" in text_recognizer.aliases:  # looking for the one that's labeled as CI-tested
        in_prod_text_recognizer = text_recognizer
```

```python
staging_run = in_prod_text_recognizer.logged_by()

training_ckpt, = [at for at in staging_run.used_artifacts() if at.type == "model"]
training_ckpt.name
```

```python
training_run = training_ckpt.logged_by()
print(training_run.url)
IFrame(src=training_run.url, width="100%", height=frame_height)
```

```python
training_results = training_run.history(samples=10000)
training_results.head()
```

```python
ax = training_results.groupby("epoch")["train/loss"].mean().plot();
training_results["validation/loss"].dropna().plot(logy=True); ax.legend();
```

---

## 11. 协作工具：W&B Reports

![Reports：把原始记录数据综合成信息](slides/44_reports_intro.webp)

**20:14** 记录时，**尽可能多地包含信息非常重要**。已经有了 git 信息、系统信息，以及从模型内部记录的专门内容。之所以要记录所有这些信息，是因为：**如果在拥有它的时候没有记录下来，它消失之后就无法重建**；而且很难知道**哪一条具体信息会成为**解决某个 bug、纠正某次故障，或者从根本上提升机器学习系统性能所需要的**关键信息**。

这样做的缺点是：记录下来的所有信息**有时会让人不知所措**，对于项目之外、不知道这些数字和名字含义的人尤其没有用。

为了让这些信息**更易读**，需要一种把信息提取出来并重新格式化的东西，就像 **Jupyter notebook** 在代码周围加入媒体和文字，让代码更容易理解。W&B 中对应的功能是 **Reports**。课程在把 Text Recognizer 从 2021 版更新时**大量使用了 reports**，notebook 里的链接可以查看他们为跟踪工作写的一些报告：这些报告被整理成了一个 **Report of Reports**（https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/-Report-of-Reports---VmlldzoyMjEwNDM5 ）。

notebook：

> The charts and webpages in Weights & Biases are substantially more useful than ephemeral stdouts or raw logs on disk.
>
> If you're spun up on the project, they accelerate debugging, exploration, and discovery.
>
> If not, they're not so much useful as they are overwhelming.
>
> We need to synthesize the raw logged data into information. This helps us communicate our work with other stakeholders, preserve knowledge and prevent repetition of work, and surface insights faster.
>
> These workflows are supported by the W&B Reports feature, which mix W&B charts and tables with explanatory markdown text and embeds.

下面看几种不同类型的报告，以及它们在机器学习模型开发工作流中的用法。

### 11.1 Dashboard Report

![Dashboard 报告 Training Run - 2022-06-02：tl;dr 写着约 90 分钟可以训练出可接受的 ParagraphTextRecognizer](slides/45_dashboard_report_title.webp)

**第一种是 dashboard 报告**：它只取**一个实验（或者几个实验）输出的一个结构化子集**，用于**快速了解正在进行的实验发生了什么**，或者**快速比较两个实验**。

notebook 列出的用途：

- 展示正在进行的实验的基本状态；
- 比较一个实验和另一个实验；
- 选出最重要的图表，以便更快地重新进入项目的上下文。

notebook 还说，这类仪表盘用于快速发现准确率或性能回退、数据分布变化这类问题或洞见。

```python
dashboard_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Training-Run-2022-06-02--VmlldzoyMTAyOTkw"

IFrame(src=dashboard_url, width="100%", height=frame_height)
```

报告标题 **Training Run - 2022-06-02**，目录有 **Optimization Progress**。**tl;dr** 写着：

> We can now train an acceptable ParagraphTextRecognizer in about 90 minutes.

讲者说：可以看到，这里的信息**比那些 run 页面或项目页面少得多**，而且试图把它组织成**很容易快速看出差异**的形式。

![Optimization Progress：Best Final Validation CER 0.02471，Current Epoch 1500，Final Epoch 1500](slides/46_dashboard_optimization_progress.webp)

**Optimization Progress** 的三个面板：

| 面板 | 运行 | 数值 |
| --- | --- | --- |
| Best Final Validation CER | training-run-2022-06-02-lambda-8xV100 | **0.02471** |
| Current Epoch | training-run-2022-06-02-lambda-8xV100 | **1500** |
| Final Epoch | training-run-2022-06-02-lambda-8xV100 | **1500** |

![loss 图：baseline 与当前模型的 train/loss、validation/loss 对比，悬停提示显示具体数值](slides/47_dashboard_loss_baseline_tooltip.webp)

下面的 **loss** 图有四条曲线：**train/loss**、**train/loss - baseline**、**validation/loss**、**validation/loss - baseline**。讲者指着说：**基线模型**是上面的两条线，**当前模型**是下面的两条线。可以看到**新模型的 loss 下降得比基线模型更快**。

悬停提示里的数值（格式为“时间 : 数值”）：

| 画面 | 曲线 | 时间 : 数值 |
| --- | --- | --- |
| 约 22:08 | train/loss - baseline | **122.433 : 1.261** |
| 约 22:08 | validation/loss - baseline | **121.117 : 1.009** |
| 约 22:08 | train/loss | **124.183 : 0.1543** |
| 约 22:08 | validation/loss | **122.85 : 0.1425** |
| 约 22:14 | train/loss - baseline | **143.117 : 1.061** |
| 约 22:14 | validation/loss - baseline | **138.15 : 0.8554** |
| 约 22:14 | validation/loss | **140.233 : 0.1308** |
| 约 22:14 | train/loss | **142.783 : 0.1122** |

也就是说，在一百二十到一百四十多分钟处，基线的 loss 还在 **0.85 到 1.26** 之间，而当前模型已经降到 **0.11 到 0.15** 左右。loss 图下方是 **CER** 图，图例为 **validation/cer** 和 **validation/cer - baseline**；约 22:08 的提示里有 validation/cer - baseline **121.117 : 0.6401**。

![loss - log scaled：对数纵轴 1、0.1、0.01，横轴 Time (minutes)](slides/48_dashboard_loss_log_scaled.webp)

这个仪表盘里的图表**经过了大量定制**，例如加入了**对数缩放（log scaling）**，这样当 loss 值变低时，更容易看出差异。

**loss - log scaled**：横轴 **Time (minutes)**，刻度 **0、100、200、300、400、500**；纵轴刻度 **1、0.1、0.01**。当前模型的曲线继续下降到 **0.01** 附近，基线曲线停留在 **1** 附近。悬停提示：

| 曲线 | 时间 : 数值 |
| --- | --- |
| train/loss - baseline | **51.55 : 1.746** |
| validation/loss - baseline | **53.183 : 1.605** |
| train/loss | **52.267 : 0.6507** |
| validation/loss | **53.9 : 0.5223** |

下方开始出现 **System Health** 分组。

![System Health：GPU Utilization、CPU Utilization、CPU RAM Utilization 的悬停数值](slides/49_dashboard_system_health.webp)

讲者说：还可以把**系统指标**带进来，比较和对照代码在**系统层面的性能**。

- **GPU Utilization**：两条 **Process GPU Utilization (%)** 曲线（两个运行），纵轴 **0、20、40、60、80、100**，横轴刻度 **100、200、300、400**。
  - 约 22:32：**85.03 : 74.577** 与 **65.83 : 72.172**。
  - 约 22:38（本图）：**87.116 : 71.185** 与 **87.116 : 67.216**。
- **CPU Utilization**：
  - **88.15 : 45.17** CPU Utilization (%)
  - **87.933 : 39.72** CPU Utilization (%)
- **CPU RAM Utilization**：
  - **88.15 : 17.83** System Memory Utilization (%)
  - **87.933 : 16.17** System Memory Utilization (%)

### 11.2 Pull Request Documentation Report

![PR 文档报告 Overfit Check After Refactor：pre-refactor 与 post-refactor 的 train/loss over epoch 几乎重合](slides/50_pr_report_overfit_check.webp)

**22:39** **另一种报告有点像 pull request 的额外文档。** 在做 pull request、修改大量模型训练代码或数据处理代码时，审阅代码的人如果看不到一些**额外的媒体和图表**，很难确信所做的修改是好的，而这些东西并不总是适合放进 pull request。

另外，如果只是**截图图表放进 pull request**，这些东西可能**很难被发现**：它们不再和实验管理系统中记录的所有其他指标相连。所以可以用 W&B 的 reports **把所有这些信息放在一起**。

notebook：在大多数软件代码库中，pull request 是工作单元的关键焦点，兼顾短期沟通和长期信息跟踪；在 ML 代码库中，更难把足够的信息汇集起来，让 PR 同样有用。FSDL 喜欢加上**记录性的报告**，里面有一个或少数几个图表，把实验管理系统中记录的信息和版本控制软件中的状态连接起来。用途：

- 团队内的结果沟通，例如代码审查；
- 记录保存：把 pull request 页面和原始记录信息链接起来，使其可被发现；
- 提高对 PR 正确性的信心。

```python
bugfix_doc_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Overfit-Check-After-Refactor--VmlldzoyMDY5MjI1"

IFrame(src=bugfix_doc_url, width="100%", height=frame_height)
```

讲者说：这是他加到 FSDL 代码库一个 PR 上的报告示例，用来检查**在重构代码时，拟合数据的能力没有改变**——重构前后训练 loss 以**几乎相同的方式**下降。报告包含指向 GitHub 的链接（例如右上角的链接），向下滚动还有指向 W&B 记录信息的链接，这样**版本控制系统的状态**和**实验管理系统中跟踪的状态**就相互关联起来。

屏幕上：

- 标题 **Overfit Check After Refactor**，作者 **Charles Frye**。
- “Confirming we can still overfit a single batch after refactor **ba9c709**.”
- “There is a slight performance regression, probably due to the added logging.”（有轻微的性能回退，可能是因为新增的日志。）
- 图表 **train/loss over epoch**，图例 **pre-refactor** 和 **post-refactor**；纵轴 **0、1、2、3、4**，横轴 **200、400、600、800、1k、1.2k、1.4k**。两条曲线几乎重合，从约 **3.6** 下降到接近 **0**。

![PR 报告中的运行表：5 个 run 及其 Runtime](slides/51_pr_report_runs_table.webp)

报告下方的运行表，**Name (2 visualized)**，分页 **1-5 of 5**，列 **Name / GitHub / Created / Runtime / End Time / ID**：

| Name | Created | Runtime | End Time | ID |
| --- | --- | --- | --- | --- |
| overfit-batches-4 | 3mo ago | **1h 19m 26s** | May 06 '22 | 2xquxato |
| sparkling-frost-264 | 3mo ago | **8m 28s** | May 25 '22 | 2zyibty5 |
| dainty-elevator-267 | 3mo ago | **39m 57s** | May 25 '22 | 1zvk22f3 |
| line-morning-279 | 3mo ago | **3m 28s** | May 26 '22 | 2zmeaub |
| soft-puddle-315 | 3mo ago | **2m 39s** | May 26 '22 | 2b67afqx |

表格上方有一个小图，纵轴 **0、200、400**，横轴 **Time (minutes)** 刻度 **0、20、40、60**；筛选条显示 **Run: sparkling-frost-264**。

### 11.3 Blog Post Report

![Blog Post Report：DALL-E Mini 报告的 Training DALL-E Mini 一节](slides/52_blog_report_dalle_mini.webp)

**23:56** **最后一种报告**包含大量**额外的文字、额外的上下文和信息**，并努力用记录的信息做出**非常漂亮的图表**，这样不仅可以向审阅代码和 pull request 的人、或者查看项目状态的人传达信息，还可以向**团队之外的人**传达，比如组织内的其他利益相关者，甚至更广泛的机器学习社区。

notebook：只要投入足够的努力，实验管理系统里记录的数据可以变得足够清晰、足够有上下文，从而在团队之外也能被理解和使用，甚至很美观。结果是一份**更接近博客文章**，而不是仪表盘或内部文档的报告。用途：

- 大型组织中团队之间或纵向的沟通；
- 用于品牌和招聘的对外技术传播；
- 吸引用户或贡献者。

```python
dalle_mini_blog_url = "https://wandb.ai/dalle-mini/dalle-mini/reports/DALL-E-Mini-Explained-with-Demo--Vmlldzo4NjIxODA#training-dall-e-mini"

IFrame(src=dalle_mini_blog_url, width="100%", height=frame_height)
```

讲者说：W&B 网站上有很多很棒的这类例子。这里看的是 **DALL·E Mini** 项目（现在叫 **Craiyon**）的报告，来自 FSDL 校友 **Boris Dayma** 等人。它包含大量关于 DALL·E Mini **如何训练**、训练期间**指标是什么样**、**输出是什么样**的细节，而且都处在那里记录的全部信息的上下文中，任何时候都可以点进去仔细查看这个已经成为**最受欢迎的开源机器学习模型之一**的项目。

嵌入页面 **Training DALL-E Mini**：

- “The model is programmed in JAX to take full advantage of the TPU's.”
- “We pre-encoded all our images with the image encoder for faster data loading.”
- “We quickly settled on few parameters that seemed to work well:”
  - Batch size per TPU per step: **56** to max the memory available per TPU
  - Gradient accumulation: **8** steps for an effective batch size of **56 x 8 TPU chips x 8 steps = 3584** images per update.
  - Optimizer: **Adafactor** for its memory efficiency which let us use a higher batch size.
  - Learning rate with **2,000** warmup steps and a linear decay.
- “We dedicated half a day to finding a good learning rate for our model by launching a hyper parameter search.”

![DALL-E Mini 学习率搜索：learning_rate 与 eval/loss 的平行坐标式图表](slides/53_dalle_learning_rate_parallel.webp)

学习率搜索的图表：左侧 **learning_rate** 轴刻度 **8e-3、3e-3、2e-3、1e-3、8e-4、5e-4、4e-4、3e-4、2e-4、1e-4**；右侧 **eval/loss** 轴刻度 **6.2、6.4、6.6、6.8、7.0、7.2、7.4、7.6、7.8、8.0、8.4**。较大的学习率对应较低的 eval/loss（落在 6.2 到 6.4 附近），最小的几个学习率对应 7.6 到 8.4 之间较高的 eval/loss。

![DALL-E Mini：不同学习率下的 eval/loss 与 train/loss 曲线](slides/54_dalle_eval_train_loss.webp)

- **eval/loss**：图例 **lr 0.005**、**lr 0.003**、**lr 0.002661**、**lr 0.001**；纵轴刻度 **6.4、6.2、6、5.8、5.6、5.4**。
- **train/loss**：同样的四个学习率；纵轴刻度 **6.6、6.4、6.2、6、5.8、5.6、5.4**。
- 横轴 **train/step**，刻度 **5k、10k、15k、20k、25k**。
- 下方说明文字：**learning rate (log scale)** 与 **train/loss, eval/loss**。

![Validation loss in the final 24h (run resumed from checkpoint)](slides/55_dalle_validation_loss_final_24h.webp)

**Validation loss in the final 24h (run resumed from checkpoint)**，系列为 **eval/loss**。纵轴刻度 **5.15、5.14、5.13、5.12、5.11、5.1**，横轴刻度 **20、25、30、35、40**，曲线从约 **5.147** 持续下降到约 **5.098**。下方是 **Run set 761**。

---

## 12. 用 W&B Sweeps 做超参数搜索

**25:00** 除了运行**精心挑选的单个实验**——想看改变某个单一参数或某一段代码的影响——有时需要运行**大量实验**。最常见的这种工作流是**优化机器学习系统的超参数**。

超参数是像**学习率、batch size、层数**这样的东西，或者系统中**任何不能通过梯度下降优化的可配置部分**。

notebook：网络深度、各层的非线性、学习率以及优化器的其他参数，都不能（轻易地）通过下降损失函数的梯度来选择。但这些影响被梯度直接优化的参数的参数，也就是**超参数**，仍然可以优化，本质上是**尝试各种选项并选出效果最好的值**。

人们找到的选择这些值的最好方式有几种：

- 使用**接近过去人们找到的值**；
- **仔细建立对这些值应该是多少的直觉**；
- 或者在一次大规模的超参数搜索（sweep）中**尝试大量取值**。

notebook 的观点：**一般来说，用最少的努力就能获得超参数优化的大部分收益。** 投入更多算力可以挤出少量额外的验证或测试性能，这在排行榜上很好看，但**通常不会转化为更好的用户体验**。

**FSDL 一般建议直接使用其他工具中内置的超参数搜索工作流。** 如果用 **SageMaker**，可能有相应工具；如果用 **Ray** 扩展分布式训练，Ray 里有超参数优化工具；**W&B** 里也有超参数优化工具，而且非常容易使用。notebook 补充：W&B 让最直接的超参数优化变得非常容易，还支持一些更高级的工具，例如用于**提前终止表现差的运行**的 **Hyperband**；可以使用同一个训练脚本，**不需要运行优化服务器**，只需要写一个配置 YAML 文件。

![sweep 配置文件 simple-overfit-sweep.yaml](slides/56_sweep_yaml.webp)

**要使用 W&B 的超参数优化工具，只需要写一个 YAML 文件。** lab 里有一个示例，里面注释很多，所以看起来可能比实际需要的更长、更复杂；本质上需要指定**要运行什么命令**和**有哪些参数**。可以使用与训练模型**完全相同的代码**。

```python
%%writefile training/simple-overfit-sweep.yaml
# first we specify what we're sweeping
# we specify a program to run
program: training/run_experiment.py
# we optionally specify how to run it, including setting default arguments
command:
    - ${env}
    - ${interpreter}
    - ${program}
    - "--wandb"
    - "--overfit_batches"
    - "1"
    - "--log_every_n_steps"
    - "25"
    - "--max_epochs"
    - "100"
    - "--limit_test_batches"
    - "0"
    - ${args}  # these arguments come from the sweep parameters below

# and we specify which parameters to sweep over, what we're optimizing, and how we want to optimize it
method: random  # generally, random searches perform well, can also be "grid" or "bayes"
metric:
    name: train/loss
    goal: minimize
parameters:
    # LineCNN hyperparameters
    window_width:
        values: [8, 16, 32, 64]
    window_stride:
        values: [4, 8, 16, 32]
    # Transformer hyperparameters
    tf_layers:
        values: [1, 2, 4, 8]
    # we can also fix some values, just like we set default arguments
    gpus:
        value: 1
    model_class:
        value: LineCNNTransformer
    data_class:
        value: IAMLines
    loss:
        value: transformer
```

- **program**：要运行的程序 `training/run_experiment.py`。
- **command**：如何运行它，包括默认参数：`--wandb`、`--overfit_batches 1`、`--log_every_n_steps 25`、`--max_epochs 100`、`--limit_test_batches 0`，再加上来自下面 sweep 参数的 `${args}`。
- **method: random**：一般随机搜索表现不错，也可以是 `"grid"` 或 `"bayes"`。
- **metric**：`train/loss`，目标 `minimize`。
- **parameters**：`window_width` 取 **[8, 16, 32, 64]**，`window_stride` 取 **[4, 8, 16, 32]**，`tf_layers` 取 **[1, 2, 4, 8]**；固定 `gpus: 1`、`model_class: LineCNNTransformer`、`data_class: IAMLines`、`loss: transformer`。

这个 YAML 文件基本上是用来配置超参数搜索的**控制器（controller）**。讲者说：控制器是一个**轻量进程**，运行在 **W&B 服务器**上，等待 **agent** 发来请求；agent 负责真正训练模型，看这些超参数效果如何。notebook：controller 只决定接下来尝试哪些超参数，并协调更重的训练；因为它运行在 W&B 服务器上，所以不用为通信开放端口、结束后清理等事情操心。

![创建 sweep：Created sweep with ID: 10kadupc](slides/57_sweep_created.webp)

```python
!wandb sweep training/simple-overfit-sweep.yaml --project fsdl-line-recognizer-2022
simple_sweep_id = wb_api.project("fsdl-line-recognizer-2022").sweeps()[0].id
```

屏幕输出：

```text
wandb: Creating sweep from: training/simple-overfit-sweep.yaml
wandb: Created sweep with ID: 10kadupc
wandb: View sweep at: https://wandb.ai/cfrye59/fsdl-line-recognizer-2022/sweeps/10kadupc
wandb: Run sweep agent with: wandb agent cfrye59/fsdl-line-recognizer-2022/10kadupc
```

然后可以启动一个 **agent** 来执行 controller 的指令：

```python
%%time

# interrupt twice to terminate this cell if it's running too long,
#   it can be over 15 minutes with some hyperparameters

!wandb agent --project fsdl-line-recognizer-2022 --entity {wb_api.default_entity} --count=1 {simple_sweep_id}
```

注释说明：如果这个单元运行太久，可以**中断两次**来终止它；某些超参数下可能超过 **15 分钟**。

![agent 启动：收到的配置 tf_layers 2](slides/58_sweep_agent_started.webp)

**约 27:08** 在这里启动一个 agent。屏幕输出：

```text
wandb: Starting wandb agent 🕵️
2022-08-16 22:59:25,176 - wandb.wandb_agent - INFO - Running runs: []
2022-08-16 22:59:25,418 - wandb.wandb_agent - INFO - Agent received command: run
2022-08-16 22:59:25,418 - wandb.wandb_agent - INFO - Agent starting run with config:
    data_class: IAMLines
    gpus: 1
    loss: transformer
    model_class: LineCNNTransformer
    tf_layers: 2
```

随后：

```text
    window_stride: 8
    window_width: 32
2022-08-16 22:59:25,420 - wandb.wandb_agent - INFO - About to run command: /usr/bin/env python training/run_experiment.py --wandb --overfit_batches 1 ...
wandb: Currently logged in as: cfrye59. Use `wandb login --relogin` to force relogin
wandb: wandb version 0.13.1 is available! To upgrade, please run:
wandb: $ pip install wandb --upgrade
wandb: Tracking run with wandb version 0.12.17
wandb: Run data is saved locally in /content/fsdl-text-recognizer-2022/training/logs/wandb/offline-run-20220816_225928-zst5y9q8
wandb: Run `wandb offline` to turn off syncing.
```

这次 agent 抽到的组合是 **tf_layers 2**、**window_stride 8**、**window_width 32**。

讲者说：这个 agent **只运行一组超参数**，因为传了参数 **`--count=1`**。一般来说可以不提供这个参数，对很多类型的超参数搜索，agent 会**一直运行下去**，尝试不同的值，可以随时终止它，无论是从机器上还是从 W&B 界面。notebook 补充：不提供 `--count` 时，对随机或贝叶斯 sweep，agent 会一直运行，直到 sweep 被终止，而终止可以从 W&B 界面完成。

这种非常简单的超参数优化方法有很多不错的特性。其中一个是：**在一台有两块 GPU 的机器上启动两个独立的 agent 非常容易**——每块 GPU 一个 agent，或者每四块 GPU 一个 agent，随你安排——只需要在调用 `wandb agent` 命令前**修改环境变量**。

**`CUDA_VISIBLE_DEVICES`** 环境变量决定单个进程能看到哪些 GPU。如果打开两个终端，一个设置 `CUDA_VISIBLE_DEVICES=0`，另一个设置 `CUDA_VISIBLE_DEVICES=1`，两块 GPU 就会各自运行独立的实验，**超参数优化的速度可以提高一倍**，而且几乎不费力气。

```text
CUDA_VISIBLE_DEVICES=0 wandb agent $SWEEP_ID
# open another terminal
CUDA_VISIBLE_DEVICES=1 wandb agent $SWEEP_ID
# and so on
```

---

## 13. 练习概览

![Exercises：并行 agent 的写法，以及第一个练习 Contribute to a hyperparameter search](slides/59_exercises_community_sweep.webp)

**28:15** 本实验有几个练习。notebook：**We include optional exercises with the labs for learners who want to dive deeper on specific topics.**

### 13.1 🌟 Contribute to a hyperparameter search

第一个、也是最简单的练习：可以**启动自己的 agent**，为一个大型超参数搜索做贡献。这个搜索由 Full Stack Deep Learning 发起，在这些**文本行数据**和 **CNN Transformer 架构**上尝试 **1000 万**种可能的超参数组合。

> We've kicked off a big hyperparameter search on the `LineCNNTransformer` that anyone can join!
>
> There are ~10,000,000 potential hyperparameter combinations, and each takes 30 minutes to test, so checking each possibility will take over 500 years of compute time. Best get cracking then!

- 约 **10,000,000** 种潜在的超参数组合；
- 每种需要 **30 分钟**测试；
- 所以检查每一种可能性需要**超过 500 年**的计算时间。

```python
sweep_entity = "fullstackdeeplearning"
sweep_project = "fsdl-line-recognizer-2022"
sweep_id = "e0eo43eu"
sweep_url = f"https://wandb.ai/{sweep_entity}/{sweep_project}/sweeps/{sweep_id}"

print(sweep_url)
IFrame(src=sweep_url, width="100%", height=frame_height)
```

运行这个单元会打开该超参数优化 sweep 的面板，并打印可以查看当前状态的 URL。也可以通过 API 获取 sweep 的信息，包括正在搜索的超参数：

```python
sweep_info = wb_api.sweep("/".join([sweep_entity, sweep_project, sweep_id]))
```

```python
hyperparams = sweep_info.config["parameters"]
hyperparams
```

![社区 sweep e0eo43eu：validation/loss v. created 散点图与参数重要性](slides/60_sweep_validation_loss_importance.webp)

在单独的浏览器标签页中打开 sweep 页面，面包屑 **fullstackdeeplearning / Projects / fsdl-line-recognizer-2022 / Sweeps / e0eo43eu**，标题 **Sweep: e0eo43eu**，分组 **Sweep 3**。

- 左侧运行列表 **Name (130 visualized)**，分页 **1-20 of 130**。可见 comic-sweep-198、sleek-sweep-194、peachy-sweep-193、rural-sweep-192、crisp-sweep-191、true-sweep-185、lilac-sweep-184、genial-sweep-183、vital-sweep-180、pleasant-sweep-179、eager-sweep-178、resilient-sweep-175、graceful-sweep-174。
- 图表 **validation/loss v. created**：纵轴刻度 **2、2.2、2.4、2.6、2.8、3、3.2、3.4、3.6、3.8、4、4.2**；横轴 **Created** 的标签包括 Aug 14 '22 21:26、Aug 14 '22 22:13、Aug 14 '22 23:00、Aug 14 '22 23:39、Aug 15 '22 00:13、Aug 15 '22 06:17、Aug 15 '22 21:48、Aug 15 '22 22:46、Aug 16 '22 11:53、Aug 16 '22 13:51。图中还有一条阶梯状下降的线，表示随时间出现的最好验证 loss，最后落在 **2** 附近。
- 右侧面板 **Parameter importance with respect to validation/loss**，**1-10 of 13**，列为 **Config parameter / Importance / Correlation**，依次是 **lr、tf_dim、tf_layers、batch_size、conv_dim、fc_dropout、tf_dropout、num_workers、window_stride、tf_nhead**。**lr 的重要性条最长**，**tf_dim 第二**。相关性条：lr 为粉色，tf_dim 为粉色，tf_layers 为青色，batch_size 为青色。

讲者说：可以看到一些不错的图表，显示**验证 loss 的最终值**，还有一个图表显示**哪些参数对最终值影响最大**。**在最初的大约 200 次实验中，影响最大的参数是学习率（learning rate）**，不过 **transformer 维度（transformer dimension）也显得很重要**：**更大的 transformer 维度意味着更低的验证 loss**。

![平行坐标图：各超参数轴与 validation/loss，箭头指向 validation/loss 高的一端](slides/61_sweep_parallel_coordinates.webp)

**约 29:09** 还有非常好用的**平行坐标图（parallel coordinates chart）**，可以**筛选 run**，看哪些 run 的验证 loss 最差、哪些最好。各轴依次是 **batch_size、conv_dim、fc_dim、fc_dropout、lr、tf_dim、tf_dropout、tf_fc_dim、tf_layers、tf_nhead、window_stride、window_width、validation/loss**。最右侧 validation/loss 的颜色刻度从上到下包括 **4.2、4、3.8、3.6、3.4、3.2、3、2.8、2.6、2.4、2.2、2**。约 29:14 有红色箭头指向 validation/loss 轴**上端**（高 loss 的一端）。上方还能看到一条阶梯状下降的最好验证 loss 曲线，从约 **2.4** 降到 **2** 附近。左侧列表这时还显示 olive-sweep-172。

讲者举例：比如只关心**学习率最高**的那些 run，那么在这个条件下，**哪个参数对改变验证 loss 最重要**，这些参数又有什么影响？上面的图表会随之**重新计算**。

![筛选后的 sweep：Name (32 visualized)，参数重要性改为 tf_dim 第一](slides/62_sweep_filtered_importance.webp)

筛选后，分组标题变成 **Sweep 1**，平行坐标中的线变成深紫色。运行列表变成 **Name (32 visualized)**，**validation/loss v. created** 的横轴从 Aug 14 '22 05:20 到 Aug 16 '22 13:00，纵轴刻度 **2** 到 **4.2**。

参数重要性面板 **1-10 of 13** 变为：**tf_dim、tf_layers、fc_dropout、tf_dropout、tf_nhead、conv_dim、window_width、fc_dim、window_stride、batch_size**。**tf_dim 最长**；**tf_layers 第二**，相关性条是很长的青色；fc_dropout、tf_dropout、tf_nhead 为粉色；conv_dim 为青色；window_stride 为粉色。

讲者说：这是一个很好的界面，可以对超参数优化实验的结果做一些**快速的探索性分析**；之后可以把数据拉下来做**严格的统计分析**，或者直接 **“yolo”**，挑出**表现最好的参数**，开始一次大规模训练。

![回到 notebook：贡献 sweep 的 count 单元，以及练习 Write some manual logging in wandb](slides/63_contribute_and_manual_logging.webp)

要为这个 sweep 做贡献，把下面单元里的 **count** 改成大于 0 的数再运行。每次迭代如果不崩溃（例如因为显存不足），会运行 **30 分钟**。

```python
count = 0  # off by default, increase it to join in!

if count:
    !wandb agent {sweep_id} --entity {sweep_entity} --project {sweep_project} --count {count}
```

讲者补充：sweep 中的单次运行大约需要 **30 分钟**来检查一种超参数配置，当然除非它在**前 30 秒**就因为**显存不足（out of memory）**崩溃了——某些超参数组合在某些系统上会发生这种情况。

### 13.2 🌟🌟 Write some manual logging in `wandb`

**30:15** 第二个练习要求**更熟悉 Python 中的 `wandb` SDK**。FSDL Text Recognizer 代码库里几乎所有事情都使用与 **PyTorch Lightning 的集成**；但如果想**手动记录**，例如重新实现那些结构化表格中的图像和文本记录，或者想把 W&B 用于**没有集成的其他框架**，就需要学习这些方法。

notebook：下面的单元用 `wandb.init` 启动一个 run，并用 `wandb.config` 提供配置超参数。它还计算一个 `loss` 值，并保存文本文件 `logs/hello.txt`。

给这个单元加上 W&B 的指标和 artifact 记录：

- 用 **`wandb.log`** 在每一步记录 loss；
- 用 **`wandb.log_artifact`** 把 `logs/hello.txt` 保存到名为 **`hello`** 的 artifact 中，类型随意。

```python
import math
import os
import random

import wandb


os.makedirs("logs", exist_ok=True)

project = "trying-wandb"
config = {"steps": 50}


with wandb.init(project=project, config=config) as run:
    steps = wandb.config["steps"]

    for ii in range(steps):
        loss = math.exp(-ii) + random.random() / (ii + 1)  # ML means making the loss go down

    with open("logs/hello.txt", "w") as f:
        f.write("hello from wandb, my dudes!")

    run_id = run.id
```

如果正确完成了练习，下面的检查单元会**只打印 🥞 表情，不打印 🥲**，然后在 iframe 中打开这个 run。检查内容：loss 是否记录、是否在所有 step 上都记录了、是否有名为 `hello:v0` 的 artifact、artifact 里是否有 `hello.txt`。

```python
hello_run = wb_api.run(f"{project}/{run_id}")

# check for logged loss data
if "loss" not in hello_run.history().keys():
    print("loss not logged 🥲")
else:
    print("loss logged successfully 🥞")
    if len(hello_run.history()["loss"]) != steps:
        print("loss not logged on all steps 🥲")
    else:
        print("loss logged on all steps 🥞")

artifacts =  hello_run.logged_artifacts()

# check for artifact with the right name
if "hello:v0" not in [artifact.name for artifact in artifacts]:
    print("hello artifact not logged 🥲")
else:
    print("hello artifact logged successfully 🥞")
    # check for the file inside the artifacts
    if "hello.txt" not in sum([list(artifact.manifest.entries.keys()) for artifact in artifacts], []):
        print("could not find hello.txt 🥲")
    else:
        print("hello.txt logged successfully 🥞")
```

### 13.3 🌟🌟 Find good hyperparameters for the `LineCNNTransformer`

![练习：Find good hyperparameters for the LineCNNTransformer](slides/64_find_good_hyperparameters.webp)

**30:44** 第三个练习邀请你尝试为 **`LineCNNTransformer`** 找到自己的好超参数。讲者说：他特别想看看**有没有人能找到比大型超参数优化 sweep 得到的结果更好的一组超参数**。

> The default hyperparameters for the `LineCNNTransformer` are not particularly carefully tuned.
>
> Try and find some better hyperparameters: choices that achieve a lower loss on the full dataset faster.
>
> If you observe interesting phenomena during training, from promising hyperparameter combos to software bugs to strange model behavior, turn the charts into a W&B report and share it with the FSDL community or open an issue on GitHub with a link to them.

```python
# check the sweep_info.config above to see the model and data hyperparameters
#   read through the --help output for all potential arguments
%run training/run_experiment.py --model_class LineCNNTransformer --data_class IAMLines \
  --loss transformer --batch_size 32 --gpus {gpus} --max_epochs 5 \
  --log_every_n_steps 50 --wandb --limit_test_batches 0.1 \
  --limit_train_batches 0.1 --limit_val_batches 0.1 \
  --help  # remove this line to run an experiment instead of printing help

last_hyperparam_expt = wandb.run  # in case you want to pull URLs, look up in API, etc., as in code above

wandb.finish()
```

讲者说：如果在训练这个 LineCNNTransformer 时观察到任何有趣的现象，就把那些图表做成 **W&B report**，在 YouTube 或 Twitter 上分享给 Full Stack Deep Learning 社区的其他人；如果看到 bug 或奇怪的行为，就在 **GitHub 上开 issue**，附上 W&B report 或 run 页面的链接，课程团队会去看。

### 13.4 🌟🌟🌟 Add logging of tensor statistics

![练习：Add logging of tensor statistics](slides/65_tensor_statistics_exercise.webp)

**31:24** 最后一个练习**需要最多的额外编码**：使用 **torchmetrics** 库，为张量添加一些额外的**统计信息记录**。它能让你看到**实际计算被记录到实验管理系统中的指标的代码**是什么样的，并对 **PyTorch Lightning** 和 **torchmetrics** 中的指标与日志做更深入的了解。

> In addition to logging model inputs and outputs as human-interpretable media, it's also frequently useful to see information about their numerical values.
>
> If you're interested in learning more about metric calculation and logging with Lightning, use `torchmetrics` to add tensor statistic logging to the `LineCNNTransformer`.
>
> `torchmetrics` comes with built in statistical metrics, like `MinMetric`, `MaxMetric`, and `MeanMetric`.
>
> All three are useful, but start by adding just one.

要让这个指标配合 `training/run_experiment.py` 使用，需要打开并编辑 `text_recognizer/lit_model/base.py` 和 `text_recognizer/lit_model/transformer.py`：

- 把指标加到 `BaseImageToTextLitModel` 的 `__init__` 方法中，在 `CharacterErrorRate` 出现的位置附近。
  - 还需要决定是否分别计算 train/validation/test 版本。无论怎样，**先只实现一个**。
- 在 `TransformerLitModel` 相应的 `_step` 方法中，加入 `Min`、`Max` 和/或 `Mean` 的指标计算和记录。
  - 以 `val_cer` 指标的计算和记录为参照来写代码。
  - `sync_dist=True` 只在分布式训练场景中重要，所以无论这个参数取什么值，可能都不会注意到问题。

额外挑战：用 `MeanSquaredError` 实现一个 `VarianceMetric`。提示：一种方法是使用 `torch.zeros_like` 和 `torch.mean`。

**约 31:50** 讲者总结：这就是本周关于实验管理的 lab 的全部内容。**下一次**会看到：如何**排查深度神经网络的训练问题**，如何在机器学习代码库中做**代码质量保障**，以及如何为机器学习系统**编写和运行测试**。视频在 tensor statistics 练习这一页结束。

---

## 14. 工程经验

1. **终端输出不是实验记录。** 指标在进度条里不断被覆盖，重启 notebook 或关掉终端后 stdout 就没了，传入的参数也可能无法重建。实验要能复现、能调试，就必须把指标、参数、git 状态和时间戳一起保存下来。

2. **记录时宁可多记。** 信息一旦消失就无法重建，而且事先很难知道哪一条信息会成为解决 bug、纠正故障或提升性能的关键。网络流量、磁盘 I/O、GPU/CPU 同步这类数据，平时看起来没用，训练跑了 12 小时变慢时却可能是唯一线索。

3. **共享的基础设施交给成熟工具。** 自己写日志系统代码量大、容易漏、可能拖慢训练，还要自己做 GUI 和 API。实验管理属于支撑性工作，用已经包含最佳实践的框架，可以把精力留给数据、模型和问题本身。

4. **TensorBoard 适合看单个实验，跨实验比较会变难。** 它是独立服务，需要自己启动、清理进程。实验一多，就很难从一条曲线跳到对应的元数据，也难以跨机器比较和协作。图表的坐标缩放也可能把曲线藏起来：本集 TensorBoard 的 validation/loss 纵轴只到 **0.9**，而同类训练的 validation/loss 在 3 左右。

5. **接入 W&B 的成本很低。** 在 Lightning 里主要是把 `logger` 从 `TensorboardLogger` 换成 `WandbLogger`，再加两行代码。Overview、System、Logs、Files 这些信息免费得到；`wandb.watch` 带来 Model 标签页和梯度直方图；`ModelCheckpoint` 这类 Lightning callback 负责 checkpoint。

6. **用系统指标抓性能回退。** GPU 利用率、温度、显存分配，以及 CPU、内存、线程数，可以帮助判断训练慢是不是硬件没有被用起来。多 GPU 时要同时看所有 GPU。

7. **`diff.patch` 能找出未提交的改动。** Files 标签页里的 `diff.patch` 记录了磁盘上的文件与所记录 git commit 的差异，适合排查开发中途、提交或 PR 过程中引入的 bug。

8. **指标之外要看输入和输出。** 把输入图像、真实文本和预测文本放进同一张表，才能看到模型到底输出了什么。本集的短训练里预测几乎全是 `e`、`t` 和空格，说明模型可能只学到了单字母统计规律；这类问题单看 loss 曲线不容易发现。表格还能直接做长度、字符频率这类探索性分析。

9. **项目页要靠过滤和定制图表讲清楚重点。** 项目里可能有大量 run，用过滤条件筛出关心的长训练，再用 Best Test CER、泛化差距、训练结束时的预测表等定制图表，把最重要的结论放到最前面。**泛化差距强烈为负，说明严重过拟合。**

10. **artifact 像目录，线性版本化，并用别名标记。** 从 `v0` 到 `latest`，Lightning 的 checkpoint callback 会给最佳模型加上 `best`。Lineage 图记录哪个 run 产生了哪个 artifact，为之后从生产模型追溯训练数据和训练 run 打基础。存储额度有限（2022 年 8 月免费额度为 **100GB**），可以写脚本删掉不用的 artifact。

11. **把记录下来的训练数据当作可复现的样本。** 训练时 DataLoader 出来的数据（包括增强后的版本）通常是临时的；记录到 W&B 后可以下载回来，用来发现数据处理和数据增强中的问题。

12. **原始记录要整理成面向读者的报告。** 记录越多越容易让不了解项目的人不知所措。仪表盘用来快速看状态和比较 baseline 与当前模型，对数坐标便于看低 loss 区间的差异；PR 文档报告把实验结果和版本控制状态连起来，让审阅者确信重构没有改变训练行为；博客式报告面向团队之外的读者。

13. **超参数优化先用少量努力拿到大部分收益。** 优先使用已有工具链里的搜索流程。W&B sweep 只需一个 YAML 文件，controller 在服务器上，agent 在训练机器上运行。`--count=1` 只跑一组；用 `CUDA_VISIBLE_DEVICES` 可以让多个 agent 在不同 GPU 上并行，两块 GPU 就能接近翻倍。

14. **暴力穷举不可行，要靠搜索和分析缩小范围。** 社区 sweep 有约 **10,000,000** 种组合，每种 **30 分钟**，全部检查超过 **500 年**。参数重要性图和平行坐标图可以先找出影响最大的参数（这里是学习率和 transformer 维度），筛选后再重新计算重要性，决定下一步。

---

## 15. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或说明 |
| --- | --- | --- |
| 片长 | **1930** 秒，**32:10** | — |
| 实验序号 | notebook 标题 **Lab 04: Experiment Management**，`lab_idx = 4` | 播放列表从上往下第 7 集；Lab 04 本身是第四个实验 |
| 第一次训练 | `--max_epochs 2`，`--limit_*_batches 0.1`，`--log_every_n_steps 10` | 用 10% 数据训练两个 epoch |
| 模型参数 | `LineCNNTransformer` **4.3 M**；`line_cnn` **1.6 M**；`embedding` **21.2 K**；`fc` **21.3 K**；`pos_encoder` **0**；`transformer_decoder` **2.6 M** | — |
| 参数大小 | 估计 **17.189 MB**；state dict 磁盘 **17.23 MB** | — |
| 第一次训练进度 | `35/35 [00:13<00:00, 2.67it/s, loss=3.21, ...`；单元 **42s completed at 3:03 PM** | 进度条右侧被摄像头挡住 |
| TensorBoard | 端口 **11717**，pid **377**；Smoothing **0.6** | — |
| TensorBoard train/loss | 纵轴刻度 **3.25、3.25、3.24、3.24、3.24** | — |
| TensorBoard validation/cer | 略低于 **2** 的水平线 | — |
| TensorBoard validation/loss | 纵轴刻度只到 **0.9**，绘图区为空 | 勾选了 Ignore outliers in chart scaling |
| W&B 运行名 | 屏幕 **noble-sunset-28**，ID **274xepns** | notebook 文字举例 “something like `dandy-sunset-1`”，只是示例 |
| wandb 版本 | **0.12.17**，提示可升级 **0.13.1** | — |
| W&B 训练 | `--max_epochs 10`、`--wandb`；单元 **3m 21s completed at 3:19 PM** | notebook：可能需要 **3 到 10 分钟** |
| Overview | Start **August 16th, 2022 at 3:16:10 pm**；Duration **2m 29s**；Python **3.7.13**；CPU **2**；GPU **1** × **Tesla P100-PCIE-16GB** | — |
| Overview Summary（运行中） | epoch **9**；lr-Adam **0.001**；mb_disk **17.22701**；nparams **4297331**；train loss **2.5039007663726807**；global_step **289** | — |
| 测试指标 | **test/cer 1.7564423084259033**；**test/loss 2.518328905105591** | — |
| 最佳 checkpoint | `version_2/epoch=0006-validation_loss=2.510-validation_cer=1.711.ckpt` | — |
| Run summary（结束） | epoch **10**；test/cer **1.75644**；test/loss **2.51833**；train/loss **2.5039**；global_step **290**；validation/cer **1.71211**；validation/loss **2.41672** | — |
| 同步文件 | **5** W&B files、**41** media files、**1331** artifact files、**1** other file | — |
| Files 标签页 | `config.yaml` **35.2KB**；`output.log` **3.4KB**；`requirements.txt` **8.3KB**；`wandb-metadata.json` **811.0B**；`wandb-summary.json` **192.2KB** | — |
| run 的 Artifacts | **1-20 of 32**，Consumer count 全为 **0** | — |
| 训练预测表 | 真实文本长度 **49、41、51、59、29**；直方图 `value_count` 刻度到 **80**；**1 - 5 of 32** | 口播：输出里 e、t 和空格很多 |
| 项目 | **Runs (443)**；过滤后 **9 visualized**，**1-9 of 9** | — |
| 项目顶层指标 | Best Test CER **0.1293**，范围 **(0.1293, 0.9479)**；Fastest Examples / Second **972.089**；Best Validation Loss **0.02081**，范围 **(0.02081, 2.111)** | — |
| artifact v0 | Size **51.7MB**；Num Files **1**；Alias Count **2**；Created **August 16th, 2022 15:16:38** | — |
| 存储 | 截至 2022 年 8 月 **100GB**，约 **700** 个 Text Recognizer checkpoint | 口播 “100 gigabytes” |
| API 列出的 artifact | `run-274xepns-trainpredictions:v29`、`run-274xepns-validationpredictions:v10`、`source-274xepns:v0` | — |
| 仪表盘 | Best Final Validation CER **0.02471**；Current Epoch **1500**；Final Epoch **1500**；tl;dr 约 **90 minutes** | — |
| 仪表盘 loss 提示 | 基线 **1.261 / 1.009 / 1.061 / 0.8554**；当前模型 **0.1543 / 0.1425 / 0.1308 / 0.1122** | 口播：新模型 loss 下降更快 |
| PR 报告运行 | Runtime **1h 19m 26s**、**8m 28s**、**39m 57s**、**3m 28s**、**2m 39s**；commit **ba9c709** | — |
| DALL·E Mini | batch **56**；梯度累积 **8**；**56 x 8 x 8 = 3584**；warmup **2,000** 步 | 口播 “dolly mini”“crayon”，屏幕为 **DALL·E Mini**、**Craiyon** |
| sweep | ID **10kadupc**；抽到 **tf_layers 2**、**window_stride 8**、**window_width 32** | — |
| 社区 sweep | **e0eo43eu**；**130 visualized**，筛选后 **32 visualized**；约 **10,000,000** 种组合；每种 **30 分钟**；**over 500 years** | 口播 “10 million” |
| 参数重要性 | 全部 run：**lr** 第一、**tf_dim** 第二；筛选后：**tf_dim** 第一、**tf_layers** 第二 | 口播：最初约 **200** 次实验中学习率影响最大 |
| 专名 | **Weights & Biases**、**TensorBoard**、**MLflow**、**LineCNNTransformer**、**IAMLines**、**Hyperband** | 自动字幕有 “wanby”“wandi”“co-op”“collab” 等听写；正文按屏幕写作 W&B、Colab |

---

## 16. 本集关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=NEGDJuINE9E |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| Lab 04 Colab | https://fsdl.me/lab04-colab |
| 本集 W&B run | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022/runs/274xepns |
| 项目页 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/workspace |
| Text Recognizer 报告合集 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/-Report-of-Reports---VmlldzoyMjEwNDM5 |
| Dashboard 报告 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Training-Run-2022-06-02--VmlldzoyMTAyOTkw |
| PR 报告 | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/reports/Overfit-Check-After-Refactor--VmlldzoyMDY5MjI1 |
| DALL·E Mini 报告 | https://wandb.ai/dalle-mini/dalle-mini/reports/DALL-E-Mini-Explained-with-Demo--Vmlldzo4NjIxODA#training-dall-e-mini |
| 本集创建的 sweep | https://wandb.ai/cfrye59/fsdl-line-recognizer-2022/sweeps/10kadupc |
| 社区 sweep | https://wandb.ai/fullstackdeeplearning/fsdl-line-recognizer-2022/sweeps/e0eo43eu |
| GitHub issues | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022/issues |

---

## 17. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–00:27 | 开场；Lab 04 标题与 What You Will Learn |
| 00:27–02:24 | 第一次训练 LineCNNTransformer on IAMLines；终端输出会丢什么；为什么需要可观测性 |
| 02:24–04:16 | 找日志目录并启动 TensorBoard；epoch、train/loss、validation/cer；TensorBoard 的局限与清理 |
| 04:16–06:48 | tensorboard.dev、git LFS、MLflow 等选项；推荐 W&B；集成代码；启动 W&B 训练 |
| 06:48–10:28 | run 界面：Charts、Overview、System、Model、Logs、Files、Artifacts |
| 10:28–12:12 | 训练结束的 Run history 与 Run summary；用 iframe 把 run 页面嵌进 notebook |
| 12:12–14:00 | W&B Tables：输入图像、真实文本、预测；长度与字符频率；ImageToTextTableLogger |
| 14:00–16:27 | Projects：过滤后的长训练；顶层指标；泛化差距；训练/验证预测；单个 run；过滤条件 |
| 16:27–18:52 | Artifacts：版本与别名；Overview、Metadata、Files、Lineage；存储上限 |
| 18:52–20:14 | wandb API：pandas 历史数据、列出 artifact、下载训练图像；MLOps 追溯流程（notebook） |
| 20:14–25:00 | Reports：Dashboard、PR 文档报告、DALL·E Mini 博客式报告 |
| 25:00–28:15 | Sweeps：YAML 配置、controller 与 agent、`--count=1`、`CUDA_VISIBLE_DEVICES` 并行 |
| 28:15–32:10 | 练习：社区超参数搜索、手动记录、寻找更好的超参数、张量统计；下一次 lab 预告 |
