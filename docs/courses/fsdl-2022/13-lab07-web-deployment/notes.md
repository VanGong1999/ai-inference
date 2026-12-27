# FSDL 2022｜Lab 07: Web Deployment 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——如何把训练阶段使用的 PyTorch 模型编译成**可移植的 TorchScript 二进制文件**并在 Weights & Biases（W&B）中做版本暂存与血缘追溯；如何把编译后的模型封装成轻量级 Python 类与 **CLI**，并编写**端到端模型开发冒烟测试**；为什么生产推理**默认优先用 CPU 而不是 GPU**（结合 PyTorch Profiler 对 **batch size 16 与 batch size 1** 的完整对比数据）；如何用 **Gradio** 快速构建交互式 Web UI、自动获得 **REST API** 并编写前端冒烟测试；如何从 **Model-in-Server** 架构演进到 **Model-as-a-Service（模型即服务）** 架构，用 **AWS Lambda** 无服务器云函数承载推理并让本地前端无缝切换远程后端；如何用 **ngrok** 为本地监听的服务提供带 **HTTPS** 的公网访问地址；以及如何编写 **Dockerfile** 将服务容器化并发布到镜像仓库。重点已用**加粗**标出。
>
> 关键 notebook、源码、W&B 血缘页面、PyTorch Profiler 性能图表、Gradio 演示和 Dockerfile 截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 07: Web Deployment (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=2j6rG-4zS6w |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下第 **13** 集） |
| 时长 | **31:02**（**1862** 秒） |
| 上传 | **2022-09-08**；频道 **The Full Stack** |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 讲者 | **Charles Frye**（屏幕上的 W&B 账号 **cfrye59**） |
| 配套 notebook | [Lab 07 Colab](https://fsdl.me/lab07-colab)（屏幕上的文件名 **lab07_deployment.ipynb**，位于 `lab07/notebooks/lab07_deployment.ipynb`） |
| 代码仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Overview |
| 01:06 | Compiling the model to TorchScript |
| 06:00 | Why not deploy on GPUs? |
| 08:58 | Building a GUI with gradio |
| 15:34 | Spinning up a model service |
| 21:11 | Creating a public URL with ngrok |
| 24:52 | Writing a Dockerfile for our server |
| 30:06 | Recap |

**字幕说明**：本笔记口播依据对视频音轨的**本地英文语音转写**，覆盖从 00:00 到 31:02 的完整讲解。专名、命令、代码和数字均以**屏幕为准**；口播与屏幕存在差异或笔误的地方统一收录在文末「数字核对与口播勘误」。

**画面说明**：本集为 Colab Pro notebook（`lab07_deployment.ipynb`）、W&B 嵌入页面、TensorBoard PyTorch Profiler 以及 Gradio 网页的现场演示。截图均为源视频**完整 16:9** 帧，**1920×1080**，没有裁切，右下角讲者圆形摄像头为原画面组成部分，予以保留。

---

## 目录

1. [开场与目标：从训练模型走向 ML 应用](#1-开场与目标从训练模型走向-ml-应用)
2. [把模型编译为 TorchScript 并用 W&B 管理血缘](#2-把模型编译为-torchscript-并用-wb-管理血缘)
3. [用轻量级 Python 类与 CLI 运行可移植模型](#3-用轻量级-python-类与-cli-运行可移植模型)
4. [为端到端模型开发流水线编写冒烟测试](#4-为端到端模型开发流水线编写冒烟测试)
5. [为什么推理默认不用 GPU：Batch Size 16 vs 1 性能剖析](#5-为什么推理默认不用-gpubatch-size-16-vs-1-性能剖析)
6. [用 Gradio 快速构建模型 UI 与 REST API](#6-用-gradio-快速构建模型-ui-与-rest-api)
7. [从 Model-in-Server 到 Model-as-a-Service：AWS Lambda 模型服务](#7-从-model-in-server-到-model-as-a-serviceaws-lambda-模型服务)
8. [用 ngrok 为 Gradio 前端创建公网 HTTPS URL](#8-用-ngrok-为-gradio-前端创建公网-https-url)
9. [在云服务器部署与编写 Dockerfile 容器化](#9-在云服务器部署与编写-dockerfile-容器化)
10. [全片回顾与下一集预告](#10-全片回顾与下一集预告)
11. [工程经验](#11-工程经验)
12. [数字核对与口播勘误](#12-数字核对与口播勘误)
13. [本集关键链接速查](#13-本集关键链接速查)
14. [附录：本集时间线](#14-附录本集时间线)

---

## 1. 开场与目标：从训练模型走向 ML 应用

**时间**：00:00–01:06

Charles Frye 开场指出，**Lab 07（Deployment）** 是整个课程中非常令人兴奋的一步：从这一集开始，我们终于**不再只是构建机器学习模型，而是真正开始构建由机器学习驱动的应用程序（ML-powered application）**。

notebook 顶部 **What You Will Learn** 列出了本集三大核心目标：

1. **如何把 PyTorch 模型转换成可移植的 TorchScript 二进制文件**（portable TorchScript binaries）。
2. **如何使用 `gradio` 为 ML 应用快速搭建一个简单的演示用户界面（demo UI）**，并分享给他人试用。
3. **如何将模型服务（model service）从前端界面拆分出来，并发布成一个公网可访问的应用**（longer-lasting public URL）。

在 Setup 单元中可以看到 `lab_idx = 7`，随后通过 `bootstrap` 配置 `PYTHONPATH` 以便在 Colab 环境中直接导入仓库模块。左侧目录栏完整展示了本 notebook 的结构（包含 *Compiling models to TorchScript*、*Tracing versus Scripting for TorchScript*、*Alternatives to TorchScript*、*A simple script for compiling and staging models*、*Running our more portable model via a CLI*、*Testing our model development pipeline*、*Cleaning up artifacts*、*Tuning inference performance on CPU and GPU*、*Building a simple model UI*、*Testing our UI*、*Start here, finish anywhere*、*Wrapping a model into a model service*、*Talking to a model service*、*Local in the front, serverless in the back*、*Serving a gradio app with ngrok*、*Launching a server on a cloud instance*）。

![Lab 07 标题页、学习目标与 Setup 单元](slides/slide_01_00m25s_overview.webp)

接着讲者先展示了一个**成品预览（sneak preview）**：打开浏览器标签页 `https://667277f2920b.ngrok.io`，任何人只要访问这个公网 URL，就能看到名为 **Text Recognizer** 的完整手写段落识别应用——左侧可以拖拽或上传图片、也可以直接点击底部的 4 张手写段落示例图（Examples），点击 **Submit** 即可运行推理并在右侧 **output** 框中返回识别出的字符串。页面底部还附带了 *Full-Paragraph Optical Character Recognition* 说明、GitHub 仓库链接以及 `view api · built with gradio` 入口。

![成品预览：运行在 ngrok 公网地址上的 Gradio Text Recognizer 应用](slides/slide_02_00m55s_sneak_preview.webp)

---

## 2. 把模型编译为 TorchScript 并用 W&B 管理血缘

**时间**：01:06–03:54

### 2.1 为什么训练 checkpoint 不能直接拿去部署，以及 4 步模型暂存流程

要让手写段落识别系统真正可用，首先需要高质量的模型权重。FSDL 团队在 **Lambda Labs GPU 云的 8 GPU 实例（8×V100）** 上完成了模型训练，并在训练过程中把 checkpoint 保存到了 **W&B Artifacts** 云存储中。

但训练保存下来的 **checkpoint 格式**主要是为了**恢复训练（restarting training）** 设计的（携带优化器状态、训练代码结构依赖等）；进入生产部署阶段后，我们不再关心断点续训，而是希望得到体积依赖更小、更容易跨环境运行的 **TorchScript** 编译产物。

notebook 的 **A simple script for compiling and staging models** 一节把**训练到生产的交接（hand-off between training and production）** 总结为 **4 步模型暂存工作流（model staging workflow）**：

1. **从 W&B 云存储中某个受追踪的训练运行（tracked training run）获取模型权重与超参数**。
2. **用这些权重和超参数将模型重新加载为 `LightningModule`**。
3. **对其调用 `to_torchscript`**，编译生成 TorchScript 二进制模型。
4. **把编译结果重新上传保存到 W&B 云存储**。

仓库提供了脚本 `training/stage_model.py` 来实现上述整个过程。在 notebook 单元 `[36]` 中运行 `%run training/stage_model.py --help` 可以看到完整用法：

```bash
%run training/stage_model.py --help
```

核心参数如下（以屏幕输出为准）：

| 参数 | 默认值 / 说明 |
| --- | --- |
| `-h, --help` | 显示帮助信息并退出 |
| `--fetch` | 若传入此参数，则在 `ENTITY/FROM_PROJECT` 中查找 `STAGED_MODEL_NAME` 对应的 artifact，并将其最新版本下载到本地 `/content/fsdl-text-recognizer-2022-labs/lab07/text_recognizer/artifacts/STAGED_MODEL_NAME` |
| `--entity ENTITY` | 下载 checkpoint 所用的 W&B 实体（默认 `cfrye59`） |
| `--from_project FROM_PROJECT` | 下载 checkpoint 的源项目（默认 `fsdl-text-recognizer-2022-training`） |
| `--to_project TO_PROJECT` | 上传编译后模型的目标项目（默认 `fsdl-text-recognizer-2022-training`） |
| `--run RUN` | 可选，指定在哪个 run 下查找带 `CKPT_ALIAS` 的 `model` 类型 artifact（默认 `None`） |
| `--ckpt_alias CKPT_ALIAS` | 标识待暂存 checkpoint 的别名，可手动或编程设置（默认 `'best'`） |
| `--staged_model_name STAGED_MODEL_NAME` | 暂存模型 artifact 的名称（默认 `'paragraph-text-recognizer'`） |

![模型暂存 4 步流程与 stage_model.py --help 输出前半部分](slides/slide_03_01m15s_stage_model_intro.webp)

在本 lab 中，我们不需要自己从头训练或重新编译模型，而是直接用 `--fetch` 拉取已经训练并编译好的 TorchScript 二进制文件（单元 `[8]`）：

```bash
%run training/stage_model.py --fetch --entity=cfrye59 --from_project=fsdl-text-recognizer-2021-training
```

屏幕输出的关键信息如下：

- `wandb: Downloading large artifact paragraph-text-recognizer:latest, 416.00MB. 1 files... Done. 0:0:0`
- `Using artifact cfrye59/fsdl-text-recognizer-2021-training/paragraph-text-recognizer:v8`
- Artifact 链接：`https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/artifacts/prod-ready/paragraph-text-recognizer/v8`
- 记录者（staging run）：`Logged by glad-glitter-429 -- fsdl-text-recognizer-2021-training/cfrye59/2aaexmgd`
- Run 链接：`https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/runs/2aaexmgd`

![stage_model.py 参数默认值与 --fetch 拉取 416.00MB 编译后模型输出](slides/slide_04_02m25s_stage_model_run.webp)

### 2.2 在 W&B 中追溯生产模型的完整血缘（Lineage）

**为什么一定要把编译后的模型也通过 W&B 托管，而不是直接丢进某个文件夹或 S3 桶？** 讲者演示了通过 `IFrame(staged_model_url, width="100%", height=720)` 嵌入的 W&B 界面，展示如何通过**两跳图遍历（two graph hops）** 把生产环境正在运行的模型追溯回最初的训练实验：

1. **查看生产模型 Artifact（`paragraph-text-recognizer`）**：
   - Type：**`prod-ready`**；Alias Count：**`2`**；Owner Entity：**`cfrye59`**；Owner Project：**`fsdl-text-recognizer-2021-training`**；Created At：**`May 30th, 2022`**。
   - 当前版本哈希 `3e07efa34aec61999c5a`，Aliases 为 **`ci-test`**、**`latest`**、**`v8`**，Digest 为 `311f26bc61d668aa2b79121b6221c4d8`，Created At 为 **`June 7th, 2022`**，Num Consumers 为 **`0`**，Num Files 为 **`1`**，Size 显示为 **`436.2...`** MB（十进制 436.2 MB 对应二进制 416.00 MiB），Created By 指向 **`glad-glitter-429`**。

![W&B 中 prod-ready 类型 artifact paragraph-text-recognizer:v8 的 Overview 页面](slides/slide_05_02m51s_wandb_artifact_overview.webp)

2. **第一跳——点进创建它的执行记录（`glad-glitter-429`）**：
   - 这是一次**模型暂存运行（tracked execution）**，本身不做训练，因此 *Loss over Wall Time* 和 *Loss over Epochs* 面板显示“There's no data for the selected runs”。

![W&B 中执行编译暂存的运行 glad-glitter-429 页面](slides/slide_06_03m06s_wandb_staging_run.webp)

3. **查看 `glad-glitter-429` 的 Artifacts 标签页**：
   - **Input artifacts**：Type 为 `model`，Name 为 **`model-1vrnrd8p:v41`**，Consumer count 为 **`8`**。
   - **Output artifacts**：Type 为 `prod-ready`，Name 为 **`paragraph-text-recognizer:v8`**，Consumer count 为 **`0`**。
   - 这清晰记录了“输入训练 checkpoint → 输出生产可用 TorchScript 模型”的转换关系。

![glad-glitter-429 的 Input artifacts 与 Output artifacts 血缘对应](slides/slide_07_03m12s_wandb_run_artifacts.webp)

4. **第二跳——点进输入 checkpoint（`model-1vrnrd8p`）并跳转回训练运行**：
   - `model-1vrnrd8p`（哈希 `32b9585268eb9667cf46`）Type 为 **`model`**，Alias Count 为 **`2`**，Aliases 为 **`best`** 和 **`v41`**，Created At 为 **`June 1st, 2022`**，Num Consumers 为 **`8`**，Num Files 为 **`1`**，Size 为 **`168.1...`** MB，Created By 为 **`training-run-2022-06-02-lambda-8xV100`**。

![W&B 中训练 checkpoint artifact model-1vrnrd8p:v41 的 Overview 页面](slides/slide_08_03m18s_wandb_checkpoint_artifact.webp)

   - 继续点击 `Created By` 即可回到真正的训练运行 **`training-run-2022-06-02-lambda-8xV100`**，直接看到完整训练曲线与全部指标：*Loss over Wall Time*（横轴 Time (minutes) 约 **0 到 515 分钟**，纵轴 0–4，loss 从约 2.55 快速降到 100 分钟时的 0.5 以下并趋于平稳）和 *Loss over Epochs*（横轴 **0 到 1000+ epoch**，训练与验证曲线同步收敛）。

![追溯回原始 8×V100 训练运行 training-run-2022-06-02-lambda-8xV100 的损失曲线](slides/slide_09_03m22s_wandb_training_run.webp)

讲者强调了一个重要工程认知：**当你只跑过几次实验、只维护一两个模型版本时，在 UI 或 API 里维护这些元数据关联似乎并不重要**——毕竟没跑过多少次 10 小时级别的实验，人工也能记住哪个实验产出了线上模型。**但随着团队扩大、模型和应用走向成熟，能够以编程方式（programmatically）追溯线上模型对应的训练实验、超参数、指标和数据版本，会变得至关重要。**

---

## 3. 用轻量级 Python 类与 CLI 运行可移植模型

**时间**：03:54–05:18

### 3.1 TorchScript 的首要价值是可移植性，而非单纯提速

讲者指出，切换到 **TorchScript** 确实会带来一定的性能收益，但**真正的首要收益（primary benefit）是模型变得极其可移植、代码依赖极低、很容易在各种环境启动**。我们不再需要把庞大的训练框架、数据集定义、LightningModule 代码全搬进生产环境；只需要一个兼容版本的 PyTorch，再加上把通用数据类型（图像、字符串）与 PyTorch `Tensor` 相互转换的少量代码即可。

notebook 中引入了新的轻量级模块 `text_recognizer/paragraph_text_recognizer.py` 及核心类 **`ParagraphTextRecognizer`**：

```python
from text_recognizer.paragraph_text_recognizer import ParagraphTextRecognizer

ParagraphTextRecognizer??

ptr = ParagraphTextRecognizer()
```

![Running our more portable model via a CLI 小节与 ParagraphTextRecognizer 导入](slides/slide_10_03m58s_portable_model_cli_intro.webp)

### 3.2 `ParagraphTextRecognizer` 源码逐行解析

屏幕右侧 Colab Help 面板完整展示了 `/content/fsdl-text-recognizer-2022-labs/lab07/text_recognizer/paragraph_text_recognizer.py` 中的类定义：

```python
class ParagraphTextRecognizer:
    """Recognizes a paragraph of text in an image."""

    def __init__(self, model_path=None):
        if model_path is None:
            model_path = STAGED_MODEL_DIRNAME / MODEL_FILE
        self.model = torch.jit.load(model_path)
        self.mapping = self.model.mapping
        self.ignore_tokens = self.model.ignore_tokens
        self.stem = ParagraphStem()

    @torch.no_grad()
    def predict(self, image: Union[str, Path, Image.Image]) -> str:
        """Predict/infer text in input image (which can be a file path or url)."""
        image_pil = image
        if not isinstance(image, Image.Image):
            image_pil = util.read_image_pil(image, grayscale=True)

        image_tensor = self.stem(image_pil).unsqueeze(axis=0)
        y_pred = self.model(image_tensor)[0]
        pred_str = convert_y_label_to_string(y=y_pred, mapping=self.mapping, ignore_tokens=self.ignore_tokens)

        return pred_str
```

可以看到整个推理类极其简洁：

1. **一行加载模型**：`self.model = torch.jit.load(model_path)`，直接从 TorchScript 二进制读取计算图、权重，甚至连字符映射表 `mapping` 和 `ignore_tokens` 也一并保存在编译产物中。
2. **输入预处理**：`predict` 支持传入 `str`（本地路径或 URL）、`Path` 或 `PIL.Image.Image`；若不是 PIL 图像则用 `util.read_image_pil(image, grayscale=True)` 读为灰度图，再经过 `ParagraphStem()` 转换并 `unsqueeze(axis=0)` 加上 batch 维度。
3. **关闭梯度推理与解码**：使用 `@torch.no_grad()` 装饰器避免构建计算图；调用 `self.model(image_tensor)[0]` 得到 token 序列，再经 `convert_y_label_to_string` 还原为字符串。

相比训练阶段初始化数据模块、模型、优化器和回调的庞大代码量，**推理类的代码体积（code footprint）大幅缩小**。

![Colab Help 面板展示 ParagraphTextRecognizer 完整源码](slides/slide_11_04m20s_paragraph_text_recognizer_code.webp)

### 3.3 在 notebook 与命令行（CLI）中运行推理

在 notebook 单元 `[11]` 中，直接传入测试集手写段落图片 `a01-077.png` 进行推理（运行耗时 **17s**）：

```python
from IPython.display import Image

example_input = "text_recognizer/tests/support/paragraphs/a01-077.png"

print(ptr.predict(example_input))
Image(example_input)
```

模型输出的完整识别文本为：

> `And, since this is election year in West Germany, Dr. Adenauer is in a tough spot. Joyce Egginton cables: President Kennedy at his Washington Press conference admitted he did not know whether America was lagging behind Russia in missile power. He said he was waiting for his senior military aides to come up with the answer on February 20.`

![调用 ptr.predict 对手写段落图像 a01-077.png 执行推理并展示原图与结果](slides/slide_12_04m45s_predict_sample_output.webp)

遵循 FSDL 一贯的代码设计原则——**既可以作为 Python 模块导入并在 Jupyter notebook 中交互实验，也可以直接作为命令行脚本执行以方便自动化**——我们同样可以直接从 CLI 运行它（耗时 **16s**）：

```bash
%run text_recognizer/paragraph_text_recognizer.py --help
%run text_recognizer/paragraph_text_recognizer.py {example_input}
```

屏幕上的 `--help` 说明特别指出：**位置参数 `filename` 不仅可以是本地路径，还可以是 HTTP URL、AWS/GCP/Azure 对象存储 URI、HDFS 路径，或任何 `smart_open` 库支持的资源定位符**。我们不必自己手写各种协议的读取分支，直接借助成熟的 **`smart_open`** 库即可统一处理。

![通过 CLI 运行 paragraph_text_recognizer.py --help 与推理示例，支持 smart_open 多协议路径](slides/slide_13_05m00s_cli_help_and_run.webp)

---

## 4. 为端到端模型开发流水线编写冒烟测试

**时间**：05:18–06:00

**创建模型是整个代码库最核心的功能（*the* critical function）**，因此必须为它编写测试——至少要有**冒烟测试（smoke tests）**，在代码被改坏时第一时间报警。此前仓库里虽然已经有数据加载测试和单步训练测试，但还没有覆盖**端到端模型开发（end-to-end model development）**（即把数据加载、模型训练、TorchScript 编译、上传 W&B、重新拉取串联起来）的测试。

为此，Lab 07 新增了 `training/tests/test_model_development.sh`。在单元 `[13]` 中用 `!cat training/tests/test_model_development.sh` 展示了完整脚本：

```bash
#!/bin/bash
set -uo pipefail
set +e

FAILURE=false

CI="${CI:-false}"
if [ "$CI" = false ]; then
  export WANDB_PROJECT="fsdl-testing-2022"
else
  export WANDB_PROJECT="fsdl-testing-2022-ci"
fi

echo "training smaller version of real model class on real data"
python training/run_experiment.py --data_class=IAMParagraphs --model_class=ResnetTransformer --loss=transformer \
  --tf_dim 4 --tf_fc_dim 2 --tf_layers 2 --tf_nhead 2 --batch_size 2 --lr 0.0001 \
  --limit_train_batches 1 --limit_val_batches 1 --limit_test_batches 1 --num_sanity_val_steps 0 \
  --num_workers 1 --wandb || FAILURE=true

TRAIN_RUN=$(find ./training/logs/wandb/latest-run/* | grep -Eo "run-([[:alnum:]])+\.wandb" | sed -e "s/^run-//" -e "s/\.wandb//")

echo "staging trained model from run $TRAIN_RUN"
python training/stage_model.py --entity DEFAULT --run "$TRAIN_RUN" --staged_model_name test-dummy --ckpt_alias latest --to_project "$WANDB_PROJECT" || FAILURE=true

echo "fetching staged model"
python training/stage_model.py --entity DEFAULT --fetch --from_project $WANDB_PROJECT --staged_model_name test-dummy || FAILURE=true
STAGE_RUN=$(find ./training/logs/wandb/latest-run/* | grep -Eo "run-([[:alnum:]])+\.wandb" | sed -e "s/^run-//" -e "s/\.wandb//")

if [ "$FAILURE" = true ]; then
  echo "Model development test failed"
  echo "cleaning up local files"
  rm -rf text_recognizer/artifacts/test-dummy
  echo "leaving remote files in place"
  exit 1
fi
echo "cleaning up local and remote files"
rm -rf text_recognizer/artifacts/test-dummy
python training/cleanup_artifacts.py --entity DEFAULT --project "$WANDB_PROJECT" \
  --run_ids "$TRAIN_RUN" "$STAGE_RUN" ...
```

![端到端模型开发冒烟测试脚本 test_model_development.sh 上半部分](slides/slide_14_05m25s_test_model_dev_top.webp)

脚本的设计亮点包括：

- **区分本地与 CI 项目**：根据 `CI` 环境变量自动切换 `WANDB_PROJECT`（本地用 `fsdl-testing-2022`，CI 用 `fsdl-testing-2022-ci`），避免污染正式训练项目。
- **在真实数据上跑极小规模的真实模型类**：使用真实数据类 `IAMParagraphs` 和模型类 `ResnetTransformer`，但把参数缩到极小（`--tf_dim 4 --tf_fc_dim 2 --tf_layers 2 --tf_nhead 2 --batch_size 2`）且每个阶段只跑 1 个 batch（`--limit_train_batches 1 --limit_val_batches 1 --limit_test_batches 1 --num_sanity_val_steps 0`），既验证了真实逻辑又保证了 CI 速度。
- **串联全流程并自动清理垃圾**：依次执行训练 → 从日志提取 `TRAIN_RUN` → 调用 `stage_model.py` 编译上传为 `test-dummy` → 再用 `--fetch` 拉回本地。**若任何一步出错，则将 `FAILURE=true`、清理本地临时文件、但保留远端 W&B 文件以便排查，并以 `exit 1` 报错；若全部成功，则同时清理本地与远端 W&B 测试 artifact（`training/cleanup_artifacts.py`）**。

![test_model_development.sh 下半部分：暂存、拉取、失败分支与远端 artifact 清理](slides/slide_15_05m45s_test_model_dev_bottom.webp)

---

## 5. 为什么推理默认不用 GPU：Batch Size 16 vs 1 性能剖析

**时间**：06:00–08:58

### 5.1 本集与之前所有 lab 的一个关键区别：不再使用 GPU

讲者提醒大家注意 Colab 运行时：如果你点开 Runtime Type，会发现 **Lab 07 并没有挂载 GPU 加速器，所有推理运算全部跑在 CPU 上**。这往往让初学者感到意外：既然深度学习训练离不开 GPU，为什么到了生产部署却默认跑在 CPU 上？

notebook 在 **Tuning inference performance on CPU and GPU** 一节给出了两个核心原因：

1. **工具生态成熟度不同**：绝大多数传统 Web 应用并不使用 GPU，因此**部署 GPU 后端服务的工具链和工程实践远不如 CPU 服务成熟**。
2. **更深层的原因——推理很难像训练那样把 GPU 跑满**：
   - **训练阶段**：我们面对的是静态或合成数据集，**训练代码完全掌控数据读取模式**，可以精准凑出最优的 batch size 来把昂贵的 GPU 填满。
   - **生产推理阶段**：用户请求是**彼此独立、随用户意愿随时到达**的。在线上凑 batch（动态批处理）很复杂，最简单的服务架构就是来一个请求处理一个（**batch size = 1**）。
   - **GPU 是高度并行处理器，而 batch 是最容易并行的维度**（例如把模型权重加载到显存一次，同时算完一整批样本再释放）。一旦退化到 batch size = 1，**GPU 利用率会断崖式暴跌**。

![Tuning inference performance on CPU and GPU 完整理论阐述](slides/slide_16_06m15s_cpu_vs_gpu_text.webp)

为了用实测数据说话，notebook 在单元 `[35]` 嵌入了 W&B 报告 **Trace Comparison: Batch Size 16 vs 1**（`https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-labs-lab05_training/reports/Trace-Comparison-Batch-Size-16-vs-1--VmlldzoyNTg2MTU4`），并提供了两份 TensorBoard PyTorch Profiler 链接用于对比。

![notebook 中嵌入的 W&B 报告 Trace Comparison: Batch Size 16 vs 1](slides/slide_17_07m20s_trace_comparison_embed.webp)

### 5.2 PyTorch Profiler 实测对比：Batch Size 16 vs Batch Size 1

讲者先后点开两份 TensorBoard **PYTORCH_PROFILER** Overview 页面，逐项对比了 **GPU Summary**、**Execution Summary** 表格与环形图，以及 **Step Time Breakdown**：

#### （1）Batch Size 16（Run `denim-spaceship-16` / `67j1qxws`）

- **硬件配置**：Worker 数 **1**，Device Type **GPU**，GPU 0 为 **NVIDIA GeForce GTX 1070 with Max-Q Design**，显存 **7.93 GB**，Compute Capability **6.1**。
- **GPU Summary**：
  - **GPU Utilization：`91.71 %`**（几乎整个执行过程中 GPU 都在满负荷干活）
  - **Est. SM Efficiency：`91.5 %`**
  - **Est. Achieved Occupancy：`56.81 %`**
- **Execution Summary**（Average Step Time = **`2,380,961 us`**，100%）：
  - **Kernel**：**`2,183,696 us`**（**`91.71%`**，环形图标注 **`91.7%`**）
  - **Memcpy**：`16,807 us`（`0.71%`）
  - **Memset**：`19 us`（`0%`）
  - **Runtime**：`0 us`（`0%`）
  - **DataLoader**：`0 us`（`0%`）
  - **CPU Exec**：`113,012 us`（`4.75%`）
  - **Other**：`67,427 us`（`2.83%`）

![TensorBoard PyTorch Profiler 性能总览：Batch Size 16（GPU 利用率 91.71%）](slides/slide_18_07m45s_profiler_batch16.webp)

#### （2）Batch Size 1（Run `cool-violet-13` / `1vj48h6j`）

- **硬件配置**：Worker 数 **1**，Device Type **GPU**，GPU 0 为 **Tesla P100-PCIE-16GB**，显存 **15.9 GB**，Compute Capability **6.0**。
- **GPU Summary**：
  - **GPU Utilization：`38.47 %`**（从超过 90% 暴跌到仅 38% 左右！）
  - **Est. SM Efficiency：`32.19 %`**
  - **Est. Achieved Occupancy：`36.57 %`**
- **Execution Summary**（Average Step Time = **`391,304 us`**，100%）：
  - **Kernel**：**`150,549 us`**（**`38.47%`**，环形图标注 **`38.5%`**）
  - **Memcpy**：`1,962 us`（`0.5%`）
  - **Memset**：`106 us`（`0.03%`）
  - **Runtime**：`0 us`（`0%`）
  - **DataLoader**：`0 us`（`0%`）
  - **CPU Exec**：**`168,311 us`**（**`43.01%`**，环形图标注 **`43%`**）
  - **Other**：**`70,376 us`**（**`17.98%`**，环形图标注 **`18%`**）

![TensorBoard PyTorch Profiler 性能总览：Batch Size 1（GPU 利用率跌至 38.47%，CPU Exec 占比高达 43.01%）](slides/slide_19_08m15s_profiler_batch1.webp)

#### 对比汇总表

| 指标 | Batch Size 16（`denim-spaceship-16`） | Batch Size 1（`cool-violet-13`） |
| --- | --- | --- |
| GPU 型号 | NVIDIA GeForce GTX 1070 with Max-Q Design（7.93 GB） | Tesla P100-PCIE-16GB（15.9 GB） |
| Average Step Time | **2,380,961 us**（约 2.38 s） | **391,304 us**（约 0.39 s） |
| **GPU Utilization** | **91.71 %** | **38.47 %** |
| Est. SM Efficiency | 91.5 % | 32.19 % |
| Est. Achieved Occupancy | 56.81 % | 36.57 % |
| Kernel 耗时占比 | **91.71%**（图 `91.7%`） | **38.47%**（图 `38.5%`） |
| **CPU Exec 耗时占比** | **4.75%** | **43.01%**（图 `43%`） |
| Other 耗时占比 | 2.83% | **17.98%**（图 `18%`） |

**核心结论**：在 batch size = 1 时，**我们在 CPU 上花在“挑选和调度要运行哪个 CUDA kernel”的时间（CPU Exec 43.01% + Other 17.98%）甚至超过了 GPU 真正执行计算的时间（Kernel 38.47%）**。因此讲者给出了一条非常明确的部署铁律：**在生产部署中，榨干 GPU 的难度远高于训练阶段；只有先试过 CPU 部署并且实测证明无法满足你的业务需求（如延迟或吞吐不达标）时，才应该引入 GPU 推理部署。**

---

## 6. 用 Gradio 快速构建模型 UI 与 REST API

**时间**：08:58–15:34

### 6.1 为什么 CLI 不够用，必须尽早做交互式 UI

虽然我们已经有了可移植模型和 CLI，但 **CLI 不是 UI——它最多只是搭建 UI 的地基**。深度学习模型处理的是人类高度关心的富媒体数据（音频、文本、图像）：

- 正如我们在模型开发阶段喜欢用 Jupyter notebook 直观地“看见并把玩”数据一样，在使用模型时也需要交互界面。
- **UI 不只是模型做完后的展示品，更是开发早期极佳的模型调试工具（model debugging tool）**：当你的模型可以直接在手机上打开、可以随手从电脑或网页复制粘贴、可以上传任意文件时，各种意想不到的真实世界输入分布会立刻暴露出来——这在固定数据集和静态 CLI 测试中极难复现。
- **越早按真实用户的交互方式（每次发一条自己关心的数据、观察单条预测结果）来使用模型，最终用户体验就会越好**。

然而从零用 Python 写 GUI 并不容易：浏览器是最好的 GUI 载体，但浏览器的通用语言（lingua franca）目前是 **JavaScript**。作为全栈深度学习工程师，我们已经要写带 C/C++ 加速的 Python、用 Bash 胶水脚本串联流程、用 SQL 访问数据库，难道现在还要从头学前端开发吗？notebook 给出建议：**长远来看学点前端很值得（推荐免费的 *The Odin Project*），但在当下，我们可以直接用 `gradio` 库把一个 Python 函数迅速包装成 Web 界面。**

![Building a simple model UI：为什么需要 UI 以及前端技术栈取舍](slides/slide_20_09m05s_building_ui_intro.webp)

### 6.2 `app_gradio/app.py` 与 `make_frontend` 源码解析

Lab 07 新增了 `app_gradio` 模块，核心脚本为 `app_gradio/app.py`。在 notebook 中执行 `%run app_gradio/app.py --help` 可以看到它的命令行参数：

```bash
%run app_gradio/app.py --help
```

- `--model_url MODEL_URL`：指定发送图像数据的远程模型服务 URL。图像会被 **base64 编码**、转为 **UTF-8 字符串**，再以 JSON 格式通过 **POST** 请求发送（键名为 `'image'`）。默认值为 `None`，表示直接调用本地运行的模型。
- `--port PORT`：暴露该 Web 服务器的端口，默认 **`11700`**。

Gradio 的一大优点是**在 notebook 里运行和在命令行里运行一样轻松**。单元 `[17]` 直接导入 `app` 并检查 `make_frontend`：

```python
from app_gradio import app

app.make_frontend??
frontend = app.make_frontend(ptr.predict)
```

![app_gradio/app.py --help 输出与导入 app 模块](slides/slide_21_10m15s_gradio_app_help.webp)

屏幕右侧 Colab Help 面板展示了 `app.make_frontend` 的完整源码（位于 `/content/fsdl-text-recognizer-2022-labs/lab07/app_gradio/app.py`）：

```python
def make_frontend(
    fn: Callable[[Image], str],
):
    """Creates a gradio.Interface frontend for an image to text function."""
    examples_dir = Path("text_recognizer") / "tests" / "support" / "paragraphs"
    example_fnames = [elem for elem in os.listdir(examples_dir) if elem.endswith(".png")]
    example_paths = [examples_dir / fname for fname in example_fnames]

    examples = [[str(path)] for path in example_paths]

    allow_flagging = "never"

    readme = _load_readme(with_logging=allow_flagging == "manual")

    # build a basic browser interface to a Python function
    frontend = gr.Interface(
        fn=fn,  # which Python function are we interacting with?
        outputs=gr.components.Textbox(),  # what output widgets does it need? the default text widget
        # what input widgets does it need? we configure an image widget
        inputs=gr.components.Image(type="pil", label="Handwritten Text"),
        title="📝 Text Recognizer",  # what should we display at the top of the page?
        thumbnail=FAVICON,  # what should we display when the link is shared, e.g. on social media?
        description=__doc__,  # what should we display just above the interface?
        article=readme,  # what long-form content should we display below the interface?
        examples=examples,  # which potential inputs should we provide?
        cache_examples=False,  # should we cache those inputs for faster inference? slows down start
        allow_flagging=allow_flagging,  # should we show users the option to "flag" outputs?
    )

    return frontend
```

核心设计非常直观：**绝大多数 ML 模型本质上就是一个“输入 → 输出”的 Python 函数**，只要把 `fn=ptr.predict`、输入组件（`Image(type="pil")`）、输出组件（`Textbox()`）、示例图列表和标题说明传给 `gr.Interface`，就能立刻得到一个可交互的 MVP。其中 `cache_examples=False` 避免了启动时提前跑完所有示例导致启动过慢，`allow_flagging="never"` 关闭了用户标记按钮（后续监控实验会再讨论如何收集反馈）。

![Colab Help 面板展示 app.make_frontend 完整源码](slides/slide_22_10m55s_make_frontend_code.webp)

### 6.3 启动 Gradio、交互演示（裁剪图片推理）与自动生成的 REST API

调用 `frontend.launch(share=True, width="100%")` 即可同时在 notebook 内部嵌出可交互界面，并生成一个**任何人都能从手机或另一台电脑访问的公网共享链接**（本单元输出 `https://18067.gradio.app`，并提示 **`This share link expires in 72 hours. For free permanent hosting, check out Spaces: https://huggingface.co/spaces`**）：

```python
frontend.launch(share=True, width="100%")
```

注意此时**模型实际上运行在你的 Colab notebook（或本地机器）进程里**，外部用户只是通过 Gradio 提供的临时公网隧道访问这个界面。

![在 Colab 中运行 frontend.launch(share=True) 嵌入 Gradio 界面并生成 72 小时公网 URL](slides/slide_23_12m08s_gradio_launch_notebook.webp)

讲者切到浏览器中提前打开的独立 Gradio 标签页（`https://22736.gradio.app`）做现场演示：点击底部第 2 张示例图加载整段手写文字，接着点击输入框右上角的铅笔图标打开内置图片编辑器。

![在独立 Gradio 网页中选中手写示例图并点击编辑按钮](slides/slide_24_12m42s_gradio_demo_crop.webp)

用内置裁剪工具只框选中间两行手写文字，点击 **Submit**，右侧 **output** 很快返回了准确的识别结果：

> `people, is good and attainable. "We remain for it. But the Tories`
> `never were." Interrupted by angry Tories, Mr. Brown retorted:`

![裁剪手写段落中的两行并点击 Submit，右侧输出准确识别结果](slides/slide_25_12m51s_gradio_demo_result.webp)

**隐藏福利：创建 UI 的同时，Gradio 自动为你生成了一个可编程调用的 REST API！** 点击页面底部的 `view api`（口播说“show API”）即可打开 API 文档页（`API Docs for https://22736.gradio.app/`），完整列出端点 **`POST /api/predict`**、完整地址 `https://22736.gradio.app/api/predict` 以及请求/响应的 **JSON（JavaScript Object Notation）** 格式：

- **Input Payload**：
  ```json
  {
    "data": [
      "(str | dict)  // base64 url data of 'Handwritten Text' Image component"
    ]
  }
  ```
- **Response Object**：
  ```json
  {
    "data": [
      "(str | None)  // text of 'output' Textbox component"
    ],
    "duration": "(float)  // number of seconds to run function call"
  }
  ```

![Gradio 自动生成的 API 文档页面：POST /api/predict 请求与响应格式](slides/slide_26_13m05s_gradio_api_docs.webp)

### 6.4 用 `base64` + `curl` 从命令行调用 API

回到 notebook，讲者演示如何用 Unix 命令行工具 `curl` 调用刚才的 API。**唯一需要额外处理的细节是如何把二进制图像塞进纯文本的 HTTP REST/JSON 请求体中**——标准做法是先用 **`base64 -w0`** 把 PNG 图像编码为单行 ASCII 字符串，加上 `data:image/png;base64,` 前缀拼成 JSON，再通过管道传给 `curl -d @-`（单元 `[21]`，运行耗时 **16s**）：

```python
response, = ! \
  (echo -n '{"data": ["data:image/png;base64,'$(base64 -w0 -i text_recognizer/tests/support/paragraphs/a01-077.png)'"] }') \
  | curl -s -X POST "${API_URL}/predict" -H 'Content-Type: application/json' -d @-

response
```

返回的原始 JSON 字符串中包含完整识别文本以及耗时字段：**`"duration":15.01778507232666`**、**`"average_duration":15.01778507232666`**（约 15 秒，纯 CPU 推理）。接着在单元 `[22]` 中使用 Python 标准库 `json.loads` 即可将 JSON 字典解析出来：

```python
import json

print(json.loads(response)["data"][0])
```

![用 base64 和 curl 调用 Gradio REST API 并通过 json.loads 解析返回结果](slides/slide_27_14m00s_curl_base64_api.webp)

### 6.5 为前端 UI 编写轻量级冒烟测试

由于新增了整套前端与 API 功能，我们同样需要测试以防后续改动破坏核心可用性。讲者指出，**对 Web 应用做彻底的端到端 UI 测试非常困难，往往需要引入 Python 生态之外的工具（如浏览器自动化测试工具），在快速迭代期投入产出比极低**。因此我们只写一个**最简单但直击要害的冒烟测试**（`app_gradio/tests/test_app.py`）：在无 GPU 环境下本地拉起前端，验证首页返回 HTTP 200，发送一张 base64 编码测试图到 `api/predict`，断言返回 JSON 里**没有 `"error"` 且包含 `"data"`**：

```python
import json
import os

import requests

from app_gradio import app
from text_recognizer import util

os.environ["CUDA_VISIBLE_DEVICES"] = ""

TEST_IMAGE = "text_recognizer/tests/support/paragraphs/a01-077.png"


def test_local_run():
    """A quick test to make sure we can build the app and ping the API locally."""
    backend = app.PredictorBackend()
    frontend = app.make_frontend(fn=backend.run)

    # run the UI without blocking
    frontend.launch(share=False, prevent_thread_lock=True)
    local_url = frontend.local_url
    get_response = requests.get(local_url)
    assert get_response.status_code == 200

    image_b64 = util.encode_b64_image(util.read_image_pil(TEST_IMAGE))

    local_api = f"{local_url}api/predict"
    headers = {"Content-Type": "application/json"}
    payload = json.dumps({"data": ["data:image/png;base64," + image_b64]})
    post_response = requests.post(local_api, data=payload, headers=headers)
    assert "error" not in post_response.json()
    assert "data" in post_response.json()
```

![app_gradio/tests/test_app.py 完整前端冒烟测试源码](slides/slide_28_15m18s_testing_ui.webp)

---

## 7. 从 Model-in-Server 到 Model-as-a-Service：AWS Lambda 模型服务

**时间**：15:34–21:11

### 7.1 Model-in-Server 架构的三大耦合问题

到目前为止，我们的 Gradio 界面直接包裹了 `ParagraphTextRecognizer.predict`——也就是说，**响应用户点击的前端 Web 服务器和执行深度网络推理的模型跑在同一个进程、同一台机器上**。这就是部署理论课讲过的 **Model-in-Server（模型内置于服务器）** 架构。起步阶段这样写非常简单直接，但很快就会暴露出**把太多东西绑死在一起（ties too many things together）** 的三大问题：

1. **执行与故障耦合**：一旦模型因为异常输入或神秘的 DNN bug 崩溃，整个 Web 服务器会跟着挂掉；反过来，只要 Gradio 前端出问题，模型 API 也彻底不可访问。
2. **依赖环境耦合**：Web 服务器和深度学习模型必须共用同一套 Python 环境与依赖版本。
3. **硬件与扩缩容耦合**：Web 前端和深度学习模型在规模化后的内存与算力需求完全不同，绑在同一台机器上无法分别按需扩缩容。

当然，我们也可以单独再起一台常驻服务器专门跑模型（GPU 推理场景需要做队列、缓存等高级优化时常这么做），但**同时养两台 24/7 常驻机器成本直接翻倍，且很难实现水平自动扩缩容**——很快就需要引入 **Kubernetes**、托管版 **Elastic Kubernetes Service（EKS）** 或 **Terraform** 等基础设施自动化工具。

![Wrapping a model into a model service：Model-in-Server 的三大耦合痛点](slides/slide_29_15m50s_wrapping_model_service.webp)

### 7.2 最省心的 Model-as-a-Service 方案：无服务器云函数（AWS Lambda）

如果还没有庞大的基础设施团队，**最简单又能轻松自动扩缩容的“模型即服务（Model-as-a-Service / Model Service Architecture）”方案，就是使用各大云厂商提供的无服务器云函数（Serverless Cloud Functions）**。与 24/7 常驻、需要维护大量状态与用户会话的传统服务器不同，**无服务器函数只在有请求到达时才按需运行**。

在 AWS 上，对应的服务是 **AWS Lambda**。Lab 07 新增了 `api_serverless/api.py`，完整展示了部署在 AWS Lambda 中的推理服务代码：

```python
"""AWS Lambda function serving text_recognizer predictions."""
import json

from PIL import ImageStat

from text_recognizer.paragraph_text_recognizer import ParagraphTextRecognizer
import text_recognizer.util as util

model = ParagraphTextRecognizer()


def handler(event, _context):
    """Provide main prediction API."""
    print("INFO loading image")
    image = _load_image(event)
    if image is None:
        return {"statusCode": 400, "message": "neither image_url nor image found in event"}
    print("INFO image loaded")
    print("INFO starting inference")
    pred = model.predict(image)
    print("INFO inference complete")
    image_stat = ImageStat.Stat(image)
    print("METRIC image_mean_intensity {}".format(image_stat.mean[0]))
    print("METRIC image_area {}".format(image.size[0] * image.size[1]))
    print("METRIC pred_length {}".format(len(pred)))
    print("INFO pred {}".format(pred))
    return {"pred": str(pred)}
```

代码中的关键设计细节：

- **模块级初始化模型**：`model = ParagraphTextRecognizer()` 写在 `handler` 外面，这样 Lambda 实例在热启动复用期间不必每次请求都重新加载 416 MB 的 TorchScript 模型。
- **JSON 事件解析与返回**：云函数通过 JSON blob（`event`）通信，`_load_image(event)` 负责从 `event`（或 `event.get("body")`）中同时支持提取 `image_url` 或 base64 编码的 `image`；若两者都没有则返回 `statusCode: 400`；推理完成后把预测字符串包装成 `{"pred": str(pred)}`，**AWS Lambda 会自动将其封装为标准的 HTTP 响应**供 `curl` 或浏览器解析。
- **结构化日志与指标埋点**：通过 `print` 输出带 `INFO` / `METRIC` 前缀的日志（如图像平均亮度 `image_mean_intensity`、图像面积 `image_area`、预测文本长度 `pred_length` 和预测内容 `pred`），**AWS CloudWatch 会自动收集这些标准输出日志**，为下一集的线上监控与调试打好基础。

![Colab Help 面板展示 api_serverless/api.py 的 AWS Lambda handler 源码](slides/slide_30_17m35s_aws_lambda_code.webp)

### 7.3 用 Python `requests` 调用 AWS Lambda Function URL

配置自己的 AWS Lambda 需要 AWS 账号、权限配置且可能产生费用，因此本 lab 直接提供了已经部署在 FSDL AWS 账号上的现成端点。讲者特别提到 **2022 年的一个实用新特性：以前调用 AWS Lambda 必须通过 AWS 专属工具/API Gateway，而现在每个 Lambda 都可以直接开启 Function URL，像普通 Web 服务一样直接发 HTTP 请求，无需任何 AWS 专用 SDK**。

此外，相比在命令行手工拼接 `curl`，在正式 Python 应用中应使用更符合人体工程学、代码质量更高的 **`requests`** 库（单元耗时 **12s**）：

```python
import json

from IPython.display import Image
import requests  # the preferred library for writing HTTP requests in Python

lambda_url = "https://3akxma777p53w57mmdika3sflu0fvazm.lambda-url.us-west-1.on.aws/"
image_url = "https://fsdl-public-assets.s3-us-west-2.amazonaws.com/paragraphs/a01-077.png"

headers = {"Content-Type": "application/json"}
payload = json.dumps({"image_url": image_url})

response = requests.post(  # we POST the image to the URL, expecting a prediction as a response
    lambda_url, data=payload, headers=headers)
pred = response.json()["pred"]  # the response is also json

print(pred)
Image(url=image_url, width=512)
```

![用 Python requests 库直接向 AWS Lambda Function URL 发送推理请求](slides/slide_31_19m00s_talking_to_model_service.webp)

几秒后（单元实际耗时 12s），云端 Lambda 返回了与本地完全一致的手写段落识别结果，并在下方渲染出远程 S3 图像：

![AWS Lambda 云函数返回完整手写段落预测文本并展示原图](slides/slide_32_19m38s_lambda_response_output.webp)

### 7.4 “前本地、后无服务器”：无缝切换前端的推理后端

把模型抽离成独立服务后，**最大的红利在于前端 Web 服务器与后端模型服务不再需要运行在同一台机器、同一套硬件上，两者可以完全独立开发与演进**。例如我们可以继续在 Colab 或个人电脑上运行 Gradio 界面，但把真正的模型计算全部交给 AWS Lambda。

在 `app_gradio` 中，这通过 **`app.PredictorBackend`** 类实现：不传 `url` 时它封装本地的 `ParagraphTextRecognizer`；一旦传入 `url=lambda_url`（单元 `[27]`），它就会自动改用 `_predict_from_endpoint` 方法通过 HTTP 把图像发往云端：

```python
serverless_backend = app.PredictorBackend(url=lambda_url)
serverless_backend._predict_from_endpoint??
```

![Local in the front, serverless in the back：通过 PredictorBackend(url=lambda_url) 解耦前后端](slides/slide_33_19m55s_local_front_serverless_back.webp)

查看 `_predict_from_endpoint` 源码可以看到，它执行的逻辑与上面测试 Lambda 的代码几乎完全一致——把 PIL 图像做 base64 编码，以 `"image"` 为键 POST 给 `self.url`，再从返回的 JSON 中取出 `"pred"`：

```python
def _predict_from_endpoint(self, image):
    """Send an image to an endpoint that accepts JSON and return the predicted text.

    The endpoint should expect a base64 representation of the image, encoded as a string,
    under the key "image". It should return the predicted text under the key "pred".
    """
    encoded_image = util.encode_b64_image(image)

    headers = {"Content-type": "application/json"}
    payload = json.dumps({"image": "data:image/png;base64," + encoded_image})

    response = requests.post(self.url, data=payload, headers=headers)
    pred = response.json()["pred"]

    return pred
```

![Colab Help 面板展示 serverless_backend._predict_from_endpoint 完整源码](slides/slide_34_20m33s_predict_from_endpoint_code.webp)

接着只需要把 `serverless_backend.run` 传给同一个 `app.make_frontend` 并启动（耗时 **7s**，输出新链接 `https://11486.gradio.app`）：

```python
frontend_serverless_backend = app.make_frontend(serverless_backend.run)

frontend_serverless_backend.launch(share=True)
```

**Gradio 前端完全不关心推理到底在哪里执行、怎么执行**——它只知道自己调用了一个 Python 函数并等待字符串返回。对用户来说界面外观与交互毫无变化，但如果你查看本机资源占用，会发现本机已经不再运行任何神经网络推理。

![启动接入 AWS Lambda 后端的 Gradio 前端界面](slides/slide_35_20m48s_frontend_serverless_launch.webp)

---

## 8. 用 ngrok 为 Gradio 前端创建公网 HTTPS URL

**时间**：21:11–24:52

### 8.1 为什么不能长期依赖 Gradio 共享链接或 Hugging Face Spaces

现在我们已经有了一套前后端解耦、可独立扩缩容的“最低可行专业级（minimum viable reasonably professional）”ML 应用架构，但还差临门一脚：

1. **URL 受控于 Gradio 且只有 72 小时有效期**：一旦走出最小 demo 阶段，我们希望拥有自己的品牌域名，而不是每 3 天重启一次前端、重新发一遍链接。
2. **关于 Hugging Face Spaces 的权衡**：Gradio 的警告建议把公开 demo 免费永久托管到 **Hugging Face Spaces**（免去自己维护前端服务器）。但 notebook 明确指出了两大局限：
   - **必须把 Hugging Face Hub 当作 Git 仓库**（与 GitHub 并存或替代 GitHub），这对绝大多数工程组织而言是不可接受的（non-starter）。
   - **demo 被嵌入在 Hugging Face 页面框架内**，限制了你对产品 UX 与外观的完全掌控。

因此更好的做法是：**继续在自己的基础设施上运行前端服务器，并独立为其提供公网 URL**。

![Serving a gradio app with ngrok：Gradio 72 小时限制与 Hugging Face Spaces 优缺点分析](slides/slide_36_21m45s_serving_ngrok_intro.webp)

### 8.2 从本地回环地址（`127.0.0.1`）到加密公网访问（HTTPS）

其实 Gradio 已经帮我们完成了**一半的工作**：它在启动时已经在本地监听了一个端口和 IP 地址。查看 `frontend_serverless_backend.local_url` 得到：

```python
frontend_serverless_backend.local_url
# 输出: 'http://127.0.0.1:7861/'
```

其中 **`127.0.0.1`**（或 `localhost`）是特殊的回环地址，**永远指向“当前正在运行这段代码的这台机器本身”**。我们在同一台机器上直接用 `curl` 发一个不带请求体的测试 POST（单元 `[31]`）：

```bash
!curl -X POST {frontend_serverless_backend.local_url}api/predict
```

立刻收到服务返回的 JSON 校验错误：`{"detail":[{"loc":["body"],"msg":"field required","type":"value_error.missing"}]}`，证明本地服务正常响应；但在**另一台机器上运行完全相同的命令一定会报错**。

因此我们的核心目标很清晰：**把仅限本机访问的 IP 和端口暴露到全球公网**。自己从零配置这件事相当棘手，**其中最麻烦但也最关键的一点是配置加密通信 HTTPS（而不是明文 HTTP）**。

为避开自建 TLS 证书与反向代理的繁琐细节，这里再次使用数据标注实验（Lab 06 Label Studio）中用过的 **`ngrok`**：

- **免费版（Free tier）** 已经提供**公网 URL + HTTPS 安全加密通信**。
- **最大缺点**：每次重启服务（如故障恢复或版本更新）后**公网 URL 都会随机变化**；目前实际上几乎没有靠谱的免费静态公网域名方案。要获得**固定的品牌静态 URL**，需要向云厂商或 ngrok 等服务付费购买。

![查看 local_url（http://127.0.0.1:7861/）、本地 curl 验证及 HTTPS 与 ngrok 介绍](slides/slide_37_22m40s_local_url_and_https.webp)

### 8.3 用 `ngrok` 建立隧道，以及脱离 notebook 的命令行运行方式

登录配置好 `ngrok` 后，在 notebook 中只需两行代码把隧道连到本地端口并开启 TLS（`bind_tls=True`）：

```python
TEXT_RECOGNIZER_PORT = frontend_serverless_backend.server_port

https_tunnel = ngrok.connect(TEXT_RECOGNIZER_PORT, bind_tls=True)
print(https_tunnel)
# 输出: NgrokTunnel: "https://667277f2920b.ngrok.io" -> "http://localhost:7861"
```

生成的 `https://667277f2920b.ngrok.io` 正是开场 sneak preview 中看到的那个公网地址，可以在手机或任何设备上直接访问。

讲者最后特别强调：**在 Jupyter notebook 里跑上述一切只是为了方便把代码、文字讲解和可视化结合在一起教学；真正运行 Web 服务时，在 Jupyter notebook 里跑 Web 服务器是非常疯狂的做法（kind of crazy），正确方式是在命令行里运行**。notebook 给出了脱离 notebook、分两个终端窗口启动前后端服务的命令示例：

- 终端 1（设置好 `TEXT_RECOGNIZER_PORT` 和 `LAMBDA_URL` 环境变量后启动前端；注：屏幕原文写作 `--model_port`，实际脚本 `app.py --help` 对应的参数名为 `--port`）：
  ```bash
  python app_gradio/app.py --model_url $LAMBDA_URL --model_port $TEXT_RECOGNIZER_PORT
  ```
- 终端 2（启动 ngrok 隧道）：
  ```bash
  ngrok $TEXT_RECOGNIZER_PORT https
  ```

![用 pyngrok 将本地 7861 端口映射到 https://667277f2920b.ngrok.io，以及脱离 notebook 的 CLI 启动命令](slides/slide_38_24m20s_ngrok_connect_and_cli.webp)

---

## 9. 在云服务器部署与编写 Dockerfile 容器化

**时间**：24:52–30:06

### 9.1 为什么需要专用云服务器与容器化

除了不能在 Jupyter notebook 里跑线上服务，我们**也不应该把服务跑在个人开发机上，更绝不能跑在几小时或一两天就会自动关机的 Colab 上**——两者都远达不到线上服务的可用性 SLA（“a few nines short of an uptime SLA”）。

最简单的做法是在云厂商租一台**专用云服务器（dedicated server）**，在 AWS 中对应的就是 **Elastic Compute Cloud（EC2）**。如果手动把本 lab 的过程复制到一台新的 EC2 机器上，需要依次执行：

1. `git clone` 拉取代码仓库；
2. `pip install` 安装 `requirements/prod.txt` 生产依赖；
3. 运行 `training/stage_model.py --fetch` 拉取编译好的模型（如果模型跑在本地服务器）；
4. 运行 `app_gradio/app.py` 和 `ngrok` 启动 Web 界面与公网映射。

**起步阶段手工配置一台服务器花不了多久，完全可以接受；但一旦开始应对线上宕机恢复，或者团队人数增多，你就必须把环境搭建、依赖版本、启动命令与参数全部自动化、标准化——最正确的工程实践就是容器化（Docker Container）。**

![Launching a server on a cloud instance：从 Colab/本机迁移到 EC2 与容器化的必要性](slides/slide_39_25m30s_launching_cloud_instance.webp)

### 9.2 逐行解析 `app_gradio/Dockerfile`

Colab 环境内无法构建镜像或运行 Docker 容器，因此本 lab 不现场运行，而是用 `!cat app_gradio/Dockerfile` 逐行讲解容器镜像是如何定义的。Dockerfile 使用一种领域特定语言（DSL），每行由简单动词指令（如 `FROM`、`RUN`、`COPY`、`WORKDIR`、`ENV`、`ENTRYPOINT`）构成：

```dockerfile
# The "buster" flavor of the official docker Python image is based on Debian and includes common packages.
# Keep any dependencies and versions in this file aligned with the environment.yml and Makefile
FROM python:3.7-buster

# Create the working directory
#   set -x prints commands and set -e causes us to stop on errors
RUN set -ex && mkdir /repo
WORKDIR /repo

# Install Python dependencies
COPY requirements/prod.txt ./requirements.txt
RUN pip install --upgrade pip==21.1.3
RUN pip install -r requirements.txt
ENV PYTHONPATH ".:"

# Copy only the relevant directories
#   note that we use a .dockerignore file to avoid copying logs etc.
COPY text_recognizer/ ./text_recognizer
COPY app_gradio/ ./app_gradio
COPY ./.aws/config ./.aws/config

# Use docker run -it --rm -p$PORT:11717 to run the web server and listen on host $PORT
#   add --help top see help for the Python script
ENTRYPOINT ["python3", "app_gradio/app.py", "--port", "11717"]
```

![app_gradio/Dockerfile 完整源码与镜像仓库（Docker Hub / AWS ECR）说明](slides/slide_40_27m15s_dockerfile_full.webp)

讲者逐段拆解了这份 Dockerfile 中的核心知识点：

1. **基础镜像（`FROM python:3.7-buster`）**：指定起点镜像。它至少决定了底层操作系统（这里是 Debian Buster）以及预装的运行环境（这里是 Python 3.7；若做 GPU 推理，基础镜像通常还会包含 CUDA 驱动等组件）。注释还提醒保持这里的依赖和版本与 `environment.yml`、`Makefile` 一致。
2. **创建工作目录（`RUN set -ex && mkdir /repo` + `WORKDIR /repo`）**：`set -x` 打印执行的命令，`set -e` 遇到错误立即中止，然后切换工作目录到 `/repo`。
3. **先安装 Python 依赖（`COPY requirements/prod.txt` + `RUN pip install`）**：
   - **关键优化技巧——利用 Docker 分层缓存（layer caching）**：Dockerfile 的每一行都是一个独立缓存的镜像层（layer）；如果中间某一行发生变动，重建容器时不需要从头开始，而是**从变动那一层往下重新构建**。
   - 因此**一定要把最重、最耗时、变化最慢的操作（如安装依赖和环境）放在 Dockerfile 尽可能靠前（底层）的位置**，把频繁改动的业务代码放在后面。
4. **只复制生产必需的目录，并配合 `.dockerignore`**：
   - 只拷贝了 `text_recognizer/`、`app_gradio/` 和 `./.aws/config`，**刻意没有拷贝 `training/` 训练代码**，因为生产环境不需要训练代码。
   - 像使用 `.gitignore` 一样使用 **`.dockerignore`**，避免把日志文件等无关大文件打进镜像。
5. **定义入口点并写清用法注释（`ENTRYPOINT`）**：
   - `ENTRYPOINT ["python3", "app_gradio/app.py", "--port", "11717"]` 固定容器内服务端口为 **`11717`**。
   - **好习惯**：在 Dockerfile 里用注释直接写清楚如何调用 `docker run`（`docker run -it --rm -p$PORT:11717`）。
   - **透传额外参数**：调用 `docker run` 时在末尾附加的任何参数都会自动传递给这个 Python 脚本——例如追加 `--help`，容器就会直接打印 `app.py` 的命令行帮助信息。
6. **推送到镜像仓库与一键部署**：
   - 用 `docker build` 构建好镜像后，可推送到**容器镜像仓库（Container Registry）**——公共项目可用类似“Docker 版 GitHub”的 **Docker Hub**，需要更严格访问控制时则可用云厂商内置的私有镜像仓库，如 AWS 的 **Elastic Container Registry（ECR）**。
   - 之后在任何目标服务器上部署，只需 **`docker pull` + `docker run`**，彻底告别手动配环境、依赖冲突和零散配置项的烦恼。

---

## 10. 全片回顾与下一集预告

**时间**：30:06–31:02

讲者用四句话总结了整条 **ML 应用部署的标准工作流**：

1. **模型编译与可移植化**：把训练好的 PyTorch 模型编译为 **TorchScript**，摆脱庞大的训练代码与环境依赖，让模型可以在不同地方轻松运行。
2. **快速构建交互界面**：用 **Gradio** 给 TorchScript 模型包上一层图形化 UI，方便团队与用户交互试用（同时免费获得 REST API）。
3. **前后端解耦为模型服务**：把图形界面与模型推理拆分开来（Model-as-a-Service，本集用 AWS Lambda），让两者能够独立开发、独立扩缩容。
4. **公网暴露与容器化部署**：结合 ngrok / 云服务器与 Docker 镜像，形成可复用、可维护的生产 Web 服务。

**下一集预告（Lab 08，本系列最后一节实验课）**：我们将学习如何对**已经部署上线的模型进行监控（monitor）与调试（debug）**，真正把整个全栈深度学习闭环（close the loop）跑通，利用线上真实数据持续反哺模型迭代。

---

## 11. 工程经验

1. **用模型血缘（Lineage）连接生产与训练**：不要把编译后的模型二进制当成“孤儿文件”手动拷贝上线。通过 `stage_model.py` 把 `model`（训练 checkpoint）→ staging run → `prod-ready`（TorchScript 二进制）全部记录在 W&B Artifacts 中，团队扩大后能用程序一键追溯线上任何版本对应的训练指标与代码。
2. **推理代码要极简且协议无关**：生产推理类（如 `ParagraphTextRecognizer`）应只依赖 `torch.jit.load` 和极少量前后处理，将字符表等元数据随 TorchScript 模型一起保存；输入读取用 `smart_open` 统一兼容本地路径、URL 和对象存储 URI；同时保持“可 import + 可 CLI 运行”的双重设计。
3. **给最关键的端到端路径写低成本冒烟测试**：数据+训练+编译+上传+拉取整条流水线必须有自动化冒烟测试（用真实数据类与模型类，但把维度和 batch 数缩到极小，如 `tf_dim=4`、`limit_*_batches=1`）；失败时保留远端现场以便排查，成功时自动清理远端测试 artifact 避免存储膨胀。Web UI 则只测“能否本地无阻塞拉起 + GET 200 + POST `api/predict` 无 error 且有 data”，避免在快速迭代期过度投资脆弱的浏览器端测试。
4. **推理部署默认从 CPU 起步，先测再上 GPU**：在线推理请求独立到达，默认 batch size = 1 时 GPU 利用率可能从 >90% 暴跌至 ~38%，CPU 调度开销（43%）反超 GPU 计算本身。除非实测 CPU 推理确实无法满足延迟或吞吐目标，否则不要急着引入复杂的 GPU 服务基础设施。
5. **把 UI 当作早期调试器，而不只是最终展示壳**：用 Gradio 几十分钟内就能做出支持手机访问、拖拽上传和局部裁剪的 UI，让你和利益相关者尽早按真实使用方式发现模型在长尾真实输入上的缺陷。
6. **尽早把推理抽象成可插拔的 Backend 接口**：像 `PredictorBackend` 那样把“本地直接调用”和“HTTP 调用远程 Lambda”封装在同一个 `run` 接口后面，前端代码一行不用改就能从 Model-in-Server 平滑迁移到 Model-as-a-Service；同时在 Serverless handler 外部加载模型以利用实例热复用，并用规范前缀（`INFO` / `METRIC`）打点输出，方便云日志平台直接提取监控指标。
7. **远离“在 Notebook 里跑线上服务”和“免费静态公网域名幻想”**：notebook 只用于教学与原型；正式服务必须在专用云服务器（如 EC2）通过命令行或容器运行。免费 ngrok 适合快速验证和临时分享（自带 HTTPS），但每次重启 URL 会变；需要品牌固定域名时应直接使用云厂商或付费隧道服务。
8. **写好 Dockerfile 的四条实战原则**：① 把耗时最长、变化最慢的依赖安装放在靠前层，最大化利用分层缓存；② 只 `COPY` 生产必需目录（绝不打入训练代码），并用 `.dockerignore` 排除日志与缓存；③ 锁定基础镜像与 `pip` 版本并与 `environment.yml` / `Makefile` 对齐；④ 在 `ENTRYPOINT` 上方用注释写清标准 `docker run` 命令，并利用参数透传支持 `--help`。

---

## 12. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或说明 |
| --- | --- | --- |
| 视频时长 | **31:02**（**1862** 秒），1920×1080，30 fps | — |
| 课程与播放列表序号 | notebook 标题 **Lab 07: Deployment**，`lab_idx = 7` | 播放列表从上往下第 **13** 集；YouTube 标题 **Lab 07: Web Deployment (FSDL 2022)** |
| 拉取的编译后模型 | `cfrye59/fsdl-text-recognizer-2021-training/paragraph-text-recognizer:v8`；`wandb` 终端打印 **416.00MB**；W&B 界面 Size 显示 **436.2... MB**（二进制 MiB 与十进制 MB 换算一致），1 个文件 | Aliases 为 `ci-test`、`latest`、`v8`；Created By `glad-glitter-429`（run ID `2aaexmgd`） |
| 上游训练 checkpoint | `model-1vrnrd8p:v41`（alias `best`、`v41`），Consumer count **8**，Size **168.1... MB** | Created By `training-run-2022-06-02-lambda-8xV100` |
| 训练时长与轮数 | W&B 曲线横轴约 **515 分钟**（约 8.6 小时），**1000+ epochs** | 口播泛称 “10-hour long experiments” |
| 本地推理耗时 | notebook 单元 `[11]`（`ptr.predict`）**17s**；CLI 单元 **16s**；`curl` 调用 Gradio API 单元 **16s**（JSON `duration` 为 **15.01778507232666** 秒）；调用 AWS Lambda 单元 **12s** | 均在无 GPU 环境下执行 |
| 冒烟测试参数 | `--tf_dim 4 --tf_fc_dim 2 --tf_layers 2 --tf_nhead 2 --batch_size 2 --lr 0.0001 --limit_train_batches 1 --limit_val_batches 1 --limit_test_batches 1 --num_sanity_val_steps 0 --num_workers 1` | 本地项目 `fsdl-testing-2022`，CI 项目 `fsdl-testing-2022-ci` |
| Profiler（Batch Size 16） | Run `denim-spaceship-16`（`67j1qxws`），GTX 1070 Max-Q（7.93 GB），Average Step Time **2,380,961 us**；**GPU Utilization 91.71%**，Est. SM Efficiency **91.5%**，Est. Achieved Occupancy **56.81%**；Kernel **91.71%**（图 `91.7%`），CPU Exec **4.75%**，Other **2.83%**，Memcpy **0.71%** | 口播 “above 90%” |
| Profiler（Batch Size 1） | Run `cool-violet-13`（`1vj48h6j`），Tesla P100-PCIE-16GB（15.9 GB），Average Step Time **391,304 us**；**GPU Utilization 38.47%**，Est. SM Efficiency **32.19%**，Est. Achieved Occupancy **36.57%**；Kernel **38.47%**（图 `38.5%`），**CPU Exec 43.01%**（图 `43%`），**Other 17.98%**（图 `18%`），Memcpy **0.5%**，Memset **0.03%** | 口播 “only 38%” |
| Gradio 默认端口与共享时长 | `app_gradio/app.py` 默认 `--port` **11700**；Dockerfile `ENTRYPOINT` 固定端口 **11717**；notebook 中第二次启动的本地端口为 **7861**（`http://127.0.0.1:7861/`）；Gradio 共享链接有效期 **72 hours** | 屏幕上出现过三个 Gradio 共享 URL：`18067.gradio.app`、`22736.gradio.app`（演示页）和 `11486.gradio.app`（serverless 后端） |
| notebook 命令行示例笔误 | Slide 38 的 markdown 文本写了 `--model_port $TEXT_RECOGNIZER_PORT` | Slide 21 的 `app.py --help` 实际参数名为 `--port`；Dockerfile 注释也有一处拼写笔误 `add --help top see help`（应为 `to see`） |
| 专名听写校正 | **Gradio**、**TorchScript**、**W&B**、**Colab**、**JSON**、**ngrok**、**`paragraph_text_recognizer`** | 语音转写中偶见 “radio”“Coab”“Jason”“NGROC”“ngrok.RIO” 等同音词，正文全部按屏幕校正 |

---

## 13. 本集关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=2j6rG-4zS6w |
| 课程播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| Lab 07 Colab | https://fsdl.me/lab07-colab |
| 实验代码仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |
| W&B 暂存模型 Artifact（v8） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/artifacts/prod-ready/paragraph-text-recognizer/v8 |
| W&B 模型暂存 Run（`glad-glitter-429`） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2021-training/runs/2aaexmgd |
| W&B 报告：Trace Comparison (Batch Size 16 vs 1) | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-labs-lab05_training/reports/Trace-Comparison-Batch-Size-16-vs-1--VmlldzoyNTg2MTU4 |
| TensorBoard Profiler（Batch Size 16） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-training/runs/67j1qxws/tensorboard?workspace=user-cfrye59 |
| TensorBoard Profiler（Batch Size 1） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-labs-lab05_training/runs/1vj48h6j/tensorboard?workspace=user-cfrye59 |
| 示例手写段落图像（S3） | https://fsdl-public-assets.s3-us-west-2.amazonaws.com/paragraphs/a01-077.png |
| 演示用 AWS Lambda Function URL | https://3akxma777p53w57mmdika3sflu0fvazm.lambda-url.us-west-1.on.aws/ |
| Hugging Face Spaces | https://huggingface.co/spaces |

---

## 14. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:06 | 开场：从训练模型转向构建 ML 应用；Lab 07 学习目标；ngrok 公网版 Text Recognizer 成品预览 |
| 01:06–02:45 | 模型暂存 4 步流程；`stage_model.py --help` 与 `--fetch` 拉取 416.00 MB TorchScript 二进制模型 |
| 02:45–03:54 | 在 W&B 界面做两跳血缘追溯：`paragraph-text-recognizer:v8` → `glad-glitter-429` → `model-1vrnrd8p:v41` → `training-run-2022-06-02-lambda-8xV100` |
| 03:54–05:18 | `ParagraphTextRecognizer` 轻量级推理类源码（`torch.jit.load`）；notebook 与 CLI 运行推理；`smart_open` 多协议支持 |
| 05:18–06:00 | 端到端模型开发冒烟测试 `test_model_development.sh`：小模型训练、暂存、拉取与自动清理 |
| 06:00–08:58 | 为什么推理默认不用 GPU；TensorBoard PyTorch Profiler 实测对比 Batch Size 16（GPU 91.71%）与 Batch Size 1（GPU 38.47%，CPU Exec 43.01%） |
| 08:58–12:58 | 为什么尽早需要 UI；`app_gradio/app.py` 与 `make_frontend` 源码；启动 Gradio 与现场裁剪图片推理演示 |
| 12:58–15:34 | Gradio 自动生成的 `POST /api/predict` 文档；用 `base64` + `curl` 调用 API；`test_app.py` 前端冒烟测试 |
| 15:34–18:50 | Model-in-Server 的三大耦合痛点；转向 Model-as-a-Service 与无服务器云函数；`api_serverless/api.py` AWS Lambda handler 源码解析 |
| 18:50–21:11 | 用 Python `requests` 直连 AWS Lambda Function URL；通过 `PredictorBackend(url=lambda_url)` 实现前后端解耦 |
| 21:11–24:52 | Gradio 72 小时限制与 Hugging Face Spaces 权衡；`127.0.0.1:7861` 与 HTTPS；用 `ngrok` 暴露公网地址与脱离 notebook 的 CLI 启动方式 |
| 24:52–30:06 | 云服务器（EC2）与容器化；逐行解析 `app_gradio/Dockerfile`、分层缓存优化、`.dockerignore`、`ENTRYPOINT` 参数透传与 Docker Hub / AWS ECR |
| 30:06–31:02 | 全片四步工作流总结与最后一节实验课（Lab 08 线上监控与调试）预告 |
