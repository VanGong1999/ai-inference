# 第 5 讲：GPU系统调优

- **课程**：启悟微课程《GPU编程与性能优化》（沐曦）
- **讲次标题**：GPU系统调优（课程路线图同名；课堂演示文稿是 **GPU Programming with MXMACA Part 4**）
- **官方时长**：23:23
- **播放地址**：https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b/8fcbb7a6-3ce1-41e8-8efb-3662a1e104c9/video
- **开源讲义与示例**：第 1 讲课堂给出的公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju 。**本讲没有公开的 Part 4 PDF**，笔记只依据录屏画面与截图，不从 Part 1 / Part 2 的 PDF 补页。本场终端实际进入并演示的目录主要在 **`11_torch`**：先打开过 `01`（未见清楚运行），现场跑了 `02` 与 `21` 的均值滤波 / tracing，随后在 **`11_torch/100`** 跑 CNN 分类训练的 `main_v0.py` 以及 `main_v0`–`v3_profiling.py`。

## 阅读说明

本讲录像**全程没有可用字幕**（播放器文本轨道为空）。画面底部常有**烧录在视频里的白色叠字条**，下文按屏幕可见文字转写，**不把它当成 Video.js 字幕轨，也不补写、不转述口播**。能核对的内容只来自 PPT 正文、代码、终端输出、手写批注、粉色文档叠页，以及这些烧录叠字。个别小字或半句叠字在观课时标过「以屏幕为准」的，这里仍保持同一谨慎态度，并以截图为准。

录像是桌面录屏。浏览器中同时打开 JupyterLab / 终端（OpenHydra）与 PowerPoint「GPU Programming with MXMACA Part 4」。演示文稿为上下**双页视图**，计数是上页，故 **N/40** 同时露出第 N 与第 N+1 页。已保存的开场帧已经是 **1 / 40**、缩放 **59%**，全程未见 **/41** 的页码。终端常见已经执行过 `export PS1="\u@metax:\w\$ "`，提示符为 `root@metax:~/notebook/mxmaca/...$`。本场实际以 **1.0x** 观看。

录屏里至少能核对到**两次切换会话的剪辑**（不是拖动进度条）：

- 开场主机名可见为 `root@openhydra-deploy-yandezheng-7f946dc8c-bfzn1`，任务栏日期为 **2025/6/2**，PPT 缩放 **59%**，起始目录约 `~/notebook/mxmaca/doc`。
- 约 **7:06** 之后，同一 22/40 页上缩放变为 **54%**，主机变为 `...-z9rng`（终端地址栏端口后来可见 **31406**）。均值滤波 profiling 的 STAGE 时间戳仍是 **2025-06-02**。
- 约 **13:18–13:31** 再切到主机 `...-wcs78`，端口 **31199**，缩放 **55%**。此后 CNN 训练与 profiling 的终端日期是 **2025-06-03**，任务栏时钟一度约 **14:25** 前后。

官方进度走到 **23:23 / 23:23** 结束，播放按钮变为 Replay。结束时右侧演示文稿停在 **39/40**：上页「MXMACA流和并发执行」，下页 METAX「Thanks」。**40/40 从未成为顶部页码。** 终端仍在 `11_torch/100`。结束前还有「更多资源获取途径」二维码叠层。

约 **3:38–3:54**、**12:09–12:17**、**15:58–16:09** 以及 **23:00–23:12** 等处，官方播放器时间连续前进，但已保存帧之间页码或叠字有跳变，**不是把未出现的幻灯从别的讲义补回来**。下文只写清楚见到的页面，并把这些间隔标出来。

---

## 1. 开场：Part 4 标题与 WHAT IS MXMACA（约 0:00–0:31）

约 0:00，PPT **1 / 40**，缩放 **59%**。上页是封面：**GPU Programming with MXMACA**，副标题 **Part 4**，METAX 与蓝色 X 太空背景。下页标题 **WHAT IS MXMACA?**，三条：

- **MXMACA Architecture**
  - GPU 异构并行计算系统原理（小字以截图为准）
  - GPU 加速通用计算编程模型
- **MXMACA C++**
  - 编程接口基于行业标准接口进行扩展
  - 异构编程支持标准 C++ 并进行扩展
  - 简洁的 API 用于管理设备、内存等
- **学习MXMACA编程的前置条件**
  - 学过 C/C++；其它语言 Python, Fortran, Matlab, etc.
  - 对计算机系统有基本了解，理解 malloc/free 之类的概念

任务栏可见主机 `root@openhydra-deploy-yandezheng-7f946dc8c-bfzn1`，路径 `~/notebook/mxmaca/doc`。部分子弹小字在 59% 缩放下略糊，以截图为准。

![Part 4 封面与 WHAT IS MXMACA，计数已是 1 斜杠 40](../slides/05/05_0000_Part4_标题_WHAT_IS_MXMACA.webp)

约 0:07–0:22 仍在同一开场双页附近。约 0:14 左侧曾露出 demo 目录。约 0:22 叠字可见「异构计算系统级的」。

---

## 2. PyTorch 介绍、对比表、结构图与 C++ inline extension（约 0:31–2:43）

约 0:31，叠字「**我们先看一下PyTorch**」，PPT 前进到约 **5/40**。约 0:44 叠字「**两者各有优劣**」。约 1:00，PPT **6 / 40**，缩放仍是 **59%**。上页是 **PyTorch vs TensorFlow**，下页是 **PyTorch结构图**。烧录叠字为「**编程技巧和系统性能优化一些要点**」——这句话是叠在对比表和结构图上的提纲，已保存帧里没有另出一页单独罗列「编程技巧」条目。

上页左侧要点：

- PyTorch 更符合 Python的风格
- PyTorch 有更多可用模型
- PyTorch 更适合学生和研究
- PyTorch 的生态系统增长更快
- TensorFlow 拥有更好的部署基础设施
- TensorFlow 支持的编程语言不仅限于 Python

右侧对照表（按屏幕抄录，含原文用词，例如一处写成小写 pytorch、模型部署栏写成 Tensorflow）：

| 框架 | PyTorch | TensorFlow |
| --- | --- | --- |
| 计算机制 | 动态图：用户可以在模型运行时执行节点，也就是在运行过程中调节模型，更适合自定义，因此也使得 pytorch 在学术界更受欢迎 | 状态图：在模型运行前就被静态定义，在 2019 年 TensorFlow 2.0 也开始引入动态图的概念 |
| 模型部署 | 在 2020 年引入 TorchServe，功能上不如 Tensorflow | TensorFlow Serving 是其自带的模型部署工具，提供了更灵活性和高性能的部署方式 |
| 可视化 | PyTorch 在 1.2.0 版本开始引入 Tensorboard | Tensorboard 提供了帮助用户理解神经网络的可视化工具箱 |
| Debug | 更容易使用 Python 的标准 debugger 工具，如 pycharm | 较为复杂，需要学习 TensorFlow 的原生 debugger 工具 tfdbg |

下页 **PyTorch结构图**：顶层椭圆为 `torch`、`torch.autograd`、`torch.nn`、`torch.multiprocessing`、`torch.utils`，标注 Python library components，汇入绿色的 **Python API**（旁注 **Top-level API**）。中层是 **Mid-level Engine**：Autograd C++、ATen C++、JIT C++。底层 Low-level Library 在这一帧被叠字挡住一部分，可见 TH C、THC CUDA 一类字样。右上角有 AMD、AWS、Google Cloud 等云厂商 logo。小字以截图为准。

![6-40 PyTorch 对比表与结构图，叠字编程技巧和系统性能优化一些要点](../slides/05/05_0100_编程技巧和系统性能优化一些要点.webp)

约 1:11 起进入 **PyTorch C++ inline extension** 相关页。约 1:32 叠字「**底层库则是用C**」。约 1:41 叠字「**PyTorch打败TensorFlow的原因**」。幻灯说明：**Eager 模式提高了灵活性和可用性**（帮助 PyTorch 打败 TensorFlow）；算子增加使建模更容易，缺点是几年内激增到 **2,000 多个**算子。画面里对照了 Eager 图与 PyTorch 2.0 的 Trace and Compile / Cache / Compiled Graph。约 2:07 叠字提到「把一些性能瓶颈部分」；约 2:14「通过Cpp扩展加速」；约 2:34「**激增到2000多个**」。

![PyTorch 打败 TensorFlow 原因与 Eager 模式](../slides/05/05_0141_PyTorch打败TensorFlow的原因.webp)

![算子激增到 2000 多个](../slides/05/05_0234_激增到2000多个.webp)

---

## 3. PyTorch 性能优化与 2.0 的四项技术（约 2:43–3:54）

约 2:43–3:02，PPT 来到 **9 / 40**。上页标题 **PyTorch性能优化**：

- **PyTorch 1.x：算子融合是主要解决方法**。左侧示意图标题 Operator Fusion Simplified，对照融合前多次 Memory / Compute 往返，与融合后一次 Compute。
- **PyTorch 1.x → PyTorch 2.0**
  - PyTorch 2.0 在保留原有优势的同时，大力支持编译
  - `torch.compile` 为可选功能，只需一行代码即可运行编译
  - **PyTorch 1.x 代码无需与 2.0 迁移**（按屏幕用词）
- **PyTorch 2.0的4项重要技术：**
  - **TorchDynamo**
  - **AOTAutograd**
  - **PrimTorch**
  - **TorchInductor**

右侧还有 Graph acquisition / Graph lowering / Graph compilation 一类示意图，字较小，以截图为准。

下页标题 **PyTorch 2.0重要技术1 – Torch Dynamo**，左右对照：

- **Default Python Behavior**：`foo(...)` → PyFrameObject → PyCodeObject，以及 `PyEval_EvalFrameDefault()`。
- **TorchDynamo Behavior**：同样从 `foo(...)` / PyFrameObject 出发，增加 **Guards**、Patched PyFrameObject；对 PyCodeObject 做 dynamic bytecode analysis + transform，得到 Transformed PyCodeObject（non-torch bits）、**FX Graphs (torch bits)**、**User-defined Compiler**，再 **call** 到 **Compiled Function**，并标 **Cached**。

约 3:02 叠字「**项重要技术**」（前半被裁）。约 3:11 叠字「用于动态优化和即时编译」。约 3:20 的抓拍文件名里出现 PrimTorch，但清晰画面仍停在 **9/40** 这一页（四项技术列表里可以看到 PrimTorch 这一条），**没有单独截到 PrimTorch 的专页正文**。

![9-40 PyTorch性能优化与 Torch Dynamo，列出四项重要技术](../slides/05/05_0302_PyTorch2.0的四项重要技术.webp)

约 3:38，PPT **10 / 40**。上页是完整的 Torch Dynamo 对照图。下页是 **PyTorch 2.0重要技术2 – AOTAutograd**：

- 重写 PyTorch autograd engine，作为一个 **tracing autodiff**，用于生成超前的 backward trace。
- AOTAutograd 利用 PyTorch `torch_dispatch` 扩展机制来追踪 Autograd engine，使开发者得以「ahead-of-time」捕获反向传播 (**backwards pas**，按屏幕拼写)，从而使开发者得以使用 **TorchInductor** 加速 forwards 和 backwards pass。

叠字可见「细讲解」（「分别进行了详细讲解」一类，前半被裁）。

![10-40 Torch Dynamo 全图与 AOTAutograd，屏幕写作 backwards pas](../slides/05/05_0338_分别进行了详细讲解_AOTAutograd.webp)

约 **3:38–3:54**，官方时间连续前进，下一张清晰帧已经是 **14 / 40**「Training & Testing Neural Networks - in PyTorch」。也就是说，作为顶部页码的 11、12、13 页（按结构很可能是 PrimTorch、TorchInductor 的细部页）**没有单独截到完整页**。下文不根据文件名或其它讲义去补写这些未看清的页面。

---

## 4. 训练五个步骤与粉色文档叠页（约 3:54–5:52）

约 3:54，PPT **14 / 40**。叠字「**个关键步骤**」（对应「完成训练任务的5个关键步骤」）。上、下页标题都是 **Training & Testing Neural Networks - in PyTorch**。

上页：**Step 1. `torch.utils.data.Dataset` & `torch.utils.data.DataLoader`**。Load Data 分成 Training / Validation → Testing。右上角有 Dataset → DataLoader（batch、shuffle 等）再拼成 batch 的示意图，小字以截图为准。

下页：**Step 2. `torch.nn.Module`**。示例 Linear Layer（Fully-connected Layer），`nn.Linear(in_features, out_features)`，图中 Input Tensor 标 `* x 32`，经过 `nn.Linear(32, 64)` 得到 Output Tensor `* x 64`，并注明第一维可为任意 batch。左侧还有 Define Neural Network / Loss Function / Optimization Algorithm 指向 Training 的总流程图，这一帧大部分被叠字挡住。

![14-40 训练与测试神经网络，Step 1 Dataset 与 Step 2 Module](../slides/05/05_0354_完成训练任务的5个关键步骤.webp)

随后用**粉色文档叠页**讲解预处理、损失函数、优化器、学习率调度器。正文从画面可见处抄录；上沿若被裁掉单独标题，则以截图为准。

约 4:04，叠页讲**预处理（Preprocess）**，可见条目包括：归一化、均值化/中心化、数据增强、尺寸调整、裁剪、填充。

![粉色叠页：预处理](../slides/05/05_0404_预处理Preprocess叠页.webp)

约 4:25 仍是预处理叠页，背景已翻到损失函数 / Step 3 一带。约 4:40–4:50 出现「**Main Types of Neural Networks**」示意图，版权行可见 **Towards AI Co. - Pratik Shukla, Roberto Iriondo**，以及 `https://towardsai.net/neural-networks-topologies`、`pub@towardsai.net`。叠字「**神经网络模型**」，随后「**时序预测可能使RNN等**」。

![Main Types of Neural Networks 图，叠字神经网络模型](../slides/05/05_0440_神经网络模型_Main_Types.webp)

![叠字：时序预测可能使RNN等](../slides/05/05_0450_时序预测可能使RNN等.webp)

约 5:01–5:11，粉色叠页讲**损失函数（Loss）**用途，可见：评估性能、指导参数更新、选择优化方向、防止过拟合和欠拟合、支持多任务学习。背景页还出现 MSELoss / CrossEntropyLoss 以及训练流程。约 5:23，粉色叠页讲**优化器（Optimizer）**，可见：**SGD、动量、AdaGrad、RMSProp、Adam、AdaDelta**。

![粉色叠页：优化器](../slides/05/05_0523_优化器Optimizer叠页.webp)

约 5:31，PPT 已翻到「**第11章: Torch Part#1 C++ inline extension**」的章标题页，但画面上仍叠着学习率内容。约 5:52，粉色叠页讲**学习率调度器**，可见：**StepLR、ExponentialLR、ReduceLROnPlateau、CosineAnnealingLR、CyclicLR、OneCycleLR**。

![粉色叠页：学习率调度器](../slides/05/05_0552_学习率调度器叠页.webp)

训练五步在后续总流程图里还会再次出现：**Step 3** 损失（MSELoss / CrossEntropyLoss）、**Optimization Algorithm**、**Step 5 Entire Procedure**（train / eval / test 代码框）。幻灯页脚曾见到约 printed 18 一类页码，以截图为准。

---

## 5. 第11章 Part#1：MXMACA PyTorch Overview 与 Adaption（约 5:31–7:06）

约 6:02，PPT **19 / 40**。上页是章标题页：**第11章: Torch**，副标题 **Part#1 C++ inline extension**。下页是 **MXMACA PyTorch Overview**（该页脚附近曾见到 printed 20 一类数字）：

- **High-level**：`torch`、`torch.nn`、`torch.autograd`、`torch.compile`
- 经 **pybind** 进入
- **Mid-level**：Autograd C++、ATEN C++、memory allocator、Dynamo+Inductor
- 再往下的 Low-level 在下一帧完整露出

![19-40 第11章 Part1 与 MXMACA PyTorch Overview 上半](../slides/05/05_0602_MXMACA_PyTorch_Overview.webp)

约 6:21，PPT **20 / 40**。上页 Overview 补全 **Low-level**：`maca kernels`、`pytorch origin kernels`（按屏幕拼写 origin）、`mcTriton`。下页标题是 **MXMACA PyTorch Adaption**——屏幕如此拼写，下文保持 **Adaption**，不改成 Adaptation。叠字「也支持我们GPU程序员」。栈图自上而下：

- **Application**
- 紫色栈：`c10`（allocator、device context manager）、`aten`（tensor、operator / kernel）、`torch`（autograd 一带被叠字挡住一部分、distributed）
- 底部多个 **MetaX GPU** 框，对应 runtime / compiler / libraries 一层（被裁或被叠字挡住的小字以截图为准）

左侧栈名在这一帧看起来像 **MACAMACA PyTorch**（不是清晰的 MXMACA PyTorch），以截图为准，不改正文。

![20-40 Overview 的 Low-level 与 MXMACA PyTorch Adaption](../slides/05/05_0621_也支持我们GPU程序员_Adaption.webp)

约 6:34 叠字「这是MXMACA适配PyTorch的架构框图」。约 6:46–6:55，PPT **21–22 / 40** 一带进入 Demo / Practice：下载 Demo 并进入 `"11_torch"`；Configure environment variables；Run python program（举例子目录 `"01"`）；Copy output to /tmp；sftp 下载查看 `sample_gpu.png`；`sample.jpg --Mean filter--> sample_gpu.png`。约 6:46 叠字提到「PyTorch的Cpp inline extension技术」；约 6:55「一些计算密集型任务」。

约 **7:06**，画面仍在 **22 / 40**，但缩放从 **59%** 变成 **54%**，会话切到后面的 `-z9rng` 主机。叠字「**进入11_torch 01目录**」。这次剪辑在已保存帧里**没有**把总页数从 41 改成 40——开场就已经是 /40。

![7:06 剪辑后仍是 22-40，进入 11_torch 的 01 目录](../slides/05/05_0706_进入11_torch_01目录.webp)


---

## 6. 现场演示：`11_torch` 的 01、02 与 21（约 7:06–12:17）

左侧文件树可见 `11_torch` 下大致有：`01`、`02`、`03`、`04`、`05`、`11`、`12`、`21`、`31`、`32`、`100`、`common`、`README.md`。

### 6.1 打开 `01`：源码可见，本场没有清楚运行

约 7:19，打开 `01/main.py`。代码使用 `torch.utils.cpp_extension.load_inline`，可见 `with_cuda=True`、`extra_cuda_cflags=["-O2"]`，并用 `Path("mean_filter_kernel.maca")` 读取内核源文件；**同一文件里的注释仍写成 `mean_filter_kernel.cu`**。约 7:31–7:40 打开 `mean_filter_kernel.maca`，可见：

```text
__global__ void image_mean_filter_radius_3_kernel
```

这是 3×3 均值滤波，边缘像素保留。7:40 之后到 7:57 有一段抓拍间隔，内核后半段以及可能存在的包装函数**没有完整滚完并单独截到**，不臆造未出现的代码。

**本场没有清楚看到对 `01` 目录执行 `python main.py`。** 随后改以 **`02`** 作为现场例子。

![01 目录 main.py，注释写 cu、实际加载 maca 文件](../slides/05/05_0719_这里面写的几行代码_main_py.webp)

![mean_filter_kernel.maca 中的 3x3 均值滤波核](../slides/05/05_0740_mean_filter_kernel_maca代码.webp)

### 6.2 以 `02` 为例：配置环境变量并运行均值滤波

约 8:07，PPT **23 / 40**，上页进入 **MXMACA PyTorch – Performance Profiling** 一类标题，下页是练习页。叠字「通过滤波算法」。约 8:17 提到 sample 图片文件位置。约 8:28 叠字「**我们以02这个子目录为例**」。

约 8:39–8:50，终端配置环境变量（`02` 与后来的 `100` 会再次出现，折行以截图为准）：

```bash
export MACA_PATH=/opt/maca/
export LD_LIBRARY_PATH=${MACA_PATH}/lib:${MACA_PATH}/mxgpu_llvm/lib:${LD_LIBRARY_PATH}
export CUDA_PATH=/opt/maca/tools/cu-bridge/
export CUDA_HOME=/opt/maca/tools/cu-bridge/
export CUCC_PATH=/opt/maca/tools/cu-bridge/
export PATH=${CUCC_PATH}/tools:${CUCC_PATH}/bin:${PATH}
```

![配置 MACA 与 CUDA 相关环境变量](../slides/05/05_0850_配置MACA与CUDA环境变量.webp)

约 9:00 `ls` 可见 `main.py`。约 9:19，在 **`02`** 下现场执行 `python main.py`，终端输出（按屏幕）：

- Input image: `torch.Size([3, 1080, 1920])` `torch.uint8`
- Output 同行尺寸同样是 3×1080×1920、`torch.uint8`
- 写出 `sample_gpu.png`

![02 目录现场运行 python main.py，写出 sample_gpu.png](../slides/05/05_0919_python_main_输出sample_gpu.webp)

### 6.3 `21`：`torch.profiler` 表与 tracing

约 9:41–9:53 转到 `11_torch/21`。约 10:06，PPT **24 / 40**，叠字「进行Profiling添加的也很简单」。打开的 `main.py` 里有 `torch.profiler`，`trace_handler` 打印：

```python
prof.key_averages().table(sort_by=self.cuda_time_total, row_limit=-1)
```

按屏幕，这里写的是 **`sort_by=self.cuda_time_total`**，不是带引号的 `'cuda_time_total'`。并调用 `export_chrome_trace("Torch_trace_" + str(prof.step_num) + ".json")`。

约 10:27–10:41，现场跑出 profiler 表（折行列以截图为准）。页脚可见：

- **Self CPU time total 59.848ms**
- **Self CUDA time total 3.028ms**

`image_mean_filter_radius_3_kernel` 一行可见：**CUDA total 1.748ms**、**avg 349.600us**、**5 calls**、**Self CUDA 57.77%**。STAGE 时间戳为 **2025-06-02 19:21:22.780**（这是 `-z9rng` 会话，日期是 6 月 2 日，不是后面 CNN 训练的 6 月 3 日）。随后生成 `Torch_trace_5.json` / `Torch_trace_10.json` 一类文件。

![21 目录 profiler 表，CUDA time avg 与均值滤波核](../slides/05/05_1041_CUDA_time_avg排名靠前.webp)

约 10:50–11:09，准备把 trace 下载下来，用浏览器 tracing 打开。叠字先提到 **chrome://tracing**；实际主窗口随后是 **edge://tracing**。约 11:16 载入刚下载的 trace。约 11:22–11:34 叠字讲解时间线操作：「键盘上打游戏常用的」；「**AD进行左移右移**」；「**WS进行放大缩小**」。

约 11:42，选中 `image_mean_filter_radius_3_kernel`。时间线上 stream 0 可见该 kernel 与 `vectorized_elementwise` / `void at::native::vec...` 交替出现。选中该 kernel 时，属性面板可见 **Start 67.271 ms**、**Wall Duration 0.359 ms**，device 0、stream 0。叠字「**观察他的详细执行情况**」挡住了寄存器 / 共享内存等若干项，这些被挡住的数字不以「已核实」写出。约 11:49–11:55 叠字「以及它的一些」「资源占用」。

![edge tracing 时间线，叠字观察他的详细执行情况](../slides/05/05_1142_观察他的详细执行情况.webp)

约 12:09 叠字「Torch inline extension的profiling」。约 **12:09–12:17** 又是一段连续播放但未单独截到过渡页的窗口。12:17 清晰帧已经是 **27 / 40**。按双页视图，26 页很可能已经作为 25 页的下半出现过，但不能把未截到的顶部 26/40 当成已经精读的专页，也不补写未出现的正文。

---

## 7. 第11章 Part#2：`100/` 中的 CNN 训练（约 12:17–15:06）

约 12:17，PPT **27 / 40**，缩放 **54%**。上页章标题：**第11章: Torch**，副标题 **Part#2 AI训练和训练性能优化**。下页是 **PyTorch Training Neural Networks** 总流程：Define Neural Network、Loss Function、Optimization Algorithm 指向红色 Training，再与 Validation、Testing 并列；Load Data 在上方。标注 **Step 5 Entire Procedure**，并带 train / eval / test 代码框。叠字可见「化的一个部分」。主机仍是 `-z9rng`。

![27-40 第11章 Part2 章标题与训练总流程](../slides/05/05_1217_第11章Part2_AI训练和训练性能优化.webp)

约 12:24–12:37 关掉上一窗口、再开新 Terminal，目录回到 `11_torch`。约 12:44 叠字「完成一个PyTorch训练的神经网络」。约 12:52 打开 `main_v0.py`。约 13:00，PPT **28 / 40**，下页标题「**创建一个常见的 CNN 分类模型训练代码**」，叠字同样是这句话。左侧 `11_torch/100` 可见：`data/`、`logs/`、`main_v0.py`、`main_v0_memviz.py`、`main_v0_profiling.py`、以及 `main_v1_profiling.py`、`main_v2_profiling.py`、`main_v3_profiling.py` 等（带 nvtx 的副本在树里也曾出现）。工作区名可见 **MXMACA-COURSES-ZJU**；仓库链接在后续幻灯里写作 gitee 上的 `Inkstoneydz/mxmaca-courses-zju`（有的路径也曾见到 `tristoney/mxmaca-courses-dlx` 一类写法，以各帧截图为准）。

`main_v0.py` 可见 `ClassificationModel`（`Conv2d` / `ReLU` / `MaxPool2d`），CIFAR-10、CrossEntropyLoss、Adam、`device` 为 cuda。这一帧里模型构造大致如下（缩进和被裁行以截图为准）：

```python
import torch, torchvision, time
# Classification Model - Simple CNN
class ClassificationModel(torch.nn.Module):
    def __init__(self, img_size, hidden_channels=128, num_hidden_layers=3, num_classes=10):
        super().__init__()
        # Conv params
        self.stride = 1
        self.kernel_size = 3
        self.pool_size = 2
        self.num_classes = num_classes
        self.in_layer = torch.nn.Conv2d(in_channels=3, out_channels=hidden_channels,
            kernel_size=self.kernel_size, padding='same')
        # padding=same means input size = output size, and max pool by 2
        self.img_size_after_conv = int(img_size/self.pool_size)
        # Build hidden layers
        hidden = []
        for i in range(num_hidden_layers):
            hidden.append(torch.nn.Conv2d(in_channels=hidden_channels,
                out_channels=hidden_channels,
                kernel_size=self.kernel_size, padding='same'))
            hidden.append(torch.nn.ReLU())
            hidden.append(torch.nn.MaxPool2d(2))
```

后面 DataLoader 在不同副本里的 `batch_size` 不完全一样：有的视图曾见到 `batch_size=32`；后面 `main_v0_profiling.py` 与 v1 差分里清晰见到 **`batch_size=16`**，profiling 副本里还可见 `img_size=320`。各以对应截图为准，不把它们合成一个「唯一正确」的超参。

![100 目录 main_v0.py 与常见的 CNN 分类模型训练代码页](../slides/05/05_1300_常见的CNN分类模型训练代码.webp)

约 13:09 叠字「为了训练的时间最短」。约 13:18「MXMACA实验平台一起动手实践一下」。约 **13:31**，画面已切到主机 **`-wcs78`**，缩放 **55%**，`cd` 进入 `100`。约 13:39 提到 torch 的 README。约 13:54–14:11 讲训练数据集：公共数据集目录 **`/dataset-public/`** 下可见 `cifar-10-batches-py`、`coco` 等；`/100/data/` 里也有 `cifar-10-batches-py`。叠字「**我们试验平台的数据集在**」（「试验」按屏幕，不改成「实验」）。

![叠字：我们试验平台的数据集在](../slides/05/05_1403_我们试验平台的数据集在.webp)

![dataset-public 下的 cifar-10 数据](../slides/05/05_1411_dataset_public_cifar10.webp)

约 14:26 叠字「然后就是启动训练」。约 14:36 执行 `python main_v0.py`，Device cuda，日期 **2025-06-03**。完整训练起止与损失如下（**按终端放大后的数字抄录，保留全部小数**）：

```text
Loss of epoch 1: 1.5115436412017467
Loss of epoch 2: 1.1557716994200162
Loss of epoch 3: 0.9786417789170929
Loss of epoch 4: 0.8556298162795303
Loss of epoch 5: 0.7529318986492742
Training starts at  2025-06-03 14:27:23
Training ends at  2025-06-03 14:28:19
Training time is 55868.414640426636ms
```

约 14:54 叠字「可以看到该训练过程正常完成」。右侧幻灯「运行训练代码」页里嵌的是另一次示例日志：提示符写作 `(base) root@vf1-pod0:~/mxmaca-courses-zju/demo/11_torch/100#`，日期是 **2024-12-13**，示例 Training time 行约为 **69770.65901620483ms**（小字末位以截图为准）。那是幻灯里的预印输出，**不是本场终端的 55868.414640426636ms**。

![现场 main_v0.py 五个 epoch 训练完成](../slides/05/05_1454_可以看到该训练过程正常完成.webp)

---

## 8. `main_v0_profiling.py` 与 v0 时间线（约 15:06–16:52）

约 15:06，PPT **31 / 40**。上页仍是「运行训练代码」及上述 2024-12-13 示例日志。下页「**记录训练性能数据 – 代码和参数说明**」：

- 修改 `main_v0.py` 的 main 函数，加入 profiling 部分，进行性能数据采集。
- 修改方法在 chapter 9 的课程互动练习过（按屏幕）。
- 修改后的代码位置指向 gitee 上 `.../demo/11_torch/100/main_v0_profiling.py`。
- **Profiling参数** 条目前半可见 `activities`（记录哪些设备的性能数据，如 ProfilerActivity.CPU、ProfilerActivity.CUDA）、`schedule`（通过定义 wait、warmup、active、repeat 控制采集时机）等。约 15:21 叠字「给出了各个profiling参数的讲解」，后半条目被叠字挡住，以截图为准。

![31-40 运行训练代码示例日志与 profiling 参数说明](../slides/05/05_1506_main_v0_profiling_py.webp)

![叠字：给出了各个profiling参数的讲解](../slides/05/05_1521_给出了各个profiling参数的讲解.webp)

约 15:29 叠字「训练性能数据采集」。现场执行 `python main_v0_profiling.py`：

```text
train profiling starts at  2025-06-03 14:29:31
...
[W CPUAllocator.cpp:235] Memory block of unknown size was allocated before the profiling started...
...
train profiling ends at  2025-06-03 14:29:38
train profiling time is 7170.163436694946ms
```

STAGE 行可见 Warm Up / Collection / Post Processing，并写出 `logs/classification/v0.json`。约 15:47 叠字对应「main_v0_profiling运行完成」。

约 **15:58–16:09** 又是一段连续播放、过渡页未单独截到的窗口（按结构，32/40 可能在此作为顶部页码被翻过）。约 16:09 打开 chrome://tracing；约 16:21 实际是 **edge://tracing**，准备 Load `v0.json`。

约 16:31，标签为 **v0.json**。选中 **ProfilerStep#2**，左侧面板：

- Start：**0.315 ms**
- Wall Duration：**699.504 ms**
- Self Time：**0.001 ms**

叠字先是「**主要的时间是在这个**」，稍后对比时又写出「**它是699.9毫秒**」。面板精确值与叠字约数并存，**不把它们调成同一个数**。时间线上主 Python 线程（pid 可见 1090）有大量 `torchvision` transform、`aten::copy` / `aten::clone`；另有线程 1235。GPU stream 0 上可见卷积、ReLU、max pool 等色块。

![v0.json 时间线，ProfilerStep2 面板 699.504 ms](../slides/05/05_1631_主要的时间是在这个_v0时间线.webp)

约 16:43，PPT 来到 **34 / 40** 一带「**AI训练性能优化示例 (1/3)**」。约 16:52 叠字「就是在优化Data Loader」。


---

## 9. AI 训练性能示例：v1 `num_workers`、v2 `pin_memory`、v3 `non_blocking`（约 16:43–22:16）

示例代码链接在幻灯里依次指向同一仓库的 `demo/11_torch/100/main_v1_profiling.py`、`main_v2_profiling.py`、`main_v3_profiling.py`。

### 9.1 v1：增加 `num_workers=2`

约 17:01 用 VS Code 打开 `main_v0_profiling.py`，约 17:12 对照 `main_v1_profiling.py`。差分里 DataLoader 一行由：

```python
ds, batch_size=16, shuffle=True)
```

改为：

```python
ds, batch_size=16, shuffle=True, num_workers=2)
```

也就是相对 v0 **增加 `num_workers=2`**。此时 PPT 仍在 **34 / 40**，「AI训练性能优化示例 (1/3)」。Python 解释器状态栏可见 3.8.10 64-bit。终端里仍保留着刚才 v0 profiling 的 **7170.163436694946ms**。

![v1 相对 v0 增加 num_workers=2 的差分](../slides/05/05_1712_v1_num_workers差分.webp)

随后执行 `python main_v1_profiling.py`：

```text
train profiling starts at  2025-06-03 14:34:51
...
Completed Stage: Warm Up / Collection / Post Processing   # 时间戳均为 14:34:56
train profiling ends at  2025-06-03 14:34:56
train profiling time is 4974.73669052124ms
```

约 17:38 叠字「这里又生成了新的json文件」。约 17:53 再用 tracing 打开。约 18:06，标签为 **v1.json**。时间线上除主线程 1264 外，还能看到 **1524、1530** 等 worker 线程（`multiprocessing`、`queue`、`pin_memory` 相关色块在后一版更明显）。选中 **ProfilerStep#2**：

- Start：**0.409 ms**
- Wall Duration：**230.772 ms**
- Self Time：**1.838 ms**

叠字：「**我们看到这个ProfilerStep#2**」。约 18:18 画面回到 v0 时间线做对比，面板仍是 **699.504 ms**，叠字「**它是699.9毫秒**」。

![v1.json 时间线，ProfilerStep2 面板 230.772 ms](../slides/05/05_1806_v1_ProfilerStep2时间线.webp)

![对比时回到 v0，叠字它是 699.9 毫秒](../slides/05/05_1818_它是699.9毫秒_v0对比.webp)

### 9.2 v2：再增加 `pin_memory=True`

约 18:35 打开 `main_v2_profiling.py`。约 18:57，VS Code 差分由：

```python
..., shuffle=True, num_workers=2)
```

改为：

```python
..., shuffle=True, num_workers=2, pin_memory=True)
```

也就是相对 v1 **再增加 `pin_memory=True`**。叠字「**只是我们增加了一个新的**」。此时 PPT **35 / 40**：上页示例 (1/3)，下页示例 (2/3)。

![v2 相对 v1 增加 pin_memory=True](../slides/05/05_1857_v2增加pin_memory.webp)

执行 `python main_v2_profiling.py`：

```text
train profiling starts at  2025-06-03 14:37:35
Warm Up 时间戳 14:37:39；Collection / Post Processing 为 14:37:40
train profiling ends at  2025-06-03 14:37:40
train profiling time is 4675.509214401245ms
```

约 19:24 叠字「v2的性能采集数据我们也生成了」。约 19:35 终端里可以同时看到 v1 的 **4974.73669052124ms** 与 v2 的 **4675.509214401245ms**。

![终端同时可见 v1 4974.73669052124ms 与 v2 4675.509214401245ms](../slides/05/05_1935_v2耗时4675ms.webp)

约 20:00，标签为 **v2.json**。选中 **ProfilerStep#2**：

- Start：**0.326 ms**
- Wall Duration：**253.458 ms**
- Self Time：**0.069 ms**

叠字：「**ProfilerStep#2的执行时间是253.45毫秒**」。面板精确值与叠字约数再次不完全相同，并存记录。时间线上 worker 线程里可以读到 `pin_memory` 相关跨度。

![v2.json 时间线，面板 Wall Duration 253.458 ms，叠字 253.45 毫秒](../slides/05/05_2000_v2_ProfilerStep2_253ms.webp)

约 20:13，叠字变成「**258.7毫秒有了进一步的提升**」，但这一帧清晰可见的 tracing 标签仍是 **v1.json**，面板仍是 **230.772 ms**（Start 0.409 ms）。**258.7 这一叠字与当时面板数字对不上**，只转写，不调合，也不把它当成 v2 或 v3 的 ProfilerStep 时长。

![叠字 258.7 毫秒，当时标签仍是 v1.json、面板 230.772 ms](../slides/05/05_2013_258.7毫秒有了进一步的提升.webp)

约 20:24，PPT **36 / 40**。上页仍是「AI训练性能优化示例 (2/3)」，下页是「**锁页内存与数据交互**」：

- **锁页内存(Pinned memory)**
  - faster Host-to-Device copies（小字以截图为准）
  - memcopies asynchronous with GPU
  - memcopies asynchronous with CPU
- **使用方式**：可见 `mcMallocHost` / `posix_memalign` / 以及类似 cudaHostAlloc 的 API 写法，具体符号以截图为准
- **原理：禁止CPU页交换**
- 示意图对照 **Pageable Memory** 经 Page-Locked Memory（temporary）再到 Device **Global Memory (HBM)** 的 Pageable Data Transfer，与直接从 **Page-Locked Memory** 到 HBM 的 Pinned Data Transfer

![36-40 锁页内存与数据交互，以及示例 2 斜杠 3](../slides/05/05_2024_pinned_memory_锁页内存.webp)

### 9.3 v3：`.to(device, non_blocking=True)`

约 20:35，叠字看起来像「**00子目录下**」（按上下文很可能是被切掉一横的「100子目录下」，但屏幕可见就是「00」，按画面抄录）。随后打开 v3 示例。约 20:56，PPT **37 / 40**：上页「锁页内存与数据交互」，下页「AI训练性能优化示例 (3/3)」。VS Code 对照 `main_v2_profiling.py` 与 `main_v3_profiling.py` 的 `train()`：

```python
# v2
x = data[0].to(device)
y = data[1].to(device)

# v3
x = data[0].to(device, non_blocking=True)
y = data[1].to(device, non_blocking=True)
```

也就是相对 v2，在拷到设备时加上 **`non_blocking=True`**。

![v3 在 to device 时增加 non_blocking=True；PPT 示例 3 斜杠 3](../slides/05/05_2056_v3增加non_blocking.webp)

约 21:06 叠字「启用non_blocking配置」。约 21:17 执行 `python main_v3_profiling.py`：

```text
train profiling starts at  2025-06-03 14:40:38
Warm Up / Collection / Post Processing 与 ends 均为 14:40:42
train profiling ends at  2025-06-03 14:40:42
train profiling time is 4935.737609863281ms
```

在这段很短的 profiling 窗口里，**v3 的墙钟时间 4935.737609863281ms 仍略高于 v2 的 4675.509214401245ms**（也略低于 v1 的 4974.73669052124ms）。按屏幕记录，不“修正”，也不在这里解释原因。截图文件名里曾把该行写作 4955ms，与像素放大后的 **4935** 不符，以终端画面为准。

约 21:31 叠字「v3版本的profiling json也生成了」。约 21:41 准备再用 tracing 打开 v3。约 21:53，Downloads 对话框（日期 **2025/6/3**）里可见本次文件大致为：

| 文件 | 修改时间 | 大小 |
| --- | --- | --- |
| v0 | 14:32 | 1,706 KB |
| v1 | 14:35 | 551 KB |
| v2 | 14:38 | 689 KB |
| v3 | 14:41 | 689 KB |

对话框里还留着 6 月 2 日的 `Torch_trace_...`（19:22）以及更早一批 v0/v1/v2 副本。文件名过滤框是 `v3`，指针停在当天的 v3 上。背景 tracing 页是空的，有 “Nothing selected. Top stuff.” 以及 “Try the new Perfetto UI!”。

![Downloads 中选中当天的 v3.json](../slides/05/05_2153_选择v3_json打开.webp)

约 22:16，终端里可以一次看清 v0–v3 四次 profiling 的墙钟时间（v0 完整训练的 55868… 行若已滚出窗口，以 14:54 那帧为准）：

| 版本 | 关键改动 | 现场 train profiling time（按屏幕原样） | 起止（2025-06-03） |
| --- | --- | --- | --- |
| v0 | 基线 | **7170.163436694946ms** | 14:29:31–14:29:38 |
| v1 | `num_workers=2` | **4974.73669052124ms** | 14:34:51–14:34:56 |
| v2 | 再加 `pin_memory=True` | **4675.509214401245ms** | 14:37:35–14:37:40 |
| v3 | 再加 `non_blocking=True` | **4935.737609863281ms** | 14:40:38–14:40:42 |

选出 `v3.json` 之后，已保存的下一张仍能看清时间线标签的画面，显示的仍是 **v2.json** 标签。**本场没有截到一张明确标注为 v3 时间线、并给出 v3 ProfilerStep 毫秒数的画面**，因此不臆造该时长。

![终端一次可见 v0 至 v3 的 profiling 墙钟时间，v3 为 4935.737609863281ms](../slides/05/05_2216_v3耗时4955ms.webp)

---

## 10. MXMACA 流与并发执行、Thanks，以及课程资源（约 22:28–23:23）

约 22:28，PPT **38 / 40**，缩放 **55%**。上页是「AI训练性能优化示例 (3/3)」，链接指向 `main_v3_profiling.py`。下页标题 **MXMACA流和并发执行**。叠字曾见「通过多个流」一类（若半句被裁，以截图为准）。

- **Concurrency (并发)：流和并发执行**。图中 Stream 1 / 2 / 3 分别画出 C-B-A、R-Q-P、Z-Y-X 的并行箭头，并注明「多个硬件工作单元」。
- **Motivation (动机)：使用MXMACA流并行提速**
  - **串行执行**：Memory Copy (H2D) → Kernel → Memory Copy (D2H)
  - **并行执行**：多组 H2D / Kernel / D2H 在时间上交错；标注「所有任务都完成（总体性能提升）」
- **本节课程重点：**
  - 内存拷贝和核函数计算并发执行（**Overlap of Copy and Compute**）
  - 目的：通过内存拷贝与计算的重叠，隐藏 PCIe 传输延迟
- 右侧示意图：CPU 与 GPU 运算之间标 PCIe Gen4 x16、约 64GB/s；下面是系统内存（System Memory）与设备内存（Device Memory）。更小的带宽标注以截图为准。

![38-40 示例 3 斜杠 3 与 MXMACA流和并发执行](../slides/05/05_2228_MXMACA流和并发执行.webp)

约 22:35，PPT **39 / 40**：上页就是「MXMACA流和并发执行」，下页是 METAX 太空背景的 **Thanks**。此后直到结束，**40/40 从未变成顶部计数**。

![39-40 流与并发页加上 Thanks，40 斜杠 40 从未居顶](../slides/05/05_2235_Thanks结尾页_39of40.webp)

约 22:42 叠字：「**我们的教学视频已经完整的覆盖了**」。约 22:48：「**系列课程的全部内容**」。约 22:55：「**同学们在学习理论知识的同时**」。约 23:00–23:12 后半句可能被切，未单独截到完整句，不补写。

![39-40 与叠字：教学视频已经完整的覆盖了](../slides/05/05_2242_教学视频已经完整的覆盖了.webp)

约 23:12–23:23，画面叠上结束资源页：

- 标题 **更多资源获取途径**
- 副标题 **欢迎加入沐曦开源生态共创未来！**
- 两个二维码，左为 **企业微信公众号**，右为 **沐曦开发者社区**

后台仍是 39/40 + Thanks，终端仍停在 `11_torch/100`，并看得见 v3 的 **4935.737609863281ms**。官方时间走到 **23:23 / 23:23**，播放按钮变为 **Replay**。本场未再按播放，也未点 Replay。

![官方结束 23:23，更多资源获取途径二维码叠层](../slides/05/05_2323_结束_更多资源获取途径.webp)

---

## 数字核对与口播勘误

本讲没有字幕，因此也没有逐字口播稿。烧录叠字视为画面上的讲解提纲。已经核对过的不一致如下。

1. **没有公开的 Part 4 PDF**，不能用 Part 1 / Part 2 的讲义补页，也不能把未看清的页面写成已讲授内容。
2. **开场总页数就是 40，不是 41。** 0:00 已保存帧为 **1 / 40**、缩放 59%。约 7:06 的剪辑确实把主机从 `-bfzn1` 切到 `-z9rng`、缩放 59%→54%、端口后来可见 31406，但已保存帧里**没有**出现过 /41，也没有「41 改成 40」的页码变化。观课记录里「开场约 41 页、早期 1/41 计数滞后」与屏幕不符，以截图为准。约 13:18–13:31 再切到 `-wcs78` / 端口 31199 / 缩放 55%，CNN 训练日期为 **2025-06-03**；`21` 目录 profiling 的 STAGE 仍是 **2025-06-02**。
3. **双页视图与可能的快翻：**
   - **3:38–3:54**：从 10/40（Torch Dynamo + AOTAutograd）直接到 14/40 训练步骤。作为顶部页码的 11–13 页（结构上很可能是 PrimTorch / TorchInductor 细部）没有单独截到完整页，**不补写**。3:20 文件名虽含 PrimTorch，清晰画面仍停在 9/40 的四项技术列表。
   - **12:09–12:17**：下一清晰帧是 27/40。26 页可能已经作为 25 页下半出现，但不能把未截到的顶部 26/40 写成已精读。
   - **15:58–16:09**：可能翻过 32/40 作为顶部页码，未单独截到，不臆造该页正文。
   - **23:00–23:12**：「同学们在学习理论知识的同时」后半句可能被切。
   另有约 0:31–0:45、3:11–3:31、7:40–7:57 等抓拍间隔，官方时间连续前进，不是拖动进度条；间隔内若有短叠字或未滚完的代码，不以臆造补全。
4. **现场计时以终端截图为准**，观课记录和部分截图文件名有误，一律改从放大后的屏幕：

   | 项目 | 屏幕可见结果 | 观课记录或文件名曾写作 |
   | --- | --- | --- |
   | v0 完整训练 | 损失见上文五轮；**55868.414640426636ms**（14:27:23–14:28:19） | 训练时间曾写成 55668.41…；损失数字也有出入 |
   | 幻灯示例 `main_v0.py` 日志 | 日期 **2024-12-13**，Training time 约 **69770.65901620483ms** | 曾约写成 69579 ms；这不是本场终端输出 |
   | v0 profiling | **7170.163436694946ms**（14:29:31–14:29:38） | 7170.16343690446ms 等 |
   | v1 profiling | **4974.73669052124ms**（14:34:51–14:34:56） | 4974.736685012146ms 等 |
   | v2 profiling | **4675.509214401245ms**（14:37:35–14:37:40） | 4675.5090214401245ms 等 |
   | v3 profiling | **4935.737609863281ms**（14:40:38–14:40:42） | 曾写成 4955.737500963211ms；文件名也误作 4955ms |

   在本场这段很短的 profiling 窗口里，v3 **高于** v2（4935.73… vs 4675.50…），按屏幕记录，不改正、不解释。
5. **叠字约数与 tracing 面板精确值并存，不调合：**

   | 场景 | 面板可见 | 叠字 |
   | --- | --- | --- |
   | v0 ProfilerStep#2 | Start 0.315 ms，Wall Duration **699.504 ms**，Self 0.001 ms | 「它是**699.9**毫秒」 |
   | v1 ProfilerStep#2 | Start 0.409 ms，Wall Duration **230.772 ms**，Self 1.838 ms | 「我们看到这个ProfilerStep#2」 |
   | v2 ProfilerStep#2 | Start 0.326 ms，Wall Duration **253.458 ms**，Self 0.069 ms | 「**253.45**毫秒」 |
   | 约 20:13 | 当时标签仍是 **v1.json**，面板仍是 **230.772 ms** | 「**258.7**毫秒有了进一步的提升」 |

   选出 `v3.json` 之后，已保存的清晰时间线仍显示 **v2.json** 标签。**没有可用的 v3 ProfilerStep 时长，不臆造。**
6. **只打开、本场没有清楚运行的：** `11_torch/01` 打开过 `main.py` 与 `mean_filter_kernel.maca`，但没有清楚看到 `python main.py`。7:40 后内核后半段未完整截到，不补包装函数。`21` 的 tracing 里，寄存器 / 共享内存等项被叠字「观察他的详细执行情况」挡住，不以未看清的数字写成已核实结果。
7. **排版与用词（按屏幕，不改正文）：** 标题 **MXMACA PyTorch Adaption**（不是 Adaptation）；Adaption 页左侧栈名看起来像 **MACAMACA PyTorch**；AOTAutograd 写成 **backwards pas**；`pytorch origin kernels`；`sort_by=self.cuda_time_total`；`01/main.py` 注释写 `mean_filter_kernel.cu`，实际加载 `mean_filter_kernel.maca`；叠字「观察**他的**详细执行情况」；「我们**试验**平台的数据集在」；约 20:35「**00**子目录下」；对比表里一处小写 pytorch、一处 Tensorflow。幻灯示例日志与本场终端不是同一次运行，日期分别是 2024-12-13 与 2025-06-03。
8. 实际打开 tracing 时，叠字先提 **chrome://tracing**，主窗口随后是 **edge://tracing**。下载对话框里当天 JSON 大约为 v0 1,706 KB、v1 551 KB、v2 / v3 各 689 KB，时间约 14:32 / 14:35 / 14:38 / 14:41（2025/6/3）。

### 本讲终端亲眼跑到的例子

| 目录 / 脚本 | 关键点 | 亲眼见到的运行结果 |
| --- | --- | --- |
| `11_torch/02` | `python main.py` 均值滤波 | 输入/输出 `torch.Size([3, 1080, 1920])` `torch.uint8`，写出 `sample_gpu.png` |
| `11_torch/21` | `torch.profiler` + chrome/edge tracing | Self CPU **59.848ms**，Self CUDA **3.028ms**；`image_mean_filter_radius_3_kernel` CUDA total **1.748ms**、avg **349.600us**、5 calls、Self CUDA **57.77%**；kernel 属性 Start **67.271 ms**、Wall Duration **0.359 ms** |
| `11_torch/100/main_v0.py` | 五轮 CNN 分类训练 | 损失见上；**55868.414640426636ms** |
| `main_v0_profiling.py` | 基线 profiling，写出 v0.json | **7170.163436694946ms**；ProfilerStep#2 面板 **699.504 ms** |
| `main_v1_profiling.py` | `num_workers=2` | **4974.73669052124ms**；ProfilerStep#2 面板 **230.772 ms** |
| `main_v2_profiling.py` | 再加 `pin_memory=True` | **4675.509214401245ms**；ProfilerStep#2 面板 **253.458 ms** |
| `main_v3_profiling.py` | 再加 `non_blocking=True` | **4935.737609863281ms**；**没有**保存到 v3 ProfilerStep 时长 |

本场只在编辑器里见到、**没有在终端清楚运行**的是 `11_torch/01`。

---

## 工程经验

以下只收本讲屏幕或上述对比里已经直接出现的要点，不另加发挥。

- 本讲把系统侧的 PyTorch 使用和训练数据管线放到前台：先用 C++ inline extension 把计算密集部分放到 GPU 上（现场是 3×3 均值滤波），再用 `torch.profiler` 和 chrome / edge tracing 看 CPU / CUDA 时间线，最后在同一个 CNN 分类训练脚本上比较 DataLoader 与拷贝方式。
- PyTorch 2.0 的幻灯把 **TorchDynamo、AOTAutograd、PrimTorch、TorchInductor** 列为四项重要技术，并强调 `torch.compile` 是可选、一行即可，1.x 代码不必为了 2.0 做迁移。本场把 Torch Dynamo 与 AOTAutograd 的页面讲清楚了；PrimTorch / TorchInductor 的细部页没有单独截到，不能当成已经展开的内容。
- MXMACA 适配 PyTorch 的栈在幻灯里写成 **MXMACA PyTorch Adaption**：Application → c10 / aten / torch → MetaX GPU。Overview 则把 High-level 的 `torch` / `torch.nn` / `torch.autograd` / `torch.compile` 经 pybind 连到 Autograd C++、ATEN、memory allocator、Dynamo+Inductor，再落到 `maca kernels`、`pytorch origin kernels` 和 `mcTriton`。
- 试验平台上要先配 `MACA_PATH`、`LD_LIBRARY_PATH`，并把 `CUDA_PATH` / `CUDA_HOME` / `CUCC_PATH` 指到 `/opt/maca/tools/cu-bridge/`。公开数据集在 `/dataset-public/`（本场用 CIFAR-10），`100/data/` 下也有一份。
- `load_inline` 可以带 `with_cuda=True` 直接编译 `.maca` 源文件。现场 `01` 的注释仍写 `.cu`，实际路径是 `.maca`，看文件名比看注释可靠。profiler 代码里出现的是 `sort_by=self.cuda_time_total`，与常见文档里带引号的 `'cuda_time_total'` 写法不同，以源码为准。
- 均值滤波这个小例子里，kernel 的 CUDA 时间只占 Self CUDA 的一部分（1.748ms / 3.028ms，Self CUDA 57.77%），时间线上它和 `vectorized_elementwise` 交替出现。看 tracing 时可以用 A/D 左右移、W/S 缩放。
- 训练性能示例的三条改动都在数据侧，而不是改模型本身：v1 给 DataLoader 加 **`num_workers=2`**，v2 再加 **`pin_memory=True`**，v3 在 `.to(device, non_blocking=True)`。本场短窗口里的墙钟时间是 v0 **7170.16…ms** → v1 **4974.73…ms** → v2 **4675.50…ms**，v3 为 **4935.73…ms**，**略慢于 v2**。ProfilerStep#2 面板则是 v0 **699.504 ms**、v1 **230.772 ms**、v2 **253.458 ms**；叠字另有 699.9 / 253.45 / 258.7 这些约数，其中 258.7 出现时画面还停在 v1 时间线。同一轮对比不要混用墙钟、面板和叠字三个来源，也不要在没有 v3 时间线截图时给 v3 补一个 ProfilerStep 数字。
- 锁页内存页把 **Pinned memory** 的原理写成禁止 CPU 页交换，并画出 pageable 拷贝要经过临时的 page-locked 缓冲、pinned 拷贝则直接到设备 HBM。这与 v2 的 `pin_memory=True`、v3 的 `non_blocking=True` 是同一条线索。
- 最后一页强调用 **MXMACA 流**做并发：重点是内存拷贝和核函数计算重叠（Overlap of Copy and Compute），目的是隐藏 PCIe 传输延迟。串行是 H2D → Kernel → D2H；并行则是多组拷贝与计算在时间上交错。
- 写作业或复现时，公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju ，本讲动手目录是 `demo/11_torch`（现场用到 `02`、`21`、`100`）。计时以自己机器上的终端为准；幻灯里 2024-12-13 那次约 69770 ms 的示例日志不是本场结果。更多资料在结束叠页的「企业微信公众号」与「沐曦开发者社区」二维码。

