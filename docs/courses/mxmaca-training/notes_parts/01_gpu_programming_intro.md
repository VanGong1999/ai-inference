# 第 1 讲：GPU编程入门

- **课程**：启悟微课程《GPU编程与性能优化》（沐曦）
- **讲次标题**：GPU编程入门（课程路线图作「基于MXMACA的GPU编程入门」）
- **官方时长**：24:09
- **播放地址**：https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b/20768be8-b2f0-4b14-a135-8c775a5bc5b3/video
- **开源讲义与示例**：https://gitee.com/Inkstoneydz/mxmaca-courses-zju（课堂在标题页高亮给出的公开仓库；本讲对应 `doc/GPU_Programming_with_MXMACA_Part_1.pdf`，动手目录是 `demo/00_hello` 与 `demo/01_thread`）

## 阅读说明

本讲录像**全程没有可用字幕**。下面只依据屏幕上实际出现的 PPT 正文、示例代码、终端输出，以及讲师写在画面上的手写批注来整理，**不补写、不转述口播**。个别手写或小字在观课时尚标过「以屏幕为准」的，这里仍保持同一谨慎态度，并以截图为准。

录像是桌面录屏。左侧是 OpenHydra 上的 JupyterLab 与终端（地址栏可见 `140.207.205.69:31809`，工作目录在 `~/notebook/mxmaca/demo` 一带，提示符主机名形如 `root@openhydra-deploy-yandezheng-…`），右侧是 PowerPoint「GPU_Programming_with_M…」，缩放约 **60%**，经常上下同时露出相邻两页。任务栏日期可见 `2025/3/24`。

官方进度走到 **24:09 / 24:09** 结束，播放按钮变为 Replay。结束时演示文稿约 **22/44**，停在第 1 章的 `blockIdx` / `gridDim` 页，**并没有把 44 页讲完**。终场前一两秒，Jupyter 已切到 `/demo/02_memory` 预览，那只是界面切换，**不是第 2 讲，本讲也没有展开 memory 实验**。

---

## 1. 开场：开源仓库、平台与课堂（约 0:00–1:13）

约 0:03，标题幻灯 **「GPU Programming with MXMACA」**。屏幕用绿色大字给出 Gitee 仓库地址：

`https://gitee.com/Inkstoneydz/mxmaca-courses-zju`

仓库页打开的是 `doc` 目录，可见四册公开 PDF：`GPU_Programming_with_MXMACA_Part_1.pdf` 至 `Part_4.pdf`。手写批注：

> 本教学视频以开源项目 mxmaca-courses-zju

![标题页与 Gitee 仓库地址](../slides/01/01_0003_title_gitee.webp)

约 0:20，手写补充完整句：

> 该开源项目属于沐曦与浙江大学陈文智教授联合开设《高级计算机系统结构》这门课程内容的一部分

同帧贴出一张公开课海报。可以清楚读到的信息包括： **浙江大学DeepSeek系列专题线上公开课 | 第一期**；主题行 **解码DeepSeek「破圈」之力 / 探索人工智能技术明日世界**；时间 **2025年02月7日（周五）19:30**；画面中的人名是 **吴飞**、**陈文智**。海报上还有更小的「演讲主题」行，这里不把未逐字核对的细目写成确定内容。

![开源课程归属批注与公开课海报](../slides/01/01_0020_gitee_zju_course_note.webp)

约 0:43–0:44，同一标题页左侧展开 **沐曦GPU教学和科研平台**，图示 **算法 ↔ 算力 ↔ 数据**。可见教材封面：《**沐曦异构并行计算软件栈——MXMACA C/C++程序设计入门与提高**》，旁边是一台标有 METAX 的服务器机柜，右下是教室照片。手写：

> 该课程面向浙大计算机相关专业的研究生一年级学生

约 0:44 这行手写被擦掉，露出较干净的平台页。

![沐曦 GPU 教学科研平台与教材、教室](../slides/01/01_0043_platform_classroom_note.webp)

约 1:12，切到 JupyterLab，路径在 `mxmaca/demo`。左侧目录树可见：`00_hello`、`01_thread`、`02_memory`、`03_array`、`04_sugar`、`05_math`、`06_thrust`、`07_atomic`、`08_access`、`09_algorithm`、`10_debug`、`11_torch`，以及 `include`。右侧 PowerPoint 已打开官方 Part 1 演示文稿（计数 **1/44**），上半是标题页 **「GPU Programming with MXMACA —— Part 1」**，下半是目录页 **「WHAT IS MXMACA?」**。手写：

> "mxmaca"项目"demo"目录下的三个目录：00_hello，01_thread和02_memory

也就是说，本讲计划覆盖的动手目录是这三个；后面实际做到第 1 章中途，`02_memory` 只在结束时被打开预览。

![Jupyter demo 目录与 Part 1 开篇](../slides/01/01_0112_jupyter_demo_dirs.webp)

---

## 2. WHAT IS MXMACA？异构计算与典型范式（约 1:14–3:23）

约 1:54，演示文稿约 **2/44**：上半仍是 **WHAT IS MXMACA?**，下半是 **HETEROGENEOUS COMPUTING**。手写给出定义：

> **MXMACA是一个遵从GPU事实行业标准的异构编程语言**

![MXMACA 定义手写批注](../slides/01/01_0154_what_is_mxmaca_hetero.webp)

随后在同一页上陆续增删手写：

- 在编程思维和编程接口两个维度无缝地进行切换
- 那么学习MXMACA编程需要什么样的前置条件？
- 其实我们只需要学员们有学过C++之类的一些语言
- 以及在Linux环境下有一些基本的Linux命令的使用经验

幻灯正文本身也列出了先修条件。对照同一页的公开 PDF，三条是：

- **MXMACA Architecture**：GPU异构并行计算系统原理；GPU加速通用计算编程模型
- **MXMACA C++**：编程接口——基于行业标准接口进行扩展；异构编程——支持标准 C++语言并进行拓展；简洁的 API——用于管理设备、内存等
- **学习MXMACA编程的前置条件**：
  - 学过 C/C++ 语言编程（其它相关编程语言：Python, Fortran, Matlab, etc）
  - 对计算机系统有基本的了解，理解 `malloc`/`free` 之类的概念
  - 使用过Linux环境和一些基本的Linux命令。

下半页 **HETEROGENEOUS COMPUTING** 的定义是：

- **Host**：The CPU and its memory（host memory）
- **Device**：The GPU and its memory（device memory）

图中 CPU 与 METAX GPU 之间用 **PCIe** 连线。

![WHAT IS MXMACA 与异构计算页（清场）](../slides/01/01_0229_what_is_mxmaca_hetero_clean.webp)

约 2:42–3:13，演示文稿约 **3/44**，下半翻到 **MXMACA C/C++程序典型范式**。示意图左侧是 Serial Code / Parallel Code 交替，右侧在 CPU Platform 与 GPU Platform 之间用 “I/O between CPU and GPU” 来回切换。手写：

- 它们通过PCIe链路连起来
- **主机通常指的是CPU以及它的系统内存**
- **设备则指的是GPU以及GPU上的一些设备内存（通常叫显存）**

![主机 / 设备 / 显存批注与典型范式](../slides/01/01_0313_device_gpu_memory_note.webp)

---

## 3. 第 0 章 Hello, world!：先跑主机侧（约 3:24–5:54）

约 3:24，下半页出现封面 **「第0章: Hello, world!」**（约 **4/44**）。在范式图上继续手写：

- MXMACA异构程序通[常]遵循C/C++的一个典型范式（「常」字以屏幕为准）
- 通常CPU平台做一些串行的任务和一个程序的全局控制
- **把其中一部分可以并行处理的计算密集型的任务交给GPU平台去完成**

![第 0 章封面与范式分工批注](../slides/01/01_0351_gpu_parallel_tasks_note.webp)

约 3:58，演示文稿约 **5/44**，下半是 **MXMACA 编译器兼容 C++17**。右侧代码指向 `demo/00_hello/01/main.cpp`。幻灯要点（对照屏幕与同一页公开 PDF）：

- **MXMACA 的语法，基本完全兼容 C++。包括 C++17 新特性，都可以用。**
- 这是 MXMACA 的一大好处，MXMACA 和 C++ 的关系就像 C++ 和 C 的关系一样，大部分都兼容，因此能很方便地重用 C++ 现有的任何代码库，引用 C++ 头文件等。
- **host 代码和 device 代码可以写在同一个文件内，也可以写在不同的文件里。**

手写（约 4:07）：

> 首先是用"Hello, World!"代码来实验并理解GPU编程的入门知识

![第 0 章封面与 C++17 兼容性页](../slides/01/01_0358_ch0_compiler_cpp17.webp)

约 4:14，演示文稿约 **6/44**，下半页标题 **编写一段在 GPU 上运行的代码**，示例指向 `00_hello/02`：

```c
#include <cstdio>
__global__ void kernel() {
    printf("Hello, world!\n");
}
int main() {
    kernel<<<1, 1>>>();
    return 0;
}
```

幻灯要点：

- 定义函数 `kernel`，前面加上 **`__global__`** 修饰符，即可让他在 GPU 上执行。
- 调用时**不能直接写 `kernel()`**，而要用 `kernel<<<1, 1>>>()` 这种**三重尖括号**语法；「这里面的两个 1 有什么用？稍后会说明。」
- 运行以后，就会在 GPU 上执行 `printf`。
- 这里的 `kernel` 函数在 GPU 上执行，称为**核函数**；用 `__global__` 修饰的就是核函数。

![编写在 GPU 上运行的核函数](../slides/01/01_0414_gpu_kernel_code.webp)

### 3.1 先进入 `00_hello/01`：还是主机上的 printf

约 4:22 起，终端进入 Jupyter 的 `00_hello/01`。文件树可见 `main.cpp`、`Makefile`。依次执行 `cd 00_hello/01`、`ls`（见到 `Makefile` `main.cpp`）、`cat main.cpp`。源码是：

```c
#include <cstdio>

int main() {
    printf("Hello, world!\n");
    return 0;
}
```

手写：

> 我们只需要包含一个 `<cstdio>` 头文件

此例还没有核函数，是主机侧 `printf`，和后面的 GPU kernel 例不同。

![cat 00_hello/01/main.cpp](../slides/01/01_0450_cat_main_cstdio_note.webp)

约 4:58，手写把这行和 CPU 上的写法对比，但把 `world` 写成了 **word**：

> 然后跟我们CPU上写的 `printf("hello word!\n")` 是完全一样的代码

**这里以源码和随后的 `./main` 输出为准**：屏幕上的 `cat` 与幻灯都是 `"Hello, world!\n"`，不是 `word`。紧接着的手写是：

- 所以MXMACA的语法基本上就完全兼容C++
- 所以我们的MXMACA编程就可以非常方便地重用所有的C++现有的任何代码库以及引用相应的头文件

![手写误作 hello word 的对比](../slides/01/01_0458_cpu_printf_same_note.webp)

约 5:35–5:54，在同一目录执行 **`make`**，再 **`./main`**。`make` 展开的编译行是：

```text
/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca
```

随后 `ls` 可以看到新生成的可执行文件 **`main`**（与 `Makefile`、`main.cpp` 并列，`main` 以可执行文件颜色显示）。`./main` 的标准输出是：

```text
Hello, world!
```

手写：

> 就跟CPU上其它C++的编程语言一样

![00_hello/01：make 与 ./main 输出 Hello, world!](../slides/01/01_0544_make_run_hello_output.webp)

约 5:54，左侧文件树中也出现了刚生成的 `main`。

![编译后文件树出现可执行文件 main](../slides/01/01_0554_main_binary_created.webp)

---

## 4. 核函数、异步与同步；彩蛋 1（约 5:54–11:49）

### 4.1 幻灯先给出结论：没有反应？同步一下！

约 6:05，演示文稿约 **7/44**。上半仍是「编写一段在 GPU 上运行的代码」，下半标题是 **没有反应？同步一下！** 示例改指向 `00_hello/03`，在 `kernel<<<1, 1>>>();` 之后增加 **`mcDeviceSynchronize();`**。幻灯要点：

- 然而如果直接编译运行刚刚那段代码，是**不会打印出 Hello, world! 的**。
- 这是因为 GPU 和 CPU 之间的通信，为了高效，是**异步**的。也就是 CPU 调用 `kernel<<<1, 1>>>()` 后，并不会立即在 GPU 上执行完毕，再返回。实际上只是把 kernel 这个任务推送到 GPU 的执行队列上，然后立即返回，并不会等待执行完毕。
- 因此可以调用 **`mcDeviceSynchronize()`**，让 CPU 陷入等待，等 GPU 完成队列的所有任务后再返回。从而能够在 `main` 退出前等到 kernel 在 GPU 上执行完。

![同步页：mcDeviceSynchronize](../slides/01/01_0605_sync_mcDeviceSynchronize.webp)

### 4.2 先跑 `00_hello/02`：确实没有输出

约 6:17，终端进入 `00_hello/02`，`cat main.cpp`。可见 `__global__ void kernel()`、`kernel<<<1, 1>>>();`，**还没有** `mcDeviceSynchronize()`。包含的头文件是 `<cstdio>`（这一例尚未 `#include <mc_runtime.h>`）。手写逐步对应幻灯：

- 也就是PPT里面这一列我们可以看出来
- 它的前面是加上了双重下划线限定符 `"__global__"` 声明的一个核函数
- **我们不能直接用C语言的 `"kernel()"` 调用方法**
- **我们需要用一个三重尖括号语法启动 `"kernel<<<1,1>>>()"`，让这个核函数在GPU上运行**
- 这里面有两个 `"1,1"` 有什么用？我们晚点再介绍

![手写强调三重尖括号启动核函数](../slides/01/01_0710_triple_chevron_launch_note.webp)

约 7:27–7:38，在 `02` 目录 `make`（同样走到 `mxcc -x maca …`），`ls` 见到 `main`，再执行 `./main`：**标准输出没有出现 Hello, world!**，提示符立刻回到下一行。这与 PPT「没有反应？」完全一致——进程在 GPU 侧 `printf` 完成（或刷出）之前就已经结束了。

![00_hello/02：无同步时 ./main 没有 hello 输出](../slides/01/01_0738_hello02_run_no_output.webp)

### 4.3 彩蛋 1：GPU 软硬件任务交互

约 7:47，手写引入 **沐曦GPU驱动软件的技术原理**，随后叠出标题 **「彩蛋1 — GPU软硬件任务交互的技术原理」**。先给出 CPU 与 GPU 经 PCIe 相连的示意图。

![彩蛋 1 开篇：CPU–PCIe–GPU](../slides/01/01_0822_easter_egg1_clean.webp)

约 8:30，叠出 **Ring Buffer** 图：

- 环形队列标注 **Ring Buffer**
- 包头字段：**24 bits size + 40 bits offset = 64 bits**
- 一侧是 **Device Consumes Command Packets**，经 **GET** / `buffer(out)` 从环上取包
- 一侧是 **Host Generates Command Packets**，经 **PUT** / `buffer(in)` 把包放进环
- CPU 与 GPU 之间仍是 PCIe

手写说明（按出现顺序）：

- 放到Ring-Buffer的队列里面
- GPU设备只要有计算资源的时候
- 整个软件和硬件的接口可以简单的理解成
- **我们GPU的驱动软件就是负责这个生产者消费者模型的端到端的管理工作**
- 也就是代码送到GPU上去

![Ring Buffer 与命令包的生产 / 消费](../slides/01/01_0859_ring_buffer_clean.webp)

约 9:51，右侧加上 **Command Status** 状态机。主链可见：

`INITIALIZED` → `QUEUED` → `SUBMITTED` → `RUNNING` → `COMPLETE`

另有一条 **ERROR** 分支画在左侧（箭头编号为 ③；从哪一态分出以屏幕为准）。手写把各态译为：初始化的(INITIALIZED)、排队中(QUEUED)、已提交(SUBMITTED)、运行中(RUNNING)、已完成(**COMPLETION**)。

**不匹配**：框图英文是 **COMPLETE**，手写写成了 **COMPLETION**。两者都按原样保留，不以其中一方「改正」另一方。

![Command Status 状态机与手写译名](../slides/01/01_1002_command_status_annotated.webp)

约 10:31–11:21，手写把状态机和即将看到的 `00_hello/03` 对上：

- 然后立即就返回了
- 已提交(SUBMITTED)的状态
- 看一下main.cpp（此时任务栏路径已是 `.../00_hello/03`，Jupyter 标签仍可能停留在 02，以任务栏 / 终端 cwd 为准）
- 此时也就是我们Command处于一个已完成(COMPLETION)状态

### 4.4 再跑 `00_hello/03`：加上同步后出现 Hello, world!

约 11:33，彩蛋 1 遮罩撤下。终端在 `00_hello/03` 对 `main.cpp` 做 `cat`，结构是：包含 `<cstdio>` 与 **`<mc_runtime.h>`**，`__global__ void kernel()` 内 `printf`，`kernel<<<1, 1>>>();`，然后是 **`mcDeviceSynchronize();`**，最后 `return 0;`：

```c
#include <cstdio>
#include <mc_runtime.h>

__global__ void kernel() {
    printf("Hello, world!\n");
}

int main() {
    kernel<<<1, 1>>>();
    mcDeviceSynchronize();
    return 0;
}
```

![00_hello/03 源码：加入 mcDeviceSynchronize](../slides/01/01_1133_cat_hello03_sync_source.webp)

约 11:49，在 `03` 执行 `make` 与 `./main`，这次标准输出出现：

```text
Hello, world!
```

手写：

> 现在看看结果就已经符合预期

对比 `02` 与 `03` 可以直接读出的工程要点（屏幕 + 演示共同支持，不是口播臆造）：**核函数启动是异步的，需要 `mcDeviceSynchronize()`（或其它同步手段）才能在 `main` 结束前看到 GPU 侧 printf。**

![00_hello/03：同步后成功打印 Hello, world!](../slides/01/01_1149_hello03_make_run_success.webp)

---

## 5. 设备函数、内联；彩蛋 2 编译原理（约 11:59–16:19）

### 5.1 定义在 GPU 上的设备函数

约 11:59，演示文稿约 **8/44**。上半仍是同步页，右侧大字结果 **Hello, world!**。下半页标题 **定义在 GPU 上的设备函数**。示例代码（公开 PDF 与仓库 `00_hello` 后续例子一致；录像里 `__global__` 左侧下划线在低分辨率下几乎看不见，看起来像 `glocal__`，公开 PDF 同一页写作 `__global__`）：

```c
#include <cstdio>
#include <mc_runtime.h>

__device__ void say_hello() {
    printf("Hello, world!\n");
}

__global__ void kernel() {
    say_hello();
}

int main() {
    kernel<<<1, 1>>>();
    mcDeviceSynchronize();
    return 0;
}
```

幻灯要点：

- **`__global__` 用于定义核函数**，他在 GPU 上执行，从 CPU 端通过三重尖括号语法调用，**可以有参数，不可以有返回值**。
- **`__device__` 则用于定义设备函数**，他在 GPU 上执行，但是从 GPU 上调用的，而且**不需要三重尖括号**，和普通函数用起来一样，**可以有参数，有返回值**。
- 即：**host 可以调用 global；global 可以调用 device；device 可以调用 device。**

手写：

- 接下来我们讲一下定义在GPU上的设备函数
- 和CPU的函数调用方法（后半是否还有「一样」等字，以屏幕为准）
- 其实也可以有参数
- 所以函数的用法是：host可以调用global,

![设备函数页（清场）](../slides/01/01_1248_device_functions_clean.webp)

### 5.2 声明为内联函数

约 12:55，演示文稿约 **9/44**，下半页标题 **声明为内联函数**。右侧代码在 `__device__` 旁增加 **`__inline__`**，写作 `__device__ __inline__ void say_hello()`，路径指向 `00_hello/04`。手写：

> 下面来到了本次章节开课的第二个技术彩蛋

内联页条目较密，对照屏幕与同一页公开 PDF，要点是：

- 注意，**`inline` 在现代 C++ 中的效果是声明一个函数为 weak 符号，和性能优化意义上的内联无关。**
- 优化意义上的内联指把函数体直接放到调用者那里去。
- 因此 MXMACA 编译器提供了一个「私货」关键字：**`__inline__`** 来声明一个函数为内联。不论是 CPU 函数还是 GPU 都可以使用，只要你用的 MXMACA 编译器。GCC 编译器相应的私货则是 `__attribute__(( "inline" ))`。
- 注意声明为 `__inline__` **不一定就保证内联了**，如果函数太大编译器可能会放弃内联化。因此 MXMACA 还提供 **`__forceinline__`** 这个关键字来强制一个函数为内联。GCC 也有相应的 `__attribute__(( "always_inline" ))`。
- 此外，还有 **`__noinline__`** 来禁止内联优化。

![声明为内联函数](../slides/01/01_1304_inline_functions_clean.webp)

### 5.3 彩蛋 2：MXMACA 异构程序的编译原理

约 13:09，叠层标题 **彩蛋2 — MXMACA异构程序的编译原理**。第一张是总图：

- 上方 **CPU**、**GPU** 指向中间横条 **Context**
- Context 之下四组：**Programs**、**Kernels**、**Memory Objects**（其下 **Images**、**Buffers**）、**Command Queues**（其下可见 **In Order Queue** / **Out of Order Queue**，以及 GPU / CPU）
- 底栏流程：**Compile Code → Create Data & Arguments → Send to Execution**

![彩蛋 2：上下文、程序、内核、内存对象与命令队列](../slides/01/01_1309_easter_egg2_compile_principle.webp)

手写按出现顺序是：

- 一个MXMACA程序是一个定义了上下文的宿主机程序（「定义了 / 定义与」以屏幕为准）
- 一个MXMACA上下文对象包含了两个计算设备
- 该 / 这个MXMACA程序有两个类型的命令队列
- 首先MXMACA主机程序定义了一个程序对象program
- **编译后它会被拆分为主机程序代码program和设备核函数代码kernel两部分**
- 然后MXMACA主机程序管理内存对象
- 这些内存对象也通常是设备核函数输入和输出所需要的
- MXMACA主机程序将命令放入命令队列中
- 设备函数 / 核函数和主机函数

约 14:47，同一彩蛋换成 **mxcc 编译流程**。顶部输入是 **main.cpp**，命令为：

```text
mxcc main.cpp -x maca -o a.out
```

然后分成两路（英文原文可能有拼写问题，下面按屏幕抄录，不以「正确英语」改正）：

- **host compile (i.e. x86)**
  - when `"kernel<<<...>>>"` is met, the compiler translates it into a **spacial** stub（屏幕作 *spacial*，疑为 special 的拼写，**以屏幕为准**）（replaced with **mcLaunchKernel** function）.
  - Compile other parts according to normal C/C++
  - LINKER generates ELF
- **device kernel compile**
  - Default **blockDim = 512**；Compile into GPU assemble（assemble 按屏幕）
  - LINKER generates kernels for different GPU Archs
  - ELF packaged in **fatbin** format（Metadata, Kernel_Object, Kernels in GPU ISA, Constant Segments）
- 底部：**Merge and generate the final ELF**

![mxcc 把同一份源码拆成 host / device 再合并为最终 ELF](../slides/01/01_1510_easter_egg2_mxcc_compile_flow_clean.webp)

手写：

- 看这个04目录下的main.cpp（是否有「右边」等字以屏幕为准）
- **我们的编译器mxcc前端会分离出主机代码和设备代码（分别进行编译生成elf文件）**
- 最后再会并生成最终的ELF文件（「会并 / 合并」以屏幕为准）

![手写：mxcc 前端分离主机代码与设备代码](../slides/01/01_1457_easter_egg2_mxcc_frontend_split_note.webp)

### 5.4 动手跑 `00_hello/04`

约 15:21，终端进入 `00_hello/04` 并 `cat main.cpp`，可见 `__device__ __inline__ void say_hello()`、`__global__ void kernel()` 内调用 `say_hello()`，以及 `mcDeviceSynchronize()`：

```c
#include <cstdio>
#include <mc_runtime.h>

__device__ __inline__ void say_hello() {
    printf("Hello, world!\n");
}

__global__ void kernel() {
    say_hello();
}

int main() {
    kernel<<<1, 1>>>();
    mcDeviceSynchronize();
    return 0;
}
```

![00_hello/04 源码：__device__ __inline__](../slides/01/01_1521_cat_hello04_inline_source.webp)

手写：

- 这个设备函数还增加了一个 `__inline__`
- 强制内联(就是 `__forceinline__`)或者是禁止内联优化(`__noinline__`)
- 我们运行一下

约 16:10，在 `04` 目录 `make` + `./main`，输出再次为：

```text
Hello, world!
```

编译命令行与前面几例相同，仍是 `/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca`。

![00_hello/04：内联设备函数同样打印 Hello, world!](../slides/01/01_1610_hello04_make_run_success.webp)

---

## 6. 主机函数与 `__MACA_ARCH__`（约 16:19–16:58，主要是翻 PPT）

约 16:27，演示文稿约 **10/44**。上半仍是内联页，下半标题 **定义在 CPU 上的主机函数**，代码路径指向 `00_hello/05`。幻灯要点：

> **`__device__` 将函数定义在 GPU 上，而 `__host__` 则相反，将函数定义在 CPU 上。**

示例分别有设备侧与主机侧 `printf`。幻灯**预印**输出是：

```text
Hello, world from GPU!
Hello, world from CPU!
```

代码里函数名可见 `say_hello`、`say_hello_host`。手写大意是接下来再从 PPT 看一下 `05` / hello 目录。

**注意**：这一段主要是翻 PPT。终端 cwd 仍停在 `00_hello/04`，本场**没有清楚看到**讲师在终端里再进 05 目录把该例完整 `make` / `./main`。下面只记幻灯预印，不把这些输出写成「本场已在终端复核」。

![主机函数页（00_hello/05，预印输出）](../slides/01/01_1638_host_functions_clean.webp)

约 16:45，演示文稿计数跳到约 **16/44**，上下两页连翻。也就是说，公开 Part 1 PDF 里夹在「主机函数」与 `__MACA_ARCH__` 之间的若干页（默认就是 `__host__`、`__host__ __device__` 双重修饰、`constexpr`、`#ifdef __MACA_ARCH__` 等）在本讲**没有展开讲解**，这里也不补写。

上半页标题 **`__MACA_ARCH__` 是个版本号**。要点（对照屏幕与同一页公开 PDF）：

- 其实 **`__MACA_ARCH__` 是一个整数，表示当前编译所针对的 GPU 的架构版本号是多少。这里是 1000 表示版本号是 xcore1000。**
- **这个版本号是编译时指定的版本，不是运行时检测到的版本。** 编译器默认是 xcore1000，能兼容所有曦云系列GPU型号。
- 预印输出：`Hello, world from GPU architecture 1000!` / `Hello, world from CPU!`
- 右侧代码路径可见 `00_hello/11`

下半页标题 **针对不同的架构，使用不同的代码**。用 `#if __MACA_ARCH__ == 1000` / `1010` / `1020` 以及 `#elif !defined(__MACA_ARCH__)` 等分支。预印输出：

```text
Device code path for xcore1000!
Host code path!
```

同样，本场未在终端里逐步复核这些分支程序的实际运行，输出以幻灯预印为准。

![快速翻到的 __MACA_ARCH__ 两页（约 16/44）](../slides/01/01_1645_maca_arch_version.webp)

---

## 7. 第 1 章：三重尖括号里的数字；`01_thread/01`（约 16:58–18:31）

约 16:58，演示文稿进入第 1 章（约 **18/44** 的封面出现在上半）。封面标题：**第1章: 线程与线程块**。手写：

> 代码位于"demo"的"01_thread"目录下

下半页标题：**三重尖括号里的数字代表什么意思？** 要点：

- 刚刚说了 MXMACA 的核函数调用时需要用 `kernel<<<1, 1>>>()` 这种奇怪的语法，这里面的数字代表什么意思呢？
- 不妨把 `<<<1, 1>>>` 改成 `<<<1, 3>>>` 试试看。你会看到 Hello, world! 打印了三遍！
- 原来，三重尖括号里的**第二个参数**决定着启动 kernel 时所用 GPU 的线程数量。
- GPU 是为并行而生的，可以开启很大数量的线程，用于处理大吞吐量的数据。

右侧示例为 `kernel<<<1, 3>>>();`，并带有 `mcDeviceSynchronize();`，路径是 `01_thread/01`。

![第 1 章封面与三重尖括号含义](../slides/01/01_1658_ch1_threads_triple_chevron.webp)

约 17:15，Jupyter 已切到 `/demo/01_thread`，左侧子目录可见 01–10。下半页标题 **获取线程编号**。要点：

- 可以通过 **`threadIdx.x`** 获取当前线程的编号，我们打印一下试试看。
- 这是 MXMACA 中的**内置变量**之一，**只有在核函数里才可以访问**。
- 可以看到线程编号从 0 开始计数，打印出了 0、1、2。这也是我们指定了线程数量为 3 的缘故。
- 等等，为什么后面有个 `.x`？稍后再说明。

示例：`printf("Thread %d\n", threadIdx.x);`，启动仍是 `kernel<<<1, 3>>>();`。预印三行 `Thread 0` / `Thread 1` / `Thread 2`。手写提到这与刚才核函数启动里的两个数字 `"1,1"` 有关。

![获取线程编号 threadIdx.x](../slides/01/01_1725_threadidx_clean.webp)

约 17:34，终端进入 `01_thread/01`（从 `00_hello/04` 执行 `cd ../../01_thread/01/`），`ls` / `make` / `./main`。输出为三行：

```text
Hello, world!
Hello, world!
Hello, world!
```

这与把第二个启动参数改成 3、启动三个线程相一致。手写：

> 原来我们把这个第二个参数从1改成3以后

![01_thread/01：<<<1, 3>>> 打印三遍 Hello, world!](../slides/01/01_1742_thread01_make_run.webp)

约 18:08–18:31，继续手写：

- **就是这决定着启动kernel时所用的GPU的线程数量**
- 用于处理大吞吐量的数据
- 我们GPU编程如何管理这么多线程呢？

![第二个参数是线程数量](../slides/01/01_1808_second_param_is_thread_count_note.webp)

---

## 8. 流式处理器思维；核函数的线程层次（约 18:40–21:35）

约 18:40，叠层标题 **异构编程的GPU流式处理器思维**。图示：

- **主机(CPU)** 中有 **主机程序 (Programs)**
- **设备(GPU)** 中有 **设备核函数 (kernels)**
- 右侧竖排 **流处理器 (stream)**，配礼堂 / 座位照片
- 竖排字可见「告诉独立任务」一类（准确用字以屏幕为准）
- 文案：**不需要程序员去管理大量GPU线程**
- **大大增加了编程的便捷性和灵活性**

手写：

> 解决这个难题的钥匙就是流处理器(stream)

![异构编程的 GPU 流式处理器思维](../slides/01/01_1849_stream_processor_thinking_clean.webp)

约 19:06–20:17，在该图上继续手写（部分字迹较淡，不能辨认处已标明）：

- 一个计算规则简单的一系列计算过程（句首是否还有主语，以屏幕为准）
- **程序员把计算的分配工作交给芯片来做**
- 与「灵活性」有关的一句（字迹淡，未能完整确认）
- 把 GPU 的计算比喻成「一帮小学生一起计算一大堆数学题的过程」
- 「…一起工作的」（前半未完全辨认）
- 我们并不知道每个小学生能做什么啊
- 如图所示（前半是否还有字，以屏幕为准）

![把 GPU 计算比作一帮小学生一起做题](../slides/01/01_1943_gpu_like_students_computing_note.webp)

约 20:40，叠层换成 **GPU编程—核函数的线程层次**。左侧 **Host** 发出 **Kernel 1**、**Kernel 2**；右侧 **Device** 上有 **Grid 1**、**Grid 2**。层次标签可见：

- 网格 **(grid)**：dimension 1 / 2 of grid；Grid 1 标注如 `block of (4,4,0) threads`，Grid 2 标注如 `block of (4,4,4) threads`（数字以屏幕为准）
- 线程块 **(block)**：dimension 1 / 2 / 3 of block
- 线程束 **(wave)**（此处用 **wave** 而非 warp，按屏幕抄录）
- 线程 **(thread)**

手写：

> **MXMACA编程提供了一个两层的线程层次结构**

![核函数的线程层次：grid / block / wave / thread](../slides/01/01_2052_kernel_thread_hierarchy_clean.webp)

约 21:04–21:12，手写补充：

- **一个线程网格是一维、二维或三维的索引空间**
- **由启动核函数的第一个配置参数给出**

约 21:35，层次叠层撤下，回到 Jupyter 与「三重尖括号 / threadIdx」那两页 PPT。

![网格由启动核函数的第一个配置参数给出](../slides/01/01_2112_grid_is_first_launch_param_note.webp)

---

## 9. threadIdx、blockDim、线程块；讲次在 24:09 结束（约 21:44–24:09）

约 21:44，手写：

> 我们继续动手实践看看"02"目录

终端进入 `01_thread/02`，`make` 后 `./main`。底部输出为：

```text
Thread 0
Thread 1
Thread 2
```

大小写是 **`Thread`**（与幻灯预印、源码 `printf("Thread %d\n", threadIdx.x);` 一致）。这与 PPT「从 0 开始打印 0、1、2」一致。手写大意：我们可以通过 `"02"` 目录代码和代码打印出来的日志，看出来。

![01_thread/02：打印 Thread 0 / 1 / 2](../slides/01/01_2204_thread02_make_run_threadidx.webp)

约 22:37，演示文稿约 **20/44**。上半「获取线程编号」预印 **Thread 0 / Thread 1 / Thread 2**。下半页标题按屏幕原文是 **获取线程数块的线程数量**（「数块」疑为「块」的笔误，公开 PDF 同一页也是这个标题；观课记录曾记作「线程块内」，**以屏幕为准**）。要点：

- 还可以用 **`blockDim.x`** 获取当前线程块的 **X 维**线程数量，也就是我们在尖括号里指定的 **3**。
- 配有带 **X / Y / Z** 轴的立方块图。
- 示例：`printf("Thread %d of %d\n", threadIdx.x, blockDim.x);`
- 预印：`Thread 0 of 3`（完整三行在下一页上半给出）
- 路径指向 `01_thread/03`

![获取线程编号与 blockDim](../slides/01/01_2237_blockdim.webp)

约 23:02，终端进入 `01_thread/03` 并编译运行。输出可见：

```text
Thread 0 of 3
Thread 1 of 3
Thread 2 of 3
```

手写提到：和结合这个代码打印的日志；以及如何获取线程块内线程的线程数量（衍字以屏幕为准）。

![01_thread/03：Thread 0/1/2 of 3](../slides/01/01_2312_thread03_blockdim_output.webp)

约 23:45，再下翻到约 **21/44**。上半「获取线程数块的线程数量」预印三行 `Thread 0/1/2 of 3`。下半页标题 **线程之上：线程块**，代码路径指向 `01_thread/04`，启动写成 `kernel<<<2, 3>>>();`。要点：

- MXMACA 中还有一个比线程更大的概念，那就是线程块 **(block)**。一个线程块可以有多个线程组成。这就是为什么刚刚获取线程数量的变量用的是 `blockDim`，实际上 `blockDim` 的含义是每个线程块有多少个线程。
- 要指定线程块的数量，只需调节三重尖括号里**第一个**参数即可。我们这里调成 **2**。总之：`<<<线程块数量, 每个线程块中的线程数量>>>`
- 可以看到这里我们启动了两个线程块，各有 3 个线程，都打印了一样的数据。

预印输出变成两遍 0–2，共六行 `Thread 0 of 3` … `Thread 2 of 3`。

![线程之上：线程块，<<<2, 3>>>](../slides/01/01_2345_thread_blocks.webp)

约 24:03–24:09，演示文稿约 **22/44**。上半仍是「线程之上：线程块」，下半标题 **获取线程块编号和数量**。要点：

- 线程块的编号可以用 **`blockIdx.x`** 获取。
- 线程块的总数可以用 **`gridDim.x`** 获取。
- 可以看到这里执行了两个线程块，每个线程块又有三个线程，总共有 **2\*3=6** 个线程。
- 而且看到这里线程块 1 在线程块 0 之前执行了，这是因为线程块之间是**高度并行**的，**不保证执行的先后顺序**。线程号也是如此，这里线程打印顺序没乱，**不过是碰巧小于32而已**。（观课记录曾把末句概括成「碰巧才如此而已」，屏幕与公开 PDF 均为「小于32」，以屏幕为准。）

示例 `printf` 同时打印 block 与 thread 信息，形式为 `"Block %d of %d, Thread %d of %d\n"`，参数依次是 `blockIdx.x, gridDim.x, threadIdx.x, blockDim.x`，启动为 `kernel<<<2, 3>>>();`。幻灯预印在可视区内可见：

```text
Block 1 of 2, Thread 0 of 3
Block 1 of 2, Thread 1 of 3
Block 1 of 2, Thread 2 of 3
```

（Block 0 的三行被裁在可视区外，公开 PDF 同一页还印有 Block 0 的三行；本场以屏幕能看见的为准。）

**注意**：结束时终端仍停在 `01_thread/03` 的 `Thread x of 3` 输出，**本讲没有在终端里跑完 `blockIdx` / `gridDim` 那一示例**（对应目录应是 `01_thread/05`）；该输出仅出现在 PPT 预印上。结束前一两秒，Jupyter 标签 / 路径已切到 **`/demo/02_memory`**（`02_memory - JupyterLab`），像是为后续章节做的界面预览，不是第 2 讲，也未在本讲展开 memory 实验。

官方时间到 **24:09 / 24:09**，本讲结束。

![结束画面：blockIdx / gridDim 页，约 22/44；Jupyter 已预览 02_memory](../slides/01/01_2409_lecture_end_blockidx_griddim.webp)

---

## 数字核对与口播勘误

本讲没有字幕，因此也没有逐字口播稿。手写批注视为讲师写在画面上的讲解提纲。已经核对过的不一致如下。

1. 手写 `printf("hello word!\n")` 与源码、幻灯以及 `./main` 输出中的 **`Hello, world!`** 不一致（`word` / `world`，以及 Hello / hello 大小写）。**以源码和终端输出为准。**
2. Command Status 框图英文是 **COMPLETE**，手写译成 **COMPLETION**。两者并存，不以一方改正另一方。
3. mxcc 编译流程图英文写作 *spacial stub*，疑为 special 的拼写，**以屏幕为准**。同一图里 *GPU assemble* 也按屏幕抄录。
4. 「定义在 GPU 上的设备函数」示例里，录像低分辨率下 `__global__` 左侧下划线几乎看不见，看起来像 `glocal__`；公开 PDF 同一页写作 `__global__`。
5. 幻灯标题写作 **「获取线程数块的线程数量」**（疑为「线程块」的笔误；公开 PDF 同一页相同）。观课记录曾记为「线程块内」，**以屏幕为准**。
6. 最后一页末句屏幕与公开 PDF 均为 **「不过是碰巧小于32而已」**。观课记录曾概括为「碰巧才如此而已」，以屏幕为准。
7. 幻灯预印输出（尤其 `__host__`、`__MACA_ARCH__`、两线程块 / `blockIdx` 各例）与本场终端实际跑到的目录并不总是同步。凡未在终端看到的运行结果，只记为「幻灯预印」，不记为「本场已复现」。
8. 手写课程名是《**高级计算机系统结构**》。仓库 README 里另有「高级计算机体系结构」的写法；本讲笔记跟屏幕手写。

### 本讲终端亲眼跑到的例子

| 目录 | 关键点 | 亲眼见到的运行结果 |
| --- | --- | --- |
| `00_hello/01` | 主机侧 `printf` | `make` 后 `./main` 打印 `Hello, world!` |
| `00_hello/02` | `__global__` kernel，无同步 | `./main` **没有** hello 输出 |
| `00_hello/03` | 加上 `mcDeviceSynchronize()` | 打印 `Hello, world!` |
| `00_hello/04` | `__device__ __inline__` + 同步 | 打印 `Hello, world!` |
| `01_thread/01` | `kernel<<<1, 3>>>` | 三行 `Hello, world!` |
| `01_thread/02` | `threadIdx.x` | `Thread 0` / `Thread 1` / `Thread 2` |
| `01_thread/03` | `threadIdx` + `blockDim` | `Thread 0 of 3` / `Thread 1 of 3` / `Thread 2 of 3` |

各例的 `make` 都展开为同一条编译行：

```text
/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca
```

---

## 工程经验

以下只收本讲屏幕或上述对比里已经直接出现的要点，不另加发挥。

- MXMACA 的语法，按课程主张**基本完全兼容 C++（包括 C++17）**，便于重用现有 C++ 代码库和头文件。host 代码和 device 代码可以写在同一个文件里，也可以写在不同文件里。
- **核函数**用 **`__global__`** 定义，用 **`<<<网格 / 线程块数量, 每个线程块中的线程数量>>>`** 启动，**不能写成普通的 `kernel()` 调用**。两个启动参数的含义在第 1 章才展开：第一个与线程块（grid）有关，第二个是每块线程数。
- CPU 与 GPU 之间的任务提交是**异步**的：`kernel<<<…>>>()` 只是把任务推到 GPU 执行队列然后立即返回。要在 `main` 结束前看到 GPU 侧 `printf`，需要调用 **`mcDeviceSynchronize()`**（或其它同步手段）。`00_hello/02` 无输出、`00_hello/03` 有输出，就是这一对比。
- **`__device__`** 定义设备函数：在 GPU 上执行，从 GPU 上调用，不需要三重尖括号，可以有参数和返回值。调用关系是：**host 可以调用 global；global 可以调用 device；device 可以调用 device。** `__global__` 可以有参数，**不可以有返回值**。
- 内联方面，课程把普通 `inline` 和优化意义上的内联区分开，并给出 MXMACA 的 **`__inline__`、`__forceinline__`、`__noinline__`**（以及 GCC 对应的 `__attribute__(( "inline" ))` / `__attribute__(( "always_inline" ))`）。声明 `__inline__` 并不保证一定被内联。
- **`__host__`** 把函数定义在 CPU 上，与 `__device__` 相对。`__MACA_ARCH__` 是**编译时指定**的 GPU 架构版本号（整数；1000 表示 xcore1000），不是运行时检测到的版本；编译器默认 xcore1000。这两点本讲主要在 PPT 上出现，未在终端复核。
- 编译器是 **`mxcc`**。彩蛋 2 给出的示例命令是 `mxcc main.cpp -x maca -o a.out`；课堂 `Makefile` 实际走到的是 `/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca`。前端会把同一份源码拆成 host / device 两路分别编译，再合并为最终 ELF。遇到 `kernel<<<...>>>` 时，host 侧会把它翻译成桩并替换为 **`mcLaunchKernel`** 一类调用（幻灯写作 *spacial stub*）。设备侧默认 **blockDim = 512**，并为不同 GPU 架构生成 kernel，再打进 **fatbin**。
- 核函数里可用的内置变量包括 **`threadIdx`、`blockDim`、`blockIdx`、`gridDim`**（本讲都只用了 `.x`；`.x` 的完整含义幻灯说稍后再说明）。线程编号从 0 计。多线程块之间**不保证执行的先后顺序**；线程号也是如此。幻灯用「碰巧小于32」来解释这一次打印顺序为什么看起来很整齐。
- 写作业或复现时，公开仓库是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju ；本讲用到的目录是 `demo/00_hello/01`–`04` 以及 `demo/01_thread/01`–`03`（幻灯还预告了 `00_hello/05`、`00_hello/11`、`01_thread/04`、`01_thread/05`，但那些没有在本场终端跑完）。
