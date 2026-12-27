# 第 4 讲：GPU性能优化-下

- **课程**：启悟微课程《GPU编程与性能优化》（沐曦）
- **讲次标题**：GPU性能优化-下（课程路线图作「GPU性能优化下」；课堂演示文稿仍是 **GPU Programming with MXMACA Part 3**，接续第 3 讲的 38 页讲义）
- **官方时长**：21:18
- **播放地址**：https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b/3fb18a72-eb7f-493c-867c-6ebccb754fbd/video
- **开源讲义与示例**：第 1 讲课堂给出的公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju 。**本讲没有公开的 Part 3 / Part 4 PDF**，笔记只依据录屏画面与截图，不从 Part 1 / Part 2 的 PDF 补页。本场终端实际进入并编译运行的 Demo 子目录是 **`08_access`** 与 **`09_algorithm`**。

## 阅读说明

本讲录像**全程没有可用字幕**（播放器文本轨道为空）。画面底部常有**烧录在视频里的白色叠字条**，下文按屏幕可见文字转写，**不把它当成 Video.js 字幕轨，也不补写、不转述口播**。能核对的内容只来自 PPT 正文、代码、终端输出、手写批注，以及这些烧录叠字。个别小字或半句叠字在观课时标过「以屏幕为准」的，这里仍保持同一谨慎态度，并以截图为准。

录像是桌面录屏。浏览器中同时打开 JupyterLab（OpenHydra，地址栏约 `140.207.205.69:30250/.../mxmaca/demo`，开场一度停在 `/mxmaca/doc/`）与 PowerPoint「GPU Programming with MXMACA Part 3」（约 **38** 页，常见 **54%** 缩放的上下双页视图；页码计数是上页，故 N/38 同时露出第 N 与第 N+1 页）。终端在 0:00 时 `export PS1="\u@metax:\w\$ "` 已完成，提示符为 `root@metax:~/notebook/mxmaca...`。任务栏完整主机名可见为 `root@openhydra-deploy-yandezheng-7f946dc8c-s9sts`。录屏任务栏时钟约 **14:21–15:15**，日期约 **2025/5/23**。本场实际以 **1.0x** 观看。编译命令多次可见：

```text
/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I. -I../include --maca-path=/opt/maca
```

（个别行被折行或截断，以截图为准。）本场 `./main` 的设备行多次为 `device 0: Device 4019`。

官方进度走到 **21:18 / 21:18** 结束，播放按钮变为 Replay。结束时右侧演示文稿停在 **37/38**：上页「MXMACA核函数优化方法总结」，下页 METAX「Thanks」。

PowerPoint 常见一次翻两页，上页页码从偶数落到下一个偶数。本场清晰见到的跳号包括 **16→18/38**、**24→26/38**、**35→37/38**。被跳过的计数（17、25、36）已经分别作为 16、24、35 的下页出现过，**不是整页没讲**，下文也不把这些奇数页写成缺失内容。

任务说明里预期可能出现的叠字「涵盖Demo目录下的两个子目录」，在已保存的清晰帧里**没有明确看到**。现场实际用到的两个 Demo 子目录确实是 `08_access` 与 `09_algorithm`，但不把「目录被用到」写成「该叠字出现过」。开场约 **0:28–0:51**、**1:04–1:23**、**1:38–1:58** 的抓拍间隔里若曾短闪过该句，未单独截到。

另有两次较长抓拍间隔，官方播放器时间连续前进，**不是拖动进度条跳过**：约 **16:45–17:35**（约 50 秒；`09_algorithm/04` 的 `make` / `./main` 开头以及不带 2 的 `ReduceUnrolling` 完整 kernel 行可能没有单独截到）；约 **20:02–20:18**（叠字「给出MXMACA核函数的」后半句可能被切掉）。

只出代码或幻灯、本场终端**没有**编译运行的包括：`08_access/01`（合并/非合并拷贝）、「矩阵乘法实验」空表与 tiling 程序、`09_algorithm/05–07` 以及 11–15，还有 Bank 冲突与「共享内存 vs 全局内存」页上嵌在幻灯里的测试截图。这些一律记为幻灯或源码，不记为本场已复现。

---

## 1. 开场：第8章访问和存储、时间开销与 Global Memory Access Overview（约 0:00–3:24）

约 0:00，PPT **15/38**。上页「**第8章：访问和存储**」；下页「**How do MXMACA programs spend their time?**」。Jupyter 仍在 `/mxmaca/doc/`。左侧文件提示可见 `GPU_Programming_with_MXMACA Part 3.pdf`，Size 约 **37 MB**，Path `mxmaca/doc`，Created 约 3/15/25 11:06 PM，Modified 3/15/25 10:03 AM，Writable true（小字以截图为准）。开场后视频曾自动向前走到约 0:25，已暂停并用官方 Progress Bar + Home 回到 `0:00` / `00:00 of 21:18`，再从起点按 Play。此后未再向前拖动。

下页可见两大栏。

**At a very high level：**

- Python/C++ 处理开销
- 数据「管理开销」（allocate Tensor structures etc.）
- 数据获取 (I/O)
  - 黄底标注：← **在深入GPU性能优化之前先检查这一点**
- GPU 计算
  - 固定成本 (kernel launches etc.)
  - **内存访问（读取输入/写入结果）←GPU性能优化重点**（黄底）
- 「真正的」计算（“FLOPs”）
  - 黄底标注：← GPU 优化关键部分 (occupancy, latency hidden, etc)

**Thomas Rules of Thumb（经验法则）**（标题按屏幕抄录）：

- Roofline 模型作为理论指导
- 只要在 mx-smi 中 GPU 利用率没有接近 100%，就继续增加数据获取 (I/O)。← Slide（工具名拼写以截图为准）
  - 矩阵算法也很重要，需要学会一些常见的并行算法（越多越好）
- 尽可能多地使用硬件（occupancy），充分利用硬件资源，提高硬件的占用率。← Slide
- 避免线程发散（avoid thread divergence），减少线程执行路径的分歧，保持线程执行的一致性。← Slide
- 尽量减少从全局内存的读写操作（try to not read/write too much from/to global memory），降低对全局内存的读写次数，减少内存访问开销。← Slide
- 读写连续且对齐的全局内存位置（coalesced memory access），访问连续且对齐的全局内存地址，实现内存访问的合并，提高内存访问效率。← Slide
- 合理利用共享内存 ← Slide onwards

![15-38 第8章访问和存储，以及程序时间开销页](../slides/04/04_0000_第8章访问和存储_时间开销.webp)

约 0:25，Jupyter 切到 `/mxmaca/demo/`，左侧文件树高亮 **08_access**。可见 Demo 树大致包括：`00_hello`、`01_thread`、`02_memory`、`03_array`、`04_sugar`、`05_math`、`06_thrust`、`07_atomic`、`08_access`、`09_algorithm`、`10_debug`、`11_torch`、`include`。叠字：「**帮助同学们理解核函数**」。

![Demo 目录树高亮 08_access；叠字帮助同学们理解核函数](../slides/04/04_0025_帮助同学们理解核函数.webp)

约 0:28，叠字：「**访问和存储的**」。预期中的「涵盖Demo目录下的两个子目录」在已保存帧里没有清晰出现。

![叠字：访问和存储的](../slides/04/04_0028_访问和存储的.webp)

约 1:04，PPT **16/38**。下页新出「**Global Memory Access Overview**」，分两栏（half-wave view）：

- **Coalesced Accesses**：1× L1 transaction（128 bytes needed / 128 bytes transferred）；4× L2 transactions（128 bytes needed / 128 bytes transferred）。索引写作 `x = data[threadIdx.x]`，并标 Single 32 wide operation。
- **Un-coalesced Accesses**：32× L1 transaction（128 bytes needed / 32×128 Bytes transferred）；32× L2 transactions（128 bytes needed，传输量以截图为准）。索引写作 `x = data[rand()]`，并标 32 one wide operation。

约 1:38–3:20 仍在 16/38 双页上讲解。叠字依次为：「它既包括」；「是GPU性能优化的一个重点」；「它包括我们上一节讲解的Occupancy指标」（后半句可能被切）；「例子，一一细化理解」；「GPU利用率没有接近100%」；「看一下增加数据获取」。1:04–1:23、1:38–1:58 的间隔里若还有短叠字，未单独截到。

![16-38 时间开销页与 Global Memory Access Overview](../slides/04/04_0104_Global_Memory_Access_Overview.webp)

---

## 2. Thread Coarsening；现场跑 `08_access/02`（约 3:24–4:53）

约 3:24，PPT 从 **16 跳到 18/38**（17 已是 16 的下页）。上页「**Thread Coarsening**」（紫色手写框与紫色箭头已画在幻灯上）；下页「**Optimize grid dimensions based on device properties**」。

Thread Coarsening 正文：

- 线程粗化意味着减少活跃线程的数量，但每个线程处理更多的数据。
- 这样做的目的是减少线程调度和同步的开销，同时更有效地利用 GPU 的计算资源。
- 例如，如果原本每个线程处理一个元素，线程粗化后，一个线程可能处理四个或更多的元素。
- **示例：Vector addition with thread coarsening**，链接指向 `demo/08_access/02`（仓库为 `Inkstoneydz/mxmaca-courses-zju`）。

下页 Occupancy 示例指向 `demo/08_access/04`。**Block大小的选择：**

- **`mcOccupancyMaxPotentialBlockSize`** 可以计算出在单个 AP 占用率最大时 blockSize 的大小，可以根据此值配置 blockSize，这样你就可以不去关心各种硬件资源的限制（如果恰好满足某一种很紧张的事情）。
- 可以在 `/opt/maca/include/mc/mc_runtime_api.h` 搜 “Occupancy” 了解更多 Occupancy 相关的 API。

叠字：「它的技术原理就是」；「从而**减少线程创建和销毁的开销**」；「我们看一下示例代码」。

![18-38 Thread Coarsening 与按设备属性优化网格](../slides/04/04_0324_Thread_Coarsening.webp)

约 3:53，打开 `/mxmaca/demo/08_access/02/main.cpp`。可以看清：

```text
#define N 1024*1024
#define THREADS_PER_BLOCK 256 // This is just an example block size

// Original vector addition kernel without coarsening
__global__ void VecAdd(float* A, float* B, float* C)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}

// Vector addition kernel with thread coarsening
// Assuming a coarsening factor of 2
__global__ void VecAddCoarsened(float* A, float* B, float* C)
{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2; // Coarsening factor applied here
    if (i < N)
        C[i] = A[i] + B[i];
    if (i + 1 < N) // Handle the additional element due to coarsening
        C[i+1] = A[i+1] + B[i+1];
}
```

（`C[i+1]` 一行在叠字下方，完整符号以截图为准。）叠字：「**核函数VecAddCoarsened**」。

![08_access/02 中的 VecAdd 与 VecAddCoarsened 源码](../slides/04/04_0353_核函数VecAddCoarsened.webp)

约 4:11–4:16，终端 `cd demo/08_access/02`；`ls`；`make` 成功。约 4:23，`./main` 输出：

```text
VecAdd execution time: 0.718080 ms
VecAddCoarsened execution time: 0.251136 ms
```

叠字：「**已经大幅缩小**」。

![现场 VecAdd 0.718080 ms 对比 Coarsened 0.251136 ms](../slides/04/04_0423_VecAdd与Coarsened运行时间.webp)

约 4:37–4:48，PPT 回到 **16/38**。叠字：「**提高硬件的占用率**」。

---

## 3. Wave Divergence、Occupancy 计算器（`08_access/04`）与无分化对比（`08_access/03`）（约 4:53–8:15）

约 4:53，PPT **19/38**。下页新出「**Wave Divergence**」。标题下写作「线程束分化示例：Vector addition with thread coarsening」，绿色链接却指向 **`08_access/03`**（示例标题与链接目录不一致，按屏幕并存）。图为 wave（64 threads），横轴标 0、7、55、63；图例含 coherent code / if clause / then clause / stall / execution。

![19-38 Wave Divergence 线程束分化示意图](../slides/04/04_0453_Wave_Divergence.webp)

约 5:10–5:30，终端 `cd ../04`。`08_access` 文件树可见 01–06。打开 `/08_access/04/main.cpp`，可见先用 `MyKernel<<<N, 1>>>` 做一次初始 blockSize=1 的计时，再调用：

```text
mcOccupancyMaxPotentialBlockSize(&minGridSize,
    &blockSize, MyKernel, 0, N);
// Round up according to array size
gridSize = (N + blockSize - 1) / blockSize;
```

然后 `MyKernel<<<gridSize, blockSize>>>`，并打印 `Use system suggested blockSize`。另有 `mcEventRecord` / `mcEventElapsedTime` 与一次 Warm-up 启动。

![08_access/04 中 OccupancyMaxPotentialBlockSize 与两种启动](../slides/04/04_0518_Occupancy_MaxPotentialBlockSize代码.webp)

约 5:47–6:13，在 04 目录 `./main` 输出：

```text
Use my initial blockSize=1:
--> Kernel elapsed time is 41.802 ms
Occupancy calculator elapsed time:  0.017 ms
Use system suggested blockSize=1024:
--> Kernel elapsed time is 0.066 ms
Test passed
```

叠字：「**Occupancy Calculated的这个函数**」（用词按屏幕，对应代码里的 `mcOccupancyMaxPotentialBlockSize`）；「**执行时间小很多**」。

![blockSize 1 为 41.802 ms，系统建议 1024 为 0.066 ms](../slides/04/04_0547_blockSize1与1024运行时间.webp)

![叠字：Occupancy Calculated的这个函数](../slides/04/04_0558_Occupancy_Calculated的这个函数.webp)

约 6:21–6:35，PPT 再回到 **16/38**。叠字：「**保持线程执行的一个一致性**」。

约 6:43，PPT **20/38**。下页新出「**Memory Access as a Bottleneck**」。左侧「Memory Hierarchy with Bandwidth and Size」表对比 Nvidia A100 与 MetaX C500（数字按屏幕）：

| 项目 | Nvidia A100 | MetaX C500 |
| --- | --- | --- |
| DRAM-L2 (GB/s) | 1950 | 1843 |
| L2-L1 (Byte/cycle) | 5120 | 4096 |
| L1-MTREG (Byte/cycle) | 128 | 128 |
| Shared-MTREG (Byte/cycle) | 128 | 128 |
| Host-HBM (GB/s) | 32 | 64 |

金字塔标注为：**SRAM: 19 TB/s (20 MB)**、**HBM: 1.5 TB/s (40 GB)**、**DRAM: 12.8 GB/s (>1 TB)**，底层是 Main Memory (CPU DRAM)。右侧是「即时执行的PyTorch (Eager PyTorch)」与「PyTorch JIT」：前者每个 operation 都是 “load input, compute, store output”，标 Slow!!；若能 combine kernels 会更快；JIT 侧写「算子融合是性能提升的关键」。

![20-38 内存层次带宽表与 Memory Access as a Bottleneck](../slides/04/04_0643_Memory_Access_as_a_Bottleneck.webp)

约 7:00–7:12，打开 `/08_access/03/main.cpp`。可以看清：

```text
__global__ void processArrayWithDivergence(int *data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (data[idx] % 2 == 0) {
            data[idx] = data[idx] * 2;
        } else {
            data[idx] = data[idx] + 1;
        }
    }
}

__global__ void processArrayWithoutDivergence(int *data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int isEven = !(data[idx] % 2);
        data[idx] = isEven * (data[idx] * 2) + (!isEven) * (data[idx] + 1);
    }
}
```

同一文件里还有 `mathKernelWithDivergence` 等（后续终端会跑到）。叠字：「同学们可以自己去线下」（可能被切）。

![08_access/03 有分支与无分支的 processArray 源码](../slides/04/04_0700_processArrayWithWithoutDivergence代码.webp)

约 7:33–7:50，`cd ../03`；`make`；`./main` 输出（按屏幕，单位是 milliseconds）：

```text
processArrayWithDivergence took 0.484864 milliseconds
processArrayWithoutDivergence took 0.481792 milliseconds
mathKernelWithDivergence took 0.190976 milliseconds
mathKernelWithoutDivergence took 0.190464 milliseconds
```

两组时间非常接近。叠字：「还是mathKernel」；「执行时间少一些」。

![08_access/03 现场四组 kernel 时间几乎打平](../slides/04/04_0733_Divergence对比运行时间.webp)

---

## 4. 非合并访问、HBM vs 片上内存、Tiling；第9章开篇（约 8:15–11:39）

约 8:15–9:35，PPT **21/38**。下页新出标题「**Memory Access – Data None Coalesced**」（按屏幕抄录，常见用语更像 Non-Coalesced）。可见：

- **数据的对齐合并访问**
- **非对齐、未合并的内存访问示例**
- **示例**，链接指向 `demo/08_access/01`

叠字依次为：「内存的访问速度提升」；「这些PPT的左侧给出了」；「内存墙问题的一个架构设计」；「更快但容量更小」；「如果每次从主机内存加载一个数据」；「连续多次的计算」；「必将大大提升」。

![21-38 Data None Coalesced：对齐合并与非对齐未合并](../slides/04/04_0815_Data_None_Coalesced.webp)

约 9:55，PPT 回到 **16/38**。叠字：「全局内存」。

约 10:12–10:23，PPT **22/38**。下页新出「**Direct Access HBM vs Privatized Access on Chip Memory**」：

- Direct Access HBM vs Use **thread stack space** → `08_access/05`
- Direct Access HBM vs Use **shared memory** → `08_access/06`

叠字：「**合并内存访问的示例代码**」。PPT 上的绿色链接是 `Inkstoneydz/mxmaca-courses-zju` 下的对应 demo 路径。

![22-38 HBM 直接访问对比 thread stack 与 shared memory](../slides/04/04_1012_Direct_Access_HBM_vs_Privatized.webp)

约 10:38–11:15，打开 `/08_access/01/main.cpp`，**本场没有编译运行**。可见：

```text
__global__ void copyDataNonCoalesced(float *in, float *out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] = in[(index * 2) % n];
    }
}

__global__ void copyDataCoalesced(float *in, float *out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] = in[index];
    }
}

const int n = 1 << 24; // Increase n to have a Larger
workLoad
```

注释跨行写作 “a Larger **workLoad**”（大小写按屏幕）。`main` 里使用 **`mcMallocManaged`**，启动参数：

```text
int blockSize = 128; // Define block size
// int blockSize = 1024; // change this when talking about occupancy
int numBlocks = (n + blockSize - 1) / blockSize;
copyDataNonCoalesced<<<numBlocks, blockSize>>>(in, out, n);
...
copyDataCoalesced<<<numBlocks, blockSize>>>(in, out, n);
```

随后 PPT **23/38**，下页新出「矩阵乘法 – Tiling」（TILE_SIZE / BLOCK_SIZE 示意图）。叠字：「的示例代码」（半句）。

![08_access/01 的非合并与合并拷贝核函数；本场未运行](../slides/04/04_1038_copyDataCoalesced代码.webp)

![拷贝核的启动配置，右侧已露出矩阵乘法 Tiling](../slides/04/04_1051_copy启动与矩阵乘法Tiling.webp)

约 11:26，PPT **24/38**。下页「**矩阵乘法实验**」。Why Tiling（瓦片技术）：

- 将大的问题或数据量分解为较小的子问题或子数据集，这些小块被称为「瓦片」
- 这样做的目的是提高数据局部性和缓存利用率，从而提高程序性能。

「实验」链接可见指向 `demo/11_torch/02`（以截图为准）。右侧表格列是 Block Size of Tile、Matrix Dimension、GPU time in ms、CPU time in ms；Block 取 8×8 / 16×16 / 32×32，矩阵维度包括 16×16、512×512、1024×1024 等组合。**GPU / CPU 时间格在画面上是空白**，本场没有现场填数，也没有跑 tiling 程序。叠字：「**矩阵乘法以及瓦片技术**」。

![24-38 矩阵乘法 Tiling 示意与空白实验时间表](../slides/04/04_1126_矩阵乘法以及瓦片技术.webp)

约 11:39，PPT 从 **24 跳到 26/38**（25 已是 24 的下页）。上页「**第9章：算法优化**」；下页「**并行规约**」：

- 规约是一类常见的并行算法，是其他高级算法中重要的基础算法
- 对传入的 N 个数据，使用一个二元的符合结合律的操作符由生成 1 个结果，故规约算法可表示为 \(\sum a_i = a_0 \oplus a_1 \oplus \cdots \oplus a_{N-1}\)（公式排版以截图为准）
- 这类操作包括取最小、取最大、求和、平方和、逻辑与/或、向量点积。
- **以处理 8 个元素为例，三种常用的规约操作方法的实现思路如图 8-17 所示**

图为三棵 reduction 树。

![26-38 第9章算法优化与并行规约三种思路](../slides/04/04_1139_第9章算法优化_并行规约.webp)

---

## 5. 并行规约现场：`09_algorithm/00`–`03`（约 11:39–16:32）

约 11:53–12:20，Jupyter 进入 `/demo/09_algorithm/`。左侧可见文件夹 **00、01、02、03、04、05、06、07、11、12、13、14、15**（列表中没有 08–10）。终端 `cd ../../09_algorithm`。PPT **27/38**，下页「**CPU并行规约**」，**CPU Recursive Reduce版本**，链接 `09_algorithm/00`。示意图用绿色方格逐步对半相加。示例代码（按屏幕）：

```text
int CPU_RecursiveReduce(int *data, int const size) {
    // terminate check
    if (size == 1) return data[0];
    // renew the stride
    int const stride = size / 2;
    // in-place reduction
    for (int i = 0; i < stride; i++) {
        data[i] += data[i + stride];
    }
    // call recursively
    return CPU_RecursiveReduce(data, stride);
}
```

叠字：「**给了三种常用的规约操作方法**」。

![09_algorithm 目录与 CPU Recursive Reduce 页](../slides/04/04_1208_CPU并行规约.webp)

约 12:44–12:57，PPT **28/38**。下页「**GPU并行规约 - 对数步长（成对方式）**」。**ReduceNeighbored 版本 (Mass wave divergence)**，链接 `09_algorithm/01`。紫色说明：

> 因为没有办法让所有的 block 同步，所以最后将所有 block 的结果返回 host 来进行串行计算，如下图所示

叠字：「可以通过这样一个递归函数」。

![28-38 ReduceNeighbored：成对对数步长，标注 Mass wave divergence](../slides/04/04_1244_GPU并行规约对数步长成对方式.webp)

约 13:23，在 `09_algorithm/00` 目录 `make` 后 `./main` 输出：

```text
Array Size : 268435456
CPU RecursiveReduce: 0.126566s
```

叠字：「我们以这个」。

![09_algorithm/00：Array Size 268435456，CPU RecursiveReduce 0.126566s](../slides/04/04_1323_CPU_RecursiveReduce时间.webp)

约 13:35–13:59，PPT **29/38**。下页对比 **ReduceNeighbored版本**（01）与 **GPU_ReduceNeighboredLess版本**（02）：

- ReduceNeighbored：`if (tid % (2 * stride) == 0)`。说明大意：第一次迭代只有偶数 ID 的线程执行了指令，但是所有线程都要被调度到了指令；第一次迭代，只有四分之一的 thread 是 active 的，因此所有 thread 仍然要被调度（完整句以截图为准）。
- ReduceNeighboredLess：`int index = 2 * stride * tid;` 因为步调变成了 2，下面的语句使用 block 的前半部分 thread 来执行求和：`if (index < blockDim.x)`。对一个有 512 个 thread 的 block 来说，前 4 个 wave 执行第一轮 reduction，剩下 4 个 wave 什么也不干；第二轮，前 2 个 wave 执行，剩下 6 个 wave 什么也不干。因此，**轮不存在 divergence 了（divergence 只发生在同一个 wave）**。最后一轮还是会导致 divergence，因为这个时候需要执行的 thread 已经凑不够一个 wave 了。

叠字：「这个是采用了成对方式的对数步长」；「所以最后将所有block的结果」。

![29-38 ReduceNeighbored 与 ReduceNeighboredLess 对比](../slides/04/04_1335_ReduceNeighbored与Less对比.webp)

约 14:22–15:02，`cd ../01/`；`make`；`./main` 输出：

```text
./main starting reduction at device 0 : Device 4019
Array Size : 268435456
grid 524288 , block 512
CPU ReduceNeighbored: 0.170902s
[reduceNeighbored]Kernel elapsed time is 170.832 ms
```

叠字：「是超过上一个CPU版本0.126秒」（0.170902s > 0.126566s）。随后 PPT **30/38**，下页新出「GPU并行规约 - 对数步长（交织方式）」Interleaved 版本（`09_algorithm/03`）。叠字：「然后这个子目录02尝试」。

![09_algorithm/01：Neighbored kernel 170.832 ms，CPU 0.170902s](../slides/04/04_1502_ReduceNeighbored运行时间.webp)

约 15:29–15:40，`cd ../02/`；`make`；`./main` 输出：

```text
Array Size : 268435456
grid 524288 , block 512
CPU ReduceNeighboredLess: 0.150613s
[reduceNeighboredLess]Kernel elapsed time is 150.534 ms
```

叠字：「和执行时间缩短到0.15秒」。

![09_algorithm/02：NeighboredLess kernel 150.534 ms](../slides/04/04_1540_ReduceNeighboredLess运行时间.webp)

约 15:55，PPT **31/38**。上页「**GPU并行规约 - 对数步长（交织方式）**」，**Interleaved版本**（`09_algorithm/03`）：

- 注意下面的语句，步调被初始化为 block 大小的一半：`for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)`
- 下面的语句使得第一次迭代时，block 的前半部分 thread 执行相加操作，第二次是前四分之一，以此类推：`if (tid < stride)`

下页仍在交织主题下给出 **Unrolling Loops版本**（`09_algorithm/04`）：

- loop unrolling 是用来优化循环减少分支的方法，该方法简单说就是把本应在多次 loop 中完成的操作，尽量压缩到一次 loop。
- 在经典的 reduceInterleaved 中，每个 block 处理一部分数据，我们把这数据称为 data block。
- Unrolling Loops 版本是 reduceInterleaved 的修正版本，每个 block 都是以两个 data block 作为源数据进行操作。
- 这是一种 cyclic partitioning，每个 thread 作用于多个 data block，并且从每个 data block 中取一个元素处理。
- 每个 thread 从相邻的 data block 中取数据，这一步实际上就是将两个 data block 规约成一个：`if (idx + blockDim.x < n) g_idata[idx] += g_idata[idx + blockDim.x];`
- 由于每个 block 处理两个 data block，所以需要调整 grid 的配置：`reduceUnrolling2<<<grid.x / 2, block.x>>>(d_idata, d_odata, size);`
- global array index 也要相应调整，因为相对之前的版本，同样的数据，我们只需要原来一半的 thread 就能解决问题。

叠字：「交替方式的」。

![31-38 Interleaved 与 Unrolling Loops 版本说明](../slides/04/04_1555_交替方式的_Unrolling_Loops.webp)

约 16:32，`cd ../03/`；`make`；`./main` 完整结果：

```text
Array Size : 268435456
grid 524288 , block 512
CPU ReduceInterleaved: 0.027992s
[reduceInterleaved]Kernel elapsed time is 27.919 ms
```

相对 02 的约 150.534 ms，交织版本明显下降。

![09_algorithm/03：Interleaved kernel 27.919 ms，CPU 0.027992s](../slides/04/04_1632_ReduceInterleaved运行时间.webp)

---

## 6. 更多 Unrolling；现场跑 `09_algorithm/04`（约 16:32–18:14）

约 16:45，PPT **32/38**。下页新出「**更多Unrolling Loops版本**」，列出 `09_algorithm/05`、`06`、`07` 的 Gitee 链接；右侧为深色「测试结果对比」终端截图（字很小，完整数字以 PNG 为准，**不臆造**，也不是本场终端跑出的结果）。叠字：「他对子目录03的代码进行优化」。

![32-38 更多 Unrolling Loops 版本链接与幻灯内测试对照](../slides/04/04_1645_他对子目录03的代码进行优化.webp)

约 **16:45–17:35** 出现约 50 秒的抓拍间隔：官方时间连续前进，未向前跳转。间隔结束后，终端已 `cd ../04/`、`make`、跑完 `./main` 的至少末尾部分。

约 17:35，叠字：「**然后是了子目录05、06、07**」（「是了」按屏幕）。该帧底部已被叠字挡住一部分。能看清的已是进入 04 目录、`make` 成功，以及后面的 Unrolling2 计时行；若同一次 `./main` 还先打印过不带 2 的 **ReduceUnrolling** 完整毫秒数，本场没有更清晰的单帧，**不臆造那些数字**。

![17:35 叠字然后是了子目录05、06、07；Unrolling 不带2的计时未完整露出](../slides/04/04_1735_然后是了子目录05_06_07.webp)

约 17:50–17:59，叠字「这页的PPT」。终端滚动后，在 `09_algorithm/04$` 提示符下可以完整读到：

```text
./main starting reduction at device 0 : Device 4019
Array Size : 268435456
grid 524288 , block 512
CPU ReduceUnrolling2: 0.016145s
[reduceUnrolling2]Kernel elapsed time is 16.054 ms
```

04 的 `./main` 很可能一次运行打印了多个版本，但本场清晰复核到的只有 **Unrolling2** 这一组。05、06、07 本场终端没有再进入。

![09_algorithm/04 清晰可见的 Unrolling2：kernel 16.054 ms](../slides/04/04_1759_ReduceUnrolling2运行时间.webp)

约 18:07，叠字：「包含了」。左侧文件树指针停在文件夹 14 上，提示可见 Name 14，Path `/mxmaca/demo/09_algorithm`（创建/修改时间以截图为准）。

---

## 7. Bank 冲突；共享内存 vs 全局内存（以幻灯为主，未现场再跑）（约 18:14–20:02）

约 18:14，PPT **33/38**。下页「**适配GPU的硬件行为：避免共享内存的存储体冲突（Bank冲突）**」。左右对比「**无Bank冲突的访问方式示例**」与「**有Bank冲突的访问方式示例**」，图中可见线性访问与交错访问一类示意（细部以截图为准）。**Bank 冲突相关程序本场没有在终端编译运行。**

![33-38 无 Bank 冲突与有 Bank 冲突的访问方式示例](../slides/04/04_1814_避免共享内存Bank冲突.webp)

约 18:20–19:24，PPT **34/38**。下页「**数据类型与Bank冲突示例**」：

- 左侧：`extern __shared__ char my_shared[];`，`foo = my_shared[baseIndex + threadIdx.x];`，标「**(1) 访问1字节的例子**」。Thread 0–7 分别对应 Bank 0–7，并一直画到 Thread 30–31 / Bank 31。
- 右侧：`extern __shared__ short my_shared[];`，同样按下标访问，标「**(2) 访问2字节的例子**」。相邻线程会落到同一或相隔的 Bank（可见 Bank 0、1、2、3、15、31 等，细部以截图为准）。

叠字依次为：「这个图是一个」；「可以是线性访问，也可以交叉访问」；「(每个线程)」；「这是一个包含bank冲突的」；「分别是访问  字节的一个例子」（中间数字/用词不够清晰，以屏幕为准）；「两个线程访问两个字节的例子」；「可以自行查看并进行性能测试」。

![34-38 用 char 与 short 共享数组说明 Bank 映射](../slides/04/04_1820_数据类型与Bank冲突示例.webp)

约 19:31–19:52，PPT **35/38**。下页「**GPU并行规约 - 共享内存 vs 全局内存**」。左右两张嵌在幻灯里的终端截图，标题分别为「**使用共享内存不同优化版本测试结果**」与「**使用全局内存不同优化版本测试结果**」。深色截图字很小，完整数字以相应 PNG 为准，**不臆造**，也不是本场终端跑出的结果。叠字：「给出了」；「共享内存不同优化版本」；「不同优化版本的测试结果」；「同学们线下自己去动手」。本场终端仍停在 `09_algorithm/04`，没有再跑这些对比，也没有进入 11–15。

![35-38 共享内存 vs 全局内存：幻灯内嵌的测试截图](../slides/04/04_1931_给出了_共享内存vs全局内存.webp)

---

## 8. 核函数优化方法总结、Thanks；官方结束（约 20:02–21:18）

约 20:02，PPT 从 **35 跳到 37/38**（36 已是 35 的下页「共享内存 vs 全局内存」）。上页「**MXMACA核函数优化方法总结**」；下页为 METAX「**Thanks**」结束页（科幻芯片背景）。叠字：「给出MXMACA核函数的」（后半句可能被切）。总结页正文（按屏幕转写）：

- **线程束分化 (wave divergence)**：尽量保证 **64** 个线程都走同样的分支，否则两个分支都会执行。
- **延迟隐藏 (latency hiding)**：需要有足够的 **blockDim** 供 AP 在陷入内存等待时调度到其他线程束。
- **寄存器打翻 (register spill)**：如果核函数用到很多局部变量（寄存器），则 blockDim 不宜太大。（「打翻」按屏幕抄录。）
- **内存合并访问 (coalesced access)**：当多个线程在 wave 中访问连续的全局内存地址时，硬件可以将这些访问合并为一个单一的内存事务，从而提高内存访问效率。
- **共享内存 (shared memory)**：全局内存比较低效，如果需要多次使用，可以先读到共享内存。
- **存储体冲突 (bank conflict)**：同一个 wave 中多个线程访问共享内存中隔 **32** 相等的地址会比较低效，可以把数组故意搞成不对齐的 **33** 跨步来避免。

![37-38 MXMACA核函数优化方法总结与 Thanks 页](../slides/04/04_2002_给出MXMACA核函数的_优化方法总结.webp)

约 20:18–21:07，仍停在 37/38 总结 + Thanks。叠字依次为：「**要有足够多的任务进行延时隐藏**」；「不会超过寄存器的一个资源上限」；「来提高内存访问的效率」；「进行性能优化」；「这里有些优化技巧」；「**可以把数组故意搞成不对齐的**」。20:02–20:18 间隔内若还有「给出MXMACA核函数的…」后半句，未单独截到。

![叠字：要有足够多的任务进行延时隐藏](../slides/04/04_2018_要有足够多的任务进行延时隐藏.webp)

![叠字：可以把数组故意搞成不对齐的](../slides/04/04_2107_可以把数组故意搞成不对齐的.webp)

约 21:18，叠字消失，画面停留在同一 37/38 总结页与 Thanks 页。终端仍在 `09_algorithm/04` 的 Unrolling2 结果处；左侧文件树可见 00–07、11–15。官方时间走到 **21:18**，进度条为 **21:18 of 21:18**，播放按钮标题变为 **Replay**。本场未再按播放，未点 Replay，也未进入第 5 讲。

![官方结束 21:18，Replay，停在总结页与 Thanks](../slides/04/04_2118_结束_Replay_Thanks.webp)

---

## 数字核对与口播勘误

本讲没有字幕，因此也没有逐字口播稿。烧录叠字视为画面上的讲解提纲。已经核对过的不一致如下。

1. **没有公开的 Part 3 / Part 4 PDF**，不能用 Part 1 / Part 2 的讲义补页。预期可能出现的叠字「涵盖Demo目录下的两个子目录」，在已保存的清晰帧里没有明确看到。现场实际用到的 Demo 子目录是 `08_access` 与 `09_algorithm`，但不把目录被用到写成该叠字出现过。
2. **双页视图跳号** 16→18、24→26、35→37：被跳过的奇数页已经作为上一帧的下页出现，不是缺失内容。
3. **抓拍间隔不是 seek**：0:28–0:51、1:04–1:23、1:38–1:58 可能漏掉短叠字；**16:45–17:35** 约 50 秒窗口里，`09_algorithm/04` 的开头以及不带 2 的 `ReduceUnrolling` 完整 kernel 毫秒数没有得到可复核的单帧，不臆造；**20:02–20:18** 可能切掉「给出MXMACA核函数的」后半句。
4. **现场计时以终端截图为准**，观课记录有几处与屏幕不符，一律改从截图：

   | 目录 | 屏幕可见结果 | 观课记录曾写作 |
   | --- | --- | --- |
   | `08_access/02` | VecAdd **0.718080 ms**，Coarsened **0.251136 ms** | 一致 |
   | `08_access/04` | blockSize=1 时 **41.802 ms**；计算器 **0.017 ms**；建议 blockSize=1024 时 **0.066 ms** | 一致 |
   | `08_access/03` | processArray **0.484864 / 0.481792 ms**；mathKernel **0.190976 / 0.190464 ms** | processArray 曾记成 0.454848 / 0.451392 ms |
   | `09_algorithm/00` | Array Size **268435456**，CPU RecursiveReduce **0.126566s** | 0.12666s |
   | `09_algorithm/01` | CPU **0.170902s**，`[reduceNeighbored]Kernel` **170.832 ms** | CPU 曾记成 0.170602s；kernel 名前曾写成 iReduceNeighbored |
   | `09_algorithm/02` | CPU **0.150613s**，`[reduceNeighboredLess]Kernel` **150.534 ms** | 数字一致；kernel 名前曾写成 iReduce… |
   | `09_algorithm/03` | CPU **0.027992s**，`[reduceInterleaved]Kernel` **27.919 ms** | 曾记成 0.027092s / 27.010 ms |
   | `09_algorithm/04` | 清晰可见 CPU ReduceUnrolling2 **0.016145s**，`[reduceUnrolling2]Kernel` **16.054 ms** | 17:35 曾另记 CPU ReduceUnrolling 0.027926s 及截断的 kernel 行，现有截图无法复核，不采用 |

   01–04 的 grid / block 在已读清的帧里都是 **grid 524288，block 512**，设备行为 **Device 4019**。
5. **只出幻灯或源码、本场未跑**：`08_access/01` 打开过 `main.cpp` 但没有 `make` / `./main`；「矩阵乘法实验」时间表是空表；`09_algorithm/05–07` 与 11–15 没有进入编译运行；Bank 冲突页与「共享内存 vs 全局内存」页上嵌在幻灯里的测试截图字很小，不把其中数字写成现场结果。
6. **排版与叠字（按屏幕，不改正文）**：页标题「Data **None** Coalesced」；时间开销页标题是 **Thomas** Rules of Thumb（经验法则），不是 Thumb Rules of Thumb；黄底一句把 latency hiding 写成 **latency hidden**；`08_access/01` 注释 “a Larger **workLoad**”；叠字「**Occupancy Calculated**的这个函数」；约 17:35「然后**是了**子目录05、06、07」；总结页「寄存器**打翻** (register spill)」。
7. **Wave Divergence 页**的示例标题仍写 “Vector addition with thread coarsening”，绿色链接却指向 `08_access/03`。
8. **内存金字塔**：SRAM 标注为 **19 TB/s (20 MB)**，HBM 为 **1.5 TB/s (40 GB)**，DRAM 为 **12.8 GB/s (>1 TB)**。观课记录曾把 19 TB/s 写到 GPU HBM 上，以屏幕为准。
9. **Bank 冲突数据类型页**左侧是 **`extern __shared__ char my_shared[]`**（访问 1 字节），右侧是 **`short`**（访问 2 字节）。观课记录曾写成 float 与 short。
10. ReduceNeighbored 页标注的是 **Mass wave divergence**，不是 Has wave divergence。
11. 编译命令在折行后可见 **`--maca-path=/opt/maca`**。设备名 **Device 4019** 与第 3 讲 `./query` 一致。

### 本讲终端亲眼跑到的例子

| 目录 | 关键点 | 亲眼见到的运行结果 |
| --- | --- | --- |
| `08_access/02` | `VecAdd` vs 粗化因子 2 的 `VecAddCoarsened`，`N=1024*1024`，`THREADS_PER_BLOCK 256` | 0.718080 ms → **0.251136 ms** |
| `08_access/04` | 初始 `<<<N, 1>>>` 对比 `mcOccupancyMaxPotentialBlockSize` 建议的 blockSize=1024 | 41.802 ms → 计算器 0.017 ms → **0.066 ms**；Test passed |
| `08_access/03` | 有/无分支的 `processArray` 与 `mathKernel` | 0.484864 vs 0.481792 ms；0.190976 vs 0.190464 ms，几乎打平 |
| `09_algorithm/00` | CPU RecursiveReduce | Array Size 268435456，**0.126566s** |
| `09_algorithm/01` | ReduceNeighbored，grid 524288，block 512 | CPU 0.170902s，Kernel **170.832 ms** |
| `09_algorithm/02` | ReduceNeighboredLess | CPU 0.150613s，Kernel **150.534 ms** |
| `09_algorithm/03` | ReduceInterleaved | CPU 0.027992s，Kernel **27.919 ms** |
| `09_algorithm/04` | 清晰可见的是 Unrolling2 | CPU 0.016145s，Kernel **16.054 ms** |

本场只在编辑器或幻灯上见到、**没有在终端运行**的包括：`08_access/01`、`08_access/05–06`，矩阵乘法 tiling / `11_torch/02` 实验表，`09_algorithm/05–07` 与 11–15，以及 Bank 冲突、共享内存 vs 全局内存页上的预印截图。

---

## 工程经验

以下只收本讲屏幕或上述对比里已经直接出现的要点，不另加发挥。

- 在深入 GPU 性能优化之前，先检查 **I/O 与数据获取**；GPU 计算里的重点常常是**内存访问**，而不只是「真正的」FLOPs。经验法则还包括：用 Roofline 作理论指导；利用率没有接近 100% 时继续增加可并行的工作；提高 occupancy；避免线程发散；少读少写全局内存；访问要**连续且对齐（coalesced）**；合理利用共享内存。
- **线程粗化（thread coarsening）**减少活跃线程、让每个线程处理更多元素，从而减少创建、销毁和调度开销。`08_access/02` 把粗化因子取 2：下标写成 `(blockIdx.x * blockDim.x + threadIdx.x) * 2`，同一线程写 `C[i]` 与 `C[i+1]`。现场 VecAdd 从 **0.718080 ms** 降到 **0.251136 ms**。
- 启动配置不要想当然用 `blockSize=1`。`mcOccupancyMaxPotentialBlockSize` 可以给出单个 AP 占用率较大时的 blockSize；本场系统建议 **1024**，kernel 从 **41.802 ms** 降到 **0.066 ms**。相关 API 可在 `/opt/maca/include/mc/mc_runtime_api.h` 里搜 “Occupancy”。
- **Wave 分化**：同一 64 线程的 wave 若走不同分支，两条路径都会执行。无分支写法可以把 `if/else` 改成算术选择，例如 `isEven * (x * 2) + (!isEven) * (x + 1)`。本场 `08_access/03` 的有分支与无分支几乎打平，不能把这一次结果推广成「无分支一定明显更快」。
- 合并访问时，半个 wave 视角下对齐访问可以是 1 次 L1、4 次 L2 就传完 128 字节；非合并则可能变成 32 次事务。`copyDataCoalesced` 用 `in[index]`；`copyDataNonCoalesced` 用 `in[(index * 2) % n]`。该例子本场只看了源码。片上还可以对比 thread stack（`08_access/05`）与 shared memory（`08_access/06`）。
- **Tiling（瓦片技术）**把大问题切成 TILE_SIZE / BLOCK_SIZE 的小块，目的是提高数据局部性和缓存利用率。「矩阵乘法实验」表本场是空的，没有现场数。
- 规约是一类满足结合律的二元运算（最小、最大、求和、点积等）。CPU 递归版本每次把步长减半、原地 `data[i] += data[i + stride]`。GPU 上若不能让所有 block 同步，最后还要把各 block 的部分和送回 host 做串行收尾。本场 Array Size 均为 **268435456**。
- **成对（neighbored）**步长用 `tid % (2 * stride) == 0` 时存在大量 wave divergence（幻灯写作 Mass wave divergence），现场 kernel **170.832 ms**，甚至慢于 CPU 递归的 **0.126566s**。**NeighboredLess** 让 block 前半部分线程干活，使 divergence 主要只出现在凑不齐一个 wave 的最后一轮，现场降到 **150.534 ms**。
- **交织（interleaved）**把 stride 初始化为 `blockDim.x / 2` 再右移，用 `if (tid < stride)` 让前半、再前四分之一参与，现场 kernel **27.919 ms**。
- **循环展开（unrolling）**把多次 loop 压到更少次 loop。Unrolling2 让每个 block 处理两个 data block，并把 grid 配成 `grid.x / 2`，现场清晰结果是 **16.054 ms**。更多展开版本在 05–07，本场只给出链接和幻灯对照，没有再跑。
- **Bank 冲突**：同一个 wave 里多个线程访问共享内存中隔 32 的地址会变慢。1 字节的 `char` 数组可以按线程号一对一落到 Bank 0–31；2 字节的 `short` 数组会改变映射。总结页还写：可以把数组故意搞成不对齐的 **33** 跨步来避免。需要足够的 blockDim 做**延迟隐藏**；局部变量（寄存器）太多则 blockDim 不宜太大，否则会 **register spill**（幻灯写作「寄存器打翻」）。
- 写作业或复现时，公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju ，本讲动手目录是 `demo/08_access` 与 `demo/09_algorithm`。计时以自己机器上的终端为准；幻灯里嵌的测试截图和空表都不是本场现场结果。
