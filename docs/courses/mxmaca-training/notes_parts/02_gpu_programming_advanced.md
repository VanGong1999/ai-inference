# 第 2 讲：GPU编程进阶

- **课程**：启悟微课程《GPU编程与性能优化》（沐曦）
- **讲次标题**：GPU编程进阶（课程路线图作「基于MXMACA的GPU编程进阶」）
- **官方时长**：31:03
- **播放地址**：https://course.qiwoo.edu.cn/ui/course/bdf0b948-9f43-4e6c-b4c7-c4314edbae0b/bf6681e8-9de4-4717-b68c-8285b4d8063d/video
- **开源讲义与示例**：https://gitee.com/Inkstoneydz/mxmaca-courses-zju（第 1 讲课堂给出的公开仓库；本讲对应 `doc/GPU_Programming_with_MXMACA_Part_2.pdf`，动手目录主要是 `demo/03_array`、`demo/04_sugar`、`demo/07_atomic`；`demo/05_math` 与 `demo/06_thrust` 只在幻灯和目录树中出现，本场终端没有编译运行）

## 阅读说明

本讲录像**全程没有可用字幕**。下面只依据屏幕上实际出现的 PPT 正文、示例代码、终端输出，以及讲师写在画面上的手写批注来整理，**不补写、不转述口播**。个别手写或小字在观课时尚标过「以屏幕为准」的，这里仍保持同一谨慎态度，并以截图为准。公开 PDF 仅用来把同一页上已经出现的小字抄录得更准确；若手写、现场源码或终端输出与 PDF 不一致，**以屏幕为准**。

录像是桌面录屏。左侧是 OpenHydra 上的 JupyterLab 与终端（开场地址栏可见 `140.207.205.69:31843`，工作目录在 `~/notebook/mxmaca` 一带，提示符主机名形如 `root@openhydra-deploy-yandezheng-84d5bbdb6c-27tng`），右侧是 PowerPoint「GPU Programming with MXMACA Part 2」，计数约 **54** 页。开场缩放约 **57%**，经常上下同时露出相邻两页。终端先执行 `export PS1="\u@metax:\w\$ "`，之后提示符变为 `root@metax:~/notebook/mxmaca...`。

约 **14:01** 起，录屏桌面布局本身发生变化：Jupyter 地址栏端口可见 **32554**，PPT 常改为约 **40%** 缩放并两页叠放，任务栏时钟也跳变。官方播放器时间是连续的，并非拖动进度条跳过。后段个别帧里 PPT 缩放又可见 **60%**。

官方进度走到 **31:03 / 31:03** 结束，播放按钮变为 Replay。结束时演示文稿约 **54/54**，停在课后 `atomicCAS` / float 原子加法说明与 **Thanks** 页。本场实际以 **1.0x** 观看。

课堂后段 PPT 常以 40% 双页视图快速翻过。下列页号在短窗口内没有得到清晰、可完整转写的单页画面（约数）：**18–20、22–23、25、27、29–30、32–34、36–39**，以及后段大约 **42–43、45、47–49、51–52**。这些页只记录当时看得见的标题或残句，**不根据公开 PDF 把未看清的内容补写成已讲授**。


---

## 1. 开场：Part 2 标题、doc 与 demo 目录（约 0:00–1:23）

约 0:00–0:02，演示文稿约 **1/54**（约 57% 缩放）。上半是 METAX 封面 **「GPU Programming with MXMACA」** / **Part 2**；下半是目录页 **「WHAT IS MXMACA?」**，可见大类：

- **MXMACA Architecture**
- **MXMACA C++**
- **学习MXMACA编程的前置条件**

对照同一页公开 PDF，三条细目与第 1 讲开篇相同：GPU 异构并行计算系统原理与加速通用计算编程模型；基于行业标准接口扩展、支持标准 C++ 并进行拓展、用于管理设备与内存的简洁 API；先修条件包括学过 C/C++（以及 Python, Fortran, Matlab, etc）、理解 `malloc`/`free` 之类的概念、使用过 Linux 环境和一些基本的 Linux 命令。

Jupyter 根目录 `/mxmaca/` 可见：`demo`、`doc`、`homework`、`mxmaca-cours…`、`LICENSE`、`README.md`。终端先出现完整主机名提示符，随后改写 PS1：

```text
root@openhydra-deploy-yandezheng-84d5bbdb6c-27tng:~/notebook/mxmaca#
export PS1="\u@metax:\w\$ "
root@metax:~/notebook/mxmaca$
```

![Part 2 标题页与 WHAT IS MXMACA](../slides/02/02_0002_title_part2_mxmaca_root.webp)

约 0:10，左侧进入 `/mxmaca/doc/`，可见若干「GPU Program…」文档条目。手写批注：

> 本小节教学视频继续讲述doc目录下

![doc 目录与「继续讲述doc目录下」手写](../slides/02/02_0010_doc_dir_continue_note.webp)

约 0:22，进入 `/mxmaca/demo/`，目录树可见：`00 hello`、`01 thread`、`02 memory`、`03 array`、`04 sugar`、`05 math`、`06 thrust`、`07 atomic`、`08 access`、`09 algorithm`、`10 debug`、`11 torch`，以及 `include`。手写：

> 涵盖

![demo 目录树与手写「涵盖」](../slides/02/02_0022_demo_dirs_涵盖.webp)

约 0:38–0:58，指针或高亮依次经过 **`04 sugar`、`05 math`、`07 atomic`** 一带。这只是在目录树上预览本讲后面会涉及的章节目录；当时**没有进入这些目录去做实验**。`07 atomic` 处出现手写，可见的完整字是：

> 07

![目录树高亮 07 atomic 与手写「07」](../slides/02/02_0058_07_atomic_handwriting.webp)

约 1:08–1:12，又出现不完整的手写片段：**并理解GPU编程中**；**解决一些潜在的功能**。均未在屏幕上留下可完整转写的长句。

---

## 2. 第3章：数组；分配数组（约 1:24–3:25）

约 1:24，演示文稿约 **5/54**。上半仍可见 CPU/GPU 平台与 **「I/O between CPU and GPU」** 一类框图（上一页的典型范式，本场是从 1/54 较快翻到 5/54 后露出来的，没有单独把第 3–4 页讲完整）；下半是章节页 **「第3章：数组」**。侧栏此前高亮过 `07 atomic`，随即回到数组演示。

![第3章：数组（5/54，上页为 I/O 框图）](../slides/02/02_0124_ch3_数组_title.webp)

约 1:31，同一计数下画面变为：上半 **「第3章：数组」**，下半新标题 **「分配数组」**。要点（按可见正文）：

- 如 `malloc` 一样，可以用 **mcMalloc** 配合 `n * sizeof(int)`，分配一个大小为 n 的数组。这样就会有 n 个连续的 int 数据排列在内存中。`arr` 则是指向其起始地址；然后把 `arr` 指针传入 kernel，即可在里面用 `arr[i]` 访问它的第 i 个元素。
- 然后因为我们用的统一管理内存（**managed**），所以同步之后 **CPU 也可以直接读取**。

右侧示例代码指向 `demo/03_array/01` 一带：`#include <cstdio>`、`<mc_runtime.h>`、`"helper_maca.h"`；`__global__ void kernel` 里用 `for` 循环执行 `arr[i] = i`；`main` 中 `checkMacaErrors(mcMallocManaged(&arr, n * sizeof(int)))`，启动 **`kernel<<<1, 1>>>(arr, n)`**，`checkMacaErrors(mcDeviceSynchronize())` 后打印，最后 `mcFree(arr)`。也就是说，**幻灯正文写的是 `mcMalloc`，右侧示例实际调用的是 `mcMallocManaged`**。PPT 代码里的 `n` 以该页为准；现场 01 后来用的是 **`int n = 32;`**。手写：

> 首先

![分配数组：正文写 mcMalloc，代码用 mcMallocManaged](../slides/02/02_0131_分配数组_mcMalloc.webp)

约 1:40–3:12，Jupyter 进入 `/demo/03_array/`，可见子目录 **01–07**。期间多为写了又擦掉的手写残句，包括：**来做一些实验**、**但掌握**、**现代的一些**、**平均大**、**这在DeepSeek**（后接笔画未写完）、随后只留下 **20%**、**这可能导致**、**教学视**，以及约 3:01 较完整的一句：

> 讲述的线程管理和多维索引计算

这些字出现在「第3章：数组 / 分配数组」页上方，没有留下可完整转写的长句，故不补全。

约 3:12，演示文稿约 **6/54**。上半仍是「分配数组」；下半新标题 **「多个线程，并行地给数组赋值」**：

- 刚刚的 `for` 循环是串行的。我们可以把数组长度调为 n，然后用 **`threadIdx.x`** 作为 i 索引，这样就实现了每个线程负责给数组中一个元素的赋值。

右侧代码改为 `int i = threadIdx.x; arr[i] = i;`，启动配置为 **`kernel<<<1, n>>>`**。

![多个线程，并行地给数组赋值](../slides/02/02_0312_多个线程并行给数组赋值.webp)

---

## 3. 演示 03_array/01（串行 <<<1,1>>>）与 02（threadIdx）（约 3:25–7:46）

约 3:25–4:13，进入 `03_array/01`，左侧文件树可见 `main`、`main.cpp`、`Makefile`。手写提到 **设备显存分配的一个接口**、**mcMallocManaged**。终端 `cd` 进入该目录后 `ls`、`cat main.cpp`、`make`。

约 4:21–4:32，01 的现场源码要点：

- 核函数用**串行**循环：`for (int i = 0; i < n; i++) arr[i] = i;`
- 启动配置是 **`kernel<<<1, 1>>>(arr, n);`**，即只有一个线程在 GPU 上把整个数组写完
- 现场 **`int n = 32;`**
- 分配仍是 `checkMacaErrors(mcMallocManaged(&arr, n * sizeof(int)))`，同步用 `mcDeviceSynchronize()`，最后 `mcFree(arr)`

`make` 展开的编译行与第 1 讲相同：

```text
/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca
```

`./main` 打印 `arr[0]: 0` 一直到 `arr[31]: 31`，结果正确。

![03_array/01：cat 源码并 make](../slides/02/02_0421_cat_main_make.webp)

![03_array/01：输出从下标 0 到 31](../slides/02/02_0432_main_output_arr0_31.webp)

约 4:47–5:57，手写残句：**接下来我们看这**、**看一下代码它主要的变**、**在01里面是**、**这其实就是完成了GPU**。随后 `cd` 到 02。

约 5:57–6:40，`03_array/02`：`ls` 同样是 Makefile / main.cpp。`cat main.cpp` 可见（头文件为 `<cstdio>`、`<mc_runtime.h>`、`"helper_maca.h"`）：

```cpp
__global__ void kernel(int *arr, int n) {
  int i = threadIdx.x;
  arr[i] = i;
}

int main() {
  int n = 32;
  int *arr;
  checkMacaErrors(mcMallocManaged(&arr, n * sizeof(int)));

  kernel<<<1, n>>>(arr, n);

  checkMacaErrors(mcDeviceSynchronize());
  for (int i = 0; i < n; i++) {
    printf("arr[%d]: %d\n", i, arr[i]);
  }

  mcFree(arr);
  return 0;
}
```

与 01 的关键差别是：去掉了核函数里的串行 `for`，改用 **`threadIdx.x` 作为下标**，并把启动配置改成 **`kernel<<<1, n>>>`**，让 n 个线程各写一个元素。运行结果同样是 `arr[0]`…`arr[31]` 正确。手写残句：**核函数这个代码的**。约 7:26 高亮过 `n = 32`。约 7:46 手写残句：**那个显存的位置进**。

![03_array/02：同样打印到下标 31](../slides/02/02_0606_02_ls_main_same_output.webp)

![03_array/02：threadIdx 与 <<<1, n>>> 源码](../slides/02/02_0640_02_cat_main_threadIdx.webp)


---

## 4. 网格跨步循环；03_array/03（n=7，4 线程）；04 的全局下标与边角料（约 7:46–10:54）

约 8:02，演示文稿约 **7/54**。上半仍是多线程赋值；下半新标题 **「小技巧：网格跨步循环（grid-stride loop）」**：

- 无论调用者指定了多少个线程（`blockDim`），都要自动根据给定的 n 区间循环，不会越界，也不会漏掉几个元素。
- 这样一个 `for` 循环非常符合 CPU 上常见的 parallel for 的习惯，又是自动匹配不同的 `blockDim`，看起来非常方便。

右侧代码形状为：

```cpp
for (int i = threadIdx.x; i < n; i += blockDim.x) {
  arr[i] = i;
}
```

启动示例是 **`kernel<<<1, 4>>>(arr, n)`**，`n = 7`。此时终端仍停在已 `cat` 完的 02 源码。手写稍后有残句：**可以很**、**GPU编程领域比较**。

![小技巧：网格跨步循环（grid-stride loop）](../slides/02/02_0802_grid_stride_loop.webp)

约 8:46–8:57，`cd` 到 `03_array/03`。现场源码用网格跨步循环，**`int n = 7;`**，启动 **`kernel<<<1, 4>>>(arr, n)`**。`make` 后 `./main` 输出：

```text
arr[0]: 0
arr[1]: 1
arr[2]: 2
arr[3]: 3
arr[4]: 4
arr[5]: 5
arr[6]: 6
```

4 个线程、跨步为 `blockDim.x = 4`，因此线程 0 写 0 和 4，线程 1 写 1 和 5，线程 2 写 2 和 6，线程 3 写 3；`i < 7` 时停止。这与后文「7 / 4 = 1」的整数除法例子相呼应：如果不用跨步、只启动 `n/nthreads` 个块，就会漏掉余下的元素。

![03_array/03：n=7，<<<1,4>>>，输出 0–6](../slides/02/02_0857_03_grid_stride_n7_block4.webp)

约 9:08，演示文稿约 **8/54**。下半新标题 **「从线程到线程块」**：

- 核函数内部，用之前说到的 `blockDim.x + blockIdx.x + threadIdx.x` 来获取线程在整个网格中编号。
- 外部调用者，则是根据不同的 n 决定线程块的数量（`gridDim`），而每个线程块具有的线程数量（`blockDim`）则是固定的 128。
- 因此，我们可以用 `n / 128` 作为 `gridDim`，这样总的线程数刚好的 n，实现了每个线程负责处理一个元素。

这里有两处需要按屏幕如实记下：

1. **幻灯正文把公式写成了加号** `blockDim.x + blockIdx.x + threadIdx.x`；**右侧示例代码仍是乘法** `int i = blockDim.x * blockIdx.x + threadIdx.x;`。以代码和第 1 讲已经出现的全局编号公式为准。
2. 正文有「刚好的 n」这样的用词，按屏幕抄录。

右侧代码指向 `demo/03_array/04`：`int n = 65536;`，`int nthreads = 128;`，**`int nblocks = n / nthreads;`**（这里还没有向上取整），`kernel<<<nblocks, nthreads>>>(arr, n);`。手写残句：**的线程管理一个动态**。

![从线程到线程块：正文加号与代码乘法并存](../slides/02/02_0908_从线程到线程块.webp)

约 9:44，终端 `cd ../04`，`cat main.cpp`。现场源码与幻灯一致：单次写入、无跨步循环，**`n = 65536`**，`nthreads = 128`，`nblocks = n / nthreads`（**无向上取整**）。65536 刚好是 128 的整数倍，所以这一次看起来没有问题。

![03_array/04：cat，n=65536，nblocks = n / nthreads](../slides/02/02_0944_04_cat_main_n65536.webp)

约 10:29，`make` 后 `./main` 打印到 **`arr[65535]: 65535`**，看起来是对的。

![03_array/04：n=65536 时打印到下标 65535，结果正确](../slides/02/02_1029_04_main_output_arr65535.webp)

约 10:42–10:54，用编辑器把 **`n` 改成 655** 再编译运行。655 / 128 = 5（向下取整），只启动 5 个线程块、共 640 个线程，合法下标 0…639 被赋值，从 640 起没有被核函数写过。尾部变为：

```text
arr[639]: 639
arr[640]: 4
arr[641]: 5
arr[642]: 1
arr[643]: 0
arr[644]: 1
arr[645]: 0
arr[646]: 0
arr[647]: 0
arr[648]: 0
arr[649]: 0
arr[650]: 911892224
arr[651]: 1852990827
arr[652]: 1766878309
arr[653]: 1516175465
arr[654]: 1910924906
```

`arr[639]` 之前正确（`5 * 128 = 640`）。自 `arr[640]` 起出现未初始化的垃圾值。这就是「不是 128 的整数倍」时，少启动的那些元素没有被赋值。注意：幻灯后文举例用的是 **`n = 65535`、余 127 个元素**；**现场把 n 改成了 655**，未覆盖的是 640–654（15 个元素）。

![把 n 改成 655 后，从下标 640 起出现垃圾](../slides/02/02_1054_04_n655_tail_garbage.webp)

---

## 5. 边角料难题与天花板除法；06 修复；完整网格跨步（约 11:22–13:50）

约 11:22–11:49，演示文稿约 **9–10/54**。先是 **「边角料难题」**：

- 但这样的话，n 只能是的 128 的整数倍，如果不是就会漏掉最后几个元素。
- 主要是 C 语言的整数除法 `n / nthreads`，他是向下取整的，比如 **7 / 4 = 1**。
- 比如 n 为 **65535**，那么最后 **127** 个元素是没有赋值的。

该页右侧示例代码仍写着 `int n = 65536;`，紫色样例输出却从 `arr[65408]` 起变成 0——正文举例是 65535，代码框仍是 65536，三者并不对齐。与现场也不一致：演示用的是 **n = 655**。手写残句可见「用」一类未写完的字。

![边角料难题：n 必须是 128 的整数倍](../slides/02/02_1122_边角料难题.webp)

紧接着是 **「解决边角料难题」**：

- 解决方法就是：采用向上取整的除法。
- 可是 C 语言好像没有向上取整的除法这个运算符？没关系，用这个式子即可：
  - **`(n + nthreads - 1) / nthreads`**
  - 例如：`(7 + 3) / 4 = 2`，`(8 + 3) / 4 = 2`。
- 由于向上取整，这样会多出来一些线程，因此要在 kernel 内判断当前 i 是否超过了 n，如果超过就要提前退出，防止越界。

同一页右侧示例代码（红线标出）却写成了：

```cpp
int i = blockDim.x * blockIdx.x + threadIdx.x;
if (i > n) return;
arr[i] = i;
// ...
int n = 65535;
int nthreads = 128;
int nblocks = (n + nthreads + 1) / nthreads;
```

也就是说：**幻灯文字公式和例子用的是减 1** `(n + nthreads - 1)`，**同一页右侧代码写的是加 1** `(n + nthreads + 1)`，越界判断是 **`if (i > n) return;`**，不是更常见的 `if (i >= n)`。

![解决边角料：文字公式是减 1，右侧代码是加 1](../slides/02/02_1149_解决边角料难题.webp)

约 12:13–13:09，进入 `03_array/06`（`cd ../06`，`rm main`，`cat main.cpp`，`make`）。现场 `cat` 出的源码是：

```cpp
__global__ void kernel(int *arr, int n) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i > n) return;
  arr[i] = i;
}

int main() {
  int n = 655;
  int *arr;
  checkMacaErrors(mcMallocManaged(&arr, n * sizeof(int)));

  int nthreads = 128;
  int nblocks = (n + nthreads + 1) / nthreads;
  kernel<<<nblocks, nthreads>>>(arr, n);

  checkMacaErrors(mcDeviceSynchronize());
  for (int i = 0; i < n; i++) {
    printf("arr[%d]: %d\n", i, arr[i]);
  }

  mcFree(arr);
  return 0;
}
```

现场做了两处改动，需要逐字跟屏幕而不是跟幻灯文字或公开仓库默认值：

- **`n` 改成了 655**（幻灯示例是 65535）。
- 天花板公式跟的是**右侧示例代码的加 1**，即 **`(n + nthreads + 1) / nthreads`**，而不是同一页文字里的减 1。对这个特定的 `n = 655`、`nthreads = 128`，加 1 和减 1 都得到 `nblocks = 6`（768 个线程），所以后面的输出看起来都被修好了；两个式子并不是对一切 n 都等价。
- 越界判断仍是 **`if (i > n) return;`**。当 `n = 655` 时，合法下标是 `0..654`；`i == 655` 不会被 `i > n` 拦住，存在越界写入风险。

`make` 仍展开为同一条 `mxcc` 编译行。`./main` 尾部变为：

```text
arr[639]: 639
arr[640]: 640
arr[641]: 641
...
arr[654]: 654
```

不再是垃圾。

![03_array/06：现场 n=655，公式为加 1，判断为 i > n](../slides/02/02_1250_06_cat_make_ceiling.webp)

![03_array/06：修好后打印到下标 654 为 654](../slides/02/02_1309_06_main_output_fixed.webp)

约 13:24，演示文稿约 **11/54**。下半 **「网格跨步循环：应用于线程和线程块一起上的情况」**：

- 网格跨步循环实际上本来是这样，利用扁平化的线程数量和线程编号实现动态大小。
- 同样，无论调用者指定每个线程块多少线程（`blockDim`），总共多少线程块（`gridDim`），都能自动根据给定的 n 区间循环，不会越界，也不会漏掉几个元素。
- 这样一个 for 循环非常符合 CPU 上常见的 parallel for 的习惯，又能自动匹配不同的 `blockDim` 和 `gridDim`，看起来非常方便。

代码红框形状（指向 `demo/03_array/07`，启动示例为 `kernel<<<32, 128>>>(arr, n)`，`n = 65536`）：

```cpp
for (int i = blockDim.x * blockIdx.x + threadIdx.x;
     i < n; i += blockDim.x * gridDim.x) {
  arr[i] = i;
}
```

此时终端已停在 `03_array/06` 的正确输出上；**`03_array/05` 和 `07` 只在目录树中出现，本场没有在终端里编译运行。** 约 13:38–13:50 手写残句：**符合CPU上常见的**、**grid的**。

![完整网格跨步：i += blockDim.x * gridDim.x](../slides/02/02_1324_grid_stride_with_blocks.webp)


---

## 6. 第4章 C++ 封装；MacaAllocator 与 04_sugar/01（约 14:01–16:04）

约 14:01，录屏桌面布局变化（端口、缩放、时钟），官方时间连续。PPT 出现章节页 **「第4章：C++ 封装」**。

![第4章：C++ 封装](../slides/02/02_1401_ch4_C++封装_title.webp)

约 14:23–14:47，先是 **「std::vector 的秘密：第二模板参数」**：

- 你知道吗？`std::vector` 作为模板类，其实有两个模板参数：`std::vector<T, AllocatorT>`。
- 那为什么我们平时只用了 `std::vector<T>` 呢？因为第二个参数默认是 `std::allocator<T>`，也就是 `std::vector<T>` 等价于 `std::vector<T, std::allocator<T>>`。
- `std::allocator<T>` 的功能是负责分配和释放内存，初始化 T 对象等等。他具有如下几个成员函数：
  - `T *allocate(size_t n)`：分配长度为 n、类型为 T 的数组，返回其起始地址
  - `void deallocate(T *p, size_t n)`：释放长度为 n、起始地址为 p、类型为 T 的数组

手写：**也就是分配和释放**。

然后是 **「抽象的 std::allocator 接口」**（约 14:47 末条未完全露出，21:06 帧较完整）：

- `vector` 会调用 `std::allocator<T>` 的 `allocate`/`deallocate` 成员函数，他又会去调用标准库的 `malloc`/`free` 分配和释放内存空间（即他分配是给 CPU 内存）。
- 我们可以自己定义一个和 `std::allocator<T>` 一样具有 `allocate`/`deallocate` 成员函数的类，这样就可以「骗过」vector，让他不是在 CPU 内存中分配，而是在 MACA 的统一管理内存（managed memory）上分配。
- 实际上这种「骗」来**魔改**类内部行为的操作，正是现代 C++ 的 **concept** 思想所在。因此替换 allocator 实际上是标准库允许的，因为他提升了标准库的**泛用性**。

Jupyter 切到 `04_sugar`，树可见 **01–08**。

![抽象的 std::allocator 接口与 MacaAllocator 示例](../slides/02/02_1447_抽象的std_allocator接口.webp)

约 14:55–15:56，`cd` 到 `04_sugar/01`，`ls` 后 `cat main.cpp`。现场可见的核心代码：

```cpp
template <class T>
struct MacaAllocator {
  using value_type = T;

  T *allocate(size_t size) {
    T *ptr = nullptr;
    checkMacaErrors(mcMallocManaged(&ptr, size * sizeof(T)));
    return ptr;
  }

  void deallocate(T *ptr, size_t size = 0) {
    checkMacaErrors(mcFree(ptr));
  }
};

__global__ void kernel(int *arr, int n) {
  for (int i = blockDim.x * blockIdx.x + threadIdx.x;
       i < n; i += blockDim.x * gridDim.x) {
    arr[i] = i;
  }
}

int main() {
  int n = 65536;
  std::vector<int, MacaAllocator<int>> arr(n);

  kernel<<<32, 128>>>(arr.data(), n);

  checkMacaErrors(mcDeviceSynchronize());
  for (int i = 0; i < n; i++) {
    printf("arr[%d]: %d\n", i, arr[i]);
  }

  return 0;
}
```

手写：**分配 mcMallocManaged**、**主程序就可以 vector**。要点是：自定义分配器在 `allocate` 里调用 **`mcMallocManaged`**，在 `deallocate` 里调用 **`mcFree`**，然后把 `std::vector<int, MacaAllocator<int>>` 当作普通 vector 来用，核函数通过 **`arr.data()`** 拿到指针。启动配置是 **`kernel<<<32, 128>>>`**，核函数本身已写成带 `gridDim` 的网格跨步循环。`make` 后运行，尾部 **`arr[65501]: 65501` … `arr[65535]: 65535`**，正确。

之后终端提示符停在 `.../04_sugar/01$`，直到本讲后半仍常显示这段输出。**`04_sugar/02`–`08` 只在目录树中可见，本场没有在终端里编译运行。** 约 16:04 手写残句：**方式来完成C++的**。

![04_sugar/01：MacaAllocator 源码](../slides/02/02_1501_04_sugar_01_MacaAllocator.webp)

![04_sugar/01：输出到下标 65535 为 65535](../slides/02/02_1556_04_sugar_01_output_arr65535.webp)

---

## 7. 锁页内存与统一寻址内存（UAM）（约 16:21–19:26）

约 16:21 起，左侧或叠加窗口给出标题 **「CPU和GPU的数据交互」**：

- **CPU锁页内存（Pinned memory）：禁止CPU页交换**
  - faster Host↔Device copies
  - memcopies asynchronous with CPU
  - memcopies asynchronous with GPU
- **CPU锁页内存使用方式**
  - `mcMallocHost` / `mcFreeHost` : instead of malloc / free or new / delete
  - `mcHostRegister` / `mcHostUnregister`: pin regular memory (e.g. allocated with malloc) after allocation
- **GPU设备内存使用方式**
  - `mcMalloc` / `mcFree` : allocate device memory / free device memory

图示对比：

- **Pageable Data Transfer**：Host 的 Pageable Memory 先到临时的 Page-Locked Memory，再送到 Device Global Memory (HBM)
- **Pinned Data Transfer**：Host 的 Page-Locked Memory 直接与 Device Global Memory (HBM) 互拷

手写多帧、常擦掉，残句一并记下：**我们需要GPU的**、**随后**、**可能**、**给的已经是一个CPU锁页内存**、**CPU锁页内存使用的方式**、**和mcFreeHost**、**另一种是先**、**CPU锁页内存**、**用完再用函**、**通常使用的是**。本页只在幻灯上出现，**没有对应的现场编译运行**。

![CPU 锁页内存的两种使用方式](../slides/02/02_1740_CPU锁页内存使用的方式.webp)

约 18:41，标题 **「统一寻址内存（Unified Addressing Memory，UAM）技术」**。注意幻灯用的是 **Addressing / 寻址**，不是常见缩写 UVA。

- 统一系统中所有 GPU 和 CPU 的内存，可以用相同的内存地址在 CPU 和 GPU 上访问
- 使用方式：`mcMallocManaged` instead of `mcMalloc`（**二种方式分配的设备内存都使用 `mcFree` 进行释放**）
- 好处：简化了编程模型：程序员不需要在 GPU 和 CPU 之间手动管理数据的复制，简化了数据传输的过程。

图示：

- **不采用UAM技术**：开发者管理多个独立的内存池（CPU System Memory / GPU0 Global Memory / GPU1 Global Memory）
- **采用UAM技术**：开发者使用单个系统管理的内存池（Unified Addressing Memory, A Pool of Managed Memory, Shared by GPU and CPU）

其后手写：**和CPU的内存**、**手动管理数据的复制**、**也提高了GPU编程的效率**。约 19:26 还有一处手写，笔画看起来是：

> 统一选址

与幻灯正文的「统一**寻址**」用字不同，两者并存，不以一方改正另一方。叠加页约在 19:41 前关掉，回到仍停在 `04_sugar/01` 的终端输出。

![统一寻址内存（UAM）技术](../slides/02/02_1841_统一寻址内存_UAM.webp)

![手写看起来像「统一选址」](../slides/02/02_1926_统一选址.webp)

---

## 8. 避免零初始化、模板核函数、函子与捕获（约 20:23–22:11）

约 20:23–20:31，手写残句：**可以自行根据**、**替换成如果是想用**。

约 21:06，演示文稿约 **15/54**。上半仍是「抽象的 std::allocator 接口」；下半 **「进一步：避免初始化为0」**：

- `vector` 在初始化的时候（或是之后 resize 的时候）会调用所有元素的无参构造函数，对 int 类型来说就是零初始化。然而这个初始化会是在 **CPU 上**做的，因此我们需要禁用他。
- 可以通过给 allocator 添加 **`construct`** 成员函数，来**魔改** vector 对元素的构造。默认情况下他可以有任意多个参数，而如果没有参数则说明是无参构造函数。
- 因此我们只需要判断是不是有参数，然后是不是传统的 C 语言类型（plain-old-data），如果是，则跳过其无参构造，从而避免在 CPU 上低效的零初始化。

右侧红框中的 `construct` 形状（路径指向 `demo/04_sugar/02`）为：

```cpp
template <class ...Args>
void construct(T *p, Args &&...args) {
  if constexpr (!(sizeof...(Args) == 0 && std::is_pod_v<T>))
    ::new((void *)p) T(std::forward<Args>(args)...);
}
```

手写：

> 如何避免这个初始化为

（末字被画面裁切。）该示例**没有在本场终端运行**。

![进一步：避免初始化为0，以及 construct 红框](../slides/02/02_2106_避免初始化为0.webp)

约 21:22，演示文稿约 **16–17/54**。**「进一步：核函数可以是一个模板函数」**：

- 刚刚说过 MXMACA 的优势在于对 C++ 的完全支持。所以 `__global__` 修饰的核函数自然也是可以为模板函数的。
- 调用模板时一样可以用自动参数类型推导，如有手动指定的模板参数（**单尖括号**）请放在**三重尖括号的前面**。

示例形状：`template <int N, class T> __global__ void kernel(T *arr)`，调用写成 **`kernel<n><<<32, 128>>>(arr.data());`**（`n` 为 `constexpr`，模板参数放在 `<<<...>>>` 前面）。路径指向 `04_sugar/03`，同样未见现场运行。

![核函数可以是一个模板函数](../slides/02/02_2122_核函数可以是模板函数.webp)

约 21:48，**「进一步：核函数可以接受函子（functor），实现函数式编程」**。注意三点：

1. 这里的 `Func` **不可以是 `Func const &`**，那样会变成一个指向 **CPU 内存地址的指针**，从而出错。所以 CPU 向 GPU 的传参必须**按值传**。
2. 做参数的这个函数必须是一个有着成员函数 **`operator()`** 的类型，即 functor 类，而不能是独立的函数，否则报错。
3. 这个函数必须标记为 **`__device__`**，即 GPU 上的函数，否则会变成 CPU 上的函数。

示例里 `MyFunctor` 的 `operator()` 是 `__device__ void operator()(int i) const`，调用为 `parallel_for<<<32, 128>>>(n, MyFunctor{});`。路径指向 `04_sugar/04`。手写残句：**C++的模板函**。约 22:01 树曾高亮 `04_sugar/08`，可见终端始终没有进入 02–08。

![核函数可以接受函子（functor）](../slides/02/02_2148_核函数接受函子functor.webp)

约 22:11，演示文稿在约 10 秒内从约 17/54 跳到 **21/54**（**18–20 未看清**）。可见页题 **「如何捕获外部变量？」**，以及「在 `[]` 里写自定义捕获表达式也可以用同一变量名」一类内容的残句。按照公开 PDF，中间这几页本来依次是：用 `[&]` 捕获会出错（捕到的是 CPU 栈上的 `arr` 本身）；用 `[=]` 按值捕获会把整个 `vector` 深拷贝到 GPU；正确做法是先取出 `int *arr_data = arr.data()` 再按值捕获这个原始指针；或者直接在 `[]` 里写 `[arr = arr.data()]`。这些中间页在本场是快速翻过的，**不以 PDF 当作已经逐条讲清楚**。下方已露出章节页 **「第5章：数学运算」**。Jupyter 后来切到 `05_math`（可见 01–05）。

![如何捕获外部变量；下方已露出第5章](../slides/02/02_2211_如何捕获外部变量_ch5.webp)


---

## 9. 第5章 数学运算：sinf、计时、__sinf 与 --use_fast_math（约 22:25–22:56）

本章几乎只在幻灯上出现。Jupyter 标签虽然切到了 `05_math`，**本讲未见 `05_math` 的现场 `make` / `./main`**；左侧终端一直停在 `04_sugar/01` 的 `arr[65535]` 输出上。

约 22:25，演示文稿约 **24/54**（22–23 快速翻过）。上半章节 **「第5章：数学运算」**；下半 **「经典案例，并行地求 sin 值」**：

- 就让我们在 GPU 上并行地计算从 `sin(0)` 到 `sin(65535)` 的值，并填入到数组 `arr` 中。
- 这里为什么用 **`sinf` 而不是 `sin`**？因为 `sin` 是 **double** 类型的正弦函数，而我们需要的 `sinf` 是 **float** 类型的正弦函数。可不要偷懒少打一个 f 哦，否则影响性能。
- 完成同步之后，和 CPU 算出来的比较差值，看看 GPU 算的是否准确无误，从右边的输出可以看到基本是一致的。

右侧示例路径指向 `demo/05_math/01`：`std::vector<float, MacaAllocator<float>> arr(n);`，`n = 65536`，lambda 里 `arr[i] = sinf(i);`，主机侧打印 `diff %d = %f`，即 `arr[i] - sinf(i)`。紫色样例输出框里多行残差看起来接近 0。手写残句：**这里面是以**。

![经典案例：并行地求 sin 值，强调用 sinf](../slides/02/02_2225_并行地求sin值.webp)

约 22:41，演示文稿约 **26/54**（25 未看清）。可见 **「测试一下时间」**，下方已露出 **「调整参数」**：

- 使用**第6节课**中的 `ticktock.h` 测试一下 CPU 和 GPU 的用时。
- 注意，这里一定要把 **TOCK 放到同步之后**。原因之前说过，因为对 GPU 核函数的调用是**异步**的，只有 **`cudaDeviceSynchronize()`** 以后才真正完成执行，才能算出真的时间。
  - **名称不一致**：幻灯这里写的是 `cudaDeviceSynchronize()`；本课程现场 API 以及同一页右侧示例代码调用的都是 **`mcDeviceSynchronize()`**。
- 查看结果，发现 GPU 比 CPU 快了很多，这是当然的。幻灯样例：
  - **cpu_sinf: 0.307696s**
  - **gpu_sinf: 0.010046s**

「调整参数」页可见：适当调整线程块数量 `gridDim` 和每线程块的线程数量 `blockDim`，还可以更快一些。顺便一提，这样的数学函数还有 **`sqrtf`**（后续还列出一长串 `rsqrtf`、`cbrtf`、`powf`、`sinf`、`cosf` 等，该页下半在本分辨率下只露出开头）。代码里启动配置从 `<<<32, 128>>>` 改成类似 **`<<<n / 512, 128>>>`**。手写：

> 然后用GPU来 然后再统

（后半被截成「统」一类，不补字。）

![测试一下时间：TOCK 必须放在同步之后；幻灯写了 cudaDeviceSynchronize](../slides/02/02_2241_测试一下时间.webp)

约 22:56，演示文稿约 **28/54**（27 未看清）。上半 **「稍微快一些，但不完全精确的 __sinf」**：

- 两个下划线的 **`__sinf`** 是 GPU intrinsics，精度相当于 GLSL 里的那种。适合对精度要求不高，但有性能要求的图形学任务。
- 类似的这样的低精度内建函数还有 **`__expf`、`__logf`、`__cosf`、`__powf`** 等。
- 还有 **`__fdividef(x, y)`** 提供更快的浮点除法，和一般的除法有相同的精确度，但是在 **`2^216 < y < 2^218`** 时会得到错误的结果。

指数写成 **216 / 218**，按屏幕抄录，不改写成其他常见上下界。

下半 **「编译器选项：--use_fast_math」**：

- 如果开启了 **`--use_fast_math`** 选项，那么所有对 `sinf` 的调用都会自动被替换成 `__sinf`。
- **`--ftz=true`** 会把极小数（幻灯拼作 **denorma**）退化为 0。
- **`--prec-div=false`** 降低除法的精度换取速度。
- **`--prec-sqrt=false`** 降低开方的精度换取速度。
- **`--fmad`** 因为非常重要，所以默认就是开启的，会自动把 `a * b + c` 优化成乘加（**FMA**）指令。
- 开启 `--use_fast_math` 后会自动开启上述所有。

右侧还贴了编译器帮助文本，可见 `--use_fast_math` implies `--ftz=true --prec-div=false --prec-sqrt=false --fmad=true`。SAXPY（Scalar A times X Plus Y）等后续页在 29–30 号窗口被快速翻过，本场没有单独看清，也不把它们写成已讲授内容。

![__sinf、__fdividef 与 --use_fast_math](../slides/02/02_2256_sinf_use_fast_math.webp)

---

## 10. 第6章 thrust 库（约 23:13–23:50）

本章同样只在幻灯上出现。Jupyter 树可见 `06_thrust`（01–06），**未见 thrust 示例的现场编译运行**；终端仍是 `04_sugar/01` 的输出。

约 23:13，演示文稿约 **31/54**（29–30 未看清）。上半 **「第6章：thrust 库」**；下半 **「替换成 MXMACA 官方提供的 thrust::universal_vector」**：

- 虽然自己实现 `MacaAllocator` 很有趣，也帮助我们理解了底层原理。但是既然 MXMACA 官方已经提供了 thrust 库，那就用他们的好啦。
- **`universal_vector`** 会在统一管理内存上分配，因此不论 GPU 还是 CPU 都可以直接访问到。

示例把原先的 `std::vector<float, MacaAllocator<float>>` 换成 `thrust::universal_vector<float>`，并 `#include <thrust/universal_vector.h>`。手写残句：**MacaAlloc**。

![第6章：thrust::universal_vector](../slides/02/02_2313_ch6_thrust_universal_vector.webp)

约 23:41–23:50，演示文稿约 **35/54**（**32–34 未看清**，其中包含「换成分离的 `device_vector` 和 `host_vector`」以及一页几乎空白、只留下「解释什么是迭代器」这类未完成标题的讲义；这些页本场没有得到可完整转写的单页画面）。手写残句：**因此**、**这个内容我们也**。

随后看清的是 **「模板函数：thrust::generate」** 和 **「模板函数：thrust::for_each」**：

- thrust 提供了很多类似于标准库里的模板函数，比如 **`thrust::generate(b, e, f)`** 对称 `std::generate`，用于批量调用 `f()` 生成一系列（通常是随机）数，写入到 **`[b, e)`** 区间。
- 其前两个参数是 `device_vector` 或 `host_vector` 的迭代器，可以通过成员函数 **`begin()`** 和 **`end()`** 得到。第三个参数可以是任意函数，这里用了 lambda 表达式。
- 同理，还有 **`thrust::for_each(b, e, f)`** 对称 `std::for_each`。他会把 `[b, e)` 区间的每个元素 `x` 调用一遍 `f(x)`。这里的 `x` 实际上是一个引用。如果 `b` 和 `e` 是常值迭代器则是个常引用，可以用 **`cbegin()`、`cend()`** 获取常值迭代器。
- 当然还有 **`thrust::reduce`、`thrust::sort`、`thrust::find_if`、`thrust::count_if`、`thrust::reverse`、`thrust::inclusive_scan`** 等。

「根据容器类型自动决定在 CPU 还是 GPU 执行」「`counting_iterator` / `zip_iterator`」等后续页落在未看清的 36–39 号窗口，这里只记录它们被快速翻过，不展开。

![thrust::generate 与 thrust::for_each](../slides/02/02_2350_thrust_generate_for_each.webp)


---

## 11. 第7章 原子操作；07_atomic/01 朴素求和（数据竞争）（约 24:04–26:57）

约 24:04，演示文稿约 **40/54**（36–39 未看清）。上半 **「第7章：原子操作」**；下半 **「经典案例：数组求和」**：

- 如何并行地对数组进行求和操作？
- 首先让我们试着用串行的思路来解题。
- 因为 `__global__` 函数不能返回值，只能通过指针。因此我们先分配一个大小为 1 的 `sum` 数组，其中 `sum[0]` 用来返回数组的和。这样我们同步之后就可以通过 `sum[0]` 看到求和的结果了。
- 可是算出来的结果却明显不对，为什么？

幻灯紫色样例框（后文 41/54 帧里可以清楚读到）是：

```text
parallel_sum: 0.003383s
result: 5
```

现场元素类型是 **int**，每个为 1，期望和为 **`1<<24 = 16777216`**。手写：**看一下第七章原子操作**。

![第7章：原子操作；经典案例：数组求和](../slides/02/02_2404_ch7_原子操作_数组求和.webp)

约 24:17–24:37，Jupyter 进入 `07_atomic`（侧栏可见 **01–07**）。手写：**来继续学习GPU编程的一些**。终端 `cd ../../07_atomic/01`；`ls` 得到 **`CMakeLists.txt  main.cpp`**——从此章起用 **CMake**，不再只是 Makefile。`cat main.cpp` 可见：

```cpp
#include <cstdio>
#include <mc_runtime.h>
#include "helper_maca.h"
#include <vector>
#include "MacaAllocator.h"
#include "ticktock.h"

__global__ void parallel_sum(int *sum, int const *arr, int n) {
  for (int i = blockDim.x * blockIdx.x + threadIdx.x;
       i < n; i += blockDim.x * gridDim.x) {
    sum[0] += arr[i];
  }
}

int main() {
  int n = 1<<24;  // 2^24=16777216
  std::vector<int, MacaAllocator<int>> arr(n);
  std::vector<int, MacaAllocator<int>> sum(1);
  for (int i = 0; i < n; i++) {
    arr[i] = 1;
  }
  sum[0] = 0;
  TICK(parallel_sum);
  parallel_sum<<<n / 128, 128>>>(sum.data(), arr.data(), n);
  checkMacaErrors(mcDeviceSynchronize());
  TOCK(parallel_sum);
  printf("result: %d\n", sum[0]); //16777216 should be printed.
  return 0;
}
```

核函数里是朴素的 **`sum[0] += arr[i]`**，启动配置 **`<<<n / 128, 128>>>`**。手写残句约 **两个速数组 一个是**（以屏幕为准）。随后还有：**那个sum**、**给加起来放到这个sum**、**那么2的24次方个1**。

![07_atomic/01：朴素累加源码](../slides/02/02_2437_07_atomic_01_naive_sum.webp)

约 25:36–26:04，构建方式改为：

```text
mkdir build && cd build
cmake ..
make
```

可见 GNU **9.4.0** C/CXX，Configuring done **(0.4s)**。`make`：50% 编译，100% 链接到 **`/root/notebook/mxmaca/demo/07_atomic/01/main`**——**可执行文件在父目录，不在 `build/`**。然后：

```text
ls ../
../main
parallel_sum: 0.010923s
result: 11524
```

期望是 **16777216**，得到 **11524**，这就是没有原子操作的数据竞争。提示符停在 `.../07_atomic/01/build$`。

![cmake / make 成功，可执行文件链到父目录](../slides/02/02_2548_cmake_make_ok.webp)

![朴素求和现场：0.010923s，result: 11524](../slides/02/02_2604_naive_sum_result_11524.webp)

约 26:42，演示文稿约 **41/54**。上半同一「数组求和」已附上述幻灯样例 **`0.003383s` / `result: 5`**（与现场 `0.010923s` / `11524` 不一致）。下半仍题为「经典案例：数组求和」：

- 这是因为 GPU 上的线程是并行执行的，然而 `sum[0] += arr[i]` 这个操作，实际上被拆分成四步：
  - 读取 `sum[0]` 到寄存器 A
  - 读取 `arr[i]` 到寄存器 B
  - 让寄存器 A 的值加上寄存器 B 的值
  - 写回寄存器 A 到 `sum[0]`
- 这样有什么问题呢？

![朴素累加被拆成四步；幻灯样例 result: 5](../slides/02/02_2642_sum加拆成四步.webp)

约 26:57，手写：**在核函数里**。终端又 `cat ../main.cpp`，仍显示先前 `result: 11524`。

---

## 12. atomicAdd 修复（07_atomic/02）与性能对比（约 27:10–28:49）

约 27:10，上半把四步竞争写成两个线程（i=0 与 i=1）交织的时序：两个线程都先读到 A=0，分别加上 `arr[0]` / `arr[1]`，再先后写回，最后 **`sum[0]` 的值是 `arr[1]`，而不是期望的 `arr[0] + arr[1]`，即算出来的总和变少了**。下半 **「解决：使用原子操作」**：

- 所以，熟悉 CPU 上并行编程的同学们可能就明白了，要用 **atomic** 对吧！
- 原子操作的功能就是保证读取/加法/写回三个操作，不会有另一个线程来打扰。
- **MXMACA** 也提供了这种函数，即 **`atomicAdd`**。效果和 `+=` 一样，不过是原子的。他的第一个参数是个指针，指向要修改的地址。第二个参数是要增加多少。也就是说：
  - **`atomicAdd(dst, src)` 和 `*dst += src` 差不多。**

手写：**atomicAdd**。幻灯代码已改为 `atomicAdd(&sum[0], arr[i])`。该页紫色样例为 **`parallel_sum: 0.022093s` / `result: 16777216`**。

![解决：使用原子操作 atomicAdd](../slides/02/02_2710_解决使用原子操作_atomicAdd.webp)

约 27:28–27:40，`cd ../../02`；`ls` → `CMakeLists.txt  main.cpp`；`cat main.cpp`。与 01 几乎相同，核函数内改为：

```cpp
atomicAdd(&sum[0], arr[i]);
```

手写：**直接的加法**。

![07_atomic/02：atomicAdd 源码](../slides/02/02_2740_02_atomicAdd_source.webp)

约 27:55–28:04，同样 `mkdir build && cd build && cmake .. && make`，链到 `.../07_atomic/02/main`。然后：

```text
ls ../
../main
parallel_sum: 0.019933s
result: 16777216
```

结果正确，但时间 **慢于** 出错的 01（0.010923s）。

![atomicAdd 现场：0.019933s，result: 16777216](../slides/02/02_2804_atomicAdd_result_16777216.webp)

约 28:09，演示文稿约 **44/54**（42–43 可能在双页滚动中一闪而过）。下半 **「原子操作的问题：影响性能」**：

- 不过由于原子操作要保证同一时刻只能有一个线程在修改某个地址，如果多个线程同时修改同一个就需要像「排队」那样，一个线程修改完了另一个线程才能进去，非常低效。
- **01/main（不使用原子操作）**：结果虽然不正确，但是性能还不错（**0.003108s**）。用了 2^24 个元素，按理说应该卡的不行了，却还是非常快的样子？
- **02/main（使用原子操作）**：结果虽然正确，但是性能很差（**0.022093s**）。同样是 2^24 个元素，执行时间是前面的 **8 倍**。

幻灯底部样例（路径类似 `.../mxmaca-courses-zju/demo/07_atomic/...`）：

```text
parallel_sum: 0.003108s
result: 4
parallel_sum: 0.022093s
result: 16777216
```

这些是幻灯预印数字，与本场终端的 `0.010923s` / `11524` 和 `0.019933s` / `16777216` 都不同。

![原子操作的问题：影响性能；幻灯样例 0.003108s / 0.022093s](../slides/02/02_2809_原子操作影响性能.webp)

约 28:35–28:49，回到 `07_atomic` 目录现场对比：

```text
01/main
parallel_sum: 0.011343s
result: 11564
02/main
parallel_sum: 0.020796s
result: 16777216
```

01 的结果从 **11524 变成 11564**，说明竞争结果**不稳定**。手写：**所以我们需要继续**。约 28:56 还有残字 **也不**，随即擦掉。

![现场再跑 01 与 02：11564 vs 16777216](../slides/02/02_2835_01vs02_对比_11564_vs_16777216.webp)


---

## 13. 线程局部累加（07_atomic/03）；atomicAdd 返回旧值（约 29:09–30:37）

约 29:09–29:14，`cd 03/` 后 `cat`。相对 02 的关键改动：

```cpp
__global__ void parallel_sum(int *sum, int const *arr, int n) {
  int local_sum = 0;
  for (int i = blockDim.x * blockIdx.x + threadIdx.x;
       i < n; i += blockDim.x * gridDim.x) {
    local_sum += arr[i];
  }
  atomicAdd(&sum[0], local_sum);
}

// main 中启动配置改为：
parallel_sum<<<n / 4096, 512>>>(sum.data(), arr.data(), n);
```

即：每线程先在寄存器里累加，**最后只做一次** `atomicAdd`；启动配置从 `<<<n/128, 128>>>` 改为 **`<<<n/4096, 512>>>`**（线程总数约为 n/8，每线程跨步处理约 8 个元素）。

![07_atomic/03：local_sum 后再做一次 atomicAdd](../slides/02/02_2914_03_local_sum_atomicAdd.webp)

约 29:27，演示文稿约 **46/54**（45 可能被快速翻过）。上半 **「解决：线程局部变量」**：

- 解决方法之一就是：先累加到局部变量 `local_sum`，最后一次性累加到全局的 `sum`。
- 这样每个线程就只有一次原子操作，而不是网格跨步循环的那么多次原子操作了。当然，我们需要调小 `gridDim * blockDim` 使其远小于 n，这样才能够减少原子操作的次数。比如右边就减少了 **4096/512 = 8 倍**的原子操作。这就类似 C++ 里的 **TLS**。

下半 **「atomicAdd：会返回旧值（划重点！）」**：

- `old = atomicAdd(dst, src)` 其实相当于：先取出 `*dst` 的旧值再做加法，即 **`old = *dst; *dst += src;`**
- 利用这一点可以实现往一个全局的数组 `res` 里**追加数据**的效果（**push_back**），其中 `sum` 起到了记录当前数组大小的作用。
- 因为返回的旧值就相当于在数组里「分配」到了一个位置一样，不会被别人占据。

该页代码路径指向 `07_atomic/04`（`parallel_filter` 一类示例），**本场没有进入 04 目录运行**。约 29:39 手写残句：**那么多次原子**。

![线程局部变量；atomicAdd 会返回旧值（划重点）](../slides/02/02_2927_线程局部变量_atomicAdd返回旧值.webp)

约 29:48–30:06，`mkdir build && cd build && cmake .. && make`，链到 `.../07_atomic/03/main`。`cd ..` 后：

```text
./main
parallel_sum: 0.006652s
result: 16777216
```

结果正确，而且比出错的 01（约 0.011s）和正确但排队的 02（约 0.020s）都更快。

![07_atomic/03 现场：0.006652s，result: 16777216](../slides/02/02_3006_03_local_sum_result_0.006652s.webp)

约 30:13–30:19，在 `07_atomic` 目录下把三个可执行文件再跑一遍：

```text
./03/main
parallel_sum: 0.006652s
result: 16777216
./01/main
parallel_sum: 0.010652s
result: 11524
./02/main
parallel_sum: 0.020059s
result: 16777216
./03/main
parallel_sum: 0.006536s
result: 16777216
```

手写：**可以看出来**。约 30:28 还有残句 **然后程序的**，约 30:43 **大家可以**，均很快擦掉。侧栏此时可见 **04、05、06、07** 被滚入或点亮，但终端没有 `cd` 进这些目录。

![01 / 02 / 03 现场对比：11524、16777216、约 0.0065s](../slides/02/02_3019_01_02_03_对比_可以看出来.webp)

---

## 14. atomicCAS、课后思考与 Thanks（约 30:51–31:03）

约 30:51，演示文稿约 **50/54**（**47–49 在约 8 秒窗口内被快速翻过**，未得到清晰单页转写；按公开 PDF，中间这些页本来还包括「其他原子操作」`atomicSub` / `atomicOr` / `atomicAnd` / `atomicXor` / `atomicMax` / `atomicMin`，以及 `atomicExch`。本场不以它们为已讲授内容）。终端仍停在 01/02/03 的对比输出上。侧栏 **04–07** 呈选中色。

上半 **「atomicCAS：原子地判断是否相等，相等则写入，并读取旧值」**：

```text
old = atomicCAS(dst, cmp, src) 相当于：
  old = *dst;
  if (old == cmp)
    *dst = src;
```

- 为什么需要这么复杂的一个原子指令？

下半 **「atomicCAS：可以实现任意原子操作」**：

- `atomicCAS` 的作用在于他可以用来实现任意 MXMACA 没有提供的原子读-修改-写回指令。
- 比如这里我们就通过 `atomicCAS` 实现了整数 `atomicAdd` 同样的效果。

右侧有对应示例代码（路径指向 `07_atomic/06` 一带，可见 `do { ... old = atomicCAS(...) ... } while (...)` 的循环形状）。**`07_atomic/04`–`07` 本讲没有在终端里进入运行。** 再往后的「原子乘法 `atomicMul`」页落在约 51–52 的快速翻页窗口，同样不展开。

![atomicCAS 的语义，以及用它实现整数 atomicAdd](../slides/02/02_3051_atomicCAS.webp)

约 31:01–31:03，演示文稿约 **54/54**。上半仍是「atomicCAS：可以实现任意原子操作」的课后说明（小字按屏幕抄录）：

- **据悉，假如 GPU 编程语言的 `atomicAdd` 是不支持 float 类型的**，可以用 CAS 配合按位转换（**bit-cast**）的函数 **`__float_as_int`** 和 **`__int_as_float`** 来实现浮点原子加法。
- 当然我们 MXMACA 的 `atomicAdd` 本身就支持 float 了，**不需要这样魔改**，这里仅仅作为展示 `atomicCAS` 潜力的案例。

右侧代码路径指向 `07_atomic/07`，可见 `float_atomic_add` 一类实现；紫色样例框里可以读到（幻灯预印，不是本场终端输出）：

```text
07/main
parallel_sum: 23.109293s
result: 16777216.000000
03/main
parallel_sum: 0.008578s
result: 16777216
```

下半为 METAX 结束页，大字 **Thanks**，科幻 X 背景。

![课后：用 CAS + __float_as_int / __int_as_float 实现 float 原子加法；下页 Thanks](../slides/02/02_3101_atomicCAS_float课后_Thanks.webp)

官方时间走到 **31:03 / 31:03**，播放按钮标题变为 **Replay**。结束画面停在 Thanks 页。

![结束画面：Thanks，31:03 / 31:03](../slides/02/02_3103_end_Thanks.webp)

---

## 数字核对与口播勘误

本讲没有字幕，因此也没有逐字口播稿。手写批注视为讲师写在画面上的讲解提纲。已经核对过的不一致如下。

1. **现场规模与幻灯举例不同**：边角料讲解用 `n = 65535`、余 127 个元素；现场把 `03_array/04` 与 `06` 的 `n` 改成了 **655**。655 不是 128 的整数倍时，从 `arr[640]` 起出现垃圾；修好后打印到 `arr[654]: 654`。
2. **天花板公式在同一页内部不一致**：幻灯文字和例子是 **`(n + nthreads - 1) / nthreads`**；同一页右侧示例代码，以及现场 `03_array/06` 的 `cat`，写的都是 **`(n + nthreads + 1) / nthreads`**。对 `n = 655`、`nthreads = 128` 两种算法都得到 6 个块，输出看起来都被修好了，但两个式子并不对一切 n 都等价。以屏幕源码为准。
3. **越界判断是 `if (i > n) return;`**，不是更常见的 `if (i >= n)`。当 `n = 655` 时，合法下标是 `0..654`，`i == 655` 不会被拦住，存在越界写入风险。PPT 只说「如果超过就要提前退出」。
4. **「从线程到线程块」页正文把全局编号写成了加号** `blockDim.x + blockIdx.x + threadIdx.x`，右侧代码仍是乘法 `blockDim.x * blockIdx.x + threadIdx.x`。以代码为准。
5. **「分配数组」页正文写 `mcMalloc`，示例代码调用的是 `mcMallocManaged`**。后文 UAM 页则明确：`mcMallocManaged` instead of `mcMalloc`，两种方式分配的设备内存都用 `mcFree` 释放。
6. **计时 API 名称**：数学运算「测试一下时间」页正文写的是 **`cudaDeviceSynchronize()`**，同一页右侧示例以及本课程全部现场演示用的都是 **`mcDeviceSynchronize()`**。
7. **UAM 用词**：幻灯正文是「统一**寻址**内存（Unified Addressing Memory，UAM）」；约 19:26 的手写看起来像「统一**选址**」。两者并存。
8. **朴素求和的结果因数据竞争而不稳定**，不能把某一次输出当成「标准答案」：
   - 现场 01：`0.010923s` / `11524`；再跑 `0.011343s` / `11564`；后又 `0.010652s` / `11524`
   - 幻灯「数组求和」样例：`0.003383s` / `result: 5`
   - 幻灯「影响性能」页：`0.003108s` / `result: 4`
9. **原子加法的时间同样是「幻灯预印 vs 本场终端」两套数字**：现场 02 约 `0.019933s`、再跑 `0.020796s`、`0.020059s`，结果均为 `16777216`；幻灯样例为 **`0.022093s` / `16777216`**。03 的现场是 `0.006652s`、再跑 `0.006536s`。
10. **`__fdividef` 的出错区间**，屏幕写作 **`2^216 < y < 2^218`**，按屏幕抄录。`--ftz` 一句把 denormal 拼成了 **denorma**。
11. 若干页在 40% 双页视图下翻得太快，没有得到可完整转写的单页画面（约数）：**18–20、22–23、25、27、29–30、32–34、36–39、42–43、45、47–49、51–52**。其中包括捕获外部变量的中间步骤、SAXPY、一页未完成的「解释什么是迭代器」标题页、`device_vector` / `host_vector` 细节、其他原子操作 / `atomicExch`、以及用 CAS 实现原子乘法等页。这些内容不以公开 PDF 补写成已讲授。
12. 幻灯预印输出（尤其 05_math、06_thrust、07_atomic/04–07 以及「影响性能」页上的 0.003108s / 0.022093s）与本场终端实际跑到的目录并不总是同步。凡未在终端看到的运行结果，只记为「幻灯预印」，不记为「本场已复现」。

### 本讲终端亲眼跑到的例子

| 目录 | 关键点 | 亲眼见到的运行结果 |
| --- | --- | --- |
| `03_array/01` | 串行 `for`，`kernel<<<1, 1>>>`，`n = 32` | `arr[0]: 0` … `arr[31]: 31` |
| `03_array/02` | `threadIdx.x`，`kernel<<<1, n>>>`，`n = 32` | 同样 `arr[0]` … `arr[31]` 正确 |
| `03_array/03` | 网格跨步，`n = 7`，`kernel<<<1, 4>>>` | `arr[0]: 0` … `arr[6]: 6` |
| `03_array/04` | 全局下标，先 `n = 65536`、`nblocks = n / nthreads` | 打印到 `arr[65535]: 65535` 正确；改成 `n = 655` 后自 `arr[640]` 起为垃圾 |
| `03_array/06` | 现场 `n = 655`，`(n + nthreads + 1) / nthreads`，`if (i > n) return;` | `arr[640]: 640` … `arr[654]: 654` |
| `04_sugar/01` | `MacaAllocator` + `std::vector`，`kernel<<<32, 128>>>`，`n = 65536` | `arr[65501]: 65501` … `arr[65535]: 65535` |
| `07_atomic/01` | 朴素 `sum[0] += arr[i]`，数据竞争 | `0.010923s` / `11524`；再跑 `0.011343s` / `11564`；后又 `0.010652s` / `11524`（期望 16777216） |
| `07_atomic/02` | `atomicAdd(&sum[0], arr[i])` | `0.019933s` / `16777216`；再跑 `0.020796s`、`0.020059s`，结果相同 |
| `07_atomic/03` | 线程局部 `local_sum`，最后一次 `atomicAdd`，`<<<n/4096, 512>>>` | `0.006652s` / `16777216`；再跑 `0.006536s` / `16777216` |

`03_array` 与 `04_sugar/01` 的 `make` 都展开为同一条编译行：

```text
/opt/maca/mxgpu_llvm/bin/mxcc -x maca main.cpp -o main -I../../include --maca-path=/opt/maca
```

`07_atomic/01`–`03` 改为 `mkdir build && cmake .. && make`，可执行文件链接到示例目录的 **`../main`**（父目录），不在 `build/` 里。CMake 可见 GNU 9.4.0。

本场只在目录树里见到、**没有在终端运行**的包括：`03_array/05`、`03_array/07`，`04_sugar/02`–`08`，整个 `05_math`，整个 `06_thrust`，以及 `07_atomic/04`–`07`。

---

## 工程经验

以下只收本讲屏幕或上述对比里已经直接出现的要点，不另加发挥。

- 给数组赋值时，`<<<1, 1>>>` 加核函数里的串行 `for` 只是把 CPU 循环搬到一个 GPU 线程上；真正按元素并行，要用 **`threadIdx.x`**（以及后面的 `blockIdx`）当索引，并把启动配置写成 **`<<<grid, block>>>`**。
- **网格跨步循环（grid-stride loop）** 的基本形式是 `for (int i = threadIdx.x; i < n; i += blockDim.x)`；推广到多线程块后，起始下标是 **`blockDim.x * blockIdx.x + threadIdx.x`**，步长是 **`blockDim.x * gridDim.x`**。这样无论 `blockDim`、`gridDim` 怎么选，都按给定的 n 区间循环，不会越界，也不会漏掉元素。
- 用 **`nblocks = n / nthreads`** 当网格大小时，C 语言整数除法向下取整。n 不是 `nthreads` 的整数倍，就会漏掉最后几段「边角料」。幻灯给出的向上取整式是 **`(n + nthreads - 1) / nthreads`**；本场示例代码和现场 06 实际写成了加 1。向上取整后会多出一些线程，核函数里必须做越界判断。判断写成 `i > n` 还是 `i >= n`，直接决定 `i == n` 会不会越界写入，需要和合法下标范围对齐。
- 统一管理内存用 **`mcMallocManaged`**，CPU 在 **`mcDeviceSynchronize()`** 之后可以直接读；释放一律 **`mcFree`**。普通设备内存是 `mcMalloc` / `mcFree`。
- **锁页内存（Pinned memory）** 禁止 CPU 页交换，可以加快 Host↔Device 拷贝，并让拷贝与 CPU / GPU 异步。用法有两种：直接 **`mcMallocHost` / `mcFreeHost`**；或对已用 `malloc` 分到的普通内存再 **`mcHostRegister` / `mcHostUnregister`**。可分页拷贝要先经过临时的 Page-Locked Memory，锁页拷贝则直接对 Global Memory (HBM)。
- **UAM（统一寻址内存，Unified Addressing Memory）** 让 CPU 和 GPU 用相同的地址访问同一块托管内存，从而不必手动管理复制。课程用的缩写是 UAM / Addressing，不是 UVA。
- 可以用自定义 **`MacaAllocator`**（`allocate` 里 `mcMallocManaged`，`deallocate` 里 `mcFree`）作为 `std::vector` 的第二模板参数，把托管内存「骗」进标准容器。`vector` 默认的零初始化发生在 CPU 上；要跳过它，需要自己写 **`construct`**，对无参的 POD 构造直接返回，否则用定位 `new`。
- `__global__` 核函数可以是**模板函数**。手动指定的模板实参用**单尖括号**，放在**三重尖括号前面**，例如 `kernel<n><<<32, 128>>>(...)`。
- 核函数可以接受**函子**：必须按值传递（不能是 `const &`），必须有 `__device__` 的 `operator()`，不能只传一个普通函数。捕获外部 `vector` 时，不能直接 `[&]` 或对整个容器 `[=]`，需要先取出 **`arr.data()`** 再按值捕获这个原始指针（或在 `[]` 里写自定义捕获表达式）。中间这几页本场翻得很快，细节以能看清的标题为准。
- 数学运算优先用 **`sinf` 而不是 `sin`**（float 对 double）。计时必须把 **TOCK 放在同步之后**，因为核函数启动是异步的。更快但不完全精确的 intrinsic 是 **`__sinf`、`__expf`、`__logf`、`__cosf`、`__powf`**，以及 **`__fdividef`**。开启 **`--use_fast_math`** 会把 `sinf` 换成 `__sinf`，并连带打开 `--ftz=true`、`--prec-div=false`、`--prec-sqrt=false`、`--fmad=true`（FMA 默认就是开的）。
- MXMACA 官方提供 **thrust**。**`thrust::universal_vector`** 在统一管理内存上分配，CPU / GPU 都可以直接访问。常用算法包括 `generate`、`for_each`，以及 `reduce`、`sort`、`find_if`、`count_if`、`reverse`、`inclusive_scan`。本讲这些例子只出现在幻灯上。
- 多线程同时执行 `sum[0] += arr[i]` 会把一次加法拆成「读 A、读 B、相加、写回」四步，交错之后总和变少，而且**每次跑出的结果都可以不同**。**`atomicAdd(dst, src)`** 与 `*dst += src` 效果差不多，但是原子的，结果正确，却会因排队而变慢。改进之一是先累加到线程局部的 **`local_sum`**，最后只做一次 `atomicAdd`，并调小 `gridDim * blockDim`（本场从 `<<<n/128, 128>>>` 改成 **`<<<n/4096, 512>>>`**，原子操作减少 8 倍）。这类似 C++ 里的 TLS。
- **`atomicAdd` 会返回旧值**（课程标明「划重点」）：`old = atomicAdd(dst, src)` 相当于 `old = *dst; *dst += src;`，可用来给全局数组「分配」下标，实现类似 `push_back` 的追加。
- **`atomicCAS(dst, cmp, src)`** 先读出旧值，仅当旧值等于 `cmp` 时才写入 `src`，并返回旧值。它可以用来实现硬件没有直接提供的原子读-修改-写回，例如整数 `atomicAdd`。幻灯课后还给出：若 `atomicAdd` 不支持 float，可用 CAS 配合 **`__float_as_int` / `__int_as_float`** 实现浮点原子加法；MXMACA 的 `atomicAdd` 本身已支持 float，不必这样魔改。
- 写作业或复现时，公开仓库仍是 https://gitee.com/Inkstoneydz/mxmaca-courses-zju 。本讲终端实际跑到的目录是 `demo/03_array/01`–`04`、`06`，`demo/04_sugar/01`，以及 `demo/07_atomic/01`–`03`。从原子操作一章开始改用 CMake，可执行文件生成在示例目录而不是 `build/`。现场源码若与仓库默认值不一致（例如 06 的 `n` 和天花板公式），以课堂屏幕为准。
