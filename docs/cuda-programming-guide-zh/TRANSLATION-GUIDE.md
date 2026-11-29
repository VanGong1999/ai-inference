# 翻译约定（CUDA 编程指南中译本）

本目录为 NVIDIA《CUDA Programming Guide》Release 13.5 的简体中文译本。
原文 PDF 共 770 页，翻译时按 `chunks/` 下的分片逐个进行。

## 术语约定

### 保留英文的专有名词

以下词汇一律保留英文原文，不要翻译（首次出现时可加中文注解，如
「CUDA 统一内存（Unified Memory）」）：

| 类别 | 词汇 |
| --- | --- |
| 平台与产品 | CUDA、cuBLAS、cuDNN、cuFFT、cuSPARSE、cuSOLVER、cuTENSOR、nvJitLink、NVRTC、NVVM、PTX、PTX ISA、SASS、Cubin、FATBIN、NVVM IR、CUDA Driver API、CUDA Runtime API、CUDA-X、CCCL |
| 硬件概念 | GPU、SM（Streaming Multiprocessor）、GPC、TPC、warp、thread block、Tensor Core、CUDA Core、L2 cache、L1 cache、DRAM、NVLink、NVSwitch、PCIe、IOMMU、UVM、NUMA |
| 编程模型与 API | SIMT、CUDA C++、CUDA Python、Cooperative Groups、cuda::barrier、cuda::atomic、cuda::pipeline、cuda::device、cuda::memcpy_async、Tile、tile kernel、tile function、CuTe、Tile Programming Model |
| 工具与命令 | nvcc、nvidia-smi、nsight、Nsight Compute、Nsight Systems、ptxas、nvdisasm、ncu、nsys、CUDA-GDB、CUDA Inspector、CUDA Graph、CUDA Graph Executor |
| 标准与规范 | ISO C++、C++11/14/17/20/23、IEEE 754、C++ Standard Library、OpenCL、OpenMP |
| 数学与单位 | KB、MB、GB、TB、ns、us、ms、GHz、Hz、FLOP、bandwidth、latency |

### 需要翻译的常见词

| 英文 | 中文 |
| --- | --- |
| thread | 线程 |
| thread block | 线程块 |
| grid | 网格 |
| block dimension | 块维度 |
| grid dimension | 网格维度 |
| kernel | 核函数 |
| launch | 启动 / 发射 |
| device | 设备 |
| host | 主机 |
| device memory | 设备内存 |
| host memory | 主机内存 |
| unified memory | 统一内存 |
| managed memory | 管理内存 |
| pageable memory | 可分页内存 |
| page-locked memory / pinned memory | 页锁定内存 |
| shared memory | 共享内存 |
| global memory | 全局内存 |
| local memory | 局部内存 |
| texture memory | 纹理内存 |
| surface memory | 表面内存 |
| constant memory | 常量内存 |
| register | 寄存器 |
| occupancy | 占用率 |
| warp scheduler | warp 调度器 |
| barrier | 屏障 |
| stream | 流 |
| event | 事件 |
| callback | 回调 |
| stream capture | 流捕获 |
| dynamic parallelism | 动态并行 |
| device function | 设备函数 |
| `__global__` / `__device__` / `__host__` | 保留英文（下划线标识符） |
| intrinsic | 内建函数 / intrinsic |
| warp-level primitive | warp 级原语 |
| memory fence | 内存栅栏 |
| atomics | 原子操作 |
| reduction | 归约 |
| scan | 扫描 |
| coalesced access | 合并访问 |
| bank conflict | bank 冲突 |
| thread block cluster | 线程块集群 |
| distributed shared memory | 分布式共享内存 |
| Tensor Memory Accelerator (TMA) | 张量内存加速器（TMA） |
| programmatic dependent launch | 程序化依赖启动 |
| green context | 绿色上下文 |
| IPC | 进程间通信 |
| peer-to-peer | 点对点 |
| IOMMU | 保留英文 |
| API | 保留英文 |

## 格式约定

- **标题**：保持原有的 `#` 层级与编号，把标题文字译成中文，编号保留
  （例如 `## 2.1.2 Kernels` → `## 2.1.2 核函数`）。
- **段落**：完整翻译，一段对一段，不要合并或拆分。段落之间保留空行。
- **代码块**：``` 围栏内的代码**本体一字不动**（缩进、换行、空格全部保留）。
  只把块内的注释译成中文：
  - `// comment` → `// 注释`
  - `# comment` → `# 注释`
  - `/* comment */` → `/* 注释 */`
  - Python 的 `#` 注释同样处理。
  注释里若含 API 名、类型名、变量名、路径，保持英文原样，只译说明性文字。
- **行内代码**（用反引号包裹的标识符）：保持英文原样，不翻译。
- **表格**：保留 Markdown 表格结构。表头译成中文，单元格内容照译；
  单元格中的 API 名、类型名、枚举值、代码保留英文原样。表格的 `---` 分隔行不动。
- **图片**：`![Figure N](figures/fig-NN.png)` 一行原样保留，不要改动路径。
  图注译成中文，形如 `**Figure N:** 图注文字` → `**图 N：** 图注文字`。
- **表注**：`**Table N:** ...` → `**表 N：** ...`。
- **项目符号列表**：`- ` 前缀保留，列表项文字译成中文；多级列表的缩进保留。
- **脚注**：`[^1]` 这类脚注引用标记原样保留；脚注正文译成中文。
- **提示框**：`**Note**` 译为 `**注意**`，`**Hint**` 译为 `**提示**`，
  `**Example**` 译为 `**示例**`。框内正文照译。
- **交叉引用**：原文中的 “Section 5.1”、“Table 36”、“Figure 9” 译为
  「第 5.1 节」「表 36」「图 9」，编号本身不变。
- **链接**：Markdown 链接的 URL 一字不改，只把链接的显示文本译成中文。

## 中文排版

- 中文双引号统一用 `“”`（GB/T 15834）；书名用《》。
- 中英文之间加半角空格，例如「使用 CUDA 编程模型」「Tensor Core 加速」。
- 数字与中文之间加半角空格，例如「共 4 个线程块」。
- 使用中文全角标点（，。；：？！），但代码、路径、URL 内部保持原样。
- 段落之间用一个空行分隔。

## 质量要求

- **不要遗漏任何内容**：原文的每一段、每一行列表、每一行表格、每一段代码、
  每一条脚注都必须出现在译文中。
- **不要缩写或概括**：原文写 3 句话的地方，译文也要是 3 句话。
- **不要添加原文没有的内容**（不要补充解释、不要加编者按）。
- 译文要通顺、术语一致，不要逐词硬译。
