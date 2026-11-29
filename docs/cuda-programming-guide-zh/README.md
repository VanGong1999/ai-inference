# CUDA 编程指南（中文译本）

> **CUDA Programming Guide, Release 13.5**
> NVIDIA Corporation · 2026 年 10 月 31 日
> 原文共 770 页，含 57 张插图、56 张表格、5 个技术附录。

本目录是 NVIDIA 官方《CUDA Programming Guide》Release 13.5 的简体中文译本。
译文由原文 PDF 直接抽取、逐段人工级翻译而成，**全文完整，不删节、不概括**。

---

## 目录

| 文件 | 对应原文 | 内容 |
| --- | --- | --- |
| [00-前言与导读.md](00-前言与导读.md) | 前言、导读、目录 | CUDA 与本编程指南、指南的组织结构、五个部分的说明 |
| [01-引言.md](01-引言.md) | 第 1 章（p.3–20） | 引言、编程模型、CUDA 平台 |
| [02-在-CUDA-中编程-GPU.md](02-在-CUDA-中编程-GPU.md) | 第 2 章（p.21–138） | CUDA C++ 入门、CUDA Python 入门、SIMT 核函数、Tile 核函数、异步执行、统一内存与系统内存、NVCC |
| [03-高级-CUDA.md](03-高级-CUDA.md) | 第 3 章（p.139–186） | 高级 API 与特性、高级核函数编程、CUDA Driver API、多 GPU 编程系统、CUDA 特性巡览 |
| [04-CUDA-特性.md](04-CUDA-特性.md) | 第 4 章（p.187–514） | 统一内存、CUDA Graph、流序内存分配器、协作组、程序化依赖启动、细粒度同步、绿色上下文、局部性域、延迟加载、错误日志管理、异步屏障、流水线、异步数据拷贝、工作窃取、L2 缓存控制、内存同步域、进程间通信、虚拟内存管理、Compute Fabric 传输、扩展 GPU 内存、动态并行、API 互操作、驱动入口点访问 |
| [05-技术附录.md](05-技术附录.md) | 第 5 章（p.515–750） | 计算能力、CUDA 环境变量、C++ 语言支持、C/C++ 语言扩展、编译时间优化、浮点计算、设备可调用 API 与内建函数、CUDA C++ 内存模型、执行模型 |
| [06-声明.md](06-声明.md) | 第 6 章（p.751–752） | 声明、OpenCL、商标 |

插图位于 [figures/](figures/) 目录，共 57 张 PNG（`fig-01.png` … `fig-57.png`），
按原图从 PDF 中无损裁切，在正文对应位置以 `![图 N](figures/fig-NN.png)` 引用。

---

## 翻译约定

完整约定见 [TRANSLATION-GUIDE.md](TRANSLATION-GUIDE.md)，要点如下：

- **专有名词保留英文**：CUDA / PTX / SASS / warp / SM / Tensor Core / cuBLAS /
  cuDNN / CUTLASS / CuTe / nvcc / nvidia-smi / NVML 等一律不译。
- **代码块本体一字不动**：只翻译块内注释（`//`、`#`、`/* */`），
  代码、缩进、字符串字面量全部保持原样。
- **标题与交叉引用**：标题译中文、编号保留；`Section 5.1` → 「第 5.1 节」，
  `Table 36` → 「表 36」，`Figure 9` → 「图 9」。
- **中文排版**：双引号用 `“”`（GB/T 15834），书名用《》，中英文之间加半角空格。
- 表格结构、图片路径、脚注引用（`[^25-1]`）均与原文一一对应。

---

## 目录结构

```
cuda-programming-guide-zh/
├── README.md              本文件
├── TRANSLATION-GUIDE.md   翻译约定与术语表
├── 00-…06-*.md            各章译文（按原文顺序）
├── figures/               57 张插图 + manifest.json
├── en/chunks/             英文原文分片（提取自 PDF，供对照）
├── chunks/                中文译文分片（翻译工作单元）
├── assemble.py            把 chunks/ 合并成各章 md
└── check.py               校验译文与原文的结构一致性
```

### 重新生成

```bash
python3 assemble.py    # 合并分片 -> 各章 md
python3 check.py       # 校验结构（代码围栏、图片、表格行、脚注、标题数）
```

---

## 关于原文提取

本译本的底本是从原始 PDF（`../cuda-programming-guide.pdf`）用 PDFium 逐字符
提取后重建的 Markdown：

- 文本按 PDF 内嵌字体区分正文 / 等宽代码，据此还原代码块与缩进；
- 表格依据 PDF 中绘制的单元格矩形重建行列，列边界取自几何坐标而非猜测；
- 插图从原 PDF 按矢量包围盒裁切为 PNG，不重新绘制；
- 目录（TOC）用于校验标题编号与层级，并识别页眉页脚。

翻译过程中保留了原始的行结构，因此极少数跨页断句在中文里也保留了断行位置。
