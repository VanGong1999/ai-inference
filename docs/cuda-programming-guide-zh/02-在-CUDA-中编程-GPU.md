# 2 在 CUDA 中对 GPU 编程


## 2.1 CUDA C++ 入门

本章通过说明这些基本概念在 C++ 中是如何体现出来的，介绍 CUDA 编程模型中的一些基本概念。本编程指南聚焦于 CUDA Runtime API。CUDA Runtime API 是在 C++ 中使用 CUDA 最常用的方式，它构建在更底层的 CUDA Driver API 之上。「CUDA Runtime API 与 CUDA Driver API」一节讨论这两个 API 之间的区别，「CUDA Driver API」一节讨论编写混用这两者的代码。本指南假定已安装 CUDA Toolkit 和 NVIDIA Driver，并且系统中存在受支持的 NVIDIA GPU。有关安装所需 CUDA 组件的说明，请参见《CUDA Quickstart Guide》。


### 2.1.1 使用 NVCC 编译

用 C++ 编写的 GPU 代码通过 NVIDIA Cuda Compiler（即 nvcc）编译。nvcc 是一个编译器驱动程序，它简化了编译 C++ 或 PTX 代码的过程：它提供简单而熟悉的命令行选项，并通过调用实现各个编译阶段的一组工具来执行这些选项。本指南将展示可用于任意已安装 CUDA Toolkit 的 Linux 系统、Windows 命令行或 PowerShell，以及安装了 CUDA Toolkit 的 Windows Subsystem for Linux 的 nvcc 命令行。本指南的 nvcc 章节涵盖 nvcc 的常见使用场景，完整文档则由 nvcc 用户手册提供。


### 2.1.2 核函数

正如在 CUDA 编程模型简介中所提到的，在 GPU 上执行且可从主机调用的函数称为核函数。核函数被编写为可由许多并行线程同时运行。


#### 2.1.2.1 指定核函数

核函数的代码使用 __global__ 声明说明符来指定。这向编译器表明：该函数将针对 GPU 编译，并且可以以核函数启动的方式被调用。核函数启动是一种使核函数开始运行的操作，通常由 CPU 发起。核函数是返回类型为 void 的函数。

```cpp
// 核函数定义
__global__ void vecAdd(float* A, float* B, float* C)
{
}
```


#### 2.1.2.2 启动核函数

并行执行核函数的线程数是在核函数启动时指定的，这称为执行配置。同一核函数的不同调用可以使用不同的执行配置，例如不同的线程数或线程块数。从 CPU 代码启动核函数有两种方式：三重尖括号表示法和 cudaLaunchKernelEx。这里介绍的是最常用的启动方式——三重尖括号表示法。使用 cudaLaunchKernelEx 启动核函数的示例在第 3.1.1 节中给出并有详细讨论。


#### 2.1.2.2.1 三重尖括号表示法

三重尖括号表示法是 CUDA C++ 语言的一项扩展，用于启动核函数。之所以称为三重尖括号，是因为它使用三个尖括号字符来封装核函数启动的执行配置，即 <<< >>>。执行配置参数以逗号分隔的列表形式写在尖括号内，类似于函数调用的参数。下面给出 vecAdd 核函数的启动语法。

```cpp
 __global__ void vecAdd(float* A, float* B, float* C)
 {
 }
int main()
{
    ...
    // 核函数调用
    vecAdd<<<1, 256>>>(A, B, C);
    ...
}
```

三重尖括号表示法的前两个参数分别是网格维度和线程块维度。使用一维线程块或网格时，可以用整数指定维度。上面的代码启动了一个包含 256 个线程的线程块。每个线程将执行完全相同的核函数代码。在「线程与网格索引内建函数」一节中，我们会说明每个线程如何利用自己在线程块和网格中的索引来改变它所操作的数据。每个块的线程数存在上限，因为一个块的所有线程都驻留在同一个流多处理器（SM）上，必须共享该 SM 的资源。在当前的 GPU 上，一个线程块最多可以包含 1024 个线程。如果资源允许，一个 SM 上可以同时调度多个线程块。核函数启动相对于主机线程是异步的。也就是说，核函数将被设置为在 GPU 上执行，但主机代码不会等待核函数在 GPU 上完成（甚至开始）执行就会继续往下走。GPU 与 CPU 之间必须使用某种形式的同步

才能确定核函数已经完成。最基本的版本是完全同步整个 GPU，见「同步 CPU 与 GPU」。更精细的同步方法见「异步执行」。使用二维或三维的网格或线程块时，CUDA 类型 dim3 用作网格和线程块的维度参数。下面的代码片段展示了对 MatAdd 核函数的一次启动，使用 16×16 的线程块网格，每个线程块为 8×8。

```cpp
int main()
{
    ...
    dim3 grid(16,16);
    dim3 block(8,8);
    MatAdd<<<grid, block>>>(A, B, C);
    ...
}
```


#### 2.1.2.3 线程与网格索引内建函数

在核函数代码中，CUDA 提供了一组内建函数，用于访问执行配置的参数以及线程或块的索引。

- threadIdx 给出线程在其线程块内的索引。线程块中的每个线程都有不同的索引。
- blockDim 给出线程块的维度，该维度在核函数启动的执行配置中指定。
- blockIdx 给出线程块在网格中的索引。每个线程块都有不同的索引。
- gridDim 给出网格的维度，该维度在核函数启动时的执行配置中指定。

每个内建函数都是一个三分量向量，带有 .x、.y 和 .z 成员。启动配置中未指定的维度默认为 1。threadIdx 和 blockIdx 从 0 开始索引。也就是说，threadIdx.x 的取值范围从 0 到 blockDim.x-1（含）。.y 和 .z 在各自维度上的行为相同。同理，blockIdx.x 的取值范围从 0 到 gridDim.x-1（含），.y 和 .z 维度亦然。这些使单个线程能够识别自己应当承担的工作。回到 vecAdd 核函数，该核函数接受三个参数，每个都是一个浮点向量。核函数对 A 和 B 逐元素相加，并把结果存入 C。核函数被并行化，使每个线程执行一次加法。它计算哪个元素由其线程索引和网格索引决定。

```cpp
__global__ void vecAdd(float* A, float* B, float* C)
{
   // 计算该线程负责计算的元素
   int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
   // 执行计算
   C[workIndex] = A[workIndex] + B[workIndex];
}
int main()
```

```cpp
{
    ...
    // A、B 和 C 是包含 1024 个元素的向量
    vecAdd<<<4, 256>>>(A, B, C);
    ...
}
```

在这个例子中，使用 4 个包含 256 个线程的线程块来对一个含 1024 个元素的向量做加法。在第一个线程块中，blockIdx.x 为零，因此每个线程的 workIndex 就是它的 threadIdx.x。在第二个线程块中，blockIdx.x 为 1，因此 blockDim.x * blockIdx.x 等于 blockDim.x，本例中即 256。第二个线程块中每个线程的 workIndex 是其 threadIdx.x + 256。在第三个线程块中，workIndex 为 threadIdx.x + 512。这种对 workIndex 的计算方式在一维并行化中非常常见。扩展到二维或三维时，通常在各维度上遵循相同的模式。


#### 2.1.2.3.1 边界检查

上面给出的例子假定向量长度是线程块大小的整数倍，本例中线程块大小为 256 个线程。为了让核函数能处理任意向量长度，我们可以加入检查，确保内存访问不超出数组边界，如下所示，然后启动一个线程块，其中会有一些线程不参与工作。

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
     // 计算该线程负责计算的元素
     int workIndex = threadIdx.x + blockDim.x * blockIdx.x;
     if(workIndex < vectorLength)
     {
         // 执行计算
         C[workIndex] = A[workIndex] + B[workIndex];
     }
}
```

使用上述核函数代码，可以启动比实际需要更多的线程，而不会导致对数组的越界访问。当 workIndex 超过 vectorLength 时，线程退出而不做任何工作。在一个块中启动不参与工作的额外线程不会带来很大的开销，但应避免启动其中没有任何线程做工作的线程块。该核函数现在可以处理长度不是块大小整数倍的向量。所需的线程块数量可以这样计算：将所需线程数（本例中即向量长度）除以每块线程数，然后向上取整，也就是所需线程数除以每块线程数的整数除法结果再向上取整。把它写成一次整数除法的常见方式如下。通过在整数除法之前加上线程数 - 1，它就具有了向上取整函数的效果：只有当向量长度不能被每块线程数整除时，才会额外增加一个线程块。

```cpp
// vectorLength 是一个整数，用于存储向量中的元素个数
int threads = 256;
int blocks = (vectorLength + threads-1)/threads;
vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
```

CUDA Core Compute Library（CCCL）提供了一个便利的工具函数 cuda::ceil_div，用于完成这种

向上取整除法，以计算核函数启动所需的块数。包含头文件 <cuda/cmath> 即可使用该工具。

```cpp
// vectorLength 是一个整数，用于存储向量中的元素个数
int threads = 256;
int blocks = cuda::ceil_div(vectorLength, threads);
vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
```

这里选择每个块 256 个线程是任意的，但这个值往往是一个很好的起点。


### 2.1.3 GPU 计算中的内存

要使用上面展示的 vecAdd 核函数，数组 A、B 和 C 必须位于 GPU 可访问的内存中。有几种不同的做法，这里将展示其中两种。其他方法将在后面关于统一内存的章节中介绍。运行在 GPU 上的代码可用的内存空间在「GPU 内存」中做过介绍，并在「GPU 设备内存空间」中有更详细的说明。


#### 2.1.3.1 统一内存

统一内存是 CUDA 运行时的一项特性，它让 NVIDIA Driver 管理数据在主机与设备之间的移动。内存通过 cudaMallocManaged API 分配，或通过使用 __managed__ 说明符声明变量来分配。NVIDIA Driver 会确保当 GPU 或 CPU 尝试访问时，内存始终是可访问的。下面的代码展示了一个完整的函数，用于启动 vecAdd 核函数，其输入和输出向量都使用将在 GPU 上使用的统一内存。cudaMallocManaged 分配的缓冲区可以从 CPU 或 GPU 访问。这些缓冲区通过 cudaFree 释放。

```cpp
void unifiedMemExample(int vectorLength)
{
    // 指向内存向量的指针
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    // 使用统一内存分配缓冲区
    cudaMallocManaged(&A, vectorLength*sizeof(float));
    cudaMallocManaged(&B, vectorLength*sizeof(float));
    cudaMallocManaged(&C, vectorLength*sizeof(float));
    // 在主机上初始化向量
    initArray(A, vectorLength);
    initArray(B, vectorLength);
    // 启动核函数。统一内存将确保 A、B 和 C
    // 可被 GPU 访问
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, vectorLength);
    // 等待核函数执行完成
    cudaDeviceSynchronize();
```

```cpp
    // 在 CPU 上串行执行计算以便比较
    serialVecAdd(A, B, comparisonResult, vectorLength);
    // 确认 CPU 和 GPU 得到了相同的答案
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Unified Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Unified Memory: Error - CPU and GPU answers do not match\n");
    }
    // 清理
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    free(comparisonResult);
}
```

统一内存在 CUDA 支持的所有操作系统和 GPU 上都受支持，但其底层机制和性能可能因系统架构而异。「统一内存」提供了更多细节。在某些 Linux 系统上（例如带有地址转换服务或异构内存管理的系统），所有系统内存自动就是统一内存，无需使用 cudaMallocManaged 或 __managed__ 说明符。


#### 2.1.3.2 显式内存管理

显式管理内存分配以及内存空间之间的数据迁移，有助于提升应用性能，不过代码也会变得更冗长。下面的代码使用 cudaMalloc 显式地在 GPU 上分配内存。GPU 上的内存使用与上一个示例中统一内存相同的 cudaFree API 释放。

```cpp
void explicitMemExample(int vectorLength)
{
    // 指向主机内存的指针
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    // 指向设备内存的指针
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;
    //使用 cudaMallocHost API 分配主机内存。当缓冲区将用于 CPU 与 GPU 内存之间的
    //拷贝时，这是最佳实践
    cudaMallocHost(&A, vectorLength*sizeof(float));
    cudaMallocHost(&B, vectorLength*sizeof(float));
```

```cpp
    cudaMallocHost(&C, vectorLength*sizeof(float));
    // 在主机上初始化向量
    initArray(A, vectorLength);
    initArray(B, vectorLength);
    // 开始分配并拷贝
    // 在 GPU 上分配内存
    cudaMalloc(&devA, vectorLength*sizeof(float));
    cudaMalloc(&devB, vectorLength*sizeof(float));
    cudaMalloc(&devC, vectorLength*sizeof(float));
    // 将数据拷贝到 GPU
    cudaMemcpy(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength*sizeof(float));
    // 结束分配并拷贝
    // 启动核函数
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    // 等待核函数执行完成
    cudaDeviceSynchronize();
    // 将结果拷贝回主机
    cudaMemcpy(C, devC, vectorLength*sizeof(float), cudaMemcpyDefault);
    // 在 CPU 上串行执行计算以便比较
    serialVecAdd(A, B, comparisonResult, vectorLength);
    // 确认 CPU 和 GPU 得到了相同的答案
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Explicit Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Explicit Memory: Error - CPU and GPU answers to not match\n");
    }
    // 清理
    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
    free(comparisonResult);
}
```

CUDA API cudaMemcpy 用于把数据从驻留在 CPU 上的缓冲区拷贝到驻留在 GPU 上的缓冲区。除了目标指针、源指针和以字节为单位的大小之外，cudaMemcpy 的最后一个参数

是一个 cudaMemcpyKind_t。它可以取如下值：

- cudaMemcpyHostToDevice，用于从 CPU 到 GPU 的拷贝
- cudaMemcpyDeviceToHost，用于从 GPU 到 CPU 的拷贝
- cudaMemcpyDeviceToDevice，用于同一 GPU 内部或 GPU 之间的拷贝

在这个例子中，cudaMemcpyDefault 作为最后一个参数传给 cudaMemcpy。这会让 CUDA 根据源指针和目标指针的值来确定要执行的拷贝类型。cudaMemcpy API 是同步的。也就是说，在拷贝完成之前它不会返回。异步拷贝在「CUDA 流中的内存传输启动」一节中介绍。代码使用 cudaMallocHost 在 CPU 上分配内存。这会在主机上分配页锁定内存，可以提升拷贝性能，并且是异步内存传输所必需的。一般来说，对将要用于与 GPU 之间数据传输的 CPU 缓冲区，使用页锁定内存是好做法。如果页锁定的主机内存过多，某些系统上的性能可能会下降。最佳做法是只对将要用于向 GPU 发送或从 GPU 接收数据的缓冲区加页锁定。


#### 2.1.3.3 内存管理与应用性能

从上面的例子可以看出，显式内存管理更为冗长，需要程序员显式指定主机与设备之间的拷贝。这正是显式内存管理的优点与缺点：它让人能更好地控制数据在主机与设备之间何时被拷贝、内存驻留在何处，以及究竟在何处分配了哪一块内存。显式内存管理可以通过控制内存传输并将其与其他计算重叠来获得性能提升的机会。在使用统一内存时，CUDA 提供了一些 API（将在「内存提示与预取」中介绍），它们向管理内存的 NVIDIA 驱动提供提示，从而在使用统一内存时也能获得显式内存管理带来的部分性能收益。


### 2.1.4 同步 CPU 与 GPU

正如在「启动核函数」中提到的，核函数启动相对于调用它们的 CPU 线程是异步的。这意味着 CPU 线程的控制流会在核函数完成之前，甚至可能在核函数启动之前就继续执行。为了保证在主机代码继续往下走之前核函数已完成执行，必须使用某种同步机制。同步 GPU 与主机线程最简单的办法是使用 cudaDeviceSynchronize，它会阻塞主机线程，直到 GPU 上先前发出的所有工作都已完成。在本章的示例中这样就够了，因为 GPU 上只执行单个操作。在规模更大的应用中，可能有多个流在 GPU 上执行工作，而 cudaDeviceSynchronize 会等待所有流中的工作完成。在这类应用中，建议使用「流同步 API」只与特定的流同步，或者使用 CUDA 事件。这些将在「异步执行」一章中详细介绍。


### 2.1.5 综合起来

下面的代码清单展示了本章引入的简单向量加法核函数的完整代码，以及用于检查验证所得结果是否正确的全部主机代码和工具函数。这些示例默认使用 1024 的向量长度，但也接受在可执行文件的命令行中指定不同的向量长度。


## 统一内存

```cpp
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
void initArray(float* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = rand() / (float)RAND_MAX;
    }
}
void serialVecAdd(float* A, float* B, float* C, int length)
{
    for(int i=0; i<length; i++)
    {
        C[i] = A[i] + B[i];
    }
}
bool vectorApproximatelyEqual(float* A, float* B, int length, float epsilon=0.
```

,→00001)

```cpp
{
    for(int i=0; i<length; i++)
    {
        if(fabs(A[i] -B[i]) > epsilon)
        {
            printf("Index %d mismatch: %f != %f", i, A[i], B[i]);
            return false;
        }
    }
    return true;
}
//unified-memory-begin
void unifiedMemExample(int vectorLength)
{
    // 指向内存向量的指针
```

```cpp
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    // 使用统一内存分配缓冲区
    cudaMallocManaged(&A, vectorLength*sizeof(float));
    cudaMallocManaged(&B, vectorLength*sizeof(float));
    cudaMallocManaged(&C, vectorLength*sizeof(float));
    // 在主机上初始化向量
    initArray(A, vectorLength);
    initArray(B, vectorLength);
    // 启动核函数。统一内存将确保 A、B 和 C
    // 可被 GPU 访问
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(A, B, C, vectorLength);
    // 等待核函数执行完成
    cudaDeviceSynchronize();
    // 在 CPU 上串行执行计算以便比较
    serialVecAdd(A, B, comparisonResult, vectorLength);
    // 确认 CPU 和 GPU 得到了相同的答案
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Unified Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Unified Memory: Error - CPU and GPU answers do not match\n");
    }
    // 清理
    cudaFree(A);
    cudaFree(B);
    cudaFree(C);
    free(comparisonResult);
}
//unified-memory-end
int main(int argc, char** argv)
{
    int vectorLength = 1024;
    if(argc >=2)
    {
        vectorLength = std::atoi(argv[1]);
    }
```

```cpp
    unifiedMemExample(vectorLength);
    return 0;
}
```

显式内存管理

```cpp
#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <cuda/cmath>
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
void initArray(float* A, int length)
{
     std::srand(std::time({}));
    for(int i=0; i<length; i++)
    {
        A[i] = rand() / (float)RAND_MAX;
    }
}
void serialVecAdd(float* A, float* B, float* C, int length)
{
    for(int i=0; i<length; i++)
    {
        C[i] = A[i] + B[i];
    }
}
bool vectorApproximatelyEqual(float* A, float* B, int length, float epsilon=0.
```

,→00001)

```cpp
{
    for(int i=0; i<length; i++)
    {
        if(fabs(A[i] -B[i]) > epsilon)
        {
            printf("Index %d mismatch: %f != %f", i, A[i], B[i]);
            return false;
        }
    }
    return true;
```

```cpp
}
//explicit-memory-begin
void explicitMemExample(int vectorLength)
{
    // 指向主机内存的指针
    float* A = nullptr;
    float* B = nullptr;
    float* C = nullptr;
    float* comparisonResult = (float*)malloc(vectorLength*sizeof(float));
    // 指向设备内存的指针
    float* devA = nullptr;
    float* devB = nullptr;
    float* devC = nullptr;
    //使用 cudaMallocHost API 分配主机内存。当缓冲区将用于 CPU 与 GPU 内存之间的
    //拷贝时，这是最佳实践
    cudaMallocHost(&A, vectorLength*sizeof(float));
    cudaMallocHost(&B, vectorLength*sizeof(float));
    cudaMallocHost(&C, vectorLength*sizeof(float));
    // 在主机上初始化向量
    initArray(A, vectorLength);
    initArray(B, vectorLength);
    // 开始分配并拷贝
    // 在 GPU 上分配内存
    cudaMalloc(&devA, vectorLength*sizeof(float));
    cudaMalloc(&devB, vectorLength*sizeof(float));
    cudaMalloc(&devC, vectorLength*sizeof(float));
    // 将数据拷贝到 GPU
    cudaMemcpy(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength*sizeof(float));
    // 结束分配并拷贝
    // 启动核函数
    int threads = 256;
    int blocks = cuda::ceil_div(vectorLength, threads);
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    // 等待核函数执行完成
    cudaDeviceSynchronize();
    // 将结果拷贝回主机
    cudaMemcpy(C, devC, vectorLength*sizeof(float), cudaMemcpyDefault);
    // 在 CPU 上串行执行计算以便比较
    serialVecAdd(A, B, comparisonResult, vectorLength);
    // 确认 CPU 和 GPU 得到了相同的答案
```

```cpp
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength))
    {
        printf("Explicit Memory: CPU and GPU answers match\n");
    }
    else
    {
        printf("Explicit Memory: Error - CPU and GPU answers to not match\n");
    }
    // 清理
    cudaFree(devA);
    cudaFree(devB);
    cudaFree(devC);
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
    free(comparisonResult);
}
//explicit-memory-end
int main(int argc, char** argv)
{
    int vectorLength = 1024;
    if(argc >=2)
    {
        vectorLength = std::atoi(argv[1]);
    }
    explicitMemExample(vectorLength);
    return 0;
}
```

这些示例可以按如下方式使用 nvcc 构建并运行：

```cpp
$ nvcc vecAdd_unifiedMemory.cu -o vecAdd_unifiedMemory
$ ./vecAdd_unifiedMemory
Unified Memory: CPU and GPU answers match
$ ./vecAdd_unifiedMemory 4096
Unified Memory: CPU and GPU answers match
$ nvcc vecAdd_explicitMemory.cu -o vecAdd_explicitMemory
$ ./vecAdd_explicitMemory
Explicit Memory: CPU and GPU answers match
$ ./vecAdd_explicitMemory 4096
Explicit Memory: CPU and GPU answers match
```

在这些示例中，所有线程都在做各自独立的工作，不需要相互协调或同步。线程通常需要与其他线程协作和通信才能完成工作。块内的线程可以通过共享内存共享数据，并通过同步来协调内存访问。块级同步最基本的机制是 __syncthreads() 内建函数，它充当一个屏障，块中所有线程都必须等待，之后才允许任何线程

继续执行。「共享内存」给出了使用共享内存的示例。为了高效协作，共享内存应当是位于各处理器核心附近的低延迟内存（很像 L1 cache），而 __syncthreads() 应当是轻量级的。__syncthreads() 只同步单个线程块内的线程。块之间的同步只在特定情形下受支持。例如，线程块集群允许集群内的块进行同步，而 Cooperative Groups API 提供了创建跨块同步域的机制。当同步保持在单个线程块内时，通常能获得最佳性能。线程块仍然可以使用原子内存函数来处理共同结果，这将在后面的章节中介绍。第 3.2.4 节介绍了 CUDA 同步原语，它们提供了非常细粒度的控制，可最大化性能和资源利用率。


### 2.1.6 运行时初始化

CUDA 运行时会为系统中的每个设备创建一个 CUDA 上下文。该上下文是此设备的主上下文，并在第一次需要在该设备上拥有活动上下文的运行时函数调用时被初始化。该上下文由应用程序的所有主机线程共享。作为上下文创建的一部分，设备代码会在必要时进行即时编译并被加载到设备内存中。这一切都是透明进行的。CUDA 运行时创建的主上下文可以按「运行时与驱动 API 之间的互操作」中所述从驱动 API 访问，以实现互操作。自 CUDA 12.0 起，cudaInitDevice 和 cudaSetDevice 调用会初始化运行时以及与指定设备关联的主上下文。如果在调用它们之前就出现运行时 API 请求，运行时会隐式使用设备 0 并按需自行初始化。这一点在测量运行时函数调用的耗时以及解释首次进入运行时时返回的错误代码时很重要。在 CUDA 12.0 之前，cudaSetDevice 不会初始化运行时。cudaDeviceReset 会销毁当前设备的主上下文。如果在主上下文被销毁之后调用 CUDA 运行时 API，将会为该设备创建一个新的主上下文。

**注意**

CUDA 接口使用全局状态，该状态在主机程序启动期间初始化，在主机程序终止期间销毁。在 main 之后的程序启动或终止阶段使用其中任何接口（隐式或显式）都会导致未定义行为。自 CUDA 12.0 起，cudaSetDevice 在为宿主线程更改当前设备之后，会显式初始化运行时（如果尚未初始化）。CUDA 的早期版本会延迟

运行时初始化，直到 cudaSetDevice 之后第一次运行时调用时才进行。

因此，检查 cudaSetDevice 的返回值以发现初始化错误非常重要。参考手册中错误处理和版本管理章节里的运行时函数

不会初始化运行时。


### 2.1.7 CUDA 中的错误检查

每个 CUDA API 都返回一个枚举类型 cudaError_t 的值。在示例代码中，这些错误通常不会被检查。在生产应用中，最佳做法是始终检查并处理

每一次 CUDA API 调用的返回值。当没有错误时，返回的值为 cudaSuccess。许多应用选择实现一个这样的工具宏，如下所示

```cpp
#define CUDA_CHECK(expr_to_check) do { \
    cudaError_t result = expr_to_check; \
    if(result != cudaSuccess) \
    { \
        fprintf(stderr, \
                "CUDA Runtime Error: %s:%i:%d = %s\n", \
                __FILE__, \
                __LINE__, \
                result,\
                cudaGetErrorString(result)); \
    } \
} while(0)
```

该宏使用 cudaGetErrorString API，它返回一段人类可读的字符串，描述特定 cudaError_t 值的含义。使用上述宏时，应用程序会在 CUDA_CHECK(expression) 宏中调用 CUDA 运行时 API，如下所示：

```cpp
CUDA_CHECK(cudaMalloc(&devA, vectorLength*sizeof(float)));
CUDA_CHECK(cudaMalloc(&devB, vectorLength*sizeof(float)));
CUDA_CHECK(cudaMalloc(&devC, vectorLength*sizeof(float)));
```

如果这些调用中的任何一个检测到错误，都会使用该宏打印到 stderr。该宏常见于较小的项目，但在规模更大的应用中，可以将其改造为适配日志系统或其他错误处理机制。

**注意**
需要注意的是，从任何 CUDA API 调用返回的错误状态也可能表示

先前发出的异步操作所产生的错误。「异步错误处理」一节对此有更详细的说明。


#### 2.1.7.1 错误状态

CUDA 运行时为每个主机线程维护一个 cudaError_t 状态。该值默认为 cudaSuccess，并在发生错误时被覆盖。cudaGetLastError 返回当前错误状态，然后将其重置为 cudaSuccess。或者，cudaPeekAtLastError 返回错误状态但不重置它。使用三重尖括号表示法启动核函数不会返回 cudaError_t。良好的做法是在核函数启动后立即检查错误状态，以检测核函数启动中的即时错误或核函数启动之前的异步错误。在核函数启动后立即检查错误状态得到 cudaSuccess，并不意味着核函数已成功执行，甚至不意味着它已开始执行。它只验证了传递给运行时的核函数启动参数和执行配置没有触发任何错误，并且错误状态不是核函数启动之前的既有错误或异步错误。


#### 2.1.7.2 异步错误

CUDA 核函数启动和许多运行时 API 都是异步的。异步 CUDA 运行时 API 将在「异步执行」中详细讨论。CUDA 错误状态会在发生错误时被设置并覆盖。这意味着，在异步操作执行期间发生的错误，只有在下一次检查错误状态时才会被报告。如前所述，这可能是一次 cudaGetLastError 或 cudaPeekAtLastError 调用，也可能是任何返回 cudaError_t 的 CUDA API。当 CUDA 运行时 API 函数返回错误时，错误状态不会被清除。这意味着，来自异步错误的错误码（例如核函数中的非法内存访问）会被每一个 CUDA 运行时 API 返回，直到通过调用 cudaGetLastError 清除错误状态为止。

```cpp
vecAdd<<<blocks, threads>>>(devA, devB, devC);
// 核函数启动后检查错误状态
CUDA_CHECK(cudaGetLastError());
// 等待核函数执行完成
// CUDA_CHECK 将报告执行期间发生的错误
```

,→kernel

```cpp
CUDA_CHECK(cudaDeviceSynchronize());
```

**注意**

cudaError_t 值 cudaErrorNotReady 可能由 cudaStreamQuery 和

cudaEventQuery 返回，它不被视为错误，也不会被 cudaPeekAtLastError 或

cudaGetLastError 报告。


#### 2.1.7.3 CUDA_LOG_FILE

识别 CUDA 错误的另一个好办法是使用 CUDA_LOG_FILE 环境变量。当设置该环境变量时，CUDA 驱动会把遇到的错误消息写入该环境变量所指定路径的文件。例如，考虑下面这段错误的 CUDA 代码，它试图启动一个大于任何架构所支持上限的线程块。

```cpp
__global__ void k()
{ }
int main()
{
        k<<<8192, 4096>>>(); // 非法的块大小
        CUDA_CHECK(cudaGetLastError());
        return 0;
}
```

构建并运行之后，核函数启动后的检查会使用第 2.1.7 节中说明的宏检测并报告该错误。

```cpp
$ nvcc errorLogIllustration.cu -o errlog
$ ./errlog
CUDA Runtime Error: /home/cuda/intro-cpp/errorLogIllustration.cu:24:1 =
```

,→invalid argument

然而，当应用程序在设置 CUDA_LOG_FILE 指向一个文本文件的情况下运行时，该文件会包含关于该错误的更多信息。

```cpp
$ env CUDA_LOG_FILE=cudaLog.txt ./errlog
CUDA Runtime Error: /home/cuda/intro-cpp/errorLogIllustration.cu:24:1 =
```

,→invalid argument

```cpp
$ cat cudaLog.txt
[12:46:23.854][137216133754880][CUDA][E] One or more of block dimensions of
```

,→(4096,1,1) exceeds corresponding maximum value of (1024,1024,64)

```cpp
[12:46:23.854][137216133754880][CUDA][E] Returning 1 (CUDA_ERROR_INVALID_
```

,→VALUE) from cuLaunchKernel 将 CUDA_LOG_FILE 设置为 stdout 或 stderr 会分别把内容打印到标准输出和标准错误。通过使用 CUDA_LOG_FILE 环境变量，即使应用程序没有对 CUDA 返回值实现适当的错误检查，也有可能捕获并识别 CUDA 错误。这种做法在调试时可能非常有力，但仅靠该环境变量并不能让应用程序在运行时处理和从 CUDA 错误中恢复。CUDA 的错误日志管理功能还允许向驱动注册一个回调函数，只要检测到错误就会调用它。这可用于在运行时捕获和处理错误，也可以把 CUDA 错误日志无缝地集成到应用程序已有的日志系统中。第 4.10 节给出了 CUDA 错误日志管理功能的更多示例。错误日志管理和 CUDA_LOG_FILE 在 NVIDIA Driver 版本 r570 及更高版本中可用。


### 2.1.8 设备函数与主机函数

__global__ 说明符用于指示核函数的入口点，也就是将被调用以在 GPU 上并行执行的函数。核函数通常从主机启动，但也可以使用动态并行在另一个核函数内部启动核函数。__device__ 说明符表示该函数应针对 GPU 编译，并且可以从其他 __device__ 或 __global__ 函数调用。函数（包括类成员函数、仿函子和 lambda）可以像下面的示例那样同时被指定为 __device__ 和 __host__。


### 2.1.9 变量说明符

CUDA 说明符可用于静态变量声明，以控制其存放位置。

- __device__ 指定变量存储在全局内存中
- __constant__ 指定变量存储在常量内存中
- __managed__ 指定变量以统一内存的形式存储
- __shared__ 指定变量存储在共享内存中

当变量在 __device__ 或 __global__ 函数内部声明且没有任何说明符时，它会尽可能分配到寄存器，必要时则分配到局部内存。任何在 __device__ 或 __global__ 函数外部声明且没有说明符的变量都将分配在系统内存中。


#### 2.1.9.1 检测设备端编译

当函数被指定为 __host__ __device__ 时，编译器会为该函数同时生成 GPU 代码和 CPU 代码。在这类函数中，可能需要使用预处理器来为函数仅指定 GPU 或 CPU 版本的代码。检查 __CUDA_ARCH_ 是否被定义是实现此目的最常用的方法，如下面的示例所示。


### 2.1.10 线程块集群

从计算能力 9.0 开始，CUDA 编程模型包含一个称为线程块集群的可选层级，它由若干线程块组成。与线程块中的线程保证被协同调度到同一个流多处理器上类似，集群中的线程块也保证被协同调度到 GPU 中的一个 GPU Processing Cluster（GPC）上。与线程块类似，集群也被组织成一维、二维或三维的线程块集群网格，如图 5 所示。集群中的线程块数量可以由用户定义，在 CUDA 中支持的可移植集群大小最多为 8 个线程块。请注意，在 GPU 硬件或 MIG 配置小到无法支持 8 个多处理器的情况下，最大集群大小将相应减小。对这些较小配置以及支持超过 8 的线程块集群大小的较大配置的识别是架构相关的，可以使用 cudaOccupancyMaxPotentialClusterSize API 查询。集群中的所有线程块都保证被协同调度到同一个 GPU Processing Cluster（GPC）上同时执行，并允许集群中的线程块使用 Cooperative Groups API 的 cluster.sync() 执行硬件支持的同步。集群组还提供成员函数，分别可以使用 num_threads() 和 num_blocks() API 以线程数或块数查询集群组的大小。线程或块在集群组中的秩可以分别使用 dim_threads() 和 dim_blocks() API 查询。属于某个集群的线程块可以访问分布式共享内存，它是集群中所有线程块共享内存的合并体。集群中的线程块能够对分布式共享内存中的任意地址进行读、写和原子操作。「分布式共享内存」给出了在分布式共享内存中执行直方图统计的示例。

**注意**
在使用集群支持启动的核函数中，出于兼容性考虑，gridDim 变量仍然表示以线程块数量计算的尺寸。块在集群中的秩可以使用 Cooperative Groups API 查找。


#### 2.1.10.1 在三重尖括号表示法中使用集群启动

线程块集群可以在核函数中使用编译期核函数属性 __cluster_dims__(X,Y,Z) 启用，也可以使用 CUDA 核函数启动 API cudaLaunchKernelEx 启用。下面的示例展示了如何使用编译期核函数属性启动一个集群。使用核函数属性时，集群大小在编译期固定，此后就可以使用经典的 <<< , >>> 启动核函数。如果核函数使用了编译期集群大小，则在启动核函数时无法修改集群大小。

```cpp
// 核函数定义
// X 维度上的编译期集群大小为 2，Y 和 Z 维度上为 1
__global__ void __cluster_dims__(2, 1, 1) cluster_kernel(float *input, float*
```

,→output)

```cpp
{
}
int main()
{
```

```cpp
float *input, *output;
// 使用编译期集群大小的核函数调用
dim3 threadsPerBlock(16, 16);
dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);
// 网格维度不受集群启动的影响，仍然
```

,→enumerated

```cpp
    // 按块数进行枚举。
    // 网格维度必须是集群大小的整数倍。
    cluster_kernel<<<numBlocks, threadsPerBlock>>>(input, output);
}
```

## 2.2 CUDA Python 简介

本章介绍如何在 Python 中进行 CUDA 核函数编程。CUDA Python 生态系统封装了一个规模庞大且不断演进的工具与库生态。本章先介绍其中的一些组件，然后使用其中几个来说明如何在 Python 中编写并执行 GPU 代码。在 Python 中利用 GPU 计算的方式多种多样，其中许多并不需要显式编写 GPU 核函数。CUDA Python 生态系统的某些组件提供了可直接在 GPU 上完成其操作的函数，开发者无需做任何特定的 GPU 控制或编码。NVIDIA 加速计算中心提供了一份《Accelerated Python 用户指南》，介绍并讨论了许多使 Python 中的 GPU 加速计算成为可能的库与工具。对于希望尽快、轻松地在 Python 中使用 GPU，而不一定直接编写 GPU 代码的用户来说，该资源是一个很好的起点。另一方面，本章聚焦于对 GPU 的直接控制，以及编写在 GPU 上执行的 Python 核函数。本章聚焦于用 Python 进行 CUDA 单指令多线程（SIMT）编程。


### 2.2.1 CUDA Python 生态系统

CUDA Python 是一个在 Python 中实现 GPU 计算的工具与库生态系统。下面这个列表介绍了 CUDA Python 的主要组成部分，其中并非所有部分都是本章内容所必需的。该列表改编自 CUDA Python github 仓库中的完整列表。主要组件 - 用于 GPU 控制以及运行库提供的 GPU 代码

- cuda.core - 面向 CUDA 控制的 Python 风格接口，例如内存管理和设备管理。它为 Python 提供了 CUDA Runtime 为 CUDA C++ 所提供的功能。
- cuda.compute - 一个 Python 模块，提供由 CUDA Core Compute Library（CCCL）提供的 GPU 加速函数。
- CuPy - 一个 Python 库，提供 Numpy 例程的 GPU 加速版本，以及 ndarray 数据容器的 GPU 加速版本。


## 核函数编写组件

- cuda.lang - 一种 Python 领域特定语言（DSL），用于在 SIMT 编程模型中使用 Python 语言的一个子集编写 CUDA 核函数和设备函数。

- cuda.coop - 一个 Python 模块，提供 CUDA Core Compute Library（CCCL）中可通过设备调用的（使用 cuda.lang）原语。
- cuda.tile - 一种 Python 领域特定语言（DSL），用于在 Tile 编程模型中编写 CUDA 核函数和设备函数。


## 其他组件

- cuda.pathfinder - 用于在 Python 环境中定位已安装 CUDA 组件的实用工具
- cuda.bindings - 面向 CUDA 库与实用工具的底层 Python 绑定，包括 CUDA Driver API、CUDA Runtime API、NVRTC、NVVM 等。cuda.bindings 通过 CUDA Driver 和 CUDA Runtime 组件提供与 cuda.core 相同的功能。不过，cuda.bindings 是以 C 语言 API 的 Python 封装形式提供这些功能，而不是原生的 Python 风格接口。


#### 2.2.1.1 在 Python 中使用 CUDA 库

CUDA C++ 拥有一个丰富的库生态系统，无需直接编写核函数或 GPU 代码即可实现 GPU 加速。CUDA C++ 于 2006 年推出时，库的数量很少，开发者基本上不得不自己编写 GPU 核函数代码。此后，大量的库被开发出来，使开发者能够在几乎不编写（或完全不编写）GPU 代码的情况下利用 C++ 中的 GPU 计算。CUDA Python 生态系统的演进方向则恰恰相反：在能够使用 Python 语法和语义直接编写自定义核函数之前，诸如 CuPy 之类的 Python 库就已为 Python 开发者提供了计算与算法的 GPU 加速实现。其中许多库为用 CUDA C++ 实现的 GPU 代码提供了 Python 绑定。在 CUDA 的现代时代，只要这些库能提供满足你需求的表现力，通常都建议优先使用 GPU 加速库。这些库中的许多实现是由 GPU 计算专家调优过的。当库不可用或不足够时，在 Python 中也可以像在 C++ 中一样直接编写 GPU 核函数和设备函数。


#### 2.2.1.2 本章的范围

尽管开发者应当在可能的情况下优先使用库，本章余下部分将介绍当开发者需要在 Python 中编写自定义 GPU 代码时应当如何处理。本章介绍如何以第 2.1 节针对 C++ 所采用的方式，在 GPU 上编写并运行自定义的 Python 代码：首先说明如何指定一个 GPU 核函数，然后说明如何使用 cuPy 提供的 GPU 加速 ndarray 在 GPU 上分配内存并实现 CPU 与 GPU 之间的通信。


#### 2.2.1.3 环境准备

总的来说，CUDA Python 生态系统的大多数组件都可以在 PyPi 上获取，并可以使用 pip 命令或任何流行的 Python 包管理器进行安装。所有包都要求系统上已安装最新版的 NVIDIA 驱动。编写或运行 CUDA Python 应用程序通常并不需要 CUDA Toolkit。有关为不同平台安装和配置 CUDA Python 的信息，请参阅 NVIDIA 开发者专区上的 CUDA Python。


#### 2.2.1.4 运行 CUDA Python 应用程序

CUDA Python 应用程序，无论使用的是 GPU 加速库还是用户自己编写的 GPU 代码，其运行方式都与常规 Python 应用程序相同。在本节中，示例始终通过命令行运行，如下所示，通过调用 python3 来执行名为 cuda-python-app.py 的程序。

```cpp
$ python3 cuda-python-app.py
```


### 2.2.2 Python 中的 SIMT 核函数

正如在 CUDA 编程模型引言中所述，在 GPU 上执行且可从主机调用的函数称为核函数。CUDA 提供两种不同的模型：单指令多线程（SIMT）和 CUDA tile。SIMT 核函数的设计目的是让许多并行线程同时运行。这一概念在 CUDA Python 和 CUDA C++ 中是一样的。本章使用 SIMT 核函数来介绍 CUDA Python。


#### 2.2.2.1 指定核函数

在 CUDA Python 中指定核函数之前，必须导入 numba.cuda 包。通常的导入方式如下所示。

```cpp
from numba import cuda
```

这会导入 numba.cuda 包，并使我们能够使用该包提供的 cuda 命名空间中的各个组件。若要在 CUDA Python 中将一个函数指定为核函数，请如上所示，将装饰器 @cuda.jit 放在函数定义的上一行。

```cpp
from numba import cuda
@cuda.jit
def function(input_array, output_array):
    ...
```

这将导致该核函数在首次启动时针对当前活动的 GPU 进行 JIT 编译。当未指定其他 GPU 时（正如本节中所示的示例那样），将使用默认的 CUDA 设备。


#### 2.2.2.2 启动核函数

执行核函数的线程数是核函数启动的一部分参数。这称为执行配置。核函数的每次调用都可以拥有各自唯一的执行配置，例如不同的块大小或不同的线程块数量。


#### 2.2.2.2.1 核函数启动

要启动核函数，需将执行配置放在方括号 [ ] 中，位置在核函数名称之后、函数参数之前。参数的顺序与第 2.1.2.2.1 节中介绍的 C++ 三尖括号记法相同，具体如下：

```cpp
kernel_name[number_of_thread_blocks, threads_per_block](arguments, ...)
```

下面的代码片段展示了如何在 Python 源文件中定义并随后调用一个核函数。

```cpp
from numba import cuda
@cuda.jit
```

```cpp
def my_kernel(input, output):
    ...
## 启动核函数
my_kernel[num_thread_blocks, threads_per_block](in_array, out_array)
```

每个块中的线程数存在上限，因为一个块中的所有线程都驻留在同一个流多处理器（SM）上，必须共享该 SM 的资源。在当前的 GPU 上，一个线程块最多可包含 1024 个线程。如果资源允许，可以在同一个 SM 上同时调度多个线程块。


#### 2.2.2.2.2 多维网格与线程块

在 CUDA 中，线程块以及线程块构成的网格可以是 1 维、2 维或 3 维。当网格或线程块是一维时，在指定核函数启动的执行配置时可以使用一个整数。当线程块或网格是 2 维或 3 维时，则使用二元组或三元组，如下面所示的 2 维网格与线程块启动示例，其中 gridX 和 gridY 是网格的 x 和 y 维度，blockX 和 blockY 是网格中每个线程块的 x 和 y 维度。

```cpp
from numba import cuda
@cuda.jit
def function(input, output):
    ...
## 启动核函数
function[(gridX, gridY), (blockX, blockY)](in_array, out_array)
```


#### 2.2.2.3 线程与网格索引内建函数

第 1.2.2.1 节介绍了线程与网格，第 2.2.2.2 节展示了如何为核函数启动指定网格和线程块大小。在核函数内部，每个线程都可以访问执行配置的各项参数，以及该线程在网格中的索引和线程块索引。可以在核函数内部访问以下变量以确定线程的身份：

- cuda.threadIdx.[xyz] 给出线程在其线程块内的索引。同一线程块中的每个线程都有不同的索引。
- cuda.blockDim.[xyz] 给出线程块的各维度大小，它是在核函数启动的执行配置中指定的。
- cuda.blockIdx.[xyz] 给出线程块在网格中的索引。每个线程块都有不同的索引。
- cuda.gridDim.[xyz] 给出网格的各维度大小，它是在核函数启动时的执行配置中指定的。

这些变量中的每一个都是包含 .x、.y 和 .z 成员的 3 分量向量。如果在启动核函数时的执行配置中未指定某个维度，则维度默认为 1，索引默认为 0。cuda.threadIdx 和 cuda.blockIdx 采用从 0 开始的索引。也就是说，cuda.threadIdx.x 的取值从 0 开始，直到并包含 cuda.blockDim.x - 1。.y 和 .z 在各自的维度上以相同方式工作。

下面给出的是一个简单向量加法核函数的代码，它将两个向量逐元素相加。该函数接受三个数组 A、B 和 C，以实现逐元素的向量加法 C =

```cpp
A + B
# C = A + B 向量加法
@cuda.jit
def vecadd(A, B, C):
    idx = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
    C[idx] = A[idx] + B[idx]
```

该核函数首先计算线程在网格中的唯一索引。这个核函数假定它是以 1 维线程块在 1 维网格中启动的。idx 变量是一个从 0 到 N-1 的唯一索引，其中 N 是网格中线程的总数，即 N = cuda.gridDim.x * cuda.blockDim.x。上面代码块中计算线程索引的写法非常常见，因此 Numba 为这一操作提供了简写语法：cuda.grid(n)，其中 n 是维度数。在上面的示例中，代码行

```cpp
idx = cuda.threadIdx.x + cuda.blockIdx.x * cuda.blockDim.x
```

可以替换为简单得多的

```cpp
idx = cuda.grid(1)
```

这个核函数有一个值得注意的方面，即它并不检查对 A、B 或 C 的越界访问。在本章中，我们假定它们是由 cuPy 创建的 ndarray，cuPy 将在第 2.2.3.3 节中简要介绍。当使用 cuPy ndarray 时，边界检查由数组类型隐式实现。


### 2.2.3 GPU 计算中的内存

**注意**
诸如 cuPy 等 Python 包通过直接使用 CUDA C++ API（例如第 2.1.3.2 节中所介绍的 API）来执行 GPU 内存管理。多个 Python 包提供了用于控制 GPU 内存分配的封装与

实用工具。本指南只介绍 cuPy。大多数包的概念与此类似，而且除特别说明外，其行为也与对应的 C++ 版本相似。如第 1.2.3 节所介绍，GPU 挂接着 DRAM。将在核函数中使用的数据数组通常需要在被核函数访问之前就位于 GPU 的 DRAM 中。在 Python 中，控制数据在内存中的位置，即在 CPU 与 GPU 之间移动数据，是程序员的责任。这与第 2.1.3.2 节所介绍的 C++ 中的显式内存管理情况相同。


#### 2.2.3.1 在 GPU 上实例化数组

CuPy 提供了若干函数，用于在 GPU 上创建指定类型和维度的 ndarray 对象，也用于在 CPU 与 GPU 之间复制数据。cuPy 中的许多函数与 Numpy 中创建 ndarray 的函数具有相似的函数签名。下面给出几个使用 CuPy 在 GPU 内存中创建并填充数组的示例。

```cpp
import cupy as cp
import numpy as np
## 在 GPU 上创建一个零矩阵
## 未指定数据类型时，默认使用 float32
A_device = cp.zeros((1024, 1024))
## 在 GPU 上创建一个包含 2^20 个随机双精度数值的数组
B_device = cp.rand.random((2**20), dtype=np.double)
## 创建一个与现有
```

,→数组

```cpp
C_device = cp.zeros_like(A)
```


#### 2.2.3.2 在主机内存与 GPU 内存之间复制数组

CuPy 也可以用来把驻留在 CPU 内存中的 Numpy ndarray 中的数据复制到驻留在 GPU 内存中的 CuPy 数组。

```cpp
import cupy as cp
import numpy as np
## 在主机内存中创建一个数组
A_host = np.zeros((1024, 1024))
## 将该数组复制到 GPU
A_device = cp.array(A_host)
## 在 GPU 内存中创建一个数组
B_device = cp.rand.random((1024, 1024))
## 将该数组复制到主机内存
B_host = cp.asnumpy(B_device)
```


#### 2.2.3.3 ndarray 对象类型

上一节中展示的 ndarray 对象要么存在于主机内存中，要么存在于 GPU 内存中，但不会同时存在于两者。把驻留在主机上的数组作为参数传递给核函数会导致错误。把驻留在 GPU 内存中的数组传递给普通的 Python 函数（即非核函数）同样会导致错误。CuPy 不会隐式地执行 CPU 与 GPU 之间的复制，因为这些复制代价高昂，过量的数据复制会损害性能。因此，CuPy 要求程序员有意识地决定数据在何时于 CPU 与 GPU 之间复制。在 GPU 核函数中使用 ndarray 类型的一个优势是，数组自身携带其各维度的范围信息。如第 2.2.2.3 节所示，边界检查是自动完成的，当所需线程总数略小于执行块或网格的总规模时，核函数代码无需检查越界访问。


### 2.2.4 同步 CPU 与 GPU

与 C++ 一样，CUDA Python 中的核函数启动相对于主机线程是异步的。也就是说，在启动核函数之后，主机代码会继续在 CPU 上执行，而并不保证该核函数已经完成，甚至已经开始执行。为了保证 GPU 核函数已经执行完毕，主机线程必须以某种形式与 GPU 进行同步。

最简单的同步形式是对整个 GPU 进行同步。这种设备级同步是由 CUDA 驱动提供的操作，cuPy 和 numba.cuda 都通过 synchronize() 方法将其暴露给 Python。

```cpp
import cupy as cp
from numba import cuda
..
## 在主机线程上等待所有尚未完成的 GPU 作业完成
## 这里使用 cupy 提供的接口
cp.synchronize()
## 在主机线程上等待所有尚未完成的 GPU 作业完成
## 这里使用 numba.cuda 提供的接口
cuda.synchronize()
```

设备级同步会使主机线程一直等待，直到 GPU 上先前已发出的一切作业都完成。如第 2.5 节所述，还可以使用 CUDA 流实现粒度更细的同步。在 Python 中使用流时，推荐的做法是使用 cuda.core 来创建 CUDA 流，并仅在需要时与特定的流进行同步。


### 2.2.5 完整示例

下面以 Python 的形式给出最为常见的第一个执行并行向量加法的 GPU 核函数。

```cpp
import numpy as np
from numba import cuda
import cupy as cp
## 定义一个执行 C = A + B 向量加法的 CUDA 核函数
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
# 注意，vector_size 既不是 2 的幂，也不是 block_size 的倍数
```

,→（定义见下文）

```cpp
vector_size = 2**24 + 11
device = cp.cuda.Device()
## 创建设备端数组，以 uniform 随机 float32 值作为输入，另外还有一个
```

,→全零数组

```cpp
## 作为结果向量
a = cp.random.uniform(-1, 1, vector_size)
b = cp.random.uniform(-1, 1, vector_size)
c = cp.zeros_like(a)
block_size = 256
grid_size = int(np.ceil(vector_size/block_size))
```

```cpp
vecadd[grid_size, block_size](a, b, c)
## 同步 CPU 线程与 GPU，以确保核函数已
```

,→完成

```cpp
## 这段代码用于演示良好实践，尽管下面的拷贝
```

,→会隐式地等待

```cpp
## 核函数完成
device.synchronize()
## 将全部 3 个数组以 ndarray 的形式复制到 CPU
a_np = cp.asnumpy(a)
b_np = cp.asnumpy(b)
c_np = cp.asnumpy(c)
## 在 CPU 上执行该拷贝以验证结果
expected = a_np + b_np
## 测试结果是否在浮点 epsilon 范围内正确
np.testing.assert_array_almost_equal(c_np, expected)
## 断言将打印诊断信息并中止
## 因此只有断言通过时才会打印这一行
print("Test succeeded")
```

在这个示例中，输入数组 A 和 B 由 CuPy 在 GPU 上创建并初始化为随机值。它们在代码末尾被复制到 CPU，只是为了让 CPU 也能执行向量加法，并验证 CPU 与 GPU 的结果一致。


### 2.2.6 CUDA Python 中的错误检查

任何影响 GPU 的操作，从内存分配与复制到核函数启动，都有可能引发错误状态。如第 2.1.7 节针对 C++ 所说明的那样，确保在与 GPU 交互的过程中没有发生错误是一种最佳实践。在 Python 中，CUDA 错误会抛出异常，如果未被捕获就会终止程序。这些异常可以用常规的 Python 语法捕获。下面的示例展示了与上面相同的向量加法，但有意加入了一个错误：每个块的线程数 2048 超出了当前任何 GPU 所能运行的规模。这将导致核函数启动失败并抛出异常，而下面的代码会捕获该异常。

```cpp
import numpy as np
from numba import cuda
import cupy as cp
## 定义一个执行 C = A + B 向量加法的 CUDA 核函数
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
```

```cpp
try:
    vector_size = 2**24 + 11
    device = cp.cuda.Device()
    a = cp.random.uniform(-1, 1, vector_size)
    b = cp.random.uniform(-1, 1, vector_size)
    c = cp.zeros_like(a)
    ## 这个块大小超出了当前所有 GPU 的支持范围
    block_size = 2048
    grid_size = int(np.ceil(vector_size/block_size))
    # 错误：以无效的块大小启动核函数
    vecadd[grid_size, block_size](a, b, c)
    device.synchronize()
    print("Test did not encounter any errors")
except Exception as e:
    print(f"Exception occurred: {e}")
```

运行这段代码会导致错误被捕获，并显示如下：

```cpp
$ python3 vecadd_error.py
Exception occurred: CUDA_ERROR_INVALID_VALUE: This indicates that one or more
```

,→传递给该 API 调用的一个或多个参数超出了可接受的取值 ,→范围。程序已捕获该异常并正常退出。如果在没有 try: 和 except: 的情况下运行这段代码，它将异常退出并向控制台输出回溯信息，该信息应显示相同的错误。

## 2.3 编写 SIMT 核函数

CUDA 核函数在很大程度上可以针对给定问题，采用与传统 CPU 代码相同的方式编写。不过，GPU 有一些独特的特性可以利用来提升性能。此外，如果开发者对 GPU 上的线程如何被调度、如何访问内存以及其执行如何推进有一些理解，就能编写出最大化可用计算资源利用率的核函数。本章将更详细地介绍如何使用 SIMT 编程模型在 C++ 和 Python 中编写核函数。


### 2.3.1 SIMT 基础

从开发者的角度来看，CUDA 线程是并行性的基本单位。第 1.2.2.2 节描述了 GPU 执行的基本 SIMT 模型，「SIMT 执行模型」一节则提供了该 SIMT 模型的更多细节。SIMT 模型允许每个线程维护自己的状态和控制流。从功能角度看，每个线程都可以执行一条独立的代码路径。不过，只要注意让核函数代码尽量避免同一 warp 内的线程走发散代码路径，就能带来显著的性能提升。


### 2.3.2 线程层次结构

线程被组织成线程块，线程块又被组织成网格。网格可以是 1 维、2 维或 3 维，网格的大小可以在核函数内部通过 gridDim 内建变量查询。线程块也可以是 1 维、2 维或 3 维。线程块的大小可以在核函数内部通过 blockDim 内建变量查询。线程块的索引可以通过 blockIdx 内建变量查询。在线程块内部，线程的索引通过 threadIdx 内建变量获得。这些内建变量用于为每个线程计算一个唯一的全局线程索引，从而使每个线程能够从全局内存加载/存储特定数据，并按需执行一条唯一的代码路径。

**C++**
▶ gridDim.[x|y|z]: 网格在 x、y 和 z 维度上的大小。这些值对所有线程都是相同的，并且属于核函数启动时设定的执行配置的一部分。 ▶ blockDim.[x|y|z]: 块在 x、y 和 z 维度上的大小。这些值对所有线程都是相同的，并且属于核函数启动时设定的执行配置的一部分。 ▶ blockIdx.[x|y|z]: 块在 x、y 和 z 维度上的索引。这些值在各线程之间互不相同，用于标明正在执行的是哪个线程块。 ▶ threadIdx.[x|y|z]: 线程在 x、y 和 z 维度上的索引。这些值在各线程之间互不相同，用于标明正在执行的是哪个线程。

**Python**
▶ cuda.gridDim.[xyz]: 网格在 x、y 和 z 维度上的大小。这些值对所有线程都是相同的，并且属于核函数启动时设定的执行配置的一部分。 ▶ cuda.blockDim.[xyz]: 块在 x、y 和 z 维度上的大小。这些值对所有线程都是相同的，并且属于核函数启动时设定的执行配置的一部分。 ▶ cuda.blockIdx.[xyz]: 块在 x、y 和 z 维度上的索引。这些值在各线程之间互不相同，用于标明正在执行的是哪个线程块。 ▶ cuda.threadIdx.[xyz]: 线程在 x、y 和 z 维度上的索引。这些值在各线程之间互不相同，用于标明正在执行的是哪个线程。

使用多维线程块和网格纯粹是为了方便，并不会影响性能。块中的线程以一种可预测的方式线性化：第一个索引 x 变化最快，其次是 y，然后是 z。这意味着在线性化线程索引时，threadIdx.x 的连续取值表示连续的线程，threadIdx.y 的步长为 blockDim.x，而 threadIdx.z 的步长为 blockDim.x * blockDim.y。这会影响线程如何被分配到各个 warp，详见「硬件多线程」。图 11 展示了一个 2D 网格配 1D 线程块的简单示例。


#### 2.3.2.1 线程块同步

在此前展示的示例中，并不需要在线程块内对线程进行同步。当线程块内的线程相互协作或访问相同的内存地址时（尤其是下文介绍的共享内存），就必须进行同步，以避免数据竞争和内存冒险。块内最基本的同步形式称为 syncthreads

![Figure 11](figures/fig-11.png)

**图 11：** 线程块网格


### 2.3.3 GPU 设备内存空间

CUDA 设备具有若干内存空间，可在核函数中由 CUDA 线程访问。表 1 汇总了常见内存类型、它们的线程作用域及其生命周期。以下各节将更详细地解释这些内存类型。

**表 1：** 内存类型、作用域与生命周期

| 内存类型 | 作用域 | 生命周期 | 位置 |
| --- | --- | --- | --- |
| 全局 | 网格 | 应用程序 | 设备 |
| 常量 | 网格 | 应用程序 | 设备 |
| 共享 | 块 | 核函数 | SM |
| 局部 | 线程 | 核函数 | 设备 |
| 寄存器 | 线程 | 核函数 | SM |


#### 2.3.3.1 全局内存

全局内存（也称为设备内存）是存储数据的主要内存空间，核函数中的所有线程都可以访问它。它类似于 CPU 系统中的 RAM。运行在 GPU 上的核函数可以直接访问全局内存，就像运行在 CPU 上的代码访问系统内存一样。全局内存是持久的。也就是说，在全局内存中进行的分配以及其中存储的数据，会一直保留到该分配被释放或应用程序终止为止。cudaDeviceReset 也会释放所有分配。全局内存通过 cudaMalloc 和 cudaMallocManaged 等 CUDA API 调用进行分配。数据可以使用 cudaMemcpy 等 CUDA Runtime API 调用从 CPU 内存复制到全局内存中。使用 CUDA API 在全局内存中进行的分配，应使用 cudaFree 释放。在核函数启动之前，全局内存由 CUDA API 调用分配并初始化。在核函数执行期间，CUDA 线程可以读取全局内存中的数据，CUDA 线程所执行运算的结果也可以写回全局内存。一旦核函数执行完毕，它写入全局内存的结果可以被复制回主机，或者供 GPU 上的其他

核函数使用。由于全局内存可被网格中的所有线程访问，因此必须注意避免线程之间的数据竞争。由于从主机启动的 CUDA 核函数返回类型为 void，核函数计算出的数值结果要返回给主机，唯一的方式就是把这些结果写入全局内存。下面的核函数示例简单地说明了全局内存的使用方式，其中三个数组 A、B 和 C 位于全局内存中，并由这个向量加法核函数访问。

**C++**

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

**Python**

```cpp
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
```


#### 2.3.3.2 共享内存

共享内存是一个内存空间，线程块中的所有线程都可以访问它。它物理上位于每个 SM 上，与 L1 cache（即统一数据缓存）使用同一块物理资源。共享内存中的数据在整个核函数执行期间持续存在。共享内存可以被视为用户在核函数执行期间管理的暂存区。虽然与全局内存相比它的体积很小，但由于共享内存位于每个 SM 上，因此其带宽更高、延迟低于访问全局内存。由于共享内存可被线程块中的所有线程访问，因此必须注意避免同一线程块内线程之间的数据竞争。同一线程块内线程之间的同步可以在 C++ 中使用 __syncthreads() 函数实现。在 Python 中，同样的线程块同步通过 cuda.syncthreads() 实现。该函数会阻塞线程块中的所有线程，直到所有线程都到达 __syncthreads() 或 cuda.syncthreads() 调用处为止。

**C++**

```cpp
// 假定 blockDim.x 为 128
__global__ void example_syncthreads(int* input_data, int* output_data)
{
    __shared__ int shared_data[128];
    shared_data[threadIdx.x] = input_data[blockDim.x*blockIdx.x + threadIdx.
```

,→x];

```cpp
// 所有线程同步，保证对 'shared_data' 的所有写入
```

,→都是有序的

```cpp
    // 在任何线程从 '__syncthreads()' 中解除阻塞之前：
    __syncthreads();
    // 单个线程安全地读取 'shared_data'：
    if (threadIdx.x == 0) {
        float sum = 0;
        for (int i = 0; i < blockDim.x; ++i) {
            sum += shared_data[i];
        }
        output_data[blockIdx.x] = sum;
    }
}
```

**Python**

```cpp
import numpy as np
from numba import cuda
import cupy as cp
@cuda.jit
def example_syncthreads(input_data, output_data):
    shared_data = cuda.shared.array(shape=128, dtype=np.int32)
    shared_data[cuda.threadIdx.x] = input_data[cuda.blockIdx.x*cuda.blockDim.
```

,→x + cuda.threadIdx.x]

```cpp
cuda.syncthreads()
if cuda.threadIdx.x == 0:
    sum = 0.0
    for x in shared_data:
        sum = sum + x
    output_data[cuda.blockIdx.x] = sum
```

共享内存的大小取决于所使用的 GPU 架构。由于共享内存与 L1 cache 共享同一块物理空间，使用共享内存会减少核函数可用的 L1 cache 大小。此外，如果核函数没有使用共享内存，那么整块物理空间都将被 L1 cache 占用。CUDA Runtime API 提供了若干函数，可以按每个 SM 以及按每个线程块查询共享内存大小，即使用 cudaGetDeviceProperties 函数并查看 cudaDeviceProp.sharedMemPerMultiprocessor 和 cudaDeviceProp.sharedMemPerBlock 这两个设备属性。CUDA Runtime API 还提供了 cudaFuncSetCacheConfig 函数，用于告诉运行时是要为共享内存分配更多空间，还是为 L1 cache 分配更多空间。该函数只是向运行时表达一种偏好，但并不保证会被采纳。运行时可以根据可用资源和核函数的需求自由作出决定。共享内存既可以静态分配，也可以动态分配。


#### 2.3.3.2.1 共享内存的静态分配

要以静态方式分配共享内存，程序员必须在核函数内部使用 C++ 的 __shared__ 说明符，或在 Python 中使用 cuda.shared.array() 来声明变量。该数组将分配在共享内存中，并在核函数执行期间持续存在。以这种方式声明的共享内存大小必须在编译时确定。例如，下面这段位于核函数体内的代码片段声明了一个类型为 float、含 1024 个元素的共享内存数组。

**C++**

```cpp
__shared__ float sharedArray[1024];
```

**Python**

```cpp
from numba import cuda
import numpy as np
shared_array = cuda.shared.array(shape=1024, dtype=np.float32)
```

在完成该声明之后，线程块中的所有线程都可以访问这个共享内存数组。


#### 2.3.3.2.2 共享内存的动态分配

要以动态方式在 C++ 中分配共享内存，程序员可以在三重尖括号启动语法 functionName<<<grid, block, sharedMemoryBytes>>>() 中，将所需的每个线程块共享内存字节数指定为第三个（可选）参数。当未指定该参数时，其默认值为 0。在 Python 中，必须使用 cuda.core.launch() 来启动核函数。LaunchConfig 参数接受一个 cuda.core.LaunchConfig 对象，该对象有一个名为 shmem_size 的字段，其作用与 C++ 三重尖括号语法中的第 3 个参数相同。在核函数内部，程序员可以在 C++ 中使用带空 [] 的 extern __shared__ 说明符来声明一个将在核函数启动时动态分配的变量。在 Python 中，与静态分配共享内存时所用的同一个 cuda.shared.array 方法被使用，只是把 shape 参数设为 0。

**C++**

```cpp
extern __shared__ float sharedArray[];
```

**Python**

```cpp
from numba import cuda
import numpy as np
## 设置 shape=0 表示该数组的大小将由
```

,→核函数启动的执行配置动态决定

```cpp
shared_array = cuda.shared.array(shape=0, type=np.float32)
```

需要注意的一点是，一个核函数只能有一个动态分配的共享数组。如果需要多个动态分配的共享内存数组，就必须分配一个足够大的、能够容纳所有所需数组的动态共享内存数组，并手动进行分区。例如在 C++ 中，如果想要在动态分配的共享内存中获得如下等价效果：

**C++**

```cpp
short array0[128];
float array1[64];
int array2[256];
```

可以按如下方式声明并初始化这些数组：

**C++**

```cpp
extern __shared__ float array[];
short* array0 = (short*)array;
float* array1 = (float*)&array0[128];
int* array2 = (int*)&array1[64];
```

请注意，指针必须与其所指类型对齐，因此例如下面这段代码无法工作，因为 array1 没有按 4 字节对齐。

**C++**

```cpp
extern __shared__ float array[];
short* array0 = (short*)array;
float* array1 = (float*)&array0[127];
```

在 Python 中，由于没有指针，无法使用这种类型双关的形式。


#### 2.3.3.3 寄存器

寄存器位于 SM 上，具有线程局部作用域。寄存器的使用由编译器管理，在核函数执行期间用于线程局部存储。每个 SM 的寄存器数量以及每个线程块的寄存器数量，可以使用 GPU 的 regsPerMultiprocessor 和 regsPerBlock 设备属性查询。在编译 C++ 代码时，NVCC 允许开发者通过 -maxrregcount 选项指定一个核函数可使用的最大寄存器数量。使用该选项来减少核函数可用的寄存器数量，可能会让 SM 上同时调度更多的线程块，但也可能导致更多的寄存器溢出。寄存器溢出是指当前存储在片上寄存器中的值必须写出到全局内存，稍后再读回，以便为其他值腾出空间。


#### 2.3.3.4 局部内存

局部内存是类似于寄存器的线程局部存储，由 NVCC 管理，但其物理位置位于全局内存空间中。「局部」这一标签指的是它的逻辑作用域，而非物理位置。局部内存在核函数执行期间用于线程局部存储。编译器很可能放入局部内存的自动变量包括：

- 编译器无法确定其索引为常量量的数组，
- 会占用过多寄存器空间的大结构体或数组，
- 当核函数使用的寄存器多于可用数量时的任何变量，即寄存器溢出。

由于局部内存空间位于设备内存中，局部内存访问与全局内存访问具有相同的延迟和带宽，并且同样受「合并的全局内存访问」一节所述的内存合并要求约束。不过，局部内存的组织方式

使得连续的 32 位字由连续的线程 ID 访问。因此，只要 warp 中的所有线程访问相同的相对地址（例如数组变量中相同的索引，或结构体变量中相同的成员），访问就是完全合并的。


#### 2.3.3.5 常量内存

常量内存具有网格作用域，在应用程序的整个生命周期内都可访问。常量内存驻留在设备上，对核函数而言是只读的。在 C++ 中，变量或数组使用 __constant__ 说明符在所有核函数和函数之外声明。在 Python 中，在核函数代码内指定方法 const_array = numba.cuda.const.array_like(ary)，以创建一个包含主机数组 ary 中所存数据的常量内存数组。常量内存意味着一个变量：

- 驻留在常量内存空间中，
- 每个设备上都有一个独立的对象，
- 在 C++ 中可从网格内的所有线程以及主机通过运行时库访问（cudaGetSymbolAddress() / cudaGetSymbolSize() / cudaMemcpyToSymbol() / cudaMemcpyFromSymbol()）。

在 C++ 中，常量内存的生命周期与创建它的上下文相同。在 Python 中，常量内存的生命周期与声明它的核函数相同。常量内存的总量可以通过 totalConstMem 设备属性元素查询。常量内存适用于每个线程将以只读方式使用的小量数据。与其他内存相比，常量内存很小，通常每个设备为 64KB。下面是声明并使用常量内存的示例代码片段。

**C++**

```cpp
// 在你的 .cu 文件中
__constant__ float coeffs[4];
__global__ void compute(float *out) {
    int idx = threadIdx.x;
    out[idx] = coeffs[0] * idx + coeffs[1];
}
// 在你的主机代码中
float h_coeffs[4] = {1.0f, 2.0f, 3.0f, 4.0f};
cudaMemcpyToSymbol(coeffs, h_coeffs, sizeof(h_coeffs));
compute<<<1, 10>>>(device_out);
```

**Python**

```cpp
from numba import cuda
import numpy as np
host_array = np.zeros(128, dtype=np.float32)
## 用其他数据填充 host_array
```

```cpp
@cuda.jit
def kernel(args):
    ...
    const_array = cuda.const.array_like(a)
    # 此次访问现在通过常量内存进行
    a = const_array[cuda.threadIdx.x]
```


#### 2.3.3.6 缓存

GPU 设备具有多级缓存结构，其中包括 L2 和 L1 cache。L2 cache 位于设备上，由所有 SM 共享。L2 cache 的大小可以通过函数 cudaGetDeviceProperties 中的 l2CacheSize 设备属性元素查询。如上文「共享内存」一节所述，L1 cache 物理上位于每个 SM 上，与共享内存使用的是同一块物理空间。如果核函数没有使用共享内存，那么整块物理空间都将被 L1 cache 占用。L2 和 L1 cache 可以通过一系列函数进行控制，允许开发者指定各种缓存行为。这些函数的详细信息见「配置 L1/共享内存平衡」「L2 cache 控制」以及「底层加载与存储函数」。如果不使用这些提示，编译器和运行时会尽最大可能高效地利用缓存。


#### 2.3.3.7 纹理内存与表面内存

**注意**

一些较老的 CUDA 代码可能会使用纹理内存，因为在较早的 NVIDIA GPU 上，这样做在某些场景下能带来性能收益。在当前支持的所有 GPU 上，这些场景

可以通过直接加载和存储指令来处理，而使用纹理内存和表面内存

指令对于非纹理加载已不再提供任何性能收益。某些 GPU 可能具有专用指令，用于从图像加载数据以在 3D 渲染中用作纹理。CUDA 公开了这些指令以及使用它们的机制，即纹理对象 API 和表面对象 API。在当前支持的所有 NVIDIA GPU 上，纹理内存和表面内存对于 CUDA 中的非图形应用不提供任何性能优势。当需要为渲染读取纹理或表面数据时，这些 API 仍然有用，例如为使用 CUDA 作为其着色器语言的 NVIDIA OptiX 编写命中着色器。对于仍在使用这些 API 进行非纹理加载的现有代码库的开发者，这些 API 的说明仍可在旧版《CUDA C++ 编程指南》中找到。


#### 2.3.3.8 分布式共享内存

**注意**
分布式共享内存是在使用线程块集群时可用的一项特性。线程块

集群使用 cooperative_groups API，而该 API 目前仅在 C++ 中可用。线程块集群在计算能力 9.0 中引入，并由 Cooperative Groups 提供支持，它使线程块集群中的线程能够访问该集群中所有参与线程块的共享内存。这种分区式的共享内存称为分布式共享内存，相应的地址空间称为分布式共享内存地址空间。线程块集群的支持情况由 cuda::arch_traits 的 cluster_supported 字段报告。属于某个线程块集群的线程可以在分布式地址空间中执行读、写或原子操作，无论该地址属于本地线程块还是远程线程块。无论核函数是否使用分布式共享内存，共享内存大小的规格（静态或动态）仍然是按线程块计算的。分布式共享内存的大小就是每个集群的线程块数乘以每个线程块的共享内存大小。访问分布式共享内存中的数据要求所有线程块都已存在。用户可以使用 cluster_group 类中的 cluster.sync() 来保证所有线程块都已开始执行。用户还需要确保所有分布式共享内存操作都在线程块退出之前完成，例如，如果某个远程线程块要读取给定线程块的共享内存，程序必须确保远程线程块对该共享内存的读取在它退出之前已经完成。让我们来看一个简单的直方图计算，以及如何利用线程块集群在 GPU 上对其进行优化。计算直方图的标准做法是在每个线程块的共享内存中完成计算，然后再在全局内存中执行原子操作。这种做法的一个限制是共享内存容量。一旦直方图的 bin 放不进共享内存，用户就需要直接计算直方图，从而也就要在全局内存中执行原子操作。有了分布式共享内存，CUDA 提供了一个中间步骤：根据直方图 bin 的大小，直方图可以直接在共享内存、分布式共享内存或全局内存中计算。下面的 CUDA 核函数示例展示了如何根据直方图 bin 的数量，在共享内存或分布式共享内存中计算直方图。

**C++**

```cpp
#include <cooperative_groups.h>
// 分布式共享内存直方图核函数
__global__ void clusterHist_kernel(int *bins, const int nbins, const int bins_
```

,→per_block, const int *__restrict__ input,

```cpp
                                    size_t array_size)
{
    extern __shared__ int smem[];
    namespace cg = cooperative_groups;
    int tid = cg::this_grid().thread_rank();
    // 集群初始化、大小以及计算本地 bin 偏移量。
    cg::cluster_group cluster = cg::this_cluster();
    unsigned int clusterBlockRank = cluster.block_rank();
    int cluster_size = cluster.dim_blocks().x;
```

```cpp
for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
{
    smem[i] = 0; // 将共享内存直方图初始化为零
}
// 集群同步确保共享内存被初始化为
```

,→零，

```cpp
// 集群中的所有线程块。它还确保所有线程块
// 都已开始执行并且同时存在。
cluster.sync();
for (int i = tid; i < array_size; i += blockDim.x * gridDim.x)
{
int ldata = input[i];
// 找到正确的直方图 bin。
int binid = ldata;
if (ldata < 0)
    binid = 0;
else if (ldata >= nbins)
    binid = nbins - 1;
// 找出目标块秩和偏移量，以便计算
// 分布式共享内存直方图
int dst_block_rank = (int)(binid / bins_per_block);
int dst_offset = binid % bins_per_block;
// 指向目标块共享内存的指针
int *dst_smem = cluster.map_shared_rank(smem, dst_block_rank);
// 对直方图 bin 执行原子更新
atomicAdd(dst_smem + dst_offset, 1);
}
// 集群同步是必需的，以确保所有分布式共享
// 内存操作都已完成，并且不会有线程块在
// 其他线程块仍在访问分布式共享内存时退出
cluster.sync();
// 使用本地分布式内存来执行全局内存的直方图
```

,→计算

```cpp
    int *lbins = bins + cluster.block_rank() * bins_per_block;
    for (int i = threadIdx.x; i < bins_per_block; i += blockDim.x)
    {
    atomicAdd(&lbins[i], smem[i]);
    }
}
```

上述核函数可以在运行时启动，集群大小取决于所需的分布式共享内存量。如果直方图足够小，只需放入单个块的共享内存中，用户就可以以集群大小 1 启动该核函数。下面的代码片段展示了如何根据共享内存需求动态启动集群核函数。

第二个选项卡使用来自 CUDA C++ Standard Library 的 cuda::arch_traits（参见「获取特性与技术规格」）来验证架构支持线程块集群（cluster_supported），以及每个块所需的共享内存受支持（max_shared_memory_per_block_optin）。它使用 cudaFuncSetAttribute 来选择加入每块超过 48 KB 的动态共享内存分配，并使用 cudaLaunchKernelEx 以集群维度属性启动核函数。

**C++**

```cpp
// 通过可扩展启动方式启动
{
    cudaLaunchConfig_t config = {0};
    config.gridDim = array_size / threads_per_block;
    config.blockDim = threads_per_block;
    // cluster_size 取决于直方图的大小。
    // ( cluster_size == 1 ) 表示不使用分布式共享内存，仅使用线程
```

,→块本地共享内存

```cpp
int cluster_size = 2; // 此处以 2 为例
int nbins_per_block = nbins / cluster_size;
// 动态共享内存大小按块计。
// 分布式共享内存大小 = cluster_size * nbins_per_block *
```

,→sizeof(int)

```cpp
config.dynamicSmemBytes = nbins_per_block * sizeof(int);
CUDA_CHECK(::cudaFuncSetAttribute((void *)clusterHist_kernel,
```

,→cudaFuncAttributeMaxDynamicSharedMemorySize, config.dynamicSmemBytes));

```cpp
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeClusterDimension;
attribute[0].val.clusterDim.x = cluster_size;
attribute[0].val.clusterDim.y = 1;
attribute[0].val.clusterDim.z = 1;
config.numAttrs = 1;
config.attrs = attribute;
cudaLaunchKernelEx(&config, clusterHist_kernel, bins, nbins, nbins_per_
```

,→block, input, array_size);

```cpp
}
```

使用架构特性的 CUDA Runtime API

```cpp
#include <cuda/devices>
#include <cuda_runtime.h>
// 在检查架构特性之后，通过 CUDA Runtime API 启动。
cudaError_t launch_cluster_histogram(int* bins, int nbins, const int* input,
                                    size_t array_size, int threads_per_block)
{
    int device_id;
```

```cpp
cudaError_t status = cudaGetDevice(&device_id);
if (status != cudaSuccess) {
    return status;
}
auto compute_capability = cuda::device_attributes::compute_
```

,→capability(device_id);

```cpp
auto traits = cuda::arch_traits_for(compute_capability);
if (!traits.cluster_supported) {
    return cudaErrorNotSupported;
}
// cluster_size 取决于直方图的大小。
// ( cluster_size == 1 ) 表示不使用分布式共享内存，仅使用线程
```

,→块

```cpp
// 本地共享内存
int cluster_size = 2; // 此处以 2 为例
int nbins_per_block = nbins / cluster_size;
cudaLaunchConfig_t config = {};
// 网格维度为块数，是 cluster_size 的整数倍。
config.gridDim = array_size / threads_per_block;
config.blockDim = threads_per_block;
// 动态共享内存大小按块计。
config.dynamicSmemBytes = nbins_per_block * sizeof(int);
if (config.dynamicSmemBytes > traits.max_shared_memory_per_block_optin) {
    return cudaErrorInvalidValue;
}
// 显式选择加入每块超过 48 KB 的动态共享内存。
status = cudaFuncSetAttribute(clusterHist_kernel,
```

,→cudaFuncAttributeMaxDynamicSharedMemorySize,

```cpp
                              static_cast<int>(config.dynamicSmemBytes));
if (status != cudaSuccess) {
    return status;
}
cudaLaunchAttribute attribute = {};
attribute.id = cudaLaunchAttributeClusterDimension;
attribute.val.clusterDim.x = cluster_size;
attribute.val.clusterDim.y = 1;
attribute.val.clusterDim.z = 1;
config.numAttrs = 1;
config.attrs = &attribute;
return cudaLaunchKernelEx(&config, clusterHist_kernel, bins, nbins, nbins_
```

,→per_block,

```cpp
                              input, array_size);
}
```


### 2.3.4 内存性能

确保正确使用内存是 CUDA 核函数取得高性能的关键。本节讨论一些通用原则和示例，用以在 CUDA 核函数中从全局内存和共享内存获得高内存吞吐量。对大多数核函数而言，全局内存性能是首要的性能考量。当线程要操作的数据并非由它们显式加载或创建时，通常会使用共享内存，因此了解共享内存与性能相关的特性同样重要。以下各小节将逐步改进示例矩阵转置核函数中对全局内存和共享内存的访问，以说明内存访问的重要方面。


#### 2.3.4.1 合并的全局内存访问

全局内存通过 32 字节的内存事务访问。当一个 CUDA 线程从全局内存请求一个数据字时，相应的 warp 会把该 warp 中所有线程的内存请求合并为满足该请求所需的内存事务数量，这取决于每个线程所访问字的大小以及各线程之间内存地址的分布。例如，如果一个线程请求一个 4 字节的字，那么该 warp 实际发往全局内存的内存事务总共为 32 字节。为了最高效地使用内存系统，warp 应当用尽单次内存事务中取回的全部内存。也就是说，如果一个线程从全局内存请求一个 4 字节的字，而事务大小为 32 字节，那么只要该 warp 中的其他线程能够使用这 32 字节请求中的其他 4 字节字，就能达到对内存系统最高效的使用。作为一个简单示例，如果 warp 中连续的线程请求内存中连续的 4 字节字，那么该 warp 总共将请求 128 字节内存，而这 128 字节将在四次 32 字节的内存事务中被取回。这就使得 warp 中线程对内存事务的利用率达到 100%。图 12 展示了这一完美合并内存访问的示例。

![Figure 12](figures/fig-12.png)

**图 12：** 合并内存访问 相反，病理意义上的最坏情况是连续线程在内存中访问的数据元素彼此相距 32 字节或更多。在这种情况下，该 warp 将不得不为每个线程发出一次 32 字节的内存事务，内存流量的总字节数将为 32 字节乘以 32 线程/warp = 1024 字节。然而实际使用的内存量只有 128 字节（warp 中每个线程 4 字节），因此内存利用率只有 128 / 1024 = 12.5%。这是对内存系统效率极低的使用方式。图 13 展示了这一非合并内存访问的示例。实现合并内存访问最直接的方式，是让连续线程访问内存中连续的元素。例如，对于以一维线程块启动的核函数，此前展示的向量加法核函数将实现合并内存访问。请注意一个线程是如何访问这三个数组的：而连续线程（由 workIndex 的连续取值表示）则访问数组中连续的元素。

![Figure 13](figures/fig-13.png)

**图 13：** 非合并内存访问

**C++**

```cpp
__global__ void vecAdd(float* A, float* B, float* C, int vectorLength)
{
    int workIndex = threadIdx.x + blockIdx.x*blockDim.x;
    if(workIndex < vectorLength)
    {
        C[workIndex] = A[workIndex] + B[workIndex];
    }
}
```

**Python**

```cpp
## 定义一个执行 C = A + B 向量加法的 CUDA 核函数
@cuda.jit
def vecadd(A, B, C):
    work_index = cuda.grid(1)
    C[work_index] = A[work_index] + B[work_index]
```

要实现合并内存访问，并不要求连续线程必须访问内存中连续的元素，这只是实现合并的典型方式。只要 warp 中不同线程以某种线性或置换的方式访问同一 32 字节内存段中的元素，就会发生合并内存访问。换一种说法，实现合并内存访问的最佳方式是最大化所用字节数与传输字节数之比。理解全局内存合并的另一种等价方式是考虑：单个 warp 的一条加载指令所请求的 32 个地址需要多少次全局内存事务才能满足。在最好的情况下，只需一次全局内存事务即可满足所有加载。对于 4 字节数据元素的完美合并访问，需要 4 次全局内存事务。在最坏的情况下，单个 warp 的一条加载指令所请求的地址可能需要 32 次全局内存事务。一般而言，当满足一次加载所需的全局内存事务数尽可能少时，性能最佳。

**注意**
确保全局内存访问正确合并，是编写高性能 CUDA 核函数时最重要的性能

考量之一。应用程序必须尽最大可能高效地使用

内存系统。


#### 2.3.4.1.1 使用全局内存的矩阵转置示例

作为一个简单示例，考虑一个原地外矩阵转置核函数，它把一个大小为 N x N 的 32 位浮点方阵从矩阵 a 转置到矩阵 c。本例使用一个 2D 网格，并假定以大小为 32 x 32 线程的 2D 线程块启动，即 blockDim.x = 32 且 blockDim.y = 32，因此每个 2D 线程块将处理矩阵的一个 32 x 32 块（tile）。每个线程处理矩阵中一个唯一的元素，因此不需要对线程进行显式同步。图 14 展示了这一矩阵转置操作。核函数源代码紧随该图之后。

![Figure 14](figures/fig-14.png)

**图 14：** 使用全局内存的矩阵转置

**C++**

```cpp
/* 用于以行主序的二维索引访问一维内存数组的宏 */
/* ld 是前导维度，即矩阵中的列数 */
#define INDX( row, col, ld ) ( ( (row) * (ld) ) + (col) )
/* 用于矩阵转置的 CUDA 核函数 */
__global__ void cuda_transpose(int m, float *a, float *c )
{
    int myCol = blockDim.x * blockIdx.x + threadIdx.x;
    int myRow = blockDim.y * blockIdx.y + threadIdx.y;
    if( myRow < m && myCol < m )
    {
        c[INDX( myCol, myRow, m )] = a[INDX( myRow, myCol, m )];
    } /* 结束 if */
    return;
```

```cpp
} /* 结束 cuda_transpose */
```

**Python**

```cpp
import numpy as np
from numba import cuda
import cupy as cp
## 矩阵转置核函数，每个矩阵元素对应一个线程，启动时使用
## 2D 线程块和 2D 网格以匹配矩阵大小
@cuda.jit
def transpose(a, c):
    col = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    row = cuda.blockDim.y * cuda.blockIdx.y + cuda.threadIdx.y
    c[(col,row)] = a[(row,col)]
```

要判断该核函数是否实现了合并内存访问，需要确定连续线程是否在访问内存中连续的元素。在 2D 线程块中，x 索引变化最快，因此 threadIdx.x 的连续取值应当访问内存中连续的元素。threadIdx.x 出现在 myCol 中，可以看到当 myCol 作为 INDX 宏的第二个参数时，连续线程读取的是 a 中连续的值，因此对 a 的读取是完美合并的。然而，对 c 的写入并没有合并，因为 threadIdx.x 的连续取值（再次观察 myCol）写入 c 的元素彼此相距 ld（主维）个元素。这是因为现在 myCol 是 INDX 宏的第一个参数，而作为 INDX 的第一个参数，每递增 1，内存位置就变化 ld。当 ld 大于 32 时（只要矩阵大小大于 32 就会出现这种情况），这等价于图 13 中所示的病态情况。为了缓解这些非合并的写入，可以使用共享内存，下一节将对此进行介绍。


#### 2.3.4.2 共享内存访问模式

共享内存有 32 个 bank，其组织方式使得连续的 32 位字映射到连续的 bank。每个 bank 的带宽为每时钟周期 32 位。当同一 warp 中的多个线程试图访问同一 bank 中的不同元素时，就会发生 bank 冲突。这种情况下，对该 bank 中数据的访问将被串行化，直到请求它的所有线程都取得该 bank 中的数据为止。这种访问的串行化会带来性能损失。这一情形有两个例外：同一 warp 中的多个线程访问（读或写）同一个共享内存位置。对于读访问，该字会广播给请求它的线程。对于写访问，每个共享内存地址只由其中一个线程写入（由哪个线程执行写入是未定义的）。图 15 展示了若干带步长访问的示例。bank 内部的红色方框表示共享内存中的一个唯一位置。图 16 展示了若干涉及广播机制的内存读访问示例。bank 内部的红色方框表示共享内存中的一个唯一位置。如果有多个箭头指向

![Figure 15](figures/fig-15.png)

**图 15：** 32 位 bank 大小模式下的带步长共享内存访问。

同一位置，则数据会广播给所有请求它的线程。

**注意**

避免 bank 冲突是编写使用共享内存的高性能 CUDA

核函数时的一项重要性能考量。


#### 2.3.4.2.1 使用共享内存的矩阵转置示例

在前面的示例「使用全局内存的矩阵转置示例」中，展示了一个矩阵转置的实现，它在功能上是正确的，但由于对矩阵 c 的写入没有正确合并，因此并未针对高效使用全局内存进行优化。在本例中，共享内存将被视为一个由用户管理的缓存，用于暂存来自全局内存的加载和存储，从而使读和写都获得合并的全局内存访问。

**C++**

```cpp
#define THREADS_PER_BLOCK_X 32
#define THREADS_PER_BLOCK_Y 32
/* 用于以列主序的二维索引访问一维内存数组的宏 */
/* ld 是前导维度，即矩阵中的行数 */
#define INDX( row, col, ld ) ( ( (col) * (ld) ) + (row) )
/* 用于共享内存矩阵转置的 CUDA 核函数 */
__global__ void smem_transpose(int m,
                                    float *a,
                                    float *c )
{
    /* 声明一个静态分配的共享内存数组 */
    __shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y];
    /* 确定用于错误检查代码的行索引和列索引 */
    const int myRow = blockDim.x * blockIdx.x + threadIdx.x;
    const int myCol = blockDim.y * blockIdx.y + threadIdx.y;
    /* 确定行块索引和列块索引 */
    const int tileX = blockDim.x * blockIdx.x;
    const int tileY = blockDim.y * blockIdx.y;
    if( myRow < m && myCol < m )
    {
        /* 从全局内存读入共享内存数组 */
        smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileX + threadIdx.x,
```

,→tileY + threadIdx.y, m )];

```cpp
} /* 结束 if */
```

![Figure 16](figures/fig-16.png)

**图 16：** 不规则的共享内存访问。

```cpp
/* 同步线程块中的线程 */
__syncthreads();
if( myRow < m && myCol < m )
{
    /* 将结果从共享内存写入全局内存 */
    c[INDX( tileY + threadIdx.x, tileX + threadIdx.y, m )] =
```

,→smemArray[threadIdx.y][threadIdx.x];

```cpp
    } /* 结束 if */
    return;
}
```

**Python**

```cpp
import numpy as np
from numba import cuda
import cupy as cp
## 矩阵转置核函数，每个矩阵元素对应一个线程，启动时使用
## 2D 线程块和 2D 网格以匹配矩阵大小
## 将输入暂存到共享内存
@cuda.jit
def smem_transpose(a, c):
    smemArray = cuda.shared.array(shape=(32, 32), dtype=np.float32)
    tile_col = cuda.blockDim.x * cuda.blockIdx.x
    tile_row = cuda.blockDim.y * cuda.blockIdx.y
    smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.
```

,→threadIdx.y, tile_col + cuda.threadIdx.x)]

```cpp
cuda.syncthreads()
c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] =
```

,→smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)] 本例中展示的基本性能优化是：确保在访问全局内存时，内存访问被正确合并。在执行复制之前，每个线程先计算自己的 tileRow 和 tileCol 索引。这些索引对应将要处理的那一个特定的块（tile），并且这些块索引取决于当前执行的是哪个线程块。同一线程块中的每个线程都具有相同的 tileRow 和 tileCol 值，因此可以把它看作该特定线程块将要处理的块的起始位置。随后核函数通过下面的语句，让每个线程块把矩阵的一个 32 x 32 块从全局内存复制到共享内存。由于一个 warp 的大小为 32 个线程，这一复制操作将由 32 个 warp 执行，warp 之间没有保证的顺序。

**C++**

```cpp
smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol
```

,→+ threadIdx.x, m )];

**Python**

```cpp
smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.
```

,→threadIdx.y, tile_col + cuda.threadIdx.x)] 请注意，由于 threadIdx.x 出现在 INDX 的第二个参数中，连续线程访问的是内存中连续的元素，因此对 a 的读取是完美合并的。在 Python 中，把 cuda.threadIdx.x `` 用作元组的最后一个索引具有同样的效果：对 ``a 的访问是完美合并的。核函数中的下一步是调用 __syncthreads() / cuda.syncthreads()。这确保线程块中的所有线程在继续之前都已完成前一段代码的执行，从而确保把 a 写入共享内存的操作在下一步之前已经完成。这一点至关重要，因为下一步将涉及线程从共享内存中读取。如果没有 __syncthreads()/ cuda.syncthreads() 调用，就无法保证在某些 warp 开始读取共享内存数组之前，线程块中的所有 warp 都已完成把 a 读入共享内存。当一个线程处理或存储它并未加载的数据时，必须进行同步，以确保该元素的加载操作在访问它之前已经完成。在核函数进行到这一步时，对每个线程块而言，共享内存数组中已有一个 32 x 32 的矩阵块，其排列顺序与原矩阵相同。为了确保块内元素被正确转置，线程从 smemArray 读取时会交换 threadIdx.x 与 threadIdx.y。为了确保整个块被放到 c 中的正确位置，写入 c 时同样要交换 tileRow 和 tileCol 索引。为了确保正确合并，如下面的语句所示，使用 threadIdx.x 作为 INDX 的第二个参数。在 Python 中，这同样是通过在矩阵索引元组的最后一个索引处使用 cuda.threadIdx.x 来实现的。

**C++**

```cpp
c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] =
```

,→smemArray[threadIdx.y][threadIdx.x];

**Python**

```cpp
c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] =
```

,→smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)] 该核函数展示了共享内存的两种常见用法。

- 共享内存用于暂存来自全局内存的数据，以确保对全局内存的读和写都被正确合并。
- 共享内存用于让同一线程块中的线程彼此共享数据。


#### 2.3.4.2.2 共享内存 bank 冲突

在第 2.3.4.2 节中，描述了共享内存的 bank 结构。在前面的矩阵转置示例中，实现了对全局内存的正确合并访问，但没有考虑是否存在共享内存 bank 冲突。考虑下面这个 2D 共享内存声明，

**C++**

```cpp
__shared__ float smemArray[32][32];
```

**Python**

```cpp
from numba import cuda
import numpy as np
smemArray = cuda.shared.array(shape=(32,32), dtype=np.float32)
```

假设该核函数预期以 32 x 32 线程的 2D 线程块启动。由于一个 warp 是 32 个线程，因此某个特定 warp 中的每个线程的 threadIdx.y 取值是固定的，且满足 0 <= threadIdx.x < 32。图 17 的左侧面板展示了 warp 中的线程访问 smemArray 某一列数据的情形。Warp 0 访问的是 smemArray[0][0] 到 smemArray[31][0] 的内存位置（在 Python 中是 smemArray[(0,0)] 到 smemArray[(31,0)]）。在 C++ 和 Python 中，多维数组都是最后一个索引变化最快的顺序排列，因此 warp 0 中连续的线程访问的内存位置彼此相距 32 个元素。如图中所示，颜色表示各个 bank，warp 0 沿整列进行的这种访问导致了 32 路 bank 冲突。图 17 的右侧面板展示了 warp 中的线程访问 smemArray 某一行数据的情形。Warp 0 访问的是 smemArray[0][0] 到 smemArray[0][31] 的内存位置（在 Python 中是 smemArray[(0,0)] 到 smemArray[(0,31)]）。在这种情况下，warp 0 中连续的线程访问的是相邻的内存位置。如图中所示，颜色表示各个 bank，warp 0 横跨整行的这种访问不会产生 bank 冲突。理想的场景是 warp 中每个线程访问的共享内存位置具有不同的颜色。回到第 2.3.4.2.1 节的示例，可以检查共享内存的使用情况以判断是否存在 bank 冲突。共享内存的第一种用法是把数据从全局内存存储到共享内存：

**C++**

```cpp
smemArray[threadIdx.x][threadIdx.y] = a[INDX( tileRow + threadIdx.y, tileCol
```

,→+ threadIdx.x, m )];

**Python**

```cpp
smemArray[(cuda.threadIdx.x, cuda.threadIdx.y)] = a[(tile_row + cuda.
```

,→threadIdx.y, tile_col + cuda.threadIdx.x)] 由于数组以行主序存储，同一 warp 中连续的线程（由 threadIdx.x 的连续取值表示）将以 32 个元素为步长访问 smemArray，因为

![Figure 17](figures/fig-17.png)

**图 17：** 32 x 32 共享内存数组中的 bank 结构。

threadIdx.x 是数组的第一个索引。这会导致 32 路 bank 冲突，如图 17 的左侧面板所示。共享内存的第二种用法是把数据从共享内存写回全局内存：

**C++**

```cpp
c[INDX( tileCol + threadIdx.y, tileRow + threadIdx.x, m )] =
```

,→smemArray[threadIdx.y][threadIdx.x];

**Python**

```cpp
c[(tile_col + cuda.threadIdx.y, tile_row + cuda.threadIdx.x)] =
```

,→smemArray[(cuda.threadIdx.y, cuda.threadIdx.x)] 在这种情况下，由于 threadIdx.x 是 smemArray 数组的第二个索引，同一 warp 中连续的线程将以 1 个元素为步长访问 smemArray。这不会产生 bank 冲突，如图 17 的右侧面板所示。第 2.3.4.2.1 节所示的矩阵转置核函数中，有一处对共享内存的访问没有 bank 冲突，另有一处访问存在 32 路 bank 冲突。避免 bank 冲突的常见做法是对共享内存进行填充，即在数组的列维度上加 1，如下所示：

**C++**

```cpp
__shared__ float smemArray[THREADS_PER_BLOCK_X][THREADS_PER_BLOCK_Y+1];
```

**Python**

```cpp
smemArray = cuda.shared.array(shape=(32, 32 + 1), dtype=np.float32)
```

对 smemArray 声明所做的这一微小调整即可消除 bank 冲突。为说明这一点，请看图 18，其中共享内存数组的大小被声明为 32 x 33。可以观察到，无论同一 warp 中的线程是沿整列还是沿整行访问共享内存数组，bank 冲突都已被消除，即同一 warp 中的线程访问的位置具有不同的颜色。

![Figure 18](figures/fig-18.png)

**图 18：** 32 x 33 共享内存数组中的 bank 结构。


### 2.3.5 原子操作

高性能的 CUDA 核函数依赖于尽可能充分地表达算法并行性。GPU 核函数执行的异步特性要求线程尽可能彼此独立。线程完全独立并不总是可能的，而且正如在「共享内存」一节中所看到的，存在一种机制，可供同一线程块中的线程交换数据并同步。在整个网格这一层面上，则没有这样的机制来同步网格中的所有线程。不过，确实存在一种机制，可通过使用原子函数对全局内存位置进行同步访问。原子函数允许一个线程获取某个全局内存位置上的锁，并对该位置执行读-改-写操作。在持有该锁期间，其他线程无法访问同一位置。


#### 2.3.5.1 类 std::atomic 的 C++ 原子操作

在 C++ 中，CUDA 提供了与同名的 C++ 标准库原子操作 cuda::std::atomic 和 cuda::std::atomic_ref 相似的语法和行为。CUDA 还提供扩展的 C++ 原子操作 cuda::atomic 和 cuda::atomic_ref，允许用户指定原子操作的线程作用域。原子函数的详细信息见「原子函数」。下面给出使用 cuda::atomic_ref 执行设备级原子加法的示例，其中 array 是一个 float 数组，result 是一个指向全局内存中某位置的 float 指针，该位置

就是存放数组总和的位置。

**C++**

```cpp
__global__ void sumReduction(int n, float *array, float *result) {
...
tid = threadIdx.x + blockIdx.x * blockDim.x;
cuda::atomic_ref<float, cuda::thread_scope_device> result_ref(result);
result_ref.fetch_add(array[tid]);
...
}
```

原子函数应当谨慎使用，因为它们会强制线程同步，从而可能影响性能。


#### 2.3.5.2 Python 中的内存原子操作

在 Python 中，原子内存操作由 numba. cuda.atomic 命名空间中可供 GPU 代码使用的函数提供。add、sub、max、min 和 compare_and_swap 等常见操作均可用。所支持的原子操作的完整列表见 Numba CUDA 文档。下面的代码展示了一个使用原子内存访问来计算数组中所有值之和的核函数示例。每个线程块把数组的一个切片加载到共享内存中。每个线程块中的单个线程计算出局部和，然后对结果数组 s 执行一次原子加。由于数据位于共享内存中（靠近 SM 的计算资源），让单个线程执行求和通常仍具有合理的性能。

**Python**

```cpp
import numpy as np
from numba import cuda
import cupy as cp
@cuda.jit
def sum_reduce(a, s):
    ## 创建一个共享数组，以支持最大 512 线程的块大小
    ## 尽管本示例中我们会使用更少的线程
    shared_staging = cuda.shared.array(shape=512, dtype=np.float32)
    ## 将值加载到共享内存，然后同步以确保所有
```

,→加载都已完成

```cpp
shared_staging[cuda.threadIdx.x] = a[cuda.blockIdx.x*cuda.blockDim.x +
```

,→cuda.threadIdx.x]

```cpp
cuda.syncthreads()
## 每个块中只有线程 0 执行本地加法，随后进行
```

,→一次

```cpp
## 每线程块一次原子操作
local_sum = float(0.0)
if cuda.threadIdx.x == 0:
    for i in range(cuda.blockDim.x):
```

```cpp
            local_sum = local_sum + shared_staging[i]
        cuda.atomic.add(s, 0, local_sum)
array_length = 2**18
a = cp.ones(array_length)
s = cp.zeros(1, dtype=np.float32)
block_size = 256
grid_size = int(array_length/block_size)
sum_reduce[grid_size, block_size](a, s)
s_host = cp.asnumpy(s)
print(f"Sum is {int(s_host[0])}, expected {array_length}")
```

在这个简单示例中，输入数组全是 1，因此正确的总和与 array_length 相同。如果把下面这行

```cpp
cuda.atomic.add(s, 0, local_sum)
```

换成非原子的加法

```cpp
s[0] = s[0] + local_sum
```

那么对 s[0] 的访问就不再是原子的，s[0] 的最终值将小于 array_length。此外，该值每次运行都可能发生变化，在具有不同 SM 数量的 GPU 上运行时也是如此。这说明了原子内存访问对于这段代码的正确性是必需的。

**注意**

本示例虽然功能正确，但并非旨在演示如何编写达到峰值性能的 GPU 归约操作。NVIDIA 的 CUDA Core Compute Libraries (CCCL) 提供了

许多操作的高性能原语，其中包括归约。为了兼顾生产力和

性能，开发者应尽可能优先使用这些经过高度调优的实现，而不是重新实现相同的算法。这些原语在 Python 中可通过 cuda.coop 包获得。C++ 中也有类似的原子操作，第 5.4.5.1 节将对此进行讨论，但在 CUDA C++ 中推荐使用类 std::atomic 的原子操作，并被视为最佳实践。


### 2.3.6 Cooperative Groups

Cooperative Groups 是 CUDA C++ 中提供的一种软件工具，它允许应用程序定义可以相互同步的线程组，即使该线程组跨越多个线程块、单台 GPU 上的多个网格，甚至跨越多块 GPU。总体而言，CUDA 编程模型允许线程块或线程块集群内的线程高效地同步，但不提供用于指定小于线程块或集群的线程组的机制。

同样地，CUDA 编程模型也不提供能够实现跨线程块同步的机制或保证。Cooperative Groups 通过软件同时提供了这两方面的能力。Cooperative Groups 允许应用程序创建跨越线程块和集群边界的线程组，不过这样做会带来一些语义限制和性能影响，cooperative groups 特性一节对此有详细介绍。


### 2.3.7 核函数启动与占用率

当一个 CUDA 核函数被启动时，CUDA 线程会依据核函数启动时指定的执行配置被分成线程块和网格。一旦核函数启动，调度器就会把线程块分派到各个 SM 上。哪些线程块被调度到哪些 SM 上执行，其细节既无法由应用程序控制，也无法由应用程序查询，调度器也不作任何顺序保证，因此程序不能依赖特定的调度顺序或方案来保证正确执行。能够被调度到某个 SM 上的块数量，取决于给定线程块所需的硬件资源以及该 SM 上可用的硬件资源。当一个核函数首次启动时，调度器开始把线程块分派到各个 SM。只要 SM 上还有未被其他线程块占用的充足硬件资源，调度器就会继续把线程块分派到 SM 上。如果在某个时刻没有任何 SM 还有余力接纳另一个线程块，调度器就会等待，直到 SM 完成先前已分配的线程块。一旦出现这种情况，SM 就可以接纳更多工作，调度器便把线程块分派给它们。这一过程持续进行，直到所有线程块都已被调度并执行完毕。cudaGetDeviceProperties 函数允许应用程序通过设备属性查询每个 SM 的各项限制。请注意，这些限制既有针对每个 SM 的，也有针对每个线程块的。

- maxBlocksPerMultiProcessor: 每个 SM 上常驻块的最大数量。
- sharedMemPerMultiprocessor: 每个 SM 可用的共享内存量（以字节计）。
- regsPerMultiprocessor: 每个 SM 可用的 32 位寄存器数量。
- maxThreadsPerMultiProcessor: 每个 SM 上常驻线程的最大数量。
- sharedMemPerBlock: 线程块可分配的最大共享内存量（以字节计）。
- regsPerBlock: 线程块可分配的最大 32 位寄存器数量。
- maxThreadsPerBlock: 每个线程块的最大线程数量。

GPU 架构的各项限制也可以通过 CUDA C++ Standard Library 中的 cuda::arch_traits 获得，在编译期和运行时均可使用（参见「获取特性与技术规格」）。CUDA 核函数的占用率是活跃 warp 数与 SM 所支持的最大活跃 warp 数之比。一般来说，让占用率尽可能高是一种良好实践，因为这可以隐藏延迟并提升性能。要计算占用率，需要知道 SM 的资源限制（上面刚刚介绍过），还需要知道相应的 CUDA 核函数需要哪些资源。为了按核函数确定资源使用情况，在程序编译期间可以使用 nvcc 的 --resource-usage 选项，它会显示该核函数所需的寄存器数量和共享内存。作为示例，考虑一台计算能力为 10.0 的设备，其设备属性列于表 2 中。

**表 2：** SM 资源示例

|  | 资源 | 值 |
| --- | --- | --- |
|  | maxBlocksPerMultiProcessor | 32 |
|  | sharedMemPerMultiprocessor | 233472 |
|  | regsPerMultiprocessor | 65536 |
|  | maxThreadsPerMultiProcessor | 2048 |
|  | sharedMemPerBlock | 49152 |
|  | regsPerBlock | 65536 |
|  | maxThreadsPerBlock | 1024 |
| 编译期由 cuda::arch_traits 提供的值相同： |  |  |
| #include<cuda∕devices> |  |  |
| constexprautotraits=cuda::arch_traits<cuda::arch_id::sm_100>(); |  |  |
| static_assert(traits.max_blocks_per_multiprocessor==32); |  |  |
| static_assert(traits.max_shared_memory_per_multiprocessor==233472); |  |  |
| static_assert(traits.max_registers_per_multiprocessor==65536); |  |  |
| static_assert(traits.max_threads_per_multiprocessor==2048); |  |  |
| static_assert(traits.max_shared_memory_per_block==49152); |  |  |
| static_assert(traits.max_registers_per_block==65536); |  |  |
| static_assert(traits.max_threads_per_block==1024); |  |  |
| 如果以 testKernel<<<512, 768>>>() 启动一个核函数，即每个块 768 个线程，那么每个 SM 一次只能 |  |  |
| 执行 2 个线程块。调度器无法为每个 SM 分配超过 2 个线程块，因为 |  |  |
| maxThreadsPerMultiProcessor 为 2048。因此占用率为 |  |  |
| (768 * 2) / 2048，即 75%。 |  |  |
| 如果以 testKernel<<<512, 32>>>() 启动一个核函数，即每个块 32 个线程，那么每个 SM 不会 |  |  |
| 触及 maxThreadsPerMultiProcessor 的限制，但由于 maxBlocksPerMultiProcessor 为 32，调度器只能为每个 SM 分配 32 个线程块。由于块中的线程数 |  |  |
| 为 32，常驻在 SM 上的线程总数为 32 块 * 每个块 32 |  |  |
| 个线程，即共 1024 个线程。由于计算能力 10.0 的 SM 最大值为 |  |  |
| 每个 SM 2048 个常驻线程，因此此情况下的占用率为 1024 / 2048，即 50%。 |  |  |
| 同样的分析也可以针对共享内存进行。例如，如果一个核函数使用 100KB 共享内存，那么 |  |  |
| 调度器只能为每个 SM 分配 2 个线程块，因为该 SM 上的第三个 |  |  |
| 线程块还需要另外 100KB 的共享内存，总计 300KB，这 |  |  |
| 超过了每个 SM 可用的 233472 字节。 |  |  |
| 每块线程数和每块的共享内存用量由程序员显式控制，并且 |  |  |
| 可以调整以达到所需的占用率。程序员对寄存器用量的控制有限，因为 |  |  |
| 编译器和运行时会尝试优化寄存器用量。不过，程序员可以通过 --maxrregcount 选项 |  |  |
| 向 nvcc 指定每个线程块的最大寄存器数量。如果核函数所需的寄存器多于这一指定数量，核函数就很可能溢出到局部 |  |  |
| 内存中，这将改变核函数的性能特征。在某些情况下，即使发生了 |  |  |
| 溢出，限制寄存器数量也能让更多线程块被调度，而这反过来会提升 |  |  |
| 占用率，并可能带来性能的净提升。 |  |  |

## 2.4 编写 tile 核函数

与前面各章介绍的单指令多线程（SIMT）模型不同，CUDA Tile 为编写 GPU 核函数代码提供了另一种思路。Tile 编程允许程序员以不同的方式表达并行性，并把最底层的并行性交给编译器和内建运算处理。通过这种方式，tile 为访问 NVIDIA GPU 新近的性能特性提供了一种更简单的方法，例如张量内存加速器（TMA）单元和 Tensor Core。

- Python 中的 CUDA Tile 编程通过 cuTile Python 包 cuda.tile 提供。
- CUDA Tile C++ 从 CUDA Toolkit 13.3 版本开始提供。

围绕 tile 核函数的应用代码——例如分配设备内存、在主机与设备之间传输数据以及安排核函数启动顺序等——与前面各章针对 SIMT 核函数所描述的完全相同。tile 核函数操作的是用标准 CUDA API 分配的全局内存，其结果也以同样的方式复制回主机。唯一改变的是程序员在核函数内部编写的代码。在 SIMT 核函数中，程序员以单个线程为思考单位：计算全局线程索引、加载该线程的元素、对它们执行运算并存储结果。在 tile 核函数中，程序员以整个块为思考单位：加载由许多元素构成的 tile、对整个 tile 执行运算并存储结果。编译器负责把 tile 运算映射到每个块的硬件线程上，而这一关注点在 SIMT 编程中需要程序员显式处理。本章只聚焦于这一差异：如何编写核函数入口点以及其中的 tile 运算。本章的每一种模式都会同时在 CuTile Python（cuda.tile）和 CUDA Tile C++（cuda::tiles）中演示；两者共用同一个编译器后端（CUDA Tile IR），因此具有相同的执行语义。按照惯例，两种语言中都把 tile API 别名为 ct。

- Python 中为 import cuda.tile as ct
- C++ 中为 namespace ct = cuda::tiles

在 Python 中，tile API 位于模块 cuda.tiles 中，按上面的方式导入。在 C++ 中，tile API 位于 cuda::tiles 命名空间中，该命名空间由 cuda_tile.h 头文件提供。

```cpp
#include "cuda_tile.h"
namespace ct = cuda::tiles;
```

下面代码片段中的 ct. / ct:: 前缀，指的是你所阅读的相应语言中的 tile API。


### 2.4.1 核函数与函数声明

tile 核函数是 GPU 的入口点，在启动网格中每个块执行一次。tile 函数可以从 tile 核函数或另一个 tile 函数中调用，但它本身不是入口点。与 SIMT 核函数一样，tile 核函数不能被主机代码直接调用，必须通过启动来执行。在 CUDA Tile C++ 中：

- __tile_global__ 是 __global__ 的 tile 对应物，用于标记 tile 核函数入口点
- __tile__ 是 __device__ 的 tile 对应物，表示该函数应针对 GPU 编译，并可从其他 __tile__ 或 __tile_global__ 函数中调用。

数组参数和标量参数的传递方式与 SIMT 核函数相同。tile 代码和 SIMT 代码可以共存：同一个 .cu 文件既可以定义 __tile_global__ 核函数，也可以定义 __global__ 核函数；同一个主机程序也可以同时启动两者。

**注意**
目前，__tile__ 函数不能从 __global__ 或 __device__ 函数中调用。同样，__device__ 函数也不能从 __tile_global__ 或 __tile__ 函数中调用。

这一限制在未来版本的 CUDA 中可能会被解除。在 cuTile Python 中：

- @ct.kernel 装饰器把一个函数标记为 tile 核函数入口点
- @ct.function 装饰器把一个函数标记为可从 tile 核函数或另一个 tile 函数中调用。

在实践中，从核函数中调用的任何函数都会被自动编译为 tile 代码，因此 @ct.function 装饰器是可选的。数组参数接受任何暴露了 DLPack 或 CUDA Array Interface 的驻留于设备的数组，例如 PyTorch 张量和 CuPy 数组。标量参数直接传递。

**C++**

```cpp
#include "cuda_tile.h"
// tile 核函数入口点。不能直接调用；必须通过启动来调用。
__tile_global__ void my_kernel(float* a, float* b, float* c) {
    ...
}
// tile 函数。可从 tile 核函数和 tile 函数中调用。
__tile__ float helper(float x, float y) {
    return x + y;
}
```

**Python**

```cpp
import cuda.tile as ct
# tile 核函数入口点。不能直接调用；必须通过启动来调用。
@ct.kernel
def my_kernel(a, b, c):
    ...
# tile 函数。可从 tile 核函数和 tile 函数中调用。
# @ct.function 是可选的，从 tile 代码中调用的任何函数
# 都会被自动编译为 tile 代码。
@ct.function
def helper(x, y):
    return x + y
```


### 2.4.2 启动核函数

tile 核函数在一个 tile 块网格上启动，就像 SIMT 核函数在一个线程块网格上启动一样。程序员指定网格形状，最多三个维度。从程序员的角度看，每个 tile 块由单个逻辑线程执行。块内的并行性由编译器管理。在 C++ 中，tile 核函数沿用 SIMT 中熟悉的三尖括号启动语法。第一个尖括号参数是网格形状（tile 块的数量）。第二个是 SIMT 中每个块的线程数；对 tile 核函数而言，线程数由编译器在内部决定，因此第二个参数必须为 1。tile 核函数同时也是一个普通的 CUDA 核函数，因此可以通过运行时现有的 cudaLaunchKernel 和 cudaLaunchKernelEx API 以相同的网格、1 配置启动。这在把 tile 核函数集成到已经通过这些 API 驱动启动的代码库时很有用。在 Python 中，ct.launch 接受四个位置参数：一个 CUDA 流、一个指定各维度 tile 块数量的网格元组、核函数对象，以及一个核函数实参元组。

**C++**

```cpp
my_kernel<<<dim3(num_blocks_x, num_blocks_y), 1>>>(a, b, c); // 第二个参数
```

,→必须为 1

**Python**

```cpp
import torch
stream = torch.cuda.current_stream() # CUDA 流对象
grid = (num_blocks_x, num_blocks_y, 1) # tile 块网格 (x, y, z)
ct.launch(stream, grid, my_kernel, (a, b, c))
```


#### 2.4.2.1 网格尺寸模式

一种常见模式是启动足够多的块以覆盖整个数组，其中最后一个块在一维或多维上可能超出数组的尺寸。

**C++**

```cpp
int num_blocks = (N + tile_size - 1) / tile_size; // 向上取整除法 ->
```

,→覆盖不完整的尾部

```cpp
kernel<<<num_blocks, 1>>>(in, out, N);
```

**Python**

```cpp
import math
grid = (math.ceil(N / TILE),) # 向上取整除法 -> 覆盖不完整的尾部
ct.launch(stream, grid, my_kernel, (arr_in, arr_out, TILE))
```

如何处理数组大小不能被 tile 大小整除的情况，将在第 2.4.6 节的小节中讨论。


### 2.4.3 查询块位置

每个块都需要知道自己位于网格中的何处，以便确定要处理数据的哪一部分。在 SIMT 中，程序员把 blockIdx 和 threadIdx 组合起来计算全局线程索引。在 tile 代码中，只需要块索引。块内的所有线程级索引工作都由编译器处理。在 C++ 中，ct::bid() 返回一个 uint3，其中包含三个维度上的块索引。ct::num_blocks() 返回一个 dim3，给出每个维度上的块总数（由核函数启动参数决定）。各个分量通过 .x、.y、.z 访问。在 Python 中，ct.bid(axis) 以 int32 标量返回当前块在给定轴（0、1 或 2）上的索引。ct.num_blocks(axis) 返回该轴上的块总数——这对于边界检查和循环计数很有用。

**C++**

```cpp
#include "cuda_tile.h"
__tile_global__ void my_kernel(float* a, float* b, float* c) {
    namespace ct = cuda::tiles;
    int bid_x = ct::bid().x; // 沿 .x 的块索引
    int bid_y = ct::bid().y; // 沿 .y 的块索引
    int num_x = ct::num_blocks().x; // 沿 .x 的块总数
}
```

**Python**

```cpp
@ct.kernel
def my_kernel(a, b, c):
    bid_x = ct.bid(0) # 沿轴 0 的块索引
    bid_y = ct.bid(1) # 沿轴 1 的块索引
    num_x = ct.num_blocks(0) # 沿轴 0 的块总数
```


### 2.4.4 创建 tile

在确定了块的身份之后，下一个问题就是 tile 核函数究竟操作什么。答案就是 tile：一个固定大小的多维标量元素数组，其形状和元素类型在编译期即已知。tile 的每个维度都必须是 2 的幂。tile 具有值语义。这意味着复制一个 tile 会复制其元素，并且两份副本完全独立。尽管如此，复制仍然很廉价，因为编译器掌控着 tile 在硬件内部的表示方式。程序员不需要为 tile 分配或释放内存。在实践中，tile 的创建方式有两种：要么从数组加载数据（「Tile 空间加载与存储」），要么使用工厂函数生成填充了指定模式的 tile。在 C++ 中，tile 类型是显式的：ct::tile<T, ct::shape<dims...>>，其中 T 是元素类型，ct::shape<dims...> 以模板参数的形式编码各个维度（整数值即每个轴上的编译期尺寸）。例如，ct::tile<float, ct::shape<8>> 是一个包含 8 个 float 的一维 tile，而 ct::tile<float, ct::shape<4, 4>> 是一个 4×4 的 float tile。由于形状是类型的一部分，它始终在编译期已知。工厂函数以完整的 tile 类型（见下文 Tile）作为模板参数：

- ct::zeros<Tile>() 和 ct::ones<Tile>()——填充为零或一的 tile。
- ct::full<Tile>(val)——每个元素取值均为 val 的 tile。
- ct::iota<Tile>()——包含 (0, 1, ..., N-1) 的 tile，其中 N 是该 tile 的大小。

本章的 C++ 示例都使用 using 别名（例如 using f32x4x4 = ct::tile<float, ct::shape<4, 4>>）以使调用处的 tile 类型保持可读。在 Python 中，tile 工厂函数的形状元组参数和 dtype 参数都是编译期值。Python 字面量（例如 (64, 64) 和 ct.float32）天然满足这一要求。也可以使用带 Constant 注解的核函数参数来提供它们，如下文「Python Constant[T]」所示。生成的 tile 暴露 .shape、.dtype 和 .ndim 属性，它们反映其编译期属性。工厂函数如下：

- ct.zeros(shape, dtype) 和 ct.ones(shape, dtype)——填充为零或一的 tile。
- ct.full(shape, fill_value, dtype)——填充任意常量值的 tile。
- ct.arange(size, dtype=...)——包含 [0, 1, ..., size-1] 的一维 tile。

**C++**

```cpp
#include "cuda_tile.h"
__tile__ void factories() {
    namespace ct = cuda::tiles;
    using i32x8 = ct::tile<int, ct::shape<8>>; // 1 维：8 个 int
    using f32x4x4 = ct::tile<float, ct::shape<4, 4>>; // 2 维：4x4 个 float
    auto z = ct::zeros<f32x4x4>(); // 全为 0
    auto o = ct::ones<f32x4x4>(); // 全为 1
    auto filled = ct::full<f32x4x4>(3.14f); // 全为 3.14
    auto seq = ct::iota<i32x8>(); // {0, 1, 2, 3, 4, 5, 6, 7}
}
```

**Python**

```cpp
import cuda.tile as ct
@ct.function
def factories():
    zeros = ct.zeros((64, 64), dtype=ct.float32) # 64x64 的 tile，全部为
```

,→0.0

```cpp
ones = ct.ones((128,), dtype=ct.float16) # 含 128 个元素的
```

,→tile，全部为 1.0

```cpp
filled = ct.full((32, 32), 3.14, dtype=ct.float32) # 32x32 的 tile，全部为
```

,→3.14

```cpp
seq = ct.arange(8, dtype=ct.int32) # [0, 1, 2, 3, 4,
```

,→ 5, 6, 7]


### 2.4.5 编译期常量

tile 编译器会为 tile 形状、数据类型以及其他结构化参数的每一种组合生成专用的机器代码。因此，影响所生成代码的取值必须在编译期已知。也就是说，tile 的形状和数据类型必须在编译期已知。「创建 tile」一节用字面量来指定 tile 的形状和数据类型：ct.zeros((64, 64), dtype=ct.float32) 和 ct::tile<int, ct::shape<8>>。形状也可以作为编译期已知的值通过核函数接口传入，如后面几节所示。


#### 2.4.5.1 Python Constant[T]

核函数参数上的 ct.Constant[T] 类型标注表明该参数是常量嵌入的。这意味着核函数内部对该参数的每次使用，其行为都如同在其位置写入了该字面值。类型参数是可选的，不带类型参数的 ct.Constant 嵌入任意类型的常量。ct.Constant 最常用于整数，即 ct.Constant[int]，用于决定 tile 形状和循环边界的参数上。

**Python**

```cpp
import cuda.tile as ct
@ct.kernel
def my_kernel(TILE: ct.Constant[int]):
    # TILE 是常量嵌入的：无论 TILE 出现在哪里，编译器都会看到它的
    # 字面值（例如 128）并生成专用代码。这里 TILE
```

,→决定

```cpp
# 工厂函数所构建 tile 的形状。
zeros = ct.zeros((TILE,), dtype=ct.float32)
```


#### 2.4.5.2 C++ integral_constant 与 _ic 字面量

在 CUDA Tile C++ 中，编译期值通过 ct::integral_constant 表达，该类型把数值编码在类型自身之中。ct::literals 命名空间中的 _ic 字面量提供了一种简洁的简写形式：0_ic 生成一个 ct::integral_constant<0> 值。接受编译期值的 API 同时支持非类型模板参数（NTTP）形式和 _ic 字面量形式。例如，ct::cat 沿指定维度连接两个 tile，而该维度必须在编译期已知。下面两行调用 ct::cat 时使用的编译期轴完全相同，区别仅在于编译期值写在哪里：

**C++**

```cpp
#include "cuda_tile.h"
__tile__ void concat_demo() {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    using T = ct::tile<int, ct::shape<4, 8>>;
    T lhs = ct::full<T>(0);
    T rhs = ct::full<T>(1);
```

```cpp
    auto a = ct::cat<0>(lhs, rhs); // NTTP 形式
    auto b = ct::cat(lhs, rhs, 0_ic); // _ic 形式
}
```

_ic 字面量还经常出现在另一个场合。ct::extents 和 ct::shape 各自都有 NTTP 形式（例如 ct::extents<std::uint32_t, 4, 8>）和花括号形式。与 NTTP 形式不同，花括号形式接受运行时取值，因此当有一个或多个维度只在启动时才知道时，应当使用这种形式：编译期维度用 _ic 字面量，运行时维度用普通变量。tile 空间 API（例如 ct::tensor_span 和 ct::partition_view，详见「Tile 空间加载与存储」）就用这种形式来包装此类数组：

**C++**

```cpp
auto shape2d = ct::extents{8_ic, length}; // 8 是编译期常量；length 是
```

,→运行时值。_ic 字面量是编译期值的统一简写形式，凡是以值形式出现的 API 参数需要编译期值时都应使用它，例如 ct::cat 的维度参数，或 extents、shape 的组成部分。


### 2.4.6 加载和存储 tile

正如第 1.2.2.3.1 节最初介绍的那样，CUDA tile 编程模型中有两个关键的内存对象：tile 和数组。数组是全局内存中元素的多维容器，对 tile 核函数的所有块都是可见的。tile 同样是元素的多维容器，但只存在于 CUDA tile 代码中的单个块内。tile 通常是数组中一部分元素。本节讨论从数组加载到 tile（以便在 tile 核函数中使用）以及把 tile 存回数组。后续小节将介绍加载和存储 tile 的两种方法

- 「Tile 空间加载与存储」介绍使用 tile 空间索引的加载和存储，这类索引使用视图对象，视图对象规定了数组元素如何映射到 tile 的可预测模式
- 「Gather 与 Scatter」介绍使用索引 tile 或指针 tile 的加载和存储，用以指明加载或存储时某个 tile 元素的源或目标所在的数组元素

性能提示：在支持的硬件上，编译器可以把 tile 空间加载降级为张量内存加速器（TMA），这比逐元素 gather 快得多。（就 C++ 一侧而言，另请参见「C++ 性能提示」。）程序员必须决定加载时越界元素取什么值。在 Python 中越界写入默认被静默丢弃；在 C++ 中使用带掩码的变体时也是如此。


#### 2.4.6.1 Tile 空间加载与存储

使用 tile 空间加载时，会创建一个视图对象，用于指定数组如何被划分成由 tile 大小的区域组成的网格。这种映射称为 tile 空间，tile 核函数可以通过 tile 空间索引一次加载或存储一个区域。tile 空间加载这一思想的核心是数组的分块视图，它指定数组的元素如何映射到指定大小的 tile。图 19 所示的分块视图是一种分区视图（partition view），它是一种 tile 空间，其中 tile 大小指定、互不重叠且彼此之间没有空隙。

![Figure 19](figures/fig-19.png)

**图 19：** 分区视图的 tile 空间索引。一个形状为 (10, 16) 的二维数组按形状为 (2, 4) 的 tile 进行划分，得到形状为 (5, 4) 的 tile 网格。每个单元格显示其 tile 空间索引 (i, j)。tile 空间索引 (1, 2) 处高亮的区域覆盖元素索引 (2, 8) 到 (3, 11)。

当数组维度不能被 tile 尺寸整除时，在一个或多个维度上跨越数组边界的 tile 将只被部分填充。程序员可以指定加载这些 tile 时的行为，这将在第 2.4.6.1.3 节介绍。分区视图是可以在数组上定义的若干种 tile 空间之一。两种语言中都还提供了另外两种：

- 按固定步长分隔的、形状固定的块，因此各块之间可能留有空隙，也可能相互重叠。C++ 中称为 ct::strided_view；Python 中向 Array.tiled_view 传入 traversal_steps 参数。
- 沿一个维度由元素索引 tile 选出的块，用于「Gather 与 Scatter」中介绍的不规则访问模式。C++ 中称为 ct::gather_scatter_view；Python 中使用 ct.load_advanced_indexing 和 ct.store_advanced_indexing。

分区视图是本章唯一演示的 tile 空间，也是 Array.tiled_view 默认产生的结果。至于其他几种，请参阅各语言的 API 参考（CUDA Tile C++ API 参考、cuTile Python 分块视图与高级索引）。


#### 2.4.6.1.1 分区视图加载与存储

结构化的 tile 空间加载是在全局内存与 tile 之间移动数据的首选方式。核函数必须先构建一个定义 tile 空间的视图对象，然后通过 tile 空间索引一次加载或存储一个 tile。在 C++ 中，分区视图分两步构建：

- ct::tensor_span——把一个原始指针与一个 ct::extents 配对，为该指针赋予多维结构。
- ct::partition_view——把该 span 划分成由固定大小 tile 组成的网格，并暴露出以 tile 空间坐标工作的 .load(idx. ..) / .store(tile, idx...) 方法。

在 Python 中，Array.tiled_view(tile_shape) 返回一个 TiledView，它把数组划分成给定形状的 tile。该视图暴露出接受 tile 空间索引的 .load(index) / .store(index, tile) 方法，直接对应 C++ 的 partition_view。

**注意**

本章的 C++ 示例代码用 __restrict__ 标注指针参数，并在核函数体靠前的位置调用 ct::assume_aligned(ptr, 16_ic)。这些是重要的性能标注，在第 2.4.12 节中进一步介绍。数值字面量上的 _ic 后缀（例如

128_ic、8_ic）将其标记为编译期常量，如「编译期常量」一节所介绍。

**C++**

```cpp
__tile_global__ void vec_add(float* __restrict__ a, float* __restrict__ b,
```

,→float* __restrict__ out) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
a = ct::assume_aligned(a, 16_ic);
b = ct::assume_aligned(b, 16_ic);
out = ct::assume_aligned(out, 16_ic);
// 第 1 步：为每个原始指针附加一个形状。128_ic 把 128 标记为
```

,→编译期常量。

```cpp
auto aSpan = ct::tensor_span{a, ct::extents{128_ic}};
auto bSpan = ct::tensor_span{b, ct::extents{128_ic}};
auto oSpan = ct::tensor_span{out, ct::extents{128_ic}};
// 第 2 步：把每个 span 划分成由固定 8 元素 tile 组成的 tile 空间。
auto aView = ct::partition_view{aSpan, ct::shape{8_ic}};
auto bView = ct::partition_view{bSpan, ct::shape{8_ic}};
auto oView = ct::partition_view{oSpan, ct::shape{8_ic}};
int bx = ct::bid().x; // 当前块的 tile 空间索引
```

,→沿 .x

```cpp
auto aTile = aView.load(bx); // 取 a 的第 bx 个 tile
auto bTile = bView.load(bx);
oView.store(aTile + bTile, bx); // 把 tile 写回第 bx 个
```

,→位置处的 out

```cpp
}
```

**Python**

```cpp
@ct.kernel
def vec_add(a, b, c, TILE: ct.Constant[int]):
    a_view = a.tiled_view((TILE,))
    b_view = b.tiled_view((TILE,))
    c_view = c.tiled_view((TILE,))
    bid = ct.bid(0)
    a_tile = a_view.load((bid,))
    b_tile = b_view.load((bid,))
    c_view.store((bid,), a_tile + b_tile)
```


#### 2.4.6.1.2 Python 单次调用加载与存储

Python 还提供了一种单次调用的形式，在每次加载和存储时直接内联给出 tile 形状，而无需显式的视图对象。ct.load(array, index, shape) 读取给定 tile 空间索引处、形状为 shape 的 tile。ct.store(array, index, tile) 是相应的写操作。ct.load/ct.store 和 Array.tiled_view 表达的是同一种 tile 空间访问模式。区别在于 tile 形状放在哪里。使用 Array.tiled_view 时，tile 形状一次性绑定到视图对象上；使用 ct.load/ct.store 时，tile 形状在每次调用时内联给出。当同一种划分方式在多次加载和存储之间重复使用时，优先使用 tiled_view；当单次性的加载用 ct.load/ct.store 表达更简洁时，则使用后者。

**Python**

```cpp
@ct.kernel
def vec_add(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0) # 当前块的 tile
```

,→空间索引沿轴 0

```cpp
a_tile = ct.load(a, index=(bid,), shape=(TILE,)) # (index, shape) =
```

,→取 a 中第 bid 个大小为 TILE 的区域

```cpp
b_tile = ct.load(b, index=(bid,), shape=(TILE,))
ct.store(c, index=(bid,), tile=a_tile + b_tile) # 把 tile 写回
```

,→c 中第 bid 个区域


#### 2.4.6.1.3 Tile 空间边界处理

在 C++ 中，partition_view 提供了不带掩码和带掩码的两种变体：

- .load(idx...) / .store(tile, idx...) 假定 tile 完全在界内。部分越界的访问是未定义行为。
- .load_masked(idx...) / .store_masked(tile, idx...) 安全地处理部分填充的边缘 tile。
- .load_masked() 默认用零填充越界位置；也可以选择其他填充模式（例如对 float tile 使用 NaN）。
- .store_masked() 静默丢弃越界写入。

当数组能被 tile 大小整除时，优先使用不带掩码的加载和存储变体。当必须处理边界条件时，即使对完全填满的 tile 也可以使用带掩码的变体。这也是本指南中第一个数组维度为运行时值的 C++ 示例。ct::extents{N} 接受运行时维度，而 ct::extents 支持编译期（_ic）取值与运行时取值的任意组合，因此 span 和分区视图可以包装那些大小只有在核函数启动时才知道的数组。在 Python 中，ct.load 接受 padding_mode 参数，用来控制越界元素获得什么值。常用的模式有两种：

- PaddingMode.UNDETERMINED（默认）——越界元素的值交由实现决定。tile 仍会做边界检查，因此加载绝不会读取数组之外的内存；只是越界 lane 得到的值未作规定。当越界 lane 从不被读取时，这种方式是合适的。
- PaddingMode.ZERO——越界元素用零填充。

对于存储，ct.store 不需要 padding_mode 参数：默认情况下它会对 tile 相对于数组做边界检查，并静默丢弃对越界位置的写入。相同的规则也适用于 tiled_view，它在创建视图时就固定了 padding_mode。ct.load 和 ct.store 还接受 check_bounds 参数，默认值为 True。padding_mode 决定越界 lane 中存放什么内容，而 check_bounds 决定是否根本不检查边界：当 check_bounds=False 时，超出数组范围的访问是未定义行为，会读取或覆盖相邻内存。它就是上面 C++ 中不带掩码的 .load() / .store() 的 Python 对应物，遵循同样的建议。TiledView.load 和 TiledView.store 接受同一个关键字参数。

**C++**

```cpp
__tile_global__ void edge_safe(float* __restrict__ in, float* __restrict__
```

,→out, int N) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
in = ct::assume_aligned(in, 16_ic);
out = ct::assume_aligned(out, 16_ic);
// ct::extents{N} 使用运行时维度；128_ic 仍为编译期常量。
auto inView = ct::partition_view{ct::tensor_span{in, ct::extents{N}},
```

,→ct::shape{128_ic}};

```cpp
auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{N}},
```

,→ct::shape{128_ic}};

```cpp
int bx = ct::bid().x;
auto tile = inView.load_masked(bx); // 带掩码的加载：越界 lane 默认为
```

,→0

```cpp
outView.store_masked(tile, bx); // 带掩码的存储：越界写入
```

,→被静默丢弃

```cpp
}
```

**Python**

```cpp
@ct.kernel
def edge_safe(arr_in, arr_out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    tile = ct.load(arr_in, index=(bid,), shape=(TILE,),
                   padding_mode=ct.PaddingMode.ZERO) # a 的越界 lane
```

,→所在的部分边缘 tile 变为 0

```cpp
ct.store(arr_out, index=(bid,), tile=tile) # 越界写入
```

,→被静默丢弃。在 C++ 核函数内部，.load_masked() 和 .store_masked() 负责处理部分填充的边缘 tile。在 Python 核函数内部，加载时的 PaddingMode.ZERO 确保部分填充的边缘 tile 以零填充，而 ct.store 依靠其默认的边界检查，静默丢弃超出数组边界的写入。有关完整的填充模式、掩码选项和填充值，请参阅各语言的 API 参考（CUDA Tile C++ 视图填充、cuTile Python 填充模式）。从完全位于数组之外的 tile 加载或向其存储是未定义行为。这里讨论的边界处理仅适用于在一个或多个维度上部分越界的 tile。


#### 2.4.6.2 Gather 与 Scatter

「Tile 空间加载与存储」中的 tile 空间加载使用的是分区视图，它定义了数组一种规则的、按块对齐的划分。当访问模式不规则或依赖数据时——例如查找表或置换——gather 和 scatter 操作允许从数组中非均匀、非连续的元素加载 tile，或把 tile 存储到这些元素上。……或通过任意索引或地址。Gather 和 scatter 操作在 C++ 和 Python 中的写法略有不同：

- Python 使用整数索引 tile，传递给 ct.gather() / ct.scatter()，并带有内置的边界检查。
- C++ 使用指针 tile，传递给 ct::load() / ct::store()，并提供带掩码的变体 ct::load_masked() 和 ct::store_masked()，它们接受一个布尔掩码 tile 以处理位于数组边界的 tile。

在 C++ 中，gather 和 scatter 的做法是构造一个指针 tile（每个元素一个指针），然后把该指针 tile 传给 ct::load() 或 ct::store()。标量指针与整数 tile 之间的算术按元素逐个进行，产生一个指针 tile。这是在 C++ 中构造 gather/scatter 索引 tile 的惯用写法。在 Python 中，ct.gather 加载索引 tile 中每个索引处的元素。边界检查默认开启：越界索引返回一个填充值（默认为零，可通过 padding_value= 配置），也可以用 check_bounds=False 关闭。ct.scatter 为每个索引存入一个值；越界写入被静默丢弃，check_bounds=False 同样适用于此。

**C++**

```cpp
__tile_global__ void vec_add_gather(int* __restrict__ a, int* __restrict__ b,
```

,→int* __restrict__ out) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
using i32x8 = ct::tile<int, ct::shape<8>>;
a = ct::assume_aligned(a, 16_ic);
b = ct::assume_aligned(b, 16_ic);
out = ct::assume_aligned(out, 16_ic);
int bx = ct::bid().x;
auto offsets = 8 * bx + ct::iota<i32x8>(); // 元素级偏移，
```

,→每个 lane 一个

```cpp
// 标量指针 + int tile = 指针 tile（每个偏移一个指针）。
auto aPtrs = a + offsets;
auto bPtrs = b + offsets;
auto aTile = ct::load(aPtrs); // gather：每个
```

,→指针一次加载

```cpp
auto bTile = ct::load(bPtrs);
ct::store(out + offsets, aTile + bTile); // scatter：每个
```

,→指针一次存储

```cpp
}
```

**Python**

```cpp
@ct.kernel
def vec_add_gather(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    indices = bid * TILE + ct.arange(TILE, dtype=ct.int32) # 每个 lane 一个元素
```

,→索引

```cpp
a_tile = ct.gather(a, indices) # 加载
```

,→每个 lane 的 a[indices[i]]

```cpp
b_tile = ct.gather(b, indices)
ct.scatter(c, indices, a_tile + b_tile) # 为每个索引存入一个
```

,→值到 c 中


#### 2.4.6.2.1 Gather 与 Scatter 的边界处理

「Gather 与 Scatter」中介绍的 gather/scatter 操作，其边界处理遵循不同的规则。在 Python 中，ct.gather 和 ct.scatter 默认是边界安全的。越界读取返回一个填充值（默认为零），越界写入被静默丢弃。当你能证明每个索引都在范围内时，可以关闭边界检查；这样做会使越界访问成为未定义行为。有关可选的掩码和填充值开关，请参阅 API 参考（CUDA Tile C++ 加载操作、cuTile Python 加载/存储操作）。在 C++ 中，边界检查不是自动的。程序员构造一个布尔掩码（例如把偏移与数组长度比较），并把它传给 ct::load_masked 或 ct::store_masked：

**C++**

```cpp
__tile_global__ void gather_safe(int* __restrict__ arr, int* __restrict__ out,
```

,→ int N) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
using i32x8 = ct::tile<int, ct::shape<8>>;
arr = ct::assume_aligned(arr, 16_ic);
out = ct::assume_aligned(out, 16_ic);
int bx = ct::bid().x;
auto offsets = 8 * bx + ct::iota<i32x8>(); // 元素级偏移，
```

,→每个 lane 一个

```cpp
auto mask = offsets < N; // 布尔 tile：为真表示
```

,→该偏移在界内

```cpp
auto ptrs = arr + offsets; // 指针 tile，每个
```

,→偏移一个

```cpp
auto tile = ct::load_masked(ptrs, mask, 0); // 被掩码的 lane 获得填充
```

,→值 0

```cpp
ct::store_masked(out + offsets, tile, mask); // 被掩码的 lane 在存储时被跳过
```

,→存储时

```cpp
}
```


### 2.4.7 控制流

从程序员的角度看，每个 tile 核函数块只遵循一条控制流路径。条件和循环边界中的标量值驱动着控制流，而循环体内的 tile 运算则由编译器分摊到各个硬件线程上。

并非所有控制流结构都受支持。例如，在 tile 代码中不允许从循环内部返回。完整的限制清单请参阅各语言的 API 参考（CUDA Tile C++ 通用原则、cuTile Python 控制流）。


#### 2.4.7.1 循环

一种常见模式是遍历数组中的各个 tile，逐一处理。在 C++ 中，ct::irange 是一个前向范围，表示从下界到（不含）上界的递增整数序列，可以带一个可选步长。使用 ct::irange 能向编译器提供有关迭代边界的结构化信息，编译器可借此更好地优化所生成的代码。要让该优化生效，循环变量必须通过基于 ct::irange 的范围 for 表达式来绑定。在 Python 中，内置的 range()、for、while 以及嵌套循环在 tile 代码中都受支持。步长参数必须严格为正；不支持负步长的范围。下面的单块核函数对一个一维数组的所有 tile 求和：

**C++**

```cpp
__tile_global__ void tile_sum(float* __restrict__ arr, float* __restrict__
```

,→out, int num_tiles) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
using f32x8 = ct::tile<float, ct::shape<8>>;
arr = ct::assume_aligned(arr, 16_ic);
out = ct::assume_aligned(out, 16_ic);
auto inView = ct::partition_view{ct::tensor_span{arr, ct::extents{8 *
```

,→num_tiles}},

```cpp
                                  ct::shape{8_ic}};
auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{8_ic}},
                                  ct::shape{8_ic}};
auto acc = ct::full<f32x8>(0.0f);
// 对 ct::irange 使用范围 for 循环可为编译器提供结构化的迭代
```

,→边界。

```cpp
for (auto k : ct::irange(0, num_tiles)) {
    auto tile = inView.load(k);
    acc = acc + tile; // 把第 k 个
```

,→个 tile 累加到 acc 中

```cpp
}
outView.store(acc, 0); // 把最终
```

,→结果写成 out 的第 0 个 tile

```cpp
}
```

**Python**

```cpp
@ct.kernel
def tile_sum(arr, out, TILE: ct.Constant[int], N_TILES: ct.Constant[int]):
    # 预期的网格：(1,)——用单个块对 arr 的所有 tile 求和。
```

```cpp
acc = ct.zeros((TILE,), dtype=ct.float32)
for k in range(N_TILES): # range() 可以
```

,→在 tile 代码中直接使用

```cpp
tile = ct.load(arr, index=(k,), shape=(TILE,))
acc = acc + tile # 把第 k 个
```

,→tile 累加到 acc 中

```cpp
ct.store(out, index=(0,), tile=acc) # 把最终
```

,→结果写成 out 的第 0 个 tile


#### 2.4.7.2 条件语句

标准的 if/else 条件语句可以正常工作。由于每个块只遵循一条控制流路径，关于同一 warp 内分支分歧的种种考虑对 tile 核函数并不适用。

**C++**

```cpp
__tile_global__ void conditional_load(float* __restrict__ arr, float* __
```

,→restrict__ out, int N) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
using f32x8 = ct::tile<float, ct::shape<8>>;
arr = ct::assume_aligned(arr, 16_ic);
out = ct::assume_aligned(out, 16_ic);
auto inView = ct::partition_view{ct::tensor_span{arr, ct::extents{N}},
```

,→ct::shape{8_ic}};

```cpp
auto outView = ct::partition_view{ct::tensor_span{out, ct::extents{N}},
```

,→ct::shape{8_ic}};

```cpp
int bx = ct::bid().x;
int nb_x = ct::num_blocks().x;
auto tile = ct::full<f32x8>(0.0f); // 最后一个块的分支所用的默认值
// 标量条件 -> 每个块一条控制流路径；不存在需要
```

,→推理的分歧。

```cpp
if (bx < nb_x - 1) {
    tile = inView.load(bx); // 除最后一个块之外的所有块
}
outView.store_masked(tile, bx); // 使用掩码以处理可能存在的
```

,→部分填充的最后一个 tile

```cpp
}
```

**Python**

```cpp
@ct.kernel
def conditional_load(arr, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
```

```cpp
# 标量条件 -> 每个块一条控制流路径；不存在需要
```

,→推理的分歧。

```cpp
if bid < ct.num_blocks(0) - 1:
    tile = ct.load(arr, index=(bid,), shape=(TILE,)) # 所有块
```

,→除最后一个之外

```cpp
else:
    tile = ct.zeros((TILE,), dtype=ct.float32) # 最后一个块：
```

,→输出全零

```cpp
ct.store(out, index=(bid,), tile=tile)
```


### 2.4.8 逐元素算术与广播

tile 支持标准的逐元素算术。当两个操作数具有兼容但不同的形状时，较小者会在执行运算前被广播以匹配。


#### 2.4.8.1 广播

广播遵循 NumPy 语义：标量在整个 tile 上复制；长度为 1 的单例维度被拉伸以匹配另一操作数的对应维度；较低秩的操作数通过对缺失的前导维度按单例处理，对齐到较高秩操作数的尾部维度。如果两个对应维度都非单例且不相等，则该运算是病式的。下面的例子在一次加法中同时演示了单例拉伸和秩提升：形状为 8x2 的秩 2 tile 被秩提升为 1x8x2，然后与形状为 4x1x2 的秩 3 tile 广播到公共形状 4x8x2。

**C++**

```cpp
auto x = ct::iota<ct::tile<int, ct::shape<8, 2>>>(); // 8x2（秩 2）
auto y = ct::iota<ct::tile<int, ct::shape<4, 1, 2>>>(); // 4x1x2（秩 3）
auto z = x + y; // x 被提升为
```

,→1x8x2，然后广播到 4x8x2

**Python**

```cpp
x = ct.full((8, 2), 3, dtype=ct.int32) # 8x2（秩 2）
y = ct.full((4, 1, 2), 5, dtype=ct.int32) # 4x1x2（秩 3）
z = x + y # x 被提升为 1x8x2，然后
```

,→广播到 4x8x2


#### 2.4.8.2 算术运算符

所有受支持的算术运算符都对 tile 逐元素应用，并产生广播形状的新 tile。标量与 tile 组合时会在每个元素上广播。当操作数类型不同时，优先保留更多信息的类型：

- tile 与 tile 组合：结果是精度或范围更大的那种类型的 tile。例如：

- int + float 得到 float
- int16 + int32 得到 int32
- 标量与 tile 组合：当标量的类型可以精确表示在 tile 的元素类型中时（例如整数字面量 2 与 int tile 组合，或 2.0f 与 float tile 组合），运算在 tile 的元素类型中进行。当标量必须收窄才能适应 tile 的元素类型时（例如字面量 2.5 与 int tile 组合），两种语言有所不同：
- Python 将结果提升为可同时容纳两者的类型
- C++ 将该表达式拒绝为病式

下面的片段说明了这种 divergent 的标量-tile 情况：

**C++**

```cpp
using i32x8 = ct::tile<int, ct::shape<8>>;
i32x8 x = ct::full<i32x8>(3);
x + 2; // OK - int 字面量匹配 int tile 元素类型
x + 2.5; // 病式 - 2.5 会收窄为 int
```

**Python**

```cpp
x = ct.full((8,), 3, dtype=ct.int32)
x + 2 # int32 - int 字面量匹配 int32 tile dtype
x + 2.5 # float32 - 结果被提升以同时容纳两者
```

实践中，尽可能用 tile 的元素类型书写标量字面量，并在需要不同精度时显式转换。当操作数是已加载的 tile 时，核函数内部适用相同规则：

**C++**

```cpp
__tile_global__ void elementwise(float* __restrict__ a, float* __restrict__ b,
```

,→ float* __restrict__ out, int N) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
a = ct::assume_aligned(a, 16_ic);
b = ct::assume_aligned(b, 16_ic);
out = ct::assume_aligned(out, 16_ic);
auto aView = ct::partition_view{ct::tensor_span{a, ct::extents{N}},
```

,→ct::shape{8_ic}};

```cpp
auto bView = ct::partition_view{ct::tensor_span{b, ct::extents{N}},
```

,→ct::shape{8_ic}};

```cpp
auto cView = ct::partition_view{ct::tensor_span{out, ct::extents{N}},
```

,→ct::shape{8_ic}};

```cpp
int bx = ct::bid().x;
auto x = aView.load(bx);
auto y = bView.load(bx);
```

```cpp
// 2.0f 匹配 float tile 的元素类型，因此不需要
```

,→收窄转换。

```cpp
    // 标量在每个元素上广播；然后 + 逐元素执行。
    auto z = 2.0f * x + y;
    cView.store(z, bx);
}
```

**Python**

```cpp
@ct.kernel
def elementwise(a, b, c, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    x = ct.load(a, index=(bid,), shape=(TILE,))
    y = ct.load(b, index=(bid,), shape=(TILE,))
    # 2.0 是松散类型的 float 常量；与 float tile 一起时，结果
```

,→保持为 float。

```cpp
# 标量在 tile 的每个元素上广播，然后 + 逐元素
```

,→执行。

```cpp
z = 2.0 * x + y
ct.store(c, index=(bid,), tile=z)
```

当你需要显式控制舍入模式或次正规数处理时，CUDA Tile API 提供了显式暴露这些选择的数学函数，既有逐元素算术（例如 ct.add、ct::add），也有超越函数（例如 exp 和 tanh）。


### 2.4.9 Tile 原语

工厂函数（「创建 Tile」）、加载与存储（「Tile 空间加载与存储」）以及逐元素算术（「逐元素算术与广播」）都是 tile 原语，也就是语言的一部分操作。程序员以 tile 粒度编写它们，编译器将它们映射到硬件，包括在可用时映射到 Tensor Core。本节介绍 CUDA tile 中可用的其他原语。


#### 2.4.9.1 矩阵乘法

两个 tile 的矩阵乘法是实现两个数组之间矩阵乘法的基础操作。CUDA Tile 提供两种 tile 之间的矩阵乘法形式：纯矩阵乘法（matmul），即 a @ b，以及矩阵乘加（mma），即 a @ b + acc。在 mma 中，累加器携带从一个 K-tile 到下一个的部分积。这在分块矩阵乘法的内层循环中很有帮助。matmul 和 mma 都支持 2D 矩阵乘法以及 3D 批处理乘法，并支持混合操作数与累加器的数据类型（精度）。秩和元素类型约束记录在这些操作的 API 参考中（CUDA Tile C++ matrix multiplication、cuTile Python matmul）。下面核函数中使用的一种常见模式是，无论输入精度如何都以 FP32 累加，并在存储时转换到输出元素类型。在 Python 中这是带有 FP32 类型 acc 的 ct.mma(a, b, acc)。在 C++ 中这是带有显式 FP32 累加器类型的 ct::mma(a, b, acc)。K 循环迭代 ceil(K / tk) 次，以覆盖 A 的右边缘和 B 的下边缘；部分 K-tile 在加载时被零填充（Python 中为 PaddingMode.ZERO，C++ 中为 .load_masked()），而

C 侧的部分 M/N 边缘 tile 由存储侧的 OOB 丢弃处理（Python 中为 ct.store，C++ 中为 .store_masked()）。

**C++**

```cpp
__tile_global__ void gemm(const __half* __restrict__ A, const __half* __
```

,→restrict__ B, float* __restrict__ C,

```cpp
                      std::size_t M, std::size_t K, std::size_t N) {
namespace ct = cuda::tiles;
using namespace ct::literals;
using f32_acc = ct::tile<float, ct::shape<32, 32>>;
A = ct::assume_aligned(A, 16_ic);
B = ct::assume_aligned(B, 16_ic);
C = ct::assume_aligned(C, 16_ic);
constexpr auto tm = 32_ic;
constexpr auto tn = 32_ic;
constexpr auto tk = 16_ic;
auto aView = ct::partition_view{ct::tensor_span{A, ct::extents{M, K}},
```

,→ct::shape{tm, tk}};

```cpp
auto bView = ct::partition_view{ct::tensor_span{B, ct::extents{K, N}},
```

,→ct::shape{tk, tn}};

```cpp
auto cView = ct::partition_view{ct::tensor_span{C, ct::extents{M, N}},
```

,→ct::shape{tm, tn}};

```cpp
auto [bx, by, bz] = ct::bid();
auto acc = ct::full<f32_acc>(0.0f); // FP32 累加器
std::size_t num_k = (K + tk - 1) / tk;
for (auto k : ct::irange(std::size_t{0}, num_k)) {
    acc = ct::mma(aView.load_masked(bx, k), // 零填充部分 K-
```

,→tile

```cpp
                      bView.load_masked(k, by),
                      acc); // acc += a @ b
    }
    cView.store_masked(acc, bx, by); // 丢弃 OOB 边缘 lane
}
```

**Python**

```cpp
@ct.kernel
def gemm(A, B, C,
         tm: ct.Constant[int], tn: ct.Constant[int], tk: ct.Constant[int]):
    bx, by = ct.bid(0), ct.bid(1)
    num_k = ct.num_tiles(A, axis=1, shape=(tm, tk)) # K-tile 的数量
    acc = ct.full((tm, tn), 0, dtype=ct.float32) # FP32 累加器
    for k in range(num_k):
        a = ct.load(A, index=(bx, k), shape=(tm, tk),
                    padding_mode=ct.PaddingMode.ZERO) # 零填充部分 K-
```

,→tile

```cpp
    b = ct.load(B, index=(k, by), shape=(tk, tn),
                padding_mode=ct.PaddingMode.ZERO)
    acc = ct.mma(a, b, acc) # acc += a @ b
ct.store(C, index=(bx, by), tile=acc.astype(C.dtype)) # 转换 + 存储
```


#### 2.4.9.2 归约与扫描

归约是把 tile 折叠为标量或一行标量的工具。计算 softmax 的分母、layer norm 的均值和方差，或 attention 打分中的最大值，都涉及归约操作。一开始值得内化的一点是结果的形状。Python 默认丢弃被归约的轴（传入 keepdims=True 可将其保留为长度 1）；C++ 始终保留它，从而保持 tile 的秩。下面两个片段都沿轴 1 归约一个 2x4 tile；输出形状是可见的差异。

**C++**

```cpp
using namespace ct::literals;
using i32x2x4 = ct::tile<int, ct::shape<2, 4>>;
auto x = ct::iota<i32x2x4>(); // [[0,1,2,3],[4,5,6,7]]
auto row_sums = ct::sum(x, 1_ic); // 形状 (2, 1) - 轴
```

,→被保留

```cpp
// row_sums == [[6], [22]]
```

**Python**

```cpp
x = ct.arange(8, dtype=ct.int32).reshape((2, 4)) # [[0,1,2,3],[4,5,6,7]]
s = ct.sum(x, axis=1) # 形状 (2,) - 轴
```

,→被丢弃

```cpp
s_k = ct.sum(x, axis=1, keepdims=True) # 形状 (2, 1) - 轴
```

,→被保留

```cpp
# s == [6, 22]; s_k == [[6], [22]]
```

扫描是其累积对应物，沿某一轴产生累积结果。例如，前缀和（cumsum）产生与输入维度相等的输出，其中给定索引处的值是沿指定轴直到并包括该索引的所有元素之和。有关各语言中可用的完整集合，请参阅 API 参考（CUDA Tile C++ reductions and scans、cuTile Python reductions and scans）。


#### 2.4.9.3 转置与置换

两个相关原语在不触及数据的情况下重排 tile 的轴：transpose 交换前两个轴，permute 做任意重排。它们出现在 tile 的逻辑布局需要在操作之间改变的任何地方，例如物化 matmul 操作数的转置、在 attention 块中交换行与列，或在广播前对齐各轴。

在 Python 中，对秩 2 tile 的 ct.transpose(x) 交换其两个轴；对更高秩 tile 它接受显式的 axis0 / axis1 参数。ct.permute(x, axes) 接受轴索引元组。在 C++ 中，ct::transpose(x) 交换前两个维度（尾部维度被保留），ct::permute(x, map) 接受描述新顺序的 ct::dimension_map。

**C++**

```cpp
using namespace ct::literals;
using t2d = ct::tile<int, ct::shape<2, 4>>;
using t3d = ct::tile<int, ct::shape<2, 2, 2>>;
auto tx = ct::iota<t2d>();
auto ty = ct::transpose(tx); // 形状 (4,
```

,→2)

```cpp
auto tz = ct::iota<t3d>();
auto tw = ct::permute(tz, ct::dimension_map{2_ic, 0_ic, 1_ic}); // 轴 (0,1,
```

,→2) -> (2,0,1)

**Python**

```cpp
tx = ct.arange(8, dtype=ct.int32).reshape((2, 4))
ty = ct.transpose(tx) # 形状 (4,
```

,→2)

```cpp
tz = ct.arange(8, dtype=ct.int32).reshape((2, 2, 2))
tw = ct.permute(tz, (2, 0, 1)) # 轴 (0,1,
```

,→2) -> (2,0,1)


#### 2.4.9.4 逐元素选择

逐元素选择是条件语句的 tile 形式：给定一个布尔 tile 和两个操作数 tile，每个输出元素根据对应的布尔值从其中一个或另一个中选取。条件被广播到操作数形状；操作数类型必须兼容（各语言的精确规则见 API 参考：CUDA Tile C++ select、cuTile Python selection）。Python 写作 ct.where(cond, x, y)；C++ 写作 ct::select(cond, lhs, rhs)。

**C++**

```cpp
using namespace ct::literals;
auto cond = ct::iota<ct::tile<int, ct::shape<4>>>() < 2; // {T, T, F, F}
auto t = ct::full<ct::tile<float, ct::shape<4>>>( 1.0f);
auto f = ct::full<ct::tile<float, ct::shape<4>>>(-1.0f);
auto r = ct::select(cond, t, f); // {1, 1, -1, -1}
```

**Python**

```cpp
cond = ct.arange(4, dtype=ct.int32) < 2 # [T, T, F, F]
x_true = ct.full((4,), 1.0, dtype=ct.float32)
x_false = ct.full((4,), -1.0, dtype=ct.float32)
result = ct.where(cond, x_true, x_false) # [1, 1, -1, -1]
```


#### 2.4.9.5 数学函数

常见的逐元素数学运算在 tile 代码中以 ct 命名空间中的函数形式提供：

- add, sub, mul
- truediv, floordiv, cdiv
- mod
- pow
- exp, exp2, log, log2
- sqrt, rsqrt
- sin, cos, tan
- sinh, cosh, tanh
- minimum, maximum
- negative
- floor, ceil

每个函数对其输入 tile 逐元素应用运算，并返回相同形状的 tile。这些运算在 tile 代码中也适用于标量。有关精确细节和受支持逐元素运算的完整列表，请参阅 API 参考：

- cuTile Python Math Operations。
- CUDA Tile C++ Math Operations。


### 2.4.10 原子内存操作

在 tile 代码中需要使用内存原子操作的情况有两种：

- 在跨块争用中，每个块产生部分结果，并使用原子操作将其与其他块在全局内存位置中的部分结果合并。
- 在块内争用中，tile 的多个元素被写入内存中的同一位置。

对 tile 的原子操作对 tile 的每个元素执行一次原子更新。逐元素操作是原子的，但整个调用不是。逐元素原子操作的顺序未指定。在 Python 中，原子操作通过数组中的索引寻址目标，约定与 ct.gather 和 ct.scatter 相同。可选参数控制边界检查、内存序和线程作用域。默认值（开启边界检查、ACQ_REL、device 作用域）使普通调用只需传递数组、索引和更新值。TiledView 也以实例方法形式暴露归约风格的原子操作，命名带有 atomic_store_ 前缀（例如 TiledView.atomic_store_add(index, update)）；这些方法通过 tile 空间索引寻址目标，不返回值，并下推为 PTX 中的原子归约。当不需要先前值时，优先使用 TiledView 形式以获得更好的性能。在 C++ 中，原子操作接受指针和对应的值：单个位置用原始指针和标量，或指针 tile 和值 tile。内存序是调用点的编译时类型标签，例如 ct::memory_order_relaxed_t{}。线程作用域是相同形式的类型标签，省略时默认为系统范围可见性。ct::partition_view 和 ct::strided_view 还以成员函数形式暴露归约原子操作（atomic_add、atomic_sub、atomic_and、atomic_or、atomic_xor、atomic_max 和 atomic_min）。这些方法通过 tile 空间索引而非指针寻址目标，并像 .store() 一样先取

值 tile、后取索引。与返回内存中先前值的自由函数不同，它们不返回任何东西。与 Python 一样，当不需要先前值时优先使用它们：成员形式下推为硬件归约，而指针 tile 下推为每个元素一次原子操作。ct::gather_scatter_view 不提供它们。


#### 2.4.10.1 跨块争用

在下面的代码示例中，跨块争用发生是因为不同块正在写入同一内存位置 out。若没有原子操作，并行运行的块会导致错误答案。在本例中使用了设备线程作用域（C++ 中为 ct::thread_scope_device_t{}，Python 中线程作用域默认为设备范围作用域），因为内存操作的结果必须对在设备上运行的所有块可见。Python 核函数使用 TiledView.atomic_store_add，因为每个块的部分和被累加到 out[0] 并立即丢弃。

**C++**

```cpp
__tile_global__ void block_sum(int* __restrict__ arr, int* __restrict__ out,
```

,→std::size_t N) {

```cpp
namespace ct = cuda::tiles;
using namespace ct::literals;
constexpr auto TILE = 16_ic;
arr = ct::assume_aligned(arr, 16_ic);
out = ct::assume_aligned(out, 16_ic);
auto aView = ct::partition_view{ct::tensor_span{arr, ct::extents{N}},
                                ct::shape{TILE}};
int bid = ct::bid().x;
auto tile = aView.load_masked(bid); // 部分最终 tile ->
```

,→OOB lane 默认为 0

```cpp
auto partial = ct::sum(tile, 0_ic); // 归约为 1 元素
```

,→tile

```cpp
ct::atomic_add(out, (int)partial, // 把标量累加
```

,→到 out[0]

```cpp
ct::memory_order_relaxed_t{}, // 单位置
```

,→累加器 -> relaxed 即可

```cpp
                   ct::thread_scope_device_t{}); // 在整个设备上可见
}
```

**Python**

```cpp
@ct.kernel
def block_sum(arr, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    # 部分最终 tile -> OOB lane 默认为 0
    tile = ct.load(arr, index=(bid,), shape=(TILE,),
                      padding_mode=ct.PaddingMode.ZERO)
    partial = ct.sum(tile) # 归约为标量
    out.tiled_view((1,)).atomic_store_add((0,), partial) # 原子地
```

,→累加到 out[0]


#### 2.4.10.2 块内争用

在下面的代码片段中，块内争用发生是因为 tile 的所有值都被原子加到内存中的单个位置。在本例中，ptrs tile 中的每个元素都指向内存中的同一位置 slot。由 ct::iota<i32x16>() 创建的 tile 的每个元素都被原子加到该内存位置中存储的值上。来自一个 tile 到单个内存地址的多个原子操作的执行顺序未指定。使用块线程作用域 ct::thread_scope_block_t{} 来指定原子操作的结果只需在本线程块内可见。

**C++**

```cpp
using i32x16 = ct::tile<int, ct::shape<16>>;
int* slot = /* pointer to the contended location */;
// 16 个 lane 都指向同一地址。加法是可交换的，因此
// 未指定的顺序不影响这个和；块作用域即可，
// 因为争用停留在一个块内。
auto ptrs = ct::full<ct::tile<int*, ct::shape<16>>>(slot);
ct::atomic_add(ptrs, ct::iota<i32x16>(),
            ct::memory_order_relaxed_t{},
            ct::thread_scope_block_t{});
```

**注意**

这仅用于说明目的。要在块内把 tile 求和为标量，第 2.4.9.2 节所示的 tile 归约操作是首选方法。


#### 2.4.10.3 受支持的原子操作

tile 代码支持多种原子内存操作，它们在如何把正在写入的值与内存中已有的值组合方面有所不同：

- atomic_and - 在传入值与内存中的值之间执行逐元素原子按位 AND
- atomic_or - 在传入值与内存中的值之间执行逐元素原子按位 OR
- atomic_xor - 在传入值与内存中的值之间执行逐元素原子按位 XOR
- atomic_max - 在传入值与内存中的值之间执行逐元素比较，并将较大值存入内存
- atomic_min - 在传入值与内存中的值之间执行逐元素比较，并将较小值存入内存

- atomic_add - 把传入值加到内存中的值上，并将结果存入内存
- atomic_sub（仅 C++）- 从内存中的值减去传入值，并将结果存入内存
- atomic_xchg - 把传入值写入内存，并返回写入前内存中的值
- atomic_cas（C++ 中为 atomic_compare_exchange）- 在内存中的值与作为参数传入的期望值之间执行逐元素比较。若匹配，则用期望的新值替换内存中的值

有关所有受支持原子内存操作的完整文档，请参阅 CUDA Tile C++ API Reference 或 cuTile Python API Reference 的内存操作部分。


### 2.4.11 优化提示

优化提示是附加到源构造（tile 核函数、加载/存储调用点等）上的元数据，用于指导编译器的代码生成。提示不改变程序语义：有无提示时核函数的编译与运行相同，因此可以自由添加、移除或调优，而不影响正确性。编译器也可以忽略任何提示。提示有两个一般属性：

- 提示是按构造的。提示适用于它所附加的特定核函数或特定调用表达式，而不适用于周围的代码。
- 提示可以按架构指定。每个提示可以为不同的 GPU 架构设置不同的值，也可以设置一个适用于所有目标的单一值。

两种语言以不同方式暴露提示：

- C++ 使用放在相关声明或语句上的 C++ 属性。
- Python 使用核函数装饰器以及各个内存操作调用点上的关键字参数。

提示种类的集合——每种提示实际控制什么——在两种语言之间共享，并记录在「提示种类」中。


#### 2.4.11.1 C++ – cutile::hint 属性

在 C++ 中，提示用 C++ 属性 cutile::hint 表达：

```cpp
[[ cutile::hint(arch, kind1=value1, kind2=value2, ...) ]]
```

第一个参数是目标架构，编码为整数，约定与 __CUDA_ARCH__ 宏相同（例如 sm_90 为 900，sm_100 为 1000）。特殊值 0 表示适用于每个目标架构的架构无关提示。其余每个参数都是 kind=value 对，指定提示种类及其值。cutile::hint 属性适用于它所前置的构造：

- 对于 tile 核函数，把属性放在函数声明上。
- 对于诸如 ct::load、ct::store 以及 ct::partition_view 加载/存储等内存操作，把它放在包含该调用的表达式语句上。

其他放置方式有限制；完整规则集见 CUDA Tile C++ hint specification。下面的核函数说明了两种放置：一个为 sm_90 和 sm_100 设置不同 num_cta_in_cga 的核函数级提示，以及一个将特定加载标记为带宽密集的表达式语句提示。

**C++**

```cpp
[[ cutile::hint(900, num_cta_in_cga=4), // sm_90：每个 cluster 优先 4 个 CTA
```

,→

```cpp
cutile::hint(1000, num_cta_in_cga=8) ]] // sm_100：每个 cluster 优先 8 个 CTA
```

,→

```cpp
__tile_global__ void optimization_hints(float* __restrict__ in,
                                        float* __restrict__ out) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    in = ct::assume_aligned(in, 16_ic);
    out = ct::assume_aligned(out, 16_ic);
    auto inSpan = ct::tensor_span{in, ct::extents{128_ic}};
    auto outSpan = ct::tensor_span{out, ct::extents{128_ic}};
    auto inView = ct::partition_view{inSpan, ct::shape{8_ic}};
    auto outView = ct::partition_view{outSpan, ct::shape{8_ic}};
    int bx = ct::bid().x;
    // 表达式语句提示：将这个特定加载标记为带宽密集。
    ct::tile<float, ct::shape<8>> tile;
    [[ cutile::hint(0, latency=8) ]]
    tile = inView.load(bx);
    outView.store(tile, bx);
}
```

当同一构造上适用多个相同种类的提示时，架构特定提示会覆盖架构无关提示。


#### 2.4.11.2 Python – 装饰器参数与调用点关键字

Python 以两种方式暴露提示：

- 核函数级提示是 @ct.kernel(...) 装饰器的关键字参数。已编译的核函数对象还有 .replace_hints(**hints) 方法，返回带有覆盖提示的新核函数；新核函数有自己的 JIT 缓存，这使得 replace_hints 成为自动调优循环的自然构建块。
- 每次调用的提示是内存操作调用点上的关键字参数：ct.load / ct.store、TiledView.load / TiledView.store，以及 ct.gather / ct.scatter。

对于按架构的值，用 cuda.tile.ByTarget(*, default=..., sm_XXX=..., sm_YYY=...) 包装该值。架构键必须是形如 "sm_<major><minor>" 的字符串（例如 "sm_100" 或 "sm_120"）。普通（非 ByTarget）值适用于每个目标——它是 C++ 中 arch=0 的架构无关提示的 Python 等价物。下面的核函数是上文 C++ 示例的直接 Python 对应物：ByTarget 携带

核函数级提示，latency=8 关键字携带每次调用的提示，replace_hints 在不编辑源码的情况下产生重新调优的核函数。

**Python**

```cpp
@ct.kernel(num_ctas=ByTarget(sm_90=4, sm_100=8))
def optimization_hints(in_, out, TILE: ct.Constant[int]):
    bid = ct.bid(0)
    # 每次调用的提示：这个特定加载是带宽密集的。
    tile = ct.load(in_, index=(bid,), shape=(TILE,), latency=8)
    ct.store(out, index=(bid,), tile=tile)
# 自动调优：在不编辑源码的情况下产生带有覆盖提示的新核函数。
# 新核函数有自己的 JIT 缓存。
tuned_kernel = optimization_hints.replace_hints(num_ctas=8)
```


#### 2.4.11.3 提示种类

以下提示在两种语言之间共享。在每种提示内，C++ 名称和 Python 名称条目是同一底层提示的不同拼写；其余一切相同：提示适用的位置、其值、其含义。


#### 2.4.11.3.1 每个 cluster 的 CTA 数

- C++ 名称：num_cta_in_cga（核函数属性）。
- Python 名称：num_ctas（@ct.kernel 装饰器参数）。
- 允许的值：1、2、4、8、16。在 sm_80 上，仅 1 适用。
- 含义：启动核函数时，编译器每个协作组阵列（CGA）应优先选择的协作线程阵列（CTA）数量。


#### 2.4.11.3.2 占用率

- C++ 名称：occupancy（核函数属性）。
- Python 名称：occupancy（@ct.kernel 装饰器参数）。
- 允许的值：闭区间 [1, 32] 中的任意整数。
- 含义：每个流式多处理器（SM）上活动 CTA 的目标数量。编译器将该值视为建议，并会在代码生成期间尝试遵守它。


#### 2.4.11.3.3 内存访问延迟

- C++ 名称：latency（包含该调用的表达式语句上的属性）。
- Python 名称：latency（调用点上的关键字参数）。

- 适用于：tile 空间加载与存储（C++ 中为 ct::partition_view；Python 中为 Array.tiled_view 和 ct.load / ct.store）以及 gather/scatter（C++ 中为带指针 tile 的 ct::load / ct::store；Python 中为 ct.gather / ct.scatter）。
- 允许的值：闭区间 [1, 10] 中的任意整数，其中 1 表示轻度 DRAM 流量，10 表示重度流量。较大的值通常会使编译器调度更大的预取深度。


#### 2.4.11.3.4 允许 TMA

- C++ 名称：allow_tma（包含该调用的表达式语句上的属性）。
- Python 名称：allow_tma（调用点上的关键字参数）。
- 适用于：仅 tile 空间加载与存储（C++ 中为 ct::partition_view；Python 中为 Array.tiled_view 和 ct.load / ct.store）。gather 与 scatter 操作不接受此提示。
- 允许的值：true / false（C++）或 True / False（Python）。默认允许 TMA；将提示设为 false/False 指示编译器不要在支持它的硬件上把这个特定加载或存储下推到 TMA。


### 2.4.12 C++ 性能提示

本指南中的 C++ 核函数都使用同样少数几种注解和惯用法。本节解释它们做什么以及为什么重要。


#### 2.4.12.1 对内存中的数组使用 __restrict__ 指针

__restrict__ 关键字告诉编译器，通过某个指针访问的内存区域在该指针的生命周期内只会通过该指针访问。参见第 5.4.1.4 节。在 tile C++ 中，使用符合这些条件的内存中的数组，并用 __restrict__ 关键字标注指向它们的指针，对良好的内存操作性能至关重要。要理解原因，请考虑一个使用指针未标注 __restrict__ 的数组的逐元素拷贝：

**C++**

```cpp
__tile_global__ void tile_elementwise_copy(float* out, float const* in) {
    namespace ct = cuda::tiles;
    using f32x64 = ct::tile<float, ct::shape<64>>;
    using i32x64 = ct::tile<int, ct::shape<64>>;
    auto inPtrs = in + 64 * ct::bid().x + ct::iota<i32x64>();
    auto outPtrs = out + 64 * ct::bid().x + ct::iota<i32x64>();
    auto data = ct::load(inPtrs); // (1)
    ct::store(outPtrs, data); // (2)
}
```

在 CUDA Tile 程序中，编译器如何并行化 tile 操作通常可以忽略。不过，我们在此加以考虑，以理解为什么使用不重叠的数组能使编译器生成性能更好的代码。

考虑编译器将如何并行化加载和存储 tile 操作。如果输入和输出数组不重叠，加载可以并行化为一组独立的内存读操作。类似地，存储可以并行化为多个内存写操作，每个写操作仅依赖于它所写入的数据元素的加载操作。然而，如果输入和输出数组可能重叠，那么编译器必须确保整个 tile 的所有内存加载操作在发出任何内存存储操作之前都已完成，以保证正确的程序语义。否则，存储操作可能在某个元素被加载读取之前就执行并覆盖它，导致不正确的程序执行。这限制了编译器交错读写的能力，因为所有读取必须在任何写入发出之前完成。简言之，当编译器无法保证数组不重叠时，它必须生成更保守的代码。这就是为什么使用不重叠的数组，并用指针上的 __restrict__ 关键字告知编译器这一点，有助于获得最佳性能。当内存区域可被另一个指针访问时，仍用 __restrict__ 标注指针会导致未定义行为。


#### 2.4.12.2 将数组指针标记为 16 字节对齐

用 ct::assume_aligned 将指向数组的指针标记为 16 字节对齐：

```cpp
__tile_global__ void foo(float* __restrict__ in) {
    namespace ct = cuda::tiles;
    using namespace ct::literals;
    in = ct::assume_aligned(in, 16_ic);
    ct::tensor_span t{in, ct::extents{256_ic, 256_ic}};
    ct::partition_view{t, ct::shape{4_ic, 4_ic}};
    // ...
}
```

这一对齐保证是 ct::partition_view 使用张量内存加速器（TMA）所必需的。使用此技术时，你必须在运行时提供 16 字节对齐的指针，否则行为未定义。由 cudaMalloc 等 CUDA 内存分配器返回的指针保证至少是 16 字节对齐的。


#### 2.4.12.3 优先使用 ct::partition_view 进行内存访问

对于结构化内存访问，优先使用 ct::partition_view，而不是 gather 与 scatter 形式的 ct::load 和 ct::store。基于视图的形式可以在受支持的硬件上下推到张量内存加速器（TMA），这比逐元素 gather 快得多。有关 gather/scatter 的上下文，参见「Gather 与 Scatter」。


#### 2.4.12.4 对有界循环使用 ct::irange

当在固定范围上迭代时，使用 ct::irange 而不是普通 for 循环。结构化形式让编译器能够应用流水线和向量化等优化，这些优化在循环边界和步长是不透明整数表达式时不可用（参见「控制流」）：

```cpp
for (auto idx : ct::irange(lowerBound, upperBound, step)) {
    // ...
}
```

## 2.5 异步执行


### 2.5.1 什么是异步并发执行？

CUDA 允许并发（或称重叠）执行多项任务，具体包括：

- 主机上的计算
- 设备上的计算
- 从主机到设备的内存传输
- 从设备到主机的内存传输
- 某个设备内存内部的内存传输
- 设备之间的内存传输

并发性通过异步接口来表达，其中分发（dispatch）用的函数调用或核函数启动会立即返回。异步调用通常在被分发的操作完成之前就返回，甚至可能在异步操作开始之前就已返回。此时应用程序可以与原先被分发的操作同时执行其他任务。当需要最初分发操作的最终结果时，应用程序必须执行某种形式的同步，以确保相关操作已经完成。并发执行模式的一个典型例子是把主机与设备之间的内存传输与计算相互重叠，从而减少或消除它们的开销。

![Figure 20](figures/fig-20.png)

**图 20：** 使用 CUDA 流的异步并发执行 一般而言，异步接口通常提供三种主要方式来与被分发的操作同步

- 阻塞方式：应用程序调用一个会阻塞的函数，即等待该操作完成
- 非阻塞方式（也称轮询方式）：应用程序调用一个立即返回的函数，该函数提供该操作状态的信息

- 回调方式：当操作完成时执行一个预先注册的函数。

虽然编程接口是异步的，但实际并发执行各种操作的能力取决于 CUDA 的版本以及所用硬件的计算能力——这些细节将留待本指南后面的章节说明（参见「计算能力」）。在「同步 CPU 与 GPU」中引入了 CUDA 运行时函数 cudaDeviceSynchronize()，它是一个阻塞调用，会等待所有先前发出的工作完成。需要 cudaDeviceSynchronize() 调用的原因在于核函数启动是异步的，会立即返回。CUDA 为同步的阻塞方式和非阻塞方式都提供了 API，并且还支持使用主机侧的回调函数。CUDA 中用于异步执行的核心 API 组件是 CUDA Streams 和 CUDA Events。在本节余下的部分，我们将说明如何利用这些元素在 CUDA 中表达异步执行。一个相关主题是 CUDA Graphs，它允许预先定义一个由异步操作构成的图，随后可以以极小的开销重复执行。我们在第 2.4.9.2 节「使用流捕获引入 CUDA Graphs」中以非常入门的方式介绍了 CUDA Graphs，第 4.1 节「CUDA Graphs」则提供了更全面的讨论。


### 2.5.2 CUDA Streams

在最基础的层面上，CUDA 流是一种抽象，它允许程序员表达一系列操作。流的工作方式类似一个工作队列，程序可以把诸如内存拷贝或核函数启动之类的操作加入其中，按顺序执行。位于某个给定流队列前端的操作会被执行，然后出队，从而让队列中的下一个操作来到前端并被考虑执行。流中操作的执行顺序是串行的，操作按其入队到该流的顺序执行。应用程序可以同时使用多个流。在这种情况下，运行时会根据 GPU 资源的状态，从有可用工作的流中选择一个任务来执行。流可以被赋予优先级，该优先级是给运行时的一个提示，用于影响调度，但并不保证特定的执行顺序。在流中运行的 API 函数调用和核函数启动相对于主机线程是异步的。应用程序可以等待某个流没有待处理任务来实现与之同步，也可以在设备层面进行同步。CUDA 有一个默认流，没有指定特定流的操作和核函数启动都会排队进入这个默认流。未指定流的代码示例隐式使用的是这个默认流。默认流具有一些特定的语义，将在「阻塞流与非阻塞流以及默认流」小节中讨论。


#### 2.5.2.1 创建和销毁 CUDA 流

可以使用 cudaStreamCreate() 函数创建 CUDA 流。该函数调用会初始化流句柄，后续的函数调用可以用它来标识该流。

```cpp
cudaStream_t stream; // 流句柄
cudaStreamCreate(&stream); // 创建一个新流
// 基于流的操作 ...
cudaStreamDestroy(stream); // 销毁该流
```

如果应用程序在调用 cudaStreamDestroy() 时设备仍在流 stream 中执行工作，那么该流会先完成流中的全部工作，然后才被销毁。


#### 2.5.2.2 在 CUDA 流中启动核函数

用于启动核函数的三尖括号语法同样可以用来把核函数启动到特定流中。流作为核函数启动的一个额外参数指定。在下面的例子中，名为 kernel 的核函数被启动到句柄为 stream 的流中，该流的类型为 cudaStream_t，并假定此前已创建：

```cpp
kernel<<<grid, block, shared_mem_size, stream>>>(...);
```

核函数启动是异步的，函数调用会立即返回。假定核函数启动成功，那么该核函数将在流 stream 中执行，而在核函数执行期间，应用程序可以自由地在 CPU 上或 GPU 的其他流中执行其他任务。


#### 2.5.2.3 在 CUDA 流中启动内存传输

要把内存传输启动到某个流中，可以使用 cudaMemcpyAsync() 函数。该函数与 cudaMemcpy() 函数类似，但多了一个参数，用于指定内存传输所使用的流。下面代码块中的函数调用把 src 所指主机内存中的 size 字节拷贝到 dst 所指的设备内存中，传输在流 stream 中进行。

```cpp
// 在流 `stream` 中把 `src` 的 `size` 字节拷贝到 `dst`
cudaMemcpyAsync(dst, src, size, cudaMemcpyHostToDevice, stream);
```

与其他异步函数调用一样，该函数调用会立即返回，而 cudaMemcpy() 函数则会阻塞直到内存传输完成。为了安全地访问传输结果，应用程序必须通过某种形式的同步来确定该操作已经完成。其他 CUDA 内存传输函数（例如 cudaMemcpy2D()）也有异步版本。

**注意**
为了让涉及 CPU 内存的内存拷贝能够异步执行，主机

缓冲区必须被固定并页锁定。如果使用未固定且未页锁定的主机内存，cudaMemcpyAsync() 仍能正确工作，但它会退化为同步行为，无法与其他工作重叠。这会削弱使用异步

内存传输所带来的性能收益。建议程序使用 cudaMallocHost() 来分配缓冲区，用于向 GPU 发送数据或从 GPU 接收数据。


#### 2.5.2.4 流同步

与流同步最简单的办法是等待该流没有待处理任务。这可以通过两种方式完成：使用 cudaStreamSynchronize() 函数或 cudaStreamQuery() 函数。cudaStreamSynchronize() 函数会阻塞，直到流中的所有工作完成。

```cpp
// 等待该流没有待处理任务
cudaStreamSynchronize(stream);
```

```cpp
// 此时该流已经完成
// 我们可以安全地访问流操作的结果
```

如果我们不想阻塞，只需要快速检查一下流是否为空，可以使用 cudaStreamQuery() 函数。

```cpp
// 快速查看流的状态
// 流为空时返回 cudaSuccess
// 流不为空时返回 cudaErrorNotReady
cudaError_t status = cudaStreamQuery(stream);
switch (status) {
    case cudaSuccess:
        // 流为空
        std::cout << "The stream is empty" << std::endl;
        break;
    case cudaErrorNotReady:
        // 流不为空
        std::cout << "The stream is not empty" << std::endl;
        break;
    default:
        // 发生了错误 —— 我们应当处理它
        break;
};
```


### 2.5.3 CUDA 事件

CUDA 事件是一种向 CUDA 流中插入标记的机制。它们本质上类似示踪粒子，可用来跟踪流中任务的进展。设想向一个流中启动两个核函数。如果没有这类跟踪事件，我们只能判断流是空还是非空。如果第三个操作（无论是在 CPU 上还是在另一个流中）依赖于第一个核函数的输出，那么在知道流已变空之前，我们无法安全地启动该操作。而当流变空时，两个核函数都已完成。使用 CUDA 事件可以做得更好。只要在第一个核函数之后、第二个核函数之前把一个事件入队到流中，就可以让 CPU 线程或另一个流等待该事件来到流的前端。这样，我们就能在确信第一个核函数已经完成、而第二个核函数尚未开始的情况下，安全地启动依赖于它的操作。以这种方式使用 CUDA 事件可以在操作与流之间构建出一张依赖关系图。这一图示的类比直接对应于后文对 CUDA graphs 的讨论。CUDA 事件还保存时间信息，可用于对核函数启动和内存传输进行计时。


#### 2.5.3.1 创建和销毁 CUDA 事件

可以使用 cudaEventCreate() 和 cudaEventDestroy() 函数创建和销毁 CUDA 事件。

```cpp
cudaEvent_t event;
// 创建该事件
```

```cpp
cudaEventCreate(&event);
// 进行一些涉及该事件的工作
// 工作完成且不再需要该事件之后
// 我们就可以销毁该事件
cudaEventDestroy(event);
```

当事件不再需要时，由应用程序负责销毁它们。


#### 2.5.3.2 将事件插入 CUDA 流

可以使用 cudaEventRecord() 函数将 CUDA 事件插入到流中。

```cpp
cudaEvent_t event;
cudaStream_t stream;
// 创建该事件
cudaEventCreate(&event);
// 将该事件插入流中
cudaEventRecord(event, stream);
```


#### 2.5.3.3 为 CUDA 流中的操作计时

CUDA 事件可用于为各种流操作（包括核函数）的执行计时。当一个事件到达流的前端时，它会记录一个时间戳。通过用两个事件把流中的一个核函数夹在中间，可以准确测得核函数执行的持续时间，如下面的代码片段所示：

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
cudaEvent_t start;
cudaEvent_t stop;
// 创建事件
cudaEventCreate(&start);
cudaEventCreate(&stop);
 // 记录开始事件
cudaEventRecord(start, stream);
// 启动核函数
kernel<<<grid, block, 0, stream>>>(...);
// 记录结束事件
cudaEventRecord(stop, stream);
// 等待流完成
// 两个事件都将已被触发
cudaStreamSynchronize(stream);
```

```cpp
// 获取计时结果
float elapsedTime;
cudaEventElapsedTime(&elapsedTime, start, stop);
std::cout << "Kernel execution time: " << elapsedTime << " ms" << std::endl;
// 清理
cudaEventDestroy(start);
cudaEventDestroy(stop);
cudaStreamDestroy(stream);
```


#### 2.5.3.4 检查 CUDA 事件的状态

与检查流的状态一样，我们可以以阻塞或非阻塞的方式检查事件的状态。cudaEventSynchronize() 函数会阻塞直到事件完成。在下面的代码片段中，我们向一个流中启动一个核函数，随后是一个事件，然后是第二个核函数。我们可以使用 cudaEventSynchronize() 函数等待第一个核函数之后的事件完成，并原则上立即启动依赖于它的任务，甚至可能在 kernel2 结束之前就启动。

```cpp
cudaEvent_t event;
cudaStream_t stream;
// 创建流
cudaStreamCreate(&stream);
// 创建事件
cudaEventCreate(&event);
// 向流中启动一个核函数
kernel<<<grid, block, 0, stream>>>(...);
// 记录事件
cudaEventRecord(event, stream);
// 向流中启动一个核函数
kernel2<<<grid, block, 0, stream>>>(...);
// 等待事件完成
// 核函数 1 保证已经完成
// 我们可以启动依赖于它的任务。
cudaEventSynchronize(event);
dependentCPUtask();
// 等待流变空
// 核函数 2 保证已经完成
cudaStreamSynchronize(stream);
// 销毁事件
cudaEventDestroy(event);
```

```cpp
// 销毁流
cudaStreamDestroy(stream);
```

可以使用 cudaEventQuery() 函数以非阻塞方式检查 CUDA 事件是否完成。在下面的例子中，我们向一个流中启动 2 个核函数。第一个核函数 kernel1 生成一些我们希望拷贝到主机的数据，不过我们还有一些 CPU 侧的工作要做。在下面的代码中，我们把 kernel1、一个事件（event）以及 kernel2 依次入队到流 stream1 中。随后我们进入一个 CPU 工作循环，但偶尔会查看一下该事件是否已完成，这意味着 kernel1 已经结束。如果确实如此，我们就把一次设备到主机的拷贝启动到流 stream2 中。这种做法使 CPU 工作能够与 GPU 核函数执行以及设备到主机的拷贝相互重叠。

```cpp
cudaEvent_t event;
cudaStream_t stream1;
cudaStream_t stream2;
size_t size = LARGE_NUMBER;
float* d_data;
float* h_data;
// 创建一些数据
cudaMalloc(&d_data, size);
cudaMallocHost(&h_data, size);
// 创建流
cudaStreamCreate(&stream1); // 处理流
cudaStreamCreate(&stream2); // 拷贝流
bool copyStarted = false;
// 创建事件
cudaEventCreate(&event);
// 将 kernel1 启动到流中
kernel1<<<grid, block, 0, stream1>>>(d_data, size);
// 在 kernel1 之后入队一个事件
cudaEventRecord(event, stream1);
// 将 kernel2 启动到流中
kernel2<<<grid, block, 0, stream1>>>();
// 在核函数运行期间做一些 CPU 上的工作
// 但要检查 kernel1 是否已经完成，因为那样我们就可以开始
// 在 stream2 中进行设备到主机的拷贝
while ( not allCPUWorkDone() || not copyStarted ) {
    doNextChunkOfCPUWork();
    // 查看核函数 1 是否已经完成
    // 如果已完成，就在 stream2 中入队一次非阻塞拷贝
    if ( not copyStarted ) {
        if( cudaEventQuery(event) == cudaSuccess ) {
            cudaMemcpyAsync(h_data, d_data, size, cudaMemcpyDeviceToHost,
```

,→stream2);

```cpp
            copyStarted = true;
        }
    }
}
// 等待两个流都完成
cudaStreamSynchronize(stream1);
cudaStreamSynchronize(stream2);
// 销毁事件
cudaEventDestroy(event);
// 销毁流并释放数据
cudaStreamDestroy(stream1);
cudaStreamDestroy(stream2);
cudaFree(d_data);
free(h_data);
```


### 2.5.4 来自流的回调函数

CUDA 提供了一种在流内部从主机启动函数的机制。目前有两个可用于此目的的函数：cudaLaunchHostFunc() 和 cudaAddCallback()。不过 cudaAddCallback() 已被列入弃用计划，因此应用程序应使用 cudaLaunchHostFunc()。使用 cudaLaunchHostFunc()　cudaLaunchHostFunc() 函数的签名如下：

```cpp
cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*func)(void *),
```

,→void *data); 其中

- stream：要将回调函数启动到的流。
- func：要启动的回调函数。
- data：指向要传递给回调函数的数据的指针。

该主机函数本身是一个简单的 C 函数，其签名如下：

```cpp
void hostFunction(void *data);
```

其中 data 参数指向一个用户定义的数据结构，函数可以对其进行解释。使用这类回调函数时有一些注意事项需要记住。特别地，该主机函数不得调用任何 CUDA API。为了配合统一内存的使用，CUDA 提供以下执行保证：

- 在函数执行期间，该流被视为处于空闲状态。因此，例如，该函数始终可以使用挂接到其入队所在流上的内存。
- 函数开始执行的效果与同步一个紧接在该函数之前记录于同一流中的事件相同。因此，它会同步在该函数之前已经“汇合”（joined）的流。

- 向任意流添加设备工作，在所有先前的主机函数和流回调都执行完毕之前，并不会使该流变为活动状态。因此，例如，即便已经向另一个流添加了工作，只要该工作通过事件被排在函数调用之后，函数仍可使用全局挂接内存。
- 除上述情形外，函数完成不会使流变为活动状态。如果该函数之后没有设备工作，该流将保持空闲；在连续的多个主机函数或流回调之间没有设备工作时，该流也会一直保持空闲。因此，例如，可以通过在流的末尾由主机函数发出信号来完成流同步。


#### 2.5.4.1 使用 cudaStreamAddCallback()

**注意**

cudaStreamAddCallback() 函数已被列入弃用和移除的计划，这里讨论它

只是为了完整性，并且因为它可能仍出现在现有代码中。应用程序应使用或改用 cudaLaunchHostFunc()。cudaStreamAddCallback() 函数的签名如下：

```cpp
cudaError_t cudaStreamAddCallback(cudaStream_t stream, cudaStreamCallback_t
```

,→callback, void* userData, unsigned int flags); 其中

- stream：要将回调函数启动到的流。
- callback：要启动的回调函数。
- userData：指向要传递给回调函数的数据的指针。
- flags：目前，为保持未来兼容性，该参数必须为 0。

该回调函数的签名与使用 cudaLaunchHostFunc() 函数时略有不同。在这种情况下，回调函数是一个 C 函数，其签名如下：

```cpp
void callbackFunction(cudaStream_t stream, cudaError_t status, void
```

,→*userData); 此时该函数还会接收到

- stream：启动该回调函数所来自的流句柄。
- status：触发该回调的流操作的状态。
- userData：传递给回调函数的数据的指针。

特别地，status 参数将包含该流当前的错误状态，该状态可能是由之前的操作设置的。与使用 cudaLaunchHostFunc() 函数的情形类似，在主机函数完成之前，该流不会变为活动状态、也不会推进到后续任务，并且回调函数内部不得调用任何 CUDA 函数。


#### 2.5.4.2 异步错误处理

在 CUDA 流中，错误可能源自流中的任意操作，包括核函数启动和内存传输。这些错误在运行时可能不会回传给用户，直到该流被同步，例如通过等待某个事件或调用 cudaStreamSynchronize()。有两种方式可以获知流中可能发生的错误。

- 使用函数 cudaGetLastError()——该函数返回并清除当前上下文中任何流里遇到的最后一个错误。如果两次调用之间没有发生其他错误，紧接着第二次调用 cudaGetLastError() 将返回 cudaSuccess。
- 使用函数 cudaPeekAtLastError()——该函数返回当前上下文中的最后一个错误，但不会清除它。

这两个函数都返回类型为 cudaError_t 的错误值。可以通过 cudaGetErrorName() 和 cudaGetErrorString() 函数生成错误的可打印名称。下面给出了使用这些函数的示例：

代码清单 1：使用 cudaGetLastError() 和 cudaPeekAtLastError() 的示例

```cpp
// 一些工作在流中执行。
cudaStreamSynchronize(stream);
// 查看最后一个错误但不清除它
cudaError_t err = cudaPeekAtLastError();
if (err != cudaSuccess) {
    printf("Error with name: %s\n", cudaGetErrorName(err));
    printf("Error description: %s\n", cudaGetErrorString(err));
}
// 查看最后一个错误并清除它
cudaError_t err2 = cudaGetLastError();
if (err2 != cudaSuccess) {
    printf("Error with name: %s\n", cudaGetErrorName(err2));
    printf("Error description: %s\n", cudaGetErrorString(err2));
}
if (err2 != err) {
    printf("As expected, cudaPeekAtLastError() did not clear the error\n");
}
// 再次检查
cudaError_t err3 = cudaGetLastError();
if (err3 == cudaSuccess) {
    printf("As expected, cudaGetLastError() cleared the error\n");
}
```

**提示**

当在同步时出现错误时，尤其在包含许多操作的流中，往往很难精确定位错误究竟发生在流中的何处。要调试这种情况，一个有用的技巧是设置环境变量 CUDA_LAUNCH_BLOCKING=1，然后

再运行应用程序。该环境变量的作用是在每一次核函数启动之后都进行同步。这有助于追踪是哪个核函数或传输导致了错误。同步的代价可能很高；设置该环境变量后，应用程序的运行速度可能会显著下降。


### 2.5.5 CUDA 流顺序

既然我们已经讨论了流、事件和回调函数的基本机制，接下来就很重要的一点是考虑流中异步操作的顺序语义。这些语义旨在让应用程序程序员能够以安全的方式思考流中操作的顺序。在某些特殊情形下，为了性能优化的目的，这些语义可能会被放宽，例如程序化依赖核函数启动的情形，它通过使用特殊属性和核函数启动机制允许两个核函数相互重叠；又如使用异步批量内存拷贝函数对内存传输进行批处理的情形，此时运行时可以并发执行互不重叠的批量拷贝。最重要的是，CUDA 流就是所谓的按序流（in-order stream）。这意味着流中操作的执行顺序与这些操作的入队顺序相同。流中的一个操作不能越过其他操作。内存操作（例如拷贝）由运行时跟踪，并且总是在下一个操作之前完成，以便依赖核函数能够安全地访问正在传输的数据。

2.5.6. 阻塞流与非阻塞流以及默认

流 在 CUDA 中有两种类型的流：阻塞流和非阻塞流。这个名字可能有些误导，因为阻塞与非阻塞的语义仅指这些流如何与默认流同步。默认情况下，用 cudaStreamCreate() 创建的流是阻塞流。要创建非阻塞流，必须使用 cudaStreamCreateWithFlags() 函数并指定 cudaStreamNonBlocking 标志：

```cpp
cudaStream_t stream;
cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
```

而非阻塞流可以照常使用 cudaStreamDestroy() 销毁。


#### 2.5.6.1 传统默认流

阻塞流与非阻塞流之间的关键区别在于它们如何与默认流同步。CUDA 提供了一个传统默认流（也称为 NULL 流，或 stream ID 为 0 的流），在核函数启动或阻塞式 cudaMemcpy() 调用中未指定流时使用。这个由所有主机线程共享的默认流是一个阻塞流。当一个操作被启动到该默认流中时，它会与其他所有阻塞流同步，换句话说，它会等待其他所有阻塞流完成之后才能执行。

```cpp
cudaStream_t stream1, stream2;
cudaStreamCreate(&stream1);
cudaStreamCreate(&stream2);
kernel1<<<grid, block, 0, stream1>>>(...);
kernel2<<<grid, block>>>(...);
kernel3<<<grid, block, 0, stream2>>>(...);
cudaDeviceSynchronize();
```

默认流的行为意味着在上面的代码片段中，kernel2 会等待 kernel1 完成，kernel3 会等待 kernel2 完成，尽管原则上这三个核函数本可以并发执行。通过创建非阻塞流，我们可以避免这种同步行为。

在下面的代码片段中，我们创建两个非阻塞流。默认流将不再与这些流同步，原则上三个核函数都可以并发执行。因此我们不能假定核函数之间有任何执行顺序，而应执行显式同步（例如使用略显粗重的 cudaDeviceSynchronize() 调用），以确保核函数已经完成。

```cpp
cudaStream_t stream1, stream2;
cudaStreamCreateWithFlags(&stream1, cudaStreamNonBlocking);
cudaStreamCreateWithFlags(&stream2, cudaStreamNonBlocking);
kernel1<<<grid, block, 0, stream1>>>(...);
kernel2<<<grid, block>>>(...);
kernel3<<<grid, block, 0, stream2>>>(...);
cudaDeviceSynchronize();
```


#### 2.5.6.2 每线程默认流

从 CUDA-7 开始，CUDA 允许每个主机线程拥有自己独立的默认流，而不是共享的传统默认流。要启用这一行为，必须使用 nvcc 编译器选项 --default-stream per-thread，或者定义 CUDA_API_PER_THREAD_DEFAULT_STREAM 预处理器宏。启用该行为后，每个主机线程都有自己的独立默认流，它不会像传统默认流那样与其他流同步。在这种情况下，传统默认流的示例将表现出与非阻塞流示例相同的同步行为。


### 2.5.7 显式同步

有多种方式可以显式地将流彼此同步。cudaDeviceSynchronize() 会等待所有主机线程的所有流中的所有先前命令完成。cudaStreamSynchronize() 以一个流作为参数，等待该流中的所有先前命令完成。它可以用于让主机与特定流同步，同时允许其他流继续在设备上执行。cudaStreamWaitEvent() 以一个流和一个事件作为参数（有关事件的说明参见「CUDA 事件」），并使在调用 cudaStreamWaitEvent() 之后添加到给定流中的所有命令推迟执行，直到给定事件完成为止。cudaStreamQuery() 为应用程序提供了一种途径，用以获知流中的所有先前命令是否已经完成。


### 2.5.8 隐式同步

如果在这两个来自不同流的操作之间提交了任何针对 NULL 流的 CUDA 操作，那么它们就不能并发运行，除非这些流是非阻塞流（用 cudaStreamNonBlocking 标志创建的）。应用程序应遵循以下指导原则，以提高核函数并发执行的可能性：

- 所有相互独立的操作都应在依赖操作之前发出，
- 任何形式的同步都应尽可能推迟。


### 2.5.9 其他与进阶主题


#### 2.5.9.1 流优先级

如前所述，开发者可以为 CUDA 流分配优先级。具有优先级的流必须使用 cudaStreamCreateWithPriority() 函数创建。该函数接受两个参数：流句柄和优先级级别。一般的规则是数值越小优先级越高。给定设备和上下文所支持的优先级范围可以使用 cudaDeviceGetStreamPriorityRange() 函数查询。流的默认优先级为 0。

```cpp
int minPriority, maxPriority;
// 查询设备的优先级范围
cudaDeviceGetStreamPriorityRange(&minPriority, &maxPriority);
// 创建两个具有不同优先级的流
// cudaStreamDefault 表示该流应以默认标志创建
// 换句话说，相对于传统
```

,→默认流

```cpp
// 也可以在这里使用选项 `cudaStreamNonBlocking` 来创建非-
```

,→阻塞流

```cpp
cudaStream_t stream1, stream2;
cudaStreamCreateWithPriority(&stream1, cudaStreamDefault, minPriority); //
```

,→最低优先级

```cpp
cudaStreamCreateWithPriority(&stream2, cudaStreamDefault, maxPriority); //
```

,→最高优先级 我们应当注意，流优先级只是给运行时的一个提示，通常主要适用于核函数启动，对内存传输可能不予理会。流优先级不会抢占已经在执行的工作，也不保证任何特定的执行顺序。


#### 2.5.9.2 使用流捕获引入 CUDA Graphs

CUDA 流允许程序按顺序指定一系列操作、核函数或内存拷贝。通过使用多个流以及借助 cudaStreamWaitEvent 建立跨流依赖关系，应用程序可以指定一个完整的操作有向无环图（DAG）。某些应用可能有一段操作序列或操作 DAG，需要在执行过程中反复运行。针对这种情况，CUDA 提供了一项称为 CUDA graphs 的特性。本节介绍 CUDA graphs 以及一种创建它们的方法，称为流捕获。关于 CUDA graphs 的更详细讨论见「CUDA Graphs」一节。捕获或创建一个图有助于降低从主机线程反复调用同一串 API 调用所带来的延迟和 CPU 开销。取而代之的做法是，只调用一次用于指定图中操作的 API，然后多次执行所生成的图。CUDA Graphs 的工作方式如下：

i) 图由应用程序捕获。该步骤在第一次执行该图时完成一次。图也可以使用 CUDA graph API 手动构建。

ii) 图被实例化。该步骤在图被捕获之后执行一次。该步骤可以

设置执行该图所需的各种运行时结构，以便尽可能快地启动

其各个组成部分。

iii) 在其余步骤中，预实例化的图按需要执行任意多次。由于

执行图中操作所需的全部运行时结构都已就位，图执行时的 CPU

开销被降到最低。

代码清单 2：使用 CUDA Graphs 捕获、实例化并执行

简单线性图的各个阶段（摘自 CUDA Developer Technical Blog，A. Gray，2019）

```cpp
#define N 500000 // 经调优，使核函数耗时数微秒
// 一个非常轻量的核函数
__global__ void shortKernel(float * out_d, float * in_d){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<N) out_d[idx]=1.23*in_d[idx];
}
bool graphCreated=false;
cudaGraph_t graph;
cudaGraphExec_t instance;
// 该图将被执行 NSTEP 次
for(int istep=0; istep<NSTEP; istep++){
    if(!graphCreated){
        // 捕获该图
        cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
        // 启动 NKERNEL 个核函数
        for(int ikrnl=0; ikrnl<NKERNEL; ikrnl++){
            shortKernel<<<blocks, threads, 0, stream>>>(out_d, in_d);
        }
        // 结束捕获
        cudaStreamEndCapture(stream, &graph);
        // 实例化该图
        cudaGraphInstantiate(&instance, graph, NULL, NULL, 0);
        graphCreated=true;
    }
    // 启动该图
    cudaGraphLaunch(instance, stream);
    // 同步该流
    cudaStreamSynchronize(stream);
}
```

关于 CUDA graph 的更多细节，请参见「CUDA Graphs」。


### 2.5.10 异步执行小结

本节的关键要点是：

- 异步 API 让我们能够表达任务的并发执行，提供了表达各种操作相互重叠的方式。实际达到的并发程度取决于可用的硬件资源和计算能力。
- CUDA 中用于异步执行的关键抽象是流、事件和回调函2.5. 异步执行 119

数。

- 可以在事件、流和设备三个层面进行同步
- 默认流是一个阻塞流，它会与其他所有阻塞流同步，但不会与非阻塞流同步
- 可以通过 --default-stream per-thread 编译器选项或 CUDA_API_PER_THREAD_DEFAULT_STREAM 预处理器宏使用每线程默认流，从而避免默认流的行为。
- 流可以用不同的优先级创建，这些优先级是给运行时的提示，对内存传输可能不予理会。
- CUDA 提供了若干 API 函数来减少或重叠核函数启动与内存传输的开销，例如 CUDA Graphs、Batched Memory Transfers 和 Programmatic Dependent Kernel Launch。

## 2.6 统一内存与系统内存

异构系统具有多个可存储数据的物理内存。主机 CPU 有附属的 DRAM，系统中的每个 GPU 也有自己附属的 DRAM。当数据驻留在访问它的处理器的内存中时，性能最佳。CUDA 提供 API 来显式管理内存放置，但这可能很冗长并复杂化软件设计。CUDA 提供旨在简化不同物理内存之间数据分配、放置与迁移的特性和能力。本章的目的是介绍并解释这些特性，以及它们对应用程序开发者在功能和性能方面意味着什么。统一内存有若干不同表现形式，取决于所用的 OS、驱动程序版本和 GPU。本章将说明如何确定适用哪种统一内存范式，以及统一内存的特性在每种范式中如何表现。后面关于统一内存的章节会更详细地解释统一内存。本章将定义并解释以下概念：

- 统一虚拟地址空间 - CPU 内存以及每个 GPU 的内存在单个虚拟地址空间内各有一个不同的范围
- 统一内存 - 一项 CUDA 特性，使管理内存能够在 CPU 与 GPU 之间自动迁移
- 有限统一内存 - 带有某些限制的统一内存范式
- 完整统一内存 - 对统一内存特性的完整支持
- 带硬件一致性的完整统一内存 - 使用硬件能力对统一内存的完整支持
- 统一内存提示 - 用于引导特定分配的统一内存行为的 API
- 页锁定主机内存 - 不可分页的系统内存，对某些 CUDA 操作是必需的
- 映射内存 - 一种（不同于统一内存的）机制，用于从核函数直接访问主机内存

此外，此处还引入讨论统一内存与系统内存时使用的下列术语：

- 异构管理内存（HMM）- Linux 内核的一项特性，为完整统一内存提供软件一致性

- 地址转换服务（ATS）- 一项硬件特性，在 GPU 通过 NVLink Chip-to-Chip（C2C）互连连接到 CPU 时可用，为完整统一内存提供硬件一致性


### 2.6.1 统一虚拟地址空间

在单个 OS 进程内，系统中所有主机内存以及所有 GPU 上的全局内存使用单一虚拟地址空间。无论分配是用 CUDA API（例如 cudaMalloc、cudaMallocHost）还是用系统分配 API（例如 new、malloc、mmap）进行的，主机和所有设备上的所有内存分配都位于该虚拟地址空间中。CPU 和每个 GPU 在统一虚拟地址空间内各有一个唯一范围。这意味着：

- 任何内存的位置（即它位于 CPU 还是某个 GPU 的内存中）都可以用 cudaPointerGetAttributes() 从指针的值确定
- cudaMemcpy*() 的 cudaMemcpyKind 参数可以设为 cudaMemcpyDefault，以根据指针自动确定拷贝类型


### 2.6.2 统一内存

统一内存是一项 CUDA 内存特性，允许称为管理内存的内存分配从运行在 CPU 或 GPU 上的代码访问。统一内存已在 CUDA 的 C++ 入门中展示过。统一内存在 CUDA 支持的所有系统上都可用。在某些系统上，管理内存必须显式分配。可以在 CUDA 中以几种不同方式显式分配管理内存：

- CUDA API cudaMallocManaged
- 使用 allocType 设为 cudaMemAllocationTypeManaged 创建的池，通过 CUDA API cudaMallocFromPoolAsync
- 带有 __managed__ 说明符的全局变量（参见「内存空间说明符」）

在具有 HMM 或 ATS 的系统上，无论如何分配，所有系统内存都隐式是管理内存。不需要特殊分配。


#### 2.6.2.1 统一内存范式

统一内存的特性和行为因操作系统、Linux 上的内核版本、GPU 硬件以及 GPU-CPU 互连而异。可用的统一内存形式可以通过使用 cudaDeviceGetAttribute 查询若干属性来确定：

- cudaDevAttrConcurrentManagedAccess - 1 表示完整统一内存支持，0 表示有限支持
- cudaDevAttrPageableMemoryAccess - 1 表示所有系统内存都是完全支持的统一内存，0 表示只有显式分配为管理内存的内存才是完全支持的统一内存
- cudaDevAttrPageableMemoryAccessUsesHostPageTables - 指示 CPU/GPU 一致性的机制：1 为硬件，0 为软件。

图 21 直观说明了如何确定统一内存范式，其后是实现相同逻辑的代码示例。

统一内存操作有四种范式：

- 对显式管理内存分配的完整支持
- 对所有分配的完整支持，采用软件一致性
- 对所有分配的完整支持，采用硬件一致性
- 有限统一内存支持

当完整支持可用时，它可能要求显式分配，或者所有系统内存可能隐式是统一内存。当所有内存隐式统一时，一致性机制可以是软件或硬件。Windows 和某些 Tegra 设备对统一内存有有限支持。

![Figure 21](figures/fig-21.png)

**图 21：** 所有当前 GPU 都使用统一虚拟地址空间并提供统一内存。当 cudaDevAttrConcurrentManagedAccess 为 1 时，完整统一内存支持可用，否则仅有有限支持可用。当完整支持可用时，若 cudaDevAttrPageableMemoryAccess 也为 1，则所有系统内存都是统一内存。否则，只有用 CUDA API（例如 cudaMallocManaged）分配的内存才是统一内存。当所有系统内存统一时，cudaDevAttrPageableMemoryAccessUsesHostPageTables 指示一致性由硬件（值为 1）还是软件（值为 0）提供。表 3 以表格形式展示与图 21 相同的信息，并链接到本章相关各节以及本指南后面章节中更完整的文档。

**表 3：** 统一内存范式概览

| 统一内存范式 | 设备属性 | 完整文档 |
| --- | --- | --- |
| 有限统一内存支持 | 为 0 | Windows、WSL 和 Tegra 上的统一内存；CUDA for Tegra；内存管理；Tegra 上的统一内存 |
| 对显式管理内存分配的完整支持 | 为 0 且 cudaDevAttrConcurrentManagedAccess 为 1 | 仅支持 CUDA 管理内存的设备上的统一内存 |
| 对所有分配的完整支持，采用软件一致性 | 为 0 且 cudaDevAttrPageableMemoryAccess 为 1 且 cudaDevAttrConcurrentManagedAccess 为 1 | 完整支持 CUDA 统一内存的设备上的统一内存 |
| 对所有分配的完整支持，采用硬件一致性 | 为 1 且 cudaDevAttrPageableMemoryAccess 为 1 且 cudaDevAttrConcurrentManagedAccess 为 1 | 完整支持 CUDA 统一内存的设备上的统一内存 |


#### 2.6.2.1.1 统一内存范式：代码示例

| 下面的代码示例演示查询设备属性并确定统一 |  |
| --- | --- |
| 内存范式，遵循图 21 的逻辑，针对系统中的每个 GPU。 |  |
| voidqueryDevices() |  |
| { |  |
|  | intnumDevices=0; |
|  | cudaGetDeviceCount(&numDevices); |
|  | for(inti=0; |
|  | { |
|  |  |

```cpp
cudaInitDevice(0, 0, 0);
int deviceId = i;
int concurrentManagedAccess = -1;
cudaDeviceGetAttribute (&concurrentManagedAccess,
```

,→cudaDevAttrConcurrentManagedAccess, deviceId);

```cpp
int pageableMemoryAccess = -1;
cudaDeviceGetAttribute (&pageableMemoryAccess,
```

,→cudaDevAttrPageableMemoryAccess, deviceId);

```cpp
int pageableMemoryAccessUsesHostPageTables = -1;
cudaDeviceGetAttribute (&pageableMemoryAccessUsesHostPageTables,
```

,→cudaDevAttrPageableMemoryAccessUsesHostPageTables, deviceId);

```cpp
printf("Device %d has ", deviceId);
if(concurrentManagedAccess){
    if(pageableMemoryAccess){
        printf("full unified memory support");
        if( pageableMemoryAccessUsesHostPageTables)
            { printf(" with hardware coherency\n"); }
        else
            { printf(" with software coherency\n"); }
    }
    else
        { printf("full unified memory support for CUDA-made managed
```

,→allocations\n"); }

```cpp
}
else
{ printf("limited unified memory support: Windows, WSL, or Tegra\n
```

,→"); }

```cpp
    }
}
```


#### 2.6.2.2 完整统一内存特性支持

大多数 Linux 系统具有完整统一内存支持。如果设备属性 cudaDevAttrPageableMemoryAccess 为 1，则所有系统内存——无论由 CUDA API 还是系统 API 分配——都以完整特性支持作为统一内存运行。这包括用 mmap 创建的文件后备内存分配。如果 cudaDevAttrPageableMemoryAccess 为 0，则只有由 CUDA 分配为管理内存的内存才表现为统一内存。用系统 API 分配的内存不受管理，并且不一定可从 GPU 核函数访问。一般而言，对于具有完整支持的统一分配：

- 管理内存通常分配在首次触及它的处理器的内存空间中
- 当管理内存被当前驻留处理器以外的处理器使用时，通常会发生迁移
- 管理内存按内存页（软件一致性）或缓存行（硬件一致性）的粒度迁移或访问

- 允许超额订阅：应用程序可以分配比 GPU 上物理可用更多的管理内存

分配和迁移行为可能偏离上述情况。这可以受程序员使用提示和预取的影响。关于完整统一内存支持的全面介绍，见「完整支持 CUDA 统一内存的设备上的统一内存」。


#### 2.6.2.2.1 带硬件一致性的完整统一内存

在诸如 Grace Hopper 和 Grace Blackwell 等硬件上——使用 NVIDIA CPU，且 CPU 与 GPU 之间的互连为 NVLink Chip-to-Chip（C2C）——地址转换服务（ATS）可用。当 ATS 可用时，cudaDevAttrPageableMemoryAccessUsesHostPageTables 为 1。有了 ATS，除了对所有主机分配的完整统一内存支持之外：

- 驻留在 GPU 上的管理分配（例如 cudaMallocManaged）可以在不迁移的情况下从 CPU 访问（cudaDevAttrDirectManagedMemAccessFromHost 将为 1）
- CPU 与 GPU 之间的链路支持原生原子操作（cudaDevAttrHostNativeAtomicSupported 将为 1）
- 硬件对一致性的支持相比软件一致性可以提升性能

ATS 提供 HMM 的全部能力。当 ATS 可用时，HMM 会自动禁用。关于硬件一致性与软件一致性的进一步讨论，见「CPU 与 GPU 页表：硬件一致性与软件一致性」。

**注意**
硬件一致性并不启用从主机访问仅 GPU 的分配，例如用 cudaMalloc 进行的分配。


#### 2.6.2.2.2 HMM - 带软件一致性的完整统一内存

异构内存管理（HMM）是 Linux 操作系统上可用的一项特性（需有适当的内核版本），它启用软件一致的完整统一内存支持。异构内存管理把 ATS 提供的部分能力和便利带到 PCIe 连接的 GPU 上。在至少为 Linux Kernel 6.1.24、6.2.11 或 6.3 及更高版本的 Linux 上，异构内存管理（HMM）可能可用。可以用以下命令查看寻址模式是否为 HMM。

```cpp
$ nvidia-smi -q | grep Addressing
Addressing Mode : HMM
```

当 HMM 可用时，完整统一内存受支持，且所有系统分配都隐式是统一内存。如果系统也具有 ATS，则禁用 HMM 并使用 ATS，因为 ATS 提供 HMM 的全部能力以及更多。


#### 2.6.2.3 有限统一内存支持

在 Windows（包括 Windows Subsystem for Linux（WSL））以及某些 Tegra 系统上，统一内存功能的一个有限子集可用。在这些系统上，管理内存可用，但 CPU 与 GPU 之间的迁移行为有所不同。

- 管理内存首先分配在 CPU 的物理内存中

- 管理内存以比虚拟内存页更大的粒度迁移
- 当 GPU 开始执行时，管理内存迁移到 GPU
- 在 GPU 活动期间，CPU 不得访问管理内存
- 当 GPU 同步时，管理内存迁移回 CPU
- 不允许超额订阅 GPU 内存
- 只有由 CUDA 显式分配为管理内存的内存才是统一的

关于该范式的全面介绍，见「Windows、WSL 和 Tegra 上的统一内存」。


#### 2.6.2.4 内存建议与预取

程序员可以向管理统一内存的 NVIDIA 驱动程序提供提示，以帮助其最大化应用程序性能。CUDA API cudaMemAdvise 允许程序员指定影响分配放置位置以及从另一设备访问时是否迁移内存的属性。cudaMemPrefetchAsync 允许程序员建议开始把特定分配异步迁移到不同位置。一种常见用法是在启动核函数之前开始传输该核函数将使用的数据。这使得数据拷贝可以与其他 GPU 核函数的执行重叠。「性能提示」一节介绍可传给 cudaMemAdvise 的不同提示，并展示使用 cudaMemPrefetchAsync 的示例。


### 2.6.3 页锁定主机内存

在入门代码示例中，使用 cudaMallocHost 在 CPU 上分配内存。这会在主机上分配页锁定内存（也称为固定内存）。通过 malloc、new 或 mmap 等传统分配机制进行的主机分配不是页锁定的，这意味着它们可能被操作系统换出到磁盘或物理重定位。CPU 与 GPU 之间的异步拷贝需要页锁定主机内存。页锁定主机内存也改善同步拷贝的性能。页锁定内存可以映射到 GPU，以便从 GPU 核函数直接访问。CUDA 运行时提供 API 来分配页锁定主机内存，或对现有分配进行页锁定：

- cudaMallocHost 分配页锁定主机内存
- cudaHostAlloc 默认行为与 cudaMallocHost 相同，但也接受用于指定其他内存参数的标志
- cudaFreeHost 释放用 cudaMallocHost 或 cudaHostAlloc 分配的内存
- cudaHostRegister 对在 CUDA API 之外分配的现有内存范围（例如用 malloc 或 mmap）进行页锁定

cudaHostRegister 使由第三方库或开发者无法控制的其他代码分配的主机内存能够被页锁定，从而可用于异步拷贝或映射。

**注意**

页锁定主机内存可供系统中的所有 GPU 用于异步拷贝和映射内存

。

在非 I/O 一致的 Tegra 设备上，页锁定主机内存不被缓存。此外，cudaHostRegister() 在非 I/O 一致的 Tegra 设备上不受支持。


#### 2.6.3.1 映射内存

在具有 HMM 或 ATS 的系统上，所有主机内存都可以使用主机指针从 GPU 直接访问。当 ATS 或 HMM 不可用时，可以通过把内存映射到 GPU 的内存空间，使主机分配对 GPU 可访问。映射内存始终是页锁定的。后面的代码示例将说明以下直接在映射主机内存上操作的数组拷贝核函数。

```cpp
__global__ void copyKernel(float* a, float* b)
{
        int idx = threadIdx.x + blockDim.x * blockIdx.x;
        a[idx] = b[idx];
}
```

虽然映射内存在某些情况下可能有用——当某些未拷贝到 GPU 的数据需要从核函数访问时——但在核函数中访问映射内存需要跨 CPU-GPU 互连、PCIe 或 NVLink C2C 的事务。与访问设备内存相比，这些操作具有更高的延迟和更低的带宽。对于核函数的大部分内存需求，不应将映射内存视为统一内存或显式内存管理的高性能替代方案。


#### 2.6.3.1.1 cudaMallocHost 与 cudaHostAlloc

用 cudaMallocHost 或 cudaHostAlloc 分配的主机内存会自动映射。这些 API 返回的指针可以直接在核函数代码中使用，以访问主机上的内存。主机内存通过 CPU-GPU 互连访问。

cudaMallocHost

```cpp
void usingMallocHost() {
  float* a = nullptr;
  float* b = nullptr;
  CUDA_CHECK(cudaMallocHost(&a, vLen*sizeof(float)));
  CUDA_CHECK(cudaMallocHost(&b, vLen*sizeof(float)));
  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));
  int threads = 256;
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(a, b);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("Using cudaMallocHost: ");
```

```cpp
  checkAnswer(a,b);
}
```

cudaHostAlloc

```cpp
void usingCudaHostAlloc() {
  float* a = nullptr;
  float* b = nullptr;
  CUDA_CHECK(cudaHostAlloc(&a, vLen*sizeof(float), cudaHostAllocMapped));
  CUDA_CHECK(cudaHostAlloc(&b, vLen*sizeof(float), cudaHostAllocMapped));
  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));
  int threads = 256;
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(a, b);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("Using cudaHostAlloc: ");
  checkAnswer(a, b);
}
```


#### 2.6.3.1.2 cudaHostRegister

当 ATS 和 HMM 不可用时，仍可使用 cudaHostRegister 把系统分配器进行的分配映射为可从 GPU 核函数直接访问。不过，与用 CUDA API 创建的内存不同，不能使用主机指针从核函数访问该内存。必须使用 cudaHostGetDevicePointer() 获得设备内存区域中的指针，并在核函数代码中使用该指针进行访问。

```cpp
void usingRegister() {
  float* a = nullptr;
  float* b = nullptr;
  float* devA = nullptr;
  float* devB = nullptr;
  a = (float*)malloc(vLen*sizeof(float));
  b = (float*)malloc(vLen*sizeof(float));
  CUDA_CHECK(cudaHostRegister(a, vLen*sizeof(float), 0 ));
  CUDA_CHECK(cudaHostRegister(b, vLen*sizeof(float), 0 ));
  CUDA_CHECK(cudaHostGetDevicePointer((void**)&devA, (void*)a, 0));
  CUDA_CHECK(cudaHostGetDevicePointer((void**)&devB, (void*)b, 0));
  initVector(b, vLen);
  memset(a, 0, vLen*sizeof(float));
  int threads = 256;
```

```cpp
  int blocks = vLen/threads;
  copyKernel<<<blocks, threads>>>(devA, devB);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  printf("Using cudaHostRegister: ");
  checkAnswer(a, b);
}
```


#### 2.6.3.1.3 比较统一内存与映射内存

映射内存使 CPU 内存可从 GPU 访问，但不保证在所有系统上支持所有访问类型（例如原子操作）。统一内存保证支持所有访问类型。映射内存保留在 CPU 内存中，这意味着所有 GPU 访问都必须经过 CPU 与 GPU 之间的连接：PCIe 或 NVLink。跨这些链路进行的访问延迟显著高于访问 GPU 内存，且可用总带宽更低。因此，将映射内存用于核函数的全部内存访问不太可能充分利用 GPU 计算资源。统一内存通常会迁移到访问它的处理器的物理内存。首次迁移之后，核函数对同一内存页或缓存行的重复访问可以利用完整的 GPU 内存带宽。

**注意**
映射内存在以前的文档中也被称为零拷贝内存。在所有 CUDA 应用程序都使用统一虚拟地址空间之前，还需要额外的 API 来

启用内存映射（带有 cudaDeviceMapHost 的 cudaSetDeviceFlags）。这些 API 已

不再需要。在映射主机内存上操作的原子函数（参见「原子函数」）从主机或其他 GPU 的角度看不是原子的。

CUDA 运行时要求：从设备发起的对主机内存的 1 字节、2 字节、4 字节、8 字节和 16 字节自然对齐的加载和存储，从主机和其他设备的角度看必须作为单次访问保留。在某些平台上，对内存的原子操作可能被硬件拆分为单独的加载和存储操作。这些组成的加载和存储操作

对保留自然对齐访问有相同的要求。CUDA 运行时

不支持 PCI Express 桥会拆分 8 字节自然对齐操作的 PCI Express 总线拓扑，并且 NVIDIA 未获知任何会拆分 16 字节自然对齐操作的拓扑。


### 2.6.4 小结

- 在具有异构内存管理（HMM）或地址转换服务（ATS）的 Linux 平台上，所有系统分配的内存都是管理内存
- 在没有 HMM 或 ATS 的 Linux 平台上、在 Tegra 处理器上，以及在所有 Windows 平台上，管理内存必须使用 CUDA 分配：
- cudaMallocManaged，或

- 使用 allocType=cudaMemAllocationTypeManaged 创建的池，通过 cudaMallocFromPoolAsync
- 带有 __managed__ 说明符的全局变量
- 在 Windows 和 Tegra 处理器上，统一内存有限制
- 在具有 ATS 的 NVLINK C2C 连接系统上，用 cudaMallocManaged 分配的设备内存可以直接从 CPU 或其他 GPU 访问


## 2.7 NVCC：NVIDIA CUDA 编译器

NVIDIA CUDA 编译器 nvcc 是 NVIDIA 用于编译 CUDA C/C++ 以及 PTX 代码的工具链。该工具链是 CUDA Toolkit 的一部分，由若干工具组成，包括编译器、链接器以及 PTX 和 Cubin 汇编器。顶层的 nvcc 工具协调编译过程，在编译的每个阶段调用相应工具。nvcc 驱动 CUDA 代码的离线编译，与之相对的是由 CUDA 运行时编译器 nvrtc 驱动的在线或即时（JIT）编译。本章介绍构建应用程序所需的最常见 nvcc 用法与细节。关于 nvcc 的完整介绍见 nvcc 文档。


### 2.7.1 CUDA 源文件与头文件

用 nvcc 编译的源文件可能包含主机代码（在 CPU 上执行）与设备代码（在 GPU 上执行）的组合。nvcc 接受常见的 C/C++ 源文件扩展名 .c、.cpp、.cc、.cxx（仅主机代码），以及包含设备代码或主机与设备代码混合的 .cu。包含设备代码的头文件通常采用 .cuh 扩展名，以区别于仅主机代码的头文件 .h、.hpp、.hh、.hxx 等。

| 文件扩展名 | 描述 | 内容 |
| --- | --- | --- |
| .c | C 源文件 | 仅主机代码 |
| .cpp,.cc,.cxx | C++ 源文件 | 仅主机代码 |
| .h,.hpp,.hh,.hxx | C/C++ 头文件 | 设备代码、主机代码、主机/设备代码混合 |
| .cu | CUDA 源文件 | 设备代码、主机代码、主机/设备代码混合 |
| .cuh | CUDA 头文件 | 设备代码、主机代码、主机/设备代码混合 |


### 2.7.2 NVCC 编译工作流

在初始阶段，nvcc 将设备代码与主机代码分离，并分别把它们的编译分派给 GPU 编译器和主机编译器。要编译主机代码，CUDA 编译器 nvcc 需要有兼容的主机编译器可用。CUDA Toolkit 定义了 Linux 和 Windows 平台的主机编译器支持策略。

仅包含主机代码的文件可以用 nvcc 或直接用主机编译器构建。生成的目标文件可以在链接时与包含 GPU 代码的 nvcc 目标文件合并。GPU 编译器把 C/C++ 设备代码编译为 PTX 汇编代码。GPU 编译器会对编译命令行中指定的每个虚拟机指令集架构（例如 compute_90）运行一次。各个 PTX 代码随后传给 ptxas 工具，后者为目标硬件 ISA 生成 Cubin。硬件 ISA 由其 SM 版本标识。可以把多个 PTX 和 Cubin 目标嵌入应用程序或库内的单个二进制 Fatbin 容器中，从而使单个二进制能够支持多个虚拟和目标硬件 ISA。上述工具的调用与协调由 nvcc 自动完成。可以用 -v 选项显示完整的编译工作流和工具调用。可以用 -keep 选项把编译期间生成的中间文件保存在当前目录，或保存在 --keep-dir 指定的目录中。下面的例子说明了 CUDA 源文件 example.cu 的编译工作流：

```cpp
// ----- example.cu -----
#include <stdio.h>
__global__ void kernel() {
    printf("Hello from kernel\n");
}
void kernel_launcher() {
    kernel<<<1, 1>>>();
    cudaDeviceSynchronize();
}
int main() {
    kernel_launcher();
    return 0;
}
```

nvcc 基本编译工作流：带有多个 PTX 和 Cubin 架构的 nvcc 编译工作流：关于 nvcc 编译工作流的更详细描述，见编译器文档。


### 2.7.3 NVCC 基本用法

用 nvcc 编译 CUDA 源文件的基本命令是：

```cpp
nvcc <source_file>.cu -o <output_file>
```

nvcc 接受用于指定包含目录 -I <path> 和库路径 -L <path>、链接其他库 -l<library>，以及定义宏 -D<macro>=<value> 的常见编译器标志。

```cpp
nvcc example.cu -I path_to_include/ -L path_to_library/ -lcublas -o <output_
```

,→file>


#### 2.7.3.1 NVCC PTX 与 Cubin 生成

默认情况下，nvcc 为 CUDA Toolkit 支持的最早 GPU 架构（最低的 compute_XY 和 sm_XY 版本）生成 PTX 和 Cubin，以最大化兼容性。

- -arch 选项可用于为特定 GPU 架构生成 PTX 和 Cubin。
- -gencode 选项可用于为多个 GPU 架构生成 PTX 和 Cubin。

受支持的虚拟和真实 GPU 架构的完整列表可通过分别传入 --list-gpu-code 和 --list-gpu-arch 标志获得，或参阅 nvcc 文档中的「虚拟架构列表」和「GPU 架构列表」各节。

```cpp
nvcc --list-gpu-code # 列出所有受支持的真实 GPU 架构
nvcc --list-gpu-arch # 列出所有受支持的虚拟 GPU 架构
nvcc example.cu -arch=compute_<XY> # 例如 -arch=compute_80 用于 NVIDIA Ampere
```

,→GPU 及以后

```cpp
                                   # 仅 PTX，GPU 前向兼容
nvcc example.cu -arch=sm_<XY> # 例如 -arch=sm_80 用于 NVIDIA Ampere GPU
```

,→及以后

```cpp
                                   # PTX 和 Cubin，GPU 前向兼容
nvcc example.cu -arch=native # 自动检测并为当前 GPU 生成 Cubin
```

,→

```cpp
                                   # 无 PTX，无 GPU 前向兼容性
nvcc example.cu -arch=all # 为所有受支持的 GPU
```

,→架构生成 Cubin

```cpp
# 还包括用于 GPU 前向兼容的最新 PTX
```

,→

```cpp
nvcc example.cu -arch=all-major # 为所有主要受支持的
```

,→GPU 架构生成 Cubin，例如 sm_80、sm_90，

```cpp
# 还包括用于 GPU 前向兼容的最新 PTX
```

,→ 更高级的用法允许单独指定 PTX 和 Cubin 目标：

```cpp
# 为虚拟架构 compute_80 生成 PTX，并将其编译为真实架构
```

,→sm_86 的 Cubin，保留 compute_80 PTX

```cpp
nvcc example.cu -arch=compute_80 -gpu-code=sm_86,compute_80 # （PTX 和 Cubin）
# 为虚拟架构 compute_80 生成 PTX，并将其编译为真实架构
```

,→sm_86、sm_89 的 Cubin

```cpp
nvcc example.cu -arch=compute_80 -gpu-code=sm_86,sm_89 # （无 PTX）
nvcc example.cu -gencode=arch=compute_80,code=sm_86,sm_89 # 与上面相同
# (1) 为虚拟架构 compute_80 生成 PTX，并将其编译为真实架构
```

,→sm_86、sm_89 的 Cubin

```cpp
# (2) 为虚拟架构 compute_90 生成 PTX，并将其编译为真实架构
```

,→sm_90 的 Cubin

```cpp
nvcc example.cu -gencode=arch=compute_80,code=sm_86,sm_89 -
```

,→gencode=arch=compute_90,code=sm_90 关于引导 GPU 代码生成的 nvcc 命令行选项的完整参考，见 nvcc 文档。


#### 2.7.3.2 主机代码编译说明

不包含设备代码或符号的编译单元（即源文件及其头文件）可以直接用主机编译器编译。如果任何编译单元使用 CUDA 运行时 API 函数，应用程序必须与 CUDA 运行时库链接。CUDA 运行时同时提供静态库和共享库，分别为 libcudart_static 和 libcudart。默认情况下，nvcc 链接静态 CUDA 运行时库。要使用共享库版本的 CUDA 运行时，在编译或链接命令上向 nvcc 传入标志 --cudart=shared。nvcc 允许通过 -ccbin <compiler> 参数指定用于主机函数的主机编译器。也可以定义环境变量 NVCC_CCBIN 来指定 nvcc 使用的主机编译器。nvcc 的 -Xcompiler 参数会把参数透传给主机编译器。例如，在下面的例子中，-O3 参数由 nvcc 传给主机编译器。

```cpp
nvcc example.cu -ccbin=clang++
export NVCC_CCBIN='gcc'
nvcc example.cu -Xcompiler=-O3
```


#### 2.7.3.3 GPU 代码的分离编译

nvcc 默认采用整程序编译，期望所有 GPU 代码和符号都出现在使用它们的编译单元中。CUDA 设备函数可以调用在其他编译单元中定义的设备函数，或访问在其他编译单元中定义的设备变量，但必须在 nvcc 命令行上指定 -rdc=true 或其别名 -dc 标志，才能启用来自不同编译单元的设备代码链接。链接来自不同编译单元的设备代码和符号的能力称为分离编译。分离编译允许更灵活的代码组织，可以改善编译时间，并可以导致更小的二进制。与整程序编译相比，分离编译可能带来一些构建时复杂性。性能可能受设备代码链接使用的影响，这就是它默认不启用的原因。链接时优化（LTO）可以帮助降低分离编译的性能开销。分离编译需要以下条件：

- 在一个编译单元中定义的非 const 设备变量，在其他编译单元中必须用 extern 关键字引用。
- 所有 const 设备变量都必须用 extern 关键字定义和引用。
- 所有 CUDA 源文件 .cu 都必须用 -dc 或 -rdc=true 标志编译。

主机和设备函数默认具有外部链接，不需要 extern 关键字。注意从 CUDA 13 开始，__global__ 函数以及 __managed__/__device__/__constant__ 变量默认具有内部链接。在下面的例子中，definition.cu 定义一个变量和一个函数，而 example.cu 引用它们。两个文件分别编译并链接到最终二进制中。

```cpp
// ----- definition.cu -----
extern __device__ int device_variable = 5;
__device__ int device_function() { return 10; }
// ----- example.cu -----
extern __device__ int device_variable;
__device__ int device_function();
__global__ void kernel(int* ptr) {
    device_variable = 0;
    *ptr = device_function();
}
nvcc -dc definition.cu -o definition.o
nvcc -dc example.cu -o example.o
nvcc definition.o example.o -o program
```


### 2.7.4 常见编译器选项

本节介绍可与 nvcc 一起使用的最相关编译器选项，涵盖语言特性、优化、调试、性能分析以及构建方面。所有选项的完整描述见 nvcc 文档。


#### 2.7.4.1 语言特性

nvcc 支持 C++ 核心语言特性，从 C++03 到 C++23 Language Features。可以用 -std 标志指定要使用的语言标准：

- --std={c++03|c++11|c++14|c++17|c++20|c++23}

此外，nvcc 支持以下语言扩展：

- -restrict：断言所有核函数指针参数都是 restrict 指针。
- -extended-lambda：允许在 lambda 声明中使用 __host__、__device__ 注解。
- -expt-relaxed-constexpr：（实验性标志）允许主机代码调用 __device__ constexpr 函数，以及设备代码调用 __host__ constexpr 函数。

关于这些特性的更多细节，见扩展 lambda 和 constexpr 各节。


#### 2.7.4.2 调试选项

nvcc 支持以下选项以生成调试信息：

- -g：为主机代码生成调试信息。gdb/lldb 及类似工具依赖此类信息进行主机代码调试。
- -G：为设备代码生成调试信息。cuda-gdb 依赖此类信息进行设备代码调试。该标志还定义 __CUDACC_DEBUG__ 宏。
- -lineinfo：为设备代码生成行号信息。此选项不影响执行性能，与 compute-sanitizer 工具一起使用时有助于跟踪核函数执行。

nvcc 默认对 GPU 代码使用最高优化级别 -O3。调试标志 -G 会阻止某些编译器优化，因此调试代码的性能预期低于非调试代码。可以定义 -DNDEBUG 标志以禁用运行时断言，因为这些断言也会减慢执行。


#### 2.7.4.3 优化选项

nvcc 提供许多用于优化性能的选项。本节旨在简要概述开发者可能觉得有用的一些可用选项，以及指向进一步信息的链接。完整介绍见 nvcc 文档。

- -Xptxas 把参数传给 PTX 汇编器工具 ptxas。nvcc 文档提供了 ptxas 有用参数的列表。例如，-Xptxas=-maxrregcount=N 指定每个线程使用的最大寄存器数。
- -extra-device-vectorization：启用更激进的设备代码向量化。
- --apply-controls=/path/to/file 把高级控制文件（ACF）传入 nvcc 和 ptxas。该文件改变默认编译行为，并使其更针对特定工作负载。使用高级控制文件可能导致编译失败或不正确的运行时执行。使用风险自负。关于如何生成高级控制文件，见 CompileIQ Github 页面。
- 提供对浮点行为细粒度控制的其他标志，见「浮点计算」一节以及 nvcc 文档。

以下标志从编译器获取输出，在更高级的代码优化中可能有用：

- -res-usage：编译后打印资源使用报告。它包括为每个核函数分配的寄存器、共享内存、常量内存和局部内存数量。
- -opt-info=inline：打印关于内联函数的信息。
- -Xptxas=-warn-lmem-usage：若使用局部内存则发出警告。
- -Xptxas=-warn-spills：若寄存器溢出到局部内存则发出警告。


#### 2.7.4.4 链接时优化（LTO）

由于跨文件优化机会有限，分离编译可能导致比整程序编译更低的性能。链接时优化（LTO）通过在链接时跨分别编译的文件执行优化来解决这一问题，代价是增加编译时间。LTO 可以在保持分离编译灵活性的同时，恢复整程序编译的大部分性能。nvcc 需要 -dlto 标志或 lto_<SM version> 链接时优化目标来启用 LTO：

```cpp
nvcc -dc -dlto -arch=sm_100 definition.cu -o definition.o
nvcc -dc -dlto -arch=sm_100 example.cu -o example.o
nvcc -dlto definition.o example.o -o program
nvcc -dc -arch=lto_100 definition.cu -o definition.o
nvcc -dc -arch=lto_100 example.cu -o example.o
nvcc -dlto definition.o example.o -o program
```


#### 2.7.4.5 性能分析选项

可以直接使用 Nsight Compute 和 Nsight Systems 工具对 CUDA 应用程序进行性能分析，而无需在编译过程中使用额外标志。不过，nvcc 可以生成的额外信息可以通过将源文件与生成的代码关联来辅助性能分析：

- -lineinfo：为设备代码生成行号信息；这允许在性能分析工具中查看源代码。性能分析工具要求原始源代码在编译代码时的同一位置可用。
- -src-in-ptx：把原始源代码保留在 PTX 中，避免上述 -lineinfo 的限制。需要 -lineinfo。


#### 2.7.4.6 Fatbin 压缩

nvcc 默认压缩存储在应用程序或库二进制中的 fatbin。可以用以下选项控制 Fatbin 压缩：

- -no-compress：禁用 fatbin 的压缩。
- --compress-mode={default|size|speed|balance|none}：设置压缩模式。speed 侧重快速解压时间，而 size 旨在减小 fatbin 大小。balance 在速度与大小之间折中。默认模式是 speed。none 禁用压缩。


#### 2.7.4.7 编译器性能控制

nvcc 提供用于分析和加速编译过程本身的选项：

- -t <N>：用于并行化单个编译单元针对多个 GPU 架构的编译的 CPU 线程数。
- -split-compile <N>：用于并行化优化阶段的 CPU 线程数。
- -split-compile-extended <N>：更激进形式的分离编译。需要链接时优化。
- -Ofc <N>：设备代码编译速度级别。
- -time <filename>：生成包含每个编译阶段所花时间的逗号分隔值（CSV）表。
- -fdevice-time-trace：为设备代码编译生成时间跟踪。

第 5.5 节提供了改进 CUDA 代码编译时间的策略与技术的深入详细指南。
