# 3 高级 CUDA


## 3.1 高级 CUDA API 与特性

本节将介绍更高级的 CUDA API 与特性的使用。这些主题涉及的技术或特性通常不需要对 CUDA 核函数进行修改，但仍可能从主机端影响应用层面的行为，包括 GPU 工作的执行与性能，以及 CPU 端性能。


### 3.1.1 cudaLaunchKernelEx

在最初版本中引入三重尖括号表示法时，核函数的 Kernel Configuration 只有四个可编程参数：

- 线程块维度
- 网格维度
- 动态共享内存（可选，未指定时为 0）
- 流（未指定时使用默认流）

一些 CUDA 特性可以从核函数启动时提供的附加属性和提示中获益。cudaLaunchKernelEx 使程序能够通过 cudaLaunchConfig_t 结构设置上述执行配置参数。此外，cudaLaunchConfig_t 结构还允许程序传入零个或多个 cudaLaunchAttributes，以控制或建议核函数启动的其他参数。例如，本章稍后讨论的 cudaLaunchAttributePreferredSharedMemoryCarveout（参见「配置 L1/共享内存平衡」）就是使用 cudaLaunchKernelEx 指定的。本章稍后讨论的 cudaLaunchAttributeClusterDimension 属性用于指定核函数启动所需的集群大小。受支持属性的完整列表及其含义收录在 CUDA Runtime API 参考文档中。


### 3.1.2 启动集群：

前面章节中引入的线程块集群，是计算能力 9.0 及更高版本上可选的一种线程块组织层级，它使应用程序能够保证一个集群中的线程块同时在单个 GPC 上执行。这使得比单个 SM 所能容纳的更大规模的线程组能够相互交换数据并同步。第 2.1.10.1 节说明了如何使用三重尖括号表示法指定并启动使用集群的核函数。在该节中，使用了 __cluster_dims__ 注解来指定

启动该核函数时必须使用的集群维度。使用三重尖括号表示法时，集群的大小是隐式确定的。


#### 3.1.2.1 使用 cudaLaunchKernelEx 启动集群

与使用三重尖括号表示法启动集群核函数不同，线程块集群的大小可以按每次启动分别配置。下面的代码示例展示了如何使用 cudaLaunchKernelEx 启动集群核函数。

```cpp
// 核函数定义
// 核函数上没有附加编译期属性
__global__ void cluster_kernel(float *input, float* output)
{
}
int main()
{
    float *input, *output;
    dim3 threadsPerBlock(16, 16);
    dim3 numBlocks(N / threadsPerBlock.x, N / threadsPerBlock.y);
    // 使用运行时集群大小调用核函数
    {
        cudaLaunchConfig_t config = {0};
        // 网格维度不受集群启动的影响，并且仍然是
```

,→枚举

```cpp
        // 块的数量。
        // 网格维度应当是集群大小的整数倍。
        config.gridDim = numBlocks;
        config.blockDim = threadsPerBlock;
        cudaLaunchAttribute attribute[1];
        attribute[0].id = cudaLaunchAttributeClusterDimension;
        attribute[0].val.clusterDim.x = 2; // X 维方向的集群大小
        attribute[0].val.clusterDim.y = 1;
        attribute[0].val.clusterDim.z = 1;
        config.attrs = attribute;
        config.numAttrs = 1;
        cudaLaunchKernelEx(&config, cluster_kernel, input, output);
    }
}
```

有两种 cudaLaunchAttribute 类型与线程块集群相关：cudaLaunchAttributeClusterDimension 和 cudaLaunchAttributePreferredClusterDimension。属性 id cudaLaunchAttributeClusterDimension 指定执行该集群时所需的维度。该属性的值 clusterDim 是一个三维值。网格的相应维度（x、y 和 z）必须能被所指定集群维度的各个维度整除。其设置方式类似于在编译时对核函数定义使用 __cluster_dims__ 属性（如「使用三重尖括号表示法启动集群」中所述），但对于同一核函数的不同启动，可以在运行时进行更改。

在计算能力为 10.0 及更高版本的 GPU 上，另一个属性 id cudaLaunchAttributePreferredClusterDimension 允许应用程序额外指定集群的首选维度。首选维度必须是 __cluster_dims__ 属性或传给 cudaLaunchKernelEx 的 cudaLaunchAttributeClusterDimension 属性所指定的最小集群维度的整数倍。也就是说，除了首选集群维度之外，还必须指定最小集群维度。网格的相应维度（x、y 和 z）必须能被所指定首选集群维度的相应维度整除。所有线程块都将以至少为最小集群维度的集群执行。在可能的情况下，将使用首选维度的集群，但不保证所有集群都以首选维度执行。所有线程块都将以最小或首选集群维度的集群执行。使用首选集群维度的核函数必须编写为能够在最小或首选集群维度下都正确运行。


#### 3.1.2.2 块即集群

当核函数使用 __cluster_dims__ 注解定义时，网格中集群的数量是隐式的，可以由网格大小除以指定的集群大小计算得出。

```cpp
__cluster_dims__((2, 2, 2)) __global__ void foo();
// 8x8x8 个集群，每个集群包含 2x2x2 个线程块。
foo<<<dim3(16, 16, 16), dim3(1024, 1, 1)>>>();
```

在上面的示例中，核函数以 16x16x16 个线程块的网格启动，这意味着使用了 8x8x8 的集群网格。核函数也可以选择使用 __block_size__ 注解，它在核函数定义时同时指定所需的块大小和集群大小。使用该注解时，三重尖括号启动参数表示的是以集群为单位的网格维度，而不是线程块，如下所示。

```cpp
// 每块线程数和每集群块数的处理方式
// 是作为核函数的属性来处理的。
__block_size__((1024, 1, 1), (2, 2, 2)) __global__ void foo();
// 8x8x8 个集群。
foo<<<dim3(8, 8, 8)>>>();
```

__block_size__ 需要两个字段，每个字段都是包含 3 个元素的元组。第一个元组表示块维度，第二个表示集群大小。如果未传入第二个元组，则假定为 (1,1,1)。在核函数启动期间指定动态共享内存大小和/或流时，<<<>>> 中的第二个参数必须是占位值 1。任何其他取值都会导致未定义行为。请注意，同时指定 __block_size__ 和 __cluster_dims__ 的第二个元组是非法的。使用空的 __cluster_dims__ 同时使用 __block_size__ 也是非法的。当指定了 __block_size__ 的第二个元组时，即意味着启用了「块即集群」，编译器会将 <<<>>> 内的第一个参数识别为集群数量而不是线程块数量。


### 3.1.3 流与事件进阶

CUDA 流一节介绍了 CUDA 流的基础概念。默认情况下，提交到某个 CUDA 流上的操作是串行执行的：前一个操作未完成之前，后一个操作无法开始执行。唯一的例外是最近新增的程序化依赖启动与同步（Programmatic Dependent Launch and Synchronization）特性。拥有多个 CUDA 流是一种实现并发执行的方式；另一种方式是使用 CUDA Graph。这两种方式也可以结合使用。提交到不同 CUDA 流上的工作在特定情况下可能并发执行，例如不存在事件依赖、不存在隐式同步、资源充足等。如果其间在 NULL 流上提交了任何 CUDA 操作，来自不同 CUDA 流的无依赖操作就无法并发运行，除非这些流是非阻塞 CUDA 流。非阻塞 CUDA 流是通过带 cudaStreamNonBlocking 标志的 cudaStreamCreateWithFlags() 运行时 API 创建的。为了提高 GPU 工作并发执行的可能性，建议用户创建非阻塞 CUDA 流。同时建议用户选择足以解决其问题的最不一般化的同步选项。例如，如果需求是让 CPU 等待（阻塞）某个特定 CUDA 流上的所有工作完成，那么对该流使用 cudaStreamSynchronize() 会优于 cudaDeviceSynchronize()，因为后者会不必要地等待设备上所有 CUDA 流上的 GPU 工作完成。如果需求是让 CPU 在不阻塞的情况下等待，那么在轮询循环中使用 cudaStreamQuery() 并检查其返回值可能更为合适。也可以通过 CUDA 事件（CUDA Events）达到类似的同步效果，例如在该流上记录一个事件并调用 cudaEventSynchronize() 以阻塞方式等待该事件中捕获的工作完成。同样，这比使用 cudaDeviceSynchronize() 更合适、更有针对性。调用 cudaEventQuery() 并检查其返回值（例如在轮询循环中）则是一种非阻塞的替代方案。如果该操作位于应用程序的关键路径上，显式同步方法的选择尤为重要。表 4 概述了与主机进行同步的各种选项。

**表 4：** 与主机显式同步选项汇总

|  | 等待特定流 | 等待特定事件 | 等待设备上的所有工作 |
| --- | --- | --- | --- |
| 非阻塞（需要轮询循环） | cudaStreamQuery() | cudaEventQuery() | 不适用 |
| 阻塞 | cudaStreamSynchronize() | cudaEventSynchronize() | cudaDeviceSynchronize() |

对于同步，即用于表达 CUDA 流之间的依赖关系，建议使用非计时 CUDA 事件，如「CUDA 事件」一节所述。用户可以调用 cudaStreamWaitEvent()，强制特定流上之后提交的操作等待先前记录的事件完成（例如另一个流上的事件）。请注意，对于任何等待或查询事件的 CUDA API，用户都有责任确保已经调用过 cudaEventRecord API，因为未记录的事件总是返回成功。CUDA 事件默认携带计时信息，因为它们可以用于 cudaEventElapsedTime() API 调用。然而，仅用于表达跨流依赖关系的 CUDA 事件并

不需要计时信息。对于这类情况，建议创建禁用计时信息的事件以获得更好的性能。可以使用 cudaEventCreateWithFlags() API 配合 cudaEventDisableTiming 标志来实现。


#### 3.1.3.1 流优先级

流之间的相对优先级可以在创建时通过 cudaStreamCreateWithPriority() 指定。可用优先级的范围（按 [最高优先级、最低优先级] 排序）可通过 cudaDeviceGetStreamPriorityRange() 函数获取。在运行时，GPU 调度器利用流优先级来确定任务执行顺序，但这些优先级只是提示而非保证。在选择要启动的工作时，高优先级流中的挂起任务优先于低优先级流中的任务。高优先级任务不会抢占已在运行的低优先级任务。GPU 在任务执行期间不会重新评估工作队列，提高流优先级也不会中断正在进行的工作。流优先级影响任务执行但不强制严格排序，因此用户可以利用流优先级影响任务执行，而无需依赖严格的顺序保证。下面的代码示例获取当前设备可用的优先级范围，并创建两个分别具有最高和最低可用优先级的非阻塞 CUDA 流。

```cpp
// 获取本设备的流优先级范围
int leastPriority, greatestPriority;
cudaDeviceGetStreamPriorityRange(&leastPriority, &greatestPriority);
// 创建具有最高和最低可用优先级的流
cudaStream_t st_high, st_low;
cudaStreamCreateWithPriority(&st_high, cudaStreamNonBlocking,
```

,→greatestPriority));

```cpp
cudaStreamCreateWithPriority(&st_low, cudaStreamNonBlocking, leastPriority);
```


#### 3.1.3.2 显式同步

如前所述，流之间有多种同步方式。下面给出不同粒度下的常用方法：

- cudaDeviceSynchronize() 等待所有主机线程的所有流中的所有先前命令完成。
- cudaStreamSynchronize() 接受一个流作为参数，等待给定流中所有先前命令完成。它可用于将主机与特定流同步，同时允许其他流继续在设备上执行。
- cudaStreamWaitEvent() 接受一个流和一个事件作为参数（关于事件的说明参见「CUDA 事件」），并使在调用 cudaStreamWaitEvent() 之后添加到给定流的所有命令延迟执行，直到给定事件完成。
- cudaStreamQuery() 为应用程序提供了一种获知流中所有先前命令是否已完成的方式。


#### 3.1.3.3 隐式同步

如果主机线程在两条来自不同流的命令之间发出了下列任一操作，则这两条命令无法并发运行：

- 主机页锁定内存分配
- 设备内存分配

- 设备内存设置
- 在同一设备内存的两个地址之间进行内存拷贝
- 对 NULL 流的任何 CUDA 命令
- 在 L1/共享内存配置之间切换

需要依赖关系检查的操作包括：与被检查的启动处于同一流中的任何其他命令，以及对该流调用 cudaStreamQuery()。因此，应用程序应遵循以下准则，以提高核函数并发执行的可能性：

- 所有无依赖操作都应在有依赖操作之前发出，
- 任何形式的同步都应尽可能延后。


### 3.1.4 程序化依赖核函数启动

正如我们前面讨论过的，CUDA 流的语义使得核函数按顺序执行。这样，如果有两个相继的核函数，且第二个核函数依赖第一个核函数的结果，程序员可以确信在第二个核函数开始执行时，依赖的数据已经就绪。然而，也可能出现这样的情况：第一个核函数已经把它所依赖的数据写入全局内存，却仍有更多工作要做。同样，依赖性的第二个核函数在需要来自第一个核函数的数据之前，可能有一些无依赖的工作。在这种情况下，可以部分重叠两个核函数的执行（假设硬件资源可用）。这种重叠还可以同时重叠第二个核函数的启动开销。除了硬件资源的可用性之外，能够实现的重叠程度还取决于核函数的具体结构，例如

- 第一个核函数在执行的什么时候完成第二个核函数所依赖的工作？
- 第二个核函数在执行的什么时候开始处理来自第一个核函数的数据？

由于这在很大程度上取决于具体的核函数，完全自动化是困难的，因此 CUDA 提供了一种机制，允许应用开发者指定两个核函数之间的同步点。这是通过一种称为程序化依赖核函数启动（Programmatic Dependent Kernel Launch）的技术实现的。下图描绘了这种情形。PDL 有三个主要组成部分。

i) 第一个核函数（称为主核函数）需要调用一个特殊函数，以表明它

已经完成了后续依赖核函数（也称为次级核函数）所需要的一切工作。这是通过调用函数 cudaTriggerProgrammaticLaunchCompletion() 完成的。

ii) 相应地，依赖性的次级核函数需要表明它已经到达其工作中

不依赖主核函数的部分，并且它现在正在等待主

核函数完成它所依赖的工作。这是通过函数 cudaGridDependencySynchronize() 完成的。

iii) 第二个核函数需要使用特殊属性 cudaLaunchAttributeProgrammaticStreamSerialization 启动，并将其 programmaticStreamSerializationAllowed 字段设置为 '1'。下面的代码片段展示了如何做到这一点。

Listing 3：程序化依赖核函数启动示例

使用两个核函数

```cpp
__global__ void primary_kernel() {
    // 初始工作，应在启动次级核函数之前完成
    // 触发次级核函数
    cudaTriggerProgrammaticLaunchCompletion();
    // 可以与次级核函数同时进行的工作
}
__global__ void secondary_kernel()
{
    // 初始化、无依赖的工作等
    // 将阻塞，直到该次级核函数所依赖的所有主核函数
```

,→都已经

```cpp
    // 完成并将结果刷新到全局内存
    cudaGridDependencySynchronize();
    // 有依赖的工作
}
// 使用特殊属性启动次级核函数
// 设置该属性
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
// 在核函数启动配置中设置该属性
 cudaLaunchConfig_t config = {0};
// 基础启动配置
config.gridDim = grid_dim;
config.blockDim = block_dim;
config.dynamicSmemBytes= 0;
config.stream = stream;
// 为 PDL 添加特殊属性
config.attrs = attribute;
config.numAttrs = 1;
// 启动主核函数
primary_kernel<<<grid_dim, block_dim, 0, stream>>>();
// 使用带有该属性的配置
// 启动次级（依赖）核函数
```

```cpp
cudaLaunchKernelEx(&config, secondary_kernel);
```


### 3.1.5 批量内存传输

CUDA 开发中的一种常见模式是使用批处理技术。所谓批处理，粗略地讲是指把若干个（通常较小的）任务归组为一次（通常较大的）操作。批次中的各个组成部分并不一定必须完全相同，尽管它们通常确实是相同的。这一思路的一个例子是 cuBLAS 提供的批量矩阵乘法操作。总体而言，与 CUDA Graph 和 PDL 一样，批处理的目的是减少分别调度各个批任务所带来的开销。就内存传输而言，启动一次内存传输会带来一定的 CPU 和驱动开销。此外，当前形式的普通 cudaMemcpyAsync() 函数未必向驱动提供足够的信息来优化该传输，例如关于源和目标的提示。在 Tegra 平台上，可以选择使用 SM 或拷贝引擎（Copy Engine，CE）来执行传输。当前由驱动中的一个启发式规则决定使用哪一种。这一选择可能很重要，因为使用 SM 可能带来更快的传输速度，但会占用部分可用的计算能力。另一方面，使用 CE 可能导致传输较慢，但总体应用性能更高，因为它让 SM 可以空出来执行其他工作。这些考虑促成了 cudaMemcpyBatchAsync() 函数（以及与之类似的 cudaMemcpyBatch3DAsync()）的设计。这些函数允许对批量内存传输进行优化。除了源和目标指针列表之外，该 API 还使用内存拷贝属性来指定排序方面的预期，并提供关于源和目标位置的提示，以及是否倾向于让传输与计算重叠（目前这只在采用 CE 的 Tegra 平台上支持）。让我们先考虑最简单的情形：把数据从页锁定主机内存批量传输到页锁定设备内存。

Listing 4：同构批量内存传输示例

从页锁定主机内存到页锁定设备内存

```cpp
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);
// 分配源和目标缓冲区
// 用流编号初始化
for (size_t i = 0; i < batch_size; i++) {
    cudaMallocHost(&srcs[i], sizes[i]);
    cudaMalloc(&dsts[i], sizes[i]);
    cudaMemsetAsync(srcs[i], sizes[i], stream);
}
// 为这批拷贝设置属性
cudaMemcpyAttributes attrs = {};
attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
// 批次中所有拷贝具有相同的拷贝属性。
size_t attrsIdxs = 0; // 属性的索引
```

```cpp
// 启动批量内存传输
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 1 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

cudaMemcpyBatchAsync() 函数的前几个参数比较直白。它们由包含源和目标指针以及传输大小的数组构成。每个数组都必须有 batch_size 个元素。新增的信息来自属性。该函数需要一个属性数组的指针，以及一个对应的属性索引数组。原则上也可以传入一个 size_t 数组，并在这个数组中记录任何失败传输的索引，但在此处传入 nullptr 是安全的，此时失败索引将不会被记录。回到属性本身，在这个例子中各次传输是同构的。因此我们只使用一个属性，它将适用于所有传输。这由 attrIndex 参数控制。原则上它可以是一个数组。数组的第 i 个元素包含属性数组第 i 个元素所适用的第一项传输的索引。在这个例子中，attrIndex 被视为单元素数组，值为 '0' 表示 attribute[0] 将适用于索引为 0 及以上的所有传输，换句话说就是所有传输。最后要注意，我们把 srcAccessOrder 属性设为了 cudaMemcpySrcAccessOrderStream。这意味着源数据将按常规的流顺序被访问。换句话说，memcpy 将阻塞，直到处理来自这些源和目标指针中任意一个的数据的先前核函数完成为止。在下一个示例中，我们将考虑一个更复杂的情形：异构批量传输。

Listing 5：使用部分临时主机内存向页锁定设备进行异构批量内存传输的示例

内存

```cpp
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);
// 分配 src 和 dst 缓冲区
for (size_t i = 0; i < batch_size - 10; i++) {
    cudaMallocHost(&srcs[i], sizes[i]);
    cudaMalloc(&dsts[i], sizes[i]);
}
int buffer[10];
for (size_t i = batch_size - 10; i < batch_size; i++) {
    srcs[i] = &buffer[10 - (batch_size - i];
    cudaMalloc(&dsts[i], sizes[i]);
}
// 为这批拷贝设置属性
cudaMemcpyAttributes attrs[2] = {};
attrs[0].srcAccessOrder = cudaMemcpySrcAccessOrderStream;
attrs[1].srcAccessOrder = cudaMemcpySrcAccessOrderDuringApiCall;
size_t attrsIdxs[2];
attrsIdxs[0] = 0;
```

```cpp
attrsIdxs[1] = batch_size - 10;
// 启动批量内存传输
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 2 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

这里有两类传输：batch_size-10 次从页锁定主机内存到页锁定设备内存的传输，以及 10 次从主机数组到页锁定设备内存的传输。此外，buffer 数组不仅位于主机上，而且仅在当前作用域内存在——它的地址被称为临时指针（ephemeral pointer）。在 API 调用完成之后（该调用是异步的），该指针可能不再有效。要使用这类临时指针执行拷贝，必须把属性中的 srcAccessOrder 设置为 cudaMemcpySrcAccessOrderDuringApiCall。现在我们有两个属性，第一个适用于索引从 0 开始且小于 batch_size-10 的所有传输；第二个适用于索引从 batch_size-10 开始且小于 batch_size 的所有传输。如果不从栈上而是使用 malloc 从堆上分配 buffer 数组，那么数据就不再是临时的了，它会一直有效直到指针被显式释放。在这种情形下，如何分阶段（stage）执行拷贝的最佳选择取决于系统是否具有硬件管理的内存，或是否通过地址转换支持 GPU 对主机内存的一致性访问——若是如此，使用流排序将是最佳选择；若不是，则立即分阶段执行传输最为合理。在这种情况下，应当把属性的 srcAccessOrder 设为值 cudaMemcpyAccessOrderAny。cudaMemcpyBatchAsync 函数还允许程序员提供关于源和目标位置的提示，做法是设置 cudaMemcpyAttributes 结构体的 srcLocation 和 dstLocation 字段。srcLocation 和 dstLocation 字段的类型都是 cudaMemLocation，它是一个包含位置类型和位置 ID 的结构体。这与在调用 cudaMemPrefetchAsync() 时用于向运行时提供预取提示的是同一个 cudaMemLocation 结构体。下面的代码示例展示了如何为从设备到主机特定 NUMA 节点的传输设置这些提示：

Listing 6：设置源和目标位置提示的示例

提示

```cpp
// 分配源和目标缓冲区
std::vector<void *> srcs(batch_size);
std::vector<void *> dsts(batch_size);
std::vector<size_t> sizes(batch_size);
// 我们将使用以下 cudaMemLocation 结构来提供位置提示
// 设备 device_id
cudaMemLocation srcLoc = {cudaMemLocationTypeDevice, dev_id};
// 带有 numa 节点的主机 numa_id
cudaMemLocation dstLoc = {cudaMemLocationTypeHostNuma, numa_id};
// 分配 src 和 dst 缓冲区
for (size_t i = 0; i < batch_size; i++) {
    cudaMallocManaged(&srcs[i], sizes[i]);
    cudaMallocManaged(&dsts[i], sizes[i]);
    cudaMemPrefetchAsync(srcs[i], sizes[i], srcLoc, 0, stream);
```

```cpp
    cudaMemPrefetchAsync(dsts[i], sizes[i], dstLoc, 0, stream);
    cudaMemsetAsync(srcs[i], sizes[i], stream);
}
// 为这批拷贝设置属性
cudaMemcpyAttributes attrs = {};
// 这些是管理内存指针，因此适合使用流顺序
attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
// 现在可以在这里指定位置提示。
attrs.srcLocHint = srcLoc;
attrs.dstlocHint = dstLoc;
// 批次中所有拷贝具有相同的拷贝属性。
size_t attrsIdxs = 0;
// 启动批量内存传输
cudaMemcpyBatchAsync(&dsts[0], &srcs[0], &sizes[0], batch_size,
    &attrs, &attrsIdxs, 1 /*numAttrs*/, nullptr /*failIdx*/, stream);
```

最后需要说明的是提示使用 SM 还是 CE 进行传输的标志。相应的字段是 cudaMemcpyAttributesflags::flags，可能的取值为：

- cudaMemcpyFlagDefault – 默认行为
- cudaMemcpyFlagPreferOverlapWithCompute – 提示系统优先使用 CE，以便让传输与计算重叠。

总而言之，关于“cudaMemcpyBatchAsync”的要点如下：

- cudaMemcpyBatchAsync 函数（及其 3D 变体）允许程序员指定一批内存传输，从而摊薄传输设置的开销。
- 除了源和目标指针以及传输大小之外，该函数还可以接受一个或多个内存拷贝属性，提供关于所传输内存种类以及源指针相应流排序行为的信息、关于源和目标位置的提示，以及是否倾向于让传输与计算重叠（如果可能）或是否使用 SM 进行传输的提示。
- 有了上述信息，运行时可以尝试在最大程度上优化该传输。


### 3.1.6 环境变量

CUDA 提供了各种环境变量（参见第 5.2 节），它们会影响执行与性能。如果没有显式设置，CUDA 会为它们使用合理的默认值，但在某些情况下可能需要特殊处理，例如出于调试目的或为了获得更好的性能。例如，可能需要增大 CUDA_DEVICE_MAX_CONNECTIONS 环境变量的值，以减少来自不同 CUDA 流的无依赖工作因虚假依赖而被串行化的可能性。当使用相同的底层资源时，就可能引入这种虚假依赖。建议先使用默认值，仅在遇到性能问题时（例如 CUDA 流之间无依赖工作出现意外串行化，

且无法归因于 SM 资源不足等其他因素）再去探索该环境变量的影响。值得注意的是，在使用 MPS 的情况下，该环境变量具有不同的（更低的）默认值。同样地，对于延迟敏感的应用，将 CUDA_MODULE_LOADING 环境变量设为 EAGER 可能更合适，这样可以把模块加载带来的全部开销移到应用初始化阶段，置于其关键阶段之外。当前的默认模式是延迟模块加载（lazy module loading）。在这一默认模式下，可以在应用初始化阶段添加对各个核函数的“预热”调用，以强制模块加载更早发生，从而获得与立即模块加载类似的效果。有关各种 CUDA 环境变量的更多详细信息，请参阅「CUDA 环境变量」。建议在启动应用之前将环境变量设置为新的值；在应用内部尝试设置它们可能不会生效。


## 3.2 高级核函数编程

本章首先会更深入地探讨 NVIDIA GPU 的硬件模型，然后介绍 CUDA 核函数代码中可用于提升核函数性能的一些更高级特性。本章将介绍一些与线程作用域、异步执行及相关同步原语有关的概念。这些概念性讨论为核函数代码中的一些高级性能特性提供了必要基础。其中部分特性的详细描述位于本编程指南下一部分中专门介绍这些特性的章节里。

- 本章引入的高级同步原语，在第 4.11 节和第 4.12 节中有完整的说明。
- 异步数据拷贝（包括张量内存加速器（TMA））在本章中引入，并在第 4.13 节中有完整的说明。


### 3.2.1 使用 PTX

并行线程执行（Parallel Thread Execution，PTX）是 CUDA 用于抽象硬件 ISA 的虚拟机指令集架构（ISA），已在第 1.3.3 节中介绍。直接使用 PTX 编写代码是一项高度高级的优化技术，对大多数开发者而言并非必要，应当被视为最后手段的工具。尽管如此，在某些情况下，直接编写 PTX 所带来的细粒度控制能够为特定应用带来性能提升。这类情况通常出现在应用中性能极为敏感的部分，在那里性能提升哪怕只有百分之零点几都能带来显著收益。所有可用的 PTX 指令都收录在 PTX ISA 文档中。cuda::ptx 命名空间 在代码中直接使用 PTX 的一种方式是使用 libcu++ 提供的 cuda::ptx 命名空间。该命名空间提供了一组直接映射到 PTX 指令的 C++ 函数，从而简化了它们在 C++ 应用中的使用。更多信息请参阅 cuda::ptx 命名空间文档。

## 内联 PTX

在代码中包含 PTX 的另一种方式是使用内联 PTX。相关文档中详细描述了这一方法。这与在 CPU 上编写汇编代码非常相似。


### 3.2.2 硬件实现

流多处理器（streaming multiprocessor，简称 SM）（参见《GPU 硬件模型》）的设计目标是并发执行数百个线程。为了管理如此大量的线程，它采用了一种称为单指令多线程（Single-Instruction, Multiple-Thread，简称 SIMT）的独特并行计算模型，该模型在《SIMT 执行模型》一节中描述。指令采用流水线方式执行，既利用单个线程内部的指令级并行，也通过《硬件多线程》一节详述的同时硬件多线程机制利用大规模的线程级并行。与 CPU 核心不同，SM 按顺序发射指令，不执行分支预测或推测执行。《SIMT 执行模型》和《硬件多线程》两节描述了所有设备共有的 SM 体系结构特性。《计算能力》一节则给出了不同计算能力设备的具体细节。NVIDIA GPU 体系结构采用小端表示法。


#### 3.2.2.1 SIMT 执行模型

每个 SM 以称为 warp 的 32 个并行线程为一组来创建、管理、调度和执行线程。组成一个 warp 的各个线程从相同的程序地址同时启动，但它们各自拥有独立的指令地址计数器和寄存器状态，因此可以自由地进行分支并独立执行。warp 这一术语源自 weaving，即最初的并行线程技术。半 warp（half-warp）是一个 warp 的前半部分或后半部分。四分之一 warp（quarter-warp）是一个 warp 的第一、第二、第三或第四个四分之一部分。warp 每次执行一条公共指令，因此当一个 warp 的全部 32 个线程在执行路径上一致时才能发挥全部效率。如果一个 warp 的线程通过依赖数据的条件分支发生发散，warp 会执行所走的每一条分支路径，并禁用不在该路径上的线程。分支发散只发生在一个 warp 内部；无论不同 warp 执行的是公共代码路径还是互不相交的代码路径，它们都独立执行。SIMT 体系结构与 SIMD（Single Instruction, Multiple Data）向量组织类似，都是由单条指令控制多个处理单元。一个关键区别在于，SIMD 向量组织会向软件暴露 SIMD 的宽度，而 SIMT 指令则规定单个线程的执行和分支行为。与 SIMD 向量机不同，SIMT 允许程序员为独立的标量线程编写线程级并行代码，也可以为协同的线程编写数据并行代码。就正确性而言，程序员基本可以忽略 SIMT 行为；但是，如果注意让代码很少要求一个 warp 中的线程发生发散，就能获得显著的性能提升。在实践中，这类似于缓存行的作用：为正确性而设计时可以安全地忽略缓存行大小，但为峰值性能而设计时必须在代码结构中加以考虑。另一方面，向量体系结构要求软件将加载合并为向量并手动管理发散。


#### 3.2.2.1.1 独立线程调度

在计算能力低于 7.0 的 GPU 上，warp 使用一个由 warp 中全部 32 个线程共享的程序计数器，以及一个指定 warp 中活动线程的活动掩码。因此，处于分支发散区域或不同执行状态的同一 warp 中的线程无法互相发信号或交换数据，而需要由锁或互斥量保护的数据细粒度共享的算法可能死锁，具体取决于发生竞争的线程来自哪个 warp。在计算能力为 7.0 及以上的 GPU 上，独立线程调度允许线程之间实现完全并发，与是否属于同一 warp 无关。借助独立线程调度，GPU 会为每个线程维护执行状态，包括程序计数器和调用栈，并可以按线程粒度让出执行权，或者是为了更好地利用执行资源，或者是为了让某个线程等待由另一个线程生成的数据。调度优化器决定如何将活动线程从

同一 warp 中组合为 SIMT 单元。这保留了与以往 NVIDIA GPU 相同的 SIMT 执行高吞吐量，但灵活性大幅提高：线程现在可以在子 warp 粒度上分支发散并重新汇合。独立线程调度可能破坏依赖以往 GPU 体系结构隐含的 warp 同步行为的代码。warp 同步代码假定同一 warp 中的线程在每条指令上都是锁步执行的，而线程在子 warp 粒度上发散和重新汇合的能力使这类假定不再成立。这可能导致参与实际执行的线程集合与预期不同。任何为 CC 7.0 之前的 GPU 编写的 warp 同步代码（例如无同步的 warp 内归约）都应重新审视，以确保兼容性。开发者应使用 __syncwarp() 对此类代码进行显式同步，以保证在所有 GPU 世代上的行为正确。

**注意**

参与当前指令执行的 warp 中的线程称为活动线程，而未参与当前指令的线程称为非活动（已禁用）线程。线程可能出于多种原因处于非活动状态，包括比其他线程更早退出、走了与 warp 当前执行的分支路径不同的分支路径，或者是一个线程块中最后剩下的线程且该块的线程数不是 warp 大小的整数倍。

如果一个 warp 执行的非原子指令由该 warp 中的多个线程写入全局内存或共享

内存中的同一位置，则该位置发生串行写入的次数可能因设备的计算能力而异。但是，对于所有计算能力，最终由哪个线程执行写入是未定义的。

如果一个 warp 执行的原子指令由该 warp 中的多个线程读取、修改并写入全局

内存中的同一位置，则对该位置的每一次读/改/写都会发生，且它们全部串行执行，但发生的顺序是未定义的。


#### 3.2.2.2 硬件多线程

当一个 SM 被分配到一个或多个线程块去执行时，它会将这些线程块划分为 warp，并由 warp 调度器为每个 warp 安排执行。线程块被划分为 warp 的方式始终相同：每个 warp 包含线程 ID 连续递增的线程，第一个 warp 包含线程 0。《线程层次结构》一节描述了线程 ID 与块内线程索引之间的关系。块中 warp 的总数定义如下：

T ceil (

, 1

Wsize

)

- T 是每个线程块的线程数，
- Wsize 是 warp 大小，等于 32，
- ceil(x, y) 等于将 x 向上取整到最接近的 y 的倍数。

SM 处理的每个 warp 的执行上下文（程序计数器、寄存器等）在该 warp 的整个生命周期内都保存在片上。因此，在 warp 之间切换不产生开销。在每个指令发射周期，warp 调度器会挑选一个线程已就绪、可执行下一条指令的 warp（该 warp 的活动线程），并向这些线程发射该指令。每个 SM 拥有一组 32 位寄存器，在各 warp 之间划分；还有一份在各线程块之间划分的共享内存。对于给定的核函数，能够常驻于 SM 上并被并发处理的线程块和 warp 数量取决于该核函数所使用的寄存器和共享内存量，以及 SM 上可用的寄存器和共享内存量。每个 SM 还有常驻线程块和 warp 的最大数量。这些限制，以及

![Figure 22](figures/fig-22.png)

**图 22：** 一个线程块被划分为包含 32 个线程的 warp。SM 上可用的寄存器和共享内存数量，取决于设备的计算能力，具体规定见《计算能力》一节。如果每个 SM 可用的资源不足以处理至少一个线程块，核函数将启动失败。为一个线程块分配的寄存器和共享内存总量可以通过《占用率》一节中记载的多种方式确定。


#### 3.2.2.3 异步执行特性

近几代 NVIDIA GPU 都具备异步执行能力，以便在 GPU 内部让数据移动、计算和同步获得更大程度的重叠。这些能力使某些从 GPU 代码中调用的操作可以与同一线程块中的其他 GPU 代码异步执行。这种异步执行不应与第 2.5 节讨论的异步 CUDA API 混淆，后者使 GPU 核函数启动或内存操作能够相互之间或相对于 CPU 异步执行。计算能力 8.0（NVIDIA Ampere GPU 体系结构）引入了从全局内存到共享内存的硬件加速异步数据拷贝以及异步屏障（参见《NVIDIA A100 Tensor Core GPU 体系结构》）。对硬件加速异步数据拷贝的支持情况由 cuda::arch_traits 的 cp_async_supported 字段报告。计算能力 9.0（NVIDIA Hopper GPU 体系结构）通过张量内存加速器（TMA）单元扩展了异步执行特性，该单元可以将大块数据和多维张量在全局内存与共享内存之间异步传输，并提供异步事务屏障和异步矩阵乘累加操作（详见 Hopper Architecture in Depth 博客文章）。对 TMA 的支持情况由 cuda::arch_traits 的 tma_supported 字段报告。CUDA 提供了可由设备代码中的线程调用的 API 来使用这些特性。异步编程模型定义了异步操作相对于 CUDA 线程的行为。异步操作是由某个 CUDA 线程发起、但却像由另一个线程（我们称之为异步线程）那样异步执行的操作。在编写良好的程序中，一个或多个 CUDA 线程会与该异步操作同步。发起异步操作的 CUDA 线程不要求是参与同步的线程之一。异步线程始终与发起该操作的 CUDA 线程相关联。异步操作使用同步对象来发出完成信号，该对象可以是屏障，也可以是流水线。这些同步对象在《高级同步原语》一节中有详细说明，它们在执行异步内存操作中的作用则在《异步数据拷贝》一节中演示。


#### 3.2.2.3.1 异步线程与异步代理

异步操作访问内存的方式可能与常规操作不同。为了区分这些不同的内存访问方式，CUDA 引入了异步线程（async thread）、通用代理（generic proxy）和异步代理（async proxy）的概念。常规操作（加载和存储）通过通用代理进行。一些异步指令，例如 LDGSTS 和 STAS/REDAS，被建模为在通用代理中操作的异步线程。其他异步指令，例如使用 TMA 的批量异步拷贝以及某些 Tensor Core 操作（tcgen05.*、wgmma.mma_async.*），被建模为在异步代理中操作的异步线程。在通用代理中操作的异步线程。当一个异步操作被发起时，它会关联到一个异步线程，该线程不同于发起该操作的 CUDA 线程。对同一地址的先前通用代理（常规）加载和存储，保证排在异步操作之前。但是，对同一地址的后续常规加载和存储则不保证保持其顺序，从而在异步线程完成之前可能引发竞态条件。在异步代理中操作的异步线程。当一个异步操作被发起时，它会关联到一个异步线程，该线程不同于发起该操作的 CUDA 线程。对同一地址的前后常规加载和存储均不保证保持其顺序。需要使用代理栅栏（proxy fence）在不同代理之间进行同步，以确保正确的内存顺序。《使用张量内存加速器（TMA）》一节演示了如何使用代理栅栏来保证使用 TMA 执行异步拷贝时的正确性。有关这些概念的更多细节，请参阅 PTX ISA 文档。


### 3.2.3 线程作用域

CUDA 线程构成一个《线程层次结构》，正确且高性能地编写 CUDA 核函数都离不开使用这一层次结构。在该层次结构内，内存操作的可见性范围和同步范围可能各不相同。为了应对这种非一致性，CUDA 编程模型引入了线程作用域（thread scope）的概念。线程作用域定义了哪些线程可以观察到某个线程的加载和存储，并指定哪些线程可以使用原子操作和屏障等同步原语相互同步。每个作用域在内存层次结构中都关联有一个一致性点。线程作用域在 CUDA PTX 中公开，也作为扩展在 libcu++ 库中提供。下表定义了可用的线程作用域：

说明 一致性点

CUDA C++ CUDA PTX

线程作用域 内存层次结构中的线程


## 作用域

– cuda::thread_scope_thread 内存操作仅对

本地线程可见。cuda::thread_scope_block .cta 内存操作对其他 L1

同一线程块中的线程可见。

L2

.cluster 内存操作对其他

同一线程块集群中的线程可见。

L2 cuda::thread_scope_device .gpu 内存操作对其他

同一 GPU 设备中的线程可见。

L2 + 已连接的 cuda::thread_scope_system .sys 内存操作对其他

同一系统（CPU、其他

缓存

GPU）中的线程可见。《高级同步原语》和《异步数据拷贝》两节演示了线程作用域的使用。


### 3.2.4 高级同步原语

本节介绍三类同步原语：

- 带作用域的原子操作，它将 C++ 内存序与 CUDA 线程作用域结合起来，从而在块、集群、设备或系统作用域上安全地跨线程通信（参见《线程作用域》）。
- 异步屏障，它将同步分为到达和等待两个阶段，可用于跟踪异步操作的进度。
- 流水线，它对工作进行分阶段处理，并协调多缓冲的生产者-消费者模式，常用于将计算与异步数据拷贝重叠执行。


#### 3.2.4.1 带作用域的原子操作

第 5.4.5 节概述了 CUDA 中可用的原子函数。本节将重点介绍支持 C++ 标准原子内存序、带作用域的原子操作，它们可通过 libcu++ 库或编译器内建函数获得。带作用域的原子操作为在 CUDA 线程层次结构的恰当级别上高效同步提供了工具，使复杂并行算法在正确性和性能两方面都得到兼顾。


#### 3.2.4.1.1 线程作用域与内存序

带作用域的原子操作结合了两个关键概念：

- 线程作用域：定义哪些线程可以观察到原子操作的效果（参见《线程作用域》）。
- 内存序：定义相对于其他内存操作的顺序约束（参见 C++ 标准原子内存序）。


## CUDA C++ cuda::atomic

```cpp
#include <cuda/atomic>
__global__ void block_scoped_counter() {
    // 仅在本块内可见的共享原子计数器
    __shared__ cuda::atomic<int, cuda::thread_scope_block> counter;
    // 初始化计数器（只应由一个线程执行）
    if (threadIdx.x == 0) {
        counter.store(0, cuda::memory_order_relaxed);
    }
    __syncthreads();
    // 块中所有线程原子递增
    int old_value = counter.fetch_add(1, cuda::memory_order_relaxed);
    // 使用 old_value...
}
```

内建原子函数

```cpp
__global__ void block_scoped_counter() {
    // 仅在本块内可见的共享计数器
    __shared__ int counter;
    // 初始化计数器（只应由一个线程执行）
    if (threadIdx.x == 0) {
        __nv_atomic_store_n(&counter, 0,
                            __NV_ATOMIC_RELAXED,
                            __NV_THREAD_SCOPE_BLOCK);
    }
    __syncthreads();
    // 块中所有线程原子递增
    int old_value = __nv_atomic_fetch_add(&counter, 1,
                                          __NV_ATOMIC_RELAXED,
                                          __NV_THREAD_SCOPE_BLOCK);
    // 使用 old_value...
}
```

本示例实现了一个块作用域的原子计数器，演示了带作用域的原子操作的基本概念：

- 共享变量：使用 __shared__ 内存，让一个计数器在块内所有线程之间共享。
- 原子类型声明：cuda::atomic<int, cuda::thread_scope_block> 创建一个具有块级可见性的原子整数。
- 单次初始化：仅由线程 0 初始化计数器，以防在初始化期间出现竞态条件。
- 块同步：__syncthreads() 确保所有线程在继续执行之前都能看到已初始化的计数器。

- 原子递增：每个线程原子地递增计数器并获得先前值。

这里选择 cuda::memory_order_relaxed，是因为我们只需要原子性（不可分割的读-改-写），而不需要不同内存位置之间的顺序约束。由于这是一个简单的计数操作，递增顺序对正确性没有影响。对于生产者-消费者模式，acquire-release 语义可确保正确的顺序：

CUDA C++ cuda::atomic

```cpp
__global__ void producer_consumer() {
    __shared__ int data;
    __shared__ cuda::atomic<bool, cuda::thread_scope_block> ready;
    if (threadIdx.x == 0) {
        // 生产者：写入数据然后发出 ready 信号
        data = 42;
        ready.store(true, cuda::memory_order_release); // Release 确保
```

,→数据写入可见

```cpp
} else {
    // 消费者：等待 ready 信号然后读取数据
    while (!ready.load(cuda::memory_order_acquire)) { // Acquire 确保
```

,→数据读取能看到写入

```cpp
            // 自旋等待
        }
        int value = data;
        // 处理 value...
    }
}
```

内建原子函数

```cpp
__global__ void producer_consumer() {
    __shared__ int data;
    __shared__ bool ready; // 只有 ready 标志需要原子操作
    if (threadIdx.x == 0) {
        // 生产者：写入数据然后发出 ready 信号
        data = 42;
        __nv_atomic_store_n(&ready, true,
                            __NV_ATOMIC_RELEASE,
                            __NV_THREAD_SCOPE_BLOCK); // Release 确保
```

,→数据写入可见

```cpp
} else {
    // 消费者：等待 ready 信号然后读取数据
    while (!__nv_atomic_load_n(&ready,
                               __NV_ATOMIC_ACQUIRE,
                               __NV_THREAD_SCOPE_BLOCK)) { // Acquire
```

,→确保数据读取能看到写入

```cpp
    // 自旋等待
}
int value = data;
```

```cpp
        // 处理 value...
    }
}
```


#### 3.2.4.1.2 性能考量

- 尽可能使用最窄的作用域：块作用域的原子操作比系统作用域的原子操作快得多。
- 优先使用较弱的内存序：仅在正确性需要时才使用更强的内存序。
- 考虑内存位置：共享内存原子操作比全局内存原子操作更快。


#### 3.2.4.2 异步屏障

异步屏障与典型的单阶段屏障（__syncthreads()）不同之处在于：线程通知自己已到达屏障（“到达”）与等待其他线程到达屏障（“等待”）的操作是分离的。这种分离通过允许线程执行与屏障无关的额外操作来提高执行效率，从而更充分地利用等待时间。异步屏障可用于实现使用 CUDA 线程的生产者-消费者模式，也可通过让拷贝操作在完成时向屏障发出信号（“到达屏障”）来在内存层次结构内启用异步数据拷贝。异步屏障在计算能力为 7.0 或更高的设备上可用。计算能力为 8.0 或更高的设备为共享内存中的异步屏障提供硬件加速，并在同步粒度上取得重大进展，允许对块内任意子集的 CUDA 线程进行硬件加速的同步。此前的体系结构只能加速整个 warp（__syncwarp()）或整个线程块（__syncthreads()）级别的同步。CUDA 编程模型通过 cuda::std::barrier 提供异步屏障，它是 libcu++ 库中提供的符合 ISO C++ 标准的屏障。除了实现 std::barrier 之外，该库还提供 CUDA 专有扩展，可选择屏障的线程作用域以提升性能，并公开了更底层的 cuda::ptx API。cuda::barrier 可以通过使用友元函数 cuda::device::barrier_native_handle() 获取屏障的原生句柄并将其传递给 cuda::ptx 函数，来与 cuda::ptx 互操作。CUDA 还提供了用于线程块作用域下共享内存中异步屏障的原语 API。下表概述了可用于在不同线程作用域上同步的异步屏障。

| 线程作用域 | 内存位置 | 在屏障上到达 | 在屏障上等待 | 硬件加速 | CUDA API |
| --- | --- | --- | --- | --- | --- |
| 块 | 局部共享内存 | 允许 | 允许 | 是 (8.0+) | cuda::barrier,cuda::ptx, primitives |
| 集群 | 局部共享内存 | 允许 | 允许 | 是 (9.0+) | cuda::barrier,cuda::ptx |
| 集群 | 远程共享内存 | 允许 | 不允许 | 是 (9.0+) | cuda::barrier,cuda::ptx |
| 设备 | 全局内存 | 允许 | 允许 | 否 | cuda::barrier |
| 系统 | 全局/统一内存 | 允许 | 允许 | 否 | cuda::barrier |


## 同步的时间拆分

如果没有异步的到达-等待屏障，线程块内的同步要使用 __syncthreads()，或者在使用 Cooperative Groups 时使用 block.sync()。

```cpp
#include <cooperative_groups.h>
__global__ void simple_sync(int iteration_count) {
    auto block = cooperative_groups::this_thread_block();
    for (int i = 0; i < iteration_count; ++i) {
        /* arrive 之前的代码 */
         // 等待所有线程到达此处。
        block.sync();
        /* wait 之后的代码 */
    }
}
```

线程会阻塞在同步点（block.sync()）上，直到所有线程都到达该同步点。此外，在同步点之前发生的内存更新，保证在同步点之后对块内所有线程可见。该模式包含三个阶段：

- 同步之前的代码执行将在同步之后被读取的内存更新。
- 同步点。
- 同步之后的代码，其中可以看见同步之前发生的内存更新。

改用异步屏障时，时间拆分的同步模式如下。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
__device__ void compute(float *data, int iteration);
__global__ void split_arrive_wait(int iteration_count, float *data)
{
  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  __shared__ barrier_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用预期的到达计数初始化屏障。
    init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 该线程到达。到达操作不会阻塞线程。
    barrier_t::arrival_token token = bar.arrive();
    compute(data, i);
    // 等待参与该屏障的所有线程完成 bar。
```

,→arrive().

```cpp
    bar.wait(std::move(token));
    /* wait 之后的代码 */
  }
}
```


## CUDA C++ cuda::ptx

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>
__device__ void compute(float *data, int iteration);
__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用预期的到达计数初始化屏障。
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 该线程到达。到达操作不会阻塞线程。
    uint64_t token = cuda::ptx::mbarrier_arrive(&bar);
    compute(data, i);
    // 等待参与该屏障的所有线程完成 mbarrier_
```

,→arrive().

```cpp
    while(!cuda::ptx::mbarrier_try_wait(&bar, token)) {}
    /* wait 之后的代码 */
  }
}
```


## CUDA C 原语

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>
__device__ void compute(float *data, int iteration);
__global__ void split_arrive_wait(int iteration_count, float *data)
{
  __shared__ __mbarrier_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用预期的到达计数初始化屏障。
    __mbarrier_init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 该线程到达。到达操作不会阻塞线程。
    __mbarrier_token_t token = __mbarrier_arrive(&bar);
    compute(data, i);
    // 等待参与该屏障的所有线程完成 __
```

,→mbarrier_arrive().

```cpp
    while(!__mbarrier_try_wait(&bar, token, 1000)) {}
    /* wait 之后的代码 */
  }
}
```

在这种模式中，同步点被拆分为到达点（bar.arrive()）和等待点（bar.wait(std::move(token))）。一个线程从第一次调用 bar.arrive() 开始参与 cuda::barrier。当一个线程调用 bar.wait(std::move(token)) 时，它将被阻塞，直到参与线程已按预期到达计数（即传给 init() 的预期到达计数参数）完成相应次数的 bar.arrive()。参与线程在调用 bar.arrive() 之前发生的内存更新，保证在其调用 bar.wait(std::move(token)) 之后对参与线程可见。注意，对 bar.arrive() 的调用不会阻塞线程，它可以去执行其他不依赖于其他参与线程调用 bar.arrive() 之前所发生内存更新的工作。到达与等待模式包含五个阶段：

- 到达之前的代码执行将在等待之后被读取的内存更新。
- 到达点，带有隐式内存栅栏（即等价于 cuda::atomic_thread_fence(cuda::memory_order_seq_cst, cuda::thread_scope_block)）。

- 到达与等待之间的代码。
- 等待点。
- 等待之后的代码，其中可以看见到达之前执行的更新。

有关如何使用异步屏障的完整指南，请参阅《异步屏障》。


#### 3.2.4.3 流水线

CUDA 编程模型提供流水线同步对象作为一种协调机制，用于将异步内存拷贝排入多个阶段，从而便于实现双缓冲或多缓冲的生产者-消费者模式。流水线是一个带有头和尾的双端队列，以先进先出（FIFO）顺序处理工作。生产者线程将工作提交到流水线的头部，而消费者线程则从流水线的尾部取走工作。流水线通过 libcu++ 库中的 cuda::pipeline API 以及原语 API 公开。下面的表格描述了这两个 API 的主要功能。


## cuda::pipeline API 说明

producer_acquire 获取流水线内部队列中一个可用的阶段。producer_commit 将 producer_acquire 调用之后在流水线当前已获取阶段上发出的异步操作提交。consumer_wait 等待流水线中最旧阶段内异步操作的完成

。consumer_release 将流水线中最旧阶段释放回流水线对象以供

复用。释放出的阶段随后可由 producer 获取。


## Primitives API 说明

__pipeline_memcpy_async 请求一次从全局内存到共享内存的内存拷贝提交异步求值。__pipeline_commit 将调用之前在流水线当前阶段上发出的异步操作提交。

__pipeline_wait_prior(N) 等待除流水线中最后 N 次提交之外的所有异步操作完成。

cuda::pipeline API 接口更丰富、限制更少，而 primitives API 仅支持跟踪从全局内存到共享内存的异步拷贝，并有特定的大小和对齐要求。primitives API 提供了与使用 cuda::thread_scope_thread 的 cuda::pipeline 对象等价的功能。有关详细的使用模式和示例，请参阅《流水线》。


### 3.2.5 异步数据拷贝

内存层次结构内高效的数据移动是在 GPU 计算中实现高性能的基础。传统的同步内存操作会迫使线程在数据

传输期间闲置等待。GPU 本质上通过并行性来隐藏内存延迟。也就是说，SM 会在内存操作完成期间切换去执行另一个 warp。即便有通过并行性实现的这种延迟隐藏，内存延迟仍有可能在内存带宽利用率和计算资源效率两方面成为瓶颈。为解决这些瓶颈，现代 GPU 体系结构提供硬件加速的异步数据拷贝机制，使内存传输可以独立进行，同时线程继续执行其他工作。异步数据拷贝使计算能够与数据移动重叠，其做法是将内存传输的发起与等待其完成解耦。这样一来，线程可以在内存延迟期间执行有用的工作，从而提升整体吞吐量和资源利用率。

**注意**

虽然本节所依据的概念和原理与前面《异步执行》一章讨论的内容类似，但那一章讨论的是核函数以及诸如 cudaMemcpyAsync 所发起的内存传输等异步执行。这可以视为应用中不同组件之间的异步性。本节所述的异步性指的是能够在 GPU 的

DRAM（即全局内存）与片上 SM 内存（如共享内存或张量内存）之间传输数据，而无需

阻塞 GPU 线程。这属于单次核函数启动执行内部的异步性。为了了解异步拷贝如何提升性能，考察一种常见的 GPU 计算模式会很有帮助。CUDA 应用常采用一种“拷贝并计算”模式，该模式：

- 从全局内存取数据，
- 将数据存入共享内存，以及
- 对共享内存中的数据进行计算，并可能将结果写回全局内存。

该模式的拷贝阶段通常写作 shared[local_idx] = global[global_idx]。编译器会把这个从全局内存到共享内存的拷贝展开为：先从全局内存读入寄存器，再从寄存器写入共享内存。当该模式出现在迭代算法中时，每个线程块都需要在 shared[local_idx] = global[global_idx] 赋值之后进行同步，以确保所有对共享内存的写入都已完成，计算阶段才能开始。线程块还需要在计算阶段之后再次同步，以防在所有线程完成计算之前共享内存被覆盖。下面的代码片段展示了这一模式。

```cpp
#include <cooperative_groups.h>
__device__ void compute(int* global_out, int const* shared_in) {
    // 使用共享内存中当前批次的全部值进行计算。
    // 将本线程的结果写回全局内存。
}
__global__ void without_async_copy(int* global_out, int const* global_in,
```

,→size_t size, size_t batch_sz) {

```cpp
auto grid = cooperative_groups::this_grid();
auto block = cooperative_groups::this_thread_block();
assert(size == batch_sz * grid.size()); // 说明：输入大小符合 batch_
```

,→sz * grid_size

```cpp
extern __shared__ int shared[]; // block.size() * sizeof(int) 字节
size_t local_idx = block.thread_rank();
for (size_t batch = 0; batch < batch_sz; ++batch) {
  // 计算本块当前批次在全局内存中的索引。
  size_t block_batch_idx = block.group_index().x * block.size() + grid.
```

,→size() * batch;

```cpp
    size_t global_idx = block_batch_idx + threadIdx.x;
    shared[local_idx] = global_in[global_idx];
    // 等待所有拷贝完成。
    block.sync();
    // 计算并将结果写入全局内存。
    compute(global_out + block_batch_idx, shared);
    // 等待使用共享内存的计算完成。
    block.sync();
  }
}
```

使用异步数据拷贝时，从全局内存到共享内存的数据移动可以异步地进行，从而在等待数据到达期间更高效地利用 SM。

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
__device__ void compute(int* global_out, int const* shared_in) {
    // 使用共享内存中当前批次的全部值进行计算。
    // 将本线程的结果写回全局内存。
}
__global__ void with_async_copy(int* global_out, int const* global_in, size_t
```

,→size, size_t batch_sz) {

```cpp
auto grid = cooperative_groups::this_grid();
auto block = cooperative_groups::this_thread_block();
assert(size == batch_sz * grid.size()); // 说明：输入大小符合 batch_
```

,→sz * grid_size

```cpp
extern __shared__ int shared[]; // block.size() * sizeof(int) 字节
size_t local_idx = block.thread_rank();
for (size_t batch = 0; batch < batch_sz; ++batch) {
  // 计算本块当前批次在全局内存中的索引。
  size_t block_batch_idx = block.group_index().x * block.size() + grid.
```

,→size() * batch;

```cpp
// 整个线程组协作地将整批数据拷贝到共享内存。
cooperative_groups::memcpy_async(block, shared, global_in + block_batch_
```

,→idx, block.size());

```cpp
    // 等待期间对不同的数据进行计算。
    // 等待所有拷贝完成。
    cooperative_groups::wait(block);
    // 计算并将结果写入全局内存。
    compute(global_out + block_batch_idx, shared);
    // 等待使用共享内存的计算完成。
    block.sync();
  }
}
```

cooperative_groups::memcpy_async 函数把 block.size() 个元素从全局内存拷贝到共享数据中。该操作如同由另一个线程执行一样，在拷贝完成后与当前线程对 cooperative_groups::wait 的调用同步。在拷贝操作完成之前，修改全局数据或读写共享数据都会引入数据竞争。本示例说明了所有异步拷贝操作背后的基本概念：它们将内存传输的发起与完成解耦，使线程能够在数据于后台移动时执行其他工作。CUDA 编程模型提供了若干访问这些能力的 API，包括 Cooperative Groups 和 libcu++ 库中的 memcpy_async 函数，以及更底层的 cuda::ptx 和原语 API。这些 API 具有相似的语义：它们如同由另一个线程执行一样把对象从源拷贝到目标，而在拷贝完成时，可以使用不同的完成机制进行同步。现代 GPU 体系结构为异步数据移动提供了多种硬件机制。

- LDGSTS（计算能力 8.0+）支持从全局内存到共享内存的高效小规模异步传输。
- 张量内存加速器（TMA，计算能力 9.0+）扩展了这些能力，提供了针对大规模多维数据传输优化的批量异步拷贝操作
- STAS 指令（计算能力 9.0+）支持在集群内从寄存器到分布式共享内存的小规模异步传输。

LDGSTS 和 TMA 的可用性由 cuda::arch_traits 的 cp_async_supported 和 tma_supported 字段报告。主机代码可以在启动核函数之前用 cuda::arch_traits_for() 检查这些字段，设备代码则可以用 if constexpr (cuda::device::current_arch_traits().tma_supported) 在编译期选择代码路径。这些机制支持不同的数据路径、传输大小和对齐要求，使开发者能够针对特定的数据访问模式选择最合适的方法。下表概述了 GPU 内异步拷贝所支持的数据路径。

**表 5：** 异步拷贝及其可能的源和目标内存空间。空单元格表示不支持该源-目标组合。

| 方向 |  | 拷贝机制 |  |
| --- | --- | --- | --- |
| 源 | 目标 | 异步拷贝 | 批量异步拷贝 |
| global | global |  |  |
| shared::cta | global |  | 支持 (TMA, 9.0+) |
| global | shared::cta | 支持 (LDGSTS, 8.0+) | 支持 (TMA, 9.0+) |
| global | shared::cluster |  | 支持 (TMA, 9.0+) |
| shared::cluster | shared::cta |  | 支持 (TMA, 9.0+) |
| shared::cta | shared::cta |  |  |
| registers | shared::cluster | 支持 (STAS, 9.0+) |  |

《使用 LDGSTS》《使用张量内存加速器（TMA）》和《使用 STAS》三节将更详细地介绍每一种机制。


### 3.2.6 配置 L1/共享内存平衡

| 如《L1 数据缓存》一节所述，SM 上的 L1 缓存和共享内存使用同一物理资源，|  |
| --- | --- |
| 即所谓的统一数据缓存。在大多数架构上，如果一个核函数很少使用共享内存或完全不使用共享内存，|  |
| 则可以将统一数据缓存配置为提供该|  |
| 架构所允许的最大 L1 缓存量。|  |
| 为共享内存预留的统一数据缓存可按核函数逐一配置。应用程序可以设置首选共享内存容量（carveout），通过 cudaFuncSetAttribute|  |
| 函数在核函数启动之前调用。|  |
| cudaFuncSetAttribute(kernel_name, |  |
| ,→cudaFuncAttributePreferredSharedMemoryCarveout, |  |
| 应用程序可以将 carveout 设置为该架构所支持的最大共享|  |
| 内存容量的整数百分比。除了整数百分比之外，还提供了三个便捷枚举|  |
| 作为 carveout 取值。|  |
|  | ▶cudaSharedmemCarveoutDefault |  |
|  | ▶cudaSharedmemCarveoutMaxL1 |  |
|  | ▶cudaSharedmemCarveoutMaxShared |  |
| 最大支持的共享内存容量和支持的 carveout 大小因架构而异；详情请参阅|  |
| 《每种计算能力对应的共享内存容量》一节。|  |
| 当所选的整数百分比 carveout 未恰好对应某个受支持的共享内存|  |
| 容量时，将使用下一个更大的容量。例如，对于计算能力为 12.0 的设备，其|  |
| 最大共享内存容量为 100KB，将 carveout 设置为 50% 会得到 64KB 的|  |
| 共享内存而不是 50KB，因为计算能力为 12.0 的设备支持的共享内存大小|  |
| 为 0、8、16、32、64 和 100。|  |

传递给 cudaFuncSetAttribute 的函数必须使用 __global__ 说明符声明。驱动将 cudaFuncSetAttribute 视为提示，如果执行核函数需要，驱动可能会选择不同的 carveout 大小。

**注意**

另一个 CUDA API cudaFuncSetCacheConfig 也允许应用程序为核函数调整 L1 缓存与共享内存之间的平衡。但是，该 API 对核函数启动时的共享内存/L1

平衡施加了硬性要求。因此，交错使用不同共享内存配置的核函数会让启动在共享内存重配置之后无谓地串行化。cudaFuncSetAttribute 更受推荐，因为如果执行函数需要或为了避免抖动，驱动可能选择不同的配置。每块使用超过 48 KB 共享内存分配的核函数是体系结构相关的。因此，它们必须使用动态共享内存而非静态大小的数组，并需要如下使用 cudaFuncSetAttribute 显式选择启用。第二个选项卡使用 cuda::device_attributes 查询当前设备的计算能力，并使用 cuda::arch_traits_for() 检查该体系结构的共享内存上限，然后再选择启用（参见《获取特性与技术规格》）。两个示例都使用 CUDA Runtime API 来选择启用并启动核函数。

## CUDA Runtime API

```cpp
// 设备代码
__global__ void MyKernel(...)
{
  extern __shared__ float buffer[];
  ...
}
// 主机代码
int maxbytes = 98304; // 96 KB
cudaFuncSetAttribute(MyKernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
```

,→maxbytes);

```cpp
MyKernel <<<gridDim, blockDim, maxbytes>>>(...);
```

带架构特性的 CUDA Runtime API

```cpp
#include <cuda/devices>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <exception>
// 设备代码
__global__ void MyKernel(float* output, int n)
{
    extern __shared__ float buffer[];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        buffer[i] = static_cast<float>(i);
    }
```

```cpp
    __syncthreads();
    if (threadIdx.x == 0) {
        output[blockIdx.x] = buffer[n - 1];
    }
}
// 主机代码
cudaError_t launch_my_kernel(float* output, int num_blocks)
{
    int device_id;
    cudaError_t status = cudaGetDevice(&device_id);
    if (status != cudaSuccess) {
        return status;
    }
    auto compute_capability = cuda::device_attributes::compute_
```

,→capability(device_id);

```cpp
auto traits = cuda::arch_traits_for(compute_capability);
int maxbytes = 98304; // 96 KB
// 架构必须支持所请求的大小。
if (maxbytes > traits.max_shared_memory_per_block_optin) {
    return cudaErrorInvalidValue;
}
// 显式选择加入每块超过 48 KB 的动态共享内存。
status = cudaFuncSetAttribute(MyKernel,
```

,→cudaFuncAttributeMaxDynamicSharedMemorySize, maxbytes);

```cpp
    if (status != cudaSuccess) {
        return status;
    }
    int n = maxbytes / sizeof(float);
    MyKernel<<<num_blocks, 256, maxbytes>>>(output, n);
    return cudaGetLastError();
}
```


## 3.3 CUDA Driver API

本指南前面各节介绍了 CUDA 运行时。如「CUDA Runtime API」和「CUDA Driver API」两节所述，CUDA 运行时构建在更底层的 CUDA driver API 之上。本节介绍 CUDA 运行时与 driver API 之间的若干差异，以及如何将二者混合使用。大多数应用无需与 CUDA driver API 交互就能以完整性能运行。然而，新的接口有时会比运行时 API 更早在 driver API 中提供，某些高级接口（例如虚拟内存管理）则只在 driver API 中公开。driver API 实现在 CUDA 动态库（cuda.dll 或 cuda.so）中，该库在安装设备驱动程序时会被复制到系统中。它的所有入口点都以 cu 为前缀。这是一个基于句柄的命令式 API：多数对象通过不透明句柄来引用，这些句柄可以传递给函数以操作相应对象。driver API 中可用的对象汇总于表 6。

**表 6：** CUDA Driver API 中可用的对象

| 对象 |  | 句柄 |  | 说明 |
| --- | --- | --- | --- | --- |
| 设备 |  | CUde￾vice |  |  |
|  |  |  |  | 支持 CUDA 的设备 |
|  |  |  |  | 大致相当于一个 CPU 进程 |
| 上下文 |  | CUcon￾text |  |  |
| 模块 |  | CUmod￾ule |  | 大致相当于一个动态库 |
| 函数 |  | CUfunc￾tion |  | 核函数 |
| 堆内￾存 |  |  |  | 指向设备内存的指针 |
|  |  | CUdevi￾ceptr |  |  |
| CUDA 数组 |  | CUarray |  | 存放设备上一维或二维数据的 |
|  |  |  |  | 不透明容器，可通过纹理或表面引用读取 |
| 纹理对￾象 |  |  |  |  |
|  |  | CUtexref |  | 描述如何解释纹理内存数据的对象 |
| 表面引￾用 |  | CUsurfref |  | 描述如何读取或写入 CUDA 数组的对象 |
| 流 |  | CUs￾tream |  | 描述 CUDA 流的对象 |
| 事件 |  | CUevent |  | 描述 CUDA 事件的对象 |
| 必须先用 cuInit() 初始化 driver API，之后才能调用 driver API 中的任何函数。|  |  |  |  |
| 然后必须创建一个附着于特定设备的 CUDA 上下文，并使其成为 |  |  |  |  |
| 调用方主机线程的当前上下文，详见「上下文」。|  |  |  |  |
| 在 CUDA 上下文中，主机代码会显式地将核函数加载为 PTX 或二进制对象，|  |  |  |  |
| 如「模块」一节所述。因此，用 C++ 编写的核函数必须单独编译成 PTX 或二进制 |  |  |  |  |
| 对象。核函数使用 API 入口点启动，如「核函数执行」一节所述。|  |  |  |  |
| 任何希望在未来的设备架构上运行的应用程序都必须加载 PTX，而不是二进制代码。这 |  |  |  |  |
| 是因为二进制代码与特定架构绑定，因而与未来架构不兼容，|  |  |  |  |
| 而 PTX 代码则由设备驱动程序在加载时编译成二进制代码。|  |  |  |  |
| 下面是用 driver API 编写的「核函数」一节中示例的主机代码：|  |  |  |  |
| intmain() |  |  |  |  |
| { |  |  |  |  |
|  | intN= | ...; |  |  |
|  | size_tsize=N*sizeof(float); |  |  |  |
|  | ∕∕ 在主机内存中分配输入向量 h_A 和 h_B |  |  |  |
|  | float*h_A= |  | (float*)malloc(size); |  |
|  | float*h_B= |  | (float*)malloc(size); |  |
|  | ∕∕ 初始化输入向量 |  |  |  |
|  | ... |  |  |  |

```cpp
    // 初始化
    cuInit(0);
    // 获取支持 CUDA 的设备数量
    int deviceCount = 0;
    cuDeviceGetCount(&deviceCount);
    if (deviceCount == 0) {
        printf("There is no device supporting CUDA.\n");
        exit (0);
    }
    // 获取设备 0 的句柄
    CUdevice cuDevice;
    cuDeviceGet(&cuDevice, 0);
    // 创建上下文
    CUcontext cuContext;
    cuCtxCreate(&cuContext, 0, cuDevice);
    // 从二进制文件创建模块
    CUmodule cuModule;
    cuModuleLoad(&cuModule, "VecAdd.ptx");
    // 在设备内存中分配向量
    CUdeviceptr d_A;
    cuMemAlloc(&d_A, size);
    CUdeviceptr d_B;
    cuMemAlloc(&d_B, size);
    CUdeviceptr d_C;
    cuMemAlloc(&d_C, size);
    // 将向量从主机内存拷贝到设备内存
    cuMemcpyHtoD(d_A, h_A, size);
    cuMemcpyHtoD(d_B, h_B, size);
    // 从模块中获取函数句柄
    CUfunction vecAdd;
    cuModuleGetFunction(&vecAdd, cuModule, "VecAdd");
    // 调用核函数
    int threadsPerBlock = 256;
    int blocksPerGrid =
            (N + threadsPerBlock - 1) / threadsPerBlock;
    void* args[] = { &d_A, &d_B, &d_C, &N };
    cuLaunchKernel(vecAdd,
                   blocksPerGrid, 1, 1, threadsPerBlock, 1, 1,
                   0, 0, args, 0);
    ...
}
```

完整代码见 vectorAddDrv CUDA 示例。


### 3.3.1 上下文

CUDA 上下文类比于一个 CPU 进程。driver API 中执行的所有资源和操作都封装在 CUDA 上下文内部，当上下文被销毁时，系统会自动清理这些资源。除了模块以及纹理或表面引用这类对象之外，每个上下文还拥有自己独立的地址空间。因此，来自不同上下文的 CUdeviceptr 值指向不同的内存位置。一个主机线程在同一时刻只能有一个设备上下文作为当前上下文。当用 cuCtxCreate() 创建上下文时，它会成为调用方主机线程的当前上下文。在某个上下文中操作的 CUDA 函数（大多数不涉及设备枚举或上下文管理的函数），如果该线程没有有效的当前上下文，将返回 CUDA_ERROR_INVALID_CONTEXT。每个主机线程都维护一个当前上下文栈。cuCtxCreate() 会把新上下文压入栈顶。可以调用 cuCtxPopCurrent() 将上下文从主机线程上解绑。此时上下文处于“浮动”状态，可以作为当前上下文压入任意主机线程。cuCtxPopCurrent() 同时还会恢复之前的当前上下文（如果有的话）。每个上下文还维护一个使用计数。cuCtxCreate() 创建的上下文使用计数为 1。cuCtxAttach() 增加使用计数，cuCtxDetach() 减少使用计数。当调用 cuCtxDetach() 或 cuCtxDestroy() 使使用计数降为 0 时，上下文被销毁。driver API 与运行时是可互操作的，通过 cuDevicePrimaryCtxRetain() 可以从 driver API 访问由运行时管理的主上下文（见「运行时初始化」）。使用计数便于在同一上下文中运行的第三方编写的代码之间实现互操作。例如，如果加载了三个共用同一上下文的库，每个库都会调用 cuCtxAttach() 增加使用计数，并在用完该上下文后调用 cuCtxDetach() 减少使用计数。对大多数库来说，预期是应用程序在加载或初始化该库之前已经创建好上下文；这样应用程序就可以按自己的启发式方式创建上下文，而库只需在交给它的上下文上操作。那些希望创建自己上下文的库——它们的 API 使用者可能自己创建了上下文，也可能没有——则会像下图所示那样使用 cuCtxPushCurrent() 和 cuCtxPopCurrent()。

![Figure 23](figures/fig-23.png)

**图 23：** 库上下文管理


### 3.3.2 模块

模块是动态可加载的设备代码和数据包，类似于 Windows 中的 DLL，由 nvcc 输出（见「使用 NVCC 编译」）。所有符号的名称（包括函数、全局变量以及纹理或表面引用）都维护在模块作用域内，这样由不同第三方编写的模块就能在同一 CUDA 上下文中互操作。下面的代码示例加载一个模块并获取某个核函数的句柄：

```cpp
CUmodule cuModule;
cuModuleLoad(&cuModule, "myModule.ptx");
CUfunction myKernel;
cuModuleGetFunction(&myKernel, cuModule, "MyKernel");
```

下面的代码示例从 PTX 代码编译并加载一个新模块，同时解析编译错误：

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[3];
void* values[3];
char* PTXCode = "some PTX code";
char error_log[BUFFER_SIZE];
int err;
options[0] = CU_JIT_ERROR_LOG_BUFFER;
values[0] = (void*)error_log;
options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[1] = (void*)BUFFER_SIZE;
options[2] = CU_JIT_TARGET_FROM_CUCONTEXT;
values[2] = 0;
err = cuModuleLoadDataEx(&cuModule, PTXCode, 3, options, values);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
```

下面的代码示例从多段 PTX 代码编译、链接并加载一个新模块，同时解析链接错误和编译错误：

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[6];
void* values[6];
float walltime;
char error_log[BUFFER_SIZE], info_log[BUFFER_SIZE];
char* PTXCode0 = "some PTX code";
char* PTXCode1 = "some other PTX code";
CUlinkState linkState;
int err;
void* cubin;
size_t cubinSize;
options[0] = CU_JIT_WALL_TIME;
values[0] = (void*)&walltime;
options[1] = CU_JIT_INFO_LOG_BUFFER;
values[1] = (void*)info_log;
options[2] = CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES;
values[2] = (void*)BUFFER_SIZE;
```

```cpp
options[3] = CU_JIT_ERROR_LOG_BUFFER;
values[3] = (void*)error_log;
options[4] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[4] = (void*)BUFFER_SIZE;
options[5] = CU_JIT_LOG_VERBOSE;
values[5] = (void*)1;
cuLinkCreate(6, options, values, &linkState);
err = cuLinkAddData(linkState, CU_JIT_INPUT_PTX,
                    (void*)PTXCode0, strlen(PTXCode0) + 1, 0, 0, 0, 0);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
err = cuLinkAddData(linkState, CU_JIT_INPUT_PTX,
                    (void*)PTXCode1, strlen(PTXCode1) + 1, 0, 0, 0, 0);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
cuLinkComplete(linkState, &cubin, &cubinSize);
printf("Link completed in %fms. Linker Output:\n%s\n", walltime, info_log);
cuModuleLoadData(cuModule, cubin);
cuLinkDestroy(linkState);
```

通过使用多线程，可以加速模块链接/加载过程的某些部分，加载 cubin 时也不例外。下面的代码示例使用 CU_JIT_BINARY_LOADER_THREAD_COUNT 来加快模块加载速度。

```cpp
#define BUFFER_SIZE 8192
CUmodule cuModule;
CUjit_option options[3];
void* values[3];
char* cubinCode = "some cubin code";
char error_log[BUFFER_SIZE];
int err;
options[0] = CU_JIT_ERROR_LOG_BUFFER;
values[0] = (void*)error_log;
options[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
values[1] = (void*)BUFFER_SIZE;
options[2] = CU_JIT_BINARY_LOADER_THREAD_COUNT;
values[2] = 0; // 使用与机器上 CPU 数量相同的线程数
err = cuModuleLoadDataEx(&cuModule, cubinCode, 3, options, values);
if (err != CUDA_SUCCESS)
    printf("Link error:\n%s\n", error_log);
```

完整代码见 ptxjit CUDA 示例。


### 3.3.3 核函数执行

cuLaunchKernel() 以给定的执行配置启动一个核函数。参数可以按两种方式之一传递：或者是指针数组（cuLaunchKernel() 的倒数第二个参数），其中第 n 个指针对应第 n 个参数，并指向一块内存区域，参数将从该区域复制而来；或者作为额外选项之一（cuLaunchKernel() 的最后一个参数）传入。当参数以额外选项（CU_LAUNCH_PARAM_BUFFER_POINTER 选项）的方式传递时，它们以指向单个缓冲区的指针给出，在该缓冲区中，各参数被假定为已

按设备代码中各参数类型的对齐要求彼此正确偏移。设备代码中内置向量类型的对齐要求列于表 49。对于其他所有基本类型，设备代码中的对齐要求与主机代码中的对齐要求一致，因此可以用 __alignof() 获取。唯一的例外是主机编译器将 double 和 long long（在 64 位系统上还包括 long）按一个字边界而非两个字边界对齐时（例如使用 gcc 的编译选项 -mno-align-double），因为在设备代码中这些类型始终按两个字边界对齐。CUdeviceptr 是一种整数，但表示指针，因此其对齐要求为 __alignof(void*)。下面的代码示例使用一个宏（ALIGN_UP()）调整各参数的偏移以满足其对齐要求，并用另一个宏（ADD_TO_PARAM_BUFFER()）把各参数加入传给 CU_LAUNCH_PARAM_BUFFER_POINTER 选项的参数缓冲区。

```cpp
#define ALIGN_UP(offset, alignment) \
      (offset) = ((offset) + (alignment) - 1) & ~((alignment) - 1)
char paramBuffer[1024];
size_t paramBufferSize = 0;
#define ADD_TO_PARAM_BUFFER(value, alignment) \
    do { \
        paramBufferSize = ALIGN_UP(paramBufferSize, alignment); \
        memcpy(paramBuffer + paramBufferSize, \
               &(value), sizeof(value)); \
        paramBufferSize += sizeof(value); \
    } while (0)
int i;
ADD_TO_PARAM_BUFFER(i, __alignof(i));
float4 f4;
ADD_TO_PARAM_BUFFER(f4, 16); // float4 的对齐要求为 16
char c;
ADD_TO_PARAM_BUFFER(c, __alignof(c));
float f;
ADD_TO_PARAM_BUFFER(f, __alignof(f));
CUdeviceptr devPtr;
ADD_TO_PARAM_BUFFER(devPtr, __alignof(devPtr));
float2 f2;
ADD_TO_PARAM_BUFFER(f2, 8); // float2 的对齐要求为 8
void* extra[] = {
    CU_LAUNCH_PARAM_BUFFER_POINTER, paramBuffer,
    CU_LAUNCH_PARAM_BUFFER_SIZE, &paramBufferSize,
    CU_LAUNCH_PARAM_END
};
cuLaunchKernel(cuFunction,
               blockWidth, blockHeight, blockDepth,
               gridWidth, gridHeight, gridDepth,
               0, 0, 0, extra);
```

结构体的对齐要求等于其各字段对齐要求的最大值。包含内置向量类型、CUdeviceptr

或未对齐的 double 和 long long 的结构体，其对齐要求在设备代码与主机代码之间可能因此不同。这类结构体的填充方式也可能不同。例如，下面的结构体在主机代码中完全不做填充，但在设备代码中会在字段 f 之后填充 12 个字节，因为字段 f4 的对齐要求是 16。

```cpp
typedef struct {
    float f;
    float4 f4;
} myStruct;
```


### 3.3.4 运行时 API 与 driver API 之间的互操作

应用程序可以将运行时 API 代码与 driver API 代码混合使用。如果通过 driver API 创建了上下文并将其设为当前上下文，随后的运行时调用将使用该上下文，而不再新建一个。如果运行时已经初始化，可以使用 cuCtxGetCurrent() 获取初始化期间创建的上下文。该上下文可供随后的 driver API 调用使用。由运行时隐式创建的上下文称为主上下文（见「运行时初始化」）。它可以通过「主上下文管理」相关函数从 driver API 进行管理。设备内存可以使用任一 API 分配和释放。CUdeviceptr 可以转换为常规指针，反之亦然：

```cpp
CUdeviceptr devPtr;
float* d_data;
// 使用 driver API 分配
cuMemAlloc(&devPtr, size);
d_data = (float*)devPtr;
// 使用运行时 API 分配
cudaMalloc(&d_data, size);
devPtr = (CUdeviceptr)d_data;
```

特别地，这意味着使用 driver API 编写的应用程序可以调用使用运行时 API 编写的库（例如 cuFFT、cuBLAS 等）。参考手册中设备管理与版本管理各节的所有函数都可以互换使用。


## 3.4 多 GPU 编程系统

多 GPU 编程让应用程序能够通过利用多 GPU 系统所提供的更大的总运算性能、内存容量和内存带宽，突破单块 GPU 的问题规模与性能水平限制。CUDA 通过主机 API、driver 基础设施以及配套的 GPU 硬件技术支持多 GPU 编程：

- 主机线程的 CUDA 上下文管理
- 系统中所有处理器的统一内存寻址

- GPU 之间的点对点批量内存传输
- 细粒度的点对点 GPU 加载/存储内存访问
- 更高级的抽象和配套系统软件，例如 CUDA 进程间通信、使用 NCCL 的并行归约，以及借助 NVSHMEM 和 MPI 等 API 使用 NVLink 和/或 GPU-Direct RDMA 进行的通信

在最基础的层面上，多 GPU 编程要求应用程序并发管理多个活动的 CUDA 上下文、把数据分发到各块 GPU、在 GPU 上启动核函数以完成各自的工作，并进行通信或收集结果，以便应用程序对其进行处理。具体如何实现，取决于应用程序的算法、可用的并行性以及现有代码结构与合适的多 GPU 编程方式之间最有效的映射方式。最常见的多 GPU 编程方式包括：

- 单一主机线程驱动多块 GPU
- 多个主机线程，每个线程驱动自己的一块 GPU
- 多个单线程主机进程，每个进程驱动自己的一块 GPU
- 多个包含多个线程的主机进程，每个进程驱动自己的一块 GPU
- 通过 NVLink 互联的多节点集群，GPU 由运行在集群各节点上多个操作系统实例中的线程和进程驱动

GPU 可以通过设备内存之间的内存传输和对等访问相互通信，覆盖上面列出的各种多设备工作分配方式。高性能、低延迟的 GPU 通信需要查询并启用点对点 GPU 内存访问，并利用 NVLink 实现高带宽传输和设备间更细粒度的加载/存储操作。CUDA 统一虚拟寻址允许同一主机进程内的多块 GPU 相互通信，只需极少的额外步骤即可查询并启用高性能的点对点内存访问和传输，例如通过 NVLink。由不同主机进程管理的多块 GPU 之间的通信，则通过使用进程间通信（IPC）和虚拟内存管理（VMM）API 来支持。高级 IPC 概念和节点内 CUDA IPC API 的介绍见「进程间通信」一节。高级虚拟内存管理（VMM）API 同时支持节点内和跨节点 IPC，可在 Linux 和 Windows 操作系统上使用，并允许按每次分配的粒度控制内存缓冲区的 IPC 共享，如「虚拟内存管理」一节所述。对于 NVLink 结构上的 GPU，计算结构传输采取了不同的做法：它不像上述方式那样通过映射的虚拟地址访问对端内存，而是用一个逻辑端点 id 来命名一组资源、用该组内的某个偏移量来指定特定资源，并以显式的异步结构操作访问该资源。参见下面的「计算结构传输」。CUDA 本身提供了在一组 GPU（可能包含主机）内部实现集体操作所需的 API，但它自身并不提供高级的多 GPU 集体 API。多 GPU 集体操作由更高级抽象的 CUDA 通信库提供，例如 NCCL 和 NVSHMEM。


### 3.4.1 多设备上下文与执行管理

应用程序要使用多块 GPU，首先需要枚举可用的 GPU 设备，根据它们的硬件属3.4. 多 GPU 编程系统 177

性、CPU 亲和性以及与对等设备的连通性，从可用设备中适当选择，并为应用程序将使用的每个设备创建 CUDA 上下文。


#### 3.4.1.1 设备枚举

下面的代码示例展示了如何查询支持 CUDA 的设备数量、枚举每个设备并查询其属性。

```cpp
int deviceCount;
cudaGetDeviceCount(&deviceCount);
int device;
for (device = 0; device < deviceCount; ++device) {
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, device);
    printf("Device %d has compute capability %d.%d.\n",
           device, deviceProp.major, deviceProp.minor);
}
```


#### 3.4.1.2 设备选择

主机线程可以随时通过调用 cudaSetDevice() 设置当前操作的设备。设备内存分配和核函数启动都在当前设备上进行；流和事件则与当前设置的设备关联创建。在主机线程调用 cudaSetDevice() 之前，当前设备默认为设备 0。下面的代码示例说明了设置当前设备如何影响后续的内存分配和核函数执行操作。

```cpp
size_t size = 1024 * sizeof(float);
cudaSetDevice(0); // 将设备 0 设为当前设备
float* p0;
cudaMalloc(&p0, size); // 在设备 0 上分配内存
MyKernel<<<1000, 128>>>(p0); // 在设备 0 上启动核函数
cudaSetDevice(1); // 将设备 1 设为当前设备
float* p1;
cudaMalloc(&p1, size); // 在设备 1 上分配内存
MyKernel<<<1000, 128>>>(p1); // 在设备 1 上启动核函数
```


#### 3.4.1.3 多设备流、事件与内存拷贝行为

如果核函数启动被发往一个未与当前设备关联的流，该启动将失败，如下面的代码示例所示。

```cpp
cudaSetDevice(0); // 将设备 0 设为当前设备
cudaStream_t s0;
cudaStreamCreate(&s0); // 在设备 0 上创建流 s0
MyKernel<<<100, 64, 0, s0>>>(); // 在设备 0 的 s0 中启动核函数
cudaSetDevice(1); // 将设备 1 设为当前设备
cudaStream_t s1;
cudaStreamCreate(&s1); // 在设备 1 上创建流 s1
MyKernel<<<100, 64, 0, s1>>>(); // 在设备 1 的 s1 中启动核函数
```

```cpp
// 这次核函数启动将失败，因为流 s0 未与设备 1 关联：
MyKernel<<<100, 64, 0, s0>>>(); // 在设备 1 的 s0 中启动核函数
```

即使内存拷贝被发往一个未与当前设备关联的流，它也会成功。如果输入事件与输入流关联到不同设备，cudaEventRecord() 将失败。如果两个输入事件关联到不同设备，cudaEventElapsedTime() 将失败。即使输入事件关联的设备与当前设备不同，cudaEventSynchronize() 和 cudaEventQuery() 仍会成功。即使输入流与输入事件关联到不同设备，cudaStreamWaitEvent() 仍会成功。因此，可以用 cudaStreamWaitEvent() 来实现多个设备之间的同步。每个设备都有自己的默认流，因此发往某个设备默认流的命令相对于发往其他任何设备默认流的命令，可能会乱序执行或并发执行。

3.4.2. 多设备点对点传输与内存

访问


#### 3.4.2.1 点对点内存传输

CUDA 可以在设备之间执行内存传输，并且在可以点对点访问内存时会利用专用拷贝引擎和 NVLink 硬件来最大化性能。cudaMemcpy 可以配合拷贝类型 cudaMemcpyDeviceToDevice 或 cudaMemcpyDefault 使用。否则，拷贝必须使用 cudaMemcpyPeer()、cudaMemcpyPeerAsync()、cudaMemcpy3DPeer() 或 cudaMemcpy3DPeerAsync() 来执行，如下面的代码示例所示。

```cpp
cudaSetDevice(0); // 将设备 0 设为当前设备
float* p0;
size_t size = 1024 * sizeof(float);
cudaMalloc(&p0, size); // 在设备 0 上分配内存
cudaSetDevice(1); // 将设备 1 设为当前设备
float* p1;
cudaMalloc(&p1, size); // 在设备 1 上分配内存
cudaSetDevice(0); // 将设备 0 设为当前设备
MyKernel<<<1000, 128>>>(p0); // 在设备 0 上启动核函数
cudaSetDevice(1); // 将设备 1 设为当前设备
cudaMemcpyPeer(p1, 1, p0, 0, size); // 将 p0 拷贝到 p1
MyKernel<<<1000, 128>>>(p1); // 在设备 1 上启动核函数
```

在两个不同设备的内存之间进行的拷贝（在隐式 NULL 流中）：

- 在发往任一设备的所有先前命令都完成之前不会开始，并且
- 在拷贝之后发往任一设备的任何命令（见「异步执行」）开始之前会运行到结束。

与流的正常行为一致，两个设备内存之间的异步拷贝可以与另一个流中的拷贝或核函数重叠执行。如果两个设备之间启用了点对点访问（例如如「点对点内存访问」一节所述），那么这两个设备之间的点对点内存拷贝就不再需要经由主机中转，因此速度更快。


#### 3.4.2.2 点对点内存访问

取决于系统属性，具体来说是 PCIe 和/或 NVLink 拓扑，设备能够寻址彼此的内存（即在一个设备上执行的核函数可以解引用指向另一个设备内存的指针）。如果 cudaDeviceCanAccessPeer() 对指定设备返回 true，则两个设备之间支持点对点内存访问。必须通过调用 cudaDeviceEnablePeerAccess() 在两个设备之间启用点对点内存访问，如下面的代码示例所示。在未启用 NVSwitch 的系统上，每个设备最多可支持系统范围内 8 个对等连接。两个设备使用统一的虚拟地址空间（见「统一虚拟地址空间」），因此可以用同一个指针寻址两个设备的内存，如下面的代码示例所示。

```cpp
cudaSetDevice(0); // 将设备 0 设为当前设备
float* p0;
size_t size = 1024 * sizeof(float);
cudaMalloc(&p0, size); // 在设备 0 上分配内存
MyKernel<<<1000, 128>>>(p0); // 在设备 0 上启动核函数
cudaSetDevice(1); // 将设备 1 设为当前设备
cudaDeviceEnablePeerAccess(0, 0); // 启用与设备 0 的
                                    // 点对点访问
// 在设备 1 上启动核函数
// 这次核函数启动可以访问设备 0 上地址为 p0 的内存
MyKernel<<<1000, 128>>>(p0);
```

**注意**

使用 cudaDeviceEnablePeerAccess() 启用对等内存访问时，会全局作用于对等设备上此前和此后的所有 GPU 内存分配。通过 cudaDeviceEnablePeerAccess() 启用对某个设备的对等访问，会给该对等设备上的设备内存分配操作带来运行时开销，因为必须让这些分配立即对当前设备以及其他同样拥有访问权限的对等设备可访问，这会增加一项随对等设备数量增长而放大的额外开销。相比为所有设备内存分配启用对等内存访问，更具可扩展性的替代方案是使用 CUDA 虚拟内存管理 API，只在需要时于分配时刻显式地分配可被对等访问的内存区域。通过在内存分配期间显式请求对等可访问性，不可被对等访问的分配不会受到运行时开销的影响，而可被对等访问的数据结构也能被正确界定作用域，从而改善软件调试与可靠性（见 ref::virtual-memory-management）。


#### 3.4.2.3 点对点内存一致性

必须使用同步操作来保证跨多个设备分布的网格中并发执行线程对内存访问的顺序性与正确性。跨设备同步的线程工作在 thread_scope_system 同步作用域下操作。同样，内存操作也落在 thread_scope_system 内存同步域内。当只有一个 GPU 在访问某个对象时，CUDA 原子函数可以在对等设备内存中的对象上执行读-改-写操作。对等原子性的要求与限制见「CUDA 内存模型」中关于原子性要求的讨论。


#### 3.4.2.4 多设备管理内存

在支持点对点的多 GPU 系统上可以使用管理内存。关于多设备并发访问管理内存的详细要求，以及用于 GPU 独占访问管理内存的 API，见「多 GPU」一节。


#### 3.4.2.5 主机 IOMMU 硬件、PCI 访问控制服务与虚拟机

具体在 Linux 上，CUDA 和显示驱动程序不支持启用 IOMMU 的裸机 PCIe 点对点内存传输。但 CUDA 和显示驱动程序支持通过虚拟机直通使用 IOMMU。在裸机系统上运行 Linux 时必须禁用 IOMMU，以防止设备内存被静默损坏。反之，对于虚拟机，应启用 IOMMU 并使用 VFIO 驱动进行 PCIe 直通。在 Windows 上不存在上述 IOMMU 限制。另见「在 64 位平台上分配 DMA 缓冲区」。此外，在支持 IOMMU 的系统上可以启用 PCI 访问控制服务（ACS）。PCI ACS 特性会把所有 PCIe 点对点流量都重定向经过 CPU 根复合体，由于整体二分带宽下降，这可能造成显著的性能损失。


#### 3.4.2.6 计算结构传输

点对点内存访问是通过发起进程所预留并映射的虚拟地址来访问对端分配的内存的。对于大型 NVLink 结构，计算结构传输提供了另一种方式：它用一个逻辑端点 id 来命名对端、用偏移量来命名被访问的资源，而不是用映射地址。它面向通信库和高级应用，其说明见「计算结构传输」。

## 3.5 CUDA 功能概览

本编程指南的第 1 至 3 章介绍了 CUDA 与 GPU 编程，从概念和简单代码示例两个层面覆盖了基础主题。本指南第 4 部分中介绍各项具体 CUDA 功能的各章节，假定读者已掌握本指南第 1 至 3 章所涉及的概念。CUDA 拥有许多适用于不同问题的功能，但并非所有功能都适用于每一种使用场景。本章旨在逐一介绍这些功能，并说明其预期用途以及它们可能有助于解决哪类问题。这些功能大致按其意图解决的问题类型归入若干类别。有些功能（如 CUDA graphs）可能同时属于多个类别。第 4 章将更完整地介绍这些 CUDA 功能。


### 3.5.1 提升核函数性能

本节概述的各项功能旨在帮助核函数开发者充分发挥其核函数的性能。


#### 3.5.1.1 异步屏障

异步屏障在第 3.2.4.2 节中引入，它允许对线程之间的同步进行更细致的控制。异步屏障将屏障的到达与等待分离开来。这使应用程序在等待其他线程到达期间，可以执行不依赖该屏障的工作。异步屏障可以针对不同的线程作用域进行指定。关于异步屏障的完整细节参见第 4.11 节。


#### 3.5.1.2 异步数据复制与张量内存加速器（TMA）

在 CUDA 核函数代码的语境下，异步数据复制是指在继续执行计算的同时，在共享内存与 GPU DRAM 之间移动数据的能力。这不应与 CPU 与 GPU 之间的异步内存复制相混淆。该功能利用了异步屏障。第 4.13 节详细介绍了异步复制的使用。


#### 3.5.1.3 流水线

流水线是一种对工作进行分级处理、并协调多缓冲区生产者—消费者模式的机制，通常用于将计算与异步数据复制重叠执行。第 4.12 章给出了在 CUDA 中使用流水线的细节和示例。


#### 3.5.1.4 使用集群启动控制实现工作窃取

工作窃取是一种在负载不均衡的工作场景中维持利用率的技术，已完成自身工作的执行者可以从其他执行者那里「窃取」任务。集群启动控制是计算能力 10.0（Blackwell）引入的一项特性，它让核函数能够直接控制在途线程块的调度，从而实时适应不均衡的工作负载。线程块可以取消另一个尚未启动的线程块或集群的启动，认领其索引，并立即开始执行被窃取的工作。这种工作窃取流程使 SM 保持繁忙，在数据或运行时出现波动时缩短空闲时间——在不依赖硬件调度器单独处理的前提下实现更细粒度的负载均衡。第 4.14 节提供了如何使用该功能的细节。


### 3.5.2 降低延迟

本节概述的各项功能都有一个共同主题，即旨在减少某种类型的延迟，尽管不同功能所针对的延迟类型并不相同。总的来说，它们关注的是核函数启动层级或更高层级的延迟。核函数内部的 GPU 内存访问延迟不在这里所讨论的延迟之列。


#### 3.5.2.1 绿色上下文

绿色上下文（也称为执行上下文）是一项 CUDA 功能的名称，它使程序能够创建只在一台 GPU 的部分 SM 上执行工作的 CUDA 上下文。默认情况下，核函数启动的线程块会被分派到 GPU 内任意能够满足该核函数资源需求的 SM 上。有大量因素会影响哪些 SM 能够执行某个线程块，包括但不限于：共享内存用量、寄存器用量、集群的使用，以及线程块中的线程总数。

执行上下文允许将核函数启动到一个专门创建的上下文中，从而进一步限制可执行该核函数的 SM 数量。重要的是，当程序创建了一个使用某些 SM 的绿色上下文时，GPU 上的其他上下文不会把这些 SM 调度给线程块。这包括主上下文，即 CUDA 运行时所使用的默认上下文。这样便可以将这些 SM 保留给高优先级或对延迟敏感的工作负载。第 4.7 节给出了绿色上下文使用的完整细节。


#### 3.5.2.2 局部性域

局部性域是 GPU 内存与 SM 的一个子集。在拥有多个局部性域的 GPU 上，将内存分配到特定局部性域中，然后在一个仅包含同一局部性域内 SM 的绿色上下文中执行使用该内存的核函数，可能会有所裨益。局部性域是一项性能特性：未对内存或计算进行本地化的 CUDA 代码仍能正确执行。第 1.2.3.2 节介绍了局部性域背后的概念，第 4.8 节则给出了如何确定 GPU 拥有多少个局部性域、如何将内存分配到特定局部性域，以及如何创建一个仅含该同一局部性域内 SM 的绿色上下文的更多信息。


#### 3.5.2.3 流序内存分配

流序内存分配器允许程序将 GPU 内存的分配与释放按序排入 CUDA 流中。与立即执行的 cudaMalloc 和 cudaFree 不同，cudaMallocAsync 和 cudaFreeAsync 会把内存分配或释放操作插入到 CUDA 流中。第 4.3 节涵盖了这些 API 的全部细节。


#### 3.5.2.4 CUDA Graphs

CUDA graphs 让应用程序能够指定一系列 CUDA 操作（如核函数启动或内存复制）以及这些操作之间的依赖关系，从而使其能在 GPU 上高效执行。通过使用 CUDA 流可以获得类似的行为；事实上，创建 graph 的机制之一称为流捕获，它能把流上的操作录制到 CUDA graph 中。也可以使用 CUDA graphs API 创建 graph。graph 一旦创建，即可被实例化并多次执行。这对于指定需要重复执行的工作负载很有用。graph 在降低调用 CUDA 操作所涉及的 CPU 启动开销方面带来一些性能收益，同时也使得只有在预先指定整个工作负载时才可用的优化成为可能。第 4.2 节描述并演示了如何使用 CUDA graphs。


#### 3.5.2.5 程序化依赖启动

程序化依赖启动是一项 CUDA 功能，它允许依赖型核函数（即依赖先前核函数输出的核函数）在其依赖的主核函数完成之前就开始执行。依赖型核函数可以先执行初始化代码和无关工作，直到需要主核函数的数据时再阻塞。主核函数可以在依赖型核函数所需的数据就绪时发出信号，从而释放依赖型核函数继续执行。这使得两个核函数之间能够产生一定的重叠，有助于在尽量缩短关键数据路径延迟的同时保持较高的 GPU 利用率。第 4.5 节介绍了程序化依赖启动。


#### 3.5.2.6 细粒度同步

细粒度同步使消费者核函数能够通过检查数据本身来判定生产者核函数的数据是否就绪，具体做法是查找生产者绝不会写入的哨兵值。在计算能力 10.7 的设备上，从全局内存到共享内存的批量异步复制可以在复制数据的同时完成此项检查。该复制通过一个以 `layout::v1` 格式初始化的共享内存屏障来报告结果，只有在未发现哨兵值时其条件阶段才会完成。第 4.6 节描述了该协议及其使用 TMA 数据有效性报告的实现方式。承载数据的缓冲区会先用哨兵值填充，并且每一部分数据一旦不再持有哨兵值即视为就绪。因此，每个消费者线程块可以在其输入被写入后立即使用，而无需标志位，也无需等待生产者网格完成。作为交换，缓冲区在每次使用前都必须用哨兵值初始化，且生产者必须遵循一小组规则。该收益取决于两个核函数同时运行，例如配合程序化依赖启动使用时。在使用程序化依赖启动的情况下，消费者仍会调用 cudaGridDependencySynchronize()，但可以在使用完自身输入之后再进行该调用。


#### 3.5.2.7 延迟加载

延迟加载是一项功能，它允许控制 JIT 编译器在应用程序启动时的工作方式。如果应用程序包含许多需要从 PTX JIT 编译为 cubin 的核函数，而所有核函数都作为应用程序启动的一部分进行 JIT 编译，则可能会经历较长的启动时间。默认行为是模块在被需要之前不会被编译。这一点可通过使用环境变量来改变，详见第 4.9 节。


### 3.5.3 功能性特性

这里描述的各项功能有一个共同特点，即它们旨在提供额外的能力或功能。


#### 3.5.3.1 扩展 GPU 内存

扩展 GPU 内存是 NVLink-C2C 连接系统中提供的一项特性，它使 GPU 能够高效访问系统内的全部内存。关于 EGM 的详细内容参见第 4.20 节。


#### 3.5.3.2 动态并行

CUDA 应用程序最常见的做法是从运行在 CPU 上的代码中启动核函数。也可以从运行在 GPU 上的核函数中创建新的核函数调用。这一特性称为 CUDA 动态并行。第 4.21 节介绍了从运行在 GPU 上的代码中创建新的 GPU 核函数启动的细节。


### 3.5.4 CUDA 互操作


#### 3.5.4.1 CUDA 与其他 API 的互操作

除 CUDA 之外，还有其他在 GPU 上运行代码的机制。GPU 最初正是为加速计算机图形而构建的，图形应用程序使用自己的一套 API，例如 Direct3D 和 Vulkan。应用程序可能希望使用其中一种图形 API 进行 3D 渲染，同时在 CUDA 中进行计算。CUDA 提供了在 CUDA 上下文与 3D API 所用 GPU 上下文之间交换存放在 GPU 上的数据的机制。例如，应用程序可以使用 CUDA 执行仿真，然后使用 3D API 创建结果的可视化。其实现方式是让某些缓冲区在 CUDA 和图形 API 中都变得可读和/或可写。

那些使缓冲区能够与图形 API 共享的机制，同样用于与通信机制共享缓冲区，从而在多节点环境中实现快速的 GPU 间直接通信。第 4.22 节描述了 CUDA 如何与其他 GPU API 互操作，以及如何在 CUDA 与其他 API 之间共享数据，并为若干不同的 API 提供了具体示例。


#### 3.5.4.2 进程间通信

对于规模非常大的计算，通常会使用多块 GPU 协同工作，以利用更多的内存和计算资源共同处理一个问题。在单个系统内，或用集群计算术语所说的单个节点内，多块 GPU 可以在同一个主机进程中同时使用。这一点在第 3.4 节中已有描述。使用跨越单台或多台计算机的独立主机进程也十分常见。当多个进程协同工作时，它们之间的通信称为进程间通信。CUDA 进程间通信（CUDA IPC）提供了在不同进程之间共享 GPU 缓冲区的机制。第 4.17 节解释并演示了如何使用 CUDA IPC 在不同主机进程之间进行协调和通信。


### 3.5.5 细粒度控制


#### 3.5.5.1 虚拟内存管理

如第 2.6.1 节所述，系统中的所有 GPU 与 CPU 内存共享同一个统一的虚拟地址空间。大多数应用程序可以使用 CUDA 提供的默认内存管理，无需改变其行为。然而，对于有需要的使用者，CUDA driver API 提供了对该虚拟内存空间布局的高级而精细的控制。这主要适用于控制缓冲区在多 GPU 之间（无论是在同一系统内还是跨多个系统）共享时的行为。第 4.18 节介绍了 CUDA driver API 提供的各项控制、它们的工作方式，以及开发者在何种情况下会发现它们更具优势。


#### 3.5.5.2 计算互联结构传输

第 4.19 节描述了一种以资源为中心的模型，用于在 NVLink fabric 上发起由 GPU 驱动的数据移动；在该模型中，对端由逻辑端点 id 和偏移量来命名，而不是由已映射的虚拟地址来命名。该特性面向编写通信原语的开发者；当 NCCL Device API 或 NVSHMEM 契合其通信模式时，应用程序应优先选用二者之一。


#### 3.5.5.3 驱动入口点访问

驱动入口点访问是指自 CUDA 11.3 起，能够获取 CUDA Driver API 和 CUDA Runtime API 的函数指针的能力。它还允许开发者获取特定驱动函数变体的函数指针，以及访问比 CUDA toolkit 中所提供版本更新的驱动程序中的驱动函数。第 4.23 节介绍了驱动入口点访问。


#### 3.5.5.4 错误日志管理

错误日志管理提供了用于处理和记录 CUDA API 错误的实用工具。设置单个环境变量 CUDA_LOG_FILE 即可将 CUDA 错误直接捕获到 stderr、stdout 或文件中。错误日志管理还使应用程序能够注册一个回调，在 CUDA 遇到错误时触发。第 4.10 节提供了关于错误日志管理的更多细节。
