# 4 CUDA 功能

## 4.1 统一内存

本节说明可用的各类统一内存范式的详细行为与用法。此前关于统一内存的章节展示了如何判定适用哪种统一内存范式，并对每一种作了简要介绍。如前所述，统一内存编程有四种范式：

- 对显式管理内存分配的完整支持
- 对所有分配的完整支持（软件一致性）
- 对所有分配的完整支持（硬件一致性）
- 有限的统一内存支持

涉及完整统一内存支持的前三种范式在行为与编程模型上非常相似，在「具有完整 CUDA 统一内存支持的设备上的统一内存」一节中介绍，并会标出差异。最后一种范式——统一内存支持有限——在「Windows、WSL 与 Tegra 上的统一内存」一节中详细讨论。

4.1.1. 具有完整 CUDA 统一

内存支持的设备上的统一内存 这些系统包括硬件一致的内存系统，例如 NVIDIA Grace Hopper，以及启用了异构内存管理（Heterogeneous Memory Management，HMM）的现代 Linux 系统。HMM 是一种基于软件的内存管理系统，提供与硬件一致内存系统相同的编程模型。Linux HMM 需要 Linux 内核版本 6.1.24+、6.2.11+ 或 6.3+，计算能力 7.5 或更高的设备，以及安装了 Open Kernel Modules 的 CUDA 驱动版本 535+。

**注意**

我们将 CPU 与 GPU 共用合并页表的系统称为硬件一致系统。CPU 与 GPU 各自拥有独立页表的系统称为软件一致系统。诸如 NVIDIA Grace Hopper 之类的硬件一致系统为 CPU 与 GPU 提供逻辑上合并的页表，参见「CPU 与 GPU 页表：硬件一致性与软件一致性」。以

下内容仅适用于硬件一致系统：

- 访问计数器迁移


#### 4.1.1.1 统一内存：深入示例

具有完整 CUDA 统一内存支持的系统（参见表「统一内存范式概览」）允许设备访问与之交互的主机进程所拥有的任意内存。本节展示若干高级用例，使用一个简单地将输入字符数组的前 8 个字符打印到标准输出流的核函数：

```cpp
__global__ void kernel(const char* type, const char* data) {
  static const int n_char = 8;
  printf("%s - first %d characters: '", type, n_char);
  for (int i = 0; i < n_char; ++i) printf("%c", data[i]);
  printf("'\n");
}
```

以下各标签页展示了如何用系统分配的内存调用该核函数的多种方式：

Malloc

```cpp
void test_malloc() {
  const char test_string[] = "Hello World";
  char* heap_data = (char*)malloc(sizeof(test_string));
  strncpy(heap_data, test_string, sizeof(test_string));
  kernel<<<1, 1>>>("malloc", heap_data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  free(heap_data);
}
```

管理内存

```cpp
void test_managed() {
  const char test_string[] = "Hello World";
  char* data;
  cudaMallocManaged(&data, sizeof(test_string));
  strncpy(data, test_string, sizeof(test_string));
  kernel<<<1, 1>>>("managed", data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  cudaFree(data);
}
```

栈变量

```cpp
void test_stack() {
  const char test_string[] = "Hello World";
  kernel<<<1, 1>>>("stack", test_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
```

```cpp
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

文件作用域静态变量

```cpp
void test_static() {
  static const char test_string[] = "Hello World";
  kernel<<<1, 1>>>("static", test_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

全局作用域变量

```cpp
const char global_string[] = "Hello World";
void test_global() {
  kernel<<<1, 1>>>("global", global_string);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
```

全局作用域 extern 变量

```cpp
// 在单独的文件中声明，见下文
extern char* ext_data;
void test_extern() {
  kernel<<<1, 1>>>("extern", ext_data);
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
}
/** 这可以是一个非 CUDA 文件 */
char* ext_data;
static const char global_string[] = "Hello World";
void __attribute__ ((constructor)) setup(void) {
  ext_data = (char*)malloc(sizeof(global_string));
  strncpy(ext_data, global_string, sizeof(global_string));
}
void __attribute__ ((destructor)) tear_down(void) {
  free(ext_data);
}
```

请注意，对于 extern 变量，它可能由一个完全不与 CUDA 交互的第三方库声明并拥有与管理其内存。还请注意，栈变量以及文件作用域与全局作用域变量只能通过指针被 GPU 访问。在本具体示例中，这一点很方便，因为字符数组

已经声明为指针：const char*。然而，请考虑下面这个带有全局作用域整数的示例：

```cpp
// 该变量在全局作用域声明
int global_variable;
__global__ void kernel_uncompilable() {
  // 这会导致编译错误：全局（__host__）变量不得
  // 从 __device__ / __global__ 代码中访问
  printf("%d\n", global_variable);
}
// 在 pageableMemoryAccess 设为 1 的系统上，我们可以访问
// 全局变量的地址。下面的核函数将该地址作为参数
__global__ void kernel(int* global_variable_addr) {
  printf("%d\n", *global_variable_addr);
}
int main() {
  kernel<<<1, 1>>>(&global_variable);
  ...
  return 0;
}
```

在上面的示例中，我们需要确保将指向全局变量的指针传给核函数，而不是在核函数中直接访问该全局变量。这是因为没有 `__managed__` 说明符的全局变量默认被声明为仅 `__host__`，因此截至目前大多数编译器不允许在设备代码中直接使用这些变量。


#### 4.1.1.1.1 文件支持的统一内存

由于具有完整 CUDA 统一内存支持的系统允许设备访问主机进程所拥有的任意内存，它们可以直接访问文件支持的内存。这里我们展示上一节初始示例的修改版本，使用文件支持的内存以便从 GPU 打印一个字符串，该字符串直接从输入文件读取。在下面的示例中，内存由物理文件支持，但该示例同样适用于内存支持的文件。

```cpp
__global__ void kernel(const char* type, const char* data) {
  static const int n_char = 8;
  printf("%s - first %d characters: '", type, n_char);
  for (int i = 0; i < n_char; ++i) printf("%c", data[i]);
  printf("'\n");
}
void test_file_backed() {
  int fd = open(INPUT_FILE_NAME, O_RDONLY);
  ASSERT(fd >= 0, "Invalid file handle");
  struct stat file_stat;
  int status = fstat(fd, &file_stat);
  ASSERT(status >= 0, "Invalid file stats");
  char* mapped = (char*)mmap(0, file_stat.st_size, PROT_READ, MAP_PRIVATE, fd,
```

,→ 0);

```cpp
ASSERT(mapped != MAP_FAILED, "Cannot map file into memory");
kernel<<<1, 1>>>("file-backed", mapped);
```

```cpp
  ASSERT(cudaDeviceSynchronize() == cudaSuccess,
    "CUDA failed with '%s'", cudaGetErrorString(cudaGetLastError()));
  ASSERT(munmap(mapped, file_stat.st_size) == 0, "Cannot unmap file");
  ASSERT(close(fd) == 0, "Cannot close file");
}
```

请注意，在不具备 hostNativeAtomicSupported 属性的系统上（参见「主机原生原子操作」），包括启用了 Linux HMM 的系统，对文件支持内存的原子访问不受支持。


#### 4.1.1.1.2 使用统一内存的进程间通信（IPC）

**注意**

截至目前，将 IPC 与统一内存一起使用可能对性能有显著影响。许多应用程序更倾向于每个进程管理一块 GPU，但仍需要使用统一内存（例如用于超额订阅），并从其多块 GPU 访问它。CUDA IPC（参见「进程间通信」）不支持管理内存：此类内存的句柄不得通过本节讨论的任何机制共享。在具有完整 CUDA 统一内存支持的系统上，系统分配的内存具备 IPC 能力。一旦对系统分配内存的访问已与其他进程共享，适用的编程模型相同，类似于「文件支持的统一内存」。关于在 Linux 下创建具备 IPC 能力的系统分配内存的各种方式，参见以下参考：

- 带 MAP_SHARED 的 mmap
- POSIX IPC API
- Linux memfd_create 。

请注意，无法使用此技术在不同主机及其设备之间共享内存。


#### 4.1.1.2 性能调优

为了用统一内存获得良好性能，重要的是：

- 理解你的系统上分页如何工作，以及如何避免不必要的缺页
- 理解使你能够将数据保持在访问处理器本地的各种机制
- 考虑按你的系统的内存传输粒度来调优应用程序。

作为一般建议，性能提示（参见「性能提示」）可能带来性能改进，但错误使用它们可能使性能低于默认行为。还请注意，任何提示在主机上都有相关的性能成本，因此有用的提示至少必须把性能改进到足以抵消该成本。


#### 4.1.1.2.1 内存分页与页大小

为了更好地理解统一内存的性能影响，理解虚拟寻址、内存页与页大小很重要。本小节试图定义所有必要术语，并解释为何分页对性能很重要。当前所有支持统一内存的系统都使用虚拟地址空间：这意味着应用程序使用的内存地址表示一个虚拟位置，该位置可能映射到内存实际驻留的物理位置。当前所有受支持的处理器（包括 CPU 与 GPU）还额外使用内存分页。由于所有系统都使用虚拟地址空间，存在两类内存页：

- 虚拟页：这表示操作系统按进程跟踪的一块固定大小的连续虚拟内存，可映射到物理内存。请注意虚拟页与映射相关联：例如，同一个虚拟地址可能使用不同的页大小映射到物理内存。
- 物理页：这表示处理器的主内存管理单元（Memory Management Unit，MMU）所支持、并可向其中映射虚拟页的一块固定大小的连续内存。

当前，所有 x86_64 CPU 使用默认物理页大小 4KiB。Arm CPU 支持多种物理页大小——4KiB、16KiB、32KiB 与 64KiB——取决于具体的 CPU。最后，NVIDIA GPU 支持多种物理页大小，但更偏好 2MiB 或更大的物理页。请注意这些大小在未来硬件中可能会变化。虚拟页的默认页大小通常对应于物理页大小，但应用程序可以使用不同的页大小，只要操作系统与硬件支持。通常，受支持的虚拟页大小必须是 2 的幂，并且是物理页大小的倍数。跟踪虚拟页到物理页映射的逻辑实体将称为页表，而给定虚拟大小的给定虚拟页到物理页的每一次映射称为页表项（Page Table Entry，PTE）。所有受支持的处理器都为页表提供专用缓存，以加速虚拟地址到物理地址的转换。这些缓存称为旁路转换缓冲（Translation Lookaside Buffers，TLB）。对应用程序的性能调优有两个重要方面：

- 虚拟页大小的选择，
- 系统是为 CPU 与 GPU 提供合并页表，还是为每个 CPU 与 GPU 分别提供独立页表。


#### 4.1.1.2.1.1 选择合适的页大小

一般而言，较小的页大小导致较少的（虚拟）内存碎片但更多的 TLB 未命中，而较大的页大小导致更多的内存碎片但更少的 TLB 未命中。此外，与较小页大小相比，较大页大小的内存迁移通常更昂贵，因为我们通常迁移完整的内存页。这可能在使用大页大小的应用程序中造成更大的延迟尖峰。关于缺页的更多细节亦见下一节。性能调优的一个重要方面是：相对于 CPU，GPU 上的 TLB 未命中通常显著更昂贵。这意味着，如果 GPU 线程频繁访问使用足够小页大小映射的统一内存中的随机位置，与使用足够大页大小映射的统一内存上的相同访问相比，可能会显著更慢。虽然 CPU 线程随机访问使用小页大小映射的大片内存区域时也可能出现类似效应，但减速不那么明显，这意味着应用程序可能希望在这种减速与更少的内存碎片之间权衡。

请注意，一般而言，应用程序不应针对给定处理器的物理页大小调优其性能，因为物理页大小会随硬件而变化。上述建议仅适用于虚拟页大小。


#### 4.1.1.2.1.2 CPU 与 GPU 页表：硬件一致性与软件一致性

诸如 NVIDIA Grace Hopper 之类的硬件一致系统为 CPU 与 GPU 提供逻辑上合并的页表。这一点很重要，因为为了从 GPU 访问系统分配的内存，GPU 使用由 CPU 为所请求内存创建的页表项。如果该页表项使用默认的 CPU 页大小 4KiB 或 64KiB，对大片虚拟内存区域的访问将造成显著的 TLB 未命中，从而造成显著减速。另一方面，在 CPU 与 GPU 各自拥有逻辑页表的软件一致系统上，应考虑不同的性能调优方面：为了保证一致性，这些系统通常在处理器访问映射到另一处理器物理内存中的内存地址时使用缺页。此类缺页意味着：

- 需要确保当前拥有该页的处理器（物理页当前驻留之处）不能再访问该页，方法是删除页表项或更新它。
- 需要确保请求访问的处理器可以访问该页，方法是创建新的页表项或更新现有项，使其变为有效/活动。
- 支持该虚拟页的物理页必须被移动/迁移到请求访问的处理器：这可能是昂贵的操作，工作量与页大小成正比。

总体而言，在 CPU 与 GPU 线程对同一内存页进行频繁并发访问的情况下，硬件一致系统相比软件一致系统提供显著的性能收益：

- 更少的缺页：这些系统不需要用缺页来模拟一致性或迁移内存，
- 更少的争用：这些系统在 cache-line 粒度上一致，而不是在页大小粒度上，也就是说，当多个处理器在一条 cache line 内争用时，只交换该 cache line，它远小于最小页大小；而当不同处理器访问同一页内的不同 cache-line 时，则没有争用。

这会影响以下场景的性能：

- 从 CPU 与 GPU 并发地对同一地址进行原子更新
- 从 CPU 线程向 GPU 线程发信号，或反之。


#### 4.1.1.2.1.3 混合硬件与软件一致性

某些具有硬件一致性的系统（例如 NVIDIA DGX Station）也支持安装独立的、非一致的 GPU 硬件。来自硬件一致 GPU 的访问将继续使用「CPU 与 GPU 页表：硬件一致性与软件一致性」中所述的基于硬件的一致性，而来自独立 GPU 的访问将使用基于软件的一致性。统一地址空间的共享在这两类 GPU 之间是允许的。这会导致基于访问 GPU 的不同性能与迁移行为。特别是，来自软件一致 GPU 的访问将有更多缺页与内存迁移，而来自硬件一致 GPU 的访问将较少缺页，并在可能时进行远程映射。为获得最佳性能，两块 GPU 之间的数据共享应加以限制，或通过显式复制完成。或者，应采取诸如调用 cudaMemAdviseSetPreferredLocation 等步骤，以确4.1. 统一内存 193

保频繁共享的数据在物理上保持驻留在 CPU 或一致 GPU 内存中，因为默认情况下访问软件一致内存需要缺页并迁移数据。在混合一致性系统上，cudaHostRegister 及其他主机内存访问 API 对软件一致 GPU 的行为也会改变。软件一致 GPU 在混合一致性系统上不使用固定映射，而是使用 CPU 页表的软件镜像。这意味着某些 GPU 访问可能会缺页，而在非混合一致性系统上它们不会缺页，尽管此类缺页很少见，且应仅在内存压力下发生。


#### 4.1.1.2.2 从主机直接访问统一内存

某些设备在硬件上支持主机对驻留在 GPU 上的统一内存进行一致的读、写与原子访问。这些设备的属性 cudaDevAttrDirectManagedMemAccessFromHost 设为 1。请注意，所有硬件一致系统对经 NVLink 连接的设备都将此属性设为该值。在这些系统上，主机可直接访问 GPU 驻留内存，而无需缺页与数据迁移。请注意，对于 CUDA 管理内存，需要使用位置类型为 cudaMemLocationTypeHost 的 cudaMemAdviseSetAccessedBy 提示，才能启用这种无缺页的直接访问，见下面的示例。

系统分配器

```cpp
__global__ void write(int *ret, int a, int b) {
  ret[threadIdx.x] = a + b + threadIdx.x;
}
__global__ void append(int *ret, int a, int b) {
  ret[threadIdx.x] += a + b + threadIdx.x;
}
void test_malloc() {
  int *ret = (int*)malloc(1000 * sizeof(int));
  // 对于共享页表系统，以下提示不是必需的
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(ret, 1000 * sizeof(int), cudaMemAdviseSetAccessedBy,
```

,→location);

```cpp
write<<< 1, 1000 >>>(ret, 10, 100); // 页在 GPU
```

,→内存中填充

```cpp
cudaDeviceSynchronize();
for(int i = 0; i < 1000; i++)
    printf("%d: A+B = %d\n", i, ret[i]); //
```

,→directManagedMemAccessFromHost=1：CPU 直接访问 GPU 内存而无 ,→迁移

```cpp
//
```

,→directManagedMemAccessFromHost=0：CPU 缺页并触发设备到主机 ,→迁移

```cpp
append<<< 1, 1000 >>>(ret, 10, 100); //
```

,→directManagedMemAccessFromHost=1：GPU 访问 GPU 内存而无迁移

```cpp
cudaDeviceSynchronize(); //
```

,→directManagedMemAccessFromHost=0：GPU 缺页并触发主机到设备 ,→迁移

```cpp
  free(ret);
}
```

管理内存

```cpp
__global__ void write(int *ret, int a, int b) {
  ret[threadIdx.x] = a + b + threadIdx.x;
}
__global__ void append(int *ret, int a, int b) {
  ret[threadIdx.x] += a + b + threadIdx.x;
}
void test_managed() {
  int *ret;
  cudaMallocManaged(&ret, 1000 * sizeof(int));
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(ret, 1000 * sizeof(int), cudaMemAdviseSetAccessedBy,
```

,→location); // 设置直接访问提示

```cpp
write<<< 1, 1000 >>>(ret, 10, 100); // 页在 GPU
```

,→内存中填充

```cpp
cudaDeviceSynchronize();
for(int i = 0; i < 1000; i++)
    printf("%d: A+B = %d\n", i, ret[i]); //
```

,→directManagedMemAccessFromHost=1：CPU 直接访问 GPU 内存而无 ,→迁移

```cpp
//
```

,→directManagedMemAccessFromHost=0：CPU 缺页并触发设备到主机 ,→迁移

```cpp
append<<< 1, 1000 >>>(ret, 10, 100); //
```

,→directManagedMemAccessFromHost=1：GPU 访问 GPU 内存而无迁移

```cpp
cudaDeviceSynchronize(); //
```

,→directManagedMemAccessFromHost=0：GPU 缺页并触发主机到设备 ,→迁移

```cpp
cudaFree(ret);
```

在 write 核函数完成后，ret 将在 GPU 内存中被创建并初始化。接下来，CPU 将访问 ret，随后 append 核函数再次使用同一块 ret 内存。此代码将根据系统架构与硬件一致性支持表现出不同行为：

- 在 directManagedMemAccessFromHost=1 的设备上：CPU 对管理缓冲区的访问不会触发任何迁移；数据将保持驻留在 GPU 内存中，任何后续 GPU 核函数都可以继续直接访问它，而不会引发缺页或迁移
- 在 directManagedMemAccessFromHost=0 的设备上：CPU 对管理缓冲区的访问将缺页并启动数据迁移；任何首次尝试访问相同数据的 GPU 核函数将缺页并把页迁回 GPU 内存。


#### 4.1.1.2.3 主机原生原子操作

某些设备（包括硬件一致系统中经 NVLink 连接的设备）支持对 CPU 驻留内存的硬件加速原子访问。这意味着对主机内存的原子访问不必用缺页来模拟。对于这些设备，属性 cudaDevAttrHostNativeAtomicSupported 设为 1。


#### 4.1.1.2.4 原子访问与同步原语

CUDA 统一内存支持主机与设备线程可用的所有原子操作，使所有线程能够通过并发访问同一共享内存位置来协作。libcu++ 库提供许多为在主机与设备线程之间并发使用而调优的异构同步原语，包括 cuda::atomic、cuda::atomic_ref、cuda::barrier、cuda::semaphore 等许多其他原语。在软件一致系统上，设备对文件支持主机内存的原子访问不受支持。下面的示例代码在硬件一致系统上有效，但在其他系统上表现出未定义行为：

```cpp
#include <cuda/atomic>
#include <cstdio>
#include <fcntl.h>
#include <sys/mman.h>
#define ERR(msg, ...) { fprintf(stderr, msg, ##__VA_ARGS__); return EXIT_
```

,→FAILURE; }

```cpp
__global__ void kernel(int* ptr) {
  cuda::atomic_ref{*ptr}.store(2);
}
int main() {
  // 默认在退出时将被关闭/删除
  FILE* tmp_file = tmpfile64();
  // 需要在文件中分配空间，这里我们用 posix_fallocate 完成
  int status = posix_fallocate(fileno(tmp_file), 0, 4096);
  if (status != 0) ERR("Failed to allocate space in temp file\n");
  int* ptr = (int*)mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE,
```

,→fileno(tmp_file), 0);

```cpp
  if (ptr == MAP_FAILED) ERR("Failed to map temp file\n");
  // 在我们的文件支持内存中初始化该值
  *ptr = 1;
  printf("Atom value: %d\n", *ptr);
  // 设备与主机线程并发访问 ptr，使用 cuda::atomic_ref
  kernel<<<1, 1>>>(ptr);
  while (cuda::atomic_ref{*ptr}.load() != 2);
  // 这将始终为 2
  printf("Atom value: %d\n", *ptr);
  return EXIT_SUCCESS;
}
```

在软件一致系统上，对统一内存的原子访问可能招致缺页，从而导致显著延迟。请注意，在这些系统上并非所有对 CPU 内存的 GPU 原子操作都如此：nvidia-smi -q | grep "Atomic Caps Outbound" 所列的操作可能避免缺页。在硬件一致系统上，主机与设备之间的原子操作不需要缺页，但仍可能因其他可能导致任何内存访问缺页的原因而缺页。


#### 4.1.1.2.5 统一内存下的 Memcpy()/Memset() 行为

cudaMemcpy*() 与 cudaMemset*() 接受任意统一内存指针作为参数。对于 cudaMemcpy*()，指定为 cudaMemcpyKind 的方向是一种性能提示，如果任一参数是统一内存指针，该提示可能有更高的性能影响。因此，建议遵循以下性能建议：

- 当统一内存的物理位置已知时，使用准确的 cudaMemcpyKind 提示。
- 相对于不准确的 cudaMemcpyKind 提示，更偏好 cudaMemcpyDefault。
- 始终使用已填充（已初始化）的缓冲区：避免使用这些 API 来初始化内存。
- 如果两个指针都指向系统分配的内存，避免使用 cudaMemcpy*()：改为启动核函数或使用诸如 std::memcpy 之类的 CPU 内存复制算法。


#### 4.1.1.2.6 统一内存的内存分配器概览

对于具有完整 CUDA 统一内存支持的系统，可使用各种不同的分配器来分配统一内存。下表展示了若干选定分配器及其各自特性的概览。请注意，本节中的所有信息在未来的 CUDA 版本中可能会发生变化。

**表 7：** 不同分配器的统一内存支持概览

| API | PlacementPolicy | AccessibleFrom | MigrateBased OnAccess[^215-2] | Page Sizes[^215-45] |
| --- | --- | --- | --- | --- |
| malloc,new,mmap | First | [^215-1]CPU,GPU | Yes[^215-3] | System or huge pagesize[^215-6] |
| cudaMallocManaged | First | CPU,GPU | Yes | CPU resident: systempage size GPU resident:2MB |
| cudaMalloc | GPU | GPU | No | GPU page size: 2MB |
| cudaMallocHost,cudaHostAlloc,cudaHostRegister | CPU | CPU,GPU | No | Mapped by CPU: systempage sizeMapped by GPU: 2MB |
| Memory pools, location type host:cuMemCreate,cudaMemPoolCreate | CPU | CPU,GPU | No | Mapped by CPU: systempage sizeMapped by GPU: 2MB |
| Memory pools, location type device:cuMemCreate,cudaMemPoolCreate,cudaMallocAsync | GPU | GPU | No | 2MB |

1 对于 mmap，文件支持的内存默认放置在 CPU 上，除非通过 cudaMemAdviseSet4.1. 统一内存 197

表「不同分配器的统一内存支持概览」展示了若干可能被考虑用于分配可同时从多个处理器（包括主机与设备）访问的数据的分配器在语义上的差异。关于 cudaMemPoolCreate 的更多细节，参见「内存池」一节；关于 cuMemCreate 的更多细节，参见「虚拟内存管理」一节。在设备内存作为 NUMA 域向系统暴露的硬件一致系统上，可以使用诸如 numa_alloc_on_node 之类的特殊分配器，将内存固定到给定的 NUMA 节点（主机或设备）。此内存可从主机与设备访问，并且不会迁移。类似地，mbind 可用于将内存固定到给定的 NUMA 节点，并可使文件支持的内存在首次访问之前被放置到给定的 NUMA 节点上。以下内容适用于共享内存的分配器：

- 诸如 mmap 之类的系统分配器允许使用 MAP_SHARED 标志在进程之间共享内存。这在 CUDA 中受支持，可用于在连接到同一主机的不同设备之间共享内存。然而，当前不支持在多个主机以及多个设备之间共享内存。细节参见「使用统一内存的进程间通信（IPC）」。
- 对于通过网络在多台主机上访问统一内存或其他 CUDA 内存，请查阅所用通信库的文档，例如 NCCL、NVSHMEM、OpenMPI、UCX 等。


#### 4.1.1.2.7 局部性域与统一内存

本地化管理内存分配不受支持。局部性域不是统一内存迁移的目标；cudaMemAllocationTypeManaged 不能与本地化分配组合使用。需要局部性域放置的应用程序应改用本地化的页锁定内存池或本地化的 VMM 分配。关于整体编程模型，参见「局部性域」。


#### 4.1.1.2.8 访问计数器迁移

在硬件一致系统上，访问计数器功能跟踪 GPU 对位于其他处理器上的内存进行访问的频率。这是为了确保内存页被移动到最频繁访问这些页的处理器的物理内存中。它可以指导 CPU 与 GPU 之间以及对等 GPU 之间的迁移，这一过程称为访问计数器迁移。从 CUDA 12.4 开始，访问计数器支持系统分配的内存。请注意，文件支持的内存不会基于访问进行迁移。对于系统分配的内存，可以通过对具有相应设备 id 的设备使用 cudaMemAdviseSetAccessedBy 提示来打开访问计数器迁移。如果访问计数器已打开，可以使用设为主机的 cudaMemAdviseSetPreferredLocation 来防止迁移。默认情况下，cudaMallocManaged 基于缺页并迁移机制进行迁移。[^216-7] 驱动也可能使用访问计数器，以便在抖动缓解或内存超额订阅场景中更高效。


#### 4.1.1.2.9 避免从 CPU 频繁写入 GPU 驻留内存

如果主机访问统一内存，缓存未命中可能在主机与设备之间引入比预期更多的流量。许多 CPU 架构要求所有内存操作都经过缓存层次结构，包括写操作。如果系统内存驻留在 GPU 上，这意味着 CPU 对该内存的频繁写入可能导致缓存未命中，从而先将数据从 GPU 传输到 CPU，再将实际值写入所请求的内存范围。在软件一致系统上，这可能引入额外的缺页；而在硬件一致系统上，它可能造成 CPU 操作之间更高的延迟。因此，为了与设备共享由主机产生的数据，考虑写入 CPU 驻留内存并从设备直接读取这些值。下面的代码展示了如何用统一内存实现这一点。

系统分配器

```cpp
size_t data_size = sizeof(int);
int* data = (int*)malloc(data_size);
// 确保数据保持在主机本地并避免缺页
cudaMemLocation location = {.type = cudaMemLocationTypeHost};
cudaMemAdvise(data, data_size, cudaMemAdviseSetPreferredLocation, location);
cudaMemAdvise(data, data_size, cudaMemAdviseSetAccessedBy, location);
// 频繁交换小数据：如果 CPU 写入 CPU 驻留
```

,→内存，

```cpp
// 并且 GPU 直接访问该数据，我们可以避免 CPU 缓存重新
```

,→加载

```cpp
// 若数据在写操作之间被逐出
for (int i = 0; i < 10; ++i) {
  *data = 42 + i;
  kernel<<<1, 1>>>(data);
  cudaDeviceSynchronize();
  // CPU 缓存可能在此处逐出数据
}
free(data);
```

管理内存

```cpp
int* data;
size_t data_size = sizeof(int);
cudaMallocManaged(&data, data_size);
// 确保数据保持在主机本地并避免缺页
cudaMemLocation location = {.type = cudaMemLocationTypeHost};
cudaMemAdvise(data, data_size, cudaMemAdviseSetPreferredLocation, location);
cudaMemAdvise(data, data_size, cudaMemAdviseSetAccessedBy, location);
// 频繁交换小数据：如果 CPU 写入 CPU 驻留
```

,→内存，

```cpp
// 并且 GPU 直接访问该数据，我们可以避免 CPU 缓存重新
```

,→加载

```cpp
// 若数据在写操作之间被逐出
for (int i = 0; i < 10; ++i) {
  *data = 42 + i;
  kernel<<<1, 1>>>(data);
```

```cpp
  cudaDeviceSynchronize();
  // CPU 缓存可能在此处逐出数据
}
cudaFree(data);
```


#### 4.1.1.2.10 利用对系统内存的异步访问

如果应用程序需要与主机共享设备上工作的结果，有若干可能的选项：

1. 设备将其结果写入 GPU 驻留内存，使用 cudaMemcpy* 传输结果，主机读取已传输的数据。

2. 设备直接将其结果写入 CPU 驻留内存，主机读取该数据。

3. 设备写入 GPU 驻留内存，主机直接访问该数据。如果可以在设备上调度独立工作，同时由主机传输/访问结果，则更偏好选项 1 或 3。如果设备在主机访问结果之前处于饥饿状态，则选项 2 可能更受偏好。这是因为设备通常能以高于主机读取的带宽写入，除非使用许多主机线程来读取数据。

1. 显式复制

```cpp
void exchange_explicit_copy(cudaStream_t stream) {
  int* data, *host_data;
  size_t n_bytes = sizeof(int) * 16;
  // 分配接收缓冲区
  host_data = (int*)malloc(n_bytes);
  // 分配；由于我们先在设备上触碰，将是 GPU 驻留的
  cudaMallocManaged(&data, n_bytes);
  kernel<<<1, 16, 0, stream>>>(data);
  // 在设备上启动独立工作
  // other_kernel<<<1024, 256, 0, stream>>>(other_data, ...);
  // 传输到主机
  cudaMemcpyAsync(host_data, data, n_bytes, cudaMemcpyDeviceToHost, stream);
  // 同步流以确保数据已传输
  cudaStreamSynchronize(stream);
  // 读取已传输的数据
  printf("Got values %d - %d from GPU\n", host_data[0], host_data[15]);
  cudaFree(data);
  free(host_data);
}
```

2. 设备直接写入

```cpp
void exchange_device_direct_write(cudaStream_t stream) {
  int* data;
  size_t n_bytes = sizeof(int) * 16;
  // 分配接收缓冲区
  cudaMallocManaged(&data, n_bytes);
  // 确保数据已映射并驻留在主机上
```

```cpp
  cudaMemLocation location = {.type = cudaMemLocationTypeHost};
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetPreferredLocation, location);
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetAccessedBy, location);
  kernel<<<1, 16, 0, stream>>>(data);
  // 同步流以确保数据已传输
  cudaStreamSynchronize(stream);
  // 读取已传输的数据
  printf("Got values %d - %d from GPU\n", data[0], data[15]);
  cudaFree(data);
}
```

3. 主机直接读取

```cpp
void exchange_host_direct_read(cudaStream_t stream) {
  int* data;
  size_t n_bytes = sizeof(int) * 16;
  // 分配接收缓冲区
  cudaMallocManaged(&data, n_bytes);
  // 确保数据已映射并驻留在设备上
  cudaMemLocation device_loc = {};
  cudaGetDevice(&device_loc.id);
  device_loc.type = cudaMemLocationTypeDevice;
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetPreferredLocation, device_loc);
  cudaMemAdvise(data, n_bytes, cudaMemAdviseSetAccessedBy, device_loc);
  kernel<<<1, 16, 0, stream>>>(data);
  // 在 GPU 上启动独立工作
  // other_kernel<<<1024, 256, 0, stream>>>(other_data, ...);
  // 同步流以确保数据可被访问（已由设备写入）
  cudaStreamSynchronize(stream);
  // 从主机直接读取数据
  printf("Got values %d - %d from GPU\n", data[0], data[15]);
  cudaFree(data);
```

最后，在上面的显式复制示例中，除了使用 cudaMemcpy* 传输数据外，还可以使用主机或设备核函数来显式执行此传输。对于连续数据，更偏好使用 CUDA 复制引擎，因为由复制引擎执行的操作可以与主机和设备上的工作重叠。复制引擎可能用于 cudaMemcpy* 与 cudaMemPrefetchAsync API，但不保证 cudaMemcpy* API 调用会使用复制引擎。出于同样的原因，对于足够大的数据，显式复制比直接主机读取更受偏好：如果主机与设备执行的工作不会使其各自的内存系统饱和，则传输可由复制引擎与主机和设备执行的工作并发进行。复制引擎通常既用于主机与设备之间的传输，也用于 NVLink 连接系统内对等设备之间的传输。由于复制引擎的总数有限，某些系统上 cudaMemcpy* 的带宽可能低于使用设备显式执行传输。在这种情况下，如果传输位于应用程序的关键路径上，可能更偏好使用基于设备的显式传输。

4.1.2. 仅具有 CUDA

管理内存支持的设备上的统一内存 对于计算能力 6.x 或更高但不具备可分页内存访问的设备，参见表「统一内存范式概览」，CUDA 管理内存得到完整支持且一致，但 GPU 无法访问系统分配的内存。统一内存的编程模型与性能调优在很大程度上类似于「具有完整 CUDA 统一内存支持的设备上的统一内存」一节中所述的模型，显著例外是不能使用系统分配器来分配内存。因此，以下子节列表不适用：

- 统一内存：深入示例
- CPU 与 GPU 页表：硬件一致性与软件一致性
- 原子访问与同步原语
- 访问计数器迁移
- 避免从 CPU 频繁写入 GPU 驻留内存
- 利用对系统内存的异步访问


### 4.1.3 Windows、WSL 与 Tegra 上的统一内存

**注意**

本节仅关注计算能力低于 6.0 的设备或 Windows 平台、concurrentManagedAccess 属性设为 0 的设备。计算能力低于 6.0 的设备或 Windows 平台、concurrentManagedAccess 属性设为 0 的设备（参见「统一内存范式概览」）支持带有以下限制的 CUDA 管理内存：

- 数据迁移与一致性：不支持按需将管理数据细粒度地移动到 GPU。每当启动 GPU 核函数时，通常必须将所有管理内存传输到 GPU 内存，以避免内存访问缺页。缺页仅从 CPU 侧受支持。
- GPU 内存超额订阅：它们不能分配超过 GPU 内存物理大小的管理内存。
- 一致性与并发：无法同时访问管理内存，因为如果在 GPU 核函数处于活动状态时 CPU 访问统一内存分配，由于缺少 GPU 缺页机制，无法保证一致性。


#### 4.1.3.1 多 GPU

在计算能力低于 6.0 的设备或 Windows 平台上，管理分配通过 GPU 的点对点能力自动对系统中的所有 GPU 可见。管理内存分配的行为类似于使用 cudaMalloc() 分配的非管理内存：当前活动设备是物理分配的归属地，但系统中的其他 GPU 将通过 PCIe 总线以降低的带宽访问该内存。在 Linux 上，只要程序主动使用的所有 GPU 都具有点对点支持，管理内存就分配在 GPU 内存中。如果在任何时候应用程序开始使用一块

与任何其他其上有管理分配的 GPU 不具备点对点支持的 GPU，则驱动会将所有管理分配迁移到系统内存。在这种情况下，所有 GPU 都经历 PCIe 带宽限制。在 Windows 上，如果对等映射不可用（例如，在不同架构的 GPU 之间），则系统将自动回退到使用映射内存，无论程序是否实际使用这两块 GPU。如果实际只会使用一块 GPU，则有必要在启动程序之前设置 CUDA_VISIBLE_DEVICES 环境变量。这会限制可见的 GPU，并允许在 GPU 内存中分配管理内存。或者，在 Windows 上用户也可以将 CUDA_MANAGED_FORCE_DEVICE_ALLOC 设为非零值，以强制驱动始终使用设备内存进行物理存储。当此环境变量设为非零值时，该进程中使用的、支持管理内存的所有设备必须彼此点对点兼容。如果使用了支持管理内存的设备，且它与该进程中先前使用的任何其他支持管理内存的设备不点对点兼容，即使已对这些设备调用了 ::cudaDeviceReset，也将返回错误 ::cudaErrorInvalidDevice。这些环境变量在「CUDA 环境变量」中描述。


#### 4.1.3.2 一致性与并发

为确保一致性，统一内存编程模型在 CPU 与 GPU 并发执行时对数据访问施加约束。实际上，当任何核函数操作正在执行时——无论该特定核函数是否主动使用该数据——GPU 对所有管理数据拥有独占访问权，且不允许 CPU 访问它。并发的 CPU/GPU 访问，即使是对不同的管理内存分配，也会导致段错误，因为该页被视为对 CPU 不可访问。例如，下面的代码由于 GPU 缺页能力解除了所有同时访问限制，在计算能力 6.x 的设备上成功运行，但在 pre-6.x 架构与 Windows 平台上失败，因为当 CPU 触碰 y 时 GPU 程序核函数仍处于活动状态：

```cpp
__device__ __managed__ int x, y=2;
__global__ void kernel() {
    x = 10;
}
int main() {
    kernel<<< 1, 1 >>>();
    y = 20; // 在不支持并发访问的 GPU 上出错
    cudaDeviceSynchronize();
    return 0;
}
```

程序必须在访问 y 之前与 GPU 显式同步（无论 GPU 核函数是否实际触碰 y（或任何管理数据））：

```cpp
__device__ __managed__ int x, y=2;
__global__ void kernel() {
    x = 10;
}
int main() {
    kernel<<< 1, 1 >>>();
    cudaDeviceSynchronize();
```

```cpp
    y = 20; // 在不支持并发访问的 GPU 上成功
    return 0;
}
```

请注意，任何在逻辑上保证 GPU 完成其工作的函数调用都有效，以确保在逻辑上 GPU 工作已完成，参见「显式同步」。请注意，如果在 GPU 处于活动状态时用 cudaMallocManaged() 或 cuMemAllocManaged() 动态分配内存，则在启动额外工作或同步 GPU 之前，该内存的行为是未指定的。在此期间尝试在 CPU 上访问该内存可能或可能不会导致段错误。这不适用于使用标志 cudaMemAttachHost 或 CU_MEM_ATTACH_HOST 分配的内存。


#### 4.1.3.3 与流关联的统一内存

CUDA 编程模型提供流，作为程序表明核函数启动之间依赖与独立关系的机制。启动到同一流中的核函数保证连续执行，而启动到不同流中的核函数允许并发执行。参见「CUDA 流」一节。


#### 4.1.3.3.1 流回调

只要 GPU 上没有其他可能正在访问管理数据的流处于活动状态，CPU 从流回调内部访问管理数据就是合法的。此外，后面没有跟任何设备工作的回调可用于同步：例如，通过从回调内部对条件变量发信号；否则，CPU 访问仅在回调期间有效。有若干重要注意点：

1. 始终允许 CPU 在 GPU

处于活动状态时访问非管理的映射内存数据。

2. 当 GPU 正在运行任何核函数时即被视为活动，即使该核函数没有使用

管理数据。如果核函数可能使用数据，则禁止访问

3. 对管理内存的并发 GPU 间访问没有约束，除了那些

适用于对非管理内存的多 GPU 访问的约束。

4. 对访问管理数据的并发 GPU 核函数没有约束。请注意最后一点如何允许 GPU 核函数之间出现竞态，正如当前对非管理 GPU 内存的情况一样。从 GPU 的角度看，管理内存函数与非管理内存相同。下面的代码示例说明这些要点：

```cpp
int main() {
    cudaStream_t stream1, stream2;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&stream2);
    int *non_managed, *managed, *also_managed;
    cudaMallocHost(&non_managed, 4); // 非管理的、CPU 可访问的内存
    cudaMallocManaged(&managed, 4);
    cudaMallocManaged(&also_managed, 4);
    // 要点 1：CPU 可以访问非管理数据。
    kernel<<< 1, 1, 0, stream1 >>>(managed);
    *non_managed = 1;
    // 要点 2：当 GPU 忙碌时，CPU 不能访问任何管理数据，
```

```cpp
    // 除非 concurrentManagedAccess = 1
    // 注意我们尚未同步，因此 "kernel" 仍处于活动状态。
    *also_managed = 2; // 将导致段错误
    // 要点 3：并发 GPU 核函数可以访问相同数据。
    kernel<<< 1, 1, 0, stream2 >>>(managed);
    // 要点 4：多 GPU 并发访问也是允许的。
    cudaSetDevice(1);
    kernel<<< 1, 1 >>>(managed);
    return 0;
}
```


#### 4.1.3.3.2 与流关联的管理内存允许更细粒度的控制

统一内存建立在流独立模型之上，允许 CUDA 程序将管理分配显式关联到 CUDA 流。这样，程序员根据核函数是否启动到指定流中来表明数据的使用。这使基于程序特定数据访问模式的并发成为可能。控制此行为的函数是：

```cpp
cudaError_t cudaStreamAttachMemAsync(cudaStream_t stream,
                                     void *ptr,
                                     size_t length=0,
                                     unsigned int flags=0);
```

cudaStreamAttachMemAsync() 函数将从 ptr 开始的 length 字节内存与指定流关联。这允许 CPU 访问该内存区域，只要 stream 中的所有操作已完成，无论其他流是否处于活动状态。实际上，这将活动 GPU 对管理内存区域的独占所有权约束为按流活动，而不是整个 GPU 活动。最重要的是，如果分配未与特定流关联，则它对所有正在运行的核函数可见，无论其流如何。这是 cudaMallocManaged() 分配或 `__managed__` 变量的默认可见性；因此，简单情形下的规则是：当任何核函数正在运行时，CPU 不得触碰该数据。

**注意**
通过将分配与特定流关联，程序保证只有启动到该流中的核函数会触碰该数据。统一内存系统不执行错误检查。

**注意**
除了允许更大的并发性外，使用 cudaStreamAttachMemAsync() 还可以启用

统一内存系统内可能影响延迟及其他开销的数据传输优化。下面的示例展示了如何将 y 显式关联为主机可访问，从而始终允许从 CPU 访问。（注意核函数调用之后没有 cudaDeviceSynchronize()。）运行 kernel 的 GPU 对 y 的访问现在将产生未定义结果。

```cpp
__device__ __managed__ int x, y=2;
__global__ void kernel() {
    x = 10;
}
int main() {
    cudaStream_t stream1;
    cudaStreamCreate(&stream1);
    cudaStreamAttachMemAsync(stream1, &y, 0, cudaMemAttachHost);
    cudaDeviceSynchronize(); // 等待主机附着发生。
    kernel<<< 1, 1, 0, stream1 >>>(); // 注意：启动到 stream1 中。
    y = 20; // 成功 – 有核函数在运行，但 "y"
                                      // 已关联到无流。
    return 0;
}
```


#### 4.1.3.3.3 多线程主机程序上的更详细示例

cudaStreamAttachMemAsync() 的主要用途是使用 CPU 线程启用独立的任务并行。通常在此类程序中，CPU 线程为其生成的所有工作创建自己的流，因为使用 CUDA 的 NULL 流会导致线程之间的依赖。管理数据对任何 GPU 流的默认全局可见性可能使多线程程序中难以避免 CPU 线程之间的交互。因此使用函数 cudaStreamAttachMemAsync() 将线程的管理分配与该线程自己的流关联，并且该关联通常在线程生命周期内不会改变。此类程序只需添加一次对 cudaStreamAttachMemAsync() 的调用，即可对其数据访问使用统一内存：

```cpp
// 此函数在其自己的私有流中执行某些任务，
```

,→并可并行运行

```cpp
void run_task(int *in, int *out, int length) {
    // 为我们创建一个要使用的流。
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    // 分配一些管理数据并与我们的流关联。
    // 注意对 cudaMallocManaged() 使用了主机附着标志；
    // 然后我们将该分配与我们的流关联，以便
    // 我们的 GPU 核函数启动可以访问它。
    int *data;
    cudaMallocManaged((void **)&data, length, cudaMemAttachHost);
    cudaStreamAttachMemAsync(stream, data);
    cudaStreamSynchronize(stream);
    // 以某种方式在数据上迭代，同时使用主机与设备。
    for(int i=0; i<N; i++) {
        transform<<< 100, 256, 0, stream >>>(in, data, length);
        cudaStreamSynchronize(stream);
        host_process(data, length); // CPU 使用管理数据。
        convert<<< 100, 256, 0, stream >>>(out, data, length);
    }
    cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    cudaFree(data);
}
```

在此示例中，分配—流关联只需建立一次，然后数据被主机与设备反复使re206 第 4 章 CUDA 功能

用。结果是比在主机与设备之间显式复制数据简单得多的代码，尽管结果相同。函数 cudaMallocManaged() 指定了 cudaMemAttachHost 标志，它创建一个最初对设备侧执行不可见的分配。（默认分配将对所有流上的所有 GPU 核函数可见。）这确保在数据分配与为特定流获取数据之间的间隔内，不会与另一线程的执行发生意外交互。没有此标志，如果由另一线程启动的核函数碰巧正在运行，新分配会被视为在 GPU 上使用中。这可能影响该线程在能够将其显式附着到私有流之前从 CPU 访问新分配数据的能力。因此，为了在线程之间实现安全独立，分配时应指定此标志。另一种做法是在分配已附着到流之后，在所有线程之间放置一个进程范围的屏障。这将确保所有线程在启动任何核函数之前完成其数据/流关联，从而避免该危险。在销毁流之前还需要第二个屏障，因为流销毁会使分配恢复到其默认可见性。cudaMemAttachHost 标志的存在既是为了简化此过程，也是因为并不总是能够在需要的地方插入全局屏障。


#### 4.1.3.3.4 与流关联的统一内存的数据移动

在 concurrentManagedAccess 未设置的设备上，Memcpy()/Memset() 与流关联统一内存的行为不同，适用以下规则：如果指定了 cudaMemcpyHostTo* 且源数据是统一内存，那么如果它在复制流中可从主机一致地访问（1），则将从主机访问它；否则将从设备访问它。当指定了 cudaMemcpy*ToHost 且目的地是统一内存时，对目的地适用类似规则。如果指定了 cudaMemcpyDeviceTo* 且源数据是统一内存，则将从设备访问它。源必须在复制流中可从设备一致地访问（2）；否则返回错误。当指定了 cudaMemcpy*ToDevice 且目的地是统一内存时，对目的地适用类似规则。如果指定了 cudaMemcpyDefault，则统一内存将从主机访问——要么是因为它在复制流中不能从设备一致地访问（2），要么是因为数据的首选位置是 cudaCpuDeviceId 且它在复制流中可从主机一致地访问（1）；否则，将从设备访问它。当对统一内存使用 cudaMemset*() 时，数据必须在用于 cudaMemset() 操作的流中可从设备一致地访问（2）；否则返回错误。当数据由 cudaMemcpy* 或 cudaMemset* 从设备访问时，该操作的流被视为在 GPU 上处于活动状态。在此期间，如果 GPU 的设备属性 concurrentManagedAccess 为零，则任何 CPU 访问与该流关联的数据或具有全局可见性的数据都将导致段错误。程序必须适当同步，以确保在从 CPU 访问任何关联数据之前操作已完成。

1. 在给定流中可从主机一致地访问意味着该内存既不具有全局

可见性，也不与给定流关联。

2. 在给定流中可从设备一致地访问意味着该内存要么具有全局

可见性，要么与给定流关联。


### 4.1.4 性能提示

性能提示允许程序员向 CUDA 提供关于统一内存用法的更多信息。CUDA 使用性能提示来更高效地管理内存并改进应用程序性能。性能提示从不影响应用程序的正确性。性能提示只影响性能。

**注意**

应用程序仅应在统一内存性能提示能改进性能时使用它们。性能提示可用于任何统一内存分配，包括 CUDA 管理内存。在具有完整 CUDA 统一内存支持的系统上，性能提示可应用于所有系统分配的内存。


#### 4.1.4.1 数据预取

cudaMemPrefetchAsync API 是一个异步的、按流排序的 API，它可能将数据迁移到更靠近指定处理器的位置驻留。数据在被预取时仍可被访问。迁移在流中所有先前操作完成之前不会开始，并在流中任何后续操作之前完成。

```cpp
cudaError_t cudaMemPrefetchAsync(const void *devPtr,
                                 size_t count,
                                 struct cudaMemLocation location,
                                 unsigned int flags,
                                 cudaStream_t stream=0);
```

当预取任务在给定流中执行时，包含 [devPtr, devPtr + count) 的内存区域可能被迁移到目标设备 location.id（如果 location.type 为 cudaMemLocationTypeDevice），或迁移到 CPU（如果 location.type 为 cudaMemLocationTypeHost）。关于 flags 的细节，参见当前的 CUDA Runtime API 文档。考虑下面的简单代码示例：

系统分配器

```cpp
void test_prefetch_sam(const cudaStream_t& s) {
  // 在 CPU 上初始化数据
  char *data = (char*)malloc(dataSizeBytes);
  init_data(data, dataSizeBytes);
  cudaMemLocation location = {.type = cudaMemLocationTypeDevice, .id =
```

,→myGpuId};

```cpp
// 鼓励数据在使用前移到 GPU
const unsigned int flags = 0;
cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
// 在 GPU 上使用数据
const unsigned num_blocks = (dataSizeBytes + threadsPerBlock - 1) /
```

,→threadsPerBlock;

```cpp
mykernel<<<num_blocks, threadsPerBlock, 0, s>>>(data, dataSizeBytes);
```

```cpp
  // 鼓励数据移回 CPU
  location = {.type = cudaMemLocationTypeHost};
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
  cudaStreamSynchronize(s);
  // 在 CPU 上使用数据
  use_data(data, dataSizeBytes);
  free(data);
}
```

管理内存

```cpp
void test_prefetch_managed(const cudaStream_t& s) {
  // 在 CPU 上初始化数据
  char *data;
  cudaMallocManaged(&data, dataSizeBytes);
  init_data(data, dataSizeBytes);
  cudaMemLocation location = {.type = cudaMemLocationTypeDevice, .id =
```

,→myGpuId};

```cpp
// 鼓励数据在使用前移到 GPU
const unsigned int flags = 0;
cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
// 在 GPU 上使用数据
const uinsigned num_blocks = (dataSizeBytes + threadsPerBlock - 1) /
```

,→threadsPerBlock;

```cpp
  mykernel<<<num_blocks, threadsPerBlock, 0, s>>>(data, dataSizeBytes);
  // 鼓励数据移回 CPU
  location = {.type = cudaMemLocationTypeHost};
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
  cudaStreamSynchronize(s);
  // 在 CPU 上使用数据
  use_data(data, dataSizeBytes);
  cudaFree(data);
}
```


#### 4.1.4.2 数据使用提示

当多个处理器同时访问相同数据时，可使用 cudaMemAdvise 提示 [devPtr, devPtr + count) 处的数据将如何被访问：

```cpp
cudaError_t cudaMemAdvise(const void *devPtr,
                          size_t count,
                          enum cudaMemoryAdvise advice,
                          struct cudaMemLocation location);
```

该示例展示了如何使用 cudaMemAdvise：

```cpp
init_data(data, dataSizeBytes);
cudaMemLocation location = {.type = cudaMemLocationTypeDevice, .id =
```

,→myGpuId};

```cpp
// 鼓励数据在使用前移到 GPU
const unsigned int flags = 0;
cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
// 在 GPU 上使用数据
const uinsigned num_blocks = (dataSizeBytes + threadsPerBlock - 1) /
```

,→threadsPerBlock;

```cpp
  mykernel<<<num_blocks, threadsPerBlock, 0, s>>>(data, dataSizeBytes);
  // 鼓励数据移回 CPU
  location = {.type = cudaMemLocationTypeHost};
  cudaMemPrefetchAsync(data, dataSizeBytes, location, flags, s);
  cudaStreamSynchronize(s);
  // 在 CPU 上使用数据
  use_data(data, dataSizeBytes);
  cudaFree(data);
}
// test-prefetch-managed-end
static const int maxDevices = 1;
static const int maxOuterLoopIter = 3;
static const int maxInnerLoopIter = 4;
// test-advise-managed-begin
void test_advise_managed(cudaStream_t stream) {
  char *dataPtr;
  size_t dataSize = 64 * threadsPerBlock; // 16 KiB
```

其中 advice 可取以下值：

- cudaMemAdviseSetReadMostly：这意味着数据大多将被读取，仅偶尔被写入。一般而言，它允许在该区域上以写带宽换取读带宽。
- cudaMemAdviseSetPreferredLocation：此提示将数据的首选位置设为指定设备的物理内存。此提示鼓励系统将数据保持在首选位置，但不保证。对 location.type 传入 cudaMemLocationTypeHost 值将首选位置设为 CPU 内存。其他提示（如 cudaMemPrefetchAsync）可能覆盖此提示，并允许内存从其首选位置迁移离开。
- cudaMemAdviseSetAccessedBy：在某些系统上，在从给定处理器访问数据之前建立到内存的映射可能对性能有益。此提示告诉系统，当 location.type 为 cudaMemLocationTypeDevice 时，数据将由 location.id 频繁访问，使系统能够假定创建这些映射是值得的。此提示并不暗示数据应驻留在何处，但它可以与 cudaMemAdviseSetPreferredLocation 组合以指定这一点。在硬件一致系统上，此提示

打开访问计数器迁移，参见「访问计数器迁移」。每条 advice 也可通过使用以下值之一取消设置：cudaMemAdviseUnsetReadMostly、cudaMemAdviseUnsetPreferredLocation 与 cudaMemAdviseUnsetAccessedBy。该示例展示了如何使用 cudaMemAdvise：

系统分配器

```cpp
void test_advise_sam(cudaStream_t stream) {
  char *dataPtr;
  size_t dataSize = 64 * threadsPerBlock; // 16 KiB
  // 使用 malloc 或 cudaMallocManaged 分配内存
  dataPtr = (char*)malloc(dataSize);
  // 在该内存区域上设置建议
  cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = myGpuId};
  cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, loc);
  int outerLoopIter = 0;
  while (outerLoopIter < maxOuterLoopIter) {
    // 数据在每个外层循环迭代中由 CPU 写入
    init_data(dataPtr, dataSize);
    // 通过预取使数据对所有 GPU 可用。
    // 此处的预取会导致数据的读复制，而不是
    // 数据迁移
    cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    for (int device = 0; device < maxDevices; device++) {
      location.id = device;
      const unsigned int flags = 0;
      cudaMemPrefetchAsync(dataPtr, dataSize, location, flags, stream);
    }
    // 核函数在内层循环中仅读取此数据
    int innerLoopIter = 0;
    while (innerLoopIter < maxInnerLoopIter) {
      mykernel<<<32, threadsPerBlock, 0, stream>>>((const char *)dataPtr,
```

,→dataSize);

```cpp
      innerLoopIter++;
    }
    outerLoopIter++;
  }
  free(dataPtr);
}
```

管理内存

```cpp
void test_advise_managed(cudaStream_t stream) {
  char *dataPtr;
  size_t dataSize = 64 * threadsPerBlock; // 16 KiB
  // 使用 cudaMallocManaged 分配内存
  // （在具有完整 CUDA 统一内存支持的系统上可以使用 malloc）
  cudaMallocManaged(&dataPtr, dataSize);
  // 在该内存区域上设置建议
  cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = myGpuId};
  cudaMemAdvise(dataPtr, dataSize, cudaMemAdviseSetReadMostly, loc);
  int outerLoopIter = 0;
  while (outerLoopIter < maxOuterLoopIter) {
    // 数据在每个外层循环迭代中由 CPU 写入
    init_data(dataPtr, dataSize);
    // 通过预取使数据对所有 GPU 可用。
    // 此处的预取会导致数据的读复制，而不是
    // 数据迁移
    cudaMemLocation location;
    location.type = cudaMemLocationTypeDevice;
    for (int device = 0; device < maxDevices; device++) {
      location.id = device;
      const unsigned int flags = 0;
      cudaMemPrefetchAsync(dataPtr, dataSize, location, flags, stream);
    }
    // 核函数在内层循环中仅读取此数据
    int innerLoopIter = 0;
    while (innerLoopIter < maxInnerLoopIter) {
      mykernel<<<32, threadsPerBlock, 0, stream>>>((const char *)dataPtr,
```

,→dataSize);

```cpp
      innerLoopIter++;
    }
    outerLoopIter++;
  }
  cudaFree(dataPtr);
}
```


#### 4.1.4.3 内存丢弃

cudaMemDiscardBatchAsync API 允许应用程序通知 CUDA 运行时：指定内存范围的内容不再有用。统一内存驱动由于基于缺页的迁移或为支持设备内存超额订阅而进行的内存逐出，会执行自动内存传输。这些自动内存传输有时可能是冗余的，从而严重降低性能。将地址范围标记为「discard」将通知统一内存驱动：应用程序已消费该范围内的内容，无需在预取或页逐出时迁移此数据以为其他分配腾出空间。在没有后续写访问或预取的情况下读取被丢弃的页将产生不确定的值。而丢弃操作之后的任何新写入都保证可被后续读访问看到。对被丢弃地址范围的并发

访问或预取将导致未定义行为。

```cpp
cudaError_t cudaMemDiscardBatchAsync(void **dptrs,
                                    size_t *sizes,
                                    size_t count,
                                    unsigned long long flags,
                                    cudaStream_t stream);
```

该函数对 dptrs 与 sizes 数组中指定的地址范围执行一批内存丢弃。两个数组的长度必须与 count 指定的相同。每个内存范围必须引用通过 cudaMallocManaged 分配的管理内存，或通过 `__managed__` 变量声明的内存。cudaMemDiscardAndPrefetchBatchAsync API 将丢弃与预取操作组合在一起。调用 cudaMemDiscardAndPrefetchBatchAsync 在语义上等价于先调用 cudaMemDiscardBatchAsync 再调用 cudaMemPrefetchBatchAsync，但更优。当应用程序需要内存位于目标位置但不需要内存内容时，这很有用。

```cpp
cudaError_t cudaMemDiscardAndPrefetchBatchAsync(void **dptrs,
                                               size_t *sizes,
                                               size_t count,
                                               struct cudaMemLocation
```

,→*prefetchLocs,

```cpp
size_t *prefetchLocIdxs,
size_t numPrefetchLocs,
unsigned long long flags,
cudaStream_t stream);
```

prefetchLocs 数组指定预取的目标，而 prefetchLocIdxs 指示每个预取位置适用于哪些操作。例如，如果一批有 10 个操作，前 6 个应预取到一个位置，其余 4 个预取到另一位置，则 numPrefetchLocs 将为 2，prefetchLocIdxs 将为 {0, 6}，prefetchLocs 将包含两个目标位置。重要注意事项：

- 在没有后续写入或预取的情况下从被丢弃的范围读取将返回不确定的值
- 丢弃操作可通过写入该范围或通过 cudaMemPrefetchAsync 预取它来撤销
- 与丢弃操作同时发生的任何读、写或预取都会导致未定义行为
- 所有设备的 cudaDevAttrConcurrentManagedAccess 必须为非零值


#### 4.1.4.4 查询管理内存上的数据使用属性

程序可以使用以下 API 查询通过 cudaMemAdvise 或 cudaMemPrefetchAsync 在 CUDA 管理内存上分配的内存范围属性：

```cpp
cudaMemRangeGetAttribute(void *data,
                         size_t dataSize,
                         enum cudaMemRangeAttribute attribute,
                         const void *devPtr,
                         size_t count);
```

此函数查询从 devPtr 开始、大小为 count 字节的内存范围的属性。该内存范围必须引用通过 cudaMallocManaged 分配的管理内存，或通过 `__managed__` 变量声明的内存。可以查询以下属性：

- cudaMemRangeAttributeReadMostly：如果整个内存范围已设置 cudaMemAdviseSetReadMostly 属性则返回 1，否则返回 0。
- cudaMemRangeAttributePreferredLocation：如果整个内存范围将相应处理器作为首选位置，则返回的结果将是 GPU 设备 id 或 cudaCpuDeviceId，否则将返回 cudaInvalidDeviceId。应用程序可以使用此查询 API，根据管理指针的首选位置属性决定通过 CPU 还是 GPU 暂存数据。请注意，查询时内存范围的实际位置可能与首选位置不同。
- cudaMemRangeAttributeAccessedBy：将返回对该内存范围设置了该建议的设备列表。
- cudaMemRangeAttributeLastPrefetchLocation：将返回该内存范围上次使用 cudaMemPrefetchAsync 显式预取到的位置。请注意，这只是返回应用程序请求将该内存范围预取到的最后位置。它不表明向该位置的预取操作是否已完成甚至是否已开始。
- cudaMemRangeAttributePreferredLocationType：它返回首选位置的位置类型，取值如下：
- cudaMemLocationTypeDevice：如果内存范围中的所有页都将同一 GPU 作为其首选位置，
- cudaMemLocationTypeHost：如果内存范围中的所有页都将 CPU 作为其首选位置，
- cudaMemLocationTypeHostNuma：如果内存范围中的所有页都将同一主机 NUMA 节点 ID 作为其首选位置，
- cudaMemLocationTypeInvalid：如果并非所有页都有相同的首选位置，或者某些页根本没有首选位置。
- cudaMemRangeAttributePreferredLocationId：如果对同一地址范围的 cudaMemRangeAttributePreferredLocationType 查询返回 cudaMemLocationTypeDevice，则返回设备序号。如果首选位置类型是主机 NUMA 节点，则返回主机 NUMA 节点 ID。否则，应忽略该 id。
- cudaMemRangeAttributeLastPrefetchLocationType：返回内存范围中所有页上次通过 cudaMemPrefetchAsync 显式预取到的位置类型。返回以下值：
- cudaMemLocationTypeDevice：如果内存范围中的所有页都被预取到同一 GPU，
- cudaMemLocationTypeHost：如果内存范围中的所有页都被预取到 CPU，
- cudaMemLocationTypeHostNuma：如果内存范围中的所有页都被预取到同一主机 NUMA 节点 ID，
- cudaMemLocationTypeInvalid：如果并非所有页都被预取到同一位置，或者某些页从未被预取过。
- cudaMemRangeAttributeLastPrefetchLocationId：如果对同一地址范围的 cudaMemRangeAttributeLastPrefetchLocationType 查询返回 cudaMemLocationTypeDevice，则它将是有效的设备序号；如果返回 cudaMemLocationTypeHostNuma，则它将是有效的主机 NUMA 节点 ID。否则，应忽略该 id。

此外，可以通过使用对应的 cudaMemRangeGetAttributes 函数查询多个属性。


#### 4.1.4.5 GPU 内存超额订阅

统一内存使应用程序能够超额订阅任何单个处理器的内存：换句话说，它们可以分配并共享大于系统中任何单个处理器内存容量的数组，从而在不给编程模型增加显著复杂性的情况下，实现无法装入单块 GPU 的数据集的核外处理等能力。此外，可以通过使用对应的 cudaMemRangeGetAttributes 函数查询多个属性。

## 4.2 CUDA Graphs

CUDA Graphs 为 CUDA 中的工作提交提供了另一种模型。一个 graph 是一系列由依赖关系连接的操作，例如核函数启动、数据移动等。graph 的定义与其执行是分离的。这使得一个 graph 可以定义一次，然后重复启动。将 graph 的定义与执行分离可带来多项优化：其一，与流相比，CPU 启动开销得以降低，因为大量准备工作已预先完成；其二，将整个工作流呈现给 CUDA，使原本在流的分段式工作提交机制下可能无法实现的优化成为可能。要理解 graph 所能带来的优化，可考虑流中发生的情况：当你把一个核函数放入流中时，主机驱动会执行一系列操作为该核函数在 GPU 上的执行做准备。这些为设置并启动核函数所必需的操作构成开销，且每下发一个核函数都必须付出。对于执行时间较短的 GPU 核函数，该开销可能在端到端总执行时间中占相当大的比例。通过创建一个涵盖将被多次启动的工作流的 CUDA graph，这些开销可以在实例化期间为整个 graph 只支付一次，之后 graph 本身即可在开销极低的情况下被反复启动。


### 4.2.1 Graph 结构

一项操作构成 graph 中的一个节点。操作之间的依赖关系即边。这些依赖关系约束操作的执行顺序。一旦某操作所依赖的节点均已完成，该操作可在任意时刻被调度。调度交由 CUDA 系统完成。


#### 4.2.1.1 节点类型

graph 节点可以是以下之一：

- 核函数
- CPU 函数调用
- 内存复制
- memset
- 空节点
- 等待 CUDA Event

- 记录 CUDA Event
- 向外部信号量发信号
- 等待外部信号量
- 条件节点
- 内存节点
- 子 graph：用于执行单独的嵌套 graph，如下图所示。

![Figure 24](figures/fig-24.png)

**图 24：** 子 Graph 示例


#### 4.2.1.2 边数据

CUDA 12.3 在 CUDA Graphs 上引入了边数据。目前，非默认边数据的唯一用途是启用程序化依赖启动。一般而言，边数据修改由边所指定的依赖关系，并由三部分组成：输出端口、输入端口以及类型。输出端口指定关联边何时被触发。输入端口指定节点中哪一部分依赖于关联边。类型修改端点之间的关系。端口值特定于节点类型与方向，且边类型可能仅限于特定节点类型。在所有情况下，零初始化的边数据表示默认行为。输出端口 0 等待整个任务，输入端口 0 阻塞整个任务，边类型 0 对应于具有内存同步行为的完全依赖。边数据可在各类 graph API 中通过与关联节点并行的数组可选地指定。若作为输入参数省略，则使用零初始化数据。若作为输出（查询）参数省略，则当被忽略的边数据全部为零初始化时 API 会接受，若该调用会丢弃信息则返回 cudaErrorLossyQuery。边数据在某些流捕获 API 中也可用：cudaStreamBeginCaptureToGraph()、cudaStreamGetCaptureInfo() 以及 cudaStreamUpdateCaptureDependencies()。在这些情况下，尚不存在下游节点。数据与一条悬空边（半边）相关联，该边要么会连接到将来捕获的节点，要么会在流捕获结束时被丢弃。请注意，某些边类型并不等待上游节点完全完成。在判断流捕获是否已完全重新汇合到源始流时，这些边会被忽略，并且不能在捕获结束时被丢弃。参见「流捕获」。

没有任何节点类型定义额外的输入端口，只有核函数节点定义额外的输出端口。有一种非默认依赖类型 cudaGraphDependencyTypeProgrammatic，用于在两个核函数节点之间启用程序化依赖启动。


### 4.2.2 构建与运行 Graph

使用 graph 进行工作提交分为三个不同阶段：定义、实例化与执行。

- 在定义或创建阶段，程序创建 graph 中各操作的描述以及它们之间的依赖关系。
- 实例化对 graph 模板做快照、加以验证，并完成大量准备工作与初始化，目的是尽量减少启动时需要完成的工作。所得实例称为可执行 graph。
- 可执行 graph 可像其他任何 CUDA 工作一样启动到流中。它可在无需重复实例化的情况下启动任意次数。


#### 4.2.2.1 Graph 创建

可通过两种机制创建 graph：使用显式 Graph API，以及通过流捕获。


#### 4.2.2.1.1 Graph API

以下是创建下图所示 graph 的示例（省略声明及其他样板代码）。请注意使用 cudaGraphCreate() 创建 graph，并使用 cudaGraphAddNode() 添加核函数节点及其依赖关系。CUDA Runtime API 文档列出了所有可用于添加节点与依赖关系的函数。

![Figure 25](figures/fig-25.png)

**图 25：** 使用 Graph API 创建 Graph 的示例

```cpp
// 创建 graph——初始为空
cudaGraphCreate(&graph, 0);
// 创建节点及其依赖关系
cudaGraphNode_t nodes[4];
cudaGraphNodeParams kParams = { cudaGraphNodeTypeKernel };
kParams.kernel.func = (void *)kernelName;
kParams.kernel.gridDim.x = kParams.kernel.gridDim.y = kParams.kernel.
```

,→gridDim.z = 1;

```cpp
kParams.kernel.blockDim.x = kParams.kernel.blockDim.y = kParams.kernel.
```

,→blockDim.z = 1;

```cpp
cudaGraphAddNode(&nodes[0], graph, NULL, NULL, 0, &kParams);
cudaGraphAddNode(&nodes[1], graph, &nodes[0], NULL, 1, &kParams);
cudaGraphAddNode(&nodes[2], graph, &nodes[0], NULL, 1, &kParams);
cudaGraphAddNode(&nodes[3], graph, &nodes[1], NULL, 2, &kParams);
```

上面的示例展示了四个带有相互依赖关系的核函数节点，用以说明创建一个非常简单的 graph。典型应用程序还会包含为内存操作（例如 memcpy 与 memset）添加的节点。关于添加节点的全部 graph API 函数的完整参考，请参见 CUDA Runtime API 文档。

**注意**

CUDA graphs API 起初为每种不同类型的节点提供单独的 API 函数。

例如，cudaGraphAddKernelNode() 或 cudaGraphAddMemcpyNode()。这些 API 已

被单一的、多态的 cudaGraphAddNode() 所取代，后者使用节点参数的 .type 字段来确定正在添加的节点类型。非多态 API 将来会被弃用。使用 CUDA graphs API 向 graph 添加节点时，推荐使用 cudaGraphAddNode()。


#### 4.2.2.1.2 流捕获

流捕获提供一种从既有基于流的 API 创建 graph 的机制。一段向流中启动工作的代码（包括既有代码）可用 cudaStreamBeginCapture() 与 cudaStreamEndCapture() 括起来。见下文。

```cpp
cudaGraph_t graph;
cudaStreamBeginCapture(stream);
kernel_A<<< ..., stream >>>(...);
kernel_B<<< ..., stream >>>(...);
libraryCall(stream);
kernel_C<<< ..., stream >>>(...);
cudaStreamEndCapture(stream, &graph);
```

调用 cudaStreamBeginCapture() 会使流进入捕获模式。当流正在被捕获时，启动到该流中的工作不会入队执行，而是追加到一个正在逐步构建的内部 graph 中。随后通过调用 cudaStreamEndCapture() 返回该 graph，同时结束该流的捕获模式。一个正由流捕获主动

构建的 graph 称为捕获 graph。流捕获可用于除 cudaStreamLegacy（“NULL 流”）之外的任何 CUDA 流。请注意，它可用于 cudaStreamPerThread。若程序正在使用 legacy 流，或许可以将流 0 重定义为每线程流而无需功能上的改变。参见「阻塞与非阻塞流以及默认流」。可用 cudaStreamIsCapturing() 查询某流是否正在被捕获。可使用 cudaStreamBeginCaptureToGraph() 将工作捕获到既有 graph 中。此时不是捕获到内部 graph，而是捕获到用户提供的 graph。


#### 4.2.2.1.2.1 跨流依赖与事件

流捕获可以处理用 cudaEventRecord() 与 cudaStreamWaitEvent() 表达的跨流依赖，前提是所等待的事件是记录到同一捕获 graph 中的。当事件在处于捕获模式的流中被记录时，会产生一个被捕获的事件。被捕获的事件代表捕获 graph 中的一组节点。当某流等待一个被捕获的事件时，若该流尚未处于捕获模式则会进入捕获模式，且该流中的下一项会对被捕获事件中的节点产生额外依赖。随后这两个流被捕获到同一捕获 graph 中。当流捕获中存在跨流依赖时，仍必须在调用 cudaStreamBeginCapture() 的同一流中调用 cudaStreamEndCapture()；这就是源始流。由于基于事件的依赖而正在被捕获到同一捕获 graph 的任何其他流，也必须重新汇合到源始流。如下所示。在调用 cudaStreamEndCapture() 时，所有正在被捕获到同一捕获 graph 的流都会退出捕获模式。未能重新汇合到源始流将导致整体捕获操作失败。

```cpp
// stream1 是源始流
cudaStreamBeginCapture(stream1);
kernel_A<<< ..., stream1 >>>(...);
// 分叉到 stream2
cudaEventRecord(event1, stream1);
cudaStreamWaitEvent(stream2, event1);
kernel_B<<< ..., stream1 >>>(...);
kernel_C<<< ..., stream2 >>>(...);
// 将 stream2 重新汇合到源始流（stream1）
cudaEventRecord(event2, stream2);
cudaStreamWaitEvent(stream1, event2);
kernel_D<<< ..., stream1 >>>(...);
// 在源始流中结束捕获
cudaStreamEndCapture(stream1, &graph);
// stream1 与 stream2 不再处于捕获模式
```

上述代码返回的 graph 如图 25 所示。

**注意**

当某流退出捕获模式时，该流中下一个未被捕获的项（若有）仍会对最近的前一个未被捕获项保持依赖，尽管中间项

已被移除。


#### 4.2.2.1.2.2 禁止与未处理的操作

对正在被捕获的流或被捕获的事件进行同步或查询执行状态是无效的，因为它们并不代表已调度待执行的项。查询或同步涵盖主动流捕获的更宽句柄（例如当任何关联流处于捕获模式时的设备或上下文句柄）的执行状态同样无效。当同一上下文中的任何流正在被捕获，且该流不是用 cudaStreamNonBlocking 创建的时，任何对 legacy 流的尝试使用都是无效的。这是因为 legacy 流句柄始终涵盖这些其他流；向 legacy 流入队会在正在被捕获的流上创建依赖，而查询或同步它会查询或同步正在被捕获的流。因此在这种情况下调用同步 API 也是无效的。同步 API 的一个例子是 cudaMemcpy()，它会向 legacy 流入队工作并在返回前对其同步。

**注意**

作为一般规则，当依赖关系会把已捕获的内容与未被捕获而是入队执行的内容连接起来时，CUDA 倾向于返回错误而不是忽略该依赖。对流进入或退出捕获模式的情况是例外；这会切断紧邻模式转换前后添加到流中的项之间的依赖关系。

通过等待来自正在被捕获且与事件所属捕获 graph 不同的流上的被捕获事件，来合并两个独立的捕获 graph，是无效的。从正在被捕获的流等待未被捕获事件而未指定 cudaEventWaitExternal 标志，是无效的。少数向流入队异步操作的 API 当前在 graph 中不受支持，若在正在被捕获的流上调用将返回错误，例如 cudaStreamAttachMemAsync()。


#### 4.2.2.1.2.3 失效

当在流捕获期间尝试无效操作时，任何关联的捕获 graph 都会失效。当捕获 graph 失效时，对正在被捕获的任何流或与该 graph 关联的被捕获事件的进一步使用都无效并将返回错误，直到用 cudaStreamEndCapture() 结束流捕获。该调用会使关联流退出捕获模式，但也会返回错误值以及 NULL graph。


#### 4.2.2.1.2.4 捕获内省

可用 cudaStreamGetCaptureInfo() 检查主动的流捕获操作。这使用户能够获取捕获状态、该捕获的（每进程）唯一 ID、底层 graph 对象，以及该流中下一个将被捕获的节点的依赖/边数据。

此依赖信息可用于获取该流中最后被捕获的节点的句柄。


#### 4.2.2.1.3 综合运用

图 25 中的示例是一个旨在在概念上展示小型 graph 的简化示例。在利用 CUDA graphs 的应用程序中，无论使用 graph API 还是流捕获都会更复杂。下面的代码片段并排比较了 Graph API 与流捕获，以创建用于执行简单两阶段归约算法的 CUDA graph。图 26 是该 CUDA graph 的示意图，由对以下代码应用 cudaGraphDebugDotPrint 函数（为可读性做了小幅调整）生成，再用 Graphviz 渲染。

![Figure 26](figures/fig-26.png)

**图 26：** 使用两阶段归约核函数的 CUDA graph 示例

Graph API

```cpp
void cudaGraphsManual(float *inputVec_h,
                      float *inputVec_d,
                      double *outputVec_d,
                      double *result_d,
                      size_t inputSize,
                      size_t numOfBlocks)
{
    cudaStream_t streamForGraph;
    cudaGraph_t graph;
    std::vector<cudaGraphNode_t> nodeDependencies;
    cudaGraphNode_t memcpyNode, kernelNode;
```

```cpp
double result_h = 0.0;
cudaStreamCreate(&streamForGraph);
// cudaGraphAddNode 是统一的节点创建 API：对每种
```

,→节点类型一次调用，

```cpp
// 由 cudaGraphNodeParams 结构体驱动（一个 .type 标签 + 每种
```

,→类型参数的联合体）。

```cpp
// 它取代了先前使用的 cudaGraphAddMemcpyNode/
```

,→cudaGraphAddKernelNode 调用。该结构体

```cpp
// 有必须为零的保留字段，因此在下面每个节点前用 "= {}" 重新清零
```

,→。

```cpp
cudaGraphNodeParams nodeParams = {};
cudaMemcpy3DParms memcpyParams = {0};
memcpyParams.srcArray = NULL;
memcpyParams.srcPos = make_cudaPos(0, 0, 0);
memcpyParams.srcPtr = make_cudaPitchedPtr(inputVec_h, sizeof(float) *
```

,→inputSize, inputSize, 1);

```cpp
memcpyParams.dstArray = NULL;
memcpyParams.dstPos = make_cudaPos(0, 0, 0);
memcpyParams.dstPtr = make_cudaPitchedPtr(inputVec_d, sizeof(float) *
```

,→inputSize, inputSize, 1);

```cpp
memcpyParams.extent = make_cudaExtent(sizeof(float) * inputSize, 1, 1);
memcpyParams.kind = cudaMemcpyHostToDevice;
// 创建空 graph；节点与边将在下面添加。
cudaGraphCreate(&graph, 0);
// 节点 1：H2D memcpy——无依赖（NULL, 0），因此可以
```

,→立即开始。

```cpp
// 对于 memcpy 节点，cudaMemcpy3DParms 放入 nodeParams.memcpy.
```

,→copyParams

```cpp
// （.memcpy 联合成员是一个包装结构体，因此复制描述符
```

,→再嵌套一层）。

```cpp
nodeParams = {};
nodeParams.type = cudaGraphNodeTypeMemcpy;
nodeParams.memcpy.copyParams = memcpyParams;
cudaGraphAddNode(&memcpyNode, graph, NULL, /*dependencyData=*/NULL, 0, &
```

,→nodeParams);

```cpp
// 使下一个节点等待此 memcpy 完成后再开始。
nodeDependencies.push_back(memcpyNode);
void *kernelArgs[4] = {(void *)&inputVec_d, (void *)&outputVec_d, &
```

,→inputSize, &numOfBlocks};

```cpp
// 节点 2：第一个归约核函数——依赖于 H2D memcpy 完成。
// 核函数参数直接设置在 .kernel 联合成员上。
nodeParams = {};
nodeParams.type = cudaGraphNodeTypeKernel;
nodeParams.kernel.func = (void *)reduce;
```

```cpp
nodeParams.kernel.gridDim = dim3(numOfBlocks, 1, 1);
nodeParams.kernel.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);
nodeParams.kernel.sharedMemBytes = 0;
nodeParams.kernel.kernelParams = (void **)kernelArgs;
nodeParams.kernel.extra = NULL;
cudaGraphAddNode(
    &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL,
```

,→nodeDependencies.size(), &nodeParams);

```cpp
// 将依赖前移：下一个节点等待此核函数。
nodeDependencies.clear();
nodeDependencies.push_back(kernelNode);
void *kernelArgs2[3] = {(void *)&outputVec_d, (void *)&result_d, &
```

,→numOfBlocks};

```cpp
// 节点 3：最终归约核函数——依赖于节点 2。
nodeParams = {};
nodeParams.type = cudaGraphNodeTypeKernel;
nodeParams.kernel.func = (void *)reduceFinal;
nodeParams.kernel.gridDim = dim3(1, 1, 1);
nodeParams.kernel.blockDim = dim3(THREADS_PER_BLOCK, 1, 1);
nodeParams.kernel.sharedMemBytes = 0;
nodeParams.kernel.kernelParams = kernelArgs2;
nodeParams.kernel.extra = NULL;
cudaGraphAddNode(
    &kernelNode, graph, nodeDependencies.data(), /*dependencyData=*/NULL,
```

,→nodeDependencies.size(), &nodeParams);

```cpp
nodeDependencies.clear();
nodeDependencies.push_back(kernelNode);
memset(&memcpyParams, 0, sizeof(memcpyParams));
memcpyParams.srcArray = NULL;
memcpyParams.srcPos = make_cudaPos(0, 0, 0);
memcpyParams.srcPtr = make_cudaPitchedPtr(result_d, sizeof(double), 1,
```

,→1);

```cpp
memcpyParams.dstArray = NULL;
memcpyParams.dstPos = make_cudaPos(0, 0, 0);
memcpyParams.dstPtr = make_cudaPitchedPtr(&result_h, sizeof(double), 1,
```

,→1);

```cpp
memcpyParams.extent = make_cudaExtent(sizeof(double), 1, 1);
memcpyParams.kind = cudaMemcpyDeviceToHost;
// 节点 4：D2H memcpy——将标量结果复制回主机。
// 同样，复制描述符嵌套在 nodeParams.memcpy.copyParams 中。
nodeParams = {};
nodeParams.type = cudaGraphNodeTypeMemcpy;
nodeParams.memcpy.copyParams = memcpyParams;
cudaGraphAddNode(&memcpyNode, graph, nodeDependencies.data(), /
```

,→*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

```cpp
nodeDependencies.clear();
```

```cpp
nodeDependencies.push_back(memcpyNode);
cudaGraphNode_t hostNode;
callBackData_t hostFnData;
hostFnData.data = &result_h;
hostFnData.fn_name = "cudaGraphsManual";
// 节点 5：主机回调——在 D2H 复制完成后在 CPU 上运行。
// .host 成员是 cudaHostNodeParamsV2（fn + userData，外加一个
```

,→syncMode 字段

```cpp
// 由上面的零初始化保持为 0）。
nodeParams = {};
nodeParams.type = cudaGraphNodeTypeHost;
nodeParams.host.fn = myHostNodeCallback;
nodeParams.host.userData = &hostFnData;
cudaGraphAddNode(&hostNode, graph, nodeDependencies.data(), /
```

,→*dependencyData=*/NULL, nodeDependencies.size(), &nodeParams);

```cpp
size_t numNodes = 0;
cudaGraphGetNodes(graph, NULL, &numNodes);
printf("Graph node count: %zu\n", numNodes);
// 实例化：将 graph 编译为可执行形式（一次性成本）。
// CUDA 在此优化调度；重复启动会复用此结果。
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
// 演示 cudaGraphClone——实践中，克隆在以下情况很有用：当
```

,→多个 CPU

```cpp
// 线程需要并发启动同一 graph，每个线程拥有自己的
```

,→独立 graphExec。

```cpp
cudaGraph_t clonedGraph;
cudaGraphExec_t clonedGraphExec;
cudaGraphClone(&clonedGraph, graph);
cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);
// 每次启动前重新填充主机输入，以便 graph 的 H2D 复制
```

,→处理

```cpp
// 每次都用新数据——一个已实例化的 graph 为不同数据复用。
// 每次迭代的同步确保在我们覆盖缓冲区之前复制完成
```

,→。

```cpp
for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
    init_input(inputVec_h, inputSize);
    cudaGraphLaunch(graphExec, streamForGraph);
    cudaStreamSynchronize(streamForGraph);
}
printf("\nCloned graph:\n");
for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
    init_input(inputVec_h, inputSize);
    cudaGraphLaunch(clonedGraphExec, streamForGraph);
    cudaStreamSynchronize(streamForGraph);
```

```cpp
    }
    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(streamForGraph);
}
```

流捕获

```cpp
void cudaGraphsUsingStreamCapture(float *inputVec_h,
                                  float *inputVec_d,
                                  double *outputVec_d,
                                  double *result_d,
                                  size_t inputSize,
                                  size_t numOfBlocks)
{
    cudaStream_t stream1, streamForGraph;
    cudaGraph_t graph;
    double result_h = 0.0;
    cudaStreamCreate(&stream1);
    cudaStreamCreate(&streamForGraph);
    // 开始捕获：下发到 stream1 的操作被记录，而不执行。
    cudaStreamBeginCapture(stream1, cudaStreamCaptureModeGlobal);
    cudaMemcpyAsync(inputVec_d, inputVec_h, sizeof(float) * inputSize,
```

,→cudaMemcpyDefault, stream1);

```cpp
reduce<<<numOfBlocks, THREADS_PER_BLOCK, 0, stream1>>>(inputVec_d,
```

,→outputVec_d, inputSize, numOfBlocks);

```cpp
reduceFinal<<<1, THREADS_PER_BLOCK, 0, stream1>>>(outputVec_d, result_d,
```

,→numOfBlocks);

```cpp
cudaMemcpyAsync(&result_h, result_d, sizeof(double), cudaMemcpyDefault,
```

,→stream1);

```cpp
callBackData_t hostFnData = {0};
hostFnData.data = &result_h;
hostFnData.fn_name = "cudaGraphsUsingStreamCapture";
cudaLaunchHostFunc(stream1, myHostNodeCallback, &hostFnData);
// 结束捕获：运行时从上面记录的一切构建 graph。
// 所得 graph 在结构上与手动构建的相同。
cudaStreamEndCapture(stream1, &graph);
size_t numNodes = 0;
cudaGraphGetNodes(graph, NULL, &numNodes);
printf("Graph node count: %zu\n", numNodes);
```

```cpp
// 将捕获的 graph 实例化为可执行形式。
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, NULL, NULL, 0);
// 演示 cudaGraphClone——实践中，克隆在以下情况很有用：当
```

,→多个 CPU

```cpp
// 线程需要并发启动同一 graph，每个线程拥有自己的
```

,→独立 graphExec。

```cpp
cudaGraph_t clonedGraph;
cudaGraphExec_t clonedGraphExec;
cudaGraphClone(&clonedGraph, graph);
cudaGraphInstantiate(&clonedGraphExec, clonedGraph, NULL, NULL, 0);
// 每次启动前重新填充主机输入，以便 graph 的 H2D 复制
```

,→处理

```cpp
// 每次都用新数据——一个已实例化的 graph 为不同数据复用。
// 每次迭代的同步确保在我们覆盖缓冲区之前复制完成
```

,→。

```cpp
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(graphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }
    printf("\nCloned graph:\n");
    for (int i = 0; i < GRAPH_LAUNCH_ITERATIONS; i++) {
        init_input(inputVec_h, inputSize);
        cudaGraphLaunch(clonedGraphExec, streamForGraph);
        cudaStreamSynchronize(streamForGraph);
    }
    cudaGraphExecDestroy(graphExec);
    cudaGraphExecDestroy(clonedGraphExec);
    cudaGraphDestroy(graph);
    cudaGraphDestroy(clonedGraph);
    cudaStreamDestroy(stream1);
    cudaStreamDestroy(streamForGraph);
}
```


#### 4.2.2.2 Graph 实例化

一旦 graph 已通过 graph API 或流捕获创建，就必须实例化该 graph 以创建可执行 graph，随后方可启动。假定 cudaGraph_t graph 已成功创建，以下代码将实例化该 graph 并创建可执行 graph cudaGraphExec_t graphExec：

```cpp
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);
```


#### 4.2.2.3 Graph 执行

在 graph 已创建并实例化为可执行 graph 之后，即可启动。假定 cudaGraphExec_t graphExec 已成功创建，以下代码片段将把该 graph 启动到指定流中：

```cpp
cudaGraphLaunch(graphExec, stream);
```

综合以上内容，并使用第 4.2.2.1.2 节中的流捕获示例，以下代码片段将创建 graph、实例化并启动它：

```cpp
cudaGraph_t graph;
cudaStreamBeginCapture(stream);
kernel_A<<< ..., stream >>>(...);
kernel_B<<< ..., stream >>>(...);
libraryCall(stream);
kernel_C<<< ..., stream >>>(...);
cudaStreamEndCapture(stream, &graph);
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0);
cudaGraphLaunch(graphExec, stream);
```


### 4.2.3 更新已实例化的 Graph

当工作流发生变化时，graph 会过时，必须修改。对 graph 结构的重大变更（例如拓扑或节点类型）需要重新实例化，因为与拓扑相关的优化必须重新应用。然而，常见情况是仅节点参数（例如核函数参数与内存地址）发生变化，而 graph 拓扑保持不变。对于这种情况，CUDA 提供了一种轻量级的“Graph 更新”机制，允许在不重建整个 graph 的情况下就地修改某些节点参数，这比重新实例化高效得多。更新在下一次启动 graph 时生效，因此不会影响先前的 graph 启动，即使更新时它们仍在运行。graph 可被反复更新并重新启动，因此可以在流上排队多个更新/启动。CUDA 提供两种更新已实例化 graph 参数的机制：整图更新与单个节点更新。整图更新允许用户提供一个拓扑相同的 cudaGraph_t 对象，其节点包含更新后的参数。单个节点更新允许用户显式更新各个节点的参数。当大量节点需要更新，或调用者不知道 graph 拓扑时（即 graph 来自对库调用的流捕获），使用更新后的 cudaGraph_t 更方便。当变更数量较少且用户持有需要更新的节点的句柄时，优先使用单个节点更新。单个节点更新跳过对未更改节点的拓扑检查与比较，因此在许多情况下可以更高效。CUDA 还提供启用与禁用单个节点而不影响其当前参数的机制。以下各节更详细地解释每种方法。


#### 4.2.3.1 整图更新

cudaGraphExecUpdate() 允许用拓扑相同的 graph（“更新”graph）中的参数来更新已实例化的 graph（“原始 graph”）。更新 graph 的拓扑必须与用于实例化 cudaGraphExec_t 的原始 graph 相同。此外，依赖关系的指定顺序必须匹配。最后，CUDA 需要对汇点节点（无依赖的节点）进行一致排序。CUDA 依赖特定 API 调用的顺序来实现一致的汇点节点排序。更明确地说，遵循以下规则将使 cudaGraphExecUpdate() 确定性地配对原始 graph 与更新 graph 中的节点：

1. 对任何捕获流，在该流上操作的 API 调用必须以相同顺序进行，

包括事件等待以及其他不直接对应节点创建的 API 调用。

2. 直接操纵给定 graph 节点入边的 API 调用（包括被捕获的

流 API、节点添加 API，以及边添加/移除 API）必须以相同顺序进行。此外，当依赖关系以数组形式指定给这些 API 时，

这些数组内部依赖关系的指定顺序也必须匹配。

3. 汇点节点必须一致排序。汇点节点是在调用 cudaGraphExecUpdate() 时最终 graph 中没有依赖节点/出边的节点。以下操作会影响汇点节点排序（若存在），并且必须（作为一个组合集合）

以相同顺序进行：

- 导致汇点节点的节点添加 API。
- 导致某节点成为汇点节点的边移除。
- cudaStreamUpdateCaptureDependencies()，若它从捕获流的依赖集中移除一个汇点节点。
- cudaStreamEndCapture()。

以下示例展示如何使用该 API 更新已实例化的 graph：

```cpp
cudaGraphExec_t graphExec = NULL;
for (int i = 0; i < 10; i++) {
    cudaGraph_t graph;
    cudaGraphExecUpdateResult updateResult;
    cudaGraphNode_t errorNode;
    // 本例中我们使用流捕获创建 graph。
    // 也可以使用 Graph API 生成 graph。
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    // 调用用户定义的、基于流的工作负载，例如
    do_cuda_work(stream);
    cudaStreamEndCapture(stream, &graph);
    // 若我们已经实例化了 graph，尝试直接更新它
    // 以避免实例化开销
    if (graphExec != NULL) {
        // 若 graph 更新失败，errorNode 将被设置为
        // 导致失败的节点，updateResult 将被设置为
        // 原因代码。
```

```cpp
        cudaGraphExecUpdate(graphExec, graph, &errorNode, &updateResult);
    }
    // 在第一次迭代期间实例化，或每当更新
    // 因任何原因失败时实例化
    if (graphExec == NULL || updateResult != cudaGraphExecUpdateSuccess) {
        // 若先前的更新失败，在重新实例化之前
        // 销毁 cudaGraphExec_t
        if (graphExec != NULL) {
            cudaGraphExecDestroy(graphExec);
        }
        // 从 graph 实例化 graphExec。此处未使用
        // 错误节点与错误消息参数。
        cudaGraphInstantiate(&graphExec, graph, 0);
    }
    cudaGraphDestroy(graph);
    cudaGraphLaunch(graphExec, stream);
    cudaStreamSynchronize(stream);
}
```

典型工作流是使用流捕获或 graph API 创建初始 cudaGraph_t。然后照常实例化并启动 cudaGraph_t。在初始启动之后，用与初始 graph 相同的方法创建新的 cudaGraph_t，并调用 cudaGraphExecUpdate()。若 graph 更新成功（由上例中的 updateResult 参数指示），则启动更新后的 cudaGraphExec_t。若更新因任何原因失败，则调用 cudaGraphExecDestroy() 与 cudaGraphInstantiate() 以销毁原始 cudaGraphExec_t 并实例化一个新的。也可以直接更新 cudaGraph_t 节点（即使用 cudaGraphKernelNodeSetParams()），随后更新 cudaGraphExec_t，但使用下一节介绍的显式节点更新 API 更为高效。条件句柄标志与默认值作为 graph 更新的一部分被更新。关于用法与当前限制，请参见 Graph API。


#### 4.2.3.2 单个节点更新

已实例化的 graph 节点参数可直接更新。这消除了实例化开销以及创建新 cudaGraph_t 的开销。若需要更新的节点数相对于 graph 中的节点总数较少，则最好逐个更新节点。以下方法可用于更新 cudaGraphExec_t 节点：

**表 8：** 单个节点更新 API

| API | 节点类型 |
| --- | --- |
| cudaGraphExecKernelNodeSetParams() | 核函数节点 |
| cudaGraphExecMemcpyNodeSetParams() | 内存复制节点 |
| cudaGraphExecMemsetNodeSetParams() | 内存设置节点 |
| cudaGraphExecHostNodeSetParams() | 主机节点 |
| cudaGraphExecChildGraphNodeSetParams() | 子 graph 节点 |
| cudaGraphExecEventRecordNodeSetEvent() | 事件记录节点 |
| cudaGraphExecEventWaitNodeSetEvent() | 事件等待节点 |
|  | 外部信号量信号 |
| cudaGraphExecExternalSemaphoresSignalNodeSet￾Params() |  |
|  | 节点 |
| cudaGraphExecExternalSemaphoresWaitNodeSetParams() | 外部信号量等待节点 |
| 关于用法与当前限制，请参见 Graph API。 |  |


#### 4.2.3.3 单个节点启用

已实例化 graph 中的核函数、memset 与 memcpy 节点可使用 cudaGraphNodeSetEnabled() API 启用或禁用。这允许创建一个包含所需功能超集的 graph，并可针对每次启动进行定制。节点的启用状态可用 cudaGraphNodeGetEnabled() API 查询。被禁用的节点在功能上等价于空节点，直到重新启用。启用/禁用节点不影响节点参数。启用状态不受单个节点更新或使用 cudaGraphExecUpdate() 的整图更新影响。在节点被禁用时进行的参数更新将在节点重新启用时生效。关于用法与当前限制，请参见 Graph API。


#### 4.2.3.4 Graph 更新限制

| 核函数节点： |  |  |
| --- | --- | --- |
|  | ▶函数的所属上下文不能更改。 |  |
|  | ▶原先函数未使用 CUDA 动态并行的节点不能更新为 |  |
|  |  | 使用 CUDA 动态并行的函数。 |
| cudaMemset 与 cudaMemcpy 节点： |  |  |
|  | ▶操作数被分配/映射到的 CUDA 设备不能更改。 |  |
|  | ▶源/目标内存必须从与原始 |  |
|  |  | 源/目标内存相同的上下文分配。 |
|  | ▶仅 1D 的 cudaMemset/cudaMemcpy 节点可以更改。 |  |
| 额外的 memcpy 节点限制： |  |  |
|  | ▶更改源或目标内存类型（即 cudaPitchedPtr、cudaArray_t、 |  |
|  |  | 等），或传输类型（即 cudaMemcpyKind）不受支持。 |

外部信号量等待节点与记录节点：

- 更改信号量数量不受支持。

条件节点：

- 句柄创建与赋值的顺序必须在各 graph 之间匹配。
- 更改节点参数不受支持（即条件中的 graph 数量、节点上下文等）。
- 更改条件体 graph 内节点的参数须遵循上述规则。

内存节点：

- 若 cudaGraph_t 当前已作为不同的 cudaGraphExec_t 被实例化，则无法用该 cudaGraph_t 更新 cudaGraphExec_t。

对主机节点、事件记录节点或事件等待节点的更新没有限制。


### 4.2.4 条件 Graph 节点

条件节点允许对包含在条件节点内的 graph 进行条件执行与循环。这使得动态与迭代工作流可以完全在 graph 内表示，并释放主机 CPU 以并行执行其他工作。条件值的求值在设备上于条件节点的依赖已满足时进行。条件节点可以是以下类型之一：

- 条件 IF 节点：在节点执行时若条件值非零则执行其体 graph 一次。可提供可选的第二个体 graph，在节点执行时若条件值为零则执行该体 graph 一次。
- 条件 WHILE 节点：在节点执行时若条件值非零则执行其体 graph，并将继续执行其体 graph，直到条件值为零。
- 条件 SWITCH 节点：在条件值等于 n 时执行从零开始索引的第 n 个体 graph 一次。若条件值不对应任何体 graph，则不启动任何体 graph。

条件值通过条件句柄访问，该句柄必须在节点之前创建。条件值可由设备代码使用 cudaGraphSetConditional() 设置。创建句柄时也可指定默认值，该默认值在每次 graph 启动时应用。创建条件节点时，会创建一个空 graph，并将句柄返回给用户以便填充该 graph。此条件体 graph 可用 graph API 或 cudaStreamBeginCaptureToGraph() 填充。条件节点可以嵌套。


#### 4.2.4.1 条件句柄

条件值由 cudaGraphConditionalHandle 表示，并由 cudaGraphConditionalHandleCreate() 创建。句柄必须与单个条件节点关联。句柄不能被销毁，因此无需跟踪它们。若创建句柄时指定了 cudaGraphCondAssignDefault，则条件值将在每次 graph 执行开始时初始化为指定的默认值。若未提供该标志，则每次 graph 执行开始时条件值未定义，代码不应假定条件值在各次执行之间保持不变。

与句柄关联的默认值与标志将在整图更新期间被更新。


#### 4.2.4.2 条件节点体 Graph 要求

一般要求：

- graph 的节点必须全部驻留在单个设备上。
- graph 只能包含核函数节点、空节点、memcpy 节点、memset 节点、子 graph 节点以及条件节点。

核函数节点：

- graph 中的核函数不允许使用 CUDA 动态并行或设备 Graph 启动。
- 只要未使用 MPS，就允许协作启动。

Memcpy/Memset 节点：

- 仅允许涉及设备内存和/或页锁定的设备映射主机内存的复制/memset。
- 不允许涉及 CUDA 数组的复制/memset。
- 两个操作数在实例化时都必须可从当前设备访问。请注意，即使目标是另一设备上的内存，复制操作也将从 graph 所驻留的设备执行。


#### 4.2.4.3 条件 IF 节点

若节点执行时条件非零，则 IF 节点的体 graph 将执行一次。下图描绘了一个 3 节点 graph，其中中间节点 B 是条件节点：

![Figure 27](figures/fig-27.png)

**图 27：** 条件 IF 节点 以下代码说明了包含 IF 条件节点的 graph 的创建。条件的默认值使用上游核函数设置。条件的体使用 graph API 填充。

```cpp
__global__ void setHandle(cudaGraphConditionalHandle handle, int value)
{
    ...
    // 将条件值设置为传递给核函数的值
    cudaGraphSetConditional(handle, value);
    ...
```

```cpp
}
void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;
    // 创建 graph
    cudaGraphCreate(&graph, 0);
    // 创建条件句柄；因为未提供默认值，
```

,→每次 graph 执行开始时条件值未定义

```cpp
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph);
// 使用条件上游的核函数设置句柄值
cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
params.kernel.func = (void *)setHandle;
params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.
```

,→z = 1;

```cpp
params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.
```

,→blockDim.z = 1;

```cpp
    params.kernel.kernelParams = kernelArgs;
    kernelArgs[0] = &handle;
    kernelArgs[1] = &value;
    cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);
    // 创建并添加条件节点
    cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
    cParams.conditional.handle = handle;
    cParams.conditional.type = cudaGraphCondTypeIf;
    cParams.conditional.size = 1; // 仅有一个 "if" 体 graph
    cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);
    // 获取条件节点的体 graph
    cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];
    // 填充 IF 条件节点的体 graph
    ...
    cudaGraphAddNode(&node, bodyGraph, nullptr, nullptr, 0, &params);
    // 实例化并启动 graph
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();
    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```

IF 节点还可以有一个可选的第二个体 graph，在节点执行时若条件值为零则执行一次。

```cpp
void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;
    // 创建 graph
    cudaGraphCreate(&graph, 0);
    // 创建条件句柄；因为未提供默认值，
```

,→每次 graph 执行开始时条件值未定义

```cpp
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph);
// 使用条件上游的核函数设置句柄值
cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
params.kernel.func = (void *)setHandle;
params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.
```

,→z = 1;

```cpp
params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.
```

,→blockDim.z = 1;

```cpp
params.kernel.kernelParams = kernelArgs;
kernelArgs[0] = &handle;
kernelArgs[1] = &value;
cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);
// 创建并添加 IF 条件节点
cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
cParams.conditional.handle = handle;
cParams.conditional.type = cudaGraphCondTypeIf;
cParams.conditional.size = 2; // 同时有 "if" 与 "else"
```

,→体 graph

```cpp
cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);
// 获取条件节点的体 graph
cudaGraph_t ifBodyGraph = cParams.conditional.phGraph_out[0];
cudaGraph_t elseBodyGraph = cParams.conditional.phGraph_out[1];
// 填充 IF 条件节点的体 graph
...
cudaGraphAddNode(&node, ifBodyGraph, nullptr, nullptr, 0, &params);
...
cudaGraphAddNode(&node, elseBodyGraph, nullptr, nullptr, 0, &params);
// 实例化并启动 graph
cudaGraphInstantiate(&graphExec, graph, 0);
cudaGraphLaunch(graphExec, 0);
cudaDeviceSynchronize();
```

```cpp
    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```


#### 4.2.4.4 条件 WHILE 节点

只要条件非零，WHILE 节点的体 graph 就会执行。条件将在节点执行时以及体 graph 完成后求值。下图描绘了一个 3 节点 graph，其中中间节点 B 是条件节点：

![Figure 28](figures/fig-28.png)

**图 28：** 条件 WHILE 节点 以下代码说明了包含 WHILE 条件节点的 graph 的创建。使用 cudaGraphCondAssignDefault 创建句柄以避免需要上游核函数。条件的体使用 graph API 填充。

```cpp
__global__ void loopKernel(cudaGraphConditionalHandle handle, char *dPtr)
{
   // 递减 dPtr 的值，一旦 dPtr
```

,→为 0 则将条件值设为 0

```cpp
   if (--(*dPtr) == 0) {
      cudaGraphSetConditional(handle, 0);
   }
}
void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    // 分配一字节设备内存用作输入
    char *dPtr;
    cudaMalloc((void **)&dPtr, 1);
    // 创建 graph
    cudaGraphCreate(&graph, 0);
    // 创建默认值为 1 的条件句柄
```

```cpp
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph, 1,
```

,→cudaGraphCondAssignDefault);

```cpp
// 创建并添加 WHILE 条件节点
cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
cParams.conditional.handle = handle;
cParams.conditional.type = cudaGraphCondTypeWhile;
cParams.conditional.size = 1;
cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &cParams);
// 获取条件节点的体 graph
cudaGraph_t bodyGraph = cParams.conditional.phGraph_out[0];
// 填充条件节点的体 graph
cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
params.kernel.func = (void *)loopKernel;
params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.
```

,→z = 1;

```cpp
params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.
```

,→blockDim.z = 1;

```cpp
params.kernel.kernelParams = kernelArgs;
kernelArgs[0] = &handle;
kernelArgs[1] = &dPtr;
cudaGraphAddNode(&node, bodyGraph, nullptr, nullptr, 0, &params);
// 初始化设备内存、实例化并启动 graph
cudaMemset(dPtr, 10, 1); // 将 dPtr 设为 10；循环将运行直到 dPtr
```

,→为 0

```cpp
    cudaGraphInstantiate(&graphExec, graph, 0);
    cudaGraphLaunch(graphExec, 0);
    cudaDeviceSynchronize();
    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
    cudaFree(dPtr);
}
```


#### 4.2.4.5 条件 SWITCH 节点

若节点执行时条件等于 n，则 SWITCH 节点从零开始索引的第 n 个体 graph 将执行一次。下图描绘了一个 3 节点 graph，其中中间节点 B 是条件节点：以下代码说明了包含 SWITCH 条件节点的 graph 的创建。条件值使用上游核函数设置。条件的各体使用 graph API 填充。

```cpp
__global__ void setHandle(cudaGraphConditionalHandle handle, int value)
{
    ...
```

![Figure 29](figures/fig-29.png)

**图 29：** 条件 SWITCH 节点

```cpp
    // 将条件值设置为传递给核函数的值
    cudaGraphSetConditional(handle, value);
    ...
}
void graphSetup() {
    cudaGraph_t graph;
    cudaGraphExec_t graphExec;
    cudaGraphNode_t node;
    void *kernelArgs[2];
    int value = 1;
    // 创建 graph
    cudaGraphCreate(&graph, 0);
    // 创建条件句柄；因为未提供默认值，
```

,→每次 graph 执行开始时条件值未定义

```cpp
cudaGraphConditionalHandle handle;
cudaGraphConditionalHandleCreate(&handle, graph);
// 使用条件上游的核函数设置句柄值
cudaGraphNodeParams params = { cudaGraphNodeTypeKernel };
params.kernel.func = (void *)setHandle;
params.kernel.gridDim.x = params.kernel.gridDim.y = params.kernel.gridDim.
```

,→z = 1;

```cpp
params.kernel.blockDim.x = params.kernel.blockDim.y = params.kernel.
```

,→blockDim.z = 1;

```cpp
params.kernel.kernelParams = kernelArgs;
kernelArgs[0] = &handle;
kernelArgs[1] = &value;
cudaGraphAddNode(&node, graph, nullptr, nullptr, 0, &params);
// 创建并添加条件 SWITCH 节点
cudaGraphNodeParams cParams = { cudaGraphNodeTypeConditional };
cParams.conditional.handle = handle;
cParams.conditional.type = cudaGraphCondTypeSwitch;
cParams.conditional.size = 5;
cudaGraphAddNode(&node, graph, &node, nullptr, 1, &cParams);
// 获取条件节点的体 graph
cudaGraph_t *bodyGraphs = cParams.conditional.phGraph_out;
// 填充 SWITCH 条件节点的体 graph
...
cudaGraphAddNode(&node, bodyGraphs[0], nullptr, nullptr, 0, &params);
...
cudaGraphAddNode(&node, bodyGraphs[4], NULL, 0, &params);
// 实例化并启动 graph
cudaGraphInstantiate(&graphExec, graph, 0);
cudaGraphLaunch(graphExec, 0);
cudaDeviceSynchronize();
```

```cpp
    // 清理
    cudaGraphExecDestroy(graphExec);
    cudaGraphDestroy(graph);
}
```


### 4.2.5 Graph 内存节点


#### 4.2.5.1 简介

Graph 内存节点允许 graph 创建并拥有内存分配。Graph 内存节点具有 GPU 有序的生命周期语义，规定何时允许在设备上访问内存。这些 GPU 有序生命周期语义使驱动管理的内存复用成为可能，并与流序分配 API cudaMallocAsync 与 cudaFreeAsync 相匹配，后者在创建 graph 时可被捕获。Graph 分配在 graph 的整个生命周期（包括重复实例化与启动）中具有固定地址。这使得内存可被 graph 内的其他操作直接引用而无需 graph 更新，即使 CUDA 更改了底层物理内存。在 graph 内，图有序生命周期不重叠的分配可以使用相同的底层物理内存。CUDA 可能跨多个 graph 为分配复用同一物理内存，并根据 GPU 有序生命周期语义对虚拟地址映射进行别名。例如，当不同 graph 启动到同一流中时，CUDA 可能对同一物理内存做虚拟别名，以满足具有单 graph 生命周期的分配的需要。


#### 4.2.5.2 API 基础

Graph 内存节点是表示内存分配或释放动作的 graph 节点。作为简写，分配内存的节点称为分配节点。同样，释放内存的节点称为释放节点。由分配节点创建的分配称为 graph 分配。CUDA 在节点创建时为 graph 分配指定虚拟地址。虽然这些虚拟地址在分配节点的生命周期内是固定的，但分配内容在释放操作之后并不持久，并可能被引用不同分配的访问所覆盖。每次 graph 运行时，graph 分配都被视为重新创建。graph 分配的生命周期不同于节点的生命周期，它在 GPU 执行到达分配 graph 节点时开始，并在发生以下情况之一时结束：

- GPU 执行到达释放 graph 节点
- GPU 执行到达释放用的 cudaFreeAsync() 流调用
- 在对 cudaFree() 的释放调用时立即结束 注意 Graph 销毁不会自动释放任何仍存活的 graph 分配内存，即使它

结束了分配节点的生命周期。该分配随后必须在另一个 graph 中释放，或使用 cudaFreeAsync()/cudaFree()。

正如其他 graph 结构一样，graph 内存节点在 graph 内由依赖边排序。程序必须保证访问 graph 内存的操作：

- 排序在分配节点之后
- 排序在释放该内存的操作之前

Graph 分配的生命周期根据 GPU 执行开始并通常结束（而不是根据 API 调用）。GPU 排序是工作在 GPU 上运行的顺序，而不是工作入队或被描述的顺序。因此，graph 分配被视为“GPU 有序的”。


#### 4.2.5.2.1 Graph 节点 API

Graph 内存节点可用节点创建 API cudaGraphAddNode 显式创建。添加 cudaGraphNodeTypeMemAlloc 节点时分配的地址通过所传入的 cudaGraphNodeParams 结构体的 alloc::dptr 字段返回给用户。分配 graph 内所有使用 graph 分配的操作必须排序在分配节点之后。类似地，任何释放节点必须排序在 graph 内对该分配的所有使用之后。释放节点使用 cudaGraphAddNode 与节点类型 cudaGraphNodeTypeMemFree 创建。下图中有一个带有分配与释放节点的示例 graph。核函数节点 a、b 与 c 排序在分配节点之后、释放节点之前，以便这些核函数可以访问该分配。核函数节点 e 未排序在分配节点之后，因此不能安全访问该内存。核函数节点 d 未排序在释放节点之前，因此不能安全访问该内存。以下代码片段建立了该图中的 graph：

```cpp
// 创建 graph——初始为空
cudaGraphCreate(&graph, 0);
// 基本分配的参数
cudaGraphNodeParams params = { cudaGraphNodeTypeMemAlloc };
params.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
params.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// 指定设备 0 为驻留设备
params.alloc.poolProps.location.id = 0;
params.alloc.bytesize = size;
cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &params);
// 创建使用 graph 分配的核函数节点
cudaGraphNodeParams nodeParams = { cudaGraphNodeTypeKernel };
nodeParams.kernel.kernelParams[0] = params.alloc.dptr;
// ...设置其他核函数节点参数...
// 将核函数节点添加到 graph
cudaGraphAddNode(&a, graph, &allocNode, NULL, 1, &nodeParams);
cudaGraphAddNode(&b, graph, &a, NULL, 1, &nodeParams);
cudaGraphAddNode(&c, graph, &a, NULL, 1, &nodeParams);
cudaGraphNode_t dependencies[2];
// 核函数节点 b 与 c 正在使用 graph 分配，因此释放节点
```

,→必须依赖它们。由于节点 b 对节点 a 的依赖建立了间接依赖，释放节点无需显式依赖节点 a。

```cpp
dependencies[0] = b;
```

![Figure 30](figures/fig-30.png)

**图 30：** 核函数节点

```cpp
dependencies[1] = c;
cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = params.alloc.dptr;
cudaGraphAddNode(&freeNode, graph, dependencies, NULL, 2, freeNodeParams);
// 释放节点不依赖核函数节点 d，因此后者不得访问已释放的
```

,→graph 分配。

```cpp
cudaGraphAddNode(&d, graph, &c, NULL, 1, &nodeParams);
// 节点 e 不依赖分配节点，因此不得访问该
```

,→分配。即使 freeNode 依赖于核函数节点 e，这一点也成立。

```cpp
cudaGraphAddNode(&e, graph, NULL, NULL, 0, &nodeParams);
```


#### 4.2.5.2.2 流捕获

Graph 内存节点可通过捕获相应的流序分配与释放调用 cudaMallocAsync 与 cudaFreeAsync 来创建。在这种情况下，被捕获的分配 API 返回的虚拟地址可被 graph 内的其他操作使用。由于流序依赖将被捕获到 graph 中，流序分配 API 的排序要求保证 graph 内存节点相对于被捕获的流操作正确排序（对于正确编写的流代码）。为清晰起见忽略核函数节点 d 与 e，以下代码片段展示如何使用流捕获创建上一图中的 graph：

```cpp
cudaMallocAsync(&dptr, size, stream1);
kernel_A<<< ..., stream1 >>>(dptr, ...);
// 分叉到 stream2
cudaEventRecord(event1, stream1);
cudaStreamWaitEvent(stream2, event1);
kernel_B<<< ..., stream1 >>>(dptr, ...);
// 事件依赖被转换为 graph 依赖，因此捕获
```

,→kernel C 所创建的核函数节点将依赖于捕获 cudaMallocAsync 调用所创建的分配节点。

```cpp
kernel_C<<< ..., stream2 >>>(dptr, ...);
// 将 stream2 重新汇合到源始流（stream1）
cudaEventRecord(event2, stream2);
cudaStreamWaitEvent(stream1, event2);
// 释放依赖于所有访问该内存的工作。
cudaFreeAsync(dptr, stream1);
// 在源始流中结束捕获
cudaStreamEndCapture(stream1, &graph);
```


#### 4.2.5.2.3 在分配 Graph 之外访问与释放 Graph 内存

Graph 分配不必由分配 graph 释放。当 graph 不释放某分配时，该分配在 graph 执行之后仍然存在，并可被后续 CUDA 操作访问。只要访问操作通过 CUDA 事件及其他流排序机制排序在分配之后，这些分配就可在另一个 graph 中访问，或直接使用流操作访问。分配随后可通过常规的 cudaFree、cudaFreeAsync 调用释放，或通过启动带有相应释放节点的另一个 graph 释放，或通过随后再次启动分配 graph（若它是用 cudaGraphInstantiateFlagAutoFreeOnLaunch 标志实例化的）释放。在内存被释放之后访问它是非法的——释放操作必须使用 graph 依赖、CUDA 事件及其他流排序机制排序在所有访问该内存的操作之后。

**注意**

由于 graph 分配可能共享底层物理内存，释放操作必须排序在所有设备操作完成之后。带外同步（例如计算核函数内基于内存的同步）不足以在内存写与释放操作之间建立排序。更多信息参见与一致性与连贯性相关的虚拟别名支持规则。以下三个代码片段演示在分配 graph 之外访问 graph 分配，并分别通过：使用单个流、使用流之间的事件，以及使用烘焙到分配与释放 graph 中的事件，正确建立排序。首先，通过使用单个流建立排序：

```cpp
// 分配 graph 的内容
void *dptr;
cudaGraphNodeParams params = { cudaGraphNodeTypeMemAlloc };
params.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
params.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
params.alloc.bytesize = size;
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &params);
dptr = params.alloc.dptr;
cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);
cudaGraphLaunch(allocGraphExec, stream);
kernel<<< ..., stream >>>(dptr, ...);
cudaFreeAsync(dptr, stream);
```

其次，通过记录并等待 CUDA 事件建立排序：

```cpp
// 分配 graph 的内容
void *dptr;
// 分配 graph 的内容
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &allocNodeParams);
dptr = allocNodeParams.alloc.dptr;
// 消费/释放 graph 的内容
kernelNodeParams.kernel.kernelParams[0] = allocNodeParams.alloc.dptr;
```

```cpp
cudaGraphAddNode(&freeNode, freeGraph, NULL, NULL, 1, dptr);
cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);
cudaGraphInstantiate(&freeGraphExec, freeGraph, 0);
cudaGraphLaunch(allocGraphExec, allocStream);
// 建立 stream2 对分配节点的依赖
// 注意：该依赖也可以通过流
```

,→同步操作建立

```cpp
cudaEventRecord(allocEvent, allocStream);
cudaStreamWaitEvent(stream2, allocEvent);
kernel<<< ..., stream2 >>> (dptr, ...);
// 建立流 3 与分配使用之间的依赖
cudaStreamRecordEvent(streamUseDoneEvent, stream2);
cudaStreamWaitEvent(stream3, streamUseDoneEvent);
// 现在可以安全启动释放 graph，它也可以访问该内存
cudaGraphLaunch(freeGraphExec, stream3);
```

第三，通过使用 graph 外部事件节点建立排序：

```cpp
// 分配 graph 的内容
void *dptr;
cudaEvent_t allocEvent; // 指示分配将何时就绪
```

,→可供使用的事件。

```cpp
cudaEvent_t streamUseDoneEvent; // 指示流操作
```

,→何时完成对该分配的使用的事件。

```cpp
// 带有事件记录节点的分配 graph 的内容
cudaGraphAddNode(&allocNode, allocGraph, NULL, NULL, 0, &allocNodeParams);
dptr = allocNodeParams.alloc.dptr;
// 注意：此事件记录节点依赖于分配节点
cudaGraphNodeParams allocEventNodeParams = { cudaGraphNodeTypeEventRecord };
allocEventNodeParams.eventRecord.event = allocEvent;
cudaGraphAddNode(&recordNode, allocGraph, &allocNode, NULL, 1,
```

,→allocEventNodeParams);

```cpp
cudaGraphInstantiate(&allocGraphExec, allocGraph, 0);
// 带有事件等待节点的消费/释放 graph 的内容
cudaGraphNodeParams streamWaitEventNodeParams = { cudaGraphNodeTypeEventWait }
```

,→;

```cpp
streamWaitEventNodeParams.eventWait.event = streamUseDoneEvent;
cudaGraphAddNode(&streamUseDoneEventNode, waitAndFreeGraph, NULL, NULL, 0,
```

,→streamWaitEventNodeParams);

```cpp
cudaGraphNodeParams allocWaitEventNodeParams = { cudaGraphNodeTypeEventWait };
allocWaitEventNodeParams.eventWait.event = allocEvent;
cudaGraphAddNode(&allocReadyEventNode, waitAndFreeGraph, NULL, NULL, 0,
```

,→allocWaitEventNodeParams);

```cpp
kernelNodeParams->kernelParams[0] = allocNodeParams.alloc.dptr;
// allocReadyEventNode 为在消费
```

,→graph 中使用提供与分配节点的排序。

```cpp
cudaGraphAddNode(&kernelNode, waitAndFreeGraph, &allocReadyEventNode, NULL, 1,
```

,→ &kernelNodeParams);

```cpp
// 释放节点必须排序在外部与内部用户之后。
// 因此该节点必须同时依赖 kernelNode 与
```

,→streamUseDoneEventNode。

```cpp
dependencies[0] = kernelNode;
dependencies[1] = streamUseDoneEventNode;
cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = dptr;
cudaGraphAddNode(&freeNode, waitAndFreeGraph, &dependencies, NULL, 2,
```

,→freeNodeParams);

```cpp
cudaGraphInstantiate(&waitAndFreeGraphExec, waitAndFreeGraph, 0);
cudaGraphLaunch(allocGraphExec, allocStream);
// 建立 stream2 对事件节点的依赖以满足排序
```

,→要求

```cpp
cudaStreamWaitEvent(stream2, allocEvent);
kernel<<< ..., stream2 >>> (dptr, ...);
cudaStreamRecordEvent(streamUseDoneEvent, stream2);
// waitAndFreeGraphExec 中的事件等待节点建立对
```

,→"readyForFreeEvent" 的依赖，这是防止在 stream two 中运行的核函数在执行顺序上于释放节点之后访问该分配所需要的。

```cpp
cudaGraphLaunch(waitAndFreeGraphExec, stream3);
```


#### 4.2.5.2.4 cudaGraphInstantiateFlagAutoFreeOnLaunch

在正常情况下，若 graph 仍有未释放的内存分配，CUDA 将阻止其重新启动，因为同一地址上的多个分配会泄漏内存。用 cudaGraphInstantiateFlagAutoFreeOnLaunch 标志实例化 graph 允许在仍有未释放分配时重新启动该 graph。在这种情况下，启动会自动插入对未释放分配的异步释放。启动时自动释放对单生产者多消费者算法很有用。在每次迭代中，生产者 graph 创建若干分配，并根据运行时条件，由不同集合的消费者访问这些分配。这种可变执行序列意味着消费者不能释放这些分配，因为后续消费者可能需要访问。启动时自动释放意味着启动循环无需跟踪生产者的分配——相反，该信息保持隔离在生产者的创建与销毁逻辑中。一般而言，启动时自动释放简化了否则需要在每次重新启动前释放 graph 拥有的所有分配的算法。

**注意**

cudaGraphInstantiateFlagAutoFreeOnLaunch 标志不会改变 graph 销毁的行为。应用程序必须显式释放未释放的内存以避免内存泄漏，即使对于用该标志实例化的 graph 也是如此。以下代码展示如何使用 cudaGraphInstantiateFlagAutoFreeOnLaunch 简化单生产者/多消费者算法：

```cpp
// 创建分配内存并用数据填充的生产者 graph
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
cudaMallocAsync(&data1, blocks * threads, cudaStreamPerThread);
cudaMallocAsync(&data2, blocks * threads, cudaStreamPerThread);
produce<<<blocks, threads, 0, cudaStreamPerThread>>>(data1, data2);
...
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&producer,
                              graph,
                              cudaGraphInstantiateFlagAutoFreeOnLaunch);
cudaGraphDestroy(graph);
// 通过捕获异步库调用创建第一个消费者 graph
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
consumerFromLibrary(data1, cudaStreamPerThread);
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&consumer1, graph, 0); //常规实例化
cudaGraphDestroy(graph);
// 创建第二个消费者 graph
cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal);
consume2<<<blocks, threads, 0, cudaStreamPerThread>>>(data2);
...
cudaStreamEndCapture(cudaStreamPerThread, &graph);
cudaGraphInstantiateWithFlags(&consumer2, graph, 0);
cudaGraphDestroy(graph);
// 在循环中启动
bool launchConsumer2 = false;
do {
    cudaGraphLaunch(producer, myStream);
    cudaGraphLaunch(consumer1, myStream);
    if (launchConsumer2) {
        cudaGraphLaunch(consumer2, myStream);
    }
} while (determineAction(&launchConsumer2));
cudaFreeAsync(data1, myStream);
cudaFreeAsync(data2, myStream);
cudaGraphExecDestroy(producer);
cudaGraphExecDestroy(consumer1);
cudaGraphExecDestroy(consumer2);
```


#### 4.2.5.2.5 子 Graph 中的内存节点

CUDA 12.9 引入了将子 graph 所有权移动到父 graph 的能力。被移动到父级的子 graph 允许包含内存分配与释放节点。这使得包含分配或释放节点的子 graph 可以在加入父 graph 之前独立构建。子 graph 被移动之后适用以下限制：

- 不能被独立实例化或销毁。
- 不能作为单独父 graph 的子 graph 添加。
- 不能用作 cuGraphExecUpdate 的参数。
- 不能再添加额外的内存分配或释放节点。

```cpp
// 创建子 graph
cudaGraphCreate(&child, 0);
// 基本分配的参数
cudaGraphNodeParams allocNodeParams = { cudaGraphNodeTypeMemAlloc };
allocNodeParams.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
allocNodeParams.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// 指定设备 0 为驻留设备
allocNodeParams.alloc.poolProps.location.id = 0;
allocNodeParams.alloc.bytesize = size;
cudaGraphAddNode(&allocNode, child, NULL, NULL, 0, &allocNodeParams);
// 使用该分配的其他节点可在此添加
cudaGraphNodeParams freeNodeParams = { cudaGraphNodeTypeMemFree };
freeNodeParams.free.dptr = allocNodeParams.alloc.dptr;
cudaGraphAddNode(&freeNode, child, &allocNode, NULL, 1, freeNodeParams);
// 创建父 graph
cudaGraphCreate(&parent, 0);
// 将子 graph 移动到父 graph
cudaGraphNodeParams childNodeParams = { cudaGraphNodeTypeGraph };
childNodeParams.graph.graph = child;
childNodeParams.graph.ownership = cudaGraphChildGraphOwnershipMove;
cudaGraphAddNode(&parentNode, parent, NULL, NULL, 0, &childNodeParams);
```


#### 4.2.5.3 优化的内存复用

CUDA 以两种方式复用内存：

- graph 内的虚拟与物理内存复用基于虚拟地址分配，与流序分配器类似。
- graph 之间的物理内存复用通过虚拟别名完成：不同 graph 可将同一物理内存映射到它们唯一的虚拟地址。


#### 4.2.5.3.1 Graph 内的地址复用

CUDA 可通过将相同的虚拟地址范围分配给生命周期不重叠的不同分配，在 graph 内复用内存。由于虚拟地址可能被复用，指向生命周期不相交的不同分配的指针不保证唯一。下图展示添加一个新的分配节点（2），它可以复用由依赖节点（1）释放的地址。

![Figure 31](figures/fig-31.png)

**图 31：** 添加新的分配节点 2


#### 4.2.5.3.2 物理内存管理与共享

CUDA 负责在 GPU 顺序到达分配节点之前将物理内存映射到虚拟地址。作为对内存占用与映射开销的优化，若多个 graph 不会同时运行，它们可为不同分配使用同一物理内存；然而，若物理页绑定到多于一个正在执行的 graph，或绑定到仍未释放的 graph 分配，则不能复用。CUDA 可在 graph 实例化、启动或执行期间的任何时候更新物理内存映射。CUDA 也可能在未来的 graph 启动之间引入同步，以防止存活的 graph 分配引用同一物理内存。与任何分配—释放—分配模式一样，若程序在分配生命周期之外访问指针，错误访问可能静默地读或写由另一分配拥有的存活数据（即使该分配的虚拟地址是唯一的）。使用 compute sanitizer 工具可以捕获此错误。

![Figure 32](figures/fig-32.png)

**图 32：** 添加新的分配节点 3

下图展示在同一流中顺序启动的 graph。在本例中，每个 graph 释放它分配的所有内存。由于同一流中的 graph 从不并发运行，CUDA 可以且应当使用同一物理内存来满足所有分配。

![Figure 33](figures/fig-33.png)

**图 33：** 顺序启动的 Graph


#### 4.2.5.4 性能考虑

当多个 graph 启动到同一流中时，CUDA 尝试为它们分配相同的物理内存，因为这些 graph 的执行不能重叠。作为避免重新映射成本的优化，graph 的物理映射在各次启动之间会保留。若稍后某个 graph 的启动可能使其执行与其他 graph 重叠（例如若它被启动到不同流中），则 CUDA 必须执行一些重新映射，因为并发 graph 需要不同的内存以避免数据损坏。一般而言，CUDA 中 graph 内存的重新映射很可能由这些操作引起：

- 更改 graph 被启动到的流

- 对 graph 内存池的 trim 操作，它显式释放未使用的内存（在「物理内存占用」中讨论）
- 在另一 graph 的未释放分配仍映射到同一内存时重新启动某 graph，将在重新启动前导致内存重新映射

重新映射必须按执行顺序发生，但须在该 graph 的任何先前执行完成之后（否则仍在使用的内存可能被取消映射）。由于这种排序依赖，以及映射操作是 OS 调用，映射操作可能相对昂贵。应用程序可通过将包含分配内存节点的 graph 一致地启动到同一流中来避免此成本。


#### 4.2.5.4.1 首次启动 / cudaGraphUpload

物理内存不能在 graph 实例化期间分配或映射，因为 graph 将在其中执行的流未知。映射改为在 graph 启动期间完成。调用 cudaGraphUpload 可通过立即执行该 graph 的所有映射并将 graph 与上传流关联，从而将分配成本与启动分离。若随后将该 graph 启动到同一流中，它将在没有任何额外重新映射的情况下启动。对 graph 上传与 graph 启动使用不同流的行为类似于切换流，很可能导致重新映射操作。此外，无关的内存池管理被允许从空闲流拉取内存，这可能抵消上传的影响。


#### 4.2.5.5 物理内存占用

异步分配的池管理行为意味着，销毁包含内存节点的 graph（即使它们的分配已释放）不会立即将物理内存返回给 OS 供其他进程使用。要显式将内存释放回 OS，应用程序应使用 cudaDeviceGraphMemTrim API。cudaDeviceGraphMemTrim 将取消映射并释放由 graph 内存节点保留且未在主动使用中的任何物理内存。尚未释放的分配以及已调度或正在运行的 graph 被视为正在主动使用物理内存，不会受到影响。使用 trim API 会使物理内存可供其他分配 API 以及其他应用程序或进程使用，但会在被 trim 的 graph 下次启动时导致 CUDA 重新分配并重新映射内存。请注意，cudaDeviceGraphMemTrim 操作在与 cudaMemPoolTrimTo() 不同的池上。graph 内存池不暴露给流序内存分配器。CUDA 允许应用程序通过 cudaDeviceGetGraphMemAttribute API 查询其 graph 内存占用。查询属性 cudaGraphMemAttrReservedMemCurrent 返回驱动为当前进程中的 graph 分配保留的物理内存量。查询 cudaGraphMemAttrUsedMemCurrent 返回当前至少被一个 graph 映射的物理内存量。这两个属性都可用于跟踪 CUDA 何时为了分配 graph 而获取新的物理内存。这两个属性对于检查共享机制节省了多少内存都很有用。


#### 4.2.5.6 对等访问

Graph 分配可配置为从多个 GPU 访问，此时 CUDA 会按需将分配映射到对等 GPU。CUDA 允许需要不同映射的 graph 分配复用同一虚拟地址。发生这种情况时，该地址范围会映射到不同分配所需的所有 GPU 上。这意味着某分配有时可能允许比创建时请求的更多对等访问；然而，依赖这些额外映射仍然是错误的。


#### 4.2.5.6.1 使用 Graph 节点 API 的对等访问

cudaGraphAddNode API 在分配节点参数结构体的 accessDescs 数组字段中接受映射请求。嵌入的 poolProps.location 结构体指定分配的驻留设备。假定需要从分配 GPU 的访问，因此应用程序无需在 accessDescs 数组中为驻留设备指定条目。

```cpp
cudaGraphNodeParams allocNodeParams = { cudaGraphNodeTypeMemAlloc };
allocNodeParams.alloc.poolProps.allocType = cudaMemAllocationTypePinned;
allocNodeParams.alloc.poolProps.location.type = cudaMemLocationTypeDevice;
// 指定设备 1 为驻留设备
allocNodeParams.alloc.poolProps.location.id = 1;
allocNodeParams.alloc.bytesize = size;
// 分配一个驻留在设备 1、可从设备 1 访问的分配
cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &allocNodeParams);
cudaMemAccessDesc accessDescs[2];
// access descs 的样板（添加节点 API 仅支持 ReadWrite 与 Device 访问
```

,→）

```cpp
accessDescs[0].flags = cudaMemAccessFlagsProtReadWrite;
accessDescs[0].location.type = cudaMemLocationTypeDevice;
accessDescs[1].flags = cudaMemAccessFlagsProtReadWrite;
accessDescs[1].location.type = cudaMemLocationTypeDevice;
// 为设备 0 与 2 请求访问。设备 1 的访问要求留作
```

,→隐式。

```cpp
accessDescs[0].location.id = 0;
accessDescs[1].location.id = 2;
// 访问请求数组有 2 个条目。
allocNodeParams.accessDescCount = 2;
allocNodeParams.accessDescs = accessDescs;
// 分配一个驻留在设备 1、可从设备 0、1 与
```

,→2 访问的分配。（0 与 2 来自描述符，1 来自它是驻留设备）。

```cpp
cudaGraphAddNode(&allocNode, graph, NULL, NULL, 0, &allocNodeParams);
```


#### 4.2.5.6.2 使用流捕获的对等访问

对于流捕获，分配节点记录捕获时分配池的对等可访问性。在捕获 cudaMallocFromPoolAsync 调用之后更改分配池的对等可访问性，不会影响 graph 将为该分配进行的映射。

```cpp
// access descs 的样板（添加节点 API 仅支持 ReadWrite 与 Device 访问
```

,→）

```cpp
accessDesc.flags = cudaMemAccessFlagsProtReadWrite;
accessDesc.location.type = cudaMemLocationTypeDevice;
accessDesc.location.id = 1;
// 让 memPool 驻留在设备 0 上并可从设备 0 访问
```

```cpp
cudaStreamBeginCapture(stream);
cudaMallocFromPoolAsync(&dptr1, size, memPool, stream);
cudaStreamEndCapture(stream, &graph1);
cudaMemPoolSetAccess(memPool, &accessDesc, 1);
cudaStreamBeginCapture(stream);
cudaMallocFromPoolAsync(&dptr2, size, memPool, stream);
cudaStreamEndCapture(stream, &graph2);
//分配 dptr1 的 graph 节点将仅具有设备 0 的可访问性
```

,→，即使 memPool 现在具有设备 1 的可访问性。

```cpp
//分配 dptr2 的 graph 节点将具有设备 0 与设备 1 的可访问性，
```

,→因为那是 cudaMallocFromPoolAsync 调用时的池可访问性。


### 4.2.6 设备 Graph 启动

有许多工作流需要在运行时做出数据依赖决策，并根据这些决策执行不同操作。用户可能更希望在设备上完成这一决策过程，而不是将其卸载到主机（后者可能需要从设备往返）。为此，CUDA 提供了从设备启动 graph 的机制。设备 graph 启动提供了从设备执行动态控制流的便捷方式，无论是简单如循环，还是复杂如设备侧工作调度器。此后，可从设备启动的 graph 称为设备 graph，不能从设备启动的 graph 称为主机 graph。设备 graph 可从主机与设备启动，而主机 graph 只能从主机启动。与主机启动不同，在先前对该 graph 的启动仍在运行时从设备启动设备 graph 将导致错误，返回 cudaErrorInvalidValue；因此，设备 graph 不能同时从设备启动两次。同时从主机与设备启动设备 graph 将导致未定义行为。


#### 4.2.6.1 设备 Graph 创建

要使 graph 可从设备启动，必须显式为其进行设备启动实例化。这通过向 cudaGraphInstantiate() 调用传递 cudaGraphInstantiateFlagDeviceLaunch 标志实现。与主机 graph 一样，设备 graph 结构在实例化时固定，未经重新实例化不能更新，且实例化只能在主机上执行。要使 graph 能够为设备启动而实例化，它必须遵守各种要求。


#### 4.2.6.1.1 设备 Graph 要求

一般要求：

- graph 的节点必须全部驻留在单个设备上。
- graph 只能包含核函数节点、memcpy 节点、memset 节点以及子 graph 节点。

核函数节点：

- graph 中的核函数不允许使用 CUDA 动态并行。
- 只要未使用 MPS，就允许协作启动。

Memcpy 节点：

- 仅允许涉及设备内存和/或页锁定的设备映射主机内存的复制。
- 不允许涉及 CUDA 数组的复制。
- 两个操作数在实例化时都必须可从当前设备访问。请注意，即使目标是另一设备上的内存，复制操作也将从 graph 所驻留的设备执行。


#### 4.2.6.1.2 设备 Graph 上传

要在设备上启动 graph，必须首先将其上传到设备以填充必要的设备资源。这可通过两种方式之一实现。其一，可显式上传 graph，要么通过 cudaGraphUpload()，要么通过 cudaGraphInstantiateWithParams() 在实例化时请求上传。或者，可先从主机启动 graph，这将作为启动的一部分隐式执行此上传步骤。以下可见全部三种方法的示例：

```cpp
// 实例化后显式上传
cudaGraphInstantiate(&deviceGraphExec1, deviceGraph1,
```

,→cudaGraphInstantiateFlagDeviceLaunch);

```cpp
cudaGraphUpload(deviceGraphExec1, stream);
// 作为实例化一部分显式上传
cudaGraphInstantiateParams instantiateParams = {0};
instantiateParams.flags = cudaGraphInstantiateFlagDeviceLaunch |
```

,→cudaGraphInstantiateFlagUpload;

```cpp
instantiateParams.uploadStream = stream;
cudaGraphInstantiateWithParams(&deviceGraphExec2, deviceGraph2, &
```

,→instantiateParams);

```cpp
// 通过主机启动隐式上传
cudaGraphInstantiate(&deviceGraphExec3, deviceGraph3,
```

,→cudaGraphInstantiateFlagDeviceLaunch);

```cpp
cudaGraphLaunch(deviceGraphExec3, stream);
```


#### 4.2.6.1.3 设备 Graph 更新

设备 graph 只能从主机更新，并且在可执行 graph 更新后必须重新上传到设备才能使更改生效。这可以使用「设备 Graph 上传」一节中概述的相同方法实现。与主机 graph 不同，在应用更新时从设备启动设备 graph 将导致未定义行为。


#### 4.2.6.2 设备启动

设备 graph 可通过 cudaGraphLaunch() 从主机与设备启动，该函数在设备上与主机上具有相同签名。设备 graph 在主机与设备上通过相同句柄启动。从设备启动时，设备 graph 必须从另一个 graph 启动。设备侧 graph 启动是每线程的，多个启动可同时从不同线程发生，因此用户需要选择单个线程来启动给定 graph。与主机启动不同，设备 graph 不能启动到常规 CUDA 流中，而只能启动到不同的命名流中，每个命名流表示特定的启动模式。下表列出了可用的启动模式。

**表 9：** 仅设备 Graph 启动流

| 流 | 启动模式 |
| --- | --- |
| cudaStreamGraphFireAndForget | 即发即忘启动 |
| cudaStreamGraphTailLaunch | 尾部启动 |
| cudaStreamGraphFireAndForgetAsSibling | 兄弟启动 |


#### 4.2.6.2.1 即发即忘启动

顾名思义，即发即忘启动会立即提交到 GPU，并独立于启动它的 graph 运行。在即发即忘场景中，启动 graph 是父级，被启动的 graph 是子级。

![Figure 34](figures/fig-34.png)

**图 34：** 即发即忘启动 上图可由下面的示例代码生成：

```cpp
__global__ void launchFireAndForgetGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphFireAndForget);
}
void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;
    // 创建、实例化并上传设备 graph。
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphUpload(gExec2, stream);
    // 创建并实例化启动 graph。
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchFireAndForgetGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);
    // 启动主机 graph，它将进而启动设备 graph。
    cudaGraphLaunch(gExec1, stream);
}
```

一个 graph 在其执行过程中最多可有 120 个即发即忘 graph。该总数在同一父 graph 的各次启动之间重置。


#### 4.2.6.2.1.1 Graph 执行环境

为充分理解设备侧同步模型，首先有必要理解执行环境的概念。当 graph 从设备启动时，它被启动到自己的执行环境中。给定 graph 的执行环境封装该 graph 中的所有工作以及所有生成的即发即忘工作。当 graph 已完成执行且所有生成的子工作都完成时，可认为该 graph 已完成。下图展示了上一节即发即忘示例代码将生成的环境封装。这些环境也是分层的，因此一个 graph 环境可以包含来自即发即忘启动的多层子环境。当 graph 从主机启动时，存在一个作为被启动 graph 的执行环境之父级的流环境。流环境封装作为整体启动一部分生成的所有工作。当整体流环境被标记为完成时，流启动即完成（即下游依赖工作现在可以运行）。


#### 4.2.6.2.2 尾部启动

与在主机上不同，无法通过 cudaDeviceSynchronize() 或 cudaStreamSynchronize() 等传统方法从 GPU 与设备 graph 同步。相反，为了启用串行工作依赖，提供了一种不同的启动模式——尾部启动——以提供类似功能。尾部启动在 graph 的环境被视为完成时执行——即当该 graph 及其所有子级都完成时。当某个 graph 完成时，尾部

![Figure 35](figures/fig-35.png)

**图 35：** 即发即忘启动，带执行环境

![Figure 36](figures/fig-36.png)

**图 36：** 嵌套的即发即忘环境

![Figure 37](figures/fig-37.png)

**图 37：** 流环境的可视化

启动列表中下一个 graph 的环境将作为父环境的子级替换已完成的环境。与即发即忘启动一样，一个 graph 可以有多个排队等待尾部启动的 graph。

![Figure 38](figures/fig-38.png)

**图 38：** 简单的尾部启动 上述执行流可由下面的代码生成：

```cpp
__global__ void launchTailGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphTailLaunch);
}
void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;
    // 创建、实例化并上传设备 graph。
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
    cudaGraphUpload(gExec2, stream);
    // 创建并实例化启动 graph。
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchTailGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);
    // 启动主机 graph，它将进而启动设备 graph。
    cudaGraphLaunch(gExec1, stream);
}
```

由给定 graph 入队的尾部启动将按入队顺序一次执行一个。因此最先入队的 graph 将先运行，然后是第二个，依此类推。由尾部 graph 入队的尾部启动将在由尾部启动列表中先前 graph 入队的尾部启动之前执行。这些新的尾部启动将按它们入队的顺序执行。一个 graph 最多可有 255 个挂起的尾部启动。

![Figure 39](figures/fig-39.png)

**图 39：** 尾部启动排序

![Figure 40](figures/fig-40.png)

**图 40：** 从多个 graph 入队时的尾部启动排序


#### 4.2.6.2.2.1 尾部自启动

设备 graph 可以将其自身入队以进行尾部启动，尽管给定 graph 一次只能有一个自启动入队。为了查询当前正在运行的设备 graph 以便重新启动，添加了一个新的设备侧函数：

```cpp
cudaGraphExec_t cudaGetCurrentGraphExec();
```

若当前正在运行的 graph 是设备 graph，此函数返回其句柄。若当前正在执行的核函数不是设备 graph 内的节点，此函数将返回 NULL。下面是展示此函数用于重新启动循环的示例代码：

```cpp
__device__ int relaunchCount = 0;
__global__ void relaunchSelf() {
    int relaunchMax = 100;
    if (threadIdx.x == 0) {
        if (relaunchCount < relaunchMax) {
            cudaGraphLaunch(cudaGetCurrentGraphExec(),
```

,→cudaStreamGraphTailLaunch);

```cpp
        }
        relaunchCount++;
    }
}
```


#### 4.2.6.2.3 兄弟启动

兄弟启动是即发即忘启动的一种变体，其中 graph 不是作为启动 graph 的执行环境的子级启动，而是作为启动 graph 的父环境的子级启动。兄弟启动等价于从启动 graph 的父环境进行的即发即忘启动。

![Figure 41](figures/fig-41.png)

**图 41：** 简单的兄弟启动 上图可由下面的示例代码生成：

```cpp
__global__ void launchSiblingGraph(cudaGraphExec_t graph) {
    cudaGraphLaunch(graph, cudaStreamGraphFireAndForgetAsSibling);
}
void graphSetup() {
    cudaGraphExec_t gExec1, gExec2;
    cudaGraph_t g1, g2;
    // 创建、实例化并上传设备 graph。
    create_graph(&g2);
    cudaGraphInstantiate(&gExec2, g2, cudaGraphInstantiateFlagDeviceLaunch);
```

```cpp
    cudaGraphUpload(gExec2, stream);
    // 创建并实例化启动 graph。
    cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    launchSiblingGraph<<<1, 1, 0, stream>>>(gExec2);
    cudaStreamEndCapture(stream, &g1);
    cudaGraphInstantiate(&gExec1, g1, 0);
    // 启动主机 graph，它将进而启动设备 graph。
    cudaGraphLaunch(gExec1, stream);
}
```

由于兄弟启动不是启动到启动 graph 的执行环境中，它们不会门控由启动 graph 入队的尾部启动。


### 4.2.7 使用 Graph API

cudaGraph_t 对象不是线程安全的。用户有责任确保多个线程不会并发访问同一 cudaGraph_t。cudaGraphExec_t 不能与自身并发运行。对 cudaGraphExec_t 的启动将排序在同一可执行 graph 的先前启动之后。Graph 执行在流中完成，以便与其他异步工作排序。然而，流仅用于排序；它不约束 graph 的内部并行性，也不影响 graph 节点在何处执行。参见 Graph API。


### 4.2.8 CUDA 用户对象

CUDA 用户对象可用于帮助管理 CUDA 中异步工作所用资源的生命周期。特别是，该功能对 CUDA Graphs 与流捕获很有用。各种资源管理方案与 CUDA graphs 不兼容。例如，考虑基于事件的池，或同步创建、异步销毁的方案。

```cpp
// 带池分配的库 API
void libraryWork(cudaStream_t stream) {
    auto &resource = pool.claimTemporaryResource();
    resource.waitOnReadyEventInStream(stream);
    launchWork(stream, resource);
    resource.recordReadyEvent(stream);
}
// 带异步资源删除的库 API
void libraryWork(cudaStream_t stream) {
    Resource *resource = new Resource(...);
    launchWork(stream, resource);
    cudaLaunchHostFunc(
        stream,
        [](void *resource) {
```

```cpp
            delete static_cast<Resource *>(resource);
        },
        resource,
        0);
    // 未展示错误处理方面的考虑
}
```

这些方案在 CUDA graphs 中很难处理，因为资源的非固定指针或句柄需要间接或 graph 更新，并且每次提交工作时都需要同步的 CPU 代码。若这些考虑对库的调用者隐藏，它们也不适用于流捕获，并且因为在捕获期间使用了不允许的 API。存在各种解决方案，例如将资源暴露给调用者。CUDA 用户对象提供另一种方法。CUDA 用户对象将用户指定的析构回调与内部引用计数相关联，类似于 C++ shared_ptr。引用可由 CPU 上的用户代码以及 CUDA graphs 拥有。请注意，对于用户拥有的引用，与 C++ 智能指针不同，没有表示该引用的对象；用户必须手动跟踪用户拥有的引用。典型用例是在创建用户对象后立即将唯一的用户拥有引用移动到 CUDA graph。当引用与 CUDA graph 关联时，CUDA 将自动管理 graph 操作。克隆的 cudaGraph_t 保留源 cudaGraph_t 拥有的每个引用的副本，并具有相同的重数。实例化的 cudaGraphExec_t 保留源 cudaGraph_t 中每个引用的副本。当销毁 cudaGraphExec_t 而未同步时，引用会保留到执行完成。下面是一个使用示例。

```cpp
cudaGraph_t graph; // 预先存在的 graph
Object *object = new Object; // 可能具有非平凡析构函数的 C++ 对象
cudaUserObject_t cuObject;
cudaUserObjectCreate(
    &cuObject,
    object, // 此处我们对这个 API 使用 CUDA 提供的模板包装器，
             // 它提供一个删除 C++ 对象指针的回调
    1, // 初始引用计数
    cudaUserObjectNoDestructorSync // 确认回调不能通过 CUDA
                                    // 等待
);
cudaGraphRetainUserObject(
    graph,
    cuObject,
    1, // 引用数量
    cudaGraphUserObjectMove // 转移调用者拥有的引用（不
                             // 修改总引用计数）
);
// 本线程不再拥有引用；无需调用释放 API
cudaGraphExec_t graphExec;
cudaGraphInstantiate(&graphExec, graph, 0); // 将保留一个
                                                               // 新
```

,→引用

```cpp
cudaGraphDestroy(graph); // graphExec 仍拥有一个引用
cudaGraphLaunch(graphExec, 0); // 异步启动可访问用户对象
cudaGraphExecDestroy(graphExec); // 启动未同步；释放
```

```cpp
                                  // 将在需要时推迟
cudaStreamSynchronize(0); // 在启动同步之后，剩余
                           // 引用被释放，析构函数将
                           // 执行。请注意这是异步发生的。
// 若析构回调曾向同步对象发信号，此时
// 等待它是安全的。
```

子 graph 节点中由 graph 拥有的引用与子 graph 关联，而不是与父级关联。若子 graph 被更新或删除，引用会相应变化。若可执行 graph 或子 graph 用 cudaGraphExecUpdate 或 cudaGraphExecChildGraphNodeSetParams 更新，新源 graph 中的引用会被克隆并替换目标 graph 中的引用。在任一情况下，若先前的启动未同步，任何将被释放的引用都会保留到启动执行完毕。目前没有通过 CUDA API 等待用户对象析构函数的机制。用户可从析构代码手动向同步对象发信号。此外，从析构函数调用 CUDA API 是不合法的，类似于对 cudaLaunchHostFunc 的限制。这是为了避免阻塞 CUDA 内部共享线程并阻止向前推进。向另一线程发信号以执行 API 调用是合法的，只要依赖是单向的，且执行调用的线程不能阻塞 CUDA 工作的向前推进。用户对象用 cudaUserObjectCreate 创建，这是浏览相关 API 的良好起点。

## 4.3 流序内存分配器


### 4.3.1 简介

使用 cudaMalloc 和 cudaFree 管理内存分配会导致 GPU 在所有正在执行的 CUDA 流之间进行同步。流序内存分配器使应用程序能够将内存分配和释放与启动到 CUDA 流中的其他工作（如核函数启动和异步拷贝）排成同一顺序。这利用了流序语义来复用内存分配，从而改进了应用程序的内存使用。该分配器还允许应用程序控制其内存缓存行为。在设置了适当的释放阈值之后，当应用程序表明愿意接受更大的内存占用时，该缓存行为使分配器能够避免代价高昂的对操作系统的调用。该分配器还支持在进程之间轻松且安全地共享分配。流序内存分配器：

- 减少了对自定义内存管理抽象层的需求，并让有需要的应用程序更容易地创建高性能的自定义内存管理。
- 使多个库能够共享由 driver 管理的公共内存池。这可以减少多余的内存消耗。
- 允许 driver 基于其对该分配器以及其他流管理 API 的了解来执行优化。注意自 CUDA 11.3 起，Nsight Compute 和下一代 CUDA 调试器已了解该分配器。


### 4.3.2 内存管理

cudaMallocAsync 和 cudaFreeAsync 是启用流序内存管理的两个 API。cudaMallocAsync 返回一个分配，cudaFreeAsync 释放一个分配。这两个 API 都接受流参数，用于定义该分配从何时开始可用以及从何时起不再可用。这些函数使内存操作能够绑定到特定的 CUDA 流，从而可以在不阻塞主机或其他流的情况下进行。避免 cudaMalloc 和 cudaFree 可能代价高昂的同步操作可以提升应用程序的性能。这些 API 还可以通过内存池进一步优化性能，内存池管理并复用大块内存，以实现更高效的分配和释放。内存池有助于降低开销并防止碎片，从而在频繁进行内存分配操作的场景中提升性能。


#### 4.3.2.1 分配内存

cudaMallocAsync 函数在 GPU 上触发与特定 CUDA 流关联的异步内存分配。cudaMallocAsync 允许在不阻碍主机或其他流的情况下进行内存分配，从而消除了昂贵同步的需要。

**注意**
cudaMallocAsync 在确定分配所在位置时会忽略当前的设备/上下文。相反，cudaMallocAsync 会根据指定的内存池或所提供的流来确定合适的设备。

下面的代码列表展示了一种基本使用模式：内存被分配、使用，然后释放回同一个流中。

```cpp
void *ptr;
size_t size = 512;
cudaMallocAsync(&ptr, size, cudaStreamPerThread);
// 使用该分配执行工作
kernel<<<..., cudaStreamPerThread>>>(ptr, ...);
// 可以指定异步释放而无需同步 CPU 与 GPU
cudaFreeAsync(ptr, cudaStreamPerThread);
```

**注意**

当从进行该分配的流以外的流访问该分配时，用户

必须保证访问发生在分配操作之后，否则其行为

未定义。


#### 4.3.2.2 释放内存

cudaFreeAsync() 以流序方式异步释放设备内存，也就是说内存释放被指派给特定的 CUDA 流，并且不会阻塞主机或其他流。用户必须保证释放操作发生在分配操作以及对该分配的任何使用之后。在释放操作开始之后对分配的任何使用都会导致未定义行为。

应使用事件和/或流同步操作，以保证来自其他流的对该分配的任何访问在释放操作开始之前已经完成，如下面的示例所示。

```cpp
cudaMallocAsync(&ptr, size, stream1);
cudaEventRecord(event1, stream1);
//stream2 必须先等待该分配就绪，然后才能访问
cudaStreamWaitEvent(stream2, event1);
kernel<<<..., stream2>>>(ptr, ...);
cudaEventRecord(event2, stream2);
// stream3 必须先等待 stream2 访问完该分配，然后才能
// 释放该分配
cudaStreamWaitEvent(stream3, event2);
cudaFreeAsync(ptr, stream3);
```

使用 cudaMalloc() 分配的内存可以用 cudaFreeAsync() 释放。如上所述，所有对该内存的访问都必须在释放操作开始之前完成。

```cpp
cudaMalloc(&ptr, size);
kernel<<<..., stream>>>(ptr, ...);
cudaFreeAsync(ptr, stream);
```

同样，使用 cudaMallocAsync 分配的内存可以用 cudaFree() 释放。通过 cudaFree() API 释放此类分配时，driver 假定对该分配的所有访问都已完成，并且不再执行任何进一步的同步。用户可以使用 cudaStreamQuery / cudaStreamSynchronize / cudaEventQuery / cudaEventSynchronize / cudaDeviceSynchronize 来保证相应的异步工作已经完成，并且 GPU 不会尝试访问该分配。

```cpp
cudaMallocAsync(&ptr, size,stream);
kernel<<<..., stream>>>(ptr, ...);
// 需要进行同步，以避免过早释放内存
cudaStreamSynchronize(stream);
cudaFree(ptr);
```


### 4.3.3 内存池

内存池封装了虚拟地址和物理内存资源，这些资源依据池的属性和特性进行分配与管理。内存池的首要方面是它所管理的内存种类和位置。所有对 cudaMallocAsync 的调用都使用来自内存池的资源。如果没有指定内存池，cudaMallocAsync 将使用所提供流所在设备的当前内存池。设备的当前内存池可以通过 cudaDeviceSetMempool 设置，并通过 cudaDeviceGetMempool 查询。每个设备都有一个默认内存池，在尚未调用 cudaDeviceSetMempool 时该默认池即为生效的池。API cudaMallocFromPoolAsync 以及 cudaMallocAsync 的 C++ 重载允许用户指定某次分配要使用的池，而无需将其设为当前池。API cudaDeviceGetDefaultMempool 和 cudaMemPoolCreate 返回内存池的句柄。cudaMemPoolSetAttribute 和 cudaMemPoolGetAttribute 用于控制内存池的属性。

**注意**

对某个设备而言的当前内存池将是该设备本地的。因此，在不指定

内存池的情况下进行分配，总是会得到位于该流所在设备本地的分配。


#### 4.3.3.1 默认/隐式池

可以调用 cudaDeviceGetDefaultMempool 来获取设备的默认内存池。来自设备默认内存池的分配是位于该设备上的不可迁移设备分配。这些分配将始终可以从该设备访问。默认内存池的可访问性可以通过 cudaMemPoolSetAccess 修改，并通过 cudaMemPoolGetAccess 查询。由于默认池无需显式创建，因此有时也称为隐式池。设备的默认内存池不支持 IPC。


#### 4.3.3.2 显式池

cudaMemPoolCreate 创建一个显式池。这使应用程序可以为其分配请求超出默认/隐式池所提供范围之外的属性。这些属性包括 IPC 能力、池的最大大小、在受支持平台上驻留在特定 CPU NUMA 节点上的分配等。

```cpp
// 创建一个与设备 0 上的隐式池类似的池
int device = 0;
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = device;
poolProps.location.type = cudaMemLocationTypeDevice;
cudaMemPoolCreate(&memPool, &poolProps));
```

下面的代码片段展示了一个在有效 CPU NUMA 节点上创建支持 IPC 的内存池的示例。

```cpp
// 创建一个驻留在支持 IPC 共享的 CPU NUMA 节点上的池
```

,→（通过文件描述符）。

```cpp
int cpu_numa_id = 0;
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = cpu_numa_id;
poolProps.location.type = cudaMemLocationTypeHostNuma;
poolProps.handleType = cudaMemHandleTypePosixFileDescriptor;
cudaMemPoolCreate(&ipcMemPool, &poolProps));
```


#### 4.3.3.3 用于多 GPU 支持的设备可访问性

与通过虚拟内存管理 API 控制的分配可访问性一样，内存池分配的可访问性也不遵循 cudaDeviceEnablePeerAccess 或 cuCtxEnablePeerAccess。对于内存池，API cudaMemPoolSetAccess 用于修改哪些设备可以访问池中的分配。默认情况下，分配只能从其所在的设备访问。该访问权限无法被撤销。要允许其他设备访问，访问设备必须与内存池所在设备具备对等能力。这可以使用 cudaDeviceCanAccessPeer 来验证。

如果没有检查对等能力，设置访问可能会以 cudaErrorInvalidDevice 失败。然而，如果此前尚未从该池进行过任何分配，即使两个设备不具备对等能力，cudaMemPoolSetAccess 调用也可能成功。在这种情况下，该池的下一次分配将会失败。值得注意的是，cudaMemPoolSetAccess 会影响来自该内存池的所有分配，而不仅仅是后续的分配。同样，cudaMemPoolGetAccess 报告的可访问性也适用于池中的所有分配，而不仅仅是后续的分配。不建议频繁更改某个池针对给定 GPU 的可访问性设置。也就是说，一旦某个池对某个 GPU 可访问，就应在该池的生命周期内保持其对该 GPU 可访问。

```cpp
// 展示 cudaMemPoolSetAccess 用法的代码片段：
cudaError_t setAccessOnDevice(cudaMemPool_t memPool, int residentDevice,
              int accessingDevice) {
    cudaMemAccessDesc accessDesc = {};
    accessDesc.location.type = cudaMemLocationTypeDevice;
    accessDesc.location.id = accessingDevice;
    accessDesc.flags = cudaMemAccessFlagsProtReadWrite;
    int canAccess = 0;
    cudaError_t error = cudaDeviceCanAccessPeer(&canAccess, accessingDevice,
              residentDevice);
    if (error != cudaSuccess) {
        return error;
    } else if (canAccess == 0) {
        return cudaErrorPeerAccessUnsupported;
    }
    // 使该地址可被访问
    return cudaMemPoolSetAccess(memPool, &accessDesc, 1);
}
```


#### 4.3.3.4 为 IPC 启用内存池

可以为进程间通信（IPC）启用内存池，以便在进程之间轻松、高效且安全地共享 GPU 内存。CUDA 的 IPC 内存池提供与 CUDA 虚拟内存管理 API 相同的安全收益。使用内存池在进程之间共享内存分为两个步骤：进程首先需要共享对该池的访问权限，然后共享该池中的特定分配。第一步建立并实施安全策略。第二步协调各进程中使用哪些虚拟地址，以及映射在导入进程中何时需要有效。


#### 4.3.3.4.1 创建和共享 IPC 内存池

共享对某个池的访问权限涉及以下步骤：使用 cudaMemPoolExportToShareableHandle() 获取指向该池的操作系统原生句柄，使用操作系统原生的 IPC 机制将该句柄传输到导入进程，然后使用 cudaMemPoolImportFromShareableHandle() API 创建导入内存池。要使 cudaMemPoolExportToShareableHandle 成功，内存池必须是以池属性结构中指定的所请求句柄类型创建的。请参考示例代码以了解在进程之间传输操作系统原生句柄的相应 IPC 机制。其余流程可在下面的代码片段中找到。

```cpp
// 在导出进程中
// 在设备 0 上创建一个可导出的、支持 IPC 的池
cudaMemPoolProps poolProps = { };
poolProps.allocType = cudaMemAllocationTypePinned;
poolProps.location.id = 0;
poolProps.location.type = cudaMemLocationTypeDevice;
// 将 handleTypes 设置为非零值会使该池可导出（IPC
```

,→支持）

```cpp
poolProps.handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
cudaMemPoolCreate(&memPool, &poolProps));
// 基于 FD 的句柄是整数类型
int fdHandle = 0;
// 获取指向该池的操作系统原生句柄。
// 注意，此处传入的是指向句柄内存的指针。
cudaMemPoolExportToShareableHandle(&fdHandle,
             memPool,
             CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
             0);
// 必须使用相应的操作系统专用 API 将该句柄发送给导入进程。
// 在导入进程中
 int fdHandle;
// 需要使用相应的操作系统专用 API 从导出进程获取该句柄。
// 从可共享句柄创建导入池。
// 注意，此处句柄是按值传递的。
cudaMemPoolImportFromShareableHandle(&importedMemPool,
          (void*)fdHandle,
          CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
          0);
```


#### 4.3.3.4.2 在导入进程中设置访问权限

导入的内存池最初只能从其驻留设备访问。导入的内存池不会继承导出进程所设置的任何可访问性。导入进程需要为其计划从中访问内存的每个 GPU 使用 cudaMemPoolSetAccess 启用访问权限。如果导入的内存池属于导入进程不可见的设备，用户必须使用 cudaMemPoolSetAccess API 为将使用这些分配的 GPU 启用访问权限。（参见「用于多 GPU 支持的设备可访问性」）


#### 4.3.3.4.3 创建和共享已导出池中的分配

一旦该池被共享，在导出进程中用 cudaMallocAsync() 从该池做出的分配就可以与已导入该池的进程共享。由于该池的安全策略是在池级别建立并验证的，操作系统不需要额外的簿记工作来为特定的池分配提供安全性。换言之，导入某个池分配所需的不透明数据 cudaMemPoolPtrExportData 可以使用任意机制发送给导入进程。虽然分配可以在完全不需要与分配所在流同步的情况下导出和导入，但导入进程在访问该分配时必须遵循与导出进程相同的规则。具体而言，对该分配的访问必须发生在分配所在流中的分配操作执行之后。下面的两个代码片段展示了 cudaMemPoolExportPointer() 和 cudaMemPoolImportPointer()，它们借助一个 IPC 事件来共享该分配，以确保在分配就绪之前导入进程不会访问该分配。

```cpp
// 在导出进程中准备一个分配
cudaMemPoolPtrExportData exportData;
cudaEvent_t readyIpcEvent;
cudaIpcEventHandle_t readyIpcEventHandle;
// 用于在进程之间进行协调的 IPC 事件
// cudaEventInterprocess 标志使该事件成为 IPC 事件
// 设置 cudaEventDisableTiming 是出于性能方面的考虑
cudaEventCreate(&readyIpcEvent, cudaEventDisableTiming |
```

,→cudaEventInterprocess)

```cpp
// 从导出的内存池中进行分配
cudaMallocAsync(&ptr, size,exportMemPool, stream);
// 用于在该分配就绪时进行共享的事件。
cudaEventRecord(readyIpcEvent, stream);
cudaMemPoolExportPointer(&exportData, ptr);
cudaIpcGetEventHandle(&readyIpcEventHandle, readyIpcEvent);
// 使用任意机制将 IPC 事件和指针导出数据与导入进程共享。
// 这里将数据复制到共享内存中
shmem->ptrData = exportData;
shmem->readyIpcEventHandle = readyIpcEventHandle;
// 向使用者发出数据已就绪的信号
// 导入一个分配
cudaMemPoolPtrExportData *importData = &shmem->prtData;
cudaEvent_t readyIpcEvent;
cudaIpcEventHandle_t *readyIpcEventHandle = &shmem->readyIpcEventHandle;
// 需要使用任意机制从导出进程获取 IPC 事件句柄和导出数据。
// 这里使用共享内存，只需进行同步以确保共享内存已填写完毕。
cudaIpcOpenEventHandle(&readyIpcEvent, readyIpcEventHandle);
// 导入该分配。该操作不会因该分配尚未
```

,→就绪而阻塞。

```cpp
cudaMemPoolImportPointer(&ptr, importedMemPool, importData);
// 等待分配所在流中的先前流操作完成
```

,→之后

```cpp
// 在导入进程中使用该分配。
cudaStreamWaitEvent(stream, readyIpcEvent);
kernel<<<..., stream>>>(ptr, ...);
```

在释放该分配时，必须先在导入进程中释放该分配，然后才能在导出进程中释放。下面的代码片段展示了如何使用 CUDA IPC 事件来提供两个进程中的 cudaFreeAsync 操作之间所需的同步。导入进程对该分配的访问显然会因导入进程一侧的释放操作而受到限制。值得注意的是，可以使用 cudaFree 在两个进程中释放该分配，也可以使用其他流同步 API 来代替 CUDA IPC 事件。

```cpp
// 释放操作必须先在导入进程中发生，然后才是导出进程
kernel<<<..., stream>>>(ptr, ...);
// 导入进程中的最后一次访问
cudaFreeAsync(ptr, stream);
// 释放之后不允许在导入进程中再访问
cudaIpcEventRecord(finishedIpcEvent, stream);
// 导出进程
// 导出进程需要使其释放操作与导入进程释放操作的
// 流顺序相协调。
cudaStreamWaitEvent(stream, finishedIpcEvent);
kernel<<<..., stream>>>(ptrInExportingProcess, ...);
// 导入进程中的释放操作不会阻止导出进程
// 继续使用该分配。
cudFreeAsync(ptrInExportingProcess,stream);
```


#### 4.3.3.4.4 IPC 导出池的限制

IPC 池目前不支持将物理内存块释放回操作系统。因此，cudaMemPoolTrimTo API 不起作用，cudaMemPoolAttrReleaseThreshold 实际上会被忽略。该行为由 driver 而非运行时控制，并且可能在未来的 driver 更新中发生变化。


#### 4.3.3.4.5 IPC 导入池的限制

不允许从导入池中进行分配；具体来说，导入池不能被设为当前池，也不能在 cudaMallocFromPoolAsync API 中使用。因此，分配复用策略属性对这些池没有意义。IPC 导入池与 IPC 导出池一样，目前不支持将物理内存块释放回操作系统。资源使用统计属性的查询只反映导入到该进程中的分配及其关联的物理内存。


### 4.3.4 最佳实践与调优


#### 4.3.4.1 查询支持情况

应用程序可以调用 cudaDeviceGetAttribute() 并传入设备属性 cudaDevAttrMemoryPoolsSupported（参见开发者博客）来判断设备是否支持流序内存分配器。IPC 内存池支持情况可以通过设备属性 cudaDevAttrMemoryPoolSupportedHandleTypes 查询。该属性是在 CUDA 11.3 中添加的，更早的 driver 在查询该属性时将返回 cudaErrorInvalidValue。

```cpp
int driverVersion = 0;
int deviceSupportsMemoryPools = 0;
int poolSupportedHandleTypes = 0;
cudaDriverGetVersion(&driverVersion);
if (driverVersion >= 11020) {
    cudaDeviceGetAttribute(&deviceSupportsMemoryPools,
                           cudaDevAttrMemoryPoolsSupported, device);
}
if (deviceSupportsMemoryPools != 0) {
    // `device` 支持流序内存分配器
}
if (driverVersion >= 11030) {
    cudaDeviceGetAttribute(&poolSupportedHandleTypes,
              cudaDevAttrMemoryPoolSupportedHandleTypes, device);
}
if (poolSupportedHandleTypes & cudaMemHandleTypePosixFileDescriptor) {
   // 指定设备上的池可以使用基于 posix 文件描述符-
```

,→的 IPC 来创建

```cpp
}
```

在查询之前先检查 driver 版本，可以避免在尚未定义该属性的 driver 上遇到 cudaErrorInvalidValue 错误。也可以使用 cudaGetLastError 清除该错误，而不必去规避它。


#### 4.3.4.2 物理页缓存行为

默认情况下，分配器会尽量减少池所拥有的物理内存。为尽量减少分配和释放物理内存时对操作系统的调用次数，应用程序必须为每个池配置内存占用。应用程序可以使用释放阈值属性（cudaMemPoolAttrReleaseThreshold）来做到这一点。释放阈值是池在尝试将内存释放回操作系统之前应当保留的内存字节数。当内存池保留的内存字节数超过释放阈值时，分配器将在下一次调用流、事件或设备同步时尝试将内存释放回操作系统。将释放阈值设置为 UINT64_MAX 可以防止 driver 在每次同步后都尝试收缩内存池。

```cpp
Cuuint64_t setVal = UINT64_MAX;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);
```

将 cudaMemPoolAttrReleaseThreshold 设置得足够高以实际禁用内存池收缩的应用程序，可能希望显式地收缩某个内存池的内存占用。cudaMem272 第 4 章 CUDA 功能

PoolTrimTo 允许应用程序这样做。在裁剪内存池的占用时，minBytesToKeep 参数允许应用程序保留指定数量的内存，例如它预计在后续执行阶段所需的内存量。

```cpp
Cuuint64_t setVal = UINT64_MAX;
cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &setVal);
// 应用中需要从流序内存分配器获取大量内存的阶段
for (i=0; i<10; i++) {
    for (j=0; j<10; j++) {
        cudaMallocAsync(&ptrs[j],size[j], stream);
    }
    kernel<<<...,stream>>>(ptrs,...);
    for (j=0; j<10; j++) {
        cudaFreeAsync(ptrs[j], stream);
    }
}
// 下一阶段进程不再需要那么多内存。
// 进行同步，以便裁剪操作知道这些分配已不再使用。
cudaStreamSynchronize(stream);
cudaMemPoolTrimTo(mempool, 0);
// 现在其他进程/分配机制可以使用裁剪操作释放出的物理内存。
```


#### 4.3.4.3 资源使用统计

查询某个池的 cudaMemPoolAttrReservedMemCurrent 属性会报告该池当前消耗的 GPU 物理内存总量。查询某个池的 cudaMemPoolAttrUsedMemCurrent 会返回从该池分配出的、不可复用的全部内存的总大小。cudaMemPoolAttr*MemHigh 属性是水位线，记录了相应的 cudaMemPoolAttr*MemCurrent 属性自上次重置以来所达到的最大值。可以使用 cudaMemPoolSetAttribute API 将它们重置为当前值。

```cpp
// 用于批量获取使用统计信息的示例辅助函数
struct usageStatistics {
    cuuint64_t reserved;
    cuuint64_t reservedHigh;
    cuuint64_t used;
    cuuint64_t usedHigh;
};
void getUsageStatistics(cudaMemoryPool_t memPool, struct usageStatistics
```

,→*statistics)

```cpp
{
    cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemCurrent,
```

,→statistics->reserved);

```cpp
cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrReservedMemHigh,
```

,→statistics->reservedHigh);

```cpp
cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemCurrent,
```

,→statistics->used);

```cpp
cudaMemPoolGetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, statistics->
```

,→usedHigh);

```cpp
}
// 重置水位线将使其取当前值。
void resetStatistics(cudaMemoryPool_t memPool)
{
    cuuint64_t value = 0;
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReservedMemHigh, &value);
    cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrUsedMemHigh, &value);
}
```


#### 4.3.4.4 内存复用策略

为了满足某个分配请求，driver 会先尝试复用此前通过 cudaFreeAsync() 释放的内存，然后才尝试从操作系统分配更多内存。例如，在某个流中释放的内存可以在同一流上的后续分配请求中立即复用。当某个流与 CPU 同步时，此前在该流中释放的内存就可以在任何流上的分配中被复用。复用策略可同时应用于默认内存池和显式内存池。流序分配器有若干可控的分配策略。池属性 cudaMemPoolReuseFollowEventDependencies、cudaMemPoolReuseAllowOpportunistic 和 cudaMemPoolReuseAllowInternalDependencies 控制这些策略，详见下文。可以通过调用 cudaMemPoolSetAttribute 启用或禁用这些策略。升级到较新的 CUDA driver 可能会更改、增强、扩充和/或重新排序复用策略的枚举。


#### 4.3.4.4.1 cudaMemPoolReuseFollowEventDependencies

在分配更多 GPU 物理内存之前，分配器会检查由 CUDA 事件建立的依赖信息，并尝试从另一个流中释放的内存里进行分配。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);
cudaEventRecord(event,originalStream);
// 等待捕获了另一个流中释放操作的事件，
// 可以在启用 cudaMemPoolReuseFollowEventDependencies 时
// 让分配器复用该内存，以满足
// 另一个流中的新分配请求。
cudaStreamWaitEvent(otherStream, event);
cudaMallocAsync(&ptr2, size, otherStream);
```


#### 4.3.4.4.2 cudaMemPoolReuseAllowOpportunistic

当启用 cudaMemPoolReuseAllowOpportunistic 策略时，分配器会检查已释放的分配，以确定释放操作的流序语义是否已经满足，例如该流是否已经越过释放操作所指示的执行点。当禁用该策略时，

分配器仍会复用那些在流与 CPU 同步时变为可用的内存。禁用该策略并不会阻止 cudaMemPoolReuseFollowEventDependencies 继续生效。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);
// 过一段时间后，核函数运行结束
wait(10);
// 当启用 cudaMemPoolReuseAllowOpportunistic 时，此分配请求
// 可以复用先前的分配来满足，其依据是
```

,→originalStream 的进度。

```cpp
cudaMallocAsync(&ptr2, size, otherStream);
```


#### 4.3.4.4.3 cudaMemPoolReuseAllowInternalDependencies

在无法从操作系统分配并映射更多物理内存时，driver 会寻找其可用性取决于另一个流待完成进展的内存。如果找到这样的内存，driver 就会把所需的依赖插入到分配所在的流中并复用该内存。

```cpp
cudaMallocAsync(&ptr, size, originalStream);
kernel<<<..., originalStream>>>(ptr, ...);
cudaFreeAsync(ptr, originalStream);
// 当启用 cudaMemPoolReuseAllowInternalDependencies
// 且 driver 无法分配更多物理内存时，driver 可能会
// 在分配所在的流中实际执行一次 cudaStreamWaitEvent，
// 以确保 'otherStream' 中的后续工作排在原始流中
// 那些有权访问原始分配的工作
```

,→之后。

```cpp
cudaMallocAsync(&ptr2, size, otherStream);
```


#### 4.3.4.4.4 禁用复用策略

虽然可控的复用策略能提升内存复用率，但用户可能希望禁用它们。允许机会性复用（例如 cudaMemPoolReuseAllowOpportunistic）会根据 CPU 与 GPU 执行的交错方式，在各次运行之间引入分配模式上的差异。而内部依赖插入（例如 cudaMemPoolReuseAllowInternalDependencies）可能会以出乎意料且潜在非确定性的方式将工作串行化——而用户宁愿在分配失败时显式地同步某个事件或流。


#### 4.3.4.5 同步 API 的作用

分配器成为 CUDA driver 的一部分所带来的优化之一，就是与同步 API 的集成。当用户请求 CUDA driver 进行同步时，driver 会等待异步工作完成。在返回之前，driver 会确定同步保证已完成哪些释放操作。无论指定了何种流或禁用了何种分配策略，这些分配都会变为可供分配使用。driver 还会在这里检查 cudaMemPoolAttrReleaseThreshold，并释放其能够释放的任何多余物理内存。


### 4.3.5 补充说明


#### 4.3.5.1 cudaMemcpyAsync 对当前上下文/设备的敏感性

在当前的 CUDA driver 中，任何涉及 cudaMallocAsync 所分配内存的异步 memcpy，都应使用所指定流的上下文作为调用线程的当前上下文来执行。对 cudaMemcpyPeerAsync 而言则无需如此，因为这里引用的是 API 中指定的设备主上下文，而非当前上下文。


#### 4.3.5.2 cudaPointerGetAttributes 查询

在对某个分配调用过 cudaFreeAsync 之后，再对该分配调用 cudaPointerGetAttributes，会导致未定义行为。具体来说，无论该分配是否仍可从某个给定流访问，其行为都是未定义的。


#### 4.3.5.3 cudaGraphAddMemsetNode

cudaGraphAddMemsetNode 无法与通过流序分配器分配的内存配合使用。不过，对这些分配执行的 memset 操作可以被流捕获。


#### 4.3.5.4 指针属性

cudaPointerGetAttributes 查询可以用于流序分配。由于流序分配不与上下文关联，查询 CU_POINTER_ATTRIBUTE_CONTEXT 会成功，但在 *data 中返回 NULL。属性 CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL 可用于确定分配所在的位置：在使用 cudaMemcpyPeerAsync 进行 p2h2p 拷贝时选择上下文时，这一点会很有用。属性 CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE 是在 CUDA 11.3 中添加的，它有助于调试，也有助于在进行 IPC 之前确认某个分配来自哪个池。


#### 4.3.5.5 CPU 虚拟内存

在使用 CUDA 流序内存分配器 API 时，应避免使用“ulimit -v”设置 VRAM 限制，因为该方式不受支持。

## 4.4 Cooperative Groups


### 4.4.1 引言

Cooperative Groups 是 CUDA 编程模型的一项扩展，用于组织协作线程组。Cooperative Groups 允许开发者控制线程协作的粒度，帮助他们表达更丰富、更高效的并行分解。Cooperative Groups 还提供了诸如 scan 和 parallel reduce 等常见并行原语的实现。长期以来，CUDA 编程模型只提供了一个简单构造来同步协作线程：即线程块内所有线程之间的屏障，由 __syncthreads() 内建函数实现。为了表达更广泛的并行交互模式，许多以性能为导向的程序员转而自行编写临时的、不安全的原语，用于同步单个 warp 内或运行在同一 GPU 上的多个线程块集合中的线程。尽管由此带来的性能提升往往很有价值，但这也导致了一份不断膨胀的脆弱代码集合，编写、调优和长期维护成本高昂，而且

还必须跨 GPU 世代延续下去。Cooperative Groups 提供了一种安全且面向未来的机制，用于编写高性能代码。完整的 Cooperative Groups API 详见 Cooperative Groups API 一节。


### 4.4.2 Cooperative Group 句柄与成员函数

Cooperative Groups 通过 Cooperative Group 句柄进行管理。Cooperative Group 句柄允许参与的线程获知自己在组中的位置、组的大小以及其他组信息。下表列出了部分组成员函数。

**表 10：** 部分成员函数

| 访问器 | 返回值 |
| --- | --- |
| thread_rank() | 调用线程的秩。 |
| num_threads() | 组中线程的总数。 |
| thread_index() | 线程在已启动块内的三维索引。 |
| dim_threads() | 已启动块的三维尺寸，以线程为单位。 |

完整的成员函数列表详见 Cooperative Groups API 一节。


### 4.4.3 默认行为 / 无组执行

表示网格和线程块的组会依据核函数启动配置隐式创建。这些「隐式」组提供了一个起点，开发者可以显式地将其分解为粒度更细的组。可以使用以下方法访问隐式组：

**表 11：** CUDA 运行时隐式创建的 Cooperative Groups

| 访问器 | 组作用域 |
| --- | --- |
| this_thread_block() | 返回包含当前线程块中所有线程的组的句柄。 |
| this_grid() | 返回包含网格中所有线程的组的句柄。 |
| coalesced_threads()[^295-1] | 返回包含某个 warp 中当前活动线程的组的句柄。 |
| this_cluster()[^295-2] | 返回包含当前集群中各线程的组的句柄。 |

更多信息参见 Cooperative Groups API 一节。


#### 4.4.3.1 尽早创建隐式组句柄

为获得最佳性能，建议尽早（即在任何分支发生之前）创建隐式组的句柄，并在整个核函数中使用该句柄。


#### 4.4.3.2 仅以引用方式传递组句柄

建议在把组句柄传入函数时，以引用的方式传递。组句柄必须在声明时初始化，因为它没有默认构造函数。不建议对组句柄进行复制构造。


### 4.4.4 创建 Cooperative Groups

通过把父组划分为若干子组来创建组。当一个组被划分时，会创建一个组句柄来管理由此得到的子组。开发者可以使用以下划分操作：

**表 12：** Cooperative Group 划分操作

| 划分类型 | 说明 |
| --- | --- |
| tiled_partition | 把父组划分为一系列固定大小的子组，按一维、行主序排列。 |
| labeled_partition | 根据条件标签把父组划分为一维子组，条件 |
|  | 标签可以是任意整数类型。 |
| binary_partition | labeled 划分的一种特化形式，其标签只能是 “0” 或 “1”。 |
| 下面的示例展示了如何创建 tiled partition： |  |
| namespacecg=cooperative_groups; |  |
| ∕∕ 获取当前线程的协作组 |  |
| cg::thread_blockmy_group=cg::this_thread_block(); |  |
| ∕∕ 把协作组划分为大小为 8 的 tile |  |
| cg::thread_block_tile<8>my_subgroup=cg::tiled_partition<8>(my_group); |  |
| ∕∕ 以 my_subgroup 的身份执行工作 |  |
| 所采用的最佳划分策略取决于具体上下文。更多信息参见 |  |
| Cooperative Groups API 一节。 |  |


#### 4.4.4.1 避免组创建隐患

划分一个组是集体操作，组内所有线程都必须参与。如果该组是在并非所有线程都会到达的条件分支中创建的，就可能导致死锁或数据损坏。


### 4.4.5 同步

在引入 Cooperative Groups 之前，CUDA 编程模型只允许在线程块之间于核函数完成边界处进行同步。Cooperative Groups 允许开发者以不同粒度同步协作线程组。


#### 4.4.5.1 Sync（同步）

你可以通过调用集体函数 sync() 来同步一个组。与 __syncthreads() 一样，sync() 函数提供以下保证：

- 组内线程在同步点之前进行的所有内存访问（例如读和写），在同步点之后对组内所有线程都是可见的。
- 在任何线程被允许越过同步点之前，组内所有线程都必须到达同步点。

下面的示例展示了一个与 __syncthreads() 等价的 cooperative_groups::sync()。

```cpp
namespace cg = cooperative_groups;
cg::thread_block my_group = cg::this_thread_block();
// 同步块中的线程
cg::sync(my_group);
```

可以使用 Cooperative Groups 同步整个网格。自 CUDA 13 起，Cooperative Groups 不再可用于多设备同步。详情请参见「大规模组」一节。关于同步的更多信息参见 Cooperative Groups API 一节。


#### 4.4.5.2 屏障

Cooperative Groups 提供了一套类似 cuda::barrier 的屏障 API，可用于更高级的同步。Cooperative Groups 屏障 API 与 cuda::barrier 在几个关键方面有所不同：

- Cooperative Groups 屏障会被自动初始化
- 组内所有线程在每个阶段都必须到达并等待一次屏障。
- barrier_arrive 返回一个 arrival_token 对象，该对象必须传入对应的 barrier_wait，在那里被消耗且不能再次使用。

程序员在使用 Cooperative Groups 屏障时必须小心避开隐患：

- 在调用 barrier_arrive 之后、调用 barrier_wait 之前，组不能使用任何集体操作。
- barrier_wait 只保证组内所有线程都已调用 barrier_arrive。barrier_wait 并不保证所有线程都已调用 barrier_wait。

```cpp
namespace cg = cooperative_groups;
cg::thread_block my_group = this_block();
cg::cluster_group cluster = this_cluster();
```

```cpp
auto token = cluster.barrier_arrive();
// 可选：做一些本地处理以隐藏同步延迟
     local_processing(my_group);
// 确保集群中所有其他块都已运行并已初始化共享
```

,→内存，然后再访问 dsmem

```cpp
cluster.barrier_wait(std::move(token));
```


### 4.4.6 集体操作

Cooperative Groups 包含一组可由线程组执行的集体操作。这些操作要求指定组内的所有线程都参与，才能完成。除非 Cooperative Groups API 明确允许使用不同的值，否则组内所有线程在每次集体调用时都必须为对应参数传入相同的值。否则该调用的行为未定义。


#### 4.4.6.1 Reduce（归约）

reduce 函数用于对指定组中每个线程提供的数据执行并行归约。必须通过提供下表所列的某个运算符来指定归约类型。

**表 13：** Cooperative Groups 归约运算符

| 运算符 | 返回值 |
| --- | --- |
| plus | 组内所有值之和 |
| less | 最小值 |
| greater | 最大值 |
| bit_and | 按位 AND 归约 |
| bit_or | 按位 OR 归约 |
| bit_xor | 按位 XOR 归约 |

在硬件支持的情况下，归约会使用硬件加速（需要计算能力 8.0 或更高，由 cuda::arch_traits 的 redux_intrinsic 字段报告）。对于无法使用硬件加速的较旧硬件，提供了软件回退实现。只有 4B 类型会被硬件加速。关于归约的更多信息参见 Cooperative Groups API 一节。下面的示例展示了如何使用 cooperative_groups::reduce() 执行块范围的求和归约。

```cpp
namespace cg = cooperative_groups;
```

```cpp
cg::thread_block my_group = cg::this_thread_block();
int val = data[threadIdx.x];
int sum = cg::reduce(my_group, val, cg::plus<int>());
// 保存归约结果
if (my_group.thread_rank() == 0) {
   result[blockIdx.x] = sum;
}
```


#### 4.4.6.2 Scans（扫描）

Cooperative Groups 包含 inclusive_scan 和 exclusive_scan 的实现，可用于任意大小的组。这些函数对指定组中每个线程提供的数据执行 scan 操作。程序员可以选择性地指定一个归约运算符，如上面的归约运算符表中所列。

```cpp
namespace cg = cooperative_groups;
cg::thread_block my_group = cg::this_thread_block();
int val = data[my_group.thread_rank()];
int exclusive_sum = cg::exclusive_scan(my_group, val, cg::plus<int>());
result[my_group.thread_rank()] = exclusive_sum;
```

关于 scan 的更多信息参见 Cooperative Groups Scan API 一节。


#### 4.4.6.3 Invoke One（调用单个线程）

Cooperative Groups 提供了 invoke_one 函数，用于当必须由单个线程代表某个组执行串行部分工作时使用。

- invoke_one 从调用方组中选定一个任意线程，并使用该线程以给定参数调用所提供的可调用对象。
- invoke_one_broadcast 与 invoke_one 相同，只是调用的结果也会广播给组内所有线程。

线程选择机制不保证是确定性的。下面的示例展示了 invoke_one 的基本用法。

```cpp
namespace cg = cooperative_groups;
cg::thread_block my_group = cg::this_thread_block();
// 确保线程块中只有一个线程打印该消息
cg::invoke_one(my_group, []() {
   printf("Hello from one thread in the block!");
});
```

```cpp
// 同步，确保所有线程都等待消息打印完成
cg::sync(my_group);
```

在可调用对象函数内部不允许与调用方组内的线程通信或同步。允许与调用方组之外的线程通信。


### 4.4.7 异步数据移动

CUDA 中的 Cooperative Groups memcpy_async 功能提供了一种在全局内存与共享内存之间执行异步内存拷贝的方式。memcpy_async 对优化内存传输以及将计算与数据传输重叠以提升性能尤其有用。memcpy_async 函数用于启动从全局内存到共享内存的异步加载。memcpy_async 的使用方式类似「预取」，即在需要数据之前就将其加载进来。wait 函数强制组内所有线程等待异步内存传输完成。在访问共享内存中的数据之前，必须由组内所有线程调用 wait。下面的示例展示了如何使用 memcpy_async 和 wait 来预取数据。

```cpp
namespace cg = cooperative_groups;
cg::thread_group my_group = cg::this_thread_block();
__shared__ int shared_data[];
// 执行从全局内存到共享内存的异步拷贝
cg::memcpy_async(my_group, shared_data + my_group.rank(), input + my_group.
```

,→rank(), sizeof(int));

```cpp
// 在此做一些工作以隐藏延迟。不能使用 shared_data
// 等待异步拷贝完成
cg::wait(my_group);
// 预取的数据现已可用
```

更多信息参见 Cooperative Groups API 一节。


#### 4.4.7.1 memcpy_async 对齐要求

只有当源位于全局内存、目标位于共享内存，并且两者都至少按 4 字节对齐时，memcpy_async 才具有异步性。为获得最佳性能，建议共享内存和全局内存都采用 16 字节对齐。


### 4.4.8 大规模组

Cooperative Groups 支持跨越整个网格的大规模组。此前描述的所有 Cooperative Group 功能都可用于这些大规模组，但有一个显著例外：同步整个网格需要使用 cudaLaunchCooperativeKernel 运行时启动 API。

自 CUDA 13 起，与 Cooperative Groups 相关的多设备启动 API 及相关引用已被移除。


#### 4.4.8.1 何时使用 cudaLaunchCooperativeKernel

cudaLaunchCooperativeKernel 是一个 CUDA 运行时 API 函数，用于启动使用 Cooperative Groups 的单设备核函数，它专门为执行需要块间同步的核函数而设计。该函数确保核函数中的所有线程都能在整个网格范围内同步和协作，而传统的 CUDA 核函数只允许在各个线程块内部同步，无法做到这一点。cudaLaunchCooperativeKernel 确保核函数启动是原子的，即如果该 API 调用成功，那么所指定的线程块数量就会在指定设备上启动。良好的做法是首先通过查询设备属性 cudaDevAttrCooperativeLaunch 来确认设备支持协作启动：

```cpp
int dev = 0;
int supportsCoopLaunch = 0;
cudaDeviceGetAttribute(&supportsCoopLaunch, cudaDevAttrCooperativeLaunch,
```

,→dev); 如果设备 0 支持该属性，将把 supportsCoopLaunch 置为 1。仅计算能力为 6.0 及以上的设备受支持。此外，你必须运行在以下平台之一：

- 不使用 MPS 的 Linux 平台
- 使用 MPS 的 Linux 平台，且设备计算能力为 7.0 或更高
- 最新的 Windows 平台

4.5. 程序化依赖启动与

同步 程序化依赖启动机制允许依赖型次级核函数在同一 CUDA 流中它所依赖的主核函数执行完成之前启动。从计算能力为 9.0 的设备开始，当次级核函数能够完成大量不依赖主核函数结果的工作时，该技术可以带来性能收益。


### 4.5.1 背景

CUDA 应用程序通过在 GPU 上启动并执行多个核函数来利用 GPU。典型的 GPU 活动时间线如图 42 所示。在这里，secondary_kernel 在 primary_kernel 执行完毕后启动。通常需要串行执行，因为 secondary_kernel 依赖于 primary_kernel 产生的结果数据。如果 secondary_kernel 对 primary_kernel 没有依赖关系，则可以使用 CUDA Streams 并发启动二者。即使 secondary_kernel 依赖 primary_kernel，仍然存在一定的并发执行可能。例如，几乎所有核函数都有某种前导部分（preamble），在此期间执行诸如清零缓冲区或加载常量值之类的任务。

![Figure 42](figures/fig-42.png)

**图 42：** GPU 活动时间线

![Figure 43](figures/fig-43.png)

**图 43：** secondary_kernel 的前导部分 图 43 展示了 secondary_kernel 中可以在不影响应用程序的前提下并发执行的那部分内容。请注意，并发启动还让我们能够把 secondary_kernel 的启动延迟隐藏在 primary_kernel 的执行之后。

![Figure 44](figures/fig-44.png)

**图 44：** primary_kernel 与 secondary_kernel 的并发执行 图 44 所示的 secondary_kernel 的并发启动与执行可以通过程序化依赖启动来实现。程序化依赖启动对 CUDA 核函数启动 API 引入了变化，如下一节所述。这些 API 需要计算能力至少为 9.0 才能提供重叠执行。


### 4.5.2 API 说明

在程序化依赖启动中，主核函数与次级核函数在同一 CUDA 流中启动。主核函数应在准备好让次级核函数启动时，由所有线程块执行 cudaTriggerProgrammaticLaunchCompletion。次级核函数必须使用可扩展启动 API 启动，如下所示。

```cpp
__global__ void primary_kernel() {
   // 初始工作，应在启动次级核函数之前完成
   // 触发次级核函数
   cudaTriggerProgrammaticLaunchCompletion();
   // 可与次级核函数同时进行的工作
}
__global__ void secondary_kernel()
{
   // 独立工作
   // 将阻塞，直到次级核函数所依赖的所有主核函数
```

,→完成执行并将结果刷新到全局内存

```cpp
   cudaGridDependencySynchronize();
   // 依赖性工作
}
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
configSecondary.attrs = attribute;
configSecondary.numAttrs = 1;
primary_kernel<<<grid_dim, block_dim, 0, stream>>>();
cudaLaunchKernelEx(&configSecondary, secondary_kernel);
```

当次级核函数使用 cudaLaunchAttributeProgrammaticStreamSerialization 属性启动时，CUDA 驱动可以安全地提前启动次级核函数，而不必在启动次级核函数之前等待主核函数的完成和内存刷新。当所有主核函数线程块都已启动并执行了 cudaTriggerProgrammaticLaunchCompletion 后，CUDA 驱动即可启动次级核函数。如果主核函数没有执行该触发操作，则它隐式地在主核函数的所有线程块退出之后发生。在这两种情况下，次级线程块都可能在主核函数写入的数据变得可见之前启动。因此，当次级核函数配置为程序化依赖启动时，它必须始终使用 cudaGridDependencySynchronize 或其他手段来验证来自主核函数的结果数据已经可用。当使用细粒度同步来做到这一点时，次级核函数仍然以程序化依赖启动的方式启动，也仍然会调用 cudaGridDependencySynchronize，但它会在该调用之前检查所生成的数据中是否存在哨兵值。因此，它可以在调用 cudaGridDependencySynchronize 之前，一旦数据的某一部分被写入就立即消费该部分，而不必等待整个主网格完成。请注意，这些方法为主核函数与次级核函数并发执行提供了机会，但这种行为是机会性的，并不保证一定导致核函数并发执行。以这种方式依赖并发执行是不安全的，可能导致死锁。


### 4.5.3 在 CUDA Graphs 中的使用

程序化依赖启动可以通过流捕获或直接通过边数据在 CUDA Graphs 中使用。要在 CUDA Graph 中使用边数据来编排该功能，请对连接两个核函数节点的边使用 cudaGraphDependencyTypeProgrammatic 类型的 cudaGraphDependencyType 值。该边类型使上游核函数对下游核函数中的 cudaGridDependencySynchronize() 可见。该类型必须与 cudaGraphKernelNodePortLaunchCompletion 或 cudaGraphKernelNodePortProgrammatic 的输出端口配合使用。流捕获所对应的 graph 如下所示：


## 流代码（简化） 对应的 graph 边

```cpp
cudaLaunchAttribute attribute; cudaGraphEdgeData edgeData;
attribute.id = edgeData.type =
```

,→cudaLaunchAttributeProgrammaticStreamSerialization;,→cudaGraphDependencyTypeProgrammatic;

,→,→

```cpp
attribute.val. edgeData.from_port =
```

,→programmaticStreamSerializationAllowed,→cudaGraphKernelNodePortProgrammatic;

,→= 1;,→

```cpp
cudaLaunchAttribute attribute; cudaGraphEdgeData edgeData;
attribute.id = edgeData.type =
```

,→cudaLaunchAttributeProgrammaticEvent;,→cudaGraphDependencyTypeProgrammatic;

,→,→

```cpp
attribute.val.programmaticEvent. edgeData.from_port =
```

,→triggerAtBlockStart = 0;,→cudaGraphKernelNodePortProgrammatic;

,→

```cpp
cudaLaunchAttribute attribute; cudaGraphEdgeData edgeData;
attribute.id = edgeData.type =
```

,→cudaLaunchAttributeProgrammaticEvent;,→cudaGraphDependencyTypeProgrammatic;

,→,→

```cpp
attribute.val.programmaticEvent. edgeData.from_port =
```

,→triggerAtBlockStart = 1;,→cudaGraphKernelNodePortLaunchCompletion;

,→

## 4.6 细粒度同步

细粒度同步使消费者能够通过检查数据本身来判定其输入的每个 tile 何时就绪，而不必等待标志位，也不必等待生产者网格完成。在本章中，tile 是输入数据的一个子集，由消费者线程块作为整体加载并使用。因此，每个消费者线程块只要其 tile 就绪即可立即使用，而生产者则可以继续处理其他 tile。这可以缩短一连串短小且相互依赖的核函数之间的交接延迟。该协议使用一种称为哨兵值（sentinel）的保留位模式来标记尚未写入的数据。该

缓冲区首先用哨兵值初始化。生产者用最终输出值替换它，这些输出值的位模式绝不会与哨兵值匹配；消费者在加载其输入 tile 时会检查哨兵值。生产者还必须遵循第 4.6.4.3 节的存储规则，这样检查未发现哨兵值的 tile 才能被视为已完成。本章描述的是借助 TMA 数据有效性报告的实现方式，该特性在计算能力为 10.7 的设备上可用。批量异步拷贝在把数据从全局内存传输到共享内存的同时即可完成哨兵值检查。它通过一个以 layout::v1 格式初始化的共享内存屏障来报告结果，该格式用于区分拷贝完成与数据就绪。如果拷贝报告了哨兵值，消费者必须重新发起该拷贝；硬件不会自动重试。该协议既可用于协调相互独立的核函数，也可用于协调融合核函数或持久化核函数内部的线程块，前提是生产者在消费者等待期间仍能推进。它同样适用于多 GPU 之间的情形，即当生产者写入消费者 GPU 内存中的缓冲区时，使用作用域涵盖这两块 GPU 的内存操作（参见第 3.2.3 节）。本章讨论的是位于同一 GPU 上的生产者与消费者。本章的示例在同一 GPU 上运行一个初始化核函数、一个生产者核函数和一个消费者核函数，并使用程序化依赖启动使后两者重叠执行。性能收益取决于这种重叠，但正确性则不依赖（参见第 4.6.5 节）。


### 4.6.1 定义

本节中使用了以下术语。Tile：tile 是输入数据的一个子集（例如矩阵中的一个块），由消费者线程块作为整体加载并使用。这一一般性含义不同于 CUDA Tile 编程模型中 tile 的含义（参见第 1.2.2.3.1 节）。哨兵值：哨兵值是一种保留位模式，用于标记生产者尚未写入的数据。缓冲区以哨兵值初始化，生产者绝不会把哨兵值作为结果存储。报告机制决定哨兵值（参见第 4.6.4.1 节）。报告机制：报告机制决定从全局内存到共享内存的批量异步拷贝是否检查它所拷贝的数据，以及以何种方式检查。拷贝通过 PTX 中的限定符或 cuda::ptx 中的参数来指定它。有效性报告机制是指除 .mbarrier::report::disabled 之外的任何报告机制。它指定哨兵值以及拷贝检查源数据的粒度（参见表 15）。layout v1：layout v1 是 PTX mbarrier 对象的 layout::v1 格式。该格式下的屏障会存储一份载荷报告，并允许其主阶段与条件阶段各自独立推进。带有有效性报告机制的拷贝必须由 layout v1 屏障跟踪。report-on 操作：report-on 操作会把信息记录到共享内存屏障的载荷报告中。当拷贝所检查的某个元素与哨兵值匹配时，带有有效性报告机制的拷贝会在跟踪它的屏障上执行一次这样的操作。载荷报告：载荷报告是 layout v1 屏障为每个主阶段所存储的信息，由一个报告谓词和一个报告值组成。它在该阶段开始时为零，当由该阶段跟踪的某个操作执行 report-on 操作时变为非零。主阶段与条件阶段：每个 PTX mbarrier 对象，无论其布局如何，都有一个主阶段和一个条件阶段。当待处理到达计数和事务计数同时归零时，主阶段推进。在 layout v1 屏障中，只有当载荷报告为零时条件阶段才随之推进（参见第 4.6.3.1 节）。报告谓词：报告谓词是载荷报告的一部分，由对主阶段的等待返回。它只有在等待返回 true 时才有意义。此时若由已完成阶段跟踪的某个操作执行了 report-on 操作（例如发现哨兵值的拷贝），则它为 true。


### 4.6.2 背景

生产者核函数把数据（例如一个张量）写入全局内存，消费者核函数再读取它。表 14 总结了对这两个核函数进行排序的几种方式。采用普通的流序时，只有在生产者完成且其全部写入都已变为可见之后，消费者才会被启动。这是最简单但也最粗粒度的机制：消费者要等待最后一个生产者线程块完成，而消费者的启动延迟和设置工作完全暴露在外。程序化依赖启动让消费者提前启动，并在生产者仍在执行时完成其设置工作。然而，该依赖仍然以整个网格为粒度来解除：消费者中的 cudaGridDependencySynchronize() 只有在生产者网格完成且其全部内存操作都已变为可见之后才会返回。标志位协议在两个核函数同时运行时解决各个线程块之间的依赖关系。生产者写入一个 tile，执行一次设备作用域的 release 栅栏，使该 tile 在标志位之前可见（参见第 3.2.3 节），然后写入标志位。消费者以 acquire 语义轮询该标志位，只有在此之后才加载该 tile。因此，关键路径上包含一次栅栏加上两次相互依赖的内存往返。细粒度同步保留了标志位协议的逐 tile 粒度，但去掉了栅栏和标志位。消费者那次未发现哨兵值的加载，同时也是交付数据的加载，因此交接只需一次内存往返而不是两次。作为交换，缓冲区必须在每次使用前用哨兵值填充，且生产者必须遵循一小组规则（参见第 4.6.4.3 节）。

**表 14：** 为生产者核函数和消费者核函数排序的机制

| 机制 | 消费者等待什么 | 粒度 | 要求 |
| --- | --- | --- | --- |
| 流序 | 生产者网格的完成与内存刷新，然后是消费者网格的启动 | 网格 | 无 |
| 程序化依赖启动 | 整个生产者网格的完成及其写入的可见性，由消费者中的 cudaGridDependencySynchronize() 观察 | 网格 | 消费者以程序化流序列化的方式启动 |
| 标志位协议 | 生产者在 release 栅栏之后写入的标志位 | tile | 生产者能够在消费者等待期间继续推进；每个 tile 一个标志位 |
| 细粒度同步 | 数据本身不再持有哨兵值 | tile | 生产者能够在消费者等待期间继续推进；缓冲区以哨兵值初始化；生产者遵循第 4.6.4.3 节的规则 |


### 4.6.3 TMA 数据有效性报告

要使用细粒度同步，消费者需用指定了有效性报告机制的、从全局内存到共享内存的批量异步拷贝来加载每个 tile。该拷贝要么是一维的 cp.async.bulk，要么是使用张量映射的 cp.async.bulk.tensor（参见第 4.13.2.2 节）。如果拷贝所检查的某个元素与哨兵位模式匹配，就会在跟踪该拷贝的共享内存屏障上执行一次 report-on 操作。屏障把这一情况记录在载荷报告中，等待的线程可以与拷贝的完成一同观察到它。数据仍然会被写入共享内存；该报告只是告知核函数数据尚不可用。.report_mechanism 限定符仅支持用于从全局内存到共享内存的拷贝。它要求 PTX ISA 9.4 或更高版本，以及计算能力 10.7 所对应的系列特定的 sm_107f 编译目标，或体系结构特定的 sm_107a 编译目标，或者同系列的更高目标（参见第 5.1.2.2 节）。libcu++ 的 cuda::ptx 命名空间通过 cuda::ptx::cp_async_bulk 和 cuda::ptx::cp_async_bulk_tensor 的额外重载暴露该功能，这些重载接受一个报告机制参数。表 15 列出了可用的机制。

**表 15：** 批量异步拷贝的报告机制

| PTX 限定符 | cuda::ptx 常量 | 哨兵值 | 检查方式 |
| --- | --- | --- | --- |
| （默认） | mbarrier_report_disabled（仅 cp_async_bulk_tensor） | 无 | 无 |
|  |  | 0x80000000（32 位 -0.0） | 每个对齐的 16 字节采样一个元素 |
|  |  | 0x8000（16 位 -0.0） | 每个对齐的 16 字节采样一个元素 |
|  |  | 0x80（8 位 -0.0） | 每个对齐的 16 字节采样一个元素 |
|  |  | 0x8（4 位 -0.0） | 每个对齐的 16 字节采样一个元素 |
|  |  | 0xFF（8 位 NaN）或 0xF（4 位全 1） | 每个元素 |

在使用逐 16 字节的机制时，拷贝会把源中每个对齐的 16 字节块里采样出的一个元素与该模式比较。因此生产者必须以整体为单位写入每个块（参见第 4.6.4.3 节）。per_element::ff 机制会比较每个元素，因此它并不依赖于生产者写入完整的 16 字节块。


#### 4.6.3.1 屏障布局与阶段

使用有效性报告机制的拷贝必须由共享内存屏障跟踪，该屏障以 PTX mbarrier 对象的 layout::v1 格式初始化。每个屏障都有一个主阶段和一个条件阶段。默认格式 layout::v0 跟踪第 4.11.6 节所述的待处理到达计数和事务计数，其两个阶段总是同时推进。layout v1 还会为每个主阶段额外存储一份载荷报告，并允许两个阶段分别推进：

- 当待处理到达计数和事务计数同时归零时，主阶段推进。对于由该屏障跟踪的拷贝，主阶段完成意味着所有字节都已写入共享内存。
- 只有当完成阶段的载荷报告为零时，条件阶段才与主阶段一同推进，也就是说，只有当由该阶段跟踪的没有任何操作执行过 report-on 操作时才如此。如果某个拷贝报告了哨兵值，主阶段会推进而条件阶段不会。每个主阶段开始时其载荷报告为零。

mbarrier.test_wait 和 mbarrier.try_wait 指令通过 .phase_type::primary 或 .phase_type::conditional 限定符来选择要观察哪个阶段。对主阶段的等待还会额外返回一个报告谓词，当载荷报告非零时该谓词为 true。该谓词仅表明由该阶段跟踪的至少有一个拷贝与其模式匹配，它并不指明是哪一个拷贝。因此，若必须区分各个拷贝的结果，就应当用彼此独立的屏障来跟踪它们。这两个阶段恰好对应消费者中的两种角色：

- 负责重新发起拷贝的线程等待主阶段。如果报告谓词被置位，说明数据尚未就绪。于是该线程用预期的字节数再次为屏障装载，重新发起拷贝，并以翻转后的奇偶性等待下一个主阶段。
- 在数据上进行计算的线程等待条件阶段。当拷贝报告哨兵值时，其奇偶性不会改变，因此无论拷贝被重新发起多少次，这些线程等待的都是同一个奇偶性。它们只会被释放一次，即当某次拷贝以有效数据完成时。

在 libcu++ 中，屏障通过 cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, ... ) 创建（参见 libcu++ 中关于 mbarrier_init 的文档）。包装函数 cuda::ptx::mbarrier_try_wait_parity 和 cuda::ptx::mbarrier_test_wait_parity 接受 cuda::ptx::mbarrier_phase_primary（配合一个用于接收报告谓词的 bool&），或者接受不带该参数的 cuda::ptx::mbarrier_phase_conditional。cuda::barrier 对象使用 layout v0，不能与有效性报告机制一起使用。

**注意**
- 1) 每阶段的预期到达数，与 2[^308-20] 相比 -

layout v1 屏障最多接受 511（2[^308-9]

对于 layout v0 为 1。这与计算互联结构传输操作用来报告错误时所使用的布局以及同一份载荷报告相同。若程序把互联结构操作与使用有效性报告机制的拷贝结合使用，其行为是未定义的。


### 4.6.4 协议

本节描述该协议在计算能力为 10.7 的设备上借助 TMA 数据有效性报告的实现方式。该协议由五个步骤组成，分别由管理缓冲区的代码、生产者和消费者来执行：

1. 选择一个有效数据绝不会包含的哨兵值。

2. 在消费者开始加载缓冲区之前，用哨兵值初始化缓冲区。

3. 生成数据时绝不写入哨兵值，并且每个位置只写入一次。使用逐 16-

字节报告机制时，每个对齐的 16 字节块要以整体为单位写入。

4. 在消费者中用会报告有效性的批量异步拷贝加载每个 tile，只要报告了哨兵值就重新发起

该拷贝。

5. 在缓冲区承载下一轮数据之前重新初始化它。


#### 4.6.4.1 哨兵值

报告机制决定哨兵值（参见表 15）。对于该表中带符号位的浮点格式，逐 16 字节的机制使用负零。负零与正零比较时相等，因此生产者可以用正零替换它，而且只有检查零的符号位的操作才能观察到这种替换。per_element::ff 机制使用全 1 模式，它正是 8 位比例因子格式 ue8m0 和 ue5m3 的 NaN 编码。这些格式没有符号位，因此也就没有负零。该检查无论元素类型如何都比较原始位模式，因此 0x80000000 模式可适用于任何 32 位类型，0xFF 模式可适用于任何 8 位类型。对于整数数据，哨兵值必须是能够证明生产者绝不会产生的位模式。使用 per_element::ff 机制时，4 位元素的模式为 0xF，并且每个元素都要与之比较。因此，存放 4 位元数据的缓冲区要用完整的 0xFF 字节来初始化，使得每个字节中的两个 4 位元素都持有该模式。表 16 列出了每种元素类型对应的哨兵值。

**表 16：** 按元素类型划分的哨兵值

| 元素类型 | 哨兵值 | 位模式 | 元素宽度 |
| --- | --- | --- | --- |
| 32 位浮点数 (float) | -0.0 | 0x80000000 | 32 位 |
| 16 位浮点数 (half,bfloat16) | -0.0 | 0x8000 | 16 位 |
| 8 位浮点数 (e4m3,e5m2) | -0.0 | 0x80 | 8 位 |
| 4 位浮点数 (e2m1) | -0.0 | 0x8 | 4 位 |
| 无符号位的 8 位比例因子 (ue8m0,ue5m3) 以及其他绝不会含有 0xFF 的 8 位数据 | NaN / 全 1 | 0xFF | 8 位 |
| 绝不会含有 0xF 的 4 位元数据（例如稀疏性元数据） | 全 1 | 0xF（缓冲区以 0xFF 字节初始化） | 4 位 |
| 整数数据 | 生产者绝不会产生的值 | 0x80000000,0x8000,0x80 或 0xFF | 32、16 或 8 位 |


#### 4.6.4.2 缓冲区初始化

消费者所等待的每一个位置的数据，都必须在生产者写入之前用哨兵值初始化。初始化还必须在消费者加载该位置之前对消费者可见。初始化就是一组普通的存储，随后是初始化代码与消费者之间的排序。第一次初始化通常放在单独的核函数中，或者放在生产者中。在单独的核函数中。位于同一流中更早位置的独立核函数，或者图中更早的节点，写入哨兵值，并由流序或图依赖关系保证其可见性。这样可以把

初始化代码从生产者和消费者中分离出来，并且可以让一个核函数清空多个缓冲区，但代价是增加一次启动，并让框架负责调度这次清空。在生产者中。生产者在自己触发依赖启动之前，先把哨兵值写入自己的输出。生产者线程块中的各个线程把哨兵值写入该块的输出 tile 并进行同步。随后由一个线程执行 release 栅栏，紧接着执行 cudaTriggerProgrammaticLaunchCompletion()：

```cpp
// 块中的每个线程都把哨兵值写入该块的输出 tile。
write_sentinel_to_output_tile();
__syncthreads(); // 块中所有哨兵存储都排在栅栏之前，并且
```

,→触发操作

```cpp
if (threadIdx.x == 0) {
    cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_
```

,→device);

```cpp
    cudaTriggerProgrammaticLaunchCompletion();
}
// 计算并存储结果；它们将替换哨兵值。
```

程序顺序中位于 griddepcontrol.launch_dependents 之前的 release 栅栏，会与依赖网格的启动同步。该保证要求两个核函数运行在同一个内存同步域中且栅栏具有设备作用域，或者要求该栅栏具有系统作用域。由于触发操作在整个线程块中首次执行时对整个线程块生效，那些写入哨兵值的线程会在触发操作之前同步，从而保证每一次哨兵存储都排在栅栏之前。哨兵存储、栅栏和触发操作会推迟消费者的启动。它们也会推迟生产者自身的工作，除非由一个本来空闲的 warp 来执行这些操作。当一个 warp 写入哨兵值而其他 warp 计算用于替换它的输出值时，这些 warp 必须同步，以保证每一次输出存储都排在同一位置的哨兵存储之后。像示例中那样改用独立的初始化核函数，可以让生产者在启动时就触发。如果改用批量异步存储来写入哨兵值，那么发起这些存储的线程必须用 cp.async.bulk.commit_group 提交它们，并在线程块同步之前用 cp.async.bulk.wait_group 等待其完成。该指令的 .read 变体只等到源被读取为止，这是不够的。如果哨兵值用普通存储写入、结果用批量异步存储写入，那么这两类存储使用不同的代理。于是每个线程还要在自己的哨兵存储之后、线程块同步之前执行一次代理栅栏（cuda::ptx::fence_proxy_async）（参见异步代理）。持久化生产者的每个线程块可以承担若干个线程块索引的工作，例如在 grid-stride 循环中。它首先把哨兵值写入所有这些索引对应的输出 tile。随后它进行同步、执行 release 栅栏并触发一次，而不是每个索引触发一次。如果线程块在触发之后又获得了更多索引，例如通过集群启动控制获得，那么这些索引对应的输出 tile 必须已经持有哨兵值，例如来自一个独立的初始化核函数。


#### 4.6.4.3 生产者规则

生产者必须遵循三条规则：绝不写入哨兵值；每个位置只写入一次；使用逐 16 字节报告机制时，每个对齐的 16 字节块要以整体为单位写入。第一条规则避免消费者无限期等待；另外两条则使检查未发现哨兵值的 tile 可以被视为已完成。规范化。把哨兵值作为合法值输出的生产者可能使消费者无限期等待，因此结果在存储之前必须先规范化。当哨兵值为负零时，负零结果会被替换为正零。用 __fadd_rn() 加上正零即可做到这一点，如示例中所示，

因为在就近舍入模式下负零加正零等于正零。与 0.0f 作相等比较再接一个 select，也能把负零替换为正零，因为该比较对两种零都为真。对于 sm_107f 和 sm_107a 编译目标，PTX 的 cvt 指令接受 .pzo（仅正零）限定符。该限定符在收窄浮点转换（例如从 float 转为 half 或转为 8 位格式）的过程中完成同样的替换。当哨兵值采用 NaN 模式时，生产者同样绝不能存储 NaN。用 fmaxf 和 fminf 做钳位可以去掉 NaN，因为当另一个操作数为 NaN 时，这两个函数返回数值操作数。当哨兵值为整数时，生产者绝不能存储该值，例如可以让结果饱和从而避开它。只写一次。每个位置必须以它的最终值写入一次。先写入部分结果、之后再更新的位置（例如使用原子加法的 split-K 归约中的位置）与本协议不兼容，因为消费者可能会接受那个部分值。整块写入。生产者用单次 128 位存储写入每个对齐的 16 字节块，例如示例中封装在一个小辅助函数里的 PTX st.relaxed.gpu.global.b128 指令。带 .relaxed.gpu 限定符和 .b128 类型的批量异步存储同样能用一次 128 位操作写入每个对齐块。使用逐 16 字节报告机制时，把每个块作为整体写入是一项要求。该检查每个块最多只需检查一个元素，因此由若干次较窄存储拼装而成的块，可能在某些元素仍持有哨兵值的情况下被报告为有效。


#### 4.6.4.4 消费者检查

消费者用带有效性报告机制的批量异步拷贝加载每个 tile，只要报告谓词仍被置位就重新发起该拷贝（参见第 4.6.3.1 节）。像示例中那样以 acquire 语义等待条件阶段的线程，只要该阶段完成即可使用该 tile，无需任何额外的栅栏。这只涵盖该拷贝所加载的数据。如果消费者还依赖生产者写入的其他数据，那些数据仍需要常规同步，例如 cudaGridDependencySynchronize() 或一对 release 与 acquire。


#### 4.6.4.5 缓冲区复用

在缓冲区能够承载下一轮数据之前，必须重新初始化它，而且这次重新初始化不得与仍在读取上一轮数据的消费者发生竞态。在两三个缓冲区之间轮转可以把清空操作移出关键路径，因为一个缓冲区在被清空时，其他缓冲区仍可被写入和读取。消费者也可以在消费完某个 tile 之后重新初始化该 tile，例如在持久化核函数或迭代核函数中。只有在不存在其他消费者线程块仍可能读取该 tile 的情况下这才安全，例如由单个消费者线程块读取每个 tile 时。重新初始化还必须排在下一个生产者的写入之前，并在下一个消费者加载该 tile 之前变为可见，这可能需要一次代理栅栏（参见异步代理）。


#### 4.6.4.6 部分 tile 与填充

带有效性报告的拷贝所读取的每一个元素，最终都必须持有一个非哨兵值的值，否则消费者可能无限期等待。生产者从不写入的元素，例如超出有效数据的最后一个 tile 的部分，或为对齐而插入的填充，可以用三种方式处理：

- 这些元素用非哨兵值的值初始化。
- 生产者用规范化的值（例如正零）写入它们。
- 拷贝被限制在有效数据范围内，例如通过张量映射的边界来限定。

当有效数据结束于某个对齐的 16 字节块内部时，例如因为张量的一行长度不是 16 字节的整数倍，该块的其余部分就需要格外小心。即使张量映射的边界把它们排除在拷贝之外，它们超出有效数据的字节最终也必须持有非哨兵值的值。最简单的办法是让生产者以整体为单位写入整个块，在有效数据之外的部分使用规范化的值。使用逐 16 字节机制时，仅用非哨兵值的值初始化那些字节可能并不充分，因为该块可能在其有效数据被写入之前就已被接受。带 .ignore_oob 限定符的一维拷贝不能使用有效性报告机制（参见 cp.async.bulk）。


### 4.6.5 生产者与消费者的并发

等待某个 tile 的消费者线程块，在生产者写入该 tile 之前无法推进。因此，生产者必须能够在消费者线程块等待期间继续推进，而性能收益只有在两个核函数发生重叠时才会出现。本章把细粒度同步与程序化依赖启动配合使用，后者保证了生产者的推进并允许两个核函数重叠：

- 生产者在其初始化策略允许的尽早时机调用 cudaTriggerProgrammaticLaunchCompletion()（参见第 4.6.4.2 节），以便消费者能在生产者仍在计算时被调度。
- 消费者以 cudaLaunchAttributeProgrammaticStreamSerialization 属性启动，或者在 CUDA graph 中通过 cudaGraphKernelNodePortProgrammatic 端口的程序化边启动（参见第 4.5.3 节）。
- 消费者在调用 cudaGridDependencySynchronize() 之前先加载生产出的数据。该调用会等待整个生产者网格，这正是细粒度同步针对已加载数据所取代的那种粗粒度依赖。消费者仍必须进行该调用，例如在消费完已加载数据之后再调用，此时该调用处于交接关键路径之外。

推进保证。在每个生产者线程块都执行了触发操作或退出之前，消费者网格不会被启动。因此，当第一个消费者线程块开始加载数据时，每个生产者线程块都已经在驻或已经结束。消费者线程块无法阻止任何生产者线程块被调度。独立的流。当生产者与消费者位于不同的流中时，程序化事件可以提供同样的推进保证。生产者以 cudaLaunchAttributeProgrammaticEvent 属性启动，并记录一个用 cudaEventDisableTiming 创建的事件，消费者的流则等待该事件。当这两个流被捕获进 CUDA graph 时，该依赖会成为两个核函数节点之间的程序化边（参见第 4.5.3 节）。如果该属性的 triggerAtBlockStart 字段非零，那么只要每个生产者线程块都已启动，该事件就可以触发。此时哨兵值必须在生产者开始之前写入，例如由一个独立的核函数写入。消费者在消费完已加载数据之后仍会调用 cudaGridDependencySynchronize()。若没有这样的依赖，两次启动之间就没有顺序关系，先占用 GPU 的消费者可能会饿死生产者（参见第 5.9.3.1 节）。重叠。两个核函数是否真的重叠仍然取决于机会，这与程序化依赖启动的总体情况相同。没有重叠时协议依然是正确的，因为消费者会不断重新发起拷贝直到数据就绪。重叠可能发生在生产者最后一波所留下的空闲 SM 上，或者发生在有足够空间容纳两个核函数线程块的 SM 上。示例还采取了两个进一步的措施，使重叠更有可能发生：

- 示例按照第 4.9.5 节的建议，在启动该序列之前用 cudaFuncGetAttributes() 加载全部三个核函数。若采用默认启用的延迟加载，核函数否则会在其首次启动时才被加载，这可能使核函数执行串行化。

- 示例为生产者和消费者设置相同的 cudaFuncAttributePreferredSharedMemoryCarveout 值（参见第 3.2.6 节）。一个 SM 的 L1 缓存与共享内存共用同一个统一数据缓存，其划分比例按核函数配置，而共享内存配置不同的核函数可能会因该重新配置而串行执行。驱动把 carveout 视为提示。


### 4.6.6 示例

下面的示例用一个流中的三个核函数为 float 数据实现了该协议。一个初始化核函数用哨兵值填充中间缓冲区，一个生产者核函数把输入数组翻倍后写入该缓冲区，一个消费者核函数则反转结果中每个 1024 元素 tile 的元素顺序。每个生产者线程写入一个 16 字节块，每个消费者线程块用一个会报告有效性的、一维的批量异步拷贝把一个 tile 加载到共享内存。哨兵值、结果的规范化以及初始化核函数定义如下：

```cpp
// 哨兵值是负零。对 32 位
// float 而言，其位模式为 0x80000000；生产者的有效输出绝不会含有该模式（参见
```

,→canonicalize()）。

```cpp
constexpr uint32_t SENTINEL_BITS = 0x80000000u;
// 生产者绝不能产生哨兵值。__fadd_rn() 在就近舍入模式下加上正零，
// 这会把负零结果变成正零。
// 其他值都不会变成哨兵值，NaN 也仍然是 NaN。
__device__ __forceinline__ float canonicalize(float v)
{
    return __fadd_rn(v, 0.0f);
}
// 用 16 字节存储把缓冲区填满哨兵值。
__global__ void init_sentinel_kernel(float4 *buf, int num_chunks)
{
    const float s = __uint_as_float(SENTINEL_BITS);
    const float4 sentinel = make_float4(s, s, s, s);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_chunks; i +=
```

,→gridDim.x * blockDim.x)

```cpp
    {
        buf[i] = sentinel;
    }
}
```

由于哨兵值由一个独立的核函数写入（参见第 4.6.4.2 节），触发操作之前不需要任何东西，生产者在启动时就触发依赖启动。随后它对自己的结果进行规范化，并以设备作用域下的一次 relaxed 128 位存储把每个块写入一次：

```cpp
// relaxed、设备作用域下对一个对齐的 16 字节块进行 128 位存储。
__device__ __forceinline__ void store_chunk_relaxed_gpu(float4 *p, const
```

,→float4 &v)

```cpp
{
    __int128 bits;
    memcpy(&bits, &v, sizeof(bits));
    asm volatile("st.relaxed.gpu.global.b128 [%0], %1;" : : "l"(p), "q"(bits)
```

,→: "memory");

```cpp
}
__global__ void producer_kernel(const float4 *__restrict__ in, float4 *__
```

,→restrict__ out)

```cpp
{
    // 让消费者尽早启动。哨兵值已经
    // 由一个独立的核函数写入，因此触发操作之前不需要任何东西，
```

,→就在这里。

```cpp
    cudaTriggerProgrammaticLaunchCompletion();
    const int chunk = blockIdx.x * blockDim.x + threadIdx.x;
    float4 v = in[chunk];
    v.x = canonicalize(2.0f * v.x);
    v.y = canonicalize(2.0f * v.y);
    v.z = canonicalize(2.0f * v.z);
    v.w = canonicalize(2.0f * v.w);
    // 每个对齐的 16 字节块只写入一次，使用单次 128 位存储，
    // 这正是逐 16 字节有效性检查所要求的。
    store_chunk_relaxed_gpu(&out[chunk], v);
}
```

消费者的拷贝以内联 PTX 编写，使用 .relaxed.gpu 限定符和 .b128 类型，屏障操作则使用 libcu++ 的 cuda::ptx 包装函数。因此，与生产者的存储一样，该拷贝以设备作用域下强制的、自然对齐的 128 位操作访问全局内存。当通用代理和异步代理都处于设备作用域时，通过通用代理发起的强制写最终会通过异步代理对同一位置的强制访问变得可见。relaxed 操作是指既不带 release 也不带 acquire 语义的强制操作。在消费者中，线程 0 初始化一个 layout v1 屏障，以 32 位负零报告机制发起拷贝，并在报告谓词表明该 tile 尚未就绪时重新发起它。所有线程在读取该 tile 之前都以奇偶性 0 等待条件阶段，并在写完各自的结果之后调用 cudaGridDependencySynchronize()：

```cpp
// relaxed、设备作用域下从全局内存到共享内存的批量异步拷贝，
// 它把每个对齐的 16 字节块中采样出的一个元素与
// 32 位负零哨兵值比较，并报告是否有元素匹配。该拷贝
// 以 128 位操作访问全局内存，并在
// layout v1 屏障 `bar` 上完成。
__device__ __forceinline__ void copy_tile_report_validity(void *smem_dst,
```

,→const void *gmem_src, uint32_t bytes,

```cpp
                                                          uint64_t *bar)
{
    asm volatile("cp.async.bulk.relaxed.gpu.shared::cta.global.
```

,→mbarrier::complete_tx::bytes"

```cpp
".mbarrier::report::validity::per_16bytes::80000000.b128 [
```

,→%0], [%1], %2, [%3];"

```cpp
:
: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(smem_
```

,→dst))), "l"(gmem_src), "r"(bytes),

```cpp
                   "r"(static_cast<uint32_t>(__cvta_generic_to_shared(bar)))
                 : "memory");
}
```

```cpp
__global__ void consumer_kernel(const float *produced, float *__restrict__
```

,→result)

```cpp
{
    // 一维批量拷贝的源和目标必须是 16 字节
    // 对齐的，且大小必须是 16 字节的整数倍。
    __shared__ alignas(128) float tile[TILE_ELEMS];
    // 带有效性报告机制的拷贝必须由 layout v1
    // 屏障跟踪，该屏障会存储载荷报告。
    __shared__ alignas(8) uint64_t bar;
    if (threadIdx.x == 0)
    {
        ptx::mbarrier_init(ptx::layout_v1, &bar, 1); // 每个阶段一次到达：
```

,→由发起拷贝的线程到达

```cpp
}
    __syncthreads();
    const float *src = produced + blockIdx.x * TILE_ELEMS;
    if (threadIdx.x == 0)
    {
        uint32_t primary_parity = 0;
        for (;;)
        {
            // 用预期的字节数为当前主阶段装载，然后
            // 启用有效性报告后发起拷贝。
            ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
```

,→ptx::space_shared, &bar, sizeof(tile));

```cpp
copy_tile_report_validity(tile, src, sizeof(tile), &bar);
// 等待*主*阶段，它在所有字节
```

,→都

```cpp
// 落地之后完成。报告谓词表明某个采样元素
```

,→是否仍

```cpp
// 持有哨兵值。
bool sentinel_seen = false;
while (!ptx::mbarrier_try_wait_parity(ptx::mbarrier_phase_primary,
```

,→ ptx::sem_acquire, ptx::scope_cta,

```cpp
sentinel_seen, &bar,
```

,→primary_parity))

```cpp
{
}
if (!sentinel_seen)
{
    break; // 有效数据：条件阶段也已
```

,→推进

```cpp
}
// 尚未就绪：生产者对该 tile 的部分存储还
```

,→未

```cpp
// 对该拷贝可见。不过主阶段反正已经完成，因此
```

,→下一次

```cpp
        // 拷贝由随后的主阶段跟踪。
        primary_parity ^= 1;
    }
}
// 每个线程都等待*条件*阶段。它只在某次
// 拷贝完成且未报告哨兵值时才推进，因此线程等待
```

,→奇偶性 0

```cpp
// 无论拷贝被重新发起多少次。
while (!ptx::mbarrier_try_wait_parity(ptx::mbarrier_phase_conditional,
```

,→ ptx::sem_acquire, ptx::scope_cta, &bar, 0))

```cpp
{
}
// 共享内存中的 tile 已经完整且有效。消费它：每个线程
// 写入反转后 tile 中的四个元素。
float *out = result + blockIdx.x * TILE_ELEMS;
for (int i = 4 * threadIdx.x; i < 4 * threadIdx.x + 4; ++i)
{
    out[i] = tile[TILE_ELEMS - 1 - i];
}
// 依赖网格仍然必须调用 cudaGridDependencySynchronize()。
```

,→在这里调用它

```cpp
    // ——在已加载数据被消费之后——可使这次等待不处于交接的
    // 关键路径上。
    cudaGridDependencySynchronize();
}
```

到达计数。该屏障的到达计数为一：只有发起拷贝的线程会到达，它通过 mbarrier_arrive_expect_tx 到达，并且每个主阶段到达一次，包括每次重新发起的拷贝。在主机端，三个核函数被预先加载，生产者和消费者被赋予相同的共享内存 carveout（参见第 4.6.5 节）。随后这三个核函数被启动到同一个流中。流序保证哨兵值在生产者开始之前可见，而只有消费者以程序化流序列化的方式启动，从而可以在生产者运行期间开始执行：

```cpp
// 在启动该序列之前加载全部三个核函数。采用延迟模块
// 加载（默认行为）时，核函数否则会在其首次启动时才被加载，
// 这可能使核函数执行串行化，并让生产者与
// 消费者无法重叠。
cudaFuncAttributes func_attr;
CUDA_CHECK(cudaFuncGetAttributes(&func_attr, init_sentinel_kernel));
CUDA_CHECK(cudaFuncGetAttributes(&func_attr, producer_kernel));
CUDA_CHECK(cudaFuncGetAttributes(&func_attr, consumer_kernel));
// 一个 SM 的 L1 缓存与共享内存共用同一个统一数据
```

,→缓存，

```cpp
// 驱动按核函数配置两者的划分比例。共享内存配置不同的
// 核函数可能会因该重新配置而串行执行。
// 生产者不使用共享内存而消费者使用，因此两者
```

,→请求

```cpp
// 相同的 carveout。
```

```cpp
CUDA_CHECK(cudaFuncSetAttribute(producer_kernel,
```

,→cudaFuncAttributePreferredSharedMemoryCarveout,

```cpp
                                cudaSharedmemCarveoutMaxShared));
CUDA_CHECK(cudaFuncSetAttribute(consumer_kernel,
```

,→cudaFuncAttributePreferredSharedMemoryCarveout,

```cpp
                                cudaSharedmemCarveoutMaxShared));
// 1. 用哨兵值初始化中间缓冲区。流序
// 保证这一操作在生产者
```

,→开始之前完成并变为可见。

```cpp
init_sentinel_kernel<<<NUM_TILES, THREADS, 0, stream>>>(d_mid, NUM_ELEMS /
```

,→ 4);

```cpp
// 2. 正常启动生产者。
producer_kernel<<<NUM_TILES, THREADS, 0, stream>>>(d_in, d_mid);
// 3. 以程序化依赖启动的方式启动消费者，使其可以
// 在生产者仍在运行时开始执行。
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attribute[0].val.programmaticStreamSerializationAllowed = 1;
cudaLaunchConfig_t config = {};
config.gridDim = NUM_TILES;
config.blockDim = THREADS;
config.stream = stream;
config.attrs = attribute;
config.numAttrs = 1;
CUDA_CHECK(cudaLaunchKernelEx(&config, consumer_kernel, (const float *)d_
```

,→mid, d_out));


### 4.6.7 warp 特化的核函数

在示例中，由一个线程发起拷贝、等待主阶段，并在报告了哨兵值时重新发起拷贝。采用多级流水线的 warp 特化核函数（参见第 4.11.7 节）则可以改为增加一个重试 warp：

- 加载 warp 负责发起每个阶段的拷贝，与不使用细粒度同步时一样。
- 重试 warp 等待每个阶段的主阶段，并为每个阶段单独跟踪一个奇偶性。当某个阶段的报告谓词被置位时，重试 warp 会为该阶段重新发起所有拷贝。
- 计算 warp 只等待条件阶段。只有发起或重新发起拷贝的那个 warp 才会到达跟踪该拷贝的屏障。
- 当某个阶段的报告谓词未被置位时，重试 warp 还会到达那个表示该阶段已就绪可被填充的屏障（一次 consumer_release 操作，参见第 4.12 节）。若没有这次到达，加载 warp 可能在重试 warp 检查完之前的拷贝之前就重新填充该阶段，而重试 warp 就会漏掉一次报告。

使用 cp.async.bulk.tensor 的 .cta_group::2 限定符时，一个屏障可以跟踪写入集群中某个 CTA 对里两个线程块的拷贝，但只有持有该屏障的线程块才能在它上面等待。如果另一个线程块要重新发起自己的拷贝或使用这些数据，就必须被告知拷贝何时完成以及是否报告了哨兵值，例如通过分布式共享内存来传达。


### 4.6.8 指导原则

以下要点说明了该技术在何时划算，以及常见的错误来源。适用性。细粒度同步可以缩短核函数之间的交接。它对由短小核函数组成的链条很有帮助，只要这些核函数的消费者线程块能在生产者的最后几个线程块仍在运行时就开始执行。冗长且受吞吐量限制的核函数收益甚微，而且它们仍要为初始化付出代价。哨兵值残留。如果其拷贝所依赖的某个位置一直保有哨兵值，消费者就可能挂起，例如未被写入的填充（参见第 4.6.4.6 节），或者当哨兵值为 NaN 时的 NaN 结果（参见第 4.6.4.3 节）。在调试期间，可以让重试循环在重新发起足够多次之后陷入陷阱，从而把这类挂起变成主机可观测的错误。缺少初始化。缓冲区若在每次使用前未用哨兵值初始化，就可能导致结果错误而不是挂起，因为拷贝对陈旧数据不会报告任何东西，而消费者会把它当作已就绪来接受。

## 4.7 绿色上下文

绿色上下文（GC）是一种轻量级上下文，自创建之日起便与一组特定的 GPU 资源相关联。用户可以在创建绿色上下文期间对 GPU 资源（目前为流式多处理器（SM）和工作队列（WQ））进行划分，使得以某个绿色上下文为目标的 GPU 工作只能使用为它划分的 SM 和工作队列。这样做有助于减少、或更好地控制因共用资源而导致的干扰。一个应用程序可以拥有多个绿色上下文。使用绿色上下文不需要对 GPU 代码（核函数）做任何修改，只需在主机侧做少量改动（例如创建绿色上下文，以及为该绿色上下文创建流）。绿色上下文功能在多种场景下都很有用。例如，在没有其他约束的前提下，它可以确保始终有部分 SM 可供延迟敏感的核函数开始执行；或者无需修改任何核函数即可快速测试使用更少 SM 所产生的效果。绿色上下文支持最早通过 CUDA Driver API 提供。自 CUDA 13.1 起，上下文通过执行上下文（EC）这一抽象暴露在 CUDA runtime 中。目前，执行上下文既可以对应主上下文（runtime API 用户一直在隐式交互的上下文），也可以对应绿色上下文。在指代绿色上下文时，本节交替使用「执行上下文」和「绿色上下文」两个术语。由于绿色上下文已在 runtime 中暴露，强烈建议直接使用 CUDA runtime API。本节也将只使用 CUDA runtime API。本节其余部分的组织方式如下：第 4.7.1 节给出一个动机示例，第 4.7.2 节强调易用性，第 4.7.3 节介绍设备资源和资源描述符结构体。第 4.7.4 节说明如何创建绿色上下文，第 4.7.5 节说明如何启动以其为目标的工作，第 4.7.6 节介绍若干额外的绿色上下文 API。最后，第 4.7.7 节以一个示例收尾。


### 4.7.1 动机 / 何时使用

启动 CUDA 核函数时，用户无法直接控制该核函数将在多少个 SM 上执行。用户只能通过改变核函数的启动几何配置，或者改变任何能够影响核函数每个 SM 上最大活跃线程块数量的因素，来间接施加影响。此外，当多个核函数在 GPU 上并行执行时（运行在不同 CUDA 流上的核函数，或作为 CUDA graph 一部分运行的核函数），它们也可能争用相同的 SM 资源。

然而，存在这样一些使用场景：用户需要确保始终有 GPU 资源可供延迟敏感的工作启动，并尽快完成。绿色上下文提供了一条通往这一目标的途径——通过划分 SM 资源，使给定的绿色上下文只能使用特定的 SM（即创建时为其划分的那些 SM）。图 45 展示了这样一个示例。假设有一个应用程序，其中两个相互独立的核函数 A 和 B 运行在两个不同的非阻塞 CUDA 流上。核函数 A 先被启动并开始执行，占用了所有可用的 SM 资源。之后，当延迟敏感的核函数 B 被启动时，已经没有可用的 SM 资源了。结果，核函数 B 只能等到核函数 A 逐渐退出（即核函数 A 的线程块执行完毕）之后才能开始执行。第一张图就展示了关键工作 B 被延迟的这种情形。图中 y 轴显示 SM 的占用百分比，x 轴表示时间。

![Figure 45](figures/fig-45.png)

**图 45：** 动机：绿色上下文的静态资源划分使延迟敏感的工作 B 能够更早开始并完成 使用绿色上下文，可以对 GPU 的 SM 进行划分，使以核函数 A 为目标的绿色上下文 A 能够访问 GPU 的一部分 SM，而以核函数 B 为目标的绿色上下文 B 能够访问其余的 SM。在这种设置下，无论核函数 A 的启动配置如何，它只能使用为绿色上下文 A 划分的 SM。因此，当关键核函数 B 被启动时，在没有其他资源约束的前提下，可以保证有可用的 SM 供其立即开始执行。如图 45 中的第二张图所示，尽管核函数 A 的持续时间可能会增加，但延迟敏感的工作 B 将不再因 SM 不可用而被延迟。图中为了说明目的，将绿色上下文 A 划分的 SM 数量设为相当于该 GPU 的 80% SM。这一行为无需对核函数 A 和 B 做任何代码修改即可实现。只需确保它们在属于相应绿色上下文的 CUDA 流上启动即可。每个绿色上下文可访问的 SM 数量应由用户在创建绿色上下文时逐案决定。

工作队列：流式多处理器是可以为绿色上下文划分的一种资源类型。另一种资源类型是工作队列。可以把工作队列看作一种黑盒资源抽象，它连同其他因素一起影响 GPU 工作的并发执行。如果相互独立的 GPU 工作任务（例如提交到不同 CUDA 流上的核函数）映射到同一个工作队列，就可能在这些任务之间引入虚假依赖，从而导致它们串行执行。用户可以通过 CUDA_DEVICE_MAX_CONNECTIONS 环境变量（参见第 5.2 节、第 3.1 节）影响 GPU 上工作队列的上限。在前述示例的基础上，假设工作 B 与工作 A 映射到同一个工作队列。那么

这种情况下，即使 SM 资源可用（绿色上下文的情形），工作 B 仍可能需要等待工作 A 完整完成。与 SM 类似，用户无法直接控制底层可能使用的具体工作队列。但绿色上下文允许用户以预期的并发流排序工作负载数量来表达他们所期望的最大并发度。随后驱动程序可以将该值用作提示，尽量避免不同执行上下文的工作使用相同的工作队列，从而防止执行上下文之间出现非预期的干扰。


## 注意

即使为每个绿色上下文划分了不同的 SM 资源和工作队列，也无法保证相互独立的 GPU 工作能够并发执行。最好把「绿色上下文」一节中描述的所有技术都理解为：它们消除了一些可能阻碍并发执行的因素（即减少潜在的干扰）。


## 绿色上下文与 MIG 或 MPS 的对比

为完整起见，本节简要比较绿色上下文与另外两种资源划分机制：MIG（Multi-Instance GPU）和 MPS（Multi-Process Service）。MIG 将支持 MIG 的 GPU 静态划分为多个 MIG 实例（“更小的 GPU”）。这种划分必须发生在应用程序启动之前，不同的应用程序可以使用不同的 MIG 实例。对于应用程序始终未能充分利用可用 GPU 资源的用户而言，使用 MIG 会很有益；随着 GPU 规模变大，这一问题会愈发突出。使用 MIG 时，用户可以在不同的 MIG 实例上运行这些不同的应用程序，从而提升 GPU 利用率。对于云服务提供商（CSP）而言，使用 MIG 也很有吸引力，不仅因为它能提升此类应用程序的 GPU 利用率，还因为它能在运行于不同 MIG 实例上的客户端之间提供服务质量（QoS）与隔离。更多细节请参阅上文链接的 MIG 文档。但是，使用 MIG 无法解决此前描述的那种问题场景：关键工作 B 因同一应用程序的其他 GPU 工作占满了全部 SM 资源而被延迟。对于运行在单个 MIG 实例上的应用程序而言，这一问题仍然存在。为解决该问题，可以将绿色上下文与 MIG 一同使用。在这种情况下，可供划分的 SM 资源就是给定 MIG 实例的资源。MPS 主要面向不同进程（例如 MPI 程序），允许它们同时在 GPU 上运行而无需时间片轮转。它要求在应用程序启动之前先运行 MPS 守护进程。默认情况下，MPS 客户端会争用其所在 GPU 或 MIG 实例的全部可用 SM 资源。在这种多客户端进程的场景中，MPS 可以使用 active thread percentage 选项支持 SM 资源的动态划分，该选项对 MPS 客户端进程可使用的 SM 百分比设置了上限。与绿色上下文不同，active thread percentage 的划分发生在 MPS 的进程层级，且该百分比通常在应用程序启动之前通过环境变量指定。MPS 的 active thread percentage 表示给定的客户端应用程序不能使用某 GPU 超过 x% 的 SM，假设为 N 个 SM。然而，这 N 个 SM 可以是该 GPU 任意位置的 SM，并且也可以随时间变化。另一方面，在创建时划分了 N 个 SM 的绿色上下文只能使用这特定的 N 个 SM。自 CUDA 13.1 起，MPS 在启动 MPS 控制守护进程时显式启用的情况下也支持静态划分。使用静态划分时，用户必须在应用程序启动时指定 MPS 客户端进程可使用的静态分区。在这种情况下，基于 active thread percentage 的动态共享不再适用。静态划分模式下的 MPS 与绿色上下文之间的一个关键区别在于：MPS 面向的是不同进程，而绿色上下文在同一进程内同样适用。此外，与绿色上下文不同，采用静态划分的 MPS 不允许对 SM 资源进行超额订阅。对于通过 cuCtxCreate 驱动 API 创建的 CUDA 上下文，使用 MPS 时还可以借助 execution affinity 以编程方式划分 SM 资源。这种编程式划分允许来自一个或多个进程的

各个客户端 CUDA 上下文各自最多使用指定数量的 SM。与 active thread percentage 的划分一样，这些 SM 可以是该 GPU 任意位置的 SM，并且可以随时间变化，这一点与绿色上下文的情形不同。即便存在静态 MPS 划分，该选项也依然可用。请注意，与 MPS 上下文相比，创建绿色上下文要轻量得多，因为许多底层结构由主上下文拥有，因而被共享。


### 4.7.2 绿色上下文：易用性

为说明绿色上下文使用起来有多容易，假设你有下面这段代码，它创建两个 CUDA 流，然后调用一个通过 <<<>>> 在这些 CUDA 流上启动核函数的函数。如前所述，除了改变核函数的启动几何配置之外，无法影响这些核函数可以使用多少个 SM。

```cpp
int gpu_device_index = 0; // GPU 序号
CUDA_CHECK(cudaSetDevice(gpu_device_index));
cudaStream_t strm1, strm2;
CUDA_CHECK(cudaStreamCreateWithFlags(&strm1, cudaStreamNonBlocking));
CUDA_CHECK(cudaStreamCreateWithFlags(&strm2, cudaStreamNonBlocking));
// 无法控制在各流上运行的核函数可以使用多少个 SM
code_that_launches_kernels_on_streams(strm1, strm2); // 这里封装掉了
```

,→这个函数加上核函数，就是你代码中的绝大部分

```cpp
// 未展示清理代码
```

自 CUDA 13.1 起，可以利用绿色上下文来控制某个给定核函数可访问的 SM 数量。下面的代码片段展示了这是多么容易做到。只需增加几行代码，且无需修改任何核函数，你就可以控制在这些不同流上启动的核函数所能使用的 SM 资源。

```cpp
int gpu_device_index = 0; // GPU 序号
CUDA_CHECK(cudaSetDevice(gpu_device_index));
/* ------------------ 创建绿色上下文所需的代码 -------------------
```

,→-------- */

```cpp
// 获取全部可用的 GPU SM 资源
cudaDevResource initial_GPU_SM_resources {};
CUDA_CHECK(cudaDeviceGetDevResource(gpu_device_index, &initial_GPU_SM_
```

,→resources, cudaDevResourceTypeSm));

```cpp
// 划分 SM 资源。本示例创建一个含 16 个 SM 的组，以及另一个含
```

,→8 个 SM 的组，假定你的 GPU 拥有 >= 24 个 SM

```cpp
cudaDevSmResource result[2] {{}, {}};
cudaDevSmResourceGroupParams group_params[2] = {
        {.smCount=16, .coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .
```

,→flags=0},

```cpp
{.smCount=8, .coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .
```

,→flags=0}};

```cpp
CUDA_CHECK(cudaDevSmResourceSplit(&result[0], 2, &initial_GPU_SM_resources,
```

,→nullptr, 0, &group_params[0]));

```cpp
// 为每种资源生成资源描述符
cudaDevResourceDesc_t resource_desc1 {};
cudaDevResourceDesc_t resource_desc2 {};
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc1, &result[0], 1));
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc2, &result[1], 1));
// 创建绿色上下文
cudaExecutionContext_t my_green_ctx1 {};
cudaExecutionContext_t my_green_ctx2 {};
CUDA_CHECK(cudaGreenCtxCreate(&my_green_ctx1, resource_desc1, gpu_device_
```

,→index, 0));

```cpp
CUDA_CHECK(cudaGreenCtxCreate(&my_green_ctx2, resource_desc2, gpu_device_
```

,→index, 0));

```cpp
/* ------------------ 修改后的代码 --------------------------- */
// 你只需换一个 CUDA API 来创建流
cudaStream_t strm1, strm2;
CUDA_CHECK(cudaExecutionCtxStreamCreate(&strm1, my_green_ctx1,
```

,→cudaStreamDefault, 0));

```cpp
CUDA_CHECK(cudaExecutionCtxStreamCreate(&strm2, my_green_ctx2,
```

,→cudaStreamDefault, 0));

```cpp
/* ------------------ 未改动的代码 --------------------------- */
// 无需修改此函数或你的核函数中的任何代码。
// 提醒：这个函数加上核函数被封装掉的部分，
```

,→占你代码的绝大部分

```cpp
// 现在，在流 strm1 上运行的核函数最多使用 16 个 SM，而在
```

,→strm2 上运行的核函数最多使用 8 个 SM。

```cpp
code_that_launches_kernels_on_streams(strm1, strm2);
// 未展示清理代码
```

各种执行上下文 API（其中一些已在上面的示例中展示过）接受显式的 cudaExecutionContext_t 句柄，因而会忽略调用线程当前的上下文。此前，不使用驱动 API 的 CUDA runtime 用户默认只会与通过 cudaSetDevice() 隐式设为线程当前上下文的主上下文交互。这种转向显式基于上下文的编程带来了更易理解的语义，并且相比此前依赖线程局部状态（TLS）的隐式基于上下文的编程还能带来额外的好处。接下来的几节将详细解释前面代码片段中展示的所有步骤。

4.7.3. 绿色上下文：设备资源与资源

描述符 绿色上下文的核心是一个与特定 GPU 设备关联的设备资源（cudaDevResource）。资源可以被组合并封装进一个描述符（cudaDevResourceDesc_t）。绿色上下文只能访问创建它时所使用的描述符中封装的那部分资源。

目前 cudaDevResource 数据结构定义为：

```cpp
struct {
     enum cudaDevResourceType type;
     union {
         struct cudaDevSmResource sm;
         struct cudaDevWorkqueueConfigResource wqConfig;
         struct cudaDevWorkqueueResource wq;
     };
 };
```

支持的合法资源类型为 cudaDevResourceTypeSm、cudaDevResourceTypeWorkqueueConfig 和 cudaDevResourceTypeWorkqueue，而 cudaDevResourceTypeInvalid 表示无效的资源类型。一个合法的设备资源可以关联：

- 特定的一组流式多处理器（SM）（资源类型 cudaDevResourceTypeSm），
- 特定的工作队列配置（资源类型 cudaDevResourceTypeWorkqueueConfig），或
- 一个预先存在的工作队列资源（资源类型 cudaDevResourceTypeWorkqueue）。

可以分别使用 cudaExecutionCtxGetDevResource 和 cudaStreamGetDevResource 这两个 API，查询给定的执行上下文或 CUDA 流是否关联了某种类型的 cudaDevResource 资源。执行上下文也可以关联不同类型的设备资源（例如 SM 和工作队列），而流只能关联 SM 类型的资源。默认情况下，每个 GPU 设备都具备全部三种设备资源类型：一个涵盖该 GPU 全部 SM 的 SM 类型资源，一个涵盖所有可用工作队列的工作队列配置资源，以及与之对应的工作队列资源。这些资源可以通过 cudaDeviceGetDevResource API 获取。


## 相关设备资源结构体概览

不同的资源类型结构体中包含的字段，要么由用户显式设置，要么由相关的 CUDA API 调用设置。建议对所有设备资源结构体进行零初始化。

- SM 类型的设备资源（cudaDevSmResource）包含以下相关字段：
- unsigned int smCount：此资源中可用的 SM 数量
- unsigned int minSmPartitionSize：划分此资源所需的最小 SM 数量
- unsigned int smCoscheduledAlignment：保证在同一 GPU 处理集群上被共同调度的资源中的 SM 数量，这与线程块集群相关。当 flags 为零时，smCount 是该值的整数倍。
- unsigned int flags：支持的标志位为 0（默认）、cudaDevSmResourceGroupBackfill 和 cudaDevSmResourceGroupLocalityDomainId（参见 cudaDevSmResourceGroup 标志）。上述字段将通过对用于创建此 SM 类型资源的相应划分 API（cudaDevSmResourceSplitByCount 或 cudaDevSmResourceSplit）进行设置，或者由获取给定 GPU 设备 SM 资源的 cudaDeviceGetDevResource API 填充。用户绝不应当直接设置这些字段。更多细节参见下一节。

- 工作队列配置设备资源（cudaDevWorkqueueConfigResource）包含以下相关字段：
- int device：工作队列资源所在的设备
- unsigned int wqConcurrencyLimit：预期可避免虚假依赖的流排序工作负载数量
- enum cudaDevWorkqueueConfigScope sharingScope：工作队列资源的共享范围。支持的取值为：cudaDevWorkqueueConfigScopeDeviceCtx（默认）和 cudaDevWorkqueueConfigScopeGreenCtxBalanced。使用默认选项时，所有工作队列资源在所有上下文之间共享；而使用 balanced 选项时，驱动程序会尽可能在各个绿色上下文之间使用互不重叠的工作队列资源，并以用户指定的 wqConcurrencyLimit 作为提示。这些字段需要由用户设置。没有类似于划分 API 的 CUDA API 能够生成工作队列配置资源，唯一的例外是由 cudaDeviceGetDevResource API 填充的工作队列配置资源。该 API 可以获取给定 GPU 设备的工作队列配置资源。
- 最后，一个预先存在的工作队列资源（cudaDevResourceTypeWorkqueue）没有任何可由用户设置的字段。与其他资源类型一样，cudaDevGetDevResource 可以获取给定 GPU 设备预先存在的工作队列资源。


### 4.7.4 绿色上下文创建示例

绿色上下文的创建主要包含四个步骤：

- 第 1 步：从一组初始资源开始，例如获取 GPU 的可用资源
- 第 2 步：把 SM 资源划分到一个或多个分区（使用可用的划分 API 之一）。
- 第 3 步：创建一个资源描述符，按需组合不同的资源
- 第 4 步：根据描述符创建绿色上下文，为其划分资源

在绿色上下文创建之后，你可以创建属于该绿色上下文的 CUDA 流。此后在此类流上启动的 GPU 工作（例如通过 <<< >>> 启动的核函数）只能访问该绿色上下文已划分的资源。只要用户向库传入一个属于绿色上下文的流，库也很容易利用绿色上下文。更多细节参见「绿色上下文 - 启动工作」。


#### 4.7.4.1 第 1 步：获取可用的 GPU 资源

绿色上下文创建的第一步是获取可用的设备资源并填充 cudaDevResource 结构体。目前有三种可能的起点：设备、执行上下文或 CUDA 流。相关的 CUDA runtime API 函数签名如下：

- 对于设备：cudaError_t cudaDeviceGetDevResource(int device, cudaDevResource* resource, cudaDevResourceType type)
- 对于执行上下文：cudaError_t cudaExecutionCtxGetDevResource(cudaExecutionContext_t ctx, cudaDevResource* resource, cudaDevResourceType type)
- 对于流：cudaError_t cudaStreamGetDevResource(cudaStream_t hStream, cudaDevResource* resource, cudaDevResourceType type)

所有合法的 cudaDevResourceType 类型对这些 API 都是允许的，唯一的例外是 cudaStreamGetDevResource，它只支持 SM 类型的资源。通常起点会是一个 GPU 设备。下面的代码片段展示了如何获取给定 GPU 设备可用的 SM 资源。在 cudaDeviceGetDevResource 调用成功之后，用户可以查看此资源中可用的 SM 数量。

```cpp
int current_device = 0; // 假定设备序号为 0
CUDA_CHECK(cudaSetDevice(current_device));
cudaDevResource initial_SM_resources = {};
CUDA_CHECK(cudaDeviceGetDevResource(current_device /* GPU 设备 */,
                                   &initial_SM_resources /* 设备资源
```

,→待填充 */,

```cpp
                                   cudaDevResourceTypeSm /* 资源类型*/));
std::cout << "Initial SM resources: " << initial_SM_resources.sm.smCount << "
```

,→SMs" << std::endl; // 可用的 SM 数量

```cpp
// 与划分相关的特殊字段（参见下面的第 3 步）
std::cout << "Min. SM partition size: " << initial_SM_resources.sm.
```

,→minSmPartitionSize << " SMs" << std::endl;

```cpp
std::cout << "SM co-scheduled alignment: " << initial_SM_resources.sm.
```

,→smCoscheduledAlignment << " SMs" << std::endl; 还可以获取可用的工作队列配置资源，如下面的代码片段所示。

```cpp
int current_device = 0; // 假定设备序号为 0
CUDA_CHECK(cudaSetDevice(current_device));
cudaDevResource initial_WQ_config_resources = {};
CUDA_CHECK(cudaDeviceGetDevResource(current_device /* GPU 设备 */,
                                   &initial_WQ_config_resources /* 设备
```

,→资源待填充 */,

```cpp
cudaDevResourceTypeWorkqueueConfig /*
```

,→资源类型*/));

```cpp
std::cout << "Initial WQ config. resources: " << std::endl;
std::cout << " - WQ concurrency limit: " << initial_WQ_config_resources.
```

,→wqConfig.wqConcurrencyLimit << std::endl;

```cpp
std::cout << " - WQ sharing scope: " << initial_WQ_config_resources.wqConfig.
```

,→sharingScope << std::endl; 在 cudaDeviceGetDevResource 调用成功之后，用户可以查看该资源的 wqConcurrencyLimit。当起点为 GPU 设备时，wqConcurrencyLimit 将与 CUDA_DEVICE_MAX_CONNECTIONS 环境变量的值或其默认值一致。


#### 4.7.4.2 第 2 步：划分 SM 资源

绿色上下文创建的第二步是把可用的 cudaDevResource SM 资源静态划分为一个或多个分区，可能会有一些 SM 剩余在余下的分区中。这种划分可使用 cudaDevSmResourceSplitByCount() 或 cudaDevSmResourceSplit() API 完成。cudaDevSmResourceSplitByCount() API 只能创建一个或多个同构分区以及一个可能的剩余分区，而 cudaDevSmResourceSplit() API 还可以创建异构分区以及可能的剩余分区。后续的 sec4.7. 绿色上下文 307

小节将详细描述这两个 API 的功能。这两个 API 仅适用于 SM 类型的设备资源。


## cudaDevSmResourceSplitByCount API

cudaDevSmResourceSplitByCount runtime API 的签名如下：

```cpp
cudaError_t cudaDevSmResourceSplitByCount(cudaDevResource* result, unsigned
int* nbGroups, const cudaDevResource* input, cudaDevResource* remaining, unsigned int useFlags, unsigned int minCount)
```

如图 46 所示，用户请求把输入的 SM 类型设备资源划分为 *nbGroups 个同构组，每组含 minCount 个 SM。然而，最终结果将包含可能已更新的 *nbGroups 个同构组，每组含 N 个 SM。可能已更新的 *nbGroups 将小于或等于最初请求的组数，而 N 将大于或等于 minCount。这些调整可能源于某些粒度和对齐要求，而这些要求与具体架构相关。

![Figure 46](figures/fig-46.png)

**图 46：** 使用 cudaDevSmResourceSplitByCount API 划分 SM 资源 表 33 列出了当前所有受支持的计算能力在默认 useFlags=0 情形下的最小 SM 分区大小和 SM 共同调度对齐值。用户也可以通过 cudaDevSmResource 的 minSmPartitionSize 和 smCoscheduledAlignment 字段获取这些值，如「第 1 步：获取可用的 GPU 资源」中所展示的。通过使用不同的 useFlags 值，可以放宽其中的一些要求。表 17 给出了若干相关示例，凸显了请求内容与最终结果之间的差异，并附带说明。该表聚焦于计算能力（CC 9.0），此时若 useFlags 为零，每个分区最少需要 8 个 SM，且 SM 数量必须是 8 的倍数。

**表 17：** 划分功能

|  |  |  | 实际结果（针对配备 132 个 SM 的 GH200） |  |  |
| --- | --- | --- | --- | --- | --- |
|  | minCount | useFlags | *nbGroups（每组 N 个 SM） | 剩余 SM | 原因 |
| 2 | 72 | 0 | 1 组 72 个 SM | 60 | 不能超过 132 个 SM |
| 6 | 11 | 0 | 6 组，每组 16 个 SM | 36 | 需为 8 的倍数 |
| 6 | 11 |  | 6 组，每组 12 个 SM | 60 | 放宽为 2 的倍数 |
| 2 | 1 | 0 | 2 组，每组 8 个 SM | 116 | 最少 8 个 SM 的要求 |

下面的代码片段请求把可用的 SM 资源划分为 5 组，每组 8 个 SM：

```cpp
cudaDevResource avail_resources = {};
// 未展示填充 avail_resources 的代码
unsigned int min_SM_count = 8;
unsigned int actual_split_groups = 5; // 可能会被更新
cudaDevResource actual_split_result[5] = {{}, {}, {}, {}, {}};
cudaDevResource remaining_partition = {};
CUDA_CHECK(cudaDevSmResourceSplitByCount(&actual_split_result[0],
                                         &actual_split_groups,
                                         &avail_resources,
                                         &remaining_partition,
                                         0 /*useFlags */,
                                         min_SM_count));
std::cout << "Split " << avail_resources.sm.smCount << " SMs into " << actual_
```

,→split_groups << " groups " \

```cpp
<< "with " << actual_split_result[0].sm.smCount << " each " \
<< "and a remaining group with " << remaining_partition.sm.smCount <
```

,→< " SMs" << std::endl; 请注意：

- 可以使用 result=nullptr 来查询将要创建的组数
- 如果不关心剩余分区中的 SM，可以把 remaining 设为 nullptr
- 剩余（遗留）分区与 result 中的同构组并不具有相同的功能或性能保证。
- 在默认情形下预期 useFlags 为 0，但也支持 cudaDevSmResourceSplitIgnoreSmCoscheduling 和 cudaDevSmResourceSplitMaxPotentialClusterSize 这两个取值
- 任何产生的 cudaDevResource 在事先创建资源描述符并据此创建绿色上下文（即下面的第 3 步和第 4 步）之前都无法重新划分

更多细节请参阅 cudaDevSmResourceSplitByCount runtime API 参考文档。

## cudaDevSmResourceSplit API

如前所述，单次 cudaDevSmResourceSplitByCount API 调用只能创建同构分区，即 SM 数量相同的分区，再加上剩余分区。对于异构工作负载来说这会带来限制，因为运行在不同绿色上下文上的工作对 SM 数量的要求各不相同。要通过按数量拆分的 API 实现异构分区，通常需要重复步骤 1-4（多次）来对已有资源重新分区。或者在某些情况下，可以在步骤 2 中创建若干同构分区，每个分区的 SM 数量等于所有异构分区的最大公约数（GCD），然后在步骤 3 中将所需数量的分区合并在一起。不过最后这种做法并不推荐，因为如果一开始就请求更大的尺寸，CUDA 驱动或许能够创建出更好的分区。cudaDevSmResourceSplit API 正是为了解决这些限制而设计的，它允许用户在一次调用中创建互不重叠的异构分区。cudaDevSmResourceSplit 运行时 API 的签名如下：

```cpp
cudaError_t cudaDevSmResourceSplit(cudaDevResource* result, unsigned int
nbGroups, const cudaDevResource* input, cudaDevResource* remainder, unsigned
```

```cpp
int flags, cudaDevSmResourceGroupParams* groupParams)
```

该 API 会依据 groupParams 数组中为每个组指定的要求，尝试将输入的 SM 类型资源划分为 nbGroups 个有效的设备资源（组），并放入 result 数组中。还可以选择创建一个剩余分区。在一次成功的拆分中，如图 47 所示，result 中的每个资源可以拥有不同的 SM 数量，但绝不会是零个 SM。

![Figure 47](figures/fig-47.png)

**图 47：** 使用 cudaDevSmResourceSplit API 拆分 SM 资源 请求异构拆分时，需要为 result 中的每个资源指定 SM 数量（相关 groupParams 条目的 smCount 字段）。该 SM 数量应始终为 2 的倍数。对于上图所示的场景，groupParams[0].smCount 将为 X，groupParams[1].smCount 为 Y，依此类推。然而，仅指定 SM 数量并不够，如果应用程序使用了线程块集群的话。由于一个集群的所有线程块都保证被协同调度，用户还需要指定某个资源组所支持的最大集群大小（如果有的话）。这可以通过相关 groupParams 条目的 coscheduledSmCount 字段来实现。对于计算能力 10.0 及以上（CC 10.0+）的 GPU，集群还可以具有一个首选维度，它是其默认集群维度的倍数。在受支持的系统上进行单次核函数启动时，会尽可能多地使用这个更大的首选集群维度（如果可以使用的话），否则就使用较小的默认集群维度。用户可以通过相关 groupParams 条目的 preferredCoscheduledSmCount 字段来表达这一首选集群维度提示。最后，有些情况下用户可能希望放宽 SM 数量要求，为某个组引入更多可用的 SM；用户可以将相关 groupParams 条目的 flags 字段设置为其非默认的标志值来表达这一回填选项。该 API 允许一个组指定一个局部性域。在 cudaDevSmResourceGroupParams.flags 字段中设置 cudaDevSmResourceGroupLocalityDomainId，并将 cudaDevSmResourceGroupParams.localityDomainId 设置为该资源的一个有效局部性域 ID，随后 cudaDevSmResourceSplit 就会从该局部性域中选取 SM。如果同时设置了 cudaDevSmResourceGroupBackfill，CUDA 可能会在用完目标局部性域之后，用来自该局部性域之外的 SM 来填充该组。关于整体编程模型，请参见「局部性域」一节。

为了提供更大的灵活性，cudaDevSmResourceSplit API 还提供了一种发现模式，用于事先无法确定一个或多个组的准确 SM 数量的场合。例如，用户可能希望创建一个尽可能多包含 SM 的设备资源，同时满足某些协同调度要求（例如允许大小为 4 的集群）。要启用这种发现模式，用户可以将相关 groupParams 条目的 smCount 字段（一个或多个）设置为零。在 cudaDevSmResourceSplit 调用成功之后，groupParams 的 smCount 字段将被填入一个有效的非零值；我们称之为实际的 smCount 值。如果 result 不为 null（即这不是一次试运行），那么 result 中对应的组也会将其 smCount 设置为相同的值。nbGroups 个 groupParams 条目的指定顺序很重要，因为它们是按从左（索引 0）到右（索引 nbGroups-1）的顺序求值的。表 18 给出了 cudaDevSmResourceSplit API 所支持参数的高层概览。

**表 18：** cudaDevSmResourceSplit 拆分 API 概览

|  |  |  |  |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| result |  | input | remainder | flags | smCount | coscheduledSmCount | preferredCoscheduledSmCount | flags |
| nullptr 表示探索性试运行；否则为非 null 指针 | 组数 | 要拆分为组的资源 | nullptr 表示不需要剩余组 | 0 | 0 表示发现模式，或其他有效的 smCount | 0（默认）或有效的 coscheduled SM 数量 | 0（默认）或有效的首选 coscheduled SM 数量（提示） | 0（默认）、cudaDevSmResourceGroupBackfill 或 cudaDevSmResourceGroupLocalityDomainId |

| 1) cudaDevSmResourceSplit API 的返回值取决于 result： |  |
| --- | --- |
| ▶result != nullptr：只有在拆分成功并且 |  |
|  | 创建出了满足指定要求的 nbGroups 个有效 cudaDevResource 组时，API 才会返回 cudaSuccess； |
|  | 否则将返回错误。由于不同类型的错误可能返回相同的错误码（例如 | 
|  | cudaErrorInvalidResourceConfiguration），建议使用 CUDA_LOG_FILE |
|  | 环境变量，以便在开发过程中获得信息更丰富的错误描述。 |
| ▶result == nullptr：即使某个组最终的 smCount |  |
|  | 为零，API 仍可能返回 cudaSuccess，而这种情况在 result 为非 null 指针时是会返回错误的。可以把这种模式 | 
|  | 看作一次试运行测试，在探索系统支持哪些配置时（尤其是在发现模式下）会很有用。 |
| 2) 在 result != nullptr 的调用成功时，所得的 result[i] 设备资源（i 属于 [0, |  |
|  | nbGroups)）的类型将为 cudaDevResourceTypeSm，并且具有一个 result[i].sm.smCount，它 | 
|  | 要么是用户指定的非零 groupParams[i].smCount 值，要么是发现的 |
|  | 值。在这两种情况下，result[i].sm.smCount 都将满足以下全部约束： |
| ▶是 2 的倍数；并且 |  |
| ▶处于 [2, input.sm.smCount] 区间内；并且 |  |
| ▶当未设置 cudaDevSmResourceGroupBackfill 时是 groupParams[i].coscheduledSmCount 的倍数；当设置了 backfill 时则大于或等于该值。 |  |
| 3) 为 coscheduledSmCount 和 preferredCoscheduledSmCount |  |
|  | 中的任意一个字段指定零，表示应使用这些字段的默认值；默认值可因 GPU 而异。 |
|  | 这两个默认值都等于通过 cudaDeviceGetDevResource API 为给定设备（而非任意 SM 资源）检索到的 SM 资源的 smCoscheduledAlignment。 |
|  | 要查看这些默认值，可以在相关 groupParams 条目初始设为 0 之后，于一次成功的 cudaDevSmResourceSplit 调用后检查其更新后的值；参见 | 
|  | 下文。 |
|  | intgpu_device_index=0; |
|  | cudaDevResourceinitial_GPU_SM_resources |
|  | CUDA_CHECK(cudaDeviceGetDevResource(gpu_device_index, |
|  | ,→SM_resources, |
|  | std::cout<< |

,→resources.sm.smCoscheduledAlignment << std::endl;

```cpp
int default_split_flags = 0;
cudaDevSmResourceGroupParams group_params_tmp = {.smCount=0, .
```

,→coscheduledSmCount=0, .preferredCoscheduledSmCount=0, .flags=0};

```cpp
CUDA_CHECK(cudaDevSmResourceSplit(nullptr, 1, &initial_GPU_SM_
```

,→resources, nullptr /*remainder*/, default_split_flags, &group_

,→params_tmp));

```cpp
std::cout << "coscheduledSmcount default value: " << group_params.
```

,→coscheduledSmCount << std::endl;

```cpp
std::cout << "preferredCoscheduledSmcount default value: " << group_
```

,→params.preferredCoscheduledSmCount << std::endl;

4) 剩余组（如果存在）对其 SM 数量或协同调度

要求没有任何约束。这需要由用户自行探索确定。在详细介绍各个 cudaDevSmResourceGroupParams 字段之前，表 19 展示了在若干示例用例中这些字段可能取什么值。假设 initial_GPU_SM_resources 设备资源已经像前面代码片段中那样填充完毕，并且就是将被拆分的资源。表中每一行都以此为出发点。为简便起见，表中只给出每个用例的 nbGroups 值和 groupParams 字段，可用于如下面这样的代码片段。

```cpp
int nbGroups = 2; // 按需更新
unsigned int default_split_flags = 0;
cudaDevResource remainder {}; // 按需更新
cudaDevResource result_use_case[2] = {{}, {}}; // 根据数量更新
```

,→计划中的组数进行更新。如果还打算使用 workqueue 资源，请增大数组大小

```cpp
cudaDevSmResourceGroupParams group_params_use_case[2] = {{.smCount = X, .
```

,→coscheduledSmCount=0, .preferredCoscheduledSmCount = 0, .flags = 0},

```cpp
{.smCount = Y, .
```

,→coscheduledSmCount=0, .preferredCoscheduledSmCount = 0, .flags = 0}}

```cpp
CUDA_CHECK(cudaDevSmResourceSplit(&result_use_case[0], nbGroups, &initial_GPU_
```

,→SM_resources, remainder, default_split_flags, &group_params_use_case[0]));

**表 19：** 拆分 API 使用用例

|  |  |  |  |  |  |  |  | i |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  | groupParams[i] 字段（i 按升序排列；见最后一列） |  |  |  |  |
| # | 目标/用例 | nbGroups / 剩余 |  |  |  |  | flags |  |
|  |  |  |  | smCount | coscheduledSmCount |  |  |  |
|  |  |  |  |  |  | preferredCoscheduledSmCount |  |  |
| 1 | 含 16 个 SM 的资源。不关心 | 1 | nullptr 16 |  | 0 | 0 | 0 | 0 |
|  | 剩余的 SM。可以使用 |  |  |  |  |  |  |  |
|  | 集群。 |  |  |  |  |  |  |  |
| 2a 一个含 16 个 SM 的资源，以及 |  | 1 | 非 | 16 | 2 | 2 | 0 | 0 |
|  |  |  | nullptr |  |  |  |  |  |
|  | 包含其余全部资源的资源。将不 |  |  |  |  |  |  |  |
|  |  | (2a) |  |  |  |  |  |  |
|  | 使用集群。 |  |  |  |  |  |  |  |
|  | （注意：这里给出两种选项：在 |  |  |  |  |  |  |  |
| 2b |  | 2 | nullptr 16 |  | 2 | 2 | 0 | 0 |
|  | 选项 (2a) 中，第 2 个资源是 |  |  |  |  |  |  |  |
|  | 剩余资源；而在选项 (2b) 中，它是 |  |  |  |  |  |  |  |
|  |  | (2b) |  |  |  |  |  |  |
|  |  |  |  |  |  |  |  | 1 |
|  |  |  |  | 0 | 2 | 2 | cudaDevSmResourceGroupBackfill |  |
|  | result_use_case[1]。） |  |  |  |  |  |  |  |
|  |  | 2 nullptr 28 |  |  | 4 | 4 | 0 | 0 |
| 3 两个分别含 28 和 32 |  |  |  |  |  |  |  |  |
|  | 个 SM 的资源。将使用大小为 4 的集群。 |  |  |  |  |  |  |  |
|  |  |  |  | 32 | 4 | 4 | 0 | 1 |
| 4 | 一个包含尽可能多 SM 的资源 | 1 | 非 |  |  |  |  |  |
|  |  |  |  | 0 | 8 | 8 | 0 | 0 |
|  |  |  | nullptr |  |  |  |  |  |
|  | ，它可以运行大小为 8 的集群，另有一个剩余资源。 |  |  |  |  |  |  |  |
|  |  | 2 nullptr 8 |  |  | 2 | 2 | 0 | 0 |
| 5 一个包含尽可能多 SM 的资源 |  |  |  |  |  |  |  |  |
|  | ，它可以运行大小为 4 的集群，另有一个含 8 个 SM 的资源。 |  |  |  |  |  |  |  |
|  |  |  |  | 0 | 4 | 4 | 0 | 1 |
|  | （注意：顺序很重要！改变 |  |  |  |  |  |  |  |
|  | groupParams 数组中条目的顺序 |  |  |  |  |  |  |  |
|  | 可能意味着 8-SM 组没有剩余的 SM |  |  |  |  |  |  |  |
|  | 可用） |  |  |  |  |  |  |  |
| 关于各个 cudaDevSmResourceGroupParams 结构体字段的详细信息 |  |  |  |  |  |  |  |  |
| smCount： |  |  |  |  |  |  |  |  |
| ▶控制 result 中对应组的 SM 数量。 |  |  |  |  |  |  |  |  |

- 取值：0（发现模式）或有效的非零值（非发现模式）

- 有效非零 smCount 值的要求：（是 2 的倍数）且处于 [2, input->sm. smCount] 区间内，且（(flags == 0) ? 是实际 coscheduledSmCount 的倍数 : 大于或等于 coscheduledSmCount）
- 使用场景：当 SM 数量未知或不固定时，使用发现模式来探索可能的取值；使用非发现模式来请求特定的 SM 数量。
- 注意：在发现模式下，拆分调用成功且 result 为非 null 指针后，实际的 SM 数量将满足有效非零值的要求

coscheduledSmCount:

- 控制被编组在一起（“协同调度”）的 SM 数量，以便在计算能力 9.0+ 上启动不同的集群。因此它会影响所得组中的 SM 数量以及它们所能支持的集群大小。
- 取值：0（当前架构的默认值）或有效的非零值
- 有效非零值的要求：（是 2 的倍数）且不超过最大限制
- 使用场景：为集群使用默认值或手动选定的值，同时注意给定架构上可移植的最大集群大小。如果你的代码不使用集群，可以使用最小受支持值 2 或默认值。
- 注意：使用默认值时，拆分调用成功后的实际 coscheduledSmCount 同样将满足有效非零值的要求。如果 flags 不为零，所得的 smCount 将 >= coscheduledSmCount。可以把 coscheduledSmCount 理解为向有效的所得组提供某种有保证的底层“结构”（即在最坏情况下，该组至少能够运行一个大小为 coscheduledSmCount 的集群）。这类结构保证并不适用于剩余组；在那里需要由用户自行探索可以启动哪些集群大小。

preferredCoscheduledSmCount:

- 起到向驱动提示的作用：在可能的情况下，尝试将大小为实际 coscheduledSmCount 的组合并为更大的、大小为 preferredCoscheduledSmCount 的组。这样做可以让代码利用计算能力 10.0 及以上（CC 10.0+）设备上提供的首选集群维度特性。请参见 cudaLaunchAttributeValue::preferredClusterDim。
- 取值：0（当前架构的默认值）或有效的非零值
- 有效非零值的要求：（是实际 coscheduledSmCount 的倍数）
- 使用场景：如果你使用首选集群，且设备计算能力为 10.0（Blackwell）或更高，请使用大于 2 的手动选定值。如果你不使用集群，请选择与 coscheduledSmCount 相同的值：要么选取最小受支持值 2，要么两者都使用 0
- 注意：使用默认值时，拆分调用成功后的实际 preferredCoscheduledSmCount 同样将满足有效非零值的要求。

flags:

- 控制某个组所得的 SM 数量是实际协同调度 SM 数量的倍数（默认），还是允许向该组回填 SM（backfill）。在回填的情况下，所得的 SM 数量（result[i].sm.smCount）将大于或等于指定的 groupParams[i].smCount。
- 取值：0（默认）或 cudaDevSmResourceGroupBackfill
- 使用场景：使用零值（默认），这样所得组就能有保证地灵活支持多个大小为 coScheduledSmCount 的集群。如果你希望在组中获取尽可能多的 SM，但其中某些 SM（被回填的那些）不提供任何协同调度保证，则可使用回填选项。

- 注意：使用 backfill 标志创建的组仍然可以支持集群（例如，它有保证至少支持一个 coscheduledSmCount 大小）。


#### 4.7.4.3 步骤 2（续）：添加 workqueue 资源

如果你还想指定一个 workqueue 资源，则必须显式地完成此操作。下面的示例展示了如何为特定设备创建一个 workqueue 配置资源，其共享作用域为均衡（balanced），并发限制为 4。

```cpp
cudaDevResource split_result[2] = {{}, {}};
// 用于填充 split_result[0] 的代码未给出；使用 split API 时 nbGroups=1
// 最后一个资源将是 workqueue 资源。
split_result[1].type = cudaDevResourceTypeWorkqueueConfig;
split_result[1].wqConfig.device = 0; // 假定设备序号为 0
split_result[1].wqConfig.sharingScope =
```

,→cudaDevWorkqueueConfigScopeGreenCtxBalanced;

```cpp
split_result[1].wqConfig.wqConcurrencyLimit = 4;
```

workqueue 的并发限制为 4，是向驱动提示用户预期最多有 4 个并发的流序工作负载。驱动会在可能的情况下尽量遵循这一提示来分配 work queue。


#### 4.7.4.4 步骤 3：创建资源描述符

在资源完成拆分之后，下一步是使用 cudaDevResourceGenerateDesc API，为预计可供绿色上下文使用的全部资源生成资源描述符。相应的 CUDA Runtime API 函数签名如下：

```cpp
cudaError_t cudaDevResourceGenerateDesc(cudaDevResourceDesc_t *phDesc, cudaDevResource *resources, unsigned int nbResources)
```

可以将多个 cudaDevResource 资源组合在一起。例如，下面的代码片段展示了如何生成一个封装三组资源的资源描述符。你只需确保这些资源在 resources 数组中是连续分配的。

```cpp
cudaDevResource actual_split_result[5] = {};
// 用于填充 actual_split_result 的代码未给出
// 生成资源描述符以封装 3 个资源：actual_split_result[2]
```

,→至 [4]

```cpp
cudaDevResourceDesc_t resource_desc;
CUDA_CHECK(cudaDevResourceGenerateDesc(&resource_desc, &actual_split_
```

,→result[2], 3)); 也支持组合不同类型的资源。例如，可以生成同时包含 SM 资源和 workqueue 资源的描述符。要使 cudaDevResourceGenerateDesc 调用成功，需要满足以下条件：

- 所有 nbResources 个资源都应属于同一台 GPU 设备。
- 如果组合了多个 SM 类型资源，它们应当来自同一次 split API 调用，并具有相同的 coscheduledSmCount 值（如果不属于剩余组）
- 只能存在一个 workqueue 配置资源或 workqueue 类型资源。


#### 4.7.4.5 步骤 4：创建绿色上下文

最后一步是使用 cudaGreenCtxCreate API 从资源描述符创建绿色上下文。该绿色上下文只能访问其创建时所指定的资源描述符中封装的资源（例如 SM、work queue）。这些资源将在此步骤中被配置。相应的 CUDA Runtime API 函数签名如下：

```cpp
cudaError_t cudaGreenCtxCreate(cudaExecutionContext_t *phCtx, cudaDevResourceDesc_t desc, int device, unsigned int flags)
```

flags 参数应设置为 0。此外，建议在创建绿色上下文之前，通过 cudaInitDevice API 或 cudaSetDevice API 显式初始化设备的主上下文，后者还会将主上下文设为调用线程的当前上下文。这样可以确保在创建绿色上下文期间不会产生额外的主上下文初始化开销。参见下面的代码片段。

```cpp
int current_device = 0; // 假定为单 GPU
CUDA_CHECK(cudaSetDevice(current_device)); // 或者使用 cudaInitDevice
cudaDevResourceDesc_t resource_desc {};
// 生成 resource_desc 的代码未给出
// 在 ID 为 current_device 的 GPU 上创建 green_ctx，使其可访问资源
```

,→来自 resource_desc

```cpp
cudaExecutionContext_t green_ctx {};
CUDA_CHECK(cudaGreenCtxCreate(&green_ctx, resource_desc, current_device, 0));
```

绿色上下文创建成功之后，用户可以针对每种资源类型在该执行上下文上调用 cudaExecutionCtxGetDevResource 来验证其资源。


## 创建多个绿色上下文

一个应用程序可以拥有多个绿色上下文，此时上面某些步骤需要重复执行。对于大多数使用场景，这些绿色上下文各自拥有一组互不重叠的独立已配置 SM。例如，对于五个同构 cudaDevResource 组（actual_split_result 数组）的情况，一个绿色上下文的描述符可以封装 actual_split_result[2] 到 [4] 资源，而另一个绿色上下文的描述符则可以封装 actual_split_result[0] 到 [1]。在这种情况下，某个特定的 SM 只会为应用程序的两个绿色上下文中的一个配置。但 SM 超额使用也是可能的，并且在某些情况下可以采用。例如，让第二个绿色上下文的描述符封装 actual_split_result[0] 到 [2] 也可能是可以接受的。在这种情况下，actual_split_resource[2] 这一 cudaDevResource 的所有 SM 都会被超额使用，即同时为两个绿色上下文配置，而 actual_split_resource[0] 到 [1] 与 actual_split_resource[3] 到 [4] 资源则可能只被两个绿色上下文中的一个使用。SM 超额使用应当逐案审慎使用。


### 4.7.5 绿色上下文 - 启动工作

要启动一个以先前步骤创建的绿色上下文为目标的核函数，首先需要用 cudaExecutionCtxStreamCreate API 为该绿色上下文创建一条流。使用 <<< >>> 或 cudaLaunchKernel API 在该流上启动核函数，可确保该核函数只能使用通过其执行上下文提供给该流的资源（SM、work queue）。例如：

```cpp
// 为先前创建的 green_ctx 绿色上下文创建 green_ctx_stream CUDA 流
```

,→上下文

```cpp
cudaStream_t green_ctx_stream;
int priority = 0;
CUDA_CHECK(cudaExecutionCtxStreamCreate(&green_ctx_stream,
                                        green_ctx,
                                        cudaStreamDefault,
                                        priority));
// 核函数 my_kernel 将只使用 green_ctx_stream 的执行上下文可用的资源（SM、work queue，如
```

,→适用）

```cpp
my_kernel<<<grid_dim, block_dim, 0, green_ctx_stream>>>();
CUDA_CHECK(cudaGetLastError());
```

由于 green_ctx 是一个绿色上下文，上面流创建 API 中传入的默认流创建标志等价于 cudaStreamNonBlocking。


## CUDA graphs

对于作为 CUDA graph 的一部分启动的核函数（参见 CUDA Graphs），还存在一些细微之处。与核函数不同，CUDA graph 启动所在的 CUDA 流并不决定所使用的 SM 资源，因为该流仅用于依赖关系跟踪。核函数节点（以及其他适用的节点类型）执行时所在的执行上下文是在创建节点时设定的。如果 CUDA graph 将通过流捕获创建，那么参与捕获的流的执行上下文将决定相关 graph 节点的执行上下文。如果 graph 将通过 graph API 创建，那么用户应当为每个相关节点显式设置执行上下文。例如，要添加一个核函数节点，用户应使用多态的 cudaGraphAddNode API，传入 cudaGraphNodeTypeKernel 类型，并在 .kernel 下的 cudaKernelNodeParamsV2 结构体的 .ctx 字段中显式指定执行上下文。cudaGraphAddKernelNode 不允许用户指定执行上下文，因此应当避免使用。请注意，同一个 graph 中的不同节点可能属于不同的执行上下文。为了验证，可以使用 Nsight Systems 的节点跟踪模式（--cuda-graph-trace node）来观察特定 graph 节点将在哪些绿色上下文上执行。请注意，在默认的 graph 跟踪模式下，整个 graph 会出现在其启动所在流的绿色上下文之下，但正如先前所解释的，这并不提供关于各个 graph 节点执行上下文的任何信息。若要以编程方式验证，可以使用 CUDA 驱动 API cuGraphKernelNodeGetParams(graph_node, &node_params)，并将 node_params.ctx 上下文句柄字段与该 graph 节点预期的上下文句柄进行比较。由于 CUgraphNode 与 cudaGraphNode_t 可以互换使用，因此使用驱动 API 是可行的，但用户需要包含相应的 cuda.h 头文件并直接与驱动链接（-lcuda）。


## 线程块集群

带线程块集群的核函数（参见第 1.2.2.1.1 节）也可以像其他任何核函数一样在绿色上下文流上启动，从而使用该绿色上下文已配置的资源。第 4.7.4.2 节说明了在拆分设备资源时如何指定需要协同调度的 SM 数量，以便支持集群。但与任何使用集群的核函数一样，用户应使用相应的占用率 API 来确定核函数的最大潜在集群大小（通过 cudaOccupancyMaxPotentialClusterSize），以及在需要时确定活跃集群的最大数量（cudaOccupancyMaxActiveClusters）。如果用户将绿色上下文流指定为相应 cudaLaunchConfig 的 stream 字段，那么这些占用率 API 就会考虑为该绿色上下文配置的 SM 资源。这种使用场景对于以下库尤其相关：

这些库可能由用户传入一个绿色上下文 CUDA 流，以及绿色上下文是从剩余设备资源创建的情况。下面的代码片段展示了如何使用这些 API。

```cpp
// 假定 cudaStream_t gc_stream 已经创建，并且存在一个 __global__
```

,→void cluster_kernel 函数。

```cpp
// 如果可能，取消下面的注释以支持非可移植的集群大小
// CUDA_CHECK(cudaFuncSetAttribute(cluster_kernel,
```

,→cudaFuncAttributeNonPortableClusterSizeAllowed, 1))

```cpp
cudaLaunchConfig_t config = {0};
config.gridDim = grid_dim; // 必须是集群维度的倍数。
config.blockDim = block_dim;
config.dynamicSmemBytes = expected_dynamic_shared_mem;
cudaLaunchAttribute attribute[1];
attribute[0].id = cudaLaunchAttributeClusterDimension;
attribute[0].val.clusterDim.x = 1;
attribute[0].val.clusterDim.y = 1;
attribute[0].val.clusterDim.z = 1;
config.attrs = attribute;
config.numAttrs = 1;
config.stream=gc_stream; // 需要传入将用于
```

,→该核函数的 CUDA 流

```cpp
int max_potential_cluster_size = 0;
// 下一次调用将忽略启动配置中的集群维度
CUDA_CHECK(cudaOccupancyMaxPotentialClusterSize(&max_potential_cluster_size,
```

,→cluster_kernel, &config));

```cpp
std::cout << "max potential cluster size is " << max_potential_cluster_size <
```

,→< " for CUDA stream gc_stream" << std::endl;

```cpp
// 可以选择用 max_potential_cluster_size
```

,→更新启动配置中的 clusterDim。

```cpp
// 这样处理后，对同一核函数和启动配置调用 cudaLaunchKernelEx 将成功
```

,→返回。

```cpp
int num_clusters= 0;
CUDA_CHECK(cudaOccupancyMaxActiveClusters(&num_clusters, cluster_kernel, &
```

,→config));

```cpp
std::cout << "Potential max. active clusters count is " << num_clusters <<
```

,→std::endl;


## 验证绿色上下文的使用

除了通过实测观察绿色上下文配置对受影响核函数执行时间的影响之外，用户还可以利用 Nsight Systems 或 Nsight Compute 这两款 CUDA 开发工具，在一定程度上验证绿色上下文的使用是否正确。例如，在属于不同绿色上下文的 CUDA 流上启动的核函数，会出现在 Nsight Systems 报告的 CUDA HW 时间线部分下不同的 Green Context 行中。Nsight Compute 在其 Session 页面中提供了 Green Context Resources 概览，并在 Details 部分的 Launch Statistics 中给出了更新后的 # SMs。前者提供了已配置资源的可视化位掩码。

已配置的资源。如果应用程序使用了不同的绿色上下文，这一点尤其有用，因为用户可以确认各 GC 之间预期的重叠情况（没有重叠，或者在 SM 被超额使用时存在预期的非零重叠）。图 48 描绘了两个绿色上下文分别配置 112 和 16 个 SM、且两者之间没有 SM 重叠的示例中的这些资源。所提供的视图可以帮助用户验证每个绿色上下文所配置的 SM 资源数量。它还可以帮助确认没有 SM 被超额使用，因为两个绿色上下文中都没有任何方框被标记为绿色（即为该 GC 配置）。

![Figure 48](figures/fig-48.png)

**图 48：** Nsight Compute 中的绿色上下文资源部分 Launch Statistics 部分还会明确列出为该绿色上下文配置的 SM 数量，因此这些 SM 可供该核函数使用。请注意，这些是给定核函数在执行期间可以访问的 SM，而不是该核函数实际运行的 SM 数量。前面所示的资源概览同样如此。核函数实际使用的 SM 数量取决于多种因素，包括核函数自身（启动几何形状等）、GPU 上同时运行的其他工作等。


### 4.7.6 其他执行上下文 API

本节介绍一些额外的绿色上下文 API。完整列表请参见相应的 CUDA Runtime API 一节。若要使用 CUDA 事件进行同步，可以使用 cudaError_t cudaExecutionCtxRecordEvent(cudaExecutionContext_t ctx, cudaEvent_t event) 和 cudaError_t cudaExecutionCtxWaitEvent(cudaExecutionCtxWaitEvent(cudaExecutionContext_t ctx, cudaEvent_t event) API。cudaExecutionCtxRecordEvent 记录一个 CUDA 事件，捕获调用时指定执行上下文的全部工作/活动；而 cudaExecutionCtxWaitEvent 使提交到该执行上下文的全部后续工作都等待指定事件中捕获的工作完成。如果执行上下文包含多条 CUDA 流，使用 cudaExecutionCtxRecordEvent 比使用 cudaEventRecord 更为方便。若不使用该执行上下文 API 而要达到等价行为，则需要在执行上下文中的每条流上分别通过 cudaEventRecord 记录一个独立的 CUDA 事件，然后让依赖型工作分别等待所有这些事件。类似地，如果需要让执行上下文中的所有流都等待某个事件完成，使用 cudaExecutionCtxWaitEvent 比使用 cudaStreamWaitEvent 更为方便；替代做法是对该执行上下文中的每条流分别调用 cudaStreamWaitEvent。对于 CPU 侧的阻塞同步，可以使用 cudaError_t cudaExecutionCtxSynchronize(cudaExecutionContext_t ctx)。该调用会阻塞，直到指定执行上下文完成其全部工作。如果指定的执行上下文并非通过 cudaGreenCtxCreate 创建，而是通过 cudaDeviceGetExecutionCtx 获得，即它是该设备的主上下文，那么调用该函数还会同步在同一设备上创建的所有绿色上下文。要获取给定执行上下文所关联的设备，可以使用 cudaExecutionCtxGetDevice。要获取给定执行上下文的唯一标识符，可以使用 cudaExecutionCtxGetId。最后，显式创建的执行上下文可以通过 cudaError_t cudaExecutionCtxDestroy(cudaExecutionContext_t ctx) API 销毁。


### 4.7.7 绿色上下文示例

本节说明绿色上下文如何让关键工作更早开始并完成。与第 4.7.1 节所用的场景类似，应用程序有两个核函数，将运行在两条不同的非阻塞 CUDA 流上。从 CPU 侧看，时间线如下。首先在 CUDA 流 strm1 上启动一个长时间运行的核函数（delay_kernel_us），它在整块 GPU 上需要多个波次才能完成。随后经过一段短暂的等待时间（小于该核函数的执行时长），在流 strm2 上启动一个较短但关键的核函数（critical_kernel）。程序会测量两个核函数的 GPU 执行时长以及从 CPU 启动到完成的时间。长时间运行的核函数用一个延迟核函数来代替：其中每个线程块运行固定的微秒数，且线程块数量超过 GPU 可用的 SM 数量。起初并不使用绿色上下文，但关键核函数被启动在一条优先级高于长时间运行核函数的 CUDA 流上。由于该流具有高优先级，关键核函数可以在长时间运行核函数的某些线程块完成后立即开始执行。然而，它仍然需要等待一些可能运行很久的线程块完成，这会推迟其执行开始的时间。图 49 给出了 Nsight Systems 报告中的这一场景。长时间运行的核函数启动在流 13 上，而较短但关键的核函数启动在流 14 上，后者的流优先级更高。如图中高亮所示，关键核函数需要等待 0.9ms（在此情形下）才能开始执行。如果两条流的优先级相同，关键核函数将晚得多才能执行。

![Figure 49](figures/fig-49.png)

**图 49：** 不使用绿色上下文的 Nsight Systems 时间线 为了利用绿色上下文特性，这里创建了两个绿色上下文，每个都配置了一组互不重叠的不同 SM。对于一台拥有 132 个 SM 的 H100，此处出于说明目的所选的 SM 划分是：为关键核函数分配 16 个 SM（Green Context 3），为长时间运行的核函数分配 112 个 SM（Green Context 2）。如图 50 所示，关键核函数现在几乎可以立即开始执行，因为存在只有 Green Context 3 才能使用的 SM。短核函数的执行时长相比其独立运行时的时长可能有所增加，因为现在它可使用的 SM 数量受到限制。长时间运行的核函数情况亦然：它无法再使用 GPU 上的全部 SM，而是受其绿色上下文所配置资源的约束。然而，关键结果是关键核函数的工作现在可以比之前早得多地开始并完成。当然，前提是没有其他限制条件，因为正如

前面提到的，并行执行是无法保证的。

![Figure 50](figures/fig-50.png)

**图 50：** 使用绿色上下文的 Nsight Systems 时间线 在所有情况下，确切的 SM 划分都应当在经过实验之后逐案决定。

## 4.8 局部性域

局部性域（locality domain）是 GPU 中包含流式多处理器（SM）与设备内存的一部分。应用程序可以在某个局部性域中分配设备内存，并用同一局部性域中的 SM 资源创建绿色上下文。将计算就近放在其所访问的内存旁，可以在拥有多个局部性域的设备上提升性能。计算局部化 API 见「局部化计算资源」，内存局部化见「分配局部化设备内存」。CUDA 通过从零开始的局部性域 ID 来标识设备的局部性域。局部性域 ID 只有与其设备 ID 一起才有意义。对 SM 资源与内存进行局部化时使用相同的 ID，从而允许应用程序为二者请求匹配的放置位置。


### 4.8.1 发现局部性域

使用 cudaDeviceGetAttribute 以及下列 cudaDeviceAttr 值：

- cudaDevAttrLocalityDomainCount 返回设备上的局部性域数量。有效的局部性域 ID 位于区间 [0, cudaDevAttrLocalityDomainCount - 1]。
- cudaDevAttrLocalityDomainMultiprocessorCount 返回每个局部性域中保证可用的稳定 SM 数量。这是设备上每个局部性域保证包含的 SM 数量。

应用程序应查询这些属性，而不是假定某种特定拓扑。设备上可用的局部性域数量受系统配置影响。同一设备类型在不同场景下可能呈现不同数量的局部性域（第 4.8.5.3 节）。所有设备——包括只有一个可用局部性域的设备——都可以使用局部性域 API。在仅有一个局部性域的设备上，这些 API 与以整块设备为目标等效。使用设备属性以编程方式查询设备的局部性域属性：

```cpp
int localityDomainCount = 0;
int smsPerLocalityDomain = 0;
cudaDeviceGetAttribute(&localityDomainCount, cudaDevAttrLocalityDomainCount,
```

,→device);

```cpp
cudaDeviceGetAttribute(&smsPerLocalityDomain,
```

,→cudaDevAttrLocalityDomainMultiprocessorCount, device);


### 4.8.2 局部化计算资源

要将 SM 资源局部化到特定局部性域，请使用 CUDA 绿色上下文 API。SM 的放置通过第 4.7 节所述的绿色上下文资源 API 来表达。构造局部化 SM 分区的主要步骤为：

1. 使用 cudaDeviceGetDevResource 获取设备的 cudaDevResourceTypeSm 资源。

2. 使用 cudaDevSmResourceGroupParams 描述一个局部化 SM 组（详见下文）。

3. 将组参数传给 cudaDevSmResourceSplit。

4. 使用 cudaDevResourceGenerateDesc 生成资源描述符，用 cudaGreenCtxCreate 创建绿色上下文，

最后通过 cudaExecutionCtxStreamCreate 创建流。

5. 在该流上启动核函数。典型的绿色上下文创建见第 4.7.2 节。为局部化 SM 资源所需的补充内容如下所示：要描述一个局部化 SM 组，在 flags 中设置 cudaDevSmResourceGroupLocalityDomainId，并在 localityDomainId 中设置 ID。有效 ID 介于 0 与 cudaDevAttrLocalityDomainCount - 1 之间。

```cpp
cudaDevResource smResource;
cudaDeviceGetDevResource(device, &smResource, cudaDevResourceTypeSm);
{
    cudaDevSmResourceGroupParams params = {};
    // params 中的所有字段都必须零初始化
    params.flags = cudaDevSmResourceGroupLocalityDomainId;
    params.localityDomainId = localityDomainId;
    cudaDevResource result;
    cudaDevSmResourceSplit(&result, 1, &smResource, nullptr, 0, &params);
}
```


#### 4.8.2.1 发现模式

当事先不知道满足一组约束的 SM 数量时，请使用 cudaDevSmResourceSplit 的发现模式。通过将 smCount 设为零来启用发现模式。API 会把发现到的数量写入 params.smCount。对 result 传入 nullptr 会执行一次试运行，只发现数量而不创建设备资源：

```cpp
cudaDevSmResourceGroupParams params {};
params.flags = cudaDevSmResourceGroupLocalityDomainId;
params.localityDomainId = localityDomainId;
```

```cpp
params.smCount = 0;
cudaDevSmResourceSplit(nullptr, 1, &smResource, nullptr, 0, &params);
unsigned int availableSms = params.smCount;
```

如果 result 非空，同一次调用既会发现数量，也会返回包含相应数量 SM 的资源。


#### 4.8.2.2 补充 SM

设备可以将额外的补充 SM 关联到某个局部性域，其数量可超过 cudaDevAttrLocalityDomainMultiprocessorCount 所包含的 SM。局部性域的补充 SM 提供与稳定 SM 相同的内存邻近性收益，但其数量可在不同局部性域与设备之间变化。与某个局部性域关联的实际 SM 集合是其稳定 SM 与补充 SM 的并集。要发现与某个局部性域关联的稳定与补充 SM 的总数，请在发现约束中包含 cudaDevSmResourceGroupLocalityDomainSupplementalSms：

```cpp
cudaDevSmResourceGroupParams supplementalParams {};
supplementalParams.flags =
    cudaDevSmResourceGroupLocalityDomainId |
    cudaDevSmResourceGroupLocalityDomainSupplementalSms;
supplementalParams.localityDomainId = localityDomainId;
supplementalParams.smCount = 0;
cudaDevSmResourceSplit(nullptr, 1, &smResource, nullptr, 0,
                       &supplementalParams);
unsigned int totalLocalizedSms = supplementalParams.smCount;
unsigned int supplementalSms = totalLocalizedSms - smsPerLocalityDomain;
```


#### 4.8.2.3 SM 拆分约束

可在 params 中与请求局部性域一并指定多个约束。例如：将 smCount 设为正值以请求相应数量的 SM，或设为零以使用上文所述的发现模式。在不使用补充 SM 或回填时，大于 cudaDevAttrLocalityDomainMultiprocessorCount 的请求会失败。要包含补充 SM，请添加 cudaDevSmResourceGroupLocalityDomainSupplementalSms 标志。当 coscheduledSmCount 为 0 时，API 不会按协同调度能力限制 SM，此时可用的局部化 SM 数量达到最大。分区的集群能力可随后用 cudaOccupancyMaxPotentialClusterSize 动态查询。当 coscheduledSmCount 非零时，API 将只选择满足所请求 coscheduledSmCount 的局部化 SM。要从输入资源中的任意局部性域选取 SM，请在保持 flags 中有 cudaDevSmResourceGroupLocalityDomainId 的同时，将 localityDomainId 设为 cudaDevSmResourceGroupLocalityDomainIdAny。该值允许拆分从每个可用局部性域的并集中抽取，同时排除补充 SM。

```cpp
group.flags = cudaDevSmResourceGroupLocalityDomainId;
group.localityDomainId = cudaDevSmResourceGroupLocalityDomainIdAny;
```

未在结果中返回的任何未使用 SM 会通过 API 的 remainder 参数返回。


#### 4.8.2.4 回填

cudaDevSmResourceGroupBackfill 标志会放宽拆分约束，使 CUDA 能够填满在其他情况下无法达到所请求 smCount 的组。按局部性域拆分时，回填行为如下：

- 添加 cudaDevSmResourceGroupBackfill，以首先用所请求局部性域中的非补充 SM 填满该组，然后用该域中的补充 SM，最后用其他局部性域中的 SM。若在所请求的局部性域中找不到任何 SM，调用会以 cudaErrorInvalidResourceConfiguration 失败。


#### 4.8.2.5 检查拆分结果

结果的 cudaDevResource.sm.flags 与 cudaDevResource.sm.localityDomainId 报告资源约束。当 flags 中存在 cudaDevSmResourceGroupLocalityDomainId 时，localityDomainId 标识所请求的局部性域，否则其值无意义。使用回填创建的资源可能包含来自其他局部性域的 SM，因此 localityDomainId 仅反映最初请求的局部性域，而非此类资源中出现的每一个局部性域。在一个描述符中合并 SM 资源时，这些资源必须具有匹配的约束，包括 flags 与 localityDomainId 值。


#### 4.8.2.6 创建局部化流

下列代码查询局部性域数量，并为每个局部性域构造一条流。

```cpp
std::vector<cudaExecutionContext_t> contexts(localityDomainCount);
std::vector<cudaStream_t> streams(localityDomainCount);
{
    std::vector<cudaDevSmResourceGroupParams> params(localityDomainCount);
    std::vector<cudaDevResource> result(localityDomainCount);
    for (int i = 0; i < localityDomainCount; i++) {
        params[i] = {};
        params[i].flags = cudaDevSmResourceGroupLocalityDomainId;
        params[i].localityDomainId = i;
    }
    // 单次拆分为所有域生成互不重叠的资源。
    cudaDevSmResourceSplit(result.data(), localityDomainCount, &smResource,
```

,→nullptr, 0, params.data());

```cpp
for (int i = 0; i < localityDomainCount; i++) {
    cudaDevResourceDesc_t desc;
    cudaDevResourceGenerateDesc(&desc, &result[i], 1);
    cudaGreenCtxCreate(&contexts[i], desc, device, 0);
    cudaExecutionCtxStreamCreate(&streams[i], contexts[i],
```

,→cudaStreamDefault, 0);

```cpp
    }
}
```

streams 中的每条流都在对应索引局部性域的 SM 上执行。不再需要时，先用 cudaStreamDestroy 销毁流，再用 cudaExecutionCtxDestroy 销毁其上下文。


### 4.8.3 分配局部化设备内存

CUDA 用类型为 cudaMemLocationTypeDeviceLocalityDomain 的 cudaMemLocation 表示局部化内存位置。对于该位置类型，请初始化 cudaMemLocation.localized 的两个成员：

- deviceId 标识 GPU。
- localityDomainId 标识该 GPU 上的局部性域。

运行时 API 将该位置与流有序内存池一起使用（第 4.3 节）。驱动 API 还将该位置对应的 CUmemLocation 用于虚拟内存管理分配（第 4.18 节）。通过其他机制创建的分配——例如 cudaMalloc 或统一内存——无法被局部化。处于 MLOPart 模式的 MPS（Multi-Process Service）可用于对依赖 cudaMalloc 的应用程序进行透明局部化。


#### 4.8.3.1 创建局部化内存池

要创建局部化内存池，请在 cudaMemPoolProps 中设置位置并调用 cudaMemPoolCreate：

```cpp
cudaMemPool_t pool {};
cudaMemPoolProps props {};
props.allocType = cudaMemAllocationTypePinned;
props.location.type = cudaMemLocationTypeDeviceLocalityDomain;
props.location.localized.deviceId = device;
props.location.localized.localityDomainId = localityDomainId;
cudaMemPoolCreate(&pool, &props);
```

用 cudaMallocFromPoolAsync 从该池分配，并用 cudaFreeAsync 释放分配。在为该局部性域选择默认或当前页锁定内存池时，也可将该位置传给 cudaMemGetDefaultMemPool、cudaMemGetMemPool 与 cudaMemSetMemPool。关于一般的内存池编程模型，请参见「内存池」。


#### 4.8.3.2 创建局部化 VMM 分配

驱动 API 可将 cuMemCreate 创建的物理内存放置在某个局部性域中。将 CUmemAllocationProp::location.type 设为 CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN，并初始化 location.localized.deviceId 与 location.localized.localityDomainId。所得物理分配的预留、映射与授权访问方式与其他 VMM 分配相同。通过 cuMemSetAccess 设置的访问控制以整个设备为粒度，而非单个局部性域。完整的分配序列与粒度要求见「局部化 VMM 分配」一节。管理内存无法被局部化：在请求 cudaMemAllocationTypeManaged 与 cudaMemLocationTypeDeviceLocalityDomain 时将返回 CUDA_ERROR_NOT_SUPPORTED。类似地，cudaMemPrefetchAsync 与 cudaMemAdvise 不接受设备局部性域作为位置，并将返回 CUDA_ERROR_NOT_SUPPORTED。局部性域与统一内存之间的关系，参见「局部性域与统一内存」一节。


### 4.8.4 查询内存放置

使用 cudaMemPoolGetAttribute 与 cudaMemPoolAttrLocalityDomainId 查询内存池。对局部化池返回局部性域 ID，对未局部化的池返回 -1。使用 cudaPointerGetAttributes 通过指针查询分配。返回的 cudaPointerAttributes.localityDomainOrdinal 字段包含该分配的局部性域序数，若分配未局部化则为 -1：

```cpp
cudaPointerAttributes attributes {};
cudaPointerGetAttributes(&attributes, ptr);
int localityDomainId = attributes.localityDomainOrdinal;
```


### 4.8.5 编程指导

要局部化工作负载，请使用与其内存分配相同局部性域中的计算资源来启动核函数。只局部化计算或只局部化内存资源通常不会提升性能。若某个核函数必须使用来自多个局部性域的内存，请测量计算局部化是否有益。


#### 4.8.5.1 采用 Fork/Join 模式的局部化核函数

fork/join 模式使用事件与流等待来表达并行区域。应用程序通过 cudaExecutionCtxStreamCreate 从每个局部化绿色上下文创建一条流。另有一条主流协调这些局部化流。用 cudaEventCreateWithFlags 为主流创建一个 fork 事件，并为每条局部化流创建一个 join 事件；当事件仅用于排序时应禁用计时。要 fork，请在父流上记录一个事件，并使每条局部化流等待该事件。因此，先前提交到父流的工作会排在局部化工作之前。将独立工作提交到各局部化流，并使用其对应局部性域中的内存。要 join，请在每条局部化流完成其工作后记录一个事件，并使父流等待所有这些事件。随后提交到父流的工作就会排在局部化工作之后。

```cpp
produceInputs<<<grid, block, 0, parentStream>>>(...);
cudaEventRecord(forkEvent, parentStream);
// localizedStreams[i] 属于局部性域 i 的绿色上下文。
for (int i = 0; i < localityDomainCount; i++) {
    cudaStreamWaitEvent(localizedStreams[i], forkEvent);
    processPartition<<<grid, block, 0, localizedStreams[i]>>>(...);
    cudaEventRecord(joinEvents[i], localizedStreams[i]);
}
for (int i = 0; i < localityDomainCount; i++) {
    cudaStreamWaitEvent(parentStream, joinEvents[i]);
}
consumeResults<<<grid, block, 0, parentStream>>>(...);
```


#### 4.8.5.2 CUDA Graphs

CUDA Graphs（第 4.2 节）通过流捕获与手动图构造支持局部化。对某些应用程序，CUDA graphs 可能比基于流的编程提供更好的性能。


#### 4.8.5.2.1 流捕获

可以将 fork/join 模式捕获为 CUDA graph。在父流上开始捕获，记录 fork 事件，并在每条局部化流中等待 fork 事件。等待 fork 事件会使局部化流加入与父流相同的捕获图。提交到局部化流的操作会成为并行的图分支。在所有局部化流上启动全部工作后，记录 join 事件，并在父流中等待所有 join 事件。这些等待会将所有分支重新连接到父流。在调用 cudaStreamEndCapture 之前，每个参与流都必须重新 join 回起始流。

```cpp
cudaStreamBeginCapture(parentStream, cudaStreamCaptureModeGlobal);
// 记录 forkEvent，向每条局部化流提交工作，记录
// joinEvents，并使 parentStream 等待，如上 fork/join 示例所示。
cudaGraph_t graph;
cudaStreamEndCapture(parentStream, &graph);
```

每个子流的局部性限制由所捕获的核函数节点保留。即使可执行图在不同流上启动，图重放仍使用原先局部化的 SM。图启动流提供排序，但不会替换节点中记录的执行资源。


#### 4.8.5.2.2 图构造

可以显式构造相同的图拓扑。为每个局部性域添加一个核函数节点，并在 cudaKernelNodeParamsV2.ctx 中使用对应的局部化执行上下文。

```cpp
cudaGraph_t graph = nullptr;
cudaGraphCreate(&graph, 0);
std::vector<cudaGraphNode_t> localizedNodes(localityDomainCount);
for (int i = 0; i < localityDomainCount; i++) {
    cudaGraphNodeParams params = { CU_GRAPH_NODE_TYPE_KERNEL };
    params.kernel.kern = kernel;
    params.kernel.gridDim = grid;
    params.kernel.blockDim = block;
    params.kernel.kernelParams = kernelArgs[i];
    params.kernel.ctx = localizedContexts[i];
    cudaGraphAddNode(&localizedNodes[i], graph, nullptr, nullptr, 0, &params);
}
```


#### 4.8.5.3 兼容性说明

vGPU、MIG 以及处于 NUMA 模式的设备不支持局部化，并将只报告 1 个局部性域。Windows 上的 CUDA 不支持局部化，并将只报告 1 个局部性域。CUDA Checkpoint 不保证局部化绿色上下文在恢复到不同设备上时仍保留其局部化属性。应用程序在恢复后可能表现出性能下降。处于 MLOPart 模式的 MPS（Multi-Process Service）将每个 MLOPart 设备呈现为具有单个局部性域的 CUDA 设备。MPS 静态分区将整块设备视为单个局部性域。


## 4.9 延迟加载


### 4.9.1 引言

延迟加载通过等到需要时才加载 CUDA 模块，从而缩短程序初始化时间。延迟加载对只使用其所包含核函数中一小部分的程序尤其有效，这在使用库时很常见。在遵循 CUDA 编程模型时，延迟加载设计为对用户透明。「潜在隐患」一节对此有详细说明。自 CUDA 12.3 起，延迟加载在所有平台上默认启用，但可通过 CUDA_MODULE_LOADING 环境变量控制。


### 4.9.2 变更历史

**表 20：** 按 CUDA 版本列出的精选延迟加载变更

| CUDA 版本 | 变更 |
| --- | --- |
| 12.3 | 延迟加载性能改进。现已在 Windows 上默认启用。 |
| 12.2 | 延迟加载在 Linux 上默认启用。 |
| 11.7 | 首次引入延迟加载，默认禁用。 |


### 4.9.3 延迟加载的要求

延迟加载是 CUDA 运行时与驱动的联合特性。仅当运行时与驱动版本要求均满足时，延迟加载才可用。


#### 4.9.3.1 CUDA 运行时版本要求

延迟加载自 CUDA 运行时版本 11.7 起可用。由于 CUDA 运行时通常静态链接到程序与库中，只有来自或使用 CUDA 11.7+ 工具包编译的程序与库才能受益于延迟加载。使用较旧 CUDA 运行时版本编译的库将急切地加载所有模块。


#### 4.9.3.2 CUDA 驱动版本要求

延迟加载需要驱动版本 515 或更新。即使使用 CUDA toolkit 11.7 或更新版本，驱动版本低于 515 时也不可用延迟加载。


#### 4.9.3.3 编译器要求

延迟加载不需要任何编译器支持。使用 11.7 之前编译器编译的 SASS 与 PTX 都可以在启用延迟加载时加载，并将获得该特性的全部收益。不过，如上所述，仍需要版本 11.7+ 的 CUDA 运行时。


#### 4.9.3.4 核函数要求

延迟加载不影响包含管理变量的模块，这些模块仍会急切加载。


### 4.9.4 用法


#### 4.9.4.1 启用与禁用

通过将 CUDA_MODULE_LOADING 环境变量设为 LAZY 来启用延迟加载。通过将 CUDA_MODULE_LOADING 环境变量设为 EAGER 来禁用延迟加载。自 CUDA 12.3 起，延迟加载在所有平台上默认启用。将 CUDA_MODULE_LOADING 设为 EAGER 也会禁用延迟函数定版（Lazy Function Finalization，LFF），除非将 CUDA_ENABLE_FUNCTION_LAZY_FINALIZATION 设为 1。


#### 4.9.4.2 在运行时检查是否启用了延迟加载

CUDA 驱动 API 中的 cuModuleGetLoadingMode API 可用于确定是否启用了延迟加载。请注意，运行此函数之前必须先初始化 CUDA。示例用法见下方代码片段。

```cpp
#include "<cuda.h>"
#include "<assert.h>"
#include "<iostream>"
int main() {
        CUmoduleLoadingMode mode;
        assert(CUDA_SUCCESS == cuInit(0));
        assert(CUDA_SUCCESS == cuModuleGetLoadingMode(&mode));
        std::cout << "CUDA Module Loading Mode is " << ((mode == CU_MODULE_
```

,→LAZY_LOADING) ? "lazy" : "eager") << std::endl;

```cpp
        return 0;
}
```


#### 4.9.4.3 在运行时强制急切加载模块

加载核函数与变量会自动发生，无需显式加载。即使不执行核函数，也可以通过以下方式显式加载它们：

- cuModuleGetFunction() 函数会使模块加载到设备内存中

- cudaFuncGetAttributes() 函数会使核函数加载到设备内存中 请注意，cuModuleLoad() 并不保证模块会立即加载。


### 4.9.5 潜在隐患

延迟加载的设计目标是应用程序无需任何修改即可使用它。尽管如此，仍有一些注意事项，尤其是在应用程序未完全遵循 CUDA 编程模型时，如下所述。


#### 4.9.5.1 对并发核函数执行的影响

有些程序错误地假定并发核函数执行是有保证的。若需要跨核函数同步，但核函数执行已被串行化，则可能发生死锁。为尽量减小延迟加载对并发核函数执行的影响，请执行以下操作：

- 在启动希望并发执行的所有核函数之前预先加载它们，或
- 以 CUDA_MODULE_LOADING=EAGER 运行应用程序，以急切加载所有核函数与模块数据


#### 4.9.5.2 大内存分配

延迟加载将 CUDA 模块的内存分配从程序初始化推迟到更接近执行的时间。若应用程序在启动时分配了全部 VRAM，CUDA 可能在运行时无法为模块分配内存。可能的解决方案：

- 使用 cudaMallocAsync()，而不是在启动时分配全部 VRAM 的分配器
- 增加一些缓冲以补偿核函数的延迟加载
- 在尝试初始化分配器之前预先加载程序中将使用的所有核函数


#### 4.9.5.3 对性能测量的影响

延迟加载可能通过将 CUDA 模块初始化移入被测执行窗口而使性能测量产生偏差。为避免这种情况：

- 在测量之前至少做一次预热迭代
- 在启动被测核函数之前预先加载它


## 4.10 错误日志管理

错误日志管理允许以通俗英语报告 CUDA API 错误，提供比 API 返回值本身更多的错误原因信息。


### 4.10.1 背景

传统上，CUDA API 调用失败的唯一指示是非零返回码。许多 CUDA 错误码只描述一类失败，而不指明是哪个参数或哪项要求导致了失败。错误日志管理用描述性消息补充这些返回码，旨在帮助开发者诊断 API 用法错误。


### 4.10.2 激活

将 CUDA_LOG_FILE 环境变量设为 stdout、stderr，或可写文件的路径。CUDA 会将每条生成的日志消息写入所选目标。CUDA 还会把近期消息存储在内部缓冲区中。即使在应用程序启动前未设置 CUDA_LOG_FILE，应用程序也可以使用错误日志管理 API 注册回调或转储此缓冲区。无错误的执行可能不会生成任何消息。


### 4.10.3 输出

写入 CUDA_LOG_FILE 或由转储 API 返回的消息使用下列格式：

```cpp
[Time][TID][Source][Severity] Message
```

例如，以空缓冲区调用 cuLogsDumpToMemory 可能生成类似于以下的消息：

```cpp
[22:21:32.099][25642][CUDA][E] buffer cannot be NULL
[22:21:32.099][25642][CUDA][E] Returning 1 (CUDA_ERROR_INVALID_VALUE) from
```

,→cuLogsDumpToMemory 若没有错误日志管理，该调用返回 CUDA_ERROR_INVALID_VALUE。调用 cuGetErrorString 会提供通用描述 invalid argument，但不会说明是哪个参数无效。


### 4.10.4 API 说明

错误日志管理可通过 CUDA Driver 与 Runtime API 使用。Runtime 接口作用于由 Runtime 与 Driver API 共同生成的消息；两个接口使用相同的底层日志缓冲区。


#### 4.10.4.1 回调注册

Driver API 的回调类型与注册函数为：

```cpp
typedef void (CUDA_CB *CUlogsCallback)(
    void *data, CUlogLevel logLevel, char *message, size_t length);
CUresult CUDAAPI cuLogsRegisterCallback(
    CUlogsCallback callbackFunc,
    void *userData,
    CUlogsCallbackHandle *callback_out);
```

```cpp
CUresult CUDAAPI cuLogsUnregisterCallback(
    CUlogsCallbackHandle callback);
```

对应的 Runtime API 回调类型与函数为：

```cpp
typedef void (CUDART_CB *cudaLogsCallback_t)(
    void *data, cudaLogLevel logLevel, char *message, size_t length);
cudaError_t CUDARTAPI cudaLogsRegisterCallback(
    cudaLogsCallback_t callbackFunc,
    void *userData,
    cudaLogsCallbackHandle *callback_out);
cudaError_t CUDARTAPI cudaLogsUnregisterCallback(
    cudaLogsCallbackHandle callback);
```

Driver 回调将错误报告为 CU_LOG_LEVEL_ERROR，将警告报告为 CU_LOG_LEVEL_WARNING。对应的 Runtime 值为 cudaLogLevelError 与 cudaLogLevelWarning。格式化输出将这些级别分别表示为 E 与 W。CUDA 会原样将 userData 传给回调。callback_out 参数是可选的，但如果应用程序打算注销回调，则必须保留返回的句柄。回调接收消息文本及其显式字节长度。消息不包含添加到格式化文件与转储输出中的时间戳、线程 ID、来源或严重性前缀。除非 API 参考明确保证该行为，否则应用程序不应依赖特定的回调线程或调用时机。


#### 4.10.4.2 迭代器与日志转储

日志迭代器标识内部缓冲区中的一个位置。调用 cuLogsCurrent 或 cudaLogsCurrent 会将迭代器设为缓冲区的当前末尾，因此之后使用该迭代器的转储只会返回随后生成的消息。Driver API 函数为：

```cpp
CUresult CUDAAPI cuLogsCurrent(
    CUlogIterator *iterator_out, unsigned int flags);
CUresult CUDAAPI cuLogsDumpToFile(
    CUlogIterator *iterator,
    const char *pathToFile,
    unsigned int flags);
CUresult CUDAAPI cuLogsDumpToMemory(
    CUlogIterator *iterator,
    char *buffer,
    size_t *size,
    unsigned int flags);
```

对应的 Runtime API 函数为：

```cpp
cudaError_t CUDARTAPI cudaLogsCurrent(
    cudaLogIterator *iterator_out, unsigned int flags);
```

```cpp
cudaError_t CUDARTAPI cudaLogsDumpToFile(
    cudaLogIterator *iterator,
    const char *pathToFile,
    unsigned int flags);
cudaError_t CUDARTAPI cudaLogsDumpToMemory(
    cudaLogIterator *iterator,
    char *buffer,
    size_t *size,
    unsigned int flags);
```

所有 current 与 dump 函数的 flags 参数保留供将来使用，必须为零。下列 Runtime API 示例标记日志的当前末尾，并在之后只转储该点之后生成的消息：

```cpp
#include <cstdio>
#include <cuda_runtime_api.h>
cudaError_t printNewCudaLogs()
{
    cudaLogIterator iterator;
    cudaError_t status = cudaLogsCurrent(&iterator, 0);
    if (status != cudaSuccess) {
        return status;
    }
    int deviceCount;
    status = cudaGetDeviceCount(&deviceCount);
    cudaError_t deviceCountStatus = status;
    char buffer[25600];
    size_t size = sizeof(buffer);
    status = cudaLogsDumpToMemory(&iterator, buffer, &size, 0);
    if (status != cudaSuccess) {
        return status;
    }
    if (size != 0) {
        std::fwrite(buffer, 1, size, stderr);
    }
    return deviceCountStatus;
}
```

中间的 CUDA 调用仍需要正常的返回码处理。本示例演示迭代器如何选择一段日志消息窗口；它并不要求故意发起无效的 CUDA 调用。固定大小数组使用了文档记载的最大转储容量 25,600 字节。


#### 4.10.4.3 转储行为

若 iterator 为空，转储请求内部缓冲区中当前保留的所有条目。若提供了迭代器，转储从该位置开始。成功转储后，CUDA 会将所提供的迭代器推进到日志的当前末尾。

内部缓冲区最多保留 100 条条目。若所请求的消息已被覆盖且不再保留，CUDA 会添加一条说明输出已截断的通知，并返回仍然可用的条目。cuLogsDumpToMemory 与 cudaLogsDumpToMemory 还有下列额外要求：

1. size 最初指定 buffer 的容量。

2. CUDA 会对缓冲区进行空字符结尾。各条目之间以换行符分隔，而不是

空字符。

3. 25,600 字节的输出缓冲区足以容纳所有保留的日志数据。

4. 成功时，size 包含已写入的字节数，不包括结尾的空字符。

5. 若没有要转储的消息，函数成功并将 size 设为零。

6. 若缓冲区只能容纳部分请求消息，CUDA 会在前面加上截断通知，

省略装不下的最旧消息，并在输出中保留最新的消息。

7. 若缓冲区无法容纳任何消息，函数返回 CUDA_ERROR_INVALID_VALUE 或

cudaErrorInvalidValue，并将 size 设为零。


### 4.10.5 限制与已知问题

1. 达到 100 条条目限制时，CUDA 会替换最旧的条目。

2. 并非所有 CUDA API 都会生成描述性消息。覆盖范围仍在持续扩展。

3. CUDA 在生成消息之前不会验证 CUDA_LOG_FILE 目标。

4. 日志消息未本地化；CUDA 以美式英语提供它们。


## 4.11 异步屏障

异步屏障在「高级同步原语」中引入，将 CUDA 同步扩展到 __syncthreads() 与 __syncwarp() 之外，实现细粒度、非阻塞的协调，并更好地重叠通信与计算。本节主要说明如何通过 cuda::barrier API 使用异步屏障（并在适用处指向 cuda::ptx 与原语）。


### 4.11.1 初始化

在任何线程开始参与屏障之前，必须完成初始化。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
__global__ void init_barrier()
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 单个线程初始化期望到达总数。
    init(&bar, block.size());
  }
  block.sync();
}
```

CUDA C++ cuda::ptx

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>
__global__ void init_barrier()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 单个线程初始化期望到达总数。
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();
}
```


## CUDA C 原语

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>
__global__ void init_barrier()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 单个线程初始化期望到达总数。
    __mbarrier_init(&bar, block.size());
  }
  block.sync();
}
```

在任何线程能够参与屏障之前，必须使用 cuda::barrier::init() 友元函数初始化屏障。这必须发生在任何线程到达屏障之前。这就带来了一个引导难题：线程必须在参与屏障之前同步，但线程又是在创建屏障以便同步。在本示例中，将参与的线程属于一个协作组，并使用 block.sync() 来引导初始化。由于整个线程块都在参与屏障，也可以使用 __syncthreads()。init() 的第二个参数是期望到达计数，即参与线程在某个参与线程从其对 bar.wait(std::move(token)) 的调用中解除阻塞之前，会调用 bar.arrive() 的次数。在本例及先前示例中，屏障用线程块中的线程数初始化，即 cooperative_groups::this_thread_block().size()，以便线程块内的所有线程都可以参与屏障。异步屏障在指定线程如何参与（分离的到达/等待）以及哪些线程参与方面很灵活。相比之下，this_thread_block.sync() 或 __syncthreads() 适用于整个线程块，而 __syncwarp(mask) 适用于 warp 的指定子集。尽管如此，若用户意图是同步整个线程块或整个 warp，我们建议分别使用 __syncthreads() 与 __syncwarp() 以获得更好的性能。

4.11.2. 屏障的阶段：到达、倒计时、完成

与复位 异步屏障在参与线程调用 bar.arrive() 时从期望到达计数倒计时到零。当倒计时到达零时，屏障对当前阶段完成。当最后一次对 bar.arrive() 的调用使倒计时到达零时，倒计时会自动且原子地复位。复位将倒计时赋值为期望到达计数，并将屏障移至下一阶段。由 token=bar.arrive() 返回的 cuda::barrier::arrival_token 类令牌对象与屏障的当前阶段相关联。对 bar.wait(std::move(token)) 的调用会在屏障处于当前阶段时阻塞调用线程，即当与令牌关联的阶段与屏障的阶段匹配时。若阶段在调用 bar.wait(std::move(token)) 之前已推进（因为倒计时到达

零），则线程不会阻塞；若阶段在线程于 bar.wait(std::move(token)) 中被阻塞时推进，则线程会被解除阻塞。了解复位何时可能或不可能发生至关重要，尤其是在非平凡的到达/等待


## 同步模式。

- 线程对 token=bar.arrive() 与 bar.wait(std::move(token)) 的调用必须按序安排，使得 token=bar.arrive() 发生在屏障的当前阶段期间，而 bar.wait(std::move(token)) 发生在相同或下一阶段期间。
- 线程对 bar.arrive() 的调用必须发生在屏障计数器非零时。屏障初始化后，若线程对 bar.arrive() 的调用使倒计时到达零，则必须在屏障可被重用于随后的 bar.arrive() 调用之前发生对 bar.wait(std::move(token)) 的调用。
- bar.wait() 只能使用当前阶段或紧邻前一阶段的令牌对象来调用。对于令牌对象的任何其他值，行为未定义。

对于简单的到达/等待同步模式，遵守这些用法规则很直接。


#### 4.11.2.1 warp 纠缠

warp 分歧会影响 arrive-on 操作更新屏障的次数。若调用 warp 完全收敛，则屏障只被更新一次。若调用 warp 完全发散，则会对屏障应用 32 次单独更新。

**注意**
建议由收敛的线程使用 arrive-on(bar) 调用，以尽量减少对屏障对象的更新。当这些操作之前的代码使线程发散时，则应

在调用 arrive-on 操作之前通过 __syncwarp 使 warp 重新收敛。


### 4.11.3 显式阶段跟踪

异步屏障可以根据它被用于同步线程与内存操作的次数而拥有多个阶段。我们不必使用令牌来跟踪屏障阶段翻转，而是可以通过 cuda::ptx 与原语 API 提供的 mbarrier_try_wait_parity() 函数族直接跟踪阶段。在最简单的形式中，cuda::ptx::mbarrier_try_wait_parity(uint64_t* bar, const uint32_t& phaseParity) 函数等待具有特定奇偶性的阶段。phaseParity 操作数是屏障对象当前阶段或紧邻前一阶段的整数奇偶性。偶数阶段的整数奇偶性为 0，奇数阶段为 1。当我们初始化屏障时，其阶段的奇偶性为 0。因此 phaseParity 的有效值为 0 与 1。显式阶段跟踪在跟踪异步内存操作时可能很有用，因为它允许只有单个线程到达屏障并设置事务计数，而其他线程只等待基于奇偶性的阶段翻转。这可能比让所有线程到达屏障并使用令牌更高效。此功能仅适用于线程块与集群作用域的共享内存屏障。上文所述的阶段是 PTX mbarrier 对象的主阶段，该对象还有一个条件阶段。对于以 layout::v1 格式初始化的屏障，条件阶段并不总是与主阶段一起推进。仅当该阶段跟踪的异步操作没有执行 report-on 操作时，它才与主阶段一起推进。TMA 数据有效性报告（第 4.6.3 节）与 compute fabric transport 操作会用到这一点。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>
__device__ void compute(float *data, int iteration);
__global__ void split_arrive_wait(int iteration_count, float *data)
{
  using barrier_t = cuda::barrier<cuda::thread_scope_block>;
  __shared__ barrier_t bar;
  int parity = 0; // 初始阶段奇偶性为 0。
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用期望到达计数初始化屏障。
    init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 本线程到达。到达不会阻塞线程。
    // 获取原生屏障句柄以与 cuda::ptx API 一起使用。
    (void)cuda::ptx::mbarrier_arrive(cuda::device::barrier_native_
```

,→handle(bar));

```cpp
compute(data, i);
// 等待所有参与屏障的线程完成 mbarrier_
```

,→arrive().

```cpp
// 获取原生屏障句柄以与 cuda::ptx API 一起使用。
while (!cuda::ptx::mbarrier_try_wait_parity(cuda::device::barrier_
```

,→native_handle(bar), parity)) {}

```cpp
    // 翻转奇偶性。
    parity ^= 1;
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
  int parity = 0; // 初始阶段奇偶性为 0。
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用期望到达计数初始化屏障。
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 本线程到达。到达不会阻塞线程。
    (void)cuda::ptx::mbarrier_arrive(&bar);
    compute(data, i);
    // 等待所有参与屏障的线程完成 mbarrier_
```

,→arrive().

```cpp
    while (!cuda::ptx::mbarrier_try_wait_parity(&bar, parity)) {}
    // 翻转奇偶性。
    parity ^= 1;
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
  bool parity = false; // 初始阶段奇偶性为 false。
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    // 用期望到达计数初始化屏障。
    __mbarrier_init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < iteration_count; ++i)
  {
    /* arrive 之前的代码 */
    // 本线程到达。到达不会阻塞线程。
    (void)__mbarrier_arrive(&bar);
    compute(data, i);
    // 等待所有参与屏障的线程完成 __
```

,→mbarrier_arrive().

```cpp
    while(!__mbarrier_try_wait_parity(&bar, parity, 1000)) {}
    parity ^= 1;
    /* wait 之后的代码 */
  }
}
```


### 4.11.4 提前退出

当参与一系列同步的线程必须从该序列中提前退出时，该线程必须在退出之前显式退出参与。其余参与线程可以正常继续进行随后的到达与等待操作。

## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
__device__ bool condition_check();
__global__ void early_exit_kernel(int N)
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < N; ++i)
  {
    if (condition_check())
    {
      bar.arrive_and_drop();
      return;
    }
    // 其他线程可以正常继续。
    auto token = bar.arrive();
    /* arrive 与 wait 之间的代码 */
    // 等待所有线程到达。
    bar.wait(std::move(token));
    /* wait 之后的代码 */
  }
}
```


## CUDA C 原语

```cpp
#include <cuda_awbarrier_primitives.h>
#include <cooperative_groups.h>
__device__ bool condition_check();
__global__ void early_exit_kernel(int N)
{
  __shared__ __mbarrier_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    __mbarrier_init(&bar, block.size());
  }
  block.sync();
  for (int i = 0; i < N; ++i)
  {
    if (condition_check())
    {
      __mbarrier_token_t token = __mbarrier_arrive_and_drop(&bar);
      return;
    }
    // 其他线程可以正常继续。
    __mbarrier_token_t token = __mbarrier_arrive(&bar);
    /* arrive 与 wait 之间的代码 */
    // 等待所有线程到达。
    while (!__mbarrier_try_wait(&bar, token, 1000)) {}
    /* wait 之后的代码 */
  }
}
```

bar.arrive_and_drop() 操作在屏障上到达，以履行参与线程在当前阶段的到达义务，然后递减下一阶段的预期到达计数，使该线程不再需要在屏障上到达。


### 4.11.5 完成函数

cuda::barrier API 支持一个可选的完成函数。cuda::barrier<Scope, CompletionFunction> 的 CompletionFunction 在每个阶段执行一次，在最后一个线程到达之后、任何线程从等待中被解除阻塞之前执行。在该阶段到达屏障的线程所执行的内存操作，对执行 CompletionFunction 的线程可见；而在 CompletionFunction 内部执行的所有内存操作，在屏障上的所有线程从等待中被解除阻塞后，对它们全部可见。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
#include <functional>
namespace cg = cooperative_groups;
__device__ int divergent_compute(int *, int);
__device__ int independent_computation(int *, int);
__global__ void psum(int *data, int n, int *acc)
{
  auto block = cg::this_thread_block();
  constexpr int BlockSize = 128;
  __shared__ int smem[BlockSize];
  assert(BlockSize == block.size());
  assert(n % BlockSize == 0);
  auto completion_fn = [&]
  {
    int sum = 0;
    for (int i = 0; i < BlockSize; ++i)
    {
      sum += smem[i];
    }
    *acc += sum;
  };
  /* 屏障存储空间。
     注意：屏障不是默认可构造的，因为
           completion_fn 由于捕获操作而
           不是默认可构造的。 */
  using completion_fn_t = decltype(completion_fn);
  using barrier_t = cuda::barrier<cuda::thread_scope_block,
                                  completion_fn_t>;
  __shared__ std::aligned_storage<sizeof(barrier_t),
                                  alignof(barrier_t)>
      bar_storage;
  // 初始化屏障。
  barrier_t *bar = (barrier_t *)&bar_storage;
  if (block.thread_rank() == 0)
  {
    assert(*acc == 0);
    assert(blockDim.x == blockDim.y == blockDim.y == 1);
    new (bar) barrier_t{block.size(), completion_fn};
    /* 等价于：init(bar, block.size(), completion_fn); */
  }
  block.sync();
  // 主循环。
  for (int i = 0; i < n; i += block.size())
  {
    smem[block.thread_rank()] = data[i] + *acc;
    auto token = bar->arrive();
    // 这里可以进行独立计算。
    bar->wait(std::move(token));
    // 共享内存在下一次迭代中可以安全地重用，
    // 因为所有线程都已使用完毕，包括执行
    // 归约的那个线程。
  }
}
```


### 4.11.6 跟踪异步内存操作

异步屏障可用于跟踪异步内存复制。当一个异步复制操作被绑定到某个屏障时，该复制操作在启动时自动递增当前屏障阶段的预期计数，并在完成时递减该计数。这一机制保证屏障的 wait() 操作会一直阻塞，直到所有与之关联的异步内存复制都已完成，从而为同步多个并发内存操作提供了一种便利的途径。从计算能力 9.0 开始，位于共享内存中、作用域为线程块或集群的异步屏障可以显式地跟踪异步内存操作。我们称这类屏障为异步事务屏障。除了预期到达计数之外，屏障对象还可以接受一个事务计数，用于跟踪异步事务的完成情况。事务计数跟踪尚未完成、仍处于未决状态的异步事务数量，其单位由异步内存操作指定（通常为字节）。当前阶段所要跟踪的事务计数可以在到达时通过 cuda::device::barrier_arrive_tx() 设置，也可以直接通过 cuda::device::barrier_expect_tx() 设置。当屏障使用事务计数时，它会在 wait 操作处阻塞线程，直到所有生产者线程都完成了到达，且所有事务计数之和达到预期值。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
#include <cooperative_groups.h>
__global__ void track_kernel()
{
  __shared__ cuda::barrier<cuda::thread_scope_block> bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    init(&bar, block.size());
  }
  block.sync();
  auto token = cuda::device::barrier_arrive_tx(bar, 1, 0);
  bar.wait(cuda::std::move(token));
}
```


## CUDA C++ cuda::ptx

```cpp
#include <cuda/ptx>
#include <cooperative_groups.h>
__global__ void track_kernel()
{
  __shared__ uint64_t bar;
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() == 0)
  {
    cuda::ptx::mbarrier_init(&bar, block.size());
  }
  block.sync();
  uint64_t token = cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_
```

,→release, cuda::ptx::scope_cluster, cuda::ptx::space_shared, &bar, 1, 0);

```cpp
  while (!cuda::ptx::mbarrier_try_wait(&bar, token)) {}
}
```

在本例中，cuda::device::barrier_arrive_tx() 操作构造出一个与当前阶段的阶段同步点相关联的到达令牌对象。随后，它将到达计数递减 1，并将预期事务计数递增 0。由于事务计数的更新量为 0，因此该屏障并未跟踪任何事务。接下来关于「使用 Tensor Memory Accelerator（TMA）」的小节包含了跟踪异步内存操作的示例。


### 4.11.7 使用屏障的生产者-消费者模式

线程块可以按空间划分，使不同线程执行相互独立的操作。常见做法是把线程块中来自不同 warp 的线程分派到特定任务上，这种技术称为 warp 特化。本节展示了生产者-消费者模式中按空间划分的一个示例，其中一个线程子集产生数据，另一个（不相交的）线程子集并发地消费这些数据。生产者-消费者的空间划分模式需要两次单向同步，以便在生产者与消费者之间管理一个数据缓冲区。

| 生产者 | 消费者 |
| --- | --- |
| 等待缓冲区准备好被填充 | 发出信号表示缓冲区准备好被填充 |
| 产生数据并填充缓冲区 |  |
| 发出信号表示缓冲区已被填充 | 等待缓冲区被填充 |
|  | 消费已填充缓冲区中的数据 |

生产者线程等待消费者线程发出信号，表示缓冲区已准备好被填充；但消费者线程并不等待这个信号。消费者线程等待生产者线程发出信号，表示

缓冲区已被填充；但生产者线程并不等待这个信号。为了获得完整的生产者/消费者并发性，该模式至少采用双缓冲，每个缓冲区需要两个屏障。


## CUDA C++ cuda::barrier

```cpp
#include <cuda/barrier>
using barrier_t = cuda::barrier<cuda::thread_scope_block>;
__device__ void produce(barrier_t ready[], barrier_t filled[], float
```

,→*buffer, int buffer_len, float *in, int N)

```cpp
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    ready[i % 2].arrive_and_wait(); /* 等待 buffer_(i%2) 可以被
```

,→填充 */

```cpp
/* 产生数据，即填充 buffer_(i%2) */
barrier_t::arrival_token token = filled[i % 2].arrive(); /* buffer_(i
```

,→%2) 已被填充 */

```cpp
  }
}
__device__ void consume(barrier_t ready[], barrier_t filled[], float
```

,→*buffer, int buffer_len, float *out, int N)

```cpp
{
  barrier_t::arrival_token token1 = ready[0].arrive(); /* buffer_0 准备好
```

,→进行初始填充 */

```cpp
barrier_t::arrival_token token2 = ready[1].arrive(); /* buffer_1 准备好
```

,→进行初始填充 */

```cpp
for (int i = 0; i < N / buffer_len; ++i)
{
  filled[i % 2].arrive_and_wait(); /* 等待 buffer_(i%2) 被填充 */
  /* 消费 buffer_(i%2) */
  barrier_t::arrival_token token3 = ready[i % 2].arrive(); /* buffer_(i
```

,→%2) 可以被重新填充 */

```cpp
  }
}
__global__ void producer_consumer_pattern(int N, float *in, float *out, int
```

,→buffer_len)

```cpp
{
  constexpr int warpSize = 32;
  /* 下面声明的共享内存缓冲区大小为 2 * buffer_len，
     这样我们就可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  /* bar[0] 和 bar[1] 用于跟踪缓冲区 buffer_0 和 buffer_1 是否准备好
```

,→被填充，

```cpp
while bar[2] 和 bar[3] 分别用于跟踪缓冲区 buffer_0 和 buffer_1 是否
```

,→已被填满 */

```cpp
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier_t bar[4];
  if (threadIdx.x < 4)
  {
    init(bar + threadIdx.x, blockDim.x);
  }
  __syncthreads();
  if (threadIdx.x < warpSize)
  { produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  { consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```


## CUDA C++ cuda::ptx

```cpp
#include <cuda/ptx>
__device__ void produce(barrier ready[], barrier filled[], float *buffer,
```

,→int buffer_len, float *in, int N)

```cpp
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    uint64_t token1 = cuda::ptx::mbarrier_arrive(ready[i % 2]);
    while(!cuda::ptx::mbarrier_try_wait(&ready[i % 2], token1)) {} /* 等待
```

,→buffer_(i%2) 可以被填充 */

```cpp
/* 产生数据，即填充 buffer_(i%2) */
uint64_t token2 = cuda::ptx::mbarrier_arrive(&filled[i % 2]); /* buffer_
```

,→(i%2) 已被填充 */

```cpp
  }
}
__device__ void consume(barrier ready[], barrier filled[], float *buffer,
```

,→buffer_len, float *out, int N)

```cpp
{
  uint64_t token1 = cuda::ptx::mbarrier_arrive(&ready[0]); /* buffer_0
```

,→准备好进行初始填充 */

```cpp
uint64_t token2 = cuda::ptx::mbarrier_arrive(&ready[1]); /* buffer_1
```

,→准备好进行初始填充 */

```cpp
for (int i = 0; i < N / buffer_len; ++i)
{
  uint64_t token3 = cuda::ptx::mbarrier_arrive(&filled[i % 2]);
  while(!cuda::ptx::mbarrier_try_wait(&filled[i % 2], token3x)) {} /*
```

,→等待 buffer_(i%2) 被填充 */

```cpp
/* 消费 buffer_(i%2) */
uint64_t token4 = cuda::ptx::mbarrier_arrive(&ready[i % 2]); /* buffer_
```

,→(i%2) 可以被重新填充 */

```cpp
  }
}
__global__ void producer_consumer_pattern(int N, float *in, float *out, int
```

,→buffer_len)

```cpp
{
  constexpr int warpSize = 32;
  /* 下面声明的共享内存缓冲区大小为 2 * buffer_len，
     这样我们就可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  /* bar[0] 和 bar[1] 用于跟踪缓冲区 buffer_0 和 buffer_1 是否准备好
```

,→被填充，

```cpp
while bar[2] 和 bar[3] 分别用于跟踪缓冲区 buffer_0 和 buffer_1 是否
```

,→已被填满 */

```cpp
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ uint64_t bar[4];
  if (threadIdx.x < 4)
  {
    cuda::ptx::mbarrier_init(bar + block.thread_rank(), block.size());
  }
  __syncthreads();
  if (threadIdx.x < warpSize)
  { produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  { consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```


## CUDA C 原语

```cpp
#include <cuda_awbarrier_primitives.h>
__device__ void produce(__mbarrier_t ready[], __mbarrier_t filled[], float
```

,→*buffer, int buffer_len, float *in, int N)

```cpp
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token1 = __mbarrier_arrive(&ready[i % 2]); /* 等待
```

,→buffer_(i%2) 可以被填充 */

```cpp
while(!__mbarrier_try_wait(&ready[i % 2], token1, 1000)) {}
/* 产生数据，即填充 buffer_(i%2) */
__mbarrier_token_t token2 = __mbarrier_arrive(filled[i % 2]); /*
```

,→buffer_(i%2) 已被填充 */

```cpp
  }
}
__device__ void consume(__mbarrier_t ready[], __mbarrier_t filled[], float
```

,→*buffer, int buffer_len, float *out, int N)

```cpp
{
  __mbarrier_token_t token1 = __mbarrier_arrive(&ready[0]); /* buffer_0
```

,→准备好进行初始填充 */

```cpp
__mbarrier_token_t token2 = __mbarrier_arrive(&ready[1]); /* buffer_1
```

,→准备好进行初始填充 */

```cpp
for (int i = 0; i < N / buffer_len; ++i)
{
  __mbarrier_token_t token3 = __mbarrier_arrive(&filled[i % 2]);
  while(!__mbarrier_try_wait(&filled[i % 2], token3, 1000)) {}
  /* 消费 buffer_(i%2) */
  __mbarrier_token_t token4 = __mbarrier_arrive(&ready[i % 2]); /* buffer_
```

,→(i%2) 可以被重新填充 */

```cpp
  }
}
__global__ void producer_consumer_pattern(int N, float *in, float *out, int
```

,→buffer_len)

```cpp
{
  constexpr int warpSize = 32;
  /* 下面声明的共享内存缓冲区大小为 2 * buffer_len，
     这样我们就可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  /* bar[0] 和 bar[1] 用于跟踪缓冲区 buffer_0 和 buffer_1 是否准备好
```

,→被填充，

```cpp
while bar[2] 和 bar[3] 分别用于跟踪缓冲区 buffer_0 和 buffer_1 是否
```

,→已被填满 */

```cpp
  #pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ __mbarrier_t bar[4];
  if (threadIdx.x < 4)
  {
    __mbarrier_init(bar + threadIdx.x, blockDim.x);
  }
  __syncthreads();
  if (threadIdx.x < warpSize)
  { produce(bar, bar + 2, buffer, buffer_len, in, N); }
  else
  { consume(bar, bar + 2, buffer, buffer_len, out, N); }
}
```

在本例中，第一个 warp 被特化为生产者，其余 warp 被特化为消费者。所有生产者和消费者线程都参与这四个屏障中的每一个（调用 bar.arrive() 或 bar. arrive_and_wait()），因此各屏障的预期到达计数都等于 block. size()。生产者线程等待消费者线程发出信号，表示共享内存缓冲区可以被填充。为了在某个屏障上等待，生产者线程必须先在该屏障上到达，即调用 ready[i%2].arrive() 以取得一个 token，然后用该 token 调用 ready[i%2].wait(token)。为简单起见，ready[i%2]. arrive_and_wait() 把这些操作合并在一起。

```cpp
bar.arrive_and_wait();
/* 等价于 */
bar.wait(bar.arrive());
```

生产者线程计算并填充已就绪的缓冲区，随后通过在 filled 屏障上到达（即 filled[i%2].arrive()）发出信号，表示该缓冲区已被填充。生产者线程此时并不等待，而是等待下一次迭代的缓冲区（双缓冲）准备好被填充。消费者线程一开始便发出信号，表示两个缓冲区都已准备好被填充。消费者线程此时同样不等待，而是等待本次迭代的缓冲区被填充，即 filled[i%2]. arrive_and_wait()。消费者线程消费完缓冲区后，发出信号表示缓冲区可以再次被填充（ready[i%2].arrive()），然后等待下一次迭代的缓冲区被填充。


## 4.12 流水线

流水线在「高级同步原语」中引入，是一种用于暂存工作并协调多缓冲区生产者-消费者模式的机制，常用于让计算与异步数据复制相互重叠。本节主要通过 cuda::pipeline API 详细介绍如何使用流水线（在适用处使用指向原语的指针）。


### 4.12.1 初始化

cuda::pipeline 可以在不同的线程作用域下创建。对于 cuda::thread_scope_thread 以外的作用域，需要一个 cuda::pipeline_shared_state<scope, count> 对象来协调参与的线程。该状态封装了有限的资源，使流水线最多能够处理 count 个并发阶段。

```cpp
// 在线程作用域下创建流水线
constexpr auto scope = cuda::thread_scope_thread;
cuda::pipeline<scope> pipeline = cuda::make_pipeline();
// 在块作用域下创建流水线
constexpr auto scope = cuda::thread_scope_block;
constexpr auto stages_count = 2;
__shared__ cuda::pipeline_shared_state<scope, stages_count> shared_state;
auto pipeline = cuda::make_pipeline(group, &shared_state);
```

流水线既可以是统一式的，也可以是分区式的。在统一式流水线中，所有参与的线程既是生产者又是消费者。在分区式流水线中，每个参与的线程要么是生产者要么是消费者，其角色在流水线对象的生命周期内不能改变。线程局部的

流水线不能是分区式的。要创建分区式流水线，我们需要向 cuda::make_pipeline() 提供生产者的数量或线程的角色。

```cpp
// 在块作用域下创建分区式流水线，其中只有线程 0 是
```

,→生产者

```cpp
constexpr auto scope = cuda::thread_scope_block;
constexpr auto stages_count = 2;
__shared__ cuda::pipeline_shared_state<scope, stages_count> shared_state;
auto thread_role = (group.thread_rank() == 0) ? cuda::pipeline_role::producer
```

,→: cuda::pipeline_role::consumer;

```cpp
auto pipeline = cuda::make_pipeline(group, &shared_state, thread_role);
```

为支持分区，共享的 cuda::pipeline 会引入额外的开销，其中包括每个阶段使用一组共享内存屏障进行同步。即使在流水线是统一式、本可以使用 __syncthreads() 的情况下，这些屏障仍会被使用。因此，在可能的情况下，优先使用线程局部流水线，以避免这些额外开销。


### 4.12.2 提交工作

向流水线阶段提交工作包括：

- 由一组生产者线程使用 pipeline. producer_acquire() 协作获取流水线头部。
- 向流水线头部提交异步操作，例如 memcpy_async。
- 使用 pipeline.producer_commit() 协作提交（推进）流水线头部。

如果所有资源都已被占用，pipeline.producer_acquire() 会阻塞生产者线程，直到消费者线程释放下一个流水线阶段的资源。


### 4.12.3 消费工作

消费先前已提交阶段的工作包括：

- 由一组消费者线程协作等待该阶段完成，例如使用 pipeline.consumer_wait() 在尾部（最老）阶段上等待。
- 使用 pipeline.consumer_release() 协作释放该阶段。

对于 cuda::pipeline<cuda:thread_scope_thread>，还可以使用友元函数 cuda::pipeline_consumer_wait_prior<N>() 来等待除最后 N 个阶段之外的所有阶段完成，这与原语 API 中的 __pipeline_wait_prior(N) 类似。


### 4.12.4 warp 纠缠

流水线机制由同一 warp 内的 CUDA 线程共享。这种共享会使提交的操作序列在一个 warp 内相互纠缠，在某些情况下会影响性能。提交。提交操作是合并执行的：对于所有调用提交操作的已收敛线程，流水线的序列只递增一次，并且它们提交的操作会被批量处理在一起。如果 warp 完全收敛，序列递增 1，所有提交的操作都会被批量放入流水线的同一阶段；如果 warp 完全发散，序列递增 32，所有提交的操作会分散到不同的阶段。

- 设 PB 为 warp 共享流水线的实际操作序列。PB = {BP0, BP1, BP2, …, BPL}
- 设 TB 为线程感知到的操作序列，就好像该序列仅因本线程调用提交操作而递增。TB = {BT0, BT1, BT2, …, BTL} pipeline::producer_commit() 的返回值取自线程感知到的批次序列。
- 线程感知序列中的某个索引，总是与实际 warp 共享序列中相同或更大的索引相对应。只有当所有提交操作都由完全收敛的线程发起时，两个序列才相等。BTn ≡ BPm，其中 n <= m

例如，当一个 warp 完全发散时：

- warp 共享流水线的实际序列为：PB = {0, 1, 2, 3, ..., 31}（PL=31）。
- 该 warp 中每个线程感知到的序列为：
- 线程 0：TB = {0}（TL=0）
- 线程 1：TB = {0}（TL=0）
- …
- 线程 31：TB = {0}（TL=0）

等待。CUDA 线程调用 pipeline::consumer_wait() 或 pipeline_consumer_wait_prior<N>() 来等待感知序列 TB 中的批次完成。注意 pipeline::consumer_wait() 等价于 pipeline_consumer_wait_prior<N>(), 其中 N = PL。wait prior 变体会等待实际序列中至少直到并包含 PL-N 的批次。由于 TL <= PL，等待直到并包含 PL-N 的批次也就包含了等待 TL-N 批次。因此，当 TL < PL 时，该线程会无意中额外等待一些更新的批次。在上面完全发散的极端 warp 示例中，每个线程都可能等待全部 32 个批次。

**注意**
建议由已收敛的线程调用 commit 操作，以免等待过久，方法是保持

线程感知到的批次序列与实际序列对齐。当这些操作之前的代码使线程发散时，应在调用 commit 操作之前通过 __syncwarp 重新收敛该 warp。


### 4.12.5 提前退出

当参与流水线的某个线程必须提前退出时，该线程必须先使用 cuda::pipeline::quit() 显式退出参与，然后才能退出。其余参与的线程可以正常地继续后续操作。


### 4.12.6 跟踪异步内存操作

下面的示例演示如何使用流水线跟踪复制操作，从而以异步内存复制的方式协作地把数据从全局内存复制到共享内存。每个线程使用自己的流水线，独立地提交内存复制，然后等待它们完成并消费数据。有关异步数据复制的更多细节，请参见第 3.2.5 节。


## CUDA C++ cuda::pipeline

```cpp
#include <cuda/pipeline>
__global__ void example_kernel(const float *in)
{
    constexpr int block_size = 128;
    __shared__ __align__(sizeof(float)) float buffer[4 * block_size];
    // 为每个线程创建统一式流水线
    cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_
```

,→pipeline();

```cpp
// 第一阶段的内存复制
pipeline.producer_acquire();
// 每个线程获取第一个块中的一个元素
cuda::memcpy_async(buffer, in, sizeof(float), pipeline);
pipeline.producer_commit();
// 第二阶段的内存复制
pipeline.producer_acquire();
// 每个线程获取第二个和第三个块中的一个元素
cuda::memcpy_async(buffer + block_size, in + block_size, sizeof(float),
```

,→pipeline);

```cpp
cuda::memcpy_async(buffer + 2 * block_size, in + 2 * block_size,
```

,→sizeof(float), pipeline);

```cpp
pipeline.producer_commit();
// 第三阶段的内存复制
pipeline.producer_acquire();
// 每个线程获取最后一个块中的一个元素
cuda::memcpy_async(buffer + 3 * block_size, in + 3 * block_size,
```

,→sizeof(float), pipeline);

```cpp
    pipeline.producer_commit();
    // 等待最老的阶段（等待第一阶段）
    pipeline.consumer_wait();
    pipeline.consumer_release();
    // __syncthreads();
    // 使用第一阶段的数据
    // 等待最老的阶段（等待第二阶段）
    pipeline.consumer_wait();
    pipeline.consumer_release();
    // __syncthreads();
    // 使用第二阶段的数据
    // 等待最老的阶段（等待第三阶段）
    pipeline.consumer_wait();
    pipeline.consumer_release();
    // __syncthreads();
    // 使用第三阶段的数据
}
```


## CUDA C 原语

```cpp
#include <cuda_pipeline.h>
__global__ void example_kernel(const float *in)
{
    constexpr int block_size = 128;
    __shared__ __align__(sizeof(float)) float buffer[4 * block_size];
    // 第一批内存复制
    // 每个线程获取第一个块中的一个元素
    __pipeline_memcpy_async(buffer, in, sizeof(float));
    __pipeline_commit();
    // 第二批内存复制
    // 每个线程获取第二个和第三个块中的一个元素
    __pipeline_memcpy_async(buffer + block_size, in + block_size,
```

,→sizeof(float));

```cpp
__pipeline_memcpy_async(buffer + 2 * block_size, in + 2 * block_size,
```

,→sizeof(float));

```cpp
__pipeline_commit();
// 第三批内存复制
// 每个线程获取最后一个块中的一个元素
__pipeline_memcpy_async(buffer + 3 * block_size, in + 3 * block_size,
```

,→sizeof(float));

```cpp
__pipeline_commit();
// 等待除最后两批内存复制之外的所有复制（等待
```

,→第一批）

```cpp
__pipeline_wait_prior(2);
// __syncthreads();
// 使用第一批的数据
// 等待除最后一批内存复制之外的所有复制（等待第二
```

,→批）

```cpp
    __pipeline_wait_prior(1);
    // __syncthreads();
    // 使用第二批的数据
    // 等待所有批次的内存复制（等待第三批）
    __pipeline_wait_prior(0);
    // __syncthreads();
    // 使用最后一批的数据
}
```


### 4.12.7 使用流水线的生产者-消费者模式

在第 4.11.7 节中，我们展示了如何对线程块进行空间划分，从而使用异步屏障实现生产者-消费者模式。借助 cuda::pipeline，可以用一个带分区、且每个数据缓冲区只有一个阶段的流水线来简化实现，而不必为每个缓冲区使用两个异步屏障。


## CUDA C++ cuda::pipeline

```cpp
#include <cuda/pipeline>
#include <cooperative_groups.h>
#pragma nv_diag_suppress static_var_with_dynamic_init
using pipeline = cuda::pipeline<cuda::thread_scope_block>;
__device__ void produce(pipeline &pipe, int num_stages, int stage, int num_
```

,→batches, int batch, float *buffer, int buffer_len, float *in, int N)

```cpp
{
  if (batch < num_batches)
  {
    pipe.producer_acquire();
    /* 使用异步内存复制把数据从 in(batch) 复制到
```

,→buffer(stage) */

```cpp
    pipe.producer_commit();
  }
}
__device__ void consume(pipeline &pipe, int num_stages, int stage, int num_
```

,→batches, int batch, float *buffer, int buffer_len, float *out, int N)

```cpp
{
  pipe.consumer_wait();
  /* 消费 buffer(stage) 并更新 out(batch) */
  pipe.consumer_release();
}
__global__ void producer_consumer_pattern(float *in, float *out, int N, int
```

,→buffer_len)

```cpp
{
  auto block = cooperative_groups::this_thread_block();
  /* 下面声明的共享内存缓冲区大小为 2 * buffer_len，
     这样我们就可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  const int num_batches = N / buffer_len;
  // 创建一个包含 2 个阶段的分区式流水线，其中一半线程是
```

,→生产者，另一半是消费者。

```cpp
constexpr auto scope = cuda::thread_scope_block;
constexpr int num_stages = 2;
cuda::std::size_t producer_count = block.size() / 2;
__shared__ cuda::pipeline_shared_state<scope, num_stages> shared_state;
pipeline pipe = cuda::make_pipeline(block, &shared_state, producer_count);
// 填充流水线
if (block.thread_rank() < producer_count)
{
  for (int s = 0; s < num_stages; ++s)
  {
    produce(pipe, num_stages, s, num_batches, s, buffer, buffer_len, in,
```

,→N);

```cpp
  }
}
// 处理各个批次
int stage = 0;
for (size_t b = 0; b < num_batches; ++b)
{
  if (block.thread_rank() < producer_count)
  {
    // 预取下一批
    produce(pipe, num_stages, stage, num_batches, b + num_stages, buffer,
```

,→buffer_len, in, N);

```cpp
}
else
{
  // 消费最老的一批
  consume(pipe, num_stages, stage, num_batches, b, buffer, buffer_len,
```

,→out, N);

```cpp
    }
    stage = (stage + 1) % num_stages;
  }
}
```

在本例中，我们把线程块中一半的线程用作生产者，另一半用作消费者。第一步是创建一个 cuda::pipeline 对象。由于我们希望一部分线程是生产者、另一部分是消费者，因此需要使用作用域为 cuda::thread_scope_block 的分区式流水线。分区式流水线需要一个 cuda::pipeline_shared_state 来协调参与的线程。我们为线程块作用域下的 2 阶段流水线初始化该状态，然后调用 cuda::make_pipeline()。接着，生产者线程通过把数据从 in 复制到 buffer 的异步复制来填充流水线。此时所有数据复制都处于在途状态。最后，在主循环中我们遍历所有数据批次，并根据线程是生产者还是消费者，要么为未来的批次再提交一次异步复制，要么消费当前批次。


## 4.13 异步数据复制

在第 3.2.5 节的基础上，本节为 GPU 内存层次结构内的异步数据移动提供了详细的指导和示例。内容包括：用于逐元素复制的 LDGSTS、用于批量（一维和多维）传输的 Tensor Memory Accelerator（TMA），以及用于从寄存器复制到分布式共享内存的 STAS，并展示这些机制如何与异步屏障和流水线集成。


### 4.13.1 使用 LDGSTS

许多 CUDA 应用需要在全局内存与共享内存之间频繁地移动数据。这通常涉及复制较小的数据元素或执行不规则的内存访问模式。LDGSTS（CC 8.0+，参见 PTX 文档）的主要目标是为较小的逐元素数据传输提供一种从全局内存到共享内存的高效异步数据传输机制，同时通过重叠执行更好地利用计算资源。尺寸。LDGSTS 支持复制 4、8 或 16 字节。复制 4 或 8 字节始终以所谓的 L1 ACCESS 模式进行，此时数据也会被缓存在 L1 中；而复制 16 字节则启用 L1 BYPASS 模式，此时 L1 不会受到污染。源和目标。LDGSTS 的异步复制操作唯一支持的方向是从全局内存到共享内存。指针需要根据所复制数据的大小对齐到 4、8 或 16 字节。当共享内存和全局内存的对齐均为 128 字节时可以获得最佳性能。异步性。使用 LDGSTS 的数据传输是异步的，被建模为异步线程操作（参见「异步线程与异步代理」）。这允许发起线程在硬件异步复制数据的同时继续计算。数据在实践中是否真正异步发生，取决于硬件实现，未来可能会有所变化。LDGSTS 必须在操作完成时提供信号。LDGSTS 可以使用共享内存屏障或流水线作为提供完成信号的机制。默认情况下，每个线程只等待自己的 LDGSTS 复制。因此，如果你使用 LDGSTS 预取某些要与其他线程共享的数据，则在与 LDGSTS 完成机制同步之后还需要 __syncthreads()。

**表 21：** 使用 LDGSTS 的异步复制及其可能的源和目标内存空间与完成机制。空白单元格表示不支持该源-目标组合。

| 方向 |  |  |  |
| --- | --- | --- | --- |
| 源 | 目标 | 完成机制 | API |
| global | global |  |  |
| shared::cta | global |  |  |
| global | shared::cta | 共享内存屏障,流水线 | cuda::memcpy_async, |
| global | shared::cluster |  |  |
| shared::cluster | shared::cta |  |  |
| shared::cta | shared::cta |  |  |

在接下来的小节中，我们将通过示例演示如何使用 LDGSTS，并解释不同 API 之间的差异。


#### 4.13.1.1 在条件代码中批量化加载

| 在这个模板示例中，线程块的第一个 warp 负责协作加载全部 |  |  |
| --- | --- | --- |
| 所需的数据，包括中心数据以及左侧和右侧的 halo 数据。使用同步复制时，由于代码的 |  |  |
| 条件性，编译器可能选择生成一系列 load-from-global |  |  |
| (LDG) store-to-shared (STS) 指令，而不是 3 条 LDG 后跟 3 条 STS，而后者才是 |  |  |
| 隐藏全局内存延迟、加载数据的最佳方式。 |  |  |
| __global__voidstencil_kernel(constfloat*left, |  |  |
| ,→float*right) |  |  |
| { |  |  |
|  | ∕∕ 左侧 halo（8 个元素）- 中心（32 个元素）- 右侧 halo（8 个元素） |  |
|  | __shared__floatbuffer[8+32+8]; |  |
|  | constinttid=threadIdx.x; |  |
|  | if | (tid<8) |
|  |  | buffer[tid] |
|  | }elseif |  |
|  |  | buffer[tid+16] |
|  | } |  |
|  | if | (tid<32) |
|  |  |  |
|  | } |  |
|  | __syncthreads(); |  |

```cpp
    // 计算模板
}
```

为确保数据以最优方式加载，我们可以把同步内存复制替换为异步复制，由后者直接把数据从全局内存加载到共享内存。这不仅通过把数据直接复制到共享内存减少了寄存器占用，还确保所有来自全局内存的加载都处于在途状态。


## CUDA C++ cuda::memcpy_async

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>
__global__ void stencil_kernel(const float *left, const float *center,
```

,→const float *right)

```cpp
{
    auto block = cooperative_groups::this_thread_block();
    auto thread = cooperative_groups::this_thread();
    using barrier_t = cuda::barrier<cuda::thread_scope_block>;
    __shared__ barrier_t barrier;
    __shared__ float buffer[8 + 32 + 8];
    // 初始化同步对象。
    if (block.thread_rank() == 0) {
        init(&barrier, block.size());
    }
    __syncthreads();
    // 版本 1：由各个线程发起复制。
    if (tid < 8) {
        cuda::memcpy_async(buffer + tid, left + tid, cuda::aligned_size_t<4>
```

,→(sizeof(float)), barrier); // 左侧 halo

```cpp
// 或 cuda::memcpy_async(thread, buffer + tid, left + tid,
```

,→cuda::aligned_size_t<4>(sizeof(float)), barrier);

```cpp
} else if (tid >= 32 - 8) {
    cuda::memcpy_async(buffer + tid + 16, right + tid, cuda::aligned_
```

,→size_t<4>(sizeof(float)), barrier); // 右侧 halo

```cpp
// 或 cuda::memcpy_async(thread, buffer + tid + 16, right + tid,
```

,→cuda::aligned_size_t<4>(sizeof(float)), barrier);

```cpp
}
if (tid < 32) {
    cuda::memcpy_async(buffer + 40, right + tid, cuda::aligned_size_t<4>
```

,→(sizeof(float)), barrier); // 中心

```cpp
// 或 cuda::memcpy_async(thread, buffer + 40, right + tid,
```

,→cuda::aligned_size_t<4>(sizeof(float)), barrier);

```cpp
}
// 版本 2：由所有线程协作发起复制。
cuda::memcpy_async(block, buffer, left, cuda::aligned_size_t<4>(8 *
```

,→sizeof(float)), barrier); // 左侧 halo

```cpp
cuda::memcpy_async(block, buffer + 8, center, cuda::aligned_size_t<4>
```

,→(32 * sizeof(float)), barrier); // 中心

```cpp
cuda::memcpy_async(block, buffer + 40, right, cuda::aligned_size_t<4>(8
```

,→* sizeof(float)), barrier); // 右侧 halo

```cpp
    // 等待所有复制完成。
    barrier.arrive_and_wait();
    __syncthreads();
    // 计算模板
}
```


## CUDA C++ cooperative_groups::memcpy_async

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
namespace cg = cooperative_groups;
__global__ void stencil_kernel(const float *left, const float *center,
```

,→const float *right)

```cpp
{
    cg::thread_block block = cg::this_thread_block();
    // 左侧 halo（8 个元素）- 中心（32 个元素）- 右侧 halo（8
```

,→个元素）。

```cpp
__shared__ float buffer[8 + 32 + 8];
// 由所有线程协作发起复制。
cg::memcpy_async(block, buffer, left, 8 * sizeof(float)); // 左侧 halo
cg::memcpy_async(block, buffer + 8, center, 32 * sizeof(float)); //
```

,→中心

```cpp
cg::memcpy_async(block, buffer + 40, right, 8 * sizeof(float)); //
```

,→右侧 halo

```cpp
    cg::wait(block); // 等待所有复制完成。
    __syncthreads();
    // 计算模板。
}
```


## CUDA C 原语

```cpp
#include <cuda_pipeline.h>
__global__ void stencil_kernel(const float *left, const float *center,
```

,→const float *right)

```cpp
{
    // 左侧 halo（8 个元素）- 中心（32 个元素）- 右侧 halo（8
```

,→个元素）。

```cpp
__shared__ float buffer[8 + 32 + 8];
const int tid = threadIdx.x;
if (tid < 8) {
    __pipeline_memcpy_async(buffer + tid, left + tid, sizeof(float)); //
```

,→ 左侧 halo

```cpp
} else if (tid >= 32 - 8) {
    __pipeline_memcpy_async(buffer + tid + 16, right + tid,
```

,→sizeof(float)); // 右侧 halo

```cpp
}
if (tid < 32) {
    __pipeline_memcpy_async(buffer + tid + 8, center + tid,
```

,→sizeof(float)); // 中心

```cpp
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    // 计算模板。
}
```

面向 cuda::barrier 的 cuda::memcpy_async 重载支持使用异步屏障来同步异步数据传输。该重载的执行方式如同复制操作由另一个绑定到该屏障的线程来完成：在创建时递增当前阶段的预期计数，在复制操作完成时递减该计数，从而只有当参与该屏障的所有线程都已到达、且绑定到屏障当前阶段的所有 memcpy_async 都已完成时，屏障的该阶段才会推进。我们使用的是块级别的屏障，块中所有线程都参与其中；由于各阶段之间我们不执行任何工作，因此用 arrive_and_wait 把屏障上的到达和等待合并起来。注意，我们可以使用线程级复制（版本 1）或协作式复制（版本 2）来达到相同效果。在版本 2 中，API 会自动处理底层的复制方式。在两个版本中，我们都使用 cuda::aligned_size_t<4>() 告知编译器数据按 4 字节对齐，且待复制数据的大小是 4 的倍数，从而能够使用 LDGSTS。注意，为了与 cuda::barrier 互操作，这里使用的是来自 cuda/barrier 头文件的 cuda::memcpy_async。cooperative_groups::memcpy_async 的实现在块内所有线程之间协作协调内存传输，但它用 cg::wait(block) 来同步完成情况，而不是使用显式的屏障操作。基于底层原语的实现使用 __pipeline_memcpy_async() 发起逐元素的内存传输，使用 __pipeline_commit() 提交这批复制，并使用 __pipeline_wait_prior(0) 等待流水线中的所有操作完成。这提供了

与更高层的 API 相比，这种方式以更冗长的代码为代价提供了最直接的控制。它还确保了底层会使用 LDGSTS，而更高层的 API 并不保证这一点。

**注意**

在本例中，cooperative_groups::memcpy_async API 的效率低于其他 API，因为它在每次复制操作启动时都会立即提交该复制操作，从而无法像其他 API 那样优化为在单次 commit 操作之前批量提交多个复制操作。


#### 4.13.1.2 预取数据

在本例中，我们将演示如何使用异步数据复制把数据从全局内存预取到共享内存。在迭代式的「复制与计算」模式中，这可以用当前迭代的计算来掩盖未来迭代的数据传输延迟，从而有可能增加在途字节数。

## CUDA C++ cuda::memcpy_async

```cpp
#include <cooperative_groups.h>
#include <cuda/pipeline>
template <size_t num_stages = 2 /* 具有 num_stages 个阶段的流水线 */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_
```

,→t size, size_t batch_size) {

```cpp
auto grid = cooperative_groups::this_grid();
auto block = cooperative_groups::this_thread_block();
auto thread = cooperative_groups::this_thread();
assert(size == batch_size * grid.size()); // 假定输入大小符合
```

,→batch_size * grid_size

```cpp
extern __shared__ int shared[]; // num_stages * block.size() *
```

,→sizeof(int) 字节

```cpp
size_t shared_offset[num_stages];
for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.
```

,→size();

```cpp
cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_
```

,→pipeline();

```cpp
auto block_batch = [&](size_t batch) -> int {
    return block.group_index().x * block.size() + grid.size() * batch;
};
// 用最初的 ``num_stages`` 个批次填充流水线。
for (int s = 0; s < num_stages; ++s) {
    pipeline.producer_acquire();
    cuda::memcpy_async(shared + shared_offset[s] + tid, global_in +
```

,→block_batch(s) + tid, cuda::aligned_size_t<4>(sizeof(int)), pipeline);

```cpp
    pipeline.producer_commit();
}
int stage = 0;
// compute_batch: 要处理的下一个批次
// fetch_batch: 要从全局内存取回的下一个批次
for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch
```

,→< batch_size; ++compute_batch, ++fetch_batch) {

```cpp
// 等待第一个请求的阶段完成。
constexpr size_t pending_batches = num_stages - 1;
cuda::pipeline_consumer_wait_prior<pending_batches>(pipeline);
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 对当前批次进行计算
compute(global_out + block_batch(compute_batch) + tid, shared +
```

,→shared_offset[stage] + tid);

```cpp
// 释放当前阶段。
pipeline.consumer_release();
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 领先当前计算批次 ``num_stages`` 个阶段加载将来阶段。
pipeline.producer_acquire();
if (fetch_batch < batch_size) {
    cuda::memcpy_async(shared + shared_offset[stage] + tid, global_
```

,→in + block_batch(fetch_batch) + tid, cuda::aligned_size_t<4>(sizeof(int)),

,→ pipeline);

```cpp
        }
        pipeline.producer_commit();
        stage = (stage + 1) % num_stages;
    }
}
```


## CUDA C++ cooperative_groups::memcpy_async

```cpp
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>
namespace cg = cooperative_groups;
template <size_t num_stages = 2 /* 具有 num_stages 个阶段的流水线 */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_
```

,→t size, size_t batch_size) {

```cpp
auto grid = cooperative_groups::this_grid();
auto block = cooperative_groups::this_thread_block();
assert(size == batch_size * grid.size()); // 假定输入大小符合
```

,→batch_size * grid_size

```cpp
extern __shared__ int shared[]; // num_stages * block.size() *
```

,→sizeof(int) 字节

```cpp
size_t shared_offset[num_stages];
for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.
```

,→size();

```cpp
cuda::pipeline<cuda::thread_scope_thread> pipeline = cuda::make_
```

,→pipeline();

```cpp
auto block_batch = [&](size_t batch) -> int {
    return block.group_index().x * block.size() + grid.size() * batch;
};
// 用最初的 ``num_stages`` 个批次填充流水线。
for (int s = 0; s < num_stages; ++s) {
    size_t block_batch_idx = block_batch(s);
    cg::memcpy_async(block, shared + shared_offset[s], global_in +
```

,→block_batch_idx, cuda::aligned_size_t<4>(sizeof(int));

```cpp
}
int stage = 0;
// compute_batch: 要处理的下一个批次
// fetch_batch: 要从全局内存取回的下一个批次
for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch
```

,→< batch_size; ++compute_batch, ++fetch_batch) {

```cpp
// 等待第一个请求的阶段完成。
size_t pending_batches = (fetch_batch < batch_size - num_stages) ?
```

,→num_stages - 1 : batch_size - fetch_batch - 1;

```cpp
cg::wait_prior(pending_batches);
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 对当前批次进行计算。
compute(global_out + block_batch(compute_batch) + tid, shared +
```

,→shared_offset[stage] + tid);

```cpp
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 领先当前计算批次 ``num_stages`` 个阶段加载将来阶段。
size_t fetch_batch_idx = block_batch(fetch_batch);
if (fetch_batch < batch_size) {
    cg::memcpy_async(block, shared + shared_offset[stage], global_
```

,→in + block_batch(fetch_batch), cuda::aligned_size_t<4>(sizeof(int)) *

,→block.size());

```cpp
        }
        stage = (stage + 1) % num_stages;
    }
}
```


## CUDA C 原语

```cpp
#include <cooperative_groups.h>
#include <cuda_awbarrier_primitives.h>
template <size_t num_stages = 2 /* 具有 num_stages 个阶段的流水线 */>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_
```

,→t size, size_t batch_size) {

```cpp
auto grid = cooperative_groups::this_grid();
auto block = cooperative_groups::this_thread_block();
assert(size == batch_size * grid.size()); // 假定输入大小符合
```

,→batch_size * grid_size

```cpp
extern __shared__ int shared[]; // num_stages * block.size() *
```

,→sizeof(int) 字节

```cpp
size_t shared_offset[num_stages];
for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.
```

,→size();

```cpp
auto block_batch = [&](size_t batch) -> int {
    return block.group_index().x * block.size() + grid.size() * batch;
};
// 用最初的 ``num_stages`` 个批次填充流水线。
for (int s = 0; s < num_stages; ++s) {
    __pipeline_memcpy_async(shared + shared_offset[s] + tid, global_in
```

,→+ block_batch(s)+ tid, cuda::aligned_size_t<4>(sizeof(int)));

```cpp
    __pipeline_commit();
}
// compute_batch: 要处理的下一个批次
// fetch_batch: 要从全局内存取回的下一个批次
for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch
```

,→< batch_size; ++compute_batch, ++fetch_batch) {

```cpp
// 等待第一个请求的阶段完成。
constexpr size_t pending_batches = num_stages - 1;
__pipeline_wait_prior<pending_batches>();
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 对当前批次进行计算。
compute(global_out + block_batch(compute_batch) + tid, shared +
```

,→shared_offset[stage] + tid);

```cpp
__syncthreads(); // 若每个线程只处理它自己
```

,→拷贝的数据则不需要。

```cpp
// 领先当前计算批次 ``num_stages`` 个阶段加载将来阶段。
if (fetch_batch < batch_size) {
    __pipeline_memcpy_async(shared + shared_offset[stage] + tid,
```

,→global_in + block_batch(fetch_batch) + tid, cuda::aligned_size_t<4>

,→(sizeof(int)));

```cpp
        }
        __pipeline_commit();
        stage = (stage + 1) % num_stages;
    }
}
```

cuda::memcpy_async 实现演示了使用 cuda::pipeline（见「流水线」）与 cuda::memcpy_async 的多阶段数据预取。它：

- 初始化对线程局部的流水线。
- 通过调度 num_stages 次 memcpy_async 操作来启动流水线。
- 循环遍历所有批次：它阻塞所有线程以等待当前批次完成，然后对当前批次执行计算，最后若还有下一次 memcpy_async 则调度它。

cooperative_groups::memcpy_async 实现演示了使用 cooperative_groups::memcpy_async 的多阶段数据预取。与前一实现的主要区别在于我们不使用流水线对象，而是依赖 cooperative_groups::memcpy_async 在底层按阶段调度内存传输。CUDA C 原语实现以与第一种相当类似的方式演示了使用底层原语的多阶段数据预取。本示例中实现高效代码生成的一个重要细节是即使没有更多批次可取回，也要在流水线中保持 num_stages 个批次。这通过即使没有更多批次可取回也向流水线提交（pipeline.producer_commit() 或 __pipeline_commit()）来完成。请注意，协作组 API 无法做到这一点，因为我们无法访问内部流水线。


#### 4.13.1.3 通过 Warp 特化实现的生产者-消费者模式

在本示例中，我们将演示如何实现生产者-消费者模式：单个 warp 特化为生产者，执行从全局内存到共享内存的异步数据拷贝，而其余 warp 从共享内存消费数据并执行计算。为使生产者与消费者线程之间能够并发，我们在共享内存中使用双缓冲。当消费者 warp 在一个缓冲区中处理数据时，生产者 warp 异步地将下一批数据取入另一个缓冲区。


## CUDA C++ cuda::memcpy_async

```cpp
#include <cooperative_groups.h>
#include <cuda/pipeline>
#pragma nv_diag_suppress static_var_with_dynamic_init
using pipeline = cuda::pipeline<cuda::thread_scope_block>;
__device__ void produce(pipeline &pipe, int num_stages, int stage, int num_
```

,→batches, int batch, float *buffer, int buffer_len, float *in, int N)

```cpp
{
  if (batch < num_batches)
  {
    pipe.producer_acquire();
    /* 使用异步内存拷贝将数据从 in(batch) 拷贝到 buffer(stage)
```

,→拷贝 */

```cpp
cuda::memcpy_async(buffer + stage * buffer_len + threadIdx.x, in +
```

,→batch * buffer_len + threadIdx.x, cuda::aligned_size_t<4>(sizeof(float)),

,→pipe);

```cpp
    pipe.producer_commit();
  }
}
__device__ void consume(pipeline &pipe, int num_stages, int stage, int num_
```

,→batches, int batch, float *buffer, int buffer_len, float *out, int N)

```cpp
{
  pipe.consumer_wait();
  /* 消费 buffer(stage) 并更新 out(batch) */
  pipe.consumer_release();
}
__global__ void producer_consumer_pattern(float *in, float *out, int N, int
```

,→buffer_len)

```cpp
{
  auto block = cooperative_groups::this_thread_block();
  constexpr int warpSize = 32;
  /* 下方声明的共享内存缓冲区大小为 2 * buffer_len
     以便我们可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  const int num_batches = N / buffer_len;
  // 创建具有 2 个阶段的分区流水线，其中第一个 warp 是
```

,→生产者，其他 warp 是消费者。

```cpp
constexpr auto scope = cuda::thread_scope_block;
constexpr int num_stages = 2;
cuda::std::size_t producer_count = warpSize;
__shared__ cuda::pipeline_shared_state<scope, num_stages> shared_state;
pipeline pipe = cuda::make_pipeline(block, &shared_state, producer_count);
// 生产者填充流水线
if (block.thread_rank() < producer_count)
  for (int s = 0; s < num_stages; ++s)
    produce(pipe, num_stages, s, num_batches, s, buffer, buffer_len, in,
```

,→N);

```cpp
// 处理各个批次
int stage = 0;
for (size_t b = 0; b < num_batches; ++b)
{
  if (block.thread_rank() < producer_count)
  {
    // 生产者预取下一批次
    produce(pipe, num_stages, stage, num_batches, b + num_stages, buffer,
```

,→buffer_len, in, N);

```cpp
}
else
{
  // 消费者消费最旧的批次
  consume(pipe, num_stages, stage, num_batches, b, buffer, buffer_len,
```

,→out, N);

```cpp
    }
    stage = (stage + 1) % num_stages;
  }
}
```


## CUDA C 原语

```cpp
#include <cooperative_groups.h>
#include <cuda_awbarrier_primitives.h>
__device__ void produce(__mbarrier_t ready[], __mbarrier_t filled[], float
```

,→*buffer, int buffer_len, float *in, int N)

```cpp
{
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token = __mbarrier_arrive(&ready[i % 2]); /* 等待
```

,→buffer_(i%2) 准备好被填充 */

```cpp
while(!__mbarrier_try_wait(&ready[i % 2], token, 1000)) {}
/* 生产，即填充 buffer_(i%2) */
__pipeline_memcpy_async(buffer + i * buffer_len + threadIdx.x, in + i *
```

,→buffer_len + threadIdx.x, cuda::aligned_size_t<4>(sizeof(float)));

```cpp
    __pipeline_arrive_on(filled[i % 2]);
    __mbarrier_arrive(filled[i % 2]); /* buffer_(i%2) 已填充 */
  }
}
__device__ void consume(__mbarrier_t ready[], __mbarrier_t filled[], float
```

,→*buffer, int buffer_len, float *out, int N)

```cpp
{
  __mbarrier_arrive(&ready[0]); /* buffer_0 准备好进行初始填充 */
  __mbarrier_arrive(&ready[1]); /* buffer_1 准备好进行初始填充 */
  for (int i = 0; i < N / buffer_len; ++i)
  {
    __mbarrier_token_t token = __mbarrier_arrive(&filled[i % 2]);
    while(!__mbarrier_try_wait(&filled[i % 2], token, 1000)) {}
    /* 消费 buffer_(i%2) */
    __mbarrier_arrive(&ready[i % 2]); /* buffer_(i%2) 准备好被重新
```

,→填充 */

```cpp
  }
}
__global__ void producer_consumer_pattern(int N, float *in, float *out, int
```

,→buffer_len)

```cpp
{
  /* 下方声明的共享内存缓冲区大小为 2 * buffer_len
     以便我们可以在两个缓冲区之间交替工作。
     buffer_0 = buffer 且 buffer_1 = buffer + buffer_len */
  __shared__ extern float buffer[];
  /* bar[0] 与 bar[1] 跟踪缓冲区 buffer_0 与 buffer_1 是否准备好被
```

,→填充，

```cpp
而 bar[2] 与 bar[3] 分别跟踪缓冲区 buffer_0 与 buffer_1 是否
```

,→已填入 */

```cpp
  __shared__ __mbarrier_t bar[4];
  // 初始化屏障
  auto block = cooperative_groups::this_thread_block();
  if (block.thread_rank() < 4)
    __mbarrier_init(bar + block.thread_rank(), block.size());
  __syncthreads();
  if (block.thread_rank() < warpSize)
    produce(bar, bar + 2, buffer, buffer_len, in, N);
  else
    consume(bar, bar + 2, buffer, buffer_len, out, N);
}
```

cuda::memcpy_async 实现演示了抽象级别最高的 API，使用 cuda::memcpy_async 与具有 2 个阶段的 cuda::pipeline。它使用分区流水线（见「流水线」），其中第一个 warp 充当生产者，其余 warp 充当消费者。生产者最初填充两个流水线阶段。然后，在主处理循环中，当消费者处理当前批次时，生产者为将来的批次取回数据，从而维持稳定的工作流。基于原语的 CUDA C 原语实现将 __pipeline_memcpy_async() 与共享内存屏障结合作为完成机制，以协调异步内存传输。__pipeline_arrive_on() 函数将内存拷贝与屏障关联。它将屏障到达计数加一，当排在它之前的所有异步操作都完成后，到达计数会自动减一，因此对到达计数的净效果为零。因此，我们还需要用 __mbarrier_arrive() 显式到达屏障。


### 4.13.2 使用张量内存加速器（TMA）

许多应用程序需要在全局内存与其他位置之间移动大量数据。通常，数据在全局内存中布置为具有非顺序数据访问模式的多维数组。为减少全局内存访问，会在用于计算之前将此类数组的子 tile 拷贝到共享内存。加载与存储涉及可能易错且重复的地址计算。为卸载这些计算，计算能力 9.0（Hopper）及更高版本（见 PTX 文档）具有张量内存加速器（TMA）。TMA 的主要目标是为多维数组提供从全局内存到共享内存的高效数据传输机制。命名。张量内存加速器（TMA）是用于指称本节所述特性的宽泛术语。为了前向兼容并减少与 PTX ISA 的差异，本节正文将 TMA 操作称为批量异步拷贝或批量张量异步拷贝，具体取决于所用拷贝的特定类型。使用“批量”一词是为了将这些操作与上一节所述的异步内存操作相对比。维度。TMA 支持拷贝一维与多维数组（最多 5 维）。一维连续数组的批量异步拷贝编程模型不同于多维数组的批量张量异步拷贝编程模型。要对多维数组执行批量张量异步拷贝，硬件需要张量图（tensor map）。该对象描述多维数组在全局内存与共享内存中的布局。张量图通常在主机上使用 cuTensorMapEncode API 创建，然后作为带有 __grid_constant__ 注解的 const 核函数参数从主机传输到设备（见 __grid_constant__ 参数）。张量图作为带有 __grid_constant__ 注解的 const 核函数参数从主机传输到设备，并可在设备上用于在共享内存与全局内存之间拷贝一个数据 tile。相比之下，对连续一维数组执行批量异步拷贝不需要张量图：它可以在设备上用指针与大小参数执行。源与目标。TMA 操作的源与目标地址可以在共享内存或全局内存中。这些操作可以从全局内存读取数据到共享内存、从共享内存写入数据到全局内存，还可以从共享内存拷贝到同一集群中另一个块的分布式共享内存。此外，在集群中时，可以将批量异步张量操作指定为组播。在这种情况下，数据可以从全局内存传输到集群内多个块的共享内存。组播特性针对对本设备全局内存的访问进行了优化——也就是说，不是针对通过 NVLink 来自对等设备的访问——以及针对 PTX 组播 Target ISA notes 中记载的某些数据中心 GPU 目标架构。在其他目标上其性能可能显著降低。因此，建议仅将其用于访问本地 GPU 上的全局内存，并且仅在 PTX 组播 Target ISA notes 所述推荐计算能力的 GPU 上使用。

异步性。使用 TMA 的数据传输是异步的，并建模为 async proxy 操作（见 Async Thread and Async Proxy）。这允许发起线程在硬件异步拷贝数据的同时继续计算。数据传输在实践中是否异步发生取决于硬件实现，并可能在将来发生变化。批量异步操作可以使用几种完成机制来发信号表示它们已完成。当操作从全局内存读取到共享内存时，块中的任何线程都可以通过等待共享内存屏障来等待数据在共享内存中可读。当批量异步操作从共享内存向全局内存或分布式共享内存写入数据时，只有发起线程可以等待该操作完成。这通过基于批量异步组的完成机制来实现。描述完成机制的表格见下方以及 PTX ISA。在计算能力 10.7 的设备上，从全局内存到共享内存的批量异步拷贝可以检查所拷贝数据中的哨兵值，并通过共享内存屏障报告结果（见第 4.6.3 节）。

**表 22：** 使用 TMA 的异步拷贝，以及可能的源和目标存储空间与完成机制。空单元格表示不支持该源-目标组合。

| 方向 |  | 异步拷贝（TMA，CC 9.0+） |
| --- | --- | --- |
| 源 | 目标 | 完成机制 |
| global | global |  |
| shared::cta | global | 批量异步组 |
| global | shared::cta | 共享内存屏障 |
| global | shared::cluster | 共享内存屏障（组播） |
| shared::cta | shared::cluster | 共享内存屏障 |
| shared::cta | shared::cta |  |


#### 4.13.2.1 使用 TMA 传输一维数组

下表汇总了批量异步 TMA 可能的源和目标存储空间与完成机制，以及公开它们的 API。

**表 23：** 使用批量异步 TMA 的异步拷贝，以及可能的源和目标存储空间与完成机制。空单元格表示不支持该源-目标组合。

|  |  |  |  |
| --- | --- | --- | --- |
| 源 | 目标 | 完成机制 | API |
| global | global |  |  |
|  |  | 批量异步组 | cuda::ptx::cp_async_bulk |
| global | shared::cta | 共享内存屏障 | cuda::memcpy_async,cuda::device::memcpy_async_tx,cuda::ptx::cp_async_bulk |
| global |  | 共享内存屏障 | cuda::ptx::cp_async_bulk |
|  |  | 共享内存屏障 | cuda::ptx::cp_async_bulk |
|  |  |  |  |

某些功能需要内联 PTX，目前通过 CUDA Standard C++ 库中的 cuda::ptx 命名空间提供。这些包装器的可用性可用下列代码检查：

```cpp
#if defined(__CUDA_MINIMUM_ARCH__) && __CUDA_MINIMUM_ARCH__ < 900
static_assert(false, "Device code is being compiled with older architectures
```

,→that are incompatible with TMA.");

```cpp
#endif // __CUDA_MINIMUM_ARCH__
```

请注意，若源与目标地址按 16 字节对齐且大小为 16 字节的倍数，则 cuda::memcpy_async 会使用 TMA，否则回退到同步拷贝。另一方面，cuda::device::memcpy_async_tx 与 cuda::ptx::cp_async_bulk 始终使用 TMA，若不满足要求将导致未定义行为。下面我们通过一个示例演示如何使用批量异步拷贝。该示例对一维数组进行读-修改-写。核函数经历下列步骤：

1. 初始化共享内存屏障，作为批量异步拷贝的完成机制

从全局内存到共享内存。

2. 发起从全局内存到共享内存的一块内存拷贝。

3. 到达并等待共享内存屏障以完成拷贝。

4. 递增共享内存缓冲区的值。

5. 使用代理栅栏确保共享内存写入（generic proxy）对随后的批量异步拷贝（async proxy）可见。

6. 发起将共享内存中的缓冲区拷贝到全局内存的批量异步拷贝。

7. 等待批量异步拷贝完成对共享内存的读取。

```cpp
#include <cuda/barrier>
#include <cuda/ptx>
using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace ptx = cuda::ptx;
static constexpr size_t buf_len = 1024;
__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); //
```

,→从 lane 0 广播。

```cpp
return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // 选出
```

,→warp 0 中的一个领导线程。

```cpp
}
__global__ void add_one_kernel(int* data, size_t offset)
{
  // 共享内存缓冲区。批量操作的目标共享内存缓冲区
  // 应按 16 字节对齐。
  __shared__ alignas(16) int smem_data[buf_len];
  // 1. 用参与屏障的线程数初始化共享内存屏障。
```

,→

```cpp
#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ barrier bar;
if (threadIdx.x == 0) {
  init(&bar, blockDim.x);
}
__syncthreads();
// 2. 从单个线程发起 TMA 传输以将全局内存拷贝到共享内存。
```

,→

```cpp
if (is_elected()) {
  // 启动异步拷贝并告知期望到来的字节数
```

,→（事务计数）。

```cpp
// 版本 1：cuda::memcpy_async
cuda::memcpy_async(
    smem_data, data + offset,
    cuda::aligned_size_t<16>(sizeof(smem_data)),
    bar);
// 版本 2：cuda::device::memcpy_async_tx
// cuda::device::memcpy_async_tx(
// smem_data, data + offset,
// cuda::aligned_size_t<16>(sizeof(smem_data)),
// bar);
// cuda::device::barrier_expect_tx(
// cuda::device::barrier_native_handle(bar),
// sizeof(smem_data));
```

```cpp
    // 版本 3：cuda::ptx::cp_async_bulk
    // ptx::cp_async_bulk(
    // ptx::space_shared, ptx::space_global,
    // smem_data, data + offset,
    // sizeof(smem_data),
    // cuda::device::barrier_native_handle(bar));
    // cuda::device::barrier_expect_tx(
    // cuda::device::barrier_native_handle(bar),
    // sizeof(smem_data));
  }
  // 3a. 所有线程到达屏障。
  barrier::arrival_token token = bar.arrive();
  // 3b. 等待数据到达。
  bar.wait(std::move(token));
  // 4. 计算 saxpy 并写回共享内存。
  for (int i = threadIdx.x; i < buf_len; i += blockDim.x) {
    smem_data[i] += 1;
  }
  // 5. 等待共享内存写入对 TMA 引擎可见。
  ptx::fence_proxy_async(ptx::space_shared);
  __syncthreads();
  // 在 syncthreads 之后，所有线程的写入对 TMA 引擎可见。
  // 6. 发起 TMA 传输以将共享内存拷贝到全局内存。
  if (is_elected()) {
    ptx::cp_async_bulk(
        ptx::space_global, ptx::space_shared,
        data + offset, smem_data, sizeof(smem_data));
    // 7. 等待 TMA 传输完成对共享内存的读取。
    // 从先前的批量拷贝操作创建一个“批量异步组”。
    ptx::cp_async_bulk_commit_group();
    // 等待该组完成从共享内存的读取。
    ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
  }
}
```

屏障初始化。屏障用参与该块的线程数初始化。因此，只有当所有线程都到达此屏障时，屏障才会翻转。共享内存屏障在「共享内存屏障」中有更详细的描述。TMA 读取。批量异步拷贝指令指示硬件将一大块数据拷贝到共享内存，并在完成读取后更新共享内存屏障的事务计数。一般而言，发出尽可能少且尺寸尽可能大的批量拷贝会带来最佳性能。因为拷贝可以由硬件异步执行，所以没有必要将拷贝拆成更小的块。发起批量异步拷贝操作的线程还告诉屏障期望到达多少事务（tx）。在本例中，事务以字节计。这由 cuda::memcpy_async 自动执行，但

cuda::device::memcpy_async_tx 与 cuda::ptx::cp_async_bulk 不会，之后我们需要显式调用 cuda::ptx::mbarrier_expect_tx。若多个线程更新事务计数，期望事务计数将是各次更新之和。只有当所有线程都已到达且所有字节都已到达时，屏障才会翻转。一旦屏障翻转，这些字节就可以安全地从共享内存读取，既可由线程读取，也可由随后的批量异步拷贝读取。关于屏障事务记账的更多信息见「跟踪异步内存操作」。屏障等待。使用令牌通过 bar.wait() 等待屏障翻转。使用屏障的显式阶段跟踪可能更高效（见「显式阶段跟踪」）。SMEM 写入与同步。对缓冲区值的递增会读写共享内存。为使写入对随后的批量异步拷贝可见，使用 cuda::ptx::fence_proxy_async 函数。这会将共享内存写入排在随后通过 async proxy 读取的批量异步拷贝操作之前。因此每个线程首先通过 cuda::ptx::fence_proxy_async 在 async proxy 中对共享内存中的对象写入排序，并且所有线程的这些操作通过 __syncthreads() 排在线程 0 执行的异步操作之前。TMA 写入与同步。从共享内存到全局内存的写入同样由单个线程发起。写入的完成不由共享内存屏障跟踪。而是使用线程局部机制。多次写入可以批处理到所谓的批量异步组中。之后，线程可以等待该组中的所有操作完成从共享内存的读取（如上代码所示），或完成向全局内存的写入，从而使写入对发起线程可见。更多信息请参阅 PTX ISA 关于 cp.async.bulk.wait_group 的文档。请注意，批量异步与非批量异步拷贝指令具有不同的异步组：同时存在 cp.async.wait_group 与 cp.async.bulk.wait_group 指令。

**注意**
建议由块中的单个线程发起 TMA 操作。虽然使用 if (threadIdx.x == 0) 看似足够，但编译器无法验证确实只有一个

线程在发起拷贝，并可能插入遍历所有活动线程的剥离循环，从而导致 warp 串行化并降低性能。为防止这种情况，我们定义了 is_elected() 辅助函数，它使用 cuda::ptx::elect_sync 从 warp 0 中选出一个线程——这对编译器是已知的——来执行拷贝，从而允许生成更高效的代码。或者，可以用 cooperative_groups::invoke_one 达到相同效果。批量异步指令对其源与目标地址有特定的对齐要求。更多信息见下表。

**表 24：** 一维批量异步操作的对齐要求。

| 地址 / 大小 | 对齐 |
| --- | --- |
| 全局内存地址 | 必须按 16 字节对齐。 |
| 共享内存地址 | 必须按 16 字节对齐。 |
| 共享内存屏障地址 | 必须按 8 字节对齐（这由 cuda::barrier 保证）。 |
| 传输大小 | 必须是 16 字节的倍数。 |


#### 4.13.2.1.1 预取数据

在本示例中，我们将演示如何使用 TMA 从全局内存向共享内存预取数据。在迭代的拷贝与计算模式中，这允许用当前迭代的计算隐藏将来迭代的数据传输延迟，从而可能增加 in-flight 字节数。

## CUDA C++ cuda::device::memcpy_async_tx

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/ptx>
namespace ptx = cuda::ptx;
namespace cg = cooperative_groups;
__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); //
```

,→从 lane 0 广播。

```cpp
return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // 选出
```

,→warp 0 中的一个领导线程。

```cpp
}
template <int block_size, int num_stages>
__global__ void prefetch_kernel(int* global_out, int const* global_in, size_
```

,→t size, size_t batch_size) {

```cpp
auto grid = cg::this_grid();
auto block = cg::this_thread_block();
const int tid = threadIdx.x;
assert(size == batch_size * grid.size()); // 假定输入大小符合
```

,→batch_size * grid_size

```cpp
// 1. 初始化阶段
__shared__ int shared[num_stages * block_size];
size_t shared_offset[num_stages];
for (int s = 0; s < num_stages; ++s) shared_offset[s] = s * block.
```

,→size();

```cpp
auto block_batch = [&](size_t batch) -> int {
    return block.group_index().x * block.size() + grid.size() * batch;
};
// 以如下线程数量来初始化共享内存屏障：
```

,→参与屏障的线程数。

```cpp
// 我们将对屏障使用显式的阶段跟踪，这使我们
```

,→能够只有一个

```cpp
// 线程到达屏障来设置事务计数，而其他
```

,→线程等待

```cpp
// 基于奇偶性的阶段翻转。
#pragma nv_diag_suppress static_var_with_dynamic_init
__shared__ cuda::barrier<cuda::thread_scope_block> bar[num_stages];
if (tid == 0) {
    #pragma unroll num_stages
    for (int i = 0; i < num_stages; i++) {
        init(&bar[i], 1);
    }
}
__syncthreads();
// 用最初的 ``num_stages`` 个批次填充流水线。
if (is_elected()) {
    size_t num_bytes = block_size * sizeof(int);
    #pragma unroll num_stages
    for (int s = 0; s < num_stages; ++s) {
        cuda::device::memcpy_async_tx(&shared[shared_offset[s]], &
```

,→global_in[block_batch(s)], cuda::aligned_size_t<16>(num_bytes), bar[s]);

```cpp
        (void)cuda::device::barrier_arrive_tx(bar[s], 1, num_bytes);
    }
}
// 2. 主处理循环。
// compute_batch: 要处理的下一个批次。
// fetch_batch: 要从全局内存取回的下一个批次。
int stage = 0; // 当前在共享内存缓冲区中的阶段。
uint32_t parity = 0; // 屏障奇偶性
for (size_t compute_batch = 0, fetch_batch = num_stages; compute_batch
```

,→< batch_size; ++compute_batch, ++fetch_batch) {

```cpp
// (a) 等待当前批次。
while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_
```

,→cta, cuda::device::barrier_native_handle(bar[stage]), parity)) {}

```cpp
// (b) 对当前批次进行计算。
compute(global_out + block_batch(compute_batch) + tid, shared +
```

,→shared_offset[stage] + tid);

```cpp
__syncthreads();
// (c) 领先当前计算批次 ``num_stages`` 个阶段加载下一批。
if (is_elected() && fetch_batch < batch_size) {
    size_t num_bytes = block_size * sizeof(int);
    cuda::device::memcpy_async_tx(&shared[shared_offset[stage]], &
```

,→global_in[block_batch(fetch_batch)], cuda::aligned_size_t<16>(num_bytes),

,→bar[stage]);

```cpp
            (void)cuda::device::barrier_arrive_tx(bar[stage], 1, num_bytes);
        }
        // (d) 阶段管理。
        stage++;
        if (stage == num_stages) {
            stage = 0;
            parity ^= 1;
        }
    }
}
```

本示例使用 cuda::device::memcpy_async_tx 实现多阶段数据预取以完成 TMA 拷贝，并使用带显式阶段跟踪的共享内存屏障来同步这些拷贝。

1. 初始化阶段：设置共享内存屏障（每个阶段一个），并预先加载最初

num_stages 个批次到不同的共享内存区段中。

2. 主处理循环：

a. 等待：使用 mbarrier_try_wait_parity() 等待当前批次完成

拷贝。

b. 计算：处理当前批次的数据。

c. 预取：为将来的数据调度下一次 memcpy_async_tx 操作（始终保持领先

num_stages 个阶段）。

d. 阶段管理：采用循环缓冲区的方式在各个阶段之间轮转，并跟踪

屏障的奇偶性。


#### 4.13.2.2 使用 TMA 传输多维数组

在本节中，我们重点讨论多维 TMA 拷贝。一维与多维情形之间的主要区别在于，多维情形必须在主机上创建张量图并将其传递给 CUDA 核函数。下面的表格汇总了批量张量异步 TMA 所支持的源和目标存储空间、完成机制，以及在设备代码中公开这些功能的 API。

**表 25：** 使用批量张量异步 TMA 的异步拷贝，以及可能的源和目标存储空间与完成机制。空单元格表示不支持该源-目标组合。

| 方向 |  |  |  |
| --- | --- | --- | --- |
| 源 | 目标 | 完成机制 | API |
| global | global |  |  |
| shared::cta | global | 批量异步组 | cuda::ptx::cp_async_bulk_tensor |
| global | shared::cta | 共享内存屏障 | cuda::ptx::cp_async_bulk_tensor |
| global | shared::cluster | 共享内存屏障 | cuda::ptx::cp_async_bulk_tensor |
| shared::cta | shared::cluster | 共享内存屏障 | cuda::ptx::cp_async_bulk_tensor |
| shared::cta | shared::cta |  |  |

所有功能都需要使用内联 PTX，目前这些 PTX 通过 CUDA Standard C++ 库中的 cuda::ptx 命名空间提供。下面我们描述如何使用 CUDA 驱动 API 创建张量图、如何将其传递给设备，以及如何在设备上使用它。Driver API。张量图是使用 cuTensorMapEncodeTiled 驱动 API 创建的。可以通过直接链接驱动程序（-lcuda）来访问此 API，也可以使用 cudaGetDriverEntryPointByVersion API。下面展示如何获取指向 cuTensorMapEncodeTiled API 的指针。有关更多信息，请参阅 Driver Entry Point Access。

```cpp
#include <cudaTypedefs.h> // PFN_cuTensorMapEncodeTiled, CUtensorMap
PFN_cuTensorMapEncodeTiled_v12000 get_cuTensorMapEncodeTiled() {
  // 获取 cuTensorMapEncodeTiled 的指针
  cudaDriverEntryPointQueryResult driver_status;
  void* cuTensorMapEncodeTiled_ptr = nullptr;
  CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &
```

,→cuTensorMapEncodeTiled_ptr, 12000, cudaEnableDefault, &driver_status));

```cpp
assert(driver_status == cudaDriverEntryPointSuccess);
return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>
```

,→(cuTensorMapEncodeTiled_ptr);

```cpp
}
```

创建。创建张量图需要许多参数。其中包括：全局内存中数组的基指针、数组的大小（以元素个数计）、从一行到下一行的步长（以字节计）、共享内存缓冲区的大小（以元素个数计）。下面的代码创建一个张量图，用于描述大小为 GMEM_HEIGHT x GMEM_WIDTH 的二维行主序数组。请注意参数的顺序：变化最快的维度排在最前。

```cpp
CUtensorMap tensor_map{};
// rank 是数组的维数。
constexpr uint32_t rank = 2;
uint64_t size[rank] = {GMEM_WIDTH, GMEM_HEIGHT};
// stride 是从一行的第一个元素跨越到
```

,→下一行的字节数。

```cpp
// 它必须是 16 的倍数。
uint64_t stride[rank - 1] = {GMEM_WIDTH * sizeof(int)};
// box_size 是作为 TMA 传输目标的共享内存缓冲区的大小。
uint32_t box_size[rank] = {SMEM_WIDTH, SMEM_HEIGHT};
// 元素之间的距离，单位为 sizeof(element)。步长为 2
// 可用于仅加载复值张量的实部分量，
```

,→例如。

```cpp
uint32_t elem_stride[rank] = {1, 1};
// 获取 cuTensorMapEncodeTiled 驱动 API 的函数指针。
auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();
// 创建张量描述符。
CUresult res = cuTensorMapEncodeTiled(
  &tensor_map, // CUtensorMap *tensorMap,
  CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32,
  rank, // cuuint32_t tensorRank,
  tensor_ptr, // void *globalAddress,
  size, // const cuuint64_t *globalDim,
  stride, // const cuuint64_t *globalStrides,
  box_size, // const cuuint32_t *boxDim,
  elem_stride, // const cuuint32_t *elementStrides,
  // 交错模式可用于加速加载长度小于
  // 4 字节的值。
  CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
  // 置换可用于避免共享内存 bank 冲突。
```

```cpp
CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
// L2 提升可用于将缓存策略的效果扩展到更
```

,→广的

```cpp
// 一组 L2 缓存行。
CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
// 任何越界的元素都将由 TMA
```

,→传输置零。

```cpp
  CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
);
```

主机到设备的传输。有三种方式可以让设备代码访问张量图。推荐的做法是将张量图作为 const __grid_constant__ 参数传递给核函数。其他可能性包括使用 cudaMemcpyToSymbol 将张量图复制到设备 __constant__ 内存，或通过全局内存访问它。将张量图作为参数传递时，某些版本的 GCC C++ 编译器会发出警告「the ABI for passing parameters with 64-byte alignment has changed in GCC 4.6」。该警告可以忽略。

```cpp
#include <cuda.h>
__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map)
{
   // 在此处使用 tensor_map。
}
int main() {
  CUtensorMap map;
  // [ ..初始化 map.. ]
  kernel<<<1, 1>>>(map);
}
```

作为 __grid_constant__ 核函数参数的替代方案，也可以使用全局 __constant__ 变量。下面给出一个示例。

```cpp
#include <cuda.h>
__constant__ CUtensorMap global_tensor_map;
__global__ void kernel()
{
  // 在此处使用 global_tensor_map。
}
int main() {
  CUtensorMap local_tensor_map;
  // [ ..初始化 map.. ]
  cudaMemcpyToSymbol(global_tensor_map, &local_tensor_map,
```

,→sizeof(CUtensorMap));

```cpp
  kernel<<<1, 1>>>();
}
```

最后，也可以将张量图复制到全局内存。使用指向全局设备内存中张量图的指针时，需要在线程块中执行栅栏，之后块内任何线程才能使用更新后的张量图。除非张量图再次被修改，该线程块后续对张量图的使用不需要再次执行栅栏。请注意，该机制可能比上述两种机制更慢。

```cpp
#include <cuda.h>
#include <cuda/ptx>
namespace ptx = cuda::ptx;
__device__ CUtensorMap global_tensor_map;
__global__ void kernel(CUtensorMap *tensor_map)
{
  // 栅栏：以 acquire 语义获取张量图：
  ptx::n32_t<128> size_bytes;
  // 由于张量图是主机端使用 cudaMemcpy 修改的，
  // 因此作用域应为 .sys。
  ptx::fence_proxy_tensormap_generic(
     ptx::sem_acquire, ptx::scope_sys, tensor_map, size_bytes
 );
 // 在本线程中，栅栏之后可安全使用 tensor_map。
}
int main() {
  CUtensorMap local_tensor_map;
  // [ ..初始化 map.. ]
  cudaMemcpy(&global_tensor_map, &local_tensor_map, sizeof(CUtensorMap),
```

,→cudaMemcpyHostToDevice);

```cpp
  kernel<<<1, 1>>>(global_tensor_map);
}
```

使用。下面的核函数从一个更大的二维数组中加载大小为 SMEM_HEIGHT x SMEM_WIDTH 的二维 tile。tile 的左上角由索引 x 和 y 指示。该 tile 被加载到共享内存中，进行修改，然后写回全局内存。

```cpp
#include <cuda.h> // CUtensormap
#include <cuda/barrier>
using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace ptx = cuda::ptx;
__device__ inline bool is_elected()
{
    unsigned int tid = threadIdx.x;
    unsigned int warp_id = tid / 32;
    unsigned int uniform_warp_id = __shfl_sync(0xFFFFFFFF, warp_id, 0); //
```

,→从 lane 0 广播。

```cpp
return (uniform_warp_id == 0 && ptx::elect_sync(0xFFFFFFFF)); // 选出
```

,→warp 0 中的一个领导线程。

```cpp
}
__global__ void kernel(const __grid_constant__ CUtensorMap tensor_map, int x,
```

,→int y) {

```cpp
// 批量张量操作的目标共享内存缓冲区应当
// 按 128 字节对齐。
__shared__ alignas(128) int smem_buffer[SMEM_HEIGHT][SMEM_WIDTH];
// 以如下线程数量来初始化共享内存屏障：
```

,→参与屏障的线程数。

```cpp
#pragma nv_diag_suppress static_var_with_dynamic_init
```

```cpp
__shared__ barrier bar;
if (threadIdx.x == 0) {
  // 初始化屏障。块中所有 `blockDim.x` 个线程都参与。
  init(&bar, blockDim.x);
}
// 执行 syncthreads，使初始化后的屏障对所有线程可见。
__syncthreads();
barrier::arrival_token token;
if (is_elected()) {
  // 启动批量张量拷贝。
  int32_t tensor_coords[2] = { x, y };
  ptx::cp_async_bulk_tensor(
    ptx::space_shared, ptx::space_global,
    &smem_buffer, &tensor_map, tensor_coords,
    cuda::device::barrier_native_handle(bar));
  // 到达屏障，并告知预期将到达多少字节。
  token = cuda::device::barrier_arrive_tx(bar, 1, sizeof(smem_buffer));
} else {
  // 其他线程只需到达。
  token = bar.arrive();
}
// 等待数据到达。
bar.wait(std::move(token));
// 以示意的方式修改共享内存中的一个值。
smem_buffer[0][threadIdx.x] += threadIdx.x;
// 等待共享内存写入对 TMA 引擎可见。
ptx::fence_proxy_async(ptx::space_shared);
__syncthreads();
// syncthreads 之后，所有线程的写入对 TMA 引擎都可见。
// 启动 TMA 传输，将共享内存复制到全局内存
if (is_elected()) {
  int32_t tensor_coords[2] = { x, y };
  ptx::cp_async_bulk_tensor(
    ptx::space_global, ptx::space_shared,
    &tensor_map, tensor_coords, &smem_buffer);
  // 等待 TMA 传输完成对共享内存的读取。
  // 由上一次批量拷贝操作创建一个「批量异步组」。
  ptx::cp_async_bulk_commit_group();
  // 等待该组完成从共享内存的读取。
  ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
}
// 销毁屏障。这会使屏障的内存区域失效。如果
// 核函数中还要进行后续计算，这便于
// 重复使用共享内存屏障所在的内存位置。
if (threadIdx.x == 0) {
  (&bar)->~barrier();
```

```cpp
  }
}
```

负索引与越界。当从全局内存读取到共享内存的 tile 中有一部分越界时，与越界区域相对应的共享内存将被零填充。tile 的左上角索引也可以为负。当从共享内存写入全局内存时，tile 的部分区域可能越界，但左上角不能有任何负索引。大小与步长。张量的大小是沿某一个维度的元素个数。所有大小都必须大于 1。步长是同一维度上相邻元素之间的字节数。例如，一个 4 x 4 的整数矩阵，其大小为 4 和 4。由于每个元素占 4 字节，其步长为 4 字节和 16 字节。由于对齐要求，一个 4 x 3 的整数行主序矩阵同样必须具有 4 字节和 16 字节的步长。每一行都会填充 4 个额外字节，以确保下一行的起始位置按 16 字节对齐。关于对齐要求的更多信息，请参见下表。

**表 26：** 多维批量张量异步拷贝操作的对齐要求。

| 地址 / 大小 | 对齐 |
| --- | --- |
| 全局内存地址 | 必须按 16 字节对齐。 |
| 全局内存大小 | 必须大于或等于 1。不必是 16 字节的倍数。 |
| 全局内存步长 | 必须是 16 字节的倍数。 |
| 共享内存地址 | 必须按 128 字节对齐。 |
| 共享内存屏障地址 | 必须按 8 字节对齐（这一点由 cuda::barrier 保证）。 |
| 传输大小 | 必须是 16 字节的倍数。 |


#### 4.13.2.2.1 在设备上编码张量图

前面的章节已经描述了如何使用 CUDA 驱动 API 在主机上创建张量图。本节说明如何在设备上编码分块类型的张量图。当通常的传输张量图的方式（使用 const __grid_constant__ 核函数参数）不适用时，本节所述的做法就很有用，例如在单次核函数启动中处理一批大小各异的张量时。推荐的做法如下：

1. 使用主机上的 Driver API 创建一个张量图「模板」template_tensor_map。

2. 在设备核函数中，复制 template_tensor_map，修改该副本，存储到全局内存中，

并适当地执行栅栏。

3. 在核函数中使用该张量图，并进行适当的栅栏操作。高层代码结构如下：

```cpp
// 初始化设备上下文：
CUDA_CHECK(cudaDeviceSynchronize());
// 使用 cuTensorMapEncodeTiled 驱动函数创建张量图模板
CUtensorMap template_tensor_map = make_tensormap_template();
// 在全局内存中分配张量图和张量
CUtensorMap* global_tensor_map;
CUDA_CHECK(cudaMalloc(&global_tensor_map, sizeof(CUtensorMap)));
char* global_buf;
CUDA_CHECK(cudaMalloc(&global_buf, 8 * 256));
// 用数据填充全局缓冲区。
fill_global_buf<<<1, 1>>>(global_buf);
// 定义将在设备上创建的张量图的参数。
tensormap_params p{};
p.global_address = global_buf;
p.rank = 2;
p.box_dim[0] = 128; // 共享内存中的 box 宽度是
```

,→整个缓冲区的一半

```cpp
p.box_dim[1] = 4; // 共享内存中的 box 高度是
```

,→整个缓冲区的一半

```cpp
p.global_dim[0] = 256; //
p.global_dim[1] = 8; //
p.global_stride[0] = 256; //
p.element_stride[0] = 1; //
p.element_stride[1] = 1; //
// 在设备上编码 global_tensor_map：
encode_tensor_map<<<1, 32>>>(template_tensor_map, p, global_tensor_map);
// 在另一个核函数中使用它：
consume_tensor_map<<<1, 1>>>(global_tensor_map);
// 检查错误：
CUDA_CHECK(cudaDeviceSynchronize());
```

接下来的几节将描述各个高层步骤。在所有示例中，下面的 tensormap_params 结构体都包含待更新字段的新值。此处列出它，以便在阅读示例时作为参考。

```cpp
struct tensormap_params {
  void* global_address;
  int rank;
  uint32_t box_dim[5];
  uint64_t global_dim[5];
  size_t global_stride[4];
  uint32_t element_stride[5];
};
```


#### 4.13.2.2.2 在设备侧编码和修改张量图

在全局内存中编码张量图的推荐流程如下。

1. 将已有的张量图 template_tensor_map 传递给核函数。与使用 cp.async.bulk.tensor 指令的

核函数不同，这里可以采用任意方式：

指向全局内存的指针、核函数参数、`__constant___` 变量等等。

2. 用 template_tensor_map 的值以复制方式初始化共享内存中的张量图。

3. 使用 cuda::ptx::tensormap_replace 函数修改共享内存中的张量图。

这些函数封装了 tensormap.replace PTX 指令，可用于修改分块类型

张量图的任意字段，包括基地址、大小、步长等。

4. 使用 cuda::ptx::tensormap_copy_fenceproxy 函数，将修改后的张量图从

共享内存复制到全局内存，并执行任何必要的栅栏操作。下面的代码包含一个遵循这些步骤的核函数。为完整起见，它修改了张量图的所有字段。通常，核函数只会修改少数几个字段。在该核函数中，template_tensor_map 作为核函数参数传入。这是将 template_tensor_map 从主机移动到设备的首选方式。如果核函数打算更新设备内存中已有的张量图，则可以传入指向已有张量图的指针以进行修改。

**注意**

张量图的格式可能随时间变化。因此，cuda::ptx::tensormap_replace 函数以及相应的 tensormap.replace.tile PTX 指令被标记为仅适用于 sm_90a。要使用它们，请使用 nvcc -arch sm_90a ..... 进行编译。

**提示**
在 sm_90a 上，也可以使用共享内存中零初始化的缓冲区作为初始张量图

值。这样就可以完全在设备上对张量图进行编码，而无需使用驱动 API 来编码 template_tensor_map 值。

**注意**
设备端修改仅支持分块类型的张量图；其他类型的张量图无法在设备上修改。有关张量图类型的更多信息，请参阅 Driver API 参考文档。

```cpp
#include <cuda/ptx>
namespace ptx = cuda::ptx;
// 以 1 个 warp 启动。
__launch_bounds__(32)
__global__ void encode_tensor_map(const __grid_constant__ CUtensorMap
```

,→template_tensor_map, tensormap_params p, CUtensorMap* out) {

```cpp
__shared__ alignas(128) CUtensorMap smem_tmap;
if (threadIdx.x == 0) {
```

```cpp
// 将模板复制到共享内存：
smem_tmap = template_tensor_map;
const auto space_shared = ptx::space_shared;
ptx::tensormap_replace_global_address(space_shared, &smem_tmap, p.
```

,→global_address);

```cpp
// 对于字段 .rank，操作数 new_val 必须比所需的
```

,→期望值

```cpp
// 张量秩小 1，因为该字段使用从 0 开始的编号。
ptx::tensormap_replace_rank(space_shared, &smem_tmap, p.rank - 1);
// 设置 box 维度：
if (0 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<0>{}, p.box_dim[0]); }

```cpp
if (1 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<1>{}, p.box_dim[1]); }

```cpp
if (2 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<2>{}, p.box_dim[2]); }

```cpp
if (3 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<3>{}, p.box_dim[3]); }

```cpp
if (4 < p.rank) { ptx::tensormap_replace_box_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<4>{}, p.box_dim[4]); }

```cpp
// 设置全局维度：
if (0 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<0>{}, (uint32_t) p.global_dim[0]); }

```cpp
if (1 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<1>{}, (uint32_t) p.global_dim[1]); }

```cpp
if (2 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<2>{}, (uint32_t) p.global_dim[2]); }

```cpp
if (3 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<3>{}, (uint32_t) p.global_dim[3]); }

```cpp
if (4 < p.rank) { ptx::tensormap_replace_global_dim(space_shared, &smem_
```

,→tmap, ptx::n32_t<4>{}, (uint32_t) p.global_dim[4]); }

```cpp
// 设置全局步长：
if (1 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &
```

,→smem_tmap, ptx::n32_t<0>{}, p.global_stride[0]); }

```cpp
if (2 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &
```

,→smem_tmap, ptx::n32_t<1>{}, p.global_stride[1]); }

```cpp
if (3 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &
```

,→smem_tmap, ptx::n32_t<2>{}, p.global_stride[2]); }

```cpp
if (4 < p.rank) { ptx::tensormap_replace_global_stride(space_shared, &
```

,→smem_tmap, ptx::n32_t<3>{}, p.global_stride[3]); }

```cpp
// 设置元素步长：
if (0 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &
```

,→smem_tmap, ptx::n32_t<0>{}, p.element_stride[0]); }

```cpp
if (1 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &
```

,→smem_tmap, ptx::n32_t<1>{}, p.element_stride[1]); }

```cpp
if (2 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &
```

,→smem_tmap, ptx::n32_t<2>{}, p.element_stride[2]); }

```cpp
if (3 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &
```

,→smem_tmap, ptx::n32_t<3>{}, p.element_stride[3]); }

```cpp
if (4 < p.rank) { ptx::tensormap_replace_element_size(space_shared, &
```

,→smem_tmap, ptx::n32_t<4>{}, p.element_stride[4]); }

```cpp
// 这些常量在以下表中已有文档说明：
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html
```

,→#tensormap-new-val-validity

```cpp
auto u8_elem_type = ptx::n32_t<0>{};
ptx::tensormap_replace_elemtype(space_shared, &smem_tmap, u8_elem_type);
auto no_interleave = ptx::n32_t<0>{};
ptx::tensormap_replace_interleave_layout(space_shared, &smem_tmap, no_
```

,→interleave);

```cpp
auto no_swizzle = ptx::n32_t<0>{};
ptx::tensormap_replace_swizzle_mode(space_shared, &smem_tmap, no_
```

,→swizzle);

```cpp
   auto zero_fill = ptx::n32_t<0>{};
   ptx::tensormap_replace_fill_mode(space_shared, &smem_tmap, zero_fill);
}
// 将这些修改同步给 warp 中的其他线程
__syncwarp();
// 协作地将张量图复制到全局内存，参与的线程位于
```

,→warp 中。

```cpp
// 此外：让更新后的张量图对设备上的其他线程可见，
```

,→以便

```cpp
// 供 cp.async.bulk 使用。
ptx::n32_t<128> bytes_128;
ptx::tensormap_cp_fenceproxy(ptx::sem_release, ptx::scope_gpu, out, &smem_
```

,→tmap, bytes_128);

```cpp
}
```


#### 4.13.2.2.3 修改后的张量图的使用

与使用作为 const __grid_constant__ 核函数参数传入的张量图不同，使用全局内存中的张量图需要在修改张量图的线程与使用它的线程之间，明确地在张量图代理上建立 release-acquire 模式。该模式的 release 部分已在上一节中展示，它通过 cuda::ptx::tensormap.cp_fenceproxy 函数实现。acquire 部分通过 cuda::ptx::fence_proxy_tensormap_generic 函数实现，该函数封装了 fence.proxy.tensormap::generic.acquire 指令。如果参与 release-acquire 模式的两个线程位于同一设备上，那么 .gpu 作用域就足够了。如果这些线程位于不同设备上，则必须使用 .sys 作用域。一旦某个线程获取（acquire）了张量图，在经过充分同步（例如使用 __syncthreads()）之后，块内的其他线程就可以使用它。使用张量图的线程与执行栅栏的线程必须位于同一个线程块中。也就是说，例如，如果这些线程位于同一集群的两个不同线程块中、同一网格中，或者位于不同的核函数中，那么诸如 cooperative_groups::cluster 或 grid_group::sync() 之类的同步 API，或者流序同步，都不足以建立张量图更新的顺序关系；换句话说，这些其他线程块中的线程仍然需要在使用更新后的张量图之前，以正确的作用域获取张量图代理。如果中间没有其他修改，则不必在每条 cp.async.bulk. tensor 指令之前重复执行栅栏。下面的示例展示了该栅栏以及随后对张量图的使用。

```cpp
// 全局内存中张量图的使用者：
__global__ void consume_tensor_map(CUtensorMap* tensor_map) {
  // 栅栏：以 acquire 语义获取张量图：
  ptx::n32_t<128> size_bytes;
  ptx::fence_proxy_tensormap_generic(ptx::sem_acquire, ptx::scope_sys, tensor_
```

,→map, size_bytes);

```cpp
// 栅栏之后可安全使用 tensor_map。
__shared__ uint64_t bar;
__shared__ alignas(128) char smem_buf[4][128];
if (threadIdx.x == 0) {
  // 初始化屏障
  ptx::mbarrier_init(&bar, 1);
  // 发出 TMA 请求
  ptx::cp_async_bulk_tensor(ptx::space_cluster, ptx::space_global, smem_buf,
```

,→ tensor_map, {0, 0}, &bar);

```cpp
// 到达屏障。预期为 4 * 128 字节。
ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta,
```

,→ptx::space_shared, &bar, sizeof(smem_buf));

```cpp
  }
  const int parity = 0;
  // 等待加载完成
  while (!ptx::mbarrier_try_wait_parity(&bar, parity)) {}
  // 打印各项：
  printf("Got:\n\n");
  for (int j = 0; j < 4; ++j) {
    for (int i = 0; i < 128; ++i) {
      printf("%3d ", smem_buf[j][i]);
      if (i % 32 == 31) { printf("\n"); };
    }
    printf("\n");
  }
}
```


#### 4.13.2.2.4 使用 Driver API 创建模板张量图值

下面的代码创建了一个最小的分块类型张量图，之后可以在设备上对其进行修改。

```cpp
CUtensorMap make_tensormap_template() {
  CUtensorMap template_tensor_map{};
  auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled();
  uint32_t dims_32 = 16;
  uint64_t dims_strides_64 = 16;
  uint32_t elem_strides = 1;
  // 创建张量描述符。
  CUresult res = cuTensorMapEncodeTiled(
    &template_tensor_map, // CUtensorMap *tensorMap,
```

```cpp
    CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT8,
    1, // cuuint32_t tensorRank,
    nullptr, // void *globalAddress,
    &dims_strides_64, // const cuuint64_t *globalDim,
    &dims_strides_64, // const cuuint64_t *globalStrides,
    &dims_32, // const cuuint32_t *boxDim,
    &elem_strides, // const cuuint32_t *elementStrides,
    CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
    CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
    CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
    CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  CU_CHECK(res);
  return template_tensor_map;
}
```


#### 4.13.2.2.5 共享内存 bank 置换

默认情况下，TMA 引擎按数据在全局内存中的布局顺序将其加载到共享内存中。然而，对于某些共享内存访问模式，这种布局可能不是最优的，因为它可能导致共享内存 bank 冲突。为了提高性能并减少 bank 冲突，我们可以通过应用「置换模式」来改变共享内存布局。共享内存有 32 个 bank，其组织方式使得连续的 32 位字依次映射到连续的 bank。每个 bank 的带宽为每个时钟周期 32 位。在加载和存储共享内存时，如果一次事务中同一个 bank 被多次使用，就会产生 bank 冲突，导致带宽下降。请参见「Shared Memory Access Patterns」。为确保数据在共享内存中的布局使用户代码能够避免共享内存 bank 冲突，可以指示 TMA 引擎在把数据存入共享内存之前对其「置换」，并在把数据从共享内存复制回全局内存时对其进行「反置换」。张量图会编码「置换模式」，用以指示使用哪一种置换模式。


## 示例：矩阵转置

一个例子是矩阵转置，其中数据的首次访问从行映射到列。数据以行主序存储在全局内存中，但我们希望在共享内存中也能按列访问，这会导致 bank 冲突。不过，通过使用 128 字节的「置换」模式以及新的共享内存索引，这些冲突就被消除了。在该示例中，我们把一个以行主序存储在全局内存中的 8x8 的 int4 类型矩阵加载到共享内存中。随后，每组八个线程从共享内存缓冲区中加载一行，并将其存入另一个转置共享内存缓冲区中的一列。这会在存储时产生 8 路 bank 冲突。最后，转置缓冲区被写回全局内存。为了避免 bank 冲突，可以使用 CU_TENSOR_MAP_SWIZZLE_128B 布局。该布局与 128 字节的行长度相匹配，并以这样一种方式改变共享内存布局：按列访问和按行访问在每次事务中都不会需要相同的 bank。下面的两个表——图 51 和图 52——分别展示了 8x8 的 int4 类型矩阵及其转置矩阵的常规共享内存布局和置换后的共享内存布局。颜色表示矩阵元素被映射到哪一组（共八组，每组四个 bank），边栏行和边栏列列出了全局内存的行索引和列索引。各表项显示的是 16 字节矩阵元素的共享内存索引。

![Figure 51](figures/fig-51.png)

**图 51：** 在不带置换的共享内存数据布局中，共享内存索引与全局内存索引是等价的。每条加载指令读取一行，并将其存入转置缓冲区的一列。由于转置中该列的所有矩阵元素都落在同一个 bank 中，存储必须串行进行，从而产生 8 次存储事务，即每个被存储的列存在 8 路 bank 冲突。

![Figure 52](figures/fig-52.png)

**图 52：** 采用 CU_TENSOR_MAP_SWIZZLE_128B 置换的共享内存数据布局。一行被存入一列，无论对于行还是列，每个矩阵元素都来自不同的 bank，因此完全没有 bank 冲突。

```cpp
__global__ void kernel_tma(const __grid_constant__ CUtensorMap tensor_map) {
   // 批量张量操作的目标共享内存缓冲区
   // 在使用 128 字节置换模式时，应当按 1024 字节对齐。
   __shared__ alignas(1024) int4 smem_buffer[8][8];
   __shared__ alignas(1024) int4 smem_buffer_tr[8][8];
   // 初始化共享内存屏障
   #pragma nv_diag_suppress static_var_with_dynamic_init
   __shared__ barrier bar;
   if (threadIdx.x == 0) {
     init(&bar, blockDim.x);
   }
   __syncthreads();
   barrier::arrival_token token;
   if (is_elected()) {
     // 以与不使用置换时相同的方式
     // 启动从全局内存到共享内存的批量张量拷贝。
     int32_t tensor_coords[2] = { 0, 0 };
     ptx::cp_async_bulk_tensor(
       ptx::space_shared, ptx::space_global,
       &smem_buffer, &tensor_map, tensor_coords,
       cuda::device::barrier_native_handle(bar));
     token = cuda::device::barrier_arrive_tx(bar, 1, sizeof(smem_buffer));
```

```cpp
} else {
  token = bar.arrive();
}
bar.wait(std::move(token));
/* 矩阵转置
 * 使用常规的共享内存布局时，在存储到转置缓冲区时会有八个
 * 8 路共享内存 bank 冲突。
 * 启用 128 字节置换模式并使用相应的
```

,→访问模式时，

```cpp
 * 它们在加载和存储时都被消除了。 */
for(int sidx_j =threadIdx.x; sidx_j < 8; sidx_j+= blockDim.x){
   for(int sidx_i = 0; sidx_i < 8; ++sidx_i){
      const int swiz_j_idx = (sidx_i % 8) ^ sidx_j;
      const int swiz_i_idx_tr = (sidx_j % 8) ^ sidx_i;
      smem_buffer_tr[sidx_j][swiz_i_idx_tr] = smem_buffer[sidx_i][swiz_j_
```

,→idx];

```cpp
   }
}
// 等待共享内存写入对 TMA 引擎可见。
ptx::fence_proxy_async(ptx::space_shared);
__syncthreads();
/* 启动 TMA 传输，将转置后的共享内存缓冲区复制回
```

,→全局内存，

```cpp
    * 它会对数据进行「反置换」。 */
   if (is_elected()) {
       int32_t tensor_coords[2] = { x, y };
       ptx::cp_async_bulk_tensor(
         ptx::space_global, ptx::space_shared,
         &tensor_map, tensor_coords, &smem_buffer_tr);
      ptx::cp_async_bulk_commit_group();
      ptx::cp_async_bulk_wait_group_read(ptx::n32_t<0>());
   }
   // 销毁屏障
   if (threadIdx.x == 0) {
     (&bar)->~barrier();
   }
}
// --------------------------------- main --------------------------------------
```

,→--

```cpp
int main(){
...
   void* tensor_ptr = d_data;
   CUtensorMap tensor_map{};
```

```cpp
// rank 是数组的维数。
constexpr uint32_t rank = 2;
// 全局内存大小
uint64_t size[rank] = {4*8, 8};
// 全局内存步长，必须是 16 的倍数。
uint64_t stride[rank - 1] = {8 * sizeof(int4)};
// 共享内存 box 的内层维度（以字节计），等于置换
```

,→的跨度。

```cpp
   uint32_t box_size[rank] = {4*8, 8};
   uint32_t elem_stride[rank] = {1, 1};
   // 创建张量描述符。
   CUresult res = cuTensorMapEncodeTiled(
       &tensor_map, // CUtensorMap *tensorMap,
       CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_INT32,
       rank, // cuuint32_t tensorRank,
       tensor_ptr, // void *globalAddress,
       size, // const cuuint64_t *globalDim,
       stride, // const cuuint64_t *globalStrides,
       box_size, // const cuuint32_t *boxDim,
       elem_stride, // const cuuint32_t *elementStrides,
       CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
       // 使用 128 字节的置换模式。
       CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
       CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_NONE,
       CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
   );
   kernel_tma<<<1, 8>>>(tensor_map);
 ...
}
```

备注。本示例旨在展示置换的使用，代码「原样」执行既不具备良好性能，也无法在给定维度之外扩展。说明。在数据传输过程中，TMA 引擎按照置换模式对数据进行重排，如下表所示。这些置换模式定义了沿置换宽度方向的 16 字节块到由 4 个 bank 组成的子组的映射。它的类型为 CUtensorMapSwizzle，有四个选项：none、32 字节、64 字节和 128 字节。请注意，共享内存 box 的内层维度必须小于或等于置换模式的跨度。

## Swizzle 模式

如前所述，有四种 swizzle 模式。下列表格展示了不同的 swizzle 模式，包括新的共享内存索引之间的关系。这些表格定义了沿 128 字节的 16 字节块到八个由四个 bank 组成的子组的映射。注意事项。在应用 TMA swizzle 模式时，必须遵守特定的内存要求：

- 全局内存对齐：全局内存必须按 128 字节对齐。
- 共享内存对齐：为简便起见，共享内存应按 swizzle 模式重复所依据的字节数对齐。当共享内存缓冲区

![Figure 53](figures/fig-53.png)

**图 53：** TMA Swizzle 模式概览 未按 swizzle 模式自身重复所依据的字节数对齐时，swizzle 模式与共享内存之间会有偏移。见下方注释。

- 内维：共享内存块的内维必须满足表 28 中指定的大小要求。若不满足这些要求，该指令被视为无效。此外，若 swizzle 宽度超过内维，请确保分配的共享内存能够容纳完整的 swizzle 宽度。
- 粒度：swizzle 映射的粒度固定为 16 字节。这意味着数据按 16 字节的块组织与访问，在规划内存布局与访问模式时必须予以考虑。

Swizzle 模式指针偏移计算。这里我们说明当共享内存缓冲区未按 swizzle 模式自身重复所依据的字节数对齐时，如何确定 swizzle 模式与共享内存之间的偏移。使用 TMA 时，共享内存需要按 128 字节对齐。要找出共享内存缓冲区相对于 swizzle 模式被移位了多少次，请应用相应的偏移公式。

**表 27：** Swizzle 模式指针偏移公式与索引关系

| Swizzle 模式 | 偏移公式 | 索引关系 |  |
| --- | --- | --- | --- |
| CU_TENSOR_MAP_SWIZZLE_128B(reinterpret_cast |  | smem[y][x] | <-> |
|  | <uintptr_t>(smem_ptr)∕128)%8 |  |  |
|  |  | smem[y][((y+offset)%8)^x] |  |
| CU_TENSOR_MAP_SWIZZLE_64B(reinterpret_cast |  | smem[y][x] | <-> |
|  | <uintptr_t>(smem_ptr)∕128)%4 |  |  |
|  |  | smem[y][((y+offset)%4)^x] |  |
|  |  | smem[y][x] | <-> |
| CU_TENSOR_MAP_SWIZZLE_32B(reinterpret_cast |  |  |  |
|  | <uintptr_t>(smem_ptr)∕128)%2 |  |  |
|  |  | smem[y][((y+offset)%2)^x] |  |
| 在图 53 中，此偏移表示初始行偏移，因此在 swizzle 索引计算中，它被 |  |  |  |
| 加到行索引 y。下列代码片段展示了如何在 |  |  |  |
| CU_TENSOR_MAP_SWIZZLE_128B 模式下访问经 swizzle 的共享内存。 |  |  |  |
| data_t*smem_ptr=&smem[0][0]; |  |  |  |
| intoffset= |  |  |  |
| smem[y][((y+offset)%8)^x] |  |  |  |
| 小结。下列表 28 汇总了计算能力 9 下不同 swizzle |  |  |  |

模式的要求与属性。

**表 28：** 计算能力 9 下不同 swizzle 模式的要求与属性

| 模式 | Swizzle 宽度 | 共享 box 的内维 | 重复周期 | 共享内存对齐 | 全局内存对齐 |
| --- | --- | --- | --- | --- | --- |
|  | 128 字节 | <=128 字节 | 1024 字节 | 128 字节 | 128 字节 |
|  | 64 字节 | <=64 字节 | 512 字节 | 128 字节 | 128 字节 |
|  | 32 字节 | <=32 字节 | 256 字节 | 128 字节 | 128 字节 |
| （默认） |  |  |  | 128 字节 | 16 字节 |


### 4.13.3 使用 STAS

| 使用线程块集群的 CUDA 应用程序可能需要在集群内的线程块之间移动小数据元素 |  |
| --- | --- |
| 。STAS 指令（CC 9.0+，见 PTX 文档）支持异步 |  |
| 数据拷贝，直接从寄存器到分布式共享内存。STAS 仅通过 |  |
| libcu++ 库中提供的较低层 cuda::ptx::st_async API 公开。 |  |
| 维度。STAS 支持拷贝 4、8 或 16 字节。 |  |
| 源与目标。使用 STAS 的异步拷贝操作仅支持 |  |
| 从寄存器到分布式共享内存这一方向。目标指针需要按 4、8 或 |  |
| 16 字节对齐，具体取决于所拷贝数据的大小。 |  |
| 异步性。使用 STAS 的数据传输是异步的，并建模为 async thread 操作（见 Async Thread and Async Proxy）。这允许发起线程在 |  |
| 硬件异步拷贝数据的同时继续计算。数据传输在实践中是否异步发生取决于硬件实现，并可能在将来发生变化。可用于发信号表示已完成的完成机制 |  |
| 是共享内存屏障。 |  |
| 在下列示例中，我们展示如何使用 STAS 在 |  |
| 线程块集群内实现生产者-消费者模式。该核函数创建一条环形通信流水线，其中 8 个线程块 |  |
| 排成环，并且每个块同时： |  |
|  | ▶为序列中的下一个块生产数据。 |
|  | ▶从序列中的上一个块消费数据。 |
| 要实现此模式，我们需要每个线程块 2 个共享内存屏障，一个用于通知 |  |
| 消费者块数据已拷贝到共享内存缓冲区（filled），另一个用于 |  |
| 通知生产者块消费者上的缓冲区已准备好被填充（ready）。 |  |


## CUDA C++ cuda::ptx

```cpp
#include <cooperative_groups.h>
#include <cuda/barrier>
#include <cuda/ptx>
__global__ __cluster_dims__(8, 1, 1) void producer_consumer_kernel()
{
    using namespace cooperative_groups;
    using namespace cuda::device;
    using namespace cuda::ptx;
    using barrier_t = cuda::barrier<cuda::thread_scope_block>;
    auto cluster = this_cluster();
    #pragma nv_diag_suppress static_var_with_dynamic_init
    __shared__ int buffer[BLOCK_SIZE];
    __shared__ barrier_t filled;
    __shared__ barrier_t ready;
    // 初始化共享内存屏障。
    if (threadIdx.x == 0) {
        init(&filled, 1);
        init(&ready, BLOCK_SIZE);
    }
    // 同步集群以确保远程屏障已初始化。
    cluster.sync();
    // 定义自己的以及邻居的 rank。
    int rk = cluster.block_rank();
    int rk_next = (rk + 1) % 8;
    int rk_prev = (rk + 7) % 8;
    // 获取我们要写入的远程缓冲区地址，以及前一个与下一个块的远程屏障
```

,→。

```cpp
auto buffer_next = cluster.map_shared_rank(buffer, rk_next);
auto bar_next = cluster.map_shared_rank(barrier_native_handle(filled),
```

,→rk_next);

```cpp
auto bar_prev = cluster.map_shared_rank(barrier_native_handle(ready),
```

,→rk_prev);

```cpp
int phase = 0;
for (int it = 0; it < 1000; ++it) {
    // 作为生产者，向右侧邻居发送数据。
    st_async(&buffer_next[threadIdx.x], rk, bar_next);
    if (threadIdx.x == 0) {
        // 线程 0 到达本地屏障并指示它期望
```

,→接收一定数量的字节。

```cpp
mbarrier_arrive_expect_tx(sem_release, scope_cluster, space_
```

,→shared, barrier_native_handle(filled), sizeof(buffer));

```cpp
}
// 作为消费者，在本地屏障上等待左侧邻居的数据
```

,→到达。

```cpp
while (!mbarrier_try_wait_parity(barrier_native_handle(filled),
```

,→phase, 1000)) {}

```cpp
// 此时，数据已拷贝到我们的本地缓冲区。
int r = buffer[threadIdx.x];
// 使用这些数据做某些事。
// 作为消费者，通知左侧邻居我们已处理完
```

,→数据。

```cpp
mbarrier_arrive(sem_release, scope_cluster, space_cluster, bar_
```

,→prev);

```cpp
// 作为生产者，在本地屏障上等待，直到右侧邻居
```

,→准备好接收新数据。

```cpp
while (!mbarrier_try_wait_parity(barrier_native_handle(ready),
```

,→phase, 1000)) {}

```cpp
        phase ^= 1;
    }
}
```

- 共享内存屏障由每个块的第一个线程初始化。屏障 filled 初始化为 1，屏障 ready 初始化为块中的线程数。
- 执行一次集群范围的同步，以确保在任何线程开始通信之前所有屏障都已初始化。
- 每个线程确定其邻居的 rank，并用它们映射远程共享内存屏障以及要写入数据的远程共享内存缓冲区。
- 在每次迭代中：1. 作为生产者，每个线程向其右侧邻居发送数据。2. 作为消费者，线程 0 到达本地 filled 屏障并指示它期望接收一定数量的字节。3. 作为消费者，每个线程在本地 filled 屏障上等待左侧邻居的数据到达。4. 作为消费者，每个线程使用这些数据做某些事。5. 作为消费者，每个线程通知左侧邻居它已处理完数据。6. 作为生产者，每个线程在本地 ready 屏障上等待，直到右侧邻居准备好接收新数据。

请注意，对每个屏障，我们需要使用正确的空间。对于映射的远程屏障，我们需要使用 space_cluster 空间，而对于本地屏障，我们需要使用 space_shared 空间。


## 4.14 使用集群启动控制进行工作窃取

处理可变数据与计算规模的问题，在开发 CUDA 应用程序时至关重要。传统上，CUDA 开发者使用两种主要方法来确定要启动的核函数线程块数量：每线程块固定工作量，以及固定线程块数量。两种方法各有优缺点。每线程块固定工作量：在此方法中，线程块数量由问题规模决定，而每个线程块完成的工作量保持恒定。此方法的主要优点：

- SM 之间的负载均衡 当线程块运行时间表现出可变性，和/或当线程块数量远大于 GPU 可同时执行的数量（导致低尾效应）时，此方法允许 GPU 调度器在某些 SM 上运行比其他 SM 更多的线程块。
- 抢占 GPU 调度器可以开始执行更高优先级的核函数——即使它是在较低优先级核函数已开始执行之后启动的——方法是在较低优先级核函数的线程块完成时调度其线程块。然后它可以在更高优先级核函数执行完毕后恢复较低优先级核函数的执行。

固定线程块数量：在此方法中，通常实现为块跨步或网格跨步循环，线程块数量不依赖于问题规模。相反，每个线程块完成的工作量是问题规模的函数。通常，线程块数量基于执行核函数的 GPU 上的 SM 数量以及期望的占用率。此方法的主要优点：

- 降低线程块开销 此方法不仅降低摊销的线程块启动延迟，还最小化跨所有线程块的共享操作相关的计算开销。这些开销可能显著高于启动延迟开销。例如，在卷积核函数中，用于计算卷积系数的序言——与线程块索引无关——由于固定的线程块数量可以计算更少次，从而减少冗余计算。

集群启动控制是在 NVIDIA Blackwell GPU 架构（计算能力 10.0）中引入的特性，旨在结合前两种方法的优点。它通过允许开发者取消线程块或线程块集群，为开发者提供对线程块调度的更多控制。此机制支持工作窃取。工作窃取是并行计算中的一种动态负载均衡技术，空闲处理器主动从繁忙处理器的工作队列中“窃取”任务，而不是等待工作被分配。

![Figure 54](figures/fig-54.png)

**图 54：** 集群启动控制流程 使用集群启动控制时，一个线程块尝试取消尚未开始执行的另一个线程块的启动。若取消请求成功，它通过使用另一线程块的索引执行任务来“窃取”其工作。若没有更多可用的线程块索引，或由于其他原因（例如调度了更高优先级的核函数），取消将失败。在后一种情况下，若线程块在取消失败后退出，调度器可以开始执行更高优先级的核函数，之后继续调度当前核函数的其余线程块执行。上图展示了此过程的执行流程。下表汇总了三种方法的优缺点：

|  | 每线程块固定工作量 | 固定线程块数量 | 集群启动控制 |
| --- | --- | --- | --- |
| 降低开销 | X | V | V |
| 抢占 | V | X | V |
| 负载均衡 | V | X | V |


### 4.14.1 API 细节

通过集群启动控制 API 取消线程块是异步完成的，并使用共享内存屏障同步，其编程模式类似于异步数据拷贝。该 API 通过 libcu++ 提供：

- 一条请求指令，将编码的取消结果写入 __shared__ 变量。
- 解码指令，提取成功/失败状态以及被取消的线程块索引。

请注意，集群启动控制操作建模为 async proxy 操作（见 Async Thread and Async Proxy）。


#### 4.14.1.1 线程块取消

使用集群启动控制的首选方式是从单个线程发起，即一次一个请求。取消过程涉及五个步骤：

- 设置阶段（步骤 1-2）：声明并初始化取消结果与同步变量。
- 工作窃取循环（步骤 3-5）：反复执行以请求、同步并处理取消结果。1. 声明线程块取消的变量：__shared__ uint4 result; // 请求结果。__shared__ uint64_t bar; // 同步屏障。int phase = 0; // 同步屏障阶段。2. 用单个到达计数初始化共享内存屏障：if (cg::thread_block::thread_rank() == 0) ptx::mbarrier_init(&bar, 1); __syncthreads(); 3. 由单个线程提交异步取消请求并设置事务计数：if (cg::thread_block::thread_rank() == 0) { cg::invoke_one(cg::coalesced_threads(), [&]() ,→{ptx::clusterlaunchcontrol_try_cancel(&result, &bar);}); ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_cta, ,→ptx::space_shared, &bar, sizeof(uint4)); } 注意 由于线程块取消是一条统一指令，建议将其提交在 invoke_one 线程选择器内部。这允许编译器优化掉剥离循环。4. 同步（完成）异步取消请求：while (!ptx::mbarrier_try_wait_parity(&bar, phase)) {} phase ^= 1;

5. 检索取消状态与被取消的线程块索引：

```cpp
bool success = ptx::clusterlaunchcontrol_query_cancel_is_canceled(result);
if (success) {
    // 对于 1D/2D 线程块不需要全部三个：
    int bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_
```

,→x(result);

```cpp
int by = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_
```

,→y(result);

```cpp
int bz = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_
```

,→z(result);

```cpp
}
```

6. 确保异步与 generic proxy 之间共享内存操作的可见性，并防止

工作窃取循环各次迭代之间的数据竞争。


#### 4.14.1.2 线程块取消的约束

这些约束与失败的取消请求相关：

- 在观察到先前失败的请求之后再提交另一个取消请求是未定义行为。在下列两个代码示例中，假定第一次取消请求失败，则只有第一个示例表现出未定义行为。第二个示例是正确的，因为取消请求之间没有观察：无效代码：// 第一次请求：ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0); // 第一次请求查询：[在此同步 bar0 的代码。] bool success0 = ptx::clusterlaunchcontrol_query_cancel_is_ ,→canceled(result0); assert(!success0); // 观察到失败；第二次取消将是 ,→无效的。// 第二次请求 - 下一行是未定义行为：ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1); 有效代码：// 第一次请求：ptx::clusterlaunchcontrol_try_cancel(&result0, &bar0); // 第二次请求：ptx::clusterlaunchcontrol_try_cancel(&result1, &bar1); // 第一次请求查询：[在此同步 bar0 的代码。] bool success0 = ptx::clusterlaunchcontrol_query_cancel_is_ ,→canceled(result0); assert(!success0); // 观察到失败；第二次取消是有效的。

- 检索失败取消请求的线程块索引是未定义行为。
- 不建议从多个线程提交取消请求。这会导致取消多个线程块，并需要仔细处理，例如：
- 每个提交线程必须提供唯一的 __shared__ result 指针以避免数据竞争。
- 若对同步使用同一屏障，则必须相应调整到达与事务计数。


### 4.14.2 示例：向量-标量乘法

在下列各小节中，我们通过集群启动控制演示工作窃取，使用向量-标量乘法核函数。我们展示同一问题的两个变体：一个使用线程块，一个使用线程块集群。


#### 4.14.2.1 用例：线程块

下列三个核函数演示了向量-标量乘法 v := αv 的每线程块固定工作量、固定线程块数量以及集群启动控制方法。

- 每线程块固定工作量：__global__ void kernel_fixed_work (float* data, int n) { // 序言：float alpha = compute_scalar(); // 计算：int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) data[i] *= alpha; } // 启动：kernel_fixed_work<<<(n + 1023) / 1024, 1024>>>(data, n);
- 固定线程块数量：__global__ void kernel_fixed_blocks (float* data, int n) { // 序言：float alpha = compute_scalar(); // 计算：int i = blockIdx.x * blockDim.x + threadIdx.x; while (i < n) { data[i] *= alpha; i += gridDim.x * blockDim.x; } } // 启动：kernel_fixed_blocks<<<SM_COUNT, 1024>>>(data, n);

- 集群启动控制：#include <cooperative_groups.h> #include <cuda/ptx> namespace cg = cooperative_groups; namespace ptx = cuda::ptx; __global__ void kernel_cluster_launch_control (float* data, int n) { // 集群启动控制初始化：__shared__ uint4 result; __shared__ uint64_t bar; int phase = 0; if (cg::thread_block::thread_rank() == 0) ptx::mbarrier_init(&bar, 1); // 序言：float alpha = compute_scalar(); // 本代码片段中未展示的设备函数。 ,→ // 工作窃取循环：int bx = blockIdx.x; // 假定 1D x 轴线程块。while (true) { // 防止 result 在下一次迭代中被覆盖， //（同时确保第 1 次迭代时的屏障初始化）：__syncthreads(); // 取消请求：if (cg::thread_block::thread_rank() == 0) { // 在 async proxy 中获取对 result 的写：ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire, ,→ ptx::space_cluster, ptx::scope_cluster); cg::invoke_one(cg::coalesced_threads(), [&]() ,→{ptx::clusterlaunchcontrol_try_cancel(&result, &bar);}); ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_ ,→cta, ptx::space_shared, &bar, sizeof(uint4)); } // 计算：int i = bx * blockDim.x + threadIdx.x; if (i < n) data[i] *= alpha; // 取消请求同步：while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ,→ptx::scope_cta, &bar, phase)) {} phase ^= 1; （续下页）

```cpp
// 取消请求解码：
bool success = ptx::clusterlaunchcontrol_query_cancel_is_
```

,→canceled(result);

```cpp
if (!success)
    break;
bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>
```

,→(result);

```cpp
// 将对 result 的读释放到 async proxy：
ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release,
```

,→ptx::space_shared, ptx::scope_cluster);

```cpp
    }
}
// 启动：kernel_cluster_launch_control<<<(n + 1023) / 1024, 1024>>>(data,
```

,→ n);


#### 4.14.2.2 用例：线程块集群

在线程块集群的情况下，线程块取消步骤与非集群设置中相同，只有少量调整。与非集群情况一样，不建议从集群内的多个线程提交取消请求，因为这将尝试取消多个集群。

- 取消由单个集群线程提交。
- 每个集群线程块的共享内存 result 将收到被取消线程块索引的相同（编码）值（即 result 值被组播）。所有线程块收到的结果对应于集群内的本地块索引 {0, 0, 0}。因此，集群内的线程块需要加上本地块索引。
- 同步由每个集群的线程块使用本地 __shared__ 内存屏障执行。屏障操作必须使用 ptx::scope_cluster 作用域。
- 在集群情况下取消要求所有线程块都存在。用户可以通过 sync API 中的 cg::cluster_group::sync() 保证所有线程块都在运行。

下列核函数演示了使用线程块集群的集群启动控制方法。

```cpp
#include <cooperative_groups.h>
#include <cuda/ptx>
namespace cg = cooperative_groups;
namespace ptx = cuda::ptx;
__global__ __cluster_dims__(2, 1, 1)
void kernel_cluster_launch_control (float* data, int n)
{
    // 集群启动控制初始化：
    __shared__ uint4 result;
    __shared__ uint64_t bar;
    int phase = 0;
```

```cpp
if (cg::thread_block::thread_rank() == 0) {
    ptx::mbarrier_init(&bar, 1);
    ptx::fence_mbarrier_init(ptx::sem_release, ptx::scope_cluster); //
```

,→CGA 级栅栏。

```cpp
}
// 序言：
float alpha = compute_scalar(); // 本代码片段中未展示的设备函数
```

,→。

```cpp
// 工作窃取循环：
int bx = blockIdx.x; // 假定 1D x 轴线程块。
while (true) {
    // 防止 result 在下一次迭代中被覆盖，
    //（同时确保第 1 次迭代时所有线程块都已启动）：
    cg::cluster_group::sync();
    // 由单个集群线程发出的取消请求：
    if (cg::cluster_group::thread_rank() == 0) {
        // 在 async proxy 中获取对 result 的写：
        ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_acquire,
```

,→ptx::space_cluster, ptx::scope_cluster);

```cpp
cg::invoke_one(cg::coalesced_threads(), [&]()
```

,→{ptx::clusterlaunchcontrol_try_cancel_multicast(&result, &bar);});

```cpp
}
// 由每个线程块跟踪的取消完成：
if (cg::thread_block::thread_rank() == 0)
    ptx::mbarrier_arrive_expect_tx(ptx::sem_relaxed, ptx::scope_
```

,→cluster, ptx::space_shared, &bar, sizeof(uint4));

```cpp
// 计算：
int i = bx * blockDim.x + threadIdx.x;
if (i < n)
    data[i] *= alpha;
// 取消请求同步：
while (!ptx::mbarrier_try_wait_parity(ptx::sem_acquire, ptx::scope_
```

,→cluster, &bar, phase))

```cpp
{}
phase ^= 1;
// 取消请求解码：
bool success = ptx::clusterlaunchcontrol_query_cancel_is_
```

,→canceled(result);

```cpp
if (!success)
    break;
bx = ptx::clusterlaunchcontrol_query_cancel_get_first_ctaid_x<int>
```

,→(result);

```cpp
bx += cg::cluster_group::block_index().x; // 加上本地偏移。
// 将对 result 的读释放到 async proxy：
ptx::fence_proxy_async_generic_sync_restrict(ptx::sem_release,
```

,→ptx::space_shared, ptx::scope_cluster);

```cpp
    }
}
// 启动：kernel_cluster_launch_control<<<(n + 1023) / 1024, 1024>>>(data, n);
```


## 4.15 L2 Cache 控制

当 CUDA 核函数反复访问全局内存中的某个数据区域时，此类数据访问可视为持久的（persisting）。另一方面，若数据只被访问一次，此类数据访问可视为流式的（streaming）。计算能力 8.0 及以上的设备能够影响数据在 L2 cache 中的持久性，从而可能提供更高带宽与更低延迟的全局内存访问。此功能通过两个主要 API 公开：

- CUDA 运行时 API（自 CUDA 11.0 起）提供对 L2 cache 持久性的程序化控制。
- libcu++ 库中的 cuda::annotated_ptr API（自 CUDA 11.5 起）用内存访问属性注解 CUDA 核函数中的指针，以达到类似效果。

下列各节重点介绍 CUDA 运行时 API。关于 cuda::annotated_ptr 方法的详细信息，请参阅 libcu++ 文档。


### 4.15.1 为持久访问预留的 L2 Cache

可以将一部分 L2 cache 预留出来，用于对全局内存的持久数据访问。持久访问优先使用这部分预留的 L2 cache，而正常或流式的全局内存访问只有在该部分未被持久访问使用时才能利用它。用于持久访问的 L2 cache 预留大小可在限制范围内调整：

```cpp
cudaGetDeviceProperties(&prop, device_id);
size_t size = min(int(prop.l2CacheSize * 0.75), prop.
```

,→persistingL2CacheMaxSize);

```cpp
cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size); /* 预留 3/4 的
```

,→L2 cache 用于持久访问，或允许的最大值*/ 当 GPU 配置为 Multi-Instance GPU（MIG）模式时，L2 cache 预留功能被禁用。使用 Multi-Process Service（MPS）时，无法通过 cudaDeviceSetLimit 更改 L2 cache 预留大小。相反，预留大小只能在 MPS 服务器启动时通过环境变量 CUDA_DEVICE_DEFAULT_PERSISTING_L2_CACHE_PERCENTAGE_LIMIT 指定。


### 4.15.2 持久访问的 L2 策略

访问策略窗口指定全局内存的一个连续区域，以及该区域内访问在 L2 cache 中的持久性属性。下列代码示例展示如何使用 CUDA Stream 设置 L2 持久访问窗口。


## CUDA Stream 示例

```cpp
cudaStreamAttrValue stream_attribute;
```

,→// 流级属性数据结构

```cpp
stream_attribute.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(ptr);
```

,→// 全局内存数据指针

```cpp
stream_attribute.accessPolicyWindow.num_bytes = num_bytes;
```

,→// 持久访问的字节数。 ,→// （必须小于 cudaDeviceProp::accessPolicyMaxWindowSize）

```cpp
stream_attribute.accessPolicyWindow.hitRatio = 0.6;
```

,→// 缓存命中率提示

```cpp
stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
```

,→// 缓存命中时的访问属性类型

```cpp
stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
```

,→// 缓存未命中时的访问属性类型。

```cpp
//将属性设置到类型为 cudaStream_t 的 CUDA 流
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_
```

,→attribute); 当核函数随后在 CUDA 流中执行时，全局内存范围 [ptr..ptr+num_bytes) 内的内存访问比对其它全局内存位置的访问更有可能在 L2 cache 中持久存在。也可以为 CUDA Graph Kernel Node 设置 L2 持久性，如下例所示：


## CUDA GraphKernelNode 示例

```cpp
cudaKernelNodeAttrValue node_attribute; //
```

,→ 核函数级属性数据结构

```cpp
node_attribute.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(ptr); //
```

,→ 全局内存数据指针

```cpp
node_attribute.accessPolicyWindow.num_bytes = num_bytes; //
```

,→ 持久访问的字节数。

```cpp
//
```

,→ （必须小于 cudaDeviceProp::accessPolicyMaxWindowSize）

```cpp
node_attribute.accessPolicyWindow.hitRatio = 0.6; //
```

,→ 缓存命中率提示

```cpp
node_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting; //
```

,→ 缓存命中时的访问属性类型

```cpp
node_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming; //
```

,→ 缓存未命中时的访问属性类型。

```cpp
//将属性设置到类型为 cudaGraphNode_t 的 CUDA Graph Kernel 节点
cudaGraphKernelNodeSetAttribute(node,
```

,→cudaKernelNodeAttributeAccessPolicyWindow, &node_attribute); hitRatio 参数可用于指定获得 hitProp

属性的访问比例。在上述两个示例中，全局内存区域 [ptr..ptr+num_bytes) 中 60% 的内存访问具有持久属性，40% 的内存访问具有流式属性。哪些具体内存访问被归类为持久（hitProp）是随机的，概率大约为 hitRatio；概率分布取决于硬件架构与内存范围。例如，若 L2 预留缓存大小为 16KB，且 accessPolicyWindow 中的 num_bytes 为 32KB：

- 当 hitRatio 为 0.5 时，硬件将随机选择 32KB 窗口中的 16KB 指定为持久，并缓存在预留的 L2 cache 区域中。
- 当 hitRatio 为 1.0 时，硬件将尝试把整个 32KB 窗口缓存在预留的 L2 cache 区域中。由于预留区域小于窗口，缓存行将被驱逐，以将 32KB 数据中最近使用的 16KB 保留在 L2 cache 的预留部分中。

因此，hitRatio 可用于避免缓存行抖动，并整体减少移入与移出 L2 cache 的数据量。低于 1.0 的 hitRatio 值可用于手动控制来自并发 CUDA 流的不同 accessPolicyWindow 可以在 L2 中缓存的数据量。例如，设 L2 预留缓存大小为 16KB；两个不同 CUDA 流中的两个并发核函数各有一个 16KB 的 accessPolicyWindow，且二者的 hitRatio 值均为 1.0，在争夺共享的 L2 资源时可能互相驱逐对方的缓存行。然而，若两个 accessPolicyWindow 的 hitRatio 值均为 0.5，则它们不太可能驱逐自己的或对方的持久缓存行。


### 4.15.3 L2 访问属性

为不同的全局内存数据访问定义了三种访问属性：

1. cudaAccessPropertyStreaming：以流式属性发生的内存访问

不太可能在 L2 cache 中持久存在，因为这些访问会被优先驱逐。

2. cudaAccessPropertyPersisting：以持久属性发生的内存访问

更有可能在 L2 cache 中持久存在，因为这些访问会被优先保留在

L2 cache 的预留部分中。

3. cudaAccessPropertyNormal：此访问属性强制将先前应用的持久

访问属性重置为正常状态。来自先前 CUDA 核函数、具有持久属性的内存访问可能在其预期用途结束后仍长期保留在 L2 cache 中。这种使用后的持久性

会减少未使用持久属性的后续核函数可用的 L2 cache 量。用 cudaAccessPropertyNormal 属性重置访问属性窗口会移除先前访问的持久（优先保留）状态，如同

先前访问没有访问属性一样。


### 4.15.4 L2 持久性示例

下列示例展示如何为持久访问预留 L2 cache，通过 CUDA Stream 在 CUDA 核函数中使用预留的 L2 cache，然后重置 L2 cache。

```cpp
cudaStream_t stream;
cudaStreamCreate(&stream);
```

,→ // 创建 CUDA 流

```cpp
cudaDeviceProp prop;
```

,→ // CUDA 设备属性变量

```cpp
cudaGetDeviceProperties( &prop, device_id);
```

,→ // 查询 GPU 属性

```cpp
size_t size = min( int(prop.l2CacheSize * 0.75) , prop.
```

,→persistingL2CacheMaxSize );

```cpp
cudaDeviceSetLimit( cudaLimitPersistingL2CacheSize, size);
```

,→ // 预留 3/4 的 L2 cache 用于持久访问，或 ,→允许的最大值

```cpp
size_t window_size = min(prop.accessPolicyMaxWindowSize, num_bytes);
```

,→ // 选择用户定义的 num_bytes 与最大窗口大小中的较小者。

```cpp
cudaStreamAttrValue stream_attribute;
```

,→ // 流级属性数据结构

```cpp
stream_attribute.accessPolicyWindow.base_ptr = reinterpret_cast<void*>
```

,→(data1); // 全局内存数据指针

```cpp
stream_attribute.accessPolicyWindow.num_bytes = window_size;
```

,→ // 持久访问的字节数

```cpp
stream_attribute.accessPolicyWindow.hitRatio = 0.6;
```

,→ // 缓存命中率提示

```cpp
stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
```

,→ // 持久属性

```cpp
stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
```

,→ // 缓存未命中时的访问属性类型

```cpp
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_
```

,→attribute); // 将属性设置到 CUDA 流

```cpp
for(int i = 0; i < 10; i++) {
    cuda_kernelA<<<grid_size,block_size,0,stream>>>(data1);
```

,→ // 此 data1 被某个核函数多次使用

```cpp
}
```

,→ // [data1 + num_bytes) 受益于 L2 持久性

```cpp
cuda_kernelB<<<grid_size,block_size,0,stream>>>(data1);
```

,→ // 同一流中的不同核函数也可以受益于 ,→ // data1 的持久性

```cpp
stream_attribute.accessPolicyWindow.num_bytes = 0;
```

,→ // 将窗口大小设为 0 会禁用它

```cpp
cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &stream_
```

,→attribute); // 用访问策略属性覆盖 CUDA 流

```cpp
cudaCtxResetPersistingL2Cache();
```

,→ // 移除 L2 中的任何持久行

```cpp
cuda_kernelC<<<grid_size,block_size,0,stream>>>(data2);
```

,→ // data2 现在可以在正常模式下受益于完整的 L2


### 4.15.5 将 L2 访问重置为正常

来自先前 CUDA 核函数的持久 L2 缓存行可能在使用完毕后仍长期保留在 L2 中。因此，对 L2 cache 重置为正常对于流式或正常内存访问以正常优先级利用 L2 cache 很重要。有三种方式可将持久访问重置为正常状态。

1. 用访问属性 cudaAccessPropertyNormal 重置先前的持久内存区域。

2. 通过调用 cudaCtxResetPersistingL2Cache() 将所有持久 L2 缓存行重置为正常。

3. 最终未被触及的行会自动重置为正常。依赖自动重置

强烈不建议，因为自动重置所需的时间长度不确定

才会发生。


### 4.15.6 管理 L2 预留缓存的利用率

在不同 CUDA 流中并发执行的多个 CUDA 核函数可能为其流分配了不同的访问策略窗口。然而，L2 预留缓存部分在所有这些并发 CUDA 核函数之间共享。因此，该预留缓存部分的净利用率是所有并发核函数各自使用量之和。随着持久访问量超过预留 L2 cache 容量，将内存访问指定为持久的收益会减弱。为管理预留 L2 cache 部分的利用率，应用程序必须考虑下列事项：

- L2 预留缓存的大小。
- 可能并发执行的 CUDA 核函数。
- 所有可能并发执行的 CUDA 核函数的访问策略窗口。
- 何时以及如何需要 L2 重置，以使正常或流式访问能够以同等优先级利用先前预留的 L2 cache。


### 4.15.7 查询 L2 cache 属性

与 L2 cache 相关的属性是 cudaDeviceProp 结构体的一部分，可用 CUDA 运行时 API cudaGetDeviceProperties 查询。CUDA 设备属性包括：

- l2CacheSize：GPU 上可用的 L2 cache 量。
- persistingL2CacheMaxSize：可为持久内存访问预留的最大 L2 cache 量。
- accessPolicyMaxWindowSize：访问策略窗口的最大大小。

4.15.8. 控制用于持久

内存访问的 L2 Cache 预留大小 用于持久内存访问的 L2 预留缓存大小使用 CUDA 运行时 API cudaDeviceGetLimit 查询，并使用 CUDA 运行时 API cudaDeviceSetLimit 作为 cudaLimit 设置。设置此限制的最大值为 cudaDeviceProp::persistingL2CacheMaxSize。

```cpp
enum cudaLimit {
    /* 未展示的其他字段 */
    cudaLimitPersistingL2CacheSize
};
```

## 4.16 内存同步域


### 4.16.1 内存栅栏干扰

某些 CUDA 应用程序可能会遇到性能下降，原因是内存栅栏/刷新操作所等待的事务数量超出了 CUDA 内存一致性模型所要求的数量。

```cpp
__managed__ int x = 0;
__device__ cuda::atomic
```

,→<int, cuda::thread_

,→scope_device> a(0);

```cpp
__managed__ cuda::atomic
```

,→<int, cuda::thread_

,→scope_system> b(0); 线程 1 (SM) 线程 2 (SM) 线程 3 (CPU)

```cpp
x = 1; while (a != 1) ; while (b != 1) ;
a = 1; assert(x == 1); assert(x == 1);
                          b = 1;
```

考虑上面的示例。CUDA 内存一致性模型保证被断言的条件将为真，因此线程 1 对 x 的写入必须在线程 2 对 b 的写入之前对线程 3 可见。由 a 的 release 和 acquire 所提供的内存顺序只足以让 x 对线程 2 可见，而不足以让线程 3 可见，因为这是一个设备作用域操作。因此，由 b 的 release 和 acquire 所提供的系统作用域顺序，不仅要确保线程 2 自身发出的写入对线程 3 可见，还要确保其他线程中对线程 2 可见的写入也对线程 3 可见。这就是所谓的累积性（cumulativity）。由于 GPU 在执行时无法知道哪些写入已在源级别上被保证为可见、哪些只是碰巧因时序而可见，因此它必须对在途的内存操作采取保守而宽泛的覆盖。这有时会导致干扰：由于 GPU 需要等待那些在源级别上并非必需的内存操作，栅栏/刷新可能比必要的时间更长。请注意，栅栏可能以显式的 intrinsic 或原子操作形式出现在代码中（如上例），也可能是隐式的，用于在任务边界实现 synchronizes-with 关系。一个常见场景是：某个核函数正在本地 GPU 内存中进行计算，同时另一个并行核函数（例如来自 NCCL）正在与对端进行通信。计算完成后，本地核函数会隐式地刷新其写入，以满足与下游工作之间的任何 synchronizes-with 关系。这可能会不必要地（完全或部分地）等待通信核函数中较慢的 NVLink 或 PCIe 写入。


### 4.16.2 使用域隔离访存流量

从计算能力 9.0（Hopper 架构）的 GPU 和 CUDA 12.0 开始，内存同步域特性提供了一种缓解此类干扰的手段。作为需要代码显式协助的交换，GPU 可以缩小栅栏操作所覆盖的范围。每次核函数启动都会被赋予一个域 ID。写入和栅栏都会带上该 ID 作为标签，而一个栅栏只会对与其域 ID 匹配的写入进行排序。在前述计算与通信并发的示例中，可以把通信核函数放入另一个域。使用域时，代码必须遵守以下规则：同一 GPU 上不同域之间的排序或同步需要使用系统作用域的栅栏。而在同一个域内部，设备作用域的栅栏仍然足够。这是累积性所必需的，因为来自另一个域中核函数所发出的栅栏不会覆盖某个核函数的写入。实质上，累积性是通过确保跨域流量提前刷新到系统作用域来满足的。请注意，这会修改 thread_scope_device 的定义。不过，由于核函数将按下文所述默认使用域 0，因此保持了向后兼容性。


### 4.16.3 在 CUDA 中使用域

可以通过新的启动属性 cudaLaunchAttributeMemSyncDomain 和 cudaLaunchAttributeMemSyncDomainMap 来使用域。前者在逻辑域 cudaLaunchMemSyncDomainDefault 和 cudaLaunchMemSyncDomainRemote 之间进行选择，后者则提供从逻辑域到物理域的映射。远程域专供执行远程内存访问的核函数使用，以便将它们的访存流量与本地核函数隔离开来。但请注意，选择某个特定的域并不会影响一个核函数在合法层面可以执行何种内存访问。域的数量可以通过设备属性 cudaDevAttrMemSyncDomainCount 查询。计算能力为 9.0（Hopper）的设备具有 4 个域。为便于编写可移植代码，域功能可以在所有设备上使用，而在计算能力低于 9.0 的设备上，CUDA 将报告数量为 1。引入逻辑域使应用组合变得更容易。位于栈较低层的单次核函数启动（例如来自 NCCL）可以选择一个语义化的逻辑域，而无需考虑周围的应用架构。更高的层次则可以使用该映射来引导逻辑域。如果未设置，逻辑域的默认值为默认域；默认映射是把默认域映射到 0，把远程域映射到 1（在具有多于 1 个域的 GPU 上）。某些库可能会在 CUDA 12.0 及更高版本中用远程域标记其启动；例如 NCCL 2.16 就会这样做。综合起来，这为常见应用提供了一种开箱即用的有益使用模式，无需在其他组件、框架或应用层面进行任何代码更改。另一种使用模式是划分并行流，例如在使用 NVSHMEM 或核函数类型没有明显区分的应用中。流 A 可以把两个逻辑域都映射到物理域 0，流 B 映射到 1，依此类推。

```cpp
// 使用远程逻辑域启动核函数的示例
cudaLaunchAttribute domainAttr;
domainAttr.id = cudaLaunchAttrMemSyncDomain;
domainAttr.val = cudaLaunchMemSyncDomainRemote;
cudaLaunchConfig_t config;
// 填写 config 的其他字段
config.attrs = &domainAttr;
config.numAttrs = 1;
cudaLaunchKernelEx(&config, myKernel, kernelArg1, kernelArg2...);
```

```cpp
// 为流设置映射的示例
// （对于从计算能力 9.0 开始的流而言，这是默认映射
```

,→(Hopper) 或更高版本，除非

```cpp
// 显式设置，这里仅为说明而提供）
cudaLaunchAttributeValue mapAttr;
mapAttr.memSyncDomainMap.default_ = 0;
mapAttr.memSyncDomainMap.remote = 1;
cudaStreamSetAttribute(stream, cudaLaunchAttributeMemSyncDomainMap, &mapAttr);
// 将不同流映射到不同物理域的示例，忽略
// 逻辑域设置
cudaLaunchAttributeValue mapAttr;
mapAttr.memSyncDomainMap.default_ = 0;
mapAttr.memSyncDomainMap.remote = 0;
cudaStreamSetAttribute(streamA, cudaLaunchAttributeMemSyncDomainMap, &
```

,→mapAttr);

```cpp
mapAttr.memSyncDomainMap.default_ = 1;
mapAttr.memSyncDomainMap.remote = 1;
cudaStreamSetAttribute(streamB, cudaLaunchAttributeMemSyncDomainMap, &
```

,→mapAttr); 与其他启动属性一样，这两个属性在 CUDA 流、使用 cudaLaunchKernelEx 的单次启动以及 CUDA graph 中的核函数节点上统一暴露。典型的用法是如上所述，在流一级设置映射，在启动一级设置逻辑域（或用逻辑域括起一段流的使用）。在流捕获期间，两个属性都会被复制到 graph 节点。Graph 从节点自身获取这两个属性，这实质上是一种间接指定物理域的方式。在 graph 被启动到的流上设置的与域相关的属性，在该 graph 的执行中不会被使用。


## 4.17 进程间通信

通过使用进程间通信（IPC）API 和可 IPC 共享的内存缓冲区，可以支持由不同主机进程管理的多个 GPU 之间的通信：创建可在进程之间移植的句柄，随后用它们来获取对等 GPU 上设备内存的进程内本地设备指针。由主机线程创建的任何设备内存指针或事件句柄都可以被同一进程内的任何其他线程直接引用。然而，设备指针或事件句柄在创建它们的进程之外无效，因此不能被属于不同进程的线程直接引用。要跨进程访问设备内存和 CUDA 事件，应用程序必须使用 CUDA 进程间通信（IPC）或虚拟内存管理 API，创建可通过标准主机操作系统 IPC 机制（例如进程间共享内存或文件）与其他进程共享的进程可移植句柄。一旦进程可移植句柄已在进程之间交换完毕，就必须使用 CUDA IPC 或 VMM API 从这些句柄中获取进程内本地设备指针。此后，进程内本地设备指针的使用方式与在单个进程内完全相同。用于单节点、单一操作系统实例内 IPC 的同类可移植句柄方法，同样也用于多节点 NVLink 互联集群中各 GPU 之间的点对点通信。在多节点场景下，参与通信的 GPU 由运行在各集群节点上独立操作系统实例中的进程管理，因此需要在操作系统实例这一层级之上提供额外的抽象。多节点对等通信是通过在多节点 GPU 对等端之间创建并交换所谓的“fabric”句柄来实现的，随后在与多节点 rank 对应的参与进程和操作系统实例中获取进程内本地设备指针。有关用于建立和交换进程可移植句柄、以及节点和操作系统实例可移植句柄的具体 API（这些句柄用于获取供 GPU 通信之用的进程内本地设备指针），请参见下文（单节点 CUDA IPC）和 ref::virtual-memory-management。

**Note**

将 CUDA IPC API 和虚拟内存管理（VMM）API 用于 IPC 时，各自都有其优点和局限。CUDA IPC API 目前仅支持 Linux 平台。CUDA 虚拟内存管理 API 允许在内存分配时对每个分配的对端可访问性和共享性进行控制，但需要使用 CUDA Driver API。

4.17.1. 使用传统进程间通信 API 的 IPC

要在进程之间共享设备内存指针和事件，应用程序必须使用 CUDA 进程间通信 API，该 API 在参考手册中有详细说明。IPC API 允许应用程序使用 cudaIpcGetMemHandle() 获取给定设备内存指针的 IPC 句柄。CUDA IPC 句柄可以通过标准的主机操作系统 IPC 机制（例如进程间共享内存或文件）传递给另一个进程。cudaIpcOpenMemHandle() 使用该 IPC 句柄来获取一个有效的设备指针，该指针可在另一个进程中使用。事件句柄也可以使用类似的入口点来共享。使用 IPC API 的一个示例是：单个主进程生成一批输入数据，并将这些数据提供给多个从进程，而无需重新生成或复制数据。

**Note**

IPC API 仅支持 Linux。

请注意，IPC API 不支持 cudaMallocManaged 分配。使用 CUDA IPC 相互通信的应用程序应当使用相同的 CUDA 驱动和运行时进行编译、链接和运行。出于性能原因，cudaMalloc() 所做的分配可能是从更大的内存块中二次分配而来的。在这种情况下，CUDA IPC API 将共享整个底层内存块，这可能导致其他二次分配也被共享，从而可能在进程之间造成信息泄露。为防止这种情况，建议只共享大小按 2MiB 对齐的分配。

在计算能力为 7.x 及以上的 L4T 和嵌入式 Linux Tegra 设备上，仅支持 IPC 事件共享 API。IPC 内存共享 API 在 Tegra 平台上不受支持。


### 4.17.2 使用虚拟内存管理 API 的 IPC

CUDA 虚拟内存管理 API 允许创建可 IPC 共享的内存分配，并通过操作系统专用的 IPC 句柄数据结构支持多种操作系统。


## 4.18 虚拟内存管理

在 CUDA 编程模型中，内存分配调用（例如 cudaMalloc()）返回 GPU 内存中的一个内存地址。该地址可用于任何 CUDA API，也可在设备核函数内部使用。开发者可以通过 cudaEnablePeerAccess 为这些内存分配启用对等设备访问。这样一来，不同设备上的核函数就可以访问相同的数据。然而，过去和未来的所有用户分配也会一并映射到目标对等设备。这可能导致用户无意中为将所有 cudaMalloc 分配映射到对等设备付出运行时开销。在大多数情况下，应用程序只把少数几个分配与另一台设备共享。通常没有必要把全部分配映射到所有设备。此外，把这一做法推广到多节点场景本身也会变得非常困难。CUDA 提供了一套虚拟内存管理（VMM）API，让开发者能够对这一过程进行显式的低层控制。虚拟内存分配是一个由操作系统和内存管理单元（MMU）共同管理的复杂过程，它分为两个关键阶段。首先，操作系统为程序预留一段连续的虚拟地址范围，但不分配任何物理内存。随后，当程序第一次尝试使用该内存时，操作系统提交这些虚拟地址，按需为虚拟页分配物理存储。CUDA 的 VMM API 把类似的概念引入 GPU 内存管理，允许开发者显式预留一段虚拟地址范围，随后再将其映射到物理 GPU 内存。借助 VMM，应用程序可以有针对性地选择某些分配供其他设备访问。VMM API 让复杂的应用能够更高效地跨多块 GPU（以及多个 CPU 核心）管理内存。通过对内存预留、映射和访问权限进行手动控制，VMM API 支持细粒度数据共享、零拷贝传输和自定义内存分配器等高级技术。CUDA VMM API 为用户管理应用中的 GPU 内存提供了细粒度控制。开发者可以通过以下几种关键方式从 VMM API 中获益：

- 对虚拟内存和物理内存进行细粒度控制，从而可以把非连续的物理内存块分配并映射到连续的虚拟地址空间中。这有助于减少 GPU 内存碎片并提高内存利用率，对于深度神经网络训练这类大型工作负载尤其如此。
- 通过将虚拟地址空间的预留与物理内存分配分离，实现高效的内存分配和释放。开发者可以预留大块虚拟内存区域，并按需映射物理内存，而无需代价高昂的内存拷贝或重新分配，从而提升动态数据结构和可变大小内存分配的性能。
- 能够动态扩展 GPU 内存分配，无需拷贝并重新分配全部数据，类似于 CPU 内存管理中 realloc 或 std::vector 的工作方式。这支持更灵活、更高效的 GPU 内存使用模式。
- 通过提供低层 API 来提升开发者生产率和应用性能，使得可以构建复杂的内存分配器和缓存管理系统，例如

动态管理大语言模型中的键值缓存，从而提升吞吐量并改善延迟表现。

- CUDA VMM API 在分布式多 GPU 场景中极具价值，因为它支持跨多块 GPU 高效地共享和访问内存。通过将虚拟地址与物理内存解耦，该 API 允许开发者创建一个统一的虚拟地址空间，其中数据可以动态映射到不同的 GPU。这优化了内存使用并减少了数据传输开销。例如，NVIDIA 的 NCCL 和 NVSHMEM 等库都积极使用 VMM。

总之，CUDA VMM API 为开发者提供了超越传统类似 malloc 抽象的高级工具，可实现精细、高效、灵活且可扩展的 GPU 内存管理，这对高性能和大内存应用而言非常重要

**Note**

本节所述的这套 API 要求系统支持 UVA。请参见「虚拟

内存管理 API」一节。


### 4.18.1 预备知识


#### 4.18.1.1 定义

Fabric 内存：Fabric 内存是指可通过高速互连 fabric（如 NVIDIA 的 NVLink 和 NVSwitch）访问的内存。这种 fabric 在多个 GPU 或节点之间提供内存一致性和高带宽通信层，使它们能够像内存挂接在统一的 fabric 上那样高效地共享内存，而不是彼此隔离在各个设备上。CUDA 12.4 及更高版本提供了 VMM 分配句柄类型 CU_MEM_HANDLE_TYPE_FABRIC。在受支持的平台上，并且只要 NVIDIA IMEX 守护进程正在运行，该分配句柄类型就不仅能通过任意通信机制（例如 MPI）在节点内共享分配，还能进行跨节点共享。这允许多节点 NVLink 系统中的 GPU 映射同一 NVLink fabric 上所有其他 GPU 的内存，即使它们位于不同节点。

**Note**

这里描述的 fabric 内存是以地址为中心的：对端的物理内存被映射到

本地虚拟地址空间中，并通过普通的加载和存储进行访问。Compute fabric transport

则在同一 NVLink fabric 之上提供了一个互补的、以资源为中心的模型，它针对一个命名的逻辑端点（而不是某个

被映射的地址）以异步的 put、get 和归约操作来移动数据。它会报告明确的逐操作完成状态，因此适合那些需要关注 fabric 错误恢复的大规模 fabric。内存句柄：在 VMM 中，句柄是表示物理内存分配的不透明标识符。这些句柄是低层 CUDA VMM API 中管理内存的核心。它们可以对可被映射到虚拟地址空间中的物理内存对象进行灵活控制。一个句柄唯一地标识一个物理内存分配。句柄充当对内存资源的抽象引用，而不暴露直接指针。句柄支持诸如跨进程或跨设备导出和导入内存之类的操作，从而促进内存共享与虚拟化。IMEX 通道：IMEX 这个名字代表 internode memory exchange（节点间内存交换），是 NVIDIA 针对跨不同节点的 GPU 间通信方案的一部分。IMEX 通道是一项 GPU 驱动特性，在 IMEX 域内的多用户或多节点环境中提供基于用户的内存隔离。IMEX 通道充当一种安全与隔离机制。

IMEX 通道与 fabric 句柄直接相关，并且在多节点 GPU 通信中必须启用。当一个 GPU 分配内存并希望使其可被不同节点上的 GPU 访问时，它首先需要为该内存导出一个句柄。在这一导出过程中会使用 IMEX 通道来生成安全的 fabric 句柄，该句柄只能由具有正确通道访问权限的远程进程导入。单播内存访问：在 VMM API 的语境下，单播内存访问是指由特定设备或进程受控地将物理内存直接映射到一段唯一的虚拟地址范围并对其访问。与把访问广播给多个设备不同，单播内存访问意味着某个特定的 GPU 设备被授予对一段已预留虚拟地址范围的显式读/写权限，而该范围映射到一个物理内存分配。多播内存访问：在 VMM API 的语境下，多播内存访问是指使用多播机制，将单一的物理内存分配或区域同时映射到多个设备的虚拟地址空间的能力。这使数据能够以一对多的方式在多个 GPU 之间高效共享，减少冗余数据传输并提升通信效率。NVIDIA 的 CUDA VMM API 支持创建多播对象，将来自多个设备的物理内存分配绑定在一起。


#### 4.18.1.2 支持性查询

应用程序在尝试使用某项特性之前应当先查询该特性是否受支持，因为其可用性会随 GPU 架构、驱动版本以及所使用的具体软件库而变化。以下各节详细说明如何以编程方式检查所需的支持。VMM 支持 在尝试使用 VMM API 之前，应用程序必须确保其所要使用的设备支持 CUDA 虚拟内存管理。下面的代码示例展示了如何查询 VMM 支持：

```cpp
int deviceSupportsVmm;
CUresult result = cuDeviceGetAttribute(&deviceSupportsVmm, CU_DEVICE_
```

,→ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device);

```cpp
if (deviceSupportsVmm != 0) {
    // `device` 支持虚拟内存管理
}
```

Fabric 内存支持：在尝试使用 fabric 内存之前，应用程序必须确保其所要使用的设备支持 fabric 内存。下面的代码示例展示了如何查询 fabric 内存支持：

```cpp
int deviceSupportsFabricMem;
CUresult result = cuDeviceGetAttribute(&deviceSupportsFabricMem, CU_DEVICE_
```

,→ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, device);

```cpp
if (deviceSupportsFabricMem != 0) {
    // `device` 支持 Fabric 内存
}
```

除了使用 CU_MEM_HANDLE_TYPE_FABRIC 作为句柄类型，以及不需要使用操作系统原生的进程间通信机制来交换可共享句柄之外，使用 fabric 内存与其他分配句柄类型并无差别。IMEX 通道支持 在一个 IMEX 域内，IMEX 通道支持在多用户环境中进行安全的内存共享。NVIDIA 驱动通过创建一个字符设备 nvidia-caps-imex-channels 来实现这一点。要使用基于 fabric 句柄的共享，用户应验证以下两点：

- 第一，应用程序必须验证该设备在 /proc/devices 下存在：

```cpp
# cat /proc/devices | grep nvidia
195 nvidia
195 nvidiactl
234 nvidia-caps-imex-channels
509 nvidia-nvswitch
nvidia-caps-imex-channels 设备应具有一个主设备号（例如 234）。
```

- 第二，要让两个 CUDA 进程（一个导出方和一个导入方）共享内存，它们必须都能访问同一个 IMEX 通道文件。这些文件（例如 /dev/nvidia-caps-imexchannels/channel0）是表示各个 IMEX 通道的节点。系统管理员必须创建这些文件，例如使用 mknod() 命令。

```cpp
# mknod /dev/nvidia-caps-imex-channels/channelN c <major_number> 0
该命令使用从
/proc/devices 中获得的主设备号来创建 channelN。
```

**Note**
默认情况下，如果指定了 NVreg_CreateImexChannel0 模块参数，驱动可以创建 channel0

。多播对象支持：在尝试使用多播对象之前，应用程序必须确保其所要使用的设备支持多播对象。下面的代码示例展示了如何查询多播对象支持：

```cpp
int deviceSupportsMultiCast;
CUresult result = cuDeviceGetAttribute(&deviceSupportsMultiCast, CU_DEVICE_
```

,→ATTRIBUTE_MULTICAST_SUPPORTED, device);

```cpp
if (deviceSupportsMultiCast != 0) {
    // `device` 支持多播对象
}
```


### 4.18.2 API 概览

VMM API 为开发者提供了对虚拟内存管理的细粒度控制。VMM 是一个非常低层的 API，需要直接使用 CUDA Driver API。这一多用途 API 既可用于单节点环境，也可用于多节点环境。要有效地使用 VMM，开发者必须牢固掌握内存管理中的若干关键概念：

- 掌握操作系统的虚拟内存基础原理，包括它如何处理页和地址空间
- 理解内存层次结构和硬件特性（这是必需的）
- 熟悉进程间通信（IPC）方法，例如套接字或消息传递
- 对内存访问权限的安全性有基本了解

![Figure 55](figures/fig-55.png)

**图 55：** VMM 使用概览。该图勾勒出使用 VMM 所需的一系列步骤。整个流程首先从评估环境配置开始。基于该评估，用户必须做出一个关键的初始选择：是使用 fabric 内存句柄，还是使用操作系统专用的句柄。后续的步骤会因最初所选的句柄类型而不同。然而，最终的内存管理操作——具体而言即对已分配内存的映射、预留以及访问权限设置——无论选择了哪种句柄类型都是相同的。

VMM API 的工作流程包含一系列用于内存管理的步骤，其重点是在不同设备或进程之间共享内存。首先，开发者必须在源设备上分配物理内存。为了便于共享，VMM API 使用句柄把必要的信息传递给目标设备或进程。用户必须导出用于共享的句柄，该句柄可以是操作系统专用的句柄，也可以是 fabric 专用的句柄。操作系统专用的句柄仅限于单节点上的进程间通信，而 fabric 专用的句柄更为通用，既可用于单节点也可用于多节点环境。需要注意，使用 fabric 专用的句柄需要启用 IMEX 通道。句柄导出之后，必须使用某种进程间通信协议把它共享给接收方进程（一个或多个），具体方法由开发者自行选择。接收方进程随后使用 VMM API 导入该句柄。在句柄被成功导出、共享和导入之后，源进程和目标进程都必须预留虚拟地址空间，用于映射已分配的物理内存。最后一步是为每个设备设置内存访问权限，以确保建立正确的权限。整个流程（包括两种句柄方式）在配套的图中有更详细的说明。


### 4.18.3 单播内存共享

GPU 内存共享既可以发生在同一台拥有多块 GPU 的机器上，也可以跨多台机器组成的网络进行。该流程包含以下步骤：

- 分配并导出：一块 GPU 上的 CUDA 程序分配内存，并获取与之对应的可共享句柄。
- 共享并导入：随后使用 IPC、MPI 或 NCCL 等方式把该句柄发送到该节点上的其他程序。在接收端 GPU 上，CUDA 驱动导入该句柄并创建所需的内存对象。
- 预留并映射：驱动创建一个映射，将程序的虚拟地址（VA）映射到 GPU 的物理地址（PA），再映射到其网络 Fabric 地址（FA）。
- 访问权限：为该分配设置访问权限。
- 释放内存：程序执行结束时释放所有分配。

![Figure 56](figures/fig-56.png)

**图 56：** 单播内存共享示例


#### 4.18.3.1 分配并导出

分配物理内存 使用虚拟内存管理 API 进行内存分配的第一步，是创建一个为该分配提供后备存储的物理内存块。为了分配物理内存，应用程序必须使用 cuMemCreate API。由该函数创建的分配没有任何设备或主机映射。函数参数 CUmemGenericAllocationHandle 描述了待分配内存的属性，例如分配的位置、该分配是否要共享给另一个进程（或图形 API），或者待分配内存的物理属性。用户必须确保所请求分配的大小按合适的粒度对齐。有关分配粒度要求的信息，可以使用 cuMemGetAllocationGranularity 查询。

操作系统专用句柄（Linux）

```cpp
CUmemGenericAllocationHandle allocatePhysicalMemory(int device, size_t size) {
    CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_
```

,→DESCRIPTOR;

```cpp
CUmemAllocationProp prop = {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
prop.location.id = device;
prop.requestedHandleType = handleType;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_
```

,→GRANULARITY_MINIMUM);

```cpp
    // 确保 size 满足该分配的粒度要求
    size_t padded_size = ROUND_UP(size, granularity);
    // 分配物理内存
    CUmemGenericAllocationHandle allocHandle;
    cuMemCreate(&allocHandle, padded_size, &prop, 0);
    return allocHandle;
}
```

Fabric 句柄

```cpp
CUmemGenericAllocationHandle allocatePhysicalMemory(int device, size_t size) {
    CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = device;
    prop.requestedHandleType = handleType;
    size_t granularity = 0;
    cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_
```

,→GRANULARITY_MINIMUM);

```cpp
// 确保 size 满足该分配的粒度要求
size_t padded_size = ROUND_UP(size, granularity);
```

```cpp
    // 分配物理内存
    CUmemGenericAllocationHandle allocHandle;
    cuMemCreate(&allocHandle, padded_size, &prop, 0);
    return allocHandle;
}
```

**Note**

由 cuMemCreate 分配的内存由其返回的 CUmemGenericAllocationHandle

引用。请注意，该引用不是一个指针，并且其内存尚不可访问。

**Note**

分配句柄的属性可以使用 cuMemGetAllocationPropertiesFromHandle 查询。


## 在局部性域中分配设备内存

若要在特定局部性域中分配设备内存，请将 CUmemAllocationProp::location.type 设置为 CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN。设置 CUmemAllocationProp::location.localized 的两个成员：deviceId 标识 GPU，localityDomainId 标识该 GPU 上一个有效的局部性域。可以使用 cuDeviceGetAttribute 和 CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT 查询有效局部性域的数量。分配大小必须是为 localized 分配属性返回的最小粒度的整数倍：

```cpp
CUmemAllocationProp prop {};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
prop.location.localized.deviceId = device;
prop.location.localized.localityDomainId = localityDomainId;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop, CU_MEM_ALLOC_GRANULARITY_
```

,→MINIMUM);

```cpp
size_t alignedSize = ((size + granularity - 1) / granularity) * granularity;
CUmemGenericAllocationHandle allocationHandle {};
cuMemCreate(&allocationHandle, alignedSize, &prop, 0);
```

返回的句柄可与其他 VMM 分配一样，使用相同的预留、映射、访问控制和释放 API。在只有一个局部性域的设备上，请求局部性域 0 等价于使用 CU_MEM_LOCATION_TYPE_DEVICE 创建的整设备分配；所得分配报告其位置类型为 CU_MEM_LOCATION_TYPE_DEVICE。关于整体编程模型，请参见「局部性域」一节。

导出内存句柄 CUDA 虚拟内存管理 API 暴露了一种新的进程间通信机制，它使用句柄来交换有关分配和物理地址空间的信息。可以为操作系统专用 IPC 或 fabric 专用 IPC 导出手柄。操作系统专用的 IPC 句柄只能在单节点配置中使用。fabric 专用的句柄则可用于单节点或多节点配置。


## 操作系统专用句柄（Linux）

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_
```

,→DESCRIPTOR;

```cpp
CUmemGenericAllocationHandle handle = allocatePhysicalMemory(0, 1<<21);
int fd;
cuMemExportToShareableHandle(&fd, handle, handleType, 0);
```

Fabric 句柄

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
CUmemGenericAllocationHandle handle = allocatePhysicalMemory(0, 1<<21);
CUmemFabricHandle fh;
cuMemExportToShareableHandle(&fh, handle, handleType, 0);
```

**Note**

操作系统专用句柄要求所有进程都属于同一个操作系统。

**Note**

fabric 专用句柄要求由系统管理员启用 IMEX 通道。

memMapIpcDrv 示例可用作将 IPC 与 VMM 分配结合使用的示例。


#### 4.18.3.2 共享并导入

共享内存句柄 句柄导出之后，必须使用某种进程间通信协议把它共享给接收方进程（一个或多个）。开发者可以自由选择任何方法来共享该句柄。具体使用哪种 IPC 方法取决于应用的设计和运行环境。常见方法包括操作系统专用的进程间套接字和分布式消息传递。使用操作系统专用 IPC 可以获得高性能传输，但仅限于同一台机器上的进程，且不具备可移植性。fabric 专用 IPC 更简单、也更易移植。不过，fabric 专用 IPC 需要系统级支持。所选方法必须安全、可靠地把句柄数据传送给目标进程，使其能够用于导入内存并建立有效的映射。选择 IPC 方法时的灵活性，使 VMM API 能够集成到各种系统架构中，从单节点应用一直到分布式多节点配置。在下面的代码片段中，我们将给出使用套接字编程和 MPI 两种方式共享与接收句柄的示例。

发送：操作系统专用 IPC（Linux）

```cpp
int ipcSendShareableHandle(int socket, int fd, pid_t process) {
    struct msghdr msg;
    struct iovec iov[1];
    union {
        struct cmsghdr cm;
        char* control;
    } control_un;
    size_t sizeof_control = CMSG_SPACE(sizeof(int)) * sizeof(char);
    control_un.control = (char*) malloc(sizeof_control);
    struct cmsghdr *cmptr;
    ssize_t readResult;
    struct sockaddr_un cliaddr;
    socklen_t len = sizeof(cliaddr);
    // 构造客户端地址，用于把此可共享句柄发送到
    memset(&cliaddr, 0, sizeof(cliaddr));
    cliaddr.sun_family = AF_UNIX;
    char temp[20];
    sprintf(temp, "%s%u", "/tmp/", process);
    strcpy(cliaddr.sun_path, temp);
    len = sizeof(cliaddr);
    // 向客户端发送相应的可共享句柄
    int sendfd = fd;
    msg.msg_control = control_un.control;
    msg.msg_controllen = sizeof_control;
    cmptr = CMSG_FIRSTHDR(&msg);
    cmptr->cmsg_len = CMSG_LEN(sizeof(int));
    cmptr->cmsg_level = SOL_SOCKET;
    cmptr->cmsg_type = SCM_RIGHTS;
    memmove(CMSG_DATA(cmptr), &sendfd, sizeof(sendfd));
    msg.msg_name = (void *)&cliaddr;
    msg.msg_namelen = sizeof(struct sockaddr_un);
    iov[0].iov_base = (void *)"";
    iov[0].iov_len = 1;
    msg.msg_iov = iov;
    msg.msg_iovlen = 1;
    ssize_t sendResult = sendmsg(socket, &msg, 0);
    if (sendResult <= 0) {
        perror("IPC failure: Sending data over socket failed");
        free(control_un.control);
        return -1;
```

```cpp
    }
    free(control_un.control);
    return 0;
}
```

发送：操作系统专用 IPC（WIN）

```cpp
int ipcSendShareableHandle(HANDLE *handle, HANDLE &shareableHandle, PROCESS_
```

,→INFORMATION process) {

```cpp
HANDLE hProcess = OpenProcess(PROCESS_DUP_HANDLE, FALSE, process.
```

,→dwProcessId);

```cpp
HANDLE hDup = INVALID_HANDLE_VALUE;
DuplicateHandle(GetCurrentProcess(), shareableHandle, hProcess, &hDup, 0,
```

,→FALSE, DUPLICATE_SAME_ACCESS);

```cpp
DWORD cbWritten;
WriteFile(handle->hMailslot[i], &hDup, (DWORD)sizeof(hDup), &cbWritten,
```

,→(LPOVERLAPPED)NULL);

```cpp
    CloseHandle(hProcess);
    return 0;
}
```

发送：Fabric IPC

```cpp
MPI_Send(&fh, sizeof(CUmemFabricHandle), MPI_BYTE, 1, 0, MPI_COMM_WORLD);
```

接收：操作系统专用 IPC（Linux）

```cpp
int ipcRecvShareableHandle(int socket, int* fd) {
    struct msghdr msg = {0};
    struct iovec iov[1];
    struct cmsghdr cm;
    // 使用联合体以保证控制数组的对齐要求
    union {
        struct cmsghdr cm;
        // 这在 QNX 上不起作用，因为 QNX 的 CMSG_SPACE 会调用 __cmsg_alignbytes
        // 而 __cmsg_alignbytes 是运行时函数而不是编译期
```

,→宏

```cpp
    // char control[CMSG_SPACE(sizeof(int))]
    char* control;
} control_un;
size_t sizeof_control = CMSG_SPACE(sizeof(int)) * sizeof(char);
control_un.control = (char*) malloc(sizeof_control);
struct cmsghdr *cmptr;
ssize_t n;
int receivedfd;
char dummy_buffer[1];
ssize_t sendResult;
```

```cpp
msg.msg_control = control_un.control;
msg.msg_controllen = sizeof_control;
iov[0].iov_base = (void *)dummy_buffer;
iov[0].iov_len = sizeof(dummy_buffer);
msg.msg_iov = iov;
msg.msg_iovlen = 1;
if ((n = recvmsg(socket, &msg, 0)) <= 0) {
    perror("IPC failure: Receiving data over socket failed");
    free(control_un.control);
    return -1;
}
if (((cmptr = CMSG_FIRSTHDR(&msg)) != NULL) &&
    (cmptr->cmsg_len == CMSG_LEN(sizeof(int)))) {
    if ((cmptr->cmsg_level != SOL_SOCKET) || (cmptr->cmsg_type != SCM_
```

,→RIGHTS)) {

```cpp
        free(control_un.control);
        return -1;
        }
        memmove(&receivedfd, CMSG_DATA(cmptr), sizeof(receivedfd));
        *fd = receivedfd;
    } else {
        free(control_un.control);
        return -1;
    }
    free(control_un.control);
    return 0;
}
```

接收：操作系统专用 IPC（WIN）

```cpp
int ipcRecvShareableHandle(HANDLE &handle, HANDLE *shareableHandle) {
    DWORD cbRead;
    ReadFile(handle, shareableHandle, (DWORD)sizeof(*shareableHandles), &
```

,→cbRead, NULL);

```cpp
    return 0;
}
```

接收：Fabric IPC

```cpp
MPI_Recv(&fh, sizeof(CUmemFabricHandle), MPI_BYTE, 1, 0, MPI_COMM_WORLD);
```

导入内存句柄 同样，用户可以为操作系统专用 IPC 或 fabric 专用 IPC 导入句柄。操作系统专用的 IPC 句柄只能用于单节点。fabric 专用句柄可用于单节点或多节点。


## 操作系统专用句柄（Linux）

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_POSIX_FILE_
```

,→DESCRIPTOR;

```cpp
cuMemImportFromShareableHandle(handle, (void*) &fd, handleType);
```

Fabric 句柄

```cpp
CUmemAllocationHandleType handleType = CU_MEM_HANDLE_TYPE_FABRIC;
cuMemImportFromShareableHandle(handle, (void*) &fh, handleType);
```


#### 4.18.3.3 预留并映射


## 预留虚拟地址范围

由于在 VMM 中地址与内存的概念是不同的，应用程序必须划出一段地址范围，用来容纳由 cuMemCreate 所做的内存分配。所预留的地址范围必须至少与用户打算放入其中所有物理内存分配的大小之和一样大。应用程序可以通过向 cuMemAddressReserve 传入适当的参数来预留一段虚拟地址范围。获得的地址范围不会关联任何设备或主机物理内存。所预留的虚拟地址范围可以映射到系统中任意设备所拥有的内存块，从而为应用程序提供一段连续的 VA 范围，其后备存储由属于不同设备的内存提供并映射。应用程序应当使用 cuMemAddressFree 把虚拟地址范围交还给 CUDA。用户必须确保在调用 cuMemAddressFree 之前整个 VA 范围都已解除映射。这些函数在概念上类似于 Linux 上的 mmap 和 munmap，或 Windows 上的 VirtualAlloc 和 VirtualFree。下面的代码片段展示了该函数的用法：

```cpp
CUdeviceptr ptr;
// `ptr` 保存所返回的已预留虚拟地址范围的起始地址。
CUresult result = cuMemAddressReserve(&ptr, size, 0, 0, 0); // 对齐 = 0
```

,→表示默认对齐

## 映射内存

前两节中分配的物理内存与划出的虚拟地址空间，代表了 VMM API 所引入的内存与地址之分。要使已分配的内存可用，用户必须将该内存映射到地址空间。通过 `cuMemAddressReserve` 获得的地址范围，以及通过 `cuMemCreate` 或 `cuMemImportFromShareableHandle` 获得的物理分配，必须使用 `cuMemMap` 彼此关联。只要用户已划出足够的地址空间，就可以把来自多个设备的分配关联到连续的虚拟地址范围内。要解耦物理分配与地址范围，用户必须使用 `cuMemUnmap` 取消映射该地址。用户可以按需多次将内存映射到同一地址范围以及取消映射，只要确保不会尝试在已经映射的 VA 范围预留上创建映射。以下代码片段说明了该函数的用法：

```cpp
CUdeviceptr ptr;
// `ptr`：此前由
```

,→cuMemAddressReserve 预留的地址范围内的地址。

```cpp
// `allocHandle`：先前调用
```

,→cuMemCreate 获得的 CUmemGenericAllocationHandle。

```cpp
CUresult result = cuMemMap(ptr, size, 0, allocHandle, 0);
```


#### 4.18.3.4 访问权限

CUDA 的虚拟内存管理 API 使应用程序能够通过访问控制机制显式保护其 VA 范围。使用 `cuMemMap` 将分配映射到地址范围的某个区域并不会使该地址可访问；若被 CUDA 核函数访问，会导致程序崩溃。用户必须使用 `cuMemSetAccess` 函数，在源设备与访问设备上专门选择访问控制。这允许或限制特定设备对已映射地址范围的访问。以下代码片段说明了该函数的用法：

```cpp
void setAccessOnDevice(int device, CUdeviceptr ptr, size_t size) {
    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = device;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // 使该地址可访问
    cuMemSetAccess(ptr, size, &accessDesc, 1);
}
```

VMM 所暴露的访问控制机制使用户能够明确指定希望与系统上其他对等设备共享哪些分配。如前所述，`cudaEnablePeerAccess` 会强制使所有先前及未来通过 `cudaMalloc` 完成的分配都映射到目标对等设备。在许多情况下这很方便，因为用户不必担心跟踪每个分配到系统中每个设备的映射状态。但这种方法有性能影响。借助分配粒度的访问控制，VMM 能以最小开销实现对等映射。可将 `vectorAddMMAP` 示例用作使用虚拟内存管理 API 的参考。


#### 4.18.3.5 释放内存

要释放已分配的内存和地址空间，源进程与目标进程都应按该顺序使用 `cuMemUnmap`、`cuMemRelease` 和 `cuMemAddressFree` 函数。`cuMemUnmap` 函数将先前映射的内存区域从地址范围中取消映射，从而有效地将物理内存与预留的虚拟地址空间分离。接下来，`cuMemRelease` 释放先前创建的物理内存，将其归还给系统。最后，`cuMemAddressFree` 释放先前预留的虚拟地址范围，使其可供将来使用。这一特定顺序可确保物理内存与虚拟地址空间均得到干净、完整的释放。

```cpp
cuMemUnmap(ptr, size);
cuMemRelease(handle);
cuMemAddressFree(ptr, size);
```

**注意**

在特定于 OS 的情况下，必须使用 `fclose` 关闭导出的句柄。此步骤不适用于基于 fabric 的情况。


### 4.18.4 组播内存共享

组播对象管理 API 为应用程序提供了创建组播对象的方式，并结合上文所述的虚拟内存管理 API，使应用程序能够在受支持的、经 NVSwitch 连接的 NVLink 相连 GPU 上利用 NVLink SHARP。NVLink SHARP 允许 CUDA 应用程序利用 fabric 内计算，加速经 NVSwitch 连接的 GPU 之间的广播与归约等操作。为此，多个经 NVLink 连接的 GPU 组成一个组播团队，团队中的每个 GPU 用物理内存为组播对象提供后备。因此，由 N 个 GPU 组成的组播团队拥有组播对象的 N 个物理副本，每个副本本地于一个参与 GPU。使用组播对象映射的 multimem PTX 指令会作用于该组播对象的所有副本。要使用组播对象，应用程序需要

- 查询组播支持。
- 使用 `cuMulticastCreate` 创建组播句柄。
- 将组播句柄共享给所有控制应参与组播团队的 GPU 的进程。这与上文所述的 `cuMemExportToShareableHandle` 配合使用。
- 使用 `cuMulticastAddDevice` 添加所有应参与组播团队的 GPU。
- 对每个参与 GPU，将按上文所述用 `cuMemCreate` 分配的物理内存绑定到组播句柄。在任何设备上绑定内存之前，必须先将所有设备添加到组播团队。
- 预留地址范围，映射组播句柄并按上文针对常规单播映射所述设置访问权限。同一物理内存的单播与组播映射是可能的。关于如何确保同一物理内存的多个映射之间的一致性，请参见虚拟别名支持一节。
- 对组播映射使用 multimem PTX 指令。

Multi GPU Programming Models GitHub 仓库中的 `multi_node_p2p` 示例包含一个完整示例，使用包括组播对象在内的 fabric 内存以利用 NVLink SHARP。请注意，此示例面向 NCCL 或 NVSHMEM 等库的开发者。它展示了像 NVSHMEM 这样的更高层编程模型如何在（多节点）NVLink 域内部工作。应用程序开发者一般应使用更高层的 MPI、NCCL 或 NVSHMEM 接口，而不是此 API。

**注意**

此处所述的组播共享将组播对象映射到每个设备的虚拟地址空间，并用 multimem 指令对其操作——这是以地址为中心的模型。Compute fabric

transport 提供了以资源为中心的对应物，即组播逻辑端点，它在 NVLink fabric 上为组播团队提供服务，而无需将对象映射到本地地址空间。

它报告显式的按操作完成状态，因此适合在 fabric 错误

恢复成为关注点的大型 fabric 上使用。


#### 4.18.4.1 分配组播对象

可使用 `cuMulticastCreate` 创建组播对象：

```cpp
CUmemGenericAllocationHandle createMCHandle(int numDevices, size_t size) {
    CUmemAllocationProp mcProp = {};
```

```cpp
mcProp.numDevices = numDevices;
mcProp.handleTypes = CU_MEM_HANDLE_TYPE_FABRIC; // 或在单节点上 CU_
```

,→MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR

```cpp
size_t granularity = 0;
cuMulticastGetGranularity(&granularity, &mcProp, CU_MEM_ALLOC_GRANULARITY_
```

,→MINIMUM);

```cpp
// 确保 size 满足该分配的粒度要求
size_t padded_size = ROUND_UP(size, granularity);
mcProp.size = padded_size;
// 创建组播对象，此时尚无任何设备与物理内存
```

,→与之关联

```cpp
    CUmemGenericAllocationHandle mcHandle;
    cuMulticastCreate(&mcHandle, &mcProp);
    return mcHandle;
}
```


#### 4.18.4.2 向组播对象添加设备

可使用 `cuMulticastAddDevice` 将设备添加到组播团队：

```cpp
cuMulticastAddDevice(&mcHandle, device);
```

在任何设备上的内存绑定到组播对象之前，必须在所有控制参与组播团队的设备的进程上完成此步骤。


#### 4.18.4.3 将内存绑定到组播对象

在创建组播对象并将所有参与设备添加到组播对象之后，需要为每个设备用 `cuMemCreate` 分配的物理内存为其提供后备：

```cpp
cuMulticastBindMem(mcHandle, mcOffset, memHandle, memOffset, size, 0 /*flags*/
```

,→);


#### 4.18.4.4 使用组播映射

要在 CUDA C++ 中使用组播映射，必须通过内联 PTX 使用 multimem PTX 指令：

```cpp
__global__ void all_reduce_norm_barrier_kernel(float* l2_norm,
                                               float* partial_l2_norm_mc,
                                               unsigned int* arrival_counter_
```

,→uc, unsigned int* arrival_counter_mc,

```cpp
const unsigned int expected_
```

,→count) {

```cpp
assert( 1 == blockDim.x * blockDim.y * blockDim.z * gridDim.x * gridDim.y
```

,→* gridDim.z );

```cpp
float l2_norm_sum = 0.0;
```

```cpp
#if __CUDA_ARCH__ >= 900
    // 对所有副本的原子归约
    // 在概念上可视为 __threadfence_system();
```

,→atomicAdd_system(arrival_counter_mc, 1);

```cpp
cuda::ptx::multimem_red(cuda::ptx::release_t, cuda::ptx::scope_sys_t,
```

,→cuda::ptx::op_add_t, arrival_counter_mc, n);

```cpp
// 对同一
```

,→内存 `arrival_counter_uc` 与 `arrival_counter_mc` 的组播 (mc) 与单播 (uc) 访问之间需要栅栏：

```cpp
// - fence.proxy 指令在可能通过不同 proxy
```

,→发生的内存访问之间建立排序

```cpp
// - .proxykind 限定符的 .alias 值指使用
```

,→到同一内存位置的虚拟别名地址所执行的内存访问。

```cpp
// 来自 https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-
```

,→synchronization-and-communication-instructions-membar

```cpp
cuda::ptx::fence_proxy_alias();
// 以 acquire 排序在 UC 映射上自旋等待，直到所有对端在本轮迭代中
```

,→均已到达

```cpp
// 注意：所有 rank 在此核函数之后需要到达另一个屏障，使得
```

,→屏障不可能被

```cpp
// 下一轮迭代中某个 rank 的到达所解除阻塞（若某个其他 rank 较慢）。
cuda::atomic_ref<unsigned int,cuda::thread_scope_system> ac(arrival_
```

,→counter_uc);

```cpp
while (expected_count > ac.load(cuda::memory_order_acquire));
// 从所有副本进行原子加载归约。它不提供排序
```

,→因此可以是 relaxed。

```cpp
asm volatile ("multimem.ld_reduce.relaxed.sys.global.add.f32 %0, [%1];" :
```

,→"=f"(l2_norm_sum) : "l"(partial_l2_norm_mc) : "memory");

```cpp
#else
    #error "ERROR: multimem instructions require compute capability 9.0 or
```

,→larger."

```cpp
#endif
    *l2_norm = std::sqrt(l2_norm_sum);
}
```


### 4.18.5 高级配置


#### 4.18.5.1 内存类型

VMM 还为应用程序提供了一种机制，用于分配某些设备可能支持的特殊类型的内存。使用 `cuMemCreate` 时，应用程序可通过 `CUmemAllocationProp::allocFlags` 指定内存类型要求，以选用特定内存特性。应用程序必须确保所请求的内存类型受该设备支持。


#### 4.18.5.2 可压缩内存

可压缩内存可用于加速对具有非结构化稀疏性及其他可压缩数据模式的数据的访问。压缩可按数据情况节省 DRAM bandwidth、L2 读 bandwidth 以及 L2 容量。希望在支持计算数据压缩的设备上分配可压缩内存的应用程序，可将 `CUmemAllocationProp::allocFlags::compressionType` 设置为 `CU_MEM_ALLOCATION_COMP_GENERIC`。用户必须使用 `CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED` 查询设备是否支持 Compute Data Compression。以下代码片段说明了使用 `cuDeviceGetAttribute` 查询可压缩内存支持。

```cpp
int compressionSupported = 0;
cuDeviceGetAttribute(&compressionSupported, CU_DEVICE_ATTRIBUTE_GENERIC_
```

,→COMPRESSION_SUPPORTED, device); 在支持计算数据压缩的设备上，用户必须在分配时选择加入，如下所示：

```cpp
prop.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;
```

出于硬件资源有限等多种原因，分配可能不具有压缩属性。为验证标志是否生效，用户应使用 `cuMemGetAllocationPropertiesFromHandle` 查询已分配内存的属性。

```cpp
CUmemAllocationProp allocationProp = {};
cuMemGetAllocationPropertiesFromHandle(&allocationProp, allocationHandle);
if (allocationProp.allocFlags.compressionType == CU_MEM_ALLOCATION_COMP_
```

,→GENERIC)

```cpp
{
    // 获得了可压缩内存分配
}
```


#### 4.18.5.3 虚拟别名支持

虚拟内存管理 API 提供了一种方式，通过对不同虚拟地址多次调用 `cuMemMap`，为同一分配创建多个虚拟内存映射或“proxy”。这称为虚拟别名。除非 PTX ISA 另有说明，对分配的一个 proxy 的写入被视为与同一内存的任何其他 proxy 不一致且不连贯，直到写入设备操作（网格启动、memcpy、memset 等）完成。在写入设备操作之前已存在于 GPU 上、但在写入设备操作完成后才读取的网格，也被视为具有不一致且不连贯的 proxy。例如，假设设备指针 A 和 B 是同一内存分配的虚拟别名，以下片段被视为未定义：

```cpp
__global__ void foo(char *A, char *B) {
  *A = 0x1;
  printf("%d\n", *B); // 未定义行为！*B 可能取先前的值，
// 或某个中间值。
}
```

以下是已定义行为，假设这两个核函数按单调顺序排列（通过流或事件）。

```cpp
__global__ void foo1(char *A) {
  *A = 0x1;
}
__global__ void foo2(char *B) {
  printf("%d\n", *B); // *B == *A == 0x1，假设 foo2 等待 foo1
// 完成后再启动
}
cudaMemcpyAsync(B, input, size, stream1); // 在操作边界上允许别名
//
foo1<<<1,1,0,stream1>>>(A); // 允许 foo1 访问 A。
cudaEventRecord(event, stream1);
cudaStreamWaitEvent(stream2, event);
foo2<<<1,1,0,stream2>>>(B);
cudaStreamWaitEvent(stream3, event);
cudaMemcpyAsync(output, B, size, stream3); // foo2 的两次启动以及
                                            // cudaMemcpy（二者均
                                            // 读取）都等待 foo1（其
```

,→写入）

```cpp
// 完成后再继续
```

若需要在同一核函数中通过不同“proxy”访问同一分配，可在两次访问之间使用 `fence.proxy.alias`。因此，可用内联 PTX 汇编使上述示例合法：

```cpp
__global__ void foo(char *A, char *B) {
  *A = 0x1;
  cuda::ptx::fence_proxy_alias();
  printf("%d\n", *B); // *B == *A == 0x1
}
```


#### 4.18.5.4 用于 IPC 的特定于 OS 的句柄细节

使用 `cuMemCreate` 时，用户可在分配时表明已将特定分配预留给进程间通信或图形互操作用途。应用程序可通过将 `CUmemAllocationProp::requestedHandleTypes` 设置为特定于平台的字段来实现。在 Windows 上，当 `CUmemAllocationProp::requestedHandleTypes` 设置为 `CU_MEM_HANDLE_TYPE_WIN32` 时，应用程序还必须在 `CUmemAllocationProp::win32HandleMetaData` 中指定 `LPSECURITYATTRIBUTES` 属性。此安全属性定义了可将哪些导出的分配传输到其他进程的范围。用户必须确保在尝试导出用 `cuMemCreate` 分配的内存之前，先查询对所请求句柄类型的支持。以下代码片段说明了以特定于平台的方式查询句柄类型支持。

```cpp
int deviceSupportsIpcHandle;
#if defined(__linux__)
    cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_
```

,→TYPE_POSIX_FILE_DESCRIPTOR_SUPPORTED, device));

```cpp
#else
    cuDeviceGetAttribute(&deviceSupportsIpcHandle, CU_DEVICE_ATTRIBUTE_HANDLE_
```

,→TYPE_WIN32_HANDLE_SUPPORTED, device));

```cpp
#endif
```

用户应按如下所示适当设置 `CUmemAllocationProp::requestedHandleTypes`：

```cpp
#if defined(__linux__)
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
#else
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_WIN32;
    prop.win32HandleMetaData = // Windows 特定的 LPSECURITYATTRIBUTES
```

,→属性。

```cpp
#endif
```


## 4.19 Compute Fabric Transport

Compute fabric transport 通过 NCCL Device API 与 NVSHMEM，为 NCCL 和 NVSHMEM 等通信库提供跨 NVLink fabric 的大规模 GPU 到 GPU 通信。当这些库匹配所需通信模式时，大多数开发者应优先使用它们。Compute fabric transport 主要面向编写此类通信库的开发者，或在模式未被这些库良好覆盖时需要细粒度控制的应用程序。自定义通信核函数的作者也可将 fabric 操作与 NCCL 和 NVSHMEM 设备 API 结合，当他们需要比这些设备 API 单独提供的更直接的访问时。单播与组播内存共享 API 让应用程序通过将远程物理内存映射到本地虚拟地址空间，跨 NVLink fabric 访问 GPU 内存。一旦对等分配被映射并获得访问权限，核函数即可像本地内存一样使用加载与存储对其访问（对组播映射还可使用 multimem 指令）。该模型既以地址为中心，也以内存为中心：共享的单位是虚拟到物理的映射，核函数在对等设备上触及的每一字节都必须可通过发出进程已预留并映射的地址到达。在大型 NVLink fabric 上，该模型有两个局限，二者都会影响应用程序的编写方式。虚拟地址不提供错误传播通道。当核函数对对等地址发出加载或存储时，硬件要么交付数据，要么产生内存故障——没有可供发出线程检查以检测并以程序方式处理失败的中间结果。在大型 fabric 系统上，丢包或链路复位等瞬态错误是可能的，在足够规模下它们会成为弹性应用设计的考虑因素。远程访问期间遇到的 fabric 错误通常会使该访问故障或终止进程，而 GPU 核函数无法对此类失败作出响应：没有重试或重路由的路径。虚拟地址也只命名内存。映射是以物理内存定义的，因此 fabric 上非内存的资源根本无法通过映射到达。Compute fabric transport 为经 NVLink fabric 连接的 GPU 提供了一种互补的、以资源为中心的模型。应用程序不是将对等方的内存导入本地地址空间，而是创建一个逻辑端点：一个命名的传输对象，表示可通过 fabric 到达的资源。逻辑端点由一个 32 位整数即逻辑端点 id 标识，其中的目标由该 id 与一个 64 位偏移共同命名，而不是由虚拟地址命名。因为 id 命名的是资源本身，该模型不绑定于内存，尽管内存目前是逻辑端点所暴露的唯一资源类型。当所有者更改端点的后备内存时，已导入的端点仍然有效。对等方导入该端点，将其与自己预留的端点 id 之一关联，而不导入所有者的分配。因此，所有者可通过在本地重新绑定来增大、缩小或替换端点背后的缓冲区，而对等方可继续使用其本地端点 id，无需重新导入端点。所有者及其对等方在重新绑定期间仍须同步，以免对等方在所有者将端点重新绑定到新内存时

访问该端点。此外，发出落在当前已绑定范围之外的操作是未定义行为。相比之下，VMM IPC 导入映射的是特定分配，因此在所有者一侧调整该分配的大小时，对等方需要导入并映射新的分配。一旦端点已创建、已与需要它的对等方共享、并由资源提供后备，即可针对对等方的逻辑端点 id 与偏移发出异步 fabric 操作——put、get、原子操作与归约。与对已映射对等地址的加载或存储不同，fabric 操作报告发出代码可检查的显式完成状态。失败时，应用程序可以重试、重路由或采取其他恢复操作，而不是使进程故障。[^460-1]


### 4.19.1 先决条件与范围

使用逻辑端点有以下要求：

- CUDA driver API。逻辑端点 API 是底层 CUDA Driver API 的一部分。
- NVLink fabric 连通性与设备支持。参与的 GPU 必须能够通过 NVLink fabric 彼此到达。设备是否支持逻辑端点取决于其架构、驱动程序与系统配置，因此应用程序应通过查询第 4.19.2.2 节所述的设备属性来确定支持情况，而不是根据所存在的硬件推断。
- IMEX 守护进程与通道。在进程之间共享端点使用 fabric IPC 句柄，这要求 NVIDIA IMEX 守护进程正在运行且已配置 IMEX 通道。

端点可与同一节点上的进程共享，也可与同一 NVLink fabric 内不同节点上的进程共享。fabric IPC 句柄机制与 VMM API 所用机制类似。有关 fabric 句柄与 IMEX 通道的细节，请参见虚拟内存管理。


### 4.19.2 预备知识

以下定义确立了本节其余部分所用的关键对象与操作。


#### 4.19.2.1 定义

逻辑端点 Id：逻辑端点 id（`CUlogicalEndpointId`）是一个 32 位值，在进程内命名一个逻辑端点。端点 id 是进程本地的：每个进程用 `cuLogicalEndpointIdReserve` 预留自己的范围，并选择将哪个预留 id 与给定端点关联。Fabric 操作通过此 id 与一个偏移来寻址端点。单个端点 id 命名一个端点，但多个 id 可命名同一端点。端点 id 通过 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 与端点关联。在用 `cuLogicalEndpointIdRelease` 释放端点 id 之前，必须用 `cuLogicalEndpointDestroy` 移除此关联。在端点 id 仍与端点关联时释放它是未定义行为。稍后的预留可能重用已释放的 id。第 4.19.6 节描述了逻辑端点 id 的生命周期。逻辑端点：逻辑端点是一个传输对象，表示可通过 NVLink fabric 到达的资源，并暴露为有界的偏移空间。创建端点会分配用于路由寻址到它的 fabric 操作的资源。应用程序随后必须显式地将目标资源绑定到端点偏移空间的一个或多个范围。Fabric 操作使用关联的端点 id 以及该空间中的偏移来命名其目标。当进程用 `cuLogicalEndpointCreate` 创建端点，或用 `cuLogicalEndpointImport` 导入对等端点时，端点与预留 id 相关联。

在显式解绑其资源之前销毁端点关联会解绑这些资源，但不会销毁资源本身。在将资源从端点解绑之前销毁资源是未定义行为。第 4.19.3 节概述了端点的生命周期。单播逻辑端点：单播逻辑端点表示点对点传输目标。它有一个在创建端点时指定的单一所有者设备，端点绑定的内存驻留在其上。对等设备针对端点 id 发出 put 或 get 操作，以将数据移入或移出所有者的绑定内存。组播逻辑端点：组播逻辑端点表示在每个偏移处暴露多个资源的传输目标。在绑定其资源之前，每个参与进程必须将该资源添加到组播端点。然后进程将该资源绑定到端点。这些绑定共同为每个团队成员创建一个副本。针对组播端点的 fabric 操作访问每个副本中的对应偏移。组播逻辑端点是组播内存共享中所述 VMM 组播对象在 compute fabric transport 中的对应物。Compute Fabric Transport 句柄：compute fabric transport 句柄是传统指针的以资源为中心的替代。它是逻辑端点 id 与偏移的配对：逻辑端点 id 选择 NVLink fabric 上的目的地——单播端点的所有者设备或组播团队——而偏移选择该目的地绑定内存中的位置。Fabric 操作使用此句柄代替对等虚拟地址。逻辑端点 Clique：逻辑端点 clique 是一组动态 GPU 群组，它们在所需能力级别上通过 Compute Fabric Transport 操作相互可达。clique 类型描述所需的能力级别。有两种逻辑端点 clique 类型：`CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT` 与 `CU_CLIQUE_TYPE_MULTICAST_LOGICAL_ENDPOINT`。clique id 是命名该动态 GPU 群组的 32 位值。尝试将逻辑端点导入到与导出设备不属于同一 clique 的设备上将会失败。尝试通过添加不属于同一 clique 的设备来创建组播逻辑端点将会失败。单个设备可以是多个 clique 的成员。程序可使用 `cuDeviceGetCliqueCount` 与 `cuDeviceGetCliqueInfo` 查询设备所属的 clique。端点绑定：端点绑定是逻辑端点偏移空间中的范围与应用程序提供的物理内存分配之间的关联。应用程序可使用映射的虚拟地址通过 `cuLogicalEndpointBindAddr` 绑定内存，或通过分配句柄使用 `cuLogicalEndpointBindMem` 绑定内存。Fabric 操作仅对已绑定的端点范围有效，且绑定必须满足端点的对齐与大小限制。参见第 4.19.8 节与第 4.19.6.1 节。所有 fabric 操作都是异步的：发出操作仅启动传输。其完成与状态通过每个操作提供的完成机制显式报告（参见第 4.19.10 节）。Put 与 Get 操作：Put 与 get 是 compute fabric transport 提供的数据移动原语。put 操作将数据从发出 GPU 移动到目标逻辑端点。multimem 变体 `cuda::ptx::fabric_try_put_multimem` 对组播逻辑端点执行广播，将源数据写入每个副本中的对应偏移。get 操作将数据从目标逻辑端点移动到发出 GPU。在两个方向上，远程侧由逻辑端点 id 与偏移标识，而不是由对等虚拟地址标识，且远程分配不必映射到发出进程的虚拟地址空间。归约与 Pull-Reduction 操作：归约操作（red）使用归约运算符将发出 GPU 的数据合并到目标逻辑端点中。pull-reduction 操作（pull_red）从目标组播逻辑端点读取，用归约运算符跨组播团队的副本合并值，并将结果返回给发出 GPU。它是 `multimem.ld_reduce` 的 fabric 对应物。

原子操作：原子操作（atom）对目标逻辑端点执行原子读-改-写。它读取原始值，用新值覆盖，并返回原始值。相比之下，归约操作不返回原始值。用于计算新值的运算符包括 add、min、max、按位 and、or 与 xor。交换操作存储用户提供的值，而 compare-and-swap 仅在目标持有预期比较值时存储新值。计数操作：计数操作是一种 fabric 操作，在数据到达时按写入目的地的字节数递增目标计数器。接收方在消费数据之前等待计数器达到预期字节数。在达到此预期字节数之前，接收方不知道哪些字节已被写入。一旦计数器达到预期字节数，接收方即可安全消费数据。计数器必须在端点内存中按 256 字节边界对齐。端点必须以启用计数操作支持创建（`CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS`），且应用程序在使用此能力之前必须查询设备支持（`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_SUPPORTED`）。完成状态与错误报告：fabric 操作由完成对象跟踪，该对象在操作完成时发出信号并记录操作状态。等待该对象可表明所跟踪的操作是成功完成还是发生了 fabric 错误。报告失败时，应用程序可查询详细的按操作错误状态，然后重试、重路由或以其他方式恢复，而不是使进程故障。Page 442, 1 因为 fabric 操作更新是乱序交付的，观察到一个目的地位置已被写入——例如目的地区域的最后一个字节——并不意味着传输的其余部分已经落地。观察到每个目的地位置都已被写入，并不表明操作成功完成且目的地资源可以重用。例如，若响应被丢弃，生产者可能收到错误状态，从而重试该操作。因此，应用程序必须等待完成并检查报告的状态，然后才能将操作视为完成。参见第 4.19.10 节。


#### 4.19.2.2 查询支持

应用程序在使用逻辑端点 API 之前应查询支持情况，因为可用性取决于 GPU 架构、驱动程序与系统配置。以下设备属性描述相关能力。这些特性彼此独立，因此应用程序应精确查询其打算使用的那些。

## 单播逻辑端点支持

查询设备是否支持单播逻辑端点：

```cpp
int unicastSupported = 0;
cuDeviceGetAttribute(&unicastSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_SUPPORTED,
                     device);
if (unicastSupported != 0) {
    // `device` 支持单播逻辑端点
}
```

组播逻辑端点支持 查询设备是否支持组播逻辑端点：

```cpp
int multicastSupported = 0;
cuDeviceGetAttribute(&multicastSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_MULTICAST_SUPPORTED,
                     device);
```

```cpp
if (multicastSupported != 0) {
    // `device` 支持组播逻辑端点
}
```

逻辑端点 IPC 句柄支持 在导出或导入端点之前，查询设备对逻辑端点支持的 IPC 句柄类型。该属性返回 `CUlogicalEndpointIpcHandleType` 值的位掩码。以下检查是否支持逻辑端点的 fabric IPC 句柄类型：

```cpp
int supportedHandleTypes = 0;
cuDeviceGetAttribute(
    &supportedHandleTypes,
    CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_SUPPORTED_HANDLE_TYPES,
    device);
if ((supportedHandleTypes &
     CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC) != 0) {
    // `device` 支持逻辑端点的 fabric IPC 句柄
}
```

计数操作支持 计数操作是可选能力。在对端点请求 `CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS` 之前，查询设备是否支持它们：

```cpp
int countedOpsSupported = 0;
cuDeviceGetAttribute(&countedOpsSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_COUNTED_OPS_
```

,→SUPPORTED,

```cpp
                     device);
if (countedOpsSupported != 0) {
    // `device` 通过逻辑端点支持计数操作
}
```

所有者设备上的单播访问 单播端点的所有者设备在传递给 `cuLogicalEndpointCreate` 的端点属性中指定。`CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_OWNER_DEVICE_SUPPORTED` 设备属性指示此设备是否可以访问其拥有的单播逻辑端点。若此访问不受支持，设备可通过指针访问绑定的内存，这目前为所有者设备提供最佳性能。所有者以外的设备可通过与该端点关联的逻辑端点 id 访问单播端点。

```cpp
int ownerAccessSupported = 0;
cuDeviceGetAttribute(&ownerAccessSupported,
                     CU_DEVICE_ATTRIBUTE_LOGICAL_ENDPOINT_UNICAST_ACCESS_ON_
```

,→OWNER_DEVICE_SUPPORTED,

```cpp
                     device);
if (ownerAccessSupported != 0) {
    // `device` 支持在所有者设备上访问单播逻辑端点
}
```


### 4.19.3 API 概述

逻辑端点 API 是底层 CUDA Driver API 的一部分，使用逻辑端点遵循明确定义的生命周期。下列步骤概述了工作流，随后各节详细介绍每一步。它们分为以下阶段：

- 设置阶段（步骤 1-11）：验证参与设备是同一 clique 的成员，预留 id，描述并创建端点，与对等方共享，确认其就绪，然后在数据移动开始之前分配并绑定其后备内存。
- 使用阶段（步骤 12）：从设备针对端点发出 fabric 操作。
- 清理阶段（步骤 13）：在所有使用完成后解绑并销毁端点，释放其 id，并释放后备内存。 1. 验证 clique 成员资格。使用 `cuDeviceGetCliqueCount` 与 `cuDeviceGetCliqueInfo` 验证参与设备属于同一 clique，如第 4.19.4 节所述。 2. 预留 id。使用 `cuLogicalEndpointIdReserve` 预留一段逻辑端点 id。预留按进程进行。id 生命周期以及重用与释放规则见第 4.19.6 节。 3. 描述端点。用端点类型（单播或组播）、单播的所有者设备或组播的组大小、大小、所请求的 IPC 句柄类型（`ipcHandleTypes`）以及任何标志——例如 `CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS` 以请求对计数操作的支持（参见计数操作）——填充 `CUlogicalEndpointProp`。 4. 检查对齐与大小限制。对提议的属性调用 `cuLogicalEndpointGetLimits`，以获得所需的 `bindAlignment` 与 `maxSize`。`maxSize` 是该配置所允许的最大端点大小。端点大小与所有绑定必须满足这些限制。 5. 创建端点。调用 `cuLogicalEndpointCreate`，将预留 id 之一与按上文填充的 `CUlogicalEndpointProp` 所描述的新创建端点关联。 6. 共享端点。使用 `cuLogicalEndpointExport` 将端点导出为 fabric IPC 句柄，通过任意 IPC 机制将句柄传输给需要它的对等进程，并由每个对等进程用 `cuLogicalEndpointImport` 导入。导出与导入端点不要求已将内存绑定到它。 7. 添加设备（仅组播）。对于组播端点，必须用 `cuLogicalEndpointAddDevice` 将每个参与设备添加到组中。每个进程在本地持有端点后添加自己的设备，因此对于组播，在添加设备之前先共享端点。 8. 确认就绪。`cuLogicalEndpointCreate` 与 `cuLogicalEndpointImport` 均为非阻塞。在使用前用 `cuLogicalEndpointQuery` 确认就绪。在绑定内存之前确认本地创建的端点，并在核函数针对已导入端点发出操作之前确认该端点。 9. 分配后备内存。使用虚拟内存管理 API（`cuMemCreate`）或通过 `cudaMallocAsync` 分配后备内存。若端点将与另一进程共享，则绑定的内存必须可外部共享。当通过已导入的组播端点绑定内存时，同样适用此要求。在创建分配时通过请求 fabric 句柄类型（`CU_MEM_HANDLE_TYPE_FABRIC`）将其配置为可外部共享，并将分配大小调整为同时满足 `bindAlignment` 与分配粒度。此步骤与端点创建彼此独立，但二者都必须在绑定之前完成。

10. 绑定内存。使用 `cuLogicalEndpointBindMem`（按分配句柄）或 `cuLogicalEndpointBindAddr`（按映射地址）将物理内存与端点关联。内存可446 Chapter 4. CUDA Features

不绑定到已导入的单播端点，但可以绑定到已导入的组播

端点。Fabric 操作仅对已绑定的范围有效。 11. 绑定后同步。在任何进程发出 fabric 操作之前，参与进程

必须在绑定后同步，如第 4.19.8 节所述。 12. 使用端点。启动针对对等端点 id 发出 fabric 操作的核函数。 13. 清理。解绑内存，销毁端点，释放 id 范围，并释放后备

内存。


### 4.19.4 验证 clique 成员资格

在我们能够发出任何 compute fabric transport 操作之前，需要确保所有参与设备都是支持所需 compute fabric transport 操作集合的 clique 的成员，并且对于特定 clique 类型它们都属于同一 clique。否则，这些设备无法通过网络以该特定类型的操作彼此到达。首先，我们查询此设备是多少个 clique 的成员：

```cpp
size_t cliqueCount = 0; // 若有错误则不修改
cuDeviceGetCliqueCount(&cliqueCount, cuDevice);
```

然后，我们查询此设备所属所有 clique 的 clique 信息，并找到我们将使用的 clique 的 clique id。在本示例中，我们将使用类型为 `CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT` 的 clique。

```cpp
std::vector<CUcliqueInfo> cliqueInfos(cliqueCount);
cuDeviceGetCliqueInfo(cliqueInfos.data(), &cliqueCount, cuDevice);
unsigned int localCliqueId = 0;
bool found = false;
for (size_t idx = 0; idx < cliqueCount; ++idx) {
  if (cliqueInfos[idx].type == CU_CLIQUE_TYPE_UNICAST_LOGICAL_ENDPOINT) {
    localCliqueId = cliqueInfos[idx].id;
    found = true;
    break;
  }
}
```

验证所有参与设备对该 clique 类型具有相同的 clique id。

```cpp
std::vector<unsigned int> allCliqueIds(numRanks);
MPI_Allgather(&localCliqueId, sizeof(unsigned int), MPI_BYTE,
                        allCliqueIds.data(), sizeof(unsigned int), MPI_BYTE,
```

,→ MPI_COMM_WORLD);

```cpp
for (int i = 0; i < numRanks; i++) {
  if (allCliqueIds[i] != localCliqueId) {
    fprintf(stderr, "Rank %d: Clique id %u does not match expected %u\n",
```

,→myRank, allCliqueIds[i], localCliqueId);

```cpp
    return EXIT_FAILURE;
  }
}
```


### 4.19.5 创建端点

创建与导入端点首先要确定进程需要多少逻辑端点 id。然后用 `cuLogicalEndpointIdReserve` 预留一段 id，该调用返回该范围的基 id。选择足够大的数量，以覆盖进程将创建或导入的每个端点。与该范围关联的端点可以具有不同属性。例如，应用程序可为每个 GPU 预留一个 id，再为组播端点预留一个 id。本示例为每个 rank 预留一个 id：

```cpp
CUlogicalEndpointId leId = 0;
cuLogicalEndpointIdReserve(&leId, (uint32_t)numRanks);
```

预留范围后，在创建或导入端点时关联其 id。对本地创建的端点使用 `cuLogicalEndpointCreate`，当远程端点的句柄可用时使用 `cuLogicalEndpointImport`。对于进程创建的每个端点，在 `CUlogicalEndpointProp` 中描述其属性。单播端点命名将持有其绑定内存的单一所有者设备。设置端点类型、所请求的 IPC 句柄类型（`ipcHandleTypes`）以及任何标志，仅在请求时选择加入计数操作：

```cpp
CUlogicalEndpointProp endpointProp {};
endpointProp.type = CU_LOGICAL_ENDPOINT_TYPE_UNICAST;
endpointProp.unicast = {.device = cuDevice};
endpointProp.ipcHandleTypes = CU_LOGICAL_ENDPOINT_IPC_HANDLE_TYPE_FABRIC;
endpointProp.flags = useCounted ? CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS : CU_
```

,→LOGICAL_ENDPOINT_FLAG_NONE; 端点大小在其对齐与最大大小限制已知后单独设置。关于如何查询这些值以及如何选择大小，参见第 4.19.6.1 节。通过调用 `cuLogicalEndpointCreate` 将预留 id 与所描述的属性关联。创建本地端点并导入对等端点的进程通常为每个参与者预留一个 id，以便将对等方寻址为基 id 加上其 rank。每个 rank 在 `leId + myRank` 处创建自己的端点：

```cpp
cuLogicalEndpointCreate(leId + myRank, &endpointProp);
```

`cuLogicalEndpointCreate` 是非阻塞的，因此端点在其返回时尚不可用。在向其绑定内存之前，用 `cuLogicalEndpointQuery` 确认其已完全构造，如第 4.19.7.1 节所述。组播端点。组播端点遵循相同步骤，差异在于如何描述它，以及要求添加一组设备。它用 `type = CU_LOGICAL_ENDPOINT_TYPE_MULTICAST` 描述，并将 `multicast.numDevices` 设置为组播组中的设备数。一旦创建并共享，每个参与设备必须用 `cuLogicalEndpointAddDevice` 加入该组。进程仅在本地持有端点后才添加自己的设备——创建者在 `cuLogicalEndpointCreate` 之后，每个对等方在 `cuLogicalEndpointImport` 之后。在组播组完整之前，端点尚未可供使用。成员资格在端点的整个生命周期内是永久的。


### 4.19.6 逻辑端点 Id

逻辑端点 id 是进程本地名称，其生命周期与它所标识的端点的生命周期彼此独立。端点 id 始终处于以下状态之一：

1. 未预留。该 id 不为进程所拥有，且不能与端点关联。

`cuLogicalEndpointIdReserve` 预留它。

2. 已预留。该 id 为进程所拥有，但不命名任何内容。用已预留的 id 调用 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 会将其与端点关联，并移至

关联状态。`cuLogicalEndpointIdRelease` 将其返回到未预留状态。

3. 已关联。该 id 命名一个端点，使用该 id 的 fabric 操作以该端点为目标。

`cuLogicalEndpointDestroy` 移除关联并将 id 返回到已预留状态。`cuLogicalEndpointIdReserve` 预留一段数量为 count 的端点 id，并返回其基 `baseLeId`，因此预留范围为 `[baseLeId, baseLeId + count)`。基是输出：调用者不能选择接收哪些 id，若没有可用的 count 个 id 的范围（例如因为进程中另一库持有预留），预留会失败。一个端点可同时与多个 id 关联。例如，它可通过 `cuLogicalEndpointCreate` 与所有者的 id 关联，并通过 `cuLogicalEndpointImport` 与其他 id 关联。这些 id 是同一端点的别名，针对其中任何一个发出的操作都会到达同一目的地。`cuLogicalEndpointDestroy` 移除一个 id 的关联。随后可通过稍后的 create 或 import 将该 id 与不同端点关联，而无需再次预留。Destroy 还会解绑此进程通过该 id 绑定的任何内存。仅当其最后一个别名被销毁时，端点本身才会被释放。`cuLogicalEndpointIdRelease(baseLeId, count)` 释放范围 `[baseLeId, baseLeId + count)` 中最多 count 个 id。该范围内的每个 id 都必须已被预留，且与该范围内某个 id 关联的每个端点必须先已销毁。因为预留是按进程进行的，端点不必在每个导入进程中以相同 id 导入。一种方便的约定是每个进程预留相同大小的范围，每个参与者一个 id，并在本地将对等方的端点寻址为 `baseLeId + peer`。每个进程有自己预留的 `baseLeId`，跨进程不必匹配。若同一对等端点在不同进程中以不同 id 导入，CUDA 不会检测或报告不匹配。维护正确的本地对等方到端点 id 映射是应用程序的责任。


#### 4.19.6.1 限制与对齐

端点的对齐与最大大小要求取决于其属性，因此必须针对正在创建的特定配置进行查询，而不是假定。`cuLogicalEndpointGetLimits` 对给定的 `CUlogicalEndpointProp` 返回这两个值：

```cpp
cuuint64_t bindAlignment = 0;
cuuint64_t maxSize = 0;
cuLogicalEndpointGetLimits(&bindAlignment, &maxSize, &prop);
```

端点大小与每个绑定偏移都必须是所返回 `bindAlignment` 的倍数。`maxSize` 是逻辑端点的最大大小。若 `maxSize` 小于 `CUlogicalEndpointProp::size`，应用程序必须将请求调整为该更小的值。为暴露整个所请求的范围，应用程序可将其分区到多个端点上，每个端点不大于 `maxSize`。覆盖整个端点的单一分配是最简单的安排，但不是要求。端点的偏移空间同样可由若干绑定提供后备，这些绑定映射不同的、可能非连续的物理分配，只要每个绑定范围都是 `bindAlignment` 的倍数。


### 4.19.7 共享端点

与对等方共享端点遵循导出-传输-导入交换：所有者将端点导出为 fabric IPC 句柄，将该句柄传输给需要它的对等方，每个对等方导入该端点并将其与自己预留的、尚未

与端点关联的逻辑端点 id 之一关联。共享使用 fabric IPC 句柄，因此端点必须绑定到可外部共享的内存，且环境必须满足第 4.19.1 节所述的 fabric IPC 要求。使用 `cuLogicalEndpointExport` 导出端点，请求与描述端点时相同的 IPC 句柄类型（`ipcHandleTypes`）。这会生成 `CUlogicalEndpointFabricHandle`，即表示逻辑端点的 fabric IPC 句柄。使用应用程序选择的进程间通信机制将其传输给对等方，然后让每个对等方用 `cuLogicalEndpointImport` 导入。导入 id 在本地选择，用 `cuLogicalEndpointImport` 导入。导入者可以选择导入端点所处的逻辑端点 id。此 id 必须已成功预留，且不得与任何其他逻辑端点关联，但不必与所有者用于创建端点的 id 匹配。每个设备可以不同 id 导入同一端点，甚至可以多个不同 id 导入（即允许多次导入同一端点）。下面的单播点对点示例在环上共享端点。每个 rank 导出自己的端点，并用一次 `MPI_Sendrecv` 将句柄发送给接收邻居，同时收集发送邻居的句柄。它将该句柄导入为 `leId + sendRank`，即它稍后用于针对已导入端点的绑定内存发出 fabric 操作的 id：

```cpp
// 将我们自己的端点导出为 fabric IPC 句柄，交给需要它的对等方，
// 并将每个对等方的句柄导入到本地预留的 id。
CUlogicalEndpointFabricHandle localHandle;
CUlogicalEndpointFabricHandle sendRankHandle;
cuLogicalEndpointExport(&localHandle, leId + myRank, CU_LOGICAL_ENDPOINT_
```

,→IPC_HANDLE_TYPE_FABRIC);

```cpp
MPI_Sendrecv(
    &localHandle, sizeof(CUlogicalEndpointFabricHandle), MPI_BYTE, recvRank,
```

,→ 0,

```cpp
&sendRankHandle, sizeof(CUlogicalEndpointFabricHandle), MPI_BYTE,
```

,→sendRank, 0,

```cpp
    MPI_COMM_WORLD, MPI_STATUS_IGNORE);
cuLogicalEndpointImport(leId + sendRank, &sendRankHandle, CU_LOGICAL_
```

,→ENDPOINT_IPC_HANDLE_TYPE_FABRIC);


#### 4.19.7.1 确认就绪

`cuLogicalEndpointCreate` 与 `cuLogicalEndpointImport` 在请求被接受后立即返回。在 `cuLogicalEndpointQuery` 报告就绪之前，将逻辑端点 id 用于需要完全构造端点的 API 是未定义行为。`cuLogicalEndpointQuery` 本身是非阻塞的：若所查询范围内的任何 id 尚未就绪则返回 0，一旦给定范围内的所有 id 均就绪则返回非零值，因此通常在轮询循环中调用。在查询就绪之前，预留逻辑端点 id 并通过 `cuLogicalEndpointCreate` 或 `cuLogicalEndpointImport` 将其与端点关联。组播端点在所有设备通过 `cuLogicalEndpointAddDevice` 添加之前不会变为就绪，这要求多进程程序在阻塞等待其就绪之前先导出它们（`cuLogicalEndpointExport`）并共享它们。在对逻辑端点执行下列任何操作之前，调用 `cuLogicalEndpointQuery` 并等待其报告逻辑端点已完全构造：

- 使用 `cuLogicalEndpointBindAddr` 或 `cuLogicalEndpointBindMem` 绑定内存。
- 使用 `cuLogicalEndpointUnbind` 解绑内存。
- 发出任何 `cuda::ptx::fabric_try_*` 操作。

下列 API 不要求 `cuLogicalEndpointQuery` 已报告就绪：

- `cuLogicalEndpointExport`
- `cuLogicalEndpointDestroy`
- `cuLogicalEndpointIdRelease`

这些 API 不要求就绪，但其其他生命周期前置条件仍然适用。


### 4.19.8 绑定内存

端点不拥有任何内存。绑定将端点偏移空间的某一范围与物理分配关联，且 fabric 操作仅对已绑定的范围有效。绑定按设备建立，因此单播绑定适用于所有者设备，而组播绑定适用于组播团队中的单个设备。根据应用程序持有分配的方式，可用以下两种方式之一绑定内存：

- `cuLogicalEndpointBindMem` 按分配句柄绑定，使用 `cuMemCreate` 返回的 `CUmemGenericAllocationHandle`。
- `cuLogicalEndpointBindAddr` 按映射的虚拟地址绑定。示例包括 `cudaMallocAsync` 返回的指针，以及用 `cuMemMap` 映射的范围内的地址。有关当前支持的分配类型，请参见 CUDA 内存管理 API。注意 并非每个 CUDA 可访问的分配都能绑定到逻辑端点。有关绑定 API 当前支持的分配类型，请参见 CUDA Driver API

文档。二者都接受端点 id、绑定所适用的设备、端点偏移空间中的偏移、要绑定的分配以及绑定的大小。`cuLogicalEndpointBindMem` 另外接受分配中的 `memOffset`，从而可绑定句柄的子范围。端点偏移、大小以及（对于 `cuLogicalEndpointBindMem`）`memOffset` 都必须是 `bindAlignment` 的倍数，且绑定范围必须落在端点大小之内（参见第 4.19.6.1 节）。

```cpp
// 在端点偏移 0 处按分配句柄绑定整个后备分配。
```

,→（按句柄）

```cpp
cuLogicalEndpointBindMem(leId + myRank, cuDevice, 0, exportHandle, 0,
```

,→exportSize, 0);

```cpp
// 在每个目的地都已绑定之前，任何 rank 都不得发出操作。
MPI_CHECK(MPI_Barrier(MPI_COMM_WORLD));
```

在建立初始绑定之后，参与进程必须在任何进程发出 fabric 操作之前同步。对于单播端点，每个导入者必须在所有者绑定其后备内存之后与导出进程同步。对于组播端点，所有参与进程必须等待每个参与者都已绑定其后备内存。应用程序可使用建立此顺序的任何进程间同步机制。因为对等方导入的是端点而不是所有者的分配，所有者可以替换端点背后的内存，而任何对等方都无需重新导入。用 `cuLogicalEndpointUnbind` 解绑当前范围，并通过同一端点 id 将新分配绑定到端点偏移空间的同一范围。所有者及其对等方必须在重新绑定期间同步，以确保在端点未绑定期间没有对等方针对其发出操作。发出落在当前已绑定范围之外的操作是未定义行为。


### 4.19.9 Fabric 操作

线程通过执行接受 compute fabric transport 句柄——逻辑端点 id 与偏移对——的 fabric 操作来访问端点资源。Fabric 操作是异步的，也就是说，程序必须显式等待其完成才能观察其效果。Fabric 操作以 `try_` 为前缀，以表明它们可能失败。也就是说，在等待完成后，线程必须检查操作的完成机制（参见第 4.19.10 节）以确定操作是否成功。这将 fabric 操作与普通指针操作区分开来：基于指针的访问的失败通过销毁上下文或整个应用程序向应用程序报告。希望处理这些错误——例如从指针失败中恢复——的应用程序只能在上下文或进程级别这样做。Fabric 操作允许应用程序在程序线程级别处理错误。设备代码通过以下 `cuda::ptx` 指令发出 fabric 操作：


## 指令 操作

`cuda::ptx::fabric_try_put` 写入 compute fabric transport 句柄。`cuda::ptx::fabric_try_get` 从 compute fabric transport 句柄读取。`cuda::ptx::fabric_try_red` 归约到 compute fabric transport 句柄中。`cuda::ptx::fabric_try_pullred` 从 compute fabric transport 句柄进行 pull-reduction。`cuda::ptx::fabric_try_atom` 对 compute fabric transport 句柄进行原子读-改-写。上述操作——除 `try_atom` 外——以 16 字节为单位移动数据，因此传输的两端都必须按 16 字节对齐：源指针与端点中的目的地偏移都必须是 16 字节的倍数。本示例发出 fabric put。put 从共享内存缓冲区读取数据并将其写入目的地句柄。多个线程将输入数据写入共享内存，然后使用 `__syncthreads` 与发出 put 的线程同步。put 通过 async-proxy 读取共享内存，因此发出线程调用 `cuda::ptx::fence_proxy_async(cuda::ptx::space_shared)`，以使 generic-proxy 的共享内存写入与 async proxy 同步。put 接受目的地句柄、源缓冲区基地址、字节数以及将跟踪完成的 mbarrier：

```cpp
// 使暂存的共享内存源对 async proxy 可见，在
```

,→put 读取它之前。

```cpp
cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
cuda::ptx::fabric_try_put(cuda::ptx::space_shared, cuda::ptx::sem_relaxed,
                          cuda::ptx::scope_sys, putLeId, offset, smemBuf,
                          FABRIC_CHUNK_SIZE, &putBar);
```

该调用设置若干指令限定符，其完整集合——每个指令接受的访问大小、内存排序模式与作用域——由 PTX ISA 规定（参见 Fabric Instructions）。此处值得指出该操作的两个方面，因为它们将其与程序的其余部分联系起来：如何跟踪其完成，以及如何指定内存排序。事务计数。使用 mbarrier 进行完成跟踪的 fabric 操作，遵循与在使用 TMA 传输数据中所述的、以指针寻址的 `cuda::ptx::cp_async_bulk` 拷贝相同的 mbarrier 事务记账模型。随着 put 完成，它按每交付 16 字节将 mbarrier 的事务计数减 1。在所有预期到达发生且事务计数达到零之后，屏障阶段完成。put 不设置预期事务计数。在操作提交之后单独发出的 `cuda::ptx::mbarrier_arrive_expect_tx`

记录一次到达，并将事务计数增加字节数除以 16，因为这是 put 将减少的量。获取类操作改用基于字节的事务记账。`cuda::ptx::fabric_try_get` 与 `cuda::ptx::fabric_try_pullred` 对每交付的一字节将事务计数减 1，因此 `cuda::ptx::mbarrier_arrive_expect_tx` 增加完整字节数。第 4.19.10 节涵盖 mbarrier 布局要求以及如何读回 fabric 状态。计数 put 还会在其数据到达时递增目的地侧的字节计数器，因此接收方可在访问本地数据之前轮询该计数器，而不是交换单独的完成消息。下面的代码用 `cuda::ptx::fabric_try_put_counted`——普通 put 的 `.counted::bytes` 变体——完成此操作，并传递第二个目的地偏移，即计数器的端点偏移：

```cpp
// 使暂存的共享内存源对 async proxy 可见，在
```

,→put 读取它之前。

```cpp
cuda::ptx::fence_proxy_async(cuda::ptx::space_shared);
cuda::ptx::fabric_try_put_counted(cuda::ptx::space_shared, cuda::ptx::sem_
```

,→relaxed,

```cpp
cuda::ptx::scope_sys, putLeId, offset,
```

,→counterOffset,

```cpp
smemBuf, FABRIC_CHUNK_SIZE, &putBar);
```

计数操作要求以计数操作支持创建的端点（`CU_LOGICAL_ENDPOINT_FLAG_COUNTED_OPS`，参见第 4.19.2.2 节），且目标计数器必须在端点内存中按 256 字节边界对齐。应用程序在布置端点的后备内存时满足此要求，将计数器预留在适当对齐的区域中。尽管本示例仅发出 put，get、归约与 pull-reduction 操作使用第 4.19.10 节所述的相同提交、状态报告与等待序列。其事务计数单位是特定于操作的，如上所述。内存排序。本示例以 sys 作用域的 relaxed 排序发出其 fabric put。fabric put 跨越若干 proxy：它通过 fabric-proxy 访问远程数据（对于计数 put，还有计数器），通过 async-proxy 读取其 `.shared::cta` 源，并通过 generic-proxy 更新完成 mbarrier。因为 mbarrier 通过 generic-proxy 更新，只需用块作用域操作在屏障处等待即可观察完成。然而，与 `cuda::ptx::cp_async_bulk` 操作不同，观察 fabric 操作的完成不会将 fabric-proxy 访问排序到 generic-proxy。在通过指针用 generic-proxy 访问数据之前，必须使用 `cuda::ptx::fence_proxy_generic_fabric_alias` 使 fabric-proxy 与 generic-proxy 同步。仅端点 id 不提供对远程目的地的指针访问。导入端点不会将其绑定的资源映射到导入者的虚拟地址空间。因此，以下示例使用由发出线程的设备所拥有的单播端点。`leId` 是端点 id，在 `dataOffset` 处绑定的内存也映射到设备的虚拟地址空间。`dataPtr` 指向同一位置。在发出 put 之后，线程等待完成。在通过 `dataPtr` 用 generic-proxy 读取目的地之前，线程必须先用 `cuda::ptx::sem_release`、再用 `cuda::ptx::sem_acquire` 发出 `cuda::ptx::fence_proxy_generic_fabric_alias`。仅完成等待不会将 fabric-proxy 写入排序到 generic-proxy 指针加载之前。`waitForSuccessfulCompletion` 表示第 4.19.10 节所述的 mbarrier 等待与状态检查。最初目的地为 0，`smemSrcData` 是 16 字节共享内存源，其第一个 `uint32_t` 元素持有 42。


## 由同一线程发出并加载（线程 0）

```cpp
namespace ptx = cuda::ptx;
ptx::fabric_try_put(
    ptx::space_shared,
    ptx::sem_relaxed,
    ptx::scope_sys,
    leId, dataOffset,
    smemSrcData, 16, &mBar);
ptx::fabric_submit();
ptx::mbarrier_arrive_expect_tx(
    ptx::sem_acquire,
    ptx::scope_cta,
    ptx::space_shared,
    &mBar, 1);
waitForSuccessfulCompletion(&mBar);
// 将随后的 generic-proxy 加载排序到 fabric put 之后。
ptx::fence_proxy_generic_fabric_alias(ptx::sem_release);
ptx::fence_proxy_generic_fabric_alias(ptx::sem_acquire);
assert(*dataPtr == 42);
```

在 mbarrier 等待返回之后，put 已完成，但 fabric-proxy 写入相对于 generic-proxy 加载仍无序。release 与 acquire 栅栏建立该排序，因此指针加载观察到值 42。当一个线程用 fabric 操作发布数据，而端点所有者设备上的另一线程通过指针消费绑定的目的地时，同样需要 release/acquire proxy 栅栏。在以下示意性消息传递示例中，发送方通过 fabric-proxy 用 fabric 操作写入数据与信令标志。接收方通过指针用 generic-proxy 轮询标志并读取数据。`dataPtr` 与 `flagPtr` 寻址绑定到接收方拥有的端点的目的地内存。最初，目的地数据与标志均为 0。`smemSrcData` 与 `smemSrcFlag` 是由四个 `uint32_t` 元素组成的 16 字节共享内存源。`smemSrcData` 的第一个元素持有 42，`smemSrcFlag` 的第一个元素持有 1。

## 发送方（线程 0） 接收方（线程 1）

```cpp
namespace ptx = cuda::ptx; namespace ptx = cuda::ptx;
                                       cuda::atomic_ref<uint32_t,
ptx::fabric_try_put(
                                       cuda::thread_scope_system>
    ptx::space_shared,
```

,→flag(*flagPtr);

```cpp
ptx::sem_relaxed,
ptx::scope_sys,
leId, dataOffset, while (flag.load(cuda::memory_order_
```

,→relaxed) != 1);

```cpp
    smemSrcData, 16, &mBar);
ptx::fabric_submit();
                                       // 在观察到的标志更新之后
ptx::mbarrier_arrive_expect_tx(
```

,→对数据加载排序。

```cpp
ptx::sem_acquire,
ptx::scope_cta, ptx::fence_proxy_generic_fabric_
```

,→alias(

```cpp
    ptx::space_shared,
    &mBar, 1);
                                           ptx::sem_acquire);
waitForSuccessfulCompletion(&mBar);
                                       assert(*dataPtr == 42);
ptx::fence_proxy_generic_fabric_
```

,→alias(

```cpp
    ptx::sem_release);
ptx::fabric_try_put(
    ptx::space_shared,
    ptx::sem_relaxed,
    ptx::scope_sys,
    leId, flagOffset,
    smemSrcFlag, 16, &mBar);
ptx::fabric_submit();
ptx::mbarrier_arrive_expect_tx(
    ptx::sem_acquire,
    ptx::scope_cta,
    ptx::space_shared,
    &mBar, 1);
waitForSuccessfulCompletion(&mBar);
```

在数据 put 完成之后，发送方在发出标志 put 之前发出 `cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_release)`。当接收方的标志加载观察到该 put 所写入的值 1 时，接收方知道发送方已发布数据。在消费数据之前，接收方必须发出 `cuda::ptx::fence_proxy_generic_fabric_alias(cuda::ptx::sem_acquire)`。此 acquire 栅栏防止随后对数据的指针加载被排序到所观察到的标志更新之前。合在一起，发送方的 release 栅栏与接收方的 acquire 栅栏将发送方的数据 put 排序到接收方的数据加载之前。在没有对数据的任何其他写入的情况下，该加载因此观察到值 42。


#### 4.19.9.1 每线程与 Warp 集体操作

每个 fabric 指令定义其执行粒度。`fabric.try_get`、`fabric.try_get.tensor`、`fabric.try_put`、`fabric.try_put.tensor` 与 `fabric.try_red` 是每线程的：每次执行为发出线程启动一个独立操作。`fabric.try_pullred` 是 warp 集体的：warp 的全部 32 个 lane 必须一起执行该指令。PTX ISA 规定了

每个指令所需的参与。执行粒度仅描述线程如何发出 fabric 操作。完成跟踪与该粒度无关；参见第 4.19.10.1 节。


### 4.19.10 完成状态与错误报告

fabric 操作通过其完成对象报告状态。此处所述的操作使用共享内存 mbarrier 进行完成跟踪，因此同一 mbarrier 既发出完成信号又记录状态。通过调用带 `cuda::ptx::layout_v1` 的 `cuda::ptx::mbarrier_init` 初始化此 mbarrier。此布局用保存 fabric 操作状态的字段扩展该对象。默认的 `cuda::ptx::layout_v0` 仅跟踪到达与事务计数，不能携带该状态，因此不能与报告机制一起使用：

```cpp
cuda::ptx::mbarrier_init(cuda::ptx::layout_v1, &putBar, 1);
```

`cuda::ptx::fabric_try_put` 接受跟踪该操作的 mbarrier。随着操作的数据被交付，fabric 引擎在屏障上完成对应事务并在那里记录操作状态。因此，传输已落地的信号来自 put 本身，而不是来自发出线程。put 交付其字节，但不告诉屏障应期望多少。对于此处所示的每线程 put，发出线程在单独一步中提供该计数。它首先用 `fabric_submit` 提交操作，以便 fabric 引擎最终开始消费它，然后调用 `cuda::ptx::mbarrier_arrive_expect_tx` 记录一次到达并添加预期事务计数——操作将交付的字节数，按 16 字节单位计算。每个 fabric 操作必须在跟踪其完成的屏障阶段推进之前提交。在提交操作之后，发出线程要么执行阶段推进所需的屏障操作（例如 `cuda::ptx::mbarrier_arrive_expect_tx` 或 `cuda::ptx::mbarrier_expect_tx`），要么与执行该操作的不同线程同步。发出线程不必亲自在屏障上等待。另一线程可执行该等待。一旦所有预期到达发生且事务计数达到零，屏障阶段推进且等待返回。程序必须在网格退出之前等待每个 fabric 操作完成。在网格退出时留下未完成的操作是未定义行为。以下序列提交该 put 并等待其完成：

```cpp
cuda::ptx::fabric_submit();
cuda::ptx::mbarrier_arrive_expect_tx(cuda::ptx::sem_relaxed,
```

,→cuda::ptx::scope_cta,

```cpp
cuda::ptx::space_shared, &putBar,
(FABRIC_CHUNK_SIZE / FABRIC_TX_
```

,→GRANULARITY_BYTES));

```cpp
// 在屏障的阶段尚未翻转时自旋。报告输出
```

,→仅在

```cpp
// 屏障完成后才有效，因此在其后检查它们。
bool isReportSeen = false;
uint8_t reportValue = 0;
bool complete = waitWithDebugTimeout(
    [&]() {
      return !cuda::ptx::mbarrier_try_wait_parity(cuda::ptx::mbarrier_
```

,→phase_primary, cuda::ptx::sem_relaxed,

```cpp
cuda::ptx::scope_cta,
```

,→isReportSeen, reportValue, &putBar,

```cpp
                                                  /*phaseParity=*/0);
    },
    "cftTryPutKernel: mbarrier try_wait parity");
if (!complete) { __trap(); }
if (isReportSeen) {
  reportFabricError(&reportValue, offset);
}
```

`cuda::ptx::mbarrier_try_wait_parity` 的 `phase_type::primary` 形式在其完成谓词之外还有报告谓词与报告值目标操作数。若完成谓词为假，则报告谓词与报告值包含未指定的值。当 try_wait 观察到阶段完成——也就是说，当完成谓词为真时——报告谓词与报告值一起包含关于该屏障阶段所跟踪操作的附加信息。若该屏障阶段所跟踪的所有操作都是 fabric 操作，则假的报告谓词表明所有 fabric 操作都成功。否则，若报告谓词为真，报告值可能包含关于失败的更多信息，程序可使用 `cudaFabricOpErrorStatusCount` 与 `cudaFabricOpErrorStatusGet` 检查此信息。

```cpp
inline __device__ void reportFabricError(uint8_t *reportValue, uint64_t
```

,→offset) {

```cpp
const unsigned long long off = offset;
unsigned int errCount = 0;
if (cudaFabricOpErrorStatusCount(reportValue,
```

,→cudaFabricOpStatusSourceMbarrierV1, &errCount) != cudaSuccess) {

```cpp
  printf("cudaFabricOpErrorStatusCount failed at offset %llu\n", off);
  return;
}
for (unsigned int i = 0; i < errCount; ++i) {
  cudaFabricOpStatusInfo info = cudaFabricOpStatusInfoSuccess;
  if (cudaFabricOpErrorStatusGet(reportValue,
```

,→cudaFabricOpStatusSourceMbarrierV1, i, &info) == cudaSuccess) {

```cpp
printf("fabric put error[%u/%u] at offset %llu: status=%d\n", i,
```

,→errCount, off, (int)info);

```cpp
} else {
  printf("cudaFabricOpErrorStatusGet failed for error[%u/%u] at offset
```

,→%llu\n", i, errCount, off);

```cpp
    }
  }
}
```

解码后的状态标识操作失败的原因，使应用程序能够恢复而不是使进程故障。Page 442, 1 丢包或链路复位等瞬态 fabric 错误可被重试、重路由，或由应用程序特定的回退处理。本示例打印解码后的错误，而通信库通常会对它们采取行动以保持向前推进。

**注意**

计数操作是非幂等操作。应用程序侧对失败的计数操作的处理需要特别小心。不可能像

`cuda::ptx::fabric_try_put` 那样简单地重放计数操作，因为操作可能已部分执行，使计数器处于未定义状态。


#### 4.19.10.1 配置屏障到达与事务计数

上述完成序列记录发出 put 的线程的到达与预期事务贡献。哪个线程可以记录它们取决于操作的执行粒度。对于每线程操作，发出线程必须为其自己的操作记录它们。对于 warp 集体的 `fabric.try_pullred`，要么由参与 warp 的单个 lane 代表该 warp 记录它们，要么每个 lane 记录自己的到达。`cuda::ptx::mbarrier_arrive_expect_tx` 是单一融合操作：它在同一步中计数一次到达并添加到预期事务计数，因此一个线程必须执行二者。它必须在操作用 `fabric.submit` 提交之后、等待观察到完成之前运行。记录到达与预期事务计数的线程不必是在屏障上等待的线程。若干独立操作可共享一个屏障。当 warp 集体的 `fabric.try_pullred` 使用单次到达时，任一 lane 添加等于该 warp 所交付字节数的预期事务计数。当每个 lane 改为记录一次到达时，其他 31 个贡献零事务，因此屏障的初始化到达计数必须是完整的 warp 宽度。当许多操作共享屏障时，按线程记录一次到达会膨胀屏障的到达计数。`layout::v1` mbarrier 将其到达计数保存在 9 位字段中，因此计数上限为 511；超过它会使屏障溢出。一个 512 线程的块各自到达一个共享屏障就已超过该上限。在粒度允许的情况下，优先每个组一次到达：同步 warp 并选出单个 lane，或同步块并在块范围共享屏障上记录一次到达。


### 4.19.11 清理

清理要求在可能针对端点发出操作的任何进程与已将资源绑定到它的任何进程之间进行同步。对于单播端点，这意味着在导入者可能仍针对其发出操作时，所有者不得解绑或销毁端点，或释放其后备资源。对于组播端点，每个参与进程拥有其绑定的副本，因此在另一进程可能仍针对端点发出操作时，任何参与者都不得解绑或释放其副本。重要的是顺序，而不是强制执行它的机制：在移除绑定之前建立此顺序的任何进程间同步都足够。

```cpp
// ---- 清理端点并释放后备分配。----
// 一旦每个 rank 的流已同步，所有 fabric put
// 已完成且没有 rank 会再发出操作。用屏障使该
```

,→全局

```cpp
// 用屏障确保没有对等方仍以我们清理的端点为目标，见
```

,→下方。

```cpp
MPI_Barrier(MPI_COMM_WORLD);
// 销毁已导入的端点（我们的 put 所寻址的对等目标）。导入
```

,→仅是

```cpp
// 对对等方端点 id 的本地引用，且不映射任何对等
```

,→内存，

```cpp
// 因此一旦我们的 put 已排空，这只是丢弃该引用。
cuLogicalEndpointDestroy(leId + sendRank);
// 解绑并销毁我们拥有的端点，然后释放预留的 id 范围。
cuLogicalEndpointUnbind(leId + myRank, cuDevice, 0, exportSize);
cuLogicalEndpointDestroy(leId + myRank);
cuLogicalEndpointIdRelease(leId, numRanks);
// 按 VMM 清理顺序释放后备分配：取消映射该范围，释放
```

```cpp
// 物理句柄，然后释放预留的虚拟地址范围。
cuMemUnmap(exportPtr, exportSize);
cuMemRelease(exportHandle);
cuMemAddressFree(exportPtr, exportSize);
```

等待 fabric 操作与所有发出者停止。跟踪 fabric 操作的完成对象必须在该对象被释放之前被等待。对于由网格发出的 fabric 操作，网格中的线程必须在网格退出之前等待完成。不执行该等待就退出是未定义行为。在本示例中，每个核函数在返回之前等待完成，流同步确认这些核函数及其等待已完成。针对绑定到同一逻辑端点的资源、由另一进程发出的 fabric 操作可能仍在途。因此，在移除单播绑定之前，所有者必须等待每个导入者停止发出。在移除任何组播绑定之前，拥有绑定副本的每个参与者必须知道所有进程已停止发出。本示例在所有 rank 同步其 CUDA 流之后用屏障完成此操作。当应用程序保留所需顺序时，可使用更窄的同步方案。销毁已导入的端点 id。每个导入进程通过调用 `cuLogicalEndpointDestroy` 销毁与其已导入端点关联的逻辑端点 id。这仅丢弃该本地别名，且不解绑所有者上的任何内容，因此 destroy 本身不需要跨进程协调。销毁所有者的端点 id。销毁所有者的逻辑端点 id 也会解绑此进程通过该 id 绑定的任何内存，因此先调用 `cuLogicalEndpointUnbind` 是可选但推荐的。一旦每个别名——所有者的 id 与任何导入——都已销毁，端点的资源即被释放。相同路径适用于单播与组播端点。因为组播成员资格是永久的，更改组播组需要销毁端点并创建新的。在端点存在期间，设备不能离开该组。重用或释放端点 id。在用 `cuLogicalEndpointDestroy` 销毁端点关联之后，其 id 保持已预留但未关联，并可立即重用。要将 id 归还给系统，对先前用 `cuLogicalEndpointIdReserve` 预留的范围调用 `cuLogicalEndpointIdRelease`。释放后备分配。端点不拥有其后备内存，因此该分配单独释放。使用与内存分配方式对应的释放机制。对于 VMM 分配，通常顺序是用 `cuMemUnmap` 移除映射，用 `cuMemRelease` 释放物理句柄，并用 `cuMemAddressFree` 归还预留的虚拟地址范围。程序不得在分配仍绑定到端点时释放它。


## 4.20 扩展 GPU 内存

扩展 GPU 内存（Extended GPU Memory，EGM）特性利用高带宽 NVLink-C2C，便于 GPU 在单节点与多节点系统中高效访问所有系统内存。EGM 适用于集成 CPU-GPU 的 NVIDIA 系统，允许可从设置内任何 GPU 线程访问的物理内存分配。EGM 确保所有 GPU 都能以 GPU-GPU NVLink 或 NVLink-C2C 的速度访问其资源。在此设置中，内存访问经由本地高带宽 NVLink-C2C 发生。对于远程内存访问，使用 GPU NVLink，在某些情况下还使用 NVLink-C2C。借助 EGM，GPU 线程获得通过 NVSwitch fabric 访问所有可用内存资源的能力，包括 CPU 附属内存与 HBM3。


### 4.20.1 预备知识

在深入了解 EGM 功能的 API 变更之前，我们将介绍当前支持的拓扑、标识符分配、虚拟内存管理的先决条件，以及 EGM 的 CUDA 类型。


#### 4.20.1.1 EGM 平台：系统拓扑

目前，可在若干平台上启用 EGM：(1) 单节点、单 GPU：由基于 Arm 的 CPU、CPU 附属内存与一个 GPU 组成。CPU 与 GPU 之间有高带宽 C2C（Chip-to-Chip）互连。(2) 单节点、多 GPU：由基于 ARM 的 CPU（每个带有附属内存）以及通过基于 NVLink 的网络连接的多个 GPU 组成。(3) 多节点、多 GPU：两个或更多单节点系统，每个如上 (1) 或 (2)，通过基于 NVLink 的网络连接。

**注意**
使用 cgroups 限制可用设备会阻止经 EGM 的路由并导致性能问题。请改用 `CUDA_VISIBLE_DEVICES`。


#### 4.20.1.2 Socket 标识符：它们是什么？如何访问它们？

NUMA（非统一内存访问，Non-Uniform Memory Access）是多处理器计算机系统中使用的内存架构，使得内存被划分为多个节点。每个节点有自己的处理器与内存。在这样的系统中，NUMA 将系统划分为节点，并为每个节点分配唯一标识符（numaID）。EGM 使用由操作系统分配的 NUMA 节点标识符。请注意，此标识符不同于设备的序数，且与最近的主机节点相关联。除现有方法外，用户可通过调用带 `CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID` 属性类型的 `cuDeviceGetAttribute` 获得主机节点的标识符（numaID），如下所示：

```cpp
int numaId;
cuDeviceGetAttribute(&numaId, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
```

,→deviceOrdinal);


#### 4.20.1.3 分配器与 EGM 支持

将系统内存映射为 EGM 不会导致任何性能问题。事实上，访问映射为 EGM 的远程 socket 的系统内存会更快。因为借助 EGM，流量保证经 NVLink 路由。目前，`cuMemCreate` 与 `cudaMemPoolCreate` 分配器在使用适当的位置类型与 NUMA 标识符时受支持。


#### 4.20.1.4 对当前 API 的内存管理扩展

目前，EGM 内存可用虚拟内存（`cuMemCreate`）或流有序内存（`cudaMemPoolCreate`）分配器映射。用户负责分配物理内存，并将其映射到所有 socket 上的虚拟内存地址空间。

**注意**
多节点、多 GPU 平台需要进程间通信。因此我们鼓励读者参见第 4.17 章。

**注意**

我们鼓励读者阅读 CUDA 编程指南的第 4.18 章与第 4.3 章，以获得

更好的理解。已向 API 添加新的 CUDA 属性类型，以便这些方法使用类似 NUMA 的节点标识符理解分配位置：


## CUDA 类型 用于

`CU_MEM_LOCATION_TYPE_HOST_NUMA` 用于 `cuMemCreate` 的 `CUmemAllocationProp`

`cudaMemLocationTypeHostNuma` 用于 `cudaMemPoolCreate` 的 `cudaMemPoolProps`

**注意**
请参见 CUDA Driver API 与 CUDA Runtime Data Types，以了解更多关于特定于 NUMA 的 CUDA

类型。


### 4.20.2 使用 EGM 接口


#### 4.20.2.1 单节点、单 GPU

任何现有的 CUDA 主机分配器以及系统分配的内存都可用于受益于高带宽 C2C。对用户而言，本地访问就是如今主机分配的样子。

**注意**
有关内存分配器与页面大小的更多信息，请参阅调优指南。


#### 4.20.2.2 单节点、多 GPU

在多 GPU 系统中，用户必须提供用于放置的主机信息。如前所述，表达该信息的自然方式是使用 NUMA 节点 ID，EGM 遵循此方法。因此，使用 `cuDeviceGetAttribute` 函数，用户应能获知最近的 NUMA 节点 id。（参见 Socket 标识符：它们是什么？如何访问它们？）。然后用户可使用 VMM（虚拟内存管理）API 或 CUDA Memory Pool 分配并管理 EGM 内存。


#### 4.20.2.2.1 使用 VMM API

使用虚拟内存管理 API 进行内存分配的第一步是创建将为分配提供后备的物理内存块。更多细节请参见 CUDA 编程指南的虚拟内存管理一节。在 EGM 分配中，用户必须显式提供 `CU_MEM_LOCATION_TYPE_HOST_NUMA` 作为位置类型，以及 `numaID` 作为位置标识符。此外在 EGM 中，分配必须按平台的适当粒度对齐。以下代码片段展示了用 `cuMemCreate` 分配物理内存：

```cpp
CUmemAllocationProp prop{};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
prop.location.id = numaId;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop, MEM_ALLOC_GRANULARITY_
```

,→MINIMUM);

```cpp
size_t padded_size = ROUND_UP(size, granularity);
CUmemGenericAllocationHandle allocHandle;
cuMemCreate(&allocHandle, padded_size, &prop, 0);
```

物理内存分配之后，我们必须预留地址空间并将其映射到指针。这些过程没有特定于 EGM 的变更：

```cpp
CUdeviceptr dptr;
cuMemAddressReserve(&dptr, padded_size, 0, 0, 0);
cuMemMap(dptr, padded_size, 0, allocHandle, 0);
```

最后，用户必须显式保护已映射的虚拟地址范围。否则对映射空间的访问会导致崩溃。与内存分配类似，用户必须提供 `CU_MEM_LOCATION_TYPE_HOST_NUMA` 作为位置类型，以及 `numaId` 作为位置标识符。以下代码片段为主机节点与 GPU 创建访问描述符，以对二者赋予对已映射内存的读写访问：

```cpp
CUmemAccessDesc accessDesc[2]{{}};
accessDesc[0].location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
accessDesc[0].location.id = numaId;
accessDesc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
accessDesc[1].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
accessDesc[1].location.id = currentDev;
accessDesc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
cuMemSetAccess(dptr, size, accessDesc, 2);
```


#### 4.20.2.2.2 使用 CUDA Memory Pool

为定义 EGM，用户可在节点上创建内存池并赋予对等方访问权限。在此情况下，用户必须显式定义 `cudaMemLocationTypeHostNuma` 作为位置类型，以及 `numaId` 作为位置标识符。以下代码片段展示了创建内存池 `cudaMemPoolCreate`：

```cpp
cudaSetDevice(homeDevice);
cudaMemPoolProps props{};
props.allocType = cudaMemAllocationTypePinned;
props.location.type = cudaMemLocationTypeHostNuma;
props.location.id = numaId;
cudaMemPoolCreate(&memPool, &props);
```

此外，对于直接连接的对等访问，也可使用现有的对等访问 API `cudaMemPoolSetAccess`。以下代码片段展示了针对 `accessingDevice` 的示例：

```cpp
cudaMemAccessDesc desc{};
desc.flags = cudaMemAccessFlagsProtReadWrite;
desc.location.type = cudaMemLocationTypeDevice;
desc.location.id = accessingDevice;
cudaMemPoolSetAccess(memPool, &desc, 1);
```

创建内存池并赋予访问权限后，用户可将所创建的内存池设置到 `residentDevice`，并开始使用 `cudaMallocAsync` 分配内存：

```cpp
cudaDeviceSetMemPool(residentDevice, memPool);
cudaMallocAsync(&ptr, size, memPool, stream);
```

**注意**
EGM 以 2MB 页映射。因此，用户在访问

非常大的分配时可能遇到更多 TLB miss。


#### 4.20.2.3 多节点、多 GPU

除内存分配外，远程对等访问没有特定于 EGM 的修改，它遵循 CUDA 进程间（IPC）协议。有关 IPC 的更多细节，请参见 CUDA 编程指南。用户应使用 `cuMemCreate` 分配内存，并且用户必须再次显式提供 `CU_MEM_LOCATION_TYPE_HOST_NUMA` 作为位置类型，以及 `numaID` 作为位置标识符。此外，应将 `CU_MEM_HANDLE_TYPE_FABRIC` 定义为所请求的句柄类型。以下代码片段展示了在节点 A 上分配物理内存：

```cpp
CUmemAllocationProp prop{};
prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_FABRIC;
prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
prop.location.id = numaId;
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop,
                              MEM_ALLOC_GRANULARITY_MINIMUM);
size_t padded_size = ROUND_UP(size, granularity);
size_t page_size = ...;
```

```cpp
assert(padded_size % page_size == 0);
CUmemGenericAllocationHandle allocHandle;
cuMemCreate(&allocHandle, padded_size, &prop, 0);
```

使用 `cuMemCreate` 创建分配句柄之后，用户可调用 `cuMemExportToShareableHandle` 将该句柄导出到另一节点，节点 B：

```cpp
cuMemExportToShareableHandle(&fabricHandle, allocHandle,
                             CU_MEM_HANDLE_TYPE_FABRIC, 0);
// 此时，应通过 TCP/IP 将 fabricHandle 发送到节点 B。
```

在节点 B 上，可使用 `cuMemImportFromShareableHandle` 导入该句柄，并将其视为任何其他 fabric 句柄

```cpp
// 此时，应通过 TCP/IP 从节点 A 接收 fabricHandle。
CUmemGenericAllocationHandle allocHandle;
cuMemImportFromShareableHandle(&allocHandle, &fabricHandle,
                               CU_MEM_HANDLE_TYPE_FABRIC);
```

在节点 B 导入句柄后，用户可以常规方式本地预留地址空间并映射它：

```cpp
size_t granularity = 0;
cuMemGetAllocationGranularity(&granularity, &prop,
                              MEM_ALLOC_GRANULARITY_MINIMUM);
size_t padded_size = ROUND_UP(size, granularity);
size_t page_size = ...;
assert(padded_size % page_size == 0);
CUdeviceptr dptr;
cuMemAddressReserve(&dptr, padded_size, 0, 0, 0);
cuMemMap(dptr, padded_size, 0, allocHandle, 0);
```

作为最后一步，用户应赋予节点 B 上每个本地 GPU 适当的访问权限。赋予八个本地 GPU 读写访问的示例代码片段：

```cpp
// 赋予全部 8 个本地 GPU 对位于节点 A 上已导出 EGM 内存的访问。
```

,→ |

```cpp
CUmemAccessDesc accessDesc[8];
for (int i = 0; i < 8; i++) {
   accessDesc[i].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
   accessDesc[i].location.id = i;
   accessDesc[i].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
}
cuMemSetAccess(dptr, size, accessDesc, 8);
```

**注意**

此处所示的跨节点共享是以地址为中心的：已导入的分配被映射到

本地虚拟地址空间，并用普通加载与存储访问。对于由 NVLink fabric 连接的 GPU，Compute fabric transport 提供了以资源为中心的替代方案，它针对命名的逻辑端点而不是已映射地址，用异步 fabric 操作移动数据。它报告显式的按操作完成状态，因此适合在 fabric464 Chapter 4. CUDA Features

错误恢复成为关注点的大型 fabric 上使用。

## 4.21 CUDA 动态并行


### 4.21.1 引言


#### 4.21.1.1 概述

CUDA 动态并行——常缩写为 CDP——是 CUDA 编程模型的一项特性，使在 GPU 上运行的代码能够创建新的 GPU 工作。也就是说，可以从已在 GPU 上运行的设备代码以额外核函数启动的形式，向 GPU 添加新工作。此特性可减少在主机与设备之间传递执行控制与数据的需要，因为启动配置决策可由在设备上执行的线程在运行时做出。依赖数据的并行工作可由核函数在运行时生成。在 CDP 加入 CUDA 之前，某些算法与编程模式需要修改以消除递归、不规则循环结构，或其他不适合扁平、单层并行的构造。使用 CUDA 动态并行，这些程序结构可以更自然地表达。

**注意**

本节记录的是更新版本的 CUDA 动态并行，有时称为

CDP2，它是 CUDA 12.0 及更高版本中的默认版本。CDP2 是 CC 9.0 及更高设备上可用的唯一版本的 CUDA 动态

并行。开发者仍可为 CC 低于 9.0 的设备选择加入旧版

CUDA 动态并行 CDP1，编译器参数为 `-DCUDA_FORCE_CDP1_IF_SUPPORTED`。CDP1 文档可在 CUDA 编程指南的旧版本中找到。CDP1 计划从未来版本的 CUDA 中移除。


### 4.21.2 执行环境

CUDA 中的动态并行允许 GPU 线程配置、启动并隐式同步新网格。网格是核函数启动的一次实例，包括线程块的具体形状以及线程块网格。核函数本身与该核函数的特定调用（即网格）之间的区别，在以下各节中需要注意。


#### 4.21.2.1 父网格与子网格

配置并启动新网格的设备线程属于父网格。由该调用创建的新网格称为子网格。子网格的调用与完成是正确嵌套的，意味着在其线程创建的所有子网格完成之前，父网格不被认为已完成，并且运行时保证父与子之间存在隐式同步。

![Figure 57](figures/fig-57.png)

**图 57：** 父子启动嵌套


#### 4.21.2.2 CUDA 原语的作用域

CUDA 动态并行依赖 CUDA Device Runtime，它允许调用一组有限的 API，这些 API 在语法上类似于 CUDA Runtime API，但可在设备代码中使用。设备运行时 API 的行为与其主机对应物类似，但存在一些差异。这些差异记录在 API 参考一节的表中。在主机与设备上，CUDA 运行时都提供用于启动核函数以及通过流与事件跟踪启动之间依赖关系的 API。在设备上，已启动的核函数与 CUDA 对象对调用网格中的所有线程可见。这意味着，例如，流可由一个线程创建并由同一网格中的任何其他线程使用。然而，由设备 API 调用创建的流与事件等 CUDA 对象，仅在创建它们的网格内有效。


#### 4.21.2.3 流与事件

CUDA 流与事件允许控制核函数启动之间的依赖关系：启动到同一流中的核函数按序执行，事件可用于在流之间创建依赖关系。在设备上创建的流与事件服务于完全相同的目的。在网格内创建的流与事件存在于网格作用域内，但在创建它们的网格之外使用时行为未定义。如上所述，网格启动的所有工作在网格退出时隐式同步；启动到流中的工作也包括在内，所有依赖关系被适当解析。对在网格作用域外被修改过的流执行操作的行为未定义。在主机上创建的流与事件在任何核函数内使用时行为未定义，正如父网格创建的流与事件在子网格内使用时行为未定义一样。


#### 4.21.2.4 排序与并发

来自设备运行时的核函数启动的排序遵循 CUDA 流排序语义。在网格内，启动到同一流中的所有核函数启动（Fire-and-Forget 流除外）按序执行。当同一网格中的多个线程启动到同一流中时，

流内的排序取决于网格内的线程调度，这可用诸如 `__syncthreads()` 等同步原语控制。请注意，虽然命名流由网格内的所有线程共享，但隐式 NULL 流仅由线程块内的所有线程共享。若线程块中的多个线程启动到隐式流中，则这些启动将按序执行。若不同线程块中的线程启动到隐式流中，这些启动可能并发执行。若希望线程块内多个线程的启动并发，应使用显式命名流。设备运行时不在 CUDA 执行模型内引入新的并发保证。也就是说，不保证设备上任意数量的不同线程块之间并发执行。并发保证的缺乏延伸到父网格及其子网格。当父网格启动子网格时，一旦流依赖得到满足且硬件资源可用，子网格即可开始执行，但不保证在父网格到达隐式同步点之前开始执行。并发可能随设备配置、应用工作负载与运行时调度而变化。因此，依赖不同线程块之间的任何并发是不安全的。


### 4.21.3 内存连贯性与一致性

父网格与子网格共享相同的全局内存与常量内存存储，但具有不同的局部内存与共享内存。下表显示哪些内存空间允许父与子通过相同指针访问。子网格永远不能访问父网格的局部内存或共享内存，父网格也不能访问子网格的局部内存或共享内存。

**表 29：** 动态并行：父网格与子网格之间的内存作用域可访问性

| 内存空间 | 父/子使用相同指针？ |
| --- | --- |
| 全局内存 | 是 |
| 映射内存 | 是 |
| 局部内存 | 否 |
| 共享内存 | 否 |
| 纹理内存 | 是（只读） |


#### 4.21.3.1 全局内存

父网格与子网格对全局内存具有连贯访问，子与父之间具有弱一致性保证。在子网格的执行中，仅有一个时间点其内存视图与父线程完全一致：子网格被父调用的那一时刻。父线程在子网格调用之前的所有全局内存操作对子网格可见。随着 `cudaDeviceSynchronize()` 的移除，不再可能从父网格访问子网格中线程所做的修改。在父网格退出之前访问子网格中线程所做修改的唯一方式，是通过启动到 `cudaStreamTailLaunch` 流中的核函数。

在以下示例中，执行 `child_launch` 的子网格仅被保证看到子网格启动之前对 `data` 所做的修改。由于父的线程 0 正在执行启动，子将与父的线程 0 所见的内存一致。由于第一次 `__syncthreads()` 调用，子将看到 `data[0]=0`、`data[1]=1`、…、`data[255]=255`（若没有 `__syncthreads()` 调用，仅保证子看到 `data[0]=0`）。子网格仅被保证在隐式同步处返回。这意味着子网格中线程所做的修改从不保证对父网格可用。要访问 `child_launch` 所做的修改，将 `tail_launch` 核函数启动到 `cudaStreamTailLaunch` 流中。

```cpp
__global__ void tail_launch(int *data) {
   data[threadIdx.x] = data[threadIdx.x]+1;
}
__global__ void child_launch(int *data) {
   data[threadIdx.x] = data[threadIdx.x]+1;
}
__global__ void parent_launch(int *data) {
   data[threadIdx.x] = threadIdx.x;
   __syncthreads();
   if (threadIdx.x == 0) {
       child_launch<<< 1, 256 >>>(data);
       tail_launch<<< 1, 256, 0, cudaStreamTailLaunch >>>(data);
   }
}
void host_launch(int *data) {
    parent_launch<<< 1, 256 >>>(data);
}
```


#### 4.21.3.2 映射内存

映射的系统内存具有与全局内存相同的连贯性与一致性保证，并遵循上文详述的语义。核函数不可分配或释放映射内存，但可使用从主机程序传入的映射内存指针。


#### 4.21.3.3 共享内存与局部内存

共享内存与局部内存分别私有于线程块或线程，且在父与子之间不可见或不连贯。当这些位置之一中的对象在其所属作用域之外被引用时，行为未定义，并可能导致错误。若 NVIDIA 编译器能够检测到指向局部内存或共享内存的指针正作为参数传递给核函数启动，它将尝试发出警告。在运行时，程序员可使用 `__isGlobal()` intrinsic 确定指针是否引用全局内存，从而可安全地传递给子启动。对 `cudaMemcpy*Async()` 或 `cudaMemset*Async()` 的调用可能在设备上调用新的子核函数以保持流语义。因此，将这些 API 传入共享内存或局部内存指针是非法的，并将返回错误。


#### 4.21.3.4 局部内存

局部内存是执行线程的私有存储，在该线程之外不可见。在启动子核函数时将指向局部内存的指针作为启动参数传递是非法的。从子网格解引用此类局部内存指针的结果未定义。例如，若 `x_array` 被 `child_launch` 访问，以下是非法的，行为未定义：

```cpp
int x_array[10]; // 在父的局部内存中创建 x_array
child_launch<<< 1, 1 >>>(x_array);
```

程序员有时难以意识到变量何时被编译器放入局部内存。作为一般规则，传递给子核函数的所有存储都应从全局内存堆显式分配，用 `cudaMalloc()`、`new()` 或通过在全局作用域声明 `__device__` 存储。例如：

```cpp
// 正确 - "value" 是全局存储
__device__ int value;
__device__ void x() {
    value = 5;
    child<<< 1, 1 >>>(&value);
}
// 无效 - "value" 是局部存储
__device__ void y() {
    int value = 5;
    child<<< 1, 1 >>>(&value);
}
```


#### 4.21.3.4.1 纹理内存

对纹理所映射的全局内存区域的写入，相对于纹理访问是不连贯的。纹理内存的连贯性在子网格调用时以及子网格完成时强制执行。这意味着子核函数启动之前对内存的写入会反映在子的纹理内存访问中。与上文全局内存类似，子对内存的写入从不保证反映在父的纹理内存访问中。在父网格退出之前访问子网格中线程所做修改的唯一方式，是通过启动到 `cudaStreamTailLaunch` 流中的核函数。父与子的并发访问可能导致不一致的数据。


### 4.21.4 编程接口


#### 4.21.4.1 基础

以下示例展示了一个纳入动态并行的简单 Hello World 程序：

```cpp
#include <stdio.h>
__global__ void childKernel()
{
    printf("Hello ");
}
```

```cpp
__global__ void tailKernel()
{
    printf("World!\n");
}
__global__ void parentKernel()
{
    // 启动子
    childKernel<<<1,1>>>();
    if (cudaSuccess != cudaGetLastError()) {
        return;
    }
    // 将 tail 启动到 cudaStreamTailLaunch 流中
    // 隐式同步：等待子完成
    tailKernel<<<1,1,0,cudaStreamTailLaunch>>>();
}
int main(int argc, char *argv[])
{
    // 启动父
    parentKernel<<<1,1>>>();
    if (cudaSuccess != cudaGetLastError()) {
        return 1;
    }
    // 等待父完成
    if (cudaSuccess != cudaDeviceSynchronize()) {
        return 2;
    }
    return 0;
}
```

此程序可按如下方式从命令行一步构建：

```cpp
$ nvcc -arch=sm_75 -rdc=true hello_world.cu -o hello -lcudadevrt
```


#### 4.21.4.2 CDP 的 C++ 语言接口

使用 CUDA C++ 进行动态并行的 CUDA 核函数可用的语言接口与 API 称为 CUDA Device Runtime。在可能的情况下，保留了 CUDA Runtime API 的语法与语义，以便于可在主机或设备环境中运行的例程重用代码。与 CUDA C++ 中的所有代码一样，此处概述的 API 与代码是每线程代码。这使每个线程能够就接下来执行哪个核函数或操作做出独特的、动态的决策。块内线程之间执行任何所提供的设备运行时 API 没有同步要求，这使得设备运行时 API 函数可在任意发散的核函数代码中调用而无死锁。


#### 4.21.4.2.1 设备侧核函数启动

可使用标准 CUDA `<<< >>>` 语法从设备启动核函数：

```cpp
kernel_name<<< Dg, Db, Ns, S >>>([kernel arguments]);
```

- `Dg` 的类型为 `dim3`，指定网格的维度与大小
- `Db` 的类型为 `dim3`，指定每个线程块的维度与大小
- `Ns` 的类型为 `size_t`，指定除此调用中静态分配的内存外，每个线程块动态分配的共享内存字节数。`Ns` 是可选参数，默认为 0。
- `S` 的类型为 `cudaStream_t`，指定与此调用关联的流。该流必须已在发出调用的同一网格中分配。`S` 是可选参数，默认为 NULL 流。


#### 4.21.4.2.1.1 启动是异步的

与主机侧启动相同，所有设备侧核函数启动相对于启动线程都是异步的。也就是说，`<<<>>>` 启动命令将立即返回，启动线程将继续执行，直到它到达隐式启动同步点，例如启动到 `cudaStreamTailLaunch` 流中的核函数（Tail Launch 流）。子网格可在启动后的任何时间开始执行，但不保证在启动线程到达隐式启动同步点之前开始执行。与主机侧启动类似，启动到不同流中的工作可能并发运行，但实际并发不受保证。依赖子核函数之间并发的程序不受 CUDA 编程模型支持，并将具有未定义行为。


#### 4.21.4.2.1.2 启动环境配置

所有全局设备配置设置（例如，从 `cudaDeviceGetCacheConfig()` 返回的共享内存与 L1 cache 大小，以及从 `cudaDeviceGetLimit()` 返回的设备限制）将从父继承。同样，诸如栈大小等设备限制将保持已配置状态。对于主机启动的核函数，从主机设置的每核函数配置将优先于全局设置。从设备启动核函数时也将使用这些配置。不可能从设备重新配置核函数的环境。


#### 4.21.4.2.2 事件

仅支持 CUDA 事件的流间同步能力。这意味着支持 `cudaStreamWaitEvent()`，但不支持 `cudaEventSynchronize()`、`cudaEventElapsedTime()` 与 `cudaEventQuery()`。由于不支持 `cudaEventElapsedTime()`，必须通过 `cudaEventCreateWithFlags()` 创建 `cudaEvent`，并传入 `cudaEventDisableTiming` 标志。与流一样，事件对象可在创建它们的网格内的所有线程之间共享，但局部于该网格，且不可传递给其他核函数。不保证事件句柄在网格之间唯一，因此在未创建它的网格内使用事件句柄将导致未定义行为。


#### 4.21.4.2.3 同步

若调用线程打算与其他线程调用的子网格同步，则由程序执行足够的线程间同步，例如通过 CUDA Event。由于不可能从父线程显式同步子工作，没有办法保证子网格中发生的更改对父网格内的线程可见。


#### 4.21.4.2.4 设备管理

仅运行核函数的设备可从该核函数控制。这意味着设备运行时不支持诸如 `cudaSetDevice()` 等设备 API。从 GPU 所见的活动设备（从 `cudaGetDevice()` 返回）将具有与从主机系统所见相同的设备号。`cudaDeviceGetAttribute()` 调用可请求关于另一设备的信息，因为此 API 允许将设备 ID 指定为调用参数。请注意，设备运行时不提供包罗万象的 `cudaGetDeviceProperties()` API——属性必须单独查询。


### 4.21.5 编程指南


#### 4.21.5.1 性能


#### 4.21.5.1.1 启用动态并行的核函数开销

在控制动态启动时处于活动状态的系统软件可能对当时正在运行的任何核函数施加开销，无论它是否自行调用核函数启动。此开销来自设备运行时的执行跟踪与管理软件，并可能导致性能下降。一般而言，此开销由链接设备运行时库的应用程序承担。


#### 4.21.5.2 实现限制与局限

动态并行保证本文档中描述的所有语义，然而，某些硬件与软件资源是实现相关的，并限制使用设备运行时的程序的规模、性能及其他属性。


#### 4.21.5.2.1 运行时


#### 4.21.5.2.1.1 内存占用

设备运行时系统软件为各种管理目的预留内存，特别是为跟踪挂起的网格启动而预留。可用配置控件减小此预留的大小，以换取某些启动限制。细节参见下文配置选项。


#### 4.21.5.2.1.2 挂起的核函数启动

当核函数启动时，所有关联的配置与参数数据会被跟踪，直到核函数完成。这些数据存储在系统管理的启动池中。固定大小启动池的大小可通过从主机调用 `cudaDeviceSetLimit()` 并指定 `cudaLimitDevRuntimePendingLaunchCount` 来配置。


#### 4.21.5.3 兼容性与互操作性

CDP2 是默认版本。可用 `-DCUDA_FORCE_CDP1_IF_SUPPORTED` 编译函数，以选择在计算能力低于 9.0 的设备上不使用 CDP2。

|  | 用 CUDA12.0 及更新版本编译的函数（默认） | 用 CUDA 12.0 之前或用 CUDA 12.0 及更新版本并指定 `-DCUDA_FORCE_CDP1_IF_SUPPORTED` 编译的函数 |
| --- | --- | --- |
| 编译 | 若设备代码引用 `cudaDeviceSynchronize` 则编译错误。 | 若代码引用 `cudaStreamTailLaunch` 或 `cudaStreamFireAndForget` 则编译错误。若设备代码引用 `cudaDeviceSynchronize` 且代码为 sm_90 或更新版本编译则编译错误。 |
| 计算能力 < 9.0 | 使用新接口。 | 使用旧接口。 |
| 计算能力 9.0 及更高 | 使用新接口。 | 使用新接口。若函数在设备代码中引用 `cudaDeviceSynchronize`，函数加载返回 `cudaErrorSymbolNotFound`（若代码为计算能力低于 9.0 的设备编译，但使用 JIT 在计算能力 9.0 或更高的设备上运行，可能发生此情况）。 |

使用 CDP1 与 CDP2 的函数可在同一上下文中同时加载并运行。CDP1 函数能够使用 CDP1 特定特性（例如 `cudaDeviceSynchronize`），CDP2 函数能够使用 CDP2 特定特性（例如 tail launch 与 fire-and-forget launch）。使用 CDP1 的函数不能启动使用 CDP2 的函数，反之亦然。若将使用 CDP1 的函数在其调用图中包含将使用 CDP2 的函数，或反之，则在函数加载期间会导致 `cudaErrorCdpVersionMismatch`。旧版 CDP1 的行为未包含在本文档中。有关 CDP1 的信息，请参阅 CUDA 编程指南的旧版本。


### 4.21.6 从 PTX 进行设备侧启动

前面各节讨论了使用 CUDA Device Runtime 实现动态并行。动态并行也可从 PTX 执行。对于以 Parallel Thread Execution（PTX）为目标、并计划在其语言中支持动态并行的编程语言与编译器实现者，本节提供与在 PTX 级别支持核函数启动相关的底层细节。


#### 4.21.6.1 核函数启动 API

设备侧核函数启动可使用从 PTX 可访问的以下两个 API 实现：`cudaLaunchDevice()` 与 `cudaGetParameterBuffer()`。`cudaLaunchDevice()` 使用通过调用 `cudaGetParameterBuffer()` 获得并用所启动核函数的参数填充的参数缓冲区，启动指定的核函数。参数缓冲区可为 NULL，即若所启动的核函数不接受任何参数，则无需调用 `cudaGetParameterBuffer()`。


#### 4.21.6.1.1 cudaLaunchDevice

在 PTX 级别，`cudaLaunchDevice()` 在使用前需要以下列两种形式之一声明。

```cpp
// .address_size 为 64 时 cudaLaunchDevice() 的 PTX 级声明
.extern .func(.param .b32 func_retval0) cudaLaunchDevice
(
  .param .b64 func,
  .param .b64 parameterBuffer,
  .param .align 4 .b8 gridDimension[12],
  .param .align 4 .b8 blockDimension[12],
  .param .b32 sharedMemSize,
  .param .b64 stream
)
;
```

下面的 CUDA 级声明映射到上述 PTX 级声明之一，并可在系统头文件 `cuda_device_runtime_api.h` 中找到。该函数在 `cudadevrt` 系统库中定义，必须与程序链接才能使用设备侧核函数启动功能。

```cpp
// cudaLaunchDevice() 的 CUDA 级声明
extern "C" __device__
cudaError_t cudaLaunchDevice(void *func, void *parameterBuffer,
                             dim3 gridDimension, dim3 blockDimension,
                             unsigned int sharedMemSize,
                             cudaStream_t stream);
```

第一个参数是指向要启动的核函数的指针，第二个参数是保存所启动核函数实际参数的参数缓冲区。参数缓冲区的布局在下文参数缓冲区布局中说明。其他参数指定启动配置，即网格维度、块维度、共享内存大小，以及与启动关联的流（有关启动配置的详细描述，请参见核函数配置）。


#### 4.21.6.1.2 cudaGetParameterBuffer

`cudaGetParameterBuffer()` 在使用前需要在 PTX 级别声明。PTX 级声明必须采用下列两种形式之一，取决于地址大小：

```cpp
// .address_size 为 64 时 cudaGetParameterBuffer() 的 PTX 级声明
.extern .func(.param .b64 func_retval0) cudaGetParameterBuffer
(
  .param .b64 alignment,
  .param .b64 size
)
;
```

以下 `cudaGetParameterBuffer()` 的 CUDA 级声明映射到上述 PTX 级声明：

```cpp
// cudaGetParameterBuffer() 的 CUDA 级声明
extern "C" __device__
void *cudaGetParameterBuffer(size_t alignment, size_t size);
```

第一个参数指定参数缓冲区的对齐要求，第二个参数指定以字节为单位的大小要求。在当前实现中，`cudaGetParameterBuffer()` 返回的参数缓冲区始终保证按 64 字节对齐，且对齐要求参数被忽略。然而，建议向 `cudaGetParameterBuffer()` 传递正确的对齐要求值——即要放入参数缓冲区的任何参数的最大对齐——以确保将来的可移植性。


#### 4.21.6.2 参数缓冲区布局

禁止对参数缓冲区中的参数重新排序，并且放入

参数缓冲区的每个单独参数都需要对齐。也就是说，每个参数必须放在参数缓冲区中第 n 个字节处，其中 n 是大于前一参数所占用最后一个字节偏移的、参数大小的最小倍数。参数缓冲区的最大大小为 4KB。有关 CUDA 编译器生成的 PTX 代码的更详细描述，请参见 PTX 3.5 规范。


## 4.22 CUDA 与 API 的互操作性

直接从 API 访问 CUDA 中的 GPU 数据，允许用 CUDA 核函数读写数据，从而在从其他 API 消费它们的同时提供 CUDA 特性。有两个主要概念：直接方法，即与 OpenGL 和 Direct3D[9-11] 的图形互操作性，它使 OpenGL 与 Direct3D 的资源能够映射到 CUDA 地址空间；以及更灵活的外部资源互操作性，其中内存与同步对象可通过 OS 级句柄导入与导出进行访问。以下 API 受支持：Direct3D[11-12]、Vulkan 以及 NVIDIA Software Communication Interface 互操作性。


### 4.22.1 图形互操作性

在用 CUDA 访问 Direct3D 或 OpenGL 资源（例如 VBO（顶点缓冲区对象））之前，必须对其进行注册与映射。使用相应的 CUDA 函数注册（参见下面的示例）会返回类型为 `struct cudaGraphicsResource` 的 CUDA 图形资源，它持有 CUDA 设备指针或数组。要在核函数中访问设备数据，必须映射该资源。在资源已注册期间，可按需多次映射与取消映射。已映射的资源由核函数使用：对缓冲区通过 `cudaGraphicsResourceGetMappedPointer()` 返回的设备内存地址访问，对 CUDA 数组通过 `cudaGraphicsSubResourceGetMappedArray()` 访问。一旦 CUDA 不再需要该资源，即可取消注册。主要步骤如下：

1. 向 CUDA 注册图形缓冲区

2. 映射资源

3. 访问已映射资源的设备指针或数组

4. 在 CUDA 核函数中使用设备指针或数组

5. 取消映射资源

6. 取消注册资源

请注意，注册资源代价较高，因此理想情况下每个资源仅调用一次；然而，对于打算使用该资源的每个 CUDA 上下文，都需要单独注册该资源。可调用 `cudaGraphicsResourceSetMapFlags()` 指定使用提示（只写、只读），CUDA 驱动程序可用其优化资源管理。另请注意，当资源在已映射时通过 OpenGL、Direct3D 或不同的 CUDA 上下文访问时，会产生未定义结果。


#### 4.22.1.1 OpenGL 互操作性

可映射到 CUDA 地址空间的 OpenGL 资源是 OpenGL 缓冲区、纹理与 renderbuffer 对象。缓冲区对象使用 `cudaGraphicsGLRegisterBuffer()` 注册，在 CUDA 中它表现为普通设备指针。纹理或 renderbuffer 对象使用 `cudaGraphicsGLRegisterImage()` 注册，在 CUDA 中它表现为 CUDA 数组。若纹理或 render buffer 对象已用 `cudaGraphicsRegisterFlagsSurfaceLoadStore` 标志注册，则可对其进行写入。`cudaGraphicsGLRegisterImage()` 支持具有 1、2 或 4 个分量且内部类型为 float（例如 `GL_RGBA_FLOAT32`）、规范化整数（例如 `GL_RGBA8`、`GL_INTENSITY16`）以及非规范化整数（例如 `GL_RGBA8UI`）的所有纹理格式。


## 示例：simpleGL 互操作性

以下代码示例使用核函数动态修改存储在顶点缓冲区对象（VBO）中的 2D width × height 顶点网格，并经历以下主要步骤：

1. 向 CUDA 注册 VBO

2. 循环：映射 VBO 以供 CUDA 写入

3. 循环：运行 CUDA 核函数以修改顶点位置

4. 循环：取消映射 VBO

5. 循环：使用 OpenGL 渲染结果

6. 取消注册并删除 VBO 本节的完整示例 `simpleGL` 可在此处找到，https://github.com/NVIDIA/ cuda-samples/tree/master/Samples/5_Domain_Specific/simpleGL 。

```cpp
__global__ void simple_vbo_kernel(float4 *pos, unsigned int width, unsigned
```

,→int height, float time)

```cpp
{
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    // 计算 uv 坐标
    float u = x / (float)width;
    float v = y / (float)height;
    u = u * 2.0f - 1.0f;
    v = v * 2.0f - 1.0f;
    // 计算简单正弦波图案
    float freq = 4.0f;
    float w = sinf(u * freq + time) * cosf(v * freq + time) * 0.5f;
    // 写入输出顶点
    pos[y * width + x] = make_float4(u, w, v, 1.0f);
```

```cpp
}
int main(int argc, char **argv)
{
    char *ref_file = NULL;
    pArgc = &argc;
    pArgv = argv;
#if defined(__linux__)
    setenv("DISPLAY", ":0", 0);
#endif
    printf("%s starting...\n", sSDKsample);
    if (argc > 1) {
        if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
            // 在此模式下，我们运行非 OpenGL，并对
```

,→VBO 是否正确生成进行比较

```cpp
getCmdLineArgumentString(argc, (const char **)argv, "file", (char
```

,→**)&ref_file);

```cpp
    }
}
printf("\n");
// 首先初始化 OpenGL 上下文
if (false == initGL(&argc, argv)) {
    return false;
}
// 注册回调
glutDisplayFunc(display);
glutKeyboardFunc(keyboard);
glutMouseFunc(mouse);
glutMotionFunc(motion);
glutCloseFunc(cleanup);
// 创建空的顶点缓冲区对象 (VBO)
// 1. 向 CUDA 注册 VBO
createVBO(&vbo, &cuda_vbo_resource, cudaGraphicsMapFlagsWriteDiscard);
// 开始渲染主循环
// 5. 使用 OpenGL 渲染结果
glutMainLoop();
printf("%s completed, returned %s\n", sSDKsample, (g_TotalErrors == 0) ?
```

,→"OK" : "ERROR!");

```cpp
    exit(g_TotalErrors == 0 ? EXIT_SUCCESS : EXIT_FAILURE);
}
```

```cpp
void createVBO(GLuint *vbo, struct cudaGraphicsResource **vbo_res, unsigned
```

,→int vbo_res_flags)

```cpp
{
    assert(vbo);
    // 创建缓冲区对象
    glGenBuffers(1, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, *vbo);
    // 初始化缓冲区对象
    unsigned int size = mesh_width * mesh_height * 4 * sizeof(float);
    glBufferData(GL_ARRAY_BUFFER, size, 0, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    // 向 CUDA 注册此缓冲区对象
    checkCudaErrors(cudaGraphicsGLRegisterBuffer(vbo_res, *vbo, vbo_res_
```

,→flags));

```cpp
    SDK_CHECK_ERROR_GL();
}
void display()
{
    float4 *dptr;
    // 2. 映射 VBO 以供 CUDA 写入
    checkCudaErrors(cudaGraphicsMapResources(1, &cuda_vbo_resource, 0));
    size_t num_bytes;
    checkCudaErrors(cudaGraphicsResourceGetMappedPointer((void **)&dptr, &num_
```

,→bytes, cuda_vbo_resource));

```cpp
// 3. 运行 CUDA 核函数以修改顶点位置
// 调用 CUDA 核函数
dim3 block(8, 8, 1);
dim3 grid(mesh_width / block.x, mesh_height / block.y, 1);
simple_vbo_kernel<<<grid, block>>>(dptr, mesh_width, mesh_height, g_
```

,→fAnim);

```cpp
// 4. 取消映射 VBO
checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0));
glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
// 设置视图矩阵
glMatrixMode(GL_MODELVIEW);
glLoadIdentity();
glTranslatef(0.0, 0.0, translate_z);
glRotatef(rotate_x, 1.0, 0.0, 0.0);
glRotatef(rotate_y, 0.0, 1.0, 0.0);
// 5. 使用 OpenGL 渲染更新后的内容
glBindBuffer(GL_ARRAY_BUFFER, vbo);
```

```cpp
    glVertexPointer(4, GL_FLOAT, 0, 0);
    glEnableClientState(GL_VERTEX_ARRAY);
    glColor3f(1.0, 0.0, 0.0);
    glDrawArrays(GL_POINTS, 0, mesh_width * mesh_height);
    glDisableClientState(GL_VERTEX_ARRAY);
    glutSwapBuffers();
    g_fAnim += 0.01f;
}
void deleteVBO(GLuint *vbo, struct cudaGraphicsResource *vbo_res)
{
    // 6. 取消注册并删除 VBO
    checkCudaErrors(cudaGraphicsUnregisterResource(vbo_res));
    glBindBuffer(1, *vbo);
    glDeleteBuffers(1, vbo);
    *vbo = 0;
}
void cleanup()
{
    if (vbo) {
        deleteVBO(&vbo, cuda_vbo_resource);
    }
}
```

限制与注意事项。

- 其资源正在共享的 OpenGL 上下文必须对发出任何 OpenGL 互操作性 API 调用的主机线程为当前上下文。
- 当 OpenGL 纹理变为 bindless（例如通过使用 `glGetTextureHandle` 或 `glGetImageHandle` API 请求图像或纹理句柄）时，它不能向 CUDA 注册。应用程序需要在请求图像或纹理句柄之前为互操作注册纹理。


#### 4.22.1.2 Direct3D 互操作性

Direct3D 互操作性支持 Direct3D9、Direct3D10 与 Direct3D11，但不支持 Direct3D12；此处我们聚焦 Direct3D11，有关 Direct3D9 与 Direct3D10 请参见 CUDA 编程指南 12.9。可映射到 CUDA 地址空间的 Direct3D 资源是 Direct3D 缓冲区、纹理与表面。这些资源使用 `cudaGraphicsD3D11RegisterResource()` 注册。CUDA 上下文仅可与以 `DriverType` 设置为 `D3D_DRIVER_TYPE_HARDWARE` 创建的 Direct3D11 设备互操作。

## 示例：2D 纹理 Direct3D11 互操作

以下代码片段来自 simpleD3D11Texture 示例，https://github.com/NVIDIA/ cuda-samples/tree/master/Samples/5_Domain_Specific/simpleD3D11Texture。完整示例包含大量样板 DX11 代码，此处我们聚焦于 CUDA 侧。CUDA 核函数 `cuda_kernel_texture_2d` 在闪烁的蓝色背景上用移动的红/绿斜线图案绘制 2D 纹理，它依赖于先前的纹理值。底层数据是一个 2D CUDA 数组，其中行偏移由 pitch 定义。

```cpp
/*
 * 用移动的红/绿斜线图案在闪烁的蓝色背景上
 * 绘制 2D 纹理。请注意，此核函数会读取并
 * 写入纹理，因此该纹理未按
 * WriteDiscard 映射。
 */
__global__ void cuda_kernel_texture_2d(unsigned char *surface, int width,
                                       int height, size_t pitch, float t) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  float *pixel;
  // 由于量化到网格中，可能出现
  // 线程数多于像素的情况，跳过那些不
  // 对应有效像素的线程
  if (x >= width || y >= height) return;
  // 获取指向像素 (x,y) 的指针
  pixel = (float *)(surface + y * pitch) + 4 * x;
  // 填充它
  float value_x = 0.5f + 0.5f * cos(t + 10.0f * ((2.0f * x) / width - 1.0f));
  float value_y = 0.5f + 0.5f * cos(t + 10.0f * ((2.0f * y) / height - 1.0f));
  pixel[0] = 0.5 * pixel[0] + 0.5 * pow(value_x, 3.0f); // 红
  pixel[1] = 0.5 * pixel[1] + 0.5 * pow(value_y, 3.0f); // 绿
  pixel[2] = 0.5f + 0.5f * cos(t); // 蓝
  pixel[3] = 1; // alpha
}
extern "C" void cuda_texture_2d(void *surface, int width, int height,
                                size_t pitch, float t) {
  cudaError_t error = cudaSuccess;
  dim3 Db = dim3(16, 16); // 块维度固定为 256 个线程
  dim3 Dg = dim3((width + Db.x - 1) / Db.x, (height + Db.y - 1) / Db.y);
  cuda_kernel_texture_2d<<<Dg, Db>>>((unsigned char *)surface, width, height,
                                     pitch, t);
  error = cudaGetLastError();
  if (error != cudaSuccess) {
    printf("cuda_kernel_texture_2d() failed to launch error = %d\n", error);
  }
}
```

为了让指针与数据缓冲区保持在一起，使用了以下数据结构：

```cpp
// DX11 与 CUDA 之间共享的 2D 纹理数据结构
struct {
  ID3D11Texture2D *pTexture;
  ID3D11ShaderResourceView *pSRView;
  cudaGraphicsResource *cudaResource;
  void *cudaLinearMemory;
  size_t pitch;
  int width;
  int height;
  int offsetInShader;
} g_texture_2d;
```

在 Direct3D 设备和纹理初始化之后，资源会向 CUDA 注册一次。为了匹配 Direct3D 像素格式，CUDA 数组以相同的宽度和高度分配，并且 pitch 与 Direct3D 纹理的行 pitch 相匹配。

```cpp
// 注册在 CUDA 核函数中使用的 Direct3D 资源
// 我们将对 g_texture_2d 进行读写，因此不要为其设置任何特殊的 map
```

,→标志

```cpp
cudaGraphicsD3D11RegisterResource(&g_texture_2d.cudaResource,
                                  g_texture_2d.pTexture,
                                  cudaGraphicsRegisterFlagsNone);
getLastCudaError("cudaGraphicsD3D11RegisterResource (g_texture_2d) failed
```

,→");

```cpp
// CUDA 不能直接写入纹理：该纹理被视为
// cudaArray，并且只能映射为纹理
// 创建一个缓冲区，以便 CUDA 可以写入其中
// 像素格式为 DXGI_FORMAT_R32G32B32A32_FLOAT
cudaMallocPitch(&g_texture_2d.cudaLinearMemory, &g_texture_2d.pitch,
                g_texture_2d.width * sizeof(float) * 4,
                g_texture_2d.height);
getLastCudaError("cudaMallocPitch (g_texture_2d) failed");
cudaMemset(g_texture_2d.cudaLinearMemory, 1,
           g_texture_2d.pitch * g_texture_2d.height);
```

在渲染循环中，资源被映射，启动 CUDA 核函数以更新纹理数据，然后资源被取消映射。在此步骤之后，使用 Direct3D 设备将更新后的纹理绘制到屏幕上。

```cpp
cudaStream_t stream = 0;
const int nbResources = 3;
cudaGraphicsResource *ppResources[nbResources] = {
    g_texture_2d.cudaResource, g_texture_3d.cudaResource,
    g_texture_cube.cudaResource,
};
cudaGraphicsMapResources(nbResources, ppResources, stream);
getLastCudaError("cudaGraphicsMapResources(3) failed");
// 运行将填充这些纹理内容的核函数
RunKernels();
// 取消映射资源
cudaGraphicsUnmapResources(nbResources, ppResources, stream);
getLastCudaError("cudaGraphicsUnmapResources(3) failed");
```

最后，一旦资源在 CUDA 中不再需要，便取消注册并释放设备数组。

```cpp
// 取消注册 Cuda 资源
cudaGraphicsUnregisterResource(g_texture_2d.cudaResource);
getLastCudaError("cudaGraphicsUnregisterResource (g_texture_2d) failed");
cudaFree(g_texture_2d.cudaLinearMemory);
getLastCudaError("cudaFree (g_texture_2d) failed");
```


#### 4.22.1.3 Scalable Link Interface（SLI）配置中的互操作

在具有多块 GPU 的系统中，所有启用 CUDA 的 GPU 都通过 CUDA 驱动和运行时作为独立设备可访问。当系统处于 SLI 模式时则有所不同。SLI 是一种硬件配置的多 GPU 配置，通过在多块 GPU 之间划分工作负载来提高渲染性能。隐式 SLI 模式（由驱动做出假设）已不再受支持，但显式 SLI 仍然受支持。显式 SLI 意味着应用程序了解并通过 API（例如 Vulkan、DirectX、GL）为 SLI 组中的所有设备管理 SLI 状态。当系统处于 SLI 模式时，有一些特殊注意事项：

- 在一块 GPU 上的某个 CUDA 设备中进行的分配，将消耗属于该 Direct3D 或 OpenGL 设备的 SLI 配置中其他 GPU 上的内存。因此，分配可能比预期更早失败。
- 应用程序应为 SLI 配置中的每块 GPU 创建多个 CUDA 上下文。虽然这不是严格要求，但它可以避免设备之间不必要的数据传输。应用程序可以使用 Direct3D 的 `cudaD3D[9|10|11]GetDevices()` 以及 OpenGL 的 `cudaGLGetDevices()` 这组调用，来识别在当前帧和下一帧中执行渲染的设备所对应的 CUDA 设备句柄。根据这些信息，应用程序通常会选择适当的设备，并在 `deviceList` 参数设置为 `cudaD3D[9|10|11]DeviceListCurrentFrame` 或 `cudaGLDeviceListCurrentFrame` 时，将 Direct3D 或 OpenGL 资源映射到由 `cudaD3D[9|10|11]GetDevices()` 或 `cudaGLGetDevices()` 返回的 CUDA 设备。
- 从 `cudaGraphicsD3D[9|10|11]RegisterResource` 和 `cudaGraphicsGLRegister[Buffer|Image]` 返回的资源必须仅在发生注册的设备上使用。因此，在 SLI 配置中，当不同帧的数据在不同的 CUDA 设备上计算时，有必要分别注册这些资源。


### 4.22.2 外部资源互操作

外部资源互操作允许 CUDA 导入由 API 显式导出的某些资源。这些对象通常使用操作系统原生的句柄导出，例如 Linux 上的文件描述符或 Windows 上的 NT 句柄。这使得可以在其他 API 与 CUDA 之间高效地共享资源，而无需在其间复制或复制一份。它支持以下 API：Direct3D[11-12]、Vulkan 以及 NVIDIA Software Communication Interface Interoperability。可以导入的资源有两类：

- 内存对象可以使用 `cudaImportExternalMemory()` 导入到 CUDA 中。随后，可以使用通过 `cudaExternalMemoryGetMappedBuffer()` 映射到该内存对象上的设备指针，或通过 `cudaExternalMemoryGetMappedMipmappedArray()` 映射的 CUDA mipmapped 数组，从核函数内部访问已导入的内存对象。根据内存对象的类型，可能可以在单个内存对象上建立多个映射。这些映射必须与导出 API 所建立的映射设置相匹配。

任何不匹配的映射都会导致未定义行为。已导入的内存对象必须

使用 `cudaDestroyExternalMemory()` 释放。释放内存对象并不会释放

到该对象的任何映射。因此，映射到该对象上的任何设备指针都必须

使用 `cudaFree()` 显式释放，而映射到该

对象上的任何 CUDA mipmapped 数组都必须使用 `cudaFreeMipmappedArray()` 显式释放。在对象被销毁之后访问

到该对象的映射是非法的。

- 同步对象可以使用 `cudaImportExternalSemaphore()` 导入到 CUDA 中。随后，可以使用 `cudaSignalExternalSemaphoresAsync()` 对已导入的同步对象发信号，并使用 `cudaWaitExternalSemaphoresAsync()` 等待它。在对应的信号发出之前发出等待是非法的。此外，根据已导入同步对象的类型，对其如何发信号和等待可能还有额外约束，如后续各节所述。已导入的 semaphore 对象必须使用 `cudaDestroyExternalSemaphore()` 释放。在销毁 semaphore 对象之前，所有未完成的信号和等待都必须已完成。


#### 4.22.2.1 Vulkan 互操作

在同一硬件上耦合执行 Vulkan 图形与计算工作负载，可以最大化 GPU 利用率并避免不必要的拷贝。请注意，这不是一份 Vulkan 指南，我们仅关注与 CUDA 的互操作；有关 Vulkan 指南，请参阅 https://www.vulkan.org/learn# vulkan-tutorials。实现 Vulkan-CUDA 互操作的主要步骤包括：

1. 初始化 Vulkan，创建并导出外部缓冲区和/或同步对象

2. 使用匹配设备的 UUID 设置 Vulkan 正在运行的 CUDA 设备

3. 获取内存和/或同步句柄

4. 使用这些句柄在 CUDA 中导入内存和/或同步对象

5. 将设备指针或 mipmapped 数组映射到内存对象上

6. 通过定义

执行顺序（对同步对象发信号和等待），在 CUDA 和 Vulkan 中互换使用已导入的内存对象。本节借助 simpleVulkan 示例（https://github. com/NVIDIA/cuda-samples/tree/master/Samples/5_Domain_Specific/simpleVulkan）解释上述步骤。我们逐步讲解该示例，聚焦于 CUDA 互操作所需的部分。某些变体通过独立片段加以说明。

**注意**

本节所用的代码示例使用直接内存分配和资源创建。由于若干原因，这并不是当前最佳实践，包括可创建的

实例数量受限。然而，要理解互操作，需要了解底层的 Vulkan 代码以及特定的标志。有关更符合当前最佳实践的示例（使用 VulkanMemoryAllocator），请参阅 NVProSamples 仓库中的 sample_cuda_interop。以下数据结构在整个示例中使用：

```cpp
class VulkanCudaSineWave : public VulkanBaseApp {
  typedef struct UniformBufferObject_st {
    mat4x4 modelViewProj;
```

```cpp
} UniformBufferObject;
VkBuffer m_heightBuffer, m_xyBuffer, m_indexBuffer;
VkDeviceMemory m_heightMemory, m_xyMemory, m_indexMemory;
UniformBufferObject m_ubo;
VkSemaphore m_vkWaitSemaphore, m_vkSignalSemaphore;
SineWaveSimulation m_sim;
cudaStream_t m_stream;
cudaExternalSemaphore_t m_cudaWaitSemaphore, m_cudaSignalSemaphore, m_
```

,→cudaTimelineSemaphore;

```cpp
cudaExternalMemory_t m_cudaVertMem;
float *m_cudaHeightMap;
// ...
```


#### 4.22.2.1.1 设置 Vulkan 设备

为了导出内存对象，必须创建启用了 `VK_KHR_external_memory_capabilities` 扩展的 Vulkan 实例，以及启用了 `VK_KHR_external_memory` 的设备。此外，还必须启用平台特定的句柄类型：对于 Windows 为 `VK_KHR_external_memory_win32`，对于基于 UNIX 的系统为 `VK_KHR_external_memory_fd`。类似地，为了导出同步对象，需要在设备级别启用 `VK_KHR_external_semaphore_capabilities`，并在实例级别启用 `VK_KHR_external_semaphore`。以及用于句柄的平台特定扩展，即 Windows 的 `VK_KHR_external_semaphore_win32` 和基于 Unix 系统的 `VK_KHR_external_semaphore_fd`。在 simpleVulkan 示例中，这些扩展通过以下枚举启用。

```cpp
std::vector<const char *> getRequiredExtensions() const {
  std::vector<const char *> extensions;
  extensions.push_back(VK_KHR_EXTERNAL_MEMORY_CAPABILITIES_EXTENSION_NAME);
  extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_CAPABILITIES_EXTENSION_
```

,→NAME);

```cpp
    return extensions;
  }
  std::vector<const char *> getRequiredDeviceExtensions() const {
    std::vector<const char *> extensions;
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_EXTENSION_NAME);
    extensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);
#ifdef _WIN64
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#else
    extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
    extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
#endif /* _WIN64 */
    return extensions;
  }
```

然后将它们添加到 Vulkan 实例和设备创建信息中，详情请参见 simpleVulkan 示例。


#### 4.22.2.1.2 使用匹配的设备 UUID 初始化 CUDA

导入由 Vulkan 导出的内存和同步对象时，必须在创建它们的同一设备上导入并映射。对应于创建这些对象的 Vulkan 物理设备的 CUDA 设备，可通过比较 CUDA 设备的 UUID 与 Vulkan 物理设备的 UUID 来确定，如下面来自 simpleVulkan 示例的代码片段所示，其中 `vkDeviceUUID` 是 Vulkan API 结构体 `vkPhysicalDeviceIDProperties.deviceUUID` 的成员，并定义了当前 Vulkan 实例的物理设备 id。

```cpp
// 来自 CUDA 示例 `simpleVulkan`
int SineWaveSimulation::initCuda(uint8_t *vkDeviceUUID, size_t UUID_SIZE) {
  int current_device = 0;
  int device_count = 0;
  int devices_prohibited = 0;
  cudaDeviceProp deviceProp;
  checkCudaErrors(cudaGetDeviceCount(&device_count));
  if (device_count == 0) {
    fprintf(stderr, "CUDA error: no devices supporting CUDA.\n");
    exit(EXIT_FAILURE);
  }
  // 查找由 Vulkan 选定的 GPU
  while (current_device < device_count) {
    cudaGetDeviceProperties(&deviceProp, current_device);
    if ((deviceProp.computeMode != cudaComputeModeProhibited)) {
      // 将 cuda 设备 UUID 与 vulkan UUID 比较
      int ret = memcmp((void *)&deviceProp.uuid, vkDeviceUUID, UUID_SIZE);
      if (ret == 0) {
        checkCudaErrors(cudaSetDevice(current_device));
        checkCudaErrors(cudaGetDeviceProperties(&deviceProp, current_device));
        printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n",
               current_device, deviceProp.name, deviceProp.major,
               deviceProp.minor);
        return current_device;
      }
    } else {
      devices_prohibited++;
    }
    current_device++;
  }
  if (devices_prohibited == device_count) {
    fprintf(stderr,
```

```cpp
            "CUDA error:"
            " No Vulkan-CUDA Interop capable GPU found.\n");
    exit(EXIT_FAILURE);
  }
  return -1;
}
```

请注意，Vulkan 物理设备不应属于包含多于一个 Vulkan 物理设备的设备组。也就是说，由 `vkEnumeratePhysicalDeviceGroups` 返回的、包含给定 Vulkan 物理设备的设备组，其物理设备计数必须为 1。


#### 4.22.2.1.3 导出 Vulkan 内存对象

为了导出 Vulkan 内存对象，必须创建带有相应导出标志的缓冲区。请注意，句柄类型的枚举是平台特定的。

```cpp
void VulkanBaseApp::createExternalBuffer(
    VkDeviceSize size, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags properties,
    VkExternalMemoryHandleTypeFlagsKHR extMemHandleType, VkBuffer &buffer,
    VkDeviceMemory &bufferMemory) {
  VkBufferCreateInfo bufferInfo = {};
  bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bufferInfo.size = size;
  bufferInfo.usage = usage;
  bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  VkExternalMemoryBufferCreateInfo externalMemoryBufferInfo = {};
  externalMemoryBufferInfo.sType =
      VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
  externalMemoryBufferInfo.handleTypes = extMemHandleType;
  bufferInfo.pNext = &externalMemoryBufferInfo;
  if (vkCreateBuffer(m_device, &bufferInfo, nullptr, &buffer) != VK_SUCCESS) {
    throw std::runtime_error("failed to create buffer!");
  }
  VkMemoryRequirements memRequirements;
  vkGetBufferMemoryRequirements(m_device, buffer, &memRequirements);
#ifdef _WIN64
  WindowsSecurityAttributes winSecurityAttributes;
  VkExportMemoryWin32HandleInfoKHR vulkanExportMemoryWin32HandleInfoKHR = {};
  vulkanExportMemoryWin32HandleInfoKHR.sType =
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_WIN32_HANDLE_INFO_KHR;
  vulkanExportMemoryWin32HandleInfoKHR.pNext = NULL;
  vulkanExportMemoryWin32HandleInfoKHR.pAttributes = &winSecurityAttributes;
  vulkanExportMemoryWin32HandleInfoKHR.dwAccess =
      DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE;
  vulkanExportMemoryWin32HandleInfoKHR.name = (LPCWSTR)NULL;
```

```cpp
#endif /* _WIN64 */
  VkExportMemoryAllocateInfoKHR vulkanExportMemoryAllocateInfoKHR = {};
  vulkanExportMemoryAllocateInfoKHR.sType =
      VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO_KHR;
#ifdef _WIN64
  vulkanExportMemoryAllocateInfoKHR.pNext =
      extMemHandleType & VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT_KHR
          ? &vulkanExportMemoryWin32HandleInfoKHR
          : NULL;
  vulkanExportMemoryAllocateInfoKHR.handleTypes = extMemHandleType;
#else
  vulkanExportMemoryAllocateInfoKHR.pNext = NULL;
  vulkanExportMemoryAllocateInfoKHR.handleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
#endif /* _WIN64 */
  VkMemoryAllocateInfo allocInfo = {};
  allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  allocInfo.pNext = &vulkanExportMemoryAllocateInfoKHR;
  allocInfo.allocationSize = memRequirements.size;
  allocInfo.memoryTypeIndex = findMemoryType(
      m_physicalDevice, memRequirements.memoryTypeBits, properties);
  if (vkAllocateMemory(m_device, &allocInfo, nullptr, &bufferMemory) !=
      VK_SUCCESS) {
    throw std::runtime_error("failed to allocate external buffer memory!");
  }
  vkBindBufferMemory(m_device, buffer, bufferMemory, 0);
}
```


#### 4.22.2.1.4 导出 Vulkan 同步对象

在 GPU 上执行的 Vulkan API 调用是异步的。为了定义执行顺序，Vulkan 中提供了可与 CUDA 共享的 semaphore 和 fence。与内存对象类似，semaphore 可以由 Vulkan 导出，需要根据 semaphore 的类型使用导出标志创建它们。存在二进制 semaphore 和 timeline semaphore。二进制 semaphore 仅有 1 位计数器，要么已发信号要么未发信号。Timeline semaphore 具有 64 位计数器，可用于使用同一 semaphore 定义执行顺序。在 simpleVulkan 示例中，存在针对 timeline 和二进制 semaphore 的代码路径。

```cpp
void VulkanBaseApp::createExternalSemaphore(
    VkSemaphore &semaphore, VkExternalSemaphoreHandleTypeFlagBits handleType)
```

,→{

```cpp
  VkSemaphoreCreateInfo semaphoreInfo = {};
  semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
  VkExportSemaphoreCreateInfoKHR exportSemaphoreCreateInfo = {};
  exportSemaphoreCreateInfo.sType =
      VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO_KHR;
#ifdef _VK_TIMELINE_SEMAPHORE
  VkSemaphoreTypeCreateInfo timelineCreateInfo;
```

```cpp
  timelineCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
  timelineCreateInfo.pNext = NULL;
  timelineCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  timelineCreateInfo.initialValue = 0;
  exportSemaphoreCreateInfo.pNext = &timelineCreateInfo;
#else
  exportSemaphoreCreateInfo.pNext = NULL;
#endif /* _VK_TIMELINE_SEMAPHORE */
  exportSemaphoreCreateInfo.handleTypes = handleType;
  semaphoreInfo.pNext = &exportSemaphoreCreateInfo;
  if (vkCreateSemaphore(m_device, &semaphoreInfo, nullptr, &semaphore) !=
      VK_SUCCESS) {
    throw std::runtime_error(
        "failed to create synchronization objects for a CUDA-Vulkan!");
  }
}
```


#### 4.22.2.1.5 导入内存对象

由 Vulkan 导出的专用（dedicated）和非专用内存对象都可以导入到 CUDA 中。导入 Vulkan 专用内存对象时，必须设置标志 `cudaExternalMemoryDedicated`。在 Windows 上，使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan 内存对象可以使用与该对象关联的 NT 句柄导入到 CUDA 中，如下所示。请注意，CUDA 不取得该 NT 句柄的所有权，关闭该句柄是应用程序的责任，当不再需要它时。NT 句柄持有对资源的引用，因此必须在释放底层内存之前显式释放它。在 Linux 上，使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT` 导出的 Vulkan 内存对象可以使用与该对象关联的文件描述符导入到 CUDA 中，如下所示。请注意，一旦导入成功，CUDA 即取得该文件描述符的所有权。在成功导入之后使用该文件描述符会导致未定义行为。

```cpp
// 来自 CUDA 示例 `simpleVulkan`
void importCudaExternalMemory(void **cudaPtr, cudaExternalMemory_t &cudaMem,
                              VkDeviceMemory &vkMem, VkDeviceSize size,
                              VkExternalMemoryHandleTypeFlagBits
```

,→handleType) {

```cpp
cudaExternalMemoryHandleDesc externalMemoryHandleDesc = {};
if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
  externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
} else if (handleType &
           VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
  externalMemoryHandleDesc.type =
      cudaExternalMemoryHandleTypeOpaqueWin32Kmt;
} else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
  externalMemoryHandleDesc.type = cudaExternalMemoryHandleTypeOpaqueFd;
} else {
  throw std::runtime_error("Unknown handle type requested!");
```

```cpp
    }
    externalMemoryHandleDesc.size = size;
#ifdef _WIN64
    externalMemoryHandleDesc.handle.win32.handle =
        (HANDLE)getMemHandle(vkMem, handleType);
#else
    externalMemoryHandleDesc.handle.fd =
        (int)(uintptr_t)getMemHandle(vkMem, handleType);
#endif
    checkCudaErrors(
        cudaImportExternalMemory(&cudaMem, &externalMemoryHandleDesc));
```

使用 `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan 内存对象也可以在存在命名句柄时使用命名句柄导入，如下面的独立片段所示。

```cpp
cudaExternalMemory_t importVulkanMemoryObjectFromNamedNTHandle(LPCWSTR name,
```

,→unsigned long long size, bool isDedicated) {

```cpp
   cudaExternalMemory_t extMem = NULL;
   cudaExternalMemoryHandleDesc desc = {};
   memset(&desc, 0, sizeof(desc));
   desc.type = cudaExternalMemoryHandleTypeOpaqueWin32;
   desc.handle.win32.name = (void *)name;
   desc.size = size;
   if (isDedicated) {
       desc.flags |= cudaExternalMemoryDedicated;
   }
   cudaImportExternalMemory(&extMem, &desc);
   return extMem;
}
```


#### 4.22.2.1.6 将缓冲区映射到已导入的内存对象上

导入内存对象之后，必须先映射它们才能使用。可以将设备指针映射到已导入的内存对象上，如下所示。映射的偏移和大小必须与使用相应 Vulkan API 创建映射时所指定的相匹配。所有已映射的设备指针都必须使用 `cudaFree()` 释放。

```cpp
// 来自 CUDA 示例 `simpleVulkan`，函数的延续
```

,→`importCudaExternalMemory`

```cpp
cudaExternalMemoryBufferDesc externalMemBufferDesc = {};
externalMemBufferDesc.offset = 0;
externalMemBufferDesc.size = size;
externalMemBufferDesc.flags = 0;
checkCudaErrors(cudaExternalMemoryGetMappedBuffer(cudaPtr, cudaMem,
```

```cpp
&
```

,→externalMemBufferDesc));

```cpp
}
```


#### 4.22.2.1.7 将 mipmapped 数组映射到已导入的内存对象上

可以将 CUDA mipmapped 数组映射到已导入的内存对象上，如下所示。偏移、维度、格式和 mip 级别数必须与使用相应 Vulkan API 创建映射时所指定的相匹配。此外，如果该 mipmapped 数组在 Vulkan 中作为颜色目标绑定，则必须设置标志 `cudaArrayColorAttachment`。所有已映射的 mipmapped 数组都必须使用 `cudaFreeMipmappedArray()` 释放。以下独立代码片段展示了在将 mipmapped 数组映射到已导入的内存对象上时，如何将 Vulkan 参数转换为相应的 CUDA 参数。

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t
```

,→extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, ,→cudaExtent *extent, unsigned int flags, unsigned int numLevels) {

```cpp
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;
    // 注意：'mipmap' 最终必须使用 cudaFreeMipmappedArray() 释放
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);
    return mipmap;
}
//end mapMipmappedArrayOntoExternalMemory
//begin getCudaChannelFormatDescForVulkanFormat
cudaChannelFormatDesc getCudaChannelFormatDescForVulkanFormat(VkFormat format)
{
    cudaChannelFormatDesc d;
    memset(&d, 0, sizeof(d));
    switch (format) {
       case VK_FORMAT_R8_UINT: d.x = 8; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R8_SINT: d.x = 8; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R8G8_UINT: d.x = 8; d.y = 8; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R8G8_SINT: d.x = 8; d.y = 8; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R8G8B8A8_UINT: d.x = 8; d.y = 8; d.z = 8; d.w
```

,→= 8; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R8G8B8A8_SINT: d.x = 8; d.y = 8; d.z = 8; d.w
```

,→= 8; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R16_UINT: d.x = 16; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R16_SINT: d.x = 16; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R16G16_UINT: d.x = 16; d.y = 16; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R16G16_SINT: d.x = 16; d.y = 16; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R16G16B16A16_UINT: d.x = 16; d.y = 16; d.z = 16; d.w
```

,→= 16; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R16G16B16A16_SINT: d.x = 16; d.y = 16; d.z = 16; d.w
```

,→= 16; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R32_UINT: d.x = 32; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R32_SINT: d.x = 32; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R32_SFLOAT: d.x = 32; d.y = 0; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindFloat; break;

```cpp
case VK_FORMAT_R32G32_UINT: d.x = 32; d.y = 32; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R32G32_SINT: d.x = 32; d.y = 32; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R32G32_SFLOAT: d.x = 32; d.y = 32; d.z = 0; d.w
```

,→= 0; d.f = cudaChannelFormatKindFloat; break;

```cpp
case VK_FORMAT_R32G32B32A32_UINT: d.x = 32; d.y = 32; d.z = 32; d.w
```

,→= 32; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case VK_FORMAT_R32G32B32A32_SINT: d.x = 32; d.y = 32; d.z = 32; d.w
```

,→= 32; d.f = cudaChannelFormatKindSigned; break;

```cpp
case VK_FORMAT_R32G32B32A32_SFLOAT: d.x = 32; d.y = 32; d.z = 32; d.w
```

,→= 32; d.f = cudaChannelFormatKindFloat; break;

```cpp
       default: assert(0);
    }
    return d;
}
//end getCudaChannelFormatDescForVulkanFormat
//begin getCudaExtentForVulkanExtent
cudaExtent getCudaExtentForVulkanExtent(VkExtent3D vkExt, uint32_t
```

,→arrayLayers, VkImageViewType vkImageViewType) {

```cpp
cudaExtent e = { 0, 0, 0 };
switch (vkImageViewType) {
    case VK_IMAGE_VIEW_TYPE_1D: e.width = vkExt.width; e.height =
```

,→0; e.depth = 0; break;

```cpp
case VK_IMAGE_VIEW_TYPE_2D: e.width = vkExt.width; e.height =
```

,→vkExt.height; e.depth = 0; break;

```cpp
case VK_IMAGE_VIEW_TYPE_3D: e.width = vkExt.width; e.height =
```

,→vkExt.height; e.depth = vkExt.depth; break;

```cpp
case VK_IMAGE_VIEW_TYPE_CUBE: e.width = vkExt.width; e.height =
```

,→vkExt.height; e.depth = arrayLayers; break;

```cpp
case VK_IMAGE_VIEW_TYPE_1D_ARRAY: e.width = vkExt.width; e.height =
```

,→0; e.depth = arrayLayers; break;

```cpp
case VK_IMAGE_VIEW_TYPE_2D_ARRAY: e.width = vkExt.width; e.height =
```

,→vkExt.height; e.depth = arrayLayers; break;

```cpp
case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: e.width = vkExt.width; e.height =
```

,→vkExt.height; e.depth = arrayLayers; break;

```cpp
        default: assert(0);
    }
    return e;
}
//end getCudaExtentForVulkanExtent
//begin getCudaMipmappedArrayFlagsForVulkanImage
unsigned int getCudaMipmappedArrayFlagsForVulkanImage(VkImageViewType
```

,→vkImageViewType,

```cpp
VkImageUsageFlags
```

,→vkImageUsageFlags,

```cpp
bool
```

,→allowSurfaceLoadStore) {

```cpp
unsigned int flags = 0;
switch (vkImageViewType) {
    case VK_IMAGE_VIEW_TYPE_CUBE: flags |= cudaArrayCubemap;
```

,→ break;

```cpp
case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: flags |= cudaArrayCubemap |
```

,→cudaArrayLayered; break;

```cpp
case VK_IMAGE_VIEW_TYPE_1D_ARRAY: flags |= cudaArrayLayered;
```

,→ break;

```cpp
case VK_IMAGE_VIEW_TYPE_2D_ARRAY: flags |= cudaArrayLayered;
```

,→ break;

```cpp
        default: break;
    }
    if (vkImageUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) {
        flags |= cudaArrayColorAttachment;
    }
    if (allowSurfaceLoadStore) {
        flags |= cudaArraySurfaceLoadStore;
    }
    return flags;
}
```


#### 4.22.2.1.8 导入同步对象

使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT` 导出的 Vulkan semaphore 对象可以使用与该对象关联的文件描述符导入到 CUDA 中，如下所示。请注意，一旦导入成功，CUDA 即取得该文件描述符的所有权。在成功导入之后使用该文件描述符会导致未定义行为。

而使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT` 导出的 Vulkan semaphore 对象可以使用与该对象关联的 NT 句柄导入到 CUDA 中，如下所示。请注意，CUDA 不取得该 NT 句柄的所有权，关闭该句柄是应用程序的责任，当不再需要它时。NT 句柄持有对资源的引用，因此必须在释放底层 semaphore 之前显式释放它。并且，使用 `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT` 导出的 Vulkan semaphore 对象可以使用与该对象关联的全局共享 D3DKMT 句柄导入到 CUDA 中，如下所示。由于全局共享 D3DKMT 句柄不持有对底层 semaphore 的引用，当对该资源的所有其他引用都被销毁时，它会自动被销毁。

```cpp
  void importCudaExternalSemaphore(
      cudaExternalSemaphore_t &cudaSem, VkSemaphore &vkSem,
      VkExternalSemaphoreHandleTypeFlagBits handleType) {
    cudaExternalSemaphoreHandleDesc externalSemaphoreHandleDesc = {};
#ifdef _VK_TIMELINE_SEMAPHORE
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType &
               VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
    }
#else
    if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueWin32;
    } else if (handleType &
               VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_KMT_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueWin32Kmt;
    } else if (handleType & VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT) {
      externalSemaphoreHandleDesc.type =
          cudaExternalSemaphoreHandleTypeOpaqueFd;
    }
#endif /* _VK_TIMELINE_SEMAPHORE */
    else {
      throw std::runtime_error("Unknown handle type requested!");
    }
#ifdef _WIN64
    externalSemaphoreHandleDesc.handle.win32.handle =
        (HANDLE)getSemaphoreHandle(vkSem, handleType);
#else
    externalSemaphoreHandleDesc.handle.fd =
        (int)(uintptr_t)getSemaphoreHandle(vkSem, handleType);
#endif
    externalSemaphoreHandleDesc.flags = 0;
```

```cpp
  checkCudaErrors(
      cudaImportExternalSemaphore(&cudaSem, &externalSemaphoreHandleDesc));
}
```


#### 4.22.2.1.9 对已导入的同步对象发信号/等待

可以对已导入的 Vulkan semaphore 发信号和等待，如下所示。对 semaphore 发信号会将其设置为已发信号状态，而对于 timeline semaphore，则会将计数器设置为信号调用中指定的值。等待该信号的对应等待必须在 Vulkan 中发出。此外，对于二进制 semaphore，等待该信号的等待必须在该信号发出之后发出。等待 semaphore 会一直等到它到达已发信号状态或所指定的等待值。已发信号的二进制 semaphore 随后会将其重置回未发信号状态。该等待所等待的对应信号必须在 Vulkan 中发出。此外，对于二进制 semaphore，信号必须在此等待可以发出之前发出。在以下来自 simpleVulkan 示例的代码摘录中，仅在 Vulkan 对围绕顶点缓冲区的 semaphore 发信号之后，才调用仿真步骤 / CUDA 核函数。在仿真步骤之后，另一个 semaphore 被发信号，或者在 timeline semaphore 的情况下，同一个 semaphore 由 CUDA 增加，以便等待该 semaphore 的 Vulkan 部分可以继续使用更新后的顶点缓冲区进行渲染。

```cpp
#ifdef _VK_TIMELINE_SEMAPHORE
    static uint64_t waitValue = 1;
    static uint64_t signalValue = 2;
    cudaExternalSemaphoreWaitParams waitParams = {};
    waitParams.flags = 0;
    waitParams.params.fence.value = waitValue;
    cudaExternalSemaphoreSignalParams signalParams = {};
    signalParams.flags = 0;
    signalParams.params.fence.value = signalValue;
    // 等待 vulkan 完成其工作
    checkCudaErrors(cudaWaitExternalSemaphoresAsync(&m_cudaTimelineSemaphore,
                                                    &waitParams, 1, m_
```

,→stream));

```cpp
    // 现在推进仿真，调用 CUDA 核函数
    m_sim.stepSimulation(time, m_stream);
    // 向 vulkan 发信号以使用更新后的缓冲区继续
    checkCudaErrors(cudaSignalExternalSemaphoresAsync(
        &m_cudaTimelineSemaphore, &signalParams, 1, m_stream));
    waitValue += 2;
    signalValue += 2;
#else
    cudaExternalSemaphoreWaitParams waitParams = {};
    waitParams.flags = 0;
    waitParams.params.fence.value = 0;
```

```cpp
cudaExternalSemaphoreSignalParams signalParams = {};
signalParams.flags = 0;
signalParams.params.fence.value = 0;
// 等待 vulkan 完成其工作
checkCudaErrors(cudaWaitExternalSemaphoresAsync(&m_cudaWaitSemaphore,
                                                &waitParams, 1, m_
```

,→stream));

```cpp
    // 现在推进仿真，调用 CUDA 核函数
    m_sim.stepSimulation(time, m_stream);
    // 向 vulkan 发信号以使用更新后的缓冲区继续
    checkCudaErrors(cudaSignalExternalSemaphoresAsync(
        &m_cudaSignalSemaphore, &signalParams, 1, m_stream));
#endif /* _VK_TIMELINE_SEMAPHORE */
```


#### 4.22.2.1.10 OpenGL 互操作

「OpenGL 互操作」中概述的传统 OpenGL-CUDA 互操作，是由 CUDA 直接消费在 OpenGL 中创建的句柄。然而，由于 OpenGL 也可以消费在 Vulkan 中创建的内存和同步对象，因此存在一种进行 OpenGL-CUDA 互操作的替代方法。本质上，由 Vulkan 导出的内存和同步对象可以同时导入到 OpenGL 和 CUDA 中，然后用于协调 OpenGL 与 CUDA 之间的内存访问。有关如何导入由 Vulkan 导出的内存和同步对象的更多详情，请参阅以下 OpenGL 扩展：

- GL_EXT_memory_object
- GL_EXT_memory_object_fd
- GL_EXT_memory_object_win32
- GL_EXT_semaphore
- GL_EXT_semaphore_fd
- GL_EXT_semaphore_win32


#### 4.22.2.2 Direct3D 互操作

将 Direct3D[11|12] 资源导入到 CUDA 对 Direct3D11 和 Direct3D12 均受支持。我们仅关注 Direct3D12；有关 Direct3D11，请参阅 CUDA programming guide 12.9。


#### 4.22.2.2.1 匹配设备 LUID

导入由 Direct3D12 导出的内存和同步对象时，必须在创建它们的同一设备上导入并映射。对应于创建这些对象的 Direct3D12 设备的 CUDA 设备，可通过比较 CUDA 设备的 LUID 与 Direct3D12 设备的 LUID 来确定，如下面的代码示例所示。请注意，Direct3D12 设备不得在链接节点适配器上创建，即由 `ID3D12Device::GetNodeCount` 返回的节点计数必须为 1。

```cpp
int getCudaDeviceForD3D12Device(ID3D12Device *d3d12Device) {
    LUID d3d12Luid = d3d12Device->GetAdapterLuid();
```

```cpp
int cudaDeviceCount;
cudaGetDeviceCount(&cudaDeviceCount);
for (int cudaDevice = 0; cudaDevice < cudaDeviceCount; cudaDevice++) {
    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, cudaDevice);
    char *cudaLuid = deviceProp.luid;
    if (!memcmp(&d3d12Luid.LowPart, cudaLuid, sizeof(d3d12Luid.LowPart)) &
```

,→&

```cpp
!memcmp(&d3d12Luid.HighPart, cudaLuid + sizeof(d3d12Luid.LowPart),
```

,→ sizeof(d3d12Luid.HighPart))) {

```cpp
            return cudaDevice;
        }
    }
    return cudaInvalidDeviceId;
}
```


#### 4.22.2.2.2 导入内存对象

有几种不同的方式可以从 NT 句柄导入内存对象。请注意，当不再需要 NT 句柄时，关闭它是应用程序的责任。NT 句柄持有对资源的引用，因此必须在释放底层内存之前显式释放它。导入 Direct3D 资源时，必须像下面的片段中那样设置标志 `cudaExternalMemoryDedicated`。通过在调用 `ID3D12Device::CreateHeap` 时设置标志 `D3D12_HEAP_FLAG_SHARED` 创建的可共享 Direct3D12 heap 内存对象，可以使用与该对象关联的 NT 句柄导入到 CUDA 中，如下所示。

```cpp
cudaExternalMemory_t importD3D12HeapFromNTHandle(HANDLE handle, unsigned long
```

,→long size) {

```cpp
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalMemoryHandleTypeD3D12Heap;
    desc.handle.win32.handle = (void *)handle;
    desc.size = size;
    cudaImportExternalMemory(&extMem, &desc);
    // 若不再需要输入参数 'handle'，应将其关闭
    CloseHandle(handle);
    return extMem;
}
```

可共享的 Direct3D12 heap 内存对象也可以在存在命名句柄时使用命名句柄导入：

```cpp
cudaExternalMemory_t importD3D12HeapFromNamedNTHandle(LPCWSTR name, unsigned
```

,→long long size) {

```cpp
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalMemoryHandleTypeD3D12Heap;
    desc.handle.win32.name = (void *)name;
    desc.size = size;
    cudaImportExternalMemory(&extMem, &desc);
    return extMem;
}
```

通过在调用 `D3D12Device::CreateCommittedResource` 时设置标志 `D3D12_HEAP_FLAG_SHARED` 创建的可共享 Direct3D12 committed resource，可以使用与该对象关联的 NT 句柄导入到 CUDA 中，如下所示。导入 Direct3D12 committed resource 时，必须设置标志 `cudaExternalMemoryDedicated`。

```cpp
cudaExternalMemory_t importD3D12CommittedResourceFromNTHandle(HANDLE handle,
```

,→unsigned long long size) {

```cpp
    cudaExternalMemory_t extMem = NULL;
    cudaExternalMemoryHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
    desc.handle.win32.handle = (void *)handle;
    desc.size = size;
    desc.flags |= cudaExternalMemoryDedicated;
    cudaImportExternalMemory(&extMem, &desc);
    // 若不再需要输入参数 'handle'，应将其关闭
    CloseHandle(handle);
    return extMem;
}
```

可共享的 Direct3D12 committed resource 也可以在存在命名句柄时使用命名句柄导入，如下所示。

```cpp
cudaExternalMemory_t importD3D12CommittedResourceFromNamedNTHandle(LPCWSTR
```

,→name, unsigned long long size) {

```cpp
cudaExternalMemory_t extMem = NULL;
cudaExternalMemoryHandleDesc desc = {};
memset(&desc, 0, sizeof(desc));
desc.type = cudaExternalMemoryHandleTypeD3D12Resource;
desc.handle.win32.name = (void *)name;
```

```cpp
    desc.size = size;
    desc.flags |= cudaExternalMemoryDedicated;
    cudaImportExternalMemory(&extMem, &desc);
    return extMem;
}
```


#### 4.22.2.2.3 将缓冲区映射到已导入的内存对象上

可以将设备指针映射到已导入的内存对象上，如下所示。映射的偏移和大小必须与使用相应 Direct3D12 API 创建映射时所指定的相匹配。所有已映射的设备指针都必须使用 `cudaFree()` 释放。

```cpp
void * mapBufferOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long
```

,→long offset, unsigned long long size) {

```cpp
    void *ptr = NULL;
    cudaExternalMemoryBufferDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.offset = offset;
    desc.size = size;
    cudaExternalMemoryGetMappedBuffer(&ptr, extMem, &desc);
    // 注意：'ptr' 最终必须使用 cudaFree() 释放
    return ptr;
}
```


#### 4.22.2.2.4 将 mipmapped 数组映射到已导入的内存对象上

可以将 CUDA mipmapped 数组映射到已导入的内存对象上，如下所示。偏移、维度、格式和 mip 级别数必须与使用相应 Direct3D12 API 创建映射时所指定的相匹配。此外，如果该 mipmapped 数组可以在 Direct3D12 中作为渲染目标绑定，则必须设置标志 `cudaArrayColorAttachment`。所有已映射的 mipmapped 数组都必须使用 `cudaFreeMipmappedArray()` 释放。以下代码示例展示了在将 mipmapped 数组映射到已导入的内存对象上时，如何将参数转换为相应的 CUDA 参数。

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t
```

,→extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, ,→cudaExtent *extent, unsigned int flags, unsigned int numLevels) {

```cpp
cudaMipmappedArray_t mipmap = NULL;
cudaExternalMemoryMipmappedArrayDesc desc = {};
memset(&desc, 0, sizeof(desc));
desc.offset = offset;
desc.formatDesc = *formatDesc;
desc.extent = *extent;
```

```cpp
    desc.flags = flags;
    desc.numLevels = numLevels;
    // 注意：'mipmap' 最终必须使用 cudaFreeMipmappedArray() 释放
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);
    return mipmap;
}
cudaChannelFormatDesc getCudaChannelFormatDescForDxgiFormat(DXGI_FORMAT
```

,→dxgiFormat)

```cpp
{
    cudaChannelFormatDesc d;
    memset(&d, 0, sizeof(d));
    switch (dxgiFormat) {
        case DXGI_FORMAT_R8_UINT: d.x = 8; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R8_SINT: d.x = 8; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R8G8_UINT: d.x = 8; d.y = 8; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R8G8_SINT: d.x = 8; d.y = 8; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R8G8B8A8_UINT: d.x = 8; d.y = 8; d.z = 8; d.
```

,→w = 8; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R8G8B8A8_SINT: d.x = 8; d.y = 8; d.z = 8; d.
```

,→w = 8; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R16_UINT: d.x = 16; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R16_SINT: d.x = 16; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R16G16_UINT: d.x = 16; d.y = 16; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R16G16_SINT: d.x = 16; d.y = 16; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R16G16B16A16_UINT: d.x = 16; d.y = 16; d.z = 16; d.
```

,→w = 16; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R16G16B16A16_SINT: d.x = 16; d.y = 16; d.z = 16; d.
```

,→w = 16; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R32_UINT: d.x = 32; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R32_SINT: d.x = 32; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R32_FLOAT: d.x = 32; d.y = 0; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindFloat; break;

```cpp
case DXGI_FORMAT_R32G32_UINT: d.x = 32; d.y = 32; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R32G32_SINT: d.x = 32; d.y = 32; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R32G32_FLOAT: d.x = 32; d.y = 32; d.z = 0; d.
```

,→w = 0; d.f = cudaChannelFormatKindFloat; break;

```cpp
case DXGI_FORMAT_R32G32B32A32_UINT: d.x = 32; d.y = 32; d.z = 32; d.
```

,→w = 32; d.f = cudaChannelFormatKindUnsigned; break;

```cpp
case DXGI_FORMAT_R32G32B32A32_SINT: d.x = 32; d.y = 32; d.z = 32; d.
```

,→w = 32; d.f = cudaChannelFormatKindSigned; break;

```cpp
case DXGI_FORMAT_R32G32B32A32_FLOAT: d.x = 32; d.y = 32; d.z = 32; d.
```

,→w = 32; d.f = cudaChannelFormatKindFloat; break;

```cpp
        default: assert(0);
    }
    return d;
}
cudaExtent getCudaExtentForD3D12Extent(UINT64 width, UINT height, UINT16
```

,→depthOrArraySize, D3D12_SRV_DIMENSION d3d12SRVDimension) {

```cpp
cudaExtent e = { 0, 0, 0 };
switch (d3d12SRVDimension) {
    case D3D12_SRV_DIMENSION_TEXTURE1D: e.width = width; e.height
```

,→= 0; e.depth = 0; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE2D: e.width = width; e.height
```

,→= height; e.depth = 0; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE3D: e.width = width; e.height
```

,→= height; e.depth = depthOrArraySize; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURECUBE: e.width = width; e.height
```

,→= height; e.depth = depthOrArraySize; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE1DARRAY: e.width = width; e.height
```

,→= 0; e.depth = depthOrArraySize; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE2DARRAY: e.width = width; e.height
```

,→= height; e.depth = depthOrArraySize; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: e.width = width; e.height
```

,→= height; e.depth = depthOrArraySize; break;

```cpp
        default: assert(0);
    }
    return e;
}
unsigned int getCudaMipmappedArrayFlagsForD3D12Resource(D3D12_SRV_DIMENSION
```

,→d3d12SRVDimension, D3D12_RESOURCE_FLAGS d3d12ResourceFlags, bool ,→allowSurfaceLoadStore) {

```cpp
unsigned int flags = 0;
switch (d3d12SRVDimension) {
    case D3D12_SRV_DIMENSION_TEXTURECUBE: flags |= cudaArrayCubemap;
```

,→ break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY: flags |= cudaArrayCubemap
```

,→| cudaArrayLayered; break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE1DARRAY: flags |= cudaArrayLayered;
```

,→ break;

```cpp
case D3D12_SRV_DIMENSION_TEXTURE2DARRAY: flags |= cudaArrayLayered;
```

,→ break;

```cpp
default: break;
```

```cpp
    }
    if (d3d12ResourceFlags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) {
        flags |= cudaArrayColorAttachment;
    }
    if (allowSurfaceLoadStore) {
        flags |= cudaArraySurfaceLoadStore;
    }
    return flags;
}
```


#### 4.22.2.2.5 导入同步对象

通过在调用 `ID3D12Device::CreateFence` 时设置标志 `D3D12_FENCE_FLAG_SHARED` 创建的可共享 Direct3D12 fence 对象，可以使用与该对象关联的 NT 句柄导入到 CUDA 中，如下所示。请注意，当不再需要该句柄时，关闭它是应用程序的责任。NT 句柄持有对资源的引用，因此必须在释放底层 semaphore 之前显式释放它。

```cpp
cudaExternalSemaphore_t importD3D12FenceFromNTHandle(HANDLE handle) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.handle = handle;
    cudaImportExternalSemaphore(&extSem, &desc);
    // 若不再需要输入参数 'handle'，应将其关闭
    CloseHandle(handle);
    return extSem;
}
```

可共享的 Direct3D12 fence 对象也可以在存在命名句柄时使用命名句柄导入，如下所示。

```cpp
cudaExternalSemaphore_t importD3D12FenceFromNamedNTHandle(LPCWSTR name) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalSemaphoreHandleTypeD3D12Fence;
    desc.handle.win32.name = (void *)name;
    cudaImportExternalSemaphore(&extSem, &desc);
    return extSem;
```

```cpp
}
```


#### 4.22.2.2.6 对已导入的同步对象发信号/等待

一旦从 Direct3D12 导入了带有 fence 的 semaphore，就可以对它们发信号和等待。对 fence 对象发信号会设置其值。等待该信号的对应等待必须在 Direct3D12 中发出。请注意，等待该信号的等待必须在该信号发出之后发出。

```cpp
void signalExternalSemaphore(cudaExternalSemaphore_t extSem, unsigned long
```

,→long value, cudaStream_t stream) {

```cpp
    cudaExternalSemaphoreSignalParams params = {};
    memset(&params, 0, sizeof(params));
    params.params.fence.value = value;
    cudaSignalExternalSemaphoresAsync(&extSem, &params, 1, stream);
}
```

fence 对象会一直等到其值变得大于或等于指定值。它所等待的对应信号必须在 Direct3D12 中发出。请注意，信号必须在此等待可以发出之前发出。

```cpp
void waitExternalSemaphore(cudaExternalSemaphore_t extSem, unsigned long long
```

,→value, cudaStream_t stream) {

```cpp
    cudaExternalSemaphoreWaitParams params = {};
    memset(&params, 0, sizeof(params));
    params.params.fence.value = value;
    cudaWaitExternalSemaphoresAsync(&extSem, &params, 1, stream);
}
```


#### 4.22.2.3 NVIDIA Software Communication Interface 互操作（NVSCI）

NvSciBuf 和 NvSciSync 是为以下目的开发的接口：

- NvSciBuf：允许应用程序在内存中分配和交换缓冲区
- NvSciSync：允许应用程序在操作边界管理同步对象

有关这些接口的更多详情，请访问：https://docs.nvidia.com/drive。


#### 4.22.2.3.1 导入内存对象

要分配与给定 CUDA 设备兼容的 NvSciBuf 对象，必须在 NvSciBuf 属性列表中使用 `NvSciBufGeneralAttrKey_GpuId` 设置相应的 GPU id，如下所示。可选地，应用程序可以指定以下属性 -

- NvSciBufGeneralAttrKey_NeedCpuAccess：指定缓冲区是否需要 CPU 访问

- NvSciBufRawBufferAttrKey_Align：指定 NvSciBufType_RawBuffer 的对齐要求
- NvSciBufGeneralAttrKey_RequiredPerm：可以为每个 NvSciBuf 内存对象实例的不同 UMD 配置不同的访问权限。例如，为向 GPU 提供对缓冲区的只读访问权限，使用 `NvSciBufObjDupWithReducePerm()` 并以 `NvSciBufAccessPerm_Readonly` 作为输入参数创建该 NvSciBuf 对象的副本。然后如下所示将这个新创建的、权限已降低的副本对象导入到 CUDA 中
- NvSciBufGeneralAttrKey_EnableGpuCache：用于控制 GPU L2 可缓存性
- NvSciBufGeneralAttrKey_EnableGpuCompression：用于指定 GPU 压缩 注意 有关这些属性及其有效输入选项的更多详情，请参阅 NvSciBuf Documentation。

以下代码片段说明了它们的示例用法。

```cpp
NvSciBufObj createNvSciBufObject() {
   // 用于 CUDA 的 Raw Buffer 属性
    NvSciBufType bufType = NvSciBufType_RawBuffer;
    uint64_t rawsize = SIZE;
    uint64_t align = 0;
    bool cpuaccess_flag = true;
    NvSciBufAttrValAccessPerm perm = NvSciBufAccessPerm_ReadWrite;
    NvSciRmGpuId gpuid[] ={};
    CUuuid uuid;
    cuDeviceGetUuid(&uuid, dev);
    memcpy(&gpuid[0].bytes, &uuid.bytes, sizeof(uuid.bytes));
    // 在 dev 上禁用缓存
    NvSciBufAttrValGpuCache gpuCache[] = {{gpuid[0], false}};
    NvSciBufAttrValGpuCompression gpuCompression[] = {{gpuid[0],
```

,→NvSciBufCompressionType_GenericCompressible}};

```cpp
// 填入值
NvSciBufAttrKeyValuePair rawbuffattrs[] = {
     { NvSciBufGeneralAttrKey_Types, &bufType, sizeof(bufType) },
     { NvSciBufRawBufferAttrKey_Size, &rawsize, sizeof(rawsize) },
     { NvSciBufRawBufferAttrKey_Align, &align, sizeof(align) },
     { NvSciBufGeneralAttrKey_NeedCpuAccess, &cpuaccess_flag,
```

,→sizeof(cpuaccess_flag) },

```cpp
{ NvSciBufGeneralAttrKey_RequiredPerm, &perm, sizeof(perm) },
{ NvSciBufGeneralAttrKey_GpuId, &gpuid, sizeof(gpuid) },
{ NvSciBufGeneralAttrKey_EnableGpuCache, &gpuCache, sizeof(gpuCache)
```

,→},

```cpp
{ NvSciBufGeneralAttrKey_EnableGpuCompression, &gpuCompression,
```

,→sizeof(gpuCompression) }

```cpp
};
// 通过设置属性创建列表
err = NvSciBufAttrListSetAttrs(attrListBuffer, rawbuffattrs,
        sizeof(rawbuffattrs)/sizeof(NvSciBufAttrKeyValuePair));
```

```cpp
    NvSciBufAttrListCreate(NvSciBufModule, &attrListBuffer);
    // 协调并分配
    NvSciBufAttrListReconcile(&attrListBuffer, 1, &attrListReconciledBuffer,
                       &attrListConflictBuffer)
    NvSciBufObjAlloc(attrListReconciledBuffer, &bufferObjRaw);
    return bufferObjRaw;
}
NvSciBufObj bufferObjRo; // 只读 NvSciBuf 内存对象
// 创建指向同一内存缓冲区、权限已降低的重复句柄
NvSciBufObjDupWithReducePerm(bufferObjRaw, NvSciBufAccessPerm_Readonly, &
```

,→bufferObjRo);

```cpp
return bufferObjRo;
```

已分配的 NvSciBuf 内存对象可以使用 NvSciBufObj 句柄导入到 CUDA 中，如下所示。应用程序应查询已分配的 NvSciBufObj 的属性，以填充 CUDA External Memory Descriptor 所需的信息。请注意，属性列表和 NvSciBuf 对象应由应用程序维护。如果导入到 CUDA 中的 NvSciBuf 对象也被其他驱动映射，则根据 `NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 输出属性值，应用程序必须酌情使用 NvSciSync 对象（参见「导入同步对象」）作为屏障，以在 CUDA 与其他驱动之间保持一致性。

**注意**

有关如何分配和维护 NvSciBuf 对象的更多详情，请参阅 NvSciBuf API Documentation。

```cpp
cudaExternalMemory_t importNvSciBufObject (NvSciBufObj bufferObjRaw) {
    /*************** 查询 NvSciBuf 对象 **************/
    NvSciBufAttrKeyValuePair bufattrs[] = {
                { NvSciBufRawBufferAttrKey_Size, NULL, 0 },
                { NvSciBufGeneralAttrKey_GpuSwNeedCacheCoherency, NULL, 0 },
                { NvSciBufGeneralAttrKey_EnableGpuCompression, NULL, 0 }
    };
    NvSciBufAttrListGetAttrs(retList, bufattrs,
        sizeof(bufattrs)/sizeof(NvSciBufAttrKeyValuePair)));
                ret_size = *(static_cast<const uint64_t*>(bufattrs[0].value));
    // 注意缓存和压缩是按 GPU 的属性，因此读取
```

,→特定 gpu 的值，方法是比较 UUID

```cpp
// 读取由 NvSciBuf 授予的可缓存性
int numGpus = bufattrs[1].len / sizeof(NvSciBufAttrValGpuCache);
NvSciBufAttrValGpuCache[] cacheVal = (NvSciBufAttrValGpuCache
```

,→*)bufattrs[1].value;

```cpp
bool ret_cacheVal;
for (int i = 0; i < numGpus; i++) {
    if (memcmp(gpuid[0].bytes, cacheVal[i].gpuId.bytes, sizeof(CUuuid))
```

,→== 0) {

```cpp
        ret_cacheVal = cacheVal[i].cacheability);
    }
}
// 读取由 NvSciBuf 授予的压缩
numGpus = bufattrs[2].len / sizeof(NvSciBufAttrValGpuCompression);
NvSciBufAttrValGpuCompression[] compVal = (NvSciBufAttrValGpuCompression
```

,→*)bufattrs[2].value;

```cpp
NvSciBufCompressionType ret_compVal;
for (int i = 0; i < numGpus; i++) {
    if (memcmp(gpuid[0].bytes, compVal[i].gpuId.bytes, sizeof(CUuuid)) ==
```

,→0) {

```cpp
           ret_compVal = compVal[i].compressionType);
       }
   }
   /*************** 向 CUDA 注册 NvSciBuf **************/
   // 填充 CUDA_EXTERNAL_MEMORY_HANDLE_DESC
   cudaExternalMemoryHandleDesc memHandleDesc;
   memset(&memHandleDesc, 0, sizeof(memHandleDesc));
   memHandleDesc.type = cudaExternalMemoryHandleTypeNvSciBuf;
   memHandleDesc.handle.nvSciBufObject = bufferObjRaw;
   // 在此步骤中设置具有所需访问权限的 NvSciBuf 对象
   memHandleDesc.handle.nvSciBufObject = bufferObjRo;
   memHandleDesc.size = ret_size;
   cudaImportExternalMemory(&extMemBuffer, &memHandleDesc);
   return extMemBuffer;
}
```


#### 4.22.2.3.2 将缓冲区映射到已导入的内存对象上

可以将设备指针映射到已导入的内存对象上，如下所示。映射的偏移和大小可按已分配 NvSciBufObj 的属性填写。所有已映射的设备指针都必须使用 `cudaFree()` 释放。

```cpp
void * mapBufferOntoExternalMemory(cudaExternalMemory_t extMem, unsigned long
```

,→long offset, unsigned long long size) {

```cpp
    void *ptr = NULL;
    cudaExternalMemoryBufferDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.offset = offset;
    desc.size = size;
    cudaExternalMemoryGetMappedBuffer(&ptr, extMem, &desc);
    // 注意：'ptr' 最终必须使用 cudaFree() 释放
    return ptr;
}
```


#### 4.22.2.3.3 将 mipmapped 数组映射到已导入的内存对象上

可以将 CUDA mipmapped 数组映射到已导入的内存对象上，如下所示。偏移、维度和格式可按已分配 NvSciBufObj 的属性填写。所有已映射的 mipmapped 数组都必须使用 `cudaFreeMipmappedArray()` 释放。以下代码示例展示了在将 mipmapped 数组映射到已导入的内存对象上时，如何将 NvSciBuf 属性转换为相应的 CUDA 参数。

**注意**

mip 级别数必须为 1。

```cpp
cudaMipmappedArray_t mapMipmappedArrayOntoExternalMemory(cudaExternalMemory_t
```

,→extMem, unsigned long long offset, cudaChannelFormatDesc *formatDesc, ,→cudaExtent *extent, unsigned int flags, unsigned int numLevels) {

```cpp
    cudaMipmappedArray_t mipmap = NULL;
    cudaExternalMemoryMipmappedArrayDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.offset = offset;
    desc.formatDesc = *formatDesc;
    desc.extent = *extent;
    desc.flags = flags;
    desc.numLevels = numLevels;
    // 注意：'mipmap' 最终必须使用 cudaFreeMipmappedArray() 释放
    cudaExternalMemoryGetMappedMipmappedArray(&mipmap, extMem, &desc);
    return mipmap;
}
```


#### 4.22.2.3.4 导入同步对象

与给定 CUDA 设备兼容的 NvSciSync 属性可以使用 `cudaDeviceGetNvSciSyncAttributes()` 生成。返回的属性列表可用于创建保证与给定 CUDA 设备兼容的 NvSciSyncObj。

```cpp
NvSciSyncObj createNvSciSyncObject() {
    NvSciSyncObj nvSciSyncObj
    int cudaDev0 = 0;
    int cudaDev1 = 1;
    NvSciSyncAttrList signalerAttrList = NULL;
    NvSciSyncAttrList waiterAttrList = NULL;
    NvSciSyncAttrList reconciledList = NULL;
    NvSciSyncAttrList newConflictList = NULL;
    NvSciSyncAttrListCreate(module, &signalerAttrList);
    NvSciSyncAttrListCreate(module, &waiterAttrList);
    NvSciSyncAttrList unreconciledList[2] = {NULL, NULL};
    unreconciledList[0] = signalerAttrList;
    unreconciledList[1] = waiterAttrList;
```

```cpp
cudaDeviceGetNvSciSyncAttributes(signalerAttrList, cudaDev0, CUDA_
```

,→NVSCISYNC_ATTR_SIGNAL);

```cpp
cudaDeviceGetNvSciSyncAttributes(waiterAttrList, cudaDev1, CUDA_NVSCISYNC_
```

,→ATTR_WAIT);

```cpp
NvSciSyncAttrListReconcile(unreconciledList, 2, &reconciledList, &
```

,→newConflictList);

```cpp
    NvSciSyncObjAlloc(reconciledList, &nvSciSyncObj);
    return nvSciSyncObj;
}
```

（如上创建的）NvSciSync 对象可以使用 NvSciSyncObj 句柄导入到 CUDA 中，如下所示。请注意，即使在导入之后，NvSciSyncObj 句柄的所有权仍属于应用程序。

```cpp
cudaExternalSemaphore_t importNvSciSyncObject(void* nvSciSyncObj) {
    cudaExternalSemaphore_t extSem = NULL;
    cudaExternalSemaphoreHandleDesc desc = {};
    memset(&desc, 0, sizeof(desc));
    desc.type = cudaExternalSemaphoreHandleTypeNvSciSync;
    desc.handle.nvSciSyncObj = nvSciSyncObj;
    cudaImportExternalSemaphore(&extSem, &desc);
    // 在此点之后删除/释放 nvSciSyncObj 将导致
```

,→CUDA 中的未定义行为

```cpp
    return extSem;
}
```


#### 4.22.2.3.5 对已导入的同步对象发信号/等待

可以对已导入的 NvSciSyncObj 对象发信号，如下所述。对 NvSciSync 支持的 semaphore 对象发信号会初始化作为输入传入的 fence 参数。该 fence 参数由对应于上述信号的等待操作所等待。此外，等待该信号的等待必须在该信号发出之后发出。如果标志设置为 `cudaExternalSemaphoreSignalSkipNvSciBufMemSync`，则默认作为信号操作一部分执行的内存同步操作（针对本进程中所有已导入的 NvSciBuf）将被跳过。当 `NvsciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 为 FALSE 时，应设置此标志。

```cpp
void signalExternalSemaphore(cudaExternalSemaphore_t extSem, cudaStream_t
```

,→stream, void *fence) {

```cpp
cudaExternalSemaphoreSignalParams signalParams = {};
memset(&signalParams, 0, sizeof(signalParams));
```

```cpp
    signalParams.params.nvSciSync.fence = (void*)fence;
    signalParams.flags = 0; //OR cudaExternalSemaphoreSignalSkipNvSciBufMemSync
    cudaSignalExternalSemaphoresAsync(&extSem, &signalParams, 1, stream);
}
```

可以对已导入的 NvSciSyncObj 对象进行等待，如下所述。等待 NvSciSync 支持的 semaphore 对象会一直等到输入 fence 参数由对应的 signaler 发信号。此外，信号必须在等待可以发出之前发出。如果标志设置为 `cudaExternalSemaphoreWaitSkipNvSciBufMemSync`，则默认作为信号操作一部分执行的内存同步操作（针对本进程中所有已导入的 NvSciBuf）将被跳过。当 `NvsciBufGeneralAttrKey_GpuSwNeedCacheCoherency` 为 FALSE 时，应设置此标志。

```cpp
void waitExternalSemaphore(cudaExternalSemaphore_t extSem, cudaStream_t
```

,→stream, void *fence) {

```cpp
     cudaExternalSemaphoreWaitParams waitParams = {};
    memset(&waitParams, 0, sizeof(waitParams));
    waitParams.params.nvSciSync.fence = (void*)fence;
    waitParams.flags = 0; //OR cudaExternalSemaphoreWaitSkipNvSciBufMemSync
    cudaWaitExternalSemaphoresAsync(&extSem, &waitParams, 1, stream);
}
```

## 4.23 驱动入口点访问


### 4.23.1 简介

驱动入口点访问（Driver Entry Point Access）API 提供了一种检索 CUDA 驱动函数地址的方式。从 CUDA 11.3 开始，用户可以使用通过这些 API 获得的函数指针来调用可用的 CUDA 驱动 API。这些 API 提供的功能类似于其对应物：POSIX 平台上的 `dlsym` 以及 Windows 上的 `GetProcAddress`。所提供的 API 将允许用户：

- 使用 CUDA Driver API 检索驱动函数的地址。
- 使用 CUDA Runtime API 检索驱动函数的地址。
- 请求 CUDA 驱动函数的每线程默认流（per-thread default stream）版本。更多详情请参见「检索每线程默认流版本」。
- 在较旧的工具包上通过较新的驱动访问新的 CUDA 特性。


### 4.23.2 驱动函数 Typedef

为帮助检索 CUDA Driver API 入口点，CUDA Toolkit 提供了对包含所有 CUDA 驱动 API 函数指针定义的头文件的访问。这些头文件随

CUDA Toolkit 安装，并可在工具包的 `include/` 目录中获得。下表汇总了包含各 CUDA API 头文件对应 typedef 的头文件。

**表 30：** CUDA 驱动 API 的 Typedef 头文件

|  |  | API 头文件 | API Typedef 头文件 |
| --- | --- | --- | --- |
|  |  | cuda.h | cudaTypedefs.h |
|  |  | cudaGL.h | cudaGLTypedefs.h |
|  |  | cudaProfiler.h | cudaProfilerTypedefs.h |
|  |  | cudaVDPAU.h | cudaVDPAUTypedefs.h |
|  |  | cudaEGL.h | cudaEGLTypedefs.h |
|  |  | cudaD3D9.h | cudaD3D9Typedefs.h |
|  |  | cudaD3D10.h | cudaD3D10Typedefs.h |
|  |  | cudaD3D11.h | cudaD3D11Typedefs.h |
| 上述头文件本身并不定义实际的函数指针；它们定义的是 |  |  |  |
| 函数指针的 typedef。例如，`cudaTypedefs.h` 中有如下针对驱动 API `cuMemAl￾loc` 的 typedef： |  |  |  |
| typedefCUresult | (CUDAAPI*PFN_cuMemAlloc_v3020)(CUdeviceptr_v2*dptr, |  |  |
| ,→bytesize); |  |  |  |
| typedefCUresult | (CUDAAPI*PFN_cuMemAlloc_v2000)(CUdeviceptr_v1 |  |  |
| ,→unsignedintbytesize); |  |  |  |
| CUDA 驱动符号采用基于版本的命名方案，除第一个版本外，名称中带有 `_v*` 扩展名。 |  |  |  |
| 当某个特定 CUDA 驱动 API 的签名或语义发生变化时，我们 |  |  |  |
| 会递增相应驱动符号的版本号。就 `cuMemAlloc` |  |  |  |
| 驱动 API 而言，第一个驱动符号名为 `cuMemAlloc`，下一个符号名为 `cuMemAlloc_v2`。 |  |  |  |
| 在 CUDA 2.0（2000）中引入的第一个版本的 typedef 为 `PFN_cuMemAlloc_v2000`。 |  |  |  |
| 在 CUDA 3.2（3020）中引入的下一个版本的 typedef 为 `PFN_cuMemAlloc_v3020`。 |  |  |  |
| 这些 typedef 可用于在代码中更方便地定义适当类型的函数指针： |  |  |  |
| PFN_cuMemAlloc_v3020pfn_cuMemAlloc_v2; |  |  |  |
| PFN_cuMemAlloc_v2000pfn_cuMemAlloc_v1; |  |  |  |


### 4.23.3 驱动函数检索

使用驱动入口点访问 API 以及适当的 typedef，我们可以获得任意 CUDA 驱动 API 的函数指针。


#### 4.23.3.1 使用 Driver API

Driver API 需要将 CUDA 版本作为参数传入，以获取所请求驱动符号的 ABI 兼容版本。CUDA Driver API 具有按函数区分的 ABI，以 `_v*` 扩展名表示。例如，考虑 `cuStreamBeginCapture` 的各个版本及其在 `cudaTypedefs.h` 中对应的 typedef：

```cpp
// cuda.h
CUresult CUDAAPI cuStreamBeginCapture(CUstream hStream);
CUresult CUDAAPI cuStreamBeginCapture_v2(CUstream hStream,
```

,→CUstreamCaptureMode mode);

```cpp
// cudaTypedefs.h
typedef CUresult (CUDAAPI *PFN_cuStreamBeginCapture_v10000)(CUstream hStream);
typedef CUresult (CUDAAPI *PFN_cuStreamBeginCapture_v10010)(CUstream hStream,
```

,→CUstreamCaptureMode mode); 从上述代码片段中的 typedef 可知，版本后缀 `_v10000` 和 `_v10010` 分别表示上述 API 是在 CUDA 10.0 和 CUDA 10.1 中引入的。

```cpp
#include <cudaTypedefs.h>
// 声明 cuStreamBeginCapture 的入口点
PFN_cuStreamBeginCapture_v10000 pfn_cuStreamBeginCapture_v1;
PFN_cuStreamBeginCapture_v10010 pfn_cuStreamBeginCapture_v2;
// 获取指向 cuStreamBeginCapture 驱动符号的函数指针
cuGetProcAddress("cuStreamBeginCapture", &pfn_cuStreamBeginCapture_v1, 10000,
```

,→CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);

```cpp
// 获取指向 cuStreamBeginCapture_v2 驱动符号的函数指针
cuGetProcAddress("cuStreamBeginCapture", &pfn_cuStreamBeginCapture_v2, 10010,
```

,→CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus); 参见上述代码片段，要检索驱动 API `cuStreamBeginCapture` 的 `_v1` 版本的地址，CUDA 版本参数应恰好为 10.0（10000）。类似地，检索该 API `_v2` 版本地址时的 CUDA 版本应为 10.1（10010）。为检索驱动 API 的特定版本而指定更高的 CUDA 版本，并不总是可移植的。例如，此处使用 11030 仍会返回 `_v2` 符号，但如果在 CUDA 11.3 中发布了假想的 `_v3` 版本，则在配对 CUDA 11.3 驱动时，`cuGetProcAddress` API 将开始返回较新的 `_v3` 符号。由于 `_v2` 与 `_v3` 符号的 ABI 和函数签名可能不同，使用面向 `_v2` 符号的 `_v10010` typedef 去调用 `_v3` 函数将表现出未定义行为。请注意，使用无效的 CUDA 版本请求驱动 API 将返回错误 `CUDA_ERROR_NOT_FOUND`。在上述代码示例中，传入小于 10000（CUDA 10.0）的版本将是无效的。


#### 4.23.3.2 使用 Runtime API

Runtime API `cudaGetDriverEntryPointByVersion` 使用所提供的 CUDA 版本，以与 `cuGetProcAddress` 相同的方式获取所请求驱动符号的 ABI 兼容版本。在下面的代码片段中，所需的最低 CUDA 版本为 CUDA 11.2，因为 `cuMemAllocAsync` 是在那时引入的。

```cpp
#include <cudaTypedefs.h>
int cudaVersion;
// 确保已安装 CUDA 驱动 >= 11.2，否则我们将从
```

,→cuGetProcAddress 得到错误

```cpp
status = cuDriverGetVersion(&cudaVersion);
if (cudaVersion >= 11020) {
```

```cpp
// 声明入口点
PFN_cuMemAllocAsync_v11020 pfn_cuMemAllocAsync;
// 初始化入口点
cudaGetDriverEntryPointByVersion("cuMemAllocAsync", &pfn_cuMemAllocAsync,
```

,→11020, cudaEnableDefault, &driverStatus);

```cpp
   // 调用入口点
   if(driverStatus == cudaDriverEntryPointSuccess && pfn_cuMemAllocAsync) {
       pfn_cuMemAllocAsync(...);
   }
}
```


#### 4.23.3.3 检索每线程默认流版本

某些 CUDA 驱动 API 可配置为具有默认流或每线程默认流语义。具有每线程默认流语义的驱动 API 在其名称中带有 `_ptsz` 或 `_ptds` 后缀。例如，`cuLaunchKernel` 有一个名为 `cuLaunchKernel_ptsz` 的每线程默认流变体。借助驱动入口点访问 API，用户可以请求驱动 API `cuLaunchKernel` 的每线程默认流版本，而不是默认流版本。将 CUDA 驱动 API 配置为默认流或每线程默认流语义会影响同步行为。更多详情可在此处找到。可通过以下方式之一获得驱动 API 的默认流或每线程默认流版本：

- 使用编译标志 `--default-stream per-thread` 或定义宏 `CUDA_API_PER_THREAD_DEFAULT_STREAM` 以获得每线程默认流行为。
- 分别使用标志 `CU_GET_PROC_ADDRESS_LEGACY_STREAM`/`cudaEnableLegacyStream` 或 `CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM`/`cudaEnablePerThreadDefaultStream` 强制默认流或每线程默认流行为。


#### 4.23.3.4 访问新的 CUDA 特性

始终建议安装最新的 CUDA toolkit 以访问新的 CUDA 驱动特性，但出于某种原因，如果用户不想更新或无法访问最新的 toolkit，则可以使用该 API，仅通过更新后的 CUDA 驱动来访问新的 CUDA 特性。为便于讨论，假设用户使用的是 CUDA 12.3，并希望使用在 CUDA 12.5 驱动中可用的新驱动 API `cuFoo`。下面的代码片段说明了这种用例：

```cpp
int main()
{
    // 手动定义原型，因为 CUDA 12.3 中的 cudaTypedefs.h 没有
```

,→cuFoo 的 typedef

```cpp
typedef CUresult (CUDAAPI *PFN_cuFoo_v12050)(...);
PFN_cuFoo_v12050 pfn_cuFoo = NULL;
CUdriverProcAddressQueryResult driverStatus;
int cudaVersion;
// 确保已安装 CUDA 驱动 >= 12.5，否则我们将从
```

,→cuGetProcAddress 得到错误

```cpp
CUresult status = cuDriverGetVersion(&cudaVersion);
if (cudaVersion >= 12050) {
    // 使用 cuGetProcAddress 获取 cuFoo API 的地址。将 CUDA
```

,→版本指定为

```cpp
// 12050，因为 cuFoo 是在那时引入的
CUresult status = cuGetProcAddress("cuFoo", &pfn_cuFoo, 12050, CU_GET_
```

,→PROC_ADDRESS_DEFAULT, &driverStatus);

```cpp
if (status == CUDA_SUCCESS && pfn_cuFoo) {
    pfn_cuFoo(...);
}
else {
    printf("Cannot retrieve the address to cuFoo - driverStatus = %d\n
```

,→", driverStatus);

```cpp
            assert(0);
        }
    }
    // 此处为其余代码
}
```

在下一个示例中，我们讨论如何获取在 CUDA Toolkit 次要版本中发布的 API 的新版本。请注意，在 `cuda.h` 头文件中，会将 `cuDeviceGetUuid` 提升为 `_v2` 的版本宏直到主版本边界才会完成。因此在 11.4+ 发布期间，以下示例说明了如何获取 `_v2` 版本。请注意，在这种情况下，原始（非 `_v2` 版本）typedef 看起来像：

```cpp
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid_v9020)(CUuuid *uuid, CUdevice_
```

,→v1 dev); 但 `_v2` 版本的 typedef 看起来像：

```cpp
typedef CUresult (CUDAAPI *PFN_cuDeviceGetUuid_v11040)(CUuuid *uuid, CUdevice_
```

,→v1 dev);

```cpp
#include <cudaTypedefs.h>
CUuuid uuid;
CUdevice dev;
CUresult status;
int cudaVersion;
CUdriverProcAddressQueryResult driverStatus;
status = cuDeviceGet(&dev, 0); // 获取设备 0
// 处理 status
// 确保已安装 CUDA 驱动 >= 11.4，否则我们将从
```

,→cuGetProcAddress 得到错误

```cpp
status = cuDriverGetVersion(&cudaVersion);
if (cudaVersion >= 11040) {
   PFN_cuDeviceGetUuid_v11040 pfn_cuDeviceGetUuid;
```

```cpp
status = cuGetProcAddress("cuDeviceGetUuid", &pfn_cuDeviceGetUuid, 11040,
```

,→CU_GET_PROC_ADDRESS_DEFAULT, &driverStatus);

```cpp
   if(CUDA_SUCCESS == status && pfn_cuDeviceGetUuid) {
      pfn_cuDeviceGetUuid(&uuid, dev);
   }
}
```


### 4.23.4 cuGetProcAddress 使用指南

以下是使用 `cuGetProcAddress` 时需牢记的指南。

- 将传给 `cuGetProcAddress` 的 CUDA 版本编码为与 typedef 版本匹配（不要使用诸如 `CUDA_VERSION` 这样的编译时常量，或诸如从 `cuDriverGetVersion` 返回的动态版本）
- 在调用 `cuGetProcAddress` 之前检查当前驱动版本（例如来自 `cuDriverGetVersion`）是否足够，否则预期会出现错误，或可能返回意外的符号


#### 4.23.4.1 Runtime API 使用指南

除非另有说明，CUDA runtime API `cudaGetDriverEntryPointByVersion` 将具有与驱动入口点 `cuGetProcAddress` 类似的指南，因为它允许用户请求特定的 CUDA 驱动版本。


### 4.23.5 确定 cuGetProcAddress 失败原因

`cuGetProcAddress` 有两类错误。它们是（1）API/用法错误，以及（2）无法找到所请求的驱动 API。第一类错误将通过 `CUresult` 返回值从 API 返回错误码。诸如将 `NULL` 作为 `pfn` 变量传入，或传入无效标志等情况。第二类错误编码在 `CUdriverProcAddressQueryResult *symbolStatus` 中，可用于帮助区分驱动无法找到所请求符号的潜在问题。请看以下示例：

```cpp
// cuDeviceGetExecAffinitySupport 在 CUDA 11.4 发布中引入
#include <cuda.h>
CUdriverProcAddressQueryResult driverStatus;
cudaVersion = ...;
status = cuGetProcAddress("cuDeviceGetExecAffinitySupport", &pfn, cudaVersion,
```

,→ 0, &driverStatus);

```cpp
if (CUDA_SUCCESS == status) {
    if (CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT == driverStatus) {
        printf("We can use the new feature when you upgrade cudaVersion to 11.
```

,→4, but CUDA driver is good to go!\n");

```cpp
// 表示 cudaVersion < 11.4，但运行时面对的是 CUDA 驱动 >=
```

,→11.4

```cpp
}
else if (CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND == driverStatus) {
    printf("Please update both CUDA driver and cudaVersion to at least 11.
```

,→4 to use the new feature!\n");

```cpp
// 表示驱动 < 11.4，因为字符串未找到，与
```

,→cudaVersion 是什么无关

```cpp
}
else if (CU_GET_PROC_ADDRESS_SUCCESS == driverStatus && pfn) {
    printf("You're using cudaVersion and CUDA driver >= 11.4, using new
```

,→feature!\n");

```cpp
        pfn();
    }
}
```

第一种情况返回码为 `CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT`，表示在 CUDA 驱动中搜索时找到了该符号，但它是在所提供的 `cudaVersion` 之后才添加的。在示例中，将 `cudaVersion` 指定为 11030 或更小的任意值，并在面对 CUDA 驱动 >= CUDA 11.4 时运行，将得到 `CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT` 这一结果。这是因为 `cuDeviceGetExecAffinitySupport` 是在 CUDA 11.4（11040）中添加的。第二种情况返回码为 `CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND`，表示在 CUDA 驱动中搜索时未找到该符号。这可能由若干原因造成，例如因驱动较旧而不支持该 CUDA 函数，以及仅仅是拼写错误。在后一种情况下，与上一个示例类似，如果用户将符号写成 `CUDeviceGetExecAffinitySupport`——注意字符串以大写的 `CU` 开头——`cuGetProcAddress` 将无法找到该 API，因为字符串不匹配。在前一种情况下，一个例子可能是：用户针对支持该新 API 的 CUDA 驱动开发应用程序，却将该应用程序部署到较旧的 CUDA 驱动上。沿用上一个示例，如果开发者针对 CUDA 11.4 或更高版本开发，但部署到 CUDA 11.3 驱动上，则在开发期间他们可能曾成功调用 `cuGetProcAddress`，但在部署到面对 CUDA 11.3 驱动运行的应用程序时，该调用将不再有效，并在 `driverStatus` 中返回 `CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND`。
