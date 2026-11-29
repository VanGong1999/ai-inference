export type Parameter = {
  key: string;
  label: string;
  min: number;
  max: number;
  step?: number;
  value: number;
  unit?: string;
  options?: { value: number; label: string }[];
  when?: [string, number];
};
export type Stage = { title: string; text: string; line: number };
export type Experiment = {
  id: string;
  title: string;
  english: string;
  subtitle: string;
  topic: string;
  assumption: string;
  parameters: Parameter[];
  stages: Stage[];
  code: string[];
  source: string;
};
const best =
  "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html";
const guide =
  "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html";
const stage = (title: string, text: string, line: number): Stage => ({
  title,
  text,
  line,
});
const p = (
  key: string,
  label: string,
  min: number,
  max: number,
  value: number,
  unit = "",
  step = 1,
): Parameter => ({ key, label, min, max, value, unit, step });
export const experiments: Experiment[] = [
  {
    id: "architecture",
    title: "架构探索",
    english: "Inside the GPU",
    subtitle: "从整个芯片，走进一个 SM",
    topic: "streaming-multiprocessor",
    assumption:
      "结构关系示意：只画 2 个 GPC、每组 2 个 TPC、每组 2 个 SM，不代表完整芯片配置。Hopper/Blackwell 标签区分特性；单元间位置与连线不是晶体管级布局。",
    parameters: [
      {
        ...p("arch", "架构", 90, 100, 90),
        options: [
          { value: 90, label: "Hopper · SM90" },
          { value: 100, label: "Blackwell · SM100" },
        ],
      },
    ],
    stages: [
      stage(
        "GPU：并行工作的整座工厂",
        "设备包含计算阵列、缓存及连接设备内存的接口。先分清负责计算的 SM 和存放大数据的 HBM。",
        0,
      ),
      stage(
        "GPC：组织更大的协作范围",
        "GPC 包含多个 TPC。Hopper 引入的线程块簇可在同一 GPC 范围内协作；图中数量只是示意。",
        1,
      ),
      stage(
        "TPC：相邻的 SM",
        "本文语境中一个 TPC 包含一对 SM。Blackwell 部分矩阵指令允许 CTA 对协作，旧架构不能据此类推。",
        2,
      ),
      stage(
        "SM：状态、调度和执行",
        "一个线程块在一个 SM 上驻留。寄存器与共享内存保存状态，warp 调度器选择就绪工作。",
        3,
      ),
      stage(
        "执行管线：各有所长",
        "CUDA Core 处理标量算术，Tensor Core 处理矩阵乘加，SFU 处理特定数学操作，LSU 处理加载与存储。",
        4,
      ),
      stage(
        "存储：把数据放在合适距离",
        "寄存器服务线程局部状态；shared memory 服务块内复用；L1 是缓存。TMEM 是 Blackwell 的专门资源，TMA 则是异步搬运器。",
        5,
      ),
    ],
    code: [
      "GPU: compute + cache + memory interfaces",
      "  GPC: groups of TPCs",
      "    TPC: neighboring SMs",
      "      SM: scheduling + state + pipelines",
      "        CUDA | Tensor | SFU | LSU",
      "        Registers | L1 / Shared | TMA",
    ],
    source: "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html",
  },
  {
    id: "kernel",
    title: "Kernel 执行",
    english: "From launch to result",
    subtitle: "一个函数，成百上千份执行实例",
    topic: "kernel",
    assumption:
      "一维向量加法、4 个示意 SM，每 SM 每波次只画一个 block；blocks 的具体分配顺序是可复现教学策略，不是 CUDA 的顺序保证。",
    parameters: [
      p("blocks", "Grid size", 1, 16, 8, "blocks"),
      p("threads", "Block size", 32, 512, 128, "threads", 32),
      p("elements", "向量长度 N", 32, 8192, 1024, "elements", 32),
    ],
    stages: [
      stage(
        "Host 发起启动",
        "主机在流中提交 grid 和 block 配置。API 通常异步返回，设备结果尚未完成。",
        0,
      ),
      stage(
        "Grid 描述全部工作",
        "grid 内所有 blocks 描述整个任务，块编号只决定逻辑索引，不保证实际调度顺序。",
        1,
      ),
      stage(
        "Blocks 驻留到 SM",
        "整个 block 放在一个 SM，资源不足时其他 blocks 等待后续波次。",
        2,
      ),
      stage(
        "形成 Warp 并计算索引",
        "线程按线性编号每 32 个组成一个 warp。i = blockIdx.x * blockDim.x + threadIdx.x。",
        3,
      ),
      stage(
        "边界检查并读取",
        "只有 i < N 的线程参与读写。若 grid 覆盖不足，部分输出完全没有对应线程。",
        4,
      ),
      stage(
        "算术执行",
        "各活跃线程执行同一条加法，对自己的 a[i] 和 b[i] 计算。",
        5,
      ),
      stage(
        "写回与完成",
        "结果写入全局内存。主机需要正确的流同步或依赖，才能安全读取最终结果。",
        6,
      ),
    ],
    code: [
      "add<<<grid, block, 0, stream>>>(a,b,c,N);",
      "// grid = all thread blocks",
      "// each block resides on one SM",
      "int i = blockIdx.x * blockDim.x + threadIdx.x;",
      "if (i < N) { float x=a[i], y=b[i];",
      "  float z = x + y;",
      "  c[i] = z; } // synchronize before host use",
    ],
    source: guide,
  },
  {
    id: "divergence",
    title: "Warp 分歧",
    english: "One instruction, different paths",
    subtitle: "32 个线程如何通过两个分支",
    topic: "warp-divergence",
    assumption:
      "单 warp、两条等长分支的掩码教学模型，每分支 4 条指令。忽略谓词化与独立线程调度的实现细节；有效 lane 比例不是 profiler 的 branch efficiency。",
    parameters: [p("threshold", "分支阈值", 0, 32, 16, "lanes")],
    stages: [
      stage(
        "所有线程到达判断",
        "输入设为 x[lane] = lane。修改阈值，就会改变哪些 lane 进入 A 或 B。",
        0,
      ),
      stage(
        "计算分支掩码",
        "A 的条件是 lane < threshold，其余进入 B。统一分支只有一条非空路径。",
        1,
      ),
      stage(
        "执行路径 A",
        "只激活 A 的 lane；B 的 lane 保留状态，不参与当前指令。",
        2,
      ),
      stage(
        "执行路径 B",
        "只激活 B 的 lane；A 的 lane 在此路径被屏蔽。阈值为 0 或 32 时不需要执行空路径。",
        3,
      ),
      stage(
        "共同代码汇合",
        "所有参与线程继续共同代码。对照有效 lane 数与简化指令数，理解吞吐浪费。",
        4,
      ),
    ],
    code: [
      "float x = lane;",
      "bool predicate = x < threshold;",
      "if (predicate) { /* path A: 4 instructions */ }",
      "else           { /* path B: 4 instructions */ }",
      "// reconverge at shared continuation",
    ],
    source: best,
  },
  {
    id: "memory",
    title: "内存层级",
    english: "Follow a memory request",
    subtitle: "缓存命中、未命中与显式共享",
    topic: "memory-hierarchy",
    assumption:
      "路径示意而非固定线性链。global 读可经 L1/L2；shared 读走片上独立路径。延迟仅用相对层级表示，不伪造周期。",
    parameters: [
      {
        ...p("route", "访问场景", 0, 4, 2),
        options: [
          { value: 0, label: "Global read · L1 hit" },
          { value: 1, label: "Global read · L2 hit" },
          { value: 2, label: "Global read · HBM" },
          { value: 3, label: "Shared read · on-chip" },
          { value: 4, label: "Global write · writeback" },
        ],
      },
    ],
    stages: [
      stage(
        "发出加载或存储指令",
        "线程给出地址和内存空间。不同空间具有不同的可见范围和访问路径。",
        0,
      ),
      stage(
        "LSU 接收请求",
        "LSU 将操作派送给相应内存路径；寄存器保存指令的源与结果。",
        1,
      ),
      stage(
        "确定数据来源",
        "global 读根据缓存策略和命中状态由 L1、L2 或 HBM 服务；shared 访问直接使用片上共享存储。",
        2,
      ),
      stage(
        "数据传输",
        "蓝色表示读取，带 WRITE 标签的路径表示写入。shared 访问不需要绕行 HBM。",
        3,
      ),
      stage(
        "结果可用或写入有序完成",
        "读依赖满足后消费者可执行。写入的可见性仍遵循 CUDA 内存模型，不能把缓存箭头当作同步保证。",
        4,
      ),
    ],
    code: [
      "// distinguish memory address spaces",
      "float x = global[i]; // or: shared[lane]",
      "// cache lookup, if applicable",
      "// data returned to register / store sent",
      "consume(x); // honor synchronization rules",
    ],
    source: best,
  },
  {
    id: "coalescing",
    title: "合并访存",
    english: "32 threads, how many sectors?",
    subtitle: "把线程地址，变成真实的搬运预算",
    topic: "memory-coalescing",
    assumption:
      "CC 6.0+ warp 访问的 32B sector 覆盖模型。读操作、32 个 lanes；4/8/16 字节元素，忽略缓存、ECC、重放及最终 DRAM burst 合并。",
    parameters: [
      p("stride", "Stride", 1, 32, 1, "elements"),
      {
        ...p("bytes", "元素大小", 4, 16, 4, "B"),
        options: [
          { value: 4, label: "4B · float / int" },
          { value: 8, label: "8B · double / int64" },
          { value: 16, label: "16B · vector" },
        ],
      },
      p("offset", "首地址偏移", 0, 124, 0, "B", 4),
    ],
    stages: [
      stage(
        "32 个逻辑请求",
        "每个线程读取一个元素；线程号不等于地址，地址由 stride、大小和偏移计算。",
        0,
      ),
      stage(
        "计算字节地址",
        "address[lane] = offset + lane × stride × elementBytes。相邻线程未必访问相邻地址。",
        1,
      ),
      stage(
        "映射到 Sector",
        "把每个元素覆盖的字节映射到 floor(address/32)，同一 sector 内的请求合并。",
        2,
      ),
      stage(
        "统计实际覆盖",
        "独立 sector 数乘 32B 得到本模型的传输字节；跨 sector 的元素必须覆盖两侧。",
        3,
      ),
      stage(
        "比较有效数据比例",
        "有用的独立字节 / sector 字节 = 传输有效率。提高 stride 或改变对齐，观察多搬了多少数据。",
        4,
      ),
    ],
    code: [
      "int lane = threadIdx.x % 32;",
      "addr = offset + lane * stride * elementBytes;",
      "sector = byteAddress / 32;",
      "transactions = unique(coveredSectors).size;",
      "efficiency = usefulUniqueBytes / (32*transactions);",
    ],
    source: best,
  },
  {
    id: "banks",
    title: "Bank Conflict",
    english: "Parallel windows, serialized queues",
    subtitle: "从 32 路冲突，到一列 Padding",
    topic: "bank-conflict",
    assumption:
      "32 banks、每 bank 4B；单 warp、每 lane 一次标量 32-bit 读取。同地址广播不重复排队；不模拟向量和 64-bit 请求拆分。",
    parameters: [p("stride", "Word stride", 0, 64, 32, "words")],
    stages: [
      stage(
        "线程发起共享内存读取",
        "每个 lane 访问 data[lane × stride]。stride 为 0 时所有线程访问同一个 word。",
        0,
      ),
      stage(
        "计算 Bank 编号",
        "bank = wordAddress mod 32。地址相差 32 个 word 就会落在同一个 bank。",
        1,
      ),
      stage(
        "合并同地址广播",
        "同一个 bank 内完全相同的地址只需一次服务，不应算成 32 路冲突。",
        2,
      ),
      stage(
        "不同地址分轮服务",
        "同 bank 的不同 word 需要串行服务。最长 bank 队列决定简化服务轮次。",
        3,
      ),
      stage(
        "Padding 改变映射",
        "对比 stride 32 与 33：增加一列让相邻行的列元素落到不同 bank。",
        4,
      ),
    ],
    code: [
      "float x = tile[lane * stride];",
      "int bank = (byteAddress / 4) % 32;",
      "// same word: broadcast once",
      "// distinct words in one bank: serialize",
      "__shared__ float padded[32][33];",
    ],
    source: best,
  },
  {
    id: "scheduling",
    title: "Warp 调度",
    english: "Hide latency with useful work",
    subtitle: "等待并不可怕，没有就绪工作才可怕",
    topic: "latency-hiding",
    assumption:
      "一个单发射调度器、轮询选择；每 warp 先 LD，再执行依赖数据的若干 ALU 指令。等待周期为用户参数，非 HBM 实测延迟；真实 SM 有多个调度器和管线。",
    parameters: [
      p("warps", "驻留 Warp", 1, 12, 4, "warps"),
      p("latency", "加载等待", 1, 32, 12, "cycles"),
      p("compute", "后续 ALU 指令", 1, 8, 3, "instructions"),
    ],
    stages: [
      stage(
        "建立驻留状态",
        "所有 warp 的寄存器上下文驻留。调度器只需选择任务，不需要搬运保存/恢复上下文。",
        0,
      ),
      stage(
        "发射加载",
        "被选中的 warp 发出 LD 后等待数据；该 warp 的后续依赖指令暂不能发射。",
        1,
      ),
      stage(
        "选择另一个就绪 Warp",
        "若仍有 eligible warp，调度器继续发射其他工作，隐藏一部分等待。",
        2,
      ),
      stage(
        "检查空闲周期",
        "当所有尚未完成的 warp 都在等待时，调度器只能空闲。增加并发可能填补这些空档。",
        3,
      ),
      stage(
        "发射 ALU 指令 / 完成对比",
        "加载结果就绪后才能发射依赖它的 ALU 指令。时间线逐周期展示真实模型状态。总等待延迟没有消失，但有用工作占比可以提高。",
        4,
      ),
    ],
    code: [
      "// warp contexts are already resident",
      "LD R1, [address]; // dependency becomes pending",
      "// issue another eligible warp",
      "// idle only when no eligible warp exists",
      "ADD R2, R1, 1; // consume loaded value",
    ],
    source: best,
  },
  {
    id: "occupancy",
    title: "Occupancy",
    english: "Find the limiting resource",
    subtitle: "Warp、寄存器与共享内存的资源预算",
    topic: "occupancy",
    assumption:
      "预设：Hopper SM90 为 64 warp/SM、32 blocks/SM、65536 个 32-bit 寄存器、228KiB shared/SM、227KiB/block；A100 SM80 对应 164KiB shared/SM、163KiB/block，其余上限相同。自定义配置是虚构资源预算实验，不是实际 GPU 型号。寄存器按每 warp 256 个取整，shared 按 256B 取整。忽略部分 SM 子分区、保留 shared 与 cluster 限制，实际用 CUDA occupancy API 验证。",
    parameters: [
      {
        ...p("device", "SM 配置", 0, 90, 90),
        options: [
          { value: 90, label: "H100 · Hopper SM90" },
          { value: 80, label: "A100 · Ampere SM80" },
          { value: 0, label: "自定义教学资源" },
        ],
      },
      {
        ...p("smWarps", "Warp 上限 / SM", 16, 64, 64, "warps", 16),
        when: ["device", 0],
      },
      {
        ...p("smBlocks", "Block 上限 / SM", 4, 32, 32, "blocks", 4),
        when: ["device", 0],
      },
      {
        ...p(
          "smRegisters",
          "寄存器上限 / SM",
          32768,
          131072,
          65536,
          "registers",
          16384,
        ),
        when: ["device", 0],
      },
      {
        ...p("smShared", "Shared 上限 / SM", 16, 256, 228, "KiB", 4),
        when: ["device", 0],
      },
      p("threads", "Threads / Block", 32, 1024, 256, "threads", 32),
      p("registers", "Registers / Thread", 8, 248, 32, "registers", 8),
      p("shared", "Shared / Block", 0, 228, 32, "KiB", 4),
    ],
    stages: [
      stage(
        "计算 Warp 需求",
        "每块所需 warp 数是 ceil(threads/32)。不足一个 warp 的线程仍占一个 warp 槽位。",
        0,
      ),
      stage(
        "预算寄存器",
        "每 warp 寄存器需求按分配粒度取整，再乘每块 warp 数；不能只比较原始变量数量。",
        1,
      ),
      stage(
        "预算共享内存",
        "每个 block 预留其 shared memory，较大的 tile 会挤压可同时驻留的块数。",
        2,
      ),
      stage(
        "取最紧约束",
        "分别计算 warp、block、register 和 shared 允许的块数，取最小值。任一资源容不下时不能驻留。",
        3,
      ),
      stage(
        "理论占用率",
        "activeWarps / maxWarps 得到理论估算；更高不保证更快，仍需足够的数据复用和实际吞吐。",
        4,
      ),
    ],
    code: [
      "warpsPerBlock = ceil(threads / 32);",
      "registersPerBlock = roundedRegisters * warpsPerBlock;",
      "sharedPerBlock = roundUp(sharedBytes, 256);",
      "blocks = min(warpLimit, blockLimit, regLimit, smemLimit);",
      "occupancy = blocks * warpsPerBlock / maxWarpsPerSM;",
    ],
    source: "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html",
  },
  {
    id: "roofline",
    title: "Roofline",
    english: "Two ceilings, one bottleneck",
    subtitle: "每个字节做多少计算，决定你撞上哪面屋顶",
    topic: "roofline-model",
    assumption:
      "用户可调的理想吞吐模型，默认参数为教学数值，非某 GPU 标称规格。FLOPs 单位 GFLOP、流量 GB，峰值 TFLOP/s、带宽 TB/s（十进制）。忽略启动、依赖和同步开销；实测点可选。",
    parameters: [
      p("peak", "计算峰值", 10, 2000, 1000, "TFLOP/s", 10),
      p("bandwidth", "内存带宽", 0.5, 10, 3, "TB/s", 0.5),
      p("flops", "运算量", 1, 4096, 256, "GFLOP"),
      p("traffic", "内存流量", 1, 128, 4, "GB"),
      p("measured", "可选实测性能", 0, 2000, 0, "TFLOP/s", 10),
    ],
    stages: [
      stage(
        "分别计算时间下界",
        "计算至少需 F/P，搬运至少需 Q/B；如果可重叠，理想时间仍至少是两者最大值。",
        0,
      ),
      stage(
        "得到算术强度",
        "I=F/Q，表示每个搬运字节支撑多少 FLOPs。当前用相同十进制前缀，因此 GFLOP/GB 数值直接得到 FLOP/B。",
        1,
      ),
      stage(
        "构建两个屋顶",
        "水平线是 P，带宽约束是 B×I。双对数坐标中后者仍是斜直线。",
        2,
      ),
      stage("定位脊点", "I*=P/B。左侧理想上限由带宽决定，右侧由计算决定。", 3),
      stage(
        "放置当前 Kernel",
        "上界 min(P,B×I) 不保证可达。若输入实测值高于屋顶，要先核实精度、流量口径及单位。",
        4,
      ),
    ],
    code: [
      "t >= max(FLOPs / Peak, Bytes / Bandwidth);",
      "I = FLOPs / Bytes;",
      "P_bound = min(Peak, Bandwidth * I);",
      "ridge = Peak / Bandwidth;",
      "// compare a measurement using the same units",
    ],
    source: best,
  },
  {
    id: "tensor",
    title: "矩阵乘加",
    english: "A tile of work, shared",
    subtitle: "选中一个输出元素，追踪它的每一项累加",
    topic: "tensor-core",
    assumption:
      "4×4 矩阵的逻辑乘加示意，按 k tile 分组，演示数据复用；不是具体 MMA 指令形状或 Tensor Core 内部电路。初始累加器为 0，每项乘加计 2 FLOPs。",
    parameters: [
      p("tile", "K tile 宽度", 1, 4, 2, "elements"),
      p("row", "输出行", 0, 3, 1),
      p("col", "输出列", 0, 3, 2),
    ],
    stages: [
      stage(
        "定义输入与输出",
        "A 的一行与 B 的一列共同决定 C 的一个元素。点击输出格子可选择要追踪的坐标。",
        0,
      ),
      stage(
        "准备数据 Tile",
        "分块把一批输入搬到近处；块内其他输出也可以复用这些输入。",
        1,
      ),
      stage(
        "k=0：第一项乘加",
        "C[row,col] 从 0 开始，加上 A[row,0]×B[0,col]。一次乘加按两次 FLOPs 计算。",
        2,
      ),
      stage(
        "k=1：继续累加",
        "不把部分和反复写回 HBM，而是保留在累加器中继续计算。",
        3,
      ),
      stage(
        "k=2：下一组输入",
        "当前输出的部分和继续保留。实际硬件与库使用特定矩阵片段、精度和同步约束。",
        4,
      ),
      stage(
        "k=3：完成点积",
        "四个 k 项累加后得到选中输出的最终值。真实矩阵指令会协作处理多个输出。",
        5,
      ),
      stage(
        "写回最终结果",
        "逻辑 SIMT 路径用标量循环表达，Tensor Core 路径用矩阵指令表达；两者数学目标相同，但指令组织不同。",
        6,
      ),
    ],
    code: [
      "C = zeros((4,4));",
      "// stage / reuse a tile of A and B",
      "C[r,c] += A[r,0] * B[0,c];",
      "C[r,c] += A[r,1] * B[1,c];",
      "C[r,c] += A[r,2] * B[2,c];",
      "C[r,c] += A[r,3] * B[3,c];",
      "// matrix instruction: D = A @ B + C",
    ],
    source: "https://docs.nvidia.com/cuda/parallel-thread-execution/",
  },
  {
    id: "compilation",
    title: "CUDA 编译",
    english: "Source, virtual ISA, machine code",
    subtitle: "区分离线编译与运行时 JIT",
    topic: "nvcc",
    assumption:
      "展示常见 nvcc/驱动路径。实际选项可生成不同 fatbin 组合；驱动有合适 cubin 时可直接加载，否则可在兼容条件满足时从 PTX JIT。",
    parameters: [
      {
        ...p("jit", "执行路径", 0, 1, 0),
        options: [
          { value: 0, label: "离线 ptxas · cubin" },
          { value: 1, label: "运行时 PTX JIT" },
        ],
      },
    ],
    stages: [
      stage(
        "一份源码，两种执行位置",
        "nvcc 驱动工具链拆分主机与设备代码。主机编译器处理 CPU 部分。",
        0,
      ),
      stage(
        "生成 PTX",
        "设备前端生成虚拟指令集表示。PTX 声明所需目标能力，尚不是目标 GPU 的最终机器码。",
        1,
      ),
      stage(
        "离线或运行时编译",
        "离线路径由 ptxas 生成 cubin；PTX 后备路径由驱动在加载时 JIT。NVRTC 是另一种生成 PTX 的前端。",
        2,
      ),
      stage(
        "Fat Binary 与加载",
        "程序可包含多个 cubin 和 PTX，驱动按设备与兼容条件选择可用代码对象。",
        3,
      ),
      stage(
        "执行实际机器指令",
        "SASS 是机器指令的人类可读表示。用 cuobjdump/nvdisasm 核实最终指令及资源。",
        4,
      ),
    ],
    code: [
      "nvcc kernel.cu -gencode arch=compute_90,code=sm_90",
      "// PTX: fma.rn.f32 %f1, %f2, %f3, %f4;",
      "// ptxas offline OR driver JIT -> cubin",
      "// fatbin: target cubins + optional PTX fallback",
      "// SASS example: FFMA R0, R1, R2, R3;",
    ],
    source: "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html",
  },
  {
    id: "graphs",
    title: "CUDA Graphs",
    english: "Submit once, replay the work",
    subtitle: "在同一时间轴上比较 CPU 提交与 GPU 执行",
    topic: "cuda-graph",
    assumption:
      "单流、串行依赖 kernels；主机提交和 GPU 执行可以重叠。每 kernel 固定时长；graph replay 只算一次提交，不含首次捕获、实例化或节点内额外开销，非性能承诺。",
    parameters: [
      p("kernels", "Kernel 数量", 2, 12, 6),
      p("launch", "CPU 提交耗时", 1, 20, 8, "μs"),
      p("compute", "每 Kernel 执行", 1, 30, 3, "μs"),
    ],
    stages: [
      stage(
        "描述相同的依赖工作",
        "两种方式运行完全相同的 kernels，保持同一流中的顺序。改进目标是提交间隙，而非改变算术。",
        0,
      ),
      stage(
        "传统逐次提交",
        "CPU 为每个 kernel 花费 launch 时间，GPU 收到后开始执行；两者可重叠。",
        1,
      ),
      stage(
        "一次捕获并实例化",
        "建立图节点和依赖，然后实例化可重放图。首次创建成本在此比较中明确排除。",
        2,
      ),
      stage(
        "一次 Graph 提交",
        "CPU 只提交整个 executable graph 一次，GPU 随依赖推进后续工作。",
        3,
      ),
      stage(
        "对比关键路径",
        "若 kernel 很长，传统提交可能完全被计算掩盖；若很短，Graphs 更可能减少 GPU 空档。",
        4,
      ),
    ],
    code: [
      "// kernels have the same serial dependencies",
      "for (...) kernel<<<grid,block,0,stream>>>();",
      "cudaStreamBeginCapture(stream); /* capture + instantiate */",
      "cudaGraphLaunch(graphExec, stream);",
      "// time the critical path, accounting for CPU/GPU overlap",
    ],
    source: guide,
  },
  {
    id: "host",
    title: "软件栈",
    english: "The host-to-device journey",
    subtitle: "应用、运行时、驱动与分析工具",
    topic: "cuda-software-platform",
    assumption:
      "常见应用调用链的教学视图，并非每个框架都逐层经过 Runtime；Driver API 可直接使用。管理和 profiling 为旁路，不是每条算术指令的必经路径。",
    parameters: [],
    stages: [
      stage(
        "应用描述计算",
        "PyTorch 或 CUDA C++ 应用选择操作，库可能选出匹配形状、布局和精度的 kernel。",
        0,
      ),
      stage(
        "库与编程工具",
        "cuBLAS/cuDNN 提供现成运算；CUTLASS/CuTe 帮助构建 kernel。它们职责不同。",
        1,
      ),
      stage(
        "Runtime API",
        "libcudart 提供更高层分配、流与启动服务，也可以绕过它直接使用 Driver API。",
        2,
      ),
      stage(
        "Driver API",
        "libcuda 提供上下文、模块加载和显式启动能力，协同内核驱动与设备交互。",
        3,
      ),
      stage(
        "GPU 执行与旁路观测",
        "设备执行已加载的机器代码；CUPTI 支持时序关联，NVML 则监控功率、温度等设备状态。",
        4,
      ),
    ],
    code: [
      "application: PyTorch / CUDA C++",
      "libraries: cuBLAS / cuDNN / CUTLASS",
      "runtime: libcudart · cudaMalloc / kernel launch",
      "driver: libcuda · cuMemAlloc / cuLaunchKernel",
      "device execution | CUPTI tracing | NVML monitoring",
    ],
    source: guide,
  },
];
export const experimentById = Object.fromEntries(
  experiments.map((e) => [e.id, e]),
);
export const defaults = (experiment: Experiment) =>
  Object.fromEntries(experiment.parameters.map((p) => [p.key, p.value]));
