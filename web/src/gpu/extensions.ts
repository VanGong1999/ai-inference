export const extensions = [
  {
    id: "gemm-gemv",
    title: "GEMM 与 GEMV",
    english: "Reuse weights across tokens",
    experiment: "roofline",
    intuition:
      "矩阵向量乘法常为每个权重只做少量工作；矩阵矩阵乘法让同一权重服务多个 token，提高每字节的数据复用。",
    mechanism:
      "对 Y=XW，若 X 为 M×K，W 为 K×N，逻辑运算量约 2MKN FLOPs。忽略缓存与写回细节，输入输出流量下界约 s(MK+KN+MN) 字节；M 增大通常提高权重复用。实际流量依分块和缓存而异。",
    pitfall:
      "小矩阵、精度、布局、并行通信和启动开销都可能改变实际瓶颈，不能只按 batch 大小下结论。",
    practice:
      "在 Roofline 中增加 FLOPs 并比较对应流量增长，再用 cuBLAS 与实际 profiler 核实。",
    formula: "I \\approx \\frac{2MKN}{s(MK+KN+MN)}",
    source:
      "https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html",
    local: "roofline-to-vllm.html",
  },
  {
    id: "fusion",
    title: "GPU 算子融合",
    english: "Keep intermediates near compute",
    experiment: "memory",
    intuition:
      "两个相邻操作若反复把中间结果送回远处仓库，就浪费搬运；合并后可以在近处继续加工。",
    mechanism:
      "融合可减少中间结果的 HBM 写回和重新读取，也可能减少启动次数。中间值可以保留在寄存器或 shared memory，具体取决于实现。",
    pitfall:
      "更大的融合 kernel 可能增加寄存器压力、降低并发，或限制库中原有高效算法的选择。",
    practice: "同时比较端到端时间、内存流量与寄存器/共享内存需求。",
    source:
      "https://docs.nvidia.com/deeplearning/cudnn/frontend/latest/developer/overview.html",
    local: "flashattention-1-2.html",
  },
  {
    id: "flashattention",
    title: "FlashAttention",
    english: "Exact attention with less HBM traffic",
    experiment: "tensor",
    intuition:
      "不把整个注意力分数矩阵写进显存，而是分块计算并在线更新归一化状态，减少远程搬运。",
    mechanism:
      "算法把 Q、K、V 分块，维护每行的最大值、归一化和及输出累加器，用在线 softmax 保持数学语义；更近期实现还使用异步搬运和矩阵流水线。",
    pitfall:
      "它不意味着注意力的所有计算复杂度都变为线性，也不是简单的低精度近似注意力。",
    practice:
      "将 attention 分数写回流量与 tile 复用联系起来，并检查不同序列长度下的资源限制。",
    source: "https://arxiv.org/abs/2205.14135",
    local: "flashattention-1-2.html",
  },
  {
    id: "kv-cache",
    title: "KV Cache 与 PagedAttention",
    english: "Reuse history, manage fragmented memory",
    experiment: "memory",
    intuition:
      "生成下一个 token 时不必重新计算全部历史 K/V，但这些缓存要占显存、被读取，还需要管理变长请求的碎片。",
    mechanism:
      "KV Cache 保存各层历史键和值。逻辑容量约 2×层数×token数×KV头数×头维度×元素字节数。PagedAttention 用逻辑到物理块映射管理非连续存储，改善分配与共享。",
    pitfall:
      "分页改善管理和碎片，不自动减少所有注意力计算与历史读取；还需区分 MHA、GQA 和 MQA 的 KV 头数。",
    practice:
      "先算每 token KV 字节，再乘总活跃 token 数，结合批处理分析读取带宽。",
    formula: "Q_{KV}=2LTH_{KV}ds",
    source: "https://arxiv.org/abs/2309.06180",
    local: "radix-and-semantic-caching.html",
  },
  {
    id: "prefill-decode",
    title: "Prefill 与 Decode",
    english: "Different reuse, different constraints",
    experiment: "roofline",
    intuition:
      "Prefill 一次处理许多已知 token；Decode 常每个请求只新增一个 token，两阶段对权重的复用机会不同。",
    mechanism:
      "较大的 prefill 常形成高强度 GEMM；低 batch decode 常接近 GEMV，同时需要读取增长的 KV。实际阶段瓶颈随 batch、上下文、模型和精度改变。",
    pitfall:
      "Prefill 必定计算受限、Decode 必定带宽受限都过于绝对；长上下文 attention 与启动开销可能改变结论。",
    practice:
      "分别测量首 token 时间、token 间延迟和吞吐，不用一个平均利用率代替阶段分析。",
    source:
      "https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html",
    local: "production-inference-systems.html",
  },
  {
    id: "batching",
    title: "Continuous Batching 与 vLLM",
    english: "Schedule work at iteration boundaries",
    experiment: "kernel",
    intuition:
      "一批请求中有人提前完成时，立即把空位交给新请求，比等待整批结束更能利用设备。",
    mechanism:
      "服务引擎在迭代边界维护活跃请求、token 预算和 KV 资源，调度 prefill 与 decode 工作；Paged KV 管理为可变请求集合提供存储支持。",
    pitfall:
      "批越大并不总越好：排队、KV 容量与长 prefill 对 decode 延迟的干扰需要一起管理。",
    practice: "同时观察请求吞吐、排队时间和 TPOT，并检查每迭代 token budget。",
    source: "https://docs.vllm.ai/en/latest/design/arch_overview.html",
    local: "million-request-llm-system-design.html",
  },
  {
    id: "tensor-parallel",
    title: "Tensor Parallelism",
    english: "Split operations, pay for communication",
    experiment: "roofline",
    intuition:
      "一个矩阵或模型层可以分给多块 GPU 一起计算，但分开的结果往往需要交换和归约。",
    mechanism:
      "常见张量并行按行或列切分线性层，需要 all-reduce、all-gather 或 reduce-scatter 等通信。通信量、拓扑和可重叠程度决定扩展效率。",
    pitfall:
      "GPU 数量加倍不保证延迟减半；小 batch 时通信和启动开销可能占主导。",
    practice: "对比单卡计算下界与互联通信下界，再查看实际 collective 时间线。",
    source: "https://arxiv.org/abs/1909.08053",
    local: "production-inference-systems.html",
  },
  {
    id: "pipeline-parallel",
    title: "Pipeline Parallelism",
    english: "Stages, microbatches and bubbles",
    experiment: "graphs",
    intuition:
      "把模型不同层放到不同设备上，就像流水线的不同工位；没有足够在途工作时，工位会空闲。",
    mechanism:
      "微批次或多个请求交错经过各 stage，跨 stage 搬运激活。阶段耗时不均衡和不足的并发产生 bubble。",
    pitfall:
      "流水线并行不自动降低单个请求穿过全部层的计算时间，调度目标与训练/推理场景有关。",
    practice: "为各 stage 标出计算和通信时间，再用时间线查找空隙与慢工位。",
    source: "https://arxiv.org/abs/1811.06965",
    local: "production-inference-systems.html",
  },
  {
    id: "quantization",
    title: "FP16 · BF16 · FP8 · INT8",
    english: "Precision, traffic and supported instructions",
    experiment: "tensor",
    intuition:
      "用更少字节表示权重能减少存储与搬运，但范围、精度和硬件支持决定结果是否值得。",
    mechanism:
      "FP16 与 BF16 同为 16-bit，但指数和尾数分配不同；FP8 有不同格式。INT8 常用缩放因子表示实数。矩阵输入和累加精度可以不同。",
    pitfall:
      "位数减半不保证速度翻倍；反量化成本、异常值、缩放粒度、形状和目标架构都会影响收益。",
    practice: "同时测量数值误差、任务质量、实际内存流量和匹配指令路径。",
    source:
      "https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/fp8_primer.html",
    local: "quantization-visual-walkthrough/index.html",
  },
  {
    id: "triton",
    title: "Triton Kernel",
    english: "Describe tiles, compile GPU work",
    experiment: "coalescing",
    intuition:
      "用一个程序实例处理一块张量，可以把线程映射的一部分工作交给编译器。",
    mechanism:
      "Triton 的 block program 用索引向量表达 load、计算和 store，mask 保护边界；编译器决定更底层的线程和指令组织。",
    pitfall:
      "高层代码仍需考虑布局、连续性、tile 大小与资源限制；Python 前端并不在设备上逐行解释执行。",
    practice: "从向量加法教程开始，检查相邻索引的地址关系以及尾部 mask。",
    source:
      "https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html",
    local: "roofline-to-vllm.html",
  },
  {
    id: "profiling",
    title: "GPU Profiling 与瓶颈分析",
    english: "Measure the critical path",
    experiment: "scheduling",
    intuition:
      "先找到真正花时间的位置，再决定优化计算、访存或主机提交，避免优化并不限制速度的一环。",
    mechanism:
      "Nsight Systems 看系统关键路径与 CPU/GPU 关联；Nsight Compute 深入 kernel 的访存、调度与执行管线。容量分析与带宽分析要分别做。",
    pitfall:
      "GPU-Util、SM utilization、occupancy 和 pipe utilization 不是同一指标，采集本身也可能改变时序。",
    practice: "建立可复现输入与预热，先做基线，再一次改变一个因素并重复测量。",
    source: "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html",
    local: "roofline-to-vllm.html",
  },
];
