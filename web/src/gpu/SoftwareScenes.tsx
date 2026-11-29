import { graphTimes, matrixProduct } from "./models";
import { Caption, Metrics, Node, Svg, Wire } from "./scene";
import type { SceneProps } from "./scene";
export function Tensor({ params: p, step, onParam }: SceneProps) {
  const a = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 4 }, (_, k) => ((r + k) % 4) + 1),
    ),
    b = Array.from({ length: 4 }, (_, r) =>
      Array.from({ length: 4 }, (_, c) => ((r * 2 + c) % 5) + 1),
    );
  const c = matrixProduct(a, b),
    terms = Math.min(4, Math.max(0, step - 1)),
    r = p.row,
    col = p.col,
    k = Math.min(3, Math.max(0, step - 2));
  const sum = a[r].slice(0, terms).reduce((s, v, i) => s + v * b[i][col], 0);
  return (
    <>
      <Svg label="矩阵乘加输出元素及分块累加追踪">
        <Caption>
          LOGICAL MMA · C[{r},{col}] = Σ A[{r},k] × B[k,{col}]
        </Caption>
        {[a, b, c].map((matrix, mi) => (
          <g key={mi}>
            <text x={80 + mi * 285} y={89} className="matrix-label">
              {["A · INPUT", "B · INPUT", "C · ACCUMULATOR"][mi]}
            </text>
            {matrix.map((row, ri) =>
              row.map((value, ci) => {
                const selected =
                  mi === 0
                    ? ri === r
                    : mi === 1
                      ? ci === col
                      : ri === r && ci === col;
                const item =
                  mi === 2 && ri === r && ci === col
                    ? sum
                    : mi === 2 && step < 6
                      ? 0
                      : value;
                const current =
                  mi === 0
                    ? ri === r && ci === k
                    : mi === 1
                      ? ri === k && ci === col
                      : ri === r && ci === col;
                return (
                  <Node
                    key={`${ri}-${ci}`}
                    x={50 + mi * 285 + ci * 51}
                    y={115 + ri * 51}
                    w={44}
                    h={44}
                    title={`${item}`}
                    tone={mi === 2 ? "purple" : selected ? "blue" : "neutral"}
                    active={current && step >= 2}
                    topic={`matrix-${mi}-${ri}-${ci}`}
                    onTopic={() => {
                      if (mi === 2) {
                        onParam("row", ri);
                        onParam("col", ci);
                      }
                    }}
                    hint={`${["A", "B", "C"][mi]}[${ri},${ci}]=${item}。${mi === 2 ? "点击选择此输出，追踪对应的行和列" : "高亮行/列参与选中输出的点积"}`}
                  />
                );
              }),
            )}
          </g>
        ))}
        <text x={266} y={226} className="matrix-operator">
          ×
        </text>
        <text x={552} y={226} className="matrix-operator">
          =
        </text>
        <Node
          x={50}
          y={364}
          w={800}
          h={67}
          title={`${a[r].map((v, i) => `${v}×${b[i][col]}`).join(" + ")} = ${c[r][col]}`}
          sub={`已累加 ${terms} / 4 项 · 当前部分和 ${sum} · K tile 宽度 ${p.tile}`}
          tone="purple"
          active={step >= 2}
        />
        <Caption x={50} y={469}>
          K TILE 分组：
          {Array.from(
            { length: Math.ceil(4 / p.tile) },
            (_, i) => `[${i * p.tile}..${Math.min(3, (i + 1) * p.tile - 1)}]`,
          ).join(" ")}{" "}
          · 点击 C 元素选择输出
        </Caption>
      </Svg>
      <Metrics
        items={[
          {
            label: "完整逻辑运算量",
            value: "128 FLOPs",
            hint: "4×4×4 次乘加，每次乘加 2 FLOPs",
          },
          {
            label: "当前累加器",
            value: sum,
            hint: `C[${r},${col}] 的 ${terms} 项部分和`,
            tone: "purple",
          },
          {
            label: "K 分组次数",
            value: Math.ceil(4 / p.tile),
            hint: "ceil(4 / tileWidth)，末尾不足一组时只使用有效元素",
          },
        ]}
      />
      <p className="gpu-callout">
        数据复用的关键：A 的一行可以参与多列输出，B
        的一列可以参与多行输出；把部分和留在近处，减少往返 HBM。
      </p>
    </>
  );
}
export function Compilation({ params: p, step, onTopic }: SceneProps) {
  const n = (
    x: number,
    y: number,
    title: string,
    sub: string,
    topic: string,
    s: number,
  ) => (
    <Node
      x={x}
      y={y}
      w={210}
      h={70}
      title={title}
      sub={sub}
      active={step === s}
      tone={topic === "streaming-assembler" ? "green" : "blue"}
      topic={topic}
      onTopic={onTopic}
    />
  );
  return (
    <>
      <Svg label="CUDA 源码到 PTX 和目标机器代码的离线或 JIT 编译路径">
        <Caption>COMPILE TIME / LOAD TIME / EXECUTION TIME</Caption>
        {n(48, 86, "CUDA C++ · .cu", "Host + Device 源码", "cuda-c", 0)}
        <Wire
          d="M258 120H348"
          active={step >= 1}
          label="设备前端"
          x={270}
          y={103}
        />
        {n(
          350,
          86,
          "PTX · VIRTUAL ISA",
          "fma.rn.f32 ...",
          "parallel-thread-execution",
          1,
        )}
        <Wire
          d="M560 120H650"
          active={step >= 2}
          label={p.jit ? "Driver JIT" : "ptxas"}
          x={573}
          y={103}
        />
        {n(
          650,
          86,
          "CUBIN · MACHINE CODE",
          "面向具体 SM 的二进制",
          "streaming-assembler",
          2,
        )}
        <Wire
          d="M154 156V236"
          active={step === 0}
          label="主机编译器"
          x={165}
          y={202}
        />
        {n(48, 240, "HOST OBJECT", "CPU 代码与启动逻辑", "nvcc", 0)}
        <Wire d="M258 275H348" active={step >= 3} />
        <Node
          x={350}
          y={240}
          w={210}
          h={72}
          title="FAT BINARY"
          sub={p.jit ? "PTX 后备 + 主机程序" : "目标 cubin + 主机程序"}
          active={step === 3}
          topic="nvcc"
          onTopic={onTopic}
        />
        <Wire
          d={p.jit ? "M455 156V240" : "M755 156V200H455V240"}
          active={step >= 3}
          label={p.jit ? "PTX 可延迟至加载时编译" : "离线编译产物"}
          x={566}
          y={209}
        />
        <Wire
          d="M560 275H650"
          active={step >= 4}
          label="驱动加载"
          x={573}
          y={258}
        />
        {n(
          650,
          240,
          "GPU EXECUTION",
          "执行实际机器指令",
          "streaming-assembler",
          4,
        )}
        <Node
          x={350}
          y={396}
          w={510}
          h={64}
          title={
            p.jit
              ? "LOAD TIME：PTX → JIT → CUBIN"
              : "BUILD TIME：PTX → PTXAS → CUBIN"
          }
          sub={
            p.jit
              ? "兼容的 PTX 和驱动是前提；JIT 不是免费成本"
              : "SASS 是目标机器指令的人类可读反汇编"
          }
          tone="orange"
          active={step === 2}
        />
      </Svg>
      <Metrics
        items={[
          {
            label: "PTX",
            value: "VIRTUAL",
            hint: "中间表示和虚拟指令集，通常需要进一步编译",
          },
          {
            label: "SASS / cubin",
            value: "TARGET SPECIFIC",
            hint: "SASS 为具体 SM 机器指令的可读表示，cubin 存储二进制代码",
          },
          {
            label: "当前路径",
            value: p.jit ? "DRIVER JIT" : "OFFLINE PTXAS",
            hint: "切换参数观察编译发生在构建还是加载阶段",
            tone: "orange",
          },
        ]}
      />
    </>
  );
}
export function Graphs({ params: p, step }: SceneProps) {
  const result = graphTimes(p.kernels, p.launch, p.compute),
    sx = 120,
    scale = 710 / result.traditional,
    progress = (step / 4) * result.traditional;
  let end = 0;
  const events = Array.from({ length: p.kernels }, (_, i) => {
    const start = Math.max(end, (i + 1) * p.launch);
    end = start + p.compute;
    return { start, end };
  });
  const bar = (
    x: number,
    y: number,
    w: number,
    label: string,
    tone: string,
    hint: string,
  ) => (
    <g data-hint={hint}>
      <rect
        x={sx + x * scale}
        y={y}
        width={Math.max(2, w * scale)}
        height="28"
        rx="3"
        className={`time-${tone}`}
        opacity={x <= progress ? 1 : 0.3}
      />
      <text
        x={sx + (x + w / 2) * scale}
        y={y + 19}
        textAnchor="middle"
        className="timeline-symbol"
      >
        {label}
      </text>
    </g>
  );
  return (
    <>
      <Svg label="传统与 CUDA Graphs 提交、设备执行时间线以及串行 DAG">
        <Caption>SAME WORK · SERIAL DEPENDENCIES · CPU / GPU OVERLAP</Caption>
        <text x={42} y={94} className="chart-tick">
          传统 CPU
        </text>
        <text x={42} y={144} className="chart-tick">
          传统 GPU
        </text>
        {events.map((ev, i) => (
          <g key={i}>
            {bar(
              i * p.launch,
              75,
              p.launch,
              `L${i}`,
              "blue",
              `CPU 提交 kernel ${i}：${i * p.launch}..${(i + 1) * p.launch} μs`,
            )}
            {bar(
              ev.start,
              125,
              p.compute,
              `K${i}`,
              "green",
              `GPU kernel ${i}：${ev.start}..${ev.end} μs，等待提交和前序执行完成`,
            )}
          </g>
        ))}
        <text x={42} y={224} className="chart-tick">
          Graph CPU
        </text>
        <text x={42} y={274} className="chart-tick">
          Graph GPU
        </text>
        {bar(
          0,
          205,
          p.launch,
          "GRAPH",
          "blue",
          `一次提交 ${p.launch} μs，不包含首次图构建`,
        )}
        {events.map((_, i) => (
          <g key={i}>
            {bar(
              p.launch + i * p.compute,
              255,
              p.compute,
              `K${i}`,
              "purple",
              `Graph kernel ${i}：依赖前序 kernel，计算时长不变`,
            )}
          </g>
        ))}
        <path d={`M${sx + progress * scale} 62V302`} className="time-cursor" />
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <text
            key={t}
            x={sx + t * 710}
            y={325}
            textAnchor="middle"
            className="chart-tick"
          >
            {(result.traditional * t).toFixed(1)} μs
          </text>
        ))}
        <Caption x={42} y={371}>
          DEPENDENCY GRAPH · 每条边表示必须等待前序节点
        </Caption>
        {Array.from({ length: p.kernels }, (_, i) => (
          <g key={i}>
            {i > 0 && (
              <Wire
                d={
                  i % 6 === 0
                    ? `M${96 + 5 * 133} 414V444H96V453`
                    : `M${96 + ((i - 1) % 6) * 133 + 40} ${414 + Math.floor(i / 6) * 65}H${96 + (i % 6) * 133 - 40}`
                }
                active={step >= 2}
                hint={`K${i - 1} 必须完成后 K${i} 才能执行：串行数据依赖`}
              />
            )}
            <Node
              x={56 + (i % 6) * 133}
              y={393 + Math.floor(i / 6) * 65}
              w={80}
              h={42}
              title={`K${i}`}
              tone="purple"
              active={step === 3}
            />
          </g>
        ))}
      </Svg>
      <Metrics
        items={[
          {
            label: "传统关键路径",
            value: `${result.traditional} μs`,
            hint: "GPU 开始时间=max(上个 kernel 结束, 当前 CPU 提交结束)",
          },
          {
            label: "Graph 稳态路径",
            value: `${result.graph} μs`,
            hint: "一次提交 + 全部串行 kernels；排除首次构建成本",
            tone: "purple",
          },
          {
            label: "模型加速比",
            value: `${(result.traditional / result.graph).toFixed(2)}×`,
            hint: "只是本参数和假设下的时间比；长 kernel 可掩盖提交开销",
          },
        ]}
      />
    </>
  );
}
export function Host({ step, onTopic }: SceneProps) {
  const nodes = [
    ["cuda-c", "APP / FRAMEWORK", "PyTorch · CUDA C++"],
    ["cublas", "KERNEL LIBRARIES", "cuBLAS · cuDNN · CUTLASS"],
    ["cuda-runtime-api", "CUDA RUNTIME", "libcudart · cudaMalloc"],
    ["cuda-driver-api", "CUDA DRIVER API", "libcuda · cuLaunchKernel"],
    ["nvidia-gpu-drivers", "DEVICE EXECUTION", "内核驱动协作 · GPU 执行"],
  ];
  return (
    <>
      <Svg label="从主机应用到 GPU 执行的软件栈和旁路分析工具">
        <Caption>
          SOFTWARE STACK · BUILD TOOLS / RUNTIME / OBSERVABILITY
        </Caption>
        {nodes.map(([topic, title, sub], i) => (
          <g key={topic}>
            {i > 0 && (
              <Wire
                d={`M300 ${59 + (i - 1) * 86 + 60}V${59 + i * 86}`}
                active={step >= i}
              />
            )}
            <Node
              x={82}
              y={59 + i * 86}
              w={440}
              h={60}
              title={title}
              sub={sub}
              active={step === i}
              tone={i === 4 ? "green" : "blue"}
              topic={topic}
              onTopic={onTopic}
            />
          </g>
        ))}
        <Node
          x={625}
          y={80}
          w={220}
          h={70}
          title="NVCC / NVRTC"
          sub="源码到设备代码"
          tone="orange"
          topic="nvcc"
          onTopic={onTopic}
        />
        <Node
          x={625}
          y={220}
          w={220}
          h={70}
          title="CUPTI / NSIGHT"
          sub="关联 CPU / GPU 时间线"
          tone="orange"
          topic="cupti"
          onTopic={onTopic}
        />
        <Node
          x={625}
          y={360}
          w={220}
          h={70}
          title="NVML / NVIDIA-SMI"
          sub="温度 · 功率 · 设备状态"
          tone="orange"
          topic="nvml"
          onTopic={onTopic}
        />
        <Wire
          d="M625 255H550V347H522"
          active={step === 4}
          tone="orange"
          hint="CUPTI 观测执行活动，为 profiler 提供时序等数据；不是普通指令执行的必经调用链"
        />
      </Svg>
      <p className="gpu-callout">
        应用也可以直接使用 Driver API。NVML 管理状态、CUPTI
        采集执行活动，二者不能替代彼此，也不代表 kernel 内部吞吐率。
      </p>
    </>
  );
}
