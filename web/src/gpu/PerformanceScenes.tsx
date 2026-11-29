import { useState } from "react";
import {
  bankConflicts,
  coalescing,
  occupancy,
  occupancyLimits,
  roofline,
  rooflineDomain,
  schedule,
} from "./models";
import { Caption, Metrics, Node, Svg, Wire } from "./scene";
import type { SceneProps } from "./scene";
export function Divergence({ params: p, step, onTopic }: SceneProps) {
  const a = p.threshold,
    b = 32 - a,
    paths = (a > 0 ? 1 : 0) + (b > 0 ? 1 : 0),
    util = 100 / paths;
  return (
    <>
      <Svg label="32 lane 分支掩码与汇合">
        <Caption>ONE WARP · x[lane] = lane · 条件：lane &lt; {a}</Caption>
        {Array.from({ length: 32 }, (_, i) => {
          const pathA = i < a;
          const live =
            step < 2 ||
            step === 4 ||
            (step === 2 && pathA) ||
            (step === 3 && !pathA);
          return (
            <Node
              key={i}
              x={42 + (i % 8) * 103}
              y={75 + Math.floor(i / 8) * 69}
              w={89}
              h={53}
              title={`T${i.toString().padStart(2, "0")}`}
              sub={`${pathA ? "A" : "B"} · ${live ? "ACTIVE" : "MASKED"}`}
              tone={live ? (pathA ? "green" : "blue") : "neutral"}
              active={live && step > 1}
              topic="warp-divergence"
              onTopic={onTopic}
              hint={`Lane ${i}: ${i} < ${a} 为 ${pathA ? "true" : "false"}，进入 ${pathA ? "A" : "B"}；当前${live ? "参与指令" : "被掩码屏蔽"}`}
            />
          );
        })}
        <Wire d="M250 354V386H320" active={step === 2} tone="green" />
        <Wire d="M660 354V386H580" active={step === 3} />
        <Node
          x={318}
          y={365}
          w={264}
          h={62}
          title={step === 4 ? "RECONVERGED" : "ACTIVE LANE MASK"}
          sub={
            step === 2
              ? `${a} 个 lane 执行 A`
              : step === 3
                ? `${b} 个 lane 执行 B`
                : "每条指令只更新参与的线程"
          }
          active={step === 4}
          topic="warp-execution-state"
          onTopic={onTopic}
        />
        <Caption x={42} y={475}>
          A:{" "}
          {Array.from({ length: 32 }, (_, i) => (i < a ? "1" : "0")).join("")} ·
          B 使用互补掩码
        </Caption>
      </Svg>
      <Metrics
        items={[
          {
            label: "路径分组",
            value: `A ${a} / B ${b}`,
            hint: "以 lane 编号为输入，阈值决定参与的分支",
          },
          {
            label: "分支指令槽",
            value: 4 * paths,
            hint: "每条非空分支固定 4 条指令；不含判断和共同代码",
          },
          {
            label: "有效 Lane 利用率",
            value: `${util.toFixed(0)}%`,
            hint: "等长分支的有效 lane-instructions / 已发射 lane-instructions，不是硬件 branch efficiency",
            tone: paths === 1 ? "green" : "orange",
          },
        ]}
      />
    </>
  );
}
export function Accesses({ id, params: p, step, onParam }: SceneProps) {
  const bank = id === "banks",
    stride = p.stride;
  const c = coalescing(
      stride,
      bank ? 4 : p.bytes === 12 ? 8 : p.bytes,
      p.offset ?? 0,
    ),
    b = bankConflicts(stride);
  const lane = p.lane ?? 0,
    selected = bank
      ? b.addresses[lane] % 32
      : Math.floor(c.addresses[lane] / 32);
  const targets = bank ? Array.from({ length: 32 }, (_, i) => i) : c.sectors;
  const index = targets.indexOf(selected);
  const sx = 64 + (lane % 16) * 51,
    sy = 91 + Math.floor(lane / 16) * 56;
  const tx = 64 + (index % 16) * 51,
    ty = 291 + Math.floor(index / 16) * 60;
  return (
    <>
      <Svg
        label={
          bank
            ? "线程到共享内存 Bank 的映射"
            : "线程到 32 字节内存 sector 的映射"
        }
      >
        <Caption>
          {bank
            ? "THREADS · 每 lane 读取一个 32-bit word"
            : "THREADS · 32 个逻辑请求"}{" "}
          · 点击线程追踪地址
        </Caption>
        {Array.from({ length: 32 }, (_, i) => (
          <Node
            key={i}
            x={42 + (i % 16) * 51}
            y={65 + Math.floor(i / 16) * 56}
            w={44}
            h={43}
            title={`${i}`}
            sub="lane"
            active={lane === i}
            tone={lane === i ? "blue" : ""}
            topic={`lane-${i}`}
            onTopic={() => onParam("lane", i)}
            hint={`lane ${i} → 字节地址 ${bank ? b.addresses[i] * 4 : c.addresses[i]} → ${bank ? "Bank" : "Sector"} ${bank ? b.addresses[i] % 32 : Math.floor(c.addresses[i] / 32)}；点击追踪`}
          />
        ))}
        {step >= 1 && (
          <Wire
            d={`M${sx} ${sy + 30}C${sx} 220 ${tx} 220 ${tx} ${ty - 22}`}
            active
            label={
              bank
                ? `word ${b.addresses[lane]} % 32 = bank ${selected}`
                : `byte ${c.addresses[lane]} / 32 → sector ${selected}`
            }
            x={185}
            y={224}
            hint="选中线程的地址映射；只突出一条连线，其他请求仍参与统计"
          />
        )}
        <Caption x={42} y={260}>
          {bank
            ? "32 BANKS · 同 Bank 的不同地址排队"
            : "32B SECTORS · 不连续地址段按编号压缩显示"}
        </Caption>
        {targets.map((target, i) => {
          const count = bank ? b.banks[target].length : 1;
          return (
            <Node
              key={target}
              x={42 + (i % 16) * 51}
              y={275 + Math.floor(i / 16) * 60}
              w={44}
              h={48}
              title={`${target}`}
              sub={bank ? `${count}字` : "32B"}
              active={target === selected && step >= 2}
              tone={bank && count > 1 ? "red" : "blue"}
              topic={`memory-${target}`}
              onTopic={() =>
                onParam(
                  "lane",
                  bank
                    ? Math.max(
                        0,
                        b.addresses.findIndex((x) => x % 32 === target),
                      )
                    : Math.max(
                        0,
                        c.addresses.findIndex(
                          (x) => Math.floor(x / 32) === target,
                        ),
                      ),
                )
              }
              hint={
                bank
                  ? `Bank ${target}：${count} 个不同 word，${count > 1 ? "必须分轮服务" : "可并行或无需访问"}；相同 word 可广播`
                  : `Sector ${target}：字节地址 ${target * 32} 至 ${target * 32 + 31}，一次 sector 覆盖 32B`
              }
            />
          );
        })}
        {bank && (
          <>
            <Caption x={42} y={432}>
              服务队列 ·{" "}
              {b.broadcast
                ? "相同 word 广播给全部 lanes"
                : b.degree > 1
                  ? `最长队列需要 ${b.degree} 轮`
                  : "不同 Bank 并行，无冲突"}
            </Caption>
            {Array.from({ length: 32 }, (_, i) => (
              <rect
                key={i}
                x={42 + i * 25.5}
                y={453}
                width={20}
                height={20}
                rx="3"
                className={
                  i < b.degree
                    ? b.degree > 1
                      ? "queue-red"
                      : "queue-green"
                    : "queue-empty"
                }
                data-hint={`服务轮次 ${i + 1}：${i < b.degree ? "模型需要" : "无需此轮"}`}
              />
            ))}
          </>
        )}
      </Svg>
      <Metrics
        items={
          bank
            ? [
                {
                  label: "Word Stride",
                  value: stride,
                  hint: "以 4 字节 word 为单位，不是字节",
                },
                {
                  label: "最长 Bank 队列",
                  value: `${b.degree} 轮`,
                  hint: "同 bank 的不同 word 数的最大值，同地址广播只计一个",
                  tone: b.degree > 1 ? "red" : "green",
                },
                {
                  label: "访问类型",
                  value: b.broadcast
                    ? "BROADCAST"
                    : b.degree === 1
                      ? "CONFLICT FREE"
                      : "CONFLICT",
                  hint: "广播、并行和冲突是不同访问模式",
                },
              ]
            : [
                {
                  label: "独立 Sector 数",
                  value: c.transactions,
                  hint: "所有元素覆盖的 32B sector 的去重数量",
                },
                {
                  label: "模型传输字节",
                  value: `${c.transactions * 32} B`,
                  hint: "独立 sector 数 × 32B，不等于实测 DRAM burst 数",
                },
                {
                  label: "传输有效率",
                  value: `${c.efficiency.toFixed(1)}%`,
                  hint: "独立有用字节 / sector 传输字节",
                  tone: c.efficiency === 100 ? "green" : "orange",
                },
              ]
        }
      />
      <div className="gpu-presets">
        {(bank ? [0, 1, 32, 33] : [1, 2, 8, 32]).map((v) => (
          <button key={v} onClick={() => onParam("stride", v)}>
            {bank && v === 0
              ? "同址广播"
              : bank && v === 33
                ? "Padding 33"
                : `Stride ${v}`}
          </button>
        ))}
      </div>
    </>
  );
}
export function Scheduling({ params: p, step, onStep }: SceneProps) {
  const s = schedule(p.warps, p.latency, p.compute),
    cycle = Math.min(step, s.cycles - 1),
    start = Math.max(0, Math.min(cycle - 10, s.cycles - 28)),
    visible = s.timeline.slice(start, start + 28);
  return (
    <>
      <Svg label="可单步执行的多 Warp 调度时间线">
        <Caption>
          SINGLE ISSUE SCHEDULER · CYCLE {cycle} / {s.cycles - 1}
        </Caption>
        {visible.map((states, j) => (
          <g
            key={j}
            onClick={() => onStep(start + j)}
            role="button"
            tabIndex={0}
            aria-label={`跳到周期 ${start + j}`}
            onKeyDown={(e) => {
              if (e.key === "Enter") onStep(start + j);
            }}
          >
            <text
              x={128 + j * 25}
              y={72}
              textAnchor="middle"
              className="chart-tick"
            >
              {start + j}
            </text>
            {states.map((state, w) => (
              <g
                key={w}
                data-hint={`Cycle ${start + j}, Warp ${w}: ${state === "issue" ? "已选中并发射" : state === "ready" ? "就绪未被选中" : state === "stall" ? "等待依赖数据" : "已完成"}`}
              >
                <rect
                  x={116 + j * 25}
                  y={85 + w * 30}
                  width="22"
                  height="23"
                  rx="3"
                  className={`warp-${state} ${start + j === cycle ? "current-cycle" : ""}`}
                />
                {state === "issue" && (
                  <text
                    x={127 + j * 25}
                    y={101 + w * 30}
                    textAnchor="middle"
                    className="timeline-symbol"
                  >
                    I
                  </text>
                )}
                {state === "stall" && (
                  <text
                    x={127 + j * 25}
                    y={101 + w * 30}
                    textAnchor="middle"
                    className="timeline-symbol"
                  >
                    ·
                  </text>
                )}
              </g>
            ))}
          </g>
        ))}
        {Array.from({ length: p.warps }, (_, i) => (
          <text
            key={i}
            x={45}
            y={101 + i * 30}
            className="chart-tick"
            data-hint={`Warp ${i}: LD 后等待 ${p.latency} 个教学周期，然后执行 ${p.compute} 条依赖 ALU 指令`}
          >
            Warp {i}
          </text>
        ))}
        <Caption x={42} y={490}>
          I 发射 · 蓝色就绪 · 橙色等待 · 斜纹完成 · 点击列跳转周期
        </Caption>
      </Svg>
      <Metrics
        items={[
          {
            label: "发射效率",
            value: `${s.efficiency.toFixed(1)}%`,
            hint: "有指令发射的周期 / 本次模型总周期",
            tone: "green",
          },
          {
            label: "当前就绪",
            value: s.timeline[cycle].filter(
              (x) => x === "ready" || x === "issue",
            ).length,
            hint: "本周期发射选择前可用的 warp 数",
          },
          {
            label: "空闲周期",
            value: s.cycles - s.issued,
            hint: "没有 eligible warp 可发射的周期总数",
            tone: "orange",
          },
        ]}
      />
    </>
  );
}
export function Occupancy({ params: p, step, onTopic }: SceneProps) {
  const limits = occupancyLimits(p);
  const o = occupancy(p.threads, p.registers, p.shared, limits);
  return (
    <>
      <Svg label="SM 占用率资源预算">
        <Caption>
          {p.device === 90
            ? "HOPPER SM90"
            : p.device === 80
              ? "AMPERE SM80"
              : "CUSTOM TEACHING CONFIG"}{" "}
          · {limits.warps} warp / SM · 理论资源预算
        </Caption>
        <text x={68} y={151} className="occupancy-number">
          {o.percent.toFixed(1)}
          <tspan className="occupancy-percent">%</tspan>
        </text>
        <text x={70} y={180} className="scene-caption">
          THEORETICAL OCCUPANCY
        </text>
        {Array.from({ length: limits.warps }, (_, i) => (
          <g
            key={i}
            data-hint={`Warp 槽位 ${i}：${i < o.warps ? "被理论驻留块占用，不代表当前就绪" : "未占用"}`}
          >
            <rect
              x={421 + (i % 8) * 48}
              y={78 + Math.floor(i / 8) * 32}
              width="40"
              height="24"
              rx="4"
              className={i < o.warps ? "queue-green" : "queue-empty"}
            />
            {i < o.warps && (
              <text
                x={441 + (i % 8) * 48}
                y={94 + Math.floor(i / 8) * 32}
                textAnchor="middle"
                className="timeline-symbol"
              >
                W
              </text>
            )}
          </g>
        ))}
        <Node
          x={66}
          y={216}
          w={270}
          h={72}
          title={`${o.blocks} BLOCKS · ${o.warps} WARPS`}
          sub={`瓶颈：${o.limiting.join(" / ")}`}
          tone={o.blocks ? "green" : "red"}
          active={step >= 3}
          topic="occupancy"
          onTopic={onTopic}
        />
        {Object.entries(o.resources).map(([label, count], i) => (
          <g
            key={label}
            data-hint={`${label}允许 ${count} 个 block；所有资源中最小值决定最终驻留块数`}
          >
            <text x={68} y={346 + i * 39} className="chart-tick">
              {label}
            </text>
            <rect
              x={190}
              y={332 + i * 39}
              width={580}
              height={20}
              rx={4}
              className="queue-empty"
            />
            <rect
              x={190}
              y={332 + i * 39}
              width={(Math.min(count, 32) / 32) * 580}
              height={20}
              rx={4}
              className={
                o.limiting.includes(label) ? "queue-orange" : "queue-blue"
              }
            />
            <text x={792} y={347 + i * 39} className="chart-tick">
              {count} 块
            </text>
          </g>
        ))}
      </Svg>
      <Metrics
        items={[
          {
            label: "每块 Warp 数",
            value: o.warpsPerBlock,
            hint: "ceil(threads/32)",
          },
          {
            label: "每块分配寄存器",
            value: o.regsPerBlock.toLocaleString(),
            hint: "按每 warp 256 个寄存器向上取整后计算",
          },
          {
            label: "每块共享内存",
            value: `${(o.sharedPerBlock / 1024).toFixed(1)} KiB`,
            hint: "按 256 字节向上取整；超单块资源上限时无法驻留",
          },
        ]}
      />
      <p className="gpu-callout">
        占用率是并发资源比例。目标是让目标管线高效工作；更大的数据复用也可能比更高
        Occupancy 更有价值。
      </p>
    </>
  );
}
export function Roofline({ params: p, step }: SceneProps) {
  const r = roofline(p.peak, p.bandwidth, p.flops, p.traffic, p.measured),
    [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const { lx, hx, ly, hy } = rooflineDomain(
    r.intensity,
    r.bound,
    r.ridge,
    p.peak,
    p.measured,
  );
  const xTicks = Array.from(
      { length: Math.floor((hx - Math.ceil(lx / 3) * 3) / 3) + 1 },
      (_, i) => Math.ceil(lx / 3) * 3 + i * 3,
    ),
    yTicks = Array.from(
      { length: Math.floor((hy - Math.ceil(ly / 3) * 3) / 3) + 1 },
      (_, i) => Math.ceil(ly / 3) * 3 + i * 3,
    );
  const tick = (n: number) => (n < 1 ? n.toPrecision(2) : n.toString());
  const xp = (n: number) =>
    90 + ((Math.log2(Math.max(n, 2 ** lx)) - lx) / (hx - lx)) * 720;
  const yp = (n: number) =>
    435 - ((Math.log2(Math.max(n, 2 ** ly)) - ly) / (hy - ly)) * 355;
  const path = Array.from({ length: 80 }, (_, i) => {
    const x = 2 ** (lx + ((hx - lx) * i) / 79);
    return `${i ? "L" : "M"}${xp(x)} ${yp(Math.min(p.peak, p.bandwidth * x))}`;
  }).join(" ");
  return (
    <>
      <Svg label="可交互的双对数 Roofline 图表">
        <Caption>ROOFLINE MODEL · 双对数坐标 · TFLOP/s 与 FLOP/B</Caption>
        {yTicks.map((i) => (
          <g key={i}>
            <path d={`M90 ${yp(2 ** i)}H810`} className="chart-grid" />
            <text
              x={75}
              y={yp(2 ** i) + 5}
              textAnchor="end"
              className="chart-tick"
            >
              {tick(2 ** i)}
            </text>
          </g>
        ))}
        {xTicks.map((i) => (
          <g key={i}>
            <path d={`M${xp(2 ** i)} 80V435`} className="chart-grid" />
            <text
              x={xp(2 ** i)}
              y={462}
              textAnchor="middle"
              className="chart-tick"
            >
              {tick(2 ** i)}
            </text>
          </g>
        ))}
        <path d="M90 80V435H810" className="chart-axis" />
        <text
          x={90}
          y={65}
          className="chart-tick"
          data-hint="纵轴为吞吐：每秒浮点操作数，以 TFLOP/s 表示；使用 log2 刻度"
        >
          PERFORMANCE · TFLOP/s
        </text>
        <text
          x={370}
          y={495}
          className="chart-tick"
          data-hint="横轴为算术强度 I=FLOPs/Bytes；每个内存字节支撑的计算量，以 FLOP/B 表示"
        >
          ARITHMETIC INTENSITY · FLOP/B
        </text>
        <path
          d={`M90 ${yp(p.peak)}H810`}
          className="roof-compute"
          data-hint={`计算屋顶 P=${p.peak} TFLOP/s，使用与 kernel 相同的数据类型和指令类别`}
        />
        <path
          d={path}
          className="roof-bound"
          data-hint={`可达上界 min(P, B×I)，当前 B=${p.bandwidth} TB/s；线下仍有开销与未充分利用因素`}
        />
        {step >= 3 && (
          <>
            <path
              d={`M${xp(r.ridge)} ${yp(p.peak)}V435`}
              className="chart-dashed"
            />
            <text
              x={xp(r.ridge) + 8}
              y={yp(p.peak) + 30}
              className="roof-label"
            >
              RIDGE {r.ridge.toFixed(1)}
            </text>
          </>
        )}
        {step >= 1 && (
          <g
            data-hint={`当前 kernel: I=${r.intensity.toFixed(2)} FLOP/B，上界 ${r.bound.toFixed(2)} TFLOP/s，${r.bottleneck === "memory" ? "访存" : "计算"}区域`}
          >
            <circle
              cx={xp(r.intensity)}
              cy={yp(r.bound)}
              r="8"
              className="kernel-dot"
            />
            <path
              d={`M${xp(r.intensity)} ${yp(r.bound)}V435`}
              className="chart-dashed"
            />
            <text
              x={Math.min(710, xp(r.intensity) + 15)}
              y={yp(r.bound) - 16}
              className="roof-label"
            >
              KERNEL UPPER BOUND
            </text>
          </g>
        )}
        {p.measured > 0 && (
          <g
            data-hint={`输入实测 ${p.measured} TFLOP/s，${r.invalidMeasurement ? "高于当前模型屋顶，请核对参数" : "低于或等于屋顶"}`}
          >
            <circle
              cx={xp(r.intensity)}
              cy={yp(p.measured)}
              r="6"
              className={
                r.invalidMeasurement ? "measured-invalid" : "measured-dot"
              }
            />
            <text
              x={Math.min(710, xp(r.intensity) + 15)}
              y={yp(p.measured) + 22}
              className="chart-tick"
            >
              MEASURED {p.measured}
            </text>
          </g>
        )}
        <rect
          x="90"
          y="80"
          width="720"
          height="355"
          fill="transparent"
          onPointerMove={(e) => {
            const svg = e.currentTarget.ownerSVGElement;
            const m = svg?.getScreenCTM();
            if (!m) return;
            const point = new DOMPoint(e.clientX, e.clientY).matrixTransform(
              m.inverse(),
            );
            setCursor({
              x: Math.max(90, Math.min(810, point.x)),
              y: Math.max(80, Math.min(435, point.y)),
            });
          }}
          onPointerLeave={() => setCursor(null)}
        />
        {cursor && (
          <g pointerEvents="none">
            <path
              d={`M${cursor.x} 80V435M90 ${cursor.y}H810`}
              className="chart-dashed"
            />
            <rect
              x={Math.min(cursor.x + 10, 548)}
              y={Math.max(84, cursor.y - 55)}
              width="260"
              height="44"
              rx="5"
              className="chart-tooltip"
            />
            <text
              x={Math.min(cursor.x + 20, 558)}
              y={Math.max(102, cursor.y - 37)}
              className="chart-tick"
            >
              I={(2 ** (lx + ((cursor.x - 90) / 720) * (hx - lx))).toFixed(2)} ·
              P={(2 ** (ly + ((435 - cursor.y) / 355) * (hy - ly))).toFixed(2)}
            </text>
            <text
              x={Math.min(cursor.x + 20, 558)}
              y={Math.max(119, cursor.y - 20)}
              className="node-sub"
            >
              {2 ** (lx + ((cursor.x - 90) / 720) * (hx - lx)) < r.ridge
                ? "左侧：优化数据复用或带宽"
                : "右侧：关注目标计算管线"}
            </text>
          </g>
        )}
      </Svg>
      <Metrics
        items={[
          {
            label: "算术强度 I",
            value: `${r.intensity.toFixed(2)} FLOP/B`,
            hint: "GFLOP/GB 的十进制前缀相消，得到 FLOP/B",
          },
          {
            label: "性能上界",
            value: `${r.bound.toFixed(1)} TFLOP/s`,
            hint: "min(计算峰值, 带宽×算术强度)",
          },
          {
            label: "理想瓶颈区域",
            value: r.bottleneck === "memory" ? "MEMORY BOUND" : "COMPUTE BOUND",
            hint: "只表示本模型的吞吐上限由哪一项决定，不是实际 profiling 结论",
            tone: "orange",
          },
        ]}
      />
      {r.invalidMeasurement && (
        <p className="gpu-callout red">
          实测点高于当前模型上界。请检查精度、FLOPs 计数、内存流量口径和单位。
        </p>
      )}
    </>
  );
}
