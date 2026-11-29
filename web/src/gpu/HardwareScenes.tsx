import { Caption, Metrics, Node, Svg, Wire } from "./scene";
import type { SceneProps } from "./scene";
export function Architecture({ params: p, step, onTopic, onStep }: SceneProps) {
  const levels = ["GPU", "GPC", "TPC", "SM", "执行管线", "存储资源"];
  const drill = (id: string, level: number) => {
    onTopic(id);
    onStep(level);
  };
  return (
    <>
      <div className="gpu-breadcrumb">
        {levels.map((s, i) => (
          <button key={s} onClick={() => onStep(i)} aria-pressed={i === step}>
            {s}
          </button>
        ))}
      </div>
      {step >= 3 ? (
        <DetailedSM arch={p.arch} step={step} onTopic={onTopic} />
      ) : (
        <Svg label="GPU GPC TPC SM 可逐层探索的架构示意">
          <Caption>
            GPU COMPUTE DIE ·{" "}
            {p.arch === 90 ? "HOPPER / SM90" : "BLACKWELL / SM100"} ·
            缩小数量的组织示意
          </Caption>
          <rect
            x="32"
            y="60"
            width="836"
            height="375"
            rx="15"
            className="chip-outline"
          />
          {[0, 1].map((g) => (
            <g key={g}>
              <Node
                x={50 + g * 410}
                y={78}
                w={390}
                h={38}
                title={`GPC ${g}`}
                tone="neutral"
                active={step === 1}
                topic="graphics-processing-cluster"
                onTopic={(id) => drill(id, 1)}
              />
              {[0, 1].map((t) => (
                <g key={t}>
                  <Node
                    x={60 + g * 410 + t * 198}
                    y={128}
                    w={182}
                    h={34}
                    title={`TPC ${g * 2 + t}`}
                    active={step === 2}
                    topic="texture-processing-cluster"
                    onTopic={(id) => drill(id, 2)}
                  />
                  {[0, 1].map((s) => (
                    <Node
                      key={s}
                      x={60 + g * 410 + t * 198}
                      y={173 + s * 99}
                      w={182}
                      h={86}
                      title={`SM ${g * 4 + t * 2 + s}`}
                      sub={
                        s === 0
                          ? "Schedulers · State · Cores"
                          : "逻辑任务在此驻留"
                      }
                      tone="green"
                      active={step === 3}
                      topic="streaming-multiprocessor"
                      onTopic={(id) => drill(id, 3)}
                    />
                  ))}
                </g>
              ))}
            </g>
          ))}
          <Node
            x={60}
            y={382}
            w={780}
            h={36}
            title="L2 CACHE · 所有 SM 共享"
            tone="blue"
            topic="memory-hierarchy"
            onTopic={onTopic}
          />
          <Wire
            d="M450 435V460"
            active={step >= 5}
            label="内存接口"
            x={462}
            y={453}
          />
          <Node
            x={240}
            y={465}
            w={420}
            h={38}
            title="HBM · GLOBAL MEMORY"
            tone="blue"
            active={step === 5}
            topic="gpu-ram"
            onTopic={onTopic}
          />
        </Svg>
      )}
      <div className="sm-detail">
        <div className="sm-detail-heading">
          <span>SM 内部放大</span>
          <small>
            {p.arch === 90
              ? "Hopper 示例：4 调度器 · 128 FP32 CUDA Cores · 4 Tensor Cores"
              : "Blackwell：包含 TMEM 的概念视图，单元数不按比例"}
          </small>
        </div>
        <div className="sm-modules">
          {[
            ["warp-scheduler", "Warp Scheduler", "派发就绪指令", "orange"],
            ["register-file", "Register File", "保存线程状态", "blue"],
            ["cuda-core", "CUDA Core", "标量算术", "green"],
            ["tensor-core", "Tensor Core", "矩阵乘加", "purple"],
            ["special-function-unit", "SFU", "特殊数学函数", "green"],
            ["load-store-unit", "LSU", "加载 / 存储", "blue"],
            ["shared-memory", "L1 / Shared", "同片资源 · 不同语义", "blue"],
            [
              p.arch === 90 ? "tensor-memory-accelerator" : "tensor-memory",
              p.arch === 90 ? "TMA" : "TMEM",
              p.arch === 90 ? "异步多维搬运" : "专用矩阵存储",
              "purple",
            ],
          ].map(([id, title, sub, tone]) => (
            <button
              key={id}
              className={`module ${tone}`}
              data-topic={id}
              onClick={() => onTopic(id)}
            >
              <b>{title}</b>
              <span>{sub}</span>
            </button>
          ))}
        </div>
      </div>
    </>
  );
}
export function Kernel({ params: p, step, onTopic }: SceneProps) {
  const total = p.blocks * p.threads,
    active = Math.min(total, p.elements),
    waves = Math.ceil(p.blocks / 4);
  return (
    <>
      <Svg label="CUDA kernel 从主机启动到线程执行结果写回">
        <Node
          x={36}
          y={30}
          w={175}
          h={64}
          title="CPU HOST"
          sub="提交 launch"
          active={step === 0}
          topic="cuda-runtime-api"
          onTopic={onTopic}
        />
        <Wire
          d="M211 62H300"
          active={step > 0}
          label="异步提交"
          x={225}
          y={46}
        />
        <Node
          x={300}
          y={30}
          w={560}
          h={64}
          title={`GRID · ${p.blocks} BLOCKS × ${p.threads} THREADS`}
          sub={`${total.toLocaleString()} 个逻辑线程 · 并非全部同时驻留`}
          active={step === 1}
          topic="thread-block-grid"
          onTopic={onTopic}
        />
        <Caption x={38} y={133}>
          BLOCK QUEUE · 调度顺序为示意，不是 CUDA 顺序保证
        </Caption>
        {Array.from({ length: p.blocks }, (_, i) => {
          const current = step >= 2 && step < 6 && i < 4;
          return (
            <Node
              key={i}
              x={38 + (i % 8) * 103}
              y={150 + Math.floor(i / 8) * 48}
              w={94}
              h={38}
              title={`B${i}`}
              tone={step === 6 ? "green" : current ? "orange" : ""}
              active={current}
              topic="thread-block"
              onTopic={onTopic}
              hint={`Block ${i}：${p.threads} 个线程、${Math.ceil(p.threads / 32)} 个 warp；${step === 6 ? "已完成" : current ? "示意第一波驻留" : "等待或尚未派发"}`}
            />
          );
        })}
        {[0, 1, 2, 3].map((i) => (
          <g key={i}>
            <Wire
              d={`M${115 + i * 211} 246V274`}
              active={step >= 2 && i < p.blocks}
            />
            <Node
              x={38 + i * 211}
              y={280}
              w={191}
              h={70}
              title={`SM ${i}`}
              sub={i < p.blocks ? `第一波：B${i}` : "无分配的 block"}
              tone="green"
              active={step >= 2 && step <= 5 && i < p.blocks}
              topic="streaming-multiprocessor"
              onTopic={onTopic}
            />
          </g>
        ))}
        <Caption x={38} y={380}>
          BLOCK 0 · WARP 0 · 每个格子是逻辑线程，不是固定核心
        </Caption>
        {Array.from({ length: 32 }, (_, i) => (
          <Node
            key={i}
            x={38 + (i % 16) * 51.5}
            y={397 + Math.floor(i / 16) * 43}
            w={43}
            h={34}
            title={`${i}`}
            tone={
              step === 4 && i >= p.elements
                ? "orange"
                : step >= 3
                  ? "green"
                  : ""
            }
            active={step === 5}
            topic="thread"
            onTopic={onTopic}
            hint={`线程 lane ${i}：i=${i}；${i < p.elements ? "i<N，可计算 a[i]+b[i]" : "越界线程被屏蔽"}`}
          />
        ))}
      </Svg>
      <Metrics
        items={[
          {
            label: "被覆盖的元素",
            value: `${active} / ${p.elements}`,
            hint: "有效线程数 = min(grid×block, N)",
          },
          {
            label: "Warps / Block",
            value: Math.ceil(p.threads / 32),
            hint: "每 32 个连续线性线程构成一个 warp",
          },
          {
            label: "示意波次",
            value: waves,
            hint: "本图每 SM 每波只放一个块，不代表真实资源占用模型",
            tone: "orange",
          },
        ]}
      />
      {total < p.elements && (
        <p className="gpu-callout red">
          Grid 覆盖不足：有 {p.elements - total} 个元素不会被处理。增大 Grid
          size。
        </p>
      )}
    </>
  );
}
export function Memory({ params: p, step, onTopic }: SceneProps) {
  const route = p.route;
  const shared = route === 3;
  const write = route === 4;
  const nodes = [
    {
      id: "registers",
      x: 36,
      y: 64,
      w: 190,
      title: "REGISTERS",
      sub: "线程私有 · 极小 · 片上",
      hit: step >= 4,
    },
    {
      id: "load-store-unit",
      x: 305,
      y: 64,
      w: 180,
      title: "LSU",
      sub: write ? "WRITE REQUEST" : "LOAD REQUEST",
      hit: step === 1,
    },
    {
      id: "shared-memory",
      x: 610,
      y: 64,
      w: 245,
      title: "SHARED MEMORY",
      sub: "块内显式共享 · 片上",
      hit: shared && step >= 2,
    },
    {
      id: "l1-data-cache",
      x: 305,
      y: 220,
      w: 180,
      title: "L1 CACHE",
      sub: "SM 私有缓存 · 片上",
      hit: !shared && step >= 2,
    },
    {
      id: "memory-hierarchy",
      x: 610,
      y: 220,
      w: 245,
      title: "L2 CACHE",
      sub: "SM 间共享缓存 · 片上",
      hit: !shared && route > 0 && step >= 2,
    },
    {
      id: "gpu-ram",
      x: 610,
      y: 382,
      w: 245,
      title: "HBM / GPU RAM",
      sub: "容量大 · 片外 DRAM",
      hit: !shared && route >= 2 && step >= 2,
    },
  ];
  return (
    <>
      <Svg label="区分全局、缓存与共享内存访问的真实语义路径">
        <Caption>MEMORY ADDRESS SPACES ≠ A SINGLE FIXED CHAIN</Caption>
        <Wire
          d={write ? "M226 100H305" : "M305 100H226"}
          active={step >= 1}
          label={write ? "WRITE" : "READ RESULT"}
          x={231}
          y={85}
        />
        <Wire
          d={write ? "M395 134V220" : "M395 220V134"}
          active={!shared && step >= 2}
        />
        <Wire
          d="M610 100H485"
          active={shared && step >= 2}
          label="Shared read · 独立片上路径"
          x={496}
          y={83}
        />
        <Wire
          d={write ? "M485 255H610" : "M610 255H485"}
          active={!shared && route > 0 && step >= 2}
        />
        <Wire
          d={write ? "M734 290V382" : "M734 382V290"}
          active={!shared && route >= 2 && step >= 3}
          label={write ? "WRITEBACK" : "HBM READ"}
          x={750}
          y={340}
        />
        {nodes.map((n) => (
          <Node
            key={n.title}
            {...n}
            h={72}
            tone="blue"
            active={n.hit}
            topic={n.id}
            onTopic={onTopic}
          />
        ))}
        <Caption x={38} y={342}>
          作用域：Thread / Block / Device
        </Caption>
        <Caption x={38} y={370}>
          容量：小且快 → 大且远
        </Caption>
        <Caption x={38} y={420}>
          {shared
            ? "当前：SHARED READ，不经过 L1/L2 查找"
            : write
              ? "当前：GLOBAL WRITE，写回策略依架构而异"
              : `当前命中层：${["L1", "L2", "HBM"][route]}`}
        </Caption>
      </Svg>
      <Metrics
        items={[
          {
            label: "访存空间",
            value: shared ? "Shared" : "Global",
            hint: "内存空间决定可见范围和访问规则",
          },
          {
            label: "服务位置",
            value: shared
              ? "ON CHIP"
              : route === 0
                ? "L1"
                : route === 1
                  ? "L2"
                  : write
                    ? "WRITEBACK"
                    : "HBM",
            hint: "缓存命中或未命中决定 global 读在哪里得到数据",
          },
          {
            label: "消费者状态",
            value: step >= 4 ? "READY" : "WAITING",
            hint: "依赖加载结果的指令必须等到操作数就绪",
            tone: step >= 4 ? "green" : "orange",
          },
        ]}
      />
    </>
  );
}

function DetailedSM({
  arch,
  step,
  onTopic,
}: {
  arch: number;
  step: number;
  onTopic: (id: string) => void;
}) {
  return (
    <Svg label="局部放大的 SM 内部调度、计算与存储结构">
      <Caption>
        SM · LOCAL EXPLORER ·{" "}
        {arch === 90
          ? "HOPPER SM90（计数示例）"
          : "BLACKWELL（仅关系示意，不按比例）"}
      </Caption>
      <rect
        x="32"
        y="62"
        width="836"
        height="442"
        rx="14"
        className="chip-outline"
      />
      {[0, 1, 2, 3].map((i) => (
        <g key={i}>
          <Node
            x={50 + i * 204}
            y={82}
            w={188}
            h={52}
            title={`SCHEDULER ${i}`}
            sub="选择 eligible warp"
            tone="orange"
            active={step === 3}
            topic="warp-scheduler"
            onTopic={onTopic}
          />
          <Wire d={`M${144 + i * 204} 134V156`} active={step >= 3} />
          <Node
            x={50 + i * 204}
            y={160}
            w={188}
            h={48}
            title="REGISTER FILE"
            sub="线程状态 · 物理寄存器"
            tone="blue"
            active={step === 5}
            topic="register-file"
            onTopic={onTopic}
          />
          <Node
            x={50 + i * 204}
            y={227}
            w={188}
            h={55}
            title="CUDA CORES"
            sub={arch === 90 ? "32 个 FP32 单元 / 分区" : "标量算术管线"}
            tone="green"
            active={step === 4}
            topic="cuda-core"
            onTopic={onTopic}
          />
          <Node
            x={50 + i * 204}
            y={296}
            w={188}
            h={55}
            title="TENSOR CORE"
            sub="逻辑矩阵乘加"
            tone="purple"
            active={step === 4}
            topic="tensor-core"
            onTopic={onTopic}
          />
          <Node
            x={50 + i * 204}
            y={365}
            w={89}
            h={42}
            title="LSU"
            tone="blue"
            topic="load-store-unit"
            onTopic={onTopic}
          />
          <Node
            x={149 + i * 204}
            y={365}
            w={89}
            h={42}
            title="SFU"
            tone="green"
            topic="special-function-unit"
            onTopic={onTopic}
          />
        </g>
      ))}
      <Node
        x={50}
        y={433}
        w={580}
        h={49}
        title="L1 CACHE / SHARED MEMORY"
        sub="共享部分物理资源，不同逻辑管理方式"
        tone="blue"
        active={step === 5}
        topic="l1-data-cache"
        onTopic={onTopic}
      />
      <Node
        x={649}
        y={433}
        w={202}
        h={49}
        title={arch === 90 ? "TMA" : "TMEM"}
        sub={arch === 90 ? "异步数据搬运" : "专用 Tensor 存储"}
        tone="purple"
        active={step === 5}
        topic={arch === 90 ? "tensor-memory-accelerator" : "tensor-memory"}
        onTopic={onTopic}
      />
    </Svg>
  );
}
