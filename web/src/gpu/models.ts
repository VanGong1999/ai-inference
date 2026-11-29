/** Deterministic teaching models; assumptions are exposed in the interface. */
function positive(value: number, name: string) {
  if (!Number.isFinite(value) || value <= 0)
    throw new RangeError(`${name} must be positive`);
}
export function coalescing(stride: number, bytes = 4, offset = 0) {
  if (
    !Number.isInteger(stride) ||
    stride < 0 ||
    ![4, 8, 16].includes(bytes) ||
    offset < 0 ||
    !Number.isInteger(offset)
  )
    throw new RangeError("Invalid memory access");
  const sectors = new Set<number>();
  const addresses = Array.from(
    { length: 32 },
    (_, lane) => offset + lane * stride * bytes,
  );
  for (const addr of addresses)
    for (let b = 0; b < bytes; b++) sectors.add(Math.floor((addr + b) / 32));
  const uniqueBytes = new Set(
    addresses.flatMap((a) => Array.from({ length: bytes }, (_, i) => a + i)),
  ).size;
  return {
    addresses,
    sectors: [...sectors].sort((a, b) => a - b),
    transactions: sectors.size,
    efficiency: (uniqueBytes / (sectors.size * 32)) * 100,
  };
}
export function bankConflicts(stride: number) {
  if (!Number.isInteger(stride) || stride < 0)
    throw new RangeError("Invalid stride");
  const addresses = Array.from({ length: 32 }, (_, lane) => lane * stride);
  const banks = Array.from({ length: 32 }, () => new Set<number>());
  addresses.forEach((word) => banks[word % 32].add(word));
  return {
    addresses,
    banks: banks.map((x) => [...x]),
    degree: Math.max(...banks.map((x) => x.size)),
    broadcast: stride === 0,
  };
}
export type SmLimits = {
  warps: number;
  blocks: number;
  registers: number;
  sharedKiB: number;
  maxBlockKiB: number;
};
export const HOPPER: SmLimits = {
  warps: 64,
  blocks: 32,
  registers: 65536,
  sharedKiB: 228,
  maxBlockKiB: 227,
};
export const AMPERE: SmLimits = { ...HOPPER, sharedKiB: 164, maxBlockKiB: 163 };
export function occupancyLimits(params: Record<string, number>): SmLimits {
  if (params.device === 80) return AMPERE;
  if (params.device !== 0) return HOPPER;
  return {
    warps: params.smWarps,
    blocks: params.smBlocks,
    registers: params.smRegisters,
    sharedKiB: params.smShared,
    maxBlockKiB: params.smShared,
  };
}
export function occupancy(
  threads: number,
  registers: number,
  sharedKiB: number,
  limits = HOPPER,
) {
  if (
    !Number.isInteger(threads) ||
    threads < 1 ||
    threads > 1024 ||
    !Number.isInteger(registers) ||
    registers < 1 ||
    registers > 255 ||
    sharedKiB < 0
  )
    throw new RangeError("Invalid resource configuration");
  const warpsPerBlock = Math.ceil(threads / 32);
  const regsPerBlock = Math.ceil((registers * 32) / 256) * 256 * warpsPerBlock;
  const sharedPerBlock = Math.ceil((sharedKiB * 1024) / 256) * 256;
  const resources = {
    "Warp 槽位": Math.floor(limits.warps / warpsPerBlock),
    "Block 上限": limits.blocks,
    寄存器: Math.floor(limits.registers / regsPerBlock),
    共享内存:
      sharedKiB > limits.maxBlockKiB
        ? 0
        : sharedPerBlock
          ? Math.floor((limits.sharedKiB * 1024) / sharedPerBlock)
          : limits.blocks,
  };
  const blocks = Math.max(0, Math.min(...Object.values(resources)));
  const warps = blocks * warpsPerBlock;
  return {
    blocks,
    warps,
    percent: (warps / limits.warps) * 100,
    warpsPerBlock,
    regsPerBlock,
    sharedPerBlock,
    resources,
    limiting: Object.entries(resources)
      .filter(([, v]) => v === blocks)
      .map(([k]) => k),
  };
}
export function roofline(
  peak: number,
  bandwidth: number,
  flops: number,
  bytes: number,
  measured = 0,
) {
  positive(peak, "peak");
  positive(bandwidth, "bandwidth");
  positive(flops, "flops");
  positive(bytes, "bytes");
  const intensity = flops / bytes,
    bound = Math.min(peak, bandwidth * intensity);
  return {
    intensity,
    bound,
    ridge: peak / bandwidth,
    bottleneck: bandwidth * intensity < peak ? "memory" : "compute",
    invalidMeasurement: measured > bound,
    computeMs: flops / peak,
    memoryMs: bytes / bandwidth,
  };
}
export function rooflineDomain(
  intensity: number,
  bound: number,
  ridge: number,
  peak: number,
  measured = 0,
) {
  return {
    lx: Math.min(-3, Math.floor(Math.log2(Math.min(intensity, ridge))) - 1),
    hx: Math.max(13, Math.ceil(Math.log2(Math.max(intensity, ridge))) + 1),
    ly: Math.min(
      -3,
      Math.floor(Math.log2(Math.min(bound, measured > 0 ? measured : bound))) -
        1,
    ),
    hy: Math.max(12, Math.ceil(Math.log2(Math.max(peak, measured))) + 1),
  };
}
export type ScheduleEvent = { warp: number; operation: "load" | "alu" } | null;
export function schedulerFrameForCode(
  events: ScheduleEvent[],
  line: number,
): number | null {
  if (line === 0) return 0;
  const index = events.findIndex((e) =>
    line === 1
      ? e?.operation === "load"
      : line === 2
        ? !!e && e.warp > 0
        : line === 3
          ? e === null
          : e?.operation === "alu",
  );
  return index < 0 ? null : index;
}
export type WarpState = "ready" | "stall" | "issue" | "done";
export function schedule(warps: number, latency: number, computations: number) {
  if (
    !Number.isInteger(warps) ||
    warps < 1 ||
    warps > 64 ||
    latency < 1 ||
    computations < 1
  )
    throw new RangeError("Invalid scheduler configuration");
  const progress = Array(warps).fill(0),
    readyAt = Array(warps).fill(0);
  const timeline: WarpState[][] = [];
  const events: ScheduleEvent[] = [];
  let cursor = 0,
    issued = 0;
  while (
    progress.some((x) => x < computations + 1) &&
    timeline.length < 16384
  ) {
    const cycle = timeline.length;
    let event: ScheduleEvent = null;
    const states: WarpState[] = progress.map((p, i) =>
      p >= computations + 1 ? "done" : readyAt[i] > cycle ? "stall" : "ready",
    );
    for (let j = 0; j < warps; j++) {
      const w = (cursor + j) % warps;
      if (states[w] !== "ready") continue;
      event = { warp: w, operation: progress[w] === 0 ? "load" : "alu" };
      states[w] = "issue";
      readyAt[w] = cycle + (progress[w] === 0 ? latency : 1);
      progress[w]++;
      cursor = (w + 1) % warps;
      issued++;
      break;
    }
    timeline.push(states);
    events.push(event);
  }
  return {
    timeline,
    events,
    cycles: timeline.length,
    issued,
    efficiency: (issued / timeline.length) * 100,
  };
}
export function graphTimes(kernels: number, launch: number, compute: number) {
  positive(kernels, "kernels");
  positive(launch, "launch");
  positive(compute, "compute");
  let end = 0;
  for (let i = 0; i < kernels; i++)
    end = Math.max(end, (i + 1) * launch) + compute;
  return {
    traditional: end,
    graph: launch + kernels * compute,
    hostTraditional: kernels * launch,
    hostGraph: launch,
  };
}
export function matrixProduct(a: number[][], b: number[][]) {
  if (!a.length || !b.length || a[0].length !== b.length)
    throw new RangeError("Matrix shape mismatch");
  return a.map((row) =>
    b[0].map((_, j) => row.reduce((sum, v, k) => sum + v * b[k][j], 0)),
  );
}
