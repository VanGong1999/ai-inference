import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(here, "../../docs/gpu-glossary");
const lessons = JSON.parse(
  fs.readFileSync(path.resolve(here, "../src/gpu/lessons.json"), "utf8"),
);
const groups = [
  ["device-hardware", "设备硬件", "硬件构成"],
  ["device-software", "设备软件", "编程与执行"],
  ["host-software", "主机软件", "工具与软件栈"],
  ["perf", "性能优化", "瓶颈与吞吐"],
  ["about", "关于与来源", "原始项目"],
].map(([id, title, subtitle]) => ({ id, title, subtitle }));
const assignments = {
  architecture: [
    "core",
    "cuda-core",
    "cuda-device-architecture",
    "graphics-processing-cluster",
    "streaming-multiprocessor",
    "streaming-multiprocessor-architecture",
    "texture-processing-cluster",
    "special-function-unit",
    "device-hardware",
  ],
  kernel: [
    "thread",
    "thread-block",
    "thread-block-grid",
    "thread-hierarchy",
    "cooperative-thread-array",
    "kernel",
    "cuda-programming-model",
    "device-software",
  ],
  divergence: ["warp-divergence", "branch-efficiency"],
  memory: [
    "memory-hierarchy",
    "registers",
    "register-file",
    "shared-memory",
    "global-memory",
    "gpu-ram",
    "l1-data-cache",
    "load-store-unit",
    "tensor-memory-accelerator",
  ],
  coalescing: ["memory-coalescing"],
  banks: ["bank-conflict"],
  scheduling: [
    "warp",
    "warp-execution-state",
    "warp-scheduler",
    "latency-hiding",
    "littles-law",
    "scoreboard-stall",
    "issue-efficiency",
    "active-cycle",
    "pipe-utilization",
    "streaming-multiprocessor-utilization",
  ],
  occupancy: ["occupancy", "register-pressure"],
  roofline: [
    "roofline-model",
    "arithmetic-intensity",
    "arithmetic-bandwidth",
    "memory-bandwidth",
    "compute-bound",
    "memory-bound",
    "peak-rate",
    "performance-bottleneck",
    "perf",
  ],
  tensor: [
    "tensor-core",
    "tensor-memory",
    "warpgroup",
    "cuda-tile-programming-model",
    "cutile-basic",
    "cublas",
    "cudnn",
    "cutlass",
    "cute",
    "cute-dsl",
  ],
  compilation: [
    "nvcc",
    "nvrtc",
    "parallel-thread-execution",
    "streaming-assembler",
    "compute-capability",
    "cuda-binary-utilities",
  ],
  graphs: ["cuda-graph", "overhead"],
  host: [
    "cuda-c",
    "cuda-driver-api",
    "cuda-runtime-api",
    "cuda-software-platform",
    "nvidia-gpu-drivers",
    "nvidia-ko",
    "libcuda",
    "libcudart",
    "cupti",
    "nsight-systems",
    "nvml",
    "libnvml",
    "nvidia-smi",
    "host-software",
  ],
};
function walk(dir) {
  return fs
    .readdirSync(dir, { withFileTypes: true })
    .flatMap((e) =>
      e.isDirectory() && e.name !== "assets"
        ? walk(path.join(dir, e.name))
        : e.isFile() && e.name.endsWith(".md")
          ? [path.join(dir, e.name)]
          : [],
    );
}
const files = walk(root).sort();
const ids = new Set(files.map((p) => path.basename(p, ".md")));
const documents = files.map((file) => {
  const markdown = fs.readFileSync(file, "utf8"),
    id = path.basename(file, ".md"),
    rel = path.relative(root, file).replaceAll(path.sep, "/");
  const title = (markdown.match(/^title:\s*(.+)$/m)?.[1] ?? id)
    .replace(/^['"]|['"]$/g, "")
    .replace(/^什么(?:是|叫做)/, "")
    .replace(/[？?]$/, "");
  const group = rel.includes("/")
    ? rel.split("/")[0]
    : groups.some((g) => g.id === id)
      ? id
      : "about";
  const related = [
    ...new Set(
      [...markdown.matchAll(/\/gpu-glossary\/([\w/-]+)(?:#[\w-]+)?/g)]
        .map((m) => m[1].split("/").at(-1))
        .filter((x) => ids.has(x) && x !== id),
    ),
  ];
  const links = [
    ...new Set(
      [...markdown.matchAll(/https?:\/\/[^\s)<>"]+/g)].map((m) => m[0]),
    ),
  ];
  const headings = [...markdown.matchAll(/^#{1,6}\s+(.+)$/gm)].map((m) => m[1]);
  const images = [
    ...new Set(
      [...markdown.matchAll(/themed-image:\/\/([^\s)]+)/g)].map((m) => m[1]),
    ),
  ];
  const experiment =
    Object.entries(assignments).find(([, slugs]) => slugs.includes(id))?.[0] ??
    "architecture";
  const lesson = lessons[id] ?? {
    english:
      id === "readme"
        ? "GPU Glossary"
        : id === "contributors"
          ? "Contributors"
          : (groups.find((g) => g.id === group)?.subtitle ?? title),
    intuition:
      id === "contributors"
        ? "知识来自作者、设计者与技术审阅者的长期协作。这里完整保留原始署名。"
        : "先从计算、数据和执行组织三件事建立全局视角，再进入具体概念。",
    mechanism:
      "左侧的全部原始文档按四个领域组织，中间实验把概念关系转换为可操控的状态。右侧「完整原文」保留每篇文档的全部技术内容。",
    pitfall:
      "教学图是为了解释关系而做的简化，不应直接当成某款设备的完整物理布局或执行时序。",
    practice:
      "从 SM、Thread、Warp、Memory Hierarchy 依次探索，再用性能实验验证直觉。",
  };
  return {
    id,
    path: rel,
    title,
    group,
    experiment,
    related,
    links,
    headings,
    images,
    markdown,
    ...lesson,
  };
});
function codeLanguages(markdown) {
  const languages = [];
  let inside = false;
  for (const line of markdown.split("\n")) {
    const fence = /^```(.*)/.exec(line);
    if (fence) {
      if (!inside) languages.push(fence[1].trim() || "text");
      inside = !inside;
    }
  }
  return languages;
}
const missing = documents.filter((d) => d.path.includes("/") && !lessons[d.id]);
if (missing.length)
  throw new Error("Missing individual lessons: " + missing.map((d) => d.id));
const data = { groups, documents };
fs.writeFileSync(
  path.resolve(here, "../src/gpu/content.json"),
  JSON.stringify(data),
);
const coverage = {
  schemaVersion: 1,
  source: "https://github.com/modal-labs/gpu-glossary",
  translation: "https://github.com/miter6/gpu-glossary-zh",
  scope:
    "All original Markdown documents in docs/gpu-glossary; assets, license notices and generated files excluded from document count.",
  contentLicense: "CC-BY-4.0",
  documents: documents.map((d) => ({
    id: d.id,
    source: d.path,
    sha256: crypto.createHash("sha256").update(d.markdown).digest("hex"),
    page: `/gpu?topic=${d.id}`,
    knowledgePoints: [d.title, ...d.headings],
    visualization: d.experiment,
    related: d.related,
    images: d.images,
    status: {
      originalText: "integrated-verbatim",
      explanation: "integrated",
      visualization: "shared-interactive-scene",
    },
    codeExamples: codeLanguages(d.markdown),
    formulaCount: [...d.markdown.matchAll(/\$\$|\\\[/g)].length,
  })),
  summary: {
    documents: documents.length,
    originalCharacters: documents.reduce((s, d) => s + d.markdown.length, 0),
    individualLessons: Object.keys(lessons).length,
    experiments: 12,
    additionalScene: "host software stack",
    imageReferences: [...new Set(documents.flatMap((d) => d.images))].length,
  },
};
fs.writeFileSync(
  path.join(root, "coverage.json"),
  JSON.stringify(coverage, null, 2) + "\n",
);
console.log(
  `GPU content: ${documents.length} complete documents, ${Object.keys(lessons).length} individual lessons`,
);
