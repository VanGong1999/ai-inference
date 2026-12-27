import type { CSSProperties } from "react";
import type { Book } from "./catalog";
export const topics = [
  "全部",
  "推理系统",
  "GPU 与 CUDA",
  "模型训练",
  "机器学习",
  "强化学习",
  "李宏毅课程",
  "交互图解",
];
// Topic, jacket color, cover lettering, cover illustration, optional short title.
type Edition = [number, string, string, number, string?];
export const editions: Record<string, Edition> = {
  vizuara: [1, "#00675f", "Inference|Engineering", 0, "Inference Engineering"],
  "cuda-programming-guide-zh": [
    2,
    "#224d99",
    "CUDA|Programming|Guide",
    1,
    "CUDA 编程指南 13.5",
  ],
  "vllm-office-hours": [1, "#bc5327", "vLLM|Office Hours", 2],
  "cs336-course": [3, "#634394", "Stanford|CS336", 3, "Stanford CS336"],
  "gpu-glossary": [2, "#28634b", "GPU|Glossary", 4],
  "fsdl-2022": [4, "#1c506a", "Full Stack|Deep Learning", 5],
  "llm-notes": [1, "#345294", "Efficient|LLM Inference", 3],
  "hung-yi-lee-drl": [5, "#9c4136", "Deep|Reinforcement|Learning", 0],
  "hung-yi-lee-ml-next": [4, "#275764", "Machine|Learning", 1],
  "hung-yi-lee-diffusion": [4, "#66568c", "Diffusion|Models", 5],
  "rl-infra": [5, "#305085", "RL Infra", 4],
  "mit-65940": [4, "#8d3147", "MIT|6.5940", 2],
  "llm-work": [1, "#31644c", "LLM|Systems", 1],
  "andrej-karpathy": [3, "#974327", "Build GPT", 0],
  kiely: [1, "#453b79", "Inference|Engineering", 5, "Inference Engineering"],
  modelplane: [1, "#205e7c", "Modelplane", 4],
  "small-llms-2026-zh": [
    3,
    "#944d31",
    "Small LLMs|2026",
    3,
    "小语言模型工程 2026",
  ],
  "cuda-programming-course": [2, "#376451", "CUDA|Kernels", 0],
  "stanford-mlsys-88": [2, "#924049", "Stanford|MLSys", 1],
  "mxmaca-training": [2, "#2b5867", "MetaX|GPU", 5],
  "hung-yi-lee-speed-up": [1, "#724897", "LLM|Generation", 3],
  "hung-yi-lee-genai-ml-2025": [4, "#954826", "GenAI|ML 2025", 4],
  "pytorch101-course": [4, "#aa4122", "PyTorch|101", 2],
  "vllm-class-notes": [1, "#47408a", "vLLM|Class", 0],
  "post-training-research-directions": [5, "#804750", "RLHF|Research", 5],
  "post-training-course": [5, "#1e665c", "Post|Training", 2],
  "moon-uncle-notes": [1, "#205169", "vLLM|Serving", 4],
  "build-reasoning-model": [3, "#404e96", "Reasoning|Models", 1],
};
export function topic(b: Book) {
  return topics[editions[b.id]?.[0]] ?? "其他";
}
export function label(b: Book) {
  return editions[b.id]?.[4] ?? b.title;
}
export const featured = [
  "vizuara",
  "cuda-programming-guide-zh",
  "vllm-office-hours",
  "cs336-course",
  "gpu-glossary",
  "fsdl-2022",
];
export const bookAccent = (id: string) => editions[id]?.[1] ?? "#146962";
export function bookStyle(id: string): CSSProperties {
  return { "--book-accent": bookAccent(id) } as CSSProperties;
}
