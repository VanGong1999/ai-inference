# Inference Control Room（门户壳）

Vite + React + TypeScript SPA：霓虹总控台、Force Graph、资源库、可视化实验室。

正文仍来自上级 `docs/` 静态文件（iframe / 直链）。

```bash
npm install
npm run dev       # 本地开发（挂载 ../docs 静态资源）
npm run build     # 输出到 ../docs（保留现有静态文件）
npm run preview   # 生产预览：/ai-inference/
```

数据入口：[`src/data/catalog.json`](src/data/catalog.json)。

- 24 套学习资料（独立目录）：`/books`、`/books/:bookId`
- Vizuara 可视化 walkthrough：`/lab`
- KPI / 面板只反映目录真实统计，无假实时数据；后续接真数据时扩 catalog 或 API 即可。

## GPU Glossary Lab

- `/gpu`：独立三栏工作台；`?topic=roofline-model` 分享词条；`?view=graph` 知识图谱。
- 源文档：`../docs/gpu-glossary/`，内容构建：`scripts/build-gpu-content.mjs`。
- `src/gpu/lessons.json` 为逐词条补充教学；`content.json` 是自动生成的全文索引，勿手动编辑。
- `src/gpu/models.ts` 是独立可测的确定性模型；SVG 场景按硬件、性能和软件分文件。
- `npm run gpu:content` 更新索引与覆盖清单；dev/build 前会自动运行。`npm test` 检查数值、原文与渲染兼容。
- 生产构建使用 Vite manifest 保留动态路由 chunk、KaTeX 字体及 CSS，postbuild 清理旧资源时不得只保留 HTML 直接引用的文件。

## 新导入的课程笔记

`rl-infra`、`mit-65940`、`llm-work`、`andrej-karpathy` 的网站正文由 `npm run courses:content` 同步到 `docs/courses/`，开发与构建前自动执行。只发布 Markdown 和配图，课件、视频及制作源文件留在本地。章节入口维护在 `src/data/catalog.json`。
