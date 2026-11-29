# GPU Glossary Visualizer Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement task by task.

**Goal:** 完整集成 85 篇词条及十二个交互实验。
**Architecture:** 原文构建索引与 coverage；独立模拟函数；共享状态驱动的 React/SVG 工作台。
**Tech Stack:** React, TypeScript, Vite, SVG, marked, DOMPurify, KaTeX, highlight.js。
**Spec:** web/docs/development/specs/2026-11-29-gpu-glossary-design.md

## Global Constraints

保留原文全文、来源和署名；教学简化必须标注；沿用现有 checkout 与 Pages 构建，不自动发布。

## Review Focus

广播误算冲突；未对齐跨 sector；非整 warp 的资源分配；原文失效内链和图片；本地存储损坏。

### Task 1: 内容索引与数值模型

- [x] 先写 `web/tests/gpu.test.mjs`，运行并确认缺少数据/模型时报错。
- [x] `web/scripts/build-gpu-content.mjs` 扫描原始 docs，保留全文并生成 metadata、关系、coverage。
- [x] `web/src/gpu/models.ts` 导出 coalescing、bankConflicts、occupancy、roofline、schedule、graphTimes、matrixProduct；测试手算结果、非法输入及广播。
- [x] 每词条教学元数据 `web/src/gpu/lessons.ts`；独立扩展内容。
- [x] Node 测试通过。

### Task 2: 十二实验与知识工作台

- [x] `web/src/gpu/experiments.ts` 定义参数、步骤、解释、代码和实验相关概念。
- [x] `web/src/gpu/Visualizations.tsx` 实现十二个场景，`KnowledgeGraph.tsx` 从语义关系生成知识图。
- [x] `web/src/pages/GpuGlossary.tsx` 管理 URL、进度、收藏、播放状态、各面板、说明和全文。
- [x] `web/src/gpu/gpu.css` 定义响应式黑白银界面及语义状态。
- [x] 集成 `/gpu` 路由、Shell 导航、实验室与 README 入口。

### Task 3: 构建与验收

- [x] 生产构建及数值/内容测试。
- [x] 浏览器桌面/移动端检查全部实验、文档、主题与进度持久化。
- [x] 审阅差异，修复具体问题；更新覆盖清单及文档。
