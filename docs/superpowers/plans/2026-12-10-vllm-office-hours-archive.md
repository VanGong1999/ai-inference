# vLLM Office Hours Archive Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将根目录未跟踪的剩余 vLLM Office Hours 笔记合并到课程目录，并让门户完整展示所有已整理场次。

**Architecture:** 保留现有 `docs/courses/vllm-office-hours/` 作为唯一内容目录，按当前 `web/src/data/catalog.json` 的静态目录模式追加 37 个章节；同时把 Office Hours 资料集接入门户知识图谱。README 与回归测试同步更新总场次数。

**Tech Stack:** Git、Markdown、React/Vite 静态目录、Node.js tests。

**Spec:** 用户要求只加入仓库中尚未整理的剩余场次，并提交。

## Global Constraints

- 不重复或改写现有 7 场笔记。
- 新笔记统一位于 `docs/courses/vllm-office-hours/`。
- 前端目录、图谱节点与 README 数量必须反映完整 44 场。

## Review Focus

- 每个新增章节链接都必须指向实际存在的 `notes.md`。
- 既有 7 场的链接和正文不能被改动。
- 图谱节点必须连接到总控节点并指向正确的 book id。

### Task 1: Archive content and catalog

**Files:**
- Move: `vllm-office-hours/*` → `docs/courses/vllm-office-hours/`
- Modify: `web/src/data/catalog.json`
- Test: `web/tests/docs-paths.test.mjs`

- [ ] Write and run the failing 44-session catalog test.
- [ ] Move the 37 new session directories into the existing course directory.
- [ ] Add the 37 chapter records and update course metadata.
- [ ] Run the catalog/content regression test.

### Task 2: Surface the complete collection

**Files:**
- Modify: `web/src/data/catalog.json`
- Modify: `web/src/components/library/BookCard.tsx`
- Modify: `README.md`

- [ ] Add the Office Hours book node and hub link to the knowledge graph.
- [ ] Add the dedicated book palette and update the visible count to 44 sessions.
- [ ] Run the full web test suite and production build.

### Task 3: Commit

- [ ] Review status and diff for duplicate or missing files.
- [ ] Commit the archive and frontend integration.
