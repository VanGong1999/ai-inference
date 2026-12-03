# 月亮大叔与推理模型笔记归档 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将月亮大叔 4 个 EP 和 Build A Reasoning Model 8 集笔记无损加入仓库，接入门户并部署。

**Architecture:** 月亮大叔按 EP 保留独立的 `notes.md + slides/` 目录，避免同名截图冲突且不改正文相对路径；推理模型课程保留原有 `notes.md/notes_parts/slides/` 结构。门户目录直接链接每个原始 Markdown 文件。

**Tech Stack:** Markdown、JPEG、React/TypeScript、Vite、Node test runner、GitHub Pages。

**Spec:** 用户要求添加“月亮大叔合集”和 `builda-reasoning-model` 内容，多个文件夹内容不变、图片不删减，并提交部署。

## Global Constraints

- 不修改两个来源的正文内容和图片文件。
- 月亮大叔 4 个 EP 的同名截图必须全部保留，不互相覆盖。
- 门户入口必须链接到实际 Markdown 文件，图片相对路径必须继续可解析。
- 必须通过测试、构建、本地资源检查和线上浏览器检查后再提交部署。

## Review Focus

- 月亮大叔同名截图：按 EP 分目录，检查无覆盖。
- 两类课程的 Markdown 图片引用：逐条检查目标存在。
- 章节链接：路径测试检查 12 个新增课程目录。
- 门户数量与图谱节点：检查 catalog JSON、分类和书目数量一致。
- 线上渲染：主目录和代表性 EP/章节正文及图片可见。

### Task 1: 无损归档源文件

- [ ] 将 4 个月亮大叔 EP 移入 `docs/courses/moon-uncle/ep00/`、`ep03/`、`ep04/`、`ep05/`。
- [ ] 将推理模型课程移入 `docs/courses/build-reasoning-model/`。
- [ ] 校验 Markdown 数量、图片数量、重复 basename 和所有图片引用。

### Task 2: 接入门户与文档

- [ ] 在 `web/src/data/catalog.json` 新增两个书目、章节、图谱节点和分类。
- [ ] 在 `BookCard.tsx` 增加配色，在路径测试中覆盖两个课程目录。
- [ ] 更新 `README.md`、`docs/README.md` 的课程入口和书目数量。

### Task 3: 验证、提交与部署

- [ ] 运行 `npm test`、`npm run build`、`git diff --check`。
- [ ] 检查本地和线上 Markdown/图片响应。
- [ ] 提交并推送 `main`，用浏览器确认正文渲染。
