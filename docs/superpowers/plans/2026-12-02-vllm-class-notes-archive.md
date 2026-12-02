# vLLM 小课堂学习笔记归档 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将六个 vLLM 小课堂学习笔记分卷无损合并到仓库课程目录，接入门户并部署。

**Architecture:** 使用 `docs/courses/vllm-class/` 作为唯一在线课程目录，保留主卷的 `notes.md`、29 个章节 Markdown 和全部分卷截图；门户目录为每个章节提供 Markdown 阅读入口，静态资源由现有 `web` 构建流程生成到 `docs/`。

**Tech Stack:** Markdown、JPEG、React/TypeScript、Vite、Node test runner、GitHub Pages。

**Spec:** 用户提供的 B 站空间 `https://space.bilibili.com/189708420` 与仓库新增的六个 vLLM 小课堂笔记分卷。

## Global Constraints

- 笔记正文内容不修改。
- 六个分卷中的截图全部保留，不删除、不覆盖。
- 重复的正文只保留一份在线副本；分卷说明保留并标明来源。
- 必须通过现有测试、生产构建、本地静态检查和线上浏览器检查后再提交部署。

## Review Focus

- 六个分卷的 Markdown 是否逐字一致：用校验和确认。
- 合并后所有 `../slides/` 引用是否可解析：逐条检查。
- 图片是否因文件名冲突而覆盖：检查重复 basename 与总数。
- 门户章节链接是否全部指向现有文件：现有路径测试覆盖。
- 线上 Markdown 阅读器是否渲染正文和图片：浏览器打开主目录与章节验证。

### Task 1: 合并课程源文件

**Files:**
- Create: `docs/courses/vllm-class/notes.md`
- Create: `docs/courses/vllm-class/notes_parts/*.md`
- Create: `docs/courses/vllm-class/slides/*.jpg`
- Create: `docs/courses/vllm-class/source-instructions/解压说明.txt`

- [ ] 移动主卷唯一正文与章节 Markdown。
- [ ] 合并六卷全部 591 张截图并核对无重名覆盖。
- [ ] 保留主卷解压说明。
- [ ] 检查图片引用、文件数量与 Markdown 校验和。

### Task 2: 接入门户与仓库文档

**Files:**
- Modify: `web/src/data/catalog.json`
- Modify: `web/src/components/library/BookCard.tsx`
- Modify: `web/tests/docs-paths.test.mjs`
- Modify: `README.md`
- Modify: `docs/README.md`

- [ ] 新增 vLLM 课程书目与 29 个章节链接。
- [ ] 新增卡片配色、知识图谱节点和分类。
- [ ] 更新书目数量、目录和仓库说明。
- [ ] 扩展路径测试覆盖新课程目录。

### Task 3: 验证、提交与部署

- [ ] 运行 `npm test` 与 `npm run build`。
- [ ] 检查 `git diff --check` 和本地静态资源响应。
- [ ] 提交 `feat: add vllm class notes archive` 并推送 `main`。
- [ ] 检查 GitHub Pages 主目录、章节和代表性截图线上可访问且浏览器正文可见。
