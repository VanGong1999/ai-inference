# GitHub Growth README Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 将仓库 README 和 GitHub description 优化为更容易被理解、搜索和点击的 AI 推理工程中文资源中心入口。

**Architecture:** 只调整文档与仓库元数据，不改动网站业务逻辑或课程内容。README 使用“定位 → 在线入口 → 精选内容 → 完整目录 → 本地开发/版权”的层级，仓库 description 使用一条精炼英文描述承载关键词。

**Tech Stack:** Markdown、GitHub repository metadata、现有 Vite/Node 测试工具链。

**Spec:** `docs/superpowers/specs/2026-12-03-github-growth-readme-design.md`

## Global Constraints

- 不修改 `docs/courses/`、`docs/vizuara/` 等学习内容和图片。
- 不删除现有 README 入口、版权、开发和部署说明。
- 不使用虚假数据、诱导 star/fork 或未经授权的外部推广。

## Review Focus

- README 首屏是否在 10 秒内说明仓库是什么以及从哪里开始。
- 精选入口是否覆盖交互实验室、CS336、vLLM/CUDA 课程和学习路线。
- 本地路径和 GitHub Pages URL 是否仍然可访问。
- 仓库 description 是否简短、可搜索且没有夸大承诺。
- 历史资料和许可证说明是否仍然完整。

### Task 1: Rewrite the README landing page

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: existing docs paths, deployed site URLs, current course/catalog inventory.
- Produces: a GitHub-facing README with a compact hero, badges/CTA, featured-content table, learning routes, complete inventory, local development, deployment, and attribution sections.

- [ ] **Step 1: Write a link/content smoke check**

Use a one-off Python check against the rewritten README to assert that the README contains the portal URL, `/gpu`, CS336, vLLM, CUDA, license, and the existing development commands.

- [ ] **Step 2: Run the check before the rewrite**

Run the check and record any missing growth-oriented sections as the expected RED result.

- [ ] **Step 3: Rewrite `README.md`**

Keep all existing useful links while changing the top-level order to: title and positioning, online CTA, capability badges, featured resources, “choose your route”, full inventory, local development, contribution/deployment, and attribution. Add English search terms in a compact metadata line without making the prose unnatural.

- [ ] **Step 4: Run the smoke check and repository tests**

Run the README check and `npm test` in `web/`; both must pass.

### Task 2: Update GitHub repository description

**Files:**
- External metadata: `VanGong1999/ai-inference` repository description.

**Interfaces:**
- Consumes: the approved positioning in the design spec.
- Produces: description text: `AI Inference Engineering 中文学习中心：GPU、CUDA、vLLM、LLM Serving、推理优化与系统设计，含交互实验室、课程笔记和学习路线。`

- [ ] **Step 1: Read current repository metadata**

Fetch the repository metadata and confirm the target repository and current description.

- [ ] **Step 2: Update only the description**

Use the GitHub repository metadata API, leaving visibility, topics, branches, and other settings unchanged.

- [ ] **Step 3: Read back the description**

Confirm the exact new description is present on `VanGong1999/ai-inference`.

### Task 3: Verify, commit, and report

**Files:**
- Verify: `README.md`, `docs/superpowers/specs/2026-12-03-github-growth-readme-design.md`, `docs/superpowers/plans/2026-12-03-github-growth-readme.md`

- [ ] **Step 1: Check the diff and local links**

Run `git diff --check` and a local-link checker; expected result is no whitespace errors and no missing relative paths.

- [ ] **Step 2: Commit the documentation change**

Run `git add README.md docs/superpowers/specs/2026-12-03-github-growth-readme-design.md docs/superpowers/plans/2026-12-03-github-growth-readme.md && git commit -m "docs: improve repository discovery"`.

- [ ] **Step 3: Push and verify the deployed landing page**

Push `main`, then fetch the GitHub Pages README-linked portal and confirm it returns success. Report the commit, description, and concrete next steps for organic discovery.
