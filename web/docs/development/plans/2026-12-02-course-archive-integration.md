# YouTube Course Archive Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Archive two newly added YouTube courses under the GitHub Pages content root, expose them in the portal catalog, and publish the result without changing course content or reducing images.

**Architecture:** Keep course notes and original images as same-origin static files under `docs/courses/`. Add catalog metadata that points the existing Markdown reader at each course and its top-level chapter headings; rebuild the Vite portal into `docs/`.

**Tech Stack:** Git, Markdown, JSON, Vite, React, TypeScript, GitHub Pages.

**Spec:** `web/docs/development/specs/2026-12-02-course-archive-integration-design.md`

## Global Constraints

- Preserve original course content and images byte-for-byte.
- Keep the CUDA course's merged `slides/` path compatible with `notes.md` relative image links.
- GitHub Pages publishes from `main` / `docs`.

## Review Focus

- Any image referenced by `notes.md` must exist at the same relative path after the merge; validate with a link scan.
- All source image files must survive the move without byte changes; validate counts and hashes.
- The portal must load both course entries from the generated catalog; validate with tests/build.
- The built `docs/` output must contain the static Markdown and image assets; validate after build.

### Task 1: Archive source folders into deployable course directories

**Files:**
- Move: four CUDA source folders into `docs/courses/cuda-programming/` with one merged `slides/` directory.
- Move: `AI硬件笔记-Stanford-MLSys-88/` into `docs/courses/stanford-mlsys-88/`.

- [ ] Merge the four CUDA `slides/` directories without filename collisions.
- [ ] Preserve the canonical `notes.md` and course instructions unchanged.
- [ ] Confirm source and destination file counts and hashes.

### Task 2: Add portal catalog entries

**Files:**
- Modify: `web/src/data/catalog.json`
- Modify: `web/src/components/library/BookCard.tsx`

- [ ] Add one catalog entry per course with same-origin Markdown root paths and top-level chapter links.
- [ ] Add stable color palettes for the new book IDs.
- [ ] Run JSON parsing and the existing test suite.

### Task 3: Update repository navigation and publish

**Files:**
- Modify: `README.md`
- Generated: `docs/index.html`, `docs/404.html`, `docs/portal-assets/*`

- [ ] Link both courses and their YouTube sources from the repository overview.
- [ ] Run `npm run build` in `web/` and verify the generated static assets.
- [ ] Commit the complete change and push `main` to `origin`.
