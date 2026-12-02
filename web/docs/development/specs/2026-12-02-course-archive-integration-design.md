# YouTube 课程资料归档与门户接入设计

## 意图

将新增的两个 YouTube 课程资料纳入仓库的 GitHub Pages 内容区，并在现有门户资源库中提供可阅读入口。

## 目标

- 保留两门课程的 Markdown、原始图片和课程说明内容，不压缩、不删减正文或图片。
- 将四个 CUDA 分卷整理为一门课程，合并到单一 `slides/` 目录，使 `notes.md` 的相对图片路径可直接工作。
- 将 Stanford MLSys 课程作为另一门独立课程发布。
- 让门户目录、README 和线上 `/docs` 产物都能找到这两门课程。

## 非目标

- 不改写课程笔记、图片内容或 YouTube 原链接。
- 不把课程图片转换成缩略图或重新编码。
- 不把课程移入未被 GitHub Pages 发布的 `lectures/` 目录。

## 方案

候选方案包括：保留根目录散落目录、归档到 `lectures/`、或归档到 `docs/courses/` 并接入门户。选择最后一种，因为 `docs/` 是当前 Pages 发布根目录，且静态 Markdown 阅读器可直接加载同源图片；四份 CUDA 分卷合并 `slides/` 是维持现有相对路径可读性的必要整理。

## 结构

- `docs/courses/cuda-programming/notes.md` + `slides/`：CUDA Programming Course。
- `docs/courses/stanford-mlsys-88/notes.md` + `slides/`：Notes on AI Hardware。
- `web/src/data/catalog.json`：新增两本课程及章节入口。
- `README.md`：补充课程索引与目录说明。

## 验收

构建通过；两门课程的原始文件数量、图片数量和 SHA-256 与整理前一致；产物中存在 Markdown、全部图片和两个 YouTube 链接；提交推送到 `main` 后 GitHub Pages 可访问。
