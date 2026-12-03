# 九本书，九个独立目录

| 书籍 | 内容目录 | 网站入口 |
| --- | --- | --- |
| Vizuara《Inference Engineering》 | [`vizuara/`](vizuara/) | [中文全书](vizuara/book.zh.html) |
| Philip Kiely《Inference Engineering》 | [`inference-engineering/`](inference-engineering/) | [中文全书](md.html?src=inference-engineering/README.md) |
| Lamhot Siagian《Efficient LLM Inference》 | [`llm-notes/`](llm-notes/) | [中文全书](md.html?src=llm-notes/README.md) |
| Modelplane 推理工程开放指南 | [`modelplane-inference-guide-zh/`](modelplane-inference-guide-zh/) | [中文指南](md.html?src=modelplane-inference-guide-zh/README.md) |
| Modal《GPU Glossary》中文图解 | [`gpu-glossary/`](gpu-glossary/) | [交互式工作台](gpu?topic=readme) |
| 《小语言模型工程 2026》中文译本 | [`small-llms-2026-zh/`](small-llms-2026-zh/) | [中文全书](md.html?src=small-llms-2026-zh/README.md) |
| NVIDIA《CUDA 编程指南 13.5》中文译本 | [`cuda-programming-guide-zh/`](cuda-programming-guide-zh/) | [中文全书](md.html?src=cuda-programming-guide-zh/README.md) |

Vizuara 的中英文全书、分卷、figures、课程导读、讲座笔记和配套可视化都放在 `vizuara/`，不再散落在根目录。其余十二本资料的正文与配图分别留在各自目录。

根目录的 `index.html`、`404.html`、`md.html`、图标和 `portal-assets/` 是十三本书共用的网站入口、Markdown 阅读器及自动构建资源，不是额外书籍。修改前端后在 `web/` 运行 `npm run build` 更新。

旧的书籍 HTML 链接由站点路由转到新位置；旧 `md.html?src=guides/...` 等链接由阅读器映射到 `vizuara/`，查询参数和章节锚点保留。新的链接应使用上表的目录。
