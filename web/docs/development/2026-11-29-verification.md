# GPU 工作台与五书目录整理验证

## 内容覆盖

- docs/gpu-glossary 的全部 85 篇原始 Markdown 被逐字集成，测试与 SHA-256 对照通过。
- 79 个主题有独立补充讲解；6 篇导论/署名页面保留并接入。
- 浏览器逐篇读取 85 篇全文，44 处图片引用全部加载成功，无页面异常。
- 原图共 14 种：13 种恢复上游 SVG，缺失的 tensor-core-mma 图使用明确标注的教学重绘。

## 实验与界面

- 12 个核心实验、额外主机软件栈场景均在真实浏览器中完成切换、单步与状态验证。
- 数值模型覆盖对齐/跨步 sectors、同址广播、Bank Padding、资源受限 occupancy、Roofline 边界、调度事件和 CPU/GPU 重叠。
- H100/A100 预设和自定义 SM 资源可切换。
- 代码 LD/ALU 分别跳到实际对应模拟周期；播放/暂停后的状态稳定。
- 知识图谱 85 节点、节点拖动与视图保持通过；11 个 AI Infra 扩展入口可用。
- 收藏和掌握状态刷新持久化通过；390px 移动端无水平页面溢出，点击图元可打开知识面板。
- 桌面与移动端截图已进行视觉检查，亮暗主题均可用。

## 目录迁移

- 39 个 docs 根目录松散内容条目归入 vizuara，核对 694 个原有文件，未发现丢失。
- 五书 catalog、所有章节、实验室本地目标检查通过。
- 独立审阅比较搬迁前后的相对链接，未发现原先存在而迁移后失效的目标。
- 生产路径 /ai-inference/ 下五书入口、GPU 直达、旧 HTML query/hash 跳转、旧 Markdown src 映射通过。
- 旧 Markdown src 的 /guides/... 和 ./guides/... 前缀兼容已补充。
- Vite manifest 的所有列出产物均存在，清理步骤保留动态路由、CSS 和字体。
- 修复原有 Vite preview 未采用生产 base 的问题。

## 最终检查与已有缺失

- npm test：14 项通过，0 失败。
- npm run build：成功；存在大于 500KB chunk 的体积提示，GPU 路由已独立延迟加载。
- git diff --check：通过。
- 发现原有 Vizuara 书籍中两张源图片缺失（迁移前即缺失，未伪造原图）：
  - figures/ch13-fig7-2-gguf-level-zoo/final.png
  - figures/ch13-fig8-2-qat-training-loop/final.png
- _translate 是不作为阅读入口的翻译拼合草稿，其中的相对图像引用仍按原有草稿约定保留。
- 本次只更新仓库文件与可发布构建产物，没有推送或部署到远端。
