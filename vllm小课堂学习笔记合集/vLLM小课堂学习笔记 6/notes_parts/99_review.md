# 重点回顾

> 这一篇把 27 集（正篇 01–24 与附篇 A/B/C）的主线收在一起，方便从头复习，也方便按专题跳读。细节、数字、插图和「为什么这么选」仍以各期正文为准；可执行的坑和取舍见 [工程经验汇总](98_engineering_tips.md)。
>
> 第 01–24 期与附篇 A/B/C 正文均已按 SenseVoice 口播加厚（现场问答已补进各期正文和工程经验）。复习时若某条只在课堂上口头展开、课件上没有，请回到对应期正文，并以口播时间戳为准。

## 这条系列在讲什么

vLLM 小课堂不是按教材章节从头讲框架，而是一条从「把模型接进来」走到「在生产里把服务跑起来」的社区课。前半段把请求路径、并行切分和前端重构讲清楚，中间进入量化、国产芯片、强化学习和 KV 传输，后半段则是投机解码、Attention/FFN 分离、多模态与全双工、生产推理架构，以及用 Agent 辅助接入和优化。附篇里，新手答疑给出入门地图，两期 day-0 分享分别把 MiniMax H3 和 Kimi K3 接到可部署的配方上。

贯穿始终的不是某一个算子，而是同一组问题：

- 计算、通信、存储怎样切开，又怎样重叠；
- 调度器决定「算谁、算多少、数据放哪」，执行器尽量只做搬运和计算；
- 精度门禁、质量保留和性能数字必须写在同一条记录里，不能只报加速比。

## 建议怎么读

- **完全没有推理框架或 AI Infra 基础**：先看附篇 [A 新手答疑](A_beginner_qa.md)，再读第 [1](01_access_model.md) 期接入模型和第 [3](03_request_journey.md) 期请求旅程，建立「代码怎么进引擎、一个请求怎么被算完」的图像。
- **要动手部署**：第 [6](06_ascend_glm5.md) 期昇腾 GLM-5、第 [7](07_auto_round.md) 期 AutoRound、附篇 [B](B_omni_minimax_h3.md) / [C](C_day0_kimi_k3.md) 的 day-0 配方，以及第 [15](15_kimi_k3_serving.md)、[21](21_deepseek_prod_infer.md) 期的生产服务。
- **并行与显存**：第 [4](04_pcp_dcp.md) 期 PCP/DCP、第 [13](13_attention_ffn.md) 期 AFD、第 [22](22_loader_offloader_hwr.md) 期 loader/offloader、第 [10](10_kv_connector.md) 期 KV Connector。
- **强化学习与训推一致**：第 [8](08_verl_omni.md)、[9](09_vllm_slime.md)、[11](11_long_seq_moe_rl.md)、[16](16_minimax_h3_rl.md)、[18](18_rl_kernel.md) 期。
- **多模态 / Omni**：第 [14](14_diffusion_cb.md)、[19](19_minimax_h3_fast.md)、[20](20_omni_full_duplex.md) 期，以及附篇 B。
- **投机解码**：第 [12](12_dspark.md) 期，并在第 [21](21_deepseek_prod_infer.md)、[15](15_kimi_k3_serving.md)、[C](C_day0_kimi_k3.md) 期看它在生产配方里怎么用。
- **推荐与路由**：第 [17](17_semantic_router.md) 期语义路由，第 [24](24_vllm_gr.md) 期生成式推荐。
- **用 Agent 辅助接入和优化**：第 [23](23_inferrsi_omni.md) 期 InferRSI。读的时候把它和训练侧的 InfraRSI 分开，也不要把路线图上的提案当成已经测过的结果。

各期相对独立。按专题进入时，建议先读该期开头的术语表和文末的「本期重点回顾」，再回头看带插图的章节。

---

## 各期要点

### 正篇 01–08：把模型接进来，并把请求跑完

1. **第 1 期 接入模型**：接入不是把 Hugging Face 模型扔进 vLLM 就会自动完成，而是一条依赖链——代码迁移、prefix / forward 接口、并行层、`load_weights`、注册与测试。最容易翻车的是许可证、训练代码残留、超大 PR、没有加载检查的权重映射，以及不适合的视觉并行切分。
2. **第 2 期 DeepSeek V4**：要支持的不是又一个稠密 Transformer，而是 mHC、交错的 CSA/HCA、哈希路由 / MegaMoE 和 MTP 一整条链路。CSA 用压缩加 indexer 的 Top-k，HCA 用更高压缩比，两者一起支撑长上下文；KV 的尺度、异构分配和后续的池化 / offload，在这一讲里已经变成必选项。
3. **第 3 期 请求旅程（v0.20.0）**：一条聊天请求穿过 API Server、Engine Core、GPU Worker 三个进程，经 ZMQ 两次跨越。`EngineCore.step()` 是唯一编排者，每轮固定 Schedule → Execute → Sample → Update。调度器同时决定「这轮算谁、算多少 token、KV 怎么分配」，并在同一批次里混合 prefill 与 decode。
4. **第 4 期 PCP 与 DCP**：上下文并行的两种切法，核心是计算和通信何时重叠、激活和 KV 怎么分。选型要对着负载和机型，而不是让使用者自己猜一组并行度。
5. **第 5 期 Rust 前端**：从 0.22.0 起前端走向 Rust，要同时看性能、内存安全和接口兼容。重构的账不能只记在延迟数字上，回滚路径也要留出来。
6. **第 6 期 昇腾 GLM-5 / GLM-5.1**：国产栈要把 vLLM 版本和硬件插件版本钉在一起，用可复现的 recipe 把图编译、特性和精度门一次验完。
7. **第 7 期 AutoRound**：低比特量化要分清校准、权重量化和运行时内核是否齐套。视觉和语言模型的敏感层不同，不能一套参数打天下；先跑通再对精度。
8. **第 8 期 VeRL-Omni**：把多模态大模型的强化学习接到可训练的路径上。多模态是在文本接口上的扩展，数据怎么进、奖励怎么算、训推如何对齐，都要写进同一条流水线。

### 正篇 09–16：RL、KV、投机解码与生产接入

9. **第 9 期 Vime = slime + vLLM**：在保留 slime「1+1 引擎、接口可插拔、代码好改」的前提下，把推理后端换成 vLLM，并走纯 HTTP rollout。RL 的长尾来自「一批请求必须全部完成才能训练」；PD 分离和 MTP 可以看成加速收尾的同一件事。选框架时：开箱即用选 VeRL，改算法、要轻量选 vime。
10. **第 10 期 KV Connector**：这是 vLLM「另一面的接口」，把 KV 的来源与去向隔在抽象之后。正确姿势是注入而不是侵入。性能关键是把传输藏进计算；LMCache 做独立的 KV 管理层，Mooncake 则同时演进 PD 直传和分布式池。现场给出的扩展数字都带着命中率和机型，不能当成通用公式。中途弹幕和文末观众问答已按口播补进正文。
11. **第 11 期 长序列 MoE RL**：在 32×H100 上给 Qwen3.5-35B-A3B 做 128K MoE RL。5D 里 DP 是凑数的，真正互相牵制的是 PP / TP / EP / CP 加重算。优化顺序是先显存、再通信：full recompute + linear CE + FSDP2 + 去掉默认 PP + chunked EP，吞吐从约 127 走到接近 190 TFLOPs/GPU。能不开的并行就不要开；均衡时 DP 优于其它并行。这些优化做在 Megatron-Lite 上并 upstream 回 Megatron dev；口播称 DeepSeek V4 CP 是 Megatron 生态里的首发。现场问答已按口播写入正文。
12. **第 12 期 DSpark**：Speculators 把 Drafter 的训练、转换和部署收进一个库。DSpark 用 DFlash 并行骨干、Markov Head 和置信度前缀调度，保留块级吞吐并恢复块内一致性。隐藏状态提取走 KV Connector，跨节点优先 Mooncake；部署可以一行 `vllm serve`。口播补充：正常加速大约 3 到 5 倍；忙时应收起投机解码；当时 vLLM 对置信度头的推理支持还在做；训练数据要用 Target 自己的回复，也支持从已有 DFlash 微调或转成 DSpark。现场问答已按口播写入正文。
13. **第 13 期 Attention / FFN 分离**：上半场是华为的 AFD Plugin，下半场是 FastAFD 在 GB200 NVL72 上的实践，两条路径 complementary。配置不是越大越好（课堂上 64A16F 有收益，48A16F 反而更慢）；FastAFD 只在通信被计算盖住时才接近理论加速，计入全部 GPU 后约 1.35–1.45×。异步 prefill 能压 TTFT，但要把 SLO 和 goodput 一起看。AFD 可叠加 PD 分离，但不解决专家不均；单请求没有 TPOT 收益。现场问答已按口播写入正文。
14. **第 14 期 Diffusion 连续批处理**：vLLM-Omni 的 DiffusionEngine 用异步下发和 step 级调度做 DCB。收益主要在小分辨率；1024 上很薄，512 上更明显。异构组批（口播中的 ChunkBatch）按等长 chunk 切开，主要只对 self-attention 做特殊处理。PiD 用小分辨率结果做轻量解码 / 超分，不必走完整 VAE。现场问答已按口播写入正文。
15. **第 15 期 Kimi K3 生产服务**：2.8T 级 MXFP4 模型在 GB300 上至少 8 卡；生产是网关 + 实例级路由 + PD 分离（Prefill TEP8+SP，Decode DEP16），KV 经 Mooncake 共享。分布式 KV 把覆盖率从约 50% 提到 90–95%，并与路由解耦；图像再叠四级 Media Cache，约省 53% TTFT。FlashKDA Checkpoint 避免为对齐拆前向，TTFT P50 相对 baseline −40%；`disable_eagle_block_drop` 把两轮命中从 9/80 提到 36/80，接受率中性。生产上绝不要跨模型共享 KV。现场问答已按口播写入正文。
16. **第 16 期 MiniMax-H3 RL**：VeRL-Omni 上的视频 / 多模态后训练。时间变量的定义、LoRA 打在哪些层、音频是否走进 `extra_fields`，都会决定训练是否对得上采样。对照实验要写清分辨率、并行和评测器。现场补充了共卡权重切换约 10–20 秒、ETP 是 encoder 并行、4×80GB / 910B 的可行性，以及验证后期光斑与 reward hacking。现场问答已按口播写入正文。

### 正篇 17–24：路由、一致性、Omni 加速、生产架构与推荐

17. **第 17 期 Semantic Router**：用路由和 Mixture-of-Models 在多模型系统里做自动选择。课堂上的 MMLU-Pro、时延和 token 对照是实验特定的，协作评分也要带着分母，不能写成「接入路由器就一定提升」。现场区分了与决策引擎创业项目、VELA 路由模型，以及 Dynamo / vLLM Router 的边界，并强调 session 感知和评测迭代。现场问答已按口播写入正文。
18. **第 18 期 RL-Kernel**：后训练里训练和推理的 LogP 必须对得上。CUDA 和 ROCm 的比特级一致、零 mismatch，都只在给出的配置里成立；不要比较跨硬件的绝对时间。现场补充了固定 replay 调试、同一份算子、训崩 / 高 clip 率的后果，以及 50 系卡也可参与 B 系列适配。现场问答已按口播写入正文。
19. **第 19 期 MiniMax H3 又快又强**：超分、长视频续写、实时加速和 ComfyUI / Agent 工作流落到具体 PR。续写用重叠尾部对齐全局时间 RoPE；有损加速（如 Cache-DiT）必须带质量保留。现场的 15 秒视频约 13 秒生成，是本次实测，换配置不要直接套用。现场还讨论了 SeedVR2 与潜空间超分的风格取舍、量化对 Attention 更敏感，以及单卡「能跑」与实时不是一回事。现场问答已按口播写入正文。
20. **第 20 期 Omni 全双工**：下一个拐点是让模型边听边说。原生全双工要处理打断、续说宽限、空闲和回放；上了 duplex 之后，不要再假设可以随便叠多层 API worker。现场由刘维志、吴一辉、吴海燕讲解，并讨论了与电话客服管线的差别、参考音频自选、昇腾路径，以及社区与公司招聘的边界。现场问答已按口播写入正文。
21. **第 21 期 DeepSeek 生产推理**：从 DeepInfer 源码拆 V4.1 的 EPD 分离、3FS 池化 KV、EPLB / DPLB 和 DSpark 变长验证。Prefill 路由并不总是 cache-aware；小 EP 上看到的均衡开销不能外推到大 EP。 现场补充了 3FS 几乎只能自建机房、KV Connector 未开源时仍可测计算侧、以及「一个框架一个模型」的生产取舍。现场问答已按口播写入正文。
22. **第 22 期 Loader / Offloader / HWM**：显存不够时，把 offload 拆成 Unit、Trigger、Transport。新的 HWM 和已有的 HWR 包不是同一个东西。上线前用「能否启动、是否正确、是否稳定、是否值得」四道门来卡。 现场补充了 HWM 改名以便与旧栈并存、Host 一份权重多 rank 共享，以及 RFC 单卡也可认领。现场问答已按口播写入正文。
23. **第 23 期 InferRSI**：一个插在已有编码 agent 上的 Agent App，三个模块分别是 Knowledge、Harness、Benchmark。它不训练模型，也不另做一套 agent；经验必须带着条件走，门禁必须能拒绝。主结果页上的收益不能跨行排名；knowledge 更省时间和 token，也不等于加速比一定更好。备用页把一条看起来更快的 7.37× 明确降级为历史记录。现场演示带预录回放，资格仍是 unverified。 现场问答已按口播写入正文，包括生图可组 batch、H3 长视频往往组不了 batch、评测必须少让人进环，以及和 SGLang 比吞吐要把投机解码开/关分开测。
24. **第 24 期 vLLM-GR**：面向语义 ID 生成式推荐，由 GR-Engine、GR-Scheduler、GR-Cache 三块组成。推荐的 Decode 往往步数很少，时域 PD 重叠和空间 PD 分离不是同一件事。课堂上 openPangu-1B-Rec、Beam=128 的端到端时延已经低于 100 ms 目标，数字都带着型号和序列长度。 现场由张涵先讲架构、韩鑫明再讲实践；补充了无多轮时磁盘缓存可能不如重算、user KV 不默认共享，以及下个月重点做 CI、向主仓版本靠拢。现场问答已按口播写入正文。

### 附篇 A / B / C

- **附篇 A 新手答疑**：官方课件几乎只有提纲和链接，现场由汪志鹏、孙翔按口播展开。算力侧演示了 RunPod 选卡、PyTorch 2.9 镜像、磁盘和必须停机，并提到 vast.ai、AutoDL；基础按「会不会编程 / 懂不懂 Transformer / 会不会 Infra」分层。框架入门点名 PagedAttention、nano-vllm 和 vLLM 0.1.0，算子点名 C++、FlashInfer 与 Flash Attention。贡献路径强调先与社区沟通——good first issue 极易被 AI 抢走——再用 CODEOWNERS、Slack 和微信 Study Group 对接 review。现场还补充了框架与算子不必同时学、先深入一个模块，以及生产用法优先看第 15 期。
- **附篇 B MiniMax H3 day-0**：把当时开源里很强的视频+音频生成模型接到 vLLM-Omni。两套权重对应的是任务（T2VA/FL2VA 与 Ref2VA）而不是模态；请求级路由（PR #5720）是 day-0 之后才做的。day-0 先追求跑通，再补 DLO、Ulysses、连续批处理和 Cache-DiT。DLO 是多卡共享一份 Host 权重，和普通 CPU offload 不是一回事；#5810 的连续批处理当时在 H100 上还没看到收益。给出的显存、加速和命令都带着具体任务和硬件，不能混用。
- **附篇 C Kimi K3 day-0**：KDA、混合 KV、前缀命中、DSpark 和 MoE 算子，目标是把单并发服务推到课件标题所写的约 460 tok/s。KDA 不能按 token 回滚；600 倍的状态体积差要用 RFC #45702 的部分命中来解；块在复用前要清零。开源模型没有原生 MTP，才需要另训 DSpark。小并发的 PDL、自写 GEMM 和 Latent MoE tail 都有口播量级，配置以 recipe 可复现为准。后半场社区答疑已写入正文。

---

## 贯穿各期的几条主线

**请求与调度。** 第 3 期给出的三进程和 `EngineCore.step()` 是后面几乎所有优化的坐标系。KV Connector、AFD、Offloader、GR-Scheduler、InferRSI 的评测循环，都是在「谁决定算什么、谁只负责执行」这件事上做文章。

**切开，再重叠。** 上下文并行、PD 分离、AFD、KV 传输、权重 offload、Diffusion 的连续批处理，本质上都是把计算、通信和存储切开，再把等待藏进另一段工作里。切开的边界一旦切错（视觉窗口、KV 的逻辑块和物理块、shared/unshared KV），后面的重叠都补不回来。

**KV 变成基础设施。** 从第 2 期的异构 KV、第 10 期的 Connector 与 Mooncake，到第 15、21、C 期的池化、分层和前缀命中，KV 不再只是单机上的一块显存。命中要按并行 shard 一起算，复用前要清零，路由可以从简单的 round-robin 开始，但接口要为多租户和跨机房预留。

**训推一致与可拒绝的门禁。** RL 要 LogP 对齐（第 18 期），Day-0 要精度门（第 23、C 期），量化要对校准和内核（第 7 期），扩散和语音还要看质量是否成立（第 19、23 期）。加速比只有在门禁能拒绝、条件写全的时候才有意义。

**生产配方优于「自己猜并行度」。** 第 2、6、15、21、B、C 期反复出现同一句话的变体：给用户的应该是对着负载和机型的 recipe，而不是一组需要自己猜的 PP/TP/EP。

**多模态正在把同一套服务推到新的交互形态。** Diffusion 连续批处理、H3 的超分与长视频、全双工边听边说、生成式推荐，用的仍是调度、缓存和并行这套语言，只是请求不再是单一的文本 decode。

**工具和人的分工。** InferRSI、ComfyUI、JiuwenSwarm、Semantic Router 都在把「改哪里、怎么验、谁来决定」往外托一层。规则应落在 CI 和仓库设置里；agent 可以写 PR，人在 issue 里做接受或拒绝的决定。

---

## 和「工程经验汇总」怎么配合

复习一条主线时，先用本篇对上期数，再打开该期正文看图和过程；若要动手或避坑，转到 [工程经验汇总](98_engineering_tips.md) 里对应的主题（接入、并行、KV、投机解码、量化、offload、Omni、RL、生产与评测）。两篇都不替代各期正文：数字、PR 号、硬件和「不确定处」都以原讲义里写明的为准。
