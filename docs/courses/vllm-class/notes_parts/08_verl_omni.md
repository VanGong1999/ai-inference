# 第 8 期：VeRL-Omni，多模态大语言模型也能强化学习！？

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（八）：veRL-Omni，多模态大语言模型也能强化学习！？** |
| 课件英文标题 | Introduction to VeRL-Omni（VeRL-Omni Team） |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **37 分 08 秒**（2228 秒） |
| 上传日期 | **2026 年 6 月 27 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1qd7n6TEZk |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1c3LkPY90cLqg7g1hCa2_ll6hsJXOv7b4)。英文 34 页（末页「Terms」角标为 36，中间可能少导出了 1–2 页，以现有页为准） |
| 主讲 | 开场自称 **黄永强**，华为香港研究所，组里做多模态推理与多模态 RL，主要项目是 **vLLM-Omni** 和 **VeRL-Omni**。结束时主持转写有「永夏 / 伟涵」等叫法，**以开场自称为准** |
| 主持 | **汪志鹏** |
| 仓库与文档 | [github.com/verl-project/verl-omni](https://github.com/verl-project/verl-omni)；博客 [vllm.ai/blog/2026-05-14-verl-omni](https://vllm.ai/blog/2026-05-14-verl-omni)；文档 [verl-omni.readthedocs.io](https://verl-omni.readthedocs.io/en/latest/)；Rollout Correction 说明见 [algo/rollout_correction.html](https://verl-omni.readthedocs.io/en/latest/algo/rollout_correction.html) |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面整理，并用官方课件核对架构名、算法名、配置字段和数字。转写对 VeRL-Omni、FlowGRPO、vLLM-Omni、BAGEL、SDE/ODE 等经常听错，下文已按课件改正。
- 时间戳为 `[时:分:秒]`。关键图解已复制到 `slides/08_ppt_XX.jpg`。纯分节页、致谢页只简要带过。

## 这一讲先要认识的术语

- **VeRL-Omni**：在 **VeRL**（及它的 HybridFlow 控制面）上扩展出来的多模态 RL 训练框架，面向扩散模型与 Omni 模型；rollout 后端主要是 **vLLM-Omni**。
- **FlowGRPO** 及其变体（MixGRPO、DanceGRPO 等）：把 GRPO 一类优势学习用到扩散 / 流匹配的轨迹上。
- **SDE / ODE 采样**：确定性的 ODE 去噪没有探索；把 ODE 改成 **SDE**，在去噪步里注入高斯噪声，才能得到多样的 rollout 轨迹。
- **Rollout Correction**：跳过用训练图重算 old log-prob 的昂贵一步，直接复用 rollout 侧的 log-prob，再用 **IS（重要性采样）+ RS（拒绝采样）** 控制两边计算图不一致带来的漂移。
- **Step-wise Continuous Batching**：按去噪步、把相同 latent 形状的请求动态拼 batch，而不是等整条轨迹结束。
- **Async Reward**：样本一生成完就流给奖励进程，不必等整个 batch 的 rollout 全部结束再打分。

![标题页](../slides/08_ppt_01.webp)

*官方课件第 1 页。Introduction to VeRL-Omni，页脚 VeRL-Omni \| vLLM-Omni。*

---

## 开场：目标、为什么要独立仓库 `[0:00:00]` – `[0:01:29]`

黄永强先做自我介绍，然后直接讲背景：VeRL-Omni 是 **基于 VeRL 和 vLLM-Omni 构建的**。早期多模态 RL 直接做在主仓里，但扩散生成这块迭代很快，在主仓做 CI、PR review 和合入会偏慢，于是拆成独立仓库。目标是做一个 **好用、训练稳定、性能也好** 的框架，把多模态生成和「理解 + 生成」统一起来，主要面向扩散类模型和 Omni 类模型。`[0:00:00]`–`[0:01:29]`

![目标](../slides/08_ppt_02.webp)

*官方课件第 2 页。Our Goal：Build the **fastest** and **easiest-to-use** open-source **Multimodal RL** training framework for diffusion & omni models。*

---

## 第 1 章 总览：架构、模型、算法与速度 `[0:01:29]` – `[0:07:20]`

![VeRL-Omni 总览](../slides/08_ppt_03.webp)

*官方课件第 3 页。*

一层一层看这张图（也是后面细讲的主线）：

- 最上面是 **Diffusion / Omni 的 RL Trainer**（verl-omni）：**FlowGRPO**（On Policy / Async）、**Omni-PPO**（On Policy / Async）、**DPO**（Online / Offline）。
- 中间是训练系统（**verl × verl-omni**）：**Actor Engine**（Diffusers FSDP2、VeOmni、Megatron）负责策略更新，经 TransferQueue / RPC 与数据样本交互，并向 rollout 侧 **Update Weights**。
- 下面是多模态生成与奖励层：**Rollout Engine** 是 **vLLM-Omni（vLLM）**，生成 trajectories；**Reward Engine** 打 Visual / Audio 等分，再把轨迹和反馈送回去。

右侧 Key Features（与口播一致）：

- **高效多模态 rollout**：用 vLLM-Omni 做高吞吐异步生成（DiT、unified、omni 流水线）。
- **模块化训练后端**：可切换 **FSDP2** 和 **VeOmni**，并行可组合（DP / SP / TP）。口播还提到：想尽量跟 Hugging Face Diffusers 计算图保持一致时用 Diffusers 后端；更大规模训练倾向 VeOmni。`[0:03:29]`–`[0:04:26]`
- **灵活的奖励服务**：支持多奖励（HPSv3、GenRM-OCR、UnifiedReward 等）、HTTP scorer，以及 **异步 reward**，与 rollout 阶段重叠。
- **稳定且快的扩散训练**：Rollout Correction、确定性 RL；在 **Qwen-Image** 上，端到端吞吐比基于 Diffusers 的 FlowGRPO 大约高 **20%**。`[0:04:26]`–`[0:04:54]`
- **硬件**：NVIDIA GPU 和昇腾 NPU。

![支持的模型与算法](../slides/08_ppt_04.webp)

*官方课件第 4 页。三大类模型对上同一组 RL 算法。*

- **扩散生成模型**：Qwen-Image、Flux、Wan2.2、SD3.5
- **统一多模态理解 + 生成**：BAGEL
- **Omni 模态模型**：Qwen3-Omni

算法圈里包括 **FlowGRPO、MixGRPO、DiffusionNFT、DanceGRPO、GSPO、GRPO-Guard、DPO**。口播说已超过 6 种。`[0:05:24]`–`[0:05:53]`

![同样收敛，训得更快](../slides/08_ppt_05.webp)

*官方课件第 5 页。左侧单步耗时：flowgrpo+diffusers **190s**，verl-omni+vllm-omni **152s**。右侧是验证奖励曲线（`val-core/flow_grpo/ocr/reward/mean@1`），在收敛形态接近的同时把步时压下来。得益于：Async Reward（计算重叠）、Step-wise Continuous Batching（更大吞吐）、Rollout Correction（bypass 模式）、FA3、FSDP2。* `[0:05:53]`–`[0:06:19]`

他致谢社区 issue、讨论和 PR，点名包括汪志鹏以及华为之外的同学（转写有「郑渊」「庆安」等，课件只展示了 Contributors 头像，不以转写为人名依据）。`[0:06:27]`–`[0:06:50]`

---

## 第 2 章 多模态模型怎么变，RL 流程哪里和 LLM 不一样 `[0:06:53]` – `[0:18:29]`

![从文本 LLM 走向多模态](../slides/08_ppt_08.webp)

*官方课件第 8 页。基础设施要从「文本进、文本出」演进到文本 / 图像 / 音频 / 视频，以及 AR 与非 AR（DiT）混用的异构输出。三类骨干：*

- **Omni-modality LM**：骨干 **AR + DiT**。模型如 Qwen3-Omni。任务 any-to-any。图里是 Encoders → Thinker（AR）→ Talker（AR）→ Vocoder（DiT）出音频。
- **Diffusion Generator**：骨干 **MM Enc + DiT + Dec**。模型如 Qwen-Image、Wan2.2。任务 t2i、t2v、i2i 等。文本 / 图像编码后进入 N-step Sampling 的 DiT，再经 VAE Decoder。
- **Unified MM Und. & Gen.**：骨干 **AR + Spec. Gen.（Rectified Flow）**。模型如 BAGEL、HYI 3.0。理解专家（AR）通过 KV 把条件交给生成专家。任务 t2i、i2i、i2t 等。

![多模态生成模型的 RL 工作流](../slides/08_ppt_09.webp)

*官方课件第 9 页。同一个宏循环：Rollout → Evaluate → Update，模型不同只换适配器。*

1. **Generate**：策略模型按任务 batch 生成图像 / 视频 / 音频，每个任务出 **G 个候选**。
2. **Score**：Reward / Scorer Pool（VLM 评判、规则奖励、人类偏好、HTTP scorer）打成标量。
3. **Advantage**：组内归一化，构造偏好，估计优势。
4. **Optimize**：更新 actor，可选 KL 锚定到 reference / 旧策略。
5. **Sync**：把新权重刷回 rollout。

和纯文本 RL 的最大差别在 **奖励计算**：文本侧常用规则或轻量文本评估；扩散侧必须给同一条 prompt 生成一组图，再用 VLM 问「美不美、跟 prompt 语义是否匹配」，或用人类偏好模型、OCR 模型去打文本渲染是否准确。这些奖励 **payload 更重**。`[0:08:40]`–`[0:10:08]`

现场问答：文本可以用 temperature 增加多样性，图像怎么多样化？原论文路径是把 **ODE 改成 SDE**——去噪时注入高斯噪声，使相邻 latent 的转移变成随机（均值仍接近原来的 ODE）。风格多样性还可以靠改写 / 放宽 prompt。`[0:10:09]`–`[0:12:06]`

业务上谁需要图像生成 RL？汪志鹏和主讲的共识是：图像生成后训练几乎都会有 RL 这一步，逻辑和文本一样——用探索找到更接近人类期望的路径。例如 Qwen-Image 最后阶段用了 FlowGRPO；近期有的模型后训练至少用了多种 RL（口播提到 GSPO 以及内部自研算法，具体名字转写不稳）。SFT 主要拟合训练分布，**引入 RL 才能按业务直接对齐**，比如 PPT 场景特别在乎文字渲染，就可以设 OCR 类奖励去加强这一项。`[0:12:07]`–`[0:14:30]`

![LLM RL vs Diffusion RL](../slides/08_ppt_10.webp)

*官方课件第 10 页。*

| | LLM RL | Diffusion RL |
| --- | --- | --- |
| 用例 | 文本生成、推理、编码 | 指令遵循的多模态生成 |
| Rollout 采样 | AR token 解码 + KV cache，L 个 token，logP | 隐空间多步扩散（可加 SDE），长度为 T 的轨迹（timesteps、latents、emb、logP） |
| 序列长度 | 可变，有长尾解码气泡 | **大多固定**（latent 尺寸确定后输出也可预知，负载更好分） |
| Rollout 后端 | vLLM | **vLLM-Omni** |
| 优势算法 | PPO、GRPO、DPO | FlowGRPO、Diffusion DPO、DiffusionNFT |
| 奖励 | 规则、文本打分（payload 轻） | 偏好模型、视觉 / 音频 VLM（**payload 重**） |
| Actor 训练 | 固定 token 序列 → 逐 token logP → 一条序列一次 PG | 固定 latent 轨迹 → 逐步 logP → **多步 PG**（T_SDE 次前向 / 反向） |

训练时不会把推理常用的 30 或 50 步全部拿来反传，一般只截一段，由 **T_SDE / SDE window** 决定——例如前两步走随机 SDE、后面走确定 ODE，log-prob 只算前两步。这些步目前是连续的。`[0:16:01]`–`[0:16:59]`

TTS 当时还没支持，已经写进 Q3，欢迎参与（模型小、训练成本低）；Reward Serving 也可以调外部 **HTTP API**。`[0:16:59]`–`[0:18:29]`

---

## 第 3 章 为什么站在 VeRL 上，以及扩散 RL 怎么拆引擎 `[0:18:29]` – `[0:20:52]`

![为何基于 VeRL：复用 HybridFlow](../slides/08_ppt_11.webp)

*官方课件第 11 页。VeRL 给 VeRL-Omni 一块可复用的 RL 控制面，多模态侧就能把精力放在模型、rollout、奖励和稳定性上。*

HybridFlow 是 **单控制器编排 + SPMD 分布式引擎**：算法核心（DPO / PPO / GRPO 等）写在很少的代码里；Actor / rollout / reward 作为分布式 worker 组跑在同一套训练循环下；还有权重同步、offload、切换训练与生成时的切分，以及 FSDP / FSDP2 / Megatron / VeOmni / vLLM / SGLang / vLLM-Omni 等插件后端。宏循环对 LLM RL 和 Diffusion RL 是同一条：Prompt → Rollout → Reward → Advantage → Actor update → Weight sync。

![VeRL-Omni 里的扩散 RL 架构](../slides/08_ppt_12.webp)

*官方课件第 12 页。左侧编排是 Ray + FlowGRPO Trainer 的四步：Generate → Evaluate → Update → Weight Sync。右侧三块引擎：*

- **Rollout Proxy & Serving**（偏橙色，vLLM-Omni）：`DiffusionAgentLoopWorker` 经 HTTP 打到 `vLLMOmniHttpServer`，再经 ZMQ 到 `DiffusionEngine`（CustomPipeline、DiffusionLoRAManager）。权重通过 `BucketedWeightReceiver` 做 add_lora / load_weights。
- **Async Reward Serving**：`RewardLoopWorker`（VisualRewardManager）打到单独资源池上的 vLLM Server（如 Qwen-VL）。
- **Actor Training**：`ActorRolloutRefWorker` 调 DiffusersFSDPEngine / VeOmni（SDE 调度、DiT、LoRA、Loss、Optimizer），再经 `BucketedWeightSender` 把权重送回。

口播强调：rollout 与 actor **可以共卡**，权重同步走 **ZMQ IPC**，避免走磁盘。奖励支持同步（等整个 training batch 完成）和异步（每生成一个样本就流式打分）。页脚写明的 rollout 优化：**内存里热加载 LoRA 权重**、可动态重建扩散 pipeline 以返回 RL 所需的 latent 状态、以及 vLLM-Omni 的高吞吐异步服务。`[0:18:59]`–`[0:20:23]`

![模块从哪来](../slides/08_ppt_13.webp)

*官方课件第 13 页。颜色：蓝 = 从 VeRL 引入，黄 = 修改，绿 = 新建。单控制器上有 On Policy FlowGRPO（Sync-Colocated）、Fully Async FlowGRPO、Diffusion DPO 等；训练引擎有 Diffusers FSDP2、VeOmni、Megatron-Core；rollout 有 AgentLoop / DiffusionSingleTurn / ToolAgent，以及 vLLM、vLLM-Omni；奖励有 VisualRewardManager、MultiRewardLoop。底层是 TransferQueue / Ray RPC 和 CheckPointEngine（broadcast / p2p）。*

---

## 第 4 章 三项系统优化：训练后端、Rollout、Correction、异步奖励 `[0:20:23]` – `[0:28:11]`

### 可切换的训练后端与二维 mesh

![模块化训练后端](../slides/08_ppt_14.webp)

*官方课件第 14 页。同一个 FlowGRPO trainer，可按模型家族和规模切换 actor / reference 引擎。*

- **Diffusers FSDP / FSDP2**：适合 Hugging Face Diffusers 原生模型，复用 pipeline、scheduler、预训练组件和默认 `dp_diffusion` schema。
- **VeOmni Engine**：面向大规模多模态 / Omni，带 VeOmni 风格的 FSDP2、offload、checkpoint 和原生模型结构。
- **切换面（Hydra）**：例如 `actor.fsdp_config.*` 对 Diffusers，`actor.veomni_config.*` 对 VeOmni；`engine=diffusion` / `model_engine=veomni_diffusion`。
- 二维训练 mesh：行是 **DP replica**，列是 **SP rank**。例如 SP=2 表示每个 DP 副本用两张卡切序列维；有效 DP = 总卡数 / SP。FSDP 在正交的 shard mesh 上切模型状态。Rollout 的 TP、奖励的 TP 跑在各自的 worker 上，**不改变 actor 的 SP/DP 布局**。
- 内核：优先 FA3，否则回退 SDPA；昇腾配方用 `_native_npu`。

口播：Diffusers 后端能覆盖该库里的大部分图像 / 视频生成模型；并行上验证较多的是 **序列并行、DP 以及二者混合**。`[0:20:53]`–`[0:21:23]`

### 扩散感知路由 + 逐步连续组 batch

![按 routing_key 做粘滞路由和 Embedding 缓存](../slides/08_ppt_15.webp)

*官方课件第 15 页。与上游按 unique `request_id` 做 GlobalRequestLoadBalancer 不同，他们的 ConfigurableRequestLoadBalancer 按共享的 **routing_key / uid**（例如同一个 prompt）路由。同一 uid 粘到同一 replica，该 replica 本地缓存 embedding，提高命中；新 key 再按 least-loaded 分配。扩散输出长度固定，没有 LLM 那种长尾气泡，把同一请求放到同一张卡上可以省掉重复的条件计算。* `[0:21:23]`–`[0:22:20]`

![逐步连续组 batch](../slides/08_ppt_16.webp)

*官方课件第 16 页。请求异步到达后，调度器按 **相同 shape / 相同 CFG** 挑选兼容请求组成下一步的 batch（图例把 A、C、D 先跑，B 稍晚完成），结果可以乱序返回。页上写 **rollout 生成时间降低 20–25%**；与上一页的路由合起来，口播给出对 rollout 吞吐大约 **20%** 的提升。链路是：异步到达 → 动态组 batch → 更大的有效 DiT batch → 更高 GPU / MFU 利用率。* `[0:22:22]`–`[0:22:48]`

### Rollout Correction：省掉 15% 的 old-logp 重算

![扩散 Rollout Correction](../slides/08_ppt_17.webp)

*官方课件第 17 页。*

基线 FlowGRPO 每一步要算三路 logP：① rollout 时旧权重的 logP；② 用 **训练图** 再算一遍旧权重的 old logP；③ 训练图 + 新权重的 current logP。每路都是多步去噪，很贵。中间那步大约吃掉 **15% 的 step time**。

**Bypass + correction**：直接把 rollout 的 log-prob 当作 old log-prob，再算 PPO ratio，用 **RS mask** 丢掉漂移过大的样本，再算 loss。问题来自 rollout 后端和训练图在内核 / 精度上的差异；IS 做诊断，RS 限制漂移。

页上验证奖励：rollout corr 约 **0.966**，baseline 约 **0.94**；口播对应的耗时大约从 **每步 420 秒降到 400 秒**，收敛曲线没有明显变差。`[0:22:49]`–`[0:24:47]`

（公式以课件为准，这里按画面记录要点：IS 比 \(\rho_t=\pi_\text{old}/\pi_\text{rollout}\) 用来纠正「rollout→old」的漂移；PPO 比 \(r_t(\theta)=\pi_\theta/\pi_\text{old}\) 纠正「old→current」。`IS: w=clamp(exp(old_logp-rollout_logp), threshold)`；`RS: mask=1[log-ratio inside accepted band]`；bypass 时 `old_log_probs=rollout_log_probs`。）

![数学细节](../slides/08_ppt_18.webp)

*官方课件第 18 页。配置 `loss_type="ppo_clip"`（bypass 模式默认）。损失为带权重 \(w_t\) 的 PPO-clip；\(\epsilon\) 一般 0.2。bypass / 纯 IS 下 \(\rho_t=\pi_\theta(a_t|s_t)/\pi_\text{rollout}(a_t|s_t)\)。序列级 IS 权重是各步 \(\rho_t\) 的乘积再与 \(C_\text{IS}\) 取 min，并广播到所有 token；\(\rho(\tau)>C\) 的序列直接 **拒绝（mask）而不是 clip。***

### 奖励接口与异步打分

![奖励接口](../slides/08_ppt_19.webp)

*官方课件第 19 页。统一的 Reward Manager 把生成的图像 / 视频分发给本地函数、托管的 VLM、HTTP scorer，或做加权多奖励。*

| 组别 | 支持的奖励 |
| --- | --- |
| Rule / function | JPEG 可压缩性 / 不可压缩性 |
| Generative VLM | 用 Qwen-VL / Qwen3-VL 做法官的 OCR 准确率 |
| Preference model | UnifiedReward 2.0；HPSv3 人类偏好 |
| External HTTP scorer | PaddleOCR；GenEval；aesthetic；CLIP；自定义服务 |
| Multi-reward 聚合 | 加权组合，如 OCR + JPEG、偏好 + 规则 |

代码锚点在 `VisualRewardManager`、`MultiVisualRewardManager`，以及 `verl_omni/utils/reward_score/*`。

![异步 Reward Serving](../slides/08_ppt_20.webp)

*官方课件第 20 页。左边：按样本做 rollout，完成后立即流到 RewardLoop workers，奖励用独立 GPU 池；**整个已打分的 batch 到齐后才更新 actor**，以保持 on-policy。右边对比：同步模式下必须等最慢的那条 rollout 结束才能开始整批打分；异步模式下打分时间被藏在后续 rollout 下面。加速幅度取决于奖励时延、batch / worker 比、奖励容量和 GPU 分配。* `[0:24:47]`–`[0:26:13]`

有人问一个模型能否同时挂多个 LoRA、服务不同业务：引擎个数可以在配置里调（例如卡够、模型不太大时一卡一个实例），但 **同时训练多个 LoRA 当时还没做**，有数据中心级需求可以写进 Q3。另有人问某类卡的支持（转写像「B 卡」，可能指 AMD 等，课件未写），当时回答还不支持。`[0:26:13]`–`[0:27:41]`

### 规模与昇腾

![分布式训练规模](../slides/08_ppt_21.webp)

*官方课件第 21 页。在 64 卡 H100 上做中等规模验证（口播「六十四卡」被转写成「六卡」，以表格为准）。VeOmni 与 FSDP1 都是 64 卡 actor、64 卡 rollout、同步奖励（0 张异步奖励卡），batch size 32，每条 prompt 16 张图。吞吐 0.079 vs 0.077 images/GPU/s，步时 100s vs 105s。口播说收敛接近，VeOmni 大约有 **2%** 的性能优势。验证曲线 `val-core/flow_grpo/ocr/reward/mean@1` 两者走势接近，后期 VeOmni 到约 0.937，FSDP1 约 0.883。*

![昇腾 NPU 支持](../slides/08_ppt_22.webp)

*官方课件第 22 页。在 Atlas A2/A3 上，借助 vLLM-Ascend 和 PyTorch NPU 做扩散 / Omni 的端到端 RL。支持 Qwen-Image、Qwen3-Omni 以及 FlowGRPO 等算法，并叠 embedding 缓存、逐步连续组 batch、异步奖励等。表中：QwenImage 的 FlowGRPO/MixGRPO/DiffusionNFT/DPO 等、SD3.5 DPO、BAGEL Flow-GRPO、Qwen3-Omni GSPO、多机训练、逐步连续组 batch、异步奖励为已支持；Wan2.2 DanceGRPO、LTX 2.3、rollout 侧 Embed Caching 为 WIP；Qwen3-TTS、完全异步训练、Profiling 为 Plan。底层是 PyTorch NPU + CANN，计划再加 MindSpeed-MM、Hyper Parallel 等。* `[0:27:41]`–`[0:28:34]`

国产 / 昇腾支持程度：他觉得可以做到接近 GPU 的 Day-0 / 很快跟随——例如 GPU 支持 BAGEL 之后，**大约一周内 NPU 也能训起来**，对应加速特性也基本能跟上。`[0:34:00]`–`[0:34:58]`

---

## 第 5 章 训练配方与效果 `[0:28:35]` – `[0:34:00]`

### Recipe 01：Qwen-Image × FlowGRPO

![FlowGRPO 算法流](../slides/08_ppt_24.webp)

*官方课件第 24 页。① **SDE rollout**：每条 prompt 用随机采样展开 G 条轨迹，并暴露逐步 log-prob。② **组优势**：奖励模型给每张图打分，在同一 prompt 组内归一化，没有 value 网络。③ **Clip 更新**：逐步似然比相对优势做 PPO-clip，只对策略反传。④ **KL 锚定**：逐步高斯 KL 把预测均值钉在冻结的 reference 上，限制漂移。目标形式：`L = -E[min(ρÂ, clip(ρ, 1-ε, 1+ε)Â)] + β KL(π_θ ∥ π_ref)`，其中 `ρ = exp(log π_θ - log π_old)`，`Â = (r-μ_G)/(σ_G+ε)`。*

![关键配置与实现](../slides/08_ppt_25.webp)

*官方课件第 25 页。Hydra 关键覆盖（路径从 `actor_rollout_ref.*` 缩写）：`model.algorithm=flow_grpo`，`model.path=Qwen/Qwen-Image`，`rollout.name=vllm_omni`，`rollout.n=16`（每条 prompt 的样本数），`diffusion_loss.loss_mode=flow_grpo`，奖励模型 `Qwen/Qwen3-VL-8B`，奖励函数 `compute_score_ocr`，`data.train_batch_size=32`。实现登记在 `DIFFUSION_ALGOS.PY` 的 `compute_diffusion_loss_flow_grpo`：对优势做 clip，再算 `ratio=exp(lp-old_lp)`，取 unclipped 与 PPO-clipped 的 max 后取均值；组归一化优势是 `(r-mean_g)/(std_g+eps)`。*

![OCR 效果：0.69 → 0.97](../slides/08_ppt_26.webp)

*官方课件第 26 页。用 Qwen3-VL 对图内文字打分。120 步后 OCR reward 到 **0.97**，相对起点 **0.69 提高 0.28**。「Hidden Trail」「Equal Rights for Robots」等例子里文字明显更清晰，画面美观度没有明显变差。曲线是 `val-core/flow_grpo/ocr/reward/mean@1`。可到 W&B 浏览逐步出图：[wandb.ai/andyzhou/VeRL-Omni-demo/runs/8p8y9olb](https://wandb.ai/andyzhou/VeRL-Omni-demo/runs/8p8y9olb)。洞察：靠 RL 后训练得到与指令一致的文字渲染。* `[0:28:35]`–`[0:30:00]`

### Recipe 02：Qwen-Image × DiffusionNFT

![DiffusionNFT](../slides/08_ppt_27.webp)

*官方课件第 27 页。Reward-weighted flow matching。不构造 winner/loser 对，只用标量最优性奖励 \(r\in[0,1]\) 给每个样本加权。正 / 负策略是同一网络与其冻结 old adapter 的插值：`v_pos = β v_θ + (1-β) v_old`，`v_neg = (1+β) v_old - β v_θ`，再用 r 去加权两条 MSE。论文标注：Online Diffusion Reinforcement with Forward Process，2026 ICLR Oral。关键配置：`model.algorithm=diffusion_nft`，`sample_source=online`，`paired_preference=false`，`diffusion_loss.loss_mode=diffusion_nft`，`policy_state_adapters=['default','old']`。*

口播：同样到约 60 步，FlowGRPO 的奖励还在 0.8–0.9，**DiffusionNFT 已经平稳超过 0.9**，收敛明显更快；对收敛速度要求高时可以先试它。思路和 DPO 接近，所以配置里也借用了 DPO 的一些字段。`[0:30:00]`–`[0:31:30]`

### Recipe 03：Qwen-Image Online DPO

![在线 DPO](../slides/08_ppt_28.webp)

*官方课件第 28 页。当前策略在线采 K 个样本，按奖励取最好 / 最差组成一对，再相对冻结 reference 做 pairwise DPO：抬高 winner 的去噪似然、压低 loser。配置：`trainer_type=direct_preference`，`sample_source=online`，`paired_preference=true`，`diffusion_loss.loss_mode=dpo`，`dpo_beta=100.0`。实现里用去噪误差 gap 做 Bradley-Terry。W&B：[wandb.ai/didan/online_dpo/runs/rjs49mnd](https://wandb.ai/didan/online_dpo/runs/rjs49mnd)。「Equal Rights for Robots」从 step 0 到 60 的文字渲染同样变清晰。收敛也比较稳。* `[0:31:31]`–`[0:32:30]`

### Recipe 05：Qwen3-Omni × GSPO

![Qwen3-Omni 只训 Thinker](../slides/08_ppt_29.webp)

*官方课件第 29 页。配置指向 `qwen3_omni_thinker_only.yaml`。关键字段：`engine_args.model_stage=thinker`，`model_arch=Qwen3OmniMoeThinkerForConditionalGeneration`，`worker_type=ar`（不再是 diffusion），`scheduler_cls=...OmniARScheduler`，`engine_output_type=text`。验证集是数学题，而 Qwen3-Omni 本身数学已经较强，所以奖励曲线比较平缓，收敛不如图像 OCR 那么陡。细节以仓库 README 为准。* `[0:32:00]`–`[0:33:30]`

（课件编号从 03 跳到 05，导出里未见单独的 Recipe 04 页。）

### BAGEL：给非 Diffusers 的 MoT 接同一套循环

![BAGEL FlowGRPO](../slides/08_ppt_30.webp)

*官方课件第 30 页。只要做薄适配，非 Diffusers 的 MoT 模型也能进同一套 rollout / reward / 训练循环：Dataset adapter（OCR parquet 里带 BAGEL tokenizer 格式的 `bagel_prompt_ids`）；Training adapter（`DiffusionModelBase.register` 包 `BagelForTraining`，准备 token ids、latent 位置、timesteps、CFG）；Rollout adapter（扩展 `BagelPipeline`，带 SDE scheduler、轨迹和 log-prob）；公共 RL 循环仍是 vLLM-Omni rollout → OCR reward → FlowGRPO loss → LoRA actor 更新。Takeaway：**先适配模型输入和 rollout log-prob，然后复用整套 VeRL-Omni RL 栈。** 验证奖励大约 30 步就比较平稳，但口播说 BAGEL 比 FlowGRPO 更难调。W&B：[wandb.ai/mikecheung/flow_grpo_open/runs/m3nxwrmf](https://wandb.ai/mikecheung/flow_grpo_open/runs/m3nxwrmf)。* `[0:33:30]`–`[0:34:00]`

---

## 第 6 章 路线图、入口与术语表 `[0:34:59]` – `[0:37:08]`

![后续路线](../slides/08_ppt_31.webp)

*官方课件第 31 页（角标 32）。四块：*

- **稳定性**：确定性 RL（可复现的 rollout / reward / actor）；进一步对齐 trainer 与 rollout 引擎（训推一致性）。这对研究里「两次实验要能对上」很有帮助。
- **更广的模型与算法**：Qwen-Image-Edit、LTX2.3；统一模型 HYImage 3.0 / Lance-3B（AR+DiT）；Qwen3-Omni 的 DPO 以及混合模态。
- **效率**：更大规模部署；扩散 / Omni 的完全异步流水线（actor-rollout-reward）；与 vLLM-Omni 共同优化更快的 rollout（动态组 batch 等）；高效多奖励服务。口播特别提到给 Qwen3-Omni 做全异步，吞吐会有明显提升。
- **易用性**：CI/CD、标准收敛与性能监控、更广硬件（GPU/NPU 等）、文档和教程。`[0:34:59]`–`[0:35:58]`

![社群入口](../slides/08_ppt_32.webp)

*官方课件第 32 页（角标 33）。GitHub、博客、文档、Slack。微信群二维码会过期（不是企业微信），请到仓库主页看每周更新的码，再决定是否加群。* `[0:35:58]`–`[0:36:57]`

汪志鹏预告接下来几周的官方直播仍会围绕 RL。`[0:36:28]`–`[0:37:08]`

![FlowGRPO 术语表](../slides/08_ppt_34.webp)

*官方课件末页（角标 36）。建议和正文对照着读，这里只记最容易混的几条：*

- **Sample / episode**：一次 rollout，从 prompt 经去噪链到图像，含整条 latent 轨迹。
- **State \(s_t\)**：第 t 步的 latent，加上 prompt embedding、timestep 等条件——「模型在这一去噪步看见什么」。
- **Action \(a_t\)**：从 \(z_t\) 到链上下一个 latent 的 SDE 转移（不是某个 token，也不是某个像素）。
- **Rollout logP / Old logP / Current logP**：分别是采样时 vLLM-Omni 给出的、在 FSDP 训练图上重算的（bypass 时等于 rollout）、以及更新后 actor 的 logP。
- **Advantage**：同一 prompt 组内归一化后的奖励，通常 **broadcast 到每一个去噪步**。
- **IS ratio / RS mask**：衡量 rollout 引擎和训练引擎的漂移；过大的 log-ratio 把该步权重视为 0，不让不可靠转移进入梯度。

---

## 本期工程经验

- 多模态 RL 不要从零搭控制面：先复用 VeRL 的 HybridFlow（单控制器 + SPMD worker + 权重同步），把精力放在 rollout、奖励和稳定性。
- 扩散探索靠 **SDE**，不是靠 temperature；训练不要对全部 30/50 步反传，用 **SDE window** 只训前面几步随机段。
- 奖励是重 IO：VLM / OCR / 偏好模型要单独成池；**异步流式打分** 才能把时延藏在后续 rollout 下面，同时又等齐整个 batch 再更新，保持 on-policy。
- 吞吐三件套：按 prompt uid **粘滞路由 + 本地 embedding 缓存**、按步 **连续组 batch**、以及 **Rollout Correction**（复用 rollout logP，用 IS/RS 丢掉漂移过大的样本）。前两项大约能给 rollout 20% 左右，Correction 可去掉约 15% 的 old-logp 重算。
- 新模型不必重写训练栈：像 BAGEL 那样适配 dataset / training / rollout 三层，就能接到同一条 FlowGRPO 循环。
- 算法怎么选：要文字渲染用 FlowGRPO + Qwen3-VL OCR；要更快收敛可先试 DiffusionNFT；要偏好对齐走 Online DPO。BAGEL 比标准 FlowGRPO 更难调。
- 多 LoRA 同时训、TTS、部分国产 / 非 NVIDIA 路径当时还在 Q3 或未支持，不要默认已经能用。
- 看收敛不要只看曲线：用 W&B 逐步翻图，才能判断文字是否真的变清晰、画面有没有崩。

## 本期重点回顾

1. VeRL-Omni 是面向扩散与 Omni 模型的开源多模态 RL 框架，建立在 VeRL + vLLM-Omni 上，目标是又快又容易用。
2. 宏循环仍是生成 → 打分 → 优势 → 更新 → 同步；与 LLM RL 的关键差别是 **固定长度的多步 latent 轨迹** 和 **很重的视觉奖励**。
3. 系统上靠可切换的 FSDP2 / VeOmni、扩散感知路由、逐步连续组 batch、Rollout Correction 和异步奖励，在 Qwen-Image 上相对 diffusers 基线大约 **20%** 的端到端吞吐，单步从 190s 降到 152s。
4. 配方已经覆盖 FlowGRPO（OCR 0.69→0.97）、更快收敛的 DiffusionNFT、Online DPO、Qwen3-Omni 的 GSPO（只训 Thinker）以及 BAGEL 的薄适配接入。
5. 硬件上 NVIDIA 与昇腾都在做；路线图的重点是确定性 / 训推一致、全异步流水线和更广的模型与 CI。
