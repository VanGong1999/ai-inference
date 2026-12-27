# 第 16 期：基于 VeRL-Omni 的 MiniMax-H3 RL 后训练实践

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十六）：基于VeRL-Omni的MiniMax-H3 RL后训练实践** |
| 课件标题 | 基于 VeRL-Omni 的 MiniMax-H3 后训练 RL 实践 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 03 分 29 秒**（3809 秒） |
| 上传日期 | **2026 年 9 月 12 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1skYQ63EPW |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/1TQ0_KQlOd8pVyYIi6SDDeItpBQ5TiVKE)。21 页（含附录），已复制为 `slides/16_ppt_01.jpg`–`21.jpg`。课件内含较完整的演讲备忘。 |
| 主讲 | **冯志勇**（VeRL-Omni Team，课件署名 @NancyFyong） |
| 主持 | **汪志鹏** |
| 相关链接 | 代码 [github.com/verl-project/verl-omni](https://github.com/verl-project/verl-omni)；介绍 [vllm.ai/blog/2026-05-14-verl-omni](https://vllm.ai/blog/2026-05-14-verl-omni)；文档 [verl-omni.readthedocs.io](https://verl-omni.readthedocs.io/en/latest/) |

## 字幕与课堂情况

- 本笔记对照 **官方 21 页课件及其演讲备忘** 与 **SenseVoice 转写**（`raw/transcripts/16_BV1skYQ63EPW.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:04 CST）整理。该期视频目录没有分章，正文按课件结构划分，并按口播补了时间戳和现场问答。
- 转写对专名、英文缩写不稳定（VeRL-Omni、vLLM-Omni、DiffusionNFT、DMD、ETP、FastH3 等），正文一律按课件纠正。人名按口播尽量保留，听不清的标明。不编造课件和口播之外的内容。
- 主讲 **冯志勇** 自称哈尔滨工业大学研二学生，在 VeRL-Omni 社区帮忙集成视频模型和扩散模型；主持仍是 **汪志鹏**。结尾预告下周同一时间继续分享，回放与课件会后上传。

## 这一讲先要认识的术语

- **Diffusion RL / FlowGRPO / DiffusionNFT**：在潜空间的多步扩散（或 flow）轨迹上做强化学习，而不是在 token 序列上做。DiffusionNFT 是 2026 ICLR Oral，用标量 reward 加权隐式正负 flow-matching，不构造 winner/loser 对。
- **T2VA / FL2VA / Ref2VA**：从文本生成音视频；带首帧或首末帧条件的生成；以及更多参考输入的生成。后两者的 condition latent **不参与 NFT loss**。
- **t_h3 = 1 − sigma**：H3 用的是 data-progress 时间，通用 scheduler 用的是 noise-level 时间，两者方向相反，velocity 也要一起翻转。
- **old adapter / default adapter**：rollout 走冻结的 old policy；actor 训练的是 default LoRA，再按日程把 default 更新成下一轮的 old policy。
- **TransferQueue**：训练系统和 rollout / reward 之间的零拷贝数据通道。

![标题页](../slides/16_ppt_01.webp)

*官方课件第 1 页。重点不在重讲 H3 论文，而在工程集成：怎么接到 VeRL-Omni 和 vLLM-Omni rollout，怎么做 DiffusionNFT 或 FlowGRPO，以及最容易踩的坑。*

`[0:00:00]` 起冯志勇自我介绍并进入主题：今天讲社区团队基于 MiniMax-H3 的后训练实践。口播把仓库目标说成「更快、更好用的开源扩散 / 多模态 RL 框架」，随后对照 LLM RL 与 Diffusion RL 的差异（见第 3 页），再讲框架分层：训练引擎主要用 **FSDP2** 和 **vLLM-Omni**，后续还会接 Megatron 以提高吞吐；权重同步到 rollout；传输队列主要基于 **TransferQueue** 和 RPC（口播称 Transfer 一侧已完成大约 90%，用来加速数据搬运）。约 `[0:02:30]` 有同学问「里面现在支不支持某种模型」（具体型号转写不清），回答是 **暂时还不支持**。

---

## 第 1 章 为什么要有 VeRL-Omni `[课件 2–7 页，约 0:00 起]`

![目标](../slides/16_ppt_02.webp)

*官方课件第 2 页。*

目标是做成 **最快、最好用的开源多模态 RL 训练框架**，面向 diffusion 和 omni 模型。fastest 看的是端到端：rollout、reward、advantage、actor 反传、optimizer step，以及把权重同步回 rollout backend，任何一环慢整体都慢。easiest-to-use 是让不同模型、算法、reward backend 都能通过 adapter 和 recipe 接进来，而不用为每个模型重写一套训练系统。MiniMax-H3 是一次压力测试：它不是纯文本，也不是纯图片扩散，而是联合音视频生成，还带不同类型的 condition。

![LLM RL 与 Diffusion RL](../slides/16_ppt_03.webp)

*官方课件第 3 页。注意：Actor 一行在课件表格里左右对调书写，下面按备忘的对应关系整理。*

| | LLM RL | Diffusion RL |
| --- | --- | --- |
| 用途 | 文本生成、推理、代码 | 指令跟随的多模态生成 |
| Rollout | 自回归 token + KV cache | 潜空间多步扩散（可带 SDE），保留 T-step 轨迹（timesteps、latents、emb、logP） |
| 序列长度 | 可变，有长尾 decoding bubble | 多数情况下固定 |
| Backend | vLLM | **vLLM-Omni** |
| 算法 | PPO、GRPO、DPO | **FlowGRPO、Diffusion DPO、DiffusionNFT** |
| Reward | 规则或文本打分，payload 较小 | 偏好模型、视觉 / 音频 VLM，**payload 很大** |
| Actor | 固定 token 序列 → per-token logP → 一次 PG | 固定 latent 轨迹 → per-step logP → 多步 PG（多次前向 / 反向） |

结论：Diffusion RL 不是把 token 换成图片就结束。action、trajectory、reward payload 和 loss 都变了，数据接口和 rollout 接口必须重做。

![VeRL-Omni 总览](../slides/16_ppt_04.webp)

*官方课件第 4 页。*

上层是 Diffusion / Omni RL trainer（FlowGRPO、Omni-PPO、DPO 等，支持 on-policy、async、online / offline）。中间是训练系统：Actor Engine 可接 Diffusers、FSDP2、VeOmni、Megatron；TransferQueue 和 RPC 传 sample，并把更新后的权重送回 rollout。底层是多模态生成和打分：Rollout Engine 是 **vLLM-Omni**，Reward Engine 包含视觉和音频 reward。关键能力还有：

- 高吞吐异步 rollout，覆盖 DiT、unified、omni pipelines；
- 可选 FSDP2 / VeOmni，并行可组合 DP / SP / TP；
- 多 reward 服务（HPSv3、GenRM-OCR、UnifiedReward 等）、HTTP scorer，以及与 rollout 重叠的异步打分；
- rollout correction 与 deterministic RL；在 **Qwen-Image** 上，相对基于 diffusers 的 FlowGRPO，端到端吞吐约高 **20%**；
- 支持 NVIDIA GPU 和 Ascend NPU。

![模型与算法覆盖](../slides/16_ppt_05.webp)

*官方课件第 5 页。价值在于模型和算法解耦。*

模型侧包括 Diffusion（Qwen-Image / Edit、Boogu-Image、Wan2.2、Flux、SD3.5、LTX-2.3、**MiniMax-H3**）、统一理解+生成（如 BAGEL）、以及 omni（如 Qwen3-Omni）。算法侧有蒸馏（OPD、Multi-Teacher OPD）、RL（FlowGRPO、MixGRPO、DanceGRPO、GSPO、GRPO-Guard 等）和 Preference Align（DPO、Diffusion NFT）。H3 补的是联合音视频这一格。

![为什么需要 vLLM-Omni](../slides/16_ppt_06.webp)

*官方课件第 6 页。*

三类模型：Omni-modality LM（AR+DiT，如 Qwen3-Omni，any-to-any）；Unified MM 理解与生成（AR + 专门生成，如 BAGEL、HYI 3.0；备忘补充 BAGEL 用 MoT 两个 expert，HYI 3.0 的理解与生成 transformer 共享权重）；Diffusion Generator（多模态编码器 + DiT + Decoder，如 QwenImage、Wan2.2）。H3 落在这个趋势里：rollout 不能只做 token decoding，还要支持 diffusion step、latent 轨迹、condition embedding 和多模态产物传输。

![更快更稳的收敛](../slides/16_ppt_07.webp)

*官方课件第 7 页。图上有 SD3.5 和 Qwen-Image 的 step time 对比，以及 reward 上升曲线。*

系统优化对应不同瓶颈：**Async Reward** 与 rollout 重叠；**Step-wise Continuous Batching** 提高每步采样吞吐；**Rollout Correction** 修正 rollout 与训练偏差（页上还有 Bypass mode）；**FA3** 等高级 kernel；**FSDP2** 训练引擎；**TransferQueue** 零拷贝通信。多模态 RL 的速度是系统问题，不是单次模型调用问题。

---

### 开场附近的现场问答（约 `[0:07:50]` – `[0:17:57]`）

接入 H3 很快，口播感谢社区贡献者，点名 **永强哥、李当姐、麦克哥** 等（按口播记名，汉字以转写为准）。

- **FastH3 现在能做 RL 吗？** 主持先点出当前 H3 的一个大问题是 **指令跟随**。如果既能跑得快、又能跟得很好，会非常有价值；先把指令跟随做好，就已经接近能做出质量很好的长片。主讲同意。后文又补充：也可以先把 FastH3 融进底模再做 RL，或先 RL 再做 DMD 蒸馏，两条路都说得通；从方便角度看，**先融进底模再 RL** 可能更省事。有「翔哥」认为可行，推理时只要大约 **4 步** 就可以，但好像还没有大规模尝试过。
- 现场还提到有人用大约 **6000 条数据** 做蒸馏，质量和多样性可能都很关键。
- **有没有考虑 DMDR 这类「RL 和 DMD 一起做」的方案？** 弹幕有人补充 DMDR 的展开（转写像 distribution matching 一类，确切全称不确定）。主讲理解的当前设计是 **先做 RL，再接 DMD**：最简单的版本是一个 fake score 模型，再加 student 和 teacher，让 student 去拟合 teacher 的分布，**不需要回归损失，也不需要 GAN loss**。欢迎继续交流。
- **DMD 如果用 RL 后的数据，分布会不会有问题？** 他倾向于觉得问题不大：反正是让 student 去拟合 teacher；RL 之后的分布已经是 RL 后的效果。如果真出问题，更可能是 RL 本身效果不好。
- **千问那篇训练里说用 DMD 做（数学？）效果不好，怎么看？** 转写较糊，主讲这边不像非常熟悉那篇工作，没有给出硬结论，这里不引申。
- **有没有开源 DMD 训练数据的计划？** 现在已经有不少开源的 DMD 数据，缺的是 H3 官方团队自己那批。他们的 DMD 还只是初步阶段；做 RL 时用的是主流开源 RL / GRPO 流程和数据。主持补充了一个法律点：如果直接用 H3 生成数据做后训练，这些数据往往 **没办法开源**——有些司法辖区不允许用这类数据做蒸馏。

---

## 第 2 章 MiniMax-H3 是什么，以及训练闭环怎么接 `[课件 8–13 页，约 0:18 起]`

![H3 Pipeline](../slides/16_ppt_08.webp)

*官方课件第 8 页。后面所有坑都建立在这条 pipeline 上。*

1. **Condition encoding**：Text Prompt 走 H3 Encoder（图上是 Qwen2.5-VL-32B 第 1 到 53 层特征）；Visual Condition 走 Visual VAE，输入可以是 16×16×24 的 temporal causal patchify；Audio Condition 走 Audio VAE，立体声参考编成 **32 Hz 到 40 Hz** 的 token。
2. **Packed in-context sequence**：条件上下文里有 Visual Semantic Tokens、Text Tokens、Visual Ref. Latents、Audio Ref. Latents；生成目标是 Noisy Audio Latents 和 Noisy Video Latents。
3. **Unified generation**：H3 Omni Transformer，课件写 **33B dense、single stream、joint video-audio denoising**。一部分是模态特定的 input / output head 和 AdaLN，主体是 **shared DiT backbone × 50**，用单流 self-attention 和 FFN。
4. **Decode**：Visual VAE 出 RGB 帧，Audio VAE 出立体声波形，得到同步的视频+音频。

因此 prompt token IDs、condition rows、audio payload 和 latent layout 在 RL 里都不能随便改。

![贡献者致谢](../slides/16_ppt_09.webp)

*官方课件第 9 页。接入涉及 rollout / training adapter、reward 传输、LoRA 同步、TP、prompt token、Ref2VA 和测试文档，坑点来自真实 PR 和训练。*

![接入过程章节页](../slides/16_ppt_10.webp)

*官方课件第 10 页。接下来要回答：prompt 怎么进 rollout，音视频怎么打分，DiffusionNFT 的 loss 怎么构造，LoRA 怎么同步回 vLLM-Omni。*

![通用多模态 RL 闭环](../slides/16_ppt_11.webp)

*官方课件第 11 页。*

通用五步：**Generate → Score → Advantage → Optimize → Sync**。一个 task batch 进策略模型，为每个任务生成 G 个候选；Reward / Scorer Pool 可以是 VLM judge、规则、人工偏好或 HTTP scorer；再归一化 reward、估计 advantage，更新 actor（可带可选 KL 锚点），最后刷新 rollout 权重。落到代码顺序，通常是：reward 之后先重算 `old_log_prob`，若开 KL 再算 `ref_log_prob`，在 driver 上算 advantage，再 `update_actor`，最后 `update_weights` 同步回 vLLM-Omni。H3 的三个特殊点：Generate 返回的是视频和音频；Score 必须同时看到画面和声音；Optimize 要重建同一条扩散轨迹，所以 timestep、latent、prompt token IDs 和 condition 都得完整传回训练侧。

![MiniMax-H3 × DiffusionNFT](../slides/16_ppt_12.webp)

*官方课件第 12 页。论文：DiffusionNFT: Online Diffusion Reinforcement with Forward Process，2026 ICLR Oral。*

三个概念：

- **NO PAIRS**：每个样本一个标量最优性奖励 **r ∈ [0, 1]**，不构造 winner/loser。
- **IMPLICIT ±**：正负策略由当前网络和冻结的 old adapter 插值得到，不是两个独立模型。
- 关键配置：`model.algorithm=diffusion_nft`，`model.model_type=diffusion_nft_model`，`algorithm.sample_source=online`，`algorithm.paired_preference=false`，`diffusion_loss.loss_mode=diffusion_nft`，`model.policy_state_adapters=['default','old']`。

`diffusion_algos.py` 里的核心是：

```text
v_pos = beta * v_theta + (1 - beta) * v_old
v_neg = (1 + beta) * v_old - beta * v_theta
loss  = (r * mse(v_pos, v_target) + (1-r) * mse(v_neg, v_target)).mean()
```

`beta` 来自 `config.diffusion_loss.nft_beta`。高 reward 推向正方向，低 reward 推向负方向。对 H3 来说，`v_theta` / `v_old` / `v_target` 都依赖它自己的 timestep 和 velocity 约定；约定接错时 loss 仍有数值，优化方向却可能是反的。

![联合音视频生成与在线训练闭环](../slides/16_ppt_13.webp)

*官方课件第 13 页。T2VA 和 FL2VA 共享 reward、actor 和 LoRA-sync；task adapter 和 condition contract 不同。*

- 输入：T2VA 只进文本 prompt，并保留 **raw token IDs**。FL2VA 再加条件关键帧（首帧 0、末帧 -1，或首末帧都要）。条件帧对应的 condition latent 是固定的，**不参与 NFT loss**。
- Rollout：vLLM-Omni 上的 H3 old policy，CFG-Free，**t = 1 − sigma**，权重是 **fused QKV**。
- 输出：clean latents 给 actor 和数据契约；解码产物给 reward 和保存。视频是解码后的画面，音频是 **32 kHz**，最终导出 **AAC mp4，24 FPS，32 kHz**。备忘用红字强调：**audio 必须进入 extra_fields，否则 reward 可能看不到声音。**
- Reward：CLAP 评估 text→audio，ImageBind 评估 audio→video，再做成归一化的 `reward_prob`。
- 数据契约：clean latents、prompt embeddings 或 token IDs、train timesteps、latent meta；FL2VA 还要 condition images / latents 和固定 flags。Actor 只对 **非条件 video rows 和全部 audio rows** 算目标。训练在 Diffusers / FSDP2 上从 clean x0 做 forward noising 得到 xt，再用隐式正负 flow-matching；可训练的是 default LoRA，再按日程把 default 更新成下一轮 old policy。
- 验证曲线是 `val-aux/minimax_h3_t2av/reward/combined/mean@1`。样例 prompt：*Shows a man wearing a white shirt, brown apron, and a white hat standing in a pool filled with water.* 右侧对比 FL2VA 的 Step 0 与 Step 60。

---

口播在进入 H3 结构时再次感谢社区。联合音视频生成是「文本条件 → 共享 DiT → 两个 VAE decoder」这条路径（与第 8 页一致）。选用 DiffusionNFT 的一个口播理由是：他们在 T2V 上觉得 MiniMax 是一个很好的 RL 模型，相比之前用过的（口播点到 LTX 等），reward 分数涨得特别快。

约 `[0:27:09]` 讨论了一个现象：**哪怕不让它加声音，它也往往会自己加声音**；训练到大约 **60 步** 时，这一情况要好很多。有同学问这套权重现在能不能直接用，主讲说如果有需要，后面可以开源上去，也可以先试用一下它的画质能力。

---

## 第 3 章 三个会静默出错的坑，以及可复现配方 `[课件 14–16 页，约 0:28:06 起]`

![把失败写成明确契约](../slides/16_ppt_14.webp)

*官方课件第 14 页。副标题：在展示结果之前，先把每一个运行时失败变成明确契约。*

| 坑 | 修复 | 真正解决什么 |
| --- | --- | --- |
| **Timestep 约定不一致** | `t_h3 = 1 - sigma`；进通用 flow-matching loss 之前 **翻转 H3 velocity** | H3 用 data-progress time，通用 scheduler 用 noise-level time，方向相反 |
| **LoRA 对不齐** | 显式指定 **QKV、FC1、FC2** targets；对 all-linear 这种不安全写法 **直接 fail fast** | 只同步 rollout backend 真正能加载的权重 |
| **Prompt token 漂移** | 保留 **H3-native `input_ids`**，禁止中途 decode 再 re-tokenize | 训练必须使用和 rollout 完全相同的文本条件 |

这三件事的表面都很迷惑：timestep 错了，loss 仍有数字；LoRA 错了，adapter 仍能注册；prompt 漂了，文本仍能传入。Diffusers actor 里常见分离的 `to_q/to_k/to_v`，vLLM-Omni 为了吞吐会融成 `qkv_proj` 和 `fc1/fc2`——映射不对，表面上 adapter 在，rollout 却没用到正确增量。Prompt token 还参与多模态 packed layout；换 tokenizer、special token、空格或 Unicode 规范化，都可能让 ID 变掉。原则是：**原始 input_ids 是硬契约，异常就中止，不要静默错下去。**

![Recipes 章节页](../slides/16_ppt_15.webp)

*官方课件第 15 页。下面给出的是已经跑通的起点，不是唯一最优配置。*

![博客实验设置](../slides/16_ppt_16.webp)

*官方课件第 16 页。声明：验证的是端到端训练行为，不是新的 benchmark 纪录。*

- **数据**：DanceGRPO ConsisID，**27,815** 条英文 prompt。FL2VA 的条件图用 **FLUX.1-dev** 生成；seed **42**，划分 **27,687** 训练 / **128** 测试。
- **T2VA**：8 卡，**TP2**。训练 **256×384**，验证 **512×768、121 帧**。Rollout **n=16**，采样 **10** 步，验证 **40** 步。
- **FL2VA**：8 卡，**TP4**，**ETP（encoder TP）=4**（课件正文如此；演讲备忘有一处写成 8，以正文为准）。训练 **288×448**，验证 **576×928**。`NUM_FRAMES=96`，对齐到 **107** 帧。**LoRA rank 64、alpha 128**。
- Reward 组合 **CLAP + ImageBind AV**；**old policy 每两个 training step 更新一次**。

T2VA 和 FL2VA 配置不同，是因为输入条件和显存压力不同，不是随手填写。

---

口播把三个坑讲得更贴近实现（与第 14 页备忘一致，这里只补说法）：

1. H3 的时间轴和通用 scheduler 方向相反，漏掉 `t_h3 = 1 − sigma` 和 velocity 翻转，loss 仍可能有数，但方向是反的。
2. **HuggingFace / Diffusers 与 vLLM-Omni 的权重量不一样。** 例如一边没有把 QKV 打包，另一边为了更快会把 QKV 打包，必须写一套权重同步，把两边对齐，否则「看起来同步了、其实没上去」。TP 时 FFN 也常对不上：一边是完整的 FC，另一边切成两块，而且 **顺序是反的**，要按训练侧的布局把顺序改过来再送回去。
3. Prompt 如果 decode 后再 tokenize，特别是 MiniMax 这种有很多不同模态 token ID 的模型，很容易造成 **token 偏移**。做法是编码一次、把 `input_ids` 存下来，在训练侧直接使用。

配方数字以第 15–16 页为准。口播补充：这样大部分情况下可以在 **H20 / H100 这类 80GB** 卡上用起来。

### 配方与运行时问答（约 `[0:33:23]` – `[0:36:10]`）

- **vLLM 和 Diffusers 是共卡的吗？权重切换大概要多久？** 是共卡。权重切换大概 **十几二十秒**，这是主要瓶颈。
- **用 FastH3 做 T2V 复现时，推理出的视频有光斑（有人说从 0 步就有）？** 主讲先反问是在验证的哪一步。他记得前一天（口播点到「左豪」）也讨论过光斑。他自己验证 T2V 和首尾帧 2V 时，大约在 **六七十步之后**，因为后期 reward 涨得特别快，大约 **七八十步** 可能出现 reward hacking，视频变暗、出现曝光斑；**60 步之前其实都很好**。若同学说 **第 0 步就已经有光斑**，那说明训练一开始就出了很大问题（解码也可能已经坏了），或许是当时脚本的 bug、现在可能已修；建议回头提个 issue，不排除这个问题是真的。
- **ETP 是 EP 组里开 TP 吗？** **不是。** 这里的 ETP 是 **encoder TP**：把（文本）encoder 整网分片。因为它整体占显存很大，口播说可能到 **五六十 GB**，不切开就很难和主模型一起放。

---

## 第 4 章 路线图、入口与附录 `[课件 17–21 页，约 0:36:39 起]`

![Future RoadMap](../slides/16_ppt_17.webp)

*官方课件第 17 页。讨论入口在仓库 issue #345。Usability 一行在导出文本末尾被截断，原意是文档、教程、agent skills 和面向开发者的说明。*

- **Stability**：fully async 下加固 diffusion / omni rollout；对齐 attention kernel、精度和 backend；让 rollout / reward / actor 可复现。
- **Broader Models & Algorithms**：H3 完整支持 T2VA、FL2VA、Ref2VA；MiniCPM-o 全双工 omni recipes（RFC）；面向 diffusion 的 M-OPD；超过单轮 GSPO / FlowGRPO 的多阶段、多轮 Agentic RL（含 H3 Multi-turn RL Design RFC）；蒸馏方向的 DMD、DMD2、Self-Forcing 和 Casual-Vid（RFC，名称按课件原文）。
- **Efficiency**：用 `separate_async` + TransferQueue + V1 trainer 做 fully async omni-modal RL（例子是 Qwen3-Omni）；为 Wan / LTX 和长程 T2AV 优化 batching；与 vLLM-Omni 共建动态组批、embedding cache 等。
- **Usability**：标准收敛测试、性能回归、NPU CI，以及文档和教程。

![社区入口](../slides/16_ppt_18.webp)

*官方课件第 18 页。仓库、博客、文档和 Slack 邀请（`zt-41rr0s5g2-Qzy5PuMSNeor3Ksiy45CiQ`）。*

![Thank you / Q&A](../slides/16_ppt_19.webp)

*官方课件第 19 页。备忘把全场收成三句：多模态 RL 不再只是 token 级问题；H3 集成的关键是 rollout 与训练一致；很多错误不会直接报错。*

### 路线图、算力与合作问答（约 `[0:36:39]` – 结束）

口播把后续重点说成：稳定性上尽快把能力交给大家用；还要做 **训推一致** 和确定性推理；算法侧会集成 **DMD** 等，以及后面的 **Causal-Vid** 一类自回归方案。H3 多轮 RL 有 RFC，欢迎感兴趣的同学参加；仓库里有一份大的 roadmap，不是只针对 H3 单独再开一份。主持认为 H3 是多模态里很值得做的模型，效果可以比 Wan 好很多，能力上他觉得可以到某一档商业视频模型的水平（口播像「C 档 / Seedance」一类，确切对标名称不确定，不写死）。

- **个人 / 小团队能不能做 H3 后训练？只有 4 张卡够不够？** 如果学校有数据中心，或能在企业实习，就可以用 VeRL-Omni 做。个人电脑上如果贡献不了训练，也可以到社区里做 H3 后续的优化，仓库里还有很多相关工作。卡数主要看模型有多大。做 MiniMax，他更推荐 **80GB** 的卡最好。还要考虑 encoder 怎么放、encoder 要推到多少张卡。**4 张 80GB 勉强够用 / 是够用的**（口播两种说法连在一起，按「4×80GB 能起步」理解）；训练侧还可以多用 LoRA。口播还提到 vLLM-Omni 上一些切分能力（如 CP、以及 ETP）很重要：例如 **ETP = TP = 8** 时，每卡峰值显存大约只有 **40 多 GB**。LoRA 的效果其实可以和全参对齐，没必要上全参；全参还经常训着训着就爆掉，而且多 rank 会让训练耗时涨很多。
- **华为 910B 可以吗？** 可以。是华为的同学帮他们做的集成。记忆中 **8 张 910B**，每张大约占 **五六十 GB**（约 50–60G），还可以。
- **消费级显卡还有优化空间吗？** 有。vLLM-Omni 上的 H3 还有很多东西没怎么做。
- 若使用场景比较固定（例如只要电影质感的视频），蒸馏时就不必再混进动画片一类分布，得到的模型会更符合需求。
- 关于「think 训练」：主持提到文本这边 think 训练的收敛和性能是正常的；扩散这边之前用 **Qwen-Image** 试过 think 训练，**性能没有什么收益**。
- **可以找人合作、在群里找吗？** 可以在群里讨论。他们最近也在考虑类似「显卡共享」：有人有 B300 没有 MI355，有人相反，可以互相借来跑实验、测 recipe；缺卡的同学也可以看社区里有没有人愿意借。方式还在讨论，可能到 **周三的 VeRL-Omni 组会** 专门谈，感兴趣的可以参加；共同贡献的话也许就算共同作者。组会在 **VeRL-Omni 仓库** 下面有微信群添加方式，进群后能看到每周三主组会链接；也可以看 vLLM 的 events 网站，上面罗列了相关线上 / 线下活动和各仓库周会时间。
- **视频模型为什么还要做 RL？** 这是个好问题。一种情况是序列有长尾、带来空泡，需要用异步 RL 去填；像全模态、输出也变长的模型（口播举 Qwen-Omni 一类），尽快开 RL 也会提升资源利用率。另一种情况是想把 H3 做得更像一个产品，就需要用 Agentic RL 去做后训练。
- **MoT / BAGEL 一类模型的 RL 怎么做？AR 和 DiT 是分开训吗？** 主讲觉得这个问题更针对 BAGEL，应该是另一位同学在做。就他了解，目前好像 **只训了生图那路 DiT**。能否把 AR 和 DiT 一起训、是否用不同 reward，仓库里挂着 RFC 可以参考（口播还提到过 issue 编号，转写像 336，请以仓库实际编号为准）。结束前有同学补充：有方案让 AR 和 DiT 一起、用相同的 reward 训练（口播像 UniPO，确切名称以仓库为准）。细节建议进 VeRL-Omni 微信群线下讨论。
- **H3 单流设计有什么优劣势？** 主要优势是可以在一个 pack 里做 self-attention，从而更容易融合各种模态的信息。主持补充观察：国外很多超大规模模型仍是纯 dense；国内模型架构往往更复杂，一个原因是设计时更朝着「省算力」走。
- **课件会分享吗？粉丝群 / 自习群怎么进？** 会分享，稍后把录像和课件一起上传，可在同一频道看回放。想进交流群：先加 VeRL-Omni 或 vLLM-Omni 相关群，看到主讲后再私信，可以把人加进直播自习群（他特别说「也不是粉丝群」）。仓库 README 下的微信群入口会更新。

`[1:02:55]` 主持宣布结束，提醒关注频道；下周同一时间继续做相关技术分享。本场时长约 **1:03:30**。

![附录：VeRL 的控制面](../slides/16_ppt_20.webp)

*官方课件第 20 页。回顾 VeRL：Single-Controller 的灵活算法表达；Multi-Controller 的 DP/TP/PP/SP 与 FSDP2、Megatron、vLLM / SGLang；Hybrid Engine 的 offload 与 resharding；Hybrid-Controller = Single-Controller + N × Multi-Controller。VeRL-Omni 把对象从文本轨迹扩展到了图像、视频、音频和扩散轨迹。*

![附录：FlowGRPO 术语表](../slides/16_ppt_21.webp)

*官方课件第 21 页。*

| 术语 | 符号 / 代码 | 在 FlowGRPO 里的含义 |
| --- | --- | --- |
| Sample / episode | 1 次 rollout | 一次完整生成：prompt → 去噪链 → 图像（及其 latent 轨迹） |
| State | s_t | 第 t 步的 latent z_t 加上条件 |
| Action | a_t | 从 z_t 到下一 latent 的 SDE 转移（不是 token，也不是像素） |
| Trajectory | all_latents | 存下的 z_0, z_1, … 以及每步 log-prob |
| Policy | π_θ | DiT + SDE scheduler 在给定 z_t 和条件下对下一 latent 的分布 |
| Rollout / Old / Current logP | rollout_log_probs, old_log_probs, log_probs | 分别来自 vLLM-Omni 采样时、训练图开始时的锚点（bypass mode 下等于 rollout）、以及正在更新的 actor |
| Reward / Advantage | r, A | 每个样本一个标量；组内归一化后广播到每个去噪步 |
| PPO ratio / clip | r_t(θ), ε | exp(current−old)；FlowGRPO 常用很小的 ε，例如 **1e−4** |
| Policy loss | FlowGRPO loss | −A · clip(ratio, 1−ε, 1+ε)，在 step / sample 上取平均 |
| IS ratio / RS mask（可选） | ρ_t，rollout correction | 衡量训练引擎相对 rollout 引擎的漂移；极端 log-ratio 的步把 loss 权重置零 |

---

## 本期工程经验

- 多模态 RL 的快，是 rollout、异步 reward、actor 和权重同步同时顺。只加速某一个算子，端到端不一定快。VeRL-Omni 在 Qwen-Image 上相对 diffusers FlowGRPO 大约 **+20%** E2E，靠的是整条链路。
- H3 把文本、视觉参考、音频参考、noisy video/audio latent 打进同一条 packed 序列。训练契约因此比文本 RL 长得多：token IDs、condition rows、clean latents、timesteps、LoRA 布局，以及 **必须放进 extra_fields 的音频**，少任何一项都可能「还能跑，但优化的不是同一个对象」。
- **最危险的是静默不一致。** `t_h3 = 1 − sigma` 和 velocity 翻转一旦漏掉，loss 仍有数值，方向可能反了。LoRA 必须按 rollout 能加载的 fused QKV / FC1 / FC2 来同步，all-linear 要 fail fast。Prompt 不要 decode 后再 tokenize，原始 `input_ids` 是硬契约。
- FL2VA 的条件帧是固定的，不要算进 NFT loss；只对非条件 video rows 和全部 audio rows 算目标。T2VA 与 FL2VA 的 TP、分辨率和帧数也不要套用同一套，显存和条件路径不一样。
- Reward 要同时看见画面和声音。课件里的组合是 CLAP（text→audio）加 ImageBind（audio→video）。old policy 在博客设定里每两个 training step 更新一次。
- 对外发布实验时先写清楚：这是端到端行为验证，不是新的 SOTA 榜。数据和分辨率、帧数、LoRA rank/alpha 都要可复现。
- Diffusers 与 vLLM-Omni **共卡** 时，权重切换本身就要大约 **十几二十秒**，这会成为同步瓶颈，不能只看前向。ETP 在这一讲里是 **encoder 张量并行**，不是 EP 组里的 TP；encoder 可能占到五六十 GB，必须单独算显存。4×80GB 可以起步，ETP=TP=8 时口播里每卡峰值大约 40 多 GB；LoRA 往往就够，全参又慢又容易爆。
- 验证后期（大约 70–80 步）要防 reward hacking：视频变暗、出现光斑。60 步之前通常还好；若 **第 0 步就有光斑**，优先怀疑脚本 / 解码，而不是先调算法。910B 上有同学用 8 卡、每卡约 50–60 GB 跑通过。
- FastH3 与 DMD、RL 的前后顺序可以讨论（先融进底模再 RL，或先 RL 再蒸馏），但用 H3 生成的数据做蒸馏，开源时先过一遍许可证和司法辖区限制。扩散上的「think 训练」，他们用 Qwen-Image 试过，没有看到性能收益。

## 本期重点回顾

1. VeRL-Omni 的目标是给 diffusion / omni 模型一个统一的多模态 RL 框架；rollout 走 vLLM-Omni，训练可接 FSDP2 / VeOmni，reward 可异步、可多后端。
2. Diffusion RL 与 LLM RL 在轨迹、后端、算法和 payload 上全面不同；H3 是 33B dense、单流联合音视频去噪，共享 DiT backbone × 50。
3. MiniMax-H3 的后训练主路径是 **DiffusionNFT**（无需成对偏好，用 r∈[0,1] 加权隐式正负分支），T2VA 与 FL2VA 共享同一套 actor / reward / LoRA-sync。
4. 三个必须写成契约的坑：timestep 方向、LoRA 映射、prompt token IDs；外加音频必须进入 extra_fields。
5. 博客配方：ConsisID 27,815 条英文 prompt；T2VA 为 8 卡 TP2、256×384 训练；FL2VA 为 8 卡 TP4、ETP=4、LoRA 64/128；reward 为 CLAP + ImageBind，old policy 每两步更新。现场还讨论了 FastH3 / DMD 顺序、4×80GB 与 910B 的可行性、权重切换时延，以及验证后期的光斑 / reward hacking。
