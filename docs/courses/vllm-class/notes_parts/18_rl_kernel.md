# 第 18 期：RL-Kernel，大模型 RL 后训练中的训推一致性实践

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（十八）：RL-Kernel，大模型RL后训练中的训推一致性实践** |
| 课件标题 | RL-ALIGN / RL-Kernel：大模型 RL 后训练中的训推一致性实践，v0.1.0 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 16 分 19 秒**（4579 秒） |
| 上传日期 | **2026 年 9 月 26 日**（Asia/Shanghai）；课件内日期同为 2026.09.26 |
| 链接 | https://www.bilibili.com/video/BV1Ech96cEzW |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/13D0HgAl4ZzaFSR7HMclvocW7vE8IC5h8)。27 页，已复制为 `slides/18_ppt_01.jpg`–`27.jpg`。 |
| 主讲 | **Vensen Mu**，RL-Kernel 核心维护者 |
| 主持 | **汪志鹏** |
| 项目 | [github.com/RL-Align/RL-Kernel](https://github.com/RL-Align/RL-Kernel) |

## 字幕与课堂情况

- 本笔记对照 **官方 27 页课件** 与 **SenseVoice 转写**（`raw/transcripts/18_BV1Ech96cEzW.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:11 CST）整理。该期视频目录没有分章，正文按课件结构划分，并按口播补了时间戳和现场问答。公开结论都只对应课件写明的模型、硬件和并行配置，不外推。
- 转写把主讲听成「文森 / 温son」，正文按课件作 **Vensen Mu**。Megatron、vLLM、ROCm、CUDA、LogP 等按课件纠正。

## 这一讲先要认识的术语

- **训推一致性**：同一版权重、同一批 token 上，rollout 引擎记下的 `rollout_logp` 和训练引擎重算的 `train_logp`（或 `old_logp`）应当一致。比较发生在 **权重更新之前**。
- **Importance ratio**：通常是 π_θ / π_rollout 一类比值。LogP 一对不齐，ratio 就会离开 1，可能 **提前触发 clipping**。
- **vime 与 RL-Kernel**：vime 负责工作流时序（采样、训练、更新、权重同步）；RL-Kernel 对齐关键计算，保证同一批 token 算出相同的 LogP。
- **固定 replay**：锁死 token、mask 和 position，先排除采样随机性，再逐层找第一处差异。

![标题页](../slides/18_ppt_01.webp)

*官方课件第 1 页。*

![概览](../slides/18_ppt_02.webp)

*官方课件第 2 页。四段：问题背景、项目定位、v0.1.0 在 CUDA / ROCm 上的 200-step 验证、当前边界与下一步。*

`[0:00:00]` 起 Vensen 自我介绍：自己是 RL-Kernel 核心维护者，受汪志鹏邀请来讲 **v0.1.0** 上的训推一致性实践。口播把四段结构和第 2 页对齐：① 同一模型、同一批 token，两套引擎的 LogP 为什么仍会不同；② 项目在后训练生态里的定位，以及和 vLLM 各自的职责；③ 在 CUDA 与 ROCm 上跑完整 **200 轮** 测试；④ v0.1.0 的覆盖边界和社区下一步。

随后他用自己的话解释了 rollout LogP 与 train LogP：rollout 路径读取当前权重，按 prompt 生成 response token，并记下模型给这些 token 的概率；训练路径（口播点到 Megatron）在 **更新权重之前** 接收同一批 response token 再做一次前向，得到 train LogP，也就是常说的 **old logprob**。这两个数不是同一次程序执行出来的，但描述的是 **同一时刻、同一策略、对同一个 token 的概率**。权重尚未更新时，两边的 selected-token LogP 应当一致。可系统真正跑起来时，两边的 kernel、batch、并行布局和 **规约方式** 可能都不同——模型相同，并不等于执行路径相同。

---

## 第 1 章 同一模型、同一批 token，LogP 为什么还会不同

![Rollout LogP 与 Training LogP](../slides/18_ppt_03.webp)

*官方课件第 3 页。*

| | Rollout | Training |
| --- | --- | --- |
| 引擎 | vLLM | Megatron-LM |
| 输入 | 当前权重 + prompt | 同一版权重 + 完整 prompt、response tokens |
| 计算 | 生成 response 并记录 token LogP | 对同一批 token 重算 selected-token LogP |
| 输出 | rollout_logp | train_logp |

要问的是：权重更新前，两者是否相等。

![偏差会提前改变 importance ratio](../slides/18_ppt_04.webp)

*官方课件第 4 页。*

按理说更新前 `train_logp` 应与 `rollout_logp` 一致。但两边底层算子路径不同，仍可能出现偏差。偏差出现后，importance ratio 会远离 1，并可能提前触发 clipping。问题发生在真正改权重之前。

![浮点归约顺序](../slides/18_ppt_05.webp)

*官方课件第 5 页。*

同样四个输入，`((a+b)+c)+d` 和 `(a+b)+(c+d)` 在数学上等价，浮点里末位可以不同。GPU 会把大规模计算拆成局部块，局部结果按不同顺序合并时，舍入发生的位置也不同。常见触发点包括：**GEMM 的 K 维累加、Attention 的 key 归一化、跨 rank 的结果合并、精度转换的位置**。LogP 的末位差异会继续影响 importance ratio、KL 和 clipping。RL-Kernel 对齐的就是归约顺序和精度边界。

![比较前要先对齐五项条件](../slides/18_ppt_06.webp)

*官方课件第 6 页。做完这五项，才能判断差异是否来自计算路径。*

1. **权重版本**：同一权重和训练步；
2. **输入边界**：prompt、response、目标 token 和有效 mask；
3. **位置信息**：position、RoPE、causal mask、KV 可见范围；
4. **逻辑状态**：token / rank 归属、真实词表范围、分片映射；
5. **随机条件**：seed 与采样状态。

vime 固定权重、数据和时序，RL-Kernel 对齐关键计算。

---

## 第 2 章 项目怎么分工，对齐哪些计算

![vime 与 RL-Kernel](../slides/18_ppt_07.webp)

*官方课件第 7 页。*

vime 负责工作流：组织 rollout、reference 和 actor train 的先后顺序；记录每一轮的权重版本和数据流；完成采样、训练、更新和权重同步闭环。RL-Kernel 负责关键计算的数值对齐：算术契约；恢复 token 顺序并固定结果合并顺序；比较 selected-token LogP 并保存运行记录。一句话：vime 保证两边在同一个训练时刻处理同一批数据；RL-Kernel 保证两边对这批 token 算出相同的 LogP。

![四层架构](../slides/18_ppt_08.webp)

*官方课件第 8 页。调度框架（vime、slime、verl）→ 执行引擎（rollout 和 training）→ 一致性算子（RL-Kernel）→ 硬件后端（CUDA、ROCm 等）。RL-Kernel 位于执行引擎与硬件之间，提供运行时适配和关键算子。*

![在单个 RL step 中的位置](../slides/18_ppt_09.webp)

*官方课件第 9 页。流水是 Prompt → Rollout（生成 token + LogP）→ Reward → Training（重算 LogP + 更新）→ Weight sync。RL-Kernel 盯的是更新前、同一版权重上的两条 LogP。验证覆盖完整 RL step，同时保留算子级检查。*

![两侧需要对齐的计算](../slides/18_ppt_10.webp)

*官方课件第 10 页。vLLM 和 Megatron-LM 可以用不同的 kernel 和内存布局，但对同一批 token，selected-token LogP 需要一致。*

四项检查：算术定义（RMSNorm、Attention、LogP 的输入范围和归一化定义相同）；Token 顺序（TP / CP 切分后先恢复到同一个逻辑顺序再比较）；结果合并（局部块或 rank 按固定顺序合并）；精度边界（哪些步骤用 FP32 累加，在哪一步转换精度）。

---

## 第 3 章 验证方法：五类归约，以及 0 mismatch 怎么证

![v0.1.0 覆盖的五类归约](../slides/18_ppt_11.webp)

*官方课件第 11 页。这五类都要把局部结果合成全局结果，切分、合并顺序或中间精度一变，差异就可能进最终 LogP。*

RMSNorm（hidden 维）、Attention（可见 key）、GEMM / SwiGLU（K 维）、Linear LogP（词表）、Collectives（跨 rank）。

![关键算子的归约维度](../slides/18_ppt_12.webp)

*官方课件第 12 页。排查时先确认参与归约的元素范围，再查切分、合并和精度转换位置。*

| 模块 | 主要累加范围 | 差异来源 |
| --- | --- | --- |
| RMSNorm | hidden dimension | 均值和方差依赖 hidden 维累加顺序 |
| GEMM | K dimension | 不同 tile 会改变局部和最终合并方式 |
| Attention | visible keys | softmax 依赖可见 key 的最大值与求和 |
| Linear LogP | vocabulary | LogSumExp 需要在整个词表上归一化 |
| Collectives | ranks | 跨卡结果的合并顺序会影响末位 |

![Attention 和 Linear LogP 都依赖 LogSumExp](../slides/18_ppt_13.webp)

*官方课件第 13 页。Attention 对每个 query 在可见 key 上做 softmax；Linear LogP 对每个 token 在完整词表上做 log-softmax。selected-token LogP 依赖同一组 LSE 统计量。分块和合并顺序会影响最终 LogP。*

![固定 replay 后定位第一处差异](../slides/18_ppt_14.webp)

*官方课件第 14 页。四步：固定 replay（锁死 token、mask、position）→ 逐层对比中间结果 → 找到并记录首个差异所在层 → 回到在线训练，验证完整 RL step。先排除采样随机性。*

![0 mismatch 的验证过程](../slides/18_ppt_15.webp)

*官方课件第 15 页。比较对象、随机条件和实际执行路径都要固定，并覆盖完整训练过程。*

对齐权重、token 和 mask；固定 seed 和采样参数；同一配置重复运行；比较 `rollout_logp` 和 `old_logp`；保存实验配置和比较结果。验证结果：**200 个完整 RL steps，train / rollout mismatch 为 0**。

---

### 验证方法附近的现场问答（约 `[0:32:13]` 起）

- **Debug 时输入需要特意构造边界性的数值去测试吗？** 要。测就必须有对照：先固定边界，走完整流程，也就是前面说的 **固定 replay**——把权重锁死、把 token 存好，再逐层探针，定位第一处差异。这和只在 vLLM 里做 debug 还不太一样，因为它还牵扯训推同步流程。
- **vLLM 还会持续支持新算子吗？** 会。现在不少仓库都在做训练、尤其是后训练，而且要对不同型号（H 系列、B 系列各自的硬件加速）做支持。RL-Kernel 会尽量 **复用** 这些高性能算子库（口播点到 Flash 以及 AMD 一侧对应的库）。保证一致性时有时会牺牲性能；要把性能拉回来，就尽可能用高性能库。只有在算子内部 **保证不了累加顺序或规约顺序** 时，才会考虑自研。感兴趣的同学可以在 Slack 里搜相关频道跟进。
- **训推现在是要同时优化算子吗？** 就他们的做法，是 **训练和推理使用同一份算子**，而不是各写一套再事后对齐。

---

## 第 4 章 v0.1.0：CUDA 与 ROCm 上的公开结果

![并行配置命令](../slides/18_ppt_16.webp)

*官方课件第 16 页。README Quick Start 与公开记录中的并行组合。*

默认快速启动（200 step）：

```bash
./rlk run --tp 4 --rollout-tp 4 --temperature 0.7 --top-p 0.95 \
  --lr 5e-7 --kl-coef 0.01 --max-response-len 6912 \
  --max-tokens-per-gpu 4096 --steps 200
```

公开记录里还验证了这些组合：Training TP1 CP8 + rollout TP1；TP2 CP4 + rollout TP4；TP4 CP2 + rollout TP8；TP8 CP1 + rollout TP2。命令形式都是 `./rlk run --tp … --rollout-tp … --temperature 0.7 --top-p 0.95 --steps 200`。

![CUDA 实验配置](../slides/18_ppt_17.webp)

*官方课件第 17 页。来源：RL-Kernel v0.1.0 Blog / PR #377。*

Qwen3-8B；1 节点 **8×H100 80GB**；并行 **TP4 / CP2**；全局批次 **128**；随机种子 **1234**。vime 基线与 RL-Kernel + vime 使用相同模型、数据和训练配置，各跑 200 个 step。后续 CUDA 结果只比较这组配置。

![CUDA 200 steps：mismatch 为 0](../slides/18_ppt_18.webp)

*官方课件第 18 页。红线是 vime 原生路径，蓝线是 RL-Kernel + vime。左图是不匹配 token 数，右图是本轮最大 LogP 绝对差值。蓝线在 200 个 step 中都保持为 0。来源同样是 Blog / PR #377。*

![CUDA 性能不低于原生路径](../slides/18_ppt_19.webp)

*官方课件第 19 页。在保持 0 mismatch 的同时，端到端性能与 vime 原生路径相当。公开结论仅对应 Qwen3-8B、8×H100 和当前并行配置。*

具体做法包括：GEMM 由 auto 在 cuBLASLt no-split-K 或 SM90 之间选择，SM90 按完整 K 固定顺序累加；RMSNorm 在 VIME 严格路径使用 torch RMSNorm；Attention 的 FA4 strict core 关闭 split-K，训练 backward 走 deterministic 路径；FFN 用 packed gate/up，SwiGLU 与 down GEMM 分段执行并复用 packed 权重；LM head / LogP 在训练与 rollout 各自复用 local logits，减少重复 LM-head GEMM；单节点 CUDA IPC 走 fixed-tree collective，TP1/2/4/8 使用固定 balanced tree。

![CUDA 快速启动](../slides/18_ppt_20.webp)

*官方课件第 20 页。Qwen3-8B，8×H100。先跑 native，再跑 consistency。只需替换 workspace 与模型路径，标准实验不要求改 VIME 或 RL-Kernel 脚本。*

```bash
python3 -m pip install -e .
export RLK_REPRO_WORKSPACE=/data/rlk-repro
export RLK_REPRO_MODEL_ROOT=/models/Qwen3-8B
rlk-repro prepare --workspace "$RLK_REPRO_WORKSPACE" --download-data --convert-checkpoint
ray start --head --num-gpus=8 --dashboard-host=127.0.0.1 --object-store-memory=200000000000
rlk-repro doctor --workspace "$RLK_REPRO_WORKSPACE"
rlk-repro run --workspace "$RLK_REPRO_WORKSPACE" --mode native --rollouts 8 --wait
rlk-repro run --workspace "$RLK_REPRO_WORKSPACE" --mode consistency --rollouts 8 --wait
```

![ROCm 实验配置](../slides/18_ppt_21.webp)

*官方课件第 21 页。来源：Blog / PR #400。*

同样是 Qwen3-8B；1 节点 **8×MI300X 192GB**；并行仍是 **TP4 / CP2**；全局批次是 **8**（与 CUDA 的 128 不同）；种子同样 1234。因此 **两套硬件的绝对时间不做横向比较**。比较的仍是 vime 与 RL-Kernel + vime。

![ROCm 200 steps：逐 bit 一致](../slides/18_ppt_22.webp)

*官方课件第 22 页。200 个完整 step，mismatch 为 0；一共逐元素比较了 **9,400,614** 个元素，蓝线在指定比较位置保持完全一致。来源 PR #400。*

![ROCm 性能与原生路径基本持平](../slides/18_ppt_23.webp)

*官方课件第 23 页。公开结论仅对应 Qwen3-8B、8×MI300X 和当前并行配置。*

GEMM 用自研 MFMA kernel，固定 chunk 顺序，FP32 合并后写回 BF16；Attention 默认走 AITER/CK non-split strict core，paged decode 固定 CK 路径，可选 Triton chunked attention 并固定 block、chunk 与 rescale 合并顺序；FFN 用 Triton/MFMA 严格 GEMM，依次执行 packed gate/up、SwiGLU 与 down projection；LogP 由各 TP shard 先算局部统计量，再按固定 vocab tile 顺序合并；通信走 HIP IPC 与 RCCL 分层传输，本地固定树归约，配合 HIP Graph 与 cache 复用。

![ROCm 快速启动](../slides/18_ppt_24.webp)

*官方课件第 24 页。机器差异写入 profile，实验参数由 CLI 覆盖。`plan` 只检查最终命令，不启动训练。*

```bash
cd /path/to/RL-Kernel
export PATH="$PWD/bin:/opt/venv/bin:$PATH"
export RLK_REPRO_PROFILE="$PWD/examples/vime_rocm_attention_ablation/profiles/mi300x-qwen3-8b.json"
./rlk run --tp 2 --rollout-tp 4 --temperature 0.7 --top-p 0.95 --steps 1
# 只用 CLI 改拓扑和采样，例如：
./rlk run --tp 8 --rollout-tp 4 --temperature 1.3 --top-p 0.8 --steps 1
./rlk plan --tp 4 --rollout-tp 2 --temperature 1 --top-p 1
```

---

## 第 5 章 当前边界和下一步

![v0.1.0 做了什么，还有哪些待做](../slides/18_ppt_25.webp)

*官方课件第 25 页。*

已完成：200 个训练 step 上 LogP mismatch 为 0；CUDA 与 ROCm 都有公开曲线和运行记录；vLLM 与 Megatron-LM 的 selected-token LogP 已对齐；Qwen3-8B Dense 提供单机快速启动。仍需验证：消除 mismatch 之后，**训练收益是否稳定提升**；以及 **MoE、多模态和多机**。

![下一阶段接入计划](../slides/18_ppt_26.webp)

*官方课件第 26 页。四项工作并行，每个方向都要单独完成配置、关键计算检查和端到端训练测试。*

当前路径（Dense，CUDA / ROCm）已完成公开验证。接下来是 DeepSeek-V4（Flash MoE 开发中）、Gemma / Qwen3-Next（模型与算子 RFC）、更多框架（verl / AReaL 接入）、更多后端（MUSA / Ascend 继续完善）。

![Q&A](../slides/18_ppt_27.webp)

*官方课件第 27 页。欢迎就项目定位、验证方法、CUDA / ROCm 结果和下一步计划提问。*

### 结果、边界与贡献问答（约 `[0:41:27]`、`[0:53:34]`、文末）

- **不同程度的训推不一致会造成什么问题？** 「程度」本身需要定量。若不一致很大，训练侧和推理侧的模型行为会完全对不上——推理产出的 token 再拿到训练里重跑，表现已经不是同一回事，后面甚至可能 **训崩**（口播举例大批次、跑到 200 轮或再过几百轮后崩掉）。最严重就是训崩，整段 RL step 作废，还得重跑。有同学补充：严重时 **clip 率会很高**（转写为「可离浦率」，按 clipping 理解），系统里很多样本等于在空转，最后浪费的是已经排好的 GPU 时间，也就是成本。目标是保证训练稳定性，并且还能看到对应的 reward。
- **因为引擎差异，现在 RL 框架都在训练侧做重算。** 主讲同意，但强调这些 token 是推理侧做出来的：若推理和训练差得太大，训练侧重算所依赖的 token，也已经不是「这个模型本来该生成的 token」，行为仍然不一致。
- **既然训练要重算，为什么还需要推理引擎？能不能直接在训练代码里换算子？** 口播先把问题理解成：是不是不要重算，或者把训练侧算子全部替换到推理侧。后面仍回到「两条路径要对齐，而不是只用一边」——完整展开较长，细节以仓库文档和课件验证方法为准，这里不另行推演。
- **对不同卡都按完全一致来要求，会不会太高？能不能有的卡绝对一致、有的卡只要误差在容差内？** 他们现在做的是 H 卡 / CUDA（下一优先是 B 卡）。有些卡如果强制绝对一致，性能会掉很多，也和硬件设计有关。**目前整体仍先走绝对一致性**；某些路径以后可能会设计容差，取决于后续规划。
- **社区怎么贡献？一定要 NCU、一定要租工业卡吗？** 有卡就是很好的贡献点。B 系列不一定非要 B200 / B300：口播提到 **5090、（50 系相关）90、Pro 5000 / Pro 6000** 等，50 系应该都能用来拆算子；把模型拆开后，对显存要求很低。当时还没有完整支持 B 系列，消费级 / 专业卡虽然性能不如工业卡，但至少可以把 B 系列路径先跑通。H 卡上已经支持了一个模型，B 系列需要按同样节奏适配，这也是「刷片」的好办法。租卡也可以。仓库里有可认领的 RFC（口播点到成员张建拆的 BAGEL，以及 MiniMax-H3 等更大模型）；CUDA 与 ROCm 是并排最高优先级。第一版赶完进度后，benchmark 和 CI 也需要人完善。fork 下来研究即可。主持还说，参与这类后训练 / kernel、并与 vLLM 等上层框架和对接高性能算子的工作，对实习或求职会有帮助。
- **左图为什么一直在下降？** 对比的是 **vLLM 原生** 路径，配置与他们这边相同。口播回忆当时跑的可能是某条分支。他建议大家先关心两条线最后能不能 **完全重合**、mismatch 能否到零：前面 step 的 mismatch 点可能比较高，会随步数叠下去而下降，但对比的核心是最后 **RL-Kernel + vLLM 跑 200 步能否像那条绿线一样绝对一致、mismatch 为零**。这个问题可以记下来，之后用 issue 再答。
- 课件和录像会一起放出。v0.1.0 当时支持的模型还很少（口播说目前只有一个），多模态等也还没完全接上，欢迎认领 RFC。

`[1:15:43]` 双方互致谢，直播结束。


---

## 本期工程经验

- 训推不一致往往不是「模型不一样」，而是 **同一版权重、同一批 token，两条算子路径的归约顺序和精度边界不一样**。末位差异会进入 importance ratio、KL 和 clipping，可能在真正更新权重之前就把优化方向改掉。
- 先对齐五项条件（权重、输入边界、位置信息、逻辑状态、随机条件），再谈计算路径。否则你分不清差异来自采样、mask，还是 kernel。

- Debug 要用固定 replay 和逐层探针，必要时构造边界输入。一致性优先复用高性能算子库，只有规约顺序保证不了时才自研；训练和推理尽量用同一份算子。不一致严重时可能训崩、clip 率升高、GPU 空转。目前公开验证走的是绝对一致性；换卡、换系列时不要默认容差策略已经放开。
- 贡献不必先上 B200：50 系 / 专业卡也可以先把 B 系列算子路径拆通；CUDA 与 ROCm 是并排优先级。看图时先看 200 步后 mismatch 是否为零，不要只盯中间某条下降曲线。
- 分工要清楚：工作流框架（这里是 vime）固定「什么时候、哪一版权重、哪一批数据」；RL-Kernel 固定「这批 token 怎么算」。两边都对，LogP 才有可比性。
- 定位用 **固定 replay + 逐层对比 + 找第一处差异**，再回到完整 RL step。验证要覆盖完整训练过程，而不只是单算子单测。v0.1.0 的达标线是 **200 step、mismatch 为 0**。
- 对齐手段是关掉会改变合并顺序的 split-K、用固定树做 collective、规定 FP32 累加后再写回、LogP 按固定 vocab tile 合并。CUDA 和 ROCm 的具体 kernel 不同，但原则相同。
- 公开结论必须带上配置。CUDA 是 Qwen3-8B、8×H100、TP4/CP2、global batch 128；ROCm 是同模型、8×MI300X、同样并行、**global batch 8**。批次不同，绝对时间不要横向比。ROCm 还给出了 9,400,614 个元素的逐 bit 比较。
- v0.1.0 还没有回答「对齐之后收益是否稳定更好」，也还没有覆盖 MoE、多模态和多机。不要把 0 mismatch 直接说成训练效果提升。

## 本期重点回顾

1. RL-Kernel 对准的是权重更新前，vLLM rollout 与 Megatron-LM training 的 selected-token LogP。
2. 差异主要来自 RMSNorm、Attention、GEMM/SwiGLU、Linear LogP 和跨 rank 集合通信这五类归约的切分、合并顺序和精度转换。
3. v0.1.0 在 CUDA（8×H100，PR #377）和 ROCm（8×MI300X，PR #400）上，对 Qwen3-8B Dense、指定并行配置，跑满 200 个 RL step，LogP mismatch 为 0；端到端性能与 vime 原生路径相当或基本持平。
4. 仓库提供 `rlk` / `rlk-repro` 快速启动和机器 profile；`plan` 只检查命令不训练。
5. 下一步并行推进 DeepSeek-V4 Flash MoE、Gemma / Qwen3-Next、verl / AReaL，以及 MUSA / Ascend，并验证对齐之后的训练收益。
