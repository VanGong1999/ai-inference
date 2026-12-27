# vLLM Office Hours #24｜Performance Optimization of vLLM on Google TPUs（2025-04-24）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Michael Goin** 对 **vLLM v0.8.4** 与两篇新博客的双周更新，以及 **Chengji Yao**（Google · vLLM TPU 团队）专题：**两个月内在 TPU v6e 上把 Llama 3.1 8B / 70B 吞吐推高约 3× / 2×** 的软件栈、TPU 基础、**Ragged Paged Attention**、**KV cache writing**、**防重编译**、**ICI 通信**与全部问答。重点已用 **加粗** 标出。
>
> 关键课件与现场演示 / 问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #24] Performance Optimization of vLLM on Google TPUs** |
| 视频 | https://www.youtube.com/watch?v=_XADZ-uK0qI |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 37** 集） |
| 时长 | **1:03:59** |
| 场次 / 上传 | 场次 **April 24, 2025**（投影片名）；频道上传约 **2025-04-25**；频道 **Red Hat**（投影片顶部 **Neural Magic / Red Hat / vLLM / Google Cloud**） |
| 源视频分辨率 | **1280×720**（30 fps）；笔记截图整帧放大到 **1920×1080**，不裁切 |
| 社区更新 | **Michael Goin**（Principal Software Engineer, Red Hat · **vLLM Committer**） |
| 专题主讲 | **Chengji Yao**（Staff Software Engineer, **Google** · Google vLLM TPU 团队；本场确认近期成为 **vLLM Committer**） |
| 主持 | **Sasa Zelenovic**（Red Hat / Neural Magic） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1TUPpcQJ2uIfOLkvTcsdg16phcAPWUUrP/)（本场笔记配图取自录像全幅 Meet 帧） |
| 报名 / 往期 | https://red.ht/office-hours |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introductions and logistics |
| 04:32 | VLLM project update |
| 11:41 | New release features and blogs |
| 18:29 | Optimizing vLLM on TPUs |
| 50:03 | Q&A and closing remarks |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、表格以**屏幕为准**；口播常见听写误差见文末「数字核对与口播勘误」。

**画面说明**：截图为源视频 **完整 16:9** 帧放大到 **1920×1080**（源 **720p** 整帧放大、不裁切），右侧讲者摄像头条保留。Chengji 分享 Google 幻灯时，源画面本身可能带左右黑边，笔记保持全幅。

---

## 目录

1. [开场与嘉宾介绍](#1-开场与嘉宾介绍)
2. [Housekeeping 与观众点名](#2-housekeeping-与观众点名)
3. [近两周预告：v0.8.4、Structured Outputs、torch.compile、NYC Meetup](#3-近两周预告v084structured-outputstorchcompilencyc-meetup)
4. [About vLLM 与 Red Hat 贡献](#4-about-vllm-与-red-hat-贡献)
5. [两篇新博客：Transformers backend 与 OpenRLHF](#5-两篇新博客transformers-backend-与-openrlhf)
6. [vLLM v0.8.4：模型 / API / 硬件](#6-vllm-v084模型--api--硬件)
7. [v0.8.4：Performance 与 V1 Engine Core](#7-v084performance-与-v1-engine-core)
8. [专题交接：Performance Optimization of vLLM on Google TPUs](#8-专题交接performance-optimization-of-vllm-on-google-tpus)
9. [Agenda 与两个月性能曲线](#9-agenda-与两个月性能曲线)
10. [Software Stack：PyTorch → Dynamo → XLA / Mosaic](#10-software-stackpytorch--dynamo--xla--mosaic)
11. [TPU Basics：顺序机、8×128 寄存器、末两维不免费](#11-tpu-basics顺序机8128-寄存器末两维不免费)
12. [Optimization Work 总览](#12-optimization-work-总览)
13. [Ragged Paged Attention Kernel](#13-ragged-paged-attention-kernel)
14. [KV cache writing：0.3% 带宽与布局改造](#14-kv-cache-writing03-带宽与布局改造)
15. [Fix Recompilation：图拓扑一致与 CPU 侧准备输入](#15-fix-recompilation图拓扑一致与-cpu-侧准备输入)
16. [Communication：v6e-8 环、ICI 55%、环序优化](#16-communicationv6e-8-环ici-55环序优化)
17. [From the vLLM community](#17-from-the-vllm-community)
18. [Future Plan](#18-future-plan)
19. [问答](#19-问答)
20. [工程经验](#20-工程经验)
21. [数字核对与口播勘误](#21-数字核对与口播勘误)
22. [本场关键链接速查](#22-本场关键链接速查)
23. [附录：本场时间线](#23-附录本场时间线)

---

## 1. 开场与嘉宾介绍

![标题页：Office Hours #24 与嘉宾](slides/01_title.webp)

本场标题页：**vLLM Office Hours #24 - April 24, 2025** · **Special Topic: Performance Optimization of vLLM on Google TPUs**。嘉宾：

- **Michael Goin** — Principal Software Engineer at Red Hat · **vLLM Committer**
- **Chengji Yao** — Staff Software Engineer at Google

**Sasa** 开场：周四直播，请到 Google 的 **Chengji** 讲 **vLLM × Google TPU** 近期性能优化；他事先看过投影片，称「图里很激动人心」——Google 与 Red Hat / vLLM 社区过去几个月把性能推上去很多。

**Michael** 自我介绍：Red Hat Principal Engineer、vLLM committer，负责主持 Office Hours。

**Chengji Yao** 自我介绍：Google 软件工程师，在 **Google 的 vLLM TPU 团队**；并补充自己**最近也成为 vLLM committer**。Sasa / Michael 现场补掌声，并笑称「幻灯上还忘了写 committer」。

**Sasa Zelenovic** 补自我介绍：与 Michael 同在 Red Hat，一起办 Office Hours；本场是 **#24**，大约从去年六月开跑，接近一周年。

---

## 2. Housekeeping 与观众点名

![Housekeeping：互动、录像、Slack](slides/02_housekeeping.webp)

Housekeeping（幻灯）：

- **Let’s make this an interactive session**：欢迎开摄像头；末尾有专门 Q&A；想说话可直接讲，或用 Zoom Chat / Q&A。
- **This session is recorded and live streamed**：录像上 YouTube（并提到 Red Hat YouTube）；跟进问题去 **vLLM Developer Slack**；鼓励转发直播帖。

Sasa 给出联系邮箱口播：**sasa@redhat.com**；Michael 口播约为 **mgoin@…**（以邮件域为准）。鼓励观众在 Zoom 聊天报所在城市。

现场点到的地点包括：**Boston、Austin、Sunnyvale、India、Rio、Bangalore、San Francisco、Toronto、Seattle、Palo Alto、London、New York City、Minnesota、Florida** 等。Sasa 特别提到常客 **Max**，以及 **NYC vLLM Meetup · May 7**（后文报名页）。

---

## 3. 近两周预告：v0.8.4、Structured Outputs、torch.compile、NYC Meetup

![What’s New / Upcoming](slides/03_whats_new_upcoming.webp)

**vLLM Project Update**

- 发布 **vLLM v0.8.4**
- 若干 **Llama-4** 修复与优化
- 新模型架构支持口播 / 幻灯点名：**Qwen3**、**smolvlm**、**jina-embeddings-v3**、**InternVL3**、**GLM-4-0414**

**Today’s Topic**

- **Performance Optimization of vLLM on Google TPUs** — **Chengji Yao**, Staff Software Engineer at Google

**Upcoming Office Hours**

- **[May 8] Structured Outputs in vLLM** — **Russell Bryant**, Distinguished Engineer
- **[May 29] Intro to torch.compile and vLLM** — **Luka Govedič**, Software Engineer；**Richard Zou**, Staff Software Engineer（PyTorch / Meta）

**NYC vLLM Meetup - May 7**：报名页已开，现场称「快满了」。

Michael 强调：今天的 TPU 优化主要落在 **vLLM V1 backend for TPUs**；后续 torch.compile 专场与本场互补，因为 **TPU 后端大量依赖 torch.compile**。

---

## 4. About vLLM 与 Red Hat 贡献

![About vLLM：定位与生态](slides/04_about_vllm.webp)

Michael 回顾 vLLM：

- 快速易用的开源推理服务器，事实标准；**数百万级下载**；星标曲线屏幕标注 **Apr 10, 2025** · **vllm-project/vllm 43,988**；口播称已超 **45,000**。屏幕底部：**Millions of Downloads**、**>1000 Contributors**、**>20 Sponsors**。约两年历史。
- 硬件：NVIDIA / AMD / **Google TPU** / AWS Neuron / Intel Gaudi·XPU / Huawei Ascend / **x86·ARM CPU**。
- 能力面：Text / Embeddings / Multimodal / Reward / Rerank；量化 **INT8 / FP8 / INT4 / FP4 / KV Cache**；**CUTLASS / Triton / torch.compile**；**Chunked Prefill、Prefix Caching、Multi-LoRA、Speculative Decoding、Disaggregated Prefill**；Tool / Structured Outputs；**Tensor / Pipeline / Expert / Data Parallelism**。

![About vLLM：特性清单展开](slides/05_about_vllm_features.webp)

![Red Hat 对 vLLM 的贡献版图](slides/06_redhat_contributions.webp)

Red Hat 贡献轴（幻灯）：

- **Inference Kernels**：FP8/INT8 CUTLASS `scaled_mm`、W4A16 Marlin/Machete、2:4 sparse、MoE Grouped GEMM
- **torch.compile**：Dynamo / Inductor、custom fusion（含 GEMM↔collective 等）
- **Compression**：**llm-compressor**、**compressed-tensors**、W8A8 / GPTQ / AWQ 等与量化模型仓库
- **System Overhead**：v0.6.0 时代 MQLLM / Async；**V1**：AsyncLLM、EngineCore 等
- **Production Features**：指标、Grafana、structured output / tool 等开源集成

![vLLM Inference Server in Red Hat AI](slides/07_redhat_ai_hybrid.webp)

产品侧口号：**Deliver Optimized Models and vLLM Across Hybrid Architectures**——模型家族（Llama / Qwen / DeepSeek / Gemma / Mistral / Molmo / Phi / Nemotron / Granite 等）经 **vLLM** 落到 NVIDIA / AMD Instinct / **Google TPU** / AWS Neuron / Intel Gaudi / CPU，覆盖 Physical / Virtual / Private·Public Cloud / Edge。底部标语：**Single platform to run your models across Accelerators and OEMs**。

---

## 5. 两篇新博客：Transformers backend 与 OpenRLHF

![New Blogs：Transformers backend 与 OpenRLHF](slides/08_new_blogs.webp)

**1) Transformers backend integration in vLLM**

- 若 vLLM 尚未为某模型写定制实现，可直接挂 **Hugging Face Transformers** 实现，并把 attention 换成 vLLM 的，从而接入 **paged attention、TP、serving 接口**。
- 有性能代价（难全面换上定制 kernel），但差距在缩小；当前偏 **文本 LLM**；希望以后「等不及定制移植」的模型也能先跑起来。

**2) OpenRLHF × vLLM**

- 用 vLLM 加速 RLHF 里的生成与 reward 相关路径；博客讲 **OpenRLHF** 集成。
- 口播还提到与 **TRL**、**VeRL** 等 RL 框架亦有集成路径，可按需查阅。

---

## 6. vLLM v0.8.4：模型 / API / 硬件

![v0.8.4：Highlights / Model / API / Hardware](slides/09_v084_api_models.webp)

幻灯总括：**180 commits from 84 contributors, including 25 new contributors!**

**Highlights**

- 针对 **Llama 4** 的重要 **accuracy fixes**——若在用，强烈建议升级。
- Llama 4 bug fix / enhancements（含 **qknorm should be not shared across head**，**#16311**）、长上下文（**>32k**）默认开启 attention temperature tuning、近 max context 单请求 Index Error 修复、**Llama4 Scout TP=8 on H100** 的 FusedMoE kernel config、`transformers==4.51.1`、Llama4 pythonic tool calling chat templates、`topk=1` 优化（**#16512**）、以及为尚不支持 RoPE 的 attention backend 增加 warning（**#16212**）等。

**Model**

- 支持 **Qwen3 / Qwen3MoE**、**smolvlm**、**jinaai/jina-embeddings-v3**、**InternVL3**、**GLM-4-0414** 等（Qwen3 架构已合入、权重当时未发，争取 day-0）。

**API**

- 用可用 KV 估计 **max-model-len**，错误信息提示如何设 `--max-model-len`
- `hf_token` → EngineArgs
- **xgrammar** regex（V0）
- **Matryoshka** embedding 表示 / 可变输出维度（向量库存储更省）
- 延迟相关 histogram buckets：`request_latency` / `time_to_first_token` / `time_per_output_token`
- **TorchAO** quantization

**Hardware**

- **Intel Gaudi**：multi-step scheduling 等
- **TPU**：多项进展（本场专题展开）；另有使 `@support_torch_compile` 对 **XLA backend** 生效（**#15782**），以及用 **language_model** 接口获取多模态模型的 text backbone（**#16410**）

---

## 7. v0.8.4：Performance 与 V1 Engine Core

![v0.8.4：Performance / V1 / Developer Facing](slides/10_v084_perf_v1.webp)

**Performance**

- DeepSeek **MLA**：新 `merge_attn_states` CUDA kernel，标 **3× speedup**（PR **#16173**）
- MoE：triton `fused_moe_kernel` 支持 **W8A8 channel-wise weights + per-token activations**（**#16366**）
- **modelopt** 量化 Mixtral（**#15961**）
- **PTPC FP8** for `CompressedTensorsW8A8Fp8MoEMethod`（**#16537**）

**V1 Engine Core**

- 默认允许 multimodal **multi-input**（**#15799**）——无需再手填 multimodal item 上限，改由 batch tokens / encoder cache 约束
- model runner 中 placeholder 的 scatter/gather（**#16076**）
- structured output backend 默认 **auto**（**#15724**）
- zero-copy tensor/ndarray 序列化传输（**#13790**）
- **Eagle** model loading（**#16035**）、Eagle heads 的 KV slots（**#16370**）
- `supports_structured_output()` on Platform（**#16148**）

**Developer Facing**

- `benchmark_serving` 增加 sampling parameters
- **AutoWeightsLoader** 重构
- 配置与 engine args 统一：`LoadConfig` / `ParallelConfig` 等

口播补充：V1 的 multimodal 重构也在为 **TPU 等非 CUDA 后端**落地 multimodality 铺路；**Eagle 1** 已有支持，**Eagle 3** 在积极推进。

---

## 8. 专题交接：Performance Optimization of vLLM on Google TPUs

![专题标题页](slides/11_tpu_topic_title.webp)

约 **18:29** 起，Michael 把舞台交给 **Chengji**。Chengji 强调：本场优化是 **Google vLLM TPU 团队与 vLLM 开源社区伙伴的协作成果**。

---

## 9. Agenda 与两个月性能曲线

![Today’s Agenda](slides/12_agenda.webp)

议程四块：

1. **Performance Enhancements**
2. **System Overview**
3. **Optimization Work**
4. **Future Plan**

![两个月吞吐进展：Llama3-8B / 70B](slides/13_perf_gain_2months.webp)

标题：**This performance gain was achieved within 2 months!**

| 模型 | 配置（屏幕） | 2025-02-18 | 2025-04-10 | 变化 |
| --- | --- | --- | --- | --- |
| **Llama3-8B** | **v6e-1 \| BF16 \| 1800 Input \| 128 Output** | **2.4** Reqs/s | **8.2** Reqs/s | 约 **3.4×**（口播 “more than 3×”） |
| **Llama3-70B** | **v6e-8 \| BF16 \| 1800 Input \| 128 Output** | **3.37** Reqs/s | **6.1** Reqs/s | 约 **1.8×**（口播 “almost 2×”） |

工作负载焦点：**Llama 3.1 8B / 70B**；输入 **1800**、输出 **128**。Chengji 同时感谢此前打好 TPU infra 底座的同事——最近两个月才能专心啃性能。

---

## 10. Software Stack：PyTorch → Dynamo → XLA / Mosaic

![Software Stack 架构](slides/14_software_stack.webp)

自上而下（屏幕要点）：

- 用 **PyTorch native ops** 与 **Pallas** 表达模型；Pallas 类似 OpenAI Triton，用于写 TPU 定制 kernel（部分算子难靠纯 XLA 栈榨干）。
- **整网 forward** 被 **PyTorch Dynamo** 收成 **一张 FX graph**——当前是 **fullgraph / Dynamo once**，**尚未**做 piecewise compilation；Pallas kernel 在图里表现为 **PyTorch custom op**。
- **双层编译**：屏幕写 **FX Graph is re-traced as a HLO Graph for different shapes**。PyTorch native 部分走完整 **XLA compiler** 栈；Pallas kernel 变成 **HLO custom op**，再经 **Mosaic + LLO** 生成 kernel。
- 在 HLO 上做 fusion 等图级优化，并在更低层继续优化。

口播补充：与 GPU 侧常见「eager / 分段」体验不同，TPU 这边本质是 **纯图编译**方案。

---

## 11. TPU Basics：顺序机、8×128 寄存器、末两维不免费

![TPU Basics：寄存器与末两维](slides/15_tpu_basics.webp)

![TPU Basics：padding 示意](slides/16_tpu_basics_padding.webp)

三条基础（贯穿后文所有优化动机）：

1. **TPU 基本是顺序机**（megacore 例外）：没有 GPU 那套大量线程模型；优化主轴是 **向量化**。向量寄存器形状：**8 × 128 of 32-bit**。例：V5P-8 这类 VM 名可能对应 **4 chips × 2 cores/chip = 8 cores**。
2. **最后两维被特殊对待**：涉及末两维的 **reshape / transpose** 等 **不是免费**。
3. **一切向量计算按 8×128 tile padding**。例：形状 **12×320** 的张量要 pad 到 8×128 的倍数，屏幕示意占用 **6** 个寄存器。

---

## 12. Optimization Work 总览

![Optimization Work 五块](slides/17_optimization_work.webp)

本场五块：

1. **ragged paged attention kernel**
2. **kv cache writing**
3. **fix recompilation**
4. **communication**
5. **from the vLLM community**

---

## 13. Ragged Paged Attention Kernel

![Kernel Signature 与算法骨架](slides/18_ragged_kernel_api.webp)

**Kernel Signature（屏幕）**

- `q.shape: [token, q_head_num, head_size]`
- `kv_pages.shape: [page_num, page_size, combined_kv_head_num, head_size]` —— **K/V 合在一个 tensor**
- `output = ragged_paged_attention(q, cu_q_lens, kv_pages, kv_lens, page_indices, other_arguments)`
  - `cu_q_lens`：ragged 信息（cumulative query lengths）
  - `kv_lens` / `page_indices`：各请求长度与 page 映射

![算法伪代码循环](slides/19_ragged_kernel_algo.webp)

**Kernel Algorithm**（屏幕注明省略 VMEM→register 细节）：

```
1. Get q_block_size, head_block_size, kv_block_size
2. For 1 <= i <= q_block_size do
3.   For 1 <= h <= head_block_size do
4.     Load Qih from HBM to VMEM
5.     For seq_id in Qij do
6.       For 1 <= j <= kv_block_size do
7.         Load KVjh from HBM to VMEM
8.         Olh = flash_attention(q, kv, other_scratch_mem)
```

口播补充：Q/KV block 来自 **autotune table**，head block 自动算。因 ragged，一个 Q block 可能含多请求，所以内层按 `seq_id` 迭代；整段 KV 可能塞不下 VMEM，必须按 `kv_block` 分块。每请求还有 flash attention 所需 **scratch**，跨块累积。

![布局优化要点](slides/20_ragged_optimizations.webp)

**布局选 `[token, head_num, head_size]`，而不是 `[head_num, token, head_size]`**（屏幕）：

- **避免**输入/输出上昂贵的 **transpose**（末两维 transpose 不免费）
- **Mosaic 不支持**在 **2nd minor** 上任意 slice（任意 index + 任意 shape）；例外口播/幻灯提及与 **`head_size = 128`** 相关限制——把相对静态的 `head_num` 放在 2nd minor，更易只支持 **静态尺寸**
- Decode 时若 LHS 是 `(1, head_size)`，相对寄存器最小单元 **8×128** 很浪费；GQA 下多个 Q head 共享 KV head，把 `head_num` 放到合适维可把 matmul 强度提高约 **4×/8×**
- 用 **strided loading** 按 head 循环；Mosaic 已支持 stride load（仍有限制，可继续改进）

其他优化口播：

- **合并 KV cache**：一次加载再在寄存器侧拆开，约省一半 VMEM→register 流量
- **元数据 on-the-fly**：Q block ↔ sequence id 映射边算边与 DMA / 标量 / 向量 / MXU 等单元重叠（TPU 虽是顺序机，仍有多类功能单元）

![合并 KV 的 bitcast / packing 代码片段](slides/21_ragged_layout_code.webp)

屏幕左侧 **KV cache combination**：把 packed 的 combined KV 用 `bitcast` / 移位 / 掩码拆成 **bf16** 的 K、V。

```python
packing = get_dtype_packing(ref.dtype)
assert ref.dtype == jnp.bfloat16
assert step % packing == 0
b_start = start // packing
b_step = step // packing
b_ref = ref.bitcast(jnp.uint32)
b = b_ref[b_start::b_step, :]
bk = b << 16
bv = b & jnp.uint32(0xffff0000)
k = pltpu.bitcast(bk, jnp.float32).astype(jnp.bfloat16)
v = pltpu.bitcast(bv, jnp.float32).astype(jnp.bfloat16)
```

屏幕右侧 **Simplify metadata calculation and make it on the fly**：按 Q block 边算 `seq_ids` 与 `blk_ids`。

```python
def get_sequence_metadata(cu_q_lens, block_size):
  num_seqs = len(cu_q_lens) - 1
  blk_i = -1
  space = 0
  seq_ids = []
  blk_ids = []

  for seq_i in range(num_seqs):
    if space == 0:
      space += block_size
      blk_i += 1
    seq_len = cu_q_lens[seq_i + 1] - cu_q_lens[seq_i]
    space -= seq_len
    seq_ids.append(seq_i)
    blk_ids.append(blk_i)
    while space < 0:
      space += block_size
      blk_i += 1
      seq_ids.append(seq_i)
      blk_ids.append(blk_i)
  return jnp.array([seq_ids, blk_ids], dtype=jnp.int32)
```


---

## 14. KV cache writing：0.3% 带宽与布局改造

![V0 prefill 单层时间线：KV writing 占比](slides/22_kvcache_writing_timeline.webp)

屏幕结论：

- 图示：**one transformer layer of a prefill step in vLLM V0**
- **`fusion.4` / `fusion.5` = k/v cache writing**，几乎占掉该层约 **一半**时间
- 文案：**KV cache writing really accounts a lot in prefill, and its bandwidth utilization is only 0.3%**
- 旧 **kv page layout = (num_kv_heads, num_pages, page_size, head_size)**
- 需要写 **2 × token_num × num_kv_heads** 次、每次 **head_size** 元素——TPU **不擅长 scatter**，小写放大爆炸

![布局与合并 KV；按 page 写 WIP](slides/23_kvcache_writing_opts.webp)

优化思路（屏幕）：**minimize frequency of small writing, maximize data written per index**

- 改布局为 **`(num_pages, page_size, num_kv_heads, head_size)`**（把 `num_kv_heads` 挪到更内维）
- **Combine KV cache**
- 于是写入次数降到约 **`token_num`**
- **[WIP] writing by page instead of writing by token for prefill**

口播：V0 原型观察到约 **10×** 加速；**V1** 因 **prefill/decode 混合**更难直接套用，计划再写专用 KV writing kernel。

---

## 15. Fix Recompilation：图拓扑一致与 CPU 侧准备输入

![Fix Recompilation 原则](slides/24_fix_recompilation.webp)

![子图划分示意](slides/25_fix_recompilation_graphs.webp)

动机：TPU 软件栈是 **graph compiler**（连 Pallas 也基于 JAX tracing）。**Warmup 之后、真正开始服务请求时不应再编译**——否则用户会碰到「请等约 1 分钟编译」的体验，**TTFT / TPOT** 连续性与吞吐都会崩。

手段（屏幕 + 口播）：

1. **Warmup 图与真实执行图拓扑必须完全一致**——借助 **torch.compile / Dynamo + PyTorch/XLA**，把涉及 TPU 计算的方法仔细包进 compile 边界。
2. **输入准备阶段不要夹带动态 TPU op**（尤其动态 **slice**）。做法：在 **CPU** 上完成 slice / padding，再把数据搬到 TPU。
3. 子图拆分：口播提到 **LLM backbone**、**hidden state selection**、**sampler**，以及将来更多的 **multimodal encoder** 等；各子图形状做 **back padding**，并在 **编译时间 vs padding 宽度**之间权衡。

---

## 16. Communication：v6e-8 环、ICI 55%、环序优化

![TPU pod 拓扑：v6e-8 为 16×16 torus 上的 1D ring 切片](slides/26_communication_topology.webp)

- TPU pod 是 **N-D torus**；推理通常只用 **slice**。
- 例：**v6e-8** 可视为嵌在 **16×16 2-D torus** 里的 **1D ring**；**V5P** pod 为 **3D torus**。
- 环上虽有额外弦边，但对 **all-reduce / all-gather / reduce-scatter** 往往不如主环有用。

![Communication 拓扑页：v6e-8 是嵌在 16×16 2-D torus 里的 1D ring](slides/27_communication_timeline.webp)

![ICI 带宽分析与环序修复](slides/28_communication_ring_opt.webp)

**Timeline of a transformer layer with token_num = 4096 for Llama 70B on v6e-8**——`all-reduce` 占比很高。

屏幕 **Analysis**：

- **Bi-Directional ICI bandwidth is 224 GB/s**
- **ICI BW utilization = 4096 × 8192 × 2 × 2 / 224 / (1024 \*\* 3) / ~0.001s ≈ 55%**
- 口播提醒：官网常写的 ICI 数字可能是 **四向合计**，而 v6e-8 场景应按 **双向 1D ring** 理解。

**How to fix**（屏幕）：

- 改用 **1D ring** 算法优化 all-reduce
- 环序要最优：v6e-8 例为 **`[0, 2, 4, 6, 7, 5, 3, 1]`**
- 两项合计，通信性能提升口播 **>30%**
- **[WIP] collective-matmul**（把通信藏进计算）——但当前 vLLM TPU 侧偏 **MPMD**，而该优化更贴 **SPMD**，短期未落地

另有口播区分：pod 内 **ICI** vs pod 间 **DCN**（问答里还会回到拆分 serving）。

---

## 17. From the vLLM community

![From the vLLM community](slides/29_from_community.webp)

Chengji 感谢社区侧收益：

- **V0 → V1** 升级：降低 scheduler 开销；prefill/decode 混合有助于 decode（常 memory-bound）少付权重反复加载代价
- 社区性能调参建议；某天己方无改却突然多出约 **10%+** 吞吐——归因其他上游优化
- 期望 TPU 工作也能反哺整个 vLLM，而不仅限 TPU

---

## 18. Future Plan

![Future Plan 列表](slides/30_future_plan.webp)

屏幕条目：

- **Make parallelism in vLLM extensible**（model loading 与 forward 都解耦）→ **Pipeline Parallelism**、**Context Parallelism**、以及 expert 等
- **Optimize multi-modality models**
- **Optimize for different use cases**（input-length / output-length / max-model-length 等）
- **Optimize compilation time**（首跑与可持久化 cache 的次跑）
- **Support Ironwood TPU**（新一代）

---

## 19. 问答

![Let’s Have a Discussion](slides/31_qa_discussion.webp)

![问答现场多画面](slides/31b_qa_participants.webp)

讨论页提示：**Questions / Feedback / Feature requests / How are you using vLLM? / How can we make office hours better?**  
参与者画面可见 **Sasa Zelenovic、Chengji Yao、Michael Goin** 以及观众如 **Abhijit** 等。

### Q1. TPU 互联拓扑会如何演进？（Michael → Chengji）

![问答中回到 Communication 拓扑页](slides/32_qa_communication_slide.webp)

- Chengji：会随模型与并行策略演进。**MoE + Expert Parallelism** 需要 **all-to-all**，**torus / 1D·2D ring** 并不理想。
- 展望：未来 pod 内或许出现更像 **NVLink Switch** 的 **TPU switch**，让芯片经交换机任意互通。

### Q2. 编译要多久？（Max）

![问答时屏幕仍停在 Communication 拓扑页](slides/33_qa_compile_time.webp)

- 视模型而定。经验：单张图大约 **5–10 s**；通常要编约 **10** 张图 → 仅 backbone 就可能约 **2 min**；再加上 multimodal encoder、sampler 等，整体常约 **2–3 min**。
- Michael：与 GPU 上 CUDA Graph / torch.compile 一样，大图编译可到分钟级；本页图里 **LLM backbone forward** 仍是大头。

### Q3. head_num 必须被 8 整除吗？（Michael，关于 ragged layout）

![问答中回到 Ragged Kernel 页](slides/34_qa_ragged_heads.webp)

- **不必**。例：**Llama 70B**，`q_head_num=64`、`kv_head_num=8`；**TP=8** 时每卡 Q heads=8、KV heads=**1**，仍可跑。
- GQA 比（Q:KV）不变，仍可吃到把 head 维放进寄存器的好处；但过小的写入粒度可能让 **KV writing** 性能变差。

### Q4. Prefix caching？容量？外置 KV？

![问答时屏幕仍停在 Ragged Paged Attention Kernel 布局页](slides/35_qa_prefix_cache.webp)

- **Prefix caching 已支持**。
- **外部 / 分层 KV 存储尚未做**，在计划中，优先级看客户需求。

### Q5. 为何 TPU Docker 镜像大约只有 CUDA 镜像一半大？

- 依赖树：CUDA 侧二进制与依赖极重；TPU 侧更多东西在 **运行时编译**，镜像更瘦。

### Q6. Softmax 数值稳定性（极长 / 极短序列）？

- Flash attention 路径里，softmax 相关累加用 **FP32**（上溯到 float32），策略与其他硬件上的 flash attention 实现类似。

### Q7. Disaggregated prefill/decode 对 TPU 还重要吗？（Ford）

![问答时屏幕仍停在 Ragged Paged Attention Kernel 布局页](slides/36_qa_disagg.webp)

- **计划做**。差异点：
  - **硬件**：需在 **ICI（pod 内）** 与 **DCN（pod 间）** 之间选型；torus 非全连接，任意点对点可能别扭，要同时看带宽与拓扑。
  - **软件**：纯编译栈下，拆分 serving 过程中对 KV 的 slice / 跨节点传输必须避免触发昂贵重编译。

### Q8. TPU 相对 GPU 最大差别就是 kernel 吗？（Wenlong）

- Kernel 重要，但另一大块是 **编译型 runtime**：TPU **model runner**、sampler、输入准备与 GPU 路径都有差异；功能越多越要小心处理这些分叉。

### 收尾

![Get Involved With the Community](slides/37_get_involved.webp)

Michael / Sasa：感谢 Chengji；欢迎继续在 GitHub 提 issue / 评 PR、在 Slack 给 Office Hours 反馈；**NYC Meetup May 7** 报名；Red Hat 仍在招人、也在与 TPU vLLM 团队协作。祝大家下周顺利。

---

## 20. 工程经验

1. **先量「同 workload 的两条曲线」再谈优化故事**：本场用固定 **1800 in / 128 out、BF16**，在 **v6e-1（8B）/ v6e-8（70B）** 上对比 **2/18 → 4/10**，把「两个月」说成可核对的 **2.4→8.2** 与 **3.37→6.1 Reqs/s**。
2. **TPU 优化议程几乎都从「末两维不免费 + 8×128 tile」推出来**：layout、transpose、decode 浪费、padding、Mosaic slice 限制——同一套硬件公理。
3. **Ragged attention 的胜负手是 layout**：`[token, head_num, head_size]` + combined KV + stride load，同时服务「少 transpose / Mosaic 静态维 / GQA 提高 matmul 强度 / 减半 KV 加载」。
4. **别低估 KV cache writing**：V0 prefill 单层里 writing 可到约一半时间，而带宽利用率只有 **0.3%**——瓶颈在 **scatter 频率**，不在理论峰值带宽。
5. **服务路径上的重编译是产品级事故**：目标不是「能编译」，而是 **warmup 后拓扑冻结**；动态 slice 请放 CPU，TPU 只吃 pad 好的静态子图。
6. **多卡通信要按真实切片拓扑算账**：v6e-8 按 **双向 224 GB/s 的 1D ring** 估算，公式给出约 **55%** utilization；再修 **ring 算法 + 环序 `[0,2,4,6,7,5,3,1]`**，可再吃 **>30%**。
7. **集体通信优化要匹配并行编程模型**：collective-matmul 偏 SPMD，而当时栈偏 MPMD——路线图项不等于可立即合并的 PR。
8. **V1 与社区改动是「无声加速器」**：scheduler、混合 batch、上游 kernel/配置可能某天直接送 **10%+**；TPU 专线优化要与主干版本对齐。
9. **编译时间是体验与容量规划的一部分**：经验法 **5–10 s/图 × ~10 图 ≈ 2 min**，加上 sampler/encoder → **2–3 min**；需要 persistent compilation cache。
10. **拆分 serving 在 TPU 上多一道「网络 + 编译」耦合**：ICI vs DCN、非全连接拓扑、以及 slice KV 时避免重编译——不能只抄 GPU 的 P/D runbook。

---

## 21. 数字核对与口播勘误

| 主题 | 屏幕 / 权威来源 | 口播或 ASR |
| --- | --- | --- |
| 场次日期 | **April 24, 2025** | — |
| 片长 | **1:03:59** | — |
| 主讲姓名 / 头衔 | **Chengji Yao** · Staff Software Engineer at Google | ASR「Chenji / Chen Jie」；口播有时说 software engineer |
| Committer | 口播确认近期成为 **vLLM committer** | 标题页未印该头衔 |
| v0.8.4 贡献 | **180** commits · **84** contributors · **25** new | 口播一致 |
| MLA kernel | **3×** speedup · PR **#16173** | — |
| 星标 | 曲线标注 **Apr 10, 2025 · 43,988**；底部 **Millions of Downloads**、**>1000 Contributors**、**>20 Sponsors** | 口播 **>45,000** |
| Meetup | **NYC · May 7**；下两场 **May 8 / May 29** | — |
| 8B 吞吐 | **v6e-1 \| BF16 \| 1800/128**：**2.4 → 8.2** Reqs/s（**2/18/2025 → 4/10/2025**） | 「100 1,800」听写；「more than 3×」≈ **3.4×** |
| 70B 吞吐 | **v6e-8 \| BF16 \| 1800/128**：**3.37 → 6.1** Reqs/s | 「almost 2×」≈ **1.8×** |
| 寄存器 | **8 × 128 of 32-bit** | — |
| Padding 例 | **12×320** → pad 到 8×128 倍数，**6** registers | ASR「eight six」混乱，以屏幕为准 |
| KV writing 带宽利用率 | **0.3%** | 一致 |
| 旧 layout / 写次数 | **(num_kv_heads, num_pages, page_size, head_size)**；**2 × token_num × num_kv_heads** 次 | — |
| 新 layout | **(num_pages, page_size, num_kv_heads, head_size)**；频率 → **token_num** | — |
| Page 写原型 | 口播 V0 约 **10×** | — |
| ICI | **Bi-Directional 224 GB/s**；利用率公式得 **≈55%**；`token_num=4096` · Llama **70B** · **v6e-8** | 口播「four directional」解释官网口径 |
| 环序 | **`[0, 2, 4, 6, 7, 5, 3, 1]`** | ASR「1 2 4 6 and 7 5 3 1」 |
| 通信提升 | 口播 **>30%** | — |
| 社区额外增益 | 口播约 **10%+** | — |
| 编译时间 | 约 **5–10 s/图**、约 **10** 图、合计约 **2–3 min** | — |
| Llama 70B heads | **Q=64 / KV=8**；**TP=8** 时每卡 KV head **1** | — |
| Future | **Ironwood TPU**；PP / Context Parallel 等 | ASR「iron or TPU」 |
| 专名 ASR | **vLLM**→V LVM/VOM/BLM；**Pallas**→part/PowerAuth；**HBM/VMEM**→HBMM/V men；**MXU**；**ICI/DCN**；**Mosaic**；**XLA/HLO**；**GQA**；**OpenRLHF**；**VeRL**→Veral；**smolvlm**→smolvim；**Matryoshka**；**TorchAO**；**Chengji**；**Sasa**→Sasha/Sacha；**Goin**→Gowan | 正文已按屏幕校正 |

---

## 22. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本场视频 | https://www.youtube.com/watch?v=_XADZ-uK0qI |
| 投影片 | https://docs.google.com/presentation/d/1TUPpcQJ2uIfOLkvTcsdg16phcAPWUUrP/ |
| Office Hours 报名 | https://red.ht/office-hours |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |

---

## 23. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–04:32 | 开场、嘉宾介绍、Housekeeping、观众城市点名 |
| 04:32–11:41 | What’s New：v0.8.4 预告、About vLLM、Red Hat 贡献与产品图 |
| 11:41–18:29 | 两篇博客 + v0.8.4 详细亮点（模型/API/硬件/Performance/V1） |
| 18:29–21:16 | Chengji 登场；Agenda；**2.4→8.2 / 3.37→6.1** 曲线 |
| 21:16–27:14 | Software Stack；TPU Basics（**8×128**、末两维、padding） |
| 27:14–35:31 | Ragged Paged Attention（签名、算法、layout、combined KV） |
| 35:31–38:16 | KV cache writing（**0.3%**、layout、**10×** 原型、V1 WIP） |
| 38:16–42:14 | Fix Recompilation（拓扑一致、CPU 准备输入、子图 padding） |
| 42:14–46:38 | Communication（torus / v6e-8 ring、**224 GB/s**、**55%**、环序、**>30%**） |
| 46:38–49:59 | Community 收益；Future Plan（含 **Ironwood**） |
| 50:03–01:03:54 | Q&A（拓扑演进、编译时长、head 整除、prefix cache、镜像体积、softmax、P/D、与 GPU 差异）与收尾 |

