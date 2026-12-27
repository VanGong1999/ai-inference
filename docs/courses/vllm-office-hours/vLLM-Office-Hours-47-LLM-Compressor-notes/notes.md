# vLLM Office Hours #47｜LLM Compressor Update：DDP 与增强 Offloading（2026-04-16）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——开场与近两周生态更新、**LLM Compressor v0.10** 专题（**compressed-tensors 原生 Offloading**、五种 Offload 模式、**Distributed Data Parallel / DDP** 下的 Sequential Onloading、**GPTQ / AutoRound / AWQ** 的通信图、示例代码与加速表），以及全部 Q&A（含 mid-talk 问答）。重点已用 **加粗** 标出。
>
> 关键课件截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #47] LLM Compressor Update - April 16, 2026** |
| 视频 | https://www.youtube.com/watch?v=D-n_HbE4td8 |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下约 **第 14** 集；用户 1–51 范围中的 **第 14** 集） |
| 时长 | **约 47:49**（本地 `ffprobe` **2868.47 s**；源片 **1920×1080**） |
| 上传日期 | **2026-04-17**（YouTube `upload_date` **20260417**；场次日期 **April 16, 2026**） |
| 频道 | **Red Hat** |
| 主持 | **Saša Zelenović**（Sr. Manager, Technical Marketing, Red Hat AI） |
| 项目更新 | **Michael Goin**（Sr. Principal Engineer, Red Hat AI · **vLLM Core Maintainer**） |
| 专题主讲 | **Kyle Sayers**、**Charles Hernandez**（均为 Sr. Machine Learning Engineer, Red Hat AI · Model Optimization / **LLM Compressor** 核心贡献者） |
| 官方投影片 | [Google Slides](https://docs.google.com/presentation/d/1qTRzOXYJVRUamSkJtXq7Cr96ISP8zjSg_flIX_r392s)（导出 PDF **35** 页，**960×540 pts** → 本笔记统一 **1920×1080**） |
| LLM Compressor v0.10 | https://github.com/vllm-project/llm-compressor/releases/tag/0.10.0 |
| Roadmap RFC | https://github.com/vllm-project/llm-compressor/issues/2624 |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |

**章节（视频描述 / yt-dlp chapters）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Introduction and welcome |
| 01:58 | vLLM community update |
| 08:39 | Overview of LLM Compressor, DDP support and distributed workflows, enhanced offloading capabilities |
| 34:19 | Q&A and discussion |

（口播约 **19:03** 起有 mid-talk 聊天问答；约 **30:37** 起进入更多 Q&A；描述时间戳 **34:19** 标为正式 Q&A 段。收尾 Thank you 页只放在收束小节，**不**冒充问答截图。）

**字幕说明**：本集 **`yt-dlp --write-auto-sub` 遇 HTTP 429**；改用 info.json 内 YouTube **timedtext `en` json3** 成功拉取并转成 SRT（约 **86 KB** / **1293** cues）。TubeAlfred 因 **额度不足（0 credits）** 未用。专名、数字、表格以**屏幕与官方投影片为准**；口播 ASR 常见误差（**vLLM**→VLM、**Saša**→Sasha、**Goin**→Going、**Hernandez**→Fernandez、**LLM Compressor**→LM Compressor、**compressed-tensors**→compress sensor、**GPTQ / AWQ / AutoRound**、**Qwen3**→Quant 3、**GSM8K**→GSMA K、**MXFP4 / NVFP4**→MBFE4 等）见文末「数字核对与口播勘误」。不确定处标 **「以屏幕为准」**。

**画面说明**：本场无独立 live demo 终端；画面以官方 Google Slides 导出放大为 **1920×1080** 完整 16:9（未左右裁切）。Sequential Calibration / Sequential Onloading+DDP 为动画多帧，笔记保留关键中间态。**不以**结尾 Thank you 页冒充问答画面。

**范围**：仅本集 Office Hours **#47**。不含后续 Apr 30 Performance Triage、May 14 Agents、May 28 Intel CPU 正文。

---

## 目录

1. [开场与嘉宾](#1-开场与嘉宾)
2. [后续 Office Hours 预告](#2-后续-office-hours-预告)
3. [vLLM 生态速览](#3-vllm-生态速览)
4. [近两周：Codex × HF Jobs OCR、Korea Meetup、Qwen3.6](#4-近两周codex--hf-jobs-ocrkorea-meetupqwen36)
5. [专题交接：LLM Compressor v0.10 议程](#5-专题交接llm-compressor-v010-议程)
6. [LLM Compressor 在推理链路中的位置](#6-llm-compressor-在推理链路中的位置)
7. [Layer-Sequential Calibration：为什么要 Offload](#7-layer-sequential-calibration为什么要-offload)
8. [从 Accelerate 迁到 compressed-tensors 原生 Offloading](#8-从-accelerate-迁到-compressed-tensors-原生-offloading)
9. [Offload Cache 抽象与五种 Offload 模式](#9-offload-cache-抽象与五种-offload-模式)
10. [代码：`auto_offload` 单进程与分布式](#10-代码auto_offload-单进程与分布式)
11. [DDP：为什么需要、与 Sequential Onloading 如何配合](#11-ddp为什么需要与-sequential-onloading-如何配合)
12. [GPTQ + DDP 通信图](#12-gptq--ddp-通信图)
13. [AutoRound + DDP 通信图](#13-autoround--ddp-通信图)
14. [AWQ + DDP 通信图](#14-awq--ddp-通信图)
15. [DDP 示例代码（Qwen3-30B-A3B AWQ）](#15-ddp-示例代码qwen3-30b-a3b-awq)
16. [DDP Speedups 表（以屏幕为准）](#16-ddp-speedups-表以屏幕为准)
17. [Next Steps：v0.11+ Roadmap](#17-next-stepsv011-roadmap)
18. [Q&A 全记录](#18-qa-全记录)
19. [工程经验](#19-工程经验)
20. [数字核对与口播勘误](#20-数字核对与口播勘误)
21. [本场关键链接速查](#21-本场关键链接速查)
22. [附录：本场时间线](#22-附录本场时间线)

---

## 1. 开场与嘉宾

![Office Hours 47 标题页与嘉宾](slides/01_title.webp)

**Saša Zelenović** 开场：欢迎大家「一周后再见」——上周是 **vLLM Omni** 专场，本周专题是 **LLM Compressor** 更新。他自嘲：搬到 vLLM 的 Google 幻灯片模板后，名字有时不再印在标题旁，但自己仍是 Red Hat **Technical Marketing**。同场嘉宾：

- **Michael Goin**：vLLM **Core Maintainer**，Red Hat AI
- **Kyle Sayers**、**Charles Hernandez**：Red Hat AI **Model Optimization** 团队；Saša 说「凡压缩 / LLM Compressor 的问题，我都先问他们」

投影片标题完整写为：**Special Topic: LLM Compressor Update: Distributed Data Parallel (DDP) and Enhanced Offloading Support · April 16, 2026**。

惯例：会议全程录像，会发到社交平台与 YouTube 播放列表；幻灯片链接也会写进视频描述。本周**没有**新的 vLLM 版本发布（上周才一口气讲过多个 release，并在 X 上发了约 **8 分钟**短视频）；Michael 先做社区速览，再交给 Kyle / Charles。

---

## 2. 后续 Office Hours 预告

![近两周更新与后续 Office Hours](slides/02_whats_new_upcoming.webp)

投影片「What's new in the past two weeks?」分两栏：

**vLLM Project Update**

- Using **Codex** and **HF Jobs** for cheap batch processing with vLLM
- **vLLM Korea Meetup 2026**
- **Qwen3.6** Release

**Upcoming vLLM Office Hours Sessions**

- **[TODAY]** LLM Compressor Update: DDP and Enhanced Offloading Support
- **[Apr 30]** Deep dive into vLLM performance triage
- **[May 14]** Latest Trends in AI Agent Applications and vLLM
- **[May 28]** vLLM on Intel CPUs: Benchmarks and how to get started

报名与往期录像入口写在页上（`Register for all sessions here` / `View previous recordings here` → 实际入口为 **red.ht/office-hours** 与 YouTube 播放列表）。

口播补充：讲完今天会**回到双周节奏**；今天是「周更」特例。

---

## 3. vLLM 生态速览

![What is vLLM 生态指标](slides/03_vllm_ecosystem.webp)

**Michael Goin**：先确认大家知道 **vLLM**——生产环境 LLM 服务的事实标准之一，最受欢迎的开源推理引擎。

屏幕要点（**以投影片为准**）：

- **75K+** GitHub stars；约 **2000+** PRs/月
- 每天数百万 GPU 小时在跑
- Slack **13K+**（`slack.vllm.ai`）
- **>2500** 贡献者，来自 **>50** 家主要公司；源自 UC Berkeley，现已进入 Meta / Amazon / Mistral / LinkedIn / Microsoft / Google 等生产场景
- 上手命令：

```bash
$ uv pip install vllm --torch-backend=auto
$ vllm serve deepseek-ai/DeepSeek-V3.2 -tp 8
```

- **Broad Model Support（>100 arches）**：Llama / DeepSeek / Qwen / GPT-OSS / Gemma / Mistral / Phi / Granite / Cohere …
- **Flexible Device Parallelism**：Tensor / Pipeline / Expert / Data / Context Parallel；**Disagg Prefill/Decode**、**Disagg Encoder**
- **Wide Hardware Support**：CUDA、ROCm、Gaudi/XPU、TPU、Neuron、Ascend、CPU、Metal、MACA、RBLN、Spyre、MLU、Kunlun …
- 侧栏生态：**LLM Compressor**、**vLLM Semantic Router** 等（本日压缩机是生态一环；另有 Omni、GuideLLM、Speculators 等口播提及）

Michael 还预告：团队正在推一版大的 **0.20**，对接 **Torch 2.11** 与 **CUDA 13**——「敬请期待」，本场不展开 release notes。

---

## 4. 近两周：Codex × HF Jobs OCR、Korea Meetup、Qwen3.6

### 4.1 Hugging Face：用 Codex + HF Jobs 做便宜 OCR 批处理

![Codex and HF Jobs blog](slides/04_codex_hf_jobs.webp)

博客：https://huggingface.co/blog/nielsr/ocr-papers-jobs

Michael：Hugging Face 同事写了一篇很酷的文——他们给「papers every day」类服务搭了高效 **OCR** 流水线（把每天上百篇 AI 论文做成可检索、带摘要与标签的前端，有点像「更好用的 arXiv」）。实现上用 **vLLM** 跑 **Chandra OCR** 模型，跑在便宜的 **L40** GPU 上；流水线本身还借助 **Codex** 生成——「用闭源模型帮你搭更省钱的开源工具链」。至少说明 ChatGPT 系对 **vLLM** 用得很熟。

### 4.2 vLLM Korea Meetup 2026

![vLLM Korea Meetup 2026](slides/05_korea_meetup.webp)

博客：https://vllm.ai/blog/vllm-korea-meetup-2026

第二次韩国 Meetup（去年已有一届）。演讲方涵盖 **Samsung、Naver Cloud、Rebellions、Upstage AI、SqueezeBits**，以及 Red Hat。Michael 推荐读完整篇，看社区在韩国 / 开源推理生产上的广度。

### 4.3 Qwen3.6 发布

![Qwen3.6 Release](slides/06_qwen36_release.webp)

Recipes 入口（屏幕）：https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html

Michael：就在当天，**Qwen** 放出 **Qwen3.6** 开源线的第一批——约 **35B** 参数量级的 **medium MoE**，定位替换同尺寸段的 **Qwen3.5**。他特别对照此前被热捧的 **27B dense Qwen3.5**：这次 MoE 证明「MoE 不是死胡同」，在 **active 参数更少** 的前提下仍可比 dense 更高效、更快。**架构无变**，在 vLLM 上像 Qwen3.5 一样 **plug-and-play**。感谢 Qwen 团队。

随后交接：**Kyle & Charles → LLM Compressor**。

---

## 5. 专题交接：LLM Compressor v0.10 议程

![Today’s special topic](slides/07_special_topic.webp)

![Model Optimization with LLM Compressor v0.10 议程](slides/08_agenda_v010.webp)

**Kyle Sayers** 与 **Charles Hernandez** 自我介绍：同属 Red Hat AI Model Optimization，是 **LLM Compressor** 核心贡献者。

**LLM Compressor**：挂在 **vLLM** 组织下的库，提供把大模型**优化后部署**（通常是量化算法）的工具与框架。本场聚焦最近 **v0.10** 的两大块：

1. **Native Offloading** 重构  
2. **Distributed Model Compression（DDP）**

共同目标：用**尽量少的 GPU** 去压缩**极大模型**。

议程细目（屏幕）：

- Native Offloading  
  - How is offloading used in LLM Compressor?  
  - Native offloading implementations  
  - Offloading Options  
- Distributed Model Compression  
  - Data Pipelines  
  - Algorithms（**GPTQ, AWQ, AutoRound**）  
- Q2 Roadmap  
  - LLM Compressor / vLLM Quantization  

Release 标签：`github.com/vllm-project/llm-compressor/releases/tag/0.10.0`

---

## 6. LLM Compressor 在推理链路中的位置

![LLM Compressor 管线示意](slides/09_llm_compressor_pipeline.webp)

屏幕两行定位：

- **Optimize your model for deployment in vLLM**
- **Maintained by the Model Optimization team at Red Hat**

管线直觉（口播 + 示意图）：

1. 左侧：你的 **HF Model** / Hub 模型 / 已有预压缩模型 + 你的 **Dataset**  
2. 中间：**Compression Framework**——**GPTQ、SparseGPT、AWQ、…** 等算法，产出 **Compressed Model Checkpoint**（**compressed-tensors** 格式）  
3. 右侧：在 **vLLM** 上做 **Performant Inference** → **Faster and Cheaper Deployments**

与 vLLM 不同的工程挑战：量化通常需要 **calibration** 才能拉高 **accuracy recovery**；LLM Compressor 默认用 **Layer-Sequential Calibration**，整模长期 **offload**，只把当前层 **onload** 到 GPU——这样才能在 **单卡或少数卡** 上压 **万亿参数级** 模型。

---

## 7. Layer-Sequential Calibration：为什么要 Offload

![Layer-Sequential Calibration 总览](slides/10_layer_sequential_overview.webp)

![AUX 附着第 1 个 Decoder Layer](slides/11_layer_sequential_aux1.webp)

![AUX 下移到第 2 层](slides/12_layer_sequential_aux2.webp)

![AUX 下移到第 3 层](slides/13_layer_sequential_aux3.webp)

![AUX 到达更深层 / 近 LM Head](slides/14_layer_sequential_aux4.webp)

**Calibrate One Layer at a Time**（屏幕要点）：

- **Time to first token does not matter; only throughput**——压缩作业关心吞吐，不关心服务 TTFT  
- 把模型按层切开：启发式用 **`no_split_modules`**；目标是 **每一层能塞进一张 GPU**  
- 上一层的输出当作下一层的输入  
- 右侧堆叠：**Embedding → Llama Decoder Layer × N → LM Head**；动画里的 **AUX** 表示当前被挂上校准 / 量化逻辑的那一层

口播流程：模型 → 拆成 decoder layers → **整份校准集**跑过当前层 → **保存该层全部输出** → 下一层 onload → 重复。吞吐特征接近「整模在 GPU」，但峰值显存只覆盖**当前层 + 必要激活**，而不是整模权重。

代价：必须有一套可靠的 **offloading** 实现。过去依赖 Hugging Face **Accelerate**；v0.10 起换成 **compressed-tensors（CT）原生**。

---

## 8. 从 Accelerate 迁到 compressed-tensors 原生 Offloading

![Migration from Accelerate to CT-native Offloading](slides/15_migrate_ct_offloading.webp)

屏幕 **Important**：

> **LLM Compressor v0.10 will no longer utilize offloading logic provided by huggingface's accelerate library, instead opting to integrate with model offloading provided by compressed-tensors.**

**Benefits of Compressed-Tensors Offloading**（四条，**以屏幕为准**）：

1. **Built for dynamic workloads**——为 LLM Compressor 场景设计：参数会增删（如量化 **scales**），模块 offload 状态会动态变  
2. **Universal model compatibility**——Accelerate 架构导致许多 Transformers 模型不全支持，常要改模型定义；**CT offloading 不改模型定义**，对测过的 Transformers 定义透明可用  
3. **Better performance**——常更快、**峰值内存更低**：懒加载，**单个参数**用到才 onload（而不是整模块参数一把上）  
4. **Distributed support**——支持多 **rank** 协同的分布式 offload，方便并行工作负载共享同一份 offload

额外点名：此前要打补丁的 **`qwen2_audio`、`whisper`** 等，现在可不改模型定义就支持。

Kyle（过敏季嗓子不好）：旧 Accelerate 方案当年很香，直接挂在 HF Transformers 定义上；但扩展到「新参数 / 分布式 / 更多模型」时碰到天花板，于是「撕掉重写」成 CT-native。

---

## 9. Offload Cache 抽象与五种 Offload 模式

![Offload Cache Base Class](slides/16_offload_cache_abstraction.webp)

核心抽象：**Offload Cache**（ABC）

- 维护 **`name → offloaded tensor`** 映射（来自 `module._parameters` / `_buffers`）  
- 子类实现 **`onload` / `offload`**：例如 CPU offload 就是「CPU tensor → GPU」与反向  
- 与 **`torch.nn.Module`** 自然对接：把 `module._parameters` / `_buffers` 换成 `cache_cls.from_mapping(...)`  
- 屏幕示例片段（示意，**以屏幕代码为准**）：

```python
# names -> offloaded tensors
offloaded_values: dict[str, torch.Tensor]
# ...
module._parameters = cache_cls.from_mapping(module._parameters, onload_device)
module._buffers = cache_cls.from_mapping(module._buffers, onload_device)

def onload(self, offloaded: torch.Tensor | None) -> torch.Tensor:
    return send_tensors(offloaded, device=self.onload_device, copy=False)

def offload(self, tensor: torch.Tensor | None) -> torch.Tensor:
    return send_tensors(tensor, device=self.offload_device, copy=False)
```

![Offload Modes for Large Models](slides/17_offload_modes.webp)

**五种形态（屏幕两行）**：

| | Disk Offload | CPU Offload | GPU Offload |
| --- | --- | --- | --- |
| **Single Process** | ✅ | ✅ | ✅ |
| **Distributed Processes** | ✅ | ✅（**`/dev/shm`** 共享内存） | 🚧 **In Progress**（虚线框） |

口播要点：

- **Disk**：可 **zero-copy**——若权重已在盘上，不立刻再拷一份，直到参数被修改才写  
- **CPU**：经典路径；多进程用 OS **shared memory**，多进程持有同一数据指针，异步读写而**不必**每进程复制整份 CPU 权重  
- **Disk 分布式**：盘本身是共享设备，读写异步即可  
- **GPU Offload**：类似 **FSDP** 把参数散布在多卡；在有 **NVLink** 等互联时，GPU↔GPU 吞吐常优于绕 CPU。屏幕标明分布式 GPU offload 仍在施工——这也是后续「有望超过近似线性加速」的关键缺口（见 Q&A）

实现落在 **compressed-tensors**；通过 **`offloaded_model` context** 拦截 `from_pretrained`，把加载替换成 CT offload。

---

## 10. 代码：`auto_offload` 单进程与分布式

![Loading Models with auto_offload](slides/18_auto_offload_single.webp)

```python
from compressed_tensors.offload import offloaded_model

with offloaded_model():
    AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto_offload",
        offload_folder="./offload_folder",
    )
```

- **`device_map="auto_offload"`**：走 CT 路径  
- **`offload_folder`**：磁盘 offload 时新 tensor 的落盘目录  

![Loading Distributed Models with auto_offload](slides/19_auto_offload_distributed.webp)

```python
from compressed_tensors.offload import dist_init, offloaded_model

dist_init()  # initialize distributed process group
with offloaded_model():  # enables CT offloading
    AutoModelForCausalLM.from_pretrained(
        model_id,
        device_map="auto_offload",  # set device map
        offload_folder="./offload_folder",
    )
```

口播：若进程组已初始化，`offloaded_model` 会检测分布式上下文——**只加载模型一次**，之后的 offload 在各进程间**共享**。这正是 Charles 讲的 DDP 算法的底座。

---

## 11. DDP：为什么需要、与 Sequential Onloading 如何配合

![DDP 章节页](slides/20_ddp_section.webp)

**Charles Hernandez**：v0.10 大做原生 offload，一大动机就是解锁 **DDP**。极大模型量化曾经要 **一整天**；无论对内发模型还是对外可用性，都必须加速。

![Sequential Onloading + DDP（动画起始）](slides/21_sequential_ddp_1.webp)

![Sequential Onloading + DDP：模块 onload](slides/22_sequential_ddp_2.webp)

![Sequential Onloading + DDP：双卡前向](slides/23_sequential_ddp_3.webp)

![Sequential Onloading + DDP：通信步](slides/24_sequential_ddp_4.webp)

![Sequential Onloading + DDP：assign 量化](slides/25_sequential_ddp_5.webp)

![Sequential Onloading + DDP：写回前](slides/26_sequential_ddp_6.webp)

![Sequential Onloading + DDP：量化结果写回 offload](slides/27_sequential_ddp_7.webp)

（投影片 **21–27** 为同一主题动画的多帧：模块在 **CPU/Disk offload** 与 **GPU0 / GPU1** 之间 onload、跑激活、通信、写回量化结果。Charles 笑称：他和 Kyle **故意没对齐**画图风格，和前面 Sequential Calibration 图「各画各的」。）

相对「无 DDP 的 Sequential Onloading」的差异（口播）：

1. 仍有两卡（或多卡）；大量模块停在 CPU/Disk  
2. 当前要校准 / 量化的模块被 **onload**；用上一 chunk 存下的激活跑 forward  
3. 然后出现 **通信步**（算法相关，见下）  
4. 再 **应用量化** 并 **更新 offload**，把量化结果记回去（图上「斜线 / 非实心」表示已量化）  

朴素做法：两卡都做完整量化 → **重复劳动**，且一卡可能空闲在通信上。更优：按模块 **assign** 给不同 GPU 量化，再 **broadcast** 同步——具体取决于算法。

---

## 12. GPTQ + DDP 通信图

![GPTQ + DDP](slides/28_gptq_ddp.webp)

口播（Charles）：**GPTQ** 是他们在 **v0.10** 里先收完的一条；其它算法后来也补齐。

流水线直觉：

1. **Forward（Accumulate）**：各 rank 用自己的数据分片跑当前模块，累积统计量——GPTQ 下是 **Hessian**  
2. 数据已分片 ⇒ Hessian 必须先 **reduce / 合并**（通信 #1），才能安全量化  
3. **Assign**：各 rank 只量化自己分到的模块子集  
4. **Broadcast**：把量化结果广播回去，全员状态一致（通信 #2）

因此 GPTQ+DDP 典型是 **量化前一次通信 + 量化后一次通信**。Charles 强调：v0.10 里 GPTQ 这条路径是标杆实现。

---

## 13. AutoRound + DDP 通信图

![Autoround + DDP](slides/29_autoround_ddp.webp)

**AutoRound**：累积的是 **gradient**，需要跨 rank **All-Reduce**。

策略差异：拿到合并后的梯度后，**各 rank 同时做量化（允许重复算力）**，从而**省掉**再一次「assign+broadcast」式通信——因为「多算一点」往往比「再同步一次」更划算。口播：main 上 AutoRound 已可用；实现上还得到 **Intel**（AutoRound 原作者方）等社区助力。

---

## 14. AWQ + DDP 通信图

![AWQ + DDP](slides/30_awq_ddp.webp)

**AWQ** 最绕：

1. 先累积 **activation means**，再 **All-Reduce**（通信 #1）  
2. 然后对多组候选量化设定做搜索：算误差、找最优（图上的 **All Reduce Loss / Smooth** 等步）  
3. **不做「按模块切分」的 module-parallel**：每个 rank 用**自己那份数据**对**全部模块**算误差——避免复杂的数据协调  
4. 误差汇总后再做最终的 AWQ smooth / 量化（图上虚线蓝模块 + 橙色误差）

口播：最复杂，但实测能快很多；网格搜索的数据量近似按 GPU 数 **1/N** 缩放（见 Q&A）。

---

## 15. DDP 示例代码（Qwen3-30B-A3B AWQ）

![DDP Example 代码](slides/31_ddp_example_code.webp)

屏幕标注 **1 / 2 / 2.5 / 3.5**（Charles 口播对照）：

1. **`init_dist()`** + **`with load_offloaded_model():`**（或等价 offload context）——分布式 + offload  
2. **`device_map="auto_offload"`**  
2.5（橙色，**可选**）：**`get_rank_partition(...)`** 按 rank 切校准数据——若 8 卡还往 CPU offload，却把同一份数据加载 8 次再卸到 CPU，会很疼；内存紧时建议切分。磁盘 offload 或 CPU 内存充裕时可偷懒不切  
3.5 **`torchrun --nproc_per_node=2 qwen3_moe_example_ddp.py`**

其它屏幕可见设定（**以屏幕为准**）：

- **`MODEL_ID`**：`Qwen/Qwen3-30B-A3B`  
- Dataset：`HuggingFaceH4/ultrachat_200k`，split `train_sft`  
- **`NUM_CALIBRATION_SAMPLES = 256`**，**`MAX_SEQUENCE_LENGTH = 512`**  
- Recipe：**`AWQModifier`**，`scheme='W4A16'`，`targets=["Linear"]`，ignore **`lm_head`** 与 MoE gate 一类（屏幕正则形如 `re:.*mlp.gate$`）  
- 收尾调用 **`oneshot(...)`**

口播总结：从普通 LLM Compressor 脚本迁到 DDP，真正要改的通常只有 **三四处**（外加硬件与 `torchrun`）。

---

## 16. DDP Speedups 表（以屏幕为准）

![DDP Speedups](slides/32_ddp_speedups.webp)

**重要**：下表数字全部来自投影片；这是 **量化作业墙钟时间 / 显存**，**不是**推理 Acceptance Rate，也**不要**把「Time 变小」误读成「模型推理加速比」。加速比 = 单卡时间 ÷ 多卡时间（同模型同算法）。

### GPTQ（上表）

列名：`model_id` / `world_size` / `max_time` / `max_memory`  
（**`max_time` 单位屏幕未标注**；结合量级与口播「~750 → ~372 → ~264」，笔记按**秒**理解较合理，**以屏幕为准**。`max_memory` 量级像 **GB**。）

| model_id | world_size | max_time | max_memory |
| --- | ---: | ---: | ---: |
| Meta-Llama-3-8B-Instruct | 1 | **745.03** | **5.82** |
| Meta-Llama-3-8B-Instruct | 2 | **372.20** | **5.57** |
| Meta-Llama-3-8B-Instruct | 4 | **264.07** | **5.82** |
| Qwen3-30B-A3B | 1 | **14207.53** | **6.56** |
| Qwen3-30B-A3B | 2 | **7018.25** | **6.36** |
| Qwen3-30B-A3B | 4 | **3694.46** | **6.36** |

推得的墙钟加速（同模型）：

- Llama-3-8B GPTQ：1→2 ≈ **2.00×**；1→4 ≈ **2.82×**（口播「大约砍到三分之一」）  
- Qwen3-30B-A3B GPTQ：1→2 ≈ **2.02×**；1→4 ≈ **3.85×**

### AWQ（下表）

列名明确：**Time (min)** / **Mem (GB)**

| Model | GPUs | Time (min) | Mem (GB) |
| --- | ---: | ---: | ---: |
| Meta-Llama-3-8B-Instruct-awq-asym | **4** | **2.40** | **4.99** |
| Meta-Llama-3-8B-Instruct-awq-asym | **1** | **7.02** | **10.20** |
| Qwen3-30B-A3B-awq-sym-DDP4 | **4** | **143.90** | **3.36** |
| Qwen3-30B-A3B-awq-sym | **1** | **459.65** | **4.13** |

- Llama AWQ：1→4 时间 **7.02 → 2.40 min** ≈ **2.93×**；峰值显存 **10.20 → 4.99 GB**  
- Qwen3-30B AWQ：1→4 时间 **459.65 → 143.90 min** ≈ **3.19×**  
  - 口播：`450/60`「六个多小时」量级 → 4 卡收到约 **2.4 小时**；若作业本要跑 **24h**，收到数小时是质变  

趋势口播：**近似线性**；GPU 再多时 **onload/offload 与其它开销**开始占主导，加速会**衰减**。团队还在并行化压缩管线深处（如某些 calibration context）。

附带收益：做 GPTQ+DDP 时发现 **准确率变好**，从而揪出原 GPTQ 实现里 Hessian 累积的浮点误差；回改后单机路径也受益，口播约 **1–5% error improvement**（多模型测试）。

---

## 17. Next Steps：v0.11+ Roadmap

![Next Steps / Q2 2026 Roadmap](slides/33_next_steps_roadmap.webp)

屏幕 **v0.11 and beyond**（另有 GitHub issue 标题形如 **Q2 2026 Roadmap (WIP) #2624**）：

- Deeper **MXFP4** Support；社区贡献的 **iMatrixObserver**  
- Compatibility with **Transformers v5**  
- **NVFP4** w/ **micro-rotations（transforms）**  
- Benchmarking across all modifiers  
- Adding **1,2,3,5,6,7-bit** formats  
- Support for models published in other quantization formats（**DeepSeek V3.2**、**MiniMax M2.5/M2.7**）  
- Support for models **not in Transformers**  
- **Lifecycle Refactor**

链接：https://github.com/vllm-project/llm-compressor/issues/2624  

另有 **1-minute user survey** 与 RFCs——欢迎反馈痛点。Charles：v0.10 大块是 offload+DDP；v0.11 想回到更多「常规量化能力」与格式/集成工作。

---

## 18. Q&A 全记录

（问答穿插在专题中与 34:19 之后；屏幕多停留在 Roadmap / Get involved 页。**不用** Thank you 页充当问答截图。）

### Mid-talk Q1（Ryan）：Offloading 是否只在「模型装不进 GPU」时才用？

**Kyle**：通常 **总是 offload**——既为流程统一，也为校准数据本身腾空间。极小模型可配置整模常驻，但校准激活也很贵：例如约 **512** 条样本时，口播提到激活侧可到 **数十 GB** 量级（ASR 一度听成 “500 50 GB”，**以口播语境「很大」为准，勿当精确规格**）。所以「某种程度的 offload」往往免不了；越大模越是默认。

### Mid-talk Q2（Muhammad）：CT offloading 如何影响多机 / 分布式大工作流？

**Kyle**：这套 offload 已用一段时间，见到 **接近线性** 的加速；共享 offload 在正确性上站得住。欢迎更具体的怀疑点，可再展开实现。

### Mid-talk Q3（Ryan）：AWQ 为何必须先合并各 GPU 的 activation error，再决定每个 module 怎么量化？

**Charles**：AWQ 的缩放依赖 **activation 幅度**（平均激活）。必须先得到全局一致的激活统计，再进入误差网格；否则各 rank 测的 scale 候选集合对不齐，**没法把误差加总**（例：一边试 1/3/5，一边试 1/6/7）。

### Mid-talk Q4（Michael 抛砖）：Offload / 内存效率还有多少油水？

**Charles**：Kyle 标出的 **分布式 GPU offload（FSDP 风格）** 仍是大缺口——目标是模型若能铺在 8 卡上，就 **完全不必** CPU/Disk offload。今天还做不到「八卡刚好装下就零 off-device」。打通后可能进入 **超线性** 另一范式。  
**Kyle**：数据搬运与计算的 **overlap** 也还有空间；已有部分「边跑边 onload 下一批校准样本」的支持，但远未挖尽。眼前这套核心实现，主要是在解锁表上的 **近似线性** 加速。

### Q5（Ryan，~34:19）：有没有「一般压缩」的加速评测？相对「原生 AWQ」改动带来多少加速？

**Clarification**：LLM Compressor **自有 AWQ 实现**；量化发生在 **独立库**，产物再拿到 **vLLM** 上推理。**推理速度**由最终量化格式决定，本场数字谈的是 **「完成量化有多快」**，不是推理 tok/s。

**Charles**：大头开销已并行化，整体接近线性。AWQ 特别慢——整集数据上反复试量化、看误差——DDP 把数据并行推到接近上限后，剩下主要是 onload/offload 等开销。表上 **Qwen3-30B AWQ** 从约 **459 min** 量级收到约 **144 min**，观感就是「六小时级 → 两小时级」。

### Q6（Andy）：网格搜索本身有加速吗？

**Charles**：曾想过「每 rank 负责不同 grid 点」，但实践上更合理的是：**全 rank 都跑完整搜索逻辑，但各自只看 1/N 数据**（数据已在本地）。故网格搜索近似按 GPU 数 **正比加速**（4 卡 ≈ 四分之一数据量）。

### Q7（Andy）：如何验证 DDP 没有伤准确率？GPTQ vs AWQ？PPL / KLD？

**Charles**：

- **GPTQ**：很快看到 DDP **提升**准确率。根源是经典 Hessian 累积（含论文原始实现脉络）浮点误差大；DDP 自然引入的分段累积 + 再合并，误差更小。他们据此 **重写累积**，在若干模型上跑 **GSM8K** 与 **perplexity**，结论是明确变好（呼应前面 1–5% error）。  
- **AWQ**：更曲折——仓库里仍有 **AWQ regression** 相关 issue：某 CI 在加 DDP 后变差。他们同样修了激活累积浮点问题；之后出现 **怪象**：**GSM8K** 在多种模型/格式上变差，但 **perplexity 变好**。他怀疑 Hugging Face 评测路径 vs **vLLM** 评测路径不一致。正在用 Llama 3、Qwen 30B、Mixtral、VLM、MoE 等，加上 **GSM8K / WikiText PPL / MMLU** 把 AWQ 钉死。

### Q8：Roadmap 里最希望社区帮忙的是什么？

**Charles**：**Lifecycle Refactor** 是自己在啃的大票；更适合多人并行的是 **各种量化格式与 vLLM 集成**（口播还提到与相关组件对接）。欢迎翻 LLM Compressor issues。举例：**NVFP4 micro-rotations** 在 vLLM 侧可能已有能力，但还没和 compressed-tensors / Compressor **接好**——正是「学异构系统怎么粘在一起」的好入口。

### Q9（YouTube Live）：特定用例下如何挑选校准数据？

**Kyle**：校准数据的直觉 **不同于微调**。Compressor 里多数算法更「泛化」，数据集「几乎没那么重要」。团队常用 **UltraChat** 一类通用对话数据。理论上：代码模型用代码样本校准，可能换更好的 accuracy recovery；但 **任意像样的语言模型聊天集** 通常就够用。  
Michael：同意。

### Q10（概念澄清，Charles）：有人偏爱 AWQ、避开 GPTQ——心智模型要改

在 LLM Compressor 里要分清：

- **Transforms**（如 **AWQ、SmoothQuant、SpinQuant、QuIP…**）：**不直接**施加量化，而是让模型 **更好量化**  
- **Modifiers / 真正量化**（如 **GPTQ、AutoRound、Round-to-Nearest…**）：真正写入量化  

因此完全可以 **AWQ + GPTQ**；Charles 认为多数时候 **组合优于单用**。团队还在改善组合 UX。

### 收束与招聘

![Get involved with the vLLM Community](slides/34_get_involved.webp)

Michael：感谢听众与生态参与者。加入 **`slack.vllm.ai`**——有 **LLM Compressor** 频道可直接问 Kyle / Charles，还有 **sig-quantization** 讨论 vLLM / Compressor / 其它集成。Red Hat **在招人**。

Saša 追问招什么？Michael：runtime（vLLM）、**LLM Compressor / Speculators**、模型压缩与加速方法的 ML 研究、分布式 / Kubernetes 大规模推理、驻场企业部署、AI Developer Advocate……「有兴趣就 Slack 戳我们」。

下次：**两周后 April 30**（性能 triage 专场）。

![Thank you](slides/35_thank_you.webp)

（收尾页：Thank you, and see you next week! ——仅作收束，不作为问答配图。）

---

## 19. 工程经验

1. **压缩与服务的内存哲学相反**：vLLM 倾向尽量把模型放进加速器；LLM Compressor 默认 **整模 offload、按层 onload**，因为校准吞吐优先、TTFT 无关，且校准激活本身就很吃内存。  
2. **v0.10 = 撕掉 Accelerate，换 CT-native Offload**：换来动态参数、全模型定义兼容、懒加载峰值更低、以及 **分布式共享 offload**。  
3. **五种 offload 里先认清分布式缺口**：Disk / CPU（含 **`/dev/shm`）已通；分布式 GPU offload 仍 🚧——这是「零 off-device、冲击超线性」的钥匙。  
4. **DDP 不是换算法，是换数据与通信日程**：GPTQ≈Hessian reduce + assign/broadcast；AutoRound≈梯度 All-Reduce 后重复量化免二次同步；AWQ≈激活统计合并 + 全模块误差搜索（按数据并行）。  
5. **脚本迁 DDP 通常只改三四处**：`dist_init` / offload context、`device_map="auto_offload"`、可选 `get_rank_partition`、`torchrun --nproc_per_node=...`。  
6. **校准数据该不该按 rank 切**：CPU 内存紧且多卡时建议切；否则可能「加载 N 份再卸到 CPU」。磁盘 offload 或内存充裕可简化。  
7. **读加速表先分清单位与含义**：GPTQ 表 `max_time` 屏幕未写单位；AWQ 表明确是 **Time (min)**。数字是 **量化作业时间**，换算加速比时用「单卡时间/多卡时间」，**绝不是**推理 Acceptance Rate。  
8. **加速会随 GPU 数衰减**：近似线性后，onload/offload 与未并行化的边角开始主导；继续挖 overlap 与 GPU-resident 路径。  
9. **并行化有时能「顺便修好数值」**：GPTQ Hessian 累积误差是反例变正例；改完单机也受益（口播约 1–5% error）。  
10. **AWQ 准确率要以多指标交叉验证**：GSM8K 与 PPL 可能打架；分清 HF eval vs vLLM eval；CI regression issue 值得跟。  
11. **Transforms ≠ Quant modifiers**：AWQ 类先改分布，GPTQ/AutoRound 类才量化；生产上尝试 **组合**。  
12. **校准集别过度玄学**：通用 chat（如 UltraChat）通常够用；领域数据是加分项不是前提。  
13. **格式与集成是社区贡献甜点**：MXFP4 / NVFP4 micro-rotations、非 Transformers 权重、DeepSeek/MiniMax 外部量化格式进 Compressor↔vLLM。  
14. **大模型量化墙钟是产品问题**：30B AWQ 从数小时到约两小时、更大模型从「一天」到「几小时」，决定你能不能迭代配方。

---

## 20. 数字核对与口播勘误

| 主题 | 屏幕 / 投影片 / 官方描述 | 口播 ASR 常见误差 |
| --- | --- | --- |
| 主持人 | **Saša Zelenović** | Sasha |
| 维护者 | **Michael Goin** | Michael Going |
| 专题讲者 | **Kyle Sayers**；**Charles Hernandez**（投影片拼写） | Charles Fernandez |
| 引擎 / 库 | **vLLM**；**LLM Compressor**；**compressed-tensors** | VLM；LM Compressor；compress sensor |
| Stars / Slack | **75K+** stars；**2000+** PRs/月；Slack **13K+**；**>2500** 贡献者 | 口播另有「每天 30+ commits」等，生态页以屏幕为准 |
| 大版本预告 | 口播 **0.20** + **Torch 2.11** + **CUDA 13** | 本场无完整 release notes |
| Qwen | **Qwen3.6** medium MoE ~**35B**；对照 **27B** dense Qwen3.5 | Quant 3.6 / Queen |
| Compressor 版本 | **v0.10**（口播偶发 “version 10 / 1.0”） | 以 release tag **0.10.0** 为准 |
| 校准样本举例 | 示例代码 **256** samples / **512** seq；口播讨论过 **512** samples 激活很大 | 「500 50 GB」ASR 不可靠；**以屏幕示例与「激活很贵」结论为准** |
| GPTQ 表 | Llama **745.03 / 372.20 / 264.07**；Qwen30B **14207.53 / 7018.25 / 3694.46**；mem ~**5.6–6.6** | 口播「750 / 264」；`max_time` **单位未印在表头** |
| AWQ 表 | Llama **7.02 min @1GPU → 2.40 min @4GPU**；Qwen **459.65 → 143.90 min**；mem **10.20→4.99**、**4.13→3.36** | 口播「450/60 六个多小时」≈屏幕 **459.65 min** |
| 加速含义 | 墙钟时间比（量化作业） | **不要**写成推理加速或 Acceptance Rate |
| GPTQ 精度 | 口播约 **1–5% error improvement** | 「GSMA K」→ **GSM8K** |
| Roadmap | **MXFP4**、**iMatrixObserver**、**Transformers v5**、**NVFP4** micro-rotations、**1–7 bit**（缺 4 已有语境）、DeepSeek V3.2 / MiniMax M2.5/M2.7、Lifecycle Refactor；issue **#2624** | 「MBFE4」→ **NVFP4**；「version 11」→ **v0.11** |
| 下期 | **April 30** performance triage | 口播 “see you next week” vs 实际双周——以预告页 **Apr 30** 为准 |
| 分布式 GPU offload | 屏幕 **In Progress** | 与口播 FSDP 方向一致 |

不确定或口播与屏幕冲突时：**以屏幕与官方投影片 / GitHub release 为准**。

---

## 21. 本场关键链接速查

| 资源 | URL |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=D-n_HbE4td8 |
| 播放列表 | https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3 |
| 官方投影片 | https://docs.google.com/presentation/d/1qTRzOXYJVRUamSkJtXq7Cr96ISP8zjSg_flIX_r392s |
| 报名 | https://red.ht/office-hours |
| LLM Compressor v0.10 | https://github.com/vllm-project/llm-compressor/releases/tag/0.10.0 |
| Roadmap #2624 | https://github.com/vllm-project/llm-compressor/issues/2624 |
| HF Codex×Jobs 博客 | https://huggingface.co/blog/nielsr/ocr-papers-jobs |
| Korea Meetup 博客 | https://vllm.ai/blog/vllm-korea-meetup-2026 |
| Qwen recipes | https://docs.vllm.ai/projects/recipes/en/latest/Qwen/Qwen3.5.html |
| Slack | https://slack.vllm.ai |

---

## 22. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–01:58 | Saša 开场、嘉宾、录像说明 |
| 01:58–08:39 | Michael：vLLM 生态；Codex/HF Jobs；Korea Meetup；Qwen3.6；0.20 预告 |
| 08:39–19:03 | Kyle：Compressor 定位；Layer-Sequential；CT offload；五种模式；`auto_offload` 代码 |
| 19:03–21:08 | Mid-talk：Ryan / Muhammad 关于 offload 的问答 |
| 21:08–30:37 | Charles：DDP + Sequential Onloading；GPTQ/AutoRound/AWQ；示例代码；Speedups；Roadmap |
| 30:37–34:19 | Mid-talk：AWQ 合并激活；offload 后续（GPU offload / overlap） |
| 34:19–45:39 | 正式 Q&A：加速含义、网格搜索、准确率评测、贡献点、校准数据、Transforms vs Quant |
| 45:39–47:49 | 社区 CTA、招聘、Apr 30 再见 |

---

*笔记整理自 YouTube timedtext 英文自动字幕（yt-dlp 字幕 429 后的回退）+ 官方 35 页投影片；专名与数字已按屏幕核对。*
