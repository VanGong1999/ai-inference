# vLLM Office Hours｜Multimodal Models in vLLM with Roblox（2024-08-08）完整学习笔记

> **视频**：[vLLM Office Hours - Multimodal Models in vLLM with Roblox - August 8, 2024](https://www.youtube.com/watch?v=N89ES-xUjlE)  
> **播放列表**：[vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（index **54**）  
> **时长**：约 **50 分 03 秒**（`ffprobe` 实测 **3002.76 s**）  
> **主讲**：**Roger Wang**（Roblox Sr. Machine Learning Engineer / vLLM Committer；嘉宾专题）、**Michael Goin**（Neural Magic Engineering Lead / vLLM Committer；主持与 v0.5.4）  
> **官方投影片**：[Google Slides](https://docs.google.com/presentation/d/1Uq9m17PMn8NYZOCXlNZBnHMvmZG0am8j)（导出本次遇登录/访问限制；本笔记截图取自原视频 **1920×1080** 全幅帧，含右侧 speaker cam）  
> **字幕来源**：YouTube **自动字幕**（English auto-generated；`yt-dlp` 拉取字幕遇 **HTTP 429**，改用 TubeAlfred 英文字幕）。专名、数字、代码、PR 号以**屏幕为准**；口播纠偏见文末「数字核对与口播勘误」。  
> **本笔记目标**：读完可跳过原视频——覆盖多模态设计史、API 演进、动态 embedding、Llama 3.1 挑战、v0.5.4 更新与全部 Q&A。

---

## 目录

1. [片头、范围与嘉宾](#1-片头范围与嘉宾)
2. [大多模态模型速览](#2-大多模态模型速览)
3. [多模态落地时间线](#3-多模态落地时间线)
4. [从 PoC 到可用：API 演进](#4-从-poc-到可用api-演进)
5. [OpenAI Vision API 兼容推理](#5-openai-vision-api-兼容推理)
6. [动态多模态 embedding 尺寸](#6-动态多模态-embedding-尺寸)
7. [Registry 方案：MULTIMODAL / INPUT](#7-registry-方案multimodal--input)
8. [已支持模型与路线图](#8-已支持模型与路线图)
9. [Multi-Modal Llama 3.1 的挑战](#9-multi-modal-llama-31-的挑战)
10. [嘉宾 Q&A 插曲：输出与 Prompt Adapter](#10-嘉宾-qa-插曲输出与-prompt-adapter)
11. [vLLM v0.5.4 更新](#11-vllm-v054-更新)
12. [正式 Q&A 全记录](#12-正式-qa-全记录)
13. [如何参与社区](#13-如何参与社区)
14. [工程经验](#14-工程经验)
15. [数字核对与口播勘误](#15-数字核对与口播勘误)
16. [资源与链接](#16-资源与链接)

---

## 1. 片头、范围与嘉宾

![标题页：vLLM Open Office Hours 2024-08-08，嘉宾主题 Multimodal Models in vLLM](slides/01_title.webp)

本场是 Neural Magic 主办的双周 **vLLM Open Office Hours**。标题页嘉宾为 **Michael Goin** 与 **Roger Wang**；本场核心专题由 **Roger**（Roblox）主讲多模态。

### 本场讲什么 / 不讲什么

![范围页：本场关于 transformer 多模态与 VLM；不谈 Stable Diffusion 与多模态输出](slides/02_scope.webp)

幻灯片明确划界：

- **本场关于**：
  - 在 vLLM 上支持 **transformer-based multimodal models** 的研发历程
  - **如何用 vision language model（VLM）** 搭配 vLLM
  - **即将到来的改动与未来路线图**
- **本场不关于**：
  - **Stable Diffusion**
  - **多模态输出**（图像生成、语音生成等）

口播补充：焦点是 **多模态输入 → 文本输出**；扩散模型与「生成图像/视频/音频」**不在当前路线图**。

### 嘉宾与团队

![About Today's Guest：Roger Wang，Roblox ML Platform；协作与社区 shoutout](slides/03_about_guest.webp)

幻灯片要点：

- **Roger Wang**：Software Engineer，**ML Platform @ Roblox**（平台招人，幻灯有 hiring 链接）
- 自 **2024 年 2 月**起投入 vLLM；GitHub：**@ywang96**
- 早期工作：**serving benchmark**（对比不同 serving backend）
- 近几个月主线：**multi-modality**
- **团队协作 shoutout**：
  - **Cyrus Leung（@DarkLight1337）**、**Xiaowei Jiang（@xwjiang2010）**——主要协作
  - 社区贡献 VLM 的成员（幻灯例举 **@Isotr0py、@HwwwwwwwH、@jeejeelee** 等）
  - Roblox 同事（大量线下设计讨论）

口播补充：他曾以 **用户身份**进入社区；做过 serving benchmark 框架（对比 TGI 等与 vLLM），并在 vLLM Meetup 分享过结果；近 **3–4 个月**专注多模态。

---

## 2. 大多模态模型速览

![Overview of Large Multimodal Models：LLaVA 与 Qwen-Audio 架构示意](slides/04_overview_lmm.webp)

**一句话**：近来把语言模型扩展到图像 / 视频 / 音频等模态，主流套路高度相似——

1. 用 **不同于文本的 encoder**（如 vision encoder、audio encoder）把多模态输入编码成 embedding  
2. 与 **文本 embedding 拼接（concatenate）**  
3. 送入 **decoder-only LM** 做 next-token / 文本生成  

因此支持这类模型对 vLLM **很自然**：vLLM 本就是面向 **decoder-only LM** 的高空间效率 serving 引擎；缺的主要是把 **多模态 encoder** 接到现有推理管线里。

幻灯左右两例：

- **左：LLaVA**：Vision Encoder（如 CLIP）→ Projection → Language Model  
- **右：Qwen-Audio**：Audio Encoder → 与任务标签等一起进入 LM（多任务预训练框架）

两例都 **复用既有 LM 骨干**，只外挂模态 encoder / adapter。

---

## 3. 多模态落地时间线

![时间线：2024-03 PoC → 04 RFC → 06 OpenAI Vision API → 07 全模态与动态 shape → 08 九个 VLM](slides/05_timeline.webp)

幻灯时间线（数字 / PR 号以屏幕为准）：

| 时间 | 里程碑 | 引用 |
|---|---|---|
| **2024-03** | **PoC** 支持 **LLaVA-1.5** | **PR#3042**（Xiaowei / Nscale 侧首个 PR；口播称偏 PoC、非生产就绪） |
| **2024-04** | **RFC: Multi-modality Support Refactoring** | **Issue#4194**（之后成为路线图 / 进度 tracker；Roger 接手主导） |
| **2024-06** | **第 1 里程碑**：支持 **OpenAI Vision API 兼容**端到端推理 | 可用 OpenAI-compatible server 服务开源 VLM，客户端写法对齐 GPT-4V |
| **2024-07** | **第 2 里程碑**：推广到 **所有模态** + **dynamic shape** | 不再绑死「仅视觉」；为可变分辨率 / 可变 embedding 长度铺路 |
| **Today（约 2024-08）** | 已合入约 **9 个 VLM**（InternVL2、Chameleon、MiniCPM-V、LLaVA-1.6 等） | 当时尚无「纯音频语言模型」正式合入，但架构上应较易扩展 |

口播：RFC 里有 **Q3 roadmap** 链接，欢迎跟进与贡献。

---

## 4. 从 PoC 到可用：API 演进

### 4.1 March 2024：PoC 的「不友好」API

![March 2024 代码：需手写 image_feature_size、重复 image token、预加载 pixel_values](slides/06_march2024_poc.webp)

PoC 阶段只能 **offline** 走 Python `LLM` 类（尚无完整线上 Vision API 体验）。关键痛点（幻灯橙色框）：

1. **初始化要手填大量元数据**  
   `image_input_type="pixel_values"`、`image_token_id=32000`、`image_input_shape="1,3,336,336"`、`image_feature_size=576`  
2. **Prompt 要手工展开占位**  
   `prompt = "<image>" * 576 + "..."` —— 用户必须事先知道 embedding 长度  
3. **输入不是 PIL 图像，而是预处理后的 `pixel_values` tensor**  
   类比：像要求用户自己把文本变成 token ids 再喂模型  
4. **`MultiModalData(type=..., data=...)`** 写法偏底层  

口播类比：**pixel_values 之于图像 ≈ token ids 之于 prompt**——对普通用户不友好，除非你已经很懂该模型。

### 4.2 August 2024：对齐「普通 LLM」体验

![API 演进对比：左侧手工元数据 vs 右侧仅 model id + PIL + multi_modal_data 字典](slides/07_api_evolution.webp)

今天（讲课当时）初始化几乎只需：

```python
llm = LLM(model="llava-hf/llava-1.5-7b-hf")
prompt = "USER: <image>\nWhat is the content of this image?\nASSISTANT:"
image = PIL.Image.open(...)
outputs = llm.generate({
    "prompt": prompt,
    "multi_modal_data": {"image": image},
})
```

要点：

- **元数据从模型仓库 / 配置自动推断**，不再强迫用户背 `576`  
- 引入 **image processor**：PIL → pixel_values（也为 **OpenAI server 端到端**解锁）  
- `multi_modal_data` 变为直观的 **`{"image": image}`** 字典风格  

---

## 5. OpenAI Vision API 兼容推理

![Server：vllm serve llava… --chat-template；Client：curl 调 /v1/chat/completions 传 image_url](slides/08_openai_vision_api.webp)

**第 1 里程碑**的产品形态：

**Server（屏幕）：**

```bash
vllm serve llava-hf/llava-1.5-7b-hf --chat-template template_llava.jinja
```

**Client：** 几乎照抄 OpenAI Vision API 文档，只把 `model` 换成你在本地 serve 的开源模型；支持 **图片 URL** 与 **base64** 编码图像。

口播：`--chat-template` 对 LLaVA 这类需要正确交织 text / image token 的模型很关键。

---

## 6. 动态多模态 embedding 尺寸

![LLaVA-1.5-HD：高分辨率切 grid + 下采样全局图，embedding 长度随输入变](slides/09_dynamic_llava_hd.webp)

### 为何「固定 576」不够

- **LLaVA-1.5**：视觉 embedding 长度固定 **576**（口播）  
- **LLaVA-1.6 / LLaVA-NeXT / LLaVA-1.5-HD** 等：按 **原图分辨率**动态决定切分与 embedding 规模  

幻灯 **Figure 2（LLaVA-1.5-HD）**：

1. **高分辨率路径**：原图 **split** 成 grid（例 2×2），各 patch **独立 encode** 再 flatten  
2. **全局路径**：原图 **resize** 后 encode，提供 **global context**  
3. 两路特征拼进 **LLM**  

目标：更高分辨率时 **不必做 ViT 位置插值**，又能保留全局信息。

### 与 Hugging Face Transformers 的差异（核心工程冲突）

在 HF Transformers 里，常见做法是在 **`forward` 里** 把短序列（例如 10 tokens）**扩成** 含视觉 token 的长序列（例如 ~600），再 `_merge_input_ids_with_image_features`。

但对 **vLLM** 不行：调度器必须在 **scheduling time** 就知道「合并多模态与文本后的**最终序列长度**」。若到 `forward` 才突然膨胀，可能：

- **OOM**（实际占用超过调度时预留）  
- 或只能写「只对某一 VLM 有效」的特判——难以扩展到 **多模态同时输入**（图像 + 视频 + 音频，如 Llama 3.1 多模态设想）

---

## 7. Registry 方案：MULTIMODAL / INPUT

![左侧 HF forward 合并；右侧 vLLM 双 Registry + decorator 注册 LlavaNext](slides/10_registry_solution.webp)

设计讨论后的落地形态（屏幕）：

### Multimodal registry

注册：

- 模型接受哪些 **模态**
- 如何 **preprocess** 该模态（有时 HF AutoProcessor 不够用，逻辑散落在模型作者自有 repo）
- 每个模态在序列里占的 **max token placeholder 长度**（用于 **engine profiling / KV cache 空间估计**）

### Input（processing）registry

注册：

- 如何把 prompt **预处理 / 扩展**成最终序列（占位 token、额外 patch token 等）  
- 用于 profiling 的 **dummy data**

幻灯示例 decorator（以屏幕为准）：

```python
@MULTIMODAL_REGISTRY.register_image_input_mapper()
@MULTIMODAL_REGISTRY.register_max_image_tokens(get_max_llava_next_image_tokens)
@INPUT_REGISTRY.register_dummy_data(dummy_data_for_llava_next)
@INPUT_REGISTRY.register_input_processor(input_processor_for_llava_next)
class LlavaNextForConditionalGeneration(nn.Module, SupportsVision):
    ...
```

口播动机：HF 里同类逻辑可能散落在 **forward / tokenizer / processor**；vLLM 要一个 **中心化、可注册、可扩展到多模态** 的入口，方便社区贡献者移植模型。

---

## 8. 已支持模型与路线图

![Supported Models and Roadmap：九类 VLM；未来 multi-image、embedding 输入、Whisper、ViT 优化等](slides/11_supported_roadmap.webp)

### 当时已支持的 Vision Language Models（屏幕列表）

- BLIP-2  
- Chameleon  
- Fuyu*  
- InternVL2*  
- LLaVA-1.5  
- LLaVA-NeXT / LLaVA-1.6  
- PaliGemma  
- Phi-3-Vision*  
- MiniCPM-V*  

脚注：**\* Contributed by community members!** —— 口播称约 **4 个**来自社区；许多模型 **甚至还不在 Transformers 主代码库**，而是作者在自有 repo 里定义——重构后的插件化让「把代码 port 进 vLLM」更容易。

### Near-future 功能（屏幕）

- Support **multi-image / video** input（口播称 **最高优先级**之一；当时所有已支持模型基本仍是 **单图**；视频 ≈ 多帧 ≈ multi-image）  
- Support **multimodal embeddings as input**  
- Support **encoder-decoder**（例：**Whisper**）以覆盖更多「模态 → 文本」模型  
- **Port and optimize ViTs**  
- **More space-efficient profiling strategy**  
- 幻灯有 **Detailed Q3 Roadmap** 链接；欢迎贡献与反馈  

跟进入口：RFC **#4194**（及其中 Q3 优先级列表）。

---

## 9. Multi-Modal Llama 3.1 的挑战

### 9.1 总体架构（来自 Meta tech report 示意）

![Multi-Modal Llama 3.1：图像/视频 encoder + speech encoder 与 LM 骨干融合](slides/12_llama31_overview.webp)

口播与图示要点：

- **左：Image Encoder**（单图或视频帧 patches → 表示）  
- **中：Language Model**（文本 token + 跨注意力融合）  
- **视频路径**：经 **Video Aggregator**（含 cross-attention 与随机初始化 latents 等）再进入 LM  
- **右：Speech Encoder**（Conformer 等）→ Speech adapter → 与 token embeddings 融合  

与多数开源 VLM「**把多模态 embedding 直接拼进 self-attention 序列**」不同，Llama 3.1 多模态方案在骨干上 **插入 cross-attention 层（multi-modal adapters）**。

### 9.2 Cross-attention 对 vLLM 意味着什么

![Cross-attention 每 x 层插入；405B 额外约 120B 参数；需要 PP 与更复杂 cache](slides/13_llama31_crossattn.webp)

幻灯要点（**以屏幕为准**）：

- 对 **405B** 骨干，额外 cross-attn 层约 **~120B params**（约 **~100B 图像** + 估 **~20B 视频**）  
- 必须认真对待 **Pipeline parallelism**  
- Cross-attention **每隔 x 层**出现 → **更复杂的推理管线与 cache 管理**  
  - 口播：当时 vLLM 的 cache 管理主要围绕 **self-attention**；cross-attn 是新负担  

部署直觉（口播）：今天大家爱用 **FP8** 把 405B 塞进单台大显存机器（如约 **80GB** 级多卡盒）；再加百亿级 adapter 后，**单靠 FP8 可能不够**，PP 权重上升。多模态工作流需与 PP 工作流 **避免互相踩脚**。

收尾号召：对多模态工作流感兴趣 → 到 RFC issue 留言 / 贡献。

---

## 10. 嘉宾 Q&A 插曲：输出与 Prompt Adapter

Roger 讲完后，Michael 先追问若干「多模态边界」问题（正式 Q&A 页之前）。

### 10.1 是否支持「非纯文本」输出？Chameleon？

- **短期不在路线图**把「从 token 再解码成图像」做成 vLLM 一等公民接口  
- 若生成是 **token-based**（如 Meta **Chameleon** 把图像也 token 化）：vLLM **可以输出 token ids**，用户在 **vLLM 之外**接自己的解码组件  
- 理由：那更像 **叠在 vLLM 之上的附加模块**，会大改对外接口；不如保持「输出 token / 文本」边界清晰  
- 现状：已支持输出 token ids；图像解码仍是 **分离模块**，不是单一一体化 API  

### 10.2 Prompt adapters 是否与多模态冲突？

听众担心：prompt adapter 也是把 embedding **拼到 prompt embedding** 上，是否会与多模态互相覆盖？

Roger：本质都是 embedding 拼接；关键是 **API 设计**时保证 prompt-adapter embedding 与 multimodal embedding **不会互相 override**。另：路线图上有 **multimodal embeddings as input**（甚至可把 encoder 放在 vLLM 外，只喂最终 embedding）；相关 PR / 讨论在仓库中推进，但会让 **profiling** 更微妙。

---

## 11. vLLM v0.5.4 更新

![What's New in vLLM v0.5.4：模型、硬件、生产、性能、量化五象限](slides/14_v054_whats_new.webp)

Michael：版本约在 **周末 / 周一**发布（相对讲课日）。幻灯五块（PR 号以屏幕为准）：

### Model Support

- 增强 **pipeline parallelism**：DeepSeek v2（#6519）、Qwen（#6974）、Qwen2（#6924）、Nemotron（#6863）——口播：PP 需按模型手工接通  
- 增强 VLM：InternVL2（#6514, #7067）、BLIP-2（#5920）、MiniCPM-V（#4087, #7122）  
- 新增 **H2O Danube3-4b**（#6451）  
- 新增 **Nemotron** 系列（Nemotron-3 / 4、Minitron）（#6611）  
  - 口播：与社区把 **Nemotron-4** 从 NVIDIA 专有格式转到 HF 兼容；约 **340B**，偏合成数据生成，许可证相对宽松  

### Hardware Support

- **TPU** 增强：集合通信、async engine 的 TP、更快编译等（#6891, #6933, #6856, #6813, #5871）；口播点名 **Woosuk** 等在推  
- **Intel CPU**：multiprocessing + tensor parallelism（#6125）——多 socket 推理  

### Production Service

- Speculative decoding：DraftModelRunner 用 FlashInfer（#6926）、可观测性（#6963）、benchmarks（#6964）  
  - 口播：接近 IBM 侧目标——**Llama-2 70B** 某草案规模下约 **50% latency 加速**（以口播为准）  
- **Punica kernel → Triton** 重构（#5036）：Multi-LoRA 可在 **早于 Ampere** 的卡（如 **V100 / T4**）上跑，吞吐更好  
- Offline LLM 的 **guided decoding**（#6878）；口播：还会把更多原仅 server 侧的能力（如 chat templating）做成 offline 一等公民  

### Performance（口播强调「优先级 0」）

社区基准对比后，两周内在重吞吐场景约 **+40%** 量级改进（口播；细节见 PR）：

- OpenAI Server：**HTTP 处理与推理循环用 ZeroMQ 分离** → 约 **TTFT +20%**、**ITL 约 2×**（#6883）  
- 用 Python **原生 array** 加速 padding → 大 batch 约 **+15% throughput**（#6779）  
- `logprobs=None` 时减少无用计算：大 batch 下 get logprobs **~30ms → ~5ms**（#6532）  
- 优化 `get_seqs` → 约 **+2% throughput**（#7051）  

口播观点：说明 **纯 Python 框架**也能逼近 TensorRT-LLM 一类「偏闭源 / 厂商 C++」峰值，同时保住易用性。

### Quantization

- **W4A8**（#5218）：更低权重精度 + 仍可吃 INT8 Tensor Core 吞吐；Neural Magic 还会推更高精度替代方案  
- 调优 **FP8 / INT8** CUTLASS kernels 覆盖 **Ada Lovelace** 与 **SM75 T4**（#6677, #6996, #6848）；口播预告数周后有 **CUTLASS** 专题（Tyler）  
- 可读 **bitsandbytes** 预量化模型（#5753），尤其 **NF4**；方便性优先时可用；要性能更推荐 **GPTQ / AWQ + Marlin**  

---

## 12. 正式 Q&A 全记录

![Let's Get to Your Questions：新人项目建议；同容器多 vLLM 实例与显存](slides/15_qa.webp)

以下综合 **预填问卷 + 现场 / 聊天**；专名以校正后理解为准。

### 12.1 新人如何选项目展示这些技能？

Michael：先 **把 LLM 当工具用起来**——prompting、RAG、agent / 多模型互问——不要一上来就钻微调或数据研究。真正堆出 **多轮、多请求、长上下文** 工作流后，才会感到：

- 要优化的是 **输出吞吐** 还是 **超长 prefill**  
- 该开 vLLM 的哪些特性  

这些体感比空谈「量化 / 压缩」更能指导工程。

### 12.2 同一容器 / 同一 GPU 上多开几个 vLLM？

默认心态：你声明给 vLLM 的硬件，它会 **尽量吃满**（显存与算力），以榨取性能。

要在 **同一 GPU** 上并排多个实例（或与别的进程共存）：

- 必须主动调低 **`gpu_memory_utilization`**（口播举例：一个进程 **0.4**，另一个再 **0.4**）  
- 否则很容易两边一起 **OOM**  
- 这是 **与张量并行相反** 的用例：TP 是「一块模型铺多卡」；这里是「一张大卡（如 80GB）塞多个模型」  

建议：把 utilization **尽量调小到仍能跑**，再看能塞几个模型。

### 12.3 如何释放上一个 `LLM` 实例的显存？

复杂点在于 **vLLM + PyTorch** 都大量占内存。较稳妥：

1. **显式 `del` LLM 对象**  
2. 再做 PyTorch cache / GC 清理  

测试套件里有现成工具函数；需要指针可开 issue 或找 Michael。

### 12.4 PDF 文档用例？

Roger：不要指望「整份 PDF 直接塞进 VLM」。应：

- 用 **chunking** 把 PDF 切成文本块或 **文本+图像**  
- 再送给推理服务  
- **LlamaIndex** 等库对 PDF 已有较好集成  

他尚未大量见到「PDF → 多模态」生产案例，但若预处理得当，会是常见路径。

### 12.5 多模态计划？拆成微服务（encoder 与 LM 分离）？

- **计划**：见 RFC **#4194** 的 Q3 路线图（P0/P1/P2 + 对应 PR）  
- **微服务拆分**：早期 LLaVA PoC 曾允许喂 **vision encoder 输出**，但仍要在 vLLM 内跑 **multimodal projector**——边界别扭，已 **deprecate**  
- 更干净方向：**encoder + projector 外置**，vLLM **可选地不加载**这两块，直接吃 **multimodal embeddings**  
- **权衡**：  
  - 留在同进程：encoder 主要在 **prefill** 跑一次，算力不多但 **常驻显存**  
  - 拆出去：省显存，但 **embedding 体积**（尤其未来 multi-image / video）带来 **网络传输与延迟** 成本  

### 12.6 与 Ray 一起部署？

听众 Devon：公司用 **Ray**；Ray 有官方 vLLM 集成文档，但资料稀少。

Michael：

- **Anyscale** 是 vLLM 重要贡献方，也做 Ray  
- Ray 本身问题 → Ray GitHub；vLLM×Ray 部署 / PP 问题 → **vLLM issue**（Anyscale 同事会看到）  
- 公开最佳实践少，多因各公司部署高度定制；Neural Magic 自己大量用 **KServe** 做参考架构  
- 正在加强 **Prometheus metrics** 等以便用户自建弹性；文档仍偏不成熟——**问题提得越具体，越容易沉淀成文档**

### 12.7 超时后继续答疑

超时后 Michael 表示会留下继续清聊天区问题；正式幻灯进入「参与社区」。

---

## 13. 如何参与社区

![Get Involved：good first issue、反馈、Office Hours、Neural Magic 招聘](slides/16_get_involved.webp)

幻灯四块：

1. **Contribute**：看 **good first issue**；用其它工具搭 example / demo  
2. **Feedback**：录屏邮件发出后请回复改进建议  
3. **Become Office Hours Regular**：日历上已有多场；想分享可联系 **sasa@neuralmagic.com**  
4. **Join Neural Magic’s mission**：招聘 vLLM Engineers → https://neuralmagic.com/careers  

口播补充：Discord / issue 里搜 **LoRA、multimodal** 等关键词，跟相关 PR；先当重度用户再贡献。**Neural Magic 与 Roblox 都在招人**。

---

## 14. 工程经验

1. **先定产品边界**：vLLM 多模态当前主线是 **多模态输入 → 文本（或 token ids）输出**；扩散与原生「出图/出声」别指望引擎内置。  
2. **PoC ≠ 生产 API**：手写 `image_feature_size` / 重复 `<image>` / 自备 `pixel_values` 只适合早期验证；生产应走 **自动元数据 + PIL/URL/base64**。  
3. **Serving 对齐 OpenAI Vision**：`vllm serve … --chat-template …` + `/v1/chat/completions`，降低客户端迁移成本。  
4. **调度时长必须先验**：任何「在 `forward` 里突然把序列拉长」的 HF 套路，都要改成 **scheduling-time 可知长度**。  
5. **用双 Registry 扩展模型**：`MULTIMODAL_REGISTRY`（模态、预处理、max tokens）+ `INPUT_REGISTRY`（序列预处理、profiling dummy）。新 VLM 优先走注册，而不是改核心调度。  
6. **为 profiling 显式提供 max 占位长度**：动态分辨率模型尤其关键，否则 KV / 显存画像失真。  
7. **单图只是起点**：路线图 P0 含 **multi-image / video**；视频按「多帧图像」规划接口与流量。  
8. **Cross-attn 多模态（如 Llama 3.1 设想）是另一条架构线**：不能只靠「拼 embedding」；要同步规划 **PP、cache、与现有 self-attn KV 管理**。  
9. **405B + 百亿级 adapter**：FP8 单机故事可能被打破，提前按 **PP** 设计。  
10. **Token-based 多模态输出**：先输出 token ids，解码放在引擎外，避免污染核心 API。  
11. **Prompt adapter ∥ 多模态**：API 层保证多路 embedding **可组合、不互相覆盖**。  
12. **同卡多实例**：主动下调 **`gpu_memory_utilization`**；默认会吃满。  
13. **释放显存要显式**：`del` + PyTorch cache/GC；别假设进程结束外的隐式回收总成功。  
14. **PDF / 长文档**：先 chunk（文本或文本+图），再推理；复用 LlamaIndex 等。  
15. **拆分 encoder 微服务有代价**：省显存 vs embedding 传输延迟；video/multi-image 时更明显。  
16. **吞吐优化仍是主战场**：v0.5.4 用 ZeroMQ 分离、减少 Python 开销等证明 Python 栈仍有大幅空间。  
17. **Multi-LoRA 硬件面扩大**：Punica→Triton 后，T4/V100 等旧卡也可跑。  
18. **量化选型**：要性能优先 **GPTQ/AWQ+Marlin**；要「bnb 现成权重能跑」可用 bitsandbytes NF4。  
19. **贡献入口**：RFC **#4194** + good first issue；模型作者自有代码库很常见——registry 正是为了承接这类 port。  
20. **Ray / KServe 等编排**：问题尽量写到可复现的 issue；通用文档仍追不上各公司定制。

---

## 15. 数字核对与口播勘误

| 主题 | 自动字幕 / 口误常见形态 | 建议理解（以屏幕 / 官方名为准） |
|---|---|---|
| 产品名 | VM / VRM / VN / BLM | **vLLM** |
| 公司 | neurom Magic | **Neural Magic** |
| 嘉宾 | soft engineer；commuter | **software engineer**；**committer** |
| 协作 | Cyrus… Hong Kong；Sh / shwe from N scale | **Cyrus Leung (@DarkLight1337)**；**Xiaowei Jiang (@xwjiang2010)**（Nscale） |
| 模型 | lava / lava next / Min CPM | **LLaVA / LLaVA-NeXT**；**MiniCPM-V** |
| 架构 | tax / Fin edding / conting | **text**；**final embedding**；**concatenate** |
| API | open air / open a / gp4 V | **OpenAI**；**GPT-4V** |
| 里程碑 | PC / PoC；Ro map | **PoC**；**roadmap** |
| 技术 | cash / FPA / pism / comedian | **cache**；**FP8**；**pipeline parallelism (PP)**；**Chameleon** |
| 参数 | full 5 / 45b | **405B**（Llama 3.1） |
| 硬件 | A180 gig / h00 | **A100 80GB** / **H100** 类大显存盒（口播场景，非精确 SKU 名） |
| 性能 | enter token / time to first | **inter-token latency (ITL)**；**TTFT** |
| 量化 | w48；bits and bites；Cura | **W4A8**；**bitsandbytes**；**QLoRA**（口播场景） |
| 内核 | punica；cutless；tee pores | **Punica**；**CUTLASS**；**T4** |
| 编排 | case serve；any scale | **KServe**；**Anyscale** |
| 幻灯数字 | — | 额外 cross-attn **~120B**（~100B 图 + ~20B 视频估）；VLM **9** 个；TTFT **20%** / ITL **2×** / padding **15%** 等以 **v0.5.4 幻灯**为准 |
| 字幕来源 | — | YouTube **en 自动字幕**；`yt-dlp` 字幕 **429**，笔记采用 TubeAlfred 英文字幕转写 |

**说明**：自动字幕大量重复滑窗与专名错误；笔记语义以 **幻灯片 + 校正后口播** 为准。Google Slides 本次未能直接导出，截图均为视频 **1920×1080** 全幅帧（保留右侧摄像头，未做左右裁切）。

---

## 16. 资源与链接

- 视频：https://www.youtube.com/watch?v=N89ES-xUjlE  
- 投影片：https://docs.google.com/presentation/d/1Uq9m17PMn8NYZOCXlNZBnHMvmZG0am8j  
- Office Hours 报名：https://hubs.li/Q02Y5Pbh0  
- 多模态 RFC / 路线图 tracker：https://github.com/vllm-project/vllm/issues/4194  
- 早期 LLaVA PoC PR：https://github.com/vllm-project/vllm/pull/3042  
- vLLM：https://github.com/vllm-project/vllm  
- Roger：https://github.com/ywang96  
- Neural Magic：https://neuralmagic.com  
- 招聘：https://neuralmagic.com/careers  

---

*笔记整理自 2024-08-08 场次；多模态 API、已支持模型列表与路线图优先级随 vLLM 版本持续演进，落地前请核对当前文档、RFC #4194 与 release notes。*
