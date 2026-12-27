# vLLM Office Hours #25｜Structured Outputs in vLLM（2025-05-08）完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本场全部内容——**Saša Zelenović** 开场、**Michael Goin** 的社区与 **v0.8.5** 更新，以及 **Russell Bryant** 专题：**Structured Outputs**（用户视角约束格式、概念模型与 bitmask、V1 代码集成、**xgrammar** / **llguidance** 基准与取舍、**Jump Decoding** 等后续工作），连同现场问答。重点已用 **加粗** 标出。
>
> 关键课件与现场问答截图已嵌在对应讲解旁。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **[vLLM Office Hours #25] Structured Outputs in vLLM - May 8, 2025** |
| 视频 | https://www.youtube.com/watch?v=CGEkEwg0V9U |
| 播放列表 | [vLLM Office Hours](https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3)（列表从上往下 **第 36** 集） |
| 时长 | **1:00:10**（本地文件 **3610.32 s**） |
| 场次 / 上传 | 场次 **May 8, 2025**；频道上传约 **2025-05-09**；频道 **Neural Magic** |
| 源视频分辨率 | **1842×1080**（25 fps）；笔记截图为完整 **1920×1080** 16:9 画面（右侧保留摄像头条） |
| 主持 | **Saša Zelenović**（口播自报 Red Hat product marketing；字幕常写成 Sasha Zalanovich） |
| 社区更新 | **Michael Goin**（幻灯：**Principal Software Engineer at Red Hat** · **vLLM Committer**） |
| 专题主讲 | **Russell Bryant**（幻灯：**Distinguished Engineer at Red Hat** · **vLLM Committer**） |
| 官方投影片 | 视频描述：[Google Slides](https://docs.google.com/presentation/d/1a5dHf3iRXSgbeOCa_TBaWujxq9B5EwEw/)（本笔记配图取自原视频全幅帧） |
| 报名 / 往期 | https://red.ht/office-hours · https://vllm.ai/office-hours |
| 相关文档 / 博文 | [Structured Outputs docs](https://docs.vllm.ai/en/latest/features/structured_outputs/) · [Red Hat Developer 博文（2025-06-03）](https://developers.redhat.com/articles/2025/06/03/structured-outputs-vllm-guiding-ai-responses) · [Structured Decoding 入门博文](https://vllm.ai/blog/2025-01-14-struct-decode-intro) |

**章节（视频描述 / info.json）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Welcome and introductions |
| 03:22 | Project update and overview |
| 09:01 | Blog highlights and community updates |
| 10:46 | VLLM v0.8.5 release details |
| 17:38 | Structured output: User perspective |
| 23:49 | Conceptual model and integration |
| 34:27 | Performance benchmarks and takeaways |
| 41:47 | Future work and closing |
| 44:17 | Q&A and final discussion |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。专名、数字、表格以**屏幕与幻灯文案为准**；口播 ASR 常见听写误差见文末「数字核对与口播勘误」。

---

## 目录

1. [片头、主持与场次定位](#1-片头主持与场次定位)
2. [Housekeeping 与议程预告](#2-housekeeping-与议程预告)
3. [About vLLM 与 Red Hat 贡献](#3-about-vllm-与-red-hat-贡献)
4. [社区博客：PyTorch Foundation 与 Arctic Inference](#4-社区博客pytorch-foundation-与-arctic-inference)
5. [What’s New：vLLM v0.8.5](#5-whats-newvllm-v085)
6. [专题交接与 Agenda](#6-专题交接与-agenda)
7. [用户视角：Structured Output 是什么](#7-用户视角structured-output-是什么)
8. [Example #1：Choices](#8-example-1choices)
9. [Example #2：JSON Schema](#9-example-2json-schema)
10. [Example #3：Regular Expressions](#10-example-3regular-expressions)
11. [Example #4：Grammar（EBNF / Lark）](#11-example-4grammarebnf--lark)
12. [Example #5：Structural Tag](#12-example-5structural-tag)
13. [API 集成：OpenAI Server 与 Python LLM](#13-api-集成openai-server-与-python-llm)
14. [概念模型：概率、Sampler 与 bitmask](#14-概念模型概率sampler-与-bitmask)
15. [代码落点：structured_output / scheduler / model_runner](#15-代码落点structured_output--scheduler--model_runner)
16. [后端取舍：xgrammar vs Guidance](#16-后端取舍xgrammar-vs-guidance)
17. [基准：V0 vs V1 与 Test #1（缓存友好）](#17-基准v0-vs-v1-与-test-1缓存友好)
18. [基准：Test #2（json-unique 最坏情况）](#18-基准test-2json-unique-最坏情况)
19. [Takeaways 与 Future Work](#19-takeaways-与-future-work)
20. [Q&A 全记录](#20-qa-全记录)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [资源与链接](#23-资源与链接)
24. [附录：本场时间线](#24-附录本场时间线)

---

## 1. 片头、主持与场次定位

![片头：Office Hours #25 Structured Outputs](slides/01_title.webp)

封面写明 **vLLM Office Hours #25 - May 8, 2025**，副题 **Special Topic: Structured Outputs in vLLM**。讲者卡片：

- **Michael Goin** — Principal Software Engineer at Red Hat · **vLLM Committer**
- **Russell Bryant** — Distinguished Engineer at Red Hat · **vLLM Committer**

右上角摄像头条为 **Saša Zelenović**（主持）。口播强调：这是将近一年、**第 25 场**双周 Office Hours；前一晚刚结束 **New York City meetup**，后续会把其中 **torch.compile**（Meta + Red Hat）等内容带到 Office Hours。

![主持与讲者同框](slides/02_hosts.webp)

现场点名各国旗帜与观众（含常客 **Max / Brazil**、New York、Santa Cruz、Vermont 等）。Saša 把话筒交给 Michael。

---

## 2. Housekeeping 与议程预告

![Housekeeping](slides/03_housekeeping.webp)

常见开场提醒：本场 **录制并直播**；回放在 Office Hours 页 / YouTube / X；问题可到 **vLLM Developer Slack**。

![What’s New 双栏议程](slides/05_whats_new_agenda.webp)

**What’s New [in the Past Two Weeks]** 一页把三件事并排：

| 栏 | 要点（屏幕） |
| --- | --- |
| **vLLM Project Update** | **vLLM v0.8.5**：多模态修复与优化；支持 **Qwen3**、**smolvlm**、**jina-embeddings-v3**、**InternVL3**、**GLM-4-0414**（Michael 口播说「这一页模型列表不完全准确」，但 **Qwen3** day-0 确有） |
| **Upcoming** | **[May 29]** Intro to **torch.compile** and How It Works with vLLM — **Luka Govedič**（Red Hat）、**Richard Zou**（Meta） |
| **Today’s Topic** | **Structured Outputs in vLLM** — **Russell Bryant** |

页脚：**View Past Recordings and Register for Future vLLM Office Hours Here.**

---

## 3. About vLLM 与 Red Hat 贡献

![About vLLM](slides/06_about_vllm.webp)

Michael 用一页总览把 **Structured Outputs** 放进产品能力清单：

- 一行示例：`$ vllm serve neuralmagic/Meta-Llama-3.1-405B-Instruct-FP8 --tensor-parallel-size 8`
- 硬件：NVIDIA / AMD / Google TPU / AWS Neuron / Intel Gaudi·XPU / Huawei Ascend / x86·ARM CPU
- 特性清单含 **Tool/Function Calling, Structured Outputs** 以及 TP/PP/EP/DP 等
- 增长数字（屏幕）：**Millions of Downloads**；**>1000 Contributors**；**>20 Sponsors**
- Star History 标注：**Apr 10, 2025 · vllm-project/vllm: 43988**（stars）

![Red Hat contributes](slides/07_redhat_contributes.webp)

强调 Red Hat 是顶尖商业贡献方，并产出企业向发行版 / 产品中的 vLLM。

![vLLM in Red Hat AI](slides/08_redhat_ai.webp)

把「软件 + 人 + 流程」包装成企业部署成功路径（口播：企业要跨模型、跨硬件、跨部署位置——vLLM 是核心）。

---

## 4. 社区博客：PyTorch Foundation 与 Arctic Inference

![PyTorch Foundation](slides/09_pytorch_foundation.webp)

- vLLM（以及口播中的 DeepSpeed）迁入新成立的 **PyTorch Foundation**，便于与 PyTorch 团队在特性上更紧协作。

![博客与 Arctic Inference](slides/10_blogs.webp)

另提 Snowflake 侧 **Speculative Decoding in vLLM with Arctic Inference**：作为 **plugin** 开源，对 coding 类负载尤其有兴趣可试用。

---

## 5. What’s New：vLLM v0.8.5

![v0.8.5 标题数字](slides/12_v085_highlights1.webp)

屏幕头条（必须抄进笔记）：

> **310 commits from 143 contributors, including 55 new contributors!**

摘要句（屏幕）：本版重点是多模态 bug fix、**Qwen3** day-0，以及 **xgrammar 的 structured tag**（服务 tool calling）。

### Highlights（屏幕可见条目，节选）

**模型 / 功能**

- **Add `structural_tag` support using xgrammar（#17085）**
- Disaggregated serving V1：**KV Connector API（#15960）**、**LMCache KV connector（#16625）**
- 模型：ModernBERT（#16648）、Granite Speech（#16246）、PLaMo2、**Kimi-VL（#16387）**、**Qwen2.5-Omni（thinker only）**、Snowflake Arctic Embed Family（#16649）等
- Llama 4 accuracy / chat template / AMD 增强等

**V1 Engine**

- Clean up：Remove Sampler from Model Code
- MLA：Simplification to batch P/D reordering（#16673）
- FlashInfer Attention（#16684）
- Faster incremental detokenization（#15137）
- **EAGLE-3 Support（#16937）**
- Validate URLs for multimodal content parts（#16990）
- Prototype sequence parallelism via compilation pass（#16155）
- Audio transcriptions endpoint 支持 sampling params（#16591）
- Dynamically Load LoRA from a Remote Server（#10546）
- **`vllm bench [latency, throughput]` CLI（#16508）**

**Breaking changes（屏幕）**

- `--disable-chunked-mm-input` 等不能再显式设成 `False`；改为 **`no-` 前缀**风格，例如 `--enable-chunked-prefill` / `--no-enable-chunked-prefill`（#16533）

![v0.8.5 性能与硬件页](slides/14_v085_perf_hw.webp)

后续页继续列：

- **FA3** decode 性能（single MMA warp group、head dim 128）
- Enable structured decoding on V1（#16499）、Top-P 相关
- Cutlass MLA for Blackwell；expert_map for Cutlass FP8 MoE（#16861）
- AITER：Fused MoE V1、Paged Attention 等 ROCm 路径
- BitBLAS 等量化库落地（口播：通向 Microsoft **BitNet ~1.58-bit**）
- TPU / AMD 多模态与文档改进

口播补充：

- 多模态 **offline / throughput** 瓶颈常在前端预处理；
- Qwen2.5-Omni 目前只 thinker 侧，多模态输出仍在路上；
- **FlashInfer** attention 进 V1；
- Hugging Face tokenizer 提供增量 detokenize 接口，不再靠手工拼接 hack；
- **Eagle-3** 作为可训练 speculator 的 SOTA 方向；
- 安全方面 Russell 也在推进 CVE；
- 下一场还会更多讲 **disaggregated prefill/decode** 与 **NIXL** 类 connector。

---

## 6. 专题交接与 Agenda

![交接页](slides/18_topic_handoff.webp)

Michael 交棒；Russell 抢屏开始专题。

![Agenda：What we’ll discuss today](slides/19_agenda_russell.webp)

幻灯 **Agenda**（页码约 **12**）：

1. **User Perspective**
2. **How it works conceptually**
3. **vLLM integration details**
4. **Performance**
5. **Future Work**

脚注：*** Everything discussed is as of vLLM 0.8.5***

---

## 7. 用户视角：Structured Output 是什么

![Structured Output Feature](slides/20_feature_overview.webp)

Russell 的一句话定义：

- **Constrain the output from a request to match a specified format.**
- 绰号：**Model output format police**
- 入口：**Python API** 与 **OpenAI-compatible API server**

动机：当你用代码解析模型输出时，需要**可强制的格式期望**，而不是事后再容错。

---

## 8. Example #1：Choices

![Choices 示例](slides/21_example_choice.webp)

- **Force the response to be from a list of choices.**
- Prompt 例：`Please choose a color: red, blue, or green.`
- 用例：**classification** / 是非题

不用约束时，模型可能输出：

> I'm an AI and don't perceive color, but let's go with green.

这对期望「只要一个颜色词」的代码是灾难。

![Choices 成功后的心情](slides/22_example_choice_happy.webp)

打开 structured output、传入 `["red","blue","green"]` 后，得到干净的 **`green`**——口播梗：**less headache, more happy**。

对应 API 形态（概念）：

```python
extra_body = {"guided_choice": ["red", "blue", "green"]}
# 或 SamplingParams(guided_decoding=GuidedDecodingParams(choice=[...]))
```

---

## 9. Example #2：JSON Schema

![JSON 示例](slides/23_example_json.webp)

- **Force the response to follow a JSON schema.**
- Prompt：生成含 **`name` (string)**、**`age` (integer)**、**`is_student` (boolean)** 的对象。

不用约束时，模型可能吐出「看起来像 JSON、但含注释」的文本——**注释在 JSON 里非法**，解析失败。

![JSON 成功](slides/24_example_json_happy.webp)

给出 schema 后，得到可 `json.loads` 的合法对象。口播再次用「心情对比」强调：**enforce at generation time**。

---

## 10. Example #3：Regular Expressions

![Regex 日期](slides/25_example_regex.webp)

- 例：日期 **`YYYY-MM-DD`**
- 屏幕正则：`^\d{4}-\d{2}-\d{2}$`

![Regex Side Quest](slides/26_example_regex_sidequest.webp)

Russell 的冷笑话：用成功后你可能**还是头痛**——因为复杂正则本身难调。

**Side Quest**（屏幕）：

1. 猜猜 vLLM 仓库里这几段真实正则在干什么（先别搜代码）；
2. 找到第一段较短正则的用法，并构造一个能 **break** 它的 case（他做幻灯时已经想到一个）。

---

## 11. Example #4：Grammar（EBNF / Lark）

![Grammar / 简化 SQL](slides/27_example_grammar.webp)

- **EBNF / Lark grammars**（具体方言依赖后端）
- 文档示例风格的**极简 SQL**：

```text
root ::= select_statement

select_statement ::= "SELECT " column " from "
table " where " condition

column ::= "col_1 " | "col_2 "

table ::= "table_1 " | "table_2 "

condition ::= column "= " number

number ::= "1 " | "2 "
```

口播：不同 backend 支持的 grammar 形态不同，使用前要对一下文档。

---

## 12. Example #5：Structural Tag

![Structural Tag](slides/28_example_structural_tag.webp)

**新能力（v0.8.5）**，也是 Russell 认为「表达约束里最复杂、也最激动人心」的一块：

- 在整段回复中，仅对 **start/end tag 之间**的片段强制 **JSON schema**；
- 典型场景：**tool calling**（前后可自由文本，中间工具调用必须合法）。

屏幕示例结构（格式「可能还会改」）：

```json
{
  "type": "structural_tag",
  "structures": [{
    "begin": "<function=get_weather>",
    "schema": {
      "type": "object",
      "properties": { ... }
    },
    "end": "</function>"
  }]
}
```

口播预告：未来几周会大幅扩展灵活性；服务端也会更多**自动**用它加强 tool calling。

---

## 13. API 集成：OpenAI Server 与 Python LLM

![API 集成双栏](slides/30_api_integration.webp)

| OpenAI-compatible server（request body 可选字段） | Python `LLM` |
| --- | --- |
| `guided_choice` | `SamplingParams(guided_decoding=GuidedDecodingParams(...))` |
| `guided_regex` | 例如 `json=json_schema` |
| `guided_json` | 再 `llm.generate(..., sampling_params=...)` |
| `guided_grammar` | |
| `structural_tag`：通过 **`response_format`** 设置 | |

文档入口（屏幕链接风格）：`https://docs.vllm.ai/.../examples/...`

口播：**本质上是多传一个字段**；名字上 **structured output / guided decoding** 常互换。

---

## 14. 概念模型：概率、Sampler 与 bitmask

![概念章节页](slides/31_conceptual_section.webp)

![Sampler 概率](slides/32_sampler_probs.webp)

玩具问题：**Is vLLM Fast?**  
模型吐出的是下一 token 的概率分布，例如：

- **68%** Very  
- **24%** Yes  
- **8%** Absolutely  

**Sampler** 从中抽样。若你只允许 `Yes` / `No`，结构化输出会在采样前 **mask 掉非法 token**，于是最终选中 **Yes**。

![状态机与约束环](slides/33_state_bitmask.webp)

数据流（屏幕）：

1. LLM → Token Predictions  
2. **Apply Constraints**（按当前状态生成合法集合 / bitmask）  
3. **Token Chosen**  
4. **Update State to Reflect Chosen Token**  
5. 再进入下一轮  

直觉：JSON 里何时允许 `{`、`"`、`,` 完全取决于**已经生成的前缀**——需要持续状态。

---

## 15. 代码落点：structured_output / scheduler / model_runner

![Where’s the code](slides/34_code_locations.webp)

屏幕指针（V1）：

| 路径 | 职责 |
| --- | --- |
| `vllm/v1/structured_output/*` | **backend integration**；库：**xgrammar**、**llguidance**；（**outlines-core** 在 PR 中） |
| `vllm/v1/engine/processor.py` | 入参校验（如 JSON schema 是否合法） |
| `vllm/v1/engine/core/sched/scheduler.py` | 为 scheduled requests **算 bitmask**；batch 后 **accept tokens 更新状态** |
| `vllm/v1/worker/[gt]pu_model_runner.py` | 在采样前把 bitmask **应用到模型输出**（GPU / TPU） |

口播：真正「编译约束 → 内部表示 → 每 token mask」的重活在 backend 库；vLLM 负责调度与硬件侧应用。

---

## 16. 后端取舍：xgrammar vs Guidance

![Benchmarks 引言](slides/35_benchmarks_intro.webp)

基准软件版本字符串（屏幕）：

> **using 0.8.5.dev459+gf62cad643**

![Trade-offs](slides/36_tradeoffs.webp)

**Bitmask calculation 时机**

- **Xgrammar**：偏 **initialization（请求开头）** 做更多工作  
- **Guidance（llguidance）**：偏 **每个 state change / per-token**

其他注意：

- 各后端对 JSON Schema 细节的支持会变；Russell 甚至在开场前一小时还合了 Xgrammar 的新 property。
- **Xgrammar 缓存**默认开：
  - 环境变量：**`VLLM_XGRAMMAR_CACHE_MB`（default: 512）**
  - 屏幕说法：**enough for ~1000 JSON schemas**
  - **Thread pool size** 默认 **8**；他按库作者建议调过，后续要暴露成更好的默认 / 可调旋钮。

---

## 17. 基准：V0 vs V1 与 Test #1（缓存友好）

![V0 vs V1 系统影响](slides/37_v0_vs_v1.webp)

- V1：**Structured Output request initialization is non-blocking**
- V0：一条 guided decoding 请求就能拖慢**整个系统**（生产曲线上标注 **「Guided decoding slows entire system」**；Y 轴 **Average Time per Output Token**，高峰约 **160–260 ms** 量级，相对基线 ~**40 ms**）

### Test #1 设定（屏幕）

![Test #1 setup](slides/38_test1_setup.webp)

- Structured output：**Off** / **On w/ xgrammar** / **On w/ guidance**
- 启动例：`vllm serve --guided-decoding-backend xgrammar`
- **On == 100% of requests use structured output**
- Dataset：**xgrammar-bench**
  - **<100** 个相对小、多样的 JSON schema → **吃得到 Xgrammar 缓存**
- **QPS: 1, 5, 10, 15, 20, 25**，各跑约 **90 seconds**
- **Max output length: 300**
- GPU / 模型：**H100** · **Llama-3.1-8B-Instruct**
- 图注共通：**Ratio: 1.0**

### Mean TTFT：V0 把 V1「压没」

![Mean TTFT V0 vs V1](slides/39_ttft_v0v1.webp)

图题：**Structured Output -- Mean TTFT**  
图例：**V1 (Off)** / **V1 (xgrammar)** / **V1 (guidance)** / **V0 (xgrammar)**  
Y：**Time (ms)** 到 **1500**；X：仅 **QPS 1 与 5**（因为 V0 太高）。

屏幕可读对比：

- **V0 (xgrammar)**：QPS **1** ≈ **~350 ms**；QPS **5** ≈ **~1250 ms**
- 三条 **V1** 柱在该刻度下几乎贴地（口播：必须换图才能看清 V1）

### Mean TPOT：开销极小

![Mean TPOT xgrammar-bench](slides/40_tpot_cached.webp)

图题：**Structured Output -- Mean TPOT**  
Y：**0–10 ms**；X：QPS **1…25**；图例 Off / On(xgrammar) / On(guidance)。

口播结论：

- 每 token 开销**非常小**；
- 本场景 **xgrammar 略优于 guidance**（缓存红利）。

### Mean TTFT：仅看 V1

![Mean TTFT V1 only](slides/41_ttft_v1_cached.webp)

Y 缩到 **~40 ms**：

- **Off** 全程最低（约 **~18–25 ms** 随 QPS 缓升）
- **xgrammar** 略高
- **guidance** 通常最高一点（每 token 做更多初始化式工作的镜像）

口播：TTFT 上能看到「请求头要编译约束」；**缓存对 xgrammar 的 TTFT 帮助尤其大**。

---

## 18. 基准：Test #2（json-unique 最坏情况）

![Test #2 setup](slides/42_test2_setup.webp)

- Dataset：**json-unique**
- 每请求 schema **唯一**：基底 **10 个字段** + 再塞一个 **UUID 风格唯一字段** → 逼停缓存
- 同样 QPS **1…25**、**90 s**、**max output 300**、**H100 / Llama-3.1-8B-Instruct**
- 额外一组：**xgrammar w/ 64 threads**

### Mean TTFT（unique）

![TTFT json-unique](slides/43_ttft_unique.webp)

图例：Off / On(xgrammar) / On(xgrammar w/ 64 threads) / On(guidance)  
Y 到 **~250 ms**：

- **Off** ≈ **~25 ms** 平坦  
- **xgrammar（默认线程）** ≈ **~200–225 ms**  
- **xgrammar + 64 threads** ≈ **~100 ms**（口播：**大约砍半**）  
- **guidance** 仍接近 Off（约 **~25–40 ms** 随 QPS）

### Mean TPOT（unique）

![TPOT json-unique](slides/44_tpot_unique.webp)

Y **0–15 ms**：

- Off ≈ **7–8 ms**  
- xgrammar 随 QPS 升到约 **~11 ms**  
- **64 threads** 反而在部分 QPS **更差**（口播：线程池过大；事后找到更低的 sweet spot）  
- guidance 多数时候贴近 Off，高 QPS 约 **~9 ms**

---

## 19. Takeaways 与 Future Work

![Takeaways](slides/45_takeaways.webp)

屏幕结论：

- **Default is `auto`** — 行为会随特性支持与性能画像演进；多数人不用手选。
- **Xgrammar**
  - **Low TPOT**，利于**更长生成**
  - 吃 **cached grammars / schema 复用**
- **Guidance**
  - **Fast TTFT** 在复杂 / 不可预测 schema 上突出（多租户）
  - TPOT 略慢，长生成时可能被感知

口播：两者都已经「非常快」；他必须构造极端 case 才拉开差距。若你只在 V0 试过——**请再试一次 V1**。

![Future Work](slides/46_future_work.webp)

- **Jump Decoding**（当时已有开放 PR；Aaron/Erin 在做）：约束已确定下一串必发 token 时，**跳过无意义的逐步采样 / GPU 计算**
- 与 **tool calling / reasoning output** 更深集成
- **outlines-core** backend

---

## 20. Q&A 全记录

![Q&A 开始](slides/47_qa_start.webp)

### Q1：Structural tags 是否支持「触发后套 CFG」（如 markdown ` ```python ` 代码块）？

观众（长期用 Outlines）：高兴看到 structural tags；问能否在 trigger 后套更一般的 CFG，而不仅是 JSON。

**Russell**：

- 当前第一刀：`begin` / `end` + **中间强制 JSON schema**；
- 文档示例里还有 **triggers** 列表：用于告诉 **xgrammar**「何时开始套 bitmask」；
- **triggers vs begin**：不完全冗余——例如多种 function（`get_weather` / `get_calendar`）时，**trigger** 负责「进入结构化模式」，**begin** 区分具体 structure；
- 近期会扩展中间体裁（正则等），并补更多复杂文档示例。

**Aaron / Erin**（vLLM 开发者，现场插话）：triggers 让 xgrammar 知道何时开始施加 bitmask；碰到 end token 后模型可再自由生成。

![讨论 structural tags](slides/48_qa_structural_tags.webp)

### Q2：Douglas — 强制结构会不会「污染」后续上下文？

用夸张例子：若规则迫使模型反复输出某句，这会进入上下文并影响后续。

**Russell**：**By design**。你要求规则，系统就不给别的选择；这正是与「完全放手」的差异，也是你想要的结果。

### Q3：为何 V1 不把 structured output 继续做成 custom logits processor？

**Michael / Russell**：

- V0 时期 structured outputs 大致落在 **custom logits processor** 框里；
- V1 目标是特性**彼此协同**；structured output **不只是改 logits**——例如未来的 **Jump Decoding** 还会**多吐 / 跳过** token，超出「只改 logits」；
- 因此提升为调度器级一等特性（类似 speculative decoding 可走更炫技路径）；
- custom logits processors **仍会存在**，只是不再硬塞 structured output。

### Q4：Coella — Agent 侧自己做结构化 vs 引擎侧强制，如何共存？

**Russell**：

- 两边都有价值；
- **在 vLLM 强制** = 在源头 enforcement → 客户端更干净，有时还能**提升性能**；
- 应用侧仍可做更条件化、更业务相关的规则；
- 建议：**能下沉到 server 的尽量下沉**，再在 client 叠加复杂逻辑。

Saša 类比经典数据库：**过程逻辑放得离引擎越近，往往越可控、越能吃到性能**。

![社区收尾](slides/51_closing_community.webp)

收尾：欢迎加入 **vLLM Slack** 的 structured-output 频道反馈；有需求就在 Slack / GitHub ping——「让我们知道它对你重要」。

---

## 21. 工程经验

1. **把格式警察放在采样边界，而不是事后 regex。** Choices / JSON / Regex / Grammar / Structural Tag 覆盖从分类到 tool call 的阶梯；能 schema 化的优先 schema。
2. **V1 相对 V0 是质变。** V0 上「一条 guided 请求拖垮全局 TPOT」的生产曲线，是说服业务重试该功能的最好材料。
3. **`auto` 后端先上，极端流量再调。** 缓存友好、长输出 → 偏向 **xgrammar**；多租户、schema 几乎不重复、要稳 TTFT → 看 **guidance**。
4. **Xgrammar 旋钮要带着数字调。** `VLLM_XGRAMMAR_CACHE_MB=512` ≈ **~1000** schema；线程池默认 **8**，盲目加到 **64** 可能 TTFT 减半但 TPOT 变差——先压测再改默认。
5. **Structural tag 是 tool calling 的正确形状。** 自由文本 + 中段强制 JSON，比「整段都是 schema」更贴近真实 agent；留意 triggers/begin/end 语义，并跟文档变更。
6. **Jump decoding 值得盯 PR。** 一旦约束锁定后续字面量，就不要再为每个括号付一次 GPU forward。
7. **客户端框架与引擎强制是分层，不是二选一。** 引擎保证「合法 JSON / 合法 tool call」；应用保证「业务条件与策略」。
8. **Breaking CLI 习惯：`False` 布尔正在被 `no-` 前缀取代。** 升级 **0.8.5** 时检查 `--enable-chunked-prefill` / `--no-...` 一类参数。
9. **基准要写清：`100%` 请求开约束、QPS 扫描、max tokens、缓存是否被破坏。** 本场 Test #1/#2 的对比之所以可读，是因为变量被故意钉死。
10. **安全与特性同一批 committer。** Russell 同时推进 CVE；生产启用新解码路径时把安全公告放进同一 checklist。

---

## 22. 数字核对与口播勘误

| 主题 | 屏幕 / 幻灯 | 口播或 ASR | 笔记采用 |
| --- | --- | --- | --- |
| 场次 | Office Hours **#25**，**May 8, 2025** | 第 25 场、近一年 | 屏幕 |
| 时长 | **1:00:10** / **3610.32 s** | — | 本地视频时长 |
| v0.8.5 规模 | **310** commits，**143** contributors，**55** new | 「almost 150 contributors」 | **屏幕 143** |
| GitHub stars 标注 | **Apr 10, 2025 · 43988** | — | 屏幕 |
| 社区统计 | **Millions of Downloads**；**>1000 Contributors**；**>20 Sponsors** | — | 屏幕 |
| serve 示例 | `...-FP8 --tensor-parallel-size **8**` | — | 屏幕 |
| 基准版本 | **0.8.5.dev459+gf62cad643** | 「main as of Monday」 | 屏幕 |
| Xgrammar 缓存 | **`VLLM_XGRAMMAR_CACHE_MB` default 512**，≈ **~1000** JSON schemas | 同 | 屏幕 |
| 线程池 | 默认 **8**；实验 **64** | 64 使 TTFT 约减半，但 TPOT 变差 | 屏幕+口播 |
| Test QPS | **1,5,10,15,20,25**；**90 s**；max out **300** | 同 | 屏幕 |
| Test #1 schema 数 | **<100**（xgrammar-bench） | 「less than 100」 | 屏幕 |
| Test #2 | **10 fields + unique field**；dataset **json-unique** | 同 | 屏幕 |
| 硬件 / 模型 | **H100**，**Llama-3.1-8B-Instruct**，**Ratio: 1.0** | 同 | 屏幕 |
| V0 TTFT（可见柱） | QPS1 ≈ **~350 ms**；QPS5 ≈ **~1250 ms** | 「drowning out V1」 | 屏幕读图 |
| V0 系统 TPOT 曲线 | 基线 ~**40 ms**，guided 高峰 ~**160–260 ms** | 「affect the whole system」 | 屏幕读图 |
| 专名 ASR | vLLM / Goin / Saša / xgrammar / llguidance / EAGLE / NIXL / Qwen | VLM、Goen、Sasha、X primer、guidance、Eagle、Nixxil、Quen | **屏幕专名** |
| Structural tag 示例 | `<function=get_weather> ... </function>` | function calling | 屏幕 |
| Grammar 示例 | 极简 **SELECT ...** EBNF（幻灯页约 **36**） | 「trivial SQL」 | 屏幕 |
| 即将场次 | **May 29** torch.compile（Luka Govedič，Richard Zou） | NYC meetup 会带来 compile 场 | 屏幕 |

---

## 23. 资源与链接

- 视频：https://www.youtube.com/watch?v=CGEkEwg0V9U  
- 播放列表：https://www.youtube.com/playlist?list=PLbMP1JcGBmSHxp4-lubU5WYmJ9YgAQcf3  
- 投影片（视频描述）：https://docs.google.com/presentation/d/1a5dHf3iRXSgbeOCa_TBaWujxq9B5EwEw/  
- Office Hours 报名：https://red.ht/office-hours · https://vllm.ai/office-hours  
- 文档：https://docs.vllm.ai/en/latest/features/structured_outputs/  
- 博文：https://developers.redhat.com/articles/2025/06/03/structured-outputs-vllm-guiding-ai-responses  
- 入门博文：https://vllm.ai/blog/2025-01-14-struct-decode-intro  
- 后端：https://github.com/mlc-ai/xgrammar · https://github.com/guidance-ai/llguidance  

---

## 24. 附录：本场时间线

| 时间 | 内容 |
| --- | --- |
| 00:00–03:20 | Saša 开场、#25 定位、NYC meetup、讲者介绍、观众点名 |
| 03:22–09:00 | Michael：About vLLM、Red Hat、产品语境 |
| 09:01–10:45 | PyTorch Foundation、Arctic Inference 等博客 |
| 10:46–17:35 | **v0.8.5** 详细更新（310/143/55、structural_tag、EAGLE-3、bench CLI…） |
| 17:38–23:45 | Russell：用户视角 Examples #1–#5 |
| 23:49–34:25 | 概念模型、代码路径、backend 取舍 |
| 34:27–41:45 | 基准 Test #1 / #2、Takeaways |
| 41:47–44:15 | Future work（Jump Decoding 等） |
| 44:17–59:58 | Q&A（structural tags、logits processor、client vs server）与收尾 |
