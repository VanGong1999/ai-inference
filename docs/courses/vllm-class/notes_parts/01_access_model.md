# 第 1 期：如何在 vLLM 中接入一个模型

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂（一）：如何在vLLM中接入一个模型** |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 12 分 23 秒**（元数据 duration 为 4343.25 秒） |
| 上传日期 | **2026 年 6 月 17 日**（Asia/Shanghai，以视频时间戳为准） |
| 链接 | https://www.bilibili.com/video/BV1gYL965ERP |
| 课件 | [Google Drive 目录](https://drive.google.com/drive/folders/17JRbwQ4ZE3pQGT3ElNMiZgIB-YooMzng) ／ 文件 [vLLM 模型接入指南](https://drive.google.com/file/d/13Iqs2X1CkWLtCbtCUB5bSUPX_bsBZ6IF/view)（20 页中文 PPT，标题为 **vLLM 模型接入指南**，副标题「从零开始：把你的模型搬上 vLLM 推理引擎」，标注 TECHNICAL GUIDE v1.0） |
| 相关文档 | 课堂上多次提到官方 **Developer Guide**（开发者指南，嘉宾说「一般来讲看这个 develop guide 就可以了」） |

## 字幕与课堂情况

- 本笔记依据 **本地 SenseVoice 中文转写** 对照课堂画面（PPT 放映 / VS Code / 浏览器文档）整理，并用上述 20 页课件核对屏幕文字。转写对中英文术语、人名不够稳，下文已按课件与上下文改正；**无法确定的地方会明确标出**。
- 时间戳为 `[时:分:秒]`。
- 主持人在开场介绍嘉宾为「**子峰**」老师（此为人名的语音转写，课件上未见姓名拼写；介绍里说他是 vLLM **外部主仓的 maintainer**，专门做 **多模态** 模型接入；头像是二次元形象。主持人还说自己刚入行时，很多 PR 都是他在提）。直播前半段出现过 **扬声器 / 外置显示器通道问题**：大约 `[0:07:35]`–`[0:09:20]` 观众一度听不到声音，主持人让大家「说两句话」测试，确认后继续。他提到刚才嘉宾的自我介绍部分，部分观众可能没听到。PPT 播放也曾卡在第一页，后来恢复。`[0:21:30]` 附近直播间画面又卡过一次。
- 嘉宾说这套 PPT **基本上是靠 AI 做的**，相当于把官方开发者文档做成一份 **「汉化版」讲义**；文档里已经写了最基础的「怎么接、怎么注册、怎么写测试、怎么做多模态」。ASR（语音识别）相关支持是他做模型当时还没有、后来新加的内容。

## 这一讲先要认识的术语

- **vLLM**：面向大语言模型的高吞吐推理引擎（在服务器上高效地「跑」模型、回答请求的系统）。
- **Hugging Face（HF）**：常指开源模型与代码的托管平台，以及配套的 `transformers` 库。许多模型的原始实现在 `modeling_*.py` 里。
- **checkpoint / 权重（weights）**：训练好的参数文件。接入 vLLM 时要把 HF 的权重键，正确写进 vLLM 模型里。
- **张量并行（Tensor Parallelism，简称 TP）**：把同一层的大矩阵切到多张 GPU 上算，靠通信把结果拼回来，从而让单卡装不下的模型也能跑。
- **KV Cache**：注意力里 Key / Value 的缓存。vLLM 用 **PagedAttention**（分页注意力）管理它，提高显存利用率。
- **prefix**：vLLM 要求每个内部模块在构造时接收一个名字前缀字符串，通常等于该模块在 `state_dict`（参数字典）里的全名。它既用于运行时给 Attention 算子注册唯一名字，也用于匹配量化配置。
- **load_weights**：把 checkpoint 里的参数加载进模型的函数。QKV、gate/up 等被合并的层，要按原来的多个 key **分块加载**。
- **ModelRegistry**：模型注册表。不注册，vLLM 就找不到你的实现。
- **多模态**：输入不只是文本，还可以是图像、音频等。
- **dummy weights**：测试时用的假权重，用来先验证「模型能初始化、forward 能跑」，不必先下载完整真实权重。

---

## 开场：这一讲要干什么 `[0:00:00]` – `[0:03:00]`

![标题页：vLLM 模型接入指南](../slides/01_00-00-00.webp)

*课堂画面截图，时间戳 `[0:00:00]`。课件封面：**vLLM 模型接入指南**，副标题「从零开始：把你的模型搬上 vLLM 推理引擎」。五个入口标签是 **基础接入**、**张量并行**、**权重加载**、**多模态**、**ASR / 语音**。底部写「循序渐进 · 抓住重点 · 代码示例」，右下角「20 张幻灯片 · 中文版」。讲者是在本地放映软件里共享屏幕，画面上下有黑边，中间是 16:9 课件。*

嘉宾说明：想把模型接到 vLLM，**优先看官方 Developer Guide**，这份 PPT 是文档的中文讲解版，并补上他的工程经验。`[0:01:19]` 他还在浏览器里搜 / 打开了 `docs.vllm.ai` 上的开发者指南。

![浏览器里打开 vLLM developer guide](../slides/01_00-01-15.webp)

*课堂画面截图，时间戳 `[0:01:15]`。标题课件上面叠着浏览器窗口，地址栏搜索 **vllm developer guide**，可见 docs.vllm.ai 相关结果。*

---

## 第 1 章 为什么要接入，以及五步流程 `[0:03:00]` – `[0:06:30]`

### 两类「等着被接入」的模型 `[0:03:00]`

嘉宾把常见需求分成两类：

- **学术机构** 发布的模型；
- **大厂** 发布的模型。大厂模型往往已经有专人做 **Day-0 支持**（模型一发布，推理框架当天或很快就能跑）。

因此，社区里更容易接到、也更需要志愿者的，常常是：学术机构或学校实验室的模型、发布一段时间却一直没人做的模型。主持人问：主仓里 **无人认领** 的模型还多吗？嘉宾说：**多模态模型里没人认领的比较多**；现在比较火的纯语言模型，尤其是几百 B（十亿参数）量级的大模型，一般已经有对应支持。`[0:03:56]`

他补充：学术机构很难在纯语言大模型上跟大厂比性能；即使结构有创新，也未必能获得足够关注，所以很多学术工作把目光放到 **多模态**。他刚到社区做模型时，也主要是做多模态支持——那时常见的情况是「多模态没人接」，而不是大家抢着接。而且当时 AI 辅助写代码还没那么强，很多实现要手写。`[0:04:29]`–`[0:05:30]`

### 先找「最像的已有实现」 `[0:05:30]`

接入前最关键的一步：搞清楚这个模型 **从哪来**，以及 vLLM 里 **是否已经有结构相近的模型**。

- 如果有类似实现，就在现有代码上改；
- 如果完全没有，再从 Hugging Face / `transformers` 的 `modeling_*.py` 迁移。

### 课件上的「为什么接入」与五步走 `[0:06:00]`

课件第 3 页（课堂上前几分钟翻到过）把接入价值和工作项分开写：

- 价值：**高吞吐推理**（PagedAttention 提高 KV Cache 利用率，单卡能服务更多请求）、**张量并行**（内置 Row / Column / QKV ParallelLinear，几行替换即可拆到多卡）、**统一接口**（OpenAI 兼容的 `/v1/chat`、`/v1/audio/transcriptions` 等）、**生态完善**（已有 Llama、Qwen、Whisper、LLaVA 等可参考）。
- 接入意味着：把 HF 的 `modeling_*.py` 改写成 vLLM 风格；把 `nn.Linear` / `nn.Embedding` 换成并行版本；实现 `load_weights`，把 HF checkpoint 装进来；在 **ModelRegistry** 注册（内置或外部插件）；可选再做多模态 / ASR / 滑动窗口 / Mamba。

![接入流程：五步走](../slides/01_00-06-25.webp)

*课堂课件截图，时间戳 `[0:06:25]`。标题 **接入流程：五步走**（第 4 / 20 页）。五步是：① **引入模型代码**（从 HF 复制 `modeling_*.py`）；② **兼容 vLLM**（改 prefix、改 forward）；③ **张量并行**（替换 Linear / Embedding 层）；④ **权重加载**（实现 `load_weights`）；⑤ **注册模型**（ModelRegistry 或插件）。下方「建议工作流」：先在 `vllm/model_executor/models/` 里找一个最像的模型（如 `llama.py`），`cp` 出一份再改；**先跑通 `load_weights` 和单 GPU forward，再做并行**；用 `tests/models/registry.py` 注册测试用例，**dummy weights 跑通即可合入**。*

嘉宾和主持人一起确认：实际工作流和这五步是对得上的。`[0:06:00]`–`[0:06:30]`

---

## 第 2 章 引入代码、许可证与删训练路径 `[0:06:30]` – `[0:12:00]`

### 主仓会看许可证 `[0:06:30]`

课件第 5 页的要点是：

1. 从源仓库复制 `modeling_*.py` 作为改写起点；
2. 对照已有模型（如 `vllm/model_executor/models/llama.py`）；
3. **保留协议许可**，遵守原仓库版权（Apache-2.0 / MIT 等）；
4. **移除训练代码**：丢掉 `loss`、gradient checkpoint 等推理不需要的部分。

课件黄底警告：**务必检查并保留原始代码的 license 头部**；vLLM 使用 **Apache-2.0**，不兼容的 license **不能直接合入主仓**。嘉宾也强调：一般人不会点回原来的代码看许可，但 **主仓这边会重视**。`[0:06:30]`

### Reviewer 怎么审模型 PR `[0:06:58]`

嘉宾讲他作为 reviewer 的习惯：先把模型拉到本地，看能不能跑通；再看代码规不规范。如果 **外部贡献代码太多、太乱**，他甚至不会拉你的分支细看，而会直接在上面改、提意见。如果外部贡献「过于严重」，**可能根本不考虑合入**。`[0:06:58]`

### 一定要删干净训练代码 `[0:09:38]`

音频恢复后，嘉宾强调「第四步」（结合上下文，这里更多是在讲引入代码时要处理的训练残留）现在很重要：很多人从 HF / transformers 抄过来后，**还带着大量只在训练时有用的代码**（转写把「训练」说成含混的词，课件明确写的是 drop 掉 `loss`、gradient checkpoint）。这些不像 checkpoint 初始化那样容易一眼看见，**删的时候要仔细**；删不干净，reviewer 也一定会让你再删。`[0:09:38]`–`[0:11:00]`

他们举过一个「灾难级」合入的例子：模型的 modeling 文件夸张到删完还有 **六七千行**，reviewer 看不过来。相比之下，他们更希望看到大约 **600 行** 这种量级。有的企业提交方还比较强硬，让对方改 Hugging Face 仓库都会拉扯很久。`[0:11:01]`–`[0:12:00]`

直播中途 `[0:07:35]`–`[0:09:20]` 的声音故障，笔记保留是为了说明：开场介绍有一段可能被部分观众错过，后面内容是在确认「听得到」之后继续的。

---

## 第 3 章 prefix、forward 与 embed_input_ids `[0:12:00]` – `[0:15:00]`

### prefix：每个模块的「身份证」 `[0:12:00]`

![prefix 参数说明页](../slides/01_00-12-15.webp)

*课堂课件截图，时间戳 `[0:12:15]`。第 6 / 20 页，标题 **prefix 参数：每个模块的「身份证」**。vLLM 要求所有内部模块在 `__init__` 里接收一个 **prefix** 字符串，通常等于该模块在 `state_dict` 中的全名。两个用途：① **运行时支持**：Attention 算子按全名注册，每个 attention 必须有唯一 prefix，避免冲突；② **量化支持**：运行时根据 prefix 匹配量化配置，决定该层是否走量化路径，从而支持非均匀量化。右侧是调用链示意：最外层 `MyModelForCausalLM(prefix="")` → `MyModel(prefix="model")` → `MyDecoderLayer(prefix="model.layers.0")` → `MyAttention` / `MyMLP`。注意：Attention 算子的 prefix 必须全局唯一；命名常用 `f"{prefix}.layers.{i}"`，与 HF 权重 key 对齐。*

嘉宾补充了一个课堂上很重要的经验：**prefix 的核心用途其实是量化**；如果完全不做量化，接模型时似乎可以不加。但主持人立刻说：**最好还是写上**——否则别人突然想跑量化，会各种报错。量化时还常要把 QKV 合在一起做额外处理，顺序也要对上。`[0:12:29]`–`[0:13:30]`

课件第 7 页给出初始化代码约束（与屏幕一致，符号以课件为准）：

- 构造函数签名固定为 `(vllm_config, prefix)`；
- prefix 用 f-string 拼接子模块名；
- 顶层模型默认 `prefix=""`；
- 层名要与 HF `state_dict` 一致；
- `vllm_config` 里包含 ModelConfig / CacheConfig / ParallelConfig 等。

 prefix 要一路往下传，例如：

```text
MyModelForCausalLM(prefix="")
  └─ MyModel(prefix=f"{prefix}.model")
       └─ MyDecoderLayer(prefix=f"{prefix}.layers.{i}")
            ├─ MyAttention(prefix=f"{prefix}.self_attn")
            │    └─ Attention(prefix=f"{prefix}.attn")
            └─ MyMLP(...)
```

### 重写 forward，加上 embed_input_ids `[0:14:30]`

![forward 与 embed_input_ids](../slides/01_00-15-00.webp)

*课堂课件截图，时间戳 `[0:15:00]`。第 8 / 20 页。左侧：添加 **embed_input_ids**，提供统一的文本嵌入入口，多模态组合模型也用同一接口，内部 `return self.embed_tokens(input_ids)`。右侧：重写 **forward**——`input_ids` 与 `positions` 都是**扁平张量**（没有 max-seq 那一维），删除训练相关代码。底部对比表：Hugging Face 输入是 `(batch, seq_len)`，保留 loss / labels，自己实现 SDPA / FlashAttention；**vLLM 输入是 `(total_tokens,)` 扁平，训练逻辑全部移除，Attention 调用 vLLM 的 Attention 算子**。*

嘉宾解释：`embed_input_ids` 就是把 token id 转成 embedding。如果是多模态，这一层往往也不用改——多模态路径会先走 ViT（视觉 Transformer），再把视觉特征嵌进同一套输入。`[0:14:30]`

---

## 第 4 章 张量并行：几乎「必须支持」 `[0:15:02]` – `[0:21:30]`

嘉宾说：他觉得 **所有模型都要优先支持 TP**。尤其从 `transformers` 移植过来时，如果没做 TP，部署时再想加，会发现每张卡仍然占用很多显存——开 TP 的目的就是让模型在多卡上跑起来，**不实现切分，大概率还是跑不起来**。`[0:15:02]`

课件第 9–10 页（课堂上接着讲）给出替换思路和层一览：

| 原来 | 换成 | 切分 / 通信 | 典型用途 |
| --- | --- | --- | --- |
| `nn.Embedding` | **VocabParallelEmbedding** | 沿词表切分，**all-reduce** | 替代词嵌入 |
| `nn.Linear`（LM Head） | **ParallelLMHead** | 沿词表切分，用于输出 logits | 输出投影 |
| `nn.Linear`（FFN 第一层） | **MergedColumnParallelLinear** 或 ColumnParallelLinear | 沿输出（列）切分 | FFN 第一层、Q/K/V 拆分；Merged 用于 SwiGLU 的 gate + up |
| `nn.Linear`（Q/K/V） | **QKVParallelLinear** | Q/K/V 一起切（含 KV-head 复制） | MHA / GQA 的 QKV 投影 |
| `nn.Linear`（FFN-2 / O-Proj） | **RowParallelLinear** | 沿输入（行）切分，计算后 **all-reduce** | FFN 第二层、Attention 输出投影 |
| 小层、不必省显存 | **ReplicatedLinear** | 权重复制，无切分 | 不需要省显存的场合 |

课件 TIP：所有并行 Linear 都支持 `linear_method` 参数，vLLM 会按量化方案自动注入，**不必手写量化逻辑**。

### 小模型、Omni 与视觉侧要不要 TP `[0:15:58]`

嘉宾指出：**vLLM-Omni** 这边有个问题——有些模块很小，不一定适合 TP。主模型里，视觉部分（转写里的「微信」应理解为 **ViT / 视觉模块**）常常不做 TP。但有时可以开一种 **数据并行式** 的图像切分：每张卡保留完整的 ViT，把多张图分到不同卡上（例如 4 张图、2 张卡，每卡 2 张图）。这和「把一张图的 patch 切开」不是一回事。有些 ViT 可以按块切，但 **Qwen-VL 这类带 window（窗口注意力）的结构不能随便按 patch 切**，天生会不对。`[0:15:58]`–`[0:17:30]`

他们还聊到另一种架构：有的模型不做「视觉编码器 + 语言模型」的经典两段式，而是更早地把视觉以 embedding 的方式送进去。嘉宾提到 **Fuyu** 在 2023 年就已经是这种风格。LLaVA 提供的训练机制很好用，很多实验室会拿现成的 ViT 再微调，接近蒸馏，成本更低；「原生多模态」训练成本对很多学术机构太高。`[0:18:00]`–`[0:20:00]`

### 先跑通，再对精度；开发者文档里都有 `[0:20:00]`

TP 要替换哪些层，**开发者文档里全都有**，属于「必须支持」的内容。他建议点进去看已有实现（转写里的「丽丽」未能确定具体模型名，请以文档中的示例模型为准），对理解怎么用这些并行层很有用。第一次接模型，**先想办法跑通**；后面修 bug 或对精度，必然要进模型实现里看。他自己现在的习惯：先用 AI 做一轮代码解析，找到感兴趣的部分，**有兴趣的代码还是得自己点进去看**，这样更好。`[0:20:00]`–`[0:21:30]`

---

## 第 5 章 load_weights：把 HF checkpoint 装进来 `[0:21:30]` – `[0:25:54]`

嘉宾认为权重加载 **最容易出问题**。他当时给加载流程加过一种追踪：记录哪些权重已经加载、哪些还没加载。**一定要做加载检查**（他口头强调「一定要开 load check」），确认加载过的名字和模型定义是一一对应的。`[0:22:00]`

**AI 写的 `load_weights` 是重灾区**。普通模型还好，**MoE（混合专家）更恐怖**，加载函数可能写到三四百行，看起来不知道在干什么——典型路径是：跑 `load_weights` 报错，把报错丢给 AI，AI 在上面来回改，最后堆出一大坨。他的建议是：**尽量照着现成实现改**。原理其实简单：看模型里的参数名和 checkpoint 里的名字是否一一对应；唯一要额外做的，是像课件演示的那样做 **stack / 拼接**：

- Attention 的 **Q、K、V** 要拼到 `qkv_proj`；
- MLP 里两个上采样（**gate** 与 **up**）要拼到 `gate_up_proj`。

这和前面并行层的参数组织是对上的。`[0:22:30]`–`[0:24:30]`

课件第 11 页的 `load_weights` 示例（符号以课件为准）用 `stacked_params_mapping` 描述这种合并，例如：

```text
(".qkv_proj", ".q_proj", "q")
(".qkv_proj", ".k_proj", "k")
(".qkv_proj", ".v_proj", "v")
(".gate_up_proj", ".gate_proj", ...)
(".gate_up_proj", ".up_proj", ...)
```

然后对每个 HF 名字，按映射替换后再调用对应参数的 `weight_loader`；普通未合并参数走默认 `weight_loader`。

一种更简洁的组织：语言模型写一个 `load_weights`，ViT 写一个，最终模型递归调用去加载。但若完全交给 AI 写，每个模块再堆几百行，会更难读。`[0:25:00]`

---

## 第 6 章 两种注册方式：内置与插件 `[0:25:26]` – `[0:32:00]`

![注册模型：内置与外部插件](../slides/01_00-26-45.webp)

*课堂课件截图，时间戳 `[0:26:45]`。第 12 / 20 页，标题 **注册模型：让 vLLM 找到你的实现**。左侧 **内置（Built-in）**、合入 vLLM 主仓库：Fork 仓库并从源码编译；把模型放进 `vllm/model_executor/models/`；在 `registry.py` 的 `_VLLM_MODELS` 中注册；**保持字典字母序**；在 `supported_models` 文档中加入。右侧 **外部（Out-of-tree）**、通过插件加载：无需修改 vLLM 代码；在插件入口调用 `ModelRegistry.register_model`；若 `import` 会触发 CUDA 初始化，使用**懒加载字符串形式**；适合实验性 / 私有模型；多模态记得实现 **SupportsMultiModal**。*

嘉宾解释：

- 在 **主仓** 做，就走 built-in，注册到模型列表里；
- 很多公司内部会 fork，为了后面 **rebase 更方便**，更倾向用 **插件** 实现自己的模型；
- 有的模型不适合合进主仓，也会在自己的分支里用插件方式接入。`[0:25:26]`–`[0:26:23]`

课件第 13 页给出两种代码形态：

- 方式 A：改 `registry.py` 里的 `_VLLM_MODELS`，例如 `"MyModelForCausalLM": ("my_model", "MyModelForCausalLM")`（文件名不含 `.py`），并按字母序维护。完成后可用 `LLM(model="path/to/your-checkpoint")`。
- 方式 B：在插件包的 `register()` 里 `ModelRegistry.register_model(...)`。若直接 import 会触发 CUDA 初始化，改用字符串 `"your_code:YourModelForCausalLM"`，以避免 fork 子进程时出现 `Cannot re-initialize CUDA in forked subprocess`。

---

## 第 7 章 多模态接入 `[0:32:00]` 附近起（与课件第 14–16 页对应）

课件把多模态说成「在文本模型基础上扩展」，推荐参考：**LLaVA**（图像）、**Qwen3-Omni**（音频 + 图像）、**Voxtral**（音频）、**Fuyu**（特殊占位）。步骤是：

1. 更新基础模型：实现 **SupportsMultiModal**，添加 `get_placeholder_str`；
2. 处理信息：`BaseProcessingInfo`、`get_supported_mm_limits`（声明每个模态最大输入数）；
3. Dummy 输入：`BaseDummyInputsBuilder` 的 `get_dummy_text` / `get_dummy_mm_data`（用于显存预估，构造最坏情况输入）；
4. 处理细节：`BaseMultiModalProcessor` 的字段配置与 prompt 更新；
5. 注册装饰器：`@MULTIMODAL_REGISTRY.register_processor`。

模型层要把 HF 原来写在 `forward` 里的视觉编码 + 投影，搬到 **`embed_multimodal`**；文本嵌入与合并由 vLLM 默认实现自动处理。`get_placeholder_str` 例如在图像模态返回 `"<image>"`。`embed_multimodal` 里解析图像输入，经 `vision_encoder` 再经 `multimodal_projector` 得到 `MultiModalEmbeddings`。

处理器「三件套」是：

- **BaseProcessingInfo**：`get_supported_mm_limits()`；
- **BaseDummyInputsBuilder**：dummy 文本 / 多模态数据；
- **BaseMultiModalProcessor**：`_get_mm_fields_config()`、`_get_prompt_updates()`（描述张量形状与占位符替换规则）。占位符可用 `PromptReplacement`（替换，如 `modality="image"`，重复替换）或 `PromptInsertion`（只插入、不替换）。

课堂上后半段还结合源码看了 Qwen2-VL 等文件里的 processor（`Qwen2VLProcessingInfo`、`get_hf_processor`、`get_image_processor` 等），以及 `supported_models` 文档。讲者会在 VS Code 里来回跳转，属于「对着代码讲接口」而不是再放一张新 PPT。

![VS Code 中查看 Qwen2-VL 的 processor 实现](../slides/01_00-45-10.webp)

*课堂画面截图，时间戳 `[0:45:10]`。VS Code 打开 `qwen2_vl.py`，可见 `Qwen2VLProcessingInfo`、`get_hf_processor`（构造 tokenizer / image_processor / video_processor / chat_template 等）、`get_image_processor`。右侧是 `supported_models.md` 与终端报错（本机未找到 `go` 等，与讲解主题无关）。这是在演示：多模态接入最终要落到这些处理器接口上。*

关于 **Fuyu** 的特殊占位，以及「提前提供一份 prompt 模板，输入时按模板转入」的思路，课堂上在讲 ASR / 多模态 prompt 时也反复提到：原理并不复杂，就是提前加模板，调用时少写一遍 prompt。`[0:50:00]` 附近。

---

## 第 8 章 语音识别：SupportsTranscription `[0:48:00]` – `[0:52:00]`

课件第 17 页要求实现 **SupportsTranscription** 接口，必须提供：

- **supported_languages**：ISO 639-1 到语言名的映射（如 `"en": "English"`, `"zh": "Chinese"`）；
- **supports_transcription_only**：若为 True，则模型不做文本生成（如 Whisper）；
- **get_speech_to_text_config**：采样率、最大音频时长、切分窗口，返回 `SpeechToTextConfig`；
- **get_generation_prompt**：构造提示，可以是多模态字典或 encoder/decoder 字典。

课堂上对着代码看 `get_speech_to_text_config` 等函数。嘉宾说本质就是 **提前提供一份 prompt 模板**，输入音频时按模板做音频转入。中英文控制：在配置里加 **language** 字段，再加相应 token，模型按训练好的规则输出中文或英文。他指着 **Qwen3 ASR**（转写为「千问 3 SR」）里 `generation` 附近的 `language` 关键词说明这一点。至于能不能自己做后训练 / 微调 ASR，他认为可以自己训，但他自己之前「基本都还不到 ASR」那块。`[0:49:46]`–`[0:52:00]`

---

## 第 9 章 测试、滑动窗口与 Mamba `[0:52:00]` 后，对应课件第 18–19 页

### 单元测试是合入主仓的最低门槛

课件把测试分成三档：

- **必需**：模型加载。在 `tests/models/registry.py` 添加 HF 仓库示例，CI 用 **dummy weights** 校验初始化。
- **推荐**：生成与 HF 对照（`check_outputs_equal`，文本完全一致）；logprobs 相似（`check_logprobs_close`，Top-K 对齐）；Pooling 模型做余弦相似度比较。
- **可选 / 多模态**：`tests/models/multimodal/processing/test_common.py`；也可在同目录新增文件验证关键字段。

这和开篇建议工作流一致：**dummy weights 跑通就可以先合入**，不要把「下载全量权重并达到最终精度」当成第一道关。

### 滑动窗口与 Mamba（FAQ）

课件第 19 页：

- **交错滑动窗口**：① 检查 `config.json` 是否有 `layer_types`；② 在建模代码里逐层解析窗口大小，传入 Attention 的 `per_layer_sliding_window`；③ 参考 `vllm/model_executor/models/llama.py` 大约第 171 行。
- **Mamba / Mamba-like**：纯 Mamba 继承 `IsAttentionFree`，用 `MambaMixer` / `MambaMixer2`，加入 `MODELS_CONFIG_MAP`；Mamba + Attention 继承 `IsHybrid`，实现 `get_mamba_state_*`，参考 Jamba / Bamba；类 Mamba 自定义则继承 `MambaBase`，实现 `get_state_dtype/shape/attn_backend`，必要时注册 custom op。

---

## 第 10 章 工程经验、AI 写代码的局限与收尾 `[约 0:56:00]` – `[1:12:23]`

嘉宾多次强调：**不要让 AI 从零生成整份 `load_weights` 和建模文件**，尤其是 MoE。AI 遇到报错会在同一段代码上反复打补丁，最后变得又长又难审。正确做法是 **对着已经合入的相近模型改**，并打开权重加载检查。

关于社区协作：主仓评审容量有限，几千行的 modeling 文件很难合；规范、可跑通、许可兼容、训练路径删干净，是最低礼貌。找不到人认领时，多模态方向的空缺通常大于热门纯语言模型。需要找维护者、了解 Omni 近况时，他建议走社区（Issue / Slack 等，具体渠道以当时直播间和文档为准）。课程结尾课件第 20 页把五步再收一次，并给出资源：

- 官方文档：`docs.vllm.ai/en/latest/`
- 示例模型：`vllm/model_executor/models/`
- 注册中心：`model_executor/models/registry.py`
- 测试入口：`tests/models/registry.py`
- 插件机制：文档中的 plugin system 章节
- 口号：**Happy Hacking with vLLM → 欢迎提 PR / Issue**

尾声是常规的告别：「下个礼拜再见」，大约 `[1:12:15]`–`[1:12:23]` 结束。查找维护者、Omni 现状等更细的问答，转写里有一段口误和杂音较多，**个别具体人名、渠道名称未能从语音中可靠还原**，请以直播回放和官方社区入口为准。

![收尾时桌面上的文档搜索](../slides/01_01-08-00.webp)

*课堂画面截图，时间戳 `[1:08:00]`。讲者桌面上的浏览器再次搜索 **vllm developer guide**、vllm-project 文档与相关页面。结合收尾：接入工作最终仍要回到官方开发者指南和主仓示例代码。*

---

## 本期工程经验（课堂里反复出现的取舍）

- **先找最像的已有模型再改**，不要无必要地从 HF 从头搬一套。
- **许可证不兼容就不要往主仓合**；改写时保留原 license 头。
- **删干净训练路径**（loss、gradient checkpoint 等）。文件动辄数千行，评审会直接放弃。
- **prefix 即使暂时不做量化也建议写上**，否则后人开量化会踩坑；Attention 的 prefix 必须全局唯一。
- **vLLM 的 forward 吃扁平 token**，不要按 HF 的 `(batch, seq_len)` 去想；Attention 走 vLLM 算子，不要自己再实现一份训练用注意力。
- **TP 对可部署性几乎是必选项**；但视觉小模块未必适合 TP，图像侧可能用「整网复制 + 按图分流」的 DP，且 **带 window 的 ViT 不能乱切 patch**。
- **`load_weights` 必须做「已加载 / 未加载」检查**；QKV 与 gate/up 要按并行层的合并方式拼接。AI 生成的加载函数，尤其 MoE，是重灾区。
- **公司内部或不宜合主仓的模型，用 out-of-tree 插件**；注意 CUDA 与 fork 子进程，必要时用懒加载字符串注册。
- **合入最低门槛是 dummy weights 初始化测试**，不要一开始就追求全量精度对齐。
- **第一次接模型：先跑通，再对精度**；AI 可以帮你扫一遍代码，关键路径仍要自己点进去。

## 本期重点回顾

1. 接入不是「把 HF 模型扔进 vLLM」自动完成，而是一条依赖链：**代码迁移 → prefix / forward 接口 → 并行层 → load_weights → 注册与测试**，前一步会限制后一步。
2. 多模态和 ASR 是在文本模型接口上的扩展：占位符、processor 三件套、`embed_multimodal`、`SupportsTranscription` 的语言表与 prompt 模板。
3. 工程上最容易翻车的是 **许可证、训练代码残留、超大 PR、没有加载检查的权重映射，以及不适合的视觉并行切分**。
