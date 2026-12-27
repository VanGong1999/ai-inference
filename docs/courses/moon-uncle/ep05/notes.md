# [EP05][精剪版] vLLM 从开源到部署，Prefix Caching 和开源答疑：完整学习笔记

> 目标：不看视频、只看这份笔记，也能学会这期里讲到的全部内容。重点已用 **加粗** 标出。
>
> 课堂上的关键板书（一华边讲边在飞书文档里写的提纲和伪代码）、vLLM 源码演示和烧录字幕截图已经嵌在对应讲解旁边，每张图下有说明和时间戳。图片存放在同级目录 `slides/` 下，按「时-分-秒.jpg」命名；飞书板书另外提供了 `slides/时-分-秒-board.jpg` 裁切图，源码另外提供了 `slides/时-分-秒-code.jpg` 裁切图，方便把字看清。正文用相对路径。请把 `notes.md` 和 `slides/` 放在同一文件夹里打开。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **[EP05][精剪版] vllm从开源到部署，Prefix Caching和开源答疑** |
| 频道 | [月球大叔](https://www.youtube.com/@uncle_moon_x)（@uncle_moon_x，UCojneWQvPkZuAHxB99oubzQ） |
| 时长 | **1 小时 38 分 40 秒**（元数据 duration 为 5920000 ms；封装后的视频长度为 01:38:39.67，约 5919.67 秒） |
| 发布日期 | **2025 年 5 月 8 日** |
| 链接 | https://www.youtube.com/watch?v=85HXkX8Gyqs |
| 现场对着看的材料 | 一华共享屏幕，先在飞书 / Lark 文档 **「FIXME -- vLLM prefix caching」** 里边讲边写（文档路径是 `Junchen's Group > Yihua Cheng`，浏览器地址栏能看到 larksuite）。后半段打开本机 Neovim，仓库在 `/root/vllm/`，核心代码在 `vllm/v1/core/`，打开过 `kv_cache_manager.py`、`specialized_manager.py`、`block_pool.py`、`scheduler.py`、`kv_cache_utils.py`，以及 `vllm/config.py`、`vllm/engine/arg_utils.py`、`vllm/v1/engine/llm_engine.py`、`vllm/platforms/cuda.py`。终端提示符带 `(LMCache)`，还能看到 `kv_transfer/kv_connector` 目录。macOS 菜单栏显示直播当时是 **Fri Apr 11 7:52 PM** 起（美西周五晚上，和频道简介「美西周五 19 点 = 国内周六 10 点」一致），讲到源码和 GitHub PR 时已经到当晚 9 点前后。发布日期是之后的 5 月 8 日。 |

## 讲者和本期是怎么组织的

这期是一场 **三人连线直播的精剪版**。开场是 Zoom 三窗：

- **月球大叔**（右上，戴头巾 / 发带）：开场介绍主题和嘉宾，中途不断转述弹幕、插问，并补充找工作、开源社区和「双向奔赴」方面的建议。
- **Yihua Cheng**（口播里称 **一华**，左上，黑衣服；Zoom 名牌是 Yihua Cheng）：这期 **Prefix Caching 的技术主讲**。他是常驻嘉宾，共享飞书文档和 vLLM 源码，并回答大量跟 KV cache、LMCache、PD 分离有关的问题。飞书空间属于 **Junchen's Group**（和他们组做 CacheBlend / LMCache 一类工作的实验室一致）。
- **Kaz**（下方，戴眼镜、牛仔衬衫；Zoom 名牌就是 **Kaz**）：本期 **飞行嘉宾**。月球大叔介绍：他本科转过专业，通过做开源、参加 **Google 编程之夏（Google Summer of Code）** 转专业，又通过开源去了 **MSRA** 实习，再通过开源来美国读研究生，手里有 **几万 GitHub star**。现场主要一起答开源和求职问题，并被一再请来分享「当年完全没参加过编程之夏、后来却能做出高质量 contribution」的经验。

频道正式名是 **月球大叔**。本笔记只整理这一集，不扩展成整个系列。

精剪版画面底部有一条固定的章节栏，整场大致按这条轴走，中间会穿插答疑，不是教科书式一节讲完再下一节：

**Prefix caching** → **找工作 QA** → **开源 QA** → **Eviction** → **知识 QA** → **开源 QA**。

![片头：三人连线，底部是本期章节栏](slides/00-00-02.webp)

*`[0:00:02]` 片头。左上是稍后主讲的 **Yihua Cheng（一华）**，右上名牌为「月球大叔」，下方是飞行嘉宾 **Kaz**。烧录字幕：「今天的主题是简单的讲一下 prefix caching」（字幕里有时会把 caching 写成 catching，以标题和屏幕为准）。底部章节栏从左到右就是本期提纲。*

## 字幕与笔记说明

- YouTube 与 Invidious 上这期都 **没有现成字幕轨**（TubeAlfred 返回 `no_captions`）。笔记主要依据 **本地语音转写**（Sherpa-ONNX SenseVoice int8 中文模型，覆盖至视频结尾约 `[1:38:40]`）对照课堂画面整理。精剪版画面中下部还有 **烧录的中文字幕**（黄色字），整理时已用来核对关键句；但烧录字幕本身也有识别错误（例如把 chunking 认成 TRONKIN、把 prefix-based matching 认成 free fix、把 caching 写成 catching），**冲突时以飞书板书、源码屏幕和能判断的术语为准**。
- 转写会有识别错误，尤其是中英文术语、数字和专有名词。下文对能明确判断的术语已改正，例如：Prefix Caching 被听成 preface / catching / cching，vLLM 被听成 VRM / VM，LMCache 被听成 M catch / LM 开 / m cache，Redis 被听成 radis / reis / readis，Trie 被听成 try，chunk 被听成 创 / trunk，hash 被听成 hass / face，retrieve 被听成 retri / re，eviction 被听成 viction，Dynamo 被听成 dnamo / dna，SGLang 被听成 SG 大，HuggingFace 被听成 h face，Google 编程之夏被听成 google 编程之下，good first issue 被听成 go first / 医术，PR 被听成票，MoE 被听成 MOE，etcd 被听成 EED。**无法确定的地方会明确标出「以屏幕为准」或「口播未说清」**，不编造。
- 一华边讲边在飞书文档里打英文提纲和 Python 伪代码，后面的截图里能看到它逐渐变长。源码是直播当时的 vLLM v1 树，函数名、注释和行号都以屏幕为准。
- 时间戳格式为 `[时:分:秒]`，便于回到原视频核对。
- 画面多数是共享的飞书文档或 Neovim（深色主题，打开 vLLM v1 源码），右侧三人的 Zoom 小窗，以及底部章节栏。有些帧带有 macOS 菜单栏、浏览器标签或播放器边框，不影响阅读正文。

## 如何使用这份笔记

- 如果你完全没有接触过 Prefix Caching，建议按顺序看：先搞清 **在 vLLM 出现之前，一次推理的输入输出长什么样**，再理解为什么普通 KV 存储不够、必须做 **最长前缀匹配**，然后用课堂上的 **ABCDE / ABCDF** 例子和 **分块链式哈希** 把 store / retrieve 走通，接着看 **存储有限时 eviction 为什么必须从每个 request 的尾部往前扔**，最后才进入 **vLLM v1 源码里这些想法分别对应哪些函数**。
- 中间和后半有大量找工作、开源和知识问答，已经按主题归到对应章节，并在文末「工程经验」里再汇总一遍。现场问答都写进去了，不省略。
- 文中的接口、伪代码、函数名和数字以课堂上实际讲过、屏幕上出现过的为准。重点、坑和取舍已加粗。

## 目录

- [1. 开场：主题、嘉宾，以及和 Dynamo 像不像](#1-开场主题嘉宾以及和-dynamo-像不像)
- [2. 先抛开 vLLM：用第一性原理想 Prefix Caching](#2-先抛开-vllm用第一性原理想-prefix-caching)
- [3. 最原始的推理接口](#3-最原始的推理接口)
- [4. 核心抽象：KVCacheStore 的 store 与 retrieve](#4-核心抽象kvcachestore-的-store-与-retrieve)
- [5. Prefix-based matching：和普通对象存储的差别](#5-prefix-based-matching和普通对象存储的差别)
- [6. 算法：Trie，以及更常用的分块 + 链式哈希](#6-算法trie以及更常用的分块--链式哈希)
- [7. 接到 Redis：store 与 retrieve 的伪代码](#7-接到-redisstore-与-retrieve-的伪代码)
- [8. 中场闲聊：从 VGG 到 RAG](#8-中场闲聊从-vgg-到-rag)
- [9. 找工作问答（上）：小厂、自学项目、PhD 和三条路线](#9-找工作问答上小厂自学项目phd-和三条路线)
- [10. 知识问答（上）：MoE、Redis 前缀树、chunk 粒度、量化与语义匹配](#10-知识问答上moeredis-前缀树chunk-粒度量化与语义匹配)
- [11. 开源问答（上）：怎么参与、good first issue、双向奔赴](#11-开源问答上怎么参与good-first-issue双向奔赴)
- [12. Eviction：大模型 KV cache 的特殊约束](#12-eviction大模型-kv-cache-的特殊约束)
- [13. 回到 vLLM 源码：get_computed_blocks 与哈希](#13-回到-vllm-源码get_computed_blocks-与哈希)
- [14. SpecializedManager 与 Sliding Window Attention](#14-specializedmanager-与-sliding-window-attention)
- [15. store：cache_full_blocks](#15-storecache_full_blocks)
- [16. 分配失败就会 eviction：maybe_evict_cached_block 与 LRU](#16-分配失败就会-evictionmaybe_evict_cached_block-与-lru)
- [17. 小结：vLLM 里的 prefix cache 并不神秘](#17-小结vllm-里的-prefix-cache-并不神秘)
- [18. 知识问答（下）：跨模型复用 KV、Dynamo 的侵入式改动、PD 的小 PR](#18-知识问答下跨模型复用-kvdynamo-的侵入式改动pd-的小-pr)
- [19. 找工作与开源问答（下）](#19-找工作与开源问答下)
- [20. 收尾问答：block_size、多级存储、覆盖还是换出、PD PR 与默认值 16](#20-收尾问答block_size多级存储覆盖还是换出pd-pr-与默认值-16)
- [21. 工程经验](#21-工程经验)
- [22. 重点回顾](#22-重点回顾)

---

## 1. 开场：主题、嘉宾，以及和 Dynamo 像不像

月球大叔先交代今天的主题：先 **简单讲一下 Prefix Caching**，快速过一遍，然后做答疑。一华是常驻嘉宾，不再多做介绍；今天的飞行嘉宾是 **Kaz**。`[0:00:00]`–`[0:00:53]`

![烧录字幕介绍 Kaz 和一华](slides/00-00-12.webp)

*`[0:00:12]` 月球大叔介绍两位嘉宾。烧录字幕把两句话挤在一起，写成了「然后 Kaz 大神是我之前跟大家提到过的 Yihua 大神」，容易读歪。结合口播，更准确的意思是：**一华大神之前已经介绍过、一直是常驻嘉宾；今天的飞行嘉宾是 Kaz。***

Kaz 的背景，现场是这样介绍的：本科转专业；转专业的路径是 **做开源、参加 Google 编程之夏**；之后又通过开源去 **MSRA** 实习，再通过开源来美国读研究生；「反正手里边有几万 star」。月球大叔说，如果大家想问 **如何参与开源、如何转专业、转完之后怎样更顺利地发展**，都可以问 Kaz；vLLM 相关的问题则「一华老师妥妥的」。`[0:00:20]`–`[0:00:58]`

开场不久就有观众问：他们这个项目是不是跟 **NVIDIA Dynamo** 比较像。一华的回答是：确实有点像。他和 Dynamo 那边的人（口播里像是他们的 lead，转写不够清楚，不写死名字）偶尔聊过，双方内部其实都有一套，**vision 都很像**。这个 vision 很重要：大家会做 **大模型的集群化部署**，去做调度、去做已经 **超过单个 instance** 的 large-scale 优化。这和当年在 GPU 上做模型优化的那一波很像；Dynamo 也是这个时代应运而生的一个优化框架。可能有些公司会用 Dynamo，但一定也会有社区和产品这边的市场。`[0:01:00]`–`[0:02:00]`

然后他们决定先暂停答疑，由一华共享屏幕，先讲一轮 Prefix Caching。月球大叔特别说明：这门课不想弄成教科书老师上课的样子，还是 **边讲边聊天**。共享权限申请好之后，一华的飞书文档出现在屏幕上。中间还有几句轻松的互相打趣（「Kaz 老师非常上镜」之类），与技术内容无关。`[0:02:03]`–`[0:03:00]`

![一华开始共享飞书文档](slides/00-03-20.webp)

*`[0:03:20]` 共享屏幕开始。文档标题是临时写的「FIXME -- vLLM prefix caching」，左边已经有「Prefix caching」一节。右侧三小窗从上到下是一华、月球大叔、Kaz。菜单栏时间是 Fri Apr 11 7:52 PM。*

## 2. 先抛开 vLLM：用第一性原理想 Prefix Caching

一华一上来就定了学习方法：**先抛开 vLLM**。虽然今天主题是 vLLM 的 prefix caching，但先不要陷进框架内部那些复杂实现，先想「prefix cache 这件事的逻辑大概长什么样」。`[0:03:00]`–`[0:03:20]`

他建议大家回忆很久以前、大概 **2023 年** 的时候，HuggingFace Transformers 那种很原始的 inference 接口是什么样的。原因很明确：vLLM 内部已经和分页、调度、各种并行缠在一起，先跳出去，再问——如果要从头设计一个做 prefix cache 的 Python class，它应该长什么样？`[0:03:20]`–`[0:06:00]`

月球大叔接了一句，说这就是最近硅谷特别流行的面试方式：**第一性原理**，让你抛开一切框架，去想这件事本身应该怎么完成。他劝观众不要先去「学各种乱七八糟的框架」，框架本身没那么神；你有需求，就先想自己写一个 class 怎么把这个需求完成。vLLM 官方文档里 prefix caching 一节、PD 分离一节、LoRA 一节，这些 section 只是给大家一个提纲挈领的路标。**比较合理的学习方式是：先假设没有 vLLM，自己把这件事过一遍、再想一遍，然后再去看 vLLM 怎么实现。** `[0:05:50]`–`[0:07:20]`

![飞书里开始写最原始的 llm.inference 接口](slides/00-04-00-board.webp)

*`[0:04:00]` 一华开始在文档里写 `llm.inference(`，参数先写了 `input_tokens` 和 `previous_kv_cache`。烧录字幕提到 tokens 可能是 lists。完整接口下一张图里写完。*

## 3. 最原始的推理接口

抛开 vLLM 之后，一华把一次推理写成了这样一个非常原始的接口。完整写在飞书代码块里的是：

```text
llm.inference(
  input_tokens: list[int],   # N tokens
  previous_kv_cache: list[Tensor],  # M tokens' kv cache, M < N
) -> output_tokens, new_kv_cache

output_tokens: # N' new tokens
new_kv_cache:  # kv cache of N + N' tokens
```

意思是：

- 输入里有当前的 **N 个 input tokens**。
- 另外还可以带上之前已经算好的 **previous KV cache**。这里的 M 一般小于 N，表示你可能只带了前缀里已经缓存的那一段，而不是整段输入都已经有 KV。
- 真正的 HuggingFace 接口可能更复杂，tokens 也可能是 list of list，课堂上把它简化成 list of tokens。
- 输出有两样：新生成的 **N' 个 output tokens**，以及一份 **新的 KV cache**。这份新 cache 对应的是 **N + N' 个 token**——也就是原来的输入再加上刚生成的部分。一华说也可以把它叫做 updated KV，名字怎么叫不重要。`[0:03:20]`–`[0:05:20]`

![写完的原始推理接口，以及 Key / Value 的对应关系](slides/00-07-40-board.webp)

*`[0:07:40]` 接口已经写完。文档下方补了两行：**Key: tokens**，**Value: KV cache tensors**。这就是后面整个 prefix cache 系统的第一性抽象。*

这是 vLLM 出现之前、大家最早做推理时一个非常原始的 interface。后面所有 store / retrieve / eviction，都是在这个接口上面往外长出来的。

## 4. 核心抽象：KVCacheStore 的 store 与 retrieve

有了上面这个接口，一华问：如果要从头设计一个 prefix cache system，这个 Python class 应该长什么样？

他的答案是：最核心的东西，其实和传统系统里的 **Redis、object store** 都很像。本质就是一个 **key-value**：

- **Key 是 tokens**（因为 tokens 和这份 KV 是一一对应的，你只要把 token 序列当做 key）。
- **Value 就是这些 KV cache tensors**。

于是可以想象一个 class，课堂上把它叫做 **`KVCacheStore`**，最主要只有两个函数：

```python
class KVCacheStore:
    def store(tokens, kv_cache_tensors):
        pass

    def retrieve(tokens) -> kv_cache_tensors
        pass
```

存的时候，只要把 tokens 告诉它，它就能把对应的 KV 存下来；取的时候，只要把 tokens 告诉它，它就能「非常自然地」帮你找到这份 KV，再返回回来。一华说，这就是一个 very high-level 的 interface，非常简单。`[0:07:20]`–`[0:09:00]`

![KVCacheStore 的两个接口](slides/00-08-50-board.webp)

*`[0:08:50]` 板书上的 `KVCacheStore`：`store(tokens, kv_cache_tensors)` 和 `retrieve(tokens) -> kv_cache_tensors`。烧录字幕：「然后取的时候我只需要把 token 告诉他，他就能 somehow 非常自然」地找到对应的 KV。*

## 5. Prefix-based matching：和普通对象存储的差别

和传统 object storage 不一样的地方，是这套系统里多了一个非常重要的新特性，叫做 **prefix-based matching**（最长前缀匹配）。

传统对象存储里，一个 key 对应一个 value；两个 key 不一样，对应的 value 也就不一样，几乎是精确匹配。但在大模型这里不行。课堂上的标准例子是：

- Tokens 1：`ABCDE` → `[KV1, KV2, KV3, KV4, KV5]`
- Tokens 2：`ABCDF` → `[KV1, KV2, KV3, KV4, KV6]`

也就是前四个 token `ABCD` 完全一样，所以前四个位置的 KV 可以共用；只有最后一个 token 从 `E` 变成了 `F`，才需要一份新的 `KV6`。

如果先调用：

```text
kv_cache_store.store("ABCDE", [KV1, KV2, KV3, KV4, KV5])
```

下一次再调用：

```text
kv_cache_store.retrieve("ABCDF")
```

我们期望它返回的是 **前四个** `[KV1, KV2, KV3, KV4]`，而不是因为 key 不完全相等就什么都不回。这就是 **longest prefix** 匹配：系统里已经有 `ABCD` 对应的 KV，就应该把它取出来。`[0:09:00]`–`[0:11:50]`

![Prefix-based matching 的标准例子](slides/00-11-20-board.webp)

*`[0:11:20]` 板书上的例子已经写全。先存 `ABCDE` 的五份 KV，再对 `ABCDF` 做 retrieve，期望命中前四个。烧录字幕把「最重要的一个抽象就是要做 prefix-based matching」认成了 free fix，以屏幕为准。*

一华强调：这个问题本身不是那么难，归根到底就是一道算法题——给你两个字符串，做最长前缀匹配。再扩展一点：系统里已经有 100 个字符串，现在又来了一个新的字符串 B，问它和这 100 个里 **最长的 overlap 是多少**。月球大叔也说，这是一道很典型的算法题。`[0:11:50]`–`[0:12:30]`

## 6. 算法：Trie，以及更常用的分块 + 链式哈希

做这件事可以用各种各样的算法。最典型的数据结构是 **Trie**（字典树）：内部维护一个树状结构，沿着这棵树走，就能看到匹配了多少。`[0:12:20]`–`[0:12:50]`

但一华马上说：**在 practice 里不一定要搞这么复杂的数据结构**。这种结构本身很 fancy，可越复杂的东西维护起来越麻烦，出错概率也越大。

一个比较简化的方法，是先对进来的 tokens 做 **chunking（分块）**，把它切成一块一块的。例如进来的是 `ABCDEF`，先切成 `"AB"`, `"CD"`, `"EF"` 三块，再分别计算每一块对应的哈希，作为真正存到存储系统里的 key。`[0:12:50]`–`[0:13:30]`

![提到 Trie，并准备用分块来简化](slides/00-12-50-board.webp)

*`[0:12:50]` 文档里写下了 `"Trie"`，下面准备把 `ABCDEF` 切块。烧录字幕：「所以一个比较简化版的方法，就是说你先给进来的这些 tokens 做一个 chunking」（字幕把 chunking 误识别成了 TRONKIN）。*

这里有一个关键点：**后面一块的哈希，不能只看自己这块的内容，还必须带上前面的前缀。** 不然 `CD` 接在 `AB` 后面，和别处一个孤立的 `CD`，在存储里就会撞到同一个 key，但它们的 KV 根本不是一回事。所以要做一个 **prefix hash** 算法：当前这一块的 key，等于「到目前为止的前缀哈希」再加上「当前这块的内容」。算完一块，就把 prefix hash 更新成最新的值，再去算下一块。`[0:13:30]`–`[0:16:20]`

飞书里写下的代码是：

```python
prefix_hash = ""
for chunk in chunked_tokens:  # ["AB", "CD", "EF"]
    chunk_hash = hash(prefix_hash + chunk)
    prefix_hash = chunk_hash
```

含义逐步拆开就是：

1. 一开始 prefix hash 是空的。
2. 算 `AB` 时，哈希只依赖于 `AB` 自己。
3. 算 `CD` 时，哈希依赖于 **前面的 prefix hash（已经包含 AB）加上当前的 CD**。
4. 每算出一个 `chunk_hash`，就把它写回 `prefix_hash`，于是 prefix hash 始终更新到「到目前为止所有块」的最新状态。
5. 这样，进来的一串 tokens 就会变成一个 **list of chunked prefix hashes**，后面就可以拿这些哈希去对 cache blocks。

月球大叔还打趣说：这不仅是在教 prefix caching 该怎么做，如果去面大公司的 LeetCode，这套思路也很完整。`[0:15:00]`–`[0:16:30]`

![分块后的链式 prefix hash](slides/00-15-30-board.webp)

*`[0:15:30]` 板书上已经有 `"ABCDEF" -> "AB", "CD", "EF"`，以及上面那段 `prefix_hash` 循环。烧录字幕：「然后当前的这个 prefix hash 等于 function」。注意屏幕上第 3 行当时还写着 `hash(prefix_hash + chunk)`，下一张完整版会再多写一行把 `prefix_hash` 更新回去。*

## 7. 接到 Redis：store 与 retrieve 的伪代码

有了「tokens → list of prefix hashes」之后，就可以把它接到背后的 object storage。课堂上用 **Redis** 来打比方，并不是说 vLLM 真的把 KV 存进 Redis；一华后来说，这是为了便于理解的伪代码。

完整写在飞书里的 store / retrieve 是这样的：

```python
prefix_hash = ""
for chunk in chunked_tokens:  # ["AB", "CD", "EF"]
    chunk_hash = hash(prefix_hash + chunk)
    prefix_hash = chunk_hash

# Given chunked prefix hashes, chunked kv cache
# store
for chunk_hash, chunk_kv in zip(...):
    redis.put(chunk_hash, chunk_kv)

# retrieve
for chunk_hash in ...:
    kv_chunk = redis.get(chunk_hash)
    if kv_chunk is None:
        break
```

读法是：

- **Store：** 把每个 chunk 的 prefix hash 和对应的那一块 KV，成对 `put` 进 Redis。
- **Retrieve：** 按从前往后的顺序，一块一块 `get`。如果某一块已经 `get` 不出来了，说明从这里开始 **没有 matching**，就要 `break`。前面已经取到的那些块，就是命中的最长前缀。

一华说，如果大家对这套逻辑背后的实现感兴趣，他们做的那个 **LMCache** 项目，就是基于这样一个 high-level idea：里面就是一个 store 方法、一个 retrieve 方法，把事情做完。`[0:16:30]`–`[0:19:00]`

![接到 Redis 的 store / retrieve 伪代码](slides/00-18-20-board.webp)

*`[0:18:20]` 完整伪代码。烧录字幕：「其实我们做的那个 LMCache 那个 project，就是基于一个这样的一个 high level 的 idea」。文档左侧目录里已经出现 Prefix caching、Prefix-based matching，稍后会加上 Eviction。*

接下来要进入一个稍微更 advanced 的话题：**系统的存储量是有限的**。GPU memory 就那么大，CPU memory 也没有无限，不可能无限制往里塞，于是必须面对 **eviction**——这是所有做缓存的人最常讨论、也最容易有疑义的一块。不过他们决定先打断，做一轮 QA，稍后再回到 eviction。`[0:18:00]`–`[0:19:20]`


## 8. 中场闲聊：从 VGG 到 RAG

先打断之后，弹幕和聊天先飘到了一些和 prefix cache 没有直接关系、但现场确实讲了的话题，这里按原顺序记下。

有人感叹「五年前不是还在 VGG16 吗」。现场纠正：VGG 大概是 2015 年发的，2016 年印象里是 ResNet（口播有一句「net」，结合上下文是 ResNet），算起来已经是十年前、上古时代的事；Deep Learning / CS231n 那一批也是。月球大叔说前一段时间看李宏毅老师的 YouTube 课程，李宏毅说 **2023 年 LLM 爆火之前的那些论文和课程，都已经是上古课程和论文**。2015 到 2025，变化大到「物是人非」。强化学习那些东西现在其实还在用，但感觉已经是上一波浪潮。有人提起那句老话：**不能高估自己一年之内能完成的事情，也千万不要低估十年之内能完成的事情。** 2015 年还在读本科的时候，谁能想到后来会有 GPT 这种事。`[0:19:10]`–`[0:21:00]`

接着有人讨论 RAG：脱离环境、只有模型是不行的；RAG 的知识可以是新的，但模型本身没有那种最新知识，不能缺少外部的「外挂」。这是弹幕里「RAG 到底需不需要」的讨论，现场没有展开成一节课，只是认同不能只靠模型参数里那点知识。`[0:20:40]`–`[0:21:20]`

## 9. 找工作问答（上）：小厂、自学项目、PhD 和三条路线

**问：去 AI 小厂是不是更好？**

月球大叔先反问：你说的小厂是已经上市的小厂，还是 Kimi 这种「当红炸子鸡」，还是「六小龙」，还是硅谷那些特别强的 infra 公司？如果是后面这几类，当然很好。以前老觉得去了创业公司，职业生涯会受影响；但来硅谷一看，那些当红 AI 小公司出来的人，其实是被 **疯抢** 的。他们在小公司把最先进的 AI infra 从 0 到 1 做完，再去大公司——大公司在这一块往往更慢，缺的就是这种人。一华补充：小公司做 0 到 1 的事情比较多，大公司会看重这种综合能力；如果你把 infra 从 0 做到 1，大公司正好缺这一块。就算小公司最后没有被收购或上市，再回到大公司接着挣钱，也没那么可怕。不过要具体分析：如果大公司那套 infra 已经很成熟，它可能只需要一个特别 focus 的人，你比较全面地做 0 到 1，它反而不一定需要。`[0:21:10]`–`[0:22:40]`

月球大叔补了一句：如果你是去一个 together AI，或者去一华这种新成立的、有很多 open problem 的公司（口播里「together AI」是否确指 Together AI，以口播为准），满足之后想去哪就去哪，基本条件是够的。现在提到的 KV 这些东西，大公司肯定更慢；你在小公司有这方面的经验积累，非常宝贵。但如果你进小公司只是重复造轮子，就不一定还需要了。`[0:22:30]`–`[0:23:10]`

有人问 **vLLM 里的 prefix cache 和 SGLang 里的能不能讲一下**。他们决定这块大问题放到后面、先把本节讲完再展开。后面知识问答里会回到 chunk 粒度、vLLM 用 16、SGLang 可以更细甚至到 1 的对比。`[0:23:10]`–`[0:23:30]`

**问：想找 MLC 的工作，有什么推荐的项目可以自学？**

月球大叔还是那句话：**你就学 vLLM 加 LMCache，就够了。** 这个直播的常驻嘉宾是一华，还有坤泰是 vLLM 这边的，再加上 LMCache 的负责人。这两个项目正在欣欣向荣的发展初期，现在学，能够按照第一性原理去学——还没有到后期各种重构、各种技巧之前，最本质、最纯粹、最核心的那一层。每个项目都有自己的优先级，上来做的肯定是最核心、最重要、最短时间内不会变的东西。**越早参与，收益的乘数越大**：早期可能乘以 100 倍，中期 50 倍，后期可能只剩 10 倍、5 倍。一华也说，越早进来，越能清楚理解里面的架构；项目时间越长，里面的复杂度就越高。vLLM 也是：一年前的代码其实还挺好看，现在 V0 / V1 已经能把人绕晕。他们现在最受欢迎的视频，就是坤泰那期「仙人指路」，把 V0 里哪几块代码是核心、V1 又是怎样，指给大家看——可见很多人看 vLLM 时已经陷入相当大的困难。`[0:23:30]`–`[0:25:20]`

月球大叔再补一点：学 AI infra、学 LLM，最好的方式不是先在网上说要补 ML、要去上某某课、上 MIT 的分布式系统。那些固然重要，但 **最直接的方式是参与到一个高速成长的项目里**。现场还问到「还在上 OS 系统课吗」，一华说没有了。月球大叔观察到两种人：一种疯狂补名校牛课，另一种就是刚才说的「拿起来就干」。LLM 时代，想做第一种其实很难做完，还是拿起来就干，那些课已经 dated。而且因为这些项目还在比较早期的高速成长阶段，能做的 contribution 其实很多，没有大家想的那么难 get started，社区人也很 friendly。`[0:25:20]`–`[0:26:30]`

**问：LLM / vLLM 方向的高年级 PhD，怎么提高自己在工业界求职的竞争力？**

有人说「只要懂 LLM 的 PhD，现在工业界求职都很有竞争力」。现场觉得「懂」很难定义。如果本身做偏算法，去核心模型团队，要求简直逆天；做 LLM infra 的人现在比较缺。但另一边，缺人并不等于好进：最近听到的一个数字是，**面 40 个、面 50 个，到最后能够入选的可能也就两个**。还有一个现象：很多做传统后端的人，因为公司业务都在 support ML，会包装成「我现在是做 AI infra，我在找 AI 工作」，面试竞争变得很大。硅谷对市场风吹草动特别敏感，太多人涌向这边。机会很多，但真正到市场上，每个岗位的竞争压力都不小。`[0:26:30]`–`[0:28:10]`

月球大叔把大方向分成三条，并强调 **先选一条路线**：

1. **应用层**：做 agent、做 MCP 这些最近的东西。他的判断是，这块在大厂里的蛋糕没有想象那么大——更像是用新的 agent 技术去改造已有的搜广推业务，属于 **存量蛋糕，不是增量蛋糕**。外面信息翻天覆地，但真正落到 engineer 岗位上，看 LinkedIn 会发现很少。
2. **中间的 modeling 层**：大厂或明星创业公司里做 RLHF / 训练、以及搞数据的那些组。要求不低，竞争也很激烈。
3. **下层 AI infra**：数据、GPU 集群、AI inference。

第二点，而且非常不是技术方面的：**你能不能在这条路线上找到之前的师兄、学长学姐，在某个大公司任职，帮你内推。** 这些好岗位不太流通。每个组都在宣称自己跟大模型沾边，但到底是核心，还是只是蹭一点，很难从外面说清，所以内推很重要。没有内推会非常吃亏。`[0:28:10]`–`[0:31:20]`

第三点：高年级 PhD 再单纯灌水，已经没什么用。工业界比学术圈「要钱」得多（口播原意更像是更看实效），灌几天水帮不上太大忙。**最硬的还是提前参与工业界**：想去哪个组，就提前参与那个组的开源；想去 AI inference 创业公司，就参与 vLLM、SGLang，或 HuggingFace 这类开源框架，这是最直接了当的事。`[0:30:20]`–`[0:31:20]`

有人问 **MLC 和工业界 AI infra 这两个岗位实际中的区别**。现场觉得用词都很近，没什么本质区别：有些公司叫 AI infra，有些叫 MLC engineer，有些叫 AI platform engineer。月球大叔之前出过视频，核心就是三层：**底层算子、中间 platform、上层框架**。`[0:31:20]`–`[0:32:20]`

## 10. 知识问答（上）：MoE、Redis 前缀树、chunk 粒度、量化与语义匹配

**问：怎么支持 MoE？**

现场说，这其实是两个很重要的问题：**DP 和 EP**。可以去翻坤泰老师之前几期课（他们回忆是上上次）。弹幕里还有朋友说，前两天面试被问到 TP、DP、PP、EP 这些东西——答案仍然是：去看坤泰老师的课，那张图应该看过。MoE 的支持本身是个挺大的 topic，不是一句「vLLM 支不支持 MoE」就能说完。一华补充：他跟相关的人聊过，MoE 会是接下来很近一段时间内非常重要的一个 focus，因为 MoE 模型会越来越广泛地用在 production 里——从 DeepSeek 开始（口播「拉它」结合上下文是 DeepSeek），包括当时马上可能也有新的 MoE 模型。vLLM 内部也会有 ongoing 的、更好的 MoE 支持。对懂 MoE 的人来说，这是很好的 contribution 机会。月球大叔推荐两个项目，下次可以请人来讲：**FatMoE**（阿里巴巴的一个项目）和 **OpenMoE**（NUS 的一个项目）。具体下次请来的老师姓名，口播不够清楚，这里不写死。`[0:32:20]`–`[0:34:20]`

**问：前缀匹配这个抽象在 Redis 里怎么实现？不会是每个路由节点都持有一个 Redis 外的全量树吧？**

一华说其实不需要一棵全量树，所有东西都可以按 chunk 来调。假设每个 request 平均 1 万个 token，再有几千个 request，chunk size 如果是 256 或 512，树节点不会那么多。尤其当 KV 本身已经很大的时候，维护这棵树的开销，相比 KV 本体也不算大。retrieve 的 interface 仍然是：每一个 chunk 有自己对应的 hash，同时对应一个 KV 的 block / object；拿出来的是一个一个 object，不会说同一次 retrieve 就莫名其妙 match 到很多种不同的 object。前面伪代码里，一旦某一块 get 不到就 break，已经表达了这一点。`[0:34:20]`–`[0:35:50]`

**问：通过什么方法来决定 / 优化 chunk 大小？**

这也分两种情况。

- **在 serving engine 内部**（vLLM 内部，或 SGLang 内部）：这个其实跟着 engine 自己的设计走。vLLM 内部用的是 token 分页，**page / block size 是 16**，所以就是 16 个 token 一块。SGLang 做的可能更 fine-grained，最高其实可以支持到 **size 等于 1**。但本质没有什么区别，算法上都是一个东西。
- **在 engine 外部**，比如想把 KV 从 engine 里拿出来，移到 CPU 上，或移到 disk 上，就会有一个 **trade-off**：
  - object **太小** 时，每次存或取的 transaction overhead 会变得很大，拖慢整个存取时间。一华随口举了数量级：每个 object 如果只有 100K，存 1 万个 object，和每个 object 更大、个数更少，开销感觉会很不一样。
  - object **越细**，match 可能越准确。比如 chunk 是 256 个 token，最后的小尾巴上可能有 100 来个 token match 不到那完整的 256，命中率就会受影响。

这是 **hit rate 和存取性能之间的 trade-off**，需要调参。一方面看存取 overhead 和 object size，可以做分析；另一方面看上层整个系统业务的性质，比较偏上层业务的调法。`[0:35:50]`–`[0:38:20]`

有人追问：这些 chunk 是不是动态变化的？一华说，至少他们写的这个例子里，chunk 个数 / token 数是定的，也可以说 SGLang 那种「可以等于 1」是另一种选择。SGLang 和 vLLM 的逻辑不太一样，不同框架看中的点和取舍不一样，很正常，就像当年 TensorFlow 和别的框架那样。`[0:38:10]`–`[0:38:50]`

**问：如果 KV 量化了，cross-request 的 calibration / scale 不能一样，还能复用 KV 吗？**

一华觉得量化以后其实还是可以复用，只要还是同一个 model。真正用的时候再做处理，比如存的是量化后的 KV，但需要的是 BF16 的 KV，可以先 **dequantize** 再放到模型里用。你做了 scale，或用了更精妙的方法、把 error 摊到一个矩阵、均摊到各个 element 上，都需要把它重新变回目标模型想要的 computation 格式。结论是：**仍然可以复用，但中间要有一步格式对齐 / 反量化。** `[0:38:50]`–`[0:40:10]`

**问：prefix 允许模糊匹配吗？比如两个用户的 prompt 语义上、embedding 非常接近。**

一华看到弹幕，欢迎大家去读他们组今年的一篇论文（口播里的篇名转写不清楚，屏幕当时也没有打出完整标题，**这里不编造篇名**）。除此之外，还有一种思路：prompt 进来以后，先不送给大模型，先做一次 **embedding search**；如果发现之前有一个 request 和当前 request 非常接近，就直接返回之前的结果，不再过 LLM。这就是 **semantic cache** 一类想法。一华说，过去十几年存储领域里，用存储换计算的这种文章非常非常多。CacheBlend 他们已经约好了，后面会来一场 CacheBlend 的 talk，可能中间会穿插讲它在 LMCache 里怎么实现；到时候的飞行嘉宾是 **嘉怡**（口播称「一华的亲生师弟」）。`[0:40:10]`–`[0:41:50]`

## 11. 开源问答（上）：怎么参与、good first issue、双向奔赴

**问：怎么参与 vLLM 项目，从里面做一些小 issue？**

一华说要看具体的 commit / 社区怎么运作。vLLM 有专门的 label、issues 给大家 contribute，好像还有 project dashboard。一个 generic 的思路是：社区会设置一些很简单的 **good first issue**，优先级不一定高，目的主要是吸引更多 contributor join。这些 issue 里面熟悉的人可能三五分钟、十分钟就能解决，但留着让大家参与进来。一般来说，是先 go through 项目比较 large 的 high-level plan，再去看具体的 issue，觉得自己有可能解决，就在里面先沟通 plan，再做 PR。贡献的手段也很多，帮忙宣传社区、帮忙做 testing，都是 contribution。`[0:41:50]`–`[0:43:40]`

月球大叔想得更具体：能不能以 LMCache 为例，像当年编程之夏那样，把遗留下来的、他们很清楚该怎么解决、大概改 1 到 3 个文件就能完成的 20 个 issue 列出来，自己先不做，留给更多人来解决。他最近跟 LMCache 那边聊，觉得有两个问题：**文档有点炸**，以及上手有点困难。他提议这几天讨论怎么帮 LMCache 把文档和类似「编程之夏」的 issue 列表做出来；不一定去正式申请 Google 编程之夏，可以先一起写一份文档，把事情讨论清楚再放出去。后台和这几个星期直播、给他发邮件的人让他觉得，大家是真的想学；有人可能坚持两三天或一个月就停，但也一定会有人坚持到最后，应该和这些人一起成长。他们给现场一个 promise：最近会一起讨论出这样一个 list，看看怎么放出来让大家参与。参与了 LMCache，实际上就是在参与 vLLM 那一块的 KV cache。`[0:43:40]`–`[0:46:10]`

一华补充：很多比较早期的开源项目主要都在 rush，文档和开放的 roadmap 不会给你很低 detail 的呈现。你在外面能找到的，无非是做一些 bug 修复之类的工作，这当然是熟悉整个 codebase 的好办法；但之后要深入参与，最好是和 maintainer / core 沟通，找到它的 roadmap。Google 编程之夏的思路就是：core 会跟你聊，给你 propose 一个潜在的 map、几个 idea，你再去 propose 具体的 implementation detail，社区再讨论，制定开发计划。这也是为什么编程之夏有比较高的标准。现在已经有点卷了：以前写个 proposal 也许可以，现在得在社区混到特别熟才进得去。`[0:46:00]`–`[0:47:10]`

两边都强调 **双向奔赴**，不要指望核心贡献者用业余时间手把手带人——他们都有全职工作，这个要求太高，对双方都不公平。开源没有门槛，愿意都可以 contribute，但付出的时间是对等的：你想了解一个长期、比较大的 project，前提是你已经在社区看过、提交过不少 commit，对方才愿意花时间一起讨论；不可能你随手提几个文档问题，就要跟人家聊大方向。从完全没参加过编程之夏，到成为某个项目里非常有质量的 contributor，这个过程很难，但也没有那么难。刚开始一定不熟悉，反馈也特别少，不知道怎么做；这既取决于社区里其他人愿不愿意帮你——Kaz 说他当年的社区很愿意帮助人，哪怕是 stupid request 也会告诉你为什么，并给比较好的 code review——更取决于个人：你要敢于提出那些看起来很傻的、只是 fix 两个 typo、两个 bug、fix template、fix 一个 function 的文档 PR。或者你跑出 bug 看不懂，也提出来，并 **坚持一段时间**。这一段时间你可能看不到什么结果，熬过去之后路就通了。`[0:47:10]`–`[0:51:10]`

月球大叔说，私下约一华或别的老师「我现在要怎么跟你聊一下」，大家可能都不太愿意给这个时间——一华还有公司 CTO 的身份，时间太宝贵，对双方不公平。但你如果每周都提 PR，即使是很小的，**过去三四个、一两个 PR，绝对会有人去看**。过去几年无数人来找过他们，最后能坚持下来的，用一只手都数得过来。从很小白开始一点点做，做着做着，等到你觉得可以去跟老师咨询更深层问题的时候，你可能已经不需要了，因为你已经在过程中成长了。这是一件很「笼统」但非常真实的事。`[0:49:30]`–`[0:51:20]`

现场还提到，最近 **凯超**（游凯超）在 X / Twitter 上很火，有人说他一个人相当于 carry 了 vLLM 社区，贡献非常多。月球大叔说自己并不认识凯超，但把这当成「双向奔赴」的例子：每个人打开项目都是十几个 issue、十几个东西，想单纯靠约时间聊天来参与，已经不可能；**show me your PR**。社区能做的，是把 10 到 20 个比较好的、没有那么高 priority 的 good first issue 列出来，再加一些比较透明的 roadmap，降低 get started 的门槛。涉及商业的那部分肯定不能完全公开，但 open source 的 roadmap 对大家会很有帮助。`[0:51:20]`–`[0:52:40]`

他们接下来想帮一华他们做两件事：

1. **文档的 quickstart**。一华他们太了解这个项目，写出来的东西月球大叔都有点看不懂；反过来，两个「业余的、没有那么精深」的人写出来的文档，可能大家反而都能看懂。
2. 和他们讨论出一个 **onboarding 的入口**：10 到 20 个 issue。这些 issue 必须是一华觉得对项目有帮助的，但他们自己没时间做——因为有更重要的，比如最近的 PD 分离。而 contributor 做完之后，又能够帮简历增光添彩。

其他就全靠大家自己努力。有人吐槽「看小红书评论，这不是一直在看吗」——现场已经回答了好多问题。他们先继续把 eviction 讲完，再接着后面大约还剩的十来个问题。其中一个先记在这里、后面会答： **vLLM 在不同节点能不能用不同参数规模的模型，能不能复用 KV cache。** `[0:52:40]`–`[0:54:00]`


## 12. Eviction：大模型 KV cache 的特殊约束

回到技术主线。Eviction 是老生常谈：任何 cache system，当存储满了，总要决定把里面的什么丢掉。通用的 eviction 算法很多，**LRU、LFU**，以及各种 least-whatever-used，都可以用。`[0:54:00]`–`[0:54:40]`

![Eviction 小节开始，先写下 LRU、LFU](slides/00-54-30-board.webp)

*`[0:54:30]` 飞书文档新增 Eviction 一节，先写了 `LRU, LFU...`。上面还留着前面的 Redis 伪代码。烧录字幕提到：在 large language model 的 KV cache storage 里，有一个非常特殊的需求。*

特殊之处在于：**你不能完全只按时间去扔。** 还是用 `ABCDEF` 这个 prompt 来想。在存储里它被切成三块：

```text
"ABCDEF" --> ["AB", KV1], ["CD", KV2], ["EF", KV3]
```

一旦你把最前面 `AB` 的 KV1 给 evict 掉了，后面的 `CD`、`EF` 即使还在，也 **没有用了**。因为你要做的是 prefix-based matching：前一半 prefix 的 KV 已经不在系统里，后面一半就算还在，也接不上。所以这里有一个 **specific to large model** 的 eviction 逻辑：

> **如果真的要 evict，应该先从每一个 request 的最后面开始扔。**

也就是先考虑丢掉 `EF` / KV3，而不是先砍掉作为前缀的 `AB`。至于用 LRU 还是 LFU，用链表还是别的结构去维护，都可以，这些实现跟传统系统里的 LRU 是一样的。要额外注意的，是这个「必须从尾巴往前」的约束。`[0:54:40]`–`[0:56:40]`

![从 request 尾部开始 eviction 的例子](slides/00-55-50-board.webp)

*`[0:55:50]` 板书上的 `"ABCDEF" --> ["AB", KV1], ["CD", KV2], ["EF", KV3]`。烧录字幕：「我会先从每一个 request 最后面就开始进行」。一华边讲边指着最后一块。*

讲完这一段，他们决定快速看一下这些想法在 vLLM 里怎么实现。月球大叔说「精品来了，核心来了」。一华把字调大，打开 Neovim。`[0:56:40]`–`[0:57:20]`

## 13. 回到 vLLM 源码：get_computed_blocks 与哈希

一华说，最核心的东西还是在 **vLLM 的 scheduler** 里。刚才在飞书上写的算 hash、算 chunk，这些在 vLLM 代码里都能找到对应。他先在 scheduler 里定位到：每当一个 request 来的时候，会把它传给 KV cache manager，问：我到底 hit 了多少个已经在 storage 里的 KV。如果 hit 了，就把这些已经算好的 block 返回来，同时告诉你有多少 token 对应的 KV 已经在。这和前面那个 **retrieve** 函数干的事情是一样的。`[0:57:00]`–`[0:58:10]`

函数名现场还闹了个小笑话：一华先说最核心的函数叫 `get_computed_blocks`，月球大叔问「你都背过函数名了吗」，一华说好像是 `KV manager` 的 get blocks，又说「没有背错」——随后屏幕上出现的，确实就是 **`get_computed_blocks`**。调用点在 `scheduler.py` 附近，类似：

```python
computed_blocks, num_computed_tokens = (
    self.kv_cache_manager.get_computed_blocks(request)
)
```

![scheduler 里调用 get_computed_blocks](slides/00-57-50-code.webp)

*`[0:57:50]` Neovim 打开的是 vLLM v1 仓库，标签页有 `kv_cache_manager.py`、`specialized_manager.py`、`block_pool.py`、`scheduler.py`。光标附近就是 `self.kv_cache_manager.get_computed_blocks(request)`。左侧还能看到 `(LMCache)` 终端和 `kv_transfer/kv_connector`。路径在 `/root/vllm/vllm/v1/core/`。*

进入 `get_computed_blocks` 之后，可以看到它做的几件事，和课堂上讲的 retrieve 一一对应。函数签名在屏幕上是：

```python
def get_computed_blocks(
    self, request: Request
) -> tuple[list[KVCacheBlock], int]:
    """Get the computed (cached) blocks for the request.
    Note that the computed blocks must be full.
    ...
    Returns:
        A tuple containing:
        - A list of blocks that are computed for the request.
        - The number of computed tokens.
    """
```

如果 `self.enable_caching` 为假，直接 `return [], 0`。否则：

1. 先看这个 request 的 block hashes 是不是已经算过（scheduler 可能之前尝试调度过）；没有的话，就调用核心函数 **`hash_request_tokens`**，把 hashing function、block size 和 request 传进去，得到一个 **list of block hashes**。这就是前面说的「把 request 切成一块一块，再算每一块的 prefix hash」。vLLM 默认的分块是 **16 个 token 一组**。
2. 如果 request 需要 `prompt_logprobs`，屏幕上的注释写的是 skip prefix caching，直接返回空。
3. 还有一段注释很值得看：如果 prompt 长度正好能被 block size 整除、而且所有 block 都已经 cache 住，他们会把最后一个 block hash `pop` 掉再去查找。原因是 `allocate_slots` 假设 `num_computed_tokens` 永远是 block size 的倍数，所以即使最后一块已经 cache 住，也还要再算最后一个 token。注释说这个 limitation 以后有可能拿掉，以稍微提升性能。一华没有把这段注释逐字念完，但屏幕上写得很清楚。
4. 然后把这些 block hashes 传给 **`specialized_manager.find_longest_cache_hit`**，找到最长命中，再把 computed blocks 返回回来。

`hash_request_tokens` 是从 `kv_cache_utils.py` 引进来的。一华在 `kv_cache_manager.py` 文件头上搜索并高亮了这个名字。`[0:58:10]`–`[1:00:20]`

![get_computed_blocks：先 hash_request_tokens，再 find_longest_cache_hit](slides/00-59-20-code.webp)

*`[0:59:20]` `get_computed_blocks` 的核心两步都在屏幕上：`block_hashes = hash_request_tokens(self.caching_hash_fn, self.block_size, request)`，以及 `self.specialized_manager.find_longest_cache_hit(block_hashes)`。烧录字幕把 cache hit 误认成了 longest action，以源码为准。*

所以这套 retrieve 的最核心路径就是：

1. 把 request 变成一个个 block，计算每个 block 的 hash；
2. 把这些 hash 传给 specialized manager——你可以把它理解成前面那个很像 Redis 的东西，可以从里面 get——去做 longest prefix 匹配，返回 computed blocks。

## 14. SpecializedManager 与 Sliding Window Attention

一华往上翻 `KVCacheManager` 的构造函数，会看到：

- `self.caching_hash_fn = sha256 if caching_hash_algo == "sha256" else hash`
- `self.block_pool = BlockPool(...)`
- `self.specialized_manager = get_specialized_manager(...)`

现场对 **`SpecializedManager` 这个命名有点困惑**：它其实就是在做 KV cache 的管理，为什么不叫 KV cache manager？一华解释，这里可能有一个额外问题：不同的 attention 逻辑，对应的 manager、找 prefix 的方法不太一样。正常的 attention 就是从 request 最开头开始，非常简单地找；但有一种新的 attention 叫 **sliding window attention**，它的 token 并不是从每一个 request 的最开始算起，而是从中间某一个地方开始。所以才抽象出这么一类 specialized manager。下面可以看到它的子类。`[1:00:20]`–`[1:01:40]`

打开 `specialized_manager.py`，屏幕上的定义是：

```python
class SpecializedManager(ABC):
    """An abstract base class for specialized managers handle the kv
    cache management logic of different attention layers.
    """
    ...
    @abstractmethod
    def find_longest_cache_hit(...) -> list[KVCacheBlock]:
        """Get the longest cache hit of the blocks. If no cache hit
        is found, return an empty list.
        """
```

文档字符串里还举了 sliding window 的例子：命中结果里可以用 `NULL` 表示被 skip 的 block，例如某种 window 下会返回类似 `[NULL, NULL, 7, KVCacheBlock, ...]` 这样的列表（具体数字以屏幕为准，注释比较密）。`[1:00:50]`–`[1:01:40]`

![SpecializedManager 抽象类和 find_longest_cache_hit](slides/01-00-50-code.webp)

*`[1:00:50]` `SpecializedManager(ABC)` 的定义。烧录字幕也在问：它 handle 的就是 KV cache management logic，为啥不叫 KV cache manager。*

月球大叔说，第一眼看到这个名字，很难把它对应到 KV 这一块，很奇怪；至少应该叫 specialized KV manager，才能看出来有什么关系。一华说这是抽象类，`get` 到的可能是任何一个子类，所以才用了这个名字；但他也同意这个命名会让人困惑。现场甚至说到「要不要提交一个 PR 改一下这个名字」，后来一华表示自己对这块也不是非常熟，没有强烈到要立刻去改，只是说明大家会有不一样的 design ideas。`[1:01:20]`–`[1:03:00]`

往下就能看到子类 **`SlidingWindowManager(SpecializedManager)`**。它的 `find_longest_cache_hit` 和全注意力不一样：注释里写了要从右边开始搜（`Search from right and early stop when a match is found`），并且会处理被 skip 掉的 block，例如把 `[NULL, NULL, 7, NULL, 9]` 整理成另一串带 NULL 的结果。一华的重点是：普通 attention 和 sliding window 找 prefix 的方法确实不同，所以才需要这个抽象。`[1:01:40]`–`[1:02:40]`

![SlidingWindowManager 从右边寻找 cache hit](slides/01-01-50-code.webp)

*`[1:01:50]` `SlidingWindowManager` 的 `find_longest_cache_hit`。注释里写着从右边搜索，并处理 sliding window 下被 skip 的 block。*

## 15. store：cache_full_blocks

刚才讲的都是 retrieve。store 稍微复杂一点，但本质是：vLLM **每次按 block 计算完**，就会往一个叫 block 的结构里，把算完的 block 塞进去。一华说自己也不是记得非常清楚每一个函数名，印象里最核心的是和 block 相关的类；`block_size` 一般是 16，出现在 cache config 一类配置里。`[1:03:00]`–`[1:04:20]`

接下来现场花了好几分钟，在代码里找 **默认的 16 到底写在哪里**，这一段本身也很能说明「现在参与 vLLM 确实有一定困难」。他们在 `config`、engine 的 initialization、`create_engine_config`、`EngineArgs` 里转了一圈，看到 `arguments` 里有 `--block-size` 这个参数，但平时启动根本不会去指定它。屏幕上这段 help 写得很清楚：

```text
--block-size
    Token block size for contiguous chunks of
    tokens. This is ignored on CUDA devices.
    On HPU devices, block size defaults to 128.
```

同时还能看到 `--enable-prefix-caching`，以及 `--prefix-caching-hash-algo`，可选 `builtin`（Python 内置 hash）或 `sha256`。`[1:04:20]`–`[1:08:40]`

![命令行里的 --block-size 和 prefix caching 相关参数](slides/01-08-20-code.webp)

*`[1:08:20]` `EngineArgs` / `arg_utils.py`（或 `config.py`，以标签页为准）里的参数定义。注意 help 写的是：这个值在 CUDA 设备上会被忽略；在 HPU 上默认是 128。默认的 16 当时还没有在这个文件里找到，结尾时一位观众在 `platforms` 里找到了，见第 20 节。*

他们在 v1 里直接搜 `16` 也很痛苦，因为量化等地方也有很多 16。月球大叔说：大家现在参与到这其中确实有一定的困难；慢慢找，实在不行可以打一个 **pdb 断点**，一行一行看它到底是在哪里突然冒出一个 16。这个问题先挂着，后面观众会给出答案。`[1:08:20]`–`[1:08:50]`

回到 store。一华说，block 相关的代码里有一个最核心的函数，叫 **`cache_full_blocks`**。你把 request 传进来，同时告诉它有多少个已经算好的 block，它会在内部更新状态：现在有这么些 block 已经被算好、并且已经存在我的 blocks 里，下一次要复用就可以用。函数大概会 enumerate 传进来的这些 block；如果某一个还没有被 cache，但现在是新被 compute 完的，就把它存进去。具体实现一华请大家自己去读，位置是最核心的。`[1:08:50]`–`[1:10:20]`

屏幕上的函数签名和文档字符串是：

```python
def cache_full_blocks(
    self,
    request: Request,
    blocks: list[KVCacheBlock],
    block_hashes: list[BlockHashType],
    num_cached_blocks: int,
    ...
    hash_fn: Callable,
) -> None:
    """Cache a list of full blocks for prefix caching.
    This function takes a list of blocks that now have their block
    hash ... and cache them.
    """
```

往下还能看到：它会逐个处理新的 full blocks，必要时计算当前 block 的 hash（`hash_block_tokens` / `hash_fn`），再更新 `cached_block_hash_to_block` 这一类映射。同一段附近还有 `get_cached_block`（按 hash 取回已经 cache 的 block）和 `get_new_blocks`（从 free pool 里分配；注释写着 **This does not check block cache in this function**）。`[1:09:00]`–`[1:10:20]`

![cache_full_blocks 的函数签名](slides/01-09-00-code.webp)

*`[1:09:00]` `block_pool.py` 里的 `get_cached_block` 和 `cache_full_blocks`。上面还能看到 `cached_block_hash_to_block` 以及 free block queue 相关字段。烧录字幕：「然后同时把这个算好的这些 blocks 也告诉他有多少个算好」。*

![cache_full_blocks 的循环：计算 hash 并写入 cache](slides/01-09-40-code.webp)

*`[1:09:40]` `cache_full_blocks` 函数体后半：为新的 full block 计算 hash，写入 cache；下面紧接着是 `get_new_blocks`。一华说具体大家可以自己去阅读，「位置是最核心的」。*

## 16. 分配失败就会 eviction：maybe_evict_cached_block 与 LRU

eviction 其实也在这个类里。一华印象中的函数名是 `maybe_...`，屏幕上找到的是 **`maybe_evict_cached_block`**。它在哪被调用？每次要在 vLLM 整个 system 里 **allocate 一些新的 block** 的时候（`get_new_blocks` 这一路），会先尝试分配；如果分配不出来，就要 evict。`[1:10:20]`–`[1:10:50]`

屏幕上分配路径附近有这样的逻辑（大意）：如果这个 block 是 cached 的，就 evict it，然后调用 `maybe_evict_cached_block`。一华看到 `If the block is cached, evict it` / `evicted from the cache` 时说，这和自己原先想的可能有一点点不一样，可能还需要再学习一下；但主要逻辑仍然是：**发现自己 allocate 不出来的时候，就会尝试 eviction，并按照一套 eviction 逻辑来选。** `[1:10:50]`–`[1:11:20]`

```python
def maybe_evict_cached_block(self, block: KVCacheBlock) -> bool:
    """If a block is evicted in cached_block_hash_to_block, we reset its hash
    metadata and evict it from the cache.
    ...
    Returns:
        True if the block is evicted, False otherwise.
    """
```

![maybe_evict_cached_block 以及分配时的 evict](slides/01-10-50-code.webp)

*`[1:10-50]` 上面是分配循环里 `if the block is cached, evict it`，下面就是 `maybe_evict_cached_block`：如果这个 block 还在 `cached_block_hash_to_block` 里，就重置它的 hash metadata，并从 cache 里删掉。再往下还能看到 `touch`，用来更新 block 的引用计数，和 LRU 的「被碰到」有关。*

一华还记得，去年年底来看这块代码的时候，它是用一个 **doubly linked list（双向链表）** 去实现 LRU，这样就可以在 **常数时间复杂度** 下做 add 和 evict，同时还有把某个节点从中间摘掉的能力。他觉得这个类很值得好好读，完全可以拿来当一道算法题——LeetCode 里好像就有这题。`[1:11:20]`–`[1:12:00]`

这个类在 `kv_cache_utils.py` 里，名字叫 **`FreeKVCacheBlockQueue`**。文档字符串写得很完整，值得对着屏幕读一遍：

- 它把一串 `KVCacheBlock` 组织成 **free blocks 的双向链表**。
- 之所以不用 Python 内置的 deque，是为了支持在队列中间 **O(1)** 删除一个 block。
- 为了接近 C++ 里 deque 的性能，操作链表时 **不新分配 Python 对象**，而是直接改这些 block 上的 `prev_free_block` / `next_free_block` 指针。
- 队列一开始按 block ID 排；一个 block 被分配再释放之后，会按 eviction 顺序 append 回去：
  1. **最久没用过的 block 在队头（LRU）**；
  2. 如果两个 block 的最后访问时间相同（被同一条 block chain 一起 allocate），**hash tokens 更多的那个（一条 chain 的尾巴）在队头**。
- 为了维持这个顺序，释放某一个 request 的 blocks 时，会把它们的顺序倒过来。这个「倒序」操作在这个类外面做。

`[1:11:20]`–`[1:14:40]`

![FreeKVCacheBlockQueue：用双向链表实现 LRU](slides/01-14-20-code.webp)

*`[1:14:20]` `FreeKVCacheBlockQueue` 的类文档和 `__init__` / `popleft`。这就是一华说「完全可以拿来做一道算法题」的那段代码。注意文档里明确写了 LRU：least recently used 在队头。*

一华对这块印象很深，因为去年年底他要做 vLLM 里面跟 cache 相关的一些事，意识到当时某个实现非常慢——每次一个 block 要走一遍，是 O(N) 的。后来 3 号有人在 V0 里把那个问题修了，他本来想修但手慢了；再去看 V1，发现 V1 里也比较靠谱地写了。他的感触是：尤其是那些常年沉浸在这一块的人，看到这种慢，真的会一下子冲上去修。`[1:12:00]`–`[1:13:20]`

## 17. 小结：vLLM 里的 prefix cache 并不神秘

一华做了个总结：**vLLM 里的 prefix cache 其实没有什么很神秘的。**

- **Retrieve / 判断有没有命中时：** 先把 request 切成一小块，每一小块算一个 prefix hash，再到 block 结构里去查询。
- **Store 时：** 每次把算好的这些 KV 和 block，都告诉这个 block 管理器，存进去。
- 除此之外，它其实很像一个 Redis，或者说一个 object store，interface 都很类似。

月球大叔补充：这个直播之前一直强调「仙人指路」——一华和坤泰整体上对代码比较懂，但肯定有自己最懂的那一块、和只是大概看过的那一块。他们想通过这种方式，让大家大概知道这些东西在哪，再知道第一性原理是什么。课后如果把这一块代码丢给 Cursor，可以讲得非常细；课堂上不会一行一行、一个 class 一个 class 地讲，那样太枯燥，没人听。`[1:13:20]`–`[1:14:10]`

然后课程重新进入答疑，说大约再打 15 分钟就结束。

## 18. 知识问答（下）：跨模型复用 KV、Dynamo 的侵入式改动、PD 的小 PR

**问：vLLM 在不同节点能不能用不同参数规模的模型？能用的话，是不是就不能复用 KV cache 了？**

可以。你有不同的 instance，当然可以用不同参数的模型。至于能不能复用 KV：理论上一般是不能的，但也不绝对。一华提到他们组有一篇论文，可以在 **同类型、但不同参数规模** 的 model 上做 KV sharing（具体篇名口播被转写成「speak」一类发音，屏幕上没有写出，**这里不编造**）。现在做的是：模型上有不同的参数，或有不同的 adapter，仍然可能 reuse。但如果两边差得非常远，比如一边跑的是 Llama 8B，一边跑的是 Qwen 32B（口播是「拉拉芭比 / 千万 QW 32」，按常见搭配理解，不以口误写死具体尺寸），那就很难。如果只是同一个 Llama 家族的不同 version，则其实是可以讨论的。`[1:14:20]`–`[1:16:10]`

本质区别主要有两个因素：

1. **形状可能不一样。** 这是最大的问题。比如一边是 8 个头、一边是 16 个头，或 hidden dimension 一个是 1024、另一个不一样，那就很难做。
2. 即使形状一样，**模型参数不一样**，同一个 prompt 算出来的 KV 也会不一样。这时可能需要一些算法，把某一个模型的 KV transform 到另一个模型也能看懂。一华相信一定会有、或已经有这类论文——有点像 attention 里会共用一些结构，所以同家族会更像；不同模型之间的 gap 可能会更大。`[1:16:10]`–`[1:17:00]`

**又有人问 retrieve 时，一个大型集群应该不止一个地方有存储，应该是个列表吧？**

一华说，这还是刚才 Redis 那件事。他刚写的其实是 **伪代码**，让大家便于理解，细节上会有很多问题。vLLM 并不是真的用 Redis，但它提供了一个类似的 interface：你给我一个 key，我返还给你一个 block。`[1:17:00]`–`[1:17:40]`

**问：怎么看和 Dynamo 的结合？有人说 Dynamo 改了很多 vLLM 的代码。**

一华认为这是个 good point。Dynamo 他们做了非常 **侵入性的改动**：从 engine 到 scheduler，到 worker，到 model runner，全都改了。这种改动当然有好处，performance 上他们可能可以做一些优化；**坏处是这个东西没有办法维护**。他的感觉是，那样的改动 **不太可能进到 vLLM 上游**。`[1:17:40]`–`[1:18:40]`

关于 **PD 分离**，一华说这周一直在和一位合作者一起做（口播里的英文名像 Bert / 类似发音，屏幕上 GitHub PR 的作者是 **ApostaC**，以屏幕为准），包括和嘉怡一起，在 v1 里做了一个新的、用来做 disaggregation 的 interface。这个东西对 vLLM 的改动更小：其实只在 scheduler 和 attention 里动了几行代码，**每个文件可能小于十行**，改动的地方非常少，就去实现了 PD。`[1:18:20]`–`[1:19:20]`

他的观点是：为了 performance，大家完全可以有自己的内部实现，哪怕重写一个 more performant 的版本，都无可厚非。但如果是一个开源项目，**可维护性是非常重要的一件事情**。社区里大家都参与，肯定希望这些代码更好上手、更好读懂、更好改。想给 vLLM 提 PR 的时候，改的文件很少、改得很优美，大家就会更愿意接受。开源社区特别难以接受那种一下子改十几个、二十一个文件的大 PR，尤其是一个大的、好的开源项目。**能够把自己的 PR 分成若干个小 PR 提交，是一种能力，是一种超强的沟通能力和代码能力**，可以作为目标来训练自己。Kaz  intern 时有过类似的「死命令」：不要看、或不要提交超过 5 个、10 个文件的 PR（口播里两个人记得的数字略有出入）。这和软件工程里的 **单一职责** 是一个道理：PR 的 scope 要小。新加文件其实可以，比如新加一个模型、加一个 Qwen 相关的实现，相对随意；但如果你要改已有的、像 PD 分离、像 prefix cache 这种核心代码，牵扯的人和要 review 的模块就太多了。`[1:19:20]`–`[1:21:00]`

## 19. 找工作与开源问答（下）

**问：不是 AI/ML 方向的人，怎么理解具体企业里的实操？**

月球大叔提到自己之前出过一个视频。如果你偏文科、或不是做 AI/ML 的，可以去看现在硅谷每天冒出来的、特定行业里估值很高、产品力也很强的那些公司：marketing、律师、金融等等。他们的创始团队，往往是某一个行业里深耕多年的大牛，再搭配一个从明星 AI 公司出来、有很深 AI 积累的人。行业负责人知道做一个 marketing，或做某一类诉讼，应该怎样按 1-2-3-4-5-6 走完一套流程化的 SOP；懂 AI 的人又知道该怎么用目前的大模型，把这套 SOP 变得更简单，去辅助相关的人。这其实是最好的学习平台，你可以学两件事：

1. 作为一个新人，通过用这样的产品，大概知道一个很厉害的人做这件事的 SOP 是怎样的——标准化之后，走完 1-2-3-4，事情就解决了。
2. 看 AI 到底如何帮助你很轻松地走完整个流程，效率提高了多少，生活幸福指数提高了多少。

以前没有这些产品，你得在一个行业里深耕很多年、跟着老师傅学；现在相当于老师傅把十几年的经验放进一个产品里，你就学、你就看。各种「Agent + 某某行业」的产品，有些已经很强。`[1:21:00]`–`[1:23:40]`

**问：Kaz 怎么平衡开源贡献的时间和精力？当年又是期末考试，又要参加项目，怎么还能参与到开源里？**

Kaz 觉得这是一个很难的问题。第一，让你的整个职业发展和你做的开源项目比较 **align**，这样开源就不会和职业有很大的冲突。第二，你要从开源里面获得足够多的 feedback，像工作一样，有反馈才有很强的 motivation。每个人除了上班、读书，其实剩下时间还是很多的；如果能从这边收获到成就感，就会比较孜孜不倦。总的来说，要培养一个长期 contribution 的习惯，以及 **尽早建立一个正反馈**——没有反馈，很难把任何事情做下去。`[1:23:40]`–`[1:25:10]`

月球大叔说得更直白：怎么平衡？有时是没法平衡的。硅谷最近的风气，连大 CEO 都出来说 work-life balance 还有吗？开源和工作有经历上的平衡吗？没有，就看你更看重什么，要不要豁出去把开源做好。开源做得好的人，在 CS 这个领域里，有职业生涯不顺的吗？应该是没有。Kaz 也感谢当时开源社区里那些 mentor / contributor 给的情绪价值——哪怕当时的代码现在回去看写得很一般，那些人还是会说终于等到你的 PR 了，thank you so much。欧美社区很会夸人，一句 great progress、this is great，情绪价值比上课的老师、比公司老板给得更多，让人很愿意做。给现场的一个启发是：接下来这些社区里，他们至少得有这个认知，要当「夸夸群群主」，让大家快乐。大家都没有拿钱，说是为爱发电；但最近大家也知道 vLLM 社区里的人去一些公司能拿到多大的包——**这个世界所有的馈赠和为爱发电，其实都已经标好了价格。** `[1:25:10]`–`[1:27:20]`

一华完全同意，但补了一句：最早想参与开源，可能有很多 personal interest、有利益的成分；最终深入以后，会发现项目很有意思，可以沉浸其中，收获更多快乐、认识更清楚自己。月球大叔也说：就算你是以功利的方式来做，就想拿大包、就想找工作，但你认认真真把这件事做了，你就是很棒的，超级棒。**不要太在乎你的 motivation 是什么，你只要做了就是牛的。** 但你要能坚持下来。如果你只是「过来开了个，在简历上点过」，那样其实会 **overclaim**。但凡想招 vLLM 相关人的那些 leader，看到这种简历，印象分会归零——他们百分之百会去 GitHub 上搜你的 commit。找这种大模型的好工作时，要默认你的老板、你的老板的老板都很强，都能在面试之前，通过你过去的 paper 和开源，大概挖掘出你的真实水平。不要觉得忽悠一下就可以。`[1:27:20]`–`[1:29:20]`

**问：提 PR 好像太多了，没人看得到，有办法知道应该 assign 给谁吗？**

月球大叔说，可以把 PR 后台发给他；如果真的是很有价值、很棒的 PR，让一华帮忙看一下。另外，vLLM 的某个 channel 里有一个专门的 group：你写完 PR 可以在里面喊人帮你 review（具体名字他有点忘了，像是 PR review 一类的 group）。`[1:29:20]`–`[1:30:00]`

有做纯存储的同学出去面试，会被包装成 LLM infra。月球大叔说他说过了：现在人均都得包装成 LLM infra 在找工作，因为只有这是增量市场，其他都是存量。不要引战，这就是一华在做的事，大家习惯就好。至于「为啥不用 X 工具」这类个人习惯问题，各有各好。`[1:29:50]`–`[1:30:20]`


## 20. 收尾问答：block_size、多级存储、覆盖还是换出、PD PR 与默认值 16

**问：把 block_size 放到 config 里，是为了让用户改，还是让 vLLM 自己改？**

一华的感觉是：这是一个可变参数，在某些情况下需要变。比如用 **TPU**，可能需要一个不同的 block size，那它就大概率会变成一个 configuration。说到用 TPU，最近的 **Google Cloud Next** 大会也重点提及了 vLLM 和 TPU 的合作，这个项目的曝光度已经很大。`[1:30:20]`–`[1:31:10]`

有人说 **v1 的 prefix cache 好像是张晨大神写的**。一华知道张晨，也是大佬，贡献非常多；同时还有另外一块，他在里面做了非常多，包括刚才那个「算法题」那块代码，以及 **多级存储** 相关的事（口播里还有一个缩写，听起来像分层存储 / hierarchical memory，屏幕没有打出，不写死）。`[1:31:00]`–`[1:31:40]`

一华接着解释 scope：vLLM 这个东西的范围其实是 **单机（single node）**，它管 GPU memory、管 model；再往下，比如多机，或再往下的 CPU memory、SSD 这种存储，它本身是不管的。所以他们很快会有 **v1 和 LMCache 的 integration**，用了之后就会提供一些 interface，让大家去管各种不同层级的 cache。`[1:31:30]`–`[1:32:20]`

**问：一华现在有不同的 memory，要做高密度的 cache 管理，是不是要写算子？**

是的，他们其实写了一些，之前写过从 GPU offload 到 CPU 的一些东西，当然比较基础，没有太多优化。有人觉得这个思路有点像 FlashAttention。一华说有那么一点点像：如果你用很朴素的 memcpy 这种基础手段，会很慢——因为 vLLM 里每一个 page / block 非常小，你如果想 copy 一份很大的 KV cache，却做很多次很小的 copy，性能会非常差。`[1:32:10]`–`[1:32:50]`

**问：evict 的时候是直接覆盖，还是交换到外部存储？**

vLLM 现在其实是 **直接覆盖**。当然它还有另外一个模式，叫 **preemption**，和传统 eviction 不太一样：它是把一个 **正在运行中的 request** 的 KV，先临时去掉、放到 CPU 上；等现在这块 GPU memory 再空下来，再把放在 CPU memory 上的那份拿回来。这是 preemption。而 eviction 是说：某一个 block 现在没有正在被用，已经有一段时间没用了，就直接把它覆盖。两者有关，但本质不是一回事。`[1:32:50]`–`[1:34:20]` 后半段在结尾还会再问一次，见下。

**问：哈希查找、存的块信息会有性能问题吗？可以让复杂度降低到 O(1) 吗？**

一华说这确实是个很深的问题。如果存储不是特别大，做这种 hash lookup，一次 lookup 并不需要很高的时间；**in-memory 的 hash 肯定是 O(1) 的**，虽然这个常数可能比较大，但仍然是常数级别。`[1:34:00]`–`[1:34:40]`

**问：vLLM 和 SGLang 之间最强的特点可以简要总结一下吗？**

现场选择 **跳过、不要引战**。一华觉得本质上没有太大的区别，大家都在为 AI 贡献自己的力量。`[1:34:20]`–`[1:34:50]`

**问：记得 0.8.3 不是已经支持 PD 了吗？为什么最近又在支持 PD？**

一华说自己怎么不知道 0.8.3 已经支持 PD 了。他们打开正在做的那个 PR：标题是 **`[PD][V1] KV Connector API V1 #15980`**，作者是 **ApostaC**，一华说主要是自己和对方在 work on，里面已经有非常多讨论（口播说已经有 119 条；屏幕上还能看到 Changes approved、All checks have passed，以及 “wants to merge 81 comm…” 这类 GitHub 状态，具体数字以屏幕为准）。估计这个 PR 很快可以 merge；merge 完了以后就有这套 PD 的能力。他把这个 PR 发到了群里，请大家好好看一下。`[1:34:50]`–`[1:36:10]`

![GitHub PR #15980：PD V1 KV Connector API](slides/01-35-20-pr.webp)

*`[1:35:20]` 现场打开的 GitHub PR：`github.com/vllm-project/vllm/pull/15980`，标题 `[PD][V1] KV Connector API V1`，作者 ApostaC。屏幕上显示 Changes approved、All checks have passed、No conflicts with base branch。烧录字幕把 PR 认成了 TR，把 merge 认成了 emerge，以屏幕为准。浏览器标签里还能看到 “PD Disaggregation discussion”。菜单栏时间已经到 Fri Apr 11 9:04 PM。*

有人回忆上班第一次提交提了 20 个文件，把人气死了。现场也说，上班第一天提交 20 个文件，确实很容易被气死，和前面「小 PR」的建议是对上的。`[1:36:00]`–`[1:36:20]`

**问：用到的 KV index 也是分布式的吗？海量场景他们好像是用 etcd？海量的 block 信息都存在单节点的树里吗？**

一华对「他们用 etcd」这件事不是那么服气，之前听说它是个比较单点的东西（口播像是 single 一类描述），集群变大以后会有性能问题，不知道是不是真的，但听说过这种故事。至于海量的 block 信息：其实也没有那么海量。vLLM 一个单节点、一张 GPU，也就 80GB，比如你 H100 80G memory，其实也只能存得下 **万到 10 万这个量级的 blocks**。在这种量级下，做 lookup 还是可以比较高效的。`[1:36:10]`–`[1:37:10]`

**有观众在弹幕里找到了：默认 block_size 在 vLLM 的 `platforms` 某个 `.py` 里。**

他们打开 `vllm/platforms/cuda.py`（标签页是 `cuda.py`），果然看到：

```python
if cache_config.block_size is None:
    cache_config.block_size = 16
```

后面还有注释：如果 `VLLM_ATTENTION_BACKEND` 是 **FLASHMLA**，会把 KV cache block size **强制设成 64**。一华猜测，它为什么不直接写死 16，是因为 initialization 时需要在不同的地方处理：先读到一个全局 / 默认值，真正去起这些 engine 的时候，还要再根据当前硬件平台进行调整。这下和刚才 `--block-size` 的 help（CUDA 上忽略用户指定、HPU 默认 128）也对上了。现场感叹「观众水平太高，真的又上课了」，这是一个互相学习的过程。`[1:37:00]`–`[1:38:10]`

![cuda.py 里默认 block_size = 16，FlashMLA 会改成 64](slides/01-37-10-code.webp)

*`[1:37:10]` `vllm/platforms/cuda.py` 里，`cache_config.block_size is None` 时被设成 **16**。下面的注释提到 FlashMLA 会把 block size 强制改为 64。这就是前面找了很久的那个默认值。*

**最后又问：这个默认值和 eviction 有关吗？**

一华说：它和 eviction 有关，也和 preemption 有关——还是刚刚说的那种区别：preemption 是把当前正在运行的 request 先挪走，eviction 是把不在运行、不再被需要的那些覆盖掉。两者有关，但本质没有关系。之后他知道的一件事，是做 vLLM 内原生的 CPU offload，那个可能有关；之前里面有个 CPU 相关的 PR，后来要转到 v1。当时他们用的就是一个 **swap space** 作为参数，去控制 CPU 上的 memory 大小。但就目前这个默认 16 而言，和 eviction **没有直接关系**。`[1:38:00]`–`[1:38:36]`

课程在这里结束。

---

## 21. 工程经验

把这期里散落的实践建议、坑、职业和开源建议集中记在这里。现场问答比较多，这一节按「怎么学 / 怎么做系统 / 怎么做开源 / 怎么找工作」收拢，不增加课堂上没说过的内容。

- **先抛开 vLLM，用第一性原理把 prefix cache 想清楚，再去看源码。** 官方文档里的 prefix caching、PD 分离、LoRA 这些 section 只是路标。先假设没有框架，自己写一个 class 会怎么完成，再对照 vLLM 的实现，是这期反复强调的学习方式。不要一上来就学框架、补一堆名校课程；那些课固然重要，但已经 dated，最直接的是参与一个还在高速成长、早期核心还没被重构淹没的项目。
- **Prefix cache 的本质不是精确的 KV 查找，而是最长前缀匹配。** 普通 Redis / object store 是一个 key 对应一个 value；大模型里 `ABCDE` 和 `ABCDF` 应该共享前四个 token 的 KV。这是和传统存储最大的不同，也是后面 eviction 必须从尾巴往前扔的原因。
- **工程上不必一上来就上 Trie。** Trie 很典型，也好看，但越复杂越难维护、越容易出错。实践里更常见的是：先把 tokens **分块（chunk）**，再用 **链式 prefix hash**——当前块的 key = hash(到目前为止的前缀哈希 + 当前块内容)，算完就更新前缀哈希。这样既保留了「后面的块依赖于前面的前缀」，又可以接到任意 KV 存储上。
- **Redis 在课堂上只是教学用的接口，vLLM 并不是真的把 KV 存进 Redis。** 你看到的 `redis.put` / `redis.get`、一旦 get 不到就 break，是为了让 retrieve 的最长前缀语义一眼能看懂。vLLM 提供的是类似的 interface：给你一个 key，还给你一个 block。大型集群里存储也不止一个地方，细节会比伪代码多很多，不要把板书当成生产架构图。
- **chunk / object 大小是 hit rate 和存取开销之间的 trade-off，没有万能值。** engine 内部跟自己的分页走：vLLM 用 16，SGLang 可以更细、甚至到 1，算法本质一样。一旦把 KV 从 engine 挪到 CPU 或 disk，object 太小会让每次 transaction 的 overhead 变大，太粗又会在尾巴上 match 不准。要同时看传输开销和上层业务的命中形态，这是要调的参，不是背一个魔法数字。
- **LLM KV cache 的 eviction 有一条特殊约束：必须尽量从每个 request 的尾部开始扔。** 丢掉前缀块，后面的块即使还在也接不上。LRU / LFU 这些传统算法都可以用，但选牺牲品时不能只看时间。vLLM 里这条路径发生在分配失败时：`get_new_blocks` 分配不出，就会 `maybe_evict_cached_block`，并用 `FreeKVCacheBlockQueue` 这条双向链表做 O(1) 的 LRU。一华提醒：屏幕上「如果 block 已在 cache 里就 evict」的细节，和他最初的心智模型有一点点不一样，需要再读；不要只听口头总结。
- **预emption 和 eviction 不要混为一谈。** 现在的 evict 是直接覆盖已经没用一段时间的 block；preemption 是把一个 **正在跑的 request** 临时换到 CPU，等 GPU 空了再换回来。vLLM 目前管的是单机上的 GPU memory 和模型；CPU、SSD、多机上的多级存储，不是它当前的 scope，而是 LMCache 一类系统会补上的 interface。从 GPU offload 到 CPU 如果用很多次很小的 copy，会很慢，因为 vLLM 的 page 非常小，这里确实需要写算子，不能指望朴素 memcpy。
- **量化后的 KV 仍然可能复用，但要做格式对齐。** 同一个模型的前提下，可以存量化后的 KV，用的时候再 dequantize 成 BF16 等目标格式；做了 scale，或用更精妙的方法把误差摊开，都要把数据变回这个模型计算所要的格式。不同模型、不同形状（头数、hidden size 不同）则很难直接复用；同家族、不同参数或不同 adapter，有研究在做 KV sharing，但不是默认能力。
- **语义相近不是 prefix cache 默认要做的事。** 精确前缀匹配是这期的主线；如果两个 prompt 只是 embedding 接近，那是 semantic cache：先检索，相近就直接返回旧结果，不再过 LLM。存储领域用存储换计算的文章已经很多，他们组后面也会专门讲 CacheBlend 以及它在 LMCache 里的实现。
- **默认 block_size=16 不在你第一眼会搜的那个配置文件里。** `--block-size` 的 help 写着 CUDA 上忽略用户指定，HPU 默认 128；真正给 CUDA 填 16 的地方在 `vllm/platforms/cuda.py`，而且 FlashMLA 还会强制改成 64。现场找了很久才被观众找到。这本身就是一个工程经验：配置会在 initialization 时按硬件平台再调一次；搜数字 `16` 会撞上量化等很多无关命中，必要时直接打 pdb，看它从哪冒出来。
- **想给 vLLM 做 contribution，改动要小，可维护性比极致性能更先被社区接受。** Dynamo 那种从 engine、scheduler、worker 到 model runner 全改的侵入式做法，可能有 performance 好处，但很难维护，也不太可能进上游。一华他们做 PD 的原则是每个文件可能少于十行。能把一个大 PR 拆成若干小 PR，是沟通能力和代码能力；新加一个模型文件相对宽松，改 prefix cache、PD 这种核心路径会牵扯很多人。上班第一天交 20 个文件的 PR，很容易把人气死。
- **学项目要趁早，挑还在长、核心还没被绕晕的时候进。** 现场的推荐是 **vLLM + LMCache**。越早进来乘数越大；现在的 vLLM 已经有 V0 / V1 两套，代码比一年前难看懂得多，所以「仙人指路」才受欢迎。good first issue 常常不是因为核心的人不会做，而是留着让人进门。深入参与则要和 core 沟通 roadmap，而不是只修文档 typo。
- **开源是双向奔赴，不是约核心贡献者聊天。** 核心的人有全职工作，用业余时间手把手带人，对双方都不公平。Show me your PR：每周提，哪怕只是 typo、文档、小 bug，坚持一段时间；约时间聊天几乎不可能，但连续几个 PR 一定会有人看。从很白开始做，做着做着，等到你觉得可以去问更深的问题，往往已经不太需要问了。文档 quickstart 反而适合「没有那么精深」的第三方来写，太熟悉的人写出来别人看不懂。
- **正反馈、情绪价值和「夸夸」很重要，但简历不要 overclaim。** 开源要和职业发展 align，尽早建立反馈，才有长期动力。社区愿意夸一个还不完美的 PR，会让人愿意继续为爱发电；但为爱发电并不意味着没有回报。动机可以功利，只要认真做了就是好的；如果只是在简历上「点过」vLLM，招这类人的 leader 会去翻你的 commit，印象分会归零。默认面试你的人很强，能在面试前从 paper 和 GitHub 里把你看清楚。
- **找工作先选路线，再找内推，并提前参加目标组的开源。** 应用层 / agent / MCP 在大厂里更像存量改造；modeling 和训练组要求高、竞争激烈；AI infra（数据、GPU 集群、inference）是现场觉得比较缺、也是增量的方向。好岗位不太流通，内推很关键。高年级 PhD 再灌水用处不大。去真正在做 0 到 1 的 AI 小公司（而不是重复造轮子）攒下来的 infra 经验，在大公司那边是被看重的；但要分清对方要的是全面的 0 到 1，还是一个已经成熟系统里特别 focus 的人。非 AI/ML 背景的人，可以通过「行业 SOP + AI」这类产品理解企业实操，同时学业务流程和 AI 如何把流程走顺。
- **MoE、并行策略、跨框架细节，不要指望一句话答案。** 支持 MoE 和 DP / EP 关系很大，面试被问到 TP / DP / PP / EP，去看坤泰老师前面的课。FatMoE、OpenMoE 是现场推荐深入的项目。vLLM 和 SGLang 的对比，这期明确选择不引战、不总结「谁更强」。

---

## 22. 重点回顾

- **问题：** 多次请求经常共享同一段前缀。普通 KV 存储是精确匹配，不够用；需要 **prefix-based matching（最长前缀匹配）**。
- **第一性接口：** `llm.inference(input_tokens, previous_kv_cache) -> output_tokens, new_kv_cache`。Cache 系统则可以收成 `KVCacheStore.store(tokens, kv)` 和 `retrieve(tokens)`。
- **课堂上的标准例子：** 先存 `ABCDE → [KV1…KV5]`，再取 `ABCDF`，应该返回 `[KV1…KV4]`。
- **工程做法：** 不必一上来就上 Trie。把 tokens 切成 chunk（如 `AB / CD / EF`），用链式 `chunk_hash = hash(prefix_hash + chunk)` 得到 list of prefix hashes，再对 Redis 一类存储做 put / get；get 不到就 break，前面的就是命中的最长前缀。**LMCache 就是基于这个 high-level idea。** vLLM 并不是真的用 Redis，但 interface 类似。
- **Eviction 的特殊约束：** 存储有限时，LRU / LFU 都能用，但丢掉前缀块会让后面的块作废，所以要 **从每个 request 的尾巴往前扔**。vLLM 在分配不出新 block 时走 `maybe_evict_cached_block`，底层是 `FreeKVCacheBlockQueue` 这条 O(1) 的双向链表 LRU。Preemption 则是把正在跑的 request 临时换到 CPU，和覆盖无用块不是一回事。
- **vLLM v1 入口：** `scheduler` 调用 `kv_cache_manager.get_computed_blocks`；内部先 `hash_request_tokens`（默认 16 个 token 一块），再 `specialized_manager.find_longest_cache_hit`。store 的核心是 `cache_full_blocks`。不同 attention（尤其是 sliding window）找 prefix 的方法不同，所以有 `SpecializedManager` 这个抽象。默认 `block_size=16` 写在 `vllm/platforms/cuda.py`，HPU 默认 128，FlashMLA 会强制改成 64。
- **粒度与外形：** engine 内跟分页走；往 CPU / disk 卸载时，object 大小要在命中率和传输开销之间调。量化 KV 可以复用，但要反量化 / 对齐格式。形状不同的模型很难直接共享 KV；语义相近则是另一条 semantic cache 的路。
- **开源与部署的取舍：** 可维护性很重要，小而美的 PR 比侵入式大改更容易进上游。PD 分离当时正在走 `[PD][V1] KV Connector API V1 #15980` 这条改动很小的路径。vLLM 管单机 GPU；多级存储、CPU / SSD 是 LMCache integration 要补的范围。
- **怎么学、怎么进社区：** 先想清楚再看代码；尽早参加 vLLM + LMCache；用 PR 而不是用约聊天来参与；接受双向奔赴和正反馈；简历如实，经得起别人翻 commit。

