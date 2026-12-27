# 第 23 期：InferRSI × vLLM-Omni，用 Agent App 加速模型接入与性能优化

> 目标：不看视频、只看这份笔记，也能学会这一讲里讲到的全部内容。重点已用 **加粗** 标出。

## 视频信息

| 项目 | 内容 |
| --- | --- |
| 标题 | **vLLM小课堂(二十三) : InferRSI × vLLM-Omni 用 Agent App 加速模型接入与性能优化** |
| 课件 | 官方目录未提供 Drive PPT。本笔记按直播录屏逐页截图整理，插图为视频帧 `slides/23_HH-MM-SS.jpg`。 |
| 账号 | [vllm_project](https://space.bilibili.com/189708420) |
| 时长 | **1 小时 24 分 31 秒**（5071 秒） |
| 上传日期 | **2026 年 11 月 21 日**（Asia/Shanghai） |
| 链接 | https://www.bilibili.com/video/BV1Mwy8z8Ese |
| 相关 | 仓库 [github.com/InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)（录屏里打开的地址）。课件落款 InferMatrix Team · 2026-11-21 · Apache-2.0 · Developer Preview。训练侧对照论文写的是 InfraRSI（arXiv 2611.11558），与本期的 **InferRSI** 不是同一套东西。 |

## 字幕与课堂情况

- 目录里没有简介、章节或官方课件链接。本笔记对照录屏关键帧与 **SenseVoice 转写**（`raw/transcripts/23_BV1Mwy8z8Ese.json` / `.srt` / `.txt`，落盘约 2026-12-02 21:30 CST）整理。屏幕上能看清的内容仍以截图页为准；口播展开和现场问答按转写补入，不编造没听清的细节。
- 主讲 **董佳文**（主持结束时称「信闻老师」，按屏幕署名作董佳文），主持 **汪志鹏**。开场请大家扫项目和微信群二维码参与开发。
- 屏幕左下角显示 **董佳文 is sharing**，画中画里能看到分享人姓名 **董佳文**，主持人是 **汪志鹏**。
- 课件页脚统一为 InferRSI × vLLM-Omni · InferMatrix Team · 2026-11-21，右下角有页码。

## 这一讲先要认识的术语

- **RSI（Recursive Self-Improvement，递归自我改进）**：系统提出修改、评估、决定保留或丢弃、再记录下来，然后进入下一轮。课件强调它已经从「先证明再改」走到「用测量接受改动」。
- **InferRSI**：InferMatrix 做的 **Agent App**（开发者预览，Apache-2.0）。它 **不训练模型，也不另做一套新 agent**，而是插到你已经在用的编码 agent 上，负责评估和记录。三个模块是 **Knowledge / Harness / Benchmark**。
- **Knowledge**：该带哪些经验、以什么形式带上；经验必须带着适用条件，否则只是传闻。
- **Harness**：怎么搜索候选、怎么评判；评估本身常常是运行时瓶颈。
- **Benchmark**：怎么知道「改进器真的改进了」，要用共享任务和成对对比，避免过拟合自己的评测。
- **外环 / 内环**：外环改进引擎，内环改进优化器自己。

---

## 第 1 章 封面：Day-0 接入，追 SOTA 性能

![封面](../slides/23_00-00-00.webp)

*视频约 `[0:00:00]` 起。这页一直放到约 `[0:01:00]`。*

标题页写的是 **InferMatrix × vLLM-Omni**，产品名 **INFERRSI / InferRSI**，英文副标题 *An agent app for faster model onboarding and optimization*。左边三块图标就是后面会反复出现的 **KNOWLEDGE / HARNESS / BENCHMARK**。口号是 **Day-0 onboarding · chasing SOTA performance**。右边是 InferRSI、vLLM-Omni 和微信群的二维码，以及 *We Want You !*。页脚：InferMatrix Team · 2026-11-21 · Apache-2.0 · Developer Preview。

---

## 第 2 章 背景：RSI 从「证明」走到「测量」

![RSI 从证明走向测量](../slides/23_00-01-15.webp)

*视频约 `[0:01:15]`，课件第 2 页。这页讲到约 `[0:04:15]`。*

左表按年代列出「改的是什么、怎样才算被接受」：

| 年份 | 工作 | 改动如何被接受 |
| --- | --- | --- |
| 1965 | I. J. Good | 「智力爆炸」还只是一个想法 |
| 2003 | Gödel Machine | 只有在证明改写有帮助之后，才改写自己 |
| 2022–24 | STaR、LMSI、Self-Rewarding | 改的是权重，用自己生成的数据再训练 |
| 2023 | OPRO、Promptbreeder、STOP、Voyager | 改的是提示词、改进器自己的代码、技能库 |
| 2024–25 | ADAS、Gödel Agent、SICA、DGM | 改的是 agent 代码，用编码基准来验收 |
| 2025–26 | AlphaEvolve、SkillOpt、RRSI、AIDE³、Harness² | 改的是算法、技能、harness；在留出任务上被接受 |

右侧从内向外列出六类可编辑物：

1. **Weights**（权重）：MiMo-V2.6、Terminal-RSI，以及通过 on-policy distillation 做的 RSI。
2. **Prompts and specifications**：OPRO、Promptbreeder、SpecForge。
3. **Skills and memory**：Voyager、SkillOpt、SkillApt。
4. **Harness around the model: flow, tools, context**：RRSI、SoL-Pi、Harness³、HarnessPro。
5. **The agent program's own source code**：SICA、DGM、AIDE²。
6. **Data and training setup**：RSIGym。

底栏总结：**From proofs to measurements. From weights outward to editable artifacts.** 也就是：接受标准从证明变成测量，修改对象从权重向外扩到各种可编辑产物。

---

## 第 3 章 同一个循环，三块还没谈拢的部分

![同一个循环与三块未定部分](../slides/23_00-04-30.webp)

*视频约 `[0:04:30]`，课件第 3 页。这页停留很久，大约讲到 `[0:22:30]`。主持人汪志鹏和分享人董佳文会轮流出现在画中画里。*

左边是大家共用的循环：**Propose a change → Evaluate → Keep or discard → Record**，再回到提出改动。课件标了三篇 arXiv 作为参考文献，画面上印的是 **2507.21046、2507.21046、2508.07407**（前两个编号相同，可能是笔误或两篇被写成了同一号；这里按屏幕记录，不擅自改）。左下角写：**还没有公认的范式**——各家方案在「谁来评判、留下什么、改什么」上并不一致。

右边把推理优化里仍未谈拢的三部分写具体，并指向后面的页码：

**KNOWLEDGE（p. 8–9）——该带什么、以什么形式带。**

- **Component Routing**：经验的粒度决定该进上下文还是该进权重。
- **SkillApt**：一条相关技能，并不总是值得加载。

**HARNESS（p. 10–11）——怎么搜、怎么判。**

- **SIFT**：评估候选是主要的运行时瓶颈。
- **AIDE²**：在一次 8 天的运行里，reward hacking 从 55% 降到 32%。
- **HarnessPro**：每项任务成本 **-26.1%**，分数 **+2.0 pts**；课件补了一句：**gains usually cost more**（增益通常更贵）。

**BENCHMARK（p. 12–13）——怎么知道改进器真的改进了。**

- **RRSI**：在 evolved split 上 **+6.0 pts**，在五个未见集合上 **+4.3**。
- **Robotics RSI**：123 轮都还过测试，但目标任务始终没有成功。
- **Φ-Bench**：85 个真实基础设施任务；8 个模型里最好的只到 **36.53%**。
- **RSIBench-Infra**：20 个生产级任务，覆盖 GPU 和昇腾；**66.2%** 的结果超过 **1.10×**。

这页的数字都带着各自的工作名和设定，**不能互相加减或排行**。

---

## 第 4 章 总览：三个模块，三个还开着的方向

![三个模块与三个开放方向](../slides/23_00-22-45.webp)

*视频约 `[0:22:45]`，课件第 4 页。*

底下一句话把分工说死了：**Knowledge 告诉你先从哪试；Harness 决定留下什么；Benchmark 检查是什么因素造成了结果。**

### Knowledge：高效地构造知识

要回答的是 **Transfer · context cost**（迁移与上下文代价）。已经有的事实是：每条记录都带着自己的条件；有一次读取把体积从 **223,782 B 降到 23,757 B**（#466）。状态是 **In progress**。进行中的工作：按任务组织的布局在评审（#516）；分层披露已提议（#500）；发现了交付缺口（#509）。招募：积累经验，设计高效的表示和构造方式。

### Harness：严格评估，并行循环

要回答的是 **Evaluation · search cost**。已经有的事实：搜索开始前先冻结判据；终评在全新进程里独立做。状态拆成两块：**evaluation: Done**，**loops: In progress**。并行轮次（#268）、嵌套循环（#488）以及 Harness²（#460）都在评审。招募：让循环真正受益并加速；给 Harness² 带一个任务家族来。

### Benchmark：共享任务，成对比较

要回答的是 **Attribution · overfitting**。已经有的事实：带独立评分器的共享任务包（#338）；成对的 on/off 运行（PR #501）。状态 **In progress**。8 组比较里有 2 组对 knowledge 有利，每组优势都 **不到 3%**；还发现过评分器 bug（#364）。招募：贡献带独立评分器的任务；在你自己的硬件上做重复实验。

---

## 第 5 章 工作流：你的 agent 改代码，InferRSI 评估并记录

![InferRSI 工作流](../slides/23_00-25-30.webp)

*视频约 `[0:25:30]`，课件第 5 页。这页讲到约 `[0:28:15]`。*

开篇就定位：**InferRSI 不训练模型，也不从零做一个新 agent。它插到你已经在用的编码 agent 上。** 右上角区分两条环：**Outer loop 改进引擎，Inner loop 改进优化器自己。** 页脚特别声明：这 **不是** 训练侧的 InfraRSI（arXiv **2611.11558**）。

主路径：

1. **Request**：示例写的是 Codex、DeepSeek Harness、WorkSwarm。
2. **Prepare checks**：由 agent 编写质量和计时脚本，或者直接用一份 benchmark 包。
3. **start**：冻结任务、基线和预算。
4. **round × N**：提出、运行、评判、保留。
5. **final**：在全新进程里复测最好的结果；也可以对整场 campaign 做成对的 on/off。
6. **Deliver**：提交 patch、结论和报告。

下面把一轮展开：**Propose a change**（agent 改代码；可选 `find → read`）→ **Run and check**（先看质量，再做 A/B 计时）→ **Judge**（**PASS / FAIL / INCONCLUSIVE**）→ **Keep the best**（失败也会留下；当前最好的结果不会被覆盖）。这一轮内部有 feedback。`find → read` 指向底部的 **Knowledge library**：技能、案例、记录，每条都带 source、revision 和 scope。写回知识库要走 **经过评审的 PR**。颜色约定：橙 = Agent，蓝 = Harness，绿 = Benchmark，紫 = Knowledge。

---

## 第 6 章 结果：六个超过 20% 的收益，四个一周内合入

![六个超过 20% 的收益](../slides/23_00-28-30.webp)

*视频约 `[0:28:30]`，课件第 6 页。*

标题是 **Six gains above 20%, four merged within a week**。表上的行 **不能按速度比大小来排名**——指标和硬件都不同。蓝色柱表示 scope note 里没有质量方面的保留；橙色柱表示已经写明了质量或目标上的保留。**Days** 是从第一条公开记录（campaign issue 或 PR）到合入的天数。「Merged」指 PR 已经合进上游。四个已合入结果，从首次公开记录到合入是 **2.5–5.1 天**。

**图像：**

- MiniMax-H3-Image，2×RTX 3090，**2.51×**，指标 Latency，范围是一次 A/B 且 RGB 相同；上游 PR **#10243 open**，记录栏写 **PR declares**，天数为空。
- MiniMax-H3-Image，4×910B1，**1.56–1.62×**，Latency（generation），Opt-in config；**#10184 merged**，记录 **#390**，**5.1** 天。
- Qwen-Image-2.1-Turbo，4×B300，**1.36–1.42×**，Latency，Same-config comparison；**#8739 merged**，记录 **#3**，**4.0** 天。

**视频：**

- MiniMax-H3 Ref2VA，8×910B1，**3.77×**，Latency，**Lossy cache (Cache-DiT)**（橙色，有质量保留）；**#9698 draft**，记录 **#293**，天数为空。

**语音：**

- MiniCPM-o 4.5，1×L20X，**2.01×**，Throughput（C32），**Quality not yet established**（橙色）；**#10331 merged**，记录 **#431**，**2.5** 天。
- Drama 3，2×910B1，**1.30×**，Throughput（C1），**RTF target not met**（橙色）；**#9308 merged**，记录 **RSI #132**，**2.8** 天。

页脚还写了 vLLM-Omni 之外、同样 ≥20% 的结果：**DeepSeek V4.1 Flash W4A8，在昇腾 A3 上，单卡吞吐在三种场景分别 +20.8% / +54.5% / +36.1%**，并用 InferRSI 复核过（backup B3）。另外一行：**H3 Ref2VA on 950PR**（屏幕如此书写；第 7 页硬件写的是 950DT，是否同一块板这里不强行合并），历史记录，结论是 **INCONCLUSIVE**（#520, B2）。

---

## 第 7 章 Day-0 接入：两次判断失误后来都写成了技能

![Day-0 接入与两次失误](../slides/23_00-32-00.webp)

*视频约 `[0:32:00]`，课件第 7 页。讲到约 `[0:37:30]`。*

配置写在顶栏：**DeepSeek V4.1 Flash · 8× Ascend 950DT · vLLM v0.27.1 + vllm-ascend v0.27.1rc1 · DP8 × TP1 · EP8**。

左侧是按依赖顺序实际搭起来的东西：

1. **Spec**：模型、权重、钉死的引擎、精度门禁。
2. **Engram**：新的 memory 模块，先门控，再加回去。
3. **Graph decode**：固定 buffer，capture / replay。
4. **DSpark**：draft 模型接到 target 上。
5. **Accuracy**：门禁是 **GPQA Diamond ≥ 177/198**，**OCRBench ≥ 84.5/1000**。
6. **Accepted**：两道门都过了（作者报告，课件没再给出分数）。

右侧是两次判断失误，以及后来补进流程的技能：

- 有人说 *「Engram 关掉后精度也对上了，所以是门禁有问题。」* 但它从来没有找到输出第一次分叉的位置。补上的技能是 **Locate the difference**：找到「输入还一致、输出已经不一致」的第一步。
- 有人说 *「值已经写进去了，所以 attention 读到了。」* 读写顺序其实从未被检查。补上的是 **Design before coding**（先命名模块、说清数据怎么在模块间走），以及 **Test target first**（先写出这次改动必须产生什么，这样测试才可能失败）。

---

## 第 8 章 Knowledge：没有条件的教训只是传闻

![没有条件的教训只是传闻](../slides/23_00-37-45.webp)

*视频约 `[0:37:45]`，课件第 8 页。中间约 `[0:39:15]` 切到 GitHub 仓库演示，约 `[0:39:45]` 又回到这一页。*

左边演示怎么找卡片。命令按屏幕记录是：

```text
infersi find 'cache per-step masks ran out of device memory'
  --kinds case --limit 1
```

（CLI 在画面上写成 `infersi`，仓库目录名是 `inferrsi`，这里不擅自改命令名。）

命中的案例标题是：*Caching per-step masks and prompt tensors ran out of device memory.* 条件写得很具体：**一块 910B1、BF16、eager、1280×704、native 8 steps**。状态是 `locally_verified = false`，结论是 **INCONCLUSIVE**。注意栏写：在这张卡、这个精度和分辨率下内存不够。它并 **没有** 说「永远不要 cache」；下一步是去看 tensor 的生命周期和余量。

右边先给出一个必须分开记账的链条：

**Returned ≠ Delivered to the model ≠ Adopted ≠ Made it faster**

找到一条记录，不等于交给了模型；交给了，不等于被采纳；被采纳了，也不等于真的变快。这四段要分开记录。

**PR #466**（作者报告）：一次读取从 **223,782 B 降到 23,757 B**。正文、来源和 scope 没变，只是把信封（envelope）削薄了。

检索质量（标题是 RETRIEVAL THE RIGHT THINGS）：

- 只查 case 时，**9/9** 都排在第 1；
- 正确类型出现在 top 3 的比例是 **22/34**；
- case 查询命中率是 **3/10**。

![仓库里的 knowledge 目录](../slides/23_00-39-15.webp)

*视频约 `[0:39:15]`。浏览器打开 [github.com/InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI) 的 `src/inferrsi/knowledge/`。能看到 `data/skill_library`、`_skill_selection.py`、`catalog.py`、`channels.py`、`context_projection.py`、`knowledge_find.py` 等。一次提交说明是 Unify inference knowledge in skill_library with seven task routes。旁边还开着 vllm-project 的 Pull requests 标签页。*

![一条测量用的 SKILL.md](../slides/23_00-39-30.webp)

*视频约 `[0:39:30]`。打开的是 `src/inferrsi/knowledge/data/skill_library/playbooks/measurement/audit-fixed-workload-claim/SKILL.md`（约 98 行 / 85 loc / 6.04 KB）。开头写 Status: candidate。这份流程只解释提交上来的证据，**它本身并不构成一次已测到的改进**。可见章节包括 Recover the declared decision（从合同里取出指标、单位、计时边界、改进方向、聚合规则和阈值，合同没写清楚时要暴露歧义，而不是选对自己有利的解释）、Preserve the observation hierarchy（观察要留在原来的 trial / workload 分组里，不要因为失败或离群就丢掉；按合同规定的顺序做归约，例如先对每次 trial 内的请求取平均再取中位数，这和「把所有请求混在一起取中位数」不是同一个统计量；百分比公式也按越高越好 / 越低越好分开写，分母未定义就不能声称百分比）。*

---

## 第 9 章 Knowledge：先按任务组织，再分层交付

![按任务组织再分层交付](../slides/23_00-41-15.webp)

*视频约 `[0:41:15]`，课件第 9 页。*

**1. 一个根，七个任务入口（#515，PR #516）。** 先加载这一个任务的 skill，再去搜证据。七个入口是：**Day-0 model、Performance、Debug、Accuracy、Version alignment、Derived engine、Independent engine**。下面挂了 **135** 个 evidence owners（systems / playbooks / workflows / casebooks）和 **48** 条 records。与 main 的检索对照： **49/49** 份排序清单完全一致，CLI 中位耗时从 **2.58 s 降到 1.81 s**。

**2. 四层披露（#500，已提议）。**

- L0 Index card：已有
- **L1 Decision card：何时用、何时不用、如何验证——目前缺失**（课件用虚线框标出）
- L2 Body
- L3 Evidence and sources

**3. 交付缺口（#509，日期 2026-11-19）。** 同一条查询，在 8 轮 knowledge-on 运行里：

- default：送来 **5** 条通用技能，**任务自己的卡片始终没有被交付**；
- task-aware：任务卡片排到第 4，上下文约 **4.7 KB**。

实际送到的卡片有的未经验证，有的是写给别的条件的（例如在 BF16 任务上给了 W8A8 / Qwen3 的指导）。每边只跑了一轮：这是一条 **finding**，还不是一次测到的损失。

二者怎么配合：#515 修的是布局和入口；#500 只改结果披露到多深。它们分开合入。底部再次招募：积累经验，设计高效的表示和构造方式。

---

## 第 10 章 Harness：不能把我们挡下来的门，就不是门

![不能拒绝我们的门不是门](../slides/23_00-47-30.webp)

*视频约 `[0:47:30]`，课件第 10 页。*

流程是：start →（可选 knowledge）→ edit code → round（可重复 N 次）→ final → report。每一轮都是先看质量，再做 A/B 计时，**结论必须来自已经存下来的结果**。

三种裁决由检查结果决定，不能靠猜：

- **PASS**：质量和阈值都达到，进入「当前最好」的竞争。
- **FAIL**：检查跑完了，并且明确说不行；这一轮会留下，可以再试。
- **INCONCLUSIVE**：没有可用结果（崩溃、超时、输出缺失或无法解析）。它会 **卡住整场 campaign**，而且 **绝不能被猜成某个结论**。设备故障也 **不会** 被收成「候选方案的错误」，一律保持 INCONCLUSIVE。

右侧给出一次写进记录的拒绝。任务是 **Qwen-Image-2.1-Turbo · 4×B300**，历史 campaign 结果（#3），目标 30%：

- Phase 1：**12.89%**，连 20% 的目标都没到；
- First cohort：**29.81%**，判定 FAIL，但结果留下；
- Final cohort：**30.60%**，达到目标，**44/44 次结果完全一致**。

红框还记了一条真实设备问题（#419）：编码 bug 可能影响门禁。两次运行都碰到缺失的 `tbe` 模块（屏幕如此书写），控制器拒绝进入 final，而不是报告成功。已在 **PR #473** 修复。

---

## 第 11 章 Harness：下一步是并行搜索，并跨循环学习

![并行搜索与跨循环学习](../slides/23_00-48-45.webp)

*视频约 `[0:48:45]`，课件第 11 页（按第 10 页之后、第 12 页之前的顺序；页码在这一帧里不够清楚，这里按前后页推断）。*

三块都还在路上，课件把「已实现 / 仅实验 / 只是提案」分得很清楚：

**Parallel rounds**（#249，PR #268 open）：同一轮里，若干条 lane 改互不相交的文件。PASS 的 lane 会被叠在一起，相对目前最好的结果只测一次。阻塞项还在评审。**没有声称因此加速**——顺序跑和并行跑看到的历史并不一样。

**Nested loops**（RFC #363，PR #488 open）：内环叫 **VATS**，搜索候选树并决定跑哪些检查；外环叫 **GVO**，从完整的搜索记录里学习改进器本身。目前只是实验：**只做了 CPU 测试，还没有 GPU 或 NPU 的运行。**

**Harness² for working methods**（RFC #460，proposed）：从真实轨迹里改进 agent 自己的工作方法（诊断、检索、工具顺序），再用知识库开/关来测迁移。课件写明：**只是提案，还没有实现，也没有跑过。**

另外还在评审的是：为 PASS 提供成对统计和 profile 证据（RFC #454，PR #457）。每个循环都保持同一份预算，并且有一次独立的 final。底部再次招募：让循环真正受益并加速；给 Harness² 带一个真实的任务家族来。

---

## 第 12 章 Benchmark：经验有没有帮助？两边都还没被证明

![八组单次对比](../slides/23_00-51-15.webp)

*视频约 `[0:51:15]`，这一页在 `[0:55:00]` 又出现过一次。按第 3 页的目录，Benchmark 是 p. 12–13。*

标题写得很克制：**Does experience help? Not yet shown either way.** 下面是 **八组只跑了一次** 的对比。左边是新机制，右边是对照；绿色表示新机制领先。脚注：#419 是 search-best、没有 final；#509 是把 PR #501 的基准换了另一个 agent 模型再跑。

| 来源 | 新机制 vs 对照 | 最终加速比 | 会话 token |
| --- | --- | --- | --- |
| PR #338 · 11-12 | Knowledge on vs off | **1.48× vs 1.92×** | 5.45M vs 7.93M |
| PR #466 | find → read vs 旧检索 | 1.19× vs 1.21× | 4.31M vs 6.21M |
| #370 · 11-09 | Skill Indexer vs rg | 2.18× vs 2.37× | 8.02M vs 14.60M |
| #419 · 11-16 | Efficient vs default strategy* | 2.11× vs 2.31× | 6.67M vs 7.48M |
| PR #501 · Qwen | Knowledge on vs off · GPT-6.2 SoI（屏幕如此书写） | **2.31× vs 2.29×**（绿） | 4.66M vs 2.38M |
| PR #501 · MoE | Knowledge on vs off · GPT-6.2 SoI | **2.46× vs 2.39×**（绿） | 7.77M vs 8.32M |
| #509 rerun · Qwen | Knowledge on vs off · deepseek-flash | 4.67× vs 7.68× | not exported |
| #509 rerun · MoE | Knowledge on vs off · deepseek-flash | 1.60× vs 1.75× | not exported |

右侧总结：**8 组里只有 2 组对 knowledge 有利，而且每组优势都不到 3%。** 换了 agent 模型之后（#501 → #509），结论还 **反了过来**。课件特意写：这不能理解成「有害」——#509 的默认检索从未送达任务自己的卡片；#338 的 off 臂找到了文档里没有的 API。

底部招募：贡献带独立评分器的任务。在你自己的模型和硬件上跑 `inferrsi benchmarks compare --focus knowledge`（PR #501），并且先用两臂完全相同的设置把 run-to-run 噪声量出来。这里的 CLI 写成 **`inferrsi`**，第 8 页命令写成了 `infersi`，两处都以屏幕为准。

---

## 第 13 章 Benchmark：更省时间、更少 token，但加速比还没有更好

![省时间省 token 的那组记录](../slides/23_00-53-45.webp)

*视频约 `[0:53:45]`，课件第 13 页。`[0:57:45]` 再次停留在这一页。*

这是 PR #338 的作者报告，不是多机多种子的正式对比。脚注写明：commit **b4a2dd43**，**GPT-6.1 SoI (high)**（与第 12 页的 GPT-6.2 SoI 写法不同，按各页记录），一块昇腾 910B1，8 轮再加一次独立 final，**每臂只跑一次**。

图 A 是每一轮结束后的最佳加速比，最后一点是独立 final。蓝色是 Knowledge on，橙色是 Knowledge off。第 7 轮有一条标注：off 臂找到了文档里没有的 **原生 RoPE API**，随后 off 的曲线明显抬高，最终停在更高的位置。

图 B 是会话 token（百万）：

| | On | Off |
| --- | --- | --- |
| Uncached input + output | 0.165 | 0.182 |
| Cached input | 5.290 | 7.744 |

图 C 是从 start 到 final 的墙钟时间：on **11.9** 分钟，off **19.5** 分钟。其中 on 是 11.2（campaign 其余部分）+ 0.7（执行开销）；off 是 11.9 + 7.6。绿色段的定义是：executor 时间减去任务内评估，也就是排队和 Python 启动等。

右侧把数字收成三句：

- 到 final 的时间 **-39%**（11.9 min vs 19.5 min）；
- 会话 token **-31%**（5.45M vs 7.93M），其中 **97–98%** 是缓存上下文的再读；
- 最终加速比却是 **1.48× vs 1.92×**，off 反而更高，原因就是第 7 轮那个文档里没有的 RoPE API。

橙色结论：**更便宜，但还没有更好。每臂只有一次运行；设备时间没有从墙钟时间里单独记下来。**

---

## 第 14 章 怎么上手

![让你的 agent 用上 InferRSI](../slides/23_00-59-15.webp)

*视频约 `[0:59:15]`，课件第 14 页。标题按屏幕写的是 *Let you agent have fun with InferRSI!*（you / your 按原文）。*

接入路径画成：Codex、DeepSeek Harness、**openJiuwen WorkSwarm** → 打包好的 plugin 和 skills（运行时 + 知识）→ CLI / Python。你需要提供：**Task and scope、Baseline to beat、Pass threshold**。右侧是在线 Dashboard 的示意图。

在 Codex 里试用的三步：

1. 从 GitHub Releases 下载 `inferrsi-codex-plugin-vX.Y.Z.zip`；
2. 在 Codex 里：Plugins → Add → Upload plugin archive → Install，然后启用 InferRSI；
3. 在新对话里打开你的引擎仓库，并给出类似下面的请求：

> Use InferRSI to research this engine's memory bottleneck. Find relevant knowledge and explain what is needed for a controlled comparison.

CLI 安装按屏幕是：

```text
python -m pip install inferrsi-<version>-py3-none-any.whl
inferrsi find '<your question>'
```

Wheel 来自 Releases，**不在 PyPI 上**。需要 Python 3.10+ 和 Git。这是 Developer Preview，API 可能会变。仓库地址是 [github.com/InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)。

---

## 第 15 章 协作方式：人在 issue 里做决定，agent 写 PR

![人做决定，agent 写 PR](../slides/23_01-00-45.webp)

*视频约 `[1:00:45]`，课件第 15 页。*

人的一侧：开 Issue（范围、资源、接受标准），最后由 **issue 所有者** 决定接受或重开。Agent 的一侧：实现（代码、测试、证据），按声明的范围开 PR，并定期写状态报告（例子是每周的 #423）。仓库一侧：必过的检查是 **CI · knowledge-model-policy**；需要 **两次批准**，新的 push 会作废旧批准；然后合入 main。

绿框强调：**正在生效的规则放在仓库设置和 CI 里**，这样并不依赖某个 agent 去读一份文档。

页脚统计（GitHub 统计日期 2026-11-19，ruleset protect-main 读取日期 2026-11-18）：自 11-10 以来合入的 72 个 PR 里，有 **71 个** 带有作者以外的人的批准；而 10-31 到 11-02 那段时间，25 个里只有 1 个是这样。

---

## 第 16 章 三条带走的结论，以及社区入口

![三条 take-away](../slides/23_01-01-45.webp)

*视频约 `[1:01:45]`，课件第 16 页。*

总句是：带一个可复现的瓶颈来，带走证据离开，**包括「它并没有奏效」的证据**。

- **Knowledge**：经验只有带着它的条件，才能被带走。
- **Harness**：生成候选很便宜，**评估它们才是正事**。
- **Benchmark**：评判你自己的工具，要像评判引擎一样严格。

致谢写了 vLLM 社区，以及 InferRSI contributors（标注 16 人，列出 Dong1817、david6666666、zengchuang-hw、amy-why-3459、hsliuustc0106、jiangkuaixue123、jiaran-king、Bounty-hunter、BLANKETUsers、BeatSeat、fake0Fan、lirx-pd、Rohank143、linyueqian、cacheline999、zuiho-kai）和 Agent contributors（标注 16，屏幕上列出的是 JiuwenSwarm、ChatGPT、DeepSeek、Cursor、ClaudeCode）。仓库再次指向 [github.com/InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)。路线图是 **Dev Roadmap #61、#316**，以及 **vLLM-Omni Model Optimization Roadmap #416**。

![项目与社区二维码](../slides/23_01-02-30.webp)

*视频约 `[1:02:30]`。欢迎来群里聊推理瓶颈，也欢迎分享试过的优化方法。三个入口分别是 InferRSI 仓库、[vLLM-Omni](https://github.com/vllm-project/vllm-omni)，以及微信群（画面写明二维码在 **11 月 25 日前有效**）。*

---

## 第 17 章 备用页 B2：H3 Ref2VA 在 950PR 上很快，但只是历史记录

![备用页：H3 Ref2VA on 950PR](../slides/23_01-05-30.webp)

*视频约 `[1:05:30]`，课件第 19 页，标记为 BACKUP · B2。这解释了第 6 页脚注里那条 INCONCLUSIVE 的 H3 Ref2VA on 950PR。录屏里这一段没有再翻到注明为 B3 的 DeepSeek A3 页，那组 +20.8% / +54.5% / +36.1% 只出现在第 6 页脚注。*

配置是：**MiniMax-H3 Ref2VA · Atlas 150 / A5 · TP4 · 5 s，短边 768，16:9，24 fps**。记录号 #520，归档 PR #527。注意这里的板卡写的是 **950PR**，和第 7 页 Day-0 接入用的 **950DT** 不是同一写法，不能混为一谈。

| 路径 | 加速比 | 样本 | 改了什么 |
| --- | --- | --- | --- |
| 50-step engine-feature stack | 4.22× | 5 个保留的 A/B 槽 | 引擎行为；没有统领性的接受 issue |
| 10-step dense | 5.04× | 3 seeds × 11 prompts | 采样工作量从 50 步减到 10 步 |
| 10-step + Cache-DiT 0.12 | **7.37×** | 3 seeds × 11 prompts | 上面这一项，再加上有损 cache |
| 11-step / 12-step dense | 4.74× / 4.34× | 3 seeds × 11 prompts | 同一家族，步数更多 |

右侧说明为什么不放进第 6 页：性能和质量结论都是 **INCONCLUSIVE**；**7.37× 并不是 5.04× 再乘上一段 Cache-DiT 收益**，因为工作负载不同；质量上，有的维度每个 seed 只有一条 prompt，有一个 seed 的 subject consistency 掉了 **9.17%**；屏幕还写了「9 / 8 steps, RainFusion, MXFP8 regressed; a USP init failed」。

页脚非常明确：这是作者自己记录的，**没有独立重跑**。448 行由源数据派生的结果 **不是独立 trial**。完整归档有 2,684 个文件，SHA-256 前缀写的是 `778f5c7c...`，本地已校验，上传还在等待。后续 campaign 应该先把 10-step dense 和 50-step 做成对，再把 Cache-DiT 和 10-step dense 做成对。

---

## 第 18 章 现场打开的 GitHub issue

![Issue #500：分层披露与搜索空间索引](../slides/23_01-06-45.webp)

*视频约 `[1:06:45]`。打开的是 [InferRSI issue #500](https://github.com/InferMatrixLab/InferRSI/issues/500)，标题是「[Tracking] 高效知识表达：知识目录（含 Skill）的分层披露与搜索空间索引」。状态 Open，标签 area:knowledge、kind:rfc，项目 InferRSI Dev Proj / Backlog。*

屏幕上能看清的要点包括：这条 issue 是 **agent 代 @Dong1017 开的**（贡献者名单里写成 Dong1817，这里按 issue 页面的账号记录），并写明是 *opened for discussion, not an accepted plan*。核对基线写的是 main **cf671a88**（2026-11-18）。Current state 标明 **Proposed**，知识目录在 `src/inferrsi/knowledge/data`（含 Skill 库），已经有 find → read → 读入 resource 的三步读法（#466 起为默认入口），但层与层之间装什么还没有约定。Decision needed 和 Next action 要求维护者确认父 issue、四层划分、搜索空间坐标，以及各技术点的范围与负责人。画面还写了：**本 issue 不授权实现、实验、付费调用或合并。** 正文下面能看到「1. Goal and acceptance」一节的开头。细节以仓库里的 issue 原文为准，这里不把看不清的句子补全。

![Issue #416：vLLM-Omni 模型优化路线图](../slides/23_01-15-45.webp)

*视频约 `[1:15:45]`，已经进入收尾问答阶段时打开。地址是 [InferRSI issue #416](https://github.com/InferMatrixLab/InferRSI/issues/416)，标题「[Roadmap] vLLM-Omni Model Optimization」。由 amy-why-3459 开启，标签 area:harness、area:knowledge、kind:roadmap、status:proposed。*

能看清的正文大意是：这条路线图分别跟踪 RSI 交付物、它们显式关联的 vLLM-Omni 产出、请求中的上游引用，以及 campaign 是否被接受。状态和 PR 报告的性能，是按 **2026-11-17（Asia/Shanghai）** 对照当时的 PR 正文 / 状态和 campaign issue / 评论来核对的。需要确认的是新验收 campaign 和扩展的负责人、硬件和预算；已有任务保留已经记下的范围和决定。下一步是跟 RSI 的证据 / 知识 PR、它们下游的引擎交付，以及下面的验收缺口，并在已经合入优化的修订上建立新基线。

目标范围：在图像生成 / 编辑、视频 / 音频生成、TTS 和多模态 / Omni serving 上优化 vLLM-Omni，按 **model × scenario × hardware** 组织工作。交付对象是 `vllm-project/vllm-omni`，再加上可复现的端到端测量、质量验证和部署指导。InferRSI 提供实验跟踪、评估和可复用的教训；**#316 / #61 仍然是平台路线图**。官方实现、Diffusers、SGLang 和独立引擎可以作参照或比较，只有当相应工作已经交付并在 vLLM-Omni 里取得资格时，才计入这条路线图。纯文本的 Qwen3.8（#53 / #54 / #67，屏幕如此书写）以及 DeepSeek V4.1 Flash（#353）被写成交界的 InferRSI 工作，不在这张模型表里，现有状态和目标不变。

![#416 表格里的两行](../slides/23_01-16-00.webp)

*视频约 `[1:16:00]`。表格右侧被 GitHub 边栏挡住一部分，下面只记能看清的单元格。*

- **Qwen3-TTS（0.6B / 1.7B）**：New RSI TTFA/RTF/concurrency optimization campaign，状态 Planned，其余多为 TBD / —，备注是还没有对应的、由 PR 报告的收益。
- **MiniCPM-o 4.5**：Single-L20X search, quality evidence and CPU-reference speaker extraction。状态写的是 RSI closed / FAIL，并勾了 upstream merged；链接可见 #49、#51、#9188。备注里能看清的一段是：1×L20X，engine #9188，TensorRT speaker + MPS，吞吐在 C16 **+20.5%**、C32 **+25.4%**；C32 TTFA p50/p95 为 **-21.8% / -17.6%**，mean RTF **-20.3%**。这是更早一个已测修订上的 combined-profile 收益，**语音质量结论是 FAIL**。再往下还有一行被挡住，隐约可见 1×L20X、C32、同一 50-frame 窗口，吞吐 +15.55%、TTFA p50 −27.69%，其余看不清，这里不补。

---

## 第 19 章 演示：Qwen-Image-2.1-Turbo 在昇腾 A2 单卡上压生图时延

![演示准备页](../slides/23_01-10-15.webp)

*视频约 `[1:10:15]`。标题是「InferRSI · 演示准备 / 准备项目与运行环境」。任务设定： **Qwen-Image-2.1-Turbo · Ascend A2 单卡 · 1280×704**。*

三步准备：

1. 准备项目与模型：基于 vLLM-Omni 运行 Qwen-Image-2.1-Turbo；项目版本已固定，模型权重已就绪。
2. 接入 Codex 与 InferRSI：让 Agent 用 InferRSI 研究瓶颈、执行实验并读取反馈。屏幕写的是 **Codex 新会话 · InferRSI 0.2.3 · Ascend A2 使用能力**。
3. 准备单卡生图环境：在昇腾 A2 单卡上生成 1280×704 的图，目标是降低单张生图时延；单卡运行、固定规格、保持出图质量。

底部说明：演示从一句自然语言请求开始，接下来会展示基线测量、多轮方案尝试和结果优选。

![Dashboard 等待结算](../slides/23_01-10-45.webp)

*视频约 `[1:10:45]`。深色 Dashboard，标题是「曲线 · 单张生图耗时」，图例是原始基线 vs 候选 / 复测。此时还在等待当轮实测结算，**不提前显示结果**，已完成 0/3 轮。*

右侧「原 Codex 会话状态」显示执行中。Agent 最新可见反馈写的是：本次会新建独立实验记录，从固定提交 **f69b1f2** 的原始源码重新测基线，再实际运行至少 3 轮候选和最终复测；历史结果只作研究参考，**本次质量、耗时和取舍都以新运行凭证为准**，并持续记录到实时 Dashboard。三轮方案槽位都还是「等待方案记录 / 待开始」，并写了要保留空位、避免展示未来结论。

![预先录好的 Dashboard 回放](../slides/23_01-11-00.webp)

*视频约 `[1:11:00]`。注意屏幕底部出现了播放器进度条（约 **01:28 / 02:46**），说明这时是在直播里播放一段已经录好的 Dashboard 回放，不是另一次当场重新跑完的实验。页脚还能看到「原生 Dashboard 资格仍为 unverified；采用记录不等于产品资格通过」。*

当时已经完成 2/3 轮，搜索最低 **2.880 s**。曲线上能读到的点是：第 1 轮原始基线 **3.345**、候选 **3.139**；第 2 轮原始基线 **3.337**、候选 **2.880**（单位：秒）。

三轮方案当时写在下面：

1. **交错 RoPE + 频率表共享**：合并逐层旋转，单次前向复用 cos/sin。测前预期是比原始基线下降 3%–10%。结果 **3.345 → 3.139 秒**，下降 **6.17%**，**6/6 像素一致**，采用，成为当时保留的最佳。
2. **共享调制 + decode 广播**：跨层复用行选择、加 1 与 tanh，广播样本行。测前预期是比第 1 轮再降 3%–12%。结果 **3.337 → 2.880 秒**，下降 **13.71%**，**6/6 像素一致**，采用，成为新的保留最佳。
3. **省略单帧 VAE 时间缓存**：省去不会再消费的特征 clone，保留质量与浮点运算。测前预期是比第 2 轮再降 0%–2%。这一帧里第 3 轮还在试验中，等待质量与计时结算。

这些数字只对这一段回放画面负责，不要和外页第 6 页、第 13 页的别的硬件 / 模型结果混在一起。

---

## 现场问答（贯穿全场，收尾约 `[1:11:09]` – `[1:24:31]`）

前半场穿插了若干弹幕，收尾阶段画面多停在封面页，中间约 `[1:15:45]` 打开过 issue #416，问答如下。

### 前半场穿插

- **端到端 evaluation 比较慢，是不是瓶颈，有办法加速吗？** 被认为是很好、很专业的问题。加速思路要落在评测怎么做、门禁怎么并行，不要指望把整条 agent 循环「变快」就完事。完整展开见后面「评测经验」。
- **真机系统如何做硬件泛化，会不会出现优化只在某种硬件上生效？** 这是他们设计时就要面对的问题：经验必须带着条件走，某一硬件上的加速不能直接写成通用收益。
- 有同学提到谷歌做这类 benchmark 时，最好把需要的镜像和工具直接保存在镜像里。主讲基本同意，同时指出未必所有东西都要塞进同一个镜像。
- 也有人问「先用分析模型做 profiling，再只测 rank 高的」一类筛选。现场这条弹幕一度没看清，没有给出可执行的完整配方，不引申。
- 讲到知识查询时，口播对照页上的数字说，走他们这条查询大概能把 token **降低约 10 倍**；但查到不等于真的被送进模型，更不等于被采纳。
- 大分类之外的小 bug，不一定会被记住；若能落到知识库结构下面，会做知识回流。Decision card 是他们正在发力的方向，欢迎一起讨论。

### 收尾问答 `[1:11:09]` 起

- **vLLM-Omni 有没有多用户同时复用同一实例的优化？如果只能给单个用户用，成本太高。** 以前扩散模型很难组 batch，现在算力强了，**生图任务基本上都可以组 batch**。这也是为什么几个月前有一期专门讲 Diffusion 连续批处理（第 14 期）。做法至少有两种：按相同分辨率分桶组成一个 batch；或把不同请求的不同 step 放在一起算。**视频任务以 H3 为准，目前还没办法好好组 batch**：他们估算，手上设备大约只有在 **5 秒**、并且开了类似 VSA8 时还勉强是 memory-bound，才可能适当组 batch、把它推到 compute-bound；再长一点，设备再好也是 compute-bound，组 batch 没有收益。做视频生成时，batch=1 往往也能谈：报价高。口播的个人估算是：若用 50 系卡、市价大约 **8–9 元/小时**，视频定价大约三毛（口播「一分一秒」，后面又以「几分钱一秒」谈蒸馏 8/10 步的成本，单位略含混，不把它写成精确的单价表），就可能打平；蒸馏到八步、十步后成本大约几分钱一秒，若市价仍按三毛，毛利率可能到 **百分之七八十**。这是现场口算，换模型、步数和报价后不要直接套用。
- **音画 / 唇形同步除了人工，还有别的评价方法吗？** 做 RSI 必须尽量减少人评估，否则系统跑不通，最好有客观评价体系。唇形同步在生成式 AI 普及前，动画行业已有按声音对嘴型的软件；现在也可能用模型甚至大模型来判断声音和嘴型是否对得上。具体指标需要社区一起共建。他们也挂了用 InferRSI 牵引 vLLM-Omni 模型优化的 roadmap，优化结果可以往 Omni 提、由他们 review。现场还提到可以专门开 RFC 讨论有损优化怎么做，下午就可能开。
- 主持判断：到明年，AI Infra 的核心会是 RSI——整理 knowledge，以及做 evaluation。无论做 agent、训练还是推理，大家的主要工作都会变成做数据和评测。要让 agent 自己迭代，就得让人尽量少参与，人主要是出题 / 下命题，把评测重新落好地。
- **vLLM 和 SGLang 最近互相追赶、不少模型后者更快，怎么看？** 他感觉两边已经是「你追我赶」：写代码成本太低，可能先是一边快一些，随后互相扫仓库、补自己缺的。他认为 vLLM 后面的核心是做 **生态**：不同类型的任务和模型会有更适配的框架；vLLM 可以做到大多数任务和模型大约 **90%** 的吞吐，剩下约 10% 靠更定制的模型；不同模型需要的工具链、环境、测试工具，会成为各框架更深的护城河。需要做的是让框架之间有更多联动，并且不仅做推理，还要往训练、harness 延伸。vLLM 的优势是跨平台、在不同硬件上都能有不错表现。谈吞吐时要做更实际的测试，并且很大程度跟 **投机解码** 用的草稿模型有关——要分别看「带投机解码」和「不带」在同一 workload 上的表现。
- **可以分享一些做 evaluation 的经验吗？** 前面已经讲了不少。评测其实简单，关键是先把 **牵引指标定好**：到底是部署成功率、把精度打高，还是把时间打低，或口型 / 音频能不能一次过。其次是让评测过程更顺滑：接口更瘦，模型每次只写一点，加上阈值就能扔进来。
- **vLLM 和 SGLang 推理引擎的差异化在哪里？** 真正用起来可能差不多，最核心的差别往往是 **你跟哪边的开发者更熟**，需要的特性才能被更快支持。两边都不熟的话，可以在官方频道多互动，扫置顶动态里的学习群二维码（群里有很多核心开发者），也可以到 Slack 里找人。找工作和加入社区，这是一条很快的路。

`[1:24:22]` 主持感谢董佳文（口播「信闻老师」），结束。


---

## 本期工程经验

- InferRSI 的定位要先摆正：它 **不训练模型，也不另做一套 agent**，而是插进已有的编码 agent，把评估和记录做成可复查的循环。不要把它和训练侧的 **InfraRSI**（arXiv 2611.11558）混名。
- 经验必须带着条件走。一条 OOM 案例只能说到「这块 910B1、BF16、eager、1280×704、native 8 steps 下内存不够」，不能推广成「永远不要 cache」。`locally_verified = false` 和 **INCONCLUSIVE** 要原样保留。
- **找到、交给模型、被采纳、真的变快** 是四件不同的事，要分开记账。PR #466 把一次读取从 223,782 B 削到 23,757 B，削的只是信封，不自动等于性能收益。
- 先按任务组织知识入口（七个任务 skill），再谈分层披露。缺的是 L1 Decision card（何时用、何时不用、如何验证）。默认检索可能送来通用技能，而任务自己的卡片根本没被交付——这是交付缺口，不是「经验有害」。
- 门禁必须能拒绝。PASS / FAIL / INCONCLUSIVE 三种结局里，设备故障和无法解析的输出不能被猜成候选方案的对错。不能拒绝人的门，就不是门。
- 并行轮次、嵌套循环、Harness² 处在完全不同的成熟度：有的 PR 还开着且不声称加速，有的只在 CPU 上做了实验，有的还只是提案。不要把路线图当成已经测过的结果。
- 八组 knowledge on/off 的单次对比里，只有两组略微领先，而且换模型后会反转。PR #338 上 knowledge 更省时间和 token（−39% / −31%），但最终加速比反而更低，因为 off 臂发现了文档里没有的 RoPE API。结论只能写成：**更便宜，但还没有更好；每臂一次，设备时间也没单独记。**
- 第 6 页那些 ≥20% 的收益，行与行的指标和硬件都不同，不能排名。带质量保留的要如实写（Cache-DiT 有损、质量尚未建立、RTF 未达标）。备用页 B2 把 7.37× 从主表拿下来，正是因为结论 INCONCLUSIVE，而且 7.37× 不能分解成「5.04× 再乘 Cache-DiT」。
- Day-0 接入时，两次错误判断后来都变成了技能：先定位「输入仍一致、输出已分叉」的第一步；先设计数据怎么在模块间走，并先写测试目标，再开始改代码。
- 规则要放进仓库设置和 CI，而不是指望 agent 去读文档。自 11-10 起 72 个合入 PR 里有 71 个带有作者以外的批准，和更早「25 个里只有 1 个」形成对照。
- 现场演示用的是 **InferRSI 0.2.3 + Codex + 昇腾 A2 单卡 + Qwen-Image-2.1-Turbo + 1280×704**。Dashboard 里出现过预录回放和 `unverified` 资格声明：采用记录不等于产品资格通过。Wheel 目前只在 GitHub Releases，不在 PyPI，API 仍可能变化。

---

- 端到端评测慢是常态，要先钉死牵引指标，再把脚本和接口做瘦，尽量少让人进环，否则 RSI 跑不通。生图现在大多可以组 batch，H3 一类视频在较长时长上往往是 compute-bound，组 batch 没有收益，但不等于商业上不能做。和其它框架比吞吐时，要把投机解码开/关分开测。经验必须带着硬件条件走，不能把单卡、单平台上的加速写成通用结论。

## 本期重点回顾

1. **InferRSI 是一个插在已有编码 agent 上的 Agent App**，三个模块分别解决「带什么知识、怎么评估、怎么证明改进器真的改进了」。口号是 Day-0 接入，并追 SOTA 性能。仓库在 [InferMatrixLab/InferRSI](https://github.com/InferMatrixLab/InferRSI)，许可证 Apache-2.0，当时是 Developer Preview。
2. RSI 已经从「先证明再改写」走到「用测量接受改动」，修改对象从权重向外扩到提示词、技能、harness、agent 源码和数据配置。共用循环是提出改动 → 评估 → 保留或丢弃 → 记录，但「谁来判、留下什么、改什么」还没有公认范式。
3. 主路径是：你的 agent 改代码，InferRSI 负责准备检查、按轮提出 / 运行 / 评判 / 保留，在新进程里做 final，再交付 patch 和报告。知识库的写回要走评审过的 PR。
4. 主结果页给出了图像 / 视频 / 语音上若干超过 20% 的收益，其中四个在 2.5–5.1 天内合入上游；同时用备用页把一条看起来更快的 7.37× 明确降级为历史记录。DeepSeek V4.1 Flash 在昇腾 A3 上的三组单卡吞吐数字只出现在第 6 页脚注。
5. Knowledge 强调条件、信封压缩和任务优先的入口；Harness 强调可拒绝的门禁，以及并行 / 嵌套 / Harness² 的不同成熟度；Benchmark 目前还不能断言「经验一定有帮助」，只能同时报告更省的成本和尚未更好的加速比。
6. 协作上是人在 issue 里做决定、agent 写 PR，规则落在 CI。上手可以从 Codex 插件或 `inferrsi` 的 wheel 开始。演示展示了在昇腾 A2 单卡上对 Qwen-Image-2.1-Turbo 做多轮方案优选的 Dashboard，但那是带播放器的回放，资格仍是 unverified。
