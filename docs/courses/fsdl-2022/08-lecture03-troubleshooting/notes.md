# FSDL 2022 第 3 讲｜Troubleshooting & Testing 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握 **Charles Frye** 这一讲的全部内容：**通用软件测试**的思路与工具（pytest、doctests、Codecov、black、flake8、shellcheck、pre-commit、GitHub Actions）、**机器学习系统的测试**（数据的 expectation testing、训练的 memorization testing、模型的回归测试套件、生产环境测试、ML Test Score），以及**模型排错**的三步法（make it run → make it fast → make it right）。重点已用 **加粗** 标出。
>
> 课堂上的关键 PPT、代码、图表和架构图截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lecture 03: Troubleshooting & Testing (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=RLemHNAO5Lw |
| 播放列表 | [Full Stack Deep Learning 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表从上往下**第 8** 集） |
| 时长 | **42:41**（2561 秒） |
| 主讲 | **Charles Frye** |
| 频道 / 上传 | **The Full Stack**；标题页与课程页标注 **August 22, 2022** |
| 源视频分辨率 | **1728×1080**（30 fps）；笔记截图把**完整画面**居中放到 **1920×1080** 画布上，左右各留黑边，**不裁切** |
| 官方课程页 | https://fullstackdeeplearning.com/course/2022/lecture-3-troubleshooting-and-testing/ |
| 官方课件 | https://fsdl.me/2022-lecture-03-slides |
| 课程页署名 | 主讲 Charles Frye；笔记整理 James Le、Vishnu Rachakonda |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Overview |
| 00:33 | Testing software |
| 05:05 | Testing tools: pytest, doctests, codecov |
| 08:00 | Clean code tools: black, flake8, shellcheck |
| 12:00 | Automation |
| 13:43 | GitHub Actions for automation |
| 16:58 | Testing ML systems |
| 19:07 | Testing data |
| 22:21 | Testing training |
| 26:43 | Testing models |
| 30:59 | Test in production |
| 32:33 | The ML Test Score |
| 34:05 | Troubleshooting models |
| 37:56 | Troubleshooting performance |
| 41:47 | Outro |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**（原始英文识别轨）。专名、数字、列表以**屏幕为准**；自动字幕的听写误差见文末「数字核对与口播勘误」。字幕从 00:00 连续覆盖到 42:38 的结尾句 “and happy testing”，中间没有缺口。本讲是 Charles 一人讲授，没有单独的观众问答环节。

**画面说明**：源画面为 1728×1080，内容铺满整个宽度。截图保留完整帧，居中放入 1920×1080，左右黑边各约 96 像素。讲者圆形摄像头位于**右下角**，一并保留。

---

## 目录

1. [开场与本讲议程](#1-开场与本讲议程)
2. [测试软件：本节要点](#2-测试软件本节要点)
3. [测试帮助我们更快交付，但抓不住所有 bug](#3-测试帮助我们更快交付但抓不住所有-bug)
4. [测试套件不是正确性证书，而是分类器](#4-测试套件不是正确性证书而是分类器)
5. [检出与误报的权衡，以及加测试前的两个问题](#5-检出与误报的权衡以及加测试前的两个问题)
6. [例外：有些场景里正确性非常重要](#6-例外有些场景里正确性非常重要)
7. [使用测试工具，但不要追逐覆盖率](#7-使用测试工具但不要追逐覆盖率)
8. [使用 lint 工具，但要留逃生阀](#8-使用-lint-工具但要留逃生阀)
9. [永远在做自动化](#9-永远在做自动化)
10. [测试软件小结](#10-测试软件小结)
11. [测试 ML 系统：难，但并非不可能](#11-测试-ml-系统难但并非不可能)
12. [测试数据：expectation testing](#12-测试数据expectation-testing)
13. [测试训练：memorization testing](#13-测试训练memorization-testing)
14. [测试模型：改造回归测试](#14-测试模型改造回归测试)
15. [在生产环境测试，但不要 YOLO](#15-在生产环境测试但不要-yolo)
16. [ML 测试小结与 ML Test Score](#16-ml-测试小结与-ml-test-score)
17. [排错模型：三步法与 Make it run](#17-排错模型三步法与-make-it-run)
18. [Make it fast：性能反直觉，靠 profiling](#18-make-it-fast性能反直觉靠-profiling)
19. [Make it right：模型永远是错的，用规模解决](#19-make-it-right模型永远是错的用规模解决)
20. [收尾与资源](#20-收尾与资源)
21. [工程经验](#21-工程经验)
22. [数字核对与口播勘误](#22-数字核对与口播勘误)
23. [本讲关键链接速查](#23-本讲关键链接速查)
24. [附录：本讲时间线](#24-附录本讲时间线)

---

## 1. 开场与本讲议程

![标题页：FSDL 2022，Troubleshooting & Testing，Charles Frye，AUGUST 22, 2022](slides/01_title.webp)

标题页写着 **FSDL 2022**、**Troubleshooting & Testing**、**Charles Frye**、**AUGUST 22, 2022**。Charles 欢迎大家来到 Full Stack Deep Learning 2022 的第 3 讲，说今天讲 **troubleshooting and testing**（排错与测试）。

![议程：00 Testing Software / 01 Testing ML Systems / 02 Troubleshooting Models](slides/02_agenda.webp)

议程分三块：

| 编号 | 标题 | 屏幕副标题 |
| --- | --- | --- |
| **00** | **TESTING SOFTWARE** | Standard tools & practices can de-risk shipping at speed |
| **01** | **TESTING ML SYSTEMS** | Use specialized techniques to test ML systems |
| **02** | **TROUBLESHOOTING MODELS** | Run fast first, run right later |

口播对应三件事：先讲**一般软件的测试**，以及能降低“快速交付”风险的**标准工具和做法**；然后讲**测试机器学习系统的特殊考虑**，以及在那里最有效的具体技术和思路；最后讲**模型没通过测试时该怎么办**，也就是如何排查模型问题。

## 2. 测试软件：本节要点

![章节页：00 Testing software](slides/03_section_testing_software.webp)

进入第一部分 **00 Testing software**。

![本节要点：测试更快交付、用测试工具但不追覆盖率、用 lint 但留逃生阀、永远自动化；FSDL Pancakes of Approval](slides/04_keypoints_testing_software.webp)

屏幕 **Key points in this section**：

- **Tests help us ship faster, they don't catch all bugs.**（测试让我们交付更快，但抓不住所有 bug。）
- **Use testing tools, but don't chase coverage.**（用测试工具，但不要追逐覆盖率。）
- **Use linting tools, but leave escape valves.**（用 lint 工具，但要留逃生阀。）
- **Always be automating.**（永远在做自动化。）

下方是 **FSDL Pancakes of Approval**（本课程推荐工具）：

- **Automation**: pre-commit and GitHub Actions
- **Hygiene**: black, flake8, and flake8（屏幕上 flake8 写了两次，见勘误）
- **Testing**: pytest and doctests

口播：总体思路是，**测试会帮我们更快地交付、更少的 bug，但不会抓住所有 bug**。因此**会用测试工具，但不会追求 100% 覆盖率**；同理**会用 lint 工具改善开发体验，但会留逃生阀**，而不是死板地照搬风格指南；最后讲**自动化这些流程的工具**。

## 3. 测试帮助我们更快交付，但抓不住所有 bug

![Tests help us ship faster, they don't catch all bugs.](slides/05_tests_help_ship_faster.webp)

为什么要测试？**测试能帮助我们更快交付，即使它们不能在进入生产之前抓住所有 bug。**

![What are tests? 测试的定义与文本识别器测试代码](slides/06_what_are_tests.webp)

先回顾：**什么是测试？** 屏幕原文：

> Tests are code we write that's designed to fail, in an intelligible way, when our other code has bugs.

即：**测试是我们写的代码，它被设计成在其他代码有 bug 时，以一种可理解的方式失败。**

下方是 FSDL 代码库里文本识别器（text recognizer）的一个小测试：

```python
def _test_paragraph_text_recognizer(image_filename, expected_text, text_recognizer):
    """Test ParagraphTextRecognizer on 1 image."""
    predicted_text = text_recognizer.predict(image_filename)
    error_msg = f"predicted text does not match expected for {image_filename.name}"
    assert predicted_text == expected_text, error_msg
```

它检查文本识别器在某个特定输入上的输出**是否与预期相同**，不同就**报错**。

![Tests alert us to some bugs before they're shipped.](slides/07_tests_alert_some_bugs.webp)

这类测试能在 bug **合并进 main 或发布到生产之前**提醒我们**某些** bug，但**不能抓住所有 bug**。

## 4. 测试套件不是正确性证书，而是分类器

![Test suites are not certificates of correctness.](slides/08_not_certificates.webp)

一个原因是：**测试套件不是正确性证书**（Test suites are not certificates of correctness）。屏幕：

- In formal systems, tests are witnesses or proofs of code correctness.
- But we aren't writing in Agda or Idris 2.
- We are writing in Python. All bets are off.

在某些**形式化系统**里，测试可以充当代码正确性的见证或证明；但我们不是在写 **Agda**（定理证明语言）或 **Idris 2**，我们写的是 **Python**——一门相当“随意”的语言，所以在代码正确性上**一切都说不准**。来源标注 **@heavypackets**。

![Test suites are more like classifiers.](slides/09_suites_like_classifiers.webp)

如果测试套件不像正确性证书，那它像什么？Charles 喜欢 **Nelson Elhage**（Anthropic）的说法：**把测试套件想成更像分类器**。这样就能借用 ML 里做分类的直觉：

- **The classification problem: does this commit have a bug or is it OK?**（分类问题：这个提交有 bug，还是没问题？）
- **The classifier outputs: tests pass ✅ or tests fail ❌.**（分类器输出：测试通过或测试失败。）
- **Treat that as a "prediction" of whether there is a bug.**（把结果当作“是否有 bug”的预测。）

来源 **@nelhage**。

## 5. 检出与误报的权衡，以及加测试前的两个问题

![Classifiers trade off detection and false alarms. 混淆矩阵与修测试的提交](slides/10_tradeoff_detection_false_alarms.webp)

这种视角转换提示了设计测试套件的另一种方式。设计分类器时，我们知道要**在检出与误报之间权衡**。屏幕表格把测试结果和提交真实状态交叉：

| | 提交有 bug（🐛） | 提交没问题（OK） |
| --- | --- | --- |
| **测试通过 ✅** | Missed Alarm（漏报） | Smooth Sailing（顺利） |
| **测试失败 ❌** | Caught Bug（抓住 bug） | False Alarm（误报） |

屏幕：**As with any classifier, we want: Few "missed alarms" / Few "false alarms"**。

很多人设计测试套件时只想着**检出**，想确保抓住所有可能的 bug，结果**不小心引入了误报**。**误报的典型特征是：一个失败的测试，后面跟着一个修复测试而不是修复代码的提交。** 屏幕下方是 FSDL 代码库的例子，**Commits on Jun 1, 2022**：

- “fixes e2e test with fake data, adds e2e test with real data” — charlesfrye committed 2 days ago
- “improves the model checkpoint logic, closes” — charlesfrye committed 2 days ago，旁边有红色 ❌

红色箭头从 **False Alarm** 指向这组提交。

![Before adding a test, ask yourself two questions.](slides/11_two_questions.webp)

为了避免引入太多误报，**加测试之前问自己两个问题**：

1. **Which real bugs will this test catch?**——这个代码周围的世界可能怎样变化，或者别人可能对代码库某一部分做怎样的改动，会被这个测试抓住？
2. **Which false alarms will this test raise?**——测试或代码周围的世界怎样变化时，代码仍然有效、仍然是好代码，但测试会失败？

**如果第二个问题能想到的例子比第一个多，也许该重新考虑是否真的需要这个测试。**

## 6. 例外：有些场景里正确性非常重要

![Caveat: in some settings, correctness is important. 心脏超声诊断工具、影响–可行性矩阵](slides/12_caveat_correctness.webp)

一个例外：**在某些场景里，正确性很重要**，需要非常高的信心确认代码正确。

屏幕列出：

- **Cases**：Medical dx & intervention；Self-driving vehicles；Banking, finance
- **Patterns**：Autonomous systems；High stakes

右侧截图来自 **Caption Health** 的**心脏超声深度学习诊断工具**，Charles 实习时参与过。屏幕上可见 **PLAX**、**AUTOEF 59%**、**88% likelihood within 'Normal' range**、区间 **55-73% Normal**、**30-52% Reduced**、**<30% Severely Reduced**，以及 **APLAX 62%**、**AP4 59%**、**AP2 57%**，下方小图标注 **PLAX**、**AP4**、**AP2**。在那个项目里，大家非常关心模型的正确性和人们对模型的信心，**监管机构也期望看到这类信息**。

其他需要这种正确性程度的场景：**自动驾驶车辆**、**银行与金融**。共同模式：一是**存在监管**，更一般地说是**高风险**——错误会影响到人们的生命和生计，即使现在还没被监管，也可能很快被监管。它们也都是第 1 讲讲过的**自主系统**，即**低可行性、高影响**的 ML 项目；左下角的影响–可行性矩阵里 **Autonomous systems** 位于**高影响、低可行性**一侧，**Human-in-the-loop** 居中，**Software 2.0** 更偏**低影响、高可行性**。这些自主系统可行性低的原因之一，就是**正确性变得非常重要**。来源 **@DrLaurenOR**。
## 7. 使用测试工具，但不要追逐覆盖率

![Use testing tools, but don't chase coverage.](slides/13_use_tools_dont_chase_coverage.webp)

这种心态对测试和质量保障意味着：**会使用测试工具，但不追求对代码的完全覆盖。**

![Use pytest to test Python code.](slides/14_pytest.webp)

**pytest 是测试 Python 代码的标准工具**，实现和接口都很 Pythonic，并有很多强大功能：

- **Separate suites**：用 mark 建立**独立的测试套件**
- **Shared resources across tests**：在测试之间**共享资源**
- **Run parametrized variations of a test**：对一个测试运行**参数化的多种变体**

屏幕底部终端：

```text
platform linux -- Python 3.7.13, pytest-7.1.1, pluggy-1.0.0
rootdir: /home/charles/fsdl/fsdl-text-recognizer-2022, configfile: pyproject.toml
plugins: cov-3.0.0, anyio-3.6.1, typeguard-2.13.3
collected 6 items / 2 deselected / 4 selected

app_gradio/tests/test_app.py .
text_recognizer/lit_models/util.py .
text_recognizer/tests/test_lit_paragraph_text_recognizer.py .
```

![Build trust in docs with doctests. NumPy 示例](slides/15_doctests.webp)

除了写其他语言里常见的独立测试套件，Python 还有一个好用的内置工具 **doctest**，用来**测试 docstring 里的代码**。屏幕：

- Pure text docs can't be checked for correctness automatically, so they are hard to maintain or trust.
- Python has a nice module, doctests, for checking code in documentation, preventing rot.

纯文本文档**无法自动检查正确性**，所以难维护、难信任；doctest 能检查文档中的代码，**防止文档腐化**，从而**建立对文档内容的信任**，也让文档更易维护。

屏幕上的 NumPy 示例（节选）：

```python
>>> np.dot(3, 4)
12

Neither argument is complex-conjugated:

>>> np.dot([2j, 3j], [2j, 3j])
(-13+0j)

For 2-D arrays it is the matrix product:

>>> a = [[1, 0], [0, 1]]
>>> b = [[4, 1], [2, 2]]
>>> np.dot(a, b)
array([[4, 1],
       [2, 2]])

>>> a = np.arange(3*4*5*6).reshape((3,4,5,6))
>>> b = np.arange(3*4*5*6)[::-1].reshape((5,4,6,3))
>>> np.dot(a, b)[2,3,2,1,2,2]
499128
>>> sum(a[2,3,2,:] * b[1,2,:,2])
499128
```

![Enrich tests and documentation with tested notebooks.](slides/16_notebooks.webp)

doctest 很好，但有局限：它围绕**能在终端里运行的代码片段**，只能展示终端能轻松显示的东西。**notebook** 则能展示**图表、图像、网页**等富媒体，并与代码执行和文本交错。例如课程的数据处理代码里有一些 notebook，用图表和图像解释数据处理中的选择。问题是 **notebook 很难测试**。

屏幕的“便宜而粗糙”的方案：**Cheap and dirty solution: add some asserts and use nbformat to run the notebooks.** 也就是确保 notebook **能端到端运行**，加入一些 `assert` 语句，用 **nbformat** 运行 notebook，并在失败时标记出来。

右侧是 **lab09_iam_arcana.ipynb**。其中单元格 `[31]`：

```python
%matplotlib inline

import matplotlib.pyplot as plt
import numpy as np

idx = 0
line_coords = iam.line_regions_by_id[fn.stem][idx]
im_arr = np.array(gmi)
im_arr[line_coords["y1"]:line_coords["y2"], line_coords["x1"]:line_coords["x2"]] += 100

plt.matshow(im_arr, cmap="Greys_r");
```

输出是一张 IAM 手写信件图像，并用浅色框标出一行。下面文字 **And we pull them out with a crop operation:**，单元格 `[32]`：

```python
line = gmi.crop(line_coords[point] for point in ["x1", "y1", "x2", "y2"])
line
```

输出是裁出的一行手写文字 “He said these concerned Mr. Weaver's …”。

![We recommend Codecov for checking test coverage.](slides/17_codecov.webp)

开始加入各种类型的测试、代码库变大之后，就需要工具记录**哪些代码被测试检查或“覆盖”**。通常按**代码行数**统计，有些工具粒度更细。推荐 **Codecov**，它会生成很好的可视化，可以下钻，也可以总览当前测试状态；屏幕上是一张 **COVERAGE SUNBURST** 旭日图，下方路径 **src / storage / query**。

屏幕要点：

- Coverage tools record which code is checked or "covered" by tests.
- Typically in terms of lines of code, but sometimes finer-grained.
- Helps you understand your tests.
- Can be incorporated into testing: reject commits that reduce …

覆盖率可以纳入测试流程，比如**不仅在测试失败时拒绝提交，也在覆盖率低于某个值或下降某个幅度时拒绝提交**。

![Friends don't let friends target test coverage. Charity Majors 推文](slides/18_dont_target_coverage.webp)

但课程**不建议这样做**。屏幕标题：**Friends don't let friends target test coverage.**（朋友不会让朋友去追求测试覆盖率目标。）

Charity Majors（@mipsytipsy）的推文：

> You will get 80% of the value with 20% of the effort you spend on your test suite.
>
> @carlhe presented a paper on this at @paperswelovemyc a few years ago. So it's not even just intuitively thus, there's actual research behind it. 🤷

时间 **1:50 PM · May 23, 2022**。

口播：个人经验、访谈，甚至一些已发表的研究都表明，**你写的测试里只有一小部分会产生大部分价值**。所以工程上正确的做法是，**把有限的工程精力花在影响最大的测试上，并确保它们质量非常高**。如果设定覆盖率目标，就会**为了达到覆盖率目标而写测试，不管质量如何**，结果**写测试和维护、处理这些低质量测试都要花更多精力**。

## 8. 使用 lint 工具，但要留逃生阀

![Use linting tools, but leave escape valves.](slides/19_linting_escape_valves.webp)

除了检查代码正确，还要用 **lint 工具检查代码是否干净**，但前提是**这些工具总要有逃生阀**（escape valves）。

![Clean code is of uniform and standard style.](slides/20_clean_code_uniform_standard.webp)

“代码干净”指的是**风格统一（uniform）且符合标准（standard）**。屏幕 **Why?**：

- Avoid "bike-shedding" arguments over style
- Cut down on noise in & size of diffs
- More welcoming to readers

配图文字：“Let's repaint the bike shed red this sprint.”（这周迭代把自行车棚重新漆成红色吧。）

- **统一风格**能避免在 PR 和代码评审里为风格争论、浪费工程时间（“自行车棚效应”）；也能**减少 diff 里无意义的噪声、缩小 diff**，从而提升版本控制的效用。这两点都让人更容易**肉眼阅读版本控制中的 diff**，也更容易**围绕 diff 构建自动化**。
- **标准风格**：在所在社区里采用通用风格。对开源仓库，这让**接受外部贡献更容易**；即使是闭源团队，新成员如果熟悉社区标准风格，**上手也更快**。

![We recommend black for Python auto-formatting.](slides/21_black.webp)

一致风格的一个方面是**代码格式一致**，比如空白字符。Python 的标准工具是 **black**。屏幕：

- Standard tool
- Highly opinionated with a narrow scope
- Fully automated

black **非常有主见**，但风格范围**相当窄**，专注于**可以完全自动化**的事情。它**不仅检测风格偏差，还会直接修复**。终端输出列出多行 `reformatted ../fsdl-text-recognizer-2022-labs/lab01/...` 等文件，结尾：

```text
All done! ✨ 🍰 ✨
19 files reformatted, 87 files left unchanged.
```

建议把它**集成到编辑器**和**自动化工作流**里，免得工程师自己动手改格式。

![We recommend flake8 for Python style.](slides/22_flake8.webp)

对**无法自动化**的风格问题，推荐 **flake8**。例如**缺少 docstring**：目前没有足够好的自动化工具能可靠地自动生成 docstring，需要工程师介入修复。flake8 最大的优点之一是**有大量扩展和插件**：

- Docstring style (flake8-docstrings)
- Docstring completeness (darglint)
- Type hinting (flake8-annotations)
- Security (flake8-bandit)
- Common bugs (flake8-bugbear)

屏幕右侧 flake8 输出示例：

```text
[flake8] F401 'collections.namedtuple' imported but unused (1, 1)
[flake8] F401 'collections.deque' imported but unused (1, 1)
[flake8] E302 expected 2 blank lines, found 1 (5, 1)
[flake8] D100 Missing docstring in public module (1, 1)
[flake8] D204 1 blank line required after class docstring (6, 1)
[flake8] D205 1 blank line required between summary line and description (6, 1)
[flake8] D400 First line should end with a period (6, 1)
```

![We recommend shellcheck to test shell scripts.](slides/23_shellcheck.webp)

上面覆盖 Python 代码。**ML 代码库里常常既有 Python 代码也有 shell 脚本**；shell 脚本很强大，但**坑很多**。**shellcheck 知道 bash 的各种怪异行为**，这些行为常常导致不明显的错误；它还会**解释为什么给出警告或错误**。它**运行很快**，可以集成进编辑器，形成紧密的编辑内循环；因为附带解释，往往**不用切出编辑器去 Google 或 Stack Overflow** 就能解决问题。

屏幕脚本 `notebook_test.sh`：

```bash
echo "Testing these notebooks: ${NOTEBOOKS}"
FAILURE=0
for NOTEBOOK in ${NOTEBOOKS[@]}
do
    # loop over notebooks, executing each one
    jupyter nbconvert --to notebook --ExecutePreprocessor.timeout=$MAX_RUNTIME --execute "$NOTEBOOK" | FAILURE=true
done

if [ "$FAILURE" = true ]; then
    echo "Notebook tests failed"
    exit 1
fi
echo "Notebook tests passed"
```

shellcheck 诊断：

```text
/tasks/notebook_test.sh 24 col 32 warning SC2128: Expanding an array without an index only gives the first element.
/tasks/notebook_test.sh 26 col 17 error SC2068: Double quote array expansions to avoid re-splitting elements.
/tasks/notebook_test.sh 29 col 10 info SC2086: Modification of FAILURE is local (to subshell caused by pipeline).
/tasks/notebook_test.sh 32 col 7 info SC2031: FAILURE was modified in a subshell. That change might be lost.
```

![Caveat: pedantic enforcement of style is obnoxious.](slides/24_pedantic_style.webp)

这些工具很好，统一风格也重要，但**死板地强制风格会适得其反**。Charles 在 GitHub 上搜索了 “placate”（安抚），找到**超过十万个**提交在说要“安抚”这类自动风格检查工具，这些提交都透着工程师的挫败感——他们花在这上面的时间本不想花。屏幕截图写着 **Showing 127,285 available commit results**，下方说明 **Search results for "placate" on GitHub, 2022**。可见提交包括 “Placate clang-tidy”、“placate shellcheck”、“updated code to placate Warnings”、“placate flake8”、“Placate flake8 is the best rhyme!”、“base64: Move some tests into a separate function, placating clippy”、“mypy.4v: put comment on separate line to placate dumb parsers.” 等。

为避免风格和 lint 带来的挫败，建议：

- **filtering rules down to the minimal style that achieves goals**：把规则缩减到**能达成目标的最小风格集合**——符合标准、避免争论、保持版本控制历史干净。
- **"opt-in" application of rules, growing coverage over time, especially for existing codebases**：**默认不启用**，而是按需**选择加入**，对特定文件加上特定规则，再**逐步扩大覆盖**。这对已有代码库尤其重要，因为那里可能有**成千上万行**代码需要修改才能满足规则。

## 9. 永远在做自动化

![Always be automating.](slides/25_always_automating.webp)

要充分利用测试和 lint 的做法，就要在开发流程中**尽可能拥抱自动化**。

![Automate these tasks and connect to your cloud VCS.](slides/26_automate_connect_vcs.webp)

前面讲的测试和 lint 任务都应该**自动化，并连接到云端版本控制系统**，在云上或开发环境之外运行。屏幕的好处：

- **connection to VCS state reduces friction when reproducing errors**：和版本控制状态关联，**复现或理解错误时摩擦更小**。
- **run tests automatically, in parallel to other dev work**：在开发环境之外运行，就能**与其他开发工作并行**。可以启动可能要 **10 或 20 分钟**的测试，这段时间去回 Slack 消息或做别的事。

![Popular OSS repos have best practices in place. PyTorch 的 workflows](slides/27_oss_repos_practices.webp)

学习自动化最佳实践的好地方是**流行的开源仓库**。Charles 看了 **PyTorch** 的 GitHub 仓库，发现里面有大量自动化 workflow，而且遵循一些很好的做法：

- **Code-related tasks up to 10 min on push/pull.**：每次 push 和 pull 时自动运行，主要是**与代码相关、耗时少于 10 分钟**的任务，比如 lint 和较快的测试。
- **Other tasks and any tasks >10 min on a schedule.**：与代码不直接相关的任务（比如检查依赖），以及**运行超过 10 分钟**的代码相关任务，**按计划定时运行**。例如**关闭过期 PR**是定时任务，因为它与代码无关；PyTorch 还有一套**要跑好几个小时**的周期性测试，不想每次 push/pull 都跑。

截图中的 workflow 列表包括 Close stale pull requests、Update viable/strict、Update S3 HTML indices for download.pytorch…、periodic 等。

![We recommend GitHub Actions for general automation.](slides/28_github_actions.webp)

PyTorch 用的、课程也推荐的工具是 **GitHub Actions**：

- Ties automation directly to VCS（把自动化直接绑定到版本控制）
- Powerful, flexible, performant（强大、灵活、性能好）
- Easy to use（易用）：Well-documented（文档好）；"Just" a YAML file（只是一个 YAML 文件）；Large open source community（开源社区大）
- Other options: pre-commit.ci, CircleCI, Jenkins

口播补充它有**慷慨的免费额度**；因为这些优点，开源社区大量采用它，社区贡献了很多 GitHub Actions，可能已经自动化了你想要的流程。其他选项 pre-commit.ci、CircleCI、Jenkins 也都很好用，但**过去几年 GitHub Actions 似乎赢得了开源社区的心**。配图文字：“This could've been a GitHub Action” is the new “this could've been an email”. 来源 **@HamelHusain**。

![We recommend pre-commit to enforce hygiene checks.](slides/29_precommit.webp)

云端自动化保证测试和 lint 在代码发布或合并进 main 之前运行，但为了让版本控制历史尽量干净，还希望**在本地、提交之前**也能运行。推荐 **pre-commit**：

- Use it to run formatting, linting, etc. on every commit
- Keep total runtime to a few seconds, or you'll discourage commits
- Easy to run locally
- Easy to automate with GitHub Actions
- Separates linting tool env from development env

它非常灵活，能在提交前自动运行各种工具。但**总运行时间要控制在几秒**，否则会**让工程师不愿意提交**，可能导致工作丢失。它把 lint 工具的环境与开发环境分开，因此本地运行很容易，也避免很多麻烦的工具和系统管理问题。

屏幕终端 `~/fsdl/fsdl-text-recognizer-2022$ pre-commit run --all`：

```text
trim trailing whitespace.................................................Passed
check toml...............................................................Passed
check yaml...............................................................Passed
check json...............................................................Passed
check for merge conflicts................................................Passed
check for added large files..............................................Passed
debug statements (python)................................................Pass
detect private key.......................................................Pass
black....................................................................Pass
flake8...................................................................Pass
shellcheck...............................................................Pass
mypy (training)..........................................................Pass
mypy (text_recognizer)...................................................Pass
```

![Automation is a productivity enhancer.](slides/30_automation_productivity.webp)

用自动化保证软件质量和完整性是**巨大的生产力提升**，而且**比 CI/CD 更广**（GitHub Actions 这类工具常被称为 CI/CD）。屏幕：

- avoids context switching：任务完全自动运行，就不用切换上下文、回忆运行工具所需的命令行参数。
- surfaces issues early：比手动运行**更早暴露问题**。
- is a force multiplier for small teams：对**不能靠堆工程师时间解决问题的小团队**是巨大的力量倍增器。
- is better documented by default：用来自动化流程的脚本或产物本身就是流程的**文档**，有人手动操作时可以参考。

配图文字：“What is my purpose?” “You butter the pancakes.”

![Caveat: automation requires really knowing your tools.](slides/31_caveat_know_tools.webp)

一个例外：**全面拥抱自动化需要真正了解你的工具。** 屏幕：

- Knowing Docker well enough to use it is not the same as knowing Docker well enough to automate it.
- Bad automation, like bad tests, takes more time than it saves.
- Organizationally, they're a good task for senior engineers.

**会用 Docker 不等于会把 Docker 自动化。****糟糕的自动化和糟糕的测试一样，浪费的时间比节省的多。** 从组织角度，自动化很适合**高级工程师**：他们了解这些工具、对代码有所有权、能做自动化相关决策，也可以带初级工程师去实现。

## 10. 测试软件小结

![Summary：测试软件](slides/32_summary_testing_software.webp)

- **Automate tasks with GitHub Actions to reduce friction.**（用 GitHub Actions 自动化任务，减少开发摩擦。）
- **Use the standard Python toolkit for testing and cleaning your projects.**（用标准 Python 工具链测试和清理项目。）
- **Choose testing & linting practices with the 80/20 principle, velocity, and usability in mind.**（选择测试和 lint 做法时，考虑 80/20 原则、交付速度和可用性。）

## 11. 测试 ML 系统：难，但并非不可能

![章节页：01 Testing ML systems](slides/33_section_testing_ml.webp)

进入第二部分 **01 Testing ML systems**。

![本节要点：Testing ML is hard；低垂果实；生产测试但不要 YOLO](slides/34_keypoints_testing_ml.webp)

屏幕 **Key points in this section**：

- **Testing ML is hard, but not impossible.**
- **Stick with the low-hanging fruit to start:** expectation tests for data, memorization tests for training, regression tests for models.
- **Test in production, but don't YOLO.**

**FSDL Pancakes of Approval**：The ML Test Score；Great Expectations。

口播：测试 ML 很难，但如果**采用 ML 特有的编码实践，并先聚焦低垂果实**，就能测试 ML 代码。另外，测试机器学习意味着**在生产环境测试**，但这**不意味着可以随便发布坏代码，“交给上帝决定”**。

![Testing ML is hard, but not impossible.](slides/35_ml_hard_not_impossible.webp)

![In SWE, we compile source code into programs. In ML, training "compiles" data into model.](slides/36_compile_analogy.webp)

为什么测试 ML 难？很多测试实践是在**软件工程**里发展出来的。软件工程里，我们**把源代码编译成程序**：写源代码，编译器把它变成能接收输入、返回输出的程序。机器学习里，**训练在某种意义上把数据“编译”成模型**。屏幕：**All these components are harder to test**（所有这些组件都更难测试）。

- **数据**比源代码更庞大、更难理解。
- **训练**比编译更复杂、定义更不清晰、也更不成熟。
- **模型**的调试和检查工具比编译后的程序更差。

![ML is the Dark Souls of software testing.](slides/37_dark_souls.webp)

所以 **ML 是软件测试界的《黑暗之魂》（Dark Souls）**，一款出了名难的游戏。画面是 “YOU DIED”。

![But Souls games can be beaten. Let me solo her](slides/38_souls_can_be_beaten.webp)

但**难不代表不可能**。屏幕引用：

> “A player in Elden Ring named ‘Let me solo her’ has been soloing Malenia, one of the game's hardest bosses for players with nothing but a jar on his head and 2 katanas, and often without taking any damage. Recently he's been worshiped and has had art and figures made in his honor.”

在最新的魂系游戏 **Elden Ring** 里，一位叫 **“Let me solo her”** 的玩家**头上只戴着一个罐子**、手持两把武士刀，单挑击败了游戏里最难的 boss 之一 Malenia，而且常常不受伤。如果测试 ML 代码是软件测试的黑暗之魂，那么**通过练习和正确的技术，你也能成为软件测试界的 “Let me solo her”**。

![We'll focus mostly on "smoke" tests.](slides/39_smoke_tests.webp)

因此这一部分的建议**主要聚焦“冒烟测试”（smoke tests）**：它们能告诉你**哪里着火了**，并帮助解决问题。屏幕梗图文字：“IT'S NOT FINE, AND YOU HAVE A RESPONSIBILITY TO ACT.”。这些测试**容易实现，但仍然有效**，属于能带来 **80%** 价值的那 **20%** 测试。
## 12. 测试数据：expectation testing

![Use expectation testing on data.](slides/40_expectation_testing_data.webp)

对数据，推荐的冒烟测试是 **expectation testing（期望测试）**。

![To start: test data by checking basic properties.](slides/41_basic_properties.webp)

屏幕 **To start: test data by checking basic properties.**：

- Check that simple properties hold: express "expectations".
- Start small and grow slowly.
- Only test things that are worth raising alarms over:
  - "Heights are between 4 and 8 feet" → "between 2 and 10 feet" or "not negative and less than 30 feet"
  - "Exactly these columns are present" → "At least" or "At most"

通过检查**基本属性**来测试数据，把对数据的期望表达出来，比如**这一列没有空值**、**完成日期晚于开始日期**。要**从小开始**，只检查少数属性，**慢慢增加**；并且**只测试值得报警、值得通知别人、值得叫人来处理的事情**。

例如你可能想说“人的身高在 **4 到 8 英尺**之间”，但实际上有人身高在 **2 到 10 英尺**之间，所以要**放宽期望以避免误报**。甚至可以说“**非负且小于 30 英尺**”，这能抓住有人**不小心用英寸输入身高**的情况，但不会对身高的统计分布表达很强的期望。类似地，“**恰好这些列存在**”可以放宽成“**至少**”或“**至多**”。

![We recommend great_expectations for data testing.](slides/42_great_expectations.webp)

可以用 pytest 之类的工具自己搭期望测试，但这里有足够多的特殊性，也有足够好的工具，值得用别的。推荐 **great_expectations**，因为它会**自动生成数据文档和数据质量报告**，并内置为期望测试设计的**日志与告警**。屏幕流程：左侧 **Your data assets: database tables, flat files, dataframes...** → 中间 **Data validation with Great Expectations** → 右侧三个输出：**High quality data in your data products**、**Data documentation & data quality reports**、**Logging & alerting**。来源 **@expectgreatdata**。

![We recommend the MadeWithML tutorial.](slides/43_madewithml_tutorial.webp)

本周的 lab 会讲这些工具。想了解 great_expectations，推荐 **Goku Mohandas** 的 **MadeWithML** 教程。屏幕链接 **https://github.com/GokuMohandas/testing-ml**（屏幕右侧截断，按课程页补全），来源 **@GokuMohandas**。

右侧 **Expectations** 代码（按屏幕可见内容）：

```python
# Presence of specific features
df.expect_table_columns_to_match_ordered_list(
    column_list=["id", "created_on", "title", "description", "tag"],
)

# Unique combinations of features (detect data leaks!)
df.expect_compound_columns_to_be_unique(column_list=["title", "description"])

# Missing values
df.expect_column_values_to_not_be_null(column="tag")

# Unique values
df.expect_column_values_to_be_unique(column="id")

# Type adherence
df.expect_column_values_to_be_of_type(column="title", type_="str")

# List (categorical) / range (continuous) of allowed values
tags = ["computer-vision", "graph-learning", "reinforcement-learning",
        "natural-language-processing", "mlops", "time-series"]
df.expect_column_values_to_be_in_set(column="tag", value_set=tags)
```

左侧 **Documentation** 说明：用 CLI 创建期望时，Great Expectations 会自动生成文档，帮助团队保存信息，说明对整个数据集和其中特征的验证运行。

![Moving forward: stay close to your data.](slides/44_close_to_data.webp)

宽松的期望测试是测试数据流水线的好起点。往前走，**头号建议是尽可能贴近你的数据**。屏幕标题 **Moving forward: stay close to your data.**，从上到下是**离模型开发团队从最远到最近**的数据标注方式：

1. **Benchmark dataset or external annotation team only.**（只用基准数据集或外部标注团队。）学术界常用基准数据集，工业界常用外部标注团队；这时很多**通过亲手查看和使用数据才能获得的细节**不会进入组织。
2. **Model devs annotate data ad hoc at the start of the project.**（项目开始时模型开发者临时标注一些数据。）尤其是没有外部基准数据集、或还没有预算请外部标注团队时，这是一种改进；但如果项目初期的模型开发者离开、新开发者加入，**这些知识会被稀释**。
3. **Internal annotation team. Regular information flow with model devs.**（内部标注团队，与模型开发者保持定期信息流动。）比如站会、同步会或文档交换。
4. **Regular on-call rotation where model devs annotate data.**（模型开发者定期轮值标注数据。）这可能是**最佳实践**，Charles 看到 **Shreya Shankar** 在 Twitter 上推荐过（来源 **@sh_reya**）。最好标注**新鲜数据**，让所有开发模型的团队成员都了解数据，**建立对数据的直觉和专业理解**。

## 13. 测试训练：memorization testing

![Use memorization testing on training.](slides/45_memorization_section.webp)

测试训练代码，用 **memorization testing（记忆测试）**。

![As a smoke test of training, confirm memorization.](slides/46_memorization_smoke_test.webp)

**记忆是最简单的学习形式**（Memorization is the simplest form of learning）。深度神经网络非常擅长记忆数据，所以**检查模型能否“记住”完整数据集中非常小的一部分**，是训练的好冒烟测试。屏幕：**Train the model to "memorize" a very small fraction of the full dataset.** 图中左边是一个二维分类的决策边界，右边是一长条数据集，其中只有一小块深色部分被拿来记忆。

![If the model can't memorize, something is very wrong.](slides/47_cant_memorize.webp)

**如果模型记不住，那肯定出了大问题。** 屏幕：

- Only gross issues with training will show up.
  - Shuffled labels, busted gradients, (some) numerical issues
- Incorporate these tests into end-to-end model deployment testing.
- Include runtime in test, because regressions there can mean bugs
- `--overfit_batches`

这个测试**只会暴露训练中非常严重的问题**，比如**梯度计算不正确**、**数值问题**、**标签被打乱**；模型和数据中的**细微 bug 不会显现**。但可以**把运行时间纳入测试**来扩大覆盖：统计**墙钟时间**能抓住性能退化；统计**达到某个损失阈值所需的步数或 epoch 数**，能抓住一些让学习变难但并非不可能的小问题。**PyTorch Lightning** 的 **`--overfit_batches`** 功能可以快速实现这种记忆测试。设计得当时，还可以把这些测试纳入**端到端的模型部署测试**，确认模型在训练中记住的数据，在生产中也能正确响应。

![Tune memorization tests to run quickly.](slides/48_tune_memorization_fast.webp)

记忆测试要**调到能快速运行**，这样才能尽可能频繁地跑。如果能压到 **10 分钟以内**，也许就能在**每个 PR 或每次 push** 时运行。这是课程为 2022 版更新时做过的工作。屏幕按顺序：

1. **Buy faster machines**（买更快的机器）
2. **Reduce dataset size**（减小数据集）
3. **Turn off regularization**（关闭正则化）
4. **Reduce model size**（减小模型）
5. **Remove expensive components**（移除昂贵组件）

最简单的是买更快的机器；如果已经是最快的机器或没有预算，就先把要记忆的数据量**减小到训练时使用的 batch size**。再往下减小，就**离想测试的训练过程越来越远**——沿列表往下，会**离真正测试的东西越来越远，但测试跑得更快**。接下来很有效的一步是**关闭正则化**：正则化本来就是为了减少过拟合，而记忆本身就是一种过拟合，所以可以**关闭 dropout、关闭数据增强**。还可以**在不改变架构的前提下减小模型**：减少层数、减小层宽，但保留所有组件。还不够的话，就**移除最昂贵的组件**。最后会得到**一组记忆测试**，它们与生产训练的接近程度不同，可以**在不同时间尺度上运行**。

右侧是课程文章截图 **Data Augmentation and Overfitting**（Charles Frye），副标题 **Confirming Difference in Overfitting Training Behavior With and Without Augmentation and DropOut**，图 **train/loss vs time**，横轴 **Time (minutes)**，刻度 **50、100、150、200**，纵轴刻度 **0.01、0.1**，图例包括有/无 dropout、有/无数据增强的几条曲线。

![Moving forward: rerun old training jobs with new code?](slides/49_rerun_old_jobs.webp)

想从记忆这种冒烟测试往前走，常见建议是**用新代码重跑旧的训练任务**。屏幕：

- Run nightly or weekly, not on push!
- Puts you on the hook for backwards compatibility
- Expensive, no matter how you do it:
  - CircleCI has GPU runners, but only in the enterprise-level plan, which is >$24k a year.
  - GitHub Actions for now requires you to self-host, meaning you're about doubling training spend.

口播：如果训练任务要跑**好几天**，这不仅**不可能每次 push 都跑，大概连每晚都跑不了**。而且它让你**必须保持向后兼容**。无论怎么做都很贵：CircleCI 有 GPU runner，但**只在企业级套餐**里提供，**每年至少 24,000 美元**，Charles 见过在 CircleCI 上跑 GPU 的很大账单；GitHub Actions 目前**没有 GPU runner**，需要**自己托管**（虽然加入 GPU runner 在路线图上），这意味着**训练开销大概翻倍**：要么加一台机器重跑训练，要么增加云预算。而**这些花费只用于测试代码**，和真正要交付的模型没有关系。

右侧价格卡：**CLOUD / Scale / Enterprise-level confidence and support for teams who deliver. / Starting at $2,000 per month**，按钮 **Contact Us**；下方列出 Power、Flexibility 等特性。

![Better: regularly train with new data.](slides/50_regularly_train_new_data.webp)

更好的做法是**定期用生产中进来的新数据训练**，以此来测试训练。屏幕飞轮：**More users → More data → Better model → More users**。

- Still expensive, but now you're spending on model dev, not testing.
- It also requires a data flywheel and prod monitoring tools.
- We'll return to this in monitoring and continual learning lecture.

这仍然贵，因为训练比以前多，但**这笔训练开销花在模型开发上，而不是代码测试上**，更容易说得通。这需要第 1 讲讲过的**数据飞轮**，以及**生产监控工具**等，会在监控与持续学习那一讲再讲。

## 14. 测试模型：改造回归测试

![Adapt regression testing for models.](slides/51_regression_testing_section.webp)

最后，测试模型：**改造回归测试（regression testing）用于模型**。

![Models are functions, so test them like functions.](slides/52_models_are_functions.webp)

最基本地，**模型本质上是函数**，所以可以**像测试函数一样测试模型**：输入进去，产生输出，对特定输入写下应该得到的输出，然后测试。屏幕上再次出现文本识别器测试：

```python
def _test_paragraph_text_recognizer(image_filename, expected_text, text_recognizer):
    """Test ParagraphTextRecognizer on 1 image."""
    predicted_text = text_recognizer.predict(image_filename)
    error_msg = f"predicted text does not match expected for {image_filename.name}"
    assert predicted_text == expected_text, error_msg
```

- **Easiest for classification and other tasks with simple output**（对分类和其他输出简单的任务最容易。）
- **Even for structured outputs, you can use these to check for differences between model-in-training and model-in-prod.**（即使是结构化输出，也可以用它们检查训练中的模型和生产中的模型之间的差异。）

如果输出很复杂，比如返回文本的文本识别器，这类测试往往**很脆弱（flaky）、难维护**。

![Use the loss to build documented regression test suites out of your data.](slides/53_loss_documented_suites.webp)

更好的做法仍然相对直接：**利用损失和指标的值，从训练数据和生产数据中构建有文档记录的回归测试套件。**

![Test-driven development is a paradigm for testing.](slides/54_tdd_paradigm.webp)

Charles 喜欢从**测试驱动开发（TDD）**的角度来看。TDD 的流程是：**先写测试**，因为还没写被测代码，测试会失败；然后**写代码直到通过测试**。屏幕 TDD 循环：**Write Test → Test Fails → Write Code → Test Passes**。这很容易套用到模型测试上，因为某种意义上我们**已经在这么做**。

![Think of the loss as a "fuzzy" test signal.](slides/55_fuzzy_test_signal.webp)

- **Treat the loss as "how badly this test was failed".**（把损失看作“这个测试失败得有多严重”。）
- **During training, our model changes to do better on the test.**（训练中模型不断变化，以便在测试上做得更好。）
- **Model stops changing once it passes the tests well enough.**（模型在足够好地通过测试后就停止变化。）
- **Conclusion: gradient descent is test-driven development**

损失不像普通测试那样只告诉你通过或失败，而是告诉你**在这个特定输入上离预期输出差了多少**。和 TDD 一样，这是在“写代码”过程之前就写好的测试；训练中模型为了在这些测试上做得更好而变化，足够好之后就停止。所以**梯度下降在某种意义上已经是测试驱动开发**，这也许能解释 **Karpathy** 那句话：**梯度下降写出的代码比我好**。

但梯度下降是 TDD，**不代表模型测试就完成了**：损失和其他指标告诉我们**失败了**，却**不给出可操作的洞见或解决办法**。

![Collect up high-loss examples.](slides/56_high_loss_examples.webp)

最简单、最通用的例子：**找出验证集、测试集或生产数据中损失最高的数据点，把它们放进一个标记为 "hard" 的套件。**

- Find the data points with highest loss and put them in a suite labeled "hard".
- But note that problem could be in the model or it could be in the data!

问题**不一定在模型里**：找高损失样本能揭示模型学到了什么，**也会揭示数据问题，比如错误标签**。所以这不仅测试模型，**也测试数据**。

右侧图来自 https://arxiv.org/abs/1912.05283：

- **Fig. 1. Mislabelled instances in the CIFAR-100 training set, with corresponding label and index of the image in the data set.**：`cloud, 24909`、`camel, 31377`、`crab, 6093`、`motorcycle, 48760`
- **Fig. 2. Mislabelled instances in the Fashion-MNIST training set.**：`pullover, 42018`、`coat, 33982`、`pullover, 49751`、`shirt, 45592`

![Aggregate individual failures into named suites.](slides/57_named_suites.webp)

然后**把观察到的单个失败聚合成针对特定失败类型的命名套件**。例子来自自动驾驶中的**行人检测**任务，展示的是**没有检测到行人**的错误。左侧 **Test-val set errors (no pedestrian detected)**，右侧 **Train-val set errors (no pedestrian detected)**。可以看到同类型失败重复出现：

- **Shadow**：两个例子里行人被阴影遮住而看不见。
- **Reflections**：两个例子里挡风玻璃反光让行人更难看见。
- **Nighttime**：一些例子来自夜间场景。

把这些收集起来，建立带该标签的数据集，当作**测试套件来驱动模型开发决策**。如果模型开发团队和标注团队之间已经有联系，把这些纳入工作流会容易得多。屏幕底部：**This is the ML version of "regression tests".** 回归测试就是**把生产中观察到的 bug 加入测试套件，确保它们不再出现**。

![Automate discovery with Domino.](slides/58_domino.webp)

上面的过程很**手工**，但未来有望自动化。最近一篇论文提出 **Domino**，它用**大得多的跨模态嵌入模型**（也就是基础模型）来理解一个较小的模型——比如只检测鸟或行人的专用模型——**在图像上犯了哪类错误**。屏幕图示：

- **Evaluation Setting**：**Task: Determine if the image contains a bird**；**Correlation: The presence of a bird is correlated with a blue sky**；**Data:** 图像 X 与标签 Y（1/0）
- **Domino**：① **Embed with cross-modal embeddings**（Input Encoder、Text Encoder）；② **Slice with error-aware mixture model**；③ **Explain errors with natural language**，示例解释 **skies without birds**
- **Cross-Modal Representation Space**：标出 bird、dog、cloud、sky、beach，以及一个 **error slice**

链接 **https://arxiv.org/abs/2203.14960**。

![For more ways to test models, see CheckList.](slides/59_checklist.webp)

模型越成熟，对模型行为和数据理解越深，就可以开始测试模型的更多特性。更多模型测试方法，尤其是 NLP，见 **CheckList** 论文，它讨论了模型的**行为测试**。链接 **https://arxiv.org/abs/2005.04118**。

屏幕汇总表：

| Capability | Min Func Test | INV | Directional |
| --- | --- | --- | --- |
| Vocabulary | Fail. rate=15.0% | 16.2% | 34.6% |
| NER | 0.0% | 20.8% | N/A |
| Negation | 76.4% | N/A | N/A |

| 测试 | 用例 | Expected | Predicted | Pass? | Failure rate |
| --- | --- | --- | --- | --- | --- |
| **A** Testing Negation with *MFT*（Labels: negative, positive, neutral），Template: I {NEGATION} (POS_VERB) the {THING}. | I can't say I recommend the food. | neg | pos | ❌ | |
| | I didn't love the flight. | neg | neutral | ❌ | 76.4% |
| **B** Testing NER with *INV*（Same pred. (inv) after removals / additions） | @AmericanAir thank you we got on a different flight to [Chicago → Dallas]. | inv | pos → neutral | ❌ | |
| | @VirginAmerica I can't lose my luggage, moving to [Brazil → Turkey] soon, ugh. | inv | neg → neg | ❌ | 20.8% |
| **C** Testing Vocabulary with *DIR*（Sentiment monotonic decreasing (↓)） | @AmericanAir service wasn't great. You are lame. | ↓ | neg → neutral | ❌ | |
| | @JetBlue why won't YOU help them?! Ugh. I dread you. | ↓ | neg → neutral | ❌ | 34.6% |

## 15. 在生产环境测试，但不要 YOLO

![Test in production, but don't YOLO.](slides/60_test_in_production.webp)

除了在开发环境测试数据、训练和模型，还要**在生产环境测试**。

![Especially for ML models, production environments differ from development.](slides/61_prod_differs_dev.webp)

原因是**生产环境与开发环境不同**，对复杂软件系统来说，ML 之外也是如此。**Honeycomb 的 Charity Majors** 一直在这个理由上大力倡导在生产环境测试。屏幕推文：

> There is no, has never been, and will never be any environment that looks just like prod.
>
> 🌸Only production is production.🌸
> Test in prod or live a lie.

下面 Steven Bower（@raggylugthumps · Sep 18）问：

> @mipsytipsy Hard disagree.. the question should be, "how do o create environments that look just like prod so we can test there".. and try to tell this to any regulator..

时间 **10:37 PM · Sep 22, 2020 · Twitter Web App**。

这对 ML 模型**尤其如此**，因为**数据是生产环境和开发环境的重要组成部分**，而很难保证两者接近。所以解决方案是**在生产环境运行测试**。屏幕底部：**The solution is to run tests in production.**

![Test-in-prod means monitoring for errors in prod and fixing them quickly.](slides/62_monitoring_fix_quickly.webp)

但**在生产环境测试不等于只在生产环境测试**。它意味着**监控生产中的错误，并快速修复**。屏幕引用《Designing Machine Learning Systems》作者 **Chip Huyen**（@chipro）的推文：

> Deploying ML systems isn't just about getting ML systems to the end-users.
>
> It's about building an infrastructure so the team can be quickly alerted when something goes wrong, figure out what went wrong, test in production, roll-out/rollback updates.
>
> It's fun!
>
> (6/6)

时间 **7:40 AM · Sep 29, 2020 · Twitter Web App**。

屏幕底部：**It reduces pressure on other kinds of testing, but does not replace them.**（它减轻了其他测试的压力，但**不能替代**它们。）

![Safely testing in prod requires tooling to monitor prod, & much of that tooling is new.](slides/63_tooling_new.webp)

要安全、有效、顺手地做到这一点，需要**监控生产的工具**，而其中很多工具**相当新**，尤其是能处理 ML 所需的那类生产监控的工具。屏幕 logo：**DVC**、**LaunchDarkly**、**DATADOG**、**honeycomb**、**GANTRY**、**SENTRY**、**Prometheus**。这些会在**监控与持续学习**那一讲一起讲。
## 16. ML 测试小结与 ML Test Score

![Summary：ML 测试](slides/64_summary_ml_testing.webp)

- **Focus on low-hanging fruit and "smoke" tests for ML.**
  - Expectation tests for data
  - Memorization tests for training
  - Regression tests for models

![Eventually mature into (something like) the ML Test Score.](slides/65_mature_ml_test_score.webp)

当代码库和团队成熟之后呢？组织成熟 ML 代码库测试的一个很好的评分标准是 **ML Test Score**。

![The ML Test Score is a strict rubric for ML test quality.](slides/66_ml_test_score_rubric.webp)

ML Test Score 出自 **Google Research**，是一个**非常严格**的 ML 测试质量评分标准，包括**数据、模型、训练基础设施和生产监控**的测试，与前面的建议有重叠，但**更进一步**。链接 **https://research.google/pubs/pub46555/**。

| Table I：七项数据测试 | Table II：七项模型测试 |
| --- | --- |
| 1 Feature expectations are captured in a schema. | 1 Model specs are reviewed and submitted. |
| 2 All features are beneficial. | 2 Offline and online metrics correlate. |
| 3 No feature's cost is too much. | 3 All hyperparameters have been tuned. |
| 4 Features adhere to meta-level requirements. | 4 The impact of model staleness is known. |
| 5 The data pipeline has appropriate privacy controls. | 5 A simpler model is not better. |
| 6 New features can be added quickly. | 6 Model quality is sufficient on important data slices. |
| 7 All input feature code is tested. | 7 The model is tested for considerations of inclusion. |

| Table III：ML 基础设施测试 | Table IV：七项监控测试 |
| --- | --- |
| 1 Training is reproducible. | 1 Dependency changes result in notification. |
| 2 Model specs are unit tested. | 2 Data invariants hold for inputs. |
| 3 The ML pipeline is Integration tested. | 3 Training and serving are not skewed. |
| 4 Model quality is validated before serving. | 4 Models are not too stale. |
| 5 The model is debuggable. | 5 Models are numerically stable. |
| 6 Models are canaried before serving. | 6 Computing performance has not regressed. |
| 7 Serving models can be rolled back. | 7 Prediction quality has not regressed. |

![How does our Text Recognizer do? 评分标准上的标注](slides/67_text_recognizer_rubric.webp)

维护和自动化所有这些测试**非常昂贵**，但对**高风险或大规模**的 ML 系统可能值得。课程并没有用 ML Test Score 来设计文本识别器代码库，但可以**对照它检查已经实现了什么**。其中一些建议对这个模型不适用，例如有些数据测试是围绕传统机器学习的**表格数据**，而不是深度学习；但里面仍有很多很好的建议。

图例：**一张煎饼 = Yes, manual & discoverable**（已做到，手动且可发现）；**一叠煎饼 = Yes, automated**（已做到，自动化）；**红色箭头 = Top priorities**（最高优先级）。

- **数据测试**：红色箭头指向第 1、6 项；第 2、3、5 项被划掉（不适用）；第 6 项旁有一张煎饼。
- **模型测试**：第 1、2 项旁各有一张煎饼，第 4 项旁有一张煎饼；红色箭头指向第 5、6、7 项。
- **基础设施测试**：第 1–4 项和第 6 项旁有煎饼；第 5、7 项没有标记。
- **监控测试**：第 1 项被划掉；第 2 项旁有一叠煎饼，第 6 项旁有一张煎饼；红色箭头指向第 4、5 项。

你可能会惊讶每个类别只满足了少数几条，但这是因为**这个评分标准非常严格**。

![How does our Text Recognizer do? 与 Google 团队的对比柱状图](slides/68_text_recognizer_google_chart.webp)

论文还给出了 **Google 内部 ML 团队**在这个评分标准上的数据。图注：**Figure 4. Average scores for interviewed teams. These graphs display the average score for each test across the 36 systems we examined.** 四张柱状图的纵轴是 **Average score**，刻度 **0.0、0.2、0.4、0.6、0.8、1.0**；FSDL 在每张图最后一根 **Average across all** 柱附近放了煎饼标记，表示文本识别器的得分。

| 图 | 横轴类别（从左到右） | FSDL 煎饼的位置 |
| --- | --- | --- |
| **Feature Tests** | feature distributions, feature benefits, feature costs, feature policies, data privacy, new feature time, test feature creation, Average across all | 煎饼位于最后一根柱上，在 **0.2** 与 **0.4** 之间，约 **0.25**；Google 各项大约在 **0.2–0.55** 之间 |
| **Model Tests** | model code review, offline online metrics, tune hyperparameters, model staleness, baseline model, quality on slices, inclusiveness, Average across all | 煎饼位于最后一根柱上方，略高于 **0.4**，约 **0.45**；Google 各项大约在 **0.1–0.65** 之间 |
| **ML Infrastructure Tests** | training reproducibility, unit test model, integration test, quality before serving, debugger, canary before serving, serving model rollback, Average across all | 煎饼位于最后一根柱上方，约在 **0.6**；Google 各项大约在 **0.2–0.45** 之间 |
| **Production Monitoring** | monitor data dependencies, monitor data invariants, monitor train serving skew, monitor model staleness, monitor numerical stability, monitor performance regression, monitor quality regression, Average across all | 煎饼位于最后一根柱上方，在 **0.4** 与 **0.6** 之间，约 **0.5**；Google 各项大约在 **0.2–0.4** 之间 |

按 Charles 的说法，和这个标准比，**文本识别器大约处于中间**，对一个**没有 Google 规模资源**的团队来说**不算差**。

## 17. 排错模型：三步法与 Make it run

![章节页：02 Troubleshooting models](slides/69_section_troubleshooting.webp)

测试提醒我们有 bug，但要解决它们就得**排错**。ML 流水线中最需要排错、也最需要专门方法的部分是**模型排错**。

![本节要点：Make it run / Make it fast / Make it right](slides/70_keypoints_troubleshooting.webp)

本节的核心是排错模型的**三步法**：

- **"Make it run"** by avoiding common errors: shapes, OOM, numerics.（先让它跑起来：避免形状、内存不足、数值等常见错误。）
- **"Make it fast"** by profiling and removing bottlenecks.（再让它跑得快：profiling 并移除瓶颈。）
- **"Make it right"** by scaling model/data and sticking with proven architectures.（最后让它变对：扩展模型和数据，并坚持经过验证的架构。）

![Make it run.](slides/71_make_it_run.webp)

先看如何**让模型跑起来**。

![Only a small portion of ML bugs cause loud failure.](slides/72_loud_failure.webp)

幸运的是这一步相对容易，因为**只有一小部分 ML bug 会导致这里要处理的“大声失败”**。屏幕：

- Shape errors: Tensors don't match.
- Out-of-memory errors: Tensors don't fit on GPU.
- Numerical errors: Tensors have NaNs or infs.

![Shape errors when tensors don't match.](slides/73_shape_errors.webp)

**形状错误**发生在张量的形状与施加在其上的操作所期望的形状不一致时。屏幕建议：

- **Step through in a debugger (easier in PyTorch)**
- **Annotate shapes in code**

写 PyTorch 代码时，最好**记下你期望的张量形状**，像 FSDL 代码库那样**在代码里标注形状**，甚至**在调试器里逐步执行**，边走边检查形状。屏幕代码：

```python
_B, C, _H, _W = x.shape
if C == 1:
    x = x.repeat(1, 3, 1, 1)
x = self.resnet(x)  # (B, RESNET_DIM, _H // 32, _W // 32),
x = self.encoder_projection(x)  # (B, E, _H // 32, _W // 32),
```

![OOM errors when tensors don't fit on GPUs.](slides/74_oom_errors.webp)

另一个深度学习最常见的错误是**内存不足（OOM）**：把一个太大、放不进 GPU 的张量推上去。

屏幕列出的办法（前三个带 PyTorch Lightning 标志）：

- `--precision=16`
- `--auto_scale_batch_size`
- `--accumulate_grad_batches`
- Tensor parallelism
- Gradient checkpointing

口播：先确保用**训练能容忍的最低精度**，好的默认值是**半精度 / 16 位浮点**。常见原因是**一次在太大的 batch 上跑模型**，可以用 Lightning 的 **auto scale batch size** 选一个**尽量用满 GPU 内存但不超过**的 batch size。如果这个 batch 太小、得不到稳定的梯度，可以用**跨 batch 的梯度累积**，在 Lightning 里也很容易，得到与在大得多的 batch 上计算时相同的梯度。如果都不行，而且已经在显存最大的 GPU 上，就得考虑**张量并行**和**梯度检查点**这类手动技术。

右侧 Suhail（@Suhail）的推文：

> This is currently the bane of my existence:
> "RuntimeError: CUDA out of memory. Tried to allocate 220.00 MiB (GPU 0; 15.78 GiB total capacity; 13.16 GiB already allocated; 201.44 MiB free; 14.44 GiB reserved in total by PyTorch)"
>
> This must be an AI rite of passage.

时间 **5:41 PM · Jul 19, 2022 · Twitter Web App**。Charles 也说这算是深度学习工程的**必经之路**。

![Numerical errors when tensors go bad.](slides/75_numerical_errors.webp)

另一种导致崩溃的原因是**数值错误**：张量里出现 **NaN 或无穷大**。它们通常**最先出现在梯度里**：梯度爆炸或缩小到零，然后参数或激活值变成无穷或 NaN。屏幕右侧是 **DALL-E mini** 实验公开的梯度范数曲线，图注 **Gradient norms from DALL-E mini expe…**，可以看到一些**梯度尖峰**。

屏幕办法（前两个带 Lightning 标志）：

- `--track_grad_norm`：Lightning 可以**跟踪并记录梯度范数**，便于把它们和 NaN、无穷、训练崩溃的出现关联起来。
- `--precision=64`：一个好的调试步骤是**切换到双精度浮点**（Python 默认的 64 位浮点），看问题是否消失，以判断原因是**精度问题**还是**更根本的数值问题**。如果不消失，说明数值代码有问题，需要**找一个数值稳定的实现**作为基础，或应用误差分析技术。
- **Look into normalization tricks for your architecture**：最常见的原因之一是 **batch norm、layer norm** 等**归一化层**，DALL-E mini 的梯度尖峰就与此有关。要仔细检查，确保**按照对该数据类型和架构已被证明有效的方式**使用归一化。

## 18. Make it fast：性能反直觉，靠 profiling

![Make it fast.](slides/76_make_it_fast.webp)

模型能端到端运行、能正确计算梯度之后，下一步是**让它跑得快**。

![DNN performance is very counter-intuitive.](slides/77_dnn_performance_counterintuitive.webp)

这可能很棘手，因为**深度神经网络训练代码的性能非常反直觉**：

- **Typical Transformer layers spend more time in the MLP than they do in the attention.**：在典型超参数下，Transformer 层**花在普通 MLP 部分的时间比花在 attention 上的多**。右上图把一层画成 **layernorm → q k v → calculate attention score → o → mlp expansion → relu → mlp contraction → layernorm**，来源 **@kipperrii**。
- **Popular optimizers' states take up the majority of the GPU memory budget.**：如第 2 讲所见，对流行优化器来说，**光是保存优化器状态占用的 GPU 内存，就比模型参数、梯度或数据都多**。左图从上到下是 **Model Parameters**、**Gradients**、大块的 **Optimizer States**，再加 **Batch of data**。
- **num_workers=0** 时，时间条几乎全是深色的 **load data within training process**，只有一小段 **everything else**；**num_workers=1** 时，**await data** 变小，**everything else** 占大部分。屏幕：**Without parallelization, data loading can easily dwarf model forward, backward, and parameter update.** 没有仔细并行化时，**加载数据**这种看似无关紧要的部分，可能**远超**前向、反向和参数更新这些看似的性能瓶颈。

![So roll up your sleeves and dig in.](slides/78_profile.webp)

唯一的办法是**卷起袖子亲自动手，对代码做 profiling**。屏幕：

- 左：**A Public Dissection of a PyTorch Training Step**，作者 **Charles Frye**，**Last Updated: Jun 4, 2022**，链接 **https://wandb.me/trace-report**
- 右：**Making Deep Learning Go Brrrr From First Principles**，链接 **https://horace.io/brrr_intro.html**
- Lightning 标志 `--profiler`
- 底部：**More on profiling PyTorch code in the lab.**

lab 里会演示。好消息是，常常能找到**相对容易的提速点**，比如**只改普通 Python 代码**，而不改模型的任何组件。

## 19. Make it right：模型永远是错的，用规模解决

![Make it right.](slides/79_make_it_right.webp)

模型能运行、而且跑得快之后，就该**降低它在测试或生产数据上的损失**，也就是让它“变对”。

![Machine learning models are always wrong.](slides/80_models_always_wrong.webp)

软件工程的通常建议是 **make it run、make it right、make it fast**，为什么这里 **make it right 放在最后**？因为**机器学习模型永远是错的**。屏幕：

- Production performance is never perfect.
- If non-zero loss is a partial test failure, our tests are always partially failing.
- So it's never possible to "make it right".

**生产性能永远不完美**；如果把**非零损失**看作模型的**部分测试失败**，那测试**总是至少部分失败**，所以**永远不可能真正“make it right”**。

把性能放前面的另一个原因是：**可以用规模解决模型正确性的所有问题。**

![Solve all your problems with scale.](slides/81_scale.webp)

- **Overfitting?** Scale up data.（过拟合：生产损失远高于训练损失，**扩大数据**。）
- **Underfitting?** Scale up model.（欠拟合：训练损失降不到想要的程度，**扩大模型**。）
- **Distribution shift?** Scale up both.（分布偏移：训练和验证损失都低，但生产或测试损失很高，**两者都扩大**。）
- **Can't afford scale?** Finetune a model trained at scale.（负担不起规模？**微调一个在规模上训练过的模型**。）

右侧是 OpenAI 等人的**缩放定律**曲线，纵轴 **Test Loss**：

- **Compute**（PF-days, non-embedding）：拟合式 **L = (C_min/2.3 · 10^8)^(−0.050)**，横轴 **10^−9** 到 **10^1**，纵轴刻度 **2** 到 **7**
- **Dataset Size**（tokens）：**L = (D/5.4 · 10^13)^(−0.095)**，纵轴刻度 **2.7、3.0、3.3、3.6、3.9、4.2**
- **Parameters**（non-embedding）：**L = (N/8.8 · 10^13)^(−0.076)**

链接 **https://arxiv.org/abs/2001.08361**。口播：这些研究表明，规模带来的性能收益可以**在计算预算、数据集大小和参数量上被严格测量和预测**；生成这类缩放定律图是 **OpenAI 决定如何构建模型和运行训练**的工作流中的重要部分。

但**扩展要花钱**。如果负担不起达到目标性能所需的规模，就应该**微调或使用一个已经在规模上训练过的模型**来完成任务，这会在**基于基础模型构建**那一讲讨论。

![All other advice will be model and task specific.](slides/82_model_task_specific.webp)

其他关于处理过拟合、欠拟合、分布偏移的建议，**都是模型和任务特定的**，不试就很难知道什么有效。屏幕列出一些 Charles 见过或被告知的建议：

| 左列 | 右列 |
| --- | --- |
| Use BatchNorm | Clip gradients |
| Use LayerNorm | Tune Adam epsilon parameter |
| Use XavierInit | Use rotary embeddings |
| Use OrthonormallInit | Don't use rotary embeddings |
| Add DropOut | Use Shampoo optimizer |
| Get rid of DropOut | LayerNorm before MLP |

很多情况下它们**互相矛盾**，因为与具体任务、模型和数据绑定得太紧。最简单的解决办法是**尽可能贴近有效的架构和超参数选择**，可以从 **Hugging Face Hub** 和 **Papers With Code** 获得（屏幕底部：**Stick close to working architectures and hyperparameters**）。事实上，这些超参数和架构就是这样产生的：人们**在已被证明有效的技术和超参数之上不断改进**，经过缓慢的演化过程，而不是从零设计。

## 20. 收尾与资源

![议程回顾](slides/83_agenda_recap.webp)

本讲到此结束。回顾：

- **测试软件**：可以用哪些工具和做法，**更安全、更快地交付**。
- **测试 ML 系统**：测试**数据集、训练流程和模型**需要的专门内容，从一开始就该实现的**最基本测试**，以及如何把它们发展成**更复杂、更稳健的测试**。
- **排错模型性能**所需的工作流和技术。

本周的 lab 会进一步讲这些主题。想深入了解，可以看线上课件里推荐的 Twitter 关注、项目模板和中长篇文字资源。

![Tweeters](slides/84_tweeters.webp)

- **General T&T Experts**：@b0rk、@mipsytipsy、@nelhage
- **Deep Learning T&T Experts**：@kipperrii、@cHHillee、@karpathy、@jeremyphoward、@wightman、@chipro

![Templates](slides/85_templates.webp)

- https://github.com/ashleve/lightning-hydra-template
- https://github.com/grok-ai/nn-template
- https://github.com/sudomaze/deep-learning-project-template

![Texts](slides/86_texts.webp)

- **MadeWithML** course on MLOps, by Goku Mohandas
  - Especially section on testing
- **Full Of Bugs** blog, by Nelson Elhage
  - "Computers can be understood"
  - "Systems that defy detailed understanding"
  - "Attack of the Cosmic Rays!"
- ***Designing ML Systems*** book, by Chip Huyen
- "ML Test Score" paper, by Breck et al.
- **Reliable ML Systems** talk, by Underwood and Papasian

Charles 最后说：**that's all for this lecture, thanks for listening and happy testing.**（本讲到此结束，感谢收听，祝测试愉快。）
## 21. 工程经验

1. **测试的目的是更快交付，而不是证明没有 bug。** 把测试套件当成分类器：既要少漏报，也要少误报。**测试失败后却去改测试而不是改代码**，就是误报的信号。
2. **加测试前问两个问题**：它能抓住哪些真实 bug？它会引发哪些误报？后者更多，就重新考虑。
3. **不要设覆盖率目标。** 用 Codecov 理解测试状态即可；把精力投在影响最大的少数测试上，追求覆盖率会产出并维护大量低质量测试。高风险、受监管的场景（医疗、自动驾驶、金融）例外，正确性要求更高。
4. **风格工具要留逃生阀。** black 管可自动化的格式；flake8 及其插件管 docstring、类型注解、安全和常见 bug；shellcheck 管 bash 的坑。规则缩到最小，对已有代码库用 **opt-in** 逐步扩大。
5. **快的检查放在 push/pull，慢的放在定时任务。** 参考 PyTorch：10 分钟以内的代码检查随 push/pull 跑，耗时长或不直接相关的任务定时跑。本地用 pre-commit，控制在几秒内。
6. **自动化需要真正懂工具。** 会用 Docker 不等于会自动化 Docker；坏自动化和坏测试一样浪费时间，适合由高级工程师主导。
7. **ML 测试先做冒烟测试**：数据做宽松的 expectation testing，训练做小数据 memorization testing，模型做基于损失的回归测试套件。
8. **数据期望要宽松**，比如身高只要求非负且小于 30 英尺，以减少误报；并且让模型开发者轮值标注数据，保持对数据的直觉。
9. **记忆测试要快**，压到 10 分钟内才能每个 PR 跑；按买更快机器、减数据、关正则、减模型、去昂贵组件的顺序提速，同时离真实训练越来越远。把运行时间或达到阈值的步数纳入测试，能发现更多问题。
10. **不要为了测试训练而重跑完整训练任务**：GPU CI 很贵（CircleCI 企业套餐每年超过 24k 美元），更好的是定期用生产新数据重新训练，把钱花在模型开发上。
11. **用高损失样本找问题**，再按失败类型聚成命名套件（阴影、反光、夜间）。高损失样本也可能暴露错误标签，所以同时在检查数据。
12. **生产环境和开发环境不同，要在生产中监控并快速修复**，但这不能替代开发阶段的测试。
13. **模型排错按 run → fast → right**：先解决形状、OOM、数值错误；再 profiling，别凭直觉猜瓶颈；最后靠扩大数据和模型，或微调在规模上训练过的模型，并贴近已被验证的架构和超参数。

## 22. 数字核对与口播勘误

| 位置 | 屏幕 / 依据 | 口播或易错点 | 笔记采用 |
| --- | --- | --- | --- |
| 测试软件要点 | **Hygiene: black, flake8, and flake8** | 口播对应 black、flake8、shellcheck | 照屏幕记录 flake8 重复；按上下文第三项应为 shellcheck |
| 覆盖率推文 | **80% of the value with 20% of the effort**；**1:50 PM · May 23, 2022** | 口播提到 80/20 | 按屏幕 |
| black 输出 | **19 files reformatted, 87 files left unchanged.** | — | 按屏幕 |
| shellcheck 诊断 | **SC2128**、**SC2068**、**SC2086**、**SC2031** | — | 按代码画面抄录 |
| placate 搜索 | **Showing 127,285 available commit results** | 口播 **over a hundred thousand** | 两者一致，精确数按屏幕 **127,285** |
| 自动化时长 | 屏幕 **up to 10 min**、**>10 min** | 口播并行开发时可跑 **10 or 20 minutes** 的测试 | 分别记录 |
| 心脏超声截图 | **AUTOEF 59%**、**88% likelihood within 'Normal' range**、**55-73% Normal**、**30-52% Reduced**、**<30% Severely Reduced**、**APLAX 62%**、**AP4 59%**、**AP2 57%** | 口播没有逐个读数 | 按屏幕 |
| 身高期望 | **4 and 8 feet** → **between 2 and 10 feet** or **not negative and less than 30 feet** | 与口播一致 | 按屏幕 |
| 记忆测试时长 | — | 口播 **under 10 minutes** 可每个 PR/push 跑 | 按口播 |
| 增强实验图 | 横轴 **Time (minutes)** 刻度 **50、100、150、200**；纵轴 **0.01、0.1** | — | 按屏幕 |
| CircleCI 价格 | **>$24k a year**；价格卡 **Starting at $2,000 per month** | 口播 **twenty four thousand dollars a year at a bare minimum** | 按屏幕 |
| 高损失样本图 | CIFAR-100：`cloud, 24909`、`camel, 31377`、`crab, 6093`、`motorcycle, 48760`；Fashion-MNIST：`pullover, 42018`、`coat, 33982`、`pullover, 49751`、`shirt, 45592` | — | 按屏幕 |
| CheckList | **15.0%、16.2%、34.6%**；**0.0%、20.8%**；**76.4%**；分项 **76.4%、20.8%、34.6%** | — | 按屏幕 |
| ML Test Score 对比图 | 纵轴刻度 **0.0–1.0**；图注 **36 systems** | 口播 **about in the middle** | 煎饼位置对照纵轴刻度读作约 0.25、0.45、0.6、0.5 |
| OOM 推文 | **220.00 MiB**；**15.78 GiB total**；**13.16 GiB already allocated**；**201.44 MiB free**；**14.44 GiB reserved** | — | 按屏幕 |
| 缩放定律 | **L = (C_min/2.3 · 10^8)^(−0.050)**；**L = (D/5.4 · 10^13)^(−0.095)**；**L = (N/8.8 · 10^13)^(−0.076)** | — |
| 专名听写 | 屏幕 **Agda**、**Idris 2**、**Nelson Elhage**、**Karpathy**、**Chip Huyen**、**DALL-E mini**、**Goku Mohandas** | 字幕分别写成 “agda the fear improving language”、“idris ii”、“nelson el haga”、“carpathi”、“chip win”、“dolly mini”、“gogumontis” | 专名按屏幕或课程页 |
| 其他听写 | 屏幕 **placate**、**fail**、**ML**、**training** | 字幕写成 “slaykate / placating”、“sail”、“email”、“trading” | 按屏幕与上下文 |

## 23. 本讲关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本讲视频 | https://www.youtube.com/watch?v=RLemHNAO5Lw |
| 播放列表 | https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur |
| 课程页 | https://fullstackdeeplearning.com/course/2022/lecture-3-troubleshooting-and-testing/ |
| 课件 | https://fsdl.me/2022-lecture-03-slides |
| MadeWithML 教程 | https://github.com/GokuMohandas/testing-ml（屏幕右侧截断，按课程页补全） |
| 高损失 / 错标样本图 | https://arxiv.org/abs/1912.05283 |
| Domino | https://arxiv.org/abs/2203.14960 |
| CheckList | https://arxiv.org/abs/2005.04118 |
| ML Test Score | https://research.google/pubs/pub46555/ |
| 缩放定律 | https://arxiv.org/abs/2001.08361 |
| PyTorch 训练步剖析 | https://wandb.me/trace-report |
| Making Deep Learning Go Brrrr | https://horace.io/brrr_intro.html |
| Lightning Hydra Template | https://github.com/ashleve/lightning-hydra-template |
| NN Template | https://github.com/grok-ai/nn-template |
| Deep Learning Project Template | https://github.com/sudomaze/deep-learning-project-template |

## 24. 附录：本讲时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场与议程 |
| 00:33 | 测试软件：本节要点 |
| 01:03 | 测试帮助更快交付，但抓不住所有 bug；什么是测试 |
| 01:39 | 测试套件不是正确性证书 |
| 02:03 | 测试套件像分类器；检出与误报的权衡 |
| 03:13 | 加测试前的两个问题 |
| 03:55 | 例外：正确性重要的场景 |
| 05:05 | 使用测试工具但不追覆盖率：pytest、doctests、notebook、Codecov |
| 07:24 | 不要以覆盖率为目标 |
| 08:00 | 使用 lint 但留逃生阀：统一与标准风格 |
| 09:09 | black、flake8、shellcheck |
| 10:51 | 例外：死板强制风格令人反感 |
| 12:00 | 永远自动化；连接云端 VCS；PyTorch 的做法 |
| 13:43 | GitHub Actions |
| 14:32 | pre-commit |
| 15:24 | 自动化是生产力提升；需要真正懂工具 |
| 16:38 | 测试软件小结 |
| 16:58 | 测试 ML 系统 |
| 17:27 | 难但并非不可能；编译类比；Dark Souls |
| 18:48 | 聚焦冒烟测试 |
| 19:07 | 数据：expectation testing、great_expectations、MadeWithML |
| 20:44 | 贴近数据：标注方式的远近 |
| 22:21 | 训练：memorization testing |
| 23:42 | 让记忆测试跑得快 |
| 25:03 | 重跑旧训练任务的成本 |
| 26:12 | 更好：定期用新数据训练 |
| 26:43 | 模型：改造回归测试 |
| 27:33 | TDD 与损失作为模糊测试信号 |
| 28:48 | 高损失样本、命名套件、Domino、CheckList |
| 30:59 | 在生产环境测试，但不要 YOLO |
| 32:15 | ML 测试小结 |
| 32:33 | ML Test Score 与文本识别器对照 |
| 34:05 | 排错模型：三步法 |
| 34:48 | Make it run：形状、OOM、数值错误 |
| 37:56 | Make it fast：性能反直觉与 profiling |
| 39:07 | Make it right：模型永远是错的，规模，任务特定建议 |
| 41:47 | 收尾与资源：Tweeters、Templates、Texts |
