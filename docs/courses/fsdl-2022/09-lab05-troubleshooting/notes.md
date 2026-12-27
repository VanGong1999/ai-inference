# FSDL 2022｜Lab 05: Troubleshooting & Testing 完整学习笔记

> **目标**：不看视频、只读本笔记，也能掌握本集全部内容——**Lab 05** 如何用 **pre-commit** 把 **black**、**flake8** 及其插件、**shellcheck** 打包成每次提交都会跑的检查，为什么 lint 配置必须留出**逃生阀（escape valve）**，以及 shell 脚本为什么要打开 **"unofficial bash strict mode"**；随后进入测试：**pytest** 与 **coverage** 报告、把测试集中到 **tests 文件夹**、用 **callback 工具函数 check_and_warn** 说明怎样设计测试、怎样决定**哪些测试不写**，用 **doctest** 把文档字符串里的示例变成可执行测试，以及机器学习训练里最重要的**记忆测试（memorization test，也叫 overfit a single batch）**；最后用 **PyTorch Profiler** 和 Lightning 的 **--profile** 跑一个 epoch，先在 **TensorBoard / W&B** 上看 **GPU 利用率** 等高层统计，再在 **Chrome Trace Viewer** 里逐段看 **前向传播、host 到 device 的内存拷贝、GPU kernel、CPU 与 GPU 的异步执行、反向传播、Adam 优化器步骤和同步**，并总结性能瓶颈排查的经验与两道练习。重点已用**加粗**标出。
>
> 关键 notebook、代码、lint 与测试输出、性能分析表格和 trace 截图已嵌在对应讲解下面。图片在同级目录 `slides/`，请把 `notes.md` 与 `slides/` 放在同一文件夹打开。

## 元信息

| 项目 | 内容 |
| --- | --- |
| YouTube 标题 | **Lab 05: Troubleshooting & Testing (FSDL 2022)** |
| 视频 | https://www.youtube.com/watch?v=D65SlCSoS-0 |
| 播放列表 | [FSDL 2022](https://www.youtube.com/playlist?list=PL1T8fO7ArWleMMI8KPJ_5D5XSlovTW_Ur)（列表中的 **第 9** 集） |
| 时长 | **29:15**（**1754.5** 秒） |
| 上传 | **2022-08-25**；频道 **The Full Stack** |
| 讲者 | **Charles**（Charles Frye） |
| 源视频分辨率 | **1920×1080**（30 fps）；笔记截图保留完整画面，尺寸 **1920×1080** |
| 配套 notebook | [Lab 05 Colab](https://fsdl.me/lab05-colab)（屏幕上的 notebook 名 **lab05_troubleshooting.ipynb**） |
| 代码仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |

**章节（视频描述）**

| 时间 | 内容 |
| --- | --- |
| 00:00 | Overview |
| 00:51 | Linting: pre-commit, black, flake8 |
| 05:42 | Testing: pytest, doctest, memorization testing |
| 11:15 | Troubleshooting PyTorch performance |
| 16:13 | A guided tour of a PyTorch trace |

**字幕说明**：本笔记口播依据 **YouTube 英文自动字幕**。字幕从 **00:00** 连续覆盖到约 **29:12**，口播过程没有缺段。专名和数字以**屏幕为准**；口播与屏幕不一致的地方见文末「数字核对与口播勘误」。

**画面说明**：截图均为源视频**完整 16:9** 帧，**1920×1080**，没有裁切。右下角圆形讲者摄像头属于原画面，予以保留。左侧目录栏在整集中一直可见，可以看到 notebook 的各小节标题。约 **08:10–08:55** 的 callback 测试部分，notebook 里有 `check_and_warn??` 和测试函数的 `??` 查看单元，但**这些单元的源码没有在画面上展开**；视频在约 **08:57** 之后直接停在记忆测试脚本上，左侧目录中的 **Basic tests for data code** 小节没有在画面上展开。这两处按讲者口播和画面上能看到的文字记录。

---

## 目录

1. [开场：本集要讲什么](#1-开场本集要讲什么)
2. [用 pre-commit 自动 lint](#2-用-pre-commit-自动-lint)
3. [配置 flake8：保留逃生阀](#3-配置-flake8保留逃生阀)
4. [lint 脚本与 shellcheck](#4-lint-脚本与-shellcheck)
5. [unofficial bash strict mode](#5-unofficial-bash-strict-mode)
6. [用 pytest 测试 Python 代码与 coverage 报告](#6-用-pytest-测试-python-代码与-coverage-报告)
7. [tests 文件夹与 callback 工具函数的测试设计](#7-tests-文件夹与-callback-工具函数的测试设计)
8. [用 doctest 把文档和测试放在一起](#8-用-doctest-把文档和测试放在一起)
9. [数据测试与记忆测试](#9-数据测试与记忆测试)
10. [用 PyTorch Profiler 排查模型速度](#10-用-pytorch-profiler-排查模型速度)
11. [TensorBoard 中的高层统计](#11-tensorboard-中的高层统计)
12. [Chrome Trace Viewer 导览：前向、反向、kernel 与优化器](#12-chrome-trace-viewer-导览前向反向kernel-与优化器)
13. [性能瓶颈排查的结论](#13-性能瓶颈排查的结论)
14. [Exercises](#14-exercises)
15. [工程经验](#15-工程经验)
16. [数字核对与口播勘误](#16-数字核对与口播勘误)
17. [本集关键链接速查](#17-本集关键链接速查)
18. [附录：本集时间线](#18-附录本集时间线)

---

## 1. 开场：本集要讲什么

![开场：讲者 Charles 在终端监控画面前介绍 Lab 05](slides/01_intro_speaker.webp)

**00:00** 讲者开场：**大家好，我是 Charles，这里是 Full Stack Deep Learning。今天我们来讲第五个实验（lab），内容是测试机器学习系统和排查深度学习模型的问题。**

开场画面是讲者的圆形摄像头叠在终端壁纸上。壁纸里能看到 `htop` 进程列表、`nvidia-smi` 和 `ping` 输出。`nvidia-smi` 显示日期 **Wed Aug 24 09:56:02 2022**，驱动版本 **470.86**，温度 **57C**，状态 **P8**，显存 **2MiB / 8119MiB**。这只是背景，不是本集讲解内容。

讲者说明：和以往的实验一样，可以在 **Colab** 上找到 notebook 的链接，也可以从 **GitHub 仓库**克隆到本地运行，视频描述里也有链接。

本集的安排：

1. 先讲**一般 Python 代码的测试和 lint 的实践与工具**；
2. 再讲一点**专门针对机器学习训练系统的测试**；
3. 然后花一些时间看 **PyTorch 中神经网络的一个训练步（training step）** 是什么样：对它做 **tracing**，观察实际执行过程，并借此理解**怎样优化模型性能**，从而排查**运行太慢**的模型。

![notebook 顶部：Lab 05: Troubleshooting & Testing，What You Will Learn，Setup 与安装单元](slides/02_notebook_title_setup.webp)

画面切到 Colab 中的 **lab05_troubleshooting.ipynb**。标题 **Lab 05: Troubleshooting & Testing**，**What You Will Learn** 列出三点：

- **Practices and tools for testing and linting Python code in general: `black`, `flake8`, `precommit`, `pytests` and `doctests`**
- **How to implement tests for ML training systems in particular**
- **What a PyTorch training step looks like under the hood and how to troubleshoot performance bottlenecks**

**Setup** 部分写着：如果在 Google Colab 上运行，下面的单元会完成完整的环境安装，**大约需要三分钟**。安装单元 **[1]** 开头是 `lab_idx = 5`。页脚显示 **completed at 9:54 AM**。

左侧目录栏列出本 notebook 的结构：

- Setup
- Linting Python and Shell Scripts
  - Automatically linting with pre-commit
  - Linting via a script and using shellcheck
  - Try "unofficial bash strict mode" for louder failures in scripts
- Testing ML Codebases
  - Testing Python code with pytests
  - Interleaving testing and documentation with doctests
  - Basic tests for data code
  - Testing training with memorization tests
- Troubleshooting model speed with the PyTorch Profiler
  - High-level statistics from the PyTorch Profiler in TensorBoard
  - Going deeper with the Chrome Trace Viewer
    - The forwards pass
    - GPU kernel execution
    - The backwards pass
    - The optimizer step
  - Take-aways for PyTorch performance bottleneck troubleshooting
  - Further steps in making DNNs go brrrr
- Exercises
  - Compare num_workers=0 with DEFAULT_NUM_WORKERS.
  - Resolve issues with a file by fixing flake8 lints, then write a test.

---
## 2. 用 pre-commit 自动 lint

**00:51** 讲者说：lint 和代码清理固然重要，但我们希望**尽可能把它自动化**。为此，我们用一个叫 **pre-commit** 的工具，把所有 lint 和风格检查工具**打包进一条命令**。

![pre-commit run --all-files 的输出：各项检查全部 Passed](slides/03_precommit_output.webp)

notebook 的 **Automatically linting with pre-commit** 小节写道：我们希望代码在不同开发者之间、在不同时间都保持**干净和统一**；应用整洁性检查和风格规则应当**尽可能轻松、尽可能自动**。为此推荐把 lint 工具打包在一起，并用 **pre-commit** 在**所有提交**上强制执行。除了在每次提交时运行，**pre-commit 还把模型开发环境和 lint 工具所需的环境分开**，避免冲突，并简化维护和新成员上手。

画面上的说明：**This cell runs pre-commit. The first time it is run on a machine, it will install the environments for all tools.**

运行的命令是：

```bash
!pre-commit run --all-files
```

输出先显示各工具环境的初始化和安装：

```text
[INFO] Initializing environment for https://github.com/pre-commit/pre-commit-hooks.
[INFO] Initializing environment for https://github.com/psf/black.
[INFO] Initializing environment for https://github.com/PyCQA/flake8.
[INFO] Initializing environment for https://github.com/PyCQA/flake8:darglint,flake8-...
[INFO] Initializing environment for https://github.com/shellcheck-py/shellcheck-py.
[INFO] Installing environment for https://github.com/pre-commit/pre-commit-hooks.
[INFO] Once installed this environment will be reused.
[INFO] This may take a few minutes...
[INFO] Installing environment for https://github.com/psf/black.
[INFO] Once installed this environment will be reused.
[INFO] This may take a few minutes...
[INFO] Installing environment for https://github.com/PyCQA/flake8.
[INFO] Once installed this environment will be reused.
[INFO] This may take a few minutes...
[INFO] Installing environment for https://github.com/shellcheck-py/shellcheck-py.
[INFO] Once installed this environment will be reused.
[INFO] This may take a few minutes...
```

随后列出各项检查，**全部显示绿色的 Passed**：

| 检查 | 结果 |
| --- | --- |
| trim trailing whitespace | **Passed** |
| check toml | **Passed** |
| check yaml | **Passed** |
| check json | **Passed** |
| check for merge conflicts | **Passed** |
| check for added large files | **Passed** |
| debug statements (python) | **Passed** |
| detect private key | **Passed** |
| black | **Passed** |
| flake8 | **Passed** |
| shellcheck | **Passed** |

notebook 在输出下面写着：**The output lists all the checks that are run and whether they are passed.** 并指出这里有不少**简单的版本控制卫生习惯**，它们甚至不是 Python 特有的，更不是机器学习特有的。例如，有几项检查会防止意外提交**私钥、大文件、遗留的调试语句或合并冲突标记**。

讲者解释 pre-commit 的一个很有用的特点：**它会把各个工具的依赖安装到彼此独立的环境里**，所以不用担心模型的开发环境必须和 lint 工具的要求兼容——这两者有时甚至是**互斥**的。**第一次运行时要等几分钟**，把这些东西都装好，之后就很方便了。画面上这次运行只用了 **2s**（页脚 **2s completed at 9:54 AM**）。讲者说：**这些 pre-commit 检查是每次 git commit 都会运行的东西，在某些工作流里会非常频繁，所以一定要让它们足够快。** 输出列表就是所有运行的检查以及它们通过还是失败；**全都是绿色，说明全部通过**。其中一些是基本卫生检查，比如**不要在合并进行到一半时提交**；另一些是 Python 专用的检查。

![.pre-commit-config.yaml：pre-commit-hooks v4.1.0、black 22.3.0、flake8 3.9.2、shellcheck-py v0.8.0.4](slides/04_precommit_config.webp)

notebook 接着说：**这些 lint 动作是通过一个 YAML 文件配置的**（和很多这类工具一样）。讲者说，配置文件和 **GitHub Actions** 这类自动化工具、以及超参数扫描工具 **W&B Sweeps** 一样，常用 YAML。

画面上的命令：

```bash
!cat .pre-commit-config.yaml
```

屏幕上的配置内容：

```yaml
repos:
  # a set of useful Python-based pre-commit hooks
  - repo: https://github.com/pre-commit/pre-commit-hooks
    rev: v4.1.0
    hooks:
      # list of definitions and supported hooks: https://pre-commit.com/hooks.html
      - id: trailing-whitespace      # removes any whitespace at the ends of lines
      - id: check-toml               # check toml syntax by loading all toml files
      - id: check-yaml               # check yaml syntax by loading all yaml files
      - id: check-json               # check-json syntax by loading all json files
      - id: check-merge-conflict     # check for files with merge conflict strings
        args: ['--assume-in-merge']  #  and run this check even when not explicitly in a merge
      - id: check-added-large-files  # check that no "large" files have been added
        args: ['--maxkb=10240']      #  where large means 10MB+, as in Hugging Face's git server
      - id: debug-statements         # check for python debug statements (import pdb, breakpoint, etc.)
      - id: detect-private-key       # checks for private keys (BEGIN X PRIVATE KEY, etc.)

  # black python autoformatting
  - repo: https://github.com/psf/black
    rev: 22.3.0
    hooks:
      - id: black
    # additional configuration of black in pyproject.toml

  # flake8 python linter with all the fixins
  - repo: https://github.com/PyCQA/flake8
    rev: 3.9.2
    hooks:
      - id: flake8
        exclude: (lab01|lab02|lab03|lab04|lab06|lab07|lab08)
        additional_dependencies: [
          flake8-annotations, flake8-bandit, flake8-bugbear, flake8-black, flake8-docstrings,
          flake8-import-order, darglint, mypy, pycodestyle, pydocstyle]
        args: ["--config", ".flake8"]
    # additional configuration of flake8 and extensions in .flake8

  # shellcheck-py for linting shell files
  - repo: https://github.com/shellcheck-py/shellcheck-py
    rev: v0.8.0.4
    hooks:
      - id: shellcheck
```

讲者逐段说明：**顶部是基础的 pre-commit hooks**，检查 YAML 文件格式之类的东西，以及**是否不小心泄露了私钥**；**下面是更专门的工具**：**自动格式化工具 black**、**Python 风格 lint 与检查工具 flake8 及其扩展**，以及用于 **lint 脚本文件的 shellcheck**。

配置里值得注意的细节：

- **check-merge-conflict** 带 `--assume-in-merge`，即使当前并不明确处于合并中，也会运行这项检查。
- **check-added-large-files** 带 `--maxkb=10240`，注释说明“large”指 **10MB 以上**，和 **Hugging Face 的 git 服务器**一致。
- **black** 的额外配置放在 **pyproject.toml**。
- **flake8** 用 `exclude: (lab01|lab02|lab03|lab04|lab06|lab07|lab08)` 排除其他实验目录，并通过 `args: ["--config", ".flake8"]` 指向单独的配置文件。

notebook 对这种拆分的解释是：flake8 的配置和 pre-commit 的配置**分开保存**，是为了在想用其他工具配合 flake8 时（例如有的开发者想把它直接集成进编辑器），以及以后如果不用 pre-commit 但仍保留 flake8 时，不必在另一个工具里重建配置。**代码库应尽可能追求单一事实来源（single sources of truth）**，并用文档或注释指回这些来源。flake8 想要的大部分风格检查行为来自 **additional_dependencies**，也就是扩展 flake8 检查列表的**插件（plugins）**。

---

## 3. 配置 flake8：保留逃生阀

![.flake8 配置：select、max-complexity、max-line-length、extend-ignore 与 per-file-ignores](slides/05_flake8_config.webp)

画面上的命令：

```bash
!cat .flake8
```

屏幕上的 `.flake8`：

```ini
[flake8]
select = ANN,B,B9,BLK,C,D,E,F,I,S,W
  # only check selected error codes
max-complexity = 12
  # C9 - flake8 McCabe Complexity checker -- threshold
max-line-length = 120
  # E501 - flake8 -- line length too long, actually handled by black
extend-ignore =
  # E W - flake8 PEP style check
    E203,E402,E501,W503,  # whitespace, import, line length, binary operator line breaks
  # S - flake8-bandit safety check
    S101,S311,S105,  # assert removed in bytecode, pRNG not secure, hardcoded password
  # ANN - flake8-annotations type annotation check
    ANN,ANN002,ANN003,ANN101,ANN102,ANN202,  # ignore all for now, but always ignore some
  # D1 - flake8-docstrings docstring style check
    D100,D102,D103,D104,D105,  # missing docstrings
  # D2 D4 - flake8-docstrings docstring style check
    D200,D205,D400,D401,  # whitespace issues and first line content
  # DAR - flake8-darglint docstring correctness check
    DAR103,  # mismatched or missing type in docstring
application-import-names = app_gradio,text_recognizer,tests,training
  # flake8-import-order: which names are first party?
import-order-style = google
  # flake8-import-order: which import order style guide do we use?
docstring-convention = numpy
  # flake8-docstrings: which docstring style guide do we use?
strictness = short
  # darglint: how "strict" are we with docstring completeness?
docstring-style = numpy
  # darglint: which docstring style guide do we use?
suppress-none-returning = true
  # flake8-annotations: do we allow un-annotated Nones in returns?
mypy-init-return = true
  # flake8-annotations: do we allow init to have no return annotation?
per-file-ignores =
  # list of case-by-case ignores, see files for details
  */__init__.py:F401,I
  */data/*.py:DAR
  data/*.py:F,I
  *text_recognizer/util.py:DAR101,F401
  *training/run_experiment.py:I202
  *app_gradio/app.py:I202
```

**02:47** 讲者说：**flake8 是一个也需要配置的工具。** 学会配置这些工具，最重要的原因之一是**确保你始终有一个逃生阀（escape valve）**。如果只是简单地强制使用这些工具，风格指南的每一条都会被应用，而且会应用到**每一个文件的每一行**，那你就会发现自己在**和 lint 工具对抗**，而不是用它们帮助自己**更快、更有效地写代码**。

所以，要能够做像中间那一大块 **extend-ignore** 这样的事：声明“**我要忽略所有这些检查，因为我现在不想应用它们**”。例如，**我们现在实际上关掉了 flake8-annotations 工具**，因为我们的类型标注还没有完全符合那套风格指南，这是**留给未来版本再做的事情**。屏幕上对应的注释正是 **ignore all for now, but always ignore some**。

notebook 对配置项的解释：

- Python 的 lint 工具一般通过**错误码**工作，错误码是**一个或多个字母加三位数字**。**select** 选择要检查哪些错误码。错误码**按前缀匹配**，例如 `B` 会匹配 `BTS101`，`G1` 会匹配 `G102` 和 `G199`，但不会匹配 `ARG404`。
- 某些错误码在默认的 flake8 风格里被 **ignore**，这通过 `ignore` 参数完成；可以用 **extend-ignore** 扩展被忽略的列表。例如，我们依赖 **black** 做格式化，所以忽略 flake8 的一些格式类错误码。
- 这些设置合起来定义了**项目自己的风格**。但不是每个文件都完全符合这种风格。black 和 flake8 的大多数约定来自定义 Python 风格的 **PEP 8**，而 PEP 8 劝告你 **"know when to be inconsistent"（知道什么时候该不一致）**。
- 为了在明知应该不一致时允许不一致，flake8 提供 **per-file-ignores**，可以**在特定文件里忽略特定警告**。**这是让风格强制变得可以忍受的“逃生阀”之一。** 也可以在 pre-commit 配置本身里 **exclude** 文件。

其余配置项对应其他插件：

| 配置 | 作用 |
| --- | --- |
| `application-import-names = app_gradio,text_recognizer,tests,training` | flake8-import-order：哪些名字算第一方 |
| `import-order-style = google` | flake8-import-order：使用哪种 import 顺序风格指南 |
| `docstring-convention = numpy` | flake8-docstrings：使用哪种文档字符串风格指南 |
| `strictness = short` | darglint：对文档字符串完整性的要求有多严格 |
| `docstring-style = numpy` | darglint：使用哪种文档字符串风格指南 |
| `suppress-none-returning = true` | flake8-annotations：返回 None 时是否允许不写标注 |
| `mypy-init-return = true` | flake8-annotations：是否允许 `__init__` 没有返回标注 |

notebook 列出可以进一步阅读的插件文档：**flake8-import-order**（检查 import）、**flake8-docstrings**（文档字符串风格）、**darglint**（文档字符串完整性）、**flake8-annotations**（类型标注）。

---
## 4. lint 脚本与 shellcheck

本地开发时，为了不用每次都回忆 pre-commit 的子命令到底是 `pre-commit run` 还是 `pre-commit check`，团队会把所有 linter 打包进一个 shell 脚本 `tasks/lint.sh`。

视频在 notebook 中运行 `!cat tasks/lint.sh` 展示完整脚本：

```bash
#!/bin/bash
set -uo pipefail
set +e

FAILURE=false

# apply automatic formatting
echo "black"
pre-commit run black || FAILURE=true

# check for python code style violations, see .flake8 for details
echo "flake8"
pre-commit run flake8 || FAILURE=true

# check for shell scripting style violations and common bugs
echo "shellcheck"
pre-commit run shellcheck || FAILURE=true

# check python types
echo "mypy"
pre-commit run mypy || FAILURE=true

if [ "$FAILURE" = true ]; then
  echo "Linting failed"
  exit 1
fi
echo "Linting passed"
exit 0
```

![lint 脚本 tasks/lint.sh 完整内容](slides/06_lint_script.webp)

Charles 指出这类简短的 shell 脚本在中等规模项目中非常常见，用来增加自动化、减少操作摩擦。但**脚本本身也是代码，同样容易出 bug，也同样有风格一致性问题**。而且 shell 脚本比想象中更容易埋坑：
- 一方面因为 shell 是很老的工具，自从它们诞生以来，工程界在“如何设计不易出错的工具”上已经学到了很多新经验；
- 另一方面因为它们诞生于工程师会随身备手册、用之前彻底啃透工具细节的时代，对当代工程师而言，bash 里充满了**出人意料的行为**（例如**文件名里带空格或换行符**、**数组和变量的反直觉行为**）。

Python 的 linter 没法检查 shell 脚本，因此项目在 `pre-commit` 中引入了 **[shellcheck](https://www.shellcheck.net/)**。相比格式风格，**shellcheck 更偏重于捕获 shell 脚本中的常见 bug 和反直觉陷阱**。

notebook 中的验证命令和输出：

```python
script_filename = "tasks/lint.sh"
!pre-commit run shellcheck --files {script_filename}
```

输出：

```text
shellcheck...............................................................Passed
```

Charles 特别强调的实用建议：
- 虽然 `shellcheck` 已经集成进 `pre-commit`，但它太有用了、而且**运行极快**，**强烈建议直接集成进编辑器**（现代编辑器也支持在编辑时自动跑部分 pre-commit hook），不会打断编辑体验。
- 建议把你自己写过的脚本、或者你喜欢的开源项目里的脚本放进来（或用 `%%writefile` 写进 notebook 改 `script_filename`）跑一遍 `shellcheck`，你会惊讶于 bash 里能藏多少隐蔽 bug。

---

## 5. unofficial bash strict mode

除了用 `shellcheck` 做静态检查，另一条减少 shell 脚本 bug 的建议是：修改 bash 的默认设置，打开 **@redsymbol** 提出的 **“unofficial bash strict mode”（非官方 bash 严格模式）**，让脚本在出错时**更大声地失败（louder failures）**。

![shellcheck 检查通过与 unofficial bash strict mode 设置](slides/07_shellcheck_strict_mode.webp)

notebook 通过 `!head -n 3 tasks/lint.sh` 展示脚本开头的三行：

```bash
#!/bin/bash
set -uo pipefail
set +e
```

为什么默认 bash 不这么做，而脚本里应该这么做？
- **机器学习测试里最大的问题之一是静默失败（silent failures）**——系统已经坏了却没有报错，继续往下跑。
- **bash 默认也有类似的“静默继续”特性**，因为对**交互式登录 shell（login shell）**来说，你绝不希望敲错一条命令就直接把你踢出登录会话、让你重新登录。
- 但**脚本不是运行在登录 shell 本身，而是运行在登录 shell 之下的子进程里**。在脚本里，我们恰恰希望**一旦出错就立刻终止脚本，把错误暴露给调用它的外层 shell**。

两条关键选项的含义（notebook 原文说明）：
- **`set -u`**：引用**未定义（unset）的变量**时直接失败。默认情况下 bash 会把未定义变量静默当成空字符串，引发令人抓狂的诡异行为。
- **`set -o pipefail`**：让管道（`|`）中任意一环的失败都能向外传播，而不是只取管道最后一条命令的退出码。否则像 `sort` 这样的 Unix 工具会面不改色地把前面报出来的错误信息当成正常文件名去排序。
- （脚本第 3 行的 `set +e` 关闭了“任一命令非零退出即立刻中止”，是因为 `tasks/lint.sh` 希望把 `black`、`flake8`、`shellcheck`、`mypy` 四个检查全部跑完，用 `|| FAILURE=true` 汇总结果后再统一 `exit 1`。）

更多细节（包括如何在严格模式下兼容不规范脚本、出错时如何清理资源）可参考原博：[Unofficial Bash Strict Mode](http://redsymbol.net/articles/unofficial-bash-strict-mode/)。

---

## 6. 用 pytest 测试 Python 代码与 coverage 报告

做完代码风格与静态检查之后，还要检查**正确性（correctness）**——也就是写测试：**编写在业务代码出问题时会明确失败的代码，哪怕业务代码本身只会静默出错**。

### 从散落的 assert 到 pytest

快速开发（甚至在 notebook 里试功能）时，最自然的起步方式是在代码里随手加 `assert` 语句：条件为 `False` 就抛异常，为 `True` 就继续。但这种方式有明显局限：**`assert` 散落在代码库各处，很难找到、很难统一触发**。

更好的做法是把它们收拢到**专门的测试函数或测试类**里，并接入自动化测试工具。Python 的标准测试工具是 **[pytest](https://docs.pytest.org/en/7.1.x/)**。给 `pytest` 传入一个文件名，它会自动查找所有**以 `Test` 开头的类**和**以 `test_` 开头的函数**并执行。

![pytest 入门与 metrics.py 测试命令](slides/08_pytest_metrics.webp)

notebook 先用 `??` 查看与实现放在同一个模块里的 `test_character_error_rate`：

```python
from text_recognizer.lit_models.metrics import test_character_error_rate

test_character_error_rate??
```

然后直接对该文件运行 `pytest`：

```bash
!pytest text_recognizer/lit_models/metrics.py
```

### 测试输出与 codecov 覆盖率报告

![pytest 与 coverage 覆盖率报告完整输出](slides/09_coverage_report.webp)

屏幕上的完整输出要点：
- 环境与配置：`platform linux -- Python 3.7.13, pytest-7.1.1, pluggy-1.0.0`；`rootdir: /content/fsdl-text-recognizer-2022-labs, configfile: pyproject.toml`；`plugins: cov-3.0.0, anyio-3.6.1, typeguard-2.13.3`。
- 测试结果：`collected 1 item`，`text_recognizer/lit_models/metrics.py . [100%]`（通过）。
- **覆盖率报告（coverage report）**：来自与 `pytest` 配合良好的 **[codecov](https://about.codecov.io/)**（也支持多语言代码库的其他测试工具），显示本次测试执行到了代码库里哪些文件的哪些行与分支：

| 文件（节选有覆盖的行与总计） | Stmts | Miss | Branch | BrPart | Cover |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text_recognizer/__init__.py` | 0 | 0 | 0 | 0 | 100% |
| `text_recognizer/lit_models/__init__.py` | 2 | 0 | 0 | 0 | 100% |
| `text_recognizer/lit_models/base.py` | 94 | 70 | 16 | 0 | 25% |
| `text_recognizer/lit_models/metrics.py` | 19 | 1 | 8 | 1 | **93%** |
| `text_recognizer/lit_models/transformer.py` | 62 | 48 | 14 | 0 | 21% |
| `text_recognizer/lit_models/util.py` | 15 | 11 | 2 | 0 | 24% |
| `training/__init__.py` | 0 | 0 | 0 | 0 | 100% |
| **TOTAL** | **1677** | **1615** | **376** | **1** | **4%** |

因为这次只跑了单个文件 `metrics.py`，所以 `metrics.py` 自身覆盖率达到 **93%**（19 条语句仅漏 1 条，8 个分支部分覆盖 1 个），而整个代码库总覆盖率为 **4%**（1677 条语句中未覆盖 1615 条）。

---

## 7. tests 文件夹与 callback 工具函数的测试设计

把 `test_character_error_rate` 直接写在 `metrics.py` 实现文件里，在快速原型阶段没问题，但会让**自动化工具和其他工程师都很难发现测试在哪里**。

默认情况下，`pytest` 不需要你手动传文件名，它会自动搜索所有命名为 **`test_*.py`** 或 **`*_test.py`** 的文件。**最佳实践是在模块级或项目级把测试集中放到 `tests` 文件夹下，并用清晰的命名一眼表明测的是什么**。

![tests 文件夹与 callback 工具函数 check_and_warn 的测试设计](slides/10_tests_folder_callbacks.webp)

notebook 演示了 `text_recognizer/tests` 目录：

```bash
!ls text_recognizer/tests
# 输出：test_callback_utils.py  test_iam.py
```

并且因为测试被组织成了专门的模块，可以像普通模块一样直接 `import`：

```python
from text_recognizer.tests import test_callback_utils

test_callback_utils.__doc__
# 输出：'Tests for the text_recognizer.callbacks.util module.'
```

### 以 `check_and_warn` 为例：怎样设计测试、哪些测试故意不写

这里测试的对象是自定义 PyTorch Lightning Callback 的错误处理工具函数 **`check_and_warn`**（位于 `text_recognizer.callbacks.util`），它的职责是**防止崩溃：检测特定类型的错误并把它转成警告（warning）**。

notebook 引用了一项跨越 40 年错误分析的经典结论：**错误处理代码本身就是最容易出 bug 的重灾区之一**，因此必须好好测试。notebook 用三组逐步递进的测试展示设计思路：

1. **只测核心逻辑的极简测试（`test_check_and_warn_simple`）**：
   - 虽然 `check_and_warn` 实际要配合 `wandb`、`tensorboard` 等复杂第三方库使用，但第一个测试**完全不碰 Python 标准库之外的任何东西**。
   - 这个测试平时抓不到太多 bug，但**一旦它挂了，就说明出了非常根本的严重问题**。
   - **我们从“通过的测试”里学到的信息，几乎和“失败的测试”一样多**：如果核心简单测试挂了，就能立刻排除“是不是某个庞大外部依赖库出问题”的猜测，排查时省下大量时间。
   - **给测试写好 docstring**：测试套件应该和业务代码一样友好；**六个月后读测试的人很可能是你自己，而且正因为线上出故障而焦头烂额**。现在花 5 分钟写清测试意图，故障时就能省下最宝贵的 5 分钟。

2. **针对具体真实报错场景的测试（`test_check_and_warn_tblogger`）**：
   - 测试触发编写这段代码的那个具体边界情况（`TensorBoardLogger` 缺少 `log_table` 方法）。
   - **警惕对第三方库的过度假设**：像 PyTorch Lightning 这样快速演进的库随时会变动。如果随随便便把对外部库内部实现的假设写进测试，依赖库做无害升级时测试就会频频报错——**需要大量维护却带不来代码改进的测试，消耗的工程时间比省下的还多，还会毁掉团队对测试套件的信任**。
   - 这里之所以保留这个测试，是因为如果 `TensorBoardLogger` 哪天真的新增了 `log_table` 方法，会**以破坏性的方式改变我们自身代码的行为**，我们希望在它搞挂训练任务之前提前捕获。

3. **显式测试“正常路径不报错”（`test_check_and_warn_wandblogger`）**：
   - 加错误处理很容易误伤“happy path”（在不该报错时错误地抛了异常），所以**不仅要测“该报错时报错”，还要显式测“不该报错时不报错”**。

4. **哪些测试故意不写（同样重要）**：
   - Charles 用了一个很形象的比喻：**“一座雕塑不仅由留下的石头定义，同样由凿掉的石头定义”（A sculpture is defined not just by the rocks that are there, but by the rocks that are not there）。**
   - 理论上还可以写更多测试（比如动态改类测行为、测更多目标类、断言警告确实打印到了命令行），但这 3 个基础测试已经能覆盖大多数会导致代码崩溃的改动，且编写成本低得多。如果未来这个工具函数成了大量核心功能的必经路径，随时再补充。

---

## 8. 用 doctest 把文档和测试放在一起

测试的作用之一是**建立读者/使用者对代码的信心**；文档的作用之一是**建立读者/使用者对代码的理解**。两者天然相关，应该合二为一：**在 docstring 里写示例代码，并把它当成真正会执行的测试来跑**。

否则，**文档里的示例代码和业务代码一样容易腐烂（rot）**——代码改了，文档里的例子早就跑不通了却没人知道。

Python 标准库内置了 **[doctest](https://docs.python.org/3/library/doctest.html)** 模块，并且能直接集成进 `pytest`。许多人在 NumPy 等库的文档里见过像 Python 交互解释器（`>>>`）一样的代码示例，却没意识到它们其实是**可执行、被持续测试的代码**。

![doctest 示例：first_appearance 函数源码与 docstring 中的 Examples](slides/11_doctest_first_appearance.webp)

屏幕右侧 Help 面板展示了 `text_recognizer.lit_models.util.first_appearance` 的完整签名、docstring 和实现（用于快速查找 stop token 从而得到每条序列的长度）：

```python
def first_appearance(x: torch.Tensor, element: Union[int, float], dim: int = 1) -> torch.Tensor:
    """Return indices of first appearance of element in x, collapsing along dim.

    Based on https://discuss.pytorch.org/t/first-nonzero-index/24769/9

    Parameters
    ----------
    x
        One or two-dimensional Tensor to search for element.
    element
        Item to search for inside x.
    dim
        Dimension of Tensor to collapse over.

    Returns
    -------
    torch.Tensor
        Indices where element occurs in x. If element is not found,
        return length of x along dim. One dimension smaller than x.

    Raises
    ------
    ValueError
        If x is not a 1 or 2 dimensional Tensor

    Examples
    --------
    >>> first_appearance(torch.tensor([[1, 2, 3], [2, 3, 3], [1, 1, 1], [3, 1, 1]]), 3)
    tensor([2, 1, 3, 0])
    >>> first_appearance(torch.tensor([1, 2, 3]), 1, dim=0)
    tensor(0)
    """
    if x.dim() > 2 or x.dim() == 0:
        raise ValueError(f"Only 1 or 2 dimensional Tensors allowed, got Tensor with {x.dim()} dims")
    matches = x == element
    first_appearance_mask = (matches.cumsum(dim) == 1) & matches
    does_match, match_index = first_appearance_mask.max(dim)
    first_inds = torch.where(does_match, match_index, x.shape[dim])
    return first_inds
```

在 notebook 中直接复制 `Examples` 里的代码运行，确实得到 `tensor([2, 1, 3, 0])`。

用 `pytest` 执行 `doctest` 的命令：

```bash
!pytest --doctest-modules text_recognizer/lit_models/util.py
```

只要在 `pyproject.toml` 里做好配置，之后每次普通调用 `pytest` 都会**自动把 docstring 里的 doctest 一并跑掉**。

---

## 9. 数据测试与记忆测试

前面讲的都是通用 Python 项目的测试实践；从这一节开始进入**机器学习特有的测试**：数据测试与训练测试。

### 数据代码的基础测试（notebook 配套内容）

（视频口播简略带过，配套 notebook 在 **Basic tests for data code** 一节给出了具体做法）：
- ML 代码因为涉及庞大的模型、数据集和昂贵的训练任务，很难测试。代码库早期在 `text_recognizer/data` 里散落了不少 `assert`，但它们难以纳入自动化测试和覆盖率统计。
- 更好的做法是把简单的数据性质检查收集进 `tests/` 模块，例如 `text_recognizer/tests/test_iam.py` 中的 `test_iam_data_splits` 检查**训练集、验证集、测试集之间是否存在数据泄漏（data leakage）**。
- 如果要测试更复杂的数据性质（比较行、算统计量），手写测试代码本身可能出 bug，陷入**“测试者回归”（tester's regress）**——你得给测试写测试。解法是使用经过充分验证的成熟数据测试框架，如 **[Great Expectations](https://docs.greatexpectations.io/docs/)**。
- 对于特别“重”的测试（比如不走缓存、真实下载数据集并校验 checksum），用 `pytest` 的 **`mark`（标记）**做分组，通过 `pytest -m "not data and not slow"` 按机器和频率分开调度。

### 训练脚本的冒烟测试与记忆测试（Memorization Test）

训练把静态数据和模型代码拼成可执行模型，两者都可能出问题。分两步解耦验证：
1. **机械能跑通的测试（`test_run_experiment.sh`）**：先用基于 `torchvision` 封装的 **`FakeImageData`** 假数据验证训练脚本本身没有致命 bug；再用**真实数据 + 缩小版模型 + PyTorch Lightning 的 `--fast_dev_run`**（把 train/val/test batch 数都设为 1）在**无 GPU 的 CPU 环境**下几分钟跑完，降低 CI 成本。
2. **学习能力的冒烟测试——记忆测试（memorization test / overfit a single batch）**：上面那些测试只能证明“代码能跑通不报错”，不能证明“模型真的能学到东西”。**训练中最重要的一类测试就是记忆测试：检查模型能不能记住一小批数据（在单个 batch 上过拟合）**。

![记忆测试脚本 training/tests/test_memorize_iam.sh 与 notebook 调用单元](slides/12_memorization_script.webp)

屏幕上 `!cat training/tests/test_memorize_iam.sh` 的完整脚本：

```bash
#!/bin/bash
set -uo pipefail
set +e

# tests whether we can achieve a criterion loss
#  on a single batch within a certain number of epochs

FAILURE=false

# constants and CLI args set by aiming for <5 min test on commodity GPU,
#  including data download step
MAX_EPOCHS="${1:-100}"  # syntax for basic optional arguments in bash
CRITERION="${2:-1.0}"

# train on GPU if it's available
GPU=$(python -c 'import torch; print(int(torch.cuda.is_available()))')

python ./training/run_experiment.py \
  --data_class=IAMParagraphs --model_class=ResnetTransformer --loss=transformer \
  --limit_test_batches 0.0 --overfit_batches 1 --num_sanity_val_steps 0 \
  --augment_data false --tf_dropout 0.0 \
  --gpus "$GPU" --precision 16 --batch_size 16 --lr 0.0001 \
  --log_every_n_steps 25 --max_epochs "$MAX_EPOCHS" --num_workers 2 --wandb || FAILURE=true

python -c "import json; loss = json.load(open('training/logs/wandb/latest-run/files/wandb-summary.json'))['train/loss']; assert loss < $CRITERION" || FAILURE=true

if [ "$FAILURE" = true ]; then
  echo "Memorization test failed at loss criterion $CRITERION"
  exit 1
fi
echo "Memorization test passed at loss criterion $CRITERION"
exit 0
```

脚本关键细节拆解：
- **核心参数**：`--overfit_batches 1`（PyTorch Lightning Trainer 参数，每个 epoch 只反复看同一个 batch）；同时为了极速运行，**关掉数据增强和正则化**（`--augment_data false --tf_dropout 0.0`）、跳过测试集与 sanity val（`--limit_test_batches 0.0 --num_sanity_val_steps 0`）、打开混合精度（`--precision 16`）。
- **断言方式**：训练结束后读取 `wandb-summary.json` 中的 `train/loss`，断言 `loss < $CRITERION`。
- **把“耗时 vs 严格度”做成可调节的滑块（slider）**：
  - 记忆测试很难直接塞进常规 CI，因为多数云 CI 服务**不提供 GPU，或 GPU 价格极高**。
  - **省钱又务实的做法**：在开发机上配一个定时任务（注意不要打断其他工作），并且尽量把测试做快，以便跑在最便宜的硬件上。
  - 通过调整两个 CLI 参数——**`MAX_EPOCHS`**（单 batch 反复喂多少轮，默认 `100`）和**基于经验观察设定的目标 `CRITERION`**（默认 `1.0`）——可以搭出**多级记忆测试阶梯**：从**消费级 GPU 上不到 5 分钟**的快速测试，一直到 **A100 上跑满 1 小时**的深度测试，按预算和需求灵活滴定（titrate）。

notebook 中触发记忆测试的单元（默认关闭，把 `running_memorization` 改为 `True` 即可在普通 GPU 上约 **10 分钟**跑完，并在 W&B 面板实时看曲线）：

```python
%%time
running_memorization = False

if running_memorization:
    max_epochs = 1000
    loss_criterion = 0.05
    !./training/tests/test_memorize_iam.sh {max_epochs} {loss_criterion}
```

---

## 10. 用 PyTorch Profiler 排查模型速度

**测试只是战斗的一半**：测试失败只是故事的开始，直到把根因解决掉故事才结束。

深度学习里最难排查的问题之一是**性能（速度、延迟、吞吐量）**，但解决它回报极高：
- **训练越快，你对任务、模型架构和解法的迭代学习就越快**；
- **代码越高效，你能驾驭的规模就越大**——在深度神经网络的世界里，“直接靠扩展规模碾过去”已经被证明是非常成功的策略。

![用 PyTorch Profiler 排查模型速度：三种层级与 --profile 参数](slides/13_profiler_intro.webp)

### 排查神经网络速度的三个能力层级（notebook 原文）

1. **初级**：遵循别人的最佳实践（如 [@karpathy 总结 NVIDIA 演讲的推文](https://t.co/7CIDWfrI0J)）并复用现成实现。
2. **中级（本课目标）**：拿一段跑得慢的代码，**通过实证观测（profiling & tracing）逐步迭代优化**。
3. **高级**：彻底精通分布式、加速张量计算底层，从零一次写出高性能代码——对全栈深度学习工程师而言，除非专攻性能优化这一层，否则通常遥不可及。

为什么普通 Python 性能分析工具（如 **[py-spy](https://github.com/benfred/py-spy)**）不行？因为神经网络训练涉及 **GPU 加速**，必须用专门面向 DNN 训练的 tracing 和 profiling 工具：**tracing** 记录“什么时刻发生了哪些操作”，**profile** 把这些记录汇总成统计画像。同时，**看懂 trace 也是理解 PyTorch 训练步底层到底在干什么的最佳途径**。

### 开启 `--profile` 跑 1 个 epoch

代码库给 `training/run_experiment.py` 新增了 `--profile` 参数（底层复用 PyTorch Lightning 封装的 PyTorch Profiler）：

```bash
!python training/run_experiment.py --help | grep -A 1 -e "^\s*--profile\s"
# 输出：
#   --profile             If passed, uses the PyTorch Profiler to track
#                         computation, exported as a Chrome-style trace.
```

![运行带 --profile 的单 epoch 训练并上传 trace 到 W&B Artifact](slides/14_profiling_cell.webp)

notebook 中运行 profiling 并把生成的 `.pt.trace.json` 保存为 W&B Artifact 的完整代码：

```python
import glob

import torch
import wandb

from text_recognizer.data.base_data_module import DEFAULT_NUM_WORKERS

# make it easier to separate these from training runs
%env WANDB_JOB_TYPE=profile

batch_size = 16
num_workers = DEFAULT_NUM_WORKERS  # change this number later and see how the results change
gpus = 1  # must be run with accelerator

%run training/run_experiment.py --wandb --profile \
  --max_epochs=1 \
  --num_sanity_val_steps=0 --limit_val_batches=0 --limit_test_batches=0 \
  --model_class=ResnetTransformer --data_class=IAMParagraphs --loss=transformer \
  --batch_size={batch_size} --num_workers={num_workers} --precision=16 --gpus=1

latest_expt = wandb.run

try:  # add execution trace to logged and versioned binaries
    folder = wandb.run.dir
    trace_matcher = wandb.run.dir + "/*.pt.trace.json"
    trace_file = glob.glob(trace_matcher)[0]
    trace_at = wandb.Artifact(name=f"trace-{wandb.run.id}", type="trace")
    trace_at.add_file(trace_file, name="training_step.pt.trace.json")
    wandb.log_artifact(trace_at)
except IndexError:
    print("trace not found")

wandb.finish()
```

屏幕下方显示的模型规模与训练摘要：
- 可训练参数量：**`14.0 M`**（精确值 `size/nparams = 13988756`），非可训练参数 `0`，估算参数显存 **`27.978 MB`**，磁盘 `state_dict` 大小 **`56.06 MB`**（精确值 `56.06463`）。
- 1 个 epoch 共 **`68/68`** 步，耗时 **`00:41`**（**`1.66 it/s`**），最终 `train/loss = 3.17363`（进度条显示 `3.21`），`optimizer/lr-Adam = 0.001`，`trainer/global_step = 49`。

### Lightning 终端汇总表

不装任何额外可视化工具，Lightning 就会在终端直接打印 `FIT Profiler Report`（`Profile stats for: records`）：

![PyTorch Lightning 终端输出的 FIT Profiler Report 表格](slides/15_profiler_table.webp)

屏幕表格中的关键数据：
- **总耗时**：`Self CPU time total: 2.599s`；`Self CUDA time total: 1.059s`。
- 代表性行：

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | CUDA total | CUDA time avg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ProfilerStep*` | 11.35% | 294.868ms | 49.54% | 1.287s | 321.870ms | 114.338ms | 28.584ms |
| `[pl][profile]run_training_batch` | 0.13% | 3.446ms | 36.32% | 944.000ms | 314.667ms | 261.182ms | 87.061ms |
| `[pl][profile][LightningModule]TransformerLitModel.op...` | 25.07% | 674.865ms | 36.10% | 940.537ms | 313.512ms | 261.182ms | 87.061ms |
| `[pl][profile][Strategy]SingleDeviceStrategy.backward` | 15.43% | 401.089ms | 15.50% | 402.835ms | 100.709ms | 20.000us | 5.000us |
| `[pl][profile][Strategy]SingleDeviceStrategy.training...` | 0.44% | 11.485ms | 13.76% | 357.620ms | 89.405ms | 348.263ms | 87.066ms |
| `cudaMemcpyAsync` | 11.98% | 311.379ms | 11.98% | 311.379ms | 5.190ms | 0.000us | 0.000us |
| `cudaStreamSynchronize` | 7.05% | 183.343ms | 7.05% | 183.343ms | 11.459ms | 0.000us | 0.000us |
| `Optimizer.step#Adam.step` | 1.49% | 38.691ms | 6.26% | 162.708ms | 40.677ms | 16.895ms | 4.224ms |
| `cudaLaunchKernel` | 5.41% | 140.733ms | 5.41% | 140.733ms | 14.623us | 0.000us | 0.000us |

虽然练熟了也能从这张文本表里读出信息，但**它不是最友好的查看方式**。接下来分别用两种更好的视图：**更宏观的 TensorBoard Overview**，和**更微观的 Chrome Trace Viewer**。

---

## 11. TensorBoard 中的高层统计

训练脚本已把 profiling 数据同步保存到 **Weights & Biases（W&B）**，而 W&B 原生集成了 **TensorBoard**，直接在 run URL 后拼 `/tensorboard` 就能打开。

![在 W&B 中打开 TensorBoard 的链接与 GPU Summary 指标说明](slides/16_tensorboard_links.webp)

notebook 提供了当前运行链接和示例运行链接：

```python
your_tensorboard_url = latest_expt.url + "/tensorboard"
print(your_tensorboard_url)
# https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-labs-lab05_training/runs/2t9rkgoi/tensorboard

example_tensorboard_url = "https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-training/runs/67j1qxws/tensorboard?workspace=user-cfrye59"
print(example_tensorboard_url)
```

### Overview 面板核心指标解读

打开 TensorBoard 的 **PYTORCH_PROFILER** 标签页，左侧 **Views** 下拉框可切换多种视图，这里先看 **Overview**：

![TensorBoard PyTorch Profiler Overview 面板（示例运行 67j1qxws）](slides/17_tensorboard_overview.webp)

示例运行（`67j1qxws` / `denim-spaceship-16`）屏幕上的全部数据：
- **Configuration**：`Number of Worker(s): 1`，`Device Type: GPU`。
- **GPU Summary（GPU 0）**：
  - **Name**：`NVIDIA GeForce GTX 1070 with Max-Q Design`
  - **Memory**：`7.93 GB`
  - **Compute Capability**：**`6.1`**——相当于 GPU 硬件的粗粒度“版本号”，决定支持哪些高级特性（不直接代表算力或显存大小）。
    - notebook 补充：**Compute Capability ≥ 7** 的卡才配备 **Tensor Cores**，面板里会额外显示 Tensor Core 使用率；如果新卡上没看到 Tensor Core 利用率，应切换到半精度/混合精度（notebook 原文写到浮点精度切换，具体见文末勘误）。
  - **GPU Utilization**：**`91.71 %`**——**最核心的指标**，代表整个训练步中**GPU 上实际在执行 CUDA kernel 的时间占比**（与 `!nvidia-smi` 和 W&B System 面板里的值一致）。
  - **Est. SM Efficiency**：**`91.5 %`**；**Est. Achieved Occupancy**：**`56.81 %`**——这两个是比利用率更底层的 GPU 硬件使用指标；不像利用率，它们通常不可能、有时也没必要拉到 100%，进一步优化需要 CUDA 编程专家，因此**我们的首要目标就是把 GPU Utilization 推到 90% 以上**。
- **Execution Summary（表格与右上角环形图）**：

| Category | Time Duration (us) | Percentage (%) |
| --- | ---: | ---: |
| **Average Step Time** | **2,380,961** | **100** |
| **Kernel** | **2,183,696** | **91.71**（环形图内标注 `91.7%`） |
| Memcpy | 16,807 | 0.71 |
| Memset | 19 | 0 |
| Runtime | 0 | 0 |
| DataLoader | 0 | 0 |
| CPU Exec | 113,012 | 4.75 |
| Other | 67,427 | 2.83 |

为什么一定要让右上角环形图尽量变成**一整圈纯蓝色的 Kernel**？
- **GPU 是整个训练系统里最贵的硬件，也是最难靠软件继续压榨的部分**；
- **优秀的性能优化原则是：让瓶颈落在最难优化的那个环节上**（Optimized code has the bottleneck on the hardest piece to optimize）。因此我们希望 90%～99.9% 的时间都花在 GPU 执行 Kernel 上，而数据拷贝（Memcpy）、数据加载（DataLoader）和其他 CPU 计算只占极小比例。

### 别漏掉底部的 Performance Recommendation

![往下滚动后才能看到的 Performance Recommendation 区域](slides/18_performance_recommendation.webp)

Charles 提醒：**很多屏幕上不往下滚根本看不到页面最底部的 Performance Recommendation（性能优化建议）**。
- 如果代码有明显低垂果实（例如没开多进程数据加载、GPU 利用率很低），这里会直接给出具体修复建议。
- 本示例的 GPU 利用率和 SM Efficiency 已经很高，所以显示 **`N/A`**。
- 每次看 TensorBoard Profiler 都要顺手滚到底部检查一遍，但**它抓不到所有问题，给出的建议也偏通用**；想知道自己代码里到底卡在哪，必须深入看 **Trace**。

---

## 12. Chrome Trace Viewer 导览：前向、反向、kernel 与优化器

所有计算本质上都是**随时间展开的过程**。汇总表只能告诉你总量，想真正看懂 `training_step` 里 CPU 和 GPU 在每一微秒各自在干什么，就需要 **Chrome Trace Viewer**（最初为 Chromium 浏览器开发，因此在 Chrome/Edge/Opera 等 Chromium 系浏览器下体验最好；有时会与广告拦截插件冲突）。

![notebook 中嵌入的 W&B Trace Viewer](slides/19_trace_embedded.webp)

notebook 既可以把 W&B 托管的 `training_step.pt.trace.json` 通过 `IFrame` 嵌进 notebook，也建议直接点击打开全屏的 W&B 界面操作，交互流畅得多。

### 整体布局：时间轴、CPU 调用栈与 GPU 流

![W&B 全屏界面中的 Chrome Trace Viewer 总览（trace-2t9rkgoi）](slides/20_trace_overview.webp)

![视频提示：随时暂停画面细看 trace 细节](slides/21_trace_pause_overlay.webp)

打开 `trace-2t9rkgoi` 的 `training_step.pt.trace.json`，界面自左向右是**时间轴**（`0 ms` 到 `1,500 ms`，涵盖 `ProfilerStep#2` 到 `ProfilerStep#5` 连续几个训练步），自上而下分三层：
1. **上半部分 `thread 70 (python3)`**：**CPU 主线程**。彩色的向下堆叠条状图叫**冰柱图（icicle chart）**，代表**调用栈（call stack）**——**最顶层是最高抽象级别的方法，往下每一层是它内部调用的子方法**。
2. **中下部分 `thread 1137 (python3)`**：另一个 CPU 线程，专门跑**反向传播（backward pass）**。
3. **最底部 `python3 (pid 0): GPU 0` / `stream 7`**：**GPU 执行流（CUDA stream）**。

点击调用栈顶层的彩色块，下方详情栏显示：

![点击调用栈顶层查看 Lightning 的 optimizer_step](slides/22_trace_optimizer_step.webp)

- Title：`[pl][profile][LightningModule]TransformerLitModel.optimizer_step`
- Category：`user_annotation`；Start：`229.645 ms`；Wall Duration：**`316.744 ms`**；Self Time：`224.734 ms`；External id：`5940`。

再往调用栈深处点，就能看到更底层的操作，比如 Adam 优化器内部调用的乘法、开方、除法：

![点击调用栈底层查看 aten::mul_ 操作](slides/23_trace_aten_mul.webp)

- Title：**`aten::mul_`**（`aten` 是 PyTorch 底层的张量数学库，负责对接 `cudnn` 等具体后端）；Category：`cpu_op`；Start：`536.677 ms`；Wall Duration：**`7.870 ms`**；Self Time：`0.017 ms`；External id：`14323`。

### 用搜索框定位前向传播：ResNet → Transformer → Softmax

初次看到密密麻麻的 trace 很容易懵。**定位自己的方法是用右上角搜索框搜熟悉的名字**。本模型是 `ResnetTransformer`（先用 ResNet 编码图像，再用 Transformer 解码成文本）：

1. 搜 **`resnet`**（匹配 `296` 项）：高亮的块位置比较靠上，因为 `resnet` 是较高层抽象；如果搜 `convolution`，高亮块就会更靠下。这标出了每个训练步**前向传播的起点**。

![搜索 resnet 高亮图像编码阶段（296 个匹配）](slides/24_trace_search_resnet.webp)

2. 搜 **`transformer`**（匹配 `238` 项）：高亮紧接在 ResNet 之后的**前向传播第二阶段**（把图像特征解码为文本）。

![搜索 transformer 高亮文本解码阶段（238 个匹配）](slides/25_trace_search_transformer.webp)

3. 使用画面左侧的**浮动工具栏**（从上到下依次为选择、拖拽平移、**缩放 zoom（上下双箭头）**、时间测量；工具栏本身可以拖走避免遮挡），切换到缩放工具放大单个前向传播区间：

![使用浮动工具栏中的缩放工具放大前向传播](slides/26_trace_zoom_tool.webp)

4. 放大后的**完整前向传播（约 220 ms–330 ms）**：左边是 ResNet 前向，中间经过一段 `aten::type_as` / `cudaStreamSynchronize`，右边是 `TransformerDecoder` 前向，最后以 **`aten::softmax` / `aten::_softmax`**（从 logits 算概率分布）结束前向传播。

![放大后的前向传播：ResNet、同步块、TransformerDecoder 与 softmax](slides/27_trace_forward_zoom.webp)

### 定位反向传播：独立线程、从 Loss 倒推到首层卷积

向右平移，就能看到下方的 **`thread 1137 (python3)`**。**反向传播非常容易辨认**：
- 第一，它运行在**与前向传播分离的独立线程**里；
- 第二，直接在搜索框输 **`backward`**（匹配 **`4624`** 项）即可全部高亮。

![向右平移看到独立线程 thread 1137 上的反向传播](slides/28_trace_backward_thread.webp)

![搜索 backward 并选中反向传播起点的 NllLoss2DBackward0](slides/29_trace_search_backward.webp)

顺着时间轴从左到右看反向传播：
- **起点**是计算损失的梯度：**`NllLoss2DBackward0`**（Start `333.128 ms`，Wall Duration `0.069 ms`）；
- **终点**一路向右滚动到最末端，可以看到它以 **`ConvolutionBackward`**（ResNet 第一层卷积的反向）结束——确实是从后往前穿过整个网络。

### CPU 与 GPU 的异步协作、Host→Device 拷贝与 Kernel Flow

回到前向传播起点，为了同时看清 CPU 主线程和底部的 GPU `stream 7`，先点击 `thread 1137` 左侧的小三角把它**折叠隐藏**。

在搜索框输 **`data`**（匹配 `269` 项），找到数据加载结束的位置：

![折叠反向线程并搜索 data，同时观察 CPU 主线程与底部 GPU stream 7](slides/30_trace_search_data.webp)

紧接着就能在 GPU `stream 7` 上看到前向传播的第一个 GPU 操作——**`Memcpy HtoD (Pinned -> Device)`**（从 Host 内存拷贝 batch 到 Device 显存）：

![GPU stream 7 上的第一个操作：Memcpy HtoD (Pinned -> Device)](slides/31_trace_memcpy_htod.webp)

- Start：`228.260 ms`；Wall Duration：**`1.909 ms`**；Category：`Memcpy`；Incoming flow：`async_gpu`；Preceding events：`8 events of various types`；All connected events：`6462 events of various types`。

**理解 GPU 加速神经网络代码最重要的一条心智模型：CPU 与 GPU 是异步（asynchronous）执行的！**
- 当 CPU 的一部分正忙着把 batch 数据从主机内存拷进显存时，**Python 主进程并没有干等，而是已经继续往前走过你定义的计算图，决定数据一到 GPU 就要立刻执行哪些算子**。
- 拷贝一结束，GPU 立刻启动 **CUDA kernel**（可以理解为用 C 写的、在 GPU 上高速执行的底层算子）。点开紧随拷贝之后的 kernel，名字非常晦涩：`void at::native::elementwise_kernel<128, 2, ... direct_copy_kernel_cuda ...>`，甚至很多名字属于 NVIDIA 专有库、根本没有公开文档（反映具体选用了哪种快速矩阵算法）。

![点击 GPU 上的 CUDA kernel 查看底层名称与 Incoming flow](slides/32_trace_kernel.webp)

比起硬啃 kernel 名字，更重要的是**把它关联回你写的 Python / PyTorch 高层代码**。点击详情里的 **`Incoming flow: async_gpu`**，界面会画出一条从 CPU 指向 GPU 的连线（Flow Event ID `62565`，Category `async_cpu_to_gpu`）：

![通过 async_gpu 流向线把 GPU kernel 映射回 CPU 侧的发射点](slides/33_trace_async_flow.webp)

沿着这条连线往上找一个运行时间较长的 kernel（例如 `maxwell_fp16_scudnn_fp16_128x64_relu_medium_nn_v0`），向上追溯到 CPU 调用栈，就能定位到它来自我们的 **`aten::conv2d`**（Start `230.068 ms`，Wall Duration `0.455 ms`）：

![沿调用栈向上定位到 CPU 侧的 aten::conv2d](slides/34_trace_conv2d.webp)

**观察连线方向和 GPU 条带颜色的黄金判据**：
- 理想情况下，**CPU 应该远远“跑在 GPU 前面”**（连线斜向右下方）：CPU 早在 GPU 实际执行之前，就已经挑好 kernel 并排进队列。因为 **GPU 永远不可能跑得比 CPU 下发任务更快**——CPU 坐在驾驶座上发号施令，但真正干重活、最贵的是 GPU，**绝不能让昂贵高速的加速器停下来等慢吞吞的主机**。
- 怎么一眼判断 GPU 有没有在等 CPU？**看底部 `stream 7` 有没有灰色的背景空隙**：全是密密麻麻的彩色块，说明 GPU 一直在满载跑 kernel，这在视觉上就等价于高 **GPU Utilization**。

### 两个反面教材：Adam 优化器空隙与 ResNet→Transformer 同步阻塞

1. **反面教材 1：`Optimizer.step#Adam.step` 的大量灰色空隙**

搜索 `Adam.step`（画面在 `198 ms–202 ms` 附近）：

![Adam.step 期间 GPU stream 7 上出现大量细碎彩色条与宽大灰色空隙](slides/35_trace_adam_gaps.webp)

- 在 `Adam.step` 期间，CPU 用 **Python 循环逐个遍历参数张量**、逐一发射乘/除/开方 kernel。
- GPU 算几千个数的乘法只要极短时间，**Python 连清理上一次函数调用的收尾工作都还没做完，GPU 就已经算完闲着了**——底部 `stream 7` 上肉眼可见**极细的彩色竖条夹杂着大片灰色空白**。
- 这是一个潜在优化点，但截至视频录制时（2022 年 8 月，PyTorch 1.12），PyTorch 官方还没有稳定内置的融合优化器（仅存在不稳定 API）；外部成熟方案是 **NVIDIA 的 `apex.optimizers`**（notebook 调侃别和卖猎豹 NFT 的 Apex Optimizers Project 搞混）。

2. **反面教材 2：ResNet 与 Transformer 交接处的 Host/Device 同步（`cudaStreamSynchronize`）**

除了肉眼找灰色空隙，还可以直接搜 **`sync`** 查找 CPU 与 GPU 之间的**同步点（synchronization）**。当 CPU 发现“我必须拿到 GPU 算出来的具体结果，才能决定下一步干什么”时，它不得不停下来等 GPU 算完并把信息传回主机，期间 GPU 就会空转。

![ResNet 与 TransformerDecoder 交接处的 aten::type_as 与 cudaStreamSynchronize 同步块](slides/36_trace_optimizer_backward.webp)

如图（`245 ms–275 ms` 之间，`model.resnet` 与 `model.transformer_decoder` 交接处）可以看到一整块宽大的 `aten::type_as` → `aten::to` → `aten::_to_copy` → `aten::copy_` → **`cudaStreamSynchronize`**。原因是代码在交接处向系统请求了 CPU 侧仅靠元数据拿不到的更详细信息，迫使 CPU 等 GPU 算完。

但 Charles 立刻给出了**务实的工程权衡**：
> **既然我们现在的 GPU 利用率已经超过 90%，在这块硬件上已经足够好了。与其为了榨取那一点点微弱提速去魔改代码、写出一堆一旦问题定义微调就碎掉的脆弱逻辑，不如直接考虑换更快的 GPU，用更短时间跑完同样的算子。**

---

## 13. 性能瓶颈排查的结论

![性能排查结论：四大低 GPU 利用率根因与进阶指标说明](slides/37_takeaways.webp)

### Host（CPU）与 Device（GPU）的心智模型

- **Host（CPU）**：速度较慢，工作在**抽象计算图**层面（“把这组权重和输入做卷积”），内存里**只保存张量的元数据（dtype、shape）**，用来挑选具体的 CUDA kernel（例如大卷积核可能选 FFT 卷积，现代 CNN 常见小卷积核通常选 Winograd 卷积）。
- **Device（GPU）**：算力强大得多，负责**真正执行数值计算**，显存里存着张量的实际内容，但**自己完全不知道下一步要算什么**，全听 CPU 指挥。

### 两条立竿见影的通用建议

1. **只专注优化前向传播，不要去专门优化反向传播**（Charles 提到这条极好的建议最早来自 **OpenAI** 的工程师）：
   - 反向传播本质上是前向传播的“转置”，前向的瓶颈会自动变成反向的瓶颈，**把前向优化好了，反向自然跟着快**；
   - 前向传播由我们自己写的 Python 代码直接控制，更容易推理；
   - **前向传播是动态建图过程**（每行 Python 都在往计算图里加节点），更容易产生 Python 瓶颈；一旦前向结束进入反向，**计算图已经固定（static）**，PyTorch 自己就能做充分的底层优化，反向基本“自己就能照顾好自己”。
2. **在显存装得下的前提下，尽量把 batch size 调大**：
   - Python 花整整几毫秒去查表选 kernel 的固定开销，**如果算的是只有几个元素的小矩阵，GPU 几纳秒就算完了**，Python 甚至还没退出发起调用的那个函数；
   - **如果算的是几百万、几十亿元素的大矩阵，GPU 一次就能忙上几毫秒甚至几秒**，Python 侧的调度开销就被彻底淹没了，GPU 利用率自然拉满。

### 别急着买更贵的卡：先看四大常见低利用率根因

**在把 GPU 利用率打满之前，不要买更快的 GPU！**（如果当前利用率只有 50%，全世界最快的 GPU 最多也只能给你不到 2 倍加速，但价格肯定超过 2 倍。）

notebook 总结了导致低 GPU 利用率的 **4 大常见元凶及解法**：

| 常见问题 | 现象与原因 | 解决思路 |
| --- | --- | --- |
| **1. CPU 太弱** | 大家配机器只盯 GPU、在 CPU 上省钱，结果训练卡在 CPU 调度和数据处理上 | 配好一点的 CPU（例如 AMD Threadripper） |
| **2. `training_step` 里写了太多 Python** | Python 非常慢；在训练步里动态建类、遍历字节、读写磁盘，一次 `__init__` 可能比跑一整层网络还久 | 在 trace 里找低利用率区间，对照看 CPU 正在跑什么 Python 代码并清理 |
| **3. 不必要的 Host/Device 同步** | 代码里出现依赖张量具体数值的判断（如 `if xs.mean() >= 0`），会强行触发 CPU/GPU 同步甚至把数据拷回主机 | 尽量改写成纯张量/数组运算，消除同步点 |
| **4. 卡在 DataLoader** | CPU 除调度 GPU 外还要读盘、走网络、做数据增强；如果没能在前向/反向结束前准备好下一批数据，就会成为瓶颈 | 升级计算/内存/网络硬件；软件上参考 PyTorch 论坛 Ross Wightman 经典贴；CV 用 **FFCV**，NLP 用 **Hugging Face Datasets（Arrow）** 与 **FastTokenizers** |

### 超越“利用率”：警惕假高利用率与真正的黄金指标

notebook 的 **Further steps in making DNNs go brrrrrr** 提醒，**GPU 利用率只是最容易量化的初筛指标，高利用率 ≠ 性能已最优**：
- **死锁也能 100% 利用率**：分布式训练中 GPU 之间的同步事件也被算作 kernel，发生死锁时利用率可能显示 **100%**，但其实一点有用功都没干。
- **盲目升精度也会拉高利用率**：把精度换成双精度 `--precision=64`，GPU 算得更慢、显得更忙、利用率更高，但对 loss 和准确率毫无帮助。
- **更好的标尺**：配合看 **examples per second（每秒处理样本数）**；而终极黄金标准是 **decrease in loss per second（每秒 loss 下降量）**——虽然它把模型设计、超参和工程优化混在一起，不够直接指导单点改动，但归根结底，**让 loss 降得更快、更早拿到好模型才是唯一目标**。

Charles 分享的真实体验：**花一点时间按这套流程做一次快速审计，往往只改一行 Python 代码，就能把白白花钱让 GPU 闲置的坑填上，轻松拿到 20%～50% 的提速**。

---

## 14. Exercises

![Lab 05 的两道课后练习](slides/38_exercises.webp)

本集留了两道练习，Charles 建议**最值得花时间的是第一道——亲自泡在 trace 里看一遍**：

1. **🌟 对比 `num_workers=0` 与 `DEFAULT_NUM_WORKERS`**
   - PyTorch 加速数据加载最核心的特性之一是 **`MultiprocessingDataLoader`**（在独立进程里拼 batch，与前向/反向并行）。
   - **坑点**：PyTorch 默认把 `DataLoader` 的 `num_workers` 设为 **`0`**（关闭多进程），几乎在所有场景下都会导致极低的 GPU 利用率；本代码库则根据可用 CPU 数设置了 `DEFAULT_NUM_WORKERS`。
   - **动手**：把 profiling 单元里的 `num_workers` 改成 `0` 重新跑一遍，对比两份 trace 的**总耗时（顶部时间轴）**和**GPU 利用率**；如果用自己的硬件，也可以和 Colab 对比并把 W&B 报告分享出来。无法运行的话可直接看 notebook 提供的左右对比链接（左侧进程内加载 vs 右侧多进程加载）。

2. **🌟🌟 修复一个带满身 bug 和糟糕风格的文件（`training/fixme.py`），通过全部 flake8 检查并补写测试**
   - notebook 用 `%%writefile training/fixme.py` 生成了一个既算错了（要求给张量每个元素加 5 再求和，却直接 `return 1`）、测试也错了（`assert False`）、代码风格还稀烂的文件（无用 import、`from numpy import *`、缺 docstring、缺类型标注、缩进混乱）。
   - 依次运行 `black` 自动格式化 → `pre-commit run --files training/fixme.py` 过全部检查（`flake8`、`flake8-import-order`、`flake8-docstrings`、`darglint`、`flake8-annotations`）→ 正确实现函数并补齐测试 → `!pytest training/fixme.py` 验证通过。

---

## 15. 工程经验

1. **给任何强制规范留“逃生阀”**：用 `pre-commit` + `black` + `flake8` 自动化统一风格时，一定要配好 `extend-ignore`、`per-file-ignores` 和 `exclude`，遵循 PEP 8 的“知道什么时候该不一致”，否则工具会因为太烦人而被团队绕开。
2. **把 `shellcheck` 装进编辑器，给每个 bash 脚本加上 `set -uo pipefail`**：shell 脚本是中等规模项目最隐蔽的 bug 来源；静态检查 + 严格模式能把静默失败变成立刻暴露的大声失败。
3. **测试设计的核心是“省排障时间”而不是堆数量**：
   - 测试集中放 `tests/`、写好 docstring（照顾六个月后正在救火的自己）；
   - 先写零外部依赖的极简核心测试——通过的测试帮你快速排除外部库嫌疑；
   - 既测报错路径也测正常路径（happy path），但不要把对快速变动第三方库的脆弱假设写死进测试；
   - 用 `doctest` 把文档示例变成可执行测试，防止文档腐烂。
4. **ML 训练必配分级记忆测试（`--overfit_batches 1`）**：用假数据和 `--fast_dev_run` 在无 GPU 的 CI 里测“脚本能跑通”，再通过调节 `MAX_EPOCHS` 与经验 `CRITERION`，按预算在消费级 GPU（5–10 分钟）或高端卡（1 小时）上跑单 batch 过拟合测试，验证“模型真的能学”。
5. **性能排查先看宏观利用率，再进 Trace 看异步流与同步点**：
   - 先看 TensorBoard Overview 的 **GPU Utilization** 和页面最底部的 **Performance Recommendation**；
   - 再进 Chrome Trace Viewer 看 GPU stream 有无灰色空隙、用 `Incoming flow` 把慢 kernel 映射回 Python 代码、搜 `sync` 抓 `cudaStreamSynchronize`；
   - **只优化前向传播、尽量放大 batch size、先把 `num_workers` 开起来**；GPU 利用率打满前绝不盲目买更贵的卡，超过 90% 后则要权衡“脆弱代码微调”与“换更快硬件”的性价比。
   - **不要迷信单一利用率数字**：分布式死锁和 `--precision=64` 都能造出虚假高利用率，最终要结合吞吐（examples/s）和每秒 loss 下降量评估。

---

## 16. 数字核对与口播勘误

| 项目 | 视频口播 / 字幕 | 屏幕 / 代码实际内容 | 说明 |
| --- | --- | --- | --- |
| PyTorch / pytest 拼写 | 自动字幕多次识别为 `pi torch`、`pi test`、`pi charge lighting`、`resmet`、`com2d`、`atom`、`collab` | **`PyTorch`**、**`pytest`**、**`PyTorch Lightning`**、**`ResNet`**、**`Conv2d`**、**`Adam`**、**`Colab`** | 英文自动字幕常见同音误识别，正文均按屏幕准确写法记录 |
| `Tensor Cores` 精度说明 | notebook 文本写“switch to single precision floating point numbers” | 实际开启 Tensor Core 加速通常指**半精度/混合精度（FP16 / BF16，如命令中的 `--precision=16`）**或 TF32，而非传统 FP32 | 屏幕 notebook 单元格原文如此，此处注明以免误解 |
| GPU 利用率数字 | 口播在介绍 Overview 时说目标“90% or higher”，后文提到当前“at 90% GPU utilization” | TensorBoard 示例运行 `67j1qxws` 屏幕精确显示：**GPU Utilization `91.71 %`**（环形图内显示 **`91.7%`**）、**Est. SM Efficiency `91.5 %`**、**Est. Achieved Occupancy `56.81 %`** | 口播取整，正文以屏幕精确数值为准 |
| 终端表 vs TensorBoard 面板 | 视频在终端展示的是当前 notebook 运行（`2t9rkgoi`），随后点开的 TensorBoard 标签页是示例运行（`67j1qxws` / `denim-spaceship-16`），Trace Viewer 又回到 `trace-2t9rkgoi` | 两者的单步时长与硬件不同（`67j1qxws` 为 `GTX 1070 with Max-Q Design`，Average Step Time `2,380,961 us`；`2t9rkgoi` 终端 `Self CPU time total: 2.599s`，`Self CUDA time total: 1.059s`） | 正文已按对应运行 ID 区分记录，避免混用 |
| 记忆测试默认参数与 notebook 调用 | 脚本默认 `MAX_EPOCHS=100`、`CRITERION=1.0`（目标消费级 GPU <5 分钟）；notebook 单元格里传 `max_epochs=1000`、`loss_criterion=0.05`（约 10 分钟） | 与屏幕 `12_memorization_script.png` 完全一致 | 两者对应不同严格度的记忆测试档位 |

---

## 17. 本集关键链接速查

| 资源 | 链接 |
| --- | --- |
| 本集视频 | https://www.youtube.com/watch?v=D65SlCSoS-0 |
| Lab 05 Colab Notebook | https://fsdl.me/lab05-colab |
| FSDL 2022 Labs 仓库 | https://github.com/full-stack-deep-learning/fsdl-text-recognizer-2022-labs |
| ShellCheck | https://www.shellcheck.net/ |
| Unofficial Bash Strict Mode | http://redsymbol.net/articles/unofficial-bash-strict-mode/ |
| pytest 官方文档（7.1.x） | https://docs.pytest.org/en/7.1.x/ |
| Codecov | https://about.codecov.io/ |
| Python doctest 文档 | https://docs.python.org/3/library/doctest.html |
| Great Expectations | https://docs.greatexpectations.io/docs/ |
| PyTorch Lightning Profiler 教程 | https://pytorch-lightning.readthedocs.io/en/1.6.1/advanced/profiler.html |
| PyTorch TensorBoard Profiler 教程 | https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html?highlight=profiler |
| Chrome Trace Viewer 文档 | https://www.chromium.org/developers/how-tos/trace-event-profiling-tool/ |
| NVIDIA apex.optimizers | https://nvidia.github.io/apex/optimizers.html |
| Ed Yang: PyTorch Internals | http://blog.ezyang.com/2019/05/pytorch-internals/ |
| Horace He: Making Deep Learning Go Brrrr From First Principles | https://horace.io/brrr_intro.html |
| 示例 TensorBoard Profiler（`67j1qxws`） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-training/runs/67j1qxws/tensorboard?workspace=user-cfrye59 |
| 示例 Trace（`trace-67j1qxws`） | https://wandb.ai/cfrye59/fsdl-text-recognizer-2022-training/artifacts/trace/trace-67j1qxws/latest/files/training_step.pt.trace.json |

---

## 18. 附录：本集时间线

| 时间 | 内容 |
| --- | --- |
| 00:00 | 开场与 Lab 05 总览：lint、测试与性能排查 |
| 00:51 | 用 `pre-commit` 自动化运行 `black`、`flake8` 与插件，配置逃生阀 |
| 03:30 | `tasks/lint.sh`、shell 脚本常见陷阱与 `shellcheck` |
| 04:53 | Unofficial Bash Strict Mode（`set -uo pipefail`）与避免静默失败 |
| 05:42 | 从 `assert` 到 `pytest`、`metrics.py` 测试与 `codecov` 覆盖率报告 |
| 07:13 | `tests/` 目录组织与 `check_and_warn` 的测试设计（含哪些测试不写） |
| 08:08 | 用 `doctest` 把文档示例变成可执行测试（`first_appearance`） |
| 08:57 | 数据测试简介与训练记忆测试（`test_memorize_iam.sh` / `--overfit_batches 1`） |
| 11:15 | 用 PyTorch Profiler 与 Lightning `--profile` 排查模型速度，查看终端汇总表 |
| 13:37 | TensorBoard Profiler Overview：GPU Utilization、Execution Summary 与 Performance Recommendation |
| 16:13 | Chrome Trace Viewer 导览：调用栈、`optimizer_step`、`aten::mul_` |
| 18:15 | 搜索 `resnet`、`transformer` 并缩放查看前向传播至 `softmax` |
| 19:44 | 独立线程上的反向传播：从 `NllLoss2DBackward0` 到首层卷积 |
| 20:21 | `Memcpy HtoD`、CUDA kernel、CPU/GPU 异步执行与 `Incoming flow` 追溯 `aten::conv2d` |
| 23:30 | 反面教材：`Adam.step` 的 GPU 空隙与 ResNet→Transformer 的 `cudaStreamSynchronize` |
| 25:19 | 性能排查核心建议：只优化前向、增大 batch size、四大低利用率根因与 20%–50% 提速经验 |
| 27:59 | 两道课后练习（`num_workers=0` 对比与修复 `fixme.py`）及总结收尾 |
