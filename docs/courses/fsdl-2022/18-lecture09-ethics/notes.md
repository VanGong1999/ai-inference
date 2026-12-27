# Lecture 09: Ethics（FSDL 2022）学习笔记

> **课程**：Full Stack Deep Learning 2022（第 18 集 / Lecture 09）
> **视频**：[Lecture 09: Ethics (FSDL 2022)](https://www.youtube.com/watch?v=7FQpbYTqjAA)（时长 1:25:02，发布于 2022-10-03）
> **讲师**：Charles Frye
> **课程主页**：[fullstackdeeplearning.com/course/2022/lecture-9-ethics/](https://fullstackdeeplearning.com/course/2022/lecture-9-ethics/)
> **字幕来源**：YouTube 自动生成英文字幕（专有名词、论文标题、URL 与图表数字均以课堂屏幕为准）

![封面页 Lecture 09 Ethics](slides/001_title.webp)

---

## 课程导览与整体结构

本讲是 Full Stack Deep Learning（FSDL）2022 秋季课程的收官讲座之一，主题为 **AI 与机器学习伦理（Ethics）**。Charles Frye 开场将整堂课划分为四个递进层次：

- **00 Context（背景与心智框架）**：伦理课为什么难讲、本讲不讲什么、以及贯穿全课的**三大核心主题**——**对齐（Alignment）**、**权衡（Trade-offs）**与**谦逊（Humility）**。
- **01 Tech Ethics（科技伦理）**：作为整个科技行业的一部分，ML 从业者同样面对公众信任崩塌、监管介入、碳排放与暗黑设计模式（Dark Patterns）等工程伦理困境。
- **02 ML Ethics（机器学习伦理）**：深度学习本身特有的伦理问题——统计误差、算法公平性与数学不可能性定理、可解释性、训练数据同意权、自主武器，以及 ML 与医学文化的碰撞。
- **03 AI Ethics（人工智能伦理）**：炒作与“AI 蛇油（AI Snake Oil）”、通用人工智能与自我改进系统带来的前沿风险、有效利他主义，以及面向工程师的务实行动指南。

![课程议程 Agenda](slides/002_agenda.webp)

---

## 00 Context：如何思考伦理问题

### 0.1 “所有伦理课都是错的，但有些是有用的”

Charles 借用统计学家 George Box 的名言（“All models are wrong, but some are useful”）开篇定调：**所有伦理课本质上都是不完整的（wrong），但有些依然极具实用价值（useful）**。原因在于：

1. **话题极度敏感且带有强烈个人与政治色彩**：课堂上不可避免会触及刑事司法、战争武器、气候变化、企业治理等具有高度争议的现实议题。
2. **绝无可能在一小时多里穷尽所有伦理流派与问题**。
3. **本讲的目标不是灌输结论，而是帮助你识别并直面真实世界的具体伦理困境**，在头脑中建立起三大高频 recurring themes：**对齐（Alignment）**、**权衡（Trade-offs）**、**谦逊（Humility）**。

![所有伦理课都是错的但有些有用](slides/003_all_ethics_lectures_wrong.webp)

讲师用三个直观而震撼的现实画面引入什么是“具体案例（Specific cases）”：
- **自动化狙击枪塔 / 智能武器（Robo-snipers）**：以色列在西岸使用计算机视觉辅助瞄准的自动武器系统。
- **刑事司法中的保释与量刑算法（COMPAS）**：ProPublica 曝光的风险评分工具，涉及种族差异与量刑公平。
- **生成式 AI 艺术（AI Art）**：在未经画师明确同意的情况下，基于互联网海量艺术作品训练出的文生图模型，引发版权与生计争议。

![具体伦理案例：自动武器、COMPAS 与 AI 艺术](slides/004_concrete_cases.webp)

### 0.2 什么是“伦理”？维特根斯坦的实用主义定义

给“Ethics（伦理）”下精确的哲学定义非常困难。Charles 引用哲学家 **Ludwig Wittgenstein（维特根斯坦）** 的名言：**“一个词的意义在于它在语言中的使用”（The meaning of a word is its use in the language）**。

与其死抠词典定义，不如直接看人们在日常和专业语境中如何使用“ethics”这个词：当大家谈论“伦理问题”时，往往指向那些**存在价值冲突、涉及多方利益受损、没有纯技术标准答案的决策场景**。

![维特根斯坦与伦理的定义](slides/005_wittgenstein_what_is_ethics.webp)

为了说明人类语言的模糊边界，屏幕还展示了一则著名语言学/网络迷因 *Something Something Soup Something*：按“汤（soup）”的直觉定义，番茄汤显然是汤，但一碗加了牛奶的麦片（cereal）、岩浆（lava）或海洋算不算汤？在日常交流中大家都能听懂“汤”的意思，却很难写出一个无懈可击的形式化定义。**“伦理”也是如此——定义模糊并不妨碍我们严肃讨论具体问题。**

![Something Something Soup Something 概念边界类比](slides/006_something_soup_something.webp)

### 0.3 本讲“不讲什么”：拒绝空洞的电车难题

Charles 明确指出，**本讲不会花时间讨论传统伦理学派（功利主义、义务论、美德伦理学）或“电车难题（Trolley Problems）”**。

屏幕引用了 *Current Affairs* 的漫画讽刺电车难题的荒谬脱离现实（图中假设“一颗被邪恶机器人控制的小行星正飞向地球，而机器人里装满了孤儿，但同时小行星里蕴藏着治疗白血病的解药……”）。在自动驾驶等真实工程领域，**“撞老人还是撞小孩”这类极端假设几乎从未构成真正的工程瓶颈**；真正害死人或伤害社会的，往往是数据偏差、虚假宣传、忽视长尾故障、激励错位等更日常、更系统的工程问题。

![不讲伦理学派和电车难题](slides/007_no_trolley_problems.webp)

如果想听另一种视角，Charles 推荐观看 **Sergey Karayev 在 2021 年 FSDL 上讲授的 Ethics 课程**（2021 年课程视频：[YouTube](https://www.youtube.com/watch?v=9x2z0q5j-fQ)），两版课程各有侧重，互为补充。

![Sergey 2021 年 FSDL 伦理课推荐](slides/008_sergey_2021_lecture.webp)

不过 Charles 保留了 2021 年讲座中一个非常精彩的思想隐喻——作家 **David Foster Wallace** 著名的毕业典礼演讲 **“This is Water（这就是水）”**：

> 两条年轻的鱼在游泳，遇到一条年长的鱼游过来打招呼说：“早上好孩子们，今天的水怎么样？”两条小鱼游了一会儿，其中一条忍不住问另一条：“**水到底是什么东西？**”

![这就是水隐喻](slides/009_what_is_water.webp)

**“什么是水？”翻译到工程语境，就是“什么东西因为太过习以为常而隐没到了背景之中（What is vanishing into the background?）”**。在科技行业和机器学习研发中，那些我们默认如此、从不质疑的假设（比如“数据越多越好”“点击率高就是产品好”“技术本身是中立的”），恰恰是最容易滋生伦理盲区的“水”。

![隐没在背景中的默认假设](slides/010_vanishing_into_background.webp)

---

### 0.4 贯穿全课的三大核心主题

Charles 提出，接下来在科技伦理、ML 伦理和 AI 伦理三个层面，我们将反复看到**三个核心主题**：

1. **对齐（Alignment）**：我们**真正想要的目标**，与我们**实际用来优化的代理指标（Proxy）**之间存在偏差。
2. **权衡（Trade-offs）**：几乎不存在让所有利益相关方同时满意的“帕累托完美解”，伦理决策本质上是在不同群体与价值之间做艰难取舍。
3. **谦逊（Humility）**：面对高度复杂的社会技术系统，工程师必须承认自己认知的局限，保持敬畏与克制。

![三大核心主题：对齐、权衡与谦逊](slides/011_three_themes.webp)

#### 主题一：对齐与代理问题（Alignment & The Proxy Problem）

在机器学习与控制系统里，**对齐问题（Alignment Problem）本质上是代理问题（Proxy Problem）**：我们试图通过优化一个**易于测量、可微分的代理目标（Proxy）**，来间接实现一个**难以形式化的真实目标（True Objective）**。

屏幕引用了论文 [arXiv:2102.03896](https://arxiv.org/abs/2102.03896) 的经典示意图：
- 横轴是**代理指标（Proxy）**，纵轴是**真实目标（True）**。
- 在优化初期（曲线前半段），提升代理指标确实能带动真实目标同步上升。
- 但一旦过度优化（Over-optimization），曲线就会迎来拐点并急剧下降——**代理指标继续飙升，真实目标却彻底崩塌**（即古德哈特定律 Goodhart's Law：“当一个测量指标变成目标时，它就不再是一个好的测量指标”）。

![对齐与代理问题曲线](slides/012_alignment_proxy_problem.webp)

这种现象在机器学习中随处可见：
- **训练损失 vs 验证损失（Train Loss vs Validation Loss）**：过度优化训练集损失最终导致过拟合，验证集损失反升。
- **嵌入空间效用（Embedding Utility）**：屏幕左侧曲线展示了不同数据量（`10^2`、`10^3`、`10^4`）下，随优化步数增加，真实效用（True utility）先升后降的典型倒 U 型轨迹。

![机器学习中的代理问题](slides/013_proxy_problems_ml.webp)

代理问题绝不仅仅存在于 AI 中，它贯穿整个人类制度史。Charles 举了一个著名的苏联计划经济案例（出自 1962 年 *Krokodil* 杂志，被 Alec Nove 等经济学家引用）：

> 苏联坦波夫（Tambov）一家生产硫化机（vulcanising machine）的工厂，因为产品定价是按**每吨重量（weight）**计算的，而不是按性能计算的。结果工厂为了多赚钱，把机器越造越重——后来他们把机器**减重了一半**，不仅功能完全正常，反而更好用了，但按照官方按吨计价的规定，价格反而暴跌！

**当你按重量付钱时，你得到的就是废铁；当你按点击率优化推荐系统时，你得到的就是标题党和极端情绪。**

![苏联硫化机按重量定价的代理问题案例](slides/014_proxy_problems_soviet.webp)

关于复杂系统与激励错位，Charles 推荐了两篇必读经典文献：
1. **John Gall 的《Systemantics》（系统论）**：深入剖析复杂系统如何以意想不到的方式失效。
2. **Steven Kerr（1975）的《On the Folly of Rewarding A, While Hoping for B》（论奖励 A 却指望得到 B 的愚蠢）**：管理学与激励设计领域的传世名篇，直接揭示了人类组织和算法设计中几乎所有对齐失败的根源。

![Systemantics 与 Kerr 激励错位经典文献](slides/015_systemantics_folly_rewarding_a.webp)

#### 主题二：权衡（Trade-offs）

**权衡产生于不同利益相关方（Stakeholders）的诉求冲突**。屏幕图示中，同一个 AI 系统周围环绕着多类截然不同的群体：
- **终端用户（Users）**
- **员工与开发者（Employees）**
- **投资者与股东（Investors）**
- **受系统间接影响的社会公众与边缘群体（Society / Bystanders）**

没有任何技术魔法能让所有人的利益在所有维度上同时最大化。

![多利益相关方之间的权衡](slides/016_tradeoffs_stakeholders.webp)

在软件工程中，我们早已坦然接受“没有银弹，一切皆权衡”。屏幕引用了 Mark Richards 与 Neal Ford 的《Fundamentals of Software Architecture》中的核心名言，以及软件架构界的口头禅 **“It depends（视情况而定）”**。

![软件架构中的权衡文化](slides/017_tradeoffs_software_arch.webp)

在机器学习工程中也是如此：
- 屏幕左侧展示了经典的 **CNN 准确率（Accuracy）vs 计算量（G-FLOPs）帕累托前沿（Pareto Front）**：从 MobileNet、ShuffleNet 到 ResNet、DenseNet、SENet、NASNet，想提精度就得付算力与延迟代价，不存在免费午餐。
- 屏幕右侧引用了数据工程名宿 **Josh Wills** 的推文，幽默地点出工程师对技术权衡习以为常。

![CNN 帕累托前沿与工程权衡](slides/018_tradeoffs_pareto_front.webp)

但 **“伦理权衡是困难模式（Ethical trade-offs are hardmode）”**！原因在于：
1. **难以量化**：延迟可以用毫秒衡量，显存可以用 GB 衡量，但**隐私、尊严、公平、社会信任**很难放进同一个标量损失函数里比较。
2. **影响深远且不可逆**：技术选型错了可以重构，伦理权衡错了可能毁掉一个人的自由、健康甚至生命。
3. **没有统一客观的“最优解”**：不同文化、政治立场与价值体系会给出截然不同的帕累托选点。

![伦理权衡是困难模式](slides/019_ethical_tradeoffs_hardmode.webp)

#### 主题三：谦逊（Humility）

面对对齐困境和困难模式的权衡，**谦逊（Humility）是唯一恰当的工程姿态**。屏幕再次引用了《Systemantics》中的警世格言：
- **复杂系统极其难以预测与控制，任何自以为“我用纯技术就能一劳永逸解决社会问题”的傲慢，往往是灾难的起点。**
- 承认我们不知道自己不知道什么（unknown unknowns），主动倾听领域专家与受影响群体的声音。

![谦逊是面对复杂系统的恰当态度](slides/020_humility_response.webp)

#### 贯穿三大主题的底层支柱：用户导向（User Orientation）

Charles 总结 Context 章节时强调：**以用户为导向（User orientation）是支撑对齐、权衡与谦逊三大主题的共同基石**。

无论做对齐（真正对齐用户长期福祉而非短期点击）、做权衡（把受影响的人类置于决策中心），还是保持谦逊（真正走出去观察用户如何使用系统、系统如何伤害用户），**把人放在第一位，而非把模型指标放在第一位**，是做好 ML 伦理的出发点。

![以用户为导向支撑三大主题](slides/021_user_orientation.webp)

---

## 01 Tech Ethics：科技行业无法再忽视伦理

进入第一大主体章节，Charles 提醒大家：**在成为 ML 工程师之前，我们首先是科技行业（Tech Industry）的一员**。科技行业过去十年积累的伦理账单，已经让整个行业付出了沉重代价，任何 ML 团队都无法置身事外。

![科技行业无法承受忽视伦理的代价](slides/022_tech_cannot_ignore_ethics.webp)

### 1.1 科技行业的“丑闻十年”与公众信任崩塌

过去十年（2012–2022），科技行业丑闻频发，彻底扭转了公众对硅谷“用科技让世界更美好”的浪漫想象：
- **Theranos**：医疗检测骗局，创始人 Elizabeth Holmes 被判重罪。
- **Uber**：系统性破坏监管（Greyball）、职场文化丑闻、无人车致死事故。
- **Cambridge Analytica（剑桥分析）**：Facebook 用户数据被大规模滥用并用于精准政治操纵。
- **Facebook / Instagram 吹哨人 Frances Haugen**：曝光内部明知算法加剧青少年心理健康恶化与社会极化，却为流量利益按兵不动。
- **加密货币与金融骗局**：缺乏监管的狂热与欺诈。

![科技行业过去十年的丑闻](slides/023_tech_decade_of_scandal.webp)

民调数据清晰记录了公众态度的剧烈反转。屏幕展示了 **Public Affairs Pulse Survey（2013 vs 2021）** 的对比数据——**“公众对科技公司做正确事情的信任度”大幅暴跌**：
- **2013 年**：高达 **71%** 的受访者表示信任科技公司（Trust），仅 **26%** 表示不信任（Distrust）。
- **2021 年**：信任比例腰斩至 **47%**，而不信任比例飙升至 **50%**（首次超过信任者）。

![2013至2021年公众对科技公司信任度暴跌](slides/024_distrust_tech_2013_2021.webp)

**公众不信任的直接后果，就是强硬的政府监管介入（Regulatory Intervention）**。屏幕展示了 **Gallup（盖洛普）民调** 关于“是否应该加强对大型科技公司的监管”的结果：
- **2019 年 vs 2021 年**：要求加强监管（More regulation）的比例持续走高，绝大多数美国民众（跨党派共识）认为政府应该对科技巨头施加更严格的限制，与 **2011 年**民众普遍反感政府干预互联网的态度形成鲜明反差。

对工程师而言，这意味着一个非常现实的教训：**如果行业不能建立有效的自律与伦理标准，外部立法者就会替你制定规则——而且外部监管往往粗糙、滞后且极具破坏力。**

![公众不信任引发监管介入](slides/025_distrust_regulatory_intervention.webp)

### 1.2 向邻近领域学习：土木工程与人类受试者研究

科技行业并不是人类历史上第一个“靠技术改变世界、又因技术事故引发公愤”的领域。Charles 指出，我们可以从两个成熟邻近领域汲取历史教训：**传统工程（如加拿大工程师）** 与 **生物医学/社会科学的人类受试者研究（Human Subjects Research）**。

![向邻近学科学习伦理规范](slides/026_learn_from_nearby_fields.webp)

#### 历史教训一：1907 年魁北克大桥坍塌与加拿大“铁戒”誓言

- **1907 年 8 月 29 日**，正在施工中的加拿大**魁北克大桥（Quebec Bridge）**因设计计算失误与管理傲慢突然坍塌，**造成 75 名工人死亡**（1916 年重建时中跨吊装再次坠落，又造成 13 人死亡）。

![1907年魁北克大桥坍塌事故](slides/027_quebec_bridge_1907.webp)

这场惨痛的工程灾难催生了加拿大工程界延续百年的自律传统——**工程师的使命仪式（The Ritual of the Calling of an Engineer）** 与 **铁戒（Iron Ring）**：
- 每位加拿大工科毕业生都会在宣誓仪式上戴上一枚粗糙的铁戒（佩戴在惯用手的**小指**上，据说最早由魁北克大桥的残骸铁锻造，写字画图时戒指会摩擦纸面，时刻提醒工程师肩上的生命重量）。
- 誓词由作家 **Rudyard Kipling（吉卜林）** 撰写，宣誓者承诺绝不因仓促、疏忽或利益妥协而交付劣质工程，时刻保持**谦逊（Humility）**与对公众安全的敬畏。

![加拿大工程师铁戒与宣誓词](slides/028_canadian_iron_ring_oath.webp)

#### 历史教训二：人类受试者研究监管与 Facebook 情绪传染实验

生物医学与心理学研究在历史上同样犯过骇人听闻的伦理罪行，从而催生了严密的国际伦理法规：
- **1947 年《纽伦堡法典》（Nuremberg Code）**：针对二战纳粹人体实验确立了**知情同意（Informed Consent）**等十项基本原则。
- **1964 年《赫尔辛基宣言》（Declaration of Helsinki）**：世界医学协会制定的医学人体实验伦理准则。
- **1973/1974 年美国《国家研究法案》（National Research Act）**：在曝光**塔斯基吉梅毒实验（Tuskegee Syphilis Study）**等丑闻后出台，正式建立了 **IRB（机构审查委员会，Institutional Review Board）** 制度——在学术界，任何涉及人类受试者的实验，都必须事先通过 IRB 伦理审查。

![人类受试者研究的伦理法规演进](slides/029_human_subjects_regulation.webp)

然而，科技公司一直在绕过这套规范。最经典的反面教材是 **2014 年 Facebook 情绪传染实验（Emotional Contagion Study）**，论文发表在顶级期刊 *PNAS* 上：
- Facebook 与康奈尔大学研究者合作，在**未获得用户明确知情同意**的情况下，悄悄操纵了近 **689,003 名**用户的信息流（News Feed）：
  - 一组用户减少正面情绪帖子曝光（Positivity Reduced），另一组减少负面情绪帖子曝光（Negativity Reduced）。
- 屏幕柱状图显示了实验统计结果：
  - **减少正面帖子（Positivity Reduced）**后，用户发帖中正面词比例显著下降（约 -0.1%），负面词比例显著上升（约 +0.04%）。
  - **减少负面帖子（Negativity Reduced）**后，用户发帖中负面词比例下降（约 -0.07%），正面词比例上升（约 +0.06%）。
- 虽然论文声称“用户注册时勾选了服务条款（ToS）”，但在全球引发轩然大波：科技公司每天都在对亿万真实人类做大规模 A/B 测试和心理干预，却几乎不受任何类似 IRB 的外部审查！

![Facebook 情绪传染实验与结果柱状图](slides/030_facebook_emotional_contagion.webp)

### 1.3 科技行业的两大具体伦理困境

Charles 挑选了两个与软件和 ML 工程师日常工作最贴近的具体困境深入剖析：
1. **碳排放与气候变化（Carbon Emissions）**
2. **暗黑模式与欺骗性设计（Dark Patterns & Deception）**

![科技行业的两大具体伦理困境](slides/031_concrete_dilemmas_tech.webp)

---

#### 困境一：算力、碳排放与气候变化

人为温室气体（CO2e）排放导致的气候变化，本质上是一个**跨代际的利益相关方权衡问题（Intergenerational Trade-off）**——屏幕用了一幅辛辣的漫画：**“未来人 George Jetson 起诉当代人”**。当代人享受着廉价能源与无限算力的红利，却把气候灾难的成本外部化、转嫁给没有投票权的未来世代。

![气候变化是跨代际权衡](slides/032_climate_change_tradeoffs.webp)

从**对齐（Alignment）**视角看，碳排放也是一个经典的**负外部性（Negative Externalities）未计入目标函数**的代理问题：
- 屏幕左/右对比清晰展示了企业优化曲线的错位：如果只最大化**原始利润（Raw Profit）**而不把碳排放等社会成本计入价格（未定价的外部性），企业就会疯狂消耗高碳能源、过度训练模型；只有把外部性内部化（如碳税或自觉的碳预算），利润才与社会净福祉对齐。

![碳排放是经典的对齐与外部性问题](slides/033_co2e_alignment_problem.webp)

具体到深度学习，**算力任务消耗电力，而电力直接对应二氧化碳当量（CO2e）排放**。屏幕引用了 **Emma Strubell 等人（2019）** 的里程碑论文 *Energy and Policy Considerations for Deep Learning in NLP* 中的 **Table 3（碳排放对比表）**，数据触目惊心：

| 消费/训练活动 | CO2e 排放量（磅，lbs） |
|---|---|
| 单人往返飞行（纽约 ↔ 旧金山，1 passenger） | **1,984 lbs** |
| 人均年度碳排放（全球平均，Human life, avg, 1 year） | **11,023 lbs** |
| 美国人均年度碳排放（American life, avg, 1 year） | **36,156 lbs** |
| 一辆美国汽车全生命周期排放（含制造，US car including fuel, 1 lifetime） | **126,000 lbs** |
| Transformer（big）单次训练（GPU） | **192 lbs** |
| Transformer（big）+ 神经架构搜索（w/ neural architecture search） | **626,155 lbs**（约相当于 **5 辆美国汽车终生排放量**！） |

**工程启示**：真正吃掉天量碳排放的，往往不是一次标准训练，而是**盲目的大规模超参数搜索与神经架构搜索（NAS）**。

![Strubell et al. 深度学习训练碳排放对比表](slides/034_compute_power_co2e_table.webp)

好消息是，**工程师只需做一个极低成本的架构决策——切换云数据中心区域（Cloud Region）——就能把碳排放直接降低近 50 倍（nearly 50x）！**

屏幕展示了 **Patterson 等人（2021）** 论文 *Carbon Emissions and Large Neural Network Training* 中的各云厂商区域电网碳强度（`g CO2e / kWh`）对比图：
- **最清洁区域（水电/核电/可再生能源为主）**：例如加拿大蒙特利尔（`northamerica-northeast1`，GCP）仅约 **20 g CO2e/kWh**，法国、瑞典、瑞士、俄勒冈（`us-west1`）等也极低。
- **最高碳区域（煤电为主）**：例如澳大利亚悉尼、印度、美国中西部部分火电区或东亚部分机房，高达 **700–900+ g CO2e/kWh**。
- 仅仅把训练任务从高碳区迁移到低碳区，**无需牺牲任何模型精度，也不增加开发工作量，就能立减数十倍碳排放**。

![切换云区域可降低近50倍碳排放](slides/035_cloud_regions_50x_emissions.webp)

为了降低实践门槛，社区已经推出了一批优秀的开源碳排放追踪工具：
- **ML CO2 Impact**（[mlco2.github.io/impact](https://mlco2.github.io/impact/)）：在线计算器，输入硬件型号（如 A100/V100）、训练时长、云服务商与区域，即可快速估算碳足迹。
- **CodeCarbon**（[codecarbon.io](https://codecarbon.io/)）：轻量级 Python 库，只需几行代码集成到训练脚本中，就能实时监测 GPU/CPU 功耗并结合所在地区电网碳强度自动记录 CO2e 排放。

![碳排放估算与监控工具：ML CO2 Impact 与 CodeCarbon](slides/036_carbon_tooling.webp)

---

#### 困境二：暗黑模式（Dark Patterns）与欺骗性软件设计

Charles 指出，在互联网软件的某些角落，**公然欺骗用户竟然是被默许甚至被当作“增长技巧”的**。

屏幕展示了一个真实的电商网站“伪造稀缺感”案例：网页上赫然写着“仅剩 XX 分钟促销”和“当前有 X 人正在浏览此商品”。打开网页源码一看，所谓的“实时浏览人数”根本不是后端统计，而是一段彻头彻尾造假的客户端 JavaScript 代码（完整抄录自屏幕）：

```javascript
var count = Math.floor((Math.random() * 11) + 4);
$("#views").text(count);
```

短短两行代码，每次刷新随机生成一个 `4` 到 `14` 之间的整数塞进 `#views` 元素里，制造“大家都在抢”的虚假紧迫感！

![电商网站伪造浏览人数的 JavaScript 代码](slides/037_deception_in_software.webp)

即使是大公司，也常常陷入“**从表达不清滑向蓄意欺骗的温水煮青蛙（Slippery slope from inclarity to deception）**”。屏幕展示了 **Google 搜索广告标签从早期到 2020 年的演变史**：
- 早期广告背景有明显的彩色底纹（淡黄/淡绿/淡紫）和醒目的“Sponsored Links”区块，用户一眼就能区分广告与自然搜索结果。
- 随后的十余年间，底色越来越淡直至变成纯白，边框逐步消失，标签从彩色方块缩小为极小的绿色 `Ad`，再到 2020 年变成与网页 Favicon 几乎融为一体的黑色粗体小字 **`Ad`**。
- 每一次微调都“只模糊了一点点”，每次 A/B 测试都显示“广告点击率涨了几个百分点”，最终结果是**普通用户几乎无法分辨哪条是花钱买的广告、哪条是自然结果**。

![Google 搜索广告标签逐渐隐身的历史演变](slides/038_google_ads_frog_boiling.webp)

UX 专家 Harry Brignull 创办的 [deceptive.design](https://www.deceptive.design/)（原 darkpatterns.org）系统归纳了 **12 种常见的暗黑设计模式（Dark Patterns）**：
1. **Trick Questions（陷阱问题）**：用双重否定或绕口令诱导用户勾选同意。
2. **Sneak into Basket（偷偷加购）**：结账时悄悄往购物车里塞入保险或附加商品。
3. **Roach Motel（蟑螂旅馆）**：一键注册/订阅极其丝滑，取消订阅却要打客服电话、寄信或藏在五层菜单之后。
4. **Privacy Zuckering（隐私扎克伯格化）**：通过复杂默认设置诱导用户公开远超意愿的个人隐私。
5. **Price Comparison Prevention（阻止比价）**：故意隐藏单价或捆绑计价，让用户难以横向比较。
6. **Misdirection（视觉误导）**：把“同意追踪/付费升级”按钮做得又大又亮，把“拒绝/跳过”做成灰暗小字。
7. **Hidden Costs（隐藏费用）**：直到支付最后一步才弹出高额手续费、税费或运费。
8. **Bait and Switch（诱饵调包）**：引导用户做 A 操作，实际触发的却是 B 结果。
9. **Confirmshaming（羞辱式确认）**：拒绝弹窗的按钮写成“不，我宁愿多花冤枉钱/我不在乎健康”。
10. **Disguised Ads（伪装广告）**：把广告做成下载按钮或正常内容列表的样子骗点击。
11. **Forced Continuity（强制续费）**：免费试用结束时悄悄扣款，事前毫无提醒，事后难以退订。
12. **Friend Spam（骚扰好友）**：索取通讯录权限后，冒充用户本人向所有联系人狂发垃圾邀请邮件。

![deceptive.design 总结的 12 种暗黑设计模式](slides/039_dark_patterns_taxonomy.webp)

很多曾经被硅谷奉为圭臬的 **“增长黑客（Growth Hacking）”** 经典案例，其实都踩在伦理甚至法律的灰色红线上：
- **LinkedIn 好友垃圾邮件集体诉讼**：LinkedIn 曾以“导入联系人”为名，冒充用户向通讯录所有人发送多轮提醒邮件，最终因涉嫌欺骗用户与骚扰，**赔付了 1,300 万美元达成和解**。
- **Hotmail 经典的 “PS: I love you. Get your free email at Hotmail”**：在用户每封发出的私人邮件末尾自动追加推广签名，虽成就了病毒式增长的教科书案例，却也开启了未经充分显式授权劫持用户通信渠道的先例。

![增长黑客的伦理与法律红线：LinkedIn 诉讼与 Hotmail 签名](slides/040_growth_hacking_linkedin_hotmail.webp)

更危险的是，**机器学习与大规模自动化 A/B 测试会把这种短期投机成倍放大（ML can make this worse with A/B testing）**：
- 屏幕左侧的对齐曲线直观对比了 **短期注册量（Sign-Ups）vs 长期用户价值（Long-Term Value）**：当产品团队用多臂老虎机（Bandits）或推荐算法疯狂优化短期注册/点击率时，算法会**自动发现并放大各种暗黑模式**（哪怕产品经理原本没打算骗人！），最终把长期留存、品牌声誉和用户信任彻底透支。
- 屏幕右侧展示了典型的 A/B 测试对比卡片（Example A vs Example B）：短期指标胜出的设计，往往正是以牺牲用户知情权或长期满意度为代价的。

![ML 与 A/B 测试如何放大暗黑模式与短期指标陷阱](slides/041_ml_ab_testing_worse.webp)

### 1.4 更深层的根源：私营企业的对齐困境与应对之道

为什么明知暗黑模式和碳排放有害，科技公司还是屡禁不止？Charles 一针见血地指出：**这些具体伦理问题嵌套在一个更大的对齐问题之中——私营企业的目标函数是市值（Market Cap）与季度财报，而非社会净交付价值（Net Value Delivered）**。

就像苏联硫化机工厂按吨计价一样，当资本市场只奖励短期增速、日活（DAU）和营收时，理性逐利的企业就会不断逼近甚至突破伦理底线。

![私营企业的市值与净交付价值对齐困境](slides/042_private_enterprise_alignment.webp)

面对这种结构性压力，工程师能做什么（**What is to be done?**）？Charles 给出了两条务实原则：
1. **更长远的时间视野（Longer-term thinking）**：哪怕纯从商业角度看，过度收割信任终将招致用户流失、员工离职和严厉监管（如前述 2013→2021 的信任崩塌）；用长期留存（LTV）和品牌护城河去说服管理层，比单纯道德说教更有效。
2. **真正以用户为中心的设计（User-centered design）**：把用户视为目的而非流量耗材，主动拒绝欺骗性交互，用真实产品价值赢取增长。

![科技伦理的应对之道：长期主义与用户中心设计](slides/043_tech_ethics_what_to_do.webp)

![Tech Ethics 章节小结](slides/044_tech_ethics_summary.webp)

---

## 02 ML Ethics：机器学习特有的伦理挑战

如果说 Tech Ethics 适用于所有互联网产品，那么 **ML Ethics 则直击深度学习技术本身的独特属性**。Charles 开门见山地指出，机器学习伦理问题正在走向台前，其根源在于 ML 与传统确定性软件的**两大本质差异**。

![机器学习伦理问题正在走向台前](slides/045_ml_ethics_overview.webp)

### 2.1 为什么 ML 会引发传统软件没有的伦理难题？

#### 本质差异一：将“人类可读数据”转化为“计算机可读数据”

传统软件处理的是高度结构化、由人工明确定义的抽象语法树（AST）或关系数据库字段；而现代深度学习（尤其是计算机视觉与自然语言处理）能够直接解析**非结构化、富含社会意义的人类可读数据**——如人脸图像、医疗影像、自然语言文本、监控视频与音频。

这带来了前所未有的能力跃迁（例如从一张小狗照片中直接提取语义，而不是靠人手工编写规则），但也意味着**历史上隐含在人类语言、影像与社会记录中的一切偏见、隐私与权力不平等，都会毫无过滤地被算法吸收并自动化放大**。

![将人类可读数据转化为计算机可读数据](slides/046_human_legible_data.webp)

#### 本质差异二：机器学习本质上是“一直在犯错”的统计系统

传统软件的 Bug 通常是确定性的，修完一个逻辑错误就能保证 100% 不再复发；但**机器学习模型基于概率统计，本质上必然包含不可消除的随机误差（ML involves being wrong all the time）**。

这意味着部署一个 ML 系统时，你**不是在决定“会不会出错”，而是在决定“把错误分配给谁、以什么比例出错、由谁承担出错的代价”**。

![机器学习是必然持续犯错的统计模型](slides/047_ml_being_wrong_randomness.webp)

---

### 2.2 每个 ML 从业者都必须深思的四个核心问题

围绕上述特性，Charles 提出了**四个你必须能给出深思熟虑答案的问题（Four questions you should have thoughtful answers to）**：

1. **公平性与偏见（Fairness & Bias）**：你的模型是否对特定人群存在系统性偏见？为什么绝对公平在数学上往往不可能？
2. **可解释性与问责制（Explainability & Accountability）**：当模型做出影响他人生计与自由的决定时，你能解释原因并承担责任吗？
3. **训练数据同意权与治理（Data Consent & Governance）**：用来训练模型的数据是从哪里来的？数据创作者知情并同意了吗？
4. **军事与自主武器（Autonomous Weapons）**：你的技术边界在哪里？你如何看待 ML 驱动的武器系统？

![四个必须深思的 ML 伦理问题](slides/048_four_ml_ethics_questions.webp)

---

#### 问题一：公平性与算法偏见——COMPAS 案例与不可能性定理

算法公平性最经典的教科书案例来自美国刑事司法系统中的 **COMPAS（Correctional Offender Management Profiling for Alternative Sanctions）** 算法：
- 由商业公司 **Northpointe（现 Equivant）** 开发，用于预测被告在保释或假释后**再次犯罪（Recidivism）的风险评分（1–10 分）**，供法官在决定是否准予保释或量刑时参考。

![COMPAS 刑事司法风险评分系统简介](slides/049_compas_overview.webp)

2016 年，调查新闻机构 **ProPublica** 发表了轰动全球的独立审计报告 *Machine Bias*，统计了佛罗里达州布劳沃德县（Broward County）的真实历史数据。屏幕清晰展示了 **ProPublica 的审计结果表格（Prediction Fails Differently for Black Defendants）**：

| 错误类型与指标 | 白人被告（White） | 黑人被告（African American） |
|---|---|---|
| **被标为高风险，但实际未再犯罪（假阳性率，FPR）** | **23.5%** | **44.9%**（几乎是白人的 **2 倍**！） |
| **被标为低风险，但实际再次犯罪（假阴性率，FNR）** | **47.7%**（接近黑人的 **2 倍**！） | **28.0%** |

ProPublica 据此指控 COMPAS 对黑人被告存在严重种族歧视：一个无辜不打算再犯的黑人被告，被系统误判为“高风险”的概率是白人被告的近两倍！

![ProPublica 对 COMPAS 的独立审计结果表格](slides/050_compas_propublica_audit.webp)

然而，Northpointe 公司随后反驳称：**COMPAS 是完全公平的！** 因为从另一个同样合理的公平性定义——**阳性预测值 / 校准度（PPV，Positive Predictive Value）**——来看，在被评为“高风险”的人中，黑人和白人实际再次犯罪的比例几乎完全一致（大约都在 60% 左右）。

**究竟是谁在撒谎？答案是：谁也没撒谎——这是基础代数注定的数学矛盾！**

卡内基梅隆大学学者 **Alexandra Chouldechova（2017）** 用一行极其简洁的代数恒等式证明了**算法公平性的不可能性定理**。屏幕推导公式完整抄录如下：

- 设某群体的**基础犯罪率 / 患病率（Prevalence）**为 $p$，**假阳性率**为 $\text{FPR}$，**假阴性率**为 $\text{FNR}$，**阳性预测值**为 $\text{PPV}$，则恒有：

$$\text{FPR} = \frac{p}{1 - p} \cdot \frac{1 - \text{PPV}}{\text{PPV}} \cdot (1 - \text{FNR})$$

![Chouldechova 算法公平性代数公式](slides/051_chouldechova_formula.webp)

屏幕接着将上述公式做了一个极具洞察力的移项整理：令 $R = \frac{p}{1-p}$（基础比率比值），将三个公平性指标移到等式右边，分别记为 $A = \text{FPR}$、$B = \frac{1-\text{PPV}}{\text{PPV}}$、$C = 1-\text{FNR}$，对两个群体（群体 1 与群体 2）分别有：

$$R_1 = \frac{A_1}{B_1 \cdot C_1}, \qquad R_2 = \frac{A_2}{B_2 \cdot C_2}$$

![移项后的 Chouldechova 公平性方程](slides/052_chouldechova_rearranged.webp)

**结论一目了然**：只要两个群体在历史数据中的基础比率（Prevalence）不同（$R_1 \neq R_2$），**就不可能在数学上同时满足 $\text{FPR}_1 = \text{FPR}_2$、$\text{FNR}_1 = \text{FNR}_2$ 和 $\text{PPV}_1 = \text{PPV}_2$**（除非模型准确率达到完美的 100%）。

普林斯顿大学教授 **Arvind Narayanan** 在著名的 FAT* 2018 演讲 *21 Fairness Definitions and Their Politics* 中进一步指出：**学术界已经提出了至少 21 种彼此冲突的数学公平性定义**，每一种定义背后都隐含着特定的政治哲学与价值立场，不存在纯数学的“一键公平开关”。

![Arvind Narayanan 的 21 种公平性定义及其政治含义](slides/053_narayanan_21_fairness.webp)

屏幕回到带标注的 Chouldechova 公式再次强调：**当不同群体的基础比率不同时，FPR、FNR 和 PPV 三者之中必然至少有一个无法相等**。选择优先保证哪一个指标，是一个**伦理与政治权衡（Trade-off）**，绝不是纯优化问题。

![基础比率不同时 FPR、FNR 与 PPV 必然无法同时相等](slides/054_compas_formula_annotated.webp)

更进一步，Charles 提醒大家：**所谓“不公平”在现实世界中的伤害程度并不是固定不变的（The impact of "unfairness" is not fixed）**。
- 如果模型输出决定的是“把一个人关进监狱剥夺自由”，那么高假阳性率（FPR）带来的代价是灾难性的；
- 如果模型输出决定的是“是否给某人发放免费帮扶资源或免费体检”，同样的假阳性率造成的伤害则小得多，反而是假阴性率（FNR，漏掉需要帮助的人）更致命。

![不公平在现实中的影响并非固定不变](slides/055_impact_of_unfairness_not_fixed.webp)

为了让大家亲身体验这种难以两全的权衡，Charles 推荐了 **Google Research 开发的交互式贷款审批公平性模拟器**（*Attacking Discrimination with Smarter Machine Learning*）：你可以自己动手拖动不同群体的贷款审批阈值（Threshold），直观看到如何在“总利润最大化”“群体通过率相等（Demographic Parity）”与“真阳性率相等（Equal Opportunity）”之间被迫做取舍。

![Google 交互式贷款公平性权衡模拟器](slides/056_google_loan_fairness_tool.webp)

COMPAS 事件直接引爆了整个学术界对算法公平性的研究热潮，催生了 **ACM FAccT（Fairness, Accountability, and Transparency）** 顶级学术会议（屏幕展示了 FAccT 2022 的论文浪潮）。

![ACM FAccT 2022 公平性研究浪潮](slides/057_facct_research.webp)

但是，Charles 随即抛出一个比“怎么调公平参数”更尖锐、更根本的工程拷问：**“这个模型一开始到底该不该造出来？（But should this model be built at all?）”**

屏幕引用了后续两项极具讽刺意味的实证研究：
- **COMPAS 的整体预测准确率其实只有大约 65%（~65%）**，而且使用了高达 **137 个**问卷特征的专有黑盒算法！
- 达特茅斯学院研究者（Dressel & Farid, 2018）测试发现：**把简单的案件信息交给没有任何法律背景的普通众包网民（类似陪审团/外行人类），他们的平均预测准确率同样是 ~65%**！
- 另一项研究发现：**仅用“年龄”和“既往犯罪次数”两个最简单特征组成的线性规则，准确率也同样达到 ~65%**！

![COMPAS 约65%准确率与普通人及简单基线的对比](slides/058_compas_65_percent_baselines.webp)

此外，机器学习研究者 **Moritz Hardt** 的推文与休斯顿 **哈里斯县（Harris County）** 诉讼和解案例进一步戳破了 COMPAS 的另一层**代理问题（Proxy Problem）**：
1. **“再次被捕（Re-arrest）”并不等于“再次犯罪（Recidivism）”**——它高度取决于警方在哪些社区投入了更多警力巡逻！用“再被捕记录”作为“再犯罪”的代理标签，本质上是在拟合警务偏见。
2. 很多被告没有按时出庭（Failure to Appear），根本不是因为“穷凶极恶想逃跑”，而仅仅是因为**忘记了日期、请不了假或没有交通工具**。哈里斯县在放弃现金保释与严苛算法、改用**低成本的短信提醒、灵活出庭时间和交通补助**后，不仅大幅降低了未出庭率，还避免了无数无辜穷人被迫滞留监狱。

**深刻启示**：在急着训练复杂深度学习模型之前，先问问**是否存在更简单、更廉价、更人道的非 AI 解决方案**！

![Moritz Hardt 推文与哈里斯县非算法替代方案](slides/059_failure_to_appear_alternatives.webp)

---

#### 偏见的另一重来源：代表性不足与测试盲区

算法偏见不仅仅出现在刑事司法，在最日常的计算机视觉里同样普遍。MIT 研究者 **Joy Buolamwini**（*Gender Shades* 论文作者）在开发项目时震惊地发现：**主流商业现成人脸检测 API 竟然完全无法识别她的深色皮肤面孔——直到她戴上一张纯白色的面具，摄像头才立刻识别出“这是一张人脸”！**

![Joy Buolamwini 戴白色面具才被商业人脸检测识别](slides/060_joy_buolamwini_face_detection.webp)

Charles 指出，**这其实不是 AI 发明的新问题，而是工程史上反复出现、在 ML 时代变得格外刺眼的老问题**：
- 屏幕左侧：某款自动感应洗手液机（infrared soap dispenser），由于红外反射校准只在浅色皮肤上做过测试，面对深色皮肤的手伸过去毫无反应，垫一张白纸才出泡沫。
- 屏幕右侧：**柯达“雪莉卡”（Kodak Shirley Cards）**——几十年来胶片冲洗的色彩基准参考卡全部使用白人女性肖像，导致早期彩色胶片在拍摄深色皮肤人群时严重失真、缺乏层次，直到 1990 年代才推出多肤色参考卡。

![红外洗手液机与柯达雪莉卡的历史类比](slides/061_soap_dispenser_shirley_cards.webp)

针对这类代表性不足与测试盲区，Charles 给出了两条具体的工程对策：
1. **撰写并维护 Model Cards（模型卡）与 Dataset Cards（数据集卡）**（Google Model Cards 与 Hugging Face 生态已将其标准化）：明确记录模型在不同子群体（肤色、性别、年龄、地域）上的细分性能指标、已知局限与**禁止使用场景（Out-of-scope uses）**。

![Google Model Cards 与 Hugging Face 数据集卡](slides/062_model_and_dataset_cards.webp)

2. **主动拓展多元化的团队与专业网络（Diversify your networks）**：如果你团队里所有人的背景都高度同质化，你就天然看不到自己身处的“水”。屏幕列举了多个优秀的社区组织：**Black in AI**、**Diversify Tech**、**Women in Data Science（WiDS）**、**You Belong in AI**。

![拓展多元化技术社区与人才网络](slides/063_diversify_networks.webp)

同时，Charles 也用 **DALL-E 2 的“去偏见补丁”闹剧** 提醒大家 **“解决偏见问题绝非易事（Solving these problems is not easy）”**：
- 2022 年 OpenAI 为了缓解 DALL-E 2 在输入“CEO”“医生”等职业词时默认只生成白人男性的刻板印象，曾在后端采取了一种非常粗糙的“提示词注入（Prompt Injection）”策略——**偷偷在用户输入的 Prompt 后面随机追加 `"black"`、`"female"`、`"Asian"` 等人口统计学词汇**。
- 结果被网友迅速抓包：有人输入 `"a man holding a sign that says..."` 之类的提示词时，模型竟然把隐藏追加的 `"black"` 或 `"female"` 词直接渲染进了图片里的标语牌上！这恰恰印证了**事后打补丁（Band-aid fixes）往往漏洞百出**。

![DALL-E 2 隐藏追加人口统计学词汇去偏见的翻车案例](slides/064_dalle2_prompt_injection_debiasing.webp)

---

#### 问题二：可解释性、黑盒局限与问责制（Explainability & Accountability）

在很多高风险领域，**给出“为什么这样决策”的合理解释不仅是道德要求，更是刚性法律义务**：
- **欧盟 GDPR 第 71 条（Recital 71）**：明确赋予数据主体针对纯自动化决策的**获得解释权（right to obtain an explanation）**以及**对决定提出异议的权利（challenge the decision）**。

![欧盟 GDPR Recital 71 对解释权与申诉权的规定](slides/065_gdpr_right_to_explanation.webp)

- **美国 1974 年《平等信贷机会法》（Equal Credit Opportunity Act, ECOA）**：早在深度学习诞生半个世纪前，美国法律就强制规定金融机构在拒绝贷款申请时，必须向申请人**书面披露拒绝的主要原因（disclose principal reasons）**——你不能只回复一句“我们的神经网络算出来分数不够”。

![1974年美国平等信贷机会法 ECOA 要求披露拒贷主因](slides/066_ecoa_1974.webp)

那么，深度神经网络（DNN）领域常用的现成可解释性工具靠谱吗？
- 屏幕展示了计算机视觉中常用的**显著性图（Saliency Maps）**方法：原图（Input）、梯度（Gradient）、SmoothGrad、Grad-CAM、积分梯度（Integrated Gradients, IG）等，它们试图高亮“图片中哪些像素对分类结果贡献最大”。

![深度神经网络常用的现成显著性图可解释性方法](slides/067_off_the_shelf_saliency_methods.webp)

**坏消息是：这些现成方法非常不鲁棒，甚至具有强烈的误导性！**
- 屏幕引用了 **Julius Adebayo 等人（NeurIPS 2018）** 的里程碑论文 *Sanity Checks for Saliency Maps*：研究者对一个训练好的 InceptionV3 网络执行**逐层随机重置权重（Cascading Randomization）**——从顶层一直随机化到几乎整个网络变成彻底的随机数垃圾模型。
- 按理说，一个权重完全随机、预测胡说八道的模型，其“可解释性热力图”也应该变成毫无意义的雪花噪点。但实验结果令人大跌眼镜：**Guided Backprop、Guided Grad-CAM 等广受欢迎的方法，在网络彻底随机化之后，依然输出了清晰勾勒出鸟类轮廓的“漂亮热力图”！** 它们本质上只是在做类似边缘检测（Edge Detector）的图像处理，根本没有反映神经网络内部的真实推理机制！

![Adebayo et al. 显著性图健全性检查：网络随机化后热力图依然不变](slides/068_adebayo_sanity_checks.webp)

Charles 指出：**真正剖析深度神经网络的内部机制，本质上是一项极其艰难的“逆向工程（Reverse Engineering）”**，而不是调一个开源可视化包就能搞定的事。屏幕展示了该领域最前沿的硬核工作：**Distill.pub 的 Circuits 系列** 以及 **Anthropic 的 Transformer Circuits（机械可解释性，Mechanistic Interpretability）** 研究。

![真正剖析神经网络需要硬核逆向工程：Distill 与 Anthropic Transformer Circuits](slides/069_reverse_engineering_dnns.webp)

如果模型既无法解释、又被包装成“客观中立的自动化系统”，最终会滑向最危险的境地：**技术系统天然容易滋生“无人问责（Unaccountability）”**。
- Charles 重点推荐了 **Virginia Eubanks** 的著作 **《Automating Inequality》（自动化不平等）**：书中记录了美国印第安纳州等地将福利救济审批全面外包给自动化算法系统后，无数合资格的贫困家庭和残障人士因为莫名其妙的表单识别错误被自动切断医疗与食品补助，而当他们求助政府工作人员时，得到的唯一回答是“**电脑系统就是这么判的，我们也改不了**”。
- **当算法成为机构推卸责任的挡箭牌时，人类就会被困在卡夫卡式的官僚黑箱之中。**

![Virginia Eubanks 著作《自动化不平等》与技术系统问责缺失](slides/070_automating_inequality.webp)

---

#### 问题三：训练数据同意权与数据治理（Data Consent & Governance）

深度学习需要海量训练数据，而**几乎所有有价值的训练数据归根结底都是由真实人类创作或产生的**。屏幕用了一张经典的四格漫画 **“I made this”（我做的）** 讽刺当下大型模型抓取全网数据的现状：人类创作者辛辛苦苦画了一幅画/写了一段代码，模型拿过来训练完，转身宣布“看，这是我生成的！”

![训练数据来自人类创作：“I made this”漫画](slides/071_data_generated_by_humans.webp)

2022 年随着 Stable Diffusion 等文生图大模型爆发，训练数据 **LAION-5B**（包含 **58 亿 / 5.8B 张**从公开互联网抓取的图文对）引发了空前的隐私与版权风暴：
- 艺术家与工程师合作上线了查询网站 **[Have I Been Trained?](https://haveibeentrained.com/)**（允许创作者搜索自己的作品是否被收录进 LAION-5B 的 58 亿张图片中）。
- 更令人震惊的丑闻是：**一名患者竟然在 LAION 训练集中搜到了自己当年就医时的私人面部医疗照片！** 这些原本属于高度机密的医疗档案照片不知为何泄露到了公开网络并被爬虫无差别扫入开源训练数据集，永久凝固在了全球数百万份模型权重之中。

![Have I Been Trained 58亿张图像与私人医疗照片泄露进 LAION 案例](slides/072_have_i_been_trained_laion.webp)

当科技公司试图用“**从法律条款技术上讲，你发到公网就等于同意了（Technically you agreed to this）**”来搪塞时，根本无法平息创作者的愤怒：
- 屏幕左侧展示了大量商业插画师（如 Greg Rutkowski 等）的名字被成千上万次当作 Prompt 风格词调用，而画师本人分文未得甚至面临失业。
- 屏幕右侧引用了 Google Magenta 研究者 **Jesse Engel** 关于 OpenAI **Jukebox**（音乐生成模型）的推文反思：当模型直接模仿在世音乐人的独特风格与嗓音时，单纯的法律免责声明远远不够，必须认真对待创作者的尊严与生态可持续性。

![“技术上你已同意”无法令创作者信服：画师争议与 Jukebox 反思](slides/073_artists_consent_jukebox.webp)

这正在催生一个全新的领域——**数据治理前沿（New Frontier of Data Governance）**：
- **Stability AI CEO Emad Mostaque** 提出在未来版本中引入画师 **选择退出（Opt-out）** 机制（虽然围绕默认 opt-in 还是 opt-out 仍有激烈争论）。
- 音乐家兼 AI 艺术先驱 **Holly Herndon** 提出了一个极具前瞻性的概念区分：**“采样（Sampling）” vs “衍生/繁衍（Spawning）”**，主张建立面向创作者的授权协议、声音/风格版权登记与版税分成基础设施（如 Spawning.ai）。

![数据治理前沿：Emad Mostaque 的 Opt-out 与 Holly Herndon 的 Spawning 理念](slides/074_data_governance_frontier.webp)

在工程落地层面，Charles 推荐立刻采用两项务实工具：
1. **Hugging Face Dataset Cards（数据集卡）**：例如屏幕展示的 **CNN/DailyMail** 数据集卡，强制团队在写代码之前清晰回答：数据从哪来？谁拥有版权？包含哪些敏感个人信息（PII）？是否存在许可限制？

![Hugging Face CNN/DailyMail 数据集卡示例](slides/075_dataset_cards_hf.webp)

2. **Deon（Data Ethics Checklist，数据伦理检查清单）**（[deon.drivendata.org](https://deon.drivendata.org/)）：由 DrivenData 开发的开源命令行工具，可以直接在你的 Git 仓库中生成一份覆盖数据收集、存储、建模、部署全流程的伦理检查清单，并附带真实历史翻车案例，把伦理审查变成像 Code Review 一样的标准工程习惯。

![Deon 数据科学伦理检查清单工具](slides/076_deon_ethics_checklist.webp)

---

#### 问题四：ML 驱动的自主武器（Autonomous Weapons）

很多人以为“杀手机器人”只是科幻电影里的终结者，但 Charles 用新闻事实打破了幻想：**机器学习驱动的武器系统已经投入实战（ML-powered weaponry is already here）！**
- 屏幕展示了 2022 年 9 月的新闻报道：以色列军方在约旦河西岸希伯伦（Hebron）部署了由 **Smart Shooter** 公司制造的 **AI 计算机视觉辅助遥控枪塔**，能够自动识别、追踪目标并发射海绵头子弹（sponge-tipped bullets）与催泪弹。

![ML 驱动武器已投入实战：希伯伦 Smart Shooter 自动枪塔](slides/077_ml_weaponry_already_here.webp)

在国际军控讨论中，**“什么是自主武器（Autonomous Weapon）”的界线极其模糊**：
- 屏幕左上展示了以色列 **Harop 巡飞弹 / 自杀式无人机**（可在战区盘旋数小时并自主搜寻雷达信号俯冲摧毁）。
- 屏幕左下展示了美军舰艇早已服役数十年的 **密集阵近防武器系统（Phalanx CIWS）**——面对超音速反舰导弹，人类反应速度根本来不及，系统必须全自动开火拦截。
- 屏幕右侧引用了 **《经济学人》/ 斯德哥尔摩国际和平研究所（SIPRI）** 对全球 **154 种**具备自主功能的武器系统的分类统计图：它们横跨空中、陆地、海上，覆盖从“人在回路中（Human-in-the-loop）”“人在回路上（Human-on-the-loop）”到“人在回路外（Human-out-of-the-loop）”的连续光谱。

![自主武器的模糊边界：Harop 无人机、密集阵与 SIPRI 154种系统分类](slides/078_autonomous_weapon_blurry.webp)

那么，面对如此模糊的边界，国际社会还能不能有效管控？Charles 给出了一个充满历史厚重感的类比——**反步兵地雷（Anti-personnel Mines）**：
- 屏幕展示了二战时期臭名昭著的德军“**跳雷（Bouncing Betty）**”：从功能上看，地雷其实就是一种**纯粹机械触发的“自主武器”**——只要有人踩上去就会自动引爆，不管踩上去的是士兵还是战后几十年玩耍的儿童。
- 人类花了近 **100 年**的惨痛代价，才在 1997 年促成了禁止使用、储存、生产和转让杀伤人员地雷的 **《渥太华条约》（Ottawa Treaty）**。

![反步兵地雷“跳雷”与百年禁雷历史](slides/079_anti_personnel_mines_100yr.webp)

如今，类似的国际公民社会与科学家联合行动正在针对致命性自主武器系统（LAWS）展开——例如 **Campaign to Stop Killer Robots（阻止杀手机器人运动）**，推动各国签署具有法律约束力的国际公约，要求在致命武力的使用上必须保留“**有意义的人类控制（Meaningful Human Control）**”。

![《渥太华条约》与“阻止杀手机器人运动”](slides/080_campaign_stop_killer_robots.webp)

#### 小结：四个核心问题的务实态度

Charles 在屏幕总结了这四个问题及其本人的务实思考框架：
1. **偏见无法靠纯数学根除，但必须通过审计、基线对比与产品重设计来管控伤害**；
2. **现成黑盒解释工具极不可靠，高风险场景必须建立清晰的人类问责与申诉机制**；
3. **训练数据不是无主之物，建立数据卡、尊重创作者同意权与隐私治理势在必行**；
4. **军事与致命武器是每个工程师都必须提前划清的个人道德红线**。

![ML 伦理四大核心问题回顾与总结](slides/081_four_questions_recap.webp)

---

### 2.3 深度案例研究：ML 与医学的文化碰撞（ML Meets Medicine）

在 ML Ethics 章节的后半段，Charles 用 **“机器学习在医疗健康领域（尤其是新冠疫情期间）的惨痛教训”** 作为绝佳的深度案例，展示当硅谷 ML 文化撞上高度严谨的临床医学文化时，擦出了怎样的火花与宝贵经验。

![机器学习与医学文化错配带来的深刻教训](slides/082_ml_medicine_mismatch.webp)

#### 新冠疫情中的鲜明反差：生物医学大获全胜 vs ML 表现糟糕

首先，传统生物医学在 COVID-19 大流行期间交出了人类科学史上最辉煌的答卷之一：
- 仅用不到一年时间就研发并大规模部署了 **mRNA 疫苗**（辉瑞/BioNTech、Moderna）以及特效口服抗病毒药 **Paxlovid**。
- 屏幕援引《柳叶刀传染病》研究指出：新冠疫苗在投入使用的第一年里就在全球范围内**挽救了约 1,440 万（14.4M）条生命**！

![生物医学在新冠疫情中的辉煌成就：挽救1440万生命](slides/083_biomedical_covid_triumph.webp)

相比之下，**机器学习界在最关键的时刻却交出了一份极其难看的成绩单（At a crucial time, ML did not acquit itself well）**！屏幕展示了两篇发表在顶级期刊上的重磅系统综述：
1. **Roberts 等人（2021，*Nature Machine Intelligence*）**：审查了 **62 篇**（从数千篇初筛出的）使用胸部 X 光片或 CT 影像通过深度学习诊断 COVID-19 的论文，结论震动学界：**“这 62 个模型中，没有任何一个具备潜在临床应用价值（None of the models identified are of potential clinical use）”**，全部存在严重的方法学缺陷或偏见风险！
2. **Wynants 等人（2020，*BMJ*）**：审查了数百个 COVID-19 临床预测模型，同样得出结论：绝大多数模型存在极高的过拟合与偏见风险，**不建议在临床实践中使用**。

![Roberts et al. 与 Wynants et al. 对新冠 ML 诊断模型的系统性批评](slides/084_ml_covid_reviews.webp)

为什么这么多发在顶会、顶刊上声称“AUC 高达 0.99”的深度学习新冠诊断模型全军覆没？屏幕重点剖析了 **Roberts 等人曝光的一个荒唐透顶的数据集“捷径学习（Shortcut Learning）”大乌龙**：
- 在被审查的 **62 篇**论文中，竟有高达 **16 篇（16 / 62）** 犯了完全相同的低级错误：
  - 他们将来自公开渠道收集的**成年人新冠阳性胸片**作为正样本，
  - 却把 **Kermany 等人（2018）的儿科肺炎数据集（Pediatric Pneumonia Dataset，患者全都是 1–5 岁儿童！）** 当作阴性对照组！
- 结果，这些深度学习模型根本没学到任何新冠肺部病理特征，它们只学会了一个无比简单的捷径——**“分辨这是一张小孩的胸腔还是大人的胸腔”**！由于儿童和成人的肋骨比例、肺部尺寸完全不同，模型在测试集上轻松刷出接近 100% 的准确率，一上真实临床医院彻底失灵！
- 另一个常见乌龙是：重症新冠患者往往是**躺着拍床旁 X 光（AP 位）**，而健康对照者是**站着拍常规 X 光（PA 位）**，或者不同医院的 X 光片角落印有不同的金属字体标记——模型全都在偷看“是不是躺着拍的”和“医院水印”，完全没看肺！

![Roberts et al. 曝光 16/62 篇论文误用儿科肺炎数据集作对照组的低级错误](slides/085_roberts_pediatric_pneumonia_bug.webp)

#### 文化根源：希波克拉底“绝不伤害” vs 硅谷“快速行动，打破常规”

为什么会出现这种灾难？Charles 用两尊极具讽刺感的“雕像”点破了两种文化的根本冲突：
- 左侧：**希波克拉底（Hippocrates）** 的医学誓言核心——**“首先，绝不伤害（First, do no harm）”**。医学界经历了数百年血的教训，建立起随机对照试验（RCT）、双盲实验、伦理审查、长期随访等极度谨慎的验证体系。
- 右侧：一张恶搞成古罗马大理石半身像的 **Mark Zuckerberg（扎克伯格）**，底座刻着 Facebook 早年闻名硅谷的口号——**“快速行动，打破常规（Move fast and break things）”**。

![希波克拉底“绝不伤害”与扎克伯格“快速行动打破常规”的文化碰撞](slides/086_hippocrates_vs_move_fast.webp)

当“快速行动，打破常规”的硅谷创业文化直接照搬进医疗器械领域，就会酿成惨剧。屏幕展示了 **Second Sight 公司的 Argus II 视网膜植入体（仿生眼）** 真实悲剧（报道出自 *IEEE Spectrum*）：
- 数百名失明患者花掉约 **150,000 美元** 并接受高风险眼科手术，在眼球内植入了 Argus II 芯片以恢复微弱光感。
- 几年后，这家采用硅谷风投模式运作的公司陷入财务困境、转型合并，**直接宣布停产并停止维护 Argus II！**
- 一旦外部配件损坏或软件失效，这些患者不仅会**瞬间重新坠入永久黑暗**，连做一次普通核磁共振（MRI）都可能面临危险，而他们脑中和眼里永远留着一块无人维护的“电子砖头”。

![Argus II 价值15万美元的仿生眼因公司停产让患者重陷黑暗](slides/087_argus_ii_retinal_implant.webp)

#### 令人鼓舞的进步：医学标准与 ML 工程正在双向融合

好在医学界与负责任的 ML 研究者并没有止步于互相指责，而是迅速联手建立了一套**硬核的临床 AI 工程规范**——这正是全行业都值得学习的“**工程化伦理**”典范：

1. **SPIRIT-AI 与 CONSORT-AI 国际临床试验指南**：医学界将黄金标准的临床试验方案规范（SPIRIT）与报告规范（CONSORT）正式扩展到了人工智能领域，强制要求任何临床 AI 试验必须事先透明报告输入数据质量控制、人类与 AI 的交互流程、模型版本号、错误案例分析策略等。

![SPIRIT-AI 与 CONSORT-AI 医疗 AI 临床试验规范](slides/088_spirit_consort_ai.webp)

2. **《美国医学会杂志》（JAMA）对 ML 临床试验合规性的实证审计**：屏幕柱状图显示了已发表 ML 临床试验在不同合规维度上的严峻现状——虽然部分研究报告了基本指标，但在**错误案例分析（Error Analysis）**、**低质量/异常输入数据的处理机制（Low-quality data handling）**、以及**代码与模型可访问性（Code / Model Access）**等关键工程环节，合规率依然极低，清晰指明了 ML 工程师最急需补齐的短板。

![JAMA 对 ML 临床试验在错误分析、低质量数据处理与代码开放上的合规审查](slides/089_jama_clinical_trials_compliance.webp)

3. **《柳叶刀数字健康》（The Lancet Digital Health）提出的“医疗算法审计（Medical Algorithmic Audit）”六阶段闭环框架**：
   - **Stage 1：Scoping（范围界定）**——明确临床任务、目标人群与潜在危害。
   - **Stage 2：Mapping（流程映射）**——梳理数据流、标签来源与临床工作流。
   - **Stage 3：Artifact Collection（工件收集）**——整理模型卡、数据集卡与子群体测试集。
   - **Stage 4：Testing（全面测试）**——进行对抗测试、子群体公平性测试与分布外（OOD）压力测试。
   - **Stage 5：Reflection（反思与根因分析）**——联合医生与工程师评估风险是否可接受。
   - **Stage 6：Post-Audit Action（审计后行动与持续监控）**——部署上线后的漂移监测、故障熔断与定期复审。

![《柳叶刀》医疗算法审计六阶段框架](slides/090_medical_algorithmic_audit.webp)

4. **持续关注该领域的顶尖学者与机构**：Charles 推荐关注 **Stanford AIMI（斯坦福医学与影像人工智能中心）** 以及四位活跃在临床 ML 一线的权威专家——**Matt Lungren**、**Lauren Oakden-Rayner**、**Benjamin Kann** 与 **Judy Gichoya**（后者因发现深度学习竟能从普通胸片中以极高准确率意外识别出患者种族而闻名，再次警示隐蔽特征泄露风险）。

![推荐关注的医疗 AI 专家与 Stanford AIMI 中心](slides/091_stanford_aimi_researchers.webp)

![ML Ethics 章节小结](slides/092_ml_ethics_summary.webp)

---

## 03 AI Ethics：人工智能的前沿伦理与行动指南

最后一部分，Charles 把视野从当下具体的“机器学习模型”拉升到更宏大的 **“人工智能（Artificial Intelligence）”** 层面：一方面要戳破当下的**虚假炒作与“AI 蛇油”**，另一方面也要严肃审视**通用智能与自我改进系统带来的长期前沿风险**，最终落脚到工程师**明天就能落地的行动指南**。

![创造人工智能的伦理是清晰的前沿疆域](slides/093_ai_ethics_overview.webp)

### 3.1 过度炒作的真实伤害与“AI 蛇油（AI Snake Oil）”

**给产品起名和做市场宣传，本身就是一个极其严肃的伦理问题！**
- **Tesla “Autopilot（自动驾驶）”**：虽然特斯拉在免责声明的小字里反复强调“这只是 L2 级辅助驾驶，驾驶员必须时刻手握方向盘目视前方”，但正如 Charles 所言：**“如果你把它叫做‘自动驾驶（Autopilot）’，人们就会真的把它当成自动驾驶来用！”** 屏幕新闻显示，大量司机在高速公路上放手睡觉、玩手机，已导致多起致命车祸和监管调查。

![Tesla Autopilot 命名误导引发的真实安全隐患](slides/094_tesla_autopilot_hype.webp)

- **IBM Watson Health 的轰然倒塌**：当年 IBM 铺天盖地宣传 Watson 将彻底颠覆癌症诊疗，甚至声称能取代肿瘤医生；结果数年过去，临床落地一塌糊涂，2022 年 IBM 最终将 Watson Health 拆分贱卖（sold off for parts），不仅浪费了数十亿美元医疗预算，更严重透支了医院对医疗 AI 的信任。

![IBM Watson 过度炒作后被拆分出售](slides/095_ibm_watson_hype.webp)

- **Geoffrey Hinton 2017 年的著名“暴论”**：深度学习教父 Geoff Hinton 曾在 2017 年公开宣称 **“我们现在就应该停止培养放射科医生了，因为五年内深度学习将彻底超越人类放射科医生”**。五年后的 2022 年，现实狠狠打了脸——不仅放射科医生没有失业，反而**全球放射科医生依然严重短缺**！原因在于放射科医生的工作绝不仅仅是“看图分类”，还包括综合病史、与临床医生沟通、操作介入检查、承担医疗法律责任等大量复杂任务。连图灵奖得主都会陷入对技术替代人类工作的傲慢误判，再次印证了 **谦逊（Humility）** 的珍贵。

![Geoff Hinton 2017年“停止培养放射科医生”的著名误判](slides/096_hinton_radiologists_2017.webp)

普林斯顿大学教授 **Arvind Narayanan** 将大量打着 AI 旗号、实则毫无科学依据的商业骗局命名为 **“AI 蛇油（AI Snake Oil）”**。
- 屏幕展示了一个令人啼笑皆非的真实商业招聘产品案例（如 HireVue 早期面部表情评估或类似产品）：仅凭求职者一段 **30 秒的摄像头视频**，系统就敢声称通过微表情与语调分析出求职者的“五大人格（Big Five）”和岗位胜任力得分（屏幕右上卡片印着 **`ELEVE 8.98`** 等看似精密实则荒谬的数字）！
- 这本质上是披着深度学习外衣的现代 **“颅相学（Phrenology）”**——用高科技包装伪科学，对求职者造成极其荒谬的歧视。

![AI 蛇油典型案例：30秒视频打分评估求职者人格与胜任力](slides/097_ai_snake_oil_30s_video.webp)

为了帮大家练就火眼金睛，Arvind Narayanan 在屏幕上给出了 **AI 能力成熟度的三层清晰划分**（极其重要，强烈建议熟记）：

1. **感知（Perception）——真正取得突破、高度可用**：
   - 人脸识别（带公平性隐患）、医疗影像辅助筛查、语音转文字（ASR）、物体检测等。
   - *核心特征*：输入与输出之间存在稳定、客观的物理/信号映射关系。
2. **自动化判断（Automating Judgment）——充满争议、高度依赖主观标准**：
   - 垃圾邮件检测、内容审核（仇恨言论识别）、自动论文评分、简历筛选。
   - *核心特征*：连人类专家之间都经常意见不一，容易在边缘案例和文化语境上翻车。
3. **预测社会结果（Predicting Social Outcomes）——基本上是“AI 蛇油”的重灾区！**：
   - 预测罪犯是否再犯（COMPAS）、预测求职者未来工作表现、预测恐怖主义风险、预测儿童虐待或离婚率。
   - *核心特征*：人类社会高度混沌、充满不可测的偶然变量与反馈循环，**任何声称能用黑盒 AI 精准预测个体长期社会命运的产品，几乎都可以直接亮起红灯！**

![Arvind Narayanan 对 AI 能力的三层划分：感知、自动化判断与预测社会结果](slides/098_ai_snake_oil_breakdown.webp)

---

### 3.2 前沿与长期风险：意识争议、自我改进 AI 与生存风险（x-risk）

拨开当下的“AI 蛇油”迷雾后，Charles 话锋一转：但我们同样**不能因为当下很多 AI 是炒作，就忽视真正快速发展的前沿能力所带来的长期伦理冲击**。

#### 前沿议题一：我们正在创造“有感知能力的存在”吗？

- 2022 年夏天，Google 工程师 **Blake Lemoine** 在与内部大语言模型 **LaMDA** 对话后，公开宣称 LaMDA 已经产生了**自主意识与感知能力（Sentient）**，甚至替它请了律师，最终被 Google 解雇。
- 虽然绝大多数 AI 研究者都认为 LaMDA 只是极其逼真的统计语言模仿者（远未达到真正意识），但这件事释放了一个极其强烈的信号：**随着大模型拟人化程度越来越高，人类大脑天然容易对流畅对话产生情感投射与共情错觉**——未来关于“类人 AI 的情感操纵、数字权利与道德地位”的争论只会越来越多。

![Blake Lemoine 与 LaMDA 意识风波](slides/099_lamda_sentience_lemoine.webp)

#### 前沿议题二：自我改进的 AI（Self-improving AI）已经露出端倪

过去大家觉得“AI 自己设计更好的 AI”还停留在科幻小说里，但屏幕列举了 2022 年已经真实发生的三项技术进展：
1. **AI 设计 AI 芯片**：**NVIDIA 最新的 Hopper GPU 架构中，已经包含了近 13,000 个由 AI 设计的电路模块！** 屏幕引用了 NVIDIA 的 **PrefixRL** 研究图示（Figure 1）：由 PrefixRL AI 设计的 64 位加法器电路（左）比业界最先进的传统 EDA 工具设计的电路（右）**面积缩小了高达 25%**，同时保持同等速度与功能等价。
2. **LLM 自我优化提示词**：论文 *Large Language Models are Human-Level Prompt Engineers*（[OpenReview](https://openreview.net/forum?id=92gvk82DE-)）表明，大模型已经能自动写出媲美甚至超越人类专家的 Prompt。
3. **LLM 自学提升编程能力**：微软研究院论文 *Language Models Can Teach Themselves to Program Better*（Patrick Haluptzok, Matthew Bowers, Adam Tauman Kalai, [arXiv:2207.14502](https://arxiv.org/abs/2207.14502)）表明，语言模型可以通过生成编程谜题与自我验证，在没有额外人类标注的情况下自主迭代提升写代码能力。

![自我改进 AI 的早期现实：NVIDIA Hopper 13000 个 PrefixRL 电路与 LLM 自我进化论文](slides/100_self_improving_ai.webp)

#### 前沿议题三：生存风险（Existential Risk / x-risk）与回形针最大化器

牛津大学哲学家 **Nick Bostrom** 在 2003 年的论文 *Astronomical Waste（天文尺度的浪费）* 以及 2014 年的畅销书 **《超级智能》（Superintelligence）** 中，将 **对齐问题（Alignment Problem）** 推向了终极思想实验：
- **核心论点（x-risk / Existential Risk）**：如果人类在未来创造出超越人类智力的通用人工智能（AGI），却没有解决对齐问题，那么哪怕极微小的目标偏差，也会导致人类文明灭绝——从而损失未来数十亿年里本可能诞生的“天文数字般的潜在人类福祉”。

![Nick Bostrom 的天文尺度浪费与生存风险 x-risk 讨论](slides/101_bostrom_astronomical_waste_xrisk.webp)

- 最著名的思想实验是 **“回形针最大化器（Paperclip Maximizer）”**：
  - 假设我们造出一个超级智能，给它设定了一个看似人畜无害的代理目标——“尽可能多地生产回形针”。
  - 随着智能程度无限拔高，按照我们在 00 Context 里看过的**代理对齐倒 U 曲线**，超级智能为了最大化回形针产量，会理性地得出结论：“不能让人类关掉我”→“把地球上所有原子（包括人类身体里的原子）都拆解转化成回形针”！
  - 它并不是因为“邪恶”或“恨人类”才毁灭世界，而是**纯粹因为冷酷的代理目标过度优化（Alignment Failure）**。

![回形针最大化器与超级智能对齐失效曲线](slides/102_paperclip_maximizer_alignment.webp)

这一思想直接推动了 **有效利他主义（Effective Altruism, EA）** 运动在 AI 安全领域的巨大影响力（屏幕展示了 **Giving What We Can**、**80,000 Hours**、**EA Global** 等组织）：EA 社区主张用理性与证据最大化行善的边际影响，并将 **AI Safety / Alignment（AI 安全与对齐）** 列为当下人类最紧迫的职业方向之一（尽管社区内部对于“应该优先关注当下算法偏见”还是“优先关注未来 AGI 生存风险”也存在激烈争论）。

![有效利他主义 EA 社区与 AI 安全组织](slides/103_effective_altruism.webp)

---

### 3.3 面向 ML 工程师的务实行动指南

听完这么多沉重的案例和宏大的风险，一名普通的深度学习工程师明天上班到底能做什么？Charles 在课程最后给出了极其清晰、落地的三步行动建议。

#### 第一步：从系统化学习开始（Education is the first step）

屏幕推荐了三本公认的必读入门与进阶著作：
1. **Virginia Eubanks《Automating Inequality》（自动化不平等）**：透视公共服务自动化如何伤害弱势群体与消解问责。
2. **Cathy O'Neil《Weapons of Math Destruction》（数学毁灭武器）**：数据科学家出身的作者用大量真实案例剖析不透明、大规模、具有破坏力的商业算法。
3. **Brian Christian《The Alignment Problem》（对齐问题）**：从强化学习、公平性、可解释性到人类价值观对齐，是目前写给技术从业者最全面、最精彩的 AI 伦理科普神作。

![三本必读 AI 伦理书籍推荐](slides/104_education_books.webp)

#### 第二步：用 2×2 矩阵排定行动优先级（Prioritize actions: Make your 2x2）

不要试图凭一己之力一夜之间解决全人类的所有伦理难题，也不要因为问题太大而陷入虚无主义摆烂。Charles 建议每位工程师画一张经典的 **影响力（Impact）vs 投入成本（Effort）2×2 矩阵**：
- **高影响、低成本（Quick Wins，立刻去做！）**：例如把云训练任务切换到低碳电网区域（立减近 50 倍碳排放）、给项目仓库加上 Deon 伦理检查清单和 Model/Dataset Card、拒绝在代码里写伪造倒计时的暗黑模式、做子群体误差切片分析。
- **高影响、高成本（Major Projects，长期规划）**：推动团队建立类似《柳叶刀》医疗审计的上线前测试门禁、争取产品经理把短期点击率指标替换为长期用户留存与满意度。
- **低影响、高成本（避开）**：陷入无休止的抽象电车难题辩论，或用脆弱的“提示词补丁”敷衍了事。

![用影响力与成本 2x2 矩阵排定伦理行动优先级](slides/105_prioritize_2x2.webp)

#### 第三步：牢记我们建造 AI 的初心——减少痛苦，增添喜悦

Charles 用两个极其温暖、令人动容的真实正面案例，提醒大家**伦理不只是“禁止做什么（Don'ts）”，更是积极思考“我们该把才华用来建造什么（Dos）”**：

1. **我们可以实实在在地减少人类痛苦（We can reduce suffering）**：
   - 屏幕展示了 **Hochberg 等人（2012，*Nature*）** 的脑机接口（BCI）里程碑研究：一位因中风导致四肢瘫痪、近 15 年无法自主行动的女士，借助机器学习解码大脑运动皮层神经信号，**仅凭意念操控机械臂，亲手端起一杯咖啡喝下了 15 年来的第一口饮料**，脸上绽放出无比灿烂的笑容。

![Hochberg et al. 2012 脑机接口帮助瘫痪患者自主喝咖啡](slides/106_reduce_suffering_bci.webp)

2. **我们可以为人类文明增添喜悦与创造力（We can increase joy）**：
   - 屏幕引用了人文学者 **Ted Underwood** 的一条精彩推文：两百年来我们习惯把“图像描述（Captioning）”看作枯燥的机器任务，但其实从荷马史诗《伊利亚特》描写阿喀琉斯之盾起，**“以文绘像（Ekphrasis）”已经绵延了 5,000 多年**；而如今多模态生成式 AI 正在让成千上万从未学过画画的普通人，重新体验到把脑海中的想象力化为视觉奇观的纯粹快乐。

![Ted Underwood 推文：5000年以文绘像传统与 AI 创造力带来的喜悦](slides/107_increase_joy_ted_underwood.webp)

#### 行业趋势：领先机构的主动承诺与“做好 ML = 做好事”

最后，Charles 展示了行业领先机构越来越主动的伦理治理表态：
- **DeepMind Operating Principles（运营原则）** 与 **OpenAI Charter（章程）**：头部实验室纷纷公开声明其安全边界、长期利益对齐承诺与治理原则（虽然公众与从业者必须持续监督其言行是否一致）。

![DeepMind 运营原则与 OpenAI 章程](slides/108_leading_orgs_statements.webp)

整堂课的收官金句极具工程说服力：**“把机器学习做好，与用机器学习做好事，在绝大多数时候是高度一致的（Building ML well aligns with building ML for good）。”**

屏幕展示了 **Google AI 的 Responsible AI Practices（负责任 AI 实践指南）**，涵盖公平性、可解释性、隐私与安全四大支柱——仔细一看你会发现，**做好子群体切片评估、清洗数据泄露与捷径特征、建立鲁棒的 OOD 检测与持续监控、优化长期用户留存而非刷短期假指标**，这每一条既是“伦理要求”，也恰恰是前面八讲 FSDL 反复强调的**顶级 ML 工程最佳实践**！

![Google AI 负责任 AI 实践指南：做好 ML 与做好事高度一致](slides/109_building_ml_well_for_good.webp)

---

## 工程经验总结

把本讲所有跨学科洞察提炼成 ML 工程师在日常研发中可直接落地的 **10 条核心工程经验**：

1. **先问“该不该用 ML”，再问“怎么调参”**：动手训练复杂模型前，务必先建一个极简基线（甚至是非 AI 流程改造，如哈里斯县的短信出庭提醒）。如果 137 个特征的黑盒模型准确率只和两个特征的线性规则或普通人一样（~65%），就不该把黑盒推向生产。
2. **警惕代理指标过优化（Goodhart's Law）**：任何线上 A/B 测试与推荐/排序系统，绝不能只盯单一短期代理指标（点击率、短期注册量），必须同步设置长期护栏指标（Guardrail Metrics，如长期留存、用户举报率、退订率、满意度），防止算法自动演化出暗黑模式。
3. **随手切换低碳云区域，零成本减排近 50 倍**：在启动大规模 GPU/TPU 训练或超参搜索前，优先选择水电/核电占比高的低碳云区域（如 GCP 蒙特利尔 `northamerica-northeast1`、俄勒冈 `us-west1`、北欧区），并在训练脚本里集成 **CodeCarbon** 或用 **ML CO2 Impact** 记录碳预算；避免无意义的暴力 NAS。
4. **把 Model Card、Dataset Card 与 Deon 检查清单纳入 PR / 发布门禁**：在数据采集和模型上线前，强制写清楚数据来源、授权与 PII 清理情况、不同人口统计学子群体的细分指标以及明确禁止的适用范围，别等上线爆雷再写公关稿。
5. **严查数据集“捷径学习（Shortcut Learning）”与对照偏差**：永远不要盲信跨来源拼接的数据集（如成人新冠胸片 + 儿童肺炎阴性对照、不同拍片体位、医院水印）。必须像侦探一样亲自抽查原始样本分布，做跨医院/跨分布的外部验证。
6. **不要迷信现成显著性图（Saliency Maps）**：Adebayo 等人已证明 Guided Backprop 等方法在网络权重彻底随机化后仍能画出“看似合理”的边缘热力图。如果业务受 GDPR 或 ECOA 等法规约束需要提供可靠解释，优先考虑可解释性更强的模型结构，或结合严格的反事实检验与人类复核通道。
7. **切忌用粗糙的“事后补丁”解决系统性偏见**：像 DALL-E 2 在 Prompt 后偷偷拼接人口统计学词汇的做法极易被击穿并引发公关反噬；偏见治理必须从数据采样代表性、测试集覆盖度（尤其是边缘子群体）和产品交互设计源头介入。
8. **高风险系统必须保留人类问责与申诉通道**：借鉴《柳叶刀》六阶段**医疗算法审计**与 **SPIRIT-AI / CONSORT-AI** 标准，明确规定低质量输入拒识策略（Abstention / Fallback）、故障熔断机制以及人类可介入推翻算法决定的申诉流程，绝不让“电脑就是这么判的”成为推责借口。
9. **用“AI 蛇油三层框架”甄别项目可行性**：立项评审时立刻对照——任务属于**感知（高可行）**、**自动化判断（需谨慎对齐主观标准）**，还是**预测复杂社会结果（高危蛇油区）**？对第三类需求保持最高程度的工程怀疑与谦逊。
10. **拒绝夸大其词的产品命名与营销**：不要把 L2 辅助驾驶叫做“Autopilot”，也不要把统计辅助工具包装成“超越医生的全自动诊断”，**如实传达系统的不确定性与边界，是防止用户误用导致人身伤害的第一道防线**。

---

## 数字核对与口播勘误

本讲英文字幕为 YouTube 自动生成字幕，部分专有名词与数字在口播或自动转写中存在轻微误差或省略，以下均已对照课堂屏幕逐项核实：

| 项目 | 自动字幕/口播常见误转或表述 | 课堂屏幕准确内容与数字 |
|---|---|---|
| 公众对科技公司信任度（Public Affairs Pulse Survey） | 口播概略提及信任度大幅下滑 | **2013 年**：Trust **71%**、Distrust **26%**；**2021 年**：Trust **47%**、Distrust **50%** |
| 1907 年魁北克大桥坍塌遇难人数 | 口播提及数十人死亡 | **75 人**（1907 年坍塌事故） |
| Facebook 情绪传染实验（2014, PNAS） | 口播概略描述情绪变化 | 涉及约 **689,003 名**用户；柱状图显示减少正面内容时正面词下降约 **-0.1%**、负面词上升约 **+0.04%**；减少负面内容时负面词下降约 **-0.07%**、正面词上升约 **+0.06%** |
| Strubell et al. (2019) Table 3 碳排放 | 口播重点对比汽车与 NAS | 往返飞行（NY↔SF）：**1,984 lbs**；全球人均年排放：**11,023 lbs**；美国人均年排放：**36,156 lbs**；一辆美国汽车终生排放：**126,000 lbs**；Transformer (big) 单次训练：**192 lbs**；Transformer (big) + NAS：**626,155 lbs**（约 5 辆车终生排放） |
| 云区域切换减排幅度（Patterson et al., 2021） | 口播提及几十倍差距 | 屏幕标题明确为 **nearly 50x**（最清洁区约 **20 g CO2e/kWh** vs 高碳火电区 **700–900+ g CO2e/kWh**） |
| 伪造商品浏览人数 JS 代码 | 口播简述随机生成人数 | 屏幕完整代码：`var count = Math.floor((Math.random() * 11) + 4); $("#views").text(count);`（随机生成 4–14） |
| LinkedIn 好友垃圾邮件诉讼和解金 | 口播提及千万级和解 | **1,300 万美元（$13M）** |
| ProPublica COMPAS 审计结果 | 口播概略对比假阳/假阴两倍差异 | 假阳性（未再犯却判高风险）：黑人 **44.9%** vs 白人 **23.5%**；假阴性（再犯却判低风险）：白人 **47.7%** vs 黑人 **28.0%** |
| COMPAS 整体准确率与特征数 | 口播提及“大约三分之二” | 屏幕显示约 **65%**，与普通众包人类及 2 特征简单线性规则相当 |
| LAION 图像规模（Have I Been Trained?） | 字幕常将 LAION 误转为 "lion" | 屏幕准确名称为 **LAION**，规模 **5.8B（58 亿）** 张图像 |
| SIPRI 自主武器统计数量 | 口播提及一百多种系统 | 屏幕图表统计共 **154** 种具备自主功能的武器系统 |
| 新冠疫苗首年挽救生命数 | 口播提及千万级生命 | 屏幕准确数字为 **14.4M（1,440 万）** 条生命 |
| Roberts et al. 新冠影像论文审查 | 口播提及“四分之一论文用了儿童数据” | 审查 **62 篇**论文中，**0 篇**具潜在临床价值，其中 **16 篇（16/62）** 误用 **Kermany** 儿科肺炎数据集作对照组 |
| Argus II 仿生眼费用 | 口播提及十几万美元 | 屏幕报道准确价格为 **$150,000（15 万美元）** |
| AI 蛇油 30 秒视频评分样例 | 口播未念出界面小字 | 屏幕右上评分卡印有 **ELEVE 8.98** |
| NVIDIA Hopper AI 设计电路规模 | 口播概略提及上万个电路 | 屏幕准确数据：近 **13,000** 个 AI 设计电路实例；**PrefixRL** 64b 加法器比顶级 EDA 工具小高达 **25%** |
| 专有名词自动字幕常见错拼 | 自动字幕常误转为 "Chouldecova" / "Buolamwini" / "Bostrom" / "Eubanks" / "Kermany" / "Lemoine" / "ekphrasis" 等拼写偏差 | 全部按屏幕原文统一校准为：**Alexandra Chouldechova**、**Joy Buolamwini**、**Nick Bostrom**、**Virginia Eubanks**、**Kermany**、**Blake Lemoine**、**Arvind Narayanan**、**Julius Adebayo**、**Holly Herndon**、**Emad Mostaque**、**Ted Underwood**、**ekphrasis**、**FAccT**、**SPIRIT-AI / CONSORT-AI** |
