# 第 01 讲 · 课程参考资料

[返回中文笔记](../01-从经典策略梯度到大模型强化学习系统.md)

## 视频与讲义

- [Nathan Lambert 的课程视频](https://www.youtube.com/watch?v=viFNbE11cK8) · [在线幻灯片](https://rlhfbook.com/teach/rl-systems-2026/) · [完整 PDF](https://rlhfbook.com/teach/rl-systems-2026/slides.pdf)
- 笔记配图来自整理时取得的 78 页 PDF。视频录制版与后续更新版的页码可能不同，图注采用所截 PDF 的页码。
- [Post-Training Course](https://rlhfbook.com/course) · [RLHF Book](https://rlhfbook.com)

## 按视频时间回看

- [00:00 · 后训练配方](https://www.youtube.com/watch?v=viFNbE11cK8&t=0s)
- [06:37 · 路线与记号](https://www.youtube.com/watch?v=viFNbE11cK8&t=397s)
- [09:03 · 把策略梯度写成 LLM 损失](https://www.youtube.com/watch?v=viFNbE11cK8&t=543s)
- [17:05 · 分布式训练、异步调度与长尾](https://www.youtube.com/watch?v=viFNbE11cK8&t=1025s)
- [27:51 · 训练与推理失配](https://www.youtube.com/watch?v=viFNbE11cK8&t=1671s)
- [37:12 · Score centering 推导](https://www.youtube.com/watch?v=viFNbE11cK8&t=2232s)
- [47:25 · 近似计算与 Sampler Replay](https://www.youtube.com/watch?v=viFNbE11cK8&t=2845s)
- [53:52 · StableReinforce 与 Ripple](https://www.youtube.com/watch?v=viFNbE11cK8&t=3232s)
- [57:58 · 总结](https://www.youtube.com/watch?v=viFNbE11cK8&t=3478s)

## 异步系统与数值一致性

- [PipelineRL](https://arxiv.org/abs/2509.19128) · [Olmo 3](https://arxiv.org/abs/2512.13961)。对应并行的 actor 与 learner、在途权重更新以及吞吐案例。
- [MiniMax-M1](https://arxiv.org/abs/2506.13585) · [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)。对应输出层精度与推理数值可复现性。
- [Off-policy RL & Training-Inference Mismatch](https://fengyao.notion.site/off-policy-rl) · [Rollout Routing Replay](https://arxiv.org/abs/2510.11370)。分别讨论分布偏差与 MoE 路由重放。

## Score centering 与工业实现

- [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807)。本讲核心论文。
- [What Does Score Centering Really Optimize?](https://stacx-lab.github.io/blog/score-centering/) · [From REINFORCE to Score Centering](https://yichuan-w.github.io/asset/talks/rl-reinforce-to-score-centering.html#11)。配合“常数奖励下零漂移”和“无偏”的区别阅读。
- [Sampler Replay](https://arxiv.org/abs/2611.41862)。从输出层修正扩展到内部激活重放。
- [Tinker StableReinforce 文档](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/) · [Martin Marek 的梯度对照实验](https://x.com/mrtnm/status/2114145574987702525) · [Ripple-65B Preview](https://www.ricursive.com/ripple)。

## 开场提到的模型与系统

- [MiMo-V2-Flash 技术报告](https://arxiv.org/abs/2601.02780) · [Beam](https://reflection.ai/blog/introducing-beam) · [Inkling 2 Small](https://thinkingmachines.ai/news/inkling-2-small)。
