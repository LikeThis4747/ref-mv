# 实施方案索引

> **工作原则：**一定要尽量与基线保持一致，能复用就复用；实现时结构保持简单，不过度设计。有任何不确定的问题或假设，必须及时汇报并讨论确认，不能基于未确认假设继续实现。

本文件是兼容入口和索引，不再承载会被覆盖的方案正文。

## 当前方案

- [Coord Joint 静态 Patch 置信度初版](plans/2026-12-17-static-patch-confidence.md)（D-024，已实现，合成数据检查通过，未验证实际材质收益） · [拟实现代码与改动量](plans/2026-12-17-static-patch-confidence-draft.md)
- [三维观测置信度冻结方案](plans/2026-12-17-observation-confidence-frozen.md)（D-023，方向权重 1.1，接入见 D-024）
- [2026-12-17 视觉效果改进计划](plans/2026-12-17-feature-quality.md)（方向讨论，未实施）

- [2026-12-16 两个相近视角的材质一致性 Loss](plans/2026-12-16-two-view-material-consistency.md)（补充计划，已完成双视角测量，未训练）

- [2026-12-12 材质先验研究规划](plans/2026-12-12-material-prior-roadmap.md)（候选，未实施） · [按需创建的同日实验脚本与登记模板](../scripts/experiments/README.md)

- 2026-12-03：[Coord feature 首轮拟实现方案](plans/2026-12-03-coordinate-feature-implementation.md)（已实现，完成短程验证）

- 2026-12-03：[三维坐标条件特征首轮方案](plans/2026-12-03-coordinate-conditioned-mvinverse-first-pass.md)（实施细节待讨论，承接[伪代码草案](plans/2026-12-03-coordinate-conditioned-mvinverse-pseudocode.md)和[框架草案](plans/2026-12-03-coordinate-conditioned-mvinverse.md)）

- 2026-11-20：[参考 PGSR 的联合训练视角选择](plans/2026-11-20-pgsr-view-selection.md)（待实施）

- 2026-11-14：[材质 GT loss 实施方案](plans/2026-11-14-material-gt-loss.md)（增量实验功能）
- 2026-10-27：[Renderer 与 MVInverse 性能优化方案](plans/2026-10-27-renderer-mvinverse-performance-optimization.md)
- 状态：已实现，尚未由用户重新运行；实施记录见 [`reports/2026-10-27-performance-optimization-implementation.md`](reports/2026-10-27-performance-optimization-implementation.md)。

## 历史方案

- 2026-10-23：[首轮联合闭环修订方案](archive/plans/2026-10-23-revised-first-round-implementation-plan.md)
- 2026-10-20：[首轮冻结实施方案](archive/plans/2026-10-20-initial-frozen-implementation-plan.md)

历史方案用于回溯当时的设计和约束，不自动覆盖当前方案。若当前方案发生实质变化，创建新的 `YYYY-MM-DD-topic.md`，更新本索引，并把被替代方案保留到 `docs/archive/plans/`；不得直接用新正文覆盖旧方案。
