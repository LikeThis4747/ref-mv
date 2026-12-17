# 文档导航与留痕规范

## WSL 文件链接

- 在 Codex 聊天中引用本地 WSL 仓库的文档或代码时，使用正斜杠 UNC 绝对路径，例如 `[joint.py](//wsl.localhost/Ubuntu-24.04/home/likethis/ref-mv/ref_mv/joint.py)`。该格式直接链接 WSL 原文件。

## 当前入口

- [2026-12-16 两个相近视角的材质一致性 Loss](plans/2026-12-16-two-view-material-consistency.md)（补充计划，已完成双视角测量，未训练）

- [2026-12-12 材质先验研究规划](plans/2026-12-12-material-prior-roadmap.md)（候选，未实施） · [按需创建的同日实验脚本与登记模板](../scripts/experiments/README.md)

- `STATUS.md`：当前阶段、下一步和边界的短摘要。
- `IMPLEMENTATION_PLAN.md`：当前方案与历史方案的索引。
- `DECISIONS.md`：按日期追加的已确认决定。
- `REFERENCE.md`：已核对的稳定事实。
- `plans/`：当前有效的日期化方案正文。
- `GROUP_MEETING_PROPOSAL.md`：日期化组会方案的兼容索引。
- `discussions/`：日期化的讨论、分析、候选方案和未决问题。
- `reports/`：日期化的实现或实验结果记录；只陈述实际完成和实际验证的范围。
- `memory/`：当前短期记忆、长期记忆及其归档。
- `archive/`：已经被替代但必须保留的原始文档快照。

## 文档生命周期

1. 讨论先写入 `discussions/YYYY-MM-DD-topic.md`，不把未确认内容写成决定。
2. 方案确认后创建 `plans/YYYY-MM-DD-topic.md`，并由 `IMPLEMENTATION_PLAN.md` 指向最新方案。
3. 新方案替代旧方案时，把旧方案原文移入 `archive/plans/`；不覆盖、不删除旧版。
4. 更新 `STATUS.md`、短期记忆或其他可变入口前，若旧内容具有回溯价值，先保存日期化快照。
5. 决定发生变化时，在 `DECISIONS.md` 追加修订或撤回记录，引用被替代决定；不静默改写历史。

## 命名与状态

- 日期化文件统一使用 `YYYY-MM-DD-topic.md`。
- 同一天有多个版本时，在主题后增加清晰后缀，不使用 `final-v2-new` 一类名称。
- 方案正文必须写明日期和状态，例如“讨论中”“已确认”“实施中”“已替代”。
- 归档目录中的文件默认只读；必要勘误应另加说明，不改写原始正文。

## 事实来源

- 当前工作以 `STATUS.md`、`IMPLEMENTATION_PLAN.md` 指向的最新方案和 `DECISIONS.md` 中未被撤回的决定为准。
- 历史归档只用于解释当时为什么这样设计，不能自动恢复为当前方案。
- 训练结论必须绑定日期、命令、运行参数、输入 checkpoint、输出目录和代码版本或 dirty 状态。

## 训练命令与输出目录规范

- 新训练命令默认不得传 `--model_path`，必须让训练代码自动生成带时间戳的输出目录。
- 在项目根目录执行时，默认输出格式为 `output/<数据集名>/<YYYYMMDD_HHMMSS>-<数据集名>`；命令必须明确记录实际生成的输出目录。
- 只有续训、加载指定 checkpoint 或明确复现实验时，才允许传入 `--model_path`，并说明使用固定目录的原因。

## Baseline 源代码变更规范

- 对原始 baseline 代码的删除、替换或行为修改必须谨慎处理；默认采用增量扩展，不改变原始路径和原始 loss 行为。
- 任何确需修改 baseline 行为的改动，必须先与原始版本做差异对比，明确记录修改范围、影响和理由，并在执行前向用户通报。
- 新增实验功能必须通过显式开关或阶段条件隔离；不能因为加入新功能而默默删除或改变原始 baseline 逻辑。
