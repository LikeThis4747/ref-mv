# 运行配置

本轮不提供实验脚本。正式入口为根目录 `train.py`，首跑默认值为：

- `mv_checkpoint=maddog241/mvinverse`；
- `gs_feature_lr=0.001`；
- `gs_patch_lr=5e-5`，沿用 MVInverse 训练的 optimizer 学习率量级；
- `lambda_patch_residual=1e-3`，控制联合训练的 patch token 残差正则；
- `joint_envmap_lr` 不提供时沿用 Ref 的 `envmap_cubemap_lr=0.01`，joint 开始后可单独覆盖；
- `neighbor_k=8`；
- `num_views=2`。

数据路径没有通用默认值，必须提供 `-s/--source_path`。未提供 `-m/--model_path`
时继续复用 Ref 的时间戳输出目录。从已有 Ref saved iteration 启动时，同时提供
`--ref_model_path` 与 `--ref_iteration`；只有明确续接 joint 状态时才提供
`--joint_checkpoint`。

## Patch token 残差正则

联合训练对实际加到 DINO patch tokens 上的残差 `gs_tokens` 使用
`lambda_patch_residual * gs_tokens.float().square().mean()`。该均值覆盖所有联合视角、
patch 和通道，`gs` 与 `coord` 共用同一项。权重写入 `run_config.txt`。
传入 `--lambda_patch_residual 0` 可以关闭正则，TensorBoard 仍记录残差 RMS。

TensorBoard 的 `train_loss_patches/` 下有三个联合训练指标。

- `patch_residual_rms` 是残差均方根。
- `patch_residual_loss` 是加进训练目标的加权正则值。
- `patch_residual_fraction` 是加权正则值除以加正则前的各视角 loss 均值，`0.005` 表示 `0.5%`。
