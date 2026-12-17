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

联合训练对加权前的原始残差 `gs_tokens` 使用
`lambda_patch_residual * gs_tokens.float().square().mean()`。该均值覆盖所有联合视角、
patch 和通道，`gs` 与 `coord` 共用同一项。权重写入 `run_config.txt`。
传入 `--lambda_patch_residual 0` 可以关闭正则，TensorBoard 仍记录残差 RMS。

TensorBoard 的 `train_loss_patches/` 下包含以下指标。

- `patch_residual_rms` 是残差均方根。
- `patch_residual_loss` 是加进训练目标的加权正则值。
- `patch_residual_fraction` 是加权正则值除以加正则前的各视角 loss 均值，`0.005` 表示 `0.5%`。

## 静态 Patch 置信度（D-024）

新训练在原 Coord Joint 命令中加 `--joint_feature_source coord --static_patch_confidence`。默认关闭，GS 和 MV 直接监督模式不支持。首次 Joint 更新前用接入时几何生成固定缓存，训练和测试相机均可查询；只有训练相机提供支持。与[冻结方案](../docs/plans/2026-12-17-static-patch-confidence.md)一致，XYZ 每步重算，置信度不刷新。启用时 `patch_residual_rms` 记录原始幅度，`injected_rms` 记录调制后的幅度。

`joint.pt` 保存缓存和参考几何指纹。续训时自动沿用，省略开关不会取消缓存。旧 Joint 权重默认仍不加权，显式开启但缺少缓存会报错，需从原始 Ref 接入权重开始。新增相机由调用方提供原始几何并调用 `model.confidence.add_views(ref_gaussians, pipe, background, train_cameras, new_cameras)`；参考几何不匹配或查询未知视角会报错。仅保存 Joint 权重不能还原接入时几何。
