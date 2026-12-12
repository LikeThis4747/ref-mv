# 双球数据集黑椅子正面修订

2026-12-09。修订版位于 [data/sofa_outdoor_double_sphere_92views_chair_front](../../data/sofa_outdoor_double_sphere_92views_chair_front)。上一版的 WSL 目录在修订时已不存在，复用的是上次导出时保留的 Windows 暂存副本。

## 范围

- 保留 125–206 帧的 RGB、GT 和相机参数。只替换 207–216 帧，用黑椅子正面和一侧前斜方位观察座面与椅背正面，并把相邻沙发纳入构图。
- 相机仍为原数据集相机，焦距 45 mm。替换帧的俯角为 31°–60°。
- 使用 Windows 上的 Blender 4.3.2 场景快照 `sofa_outdoor_double_sphere_92views_chair_front.blend`，沿用[上次导出](2026-12-09-sofa-outdoor-double-sphere-export.md)的命令和脚本，将导出参数改为 `--count 10 --source-start 207 --source-end 216`。渲染仍为 1280×720、Cycles 128 采样。
- WSL 合并保留原始 PLY，已核对本次重新生成的 PLY 与原始文件哈希相同。相机 JSON 仍用 `train/0207` 格式的 POSIX 相对路径。

## 验证

全部 92 帧已通过相机与点云投影检查，WSL 的 Ref-Gaussian 读取器成功加载 92 个视图、七个 GT 通道的文件清单和 100,000 个初始化点。未启动训练或加载 checkpoint。
