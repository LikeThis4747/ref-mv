# 双球室外数据集完整重导出

2026-12-09。使用当前 Blender 场景快照完整重渲 125–216 帧，共 92 张 1280×720 图像。最终数据集位于 [data/sofa_outdoor_double_sphere_92views_chair_front_rerender](../../data/sofa_outdoor_double_sphere_92views_chair_front_rerender)。207–216 帧为黑椅子正面和前斜侧及旁边沙发的视角。

- 焦距 45 mm，Blender 4.3.2，Cycles 128 采样。每帧导出 RGB 和七个 GT 通道，另生成 100,000 个 Blender 世界坐标初始化点。
- 相机 JSON 用 `train/0125` 格式的 POSIX 相对路径，无反斜杠、绝对路径或文件扩展名。测试帧列表按既有 sofa 数据格式留空。
- 导出时将地板粗糙度 GT 与材质的 0.8 同步，并为地面球和桌面球分别使用对象 ID 145 和 146。
- Blender 在 Windows 暂存目录生成本次全部文件，再通过 `rsync` 复制到 WSL。Ref-MV 提交为 `a7beda8`，Ref-Gaussian 开发副本提交为 `47e515c`。未启动训练或加载 checkpoint。

## 命令与验证

```powershell
& 'D:/blender-4.3.2-windows-x64/blender.exe' -b 'D:/Blender43Data/sofa_outdoor_environment_lighting/sofa_outdoor_double_sphere_92views_chair_front_rerender.blend' --python-exit-code 1 -P 'D:/Blender43Data/sofa_outdoor_environment_lighting/output/dual_sphere_92_export_job/export.py' -- --count 92 --source-start 125 --source-end 216 --output '<新的暂存目录>'
```

导出脚本验证了全部相机矩阵、图像路径、RGB 和 GT 尺寸及点云投影。WSL 的 Ref-Gaussian 读取器成功加载全部 92 张图像和相机，以及 100,000 个初始化点。按对象 ID 抽查了 125 和 201 帧的地板及两颗球，粗糙度、金属度均与设定相符。
