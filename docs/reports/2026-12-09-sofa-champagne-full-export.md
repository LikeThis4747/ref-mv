# 暖香槟色双球数据集完整导出

2026-12-09。使用当前 Blender 场景完整重渲 125–216 帧，并发布到用户指定的 [data/sofa_outdoor_double_sphere_92views](../../data/sofa_outdoor_double_sphere_92views)。原数据目录由用户事先清理。此次从场景重新生成全部 92 张 1280×720 RGB 和七类 GT，未复用之前的渲染文件。

相机仍为 45 mm。第 207–216 帧为黑椅子正面及前斜侧和沙发的视角。大球线性 RGB 为 `(0.34, 0.22, 0.13)`，暖香槟色小球为 `(0.65, 0.53, 0.36)`。两球金属度为 1，粗糙度为 0.1，对象 ID 分别为 145 和 146。地板金属度为 0，粗糙度 GT 同步为 0.8。

`transforms_train.json` 使用 `train/0125` 格式的 POSIX 相对路径，测试帧列表为空。相机矩阵为 Blender camera-to-world，读取器负责坐标基变换。初始化 PLY 包含 100,000 个世界坐标点。

## 复现

使用 Blender 4.3.2、Cycles 128 采样和现有导出脚本。Ref-MV 提交为 `a7beda8`，Ref-Gaussian 开发副本提交为 `47e515c`。未启动训练或加载 checkpoint。

```powershell
& 'D:/blender-4.3.2-windows-x64/blender.exe' -b 'D:/Blender43Data/sofa_outdoor_environment_lighting/sofa_outdoor_double_sphere_92views_champagne.blend' --python-exit-code 1 -P 'D:/Blender43Data/sofa_outdoor_environment_lighting/output/dual_sphere_92_export_job/export.py' -- --count 92 --source-start 125 --source-end 216 --output '<新的 Windows 暂存目录>'
```

## 验证

对全部帧检查路径、矩阵、RGB 与七类 GT 尺寸、相机与点云投影。WSL 下的 Ref-Gaussian 读取器成功加载 92 个视图和 100,000 个点。按对象 ID 抽查 125、141、201 帧，验证两球 Albedo 和金属度、粗糙度，以及地板粗糙度、深度、法线和 mask。抽查帧中的地板法线与预期相机坐标方向一致，深度反投影落在地面高度。
