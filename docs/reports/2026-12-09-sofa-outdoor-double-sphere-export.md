# 双球室外场景数据集导出

2026-12-09。数据集位于 [data/sofa_outdoor_double_sphere_92views](../../data/sofa_outdoor_double_sphere_92views)。导出使用 Blender 4.3.2 和 Cycles，保留原场景的 128 采样设置。Ref-MV 为 `a7beda8`，Ref-Gaussian 开发副本为 `47e515c`，导出时其 `train.py` 有既有本地修改。本次只导出和读取验证数据，没有启动训练或加载 checkpoint。

## 内容

- 原相机 `Camera - Sofa Dataset 76`，45 mm，连续导出 125–216 帧，共 92 张 1280×720 的训练图。
- 125–200 帧为双球环拍，201–206 帧为桌面球近景，207–216 帧为黑椅子镜头。
- 沿用已有 sofa 数据集的 Blender 输入格式，提供 `train/`、七个 `gt/train/` 通道、相机 JSON 和 `points3d.ply`。测试帧列表为空。
- `transforms_train.json` 使用 `train/0125` 这样的 POSIX 相对路径。WSL 训练以 `/home/likethis/ref-mv/data/sofa_outdoor_double_sphere_92views` 为数据集根目录。
- 导出时把地板粗糙度 GT 同步到材质设定 0.8。地面球保留对象 ID 145，桌面球使用单独的 ID 146。

## 导出与验证

依据既有 `render_sampled_refgaussian.py`，通过本次导出脚本加载 Blender 场景快照，先写入 Windows 暂存目录，经 `rsync` 移入 WSL。Windows 上保留的复现命令如下。

```powershell
& 'D:/blender-4.3.2-windows-x64/blender.exe' -b 'D:/Blender43Data/sofa_outdoor_environment_lighting/sofa_outdoor_double_sphere_92views.blend' --python-exit-code 1 -P 'D:/Blender43Data/sofa_outdoor_environment_lighting/output/dual_sphere_92_export_job/export.py' -- --count 92 --output '<新建的 Windows 暂存数据集目录>'
```

导出脚本核对了全部相机矩阵、图像路径、RGB 与 GT 尺寸，以及相机与点云的投影。WSL 中使用当前 Ref-Gaussian 读取器加载了 92 个相机视图和 100,000 个 PLY 初始化点。另按对象 ID 抽查了 125 和 201 帧的地板与两颗球，确认粗糙度和金属度与材质设定相符。
