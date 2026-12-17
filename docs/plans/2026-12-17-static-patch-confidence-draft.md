# 静态 Patch 置信度 · 拟实现代码

[初版冻结范围](2026-12-17-static-patch-confidence.md) · 2026-12-17。本文给出核心代码和接入草案，尚未修改生产入口。新增候选（非基线已有）。沿用 [D-023](2026-12-17-observation-confidence-frozen.md) 的法线、可见性、尺度和方向评分，不再调参。

## 1. ref_mv/confidence.py 的核心算子

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def pool_confidence(c, valid):
    h, w = c.shape
    if valid.shape != c.shape or h % 14 or w % 14:
        raise ValueError("Confidence must match the 14x14 patch grid")
    c = torch.where(valid, c.float(), 0.0)
    if not (torch.isfinite(c) & (c >= 0) & (c <= 1)).all():
        raise ValueError("Invalid confidence")
    return F.avg_pool2d(c[None, None], 14, 14).flatten(2)[0].T.contiguous()

def apply_patch_confidence(raw, weights):
    if weights is None:
        return raw
    if weights.shape != (*raw.shape[:2], 1):
        raise ValueError("Patch or view count mismatch")
    return raw * weights.detach().to(raw)
```

## 2. 初次 Joint 与缓存恢复（接口伪代码）

```python
# third_party/ref_gaussian/train.py：首次 joint_model 初始化，进入采样前
if enabled and joint_model.confidence is None:
    train = scene.getTrainCameras()
    targets = [*train, *scene.getTestCameras()]
    joint_model.confidence = build_cache(gaussians, pipe, background, train, targets)

@torch.no_grad()
def build_cache(gaussians, pipe, bg, train, targets):
    # rasterize_surfel → compute_2dgs_normal_and_regularizations
    sources = render_training_depths(gaussians, pipe, bg, train)
    scale, direction = training_priors(sources, train)
    cache = {}
    for camera in targets:
        # 目标可复用训练几何。测试相机不加入 sources。
        geometry = target_geometry(camera, gaussians, pipe, bg)
        c, valid = score_d023(camera, geometry, sources, scale, direction)
        key = camera_key(camera)
        if key in cache:
            raise ValueError("Duplicate camera key")
        cache[key] = pool_confidence(c, valid)
    return cache
```

将本地 ai-workspace/obs_dirs17.py 的投影统计和 directional110_gallery17.py 的 normals、prepare、confidence 整理到正式模块，直接读取相机对象。去掉离线脚本中的每四帧抽样、文件名推断、相册导出与 GT 依赖。不能将局部 97 帧诊断缓存当作训练全集。相机键建议采用图像名、H/W 及内外参指纹，避免仅用 uid 时训练集和测试集撞号。

## 3. ref_mv/joint.py 中的前向与保存（接口伪代码）

```python
# RefMVModel.forward；保持原始 gs_tokens 的语义
raw = self.gs_patch_embed(features).flatten(2).transpose(1, 2)
weights = None
if self.confidence is not None:
    weights = torch.stack([self.confidence[camera_key(c)] for c in cameras])
injected = apply_patch_confidence(raw, weights)
material = self.predict_material(images.unsqueeze(0), injected.unsqueeze(0))
# 原返回字典保留 "gs_tokens": raw；可另返 "injected_tokens": injected
# 原训练循环中的 patch_residual_mse 继续读取 gs_tokens

# save_joint_checkpoint；只保存一次静态权重，不保存计算图
if model.confidence is not None:
    state["patch_confidence"] = pack_cpu(model.confidence, version, reference_id)

# initialize_joint；构造模型后、首次 forward 前
payload = state.get("patch_confidence") if state is not None else None
model.confidence = restore_checked(payload, device) if payload is not None else None
```

新建训练拟用 --static_patch_confidence，默认关闭，限定 Coord。恢复时以 joint.pt 的记录为准。显式启用但旧 Joint 缺缓存时要求提供原接入参考；只做旧模型推理对照时按该参考构建临时缓存。新视角首次查询需要可重载的参考快照，已有独立 Ref 20k 权重可直接引用；连续训练若未保存接入点，需额外保存参考几何或限制新增视角。缓存缺失不能在训练步骤里自动按当前几何补算。

## 4. 预计改动

|文件|工作|预计改动行数|
|---|---|---:|
|ref_mv/confidence.py（新增）|迁移评分、训练源几何、池化、缓存校验与查询|150–210|
|ref_mv/joint.py|初始化、一次调制、保存和恢复|25–40|
|train.py|开关、参数校验与运行记录|10–15|
|third_party/ref_gaussian/train.py|首次构建、传入相机、区分两种 RMS|15–25|
|scripts/visualize/material_compare.py|旧权重参考几何对照和缓存检查|0–15|
|tests/test_patch_confidence.py（新增）|形状、数值、梯度、缓存与兼容性|50–80|

正式代码约 200–305 行，测试另计，合计 250–385 行。按已有独立 Ref 接入权重估算，不含另建几何快照格式。MVInverse 子模块、光栅化器、Coord MLP、训练损失公式均无需修改。
