import json
import math
import os
import random

import torch
from torch import nn

from ref_mv.confidence import PATCH_SIZE, ConfidenceCache, build_cache


class RefMVModel(nn.Module):
    """Minimal Ref-Gaussian to MVInverse conditioning bridge."""

    def __init__(self, gaussians, mvinverse, feature_dim, coord_bounds=None):
        super().__init__()
        self.gaussians = gaussians
        self.mvinverse = mvinverse.eval().requires_grad_(False)
        self.feature_dim = feature_dim
        self._debug_coord_depth_cache = {}
        self.confidence = None
        self.feature_source = "gs" if coord_bounds is None else "coord"
        if coord_bounds is not None:
            bounds = torch.as_tensor(coord_bounds, dtype=torch.float32)
            if bounds.shape != (2, 3) or not (bounds.isfinite().all() and (bounds[1] > bounds[0]).all()):
                raise ValueError("Coordinate bounds must contain finite [min, max] XYZ with positive extents")
            self.register_buffer("coord_bounds", bounds)
            self.coord_mlp = nn.Sequential(
                nn.Linear(63, 64), nn.ReLU(),
                nn.Linear(64, 64), nn.ReLU(),
                nn.Linear(64, feature_dim),
            )
            nn.init.zeros_(self.coord_mlp[-1].weight)
            nn.init.zeros_(self.coord_mlp[-1].bias)
        self.gs_patch_embed = nn.Conv2d(
            feature_dim,
            1024,
            kernel_size=PATCH_SIZE,
            stride=PATCH_SIZE,
            bias=False,
        )

    def prepare_confidence(self, scene, pipe, bg, args):
        if self.confidence is None and not getattr(args, "static_patch_confidence", False):
            return
        train, test = scene.getTrainCameras(), scene.getTestCameras()
        if self.confidence is None:
            if args.joint_checkpoint is not None:
                raise ValueError("Legacy Joint has no confidence cache; start from the original Ref geometry")
            if self.feature_source != "coord":
                raise ValueError("Static patch confidence requires Coord Joint")
            self.confidence = build_cache(self.gaussians, pipe, bg, train, [*train, *test])
        self.confidence.validate(train, test)
        print(f"Static patch confidence: {len(self.confidence.maps)} views, "
              f"reference {self.confidence.reference[:12]}")

    def inject_tokens(self, raw, cameras):
        if self.confidence is None:
            return raw
        weights = torch.stack([self.confidence.lookup(cam) for cam in cameras])
        if weights.shape != (*raw.shape[:2], 1):
            raise ValueError("Static confidence does not match the Joint patch grid")
        return raw * weights.detach().to(raw)

    def train(self, mode=True):
        super().train(mode)
        self.mvinverse.eval()
        return self

    def _debug_coord_depth(self, camera, rendered_depth):
        from utils.camera_utils import material_gt_for_preview

        if camera not in self._debug_coord_depth_cache:
            depth = material_gt_for_preview(camera, ("depth",)).get("depth")
            if depth is None:
                raise ValueError(f"--debug_coord_gt_depth requires Blender GT depth for {camera.image_name}")
            if depth.shape != rendered_depth.shape:
                raise ValueError(
                    f"GT depth for {camera.image_name} has shape {tuple(depth.shape)}, "
                    f"expected {tuple(rendered_depth.shape)}"
                )
            self._debug_coord_depth_cache[camera] = depth.detach().cpu()
        return self._debug_coord_depth_cache[camera].to(rendered_depth)

    def query_coord_feature(self, camera, regularizations, *, debug_gt_depth=False):
        from utils.point_utils import depths_to_points

        rendered_depth = regularizations["surf_depth"].detach()
        with torch.no_grad():
            valid = rendered_depth.isfinite() & (rendered_depth > 0) & (regularizations["render_alpha"] > 0)
            depth = rendered_depth
            if debug_gt_depth:
                # Temporary Blender diagnostic. Keep the original depth for shading and losses.
                depth = self._debug_coord_depth(camera, rendered_depth)
                valid &= depth.isfinite() & (depth > 0)
            world = depths_to_points(camera, depth)
            valid = valid.flatten()
            lower, upper = self.coord_bounds
            xyz = 2 * (world[valid] - lower) / (upper - lower) - 1
            encoded = [xyz]
            for level in range(10):
                angle = (2 ** level * math.pi) * xyz
                encoded.extend((angle.sin(), angle.cos()))
            encoded = torch.cat(encoded, dim=-1)

        coord_feature = self.coord_mlp(encoded)
        pixels = coord_feature.new_zeros((depth.numel(), self.feature_dim))
        pixels[valid] = coord_feature
        return pixels.reshape(camera.image_height, camera.image_width, self.feature_dim).permute(2, 0, 1)

    def predict_material(self, images, patch_tokens):
        # FP16 inference is fine, but its backward pass underflows on the RGB loss.
        dtype = torch.float16
        if images.is_cuda and (self.training or torch.is_grad_enabled()):
            with torch.cuda.device(images.device):
                dtype = (
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported(including_emulation=False)
                    else torch.float32
                )
        with torch.amp.autocast("cuda", dtype=dtype, enabled=images.is_cuda and dtype != torch.float32):
            return self.mvinverse(
                images,
                hidden_patch_residual=patch_tokens,
                output_names=("albedo", "metallic", "roughness"),
            )

    def forward(self, cameras, pipe, background, opt,
                reuse_rasterization=True):
        from gaussian_renderer import (
            compute_2dgs_normal_and_regularizations,
            rasterize_surfel, render_surfel, shade_surfel,
        )

        if not cameras:
            raise ValueError("RefMVModel requires at least one camera")

        sizes = [tuple(camera.original_image.shape[-2:]) for camera in cameras]
        if len(set(sizes)) != 1:
            raise ValueError(f"All joint cameras must share H/W, got {sizes}")

        images = []
        rasterized_views = []
        feature_maps = []
        for camera in cameras:
            expected_size = (camera.image_height, camera.image_width)
            if tuple(camera.original_image.shape[-2:]) != expected_size:
                raise ValueError(
                    f"Camera {camera.image_name} image size does not match camera metadata: "
                    f"{tuple(camera.original_image.shape[-2:])} vs {expected_size}"
                )
            rasterized = rasterize_surfel(
                camera,
                self.gaussians,
                pipe,
                background,
                gaussian_feature=self.gaussians.get_gs_feature if self.feature_source == "gs" else None,
            )
            images.append(camera.original_image[:3])
            rasterized_views.append(rasterized)
            if self.feature_source == "coord":
                regularizations = compute_2dgs_normal_and_regularizations(rasterized["allmap"], camera, pipe)
                rasterized["regularizations"] = regularizations
                feature_maps.append(self.query_coord_feature(
                    camera, regularizations, debug_gt_depth=getattr(opt, "debug_coord_gt_depth", False),
                ))
            else:
                feature_maps.append(rasterized["gs_feature"])

        images = torch.stack(images)
        features = torch.stack(feature_maps)
        height, width = images.shape[-2:]
        if height % PATCH_SIZE or width % PATCH_SIZE:
            raise ValueError(
                f"Joint image size must be divisible by {PATCH_SIZE}, got {(height, width)}"
            )

        gs_tokens = self.gs_patch_embed(features).flatten(2).transpose(1, 2)
        # D-020 regularizes the raw tokens even when D-024 attenuates the injection.
        injected = self.inject_tokens(gs_tokens, cameras)
        material = self.predict_material(images.unsqueeze(0), injected.unsqueeze(0))

        render_pkgs = []
        for index, (camera, rasterized) in enumerate(zip(cameras, rasterized_views)):
            material_maps = {
                "albedo": material["albedo"][0, index],
                "metallic": material["metallic"][0, index],
                "roughness": material["roughness"][0, index],
            }
            if reuse_rasterization or self.feature_source == "coord":
                render_pkg = shade_surfel(
                    camera,
                    self.gaussians,
                    pipe,
                    background,
                    rasterized,
                    srgb=opt.srgb,
                    opt=opt,
                    material_maps=material_maps,
                )
            else:
                render_pkg = render_surfel(
                    camera,
                    self.gaussians,
                    pipe,
                    background,
                    srgb=opt.srgb,
                    opt=opt,
                    material_maps=material_maps,
                )
            render_pkgs.append(render_pkg)

        return {
            "render_pkgs": render_pkgs,
            "material": material,
            "feature_maps": features,
            "gs_tokens": gs_tokens,
            "injected_tokens": injected,
        }

    def render_camera(self, viewpoint_camera, pc, pipe, bg_color,
                      scaling_modifier=1.0, override_color=None,
                      srgb=False, opt=None):
        if pc is not self.gaussians:
            raise ValueError("RefMVModel received a different GaussianModel")
        if scaling_modifier != 1.0 or override_color is not None:
            raise ValueError("Joint rendering does not support Ref render overrides")
        return self([viewpoint_camera], pipe, bg_color, opt)["render_pkgs"][0]


def build_neighbor_table(cameras, neighbor_k):
    if neighbor_k < 0:
        raise ValueError(f"neighbor_k must be non-negative, got {neighbor_k}")
    if neighbor_k == 0 or len(cameras) < 2:
        return [[] for _ in cameras]

    centers = torch.stack([
        camera.camera_center.detach().cpu() for camera in cameras
    ])
    # Ref stores the camera-to-world rotation in R, with +Z pointing forward.
    directions = torch.stack([camera.R[:, 2].detach().cpu() for camera in cameras])
    directions = torch.nn.functional.normalize(directions, dim=1)
    cosines = directions @ directions.T
    distances = torch.cdist(centers, centers)

    # PGSR-style selection: filter by angle, rank by distance, break ties by angle.
    eligible = cosines > math.cos(math.radians(30))
    eligible.fill_diagonal_(False)
    by_angle = cosines.argsort(dim=1, descending=True, stable=True)
    by_distance = distances.gather(1, by_angle).argsort(dim=1, stable=True)
    ranked = by_angle.gather(1, by_distance)
    return [
        order[mask[order]][:neighbor_k].tolist()
        for order, mask in zip(ranked, eligible)
    ]


MV_MAPS = {"albedo": "base_color_map", "metallic": "refl_strength_map",
           "roughness": "roughness_map"}


class MVTeacher:
    """Frozen MVInverse, with the original Ref camera as the first view."""

    def __init__(self, cameras, args):
        from inference import load_model

        self.count = args.num_views - 1
        indices = build_neighbor_table(cameras, args.neighbor_k if self.count else 0)
        self.neighbors = {cam: [cameras[j] for j in ids] for cam, ids in zip(cameras, indices)}
        if any(len(group) < self.count for group in self.neighbors.values()):
            raise ValueError("Insufficient training neighbors within 30 degrees for MV loss")
        self.mv = load_model(args.mv_checkpoint, "cuda").eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, camera):
        views = [camera] + random.sample(self.neighbors[camera], self.count)
        images = torch.stack([v.original_image[:3] for v in views]).cuda()
        with torch.amp.autocast("cuda", dtype=torch.float16):
            maps = self.mv(images[None], output_names=tuple(MV_MAPS))
        return {k: v[0, 0].permute(2, 0, 1).float().contiguous() for k, v in maps.items()}


def mv_material_loss(package, targets, weights):
    losses = {}
    for name in weights:
        pred = package[MV_MAPS[name]]
        target = targets[name]
        if pred.shape != target.shape:
            raise ValueError(f"MV {name} shape mismatch: {pred.shape} vs {target.shape}")
        losses[name] = nn.functional.mse_loss(pred, target.detach())
    return sum(weights[k] * v for k, v in losses.items()), losses


class CameraSampler:
    def __init__(self, cameras, num_views, neighbor_k):
        if not cameras:
            raise ValueError("Joint training requires at least one training camera")
        self.cameras = cameras
        self.num_views = num_views
        max_views = min(neighbor_k + 1, len(cameras))
        if not 1 <= num_views <= max_views:
            raise ValueError(
                f"num_views must be in [1, {max_views}] for this scene, got {num_views}"
            )
        self.neighbors = build_neighbor_table(cameras, neighbor_k if num_views > 1 else 0)
        insufficient = [
            f"{camera.image_name} ({len(neighbors)})"
            for camera, neighbors in zip(cameras, self.neighbors)
            if len(neighbors) < num_views - 1
        ]
        if insufficient:
            raise ValueError(
                f"Need {num_views - 1} neighbors within the 30-degree angle limit per anchor. "
                f"Anchors with too few neighbors (available count): {', '.join(insufficient)}"
            )
        self._anchor_stack = []

    def sample(self):
        if not self._anchor_stack:
            self._anchor_stack = list(range(len(self.cameras)))
        anchor_pos = random.randint(0, len(self._anchor_stack) - 1)
        anchor_index = self._anchor_stack.pop(anchor_pos)
        indices = [anchor_index]
        if self.num_views > 1:
            candidates = self.neighbors[anchor_index]
            indices.extend(random.sample(candidates, self.num_views - 1))
        return [self.cameras[index] for index in indices]


def initialize_joint(gaussians, mv_checkpoint, feature_dim, feature_lr,
                     patch_lr, joint_checkpoint=None, expected_iteration=None,
                     feature_source="gs", coord_bounds=None, coord_feature_lr=0.001):
    from inference import load_model

    if feature_source not in ("gs", "coord"):
        raise ValueError(f"Unknown joint feature source: {feature_source}")
    if feature_source == "gs" and coord_bounds is not None:
        raise ValueError("Coordinate bounds require --joint_feature_source coord")

    state = None
    initial_feature = None
    if joint_checkpoint is not None:
        if expected_iteration is None:
            raise ValueError("joint_checkpoint requires a loaded Ref saved iteration")
        state = torch.load(joint_checkpoint, map_location="cpu", weights_only=False)
        required = {
            "iteration", "gs_patch_embed", "feature_dim",
        } | (
            {"gaussian_feature", "num_gaussians"} if feature_source == "gs"
            else {"coord_mlp", "coord_bounds"}
        )
        if state.get("feature_source", "gs") != feature_source:
            raise ValueError("Joint checkpoint feature source does not match --joint_feature_source")
        missing = required.difference(state)
        if missing:
            raise ValueError(f"joint checkpoint is missing keys: {sorted(missing)}")
        if state["iteration"] != expected_iteration:
            raise ValueError(
                f"joint checkpoint iteration {state['iteration']} does not match "
                f"loaded Ref iteration {expected_iteration}"
            )
        if state["feature_dim"] != feature_dim:
            raise ValueError(
                f"joint checkpoint feature_dim {state['feature_dim']} does not match "
                f"requested {feature_dim}"
            )
        if feature_source == "gs" and state["num_gaussians"] != gaussians.get_xyz.shape[0]:
            raise ValueError(
                f"joint checkpoint has {state['num_gaussians']} Gaussians, loaded Ref "
                f"iteration has {gaussians.get_xyz.shape[0]}"
            )
        if feature_source == "gs":
            initial_feature = state["gaussian_feature"]
        else:
            coord_bounds = state["coord_bounds"]

    if feature_source == "gs":
        gaussians.initialize_gs_feature(feature_dim, feature_lr, initial_feature)
    elif state is None:
        with open(coord_bounds, encoding="utf-8") as stream:
            coord_bounds = json.load(stream)["bounds"]
    device = gaussians.get_xyz.device
    mvinverse = load_model(mv_checkpoint, device)
    model = RefMVModel(gaussians, mvinverse, feature_dim, coord_bounds).to(device)
    if state is not None:
        model.gs_patch_embed.load_state_dict(state["gs_patch_embed"])
        if "patch_confidence" in state:
            if feature_source != "coord":
                raise ValueError("Unexpected confidence cache in GS checkpoint")
            model.confidence = ConfidenceCache.restore(state["patch_confidence"], device)
    patch_optimizer = torch.optim.Adam(model.gs_patch_embed.parameters(), lr=patch_lr)
    if feature_source == "coord":
        if state is not None:
            model.coord_mlp.load_state_dict(state["coord_mlp"])
        patch_optimizer.add_param_group({"params": model.coord_mlp.parameters(), "lr": coord_feature_lr})
    return model, patch_optimizer


def joint_checkpoint_path(model_path, iteration):
    return os.path.join(model_path, "point_cloud", f"iteration_{iteration}", "joint.pt")


def save_joint_checkpoint(model_path, iteration, model, gaussians):
    state = {
        "iteration": iteration,
        "feature_source": model.feature_source,
        "gs_patch_embed": {
            key: value.detach().cpu()
            for key, value in model.gs_patch_embed.state_dict().items()
        },
        "feature_dim": model.feature_dim,
    }
    if model.feature_source == "gs":
        state["gaussian_feature"] = gaussians.get_gs_feature.detach().cpu()
        state["num_gaussians"] = gaussians.get_xyz.shape[0]
    else:
        state["coord_bounds"] = model.coord_bounds.detach().cpu()
        state["coord_mlp"] = {key: value.detach().cpu() for key, value in model.coord_mlp.state_dict().items()}
    if model.confidence is not None:
        state["patch_confidence"] = model.confidence.pack()
    torch.save(state, joint_checkpoint_path(model_path, iteration))
