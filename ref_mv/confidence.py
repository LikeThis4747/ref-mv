"""Static observation confidence for Coord Joint (D-023, D-024)."""

import hashlib
import math
from weakref import WeakKeyDictionary

import torch
from torch.nn import functional as F

PATCH_SIZE = 14
VERSION = "D023-1.1/D024-v1"


def camera_key(cam):
    # UIDs can overlap between train and test and are not stable across reloads.
    mats = torch.stack([cam.world_view_transform, cam.projection_matrix])
    digest = hashlib.sha256(mats.detach().cpu().numpy().tobytes()).hexdigest()
    return (cam.image_name, cam.image_height, cam.image_width, digest)


@torch.no_grad()
def pool_confidence(score, valid):
    h, w = score.shape
    if valid.shape != score.shape or h % PATCH_SIZE or w % PATCH_SIZE:
        raise ValueError("Confidence must match the 14x14 patch grid")
    pixels = torch.where(valid, score.float(), 0.0)
    pooled = F.avg_pool2d(pixels[None, None], PATCH_SIZE, PATCH_SIZE)
    return pooled.flatten(2)[0].T.contiguous()


def _correct_normal(cam, depth, normal):
    # Match the offline D-023 estimator, including the cropped image centre.
    import cv2
    import numpy as np

    z = depth.cpu().numpy()
    h, w = z.shape
    y, x = np.indices(z.shape, dtype=np.float32)
    fx = w / (2 * math.tan(cam.FoVx / 2))
    fy = h / (2 * math.tan(cam.FoVy / 2))
    xyz = np.stack([(x-w/2)/fx, (y-h/2)/fy, np.ones_like(x)], -1) * z[..., None]
    xyz = cv2.GaussianBlur(xyz, (9, 9), 1.6)
    derived = np.cross(*np.gradient(xyz, axis=(0, 1))) @ cam.R.cpu().numpy().T
    derived /= np.linalg.norm(derived, axis=-1, keepdims=True).clip(1e-8)
    kernel = np.ones((9, 9), np.uint8)
    lo = cv2.erode(z, kernel)
    ok = (lo > 0) & (cv2.dilate(z, kernel) - lo < 0.2*z)
    base = normal.cpu().numpy()
    delta = cv2.GaussianBlur((derived-base)*ok[..., None], (0, 0), max(1, h/40))
    return F.normalize(torch.as_tensor(base+delta, device=depth.device), dim=-1)


def _geometry(cam, gaussians, pipe, bg):
    from gaussian_renderer import rasterize_surfel, compute_2dgs_normal_and_regularizations

    raw = rasterize_surfel(cam, gaussians, pipe, bg)
    geom = compute_2dgs_normal_and_regularizations(raw["allmap"], cam, pipe)
    z = geom["surf_depth"][0]
    ok = torch.isfinite(z) & (z > 0) & (geom["render_alpha"][0] >= .9)
    return torch.where(ok, z, 0.), geom["render_normal"].permute(1, 2, 0).contiguous()


def _visibility(points, cam, depth):
    h, w = depth.shape
    matrix = cam.full_proj_transform
    clip = points @ matrix[:3] + matrix[3]
    z = clip[:, 3]  # Ref perspective uses camera Z as clip W.
    uv = (clip[:, :2] / z[:, None] + 1) * points.new_tensor([w/2, h/2])
    x, y = uv.round().long().unbind(1)
    sampled = depth[y.clamp(0, h-1), x.clamp(0, w-1)]
    border = torch.minimum(torch.minimum(uv[:, 0], w-1-uv[:, 0])/w,
                           torch.minimum(uv[:, 1], h-1-uv[:, 1])/h)
    error = (sampled-z).abs() / (.01*z).clamp_min(1e-8)
    seen = (z > 0) & (sampled > 0) & (error <= 1) & (border > 0)
    return torch.where(seen, (border/.10).clamp_max(1)*(1-error.square()), 0.)


def observation_score(points, normals, sources, scale, direction):
    total = points.new_zeros(len(points))
    attenuated = torch.zeros_like(total)
    rays = torch.zeros_like(points)
    for cam, depth in sources:
        weight = _visibility(points, cam, depth)
        ray = cam.camera_center - points
        wd = weight / (1 + (ray.square().sum(1) / scale.square())**3)
        total += weight
        attenuated += wd
        rays += wd[:, None] * F.normalize(ray, dim=1)
    m = ((normals*rays).sum(1) / attenuated.clamp_min(1e-8)).clamp(0, 1)
    prior = (1.1 * (normals @ direction)).clamp(-1, 1)
    quality = m + prior * torch.minimum(m, 1-m)
    distance = attenuated / total.clamp_min(1e-8)
    q = quality * distance.square() * (total/6).clamp_max(1)
    return q.square() * (3-2*q)


class ConfidenceCache:
    """Keep pooled maps only. Camera objects are bound once, outside the hot path."""

    def __init__(self, maps, train_keys, reference):
        self.maps = maps
        self.train_keys = frozenset(train_keys)
        self.reference = reference
        self.bound = WeakKeyDictionary()
        if not reference or not self.train_keys or not self.train_keys.issubset(maps):
            raise ValueError("Incomplete static confidence cache")
        for (_, h, w, _), value in maps.items():
            if (h % PATCH_SIZE or w % PATCH_SIZE or value.shape != (h*w//PATCH_SIZE**2, 1)
                    or value.dtype != torch.float32 or value.requires_grad
                    or not ((value >= 0) & (value <= 1)).all()):
                raise ValueError("Invalid static patch confidence")

    def lookup(self, cam):
        if cam not in self.bound:
            key = camera_key(cam)
            if key not in self.maps:
                raise ValueError(f"No confidence for {key[0]}; supply original Ref geometry via add_views")
            self.bound[cam] = self.maps[key]
        return self.bound[cam]

    def validate(self, train, test):
        if frozenset(map(camera_key, train)) != self.train_keys:
            raise ValueError("Training cameras differ from the confidence reference")
        for cam in [*train, *test]:
            self.lookup(cam)

    def pack(self):
        return dict(version=VERSION, reference=self.reference, train_keys=sorted(self.train_keys),
                    maps={k: v.cpu() for k, v in self.maps.items()})

    @classmethod
    def restore(cls, state, device):
        if state.get("version") != VERSION:
            raise ValueError("Unknown static confidence version")
        cache = cls(state["maps"], state["train_keys"], state["reference"])
        cache.maps = {k: v.to(device) for k, v in cache.maps.items()}
        return cache

    def add_views(self, reference_gaussians, pipe, bg, train, cameras):
        extra = build_cache(reference_gaussians, pipe, bg, train, cameras, existing=self)
        self.maps.update(extra.maps)


@torch.no_grad()
def build_cache(gaussians, pipe, bg, train, targets, existing=None):
    from utils.point_utils import depths_to_points

    if not train:
        raise ValueError("No training cameras for static confidence")
    # Fingerprint the geometry, not its path. Never rebuild from evolving Joint geometry.
    digest = hashlib.sha256(str(pipe.depth_ratio).encode())
    for name in ("get_xyz", "get_scaling", "get_rotation", "get_opacity"):
        value = getattr(gaussians, name)
        digest.update(value.contiguous().cpu().numpy().tobytes())
    reference = digest.hexdigest()
    keys = list(map(camera_key, train))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate training camera keys")
    if existing is not None and (reference != existing.reference or set(keys) != existing.train_keys):
        raise ValueError("Different confidence reference geometry or training cameras")

    # Keep only training depths between passes; do not retain all H×W×3 normals.
    sources = [(cam, _geometry(cam, gaussians, pipe, bg)[0]) for cam in train]
    small = torch.cat([z[::8, ::8].reshape(-1) for _, z in sources])
    if not (small > 0).any():
        raise ValueError("No valid training depth for confidence distance scale")
    scale = 2 * small[small > 0].median()
    direction = -torch.stack([cam.world_view_transform[:3, 2] for cam in train]).mean(0)
    maps = {} if existing is None else existing.maps.copy()
    for cam in targets:
        key = camera_key(cam)
        if key in maps:
            continue
        z, normal = _geometry(cam, gaussians, pipe, bg)
        valid = (z > 0) & normal.isfinite().all(-1) & (normal.norm(dim=-1) > 1e-6)
        n = _correct_normal(cam, z, F.normalize(normal.nan_to_num(), dim=-1))
        points = depths_to_points(cam, z[None])
        score = observation_score(points, n.reshape(-1, 3), sources, scale, direction)
        maps[key] = pool_confidence(score.reshape_as(z), valid)
    return ConfidenceCache(maps, keys, reference)
