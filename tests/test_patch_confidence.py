"""Synthetic D-024 checks. No dataset, pretrained model or CUDA required."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch
from torch import nn

from ref_mv.confidence import ConfidenceCache, camera_key, observation_score, pool_confidence
from ref_mv.joint import RefMVModel, initialize_joint, joint_checkpoint_path, save_joint_checkpoint


class Camera:
    def __init__(self, name):
        self.image_name = name
        self.image_height = self.image_width = 28
        self.original_image = torch.zeros(3, 28, 28)
        self.FoVx = self.FoVy = 1.
        self.R = torch.eye(3)
        self.camera_center = torch.zeros(3)
        self.world_view_transform = torch.eye(4)
        self.projection_matrix = torch.eye(4)
        self.full_proj_transform = torch.eye(4)
        self.full_proj_transform[3, 3] = 0
        self.full_proj_transform[2, 3] = 1


class StaticConfidenceTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = Camera("a"), Camera("b")
        self.g = NS(get_xyz=torch.ones(1, 3), get_rotation=torch.ones(1, 4),
                    get_scaling=torch.ones(1, 2), get_opacity=torch.ones(1))
        self.model = RefMVModel(self.g, nn.Identity(), 2, [[-1]*3, [1]*3])

    def test_pool_layout_and_invalid(self):
        score = torch.tensor([[0., .5], [1., 1.]]).repeat_interleave(14, 0).repeat_interleave(14, 1)
        valid = torch.ones_like(score, dtype=torch.bool)
        valid[14:21, 14:] = False
        weights = pool_confidence(score.requires_grad_(), valid)
        self.assertEqual(weights.tolist(), [[0.], [.5], [1.], [.5]])
        self.assertFalse(weights.requires_grad)
        with self.assertRaises(ValueError):
            pool_confidence(score[:-1], valid[:-1])

    def test_visibility_and_saturation(self):
        depth = torch.ones(28, 28)
        point = torch.tensor([[0., 0., 1.]])
        def measure(n, d=depth, scale=100.):
            return observation_score(point, -point, [(self.a, d)]*n,
                                     torch.tensor(scale), -point[0]).item()
        self.assertAlmostEqual(measure(1), 2/27)
        self.assertEqual(measure(6), measure(60))
        self.assertEqual(measure(6, depth*.5), 0.)
        self.assertLess(measure(6, scale=.5), .01)

    def test_forward_raw_regularization_and_view_order(self):
        a, b = self.a, self.b
        model = self.model
        raw = torch.ones(2, 4, 1024)
        self.assertIs(model.inject_tokens(raw, [a, b]), raw)
        maps = {camera_key(a): torch.zeros(4, 1), camera_key(b): torch.ones(4, 1)}
        model.confidence = ConfidenceCache(maps, maps, "synthetic")
        render = NS(rasterize_surfel=lambda *args, **kw: {"allmap": None},
                    compute_2dgs_normal_and_regularizations=lambda *args: {},
                    shade_surfel=Mock(), render_surfel=Mock())
        material = {k: torch.zeros(1, 2, 1) for k in ("albedo", "metallic", "roughness")}
        with patch.dict(sys.modules, gaussian_renderer=render), \
             patch.object(model, "query_coord_feature", return_value=torch.ones(2, 28, 28)), \
             patch.object(model, "predict_material", return_value=material) as predict:
            out = model([b, a], None, None, NS(srgb=False))
        r = out["gs_tokens"]
        injected = predict.call_args.args[1][0]
        torch.testing.assert_close(injected[0], r[0])
        self.assertFalse(injected[1].any())
        r.retain_grad()
        (injected.sum() + r.square().mean()).backward()
        torch.testing.assert_close(r.grad[1], 2*r[1]/r.numel())
        torch.testing.assert_close(r.grad[0], 1+2*r[0]/r.numel())

    def test_build_restore_and_legacy(self):
        train, test = [self.a], [self.b]
        scene = NS(getTrainCameras=lambda: train, getTestCameras=lambda: test)
        pipe = NS(depth_ratio=0.)
        args = NS(static_patch_confidence=True, joint_checkpoint=None)
        normal = torch.tensor([0., 0., -1.]).expand(28, 28, 3)
        points = NS(depths_to_points=lambda cam, z: -normal.reshape(-1, 3))
        with patch.dict(sys.modules, **{"utils.point_utils": points}), \
             patch("ref_mv.confidence._geometry", return_value=(torch.ones(28, 28), normal)) as geom:
            self.model.prepare_confidence(scene, pipe, None, args)
            geom.reset_mock()
            self.model.prepare_confidence(scene, pipe, None, args)
            geom.assert_not_called()
            cache = self.model.confidence
            self.assertAlmostEqual(cache.lookup(self.b).max().item(), 0.06988, delta=.002)
            cache.add_views(self.g, pipe, None, train, [Camera("new")])
            self.assertEqual(cache.lookup(Camera("new")).shape, (4, 1))
            with self.assertRaises(ValueError):
                cache.validate(test, train)
            with self.assertRaises(ValueError):
                ConfidenceCache.restore(dict(cache.pack(), version="wrong"), "cpu")
            moved = Camera("a")
            moved.world_view_transform[3, 0] = 1
            with self.assertRaises(ValueError):
                cache.lookup(moved)
        fake = NS(load_model=lambda *args: nn.Identity())
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, inference=fake):
            path = Path(joint_checkpoint_path(folder, 10))
            path.parent.mkdir(parents=True)
            for original in (cache, None):
                self.model.confidence = original
                save_joint_checkpoint(folder, 10, self.model, self.g)
                model, _ = initialize_joint(self.g, "unused", 2, .01, .01, path, 10, "coord")
                if original:
                    torch.testing.assert_close(model.confidence.lookup(self.a), cache.lookup(self.a))
                else:
                    self.assertIsNone(model.confidence)
                    args.joint_checkpoint = path
                    with self.assertRaises(ValueError):
                        model.prepare_confidence(scene, pipe, None, args)


if __name__ == "__main__":
    unittest.main()
