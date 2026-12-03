"""Measure fixed coordinate bounds from a Ref checkpoint's training views."""

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from arguments import ModelParams, PipelineParams
from gaussian_renderer import compute_2dgs_normal_and_regularizations, rasterize_surfel
from scene import GaussianModel, Scene
from utils.point_utils import depths_to_points


@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    parser.add_argument("--ref_iteration", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--percentiles", type=float, nargs=2, default=(0.5, 99.5))
    args = parser.parse_args()
    low, high = args.percentiles
    if not 0 <= low < high <= 100:
        parser.error("--percentiles must be increasing and within [0, 100]")

    dataset = model_params.extract(args)
    dataset.joint_patch_size = 14
    pipe = pipeline_params.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.ref_iteration, shuffle=False)
    background = torch.full((3,), float(dataset.white_background), device="cuda")

    samples = []
    for camera in scene.getTrainCameras():
        raster = rasterize_surfel(camera, gaussians, pipe, background)
        geometry = compute_2dgs_normal_and_regularizations(raster["allmap"], camera, pipe)
        depth = geometry["surf_depth"]
        valid = (depth.isfinite() & (depth > 0) & (geometry["render_alpha"] > 0)).flatten()
        samples.append(depths_to_points(camera, depth)[valid].cpu().numpy())

    points = np.concatenate(samples)
    if not len(points):
        raise ValueError("No valid surface points in the reference checkpoint")
    levels = sorted({0, 0.1, 0.5, 1, 99, 99.5, 99.9, 100, low, high})
    stats = dict(zip(levels, np.percentile(points, levels, axis=0).tolist()))
    result = {
        "bounds": [stats[low], stats[high]],
        "percentiles": [low, high],
        "coordinate_percentiles": stats,
        "sample_count": len(points),
        "source_path": dataset.source_path,
        "ref_model_path": str(Path(dataset.model_path).resolve()),
        "ref_iteration": args.ref_iteration,
        "resolution": dataset.resolution,
        "depth_ratio": pipe.depth_ratio,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
