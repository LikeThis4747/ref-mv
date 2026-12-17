"""Joint Ref-Gaussian × MVInverse training entry point."""

import os
import shlex
import sys
from argparse import ArgumentParser, Namespace
from datetime import datetime
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parent
REF_ROOT = PROJECT_ROOT / "third_party" / "ref_gaussian"
MV_ROOT = PROJECT_ROOT / "third_party" / "mvinverse"
sys.path.insert(0, str(MV_ROOT))
sys.path.insert(0, str(REF_ROOT))

import train as ref_train
from arguments import ModelParams, OptimizationParams, PipelineParams
from utils.general_utils import safe_state


def main():
    parser = ArgumentParser(description="Ref-MV joint training")
    model_params = ModelParams(parser)
    optimization_params = OptimizationParams(parser)
    pipeline_params = PipelineParams(parser)

    # Keep the upstream Ref CLI surface intact.
    parser.add_argument("--ip", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6009)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7000])
    parser.add_argument(
        "--save_iterations",
        nargs="+",
        type=int,
        default=[10000, 20000, 30000, 40000, 50000, 60000],
    )
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument(
        "--experiment_name",
        type=str,
        default="joint",
        help="Short label used after the automatic timestamp in the output folder",
    )

    # Joint defaults reuse the closest upstream learning-rate scales.
    parser.add_argument("--ref_model_path", type=str, default=None)
    parser.add_argument("--ref_iteration", type=int, default=None)
    parser.add_argument("--static_patch_confidence", action="store_true",
                        help="Cache Ref observation weights once for Coord Joint (D-024)")
    parser.add_argument("--joint_checkpoint", type=str, default=None)
    parser.add_argument(
        "--joint_after_iter", type=int, default=0,
        help="Start joint training on surfel steps after this iteration",
    )
    parser.add_argument("--mv_loss_after_iter", type=int, default=0,
                        help="Start MV supervision on surfel steps strictly after this iteration")
    for name in ("albedo", "metallic", "roughness"):
        parser.add_argument(f"--lambda_mv_{name}", type=float, default=0.0,
                            help="Positive weight selects Ref with frozen MV targets instead of Joint")
    parser.add_argument("--mv_checkpoint", type=str, default="maddog241/mvinverse")
    parser.add_argument("--keep_ref_albedo", action="store_true",
                        help="Use Ref albedo with MVInverse metallic and roughness")
    parser.add_argument("--gs_feature_dim", type=int, default=1,
                        help="Per-Gaussian conditioning feature dimension (1–16)")
    parser.add_argument("--gs_feature_lr", type=float, default=0.001)
    parser.add_argument("--joint_feature_source", choices=("gs", "coord"), default="gs")
    parser.add_argument("--coord_feature_dim", type=int, default=16)
    parser.add_argument("--coord_feature_lr", type=float, default=0.001)
    parser.add_argument("--coord_bounds", type=Path,
                        help="Fixed visible-surface bounds JSON; defaults to coord_bounds.json in the dataset")
    parser.add_argument(
        "--debug_coord_gt_depth", action="store_true",
        help="Temporary Blender-only diagnostic: use GT depth for coord feature queries only",
    )
    parser.add_argument("--gs_patch_lr", type=float, default=5e-5)
    parser.add_argument("--lambda_patch_residual", type=float, default=1e-3,
                        help="Weight for mean squared patch-token residual (0 disables the loss)")
    parser.add_argument("--lambda_patch_residual_end", type=float, default=None,
                        help="Final Joint patch penalty weight (omit for fixed weight)")
    parser.add_argument("--patch_residual_decay_interval", type=int, default=2000,
                        help="Joint steps per constant-weight block, starting at the first Joint step")
    parser.add_argument(
        "--joint_envmap_lr",
        type=float,
        default=None,
        help="Override the environment-map learning rate after joint training starts",
    )
    parser.add_argument("--neighbor_k", type=int, default=8)
    parser.add_argument("--num_views", type=int, default=2)

    args = parser.parse_args(sys.argv[1:])
    mv_weights = {name: getattr(args, f"lambda_mv_{name}")
                  for name in ("albedo", "metallic", "roughness")}
    if not all(0 <= w < float("inf") for w in mv_weights.values()):
        parser.error("MV loss weights must be finite and nonnegative")
    if not 0 <= args.mv_loss_after_iter < args.iterations:
        parser.error("--mv_loss_after_iter must be nonnegative and less than --iterations")
    if args.static_patch_confidence and (args.joint_feature_source != "coord" or any(mv_weights.values())):
        parser.error("--static_patch_confidence requires Coord Joint without MV loss")
    if any(mv_weights.values()):
        if args.joint_checkpoint or args.joint_after_iter or args.debug_coord_gt_depth:
            parser.error("MV loss replaces Joint; use --mv_loss_after_iter and Ref weights only")
        if args.num_views < 1 or args.neighbor_k < args.num_views - 1:
            parser.error("MV loss needs 1 <= num_views <= neighbor_k + 1")
        if max(args.volume_render_until_iter, args.init_until_iter if args.initial else 0,
               args.ref_iteration or 0) >= args.iterations:
            parser.error("MV loss requires at least one trainable surfel step")
    if not 0.0 <= args.lambda_patch_residual < float("inf"):
        parser.error("--lambda_patch_residual must be finite and nonnegative")
    if args.patch_residual_decay_interval <= 0:
        parser.error("--patch_residual_decay_interval must be positive")
    if args.lambda_patch_residual_end is not None:
        if not 0 <= args.lambda_patch_residual_end <= args.lambda_patch_residual:
            parser.error("--lambda_patch_residual_end must be between zero and --lambda_patch_residual")
        if any(mv_weights.values()):
            parser.error("Patch residual decay is only available in Joint mode")
    if not 0 <= args.joint_after_iter < args.iterations:
        parser.error("--joint_after_iter must be nonnegative and less than --iterations")
    if args.debug_coord_gt_depth and args.joint_feature_source != "coord":
        parser.error("--debug_coord_gt_depth requires --joint_feature_source coord")
    if args.joint_feature_source == "gs" and args.coord_bounds is not None:
        parser.error("--coord_bounds requires --joint_feature_source coord")
    if args.joint_feature_source == "coord" and args.coord_feature_dim < 1:
        parser.error("--coord_feature_dim must be positive")
    if not any(mv_weights.values()) and args.joint_feature_source == "coord" and args.joint_checkpoint is None:
        args.coord_bounds = args.coord_bounds or Path(args.source_path) / "coord_bounds.json"
        if not args.coord_bounds.is_file():
            parser.error(f"Missing coordinate bounds: {args.coord_bounds}. Run scripts/experiments/coord_bounds.py.")
        args.coord_bounds = str(args.coord_bounds.resolve())
    elif args.coord_bounds is not None:
        args.coord_bounds = str(args.coord_bounds.resolve())
    if args.joint_feature_source == "gs" and not 1 <= args.gs_feature_dim <= 16:
        parser.error("--gs_feature_dim must be between 1 and 16 (8 of 24 rasterizer channels are reserved)")
    if (args.ref_model_path is None) != (args.ref_iteration is None):
        parser.error("--ref_model_path and --ref_iteration must be provided together")
    if args.joint_checkpoint is not None and args.ref_model_path is None:
        parser.error("--joint_checkpoint requires a loaded Ref saved iteration")
    if args.start_checkpoint is not None:
        parser.error(
            "Ref-MV restores Ref state from --ref_model_path/--ref_iteration; "
            "--start_checkpoint is not a joint restore path"
        )
    if (
        not args.experiment_name.strip()
        or args.experiment_name in {".", ".."}
        or "/" in args.experiment_name
        or "\\" in args.experiment_name
    ):
        parser.error("--experiment_name must be a non-empty folder name without path separators")

    args.save_iterations.append(args.iterations)
    args.test_iterations = args.test_iterations + [
        i for i in range(10000, args.iterations + 1, 5000)
    ]
    args.test_iterations.append(args.volume_render_until_iter)

    if not args.model_path:
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        scene_name = os.path.basename(os.path.normpath(args.source_path))
        args.model_path = os.path.join(
            "./output", scene_name, f"{current_time}-{args.experiment_name.strip()}"
        )
    if args.ref_model_path is not None:
        if os.path.abspath(args.ref_model_path) == os.path.abspath(args.model_path):
            parser.error("Joint output --model_path must differ from --ref_model_path")

    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "run_config.txt"), "a", encoding="utf-8") as log:
        log.write(f"[{datetime.now().isoformat(timespec='seconds')}]\n")
        log.write(f"command={shlex.join([sys.executable, *sys.argv])}\n")
        if any(mv_weights.values()):
            log.write(f"mode=mv_loss\nmv_loss_after_iter={args.mv_loss_after_iter}\n")
            for name, weight in mv_weights.items():
                log.write(f"lambda_mv_{name}={weight}\n")
        log.write(f"static_patch_confidence_requested={args.static_patch_confidence}\n")
        log.write(f"joint_feature_source={args.joint_feature_source}\n")
        log.write(f"coord_feature_dim={args.coord_feature_dim}\n")
        log.write(f"coord_feature_lr={args.coord_feature_lr}\n")
        log.write(f"coord_bounds={args.coord_bounds}\n")
        log.write(f"debug_coord_gt_depth={args.debug_coord_gt_depth}\n")
        if args.debug_coord_gt_depth:
            log.write("debug_experiment=Blender GT depth for coord queries only; not the paper method\n")
        log.write(f"gs_feature_dim={args.gs_feature_dim}\n")
        log.write(f"gs_feature_lr={args.gs_feature_lr}\n")
        log.write(f"gs_patch_lr={args.gs_patch_lr}\n")
        log.write(f"lambda_patch_residual={args.lambda_patch_residual}\n")
        log.write(f"lambda_patch_residual_end={args.lambda_patch_residual_end}\n")
        log.write(f"patch_residual_decay_interval={args.patch_residual_decay_interval}\n")
        log.write(f"joint_envmap_lr={args.joint_envmap_lr}\n")
        log.write(f"neighbor_k={args.neighbor_k}\n")
        log.write(f"num_views={args.num_views}\n")
        log.write(f"mv_checkpoint={args.mv_checkpoint}\n\n")

    dataset = model_params.extract(args)
    dataset.joint_patch_size = 14
    opt = optimization_params.extract(args)
    opt.keep_ref_albedo = args.keep_ref_albedo
    opt.debug_coord_gt_depth = args.debug_coord_gt_depth
    joint_args = Namespace(
        ref_model_path=args.ref_model_path,
        ref_iteration=args.ref_iteration,
        joint_checkpoint=args.joint_checkpoint,
        static_patch_confidence=args.static_patch_confidence,
        joint_after_iter=args.joint_after_iter,
        mv_weights={k: w for k, w in mv_weights.items() if w},
        mv_loss_after_iter=args.mv_loss_after_iter,
        mv_checkpoint=args.mv_checkpoint,
        gs_feature_lr=args.gs_feature_lr,
        gs_patch_lr=args.gs_patch_lr,
        lambda_patch_residual=args.lambda_patch_residual,
        lambda_patch_residual_end=args.lambda_patch_residual_end,
        patch_residual_decay_interval=args.patch_residual_decay_interval,
        joint_envmap_lr=args.joint_envmap_lr,
        neighbor_k=args.neighbor_k,
        num_views=args.num_views,
        feature_source=args.joint_feature_source,
        coord_bounds=args.coord_bounds,
        feature_dim=args.coord_feature_dim if args.joint_feature_source == "coord" else args.gs_feature_dim,
        coord_feature_lr=args.coord_feature_lr,
    )

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    # Ref's logger/visualization helpers read the parsed namespace directly.
    ref_train.args = args
    ref_train.training(
        dataset,
        opt,
        pipeline_params.extract(args),
        args.test_iterations,
        args.save_iterations,
        args.checkpoint_iterations,
        None,
        args.model_path,
        joint_args=joint_args,
    )
    print("\nTraining complete.")


if __name__ == "__main__":
    main()
