"""Train the four-phase Gaussian CT reconstruction model."""

import os.path as osp
import torch
from random import randint
import sys
from tqdm import tqdm
from argparse import ArgumentParser
import numpy as np

sys.path.append("./")
from x2_gaussian.arguments import ModelParams, OptimizationParams, PipelineParams, ModelHiddenParams
from x2_gaussian.gaussian import GaussianModel, render, query, initialize_gaussian
from x2_gaussian.utils.general_utils import safe_state
from x2_gaussian.utils.cfg_utils import load_config
from x2_gaussian.utils.log_utils import prepare_output_and_logger
from x2_gaussian.dataset import Scene
from x2_gaussian.utils.loss_utils import l1_loss, ssim, tv_3d_loss

def training(
    dataset: ModelParams,
    opt: OptimizationParams,
    pipe: PipelineParams,
    hyper: ModelHiddenParams,
    saving_iterations,
    checkpoint,
    coarse_iter,
):
    # Load the registered four-phase scene.
    scene = Scene(dataset, shuffle=False)
    assert hasattr(scene, "num_phases") and scene.num_phases == 4, (
        "The dataset must contain four CT phases."
    )
    print(f"Loaded {scene.num_phases} registered CT phases; starting fused training.")

    scanner_cfg = scene.scanner_cfg
    volume_to_world = max(scanner_cfg["sVoxel"])

    scale_bound = None
    if dataset.scale_min > 0 and dataset.scale_max > 0:
        scale_bound = np.array([dataset.scale_min, dataset.scale_max]) * volume_to_world

    gaussians = GaussianModel(scale_bound, hyper)
    initialize_gaussian(gaussians, dataset, None)
    scene.gaussians = gaussians

    scene_reconstruction(
        opt,
        pipe,
        saving_iterations,
        checkpoint,
        coarse_iter,
        gaussians,
        scene,
        "coarse",
    )


def scene_reconstruction(
    opt: OptimizationParams,
    pipe: PipelineParams,
    saving_iterations,
    checkpoint,
    coarse_iter,
    gaussians,
    scene,
    stage,
):

    scanner_cfg = scene.scanner_cfg
    bbox = scene.bbox
    volume_to_world = max(scanner_cfg["sVoxel"])
    max_scale = opt.max_scale * volume_to_world if opt.max_scale else None
    densify_scale_threshold = (
        opt.densify_scale_threshold * volume_to_world
        if opt.densify_scale_threshold
        else None
    )
    # Bind scanner geometry for repeated volume queries.
    queryfunc = lambda x, y, z: query(
        x,
        scanner_cfg["offOrigin"],
        scanner_cfg["nVoxel"],
        scanner_cfg["sVoxel"],
        pipe,
        y,
        z
    )

    gaussians.training_setup(opt)
    if checkpoint is not None:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
        print(f"Load checkpoint {osp.basename(checkpoint)}.")

    use_tv = opt.lambda_tv > 0
    if use_tv:
        print("Use total variation loss")
        tv_vol_size = opt.tv_vol_size
        tv_vol_nVoxel = torch.tensor([tv_vol_size, tv_vol_size, tv_vol_size])
        tv_vol_sVoxel = torch.tensor(scanner_cfg["dVoxel"]) * tv_vol_nVoxel

    opt.lambda_phase_specific = getattr(opt, "lambda_phase_specific", 1.0)
    print(f"Per-phase reconstruction loss weight: {opt.lambda_phase_specific}")

    train_iterations = coarse_iter
    first_iter = 0


    phase_viewpoint_stack = [None] * scene.num_phases
    progress_bar = tqdm(range(0, train_iterations), desc="Train (Multi-Phase)", leave=False)
    progress_bar.update(first_iter)
    first_iter += 1

    for iteration in range(first_iter, train_iterations + 1):

        gaussians.update_learning_rate(iteration)

        # Sample one phase per optimization step.
        phase_id = randint(0, scene.num_phases - 1)

        # Refill each phase-specific camera stack independently.
        if not phase_viewpoint_stack[phase_id]:
            phase_viewpoint_stack[phase_id] = scene.getTrainCameras(phase_id=phase_id).copy()
        viewpoint_cam = phase_viewpoint_stack[phase_id].pop(randint(0, len(phase_viewpoint_stack[phase_id]) - 1))
        viewpoint_cam.phase_id = phase_id

        # Render the selected phase.
        render_pkg = render(viewpoint_cam, gaussians, pipe, stage)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"],
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )

        gt_image = viewpoint_cam.original_image.cuda()
        loss = {"total": 0.0}
        # Phase-specific reconstruction loss.
        render_loss = l1_loss(image, gt_image)
        loss["render_phase_{}".format(phase_id)] = render_loss
        loss["total"] += opt.lambda_phase_specific * loss["render_phase_{}".format(phase_id)]

        if opt.lambda_dssim > 0:
            loss_dssim = 1.0 - ssim(image, gt_image)
            loss["dssim_phase_{}".format(phase_id)] = loss_dssim
            loss["total"] = loss["total"] + opt.lambda_phase_specific * opt.lambda_dssim * loss_dssim

        # 3D TV loss
        if use_tv:
            # Randomly get the tiny volume center
            tv_vol_center = (bbox[0] + tv_vol_sVoxel / 2) + (
                bbox[1] - tv_vol_sVoxel - bbox[0]
            ) * torch.rand(3)
            vol_pred = query(
                gaussians,
                tv_vol_center,
                tv_vol_nVoxel,
                tv_vol_sVoxel,
                pipe,
                stage = stage
            )["vol"]
            loss_tv = tv_3d_loss(vol_pred, reduction="mean")
            loss["tv"] = loss_tv
            loss["total"] = loss["total"] + opt.lambda_tv * loss_tv


        loss["total"].backward()


        with torch.no_grad():
            # Adaptive control
            gaussians.max_radii2D[visibility_filter] = torch.max(
                gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
            )
            gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
            if iteration < opt.densify_until_iter:
                if (
                    iteration > opt.densify_from_iter
                    and iteration % opt.densification_interval == 0
                ):
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold,
                        opt.density_min_threshold,
                        opt.max_screen_size,
                        max_scale,
                        opt.max_num_gaussians,
                        densify_scale_threshold,
                        bbox,
                    )
            if gaussians.get_density.shape[0] == 0:
                raise ValueError(
                    "No Gaussian left. Change adaptive control hyperparameters!"
                )

            if iteration < train_iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            # Save gaussians
            if iteration in saving_iterations or iteration == train_iterations:
                tqdm.write(f"[ITER {iteration}] Saving Multi-Phase Gaussians")
                scene.save(iteration, lambda x,y,z: queryfunc(x,y,z), stage)

            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "loss": f"{loss['total'].item():.1e}",
                        "pts": f"{gaussians.get_density.shape[0]:2.1e}",
                        "phase": f"{phase_id}"
                    }
                )
                progress_bar.update(10)
            if iteration == train_iterations:
                progress_bar.close()

if __name__ == "__main__":
    # fmt: off
    parser = ArgumentParser(description="Multi-Phase CT Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--coarse_iter", type=int, default=5000)
    parser.add_argument("--dirname", type=str, default="DEBUG_MULTI_PHASE")
    parser.add_argument("--lambda_phase_specific", type=float, default=1.0, help="Per-phase reconstruction loss weight")
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.coarse_iter)
    # fmt: on

    dirname = args.dirname
    safe_state(args.quiet)

    args_dict = vars(args)
    if args.config is not None:
        print(f"Loading configuration file from {args.config}")
        cfg = load_config(args.config)
        for key in list(cfg.keys()):
            args_dict[key] = cfg[key]

    prepare_output_and_logger(args, dirname)

    print("Optimizing " + args.model_path + " (Multi-Phase Mode)")

    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        hp.extract(args),
        args.save_iterations,
        args.start_checkpoint,
        args.coarse_iter,
    )

    print("Multi-Phase Training complete.")
