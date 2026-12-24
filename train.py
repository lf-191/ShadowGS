#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import sys
import json, random
from pathlib import Path
from tempfile import TemporaryDirectory
import uuid
from tqdm import tqdm
import torch
import torchvision
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
from scene import Scene, GaussianModel
from gaussian_renderer import render, calculate_loss

from utils.image_utils import psnr

import geo

try:
    from torch.utils.tensorboard import SummaryWriter

    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False
import rasterio
import numpy as np
import os
import utm
from scene.derect_light_sh import DirectLightEnv
from scene.cal_rmse_depth import get_dsm_from_dense_depth, ScaleDSM, compute_mae, get_info
from gaussian_renderer import gen_forward_cam


def training(aoi_id, dataset, opt, pipe, saving_iterations, checkpoint_iterations, checkpoint, debug_from):
    first_iter = 0
    prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    bvh_ready = False

    print("lambda_rgb %.2f" % (opt.lambda_rgb))
    print("lambda_depth_normal %.2f" % (opt.lambda_depth_normal))
    print("lambda_visibility %.2f" % (opt.lambda_visibility))
    print("lambda_dirsun_vis %.2f" % (opt.lambda_dirsun_vis))
    pbr_kwargs = dict()
    direct_env_light = DirectLightEnv(dataset.global_shs_degree)
    direct_env_light.training_setup(opt)
    pbr_kwargs["env_light"] = direct_env_light

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    trainCameras = scene.getTrainCameras().copy()
    gaussians.compute_3D_filter(cameras=trainCameras)
    camera_rng = random.Random(args.seed)
    viewpoint_stack = None
    ema_loss_for_log = 0.0
    ema_shadow_loss_log, ema_normal_loss_for_log = 0.0, 0.0
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1

    for iteration in range(first_iter, opt.iterations + 1):
        gaussians.update_learning_rate(iteration)

        # Increase the active SH degree every 1,000 steps.
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(camera_rng.randint(0, len(viewpoint_stack) - 1))

        if (iteration - 1) == debug_from:
            pipe.debug = True
        if not bvh_ready:
            gaussians.build_bvh()
            bvh_ready = True
        render_pkg = render(
            viewpoint_cam, gaussians, pipe, background, kernel_size, dict_params=pbr_kwargs
        )
        viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["viewspace_points"],
            render_pkg["visibility_filter"],
            render_pkg["radii"],
        )
        loss, tb_dict = calculate_loss(
            viewpoint_cam,
            gaussians,
            render_pkg,
            iteration,
            opt,
            pipe,
            scene,
            dataset,
            background,
            kernel_size,
            pbr_kwargs,
            visibility_filter,
        )
        loss.backward()
        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_shadow_loss_log = 0.2 * tb_dict["loss_dirsun_vis"].item() + 0.8 * ema_shadow_loss_log
            ema_normal_loss_for_log = 0.4 * tb_dict["normal_loss"].item() + 0.6 * ema_normal_loss_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix(
                    {
                        "Loss": f"{ema_loss_for_log:.{7}f}",
                        "shadow_loss": f"{ema_shadow_loss_log:.4f}",
                        "loss_normal": f"{ema_normal_loss_for_log:.{4}f}",
                        "#pts": gaussians._xyz.shape[0],
                    }
                )
                progress_bar.update(10)

            if iteration == opt.iterations:
                report_args = (
                    scene,
                    iteration,
                    pipe,
                    background,
                    kernel_size,
                    pbr_kwargs,
                    Path(scene.model_path),
                )
                training_report(*report_args)
                dsm_report(aoi_id, dataset, *report_args)

            if iteration in saving_iterations:
                scene.save(iteration)
                sky = Path(scene.model_path) / "Sky_light" / f"iteration_{iteration}"
                sky.mkdir(parents=True, exist_ok=True)
                torch.save((direct_env_light.capture(), iteration), sky / f"env_light_chkpnt{iteration}.pth")

            is_densify = False
            # Densification
            if iteration < opt.densify_until_iter:
                # Track the largest projected radius for pruning.
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20
                    is_densify = True
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.05, scene.cameras_extent, size_threshold
                    )
                    gaussians.compute_3D_filter(cameras=trainCameras)

            if iteration % opt.opacity_reset_interval == 0 or (
                dataset.white_background and iteration == opt.densify_from_iter
            ):
                gaussians.reset_opacity()

            if iteration % 100 == 0 and iteration > opt.densify_until_iter:
                if iteration < opt.iterations - 100:
                    # Keep the filter fixed for the last 100 steps.
                    gaussians.compute_3D_filter(cameras=trainCameras)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.optimizer.step()
                direct_env_light.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

            if is_densify:
                gaussians.build_bvh()
            else:
                gaussians.update_bvh()
            bvh_ready = True

            if iteration in checkpoint_iterations:
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save(
                    (gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth"
                )


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv("OAR_JOB_ID"):
            unique_str = os.getenv("OAR_JOB_ID")
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), "w") as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND and os.getenv("TENSORBOARD") == "1":
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(scene, iteration, pipe, background, kernel_size, dict_params, root):
    """Save RGB test views and average their channel-wise PSNR."""
    images = root / "test_rgb"
    images.mkdir(exist_ok=True, parents=True)
    measurements = []
    for cam in scene.getTestCameras():
        pkg = render(cam, scene.gaussians, pipe, background, kernel_size, dict_params=dict_params)
        rgb = pkg["render"].clamp(0.0, 1.0)
        truth = cam.original_image.clamp(0.0, 1.0)
        assert rgb.shape == truth.shape and rgb.shape[0] == 3 and torch.isfinite(rgb).all()
        values = psnr(rgb, truth).flatten().double()
        global_psnr = -10.0 * torch.log10((rgb - truth).square().mean())
        torchvision.utils.save_image(rgb, images / (cam.image_name + ".png"))
        measurements.append(
            dict(
                name=cam.image_name,
                psnr=values.mean().item(),
                channels=values.tolist(),
                psnr_joint=global_psnr.item(),
            )
        )
    assert measurements
    out = dict(
        steps=iteration,
        count=len(measurements),
        views=measurements,
        psnr=float(np.mean([t["psnr"] for t in measurements])),
        psnr_joint=float(np.mean([t["psnr_joint"] for t in measurements])),
        points=int(scene.gaussians.get_xyz.shape[0]),
    )
    (root / "rgb.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print("Test PSNR", out["psnr"], "dB over", out["count"], "views")
    torch.cuda.empty_cache()
    return out


def dsm_report(aoi_id, dataset, scene, iteration, pipe, background, kernel_size, dict_params, root):
    """Use the highest-elevation camera to define the top-down view."""
    torch.cuda.empty_cache()
    all_cameras = scene.getTrainCameras() + scene.getTestCameras()
    max_elevation_cam = max(all_cameras, key=lambda cam: cam.ele_angle)
    forward_cam = gen_forward_cam(max_elevation_cam)
    render_pkg = render(forward_cam, scene.gaussians, pipe, background, kernel_size, dict_params=dict_params)
    depth = render_pkg["expected_depth"].detach().cpu().squeeze().numpy()
    world_points = np.asarray(
        forward_cam.depth_to_3d(depth).T[:, :3],
        dtype=np.float64,
    ) * np.float64(scene.scale)
    hit = (render_pkg["mask"].detach().cpu().reshape(-1).numpy() > 0.)
    world_points = world_points[hit]
    lat, lon, h = geo.enu_to_geodetic(
        world_points[:, 0],
        world_points[:, 1],
        world_points[:, 2],
        scene.origin[1],
        scene.origin[0],
        scene.origin[2],
    )
    E, N, _, _ = utm.from_latlon(lat, lon)
    UTM = np.column_stack((E, N, h))
    zonestring, resolution, upscale_factor = get_info(aoi_id)
    truth = Path(dataset.source_path) / "Truth"
    if not truth.is_dir():
        truth = Path(dataset.source_path) / "truth"
    reference = str(truth / f"{aoi_id}_DSM.tif") if aoi_id.startswith("IARPA_") else None
    dsm_path = root / f"{forward_cam.image_name}_DSM.tif"
    with TemporaryDirectory(dir=root) as tmp:
        get_dsm_from_dense_depth(UTM, zonestring, tmp, resolution, reference_dsm_path=reference)
        ScaleDSM(str(Path(tmp) / "render.tif"), zonestring, str(dsm_path), upscale_factor=upscale_factor)

    mae, diff, aligned, profile = compute_mae(
        str(dsm_path), str(truth), aoi_id, enable_vis_mask=False, filter_tree=False
    )
    for suffix, values in (("aligned", aligned), ("dod", diff)):
        with rasterio.open(root / f"{dsm_path.stem}_{suffix}.tif", "w", **profile) as dst:
            dst.write(values, 1)
    val = dict(
        mae=float(mae),
        valid=int(np.isfinite(diff).sum()),
        pixels=int(diff.size),
        camera=forward_cam.image_name,
        steps=iteration,
        aoi=aoi_id,
    )
    (root / "dsm.json").write_text(json.dumps(val, indent=2, allow_nan=False))
    print("DSM", val)
    torch.cuda.empty_cache()
    return val


if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--debug_from", type=int, default=-1)
    parser.add_argument("--detect_anomaly", action="store_true", default=False)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30_000])
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    parser.add_argument("--aoi_id", type=str, default="JAX_068", help="aoi_id")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.autograd.set_detect_anomaly(args.detect_anomaly)

    training(
        args.aoi_id,
        lp.extract(args),
        op.extract(args),
        pp.extract(args),
        args.save_iterations,
        args.checkpoint_iterations,
        args.start_checkpoint,
        args.debug_from,
    )

    print("\nTraining complete.")
